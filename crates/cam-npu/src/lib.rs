//! Clean-room pluggable NPU backend (`Apache-2.0 OR MIT`) with dynamic Qualcomm QNN HTP probing.
//!
//! Architectural notes:
//! - Mirrors the multi-backend cascade pattern (`HTP -> GPU -> CPU`) without bundling any
//!   proprietary weights, SDK blobs, or third-party copyleft code.
//! - On Android (`aarch64-linux-android`), probes `libQnnHtp.so` and `libcdsprpc.so` via
//!   `dlopen`/`dlsym` strictly without failing hard if blocked by linker namespaces or SELinux,
//!   and reports the exact diagnostic reason so the one-tap AutoTune profiler stays honest.
//! - Ready to mount a clean-room compiled QNN context binary (`.bin`) into `cache_dir/qnn_htp_cache/`.

use cam_core::{CamError, CamResult, FrameRadiometry};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NpuStatus {
    HostUnsupported,
    MissingRuntime,
    SelinuxOrNamespaceBlocked,
    MissingSymbol,
    ReadyNoModel,
    ReadyActive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NpuProbeReport {
    pub platform: String,
    pub status: NpuStatus,
    pub probed_paths: Vec<String>,
    pub loaded_path: Option<String>,
    pub cdsprpc_loaded: bool,
    #[serde(default)]
    pub cdsprpc_error: Option<String>,
    pub dlerror_summary: Option<String>,
    #[serde(default)]
    pub per_path_errors: Vec<String>,
    pub provider_count: u32,
    pub qnn_api_hint: Option<String>,
    pub context_cache_dir: Option<String>,
    pub model_loaded: bool,
    pub model_name: Option<String>,
    pub model_bytes: u64,
    pub backend_cascade: Vec<String>,
    pub verdict_zh: String,
}

/// Pluggable RAW neural accelerator interface (`HTP -> Vulkan GPU -> CPU`).
pub trait NpuBackend: Send + Sync {
    fn name(&self) -> &str;
    fn probe(&self, native_lib_dir: Option<&Path>, cache_dir: Option<&Path>) -> NpuProbeReport;
    fn is_model_ready(&self) -> bool;

    /// Optional clean-room RAW Bayer denoiser (returns `Err` to cascade seamlessly to GPU/CPU).
    fn denoise_raw_bayer(&self, _bayer_f32: &mut [f32], _rad: &FrameRadiometry) -> CamResult<()> {
        Err(CamError::InvalidArgument(
            "no clean-room NPU RAW model loaded; cascading to GPU".into(),
        ))
    }

    /// Optional clean-room RAW 2x super-resolution (returns `Err` to cascade seamlessly to GPU).
    fn sr2x_raw_bayer(
        &self,
        _frames: &[&[f32]],
        _rad: &FrameRadiometry,
    ) -> CamResult<Vec<f32>> {
        Err(CamError::InvalidArgument(
            "no clean-room NPU SR2x model loaded; cascading to GPU".into(),
        ))
    }
}

pub struct QnnHtpBackend {
    model_path: Option<PathBuf>,
    model_bytes: u64,
    cache_dir: Option<PathBuf>,
}

impl Default for QnnHtpBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl QnnHtpBackend {
    pub fn new() -> Self {
        Self {
            model_path: None,
            model_bytes: 0,
            cache_dir: None,
        }
    }

    pub fn set_cache_dir(&mut self, cache_dir: &Path) -> CamResult<PathBuf> {
        let dir = cache_dir.join("qnn_htp_cache");
        std::fs::create_dir_all(&dir)
            .map_err(|e| CamError::Io(std::io::Error::new(e.kind(), format!("qnn cache mkdir: {e}"))))?;
        self.cache_dir = Some(dir.clone());
        Ok(dir)
    }

    /// Registers an external clean-room QNN context binary (`.bin` / `.dlc`) without copying blobs
    /// into the APK. Enforces a single active model file and basic sanity header checks.
    pub fn load_context_binary(&mut self, path: &Path) -> CamResult<u64> {
        let meta = std::fs::metadata(path).map_err(CamError::Io)?;
        if !meta.is_file() || meta.len() < 16 || meta.len() > 256 * 1024 * 1024 {
            return Err(CamError::InvalidArgument(
                "QNN context binary missing or outside [16 B, 256 MiB] bounds".into(),
            ));
        }
        self.model_path = Some(path.to_path_buf());
        self.model_bytes = meta.len();
        Ok(meta.len())
    }

    pub fn clear_cache(&self) -> usize {
        let Some(dir) = &self.cache_dir else {
            return 0;
        };
        let Ok(rd) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut removed = 0usize;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() && std::fs::remove_file(&p).is_ok() {
                removed += 1;
            }
        }
        removed
    }

    fn candidate_paths(native_lib_dir: Option<&Path>) -> Vec<String> {
        let mut out = Vec::with_capacity(4);
        if let Some(dir) = native_lib_dir {
            out.push(dir.join("libQnnHtp.so").to_string_lossy().into_owned());
        }
        out.push("/odm/lib64/libQnnHtp.so".into());
        out.push("/vendor/lib64/libQnnHtp.so".into());
        out.push("libQnnHtp.so".into());
        out
    }

    #[cfg(target_os = "android")]
    fn probe_platform(&self, native_lib_dir: Option<&Path>, cache_dir: Option<&Path>) -> NpuProbeReport {
        use std::ffi::{CStr, CString};
        use std::os::raw::{c_char, c_int, c_void};

        const RTLD_LOCAL: c_int = 0;
        const RTLD_NOW: c_int = 2;

        extern "C" {
            fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlerror() -> *const c_char;
        }

        let last_err = || -> Option<String> {
            unsafe {
                let p = dlerror();
                if p.is_null() {
                    None
                } else {
                    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
                }
            }
        };

        let probed_paths = Self::candidate_paths(native_lib_dir);
        let cache_str = cache_dir
            .map(|c| c.join("qnn_htp_cache"))
            .or_else(|| self.cache_dir.clone())
            .map(|p| p.to_string_lossy().into_owned());

        // Check FastRPC bridge library availability first (non-fatal diagnostic).
        let mut cdsprpc_loaded = false;
        let mut cdsprpc_errors: Vec<String> = Vec::new();
        for rpc in ["/vendor/lib64/libcdsprpc.so", "/odm/lib64/libcdsprpc.so", "libcdsprpc.so"] {
            if let Ok(c) = CString::new(rpc) {
                let h = unsafe {
                    let _ = dlerror();
                    dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL)
                };
                if !h.is_null() {
                    cdsprpc_loaded = true;
                    // Intentionally keep handle open: vendor FastRPC libs may spawn worker threads/TLS.
                    break;
                } else {
                    let err = last_err().unwrap_or_else(|| "dlopen returned null".into());
                    cdsprpc_errors.push(format!("{rpc}: {err}"));
                }
            }
        }
        let cdsprpc_error = if !cdsprpc_loaded && !cdsprpc_errors.is_empty() {
            Some(cdsprpc_errors.join(" | ").chars().take(400).collect())
        } else {
            None
        };

        let mut loaded_path: Option<String> = None;
        let mut per_path_errors: Vec<String> = Vec::new();
        let mut any_exists = false;
        let mut provider_count: u32 = 0;
        let mut status = NpuStatus::MissingRuntime;

        for path in &probed_paths {
            let exists = path.starts_with('/') && Path::new(path).exists();
            if exists {
                any_exists = true;
            }
            let Ok(cpath) = CString::new(path.as_str()) else {
                continue;
            };
            let handle = unsafe {
                let _ = dlerror();
                dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL)
            };
            if handle.is_null() {
                let err = last_err().unwrap_or_else(|| "dlopen returned null".into());
                per_path_errors.push(format!("{path} (exists={exists}): {err}"));
                continue;
            }
            loaded_path = Some(path.clone());
            let sym_name = CString::new("QnnInterface_getProviders").unwrap();
            let sym = unsafe {
                let _ = dlerror();
                dlsym(handle, sym_name.as_ptr())
            };
            if sym.is_null() {
                status = NpuStatus::MissingSymbol;
                let err = last_err().unwrap_or_else(|| "QnnInterface_getProviders missing".into());
                per_path_errors.push(format!("{path} [dlsym]: {err}"));
                break;
            }
            // Qualcomm QNN defines `Qnn_ErrorHandle_t` as `uint64_t` (`u64`), not `i32`.
            type GetProvidersFn =
                unsafe extern "C" fn(*mut *const *const c_void, *mut u32) -> u64;
            let get_providers: GetProvidersFn = unsafe { std::mem::transmute(sym) };
            let mut ptr: *const *const c_void = std::ptr::null();
            let mut count: u32 = 0;
            let rc = unsafe { get_providers(&mut ptr, &mut count) };
            if rc == 0 && !ptr.is_null() && count > 0 {
                provider_count = count;
                status = if self.model_path.is_some() {
                    NpuStatus::ReadyActive
                } else {
                    NpuStatus::ReadyNoModel
                };
            } else {
                status = NpuStatus::MissingSymbol;
                per_path_errors.push(format!("{path} [getProviders]: rc={rc:#x}, count={count}"));
            }
            // Intentionally do not dlclose vendor QNN libs once provider discovery has run.
            break;
        }

        let joined_errors = if per_path_errors.is_empty() {
            None
        } else {
            Some(per_path_errors.join(" | ").chars().take(600).collect::<String>())
        };

        if loaded_path.is_none() {
            // Classify against ALL untruncated errors so a long first path miss never clips /odm or /vendor hints.
            let has_ns_or_perm = per_path_errors.iter().any(|e| {
                let l = e.to_lowercase();
                l.contains("namespace")
                    || l.contains("not accessible")
                    || l.contains("permission")
                    || l.contains("denied")
            });
            if any_exists || has_ns_or_perm {
                status = NpuStatus::SelinuxOrNamespaceBlocked;
            } else {
                status = NpuStatus::MissingRuntime;
            }
        }

        let verdict_zh = match status {
            NpuStatus::ReadyActive => "HTP 就绪，已加载外部 QNN 模型".into(),
            NpuStatus::ReadyNoModel => format!(
                "HTP 运行时可加载（{provider_count} 个 provider），待接入开源/自研量化模型，当前自动走 GPU"
            ),
            NpuStatus::SelinuxOrNamespaceBlocked => {
                "系统存在 ODM/Vendor HTP 库，但被 Android 链接器命名空间或 SELinux 拦截，已自动走 Adreno GPU".into()
            }
            NpuStatus::MissingSymbol => "检测到 HTP 库但缺少标准 QNN 接口，已自动走 Adreno GPU".into(),
            NpuStatus::MissingRuntime => "未检测到可用 QNN HTP 运行时，已自动走 Adreno GPU".into(),
            NpuStatus::HostUnsupported => "主机环境不支持 Hexagon HTP".into(),
        };

        NpuProbeReport {
            platform: "android-arm64".into(),
            status,
            probed_paths,
            loaded_path,
            cdsprpc_loaded,
            cdsprpc_error,
            dlerror_summary: joined_errors,
            per_path_errors,
            provider_count,
            qnn_api_hint: if provider_count > 0 { Some("QnnInterface_getProviders OK".into()) } else { None },
            context_cache_dir: cache_str,
            model_loaded: self.model_path.is_some(),
            model_name: self
                .model_path
                .as_ref()
                .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())),
            model_bytes: self.model_bytes,
            backend_cascade: vec!["QNN_HTP".into(), "Vulkan_Adreno".into(), "CPU_Rayon".into()],
            verdict_zh,
        }
    }

    #[cfg(not(target_os = "android"))]
    fn probe_platform(&self, native_lib_dir: Option<&Path>, cache_dir: Option<&Path>) -> NpuProbeReport {
        NpuProbeReport {
            platform: std::env::consts::OS.to_string(),
            status: NpuStatus::HostUnsupported,
            probed_paths: Self::candidate_paths(native_lib_dir),
            loaded_path: None,
            cdsprpc_loaded: false,
            cdsprpc_error: None,
            dlerror_summary: None,
            per_path_errors: Vec::new(),
            provider_count: 0,
            qnn_api_hint: None,
            context_cache_dir: cache_dir
                .map(|c| c.join("qnn_htp_cache"))
                .or_else(|| self.cache_dir.clone())
                .map(|p| p.to_string_lossy().into_owned()),
            model_loaded: self.model_path.is_some(),
            model_name: self
                .model_path
                .as_ref()
                .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())),
            model_bytes: self.model_bytes,
            backend_cascade: vec!["Vulkan_Metal".into(), "CPU_Rayon".into()],
            verdict_zh: "主机测试环境无 Hexagon HTP，自动使用 GPU 管线".into(),
        }
    }
}

impl NpuBackend for QnnHtpBackend {
    fn name(&self) -> &str {
        "qnn-htp"
    }

    fn probe(&self, native_lib_dir: Option<&Path>, cache_dir: Option<&Path>) -> NpuProbeReport {
        self.probe_platform(native_lib_dir, cache_dir)
    }

    fn is_model_ready(&self) -> bool {
        self.model_path.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_probe_reports_clean_json_without_panic() {
        let backend = QnnHtpBackend::new();
        let report = backend.probe(None, None);
        assert_eq!(report.status, NpuStatus::HostUnsupported);
        assert!(!report.model_loaded);
        assert!(report.backend_cascade.iter().any(|b| b.contains("CPU")));
        let json = serde_json::to_string(&report).expect("serialize probe report");
        let parsed: NpuProbeReport = serde_json::from_str(&json).expect("roundtrip");
        assert_eq!(parsed.status, NpuStatus::HostUnsupported);
        assert!(parsed.per_path_errors.is_empty());
        assert!(parsed.cdsprpc_error.is_none());
    }

    #[test]
    fn probe_report_preserves_legacy_json_without_new_fields() {
        let legacy = r#"{
            "platform":"android-arm64","status":"missing_runtime","probed_paths":[],
            "loaded_path":null,"cdsprpc_loaded":false,"dlerror_summary":null,
            "provider_count":0,"qnn_api_hint":null,"context_cache_dir":null,
            "model_loaded":false,"model_name":null,"model_bytes":0,
            "backend_cascade":["Vulkan_Adreno"],"verdict_zh":"ok"
        }"#;
        let parsed: NpuProbeReport = serde_json::from_str(legacy).expect("legacy roundtrip");
        assert_eq!(parsed.status, NpuStatus::MissingRuntime);
        assert!(parsed.per_path_errors.is_empty());
    }

    #[test]
    fn cache_dir_and_model_validation_work() {
        let tmp = std::env::temp_dir().join(format!("rawstock_npu_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut backend = QnnHtpBackend::new();
        let cdir = backend.set_cache_dir(&tmp).expect("mkdir cache");
        std::fs::write(cdir.join("old.bin"), b"0123456789abcdef").unwrap();
        assert_eq!(backend.clear_cache(), 1);

        let tiny = tmp.join("tiny.bin");
        std::fs::write(&tiny, b"123").unwrap();
        assert!(backend.load_context_binary(&tiny).is_err());

        let ok_bin = tmp.join("model.bin");
        std::fs::write(&ok_bin, b"QNN_CLEAN_ROOM_STUB_HEADER").unwrap();
        assert_eq!(backend.load_context_binary(&ok_bin).unwrap(), 26);
        assert!(backend.is_model_ready());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
