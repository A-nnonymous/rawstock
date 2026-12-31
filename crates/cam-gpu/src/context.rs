//! `GpuContext` lifecycle, Vulkan/Metal pipeline cache, lazy FP16/align pipelines, and shared dispatch helpers.

use crate::arena::{GpuBufferArena, PyrBindGroups, StripeIoHandles};
use crate::optics_plan::{OpticsConfig, OpticsPlanStep, OpticsStageKind, OpticsStagePayload};
use crate::pass2::{ensure_lut_tex, ensure_shaper_1d_buf, Pass2Config};
use crate::shaders::{
    BURST_ALIGN_GPU, BURST_MERGE_DCT_WIENER, BURST_MERGE_DCT_WIENER_F16, BURST_WARP_SRC,
    BURST_WARP_SRC_F16, CHROMA_MACRO_PYR,
    CHROMA_MACRO_PYR_F16, LOCAL_LAPLACIAN_OPTICS_MONO, LOCAL_LAPLACIAN_OPTICS_MONO_F16,
    OPTICS_DENOISE_ATROUS, OPTICS_DENOISE_ATROUS_F16, OPTICS_DENOISE_STEP1,
    OPTICS_DENOISE_STEP1_F16, OPTICS_LC_PSF, OPTICS_LC_PSF_F16, OPTICS_PSF_ONLY,
    OPTICS_PSF_ONLY_F16, OPTICS_TCA, OPTICS_TCA_F16, PASS1_MONO_RCD_F16, PASS1_MONO_RCD_F32,
    PASS1_RCD_OPPOSED_F16, PASS1_RCD_OPPOSED_F32, PASS2_COLOR_DRT_LUT, PASS2_COLOR_DRT_LUT_F16,
    PASS2_MONO_DRT_LUT, PASS2_MONO_DRT_LUT_F16, SR2X_GATHER_ANISO, SR2X_GATHER_ANISO_F16,
    SR2X_GATHER_ANISO_MONO, SR2X_GATHER_ANISO_MONO_F16,
};
use crate::stripe::{
    ensure_readback_slot, unpack_rgba_to_rgb8, StripePassEncoder, TimestampSlot,
    STAGE_OPTICS_MACRO_PYR,
};
use cam_core::{CamError, CamResult};
use cam_lut::Lut3D;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// 3-state FP16 compute policy (`AUTO` runs a one-time ~15ms 256×256 parity self-test;
/// `ULTRA` uses hybrid FP16 compute when verified, while steep monochrome LUTs unconditionally lock FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum F16Policy {
    Auto = 0,
    ForceF16 = 1,
    ForceF32 = 2,
}

impl F16Policy {
    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "FORCE_F16" | "F16" | "ON" | "TRUE" => Self::ForceF16,
            "FORCE_F32" | "F32" | "OFF" | "FALSE" => Self::ForceF32,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::ForceF16 => "FORCE_F16",
            Self::ForceF32 => "FORCE_F32",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct F16SelfTestReport {
    pub passed: bool,
    pub f16_supported: bool,
    pub max_lsb_diff: u32,
    pub psnr_db: f32,
    pub elapsed_us: u64,
    pub driver_stamp: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct F16BenchmarkReport {
    pub f16_supported: bool,
    pub f32_gpu_us: u64,
    pub f16_gpu_us: u64,
    pub f32_hw_us: u64,
    pub f16_hw_us: u64,
    pub speedup_pct: f32,
    pub psnr_db: f32,
    pub max_lsb_diff: u32,
    pub p9999_lsb_diff: u32,
    pub gt2_lsb_ppm: f32,
    pub mean_abs_diff: f32,
    pub chroma_snr_delta_db: f32,
    pub recommended_f16: bool,
    pub verdict_zh: String,
}

#[derive(Debug, Clone)]
pub struct GpuHardwareProfile {
    pub backend: String,
    pub adapter_name: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub supports_f16: bool,
    pub f16_gate_reason: String,
    pub supports_pipeline_cache: bool,
    pub supports_timestamp_query: bool,
    pub timestamp_period_ns: f32,
    pub pipeline_cache_bytes: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub arena_bytes: u64,
    pub arena_breakdown: Vec<(&'static str, u64)>,
}

pub(crate) struct F16Pipelines {
    pub(crate) pass1: wgpu::ComputePipeline,
    pub(crate) optics_tca: wgpu::ComputePipeline,
    pub(crate) optics_denoise_step1: wgpu::ComputePipeline,
    pub(crate) optics_denoise_atrous: wgpu::ComputePipeline,
    pub(crate) optics_lc_psf: wgpu::ComputePipeline,
    pub(crate) optics_psf_only: wgpu::ComputePipeline,
    pub(crate) pyr_down: wgpu::ComputePipeline,
    pub(crate) pyr_atrous: wgpu::ComputePipeline,
    pub(crate) pyr_jbu: wgpu::ComputePipeline,
    pub(crate) pass2: wgpu::ComputePipeline,
}

pub(crate) struct MonoPipelines {
    pub(crate) pass1: wgpu::ComputePipeline,
    pub(crate) mono_warp: wgpu::ComputePipeline,
    pub(crate) mono_detail: wgpu::ComputePipeline,
    pub(crate) pass2: wgpu::ComputePipeline,
}

/// Shared lock preventing `vkGetPipelineCacheData` (`pc.get_data()`) from racing concurrent
/// `vkCreateComputePipelines` calls on the shared `wgpu::PipelineCache` (Vulkan requires external
/// synchronization for `vkGetPipelineCacheData`). Pipeline creations take `read()` so they stay
/// 100% concurrent; `persist_pipeline_cache` takes `try_write()` so it never stalls captures.
static PIPELINE_CACHE_RW: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[inline]
fn create_cached_compute_pipeline(
    device: &wgpu::Device,
    desc: &wgpu::ComputePipelineDescriptor<'_>,
) -> wgpu::ComputePipeline {
    let _pc_r = PIPELINE_CACHE_RW.read().unwrap_or_else(|e| e.into_inner());
    device.create_compute_pipeline(desc)
}

fn write_init_stage(cache_path: Option<&Path>, stage: &str) {
    if let Some(dir) = cache_path.and_then(|p| p.parent()) {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("rawstock_init_stage.txt"), stage.as_bytes());
    }
}

/// Reusable `wgpu 31` compute context (Vulkan on Android Adreno 840, Metal on Apple Silicon).
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub backend_name: String,
    pub supports_f16: bool,
    pub f16_gate_reason: String,
    pub supports_pipeline_cache: bool,
    pub supports_timestamp_query: bool,
    pub(crate) timestamp_period_ns: f32,
    pub(crate) cache_path: Option<PathBuf>,
    pub(crate) pipeline_cache: Option<wgpu::PipelineCache>,
    pub(crate) profiling_enabled: AtomicBool,
    pub(crate) use_f16_compute: AtomicBool,
    pub(crate) f16_policy_raw: AtomicU8,
    pub(crate) pass1_bgl: wgpu::BindGroupLayout,
    pub(crate) pass1_f32_pipeline: wgpu::ComputePipeline,
    pub(crate) optics_bgl: wgpu::BindGroupLayout,
    pub(crate) optics_tca_pipeline: wgpu::ComputePipeline,
    pub(crate) optics_denoise_step1_pipeline: wgpu::ComputePipeline,
    pub(crate) optics_denoise_atrous_pipeline: wgpu::ComputePipeline,
    pub(crate) optics_lc_psf_pipeline: wgpu::ComputePipeline,
    pub(crate) optics_psf_only_pipeline: wgpu::ComputePipeline,
    pub(crate) pyr_down_bgl: wgpu::BindGroupLayout,
    pub(crate) pyr_atrous_bgl: wgpu::BindGroupLayout,
    pub(crate) pyr_jbu_bgl: wgpu::BindGroupLayout,
    pub(crate) pyr_down_pipeline: wgpu::ComputePipeline,
    pub(crate) pyr_atrous_pipeline: wgpu::ComputePipeline,
    pub(crate) pyr_jbu_pipeline: wgpu::ComputePipeline,
    pub(crate) pass2_bgl: wgpu::BindGroupLayout,
    pub(crate) pass2_pipeline: wgpu::ComputePipeline,
    pub(crate) merge_bgl: wgpu::BindGroupLayout,
    pub(crate) sr2x_bgl: wgpu::BindGroupLayout,
    /// Lazily compiled on first multi-frame burst merge / 50MP SR2x / align call (0 ms cold-boot cost).
    pub(crate) merge_f32_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) merge_f16_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) merge_warp_f32_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) merge_warp_f16_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) sr2x_f32_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) sr2x_f16_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) sr2x_mono_f32_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) sr2x_mono_f16_lazy: OnceLock<Option<wgpu::ComputePipeline>>,
    pub(crate) align_lazy: OnceLock<Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>>,
    pub(crate) f16_pipes: OnceLock<Option<F16Pipelines>>,
    pub(crate) mono_f32_pipes: OnceLock<Option<MonoPipelines>>,
    pub(crate) mono_f16_pipes: OnceLock<Option<MonoPipelines>>,
    pub(crate) arena: Mutex<GpuBufferArena>,
}

impl GpuContext {
    pub fn new_headless() -> CamResult<Self> {
        Self::new_headless_with_cache(None)
    }

    pub fn new_headless_with_cache(cache_path: Option<&Path>) -> CamResult<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        Self::from_instance_with_cache(instance, None, cache_path)
    }

    pub fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> CamResult<Self> {
        Self::from_instance_with_cache(instance, compatible_surface, None)
    }

    pub fn from_instance_with_cache(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        cache_path: Option<&Path>,
    ) -> CamResult<Self> {
        write_init_stage(cache_path, "01:request_adapter");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| CamError::Gpu(format!("no compatible Vulkan/Metal adapter found: {e}")))?;

        let info = adapter.get_info();
        let backend_name = format!("{:?} ({})", info.backend, info.name);
        let avail_features = adapter.features();
        let mut supports_f16 = avail_features.contains(wgpu::Features::SHADER_F16);
        let mut f16_notes = Vec::new();
        let vk_probe = wgpu_hal::rawstock_get_vulkan_f16_probe();
        if !vk_probe.is_empty() {
            f16_notes.push(vk_probe.to_string());
        }
        let supports_cache = avail_features.contains(wgpu::Features::PIPELINE_CACHE);
        let supports_timestamp_query = avail_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut base_features = wgpu::Features::empty();
        if supports_cache { base_features |= wgpu::Features::PIPELINE_CACHE; }
        if supports_timestamp_query { base_features |= wgpu::Features::TIMESTAMP_QUERY; }

        let limits = adapter.limits();
        let req_desc = |features: wgpu::Features| wgpu::DeviceDescriptor {
            label: Some("rawstock-gpu"),
            required_features: features,
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Manual {
                suballocated_device_memory_block_size: (4 * 1024 * 1024)..(16 * 1024 * 1024),
            },
            trace: wgpu::Trace::Off,
            default_queue: Default::default(),
        };
        write_init_stage(cache_path, "02:request_device");
        let (device, queue) = if supports_f16 {
            match pollster::block_on(adapter.request_device(&req_desc(base_features | wgpu::Features::SHADER_F16))) {
                Ok(pair) => pair,
                Err(e) => {
                    log::warn!("SHADER_F16 request_device failed ({e}); falling back to FP32");
                    f16_notes.push(format!("request_device_fallback={e}"));
                    supports_f16 = false;
                    pollster::block_on(adapter.request_device(&req_desc(base_features)))
                        .map_err(|e2| CamError::Gpu(format!("request_device failed: {e2}")))?
                }
            }
        } else {
            f16_notes.push("adapter_no_shader_f16".into());
            pollster::block_on(adapter.request_device(&req_desc(base_features)))
                .map_err(|e| CamError::Gpu(format!("request_device failed: {e}")))?
        };

        device.on_uncaptured_error(std::sync::Arc::new(|err| {
            log::error!("wgpu uncaptured error: {err}");
        }));

        write_init_stage(cache_path, "03:pipeline_cache");
        let cached_bytes = cache_path.and_then(|p| std::fs::read(p).ok());
        let pipeline_cache = if supports_cache {
            Some(unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("rawstock-vk-cache"),
                    data: cached_bytes.as_deref(),
                    fallback: true,
                })
            })
        } else {
            None
        };

        let try_mk_pipe = |lbl: &str, src: &str, entry: &str, entries: &[wgpu::BindGroupLayoutEntry]| -> CamResult<(wgpu::BindGroupLayout, wgpu::ComputePipeline)> {
            let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(lbl),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(lbl),
                entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(lbl),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = create_cached_compute_pipeline(&device, &wgpu::ComputePipelineDescriptor {
                label: Some(lbl),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: pipeline_cache.as_ref(),
            });
            let oom_err = pollster::block_on(oom_scope.pop());
            let int_err = pollster::block_on(int_scope.pop());
            let val_err = pollster::block_on(val_scope.pop());
            if let Some(err) = oom_err.or(int_err).or(val_err) {
                return Err(CamError::Gpu(format!("pipeline '{lbl}' creation error: {err}")));
            }
            Ok((bgl, pipe))
        };

        write_init_stage(cache_path, "04:pass1_f32");
        let pass1_entries = [
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, true),
        ];
        let (pass1_bgl, pass1_f32_pipeline) = try_mk_pipe("pass1_f32", PASS1_RCD_OPPOSED_F32, "main", &pass1_entries)?;

        write_init_stage(cache_path, "05:optics_f32");
        let optics_entries = [bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)];
        let (
            optics_bgl,
            optics_tca_pipeline,
            optics_denoise_step1_pipeline,
            optics_denoise_atrous_pipeline,
            optics_lc_psf_pipeline,
            optics_psf_only_pipeline,
        ) = {
            let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("optics_split_bgl"),
                entries: &optics_entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("optics_split_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let mk_mod = |lbl: &str, src: &str, ep: &str| {
                let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(lbl),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                create_cached_compute_pipeline(&device, &wgpu::ComputePipelineDescriptor {
                    label: Some(lbl),
                    layout: Some(&pl),
                    module: &m,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                })
            };
            let p_tca = mk_mod("optics_tca", OPTICS_TCA, "optics_tca");
            let p_dn1 = mk_mod("optics_denoise_step1", OPTICS_DENOISE_STEP1, "optics_denoise_step1");
            let p_dna = mk_mod("optics_denoise_atrous", OPTICS_DENOISE_ATROUS, "optics_denoise_atrous");
            let p_lc = mk_mod("optics_lc_psf", OPTICS_LC_PSF, "optics_lc_psf");
            let p_psf = mk_mod("optics_psf_only", OPTICS_PSF_ONLY, "optics_psf_only");
            let oom_err = pollster::block_on(oom_scope.pop());
            let int_err = pollster::block_on(int_scope.pop());
            let val_err = pollster::block_on(val_scope.pop());
            if let Some(err) = oom_err.or(int_err).or(val_err) {
                return Err(CamError::Gpu(format!("optics split pipeline creation error: {err}")));
            }
            (bgl, p_tca, p_dn1, p_dna, p_lc, p_psf)
        };

        write_init_stage(cache_path, "06:pyr_f32");
        let (
            pyr_down_bgl,
            pyr_atrous_bgl,
            pyr_jbu_bgl,
            pyr_down_pipeline,
            pyr_atrous_pipeline,
            pyr_jbu_pipeline,
        ) = {
            let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("chroma_macro_pyr"),
                source: wgpu::ShaderSource::Wgsl(CHROMA_MACRO_PYR.into()),
            });
            let mk_pyr_ep = |lbl: &str, ep: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(lbl),
                    entries,
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(lbl),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let pipe = create_cached_compute_pipeline(&device, &wgpu::ComputePipelineDescriptor {
                    label: Some(lbl),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                });
                (bgl, pipe)
            };
            let (bgl_down, p_down) = mk_pyr_ep(
                "chroma_pyr_down",
                "chroma_pyr_down",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(4, false)],
            );
            let (bgl_atrous, p_atrous) = mk_pyr_ep(
                "chroma_pyr_atrous",
                "chroma_pyr_atrous",
                &[bgl_uniform(0), bgl_storage(2, true), bgl_storage(4, false)],
            );
            let (bgl_jbu, p_jbu) = mk_pyr_ep(
                "chroma_pyr_jbu",
                "chroma_pyr_jbu",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ],
            );
            let oom_err = pollster::block_on(oom_scope.pop());
            let int_err = pollster::block_on(int_scope.pop());
            let val_err = pollster::block_on(val_scope.pop());
            if let Some(err) = oom_err.or(int_err).or(val_err) {
                return Err(CamError::Gpu(format!("chroma_macro_pyr pipeline creation error: {err}")));
            }
            (bgl_down, bgl_atrous, bgl_jbu, p_down, p_atrous, p_jbu)
        };

        write_init_stage(cache_path, "07:pass2_f32");
        let pass2_entries = [
            bgl_uniform(0),
            bgl_storage(1, true),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            bgl_storage(3, false),
            bgl_storage(4, false),
            bgl_storage(5, true),
            bgl_storage(6, true),
        ];
        let (pass2_bgl, pass2_pipeline) = try_mk_pipe("pass2_color_drt_lut", PASS2_COLOR_DRT_LUT, "main", &pass2_entries)?;

        let merge_entries = [bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, true), bgl_storage(3, true), bgl_storage(4, false)];
        let merge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("burst_merge_dct_wiener"),
            entries: &merge_entries,
        });

        let sr2x_entries = [
            bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, true),
            bgl_storage(3, true), bgl_storage(4, true), bgl_storage(5, true), bgl_storage(6, false),
        ];
        let sr2x_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sr2x_gather_aniso"),
            entries: &sr2x_entries,
        });

        let f16_gate_reason = f16_notes.join(" | ");
        write_init_stage(cache_path, "08:persist_cache");
        Self::persist_pipeline_cache(pipeline_cache.as_ref(), cache_path);

        let timestamp_period_ns = if supports_timestamp_query {
            let p = queue.get_timestamp_period();
            if p.is_finite() && p > 0.0 { p } else { 0.0 }
        } else {
            0.0
        };
        write_init_stage(cache_path, "09:arena_new");
        let arena = Mutex::new(GpuBufferArena::new(&device));
        write_init_stage(cache_path, "10:done");
        Ok(Self {
            instance, adapter, device, queue, backend_name, supports_f16, f16_gate_reason,
            supports_pipeline_cache: supports_cache,
            supports_timestamp_query: supports_timestamp_query && timestamp_period_ns > 0.0,
            timestamp_period_ns,
            cache_path: cache_path.map(|p| p.to_path_buf()),
            pipeline_cache,
            profiling_enabled: AtomicBool::new(false),
            use_f16_compute: AtomicBool::new(false),
            f16_policy_raw: AtomicU8::new(F16Policy::ForceF32 as u8),
            pass1_bgl, pass1_f32_pipeline,
            optics_bgl, optics_tca_pipeline, optics_denoise_step1_pipeline, optics_denoise_atrous_pipeline,
            optics_lc_psf_pipeline, optics_psf_only_pipeline,
            pyr_down_bgl, pyr_atrous_bgl, pyr_jbu_bgl,
            pyr_down_pipeline, pyr_atrous_pipeline, pyr_jbu_pipeline,
            pass2_bgl, pass2_pipeline,
            merge_bgl,
            sr2x_bgl,
            merge_f32_lazy: OnceLock::new(),
            merge_f16_lazy: OnceLock::new(),
            merge_warp_f32_lazy: OnceLock::new(),
            merge_warp_f16_lazy: OnceLock::new(),
            sr2x_f32_lazy: OnceLock::new(),
            sr2x_f16_lazy: OnceLock::new(),
            sr2x_mono_f32_lazy: OnceLock::new(),
            sr2x_mono_f16_lazy: OnceLock::new(),
            align_lazy: OnceLock::new(),
            f16_pipes: OnceLock::new(),
            mono_f32_pipes: OnceLock::new(),
            mono_f16_pipes: OnceLock::new(),
            arena,
        })
    }

    pub(crate) fn persist_pipeline_cache(pc: Option<&wgpu::PipelineCache>, cache_path: Option<&Path>) {
        static PERSIST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static PERSIST_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if let (Some(pc), Some(p)) = (pc, cache_path) {
            let data = {
                let Ok(_pc_w) = PIPELINE_CACHE_RW.try_write() else {
                    return;
                };
                pc.get_data()
            };
            if let Some(data) = data {
                let path = p.to_path_buf();
                let my_seq = PERSIST_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                let _ = std::thread::Builder::new()
                    .name("rawstock-vk-cache".into())
                    .spawn(move || {
                        let _guard = PERSIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        if PERSIST_SEQ.load(std::sync::atomic::Ordering::SeqCst) != my_seq {
                            return;
                        }
                        if let Some(parent) = path.parent() {
                            let _ = std::fs::create_dir_all(parent);
                            if let Ok(rd) = std::fs::read_dir(parent) {
                                let keep = path.file_name();
                                for ent in rd.flatten() {
                                    let fname = ent.file_name();
                                    let s = fname.to_string_lossy();
                                    if s.starts_with("rawstock_vk_pipeline_")
                                        && (s.ends_with(".bin") || s.ends_with(".tmp"))
                                        && Some(fname.as_os_str()) != keep
                                    {
                                        let _ = std::fs::remove_file(ent.path());
                                    }
                                }
                            }
                        }
                        let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), my_seq));
                        if std::fs::write(&tmp, &data).is_ok() {
                            if std::fs::rename(&tmp, &path).is_err() {
                                let _ = std::fs::remove_file(&tmp);
                            }
                        } else {
                            let _ = std::fs::remove_file(&tmp);
                        }
                    });
            }
        }
    }

    pub(crate) fn get_align_pipeline(&self) -> CamResult<&(wgpu::BindGroupLayout, wgpu::ComputePipeline)> {
        self.align_lazy
            .get_or_init(|| {
                let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
                let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("burst_align_gpu"),
                    source: wgpu::ShaderSource::Wgsl(BURST_ALIGN_GPU.into()),
                });
                let entries = [
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, false),
                ];
                let bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("burst_align_gpu"),
                    entries: &entries,
                });
                let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("burst_align_gpu"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let pipe = create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                    label: Some("burst_align_gpu"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: self.pipeline_cache.as_ref(),
                });
                let err = pollster::block_on(oom_scope.pop())
                    .or(pollster::block_on(int_scope.pop()))
                    .or(pollster::block_on(val_scope.pop()));
                if let Some(e) = err {
                    log::warn!("lazy burst_align_gpu pipeline creation error: {e}");
                    return None;
                }
                Self::persist_pipeline_cache(self.pipeline_cache.as_ref(), self.cache_path.as_deref());
                Some((bgl, pipe))
            })
            .as_ref()
            .ok_or_else(|| CamError::Gpu("burst_align_gpu pipeline unavailable".into()))
    }

    pub(crate) fn get_f16_pipes(&self) -> Option<&F16Pipelines> {
        if !self.supports_f16 {
            return None;
        }
        self.f16_pipes
            .get_or_init(|| {
                let mk = |lbl: &str, src: &str, entry: &str, bgl: &wgpu::BindGroupLayout| -> Option<wgpu::ComputePipeline> {
                    let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                    let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(lbl),
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    });
                    let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(lbl),
                        bind_group_layouts: &[Some(bgl)],
                        immediate_size: 0,
                    });
                    let pipe = create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                        label: Some(lbl),
                        layout: Some(&pl),
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: self.pipeline_cache.as_ref(),
                    });
                    let err = pollster::block_on(oom_scope.pop())
                        .or(pollster::block_on(int_scope.pop()))
                        .or(pollster::block_on(val_scope.pop()));
                    if let Some(err) = err {
                        log::warn!("lazy f16 pipeline '{lbl}' fallback to f32: {err}");
                        return None;
                    }
                    Some(pipe)
                };
                let pass1 = mk("pass1_f16", PASS1_RCD_OPPOSED_F16, "main", &self.pass1_bgl)?;
                let (
                    optics_tca,
                    optics_denoise_step1,
                    optics_denoise_atrous,
                    optics_lc_psf,
                    optics_psf_only,
                ) = {
                    let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                    let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("optics_split_f16_pl"),
                        bind_group_layouts: &[Some(&self.optics_bgl)],
                        immediate_size: 0,
                    });
                    let mk_mod = |lbl: &str, src: &str, ep: &str| {
                        let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(lbl),
                            source: wgpu::ShaderSource::Wgsl(src.into()),
                        });
                        create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                            label: Some(lbl),
                            layout: Some(&pl),
                            module: &m,
                            entry_point: Some(ep),
                            compilation_options: Default::default(),
                            cache: self.pipeline_cache.as_ref(),
                        })
                    };
                    let p_tca = mk_mod("optics_tca_f16", OPTICS_TCA_F16, "optics_tca");
                    let p_dn1 = mk_mod("optics_denoise_step1_f16", OPTICS_DENOISE_STEP1_F16, "optics_denoise_step1");
                    let p_dna = mk_mod("optics_denoise_atrous_f16", OPTICS_DENOISE_ATROUS_F16, "optics_denoise_atrous");
                    let p_lc = mk_mod("optics_lc_psf_f16", OPTICS_LC_PSF_F16, "optics_lc_psf");
                    let p_psf = mk_mod("optics_psf_only_f16", OPTICS_PSF_ONLY_F16, "optics_psf_only");
                    let err = pollster::block_on(oom_scope.pop())
                        .or(pollster::block_on(int_scope.pop()))
                        .or(pollster::block_on(val_scope.pop()));
                    if let Some(e) = err {
                        log::warn!("lazy f16 optics split fallback to f32: {e}");
                        return None;
                    }
                    (p_tca, p_dn1, p_dna, p_lc, p_psf)
                };
                let (pyr_down, pyr_atrous, pyr_jbu) = {
                    let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                    let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("chroma_macro_pyr_f16"),
                        source: wgpu::ShaderSource::Wgsl(CHROMA_MACRO_PYR_F16.into()),
                    });
                    let mk_ep = |lbl: &str, ep: &str, bgl: &wgpu::BindGroupLayout| {
                        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some(lbl),
                            bind_group_layouts: &[Some(bgl)],
                            immediate_size: 0,
                        });
                        create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                            label: Some(lbl),
                            layout: Some(&pl),
                            module: &module,
                            entry_point: Some(ep),
                            compilation_options: Default::default(),
                            cache: self.pipeline_cache.as_ref(),
                        })
                    };
                    let pd = mk_ep("chroma_pyr_down_f16", "chroma_pyr_down", &self.pyr_down_bgl);
                    let pa = mk_ep("chroma_pyr_atrous_f16", "chroma_pyr_atrous", &self.pyr_atrous_bgl);
                    let pj = mk_ep("chroma_pyr_jbu_f16", "chroma_pyr_jbu", &self.pyr_jbu_bgl);
                    let err = pollster::block_on(oom_scope.pop())
                        .or(pollster::block_on(int_scope.pop()))
                        .or(pollster::block_on(val_scope.pop()));
                    if let Some(e) = err {
                        log::warn!("lazy f16 chroma_macro_pyr fallback to f32: {e}");
                        return None;
                    }
                    (pd, pa, pj)
                };
                let pass2 = mk("pass2_f16", PASS2_COLOR_DRT_LUT_F16, "main", &self.pass2_bgl)?;
                Self::persist_pipeline_cache(self.pipeline_cache.as_ref(), self.cache_path.as_deref());
                Some(F16Pipelines {
                    pass1, optics_tca, optics_denoise_step1, optics_denoise_atrous,
                    optics_lc_psf, optics_psf_only,
                    pyr_down, pyr_atrous, pyr_jbu, pass2,
                })
            })
            .as_ref()
    }

    pub fn set_use_f16_compute(&self, enabled: bool) {
        let ok = enabled && self.supports_f16 && self.get_f16_pipes().is_some();
        self.use_f16_compute.store(ok, Ordering::Relaxed);
    }

    pub fn is_using_f16_compute(&self) -> bool {
        self.use_f16_compute.load(Ordering::Relaxed)
            && self.supports_f16
            && self.get_f16_pipes().is_some()
    }

    pub fn set_f16_policy(&self, policy: F16Policy, auto_verified_ok: bool) {
        self.f16_policy_raw.store(policy as u8, Ordering::Relaxed);
        let want = match policy {
            F16Policy::Auto => self.supports_f16 && auto_verified_ok,
            F16Policy::ForceF16 => self.supports_f16,
            F16Policy::ForceF32 => false,
        };
        let enable = want && self.get_f16_pipes().is_some();
        self.use_f16_compute.store(enable, Ordering::Relaxed);
    }

    pub fn f16_policy(&self) -> F16Policy {
        match self.f16_policy_raw.load(Ordering::Relaxed) {
            0 => F16Policy::Auto,
            1 => F16Policy::ForceF16,
            _ => F16Policy::ForceF32,
        }
    }

    pub fn driver_stamp(&self) -> String {
        let info = self.adapter.get_info();
        format!("{}|{}|{:x}:{:x}", info.name, info.driver_info, info.vendor, info.device)
    }

    #[inline]
    pub(crate) fn active_pass1(&self, force_fp32: bool) -> &wgpu::ComputePipeline {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self.get_f16_pipes() {
                return &p.pass1;
            }
        }
        &self.pass1_f32_pipeline
    }

    fn build_mono_pipes(&self, use_f16: bool) -> Option<MonoPipelines> {
        if use_f16 && !self.supports_f16 {
            return None;
        }
        let tag = if use_f16 { "mono_f16" } else { "mono_f32" };
        write_init_stage(self.cache_path.as_deref(), &format!("lazy:{tag}"));
        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mk_pipe = |lbl: &str, src: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(lbl),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(lbl),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                label: Some(lbl),
                layout: Some(&pl),
                module: &m,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: self.pipeline_cache.as_ref(),
            })
        };
        let (p1_src, opt_src, p2_src) = if use_f16 {
            (PASS1_MONO_RCD_F16, LOCAL_LAPLACIAN_OPTICS_MONO_F16, PASS2_MONO_DRT_LUT_F16)
        } else {
            (PASS1_MONO_RCD_F32, LOCAL_LAPLACIAN_OPTICS_MONO, PASS2_MONO_DRT_LUT)
        };
        let pass1 = mk_pipe(&format!("pass1_{tag}"), p1_src, "main", &self.pass1_bgl);
        let opt_mod = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("optics_{tag}")),
            source: wgpu::ShaderSource::Wgsl(opt_src.into()),
        });
        let opt_pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("optics_{tag}")),
            bind_group_layouts: &[Some(&self.optics_bgl)],
            immediate_size: 0,
        });
        let mk_opt_ep = |ep: &str| {
            create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{ep}_{tag}")),
                layout: Some(&opt_pl),
                module: &opt_mod,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: self.pipeline_cache.as_ref(),
            })
        };
        let mono_warp = mk_opt_ep("mono_warp");
        let mono_detail = mk_opt_ep("mono_detail");
        let pass2 = mk_pipe(&format!("pass2_{tag}"), p2_src, "main", &self.pass2_bgl);
        let err = pollster::block_on(oom_scope.pop())
            .or(pollster::block_on(int_scope.pop()))
            .or(pollster::block_on(val_scope.pop()));
        if let Some(e) = err {
            log::warn!("lazy pipeline bundle '{tag}' creation error: {e}");
            write_init_stage(self.cache_path.as_deref(), &format!("lazy:{tag}:err"));
            return None;
        }
        Self::persist_pipeline_cache(self.pipeline_cache.as_ref(), self.cache_path.as_deref());
        write_init_stage(self.cache_path.as_deref(), &format!("lazy:{tag}:ok"));
        Some(MonoPipelines { pass1, mono_warp, mono_detail, pass2 })
    }

    pub(crate) fn is_mono_f16_active(&self, force_fp32: bool) -> bool {
        !force_fp32
            && self.is_using_f16_compute()
            && self.mono_f16_pipes.get().is_some_and(Option::is_some)
    }

    pub(crate) fn is_sr2x_mono_f16_active(&self, force_fp32: bool) -> bool {
        self.is_mono_f16_active(force_fp32)
            && self.sr2x_mono_f16_lazy.get().is_some_and(Option::is_some)
    }

    pub(crate) fn active_mono_pipes(&self, force_fp32: bool) -> CamResult<&MonoPipelines> {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self.mono_f16_pipes.get_or_init(|| self.build_mono_pipes(true)).as_ref() {
                return Ok(p);
            }
        }
        self.mono_f32_pipes
            .get_or_init(|| self.build_mono_pipes(false))
            .as_ref()
            .ok_or_else(|| CamError::Gpu("Mono Pro FP32 pipelines failed to compile".into()))
    }

    pub(crate) fn active_mono_sr2x(&self, force_fp32: bool) -> CamResult<&wgpu::ComputePipeline> {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self
                .sr2x_mono_f16_lazy
                .get_or_init(|| self.build_lazy_single_pipe("sr2x_mono_f16", SR2X_GATHER_ANISO_MONO_F16, &self.sr2x_bgl))
                .as_ref()
            {
                return Ok(p);
            }
        }
        self.sr2x_mono_f32_lazy
            .get_or_init(|| self.build_lazy_single_pipe("sr2x_gather_aniso_mono", SR2X_GATHER_ANISO_MONO, &self.sr2x_bgl))
            .as_ref()
            .ok_or_else(|| CamError::Gpu("Mono SR2x FP32 pipeline failed to compile".into()))
    }

    #[inline]
    pub(crate) fn active_optics(&self, kind: OpticsStageKind, force_fp32: bool) -> &wgpu::ComputePipeline {
        if matches!(kind, OpticsStageKind::MonoWarp | OpticsStageKind::MonoDetail) {
            if let Ok(mp) = self.active_mono_pipes(force_fp32) {
                return match kind {
                    OpticsStageKind::MonoWarp => &mp.mono_warp,
                    OpticsStageKind::MonoDetail => &mp.mono_detail,
                    _ => unreachable!(),
                };
            }
        }
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self.get_f16_pipes() {
                return match kind {
                    OpticsStageKind::Tca | OpticsStageKind::MonoWarp => &p.optics_tca,
                    OpticsStageKind::DenoiseStep1 => &p.optics_denoise_step1,
                    OpticsStageKind::DenoiseAtrous => &p.optics_denoise_atrous,
                    OpticsStageKind::ChromaMacroPyr => unreachable!("ChromaMacroPyr uses active_chroma_pyr"),
                    OpticsStageKind::LcPsf | OpticsStageKind::MonoDetail => &p.optics_lc_psf,
                    OpticsStageKind::PsfOnly => &p.optics_psf_only,
                };
            }
        }
        match kind {
            OpticsStageKind::Tca | OpticsStageKind::MonoWarp => &self.optics_tca_pipeline,
            OpticsStageKind::DenoiseStep1 => &self.optics_denoise_step1_pipeline,
            OpticsStageKind::DenoiseAtrous => &self.optics_denoise_atrous_pipeline,
            OpticsStageKind::ChromaMacroPyr => unreachable!("ChromaMacroPyr uses active_chroma_pyr"),
            OpticsStageKind::LcPsf | OpticsStageKind::MonoDetail => &self.optics_lc_psf_pipeline,
            OpticsStageKind::PsfOnly => &self.optics_psf_only_pipeline,
        }
    }

    #[inline]
    pub(crate) fn active_chroma_pyr(
        &self,
        force_fp32: bool,
    ) -> (&wgpu::ComputePipeline, &wgpu::ComputePipeline, &wgpu::ComputePipeline) {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self.get_f16_pipes() {
                return (&p.pyr_down, &p.pyr_atrous, &p.pyr_jbu);
            }
        }
        (&self.pyr_down_pipeline, &self.pyr_atrous_pipeline, &self.pyr_jbu_pipeline)
    }

    pub(crate) fn build_pyr_bgs(
        &self,
        unis: &[wgpu::Buffer; 5],
        src_inter: &wgpu::Buffer,
        dst_inter: &wgpu::Buffer,
        pyr_orig: &wgpu::Buffer,
        pyr_a: &wgpu::Buffer,
        pyr_b: &wgpu::Buffer,
    ) -> PyrBindGroups {
        // v2.3.0 A6d: `down` writes `pyr_orig` ONCE and `atrous_1` reads `pyr_orig` directly,
        // eliminating a full dead coarse-pyramid write pass into `pyr_a` on every stripe (0-LSB exact).
        let down = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-pyr-down"),
            layout: &self.pyr_down_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: unis[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_inter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pyr_orig.as_entire_binding() },
            ],
        });
        let mk_atrous = |lbl: &str, u: &wgpu::Buffer, inp: &wgpu::Buffer, out: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(lbl),
                layout: &self.pyr_atrous_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: inp.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
                ],
            })
        };
        let atrous_1 = mk_atrous("bg-pyr-a1", &unis[1], pyr_orig, pyr_b);
        let atrous_2 = mk_atrous("bg-pyr-a2", &unis[2], pyr_b, pyr_a);
        let atrous_4 = mk_atrous("bg-pyr-a4", &unis[3], pyr_a, pyr_b);
        let jbu = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-pyr-jbu"),
            layout: &self.pyr_jbu_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: unis[4].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_inter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pyr_orig.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pyr_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst_inter.as_entire_binding() },
            ],
        });
        PyrBindGroups { down, atrous_1, atrous_2, atrous_4, jbu }
    }

    pub(crate) fn write_plan_uniforms(
        &self,
        plan: &[OpticsPlanStep],
        opt_unis: &[wgpu::Buffer; 7],
        pyr_unis: &[wgpu::Buffer; 5],
    ) {
        for (si, step) in plan.iter().enumerate() {
            match &step.payload {
                OpticsStagePayload::Standard(u) => {
                    self.queue.write_buffer(&opt_unis[si], 0, bytemuck::bytes_of(u));
                }
                OpticsStagePayload::MacroPyr { unis, .. } => {
                    for (pi, pu) in unis.iter().enumerate() {
                        self.queue.write_buffer(&pyr_unis[pi], 0, bytemuck::bytes_of(pu));
                    }
                }
            }
        }
    }

    fn encode_optics_step(
        &self,
        cp: &mut wgpu::ComputePass<'_>,
        si: usize,
        step: &OpticsPlanStep,
        bgo_stages: &[wgpu::BindGroup],
        pyr_bgs: Option<&PyrBindGroups>,
        wg_x_ext: u32,
        force_fp32: bool,
    ) {
        match &step.payload {
            OpticsStagePayload::Standard(_) => {
                cp.set_pipeline(self.active_optics(step.kind, force_fp32));
                cp.set_bind_group(0, &bgo_stages[si], &[]);
                cp.dispatch_workgroups(wg_x_ext, step.out_y_h.div_ceil(16), 1);
            }
            OpticsStagePayload::MacroPyr { coarse_w, coarse_h, .. } => {
                if let Some(pbg) = pyr_bgs {
                    let cwg_x = coarse_w.div_ceil(16);
                    let cwg_y = coarse_h.div_ceil(16);
                    let (p_down, p_atrous, p_jbu) = self.active_chroma_pyr(force_fp32);
                    cp.set_pipeline(p_down);
                    cp.set_bind_group(0, &pbg.down, &[]);
                    cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                    cp.set_pipeline(p_atrous);
                    cp.set_bind_group(0, &pbg.atrous_1, &[]);
                    cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                    cp.set_bind_group(0, &pbg.atrous_2, &[]);
                    cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                    cp.set_bind_group(0, &pbg.atrous_4, &[]);
                    cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                    cp.set_pipeline(p_jbu);
                    cp.set_bind_group(0, &pbg.jbu, &[]);
                    cp.dispatch_workgroups(wg_x_ext, step.out_y_h.div_ceil(16), 1);
                }
            }
        }
    }

    pub(crate) fn encode_optics_plan(
        &self,
        cp: &mut wgpu::ComputePass<'_>,
        plan: &[OpticsPlanStep],
        bgo_stages: &[wgpu::BindGroup],
        pyr_bgs: Option<&PyrBindGroups>,
        wg_x_ext: u32,
        force_fp32: bool,
    ) {
        self.encode_optics_plan_last(cp, plan, bgo_stages, pyr_bgs, wg_x_ext, wg_x_ext, force_fp32);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_optics_plan_last(
        &self,
        cp: &mut wgpu::ComputePass<'_>,
        plan: &[OpticsPlanStep],
        bgo_stages: &[wgpu::BindGroup],
        pyr_bgs: Option<&PyrBindGroups>,
        wg_x_ext: u32,
        wg_x_last: u32,
        force_fp32: bool,
    ) {
        let last_idx = plan.len().saturating_sub(1);
        for (si, step) in plan.iter().enumerate() {
            let wx = if si == last_idx { wg_x_last } else { wg_x_ext };
            self.encode_optics_step(cp, si, step, bgo_stages, pyr_bgs, wx, force_fp32);
        }
    }

    /// Encodes optics stages split into two hardware-timed sub-passes (`STAGE_OPTICS_DENOISE` for
    /// TCA + Fine Denoise, and `STAGE_OPTICS_LC_PSF` for Macro Chroma Pyr + LC/PSF) when profiling.
    pub(crate) fn encode_optics_plan_staged(
        &self,
        pe: &mut StripePassEncoder<'_>,
        plan: &[OpticsPlanStep],
        bgo_stages: &[wgpu::BindGroup],
        pyr_bgs: Option<&PyrBindGroups>,
        wg_x_ext: u32,
        force_fp32: bool,
    ) {
        self.encode_optics_plan_staged_last(pe, plan, bgo_stages, pyr_bgs, wg_x_ext, wg_x_ext, force_fp32);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_optics_plan_staged_last(
        &self,
        pe: &mut StripePassEncoder<'_>,
        plan: &[OpticsPlanStep],
        bgo_stages: &[wgpu::BindGroup],
        pyr_bgs: Option<&PyrBindGroups>,
        wg_x_ext: u32,
        wg_x_last: u32,
        force_fp32: bool,
    ) {
        let last_idx = plan.len().saturating_sub(1);
        for (si, step) in plan.iter().enumerate() {
            let wx = if si == last_idx { wg_x_last } else { wg_x_ext };
            match &step.payload {
                OpticsStagePayload::Standard(u) => {
                    let stage_id = match step.kind {
                        OpticsStageKind::Tca | OpticsStageKind::MonoWarp => {
                            crate::stripe::STAGE_OPTICS_WARP
                        }
                        OpticsStageKind::DenoiseStep1 => {
                            crate::stripe::STAGE_OPTICS_DENOISE_STEP1
                        }
                        OpticsStageKind::DenoiseAtrous => {
                            if u.denoise_step <= 2 {
                                crate::stripe::STAGE_OPTICS_DENOISE_S2
                            } else {
                                crate::stripe::STAGE_OPTICS_DENOISE_S4
                            }
                        }
                        OpticsStageKind::LcPsf | OpticsStageKind::MonoDetail => {
                            crate::stripe::STAGE_OPTICS_LC_ONLY
                        }
                        OpticsStageKind::PsfOnly => {
                            crate::stripe::STAGE_OPTICS_PSF_PASS2
                        }
                        OpticsStageKind::ChromaMacroPyr => STAGE_OPTICS_MACRO_PYR,
                    };
                    pe.stage(stage_id, |cp| {
                        self.encode_optics_step(cp, si, step, bgo_stages, pyr_bgs, wx, force_fp32);
                    });
                }
                OpticsStagePayload::MacroPyr { coarse_w, coarse_h, .. } => {
                    if let Some(pbg) = pyr_bgs {
                        let cwg_x = coarse_w.div_ceil(16);
                        let cwg_y = coarse_h.div_ceil(16);
                        let (p_down, p_atrous, p_jbu) = self.active_chroma_pyr(force_fp32);
                        pe.stage(crate::stripe::STAGE_OPTICS_MACRO_DOWN, |cp| {
                            cp.set_pipeline(p_down);
                            cp.set_bind_group(0, &pbg.down, &[]);
                            cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                        });
                        pe.stage(crate::stripe::STAGE_OPTICS_MACRO_ATROUS, |cp| {
                            cp.set_pipeline(p_atrous);
                            cp.set_bind_group(0, &pbg.atrous_1, &[]);
                            cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                            cp.set_bind_group(0, &pbg.atrous_2, &[]);
                            cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                            cp.set_bind_group(0, &pbg.atrous_4, &[]);
                            cp.dispatch_workgroups(cwg_x, cwg_y, 1);
                        });
                        pe.stage(crate::stripe::STAGE_OPTICS_MACRO_JBU, |cp| {
                            cp.set_pipeline(p_jbu);
                            cp.set_bind_group(0, &pbg.jbu, &[]);
                            cp.dispatch_workgroups(wx, step.out_y_h.div_ceil(16), 1);
                        });
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn active_pass2(&self, force_fp32: bool) -> &wgpu::ComputePipeline {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self.get_f16_pipes() {
                return &p.pass2;
            }
        }
        &self.pass2_pipeline
    }

    fn build_lazy_single_pipe(
        &self,
        lbl: &str,
        src: &str,
        bgl: &wgpu::BindGroupLayout,
    ) -> Option<wgpu::ComputePipeline> {
        write_init_stage(self.cache_path.as_deref(), &format!("lazy:{lbl}"));
        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let int_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(lbl),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(lbl),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        let pipe = create_cached_compute_pipeline(&self.device, &wgpu::ComputePipelineDescriptor {
            label: Some(lbl),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: self.pipeline_cache.as_ref(),
        });
        let err = pollster::block_on(oom_scope.pop())
            .or(pollster::block_on(int_scope.pop()))
            .or(pollster::block_on(val_scope.pop()));
        if let Some(e) = err {
            log::warn!("lazy pipeline '{lbl}' creation error: {e}");
            write_init_stage(self.cache_path.as_deref(), &format!("lazy:{lbl}:err"));
            return None;
        }
        Self::persist_pipeline_cache(self.pipeline_cache.as_ref(), self.cache_path.as_deref());
        write_init_stage(self.cache_path.as_deref(), &format!("lazy:{lbl}:ok"));
        Some(pipe)
    }

    pub(crate) fn active_merge(&self, force_fp32: bool) -> CamResult<&wgpu::ComputePipeline> {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self
                .merge_f16_lazy
                .get_or_init(|| self.build_lazy_single_pipe("merge_f16", BURST_MERGE_DCT_WIENER_F16, &self.merge_bgl))
                .as_ref()
            {
                return Ok(p);
            }
        }
        self.merge_f32_lazy
            .get_or_init(|| self.build_lazy_single_pipe("burst_merge_dct_wiener", BURST_MERGE_DCT_WIENER, &self.merge_bgl))
            .as_ref()
            .ok_or_else(|| CamError::Gpu("burst_merge_dct_wiener pipeline unavailable".into()))
    }

    pub(crate) fn active_merge_warp(&self, force_fp32: bool) -> CamResult<&wgpu::ComputePipeline> {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self
                .merge_warp_f16_lazy
                .get_or_init(|| self.build_lazy_single_pipe("burst_warp_src_f16", BURST_WARP_SRC_F16, &self.merge_bgl))
                .as_ref()
            {
                return Ok(p);
            }
        }
        self.merge_warp_f32_lazy
            .get_or_init(|| self.build_lazy_single_pipe("burst_warp_src", BURST_WARP_SRC, &self.merge_bgl))
            .as_ref()
            .ok_or_else(|| CamError::Gpu("burst_warp_src pipeline unavailable".into()))
    }

    pub(crate) fn active_sr2x(&self, force_fp32: bool) -> CamResult<&wgpu::ComputePipeline> {
        if !force_fp32 && self.is_using_f16_compute() {
            if let Some(p) = self
                .sr2x_f16_lazy
                .get_or_init(|| self.build_lazy_single_pipe("sr2x_f16", SR2X_GATHER_ANISO_F16, &self.sr2x_bgl))
                .as_ref()
            {
                return Ok(p);
            }
        }
        self.sr2x_f32_lazy
            .get_or_init(|| self.build_lazy_single_pipe("sr2x_gather_aniso", SR2X_GATHER_ANISO, &self.sr2x_bgl))
            .as_ref()
            .ok_or_else(|| CamError::Gpu("sr2x_gather_aniso pipeline unavailable".into()))
    }

    pub fn set_profiling_enabled(&self, enabled: bool) {
        self.profiling_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn is_profiling_enabled(&self) -> bool {
        self.profiling_enabled.load(Ordering::Relaxed)
    }

    pub fn arena_bytes(&self) -> u64 {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).total_bytes().0
    }

    pub fn hardware_profile(&self) -> GpuHardwareProfile {
        let info = self.adapter.get_info();
        let limits = self.device.limits();
        let (arena_bytes, arena_breakdown) = self.arena.lock().unwrap_or_else(|e| e.into_inner()).total_bytes();
        let pipeline_cache_bytes = self
            .cache_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        GpuHardwareProfile {
            backend: format!("{:?}", info.backend),
            adapter_name: info.name,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            driver_info: info.driver_info,
            vendor_id: info.vendor,
            device_id: info.device,
            supports_f16: self.supports_f16,
            f16_gate_reason: self.f16_gate_reason.clone(),
            supports_pipeline_cache: self.supports_pipeline_cache,
            supports_timestamp_query: self.supports_timestamp_query,
            timestamp_period_ns: self.timestamp_period_ns,
            pipeline_cache_bytes,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            arena_bytes,
            arena_breakdown,
        }
    }

    pub fn trim_arena(&self) {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).trim();
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn try_trim_arena(&self) -> bool {
        let Ok(mut arena) = self.arena.try_lock() else {
            return false;
        };
        arena.trim();
        drop(arena);
        let _ = self.device.poll(wgpu::PollType::Poll);
        true
    }

    pub fn trim_idle_arena(&self) {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).trim_idle();
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn try_trim_idle_arena(&self) -> bool {
        let Ok(mut arena) = self.arena.try_lock() else {
            return false;
        };
        arena.trim_idle();
        drop(arena);
        let _ = self.device.poll(wgpu::PollType::Poll);
        true
    }

    /// Asynchronously pre-compiles lazy Vulkan compute pipelines for the active mode (Mono Pro /
    /// SR2x) off the shutter path, matching runtime hybrid FP16 precision (`force_fp32` is only
    /// true for steep monochrome LUTs or when FP16 compute is disabled). Yields cleanly whenever
    /// `should_cancel()` returns `true` so incoming captures never stall behind QGLC compilation.
    pub fn prewarm_mode_pipelines_cancellable<F>(
        &self,
        mono_pro: bool,
        sr2x: bool,
        force_fp32: bool,
        should_cancel: F,
    ) -> bool
    where
        F: Fn() -> bool,
    {
        let eff_fp32 = force_fp32 || !self.is_using_f16_compute();
        if mono_pro {
            if should_cancel() {
                return false;
            }
            let _ = self.active_mono_pipes(eff_fp32);
            if sr2x {
                if should_cancel() {
                    return false;
                }
                let _ = self.active_mono_sr2x(eff_fp32);
            }
        } else if sr2x {
            if should_cancel() {
                return false;
            }
            let _ = self.active_sr2x(eff_fp32);
        }
        true
    }

    pub fn prewarm_mode_pipelines(&self, mono_pro: bool, sr2x: bool, force_fp32: bool) {
        let _ = self.prewarm_mode_pipelines_cancellable(mono_pro, sr2x, force_fp32, || false);
    }

    pub fn trim_sr2x_arena(&self) {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).release_sr2x_buffers();
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn try_trim_sr2x_arena(&self) -> bool {
        let Ok(mut arena) = self.arena.try_lock() else {
            return false;
        };
        arena.release_sr2x_buffers();
        drop(arena);
        let _ = self.device.poll(wgpu::PollType::Poll);
        true
    }

    pub fn trim_merge_arena(&self) {
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).release_merge_buffers();
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn try_trim_merge_arena(&self) -> bool {
        let Ok(mut arena) = self.arena.try_lock() else {
            return false;
        };
        arena.release_merge_buffers();
        drop(arena);
        let _ = self.device.poll(wgpu::PollType::Poll);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn checkout_stripe_io(
        &self,
        arena: &mut GpuBufferArena,
        inter_bytes: u64,
        pyr_bytes: u64,
        sdr_bytes_max: u64,
        p2: &Pass2Config,
        lut: Option<&Lut3D>,
        use_ts: bool,
        need_inter_b: bool,
    ) -> StripeIoHandles {
        let inter_a = GpuBufferArena::ensure_buf(
            &mut arena.inter_a, &self.device, "hpm-rgba16f-a", inter_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ).clone();
        let inter_b = if need_inter_b {
            GpuBufferArena::ensure_buf(
                &mut arena.inter_b, &self.device, "hpm-rgba16f-b", inter_bytes,
                wgpu::BufferUsages::STORAGE,
            ).clone()
        } else {
            arena.inter_b = None;
            arena.gm_dummy.clone()
        };
        let (pyr_orig, pyr_a, pyr_b) = if pyr_bytes > 0 {
            let po = GpuBufferArena::ensure_buf(
                &mut arena.pyr_orig, &self.device, "hpm-pyr-orig", pyr_bytes,
                wgpu::BufferUsages::STORAGE,
            ).clone();
            let pa = GpuBufferArena::ensure_buf(
                &mut arena.pyr_a, &self.device, "hpm-pyr-a", pyr_bytes,
                wgpu::BufferUsages::STORAGE,
            ).clone();
            let pb = GpuBufferArena::ensure_buf(
                &mut arena.pyr_b, &self.device, "hpm-pyr-b", pyr_bytes,
                wgpu::BufferUsages::STORAGE,
            ).clone();
            (po, pa, pb)
        } else {
            arena.pyr_orig = None;
            arena.pyr_a = None;
            arena.pyr_b = None;
            (arena.gm_dummy.clone(), arena.gm_dummy.clone(), arena.gm_dummy.clone())
        };
        let use_1d_shaper = p2.lut_mode_u32 == 1u32 && p2.log_space_u32 == 4u32;
        let lut_view = ensure_lut_tex(&mut arena.lut_tex, &self.device, &self.queue, lut, p2.mono_active);
        let shaper_buf = ensure_shaper_1d_buf(
            &mut arena.shaper_buf,
            &self.device,
            &self.queue,
            &arena.shaper_dummy,
            lut,
            use_1d_shaper,
        );
        let ltm_buf = if let Some(ref pairs) = p2.ltm_grid_pairs {
            let bytes: &[u8] = bytemuck::cast_slice(pairs);
            let b = GpuBufferArena::ensure_buf(
                &mut arena.ltm_grid_buf,
                &self.device,
                "ltm-grid-32x24x8",
                bytes.len() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            self.queue.write_buffer(&b, 0, bytes);
            b
        } else {
            arena.ltm_dummy.clone()
        };
        let (gm_buf, gm_rb) = if p2.ultrahdr_active {
            let b = GpuBufferArena::ensure_buf(
                &mut arena.gm_buf, &self.device, "ultrahdr-gainmap", p2.gm_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            ).clone();
            ensure_readback_slot(&mut arena.gm_readback, &self.device, "gm-readback", p2.gm_bytes);
            (b, arena.gm_readback.take())
        } else {
            (arena.gm_dummy.clone(), None)
        };
        let sdr_bufs = [
            GpuBufferArena::ensure_buf(&mut arena.sdr_buf[0], &self.device, "sdr-0", sdr_bytes_max, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC).clone(),
            GpuBufferArena::ensure_buf(&mut arena.sdr_buf[1], &self.device, "sdr-1", sdr_bytes_max, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC).clone(),
        ];
        ensure_readback_slot(&mut arena.sdr_readback[0], &self.device, "sdr-rb-0", sdr_bytes_max);
        ensure_readback_slot(&mut arena.sdr_readback[1], &self.device, "sdr-rb-1", sdr_bytes_max);
        let sdr_rbs = [arena.sdr_readback[0].take().unwrap(), arena.sdr_readback[1].take().unwrap()];
        let ts_slots = if use_ts && self.timestamp_period_ns > 0.0 {
            if arena.ts_slots.as_ref().map(|ts| ts[0].rb.is_poisoned() || ts[1].rb.is_poisoned()).unwrap_or(true) {
                arena.ts_slots = Some([
                    TimestampSlot::new(&self.device, 0, self.timestamp_period_ns),
                    TimestampSlot::new(&self.device, 1, self.timestamp_period_ns),
                ]);
            }
            arena.ts_slots.take()
        } else {
            None
        };
        StripeIoHandles {
            inter_a, inter_b, pyr_orig, pyr_a, pyr_b, lut_view, shaper_buf, ltm_buf, gm_buf, gm_rb,
            sdr_bufs, sdr_rbs, ts_slots,
            p1_uni: arena.p1_uni.clone(),
            opt_unis: arena.opt_unis.clone(),
            pyr_unis: arena.pyr_unis.clone(),
            p2_uni: arena.p2_uni.clone(),
        }
    }

    pub(crate) fn return_stripe_io(&self, io: StripeIoHandles, prof: bool) -> u64 {
        let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
        let [rb0, rb1] = io.sdr_rbs;
        if !rb0.is_poisoned() { arena.sdr_readback[0] = Some(rb0); }
        if !rb1.is_poisoned() { arena.sdr_readback[1] = Some(rb1); }
        if let Some(gm) = io.gm_rb {
            if !gm.is_poisoned() { arena.gm_readback = Some(gm); }
        }
        if let Some(ts) = io.ts_slots {
            if !ts[0].rb.is_poisoned() && !ts[1].rb.is_poisoned() {
                arena.ts_slots = Some(ts);
            }
        }
        if prof { arena.total_bytes().0 } else { 0 }
    }

    pub(crate) fn build_optics_and_pass2_bgs(
        &self,
        io: &StripeIoHandles,
        opt: &OpticsConfig,
    ) -> ([Vec<wgpu::BindGroup>; 2], [Option<PyrBindGroups>; 2], [wgpu::BindGroup; 2]) {
        let n_opt = opt.n_stages;
        let mut bgo: [Vec<wgpu::BindGroup>; 2] = [Vec::with_capacity(n_opt), Vec::with_capacity(n_opt)];
        for s in 0..2 {
            for si in 0..n_opt {
                let (sb, db) = if si % 2 == 0 { (&io.inter_a, &io.inter_b) } else { (&io.inter_b, &io.inter_a) };
                bgo[s].push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bgo-stage"),
                    layout: &self.optics_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: io.opt_unis[s][si].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: sb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: db.as_entire_binding() },
                    ],
                }));
            }
        }
        let pyr_bgs = [0, 1].map(|s| {
            opt.pyr_stage_idx.map(|pi| {
                let (sb, db) = if pi % 2 == 0 { (&io.inter_a, &io.inter_b) } else { (&io.inter_b, &io.inter_a) };
                self.build_pyr_bgs(&io.pyr_unis[s], sb, db, &io.pyr_orig, &io.pyr_a, &io.pyr_b)
            })
        });
        let p2_src = if n_opt % 2 == 1 { &io.inter_b } else { &io.inter_a };
        let bg2 = [0, 1].map(|s| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg2"),
                layout: &self.pass2_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: io.p2_uni[s].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: p2_src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&io.lut_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: io.sdr_bufs[s].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: io.gm_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: io.shaper_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: io.ltm_buf.as_entire_binding() },
                ],
            })
        });
        (bgo, pyr_bgs, bg2)
    }

    pub(crate) fn finish_gainmap(&self, io: &mut StripeIoHandles, p2: &Pass2Config, prof: bool) -> CamResult<(Vec<u8>, u8, u64)> {
        self.finish_gainmap_ex(io, p2, prof, false)
    }

    /// Reads back the UltraHDR GainMap buffer. When `direct_rgba == true` on 3-channel RGB GainMap
    /// streams, skips the `9.4 MiB` CPU RGBA->RGB unpack copy and returns raw 4-byte RGBA (`gm_channels = 4`)
    /// directly for `cam-raw-io`'s 2-MCU NEON RGBA 4:4:4 GainMap encoder.
    pub(crate) fn finish_gainmap_ex(
        &self,
        io: &mut StripeIoHandles,
        p2: &Pass2Config,
        prof: bool,
        direct_rgba: bool,
    ) -> CamResult<(Vec<u8>, u8, u64)> {
        if let (true, Some(ref mut rb)) = (p2.ultrahdr_active, &mut io.gm_rb) {
            let t = if prof { Some(Instant::now()) } else { None };
            let gm_px = (p2.gm_w as usize) * (p2.gm_h as usize);
            let rgb_mode = p2.gm_rgb_mode != 0;
            let gm_bytes = if rgb_mode { (gm_px * 4) as u64 } else { ((gm_px + 3) & !3) as u64 };
            let res = rb.map_and_read(gm_bytes, "gm-rb", |mapped| {
                if rgb_mode {
                    if direct_rgba {
                        (par_copy_from_mapped(&mapped[..gm_px * 4]), 4u8)
                    } else {
                        let mut v = vec![0u8; gm_px * 3];
                        unpack_rgba_to_rgb8(mapped, &mut v);
                        (v, 3u8)
                    }
                } else {
                    (par_copy_from_mapped(&mapped[..gm_px]), 1u8)
                }
            })?;
            let us = t.map_or(0, |s| s.elapsed().as_micros() as u64);
            Ok((res.0, res.1, us))
        } else {
            Ok((Vec::new(), if p2.gm_rgb_mode != 0 { if direct_rgba { 4 } else { 3 } } else { 1 }, 0))
        }
    }
}

/// Parallel copy from uncached Vulkan `MAP_READ` memory into uninitialized `Vec<u8>`,
/// overlapping multi-core loads & cold Scudo `mmap` page faults (`12.0 ms -> ~2.5 ms` on 50MP RGBA GainMap).
fn par_copy_from_mapped(src: &[u8]) -> Vec<u8> {
    use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
    let n = src.len();
    let mut out = Vec::<u8>::with_capacity(n);
    if n >= 512 * 1024 {
        const CHUNK: usize = 128 * 1024;
        let spare = &mut out.spare_capacity_mut()[..n];
        spare.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, dst)| {
            let off = ci * CHUNK;
            let s = &src[off..off + dst.len()];
            // SAFETY: `dst` and `s` have identical length and non-overlapping memory; `u8` has no drop glue.
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_ptr(), dst.as_mut_ptr() as *mut u8, s.len());
            }
        });
        // SAFETY: every byte in `0..n` was initialized by `copy_nonoverlapping` above.
        unsafe {
            out.set_len(n);
        }
    } else {
        out.extend_from_slice(src);
    }
    out
}

pub(crate) fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
