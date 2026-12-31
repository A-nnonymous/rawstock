//! Thin JNI bridge (`librawstock.so`) connecting pure-native Kotlin Camera2 Shell
//! to the clean-room Rust + `wgpu 31` (`SHADER_F16`) ISP engine.

use cam_color::{
    camera_srgb_ccm_for_cct, merge_burst_dct_wiener, sensor_neutral_for_cct, BurstAlignSession,
    BurstFrame, BurstMergeConfig,
};
use cam_core::{
    CameraCalibrationProfile, CaptureErrResponse, CaptureOkResponse, DevelopRecipe,
    FrameRadiometry, LutMode, LutReceipt, OutputColorSpace, PerfTimings,
};
use cam_gpu::{F16Policy, GpuContext, GpuDevelopOutput};
use cam_lut::{blend_luts, builtin_luts, pack_rgba16f, parse_cube, Lut3D};
use cam_npu::{NpuBackend, QnnHtpBackend};
use cam_raw_io::{
    analyze_raw_bit_depth, build_heic_exif_tiff, compute_heic_crop_rect, encode_jpeg_to_writer,
    encode_ultrahdr_jpeg_to_writer, inject_heif_display_p3_icc,
    inject_heif_display_p3_icc_and_exif, pack_mono_rgb10a2_stripe_into_p010,
    pack_rgb10a2_stripe_into_p010,
    patch_heif_meta_with_display_p3_icc, patch_heif_tail_with_display_p3_icc_and_exif, unpack_raw,
    write_bayer_dng_to_writer, write_hdr_linear_bayer_dng_to_writer, P010PlaneTarget,
    StreamedJpegBandEncoder, YcbcrMatrix,
};
use jni::objects::{JByteArray, JByteBuffer, JClass, JObjectArray, JString};
use jni::sys::{jboolean, jbooleanArray, jbyteArray, jfloat, jfloatArray, jint, jlong, jobject, jobjectArray, jstring};
use jni::JNIEnv;
use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

static PROFILER_ENABLED: AtomicBool = AtomicBool::new(false);
static USE_F16_COMPUTE: AtomicBool = AtomicBool::new(false);
static F16_POLICY_CODE: AtomicU8 = AtomicU8::new(2); // 0=Auto, 1=ForceF16, 2=ForceF32
static F16_AUTO_VERIFIED: AtomicBool = AtomicBool::new(false);
static NEXT_ALIGN_SESSION_ID: AtomicU64 = AtomicU64::new(1);
type AlignSessionSlot = Arc<Mutex<Option<BurstAlignSession>>>;
static ALIGN_SESSIONS: OnceLock<Mutex<HashMap<u64, AlignSessionSlot>>> = OnceLock::new();
static CALIBRATIONS: OnceLock<RwLock<HashMap<String, CameraCalibrationProfile>>> = OnceLock::new();
static LAST_PANIC_INFO: OnceLock<Mutex<String>> = OnceLock::new();
static PANIC_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

fn last_panic_store() -> &'static Mutex<String> {
    LAST_PANIC_INFO.get_or_init(|| Mutex::new(String::new()))
}

fn take_last_panic_msg(fallback: &str) -> String {
    let mut g = last_panic_store().lock().unwrap_or_else(|e| e.into_inner());
    if g.is_empty() {
        fallback.to_string()
    } else {
        let out = format!("{fallback}: {}", g.as_str());
        g.clear();
        out
    }
}

fn install_panic_hook_once() {
    if PANIC_HOOK_INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "non-string panic payload".into()
        };
        let msg = format!("{loc}: {payload}");
        log::error!("rawstock PANIC caught: {msg}");
        if let Ok(mut g) = last_panic_store().lock() {
            *g = msg;
        }
        prev(info);
    }));
}

fn align_sessions() -> &'static Mutex<HashMap<u64, AlignSessionSlot>> {
    ALIGN_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn calibration_registry() -> &'static RwLock<HashMap<String, CameraCalibrationProfile>> {
    CALIBRATIONS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn apply_cached_calibration(rad: &mut FrameRadiometry) {
    let guard = calibration_registry().read().unwrap_or_else(|e| e.into_inner());
    if let Some(cal) = guard.get(&rad.lens_id) {
        rad.apply_calibration(cal);
    }
}

fn enforce_ultra_recipe_floors(recipe: &mut DevelopRecipe) {
    if recipe.ultra_quality {
        recipe.jpeg_quality = recipe.jpeg_quality.max(98);
        recipe.jpeg_subsampling_444 = true;
        if recipe.enable_ultrahdr {
            recipe.ultrahdr_rgb_gainmap = true;
        }
    }
}
// Keep 16-byte alignment so Android bionic alloc_zeroed() takes the lazy calloc() mmap fast path.
const OFFHEAP_ALIGN: usize = 16;
const OFFHEAP_MAX_BYTES: usize = 96 * 1024 * 1024;
static OFFHEAP_ALLOCS: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();

fn offheap_registry() -> &'static Mutex<HashMap<usize, usize>> {
    OFFHEAP_ALLOCS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn read_proc_self_status() -> (u64, u64, u32) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0, 0, 0);
    };
    let (mut rss, mut hwm, mut threads, mut found) = (0u64, 0u64, 0u32, 0u8);
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
            found |= 1;
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
            found |= 2;
        } else if let Some(rest) = line.strip_prefix("Threads:") {
            threads = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
            found |= 4;
        }
        if found == 7 { break; }
    }
    (rss, hwm, threads)
}

static CAPTURE_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

struct CaptureInFlightGuard;

impl CaptureInFlightGuard {
    #[inline]
    fn new() -> Self {
        CAPTURE_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for CaptureInFlightGuard {
    #[inline]
    fn drop(&mut self) {
        CAPTURE_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CaptureState {
    gpu: Arc<GpuContext>,
    luts: Vec<Arc<Lut3D>>,
    bundled_lut_count: usize,
    active_lut_idx: usize,
}

// Safety: all access is strictly serialized via dedicated Mutex; wgpu resources are Send.
unsafe impl Send for CaptureState {}

static CAPTURE_ENGINE: OnceLock<Mutex<CaptureState>> = OnceLock::new();

fn init_logger() {
    #[cfg(target_os = "android")]
    {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Info)
                .with_tag("rawstock"),
        );
    }
    install_panic_hook_once();
}

fn init_rayon_pool() {
    #[cfg(target_os = "android")]
    let target_threads = {
        let np = non_prime_cpus();
        // PT-5: Leave 2 non-prime Perf cores free for GL/Camera2/Binder/UI on 6-Perf SoCs (SM8850)
        // so burst workers don't saturate all Perf cores and spill UI/HAL onto 4.07 GHz Prime cores.
        if np.len() >= 5 {
            (np.len() - 2).clamp(3, 4)
        } else if np.len() >= 3 {
            np.len().min(4)
        } else {
            std::thread::available_parallelism().map(|n| n.get().clamp(3, 4)).unwrap_or(4)
        }
    };
    #[cfg(not(target_os = "android"))]
    let target_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let res = rayon::ThreadPoolBuilder::new()
        .num_threads(target_threads)
        .thread_name(|i| format!("rawstock-rayon-{i}"))
        .start_handler(|_| {
            #[cfg(target_os = "android")]
            {
                extern "C" {
                    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
                }
                // Stratify background batch develop workers (nice +2) below interactive Camera2/GL preview (nice -4)
                // within the 6x 3.6 GHz Oryon Perf cluster so burst develop never causes viewfinder micro-stutter.
                let rc = unsafe { setpriority(0 /* PRIO_PROCESS */, 0, 2) };
                if rc != 0 {
                    log::warn!("rayon worker setpriority(+2) failed: rc={rc}");
                }
                let _ = pin_calling_thread_non_prime();
            }
        })
        .build_global();
    if let Err(e) = res {
        log::warn!("rayon global pool init skipped: {e}");
    }
}

fn ensure_capture() -> Result<&'static Mutex<CaptureState>, String> {
    ensure_capture_with_cache(None)
}

fn prune_stale_pipeline_caches(dir: &Path, keep: &Path) {
    let keep_name = keep.file_name();
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let name = entry.file_name();
        if Some(name.as_os_str()) == keep_name {
            continue;
        }
        let s = name.to_string_lossy();
        if s.starts_with("rawstock_vk_pipeline_") && s.ends_with(".bin") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn borrow_direct_buf<'a>(
    env: &mut JNIEnv<'_>,
    jbuf: &JByteBuffer<'_>,
    label: &str,
) -> Result<&'a [u8], String> {
    let ptr = env.get_direct_buffer_address(jbuf).map_err(|e| { clear_pending_exc(env); e.to_string() })?;
    let cap = env.get_direct_buffer_capacity(jbuf).map_err(|e| { clear_pending_exc(env); e.to_string() })?;
    if ptr.is_null() || cap == 0 {
        return Err(format!("{label} DirectByteBuffer is null or empty"));
    }
    let _ = (ptr as usize).checked_add(cap).ok_or_else(|| format!("{label} address overflow"))?;
    Ok(unsafe { std::slice::from_raw_parts(ptr, cap) })
}

fn ensure_capture_with_cache(cache_dir: Option<&Path>) -> Result<&'static Mutex<CaptureState>, String> {
    if let Some(m) = CAPTURE_ENGINE.get() {
        return Ok(m);
    }
    static INIT_LOCK: Mutex<()> = Mutex::new(());
    let _init_guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = CAPTURE_ENGINE.get() {
        return Ok(m);
    }
    init_logger();
    let cache_file = cache_dir.map(|d| {
        let mut h: u64 = 0xcbf29ce484222325;
        for chunk in std::iter::once(env!("CARGO_PKG_VERSION").as_bytes())
            .chain(cam_gpu::COMPUTE_SHADERS.iter().map(|(_, s)| s.as_bytes()))
            .chain(cam_gpu::MONO_COMPUTE_SHADERS.iter().map(|(_, s)| s.as_bytes()))
        {
            for &b in chunk {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        let p = d.join(format!("rawstock_vk_pipeline_{h:016x}.bin"));
        prune_stale_pipeline_caches(d, &p);
        p
    });
    init_rayon_pool();
    let gpu = GpuContext::new_headless_with_cache(cache_file.as_deref()).map_err(|e| e.to_string())?;
    let pol = match F16_POLICY_CODE.load(Ordering::Relaxed) {
        0 => F16Policy::Auto,
        1 => F16Policy::ForceF16,
        _ => F16Policy::ForceF32,
    };
    gpu.set_f16_policy(pol, F16_AUTO_VERIFIED.load(Ordering::Relaxed));
    if USE_F16_COMPUTE.load(Ordering::Relaxed) && pol == F16Policy::ForceF32 {
        gpu.set_use_f16_compute(true);
    }
    let luts: Vec<Arc<Lut3D>> = builtin_luts().into_iter().map(|(_, l)| Arc::new(l)).collect();
    let bundled_lut_count = luts.len();
    let _ = CAPTURE_ENGINE.set(Mutex::new(CaptureState {
        gpu: Arc::new(gpu),
        luts,
        bundled_lut_count,
        active_lut_idx: 0,
    }));
    Ok(CAPTURE_ENGINE.get().expect("capture initialized"))
}

fn new_jstring(env: &mut JNIEnv<'_>, s: &str) -> jstring {
    env.new_string(s)
        .map(|js| js.into_raw())
        .unwrap_or_else(|_| {
            clear_pending_exc(env);
            std::ptr::null_mut()
        })
}

fn respond_capture(env: &mut JNIEnv<'_>, res: Result<CaptureOkResponse, String>) -> jstring {
    match res {
        Ok(ok) => new_jstring(env, &ok.to_json()),
        Err(e) => new_jstring(env, &CaptureErrResponse::new(e).to_json()),
    }
}

#[cfg(unix)]
fn take_fd_file(fd: jint) -> Option<std::fs::File> {
    use std::os::fd::FromRawFd;
    if fd >= 0 { Some(unsafe { std::fs::File::from_raw_fd(fd) }) } else { None }
}

fn init_engine_inner(env: &mut JNIEnv<'_>, cache_dir: Option<&Path>) -> jstring {
    init_logger();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<String, String> {
        let m = ensure_capture_with_cache(cache_dir)?;
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        guard.gpu.set_profiling_enabled(PROFILER_ENABLED.load(Ordering::Relaxed));
        let pol = match F16_POLICY_CODE.load(Ordering::Relaxed) {
            0 => F16Policy::Auto,
            1 => F16Policy::ForceF16,
            _ => F16Policy::ForceF32,
        };
        guard.gpu.set_f16_policy(pol, F16_AUTO_VERIFIED.load(Ordering::Relaxed));
        let info = serde_json::json!({
            "ok": true,
            "backend": guard.gpu.backend_name,
            "f16": guard.gpu.supports_f16,
            "f16Active": guard.gpu.is_using_f16_compute(),
            "lutCount": guard.luts.len()
        });
        Ok(info.to_string())
    }))
    .unwrap_or_else(|_| Err(take_last_panic_msg("native panic in initEngine")));
    match res {
        Ok(s) => new_jstring(env, &s),
        Err(e) => new_jstring(env, &CaptureErrResponse::new(e).to_json()),
    }
}

fn clear_pending_exc(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn get_jstring_clean(env: &mut JNIEnv<'_>, js: &JString<'_>) -> Result<String, String> {
    if js.is_null() {
        return Err("null jstring".into());
    }
    match env.get_string(js) {
        Ok(s) => Ok(s.into()),
        Err(e) => {
            clear_pending_exc(env);
            Err(e.to_string())
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_initEngine<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    init_engine_inner(&mut env, None)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_initEngineWithCache<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    cache_dir_j: JString<'local>,
) -> jstring {
    let dir: String = get_jstring_clean(&mut env, &cache_dir_j).unwrap_or_default();
    if dir.is_empty() {
        init_engine_inner(&mut env, None)
    } else {
        init_engine_inner(&mut env, Some(Path::new(&dir)))
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_trimGpuMemory<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    drain_async_reclaim();
    if let Some(m) = CAPTURE_ENGINE.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).gpu.trim_arena();
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_trimIdleGpuMemory<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 {
        return;
    }
    drain_async_reclaim();
    let gpu = CAPTURE_ENGINE
        .get()
        .and_then(|m| m.try_lock().ok().map(|g| Arc::clone(&g.gpu)));
    if let Some(gpu) = gpu {
        if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) == 0 {
            let _ = gpu.try_trim_idle_arena();
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_prewarmModePipelines<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    mono_pro: jboolean,
    sr2x: jboolean,
    _ultra: jboolean,
) {
    if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let snap = CAPTURE_ENGINE.get().and_then(|m| {
            m.try_lock().ok().map(|guard| {
                let steep_mono_lut = mono_pro != 0
                    && guard
                        .luts
                        .get(guard.active_lut_idx)
                        .is_some_and(|l| l.max_adjacent_luma_step() > 0.45);
                (Arc::clone(&guard.gpu), steep_mono_lut)
            })
        });
        if let Some((gpu, steep_mono_lut)) = snap {
            let _ = gpu.prewarm_mode_pipelines_cancellable(
                mono_pro != 0,
                sr2x != 0,
                steep_mono_lut,
                || CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0,
            );
        }
    }));
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_trimSr2xGpuMemory<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 {
        return;
    }
    let gpu = CAPTURE_ENGINE
        .get()
        .and_then(|m| m.try_lock().ok().map(|g| Arc::clone(&g.gpu)));
    if let Some(gpu) = gpu {
        if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) == 0 {
            let _ = gpu.try_trim_sr2x_arena();
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_trimMergeGpuMemory<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 {
        return;
    }
    let gpu = CAPTURE_ENGINE
        .get()
        .and_then(|m| m.try_lock().ok().map(|g| Arc::clone(&g.gpu)));
    if let Some(gpu) = gpu {
        if CAPTURE_IN_FLIGHT.load(Ordering::Acquire) == 0 {
            let _ = gpu.try_trim_merge_arena();
        }
    }
}

#[inline]
fn purge_scudo_heap() {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        // Android Bionic Scudo M_PURGE = -101
        let _ = unsafe { mallopt(-101, 0) };
    }
}

enum ReclaimJob {
    Task(Box<dyn FnOnce() + Send + 'static>),
    Barrier(std::sync::mpsc::SyncSender<()>),
}

static RECLAIM_TX: OnceLock<std::sync::mpsc::SyncSender<ReclaimJob>> = OnceLock::new();

fn reclaim_sender() -> Option<&'static std::sync::mpsc::SyncSender<ReclaimJob>> {
    if let Some(tx) = RECLAIM_TX.get() {
        return Some(tx);
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<ReclaimJob>(8);
    if std::thread::Builder::new()
        .name("rawstock-reclaim".into())
        .spawn(move || {
            #[cfg(target_os = "android")]
            {
                let _ = pin_calling_thread_non_prime();
            }
            while let Ok(job) = rx.recv() {
                match job {
                    ReclaimJob::Task(f) => f(),
                    ReclaimJob::Barrier(done) => {
                        let _ = done.send(());
                    }
                }
            }
        })
        .is_ok()
    {
        let _ = RECLAIM_TX.set(tx);
        RECLAIM_TX.get()
    } else {
        None
    }
}

/// Enqueues a heavy frame-drop + Scudo `M_PURGE` off the JNI capture return path (`-25..35 ms` tail).
/// Always drained deterministically by `drain_async_reclaim()` before the next capture allocates.
fn enqueue_async_reclaim<F: FnOnce() + Send + 'static>(f: F) {
    if let Some(tx) = reclaim_sender() {
        match tx.send(ReclaimJob::Task(Box::new(f))) {
            Ok(()) => return,
            Err(std::sync::mpsc::SendError(ReclaimJob::Task(cb))) => {
                cb();
                return;
            }
            Err(_) => return,
        }
    }
    f();
}

/// Blocks until any in-flight background `rawstock-reclaim` drops + Scudo purges have completed.
fn drain_async_reclaim() {
    let Some(tx) = RECLAIM_TX.get() else {
        return;
    };
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
    if tx.send(ReclaimJob::Barrier(done_tx)).is_ok() {
        let _ = done_rx.recv();
    }
}

#[inline]
fn zoomed_exif_rad(rad: &FrameRadiometry, digital_zoom: f32) -> FrameRadiometry {
    let mut out = rad.clone();
    if digital_zoom.is_finite() && digital_zoom > 1.01 && out.focal_length_35mm > 0 {
        let z = digital_zoom.clamp(1.0, 8.0);
        out.focal_length_35mm = ((out.focal_length_35mm as f32) * z)
            .round()
            .clamp(1.0, 4000.0) as u16;
    }
    out
}

#[inline]
fn dng_rad_for_recipe(rad: &FrameRadiometry, recipe: &DevelopRecipe) -> FrameRadiometry {
    let mut out = rad.clone();
    if let Some(k) = recipe
        .manual_wb_kelvin
        .filter(|&k| k.is_finite() && (1800.0..=15000.0).contains(&k))
    {
        out.as_shot_neutral = sensor_neutral_for_cct(&out, k as f64);
    }
    out
}

/// Returns free Scudo allocator pages to the Android kernel via `mallopt(M_PURGE, 0)`
/// (`madvise(MADV_DONTNEED)`) to collapse post-burst/post-HEIC `nativeHeapMiB` / `VmRSS`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_purgeNativeHeap<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    drain_async_reclaim();
    purge_scudo_heap();
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_setProfilerEnabled<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    enabled: jboolean,
) {
    PROFILER_ENABLED.store(enabled != 0, Ordering::Relaxed);
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_getHardwareProfileJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    let logical_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let prof_on = PROFILER_ENABLED.load(Ordering::Relaxed);
    let (rss_kb, rss_hwm_kb, threads) = read_proc_self_status();
    let rust_info = serde_json::json!({
        "logicalCpus": logical_cpus,
        "rssKb": rss_kb,
        "rssHwmKb": rss_hwm_kb,
        "threads": threads,
        "profilerEnabled": prof_on,
    });
    let out = match CAPTURE_ENGINE.get() {
        Some(m) => match m.try_lock() {
            Ok(guard) => {
                let p = guard.gpu.hardware_profile();
                let arena_map: serde_json::Map<String, serde_json::Value> = p
                    .arena_breakdown
                    .into_iter()
                    .filter(|(_, v)| *v > 0)
                    .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
                    .collect();
                serde_json::json!({
                    "ok": true,
                    "gpuBusy": false,
                    "gpu": {
                        "backend": p.backend,
                        "adapterName": p.adapter_name,
                        "deviceType": p.device_type,
                        "driver": p.driver,
                        "driverInfo": p.driver_info,
                        "vendorId": p.vendor_id,
                        "deviceId": p.device_id,
                        "supportsF16": p.supports_f16,
                        "f16Probe": p.f16_gate_reason,
                        "f16GateReason": if p.supports_f16 { "" } else { p.f16_gate_reason.as_str() },
                        "supportsPipelineCache": p.supports_pipeline_cache,
                        "supportsTimestampQuery": p.supports_timestamp_query,
                        "timestampPeriodNs": p.timestamp_period_ns,
                        "pipelineCacheBytes": p.pipeline_cache_bytes,
                        "maxStorageBufferBindingSize": p.max_storage_buffer_binding_size,
                        "maxBufferSize": p.max_buffer_size,
                        "maxComputeWorkgroupStorageSize": p.max_compute_workgroup_storage_size,
                        "maxComputeInvocationsPerWorkgroup": p.max_compute_invocations_per_workgroup,
                        "arenaBytes": p.arena_bytes,
                        "arenaBreakdown": arena_map,
                    },
                    "rust": rust_info,
                })
            }
            Err(_) => serde_json::json!({ "ok": true, "gpuBusy": true, "rust": rust_info }),
        },
        None => serde_json::json!({ "ok": false, "rust": rust_info }),
    };
    new_jstring(&mut env, &out.to_string())
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_getActiveLutRgba16f<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jbyteArray {
    let Ok(m) = ensure_capture() else { return std::ptr::null_mut(); };
    let lut = {
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        guard.luts.get(guard.active_lut_idx).map(Arc::clone)
    };
    let Some(l) = lut else { return std::ptr::null_mut(); };
    let packed = pack_rgba16f(&l);
    let mut payload = Vec::with_capacity(4 + packed.len());
    payload.extend_from_slice(&(l.size as u32).to_le_bytes());
    payload.extend_from_slice(&packed);
    env.byte_array_from_slice(&payload).map(|a| a.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_getActiveLutInfo<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jfloatArray {
    // [bias_g, domMinR, domMinG, domMinB, domMaxR, domMaxG, domMaxB, isSrgb(0/1), isIdentity(0/1), isStrictlyAchromatic(0/1), sceneLogCode(0=Display,1=AppleLog,2=SLog3,3=FLog2)]
    let mut info = [1.0f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    if let Ok(m) = ensure_capture() {
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = guard.luts.get(guard.active_lut_idx) {
            info[0] = l.midgray_oetf_bias_g();
            info[1] = l.domain_min[0];
            info[2] = l.domain_min[1];
            info[3] = l.domain_min[2];
            info[4] = l.domain_max[0];
            info[5] = l.domain_max[1];
            info[6] = l.domain_max[2];
            info[7] = if l.effective_space() == OutputColorSpace::Srgb { 1.0 } else { 0.0 };
            info[8] = if l.is_identity() { 1.0 } else { 0.0 };
            info[9] = if l.is_strictly_achromatic() { 1.0 } else { 0.0 };
            info[10] = match l.detected_log_space {
                Some(cam_core::LogSpace::AppleLog) => 1.0,
                Some(cam_core::LogSpace::SLog3) => 2.0,
                Some(cam_core::LogSpace::FLog2) => 3.0,
                _ => 0.0,
            };
        }
    }
    env.new_float_array(11)
        .and_then(|arr| {
            env.set_float_array_region(&arr, 0, &info)?;
            Ok(arr.into_raw())
        })
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_computeManualWbGains<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    rad_json_j: JString<'local>,
    kelvin: jfloat,
) -> jfloatArray {
    let mut gains = [1.8f32, 1.0, 1.0, 1.5];
    if let Ok(rad_s) = get_jstring_clean(&mut env, &rad_json_j) {
        if let Ok(mut rad) = serde_json::from_str::<FrameRadiometry>(&rad_s) {
            apply_cached_calibration(&mut rad);
            let k = if kelvin.is_finite() { (kelvin as f64).clamp(1800.0, 15000.0) } else { 5500.0 };
            let asn = sensor_neutral_for_cct(&rad, k);
            gains = [
                (asn[1] / asn[0].max(1e-4)).clamp(0.4, 6.0) as f32,
                1.0,
                1.0,
                (asn[1] / asn[2].max(1e-4)).clamp(0.4, 6.0) as f32,
            ];
        }
    }
    env.new_float_array(4)
        .and_then(|arr| {
            env.set_float_array_region(&arr, 0, &gains)?;
            Ok(arr.into_raw())
        })
        .unwrap_or(std::ptr::null_mut())
}

/// Computes BOTH exact camera WB gains `[r, 1, 1, b]` AND the Kelvin-interpolated
/// `camera_wb -> linear sRGB` 3x3 `ColorSpaceTransform` (9 floats row-major) for
/// Camera2 manual Kelvin control (`CONTROL_AWB_MODE_OFF` + `COLOR_CORRECTION_MODE_TRANSFORM_MATRIX`).
/// Returns 13 floats: `[rGain, 1.0, 1.0, bGain, m00, m01, m02, m10, m11, m12, m20, m21, m22]`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_computeManualWbTransform<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    rad_json_j: JString<'local>,
    kelvin: jfloat,
) -> jfloatArray {
    let Ok(rad_s) = get_jstring_clean(&mut env, &rad_json_j) else {
        return std::ptr::null_mut();
    };
    let Ok(mut rad) = serde_json::from_str::<FrameRadiometry>(&rad_s) else {
        return std::ptr::null_mut();
    };
    apply_cached_calibration(&mut rad);
    let k = if kelvin.is_finite() { (kelvin as f64).clamp(1800.0, 15000.0) } else { 5500.0 };
    let asn = sensor_neutral_for_cct(&rad, k);
    let mut out = [
        (asn[1] / asn[0].max(1e-4)).clamp(0.4, 6.0) as f32,
        1.0,
        1.0,
        (asn[1] / asn[2].max(1e-4)).clamp(0.4, 6.0) as f32,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    ];
    let ccm = camera_srgb_ccm_for_cct(&rad, k);
    for r in 0..3 {
        for c in 0..3 {
            let v = ccm[r][c];
            out[4 + r * 3 + c] = if v.is_finite() { v as f32 } else if r == c { 1.0 } else { 0.0 };
        }
    }
    env.new_float_array(13)
        .and_then(|arr| {
            env.set_float_array_region(&arr, 0, &out)?;
            Ok(arr.into_raw())
        })
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

/// Injects an ISO/IEC 23008-12 Display P3 ICC `colr` (`prof`) property into a HEIF `meta` box.
/// Operates on the ~314 B trailing `meta` box in-memory (zero `mdat` copy, `< 0.1 ms`).
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_patchHeicMetaWithDisplayP3Icc<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    meta_bytes_j: JByteArray<'local>,
) -> jbyteArray {
    let Ok(bytes) = env.convert_byte_array(&meta_bytes_j) else {
        clear_pending_exc(&mut env);
        return std::ptr::null_mut();
    };
    let Some(patched) = patch_heif_meta_with_display_p3_icc(&bytes) else {
        return std::ptr::null_mut();
    };
    env.byte_array_from_slice(&patched)
        .map(|a| a.into_raw())
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

/// Full-file HEIF fallback when `meta` precedes `mdat` (shifts `iloc` offsets automatically).
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_injectHeicDisplayP3Icc<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    heif_bytes_j: JByteArray<'local>,
) -> jbyteArray {
    let Ok(bytes) = env.convert_byte_array(&heif_bytes_j) else {
        clear_pending_exc(&mut env);
        return std::ptr::null_mut();
    };
    let Some(patched) = inject_heif_display_p3_icc(&bytes) else {
        return std::ptr::null_mut();
    };
    env.byte_array_from_slice(&patched)
        .map(|a| a.into_raw())
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

static HEIC_EXIF_CACHE: OnceLock<Mutex<Option<(u64, Vec<u8>)>>> = OnceLock::new();

fn hash_str_fnv64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn cache_heic_exif_for_rad(rad_json: &str, rad: &FrameRadiometry) {
    let mut rad_cal = rad.clone();
    apply_cached_calibration(&mut rad_cal);
    let tiff = build_heic_exif_tiff(&rad_cal, OutputColorSpace::DisplayP3);
    let key = hash_str_fnv64(rad_json);
    let cache = HEIC_EXIF_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = cache.lock() {
        *g = Some((key, tiff));
    }
}

fn build_optional_heic_exif_from_json(rad_json: &str) -> Option<Vec<u8>> {
    if rad_json.is_empty() {
        return None;
    }
    let key = hash_str_fnv64(rad_json);
    if let Some(cache) = HEIC_EXIF_CACHE.get() {
        if let Ok(mut g) = cache.lock() {
            if let Some((cached_k, _)) = g.as_ref() {
                if *cached_k == key {
                    return g.take().map(|(_, v)| v);
                }
            }
        }
    }
    let mut rad = serde_json::from_str::<FrameRadiometry>(rad_json).ok()?;
    apply_cached_calibration(&mut rad);
    Some(build_heic_exif_tiff(&rad, OutputColorSpace::DisplayP3))
}

/// Zero-copy trailing-`meta` HEIC patcher: embeds Display P3 ICC + `nclx` AND ISO/IEC 23008-12
/// `Exif` item (`BE32(6) || "Exif\0\0" || TIFF` in trailing `mdat`), returning `new_meta || mdat_exif`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_patchHeicTailWithDisplayP3IccAndExif<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    meta_bytes_j: JByteArray<'local>,
    meta_file_offset: jlong,
    radiometry_json_j: JString<'local>,
) -> jbyteArray {
    let Ok(bytes) = env.convert_byte_array(&meta_bytes_j) else {
        clear_pending_exc(&mut env);
        return std::ptr::null_mut();
    };
    let Ok(meta_off) = u64::try_from(meta_file_offset) else {
        return std::ptr::null_mut();
    };
    let rad_s = get_jstring_clean(&mut env, &radiometry_json_j).unwrap_or_default();
    let exif_tiff = build_optional_heic_exif_from_json(&rad_s);
    let Some(patched) =
        patch_heif_tail_with_display_p3_icc_and_exif(&bytes, meta_off, exif_tiff.as_deref())
    else {
        return std::ptr::null_mut();
    };
    env.byte_array_from_slice(&patched)
        .map(|a| a.into_raw())
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

/// Full-file HEIC fallback: embeds Display P3 ICC + `nclx` AND ISO/IEC 23008-12 `Exif` item,
/// relocating existing `iloc` extents and promoting 32->64-bit offsets via monotonic fixpoint.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_injectHeicDisplayP3IccAndExif<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    heif_bytes_j: JByteArray<'local>,
    radiometry_json_j: JString<'local>,
) -> jbyteArray {
    let Ok(bytes) = env.convert_byte_array(&heif_bytes_j) else {
        clear_pending_exc(&mut env);
        return std::ptr::null_mut();
    };
    let rad_s = get_jstring_clean(&mut env, &radiometry_json_j).unwrap_or_default();
    let exif_tiff = build_optional_heic_exif_from_json(&rad_s);
    let Some(patched) = inject_heif_display_p3_icc_and_exif(&bytes, exif_tiff.as_deref()) else {
        return std::ptr::null_mut();
    };
    env.byte_array_from_slice(&patched)
        .map(|a| a.into_raw())
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_loadCalibrationJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    lens_id_j: JString<'local>,
    json_j: JString<'local>,
) -> jboolean {
    let lens_id: String = env.get_string(&lens_id_j).map(Into::into).unwrap_or_default();
    let json: String = env.get_string(&json_j).map(Into::into).unwrap_or_default();
    if lens_id.is_empty() || json.is_empty() { return 0; }
    let Ok(prof) = CameraCalibrationProfile::from_json(&json) else { return 0 };
    let mut guard = calibration_registry().write().unwrap_or_else(|e| e.into_inner());
    guard.insert(lens_id, prof);
    1
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_listLutNames<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jobjectArray {
    let names: Vec<String> = match ensure_capture() {
        Ok(m) => m.lock().unwrap_or_else(|e| e.into_inner()).luts.iter().map(|l| l.title.clone()).collect(),
        Err(_) => vec!["Neutral".into()],
    };
    let Ok(str_cls) = env.find_class("java/lang/String") else { return std::ptr::null_mut(); };
    let Ok(empty) = env.new_string("") else { return std::ptr::null_mut(); };
    let Ok(arr) = env.new_object_array(names.len() as i32, str_cls, empty) else { return std::ptr::null_mut(); };
    for (i, n) in names.iter().enumerate() {
        if let Ok(js) = env.new_string(n) {
            let _ = env.set_object_array_element(&arr, i as i32, js);
        }
    }
    arr.into_raw()
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_getAllLutAchromaticFlags<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jbooleanArray {
    let flags: Vec<jboolean> = match ensure_capture() {
        Ok(m) => m
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .luts
            .iter()
            .map(|l| if l.is_strictly_achromatic() { 1 } else { 0 })
            .collect(),
        Err(_) => vec![0],
    };
    env.new_boolean_array(flags.len() as i32)
        .and_then(|arr| {
            env.set_boolean_array_region(&arr, 0, &flags)?;
            Ok(arr.into_raw())
        })
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_getAllLutFilmFxMeta<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jfloatArray {
    // Returns interleaved [halation, grain] per LUT (2 * luts.len() floats), keeping getActiveLutInfo at 11 floats.
    let vals: Vec<f32> = match ensure_capture() {
        Ok(m) => m
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .luts
            .iter()
            .flat_map(|l| [l.film_halation, l.film_grain])
            .collect(),
        Err(_) => Vec::new(),
    };
    env.new_float_array(vals.len() as i32)
        .and_then(|arr| {
            env.set_float_array_region(&arr, 0, &vals)?;
            Ok(arr.into_raw())
        })
        .unwrap_or_else(|_| {
            clear_pending_exc(&mut env);
            std::ptr::null_mut()
        })
}

fn upsert_lut(
    guard: &mut CaptureState,
    mut lut: Lut3D,
    title: &str,
    is_bundled: bool,
    activate: bool,
) -> jint {
    if !is_bundled {
        // Never allow a user-imported `.cube` file to clobber `Neutral` or any bundled LUT,
        // and never double-append ` (User)` across restarts!
        let collides_bundled = guard
            .luts
            .iter()
            .take(guard.bundled_lut_count)
            .any(|l| l.title.eq_ignore_ascii_case(&lut.title));
        if collides_bundled {
            let raw_base = if lut.title.eq_ignore_ascii_case("Neutral") { title } else { &lut.title };
            let clean_base = raw_base.strip_suffix(" (User)").unwrap_or(raw_base);
            lut.title = format!("{clean_base} (User)");
        }
    }
    let idx = if is_bundled {
        if let Some(existing) = guard
            .luts
            .iter()
            .take(guard.bundled_lut_count)
            .enumerate()
            .skip(1)
            .find(|(_, l)| l.title.eq_ignore_ascii_case(&lut.title))
            .map(|(i, _)| i)
        {
            guard.luts[existing] = Arc::new(lut);
            existing
        } else {
            // Insert bundled LUTs strictly at the end of the bundled prefix so `bundled_lut_count`
            // remains an exact invariant even if user LUTs were already loaded!
            let insert_at = guard.bundled_lut_count.min(guard.luts.len());
            guard.luts.insert(insert_at, Arc::new(lut));
            guard.bundled_lut_count += 1;
            if guard.active_lut_idx >= insert_at {
                guard.active_lut_idx += 1;
            }
            insert_at
        }
    } else if let Some(existing) = guard
        .luts
        .iter()
        .enumerate()
        .skip(guard.bundled_lut_count)
        .find(|(_, l)| l.title.eq_ignore_ascii_case(&lut.title))
        .map(|(i, _)| i)
    {
        guard.luts[existing] = Arc::new(lut);
        existing
    } else {
        guard.luts.push(Arc::new(lut));
        guard.luts.len() - 1
    };
    if activate {
        guard.active_lut_idx = idx;
    }
    idx as jint
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_preloadLutBytes<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    title_j: JString<'local>,
    data_j: JByteArray<'local>,
) -> jint {
    let Ok(m) = ensure_capture() else { return -1 };
    let title: String = env.get_string(&title_j).map(Into::into).unwrap_or_else(|_| "LUT".into());
    let Ok(bytes) = env.convert_byte_array(&data_j) else { return -1 };
    let Ok(lut) = parse_cube(&bytes, &title) else { return -1 };
    let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
    upsert_lut(&mut guard, lut, &title, true, false)
}

/// Preloads a persisted user `.cube` LUT into the user section WITHOUT mutating `active_lut_idx`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_preloadUserLutBytes<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    title_j: JString<'local>,
    data_j: JByteArray<'local>,
) -> jint {
    let Ok(m) = ensure_capture() else { return -1 };
    let title: String = env.get_string(&title_j).map(Into::into).unwrap_or_else(|_| "LUT".into());
    let Ok(bytes) = env.convert_byte_array(&data_j) else { return -1 };
    let Ok(lut) = parse_cube(&bytes, &title) else { return -1 };
    let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
    upsert_lut(&mut guard, lut, &title, false, false)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_loadLutBytes<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    title_j: JString<'local>,
    data_j: JByteArray<'local>,
) -> jint {
    let Ok(m) = ensure_capture() else { return -1 };
    let title: String = env.get_string(&title_j).map(Into::into).unwrap_or_else(|_| "LUT".into());
    let Ok(bytes) = env.convert_byte_array(&data_j) else { return -1 };
    let Ok(lut) = parse_cube(&bytes, &title) else { return -1 };
    let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
    upsert_lut(&mut guard, lut, &title, false, true)
}

/// Removes a user-imported LUT (strictly `idx >= bundled_lut_count`) so deleted LUTs never
/// resurrect across Activity recreation inside the same process.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_removeUserLut<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    raw_name_j: JString<'local>,
) -> jboolean {
    let Ok(m) = ensure_capture() else { return 0 };
    let raw_name: String = env.get_string(&raw_name_j).map(Into::into).unwrap_or_default();
    if raw_name.is_empty() {
        return 0;
    }
    let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pos) = guard
        .luts
        .iter()
        .enumerate()
        .skip(guard.bundled_lut_count)
        .find(|(_, l)| l.title.eq_ignore_ascii_case(&raw_name))
        .map(|(i, _)| i)
    else {
        return 0;
    };
    guard.luts.remove(pos);
    if guard.active_lut_idx == pos {
        guard.active_lut_idx = 0;
    } else if guard.active_lut_idx > pos {
        guard.active_lut_idx -= 1;
    }
    1
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_setActiveLut<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    index: jint,
) -> jboolean {
    let Ok(m) = ensure_capture() else { return 0 };
    let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
    if index >= 0 && (index as usize) < guard.luts.len() {
        guard.active_lut_idx = index as usize;
        1
    } else {
        0
    }
}

fn resolve_active_lut(guard: &CaptureState, recipe: &mut DevelopRecipe) -> Option<Arc<Lut3D>> {
    let lut = if recipe.lut_mode == LutMode::AdaptiveBlend && !recipe.adaptive_blend.is_empty() {
        let matched: Vec<(&Lut3D, f32)> = recipe
            .adaptive_blend
            .iter()
            .filter_map(|entry| {
                let needle = entry.lut_id.to_lowercase();
                guard
                    .luts
                    .iter()
                    .find(|l| {
                        l.title.eq_ignore_ascii_case(&entry.lut_id)
                            || l.title.to_lowercase().contains(&needle)
                            || l.sha256.starts_with(&needle)
                    })
                    .map(|l| (l.as_ref(), entry.weight))
            })
            .collect();
        if matched.is_empty() {
            guard.luts.get(guard.active_lut_idx).map(Arc::clone)
        } else {
            blend_luts(&matched, 33, "AdaptiveBlend").ok().map(Arc::new)
        }
    } else if let Some(req_name) = recipe.lut_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if req_name.eq_ignore_ascii_case("Neutral") || req_name == "原片" {
            guard.luts.first().map(Arc::clone)
        } else {
            guard
                .luts
                .iter()
                .find(|l| l.title.eq_ignore_ascii_case(req_name))
                .map(Arc::clone)
                .or_else(|| guard.luts.get(guard.active_lut_idx).map(Arc::clone))
        }
    } else {
        guard.luts.get(guard.active_lut_idx).map(Arc::clone)
    };
    if let Some(l) = &lut {
        if matches!(recipe.lut_mode, LutMode::DisplayReferred(_)) {
            if let Some(log_space) = l.detected_log_space {
                recipe.lut_mode = LutMode::LogShaper(log_space);
                recipe.drt_mode = cam_core::DrtMode::Standard;
            } else {
                recipe.lut_mode = LutMode::DisplayReferred(l.effective_space());
            }
        }
    }
    lut
}

struct CaptureContext {
    lut_opt: Option<Arc<Lut3D>>,
    mono_active: bool,
    applied_lut: String,
    applied_drt: String,
    lut_receipt: Option<LutReceipt>,
    prep_us: u64,
    mutex_wait_us: u64,
}

fn prepare_capture_context(
    engine: &Mutex<CaptureState>,
    rads: &mut [FrameRadiometry],
    recipe: &mut DevelopRecipe,
    prof: bool,
) -> CaptureContext {
    enforce_ultra_recipe_floors(recipe);
    if !rads.is_empty() {
        let cal_guard = calibration_registry().read().unwrap_or_else(|e| e.into_inner());
        for r in rads.iter_mut() {
            if let Some(cal) = cal_guard.get(&r.lens_id) {
                r.apply_calibration(cal);
            }
        }
    }
    let t_mw = if prof { Some(Instant::now()) } else { None };
    let (lut_opt, mutex_wait_us, prep_us) = {
        let guard = engine.lock().unwrap_or_else(|e| e.into_inner());
        let mw = t_mw.map_or(0, |t| t.elapsed().as_micros() as u64);
        guard.gpu.set_profiling_enabled(prof);
        let tp = Instant::now();
        let l = resolve_active_lut(&guard, recipe);
        (l, mw, tp.elapsed().as_micros() as u64)
    };
    // Final Mono Pro authority: resolved in Rust strictly AFTER LUT resolution & ULTRA floors!
    let mono_active = cam_lut::is_mono_high_acutance_active(recipe, lut_opt.as_deref());
    if mono_active {
        // Mono Pro always uses 1-channel Luma GainMap (cutting 50MP GM buffer 75%).
        // v1.9.0: User-overrideable denoise — Android defaults Mono Pro to OFF (`monoDenoiseLevel = 0`)
        // while allowing manual override (`自动 / 柔和 / 强力`), so Rust honors `recipe.enable_chroma_denoise`
        // and `recipe.denoise_strength` without clobbering them!
        recipe.ultrahdr_rgb_gainmap = false;
    }
    let applied_lut = lut_opt.as_ref().map(|l| l.title.clone()).unwrap_or_else(|| "None".into());
    let applied_drt = format!("{:?}", recipe.drt_mode);
    let lut_receipt = lut_opt.as_ref().map(|l| l.receipt(recipe.lut_mode, recipe.lut_strength));
    CaptureContext { lut_opt, mono_active, applied_lut, applied_drt, lut_receipt, prep_us, mutex_wait_us }
}

fn compute_zoom_crop_rect(w: u32, h: u32, zoom: f32) -> (u32, u32, u32, u32) {
    if !zoom.is_finite() || zoom <= 1.01 {
        return (0, 0, w, h);
    }
    let z = zoom.clamp(1.0, 8.0);
    let cw = (((w as f32 / z).round() as u32) & !3).clamp(64.min(w), w);
    let ch = (((h as f32 / z).round() as u32) & !3).clamp(64.min(h), h);
    let x0 = ((w - cw) / 2) & !3;
    let y0 = ((h - ch) / 2) & !3;
    (x0, y0, cw, ch)
}

fn crop_gainmap_slice(
    gm: &[u8],
    gm_w: u32,
    gm_h: u32,
    gm_ch: u8,
    x0: u32,
    y0: u32,
    cw: u32,
    ch: u32,
) -> (Vec<u8>, u32, u32) {
    let ch_sz = gm_ch.max(1) as usize;
    let gcw = (cw / 4).max(1).min(gm_w);
    let gch = (ch / 4).max(1).min(gm_h);
    let gx0 = (x0 / 4).min(gm_w.saturating_sub(gcw));
    let gy0 = (y0 / 4).min(gm_h.saturating_sub(gch));
    let mut gm_out = vec![0u8; (gcw as usize) * (gch as usize) * ch_sz];
    if gm.len() >= (gm_w as usize) * (gm_h as usize) * ch_sz {
        for r in 0..gch as usize {
            let src = ((gy0 as usize + r) * gm_w as usize + gx0 as usize) * ch_sz;
            let dst = r * gcw as usize * ch_sz;
            gm_out[dst..dst + gcw as usize * ch_sz].copy_from_slice(&gm[src..src + gcw as usize * ch_sz]);
        }
    }
    (gm_out, gcw, gch)
}

fn apply_digital_zoom_crop(
    rgb8: &[u8],
    w: u32,
    h: u32,
    gm: &[u8],
    gm_w: u32,
    gm_h: u32,
    gm_ch: u8,
    zoom: f32,
) -> (Vec<u8>, u32, u32, Vec<u8>, u32, u32) {
    let (x0, y0, cw, ch) = compute_zoom_crop_rect(w, h, zoom);
    let mut rgb_out = vec![0u8; (cw as usize) * (ch as usize) * 3];
    for r in 0..ch as usize {
        let src = ((y0 as usize + r) * w as usize + x0 as usize) * 3;
        let dst = r * cw as usize * 3;
        rgb_out[dst..dst + cw as usize * 3].copy_from_slice(&rgb8[src..src + cw as usize * 3]);
    }
    let (gm_out, gcw, gch) = crop_gainmap_slice(gm, gm_w, gm_h, gm_ch, x0, y0, cw, ch);
    (rgb_out, cw, ch, gm_out, gcw, gch)
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn finalize_and_write_streamed_outputs<DngFn>(
    mut jpg_out: Option<&mut std::fs::File>,
    dng_file: Option<std::fs::File>,
    jpeg_enc: StreamedJpegBandEncoder,
    streamed_enc_us: u64,
    dev: GpuDevelopOutput,
    crop_rect: (u32, u32, u32, u32),
    zoomed: bool,
    recipe: &DevelopRecipe,
    ctx: &CaptureContext,
    unpack_us: u64,
    merge_gpu_us: u64,
    extra_mutex_wait_us: u64,
    frames_merged: u32,
    base_cpu_tmp_bytes: u64,
    prof: bool,
    t_all: Instant,
    base_ev: f32,
    dng_fn: DngFn,
) -> Result<CaptureOkResponse, String>
where
    DngFn: FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<u64, String> + Send,
{
    let applied_stops = dev.hdr_boost_stops_applied;
    let hdr_written = recipe.enable_ultrahdr
        && applied_stops.is_finite()
        && applied_stops > 0.0
        && !dev.gainmap_luma.is_empty();
    let (x0, y0, cw, ch) = crop_rect;

    let (jpg_res, dng_res) = std::thread::scope(|s| {
        let dh = dng_file.map(|df| {
            s.spawn(move || -> Result<(u64, u64, u64), String> {
                let mut bw = std::io::BufWriter::with_capacity(256 * 1024, df);
                let td = Instant::now();
                let len = dng_fn(&mut bw)?;
                let enc_us = td.elapsed().as_micros() as u64;
                let tio = Instant::now();
                bw.flush().map_err(|e| format!("dng fd flush failed: {e}"))?;
                Ok((enc_us, tio.elapsed().as_micros() as u64, len))
            })
        });
        let jr = (|| -> Result<(u64, u64, u64), String> {
            let cropped_gm;
            let uhdr_args = if hdr_written {
                let (gm_ref, gw, gh) = if zoomed {
                    cropped_gm = crop_gainmap_slice(
                        &dev.gainmap_luma, dev.gm_width, dev.gm_height, dev.gm_channels, x0, y0, cw, ch,
                    );
                    (cropped_gm.0.as_slice(), cropped_gm.1, cropped_gm.2)
                } else {
                    (dev.gainmap_luma.as_slice(), dev.gm_width, dev.gm_height)
                };
                Some((gm_ref, gw, gh, dev.gm_channels, applied_stops))
            } else {
                None
            };
            if jpeg_enc.has_streaming_file() {
                let (len, tail_enc_us, patch_io_us) = jpeg_enc
                    .finish_streaming_file(uhdr_args)
                    .map_err(|e| e.to_string())?;
                return Ok((streamed_enc_us + tail_enc_us, patch_io_us, len));
            }
            let out_f = jpg_out.take().ok_or_else(|| "missing output jpg file".to_string())?;
            let mut bw = std::io::BufWriter::with_capacity(256 * 1024, out_f);
            let tj = Instant::now();
            let len = if let Some((gm_ref, gw, gh, gm_ch, stops)) = uhdr_args {
                jpeg_enc
                    .finish_ultrahdr_to_writer(&mut bw, gm_ref, gw, gh, gm_ch, stops)
                    .map_err(|e| e.to_string())?
            } else {
                jpeg_enc.finish_sdr_to_writer(&mut bw).map_err(|e| e.to_string())?
            };
            let finish_us = tj.elapsed().as_micros() as u64;
            let tio = Instant::now();
            bw.flush().map_err(|e| format!("fd flush failed: {e}"))?;
            Ok((streamed_enc_us + finish_us, tio.elapsed().as_micros() as u64, len))
        })();
        let dr = match dh {
            Some(h) => h.join().unwrap_or_else(|_| Err("dng worker panicked".into())),
            None => Ok((0u64, 0u64, 0u64)),
        };
        (jr, dr)
    });

    let (jpeg_us, jpg_io_us, jpeg_bytes) = jpg_res?;
    let (dng_us, dng_io_us, dng_bytes) = dng_res?;
    let mut timings = dev.timings;
    timings.unpack_us = unpack_us;
    timings.prep_us = ctx.prep_us;
    timings.mutex_wait_us = ctx.mutex_wait_us + extra_mutex_wait_us;
    timings.merge_gpu_us = merge_gpu_us;
    timings.dng_encode_us = dng_us;
    timings.dng_io_us = dng_io_us;
    timings.jpeg_encode_us = jpeg_us;
    timings.jpg_io_us = jpg_io_us;
    timings.dng_bytes = dng_bytes;
    timings.jpeg_bytes = jpeg_bytes;
    timings.frames_merged = frames_merged;
    timings.hdr_headroom_stops = if hdr_written { applied_stops } else { 0.0 };
    timings.cpu_tmp_bytes = if prof {
        let stream_bufs = 256 * 1024 + if dng_bytes > 0 { 256 * 1024 } else { 0 };
        if base_cpu_tmp_bytes > 0 { base_cpu_tmp_bytes } else { stream_bufs }
    } else {
        0
    };
    timings.total_us = t_all.elapsed().as_micros() as u64;
    if prof {
        let (rss, hwm, thr) = read_proc_self_status();
        timings.rss_kb = rss;
        timings.rss_hwm_kb = hwm;
        timings.threads = thr;
    }
    Ok(CaptureOkResponse::new(timings, ctx.applied_lut.clone(), ctx.applied_drt.clone(), base_ev).with_dims(cw, ch))
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn finalize_and_write_outputs<DngFn>(
    jpg_out: &mut std::fs::File,
    dng_file: Option<std::fs::File>,
    dev: GpuDevelopOutput,
    out_w: u32,
    out_h: u32,
    jpg_rad: &FrameRadiometry,
    recipe: &DevelopRecipe,
    ctx: &CaptureContext,
    unpack_us: u64,
    merge_gpu_us: u64,
    extra_mutex_wait_us: u64,
    frames_merged: u32,
    base_cpu_tmp_bytes: u64,
    prof: bool,
    t_all: Instant,
    base_ev: f32,
    dng_fn: DngFn,
) -> Result<CaptureOkResponse, String>
where
    DngFn: FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<u64, String> + Send,
{
    let applied_stops = dev.hdr_boost_stops_applied;
    let hdr_written = recipe.enable_ultrahdr
        && applied_stops.is_finite()
        && applied_stops > 0.0
        && !dev.gainmap_luma.is_empty();
    let mut jpg_recipe = recipe.clone();
    jpg_recipe.hdr_boost_stops = if hdr_written { applied_stops } else { 0.0 };
    let (_, _, final_w, final_h) = compute_zoom_crop_rect(out_w, out_h, jpg_recipe.digital_zoom);

    let (jpg_res, dng_res) = std::thread::scope(|s| {
        let dh = dng_file.map(|df| {
            s.spawn(move || -> Result<(u64, u64, u64), String> {
                let mut bw = std::io::BufWriter::with_capacity(256 * 1024, df);
                let td = Instant::now();
                let len = dng_fn(&mut bw)?;
                let enc_us = td.elapsed().as_micros() as u64;
                let tio = Instant::now();
                bw.flush().map_err(|e| format!("dng fd flush failed: {e}"))?;
                Ok((enc_us, tio.elapsed().as_micros() as u64, len))
            })
        });
        let jr = (|| -> Result<(u64, u64, u64), String> {
            let cropped;
            let (rgb_ref, gm_ref, cw, ch, gw, gh) =
                if jpg_recipe.digital_zoom.is_finite() && jpg_recipe.digital_zoom > 1.01 {
                    cropped = apply_digital_zoom_crop(
                        &dev.rgb8, out_w, out_h, &dev.gainmap_luma, dev.gm_width, dev.gm_height,
                        dev.gm_channels, jpg_recipe.digital_zoom.clamp(1.0, 8.0),
                    );
                    (cropped.0.as_slice(), cropped.3.as_slice(), cropped.1, cropped.2, cropped.4, cropped.5)
                } else {
                    (dev.rgb8.as_slice(), dev.gainmap_luma.as_slice(), out_w, out_h, dev.gm_width, dev.gm_height)
                };
            if hdr_written {
                // Stream UltraHDR segments straight into MediaStore fd via BufWriter (kills 13 MB concat copy!).
                let tj = Instant::now();
                let mut bw = std::io::BufWriter::with_capacity(256 * 1024, &mut *jpg_out);
                let len = encode_ultrahdr_jpeg_to_writer(
                    &mut bw, rgb_ref, cw, ch, gm_ref, gw, gh, dev.gm_channels,
                    applied_stops, jpg_recipe.jpeg_quality, jpg_recipe.output_space,
                    jpg_recipe.jpeg_subsampling_444, Some(jpg_rad),
                ).map_err(|e| e.to_string())?;
                let enc_us = tj.elapsed().as_micros() as u64;
                let tio = Instant::now();
                bw.flush().map_err(|e| format!("fd flush failed: {e}"))?;
                Ok((enc_us, tio.elapsed().as_micros() as u64, len))
            } else {
                // Stream non-HDR JPEG straight into MediaStore fd via BufWriter (kills full-file Vec<u8> copy!).
                let tj = Instant::now();
                let mut bw = std::io::BufWriter::with_capacity(256 * 1024, &mut *jpg_out);
                let len = encode_jpeg_to_writer(
                    &mut bw, rgb_ref, cw, ch, jpg_recipe.jpeg_quality, jpg_recipe.output_space,
                    jpg_recipe.jpeg_subsampling_444, Some(jpg_rad), true,
                ).map_err(|e| e.to_string())?;
                let enc_us = tj.elapsed().as_micros() as u64;
                let tio = Instant::now();
                bw.flush().map_err(|e| format!("fd flush failed: {e}"))?;
                Ok((enc_us, tio.elapsed().as_micros() as u64, len))
            }
        })();
        let dr = match dh {
            Some(h) => h.join().unwrap_or_else(|_| Err("dng worker panicked".into())),
            None => Ok((0u64, 0u64, 0u64)),
        };
        (jr, dr)
    });

    let (jpeg_us, jpg_io_us, jpeg_bytes) = jpg_res?;
    let (dng_us, dng_io_us, dng_bytes) = dng_res?;
    let mut timings = dev.timings;
    timings.unpack_us = unpack_us;
    timings.prep_us = ctx.prep_us;
    timings.mutex_wait_us = ctx.mutex_wait_us + extra_mutex_wait_us;
    timings.merge_gpu_us = merge_gpu_us;
    timings.dng_encode_us = dng_us;
    timings.dng_io_us = dng_io_us;
    timings.jpeg_encode_us = jpeg_us;
    timings.jpg_io_us = jpg_io_us;
    timings.dng_bytes = dng_bytes;
    timings.jpeg_bytes = jpeg_bytes;
    timings.frames_merged = frames_merged;
    timings.hdr_headroom_stops = if hdr_written { applied_stops } else { 0.0 };
    timings.cpu_tmp_bytes = if prof {
        let stream_bufs = 256 * 1024 + if dng_bytes > 0 { 256 * 1024 } else { 0 };
        if base_cpu_tmp_bytes > 0 { base_cpu_tmp_bytes } else { stream_bufs }
    } else {
        0
    };
    timings.total_us = t_all.elapsed().as_micros() as u64;
    if prof {
        let (rss, hwm, thr) = read_proc_self_status();
        timings.rss_kb = rss;
        timings.rss_hwm_kb = hwm;
        timings.threads = thr;
    }
    Ok(CaptureOkResponse::new(timings, ctx.applied_lut.clone(), ctx.applied_drt.clone(), base_ev).with_dims(final_w, final_h))
}

#[cfg(unix)]
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_processRawCaptureFd<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    raw_buf: JByteBuffer<'local>,
    rad_json_j: JString<'local>,
    recipe_json_j: JString<'local>,
    dng_fd: jint,
    jpg_fd: jint,
) -> jstring {
    let t_all = Instant::now();
    let dng_file = take_fd_file(dng_fd);
    let mut jpg_file = take_fd_file(jpg_fd);
    // Note: release builds use panic = "abort", so safety relies on explicit input guards and Result errors.
    let _in_flight = CaptureInFlightGuard::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<CaptureOkResponse, String> {
        drain_async_reclaim();
        let jpg_file_opt = jpg_file.take().ok_or_else(|| format!("invalid output jpg fd {jpg_fd}"))?;
        let m = ensure_capture()?;
        let packed = borrow_direct_buf(&mut env, &raw_buf, "raw")?;

        let prof = PROFILER_ENABLED.load(Ordering::Relaxed);
        let t_prep = Instant::now();
        let rad_json: String = env.get_string(&rad_json_j).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?.into();
        let recipe_json: String = env.get_string(&recipe_json_j).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?.into();
        let mut rad: FrameRadiometry = serde_json::from_str(&rad_json).map_err(|e| format!("bad rad json: {e}"))?;
        let mut recipe: DevelopRecipe = serde_json::from_str(&recipe_json).map_err(|e| format!("bad recipe json: {e}"))?;
        if rad.width == 0 || rad.height == 0 {
            return Err("zero image dimensions".into());
        }
        let parse_us = t_prep.elapsed().as_micros() as u64;

        let mut ctx = prepare_capture_context(m, std::slice::from_mut(&mut rad), &mut recipe, prof);
        ctx.prep_us += parse_us;

        // Perf P1-5: Overlap DNG worker across BOTH GPU develop AND JPEG encoding (single scope)!
        let dng_rad_owned = if dng_file.is_some() { Some(dng_rad_for_recipe(&rad, &recipe)) } else { None };
        let jpg_exif_rad = zoomed_exif_rad(&rad, recipe.digital_zoom);
        std::thread::scope(|s| -> Result<CaptureOkResponse, String> {
            let rad_ref = dng_rad_owned.as_ref().unwrap_or(&rad);
            let drt_mode = recipe.drt_mode;
            let dng_ljpeg = recipe.dng_lossless_jpeg;
            let lr = ctx.lut_receipt.as_ref();
            let dh = dng_file.map(|df| {
                s.spawn(move || -> Result<(u64, u64, u64, u64), String> {
                    let tu = Instant::now();
                    let min_bytes = (rad_ref.width as usize).checked_mul(rad_ref.height as usize).and_then(|p| p.checked_mul(2)).unwrap_or(0);
                    let mut bw = std::io::BufWriter::with_capacity(256 * 1024, df);
                    if cfg!(target_endian = "little")
                        && min_bytes > 0
                        && rad_ref.raw_format == cam_core::RawFormat::Raw16Unpacked
                        && (rad_ref.row_stride as usize) == (rad_ref.width as usize) * 2
                        && (packed.as_ptr() as usize) % 2 == 0
                        && packed.len() >= min_bytes
                    {
                        let borrowed = unsafe { std::slice::from_raw_parts(packed.as_ptr() as *const u16, min_bytes / 2) };
                        let unpack_us = tu.elapsed().as_micros() as u64;
                        let td = Instant::now();
                        let len = write_bayer_dng_to_writer(&mut bw, borrowed, rad_ref, drt_mode, lr, None, dng_ljpeg, false).map_err(|e| e.to_string())?;
                        let enc_us = td.elapsed().as_micros() as u64;
                        let tio = Instant::now();
                        bw.flush().map_err(|e| format!("dng fd flush failed: {e}"))?;
                        Ok((unpack_us, enc_us, tio.elapsed().as_micros() as u64, len))
                    } else {
                        let unpacked = unpack_raw(packed, rad_ref.width, rad_ref.height, rad_ref.row_stride, rad_ref.raw_format).map_err(|e| e.to_string())?;
                        let unpack_us = tu.elapsed().as_micros() as u64;
                        let td = Instant::now();
                        let len = write_bayer_dng_to_writer(&mut bw, &unpacked, rad_ref, drt_mode, lr, None, dng_ljpeg, false).map_err(|e| e.to_string())?;
                        let enc_us = td.elapsed().as_micros() as u64;
                        let tio = Instant::now();
                        bw.flush().map_err(|e| format!("dng fd flush failed: {e}"))?;
                        Ok((unpack_us, enc_us, tio.elapsed().as_micros() as u64, len))
                    }
                })
            });
            let crop_rect = compute_zoom_crop_rect(rad.width, rad.height, recipe.digital_zoom);
            let zoomed = recipe.digital_zoom.is_finite() && recipe.digital_zoom > 1.01;
            let mut jpeg_enc = StreamedJpegBandEncoder::new(
                rad.width, rad.height, crop_rect.0, crop_rect.1, crop_rect.2, crop_rect.3,
                recipe.jpeg_quality, recipe.output_space, recipe.jpeg_subsampling_444, Some(&jpg_exif_rad), true,
            ).map_err(|e| e.to_string())?;
            let mut jpg_fallback = match jpeg_enc.try_attach_streaming_file(jpg_file_opt, recipe.enable_ultrahdr) {
                Ok(()) => None,
                Err(f) => Some(f),
            };
            let mut streamed_enc_us = 0u64;
            let full_w = rad.width;
            let tw = if prof { Some(Instant::now()) } else { None };
            let (gpu_out, mw2) = {
                let guard = m.lock().unwrap_or_else(|e| e.into_inner());
                let w = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
                let mono_enc = ctx.mono_active;
                let mut push_cb = |rgba: &[u8], sy: u32, sh: u32| -> cam_core::CamResult<()> {
                    let tj = Instant::now();
                    let r = if mono_enc {
                        jpeg_enc.push_mono_gpu_rgba_stripe(rgba, full_w, sy, sh)
                    } else {
                        jpeg_enc.push_gpu_rgba_stripe(rgba, full_w, sy, sh)
                    };
                    streamed_enc_us += tj.elapsed().as_micros() as u64;
                    r
                };
                let out = guard
                    .gpu
                    .develop_raw_striped_streamed_roi(packed, &rad, &recipe, ctx.lut_opt.as_deref(), &mut push_cb)
                    .map_err(|e| e.to_string());
                (out, w)
            };
            let jpg_resp = match gpu_out {
                Ok(dev) => finalize_and_write_streamed_outputs(
                    jpg_fallback.as_mut(), None, jpeg_enc, streamed_enc_us, dev, crop_rect, zoomed,
                    &recipe, &ctx, 0, 0, mw2, 1, 0, prof, t_all, rad.wysiwyg_baseline_ev(),
                    |_| Ok(0),
                ),
                Err(e) => {
                    let _ = jpeg_enc.abort_streaming_file();
                    Err(e)
                }
            };
            let dr = match dh {
                Some(h) => h.join().unwrap_or_else(|_| Err("dng worker panicked".into())),
                None => Ok((0u64, 0u64, 0u64, 0u64)),
            };
            let mut resp = jpg_resp?;
            let (unpack_us, dng_us, dng_io_us, dng_bytes) = dr?;
            resp.timings.unpack_us = unpack_us;
            resp.timings.dng_encode_us = dng_us;
            resp.timings.dng_io_us = dng_io_us;
            resp.timings.dng_bytes = dng_bytes;
            resp.timings.total_us = t_all.elapsed().as_micros() as u64;
            if prof {
                resp.timings.cpu_tmp_bytes = 256 * 1024 + if dng_bytes > 0 { 256 * 1024 } else { 0 };
            }
            Ok(resp)
        })
    })).unwrap_or_else(|_| Err("native panic in processRawCaptureFd".into()));
    respond_capture(&mut env, result)
}

#[cfg(unix)]
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_processRawBurstFd<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    raw_bufs: JObjectArray<'local>,
    rad_jsons: JObjectArray<'local>,
    recipe_json_j: JString<'local>,
    dng_fd: jint,
    jpg_fd: jint,
) -> jstring {
    let t_all = Instant::now();
    let dng_file = take_fd_file(dng_fd);
    let mut jpg_file = take_fd_file(jpg_fd);
    let _in_flight = CaptureInFlightGuard::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<CaptureOkResponse, String> {
        drain_async_reclaim();
        let jpg_out = jpg_file.as_mut().ok_or_else(|| format!("invalid output jpg fd {jpg_fd}"))?;
        let m = ensure_capture()?;
        let n_frames = env.get_array_length(&raw_bufs).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })? as usize;
        if n_frames == 0 { return Err("empty burst".into()); }
        let n_rads = env.get_array_length(&rad_jsons).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })? as usize;
        if n_rads < n_frames {
            return Err(format!("rad_jsons length {n_rads} < raw_bufs length {n_frames}"));
        }
        let prof = PROFILER_ENABLED.load(Ordering::Relaxed);
        let t_prep = Instant::now();
        let recipe_json: String = env.get_string(&recipe_json_j).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?.into();
        let mut recipe: DevelopRecipe = serde_json::from_str(&recipe_json).map_err(|e| format!("bad recipe json: {e}"))?;
        let parse_us = t_prep.elapsed().as_micros() as u64;

        enum RawBuf<'a> {
            Borrowed(&'a [u16]),
            Owned(Vec<u16>),
        }
        impl<'a> RawBuf<'a> {
            fn as_slice(&self) -> &[u16] {
                match self {
                    Self::Borrowed(s) => s,
                    Self::Owned(v) => v.as_slice(),
                }
            }
            fn owned_bytes(&self) -> u64 {
                match self {
                    Self::Borrowed(_) => 0,
                    Self::Owned(v) => (v.len() * 2) as u64,
                }
            }
        }
        // Keep JByteBuffer local references alive across zero-copy borrow lifetime!
        let mut _jbuf_pins: Vec<JByteBuffer<'local>> = Vec::with_capacity(n_frames);
        let mut raw_bufs_vec: Vec<RawBuf<'_>> = Vec::with_capacity(n_frames);
        let mut rads: Vec<FrameRadiometry> = Vec::with_capacity(n_frames);
        let t_u = Instant::now();
        for i in 0..n_frames {
            let obj = env.get_object_array_element(&raw_bufs, i as i32).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
            let jbuf = JByteBuffer::from(obj);
            let packed = borrow_direct_buf(&mut env, &jbuf, "burst raw")?;

            let r_jstr = JString::from(env.get_object_array_element(&rad_jsons, i as i32).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?);
            let r_json: String = env.get_string(&r_jstr).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?.into();
            let rad: FrameRadiometry = serde_json::from_str(&r_json).map_err(|e| format!("bad burst rad[{i}]: {e}"))?;
            if rad.width == 0 || rad.height == 0 {
                return Err(format!("zero burst frame[{i}] dimensions"));
            }
            if let Some(r0) = rads.first() {
                if rad.width != r0.width || rad.height != r0.height {
                    return Err(format!("mismatched burst frame[{i}] dims {}x{} vs {}x{}", rad.width, rad.height, r0.width, r0.height));
                }
                if rad.cfa_pattern != r0.cfa_pattern {
                    return Err(format!("mismatched burst frame[{i}] CFA pattern"));
                }
            }
            let min_bytes = (rad.width as usize).checked_mul(rad.height as usize).and_then(|p| p.checked_mul(2)).unwrap_or(0);
            if cfg!(target_endian = "little")
                && min_bytes > 0
                && rad.raw_format == cam_core::RawFormat::Raw16Unpacked
                && (rad.row_stride as usize) == (rad.width as usize) * 2
                && (packed.as_ptr() as usize) % 2 == 0
                && packed.len() >= min_bytes
            {
                let u16_slice = unsafe { std::slice::from_raw_parts(packed.as_ptr() as *const u16, min_bytes / 2) };
                raw_bufs_vec.push(RawBuf::Borrowed(u16_slice));
            } else {
                raw_bufs_vec.push(RawBuf::Owned(unpack_raw(packed, rad.width, rad.height, rad.row_stride, rad.raw_format).map_err(|e| e.to_string())?));
            }
            _jbuf_pins.push(jbuf);
            rads.push(rad);
        }
        let unpack_us = t_u.elapsed().as_micros() as u64;

        let mut ctx = prepare_capture_context(m, &mut rads, &mut recipe, prof);
        ctx.prep_us += parse_us;
        let cpu_tmp_bytes: u64 = if prof { raw_bufs_vec.iter().map(|u| u.owned_bytes()).sum() } else { 0 };
        let bframes: Vec<BurstFrame<'_>> = raw_bufs_vec.iter().zip(rads.iter()).map(|(b, r)| BurstFrame { bayer_u16: b.as_slice(), rad: r }).collect();

        let need_dng = dng_file.is_some();
        let is_sr2x = recipe.enable_super_res_2x && n_frames >= 2;
        let full_out_w = if is_sr2x {
            rads[0].width.checked_mul(2).ok_or_else(|| "SR2x output width overflow".to_string())?
        } else {
            rads[0].width
        };
        let full_out_h = if is_sr2x {
            rads[0].height.checked_mul(2).ok_or_else(|| "SR2x output height overflow".to_string())?
        } else {
            rads[0].height
        };
        let crop_rect = compute_zoom_crop_rect(full_out_w, full_out_h, recipe.digital_zoom);
        let zoomed = recipe.digital_zoom.is_finite() && recipe.digital_zoom > 1.01;
        let mut jpeg_enc = StreamedJpegBandEncoder::new(
            full_out_w, full_out_h, crop_rect.0, crop_rect.1, crop_rect.2, crop_rect.3,
            recipe.jpeg_quality, recipe.output_space, recipe.jpeg_subsampling_444, None, true,
        ).map_err(|e| e.to_string())?;
        let mut streamed_enc_us = 0u64;
        let (burst_res, mut extra_mw_us) = {
            let tw = if prof { Some(Instant::now()) } else { None };
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            let mw = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
            let mono_enc = ctx.mono_active;
            let mut push_cb = |rgba: &[u8], sy: u32, sh: u32| -> cam_core::CamResult<()> {
                let tj = Instant::now();
                let r = if mono_enc {
                    jpeg_enc.push_mono_gpu_rgba_stripe(rgba, full_out_w, sy, sh)
                } else {
                    jpeg_enc.push_gpu_rgba_stripe(rgba, full_out_w, sy, sh)
                };
                streamed_enc_us += tj.elapsed().as_micros() as u64;
                r
            };
            let res = if is_sr2x {
                guard.gpu.merge_and_develop_sr2x_gpu_streamed_roi(
                    &bframes, BurstMergeConfig::default(), &recipe, ctx.lut_opt.as_deref(), need_dng, &mut push_cb,
                )
            } else {
                guard.gpu.merge_and_develop_burst_gpu_streamed_roi(
                    &bframes, BurstMergeConfig::default(), &recipe, ctx.lut_opt.as_deref(), need_dng, &mut push_cb,
                )
            };
            (res, mw)
        };

        if let Ok(bres) = burst_res {
            drop(bframes);
            drop(_jbuf_pins);
            let mut jpg_rad = zoomed_exif_rad(&bres.reference_rad, recipe.digital_zoom);
            jpg_rad.width = full_out_w;
            jpg_rad.height = full_out_h;
            jpeg_enc.set_exif_rad(&jpg_rad, recipe.output_space);
            let dng_rad = dng_rad_for_recipe(&bres.reference_rad, &recipe);
            let drt_mode = recipe.drt_mode;
            let dng_ljpeg = recipe.dng_lossless_jpeg;
            let lr = ctx.lut_receipt.as_ref();
            let base_ev = bres.reference_rad.wysiwyg_baseline_ev();
            let mut lin_owned = bres.linear_bayer;
            let dng_target = if lin_owned.is_some() { dng_file } else { None };
            let normal_merged_ok = (bres.frames_used.saturating_sub(bres.short_frames_used)).max(1) as u32;
            let frames_used = bres.frames_used as u32;
            let resp = std::thread::scope(|s| {
                s.spawn(move || drop(raw_bufs_vec));
                finalize_and_write_streamed_outputs(
                    Some(jpg_out), dng_target, jpeg_enc, streamed_enc_us, bres.develop, crop_rect, zoomed,
                    &recipe, &ctx, unpack_us, bres.merge_gpu_us, extra_mw_us, frames_used, cpu_tmp_bytes,
                    prof, t_all, base_ev,
                    move |bw| {
                        let lin = lin_owned.take().ok_or_else(|| "missing linear bayer".to_string())?;
                        let res = write_hdr_linear_bayer_dng_to_writer(bw, &lin, &dng_rad, drt_mode, lr, None, dng_ljpeg, normal_merged_ok)
                            .map_err(|e| e.to_string());
                        drop(lin);
                        res
                    },
                )
            });
            enqueue_async_reclaim(purge_scudo_heap);
            return resp;
        }
        drop(jpeg_enc);

        // Safe fallback: skip redundant merge_burst_gpu retry when non-SR2x burst GPU path already failed!
        let (mut merged, merge_us, merge_mw) = {
            if is_sr2x {
                let tw = if prof { Some(Instant::now()) } else { None };
                let (gpu_m, mw) = {
                    let guard = m.lock().unwrap_or_else(|e| e.into_inner());
                    let w = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
                    let tm = Instant::now();
                    let res = guard.gpu.merge_burst_gpu_with_fp32(&bframes, BurstMergeConfig::default(), recipe.ultra_quality);
                    ((res, tm.elapsed().as_micros() as u64), w)
                };
                match gpu_m.0 {
                    Ok(res) => (res, gpu_m.1, mw),
                    Err(e) => {
                        log::warn!("GPU burst merge failed ({e}), falling back to CPU");
                        let tm = Instant::now();
                        let res = merge_burst_dct_wiener(&bframes, BurstMergeConfig::default());
                        (res, tm.elapsed().as_micros() as u64, mw)
                    }
                }
            } else {
                log::warn!("GPU 1x burst develop failed, falling back directly to CPU merge");
                let tm = Instant::now();
                let res = merge_burst_dct_wiener(&bframes, BurstMergeConfig::default());
                (res, tm.elapsed().as_micros() as u64, 0u64)
            }
        };
        extra_mw_us += merge_mw;
        let normal_frames_merged = merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32;
        drop(bframes);
        drop(raw_bufs_vec);
        drop(_jbuf_pins);
        if recipe.enable_super_res_2x {
            log::warn!("GPU SR2x unavailable, gracefully falling back to 1x burst HDR develop");
            recipe.enable_super_res_2x = false;
        }
        // Apply the exact same rendering-domain headroom resolver on emergency 1x fallbacks!
        let fb_ev_scale = 2.0_f32.powf(recipe.exposure_ev + merged.reference_rad.wysiwyg_baseline_ev());
        let fb_peak = cam_gpu::robust_p999_peak_2d(
            &merged.linear_bayer, merged.reference_rad.width, merged.reference_rad.height,
        );
        recipe.hdr_boost_stops = cam_gpu::resolve_hdr_boost_stops(
            &recipe, fb_peak, merged.short_frames_contributed, fb_ev_scale,
        );

        let tw2 = if prof { Some(Instant::now()) } else { None };
        let (gpu_out, mw2) = {
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            let w = tw2.map_or(0, |t| t.elapsed().as_micros() as u64);
            let out = guard.gpu.develop_linear_bayer_striped_burst_roi(
                &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad,
                &recipe, ctx.lut_opt.as_deref(), normal_frames_merged,
            );
            (out, w)
        };
        extra_mw_us += mw2;
        let mut dev = match gpu_out {
            Ok(out) => out,
            Err(e) => {
                log::warn!("GPU 1x burst develop fallback failed ({e}), falling back to CPU develop");
                let cpu = if dng_file.is_some() {
                    let mut bayer_copy = merged.linear_bayer.clone();
                    cam_color::develop_cpu_linear_bayer_ex(
                        &mut bayer_copy, &merged.merged_sat_mask, &merged.reference_rad,
                        &recipe, ctx.lut_opt.as_deref(), normal_frames_merged, false,
                    )
                } else {
                    cam_color::develop_cpu_linear_bayer_ex(
                        &mut merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad,
                        &recipe, ctx.lut_opt.as_deref(), normal_frames_merged, false,
                    )
                };
                let applied = if recipe.enable_ultrahdr && recipe.hdr_boost_stops.is_finite() && recipe.hdr_boost_stops > 0.0 && !cpu.gainmap_luma.is_empty() {
                    recipe.hdr_boost_stops.max(0.5)
                } else { 0.0 };
                let mut t_cpu = PerfTimings::default();
                t_cpu.backend = "cpu".into();
                GpuDevelopOutput {
                    rgb8: cpu.rgb8,
                    gainmap_luma: cpu.gainmap_luma,
                    gm_width: cpu.gm_width,
                    gm_height: cpu.gm_height,
                    gm_channels: cpu.gm_channels,
                    hdr_boost_stops_applied: applied,
                    timings: t_cpu,
                }
            }
        };
        dev.timings.iq_diag.ref_idx = merged.ref_idx as u32;
        let ref_rad = &merged.reference_rad;
        let lin_ref = &merged.linear_bayer;
        let drt_mode = recipe.drt_mode;
        let dng_ljpeg = recipe.dng_lossless_jpeg;
        let lr = ctx.lut_receipt.as_ref();
        finalize_and_write_outputs(
            jpg_out, dng_file, dev, ref_rad.width, ref_rad.height, ref_rad, &recipe, &ctx,
            unpack_us, merge_us, extra_mw_us, merged.frames_used as u32, cpu_tmp_bytes,
            prof, t_all, ref_rad.wysiwyg_baseline_ev(),
            |bw| {
                write_hdr_linear_bayer_dng_to_writer(bw, lin_ref, ref_rad, drt_mode, lr, None, dng_ljpeg, normal_frames_merged)
                    .map_err(|e| e.to_string())
            },
        )
    })).unwrap_or_else(|_| Err("native panic in processRawBurstFd".into()));
    respond_capture(&mut env, result)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_probeNpuRuntimeJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    native_lib_dir: JString<'_>,
    cache_dir: JString<'_>,
) -> jstring {
    let lib_dir = get_jstring_clean(&mut env, &native_lib_dir).ok();
    let cdir = get_jstring_clean(&mut env, &cache_dir).ok();
    let backend = QnnHtpBackend::new();
    let report = backend.probe(
        lib_dir.as_deref().filter(|s| !s.is_empty()).map(Path::new),
        cdir.as_deref().filter(|s| !s.is_empty()).map(Path::new),
    );
    let json = serde_json::to_string(&report)
        .unwrap_or_else(|_| r#"{"status":"error","verdict_zh":"NPU 探测序列化失败"}"#.into());
    new_jstring(&mut env, &json)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_setUseF16Compute(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    enabled: jboolean,
) {
    let want = enabled != 0;
    let pol = if want { F16Policy::ForceF16 } else { F16Policy::ForceF32 };
    F16_POLICY_CODE.store(pol as u8, Ordering::Relaxed);
    USE_F16_COMPUTE.store(want, Ordering::Relaxed);
    if let Some(m) = CAPTURE_ENGINE.get() {
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        guard.gpu.set_f16_policy(pol, F16_AUTO_VERIFIED.load(Ordering::Relaxed));
    }
}

/// Sets the 3-state FP16 compute policy (`"auto"`, `"force_f16"`, `"force_f32"`) plus whether the
/// persisted per-driver startup parity self-test passed (`auto_verified_ok`).
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_setF16Policy<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    policy_j: JString<'local>,
    verified_ok: jboolean,
) {
    init_logger();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let pol_str = get_jstring_clean(&mut env, &policy_j).unwrap_or_default();
        let pol = F16Policy::from_str_opt(&pol_str);
        let ok = verified_ok != 0;
        F16_POLICY_CODE.store(pol as u8, Ordering::Relaxed);
        F16_AUTO_VERIFIED.store(ok, Ordering::Relaxed);
        let want = match pol {
            F16Policy::Auto => ok,
            F16Policy::ForceF16 => true,
            F16Policy::ForceF32 => false,
        };
        USE_F16_COMPUTE.store(want, Ordering::Relaxed);
        if let Some(m) = CAPTURE_ENGINE.get() {
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            guard.gpu.set_f16_policy(pol, ok);
        }
    }));
}

/// Runs the synthetic ~256x192 FP16-vs-FP32 parity self-test (`<= 1 LSB` + `>= 50 dB` PSNR gate)
/// and returns serialized JSON `F16SelfTestReport`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_runF16ParitySelfTest<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    init_logger();
    let result: Result<String, String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let m = ensure_capture()?;
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        let rep = guard.gpu.run_f16_parity_self_test();
        serde_json::to_string(&rep).map_err(|e| e.to_string())
    }))
    .unwrap_or_else(|_| Err(take_last_panic_msg("native panic in runF16ParitySelfTest")));
    let out = result.unwrap_or_else(|e| CaptureErrResponse::new(e).to_json());
    new_jstring(&mut env, &out)
}

/// Creates an incremental `BurstAlignSession` handle so arriving Camera2 RAW frames align during
/// the HAL burst capture window. Returns a positive handle ID (>0) or 0 on error.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_createBurstAlignSession(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    expected_frames: jint,
) -> jlong {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drain_async_reclaim();
        let id = NEXT_ALIGN_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let sess = BurstAlignSession::new(BurstMergeConfig::default(), expected_frames.clamp(1, 16) as usize);
        let mut map = align_sessions().lock().unwrap_or_else(|e| e.into_inner());
        map.insert(id, Arc::new(Mutex::new(Some(sess))));
        id as jlong
    }))
    .unwrap_or(0)
}

/// Unpacks & pushes one RAW frame into an active `BurstAlignSession`, aligning it immediately on CPU.
/// Returns total pushed frames (>= 1), or -1 on error. Never locks `CAPTURE_ENGINE`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_pushBurstAlignFrame<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    session_handle: jlong,
    raw_buffer: JByteBuffer<'local>,
    radiometry_json: JString<'local>,
) -> jint {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<jint, String> {
        let id = u64::try_from(session_handle).map_err(|_| "invalid session handle".to_string())?;
        let sess_arc = {
            let map = align_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.get(&id).cloned().ok_or_else(|| "unknown burst align session".to_string())?
        };
        let rad_s = get_jstring_clean(&mut env, &radiometry_json)?;
        let mut rad: FrameRadiometry = serde_json::from_str(&rad_s).map_err(|e| format!("bad rad: {e}"))?;
        if rad.width == 0 || rad.height == 0 {
            return Err("zero frame dims".into());
        }
        apply_cached_calibration(&mut rad);
        let packed = borrow_direct_buf(&mut env, &raw_buffer, "pushBurstAlign")?;
        let n_px = (rad.width as usize)
            .checked_mul(rad.height as usize)
            .ok_or_else(|| "frame dim overflow".to_string())?;
        let min_bytes = n_px.checked_mul(2).ok_or_else(|| "raw16 byte overflow".to_string())?;
        let u16_vec = if cfg!(target_endian = "little")
            && rad.raw_format == cam_core::RawFormat::Raw16Unpacked
            && (rad.row_stride as usize) == (rad.width as usize) * 2
            && packed.len() >= min_bytes
        {
            // PERF-1 + v1.9.0: Skip zero-fill and use 4-thread parallel copy on >= 8 MiB RAW16
            // frames to saturate LPDDR5X write bandwidth during burst ingest (~3x faster).
            let mut v = Vec::<u16>::with_capacity(n_px);
            if min_bytes >= 8 * 1024 * 1024 {
                let spare = &mut v.spare_capacity_mut()[..n_px];
                let chunk_u16 = n_px.div_ceil(4).max(1);
                spare.par_chunks_mut(chunk_u16).enumerate().for_each(|(ci, dst)| {
                    let src_off = ci * chunk_u16 * 2;
                    let copy_bytes = dst.len() * 2;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            packed.as_ptr().add(src_off),
                            dst.as_mut_ptr() as *mut u8,
                            copy_bytes,
                        );
                    }
                });
                unsafe { v.set_len(n_px); }
            } else {
                unsafe {
                    std::ptr::copy_nonoverlapping(packed.as_ptr(), v.as_mut_ptr() as *mut u8, min_bytes);
                    v.set_len(n_px);
                }
            }
            v
        } else {
            unpack_raw(packed, rad.width, rad.height, rad.row_stride, rad.raw_format)
                .map_err(|e| e.to_string())?
        };
        let mut slot = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let sess = slot.as_mut().ok_or_else(|| "burst align session already consumed".to_string())?;
        let count = sess.try_push_frame(u16_vec, rad)?;
        Ok(count as jint)
    }))
    .unwrap_or(Err("native panic in pushBurstAlignFrame".into()))
    .unwrap_or(-1)
}

/// Destroys an active `BurstAlignSession` without developing (e.g., on cancelled/failed capture).
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_destroyBurstAlignSession(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    session_handle: jlong,
) {
    if let Ok(id) = u64::try_from(session_handle) {
        let removed = {
            let mut map = align_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&id)
        };
        if let Some(sess_arc) = removed {
            let _ = sess_arc.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }
}

/// Consumes an active `BurstAlignSession` and runs GPU burst/SR2x develop straight into Android
/// MediaStore file descriptors (zero duplicate alignment or raw unpack!), with full 1x/CPU fallback.
#[cfg(unix)]
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_processRawBurstSessionFd<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    session_handle: jlong,
    recipe_json_j: JString<'local>,
    dng_fd: jint,
    jpg_fd: jint,
) -> jstring {
    let t_all = Instant::now();
    let dng_file = take_fd_file(dng_fd);
    let mut jpg_file = take_fd_file(jpg_fd);
    let _in_flight = CaptureInFlightGuard::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<CaptureOkResponse, String> {
        drain_async_reclaim();
        // Consume session handle unconditionally BEFORE validating jpg_fd or JSON so invalid FDs
        // can never leak 150-300 MiB of buffered frames once Kotlin marks the session consumed.
        let id = u64::try_from(session_handle).map_err(|_| "invalid session handle".to_string())?;
        let sess_arc = {
            let mut map = align_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&id).ok_or_else(|| "unknown burst align session".to_string())?
        };
        let sess = {
            let mut slot = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            slot.take().ok_or_else(|| "burst align session already consumed".to_string())?
        };
        let jpg_file_opt = jpg_file.take().ok_or_else(|| format!("invalid output jpg fd {jpg_fd}"))?;
        if sess.is_empty() {
            return Err("empty burst align session".into());
        }
        let m = ensure_capture()?;
        let prof = PROFILER_ENABLED.load(Ordering::Relaxed);
        let t_prep = Instant::now();
        let recipe_json: String = env.get_string(&recipe_json_j).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?.into();
        let mut recipe: DevelopRecipe = serde_json::from_str(&recipe_json).map_err(|e| format!("bad recipe json: {e}"))?;
        let parse_us = t_prep.elapsed().as_micros() as u64;

        let t_finish = if prof { Some(Instant::now()) } else { None };
        let (owned, prepared) = sess.finish(false);
        let finish_cpu_us = t_finish.map_or(0, |t| t.elapsed().as_micros() as u64);
        let n_frames = owned.len();
        // Calibration was already applied once per frame inside `pushBurstAlignFrame` (avoid double BL offset!).
        let mut rads_empty: Vec<FrameRadiometry> = Vec::new();
        let mut ctx = prepare_capture_context(m, &mut rads_empty, &mut recipe, prof);
        ctx.prep_us += parse_us;
        let cpu_tmp_bytes: u64 = if prof {
            owned.iter().map(|f| (f.bayer_u16.len() * 2) as u64).sum()
        } else {
            0
        };
        let bframes: Vec<BurstFrame<'_>> = owned
            .iter()
            .map(|f| BurstFrame { bayer_u16: f.bayer_u16.as_slice(), rad: &f.rad })
            .collect();

        let need_dng = dng_file.is_some();
        let is_sr2x = recipe.enable_super_res_2x && n_frames >= 2;
        let full_out_w = if is_sr2x {
            prepared.reference_rad.width.checked_mul(2).ok_or_else(|| "SR2x output width overflow".to_string())?
        } else {
            prepared.reference_rad.width
        };
        let full_out_h = if is_sr2x {
            prepared.reference_rad.height.checked_mul(2).ok_or_else(|| "SR2x output height overflow".to_string())?
        } else {
            prepared.reference_rad.height
        };
        let crop_rect = compute_zoom_crop_rect(full_out_w, full_out_h, recipe.digital_zoom);
        let zoomed = recipe.digital_zoom.is_finite() && recipe.digital_zoom > 1.01;
        let mut initial_jpg_rad = zoomed_exif_rad(&prepared.reference_rad, recipe.digital_zoom);
        initial_jpg_rad.width = full_out_w;
        initial_jpg_rad.height = full_out_h;
        let mut jpeg_enc = StreamedJpegBandEncoder::new(
            full_out_w, full_out_h, crop_rect.0, crop_rect.1, crop_rect.2, crop_rect.3,
            recipe.jpeg_quality, recipe.output_space, recipe.jpeg_subsampling_444, Some(&initial_jpg_rad), true,
        ).map_err(|e| e.to_string())?;
        let mut jpg_fallback = match jpeg_enc.try_attach_streaming_file(jpg_file_opt, recipe.enable_ultrahdr) {
            Ok(()) => None,
            Err(f) => Some(f),
        };
        let mut streamed_enc_us = 0u64;
        let (burst_res, mut extra_mw_us) = {
            let tw = if prof { Some(Instant::now()) } else { None };
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            let mw = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
            let mono_enc = ctx.mono_active;
            let mut push_cb = |rgba: &[u8], sy: u32, sh: u32| -> cam_core::CamResult<()> {
                let tj = Instant::now();
                let r = if mono_enc {
                    jpeg_enc.push_mono_gpu_rgba_stripe(rgba, full_out_w, sy, sh)
                } else {
                    jpeg_enc.push_gpu_rgba_stripe(rgba, full_out_w, sy, sh)
                };
                streamed_enc_us += tj.elapsed().as_micros() as u64;
                r
            };
            let res = if is_sr2x {
                guard.gpu.merge_and_develop_sr2x_gpu_streamed_roi_prepared(
                    &bframes, prepared, BurstMergeConfig::default(), &recipe, ctx.lut_opt.as_deref(), need_dng, &mut push_cb,
                )
            } else {
                guard.gpu.merge_and_develop_burst_gpu_streamed_roi_prepared(
                    &bframes, prepared, BurstMergeConfig::default(), &recipe, ctx.lut_opt.as_deref(), need_dng, &mut push_cb,
                )
            };
            (res, mw)
        };
        if let Ok(mut bres) = burst_res {
            bres.develop.timings.finish_cpu_us = finish_cpu_us;
            drop(bframes);
            if !jpeg_enc.has_streaming_file() {
                let mut jpg_rad = zoomed_exif_rad(&bres.reference_rad, recipe.digital_zoom);
                jpg_rad.width = full_out_w;
                jpg_rad.height = full_out_h;
                jpeg_enc.set_exif_rad(&jpg_rad, recipe.output_space);
            }
            let dng_rad = dng_rad_for_recipe(&bres.reference_rad, &recipe);
            let drt_mode = recipe.drt_mode;
            let dng_ljpeg = recipe.dng_lossless_jpeg;
            let lr = ctx.lut_receipt.as_ref();
            let base_ev = bres.reference_rad.wysiwyg_baseline_ev();
            let mut lin_owned = bres.linear_bayer;
            let dng_target = if lin_owned.is_some() { dng_file } else { None };
            let normal_merged_ok = (bres.frames_used.saturating_sub(bres.short_frames_used)).max(1) as u32;
            let frames_used = bres.frames_used as u32;
            let resp = finalize_and_write_streamed_outputs(
                jpg_fallback.as_mut(), dng_target, jpeg_enc, streamed_enc_us, bres.develop, crop_rect, zoomed,
                &recipe, &ctx, 0, bres.merge_gpu_us, extra_mw_us, frames_used, cpu_tmp_bytes,
                prof, t_all, base_ev,
                move |bw| {
                    let lin = lin_owned.take().ok_or_else(|| "missing linear bayer".to_string())?;
                    let res = write_hdr_linear_bayer_dng_to_writer(bw, &lin, &dng_rad, drt_mode, lr, None, dng_ljpeg, normal_merged_ok)
                        .map_err(|e| e.to_string());
                    drop(lin);
                    res
                },
            );
            enqueue_async_reclaim(move || {
                drop(owned);
                purge_scudo_heap();
            });
            return resp;
        }
        let mut recovered_jpg = jpeg_enc.abort_streaming_file().or(jpg_fallback);
        let jpg_out = recovered_jpg
            .as_mut()
            .ok_or_else(|| "output jpg file unavailable after streaming abort".to_string())?;

        // Full 1x GPU -> CPU merge -> 1x GPU/CPU develop fallback (mirrors `processRawBurstFd`,
        // reusing retained owned frames with calibration already applied exactly once).
        let (mut merged, merge_us, merge_mw) = {
            if is_sr2x {
                let tw = if prof { Some(Instant::now()) } else { None };
                let (gpu_m, mw) = {
                    let guard = m.lock().unwrap_or_else(|e| e.into_inner());
                    let w = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
                    let tm = Instant::now();
                    let res = guard.gpu.merge_burst_gpu_with_fp32(&bframes, BurstMergeConfig::default(), recipe.ultra_quality);
                    ((res, tm.elapsed().as_micros() as u64), w)
                };
                match gpu_m.0 {
                    Ok(res) => (res, gpu_m.1, mw),
                    Err(e) => {
                        log::warn!("session GPU burst merge failed ({e}), falling back to CPU");
                        let tm = Instant::now();
                        let res = merge_burst_dct_wiener(&bframes, BurstMergeConfig::default());
                        (res, tm.elapsed().as_micros() as u64, mw)
                    }
                }
            } else {
                log::warn!("session GPU 1x burst develop failed, falling back directly to CPU merge");
                let tm = Instant::now();
                let res = merge_burst_dct_wiener(&bframes, BurstMergeConfig::default());
                (res, tm.elapsed().as_micros() as u64, 0u64)
            }
        };
        extra_mw_us += merge_mw;
        let normal_frames_merged = merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32;
        drop(bframes);
        drop(owned);
        if recipe.enable_super_res_2x {
            log::warn!("session GPU SR2x unavailable, gracefully falling back to 1x burst HDR develop");
            recipe.enable_super_res_2x = false;
        }
        let fb_ev_scale = 2.0_f32.powf(recipe.exposure_ev + merged.reference_rad.wysiwyg_baseline_ev());
        let fb_peak = cam_gpu::robust_p999_peak_2d(
            &merged.linear_bayer, merged.reference_rad.width, merged.reference_rad.height,
        );
        recipe.hdr_boost_stops = cam_gpu::resolve_hdr_boost_stops(
            &recipe, fb_peak, merged.short_frames_contributed, fb_ev_scale,
        );
        let tw2 = if prof { Some(Instant::now()) } else { None };
        let (gpu_out, mw2) = {
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            let w = tw2.map_or(0, |t| t.elapsed().as_micros() as u64);
            let out = guard.gpu.develop_linear_bayer_striped_burst_roi(
                &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad,
                &recipe, ctx.lut_opt.as_deref(), normal_frames_merged,
            );
            (out, w)
        };
        extra_mw_us += mw2;
        let mut dev = match gpu_out {
            Ok(out) => out,
            Err(e) => {
                log::warn!("session GPU 1x burst develop fallback failed ({e}), falling back to CPU develop");
                let cpu = if dng_file.is_some() {
                    let mut bayer_copy = merged.linear_bayer.clone();
                    cam_color::develop_cpu_linear_bayer_ex(
                        &mut bayer_copy, &merged.merged_sat_mask, &merged.reference_rad,
                        &recipe, ctx.lut_opt.as_deref(), normal_frames_merged, false,
                    )
                } else {
                    cam_color::develop_cpu_linear_bayer_ex(
                        &mut merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad,
                        &recipe, ctx.lut_opt.as_deref(), normal_frames_merged, false,
                    )
                };
                let applied = if recipe.enable_ultrahdr && recipe.hdr_boost_stops.is_finite() && recipe.hdr_boost_stops > 0.0 && !cpu.gainmap_luma.is_empty() {
                    recipe.hdr_boost_stops.max(0.5)
                } else { 0.0 };
                let mut t_cpu = PerfTimings::default();
                t_cpu.backend = "cpu".into();
                GpuDevelopOutput {
                    rgb8: cpu.rgb8,
                    gainmap_luma: cpu.gainmap_luma,
                    gm_width: cpu.gm_width,
                    gm_height: cpu.gm_height,
                    gm_channels: cpu.gm_channels,
                    hdr_boost_stops_applied: applied,
                    timings: t_cpu,
                }
            }
        };
        dev.timings.iq_diag.ref_idx = merged.ref_idx as u32;
        let ref_rad = &merged.reference_rad;
        let lin_ref = &merged.linear_bayer;
        let drt_mode = recipe.drt_mode;
        let dng_ljpeg = recipe.dng_lossless_jpeg;
        let lr = ctx.lut_receipt.as_ref();
        finalize_and_write_outputs(
            jpg_out, dng_file, dev, ref_rad.width, ref_rad.height, ref_rad, &recipe, &ctx,
            0, merge_us, extra_mw_us, merged.frames_used as u32, cpu_tmp_bytes,
            prof, t_all, ref_rad.wysiwyg_baseline_ev(),
            |bw| {
                write_hdr_linear_bayer_dng_to_writer(bw, lin_ref, ref_rad, drt_mode, lr, None, dng_ljpeg, normal_frames_merged)
                    .map_err(|e| e.to_string())
            },
        )
    }))
    .unwrap_or_else(|_| Err("native panic in processRawBurstSessionFd".into()));
    respond_capture(&mut env, result)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_analyzeRawBitDepthJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    raw_buffer: JByteBuffer<'_>,
    radiometry_json: JString<'_>,
) -> jstring {
    let result: Result<String, String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rad_s = get_jstring_clean(&mut env, &radiometry_json)?;
        let rad: FrameRadiometry = serde_json::from_str(&rad_s).map_err(|e| format!("bad rad: {e}"))?;
        let slice = borrow_direct_buf(&mut env, &raw_buffer, "analyzeRaw")?;
        let rep = analyze_raw_bit_depth(slice, &rad);
        serde_json::to_string(&rep).map_err(|e| e.to_string())
    })).unwrap_or_else(|_| Err("native panic in analyzeRawBitDepthJson".into()));
    let out = result.unwrap_or_else(|e| CaptureErrResponse::new(e).to_json());
    new_jstring(&mut env, &out)
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_benchmarkGpuF16VsF32Json(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    raw_buffer: JByteBuffer<'_>,
    radiometry_json: JString<'_>,
    recipe_json: JString<'_>,
) -> jstring {
    let _in_flight = CaptureInFlightGuard::new();
    let result: Result<String, String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rad_s = get_jstring_clean(&mut env, &radiometry_json)?;
        let rec_s = get_jstring_clean(&mut env, &recipe_json)?;
        let mut rad: FrameRadiometry = serde_json::from_str(&rad_s).map_err(|e| format!("bad rad: {e}"))?;
        let mut recipe: DevelopRecipe = serde_json::from_str(&rec_s).map_err(|e| format!("bad recipe: {e}"))?;
        let slice = borrow_direct_buf(&mut env, &raw_buffer, "benchF16")?;
        let m = ensure_capture()?;
        let ctx = prepare_capture_context(m, std::slice::from_mut(&mut rad), &mut recipe, true);
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        let rep = guard.gpu.benchmark_f16_vs_f32(slice, &rad, &recipe, ctx.lut_opt.as_deref()).map_err(|e| e.to_string())?;
        serde_json::to_string(&rep).map_err(|e| e.to_string())
    })).unwrap_or_else(|_| Err("native panic in benchmarkGpuF16VsF32Json".into()));
    let out = result.unwrap_or_else(|e| CaptureErrResponse::new(e).to_json());
    new_jstring(&mut env, &out)
}

#[allow(clippy::too_many_arguments)]
fn run_raw_to_p010_planes(
    raw_slice: &[u8],
    mut rad: FrameRadiometry,
    mut recipe: DevelopRecipe,
    y_plane: &mut [u8],
    y_stride: usize,
    uv_plane: &mut [u8],
    uv_stride: usize,
    cpu_tmp_bytes: u64,
    prof: bool,
    t_all: Instant,
) -> Result<String, String> {
    // v1.1.0: Produce full Display P3 10-bit RGB encoded via exact BT.709 limited-range YUV matrix
    // (matching MediaCodec VUI matrix_coeffs=1) and tagged with HEIF `colr` (`prof`) Display P3 ICC!
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.enable_ultrahdr = false;

    let (crop_x0, crop_y0, crop_w, crop_h) = compute_heic_crop_rect(rad.width, rad.height, recipe.digital_zoom);
    let (out_w, out_h) = if matches!(rad.orientation, 6 | 8) {
        (crop_h, crop_w)
    } else {
        (crop_w, crop_h)
    };
    let row_bytes = (out_w as usize).checked_mul(2).ok_or_else(|| "P010 row overflow".to_string())?;
    let y_needed = (out_h as usize).checked_mul(y_stride).ok_or_else(|| "P010 Y size overflow".to_string())?;
    let uv_needed = ((out_h as usize) / 2).checked_mul(uv_stride).ok_or_else(|| "P010 UV size overflow".to_string())?;
    if out_w < 2 || out_h < 2 || y_stride < row_bytes || uv_stride < row_bytes {
        return Err(format!("invalid P010 geometry/stride: {out_w}x{out_h} yStride={y_stride} uvStride={uv_stride}"));
    }
    if y_plane.len() < y_needed || uv_plane.len() < uv_needed {
        return Err(format!(
            "P010 destination planes too small: y {} < {}, uv {} < {}",
            y_plane.len(), y_needed, uv_plane.len(), uv_needed
        ));
    }

    let _in_flight = CaptureInFlightGuard::new();
    drain_async_reclaim();
    let m = ensure_capture()?;
    let ctx = prepare_capture_context(m, std::slice::from_mut(&mut rad), &mut recipe, prof);
    let full_w = rad.width;
    let mut pack_us = 0u64;
    let mut target = P010PlaneTarget {
        y_plane,
        y_stride,
        uv_plane,
        uv_stride,
        out_w,
        out_h,
        exif_orientation: rad.orientation,
        crop_x0,
        crop_y0,
        crop_w,
        crop_h,
        matrix: YcbcrMatrix::Bt709,
        full_range: false,
        seam_cy: 0,
        seam_row_a: Vec::new(),
        seam_row_b: Vec::new(),
    };
    let mut timings = {
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        let mono_p010 = ctx.mono_active;
        guard
            .gpu
            .develop_raw_rgb10_streamed_roi(raw_slice, &rad, &recipe, ctx.lut_opt.as_deref(), |view, sy, sh| {
                let tp = Instant::now();
                if mono_p010 {
                    pack_mono_rgb10a2_stripe_into_p010(view, full_w, sy, sh, &mut target);
                } else {
                    pack_rgb10a2_stripe_into_p010(view, full_w, sy, sh, &mut target);
                }
                pack_us += tp.elapsed().as_micros() as u64;
            })
            .map_err(|e| e.to_string())?
    };
    let n_bytes = y_needed.saturating_add(uv_needed);
    timings.prep_us = ctx.prep_us;
    timings.mutex_wait_us = ctx.mutex_wait_us;
    timings.jpeg_encode_us = pack_us;
    timings.jpeg_bytes = n_bytes as u64;
    timings.total_us = t_all.elapsed().as_micros() as u64;
    if prof {
        let (rss, hwm, thr) = read_proc_self_status();
        timings.rss_kb = rss;
        timings.rss_hwm_kb = hwm;
        timings.threads = thr;
        timings.cpu_tmp_bytes = cpu_tmp_bytes;
    }
    Ok(serde_json::json!({
        "ok": true,
        "width": out_w,
        "height": out_h,
        "bytes": n_bytes,
        "physicallyRotated": matches!(rad.orientation, 3 | 6 | 8),
        "appliedLut": ctx.applied_lut,
        "appliedDrt": ctx.applied_drt,
        "baseEv": rad.wysiwyg_baseline_ev(),
        "timings": timings,
    })
    .to_string())
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_processRawToP010Buf(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    raw_buffer: JByteBuffer<'_>,
    radiometry_json: JString<'_>,
    recipe_json: JString<'_>,
    p010_out_buffer: JByteBuffer<'_>,
) -> jstring {
    let t_all = Instant::now();
    let prof = PROFILER_ENABLED.load(Ordering::Relaxed);
    let result: Result<String, String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rad_s = get_jstring_clean(&mut env, &radiometry_json)?;
        let rec_s = get_jstring_clean(&mut env, &recipe_json)?;
        let rad: FrameRadiometry = serde_json::from_str(&rad_s).map_err(|e| format!("bad rad: {e}"))?;
        let recipe: DevelopRecipe = serde_json::from_str(&rec_s).map_err(|e| format!("bad recipe: {e}"))?;
        let exif_rad = zoomed_exif_rad(&rad, recipe.digital_zoom);
        cache_heic_exif_for_rad(&rad_s, &exif_rad);
        let ptr = env.get_direct_buffer_address(&raw_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let cap = env.get_direct_buffer_capacity(&raw_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let out_ptr = env.get_direct_buffer_address(&p010_out_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let out_cap = env.get_direct_buffer_capacity(&p010_out_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        if ptr.is_null() || out_ptr.is_null() || cap == 0 || out_cap == 0 {
            return Err("raw or P010 output DirectByteBuffer is null or empty".into());
        }
        let p0 = ptr as usize;
        let p1 = p0.checked_add(cap).ok_or_else(|| "raw buffer address overflow".to_string())?;
        let o0 = out_ptr as usize;
        let o1 = o0.checked_add(out_cap).ok_or_else(|| "P010 output buffer address overflow".to_string())?;
        if !(p1 <= o0 || o1 <= p0) {
            return Err("raw and P010 output DirectByteBuffers must not overlap".into());
        }
        let (_, _, crop_w, crop_h) = compute_heic_crop_rect(rad.width, rad.height, recipe.digital_zoom);
        let (out_w, out_h) = if matches!(rad.orientation, 6 | 8) { (crop_h, crop_w) } else { (crop_w, crop_h) };
        let stride = (out_w as usize).checked_mul(2).ok_or_else(|| "P010 stride overflow".to_string())?;
        let y_bytes = (out_h as usize).checked_mul(stride).ok_or_else(|| "P010 Y overflow".to_string())?;
        let uv_bytes = ((out_h as usize) / 2).checked_mul(stride).ok_or_else(|| "P010 UV overflow".to_string())?;
        let min_p010_bytes = y_bytes.checked_add(uv_bytes).ok_or_else(|| "P010 size overflow".to_string())?;
        if min_p010_bytes == 0 || out_cap < min_p010_bytes {
            return Err(format!("P010 output DirectByteBuffer too small: {out_cap} < {min_p010_bytes}"));
        }
        let raw_slice = unsafe { std::slice::from_raw_parts(ptr, cap) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, min_p010_bytes) };
        let (y_plane, uv_plane) = out_slice.split_at_mut(y_bytes);
        run_raw_to_p010_planes(raw_slice, rad, recipe, y_plane, stride, uv_plane, stride, min_p010_bytes as u64, prof, t_all)
    })).unwrap_or_else(|_| Err("native panic in processRawToP010Buf".into()));
    let json = result.unwrap_or_else(|e| CaptureErrResponse::new(e).to_json());
    new_jstring(&mut env, &json)
}

/// Fused zero-copy GPU `RGB10A2 -> P010` directly into MediaCodec's strided `DirectByteBuffer`(s),
/// eliminating BOTH the 75.5 MiB `rgb10` buffer AND the 37.7 MiB `p010Pool` + 83 ms Java copy!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_processRawToP010StridedBuf(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    raw_buffer: JByteBuffer<'_>,
    radiometry_json: JString<'_>,
    recipe_json: JString<'_>,
    y_plane_buf: JByteBuffer<'_>,
    y_offset: jint,
    y_stride: jint,
    uv_plane_buf: JByteBuffer<'_>,
    uv_offset: jint,
    uv_stride: jint,
) -> jstring {
    let t_all = Instant::now();
    let prof = PROFILER_ENABLED.load(Ordering::Relaxed);
    let result: Result<String, String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if y_offset < 0 || uv_offset < 0 || y_stride <= 0 || uv_stride <= 0 {
            return Err(format!(
                "invalid strided P010 offsets/strides: yOff={y_offset} yStride={y_stride} uvOff={uv_offset} uvStride={uv_stride}"
            ));
        }
        let rad_s = get_jstring_clean(&mut env, &radiometry_json)?;
        let rec_s = get_jstring_clean(&mut env, &recipe_json)?;
        let rad: FrameRadiometry = serde_json::from_str(&rad_s).map_err(|e| format!("bad rad: {e}"))?;
        let recipe: DevelopRecipe = serde_json::from_str(&rec_s).map_err(|e| format!("bad recipe: {e}"))?;
        let exif_rad = zoomed_exif_rad(&rad, recipe.digital_zoom);
        cache_heic_exif_for_rad(&rad_s, &exif_rad);

        let raw_ptr = env.get_direct_buffer_address(&raw_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let raw_cap = env.get_direct_buffer_capacity(&raw_buffer).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let y_base = env.get_direct_buffer_address(&y_plane_buf).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let y_cap = env.get_direct_buffer_capacity(&y_plane_buf).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let uv_base = env.get_direct_buffer_address(&uv_plane_buf).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        let uv_cap = env.get_direct_buffer_capacity(&uv_plane_buf).map_err(|e| { clear_pending_exc(&mut env); e.to_string() })?;
        if raw_ptr.is_null() || y_base.is_null() || uv_base.is_null() || raw_cap == 0 || y_cap == 0 || uv_cap == 0 {
            return Err("null or empty DirectByteBuffer in processRawToP010StridedBuf".into());
        }

        let (_, _, crop_w, crop_h) = compute_heic_crop_rect(rad.width, rad.height, recipe.digital_zoom);
        let (out_w, out_h) = if matches!(rad.orientation, 6 | 8) { (crop_h, crop_w) } else { (crop_w, crop_h) };
        let row_bytes = (out_w as usize).checked_mul(2).ok_or_else(|| "P010 row overflow".to_string())?;
        let y_off = y_offset as usize;
        let uv_off = uv_offset as usize;
        let y_st = y_stride as usize;
        let uv_st = uv_stride as usize;
        if out_w < 2 || out_h < 2 || y_st < row_bytes || uv_st < row_bytes {
            return Err(format!("invalid strided P010 geometry: {out_w}x{out_h} yStride={y_st} uvStride={uv_st}"));
        }
        let y_len = (out_h as usize).checked_mul(y_st).ok_or_else(|| "P010 Y len overflow".to_string())?;
        let uv_len = ((out_h as usize) / 2).checked_mul(uv_st).ok_or_else(|| "P010 UV len overflow".to_string())?;
        if y_len == 0 || uv_len == 0 || y_off.checked_add(y_len).map_or(true, |e| e > y_cap)
            || uv_off.checked_add(uv_len).map_or(true, |e| e > uv_cap)
        {
            return Err(format!(
                "strided P010 bounds exceeded: y=[{y_off}..+{y_len}] cap={y_cap}, uv=[{uv_off}..+{uv_len}] cap={uv_cap}"
            ));
        }

        let r0 = raw_ptr as usize;
        let r1 = r0.checked_add(raw_cap).ok_or_else(|| "raw addr overflow".to_string())?;
        let ys0 = (y_base as usize).checked_add(y_off).ok_or_else(|| "Y addr overflow".to_string())?;
        let ys1 = ys0.checked_add(y_len).ok_or_else(|| "Y end overflow".to_string())?;
        let uvs0 = (uv_base as usize).checked_add(uv_off).ok_or_else(|| "UV addr overflow".to_string())?;
        let uvs1 = uvs0.checked_add(uv_len).ok_or_else(|| "UV end overflow".to_string())?;
        if !(r1 <= ys0 || ys1 <= r0) || !(r1 <= uvs0 || uvs1 <= r0) {
            return Err("raw and MediaCodec P010 DirectByteBuffers must not overlap".into());
        }
        if !(ys1 <= uvs0 || uvs1 <= ys0) {
            return Err("P010 Y and UV output ranges must be strictly disjoint".into());
        }

        let raw_slice = unsafe { std::slice::from_raw_parts(raw_ptr, raw_cap) };
        if y_base == uv_base {
            // Single contiguous MediaCodec input DirectByteBuffer: split safely from one base slice!
            if y_cap != uv_cap {
                return Err(format!("mismatched capacities for shared P010 base buffer: yCap={y_cap} uvCap={uv_cap}"));
            }
            let full = unsafe { std::slice::from_raw_parts_mut(y_base, y_cap) };
            if y_off + y_len <= uv_off {
                let (left, right) = full.split_at_mut(uv_off);
                let y_plane = &mut left[y_off..y_off + y_len];
                let uv_plane = &mut right[..uv_len];
                run_raw_to_p010_planes(raw_slice, rad, recipe, y_plane, y_st, uv_plane, uv_st, 0, prof, t_all)
            } else {
                let (left, right) = full.split_at_mut(y_off);
                let uv_plane = &mut left[uv_off..uv_off + uv_len];
                let y_plane = &mut right[..y_len];
                run_raw_to_p010_planes(raw_slice, rad, recipe, y_plane, y_st, uv_plane, uv_st, 0, prof, t_all)
            }
        } else {
            let y_plane = unsafe { std::slice::from_raw_parts_mut(y_base.add(y_off), y_len) };
            let uv_plane = unsafe { std::slice::from_raw_parts_mut(uv_base.add(uv_off), uv_len) };
            run_raw_to_p010_planes(raw_slice, rad, recipe, y_plane, y_st, uv_plane, uv_st, 0, prof, t_all)
        }
    })).unwrap_or_else(|_| Err("native panic in processRawToP010StridedBuf".into()));
    let json = result.unwrap_or_else(|e| CaptureErrResponse::new(e).to_json());
    new_jstring(&mut env, &json)
}

/// Pins ONLY the calling background thread to the strictly lowest `cpuinfo_max_freq`
/// cluster (never called on hot GL/Camera2/capture/rayon threads so child clones cannot
/// inherit a narrowed mask). Discovers topology dynamically once and caches it in `OnceLock`.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_pinCurrentThreadToEfficiencyCluster(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jstring {
    let status = pin_calling_thread_efficiency();
    new_jstring(&mut env, &status)
}

/// Pins the calling worker thread (`rawstock-gl-preview`, `rawstock-cam2`, `rawstock-heic-codec`, `rawstock-rayon-*`)
/// to all non-Prime performance cores (`0.70*max <= freq < max`: 6x 3.6 GHz Oryon Perf on SM8850),
/// keeping the 4.6 GHz Prime cores in deep C-state without harming latency!
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_pinCurrentThreadNonPrime(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jstring {
    let status = pin_calling_thread_non_prime();
    new_jstring(&mut env, &status)
}

#[cfg(target_os = "android")]
fn cached_cpu_topology() -> &'static [(usize, u64)] {
    static CPU_TOPO: OnceLock<Vec<(usize, u64)>> = OnceLock::new();
    CPU_TOPO.get_or_init(|| {
        let mut freqs: Vec<(usize, u64)> = Vec::new();
        for cpu in 0..16usize {
            let p_info = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            let p_scale = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq");
            let raw = std::fs::read_to_string(&p_info).or_else(|_| std::fs::read_to_string(&p_scale));
            if let Ok(s) = raw {
                if let Ok(khz) = s.trim().parse::<u64>() {
                    if khz > 0 {
                        freqs.push((cpu, khz));
                    }
                }
            }
        }
        freqs
    })
}

#[cfg(target_os = "android")]
fn non_prime_cpus() -> Vec<usize> {
    let freqs = cached_cpu_topology();
    if freqs.len() < 4 {
        return Vec::new();
    }
    let max_khz = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
    let min_band = (max_khz * 70) / 100;
    freqs
        .iter()
        .filter(|&&(_, khz)| khz >= min_band && khz < max_khz)
        .map(|&(cpu, _)| cpu)
        .collect()
}

#[cfg(target_os = "android")]
fn set_thread_cpu_mask(cpus: &[usize]) -> i32 {
    #[repr(C)]
    struct CpuSet([u64; 16]); // 128 bytes = CPU_SETSIZE (1024) on Linux LP64 (aarch64)
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }
    let mut set = CpuSet([0u64; 16]);
    for &cpu in cpus {
        if cpu < 64 {
            set.0[0] |= 1u64 << cpu;
        }
    }
    unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) }
}

#[cfg(target_os = "android")]
fn pin_calling_thread_non_prime() -> String {
    let picked = non_prime_cpus();
    if picked.len() < 4 {
        return "unpinned_asym".to_string();
    }
    let rc = set_thread_cpu_mask(&picked);
    if rc == 0 {
        let list = picked.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
        format!("non_prime:{list}")
    } else {
        format!("err:{rc}")
    }
}

#[cfg(not(target_os = "android"))]
fn pin_calling_thread_non_prime() -> String {
    "host_noop".to_string()
}

#[cfg(target_os = "android")]
fn pin_calling_thread_efficiency() -> String {
    let freqs = cached_cpu_topology();
    if freqs.len() < 2 {
        return "sysfs_unavailable".to_string();
    }
    let min_khz = freqs.iter().map(|&(_, f)| f).min().unwrap_or(0);
    let max_khz = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
    if min_khz == 0 || max_khz <= min_khz {
        return format!("homogeneous:{}MHz", min_khz / 1000);
    }
    let picked: Vec<usize> = freqs
        .iter()
        .filter(|&&(_, khz)| khz == min_khz)
        .map(|&(cpu, _)| cpu)
        .collect();
    if picked.is_empty() {
        return "empty_set".to_string();
    }
    let rc = set_thread_cpu_mask(&picked);
    if rc == 0 {
        let list = picked.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
        format!("cpus:{list} ({}<{}MHz)", min_khz / 1000, max_khz / 1000)
    } else {
        format!("err:{rc}")
    }
}

#[cfg(not(target_os = "android"))]
fn pin_calling_thread_efficiency() -> String {
    "host_noop".to_string()
}

/// Allocates a 16-byte-aligned zeroed native buffer outside Android ART's Java heap
/// (`maxMemory()`), tracked in `OFFHEAP_ALLOCS` for double-free-safe explicit release.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_allocOffHeapBuffer<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    bytes: jint,
) -> jobject {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if bytes <= 0 {
            return std::ptr::null_mut();
        }
        let len = bytes as usize;
        if len > OFFHEAP_MAX_BYTES {
            return std::ptr::null_mut();
        }
        let Ok(layout) = Layout::from_size_align(len, OFFHEAP_ALIGN) else {
            return std::ptr::null_mut();
        };
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return std::ptr::null_mut();
        }
        let addr = ptr as usize;
        {
            let mut reg = offheap_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.insert(addr, len);
        }
        match unsafe { env.new_direct_byte_buffer(ptr, len) } {
            Ok(bb) => bb.into_raw(),
            Err(_) => {
                clear_pending_exc(&mut env);
                let mut reg = offheap_registry().lock().unwrap_or_else(|e| e.into_inner());
                if reg.remove(&addr).is_some() {
                    unsafe { dealloc(ptr, layout) };
                }
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Explicitly frees a buffer previously created by `allocOffHeapBuffer`.
/// Ignores foreign, truncated-slice, or already-freed buffers safely via registry + capacity check.
#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_freeOffHeapBuffer<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    buffer: JByteBuffer<'local>,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Ok(ptr) = env.get_direct_buffer_address(&buffer) else {
            clear_pending_exc(&mut env);
            return;
        };
        let Ok(cap) = env.get_direct_buffer_capacity(&buffer) else {
            clear_pending_exc(&mut env);
            return;
        };
        if ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        let len_opt = {
            let mut reg = offheap_registry().lock().unwrap_or_else(|e| e.into_inner());
            match reg.get(&addr).copied() {
                Some(len) if len == cap => reg.remove(&addr),
                _ => None,
            }
        };
        if let Some(len) = len_opt {
            if let Ok(layout) = Layout::from_size_align(len, OFFHEAP_ALIGN) {
                unsafe { dealloc(ptr, layout) };
            }
        }
    }));
}

#[no_mangle]
pub extern "system" fn Java_dev_rawstock_cam_NativeBridge_reservedPing(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jlong {
    2
}
