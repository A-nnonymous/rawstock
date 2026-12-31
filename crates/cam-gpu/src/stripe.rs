//! Checked readback state machine, safe timestamp queries, and unified ping-pong stripe runner.

use cam_core::{CamError, CamResult};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_ERR: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadbackState {
    Idle,
    Mapping,
    Mapped,
    Poisoned,
}

/// Safe `wgpu` staging readback buffer that verifies `map_async` errors and never calls
/// `unmap()` on a buffer whose `poll()` failed or whose mapping callback reported an error.
pub struct ReadbackSlot {
    buf: wgpu::Buffer,
    cap: u64,
    state: ReadbackState,
    status: Arc<AtomicU8>,
}

impl ReadbackSlot {
    pub fn new(buf: wgpu::Buffer, cap: u64) -> Self {
        Self {
            buf,
            cap,
            state: ReadbackState::Idle,
            status: Arc::new(AtomicU8::new(MAP_PENDING)),
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    pub fn is_usable(&self, need_bytes: u64) -> bool {
        self.state == ReadbackState::Idle && self.cap >= need_bytes
    }

    pub fn begin_map(&mut self, len: u64) {
        self.status.store(MAP_PENDING, Ordering::Release);
        let st = Arc::clone(&self.status);
        self.state = ReadbackState::Mapping;
        self.buf.slice(0..len).map_async(wgpu::MapMode::Read, move |res| {
            st.store(if res.is_ok() { MAP_OK } else { MAP_ERR }, Ordering::Release);
        });
    }

    pub fn mark_poisoned(&mut self) {
        self.state = ReadbackState::Poisoned;
    }

    /// Reads the mapped slice strictly after `device.poll(Wait)` returned `Ok`.
    /// Returns `Err` and poisons the slot if `map_async` failed.
    pub fn map_and_read<R, F>(&mut self, len: u64, label: &str, f: F) -> CamResult<R>
    where
        F: FnOnce(&[u8]) -> R,
    {
        if self.state != ReadbackState::Mapping {
            self.state = ReadbackState::Poisoned;
            return Err(CamError::Gpu(format!("{label}: readback not in mapping state")));
        }
        let code = self.status.load(Ordering::Acquire);
        if code != MAP_OK {
            self.state = ReadbackState::Poisoned;
            return Err(CamError::Gpu(format!("{label}: map_async failed (status={code})")));
        }
        let view = match self.buf.slice(0..len).get_mapped_range() {
            Ok(v) => v,
            Err(e) => {
                self.state = ReadbackState::Poisoned;
                return Err(CamError::Gpu(format!("{label}: get_mapped_range failed: {e}")));
            }
        };
        self.state = ReadbackState::Mapped;
        let out = f(&view);
        drop(view);
        self.buf.unmap();
        self.state = ReadbackState::Idle;
        Ok(out)
    }

    pub fn is_poisoned(&self) -> bool {
        self.state == ReadbackState::Poisoned
    }
}

/// Ensures a `ReadbackSlot` held in an `Option` has `cap >= min_bytes` and is not poisoned.
pub fn ensure_readback_slot<'a>(
    slot: &'a mut Option<ReadbackSlot>,
    device: &wgpu::Device,
    label: &str,
    min_bytes: u64,
) -> &'a mut ReadbackSlot {
    let need = min_bytes.max(16);
    let realloc = match slot {
        Some(s) => !s.is_usable(need),
        None => true,
    };
    if realloc {
        let cap = if need >= 1024 * 1024 {
            need.div_ceil(1024 * 1024) * (1024 * 1024)
        } else {
            need.next_power_of_two().max(need)
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        *slot = Some(ReadbackSlot::new(buf, cap));
    }
    slot.as_mut().unwrap()
}

/// Maximum timed sub-pass pairs per stripe/band (`v2.3.0`: raised 64 -> 128 to support
/// per-dispatch GPU timestamps across up to 8 horizontal tiles × 12 stages = 96 <= 128).
pub const MAX_TS_PAIRS: usize = 128;
const TS_QUERY_COUNT: u32 = (MAX_TS_PAIRS * 2) as u32;
const TS_BUF_BYTES: u64 = (TS_QUERY_COUNT as u64) * 8;

/// Logical GPU pipeline stage bucket for per-pass & per-dispatch hardware timestamp profiling.
pub const STAGE_PASS1: u8 = 0;
pub const STAGE_OPTICS_DENOISE: u8 = 1;
pub const STAGE_OPTICS_LC_PSF: u8 = 2;
pub const STAGE_PASS2: u8 = 3;
pub const STAGE_OPTICS_MACRO_PYR: u8 = 4;
pub const STAGE_OPTICS_WARP: u8 = 5;
pub const STAGE_OPTICS_DENOISE_STEP1: u8 = 6;
pub const STAGE_OPTICS_DENOISE_S2: u8 = 7;
pub const STAGE_OPTICS_DENOISE_S4: u8 = 8;
pub const STAGE_OPTICS_LC_ONLY: u8 = 9;
pub const STAGE_OPTICS_PSF_PASS2: u8 = 10;
pub const STAGE_OPTICS_MACRO_DOWN: u8 = 11;
pub const STAGE_OPTICS_MACRO_ATROUS: u8 = 12;
pub const STAGE_OPTICS_MACRO_JBU: u8 = 13;

#[derive(Debug, Default, Clone, Copy)]
pub struct StripePassHwUs {
    pub pass1_us: u64,
    pub optics_warp_us: u64,
    pub optics_denoise_us: u64,
    pub optics_denoise_step1_us: u64,
    pub optics_denoise_s2_us: u64,
    pub optics_denoise_s4_us: u64,
    pub optics_macro_pyr_us: u64,
    pub optics_macro_down_us: u64,
    pub optics_macro_atrous_us: u64,
    pub optics_macro_jbu_us: u64,
    pub optics_lc_psf_us: u64,
    pub optics_lc_only_us: u64,
    pub optics_psf_pass2_us: u64,
    pub pass2_us: u64,
    pub ts_overflow_count: u32,
}

impl StripePassHwUs {
    #[inline]
    pub fn total_us(&self) -> u64 {
        self.pass1_us
            + self.optics_warp_us
            + self.optics_denoise_us
            + self.optics_macro_pyr_us
            + self.optics_lc_psf_us
            + self.pass2_us
    }

    #[inline]
    pub fn add_stage(&mut self, stage: u8, us: u64) {
        match stage {
            STAGE_PASS1 => self.pass1_us += us,
            STAGE_OPTICS_WARP => self.optics_warp_us += us,
            STAGE_OPTICS_DENOISE => self.optics_denoise_us += us,
            STAGE_OPTICS_DENOISE_STEP1 => {
                self.optics_denoise_step1_us += us;
                self.optics_denoise_us += us;
            }
            STAGE_OPTICS_DENOISE_S2 => {
                self.optics_denoise_s2_us += us;
                self.optics_denoise_us += us;
            }
            STAGE_OPTICS_DENOISE_S4 => {
                self.optics_denoise_s4_us += us;
                self.optics_denoise_us += us;
            }
            STAGE_OPTICS_MACRO_PYR => self.optics_macro_pyr_us += us,
            STAGE_OPTICS_MACRO_DOWN => {
                self.optics_macro_down_us += us;
                self.optics_macro_pyr_us += us;
            }
            STAGE_OPTICS_MACRO_ATROUS => {
                self.optics_macro_atrous_us += us;
                self.optics_macro_pyr_us += us;
            }
            STAGE_OPTICS_MACRO_JBU => {
                self.optics_macro_jbu_us += us;
                self.optics_macro_pyr_us += us;
            }
            STAGE_OPTICS_LC_PSF => self.optics_lc_psf_us += us,
            STAGE_OPTICS_LC_ONLY => {
                self.optics_lc_only_us += us;
                self.optics_lc_psf_us += us;
            }
            STAGE_OPTICS_PSF_PASS2 => {
                self.optics_psf_pass2_us += us;
                self.optics_lc_psf_us += us;
            }
            _ => self.pass2_us += us,
        }
    }

    #[inline]
    pub fn accumulate(&mut self, other: &Self) {
        self.pass1_us += other.pass1_us;
        self.optics_warp_us += other.optics_warp_us;
        self.optics_denoise_us += other.optics_denoise_us;
        self.optics_denoise_step1_us += other.optics_denoise_step1_us;
        self.optics_denoise_s2_us += other.optics_denoise_s2_us;
        self.optics_denoise_s4_us += other.optics_denoise_s4_us;
        self.optics_macro_pyr_us += other.optics_macro_pyr_us;
        self.optics_macro_down_us += other.optics_macro_down_us;
        self.optics_macro_atrous_us += other.optics_macro_atrous_us;
        self.optics_macro_jbu_us += other.optics_macro_jbu_us;
        self.optics_lc_psf_us += other.optics_lc_psf_us;
        self.optics_lc_only_us += other.optics_lc_only_us;
        self.optics_psf_pass2_us += other.optics_psf_pass2_us;
        self.pass2_us += other.pass2_us;
        self.ts_overflow_count = self.ts_overflow_count.saturating_add(other.ts_overflow_count);
    }
}

pub struct TimestampSlot {
    pub qs: wgpu::QuerySet,
    pub resolve: wgpu::Buffer,
    pub rb: ReadbackSlot,
    pub period_ns: f32,
}

impl TimestampSlot {
    pub fn new(device: &wgpu::Device, idx: usize, period_ns: f32) -> Self {
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(if idx == 0 { "ts-qs-0" } else { "ts-qs-1" }),
            ty: wgpu::QueryType::Timestamp,
            count: TS_QUERY_COUNT,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if idx == 0 { "ts-res-0" } else { "ts-res-1" }),
            size: TS_BUF_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if idx == 0 { "ts-rb-0" } else { "ts-rb-1" }),
            size: TS_BUF_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { qs, resolve, rb: ReadbackSlot::new(rb_buf, TS_BUF_BYTES), period_ns }
    }

    pub fn read_stages_us_after_poll(
        &mut self,
        n_pairs: usize,
        pair_stages: &[u8; MAX_TS_PAIRS],
    ) -> StripePassHwUs {
        if n_pairs == 0 {
            return StripePassHwUs::default();
        }
        let period = self.period_ns;
        let bytes = (n_pairs * 16) as u64;
        self.rb
            .map_and_read(bytes, "ts-rb", |view| {
                let mut acc = StripePassHwUs::default();
                for p in 0..n_pairs {
                    let off = p * 16;
                    if off + 16 <= view.len() {
                        let t0 = u64::from_le_bytes(view[off..off + 8].try_into().unwrap_or([0; 8]));
                        let t1 = u64::from_le_bytes(view[off + 8..off + 16].try_into().unwrap_or([0; 8]));
                        let us = ((t1.saturating_sub(t0) as f64) * (period as f64) / 1000.0).max(0.0) as u64;
                        acc.add_stage(pair_stages[p], us);
                    }
                }
                acc
            })
            .unwrap_or_default()
    }
}

/// Pass encoder that runs a single fused `ComputePass` during normal capture (`!profiled`) and
/// splits logical stages into hardware-timestamped sub-passes only when profiling is active.
pub struct StripePassEncoder<'enc> {
    enc: &'enc mut wgpu::CommandEncoder,
    qs: Option<&'enc wgpu::QuerySet>,
    label: &'enc str,
    next_pair: usize,
    overflow_count: u32,
    pair_stages: [u8; MAX_TS_PAIRS],
}

impl<'enc> StripePassEncoder<'enc> {
    #[inline]
    pub fn is_profiled(&self) -> bool {
        self.qs.is_some()
    }

    /// Runs a single fused compute pass (zero overhead when profiling is disabled).
    #[inline]
    pub fn run_fused(&mut self, f: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let ts_writes = if let Some(qs) = self.qs {
            if self.next_pair < MAX_TS_PAIRS {
                let p = self.next_pair;
                self.next_pair += 1;
                self.pair_stages[p] = STAGE_PASS1;
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some((p * 2) as u32),
                    end_of_pass_write_index: Some((p * 2 + 1) as u32),
                })
            } else {
                self.overflow_count = self.overflow_count.saturating_add(1);
                None
            }
        } else {
            None
        };
        let mut cp = self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            timestamp_writes: ts_writes,
        });
        f(&mut cp);
    }

    /// Runs a timed logical sub-pass (`STAGE_PASS1`, `STAGE_OPTICS_WARP`, `STAGE_OPTICS_DENOISE`,
    /// `STAGE_OPTICS_MACRO_PYR`, `STAGE_OPTICS_LC_PSF`, or `STAGE_PASS2`) when profiling is active.
    #[inline]
    pub fn stage(&mut self, stage_kind: u8, f: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let ts_writes = if let Some(qs) = self.qs {
            if self.next_pair < MAX_TS_PAIRS {
                let p = self.next_pair;
                self.next_pair += 1;
                self.pair_stages[p] = stage_kind;
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some((p * 2) as u32),
                    end_of_pass_write_index: Some((p * 2 + 1) as u32),
                })
            } else {
                self.overflow_count = self.overflow_count.saturating_add(1);
                None
            }
        } else {
            None
        };
        let mut cp = self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            timestamp_writes: ts_writes,
        });
        f(&mut cp);
    }
}

pub struct StripeSpan {
    pub stripe_y: u32,
    pub sh: u32,
    pub ext_y0: u32,
    pub ext_h: u32,
    pub top_halo: u32,
    pub is_first: bool,
    pub is_last: bool,
}

#[derive(Default)]
pub struct StripeRunStats {
    pub gpu_wall_us: u64,
    pub gpu_submit_wait_us: u64,
    pub gpu_readback_copy_us: u64,
    pub gpu_hw_pass_us: u64,
    pub pass_hw_us: StripePassHwUs,
    pub stripe_count: u32,
}

/// Runs a 2-slot double-buffered ping-pong compute stripe loop with checked `map_async`
/// readback, safe `TimestampSlot` cleanup, and NEON RGBA->RGB8 unpacking or zero-copy streaming callbacks.
pub enum StripeOut<'a> {
    Rgb8(&'a mut [u8]),
    Rgba8Callback(&'a mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>),
    Rgb10(&'a mut [u16]),
    Rgb10Callback(&'a mut dyn FnMut(&[u8], u32, u32)),
}

#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    halo: u32,
    stripe_core_max_h: u32,
    ultrahdr_active: bool,
    clear_gm_buf: bool,
    gm_buf: &wgpu::Buffer,
    gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    rgb8_out: &mut [u8],
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    run_striped_compute_sink(
        device, queue, label, width, height, None, halo, stripe_core_max_h,
        ultrahdr_active, clear_gm_buf, gm_buf, gm_rb, gm_bytes, sdr_bufs, sdr_rbs, ts_slots,
        prof, StripeOut::Rgb8(rgb8_out), prepare_stripe, encode_stripe,
    )
}

/// Vertical-ROI variant of `run_striped_compute`: computes and reads back only rows inside
/// `y_range` (aligned to 4-row multiples so GainMap & SR2x 2x2 quads align seamlessly!).
#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_roi<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    y_range: Option<(u32, u32)>,
    halo: u32,
    stripe_core_max_h: u32,
    ultrahdr_active: bool,
    clear_gm_buf: bool,
    gm_buf: &wgpu::Buffer,
    gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    rgb8_out: &mut [u8],
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    run_striped_compute_sink(
        device, queue, label, width, height, y_range, halo, stripe_core_max_h,
        ultrahdr_active, clear_gm_buf, gm_buf, gm_rb, gm_bytes, sdr_bufs, sdr_rbs, ts_slots,
        prof, StripeOut::Rgb8(rgb8_out), prepare_stripe, encode_stripe,
    )
}

/// Streaming RGBA8 vertical-ROI variant: delivers each mapped RGBA8 GPU stripe directly to
/// `on_stripe(rgba_bytes, stripe_y, stripe_h)` overlapped with the next GPU stripe (zero `151 MiB rgb8`!).
#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_rgba8_callback_roi<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    y_range: Option<(u32, u32)>,
    halo: u32,
    stripe_core_max_h: u32,
    ultrahdr_active: bool,
    clear_gm_buf: bool,
    gm_buf: &wgpu::Buffer,
    gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    on_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    run_striped_compute_sink(
        device, queue, label, width, height, y_range, halo, stripe_core_max_h,
        ultrahdr_active, clear_gm_buf, gm_buf, gm_rb, gm_bytes, sdr_bufs, sdr_rbs, ts_slots,
        prof, StripeOut::Rgba8Callback(on_stripe), prepare_stripe, encode_stripe,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_rgb10<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    halo: u32,
    stripe_core_max_h: u32,
    ultrahdr_active: bool,
    gm_buf: &wgpu::Buffer,
    gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    rgb10_out: &mut [u16],
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    run_striped_compute_sink(
        device, queue, label, width, height, None, halo, stripe_core_max_h,
        ultrahdr_active, ultrahdr_active, gm_buf, gm_rb, gm_bytes, sdr_bufs, sdr_rbs, ts_slots,
        prof, StripeOut::Rgb10(rgb10_out), prepare_stripe, encode_stripe,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_rgb10_callback<S, PrepFn, EncFn, CbFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    halo: u32,
    stripe_core_max_h: u32,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    gm_buf: &wgpu::Buffer,
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    on_stripe: CbFn,
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
    CbFn: FnMut(&[u8], u32, u32),
{
    run_striped_compute_rgb10_callback_roi(
        device, queue, label, width, height, None, halo, stripe_core_max_h,
        sdr_bufs, sdr_rbs, gm_buf, ts_slots, prof, on_stripe, prepare_stripe, encode_stripe,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_rgb10_callback_roi<S, PrepFn, EncFn, CbFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    y_range: Option<(u32, u32)>,
    halo: u32,
    stripe_core_max_h: u32,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    gm_buf: &wgpu::Buffer,
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    mut on_stripe: CbFn,
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
    CbFn: FnMut(&[u8], u32, u32),
{
    run_striped_compute_sink(
        device, queue, label, width, height, y_range, halo, stripe_core_max_h,
        false, false, gm_buf, None, 0, sdr_bufs, sdr_rbs, ts_slots,
        prof, StripeOut::Rgb10Callback(&mut on_stripe), prepare_stripe, encode_stripe,
    )
}

/// Unified public sink entrypoint used by `develop.rs` and `sr2x_gpu.rs`.
#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_sink<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    y_range: Option<(u32, u32)>,
    halo: u32,
    stripe_core_max_h: u32,
    ultrahdr_active: bool,
    clear_gm_buf: bool,
    gm_buf: &wgpu::Buffer,
    gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    out_sink: StripeOut<'_>,
    prepare_stripe: PrepFn,
    encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    run_striped_compute_sink_ybounds(
        device, queue, label, width, height, y_range, halo, stripe_core_max_h,
        None, ultrahdr_active, clear_gm_buf, gm_buf, gm_rb, gm_bytes,
        sdr_bufs, sdr_rbs, ts_slots, prof, out_sink, prepare_stripe, encode_stripe,
    )
}

/// Sink entrypoint accepting an optional per-stripe tight `(ext_y0, ext_y1)` bounding closure
/// (used for Brown-Conrady LDC / TCA so center stripes avoid paying corner distortion halos).
#[allow(clippy::too_many_arguments)]
pub fn run_striped_compute_sink_ybounds<S, PrepFn, EncFn>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    y_range: Option<(u32, u32)>,
    halo: u32,
    stripe_core_max_h: u32,
    y_bounds_fn: Option<&dyn Fn(u32, u32) -> (u32, u32)>,
    ultrahdr_active: bool,
    clear_gm_buf: bool,
    gm_buf: &wgpu::Buffer,
    mut gm_rb: Option<&mut ReadbackSlot>,
    gm_bytes: u64,
    sdr_bufs: &[wgpu::Buffer; 2],
    sdr_rbs: &mut [ReadbackSlot; 2],
    mut ts_slots: Option<&mut [TimestampSlot; 2]>,
    prof: bool,
    mut out_sink: StripeOut<'_>,
    mut prepare_stripe: PrepFn,
    mut encode_stripe: EncFn,
) -> CamResult<StripeRunStats>
where
    PrepFn: FnMut(&StripeSpan, usize) -> S,
    EncFn: FnMut(&mut StripePassEncoder<'_>, &StripeSpan, usize, &S),
{
    let mut stats = StripeRunStats::default();
    struct InflightStripe {
        slot: usize,
        stripe_y: u32,
        sh: u32,
        sub_idx: Option<wgpu::SubmissionIndex>,
        ts_pairs: usize,
        ts_stages: [u8; MAX_TS_PAIRS],
    }
    let mut inflight: Option<InflightStripe> = None;
    let (y_start, y_end) = match y_range {
        Some((ys, ye)) => {
            let s = (ys & !3).min(height);
            let e = ((ye.saturating_add(3)) & !3).min(height);
            if s < e { (s, e) } else { (0, height) }
        }
        None => (0, height),
    };
    let mut stripe_y = y_start;
    let mut slot = 0usize;
    let t_gpu = Instant::now();
    let use_ts = prof && ts_slots.is_some();

    let drain_one = |prev: InflightStripe,
                     sdr_rbs: &mut [ReadbackSlot; 2],
                     ts_slots: &mut Option<&mut [TimestampSlot; 2]>,
                     stats: &mut StripeRunStats,
                     sink: &mut StripeOut<'_>,
                     other_slot: Option<usize>,
                     mut gm_pending: Option<&mut Option<&mut ReadbackSlot>>|
     -> CamResult<()> {
        let prev_slot = prev.slot;
        let prev_y = prev.stripe_y;
        let prev_h = prev.sh;
        let tw = if prof { Some(Instant::now()) } else { None };
        if let Err(e) = device.poll(wgpu::PollType::Wait {
            submission_index: prev.sub_idx,
            timeout: None,
        }) {
            sdr_rbs[prev_slot].mark_poisoned();
            if let Some(os) = other_slot {
                sdr_rbs[os].mark_poisoned();
            }
            if let Some(Some(rb)) = gm_pending.as_deref_mut() {
                rb.mark_poisoned();
            }
            if let Some(ts) = ts_slots.as_deref_mut() {
                ts[prev_slot].rb.mark_poisoned();
                if let Some(os) = other_slot {
                    ts[os].rb.mark_poisoned();
                }
            }
            return Err(CamError::Gpu(format!("{label} poll failed: {e}")));
        }
        if let Some(t) = tw {
            stats.gpu_submit_wait_us += t.elapsed().as_micros() as u64;
        }
        if use_ts && prev.ts_pairs > 0 {
            if let Some(ts) = ts_slots.as_deref_mut() {
                let st = ts[prev_slot].read_stages_us_after_poll(prev.ts_pairs, &prev.ts_stages);
                stats.pass_hw_us.accumulate(&st);
                stats.gpu_hw_pass_us += st.total_us();
            }
        }
        let tr = if prof { Some(Instant::now()) } else { None };
        let mut cb_us = 0u64;
        let prev_bytes = (width as usize * prev_h as usize * 4) as u64;
        let dst_off = (prev_y as usize * width as usize) * 3;
        let dst_end = dst_off + (width as usize * prev_h as usize * 3);
        let map_res: CamResult<CamResult<()>> = sdr_rbs[prev_slot].map_and_read(prev_bytes, label, |view| {
            match sink {
                StripeOut::Rgb8(rgb8) => {
                    unpack_rgba_to_rgb8(view, &mut rgb8[dst_off..dst_end]);
                    Ok(())
                }
                StripeOut::Rgba8Callback(cb) => {
                    let tcb = if prof { Some(Instant::now()) } else { None };
                    let res = cb(view, prev_y, prev_h);
                    if let Some(t) = tcb {
                        cb_us = t.elapsed().as_micros() as u64;
                    }
                    res
                }
                StripeOut::Rgb10(rgb10) => {
                    unpack_rgb10a2_to_rgb10(view, &mut rgb10[dst_off..dst_end]);
                    Ok(())
                }
                StripeOut::Rgb10Callback(cb) => {
                    let tcb = if prof { Some(Instant::now()) } else { None };
                    cb(view, prev_y, prev_h);
                    if let Some(t) = tcb {
                        cb_us = t.elapsed().as_micros() as u64;
                    }
                    Ok(())
                }
            }
        });
        let flat_res = match map_res {
            Ok(inner) => inner,
            Err(e) => Err(e),
        };
        if let Err(e) = flat_res {
            if let Some(os) = other_slot {
                sdr_rbs[os].mark_poisoned();
            }
            if let Some(Some(rb)) = gm_pending.as_deref_mut() {
                rb.mark_poisoned();
            }
            if let Some(ts) = ts_slots.as_deref_mut() {
                ts[prev_slot].rb.mark_poisoned();
                if let Some(os) = other_slot {
                    ts[os].rb.mark_poisoned();
                }
            }
            return Err(e);
        }
        if let Some(t) = tr {
            stats.gpu_readback_copy_us += (t.elapsed().as_micros() as u64).saturating_sub(cb_us);
        }
        Ok(())
    };

    while stripe_y < y_end {
        let sh = (y_end - stripe_y).min(stripe_core_max_h);
        let (ext_y0, ext_y1) = if let Some(f) = y_bounds_fn {
            f(stripe_y, sh)
        } else {
            // Align ext_y0 to 16-row workgroup boundary so WG-local LSC/shift caches are 0-LSB seam-free!
            (stripe_y.saturating_sub(halo) & !15, (stripe_y + sh + halo).min(height))
        };
        let span = StripeSpan {
            stripe_y,
            sh,
            ext_y0,
            ext_h: ext_y1 - ext_y0,
            top_halo: stripe_y - ext_y0,
            is_first: stripe_y == y_start,
            is_last: stripe_y + sh >= y_end,
        };

        let prep_state = prepare_stripe(&span, slot);
        if prof {
            stats.stripe_count += 1;
        }
        let stripe_bytes = (width as usize * sh as usize * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(label),
        });
        if clear_gm_buf && span.is_first {
            enc.clear_buffer(gm_buf, 0, Some(gm_bytes));
        }
        let (ts_pairs, ts_stages, ts_overflow) = {
            let qs_ref = if use_ts { ts_slots.as_deref().map(|ts| &ts[slot].qs) } else { None };
            let mut pe = StripePassEncoder {
                enc: &mut enc,
                qs: qs_ref,
                label,
                next_pair: 0,
                overflow_count: 0,
                pair_stages: [0u8; MAX_TS_PAIRS],
            };
            encode_stripe(&mut pe, &span, slot, &prep_state);
            (pe.next_pair, pe.pair_stages, pe.overflow_count)
        };
        stats.pass_hw_us.ts_overflow_count = stats.pass_hw_us.ts_overflow_count.saturating_add(ts_overflow);
        if use_ts && ts_pairs > 0 {
            if let Some(ts) = ts_slots.as_deref() {
                let n_q = (ts_pairs * 2) as u32;
                let n_b = (ts_pairs * 16) as u64;
                enc.resolve_query_set(&ts[slot].qs, 0..n_q, &ts[slot].resolve, 0);
                enc.copy_buffer_to_buffer(&ts[slot].resolve, 0, ts[slot].rb.buffer(), 0, n_b);
            }
        }
        enc.copy_buffer_to_buffer(&sdr_bufs[slot], 0, sdr_rbs[slot].buffer(), 0, stripe_bytes);
        if let (true, true, Some(rb)) = (ultrahdr_active, span.is_last, gm_rb.as_deref()) {
            enc.copy_buffer_to_buffer(gm_buf, 0, rb.buffer(), 0, gm_bytes);
        }
        let sub_idx = queue.submit(Some(enc.finish()));
        sdr_rbs[slot].begin_map(stripe_bytes);
        if use_ts && ts_pairs > 0 {
            if let Some(ts) = ts_slots.as_deref_mut() {
                ts[slot].rb.begin_map((ts_pairs * 16) as u64);
            }
        }
        if let (true, true, Some(rb)) = (ultrahdr_active, span.is_last, gm_rb.as_deref_mut()) {
            rb.begin_map(gm_bytes);
        }

        if let Some(prev) = inflight.take() {
            let mut gm_opt = if ultrahdr_active && span.is_last {
                gm_rb.as_deref_mut()
            } else {
                None
            };
            drain_one(
                prev,
                sdr_rbs,
                &mut ts_slots,
                &mut stats,
                &mut out_sink,
                Some(slot),
                if ultrahdr_active && span.is_last { Some(&mut gm_opt) } else { None },
            )?;
        }
        inflight = Some(InflightStripe { slot, stripe_y, sh, sub_idx, ts_pairs, ts_stages });
        stripe_y += sh;
        slot ^= 1;
    }

    if let Some(prev) = inflight.take() {
        let mut gm_opt = if ultrahdr_active { gm_rb.as_deref_mut() } else { None };
        drain_one(
            prev,
            sdr_rbs,
            &mut ts_slots,
            &mut stats,
            &mut out_sink,
            None,
            if ultrahdr_active { Some(&mut gm_opt) } else { None },
        )?;
    }

    stats.gpu_wall_us = t_gpu.elapsed().as_micros() as u64;
    Ok(stats)
}

#[inline]
fn unpack_rgba_to_rgb8_serial(mapped_rgba: &[u8], dst_rgb: &mut [u8]) {
    let n_px = (mapped_rgba.len() / 4).min(dst_rgb.len() / 3);
    #[cfg(target_arch = "aarch64")]
    let start = {
        use std::arch::aarch64::{uint8x16x3_t, vld4q_u8, vst3q_u8};
        let chunks = n_px / 16;
        for c in 0..chunks {
            let s_off = c * 64;
            let d_off = c * 48;
            unsafe {
                let rgba = vld4q_u8(mapped_rgba.as_ptr().add(s_off));
                let rgb = uint8x16x3_t(rgba.0, rgba.1, rgba.2);
                vst3q_u8(dst_rgb.as_mut_ptr().add(d_off), rgb);
            }
        }
        chunks * 16
    };
    #[cfg(not(target_arch = "aarch64"))]
    let start = 0usize;

    let words: &[u32] = bytemuck::cast_slice(&mapped_rgba[start * 4..n_px * 4]);
    for (i, &px) in words.iter().enumerate() {
        let o = (start + i) * 3;
        dst_rgb[o] = (px & 0xFF) as u8;
        dst_rgb[o + 1] = ((px >> 8) & 0xFF) as u8;
        dst_rgb[o + 2] = ((px >> 16) & 0xFF) as u8;
    }
}

#[inline]
pub fn unpack_rgba_to_rgb8(mapped_rgba: &[u8], dst_rgb: &mut [u8]) {
    let n_px = (mapped_rgba.len() / 4).min(dst_rgb.len() / 3);
    if n_px < 262_144 {
        unpack_rgba_to_rgb8_serial(&mapped_rgba[..n_px * 4], &mut dst_rgb[..n_px * 3]);
        return;
    }
    use rayon::prelude::*;
    const CHUNK_PX: usize = 32_768; // multiple of 16 for NEON vld4q/vst3q
    dst_rgb[..n_px * 3]
        .par_chunks_mut(CHUNK_PX * 3)
        .enumerate()
        .for_each(|(ci, dst_chunk)| {
            let px0 = ci * CHUNK_PX;
            let px_len = dst_chunk.len() / 3;
            let src_chunk = &mapped_rgba[px0 * 4..(px0 + px_len) * 4];
            unpack_rgba_to_rgb8_serial(src_chunk, dst_chunk);
        });
}

/// Unpacks GPU `RGB10A2` (`r10 | (g10 << 10) | (b10 << 20)`) words into contiguous `0..=1023` `u16` RGB (Rayon parallel).
#[inline]
pub fn unpack_rgb10a2_to_rgb10(mapped: &[u8], dst_rgb10: &mut [u16]) {
    let n_px = (mapped.len() / 4).min(dst_rgb10.len() / 3);
    let words: &[u32] = bytemuck::cast_slice(&mapped[..n_px * 4]);
    const CHUNK: usize = 32_768;
    if n_px < CHUNK {
        for (i, &px) in words.iter().enumerate() {
            let o = i * 3;
            dst_rgb10[o] = (px & 0x3FF) as u16;
            dst_rgb10[o + 1] = ((px >> 10) & 0x3FF) as u16;
            dst_rgb10[o + 2] = ((px >> 20) & 0x3FF) as u16;
        }
        return;
    }
    dst_rgb10[..n_px * 3]
        .par_chunks_mut(CHUNK * 3)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * CHUNK;
            let len = dst.len() / 3;
            for (i, &px) in words[base..base + len].iter().enumerate() {
                let o = i * 3;
                dst[o] = (px & 0x3FF) as u16;
                dst[o + 1] = ((px >> 10) & 0x3FF) as u16;
                dst[o + 2] = ((px >> 20) & 0x3FF) as u16;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_slot_handles_poison_and_invalid_state_without_panic() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rb-test"),
            ..Default::default()
        }))
        .expect("device");

        let mut slot: Option<ReadbackSlot> = None;
        let s = ensure_readback_slot(&mut slot, &device, "test-rb", 64);
        assert!(s.is_usable(64));
        // Calling map_and_read without begin_map must fail cleanly & poison the slot instead of panicking.
        assert!(s.map_and_read(64, "test-rb", |_| ()).is_err());
        assert!(s.is_poisoned());
        assert!(!s.is_usable(64));
        // ensure_readback_slot must automatically replace the poisoned buffer.
        let s2 = ensure_readback_slot(&mut slot, &device, "test-rb", 64);
        assert!(!s2.is_poisoned());
        assert!(s2.is_usable(64));
    }
}
