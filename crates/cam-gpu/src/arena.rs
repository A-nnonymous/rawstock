//! GPU buffer arena, reusable scratch storage, and Bayer/FP16 packing utilities.

use crate::optics_plan::{ChromaPyrUniform, MonoPass1Uniform, OpticsUniform};
use crate::sr2x_gpu::Sr2xUniform;
use crate::stripe::{ReadbackSlot, TimestampSlot};
use rayon::prelude::*;

pub(crate) type BufSlot = Option<(wgpu::Buffer, u64, wgpu::BufferUsages)>;

pub(crate) struct PyrBindGroups {
    pub(crate) down: wgpu::BindGroup,
    pub(crate) atrous_1: wgpu::BindGroup,
    pub(crate) atrous_2: wgpu::BindGroup,
    pub(crate) atrous_4: wgpu::BindGroup,
    pub(crate) jbu: wgpu::BindGroup,
}

pub(crate) struct StripeIoHandles {
    pub(crate) inter_a: wgpu::Buffer,
    pub(crate) inter_b: wgpu::Buffer,
    pub(crate) pyr_orig: wgpu::Buffer,
    pub(crate) pyr_a: wgpu::Buffer,
    pub(crate) pyr_b: wgpu::Buffer,
    pub(crate) lut_view: wgpu::TextureView,
    pub(crate) shaper_buf: wgpu::Buffer,
    pub(crate) ltm_buf: wgpu::Buffer,
    pub(crate) gm_buf: wgpu::Buffer,
    pub(crate) gm_rb: Option<ReadbackSlot>,
    pub(crate) sdr_bufs: [wgpu::Buffer; 2],
    pub(crate) sdr_rbs: [ReadbackSlot; 2],
    pub(crate) ts_slots: Option<[TimestampSlot; 2]>,
    pub(crate) p1_uni: [wgpu::Buffer; 2],
    pub(crate) opt_unis: [[wgpu::Buffer; 7]; 2],
    pub(crate) pyr_unis: [[wgpu::Buffer; 5]; 2],
    pub(crate) p2_uni: [wgpu::Buffer; 2],
}

pub(crate) struct GpuBufferArena {
    pub(crate) raw_buf: BufSlot,
    pub(crate) lsc_buf: BufSlot,
    pub(crate) sat_buf: BufSlot,
    pub(crate) row_bias_buf: BufSlot,
    pub(crate) row_bias_dummy: wgpu::Buffer,
    pub(crate) inter_a: BufSlot,
    pub(crate) inter_b: BufSlot,
    pub(crate) pyr_orig: BufSlot,
    pub(crate) pyr_a: BufSlot,
    pub(crate) pyr_b: BufSlot,
    pub(crate) lut_tex: Option<(wgpu::Texture, wgpu::TextureView, u64, String)>,
    pub(crate) shaper_buf: Option<(wgpu::Buffer, u64, String)>,
    pub(crate) shaper_dummy: wgpu::Buffer,
    pub(crate) ltm_grid_buf: BufSlot,
    pub(crate) ltm_dummy: wgpu::Buffer,
    pub(crate) gm_dummy: wgpu::Buffer,
    pub(crate) gm_buf: BufSlot,
    pub(crate) gm_readback: Option<ReadbackSlot>,
    pub(crate) sdr_buf: [BufSlot; 2],
    pub(crate) sdr_readback: [Option<ReadbackSlot>; 2],
    pub(crate) merge_a: BufSlot,
    pub(crate) merge_b: BufSlot,
    pub(crate) merge_src: [BufSlot; 2],
    pub(crate) merge_shifts: [BufSlot; 2],
    pub(crate) merge_uni: [BufSlot; 8],
    pub(crate) merge_warp_uni: [BufSlot; 2],
    pub(crate) merge_warped: BufSlot,
    pub(crate) merge_ts: Option<TimestampSlot>,
    pub(crate) merge_rb: Option<ReadbackSlot>,
    pub(crate) sr2x_ref_f16: BufSlot,
    pub(crate) sr2x_src_band: [BufSlot; 2],
    pub(crate) sr2x_shifts_all: BufSlot,
    pub(crate) sr2x_ref_sat_u8: BufSlot,
    pub(crate) sr2x_dummy_src: wgpu::Buffer,
    pub(crate) sr2x_dummy_shifts: wgpu::Buffer,
    pub(crate) sr2x_dummy_sat: wgpu::Buffer,
    pub(crate) sr2x_tile_unis: [Vec<wgpu::Buffer>; 2],
    pub(crate) opt_tile_unis: [Vec<[wgpu::Buffer; 7]>; 2],
    pub(crate) pyr_tile_unis: [Vec<[wgpu::Buffer; 5]>; 2],
    pub(crate) p2_tile_unis: [Vec<wgpu::Buffer>; 2],
    pub(crate) ts_slots: Option<[TimestampSlot; 2]>,
    pub(crate) p1_uni: [wgpu::Buffer; 2],
    pub(crate) opt_unis: [[wgpu::Buffer; 7]; 2],
    pub(crate) pyr_unis: [[wgpu::Buffer; 5]; 2],
    pub(crate) p2_uni: [wgpu::Buffer; 2],
    pub(crate) padded_cpu_scratch: Vec<u8>,
    pub(crate) sat_u8_scratch: Vec<u8>,
    pub(crate) f16_pack_scratch: Vec<u32>,
    pub(crate) stripe_f16_scratch: Vec<[u32; 2]>,
    pub(crate) sr2x_sh_scratch: Vec<[f32; 2]>,
    pub(crate) sr2x_band_pack_scratch: Vec<u32>,
}

impl GpuBufferArena {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let mk_uni = |lbl: &str, sz: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: sz,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mk_dummy = |lbl: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let p1_sz = std::mem::size_of::<MonoPass1Uniform>() as u64;
        let opt_sz = std::mem::size_of::<OpticsUniform>() as u64;
        let pyr_sz = std::mem::size_of::<ChromaPyrUniform>() as u64;
        let p2_sz = std::mem::size_of::<crate::pass2::Pass2Uniform>() as u64;
        Self {
            raw_buf: None, lsc_buf: None, sat_buf: None,
            row_bias_buf: None, row_bias_dummy: mk_dummy("row-bias-dummy"),
            inter_a: None, inter_b: None,
            pyr_orig: None, pyr_a: None, pyr_b: None,
            lut_tex: None, shaper_buf: None,
            shaper_dummy: mk_dummy("shaper-dummy"),
            ltm_grid_buf: None,
            ltm_dummy: mk_dummy("ltm-dummy"),
            gm_dummy: mk_dummy("gm-dummy"),
            gm_buf: None, gm_readback: None,
            sdr_buf: [None, None], sdr_readback: [None, None],
            merge_a: None, merge_b: None, merge_src: [None, None],
            merge_shifts: [None, None], merge_uni: [None, None, None, None, None, None, None, None],
            merge_warp_uni: [None, None], merge_warped: None, merge_ts: None, merge_rb: None,
            sr2x_ref_f16: None,
            sr2x_src_band: [None, None],
            sr2x_shifts_all: None, sr2x_ref_sat_u8: None,
            sr2x_dummy_src: mk_dummy("sr2x-src-dummy"),
            sr2x_dummy_shifts: mk_dummy("sr2x-shifts-dummy"),
            sr2x_dummy_sat: mk_dummy("sr2x-sat-dummy"),
            sr2x_tile_unis: [Vec::new(), Vec::new()],
            opt_tile_unis: [Vec::new(), Vec::new()],
            pyr_tile_unis: [Vec::new(), Vec::new()],
            p2_tile_unis: [Vec::new(), Vec::new()],
            ts_slots: None,
            p1_uni: [mk_uni("p1-uni-0", p1_sz), mk_uni("p1-uni-1", p1_sz)],
            opt_unis: [
                [
                    mk_uni("opt-0-0", opt_sz), mk_uni("opt-0-1", opt_sz), mk_uni("opt-0-2", opt_sz),
                    mk_uni("opt-0-3", opt_sz), mk_uni("opt-0-4", opt_sz), mk_uni("opt-0-5", opt_sz),
                    mk_uni("opt-0-6", opt_sz),
                ],
                [
                    mk_uni("opt-1-0", opt_sz), mk_uni("opt-1-1", opt_sz), mk_uni("opt-1-2", opt_sz),
                    mk_uni("opt-1-3", opt_sz), mk_uni("opt-1-4", opt_sz), mk_uni("opt-1-5", opt_sz),
                    mk_uni("opt-1-6", opt_sz),
                ],
            ],
            pyr_unis: [
                [
                    mk_uni("pyr-0-0", pyr_sz), mk_uni("pyr-0-1", pyr_sz), mk_uni("pyr-0-2", pyr_sz),
                    mk_uni("pyr-0-3", pyr_sz), mk_uni("pyr-0-4", pyr_sz),
                ],
                [
                    mk_uni("pyr-1-0", pyr_sz), mk_uni("pyr-1-1", pyr_sz), mk_uni("pyr-1-2", pyr_sz),
                    mk_uni("pyr-1-3", pyr_sz), mk_uni("pyr-1-4", pyr_sz),
                ],
            ],
            p2_uni: [mk_uni("p2-uni-0", p2_sz), mk_uni("p2-uni-1", p2_sz)],
            padded_cpu_scratch: Vec::new(),
            sat_u8_scratch: Vec::new(),
            f16_pack_scratch: Vec::new(),
            stripe_f16_scratch: Vec::new(),
            sr2x_sh_scratch: Vec::new(),
            sr2x_band_pack_scratch: Vec::new(),
        }
    }

    /// Exact buffer capacity chosen by `ensure_buf` (1 MiB granularity for >= 1 MiB, next pow2 below).
    #[inline]
    pub(crate) fn rounded_buf_cap(min_bytes: u64) -> u64 {
        let need = min_bytes.max(16);
        if need >= 1024 * 1024 {
            need.div_ceil(1024 * 1024) * (1024 * 1024)
        } else {
            need.next_power_of_two().max(need)
        }
    }

    pub(crate) fn ensure_buf<'a>(
        slot: &'a mut BufSlot,
        device: &wgpu::Device,
        label: &str,
        min_bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> &'a wgpu::Buffer {
        let need = min_bytes.max(16);
        let realloc = match slot {
            Some((_, cap, cur_usage)) => *cap < need || !cur_usage.contains(usage),
            None => true,
        };
        if realloc {
            let cap = Self::rounded_buf_cap(need);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label), size: cap, usage, mapped_at_creation: false,
            });
            *slot = Some((buf, cap, usage));
        }
        &slot.as_ref().unwrap().0
    }

    pub(crate) fn total_bytes(&self) -> (u64, Vec<(&'static str, u64)>) {
        let sz = |s: &BufSlot| s.as_ref().map_or(0, |x| x.1);
        let rbsz = |s: &Option<ReadbackSlot>| s.as_ref().map_or(0, |x| x.cap());
        let sr_src_total: u64 = sz(&self.sr2x_ref_f16)
            + sz(&self.sr2x_src_band[0])
            + sz(&self.sr2x_src_band[1])
            + sz(&self.sr2x_shifts_all)
            + sz(&self.sr2x_ref_sat_u8);
        let items = vec![
            ("raw_buf", sz(&self.raw_buf)),
            ("lsc_buf", sz(&self.lsc_buf)),
            ("sat_buf", sz(&self.sat_buf)),
            ("row_bias_buf", sz(&self.row_bias_buf)),
            ("inter_a", sz(&self.inter_a)),
            ("inter_b", sz(&self.inter_b)),
            ("chroma_pyr", sz(&self.pyr_orig) + sz(&self.pyr_a) + sz(&self.pyr_b)),
            ("lut_tex", self.lut_tex.as_ref().map_or(0, |x| x.2)),
            ("shaper_buf", self.shaper_buf.as_ref().map_or(0, |x| x.1)),
            ("ltm_grid_buf", sz(&self.ltm_grid_buf)),
            ("gm_buf", sz(&self.gm_buf)),
            ("gm_readback", rbsz(&self.gm_readback)),
            ("sdr_buf", sz(&self.sdr_buf[0]) + sz(&self.sdr_buf[1])),
            ("sdr_readback", rbsz(&self.sdr_readback[0]) + rbsz(&self.sdr_readback[1])),
            ("merge_ab", sz(&self.merge_a) + sz(&self.merge_b)),
            ("merge_src", sz(&self.merge_src[0]) + sz(&self.merge_src[1])),
            ("merge_shifts", sz(&self.merge_shifts[0]) + sz(&self.merge_shifts[1])),
            ("merge_warped", sz(&self.merge_warped)),
            ("merge_uni", self.merge_uni.iter().map(sz).sum::<u64>() + self.merge_warp_uni.iter().map(sz).sum::<u64>()),
            ("merge_rb", rbsz(&self.merge_rb)),
            ("sr2x_stage", sr_src_total),
            ("sr2x_dummy", self.sr2x_dummy_src.size() + self.sr2x_dummy_shifts.size() + self.sr2x_dummy_sat.size()),
            ("gm_dummy", self.gm_dummy.size()),
            (
                "uniforms",
                self.p1_uni[0].size() + self.p1_uni[1].size()
                    + self.p2_uni[0].size() + self.p2_uni[1].size()
                    + self.opt_unis.iter().flatten().map(|b| b.size()).sum::<u64>()
                    + self.pyr_unis.iter().flatten().map(|b| b.size()).sum::<u64>()
                    + self.sr2x_tile_unis.iter().flatten().map(|b| b.size()).sum::<u64>()
                    + self.p2_tile_unis.iter().flatten().map(|b| b.size()).sum::<u64>()
                    + self.opt_tile_unis.iter().flatten().flatten().map(|b| b.size()).sum::<u64>()
                    + self.pyr_tile_unis.iter().flatten().flatten().map(|b| b.size()).sum::<u64>(),
            ),
            (
                "cpu_scratch",
                self.padded_cpu_scratch.capacity() as u64
                    + self.sat_u8_scratch.capacity() as u64
                    + self.f16_pack_scratch.capacity() as u64 * 4
                    + self.stripe_f16_scratch.capacity() as u64 * 8
                    + self.sr2x_band_pack_scratch.capacity() as u64 * 4,
            ),
        ];
        (items.iter().map(|(_, v)| *v).sum(), items)
    }

    pub(crate) fn ensure_tile_unis(
        &mut self,
        device: &wgpu::Device,
        n_tx: usize,
    ) -> (
        [Vec<wgpu::Buffer>; 2],
        [Vec<[wgpu::Buffer; 7]>; 2],
        [Vec<[wgpu::Buffer; 5]>; 2],
        [Vec<wgpu::Buffer>; 2],
    ) {
        let sr_sz = std::mem::size_of::<Sr2xUniform>() as u64;
        let opt_sz = std::mem::size_of::<OpticsUniform>() as u64;
        let pyr_sz = std::mem::size_of::<ChromaPyrUniform>() as u64;
        let p2_sz = std::mem::size_of::<crate::pass2::Pass2Uniform>() as u64;
        let mk_uni = |lbl: &str, sz: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: sz,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        for s in 0..2 {
            while self.sr2x_tile_unis[s].len() < n_tx {
                self.sr2x_tile_unis[s].push(mk_uni("sr2x-t-uni", sr_sz));
            }
            while self.opt_tile_unis[s].len() < n_tx {
                self.opt_tile_unis[s].push([
                    mk_uni("opt-t-0", opt_sz), mk_uni("opt-t-1", opt_sz), mk_uni("opt-t-2", opt_sz),
                    mk_uni("opt-t-3", opt_sz), mk_uni("opt-t-4", opt_sz), mk_uni("opt-t-5", opt_sz),
                    mk_uni("opt-t-6", opt_sz),
                ]);
            }
            while self.pyr_tile_unis[s].len() < n_tx {
                self.pyr_tile_unis[s].push([
                    mk_uni("pyr-t-0", pyr_sz), mk_uni("pyr-t-1", pyr_sz), mk_uni("pyr-t-2", pyr_sz),
                    mk_uni("pyr-t-3", pyr_sz), mk_uni("pyr-t-4", pyr_sz),
                ]);
            }
            while self.p2_tile_unis[s].len() < n_tx {
                self.p2_tile_unis[s].push(mk_uni("p2-t-uni", p2_sz));
            }
        }
        (
            [self.sr2x_tile_unis[0][..n_tx].to_vec(), self.sr2x_tile_unis[1][..n_tx].to_vec()],
            [self.opt_tile_unis[0][..n_tx].to_vec(), self.opt_tile_unis[1][..n_tx].to_vec()],
            [self.pyr_tile_unis[0][..n_tx].to_vec(), self.pyr_tile_unis[1][..n_tx].to_vec()],
            [self.p2_tile_unis[0][..n_tx].to_vec(), self.p2_tile_unis[1][..n_tx].to_vec()],
        )
    }

    pub(crate) fn release_merge_buffers(&mut self) {
        self.merge_a = None;
        self.merge_b = None;
        self.merge_src = [None, None];
        self.merge_shifts = [None, None];
        self.merge_warped = None;
        self.merge_ts = None;
        self.merge_rb = None;
    }

    /// Ownership-safe post-shot SR2x transient cleanup:
    /// Called strictly AFTER all GPU submits, maps, and GainMap readbacks have completed.
    /// Reclaims provably dead per-shot SR2x staging buffers (~84 MiB on 50MP) while keeping
    /// hot stripe/readback/LUT/uniform buffers warm for fast consecutive ULTRA shots.
    pub(crate) fn release_sr2x_transient(&mut self) {
        self.sr2x_ref_f16 = None;
        self.sr2x_src_band = [None, None];
        self.sr2x_shifts_all = None;
        self.sr2x_ref_sat_u8 = None;
        self.sr2x_band_pack_scratch.clear();
        self.sr2x_band_pack_scratch.shrink_to_fit();
        self.f16_pack_scratch.clear();
        self.f16_pack_scratch.shrink_to_fit();
    }

    pub(crate) fn release_sr2x_buffers(&mut self) {
        self.release_sr2x_transient();
        if self.inter_a.as_ref().is_some_and(|(_, cap, _)| *cap > 4 * 1024 * 1024) {
            self.inter_a = None;
        }
        if self.inter_b.as_ref().is_some_and(|(_, cap, _)| *cap > 4 * 1024 * 1024) {
            self.inter_b = None;
        }
        if self.pyr_orig.as_ref().is_some_and(|(_, cap, _)| *cap > 512 * 1024) {
            self.pyr_orig = None;
        }
        if self.pyr_a.as_ref().is_some_and(|(_, cap, _)| *cap > 512 * 1024) {
            self.pyr_a = None;
        }
        if self.pyr_b.as_ref().is_some_and(|(_, cap, _)| *cap > 512 * 1024) {
            self.pyr_b = None;
        }
        for s in 0..2 {
            if self.sdr_buf[s].as_ref().is_some_and(|(_, cap, _)| *cap > 4 * 1024 * 1024) {
                self.sdr_buf[s] = None;
            }
            if self.sdr_readback[s].as_ref().is_some_and(|rb| rb.cap() > 4 * 1024 * 1024) {
                self.sdr_readback[s] = None;
            }
        }
        if self.gm_buf.as_ref().is_some_and(|(_, cap, _)| *cap > 4 * 1024 * 1024) {
            self.gm_buf = None;
        }
        if self.gm_readback.as_ref().is_some_and(|rb| rb.cap() > 4 * 1024 * 1024) {
            self.gm_readback = None;
        }
    }

    /// Foreground idle memory trim (PT-3): releases all large transient capture/stripe/readback
    /// Vulkan buffers (`raw_buf`, `sat_buf`, `inter_a/b`, `pyr_*`, `sdr_*`, `gm_*`, merge & SR2x)
    /// and shrinks CPU scratch vecs while keeping tiny persistent `lut_tex`, `lsc_buf`, and static
    /// uniform/dummy buffers (~350 KiB) so idle RSS drops 60-120 MiB with ~1 ms re-alloc on next shot.
    pub(crate) fn trim_idle(&mut self) {
        self.raw_buf = None;
        self.sat_buf = None;
        self.row_bias_buf = None;
        self.inter_a = None;
        self.inter_b = None;
        self.pyr_orig = None;
        self.pyr_a = None;
        self.pyr_b = None;
        self.gm_buf = None;
        self.gm_readback = None;
        self.sdr_buf = [None, None];
        self.sdr_readback = [None, None];
        self.release_merge_buffers();
        self.release_sr2x_buffers();
        self.sr2x_sh_scratch.clear();
        self.sr2x_sh_scratch.shrink_to_fit();
    }

    pub(crate) fn trim(&mut self) {
        self.raw_buf = None;
        self.lsc_buf = None;
        self.sat_buf = None;
        self.inter_a = None;
        self.inter_b = None;
        self.pyr_orig = None;
        self.pyr_a = None;
        self.pyr_b = None;
        self.lut_tex = None;
        self.shaper_buf = None;
        self.ltm_grid_buf = None;
        self.gm_buf = None;
        self.gm_readback = None;
        self.sdr_buf = [None, None];
        self.sdr_readback = [None, None];
        self.release_merge_buffers();
        self.merge_uni = [None, None, None, None, None, None, None, None];
        self.merge_warp_uni = [None, None];
        self.release_sr2x_buffers();
        self.sr2x_tile_unis = [Vec::new(), Vec::new()];
        self.opt_tile_unis = [Vec::new(), Vec::new()];
        self.pyr_tile_unis = [Vec::new(), Vec::new()];
        self.p2_tile_unis = [Vec::new(), Vec::new()];
        self.padded_cpu_scratch.clear();
        self.padded_cpu_scratch.shrink_to_fit();
        self.sat_u8_scratch.clear();
        self.sat_u8_scratch.shrink_to_fit();
        self.f16_pack_scratch.clear();
        self.f16_pack_scratch.shrink_to_fit();
        self.stripe_f16_scratch.clear();
        self.stripe_f16_scratch.shrink_to_fit();
        self.sr2x_sh_scratch.clear();
        self.sr2x_sh_scratch.shrink_to_fit();
        self.sr2x_band_pack_scratch.clear();
        self.sr2x_band_pack_scratch.shrink_to_fit();
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let v = if val.is_nan() || val <= 0.0 { 0.0 } else { val.min(65000.0) };
    half::f16::from_f32(v).to_bits()
}

#[inline]
pub(crate) fn f32_to_f16_signed_bits(val: f32) -> u16 {
    let v = if val.is_nan() { 0.0 } else { val.clamp(-65000.0, 65000.0) };
    half::f16::from_f32(v).to_bits()
}

#[inline]
pub(crate) fn pack_rgb_f16_vec2(rgb: [f32; 3]) -> [u32; 2] {
    let r = f32_to_f16_signed_bits(rgb[0]) as u32;
    let g = f32_to_f16_signed_bits(rgb[1]) as u32;
    let b = f32_to_f16_signed_bits(rgb[2]) as u32;
    [r | (g << 16), b]
}

fn mirror_u32(i: i32, limit: i32) -> usize {
    if limit <= 1 {
        return 0;
    }
    let mut v = i;
    if v < 0 {
        v = -v;
    }
    if v >= limit {
        v = 2 * (limit - 1) - v;
    }
    v.clamp(0, limit - 1) as usize
}

/// Copies `data` into `dst_buf` at `dst_byte_off` using Rayon parallel `512 KiB` chunks inside
/// `queue.write_buffer_with` for payloads >= `2 MiB` (falls back to `queue.write_buffer`).
pub(crate) fn write_bytes_parallel(
    queue: &wgpu::Queue,
    dst_buf: &wgpu::Buffer,
    dst_byte_off: u64,
    data: &[u8],
) {
    if data.is_empty() {
        return;
    }
    if data.len() >= 2 * 1024 * 1024 && data.len() % 4 == 0 && dst_byte_off % 4 == 0 {
        if let Some(nz) = std::num::NonZeroU64::new(data.len() as u64) {
            if let Some(mut view) = queue.write_buffer_with(dst_buf, dst_byte_off, nz) {
                const CHUNK: usize = 512 * 1024;
                let mut chunks: Vec<(usize, wgpu::WriteOnly<'_, [u8]>)> =
                    Vec::with_capacity(data.len().div_ceil(CHUNK));
                let mut rest = view.slice(..);
                let mut off = 0usize;
                while off < data.len() {
                    let len = (data.len() - off).min(CHUNK);
                    let (head, tail) = rest.split_at(len);
                    chunks.push((off, head));
                    rest = tail;
                    off += len;
                }
                chunks.into_par_iter().for_each(|(off, mut dst)| {
                    let len = dst.len();
                    dst.copy_from_slice(&data[off..off + len]);
                });
                return;
            }
        }
    }
    queue.write_buffer(dst_buf, dst_byte_off, data);
}

/// Uploads a `u16` Bayer frame to `dst_buf` at 4-byte-aligned `dst_byte_off`, patching every
/// stationary sensor defect in `hot_pixels` with the 4-neighbor same-CFA median `u16` computed from
/// unmodified `raw_src`. Uses Rayon parallel `write_buffer_with` for large payloads (>= 2 MiB).
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_u16_bayer_with_hot_pixel_patch(
    queue: &wgpu::Queue,
    dst_buf: &wgpu::Buffer,
    dst_byte_off: u64,
    raw_src: &[u16],
    width: u32,
    height: u32,
    hot_pixels: &[[u32; 2]],
    scratch: &mut Vec<u32>,
) {
    let w = width as usize;
    let wi = width as i32;
    let hi = height as i32;
    let mut updates: Vec<(usize, u16)> = Vec::with_capacity(hot_pixels.len());
    if !hot_pixels.is_empty() && raw_src.len() >= w * (height as usize) {
        for &[px, py] in hot_pixels {
            if px >= width || py >= height {
                continue;
            }
            let x = px as i32;
            let y = py as i32;
            let mut s = [
                raw_src[mirror_u32(y, hi) * w + mirror_u32(x - 2, wi)],
                raw_src[mirror_u32(y, hi) * w + mirror_u32(x + 2, wi)],
                raw_src[mirror_u32(y - 2, hi) * w + mirror_u32(x, wi)],
                raw_src[mirror_u32(y + 2, hi) * w + mirror_u32(x, wi)],
            ];
            s.sort_unstable();
            let med = ((s[1] as u32 + s[2] as u32 + 1) >> 1) as u16;
            updates.push(((py as usize) * w + (px as usize), med));
        }
        updates.sort_unstable_by_key(|&(idx, _)| idx);
        updates.dedup_by_key(|u| u.0);
    }

    if cfg!(target_endian = "little") && raw_src.len() % 2 == 0 && updates.len() <= 2048 {
        write_bytes_parallel(queue, dst_buf, dst_byte_off, bytemuck::cast_slice(raw_src));
        let mut i = 0;
        while i < updates.len() {
            let word_idx = updates[i].0 >> 1;
            let mut lo = raw_src[word_idx * 2];
            let mut hi_v = raw_src[word_idx * 2 + 1];
            while i < updates.len() && (updates[i].0 >> 1) == word_idx {
                if (updates[i].0 & 1) == 0 {
                    lo = updates[i].1;
                } else {
                    hi_v = updates[i].1;
                }
                i += 1;
            }
            let word = (lo as u32) | ((hi_v as u32) << 16);
            queue.write_buffer(
                dst_buf,
                dst_byte_off + (word_idx as u64) * 4,
                &word.to_le_bytes(),
            );
        }
    } else {
        pack_u16_slice_to_u32(raw_src, scratch);
        for &(idx, val) in &updates {
            let word = &mut scratch[idx >> 1];
            if (idx & 1) == 0 {
                *word = (*word & 0xFFFF_0000) | (val as u32);
            } else {
                *word = (*word & 0x0000_FFFF) | ((val as u32) << 16);
            }
        }
        write_bytes_parallel(queue, dst_buf, dst_byte_off, bytemuck::cast_slice(scratch));
    }
}

/// Packs rows `[row_start .. row_start + row_count)` directly into a `wgpu::WriteOnly<[u8]>`
/// staging view (`queue.write_buffer_with`), patching stationary hot pixels using exact ±2 same-CFA
/// median from unmodified full-frame `raw_src`. Safe to run in parallel across frames with zero intermediate copy!
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_u16_band_into_write_only(
    raw_src: &[u16],
    width: u32,
    height: u32,
    row_start: u32,
    row_count: u32,
    hot_pixels: &[[u32; 2]],
    mut dst: wgpu::WriteOnly<'_, [u8]>,
) {
    let w = width as usize;
    let h = height as usize;
    let r0 = (row_start as usize).min(h);
    let r1 = r0.saturating_add(row_count as usize).min(h);
    let n_px = (r1.saturating_sub(r0)).saturating_mul(w);
    if n_px == 0 || raw_src.len() < r1 * w {
        return;
    }
    let n_words = n_px.div_ceil(2);
    let need_bytes = n_words * 4;
    let slice = &raw_src[r0 * w..r1 * w];

    if cfg!(target_endian = "little") && (n_px & 1) == 0 {
        let src_bytes: &[u8] = bytemuck::cast_slice(slice);
        dst.slice(..need_bytes).copy_from_slice(src_bytes);
    } else {
        let pairs = n_px / 2;
        let mut row_tmp = Vec::with_capacity(need_bytes);
        for i in 0..pairs {
            let word = (slice[i * 2] as u32) | ((slice[i * 2 + 1] as u32) << 16);
            row_tmp.extend_from_slice(&word.to_le_bytes());
        }
        if (n_px & 1) != 0 {
            let word = slice[n_px - 1] as u32;
            row_tmp.extend_from_slice(&word.to_le_bytes());
        }
        dst.slice(..need_bytes).copy_from_slice(&row_tmp);
    }

    if !hot_pixels.is_empty() && raw_src.len() >= w * h {
        let wi = width as i32;
        let hi = height as i32;
        let y_lo = r0 as u32;
        let y_hi = r1 as u32;
        for &[px, py] in hot_pixels {
            if px >= width || py < y_lo || py >= y_hi {
                continue;
            }
            let x = px as i32;
            let y = py as i32;
            let mut s = [
                raw_src[mirror_u32(y, hi) * w + mirror_u32(x - 2, wi)],
                raw_src[mirror_u32(y, hi) * w + mirror_u32(x + 2, wi)],
                raw_src[mirror_u32(y - 2, hi) * w + mirror_u32(x, wi)],
                raw_src[mirror_u32(y + 2, hi) * w + mirror_u32(x, wi)],
            ];
            s.sort_unstable();
            let med = ((s[1] as u32 + s[2] as u32 + 1) >> 1) as u16;
            let local_idx = ((py - y_lo) as usize) * w + (px as usize);
            let off = local_idx * 2;
            dst.slice(off..off + 2).copy_from_slice(&med.to_le_bytes());
        }
    }
}

pub(crate) fn pack_u16_slice_to_u32(src: &[u16], dst: &mut Vec<u32>) {
    let pairs = src.len().div_ceil(2);
    dst.resize(pairs, 0);
    let pack = |i: usize| -> u32 {
        let a = src[i * 2] as u32;
        let b = if i * 2 + 1 < src.len() { src[i * 2 + 1] as u32 } else { 0 };
        a | (b << 16)
    };
    if pairs >= 16384 {
        dst.par_iter_mut().enumerate().for_each(|(i, out)| *out = pack(i));
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = pack(i);
        }
    }
}

/// Packs linear Bayer `f32` directly into `queue.write_buffer_with` in Rayon parallel rows
/// (zero intermediate `25.2 MB` CPU scratch copy; falls back to `pack_linear_bayer_to_planar_f16`).
pub(crate) fn pack_linear_bayer_to_planar_f16_into_queue(
    queue: &wgpu::Queue,
    dst_buf: &wgpu::Buffer,
    src: &[f32],
    w: u32,
    h: u32,
    fallback_scratch: &mut Vec<u32>,
) -> u32 {
    let wu = w as usize;
    let hu = h as usize;
    let full_hw = wu.div_ceil(2);
    let full_hh = hu.div_ceil(2);
    let r_w = full_hw.div_ceil(2);
    let total_words = (4 * full_hh * r_w).max(4);
    let total_bytes = (total_words as u64) * 4;
    if r_w > 0 && full_hh > 0 {
        if let Some(nz) = std::num::NonZeroU64::new(total_bytes) {
            if let Some(mut view) = queue.write_buffer_with(dst_buf, 0, nz) {
                let row_bytes = r_w * 4;
                let mut rows: Vec<(usize, wgpu::WriteOnly<'_, [u8]>)> =
                    Vec::with_capacity(4 * full_hh);
                let mut rest = view.slice(..);
                for plane_row in 0..(4 * full_hh) {
                    let (head, tail) = rest.split_at(row_bytes);
                    rows.push((plane_row, head));
                    rest = tail;
                }
                rows.into_par_iter().for_each(|(plane_row, mut dst_row)| {
                    let phase = plane_row / full_hh;
                    let by = plane_row % full_hh;
                    let px = phase & 1;
                    let py = phase >> 1;
                    let hw = (wu + 1 - px) / 2;
                    let hh = (hu + 1 - py) / 2;
                    let mut out_words = vec![0u32; r_w];
                    if by < hh {
                        let sy = by * 2 + py;
                        let row_src = sy * wu;
                        let mut bx = 0usize;
                        while bx < hw {
                            let s0 = src[row_src + bx * 2 + px];
                            let s1 = if bx + 1 < hw { src[row_src + (bx + 1) * 2 + px] } else { 0.0 };
                            let a = f32_to_f16_signed_bits(s0) as u32;
                            let b = f32_to_f16_signed_bits(s1) as u32;
                            out_words[bx >> 1] = a | (b << 16);
                            bx += 2;
                        }
                    }
                    dst_row.copy_from_slice(bytemuck::cast_slice(&out_words));
                });
                return r_w as u32;
            }
        }
    }
    let row_u32_w = pack_linear_bayer_to_planar_f16(src, w, h, fallback_scratch);
    write_bytes_parallel(queue, dst_buf, 0, bytemuck::cast_slice(fallback_scratch));
    row_u32_w
}

/// Packs linear Bayer `f32` into planar phase-deinterleaved signed-`f16` (`array<u32>`, 2 samples/u32).
pub(crate) fn pack_linear_bayer_to_planar_f16(src: &[f32], w: u32, h: u32, dst: &mut Vec<u32>) -> u32 {
    let wu = w as usize;
    let hu = h as usize;
    let full_hw = wu.div_ceil(2);
    let full_hh = hu.div_ceil(2);
    let r_w = full_hw.div_ceil(2);
    let total_words = (4 * full_hh * r_w).max(4);
    dst.clear();
    dst.resize(total_words, 0);
    dst.par_chunks_mut(r_w).enumerate().take(4 * full_hh).for_each(|(plane_row, out_row)| {
        let phase = plane_row / full_hh;
        let by = plane_row % full_hh;
        let px = phase & 1;
        let py = phase >> 1;
        let hw = (wu + 1 - px) / 2;
        let hh = (hu + 1 - py) / 2;
        if by >= hh {
            return;
        }
        let sy = by * 2 + py;
        let row_src = sy * wu;
        let mut bx = 0usize;
        while bx < hw {
            let s0 = src[row_src + bx * 2 + px];
            let s1 = if bx + 1 < hw { src[row_src + (bx + 1) * 2 + px] } else { 0.0 };
            let a = f32_to_f16_signed_bits(s0) as u32;
            let b = f32_to_f16_signed_bits(s1) as u32;
            out_row[bx >> 1] = a | (b << 16);
            bx += 2;
        }
    });
    r_w as u32
}

/// Unpacks planar signed-`f16` (`raw_format == 4u`) back into contiguous linear Bayer `f32` in parallel.
pub(crate) fn unpack_planar_f16_to_linear_bayer(packed: &[u8], w: u32, h: u32) -> Vec<f32> {
    let words: &[u32] = bytemuck::cast_slice(packed);
    let wu = w as usize;
    let hu = h as usize;
    let full_hw = wu.div_ceil(2);
    let full_hh = hu.div_ceil(2);
    let r_w = full_hw.div_ceil(2);
    let mut out = vec![0.0f32; wu * hu];
    out.par_chunks_mut(wu).enumerate().for_each(|(sy, row)| {
        let py = sy & 1;
        let by = sy >> 1;
        let p0 = py << 1;
        let p1 = p0 | 1;
        let hw0 = (wu + 1) / 2;
        let hw1 = wu / 2;
        let in0 = (p0 * full_hh + by) * r_w;
        let in1 = (p1 * full_hh + by) * r_w;
        for bx in 0..hw0 {
            let word = words[in0 + (bx >> 1)];
            let bits = if (bx & 1) == 0 { word & 0xFFFF } else { word >> 16 } as u16;
            row[bx * 2] = half::f16::from_bits(bits).to_f32();
        }
        for bx in 0..hw1 {
            let word = words[in1 + (bx >> 1)];
            let bits = if (bx & 1) == 0 { word & 0xFFFF } else { word >> 16 } as u16;
            row[bx * 2 + 1] = half::f16::from_bits(bits).to_f32();
        }
    });
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn pack_f32_chunk_neon_fcvtn_with_max(src: &[f32], dst: &mut [u32]) -> f32 {
    use std::arch::aarch64::{
        vbslq_f32, vceqq_f32, vdupq_n_f32, vld1q_f32, vmaxnmq_f32, vmaxnmvq_f32, vminnmq_f32,
    };
    let n_pairs = dst.len();
    let n_quads = src.len() / 4;
    let quad_pairs = n_quads.min(n_pairs / 2);
    let lo = vdupq_n_f32(-65000.0);
    let hi = vdupq_n_f32(65000.0);
    let zero = vdupq_n_f32(0.0);
    let mut vmax = zero;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for q in 0..quad_pairs {
        let v = vld1q_f32(src_ptr.add(q * 4));
        // Replace NaN with +0.0 before clamping to [-65000, 65000] and tracking fused row max in L1.
        let is_not_nan = vceqq_f32(v, v);
        let clean = vbslq_f32(is_not_nan, v, zero);
        vmax = vmaxnmq_f32(vmax, clean);
        let clamped = vminnmq_f32(vmaxnmq_f32(clean, lo), hi);
        let packed_u64: u64;
        core::arch::asm!(
            "fcvtn {out:v}.4h, {inp:v}.4s",
            "fmov {bits}, {out:d}",
            inp = in(vreg) clamped,
            out = lateout(vreg) _,
            bits = out(reg) packed_u64,
            options(pure, nomem, nostack),
        );
        let d = dst_ptr.add(q * 2);
        *d = packed_u64 as u32;
        *d.add(1) = (packed_u64 >> 32) as u32;
    }
    let mut rmax = vmaxnmvq_f32(vmax);
    for i in (quad_pairs * 2)..n_pairs {
        let va = src[i * 2];
        if va > rmax {
            rmax = va;
        }
        let a = f32_to_f16_signed_bits(va) as u32;
        let b = if i * 2 + 1 < src.len() {
            let vb = src[i * 2 + 1];
            if vb > rmax {
                rmax = vb;
            }
            f32_to_f16_signed_bits(vb) as u32
        } else {
            0
        };
        dst[i] = a | (b << 16);
    }
    rmax
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn pack_f32_chunk_neon_fcvtn(src: &[f32], dst: &mut [u32]) {
    let _ = pack_f32_chunk_neon_fcvtn_with_max(src, dst);
}

pub(crate) fn pack_f32_slice_to_f16_u32_into(src: &[f32], dst: &mut [u32]) {
    let pairs = src.len().div_ceil(2);
    debug_assert!(dst.len() >= pairs);
    let dst = &mut dst[..pairs];
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") || std::arch::is_aarch64_feature_detected!("neon") {
            const CHUNK_PAIRS: usize = 8192;
            if pairs >= CHUNK_PAIRS * 2 {
                dst.par_chunks_mut(CHUNK_PAIRS).enumerate().for_each(|(ci, out)| {
                    let s0 = ci * CHUNK_PAIRS * 2;
                    let s1 = (s0 + out.len() * 2).min(src.len());
                    unsafe { pack_f32_chunk_neon_fcvtn(&src[s0..s1], out) };
                });
            } else {
                unsafe { pack_f32_chunk_neon_fcvtn(src, dst) };
            }
            return;
        }
    }
    let pack_pair = |i: usize| -> u32 {
        let a = f32_to_f16_signed_bits(src[i * 2]) as u32;
        let b = if i * 2 + 1 < src.len() { f32_to_f16_signed_bits(src[i * 2 + 1]) as u32 } else { 0 };
        a | (b << 16)
    };
    if pairs >= 8192 {
        dst.par_iter_mut().enumerate().for_each(|(i, out)| *out = pack_pair(i));
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = pack_pair(i);
        }
    }
}

/// Single-pass non-nested Rayon row-packer: converts `src` (`f32` linear Bayer, `width * height`)
/// into IEEE binary16 pairs directly inside a `wgpu::WriteOnly<[u8]>` staging view while computing
/// exact per-row max `Vec<f32>` in the same L1 cache pass (eliminates separate 48 MiB scan + nested Rayon!).
pub(crate) fn pack_f32_rows_to_f16_write_only_with_row_max(
    src: &[f32],
    width: usize,
    height: usize,
    mut dst: wgpu::WriteOnly<'_, [u8]>,
) -> Vec<f32> {
    let total_px = width.saturating_mul(height);
    if total_px == 0 || src.len() < total_px {
        return Vec::new();
    }
    if (width & 1) == 0 {
        let row_pairs = width >> 1;
        let row_bytes = row_pairs * 4;
        let mut row_views: Vec<(usize, wgpu::WriteOnly<'_, [u8]>)> = Vec::with_capacity(height);
        let mut rest = dst.slice(..total_px * 2);
        for y in 0..height {
            let (head, tail) = rest.split_at(row_bytes);
            row_views.push((y, head));
            rest = tail;
        }
        row_views
            .into_par_iter()
            .map_init(
                || vec![0u32; row_pairs],
                |tmp, (y, mut row_dst)| {
                    let row = &src[y * width..(y + 1) * width];
                    #[cfg(target_arch = "aarch64")]
                    {
                        if std::arch::is_aarch64_feature_detected!("fp16")
                            || std::arch::is_aarch64_feature_detected!("neon")
                        {
                            let rmax = unsafe { pack_f32_chunk_neon_fcvtn_with_max(row, tmp) };
                            row_dst.copy_from_slice(bytemuck::cast_slice(tmp));
                            return rmax;
                        }
                    }
                    let mut rmax = 0.0f32;
                    for i in 0..row_pairs {
                        let va = row[i * 2];
                        let vb = row[i * 2 + 1];
                        if va > rmax { rmax = va; }
                        if vb > rmax { rmax = vb; }
                        let a = f32_to_f16_signed_bits(va) as u32;
                        let b = f32_to_f16_signed_bits(vb) as u32;
                        tmp[i] = a | (b << 16);
                    }
                    row_dst.copy_from_slice(bytemuck::cast_slice(tmp));
                    rmax
                },
            )
            .collect()
    } else {
        let total_pairs = total_px.div_ceil(2);
        let mut tmp = vec![0u32; total_pairs];
        pack_f32_slice_to_f16_u32_into(&src[..total_px], &mut tmp);
        dst.slice(..total_pairs * 4).copy_from_slice(bytemuck::cast_slice(&tmp));
        src[..total_px]
            .par_chunks_exact(width)
            .map(|row| row.iter().copied().fold(0.0f32, f32::max))
            .collect()
    }
}

pub(crate) fn pack_f32_slice_to_f16_u32(src: &[f32], dst: &mut Vec<u32>) {
    let pairs = src.len().div_ceil(2);
    dst.resize(pairs, 0);
    pack_f32_slice_to_f16_u32_into(src, dst);
}
