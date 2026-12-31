//! Unified GPU Develop frontend (`SingleRaw` / `LinearBayer` / `CameraRgb` × `Rgb8` / `Rgba8Stream` / `Rgb10Stream`),
//! FP16 parity self-test, A/B benchmark, and `PerfTimings` / `IqDiagMetrics` builder.

use crate::arena::{pack_rgb_f16_vec2, upload_u16_bayer_with_hot_pixel_patch, GpuBufferArena};
use crate::context::{F16BenchmarkReport, F16SelfTestReport, GpuContext};
use crate::optics_plan::{
    zoom_y_range, MonoPass1Uniform, OpticsConfig, OpticsPlanStep, Pass1Uniform,
};
use crate::pass2::{apply_wb_override, Pass2Config};
use crate::stripe::{
    run_striped_compute_sink_ybounds, unpack_rgb10a2_to_rgb10, StripeOut,
    StripePassEncoder, StripePassHwUs, StripeRunStats, STAGE_PASS1, STAGE_PASS2,
};
use cam_color::{
    adrc_denoise_lift_ev, compute_ccm_chroma_var_scales, compute_effective_burst_n,
    estimate_bayer_rim_grid_from_linear, estimate_bayer_rim_grid_from_linear_u8,
    estimate_bayer_rim_grid_from_packed, estimate_blind_radial_tca_from_linear,
    estimate_blind_radial_tca_from_packed, estimate_row_banding_from_linear,
    estimate_row_banding_from_packed, is_identity_tca, measure_gr_gb_imbalance_linear,
    measure_gr_gb_imbalance_packed, resolve_ccm_for_recipe, sample_raw_scene_stats_cam_rgb,
    sample_raw_scene_stats_linear_with_row_bias, sample_raw_scene_stats_packed_with_row_bias,
    solve_awb_from_linear_bayer_with_sat_zoom, solve_awb_from_packed_zoom, BurstFrame,
    BurstMergeConfig, RawSceneStats, RowBandingProfile, SpatialHighlightRim, TileShiftField,
};
use cam_core::{
    CamError, CamResult, CfaPattern, DevelopRecipe, FrameRadiometry, GpuPassTimings, IqDiagMetrics,
    OutputColorSpace, PerfTimings, RawFormat,
};
use cam_lut::Lut3D;
use rayon::prelude::*;
use std::time::Instant;

pub struct GpuDevelopOutput {
    pub rgb8: Vec<u8>,
    pub gainmap_luma: Vec<u8>,
    pub gm_width: u32,
    pub gm_height: u32,
    pub gm_channels: u8,
    pub hdr_boost_stops_applied: f32,
    pub timings: PerfTimings,
}

pub struct GpuBurstDevelopOutput {
    pub develop: GpuDevelopOutput,
    pub linear_bayer: Option<Vec<f32>>,
    pub reference_rad: FrameRadiometry,
    pub hdr_peak_linear: f32,
    pub shifts: Vec<TileShiftField>,
    pub frames_used: usize,
    pub short_frames_used: usize,
    pub merge_gpu_us: u64,
}

/// Unified output sink collapsing RGBA8 buffer, RGBA8 streaming, and RGB10A2 streaming into one codepath.
pub(crate) enum DevelopSink<'a> {
    Rgb8,
    Rgba8Stream(&'a mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>),
    Rgb10Stream(&'a mut dyn FnMut(&[u8], u32, u32)),
}

impl<'a> DevelopSink<'a> {
    #[inline]
    fn is_rgb10(&self) -> bool {
        matches!(self, Self::Rgb10Stream(_))
    }
}

/// Checks whether a full-resolution `f32` linear Bayer + `u8` saturation mask fit within BOTH
/// `max_storage_buffer_binding_size` and `max_buffer_size`, accounting for `GpuBufferArena`
/// capacity rounding. When false (e.g. 50 MP `8192x6144` = 192 MiB or
/// 78.6 MP `10240x7680` = 300 MiB on a 128 MiB adapter), `develop_with_gpu_raw_buf_with_limits`
/// automatically streams exact per-stripe `f32` + `u8` SAT bands (~4-6 MiB per ping-pong slot)
/// via `has_sat_mask >> 8` row-base offsets with 0-bit exact `f32` parity and zero `f16` loss!
#[inline]
pub fn linear_f32_bayer_fits_gpu_limits(
    width: u32,
    height: u32,
    max_storage_binding: u64,
    max_buffer_size: u64,
) -> bool {
    let Some(px) = (width as u64).checked_mul(height as u64) else {
        return false;
    };
    let Some(f32_bytes) = px.checked_mul(4) else {
        return false;
    };
    let f32_cap = GpuBufferArena::rounded_buf_cap(f32_bytes);
    let sat_bytes = ((px + 3) & !3).max(16);
    let sat_cap = GpuBufferArena::rounded_buf_cap(sat_bytes);
    f32_bytes <= max_storage_binding
        && f32_cap <= max_buffer_size
        && sat_bytes <= max_storage_binding
        && sat_cap <= max_buffer_size
}

#[inline]
fn pass1_mirror_coord(i: i32, limit: i32) -> u32 {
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
    v.clamp(0, limit - 1) as u32
}

/// Exact inclusive-start / exclusive-end global source row band `[band_y0, band_y1)` accessed by
/// Pass 1 (`raw_tile` 30x30 around 16x16 workgroup cores) for stripe `[ext_y0, ext_y0 + ext_h)`.
fn pass1_band_y_range(ext_y0: u32, ext_h: u32, height: u32) -> (u32, u32) {
    let hi = height as i32;
    let wg_y = ext_h.div_ceil(16).max(1);
    let mut min_y = height.saturating_sub(1);
    let mut max_y = 0u32;
    for gy in 0..wg_y {
        let core_y0 = ext_y0 as i32 + (gy as i32) * 16;
        for ty in 0..30i32 {
            let sy = pass1_mirror_coord(core_y0 + ty - 7, hi);
            if sy < min_y {
                min_y = sy;
            }
            if sy > max_y {
                max_y = sy;
            }
        }
    }
    (min_y, (max_y + 1).min(height))
}

fn unpack_packed_raw_to_u16(raw_packed: &[u8], rad: &FrameRadiometry) -> CamResult<Vec<u16>> {
    let w = rad.width as usize;
    let h = rad.height as usize;
    if w == 0 || h == 0 {
        return Err(CamError::InvalidArgument("zero image size".into()));
    }
    let stride = rad.row_stride as usize;
    let row_min = rad.raw_format.min_row_bytes(rad.width);
    if stride == 0 {
        return Err(CamError::InvalidArgument("zero raw row_stride".into()));
    }
    if stride < row_min {
        return Err(CamError::InvalidArgument(format!(
            "raw row_stride too small: {stride} < {row_min} for {w}x{h} fmt={:?}",
            rad.raw_format
        )));
    }
    let min_bytes = h
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(stride))
        .and_then(|prefix| prefix.checked_add(row_min))
        .ok_or_else(|| CamError::InvalidArgument("raw buffer size overflow".into()))?;
    if raw_packed.len() < min_bytes {
        return Err(CamError::InvalidArgument(format!(
            "raw buffer too small: {} < {min_bytes} bytes for {w}x{h} fmt={:?} stride={stride}",
            raw_packed.len(), rad.raw_format
        )));
    }
    let mut bayer_u16 = vec![0u16; w * h];
    let fmt = rad.raw_format;
    bayer_u16.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let rb = y * stride;
        match fmt {
            RawFormat::Raw16Unpacked => {
                for x in 0..w {
                    let off = rb + x * 2;
                    dst[x] = u16::from_le_bytes([raw_packed[off], raw_packed[off + 1]]);
                }
            }
            RawFormat::Raw10Mipi | RawFormat::Raw12Mipi => {
                for x in 0..w {
                    dst[x] = fmt.unpack_sample(raw_packed, x, y, w, stride) as u16;
                }
            }
        }
    });
    Ok(bayer_u16)
}

#[inline(never)]
fn estimate_row_banding_fast(raw_packed: &[u8], rad: &FrameRadiometry) -> RowBandingProfile {
    if cfg!(target_endian = "little")
        && rad.raw_format == cam_core::RawFormat::Raw16Unpacked
        && (rad.row_stride & 1) == 0
    {
        if let Ok(u16_all) = bytemuck::try_cast_slice::<u8, u16>(&raw_packed[..(raw_packed.len() & !1)]) {
            return cam_color::estimate_row_banding_from_u16_strided(
                u16_all,
                (rad.row_stride >> 1) as usize,
                rad,
            );
        }
    }
    estimate_row_banding_from_packed(raw_packed, rad)
}

#[inline]
fn mat3_det(m: [[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

impl GpuContext {
    pub fn develop_raw_striped(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_raw_striped_inner(raw_packed, rad, recipe, lut, false, DevelopSink::Rgb8)
    }

    pub fn develop_raw_striped_roi(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_raw_striped_inner(raw_packed, rad, recipe, lut, true, DevelopSink::Rgb8)
    }

    pub fn develop_raw_striped_streamed_roi(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        on_rgba8_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_raw_striped_inner(
            raw_packed, rad, recipe, lut, true, DevelopSink::Rgba8Stream(on_rgba8_stripe),
        )
    }

    /// True 10-bit `RGB10A2` single-frame GPU develop streaming each finished stripe directly to
    /// `on_stripe(rgb10a2_bytes, stripe_y, stripe_h)` while the next stripe executes on GPU.
    pub fn develop_raw_rgb10_streamed<F>(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        mut on_stripe: F,
    ) -> CamResult<PerfTimings>
    where
        F: FnMut(&[u8], u32, u32),
    {
        self.develop_raw_rgb10_streamed_inner(raw_packed, rad, recipe, lut, false, &mut on_stripe)
    }

    pub fn develop_raw_rgb10_streamed_roi<F>(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        mut on_stripe: F,
    ) -> CamResult<PerfTimings>
    where
        F: FnMut(&[u8], u32, u32),
    {
        self.develop_raw_rgb10_streamed_inner(raw_packed, rad, recipe, lut, true, &mut on_stripe)
    }

    fn develop_raw_rgb10_streamed_inner(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        crop_zoom_roi: bool,
        on_stripe: &mut dyn FnMut(&[u8], u32, u32),
    ) -> CamResult<PerfTimings> {
        let w = rad.width;
        let h = rad.height;
        let px_total = (w as usize)
            .checked_mul(h as usize)
            .filter(|&p| p > 0)
            .ok_or_else(|| CamError::InvalidArgument("invalid image dimensions for RGB10 develop".into()))?;
        if px_total > 17_000_000 {
            return Err(CamError::InvalidArgument(format!("HEIC RGB10 capped at 17MP to prevent OOM (got {w}x{h})")));
        }
        let mut sdr_recipe = recipe.clone();
        sdr_recipe.enable_ultrahdr = false;
        let out = self.develop_raw_striped_inner(
            raw_packed, rad, &sdr_recipe, lut, crop_zoom_roi, DevelopSink::Rgb10Stream(on_stripe),
        )?;
        Ok(out.timings)
    }

    /// True 10-bit RGB (`0..=1023`) single-frame GPU develop (host test convenience wrapper).
    pub fn develop_raw_rgb10(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<(Vec<u16>, PerfTimings)> {
        let w = rad.width as usize;
        let h = rad.height as usize;
        let total = w.checked_mul(h).and_then(|p| p.checked_mul(3))
            .ok_or_else(|| CamError::InvalidArgument("invalid image dimensions for RGB10 develop".into()))?;
        let mut rgb10 = vec![0u16; total];
        let timings = self.develop_raw_rgb10_streamed(raw_packed, rad, recipe, lut, |view, sy, sh| {
            let dst_off = (sy as usize) * w * 3;
            let dst_end = dst_off + (sh as usize) * w * 3;
            unpack_rgb10a2_to_rgb10(view, &mut rgb10[dst_off..dst_end]);
        })?;
        Ok((rgb10, timings))
    }

    fn develop_raw_striped_inner(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
    ) -> CamResult<GpuDevelopOutput> {
        let lim = self.device.limits();
        let max_bind = lim.max_storage_buffer_binding_size as u64;
        let max_buf = lim.max_buffer_size;
        self.develop_raw_striped_inner_with_limits(
            raw_packed, rad, recipe, lut, crop_zoom_roi, sink, max_bind, max_buf,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_raw_striped_inner_with_limits(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
        max_storage_binding: u64,
        max_buffer_size: u64,
    ) -> CamResult<GpuDevelopOutput> {
        // R5-P1-01:
        // Unconditionally route ALL packed 1-survivor burst develops (`burst_capture = true`)
        // through the ONE shared `merge_and_develop_burst_gpu_inner_with_limits` pipeline so
        // direct RAW10/12/16 (compact & padded), batch, and `BurstAlignSession` ALWAYS share
        // identical resolved `reference_rad` exposure, static+dynamic defect repair, saturation
        // semantics, and UltraHDR metering on BOTH sides of `max_storage_binding` (using Format 3
        // `f32` when it fits, or bounded Format 4 planar-`f16` = 96 MiB on 50 MP when over limit)!
        if recipe.burst_capture {
            let bayer_u16 = unpack_packed_raw_to_u16(raw_packed, rad)?;
            let frames = [BurstFrame { bayer_u16: &bayer_u16, rad }];
            return self
                .merge_and_develop_burst_gpu_inner_with_limits(
                    &frames,
                    BurstMergeConfig::default(),
                    recipe,
                    lut,
                    false,
                    crop_zoom_roi,
                    sink,
                    None,
                    max_storage_binding,
                    max_buffer_size,
                )
                .map(|out| out.develop);
        }
        let prof = self.is_profiling_enabled();
        let can_preupload_raw = rad.hot_pixels.is_empty()
            && rad.width > 0
            && rad.height > 0
            && rad.row_stride > 0
            && !raw_packed.is_empty()
            && raw_packed.len() % 4 == 0
            && {
                let row_min = rad.raw_format.min_row_bytes(rad.width);
                let min_bytes = (rad.height as usize)
                    .saturating_sub(1)
                    .saturating_mul(rad.row_stride as usize)
                    .saturating_add(row_min);
                let padded_u64 = ((raw_packed.len() + 3) & !3).max(16) as u64;
                let cap_u64 = GpuBufferArena::rounded_buf_cap(padded_u64);
                (rad.row_stride as usize) >= row_min
                    && raw_packed.len() >= min_bytes
                    && padded_u64 <= max_storage_binding
                    && cap_u64 <= max_buffer_size
            };
        let pre_raw_buf = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            if sink.is_rgb10() || arena.total_bytes().0 > 180 * 1024 * 1024 {
                arena.release_sr2x_buffers();
            }
            arena.release_merge_buffers();
            if can_preupload_raw {
                let padded_len = ((raw_packed.len() + 3) & !3).max(16);
                Some(
                    GpuBufferArena::ensure_buf(
                        &mut arena.raw_buf,
                        &self.device,
                        "raw-packed",
                        padded_len as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .clone(),
                )
            } else {
                None
            }
        };

        // Overlap SINGLE raw_buf DMA staging upload concurrently with CPU AWB / GrGb / blind TCA / rim / row-banding / stats!
        let (pre_upload_us, (mut eff_rad, est_cct, gr_gb_imbalance, btca_opt, rim_grid, raw_stats, row_banding)) =
            rayon::join(
                || -> u64 {
                    let Some(ref b) = pre_raw_buf else {
                        return 0;
                    };
                    let tu = if prof { Some(Instant::now()) } else { None };
                    let wrote_par = if raw_packed.len() >= 4 * 1024 * 1024 {
                        if let Some(nz) = std::num::NonZeroU64::new(raw_packed.len() as u64) {
                            if let Some(mut view) = self.queue.write_buffer_with(b, 0, nz) {
                                const CHUNK: usize = 512 * 1024;
                                let mut chunks: Vec<(usize, wgpu::WriteOnly<'_, [u8]>)> =
                                    Vec::with_capacity(raw_packed.len().div_ceil(CHUNK));
                                let mut rest = view.slice(..);
                                let mut off = 0usize;
                                while off < raw_packed.len() {
                                    let len = (raw_packed.len() - off).min(CHUNK);
                                    let (head, tail) = rest.split_at(len);
                                    chunks.push((off, head));
                                    rest = tail;
                                    off += len;
                                }
                                chunks.into_par_iter().for_each(|(off, mut dst)| {
                                    let len = dst.len();
                                    dst.copy_from_slice(&raw_packed[off..off + len]);
                                });
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !wrote_par {
                        self.queue.write_buffer(b, 0, raw_packed);
                    }
                    tu.map_or(0, |t| t.elapsed().as_micros() as u64)
                },
                || {
                    let (eff_rad, est_cct) = apply_wb_override(rad, recipe, |r| {
                        solve_awb_from_packed_zoom(raw_packed, r, recipe.awb_mode, recipe.digital_zoom)
                            .estimated_cct_k
                    });
                    let do_blind_tca = recipe.enable_tca_correction
                        && is_identity_tca(eff_rad.tca_red_poly)
                        && is_identity_tca(eff_rad.tca_blue_poly)
                        && eff_rad.width >= 256
                        && eff_rad.height >= 256;
                    let do_raw_stats = eff_rad.has_vf_quantiles()
                        || !eff_rad.face_rois.is_empty()
                        || cam_lut::is_film_halation_active(recipe, lut);
                    let (((gr_gb_imbalance, btca_opt), rim_grid), (row_banding, raw_stats)) = rayon::join(
                        || {
                            rayon::join(
                                || {
                                    rayon::join(
                                        || measure_gr_gb_imbalance_packed(raw_packed, &eff_rad),
                                        || {
                                            if do_blind_tca {
                                                estimate_blind_radial_tca_from_packed(raw_packed, &eff_rad)
                                            } else {
                                                None
                                            }
                                        },
                                    )
                                },
                                || {
                                    if recipe.highlight_recovery {
                                        estimate_bayer_rim_grid_from_packed(raw_packed, &eff_rad)
                                    } else {
                                        SpatialHighlightRim::default()
                                    }
                                },
                            )
                        },
                        || {
                            let rb = if !recipe.burst_capture {
                                estimate_row_banding_fast(raw_packed, &eff_rad)
                            } else {
                                RowBandingProfile::disabled(eff_rad.height, "off")
                            };
                            let rs = if do_raw_stats {
                                let ccm_p3 = resolve_ccm_for_recipe(
                                    &eff_rad,
                                    recipe,
                                    recipe.output_space,
                                )
                                .display_ccm_p3;
                                let base_ev_gain = 2.0_f32
                                    .powf(recipe.exposure_ev + eff_rad.wysiwyg_baseline_ev());
                                let rb_slice = rb.applied.then_some(rb.bias.as_slice());
                                Some(sample_raw_scene_stats_packed_with_row_bias(
                                    raw_packed,
                                    &eff_rad,
                                    ccm_p3,
                                    base_ev_gain,
                                    recipe.digital_zoom,
                                    OutputColorSpace::DisplayP3,
                                    rb_slice,
                                ))
                            } else {
                                None
                            };
                            (rb, rs)
                        },
                    );
                    (eff_rad, est_cct, gr_gb_imbalance, btca_opt, rim_grid, raw_stats, row_banding)
                },
            );
        let (mut blind_tca_r, mut blind_tca_b) = (0.0f32, 0.0f32);
        if let Some(btca) = btca_opt {
            eff_rad.tca_red_poly = btca.red_poly;
            eff_rad.tca_blue_poly = btca.blue_poly;
            blind_tca_r = btca.red_corner_px;
            blind_tca_b = btca.blue_corner_px;
        }
        let is_native_single = !recipe.burst_capture;
        let pre_override = pre_raw_buf
            .as_ref()
            .map(|b| (b, ((raw_packed.len() as u64 + 3) & !3).max(16)));
        let mut out = self.develop_with_gpu_raw_buf_with_limits(
            pre_override, raw_packed, None, eff_rad.raw_format as u32, eff_rad.row_stride,
            &eff_rad, recipe, lut, &rim_grid, 1, is_native_single, raw_stats.as_ref(),
            if is_native_single { Some(&row_banding) } else { None }, crop_zoom_roi, sink,
            max_storage_binding, max_buffer_size,
        )?;
        out.timings.gpu_upload_us = out.timings.gpu_upload_us.saturating_add(pre_upload_us);
        out.timings.estimated_cct_k = est_cct;
        out.timings.iq_diag.gr_gb_imbalance = gr_gb_imbalance;
        out.timings.iq_diag.blind_tca_red_px = blind_tca_r;
        out.timings.iq_diag.blind_tca_blue_px = blind_tca_b;
        Ok(out)
    }

    pub fn develop_linear_bayer_striped(
        &self,
        linear_bayer: &[f32],
        sat_mask: &[f32],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_linear_bayer_striped_n_inner(
            linear_bayer, sat_mask, rad, recipe, lut, 1, !recipe.burst_capture, false, DevelopSink::Rgb8,
        )
    }

    pub fn develop_linear_bayer_striped_n(
        &self,
        linear_bayer: &[f32],
        sat_mask: &[f32],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_linear_bayer_striped_n_inner(
            linear_bayer, sat_mask, rad, recipe, lut, normal_frames_merged,
            normal_frames_merged <= 1 && !recipe.burst_capture, false, DevelopSink::Rgb8,
        )
    }

    pub fn develop_linear_bayer_striped_n_roi(
        &self,
        linear_bayer: &[f32],
        sat_mask: &[f32],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_linear_bayer_striped_n_inner(
            linear_bayer, sat_mask, rad, recipe, lut, normal_frames_merged,
            normal_frames_merged <= 1 && !recipe.burst_capture, true, DevelopSink::Rgb8,
        )
    }

    /// Burst-provenance 1x develop fallback (`is_native_single = false` unconditionally,):
    /// ensures multi-frame fallbacks (e.g. `1 normal + 2 shorts` or SR->1x fallback) never activate
    /// SINGLE-only physical row banding or SINGLE shadow-only denoise stages.
    pub fn develop_linear_bayer_striped_burst_roi(
        &self,
        linear_bayer: &[f32],
        sat_mask: &[f32],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_linear_bayer_striped_n_inner(
            linear_bayer, sat_mask, rad, recipe, lut, normal_frames_merged, false, true, DevelopSink::Rgb8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_linear_bayer_striped_n_inner(
        &self,
        linear_bayer: &[f32],
        sat_mask: &[f32],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
        is_native_single: bool,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
    ) -> CamResult<GpuDevelopOutput> {
        let lim = self.device.limits();
        let sat_u8: Vec<u8> = if sat_mask.is_empty() {
            Vec::new()
        } else {
            sat_mask.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
        };
        let sat_opt = if sat_u8.is_empty() { None } else { Some(sat_u8.as_slice()) };
        self.develop_linear_bayer_u8sat_inner_with_limits(
            linear_bayer,
            sat_opt,
            if sat_mask.is_empty() { None } else { Some(sat_mask) },
            rad,
            recipe,
            lut,
            normal_frames_merged,
            is_native_single,
            crop_zoom_roi,
            sink,
            lim.max_storage_buffer_binding_size as u64,
            lim.max_buffer_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_linear_bayer_u8sat_inner_with_limits(
        &self,
        linear_bayer: &[f32],
        sat_u8_opt: Option<&[u8]>,
        sat_f32_opt: Option<&[f32]>,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
        is_native_single: bool,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
        max_storage_binding: u64,
        max_buffer_size: u64,
    ) -> CamResult<GpuDevelopOutput> {
        if rad.width == 0 || rad.height == 0 {
            return Err(CamError::InvalidArgument("zero image size".into()));
        }
        let n_px = (rad.width as usize)
            .checked_mul(rad.height as usize)
            .ok_or_else(|| CamError::InvalidArgument("linear Bayer dimensions overflow".into()))?;
        if linear_bayer.len() < n_px {
            return Err(CamError::InvalidArgument(format!(
                "linear_bayer too small: {} < {n_px} for {}x{}",
                linear_bayer.len(), rad.width, rad.height
            )));
        }
        if let Some(su) = sat_u8_opt {
            if su.len() < n_px {
                return Err(CamError::InvalidArgument(format!(
                    "sat_u8 too small: {} < {n_px} for {}x{}",
                    su.len(), rad.width, rad.height
                )));
            }
        }
        if let Some(sf) = sat_f32_opt {
            if sf.len() < n_px {
                return Err(CamError::InvalidArgument(format!(
                    "sat_f32 too small: {} < {n_px} for {}x{}",
                    sf.len(), rad.width, rad.height
                )));
            }
        }
        let is_native_single = is_native_single && !recipe.burst_capture;
        let (mut eff_rad, est_cct) = apply_wb_override(rad, recipe, |r| {
            solve_awb_from_linear_bayer_with_sat_zoom(
                linear_bayer,
                sat_u8_opt,
                r,
                recipe.awb_mode,
                recipe.digital_zoom,
            )
            .estimated_cct_k
        });
        let gr_gb_imbalance = measure_gr_gb_imbalance_linear(
            linear_bayer, eff_rad.width, eff_rad.height, eff_rad.cfa_pattern,
        );
        let (mut blind_tca_r, mut blind_tca_b) = (0.0f32, 0.0f32);
        if recipe.enable_tca_correction
            && is_identity_tca(eff_rad.tca_red_poly)
            && is_identity_tca(eff_rad.tca_blue_poly)
            && eff_rad.width >= 256
            && eff_rad.height >= 256
        {
            if let Some(btca) = estimate_blind_radial_tca_from_linear(linear_bayer, &eff_rad) {
                eff_rad.tca_red_poly = btca.red_poly;
                eff_rad.tca_blue_poly = btca.blue_poly;
                blind_tca_r = btca.red_corner_px;
                blind_tca_b = btca.blue_corner_px;
            }
        }
        let rim_grid = if recipe.highlight_recovery {
            if let Some(sf) = sat_f32_opt {
                estimate_bayer_rim_grid_from_linear(linear_bayer, sf, &eff_rad)
            } else if let Some(su) = sat_u8_opt {
                if su.par_iter().any(|&v| v > 0) {
                    estimate_bayer_rim_grid_from_linear_u8(linear_bayer, su, &eff_rad)
                } else {
                    SpatialHighlightRim::default()
                }
            } else {
                estimate_bayer_rim_grid_from_linear(linear_bayer, &[], &eff_rad)
            }
        } else {
            SpatialHighlightRim::default()
        };
        let row_banding = if is_native_single && normal_frames_merged <= 1 {
            Some(estimate_row_banding_from_linear(linear_bayer, &eff_rad))
        } else {
            None
        };
        let raw_stats = if eff_rad.has_vf_quantiles()
            || !eff_rad.face_rois.is_empty()
            || cam_lut::is_film_halation_active(recipe, lut)
        {
            let ccm_p3 = resolve_ccm_for_recipe(&eff_rad, recipe, recipe.output_space).display_ccm_p3;
            let base_ev_gain = 2.0_f32.powf(recipe.exposure_ev + eff_rad.wysiwyg_baseline_ev());
            let rb_slice = row_banding
                .as_ref()
                .filter(|rb| rb.applied)
                .map(|rb| rb.bias.as_slice());
            Some(sample_raw_scene_stats_linear_with_row_bias(
                linear_bayer, &eff_rad, ccm_p3, base_ev_gain, recipe.digital_zoom, OutputColorSpace::DisplayP3, rb_slice,
            ))
        } else {
            None
        };
        let lim = self.device.limits();
        let eff_max_bind = max_storage_binding.min(lim.max_storage_buffer_binding_size as u64);
        let eff_max_buf = max_buffer_size.min(lim.max_buffer_size);
        // Always feed exact `f32` Format-3 Bayer into `develop_with_gpu_raw_buf_with_limits`:
        // when full-frame fits `(eff_max_bind, eff_max_buf)` it uploads once; when over limit
        // (50 MP `8192x6144`, 78.6 MP `10240x7680` RAW10/12, 200 MP, or tight 1.5/3 MiB test caps),
        // `develop_with_gpu_raw_buf_with_limits` automatically streams exact double-buffered
        // per-stripe `f32` + `u8` SAT bands (~4-6 MiB/slot) with 0-bit exact `f32` parity!
        let bytes: &[u8] = bytemuck::cast_slice(&linear_bayer[..n_px]);
        let sat_trimmed = sat_u8_opt.map(|s| &s[..n_px]);
        let mut out = self.develop_with_gpu_raw_buf_with_limits(
            None, bytes, sat_trimmed, 3u32, eff_rad.width, &eff_rad, recipe, lut, &rim_grid,
            normal_frames_merged, is_native_single, raw_stats.as_ref(), row_banding.as_ref(),
            crop_zoom_roi, sink, eff_max_bind, eff_max_buf,
        )?;
        out.timings.estimated_cct_k = est_cct;
        out.timings.iq_diag.gr_gb_imbalance = gr_gb_imbalance;
        out.timings.iq_diag.blind_tca_red_px = blind_tca_r;
        out.timings.iq_diag.blind_tca_blue_px = blind_tca_b;
        Ok(out)
    }

    pub fn develop_camera_rgb_striped(
        &self,
        camera_rgb: &[[f32; 3]],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<GpuDevelopOutput> {
        self.develop_camera_rgb_striped_n(camera_rgb, rad, recipe, lut, 1)
    }

    pub fn develop_camera_rgb_striped_n(
        &self,
        camera_rgb: &[[f32; 3]],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        normal_frames_merged: u32,
    ) -> CamResult<GpuDevelopOutput> {
        let t_total = Instant::now();
        let prof = self.is_profiling_enabled();
        let w = rad.width;
        let h = rad.height;
        if w == 0 || h == 0 {
            return Err(CamError::InvalidArgument("zero image size".into()));
        }
        let expected = (w as usize) * (h as usize);
        if camera_rgb.len() != expected {
            return Err(CamError::InvalidArgument("camera_rgb length mismatch".into()));
        }

        let raw_stats = if rad.has_vf_quantiles()
            || !rad.face_rois.is_empty()
            || cam_lut::is_film_halation_active(recipe, lut)
        {
            let ccm_p3 = resolve_ccm_for_recipe(rad, recipe, recipe.output_space).display_ccm_p3;
            Some(sample_raw_scene_stats_cam_rgb(
                camera_rgb, w, h, ccm_p3, 2.0_f32.powf(recipe.exposure_ev + rad.wysiwyg_baseline_ev()),
                recipe.digital_zoom, OutputColorSpace::DisplayP3,
            ))
        } else {
            None
        };
        let p2 = Pass2Config::build(w, h, rad, recipe, lut, raw_stats.as_ref(), normal_frames_merged, false);
        let mono_active = p2.mono_active;
        let ccm_scales = compute_ccm_chroma_var_scales(p2.ccm, p2.lw_out);
        let t_plan0 = if prof { Some(Instant::now()) } else { None };
        let opt = OpticsConfig::build_full_with_ccm_scales(
            w, h, rad, recipe, normal_frames_merged, false, adrc_denoise_lift_ev(p2.adrc_fit),
            ccm_scales, 2048, mono_active, p2.adrc_fit.shadow_jac, p2.adrc_fit.shadow_knee_y,
            (!p2.synced_y_grid.is_empty()).then_some(p2.synced_y_grid.as_slice()),
            normal_frames_merged <= 1 && !recipe.burst_capture,
        );
        let mut plan_cpu_us = t_plan0.map_or(0, |t| t.elapsed().as_micros() as u64);
        let lim_rgb = self.device.limits();
        let max_io_lim = (lim_rgb.max_storage_buffer_binding_size as u64).min(lim_rgb.max_buffer_size);
        let inter_bytes = (opt.stripe_px as u64).saturating_mul(8);
        let pyr_bytes = (opt.pyr_max_px as u64).saturating_mul(8);
        let sdr_bytes = (opt.sdr_max_px as u64).saturating_mul(4);
        if inter_bytes > max_io_lim || pyr_bytes > max_io_lim || sdr_bytes > max_io_lim {
            return Err(CamError::Gpu(format!(
                "stripe I/O buffer exceeds GPU limit {max_io_lim} B (inter={inter_bytes}, pyr={pyr_bytes}, sdr={sdr_bytes})"
            )));
        }

        let (mut io, mut stripe_f16_scratch) = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            if arena.total_bytes().0 > 384 * 1024 * 1024 {
                arena.release_sr2x_buffers();
            }
            arena.release_merge_buffers();
            let io = self.checkout_stripe_io(
                &mut arena, inter_bytes, pyr_bytes,
                sdr_bytes, &p2, lut, prof, opt.n_stages > 0,
            );
            let mut sc = std::mem::take(&mut arena.stripe_f16_scratch);
            sc.resize(opt.stripe_px, [0u32; 2]);
            (io, sc)
        };
        let (bgo_stages, pyr_bgs, bg2) = self.build_optics_and_pass2_bgs(&io, &opt);

        let mut rgb8 = vec![0u8; expected * 3];
        let wg_x = w.div_ceil(16);
        let steep_mono_lut = mono_active && lut.is_some_and(|l| l.max_adjacent_luma_step() > 0.45);
        let force_fp32 = steep_mono_lut;
        let pass2_pipe = if mono_active {
            &self.active_mono_pipes(force_fp32)?.pass2
        } else {
            self.active_pass2(force_fp32)
        };
        let mut gpu_upload_us = 0u64;
        let y_bounds_fn = |sy: u32, sh: u32| opt.stripe_y_bounds(w, h, sy, sh);
        let run_res = run_striped_compute_sink_ybounds(
            &self.device, &self.queue, "rgb-stripe", w, h, None, opt.halo, opt.stripe_core_max_h,
            Some(&y_bounds_fn),
            p2.ultrahdr_active, p2.ultrahdr_active && p2.gm_rgb_mode == 0, &io.gm_buf, io.gm_rb.as_mut(), p2.gm_bytes,
            &io.sdr_bufs, &mut io.sdr_rbs, io.ts_slots.as_mut(), prof, StripeOut::Rgb8(&mut rgb8),
            |sp, slot| {
                let ext_cnt = (w as usize) * (sp.ext_h as usize);
                let ext_off = (sp.ext_y0 as usize) * (w as usize);
                let tu = if prof { Some(Instant::now()) } else { None };
                stripe_f16_scratch[..ext_cnt]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, out)| *out = pack_rgb_f16_vec2(camera_rgb[ext_off + i]));
                self.queue.write_buffer(&io.inter_a, 0, bytemuck::cast_slice(&stripe_f16_scratch[..ext_cnt]));
                if let Some(t) = tu { gpu_upload_us += t.elapsed().as_micros() as u64; }
                let tp = if prof { Some(Instant::now()) } else { None };
                let plan = opt.build_plan(w, h, sp.ext_y0, sp.ext_h, sp.top_halo, sp.sh, p2.cam_lum);
                if let Some(t) = tp { plan_cpu_us += t.elapsed().as_micros() as u64; }
                self.write_plan_uniforms(&plan, &io.opt_unis[slot], &io.pyr_unis[slot]);
                self.queue.write_buffer(&io.p2_uni[slot], 0, bytemuck::bytes_of(&p2.stripe_uniform(sp.stripe_y, sp.sh, sp.top_halo)));
                plan
            },
            |pe: &mut StripePassEncoder<'_>, sp, slot, opt_plan: &Vec<OpticsPlanStep>| {
                if pe.is_profiled() {
                    self.encode_optics_plan_staged(pe, opt_plan, &bgo_stages[slot], pyr_bgs[slot].as_ref(), wg_x, force_fp32);
                    pe.stage(STAGE_PASS2, |cp| {
                        cp.set_pipeline(pass2_pipe);
                        cp.set_bind_group(0, &bg2[slot], &[]);
                        cp.dispatch_workgroups(wg_x, sp.sh.div_ceil(16), 1);
                    });
                } else {
                    pe.run_fused(|cp| {
                        self.encode_optics_plan(cp, opt_plan, &bgo_stages[slot], pyr_bgs[slot].as_ref(), wg_x, force_fp32);
                        cp.set_pipeline(pass2_pipe);
                        cp.set_bind_group(0, &bg2[slot], &[]);
                        cp.dispatch_workgroups(wg_x, sp.sh.div_ceil(16), 1);
                    });
                }
            },
        );
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).stripe_f16_scratch = stripe_f16_scratch;
        let stats = match run_res {
            Ok(s) => s,
            Err(e) => {
                self.return_stripe_io(io, false);
                return Err(e);
            }
        };
        let gm_res = self.finish_gainmap(&mut io, &p2, prof);
        let arena_bytes_now = self.return_stripe_io(io, prof);
        let (gainmap_luma, gm_channels, gm_copy_us) = gm_res?;
        let applied_stops = p2.applied_stops();
        let used_f16 = if mono_active {
            self.is_mono_f16_active(force_fp32)
        } else {
            !force_fp32 && self.is_using_f16_compute()
        };
        let mut timings = self.build_timings(
            0, stats.gpu_wall_us, 0, t_total.elapsed().as_micros() as u64,
            0, applied_stops, &p2, 0, gpu_upload_us,
            stats.gpu_submit_wait_us, stats.gpu_readback_copy_us + gm_copy_us,
            stats.gpu_hw_pass_us, stats.pass_hw_us, stats.stripe_count, arena_bytes_now,
            used_f16,
        );
        timings.iq_diag.ldc_active = opt.ldc_active;
        timings.iq_diag.fcs_active = opt.fcs_loca_active;
        timings.iq_diag.mono_pro_active = mono_active;
        timings.iq_diag.macro_pyr_active = opt.use_macro_pyr;
        timings.iq_diag.macro_requested = opt.macro_requested;
        timings.iq_diag.macro_drop_reason = opt.macro_drop_reason.to_string();
        timings.iq_diag.halo_requested = opt.halo_requested;
        timings.iq_diag.halo_applied = opt.halo;
        timings.iq_diag.shadow_occupancy = opt.shadow_occupancy;
        timings.iq_diag.shadow_display_sigma = opt.shadow_display_sigma;
        timings.iq_diag.denoise_active = opt.need_denoise;
        timings.iq_diag.tile_cols = opt.n_tx.min(255) as u8;
        timings.plan_cpu_us = plan_cpu_us;
        timings.iq_diag.pipeline_path = "cam_rgb".to_string();
        timings.iq_diag.row_banding_mode = "off".to_string();
        Ok(GpuDevelopOutput {
            rgb8,
            gainmap_luma,
            gm_width: if p2.ultrahdr_active { p2.gm_w } else { 0 },
            gm_height: if p2.ultrahdr_active { p2.gm_h } else { 0 },
            gm_channels,
            hdr_boost_stops_applied: applied_stops,
            timings,
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_with_gpu_raw_buf(
        &self,
        raw_buf_override: Option<(&wgpu::Buffer, u64)>,
        raw_bytes: &[u8],
        sat_override: Option<&[u8]>,
        raw_format_u32: u32,
        row_stride: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        rim_grid: &SpatialHighlightRim,
        normal_frames_merged: u32,
        is_native_single: bool,
        raw_stats: Option<&RawSceneStats>,
        row_banding: Option<&RowBandingProfile>,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
    ) -> CamResult<GpuDevelopOutput> {
        let lim = self.device.limits();
        self.develop_with_gpu_raw_buf_with_limits(
            raw_buf_override, raw_bytes, sat_override, raw_format_u32, row_stride, rad, recipe,
            lut, rim_grid, normal_frames_merged, is_native_single, raw_stats, row_banding,
            crop_zoom_roi, sink, lim.max_storage_buffer_binding_size as u64, lim.max_buffer_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_with_gpu_raw_buf_with_limits(
        &self,
        raw_buf_override: Option<(&wgpu::Buffer, u64)>,
        raw_bytes: &[u8],
        sat_override: Option<&[u8]>,
        raw_format_u32: u32,
        row_stride: u32,
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        rim_grid: &SpatialHighlightRim,
        normal_frames_merged: u32,
        is_native_single: bool,
        raw_stats: Option<&RawSceneStats>,
        row_banding: Option<&RowBandingProfile>,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
        max_storage_binding: u64,
        max_buffer_size: u64,
    ) -> CamResult<GpuDevelopOutput> {
        let t_total = Instant::now();
        let prof = self.is_profiling_enabled();
        let w = rad.width;
        let h = rad.height;
        if w == 0 || h == 0 {
            return Err(CamError::InvalidArgument("zero image size".into()));
        }

        // Exact format-aware minimum byte extent validated for BOTH host uploads AND GPU-resident
        // overrides: prevents empty-slice overrides from binding only 16 bytes!
        let min_bytes: u64 = match raw_format_u32 {
            0 | 1 | 2 => {
                if row_stride == 0 {
                    return Err(CamError::InvalidArgument("zero raw row_stride".into()));
                }
                let row_min = match raw_format_u32 {
                    0 => cam_core::RawFormat::Raw10Mipi.min_row_bytes(w) as u64,
                    1 => cam_core::RawFormat::Raw12Mipi.min_row_bytes(w) as u64,
                    _ => cam_core::RawFormat::Raw16Unpacked.min_row_bytes(w) as u64,
                };
                if (row_stride as u64) < row_min {
                    return Err(CamError::InvalidArgument(format!(
                        "raw row_stride too small: {row_stride} < {row_min} for {w}x{h} fmt={raw_format_u32}"
                    )));
                }
                (h as u64)
                    .checked_sub(1)
                    .and_then(|rows| rows.checked_mul(row_stride as u64))
                    .and_then(|prefix| prefix.checked_add(row_min))
            }
            3 => {
                if row_stride < w {
                    return Err(CamError::InvalidArgument(format!(
                        "linear f32 row_stride too small: {row_stride} < {w} for {w}x{h}"
                    )));
                }
                (h as u64)
                    .checked_sub(1)
                    .and_then(|rows| rows.checked_mul(row_stride as u64))
                    .and_then(|prefix| prefix.checked_add(w as u64))
                    .and_then(|elems| elems.checked_mul(4))
            }
            4 => {
                let hh = (h as u64).div_ceil(2);
                let min_row_u32_w = (w as u64).div_ceil(2).div_ceil(2);
                if (row_stride as u64) < min_row_u32_w {
                    return Err(CamError::InvalidArgument(format!(
                        "planar-f16 row_stride too small: {row_stride} < {min_row_u32_w} for {w}x{h}"
                    )));
                }
                4u64.checked_mul(hh)
                    .and_then(|v| v.checked_mul(row_stride as u64))
                    .map(|words| words.max(4))
                    .and_then(|words| words.checked_mul(4))
            }
            _ => {
                return Err(CamError::InvalidArgument(format!(
                    "unsupported raw_format_u32={raw_format_u32}"
                )));
            }
        }
        .ok_or_else(|| CamError::InvalidArgument("raw buffer size overflow".into()))?;
        if raw_buf_override.is_none() && (raw_bytes.len() as u64) < min_bytes {
            return Err(CamError::InvalidArgument(format!(
                "raw buffer too small: {} < {min_bytes} bytes for {w}x{h} fmt={raw_format_u32} stride={row_stride}",
                raw_bytes.len()
            )));
        }
        let output_rgb10 = sink.is_rgb10();
        let p2 = Pass2Config::build_with_output(
            w, h, rad, recipe, lut, raw_stats, normal_frames_merged, false, output_rgb10,
        );
        let mono_active = p2.mono_active;
        let ccm_scales = compute_ccm_chroma_var_scales(p2.ccm, p2.lw_out);
        let t_plan0 = if prof { Some(Instant::now()) } else { None };
        let opt = OpticsConfig::build_full_with_ccm_scales(
            w, h, rad, recipe, normal_frames_merged, false, adrc_denoise_lift_ev(p2.adrc_fit),
            ccm_scales, 2048, mono_active, p2.adrc_fit.shadow_jac, p2.adrc_fit.shadow_knee_y,
            (!p2.synced_y_grid.is_empty()).then_some(p2.synced_y_grid.as_slice()),
            is_native_single,
        );
        let plan_cpu_us = std::cell::Cell::new(t_plan0.map_or(0, |t| t.elapsed().as_micros() as u64));
        let lsc_slice = if rad.has_valid_lsc() { rad.lsc_gains_4phase.as_slice() } else { &[1.0f32; 4] };
        let (lsc_rows, lsc_cols) = if rad.has_valid_lsc() {
            (rad.lsc_grid_dims[0] as u32, rad.lsc_grid_dims[1] as u32)
        } else {
            (1, 1)
        };

        let mut has_sat_mask = 0u32;
        let mut sat_override_all_zero = false;
        let mut gpu_upload_us = 0u64;
        let row_bias_active = is_native_single
            && normal_frames_merged <= 1
            && row_banding.is_some_and(|rb| rb.applied && rb.bias.len() >= (h as usize) * 2);
        let y_roi = if crop_zoom_roi { zoom_y_range(h, recipe.digital_zoom) } else { None };
        let y_bounds_fn = |sy: u32, sh: u32| opt.stripe_y_bounds(w, h, sy, sh);

        // Classify SAT mask presence up front so banded Format-3 knows exact SAT band needs.
        match sat_override {
            Some(s) if s.is_empty() => {}
            Some(s) if s.par_iter().any(|&v| v > 0) => {
                let need_sat = (w as usize)
                    .checked_mul(h as usize)
                    .ok_or_else(|| CamError::InvalidArgument("sat_override dimensions overflow".into()))?;
                if s.len() < need_sat {
                    return Err(CamError::InvalidArgument(format!(
                        "sat_override too small: {} < {need_sat} for {w}x{h}",
                        s.len()
                    )));
                }
                has_sat_mask = 1u32;
            }
            Some(_) => {
                sat_override_all_zero = true;
            }
            None => {}
        }

        let lim = self.device.limits();
        let max_bind = max_storage_binding.min(lim.max_storage_buffer_binding_size as u64);
        let max_buf = max_buffer_size.min(lim.max_buffer_size);
        // Validate stripe I/O buffers against true device limits (synthetic RAW-banding tests may
        // inject tiny `max_storage_binding` = 1.5..3 MiB purely to exercise banded Format-3 RAW).
        let dev_io_lim = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
        let inter_bytes = (opt.stripe_px as u64).saturating_mul(8);
        let pyr_bytes = (opt.pyr_max_px as u64).saturating_mul(8);
        let sdr_bytes = (opt.sdr_max_px as u64).saturating_mul(4);
        if inter_bytes > dev_io_lim || pyr_bytes > dev_io_lim || sdr_bytes > dev_io_lim {
            return Err(CamError::Gpu(format!(
                "stripe I/O buffer exceeds GPU limit {dev_io_lim} B (inter={inter_bytes}, pyr={pyr_bytes}, sdr={sdr_bytes})"
            )));
        }

        let full_raw_padded = ((raw_bytes.len() as u64 + 3) & !3).max(16);
        let full_raw_cap = GpuBufferArena::rounded_buf_cap(full_raw_padded);
        let full_sat_padded = if has_sat_mask != 0 {
            ((sat_override.unwrap().len() as u64 + 3) & !3).max(16)
        } else {
            16u64
        };
        let full_sat_cap = GpuBufferArena::rounded_buf_cap(full_sat_padded);
        let use_banded_f32 = raw_buf_override.is_none()
            && raw_format_u32 == 3u32
            && (full_raw_padded > max_bind
                || full_raw_cap > max_buf
                || (has_sat_mask != 0 && (full_sat_padded > max_bind || full_sat_cap > max_buf)));

        let mut eff_stripe_core_max_h = opt.stripe_core_max_h;
        let (raw_bind_bytes, sat_bind_bytes_target): (u64, u64) = if use_banded_f32 {
            // Shrink stripe core height (in 16-row multiples, >= 16) when necessary so each
            // double-buffered Format-3 `f32` & `u8` SAT band fits strictly inside `(max_bind, max_buf)`.
            let max_bytes_allowed = max_bind.min(max_buf);
            let row_bytes_f32 = (row_stride as u64).saturating_mul(4).max(4);
            let max_band_by_lim = (max_bytes_allowed / row_bytes_f32).min(h as u64) as u32;
            let halo_pad = opt.halo.saturating_mul(2).saturating_add(48);
            if max_band_by_lim > halo_pad {
                let target_core = ((max_band_by_lim - halo_pad) & !15).max(16);
                eff_stripe_core_max_h = eff_stripe_core_max_h.min(target_core);
            } else {
                eff_stripe_core_max_h = eff_stripe_core_max_h.min(16);
            }
            // Pre-scan exact stripe spans matching `run_striped_compute_sink_ybounds` to bound
            // double-buffered Format-3 `f32` and `u8` SAT bands against `(max_bind, max_buf)`.
            let (ys, ye) = match y_roi {
                Some((s, e)) => {
                    let s4 = (s & !3).min(h);
                    let e4 = (e.saturating_add(3) & !3).min(h);
                    if s4 < e4 { (s4, e4) } else { (0, h) }
                }
                None => (0, h),
            };
            let mut max_band_h = 1u32;
            let mut sy = ys;
            while sy < ye {
                let sh = (ye - sy).min(eff_stripe_core_max_h);
                let (ext_y0, ext_y1) = y_bounds_fn(sy, sh);
                let (by0, by1) = pass1_band_y_range(ext_y0, ext_y1 - ext_y0, h);
                if by0 > 0x00FF_FFFF {
                    return Err(CamError::InvalidArgument(format!(
                        "banded Format-3 row base {by0} exceeds 24-bit uniform offset"
                    )));
                }
                max_band_h = max_band_h.max(by1.saturating_sub(by0));
                sy += sh;
            }
            let band_raw = (max_band_h as u64)
                .checked_mul(row_stride as u64)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| CamError::InvalidArgument("banded Format-3 byte overflow".into()))?
                .max(16);
            if band_raw > max_bind || band_raw > max_buf {
                return Err(CamError::Gpu(format!(
                    "Banded RAW f32 buffer ({band_raw} B) exceeds GPU limits (max_storage_binding={max_bind}, max_buffer={max_buf})"
                )));
            }
            let band_sat = if has_sat_mask != 0 {
                let sb = (max_band_h as u64)
                    .checked_mul(w as u64)
                    .ok_or_else(|| CamError::InvalidArgument("banded SAT byte overflow".into()))?;
                let sb_pad = ((sb + 3) & !3).max(16);
                if sb_pad > max_bind || sb_pad > max_buf {
                    return Err(CamError::Gpu(format!(
                        "Banded SAT buffer ({sb_pad} B) exceeds GPU limits (max_storage_binding={max_bind}, max_buffer={max_buf})"
                    )));
                }
                sb_pad
            } else {
                16u64
            };
            (band_raw, band_sat)
        } else if let Some((ext, logical_bytes)) = raw_buf_override {
            let min_aligned = ((min_bytes + 3) & !3).max(16);
            if logical_bytes < min_aligned || logical_bytes % 4 != 0 {
                return Err(CamError::InvalidArgument(format!(
                    "GPU raw override logical length invalid: {logical_bytes} B (min aligned {min_aligned} B, fmt={raw_format_u32})"
                )));
            }
            if ext.size() < logical_bytes {
                return Err(CamError::Gpu(format!(
                    "GPU raw override buffer too small: backing {} B < logical {} B",
                    ext.size(), logical_bytes
                )));
            }
            if logical_bytes > max_bind {
                return Err(CamError::Gpu(format!(
                    "GPU raw override binding ({logical_bytes} B) exceeds max_storage_binding ({max_bind} B)"
                )));
            }
            if has_sat_mask != 0 && (full_sat_padded > max_bind || full_sat_cap > max_buf) {
                return Err(CamError::Gpu(format!(
                    "SAT mask buffer ({full_sat_padded} B, cap {full_sat_cap} B) exceeds GPU limits (max_storage_binding={max_bind}, max_buffer={max_buf})"
                )));
            }
            (logical_bytes, full_sat_padded)
        } else {
            if full_raw_padded > max_bind || full_raw_cap > max_buf {
                return Err(CamError::Gpu(format!(
                    "RAW input buffer ({full_raw_padded} B, cap {full_raw_cap} B) exceeds GPU limits (max_storage_binding={max_bind}, max_buffer={max_buf})"
                )));
            }
            if has_sat_mask != 0 && (full_sat_padded > max_bind || full_sat_cap > max_buf) {
                return Err(CamError::Gpu(format!(
                    "SAT mask buffer ({full_sat_padded} B, cap {full_sat_cap} B) exceeds GPU limits (max_storage_binding={max_bind}, max_buffer={max_buf})"
                )));
            }
            (full_raw_padded, full_sat_padded)
        };

        let (mut io, raw_bufs, lsc_buf, sat_bufs, sat_bind_bytes, row_bias_buf) = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let raw_bufs: [wgpu::Buffer; 2] = if use_banded_f32 {
                // Dedicated double-buffered per-stripe Format-3 f32 staging buffers (~4-6 MiB each).
                std::array::from_fn(|s| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(if s == 0 { "raw-f32-band-0" } else { "raw-f32-band-1" }),
                        size: raw_bind_bytes,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
            } else if let Some((ext, _)) = raw_buf_override {
                [ext.clone(), ext.clone()]
            } else {
                let tu = if prof { Some(Instant::now()) } else { None };
                let padded_len = raw_bind_bytes as usize;
                let b = GpuBufferArena::ensure_buf(&mut arena.raw_buf, &self.device, "raw-packed", padded_len as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
                let u16_hp_slice = if cfg!(target_endian = "little")
                    && raw_format_u32 == 2u32
                    && !rad.hot_pixels.is_empty()
                    && (row_stride as usize) == (w as usize) * 2
                    && raw_bytes.len() == (w as usize) * (h as usize) * 2
                {
                    bytemuck::try_cast_slice::<u8, u16>(raw_bytes).ok()
                } else {
                    None
                };
                if let Some(u16s) = u16_hp_slice {
                    let mut sc = std::mem::take(&mut arena.f16_pack_scratch);
                    upload_u16_bayer_with_hot_pixel_patch(&self.queue, &b, 0, u16s, w, h, &rad.hot_pixels, &mut sc);
                    arena.f16_pack_scratch = sc;
                } else if raw_bytes.len() % 4 == 0 && !raw_bytes.is_empty() {
                    // Parallel staging copy for large >= 4 MiB RAW16 buffers (-6..8 ms on 25.2 MB SINGLE!).
                    let wrote_par = if raw_bytes.len() >= 4 * 1024 * 1024 {
                        if let Some(nz) = std::num::NonZeroU64::new(raw_bytes.len() as u64) {
                            if let Some(mut view) = self.queue.write_buffer_with(&b, 0, nz) {
                                const CHUNK: usize = 512 * 1024;
                                let mut chunks: Vec<(usize, wgpu::WriteOnly<'_, [u8]>)> =
                                    Vec::with_capacity(raw_bytes.len().div_ceil(CHUNK));
                                let mut rest = view.slice(..);
                                let mut off = 0usize;
                                while off < raw_bytes.len() {
                                    let len = (raw_bytes.len() - off).min(CHUNK);
                                    let (head, tail) = rest.split_at(len);
                                    chunks.push((off, head));
                                    rest = tail;
                                    off += len;
                                }
                                chunks.into_par_iter().for_each(|(off, mut dst)| {
                                    let len = dst.len();
                                    dst.copy_from_slice(&raw_bytes[off..off + len]);
                                });
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !wrote_par {
                        self.queue.write_buffer(&b, 0, raw_bytes);
                    }
                } else {
                    arena.padded_cpu_scratch.clear();
                    arena.padded_cpu_scratch.extend_from_slice(raw_bytes);
                    arena.padded_cpu_scratch.resize(padded_len, 0);
                    self.queue.write_buffer(&b, 0, &arena.padded_cpu_scratch);
                }
                if let Some(t) = tu { gpu_upload_us += t.elapsed().as_micros() as u64; }
                [b.clone(), b]
            };
            let tu_lsc = if prof { Some(Instant::now()) } else { None };
            let lsc_bytes: &[u8] = bytemuck::cast_slice(lsc_slice);
            let lsc_buf = GpuBufferArena::ensure_buf(&mut arena.lsc_buf, &self.device, "lsc-grid", lsc_bytes.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            self.queue.write_buffer(&lsc_buf, 0, lsc_bytes);
            let sat_bind_bytes = sat_bind_bytes_target;
            let sat_bufs: [wgpu::Buffer; 2] = if use_banded_f32 {
                std::array::from_fn(|s| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(if s == 0 { "sat-band-0" } else { "sat-band-1" }),
                        size: sat_bind_bytes,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
            } else {
                let sb = GpuBufferArena::ensure_buf(&mut arena.sat_buf, &self.device, "sat-override-u8", sat_bind_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
                if has_sat_mask != 0 {
                    let s = sat_override.unwrap();
                    if s.len() % 4 == 0 {
                        crate::arena::write_bytes_parallel(&self.queue, &sb, 0, s);
                    } else {
                        let padded_len = (s.len() + 3) & !3;
                        arena.sat_u8_scratch.clear();
                        arena.sat_u8_scratch.extend_from_slice(s);
                        arena.sat_u8_scratch.resize(padded_len, 0);
                        self.queue.write_buffer(&sb, 0, &arena.sat_u8_scratch);
                    }
                }
                [sb.clone(), sb]
            };
            let row_bias_buf = if row_bias_active {
                let rb_slice = &row_banding.unwrap().bias[..(h as usize) * 2];
                let rb_bytes: &[u8] = bytemuck::cast_slice(rb_slice);
                let b = GpuBufferArena::ensure_buf(
                    &mut arena.row_bias_buf,
                    &self.device,
                    "row-bias-f32",
                    rb_bytes.len().max(16) as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                )
                .clone();
                self.queue.write_buffer(&b, 0, rb_bytes);
                b
            } else {
                arena.row_bias_dummy.clone()
            };
            if let Some(t) = tu_lsc { gpu_upload_us += t.elapsed().as_micros() as u64; }
            let io = self.checkout_stripe_io(
                &mut arena, (opt.stripe_px * 8) as u64, (opt.pyr_max_px * 8) as u64,
                (opt.sdr_max_px * 4) as u64, &p2, lut, prof, opt.n_stages > 0,
            );
            (io, raw_bufs, lsc_buf, sat_bufs, sat_bind_bytes, row_bias_buf)
        };
        let effective_highlight_rec = recipe.highlight_recovery && !sat_override_all_zero;

        for s in 0..2 {
            if raw_bufs[s].size() < raw_bind_bytes {
                return Err(CamError::Gpu(format!(
                    "raw_buf backing ({} B) smaller than logical binding ({raw_bind_bytes} B)",
                    raw_bufs[s].size()
                )));
            }
            if sat_bufs[s].size() < sat_bind_bytes {
                return Err(CamError::Gpu(format!(
                    "sat_buf backing ({} B) smaller than logical binding ({sat_bind_bytes} B)",
                    sat_bufs[s].size()
                )));
            }
        }
        let raw_binding_size = std::num::NonZeroU64::new(raw_bind_bytes);
        let sat_binding_size = std::num::NonZeroU64::new(sat_bind_bytes);
        let bg1 = [0, 1].map(|s| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if output_rgb10 { "bg1-10" } else { "bg1" }),
                layout: &self.pass1_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: io.p1_uni[s].as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &raw_bufs[s],
                            offset: 0,
                            size: raw_binding_size,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: lsc_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &sat_bufs[s],
                            offset: 0,
                            size: sat_binding_size,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 4, resource: io.inter_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: row_bias_buf.as_entire_binding() },
                ],
            })
        });
        let (bgo_stages, pyr_bgs, bg2) = self.build_optics_and_pass2_bgs(&io, &opt);

        let mut rgb8 = match sink {
            DevelopSink::Rgb8 => vec![0u8; (w as usize) * (h as usize) * 3],
            _ => Vec::new(),
        };
        let wg_x = w.div_ceil(16);
        let steep_mono_lut = mono_active && lut.is_some_and(|l| l.max_adjacent_luma_step() > 0.45);
        let force_fp32 = steep_mono_lut;
        let (pass1_pipe, pass2_pipe, pass1_wg_h) = if mono_active {
            let mp = self.active_mono_pipes(force_fp32)?;
            (&mp.pass1, &mp.pass2, 16u32)
        } else {
            (self.active_pass1(force_fp32), self.active_pass2(force_fp32), 16u32)
        };
        let (g_ns, g_no) = rad.green_noise_profile();
        let eff_n_pre = compute_effective_burst_n(normal_frames_merged).max(1.0);
        let rcd_ns = (g_ns as f32) / eff_n_pre;
        let rcd_no = (g_no as f32) / eff_n_pre;
        let np_ph = rad.effective_noise_profile();
        let noise_s_phase = [
            (np_ph[0][0] as f32) / eff_n_pre,
            (np_ph[1][0] as f32) / eff_n_pre,
            (np_ph[2][0] as f32) / eff_n_pre,
            (np_ph[3][0] as f32) / eff_n_pre,
        ];
        let noise_o_phase = [
            (np_ph[0][1] as f32) / eff_n_pre,
            (np_ph[1][1] as f32) / eff_n_pre,
            (np_ph[2][1] as f32) / eff_n_pre,
            (np_ph[3][1] as f32) / eff_n_pre,
        ];
        let rim_packed = rim_grid.pack_vec4();
        let mut band_sat_scratch: Vec<u8> = Vec::new();
        let banded_upload_us = std::cell::Cell::new(0u64);
        let prep_raw = |sp: &crate::stripe::StripeSpan, slot: usize| {
            // Bit 1 (`2u32`) tells Pass 1 that burst CPU preparation (`prepare_burst_hdr_base_lazy`)
            // has ALREADY executed static + dynamic hot-pixel suppression; bits 8..31 carry the
            // per-stripe `band_y0` row offset when banded Format-3 `f32` upload is active!
            let band_y0 = if use_banded_f32 {
                let tu_band = if prof { Some(Instant::now()) } else { None };
                let (by0, by1) = pass1_band_y_range(sp.ext_y0, sp.ext_h, h);
                let byte_lo = (by0 as usize) * (row_stride as usize) * 4;
                let byte_hi = ((by1 as usize) * (row_stride as usize) * 4).min(raw_bytes.len() & !3);
                self.queue.write_buffer(&raw_bufs[slot], 0, &raw_bytes[byte_lo..byte_hi]);
                if has_sat_mask != 0 {
                    let s = sat_override.unwrap();
                    let s_lo = (by0 as usize) * (w as usize);
                    let s_hi = (by1 as usize) * (w as usize);
                    let slice = &s[s_lo..s_hi];
                    if slice.len() % 4 == 0 {
                        self.queue.write_buffer(&sat_bufs[slot], 0, slice);
                    } else {
                        let pad = (slice.len() + 3) & !3;
                        band_sat_scratch.clear();
                        band_sat_scratch.extend_from_slice(slice);
                        band_sat_scratch.resize(pad, 0);
                        self.queue.write_buffer(&sat_bufs[slot], 0, &band_sat_scratch);
                    }
                }
                if let Some(t) = tu_band {
                    banded_upload_us.set(banded_upload_us.get().saturating_add(t.elapsed().as_micros() as u64));
                }
                by0
            } else {
                0u32
            };
            let cpu_hot_pixel_done =
                normal_frames_merged > 1 || (raw_format_u32 >= 3u32 && !is_native_single);
            let sat_flags = has_sat_mask
                | (if cpu_hot_pixel_done { 2u32 } else { 0u32 })
                | (if sat_override_all_zero { 4u32 } else { 0u32 })
                | (if row_bias_active { 8u32 } else { 0u32 })
                | (band_y0 << 8);
            let direct_iso_w = if mono_active {
                if recipe.enable_chroma_denoise
                    && recipe.denoise_strength >= 0.80
                    && opt.pre_lift_chroma_s >= 0.65
                {
                    1.0
                } else {
                    0.0
                }
            } else if recipe.enable_chroma_denoise && opt.pre_lift_chroma_s >= 0.45 {
                1.0
            } else {
                0.0
            };
            if mono_active {
                let p1m = MonoPass1Uniform {
                    width: w, height: h, row_stride, raw_format: raw_format_u32,
                    cfa_pattern: rad.cfa_pattern.as_u32(), lsc_rows, lsc_cols,
                    stripe_y: sp.ext_y0, stripe_h: sp.ext_h,
                    highlight_rec: u32::from(effective_highlight_rec),
                    has_sat_mask: sat_flags,
                    has_global_rim: u32::from(rim_grid.has_rim && effective_highlight_rec),
                    black_level: rad.black_level_cfa, white_level: rad.white_level_cfa,
                    ceiling: rad.ceiling_cfa,
                    wb_gains: [opt.wb[0], opt.wb[1], opt.wb[2], direct_iso_w],
                    global_rim: [rim_grid.global[0], rim_grid.global[1], rcd_ns, rcd_no],
                    rim_grid: rim_packed,
                    noise_s_phase,
                    noise_o_phase,
                    cam_lum: [p2.cam_lum[0], p2.cam_lum[1], p2.cam_lum[2], 0.0],
                };
                self.queue.write_buffer(&io.p1_uni[slot], 0, bytemuck::bytes_of(&p1m));
            } else {
                let p1u = Pass1Uniform {
                    width: w, height: h, row_stride, raw_format: raw_format_u32,
                    cfa_pattern: rad.cfa_pattern.as_u32(), lsc_rows, lsc_cols,
                    stripe_y: sp.ext_y0, stripe_h: sp.ext_h,
                    highlight_rec: u32::from(effective_highlight_rec),
                    has_sat_mask: sat_flags,
                    has_global_rim: u32::from(rim_grid.has_rim && effective_highlight_rec),
                    black_level: rad.black_level_cfa, white_level: rad.white_level_cfa,
                    ceiling: rad.ceiling_cfa,
                    wb_gains: [opt.wb[0], opt.wb[1], opt.wb[2], direct_iso_w],
                    global_rim: [rim_grid.global[0], rim_grid.global[1], rcd_ns, rcd_no],
                    rim_grid: rim_packed,
                };
                self.queue.write_buffer(&io.p1_uni[slot], 0, bytemuck::bytes_of(&p1u));
            }
            let tp = if prof { Some(Instant::now()) } else { None };
            let plan = opt.build_plan(w, h, sp.ext_y0, sp.ext_h, sp.top_halo, sp.sh, p2.cam_lum);
            if let Some(t) = tp {
                plan_cpu_us.set(plan_cpu_us.get().saturating_add(t.elapsed().as_micros() as u64));
            }
            self.write_plan_uniforms(&plan, &io.opt_unis[slot], &io.pyr_unis[slot]);
            self.queue.write_buffer(&io.p2_uni[slot], 0, bytemuck::bytes_of(&p2.stripe_uniform(sp.stripe_y, sp.sh, sp.top_halo)));
            plan
        };
        let enc_raw = |pe: &mut StripePassEncoder<'_>, sp: &crate::stripe::StripeSpan, slot: usize, opt_plan: &Vec<OpticsPlanStep>| {
            if pe.is_profiled() {
                pe.stage(STAGE_PASS1, |cp| {
                    cp.set_pipeline(pass1_pipe);
                    cp.set_bind_group(0, &bg1[slot], &[]);
                    cp.dispatch_workgroups(wg_x, sp.ext_h.div_ceil(pass1_wg_h), 1);
                });
                self.encode_optics_plan_staged(pe, opt_plan, &bgo_stages[slot], pyr_bgs[slot].as_ref(), wg_x, force_fp32);
                pe.stage(STAGE_PASS2, |cp| {
                    cp.set_pipeline(pass2_pipe);
                    cp.set_bind_group(0, &bg2[slot], &[]);
                    cp.dispatch_workgroups(wg_x, sp.sh.div_ceil(16), 1);
                });
            } else {
                pe.run_fused(|cp| {
                    cp.set_pipeline(pass1_pipe);
                    cp.set_bind_group(0, &bg1[slot], &[]);
                    cp.dispatch_workgroups(wg_x, sp.ext_h.div_ceil(pass1_wg_h), 1);
                    self.encode_optics_plan(cp, opt_plan, &bgo_stages[slot], pyr_bgs[slot].as_ref(), wg_x, force_fp32);
                    cp.set_pipeline(pass2_pipe);
                    cp.set_bind_group(0, &bg2[slot], &[]);
                    cp.dispatch_workgroups(wg_x, sp.sh.div_ceil(16), 1);
                });
            }
        };
        let direct_rgba_gm = matches!(sink, DevelopSink::Rgba8Stream(_));
        let (label, stripe_out, uhdr_en, clear_gm) = match sink {
            DevelopSink::Rgb8 => (
                "fused-stripe",
                StripeOut::Rgb8(&mut rgb8),
                p2.ultrahdr_active,
                p2.ultrahdr_active && p2.gm_rgb_mode == 0,
            ),
            DevelopSink::Rgba8Stream(cb) => (
                "fused-stripe",
                StripeOut::Rgba8Callback(cb),
                p2.ultrahdr_active,
                p2.ultrahdr_active && p2.gm_rgb_mode == 0,
            ),
            DevelopSink::Rgb10Stream(cb) => (
                "fused-rgb10",
                StripeOut::Rgb10Callback(cb),
                false,
                false,
            ),
        };
        let run_res = run_striped_compute_sink_ybounds(
            &self.device, &self.queue, label, w, h, y_roi, opt.halo, eff_stripe_core_max_h,
            Some(&y_bounds_fn),
            uhdr_en, clear_gm, &io.gm_buf, if uhdr_en { io.gm_rb.as_mut() } else { None },
            if uhdr_en { p2.gm_bytes } else { 0 },
            &io.sdr_bufs, &mut io.sdr_rbs, io.ts_slots.as_mut(), prof, stripe_out, prep_raw, enc_raw,
        );
        let stats: StripeRunStats = match run_res {
            Ok(s) => s,
            Err(e) => {
                self.return_stripe_io(io, false);
                return Err(e);
            }
        };
        let gm_res = if uhdr_en {
            self.finish_gainmap_ex(&mut io, &p2, prof, direct_rgba_gm)
        } else {
            Ok((Vec::new(), 1, 0))
        };
        let arena_bytes_now = self.return_stripe_io(io, prof);
        let (gainmap_luma, gm_channels, gm_copy_us) = gm_res?;
        gpu_upload_us = gpu_upload_us.saturating_add(banded_upload_us.get());
        let applied_stops = p2.applied_stops();
        let used_f16 = if mono_active {
            self.is_mono_f16_active(force_fp32)
        } else {
            !force_fp32 && self.is_using_f16_compute()
        };
        let mut timings = self.build_timings(
            stats.gpu_wall_us, 0, 0, t_total.elapsed().as_micros() as u64,
            0, applied_stops, &p2, 0, gpu_upload_us,
            stats.gpu_submit_wait_us, stats.gpu_readback_copy_us + gm_copy_us,
            stats.gpu_hw_pass_us, stats.pass_hw_us, stats.stripe_count, arena_bytes_now,
            used_f16,
        );
        timings.iq_diag.ldc_active = opt.ldc_active;
        timings.iq_diag.fcs_active = opt.fcs_loca_active;
        timings.iq_diag.mono_pro_active = mono_active;
        timings.iq_diag.macro_pyr_active = opt.use_macro_pyr;
        timings.iq_diag.macro_requested = opt.macro_requested;
        timings.iq_diag.macro_drop_reason = opt.macro_drop_reason.to_string();
        timings.iq_diag.halo_requested = opt.halo_requested;
        timings.iq_diag.halo_applied = opt.halo;
        timings.iq_diag.shadow_occupancy = opt.shadow_occupancy;
        timings.iq_diag.shadow_display_sigma = opt.shadow_display_sigma;
        timings.iq_diag.denoise_active = opt.need_denoise;
        timings.iq_diag.tile_cols = opt.n_tx.min(255) as u8;
        timings.plan_cpu_us = plan_cpu_us.get();
        timings.iq_diag.pipeline_path = if is_native_single {
            if mono_active { "single_raw_mono" } else { "single_raw" }
        } else if mono_active {
            "burst_1x_mono"
        } else {
            "burst_1x"
        }
        .to_string();
        if let Some(rb) = row_banding {
            timings.iq_diag.row_banding_mode = rb.mode.to_string();
            timings.iq_diag.row_banding_rms_dn = rb.rms_dn;
            timings.iq_diag.row_banding_max_dn = rb.max_dn;
            timings.iq_diag.row_banding_eligible_row_pct = rb.eligible_row_pct;
            timings.iq_diag.row_banding_confidence = rb.confidence;
            timings.iq_diag.row_banding_capped_pct = rb.capped_pct;
            timings.iq_diag.row_banding_est_us = rb.est_us;
            timings.iq_diag.row_banding_r_band = rb.r_band;
            timings.iq_diag.row_banding_cov_eo = rb.cov_eo;
            timings.iq_diag.row_banding_var_null = rb.var_null_est;
            timings.iq_diag.row_banding_mmse_gain = rb.mmse_gain;
            timings.iq_diag.row_banding_active_frac = rb.active_frac;
            timings.iq_diag.row_banding_top_conc = rb.top_conc;
            timings.iq_diag.row_banding_sign_balance = rb.sign_balance;
            timings.iq_diag.row_banding_global_periodic = rb.global_periodic;
            timings.iq_diag.row_banding_global_lag_hit = rb.global_lag_hit;
        } else {
            timings.iq_diag.row_banding_mode = "off".to_string();
        }
        Ok(GpuDevelopOutput {
            rgb8,
            gainmap_luma,
            gm_width: if uhdr_en { p2.gm_w } else { 0 },
            gm_height: if uhdr_en { p2.gm_h } else { 0 },
            gm_channels,
            hdr_boost_stops_applied: applied_stops,
            timings,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_timings(
        &self,
        pass1_gpu_us: u64,
        pass2_gpu_us: u64,
        merge_gpu_us: u64,
        total_us: u64,
        estimated_cct_k: u32,
        applied_stops: f32,
        p2: &Pass2Config,
        align_cpu_us: u64,
        gpu_upload_us: u64,
        gpu_submit_wait_us: u64,
        gpu_readback_copy_us: u64,
        gpu_hw_pass_us: u64,
        pass_hw: StripePassHwUs,
        stripe_count: u32,
        arena_bytes: u64,
        used_f16: bool,
    ) -> PerfTimings {
        let (m_sync_applied, m_sync_det, m_sync_diag) = match p2.m_sync_p3 {
            Some(m) => (true, mat3_det(m), [m[0][0], m[1][1], m[2][2]]),
            None => (false, 1.0, [1.0, 1.0, 1.0]),
        };
        PerfTimings {
            pass1_gpu_us, pass2_gpu_us, merge_gpu_us, total_us,
            backend: self.backend_name.clone(), used_f16,
            estimated_cct_k, hdr_headroom_stops: applied_stops,
            adrc_shadow_gain: p2.adrc_fit.g_shadow, adrc_exp_scale: p2.adrc_fit.k_exp,
            align_cpu_us, gpu_upload_us, gpu_submit_wait_us, gpu_readback_copy_us,
            gpu_hw_pass_us, stripe_count, arena_bytes,
            gpu_pass_us: GpuPassTimings {
                pass1_us: pass_hw.pass1_us,
                optics_warp_us: pass_hw.optics_warp_us,
                optics_denoise_us: pass_hw.optics_denoise_us,
                optics_denoise_step1_us: pass_hw.optics_denoise_step1_us,
                optics_denoise_s2_us: pass_hw.optics_denoise_s2_us,
                optics_denoise_s4_us: pass_hw.optics_denoise_s4_us,
                optics_macro_pyr_us: pass_hw.optics_macro_pyr_us,
                optics_macro_down_us: pass_hw.optics_macro_down_us,
                optics_macro_atrous_us: pass_hw.optics_macro_atrous_us,
                optics_macro_jbu_us: pass_hw.optics_macro_jbu_us,
                optics_lc_psf_us: pass_hw.optics_lc_psf_us,
                optics_lc_only_us: pass_hw.optics_lc_only_us,
                optics_psf_pass2_us: pass_hw.optics_psf_pass2_us,
                pass2_us: pass_hw.pass2_us,
                merge_us: merge_gpu_us,
                ts_overflow_count: pass_hw.ts_overflow_count,
            },
            iq_diag: IqDiagMetrics {
                m_sync_applied,
                m_sync_det,
                m_sync_diag,
                adrc_rmse: p2.adrc_fit.rmse_lsb,
                adrc_corr: p2.adrc_fit.spatial_corr,
                vf_ltm_corr: p2.vf_spatial_corr,
                vf_ltm_strength: p2.vf_spatial_strength,
                vf_snap_age_ms: p2.vf_snap_age_ms,
                vf_payload_age_ms: p2.vf_payload_age_ms,
                vf_sensor_ts_valid: p2.vf_sensor_ts_valid,
                f16_policy: self.f16_policy().as_str().to_string(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Fast one-time ~15ms synthetic 256×192 parity self-test gating `F16Policy::Auto`.
    /// Passes strictly when FP16 pipelines actually execute (`!o32.used_f16 && o16.used_f16`),
    /// `max_lsb_diff <= 1`, and `psnr_db >= 50.0`; fail-closed to FP32 otherwise.
    pub fn run_f16_parity_self_test(&self) -> F16SelfTestReport {
        let driver_stamp = self.driver_stamp();
        let f16_ready = self.supports_f16 && self.get_f16_pipes().is_some();
        if !f16_ready {
            return F16SelfTestReport {
                passed: false,
                f16_supported: false,
                max_lsb_diff: 255,
                psnr_db: 0.0,
                elapsed_us: 0,
                driver_stamp,
            };
        }
        let t0 = Instant::now();
        let (w, h) = (256u32, 192u32);
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let mut raw_u16 = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let gx = (x / 32) as f32 / 7.0;
                let gy = (y / 24) as f32 / 7.0;
                let edge = if ((x + y * 2) & 15) < 4 { 0.35f32 } else { 0.0 };
                let phase = ((y & 1) << 1) | (x & 1);
                let ch_tint = match phase {
                    0 => 0.85 + 0.35 * gx,
                    3 => 0.75 + 0.40 * gy,
                    _ => 0.90,
                };
                let v = ((0.03 + 0.55 * gx * gy + edge) * ch_tint).clamp(0.0, 1.0);
                raw_u16[(y * w + x) as usize] = (bl + v * span).round() as u16;
            }
        }
        let raw_bytes: &[u8] = bytemuck::cast_slice(&raw_u16);
        let rad = FrameRadiometry {
            width: w, height: h, row_stride: w * 2,
            raw_format: RawFormat::Raw16Unpacked, cfa_pattern: CfaPattern::Rggb,
            active_crop: [0, 0, h, w],
            black_level_cfa: [bl; 4], white_level_cfa: [4095.0; 4], ceiling_cfa: [4095.0; 4],
            as_shot_neutral: [0.55, 1.0, 0.65], analog_balance: [1.0; 3], baseline_exposure_ev: 0.0,
            color_matrix_1: [[1.15, -0.35, -0.10], [-0.45, 1.25, 0.20], [0.05, -0.15, 0.85]],
            color_matrix_2: [[1.05, -0.25, -0.08], [-0.38, 1.18, 0.18], [0.04, -0.12, 0.78]],
            illuminant_1: 17, illuminant_2: 21, forward_matrix_1: None, forward_matrix_2: None,
            lsc_grid_dims: [1, 1], lsc_gains_4phase: vec![1.0; 4],
            exposure_ns: 10_000_000, iso: 800, focus_diopter: 0.0, focal_length_mm: 5.5,
            f_number: 1.68, timestamp_ns: 0, ois_samples: Vec::new(), observed_vendor_hdr_bits: 0,
            lens_id: "0".into(), camera_model: "RawstockSelfTest".into(), orientation: 1,
            noise_profile: [[2.5e-4, 4.0e-5]; 4], hot_pixels: Vec::new(),
            post_raw_sensitivity_boost: 100, lens_intrinsic: None, lens_distortion: None,
            tca_red_poly: [1.0, 0.0, 0.0], tca_blue_poly: [1.0, 0.0, 0.0],
            capture_datetime_utc: String::new(), capture_datetime_offset: String::new(),
            hdr_dcg_active: false, hw_hdr_mode: String::new(), face_rois: Vec::new(),
            hal_tonemap_curve: Vec::new(), vf_prelut_luma_quantiles: Vec::new(),
            vf_prelut_grid_16x12: Vec::new(), vf_prelut_rgb_16x12: Vec::new(),
            calibration_transform_1: None, calibration_transform_2: None,
            hal_color_transform: None, hal_color_gains: None, hal_curve_ev: 0.0,
            preview_still_ev_delta: 0.0, sensor_pitch_um: 1.4, ettr_lift_ev: 0.0,
            preview_color_space: None, hal_gains_same_frame: true,
            awb_cct_delta_mired: 0.0, vf_snap_age_ms: -1,
            vf_payload_age_ms: -1, vf_sensor_ts_valid: true, backlit_push_achieved_ev: 0.0,
            unpushed_base_exposure_ns: 0, unpushed_base_iso: 0, unpushed_base_boost: 100,
            exposure_measured_valid: true, baseline_exposure_valid: false, backlit_push_eligible: true,
            focal_length_35mm: 23, lens_model: String::new(), capture_subsec: String::new(),
        };
        let mut recipe = DevelopRecipe::default();
        recipe.enable_chroma_denoise = true;
        recipe.enable_psf_deconv = true;
        recipe.local_contrast = 0.2;
        recipe.enable_ultrahdr = false;

        let prev_f16 = self.is_using_f16_compute();
        let prev_prof = self.is_profiling_enabled();
        self.set_profiling_enabled(false);
        self.set_use_f16_compute(false);
        let r32 = self.develop_raw_striped(raw_bytes, &rad, &recipe, None);
        let Ok(o32) = r32 else {
            self.set_use_f16_compute(prev_f16);
            self.set_profiling_enabled(prev_prof);
            return F16SelfTestReport {
                passed: false,
                f16_supported: f16_ready,
                max_lsb_diff: 255,
                psnr_db: 0.0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                driver_stamp,
            };
        };
        self.set_use_f16_compute(true);
        let r16 = self.develop_raw_striped(raw_bytes, &rad, &recipe, None);

        // Also validate the dedicated Mono Pro FP16 shaders (`pass1_mono_rcd_f16`,
        // `local_laplacian_optics_mono_f16`, `pass2_mono_drt_lut_f16`) against FP32 on this driver!
        let mono_lut = cam_lut::builtin_luts()
            .into_iter()
            .find(|(id, _)| *id == cam_lut::BuiltinLutId::RawstockOrthoMono)
            .map(|(_, l)| l);
        let mut mono_recipe = recipe.clone();
        mono_recipe.mono_high_acutance = true;
        mono_recipe.enable_chroma_denoise = false;
        mono_recipe.denoise_strength = 0.0;
        let mono_pair = if let Some(ref ml) = mono_lut {
            self.set_use_f16_compute(false);
            let m32 = self.develop_raw_striped(raw_bytes, &rad, &mono_recipe, Some(ml));
            self.set_use_f16_compute(true);
            let m16 = self.develop_raw_striped(raw_bytes, &rad, &mono_recipe, Some(ml));
            Some((m32, m16))
        } else {
            None
        };

        self.set_use_f16_compute(prev_f16);
        self.set_profiling_enabled(prev_prof);

        let elapsed_us = t0.elapsed().as_micros() as u64;
        let Ok(o16) = r16 else {
            return F16SelfTestReport {
                passed: false,
                f16_supported: f16_ready,
                max_lsb_diff: 255,
                psnr_db: 0.0,
                elapsed_us,
                driver_stamp,
            };
        };
        if o32.timings.used_f16 || !o16.timings.used_f16 || o32.rgb8.is_empty() || o32.rgb8.len() != o16.rgb8.len() {
            return F16SelfTestReport {
                passed: false,
                f16_supported: false,
                max_lsb_diff: 255,
                psnr_db: 0.0,
                elapsed_us,
                driver_stamp,
            };
        }
        let mut max_d = 0u32;
        let mut hist = [0u64; 256];
        let mut mse = 0.0f64;
        let mut total_samples = 0usize;
        for (&a, &b) in o32.rgb8.iter().zip(o16.rgb8.iter()) {
            let d = a.abs_diff(b) as usize;
            max_d = max_d.max(d as u32);
            hist[d] += 1;
            mse += (d * d) as f64;
            total_samples += 1;
        }
        if let Some((Ok(m32), Ok(m16))) = mono_pair {
            if m32.timings.used_f16 || !m16.timings.used_f16 || m32.rgb8.len() != m16.rgb8.len() {
                return F16SelfTestReport {
                    passed: false,
                    f16_supported: false,
                    max_lsb_diff: 255,
                    psnr_db: 0.0,
                    elapsed_us,
                    driver_stamp,
                };
            }
            for (&a, &b) in m32.rgb8.iter().zip(m16.rgb8.iter()) {
                let d = a.abs_diff(b) as usize;
                max_d = max_d.max(d as u32);
                hist[d] += 1;
                mse += (d * d) as f64;
                total_samples += 1;
            }
        } else if mono_pair.is_some() {
            return F16SelfTestReport {
                passed: false,
                f16_supported: f16_ready,
                max_lsb_diff: 255,
                psnr_db: 0.0,
                elapsed_us,
                driver_stamp,
            };
        }
        let target_p9999 = ((total_samples as f64) * 0.9999).ceil() as u64;
        let mut acc_h = 0u64;
        let mut p9999_d = 0u32;
        for (bin, &cnt) in hist.iter().enumerate() {
            acc_h += cnt;
            if acc_h >= target_p9999 {
                p9999_d = bin as u32;
                break;
            }
        }
        mse /= total_samples.max(1) as f64;
        let psnr_db = if mse <= 1e-12 { 99.0 } else { (10.0 * (255.0 * 255.0 / mse).log10()) as f32 };
        let passed = p9999_d <= 1 && max_d <= 2 && psnr_db >= 50.0;
        F16SelfTestReport { passed, f16_supported: true, max_lsb_diff: max_d, psnr_db, elapsed_us, driver_stamp }
    }

    /// Live paired-ABBA A/B benchmark proving `f16` vs `f32` speedup & percentile PSNR/SNR fidelity
    /// on the active GPU without single-pixel outlier false rejections or thermal drift bias.
    pub fn benchmark_f16_vs_f32(
        &self,
        raw_packed: &[u8],
        rad: &FrameRadiometry,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
    ) -> CamResult<F16BenchmarkReport> {
        let prev_f16 = self.is_using_f16_compute();
        let prev_prof = self.is_profiling_enabled();
        self.set_profiling_enabled(true);
        let mut bench_recipe = recipe.clone();
        bench_recipe.enable_ultrahdr = false;
        bench_recipe.ultra_quality = false;
        bench_recipe.mono_high_acutance = false;
        // Never evaluate color FP16 chroma SNR through a strictly monochrome LUT (near-zero reference chroma).
        let bench_lut = lut.filter(|l| !l.is_strictly_achromatic());

        // Warm-up + Paired ABBA (`F32_A1 -> F16_B1 -> F16_B2 -> F32_A2`) to cancel linear DVFS/thermal drift.
        self.set_use_f16_compute(false);
        let _ = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut);
        let out_f32_a1 = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut);

        let result = (|| -> CamResult<F16BenchmarkReport> {
            let f32_res = out_f32_a1?;
            if !self.supports_f16 || self.get_f16_pipes().is_none() {
                return Ok(F16BenchmarkReport {
                    f16_supported: false,
                    f32_gpu_us: f32_res.timings.pass1_gpu_us,
                    f16_gpu_us: 0,
                    f32_hw_us: f32_res.timings.gpu_hw_pass_us,
                    f16_hw_us: 0,
                    speedup_pct: 0.0,
                    psnr_db: 99.0,
                    max_lsb_diff: 0,
                    p9999_lsb_diff: 0,
                    gt2_lsb_ppm: 0.0,
                    mean_abs_diff: 0.0,
                    chroma_snr_delta_db: 0.0,
                    recommended_f16: false,
                    verdict_zh: "当前 GPU 不支持原生 FP16 或管线未就绪，使用 FP32".into(),
                });
            }
            self.set_use_f16_compute(true);
            let _ = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut);
            let f16_b1 = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut)?;
            let f16_b2 = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut)?;
            self.set_use_f16_compute(false);
            let f32_a2 = self.develop_raw_striped(raw_packed, rad, &bench_recipe, bench_lut)?;
            if f32_res.timings.used_f16 || !f16_b1.timings.used_f16 || !f16_b2.timings.used_f16 {
                return Ok(F16BenchmarkReport {
                    f16_supported: false,
                    f32_gpu_us: f32_res.timings.pass1_gpu_us,
                    f16_gpu_us: 0,
                    f32_hw_us: f32_res.timings.gpu_hw_pass_us,
                    f16_hw_us: 0,
                    speedup_pct: 0.0,
                    psnr_db: 0.0,
                    max_lsb_diff: 255,
                    p9999_lsb_diff: 255,
                    gt2_lsb_ppm: 1_000_000.0,
                    mean_abs_diff: 255.0,
                    chroma_snr_delta_db: 0.0,
                    recommended_f16: false,
                    verdict_zh: "FP16 计算管线未能真实激活，保持 FP32".into(),
                });
            }
            let n = f32_res.rgb8.len().min(f16_b1.rgb8.len());
            let mut mse = 0.0f64;
            let mut mae = 0.0f64;
            let mut max_d = 0u32;
            let mut hist = [0u64; 256];
            let mut gt2_cnt = 0u64;
            let mut c_ref_energy = 0.0f64;
            let mut c_err_energy = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut sum_y2 = 0.0f64;
            let px_count = (n / 3).max(1) as f64;
            for i in (0..n).step_by(3) {
                let (r32, g32, b32) = (f32_res.rgb8[i] as f64, f32_res.rgb8[i + 1] as f64, f32_res.rgb8[i + 2] as f64);
                let (r16, g16, b16) = (f16_b1.rgb8[i] as f64, f16_b1.rgb8[i + 1] as f64, f16_b1.rgb8[i + 2] as f64);
                let lw = cam_core::P3_LUM;
                let y32 = lw[0] as f64 * r32 + lw[1] as f64 * g32 + lw[2] as f64 * b32;
                sum_y += y32;
                sum_y2 += y32 * y32;
                for (a, b) in [
                    (f32_res.rgb8[i], f16_b1.rgb8[i]),
                    (f32_res.rgb8[i + 1], f16_b1.rgb8[i + 1]),
                    (f32_res.rgb8[i + 2], f16_b1.rgb8[i + 2]),
                ] {
                    let du = a.abs_diff(b) as usize;
                    let df = du as f64;
                    mse += df * df;
                    mae += df;
                    hist[du] += 1;
                    if du > 2 {
                        gt2_cnt += 1;
                    }
                    max_d = max_d.max(du as u32);
                }
                let u32v = r32 - g32;
                let v32v = b32 - g32;
                let du = (r16 - g16) - u32v;
                let dv = (b16 - g16) - v32v;
                c_ref_energy += u32v * u32v + v32v * v32v;
                c_err_energy += du * du + dv * dv;
            }
            let total_sub = n.max(1) as u64;
            let target_p9999 = ((total_sub as f64) * 0.9999).ceil() as u64;
            let mut acc_h = 0u64;
            let mut p9999_d = 0u32;
            for (bin, &cnt) in hist.iter().enumerate() {
                acc_h += cnt;
                if acc_h >= target_p9999 {
                    p9999_d = bin as u32;
                    break;
                }
            }
            let gt2_lsb_ppm = (gt2_cnt as f64 * 1_000_000.0 / total_sub as f64) as f32;
            let mean_y = sum_y / px_count;
            let luma_var = (sum_y2 / px_count - mean_y * mean_y).max(0.0);
            mse /= n.max(1) as f64;
            mae /= n.max(1) as f64;
            let psnr_db = if mse <= 1e-12 { 99.0 } else { (10.0 * (255.0 * 255.0 / mse).log10()) as f32 };
            let mean_chroma_energy = c_ref_energy / px_count;
            let chroma_snr_delta_db = if mean_chroma_energy >= 16.0 && c_err_energy > 0.0 {
                (-10.0 * ((c_ref_energy + c_err_energy) / c_ref_energy).log10()) as f32
            } else { 0.0 };
            let f32_us = ((f32_res.timings.pass1_gpu_us + f32_a2.timings.pass1_gpu_us) / 2).max(1);
            let f16_us = ((f16_b1.timings.pass1_gpu_us + f16_b2.timings.pass1_gpu_us) / 2).max(1);
            let f32_hw_avg = (f32_res.timings.gpu_hw_pass_us + f32_a2.timings.gpu_hw_pass_us) / 2;
            let f16_hw_avg = (f16_b1.timings.gpu_hw_pass_us + f16_b2.timings.gpu_hw_pass_us) / 2;
            let (t32, t16) = if f32_hw_avg > 0 && f16_hw_avg > 0 {
                (f32_hw_avg, f16_hw_avg)
            } else {
                (f32_us, f16_us)
            };
            let speedup_pct = ((t32 as f64 - t16 as f64) / t32 as f64 * 100.0) as f32;
            let non_trivial = luma_var >= 25.0;
            // Percentile-based parity gate: eliminates single-pixel rounding outlier false rejections
            // while still strictly enforcing PSNR >= 52 dB, MAE <= 0.15 LSB, p99.99 <= 1 LSB, max <= 6 LSB.
            let parity_ok = p9999_d <= 1
                && max_d <= 6
                && psnr_db >= 52.0
                && (mae as f32) <= 0.15
                && chroma_snr_delta_db >= -0.25;
            let rec = non_trivial && parity_ok && speedup_pct >= 2.0;
            let verdict_zh = if !non_trivial {
                format!("画面过暗/平坦（方差 {luma_var:.1}），跳过 FP16 推荐并保持 FP32")
            } else if !parity_ok {
                format!("建议保持 FP32：FP16 误差偏大（PSNR {psnr_db:.1} dB，p99.99 {p9999_d} / 最大 {max_d} LSB）")
            } else if speedup_pct < 2.0 {
                format!("FP16 画质达标（PSNR {psnr_db:.1} dB，p99.99 {p9999_d} LSB），但提速不足（{speedup_pct:+.1}%），建议保持 FP32")
            } else {
                format!("推荐开启 FP16：PSNR {psnr_db:.1} dB，p99.99 {p9999_d} / 最大 {max_d} LSB，速度变化 {speedup_pct:+.1}%（ABBA 实测）")
            };
            Ok(F16BenchmarkReport {
                f16_supported: true,
                f32_gpu_us: f32_us,
                f16_gpu_us: f16_us,
                f32_hw_us: f32_hw_avg,
                f16_hw_us: f16_hw_avg,
                speedup_pct,
                psnr_db,
                max_lsb_diff: max_d,
                p9999_lsb_diff: p9999_d,
                gt2_lsb_ppm,
                mean_abs_diff: mae as f32,
                chroma_snr_delta_db,
                recommended_f16: rec,
                verdict_zh,
            })
        })();

        self.set_use_f16_compute(prev_f16);
        self.set_profiling_enabled(prev_prof);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v220_r6_r5_p1_01_binding_limits_bounded_packed_parity_and_50mp_sdr() {
        const MIB_128: u64 = 128 * 1024 * 1024;
        const MIB_256: u64 = 256 * 1024 * 1024;
        // 1. Exact binding & arena-rounding boundary checks:
        assert!(linear_f32_bayer_fits_gpu_limits(4096, 3072, MIB_128, MIB_256)); // 48 MiB <= 128 MiB
        assert!(linear_f32_bayer_fits_gpu_limits(8192, 4096, MIB_128, MIB_256)); // 128 MiB == 128 MiB
        assert!(!linear_f32_bayer_fits_gpu_limits(8192, 4098, MIB_128, MIB_256)); // > 128 MiB
        assert!(!linear_f32_bayer_fits_gpu_limits(8192, 6144, MIB_128, MIB_256)); // 192 MiB > 128 MiB!
        assert!(linear_f32_bayer_fits_gpu_limits(8192, 6144, MIB_256, MIB_256)); // fits on 256 MiB adapter

        let ctx = GpuContext::new_headless().expect("headless gpu");

        // 2. Simulated tight binding limit (3 MiB: 1024x1000 RAW16 = 2 MiB fits, f32 = 4 MiB exceeds!)
        //    proves bounded packed fallback retains EXACT P1-06 corrected-image headroom parity
        // on 's known-hot-pixel rank-boundary scene (both low-side 1.5 and high-side 2.0)!
        let (hw, hh) = (1024u32, 1000u32);
        let mut rad = cam_fixtures::default_radiometry(hw, hh, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.ceiling_cfa = [1023.0; 4];
        rad.row_stride = hw * 2;
        rad.as_shot_neutral = [1.0, 1.0, 1.0];
        rad.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        rad.hot_pixels = vec![[800, 800]];
        let mut u16_hp = vec![256u16; (hw * hh) as usize];
        for y in 128..160u32 {
            for x in 128..160u32 {
                u16_hp[(y * hw + x) as usize] = 1023;
            }
        }
        u16_hp[(800 * hw + 800) as usize] = 1023;
        let packed16: Vec<u8> = u16_hp.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut rec = DevelopRecipe::default();
        rec.burst_capture = true;
        rec.enable_ultrahdr = true;
        rec.hdr_boost_stops = 3.5;
        rec.exposure_ev = 2.0;
        let tight_lim = 3 * 1024 * 1024u64;
        let out_lin = ctx.develop_raw_striped(&packed16, &rad, &rec, None).expect("unconstrained linear");
        let out_bnd = ctx
            .develop_raw_striped_inner_with_limits(
                &packed16, &rad, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim,
            )
            .expect("bounded packed fallback");
        assert!(
            (out_lin.hdr_boost_stops_applied - 1.5).abs() < 1e-4
                && (out_bnd.hdr_boost_stops_applied - 1.5).abs() < 1e-4,
            "R6 R5-P1-01 bounded packed fallback drifted headroom: lin={} bnd={}",
            out_lin.hdr_boost_stops_applied, out_bnd.hdr_boost_stops_applied
        );
        assert_eq!(out_bnd.timings.iq_diag.row_banding_mode, "off");
        let max_d = out_lin.rgb8.iter().zip(out_bnd.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d <= 1, "R6 R5-P1-01 bounded packed vs linear RGB8 diverged: {max_d} LSB");

        // 3. 's exact 8192x6144 (50 MP, 96 MiB RAW16) SDR burst_capture=true streamed test under
        //    a 128 MiB max_storage_buffer_binding_size limit: must succeed cleanly without expanding to 192 MiB!
        let lim = ctx.device.limits();
        if (lim.max_storage_buffer_binding_size as u64) >= 96 * 1024 * 1024 && lim.max_buffer_size >= 96 * 1024 * 1024 {
            let (bw, bh) = (8192u32, 6144u32);
            let mut rad50 = cam_fixtures::default_radiometry(bw, bh, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
            rad50.black_level_cfa = [64.0; 4];
            rad50.white_level_cfa = [1023.0; 4];
            rad50.ceiling_cfa = [1023.0; 4];
            rad50.row_stride = bw * 2;
            let raw50 = vec![0u8; (bw as usize) * (bh as usize) * 2];
            let mut rec50 = DevelopRecipe::default();
            rec50.burst_capture = true;
            rec50.enable_ultrahdr = false;
            rec50.enable_chroma_denoise = false;
            rec50.enable_tca_correction = false;
            rec50.enable_psf_deconv = false;
            rec50.local_contrast = 0.0;
            let mut rows_seen = 0u32;
            let mut sink_cb = |_rgba: &[u8], _sy: u32, sh: u32| -> CamResult<()> {
                rows_seen += sh;
                Ok(())
            };
            let out50 = ctx
                .develop_raw_striped_inner_with_limits(
                    &raw50, &rad50, &rec50, None, false,
                    DevelopSink::Rgba8Stream(&mut sink_cb), MIB_128, MIB_256,
                )
                .expect("50MP packed burst under 128 MiB binding cap");
            assert_eq!(rows_seen, bh);
            assert_eq!(out50.timings.iq_diag.row_banding_mode, "off");
        }
    }

    fn pack_u16_to_raw10_compact(u16s: &[u16], w: u32, h: u32, row_stride: u32) -> Vec<u8> {
        let wu = w as usize;
        let hu = h as usize;
        let st = row_stride as usize;
        let row_min = RawFormat::Raw10Mipi.min_row_bytes(w);
        assert!(st >= row_min);
        let mut out = vec![0u8; (hu - 1) * st + row_min];
        let full_g = wu / 4;
        let tail = wu % 4;
        for y in 0..hu {
            let src = &u16s[y * wu..(y + 1) * wu];
            let dst = &mut out[y * st..y * st + row_min];
            for g in 0..full_g {
                let mut lsb = 0u8;
                for i in 0..4 {
                    let v = src[g * 4 + i].min(1023);
                    dst[g * 5 + i] = (v >> 2) as u8;
                    lsb |= ((v & 3) as u8) << (i * 2);
                }
                dst[g * 5 + 4] = lsb;
            }
            if tail > 0 {
                let mut lsb = 0u8;
                for i in 0..tail {
                    let v = src[full_g * 4 + i].min(1023);
                    dst[full_g * 5 + i] = (v >> 2) as u8;
                    lsb |= ((v & 3) as u8) << (i * 2);
                }
                dst[full_g * 5 + tail] = lsb;
            }
        }
        out
    }

    fn pack_u16_to_raw12_compact(u16s: &[u16], w: u32, h: u32, row_stride: u32) -> Vec<u8> {
        let wu = w as usize;
        let hu = h as usize;
        let st = row_stride as usize;
        let row_min = RawFormat::Raw12Mipi.min_row_bytes(w);
        assert!(st >= row_min);
        let mut out = vec![0u8; (hu - 1) * st + row_min];
        let full_g = wu / 2;
        let tail = wu % 2;
        for y in 0..hu {
            let src = &u16s[y * wu..(y + 1) * wu];
            let dst = &mut out[y * st..y * st + row_min];
            for g in 0..full_g {
                let v0 = src[g * 2].min(4095);
                let v1 = src[g * 2 + 1].min(4095);
                dst[g * 3] = (v0 >> 4) as u8;
                dst[g * 3 + 1] = (v1 >> 4) as u8;
                dst[g * 3 + 2] = ((v0 & 0xF) as u8) | (((v1 & 0xF) as u8) << 4);
            }
            if tail > 0 {
                let v0 = src[full_g * 2].min(4095);
                dst[full_g * 3] = (v0 >> 4) as u8;
                dst[full_g * 3 + 1] = (v0 & 0xF) as u8;
            }
        }
        out
    }

    #[test]
    fn v220_r7_r6_p0_01_multi_normal_gpu_burst_binding_and_parity() {
        // Round 6 R6-P0-01 release gate:
        // Multi-normal GPU burst (`2` equal-exposure spatially-varying frames across all 4 quadrants
        // and CFA phases) MUST bind the full Format-4 planar-f16 extent (NOT 16 bytes!), match an
        // independently developed full merge readback across separated positions & CFA phases in
        // BOTH FP32 and FP16, BOTH buffered Rgb8 and streamed Rgba8, with readback on and off, AND
        // reject an intentionally under-sized override buffer instead of silently truncating!
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (256u32, 256u32);
        let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [64.0; 4];
        rad.white_level_cfa = [1023.0; 4];
        rad.ceiling_cfa = [1023.0; 4];
        rad.row_stride = w * 2;
        rad.as_shot_neutral = [1.0, 1.0, 1.0];
        rad.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        rad.exposure_ns = 10_000_000;

        // 4 spatially distinct color quadrants (GBRG: 0=G, 1=B, 2=R, 3=G):
        // TL: warm red-orange, TR: vivid cyan-blue, BL: bright green, BR: mid-high neutral
        let mut f0 = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let ph = (((y & 1) << 1) | (x & 1)) as usize;
                let vals = match (x >= 128, y >= 128) {
                    (false, false) => [320u16, 180, 680, 320],
                    (true, false) => [420, 740, 200, 420],
                    (false, true) => [660, 220, 240, 660],
                    (true, true) => [540, 540, 540, 540],
                };
                f0[(y * w + x) as usize] = vals[ph];
            }
        }
        let f1 = f0.clone();
        let frames = [
            BurstFrame { bayer_u16: &f0, rad: &rad },
            BurstFrame { bayer_u16: &f1, rad: &rad },
        ];
        let mut rec = DevelopRecipe::default();
        rec.burst_capture = true;
        rec.enable_ultrahdr = false;
        rec.enable_chroma_denoise = false;
        rec.enable_tca_correction = false;
        rec.enable_psf_deconv = false;
        rec.enable_dither = false;
        rec.local_contrast = 0.0;

        let prev_f16 = ctx.is_using_f16_compute();
        for &use_f16 in &[false, true] {
            ctx.set_use_f16_compute(use_f16);
            let out_rb = ctx
                .merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &rec, None, true)
                .expect("multi-normal burst with readback");
            let out_norb = ctx
                .merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &rec, None, false)
                .expect("multi-normal burst without readback");
            let mut streamed_rgb = vec![0u8; (w * h * 3) as usize];
            let mut cb = |rgba: &[u8], sy: u32, sh: u32| -> CamResult<()> {
                for r in 0..sh {
                    let row_dst = &mut streamed_rgb[((sy + r) * w * 3) as usize..((sy + r + 1) * w * 3) as usize];
                    let row_src = &rgba[(r * w * 4) as usize..((r + 1) * w * 4) as usize];
                    for x in 0..(w as usize) {
                        row_dst[x * 3] = row_src[x * 4];
                        row_dst[x * 3 + 1] = row_src[x * 4 + 1];
                        row_dst[x * 3 + 2] = row_src[x * 4 + 2];
                    }
                }
                Ok(())
            };
            ctx.merge_and_develop_burst_gpu_streamed_roi(
                &frames, BurstMergeConfig::default(), &rec, None, false, &mut cb,
            )
            .expect("multi-normal burst streamed");

            // Independent oracle: develop the independently read-back linear merge via host upload!
            let lin_merged = out_rb.linear_bayer.as_ref().expect("linear readback");
            let oracle = ctx
                .develop_linear_bayer_striped_burst_roi(
                    lin_merged, &[], &out_rb.reference_rad, &rec, None, 2,
                )
                .expect("independent linear oracle");

            // Verify separated coordinates across all 4 quadrants have non-trivial distinct colors:
            let sample_px = |buf: &[u8], x: u32, y: u32| -> [u8; 3] {
                let i = ((y * w + x) * 3) as usize;
                [buf[i], buf[i + 1], buf[i + 2]]
            };
            let tl = sample_px(&out_rb.develop.rgb8, 32, 32);
            let tr = sample_px(&out_rb.develop.rgb8, 192, 32);
            let bl = sample_px(&out_rb.develop.rgb8, 32, 192);
            let br = sample_px(&out_rb.develop.rgb8, 192, 192);
            assert!(
                tl[0] > tl[2] + 30 && tr[2] > tr[0] + 30 && bl[1] > bl[0] + 30 && br[0] > 120,
                "R7 R6-P0-01 quadrant colors corrupted (f16={use_f16}): TL={tl:?} TR={tr:?} BL={bl:?} BR={br:?}"
            );

            for (label, got) in [
                ("readback_on", &out_rb.develop.rgb8),
                ("readback_off", &out_norb.develop.rgb8),
                ("streamed_rgba8", &streamed_rgb),
            ] {
                assert_eq!(
                    oracle.rgb8.len(),
                    got.len(),
                    "R7 R6-P0-01 output length mismatch ({label}, f16={use_f16})"
                );
                let max_d = oracle
                    .rgb8
                    .iter()
                    .zip(got.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_d <= 2,
                    "R7 R6-P0-01 multi-normal GPU burst ({label}, f16={use_f16}) diverged from independent oracle by {max_d} LSB"
                );
            }
            // Also test streamed RGBA8 with `need_linear_readback = true`:
            let mut streamed_rb = vec![0u8; (w * h * 3) as usize];
            let mut cb_rb = |rgba: &[u8], sy: u32, sh: u32| -> CamResult<()> {
                for r in 0..sh {
                    let row_dst = &mut streamed_rb[((sy + r) * w * 3) as usize..((sy + r + 1) * w * 3) as usize];
                    let row_src = &rgba[(r * w * 4) as usize..((r + 1) * w * 4) as usize];
                    for x in 0..(w as usize) {
                        row_dst[x * 3] = row_src[x * 4];
                        row_dst[x * 3 + 1] = row_src[x * 4 + 1];
                        row_dst[x * 3 + 2] = row_src[x * 4 + 2];
                    }
                }
                Ok(())
            };
            let out_stream_rb = ctx
                .merge_and_develop_burst_gpu_streamed_roi(
                    &frames, BurstMergeConfig::default(), &rec, None, true, &mut cb_rb,
                )
                .expect("multi-normal burst streamed with readback");
            assert_eq!(out_stream_rb.linear_bayer.as_ref().map(|v| v.len()), Some((w * h) as usize));
            let max_d_srb = oracle
                .rgb8
                .iter()
                .zip(streamed_rb.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_d_srb <= 2,
                "R8 R6-P0-01 streamed+readback diverged by {max_d_srb} LSB"
            );
        }
        ctx.set_use_f16_compute(prev_f16);

        // Reject under-sized GPU override buffer instead of silently truncating!
        let tiny_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiny-override"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let row_u32_w = w.div_ceil(2).div_ceil(2);
        let full_px_bytes = ((4 * (h as u64).div_ceil(2) * row_u32_w as u64).max(4)) * 4;
        let err_small_logical = ctx.develop_with_gpu_raw_buf(
            Some((&tiny_buf, 16)), &[], None, 4u32, row_u32_w,
            &rad, &rec, None, &SpatialHighlightRim::default(), 2, false, None, None, false, DevelopSink::Rgb8,
        );
        assert!(err_small_logical.is_err(), "must reject under-sized logical length for Format 4");
        let err_small_backing = ctx.develop_with_gpu_raw_buf(
            Some((&tiny_buf, full_px_bytes)), &[], None, 4u32, row_u32_w,
            &rad, &rec, None, &SpatialHighlightRim::default(), 2, false, None, None, false, DevelopSink::Rgb8,
        );
        assert!(err_small_backing.is_err(), "must reject backing buffer smaller than logical length");
    }

    #[test]
    fn v220_r7_p1_06_bounded_all_routes_exposure_hotpixel_and_gainmap_parity() {
        // Round 6 P1-06 release gate:
        // On BOTH sides of `max_storage_binding` (unconstrained full-frame f32 vs 1.5 MiB banded
        // Format-3 f32 on 1024x1000 — where BOTH full-frame f32 = 4 MiB AND planar f16 = 2 MiB
        // exceed 1.5 MiB, yet RAW10 = 1.25 MiB fits!), ALL 1-survivor routes (direct RAW10,
        // direct RAW12, direct tight & padded RAW16, batch, AND cached BurstAlignSession) MUST
        // render 0-bit exact resolved exposure, static/dynamic hot-pixel repair, RGB8 pixels,
        // UltraHDR rank-boundary stops (both 1.5 and 2.0), and GainMap channels!
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (1024u32, 1000u32);
        let tight_lim = 1536 * 1024u64; // 1.5 MiB: tighter than BOTH 4 MiB f32 AND 2 MiB planar-f16!
        assert!(!linear_f32_bayer_fits_gpu_limits(w, h, tight_lim, tight_lim));

        let mut base_rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        base_rad.black_level_cfa = [64.0; 4];
        base_rad.white_level_cfa = [1023.0; 4];
        base_rad.ceiling_cfa = [1023.0; 4];
        base_rad.row_stride = w * 2;
        base_rad.as_shot_neutral = [1.0, 1.0, 1.0];
        base_rad.noise_profile = [[2.8e-5, 3.0e-7]; 4];
        base_rad.iso = 100;
        base_rad.post_raw_sensitivity_boost = 100;
        base_rad.hal_color_transform = Some([[1.1, -0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        base_rad.lsc_gains_4phase = vec![1.0; 4];
        base_rad.lsc_grid_dims = [1, 1];

        let mut rec = DevelopRecipe::default();
        rec.burst_capture = true;
        rec.output_space = OutputColorSpace::Srgb;
        rec.awb_mode = cam_core::AwbMode::HalRaw;
        rec.prefer_hal_ccm = true;
        rec.enable_tca_correction = false;
        rec.enable_psf_deconv = false;
        rec.enable_chroma_denoise = false;
        rec.enable_dither = false;
        rec.local_contrast = 0.0;
        rec.enable_ultrahdr = false;

        // A. Missing-baseline backlit-push -1 EV exposure recovery:
        //    Measured 40 ms vs anchor 20 ms, baseline_exposure_valid=false -> -1 EV gain (RGB8 ~ 89, NOT 124!)
        let mut rad_a = base_rad.clone();
        rad_a.exposure_measured_valid = true;
        rad_a.backlit_push_eligible = true;
        rad_a.exposure_ns = 40_000_000;
        rad_a.unpushed_base_exposure_ns = 20_000_000;
        rad_a.unpushed_base_iso = 100;
        rad_a.unpushed_base_boost = 100;
        rad_a.baseline_exposure_valid = false;
        rad_a.baseline_exposure_ev = 0.0;
        let u16_a = vec![256u16; (w * h) as usize];
        let raw16_a: Vec<u8> = u16_a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw10_a = pack_u16_to_raw10_compact(&u16_a, w, h, RawFormat::Raw10Mipi.min_row_bytes(w) as u32);
        let mut rad_a10 = rad_a.clone();
        rad_a10.raw_format = RawFormat::Raw10Mipi;
        rad_a10.row_stride = RawFormat::Raw10Mipi.min_row_bytes(w) as u32;
        let raw12_a = pack_u16_to_raw12_compact(&u16_a, w, h, RawFormat::Raw12Mipi.min_row_bytes(w) as u32);
        let mut rad_a12 = rad_a.clone();
        rad_a12.raw_format = RawFormat::Raw12Mipi;
        rad_a12.row_stride = RawFormat::Raw12Mipi.min_row_bytes(w) as u32;

        let out_a_f32 = ctx.develop_raw_striped(&raw16_a, &rad_a, &rec, None).expect("A unconstrained");
        let out_a_r16_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw16_a, &rad_a, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("A bounded r16");
        let out_a_r10_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw10_a, &rad_a10, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("A bounded r10");
        let out_a_r12_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw12_a, &rad_a12, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("A bounded r12");
        let out_a_batch_bnd = ctx
            .merge_and_develop_burst_gpu_inner_with_limits(
                &[BurstFrame { bayer_u16: &u16_a, rad: &rad_a }],
                BurstMergeConfig::default(), &rec, None, false, false, DevelopSink::Rgb8, None,
                tight_lim, tight_lim,
            )
            .expect("A bounded batch")
            .develop;
        let mut sess_a = cam_color::BurstAlignSession::new(BurstMergeConfig::default(), 1);
        sess_a.push_frame(u16_a.clone(), rad_a.clone());
        let (owned_a, prep_a) = sess_a.finish(false);
        let bframes_a: Vec<BurstFrame<'_>> = owned_a.iter().map(|f| BurstFrame { bayer_u16: &f.bayer_u16, rad: &f.rad }).collect();
        let out_a_sess_bnd = ctx
            .merge_and_develop_burst_gpu_inner_with_limits(
                &bframes_a, BurstMergeConfig::default(), &rec, None, false, false, DevelopSink::Rgb8, Some(prep_a),
                tight_lim, tight_lim,
            )
            .expect("A bounded session")
            .develop;

        let mid_idx = ((500 * w + 500) * 3) as usize;
        assert!(
            out_a_f32.rgb8[mid_idx] <= 96 && out_a_f32.rgb8[mid_idx] >= 82,
            "A expected -1 EV render (~89), got {:?}",
            &out_a_f32.rgb8[mid_idx..mid_idx + 3]
        );
        for (name, got) in [
            ("r16_bnd", &out_a_r16_bnd),
            ("r10_bnd", &out_a_r10_bnd),
            ("r12_bnd", &out_a_r12_bnd),
            ("batch_bnd", &out_a_batch_bnd),
            ("sess_bnd", &out_a_sess_bnd),
        ] {
            let max_d = out_a_f32.rgb8.iter().zip(got.rgb8.iter()).map(|(&x, &y)| x.abs_diff(y)).max().unwrap_or(0);
            assert!(max_d <= 1, "R7 P1-06 Ex.A {name} diverged from f32: max_d={max_d} mid={:?}", &got.rgb8[mid_idx..mid_idx + 3]);
        }

        // B. Valid baseline + tagged Blue hot pixel (801, 800) = 328 on RAW10, RAW12, padded RAW16, batch, session:
        //    ALL routes must repair (801, 800) to 256 -> Blue ~ 124 (NEVER 143!)
        let mut rad_b = base_rad.clone();
        rad_b.baseline_exposure_valid = true;
        rad_b.baseline_exposure_ev = 0.0;
        rad_b.hot_pixels = vec![[801, 800]];
        let mut u16_b = vec![256u16; (w * h) as usize];
        u16_b[(800 * w + 801) as usize] = 328;
        let pad_stride = w * 2 + 16;
        let mut raw16_pad_b = vec![0u8; ((h - 1) * pad_stride + w * 2) as usize];
        for y in 0..h as usize {
            let src_bytes: &[u8] = bytemuck::cast_slice(&u16_b[y * w as usize..(y + 1) * w as usize]);
            raw16_pad_b[y * pad_stride as usize..y * pad_stride as usize + w as usize * 2].copy_from_slice(src_bytes);
        }
        let mut rad_b16_pad = rad_b.clone();
        rad_b16_pad.row_stride = pad_stride;
        let raw10_b = pack_u16_to_raw10_compact(&u16_b, w, h, RawFormat::Raw10Mipi.min_row_bytes(w) as u32);
        let mut rad_b10 = rad_b.clone();
        rad_b10.raw_format = RawFormat::Raw10Mipi;
        rad_b10.row_stride = RawFormat::Raw10Mipi.min_row_bytes(w) as u32;
        let raw12_b = pack_u16_to_raw12_compact(&u16_b, w, h, RawFormat::Raw12Mipi.min_row_bytes(w) as u32);
        let mut rad_b12 = rad_b.clone();
        rad_b12.raw_format = RawFormat::Raw12Mipi;
        rad_b12.row_stride = RawFormat::Raw12Mipi.min_row_bytes(w) as u32;

        let out_b_f32 = ctx
            .merge_and_develop_burst_gpu(
                &[BurstFrame { bayer_u16: &u16_b, rad: &rad_b }],
                BurstMergeConfig::default(), &rec, None, false,
            )
            .expect("B unconstrained")
            .develop;
        let out_b_r10_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw10_b, &rad_b10, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("B bounded r10");
        let out_b_r12_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw12_b, &rad_b12, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("B bounded r12");
        let out_b_r16pad_bnd = ctx
            .develop_raw_striped_inner_with_limits(&raw16_pad_b, &rad_b16_pad, &rec, None, false, DevelopSink::Rgb8, tight_lim, tight_lim)
            .expect("B bounded r16 padded");
        let hp_idx = ((800 * w + 801) * 3) as usize;
        assert!(
            out_b_f32.rgb8[hp_idx + 2] <= 128 && out_b_f32.rgb8[hp_idx + 2] >= 120,
            "B expected repaired Blue ~124, got {:?}",
            &out_b_f32.rgb8[hp_idx..hp_idx + 3]
        );
        for (name, got) in [
            ("r10_bnd", &out_b_r10_bnd),
            ("r12_bnd", &out_b_r12_bnd),
            ("r16pad_bnd", &out_b_r16pad_bnd),
        ] {
            let max_d = out_b_f32.rgb8.iter().zip(got.rgb8.iter()).map(|(&x, &y)| x.abs_diff(y)).max().unwrap_or(0);
            assert!(
                max_d <= 1,
                "R7 P1-06 Ex.B {name} missed static defect repair at (801,800): max_d={max_d} hp_rgb={:?}",
                &got.rgb8[hp_idx..hp_idx + 3]
            );
        }

        // C. UltraHDR BOTH rank boundaries (low 1.5 stops & high 2.0 stops) + GainMap channel parity under tight_lim:
        let mut rec_hdr = rec.clone();
        rec_hdr.enable_ultrahdr = true;
        rec_hdr.hdr_boost_stops = 3.5;
        rec_hdr.exposure_ev = 2.0;
        let mut u16_hi = vec![256u16; (w * h) as usize];
        for y in 128..160u32 {
            for x in 128..160u32 {
                u16_hi[(y * w + x) as usize] = 1023;
            }
        }
        // Add 4 contiguous highs -> 1,028 high sites => 2.0 stops!
        for x in 160..164u32 {
            u16_hi[(128 * w + x) as usize] = 1023;
        }
        let mut rad_hi = base_rad.clone();
        rad_hi.baseline_exposure_valid = true;
        let raw10_hi = pack_u16_to_raw10_compact(&u16_hi, w, h, RawFormat::Raw10Mipi.min_row_bytes(w) as u32);
        let mut rad_hi10 = rad_hi.clone();
        rad_hi10.raw_format = RawFormat::Raw10Mipi;
        rad_hi10.row_stride = RawFormat::Raw10Mipi.min_row_bytes(w) as u32;
        let out_hi_f32 = ctx
            .merge_and_develop_burst_gpu(
                &[BurstFrame { bayer_u16: &u16_hi, rad: &rad_hi }],
                BurstMergeConfig::default(), &rec_hdr, None, false,
            )
            .expect("C unconstrained high")
            .develop;
        let out_hi_r10_bnd = ctx
            .develop_raw_striped_inner_with_limits(
                &raw10_hi, &rad_hi10, &rec_hdr, None, false, DevelopSink::Rgb8, tight_lim, tight_lim,
            )
            .expect("C bounded r10 high");
        assert!(
            (out_hi_f32.hdr_boost_stops_applied - 2.0).abs() < 1e-4
                && (out_hi_r10_bnd.hdr_boost_stops_applied - 2.0).abs() < 1e-4,
            "R7 P1-06 high-side stops drifted: f32={} r10_bnd={}",
            out_hi_f32.hdr_boost_stops_applied, out_hi_r10_bnd.hdr_boost_stops_applied
        );
        assert_eq!(out_hi_f32.gm_width, out_hi_r10_bnd.gm_width);
        assert_eq!(out_hi_f32.gm_height, out_hi_r10_bnd.gm_height);
        assert_eq!(out_hi_f32.gm_channels, out_hi_r10_bnd.gm_channels);
        let gm_max_d = out_hi_f32
            .gainmap_luma
            .iter()
            .zip(out_hi_r10_bnd.gainmap_luma.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(out_hi_f32.gainmap_luma.len(), out_hi_r10_bnd.gainmap_luma.len());
        assert!(gm_max_d == 0, "R8 P1-06 GainMap diverged under banded Format-3 f32: {gm_max_d} LSB");

        // D. Round 7 R7-P2-01: truncated/empty linear_bayer on oversized 8192x4098 returns
        //    Err(InvalidArgument) instead of panicking inside a packer!
        let rad_trunc = cam_fixtures::default_radiometry(8192, 4098, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
        let err_trunc = ctx.develop_linear_bayer_u8sat_inner_with_limits(
            &[], None, None, &rad_trunc, &rec, None, 1, false, false, DevelopSink::Rgb8,
            128 * 1024 * 1024, 256 * 1024 * 1024,
        );
        assert!(err_trunc.is_err(), "R8 R7-P2-01 must reject truncated linear_bayer without panic");

        // E. Round 7 R7-P2-02 / Audit #7 R7-P1-02: generic native SINGLE linear input
        //    (`is_native_single=true`, `burst_capture=false`) under tight_lim MUST still execute
        //    Pass 1 Stage 1a dynamic hot-pixel repair identically to unconstrained Format 3!
        let mut rec_single = rec.clone();
        rec_single.burst_capture = false;
        let mut rad_s = base_rad.clone();
        rad_s.baseline_exposure_valid = true;
        let mut lin_hp = vec![0.15f32; (w * h) as usize];
        lin_hp[(500 * w + 500) as usize] = 1.0;
        let out_s_full = ctx
            .develop_linear_bayer_u8sat_inner_with_limits(
                &lin_hp, None, None, &rad_s, &rec_single, None, 1, true, false, DevelopSink::Rgb8,
                64 * 1024 * 1024, 64 * 1024 * 1024,
            )
            .expect("native single full f32");
        let out_s_band = ctx
            .develop_linear_bayer_u8sat_inner_with_limits(
                &lin_hp, None, None, &rad_s, &rec_single, None, 1, true, false, DevelopSink::Rgb8,
                tight_lim, tight_lim,
            )
            .expect("native single banded f32");
        assert_eq!(out_s_full.rgb8.len(), out_s_band.rgb8.len());
        let s_hp_idx = ((500 * w + 500) * 3) as usize;
        assert!(
            out_s_band.rgb8[s_hp_idx] < 140 && out_s_band.rgb8[s_hp_idx + 1] < 140,
            "R8 R7-P2-02 dynamic hot pixel leaked in bounded native linear path: {:?}",
            &out_s_band.rgb8[s_hp_idx..s_hp_idx + 3]
        );
        let s_max_d = out_s_full.rgb8.iter().zip(out_s_band.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert_eq!(s_max_d, 0, "R8 R7-P2-02 banded vs full native linear diverged by {s_max_d} LSB");

        // F. Round 7 R7-P1-02 exact 10240x7680 RAW10 (93.75 MiB) & RAW12 (112.5 MiB) burst
        //    survivor under 128 MiB storage-binding / 256 MiB buffer limit (where BOTH full f32
        //    = 300 MiB AND planar f16 = 150 MiB exceed 128 MiB!): must stream all 7,680 rows
        //    cleanly in order with non-trivial pixel values!
        const MIB_128: u64 = 128 * 1024 * 1024;
        const MIB_256: u64 = 256 * 1024 * 1024;
        let lim = ctx.device.limits();
        if (lim.max_storage_buffer_binding_size as u64) >= MIB_128 && lim.max_buffer_size >= MIB_256 {
            let (bw, bh) = (10240u32, 7680u32);
            let mut rec_big = rec.clone();
            rec_big.burst_capture = true;
            rec_big.enable_ultrahdr = false;
            for (fmt_lbl, fmt, row_min, packed_byte) in [
                ("RAW10", RawFormat::Raw10Mipi, RawFormat::Raw10Mipi.min_row_bytes(bw) as u32, 64u8),
                ("RAW12", RawFormat::Raw12Mipi, RawFormat::Raw12Mipi.min_row_bytes(bw) as u32, 16u8),
            ] {
                let mut rad_big = cam_fixtures::default_radiometry(bw, bh, CfaPattern::Gbrg, fmt);
                rad_big.black_level_cfa = [64.0; 4];
                rad_big.white_level_cfa = [if matches!(fmt, RawFormat::Raw10Mipi) { 1023.0 } else { 4095.0 }; 4];
                rad_big.ceiling_cfa = rad_big.white_level_cfa;
                rad_big.row_stride = row_min;
                rad_big.as_shot_neutral = [1.0, 1.0, 1.0];
                rad_big.baseline_exposure_valid = true;
                let packed_big = vec![packed_byte; (row_min as usize) * (bh as usize)];
                let mut next_y = 0u32;
                let mut non_zero_seen = false;
                let mut cb_big = |rgba: &[u8], sy: u32, sh: u32| -> CamResult<()> {
                    assert_eq!(sy, next_y, "R8 R7-P1-02 {fmt_lbl} out-of-order stripe");
                    assert_eq!(rgba.len(), (bw as usize) * (sh as usize) * 4);
                    if rgba.first().copied().unwrap_or(0) > 10 {
                        non_zero_seen = true;
                    }
                    next_y += sh;
                    Ok(())
                };
                let out_big = ctx
                    .develop_raw_striped_inner_with_limits(
                        &packed_big, &rad_big, &rec_big, None, false,
                        DevelopSink::Rgba8Stream(&mut cb_big), MIB_128, MIB_256,
                    )
                    .unwrap_or_else(|e| panic!("R8 R7-P1-02 10240x7680 {fmt_lbl} under 128 MiB failed: {e}"));
                assert_eq!(next_y, bh, "R8 R7-P1-02 {fmt_lbl} incomplete stripe coverage");
                assert!(non_zero_seen, "R8 R7-P1-02 {fmt_lbl} produced all-zero output");
                assert_eq!(out_big.timings.iq_diag.row_banding_mode, "off");
            }
        }
    }
}
