//! GPU 2x Handheld Super-Resolution (`SR2x`) and flagship `ULTRA` 2D HPM-tiled gather pipeline.

use crate::arena::{
    pack_f32_rows_to_f16_write_only_with_row_max, pack_f32_slice_to_f16_u32,
    pack_u16_band_into_write_only, GpuBufferArena, PyrBindGroups,
};
use crate::context::GpuContext;
use crate::develop::{GpuBurstDevelopOutput, GpuDevelopOutput};
use crate::optics_plan::{
    resolve_hdr_boost_stops, robust_p999_peak_2d, zoom_y_range, OpticsConfig, OpticsPlanStep,
};
use crate::pass2::{apply_wb_override, Pass2Config};
use crate::stripe::{
    run_striped_compute_sink_ybounds, StripeOut, StripePassEncoder,
    STAGE_PASS1, STAGE_PASS2,
};
use bytemuck::{Pod, Zeroable};
use cam_color::{
    adrc_denoise_lift_ev, apply_gr_gb_lsc_balance, compute_ccm_chroma_var_scales,
    estimate_bayer_rim_grid_from_linear_u8, estimate_blind_radial_tca_from_linear,
    is_identity_tca, measure_gr_gb_imbalance_linear, prepare_burst_hdr_base_lazy,
    resolve_ccm_for_recipe, sample_raw_scene_stats_linear,
    solve_awb_from_linear_bayer_with_sat_zoom, BurstFrame, BurstMergeConfig, BurstPrepared,
    SpatialHighlightRim,
};
use cam_core::{CamError, CamResult, DevelopRecipe, OutputColorSpace};
use cam_lut::Lut3D;
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Sr2xUniform {
    pub(crate) in_w: u32,
    pub(crate) in_h: u32,
    pub(crate) out_w: u32,
    pub(crate) out_h: u32,
    pub(crate) out_stripe_y: u32,
    pub(crate) out_stripe_h: u32,
    pub(crate) cfa_pattern: u32,
    pub(crate) n_src: u32,
    pub(crate) lsc_rows: u32,
    pub(crate) lsc_cols: u32,
    pub(crate) shift_cols: u32,
    pub(crate) shift_rows: u32,
    pub(crate) tile_px: u32,
    pub(crate) frame_u32_stride: u32,
    pub(crate) shift_frame_stride: u32,
    pub(crate) has_sat_mask: u32,
    pub(crate) inv_dims: [f32; 4],
    pub(crate) wb_gains: [f32; 4],
    pub(crate) ref_noise_s: [f32; 4],
    pub(crate) ref_noise_o: [f32; 4],
    pub(crate) global_rim: [f32; 4],
    pub(crate) frame_ratios: [[f32; 4]; 3],
    pub(crate) frame_inv_r2: [[f32; 4]; 3],
    pub(crate) src_noise_s: [[f32; 4]; 10],
    pub(crate) src_noise_o: [[f32; 4]; 10],
    pub(crate) src_bl: [[f32; 4]; 10],
    pub(crate) src_inv_span: [[f32; 4]; 10],
    pub(crate) tile_rect: [u32; 4],
    pub(crate) rim_grid: [[f32; 4]; 24],
    pub(crate) band_row_start: [[u32; 4]; 3],
    pub(crate) band_row_count: [[u32; 4]; 3],
    pub(crate) band_byte_offset: [[u32; 4]; 3],
}

/// Computes conservative `[row_start, row_count)` in full sensor coordinates for each source frame
/// needed to service extended output rows `[ext_y0 .. ext_y0 + ext_h)` with 3x3 gather radius `R=1`
/// plus a 1-row floating-point guard margin (`margin = 2`).
fn compute_sr2x_band_windows(
    ext_y0: u32,
    ext_h: u32,
    in_w: u32,
    in_h: u32,
    tile_px: u32,
    valid_sources: &[usize],
    shifts: &[cam_color::TileShiftField],
) -> ([[u32; 4]; 3], [[u32; 4]; 3], [[u32; 4]; 3], u64) {
    let mut row_start = [[0u32; 4]; 3];
    let mut row_count = [[0u32; 4]; 3];
    let mut byte_offset = [[0u32; 4]; 3];
    let mut cursor_bytes = 0u64;
    let a = ext_y0 as f32;
    let b_m1 = ext_y0.saturating_add(ext_h.saturating_sub(1)) as f32;
    let inv_tp = 1.0 / (tile_px.max(1) as f32);
    let h_max_i = (in_h as i64).saturating_sub(1);
    const GUARD_R: i64 = 2; // 3x3 source gather (R=1) + 1 guard row for FMA/rounding

    for (i, &k) in valid_sources.iter().enumerate().take(10) {
        let sf = &shifts[k];
        let rows = sf.rows.max(1);
        let cols = sf.cols.max(1);
        let sr_m1 = (rows - 1) as f32;
        let k_lo = ((0.5 * a - 0.25) * inv_tp - 0.5).clamp(0.0, sr_m1).floor() as usize;
        let k_hi = ((((0.5 * b_m1 - 0.25) * inv_tp - 0.5).clamp(0.0, sr_m1).floor() as usize) + 1)
            .min(rows - 1);
        let mut dy_min = f32::INFINITY;
        let mut dy_max = f32::NEG_INFINITY;
        for ky in k_lo..=k_hi {
            let row_off = ky * cols;
            for kx in 0..cols {
                let dy = sf.shifts.get(row_off + kx).map_or(0.0, |s| s.dy);
                if dy.is_finite() {
                    dy_min = dy_min.min(dy);
                    dy_max = dy_max.max(dy);
                }
            }
        }
        if !dy_min.is_finite() || !dy_max.is_finite() {
            dy_min = 0.0;
            dy_max = 0.0;
        }
        let lo = ((0.5 * a + 0.25 + dy_min).floor() as i64) - GUARD_R;
        let hi = ((0.5 * b_m1 + 0.25 + dy_max).floor() as i64) + GUARD_R;
        let start = lo.clamp(0, h_max_i) as u32;
        let end = (hi.clamp(0, h_max_i) as u32) + 1;
        let cnt = end.saturating_sub(start).max(1);
        let n_px = (in_w as u64).saturating_mul(cnt as u64);
        let frame_band_bytes = n_px.div_ceil(2).saturating_mul(4);
        row_start[i >> 2][i & 3] = start;
        row_count[i >> 2][i & 3] = cnt;
        byte_offset[i >> 2][i & 3] = u32::try_from(cursor_bytes).unwrap_or(u32::MAX);
        cursor_bytes = cursor_bytes.saturating_add(frame_band_bytes);
    }
    (row_start, row_count, byte_offset, cursor_bytes)
}

impl GpuContext {
    pub fn merge_and_develop_sr2x_gpu(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_sr2x_gpu_inner(frames, cfg, recipe, lut, need_linear_readback, false, 2048, None, None)
    }

    pub fn merge_and_develop_sr2x_gpu_with_tile_cap(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        max_tile_w: u32,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_sr2x_gpu_inner(frames, cfg, recipe, lut, need_linear_readback, false, max_tile_w, None, None)
    }

    pub fn merge_and_develop_sr2x_gpu_roi(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_sr2x_gpu_inner(frames, cfg, recipe, lut, need_linear_readback, true, 2048, None, None)
    }

    pub fn merge_and_develop_sr2x_gpu_streamed_roi(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        on_rgba8_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_sr2x_gpu_inner(
            frames, cfg, recipe, lut, need_linear_readback, true, 2048, Some(on_rgba8_stripe), None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn merge_and_develop_sr2x_gpu_streamed_roi_prepared(
        &self,
        frames: &[BurstFrame<'_>],
        prepared: BurstPrepared,
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        on_rgba8_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_sr2x_gpu_inner(
            frames, cfg, recipe, lut, need_linear_readback, true, 2048, Some(on_rgba8_stripe), Some(prepared),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn merge_and_develop_sr2x_gpu_inner(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        crop_zoom_roi: bool,
        max_tile_w: u32,
        on_rgba8_stripe: Option<&mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>>,
        precomputed: Option<BurstPrepared>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        if frames.is_empty() {
            return Err(CamError::InvalidArgument("SR2x requires at least 1 frame".into()));
        }
        let t_total = Instant::now();
        let prof = self.is_profiling_enabled();
        let t_align = Instant::now();
        let mut prepared = match precomputed {
            Some(p) => p,
            None => prepare_burst_hdr_base_lazy(frames, cfg, false),
        };
        let align_cpu_us = t_align.elapsed().as_micros() as u64;
        let in_w = prepared.reference_rad.width;
        let in_h = prepared.reference_rad.height;
        if in_w == 0 || in_h == 0 {
            return Err(CamError::InvalidArgument("SR2x zero image dimensions".into()));
        }
        let out_w = in_w.checked_mul(2).ok_or_else(|| CamError::InvalidArgument("SR2x width overflow".into()))?;
        let out_h = in_h.checked_mul(2).ok_or_else(|| CamError::InvalidArgument("SR2x height overflow".into()))?;
        let out_rgb8_bytes = (out_w as u64).saturating_mul(out_h as u64).saturating_mul(3);
        if out_rgb8_bytes > 512 * 1024 * 1024 {
            return Err(CamError::Gpu(format!("SR2x output {out_w}x{out_h} exceeds 512 MiB RGB8 safety cap")));
        }

        let frame_u32_stride = ((in_w as usize).saturating_mul(in_h as usize)).div_ceil(2).max(1);
        let frame_bytes = (frame_u32_stride as u64).saturating_mul(4);
        let limits = self.device.limits();
        let max_binding = limits.max_storage_buffer_binding_size;
        if frame_bytes > max_binding || frame_bytes > limits.max_buffer_size {
            return Err(CamError::Gpu(format!(
                "SR2x single-frame f16 buffer ({frame_bytes} B) exceeds GPU limit ({max_binding} B)"
            )));
        }

        // Pre-allocate `ref_f16` (and optional `sat_u8` when non-DNG) so `hdr_base -> f16` staging
        // overlaps concurrently with CPU AWB / GrGb / blind TCA / rim / peak stats (-10..14 ms!).
        let ref_words = prepared.hdr_base.len().div_ceil(2);
        let ref_byte_len = (ref_words * 4).max(16) as u64;
        let pre_has_sat = recipe.highlight_recovery && prepared.has_any_sat;
        let sat_padded_len = if pre_has_sat {
            ((prepared.merged_sat.len() + 3) & !3).max(16)
        } else {
            16
        };
        let (pre_ref_f16, pre_sat_buf) = if !need_linear_readback {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            arena.release_merge_buffers();
            arena.raw_buf = None;
            arena.sat_buf = None;
            let rf = GpuBufferArena::ensure_buf(
                &mut arena.sr2x_ref_f16,
                &self.device,
                "sr2x-ref-full-f16",
                ref_byte_len,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let sb = if pre_has_sat && prepared.merged_sat.len() % 4 == 0 && !prepared.merged_sat.is_empty() {
                Some(
                    GpuBufferArena::ensure_buf(
                        &mut arena.sr2x_ref_sat_u8,
                        &self.device,
                        "sr2x-ref-sat-u8",
                        sat_padded_len as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .clone(),
                )
            } else {
                None
            };
            (Some(rf), sb)
        } else {
            (None, None)
        };

        let ((pre_upload_us, pre_ref_row_max), (mut wb_rad, est_cct, gr_gb_imbalance, btca_opt, sr_rim_grid, base_peak)) =
            rayon::join(
                || -> (u64, Vec<f32>) {
                    let Some(ref rf) = pre_ref_f16 else {
                        return (0, Vec::new());
                    };
                    let tu = if prof { Some(Instant::now()) } else { None };
                    let mut rmax = Vec::new();
                    let mut wrote = false;
                    if let Some(nz) = std::num::NonZeroU64::new((ref_words * 4) as u64) {
                        if let Some(mut view) = self.queue.write_buffer_with(rf, 0, nz) {
                            rmax = pack_f32_rows_to_f16_write_only_with_row_max(
                                &prepared.hdr_base,
                                in_w as usize,
                                in_h as usize,
                                view.slice(..),
                            );
                            wrote = true;
                        }
                    }
                    if !wrote && !prepared.hdr_base.is_empty() {
                        let mut scratch = Vec::new();
                        pack_f32_slice_to_f16_u32(&prepared.hdr_base, &mut scratch);
                        self.queue.write_buffer(rf, 0, bytemuck::cast_slice(&scratch));
                        rmax = prepared
                            .hdr_base
                            .chunks(in_w as usize)
                            .map(|row| row.iter().copied().fold(0.0f32, f32::max))
                            .collect();
                    }
                    if let Some(ref sb) = pre_sat_buf {
                        self.queue.write_buffer(sb, 0, &prepared.merged_sat);
                    }
                    (tu.map_or(0, |t| t.elapsed().as_micros() as u64), rmax)
                },
                || {
                    let (wb_rad, est_cct) = apply_wb_override(&prepared.reference_rad, recipe, |r| {
                        solve_awb_from_linear_bayer_with_sat_zoom(
                            &prepared.hdr_base,
                            Some(&prepared.merged_sat),
                            r,
                            recipe.awb_mode,
                            recipe.digital_zoom,
                        )
                        .estimated_cct_k
                    });
                    let do_blind_tca = recipe.enable_tca_correction
                        && is_identity_tca(wb_rad.tca_red_poly)
                        && is_identity_tca(wb_rad.tca_blue_poly)
                        && in_w >= 256
                        && in_h >= 256;
                    let do_rim = recipe.highlight_recovery && prepared.has_any_sat;
                    let (gr_gb_imbalance, (btca_opt, sr_rim_grid)) = rayon::join(
                        || measure_gr_gb_imbalance_linear(&prepared.hdr_base, in_w, in_h, wb_rad.cfa_pattern),
                        || {
                            rayon::join(
                                || {
                                    if do_blind_tca {
                                        estimate_blind_radial_tca_from_linear(&prepared.hdr_base, &wb_rad)
                                    } else {
                                        None
                                    }
                                },
                                || {
                                    if do_rim {
                                        estimate_bayer_rim_grid_from_linear_u8(
                                            &prepared.hdr_base,
                                            &prepared.merged_sat,
                                            &wb_rad,
                                        )
                                    } else {
                                        SpatialHighlightRim::default()
                                    }
                                },
                            )
                        },
                    );
                    let base_peak = robust_p999_peak_2d(&prepared.hdr_base, in_w, in_h);
                    (wb_rad, est_cct, gr_gb_imbalance, btca_opt, sr_rim_grid, base_peak)
                },
            );
        apply_gr_gb_lsc_balance(&mut wb_rad, gr_gb_imbalance);
        let (mut blind_tca_r, mut blind_tca_b) = (0.0f32, 0.0f32);
        if let Some(btca) = btca_opt {
            wb_rad.tca_red_poly = btca.red_poly;
            wb_rad.tca_blue_poly = btca.blue_poly;
            prepared.reference_rad.tca_red_poly = btca.red_poly;
            prepared.reference_rad.tca_blue_poly = btca.blue_poly;
            blind_tca_r = btca.red_corner_px * 2.0;
            blind_tca_b = btca.blue_corner_px * 2.0;
        }
        let sr_rim_packed = sr_rim_grid.pack_vec4();
        let mut sr_rad = wb_rad;
        sr_rad.width = out_w;
        sr_rad.height = out_h;
        // Scale Camera2 intrinsics and valid active_crop 2x for SR2x resolution while keeping
        // original-resolution metadata untouched on `prepared.reference_rad` (for DNG & stats).
        if let Some(intr) = sr_rad.lens_intrinsic {
            sr_rad.lens_intrinsic = Some([
                intr[0] * 2.0,
                intr[1] * 2.0,
                intr[2] * 2.0,
                intr[3] * 2.0,
                intr[4] * 2.0,
            ]);
        }
        let ac = sr_rad.active_crop;
        if ac[2] > ac[0] && ac[3] > ac[1] && ac[2] <= in_h && ac[3] <= in_w {
            sr_rad.active_crop = [ac[0] * 2, ac[1] * 2, ac[2] * 2, ac[3] * 2];
        }

        let mut sr2x_dng_merge_us = 0u64;
        let mut gpu_upload_us = pre_upload_us;
        let mut extra_wait_us = 0u64;
        let mut extra_copy_us = 0u64;
        let linear_bayer = if need_linear_readback {
            if frames.len() == 1 || prepared.normal_indices.is_empty() || in_w < 16 || in_h < 16 {
                let mut v = prepared.hdr_base.clone();
                for x in &mut v { if *x < 0.0 { *x = 0.0; } }
                Some(v)
            } else {
                let tm = Instant::now();
                let (final_buf, px_bytes, _, mu_up, mut merge_ts_inflight) =
                    self.run_gpu_merge_steps(&prepared, frames, cfg, prof, recipe.ultra_quality)?;
                gpu_upload_us += mu_up;
                let sr2x_cpu_merge_us = (tm.elapsed().as_micros() as u64).saturating_sub(mu_up);
                let read_res = self.readback_merge_f32(&final_buf, px_bytes, in_w, in_h, prof);
                let mut merge_hw_opt = None;
                if let Some((mut ts, n_pairs, last_sub)) = merge_ts_inflight.take() {
                    if read_res.is_ok()
                        && n_pairs > 0
                        && self.device.poll(wgpu::PollType::Wait { submission_index: last_sub, timeout: None }).is_ok()
                    {
                        let stages = [crate::stripe::STAGE_PASS1; crate::stripe::MAX_TS_PAIRS];
                        merge_hw_opt = Some(ts.read_stages_us_after_poll(n_pairs, &stages).pass1_us);
                    } else {
                        ts.rb.mark_poisoned();
                    }
                    if !ts.rb.is_poisoned() {
                        self.arena.lock().unwrap_or_else(|e| e.into_inner()).merge_ts = Some(ts);
                    }
                }
                sr2x_dng_merge_us = merge_hw_opt.unwrap_or(sr2x_cpu_merge_us);
                let (v, wus, cus) = read_res?;
                extra_wait_us += wus;
                extra_copy_us += cus;
                Some(v)
            }
        } else {
            None
        };

        if need_linear_readback {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            arena.release_merge_buffers();
            arena.raw_buf = None;
            arena.sat_buf = None;
        }

        let normal_ratios: Vec<f64> = prepared.norm_frames.iter().map(|x| x.2).collect();
        let expected_in_px = (in_w as usize).checked_mul(in_h as usize);
        let normal_valid: Vec<usize> = prepared
            .normal_indices
            .iter()
            .copied()
            .filter(|&k| k < frames.len() && Some(frames[k].bayer_u16.len()) == expected_in_px)
            .collect();
        let short_valid: Vec<usize> = if recipe.ultra_quality {
            prepared
                .short_indices
                .iter()
                .copied()
                .filter(|&k| k < frames.len() && Some(frames[k].bayer_u16.len()) == expected_in_px)
                .collect()
        } else {
            Vec::new()
        };
        let short_keep = short_valid.len().min(10);
        let normal_keep = normal_valid.len().min(10usize.saturating_sub(short_keep));
        let mut valid_sources: Vec<usize> = Vec::with_capacity(normal_keep + short_keep);
        valid_sources.extend_from_slice(&normal_valid[..normal_keep]);
        valid_sources.extend_from_slice(&short_valid[..short_keep]);
        let n_src = valid_sources.len();
        let normal_frames_merged = (1 + normal_keep) as u32;
        let ccm_for_q = resolve_ccm_for_recipe(&sr_rad, recipe, recipe.output_space).display_ccm_p3;
        let raw_stats = if sr_rad.has_vf_quantiles()
            || !sr_rad.face_rois.is_empty()
            || cam_lut::is_film_halation_active(recipe, lut)
        {
            let mut q_rad = sr_rad.clone();
            q_rad.width = in_w;
            q_rad.height = in_h;
            Some(sample_raw_scene_stats_linear(
                &prepared.hdr_base, &q_rad, ccm_for_q,
                2.0_f32.powf(recipe.exposure_ev + sr_rad.wysiwyg_baseline_ev()), recipe.digital_zoom,
                OutputColorSpace::DisplayP3,
            ))
        } else {
            None
        };
        // Shared rendering-domain exposure scale matching Pass 2 (`recipe.exposure_ev + wysiwyg_baseline_ev`).
        let ev_scale = 2.0_f32.powf(recipe.exposure_ev + sr_rad.wysiwyg_baseline_ev());
        let resolved_stops = resolve_hdr_boost_stops(
            recipe, base_peak, prepared.short_frames_contributed, ev_scale,
        );
        let mut dyn_sr_recipe;
        let sr_recipe = if (resolved_stops - recipe.hdr_boost_stops).abs() > 1e-4 {
            dyn_sr_recipe = recipe.clone();
            dyn_sr_recipe.hdr_boost_stops = resolved_stops;
            &dyn_sr_recipe
        } else {
            recipe
        };
        let p2 = Pass2Config::build(out_w, out_h, &sr_rad, sr_recipe, lut, raw_stats.as_ref(), normal_frames_merged, true);
        let mono_active = p2.mono_active;
        let ccm_scales = compute_ccm_chroma_var_scales(p2.ccm, p2.lw_out);
        let t_plan0 = if prof { Some(Instant::now()) } else { None };
        let opt = OpticsConfig::build_full_with_ccm_scales(
            out_w, out_h, &sr_rad, recipe, normal_frames_merged, true,
            adrc_denoise_lift_ev(p2.adrc_fit), ccm_scales, max_tile_w, mono_active,
            p2.adrc_fit.shadow_jac, p2.adrc_fit.shadow_knee_y,
            (!p2.synced_y_grid.is_empty()).then_some(p2.synced_y_grid.as_slice()),
            false,
        );
        let plan_cpu_us = std::cell::Cell::new(t_plan0.map_or(0, |t| t.elapsed().as_micros() as u64));
        let max_io_lim = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let sr_inter_bytes = (opt.stripe_px as u64).saturating_mul(8);
        let sr_pyr_bytes = (opt.pyr_max_px as u64).saturating_mul(8);
        let sr_sdr_bytes = (opt.sdr_max_px as u64).saturating_mul(4);
        if sr_inter_bytes > max_io_lim || sr_pyr_bytes > max_io_lim || sr_sdr_bytes > max_io_lim {
            return Err(CamError::Gpu(format!(
                "SR2x stripe I/O buffer exceeds GPU limit {max_io_lim} B (inter={sr_inter_bytes}, pyr={sr_pyr_bytes}, sdr={sr_sdr_bytes})"
            )));
        }
        let lsc_slice = if sr_rad.has_valid_lsc() { sr_rad.lsc_gains_4phase.as_slice() } else { &[1.0f32; 4] };
        let (lsc_rows, lsc_cols) = if sr_rad.has_valid_lsc() {
            (sr_rad.lsc_grid_dims[0] as u32, sr_rad.lsc_grid_dims[1] as u32)
        } else {
            (1, 1)
        };
        let inv_dims = [
            lsc_cols.saturating_sub(1) as f32 / in_w.saturating_sub(1).max(1) as f32,
            lsc_rows.saturating_sub(1) as f32 / in_h.saturating_sub(1).max(1) as f32,
            lsc_cols.saturating_sub(1) as f32,
            lsc_rows.saturating_sub(1) as f32,
        ];
        let np = prepared.reference_rad.effective_noise_profile();
        let ref_ns = [np[0][0] as f32, np[1][0] as f32, np[2][0] as f32, np[3][0] as f32];
        let ref_no = [np[0][1] as f32, np[1][1] as f32, np[2][1] as f32, np[3][1] as f32];

        let shift_cols = valid_sources.first().map(|&k| prepared.shifts[k].cols as u32).unwrap_or(1).max(1);
        let shift_rows = valid_sources.first().map(|&k| prepared.shifts[k].rows as u32).unwrap_or(1).max(1);
        let tile_px = valid_sources.first().map(|&k| prepared.shifts[k].tile_px as u32).unwrap_or(64).max(1);
        let shift_frame_stride = valid_sources
            .iter()
            .map(|&k| prepared.shifts[k].shifts.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let y_roi = if crop_zoom_roi { zoom_y_range(out_h, sr_recipe.digital_zoom) } else { None };
        let (y_start_plan, y_end_plan) = match y_roi {
            Some((ys, ye)) => {
                let s = (ys & !3).min(out_h);
                let e = ((ye.saturating_add(3)) & !3).min(out_h);
                if s < e { (s, e) } else { (0, out_h) }
            }
            None => (0, out_h),
        };
        let mut max_band_src_bytes = 16u64;
        if n_src > 0 {
            let mut sy_p = y_start_plan;
            while sy_p < y_end_plan {
                let sh_p = (y_end_plan - sy_p).min(opt.stripe_core_max_h);
                let (ext_y0_p, ext_y1_p) = opt.stripe_y_bounds(out_w, out_h, sy_p, sh_p);
                let (_, _, _, b_bytes) = compute_sr2x_band_windows(
                    ext_y0_p, ext_y1_p - ext_y0_p, in_w, in_h, tile_px, &valid_sources, &prepared.shifts,
                );
                max_band_src_bytes = max_band_src_bytes.max(b_bytes);
                sy_p += sh_p;
            }
            if max_band_src_bytes > max_binding || max_band_src_bytes > limits.max_buffer_size || max_band_src_bytes > u32::MAX as u64 {
                return Err(CamError::Gpu(format!(
                    "SR2x streaming source band ({max_band_src_bytes} B) exceeds GPU limit ({max_binding} B)"
                )));
            }
        }
        let total_shift_bytes = if n_src > 0 {
            ((n_src * shift_frame_stride * 8) as u64).max(16)
        } else {
            16
        };
        let has_sat_mask = u32::from(sr_recipe.highlight_recovery && prepared.has_any_sat);

        let mut frame_ratios = [[1.0f32; 4]; 3];
        let mut frame_inv_r2 = [[1.0f32; 4]; 3];
        let mut src_noise_s = [[0.0f32; 4]; 10];
        let mut src_noise_o = [[0.0f32; 4]; 10];
        let mut src_bl = [[0.0f32; 4]; 10];
        let mut src_inv_span = [[1.0f32; 4]; 10];

        drop(prepared.norm_frames);
        let (mut io, lsc_buf, ref_f16, _ref_row_max, src_band_bufs, shifts_all_buf, sat_u8_buf, sr_tile_unis, opt_tile_unis, pyr_tile_unis, p2_tile_unis) = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let tu_sr = if prof { Some(Instant::now()) } else { None };
            let lsc_bytes: &[u8] = bytemuck::cast_slice(lsc_slice);
            let lsc_buf = GpuBufferArena::ensure_buf(&mut arena.lsc_buf, &self.device, "lsc-grid", lsc_bytes.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            self.queue.write_buffer(&lsc_buf, 0, lsc_bytes);

            let (ref_f16, ref_row_max) = if let Some(rf) = pre_ref_f16 {
                (rf, pre_ref_row_max)
            } else {
                let rf = GpuBufferArena::ensure_buf(&mut arena.sr2x_ref_f16, &self.device, "sr2x-ref-full-f16", ref_byte_len, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
                let mut rmax = Vec::new();
                let mut wrote = false;
                if let Some(nz) = std::num::NonZeroU64::new((ref_words * 4) as u64) {
                    if let Some(mut view) = self.queue.write_buffer_with(&rf, 0, nz) {
                        rmax = pack_f32_rows_to_f16_write_only_with_row_max(
                            &prepared.hdr_base,
                            in_w as usize,
                            in_h as usize,
                            view.slice(..),
                        );
                        wrote = true;
                    }
                }
                if !wrote && !prepared.hdr_base.is_empty() {
                    let mut scratch = Vec::new();
                    pack_f32_slice_to_f16_u32(&prepared.hdr_base, &mut scratch);
                    self.queue.write_buffer(&rf, 0, bytemuck::cast_slice(&scratch));
                    rmax = prepared
                        .hdr_base
                        .chunks(in_w as usize)
                        .map(|row| row.iter().copied().fold(0.0f32, f32::max))
                        .collect();
                }
                (rf, rmax)
            };
            // Drop 48 MiB `hdr_base` & shrink stale CPU scratch BEFORE allocating src bands & stripe I/O!
            drop(prepared.hdr_base);
            arena.f16_pack_scratch.clear();
            arena.f16_pack_scratch.shrink_to_fit();

            let sat_u8_buf = if has_sat_mask != 0 {
                if let Some(sb) = pre_sat_buf {
                    sb
                } else {
                    let sb = GpuBufferArena::ensure_buf(
                        &mut arena.sr2x_ref_sat_u8, &self.device, "sr2x-ref-sat-u8",
                        sat_padded_len as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    ).clone();
                    if prepared.merged_sat.len() % 4 == 0 && !prepared.merged_sat.is_empty() {
                        self.queue.write_buffer(&sb, 0, &prepared.merged_sat);
                    } else {
                        arena.sat_u8_scratch.clear();
                        arena.sat_u8_scratch.extend_from_slice(&prepared.merged_sat);
                        arena.sat_u8_scratch.resize(sat_padded_len, 0);
                        self.queue.write_buffer(&sb, 0, &arena.sat_u8_scratch);
                    }
                    sb
                }
            } else {
                arena.sr2x_dummy_sat.clone()
            };
            // Drop 12 MiB `merged_sat` immediately BEFORE allocating src bands & stripe I/O!
            drop(prepared.merged_sat);

            let (src_band_bufs, shifts_all_buf) = if n_src > 0 {
                let sb0 = GpuBufferArena::ensure_buf(
                    &mut arena.sr2x_src_band[0], &self.device, "sr2x-src-band-0",
                    max_band_src_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ).clone();
                let sb1 = GpuBufferArena::ensure_buf(
                    &mut arena.sr2x_src_band[1], &self.device, "sr2x-src-band-1",
                    max_band_src_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ).clone();
                arena.sr2x_sh_scratch.clear();
                arena.sr2x_sh_scratch.resize(n_src * shift_frame_stride, [0.0f32; 2]);
                for (i, &k) in valid_sources.iter().enumerate() {
                    let sf = &prepared.shifts[k];
                    let dst_base = i * shift_frame_stride;
                    for (j, t) in sf.shifts.iter().enumerate().take(shift_frame_stride) {
                        arena.sr2x_sh_scratch[dst_base + j] = [t.dx, t.dy];
                    }
                    let r = normal_ratios[k].max(1e-4) as f32;
                    let inv_r = 1.0 / r;
                    let inv_r2 = inv_r * inv_r;
                    frame_ratios[i >> 2][i & 3] = 0.93 * inv_r;
                    frame_inv_r2[i >> 2][i & 3] = inv_r2;
                    let frad = frames[k].rad;
                    let knp = frad.effective_noise_profile();
                    src_noise_s[i] = [
                        knp[0][0] as f32 * inv_r,
                        knp[1][0] as f32 * inv_r,
                        knp[2][0] as f32 * inv_r,
                        knp[3][0] as f32 * inv_r,
                    ];
                    src_noise_o[i] = [
                        knp[0][1] as f32 * inv_r2,
                        knp[1][1] as f32 * inv_r2,
                        knp[2][1] as f32 * inv_r2,
                        knp[3][1] as f32 * inv_r2,
                    ];
                    let inv_sp = [0, 1, 2, 3].map(|p| {
                        1.0 / ((frad.white_level_cfa[p] - frad.black_level_cfa[p]).max(1.0) * r)
                    });
                    src_bl[i] = [0, 1, 2, 3].map(|p| -frad.black_level_cfa[p] * inv_sp[p]);
                    src_inv_span[i] = inv_sp;
                }
                let sh_len = (arena.sr2x_sh_scratch.len() * std::mem::size_of::<[f32; 2]>()) as u64;
                let sh_buf = GpuBufferArena::ensure_buf(
                    &mut arena.sr2x_shifts_all, &self.device, "sr2x-shifts-all",
                    sh_len, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ).clone();
                self.queue.write_buffer(&sh_buf, 0, bytemuck::cast_slice(&arena.sr2x_sh_scratch));
                ([sb0, sb1], sh_buf)
            } else {
                ([arena.sr2x_dummy_src.clone(), arena.sr2x_dummy_src.clone()], arena.sr2x_dummy_shifts.clone())
            };
            if let Some(t) = tu_sr { gpu_upload_us += t.elapsed().as_micros() as u64; }

            let io = self.checkout_stripe_io(
                &mut arena, (opt.stripe_px * 8) as u64, (opt.pyr_max_px * 8) as u64,
                (opt.sdr_max_px * 4) as u64, &p2, lut, prof, opt.n_stages > 0,
            );
            let (sr_tu, opt_tu, pyr_tu, p2_tu) = arena.ensure_tile_unis(&self.device, opt.n_tx);
            (io, lsc_buf, ref_f16, ref_row_max, src_band_bufs, shifts_all_buf, sat_u8_buf, sr_tu, opt_tu, pyr_tu, p2_tu)
        };

        let ref_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &ref_f16, offset: 0, size: std::num::NonZeroU64::new(frame_bytes),
        });
        let shift_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &shifts_all_buf, offset: 0, size: std::num::NonZeroU64::new(total_shift_bytes),
        });
        let sat_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &sat_u8_buf, offset: 0, size: std::num::NonZeroU64::new(sat_padded_len as u64),
        });

        let n_tx = opt.n_tx;
        let bg_sr: [Vec<wgpu::BindGroup>; 2] = [0, 1].map(|s| {
            let src_binding_s = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &src_band_bufs[s],
                offset: 0,
                size: std::num::NonZeroU64::new(max_band_src_bytes),
            });
            (0..n_tx)
                .map(|ti| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg-sr2x-fused"),
                        layout: &self.sr2x_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: sr_tile_unis[s][ti].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: ref_binding.clone() },
                            wgpu::BindGroupEntry { binding: 2, resource: src_binding_s.clone() },
                            wgpu::BindGroupEntry { binding: 3, resource: lsc_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: shift_binding.clone() },
                            wgpu::BindGroupEntry { binding: 5, resource: sat_binding.clone() },
                            wgpu::BindGroupEntry { binding: 6, resource: io.inter_a.as_entire_binding() },
                        ],
                    })
                })
                .collect()
        });
        let p2_src = if opt.n_stages % 2 == 1 { &io.inter_b } else { &io.inter_a };
        let bgo_tiles: [Vec<Vec<wgpu::BindGroup>>; 2] = [0, 1].map(|s| {
            (0..n_tx)
                .map(|ti| {
                    (0..opt.n_stages)
                        .map(|si| {
                            let (sb, db) = if si % 2 == 0 { (&io.inter_a, &io.inter_b) } else { (&io.inter_b, &io.inter_a) };
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("bgo-tile-stage"),
                                layout: &self.optics_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: opt_tile_unis[s][ti][si].as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: sb.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: db.as_entire_binding() },
                                ],
                            })
                        })
                        .collect()
                })
                .collect()
        });
        let pyr_tile_bgs: [Vec<Option<PyrBindGroups>>; 2] = [0, 1].map(|s| {
            (0..n_tx)
                .map(|ti| {
                    opt.pyr_stage_idx.map(|pi| {
                        let (sb, db) = if pi % 2 == 0 { (&io.inter_a, &io.inter_b) } else { (&io.inter_b, &io.inter_a) };
                        self.build_pyr_bgs(&pyr_tile_unis[s][ti], sb, db, &io.pyr_orig, &io.pyr_a, &io.pyr_b)
                    })
                })
                .collect()
        });
        let bg2_tiles: [Vec<wgpu::BindGroup>; 2] = [0, 1].map(|s| {
            (0..n_tx)
                .map(|ti| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg2-tile"),
                        layout: &self.pass2_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: p2_tile_unis[s][ti].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: p2_src.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&io.lut_view) },
                            wgpu::BindGroupEntry { binding: 3, resource: io.sdr_bufs[s].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: io.gm_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: io.shaper_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: io.ltm_buf.as_entire_binding() },
                        ],
                    })
                })
                .collect()
        });

        struct TileDispatchPlan {
            ext_w: u32,
            core_w: u32,
            left_halo: u32,
            opt_plan: Vec<OpticsPlanStep>,
        }
        let tile_core_spans: Vec<(u32, u32)> = (0..n_tx)
            .map(|ti| {
                if n_tx == 1 {
                    (0u32, out_w)
                } else {
                    let core_x0 = (ti as u32) * opt.tile_core_w;
                    let core_w = (out_w - core_x0).min(opt.tile_core_w);
                    (core_x0, core_w)
                }
            })
            .collect();

        let mut rgb8 = if on_rgba8_stripe.is_some() {
            Vec::new()
        } else {
            vec![0u8; (out_w as usize) * (out_h as usize) * 3]
        };
        // v2.3.0 A7a: Let ULTRA follow the driver-verified `AUTO` FP16 policy (`sr2x_*_f16.wgsl` keeps
        // all accumulators in `f32` while cutting WGSM 10,468 -> 8,868 B), while keeping `FORCE_F32`
        // (via `is_using_f16_compute()`) and `steep_mono_lut` as absolute FP32 overrides!
        let steep_mono_lut = mono_active && lut.is_some_and(|l| l.max_adjacent_luma_step() > 0.45);
        let force_fp32 = steep_mono_lut;
        let direct_iso_f = if recipe.enable_chroma_denoise && opt.pre_lift_chroma_s >= 0.45 { 1.0 } else { 0.0 };
        let band_upload_us = std::cell::Cell::new(0u64);
        let prepare_band = |sp: &crate::stripe::StripeSpan, slot: usize| -> Vec<TileDispatchPlan> {
            let (band_row_start, band_row_count, band_byte_offset, _) = if n_src > 0 {
                let tu_b = if prof { Some(Instant::now()) } else { None };
                let (rs, rc, mut bo, _) = compute_sr2x_band_windows(
                    sp.ext_y0, sp.ext_h, in_w, in_h, tile_px, &valid_sources, &prepared.shifts,
                );
                // Do NOT host-cull short bands based on RAW `ref_row_max` (color-difference
                // demosaic can overshoot 0.44 -> 0.77, breaking conservative equivalence with the shader's
                // smooth `max(smoothstep(0.18,0.30,r), smoothstep(0.55,0.75,ref_max))` weight!).
                let mut byte_cursor = 0u32;
                let mut jobs: Vec<(usize, u32, u32, usize)> = Vec::with_capacity(n_src);
                for (i, &k) in valid_sources.iter().enumerate() {
                    let cnt = rc[i >> 2][i & 3];
                    bo[i >> 2][i & 3] = byte_cursor;
                    if cnt > 0 {
                        let n_bytes = ((cnt as usize) * (in_w as usize)).div_ceil(2) * 4;
                        jobs.push((k, rs[i >> 2][i & 3], cnt, n_bytes));
                        byte_cursor = byte_cursor.saturating_add(n_bytes as u32);
                    }
                }
                let total_b = byte_cursor as u64;
                if let Some(nz) = std::num::NonZeroU64::new(total_b) {
                    // Zero-copy parallel Rayon fill straight into Vulkan staging view (`-95..125 ms`, `-15 MB` scratch)!
                    if let Some(mut view) = self.queue.write_buffer_with(&src_band_bufs[slot], 0, nz) {
                        let mut rest = view.slice(..);
                        let mut slices: Vec<(usize, u32, u32, wgpu::WriteOnly<'_, [u8]>)> = Vec::with_capacity(jobs.len());
                        for &(k, r0, cnt, nb) in &jobs {
                            let (head, tail) = rest.split_at(nb);
                            slices.push((k, r0, cnt, head));
                            rest = tail;
                        }
                        let hp = &prepared.detected_hot_pixels;
                        slices.into_par_iter().for_each(|(k, r0, cnt, dst_wo)| {
                            pack_u16_band_into_write_only(
                                frames[k].bayer_u16, in_w, in_h, r0, cnt, hp, dst_wo,
                            );
                        });
                    }
                }
                if let Some(t) = tu_b {
                    band_upload_us.set(band_upload_us.get().saturating_add(t.elapsed().as_micros() as u64));
                }
                (rs, rc, bo, total_b)
            } else {
                ([[0u32; 4]; 3], [[0u32; 4]; 3], [[0u32; 4]; 3], 0)
            };
            let mut plans = Vec::with_capacity(n_tx);
            for (ti, &(core_x0, core_w)) in tile_core_spans.iter().enumerate() {
                let (ext_x0, ext_w, left_halo) = opt.tile_x_bounds(out_w, out_h, core_x0, core_w, sp.stripe_y, sp.sh);
                let su = Sr2xUniform {
                    in_w, in_h, out_w, out_h, out_stripe_y: sp.ext_y0, out_stripe_h: sp.ext_h,
                    cfa_pattern: sr_rad.cfa_pattern.as_u32(), n_src: n_src as u32, lsc_rows, lsc_cols,
                    shift_cols, shift_rows, tile_px,
                    frame_u32_stride: frame_u32_stride as u32,
                    shift_frame_stride: shift_frame_stride as u32,
                    has_sat_mask,
                    inv_dims,
                    wb_gains: [opt.wb[0], opt.wb[1], opt.wb[2], direct_iso_f],
                    ref_noise_s: ref_ns,
                    ref_noise_o: ref_no,
                    global_rim: [sr_rim_grid.global[0], sr_rim_grid.global[1], if sr_rim_grid.has_rim { 1.0 } else { 0.0 }, 0.0],
                    frame_ratios,
                    frame_inv_r2,
                    src_noise_s,
                    src_noise_o,
                    src_bl,
                    src_inv_span,
                    tile_rect: if n_tx > 1 {
                        [ext_x0, ext_w, normal_frames_merged, 0]
                    } else {
                        [0, 0, normal_frames_merged, 0]
                    },
                    rim_grid: sr_rim_packed,
                    band_row_start,
                    band_row_count,
                    band_byte_offset,
                };
                self.queue.write_buffer(&sr_tile_unis[slot][ti], 0, bytemuck::bytes_of(&su));
                let tp = if prof { Some(Instant::now()) } else { None };
                let plan = opt.build_plan_tile(out_w, out_h, ext_x0, ext_w, sp.ext_y0, sp.ext_h, sp.top_halo, sp.sh, p2.cam_lum);
                if let Some(t) = tp {
                    plan_cpu_us.set(plan_cpu_us.get().saturating_add(t.elapsed().as_micros() as u64));
                }
                self.write_plan_uniforms(&plan, &opt_tile_unis[slot][ti], &pyr_tile_unis[slot][ti]);
                let p2u = if n_tx > 1 {
                    p2.tile_uniform(sp.stripe_y, sp.sh, sp.top_halo, core_x0, core_w, left_halo, ext_w)
                } else {
                    p2.stripe_uniform(sp.stripe_y, sp.sh, sp.top_halo)
                };
                self.queue.write_buffer(&p2_tile_unis[slot][ti], 0, bytemuck::bytes_of(&p2u));
                plans.push(TileDispatchPlan { ext_w, core_w, left_halo, opt_plan: plan });
            }
            plans
        };
        let (sr2x_pipe, pass2_pipe) = if mono_active {
            (self.active_mono_sr2x(force_fp32)?, &self.active_mono_pipes(force_fp32)?.pass2)
        } else {
            (self.active_sr2x(force_fp32)?, self.active_pass2(force_fp32))
        };
        let encode_band = |pe: &mut StripePassEncoder<'_>, sp: &crate::stripe::StripeSpan, slot: usize, plans: &Vec<TileDispatchPlan>| {
            let wg_y_ext = sp.ext_h.div_ceil(16);
            let wg_y_core = sp.sh.div_ceil(16);
            if pe.is_profiled() {
                for (ti, tp) in plans.iter().enumerate() {
                    let wg_x_ext = tp.ext_w.div_ceil(16);
                    let wg_x_last = (tp.left_halo + tp.core_w).div_ceil(16).min(wg_x_ext);
                    let wg_x_core = tp.core_w.div_ceil(16);
                    pe.stage(STAGE_PASS1, |cp| {
                        cp.set_pipeline(sr2x_pipe);
                        cp.set_bind_group(0, &bg_sr[slot][ti], &[]);
                        cp.dispatch_workgroups(wg_x_ext, wg_y_ext, 1);
                    });
                    self.encode_optics_plan_staged_last(
                        pe, &tp.opt_plan, &bgo_tiles[slot][ti], pyr_tile_bgs[slot][ti].as_ref(),
                        wg_x_ext, wg_x_last, force_fp32,
                    );
                    pe.stage(STAGE_PASS2, |cp| {
                        cp.set_pipeline(pass2_pipe);
                        cp.set_bind_group(0, &bg2_tiles[slot][ti], &[]);
                        cp.dispatch_workgroups(wg_x_core, wg_y_core, 1);
                    });
                }
            } else {
                pe.run_fused(|cp| {
                    for (ti, tp) in plans.iter().enumerate() {
                        let wg_x_ext = tp.ext_w.div_ceil(16);
                        let wg_x_last = (tp.left_halo + tp.core_w).div_ceil(16).min(wg_x_ext);
                        let wg_x_core = tp.core_w.div_ceil(16);
                        cp.set_pipeline(sr2x_pipe);
                        cp.set_bind_group(0, &bg_sr[slot][ti], &[]);
                        cp.dispatch_workgroups(wg_x_ext, wg_y_ext, 1);
                        self.encode_optics_plan_last(
                            cp, &tp.opt_plan, &bgo_tiles[slot][ti], pyr_tile_bgs[slot][ti].as_ref(),
                            wg_x_ext, wg_x_last, force_fp32,
                        );
                        cp.set_pipeline(pass2_pipe);
                        cp.set_bind_group(0, &bg2_tiles[slot][ti], &[]);
                        cp.dispatch_workgroups(wg_x_core, wg_y_core, 1);
                    }
                });
            }
        };
        let y_bounds_fn = |sy: u32, sh: u32| opt.stripe_y_bounds(out_w, out_h, sy, sh);
        let direct_rgba_gm = on_rgba8_stripe.is_some();
        let stripe_out = match on_rgba8_stripe {
            Some(cb) => StripeOut::Rgba8Callback(cb),
            None => StripeOut::Rgb8(&mut rgb8),
        };
        let run_res = run_striped_compute_sink_ybounds(
            &self.device, &self.queue, "sr2x-fused", out_w, out_h, y_roi, opt.halo, opt.stripe_core_max_h,
            Some(&y_bounds_fn),
            p2.ultrahdr_active, p2.ultrahdr_active && p2.gm_rgb_mode == 0, &io.gm_buf, io.gm_rb.as_mut(), p2.gm_bytes,
            &io.sdr_bufs, &mut io.sdr_rbs, io.ts_slots.as_mut(), prof, stripe_out, prepare_band, encode_band,
        );
        let stats = match run_res {
            Ok(s) => s,
            Err(e) => {
                self.return_stripe_io(io, false);
                if recipe.ultra_quality {
                    self.trim_sr2x_arena();
                }
                return Err(e);
            }
        };
        gpu_upload_us += band_upload_us.get();
        let gm_res = self.finish_gainmap_ex(&mut io, &p2, prof, direct_rgba_gm);
        let _ = self.return_stripe_io(io, prof);
        // Ownership-safe SR2x transient cleanup:
        // Record TRUE pre-trim peak arena bytes FIRST so telemetry never masks the shot's high-water mark,
        // then reclaim dead per-shot SR2x staging buffers when total arena exceeds 180 MiB!
        let arena_bytes_now = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let peak_bytes = arena.total_bytes().0;
            if peak_bytes > 180 * 1024 * 1024 {
                arena.release_sr2x_transient();
            }
            if prof { peak_bytes } else { 0 }
        };
        let (gainmap_luma, gm_channels, gm_copy_us) = gm_res?;
        let applied_stops = p2.applied_stops();
        let used_f16 = if mono_active {
            self.is_sr2x_mono_f16_active(force_fp32)
        } else {
            !force_fp32 && self.is_using_f16_compute()
        };
        let mut timings = self.build_timings(
            stats.gpu_wall_us, 0, sr2x_dng_merge_us, t_total.elapsed().as_micros() as u64,
            est_cct, applied_stops, &p2, align_cpu_us, gpu_upload_us,
            stats.gpu_submit_wait_us + extra_wait_us,
            stats.gpu_readback_copy_us + gm_copy_us + extra_copy_us,
            stats.gpu_hw_pass_us, stats.pass_hw_us, stats.stripe_count, arena_bytes_now,
            used_f16,
        );
        timings.plan_cpu_us = plan_cpu_us.get();
        timings.iq_diag.pipeline_path = if mono_active { "sr2x_mono" } else { "sr2x_color" }.to_string();
        timings.iq_diag.align_cache_hit = prepared.align_cache_hit;
        timings.iq_diag.stitch_quads_admitted = prepared.stitch_quads_admitted;
        timings.iq_diag.stitch_quads_processed = prepared.stitch_quads_processed;
        timings.iq_diag.stitch_shorts_used = prepared.short_frames_contributed as u32;
        timings.iq_diag.ref_idx = prepared.ref_idx as u32;
        timings.iq_diag.ref_sharpness = prepared.ref_sharpness;
        timings.iq_diag.gr_gb_imbalance = gr_gb_imbalance;
        timings.iq_diag.blind_tca_red_px = blind_tca_r;
        timings.iq_diag.blind_tca_blue_px = blind_tca_b;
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
        timings.iq_diag.row_banding_mode = "off".to_string();
        timings.iq_diag.raw_clip_pct_by_phase = prepared.raw_clip_pct_by_phase;
        timings.iq_diag.stitched_clip_pct_by_phase = prepared.stitched_clip_pct_by_phase;
        timings.iq_diag.short_cal_nom_ratio = prepared.short_cal_nom_ratio;
        timings.iq_diag.short_cal_emp_ratio = prepared.short_cal_emp_ratio;
        timings.iq_diag.short_cal_support = prepared.short_cal_support;
        timings.iq_diag.short_cal_mad = prepared.short_cal_mad;
        timings.iq_diag.short_cal_fallback = prepared.short_cal_fallback.clone();

        Ok(GpuBurstDevelopOutput {
            develop: GpuDevelopOutput {
                rgb8,
                gainmap_luma,
                gm_width: if p2.ultrahdr_active { p2.gm_w } else { 0 },
                gm_height: if p2.ultrahdr_active { p2.gm_h } else { 0 },
                gm_channels,
                hdr_boost_stops_applied: applied_stops,
                timings,
            },
            linear_bayer,
            reference_rad: prepared.reference_rad,
            hdr_peak_linear: base_peak,
            shifts: prepared.shifts,
            frames_used: if recipe.ultra_quality {
                1 + n_src
            } else {
                1 + n_src + prepared.short_frames_used
            },
            short_frames_used: prepared.short_frames_used,
            merge_gpu_us: sr2x_dng_merge_us,
        })
    }
}
