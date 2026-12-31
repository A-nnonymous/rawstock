//! GPU HDR+ multi-frame DCT Wiener merge and lazy GPU alignment dispatch.

use crate::arena::{
    pack_f32_slice_to_f16_u32, pack_linear_bayer_to_planar_f16_into_queue,
    unpack_planar_f16_to_linear_bayer, upload_u16_bayer_with_hot_pixel_patch, write_bytes_parallel,
    GpuBufferArena,
};
use crate::context::GpuContext;
use crate::develop::{DevelopSink, GpuBurstDevelopOutput};
use crate::optics_plan::{resolve_hdr_boost_stops, robust_p999_peak_2d};
use crate::pass2::apply_wb_override;
use crate::stripe::{ensure_readback_slot, TimestampSlot, MAX_TS_PAIRS, STAGE_PASS1};
use bytemuck::{Pod, Zeroable};
use cam_color::{
    estimate_bayer_rim_grid_from_linear_u8, estimate_blind_radial_tca_from_linear,
    is_identity_tca, measure_gr_gb_imbalance_linear, prepare_burst_hdr_base_lazy,
    resolve_ccm_for_recipe, sample_raw_scene_stats_linear,
    solve_awb_from_linear_bayer_with_sat_zoom, BurstFrame, BurstMergeConfig, BurstMergeResult,
    BurstPrepared, SpatialHighlightRim, TileShiftField,
};
use cam_core::{CamError, CamResult, CfaPattern, DevelopRecipe, OutputColorSpace};
use cam_lut::Lut3D;
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MergeUniform {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) row_stride: u32,
    pub(crate) shift_cols: u32,
    pub(crate) shift_rows: u32,
    pub(crate) tile_px: u32,
    pub(crate) frame_weight: f32,
    pub(crate) temporal_strength: f32,
    pub(crate) noise_s: [f32; 4],
    pub(crate) noise_o: [f32; 4],
    pub(crate) grid_offset_x: u32,
    pub(crate) grid_offset_y: u32,
    pub(crate) is_final_pass: u32,
    pub(crate) cfa_pattern: u32,
    pub(crate) src_is_u16: u32,
    pub(crate) iso: u32,
    pub(crate) overlap_mode: u32, // 0=single-pass, 1=hann-pass0(write), 2=hann-mid(add), 3=hann-final(add+clamp)
    pub(crate) _pad2: u32,
    pub(crate) src_neg_bl_sp: [f32; 4],
    pub(crate) src_inv_span: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AlignUniform {
    width: u32,
    height: u32,
    row_stride: u32,
    cfa_pattern: u32,
    shift_cols: u32,
    shift_rows: u32,
    tile_px: u32,
    search_radius: i32,
    seed_dx: f32,
    seed_dy: f32,
    pad0: u32,
    pad1: u32,
}

impl GpuContext {
    pub(crate) fn readback_merge_f32(
        &self,
        final_buf: &wgpu::Buffer,
        px_bytes: u64,
        w: u32,
        h: u32,
        prof: bool,
    ) -> CamResult<(Vec<f32>, u64, u64)> {
        let mut rb = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            ensure_readback_slot(&mut arena.merge_rb, &self.device, "merge-rb", px_bytes);
            arena.merge_rb.take().unwrap()
        };
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("merge-copy") });
        enc.copy_buffer_to_buffer(final_buf, 0, rb.buffer(), 0, px_bytes);
        let idx = self.queue.submit(Some(enc.finish()));
        rb.begin_map(px_bytes);
        let tw = if prof { Some(Instant::now()) } else { None };
        let poll_res = self.device.poll(wgpu::PollType::Wait { submission_index: idx, timeout: None });
        let wait_us = tw.map_or(0, |t| t.elapsed().as_micros() as u64);
        if let Err(e) = poll_res {
            rb.mark_poisoned();
            return Err(CamError::Gpu(format!("merge poll failed: {e}")));
        }
        let tr = if prof { Some(Instant::now()) } else { None };
        let vec_res = rb.map_and_read(px_bytes, "merge-rb", |m| unpack_planar_f16_to_linear_bayer(m, w, h));
        let copy_us = tr.map_or(0, |t| t.elapsed().as_micros() as u64);
        if !rb.is_poisoned() {
            self.arena.lock().unwrap_or_else(|e| e.into_inner()).merge_rb = Some(rb);
        }
        Ok((vec_res?, wait_us, copy_us))
    }

    pub fn merge_burst_gpu(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
    ) -> CamResult<BurstMergeResult> {
        self.merge_burst_gpu_with_fp32(frames, cfg, false)
    }

    pub fn merge_burst_gpu_with_fp32(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        force_fp32: bool,
    ) -> CamResult<BurstMergeResult> {
        let prepared = prepare_burst_hdr_base_lazy(frames, cfg, false);
        let w = prepared.reference_rad.width;
        let h = prepared.reference_rad.height;
        let sat_f32 = |s: &[u8]| -> Vec<f32> { s.par_iter().map(|&v| v as f32 * (1.0 / 255.0)).collect() };
        if frames.len() == 1 || prepared.normal_indices.is_empty() || w < 16 || h < 16 {
            let mut hdr_base = prepared.hdr_base;
            for v in &mut hdr_base {
                if *v < 0.0 { *v = 0.0; }
            }
            let peak = robust_p999_peak_2d(&hdr_base, w, h);
            return Ok(BurstMergeResult {
                linear_bayer: hdr_base,
                merged_sat_mask: sat_f32(&prepared.merged_sat),
                reference_rad: prepared.reference_rad,
                hdr_peak_linear: peak,
                shifts: prepared.shifts,
                ref_idx: prepared.ref_idx,
                frames_used: frames.len(),
                short_frames_used: prepared.short_frames_used,
                short_frames_contributed: prepared.short_frames_contributed,
            });
        }
        let (final_buf, px_bytes, _, _, mut merge_ts_inflight) =
            self.run_gpu_merge_steps(&prepared, frames, cfg, false, force_fp32)?;
        let read_res = self.readback_merge_f32(&final_buf, px_bytes, w, h, false);
        if let Some((mut ts, _n_pairs, _last_sub)) = merge_ts_inflight.take() {
            if read_res.is_ok() {
                let _ = self.device.poll(wgpu::PollType::Poll);
                ts.rb.mark_poisoned();
            } else {
                ts.rb.mark_poisoned();
            }
        }
        let (merged_vec, _, _) = read_res?;
        let peak = robust_p999_peak_2d(&merged_vec, w, h);
        Ok(BurstMergeResult {
            linear_bayer: merged_vec,
            merged_sat_mask: sat_f32(&prepared.merged_sat),
            reference_rad: prepared.reference_rad,
            hdr_peak_linear: peak,
            shifts: prepared.shifts,
            ref_idx: prepared.ref_idx,
            frames_used: frames.len(),
            short_frames_used: prepared.short_frames_used,
            short_frames_contributed: prepared.short_frames_contributed,
        })
    }

    pub fn merge_and_develop_burst_gpu(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_burst_gpu_inner(frames, cfg, recipe, lut, need_linear_readback, false, DevelopSink::Rgb8, None)
    }

    pub fn merge_and_develop_burst_gpu_roi(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_burst_gpu_inner(frames, cfg, recipe, lut, need_linear_readback, true, DevelopSink::Rgb8, None)
    }

    pub fn merge_and_develop_burst_gpu_streamed_roi(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        on_rgba8_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_burst_gpu_inner(
            frames, cfg, recipe, lut, need_linear_readback, true, DevelopSink::Rgba8Stream(on_rgba8_stripe), None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn merge_and_develop_burst_gpu_streamed_roi_prepared(
        &self,
        frames: &[BurstFrame<'_>],
        prepared: BurstPrepared,
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        on_rgba8_stripe: &mut dyn FnMut(&[u8], u32, u32) -> CamResult<()>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        self.merge_and_develop_burst_gpu_inner(
            frames, cfg, recipe, lut, need_linear_readback, true, DevelopSink::Rgba8Stream(on_rgba8_stripe), Some(prepared),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn merge_and_develop_burst_gpu_inner(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
        precomputed: Option<BurstPrepared>,
    ) -> CamResult<GpuBurstDevelopOutput> {
        let lim = self.device.limits();
        self.merge_and_develop_burst_gpu_inner_with_limits(
            frames,
            cfg,
            recipe,
            lut,
            need_linear_readback,
            crop_zoom_roi,
            sink,
            precomputed,
            lim.max_storage_buffer_binding_size as u64,
            lim.max_buffer_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn merge_and_develop_burst_gpu_inner_with_limits(
        &self,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        recipe: &DevelopRecipe,
        lut: Option<&Lut3D>,
        need_linear_readback: bool,
        crop_zoom_roi: bool,
        sink: DevelopSink<'_>,
        precomputed: Option<BurstPrepared>,
        max_storage_binding: u64,
        max_buffer_size: u64,
    ) -> CamResult<GpuBurstDevelopOutput> {
        let prof = self.is_profiling_enabled();
        {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            if arena.total_bytes().0 > 180 * 1024 * 1024 {
                arena.release_sr2x_buffers();
            }
            arena.raw_buf = None;
            arena.sat_buf = None;
        }
        let t_align = Instant::now();
        let mut prepared = match precomputed {
            Some(p) => p,
            None => prepare_burst_hdr_base_lazy(frames, cfg, false),
        };
        let align_cpu_us = t_align.elapsed().as_micros() as u64;
        let w = prepared.reference_rad.width;
        let h = prepared.reference_rad.height;
        let normal_frames_merged = (1 + prepared.normal_indices.len()) as u32;

        let base_peak = robust_p999_peak_2d(&prepared.hdr_base, w, h);
        // Shared rendering-domain exposure scale matching Pass 2 (`recipe.exposure_ev + wysiwyg_baseline_ev`).
        let ev_scale = 2.0_f32.powf(recipe.exposure_ev + prepared.reference_rad.wysiwyg_baseline_ev());
        let resolved_stops = resolve_hdr_boost_stops(
            recipe, base_peak, prepared.short_frames_contributed, ev_scale,
        );
        let mut dyn_recipe_owned;
        let eff_recipe = if (resolved_stops - recipe.hdr_boost_stops).abs() > 1e-4 {
            dyn_recipe_owned = recipe.clone();
            dyn_recipe_owned.hdr_boost_stops = resolved_stops;
            &dyn_recipe_owned
        } else {
            recipe
        };

        if frames.len() == 1 || prepared.normal_indices.is_empty() || w < 16 || h < 16 {
            let mut hdr_base = prepared.hdr_base;
            drop(prepared.norm_frames);
            let (mut blind_tca_r, mut blind_tca_b) = (0.0f32, 0.0f32);
            if eff_recipe.enable_tca_correction
                && is_identity_tca(prepared.reference_rad.tca_red_poly)
                && is_identity_tca(prepared.reference_rad.tca_blue_poly)
                && w >= 256
                && h >= 256
            {
                if let Some(btca) = estimate_blind_radial_tca_from_linear(&hdr_base, &prepared.reference_rad) {
                    prepared.reference_rad.tca_red_poly = btca.red_poly;
                    prepared.reference_rad.tca_blue_poly = btca.blue_poly;
                    blind_tca_r = btca.red_corner_px;
                    blind_tca_b = btca.blue_corner_px;
                }
            }
            // P1-08 + R5-P1-01 + R7-P1-02: ONE unified 1-survivor / no-extra-normal
            // render path carrying the exact resolved `reference_rad`, static+dynamic defect-repaired
            // `hdr_base`, `merged_sat`, and `eff_recipe` (using full-frame Format 3 `f32` when it
            // fits, or double-buffered per-stripe banded Format 3 `f32` + `u8` SAT ~4-6 MiB/slot when
            // over `max_storage_binding`, with 0-bit exact `f32` parity and `is_native_single = false`)!
            let mut dev = self.develop_linear_bayer_u8sat_inner_with_limits(
                &hdr_base,
                Some(&prepared.merged_sat),
                None,
                &prepared.reference_rad,
                eff_recipe,
                lut,
                1,
                false,
                crop_zoom_roi,
                sink,
                max_storage_binding,
                max_buffer_size,
            )?;
            dev.timings.align_cpu_us = align_cpu_us;
            dev.timings.iq_diag.align_cache_hit = prepared.align_cache_hit;
        dev.timings.iq_diag.stitch_quads_admitted = prepared.stitch_quads_admitted;
        dev.timings.iq_diag.stitch_quads_processed = prepared.stitch_quads_processed;
        dev.timings.iq_diag.stitch_shorts_used = prepared.short_frames_contributed as u32;
        dev.timings.iq_diag.ref_idx = prepared.ref_idx as u32;
            dev.timings.iq_diag.ref_sharpness = prepared.ref_sharpness;
            dev.timings.iq_diag.raw_clip_pct_by_phase = prepared.raw_clip_pct_by_phase;
            dev.timings.iq_diag.stitched_clip_pct_by_phase = prepared.stitched_clip_pct_by_phase;
            dev.timings.iq_diag.short_cal_nom_ratio = prepared.short_cal_nom_ratio;
            dev.timings.iq_diag.short_cal_emp_ratio = prepared.short_cal_emp_ratio;
            dev.timings.iq_diag.short_cal_support = prepared.short_cal_support;
            dev.timings.iq_diag.short_cal_mad = prepared.short_cal_mad;
            dev.timings.iq_diag.short_cal_fallback = prepared.short_cal_fallback;
            if blind_tca_r != 0.0 || blind_tca_b != 0.0 {
                dev.timings.iq_diag.blind_tca_red_px = blind_tca_r;
                dev.timings.iq_diag.blind_tca_blue_px = blind_tca_b;
            }
            let linear_bayer = if need_linear_readback {
                for v in &mut hdr_base {
                    if *v < 0.0 { *v = 0.0; }
                }
                Some(hdr_base)
            } else {
                None
            };
            return Ok(GpuBurstDevelopOutput {
                develop: dev,
                linear_bayer,
                reference_rad: prepared.reference_rad,
                hdr_peak_linear: base_peak,
                shifts: prepared.shifts,
                frames_used: frames.len(),
                short_frames_used: prepared.short_frames_used,
                merge_gpu_us: 0,
            });
        }

        let (mut dev_rad, est_cct) = apply_wb_override(&prepared.reference_rad, recipe, |r| {
            solve_awb_from_linear_bayer_with_sat_zoom(
                &prepared.hdr_base,
                Some(&prepared.merged_sat),
                r,
                recipe.awb_mode,
                recipe.digital_zoom,
            )
            .estimated_cct_k
        });
        let do_blind_tca = eff_recipe.enable_tca_correction
            && is_identity_tca(dev_rad.tca_red_poly)
            && is_identity_tca(dev_rad.tca_blue_poly)
            && dev_rad.width >= 256
            && dev_rad.height >= 256;
        let (gr_gb_imbalance, btca_opt) = rayon::join(
            || measure_gr_gb_imbalance_linear(&prepared.hdr_base, dev_rad.width, dev_rad.height, dev_rad.cfa_pattern),
            || {
                if do_blind_tca {
                    estimate_blind_radial_tca_from_linear(&prepared.hdr_base, &dev_rad)
                } else {
                    None
                }
            },
        );
        let (mut blind_tca_r, mut blind_tca_b) = (0.0f32, 0.0f32);
        if let Some(btca) = btca_opt {
            dev_rad.tca_red_poly = btca.red_poly;
            dev_rad.tca_blue_poly = btca.blue_poly;
            prepared.reference_rad.tca_red_poly = btca.red_poly;
            prepared.reference_rad.tca_blue_poly = btca.blue_poly;
            blind_tca_r = btca.red_corner_px;
            blind_tca_b = btca.blue_corner_px;
        }

        let t_merge = Instant::now();
        let (final_buf, px_bytes, row_u32_w, merge_upload_us, mut merge_ts_inflight) =
            self.run_gpu_merge_steps(&prepared, frames, cfg, prof, recipe.ultra_quality)?;
        // Exclude upload time from fallback CPU submit wall; replaced with real GPU HW timestamps below!
        let merge_cpu_submit_us = (t_merge.elapsed().as_micros() as u64).saturating_sub(merge_upload_us);
        prepared.norm_frames.clear();
        prepared.norm_frames.shrink_to_fit();

        let do_rim = eff_recipe.highlight_recovery && prepared.has_any_sat;
        let do_raw_stats = dev_rad.has_vf_quantiles()
            || !dev_rad.face_rois.is_empty()
            || cam_lut::is_film_halation_active(eff_recipe, lut);
        let (rim_grid, raw_stats) = rayon::join(
            || {
                if do_rim {
                    estimate_bayer_rim_grid_from_linear_u8(&prepared.hdr_base, &prepared.merged_sat, &dev_rad)
                } else {
                    SpatialHighlightRim::default()
                }
            },
            || {
                if do_raw_stats {
                    let ccm_p3 = resolve_ccm_for_recipe(&dev_rad, eff_recipe, eff_recipe.output_space).display_ccm_p3;
                    let base_ev_gain = 2.0_f32.powf(eff_recipe.exposure_ev + dev_rad.wysiwyg_baseline_ev());
                    Some(sample_raw_scene_stats_linear(
                        &prepared.hdr_base, &dev_rad, ccm_p3, base_ev_gain, eff_recipe.digital_zoom, OutputColorSpace::DisplayP3,
                    ))
                } else {
                    None
                }
            },
        );
        prepared.hdr_base.clear();
        prepared.hdr_base.shrink_to_fit();

        let mut dng_rb_inflight = if need_linear_readback {
            let mut rb = {
                let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
                ensure_readback_slot(&mut arena.merge_rb, &self.device, "merge-rb", px_bytes);
                arena.merge_rb.take().unwrap()
            };
            let mut enc_copy = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("merge-copy-dng") });
            enc_copy.copy_buffer_to_buffer(&final_buf, 0, rb.buffer(), 0, px_bytes);
            let copy_idx = self.queue.submit(Some(enc_copy.finish()));
            rb.begin_map(px_bytes);
            Some((rb, copy_idx))
        } else {
            None
        };

        let dev_res = self.develop_with_gpu_raw_buf_with_limits(
            Some((&final_buf, px_bytes)), &[], Some(&prepared.merged_sat), 4u32, row_u32_w,
            &dev_rad, eff_recipe, lut, &rim_grid, normal_frames_merged, false, raw_stats.as_ref(),
            None, crop_zoom_roi, sink, max_storage_binding, max_buffer_size,
        );
        let mut dev = match dev_res {
            Ok(d) => d,
            Err(e) => {
                if let Some((mut ts, _, _)) = merge_ts_inflight.take() {
                    ts.rb.mark_poisoned();
                }
                return Err(e);
            }
        };
        let merge_hw_us_opt = if let Some((mut ts, n_pairs, last_sub)) = merge_ts_inflight.take() {
            let poll_ok = self
                .device
                .poll(wgpu::PollType::Wait { submission_index: last_sub, timeout: None })
                .is_ok();
            let us = if poll_ok && n_pairs > 0 {
                let stages = [STAGE_PASS1; MAX_TS_PAIRS];
                let st = ts.read_stages_us_after_poll(n_pairs, &stages);
                Some(st.pass1_us)
            } else {
                ts.rb.mark_poisoned();
                None
            };
            if !ts.rb.is_poisoned() {
                self.arena.lock().unwrap_or_else(|e| e.into_inner()).merge_ts = Some(ts);
            }
            us
        } else {
            None
        };
        let merge_gpu_us = merge_hw_us_opt.unwrap_or(merge_cpu_submit_us);
        let linear_bayer = if let Some((mut rb, copy_idx)) = dng_rb_inflight.take() {
            let tw = if prof { Some(Instant::now()) } else { None };
            let poll_res = self.device.poll(wgpu::PollType::Wait { submission_index: copy_idx, timeout: None });
            if let Some(t) = tw { dev.timings.gpu_submit_wait_us += t.elapsed().as_micros() as u64; }
            if let Err(e) = poll_res {
                rb.mark_poisoned();
                return Err(CamError::Gpu(format!("merge dng poll failed: {e}")));
            }
            let tr = if prof { Some(Instant::now()) } else { None };
            let v = rb.map_and_read(px_bytes, "merge-dng-rb", |m| unpack_planar_f16_to_linear_bayer(m, w, h))?;
            if let Some(t) = tr { dev.timings.gpu_readback_copy_us += t.elapsed().as_micros() as u64; }
            if !rb.is_poisoned() {
                self.arena.lock().unwrap_or_else(|e| e.into_inner()).merge_rb = Some(rb);
            }
            Some(v)
        } else {
            None
        };
        dev.timings.estimated_cct_k = est_cct;
        dev.timings.merge_gpu_us = merge_gpu_us;
        dev.timings.gpu_pass_us.merge_us = merge_gpu_us;
        if let Some(hw_us) = merge_hw_us_opt {
            dev.timings.gpu_hw_pass_us = dev.timings.gpu_hw_pass_us.saturating_add(hw_us);
        }
        dev.timings.align_cpu_us = align_cpu_us;
        dev.timings.gpu_upload_us += merge_upload_us;
        dev.timings.iq_diag.align_cache_hit = prepared.align_cache_hit;
        dev.timings.iq_diag.stitch_quads_admitted = prepared.stitch_quads_admitted;
        dev.timings.iq_diag.stitch_quads_processed = prepared.stitch_quads_processed;
        dev.timings.iq_diag.stitch_shorts_used = prepared.short_frames_contributed as u32;
        dev.timings.iq_diag.ref_idx = prepared.ref_idx as u32;
        dev.timings.iq_diag.ref_sharpness = prepared.ref_sharpness;
        dev.timings.iq_diag.gr_gb_imbalance = gr_gb_imbalance;
        dev.timings.iq_diag.blind_tca_red_px = blind_tca_r;
        dev.timings.iq_diag.blind_tca_blue_px = blind_tca_b;
        dev.timings.iq_diag.raw_clip_pct_by_phase = prepared.raw_clip_pct_by_phase;
        dev.timings.iq_diag.stitched_clip_pct_by_phase = prepared.stitched_clip_pct_by_phase;
        dev.timings.iq_diag.short_cal_nom_ratio = prepared.short_cal_nom_ratio;
        dev.timings.iq_diag.short_cal_emp_ratio = prepared.short_cal_emp_ratio;
        dev.timings.iq_diag.short_cal_support = prepared.short_cal_support;
        dev.timings.iq_diag.short_cal_mad = prepared.short_cal_mad;
        dev.timings.iq_diag.short_cal_fallback = prepared.short_cal_fallback.clone();
        Ok(GpuBurstDevelopOutput {
            hdr_peak_linear: base_peak,
            develop: dev,
            linear_bayer,
            reference_rad: prepared.reference_rad,
            shifts: prepared.shifts,
            frames_used: frames.len(),
            short_frames_used: prepared.short_frames_used,
            merge_gpu_us,
        })
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn run_gpu_merge_steps(
        &self,
        prepared: &cam_color::BurstPrepared,
        frames: &[BurstFrame<'_>],
        cfg: BurstMergeConfig,
        prof: bool,
        force_fp32: bool,
    ) -> CamResult<(wgpu::Buffer, u64, u32, u64, Option<(TimestampSlot, usize, Option<wgpu::SubmissionIndex>)>)> {
        let w = prepared.reference_rad.width;
        let h = prepared.reference_rad.height;
        let full_hw = (w as usize).div_ceil(2);
        let full_hh = (h as usize).div_ceil(2);
        let r_w = full_hw.div_ceil(2);
        let px_bytes = ((4 * full_hh * r_w).max(4) * 4) as u64;
        let src_f16_bytes = (prepared.hdr_base.len().div_ceil(2) * 4) as u64;
        let max_shifts = prepared.shifts.iter().map(|s| s.shifts.len()).max().unwrap_or(1).max(1);
        let shift_bytes = (max_shifts * std::mem::size_of::<[f32; 2]>()) as u64;
        let uni_bytes = std::mem::size_of::<MergeUniform>() as u64;
        let use_hann_overlap = prepared.reference_rad.iso >= 400;
        let use_merge_ts = prof && self.supports_timestamp_query;

        let (buf_a, buf_b, src_bufs, shift_bufs, uni_bufs, warp_uni_bufs, warped_buf_opt, mut merge_ts, mut f16_scratch) = {
            let mut arena = self.arena.lock().unwrap_or_else(|e| e.into_inner());
            let a = GpuBufferArena::ensure_buf(&mut arena.merge_a, &self.device, "merge-a-f16p", px_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC).clone();
            let b = GpuBufferArena::ensure_buf(&mut arena.merge_b, &self.device, "merge-b-f16p", px_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC).clone();
            let s0 = GpuBufferArena::ensure_buf(&mut arena.merge_src[0], &self.device, "merge-src-0", src_f16_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            let s1 = GpuBufferArena::ensure_buf(&mut arena.merge_src[1], &self.device, "merge-src-1", src_f16_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            let sh0 = GpuBufferArena::ensure_buf(&mut arena.merge_shifts[0], &self.device, "merge-shifts-0", shift_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            let sh1 = GpuBufferArena::ensure_buf(&mut arena.merge_shifts[1], &self.device, "merge-shifts-1", shift_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST).clone();
            let unis: [wgpu::Buffer; 8] = std::array::from_fn(|idx| {
                GpuBufferArena::ensure_buf(&mut arena.merge_uni[idx], &self.device, "merge-uni", uni_bytes, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST).clone()
            });
            let w_unis: [wgpu::Buffer; 2] = std::array::from_fn(|idx| {
                GpuBufferArena::ensure_buf(&mut arena.merge_warp_uni[idx], &self.device, "merge-warp-uni", uni_bytes, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST).clone()
            });
            let warped = if use_hann_overlap {
                Some(GpuBufferArena::ensure_buf(&mut arena.merge_warped, &self.device, "merge-warped-f16p", px_bytes, wgpu::BufferUsages::STORAGE).clone())
            } else {
                None
            };
            let ts = if use_merge_ts {
                match arena.merge_ts.take() {
                    Some(slot) if !slot.rb.is_poisoned() => Some(slot),
                    _ => Some(TimestampSlot::new(&self.device, 0, self.timestamp_period_ns)),
                }
            } else {
                None
            };
            (a, b, [s0, s1], [sh0, sh1], unis, w_unis, warped, ts, std::mem::take(&mut arena.f16_pack_scratch))
        };

        let mut upload_us = 0u64;
        let tu0 = if prof { Some(Instant::now()) } else { None };
        let row_u32_w = pack_linear_bayer_to_planar_f16_into_queue(
            &self.queue, &buf_a, &prepared.hdr_base, w, h, &mut f16_scratch,
        );
        if let Some(t) = tu0 { upload_us += t.elapsed().as_micros() as u64; }
        let np = prepared.reference_rad.effective_noise_profile();
        let noise_s = [np[0][0] as f32, np[1][0] as f32, np[2][0] as f32, np[3][0] as f32];
        let noise_o = [np[0][1] as f32, np[1][1] as f32, np[2][1] as f32, np[3][1] as f32];

        let mk_bg = |slot: usize, sub: usize, in_b: &wgpu::Buffer, out_b: &wgpu::Buffer| {
            let src_res = if let Some(ref wb) = warped_buf_opt {
                wb.as_entire_binding()
            } else {
                src_bufs[slot].as_entire_binding()
            };
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("merge-bg"),
                layout: &self.merge_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uni_bufs[slot * 4 + sub].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: in_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: src_res },
                    wgpu::BindGroupEntry { binding: 3, resource: shift_bufs[slot].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: out_b.as_entire_binding() },
                ],
            })
        };
        let bg_ab: [wgpu::BindGroup; 4] = std::array::from_fn(|sub| mk_bg(0, sub, &buf_a, &buf_b));
        let bg_ba: [wgpu::BindGroup; 4] = std::array::from_fn(|sub| mk_bg(1, sub, &buf_b, &buf_a));
        let bg_warp: Option<[wgpu::BindGroup; 2]> = warped_buf_opt.as_ref().map(|wb| {
            std::array::from_fn(|slot| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merge-warp-bg"),
                    layout: &self.merge_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: warp_uni_bufs[slot].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: src_bufs[slot].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: shift_bufs[slot].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wb.as_entire_binding() },
                    ],
                })
            })
        });

        let merge_pipe = self.active_merge(force_fp32)?;
        let warp_pipe = if use_hann_overlap {
            Some(self.active_merge_warp(force_fp32)?)
        } else {
            None
        };
        let n_normal = prepared.normal_indices.len();
        let mut shift_scratch: Vec<[f32; 2]> = Vec::with_capacity(max_shifts);
        let mut submits_issued = 0u32;
        let mut ts_pairs = 0usize;
        let mut last_sub_idx: Option<wgpu::SubmissionIndex> = None;

        for (step_idx, &k) in prepared.normal_indices.iter().enumerate() {
            assert_eq!(submits_issued, step_idx as u32, "merge src slot reused before previous frame submit");
            let slot = step_idx & 1;
            let (src_lin, _, cal_ratio) = &prepared.norm_frames[k];
            let sf = &prepared.shifts[k];
            shift_scratch.clear();
            shift_scratch.extend(sf.shifts.iter().map(|t| [t.dx, t.dy]));
            let direct_u16 = src_lin.is_empty();
            let (src_neg_bl_sp, src_inv_span) = if direct_u16 {
                let frad = frames[k].rad;
                let r = (*cal_ratio).max(1e-4) as f32;
                let inv_sp = [0, 1, 2, 3].map(|p| {
                    1.0 / ((frad.white_level_cfa[p] - frad.black_level_cfa[p]).max(1.0) * r)
                });
                let neg_bl = [0, 1, 2, 3].map(|p| -frad.black_level_cfa[p] * inv_sp[p]);
                (neg_bl, inv_sp)
            } else {
                ([0.0f32; 4], [1.0f32; 4])
            };
            let base_mu = MergeUniform {
                width: w, height: h, row_stride: w,
                shift_cols: sf.cols as u32, shift_rows: sf.rows as u32, tile_px: sf.tile_px as u32,
                frame_weight: 1.0 + 0.85 * step_idx as f32,
                temporal_strength: cam_color::effective_burst_temporal_strength(
                    cfg.temporal_strength,
                    prepared.reference_rad.iso,
                ),
                noise_s, noise_o, grid_offset_x: 0, grid_offset_y: 0,
                is_final_pass: u32::from(step_idx + 1 == n_normal),
                cfa_pattern: prepared.reference_rad.cfa_pattern.as_u32(),
                src_is_u16: u32::from(direct_u16),
                iso: prepared.reference_rad.iso,
                overlap_mode: 0, _pad2: 0,
                src_neg_bl_sp,
                src_inv_span,
            };
            let tu = if prof { Some(Instant::now()) } else { None };
            if direct_u16 {
                let raw_src = frames[k].bayer_u16;
                let frame_hot_owned;
                let frame_hot: &[[u32; 2]] = if frames[k].rad.hot_pixels.is_empty() {
                    &prepared.detected_hot_pixels
                } else {
                    let mut v = Vec::with_capacity(
                        prepared.detected_hot_pixels.len() + frames[k].rad.hot_pixels.len(),
                    );
                    v.extend_from_slice(&prepared.detected_hot_pixels);
                    v.extend_from_slice(&frames[k].rad.hot_pixels);
                    v.sort_unstable();
                    v.dedup();
                    frame_hot_owned = v;
                    &frame_hot_owned
                };
                upload_u16_bayer_with_hot_pixel_patch(
                    &self.queue, &src_bufs[slot], 0, raw_src, w, h,
                    frame_hot, &mut f16_scratch,
                );
            } else {
                pack_f32_slice_to_f16_u32(src_lin, &mut f16_scratch);
                write_bytes_parallel(&self.queue, &src_bufs[slot], 0, bytemuck::cast_slice(&f16_scratch));
            }
            self.queue.write_buffer(&shift_bufs[slot], 0, bytemuck::cast_slice(&shift_scratch));

            let bgs = if slot == 0 { &bg_ab } else { &bg_ba };
            fn next_ts<'a>(
                ts_ref: Option<&'a TimestampSlot>,
                pair_ctr: &mut usize,
            ) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
                let ts_s = ts_ref?;
                if *pair_ctr >= MAX_TS_PAIRS {
                    return None;
                }
                let p = *pair_ctr;
                *pair_ctr += 1;
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: &ts_s.qs,
                    beginning_of_pass_write_index: Some((p * 2) as u32),
                    end_of_pass_write_index: Some((p * 2 + 1) as u32),
                })
            }

            if use_hann_overlap {
                self.queue.write_buffer(&warp_uni_bufs[slot], 0, bytemuck::bytes_of(&base_mu));
                const OFFSETS: [(u32, u32, u32); 4] = [(0, 0, 1), (4, 0, 2), (0, 4, 2), (4, 4, 3)];
                for (sub, &(gx, gy, mode)) in OFFSETS.iter().enumerate() {
                    let mut mu = base_mu;
                    mu.grid_offset_x = gx;
                    mu.grid_offset_y = gy;
                    mu.overlap_mode = mode;
                    // Read once-per-frame pre-warped planar f16 (`merge_warped`) instead of repeating 16-tap Catmull-Rom!
                    mu.src_is_u16 = 2u32;
                    self.queue.write_buffer(&uni_bufs[slot * 4 + sub], 0, bytemuck::bytes_of(&mu));
                }
                if let Some(t) = tu { upload_us += t.elapsed().as_micros() as u64; }
                let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("merge-step-hann") });
                {
                    let tw = next_ts(merge_ts.as_ref(), &mut ts_pairs);
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("merge-warp"),
                        timestamp_writes: tw,
                    });
                    cp.set_pipeline(warp_pipe.unwrap());
                    cp.set_bind_group(0, &bg_warp.as_ref().unwrap()[slot], &[]);
                    cp.dispatch_workgroups(w.div_ceil(2).div_ceil(8), h.div_ceil(2).div_ceil(8), 1);
                }
                for (sub, &(gx, gy, _)) in OFFSETS.iter().enumerate() {
                    let wg_x = (w.div_ceil(2) + gx).div_ceil(8);
                    let wg_y = (h.div_ceil(2) + gy).div_ceil(8);
                    let tw = next_ts(merge_ts.as_ref(), &mut ts_pairs);
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("merge-dct"),
                        timestamp_writes: tw,
                    });
                    cp.set_pipeline(merge_pipe);
                    cp.set_bind_group(0, &bgs[sub], &[]);
                    cp.dispatch_workgroups(wg_x, wg_y, 1);
                }
                if step_idx + 1 == n_normal && ts_pairs > 0 {
                    if let Some(ref ts) = merge_ts {
                        let n_q = (ts_pairs * 2) as u32;
                        let n_b = (ts_pairs * 16) as u64;
                        enc.resolve_query_set(&ts.qs, 0..n_q, &ts.resolve, 0);
                        enc.copy_buffer_to_buffer(&ts.resolve, 0, ts.rb.buffer(), 0, n_b);
                    }
                }
                last_sub_idx = self.queue.submit(Some(enc.finish()));
                submits_issued += 1;
            } else {
                let g_off = if step_idx % 2 == 1 { 4u32 } else { 0u32 };
                let mut mu = base_mu;
                mu.grid_offset_x = g_off;
                mu.grid_offset_y = g_off;
                self.queue.write_buffer(&uni_bufs[slot * 4], 0, bytemuck::bytes_of(&mu));
                if let Some(t) = tu { upload_us += t.elapsed().as_micros() as u64; }
                let wg_x = (w.div_ceil(2) + g_off).div_ceil(8);
                let wg_y = (h.div_ceil(2) + g_off).div_ceil(8);
                let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("merge-step") });
                {
                    let tw = next_ts(merge_ts.as_ref(), &mut ts_pairs);
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("merge-dct"),
                        timestamp_writes: tw,
                    });
                    cp.set_pipeline(merge_pipe);
                    cp.set_bind_group(0, &bgs[0], &[]);
                    cp.dispatch_workgroups(wg_x, wg_y, 1);
                }
                if step_idx + 1 == n_normal && ts_pairs > 0 {
                    if let Some(ref ts) = merge_ts {
                        let n_q = (ts_pairs * 2) as u32;
                        let n_b = (ts_pairs * 16) as u64;
                        enc.resolve_query_set(&ts.qs, 0..n_q, &ts.resolve, 0);
                        enc.copy_buffer_to_buffer(&ts.resolve, 0, ts.rb.buffer(), 0, n_b);
                    }
                }
                last_sub_idx = self.queue.submit(Some(enc.finish()));
                submits_issued += 1;
            }
        }
        let ts_inflight = if ts_pairs > 0 {
            merge_ts.take().map(|mut ts| {
                ts.rb.begin_map((ts_pairs * 16) as u64);
                (ts, ts_pairs, last_sub_idx)
            })
        } else {
            if let Some(ts) = merge_ts.take() {
                self.arena.lock().unwrap_or_else(|e| e.into_inner()).merge_ts = Some(ts);
            }
            None
        };
        self.arena.lock().unwrap_or_else(|e| e.into_inner()).f16_pack_scratch = f16_scratch;
        Ok((if n_normal % 2 == 1 { buf_b } else { buf_a }, px_bytes, row_u32_w, upload_us, ts_inflight))
    }

    /// Runs lazily-compiled GPU-resident gyro-seeded coarse-to-fine burst tile alignment (`burst_align_gpu.wgsl`).
    #[allow(clippy::too_many_arguments)]
    pub fn align_burst_gpu(
        &self,
        ref_bayer: &[f32],
        src_bayer: &[f32],
        width: u32,
        height: u32,
        cfa: CfaPattern,
        tile_px: u32,
        search_radius: i32,
        gyro_seed: (f32, f32),
    ) -> CamResult<TileShiftField> {
        if width == 0 || height == 0 {
            return Err(CamError::InvalidArgument("align_burst_gpu zero dims".into()));
        }
        let n_px = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| CamError::InvalidArgument("align_burst_gpu dims overflow".into()))?;
        if ref_bayer.len() < n_px || src_bayer.len() < n_px {
            return Err(CamError::InvalidArgument(format!(
                "align_burst_gpu buffer too small: ref={} src={} < {n_px}",
                ref_bayer.len(), src_bayer.len()
            )));
        }
        let (align_bgl, align_pipeline) = self.get_align_pipeline()?;
        let cols = (width.div_ceil(tile_px.max(16))).max(1);
        let rows = (height.div_ceil(tile_px.max(16))).max(1);
        let n_tiles = (cols as usize) * (rows as usize);
        let mut src_f16 = Vec::new();
        pack_f32_slice_to_f16_u32(src_bayer, &mut src_f16);
        let uni = AlignUniform {
            width, height, row_stride: width, cfa_pattern: cfa.as_u32(),
            shift_cols: cols, shift_rows: rows, tile_px: tile_px.max(16),
            search_radius: search_radius.clamp(2, 32),
            seed_dx: gyro_seed.0, seed_dy: gyro_seed.1, pad0: 0, pad1: 0,
        };
        let uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align-uni"), size: std::mem::size_of::<AlignUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let ref_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align-ref"), size: (ref_bayer.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let src_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align-src-f16"), size: (src_f16.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let out_bytes = (n_tiles * 8).max(16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align-shifts"), size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align-rb"), size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        self.queue.write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni));
        self.queue.write_buffer(&ref_buf, 0, bytemuck::cast_slice(ref_bayer));
        self.queue.write_buffer(&src_buf, 0, bytemuck::cast_slice(&src_f16));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("align-bg"),
            layout: align_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ref_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("align-gpu") });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_pipeline(align_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(cols.div_ceil(8), rows.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, out_bytes);
        let idx = self.queue.submit(Some(enc.finish()));
        let slice = rb_buf.slice(..);
        let map_ok = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let map_flag = map_ok.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            map_flag.store(res.is_ok(), Ordering::Release);
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: idx, timeout: None })
            .map_err(|e| CamError::Gpu(format!("align poll failed: {e}")))?;
        if !map_ok.load(Ordering::Acquire) {
            return Err(CamError::Gpu("align readback map_async rejected".into()));
        }
        let data = slice.get_mapped_range().map_err(|e| CamError::Gpu(format!("align map failed: {e}")))?;
        let pairs: &[[f32; 2]] = bytemuck::cast_slice(&data[..n_tiles * 8]);
        let shifts = pairs.iter().map(|&[dx, dy]| cam_color::TileShift { dx, dy }).collect();
        drop(data);
        rb_buf.unmap();
        Ok(TileShiftField { cols: cols as usize, rows: rows as usize, tile_px: tile_px.max(16) as usize, shifts })
    }
}
