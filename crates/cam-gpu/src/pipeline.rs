//! Thin public facade re-exporting the modular GPU pipeline (`context`, `arena`, `optics_plan`,
//! `develop`, `burst_merge_gpu`, `sr2x_gpu`) plus core unit tests.

pub use crate::context::{
    F16BenchmarkReport, F16Policy, F16SelfTestReport, GpuContext, GpuHardwareProfile,
};
pub use crate::develop::{GpuBurstDevelopOutput, GpuDevelopOutput};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::f32_to_f16_bits;
    use crate::stripe::unpack_rgba_to_rgb8;
    use cam_color::{BurstFrame, BurstMergeConfig};
    use cam_core::{AwbMode, CfaPattern, DevelopRecipe, RawFormat};
    use cam_fixtures::default_radiometry;

    #[test]
    fn f32_to_f16_bits_handles_subnormals_overflow_and_nan() {
        for &v in &[0.0f32, -0.0, -5.0, 1e-12, 2.933e-11, 1.173e-10, 1e-7, 6e-5, 0.5, 65000.0, 1e9, f32::INFINITY, f32::NAN] {
            let bits = f32_to_f16_bits(v);
            assert!(bits <= 0x7BFF, "non-finite or negative f16 bits {bits:#x} for {v}");
            let back = half::f16::from_bits(bits).to_f32();
            assert!(back.is_finite() && back >= 0.0);
        }
        assert_eq!(f32_to_f16_bits(2.933e-11), 0);
        assert_eq!(f32_to_f16_bits(1.173e-10), 0);
    }

    #[test]
    fn f16_parity_self_test_and_staged_hw_timestamps_work() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let rep = ctx.run_f16_parity_self_test();
        if ctx.supports_f16 {
            assert!(
                rep.passed,
                "F16 parity self-test failed on supported GPU: max_d={} psnr={:.1}dB",
                rep.max_lsb_diff, rep.psnr_db
            );
            assert!(rep.max_lsb_diff <= 1);
        } else {
            assert!(!rep.passed);
        }
        ctx.set_profiling_enabled(true);
        let (w, h) = (64u32, 64u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad.iso = 800;
        let raw_bytes = vec![0u8; (w * h * 2) as usize];
        let mut recipe = DevelopRecipe::default();
        recipe.enable_chroma_denoise = true;
        recipe.local_contrast = 0.2;
        let out = ctx.develop_raw_striped(&raw_bytes, &rad, &recipe, None).expect("profiled develop");
        let gp = &out.timings.gpu_pass_us;
        assert_eq!(
            out.timings.gpu_hw_pass_us,
            gp.pass1_us + gp.optics_warp_us + gp.optics_denoise_us + gp.optics_macro_pyr_us + gp.optics_lc_psf_us + gp.pass2_us
        );
        ctx.set_profiling_enabled(false);
    }

    #[test]
    fn gpu_sr2x_doubles_dimensions_cleanly_with_burst_hdr() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (64u32, 64u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad.exposure_ns = 16_000_000;
        rad.iso = 800;
        rad.noise_profile = [[3e-4, 1e-4]; 4];
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let b: Vec<u16> = (0..(w * h))
            .map(|i| {
                let s = if (((i % w) / 4) + ((i / w) / 4)) % 2 == 0 { 0.15f32 } else { 0.55f32 };
                (bl + s * span).round() as u16
            })
            .collect();
        let frames = vec![
            BurstFrame { bayer_u16: &b, rad: &rad },
            BurstFrame { bayer_u16: &b, rad: &rad },
            BurstFrame { bayer_u16: &b, rad: &rad },
        ];
        let mut recipe = DevelopRecipe::default();
        recipe.enable_super_res_2x = true;
        recipe.enable_psf_deconv = true;
        recipe.local_contrast = 0.2;
        let out = ctx.merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false).expect("gpu sr2x");
        assert_eq!(out.reference_rad.width, w);
        assert_eq!(out.develop.rgb8.len(), (w * 2 * h * 2 * 3) as usize);
        assert!(out.linear_bayer.is_none());
        let lo = out.develop.rgb8[(16 * (w * 2) as usize + 16) * 3];
        let hi = out.develop.rgb8[(16 * (w * 2) as usize + 24) * 3];
        assert!(hi > lo + 40, "SR2x checkerboard contrast collapsed: lo={lo}, hi={hi}");
    }

    #[test]
    fn gpu_sr2x_fused_handles_zero_and_five_src_and_aliases_arena() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (64u32, 64u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad.exposure_ns = 16_000_000;
        rad.iso = 400;
        rad.noise_profile = [[2e-4, 5e-5]; 4];
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let b: Vec<u16> = (0..(w * h))
            .map(|i| {
                let s = if (((i % w) / 4) + ((i / w) / 4)) % 2 == 0 { 0.18f32 } else { 0.52f32 };
                (bl + s * span).round() as u16
            })
            .collect();
        let mut recipe = DevelopRecipe::default();
        recipe.enable_super_res_2x = true;

        let one = ctx.merge_and_develop_sr2x_gpu(
            &[BurstFrame { bayer_u16: &b, rad: &rad }], BurstMergeConfig::default(), &recipe, None, false,
        ).expect("sr2x 1-frame");
        assert_eq!(one.develop.rgb8.len(), (w * 2 * h * 2 * 3) as usize);

        let six: Vec<BurstFrame<'_>> = (0..6).map(|_| BurstFrame { bayer_u16: &b, rad: &rad }).collect();
        let sr = ctx.merge_and_develop_sr2x_gpu(&six, BurstMergeConfig::default(), &recipe, None, false)
            .expect("sr2x 6-frame");
        assert_eq!(sr.develop.rgb8.len(), (w * 2 * h * 2 * 3) as usize);
        let prof_sr = ctx.hardware_profile();
        let merge_bytes_after_sr: u64 = prof_sr.arena_breakdown.iter()
            .filter(|(k, _)| k.starts_with("merge_") && *k != "merge_uni")
            .map(|(_, v)| *v).sum();
        assert_eq!(merge_bytes_after_sr, 0, "SR2x must release merge buffers: {:?}", prof_sr.arena_breakdown);

        let mut hdr_recipe = DevelopRecipe::default();
        hdr_recipe.enable_super_res_2x = false;
        let _ = ctx.merge_and_develop_burst_gpu(&six, BurstMergeConfig::default(), &hdr_recipe, None, false)
            .expect("hdr+ after sr2x");
        let prof_hdr = ctx.hardware_profile();
        let sr_bytes_after_hdr: u64 = prof_hdr.arena_breakdown.iter()
            .filter(|(k, _)| *k == "sr2x_stage")
            .map(|(_, v)| *v).sum();
        assert!(sr_bytes_after_hdr > 0, "HDR+ under 180 MiB budget should keep sr2x_stage warm: {:?}", prof_hdr.arena_breakdown);
        ctx.trim_sr2x_arena();
        let prof_trimmed = ctx.hardware_profile();
        let sr_bytes_after_trim: u64 = prof_trimmed.arena_breakdown.iter()
            .filter(|(k, _)| *k == "sr2x_stage")
            .map(|(_, v)| *v).sum();
        assert_eq!(sr_bytes_after_trim, 0, "trim_sr2x_arena() must release sr2x_stage: {:?}", prof_trimmed.arena_breakdown);

        let (ow, oh) = (65u32, 63u32);
        let mut odd_rad = default_radiometry(ow, oh, CfaPattern::Gbrg, RawFormat::Raw12Mipi);
        odd_rad.lsc_grid_dims = [2, 2];
        odd_rad.lsc_gains_4phase = [1.0f32, 1.1, 1.1, 1.2].repeat(4);
        odd_rad.noise_profile = [[2e-4, 5e-5]; 4];
        let odd_b: Vec<u16> = (0..(ow * oh)).map(|i| 1400 + ((i % 7) * 50) as u16).collect();
        let odd_frames = vec![
            BurstFrame { bayer_u16: &odd_b, rad: &odd_rad },
            BurstFrame { bayer_u16: &odd_b, rad: &odd_rad },
        ];
        let mut awb_recipe = DevelopRecipe::default();
        awb_recipe.enable_super_res_2x = true;
        awb_recipe.awb_mode = AwbMode::AutoSmart;
        let odd_out = ctx.merge_and_develop_sr2x_gpu(&odd_frames, BurstMergeConfig::default(), &awb_recipe, None, false)
            .expect("odd sr2x awb");
        assert_eq!(odd_out.develop.rgb8.len(), (ow * 2 * oh * 2 * 3) as usize);
        assert!(odd_out.develop.timings.estimated_cct_k > 0, "SR2x non-HalRaw AWB must compute CCT > 0!");
        if ctx.supports_f16 {
            ctx.set_use_f16_compute(false);
            let sr32 = ctx.merge_and_develop_sr2x_gpu(&odd_frames, BurstMergeConfig::default(), &awb_recipe, None, false).unwrap();
            ctx.set_use_f16_compute(true);
            let sr16 = ctx.merge_and_develop_sr2x_gpu(&odd_frames, BurstMergeConfig::default(), &awb_recipe, None, false).unwrap();
            let max_d = sr32.develop.rgb8.iter().zip(sr16.develop.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
            assert!(max_d <= 2, "SR2x f16 vs f32 mismatch: max_d={max_d} LSB");
        }
    }

    #[test]
    fn gpu_burst_merge_hdr_snr_and_ghost_rejection() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 400;
        rad_norm.noise_profile = [[1.5e-4, 7.2e-5]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000;
        let mut rad_mid = rad_norm.clone();
        rad_mid.exposure_ns = 6_728_000;
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let make_frame = |scene_fn: &dyn Fn(u32, u32) -> f32, ratio: f32, seed: u64| -> Vec<u16> {
            let mut s = seed;
            let mut out = vec![0u16; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32 / (1u32 << 31) as f32) - 0.5;
                    let sig = (scene_fn(x, y) * ratio + u * 0.035).clamp(0.0, 1.0);
                    out[(y * w + x) as usize] = (bl + sig * span).round() as u16;
                }
            }
            out
        };
        let scene = |x: u32, y: u32| -> f32 {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            if dx * dx + dy * dy < 100.0 { 4.0 } else { 0.20 }
        };
        let f_short = make_frame(&scene, 0.125, 11);
        let f_mid = make_frame(&scene, 6_728_000.0 / 16_000_000.0, 17);
        let f0 = make_frame(&scene, 1.0, 22);
        let f1 = make_frame(&scene, 1.0, 33);
        let f2 = make_frame(&scene, 1.0, 44);
        let mut f3 = make_frame(&scene, 1.0, 55);
        for y in 4..18 { for x in 4..18 { f3[(y * w + x) as usize] = (bl + 0.90 * span).round() as u16; } }
        let frames = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_mid, rad: &rad_mid },
            BurstFrame { bayer_u16: &f0, rad: &rad_norm },
            BurstFrame { bayer_u16: &f1, rad: &rad_norm },
            BurstFrame { bayer_u16: &f2, rad: &rad_norm },
            BurstFrame { bayer_u16: &f3, rad: &rad_norm },
        ];
        let res = ctx.merge_burst_gpu(&frames, BurstMergeConfig::default()).expect("gpu merge");
        assert_eq!(res.short_frames_used, 2);
        assert!(res.hdr_peak_linear > 3.2);
        let center = res.linear_bayer[(32 * w + 32) as usize];
        assert!(center > 3.2 && center < 4.8);
        assert!(res.linear_bayer[(10 * w + 10) as usize] < 0.32);
        let single_var: f32 = (44..62).flat_map(|y| (44..62).map(move |x| (x, y))).map(|(x, y)| {
            let v = (f0[(y * w + x) as usize] as f32 - bl) / span;
            (v - 0.20) * (v - 0.20)
        }).sum();
        let merged_var: f32 = (44..62).flat_map(|y| (44..62).map(move |x| (x, y))).map(|(x, y)| {
            let v = res.linear_bayer[(y * w + x) as usize];
            (v - 0.20) * (v - 0.20)
        }).sum();
        assert!(10.0 * (single_var / merged_var.max(1e-9)).log10() >= 4.0);
    }

    #[test]
    fn arena_reuse_single_then_sr2x_does_not_panic() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (32u32, 32u32);
        let rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let recipe = DevelopRecipe::default();
        let raw_bytes = vec![0u8; (w * h * 2) as usize];
        let single = ctx.develop_raw_striped(&raw_bytes, &rad, &recipe, None).expect("single develop");
        assert_eq!(single.rgb8.len(), (w * h * 3) as usize);
        let sr_rgb = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
        let sr = ctx.develop_camera_rgb_striped(&sr_rgb, &rad, &recipe, None).expect("sr2x develop");
        assert_eq!(sr.rgb8.len(), (w * h * 3) as usize);
    }

    #[test]
    fn gpu_burst_merge_double_clipped_sun_has_no_dark_hole() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 400;
        rad_norm.noise_profile = [[1.5e-4, 7.2e-5]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000;
        let mut rad_mid = rad_norm.clone();
        rad_mid.exposure_ns = 4_000_000;
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let make_frame = |ratio: f32| -> Vec<u16> {
            (0..(w * h))
                .map(|i| {
                    let dx = (i % w) as f32 - 32.0;
                    let dy = (i / w) as f32 - 32.0;
                    let r2 = dx * dx + dy * dy;
                    let scene = if r2 < 36.0 { 10.0 } else if r2 < 144.0 { 6.0 } else { 0.20 };
                    (bl + (scene * ratio).clamp(0.0, 1.0) * span).round() as u16
                })
                .collect()
        };
        let fs = make_frame(0.125);
        let fm = make_frame(0.25);
        let fb = make_frame(1.0);
        let frames = vec![
            BurstFrame { bayer_u16: &fs, rad: &rad_short },
            BurstFrame { bayer_u16: &fm, rad: &rad_mid },
            BurstFrame { bayer_u16: &fb, rad: &rad_norm },
            BurstFrame { bayer_u16: &fb, rad: &rad_norm },
        ];
        let res = ctx.merge_burst_gpu(&frames, BurstMergeConfig::default()).expect("gpu merge");
        let center = res.linear_bayer[(32 * w + 32) as usize];
        let rim = res.linear_bayer[(32 * w + 41) as usize];
        assert!(center > 7.0 && center >= rim);
    }

    #[test]
    fn gpu_resident_zero_readback_hdr_matches_readback_path() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (64u32, 64u32);
        let mut rad_norm = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = 200;
        rad_norm.noise_profile = [[1.0e-4, 2.0e-5]; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_832_000;
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let make = |ratio: f32| -> Vec<u16> {
            (0..(w * h))
                .map(|i| {
                    let x = (i % w) as f32 - 32.0;
                    let y = (i / w) as f32 - 32.0;
                    let flux = if x * x + y * y < 100.0 { 3.5 } else { 0.22 };
                    (bl + (flux * ratio).clamp(0.0, 1.0) * span).round() as u16
                })
                .collect()
        };
        let fs = make(2_832_000.0 / 16_000_000.0);
        let fb = make(1.0);
        let frames = vec![
            BurstFrame { bayer_u16: &fs, rad: &rad_short },
            BurstFrame { bayer_u16: &fb, rad: &rad_norm },
            BurstFrame { bayer_u16: &fb, rad: &rad_norm },
            BurstFrame { bayer_u16: &fb, rad: &rad_norm },
        ];
        let mut recipe = DevelopRecipe::default();
        recipe.enable_ultrahdr = true;
        recipe.ultrahdr_rgb_gainmap = false;
        let zero_rb = ctx.merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false).expect("zero-rb");
        let with_rb = ctx.merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &recipe, None, true).expect("with-rb");
        assert!(zero_rb.linear_bayer.is_none());
        assert!(with_rb.linear_bayer.is_some());
        let max_diff = zero_rb.develop.rgb8.iter().zip(with_rb.develop.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert_eq!(max_diff, 0);
    }

    #[test]
    fn gpu_ultra_10frame_dual_bracket_sr2x_forces_fp32_rgb_gainmap_and_trims_arena() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        struct F16Restore<'a>(&'a GpuContext);
        impl Drop for F16Restore<'_> {
            fn drop(&mut self) {
                self.0.set_f16_policy(crate::F16Policy::Auto, true);
            }
        }
        let _restore = F16Restore(&ctx);
        ctx.set_f16_policy(crate::F16Policy::Auto, true);
        let (w, h) = (64u32, 64u32);
        let mut rad_base = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad_base.exposure_ns = 16_000_000;
        rad_base.iso = 400;
        rad_base.noise_profile = [[1.5e-4, 4.0e-5]; 4];
        let mut rad_mid = rad_base.clone();
        rad_mid.exposure_ns = 6_728_000;
        let mut rad_short = rad_base.clone();
        rad_short.exposure_ns = 2_828_000;
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let make = |ratio: f32| -> Vec<u16> {
            (0..(w * h))
                .map(|i| {
                    let x = (i % w) as f32 - 32.0;
                    let y = (i / w) as f32 - 32.0;
                    let flux = if x * x + y * y < 64.0 {
                        4.2
                    } else if (((i % w) / 4) + ((i / w) / 4)) % 2 == 0 {
                        0.15
                    } else {
                        0.48
                    };
                    (bl + (flux * ratio).clamp(0.0, 1.0) * span).round() as u16
                })
                .collect()
        };
        let f_short = make(2_828_000.0 / 16_000_000.0);
        let f_mid = make(6_728_000.0 / 16_000_000.0);
        let f_base = make(1.0);
        let mut frames = Vec::with_capacity(10);
        frames.push(BurstFrame { bayer_u16: &f_short, rad: &rad_short });
        frames.push(BurstFrame { bayer_u16: &f_mid, rad: &rad_mid });
        for _ in 0..8 {
            frames.push(BurstFrame { bayer_u16: &f_base, rad: &rad_base });
        }
        let mut recipe = DevelopRecipe::default();
        recipe.ultra_quality = true;
        recipe.enable_super_res_2x = true;
        recipe.enable_ultrahdr = true;
        recipe.ultrahdr_rgb_gainmap = true;
        recipe.hdr_boost_stops = 3.5;
        recipe.enable_psf_deconv = true;
        recipe.psf_strength = 0.35;
        recipe.local_contrast = 0.12;
        recipe.jpeg_subsampling_444 = true;
        recipe.jpeg_quality = 98;
        let out = ctx
            .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &recipe, None, false)
            .expect("ULTRA 10-frame dual-bracket SR2x");
        assert_eq!(out.frames_used, 10, "ULTRA must merge all 10 frames (ref + 7 normal + 2 short)");
        assert_eq!(out.short_frames_used, 2, "ULTRA must use both -2.5EV and -1.25EV brackets");
        assert_eq!(out.develop.rgb8.len(), (w * 2 * h * 2 * 3) as usize);
        if ctx.is_using_f16_compute() {
            assert!(out.develop.timings.used_f16, "v2.3.0 A7a: ULTRA under AUTO must use hybrid FP16");
            // Verify FORCE_F32 override forces pure FP32 and matches hybrid FP16 within <= 1 LSB.
            ctx.set_f16_policy(crate::F16Policy::ForceF32, true);
            let out_f32 = ctx
                .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &recipe, None, false)
                .expect("ULTRA FORCE_F32");
            assert!(!out_f32.develop.timings.used_f16, "FORCE_F32 must force pure FP32 on ULTRA");
            let max_rgb_diff = out.develop.rgb8.iter().zip(out_f32.develop.rgb8.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let max_gm_diff = out.develop.gainmap_luma.iter().zip(out_f32.develop.gainmap_luma.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(max_rgb_diff <= 1, "ULTRA hybrid FP16 vs FP32 RGB8 max diff {max_rgb_diff} > 1 LSB");
            assert!(max_gm_diff <= 1, "ULTRA hybrid FP16 vs FP32 GainMap max diff {max_gm_diff} > 1 LSB");
        }
        assert_eq!(out.develop.gm_channels, 3, "ULTRA mode must emit 3-ch RGB UltraHDR GainMap");
        assert!(!out.develop.gainmap_luma.is_empty(), "ULTRA GainMap must be non-empty");
        assert!(out.hdr_peak_linear > 3.0, "Dual-bracket HDR peak expected > 3.0, got {}", out.hdr_peak_linear);
        let prof_after = ctx.hardware_profile();
        let sr_bytes_warm: u64 = prof_after.arena_breakdown.iter()
            .filter(|(k, _)| *k == "sr2x_stage")
            .map(|(_, v)| *v).sum();
        assert!(sr_bytes_warm > 0, "PERF-4: ULTRA should keep sr2x_stage warm across consecutive shots until idle trim");
        ctx.trim_idle_arena();
        let prof_idle = ctx.hardware_profile();
        let sr_bytes_idle: u64 = prof_idle.arena_breakdown.iter()
            .filter(|(k, _)| *k == "sr2x_stage" || *k == "inter_a" || *k == "inter_b" || *k == "gm_buf")
            .map(|(_, v)| *v).sum();
        assert_eq!(sr_bytes_idle, 0, "trim_idle_arena must reclaim SR2x/stripe/GainMap buffers: {:?}", prof_idle.arena_breakdown);
        ctx.set_use_f16_compute(false);
    }

    #[test]
    fn gpu_sr2x_2d_hpm_tiling_matches_1d_stripes_bit_exact_with_ultra_optics_and_gainmap() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (96u32, 64u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw12Mipi);
        rad.exposure_ns = 16_000_000;
        rad.iso = 1600;
        rad.noise_profile = [[3e-4, 1e-4]; 4];
        rad.lsc_grid_dims = [2, 2];
        rad.lsc_gains_4phase = [1.0, 1.3, 1.3, 1.8].repeat(4);
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let make = |dx: i32, seed: u64| -> Vec<u16> {
            let mut s = seed;
            (0..(w * h))
                .map(|i| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let n = ((s >> 33) as f32 / (1u32 << 31) as f32 - 0.5) * 0.02;
                    let x = (i % w) as i32 + dx;
                    let y = (i / w) as i32;
                    let v = if ((x - 48) * (x - 48) + (y - 32) * (y - 32)) < 144 {
                        0.96
                    } else if ((x / 5 + y / 7) & 1) == 0 {
                        0.16
                    } else {
                        0.52
                    };
                    (bl + (v + n).clamp(0.0, 1.0) * span).round() as u16
                })
                .collect()
        };
        let f0 = make(0, 1);
        let f1 = make(0, 2);
        let f2 = make(0, 3);
        let frames = vec![
            BurstFrame { bayer_u16: &f0, rad: &rad },
            BurstFrame { bayer_u16: &f1, rad: &rad },
            BurstFrame { bayer_u16: &f2, rad: &rad },
        ];
        let mut recipe = DevelopRecipe::default();
        recipe.ultra_quality = true;
        recipe.enable_super_res_2x = true;
        recipe.enable_ultrahdr = true;
        recipe.ultrahdr_rgb_gainmap = true;
        recipe.hdr_boost_stops = 2.5;
        recipe.enable_psf_deconv = true;
        recipe.psf_strength = 0.4;
        recipe.local_contrast = 0.25;
        recipe.enable_chroma_denoise = true;
        recipe.denoise_strength = 1.0;

        let out_1d = ctx
            .merge_and_develop_sr2x_gpu_inner(&frames, BurstMergeConfig::default(), &recipe, None, false, false, 2048, None, None)
            .expect("sr2x 1D");
        let out_2d = ctx
            .merge_and_develop_sr2x_gpu_inner(&frames, BurstMergeConfig::default(), &recipe, None, false, false, 64, None, None)
            .expect("sr2x 2D tiled");
        assert_eq!(out_1d.develop.rgb8.len(), out_2d.develop.rgb8.len());
        let max_rgb = out_1d.develop.rgb8.iter().zip(out_2d.develop.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm = out_1d.develop.gainmap_luma.iter().zip(out_2d.develop.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_rgb == 0 && max_gm == 0, "2D HPM tiling must be 0-LSB bit-exact vs 1D: max_rgb={max_rgb}, max_gm={max_gm}");
        let pyr_bytes_2d: u64 = ctx.hardware_profile().arena_breakdown.iter()
            .filter(|(k, _)| *k == "chroma_pyr")
            .map(|(_, v)| *v).sum();
        assert!(pyr_bytes_2d > 0, "2D HPM tiling parity test must exercise active chroma_macro_pyr!");

        let mut streamed_rgb = vec![0u8; (w * 2 * h * 2 * 3) as usize];
        let out_w = (w * 2) as usize;
        let out_stream = ctx
            .merge_and_develop_sr2x_gpu_inner(
                &frames, BurstMergeConfig::default(), &recipe, None, false, false, 64,
                Some(&mut |rgba, sy, sh| {
                    let off = (sy as usize) * out_w * 3;
                    let end = off + (sh as usize) * out_w * 3;
                    unpack_rgba_to_rgb8(rgba, &mut streamed_rgb[off..end]);
                    Ok(())
                }),
                None,
            )
            .expect("sr2x 2D streamed");
        assert!(out_stream.develop.rgb8.is_empty());
        assert_eq!(streamed_rgb, out_1d.develop.rgb8);
        assert_eq!(out_stream.develop.gm_channels, 4, "streamed RGB GainMap should use zero-copy 4-ch RGBA fast path");
        assert_eq!(out_1d.develop.gm_channels, 3);
        let mut unpacked_gm = vec![0u8; out_1d.develop.gainmap_luma.len()];
        unpack_rgba_to_rgb8(&out_stream.develop.gainmap_luma, &mut unpacked_gm);
        assert_eq!(unpacked_gm, out_1d.develop.gainmap_luma, "streamed RGBA GainMap RGB bytes must match 3-ch RGB bit-exact");
    }

    #[test]
    fn gpu_v150_sr2x_2d_hpm_exact_with_ldc_tca_fcs_and_32x24x8_bilateral_face_ltm() {
        let ctx = GpuContext::new_headless().expect("headless gpu");
        let (w, h) = (96u32, 72u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw12Mipi);
        rad.exposure_ns = 12_000_000;
        rad.iso = 250;
        rad.noise_profile = [[1.2e-4, 2.5e-5]; 4];
        rad.lens_intrinsic = Some([72.0, 72.0, 48.0, 36.0, 0.0]);
        rad.lens_distortion = Some([-0.06, 0.015, 0.0, 0.0, 0.0]);
        rad.tca_red_poly = [1.0, 0.0025, 0.0];
        rad.tca_blue_poly = [1.0, -0.0020, 0.0];
        rad.face_rois = vec![[0.30, 0.25, 0.65, 0.70]];
        rad.vf_snap_age_ms = 12;
        rad.preview_color_space = Some(cam_core::OutputColorSpace::DisplayP3);
        rad.hal_tonemap_curve = (0..=64)
            .map(|i| {
                let x = (i as f32 / 64.0).powi(2);
                x.powf(1.0 / 2.2)
            })
            .collect();
        let bl = 256.0f32;
        let span = 4095.0 - bl;
        let b: Vec<u16> = (0..(w * h))
            .map(|i| {
                let x = i % w;
                let y = i / w;
                // High-contrast 1-px Nyquist text stripes + bright sky + dark backlit center face!
                let v = if y < 20 {
                    0.88f32
                } else if x >= 10 && x <= 30 && y >= 24 && y <= 52 {
                    if (x & 1) == 0 { 0.06 } else { 0.84 }
                } else {
                    0.12
                };
                (bl + v * span).round() as u16
            })
            .collect();
        let frames = vec![
            BurstFrame { bayer_u16: &b, rad: &rad },
            BurstFrame { bayer_u16: &b, rad: &rad },
            BurstFrame { bayer_u16: &b, rad: &rad },
        ];
        let mut recipe = DevelopRecipe::default();
        recipe.ultra_quality = true;
        recipe.enable_super_res_2x = true;
        recipe.enable_tca_correction = true;
        recipe.enable_psf_deconv = true;
        recipe.psf_strength = 0.38;
        recipe.local_contrast = 0.25;
        recipe.enable_ultrahdr = true;
        recipe.ultrahdr_rgb_gainmap = true;
        recipe.hdr_boost_stops = 2.5;

        let out_1d = ctx
            .merge_and_develop_sr2x_gpu_inner(&frames, BurstMergeConfig::default(), &recipe, None, false, false, 2048, None, None)
            .expect("v150 1D");
        let out_2d = ctx
            .merge_and_develop_sr2x_gpu_inner(&frames, BurstMergeConfig::default(), &recipe, None, false, false, 64, None, None)
            .expect("v150 2D");
        assert!(out_1d.develop.timings.iq_diag.ldc_active, "expected LDC active");
        assert!(out_1d.develop.timings.iq_diag.fcs_active, "expected FCS active");
        let max_rgb = out_1d.develop.rgb8.iter().zip(out_2d.develop.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm = out_1d.develop.gainmap_luma.iter().zip(out_2d.develop.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(
            max_rgb == 0 && max_gm == 0,
            "v1.5.0 2D HPM tiling with LDC+TCA+FCS+32x24x8 bilateral grid must be 0-LSB exact vs 1D: rgb={max_rgb}, gm={max_gm}"
        );
    }
}
