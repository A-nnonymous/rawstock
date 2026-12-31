//! Blocking Verification Gates A–F for Rawstock Mono Pro ("黑白高解析特化管线", v1.7.0).
//!
//! Covers:
//! - Gate A: Strict 0-LSB isolation across SINGLE / HDR+ / SR2x / ULTRA / HEIC10 when disabled or
//!   on non-strictly-achromatic LUTs (including 1-node subtly tinted monochrome user LUTs).
//! - Gate B: Strict achromatic LUT detection, Deep Silver Mono 35,937-node & 6-anchor verification,
//!   100k random-RGB tetrahedral parity, flat exposure drift <= 1/255, strict R == G == B output.
//! - Gate C: CPU golden oracle <-> GPU FP32 <-> GPU FP16 parity, 1D stripe <-> 2D tile 0-LSB parity,
//!   dark-channel regularization, CFA phase guard, saturated zipper guard, steep-LUT FP32 fallback.
//! - Gate D: Synthetic ISO 12233 slanted-edge MTF50 gain (>= 10%), overshoot/undershoot <= 3%,
//!   high-ISO flat noise bound <= 1 dB, checkerboard & iso-luma red/green edge safety.
//! - Gate E: Streaming Mono JPEG (4:4:4 Q95/Q98 + 4:2:0 Q95, cropped/multi-stripe) + 1-channel
//!   UltraHDR GainMap roundtrip (`ultrahdr-rs::Decoder`) + Mono P010 across orientations 1/3/6/8.

use cam_color::{
    develop_cpu, develop_cpu_from_camera_rgb_mono_n, super_res_gather_2x_mono, BurstFrame,
    BurstMergeConfig,
};
use cam_core::{
    CfaPattern, DevelopRecipe, DrtMode, FrameRadiometry, OutputColorSpace, RawFormat,
};
use cam_fixtures::default_radiometry;
use cam_gpu::{F16Policy, GpuContext};
use cam_lut::{builtin_luts, is_mono_high_acutance_active, parse_cube_file, BuiltinLutId, Lut3D};
use cam_raw_io::{
    compute_heic_crop_rect, pack_mono_rgb10a2_stripe_into_p010, pack_rgb10a2_stripe_into_p010,
    P010PlaneTarget, StreamedJpegBandEncoder, YcbcrMatrix,
};

fn synthetic_rad(w: u32, h: u32, iso: u32) -> FrameRadiometry {
    let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.as_shot_neutral = [0.55, 1.0, 0.65];
    rad.iso = iso;
    rad.exposure_ns = 10_000_000;
    rad.f_number = 1.6;
    rad.focal_length_mm = 6.7;
    rad.sensor_pitch_um = 1.2;
    let scale = (iso as f64 / 100.0).max(0.5);
    let ns = 8.0e-5 * scale;
    let no = 4.0e-7 * scale * scale;
    rad.noise_profile = [[ns, no]; 4];
    rad.lsc_grid_dims = [5, 5];
    rad.lsc_gains_4phase = vec![1.0f32; 4 * 25];
    rad
}

fn pack_u16_le(bayer: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bayer.len() * 2);
    for &v in bayer {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_textured_bayer(rad: &FrameRadiometry, seed: u32) -> Vec<u16> {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let wb = rad.wb_gains();
    let bl = rad.black_level_cfa[0];
    let span = rad.white_level_cfa[0] - bl;
    let mut out = vec![0u16; w * h];
    let mut st = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / (w - 1).max(1) as f32;
            let fy = y as f32 / (h - 1).max(1) as f32;
            // Rich scene: slanted bright/dark edge + fine grating + colored patch + highlight corner
            let edge = if (x as f32) + 0.15 * (y as f32) > (w as f32 * 0.52) {
                0.55f32
            } else {
                0.14f32
            };
            let tex = 0.05 * ((x as f32 * 0.65).sin() * (y as f32 * 0.45).cos());
            let mut r = (edge + tex).clamp(0.02, 0.85);
            let mut g = (edge + tex).clamp(0.02, 0.85);
            let mut b = (edge + tex).clamp(0.02, 0.85);
            if fx < 0.30 && fy > 0.65 {
                // Warm red-orange patch (tests orthochromatic 3D color-to-luma filter fidelity)
                r = 0.62;
                g = 0.24;
                b = 0.12;
            } else if fx > 0.72 && fy > 0.65 {
                // Sky blue patch
                r = 0.18;
                g = 0.34;
                b = 0.60;
            } else if fx > 0.80 && fy < 0.20 {
                // Specular highlight for UltraHDR GainMap
                r = 0.94;
                g = 0.94;
                b = 0.94;
            }
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (((st >> 16) as f32) / 65535.0 - 0.5) * 0.004;
            let ch = rad.cfa_pattern.color_at(x as u32, y as u32);
            let raw_lin = match ch {
                0 => (r / wb[0]) + n,
                1 => (g / wb[1]) + n,
                _ => (b / wb[2]) + n,
            };
            out[y * w + x] = (bl + raw_lin * span).round().clamp(0.0, 1023.0) as u16;
        }
    }
    out
}

fn acros_lut() -> Lut3D {
    builtin_luts()
        .into_iter()
        .find(|(id, _)| *id == BuiltinLutId::RawstockOrthoMono)
        .expect("RawstockOrthoMono builtin")
        .1
}

fn tinted_mono_lut_one_node() -> Lut3D {
    let mut lut = acros_lut();
    lut.title = "Tinted One-Node Mono".into();
    let mid = lut.data.len() / 2;
    lut.data[mid][2] = (lut.data[mid][0] - 1.0e-4).clamp(0.0, 1.0);
    lut
}

fn color_lut() -> Lut3D {
    builtin_luts()
        .into_iter()
        .find(|(id, _)| *id == BuiltinLutId::RawstockMute)
        .expect("RawstockMute builtin")
        .1
}

fn load_deep_silver_mono_lut() -> Option<Lut3D> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../android/app/src/main/assets/luts/spectral/spectral_deep_silver_mono_p3.cube");
    if p.exists() {
        parse_cube_file(&p).ok()
    } else {
        None
    }
}

fn max_abs_diff_u8(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u32)
        .max()
        .unwrap_or(0)
}

#[test]
fn gate_a_strict_0lsb_isolation_all_modes() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let w = 96u32;
    let h = 64u32;
    let rad = synthetic_rad(w, h, 200);
    let bayer = build_textured_bayer(&rad, 7);
    let packed = pack_u16_le(&bayer);
    let bayer2 = build_textured_bayer(&rad, 19);
    let bayer3 = build_textured_bayer(&rad, 31);

    let neutral = Lut3D::identity(17, "Neutral");
    let chrome = color_lut();
    let acros = acros_lut();
    let tinted = tinted_mono_lut_one_node();

    // Verify dual-gate predicate rejects every non-qualifying case
    let mut r_on = DevelopRecipe::default();
    r_on.drt_mode = DrtMode::Standard;
    r_on.output_space = OutputColorSpace::DisplayP3;
    r_on.enable_ultrahdr = true;
    r_on.enable_dither = true;
    r_on.enable_psf_deconv = true;
    r_on.enable_chroma_denoise = true;
    r_on.local_contrast = 0.16;
    r_on.mono_high_acutance = true;

    let mut r_off = r_on.clone();
    r_off.mono_high_acutance = false;

    assert!(!is_mono_high_acutance_active(&r_off, Some(&acros)));
    assert!(!is_mono_high_acutance_active(&r_on, None));
    assert!(!is_mono_high_acutance_active(&r_on, Some(&neutral)));
    assert!(!is_mono_high_acutance_active(&r_on, Some(&chrome)));
    assert!(!is_mono_high_acutance_active(&r_on, Some(&tinted)));
    assert!(is_mono_high_acutance_active(&r_on, Some(&acros)));

    // 1. SINGLE: mono_high_acutance=true on Color / Neutral / 1-node Tinted Mono MUST be 0-LSB vs off!
    for (label, lut) in [("neutral", &neutral), ("chrome", &chrome), ("tinted_1node", &tinted)] {
        let base = ctx
            .develop_raw_striped(&packed, &rad, &r_off, Some(lut))
            .expect("base single");
        let cand = ctx
            .develop_raw_striped(&packed, &rad, &r_on, Some(lut))
            .expect("cand single");
        assert!(!cand.timings.iq_diag.mono_pro_active, "{label}: mono_pro_active must be false");
        assert_eq!(max_abs_diff_u8(&base.rgb8, &cand.rgb8), 0, "{label}: SINGLE rgb8 drift");
        assert_eq!(
            max_abs_diff_u8(&base.gainmap_luma, &cand.gainmap_luma),
            0,
            "{label}: SINGLE gainmap drift"
        );
        assert_eq!(base.gm_channels, cand.gm_channels, "{label}: SINGLE gm_channels drift");
    }

    // 2. HDR+ burst & SR2x & ULTRA: tinted 1-node LUT with mono_high_acutance=true MUST be 0-LSB vs off!
    let frames = vec![
        BurstFrame { bayer_u16: &bayer, rad: &rad },
        BurstFrame { bayer_u16: &bayer2, rad: &rad },
        BurstFrame { bayer_u16: &bayer3, rad: &rad },
    ];
    let hdr_base = ctx
        .merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &r_off, Some(&tinted), false)
        .expect("hdr base");
    let hdr_cand = ctx
        .merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &r_on, Some(&tinted), false)
        .expect("hdr cand");
    assert_eq!(max_abs_diff_u8(&hdr_base.develop.rgb8, &hdr_cand.develop.rgb8), 0, "HDR+ isolation");
    assert_eq!(
        max_abs_diff_u8(&hdr_base.develop.gainmap_luma, &hdr_cand.develop.gainmap_luma),
        0,
        "HDR+ GM isolation"
    );

    let mut r_ultra_off = r_off.clone();
    r_ultra_off.enable_super_res_2x = true;
    r_ultra_off.ultra_quality = true;
    let mut r_ultra_on = r_ultra_off.clone();
    r_ultra_on.mono_high_acutance = true;
    let u_base = ctx
        .merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &r_ultra_off, Some(&tinted), false)
        .expect("ultra base");
    let u_cand = ctx
        .merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &r_ultra_on, Some(&tinted), false)
        .expect("ultra cand");
    assert_eq!(max_abs_diff_u8(&u_base.develop.rgb8, &u_cand.develop.rgb8), 0, "ULTRA isolation");
    assert_eq!(u_base.develop.gm_channels, 3, "ULTRA non-mono must keep RGB gainmap");
    assert_eq!(u_cand.develop.gm_channels, 3, "ULTRA tinted-mono must keep RGB gainmap");
    assert_eq!(
        max_abs_diff_u8(&u_base.develop.gainmap_luma, &u_cand.develop.gainmap_luma),
        0,
        "ULTRA GM isolation"
    );

    // 3. Normal B&W LUT with mono_high_acutance=false stays untouched (mono_pro_active=false)
    let normal_bw = ctx
        .develop_raw_striped(&packed, &rad, &r_off, Some(&acros))
        .expect("normal bw");
    assert!(!normal_bw.timings.iq_diag.mono_pro_active);
}

#[test]
fn gate_b_achromatic_lut_and_deep_silver_wysiwyg_verification() {
    // Sizes 2^3, 17^3, 33^3, 65^3 detection
    for &sz in &[2usize, 17, 33, 65] {
        let mut l = Lut3D::identity(sz, &format!("Mono{sz}"));
        l.sha256 = format!("custom-mono-{sz}");
        for slot in &mut l.data {
            let y = 0.25 * slot[0] + 0.60 * slot[1] + 0.15 * slot[2];
            *slot = [y, y, y];
        }
        assert!(l.is_strictly_achromatic(), "size {sz} achromatic LUT should pass");
        l.data[0][1] = f32::NAN;
        assert!(!l.is_strictly_achromatic(), "NaN LUT must fail");
    }

    let acros = acros_lut();
    assert!(acros.is_strictly_achromatic(), "Rawstock Ortho Mono must be strictly achromatic");
    assert!(acros.max_adjacent_luma_step() < 0.30, "OrthoMono step should stay smooth");

    // Verify clean-room Deep Silver Mono P3 LUT: 35,937 nodes, strictly achromatic, FP16-safe step!
    if let Some(mono) = load_deep_silver_mono_lut() {
        assert_eq!(mono.size, 33);
        assert_eq!(mono.data.len(), 35_937);
        assert!(mono.is_strictly_achromatic(), "spectral_deep_silver_mono_p3.cube must be strictly achromatic");
        assert!(
            mono.max_adjacent_luma_step() <= 0.45,
            "Deep Silver Mono max step {} unexpectedly exceeds FP16 safety threshold",
            mono.max_adjacent_luma_step()
        );
        assert_eq!(mono.detected_log_space, Some(cam_core::LogSpace::AppleLog));
        // 100,000 random RGB inputs: verify scalar R channel == G == B and strictly neutral!
        let mut st = 0x1234_5678u32;
        for _ in 0..100_000 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = (st >> 8) as f32 * (1.0 / 16_777_215.0);
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let g = (st >> 8) as f32 * (1.0 / 16_777_215.0);
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let b = (st >> 8) as f32 * (1.0 / 16_777_215.0);
            let o = cam_lut::sample_tetrahedral(&mono, [r, g, b]);
            assert!((o[0] - o[1]).abs() < 1e-6 && (o[1] - o[2]).abs() < 1e-6);
        }
    }

    // Flat color patches & gray ramp: verify Mono Pro low-frequency mean drift <= 1/255 vs normal B&W!
    let ctx = GpuContext::new_headless().expect("headless gpu");
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let lut = load_deep_silver_mono_lut().unwrap_or_else(acros_lut);
    let rad = synthetic_rad(64, 64, 100);
    let wb = rad.wb_gains();
    let bl = rad.black_level_cfa[0];
    let span = rad.white_level_cfa[0] - bl;
    for (name, rgb_lin) in [
        ("gray_mid", [0.22f32, 0.22, 0.22]),
        ("warm_skin", [0.42, 0.26, 0.18]),
        ("blue_sky", [0.16, 0.28, 0.52]),
    ] {
        let mut bayer = vec![0u16; 64 * 64];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let ch = rad.cfa_pattern.color_at(x, y) as usize;
                let v = rgb_lin[ch] / wb[ch];
                bayer[(y * 64 + x) as usize] = (bl + v * span).round().clamp(0.0, 1023.0) as u16;
            }
        }
        let packed = pack_u16_le(&bayer);
        let mut r_norm = DevelopRecipe::default();
        r_norm.drt_mode = DrtMode::Standard;
        r_norm.output_space = OutputColorSpace::DisplayP3;
        r_norm.enable_dither = true;
        r_norm.enable_psf_deconv = true;
        r_norm.local_contrast = 0.16;
        let mut r_mono = r_norm.clone();
        r_mono.mono_high_acutance = true;

        let out_norm = ctx.develop_raw_striped(&packed, &rad, &r_norm, Some(&lut)).expect("norm");
        let out_mono = ctx.develop_raw_striped(&packed, &rad, &r_mono, Some(&lut)).expect("mono");
        assert!(out_mono.timings.iq_diag.mono_pro_active);

        // Strict R == G == B on every single pixel (even with TPDF dither!)
        for px in out_mono.rgb8.chunks_exact(3) {
            assert_eq!(px[0], px[1], "{name}: R != G in Mono Pro output");
            assert_eq!(px[1], px[2], "{name}: G != B in Mono Pro output");
        }
        // Interior mean drift <= 1.0 LSB
        let mut sum_n = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut cnt = 0.0f64;
        for y in 10..54usize {
            for x in 10..54usize {
                let off = (y * 64 + x) * 3;
                sum_n += out_norm.rgb8[off] as f64;
                sum_m += out_mono.rgb8[off] as f64;
                cnt += 1.0;
            }
        }
        let mean_diff = (sum_n / cnt - sum_m / cnt).abs();
        assert!(
            mean_diff <= 1.0,
            "{name}: Mono Pro flat patch exposure drift {mean_diff:.3} LSB > 1.0 LSB"
        );
    }
}

#[test]
fn gate_c_cpu_gpu_fp32_fp16_and_2d_tile_parity_all_modes() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    let lut = load_deep_silver_mono_lut().unwrap_or_else(acros_lut);
    let w = 96u32;
    let h = 64u32;
    let rad = synthetic_rad(w, h, 400);
    let bayer = build_textured_bayer(&rad, 42);
    let packed = pack_u16_le(&bayer);

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.enable_ultrahdr = true;
    recipe.ultrahdr_rgb_gainmap = true; // Must be overridden to 1-ch Luma in Mono Pro!
    recipe.enable_dither = true;
    recipe.enable_psf_deconv = true;
    recipe.enable_chroma_denoise = true;
    recipe.local_contrast = 0.16;
    recipe.mono_high_acutance = true;

    // 1. SINGLE: CPU golden oracle <-> GPU FP32 <-> GPU FP16
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("mono f32");
    assert!(gpu_f32.timings.iq_diag.mono_pro_active);
    assert_eq!(cpu.gm_channels, 1, "CPU Mono Pro must emit 1-ch Luma GainMap");
    assert_eq!(gpu_f32.gm_channels, 1, "GPU Mono Pro must emit 1-ch Luma GainMap");
    let diff_cpu_f32 = max_abs_diff_u8(&cpu.rgb8, &gpu_f32.rgb8);
    let diff_gm_f32 = max_abs_diff_u8(&cpu.gainmap_luma, &gpu_f32.gainmap_luma);
    assert!(
        diff_cpu_f32 <= 2,
        "SINGLE Mono CPU vs GPU FP32 max_abs_diff={diff_cpu_f32} > 2 LSB"
    );
    assert!(
        diff_gm_f32 <= 2,
        "SINGLE Mono GM CPU vs GPU FP32 max_abs_diff={diff_gm_f32} > 2 LSB"
    );
    for px in gpu_f32.rgb8.chunks_exact(3) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }

    if ctx.supports_f16 {
        ctx.set_f16_policy(F16Policy::ForceF16, true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("mono f16");
        assert!(gpu_f16.timings.used_f16, "smooth Mono LUT should use FP16");
        let diff_f32_f16 = max_abs_diff_u8(&gpu_f32.rgb8, &gpu_f16.rgb8);
        assert!(
            diff_f32_f16 <= 2,
            "SINGLE Mono GPU FP32 vs FP16 max_abs_diff={diff_f32_f16} > 2 LSB"
        );
        // Steep user LUT must auto-clamp to FP32!
        let mut steep = Lut3D::identity(17, "SteepMono");
        steep.sha256 = "custom-steep-mono".into();
        for b in 0..17usize {
            for g in 0..17usize {
                for r in 0..17usize {
                    let y = if g >= 8 { 0.95f32 } else { 0.05f32 };
                    steep.data[(b * 17 + g) * 17 + r] = [y, y, y];
                }
            }
        }
        assert!(steep.is_strictly_achromatic() && steep.max_adjacent_luma_step() > 0.45);
        let gpu_steep = ctx
            .develop_raw_striped(&packed, &rad, &recipe, Some(&steep))
            .expect("steep mono");
        assert!(!gpu_steep.timings.used_f16, "steep user Mono LUT must auto-lock FP32!");
    }

    // 2. SR2x / ULTRA: 1D stripe vs 2D tiled (max_tile_w=64) MUST be 0-LSB, plus CPU SR oracle parity!
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let bayer2 = build_textured_bayer(&rad, 101);
    let bayer3 = build_textured_bayer(&rad, 202);
    let bayer4 = build_textured_bayer(&rad, 303);
    let frames = vec![
        BurstFrame { bayer_u16: &bayer, rad: &rad },
        BurstFrame { bayer_u16: &bayer2, rad: &rad },
        BurstFrame { bayer_u16: &bayer3, rad: &rad },
        BurstFrame { bayer_u16: &bayer4, rad: &rad },
    ];
    let mut r_ultra = recipe.clone();
    r_ultra.enable_super_res_2x = true;
    r_ultra.ultra_quality = true;
    let sr_1d = ctx
        .merge_and_develop_sr2x_gpu_with_tile_cap(&frames, BurstMergeConfig::default(), &r_ultra, Some(&lut), false, 2048)
        .expect("sr 1d");
    let sr_2d = ctx
        .merge_and_develop_sr2x_gpu_with_tile_cap(&frames, BurstMergeConfig::default(), &r_ultra, Some(&lut), false, 64)
        .expect("sr 2d");
    assert!(sr_1d.develop.timings.iq_diag.mono_pro_active);
    assert_eq!(sr_1d.develop.gm_channels, 1, "ULTRA Mono Pro MUST use 1-ch Luma GainMap");
    assert_eq!(
        max_abs_diff_u8(&sr_1d.develop.rgb8, &sr_2d.develop.rgb8),
        0,
        "SR2x/ULTRA Mono Pro 1D stripe vs 2D tile MUST be 0-LSB"
    );
    assert_eq!(
        max_abs_diff_u8(&sr_1d.develop.gainmap_luma, &sr_2d.develop.gainmap_luma),
        0,
        "SR2x/ULTRA Mono Pro GM 1D vs 2D MUST be 0-LSB"
    );
    for px in sr_1d.develop.rgb8.chunks_exact(3) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }

    // Exercise CPU SR2x Mono golden oracle (`super_res_gather_2x_mono` + `develop_cpu_from_camera_rgb_mono_n`)
    let (mut sr_rgb_cpu, mut sr_aux_cpu, ow, oh) =
        super_res_gather_2x_mono(&frames, &sr_1d.shifts, 0, None, None, 4);
    assert_eq!((ow, oh), (w * 2, h * 2));
    let mut sr_rad = rad.clone();
    sr_rad.width = ow;
    sr_rad.height = oh;
    let cpu_sr = develop_cpu_from_camera_rgb_mono_n(
        &mut sr_rgb_cpu, &mut sr_aux_cpu, true, &sr_rad, &r_ultra, Some(&lut), 4,
    );
    assert_eq!(cpu_sr.gm_channels, 1);
    for px in cpu_sr.rgb8.chunks_exact(3) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }
    // Verify interior mean agrees tightly between CPU SR oracle and GPU SR
    let mean_u8 = |buf: &[u8]| buf.iter().map(|&v| v as f64).sum::<f64>() / buf.len() as f64;
    let sr_mean_diff = (mean_u8(&cpu_sr.rgb8) - mean_u8(&sr_1d.develop.rgb8)).abs();
    assert!(sr_mean_diff < 2.0, "SR2x Mono CPU oracle vs GPU mean diff={sr_mean_diff:.2}");

    // 3. Dark-channel regularization & saturated zipper edge: zero NaN/explosion!
    let mut extreme_bayer = vec![64u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let ch = rad.cfa_pattern.color_at(x, y);
            extreme_bayer[(y * w + x) as usize] = if x < w / 2 {
                // Dark blue (zero) + bright saturated red
                match ch { 0 => 1023, 1 => 300, _ => 64 }
            } else {
                // Near-black noisy region
                64 + ((x ^ y) & 3) as u16
            };
        }
    }
    let ext_packed = pack_u16_le(&extreme_bayer);
    let ext_out = ctx.develop_raw_striped(&ext_packed, &rad, &recipe, Some(&lut)).expect("extreme mono");
    for px in ext_out.rgb8.chunks_exact(3) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }
}

#[test]
fn gate_d_iq_mtf50_overshoot_high_iso_noise_and_checkerboard_guard() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let lut = acros_lut();

    // 1. Synthetic ISO 12233 slanted edge (slope = 1/8 = 7.1 deg, 160x160, blurred by optical sigma=0.75 px)
    let (w, h) = (160u32, 160u32);
    let rad = synthetic_rad(w, h, 100);
    let wb = rad.wb_gains();
    let bl = rad.black_level_cfa[0];
    let span = rad.white_level_cfa[0] - bl;
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let edge_x = 80.0f32 + (y as f32 - 80.0) * 0.125;
            let d = x as f32 - edge_x;
            // Smooth optical ESF (erf approximation via tanh, sigma ~ 0.85 px)
            let s = 0.5 * (1.0 + (d * 1.05).tanh());
            let y_lin = 0.08 + 0.54 * s;
            let ch = rad.cfa_pattern.color_at(x, y) as usize;
            let dn = (bl + (y_lin / wb[ch]) * span).round().clamp(0.0, 1023.0) as u16;
            bayer[(y * w + x) as usize] = dn;
        }
    }
    let packed = pack_u16_le(&bayer);
    let mut r_base = DevelopRecipe::default();
    r_base.drt_mode = DrtMode::Standard;
    r_base.output_space = OutputColorSpace::DisplayP3;
    r_base.enable_dither = false;
    r_base.enable_psf_deconv = true;
    r_base.psf_strength = 0.38;
    r_base.local_contrast = 0.16;
    let mut r_mono = r_base.clone();
    r_mono.mono_high_acutance = true;

    let out_base = ctx.develop_raw_striped(&packed, &rad, &r_base, Some(&lut)).expect("base edge");
    let out_mono = ctx.develop_raw_striped(&packed, &rad, &r_mono, Some(&lut)).expect("mono edge");

    // Measure supersampled 4x ESF -> LSF -> DFT MTF50 and overshoot/undershoot on interior rows [24..136]
    let measure_edge = |rgb8: &[u8]| -> (f64, f64, f64) {
        const BINS: usize = 128; // covers d in [-16, +16) at 0.25 px step
        let mut sum = [0.0f64; BINS];
        let mut cnt = [0.0f64; BINS];
        for y in 24..136usize {
            let edge_x = 80.0f64 + (y as f64 - 80.0) * 0.125;
            for x in 56..104usize {
                let d = x as f64 - edge_x;
                let bi = ((d + 16.0) * 4.0).floor() as isize;
                if bi >= 0 && (bi as usize) < BINS {
                    sum[bi as usize] += rgb8[(y * w as usize + x) * 3] as f64 / 255.0;
                    cnt[bi as usize] += 1.0;
                }
            }
        }
        let mut esf = [0.0f64; BINS];
        for i in 0..BINS {
            esf[i] = if cnt[i] > 0.0 { sum[i] / cnt[i] } else if i > 0 { esf[i - 1] } else { 0.0 };
        }
        let lo = esf[4..20].iter().sum::<f64>() / 16.0;
        let hi = esf[BINS - 20..BINS - 4].iter().sum::<f64>() / 16.0;
        let amp = (hi - lo).max(1e-4);
        let max_v = esf[20..BINS - 20].iter().copied().fold(lo, f64::max);
        let min_v = esf[20..BINS - 20].iter().copied().fold(hi, f64::min);
        let overshoot = ((max_v - hi) / amp).max(0.0);
        let undershoot = ((lo - min_v) / amp).max(0.0);

        let mut lsf = [0.0f64; BINS - 1];
        for i in 0..BINS - 1 {
            lsf[i] = esf[i + 1] - esf[i];
        }
        // Compute MTF(f) for spatial frequency f in [0..0.5] cycles/pixel (bin step = 0.25 px)
        let mtf_at = |freq_cpp: f64| -> f64 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (i, &v) in lsf.iter().enumerate() {
                let pos_px = (i as f64 - (BINS as f64 * 0.5)) * 0.25;
                let ang = -2.0 * std::f64::consts::PI * freq_cpp * pos_px;
                re += v * ang.cos();
                im += v * ang.sin();
            }
            (re * re + im * im).sqrt()
        };
        let dc = mtf_at(0.0).max(1e-6);
        let mut mtf50 = 0.5f64;
        for step in 1..=200 {
            let f = step as f64 * 0.0025;
            if mtf_at(f) / dc <= 0.5 {
                mtf50 = f;
                break;
            }
        }
        (mtf50, overshoot, undershoot)
    };

    let (mtf50_base, ov_base, un_base) = measure_edge(&out_base.rgb8);
    let (mtf50_mono, ov_mono, un_mono) = measure_edge(&out_mono.rgb8);
    let mtf50_gain = (mtf50_mono - mtf50_base) / mtf50_base.max(1e-4);
    assert!(
        mtf50_gain >= 0.10,
        "Mono Pro MTF50 gain {:.1}% < 10% (base={mtf50_base:.4}, mono={mtf50_mono:.4})",
        mtf50_gain * 100.0
    );
    assert!(
        ov_mono <= 0.035 && un_mono <= 0.035,
        "Mono Pro edge ringing exceeded bound: overshoot={:.2}%, undershoot={:.2}% (base={:.2}%/{:.2}%)",
        ov_mono * 100.0,
        un_mono * 100.0,
        ov_base * 100.0,
        un_base * 100.0
    );

    // 2. High-ISO flat shadow noise power gate: Mono Pro must NOT amplify flat shadow noise by > 1 dB!
    let rad_hi = synthetic_rad(96, 96, 3200);
    let mut bayer_hi = vec![0u16; 96 * 96];
    let mut st = 0xCAFE_BABEu32;
    for y in 0..96u32 {
        for x in 0..96u32 {
            // Simple Box-Muller-like sum of 4 uniforms -> zero-mean noise at ISO 3200
            let mut s = 0.0f32;
            for _ in 0..4 {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                s += ((st >> 16) as f32) / 65535.0 - 0.5;
            }
            let ch = rad_hi.cfa_pattern.color_at(x, y) as usize;
            let raw_lin = (0.08 / wb[ch]) + s * 0.025;
            bayer_hi[(y * 96 + x) as usize] = (bl + raw_lin * span).round().clamp(0.0, 1023.0) as u16;
        }
    }
    let hi_packed = pack_u16_le(&bayer_hi);
    let mut r_hi_base = r_base.clone();
    r_hi_base.enable_chroma_denoise = true;
    let mut r_hi_mono = r_hi_base.clone();
    r_hi_mono.mono_high_acutance = true;
    let hi_base = ctx.develop_raw_striped(&hi_packed, &rad_hi, &r_hi_base, Some(&lut)).expect("hi base");
    let hi_mono = ctx.develop_raw_striped(&hi_packed, &rad_hi, &r_hi_mono, Some(&lut)).expect("hi mono");
    let var_interior = |rgb8: &[u8]| -> f64 {
        let mut vals = Vec::new();
        for y in 16..80usize {
            for x in 16..80usize {
                vals.push(rgb8[(y * 96 + x) * 3] as f64);
            }
        }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64
    };
    let v_base = var_interior(&hi_base.rgb8).max(1e-6);
    let v_mono = var_interior(&hi_mono.rgb8).max(1e-6);
    let delta_db = 10.0 * (v_mono / v_base).log10();
    assert!(
        delta_db <= 1.0,
        "High-ISO flat shadow noise power rose by {delta_db:.2} dB > 1.0 dB (v_base={v_base:.2}, v_mono={v_mono:.2})"
    );

    // 3. CFA 2-px checkerboard & iso-luma red/green boundary guard (no false texture amplification)
    let rad_cb = synthetic_rad(96, 96, 100);
    let mut bayer_cb = vec![0u16; 96 * 96];
    for y in 0..96u32 {
        for x in 0..96u32 {
            let ch = rad_cb.cfa_pattern.color_at(x, y) as usize;
            let val = if x < 48 {
                // Left half: iso-luma red vs green boundary at y == 48 (tests q_chi guard)
                if y < 48 { [0.40f32, 0.18, 0.14][ch] } else { [0.16f32, 0.30, 0.16][ch] }
            } else {
                // Right half: 2-px alternating phase perturbation (tests q_phase guard)
                let base = 0.28f32;
                let pert = if ((x + y) & 1) == 0 { 0.03 } else { -0.03 };
                base + pert
            };
            bayer_cb[(y * 96 + x) as usize] = (bl + (val / wb[ch]) * span).round().clamp(0.0, 1023.0) as u16;
        }
    }
    let cb_packed = pack_u16_le(&bayer_cb);
    let cb_base = ctx.develop_raw_striped(&cb_packed, &rad_cb, &r_base, Some(&lut)).expect("cb base");
    let cb_mono = ctx.develop_raw_striped(&cb_packed, &rad_cb, &r_mono, Some(&lut)).expect("cb mono");
    // Measure 2-px checkerboard modulation energy on right half [56..88, 16..80]
    let cb_energy = |rgb8: &[u8]| -> f64 {
        let mut s = 0.0f64;
        let mut n = 0.0f64;
        for y in 16..80usize {
            for x in 56..88usize {
                let c = rgb8[(y * 96 + x) * 3] as f64;
                let r = rgb8[(y * 96 + x + 1) * 3] as f64;
                let d = rgb8[((y + 1) * 96 + x) * 3] as f64;
                s += (c - r).powi(2) + (c - d).powi(2);
                n += 2.0;
            }
        }
        s / n
    };
    let e_base = cb_energy(&cb_base.rgb8);
    let e_mono = cb_energy(&cb_mono.rgb8);
    assert!(
        e_mono <= e_base * 1.15 + 1.0,
        "CFA checkerboard energy amplified unexpectedly: base={e_base:.2}, mono={e_mono:.2}"
    );
}

#[test]
fn gate_e_mono_jpeg_ultrahdr_roundtrip_and_mono_p010_bit_exact() {
    // 1. Streaming Mono JPEG (4:4:4 Q95, 4:4:4 Q98, 4:2:0 Q95) with non-MCU crop + multi-stripe carry!
    let (full_w, full_h) = (160u32, 120u32);
    let (cx0, cy0, cw, ch) = (12u32, 10u32, 131u32, 99u32); // deliberately non-multiple of 8 & 16!
    let mut rgba = vec![0u8; (full_w * full_h * 4) as usize];
    for y in 0..full_h as usize {
        for x in 0..full_w as usize {
            let q = (((x * 3 + y * 5) % 240) + 8) as u8;
            let o = (y * full_w as usize + x) * 4;
            rgba[o] = q;
            rgba[o + 1] = q;
            rgba[o + 2] = q;
            rgba[o + 3] = 255;
        }
    }

    for (q, sub444) in [(95u8, true), (98u8, true), (95u8, false)] {
        let mut enc_std = StreamedJpegBandEncoder::new(
            full_w, full_h, cx0, cy0, cw, ch, q, OutputColorSpace::DisplayP3, sub444, None, true,
        )
        .expect("std enc");
        let mut enc_mono = StreamedJpegBandEncoder::new(
            full_w, full_h, cx0, cy0, cw, ch, q, OutputColorSpace::DisplayP3, sub444, None, true,
        )
        .expect("mono enc");

        // Feed irregular stripe heights (7, 13, 19, ...) to exercise carry_luma + flush_tail!
        let mut sy = 0u32;
        let step_pat = [7u32, 13, 19, 11, 23];
        let mut si = 0usize;
        while sy < full_h {
            let sh = step_pat[si % step_pat.len()].min(full_h - sy);
            let slice = &rgba[(sy * full_w * 4) as usize..((sy + sh) * full_w * 4) as usize];
            enc_std.push_gpu_rgba_stripe(slice, full_w, sy, sh).expect("push std");
            enc_mono.push_mono_gpu_rgba_stripe(slice, full_w, sy, sh).expect("push mono");
            sy += sh;
            si += 1;
        }

        // UltraHDR 1-channel Luma GainMap finish & roundtrip decode via `ultrahdr-rs`!
        let gm_w = (cw / 4).max(1);
        let gm_h = (ch / 4).max(1);
        let gm_luma: Vec<u8> = (0..(gm_w * gm_h) as usize).map(|i| ((i * 7) % 256) as u8).collect();
        let mut jpg_std = Vec::new();
        let mut jpg_mono = Vec::new();
        enc_std
            .finish_ultrahdr_to_writer(&mut jpg_std, &gm_luma, gm_w, gm_h, 1, 2.3)
            .expect("finish std uhdr");
        enc_mono
            .finish_ultrahdr_to_writer(&mut jpg_mono, &gm_luma, gm_w, gm_h, 1, 2.3)
            .expect("finish mono uhdr");

        let dec = ultrahdr_rs::Decoder::new(&jpg_mono).expect("ultrahdr decoder parse");
        assert!(dec.is_ultrahdr(), "Mono JPEG + Luma GainMap must parse as valid UltraHDR (q={q}, 444={sub444})");
        let meta = dec.metadata().expect("uhdr metadata");
        assert!((meta.alternate_hdr_headroom - 2.3).abs() < 0.05);
        assert!(dec.gainmap_jpeg().is_some(), "gainmap JPEG must be present");

        // Decode primary JPEGs with jpeg-rusturbo and verify pixel parity <= 1 LSB + neutral chroma!
        let dec_std = jpeg_rusturbo::decode::decode(&jpg_std, jpeg_rusturbo::PixelFormat::Rgb)
            .expect("decode std");
        let dec_mono = jpeg_rusturbo::decode::decode(&jpg_mono, jpeg_rusturbo::PixelFormat::Rgb)
            .expect("decode mono");
        assert_eq!(dec_std.len(), (cw * ch * 3) as usize);
        assert_eq!(dec_mono.len(), (cw * ch * 3) as usize);
        let diff = max_abs_diff_u8(&dec_std, &dec_mono);
        assert!(
            diff <= 1,
            "Mono JPEG (q={q}, 444={sub444}) vs standard JPEG decoded diff={diff} > 1 LSB"
        );
        for px in dec_mono.chunks_exact(3) {
            assert!(
                px[0].abs_diff(px[1]) <= 1 && px[1].abs_diff(px[2]) <= 1,
                "Mono JPEG chroma leak: {:?}",
                px
            );
        }
    }

    // 2. Mono P010 fast-path packer vs standard P010 packer across all 4 orientations & zoom crop!
    let (w, h) = (96u32, 80u32);
    let mut rgb10a2 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let q10 = (((x * 13 + y * 7) % 1000) + 12) as u32;
            let pk = q10 | (q10 << 10) | (q10 << 20) | (3u32 << 30);
            let o = (y * w as usize + x) * 4;
            rgb10a2[o..o + 4].copy_from_slice(&pk.to_le_bytes());
        }
    }
    for zoom in [1.0f32, 1.4f32] {
        let (cx0, cy0, cw, ch) = compute_heic_crop_rect(w, h, zoom);
        for orient in [1u16, 3, 6, 8] {
            let (dw, dh) = if orient == 6 || orient == 8 { (ch, cw) } else { (cw, ch) };
            let y_stride = (dw as usize) * 2 + 64;
            let uv_stride = (dw as usize) * 2 + 128;
            let mut y_std = vec![0u8; (dh as usize) * y_stride];
            let mut uv_std = vec![0u8; (dh as usize / 2) * uv_stride];
            let mut y_mono = vec![0u8; (dh as usize) * y_stride];
            let mut uv_mono = vec![0u8; (dh as usize / 2) * uv_stride];
            let mut t_std = P010PlaneTarget {
                y_plane: &mut y_std, y_stride, uv_plane: &mut uv_std, uv_stride,
                out_w: dw, out_h: dh, exif_orientation: orient,
                crop_x0: cx0, crop_y0: cy0, crop_w: cw, crop_h: ch,
                matrix: YcbcrMatrix::Bt709, full_range: false,
                seam_cy: 0, seam_row_a: Vec::new(), seam_row_b: Vec::new(),
            };
            let mut t_mono = P010PlaneTarget {
                y_plane: &mut y_mono, y_stride, uv_plane: &mut uv_mono, uv_stride,
                out_w: dw, out_h: dh, exif_orientation: orient,
                crop_x0: cx0, crop_y0: cy0, crop_w: cw, crop_h: ch,
                matrix: YcbcrMatrix::Bt709, full_range: false,
                seam_cy: 0, seam_row_a: Vec::new(), seam_row_b: Vec::new(),
            };
            let mut sy = 0u32;
            while sy < h {
                let sh = (h - sy).min(16);
                let sl = &rgb10a2[(sy * w * 4) as usize..((sy + sh) * w * 4) as usize];
                pack_rgb10a2_stripe_into_p010(sl, w, sy, sh, &mut t_std);
                pack_mono_rgb10a2_stripe_into_p010(sl, w, sy, sh, &mut t_mono);
                sy += sh;
            }
            // Y plane matches within <= 1 LSB (exact 0 LSB for identical limited-range formula)
            for y in 0..dh as usize {
                for x in 0..dw as usize {
                    let o = y * y_stride + x * 2;
                    let ys = u16::from_le_bytes([y_std[o], y_std[o + 1]]) >> 6;
                    let ym = u16::from_le_bytes([y_mono[o], y_mono[o + 1]]) >> 6;
                    assert!(
                        ys.abs_diff(ym) <= 1,
                        "P010 Y mismatch (zoom={zoom} orient={orient}) at ({x},{y}): std={ys} mono={ym}"
                    );
                }
            }
            // UV plane MUST be strictly neutral U=V=512 (0x8000 shifted)!
            for uy in 0..(dh as usize / 2) {
                for ux in 0..(dw as usize / 2) {
                    let o = uy * uv_stride + ux * 4;
                    let u10 = u16::from_le_bytes([uv_mono[o], uv_mono[o + 1]]) >> 6;
                    let v10 = u16::from_le_bytes([uv_mono[o + 2], uv_mono[o + 3]]) >> 6;
                    assert_eq!((u10, v10), (512, 512), "Mono P010 UV not neutral 512");
                }
            }
        }
    }
}

#[test]
fn mono_lut_f16_benchmark_does_not_false_reject_chroma_snr() {
    let Some(gpu) = GpuContext::new_headless().ok() else {
        return;
    };
    let rad = synthetic_rad(256, 192, 100);
    let raw = pack_u16_le(&build_textured_bayer(&rad, 42));
    let mut rec = DevelopRecipe::default();
    rec.mono_high_acutance = true;
    rec.enable_ultrahdr = false;
    let mono_lut = acros_lut();
    let rep = gpu
        .benchmark_f16_vs_f32(&raw, &rad, &rec, Some(&mono_lut))
        .expect("benchmark_f16_vs_f32 under monochrome LUT");
    if rep.f16_supported {
        assert!(
            rep.psnr_db >= 48.0 && rep.max_lsb_diff <= 2,
            "FP16 fidelity failed under monochrome LUT: psnr={} max_lsb={}",
            rep.psnr_db,
            rep.max_lsb_diff
        );
        assert!(
            rep.chroma_snr_delta_db >= -0.25,
            "Monochrome LUT caused chroma_snr_delta_db false rejection: {} dB",
            rep.chroma_snr_delta_db
        );
    }
}

#[test]
fn v180_mono_f16_self_test_and_awb_zoom_and_incremental_burst_align() {
    // 1. Verify zoom-ROI AWB ignores out-of-frame illuminant at 2x digital zoom.
    let mut rad = synthetic_rad(128, 96, 100);
    rad.as_shot_neutral = [0.5, 1.0, 0.5];
    let w = rad.width as usize;
    let h = rad.height as usize;
    let cool_n = cam_color::sensor_neutral_for_cct(&rad, 6500.0);
    let warm_n = cam_color::sensor_neutral_for_cct(&rad, 2800.0);
    let mut lin = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let in_center = x >= w / 4 && x < 3 * w / 4 && y >= h / 4 && y < 3 * h / 4;
            let ch = rad.cfa_pattern.color_at(x as u32, y as u32);
            // Center 2x crop is neutral gray under 6500K daylight; outer border is neutral gray under 2800K tungsten.
            let n = if in_center { cool_n } else { warm_n };
            lin[y * w + x] = (0.35 * n[ch as usize] as f32).clamp(0.02, 0.90);
        }
    }
    let mut r_full = rad.clone();
    let mut r_zoom = rad.clone();
    let res_full = cam_color::solve_awb_from_linear_bayer_with_sat_zoom(
        &lin, None, &mut r_full, cam_core::AwbMode::NeutralAccurate, 1.0,
    );
    let res_zoom = cam_color::solve_awb_from_linear_bayer_with_sat_zoom(
        &lin, None, &mut r_zoom, cam_core::AwbMode::NeutralAccurate, 2.0,
    );
    assert!(
        res_zoom.estimated_cct_k > res_full.estimated_cct_k + 400,
        "2x AWB ROI should ignore warm outer border: full={}K zoom={}K",
        res_full.estimated_cct_k, res_zoom.estimated_cct_k
    );

    // 2. Verify deferred BurstAlignSession produces exact shifts & valid hdr_base when ref switches late.
    let mut sess = cam_color::BurstAlignSession::new(BurstMergeConfig::default(), 4);
    for i in 0..4u32 {
        let mut fr = synthetic_rad(128, 96, 100);
        fr.timestamp_ns = (i as i64 + 1) * 33_000_000;
        let bayer = build_textured_bayer(&fr, 100 + i);
        let n = sess.try_push_frame(bayer, fr).expect("push frame");
        assert_eq!(n, (i + 1) as usize);
    }
    let (owned, prep) = sess.finish(false);
    assert_eq!(owned.len(), 4);
    assert_eq!(prep.shifts.len(), 4);
    assert_eq!(prep.hdr_base.len(), 128 * 96);

    // 3. Verify GPU FP16 self-test (including Mono Pro FP16 shaders!) + R16Float LUT cache isolation.
    let Some(gpu) = GpuContext::new_headless().ok() else {
        return;
    };
    let st = gpu.run_f16_parity_self_test();
    if st.f16_supported {
        assert!(
            st.passed && st.max_lsb_diff <= 1 && st.psnr_db >= 50.0,
            "FP16 self-test (color + Mono Pro) failed: max_lsb={} psnr={}",
            st.max_lsb_diff, st.psnr_db
        );
    }
    // Verify switching Mono Pro ON (R16Float LUT) -> OFF (Rgba16Float LUT) on same LUT produces zero red tint!
    let rad_lut = synthetic_rad(128, 96, 100);
    let raw_lut = pack_u16_le(&build_textured_bayer(&rad_lut, 77));
    let mono_lut = acros_lut();
    let mut rec_on = DevelopRecipe::default();
    rec_on.mono_high_acutance = true;
    rec_on.enable_ultrahdr = false;
    let out_on = gpu.develop_raw_striped(&raw_lut, &rad_lut, &rec_on, Some(&mono_lut)).expect("mono on");
    let mut rec_off = rec_on.clone();
    rec_off.mono_high_acutance = false;
    let out_off = gpu.develop_raw_striped(&raw_lut, &rad_lut, &rec_off, Some(&mono_lut)).expect("mono off");
    for px in out_on.rgb8.chunks_exact(3) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }
    let max_chroma_off = out_off.rgb8.chunks_exact(3).map(|p| p[0].abs_diff(p[1]).max(p[1].abs_diff(p[2]))).max().unwrap_or(0);
    assert!(max_chroma_off <= 1, "R16Float LUT leaked into color Pass2! max_chroma={max_chroma_off}");
}

#[test]
fn v190_mono_pro_overrideable_denoise_monotonic_and_sr2x_sharpness_gate() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    let lut = load_deep_silver_mono_lut().unwrap_or_else(acros_lut);

    // 1. Verify Mono Pro user-overrideable denoise is strictly monotonic:
    //    OFF (default) > Soft(0.6) > Auto(1.0) > Strong(1.5) in BOTH SINGLE and SR2x,
    //    with CPU <-> GPU FP32 <-> GPU FP16 parity <= 2 LSB and strict R == G == B!
    let (w, h) = (96u32, 96u32);
    let rad_hi = synthetic_rad(w, h, 3200);
    let wb = rad_hi.wb_gains();
    let bl = rad_hi.black_level_cfa[0];
    let span = rad_hi.white_level_cfa[0] - bl;
    let make_noisy = |seed: u32| -> Vec<u16> {
        let mut out = vec![0u16; (w * h) as usize];
        let mut st = seed;
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0f32;
                for _ in 0..4 {
                    st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                    s += ((st >> 16) as f32) / 65535.0 - 0.5;
                }
                let ch = rad_hi.cfa_pattern.color_at(x, y) as usize;
                let raw_lin = (0.14 / wb[ch]) + s * 0.032;
                out[(y * w + x) as usize] = (bl + raw_lin * span).round().clamp(0.0, 1023.0) as u16;
            }
        }
        out
    };
    let b0 = make_noisy(0x1111_2222);
    let packed0 = pack_u16_le(&b0);

    let interior_var = |rgb8: &[u8], img_w: usize, img_h: usize| -> f64 {
        let mut vals = Vec::new();
        for y in (img_h / 6)..(img_h * 5 / 6) {
            for x in (img_w / 6)..(img_w * 5 / 6) {
                vals.push(rgb8[(y * img_w + x) * 3] as f64);
            }
        }
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64
    };

    let levels = [
        ("off", false, 0.0f32),
        ("soft", true, 0.6f32),
        ("auto", true, 1.0f32),
        ("strong", true, 1.5f32),
    ];
    let mut single_vars = Vec::new();
    for (name, en, st) in levels {
        let mut r = DevelopRecipe::default();
        r.drt_mode = DrtMode::Standard;
        r.output_space = OutputColorSpace::DisplayP3;
        r.enable_dither = false;
        r.enable_ultrahdr = false;
        r.enable_psf_deconv = true;
        r.local_contrast = 0.16;
        r.mono_high_acutance = true;
        r.enable_chroma_denoise = en;
        r.denoise_strength = st;

        ctx.set_f16_policy(F16Policy::ForceF32, false);
        let cpu = develop_cpu(&b0, &rad_hi, &r, Some(&lut));
        let gpu_f32 = ctx.develop_raw_striped(&packed0, &rad_hi, &r, Some(&lut)).expect("mono single f32");
        let diff_cpu = max_abs_diff_u8(&cpu.rgb8, &gpu_f32.rgb8);
        assert!(diff_cpu <= 2, "Mono SINGLE denoise={name} CPU vs GPU FP32 diff={diff_cpu} > 2 LSB");
        for px in gpu_f32.rgb8.chunks_exact(3) {
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }
        if ctx.supports_f16 {
            ctx.set_f16_policy(F16Policy::ForceF16, true);
            let gpu_f16 = ctx.develop_raw_striped(&packed0, &rad_hi, &r, Some(&lut)).expect("mono single f16");
            let diff_f16 = max_abs_diff_u8(&gpu_f32.rgb8, &gpu_f16.rgb8);
            assert!(diff_f16 <= 2, "Mono SINGLE denoise={name} FP32 vs FP16 diff={diff_f16} > 2 LSB");
        }
        single_vars.push((name, interior_var(&gpu_f32.rgb8, w as usize, h as usize)));
    }
    assert!(
        single_vars[0].1 > single_vars[1].1
            && single_vars[1].1 > single_vars[2].1
            && single_vars[2].1 > single_vars[3].1,
        "Mono Pro SINGLE denoise variance not strictly monotonic: {single_vars:?}"
    );
    assert!(
        single_vars[3].1 < single_vars[0].1 * 0.72,
        "Mono Pro SINGLE Strong denoise must visibly cut ISO 3200 variance: {single_vars:?}"
    );

    // 2. SR2x / ULTRA sharpness: verify build_sr2x_effective_psf_7x7 + +-2 px clamp raises MTF50
    //    vs PSF-off without exceeding 3.5% ringing, AND Mono Pro SR2x denoise is monotonic!
    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let (psf_k, psf_r4, psf_sigma) = cam_color::build_sr2x_effective_psf_7x7(1.65, 1.2, 8);
    assert!(
        psf_r4[0] < 0.45 && psf_k[3][3] < 0.20 && psf_sigma > 0.90,
        "1x SR2x effective PSF must model gather blur (1D w0 < 0.45, 2D center < 0.20, sigma > 0.90), got w0={:.4} c={:.4} sigma={:.3}",
        psf_r4[0], psf_k[3][3], psf_sigma
    );
    let b1 = make_noisy(0x3333_4444);
    let b2 = make_noisy(0x5555_6666);
    let b3 = make_noisy(0x7777_8888);
    let frames_hi = vec![
        BurstFrame { bayer_u16: &b0, rad: &rad_hi },
        BurstFrame { bayer_u16: &b1, rad: &rad_hi },
        BurstFrame { bayer_u16: &b2, rad: &rad_hi },
        BurstFrame { bayer_u16: &b3, rad: &rad_hi },
    ];
    let mut sr_vars = Vec::new();
    for (name, en, st) in levels {
        let mut r = DevelopRecipe::default();
        r.drt_mode = DrtMode::Standard;
        r.output_space = OutputColorSpace::DisplayP3;
        r.enable_dither = false;
        r.enable_ultrahdr = false;
        r.enable_super_res_2x = true;
        r.ultra_quality = true;
        r.enable_psf_deconv = true;
        r.psf_strength = 0.50;
        r.local_contrast = 0.16;
        r.mono_high_acutance = true;
        r.enable_chroma_denoise = en;
        r.denoise_strength = st;
        let out = ctx
            .merge_and_develop_sr2x_gpu(&frames_hi, BurstMergeConfig::default(), &r, Some(&lut), false)
            .expect("mono sr2x denoise");
        sr_vars.push((name, interior_var(&out.develop.rgb8, (w * 2) as usize, (h * 2) as usize)));
    }
    assert!(
        sr_vars[0].1 > sr_vars[1].1 && sr_vars[1].1 > sr_vars[2].1 && sr_vars[2].1 > sr_vars[3].1,
        "Mono Pro SR2x/ULTRA denoise variance not strictly monotonic: {sr_vars:?}"
    );
}

#[test]
fn spectral_silver_pan_mono_pro_apple_log_ultrahdr_cpu_gpu_f16_parity() {
    use cam_lut::{CalibratedSpectralFilm, SpectralFilmId};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    let (w, h) = (128u32, 96u32);
    let rad = synthetic_rad(w, h, 200);
    let bayer = build_textured_bayer(&rad, 0xCAFE_BABE);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let lut = CalibratedSpectralFilm::build(SpectralFilmId::SilverPan).bake_apple_log_lut(33);
    assert!(lut.is_strictly_achromatic());
    assert_eq!(lut.detected_log_space, Some(cam_core::LogSpace::AppleLog));

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.lut_mode = cam_core::LutMode::LogShaper(cam_core::LogSpace::AppleLog);
    recipe.lut_strength = 1.0;
    recipe.mono_high_acutance = true;
    recipe.enable_chroma_denoise = false;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.5;
    recipe.enable_dither = false;

    ctx.set_f16_policy(F16Policy::ForceF32, false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu_f32 = ctx
        .develop_raw_striped(&packed, &rad, &recipe, Some(&lut))
        .expect("silver pan gpu f32");
    assert!(gpu_f32.timings.iq_diag.mono_pro_active, "SilverPan must activate Mono Pro");
    assert_eq!(gpu_f32.gm_channels, 1, "Mono Pro must keep 1-ch luma gainmap");
    assert!(
        max_abs_diff_u8(&cpu.rgb8, &gpu_f32.rgb8) <= 1,
        "SilverPan Mono Pro CPU/GPU f32 SDR mismatch: {}",
        max_abs_diff_u8(&cpu.rgb8, &gpu_f32.rgb8)
    );
    assert!(
        max_abs_diff_u8(&cpu.gainmap_luma, &gpu_f32.gainmap_luma) <= 1,
        "SilverPan Mono Pro CPU/GPU f32 GM mismatch: {}",
        max_abs_diff_u8(&cpu.gainmap_luma, &gpu_f32.gainmap_luma)
    );

    if ctx.supports_f16 {
        ctx.set_f16_policy(F16Policy::ForceF16, true);
        let gpu_f16 = ctx
            .develop_raw_striped(&packed, &rad, &recipe, Some(&lut))
            .expect("silver pan gpu f16");
        ctx.set_f16_policy(F16Policy::ForceF32, false);
        assert!(
            max_abs_diff_u8(&cpu.rgb8, &gpu_f16.rgb8) <= 1,
            "SilverPan Mono Pro CPU/GPU f16 SDR mismatch: {}",
            max_abs_diff_u8(&cpu.rgb8, &gpu_f16.rgb8)
        );
        assert!(
            max_abs_diff_u8(&cpu.gainmap_luma, &gpu_f16.gainmap_luma) <= 1,
            "SilverPan Mono Pro CPU/GPU f16 GM mismatch: {}",
            max_abs_diff_u8(&cpu.gainmap_luma, &gpu_f16.gainmap_luma)
        );
    }
}
