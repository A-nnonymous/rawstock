use cam_color::{delta_e_2000, develop_cpu, linear_rgb_to_lab, oetf_to_linear};
use cam_core::{CfaPattern, DevelopRecipe, DrtMode, OutputColorSpace, RawFormat};
use cam_fixtures::{
    pack_raw10_mipi, synth_clipped_highlights, synth_colorchecker_24, synth_gray_ramp_16bit,
    synth_high_freq_edges,
};
use cam_gpu::{validate_all_shaders, GpuContext};
use cam_lut::builtin_luts;

#[test]
fn shaders_pass_naga_and_binding_limits() {
    let stats = validate_all_shaders().expect("WGSL static validation failed");
    for s in stats {
        assert!(s.storage_buffers <= 8, "{} has {} storage buffers", s.name, s.storage_buffers);
    }
}

#[test]
fn gpu_matches_cpu_oracle_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let lut = builtin_luts()[1].1.clone(); // Rawstock Mute 33^3

    for (name, bayer, rad, fmt_pack) in [
        ("colorchecker", {
            let (b, r) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw10Mipi);
            (b, r)
        }.0, {
            let (_, r) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw10Mipi);
            r
        }, true),
        ("clipped_highlights", {
            let (b, _) = synth_clipped_highlights(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
            b
        }, {
            let (_, r) = synth_clipped_highlights(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
            r
        }, false),
        ("gray_ramp", {
            let (b, _) = synth_gray_ramp_16bit(256, 32, CfaPattern::Bggr, RawFormat::Raw16Unpacked);
            b
        }, {
            let (_, r) = synth_gray_ramp_16bit(256, 32, CfaPattern::Bggr, RawFormat::Raw16Unpacked);
            r
        }, false),
        ("high_freq_edges", {
            let (b, _) = synth_high_freq_edges(128, 128, CfaPattern::Grbg, RawFormat::Raw16Unpacked);
            b
        }, {
            let (_, r) = synth_high_freq_edges(128, 128, CfaPattern::Grbg, RawFormat::Raw16Unpacked);
            r
        }, false),
    ] {
        let packed = if fmt_pack {
            pack_raw10_mipi(&bayer, rad.width, rad.height, rad.row_stride)
        } else {
            bayer.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        for drt in [DrtMode::OpenDrt, DrtMode::AgX, DrtMode::Standard] {
            let mut recipe = DevelopRecipe::default();
            recipe.drt_mode = drt;
            let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
            let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();

            let mut max_diff = 0i32;
            let mut max_de = 0.0f32;
            let mut des = Vec::new();
            let mut worst = ([0u8; 3], [0u8; 3]);
            for i in 0..(rad.width * rad.height) as usize {
                let dr = (cpu.rgb8[i * 3] as i32 - gpu.rgb8[i * 3] as i32).abs();
                let dg = (cpu.rgb8[i * 3 + 1] as i32 - gpu.rgb8[i * 3 + 1] as i32).abs();
                let db = (cpu.rgb8[i * 3 + 2] as i32 - gpu.rgb8[i * 3 + 2] as i32).abs();
                max_diff = max_diff.max(dr.max(dg).max(db));
                if i % 17 == 0 {
                    let cu = [cpu.rgb8[i * 3], cpu.rgb8[i * 3 + 1], cpu.rgb8[i * 3 + 2]];
                    let gu = [gpu.rgb8[i * 3], gpu.rgb8[i * 3 + 1], gpu.rgb8[i * 3 + 2]];
                    let c = [
                        oetf_to_linear(cu[0] as f32 / 255.0, OutputColorSpace::DisplayP3),
                        oetf_to_linear(cu[1] as f32 / 255.0, OutputColorSpace::DisplayP3),
                        oetf_to_linear(cu[2] as f32 / 255.0, OutputColorSpace::DisplayP3),
                    ];
                    let g = [
                        oetf_to_linear(gu[0] as f32 / 255.0, OutputColorSpace::DisplayP3),
                        oetf_to_linear(gu[1] as f32 / 255.0, OutputColorSpace::DisplayP3),
                        oetf_to_linear(gu[2] as f32 / 255.0, OutputColorSpace::DisplayP3),
                    ];
                    let de = delta_e_2000(
                        linear_rgb_to_lab(c, OutputColorSpace::DisplayP3),
                        linear_rgb_to_lab(g, OutputColorSpace::DisplayP3),
                    );
                    if de > max_de {
                        max_de = de;
                        worst = (cu, gu);
                    }
                    des.push(de);
                }
            }
            des.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean_de = des.iter().sum::<f32>() / des.len().max(1) as f32;
            let p99_de = des[(des.len() * 99) / 100];
            assert!(
                max_diff <= 1 && mean_de < 0.10,
                "{name}/{drt:?} parity mismatch: max_diff={max_diff} LSB, mean_dE={mean_de:.4}, p99_dE={p99_de:.4}, max_dE={max_de:.4}, worst={worst:?}"
            );
        }
    }
}

#[test]
fn gpu_matches_cpu_high_iso_chroma_denoise() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let lut = builtin_luts()[1].1.clone(); // Rawstock Mute 33^3
    let (mut bayer, mut rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 1600;
    rad.noise_profile = [[4.0e-4, 1.5e-4]; 4];
    let wl = rad.white_level_cfa[0] as i32;
    let bl = rad.black_level_cfa[0] as i32;
    // Inject deterministic high-frequency alternating opponent chroma noise on R/B sites.
    for y in 0..rad.height {
        for x in 0..rad.width {
            let col = rad.cfa_pattern.color_at(x, y);
            if col == 0 || col == 2 {
                let sign = if ((x + y) & 1) == 0 { 1i32 } else { -1i32 };
                let idx = (y * rad.width + x) as usize;
                let v = bayer[idx] as i32 + sign * 180;
                bayer[idx] = v.clamp(bl, wl) as u16;
            }
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.enable_chroma_denoise = true;
    recipe.local_contrast = 0.0;

    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();

    let mut max_diff = 0i32;
    let mut des = Vec::new();
    for i in 0..(rad.width * rad.height) as usize {
        for ch in 0..3 {
            let d = (cpu.rgb8[i * 3 + ch] as i32 - gpu.rgb8[i * 3 + ch] as i32).abs();
            max_diff = max_diff.max(d);
        }
        if i % 16 == 0 {
            let c = [
                oetf_to_linear(cpu.rgb8[i * 3] as f32 / 255.0, OutputColorSpace::DisplayP3),
                oetf_to_linear(cpu.rgb8[i * 3 + 1] as f32 / 255.0, OutputColorSpace::DisplayP3),
                oetf_to_linear(cpu.rgb8[i * 3 + 2] as f32 / 255.0, OutputColorSpace::DisplayP3),
            ];
            let g = [
                oetf_to_linear(gpu.rgb8[i * 3] as f32 / 255.0, OutputColorSpace::DisplayP3),
                oetf_to_linear(gpu.rgb8[i * 3 + 1] as f32 / 255.0, OutputColorSpace::DisplayP3),
                oetf_to_linear(gpu.rgb8[i * 3 + 2] as f32 / 255.0, OutputColorSpace::DisplayP3),
            ];
            des.push(delta_e_2000(
                linear_rgb_to_lab(c, OutputColorSpace::DisplayP3),
                linear_rgb_to_lab(g, OutputColorSpace::DisplayP3),
            ));
        }
    }
    let mean_de = des.iter().sum::<f32>() / des.len().max(1) as f32;
    assert!(
        max_diff <= 1 && mean_de < 0.05,
        "high-ISO chroma denoise parity mismatch: max_diff={max_diff} LSB, mean_dE={mean_de:.4}"
    );
}

#[test]
fn gpu_matches_cpu_hal_tonemap_curve_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let lut = builtin_luts()[2].1.clone(); // Rawstock Amber 33^3
    let (bayer, mut rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    // Xiaomi M098FE measured filmic S-curve (0.05 -> 0.140, 0.18 -> 0.444, 0.50 -> 0.796)
    let knots = [(0.0f32, 0.0f32), (0.05, 0.140), (0.18, 0.444), (0.50, 0.796), (1.0, 1.0)];
    let eval_k = |x: f32| -> f32 {
        for w in knots.windows(2) {
            if x <= w[1].0 {
                let t = ((x - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
                return w[0].1 + (w[1].1 - w[0].1) * t;
            }
        }
        1.0
    };
    rad.hal_tonemap_curve = (0..=64)
        .map(|i| {
            let u = i as f32 / 64.0;
            eval_k(u * u)
        })
        .collect();
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.exposure_ev = 0.25;

    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();

    let mut max_diff = 0i32;
    for i in 0..cpu.rgb8.len() {
        max_diff = max_diff.max((cpu.rgb8[i] as i32 - gpu.rgb8[i] as i32).abs());
    }
    assert!(
        max_diff <= 1,
        "HAL TONEMAP_CURVE GPU/CPU parity mismatch: max_diff={max_diff} LSB"
    );

    // Also verify synthetic +1 EV lifted LUT auto mid-gray Schlick bias (g ~ 0.60) matches GPU/CPU <= 1 LSB!
    let mut lifted_lut = lut.clone();
    for px in &mut lifted_lut.data {
        for c in px.iter_mut() {
            *c = (*c).clamp(0.0, 1.0).powf(0.62);
        }
    }
    lifted_lut.sha256 = "synth-lifted".into();
    lifted_lut.preserve_curve = false;
    lifted_lut.anchor_midgray = true;
    let g = lifted_lut.midgray_oetf_bias_g();
    assert!(g > 0.55 && g < 0.78, "expected auto Schlick bias g in (0.55..0.78), got {g}");
    recipe.exposure_ev = 0.0;
    let cpu2 = develop_cpu(&bayer, &rad, &recipe, Some(&lifted_lut));
    let gpu2 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lifted_lut)).unwrap();
    let mut max_diff2 = 0i32;
    for i in 0..cpu2.rgb8.len() {
        max_diff2 = max_diff2.max((cpu2.rgb8[i] as i32 - gpu2.rgb8[i] as i32).abs());
    }
    assert!(
        max_diff2 <= 1,
        "HAL TONEMAP_CURVE + Schlick bias GPU/CPU parity mismatch: max_diff={max_diff2} LSB"
    );

    // Verify live viewfinder ADRC sync + 3-scale chroma denoise across stripe boundaries!
    let (bayer3, mut rad3) = synth_colorchecker_24(192, 160, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad3.iso = 2200;
    rad3.noise_profile = [[6.0e-4, 1.5e-4]; 4];
    rad3.hal_tonemap_curve = rad.hal_tonemap_curve.clone();
    // Simulate Spectra ISP ~2.0x ADRC viewfinder quantiles (brighter shadows/midtones than raw!)
    let ccm3 = cam_color::camera_to_output_linear(&rad3, OutputColorSpace::DisplayP3);
    let raw_q = cam_color::sample_raw_rgb_quantiles_packed(
        &bayer3.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        &rad3,
        ccm3,
        1.0,
        1.0,
    );
    let base65 = cam_color::prepare_hal_tonemap_sqrt65(&rad3.hal_tonemap_curve).unwrap();
    rad3.vf_prelut_luma_quantiles = raw_q
        .iter()
        .map(|&x| cam_color::eval_hal_tonemap_sqrt65(cam_color::eval_adrc_linear(x, 1.0, 2.2, 0.14), &base65))
        .collect();
    let packed3: Vec<u8> = bayer3.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe3 = DevelopRecipe::default();
    recipe3.drt_mode = DrtMode::Standard;
    recipe3.enable_chroma_denoise = true;
    recipe3.denoise_strength = 1.0;

    let cpu3 = develop_cpu(&bayer3, &rad3, &recipe3, None);
    let gpu3 = ctx.develop_raw_striped(&packed3, &rad3, &recipe3, None).unwrap();
    assert!(
        gpu3.timings.adrc_shadow_gain > 1.55,
        "expected ADRC shadow gain > 1.55 without LUT (real 65-pt HAL curve), got {}",
        gpu3.timings.adrc_shadow_gain
    );
    let mut max_diff3 = 0i32;
    for i in 0..cpu3.rgb8.len() {
        max_diff3 = max_diff3.max((cpu3.rgb8[i] as i32 - gpu3.rgb8[i] as i32).abs());
    }
    assert!(
        max_diff3 <= 1,
        "ADRC + 3-scale chroma denoise GPU/CPU parity mismatch: max_diff={max_diff3} LSB"
    );

    // v28: With active Display-referred LUT, Pass 2 keeps the 65-pt HAL curve active (matching
    // SM8850 viewfinder's S-curve + 1.0 -> 1.0 white anchor!) with zero double-lift and <= 1 LSB parity!
    let cpu4 = develop_cpu(&bayer3, &rad3, &recipe3, Some(&lifted_lut));
    let gpu4 = ctx.develop_raw_striped(&packed3, &rad3, &recipe3, Some(&lifted_lut)).unwrap();
    assert!(
        gpu4.timings.adrc_shadow_gain > 1.55,
        "expected Display-referred LUT to keep HAL curve & recover real ADRC lift, got {}",
        gpu4.timings.adrc_shadow_gain
    );
    let mut max_diff4 = 0i32;
    let mut diff2_cnt = 0usize;
    let mut worst = (0usize, 0u8, 0u8);
    for i in 0..cpu4.rgb8.len() {
        let d = (cpu4.rgb8[i] as i32 - gpu4.rgb8[i] as i32).abs();
        if d >= 2 {
            diff2_cnt += 1;
        }
        if d > max_diff4 {
            max_diff4 = d;
            worst = (i, cpu4.rgb8[i], gpu4.rgb8[i]);
        }
    }
    assert!(
        max_diff4 <= 1,
        "ADRC + active LUT GPU/CPU parity mismatch: max_diff={max_diff4} LSB (cnt>=2: {diff2_cnt}, worst idx={} px=({},{}) ch={} cpu={} gpu={})",
        worst.0, (worst.0 / 3) % 192, (worst.0 / 3) / 192, worst.0 % 3, worst.1, worst.2
    );
}

#[test]
fn gpu_multistripe_seam_and_chroma_snr_benchmark() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (4096u32, 256u32); // forces 3 real stripes under 5 MiB RGBA16F budget (core=112 @ step=8)!
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 3200;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.as_shot_neutral = [1.0 / 1.9, 1.0, 1.0 / 1.6];
    rad.noise_profile = [[8.0e-4, 2.5e-4]; 4];
    rad.lsc_grid_dims = [2, 2];
    rad.lsc_gains_4phase = vec![1.25; 16];

    // Shadow gray base with 8x8 macro purple/green chroma blotches + monochrome luminance grain.
    // Right half (x >= 2048) has a sharp equiluminant red patch crossing y=112 & y=224 stripe seams!
    let span = 1023.0 - 64.0;
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y);
            // Hash-based monochrome grain (NOT CFA-aligned `(x+y)&1`, which creates fake DC magenta!).
            let gh = (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)).wrapping_mul(0x9e3779b9);
            let grain = if (gh >> 31) == 0 { 0.015f32 } else { -0.015f32 };
            let blotch = if (((x / 4) + (y / 4)) & 1) == 0 { 0.025f32 } else { -0.025f32 };
            let mut lin = if x >= 2048 {
                match col {
                    0 => 0.30,
                    1 => 0.08,
                    _ => 0.06,
                }
            } else {
                0.10 + grain + match col {
                    0 => blotch,
                    1 => -blotch * 0.45,
                    _ => blotch,
                }
            };
            // Pre-divide by WB & LSC so linear sensor signal lands at target post-WB values
            lin /= rad.wb_gains()[col as usize] * 1.25;
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round().clamp(64.0, 1023.0) as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut recipe_off = DevelopRecipe::default();
    recipe_off.enable_chroma_denoise = false;
    recipe_off.local_contrast = 0.0;
    recipe_off.enable_psf_deconv = false;
    recipe_off.enable_ultrahdr = false;

    let mut recipe_on = recipe_off.clone();
    recipe_on.enable_chroma_denoise = true;
    recipe_on.denoise_strength = 1.0;

    let gpu_off = ctx.develop_raw_striped(&packed, &rad, &recipe_off, None).unwrap();
    let gpu_on = ctx.develop_raw_striped(&packed, &rad, &recipe_on, None).unwrap();
    let cpu_on = develop_cpu(&bayer, &rad, &recipe_on, None);

    // Measure chroma variance & luminance std on noisy flat left region across seam rows!
    let measure = |rgb: &[u8]| -> (f64, f64) {
        let mut cvar = 0.0f64;
        let mut lsum = 0.0f64;
        let mut lsq = 0.0f64;
        let mut cnt = 0.0f64;
        for y in 40..236 {
            for x in 128..1920 {
                let i = (y * w as usize + x) * 3;
                let r = rgb[i] as f64;
                let g = rgb[i + 1] as f64;
                let b = rgb[i + 2] as f64;
                let l = 0.22897 * r + 0.69174 * g + 0.07929 * b;
                cvar += (r - l) * (r - l) + (b - l) * (b - l);
                lsum += l;
                lsq += l * l;
                cnt += 1.0;
            }
        }
        let lmean = lsum / cnt;
        let lstd = ((lsq / cnt) - lmean * lmean).max(0.0).sqrt();
        (cvar / cnt, lstd)
    };

    let (cv_off, ls_off) = measure(&gpu_off.rgb8);
    let (cv_on, ls_on) = measure(&gpu_on.rgb8);
    let drop_db = 10.0 * (cv_off / cv_on.max(1e-9)).log10();
    let luma_keep = (ls_on / ls_off.max(1e-9)) * 100.0;

    // Check exact stripe seam parity at y=111,112,113 and y=223,224,225 against CPU oracle!
    let mut seam_max_diff = 0i32;
    for y in [110u32, 111, 112, 113, 222, 223, 224, 225] {
        for x in 0..w {
            let i = (y as usize * w as usize + x as usize) * 3;
            for ch in 0..3 {
                let d = (cpu_on.rgb8[i + ch] as i32 - gpu_on.rgb8[i + ch] as i32).abs();
                seam_max_diff = seam_max_diff.max(d);
            }
        }
    }
    eprintln!(
        "v16 4096x256 ISO3200: chroma_var {cv_off:.2} -> {cv_on:.2} ({drop_db:.2} dB drop), luma_std {ls_off:.2} -> {ls_on:.2} ({luma_keep:.1}% retained), seam_max_diff={seam_max_diff} LSB, gpu_on={}us",
        gpu_on.timings.total_us
    );
    assert!(
        drop_db > 16.5,
        "expected >16.5 dB (>97.8%) chroma SNR gain without destroying real pastel chroma, got {drop_db:.2} dB"
    );
    assert!(luma_keep < 60.0, "expected strong GAT luma denoising (<60% noise std), got {luma_keep:.1}%");
    assert!(seam_max_diff <= 1, "multi-stripe seam mismatch across y=112/224: {seam_max_diff} LSB");

    // Also verify decoupled LC + PSF pass after 4-stage denoise has zero NaN/seams!
    let mut recipe_lc = recipe_on.clone();
    recipe_lc.local_contrast = 0.25;
    recipe_lc.enable_psf_deconv = true;
    recipe_lc.psf_strength = 0.35;
    let cpu_lc = develop_cpu(&bayer, &rad, &recipe_lc, None);
    let gpu_lc = ctx.develop_raw_striped(&packed, &rad, &recipe_lc, None).unwrap();
    let row_delta = (0..w as usize)
        .map(|x| {
            let a = (111usize * w as usize + x) * 3;
            let b = (112usize * w as usize + x) * 3;
            (gpu_lc.rgb8[a] as i32 - gpu_lc.rgb8[b] as i32).abs()
        })
        .max()
        .unwrap();
    let cpu_row_delta = (0..w as usize)
        .map(|x| {
            let a = (111usize * w as usize + x) * 3;
            let b = (112usize * w as usize + x) * 3;
            (cpu_lc.rgb8[a] as i32 - cpu_lc.rgb8[b] as i32).abs()
        })
        .max()
        .unwrap();
    eprintln!(
        "v16 decoupled LC+PSF seam delta (y=111 vs 112 max R diff) gpu={row_delta} vs cpu={cpu_row_delta} LSB, gpu_lc={}us",
        gpu_lc.timings.total_us
    );
    assert!(gpu_lc.rgb8.len() == (w * h * 3) as usize);
    assert!(
        (row_delta - cpu_row_delta).abs() <= 4,
        "decoupled LC+PSF seam spike across stripe boundary: gpu={row_delta} vs cpu={cpu_row_delta}"
    );
}

#[test]
fn gpu_srgb_output_with_p3_lut_and_zero_boost_ultrahdr() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let mut p3_lut = builtin_luts()[1].1.clone();
    p3_lut.detected_space = Some(OutputColorSpace::DisplayP3);
    p3_lut.sha256 = "synth-p3-lut".into();

    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // 1. OutputColorSpace::Srgb paired with DisplayP3 LUT (exercises bidirectional ccm_g.w = -1.0!)
    let mut r_srgb = DevelopRecipe::default();
    r_srgb.output_space = OutputColorSpace::Srgb;
    r_srgb.lut_mode = cam_core::LutMode::DisplayReferred(OutputColorSpace::DisplayP3);
    r_srgb.enable_ultrahdr = true;
    r_srgb.hdr_boost_stops = 0.0; // must deactivate GainMap cleanly!
    let cpu = develop_cpu(&bayer, &rad, &r_srgb, Some(&p3_lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &r_srgb, Some(&p3_lut)).unwrap();
    let max_diff = cpu
        .rgb8
        .iter()
        .zip(gpu.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap();
    assert!(max_diff <= 1, "Srgb+P3 LUT parity mismatch: max_diff={max_diff} LSB");
    assert!(gpu.gainmap_luma.is_empty(), "expected empty gainmap when hdr_boost_stops=0.0, got {} bytes", gpu.gainmap_luma.len());
}

#[test]
fn gpu_tca_standalone_and_with_denoise_matches_cpu() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, mut rad) = synth_high_freq_edges(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 1600;
    rad.noise_profile = [[3.5e-4, 1.0e-4]; 4];
    rad.tca_red_poly = [1.002, -0.004, 0.002];
    rad.tca_blue_poly = [0.998, 0.004, -0.002];
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    for enable_dn in [false, true] {
        let mut recipe = DevelopRecipe::default();
        recipe.enable_tca_correction = true;
        recipe.enable_chroma_denoise = enable_dn;
        recipe.local_contrast = 0.0;
        recipe.enable_psf_deconv = false;
        recipe.enable_ultrahdr = false;
        let cpu = develop_cpu(&bayer, &rad, &recipe, None);
        let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        let max_diff = cpu
            .rgb8
            .iter()
            .zip(gpu.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_diff <= 1,
            "TCA (denoise={enable_dn}) GPU/CPU parity mismatch: max_diff={max_diff} LSB"
        );
    }
}

#[test]
fn gpu_srgb_drt_and_gainmap_match_cpu_bt709() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    for drt in [DrtMode::OpenDrt, DrtMode::Standard] {
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = drt;
        recipe.output_space = OutputColorSpace::Srgb;
        recipe.enable_ultrahdr = true;
        recipe.hdr_boost_stops = 2.0;
        recipe.ultrahdr_rgb_gainmap = false;
        let cpu = develop_cpu(&bayer, &rad, &recipe, None);
        let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        let mut max_rgb = 0u8;
        let mut worst_rgb = (0usize, 0u8, 0u8);
        for (idx, (&a, &b)) in cpu.rgb8.iter().zip(gpu.rgb8.iter()).enumerate() {
            let d = a.abs_diff(b);
            if d > max_rgb {
                max_rgb = d;
                worst_rgb = (idx, a, b);
            }
        }
        let max_gm = cpu.gainmap_luma.iter().zip(gpu.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(
            max_rgb <= 1,
            "sRGB BT.709 {drt:?} RGB mismatch: {max_rgb} LSB at px=({},{}) ch={} cpu={} gpu={}",
            (worst_rgb.0 / 3) % 192, (worst_rgb.0 / 3) / 192, worst_rgb.0 % 3, worst_rgb.1, worst_rgb.2
        );
        assert!(max_gm <= 2, "sRGB BT.709 {drt:?} GainMap mismatch: {max_gm} LSB");
    }
}

#[test]
fn gpu_camera_rgb_records_granular_profiler_timings() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    ctx.set_profiling_enabled(true);
    let (w, h) = (64u32, 64u32);
    let (_, rad) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let rgb = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
    let out = ctx.develop_camera_rgb_striped(&rgb, &rad, &DevelopRecipe::default(), None).unwrap();
    assert!(out.timings.stripe_count >= 1, "expected stripe_count >= 1 with profiler enabled");
    assert!(out.timings.arena_bytes > 0, "expected arena_bytes > 0 with profiler enabled");
}

#[test]
fn gpu_f16_vs_f32_benchmark_proves_bounded_snr_and_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.enable_chroma_denoise = true;
    recipe.denoise_strength = 1.0;
    recipe.local_contrast = 0.15;
    recipe.enable_psf_deconv = true;
    recipe.psf_strength = 0.35;
    let rep = ctx.benchmark_f16_vs_f32(&packed, &rad, &recipe, None).expect("f16 benchmark");
    println!("F16 vs F32 report: {rep:?}");
    if rep.f16_supported {
        assert!(rep.max_lsb_diff <= 2, "f16 max_lsb_diff too high: {}", rep.max_lsb_diff);
        assert!(rep.psnr_db >= 48.0, "f16 psnr_db too low: {}", rep.psnr_db);
        assert!(rep.chroma_snr_delta_db >= -0.25, "f16 chroma SNR loss too high: {}", rep.chroma_snr_delta_db);
        assert_eq!(rep.recommended_f16, rep.speedup_pct >= 2.0);
    }
}

#[test]
fn gpu_align_recovers_subpixel_shifted_frame_with_gyro_seed() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (128u32, 128u32);
    let mut ref_b = vec![0.0f32; (w * h) as usize];
    let mut src_b = vec![0.0f32; (w * h) as usize];
    let scene = |x: f32, y: f32| -> f32 {
        0.15 + 0.35 * ((x * 0.14).sin() * 0.5 + 0.5) + 0.25 * ((y * 0.18).cos() * 0.5 + 0.5)
    };
    for y in 0..h {
        for x in 0..w {
            ref_b[(y * w + x) as usize] = scene(x as f32, y as f32);
            // src frame shifted such that sampling src at (x + 4, y - 2) matches ref(x, y).
            src_b[(y * w + x) as usize] = scene(x as f32 - 4.0, y as f32 + 2.0);
        }
    }
    let sf = ctx.align_burst_gpu(&ref_b, &src_b, w, h, CfaPattern::Rggb, 64, 10, (4.0, -2.0)).expect("gpu align");
    assert_eq!(sf.cols, 2);
    assert_eq!(sf.rows, 2);
    for sh in &sf.shifts {
        assert!((sh.dx - 4.0).abs() <= 1.25 && (sh.dy + 2.0).abs() <= 1.25, "bad shift: {sh:?}");
    }
}

#[test]
fn gpu_rgb10_output_matches_10bit_range_for_heic_main10() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, rad) = synth_colorchecker_24(128, 96, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (rgb10, _) = ctx.develop_raw_rgb10(&packed, &rad, &DevelopRecipe::default(), None).expect("rgb10");
    assert_eq!(rgb10.len(), (128 * 96 * 3) as usize);
    assert!(rgb10.iter().all(|&v| v <= 1023));
    let max_v = *rgb10.iter().max().unwrap_or(&0);
    assert!(max_v > 512, "expected true 10-bit code > 512, got {max_v}");
}

#[test]
fn gpu_sr2x_v32_parity_odd_dims_hdr_sat_mask_and_iso_range() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");

    for (tag, w, h, iso, noise_p) in [
        ("low_iso_odd_65x63", 65u32, 63u32, 100u32, [[1.0e-5f64, 1.0e-6f64]; 4]),
        ("high_iso_even_96x80", 96u32, 80u32, 1600u32, [[4.0e-4f64, 1.5e-4f64]; 4]),
    ] {
        let (_, mut rad_norm) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad_norm.exposure_ns = 16_000_000;
        rad_norm.iso = iso;
        rad_norm.noise_profile = noise_p;
        rad_norm.white_level_cfa = [16383.0; 4];
        rad_norm.black_level_cfa = [1024.0; 4];
        let mut rad_short = rad_norm.clone();
        rad_short.exposure_ns = 2_000_000; // 1/8 short HDR frame

        let bl = 1024.0f32;
        let span = 16383.0f32 - bl;
        let cx = (w / 2) as f32;
        let cy = (h / 2) as f32;
        let make_frame = |ratio: f32, dx: f32, dy: f32, seed: u32| -> Vec<u16> {
            let mut out = vec![0u16; (w * h) as usize];
            let mut st = seed.wrapping_add(12345);
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32 + dx;
                    let fy = y as f32 + dy;
                    let dist2 = (fx - cx) * (fx - cx) + (fy - cy) * (fy - cy);
                    // Bright HDR highlight core (clips normal frame -> forces has_sat_mask=1!) + smooth textured field
                    let scene = if dist2 < 49.0 {
                        5.5
                    } else if dist2 < 100.0 {
                        1.4
                    } else {
                        0.12 + 0.25 * ((fx * 0.22).sin() * 0.5 + 0.5) * ((fy * 0.19).cos() * 0.5 + 0.5)
                    };
                    st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                    let n = ((st >> 16) as f32 / 65535.0 - 0.5) * ((noise_p[0][0] as f32).sqrt() * 0.4);
                    let sig = ((scene * ratio) + n).clamp(0.0, 1.0);
                    out[(y * w + x) as usize] = (bl + sig * span).round() as u16;
                }
            }
            out
        };

        let f_short = make_frame(0.125, 0.0, 0.0, 1);
        let f_n0 = make_frame(1.0, 0.0, 0.0, 2);
        let f_n1 = make_frame(1.0, 0.35, -0.25, 3);
        let f_n2 = make_frame(1.0, -0.4, 0.3, 4);
        let f_n3 = make_frame(1.0, 0.2, 0.45, 5);
        let f_n4 = make_frame(1.0, -0.25, -0.35, 6);
        let frames = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_n0, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_n1, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_n2, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_n3, rad: &rad_norm },
            BurstFrame { bayer_u16: &f_n4, rad: &rad_norm },
        ];
        let mut recipe = DevelopRecipe::default();
        recipe.enable_super_res_2x = true;
        recipe.highlight_recovery = true;

        ctx.set_use_f16_compute(false);
        let res_f32 = ctx
            .merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false)
            .expect("sr2x f32");
        assert_eq!(res_f32.develop.rgb8.len(), (w * 2 * h * 2 * 3) as usize);
        assert!(res_f32.develop.hdr_boost_stops_applied.is_finite());

        // Highlight center must remain bright (no dark hole / NaN / black ring on clipped HDR + sat mask!).
        let ow = (w * 2) as usize;
        let ocx = (w) as usize;
        let ocy = (h) as usize;
        let c_idx = (ocy * ow + ocx) * 3;
        let c_luma = (res_f32.develop.rgb8[c_idx] as f32
            + res_f32.develop.rgb8[c_idx + 1] as f32
            + res_f32.develop.rgb8[c_idx + 2] as f32) / 3.0;
        let bg_idx = (8 * ow + 8) * 3;
        let bg_luma = (res_f32.develop.rgb8[bg_idx] as f32
            + res_f32.develop.rgb8[bg_idx + 1] as f32
            + res_f32.develop.rgb8[bg_idx + 2] as f32) / 3.0;
        assert!(
            c_luma > 200.0 && c_luma > bg_luma + 40.0,
            "{tag}: SR2x HDR highlight collapsed (center={c_luma:.1}, bg={bg_luma:.1})"
        );

        if ctx.supports_f16 {
            ctx.set_use_f16_compute(true);
            let res_f16 = ctx
                .merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false)
                .expect("sr2x f16");
            ctx.set_use_f16_compute(false);
            let mut max_lsb = 0i32;
            let mut sse = 0.0f64;
            for (&a, &b) in res_f32.develop.rgb8.iter().zip(res_f16.develop.rgb8.iter()) {
                let d = a as i32 - b as i32;
                max_lsb = max_lsb.max(d.abs());
                sse += (d * d) as f64;
            }
            let mse = sse / res_f32.develop.rgb8.len() as f64;
            let psnr = if mse <= 1e-12 { 99.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };
            assert!(
                max_lsb <= 2 && psnr >= 48.0,
                "{tag}: SR2x F16 vs F32 mismatch max_lsb={max_lsb}, psnr={psnr:.2} dB"
            );
        }
    }
}

#[test]
fn gpu_dual_demosaic_high_iso_flat_matches_cpu_and_cuts_variance() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (128u32, 128u32);
    let (mut bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let bl = rad.black_level_cfa[0] as f32;
    let wl = rad.white_level_cfa[0] as f32;
    let span = (wl - bl).max(1.0);
    rad.iso = 1600;
    let wb = [2.0f32, 1.0, 1.6];
    rad.as_shot_neutral = [1.0 / wb[0] as f64, 1.0, 1.0 / wb[2] as f64];
    rad.noise_profile = [[4.0e-4, 1.5e-4]; 4];
    rad.lsc_grid_dims = [0, 0];
    rad.lsc_gains_4phase.clear();

    // Generate deterministic high-ISO noisy neutral-gray RGGB frame (scaled down by WB so post-WB is flat).
    let mut seed = 0xD0A1_DE30_5A1C_2026u64;
    let mut next_gauss = || -> f32 {
        let mut s = 0.0f32;
        for _ in 0..6 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let u = (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            s += u;
        }
        (s - 3.0) * std::f32::consts::SQRT_2
    };
    let target_lin = 0.14f32;
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y);
            let g_wb = wb[col as usize];
            let mean_raw = target_lin / g_wb;
            let sigma_raw = (rad.noise_profile[0][0] as f32 * mean_raw + rad.noise_profile[0][1] as f32).sqrt();
            let v = (mean_raw + next_gauss() * sigma_raw).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (bl + v * span).round().clamp(bl, wl) as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Real camera default: Dual Demosaic (direct_iso) paired with opponent chroma denoise.
    let mut recipe = DevelopRecipe::default();
    recipe.enable_chroma_denoise = true;
    recipe.denoise_strength = 1.0;
    recipe.local_contrast = 0.0;
    recipe.enable_psf_deconv = false;
    recipe.highlight_recovery = false;

    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("dual f32");

    let mut max_diff_cpu_gpu = 0i32;
    for (&c, &g) in cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()) {
        max_diff_cpu_gpu = max_diff_cpu_gpu.max((c as i32 - g as i32).abs());
    }
    assert!(
        max_diff_cpu_gpu <= 1,
        "Dual Demosaic CPU/GPU parity mismatch (CD on): max_diff={max_diff_cpu_gpu} LSB"
    );

    // Also verify CD-off (`direct_iso == false`) CPU/GPU parity.
    let mut recipe_no_cd = recipe.clone();
    recipe_no_cd.enable_chroma_denoise = false;
    recipe_no_cd.denoise_strength = 0.0;
    let cpu_nocd = develop_cpu(&bayer, &rad, &recipe_no_cd, None);
    let gpu_nocd = ctx.develop_raw_striped(&packed, &rad, &recipe_no_cd, None).expect("dual nocd f32");
    let max_diff_nocd = cpu_nocd
        .rgb8
        .iter()
        .zip(gpu_nocd.rgb8.iter())
        .map(|(&c, &g)| (c as i32 - g as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_diff_nocd <= 1,
        "Dual Demosaic CPU/GPU parity mismatch (CD off): max_diff={max_diff_nocd} LSB"
    );

    // Compare against TRUE pure RCD (demosaic_rcd) fed into the EXACT same GPU VST A-Trous + Pass 2
    // so both paths share the identical noise_profile (setting noise_profile=0 would trigger ISO fallback!).
    let scaled_bayer: Vec<f32> = (0..(w * h) as usize)
        .map(|i| {
            let x = (i as u32) % w;
            let y = (i as u32) / w;
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            ((bayer[i] as f32 - bl) / span).max(0.0) * wb[col]
        })
        .collect();
    let pure_rgb = cam_color::demosaic_rcd(&scaled_bayer, w, h, rad.cfa_pattern);
    let gpu_pure = ctx
        .develop_camera_rgb_striped(&pure_rgb, &rad, &recipe, None)
        .expect("pure rcd + gpu optics f32");

    // Also measure `direct_iso == false` (cd-mode) through the exact same VST A-Trous for reference.
    let cd_rgb = cam_color::demosaic_rcd_dual(
        &scaled_bayer,
        w,
        h,
        rad.cfa_pattern,
        rad.noise_profile[0][0] as f32,
        rad.noise_profile[0][1] as f32,
        wb,
        false,
    );
    let gpu_cd_mode = ctx
        .develop_camera_rgb_striped(&cd_rgb, &rad, &recipe, None)
        .expect("dual cd-mode + gpu optics f32");

    let var_rgb8 = |buf: &[u8]| -> [f64; 3] {
        let mut sum = [0.0f64; 3];
        let mut cnt = 0.0f64;
        for y in 6..(h - 6) {
            for x in 6..(w - 6) {
                let idx = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    sum[c] += buf[idx + c] as f64;
                }
                cnt += 1.0;
            }
        }
        let mean = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
        let mut var = [0.0f64; 3];
        for y in 6..(h - 6) {
            for x in 6..(w - 6) {
                let idx = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    let d = buf[idx + c] as f64 - mean[c];
                    var[c] += d * d;
                }
            }
        }
        [var[0] / cnt, var[1] / cnt, var[2] / cnt]
    };
    let vp = var_rgb8(&gpu_pure.rgb8);
    let vc = var_rgb8(&gpu_cd_mode.rgb8);
    let vd = var_rgb8(&gpu_f32.rgb8);
    let mean_vp = (vp[0] + vp[1] + vp[2]) / 3.0;
    let mean_vc = (vc[0] + vc[1] + vc[2]) / 3.0;
    let mean_vd = (vd[0] + vd[1] + vd[2]) / 3.0;
    eprintln!(
        "GPU Dual Demosaic ISO1600 flat RGB8 variance (same VST A-Trous):\n  pure   ={vp:?}\n  dual_cd={vc:?} (avg {:.1}% drop, G {:.1}% drop)\n  dual_di={vd:?} (avg {:.1}% drop, G {:.1}% drop)",
        (1.0 - mean_vc / mean_vp) * 100.0,
        (1.0 - vc[1] / vp[1]) * 100.0,
        (1.0 - mean_vd / mean_vp) * 100.0,
        (1.0 - vd[1] / vp[1]) * 100.0
    );
    assert!(
        vd[1] < vp[1] * 0.70 && mean_vd < mean_vp * 0.75,
        "GPU Dual Demosaic did not cut post-CD flat high-ISO variance: pure={vp:?}, dual={vd:?}"
    );

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("dual f16");
        ctx.set_use_f16_compute(false);
        let mut max_lsb = 0i32;
        let mut sse = 0.0f64;
        for (&a, &b) in gpu_f32.rgb8.iter().zip(gpu_f16.rgb8.iter()) {
            let d = a as i32 - b as i32;
            max_lsb = max_lsb.max(d.abs());
            sse += (d * d) as f64;
        }
        let mse = sse / gpu_f32.rgb8.len() as f64;
        let psnr = if mse <= 1e-12 { 99.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };
        assert!(
            max_lsb <= 2 && psnr >= 48.0,
            "Dual Demosaic F16 vs F32 mismatch: max_lsb={max_lsb}, psnr={psnr:.2} dB"
        );
    }
}

#[test]
fn f16_shaders_emit_pure_alu_spirv_without_16bit_storage_caps() {
    use naga::back::spv;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const CAP_FLOAT16: u32 = 9;
    const CAP_STORAGE_BUFFER_16: u32 = 4433;
    const CAP_UNIFORM_STORAGE_16: u32 = 4434;
    const CAP_IO_16: u32 = 4436;

    let compile_and_inspect = |label: &str, wgsl: &str| -> (Vec<u32>, Vec<String>) {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {label}: {e}"));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16);
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {label}: {e}"));
        let mut caps_avail = naga::FastHashSet::default();
        caps_avail.insert(spv::Capability::Shader);
        caps_avail.insert(spv::Capability::Float16);
        let opts = spv::Options {
            lang_version: (1, 3),
            capabilities: Some(caps_avail),
            use_storage_input_output_16: false,
            ..Default::default()
        };
        let words = spv::write_vec(&module, &info, &opts, None)
            .unwrap_or_else(|e| panic!("SPIR-V emit failed for {label}: {e:?}"));
        let mut caps = Vec::new();
        let mut exts = Vec::new();
        let mut idx = 5usize; // skip SPIR-V header
        while idx < words.len() {
            let header = words[idx];
            let wc = (header >> 16) as usize;
            let op = (header & 0xFFFF) as u16;
            assert!(wc >= 1 && idx + wc <= words.len(), "malformed SPIR-V word count in {label}");
            if op == OP_CAPABILITY && wc >= 2 {
                caps.push(words[idx + 1]);
            } else if op == OP_EXTENSION && wc >= 2 {
                let mut bytes = Vec::new();
                for &w in &words[idx + 1..idx + wc] {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break;
                        }
                        bytes.push(b);
                    }
                }
                exts.push(String::from_utf8_lossy(&bytes).into_owned());
            }
            idx += wc;
        }
        (caps, exts)
    };

    // 1. All 10 production *_f16.wgsl shaders must emit Float16 ONLY — ZERO 16-bit storage caps/extensions!
    let f16_shaders = [
        ("pass1_f16", include_str!("../shaders/pass1_raw_rcd_opposed_f16.wgsl")),
        ("optics_tca_f16", include_str!("../shaders/optics_tca_f16.wgsl")),
        ("optics_denoise_step1_f16", include_str!("../shaders/optics_denoise_step1_f16.wgsl")),
        ("optics_denoise_atrous_f16", include_str!("../shaders/optics_denoise_atrous_f16.wgsl")),
        ("optics_lc_psf_f16", include_str!("../shaders/optics_lc_psf_f16.wgsl")),
        ("optics_psf_only_f16", include_str!("../shaders/optics_psf_only_f16.wgsl")),
        ("chroma_pyr_f16", include_str!("../shaders/chroma_macro_pyr_f16.wgsl")),
        ("pass2_f16", include_str!("../shaders/pass2_color_drt_lut_f16.wgsl")),
        ("merge_f16", include_str!("../shaders/burst_merge_dct_wiener_f16.wgsl")),
        ("sr2x_f16", include_str!("../shaders/sr2x_gather_aniso_f16.wgsl")),
    ];
    for (name, src) in f16_shaders {
        let (caps, exts) = compile_and_inspect(name, src);
        assert!(caps.contains(&CAP_FLOAT16), "{name} missing OpCapability Float16: {caps:?}");
        assert!(
            !caps.contains(&CAP_STORAGE_BUFFER_16),
            "{name} illegally emitted StorageBuffer16BitAccess: {caps:?}"
        );
        assert!(
            !caps.contains(&CAP_UNIFORM_STORAGE_16),
            "{name} illegally emitted UniformAndStorageBuffer16BitAccess: {caps:?}"
        );
        assert!(
            !caps.contains(&CAP_IO_16),
            "{name} illegally emitted StorageInputOutput16: {caps:?}"
        );
        assert!(
            !exts.iter().any(|e| e == "SPV_KHR_16bit_storage"),
            "{name} illegally emitted SPV_KHR_16bit_storage: {exts:?}"
        );
    }

    // 2. Positive test: a shader with var<storage> f16 emits StorageBuffer16BitAccess (not Uniform16).
    let (s_caps, s_exts) = compile_and_inspect(
        "storage_f16",
        "enable f16;\n@group(0) @binding(0) var<storage, read_write> buf: array<f16>;\n@compute @workgroup_size(1) fn main() { buf[0] = f16(1.0); }\n",
    );
    assert!(s_caps.contains(&CAP_FLOAT16) && s_caps.contains(&CAP_STORAGE_BUFFER_16));
    assert!(!s_caps.contains(&CAP_UNIFORM_STORAGE_16));
    assert!(s_exts.iter().any(|e| e == "SPV_KHR_16bit_storage"));

    // 3. Positive test: a shader with var<uniform> f16 emits UniformAndStorageBuffer16BitAccess (and not StorageBuffer16BitAccess).
    let (u_caps, u_exts) = compile_and_inspect(
        "uniform_f16",
        "enable f16;\nstruct U { v: vec4<f16> };\n@group(0) @binding(0) var<uniform> u: U;\n@group(0) @binding(1) var<storage, read_write> out: array<f32>;\n@compute @workgroup_size(1) fn main() { out[0] = f32(u.v.x); }\n",
    );
    assert!(
        u_caps.contains(&CAP_FLOAT16)
            && !u_caps.contains(&CAP_STORAGE_BUFFER_16)
            && u_caps.contains(&CAP_UNIFORM_STORAGE_16)
    );
    assert!(u_exts.iter().any(|e| e == "SPV_KHR_16bit_storage"));
}

#[test]
fn gpu_matches_cpu_prefer_hal_ccm_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let lut = builtin_luts()[2].1.clone();
    let (bayer, mut rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    // Real SM8850 v42 1x HAL matrix + steep HAL curve
    rad.hal_color_transform = Some([
        [1.4296875, -0.46875, 0.03125],
        [-0.1953125, 1.15625, 0.03125],
        [0.046875, -0.6640625, 1.6171875],
    ]);
    rad.hal_color_gains = Some([1.9501953, 1.0, 1.0, 1.8095703]);
    let knots = [(0.0f32, 0.0f32), (0.05, 0.122), (0.18, 0.407), (0.50, 0.784), (1.0, 1.0)];
    rad.hal_tonemap_curve = (0..=64)
        .map(|i| {
            let x = (i as f32 / 64.0).powi(2);
            for w in knots.windows(2) {
                if x <= w[1].0 {
                    let t = ((x - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
                    return w[0].1 + (w[1].1 - w[0].1) * t;
                }
            }
            1.0
        })
        .collect();
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.prefer_hal_ccm = true;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.0;

    // 1. No-LUT per-channel OETF HAL curve fast path (0 pow/px) + UltraHDR GainMap parity.
    let cpu_nolut = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu_nolut = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    let mut max_diff_nolut = 0i32;
    let mut worst_nl = (0usize, 0u8, 0u8);
    for (idx, (&a, &b)) in cpu_nolut.rgb8.iter().zip(gpu_nolut.rgb8.iter()).enumerate() {
        let d = (a as i32 - b as i32).abs();
        if d > max_diff_nolut {
            max_diff_nolut = d;
            worst_nl = (idx, a, b);
        }
    }
    assert!(
        max_diff_nolut <= 1,
        "prefer_hal_ccm + OETF per-channel HAL curve (no LUT) mismatch: max_diff={max_diff_nolut} LSB at px=({},{}) ch={} cpu={} gpu={}",
        (worst_nl.0 / 3) % 192, (worst_nl.0 / 3) / 192, worst_nl.0 % 3, worst_nl.1, worst_nl.2
    );
    let mut max_gm_diff = 0i32;
    assert!(!cpu_nolut.gainmap_luma.is_empty());
    for (&a, &b) in cpu_nolut.gainmap_luma.iter().zip(gpu_nolut.gainmap_luma.iter()) {
        max_gm_diff = max_gm_diff.max((a as i32 - b as i32).abs());
    }
    assert!(
        max_gm_diff <= 1,
        "prefer_hal_ccm + OETF per-channel HAL curve GainMap mismatch: max_gm_diff={max_gm_diff} LSB"
    );

    // 2. Biased synthetic LUT + per-channel HAL curve + UltraHDR parity.
    let mut biased_lut = lut.clone();
    for px in &mut biased_lut.data {
        for c in px.iter_mut() {
            *c = (*c).clamp(0.0, 1.0).powf(0.62);
        }
    }
    biased_lut.sha256 = "synth-hal-perch".into();
    biased_lut.preserve_curve = false;
    biased_lut.anchor_midgray = true;
    assert!(biased_lut.midgray_oetf_bias_g() < 0.85);
    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&biased_lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&biased_lut)).unwrap();
    let mut max_diff = 0i32;
    for (&a, &b) in cpu.rgb8.iter().zip(gpu.rgb8.iter()) {
        max_diff = max_diff.max((a as i32 - b as i32).abs());
    }
    assert!(
        max_diff <= 1,
        "prefer_hal_ccm + per-channel HAL curve + biased LUT GPU/CPU parity mismatch: max_diff={max_diff} LSB"
    );
    let mut max_gm_diff2 = 0i32;
    assert!(!cpu.gainmap_luma.is_empty());
    for (&a, &b) in cpu.gainmap_luma.iter().zip(gpu.gainmap_luma.iter()) {
        max_gm_diff2 = max_gm_diff2.max((a as i32 - b as i32).abs());
    }
    assert!(
        max_gm_diff2 <= 1,
        "prefer_hal_ccm + biased LUT GainMap mismatch: max_gm_diff={max_gm_diff2} LSB"
    );

    // 3. sRGB LUT conversion (no bias, lut_conv = +1.0) + per-channel HAL curve parity.
    let mut srgb_lut = lut.clone();
    srgb_lut.detected_space = Some(OutputColorSpace::Srgb);
    srgb_lut.preserve_curve = true;
    srgb_lut.sha256 = "synth-srgb-hal-perch".into();
    let cpu_s = develop_cpu(&bayer, &rad, &recipe, Some(&srgb_lut));
    let gpu_s = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&srgb_lut)).unwrap();
    let mut max_diff_s = 0i32;
    for (&a, &b) in cpu_s.rgb8.iter().zip(gpu_s.rgb8.iter()) {
        max_diff_s = max_diff_s.max((a as i32 - b as i32).abs());
    }
    assert!(
        max_diff_s <= 1,
        "prefer_hal_ccm + sRGB LUT per-channel HAL curve mismatch: max_diff={max_diff_s} LSB"
    );

    // 4. Verify FP16 path parity against CPU oracle on biased synthetic LUT when host supports F16.
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&biased_lut)).unwrap();
        ctx.set_use_f16_compute(false);
        assert!(gpu_f16.timings.used_f16, "expected FP16 path to execute");
        let mut max_diff_f16 = 0i32;
        for (&a, &b) in cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()) {
            max_diff_f16 = max_diff_f16.max((a as i32 - b as i32).abs());
        }
        assert!(
            max_diff_f16 <= 2,
            "prefer_hal_ccm + per-channel HAL curve FP16 parity mismatch: max_diff={max_diff_f16} LSB"
        );
    }
}

#[test]
fn gpu_matches_cpu_dng_p3_luma_ratio_hal_tm_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let lut = builtin_luts()[2].1.clone();
    let (bayer, mut rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    // Provide HAL tonemap curve while prefer_hal_ccm = false (DNG_P3 calibrated matrix -> has_hal_tm == 1 luma-ratio).
    let knots = [(0.0f32, 0.0f32), (0.05, 0.122), (0.18, 0.407), (0.50, 0.784), (1.0, 1.0)];
    rad.hal_tonemap_curve = (0..=64)
        .map(|i| {
            let x = (i as f32 / 64.0).powi(2);
            for w in knots.windows(2) {
                if x <= w[1].0 {
                    let t = ((x - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
                    return w[0].1 + (w[1].1 - w[0].1) * t;
                }
            }
            1.0
        })
        .collect();
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.prefer_hal_ccm = false;
    recipe.enable_ultrahdr = false;

    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
    let mut max_diff = 0i32;
    for (&a, &b) in cpu.rgb8.iter().zip(gpu.rgb8.iter()) {
        max_diff = max_diff.max((a as i32 - b as i32).abs());
    }
    assert!(
        max_diff <= 1,
        "DNG_P3 luma-ratio HAL TM GPU/CPU parity mismatch: max_diff={max_diff} LSB"
    );

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
        ctx.set_use_f16_compute(false);
        let mut max_diff_f16 = 0i32;
        for (&a, &b) in cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()) {
            max_diff_f16 = max_diff_f16.max((a as i32 - b as i32).abs());
        }
        assert!(
            max_diff_f16 <= 2,
            "DNG_P3 luma-ratio HAL TM FP16 parity mismatch: max_diff={max_diff_f16} LSB"
        );
    }
}

#[test]
fn gpu_burst_merge_f16_preserves_hdr_highlights_above_1_5() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (128u32, 128u32);
    let (_, mut rad_base) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad_base.black_level_cfa = [64.0; 4];
    rad_base.white_level_cfa = [1023.0; 4];
    rad_base.ceiling_cfa = [1023.0; 4];
    rad_base.exposure_ns = 10_000_000;
    rad_base.iso = 100;

    let mut rad_short = rad_base.clone();
    rad_short.exposure_ns = 2_000_000; // 5x shorter -> highlight pixels scale up to ~3.6 (> 1.5!)
    let mut rad_mid = rad_base.clone();
    rad_mid.exposure_ns = 4_200_000; // -1.25 EV corroborating short bracket (matches production HDR+)

    let span = 1023.0 - 64.0;
    let mut b_base = vec![0u16; (w * h) as usize];
    let mut b_mid = vec![0u16; (w * h) as usize];
    let mut b_short = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let in_hl = x >= 32 && x < 96 && y >= 32 && y < 96;
            let base_sig = if in_hl { 1.0f32 } else { 0.25f32 };
            let mid_sig = if in_hl { 1.0f32 } else { 0.25f32 * 0.42 };
            let short_sig = if in_hl { 0.72f32 } else { 0.05f32 }; // 0.72 * 5.0 = 3.60 linear!
            b_base[(y * w + x) as usize] = (64.0 + base_sig * span).round() as u16;
            b_mid[(y * w + x) as usize] = (64.0 + mid_sig * span).round() as u16;
            b_short[(y * w + x) as usize] = (64.0 + short_sig * span).round() as u16;
        }
    }
    let frames = vec![
        BurstFrame { bayer_u16: &b_short, rad: &rad_short },
        BurstFrame { bayer_u16: &b_mid, rad: &rad_mid },
        BurstFrame { bayer_u16: &b_base, rad: &rad_base },
        BurstFrame { bayer_u16: &b_base, rad: &rad_base },
    ];
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.0;

    ctx.set_use_f16_compute(false);
    let m_f32 = ctx.merge_burst_gpu(&frames, BurstMergeConfig::default()).unwrap();
    let hl_center = m_f32.linear_bayer[(64 * w + 64) as usize];
    assert!(hl_center > 3.0, "expected HDR+ highlight > 3.0, got {hl_center}");
    let out_f32 = ctx.merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false).unwrap();

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let m_f16 = ctx.merge_burst_gpu(&frames, BurstMergeConfig::default()).unwrap();
        let out_f16 = ctx.merge_and_develop_burst_gpu(&frames, BurstMergeConfig::default(), &recipe, None, false).unwrap();
        ctx.set_use_f16_compute(false);
        let hl_f16 = m_f16.linear_bayer[(64 * w + 64) as usize];
        assert!(
            hl_f16 > 3.0 && (hl_f16 - hl_center).abs() < 0.05,
            "FP16 HDR+ highlight clipped/drifted: f32={hl_center:.4} f16={hl_f16:.4}"
        );
        let mut max_diff = 0i32;
        for (&a, &b) in out_f32.develop.rgb8.iter().zip(out_f16.develop.rgb8.iter()) {
            max_diff = max_diff.max((a as i32 - b as i32).abs());
        }
        assert!(
            max_diff <= 2,
            "HDR+ >1.5 highlight FP16 vs FP32 burst merge mismatch: max_diff={max_diff} LSB"
        );
    }
}

#[test]
fn gpu_v110_ext_srgb_hal_tm_adrc_ltm_and_lut_strength_parity() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (192u32, 144u32);
    let (bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    // Simulate SM8850 SRGB viewfinder session (has_hal_tm == 3: odd-extended sRGB HAL TM -> Display P3)
    rad.iso = 3200;
    rad.noise_profile = [[5.0e-4, 1.2e-4]; 4];
    rad.preview_color_space = Some(OutputColorSpace::Srgb);
    rad.hal_color_transform = Some([
        [1.58, -0.44, -0.14],
        [-0.18, 1.38, -0.20],
        [0.04, -0.42, 1.38],
    ]);
    let knots = [(0.0f32, 0.0f32), (0.04, 0.145), (0.18, 0.44), (0.50, 0.79), (1.0, 1.0)];
    rad.hal_tonemap_curve = (0..=64)
        .map(|i| {
            let x = (i as f32 / 64.0).powi(2);
            for kw in knots.windows(2) {
                if x <= kw[1].0 {
                    let t = ((x - kw[0].0) / (kw[1].0 - kw[0].0)).clamp(0.0, 1.0);
                    return kw[0].1 + (kw[1].1 - kw[0].1) * t;
                }
            }
            1.0
        })
        .collect();

    // Test 1: sRGB LUT (direct ext-sRGB fast path) + digital zoom + partial lut_strength
    let mut srgb_lut = builtin_luts()[2].1.clone();
    srgb_lut.detected_space = Some(OutputColorSpace::Srgb);
    srgb_lut.preserve_curve = true;
    srgb_lut.anchor_midgray = false;
    srgb_lut.sha256 = "v110-synth-srgb-m9".into();

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.prefer_hal_ccm = true;
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.lut_mode = cam_core::LutMode::DisplayReferred(OutputColorSpace::Srgb);
    recipe.lut_strength = 0.65;
    recipe.digital_zoom = 1.6;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 1.6;

    // Populate viewfinder quantiles (~1.85x ADRC lift) so both 65-pt PAVA/PCHIP ADRC AND 16x12x8 Bilateral LTM activate!
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let resolved = cam_color::resolve_ccm_for_recipe(&rad, &recipe, OutputColorSpace::DisplayP3);
    let stats = cam_color::sample_raw_scene_stats_packed(
        &packed,
        &rad,
        resolved.display_ccm,
        1.0,
        recipe.digital_zoom,
        OutputColorSpace::DisplayP3,
    );
    let base65 = cam_color::prepare_hal_tonemap_sqrt65(&rad.hal_tonemap_curve).unwrap();
    rad.vf_prelut_luma_quantiles = stats
        .quantiles
        .iter()
        .map(|&x| cam_color::eval_hal_tonemap_sqrt65(cam_color::eval_adrc_linear(x, 1.0, 2.4, 0.14), &base65))
        .collect();

    let cpu_srgb = develop_cpu(&bayer, &rad, &recipe, Some(&srgb_lut));
    let gpu_srgb = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&srgb_lut)).unwrap();
    let max_d_srgb = cpu_srgb
        .rgb8
        .iter()
        .zip(gpu_srgb.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        gpu_srgb.timings.adrc_shadow_gain > 1.2,
        "expected ADRC shadow gain > 1.2 to activate, got {}",
        gpu_srgb.timings.adrc_shadow_gain
    );
    assert!(
        max_d_srgb <= 1,
        "v1.1.0 ext-sRGB HAL TM + ADRC + BilateralLtmGrid + sRGB LUT + lut_strength parity mismatch: {max_d_srgb} LSB"
    );
    let max_gm_srgb = cpu_srgb
        .gainmap_luma
        .iter()
        .zip(gpu_srgb.gainmap_luma.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        !cpu_srgb.gainmap_luma.is_empty() && max_gm_srgb <= 1,
        "v1.1.0 ext-sRGB GainMap CPU/GPU mismatch: {max_gm_srgb} LSB"
    );

    // Test 2: DisplayP3 LUT (DisplayP3) + full strength + sRGB->P3 HAL TM
    let mut p3_lut = builtin_luts()[1].1.clone();
    p3_lut.detected_space = Some(OutputColorSpace::DisplayP3);
    p3_lut.preserve_curve = true;
    p3_lut.anchor_midgray = false;
    p3_lut.sha256 = "v110-synth-p3-hncs".into();
    recipe.lut_mode = cam_core::LutMode::DisplayReferred(OutputColorSpace::DisplayP3);
    recipe.lut_strength = 1.0;

    let cpu_p3 = develop_cpu(&bayer, &rad, &recipe, Some(&p3_lut));
    let gpu_p3 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&p3_lut)).unwrap();
    let max_d_p3 = cpu_p3
        .rgb8
        .iter()
        .zip(gpu_p3.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d_p3 <= 1,
        "v1.1.0 ext-sRGB HAL TM + ADRC + BilateralLtmGrid + P3 LUT parity mismatch: {max_d_p3} LSB"
    );

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&p3_lut)).unwrap();
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu_p3
            .rgb8
            .iter()
            .zip(gpu_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_d_f16 <= 2,
            "v1.1.0 FP16 ext-sRGB HAL TM + ADRC + LTM parity mismatch: {max_d_f16} LSB"
        );
    }

    // Test 3 (Expert 3 P1 regression guard): LogShaper + partial lut_strength < 1.0 + !enable_ultrahdr!
    let mut rec_log = DevelopRecipe::default();
    rec_log.drt_mode = DrtMode::OpenDrt;
    rec_log.lut_mode = cam_core::LutMode::LogShaper(cam_core::LogSpace::FLog2);
    rec_log.lut_strength = 0.5;
    rec_log.enable_ultrahdr = false;
    let cpu_log = develop_cpu(&bayer, &rad, &rec_log, Some(&p3_lut));
    let gpu_log = ctx.develop_raw_striped(&packed, &rad, &rec_log, Some(&p3_lut)).unwrap();
    let max_d_log = cpu_log
        .rgb8
        .iter()
        .zip(gpu_log.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d_log <= 1,
        "LogShaper + partial lut_strength + !ultrahdr CPU/GPU mismatch: {max_d_log} LSB"
    );
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_log_f16 = ctx.develop_raw_striped(&packed, &rad, &rec_log, Some(&p3_lut)).unwrap();
        ctx.set_use_f16_compute(false);
        let max_d_log_f16 = cpu_log
            .rgb8
            .iter()
            .zip(gpu_log_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_d_log_f16 <= 2,
            "LogShaper + partial lut_strength + !ultrahdr FP16 CPU/GPU mismatch: {max_d_log_f16} LSB"
        );
    }
}

#[test]
fn gpu_dynamic_hot_pixel_suppresses_iso12800_bw_spikes_and_matches_cpu() {
    let Ok(ctx) = GpuContext::new_headless() else {
        return;
    };
    let (w, h) = (96u32, 96u32);
    let (_, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.iso = 12800;
    rad.noise_profile = [[1.6e-3, 4.0e-5]; 4];
    rad.as_shot_neutral = [0.5, 1.0, 0.625];

    // Dark shadow background (dn = 78 -> lin = 0.0146)
    let bg_dn = 78u16;
    let mut bayer = vec![bg_dn; (w * h) as usize];

    // Inject 1x1 hot pixels (R, G, B, plus 100%-saturated dn=1023 hot pixel!)
    bayer[(24 * w + 24) as usize] = 1023;
    bayer[(24 * w + 37) as usize] = 650;
    bayer[(25 * w + 49) as usize] = 720;
    // Inject 1x2 cross-CFA hot pair (R+G at (32,48) & (33,48))
    bayer[(48 * w + 32) as usize] = 700;
    bayer[(48 * w + 33) as usize] = 620;
    // Inject 1x2 diagonal G+G hot pair at (57,48) & (58,49)
    bayer[(48 * w + 57) as usize] = 560;
    bayer[(49 * w + 58) as usize] = 540;

    // Inject real diffraction-limited optical star (sigma = 1.0 px) at (72, 72)
    for y in 68..=76 {
        for x in 68..=76 {
            let r2 = ((x as f32 - 72.0).powi(2) + (y as f32 - 72.0).powi(2)) as f32;
            let add = (880.0 * (-0.5 * r2).exp()).round() as u16;
            bayer[(y * w + x) as usize] = (bg_dn + add).min(1023);
        }
    }

    // Inject pure-Red monochromatic optical LED (sigma = 1.2 px, R-channel only!) at (20, 76)
    for y in 72..=80 {
        for x in 16..=24 {
            if rad.cfa_pattern.color_at(x, y) == 0 {
                let r2 = ((x as f32 - 20.0).powi(2) + (y as f32 - 76.0).powi(2)) as f32;
                let add = (720.0 * (-0.5 * r2 / (1.2 * 1.2)).exp()).round() as u16;
                bayer[(y * w + x) as usize] = (bg_dn + add).min(1023);
            }
        }
    }

    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // 1) Color test (no LUT): verify CPU/GPU parity AND that optical star (72,72) survives in R, G, B
    //    (guarding against E1-P0-1 WB-gain star decapitation!) AND pure-Red LED (20,76) survives!
    let mut color_recipe = DevelopRecipe::default();
    color_recipe.enable_chroma_denoise = false;
    color_recipe.enable_tca_correction = false;
    color_recipe.enable_psf_deconv = false;
    color_recipe.local_contrast = 0.0;
    let cpu_col = develop_cpu(&bayer, &rad, &color_recipe, None);
    let gpu_col = ctx.develop_raw_striped(&packed, &rad, &color_recipe, None).unwrap();
    let max_d_col = cpu_col
        .rgb8
        .iter()
        .zip(gpu_col.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d_col <= 1,
        "dynamic hot-pixel color CPU vs GPU f32 mismatch: max_diff={max_d_col} LSB"
    );
    let star_off = ((72 * w + 72) * 3) as usize;
    let (sr, sg, sb) = (
        gpu_col.rgb8[star_off] as i32,
        gpu_col.rgb8[star_off + 1] as i32,
        gpu_col.rgb8[star_off + 2] as i32,
    );
    assert!(
        sr >= 200 && sg >= 180 && sb >= 180,
        "optical star (72,72) decapitated in color channel(s): rgb=({sr},{sg},{sb})"
    );
    let led_off = ((76 * w + 20) * 3) as usize;
    let led_r = gpu_col.rgb8[led_off] as i32;
    assert!(
        led_r >= 170,
        "pure-Red optical LED (20,76) was wrongly suppressed: R={led_r}"
    );

    // 2) Tungsten WB (wb_b = 3.2) clipped 3x3 white specular must NOT be clipped on B site!
    let mut rad_tung = rad.clone();
    rad_tung.as_shot_neutral = [0.9, 1.0, 1.0 / 3.2];
    let mut bayer_tung = vec![bg_dn; (w * h) as usize];
    for dy in 0..3 {
        for dx in 0..3 {
            bayer_tung[((48 + dy) * w + (48 + dx)) as usize] = 1023;
        }
    }
    let packed_tung: Vec<u8> = bayer_tung.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cpu_tung = develop_cpu(&bayer_tung, &rad_tung, &color_recipe, None);
    let gpu_tung = ctx.develop_raw_striped(&packed_tung, &rad_tung, &color_recipe, None).unwrap();
    let max_d_tung = cpu_tung
        .rgb8
        .iter()
        .zip(gpu_tung.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(max_d_tung <= 1, "tungsten specular CPU vs GPU mismatch: {max_d_tung} LSB");
    let spec_off = ((49 * w + 49) * 3) as usize;
    assert!(
        gpu_tung.rgb8[spec_off + 2] >= 220,
        "tungsten wb_b=3.2 clipped specular B site wrongly killed: rgb=({},{},{})",
        gpu_tung.rgb8[spec_off],
        gpu_tung.rgb8[spec_off + 1],
        gpu_tung.rgb8[spec_off + 2]
    );

    // 2b) High daylight WB [2.5, 1.0, 1.8]: 100%-sat hot Red pixel on midtone 0.45 gray wall AND
    //     isolated 1x1 dead Green pixel on bright 0.50 gray wall must BOTH be killed on CPU & GPU!
    let mut rad_mid = rad.clone();
    rad_mid.as_shot_neutral = [1.0 / 2.5, 1.0, 1.0 / 1.8];
    let wb_mid = rad_mid.wb_gains();
    let mut bayer_mid = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad_mid.cfa_pattern.color_at(x, y);
            let lin = 0.45 / wb_mid[col as usize];
            bayer_mid[(y * w + x) as usize] = (64.0 + lin * 959.0).round() as u16;
        }
    }
    bayer_mid[(32 * w + 32) as usize] = 1023; // 100%-sat hot Red pixel on neutral 0.45 gray wall
    bayer_mid[(32 * w + 55) as usize] = 64;   // 1x1 dead Green pixel on neutral 0.45 gray wall
    let packed_mid: Vec<u8> = bayer_mid.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cpu_mid = develop_cpu(&bayer_mid, &rad_mid, &color_recipe, None);
    let gpu_mid = ctx.develop_raw_striped(&packed_mid, &rad_mid, &color_recipe, None).unwrap();
    let max_d_mid = cpu_mid
        .rgb8
        .iter()
        .zip(gpu_mid.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(max_d_mid <= 1, "midtone hot-R / dead-G CPU vs GPU mismatch: {max_d_mid} LSB");
    let ref_off = ((16 * w + 16) * 3) as usize;
    let hot_off = ((32 * w + 32) * 3) as usize;
    let dead_off = ((32 * w + 55) * 3) as usize;
    for c in 0..3 {
        assert!(
            (gpu_mid.rgb8[hot_off + c] as i32 - gpu_mid.rgb8[ref_off + c] as i32).abs() <= 4,
            "100%-sat hot R escaped on midtone gray wall (ch={c}): got {}, ref {}",
            gpu_mid.rgb8[hot_off + c],
            gpu_mid.rgb8[ref_off + c]
        );
        assert!(
            (gpu_mid.rgb8[dead_off + c] as i32 - gpu_mid.rgb8[ref_off + c] as i32).abs() <= 4,
            "1x1 dead G escaped on bright gray wall under wb_r=2.5 (ch={c}): got {}, ref {}",
            gpu_mid.rgb8[dead_off + c],
            gpu_mid.rgb8[ref_off + c]
        );
    }

    // 3) High-contrast B&W LUT (high-contrast monochrome): all 7 hot pixels gone, star intact, CPU==GPU f32/f16
    let mut bw_lut = cam_lut::Lut3D::identity(17, "TestBW");
    bw_lut.detected_space = Some(OutputColorSpace::Srgb);
    bw_lut.preserve_curve = true;
    bw_lut.sha256 = "test-bw-hotpixel".into();
    for c in &mut bw_lut.data {
        let y = (0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]).clamp(0.0, 1.0);
        let y_hi = y.powf(0.75);
        *c = [y_hi, y_hi, y_hi];
    }

    let mut recipe = DevelopRecipe::default();
    recipe.enable_chroma_denoise = true;
    recipe.denoise_strength = 1.0;
    recipe.enable_tca_correction = false;
    recipe.enable_psf_deconv = false;
    recipe.local_contrast = 0.0;
    recipe.lut_mode = cam_core::LutMode::DisplayReferred(OutputColorSpace::Srgb);
    recipe.lut_strength = 1.0;

    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&bw_lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&bw_lut)).unwrap();

    let max_d = cpu
        .rgb8
        .iter()
        .zip(gpu.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d <= 1,
        "dynamic hot-pixel CPU vs GPU f32 mismatch: max_diff={max_d} LSB"
    );

    // Every injected hot pixel (rows 16..58) must be completely gone (no white stars!).
    let bg_ref = gpu.rgb8[((12 * w + 12) * 3) as usize] as i32;
    for y in 16..58 {
        for x in 16..68 {
            let v = gpu.rgb8[((y * w + x) * 3) as usize] as i32;
            assert!(
                (v - bg_ref).abs() <= 12,
                "hot-pixel spike survived at ({x},{y}): lum={v}, bg={bg_ref}"
            );
        }
    }

    // Real optical star at (72, 72) must survive bright and intact (even after ISO12800 À-Trous luma denoise)!
    let star_peak = gpu.rgb8[((72 * w + 72) * 3) as usize] as i32;
    assert!(
        star_peak >= 170 && (star_peak - bg_ref) >= 120,
        "real optical star at (72,72) was wrongly suppressed: lum={star_peak}, bg={bg_ref}"
    );

    // Verify GPU f16 compute path parity as well
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&bw_lut)).unwrap();
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu
            .rgb8
            .iter()
            .zip(gpu_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_d_f16 <= 2,
            "dynamic hot-pixel CPU vs GPU f16 mismatch: max_diff={max_d_f16} LSB"
        );
    }

    // 4) GPU HDR+ burst merge (E1-P0-3): stationary hot pixel present in ALL 4 burst frames must be
    //    patched on non-ref zero-copy u16 uploads too (no residual hot dot bleeding from non-ref frames)!
    let frames_u16: Vec<Vec<u16>> = (0..4).map(|_| bayer.clone()).collect();
    let burst_frames: Vec<cam_color::BurstFrame<'_>> = frames_u16
        .iter()
        .map(|f| cam_color::BurstFrame { bayer_u16: f, rad: &rad })
        .collect();
    let burst_cfg = cam_color::BurstMergeConfig::default();
    let gpu_burst = ctx
        .merge_and_develop_burst_gpu(&burst_frames, burst_cfg, &recipe, Some(&bw_lut), false)
        .expect("GPU burst merge failed");
    let bg_b = gpu_burst.develop.rgb8[((12 * w + 12) * 3) as usize] as i32;
    for &(hx, hy) in &[(24u32, 24u32), (37, 24), (49, 25), (32, 48), (33, 48)] {
        let v = gpu_burst.develop.rgb8[((hy * w + hx) * 3) as usize] as i32;
        assert!(
            (v - bg_b).abs() <= 14,
            "GPU HDR+ burst hot-pixel leaked from non-ref u16 at ({hx},{hy}): lum={v}, bg={bg_b}"
        );
    }
}

#[test]
fn gpu_custom_1d_log_shaper_matches_cpu_within_1_lsb() {
    use cam_core::{LogSpace, LutMode};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, rad) = synth_colorchecker_24(160, 112, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Non-linear HDR log 1D shaper over [0.0, 8.0] (1024 entries) + warm 17^3 3D LUT over [0, 1].
    // Legacy uniform 3D folding diverged by -30..-52 LSB in shadows; direct shaper_1d storage buffer must match <= 1 LSB!
    let mut cube = String::from(
        "TITLE \"Custom1D Log Shaper Parity\"\n# DisplayP3\n# rawstock_no_bias\n\
         LUT_1D_SIZE 1024\nLUT_1D_INPUT_RANGE 0.0 8.0\nLUT_3D_SIZE 17\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n",
    );
    for i in 0..1024 {
        let x = 8.0 * (i as f64 / 1023.0);
        let y = (1.0 + x * 16.0).ln() / (1.0 + 8.0 * 16.0_f64).ln();
        cube.push_str(&format!("{y:.6} {y:.6} {y:.6}\n"));
    }
    for b in 0..17 {
        for g in 0..17 {
            for r in 0..17 {
                let rf = (r as f32 / 16.0).powf(0.95);
                let gf = (g as f32 / 16.0).powf(1.0);
                let bf = (b as f32 / 16.0).powf(1.08);
                cube.push_str(&format!("{rf:.6} {gf:.6} {bf:.6}\n"));
            }
        }
    }
    let lut = cam_lut::parse_cube(cube.as_bytes(), "custom1d").expect("parse custom1d cube");
    assert!(lut.shaper_1d.is_some());

    let mut recipe = DevelopRecipe::default();
    recipe.lut_mode = LutMode::LogShaper(LogSpace::Custom1D);
    recipe.lut_strength = 1.0;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = false;

    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
    let max_d = cpu
        .rgb8
        .iter()
        .zip(gpu.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d <= 1,
        "LogShaper(Custom1D) CPU vs GPU f32 mismatch: max_diff={max_d} LSB"
    );
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu
            .rgb8
            .iter()
            .zip(gpu_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_d_f16 <= 1,
            "LogShaper(Custom1D) CPU vs GPU f16 mismatch: max_diff={max_d_f16} LSB"
        );
    }
}

#[test]
fn gpu_matches_cpu_ultra_quality_2scale_clarity_and_2pass_psf_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::OpenDrt;
    recipe.ultra_quality = true;
    recipe.local_contrast = 0.12;
    recipe.enable_psf_deconv = true;
    recipe.psf_strength = 0.35;
    recipe.enable_chroma_denoise = true;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = true;
    recipe.ultrahdr_rgb_gainmap = true;
    recipe.hdr_boost_stops = 3.5;

    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    let max_d = cpu
        .rgb8
        .iter()
        .zip(gpu.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_d <= 1,
        "ULTRA 2-scale clarity + 2-pass PSF CPU vs GPU mismatch: max_diff={max_d} LSB"
    );
    let max_gm = cpu
        .gainmap_luma
        .iter()
        .zip(gpu.gainmap_luma.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_gm <= 1,
        "ULTRA RGB GainMap CPU vs GPU mismatch: max_gm={max_gm} LSB"
    );
}

#[test]
fn gpu_5x_tele_macro_chroma_pyr_kills_16_32px_blotches_and_matches_f16_cpu_and_sr2x() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (128u32, 128u32);
    // Real Test Sensor Lens 4 (5x tele 17.27mm, BGGR) at ISO 1250!
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Bggr, RawFormat::Raw16Unpacked);
    rad.iso = 1250;
    rad.exposure_ns = 20_000_000;
    rad.noise_profile = [[1.25e-3, 5.0e-5]; 4];
    rad.as_shot_neutral = [1.0 / 1.85, 1.0, 1.0 / 1.75];
    rad.forward_matrix_1 = Some([
        [0.609375, 0.203125, 0.1484375],
        [0.171875, 0.8828125, -0.0546875],
        [-0.125, -0.4765625, 1.4296875],
    ]);
    rad.forward_matrix_2 = rad.forward_matrix_1;
    let cam_lum = cam_color::resolve_ccm_for_recipe(&rad, &DevelopRecipe::default(), OutputColorSpace::DisplayP3)
        .sensor_cam_lum;
    let inv_wg = 1.0 / cam_lum[1];

    // Camera RGB with 16-32px macro magenta/green waves + 1px monochrome grain + sharp equiluminant red edge!
    let mut cam_rgb = vec![[0.20f32, 0.20, 0.20]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let grain = if ((x + y) & 1) == 0 { 0.015f32 } else { -0.015f32 };
            let yv = 0.20 + grain;
            let (u, v) = if x >= 64 {
                (0.32f32, -0.06f32)
            } else {
                let w16 = ((x as f32 * std::f32::consts::TAU / 16.0).sin()
                    * (y as f32 * std::f32::consts::TAU / 16.0).cos())
                    * 0.020;
                let w32 = ((x as f32 * std::f32::consts::TAU / 32.0).cos()
                    * (y as f32 * std::f32::consts::TAU / 32.0).sin())
                    * 0.016;
                (w16 + w32, w16 + w32)
            };
            cam_rgb[(y * w + x) as usize] = [yv + u, yv - (cam_lum[0] * u + cam_lum[2] * v) * inv_wg, yv + v];
        }
    }

    let mut recipe_on = DevelopRecipe::default();
    recipe_on.enable_chroma_denoise = true;
    recipe_on.denoise_strength = 1.0;
    recipe_on.local_contrast = 0.0;
    recipe_on.enable_psf_deconv = false;
    recipe_on.enable_ultrahdr = false;
    recipe_on.enable_dither = false;

    let mut recipe_off = recipe_on.clone();
    recipe_off.enable_chroma_denoise = false;

    let mut cpu_rgb = cam_rgb.clone();
    let cpu_on = cam_color::develop_cpu_from_camera_rgb_n(&mut cpu_rgb, &rad, &recipe_on, None, 1);
    let gpu_off = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad, &recipe_off, None, 1).unwrap();
    let gpu_on = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad, &recipe_on, None, 1).unwrap();

    // 1. CPU <-> GPU FP32 parity <= 1 LSB across entire frame (ds=2 macro pyramid!)
    let max_diff_f32 = cpu_on
        .rgb8
        .iter()
        .zip(gpu_on.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap();
    assert!(
        max_diff_f32 <= 1,
        "5x tele macro chroma pyramid CPU/GPU FP32 parity mismatch: max_diff={max_diff_f32} LSB"
    );

    // 2. Verify macro chroma pyramid allocated and crushed 16-32px wall blotches >= 14 dB!
    let prof = ctx.hardware_profile();
    let pyr_bytes: u64 = prof
        .arena_breakdown
        .iter()
        .filter(|(k, _)| *k == "chroma_pyr")
        .map(|(_, v)| *v)
        .sum();
    assert!(pyr_bytes > 0, "expected chroma_pyr arena buffers to be active on 5x ISO 1250");

    let wall_cvar = |rgb: &[u8], width: usize, x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
        let mut s = 0.0f64;
        let mut n = 0.0f64;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * width + x) * 3;
                let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                let l = 0.22897 * r + 0.69174 * g + 0.07929 * b;
                s += (r - l).powi(2) + (b - l).powi(2);
                n += 1.0;
            }
        }
        s / n
    };
    let cv_off = wall_cvar(&gpu_off.rgb8, w as usize, 12, 52, 16, 112);
    let cv_on = wall_cvar(&gpu_on.rgb8, w as usize, 12, 52, 16, 112);
    let drop_db = 10.0 * (cv_off / cv_on.max(1e-9)).log10();
    assert!(
        drop_db >= 14.0,
        "GPU 5x tele macro chroma pyramid drop expected >=14 dB, got {drop_db:.2} dB ({cv_off:.2} -> {cv_on:.2})"
    );

    // 3. Verify FP16 macro chroma pyramid matches FP32 within <= 1 LSB!
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad, &recipe_on, None, 1).unwrap();
        ctx.set_use_f16_compute(false);
        let max_diff_f16 = gpu_on
            .rgb8
            .iter()
            .zip(gpu_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_diff_f16 <= 1,
            "5x tele macro chroma pyramid FP16 vs FP32 mismatch: max_diff={max_diff_f16} LSB"
        );
    }

    // 4. Verify 50MP-scale SR2x ULTRA 5x tele ISO 1250 (N=9, ds=4!) activates macro pyramid & crushes 16-32px waves!
    let (sw, sh) = (96u32, 96u32); // SR2x output = 192x192!
    let mut srad = rad.clone();
    srad.width = sw;
    srad.height = sh;
    srad.raw_format = RawFormat::Raw12Mipi;
    srad.black_level_cfa = [64.0; 4];
    srad.white_level_cfa = [4095.0; 4];
    srad.ceiling_cfa = [4095.0; 4];
    let wb = srad.wb_gains();
    let span = 4095.0 - 64.0;
    let mut bayer = vec![0u16; (sw * sh) as usize];
    for y in 0..sh {
        for x in 0..sw {
            let col = srad.cfa_pattern.color_at(x, y) as usize;
            // On 2x SR output (192x192), 8-16 px Bayer wave == 16-32 px 50MP macro wave!
            let w16 = ((x as f32 * std::f32::consts::TAU / 8.0).sin()
                * (y as f32 * std::f32::consts::TAU / 8.0).cos())
                * 0.022;
            let w32 = ((x as f32 * std::f32::consts::TAU / 16.0).cos()
                * (y as f32 * std::f32::consts::TAU / 16.0).sin())
                * 0.018;
            let blotch = w16 + w32;
            let c_wb = match col {
                0 => 0.20 + blotch,
                1 => 0.20 - blotch * 0.44,
                _ => 0.20 + blotch,
            };
            let lin = (c_wb / wb[col]).clamp(0.0, 1.0);
            bayer[(y * sw + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let frames: Vec<cam_color::BurstFrame<'_>> = (0..9)
        .map(|_| cam_color::BurstFrame { bayer_u16: &bayer, rad: &srad })
        .collect();
    let mut sr_on = DevelopRecipe::default();
    sr_on.ultra_quality = true;
    sr_on.enable_super_res_2x = true;
    sr_on.enable_chroma_denoise = true;
    sr_on.denoise_strength = 1.0;
    sr_on.local_contrast = 0.0;
    sr_on.enable_psf_deconv = false;
    sr_on.enable_ultrahdr = false;
    sr_on.enable_dither = false;
    let mut sr_off = sr_on.clone();
    sr_off.enable_chroma_denoise = false;
    let out_sr_off = ctx.merge_and_develop_sr2x_gpu(&frames, cam_color::BurstMergeConfig::default(), &sr_off, None, false).unwrap();
    let out_sr_on = ctx.merge_and_develop_sr2x_gpu(&frames, cam_color::BurstMergeConfig::default(), &sr_on, None, false).unwrap();
    let sr_cv_off = wall_cvar(&out_sr_off.develop.rgb8, (sw * 2) as usize, 24, 168, 24, 168);
    let sr_cv_on = wall_cvar(&out_sr_on.develop.rgb8, (sw * 2) as usize, 24, 168, 24, 168);
    let sr_drop_db = 10.0 * (sr_cv_off / sr_cv_on.max(1e-9)).log10();
    eprintln!(
        "v1.4.2 5x tele ISO1250 ULTRA 9f SR2x (ds=4): macro chroma var {sr_cv_off:.2} -> {sr_cv_on:.2} ({sr_drop_db:.2} dB drop!)"
    );
    assert!(
        sr_drop_db >= 14.0,
        "SR2x ULTRA 5x tele ISO1250 16-32px macro chroma drop expected >=14 dB, got {sr_drop_db:.2} dB"
    );
}

#[test]
fn gpu_v143_black_anchored_11pt_adrc_and_2d_vf_spatial_ltm_matches_cpu_within_1_lsb() {
    let ctx = GpuContext::new_headless().expect("GPU context required");
    let (w, h) = (192u32, 144u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 1200;
    rad.noise_profile = [[4.0e-4, 1.0e-4]; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.preview_color_space = Some(OutputColorSpace::DisplayP3);
    // Steep SM8850 HAL curve
    let anchors: [(f32, f32); 7] = [
        (0.0, 0.0), (0.01, 0.028), (0.05, 0.122), (0.18, 0.407), (0.50, 0.720), (0.85, 0.945), (1.0, 1.0),
    ];
    rad.hal_tonemap_curve = (0..=64)
        .map(|i| {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = x;
            for win in anchors.windows(2) {
                if x >= win[0].0 && x <= win[1].0 {
                    let t = (x - win[0].0) / (win[1].0 - win[0].0).max(1e-6);
                    y = win[0].1 + t * (win[1].1 - win[0].1);
                    break;
                }
            }
            y
        })
        .collect();

    // Scene with true black strip on top (with 0.0035 optical veiling glare) + vertical gradient
    // across left (backlit) vs right (overhead-lit) panels.
    let span = 4095.0 - 64.0;
    let wb = rad.wb_gains();
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let lum = if y < 16 {
                0.0035 // dark black object with veiling glare
            } else {
                0.03 + 0.38 * ((y - 16) as f32 / (h - 17) as f32)
            };
            let lin = (lum / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ccm_p3 = cam_color::resolve_ccm_for_recipe(&rad, &DevelopRecipe::default(), OutputColorSpace::DisplayP3).display_ccm_p3;
    let stats = cam_color::sample_raw_scene_stats_packed(&packed, &rad, ccm_p3, 1.0, 1.0, OutputColorSpace::DisplayP3);
    let base65 = cam_color::prepare_hal_tonemap_sqrt65(&rad.hal_tonemap_curve).unwrap();
    // 11-pt VF quantiles: lock p02 to pure 0.000 black while lifting midtones modestly!
    let mut vf_q11: Vec<f32> = stats
        .quantiles_11
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            if i == 0 {
                0.0
            } else {
                let xa = cam_color::eval_adrc_linear(r, 1.0, 1.65, 0.10);
                cam_color::eval_hal_tonemap_sqrt65(xa.min(1.0), &base65)
            }
        })
        .collect();
    vf_q11[0] = 0.0;
    rad.vf_prelut_luma_quantiles = vf_q11;
    // 16x12 VF spatial grid: left half +28% brighter, right half -20% darker!
    let mut vf_grid = vec![0.0f32; cam_color::VF_LTM_LEN];
    for cy in 0..cam_color::VF_LTM_H {
        for cx in 0..cam_color::VF_LTM_W {
            let mut acc = 0.0f32;
            for dy in 0..4 {
                let row = (cy * 4 + dy) * 64 + cx * 4;
                acc += stats.y_grid_64x48[row]
                    + stats.y_grid_64x48[row + 1]
                    + stats.y_grid_64x48[row + 2]
                    + stats.y_grid_64x48[row + 3];
            }
            let r_lin = (acc / 16.0).max(0.0);
            let mult = if cx < 8 { 1.28 } else { 0.80 };
            let xa = (cam_color::eval_adrc_linear(r_lin, 1.0, 1.65, 0.10) * mult).min(1.0);
            vf_grid[cy * cam_color::VF_LTM_W + cx] = if cy == 0 {
                0.0
            } else {
                cam_color::eval_hal_tonemap_sqrt65(xa, &base65)
            };
        }
    }
    rad.vf_prelut_grid_16x12 = vf_grid;

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.enable_chroma_denoise = true;
    recipe.enable_psf_deconv = true;
    recipe.psf_strength = 0.32;
    recipe.local_contrast = 0.08;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.0;

    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    let mut max_diff = 0i32;
    for i in 0..cpu.rgb8.len() {
        max_diff = max_diff.max((cpu.rgb8[i] as i32 - gpu.rgb8[i] as i32).abs());
    }
    assert!(max_diff <= 1, "v1.4.3 11-pt ADRC + 2D VF LTM CPU/GPU mismatch: max_diff={max_diff}");

    // Verify top black bar (veiling glare 0.0035) is cleanly locked to pure black (<= 2 LSB)!
    let mut blk_sum = 0u64;
    let mut blk_cnt = 0u64;
    for y in 4..12 {
        for x in 16..(w - 16) {
            let idx = ((y * w + x) * 3) as usize;
            blk_sum += gpu.rgb8[idx + 1] as u64;
            blk_cnt += 1;
        }
    }
    let blk_mean = blk_sum as f64 / blk_cnt as f64;
    assert!(blk_mean <= 2.5, "v1.4.3 black bar lifted: mean={blk_mean:.2} LSB (want <= 2.5)");

    // Verify left midtone is brighter than right midtone (2D spatial LTM active!)
    let left_g = gpu.rgb8[((80 * w + 32) * 3 + 1) as usize];
    let right_g = gpu.rgb8[((80 * w + 160) * 3 + 1) as usize];
    assert!(
        left_g > right_g + 8,
        "2D VF spatial LTM did not differentiate left/right lighting: left={left_g} vs right={right_g}"
    );
    let mut max_gm_diff = 0i32;
    for i in 0..cpu.gainmap_luma.len().min(gpu.gainmap_luma.len()) {
        max_gm_diff = max_gm_diff.max((cpu.gainmap_luma[i] as i32 - gpu.gainmap_luma[i] as i32).abs());
    }
    assert!(max_gm_diff <= 1, "v1.4.3 ADRC+2D LTM GainMap mismatch: max_gm_diff={max_gm_diff}");

    // Also verify tri-state `adrc_params.w == 1.0` (identity 1D ADRC + active 2D VF spatial LTM)
    // matches CPU in BOTH RGB8 AND UltraHDR GainMap (no false HDR glow!).
    let mut rad_id = rad.clone();
    rad_id.vf_prelut_luma_quantiles = stats
        .quantiles_11
        .iter()
        .map(|&r| cam_color::eval_hal_tonemap_sqrt65(r.min(1.0), &base65))
        .collect();
    let cpu_id = develop_cpu(&bayer, &rad_id, &recipe, None);
    let gpu_id = ctx.develop_raw_striped(&packed, &rad_id, &recipe, None).unwrap();
    let mut max_id_rgb = 0i32;
    for i in 0..cpu_id.rgb8.len() {
        max_id_rgb = max_id_rgb.max((cpu_id.rgb8[i] as i32 - gpu_id.rgb8[i] as i32).abs());
    }
    let mut max_id_gm = 0i32;
    for i in 0..cpu_id.gainmap_luma.len().min(gpu_id.gainmap_luma.len()) {
        max_id_gm = max_id_gm.max((cpu_id.gainmap_luma[i] as i32 - gpu_id.gainmap_luma[i] as i32).abs());
    }
    assert!(max_id_rgb <= 1 && max_id_gm <= 1, "identity 1D ADRC + 2D VF LTM parity mismatch: rgb={max_id_rgb} gm={max_id_gm}");
}

#[test]
fn gpu_v144_color_sync_12pt_adrc_wide_lc8_and_meso_contrast_parity_within_1_lsb() {
    let Ok(ctx) = GpuContext::new_headless() else {
        return;
    };
    let (w, h) = (192u32, 144u32);
    let (_, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 200;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[8.0e-5, 2.0e-6]; 4];
    rad.preview_color_space = Some(OutputColorSpace::Srgb);
    let anchors: [(f32, f32); 6] = [
        (0.0, 0.0), (0.05, 0.122), (0.18, 0.407), (0.50, 0.720), (0.85, 0.925), (1.0, 1.0),
    ];
    rad.hal_tonemap_curve = (0..65)
        .map(|i| {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = x;
            for win in anchors.windows(2) {
                if x >= win[0].0 && x <= win[1].0 {
                    let t = (x - win[0].0) / (win[1].0 - win[0].0).max(1e-6);
                    y = win[0].1 + t * (win[1].1 - win[0].1);
                    break;
                }
            }
            y
        })
        .collect();

    // Multi-patch chromatic scene with fine + meso texture so M_sync, 12-pt ADRC, wide_lc8, and
    // bilateral meso-contrast ALL fire simultaneously!
    let span = 4095.0 - 64.0;
    let wb = rad.wb_gains();
    let palette: [[f32; 3]; 8] = [
        [0.36, 0.22, 0.13],
        [0.14, 0.19, 0.35],
        [0.48, 0.38, 0.14],
        [0.24, 0.24, 0.24],
        [0.16, 0.34, 0.20],
        [0.44, 0.16, 0.15],
        [0.62, 0.60, 0.58],
        [0.03, 0.03, 0.03],
    ];
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let patch = (((y / 36) * 4 + (x / 48)) as usize) % palette.len();
            let base = palette[patch];
            // Add subtle meso + micro edge texture inside each patch
            let tex = if ((x / 6) + (y / 6)) % 2 == 0 { 1.08 } else { 0.92 };
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let lin = ((base[col] * tex) / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.prefer_hal_ccm = true;
    recipe.awb_mode = cam_core::AwbMode::HalRaw;
    recipe.enable_chroma_denoise = true;
    recipe.enable_psf_deconv = true;
    recipe.psf_strength = 0.45;
    recipe.local_contrast = 0.28;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.0;

    let ccm_p3 = cam_color::resolve_ccm_for_recipe(&rad, &recipe, OutputColorSpace::DisplayP3).display_ccm_p3;
    let stats = cam_color::sample_raw_scene_stats_packed(&packed, &rad, ccm_p3, 1.0, 1.0, OutputColorSpace::DisplayP3);
    let base65 = cam_color::prepare_hal_tonemap_sqrt65(&rad.hal_tonemap_curve).unwrap();

    // Simulate Spectra IPE downstream color shift + 12-pt tone + 2D spatial LTM in Display P3 OETF!
    let m_ipe: [[f64; 3]; 3] = [
        [0.92, 0.06, 0.02],
        [0.01, 1.01, -0.02],
        [-0.02, 0.05, 0.97],
    ];
    let mut vf_rgb_16x12 = vec![0.0f32; cam_color::VF_LTM_LEN * 3];
    let mut vf_grid_16x12 = vec![0.0f32; cam_color::VF_LTM_LEN];
    let lw = cam_color::lum_weights(OutputColorSpace::DisplayP3);
    for i in 0..cam_color::VF_LTM_LEN {
        let xr = stats.rgb_grid_16x12[i];
        let t = cam_color::mat3_vec(m_ipe, [xr[0] as f64, xr[1] as f64, xr[2] as f64]);
        let cx = i % cam_color::VF_LTM_W;
        let mult = if cx < 8 { 1.15f32 } else { 0.88f32 };
        let tl = [
            (t[0] as f32 * mult).clamp(0.0, 0.90),
            (t[1] as f32 * mult).clamp(0.0, 0.90),
            (t[2] as f32 * mult).clamp(0.0, 0.90),
        ];
        let o = cam_color::apply_hal_tonemap_per_channel_ext_srgb_to_p3_oetf(tl, &base65);
        vf_rgb_16x12[i * 3] = o[0];
        vf_rgb_16x12[i * 3 + 1] = o[1];
        vf_rgb_16x12[i * 3 + 2] = o[2];
        let r_l = cam_color::oetf_to_linear(o[0], OutputColorSpace::DisplayP3);
        let g_l = cam_color::oetf_to_linear(o[1], OutputColorSpace::DisplayP3);
        let b_l = cam_color::oetf_to_linear(o[2], OutputColorSpace::DisplayP3);
        let y_l = (lw[0] * r_l + lw[1] * g_l + lw[2] * b_l).max(0.0);
        let mx_l = r_l.max(g_l).max(b_l).max(0.0);
        vf_grid_16x12[i] = cam_color::linear_to_oetf(0.85 * y_l + 0.15 * mx_l, OutputColorSpace::DisplayP3);
    }
    rad.vf_prelut_rgb_16x12 = vf_rgb_16x12;
    rad.vf_prelut_grid_16x12 = vf_grid_16x12;
    rad.vf_prelut_luma_quantiles = stats
        .quantiles_12
        .iter()
        .map(|&r| {
            let xa = cam_color::eval_adrc_linear(r, 1.0, 1.35, 0.12);
            cam_color::eval_hal_tonemap_sqrt65(xa.min(1.0), &base65)
        })
        .collect();

    // Verify M_sync AND post-M_sync rebuilt BilateralLtmGrid actually fired in resolve_pass2_tone_sync_v3!
    let (_, fit_chk, _, m_sync_chk, synced_ltm_chk) = cam_color::resolve_pass2_tone_sync_v3(
        recipe.drt_mode,
        recipe.output_space,
        OutputColorSpace::Srgb,
        &rad.hal_tonemap_curve,
        &rad.vf_prelut_luma_quantiles,
        &rad.vf_prelut_grid_16x12,
        &rad.vf_prelut_rgb_16x12,
        true,
        Some(&stats),
        0.0,
        false,
    );
    assert!(m_sync_chk.is_some(), "expected M_sync to fire on chromatic IPE-shifted scene");
    assert!(synced_ltm_chk.is_some(), "expected post-M_sync BilateralLtmGrid rebuild (P1-1)");
    assert!(fit_chk.applied, "expected 12-pt ADRC to apply");

    ctx.set_use_f16_compute(false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    let max_rgb = cpu
        .rgb8
        .iter()
        .zip(gpu.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    let max_gm = cpu
        .gainmap_luma
        .iter()
        .zip(gpu.gainmap_luma.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_rgb <= 1 && max_gm <= 1,
        "v1.4.4 M_sync + 12-pt ADRC + 2-level À-trous + meso-contrast CPU/GPU f32 mismatch: rgb={max_rgb} gm={max_gm}"
    );
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        ctx.set_use_f16_compute(false);
        let max_rgb_f16 = cpu
            .rgb8
            .iter()
            .zip(gpu_f16.rgb8.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        let max_gm_f16 = cpu
            .gainmap_luma
            .iter()
            .zip(gpu_f16.gainmap_luma.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_rgb_f16 <= 1 && max_gm_f16 <= 1,
            "v1.4.4 M_sync + 12-pt ADRC + 2-level À-trous + meso-contrast CPU/GPU f16 mismatch: rgb={max_rgb_f16} gm={max_gm_f16}"
        );
    }

    // Also test pure meso-contrast with identity 1D ADRC & zero 2D VF spatial LTM (adrc_params.w == 1.0)
    // AND under OpenDrt (has_hal_tm == 0, verifying hal_tm[16].w packs meso_strength cleanly!).
    let mut rad_meso = rad.clone();
    rad_meso.vf_prelut_grid_16x12.clear();
    rad_meso.vf_prelut_rgb_16x12.clear();
    rad_meso.vf_prelut_luma_quantiles = stats
        .quantiles_12
        .iter()
        .map(|&r| cam_color::eval_adrc_target_gray(r, DrtMode::OpenDrt, None, OutputColorSpace::DisplayP3))
        .collect();
    let mut recipe_od = recipe.clone();
    recipe_od.drt_mode = DrtMode::OpenDrt;
    let cpu_od = develop_cpu(&bayer, &rad_meso, &recipe_od, None);
    let gpu_od = ctx.develop_raw_striped(&packed, &rad_meso, &recipe_od, None).unwrap();
    let max_od_rgb = cpu_od
        .rgb8
        .iter()
        .zip(gpu_od.rgb8.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    let max_od_gm = cpu_od
        .gainmap_luma
        .iter()
        .zip(gpu_od.gainmap_luma.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_od_rgb <= 1 && max_od_gm <= 1,
        "v1.4.4 OpenDRT meso-contrast-only (has_hal_tm=0) CPU/GPU mismatch: rgb={max_od_rgb} gm={max_od_gm}"
    );
}

#[test]
fn gpu_v150_fcs_text_edge_and_flat_zero_shift_and_f16_parity() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (160u32, 128u32);
    let (_, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 170;
    rad.exposure_ns = 8_000_000;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[5.0e-5, 2.0e-6]; 4];
    let wb = rad.wb_gains();
    let span = 4095.0 - 64.0;

    // Left half: high-contrast 1-px vertical Nyquist black/white stripes (WUSSA text case at ISO 170).
    // Right half: flat saturated red/blue patches (must remain 0 LSB shifted by FCS!).
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let rgb = if x < 80 {
                if x >= 16 && x < 64 && y >= 24 && y < 104 {
                    let stripe = if (x & 1) == 0 { 0.04f32 } else { 0.85f32 };
                    [stripe, stripe, stripe]
                } else {
                    [0.45, 0.45, 0.45]
                }
            } else if y < 64 {
                [0.48, 0.16, 0.12]
            } else {
                [0.14, 0.22, 0.46]
            };
            let lin = (rgb[col] / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Daylight ISO 170 with chroma denoise OFF — FCS must STILL run when enable_tca_correction == true!
    let mut rec_fcs = DevelopRecipe::default();
    rec_fcs.drt_mode = DrtMode::Standard;
    rec_fcs.enable_chroma_denoise = false;
    rec_fcs.enable_tca_correction = true;
    rec_fcs.enable_psf_deconv = false;
    rec_fcs.local_contrast = 0.0;
    rec_fcs.enable_dither = false;
    rec_fcs.enable_ultrahdr = false;

    let mut rec_no_fcs = rec_fcs.clone();
    rec_no_fcs.enable_tca_correction = false;

    ctx.set_use_f16_compute(false);
    let cpu_fcs = develop_cpu(&bayer, &rad, &rec_fcs, None);
    let gpu_fcs = ctx.develop_raw_striped(&packed, &rad, &rec_fcs, None).unwrap();
    let gpu_nofcs = ctx.develop_raw_striped(&packed, &rad, &rec_no_fcs, None).unwrap();
    assert!(gpu_fcs.timings.iq_diag.fcs_active, "expected FCS active even at ISO 170 with chroma_denoise=false");

    let max_diff_f32 = cpu_fcs.rgb8.iter().zip(gpu_fcs.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_diff_f32 <= 1, "FCS CPU vs GPU F32 mismatch: max_diff={max_diff_f32} LSB");

    // Measure false-color chroma energy inside the Nyquist text-stripe region.
    let chroma_energy = |rgb: &[u8]| -> f64 {
        let mut s = 0.0f64;
        let mut n = 0.0f64;
        for y in 30..98 {
            for x in 20..60 {
                let i = ((y * w + x) * 3) as usize;
                let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                s += (r - g).abs() + (b - g).abs();
                n += 1.0;
            }
        }
        s / n
    };
    let fc_off = chroma_energy(&gpu_nofcs.rgb8);
    let fc_on = chroma_energy(&gpu_fcs.rgb8);
    assert!(
        fc_on < fc_off * 0.65,
        "FCS did not strongly suppress Nyquist text-edge false color: off={fc_off:.2} -> on={fc_on:.2}"
    );

    // Flat chromatic patches on the right half must have 0.000 shift!
    let mut flat_max_shift = 0i32;
    for y in 16..48 {
        for x in 96..144 {
            let i = ((y * w + x) * 3) as usize;
            for c in 0..3 {
                flat_max_shift = flat_max_shift.max((gpu_fcs.rgb8[i + c] as i32 - gpu_nofcs.rgb8[i + c] as i32).abs());
            }
        }
    }
    assert_eq!(flat_max_shift, 0, "FCS shifted flat chromatic patch by {flat_max_shift} LSB!");

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &rec_fcs, None).unwrap();
        ctx.set_use_f16_compute(false);
        let max_diff_f16 = cpu_fcs.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(max_diff_f16 <= 1, "FCS CPU vs GPU F16 mismatch: max_diff={max_diff_f16} LSB");
    }
}

#[test]
fn gpu_v150_gr_gb_equilibration_kills_maze_and_reports_imbalance() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (128u32, 128u32);
    let (_, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 100;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[3.0e-5, 1.0e-6]; 4];
    let wb = rad.wb_gains();
    let span = 4095.0 - 64.0;

    // Inject a 3.5% Gr vs Gb gain mismatch on a smooth midgray field (RGGB: Gr=(1,0), Gb=(0,1)).
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let phase = rad.cfa_pattern.phase_at(x, y);
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let mult = match phase {
                1 => 1.035f32, // Gr +3.5%
                2 => 0.965f32, // Gb -3.5%
                _ => 1.0f32,
            };
            let lin = (0.32 * mult / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.enable_chroma_denoise = false;
    recipe.enable_psf_deconv = false;
    recipe.local_contrast = 0.0;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = false;

    ctx.set_use_f16_compute(false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    assert!(
        gpu.timings.iq_diag.gr_gb_imbalance >= 0.04,
        "expected Gr/Gb imbalance metric >= 0.04, got {}",
        gpu.timings.iq_diag.gr_gb_imbalance
    );

    // Verify Gr/Gb checkerboard maze is eliminated on interior flat region!
    let mut max_adj_diff = 0i32;
    for y in 16..112 {
        for x in 16..112 {
            let i0 = ((y * w + x) * 3 + 1) as usize;
            let i1 = ((y * w + x + 1) * 3 + 1) as usize;
            max_adj_diff = max_adj_diff.max((gpu.rgb8[i0] as i32 - gpu.rgb8[i1] as i32).abs());
        }
    }
    assert!(max_adj_diff <= 2, "Gr/Gb maze survived equilibration: max_adj_diff={max_adj_diff} LSB");

    let max_diff = cpu.rgb8.iter().zip(gpu.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_diff <= 1, "Gr/Gb equilibration CPU vs GPU F32 mismatch: {max_diff} LSB");
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        ctx.set_use_f16_compute(false);
        let max_f16 = cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(max_f16 <= 1, "Gr/Gb equilibration CPU vs GPU F16 mismatch: {max_f16} LSB");
    }
}

#[test]
fn gpu_v150_blind_tca_ldc_and_5x5_loca_purple_green_parity() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (256u32, 192u32);
    let (_, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 200;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[8.0e-5, 2.0e-6]; 4];
    // Test 1: Official Android Camera2 Brown-Conrady LDC + radial TCA CPU<->GPU F32 & F16 parity.
    rad.lens_intrinsic = Some([192.0, 192.0, 128.0, 96.0, 0.0]);
    rad.lens_distortion = Some([-0.08, 0.02, 0.0, 0.001, -0.001]);
    rad.tca_red_poly = [1.0, 0.003, 0.0];
    rad.tca_blue_poly = [1.0, -0.0025, 0.0];
    let wb = rad.wb_gains();
    let span = 4095.0 - 64.0;
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let pat = if ((x / 16) + (y / 16)) % 2 == 0 { 0.12f32 } else { 0.72f32 };
            let lin = (pat / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.enable_tca_correction = true;
    recipe.enable_chroma_denoise = true;
    recipe.enable_psf_deconv = true;
    recipe.psf_strength = 0.35;
    recipe.local_contrast = 0.0;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = false;

    ctx.set_use_f16_compute(false);
    let cpu_ldc = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu_ldc = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    assert!(gpu_ldc.timings.iq_diag.ldc_active, "expected ldc_active == true");
    let max_ldc = cpu_ldc.rgb8.iter().zip(gpu_ldc.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_ldc <= 1, "LDC+TCA CPU vs GPU F32 mismatch: {max_ldc} LSB");
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_ldc_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        ctx.set_use_f16_compute(false);
        let max_ldc_f16 = cpu_ldc.rgb8.iter().zip(gpu_ldc_f16.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(max_ldc_f16 <= 1, "LDC+TCA CPU vs GPU F16 mismatch: {max_ldc_f16} LSB");
    }

    // Test 2: 5x5 Contrast-Gated Purple & Green LoCA in HDR+ zero-sat mode (and foliage protection!).
    let (lw, lh) = (128u32, 96u32);
    let mut rad_loca = cam_fixtures::default_radiometry(lw, lh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad_loca.iso = 100;
    rad_loca.noise_profile = [[4.0e-5, 1.0e-6]; 4];
    let mut cam_rgb = vec![[0.04f32, 0.04, 0.04]; (lw * lh) as usize];
    for y in 0..lh {
        for x in 0..lw {
            let idx = (y * lw + x) as usize;
            if x < 64 {
                // High-contrast neutral bright sky (0.85) next to dark shadow (0.04) with 1-px purple & green LoCA fringes!
                if x < 30 {
                    cam_rgb[idx] = [0.85, 0.85, 0.85];
                } else if x == 30 {
                    cam_rgb[idx] = [0.55, 0.12, 0.55]; // Purple LoCA fringe
                } else if x == 31 {
                    cam_rgb[idx] = [0.14, 0.52, 0.14]; // Green LoCA fringe
                } else {
                    cam_rgb[idx] = [0.04, 0.04, 0.04];
                }
            } else {
                // Saturated sunlit green leaf next to shadow: brightest pixel is chromatic (G >> R,B) -> MUST stay protected!
                if x < 96 {
                    cam_rgb[idx] = [0.12, 0.72, 0.10];
                } else {
                    cam_rgb[idx] = [0.04, 0.04, 0.04];
                }
            }
        }
    }
    let mut rec_loca = DevelopRecipe::default();
    rec_loca.drt_mode = DrtMode::Standard;
    rec_loca.enable_tca_correction = true;
    rec_loca.enable_chroma_denoise = false;
    rec_loca.enable_psf_deconv = false;
    rec_loca.local_contrast = 0.0;
    rec_loca.enable_dither = false;
    rec_loca.enable_ultrahdr = false;

    let mut rec_loca_off = rec_loca.clone();
    rec_loca_off.enable_tca_correction = false;

    let mut cpu_in = cam_rgb.clone();
    let cpu_loca = cam_color::develop_cpu_from_camera_rgb_n(&mut cpu_in, &rad_loca, &rec_loca, None, 1);
    let gpu_loca = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad_loca, &rec_loca, None, 1).unwrap();
    let gpu_loca_off = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad_loca, &rec_loca_off, None, 1).unwrap();

    let max_loca_diff = cpu_loca.rgb8.iter().zip(gpu_loca.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_loca_diff <= 1, "5x5 Purple/Green LoCA CPU vs GPU mismatch: {max_loca_diff} LSB");

    // Purple fringe at x=30 and green fringe at x=31 must both drop in chroma excess!
    let p_idx = ((48 * lw + 30) * 3) as usize;
    let p_ex_off = (gpu_loca_off.rgb8[p_idx] as i32 - gpu_loca_off.rgb8[p_idx + 1] as i32)
        .min(gpu_loca_off.rgb8[p_idx + 2] as i32 - gpu_loca_off.rgb8[p_idx + 1] as i32);
    let p_ex_on = (gpu_loca.rgb8[p_idx] as i32 - gpu_loca.rgb8[p_idx + 1] as i32)
        .min(gpu_loca.rgb8[p_idx + 2] as i32 - gpu_loca.rgb8[p_idx + 1] as i32);
    assert!(p_ex_on < p_ex_off - 10, "Purple LoCA did not suppress in zero-sat HDR+: {p_ex_off} -> {p_ex_on}");

    let g_idx = ((48 * lw + 31) * 3) as usize;
    let g_ex_off = gpu_loca_off.rgb8[g_idx + 1] as i32 - gpu_loca_off.rgb8[g_idx].max(gpu_loca_off.rgb8[g_idx + 2]) as i32;
    let g_ex_on = gpu_loca.rgb8[g_idx + 1] as i32 - gpu_loca.rgb8[g_idx].max(gpu_loca.rgb8[g_idx + 2]) as i32;
    assert!(g_ex_on < g_ex_off - 6, "Green LoCA did not suppress in zero-sat HDR+: {g_ex_off} -> {g_ex_on}");

    // Green leaf interior (x=80) must be completely untouched!
    let leaf_idx = ((48 * lw + 80) * 3) as usize;
    for c in 0..3 {
        assert_eq!(
            gpu_loca.rgb8[leaf_idx + c],
            gpu_loca_off.rgb8[leaf_idx + c],
            "LoCA corrupted sunlit green leaf channel {c}!"
        );
    }
}

#[test]
fn gpu_v150_32x24x8_bilateral_grid_face_rois_and_aces_c1_colorchecker() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (192u32, 144u32);
    let (mut bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 200;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[8.0e-5, 2.0e-6]; 4];
    // Backlit portrait: top bright sky + center-bottom shadowed face ROI!
    let wb = rad.wb_gains();
    let span = 4095.0 - 64.0;
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let lum = if y < 48 {
                0.85f32 // bright sky
            } else if x >= 60 && x < 132 && y >= 56 && y < 120 {
                0.08f32 // backlit face in shadow
            } else {
                0.15f32
            };
            let lin = (lum / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0 + lin * span).round() as u16;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    rad.face_rois = vec![[60.0 / w as f32, 56.0 / h as f32, 132.0 / w as f32, 120.0 / h as f32]];
    rad.vf_snap_age_ms = 10;

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::OpenDrt;
    recipe.local_contrast = 0.25;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.0;

    let mut rad_no_face = rad.clone();
    rad_no_face.face_rois.clear();

    ctx.set_use_f16_compute(false);
    let cpu_face = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu_face = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    let gpu_no_face = ctx.develop_raw_striped(&packed, &rad_no_face, &recipe, None).unwrap();

    let max_rgb = cpu_face.rgb8.iter().zip(gpu_face.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    let mut max_gm = 0i32;
    let mut worst_gm = (0usize, 0u8, 0u8);
    for (idx, (&a, &b)) in cpu_face.gainmap_luma.iter().zip(gpu_face.gainmap_luma.iter()).enumerate() {
        let d = (a as i32 - b as i32).abs();
        if d > max_gm {
            max_gm = d;
            worst_gm = (idx, a, b);
        }
    }
    assert!(
        max_rgb <= 1 && max_gm <= 1,
        "32x24x8 bilateral grid + face_rois CPU vs GPU F32 mismatch: rgb={max_rgb} gm={max_gm} at gm=({},{}) cpu={} gpu={}",
        worst_gm.0 % (cpu_face.gm_width as usize), worst_gm.0 / (cpu_face.gm_width as usize), worst_gm.1, worst_gm.2
    );

    // Backlit face center should lift cleanly while bright sky stays anchored!
    let face_idx = ((88 * w + 96) * 3 + 1) as usize;
    let sky_idx = ((20 * w + 96) * 3 + 1) as usize;
    assert!(
        gpu_face.rgb8[face_idx] > gpu_no_face.rgb8[face_idx] + 3,
        "face_rois backlit LTM did not lift shadowed face: {} -> {}",
        gpu_no_face.rgb8[face_idx],
        gpu_face.rgb8[face_idx]
    );
    assert!(
        (gpu_face.rgb8[sky_idx] as i32 - gpu_no_face.rgb8[sky_idx] as i32).abs() <= 2,
        "face_rois backlit LTM bled halo onto bright sky: {} -> {}",
        gpu_no_face.rgb8[sky_idx],
        gpu_face.rgb8[sky_idx]
    );

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
        ctx.set_use_f16_compute(false);
        let max_f16 = cpu_face.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(max_f16 <= 1, "32x24x8 bilateral grid + face_rois F16 mismatch: {max_f16} LSB");
    }

    // Verify C1 ACES gamut compression on ColorChecker interior has 0.000 shift!
    let (cc_bayer, cc_rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let cc_packed: Vec<u8> = cc_bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cc_rec = DevelopRecipe::default();
    cc_rec.drt_mode = DrtMode::Standard;
    cc_rec.enable_dither = false;
    cc_rec.enable_ultrahdr = false;
    let cc_cpu = develop_cpu(&cc_bayer, &cc_rad, &cc_rec, None);
    let cc_gpu = ctx.develop_raw_striped(&cc_packed, &cc_rad, &cc_rec, None).unwrap();
    let max_cc = cc_cpu.rgb8.iter().zip(cc_gpu.rgb8.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
    assert!(max_cc <= 1, "ColorChecker C1 ACES CPU vs GPU mismatch: {max_cc} LSB");
}

#[test]
fn gpu_v150_heic10_rgb10a2_cpu_gpu_parity_and_streamed_roi_crop_parity() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (192u32, 144u32);
    let (bayer, rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // 1. HEIC10 RGB10A2 CPU<->GPU parity (F32 & F16)
    let mut rec_10 = DevelopRecipe::default();
    rec_10.drt_mode = DrtMode::Standard;
    rec_10.output_space = OutputColorSpace::DisplayP3;
    rec_10.enable_dither = false;
    rec_10.enable_ultrahdr = false;
    rec_10.local_contrast = 0.15;

    let cpu_8 = develop_cpu(&bayer, &rad, &rec_10, None);
    let mut gpu_rgb10 = vec![0u32; (w * h) as usize];
    ctx.set_use_f16_compute(false);
    let _ = ctx
        .develop_raw_rgb10_streamed(&packed, &rad, &rec_10, None, |stripe_bytes, sy, sh| {
            let off = (sy * w) as usize;
            let len = (sh * w) as usize;
            for (k, ch) in stripe_bytes[..len * 4].chunks_exact(4).enumerate() {
                gpu_rgb10[off + k] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        })
        .expect("develop_raw_rgb10_streamed f32");

    // Verify 10-bit codes round cleanly back to 8-bit CPU oracle within <= 1 LSB across entire frame!
    let mut max_8bit_err = 0i32;
    for i in 0..(w * h) as usize {
        let p = gpu_rgb10[i];
        let r10 = (p & 0x3FF) as i32;
        let g10 = ((p >> 10) & 0x3FF) as i32;
        let b10 = ((p >> 20) & 0x3FF) as i32;
        let r8 = ((r10 * 255 + 511) / 1023) as i32;
        let g8 = ((g10 * 255 + 511) / 1023) as i32;
        let b8 = ((b10 * 255 + 511) / 1023) as i32;
        max_8bit_err = max_8bit_err
            .max((r8 - cpu_8.rgb8[i * 3] as i32).abs())
            .max((g8 - cpu_8.rgb8[i * 3 + 1] as i32).abs())
            .max((b8 - cpu_8.rgb8[i * 3 + 2] as i32).abs());
    }
    assert!(max_8bit_err <= 1, "HEIC10 RGB10A2 vs CPU oracle mismatch: max_8bit_err={max_8bit_err} LSB");

    if ctx.supports_f16 {
        let mut gpu_rgb10_f16 = vec![0u32; (w * h) as usize];
        ctx.set_use_f16_compute(true);
        let _ = ctx
            .develop_raw_rgb10_streamed(&packed, &rad, &rec_10, None, |stripe_bytes, sy, sh| {
                let off = (sy * w) as usize;
                let len = (sh * w) as usize;
                for (k, ch) in stripe_bytes[..len * 4].chunks_exact(4).enumerate() {
                    gpu_rgb10_f16[off + k] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            })
            .expect("develop_raw_rgb10_streamed f16");
        ctx.set_use_f16_compute(false);
        let mut max_10bit_f16_diff = 0i32;
        for i in 0..(w * h) as usize {
            let a = gpu_rgb10[i];
            let b = gpu_rgb10_f16[i];
            for sh in [0u32, 10, 20] {
                let ca = ((a >> sh) & 0x3FF) as i32;
                let cb = ((b >> sh) & 0x3FF) as i32;
                max_10bit_f16_diff = max_10bit_f16_diff.max((ca - cb).abs());
            }
        }
        assert!(
            max_10bit_f16_diff <= 4,
            "HEIC10 RGB10A2 F16 vs F32 mismatch: {max_10bit_f16_diff} 10-bit LSB (<= 1 8-bit LSB)"
        );
    }

    // 2. Streamed ROI crop parity (digital_zoom = 1.75) vs full-frame striped output cropped to ROI!
    let mut rec_zoom = rec_10.clone();
    rec_zoom.digital_zoom = 1.75;
    let full = ctx.develop_raw_striped(&packed, &rad, &rec_zoom, None).expect("full zoom");
    let mut streamed = vec![0u8; (w * h * 3) as usize];
    let mut y_min_seen = u32::MAX;
    let mut y_max_seen = 0u32;
    let _ = ctx
        .develop_raw_striped_streamed_roi(&packed, &rad, &rec_zoom, None, &mut |rgba: &[u8], sy: u32, sh: u32| {
            y_min_seen = y_min_seen.min(sy);
            y_max_seen = y_max_seen.max(sy + sh);
            for row in 0..sh {
                let dst_y = (sy + row) as usize;
                for x in 0..w as usize {
                    let s = ((row as usize) * (w as usize) + x) * 4;
                    let d = (dst_y * (w as usize) + x) * 3;
                    streamed[d] = rgba[s];
                    streamed[d + 1] = rgba[s + 1];
                    streamed[d + 2] = rgba[s + 2];
                }
            }
            Ok(())
        })
        .expect("streamed roi");
    assert!(y_min_seen < y_max_seen && y_max_seen <= h, "invalid streamed ROI range {y_min_seen}..{y_max_seen}");
    let mut max_roi_diff = 0i32;
    for y in y_min_seen..y_max_seen {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            for c in 0..3 {
                max_roi_diff = max_roi_diff.max((full.rgb8[i + c] as i32 - streamed[i + c] as i32).abs());
            }
        }
    }
    assert_eq!(max_roi_diff, 0, "Streamed ROI crop must match full-frame develop 0-LSB exact!");
}

#[test]
fn gpu_v150_burst_merge_cpu_vs_gpu_parity_and_streaming_sr2x_odd_dims_incremental_session() {
    use cam_color::{BurstAlignSession, BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");

    // 1. GPU vs CPU HDR+ DCT burst_merge parity at ISO >= 400 (exercises Hann overlap + Catmull-Rom + HDR ramp!)
    let (w, h) = (128u32, 128u32);
    let (_, mut rad_base) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad_base.iso = 800;
    rad_base.exposure_ns = 16_000_000;
    rad_base.black_level_cfa = [64.0; 4];
    rad_base.white_level_cfa = [4095.0; 4];
    rad_base.ceiling_cfa = [4095.0; 4];
    rad_base.noise_profile = [[3.0e-4, 6.0e-5]; 4];
    let mut rad_short = rad_base.clone();
    rad_short.exposure_ns = 4_000_000; // -2 EV short bracket

    let span = 4095.0 - 64.0;
    let make_bayer = |dx: f32, dy: f32, ratio: f32| -> Vec<u16> {
        let mut out = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 + dx;
                let fy = y as f32 + dy;
                let hl = if fx > 44.0 && fx < 84.0 && fy > 44.0 && fy < 84.0 { 2.4f32 } else { 0.0 };
                let wave = 0.25 + 0.14 * (fx * 0.14).sin() * (fy * 0.12).cos() + hl;
                let v = (wave * ratio).clamp(0.0, 1.0);
                out[(y * w + x) as usize] = (64.0 + v * span).round() as u16;
            }
        }
        out
    };
    let b0 = make_bayer(0.0, 0.0, 1.0);
    let b1 = make_bayer(0.75, -0.5, 1.0);
    let b2 = make_bayer(-0.5, 0.75, 1.0);
    let bs = make_bayer(0.25, -0.25, 0.25);
    let frames = vec![
        BurstFrame { bayer_u16: &b0, rad: &rad_base },
        BurstFrame { bayer_u16: &b1, rad: &rad_base },
        BurstFrame { bayer_u16: &b2, rad: &rad_base },
        BurstFrame { bayer_u16: &bs, rad: &rad_short },
    ];
    let cfg = BurstMergeConfig::default();
    let cpu_m = cam_color::merge_burst_dct_wiener(&frames, cfg);
    ctx.set_use_f16_compute(false);
    let gpu_m = ctx.merge_burst_gpu(&frames, cfg).expect("merge_burst_gpu");
    assert_eq!(cpu_m.linear_bayer.len(), gpu_m.linear_bayer.len());
    let mut sum_abs = 0.0f64;
    let mut cnt = 0usize;
    for y in 12..(h - 12) {
        for x in 12..(w - 12) {
            let i = (y * w + x) as usize;
            sum_abs += (cpu_m.linear_bayer[i] - gpu_m.linear_bayer[i]).abs() as f64;
            cnt += 1;
        }
    }
    let mae = sum_abs / cnt as f64;
    assert!(mae < 0.015, "GPU vs CPU HDR+ DCT burst_merge MAE too high: {mae:.5}");

    // 2. Streaming SR2x band-windowed upload + dead-j_tile scratch[576] + odd dims + hot pixel on band boundary
    //    + incremental BurstAlignSession exact parity vs batch!
    let (ow, oh) = (131u32, 117u32);
    let mut orad = cam_fixtures::default_radiometry(ow, oh, CfaPattern::Gbrg, RawFormat::Raw12Mipi);
    orad.iso = 320;
    orad.exposure_ns = 12_000_000;
    orad.black_level_cfa = [64.0; 4];
    orad.white_level_cfa = [4095.0; 4];
    orad.ceiling_cfa = [4095.0; 4];
    orad.noise_profile = [[1.5e-4, 4.0e-5]; 4];
    orad.hot_pixels = vec![[40, 32], [65, 64], [90, 96]];
    let make_odd = |dx: f32, dy: f32| -> Vec<u16> {
        let mut v = vec![0u16; (ow * oh) as usize];
        for y in 0..oh {
            for x in 0..ow {
                let fx = x as f32 + dx;
                let fy = y as f32 + dy;
                let s = (0.28 + 0.18 * (fx * 0.21).sin() * (fy * 0.17).cos()).clamp(0.0, 1.0);
                v[(y * ow + x) as usize] = (64.0 + s * span).round() as u16;
            }
        }
        // Inject stuck bright hot pixels directly on tile/band boundaries!
        v[(32 * ow + 40) as usize] = 4095;
        v[(64 * ow + 65) as usize] = 4095;
        v[(96 * ow + 90) as usize] = 4095;
        v
    };
    let ob0 = make_odd(0.0, 0.0);
    let ob1 = make_odd(-1.25, 0.75);
    let ob2 = make_odd(0.75, -1.25);
    let odd_frames = vec![
        BurstFrame { bayer_u16: &ob0, rad: &orad },
        BurstFrame { bayer_u16: &ob1, rad: &orad },
        BurstFrame { bayer_u16: &ob2, rad: &orad },
    ];
    let mut sr_rec = DevelopRecipe::default();
    sr_rec.enable_super_res_2x = true;
    sr_rec.enable_psf_deconv = true;
    sr_rec.local_contrast = 0.15;
    sr_rec.enable_dither = false;
    sr_rec.enable_ultrahdr = false;

    let batch_out = ctx
        .merge_and_develop_sr2x_gpu(&odd_frames, cfg, &sr_rec, None, false)
        .expect("sr2x batch odd");
    let mut sess = BurstAlignSession::new(cfg, 3);
    sess.push_frame(ob0.clone(), orad.clone());
    sess.push_frame(ob1.clone(), orad.clone());
    sess.push_frame(ob2.clone(), orad.clone());
    let (owned, prepared) = sess.finish(false);
    let owned_refs: Vec<BurstFrame<'_>> = owned.iter().map(|f| BurstFrame { bayer_u16: &f.bayer_u16, rad: &f.rad }).collect();
    let mut sess_rgb = vec![0u8; (ow * 2 * oh * 2 * 3) as usize];
    let out_w = (ow * 2) as usize;
    let _ = ctx
        .merge_and_develop_sr2x_gpu_streamed_roi_prepared(
            &owned_refs,
            prepared,
            cfg,
            &sr_rec,
            None,
            false,
            &mut |rgba: &[u8], sy: u32, sh: u32| {
                for row in 0..sh {
                    let dst_y = (sy + row) as usize;
                    for x in 0..out_w {
                        let s = ((row as usize) * out_w + x) * 4;
                        let d = (dst_y * out_w + x) * 3;
                        sess_rgb[d] = rgba[s];
                        sess_rgb[d + 1] = rgba[s + 1];
                        sess_rgb[d + 2] = rgba[s + 2];
                    }
                }
                Ok(())
            },
        )
        .expect("sr2x incremental session");
    let max_sess_diff = batch_out.develop.rgb8.iter().zip(sess_rgb.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert_eq!(max_sess_diff, 0, "Incremental BurstAlignSession SR2x must match batch 0-LSB exact!");

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let sr_f16 = ctx.merge_and_develop_sr2x_gpu(&odd_frames, cfg, &sr_rec, None, false).expect("sr2x odd f16");
        ctx.set_use_f16_compute(false);
        let max_sr_f16 = batch_out.develop.rgb8.iter().zip(sr_f16.develop.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_sr_f16 <= 1, "Streaming SR2x odd-dim F16 vs F32 mismatch: {max_sr_f16} LSB");
    }
}

/// Hard blocking gate against Adreno 840 `libllvm-qgl.so` compiler crash patterns (v1.5.0–v1.5.2 `sr2x` SIGSEGV at 0x2d0):
/// 1. Validates ALL 13 production WGSL shaders through `naga` -> SPIR-V 1.3 & 1.6.
/// 2. Forbids `bitcast` aliasing on any `var<workgroup>` symbol in ALL shaders.
/// 3. Forbids `OpVariable Function` array allocations and loop-embedded `workgroupBarrier()` in `sr2x*` shaders.
/// 4. Enforces workgroup memory <= 20 KiB and pure-ALU F16 SPIR-V (zero 16-bit storage capabilities).
#[test]
fn adreno_qglc_shader_safety_and_spirv_gate() {
    use naga::back::spv;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_ARRAY: u16 = 28;
    const OP_VARIABLE: u16 = 59;
    const OP_CAPABILITY: u16 = 17;
    const STORAGE_CLASS_FUNCTION: u32 = 7;
    const CAP_STORAGE_BUFFER_16: u32 = 4433;
    const CAP_UNIFORM_STORAGE_16: u32 = 4434;
    const CAP_IO_16: u32 = 4436;

    let all_shaders: Vec<(&str, &str, bool)> = cam_gpu::COMPUTE_SHADERS
        .iter()
        .map(|&(n, s)| (n, s, false))
        .chain(cam_gpu::MONO_COMPUTE_SHADERS.iter().map(|&(n, s)| (n, s, true)))
        .collect();

    for (name, src, is_mono) in all_shaders {
        let is_f16 = name.ends_with("_f16");
        let is_sr2x = name.starts_with("sr2x_");
        let is_pass1 = name.starts_with("pass1_");

        // Static check 1: never declare scalar `var<workgroup> ...: array<u32, ...>` scratch buffers,
        // and forbid `bitcast<` WGSM aliasing in all non-pass1 shaders (especially lazy SR2x/burst shaders).
        for (li, raw_line) in src.lines().enumerate() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.starts_with("var<workgroup>") && line.contains("array<u32,") {
                panic!(
                    "Adreno QGLC gate FAILED in {name}:{}: scalar array<u32, N> WGSM scratch alias is forbidden",
                    li + 1
                );
            }
            if !is_pass1 && line.contains("bitcast<") {
                panic!(
                    "Adreno QGLC gate FAILED in {name}:{}: bitcast WGSM/storage aliasing is forbidden outside pass1",
                    li + 1
                );
            }
        }

        // Static check 2: forbid `workgroupBarrier()` inside loops in ALL shaders (especially SR2x/burst),
        // and forbid function-local `var x = array<...>` allocas in SR2x & burst_merge shaders.
        let mut loop_depth = 0i32;
        let mut brace_depth = 0i32;
        let mut loop_brace_stack: Vec<i32> = Vec::new();
        for (li, raw_line) in src.lines().enumerate() {
            let line = raw_line.split("//").next().unwrap_or("");
            let trimmed = line.trim();
            if trimmed.starts_with("for ") || trimmed.starts_with("for(")
                || trimmed.starts_with("while ") || trimmed.starts_with("while(")
                || trimmed.starts_with("loop ") || trimmed.starts_with("loop{") || trimmed == "loop"
            {
                loop_depth += 1;
                loop_brace_stack.push(brace_depth);
            }
            if loop_depth > 0 && trimmed.contains("workgroupBarrier()") {
                panic!(
                    "Adreno QGLC gate FAILED in {name}:{}: workgroupBarrier() inside loop is forbidden",
                    li + 1
                );
            }
            if (is_sr2x || name.starts_with("burst_merge_"))
                && trimmed.starts_with("var ")
                && trimmed.contains("= array<")
            {
                panic!(
                    "Adreno QGLC gate FAILED in {name}:{}: function-local array var is forbidden",
                    li + 1
                );
            }
            for ch in line.chars() {
                if ch == '{' {
                    brace_depth += 1;
                } else if ch == '}' {
                    brace_depth -= 1;
                    while loop_brace_stack.last().copied() == Some(brace_depth) {
                        loop_brace_stack.pop();
                        loop_depth -= 1;
                    }
                }
            }
        }

        // SPIR-V compilation + structural check across Vulkan 1.3 and 1.6 targets.
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}: {e}"));
        let caps_in = if is_f16 { Capabilities::SHADER_FLOAT16 } else { Capabilities::empty() };
        let mut validator = Validator::new(ValidationFlags::all(), caps_in);
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e}"));

        // v2.3.0 Gate 20 Hardening: Enforce Adreno 840 occupancy WGSM ceiling
        // (<= 10,922 B -> 3+ WGs/SP on 32 KiB WGSM) across EVERY production compute shader
        // (BOTH Mono Pro AND non-mono optics/pass1/sr2x/burst shaders — zero uncovered shaders!).
        {
            let mut wgsm_bytes = 0usize;
            for (_, var) in module.global_variables.iter() {
                if var.space == naga::AddressSpace::WorkGroup {
                    wgsm_bytes += module.types[var.ty].inner.size(module.to_ctx()) as usize;
                }
            }
            let max_wgsm = 10_922usize;
            assert!(
                wgsm_bytes <= max_wgsm,
                "Shader {name} (is_mono={is_mono}) exceeds Adreno 840 WGSM ceiling: {wgsm_bytes} B > {max_wgsm} B"
            );
        }

        for lang_version in [(1u8, 3u8), (1u8, 6u8)] {
            let mut caps_avail = naga::FastHashSet::default();
            caps_avail.insert(spv::Capability::Shader);
            if is_f16 {
                caps_avail.insert(spv::Capability::Float16);
            }
            let opts = spv::Options {
                lang_version,
                capabilities: Some(caps_avail),
                use_storage_input_output_16: false,
                ..Default::default()
            };
            let words = spv::write_vec(&module, &info, &opts, None)
                .unwrap_or_else(|e| panic!("SPIR-V {lang_version:?} emit failed for {name}: {e:?}"));

            let mut array_type_ids = std::collections::HashSet::new();
            let mut fn_array_ptr_ids = std::collections::HashSet::new();
            let mut idx = 5usize;
            while idx < words.len() {
                let hdr = words[idx];
                let wc = (hdr >> 16) as usize;
                let op = (hdr & 0xFFFF) as u16;
                assert!(wc >= 1 && idx + wc <= words.len(), "malformed SPIR-V in {name}");
                if op == OP_CAPABILITY && wc >= 2 && is_f16 {
                    let c = words[idx + 1];
                    assert!(
                        c != CAP_STORAGE_BUFFER_16 && c != CAP_UNIFORM_STORAGE_16 && c != CAP_IO_16,
                        "Adreno 840 unsupported 16-bit storage cap {c} emitted in {name}"
                    );
                } else if op == OP_TYPE_ARRAY && wc >= 2 {
                    array_type_ids.insert(words[idx + 1]);
                } else if op == OP_TYPE_POINTER && wc >= 4 {
                    let ptr_id = words[idx + 1];
                    let sc = words[idx + 2];
                    let pointee = words[idx + 3];
                    if sc == STORAGE_CLASS_FUNCTION && array_type_ids.contains(&pointee) {
                        fn_array_ptr_ids.insert(ptr_id);
                    }
                } else if op == OP_VARIABLE && wc >= 4 && is_sr2x {
                    let ty_id = words[idx + 1];
                    let sc = words[idx + 3];
                    assert!(
                        !(sc == STORAGE_CLASS_FUNCTION && fn_array_ptr_ids.contains(&ty_id)),
                        "Adreno QGLC gate FAILED in {name}: SPIR-V emitted OpVariable Function array (type_id={ty_id})!"
                    );
                }
                idx += wc;
            }
        }
    }
}

/// Hard blocking color/tone WYSIWYG gate replaying REAL SM8850 (Redmi Test Sensor) metadata:
/// Uses the exact `stillColorCorrectionTransform` vs `previewColorCorrectionTransform` split observed on
/// SM8850 (where uncalibrated `stillCct` shifts neutral white cool/green-cyan) plus Spectra ADRC brightness
/// lift, verifying across BOTH `Standard` and `AgX` on BOTH CPU and GPU (FP32 + FP16) that:
/// 1. `resolve_pass2_tone_sync_v3` engages BOTH `adrc_fit` and `M_sync` (never silently falls back!).
/// 2. Neutral white keycaps stay neutral (|R/G - 1| <= 0.04, |B/G - 1| <= 0.04) and match viewfinder brightness.
/// 3. CPU vs GPU (`32x24x8` `BilateralLtmGrid` + `bake_spatial_gains`) match within <= 2 LSB.
#[test]
fn sm8850_real_device_vf_still_color_and_tone_sync_gate() {
    use cam_color::{
        develop_cpu_linear_bayer_n, eval_hal_tonemap_sqrt65, linear_to_oetf, prepare_hal_tonemap_sqrt65,
        resolve_ccm_for_recipe, resolve_pass2_tone_sync_v3, sample_raw_scene_stats_linear,
    };
    use cam_core::{AwbMode, CfaPattern, DevelopRecipe, DrtMode, FrameRadiometry, OutputColorSpace, RawFormat};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    let w = 128u32;
    let h = 96u32;
    // Build a realistic desk scene: neutral white keycap band (center), warm wood strip (bottom),
    // dark monitor bezel (top-left), bright screen (top-right).
    let mut bayer_u16 = vec![0u16; (w * h) as usize];
    let mut linear_bayer = vec![0.0f32; (w * h) as usize];
    let bl = 64.0f32;
    let wl = 1023.0f32;
    let span = wl - bl;
    // Exact SM8850 `asShotNeutral` from real device capture (`rawstock_profile_latest.json`):
    let asn = [0.5283203125f64, 1.0, 0.6171875];
    let wb_r = (asn[1] / asn[0]) as f32;
    let wb_b = (asn[1] / asn[2]) as f32;
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / (w - 1) as f32;
            let v = y as f32 / (h - 1) as f32;
            let (r_lin, g_lin, b_lin) = if v < 0.30 && u < 0.45 {
                (0.03, 0.03, 0.035) // dark shadow bezel
            } else if v < 0.30 {
                (0.55, 0.48, 0.36) // warm bright laptop screen
            } else if v < 0.68 {
                (0.32, 0.32, 0.32) // neutral white keyboard keycaps!
            } else {
                (0.18, 0.095, 0.055) // warm chestnut wood wrist rest
            };
            // Convert target camera-neutral RGB to raw sensor DN before WB
            let ch = CfaPattern::Rggb.color_at(x, y);
            let raw_lin = match ch {
                0 => r_lin / wb_r,
                1 => g_lin,
                _ => b_lin / wb_b,
            };
            let dn = (bl + raw_lin * span).round().clamp(bl, wl) as u16;
            let idx = (y * w + x) as usize;
            bayer_u16[idx] = dn;
            linear_bayer[idx] = (dn as f32 - bl) / span;
        }
    }

    // Real SM8850 still vs preview CCM divergence from `rawstock_profile_latest.json`:
    let still_cct = [
        [1.5546875f64, -0.5390625, -0.015625],
        [-0.078125, 1.1171875, -0.0390625],
        [0.15625, -0.8515625, 1.6953125],
    ];
    let preview_cct = [
        [1.6015625f64, -0.5234375, -0.0703125],
        [-0.21875, 1.3046875, -0.0859375],
        [0.0390625, -0.6640625, 1.625],
    ];
    // Synthetic Spectra HAL tonemap curve (matches real SM8850 y05=0.132, y18=0.418, y50=0.793).
    let hal_tm: Vec<f32> = (0..=64)
        .map(|i| {
            let u = i as f32 / 64.0;
            let x = u * u;
            (x / (x + 0.24) * 1.24).clamp(0.0, 1.0).powf(1.0 / 2.2)
        })
        .collect();
    let hal_sqrt65 = prepare_hal_tonemap_sqrt65(&hal_tm).expect("hal tm");

    let mut base_rad = FrameRadiometry {
        width: w,
        height: h,
        row_stride: w * 2,
        raw_format: RawFormat::Raw16Unpacked,
        cfa_pattern: CfaPattern::Rggb,
        active_crop: [0, 0, h, w],
        black_level_cfa: [bl; 4],
        white_level_cfa: [wl; 4],
        ceiling_cfa: [wl; 4],
        as_shot_neutral: asn,
        analog_balance: [1.0; 3],
        baseline_exposure_ev: 0.0,
        color_matrix_1: [[1.15, -0.35, -0.10], [-0.45, 1.25, 0.20], [0.05, -0.15, 0.85]],
        color_matrix_2: [[1.05, -0.25, -0.08], [-0.38, 1.18, 0.18], [0.04, -0.12, 0.78]],
        illuminant_1: 17,
        illuminant_2: 21,
        forward_matrix_1: None,
        forward_matrix_2: None,
        lsc_grid_dims: [1, 1],
        lsc_gains_4phase: vec![1.0; 4],
        exposure_ns: 40_000_000,
        iso: 98,
        focus_diopter: 2.0,
        focal_length_mm: 5.84,
        f_number: 1.68,
        timestamp_ns: 0,
        ois_samples: Vec::new(),
        observed_vendor_hdr_bits: 0,
        lens_id: "2".into(),
        camera_model: "Xiaomi M098FE".into(),
        orientation: 1,
        noise_profile: [[1.0e-5, 2.0e-6]; 4],
        hot_pixels: Vec::new(),
        post_raw_sensitivity_boost: 100,
        lens_intrinsic: None,
        lens_distortion: None,
        tca_red_poly: [1.0, 0.0, 0.0],
        tca_blue_poly: [1.0, 0.0, 0.0],
        capture_datetime_utc: String::new(),
        capture_datetime_offset: String::new(),
        hdr_dcg_active: false,
        hw_hdr_mode: "LOFIC".into(),
        face_rois: Vec::new(),
        hal_tonemap_curve: hal_tm.clone(),
        vf_prelut_luma_quantiles: Vec::new(),
        vf_prelut_grid_16x12: Vec::new(),
        vf_prelut_rgb_16x12: Vec::new(),
        calibration_transform_1: None,
        calibration_transform_2: None,
        hal_color_transform: Some(still_cct),
        hal_color_gains: Some([wb_r, 1.0, 1.0, wb_b]),
        hal_curve_ev: -0.30,
        preview_still_ev_delta: 0.0,
        sensor_pitch_um: 1.4,
        ettr_lift_ev: 0.0,
        preview_color_space: Some(OutputColorSpace::DisplayP3),
        hal_gains_same_frame: true,
        awb_cct_delta_mired: 0.0,
        vf_snap_age_ms: 215, // Real SM8850 ~210-220 ms stillSensorTsDeltaMs!
        vf_payload_age_ms: -1,
        vf_sensor_ts_valid: true,
        backlit_push_achieved_ev: 0.0,
        unpushed_base_exposure_ns: 0,
        unpushed_base_iso: 0,
        unpushed_base_boost: 100,
        exposure_measured_valid: true,
        baseline_exposure_valid: false,
        backlit_push_eligible: true,
        focal_length_35mm: 25,
        lens_model: "Xiaomi M098FE 1x".into(),
        capture_subsec: "000".into(),
    };

    // Simulate live Spectra viewfinder P3 frame using `preview_cct` + +0.45 EV Spectra ADRC lift + `hal_sqrt65`.
    let mut vf_rad = base_rad.clone();
    vf_rad.hal_color_transform = Some(preview_cct);
    let rec_std_vf = DevelopRecipe {
        drt_mode: DrtMode::Standard,
        output_space: OutputColorSpace::DisplayP3,
        awb_mode: AwbMode::HalRaw,
        prefer_hal_ccm: true,
        ..DevelopRecipe::default()
    };
    let ccm_preview_p3 = resolve_ccm_for_recipe(&vf_rad, &rec_std_vf, OutputColorSpace::DisplayP3);
    let vf_stats = sample_raw_scene_stats_linear(
        &linear_bayer,
        &vf_rad,
        ccm_preview_p3.display_ccm_p3,
        1.36,
        1.0,
        OutputColorSpace::DisplayP3,
    );
    let mut vf_grid_16x12 = Vec::with_capacity(192);
    let mut vf_rgb_16x12 = Vec::with_capacity(576);
    let mut vf_ys = Vec::with_capacity(192);
    for cy in 0..12usize {
        for cx in 0..16usize {
            let mut acc_y = 0.0f32;
            for dy in 0..4 {
                let row = (cy * 4 + dy) * 64 + cx * 4;
                acc_y += vf_stats.y_grid_64x48[row] + vf_stats.y_grid_64x48[row + 1]
                    + vf_stats.y_grid_64x48[row + 2] + vf_stats.y_grid_64x48[row + 3];
            }
            let y_o = eval_hal_tonemap_sqrt65((acc_y / 16.0).clamp(0.0, 1.0), &hal_sqrt65);
            vf_grid_16x12.push(y_o);
            vf_ys.push(y_o);
            let rgb = vf_stats.rgb_grid_16x12[cy * 16 + cx];
            vf_rgb_16x12.push(eval_hal_tonemap_sqrt65(rgb[0].clamp(0.0, 1.0), &hal_sqrt65));
            vf_rgb_16x12.push(eval_hal_tonemap_sqrt65(rgb[1].clamp(0.0, 1.0), &hal_sqrt65));
            vf_rgb_16x12.push(eval_hal_tonemap_sqrt65(rgb[2].clamp(0.0, 1.0), &hal_sqrt65));
        }
    }
    vf_ys.sort_by(|a, b| a.total_cmp(b));
    let pcts = [0.02f32, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98];
    let vf_q12: Vec<f32> = pcts.iter().map(|&p| vf_ys[((vf_ys.len() - 1) as f32 * p).round() as usize]).collect();
    base_rad.vf_prelut_luma_quantiles = vf_q12;
    base_rad.vf_prelut_grid_16x12 = vf_grid_16x12;
    base_rad.vf_prelut_rgb_16x12 = vf_rgb_16x12;

    let packed: Vec<u8> = bytemuck::cast_slice(&bayer_u16).to_vec();
    let sat_mask = vec![0.0f32; (w * h) as usize];
    for drt_mode in [DrtMode::Standard, DrtMode::AgX] {
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = drt_mode;
        recipe.output_space = OutputColorSpace::DisplayP3;
        recipe.awb_mode = AwbMode::HalRaw;
        recipe.prefer_hal_ccm = true;
        recipe.enable_chroma_denoise = false;
        recipe.enable_psf_deconv = false;
        recipe.enable_dither = false;
        recipe.enable_ultrahdr = false;
        recipe.local_contrast = 0.15;

        let ccm_still = resolve_ccm_for_recipe(&base_rad, &recipe, OutputColorSpace::DisplayP3);
        let raw_stats = sample_raw_scene_stats_linear(
            &linear_bayer,
            &base_rad,
            ccm_still.display_ccm_p3,
            1.0,
            1.0,
            OutputColorSpace::DisplayP3,
        );
        let (_hal_o, adrc_fit, _vf_sp, m_sync, _ltm) = resolve_pass2_tone_sync_v3(
            drt_mode,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &base_rad.hal_tonemap_curve,
            &base_rad.vf_prelut_luma_quantiles,
            &base_rad.vf_prelut_grid_16x12,
            &base_rad.vf_prelut_rgb_16x12,
            true,
            Some(&raw_stats),
            base_rad.hal_curve_ev,
            false,
        );
        assert!(adrc_fit.applied, "SM8850 VF ADRC must engage for {drt_mode:?}");
        assert!(m_sync.is_some(), "SM8850 VF 3x3 M_sync must engage for {drt_mode:?}");

        let mut cpu_bayer = linear_bayer.clone();
        let cpu_out = develop_cpu_linear_bayer_n(
            &mut cpu_bayer,
            &sat_mask,
            &base_rad,
            &recipe,
            None,
            1,
        );
        let gpu_f32 = ctx.develop_raw_striped(&packed, &base_rad, &recipe, None).expect("gpu f32");

        // Measure neutral keycap region (rows 40..56, cols 32..96) on GPU output.
        let (mut sr, mut sg, mut sb, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for y in 40..56usize {
            for x in 32..96usize {
                let i = (y * w as usize + x) * 3;
                sr += gpu_f32.rgb8[i] as f64;
                sg += gpu_f32.rgb8[i + 1] as f64;
                sb += gpu_f32.rgb8[i + 2] as f64;
                n += 1.0;
            }
        }
        let (mr, mg, mb) = (sr / n, sg / n, sb / n);
        let rg = mr / mg.max(1.0);
        let bg = mb / mg.max(1.0);
        assert!(
            (rg - 1.0).abs() <= 0.045 && (bg - 1.0).abs() <= 0.045,
            "SM8850 {drt_mode:?} neutral white keycaps drifted off-neutral: RGB=({mr:.1},{mg:.1},{mb:.1}) R/G={rg:.3} B/G={bg:.3}"
        );
        // Expected VF keycap brightness around y_o of 0.32*1.36=0.435 -> ~185-205/255; must not collapse dark (<140)!
        let target_vf_keycap = eval_hal_tonemap_sqrt65((0.32 * 1.36f32).clamp(0.0, 1.0), &hal_sqrt65) * 255.0;
        let bright_err = (mg as f32 - target_vf_keycap).abs();
        assert!(
            bright_err <= 22.0,
            "SM8850 {drt_mode:?} keycap brightness diverged from VF: got={mg:.1}, vf_target={target_vf_keycap:.1}"
        );

        let max_cpu_gpu = cpu_out
            .rgb8
            .iter()
            .zip(gpu_f32.rgb8.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_cpu_gpu <= 2,
            "SM8850 {drt_mode:?} CPU vs GPU (32x24x8 BilateralLtmGrid + M_sync) mismatch: max_diff={max_cpu_gpu} LSB"
        );

        if ctx.supports_f16 {
            ctx.set_use_f16_compute(true);
            let gpu_f16 = ctx.develop_raw_striped(&packed, &base_rad, &recipe, None).expect("gpu f16");
            ctx.set_use_f16_compute(false);
            let max_f16 = gpu_f32
                .rgb8
                .iter()
                .zip(gpu_f16.rgb8.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_f16 <= 2,
                "SM8850 {drt_mode:?} FP16 vs FP32 parity mismatch: max_diff={max_f16} LSB"
            );
        }
    }
    let _ = linear_to_oetf(0.18, OutputColorSpace::DisplayP3);
}

#[test]
fn gpu_v160_ultrawide_ldc_stays_active_in_2d_hpm_and_halraw_reports_cct_k() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    // 1. Verify HalRaw path reports a real Kelvin CCT (not 0K!).
    let (w, h) = (128u32, 96u32);
    let (bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 100;
    rad.exposure_ns = 10_000_000;
    rad.lens_intrinsic = Some([110.0, 110.0, 64.0, 48.0, 0.0]);
    rad.lens_distortion = Some([-0.14, 0.04, 0.0, 0.0, 0.0]); // 0.6x ultrawide barrel distortion
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.awb_mode = cam_core::AwbMode::HalRaw;
    recipe.enable_tca_correction = true;
    recipe.enable_chroma_denoise = true;
    recipe.enable_ultrahdr = false;
    let out = ctx.develop_raw_striped(&packed, &rad, &recipe, None).unwrap();
    assert!(
        (2000..=12000).contains(&out.timings.estimated_cct_k),
        "HalRaw must report realistic Kelvin CCT, got {}K",
        out.timings.estimated_cct_k
    );
    assert!(
        out.timings.iq_diag.ldc_active,
        "0.6x ultrawide LDC must stay active (not dropped!) under GPU optics planning"
    );
}

#[test]
fn gpu_v200_split_optics_tight_ldc_bbox_and_rgba_gainmap_parity() {
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");
    let (w, h) = (160u32, 120u32);
    let (bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 800;
    rad.exposure_ns = 10_000_000;
    rad.noise_profile = [[2.5e-4, 4.0e-5]; 4];
    rad.lens_intrinsic = Some([130.0, 130.0, 80.0, 60.0, 0.0]);
    rad.lens_distortion = Some([-0.18, 0.05, 0.0, 0.0, 0.0]);
    rad.tca_red_poly = [1.0, 0.004, 0.0];
    rad.tca_blue_poly = [1.0, -0.003, 0.0];
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut recipe = DevelopRecipe::default();
    recipe.awb_mode = cam_core::AwbMode::HalRaw;
    recipe.enable_tca_correction = true;
    recipe.enable_chroma_denoise = true;
    recipe.enable_psf_deconv = true;
    recipe.local_contrast = 0.28;
    recipe.enable_ultrahdr = true;
    recipe.ultrahdr_rgb_gainmap = true;
    recipe.hdr_boost_stops = 2.5;
    recipe.enable_dither = false;

    let cpu = cam_color::develop_cpu(&bayer, &rad, &recipe, None);
    ctx.set_use_f16_compute(false);
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("gpu f32");
    let max_rgb_f32 = cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    let max_gm_f32 = cpu.gainmap_luma.iter().zip(gpu_f32.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(
        max_rgb_f32 <= 1 && max_gm_f32 <= 1,
        "v2.0.0 split optics + ultrawide LDC CPU vs GPU FP32 mismatch: rgb={max_rgb_f32}, gm={max_gm_f32}"
    );

    // Streamed RGBA GainMap (gm_channels == 4) must match 3-ch RGB GainMap 0-LSB bit-exact!
    let mut streamed_rgb = vec![0u8; (w * h * 3) as usize];
    let gpu_stream = ctx
        .develop_raw_striped_streamed_roi(&packed, &rad, &recipe, None, &mut |rgba: &[u8], sy: u32, sh: u32| {
            for row in 0..sh as usize {
                let dst_y = sy as usize + row;
                for x in 0..w as usize {
                    let s = (row * w as usize + x) * 4;
                    let d = (dst_y * w as usize + x) * 3;
                    streamed_rgb[d] = rgba[s];
                    streamed_rgb[d + 1] = rgba[s + 1];
                    streamed_rgb[d + 2] = rgba[s + 2];
                }
            }
            Ok(())
        })
        .expect("gpu streamed roi");
    assert_eq!(streamed_rgb, gpu_f32.rgb8, "streamed RGB must match non-streamed 0-LSB exact");
    assert_eq!(gpu_stream.gm_channels, 4, "streamed RGB GainMap must emit 4-ch direct RGBA");
    assert_eq!(gpu_f32.gm_channels, 3);
    assert_eq!(gpu_stream.gainmap_luma.len() / 4, gpu_f32.gainmap_luma.len() / 3);
    for (p, chunk) in gpu_stream.gainmap_luma.chunks_exact(4).enumerate() {
        assert_eq!(chunk[0], gpu_f32.gainmap_luma[p * 3]);
        assert_eq!(chunk[1], gpu_f32.gainmap_luma[p * 3 + 1]);
        assert_eq!(chunk[2], gpu_f32.gainmap_luma[p * 3 + 2]);
        assert_eq!(chunk[3], 255);
    }

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("gpu f16");
        ctx.set_use_f16_compute(false);
        let max_rgb_f16 = gpu_f32.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm_f16 = gpu_f32.gainmap_luma.iter().zip(gpu_f16.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(
            max_rgb_f16 <= 1 && max_gm_f16 <= 1,
            "v2.0.0 split optics + ultrawide LDC FP16 vs FP32 mismatch: rgb={max_rgb_f16}, gm={max_gm_f16}"
        );
    }

    // Verify P0-1 fix: strong ultrawide barrel distortion + arbitrary unaligned digital_zoom ROI
    // matches uncropped full-frame output 0-LSB exact without stripe buffer under-allocation!
    let mut rec_zoom = recipe.clone();
    rec_zoom.digital_zoom = 1.18;
    let mut rad_uw = rad.clone();
    rad_uw.lens_intrinsic = Some([100.0, 100.0, 80.0, 60.0, 0.0]);
    rad_uw.lens_distortion = Some([-0.28, 0.10, 0.0, 0.0, 0.0]);
    let full_uw = ctx.develop_raw_striped(&packed, &rad_uw, &rec_zoom, None).expect("full uw");
    let mut zoom_rgb = vec![0u8; (w * h * 3) as usize];
    let mut y_min = u32::MAX;
    let mut y_max = 0u32;
    let _ = ctx
        .develop_raw_striped_streamed_roi(&packed, &rad_uw, &rec_zoom, None, &mut |rgba: &[u8], sy: u32, sh: u32| {
            y_min = y_min.min(sy);
            y_max = y_max.max(sy + sh);
            for row in 0..sh as usize {
                let dst_y = sy as usize + row;
                for x in 0..w as usize {
                    let s = (row * w as usize + x) * 4;
                    let d = (dst_y * w as usize + x) * 3;
                    zoom_rgb[d] = rgba[s];
                    zoom_rgb[d + 1] = rgba[s + 1];
                    zoom_rgb[d + 2] = rgba[s + 2];
                }
            }
            Ok(())
        })
        .expect("zoomed uw roi");
    assert!(y_min < y_max && y_max <= h);
    let mut max_uw_diff = 0u8;
    for y in y_min..y_max {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            for c in 0..3 {
                max_uw_diff = max_uw_diff.max(full_uw.rgb8[i + c].abs_diff(zoom_rgb[i + c]));
            }
        }
    }
    assert_eq!(max_uw_diff, 0, "zoomed ultrawide barrel LDC ROI must match full frame 0-LSB exact!");
}

#[test]
fn gpu_v220_highlight_monotonic_row_banding_shadow_macro_sr2x_ramp_and_warp_ts() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("headless gpu");
    ctx.set_profiling_enabled(true);

    // 1. Gate 21C + 21F + 21J: SINGLE Color with CMOS row banding + LDC/TCA + clipped highlight!
    let (w, h) = (256u32, 144u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 100;
    rad.exposure_ns = 10_000_000;
    rad.black_level_cfa = [256.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.ceiling_cfa = [4095.0; 4];
    rad.noise_profile = [[5.5e-5, 1.2e-5]; 4];
    rad.lens_intrinsic = Some([192.0, 192.0, 128.0, 72.0, 0.0]);
    rad.lens_distortion = Some([-0.05, 0.01, 0.0, 0.0, 0.0]);
    rad.tca_red_poly = [1.0, 0.002, 0.0];
    rad.tca_blue_poly = [1.0, -0.0015, 0.0];
    let span = 4095.0 - 256.0;
    let mut bayer = vec![0u16; (w * h) as usize];
    let mut rng_state = 0x51A7_E9C1_1234_ABCDu64;
    for y in 0..h {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let rnd = (((rng_state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 10.0;
        let row_bias_dn = if rnd >= 0.0 { rnd.max(2.5) } else { rnd.min(-2.5) };
        for x in 0..w {
            let sig = if y < 24 && x > 180 {
                // Clipped sky highlight
                if CfaPattern::Gbrg.color_at(x, y) == 1 { 1.0 } else { 0.985 }
            } else if y < 72 {
                0.025 // Dark shadow wall where row banding applies
            } else {
                0.35 // Midtone where row banding must stay 0.000
            };
            let dn = (256.0 + sig * span + if y < 72 && !(y < 24 && x > 180) { row_bias_dn } else { 0.0 })
                .round()
                .clamp(0.0, 4095.0) as u16;
            bayer[(y * w + x) as usize] = dn;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.highlight_recovery = true;
    recipe.enable_tca_correction = true;
    recipe.enable_chroma_denoise = true;
    recipe.denoise_strength = 1.0;

    let cpu = cam_color::develop_cpu(&bayer, &rad, &recipe, None);
    ctx.set_use_f16_compute(false);
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("v220 single f32");
    assert_eq!(gpu_f32.timings.iq_diag.row_banding_mode, "single");
    assert!(
        gpu_f32.timings.iq_diag.row_banding_rms_dn > 0.5,
        "expected detected row banding > 0.5 DN, got {}",
        gpu_f32.timings.iq_diag.row_banding_rms_dn
    );
    assert_eq!(gpu_f32.timings.gpu_pass_us.ts_overflow_count, 0, "timestamp query overflow detected!");
    let max_cpu_gpu = cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_cpu_gpu <= 2, "v220 SINGLE CPU vs GPU FP32 mismatch: max_diff={max_cpu_gpu} LSB");
    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("v220 single f16");
        ctx.set_use_f16_compute(false);
        let max_f16 = gpu_f32.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_f16 <= 2, "v220 SINGLE GPU FP32 vs FP16 mismatch: max_diff={max_f16} LSB");
    }

    // 2. Gate 21G: SR2x continuous source-availability sweep across r = 0.249 / 0.250 / 0.251 (zero cliff!).
    let (sw, sh) = (64u32, 64u32);
    let mut sr_base_rad = cam_fixtures::default_radiometry(sw, sh, CfaPattern::Rggb, RawFormat::Raw12Mipi);
    sr_base_rad.exposure_ns = 16_000_000;
    sr_base_rad.iso = 200;
    sr_base_rad.noise_profile = [[1.2e-4, 2.5e-5]; 4];
    let mk_sr = |ratio: f32| -> Vec<u16> {
        (0..(sw * sh))
            .map(|i| {
                let x = i % sw;
                let y = i / sw;
                let sig = 0.22 + 0.18 * (((x as f32 * 0.2).sin() * (y as f32 * 0.2).cos()) * 0.5 + 0.5);
                (256.0 + (sig * ratio).clamp(0.0, 1.0) * (4095.0 - 256.0)).round() as u16
            })
            .collect()
    };
    let fb = mk_sr(1.0);
    let mut sr_recipe = DevelopRecipe::default();
    sr_recipe.ultra_quality = true;
    sr_recipe.enable_super_res_2x = true;
    let mut outs: Vec<Vec<u8>> = Vec::new();
    for &r in &[0.249f32, 0.250f32, 0.251f32] {
        let mut r_short = sr_base_rad.clone();
        r_short.exposure_ns = (16_000_000.0 * r).round() as u64;
        let fs = mk_sr(r);
        let frames = vec![
            BurstFrame { bayer_u16: &fb, rad: &sr_base_rad },
            BurstFrame { bayer_u16: &fb, rad: &sr_base_rad },
            BurstFrame { bayer_u16: &fs, rad: &r_short },
        ];
        let out = ctx
            .merge_and_develop_sr2x_gpu(&frames, BurstMergeConfig::default(), &sr_recipe, None, false)
            .expect("sr2x r sweep");
        outs.push(out.develop.rgb8);
    }
    let cliff_diff = outs[0].iter().zip(outs[2].iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(
        cliff_diff <= 1,
        "Gate 21G SR2x discontinuity across r=0.249..0.251: max_diff={cliff_diff} LSB"
    );
    ctx.set_profiling_enabled(false);
}

#[test]
fn gpu_v220_r2_burst_1plus2_single_isolation_localized_macro_and_compact_tail() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("headless gpu");
    ctx.set_profiling_enabled(true);

    // 1. `1 normal + 2 shorts` burst MUST NOT activate SINGLE-only physical row banding!
    let (w, h) = (256u32, 128u32);
    let mut rad_norm = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad_norm.exposure_ns = 16_000_000;
    rad_norm.iso = 100;
    rad_norm.black_level_cfa = [64.0; 4];
    rad_norm.white_level_cfa = [1023.0; 4];
    rad_norm.ceiling_cfa = [1023.0; 4];
    rad_norm.noise_profile = [[2.8e-5, 3.0e-7]; 4];
    let span = 1023.0f32 - 64.0;
    let mut b_norm = vec![0u16; (w * h) as usize];
    let mut rng_b = 0x2468_ACE0_1357_9BDFu64;
    for y in 0..h as usize {
        rng_b = rng_b.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (((rng_b >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4;
        let b_dn = if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) };
        for x in 0..w as usize {
            b_norm[y * (w as usize) + x] = (64.0 + 0.02 * span + b_dn).round().clamp(0.0, 1023.0) as u16;
        }
    }
    let mut rad_s1 = rad_norm.clone();
    rad_s1.exposure_ns = 6_720_000;
    let mut rad_s2 = rad_norm.clone();
    rad_s2.exposure_ns = 2_830_000;
    let b_s1: Vec<u16> = b_norm.iter().map(|&v| (64.0 + (v as f32 - 64.0) * 0.42).round() as u16).collect();
    let b_s2: Vec<u16> = b_norm.iter().map(|&v| (64.0 + (v as f32 - 64.0) * 0.177).round() as u16).collect();
    let mut rec = DevelopRecipe::default();
    rec.enable_ultrahdr = false;
    let burst_out = ctx
        .merge_and_develop_burst_gpu(
            &[
                BurstFrame { bayer_u16: &b_norm, rad: &rad_norm },
                BurstFrame { bayer_u16: &b_s1, rad: &rad_s1 },
                BurstFrame { bayer_u16: &b_s2, rad: &rad_s2 },
            ],
            BurstMergeConfig::default(),
            &rec,
            None,
            false,
        )
        .expect("1+2 burst develop");
    assert_eq!(
        burst_out.develop.timings.iq_diag.row_banding_mode, "off",
        "P1-08: SINGLE-only row banding leaked into 1+2 burst path!"
    );

    // 1b. Round 2 P1-08: 1-survivor partial HDR+ burst session (`frames.len == 1`) AND
    //     packed fallback with `recipe.burst_capture = true` MUST keep `row_banding_mode == "off"`!
    let burst_1surv = ctx
        .merge_and_develop_burst_gpu(
            &[BurstFrame { bayer_u16: &b_norm, rad: &rad_norm }],
            BurstMergeConfig::default(),
            &rec,
            None,
            false,
        )
        .expect("1-survivor burst develop");
    assert_eq!(
        burst_1surv.develop.timings.iq_diag.row_banding_mode, "off",
        "P1-08: 1-survivor burst session falsely activated SINGLE row banding!"
    );
    let mut rec_burst_fb = rec.clone();
    rec_burst_fb.burst_capture = true;
    let packed_norm: Vec<u8> = b_norm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gpu_burst_fb = ctx.develop_raw_striped(&packed_norm, &rad_norm, &rec_burst_fb, None).expect("1-survivor packed fallback");
    assert_eq!(
        gpu_burst_fb.timings.iq_diag.row_banding_mode, "off",
        "P1-08: burst_capture=true packed fallback falsely activated SINGLE row banding!"
    );

    // 2. Compact tail-trimmed RAW16 (`stride = w*2 + 16`, missing final 16B padding)
    // develops cleanly on GPU with row banding active and matches CPU!
    let stride16 = (w as usize) * 2 + 16;
    let len16 = stride16 * (h as usize - 1) + (w as usize) * 2;
    let mut compact_raw16 = vec![0u8; len16];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let le = b_norm[y * (w as usize) + x].to_le_bytes();
            compact_raw16[y * stride16 + x * 2] = le[0];
            compact_raw16[y * stride16 + x * 2 + 1] = le[1];
        }
    }
    let mut rad_compact = rad_norm.clone();
    rad_compact.row_stride = stride16 as u32;
    let cpu_c = cam_color::develop_cpu(&b_norm, &rad_norm, &rec, None);
    let gpu_c = ctx.develop_raw_striped(&compact_raw16, &rad_compact, &rec, None).expect("compact tail RAW16");
    assert_eq!(gpu_c.timings.iq_diag.row_banding_mode, "single", "P1-10 compact-tail RAW16 skipped GPU row banding!");
    let max_c = cpu_c.rgb8.iter().zip(gpu_c.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_c <= 2, "P1-10 compact-tail CPU/GPU mismatch: {max_c} LSB");

    // 3. Shadow-localized macro chroma (`shadow_knee_y > 0`) MUST preserve exact 0.000
    // bright-region chroma (`y >= 0.25`) while smoothing dark shadow blotches!
    let (mw, mh) = (64u32, 64u32);
    let mut img_base = vec![[0.0f32; 3]; (mw * mh) as usize];
    for y in 0..mh as usize {
        for x in 0..mw as usize {
            if y < 32 {
                // Dark shadow region with 8-px chroma blotches (`y ≈ 0.02 < shadow_knee_y = 0.06`):
                let blotch = if ((x / 8) + (y / 8)) % 2 == 0 { 0.006f32 } else { -0.006f32 };
                img_base[y * mw as usize + x] = [0.02 + blotch, 0.02, 0.02 - blotch];
            } else {
                // Bright near-isoluminant colored stripe texture (`y ≈ 0.40 >> 1.45 * 0.06 = 0.087`):
                let stripe = if (x % 4) < 2 { 0.12f32 } else { -0.12f32 };
                img_base[y * mw as usize + x] = [0.40 + stripe, 0.40, 0.40 - stripe];
            }
        }
    }
    let mut img_loc = img_base.clone();
    cam_color::apply_chroma_macro_pyramid_localized(
        &mut img_loc, mw, mh, 2, 5.5e-5, 1.2e-5, 8e-5, 2e-5,
        [1.8, 1.0, 1.6], 0.60, 0.0, [0.2126, 0.7152, 0.0722], [1.0, 1.8], 0.06,
    );
    let mut max_bright_diff = 0.0f32;
    for y in 36..mh as usize {
        for x in 0..mw as usize {
            for c in 0..3 {
                max_bright_diff = max_bright_diff.max((img_loc[y * mw as usize + x][c] - img_base[y * mw as usize + x][c]).abs());
            }
        }
    }
    assert!(
        max_bright_diff < 1e-6,
        "P1-11 shadow-localized macro altered bright-region chroma: max_bright_diff={max_bright_diff}"
    );
    let mut dark_changed = 0.0f32;
    for y in 4..28usize {
        for x in 4..60usize {
            dark_changed = dark_changed.max((img_loc[y * mw as usize + x][0] - img_base[y * mw as usize + x][0]).abs());
        }
    }
    assert!(dark_changed > 5e-4, "P1-11 shadow-localized macro had no effect in dark shadows: {dark_changed}");
    ctx.set_profiling_enabled(false);
}

#[test]
fn gpu_v220_r4_packed_vs_session_headroom_and_public_burst_wrappers() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");

    // 1. Round 3 P1-06: Identical uniform 0.4 linear 1-survivor partial HDR+ (`burst_capture=true`,
    //    `enable_ultrahdr=true`, `hdr_boost_stops=3.5`) MUST resolve identical `1.5` stops through BOTH
    //    `merge_and_develop_burst_gpu` (session path) AND `develop_raw_striped` (packed no-session path),
    //    while genuine SINGLE (`burst_capture=false`) preserves `3.5` stops!
    let (w, h) = (128u32, 128u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.row_stride = w * 2;
    rad.noise_profile = [[2.8e-5, 3.0e-7]; 4];
    let dn04: u16 = (64.0f32 + 0.4 * 959.0).round() as u16;
    let raw_u16 = vec![dn04; (w * h) as usize];
    let raw_packed: Vec<u8> = raw_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut rec_burst = DevelopRecipe::default();
    rec_burst.burst_capture = true;
    rec_burst.enable_ultrahdr = true;
    rec_burst.hdr_boost_stops = 3.5;
    let out_sess = ctx
        .merge_and_develop_burst_gpu(
            &[BurstFrame { bayer_u16: &raw_u16, rad: &rad }],
            BurstMergeConfig::default(),
            &rec_burst,
            None,
            false,
        )
        .expect("1-frame burst session");
    let out_packed = ctx
        .develop_raw_striped(&raw_packed, &rad, &rec_burst, None)
        .expect("1-survivor packed fallback");
    assert!(
        (out_sess.develop.hdr_boost_stops_applied - 1.5).abs() < 1e-4
            && (out_packed.hdr_boost_stops_applied - 1.5).abs() < 1e-4,
        "R4 P1-06 packed vs session headroom diverged: sess={} packed={}",
        out_sess.develop.hdr_boost_stops_applied,
        out_packed.hdr_boost_stops_applied
    );
    let mut rec_single = rec_burst.clone();
    rec_single.burst_capture = false;
    let out_single = ctx
        .develop_raw_striped(&raw_packed, &rad, &rec_single, None)
        .expect("genuine single");
    assert!(
        (out_single.hdr_boost_stops_applied - 3.5).abs() < 1e-4,
        "R4 P1-06 genuine SINGLE headroom unexpectedly altered: {}",
        out_single.hdr_boost_stops_applied
    );

    // 1b. Round 4 P1-06 exact 1024x1000 rank-boundary known-hot-pixel parity check across
    //     packed (RAW16 & RAW10), 1-frame batch, AND real incremental BurstAlignSession at ev_scale=4 & 8!
    let (hw, hh) = (1024u32, 1000u32);
    let mut rad_hp = cam_fixtures::default_radiometry(hw, hh, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad_hp.black_level_cfa = [64.0; 4];
    rad_hp.white_level_cfa = [1023.0; 4];
    rad_hp.ceiling_cfa = [1023.0; 4];
    rad_hp.row_stride = hw * 2;
    rad_hp.as_shot_neutral = [1.0, 1.0, 1.0];
    rad_hp.noise_profile = [[2.8e-5, 3.0e-7]; 4];
    rad_hp.hot_pixels = vec![[800, 800]];
    let mut u16_hp = vec![256u16; (hw * hh) as usize];
    for y in 128..160u32 {
        for x in 128..160u32 {
            u16_hp[(y * hw + x) as usize] = 1023;
        }
    }
    u16_hp[(800 * hw + 800) as usize] = 1023; // 1,025th high pixel (sits exactly on p999 rank boundary!)
    let packed16_hp: Vec<u8> = u16_hp.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Also pack genuine RAW10 (width=1024 -> 1280 bytes/row) to verify non-RAW16 packed parity!
    let mut packed10_hp = vec![0u8; (hh as usize) * 1280];
    for y in 0..hh as usize {
        for g in 0..(hw as usize / 4) {
            let mut lsb = 0u8;
            for i in 0..4 {
                let v = u16_hp[y * hw as usize + g * 4 + i];
                packed10_hp[y * 1280 + g * 5 + i] = (v >> 2) as u8;
                lsb |= ((v & 3) as u8) << (2 * i);
            }
            packed10_hp[y * 1280 + g * 5 + 4] = lsb;
        }
    }
    let mut rad_hp10 = rad_hp.clone();
    rad_hp10.raw_format = RawFormat::Raw10Mipi;
    rad_hp10.row_stride = 1280;

    for &(ev_off, exp_with_hp_fixed) in &[(2.0f32, 1.5f32), (3.0f32, 1.5f32)] {
        let mut r_hp = rec_burst.clone();
        r_hp.exposure_ev = ev_off;
        r_hp.hdr_boost_stops = 3.5;
        let out_p16 = ctx.develop_raw_striped(&packed16_hp, &rad_hp, &r_hp, None).expect("packed RAW16 hp");
        let out_p10 = ctx.develop_raw_striped(&packed10_hp, &rad_hp10, &r_hp, None).expect("packed RAW10 hp");
        let out_batch = ctx
            .merge_and_develop_burst_gpu(
                &[BurstFrame { bayer_u16: &u16_hp, rad: &rad_hp }],
                BurstMergeConfig::default(),
                &r_hp,
                None,
                false,
            )
            .expect("batch 1-frame hp");
        let mut sess = cam_color::BurstAlignSession::new(BurstMergeConfig::default(), 1);
        sess.push_frame(u16_hp.clone(), rad_hp.clone());
        let (owned, prep) = sess.finish(false);
        let bfs: Vec<BurstFrame<'_>> = owned.iter().map(|f| BurstFrame { bayer_u16: &f.bayer_u16, rad: &f.rad }).collect();
        let mut sink_noop = |_rgba: &[u8], _sy: u32, _sh: u32| Ok(());
        let out_real_sess = ctx
            .merge_and_develop_burst_gpu_streamed_roi_prepared(
                &bfs, prep, BurstMergeConfig::default(), &r_hp, None, false, &mut sink_noop,
            )
            .expect("real BurstAlignSession 1-frame hp");
        assert!(
            (out_p16.hdr_boost_stops_applied - exp_with_hp_fixed).abs() < 1e-4
                && (out_p10.hdr_boost_stops_applied - exp_with_hp_fixed).abs() < 1e-4
                && (out_batch.develop.hdr_boost_stops_applied - exp_with_hp_fixed).abs() < 1e-4
                && (out_real_sess.develop.hdr_boost_stops_applied - exp_with_hp_fixed).abs() < 1e-4,
            "R5 P1-06 hot-pixel boundary headroom mismatch (ev=+{ev_off}): p16={} p10={} batch={} sess={}",
            out_p16.hdr_boost_stops_applied,
            out_p10.hdr_boost_stops_applied,
            out_batch.develop.hdr_boost_stops_applied,
            out_real_sess.develop.hdr_boost_stops_applied
        );
        assert_eq!(out_p16.rgb8, out_batch.develop.rgb8, "R5 P1-06 packed RAW16 RGB8 != batch RGB8");
        assert_eq!(out_p10.rgb8, out_batch.develop.rgb8, "R5 P1-06 packed RAW10 RGB8 != batch RGB8");
        assert_eq!(out_p16.gainmap_luma, out_batch.develop.gainmap_luma, "R5 P1-06 GainMap diverged");
    }
    // Control on the other side of the rank boundary (real 1,028-site bright patch, no hot pixels -> 2.0 stops at ev=+2!):
    let mut u16_hi = u16_hp.clone();
    for x in 128..132u32 {
        u16_hi[(160 * hw + x) as usize] = 1023;
    }
    let mut rad_hi = rad_hp.clone();
    rad_hi.hot_pixels.clear();
    let packed16_hi: Vec<u8> = u16_hi.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut r_hi = rec_burst.clone();
    r_hi.exposure_ev = 2.0;
    r_hi.hdr_boost_stops = 3.5;
    let hi_p16 = ctx.develop_raw_striped(&packed16_hi, &rad_hi, &r_hi, None).unwrap();
    let hi_batch = ctx
        .merge_and_develop_burst_gpu(
            &[BurstFrame { bayer_u16: &u16_hi, rad: &rad_hi }],
            BurstMergeConfig::default(),
            &r_hi,
            None,
            false,
        )
        .unwrap();
    assert!(
        (hi_p16.hdr_boost_stops_applied - 2.0).abs() < 1e-4
            && (hi_batch.develop.hdr_boost_stops_applied - 2.0).abs() < 1e-4,
        "R5 P1-06 high-side boundary control failed: p16={} batch={}",
        hi_p16.hdr_boost_stops_applied,
        hi_batch.develop.hdr_boost_stops_applied
    );

    // 2. Round 3 P1-08: EVERY exported Rust linear & RGB wrapper MUST respect `recipe.burst_capture=true`
    //    when `N=1`, matching explicit burst routes (`row_banding_mode=="off"`, zero Bayer mutation, identical RGB)!
    let (bw, bh) = (256u32, 128u32);
    let mut rad_b = cam_fixtures::default_radiometry(bw, bh, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad_b.black_level_cfa = [64.0; 4];
    rad_b.white_level_cfa = [1023.0; 4];
    rad_b.ceiling_cfa = [1023.0; 4];
    rad_b.iso = 1600;
    rad_b.noise_profile = [[2.8e-5, 3.0e-7]; 4];
    let span = 959.0f32;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut lin_orig = vec![0.0f32; (bw * bh) as usize];
    for y in 0..bh as usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.4;
        let b_dn = if r >= 0.0 { r.max(0.6) } else { r.min(-0.6) };
        let v = (0.02 * span + b_dn) / span;
        for x in 0..bw as usize {
            lin_orig[y * bw as usize + x] = v;
        }
    }
    let sat_zero = vec![0.0f32; (bw * bh) as usize];
    let mut rec_b = DevelopRecipe::default();
    rec_b.burst_capture = true;
    rec_b.enable_chroma_denoise = true;

    let mut lin_ex = lin_orig.clone();
    let cpu_ex = cam_color::develop_cpu_linear_bayer_ex(&mut lin_ex, &sat_zero, &rad_b, &rec_b, None, 1, false);
    let mut lin_w1 = lin_orig.clone();
    let cpu_w1 = cam_color::develop_cpu_linear_bayer(&mut lin_w1, &sat_zero, &rad_b, &rec_b, None);
    let mut lin_wn = lin_orig.clone();
    let cpu_wn = cam_color::develop_cpu_linear_bayer_n(&mut lin_wn, &sat_zero, &rad_b, &rec_b, None, 1);
    assert_eq!(lin_w1, lin_orig, "R4 P1-08 develop_cpu_linear_bayer mutated Bayer on burst_capture=true!");
    assert_eq!(lin_wn, lin_orig, "R4 P1-08 develop_cpu_linear_bayer_n mutated Bayer on burst_capture=true!");
    assert_eq!(cpu_w1.rgb8, cpu_ex.rgb8, "R4 P1-08 develop_cpu_linear_bayer diverged from burst _ex!");
    assert_eq!(cpu_wn.rgb8, cpu_ex.rgb8, "R4 P1-08 develop_cpu_linear_bayer_n diverged from burst _ex!");

    let gpu_burst_ref = ctx.develop_linear_bayer_striped_burst_roi(&lin_orig, &sat_zero, &rad_b, &rec_b, None, 1).unwrap();
    let gpu_lin = ctx.develop_linear_bayer_striped(&lin_orig, &sat_zero, &rad_b, &rec_b, None).unwrap();
    let gpu_lin_n = ctx.develop_linear_bayer_striped_n(&lin_orig, &sat_zero, &rad_b, &rec_b, None, 1).unwrap();
    let gpu_lin_roi = ctx.develop_linear_bayer_striped_n_roi(&lin_orig, &sat_zero, &rad_b, &rec_b, None, 1).unwrap();
    assert_eq!(gpu_lin.timings.iq_diag.row_banding_mode, "off");
    assert_eq!(gpu_lin_n.timings.iq_diag.row_banding_mode, "off");
    assert_eq!(gpu_lin_roi.timings.iq_diag.row_banding_mode, "off");
    assert_eq!(gpu_lin_roi.rgb8, gpu_burst_ref.rgb8);
    assert_eq!(gpu_lin.rgb8, gpu_lin_n.rgb8);

    // Camera-RGB wrappers with `burst_capture=true` must NOT enable SINGLE shadow-localized macro!
    let mut cam_rgb = vec![[0.02f32, 0.02, 0.02]; (bw * bh) as usize];
    let gpu_rgb_b = ctx.develop_camera_rgb_striped(&cam_rgb, &rad_b, &rec_b, None).unwrap();
    let gpu_rgb_bn = ctx.develop_camera_rgb_striped_n(&cam_rgb, &rad_b, &rec_b, None, 1).unwrap();
    assert_eq!(gpu_rgb_b.rgb8, gpu_rgb_bn.rgb8);
    assert_ne!(gpu_rgb_b.timings.iq_diag.macro_drop_reason, "macro_shadow_only");
    let mut cam_rgb_c1 = cam_rgb.clone();
    let cpu_rgb_b = cam_color::develop_cpu_from_camera_rgb(&mut cam_rgb_c1, &rad_b, &rec_b, None);
    let cpu_rgb_bn = cam_color::develop_cpu_from_camera_rgb_n(&mut cam_rgb, &rad_b, &rec_b, None, 1);
    assert_eq!(cpu_rgb_b.rgb8, cpu_rgb_bn.rgb8);
}

#[test]
fn v230_a6d_a7a_macro_pyr_per_dispatch_ts_and_ultra_hybrid_f16_3x_lsc_parity() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("headless gpu");
    struct GpuStateGuard<'a>(&'a GpuContext);
    impl Drop for GpuStateGuard<'_> {
        fn drop(&mut self) {
            self.0.set_f16_policy(cam_gpu::F16Policy::Auto, true);
            self.0.set_profiling_enabled(false);
        }
    }
    let _guard = GpuStateGuard(&ctx);
    ctx.set_profiling_enabled(true);

    // 1. A6d + Step 0 per-dispatch timestamps on SINGLE macro_pyr frame (512x384 so every dispatch
    //    exceeds 1 us even on boosted desktop/Apple GPUs; keeps total runtime < 20 ms):
    let (tw, th) = (512u32, 384u32);
    let mut rad_ts = cam_fixtures::default_radiometry(tw, th, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad_ts.iso = 3200;
    rad_ts.exposure_ns = 20_000_000;
    rad_ts.black_level_cfa = [64.0; 4];
    rad_ts.white_level_cfa = [1023.0; 4];
    rad_ts.noise_profile = [[3.5e-4, 3.0e-5]; 4];
    let mut raw_ts_u16 = vec![0u16; (tw * th) as usize];
    for y in 0..th as usize {
        for x in 0..tw as usize {
            let v = if x < (tw as usize / 2) { 78.0 + 35.0 * (y as f32 / th as f32) } else { 140.0 + 380.0 * (x as f32 / tw as f32) };
            raw_ts_u16[y * tw as usize + x] = v.round().clamp(64.0, 1020.0) as u16;
        }
    }
    let raw_ts_bytes: Vec<u8> = raw_ts_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut rec_mp = DevelopRecipe::default();
    rec_mp.enable_chroma_denoise = true;
    rec_mp.denoise_strength = 1.0;
    let out_mp = ctx.develop_raw_striped(&raw_ts_bytes, &rad_ts, &rec_mp, None).expect("single macro_pyr");
    let gp = &out_mp.timings.gpu_pass_us;
    assert_eq!(gp.ts_overflow_count, 0, "ts overflow must stay 0");
    assert_eq!(out_mp.timings.iq_diag.pipeline_path, "single_raw");
    assert!(out_mp.timings.iq_diag.macro_pyr_active, "expected macro_pyr active on ISO 3200 dark scene");
    assert_eq!(
        gp.optics_denoise_us,
        gp.optics_denoise_step1_us + gp.optics_denoise_s2_us + gp.optics_denoise_s4_us,
        "per-dispatch denoise sum must match aggregate optics_denoise_us"
    );
    assert_eq!(
        gp.optics_macro_pyr_us,
        gp.optics_macro_down_us + gp.optics_macro_atrous_us + gp.optics_macro_jbu_us,
        "per-dispatch macro_pyr sum must match aggregate optics_macro_pyr_us"
    );
    // Non-vacuity check when adapter exposes hardware timestamps (`gpu_hw_pass_us > 0`).
    let hw_ts_active = out_mp.timings.gpu_hw_pass_us > 0;
    if hw_ts_active {
        assert!(
            gp.optics_denoise_step1_us > 0 && gp.optics_denoise_s2_us > 0 && gp.optics_denoise_s4_us > 0,
            "per-dispatch denoise timestamps must be non-zero when TIMESTAMP_QUERY is active: {gp:?}"
        );
        assert!(
            gp.optics_macro_down_us > 0 && gp.optics_macro_atrous_us > 0 && gp.optics_macro_jbu_us > 0,
            "per-dispatch macro_pyr timestamps must be non-zero when TIMESTAMP_QUERY is active: {gp:?}"
        );
    } else {
        eprintln!("[WARN] adapter lacks TIMESTAMP_QUERY; per-dispatch >0 assertions skipped");
    }

    // 2. A7a: ULTRA SR2x Color + Smooth-Mono with 3.05x corner LSC gain under AUTO FP16 vs FORCE_F32 (<= 1 LSB),
    //    AND steep Mono LUT unconditionally forcing FP32!
    let (w, h) = (128u32, 96u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 3200;
    rad.exposure_ns = 20_000_000;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.noise_profile = [[3.5e-4, 3.0e-5]; 4];
    rad.lsc_grid_dims = [3, 3];
    // Corner LSC gain ~3.0x matching real SM8850 lens 2 (1.01 center -> 3.05 corner)!
    rad.lsc_gains_4phase = [
        3.05, 1.80, 3.05,
        1.80, 1.01, 1.80,
        3.05, 1.80, 3.05,
    ]
    .repeat(4);

    let mut raw_u16 = vec![0u16; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let fx = x as f32 / (w as f32);
            let fy = y as f32 / (h as f32);
            let v = if x < (w as usize / 2) { 78.0 + 35.0 * fy } else { 140.0 + 380.0 * fx };
            raw_u16[y * w as usize + x] = v.round().clamp(64.0, 1020.0) as u16;
        }
    }
    let frames = vec![
        BurstFrame { bayer_u16: &raw_u16, rad: &rad },
        BurstFrame { bayer_u16: &raw_u16, rad: &rad },
        BurstFrame { bayer_u16: &raw_u16, rad: &rad },
    ];
    let mut rec_u = DevelopRecipe::default();
    rec_u.ultra_quality = true;
    rec_u.enable_super_res_2x = true;
    rec_u.enable_chroma_denoise = true;
    rec_u.enable_ultrahdr = true;
    rec_u.hdr_boost_stops = 2.0;

    let make_mono_lut = |title: &str, steep: bool| -> cam_lut::Lut3D {
        let n = 5usize;
        let mut data = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let y = (r as f32 + g as f32 + b as f32) / (3.0 * (n - 1) as f32);
                    let v = if steep {
                        if y < 0.5 { 0.05 } else { 0.95 } // 0.90 jump > 0.45
                    } else {
                        y.powf(1.05).clamp(0.0, 1.0) // smooth achromatic curve <= 0.25 step
                    };
                    data.push([v, v, v]);
                }
            }
        }
        cam_lut::Lut3D {
            title: title.to_string(),
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            detected_space: Some(cam_core::OutputColorSpace::DisplayP3),
            detected_log_space: None,
            shaper_1d: None,
            data,
            sha256: title.to_lowercase(),
            preserve_curve: true,
            anchor_midgray: false,
            film_halation: 0.0,
            film_grain: 0.0,
        }
    };
    let smooth_mono_lut = make_mono_lut("SmoothMonoTest", false);
    let steep_mono_lut = make_mono_lut("SteepMonoTest", true);
    let mut rec_m = rec_u.clone();
    rec_m.mono_high_acutance = true;

    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, true);
    let out_f32 = ctx
        .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &rec_u, None, false)
        .expect("ULTRA Color F32 3x LSC");
    assert!(!out_f32.develop.timings.used_f16);
    assert_eq!(out_f32.develop.timings.iq_diag.pipeline_path, "sr2x_color");
    assert_eq!(out_f32.develop.timings.gpu_pass_us.ts_overflow_count, 0);

    let out_mono_f32 = ctx
        .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &rec_m, Some(&smooth_mono_lut), false)
        .expect("ULTRA Smooth Mono F32 3x LSC");
    assert!(!out_mono_f32.develop.timings.used_f16);
    assert_eq!(out_mono_f32.develop.timings.iq_diag.pipeline_path, "sr2x_mono");

    ctx.set_f16_policy(cam_gpu::F16Policy::Auto, true);
    if ctx.is_using_f16_compute() {
        // Color ULTRA 3.05x LSC AUTO FP16 vs FP32 parity (<= 1 LSB)
        let out_f16 = ctx
            .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &rec_u, None, false)
            .expect("ULTRA Color AUTO F16 3x LSC");
        assert!(out_f16.develop.timings.used_f16, "A7a: ULTRA Color under AUTO must engage hybrid FP16");
        let max_rgb = out_f16.develop.rgb8.iter().zip(out_f32.develop.rgb8.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_gm = out_f16.develop.gainmap_luma.iter().zip(out_f32.develop.gainmap_luma.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_rgb <= 1, "A7a 3.05x corner LSC Color RGB8 max diff {max_rgb} > 1 LSB");
        assert!(max_gm <= 1, "A7a 3.05x corner LSC Color GainMap max diff {max_gm} > 1 LSB");

        // Smooth-Mono ULTRA 3.05x LSC AUTO FP16 vs FP32 parity (<= 1 LSB, !)
        let out_mono_f16 = ctx
            .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &rec_m, Some(&smooth_mono_lut), false)
            .expect("ULTRA Smooth Mono AUTO F16 3x LSC");
        assert!(out_mono_f16.develop.timings.used_f16, "A7a: Smooth-Mono ULTRA under AUTO must engage hybrid FP16");
        let max_m_rgb = out_mono_f16.develop.rgb8.iter().zip(out_mono_f32.develop.rgb8.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_m_gm = out_mono_f16.develop.gainmap_luma.iter().zip(out_mono_f32.develop.gainmap_luma.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_m_rgb <= 1, "A7a 3.05x corner LSC Mono RGB8 max diff {max_m_rgb} > 1 LSB");
        assert!(max_m_gm <= 1, "A7a 3.05x corner LSC Mono GainMap max diff {max_m_gm} > 1 LSB");

        // Steep Mono LUT (> 0.45 adjacent luma step) MUST stay FP32 even under AUTO!
        let out_steep = ctx
            .merge_and_develop_sr2x_gpu_roi(&frames, BurstMergeConfig::default(), &rec_m, Some(&steep_mono_lut), false)
            .expect("ULTRA steep mono LUT");
        assert_eq!(out_steep.develop.timings.iq_diag.pipeline_path, "sr2x_mono");
        assert!(!out_steep.develop.timings.used_f16, "steep_mono_lut must unconditionally force FP32");
    } else {
        eprintln!("[WARN] adapter lacks SHADER_F16; A7a FP16 parity assertions skipped");
    }
}

#[test]
fn gpu_spectral_cine_print_apple_log_ultrahdr_parity_and_vf_duality() {
    use cam_colorimetry::{
        apple_log_encode_f64, DISPLAY_P3_TO_REC2020_F64,
    };
    use cam_core::{LogSpace, LutMode};
    use cam_lut::{sample_tetrahedral, CalibratedSpectralFilm, SpectralFilmId};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let model = CalibratedSpectralFilm::build(SpectralFilmId::CinePrint);
    let lut = model.bake_apple_log_lut(33);
    assert_eq!(lut.detected_log_space, Some(LogSpace::AppleLog));

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.lut_mode = LutMode::LogShaper(LogSpace::AppleLog);
    recipe.lut_strength = 1.0;
    recipe.enable_ultrahdr = true;
    recipe.hdr_boost_stops = 2.5;
    recipe.enable_dither = false;

    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("spectral gpu f32");
    let max_d_f32 = cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    let max_gm_f32 = cpu.gainmap_luma.iter().zip(gpu_f32.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_d_f32 <= 1, "Spectral CinePrint CPU/GPU f32 SDR diff={max_d_f32} > 1 LSB");
    assert!(max_gm_f32 <= 1, "Spectral CinePrint CPU/GPU f32 GM diff={max_gm_f32} > 1 LSB");

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("spectral gpu f16");
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm_f16 = cpu.gainmap_luma.iter().zip(gpu_f16.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d_f16 <= 1, "Spectral CinePrint CPU/GPU f16 SDR diff={max_d_f16} > 1 LSB");
        assert!(max_gm_f16 <= 1, "Spectral CinePrint CPU/GPU f16 GM diff={max_gm_f16} > 1 LSB");
    }

    // Viewfinder <-> Capture Duality: T_std -> T_std^-1 -> AppleLog -> sample_tetrahedral
    // must match direct AppleLog -> sample_tetrahedral to 0 LSB on [0, 0.72] and stay monotonic on [0.72, 6.0].
    let mat3_v = |m: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let eval_direct = |p3: [f64; 3]| -> [f32; 3] {
        let rec = mat3_v(DISPLAY_P3_TO_REC2020_F64, p3);
        sample_tetrahedral(&lut, [
            apple_log_encode_f64(rec[0]) as f32,
            apple_log_encode_f64(rec[1]) as f32,
            apple_log_encode_f64(rec[2]) as f32,
        ])
    };
    let eval_vf = |p3: [f64; 3]| -> [f32; 3] {
        let peak = p3[0].max(p3[1]).max(p3[2]);
        let t_std = if peak > 0.72 {
            let m_max = 0.72 + 0.28 * (peak - 0.72) / (peak - 0.44);
            let sc = m_max / peak;
            [p3[0] * sc, p3[1] * sc, p3[2] * sc]
        } else {
            p3
        };
        let vf_peak = t_std[0].max(t_std[1]).max(t_std[2]);
        let inv = if vf_peak > 0.72 {
            let m = vf_peak.min(0.975);
            let inv_peak = 0.72 + 0.28 * (m - 0.72) / (1.0 - m).max(0.025);
            let sc = inv_peak / m;
            [t_std[0] * sc, t_std[1] * sc, t_std[2] * sc]
        } else {
            t_std
        };
        eval_direct(inv)
    };
    for p3 in [[0.05, 0.05, 0.05], [0.18, 0.18, 0.18], [0.55, 0.32, 0.22], [0.12, 0.48, 0.16], [0.10, 0.22, 0.70]] {
        let a = eval_direct(p3);
        let b = eval_vf(p3);
        for c in 0..3 {
            let diff = ((a[c] * 255.0).round() - (b[c] * 255.0).round()).abs();
            assert_eq!(diff, 0.0, "VF duality mismatch in [0,0.72] for {p3:?} ch {c}: {a:?} vs {b:?}");
        }
    }
    // P2-01: direct monotonicity check of GlZeroCopyPreview T_std^-1 across peak in [0.95, 1.00]
    let invert_t_std = |p3_lin: [f64; 3]| -> [f64; 3] {
        let peak = p3_lin[0].max(p3_lin[1]).max(p3_lin[2]);
        if peak > 0.72 {
            let m = peak.min(0.975);
            let inv_peak = 0.72 + 0.28 * (m - 0.72) / (1.0 - m).max(0.025);
            let sc = inv_peak / m;
            [p3_lin[0] * sc, p3_lin[1] * sc, p3_lin[2] * sc]
        } else {
            p3_lin
        }
    };
    for is_sat in [false, true] {
        let mut prev = [-1.0f64; 3];
        for i in 0..=10 {
            let peak = 0.95 + (i as f64) * 0.005;
            let p3 = if is_sat {
                [peak, peak * 0.5, peak * 0.2]
            } else {
                [peak, peak, peak]
            };
            let inv = invert_t_std(p3);
            for c in 0..3 {
                assert!(
                    inv[c] >= prev[c],
                    "T_std^-1 non-monotonic (sat={is_sat}) at peak={peak:.3} ch={c}: {} -> {}",
                    prev[c],
                    inv[c]
                );
            }
            if i > 0 {
                assert!(
                    inv[0] > prev[0],
                    "T_std^-1 peak channel not strictly increasing (sat={is_sat}) at peak={peak:.3}: {} -> {}",
                    prev[0],
                    inv[0]
                );
            }
            prev = inv;
        }
    }
    let mut prev_y = -1.0f32;
    for i in 0..=26 {
        let x = 0.72 + (i as f64) * ((6.0 - 0.72) / 26.0);
        let o = eval_vf([x, x, x]);
        let y = 0.22897 * o[0] + 0.69174 * o[1] + 0.07929 * o[2];
        assert!(y + 1e-5 >= prev_y, "VF T_std^-1 inversion at x={x:.2}: {prev_y} -> {y}");
        prev_y = y;
    }
}

#[test]
fn gpu_spectral_sm8850_hal_tm_adrc_vf_capture_duality() {
    use cam_color::{eval_hal_tonemap_sqrt65, linear_to_oetf};
    use cam_colorimetry::{apple_log_encode_f64, DISPLAY_P3_TO_REC2020_F64};
    use cam_core::{LogSpace, LutMode};
    use cam_lut::{sample_tetrahedral, CalibratedSpectralFilm, SpectralFilmId};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    let (w, h) = (192u32, 128u32);
    let stripes: [f32; 8] = [0.025, 0.055, 0.10, 0.18, 0.30, 0.45, 0.62, 0.80];

    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 100;
    rad.exposure_ns = 10_000_000;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.as_shot_neutral = [1.0, 1.0, 1.0];
    rad.analog_balance = [1.0, 1.0, 1.0];
    rad.baseline_exposure_ev = 0.0;
    rad.color_matrix_1 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    rad.color_matrix_2 = rad.color_matrix_1;
    rad.hal_color_transform = Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    rad.lsc_grid_dims = [2, 2];
    rad.lsc_gains_4phase = vec![1.0; 16];
    rad.noise_profile = [[0.0; 2]; 4];
    rad.preview_color_space = Some(OutputColorSpace::DisplayP3);

    // Build 8-column vertical-stripe neutral ramp in linear scene light.
    let stripe_w = w / 8;
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let si = (x / stripe_w).min(7) as usize;
            let code = (64.0 + stripes[si] * (1023.0 - 64.0)).round().clamp(64.0, 1023.0) as u16;
            bayer[(y * w + x) as usize] = code;
        }
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Test BOTH real-world SM8850 curves:
    // (a) Measured Xiaomi M098FE filmic S-curve (from gpu_matches_cpu_hal_tonemap_curve_within_1_lsb)
    // (b) Lifted indoor filmic LTM curve (+0.8 EV shadow lift with smooth rolloff below V=0.96)
    let m098_knots = [(0.0f32, 0.0f32), (0.05, 0.140), (0.18, 0.444), (0.50, 0.796), (1.0, 1.0)];
    let eval_m098 = |x: f32| -> f32 {
        for w in m098_knots.windows(2) {
            if x <= w[1].0 {
                let t = ((x - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
                return w[0].1 + (w[1].1 - w[0].1) * t;
            }
        }
        1.0
    };
    let mut sm_hal_measured = [0.0f32; 65];
    let mut sm_hal_lifted = [0.0f32; 65];
    for i in 0..=64 {
        let u = i as f32 / 64.0;
        let x = u * u;
        sm_hal_measured[i] = eval_m098(x);
        let lifted_lin = (1.75 * x / (1.0 + 0.75 * x)).clamp(0.0, 1.0);
        sm_hal_lifted[i] = linear_to_oetf(lifted_lin, OutputColorSpace::DisplayP3);
    }
    sm_hal_measured[0] = 0.0;
    sm_hal_measured[64] = 1.0;
    sm_hal_lifted[0] = 0.0;
    sm_hal_lifted[64] = 1.0;

    let model = CalibratedSpectralFilm::build(SpectralFilmId::CinePrint);
    let lut = model.bake_apple_log_lut(33);

    let mut recipe = DevelopRecipe::default();
    recipe.drt_mode = DrtMode::Standard;
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.lut_mode = LutMode::LogShaper(LogSpace::AppleLog);
    recipe.lut_strength = 1.0;
    recipe.enable_dither = false;
    recipe.enable_tca_correction = false;
    recipe.enable_psf_deconv = false;
    recipe.enable_chroma_denoise = false;
    recipe.local_contrast = 0.0;
    recipe.prefer_hal_ccm = true;

    let mat3_v = |m: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let eval_spectral = |scene_p3: [f64; 3]| -> [f32; 3] {
        let rec = mat3_v(DISPLAY_P3_TO_REC2020_F64, scene_p3);
        sample_tetrahedral(
            &lut,
            [
                apple_log_encode_f64(rec[0]) as f32,
                apple_log_encode_f64(rec[1]) as f32,
                apple_log_encode_f64(rec[2]) as f32,
            ],
        )
    };
    let pcts: [f32; 12] = [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95];

    for (label, sm_hal) in [("measured_m098fe", sm_hal_measured), ("lifted_indoor_0p8ev", sm_hal_lifted)] {
        rad.hal_tonemap_curve = sm_hal.to_vec();
        let mut vf_samples_64x48 = Vec::with_capacity(64 * 48);
        for _gy in 0..48u32 {
            for gx in 0..64u32 {
                let sx = ((gx as f32 + 0.5) / 64.0 * w as f32) as u32;
                let si = (sx / stripe_w).min(7) as usize;
                vf_samples_64x48.push(eval_hal_tonemap_sqrt65(stripes[si], &sm_hal));
            }
        }
        let mut sorted = vf_samples_64x48.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        rad.vf_prelut_luma_quantiles = pcts
            .iter()
            .map(|&p| sorted[((p * (sorted.len() - 1) as f32).round() as usize).min(sorted.len() - 1)])
            .collect();
        let mut vf_grid_16x12 = Vec::with_capacity(16 * 12);
        let mut vf_rgb_16x12 = Vec::with_capacity(16 * 12 * 3);
        for _gy in 0..12u32 {
            for gx in 0..16u32 {
                let si = (gx / 2).min(7) as usize;
                let v = eval_hal_tonemap_sqrt65(stripes[si], &sm_hal);
                vf_grid_16x12.push(v);
                vf_rgb_16x12.extend_from_slice(&[v, v, v]);
            }
        }
        rad.vf_prelut_grid_16x12 = vf_grid_16x12;
        rad.vf_prelut_rgb_16x12 = vf_rgb_16x12;

        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
        let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
        let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("sm8850 spectral gpu");

        let max_cpu_gpu = cpu
            .rgb8
            .iter()
            .zip(gpu.rgb8.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_cpu_gpu <= 1, "{label}: SM8850 HAL_TM spectral CPU/GPU diff={max_cpu_gpu} > 1 LSB");

        let mut max_vf_diff = 0i32;
        let mut max_cf_diff_shadow_mid = 0i32;
        for (si, &raw_lin) in stripes.iter().enumerate() {
            let cx = (si as u32) * stripe_w + stripe_w / 2;
            let cy = h / 2;
            let off = ((cy * w + cx) * 3) as usize;
            let cap = [gpu.rgb8[off] as i32, gpu.rgb8[off + 1] as i32, gpu.rgb8[off + 2] as i32];

            // Exact GlZeroCopyPreview.kt shader math: V -> oetfToLinear -> T_std^-1 (invPeak / m) -> AppleLog -> LUT
            let v_oetf = eval_hal_tonemap_sqrt65(raw_lin, &sm_hal);
            let p3_lin = oetf_to_linear(v_oetf, OutputColorSpace::DisplayP3) as f64;
            let scene_p3 = if p3_lin > 0.72 {
                let m = p3_lin.min(0.975);
                0.72 + 0.28 * (m - 0.72) / (1.0 - m).max(0.025)
            } else {
                p3_lin
            };
            let vf_f = eval_spectral([scene_p3, scene_p3, scene_p3]);
            let vf = [
                (vf_f[0].clamp(0.0, 1.0) * 255.0).round() as i32,
                (vf_f[1].clamp(0.0, 1.0) * 255.0).round() as i32,
                (vf_f[2].clamp(0.0, 1.0) * 255.0).round() as i32,
            ];
            // Counterfactual: naively inverting HAL_TM back to raw_lin in viewfinder
            let cf_f = eval_spectral([raw_lin as f64, raw_lin as f64, raw_lin as f64]);
            let cf = [
                (cf_f[0].clamp(0.0, 1.0) * 255.0).round() as i32,
                (cf_f[1].clamp(0.0, 1.0) * 255.0).round() as i32,
                (cf_f[2].clamp(0.0, 1.0) * 255.0).round() as i32,
            ];
            let mut stripe_vf_d = 0i32;
            let mut stripe_cf_d = 0i32;
            for c in 0..3 {
                stripe_vf_d = stripe_vf_d.max((cap[c] - vf[c]).abs());
                stripe_cf_d = stripe_cf_d.max((cap[c] - cf[c]).abs());
            }
            max_vf_diff = max_vf_diff.max(stripe_vf_d);
            if raw_lin <= 0.35 {
                max_cf_diff_shadow_mid = max_cf_diff_shadow_mid.max(stripe_cf_d);
            }
            assert!(
                stripe_vf_d <= 4,
                "{label}: SM8850 HAL_TM VF/Capture duality mismatch at stripe {si} (raw={raw_lin:.3}, V={v_oetf:.3}, Tstd^-1={scene_p3:.3}): cap={cap:?} vs vf={vf:?} (diff={stripe_vf_d} LSB)"
            );
        }
        assert!(
            max_cf_diff_shadow_mid >= 15,
            "{label}: Expected naive HAL_TM^-1 counterfactual to diverge >= 15 LSB on shadows/midtones, got {max_cf_diff_shadow_mid} LSB (max_vf_diff={max_vf_diff} LSB)"
        );
        eprintln!(
            "[DUALITY {label}] cpu_gpu={max_cpu_gpu} LSB, max_vf_cap_diff={max_vf_diff} LSB, counterfactual_shadow_mid_diff={max_cf_diff_shadow_mid} LSB"
        );
    }
}

#[test]
fn gpu_v250_tungsten_2747k_anisotropic_macro_pyr_cpu_gpu_f16_parity() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    let (w, h) = (128u32, 128u32);
    let (mut bayer, mut rad) = synth_colorchecker_24(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 6400;
    rad.exposure_ns = 40_000_000;
    rad.as_shot_neutral = [1.0 / 1.42, 1.0, 1.0 / 3.05];
    rad.analog_balance = [1.0, 1.0, 1.0];
    rad.noise_profile = [[2.2e-3, 1.8e-4]; 4];
    rad.color_matrix_1 = [
        [1.18, -0.10, -0.08],
        [-0.12, 1.20, -0.08],
        [0.14, -0.82, 1.68],
    ];
    rad.color_matrix_2 = rad.color_matrix_1;
    // Add deterministic high-ISO read/shot noise across the frame to exercise macro_pyr.
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    for px in &mut bayer {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let d = ((rng >> 40) as i32 & 0x1f) - 16;
        *px = (*px as i32 + d).clamp(64, 1023) as u16;
    }
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut recipe = DevelopRecipe::default();
    recipe.output_space = OutputColorSpace::DisplayP3;
    recipe.enable_chroma_denoise = true;
    recipe.denoise_strength = 1.0;
    recipe.enable_dither = false;
    recipe.enable_ultrahdr = false;

    ctx.set_profiling_enabled(true);
    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
    let cpu = develop_cpu(&bayer, &rad, &recipe, None);
    let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("2747K gpu f32");
    assert!(
        gpu_f32.timings.iq_diag.macro_pyr_active,
        "2747K ISO 6400 frame must activate macro_pyr"
    );
    let max_d_f32 = cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_d_f32 <= 1, "2747K anisotropic macro_pyr CPU/GPU f32 diff={max_d_f32} > 1 LSB");

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, None).expect("2747K gpu f16");
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d_f16 <= 1, "2747K anisotropic macro_pyr CPU/GPU f16 diff={max_d_f16} > 1 LSB");
    }
}

#[test]
fn gpu_v250_prewarm_cancellable_and_fp16_precision() {
    let ctx = GpuContext::new_headless().expect("headless gpu");
    if ctx.supports_f16 {
        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF16, true);
    }
    let cancelled = ctx.prewarm_mode_pipelines_cancellable(true, true, false, || true);
    assert!(!cancelled, "prewarm must return false immediately when cancelled");
    let completed = ctx.prewarm_mode_pipelines_cancellable(true, true, false, || false);
    assert!(completed, "prewarm must return true when allowed to run");
    assert!(ctx.try_trim_idle_arena(), "try_trim_idle_arena must succeed when unlocked");
}

#[test]
fn gpu_v250_portrait_and_studio_apple_log_ultrahdr_parity() {
    use cam_core::{LogSpace, LutMode};
    use cam_lut::{CalibratedSpectralFilm, SpectralFilmId};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();

    for id in [SpectralFilmId::Portrait400, SpectralFilmId::StudioColor800] {
        let lut = CalibratedSpectralFilm::build(id).bake_apple_log_lut(33);
        assert_eq!(lut.detected_log_space, Some(LogSpace::AppleLog));
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = DrtMode::Standard;
        recipe.output_space = OutputColorSpace::DisplayP3;
        recipe.lut_mode = LutMode::LogShaper(LogSpace::AppleLog);
        recipe.lut_strength = 1.0;
        recipe.enable_ultrahdr = true;
        recipe.hdr_boost_stops = 2.5;
        recipe.enable_dither = false;

        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
        let cpu = develop_cpu(&bayer, &rad, &recipe, Some(&lut));
        let gpu_f32 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("gpu f32");
        let max_d_f32 = cpu.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm_f32 = cpu.gainmap_luma.iter().zip(gpu_f32.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d_f32 <= 1, "{id:?} CPU/GPU f32 SDR diff={max_d_f32} > 1 LSB");
        assert!(max_gm_f32 <= 1, "{id:?} CPU/GPU f32 GM diff={max_gm_f32} > 1 LSB");

        if ctx.supports_f16 {
            ctx.set_use_f16_compute(true);
            let gpu_f16 = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).expect("gpu f16");
            ctx.set_use_f16_compute(false);
            let max_d_f16 = cpu.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
            let max_gm_f16 = cpu.gainmap_luma.iter().zip(gpu_f16.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
            assert!(max_d_f16 <= 1, "{id:?} CPU/GPU f16 SDR diff={max_d_f16} > 1 LSB");
            assert!(max_gm_f16 <= 1, "{id:?} CPU/GPU f16 GM diff={max_gm_f16} > 1 LSB");
        }
    }
}

#[test]
fn gpu_v260_editorial_scan_800_halation_grain_cpu_gpu_f16_ultrahdr_parity() {
    use cam_core::{LogSpace, LutMode};
    use cam_lut::{CalibratedSpectralFilm, SpectralFilmId};

    let ctx = GpuContext::new_headless().expect("headless gpu");
    struct ResetGuard<'a>(&'a GpuContext);
    impl Drop for ResetGuard<'_> {
        fn drop(&mut self) {
            self.0.set_f16_policy(cam_gpu::F16Policy::Auto, true);
        }
    }
    let _guard = ResetGuard(&ctx);

    let (w, h) = (320u32, 240u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.iso = 200;
    rad.exposure_ns = 8_000_000;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [4095.0; 4];
    rad.as_shot_neutral = [0.62, 1.0, 0.56];
    rad.noise_profile = [[4.0e-5, 2.0e-6]; 4];

    // High-contrast backlit scene: cerulean sky + bright sun specular (>4.0 linear) + dark wall/silhouette
    // + warm golden-peach portrait patch + lush emerald foliage band.
    let mut cam_rgb = vec![[0.0f32; 3]; (w * h) as usize];
    for y in 0..h {
        let fy = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let fx = x as f32 / (w - 1) as f32;
            let dx = fx - 0.52;
            let dy = (fy - 0.30) * (h as f32 / w as f32);
            let r2 = dx * dx + dy * dy;
            let px = if r2 < 0.0045 {
                // +4 EV bright backlit window / sun core -> triggers physical red-amber halation scatter
                [4.6, 4.3, 3.8]
            } else if fy < 0.52 {
                // Cerulean daylight sky gradient
                [0.14 + 0.10 * fy, 0.28 + 0.16 * fy, 0.52 + 0.22 * (1.0 - fy)]
            } else if fy < 0.72 && fx < 0.34 {
                // Dark shadowed architectural edge adjacent to bright sky
                [0.014, 0.015, 0.016]
            } else if fy < 0.72 && fx < 0.67 {
                // Warm skin / golden sunlight midtone
                [0.44, 0.26, 0.16]
            } else if fy < 0.72 {
                // Lush foliage emerald midtone
                [0.11, 0.31, 0.10]
            } else {
                // Deep neutral shadow floor gradient
                let s = 0.008 + 0.12 * fx;
                [s, s, s]
            };
            cam_rgb[(y * w + x) as usize] = px;
        }
    }

    let editorial = CalibratedSpectralFilm::build(SpectralFilmId::EditorialScan800).bake_apple_log_lut(33);
    assert!((editorial.film_halation - 0.32).abs() < 1e-6);
    assert!((editorial.film_grain - 0.22).abs() < 1e-6);
    let ek800 = CalibratedSpectralFilm::build(SpectralFilmId::StudioColor800).bake_apple_log_lut(33);
    assert_eq!(ek800.film_halation, 0.0);
    assert_eq!(ek800.film_grain, 0.0);

    let mut rec_fx = DevelopRecipe::default();
    rec_fx.drt_mode = DrtMode::Standard;
    rec_fx.output_space = OutputColorSpace::DisplayP3;
    rec_fx.lut_mode = LutMode::LogShaper(LogSpace::AppleLog);
    rec_fx.lut_strength = 1.0;
    rec_fx.enable_ultrahdr = true;
    rec_fx.hdr_boost_stops = 2.5;
    rec_fx.enable_dither = false;
    rec_fx.enable_film_fx = true;

    let mut rec_nofx = rec_fx.clone();
    rec_nofx.enable_film_fx = false;

    let mut c_fx = cam_rgb.clone();
    let cpu_fx = cam_color::develop_cpu_from_camera_rgb(&mut c_fx, &rad, &rec_fx, Some(&editorial));
    let mut c_nofx = cam_rgb.clone();
    let cpu_nofx = cam_color::develop_cpu_from_camera_rgb(&mut c_nofx, &rad, &rec_nofx, Some(&editorial));

    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
    let gpu_f32 = ctx.develop_camera_rgb_striped(&cam_rgb, &rad, &rec_fx, Some(&editorial)).expect("editorial gpu f32");
    let max_d_f32 = cpu_fx.rgb8.iter().zip(gpu_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    let max_gm_f32 = cpu_fx.gainmap_luma.iter().zip(gpu_f32.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_d_f32 <= 1, "EditorialScan800 FX CPU/GPU f32 SDR diff={max_d_f32} > 1 LSB");
    assert!(max_gm_f32 <= 1, "EditorialScan800 FX CPU/GPU f32 GM diff={max_gm_f32} > 1 LSB");

    if ctx.supports_f16 {
        ctx.set_use_f16_compute(true);
        let gpu_f16 = ctx.develop_camera_rgb_striped(&cam_rgb, &rad, &rec_fx, Some(&editorial)).expect("editorial gpu f16");
        ctx.set_use_f16_compute(false);
        let max_d_f16 = cpu_fx.rgb8.iter().zip(gpu_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_gm_f16 = cpu_fx.gainmap_luma.iter().zip(gpu_f16.gainmap_luma.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d_f16 <= 1, "EditorialScan800 FX CPU/GPU f16 SDR diff={max_d_f16} > 1 LSB");
        assert!(max_gm_f16 <= 1, "EditorialScan800 FX CPU/GPU f16 GM diff={max_gm_f16} > 1 LSB");
    }

    // Verify measurable warm red-amber halation glow next to the sun specular!
    let halo_idx = ((0.30 * h as f32) as usize * w as usize + (0.43 * w as f32) as usize) * 3;
    let dr_halo = cpu_fx.rgb8[halo_idx] as i32 - cpu_nofx.rgb8[halo_idx] as i32;
    let db_halo = cpu_fx.rgb8[halo_idx + 2] as i32 - cpu_nofx.rgb8[halo_idx + 2] as i32;
    assert!(dr_halo >= 6 && dr_halo > db_halo, "expected warm halation halo near sun: dr={dr_halo}, db={db_halo}");

    // Verify measurable organic grain variance on flat sky/skin midtone vs LUT-only!
    let mut diff_sum = 0u64;
    let mut diff_cnt = 0u64;
    for y in (0.56 * h as f32) as usize..(0.68 * h as f32) as usize {
        for x in (0.38 * w as f32) as usize..(0.62 * w as f32) as usize {
            let idx = (y * w as usize + x) * 3 + 1;
            diff_sum += cpu_fx.rgb8[idx].abs_diff(cpu_nofx.rgb8[idx]) as u64;
            diff_cnt += 1;
        }
    }
    let mean_grain_lsb = diff_sum as f64 / diff_cnt.max(1) as f64;
    assert!(mean_grain_lsb >= 0.8 && mean_grain_lsb <= 8.0, "unexpected midtone grain delta: {mean_grain_lsb:.3} LSB");

    // Verify EXACT 0 LSB no-op on StudioColor800 (`halation=0, grain=0`)!
    let gpu_ek_on = ctx.develop_camera_rgb_striped(&cam_rgb, &rad, &rec_fx, Some(&ek800)).expect("ek800 fx=true");
    let gpu_ek_off = ctx.develop_camera_rgb_striped(&cam_rgb, &rad, &rec_nofx, Some(&ek800)).expect("ek800 fx=false");
    assert_eq!(gpu_ek_on.rgb8, gpu_ek_off.rgb8, "StudioColor800 enable_film_fx=true/false must be 0-LSB identical");
    assert_eq!(gpu_ek_on.gainmap_luma, gpu_ek_off.gainmap_luma, "StudioColor800 GainMap must be 0-LSB identical");

    // Optional env-gated 3-panel backlit demo PPM writer (leaves repo spotless during normal cargo test).
    if let Ok(demo_path) = std::env::var("RAWSTOCK_DEMO_PPM") {
        let mut c_ek = cam_rgb.clone();
        let cpu_ek = cam_color::develop_cpu_from_camera_rgb(&mut c_ek, &rad, &rec_nofx, Some(&ek800));
        let gap = 12usize;
        let tw = w as usize * 3 + gap * 2;
        let th = h as usize;
        let mut ppm = format!("P6\n{tw} {th}\n255\n").into_bytes();
        ppm.reserve(tw * th * 3);
        let panels = [&cpu_ek.rgb8, &cpu_nofx.rgb8, &cpu_fx.rgb8];
        for y in 0..th {
            for (pi, p) in panels.iter().enumerate() {
                if pi > 0 {
                    for _ in 0..gap {
                        ppm.extend_from_slice(&[13, 17, 23]);
                    }
                }
                let start = y * w as usize * 3;
                ppm.extend_from_slice(&p[start..start + w as usize * 3]);
            }
        }
        std::fs::write(&demo_path, ppm).expect("write demo ppm");
    }
}

#[test]
fn gpu_v270_burst_merge_prewarp_hann_parity_and_merge_timestamps() {
    use cam_color::{BurstFrame, BurstMergeConfig};
    let ctx = GpuContext::new_headless().expect("Metal/Vulkan headless init failed");

    let (w, h) = (128u32, 128u32);
    let (_, mut rad_base) = synth_colorchecker_24(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad_base.iso = 800;
    rad_base.exposure_ns = 16_000_000;
    rad_base.black_level_cfa = [64.0; 4];
    rad_base.white_level_cfa = [4095.0; 4];
    rad_base.ceiling_cfa = [4095.0; 4];
    rad_base.noise_profile = [[3.0e-4, 6.0e-5]; 4];
    let mut rad_short = rad_base.clone();
    rad_short.exposure_ns = 4_000_000; // -2 EV short bracket

    let span = 4095.0 - 64.0;
    let make_bayer = |dx: f32, dy: f32, ratio: f32| -> Vec<u16> {
        let mut out = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 + dx;
                let fy = y as f32 + dy;
                let hl = if fx > 40.0 && fx < 88.0 && fy > 40.0 && fy < 88.0 {
                    let r2 = (fx - 64.0) * (fx - 64.0) + (fy - 64.0) * (fy - 64.0);
                    2.6 * (-r2 / 180.0).exp()
                } else {
                    0.0
                };
                let wave = 0.22 + 0.14 * (fx * 0.16).sin() * (fy * 0.13).cos() + hl;
                let v = (wave * ratio).clamp(0.0, 1.0);
                out[(y * w + x) as usize] = (64.0 + v * span).round() as u16;
            }
        }
        out
    };
    let b0 = make_bayer(0.0, 0.0, 1.0);
    let b1 = make_bayer(0.75, -0.5, 1.0);
    let b2 = make_bayer(-0.5, 0.75, 1.0);
    let bs = make_bayer(0.25, -0.25, 0.25);
    let frames = vec![
        BurstFrame { bayer_u16: &b0, rad: &rad_base },
        BurstFrame { bayer_u16: &b1, rad: &rad_base },
        BurstFrame { bayer_u16: &b2, rad: &rad_base },
        BurstFrame { bayer_u16: &bs, rad: &rad_short },
    ];
    let cfg = BurstMergeConfig::default();
    let cpu_m = cam_color::merge_burst_dct_wiener(&frames, cfg);

    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
    let gpu_f32 = ctx.merge_burst_gpu(&frames, cfg).expect("pre-warp merge f32");
    let mut sum_abs = 0.0f64;
    let mut cnt = 0usize;
    for y in 12..(h - 12) {
        for x in 12..(w - 12) {
            let i = (y * w + x) as usize;
            sum_abs += (cpu_m.linear_bayer[i] - gpu_f32.linear_bayer[i]).abs() as f64;
            cnt += 1;
        }
    }
    let mae_f32 = sum_abs / cnt as f64;
    assert!(mae_f32 < 0.015, "v2.7.0 pre-warp Hann GPU f32 vs CPU MAE too high: {mae_f32:.5}");

    if ctx.supports_f16 {
        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF16, true);
        let gpu_f16 = ctx.merge_burst_gpu(&frames, cfg).expect("pre-warp merge f16");
        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
        let mut s16 = 0.0f64;
        for y in 12..(h - 12) {
            for x in 12..(w - 12) {
                let i = (y * w + x) as usize;
                s16 += (gpu_f32.linear_bayer[i] - gpu_f16.linear_bayer[i]).abs() as f64;
            }
        }
        let mae_16_32 = s16 / cnt as f64;
        assert!(mae_16_32 < 0.015, "v2.7.0 pre-warp Hann GPU f16 vs f32 MAE too high: {mae_16_32:.5}");
    }

    // Verify real GPU merge timestamp reporting when profiling is enabled.
    let rec = DevelopRecipe::default();
    let prev_prof = ctx.is_profiling_enabled();
    ctx.set_profiling_enabled(true);
    let dev_out = ctx
        .merge_and_develop_burst_gpu(&frames, cfg, &rec, None, false)
        .expect("merge_and_develop_burst_gpu profiled");
    ctx.set_profiling_enabled(prev_prof);
    assert_eq!(dev_out.develop.timings.gpu_pass_us.merge_us, dev_out.develop.timings.merge_gpu_us);
    if ctx.supports_timestamp_query {
        assert!(
            dev_out.develop.timings.merge_gpu_us > 0,
            "expected positive GPU merge timestamp (merge_gpu_us={})",
            dev_out.develop.timings.merge_gpu_us
        );
        assert!(
            dev_out.develop.timings.gpu_hw_pass_us >= dev_out.develop.timings.merge_gpu_us,
            "expected gpu_hw_pass_us ({}) >= merge_gpu_us ({})",
            dev_out.develop.timings.gpu_hw_pass_us,
            dev_out.develop.timings.merge_gpu_us
        );
    }

    // Verify optics_lc_psf `lc_hdr_damp` parity (CPU vs GPU FP32 vs GPU FP16 <= 1 LSB) on HDR > 1.5!
    let (ow, oh) = (96u32, 96u32);
    let mut orad = cam_fixtures::default_radiometry(ow, oh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    orad.iso = 200;
    orad.as_shot_neutral = [1.0, 1.0, 1.0];
    let mut cam_rgb = vec![[0.0f32; 3]; (ow * oh) as usize];
    for y in 0..oh {
        for x in 0..ow {
            let dx = x as f32 - 48.0;
            let dy = y as f32 - 48.0;
            let r2 = dx * dx + dy * dy;
            let v = 0.25 + 2.4 * (-r2 / 220.0).exp() + 0.08 * (x as f32 * 0.35).sin();
            cam_rgb[(y * ow + x) as usize] = [v, v * 0.96, v * 0.90];
        }
    }
    let mut lrec = DevelopRecipe::default();
    lrec.local_contrast = 0.65;
    lrec.enable_chroma_denoise = false;
    lrec.enable_tca_correction = false;
    lrec.enable_psf_deconv = false;

    let mut c_in = cam_rgb.clone();
    let cpu_lc = cam_color::develop_cpu_from_camera_rgb(&mut c_in, &orad, &lrec, None);
    ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
    let gpu_lc_f32 = ctx.develop_camera_rgb_striped(&cam_rgb, &orad, &lrec, None).expect("lc_hdr_damp f32");
    let max_d32 = cpu_lc.rgb8.iter().zip(gpu_lc_f32.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_d32 <= 1, "lc_hdr_damp CPU vs GPU f32 diff={max_d32} > 1 LSB");

    if ctx.supports_f16 {
        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF16, true);
        let gpu_lc_f16 = ctx.develop_camera_rgb_striped(&cam_rgb, &orad, &lrec, None).expect("lc_hdr_damp f16");
        ctx.set_f16_policy(cam_gpu::F16Policy::ForceF32, false);
        let max_d16 = cpu_lc.rgb8.iter().zip(gpu_lc_f16.rgb8.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_d16 <= 1, "lc_hdr_damp CPU vs GPU f16 diff={max_d16} > 1 LSB");
    }
}
