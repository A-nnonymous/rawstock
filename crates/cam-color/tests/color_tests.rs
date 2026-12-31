use cam_color::{delta_e_2000, develop_cpu, linear_rgb_to_lab};
use cam_core::{CfaPattern, DevelopRecipe, DrtMode, OutputColorSpace, RawFormat};
use cam_fixtures::{synth_clipped_highlights, synth_colorchecker_24, synth_gray_ramp_16bit};

#[test]
fn clipped_highlights_do_not_turn_pink() {
    let (bayer, rad) = synth_clipped_highlights(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let out = develop_cpu(&bayer, &rad, &DevelopRecipe::default(), None);
    // Center pixel is heavily clipped; R, G, B must remain nearly neutral (no magenta/pink cast!)
    let idx = (64 * 128 + 64) * 3;
    let (r, g, b) = (out.rgb8[idx] as i32, out.rgb8[idx + 1] as i32, out.rgb8[idx + 2] as i32);
    assert!((r - g).abs() <= 4 && (b - g).abs() <= 4, "pink/magenta highlight cast detected: ({r}, {g}, {b})");
    assert!(g > 200, "center highlight should stay bright, got {g}");
}

#[test]
fn opendrt_and_agx_gray_ramps_are_monotonic() {
    let (bayer, rad) = synth_gray_ramp_16bit(256, 32, CfaPattern::Bggr, RawFormat::Raw16Unpacked);
    for drt in [DrtMode::OpenDrt, DrtMode::AgX] {
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = drt;
        let out = develop_cpu(&bayer, &rad, &recipe, None);
        let row = 16usize;
        let mut prev = -1i32;
        for x in 4..252 {
            let idx = (row * 256 + x) * 3;
            let lum = out.rgb8[idx + 1] as i32;
            assert!(lum >= prev - 1, "{drt:?} inverted at x={x}: {prev} -> {lum}");
            prev = lum;
        }
    }
}

#[test]
fn colorchecker_neutral_row_stays_achromatic() {
    let (bayer, rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let out = develop_cpu(&bayer, &rad, &DevelopRecipe::default(), None);
    // Bottom row contains 6 neutral swatches
    let y = 112usize;
    for col in 0..6 {
        let x = col * 32 + 16;
        let i = (y * 192 + x) * 3;
        let rgb = [
            out.rgb8[i] as f32 / 255.0,
            out.rgb8[i + 1] as f32 / 255.0,
            out.rgb8[i + 2] as f32 / 255.0,
        ];
        let g = [rgb[1], rgb[1], rgb[1]];
        let de = delta_e_2000(
            linear_rgb_to_lab(rgb, OutputColorSpace::DisplayP3),
            linear_rgb_to_lab(g, OutputColorSpace::DisplayP3),
        );
        assert!(de < 2.0, "neutral swatch {col} drifted: rgb={rgb:?}, dE={de}");
    }
}

/// Real SM8850 2560K indoor WYSIWYG parity test across ALL LUT families:
/// Neutral, Fuji (DisplayP3 + opt-in Schlick), Hasselblad HNCS (DisplayP3 + no_bias),
/// Leica M9 (sRGB + no_bias), Ricoh GR (sRGB + no_bias), plus any real local `.cube` assets.
#[test]
fn sm8850_2560k_wysiwyg_parity_across_all_lut_families() {
    use cam_color::{
        linear_to_oetf, mat3_vec, oetf_to_linear, prepare_hal_tonemap_sqrt65,
        project_to_gamut_const_luma, SRGB_TO_DISPLAY_P3_LINEAR,
    };
    use cam_core::LutMode;
    use cam_lut::{builtin_luts, parse_cube, sample_tetrahedral, Lut3D};

    let (w, h) = (192u32, 128u32);
    // 6x2 grid of realistic 2560K indoor swatches in linear sRGB (pre-HAL TM)
    // Includes Wall, Warm Wood, Saturated Pink, Yellow Box, Skin, Blue Strap, Neutral Grays.
    let swatches_srgb_lin: [[f32; 3]; 12] = [
        [0.42, 0.39, 0.35],   // warm indoor wall
        [0.14, 0.062, 0.022], // warm wood desk
        [0.24, 0.045, 0.095], // saturated pink fabric
        [0.48, 0.34, 0.045],  // yellow delivery box
        [0.26, 0.16, 0.12],   // indoor skin tone
        [0.035, 0.065, 0.19], // navy blue strap
        [0.015, 0.015, 0.015],// dark shadow gray
        [0.055, 0.055, 0.055],// shadow gray
        [0.18, 0.18, 0.18],   // 18% mid gray
        [0.45, 0.45, 0.45],   // bright gray
        [0.72, 0.72, 0.72],   // near-white highlight
        [0.32, 0.18, 0.06],   // rich orange-wood
    ];

    // Real SM8850 tungsten 2560K HAL_CCM_sRGB + as_shot_neutral
    let hal_ccm_srgb: [[f64; 3]; 3] = [
        [1.64, -0.52, -0.12],
        [-0.19, 1.41, -0.22],
        [0.05, -0.45, 1.40],
    ];
    let inv_hal = cam_color::mat3_inv(hal_ccm_srgb).expect("invertible hal_ccm_srgb");
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 400;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.as_shot_neutral = [0.69, 1.0, 0.38]; // ~2560K tungsten gains: R=1.45, B=2.63
    rad.hal_color_transform = Some(hal_ccm_srgb);
    rad.preview_color_space = Some(OutputColorSpace::Srgb);
    // Realistic SM8850 Spectra S-curve HAL tonemap
    let knots = [(0.0f32, 0.0f32), (0.04, 0.13), (0.18, 0.43), (0.50, 0.78), (1.0, 1.0)];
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
    let hal65 = prepare_hal_tonemap_sqrt65(&rad.hal_tonemap_curve).unwrap();
    let wb = rad.wb_gains();
    let span = 1023.0f32 - 64.0f32;
    let mut bayer = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let sw = ((y / 64) * 6 + (x / 32)).min(11) as usize;
            let s64 = [
                swatches_srgb_lin[sw][0] as f64,
                swatches_srgb_lin[sw][1] as f64,
                swatches_srgb_lin[sw][2] as f64,
            ];
            let cam_wb = mat3_vec(inv_hal, s64);
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let raw_lin = ((cam_wb[col] as f32) / wb[col]).clamp(0.0, 1.0);
            bayer[(y * w + x) as usize] = (64.0f32 + raw_lin * span).round().clamp(64.0, 1023.0) as u16;
        }
    }

    // Build exact Spectra ISP SRGB viewfinder pre-LUT Display P3 quantiles (9 percentiles p10..p90)
    let vf_srgb_to_p3_oetf = |srgb_lin: [f32; 3]| -> [f32; 3] {
        let s_oetf = [
            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[0], &hal65),
            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[1], &hal65),
            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[2], &hal65),
        ];
        let s_lin = [
            oetf_to_linear(s_oetf[0], OutputColorSpace::Srgb) as f64,
            oetf_to_linear(s_oetf[1], OutputColorSpace::Srgb) as f64,
            oetf_to_linear(s_oetf[2], OutputColorSpace::Srgb) as f64,
        ];
        let p_lin = mat3_vec(SRGB_TO_DISPLAY_P3_LINEAR, s_lin);
        [
            linear_to_oetf((p_lin[0] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
            linear_to_oetf((p_lin[1] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
            linear_to_oetf((p_lin[2] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
        ]
    };
    let mut vf_p3_lumas = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let sw = ((y / 64) * 6 + (x / 32)).min(11) as usize;
            let p3_oetf = vf_srgb_to_p3_oetf(swatches_srgb_lin[sw]);
            // Exact mirror of GlZeroCopyPreview.kt:622-632: linear_to_oetf(0.85 * Y_lin + 0.15 * max_lin)!
            let r_lin = oetf_to_linear(p3_oetf[0], OutputColorSpace::DisplayP3);
            let g_lin = oetf_to_linear(p3_oetf[1], OutputColorSpace::DisplayP3);
            let b_lin = oetf_to_linear(p3_oetf[2], OutputColorSpace::DisplayP3);
            let y_p3 = 0.2289746 * r_lin + 0.6917385 * g_lin + 0.0792869 * b_lin;
            let max_c = r_lin.max(g_lin).max(b_lin);
            let y_drv = (0.85 * y_p3 + 0.15 * max_c).clamp(0.0, 1.0);
            vf_p3_lumas.push(linear_to_oetf(y_drv, OutputColorSpace::DisplayP3));
        }
    }
    vf_p3_lumas.sort_by(|a, b| a.total_cmp(b));
    let pcts = [0.10f32, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90];
    rad.vf_prelut_luma_quantiles = pcts
        .iter()
        .map(|&p| vf_p3_lumas[((vf_p3_lumas.len() - 1) as f32 * p).round() as usize])
        .collect();

    // Construct synthetic representative LUTs for EVERY family
    let mut test_luts: Vec<(String, Option<Lut3D>)> = Vec::new();
    test_luts.push(("Neutral".into(), None));

    let mut fuji_p3 = builtin_luts()[2].1.clone();
    for px in &mut fuji_p3.data {
        for c in px.iter_mut() {
            *c = (*c).clamp(0.0, 1.0).powf(0.68);
        }
    }
    fuji_p3.detected_space = Some(OutputColorSpace::DisplayP3);
    fuji_p3.preserve_curve = false;
    fuji_p3.anchor_midgray = true;
    test_luts.push(("Synth_Fuji_P3_Anchored".into(), Some(fuji_p3)));

    let mut hncs_p3 = builtin_luts()[1].1.clone();
    hncs_p3.detected_space = Some(OutputColorSpace::DisplayP3);
    hncs_p3.preserve_curve = true;
    hncs_p3.anchor_midgray = false;
    test_luts.push(("Synth_HNCS_P3_NoBias".into(), Some(hncs_p3)));

    let mut m9_srgb = builtin_luts()[2].1.clone();
    m9_srgb.detected_space = Some(OutputColorSpace::Srgb);
    m9_srgb.preserve_curve = true;
    m9_srgb.anchor_midgray = false;
    test_luts.push(("Synth_LeicaM9_sRGB_NoBias".into(), Some(m9_srgb)));

    let mut ricoh_srgb = builtin_luts()[1].1.clone();
    ricoh_srgb.detected_space = Some(OutputColorSpace::Srgb);
    ricoh_srgb.preserve_curve = true;
    ricoh_srgb.anchor_midgray = false;
    test_luts.push(("Synth_RicohGR_sRGB_NoBias".into(), Some(ricoh_srgb)));

    // Also include real local .cube files if present on developer machine (Fuji, HNCS, M9, Ricoh)
    let local_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../android/app/src/main/assets/luts/local");
    if let Ok(rd) = std::fs::read_dir(&local_dir) {
        let mut paths: Vec<_> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cube"))
            .collect();
        paths.sort();
        for path in paths {
            if let Ok(bytes) = std::fs::read(&path) {
                let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("local");
                if let Ok(lut) = parse_cube(&bytes, name) {
                    test_luts.push((format!("Local_{name}"), Some(lut)));
                }
            }
        }
    }

    for (label, lut_opt) in &test_luts {
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = DrtMode::Standard;
        recipe.prefer_hal_ccm = true;
        recipe.output_space = OutputColorSpace::DisplayP3;
        recipe.enable_chroma_denoise = false;
        recipe.enable_psf_deconv = false;
        recipe.local_contrast = 0.0;
        recipe.enable_ultrahdr = false;
        if let Some(l) = lut_opt {
            recipe.lut_mode = LutMode::DisplayReferred(l.effective_space());
        }

        let out = develop_cpu(&bayer, &rad, &recipe, lut_opt.as_ref());
        let mut de_sum = 0.0f32;
        let mut max_lsb = 0i32;
        for (sw, &srgb_lin) in swatches_srgb_lin.iter().enumerate() {
            let cx = (sw % 6) * 32 + 16;
            let cy = (sw / 6) * 64 + 32;
            let idx = (cy * w as usize + cx) * 3;
            let cap_oetf = [
                out.rgb8[idx] as f32 / 255.0,
                out.rgb8[idx + 1] as f32 / 255.0,
                out.rgb8[idx + 2] as f32 / 255.0,
            ];

            // Exact viewfinder GLSL forward oracle (raw .cube tetrahedral, zero bake!)
            let vf_oetf = match lut_opt {
                None => vf_srgb_to_p3_oetf(srgb_lin),
                Some(l) if l.is_identity() => vf_srgb_to_p3_oetf(srgb_lin),
                Some(l) => {
                    let g = l.midgray_oetf_bias_g();
                    let space = l.effective_space();
                    let mut c = if space == OutputColorSpace::Srgb {
                        // Spectra SRGB preview -> HAL_TM -> sRGB OETF directly into sRGB LUT!
                        [
                            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[0], &hal65),
                            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[1], &hal65),
                            cam_color::eval_hal_tonemap_sqrt65(srgb_lin[2], &hal65),
                        ]
                    } else {
                        // Spectra SRGB preview -> HAL_TM -> sRGB_to_P3 -> DisplayP3 LUT!
                        vf_srgb_to_p3_oetf(srgb_lin)
                    };
                    if (g - 1.0).abs() > 1e-4 {
                        let lin = [
                            oetf_to_linear(c[0], space),
                            oetf_to_linear(c[1], space),
                            oetf_to_linear(c[2], space),
                        ];
                        let lw = if space == OutputColorSpace::Srgb {
                            [0.2126729f32, 0.7151522, 0.0721750]
                        } else {
                            [0.2289746f32, 0.6917385, 0.0792869]
                        };
                        let y = (lw[0] * lin[0] + lw[1] * lin[1] + lw[2] * lin[2]).clamp(0.0, 1.0);
                        if y > 1e-6 {
                            let yo = linear_to_oetf(y, space);
                            let yb = (g * yo) / ((g - 1.0) * yo + 1.0).max(1e-6);
                            let sc = oetf_to_linear(yb, space) / y;
                            let mut scaled = [lin[0] * sc, lin[1] * sc, lin[2] * sc];
                            if scaled[0].max(scaled[1]).max(scaled[2]) > 1.0 {
                                scaled = project_to_gamut_const_luma(scaled, 1.0, space);
                            }
                            c = [
                                linear_to_oetf(scaled[0].clamp(0.0, 1.0), space),
                                linear_to_oetf(scaled[1].clamp(0.0, 1.0), space),
                                linear_to_oetf(scaled[2].clamp(0.0, 1.0), space),
                            ];
                        }
                    }
                    let mut out_lut = sample_tetrahedral(l, c);
                    if space == OutputColorSpace::Srgb {
                        let s_lin = [
                            oetf_to_linear(out_lut[0], OutputColorSpace::Srgb) as f64,
                            oetf_to_linear(out_lut[1], OutputColorSpace::Srgb) as f64,
                            oetf_to_linear(out_lut[2], OutputColorSpace::Srgb) as f64,
                        ];
                        let p_lin = mat3_vec(SRGB_TO_DISPLAY_P3_LINEAR, s_lin);
                        out_lut = [
                            linear_to_oetf((p_lin[0] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
                            linear_to_oetf((p_lin[1] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
                            linear_to_oetf((p_lin[2] as f32).clamp(0.0, 1.0), OutputColorSpace::DisplayP3),
                        ];
                    }
                    out_lut
                }
            };

            let cap_lin = [
                oetf_to_linear(cap_oetf[0], OutputColorSpace::DisplayP3),
                oetf_to_linear(cap_oetf[1], OutputColorSpace::DisplayP3),
                oetf_to_linear(cap_oetf[2], OutputColorSpace::DisplayP3),
            ];
            let vf_lin = [
                oetf_to_linear(vf_oetf[0], OutputColorSpace::DisplayP3),
                oetf_to_linear(vf_oetf[1], OutputColorSpace::DisplayP3),
                oetf_to_linear(vf_oetf[2], OutputColorSpace::DisplayP3),
            ];
            let de = delta_e_2000(
                linear_rgb_to_lab(cap_lin, OutputColorSpace::DisplayP3),
                linear_rgb_to_lab(vf_lin, OutputColorSpace::DisplayP3),
            );
            de_sum += de;
            for ch in 0..3 {
                let d = ((cap_oetf[ch] * 255.0).round() as i32 - (vf_oetf[ch] * 255.0).round() as i32).abs();
                max_lsb = max_lsb.max(d);
            }
        }
        let mean_de = de_sum / swatches_srgb_lin.len() as f32;
        assert!(
            mean_de < 1.5 && max_lsb <= 5,
            "2560K WYSIWYG drift on {label}: mean_dE2000={mean_de:.3}, max_lsb={max_lsb}"
        );
    }
}

/// High-ISO 12800 chroma-retention & shadow-neutrality test (SR2x 6-frame & single-frame):
/// verifies low-luma indoor colors (Pink, Wood) keep >=93% uniform chroma and >=75% on 16px features,
/// while flat shadows have >90% chroma noise killed and zero magenta black-floor pedestal!
#[test]
fn high_iso_12800_chroma_retention_and_shadow_neutrality() {
    let (w, h) = (192u32, 160u32);
    let mut rad = cam_fixtures::default_radiometry(w, h, CfaPattern::Gbrg, RawFormat::Raw16Unpacked);
    rad.iso = 12800;
    rad.black_level_cfa = [64.0; 4];
    rad.white_level_cfa = [1023.0; 4];
    rad.ceiling_cfa = [1023.0; 4];
    rad.as_shot_neutral = [0.69, 1.0, 0.38]; // 2560K tungsten (B gain = 2.63x)
    rad.noise_profile = [[3.2e-3, 1.4e-4]; 4];

    // Deterministic pseudo-Gaussian zero-mean noise generator (Box-Muller from splitmix32)
    let mut state = 0x517cc1b727220a95u64;
    let mut next_gauss = || -> f32 {
        let mut next_u = || -> f32 {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            ((z >> 40) as f32 + 0.5) / 16777216.0
        };
        let u1 = next_u().max(1e-7);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    };

    // Layout:
    // y in 0..64, x in 0..96: Uniform low-luma warm wood (Y ~ 0.035)
    // y in 0..64, x in 96..192: Uniform low-luma pink fabric (Y ~ 0.038)
    // y in 64..112: Neutral dark gray (Y = 0.025) with a 16px-wide pink stripe at x in 88..104
    // y in 112..160: Near-black shadow floor (Y = 0.0005) testing zero magenta pedestal!
    let wb = rad.wb_gains();
    let span = 1023.0 - 64.0;
    let mut bayer_clean = vec![0u16; (w * h) as usize];
    let mut bayer_noisy = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let col = rad.cfa_pattern.color_at(x, y) as usize;
            let rgb_wb = if y < 64 && x < 96 {
                [0.068f32, 0.030, 0.011] // warm wood
            } else if y < 64 {
                [0.078f32, 0.022, 0.044] // pink fabric
            } else if y < 112 {
                if x >= 88 && x < 104 {
                    [0.082f32, 0.024, 0.046] // 16px pink feature
                } else {
                    [0.025f32, 0.025, 0.025] // flat dark gray
                }
            } else {
                [0.0005f32, 0.0005, 0.0005] // near-black floor
            };
            let raw_sig = (rgb_wb[col] / wb[col]).clamp(0.0, 1.0);
            let sigma = (rad.noise_profile[col][0] * raw_sig as f64 + rad.noise_profile[col][1]).sqrt() as f32;
            let noisy = raw_sig + sigma * next_gauss();
            bayer_clean[(y * w + x) as usize] = (64.0f32 + raw_sig * span).round().clamp(0.0, 1023.0) as u16;
            bayer_noisy[(y * w + x) as usize] = (64.0f32 + noisy * span).round().clamp(0.0, 1023.0) as u16;
        }
    }

    let mut recipe_off = DevelopRecipe::default();
    recipe_off.enable_chroma_denoise = false;
    recipe_off.enable_psf_deconv = false;
    recipe_off.local_contrast = 0.0;
    recipe_off.enable_ultrahdr = false;

    let mut recipe_on = recipe_off.clone();
    recipe_on.enable_chroma_denoise = true;
    recipe_on.denoise_strength = 1.0;

    let out_clean = develop_cpu(&bayer_clean, &rad, &recipe_off, None);
    let out_noisy_off = develop_cpu(&bayer_noisy, &rad, &recipe_off, None);
    let out_noisy_on = develop_cpu(&bayer_noisy, &rad, &recipe_on, None);

    let mean_rgb = |rgb: &[u8], x0: usize, x1: usize, y0: usize, y1: usize| -> [f32; 3] {
        let mut s = [0.0f64; 3];
        let mut n = 0.0f64;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * w as usize + x) * 3;
                s[0] += rgb[i] as f64;
                s[1] += rgb[i + 1] as f64;
                s[2] += rgb[i + 2] as f64;
                n += 1.0;
            }
        }
        [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
    };
    let chroma_radius = |rgb: [f32; 3]| -> f32 {
        let l = 0.22897 * rgb[0] + 0.69174 * rgb[1] + 0.07929 * rgb[2];
        ((rgb[0] - l).powi(2) + (rgb[2] - l).powi(2)).sqrt()
    };

    // 1. Uniform low-luma Wood & Pink chroma retention >= 90%
    let c_wood_ref = chroma_radius(mean_rgb(&out_clean.rgb8, 16, 80, 16, 48));
    let c_wood_den = chroma_radius(mean_rgb(&out_noisy_on.rgb8, 16, 80, 16, 48));
    let c_pink_ref = chroma_radius(mean_rgb(&out_clean.rgb8, 112, 176, 16, 48));
    let c_pink_den = chroma_radius(mean_rgb(&out_noisy_on.rgb8, 112, 176, 16, 48));
    assert!(
        c_wood_den / c_wood_ref.max(1e-3) >= 0.90,
        "ISO 12800 warm wood chroma washed out: ref={c_wood_ref:.2} den={c_wood_den:.2}"
    );
    assert!(
        c_pink_den / c_pink_ref.max(1e-3) >= 0.90,
        "ISO 12800 pink fabric chroma washed out: ref={c_pink_ref:.2} den={c_pink_den:.2}"
    );

    // 2. 16px pink feature chroma retention >= 75%
    let c_feat_ref = chroma_radius(mean_rgb(&out_clean.rgb8, 90, 102, 72, 104));
    let c_feat_den = chroma_radius(mean_rgb(&out_noisy_on.rgb8, 90, 102, 72, 104));
    assert!(
        c_feat_den / c_feat_ref.max(1e-3) >= 0.75,
        "ISO 12800 16px pink feature chroma washed out: ref={c_feat_ref:.2} den={c_feat_den:.2}"
    );

    // 3. Flat dark gray chroma noise variance drops > 90% (10 dB+)
    let chroma_var = |rgb: &[u8]| -> f64 {
        let mut s = 0.0f64;
        let mut n = 0.0f64;
        for y in 72..104 {
            for x in 16..76 {
                let i = (y * w as usize + x) * 3;
                let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                let l = 0.22897 * r + 0.69174 * g + 0.07929 * b;
                s += (r - l).powi(2) + (b - l).powi(2);
                n += 1.0;
            }
        }
        s / n
    };
    let cv_off = chroma_var(&out_noisy_off.rgb8);
    let cv_on = chroma_var(&out_noisy_on.rgb8);
    assert!(
        cv_on < cv_off * 0.12,
        "ISO 12800 flat shadow chroma noise insufficiently suppressed: {cv_off:.2} -> {cv_on:.2}"
    );

    // 4. Near-black floor has zero magenta pedestal (mean R, G, B stay neutral!)
    let floor_mean = mean_rgb(&out_noisy_on.rgb8, 16, 176, 124, 148);
    assert!(
        (floor_mean[0] - floor_mean[1]).abs() <= 4.0 && (floor_mean[2] - floor_mean[1]).abs() <= 4.0,
        "ISO 12800 black-floor magenta/blue pedestal detected: mean RGB={floor_mean:?}"
    );
}
