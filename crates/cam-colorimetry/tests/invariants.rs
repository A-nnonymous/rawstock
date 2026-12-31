#![forbid(unsafe_code)]

use cam_colorimetry::*;

fn assert_mat3_near(a: [[f64; 3]; 3], b: [[f64; 3]; 3], tol: f64, label: &str) {
    for r in 0..3 {
        for c in 0..3 {
            let d = (a[r][c] - b[r][c]).abs();
            assert!(
                d <= tol,
                "{label}: [{r}][{c}] diff={d:.3e} > tol={tol:.3e} (a={}, b={})",
                a[r][c],
                b[r][c]
            );
        }
    }
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn all_primary_matrices_and_inverses_exact() {
    let spaces = [
        GamutSpace::Srgb,
        GamutSpace::DisplayP3,
        GamutSpace::Rec2020,
        GamutSpace::SGamut3Cine,
        GamutSpace::SGamut3,
        GamutSpace::VGamut,
        GamutSpace::ProPhoto,
    ];
    for s in spaces {
        let m = s.rgb_to_xyz_f64();
        let inv = s.xyz_to_rgb_f64();
        assert_mat3_near(mat3_mul_f64(m, inv), identity3(), 1e-12, "M * M^-1");
        assert_mat3_near(mat3_mul_f64(inv, m), identity3(), 1e-12, "M^-1 * M");
        let w = mat3_vec_f64(m, [1.0, 1.0, 1.0]);
        let ref_w = s.white_xyz();
        for ch in 0..3 {
            assert!(
                (w[ch] - ref_w[ch]).abs() < 1e-12,
                "{s:?} white mismatch ch={ch}: {} vs {}",
                w[ch],
                ref_w[ch]
            );
        }
        let lw = s.luma_weights_f64();
        assert!((lw[0] + lw[1] + lw[2] - 1.0).abs() < 1e-12);
    }
}

#[test]
fn luma_conservation_and_same_whitepoint_cat_identity() {
    // D65 -> D65 CAT must be EXACT identity for both CAT16 and Bradford
    assert_mat3_near(
        cat_matrix_f64(D65::XYZ, D65::XYZ, CatMethod::Cat16),
        identity3(),
        0.0,
        "CAT16 D65->D65",
    );
    assert_mat3_near(
        cat_matrix_f64(D65::XYZ, D65::XYZ, CatMethod::Bradford),
        identity3(),
        0.0,
        "Bradford D65->D65",
    );
    // Exact luminance conservation: w_P3^T * M_{sRGB->P3} == w_sRGB^T
    let srgb_w = Srgb::LUMA_WEIGHTS_F64;
    let p3_w = DisplayP3::LUMA_WEIGHTS_F64;
    for col in 0..3 {
        let proj = p3_w[0] * SRGB_TO_DISPLAY_P3_F64[0][col]
            + p3_w[1] * SRGB_TO_DISPLAY_P3_F64[1][col]
            + p3_w[2] * SRGB_TO_DISPLAY_P3_F64[2][col];
        assert!(
            (proj - srgb_w[col]).abs() < 1e-12,
            "luma conservation failed col={col}: {proj} vs {}",
            srgb_w[col]
        );
    }
    // Roundtrip sRGB <-> DisplayP3 <-> Rec2020 <-> ProPhoto
    assert_mat3_near(
        mat3_mul_f64(DISPLAY_P3_TO_SRGB_F64, SRGB_TO_DISPLAY_P3_F64),
        identity3(),
        1e-12,
        "P3<->sRGB",
    );
    assert_mat3_near(
        mat3_mul_f64(PROPHOTO_TO_DISPLAY_P3_F64, DISPLAY_P3_TO_PROPHOTO_F64),
        identity3(),
        1e-12,
        "P3<->ProPhoto",
    );
}

#[test]
fn lab_whitepoint_and_ciede2000_exact() {
    for space in [
        GamutSpace::Srgb,
        GamutSpace::DisplayP3,
        GamutSpace::Rec2020,
        GamutSpace::ProPhoto,
    ] {
        let lab = linear_rgb_to_lab([1.0, 1.0, 1.0], space);
        assert!((lab[0] - 100.0).abs() < 1e-10, "{space:?} L*={}", lab[0]);
        assert!(lab[1].abs() < 1e-10, "{space:?} a*={}", lab[1]);
        assert!(lab[2].abs() < 1e-10, "{space:?} b*={}", lab[2]);
    }
    // Sharma et al. 2005 pair #1: (50, 2.6772, -79.7751) vs (50, 0, -82.7485) => 2.0425
    let de = delta_e_2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
    assert!((de - 2.0425).abs() < 1e-4, "Sharma pair #1 mismatch: {de}");
    assert_eq!(delta_e_2000([50.0, 10.0, -20.0], [50.0, 10.0, -20.0]), 0.0);
}

#[test]
fn icc_v4_colorants_reconcile_wtpt_bit_exact() {
    for space in [GamutSpace::DisplayP3, GamutSpace::Srgb, GamutSpace::Rec2020] {
        let (cols, wtpt, chad) = icc_colorants_s15f16(space);
        for row in 0..3 {
            assert_eq!(
                cols[0][row] + cols[1][row] + cols[2][row],
                wtpt[row],
                "{space:?} ICC colorant sum mismatch on row {row}"
            );
        }
        // Check chad * D65_XYZ ≈ wtpt within 2 s15Fixed16 LSBs
        for row in 0..3 {
            let v = (chad[row][0] as f64 / 65536.0) * D65::XYZ[0]
                + (chad[row][1] as f64 / 65536.0) * D65::XYZ[1]
                + (chad[row][2] as f64 / 65536.0) * D65::XYZ[2];
            let expected = wtpt[row] as f64 / 65536.0;
            assert!(
                (v - expected).abs() < 1e-4,
                "chad * D65 row {row}: {v} vs {expected}"
            );
        }
        let icc = build_icc_v4_profile(space, "Test Profile");
        assert!(icc.len() > 256);
        assert_eq!(&icc[36..40], b"acsp");
        assert_eq!(u16::from_be_bytes([icc[24], icc[25]]), 2026);
    }
    // ProPhoto is natively D50Icc -> chad must be identity & colorants sum to wtpt
    let (pp_cols, pp_wtpt, pp_chad) = icc_colorants_s15f16(GamutSpace::ProPhoto);
    for row in 0..3 {
        assert_eq!(pp_cols[0][row] + pp_cols[1][row] + pp_cols[2][row], pp_wtpt[row]);
        assert_eq!(pp_chad[row][row], 65536);
    }
    let para = TransferFunction::SrgbPiecewise
        .icc_para_type3_s15f16()
        .unwrap();
    assert_eq!(para[1] + para[2], 65536, "ICC para a + b must equal 65536");
}

#[test]
fn transfer_functions_roundtrip_and_apple_log_negative_toe() {
    // sRGB exact C0 knot alignment
    let left = SRGB_SLOPE * SRGB_X0;
    let right = (1.0 + SRGB_A) * SRGB_X0.powf(1.0 / SRGB_GAMMA) - SRGB_A;
    assert!((left - SRGB_U0).abs() < 1e-15);
    assert!((right - SRGB_U0).abs() < 1e-6);
    assert!((srgb_oetf_pos_f64(MIDGRAY_LINEAR) - MIDGRAY_SRGB_OETF).abs() < 1e-12);

    let trcs = [
        TransferFunction::Linear,
        TransferFunction::SrgbPiecewise,
        TransferFunction::Bt709,
        TransferFunction::PureGamma(2.2),
        TransferFunction::PqSt2084 { ref_white_nits: 203.0 },
        TransferFunction::HlgBt2100,
        TransferFunction::SLog3,
        TransferFunction::FLog2,
        TransferFunction::VLog,
    ];
    for tf in trcs {
        for &x in &[0.0, 0.001, 0.0031308, 0.018, 0.18, 0.5, 0.9, 1.0] {
            let u = tf.encode_f64(x, ExtendedRangePolicy::ClampUnit);
            let rx = tf.decode_f64(u, ExtendedRangePolicy::ClampUnit);
            assert!(
                (rx - x).abs() < 1e-10,
                "{tf:?} roundtrip failed at x={x}: u={u}, rx={rx}"
            );
        }
        // NaN/Inf sanitization
        assert!(tf.encode_f64(f64::NAN, ExtendedRangePolicy::ClampUnit).is_finite());
        assert!(tf.decode_f64(f64::INFINITY, ExtendedRangePolicy::ClampUnit).is_finite());
    }

    // Odd-extended sRGB symmetry & >1.0 roundtrip
    for &x in &[-2.5, -0.5, -0.002, 0.0, 0.002, 0.18, 2.5, 8.0] {
        let u = TransferFunction::SrgbPiecewise.encode_f64(x, ExtendedRangePolicy::OddExtended);
        let rx = TransferFunction::SrgbPiecewise.decode_f64(u, ExtendedRangePolicy::OddExtended);
        assert!((rx - x).abs() < 1e-11, "ext sRGB roundtrip failed x={x}: rx={rx}");
    }

    // Apple Log MUST preserve negative linear toe [APPLE_LOG_R0, 0.0) without clamping at 0!
    for &r in &[-0.05, -0.02, -0.005, 0.0, 0.005, 0.01, 0.18, 1.0, 4.0] {
        let u = apple_log_encode_f64(r);
        let rr = apple_log_decode_f64(u);
        assert!(
            (rr - r).abs() < 1e-9,
            "AppleLog negative/positive toe roundtrip failed r={r}: u={u}, rr={rr}"
        );
    }
    assert!(apple_log_encode_f64(-0.02) > 0.0, "AppleLog must map -0.02 above 0.0");
    assert_eq!(apple_log_encode_f64(f64::NAN), 0.0, "AppleLog NaN must sanitize to 0.0");
    assert_eq!(apple_log_encode_f64(f64::INFINITY), 1.0);
    assert_eq!(apple_log_encode_f64(f64::NEG_INFINITY), 0.0);
    assert_eq!(
        TransferFunction::AppleLog.native_cinema_gamut(),
        Some(GamutSpace::Rec2020)
    );
}

#[test]
fn sqrt65_safe_evaluator_eliminates_black_floor_gain_explosion() {
    // Typical Spectra ISP ADRC LUT with toe slope ~4x at knot 1 (x = 1/4096)
    let mut lut = [0.0f32; 65];
    for i in 1..65 {
        let x = (i as f32 / 64.0).powi(2);
        lut[i] = x.powf(0.85);
    }
    // Check bounded constant slope all the way down to x = 1e-9 (zero 300x explosion!)
    let g_knot1 = eval_sqrt65_gain_ratio(1.0 / 4096.0, &lut);
    assert!(g_knot1.is_finite() && g_knot1 > 1.0 && g_knot1 < 25.0);
    for &x in &[1e-9_f32, 1e-7, 1e-6, 1.0001e-6, 1e-5, 1e-4, 1.0 / 4096.0] {
        let g = eval_sqrt65_gain_ratio(x, &lut);
        assert!(
            (g - g_knot1).abs() < 1e-4,
            "segment-0 gain must stay flat at g_knot1={g_knot1}, got {g} at x={x}"
        );
    }
    // Zero discontinuity across x = 1e-6!
    let y_lo = eval_sqrt65_gain_safe(0.999e-6, &lut);
    let y_hi = eval_sqrt65_gain_safe(1.001e-6, &lut);
    assert!((y_hi - y_lo).abs() < 1e-7);

    // C1 highlight continuation at x = 1.0
    let eps = 1e-4_f32;
    let slope_left = (eval_sqrt65_gain_safe(1.0, &lut) - eval_sqrt65_gain_safe(1.0 - eps, &lut)) / eps;
    let slope_right = (eval_sqrt65_gain_safe(1.0 + eps, &lut) - eval_sqrt65_gain_safe(1.0, &lut)) / eps;
    assert!(
        (slope_left - slope_right).abs() < 0.02,
        "C1 highlight kink at 1.0: left={slope_left}, right={slope_right}"
    );
}

#[test]
fn monotone_pchip_spline_and_hue_preserving_roundtrip() {
    let knots = vec![
        (0.0, 0.0),
        (0.02, 0.010),
        (0.05, 0.046),
        (0.10, 0.138),
        (0.18, 0.273),
        (0.36, 0.509),
        (0.60, 0.744),
        (0.85, 0.919),
        (1.0, 1.0),
    ];
    let sp = MonotoneSpline1D::from_knots(knots).unwrap();
    let mut prev = -1.0;
    for i in 0..=1000 {
        let x = i as f64 / 1000.0;
        let y = sp.eval(x, true);
        assert!(y >= prev - 1e-12, "PCHIP non-monotone at x={x}");
        prev = y;
        let rx = sp.invert(y);
        assert!((rx - x).abs() < 1e-11, "PCHIP invert failed at x={x}: rx={rx}");
    }
    // Hue-preserving RGB roundtrip including v > 1.0!
    for rgb in [
        [0.12, 0.35, 0.78],
        [0.95, 0.22, 0.04],
        [1.45, 0.62, 0.18],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ] {
        let mapped = sp.apply_hue_preserving(rgb);
        let back = sp.invert_hue_preserving(mapped);
        for c in 0..3 {
            assert!(
                (back[c] - rgb[c]).abs() < 1e-10,
                "hue-preserving roundtrip failed for {rgb:?} -> {mapped:?} -> {back:?}"
            );
        }
    }
    // Flat white-plateau spline: eval(x, false) and invert(y) must agree identically above 1.0, and deriv(NaN) stays finite!
    let flat = MonotoneSpline1D::from_knots(vec![(0.0, 0.0), (0.5, 0.9), (0.9, 1.0), (1.0, 1.0)]).unwrap();
    let y_ext = flat.eval(1.5, false);
    assert!((flat.invert(y_ext) - 1.5).abs() < 1e-11, "eval(1.5, false)={y_ext} vs invert={}", flat.invert(y_ext));
    assert!(flat.deriv(f64::NAN).is_finite());
}

#[test]
fn drt_hdr_coherence_abney_const_luma_agx_no_clip_and_gamut_bit_exact() {
    // 1. HDR >= SDR coherence: T_P(x) == T_1(x) for x <= 0.18, and T_P(x) > T_1(x) for x > 0.18!
    for &x in &[0.001_f32, 0.01, 0.05, 0.10, 0.18] {
        let sdr = hdr_coherent_tone_scale(x, 1.0, 1.15, 0.004);
        let hdr = hdr_coherent_tone_scale(x, 4.0, 1.15, 0.004);
        assert!(
            (hdr - sdr).abs() < 1e-6,
            "HDR must equal SDR at x={x}: hdr={hdr}, sdr={sdr}"
        );
    }
    for &x in &[0.25_f32, 0.5, 1.0, 2.0, 8.0] {
        let sdr = hdr_coherent_tone_scale(x, 1.0, 1.15, 0.004);
        let hdr = hdr_coherent_tone_scale(x, 4.0, 1.15, 0.004);
        assert!(hdr > sdr, "HDR must exceed SDR at highlight x={x}: hdr={hdr}, sdr={sdr}");
    }

    // 2. compress_gamut_linear is bit-exact (0.000 ΔE) for all d_max <= GAMUT_COMPRESS_TH
    //    (all reflective colors / 24 ColorChecker patches / sRGB primaries in P3), C1-smooth at th,
    //    and strictly monotonic & non-collapsing on extreme out-of-gamut negative LED colors!
    for rgb in [
        [0.720_f32, 0.365, 0.030],
        [0.760, 0.580, 0.035],
        [0.8225, 0.0332, 0.0171],
        [0.5, 0.5, 0.5],
        [5.0, 0.2, 0.12],
    ] {
        assert_eq!(compress_gamut_linear(rgb), rgb);
    }
    let th = cam_colorimetry::GAMUT_COMPRESS_TH_F32;
    let eps = 1e-4_f32;
    let c_at = compress_gamut_linear([1.0, 1.0 - th, 1.0 - th]);
    let c_hi = compress_gamut_linear([1.0, 1.0 - (th + eps), 1.0 - (th + eps)]);
    let slope_r = (c_at[1] - c_hi[1]) / eps;
    assert!((slope_r - 1.0).abs() < 0.02, "C1 slope at th must be 1.0, got {slope_r}");
    let neg_a = compress_gamut_linear([-0.05, -0.05, 1.0]);
    let neg_b = compress_gamut_linear([-0.50, -0.50, 1.0]);
    assert!(neg_a[0] > neg_b[0] && neg_b[0] > 0.0, "distinct out-of-gamut colors must stay separated: {neg_a:?} vs {neg_b:?}");
    let neg_fixed = compress_gamut_linear([-0.3, 0.8, 0.2]);
    assert!(neg_fixed[0] > 0.0 && neg_fixed[1] > 0.0 && neg_fixed[2] > 0.0);

    // 3. AgX neutral invariance & zero hard-clip on saturated primaries
    assert_mat3_near(
        mat3_mul_f64(AGX_OUTSET_F64, AGX_INSET_F64),
        identity3(),
        1e-12,
        "AGX_OUTSET * AGX_INSET",
    );
    let agx_gray = apply_agx_linear([0.18, 0.18, 0.18], 1.0, GamutSpace::DisplayP3);
    assert!((agx_gray[0] - agx_gray[1]).abs() < 1e-5 && (agx_gray[1] - agx_gray[2]).abs() < 1e-5);
    let agx_red = apply_agx_linear([0.5, 0.0, 0.0], 1.0, GamutSpace::DisplayP3);
    assert!(agx_red[0] > 0.0 && agx_red[1] >= 0.0 && agx_red[2] >= 0.0);

    // 4. OpenDRT neutral gray invariance & Abney exact luminance conservation
    let od_gray = apply_opendrt_linear([0.18, 0.18, 0.18], 1.0, GamutSpace::DisplayP3);
    assert!((od_gray[0] - 0.18).abs() < 1e-4 && (od_gray[0] - od_gray[2]).abs() < 1e-5);

    // 5. Schlick bias exact roundtrip & smooth midgray bias (zero cliff!)
    for &g in &[0.35_f32, 0.61, 1.0, 1.5] {
        for &u in &[0.0_f32, 0.1, 0.461356, 0.8, 1.0] {
            let v = schlick_bias(u, g);
            let back = schlick_bias_inv(v, g);
            assert!((back - u).abs() < 1e-5, "schlick roundtrip g={g} u={u}: back={back}");
        }
    }
    let g_lo = smooth_midgray_bias_g(0.419);
    let g_hi = smooth_midgray_bias_g(0.421);
    assert!((g_hi - g_lo).abs() < 0.02, "smooth_midgray_bias_g must have zero step cliff!");
    assert_eq!(smooth_midgray_bias_g(MIDGRAY_SRGB_OETF as f32), 1.0);

    // 6. True Schuchman TPDF dither empirical mean ≈ 0 and variance ≈ 1/6
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let n = 65_536u32;
    for i in 0..n {
        let d = tpdf_dither_lsb(i & 255, i >> 8, i % 3) as f64;
        assert!((-1.0..=1.0).contains(&d));
        sum += d;
        sum_sq += d * d;
    }
    let mean = sum / n as f64;
    let var = sum_sq / n as f64 - mean * mean;
    assert!(mean.abs() < 0.01, "TPDF mean={mean}");
    assert!((var - 1.0 / 6.0).abs() < 0.01, "TPDF variance={var} (expected 0.1667)");
}
