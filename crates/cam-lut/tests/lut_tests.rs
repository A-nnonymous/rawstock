use cam_core::LogSpace;
use cam_lut::{
    apply_log_shaper, blend_luts, builtin_luts, pack_rgba16f, parse_cube, sample_tetrahedral,
    Lut3D,
};

#[test]
fn parses_32_cube_display_p3() {
    let n = 32usize;
    let mut txt = String::from("# DisplayP3\n# synthetic test\n\nLUT_3D_SIZE 32\r\n");
    let denom = (n - 1) as f32;
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                txt.push_str(&format!(
                    "{:.5} {:.5} {:.5}\r\n",
                    r as f32 / denom,
                    g as f32 / denom,
                    b as f32 / denom
                ));
            }
        }
    }
    let lut = parse_cube(txt.as_bytes(), "p3_32_test").unwrap();
    assert_eq!(lut.size, 32);
    assert_eq!(lut.detected_space, Some(cam_core::OutputColorSpace::DisplayP3));
    assert_eq!(pack_rgba16f(&lut).len(), 32 * 32 * 32 * 8);

    // Gray axis must stay strictly neutral through tetrahedral interpolation.
    for i in 0..=100 {
        let t = i as f32 / 100.0;
        let out = sample_tetrahedral(&lut, [t, t, t]);
        assert!((out[0] - t).abs() < 1e-5);
        assert!((out[1] - t).abs() < 1e-5);
        assert!((out[2] - t).abs() < 1e-5);
    }
}

#[test]
fn builtin_luts_monotonic_gray_ramp() {
    let luts = builtin_luts();
    assert_eq!(luts.len(), 4);
    for (_, lut) in &luts {
        let mut prev_lum = -1.0f32;
        for i in 0..=1024 {
            let t = i as f32 / 1024.0;
            let o = sample_tetrahedral(lut, [t, t, t]);
            let lum = 0.229 * o[0] + 0.691 * o[1] + 0.080 * o[2];
            assert!(
                lum + 1e-5 >= prev_lum,
                "LUT {} had gray inversion at {t}: {prev_lum} -> {lum}",
                lut.title
            );
            prev_lum = lum;
        }
    }
}

#[test]
fn adaptive_blend_and_log_shapers_work() {
    let a = Lut3D::identity(17, "A");
    let b = builtin_luts()[3].1.clone(); // Rawstock Ortho Mono 33^3
    let blended = blend_luts(&[(&a, 0.5), (&b, 0.5)], 33, "HalfMono").unwrap();
    let sample = sample_tetrahedral(&blended, [0.8, 0.2, 0.2]);
    assert!(sample[0] > sample[1] && sample[1] > 0.2);

    let apple = apply_log_shaper([0.18, 0.18, 0.18], LogSpace::AppleLog, None);
    let slog = apply_log_shaper([0.18, 0.18, 0.18], LogSpace::SLog3, None);
    let flog = apply_log_shaper([0.18, 0.18, 0.18], LogSpace::FLog2, None);
    for v in [apple[0], slog[0], flog[0]] {
        assert!(v > 0.3 && v < 0.7, "unexpected middle-gray log value {v}");
    }
}
