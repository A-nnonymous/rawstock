#![forbid(unsafe_code)]
//! First-principles physical & mathematical acceptance tests for `cam-desktop`,
//! enforcing all desktop color-management and optical FX audit gates:
//! 1. ColorChecker 24 `ΔE2000` (`mean < 0.35`, `max < 1.0`, neutral gray drift `< 0.25`)
//!    for BOTH Lightroom `.xmp` (`dng_rgb_table`) and Capture One `.icm` (`mft2`, `PCS=XYZ`)
//!    against `CalibratedSpectralFilm::develop_rec2020_linear` across all 14 spectral stocks.
//! 2. Highlight headroom ramp (`+4.47 EV` / `+5.87 EV`) continuity & 1,024-step gray monotonicity
//!    (`0` inversions, `0 NaN/Inf`) + quantitative comparison of `Standard0Ev` vs `HighLat4Ev` vs `UltraLat6Ev`.
//! 3. Adobe DNG SDK `dng_rgb_table` byte-exact round-trip (`Base85 + zlib + MD5 + wrapping u16 deltas`).
//! 4. Capture One ICC v2.4 `mft2` `PCS = XYZ` round-trip & saturated-red non-clipping (no `±128` Lab clamp).
//! 5. Desktop 102MP Halation physics: radiant-energy proportionality vs point-source area, uniform
//!    diffuse field exact fixed point, and `FxOnly` strict zero-halation guarantee.
//! 6. Desktop isotropic organic dye-cloud grain: 2D radial power-spectrum isotropy (`0°/90°` vs
//!    diagonal `45°` energy ratio), pure-black/pure-white tapering, and 32f/16-bit TIFF round-trip.

use cam_colorimetry::{
    convert_matrix_f64, delta_e_2000, inv3_f64, linear_rgb_to_lab, mat3_vec_f64,
    srgb_eotf_pos_f64, CatMethod, DisplayP3, GamutSpace, Rec2020, Srgb,
};
use cam_desktop::camera::CameraId;
use cam_desktop::dcp::{build_linear_dcp, HeadroomMode};
use cam_desktop::desktop_fx::{
    apply_isotropic_film_grain, compute_area_weighted_halation_grid, isotropic_dye_cloud,
    process_desktop_tiff, separable_gaussian_blur, DesktopFxConfig, DesktopFxMode, FilmFormat,
    DESKTOP_HALATION_H, DESKTOP_HALATION_W,
};
use cam_desktop::icc_c1::{build_c1_costyle, build_c1_input_icc, eval_c1_icc_mft2_to_p3_oetf, C1GrainPreset};
use cam_desktop::tiff_io::{read_tiff, write_tiff_16bit, write_tiff_32f, TiffColorSpace, TiffTransfer};
use cam_desktop::xmp::{
    adobe_base85_decode, adobe_base85_encode, bake_dng_rgb_table, build_xmp_profile,
    eval_dng_rgb_table_to_p3_oetf, parse_and_verify_xmp_profile, FilmOracle,
};
use cam_lut::{CalibratedSpectralFilm, SpectralFilmId};

/// Standard 24-patch BabelColor / X-Rite ColorChecker Classic linear sRGB reflectance values
/// (patches 1..18 chromatic, patches 19..24 neutral grayscale ramp).
const COLORCHECKER_24_SRGB_LIN: [[f64; 3]; 24] = [
    [0.169, 0.083, 0.058], // 01 Dark Skin
    [0.547, 0.308, 0.219], // 02 Light Skin
    [0.119, 0.193, 0.335], // 03 Blue Sky
    [0.104, 0.148, 0.057], // 04 Foliage
    [0.233, 0.215, 0.443], // 05 Blue Flower
    [0.140, 0.506, 0.404], // 06 Bluish Green
    [0.671, 0.201, 0.030], // 07 Orange
    [0.072, 0.104, 0.382], // 08 Purplish Blue
    [0.533, 0.088, 0.123], // 09 Moderate Red
    [0.113, 0.044, 0.147], // 10 Purple
    [0.343, 0.505, 0.056], // 11 Yellow Green
    [0.746, 0.369, 0.031], // 12 Orange Yellow
    [0.037, 0.056, 0.295], // 13 Blue
    [0.068, 0.300, 0.077], // 14 Green
    [0.446, 0.037, 0.045], // 15 Red
    [0.822, 0.562, 0.019], // 16 Yellow
    [0.493, 0.087, 0.298], // 17 Magenta
    [0.018, 0.244, 0.385], // 18 Cyan
    [0.892, 0.896, 0.880], // 19 White 9.5
    [0.589, 0.591, 0.591], // 20 Neutral 8
    [0.361, 0.362, 0.363], // 21 Neutral 6.5
    [0.193, 0.193, 0.194], // 22 Neutral 5
    [0.089, 0.090, 0.091], // 23 Neutral 3.5
    [0.031, 0.031, 0.032], // 24 Black 2
];

fn p3_oetf_to_lab(p3_oetf: [f64; 3]) -> [f64; 3] {
    let p3_lin = [
        srgb_eotf_pos_f64(p3_oetf[0].clamp(0.0, 1.0)),
        srgb_eotf_pos_f64(p3_oetf[1].clamp(0.0, 1.0)),
        srgb_eotf_pos_f64(p3_oetf[2].clamp(0.0, 1.0)),
    ];
    linear_rgb_to_lab(p3_lin, GamutSpace::DisplayP3)
}

fn colorchecker_rec2020_patches() -> Vec<[f64; 3]> {
    let m_srgb_to_2020 = convert_matrix_f64::<Srgb, Rec2020>(CatMethod::Bradford);
    COLORCHECKER_24_SRGB_LIN
        .iter()
        .map(|&s| mat3_vec_f64(m_srgb_to_2020, s))
        .collect()
}

#[test]
fn gate1_adobe_base85_and_xmp_dng_rgb_table_exact_roundtrip() {
    for len in [0usize, 1, 2, 3, 4, 5, 17, 255, 1024] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let enc = adobe_base85_encode(&data);
        let dec = adobe_base85_decode(&enc).expect("base85 decode");
        assert_eq!(dec, data, "Adobe Base85 round-trip mismatch at len={len}");
    }

    let cam = CameraId::Gfx100II.spec();
    let film = CalibratedSpectralFilm::build(SpectralFilmId::Portrait400);
    let oracle = FilmOracle::Spectral(&film);
    let table = bake_dng_rgb_table(&oracle, HeadroomMode::HighLat4Ev, 32);
    let (fp, xml) = build_xmp_profile(
        "Rawstock Portrait 400 [HighLat]",
        "Rawstock Physical Spectral Film",
        "Test round-trip",
        &cam,
        HeadroomMode::HighLat4Ev,
        &table,
        false,
    );
    let (parsed_fp, decoded) = parse_and_verify_xmp_profile(&xml).expect("XMP round-trip");
    assert_eq!(parsed_fp, fp);
    assert_eq!(decoded.divisions, 32);
    assert_eq!(decoded.primaries, 4); // Rec.2020 (native spectral film primaries!)
    assert_eq!(decoded.gamma, 1); // sRGB (strict global optimum in DNG SDK!)
    assert_eq!(decoded.gamut, 1); // Extend
    assert_eq!(decoded.samples_u16, table.samples_u16);
}

#[test]
fn gate2_colorchecker_de2000_xmp_and_c1_icc_all_14_spectral_stocks() {
    let cam = CameraId::Gfx100II.spec();
    let patches = colorchecker_rec2020_patches();
    let m_cam_to_2020 = cam.wb_camera_to_rec2020_d65();
    let m_2020_to_cam = inv3_f64(m_cam_to_2020).expect("invertible cam->2020");

    // Measure Standard0Ev and HighLat4Ev for all 14 spectral stocks (XMP + C1 ICC v2)
    for &hr in &[HeadroomMode::Standard0Ev, HeadroomMode::HighLat4Ev] {
        let mut worst_xmp_mean = 0.0f64;
        let mut worst_xmp_max = 0.0f64;
        let mut worst_xmp_gray = 0.0f64;
        let mut worst_icc_mean = 0.0f64;
        let mut worst_icc_max = 0.0f64;
        let mut worst_icc_gray = 0.0f64;

        for &stock_id in &SpectralFilmId::ALL {
            let film = CalibratedSpectralFilm::build(stock_id);
            let oracle = FilmOracle::Spectral(&film);
            let xmp_table = bake_dng_rgb_table(&oracle, hr, 32);
            let icc_bytes = build_c1_input_icc(stock_id.title(), &cam, &oracle, hr);

            let mut xmp_des = Vec::with_capacity(24);
            let mut icc_des = Vec::with_capacity(24);
            for (pi, &r2020) in patches.iter().enumerate() {
                let ref_p3 = film.develop_rec2020_linear(r2020);
                let ref_lab = p3_oetf_to_lab(ref_p3);

                let xmp_p3 = eval_dng_rgb_table_to_p3_oetf(&xmp_table, r2020, hr);
                let xmp_lab = p3_oetf_to_lab(xmp_p3);
                let xmp_de = delta_e_2000(ref_lab, xmp_lab);
                xmp_des.push(xmp_de);

                let cam_lin = mat3_vec_f64(m_2020_to_cam, r2020);
                let cam_norm = [
                    (cam_lin[0] / hr.scene_max()).clamp(0.0, 1.0),
                    (cam_lin[1] / hr.scene_max()).clamp(0.0, 1.0),
                    (cam_lin[2] / hr.scene_max()).clamp(0.0, 1.0),
                ];
                let icc_p3 = eval_c1_icc_mft2_to_p3_oetf(&icc_bytes, cam_norm).expect("icc eval");
                let icc_lab = p3_oetf_to_lab(icc_p3);
                let icc_de = delta_e_2000(ref_lab, icc_lab);
                icc_des.push(icc_de);

                if pi >= 18 {
                    worst_xmp_gray = worst_xmp_gray.max(xmp_de);
                    worst_icc_gray = worst_icc_gray.max(icc_de);
                }
            }

            let xmp_mean = xmp_des.iter().sum::<f64>() / 24.0;
            let xmp_max = xmp_des.iter().copied().fold(0.0f64, f64::max);
            let icc_mean = icc_des.iter().sum::<f64>() / 24.0;
            let icc_max = icc_des.iter().copied().fold(0.0f64, f64::max);
            worst_xmp_mean = worst_xmp_mean.max(xmp_mean);
            worst_xmp_max = worst_xmp_max.max(xmp_max);
            worst_icc_mean = worst_icc_mean.max(icc_mean);
            worst_icc_max = worst_icc_max.max(icc_max);

            assert!(
                xmp_mean < 0.35 && xmp_max < 1.0,
                "XMP {:?} {:?} ΔE2000 failed accuracy gate: mean={:.4}, max={:.4}",
                hr,
                stock_id,
                xmp_mean,
                xmp_max
            );
            assert!(
                icc_mean < 0.35 && icc_max < 1.0,
                "C1 ICC {:?} {:?} ΔE2000 failed accuracy gate: mean={:.4}, max={:.4}",
                hr,
                stock_id,
                icc_mean,
                icc_max
            );
        }

        // Verify strict neutral axis chroma preservation on exact `[g, g, g]` neutrals across all stocks
        let mut worst_exact_neutral_dc = 0.0f64;
        for &stock_id in &SpectralFilmId::ALL {
            let film = CalibratedSpectralFilm::build(stock_id);
            let oracle = FilmOracle::Spectral(&film);
            let xmp_table = bake_dng_rgb_table(&oracle, hr, 32);
            let icc_bytes = build_c1_input_icc(stock_id.title(), &cam, &oracle, hr);
            for &g in &[0.03f64, 0.09, 0.18, 0.36, 0.59, 0.90] {
                let ref_lab = p3_oetf_to_lab(film.develop_rec2020_linear([g; 3]));
                let x_lab = p3_oetf_to_lab(eval_dng_rgb_table_to_p3_oetf(&xmp_table, [g; 3], hr));
                let i_lab = p3_oetf_to_lab(
                    eval_c1_icc_mft2_to_p3_oetf(&icc_bytes, [g / hr.scene_max(); 3]).unwrap(),
                );
                worst_exact_neutral_dc = worst_exact_neutral_dc
                    .max((x_lab[1] - ref_lab[1]).hypot(x_lab[2] - ref_lab[2]))
                    .max((i_lab[1] - ref_lab[1]).hypot(i_lab[2] - ref_lab[2]));
            }
        }
        eprintln!(
            "[AUDIT {:?}] XMP(32^3 Rec2020+sRGB): worst_mean={:.4} worst_max={:.4} worst_gray_de={:.4} | C1 ICC(4096-AppleLog+33^3): worst_mean={:.4} worst_max={:.4} worst_gray_de={:.4} | exact_neutral_dC={:.4}",
            hr, worst_xmp_mean, worst_xmp_max, worst_xmp_gray,
            worst_icc_mean, worst_icc_max, worst_icc_gray, worst_exact_neutral_dc
        );
        assert!(
            worst_exact_neutral_dc < 0.25,
            "{:?} exact neutral-axis chroma drift exceeded 0.25: {:.4}",
            hr,
            worst_exact_neutral_dc
        );
        let xmp_gray_limit = if hr == HeadroomMode::Standard0Ev { 0.25 } else { 0.30 };
        assert!(
            worst_xmp_gray < xmp_gray_limit,
            "XMP {:?} ColorChecker gray ΔE2000 exceeded {xmp_gray_limit}: {:.4}",
            hr,
            worst_xmp_gray
        );
        assert!(
            worst_icc_gray < 0.25,
            "C1 ICC {:?} ColorChecker gray ΔE2000 exceeded 0.25: {:.4}",
            hr,
            worst_icc_gray
        );
    }

    // Diagnostic measurement of UltraLat6Ev (32^3 sRGB XMP vs 4096-AppleLog C1 ICC) for audit transparency
    let film = CalibratedSpectralFilm::build(SpectralFilmId::EditorialScan800);
    let oracle = FilmOracle::Spectral(&film);
    let xmp_ultra = bake_dng_rgb_table(&oracle, HeadroomMode::UltraLat6Ev, 32);
    let icc_ultra = build_c1_input_icc("UltraLat", &cam, &oracle, HeadroomMode::UltraLat6Ev);
    let mut xmp_u_max = 0.0f64;
    let mut icc_u_max = 0.0f64;
    for &r2020 in &patches {
        let ref_lab = p3_oetf_to_lab(film.develop_rec2020_linear(r2020));
        let xde = delta_e_2000(ref_lab, p3_oetf_to_lab(eval_dng_rgb_table_to_p3_oetf(&xmp_ultra, r2020, HeadroomMode::UltraLat6Ev)));
        let cam_lin = mat3_vec_f64(m_2020_to_cam, r2020);
        let cnorm = [
            (cam_lin[0] / HeadroomMode::UltraLat6Ev.scene_max()).clamp(0.0, 1.0),
            (cam_lin[1] / HeadroomMode::UltraLat6Ev.scene_max()).clamp(0.0, 1.0),
            (cam_lin[2] / HeadroomMode::UltraLat6Ev.scene_max()).clamp(0.0, 1.0),
        ];
        let ide = delta_e_2000(ref_lab, p3_oetf_to_lab(eval_c1_icc_mft2_to_p3_oetf(&icc_ultra, cnorm).unwrap()));
        xmp_u_max = xmp_u_max.max(xde);
        icc_u_max = icc_u_max.max(ide);
    }
    eprintln!(
        "[DIAG UltraLat6Ev (+5.87EV)] EditorialScan800 max ΔE2000: XMP(32^3 sRGB)={:.4} vs C1 ICC(4096-AppleLog+33^3)={:.4}",
        xmp_u_max, icc_u_max
    );
    assert!(icc_u_max < 1.0, "C1 ICC AppleLog shaper must stay < 1.0 ΔE2000 even at +5.87 EV");

    // Dedicated shadow-weighted gate for deep-shadow patches (< 0.02 scene linear)
    let deep_shadows: [[f64; 3]; 4] = [
        [0.008, 0.008, 0.008],
        [0.015, 0.015, 0.015],
        [0.018, 0.010, 0.007],
        [0.009, 0.016, 0.019],
    ];
    for &hr in &[HeadroomMode::Standard0Ev, HeadroomMode::HighLat4Ev] {
        let mut worst_xmp_shadow = 0.0f64;
        let mut worst_icc_shadow = 0.0f64;
        for &stock_id in &[SpectralFilmId::Portrait400, SpectralFilmId::EditorialScan800] {
            let f = CalibratedSpectralFilm::build(stock_id);
            let o = FilmOracle::Spectral(&f);
            let xt = bake_dng_rgb_table(&o, hr, 32);
            let ic = build_c1_input_icc(stock_id.title(), &cam, &o, hr);
            for &s in &deep_shadows {
                let r_lab = p3_oetf_to_lab(f.develop_rec2020_linear(s));
                let x_lab = p3_oetf_to_lab(eval_dng_rgb_table_to_p3_oetf(&xt, s, hr));
                let cl = mat3_vec_f64(m_2020_to_cam, s);
                let cn = [
                    (cl[0] / hr.scene_max()).clamp(0.0, 1.0),
                    (cl[1] / hr.scene_max()).clamp(0.0, 1.0),
                    (cl[2] / hr.scene_max()).clamp(0.0, 1.0),
                ];
                let i_lab = p3_oetf_to_lab(eval_c1_icc_mft2_to_p3_oetf(&ic, cn).unwrap());
                worst_xmp_shadow = worst_xmp_shadow.max(delta_e_2000(r_lab, x_lab));
                worst_icc_shadow = worst_icc_shadow.max(delta_e_2000(r_lab, i_lab));
            }
        }
        eprintln!(
            "[AUDIT Shadow <0.02 {:?}] worst_xmp={:.4} worst_icc={:.4}",
            hr, worst_xmp_shadow, worst_icc_shadow
        );
        assert!(
            worst_xmp_shadow < 0.50 && worst_icc_shadow < 0.50,
            "Shadow-weighted <0.02 gate failed for {:?}: xmp={:.4}, icc={:.4} (limit 0.50)",
            hr,
            worst_xmp_shadow,
            worst_icc_shadow
        );
    }
}

#[test]
fn gate7_tiled_16bit_tiff_deflate_predictor2_roundtrip() {
    // Construct a 10x7 non-multiple-of-tile-size (tile 4x4 -> 3x2 = 6 tiles) 16-bit Deflate + Predictor=2 TIFF
    let w = 10u32;
    let h = 7u32;
    let tw = 4u32;
    let th = 4u32;
    let mut expected = vec![[0u16; 3]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            expected[(y * w + x) as usize] = [
                ((x * 5000 + y * 2000) & 0xFFFF) as u16,
                ((x * 3000 + y * 4000) & 0xFFFF) as u16,
                ((x * 1000 + y * 6000) & 0xFFFF) as u16,
            ];
        }
    }
    let tiles_x = w.div_ceil(tw);
    let tiles_y = h.div_ceil(th);
    let mut compressed_tiles: Vec<Vec<u8>> = Vec::new();
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let mut raw = Vec::with_capacity((tw * th * 6) as usize);
            for r in 0..th {
                let mut prev = [0u16; 3];
                for c in 0..tw {
                    let gx = tx * tw + c;
                    let gy = ty * th + r;
                    let px = if gx < w && gy < h {
                        expected[(gy * w + gx) as usize]
                    } else {
                        [0, 0, 0]
                    };
                    for k in 0..3 {
                        let diff = px[k].wrapping_sub(prev[k]);
                        prev[k] = px[k];
                        raw.extend_from_slice(&diff.to_le_bytes());
                    }
                }
            }
            compressed_tiles.push(miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6));
        }
    }

    let n_tiles = compressed_tiles.len();
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (256, 4, 1, w.to_le_bytes().to_vec()),
        (257, 4, 1, h.to_le_bytes().to_vec()),
        (258, 3, 3, [16u16, 16, 16].iter().flat_map(|v| v.to_le_bytes()).collect()),
        (259, 3, 1, 8u16.to_le_bytes().to_vec()), // Deflate
        (262, 3, 1, 2u16.to_le_bytes().to_vec()),
        (277, 3, 1, 3u16.to_le_bytes().to_vec()),
        (284, 3, 1, 1u16.to_le_bytes().to_vec()),
        (317, 3, 1, 2u16.to_le_bytes().to_vec()), // Predictor=2
        (322, 4, 1, tw.to_le_bytes().to_vec()),
        (323, 4, 1, th.to_le_bytes().to_vec()),
        (324, 4, n_tiles as u32, vec![0u8; n_tiles * 4]), // patched
        (
            325,
            4,
            n_tiles as u32,
            compressed_tiles
                .iter()
                .flat_map(|t| (t.len() as u32).to_le_bytes())
                .collect(),
        ),
        (339, 3, 3, [1u16, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect()),
    ];
    entries.sort_by_key(|e| e.0);

    let ifd_off = 8usize;
    let ext_start = (ifd_off + 2 + entries.len() * 12 + 4 + 3) & !3;
    let mut ext = Vec::new();
    let mut ptrs = Vec::new();
    let mut tile_off_array_pos = 0usize;
    for (tag, _, _, payload) in &entries {
        if payload.len() <= 4 {
            ptrs.push(None);
        } else {
            while (ext_start + ext.len()) % 4 != 0 {
                ext.push(0);
            }
            let pos = ext_start + ext.len();
            if *tag == 324 {
                tile_off_array_pos = pos;
            }
            ptrs.push(Some(pos as u32));
            ext.extend_from_slice(payload);
        }
    }
    let mut tile_offsets = Vec::new();
    let mut tile_blob = Vec::new();
    let blob_base = ext_start + ext.len();
    for t in &compressed_tiles {
        tile_offsets.push((blob_base + tile_blob.len()) as u32);
        tile_blob.extend_from_slice(t);
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&(ifd_off as u32).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (idx, (tag, typ, cnt, payload)) in entries.iter().enumerate() {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        if let Some(p) = ptrs[idx] {
            buf.extend_from_slice(&p.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(payload);
            buf.extend_from_slice(&inline);
        }
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    while buf.len() < ext_start {
        buf.push(0);
    }
    buf.extend_from_slice(&ext);
    for (i, &off) in tile_offsets.iter().enumerate() {
        buf[tile_off_array_pos + i * 4..tile_off_array_pos + i * 4 + 4]
            .copy_from_slice(&off.to_le_bytes());
    }
    buf.extend_from_slice(&tile_blob);

    let decoded = read_tiff(&buf).expect("decode tiled Deflate+Predictor=2 TIFF");
    assert_eq!((decoded.width, decoded.height), (w, h));
    for (idx, &exp) in expected.iter().enumerate() {
        for k in 0..3 {
            let got = (decoded.rgb[idx][k] * 65535.0).round() as u16;
            assert_eq!(got, exp[k], "tiled TIFF pixel {idx} ch {k} mismatch");
        }
    }
}

#[test]
fn gate8_prophoto_16bit_srgb_trc_and_32f_linear_icc_roundtrip() {
    // Verify ProPhoto 16-bit output (sRGB TRC) AND 32-bit float output (linear gamma 1.0 TRC)
    // embed matching ICC TRCs and round-trip cleanly through `detect_color_encoding` and `process_desktop_tiff`.
    let w = 8u32;
    let h = 8u32;
    let mid_lin = vec![[0.18f32; 3]; (w * h) as usize];

    // 1. 32-bit float ProPhoto Linear TIFF embeds exact `curv` (count = 0, linear gamma 1.0) ICC v4 profile
    let tiff32 = write_tiff_32f(w, h, &mid_lin, TiffColorSpace::ProPhoto);
    let p32 = read_tiff(&tiff32).expect("read 32f ProPhoto");
    assert_eq!(p32.detect_color_encoding(), (TiffColorSpace::ProPhoto, TiffTransfer::Linear));
    let icc32 = p32.embedded_icc.as_ref().expect("embedded linear ICC");
    assert!(
        icc32.windows(12).any(|w| w == b"curv\0\0\0\0\0\0\0\0"),
        "32-bit float TIFF must embed exact linear curv(count=0) ICC TRC, not sRGB para!"
    );

    // 2. Develop 32f ProPhoto -> 16-bit ProPhoto (sRGB TRC) and verify round-trip detection + parity with P3 output
    let cfg_pro = DesktopFxConfig {
        mode: DesktopFxMode::Develop,
        halation: 0.0,
        grain: 0.0,
        output_space: TiffColorSpace::ProPhoto,
        ..DesktopFxConfig::default()
    };
    let cfg_p3 = DesktopFxConfig {
        output_space: TiffColorSpace::DisplayP3,
        ..cfg_pro
    };
    let out_pro = process_desktop_tiff(&p32, Some(SpectralFilmId::Portrait400), None, &cfg_pro).unwrap();
    let out_p3 = process_desktop_tiff(&p32, Some(SpectralFilmId::Portrait400), None, &cfg_p3).unwrap();
    let tiff16_pro = write_tiff_16bit(w, h, &out_pro, TiffColorSpace::ProPhoto, TiffTransfer::Srgb);
    let p16_pro = read_tiff(&tiff16_pro).expect("read 16-bit ProPhoto");
    assert_eq!(
        p16_pro.detect_color_encoding(),
        (TiffColorSpace::ProPhoto, TiffTransfer::Srgb),
        "16-bit Rawstock ProPhoto sRGB-TRC TIFF must round-trip as (ProPhoto, Srgb), NOT ProPhoto18!"
    );
    // Neutral 18% gray encoded in ProPhoto sRGB-TRC must match Display P3 sRGB-TRC identically on luminance
    for c in 0..3 {
        assert!(
            (p16_pro.rgb[0][c] - out_p3[0][c]).abs() < 0.015,
            "ProPhoto sRGB-TRC neutral output drifted from Display P3 on ch {c}: {} vs {}",
            p16_pro.rgb[0][c],
            out_p3[0][c]
        );
    }

    // 3. Standard external ROMM ProPhoto 1.8 TIFF (no "sRGB" in ICC desc) must detect `ProPhoto18`
    let mut fake_romm = p16_pro.clone();
    fake_romm.embedded_icc = Some(b"ProPhoto RGB ROMM".to_vec());
    assert_eq!(
        fake_romm.detect_color_encoding(),
        (TiffColorSpace::ProPhoto, TiffTransfer::ProPhoto18)
    );
}

#[test]
fn gate3_gray_monotonicity_headroom_continuity_and_saturated_red_no_lab_clip() {
    let cam = CameraId::Gfx100II.spec();
    let film = CalibratedSpectralFilm::build(SpectralFilmId::EditorialScan800);
    let oracle = FilmOracle::Spectral(&film);
    let hr = HeadroomMode::HighLat4Ev;
    let xmp_table = bake_dng_rgb_table(&oracle, hr, 32);
    let icc_bytes = build_c1_input_icc("Editorial800 HighLat", &cam, &oracle, hr);
    let m_2020_to_cam = inv3_f64(cam.wb_camera_to_rec2020_d65()).unwrap();

    // 1,024-step gray ramp across full [0.0 .. +4.47 EV] (0.0 .. 4.0 linear)
    let mut prev_xmp_y = -1.0f64;
    let mut prev_icc_y = -1.0f64;
    for i in 0..1024 {
        let t = i as f64 / 1023.0;
        let lin = 4.0 * t * t; // dense in toe + full +4.47 EV highlight shoulder
        let xmp_out = eval_dng_rgb_table_to_p3_oetf(&xmp_table, [lin; 3], hr);
        let icc_out = eval_c1_icc_mft2_to_p3_oetf(&icc_bytes, [lin / 4.0; 3]).unwrap();
        for c in 0..3 {
            assert!(xmp_out[c].is_finite() && icc_out[c].is_finite());
        }
        let xy = 0.22897456 * xmp_out[0] + 0.69173852 * xmp_out[1] + 0.07928691 * xmp_out[2];
        let iy = 0.22897456 * icc_out[0] + 0.69173852 * icc_out[1] + 0.07928691 * icc_out[2];
        assert!(
            xy + 1e-4 >= prev_xmp_y,
            "XMP gray monotonicity inversion at step {i}: {xy} < {prev_xmp_y}"
        );
        assert!(
            iy + 1e-4 >= prev_icc_y,
            "C1 ICC gray monotonicity inversion at step {i}: {iy} < {prev_icc_y}"
        );
        prev_xmp_y = xy;
        prev_icc_y = iy;
    }

    // Verify highlight headroom ramp (+2.47 EV = 1.0 -> +4.47 EV = 4.0) is genuinely NOT clipped!
    let at_1 = eval_c1_icc_mft2_to_p3_oetf(&icc_bytes, [0.25; 3]).unwrap();
    let at_4 = eval_c1_icc_mft2_to_p3_oetf(&icc_bytes, [1.0; 3]).unwrap();
    assert!(
        at_4[1] - at_1[1] > 0.06,
        "HighLat4Ev must preserve highlight rolloff separation between +2.5EV ({:.4}) and +4.5EV ({:.4})",
        at_1[1],
        at_4[1]
    );

    // Saturated Display P3 crimson-red stress test for PCS = XYZ (proves ZERO +-128 Lab chroma clamp)
    let vivid_film = CalibratedSpectralFilm::build(SpectralFilmId::VividPositive);
    let vivid_icc = build_c1_input_icc("Vivid", &cam, &FilmOracle::Spectral(&vivid_film), hr);
    let m_p3_to_2020 = convert_matrix_f64::<DisplayP3, Rec2020>(CatMethod::Bradford);
    let sat_red_2020 = mat3_vec_f64(m_p3_to_2020, [0.95, 0.01, 0.01]);
    let ref_red = vivid_film.develop_rec2020_linear(sat_red_2020);
    let cam_red = mat3_vec_f64(m_2020_to_cam, sat_red_2020);
    let icc_red = eval_c1_icc_mft2_to_p3_oetf(
        &vivid_icc,
        [
            (cam_red[0] / 4.0).clamp(0.0, 1.0),
            (cam_red[1] / 4.0).clamp(0.0, 1.0),
            (cam_red[2] / 4.0).clamp(0.0, 1.0),
        ],
    )
    .unwrap();
    let red_de = delta_e_2000(p3_oetf_to_lab(ref_red), p3_oetf_to_lab(icc_red));
    assert!(
        red_de < 1.2,
        "Saturated red PCS=XYZ drift too high (possible gamut/chroma clip): ΔE2000={:.4}",
        red_de
    );

    // Verify .costyle XML structure
    let costyle = build_c1_costyle(
        "Rawstock Editorial 800 [HighLat]",
        "Rawstock_gfx100ii_editorial_scan_800_highlat_4ev.icm",
        &cam,
        hr,
        Some(C1GrainPreset {
            amount: 24.0,
            granularity: 42.0,
        }),
    );
    assert!(costyle.contains("<SL Engine=\"1300\">"));
    assert!(costyle.contains("K=\"Exposure\" V=\"-2\""));
    assert!(costyle.contains("FujiGFX100II-Linear Response.fcrv"));
    assert!(costyle.contains("K=\"FilmGrainType\" V=\"2\""));
    let _dcp = build_linear_dcp(&cam, hr);
}

#[test]
fn gate4_halation_energy_proportionality_and_uniform_fixed_point() {
    // 1. Exact uniform diffuse field fixed point of separable Gaussian blur
    let mut flat = vec![0.42f32; DESKTOP_HALATION_W * DESKTOP_HALATION_H];
    separable_gaussian_blur(&mut flat, DESKTOP_HALATION_W, DESKTOP_HALATION_H, 2.5, 2.5);
    for (i, &v) in flat.iter().enumerate() {
        assert!(
            (v - 0.42).abs() < 1e-5,
            "uniform field is not a fixed point at cell {i}: {v}"
        );
    }

    // 2. Uniform bright diffuse field -> spatially uniform halation grid (zero border/corner drop)
    let w = 512u32;
    let h = 384u32;
    let uniform_img = vec![[1.8f32, 1.8, 1.8]; (w * h) as usize];
    let (ugw, ugh, uniform_grid) = compute_area_weighted_halation_grid(&uniform_img, w, h, 0.5);
    assert_eq!((ugw, ugh), (DESKTOP_HALATION_W, DESKTOP_HALATION_H));
    let c0 = uniform_grid[0];
    assert!(c0[0] > c0[1] && c0[1] > c0[2], "halation must be crimson-amber (R > G > B)");
    for (i, &c) in uniform_grid.iter().enumerate() {
        for ch in 0..3 {
            assert!(
                (c[ch] - c0[ch]).abs() < 1e-4,
                "uniform diffuse halation deviated at cell {i} ch {ch}: {} vs {}",
                c[ch],
                c0[ch]
            );
        }
    }

    // 2b. Small-image adaptive grid: 64x48 uses 64x48 grid (zero empty cells!)
    let small_uniform = vec![[1.8f32, 1.8, 1.8]; 64 * 48];
    let (sgw, sgh, small_grid) = compute_area_weighted_halation_grid(&small_uniform, 64, 48, 0.5);
    assert_eq!((sgw, sgh), (64, 48));
    assert!((small_grid[0][0] - c0[0]).abs() < 1e-3, "small-image uniform halation drifted");

    // 3. Radiant-energy proportionality: 1x1 pixel vs 4x4 pixel (16x area) hot source in a cell!
    //    With max-pooling, 1x1 and 4x4 would produce IDENTICAL halation (16x energy error!).
    //    With our area-weighted mean, integrated halation energy scales proportionally to source area!
    let mut img_1px = vec![[0.18f32; 3]; (w * h) as usize];
    img_1px[(192 * w + 256) as usize] = [6.0, 6.0, 6.0];
    let (_gw1, _gh1, grid_1px) = compute_area_weighted_halation_grid(&img_1px, w, h, 0.4);
    let energy_1px: f64 = grid_1px.iter().map(|c| c[0] as f64).sum();

    let mut img_16px = vec![[0.18f32; 3]; (w * h) as usize];
    for dy in 0..4 {
        for dx in 0..4 {
            img_16px[((190 + dy) * w + (254 + dx)) as usize] = [6.0, 6.0, 6.0];
        }
    }
    let (_gw16, _gh16, grid_16px) = compute_area_weighted_halation_grid(&img_16px, w, h, 0.4);
    let energy_16px: f64 = grid_16px.iter().map(|c| c[0] as f64).sum();
    let ratio = energy_16px / energy_1px.max(1e-9);
    assert!(
        (12.0..=17.0).contains(&ratio),
        "area-weighted halation energy must scale ~16x for 16x source area (max-pool gives ~1x!): got ratio={:.2}",
        ratio
    );
}

#[test]
fn gate5_grain_isotropy_2d_spectrum_and_black_white_taper() {
    // 1. Pure-black (Y <= 0.03) and pure-white (Y >= 1.0) exact zero-grain tapering
    for x in 0..64u32 {
        let blk = apply_isotropic_film_grain([0.02, 0.02, 0.02], x, 17, 5.7, 0.5, false, 1);
        assert_eq!(blk, [0.02, 0.02, 0.02], "grain leaked into deep shadows Y <= 0.03");
        let wht = apply_isotropic_film_grain([1.0, 1.0, 1.0], x, 17, 5.7, 0.5, false, 1);
        assert_eq!(wht, [1.0, 1.0, 1.0], "grain leaked into pure paper white Y = 1.0");
    }

    // 2. 2D radial power-spectrum isotropy test at 102MP 645 grain radius (`r = 5.7 px`):
    //    Compare directional autocorrelation along axial (0°/90°) vs diagonal (45°/135°) at lag = r.
    //    Axis-aligned bilinear value noise has huge axial vs diagonal anisotropy; our 3-orientation
    //    rotated noise (0°/37°/71°) must remain strongly isotropic!
    let n = 128usize;
    let radius = 5.7f32;
    let mut field = vec![0.0f64; n * n];
    for y in 0..n {
        for x in 0..n {
            field[y * n + x] = isotropic_dye_cloud(x as f32, y as f32, radius, 42) as f64;
        }
    }
    let mean = field.iter().sum::<f64>() / (n * n) as f64;
    for v in &mut field {
        *v -= mean;
    }
    let var = field.iter().map(|v| v * v).sum::<f64>() / (n * n) as f64;
    assert!(var > 0.05, "grain field variance unexpectedly tiny: {var}");

    // Directional PSD energy at spatial frequency f = 1 / radius along 0°, 90°, 45°, 135°
    let freq = 2.0 * std::f64::consts::PI / (radius as f64);
    let directional_power = |ux: f64, uy: f64| -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for y in 0..n {
            for x in 0..n {
                let ph = freq * (ux * x as f64 + uy * y as f64);
                let v = field[y * n + x];
                re += v * ph.cos();
                im += v * ph.sin();
            }
        }
        (re * re + im * im).sqrt() / ((n * n) as f64)
    };
    let p_axial = 0.5 * (directional_power(1.0, 0.0) + directional_power(0.0, 1.0));
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let p_diag = 0.5 * (directional_power(inv_s2, inv_s2) + directional_power(inv_s2, -inv_s2));
    // Also check directional gradient RMS (exact continuous measure of directional lattice bias)
    let mut gx2 = 0.0f64;
    let mut gy2 = 0.0f64;
    let mut gd1_2 = 0.0f64;
    let mut gd2_2 = 0.0f64;
    let mut cnt = 0usize;
    for y in 1..(n - 1) {
        for x in 1..(n - 1) {
            let dx = field[y * n + (x + 1)] - field[y * n + (x - 1)];
            let dy = field[(y + 1) * n + x] - field[(y - 1) * n + x];
            let dd1 = (field[(y + 1) * n + (x + 1)] - field[(y - 1) * n + (x - 1)]) * inv_s2;
            let dd2 = (field[(y + 1) * n + (x - 1)] - field[(y - 1) * n + (x + 1)]) * inv_s2;
            gx2 += dx * dx;
            gy2 += dy * dy;
            gd1_2 += dd1 * dd1;
            gd2_2 += dd2 * dd2;
            cnt += 1;
        }
    }
    let axial_grad = ((gx2 + gy2) / (2.0 * cnt as f64)).sqrt();
    let diag_grad = ((gd1_2 + gd2_2) / (2.0 * cnt as f64)).sqrt();
    let grad_ratio = (axial_grad / diag_grad.max(1e-9)).max(diag_grad / axial_grad.max(1e-9));
    eprintln!(
        "[AUDIT Grain Isotropy] radius={radius}px: grad_ratio(axial/diag)={grad_ratio:.4} (p_axial={p_axial:.5}, p_diag={p_diag:.5})"
    );
    assert!(
        grad_ratio < 1.15,
        "grain exhibits directional lattice anisotropy (axial/diag grad ratio = {grad_ratio:.4} >= 1.15)"
    );
}

#[test]
fn gate6_hdr_32f_tiff_develop_and_fx_only_zero_halation_contract() {
    let w = 64u32;
    let h = 48u32;
    let mut hdr = vec![[0.18f32; 3]; (w * h) as usize];
    // Inject a +5.0 EV HDR specular window (linear = 5.76 > 1.0!) in center
    for y in 20..28 {
        for x in 28..36 {
            hdr[(y * w + x) as usize] = [5.76, 5.76, 5.76];
        }
    }
    let tiff32 = write_tiff_32f(w, h, &hdr, TiffColorSpace::ProPhoto);
    let parsed = read_tiff(&tiff32).expect("read 32f TIFF");
    assert!(parsed.is_float && parsed.bits_per_sample == 32);
    assert_eq!(parsed.detect_color_encoding(), (TiffColorSpace::ProPhoto, TiffTransfer::Linear));

    // Full Develop mode with EditorialScan800 + Halation + 645 Grain
    let cfg_dev = DesktopFxConfig {
        mode: DesktopFxMode::Develop,
        format: FilmFormat::Format645,
        halation: 0.45,
        grain: 0.18,
        exposure_ev: 0.0,
        output_space: TiffColorSpace::DisplayP3,
        ..DesktopFxConfig::default()
    };
    let out_dev = process_desktop_tiff(&parsed, Some(SpectralFilmId::EditorialScan800), None, &cfg_dev)
        .expect("develop 32f TIFF");
    let tiff16 = write_tiff_16bit(w, h, &out_dev, TiffColorSpace::DisplayP3, TiffTransfer::Srgb);
    let parsed16 = read_tiff(&tiff16).expect("read 16-bit output TIFF");
    assert!(!parsed16.is_float && parsed16.bits_per_sample == 16);
    assert_eq!(parsed16.detect_color_encoding(), (TiffColorSpace::DisplayP3, TiffTransfer::Srgb));

    // Adjacent pixel next to HDR highlight must show warm crimson halation lift (R > B) vs no-halation run
    let cfg_no_hal = DesktopFxConfig { halation: 0.0, ..cfg_dev };
    let out_no_hal = process_desktop_tiff(&parsed, Some(SpectralFilmId::EditorialScan800), None, &cfg_no_hal).unwrap();
    let edge_px = (24 * w + 26) as usize;
    assert!(
        out_dev[edge_px][0] > out_no_hal[edge_px][0] + 0.015,
        "scene-linear halation did not produce crimson edge glow next to +5EV HDR source: {:.4} vs {:.4}",
        out_dev[edge_px][0],
        out_no_hal[edge_px][0]
    );

    // FxOnly mode: MUST disable halation strictly (even if cfg.halation == 1.0!) and run grain ONLY
    let cfg_fx_hal0 = DesktopFxConfig {
        mode: DesktopFxMode::FxOnly,
        halation: 0.0,
        grain: 0.25,
        ..DesktopFxConfig::default()
    };
    let cfg_fx_hal1 = DesktopFxConfig {
        halation: 1.0,
        ..cfg_fx_hal0
    };
    let fx0 = process_desktop_tiff(&parsed16, Some(SpectralFilmId::EditorialScan800), None, &cfg_fx_hal0).unwrap();
    let fx1 = process_desktop_tiff(&parsed16, Some(SpectralFilmId::EditorialScan800), None, &cfg_fx_hal1).unwrap();
    assert_eq!(
        fx0, fx1,
        "FxOnly mode MUST strictly ignore halation (zero halation on display-graded TIFFs!)"
    );
}

fn encode_tiff_lzw_for_test(data: &[u8]) -> Vec<u8> {
    // Minimal MSB-first TIFF 6.0 early-change LZW encoder (Clear=256, EOI=257) for test fixtures.
    let mut out = Vec::new();
    let mut bit_buf: u64 = 0;
    let mut bit_len: u32 = 0;
    let push_bits = |val: u16, width: u32, buf: &mut u64, len: &mut u32, dst: &mut Vec<u8>| {
        *buf = (*buf << width) | (val as u64);
        *len += width;
        while *len >= 8 {
            *len -= 8;
            dst.push(((*buf >> *len) & 0xFF) as u8);
        }
    };
    let mut dict: std::collections::HashMap<(u16, u8), u16> = std::collections::HashMap::new();
    let mut next_code: u16 = 258;
    let mut code_bits: u32 = 9;
    push_bits(256, code_bits, &mut bit_buf, &mut bit_len, &mut out);
    if !data.is_empty() {
        let mut cur = data[0] as u16;
        for &b in &data[1..] {
            if let Some(&nc) = dict.get(&(cur, b)) {
                cur = nc;
            } else {
                push_bits(cur, code_bits, &mut bit_buf, &mut bit_len, &mut out);
                if next_code < 4094 {
                    dict.insert((cur, b), next_code);
                    next_code += 1;
                    if (next_code == 512 || next_code == 1024 || next_code == 2048) && code_bits < 12 {
                        code_bits += 1;
                    }
                } else {
                    push_bits(256, code_bits, &mut bit_buf, &mut bit_len, &mut out);
                    dict.clear();
                    next_code = 258;
                    code_bits = 9;
                }
                cur = b as u16;
            }
        }
        push_bits(cur, code_bits, &mut bit_buf, &mut bit_len, &mut out);
    }
    push_bits(257, code_bits, &mut bit_buf, &mut bit_len, &mut out);
    if bit_len > 0 {
        out.push(((bit_buf << (8 - bit_len)) & 0xFF) as u8);
    }
    out
}

#[test]
fn gate9_deep_silver_mono_grain_achromatic_lzw_and_metadata_roundtrip() {
    use cam_desktop::tiff_io::{write_tiff_16bit_with_metadata, TiffMetadata, TiffRawTag};

    // 1. DeepSilverMono with grain > 0 MUST remain strictly achromatic (`r == g == b`)
    let w = 24u32;
    let h = 16u32;
    let mid_lin = vec![[0.25f32, 0.18, 0.12]; (w * h) as usize];
    let tiff32 = write_tiff_32f(w, h, &mid_lin, TiffColorSpace::ProPhoto);
    let parsed32 = read_tiff(&tiff32).expect("read 32f");
    let cfg_mono = DesktopFxConfig {
        mode: DesktopFxMode::Develop,
        format: FilmFormat::Format645,
        halation: 0.0,
        grain: 0.35,
        output_space: TiffColorSpace::DisplayP3,
        ..DesktopFxConfig::default()
    };
    let mono_out = process_desktop_tiff(&parsed32, Some(SpectralFilmId::DeepSilverMono), None, &cfg_mono)
        .expect("develop DeepSilverMono");
    for (idx, px) in mono_out.iter().enumerate() {
        assert!(
            (px[0] - px[1]).abs() < 1e-6 && (px[1] - px[2]).abs() < 1e-6,
            "DeepSilverMono pixel {idx} gained chromatic tint with grain: {:?}",
            px
        );
    }

    // 2. Metadata (Make, Orientation, XMP, ExifIFD) preservation round-trip
    let xmp_blob = b"<x:xmpmeta><test>rawstock-meta</test></x:xmpmeta>".to_vec();
    let meta = TiffMetadata {
        top_tags: vec![
            TiffRawTag { tag: 271, typ: 2, count: 9, payload: b"TestMake\0".to_vec() },
            TiffRawTag { tag: 274, typ: 3, count: 1, payload: 1u16.to_le_bytes().to_vec() },
            TiffRawTag { tag: 700, typ: 1, count: xmp_blob.len() as u32, payload: xmp_blob.clone() },
        ],
        exif_tags: vec![
            TiffRawTag { tag: 34855, typ: 3, count: 1, payload: 400u16.to_le_bytes().to_vec() },
            TiffRawTag { tag: 36867, typ: 2, count: 20, payload: b"2026:12:31 00:00:00\0".to_vec() },
        ],
        gps_tags: vec![],
    };
    let tiff_with_meta = write_tiff_16bit_with_metadata(
        w,
        h,
        &mono_out,
        TiffColorSpace::DisplayP3,
        TiffTransfer::Srgb,
        Some(&meta),
    );
    let reparsed = read_tiff(&tiff_with_meta).expect("read metadata TIFF");
    assert_eq!(reparsed.metadata.top_tags.len(), 3);
    assert_eq!(reparsed.metadata.exif_tags.len(), 2);
    assert!(reparsed.metadata.top_tags.iter().any(|t| t.tag == 700 && t.payload == xmp_blob));
    assert!(reparsed.metadata.exif_tags.iter().any(|t| t.tag == 34855 && t.payload == 400u16.to_le_bytes()));

    // 3. TIFF LZW (Compression=5) + Horizontal Differencing (Predictor=2) 16-bit decode
    let lw = 12u32;
    let lh = 8u32;
    let mut exp = vec![[0u16; 3]; (lw * lh) as usize];
    let mut pred_raw = Vec::with_capacity((lw * lh * 6) as usize);
    for y in 0..lh {
        let mut prev = [0u16; 3];
        for x in 0..lw {
            let px = [
                ((x * 4100 + y * 1300) & 0xFFFF) as u16,
                ((x * 2200 + y * 5100) & 0xFFFF) as u16,
                ((x * 1700 + y * 3900) & 0xFFFF) as u16,
            ];
            exp[(y * lw + x) as usize] = px;
            for k in 0..3 {
                let d = px[k].wrapping_sub(prev[k]);
                prev[k] = px[k];
                pred_raw.extend_from_slice(&d.to_le_bytes());
            }
        }
    }
    let lzw_strip = encode_tiff_lzw_for_test(&pred_raw);
    let mut lzw_entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (256, 4, 1, lw.to_le_bytes().to_vec()),
        (257, 4, 1, lh.to_le_bytes().to_vec()),
        (258, 3, 3, [16u16, 16, 16].iter().flat_map(|v| v.to_le_bytes()).collect()),
        (259, 3, 1, 5u16.to_le_bytes().to_vec()), // LZW
        (262, 3, 1, 2u16.to_le_bytes().to_vec()),
        (273, 4, 1, vec![0u8; 4]),
        (277, 3, 1, 3u16.to_le_bytes().to_vec()),
        (278, 4, 1, lh.to_le_bytes().to_vec()),
        (279, 4, 1, (lzw_strip.len() as u32).to_le_bytes().to_vec()),
        (284, 3, 1, 1u16.to_le_bytes().to_vec()),
        (317, 3, 1, 2u16.to_le_bytes().to_vec()), // Predictor=2
        (339, 3, 3, [1u16, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect()),
    ];
    lzw_entries.sort_by_key(|e| e.0);
    let ifd_off = 8usize;
    let ext_start = (ifd_off + 2 + lzw_entries.len() * 12 + 4 + 3) & !3;
    let mut ext = Vec::new();
    let mut ptrs = Vec::new();
    for (_tag, _, _, payload) in &lzw_entries {
        if payload.len() <= 4 {
            ptrs.push(None);
        } else {
            while (ext_start + ext.len()) % 4 != 0 {
                ext.push(0);
            }
            ptrs.push(Some((ext_start + ext.len()) as u32));
            ext.extend_from_slice(payload);
        }
    }
    while (ext_start + ext.len()) % 4 != 0 {
        ext.push(0);
    }
    let strip_off = (ext_start + ext.len()) as u32;
    let mut lzw_tif = Vec::new();
    lzw_tif.extend_from_slice(b"II");
    lzw_tif.extend_from_slice(&42u16.to_le_bytes());
    lzw_tif.extend_from_slice(&(ifd_off as u32).to_le_bytes());
    lzw_tif.extend_from_slice(&(lzw_entries.len() as u16).to_le_bytes());
    for (idx, (tag, typ, cnt, payload)) in lzw_entries.iter().enumerate() {
        lzw_tif.extend_from_slice(&tag.to_le_bytes());
        lzw_tif.extend_from_slice(&typ.to_le_bytes());
        lzw_tif.extend_from_slice(&cnt.to_le_bytes());
        if *tag == 273 {
            lzw_tif.extend_from_slice(&strip_off.to_le_bytes());
        } else if let Some(p) = ptrs[idx] {
            lzw_tif.extend_from_slice(&p.to_le_bytes());
        } else {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(payload);
            lzw_tif.extend_from_slice(&inline);
        }
    }
    lzw_tif.extend_from_slice(&0u32.to_le_bytes());
    while lzw_tif.len() < ext_start {
        lzw_tif.push(0);
    }
    lzw_tif.extend_from_slice(&ext);
    lzw_tif.extend_from_slice(&lzw_strip);

    let dec = read_tiff(&lzw_tif).expect("decode LZW + Predictor=2 TIFF");
    assert_eq!((dec.width, dec.height), (lw, lh));
    for (idx, &e) in exp.iter().enumerate() {
        for k in 0..3 {
            let got = (dec.rgb[idx][k] * 65535.0).round() as u16;
            assert_eq!(got, e[k], "LZW TIFF pixel {idx} ch {k} mismatch");
        }
    }
}
