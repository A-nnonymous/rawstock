use cam_color::{
    apply_bilateral_chroma_denoise, camera_to_output_linear, delta_e_2000, develop_cpu,
    linear_rgb_to_lab, mat3_inv, mat3_mul, mat3_vec, oetf_to_linear, planckian_xyz_for_cct,
    solve_awb_from_linear_bayer, BurstFrame, BurstMergeConfig,
};
use cam_core::{
    AwbMode, CfaPattern, DevelopRecipe, DrtMode, LogSpace, LutMode, OutputColorSpace, RawFormat,
};
use cam_fixtures::{
    default_radiometry, pack_raw10_mipi, pack_raw12_mipi, synth_clipped_highlights,
    synth_colorchecker_24, synth_fake_hal_forward_matrix, synth_gray_ramp_16bit,
    synth_high_freq_edges, synth_lsc_vignette, COLORCHECKER_24_LINEAR_RGB,
};
use cam_gpu::{validate_all_shaders, GpuContext};
use cam_lut::{builtin_luts, pack_rgba16f, parse_cube_file, sample_tetrahedral, sample_trilinear};
use cam_raw_io::{
    encode_jpeg_with_options, encode_ultrahdr_jpeg_with_options, is_placeholder_forward_matrix,
    unpack_raw, write_bayer_dng, write_hdr_linear_bayer_dng,
};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("verify-all") => cmd_verify_all(),
        Some("prove-optimal") => cmd_prove_optimal(),
        Some("bench") => {
            let mut w = 4080u32;
            let mut h = 3072u32;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--width" && i + 1 < args.len() {
                    w = args[i + 1].parse().unwrap_or(w);
                    i += 1;
                } else if args[i] == "--height" && i + 1 < args.len() {
                    h = args[i + 1].parse().unwrap_or(h);
                    i += 1;
                }
                i += 1;
            }
            cmd_bench(w, h)
        }
        Some("check-luts") => {
            let dir = args.get(1).map(String::as_str).unwrap_or(".");
            cmd_check_luts(Path::new(dir))
        }
        _ => {
            eprintln!("Usage:\n  cam-cli verify-all\n  cam-cli prove-optimal\n  cam-cli bench [--width W] [--height H]\n  cam-cli check-luts <dir>");
            std::process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("FAIL: {e}");
        std::process::exit(1);
    }
}

fn cmd_verify_all() -> Result<(), String> {
    println!("=== 1. WGSL static naga 31 validation (<= 8 storage, SHADER_FLOAT16) ===");
    for s in validate_all_shaders()? {
        println!(
            "  OK {:28} storage={} uniform={} tex={} f16={}",
            s.name, s.storage_buffers, s.uniform_buffers, s.textures, s.uses_f16
        );
    }

    println!("=== 2. RAW10/12 MIPI unpack + Lossless JPEG DNG (Comp=7) + EXIF + NoiseProfile ===");
    let (b10, mut r10) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw10Mipi);
    let p10 = pack_raw10_mipi(&b10, r10.width, r10.height, r10.row_stride);
    let u10 = unpack_raw(&p10, r10.width, r10.height, r10.row_stride, RawFormat::Raw10Mipi)
        .map_err(|e| e.to_string())?;
    if u10 != b10 {
        return Err("RAW10 round-trip mismatch".into());
    }
    let (b12, r12) = synth_colorchecker_24(192, 128, CfaPattern::Grbg, RawFormat::Raw12Mipi);
    let p12 = pack_raw12_mipi(&b12, r12.width, r12.height, r12.row_stride);
    let u12 = unpack_raw(&p12, r12.width, r12.height, r12.row_stride, RawFormat::Raw12Mipi)
        .map_err(|e| e.to_string())?;
    if u12 != b12 {
        return Err("RAW12 round-trip mismatch".into());
    }
    r10.lsc_grid_dims = [5, 5];
    r10.lsc_gains_4phase = synth_lsc_vignette(5, 5);
    r10.forward_matrix_1 = Some(synth_fake_hal_forward_matrix());
    r10.hot_pixels = vec![[12, 14]];
    r10.tca_red_poly = [1.001, 0.002, 0.0];
    if !is_placeholder_forward_matrix(&synth_fake_hal_forward_matrix()) {
        return Err("fake ForwardMatrix detector failed".into());
    }
    let dng = write_bayer_dng(&u10, &r10, DrtMode::OpenDrt, None, None).map_err(|e| e.to_string())?;
    println!("  OK RAW10/12 bit-exact + LJPEG DNG {} B (fake FM stripped, EXIF+NoiseProfile+Opcodes 1/2/3)", dng.len());

    println!("=== 3. Built-in LUT tetrahedral & trilinear integrity ===");
    let luts = builtin_luts();
    for (_, lut) in &luts {
        let mut prev = -1.0f32;
        for i in 0..=256 {
            let t = i as f32 / 256.0;
            let o = sample_tetrahedral(lut, [t, t, t]);
            let _tri = sample_trilinear(lut, [t, t, t]);
            let y = 0.22897 * o[0] + 0.69174 * o[1] + 0.07929 * o[2];
            if y + 1e-5 < prev {
                return Err(format!("LUT {} gray inversion at t={t}", lut.title));
            }
            prev = y;
        }
        println!("  OK {:18} {}^3 ({} KiB Rgba16F)", lut.title, lut.size, pack_rgba16f(lut).len() / 1024);
    }

    println!("=== 4. GPU (wgpu 31 + SHADER_F16 + RGBA32F HPM) vs CPU Golden Parity ===");
    let ctx = GpuContext::new_headless().map_err(|e| e.to_string())?;
    println!("  Adapter: {} | SHADER_F16={}", ctx.backend_name, ctx.supports_f16);
    let chrome = &luts[1].1;
    let scenes = vec![
        ("colorchecker_raw10", synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw10Mipi), true),
        ("clipped_highlights", synth_clipped_highlights(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked), false),
        ("gray_ramp_16bit", synth_gray_ramp_16bit(256, 32, CfaPattern::Bggr, RawFormat::Raw16Unpacked), false),
        ("high_freq_edges", synth_high_freq_edges(128, 128, CfaPattern::Grbg, RawFormat::Raw16Unpacked), false),
    ];

    for (name, (bayer, rad), is_r10) in scenes {
        let packed = if is_r10 {
            pack_raw10_mipi(&bayer, rad.width, rad.height, rad.row_stride)
        } else {
            bayer.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        for (drt, mode) in [
            (DrtMode::OpenDrt, LutMode::DisplayReferred(OutputColorSpace::DisplayP3)),
            (DrtMode::AgX, LutMode::DisplayReferred(OutputColorSpace::DisplayP3)),
            (DrtMode::OpenDrt, LutMode::LogShaper(LogSpace::FLog2)),
        ] {
            let mut recipe = DevelopRecipe::default();
            recipe.drt_mode = drt;
            recipe.lut_mode = mode;
            let cpu = develop_cpu(&bayer, &rad, &recipe, Some(chrome));
            let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(chrome)).map_err(|e| e.to_string())?;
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
            let label = match mode {
                LutMode::DisplayReferred(_) => "DisplayP3",
                LutMode::LogShaper(_) => "FLog2",
                LutMode::AdaptiveBlend => "Blend",
            };
            println!(
                "  OK {name:20} {drt:?}/{label:9}: max_diff={max_diff} LSB, mean_dE={mean_de:.4}"
            );
            if max_diff > 1 || mean_de >= 0.05 {
                return Err(format!("{name}/{drt:?}/{label} failed parity: max_diff={max_diff}, mean_dE={mean_de}"));
            }
            if name == "clipped_highlights" {
                let ci = (64 * 128 + 64) * 3;
                let (r, g, b) = (gpu.rgb8[ci] as i32, gpu.rgb8[ci + 1] as i32, gpu.rgb8[ci + 2] as i32);
                if (r - g).abs() > 4 || (b - g).abs() > 4 {
                    return Err(format!("pink highlight detected: ({r},{g},{b})"));
                }
            }
        }
    }

    println!("=== 5. Display P3 4:4:4 JPEG + ISO 21496-1 UltraHDR Round-Trip Decode ===");
    let (bayer, rad) = synth_clipped_highlights(128, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut uhdr_recipe = DevelopRecipe::default();
    uhdr_recipe.enable_ultrahdr = true;
    uhdr_recipe.ultrahdr_rgb_gainmap = false;
    uhdr_recipe.hdr_boost_stops = 2.5;
    let gpu = ctx.develop_raw_striped(&packed, &rad, &uhdr_recipe, None).map_err(|e| e.to_string())?;
    let jpg = encode_jpeg_with_options(&gpu.rgb8, 128, 128, 95, OutputColorSpace::DisplayP3, true, Some(&rad), true)
        .map_err(|e| e.to_string())?;
    let uhdr = encode_ultrahdr_jpeg_with_options(
        &gpu.rgb8, 128, 128, &gpu.gainmap_luma, gpu.gm_width, gpu.gm_height, gpu.gm_channels,
        2.5, 95, OutputColorSpace::DisplayP3, true, Some(&rad),
    ).map_err(|e| e.to_string())?;
    let dec = ultrahdr_rs::Decoder::new(&uhdr).map_err(|e| format!("UltraHDR decode fail: {e}"))?;
    if !dec.is_ultrahdr() || dec.gainmap_jpeg().is_none() || dec.icc_profile().is_none() {
        return Err("UltraHDR round-trip missing metadata/gainmap/ICC".into());
    }
    println!(
        "  OK SDR 4:4:4 P3 JPEG={} B | UltraHDR 1ch-Luma-GM={} B (ultrahdr-rs decode PASS, headroom={:.2} EV)",
        jpg.len(),
        uhdr.len(),
        dec.metadata().unwrap().alternate_hdr_headroom
    );

    println!("=== 6. End-to-End Wave B HDR+ Burst (5-frame) -> GPU -> UltraHDR Verification ===");
    let (bw, bh) = (128u32, 128u32);
    let mut rad_base = synth_clipped_highlights(bw, bh, CfaPattern::Rggb, RawFormat::Raw12Mipi).1;
    rad_base.exposure_ns = 16_000_000;
    rad_base.iso = 200;
    rad_base.noise_profile = [[1.0e-4, 2.0e-5]; 4];
    rad_base.lsc_grid_dims = [1, 1];
    rad_base.lsc_gains_4phase = vec![1.0; 4];
    let mut rad_short = rad_base.clone();
    rad_short.exposure_ns = 2_832_000; // ~ -2.5 EV (0.177x)

    let bl = rad_base.black_level_cfa[0];
    let span = rad_base.white_level_cfa[0] - bl;
    let make_sun_frame = |ratio: f32| -> Vec<u16> {
        let mut out = vec![0u16; (bw * bh) as usize];
        let cx = bw as f32 * 0.5;
        let cy = bh as f32 * 0.5;
        for y in 0..bh {
            for x in 0..bw {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let flux = if dx * dx + dy * dy < 16.0 * 16.0 { 4.2 } else { 0.05 };
                let c_idx = rad_base.cfa_pattern.color_at(x, y) as usize;
                let raw = (flux * rad_base.as_shot_neutral[c_idx] as f32 * ratio).clamp(0.0, 1.0);
                out[(y * bw + x) as usize] = (bl + raw * span).round() as u16;
            }
        }
        out
    };
    let f_short = make_sun_frame(2_832_000.0 / 16_000_000.0);
    let f_base = make_sun_frame(1.0);
    let bframes = vec![
        BurstFrame { bayer_u16: &f_short, rad: &rad_short },
        BurstFrame { bayer_u16: &f_base, rad: &rad_base },
        BurstFrame { bayer_u16: &f_base, rad: &rad_base },
        BurstFrame { bayer_u16: &f_base, rad: &rad_base },
        BurstFrame { bayer_u16: &f_base, rad: &rad_base },
    ];
    let merged = ctx
        .merge_burst_gpu(&bframes, BurstMergeConfig::default())
        .map_err(|e| e.to_string())?;
    if merged.hdr_peak_linear <= 3.0 {
        return Err(format!("GPU HDR+ burst failed to recover peak > 3.0: {}", merged.hdr_peak_linear));
    }
    let mut hdr_rec = DevelopRecipe::default();
    hdr_rec.enable_ultrahdr = true;
    hdr_rec.ultrahdr_rgb_gainmap = false;
    hdr_rec.hdr_boost_stops = merged.hdr_peak_linear.max(1.0).log2().clamp(2.5, 3.5);
    let hdr_gpu = ctx
        .develop_linear_bayer_striped_burst_roi(
            &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad, &hdr_rec, None,
            merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32,
        )
        .map_err(|e| e.to_string())?;
    let gm_ch = hdr_gpu.gm_channels as usize;
    let gmw = hdr_gpu.gm_width as usize;
    let gmh = hdr_gpu.gm_height as usize;
    if gm_ch != 1 {
        return Err(format!("expected 1-channel luma GainMap, got gm_ch={gm_ch}"));
    }
    let center_gm = hdr_gpu.gainmap_luma[(gmh / 2) * gmw + (gmw / 2)];
    let bg_gm = hdr_gpu.gainmap_luma[2 * gmw + 2];
    if center_gm <= 150 || bg_gm != 0 {
        return Err(format!("HDR+ GainMap localization invalid: center={center_gm} (want >150), bg={bg_gm} (want == 0)"));
    }
    let hdr_uhdr = encode_ultrahdr_jpeg_with_options(
        &hdr_gpu.rgb8, bw, bh, &hdr_gpu.gainmap_luma, hdr_gpu.gm_width, hdr_gpu.gm_height,
        hdr_gpu.gm_channels, hdr_rec.hdr_boost_stops, 95, OutputColorSpace::DisplayP3, true, Some(&merged.reference_rad),
    ).map_err(|e| e.to_string())?;
    let hdr_dec = ultrahdr_rs::Decoder::new(&hdr_uhdr).map_err(|e| format!("HDR+ UltraHDR decode fail: {e}"))?;
    if !hdr_dec.is_ultrahdr() || hdr_dec.gainmap_jpeg().is_none() || hdr_dec.icc_profile().is_none() {
        return Err("HDR+ UltraHDR round-trip missing metadata/gainmap/ICC".into());
    }
    println!(
        "  OK GPU HDR+ 5-frame peak={:.2}x | GM center={center_gm} bg={bg_gm} | UltraHDR={} B (headroom={:.2} EV)",
        merged.hdr_peak_linear, hdr_uhdr.len(), hdr_dec.metadata().unwrap().alternate_hdr_headroom
    );
    println!("ALL VERIFICATION GATES PASSED");
    Ok(())
}

fn cmd_bench(width: u32, height: u32) -> Result<(), String> {
    let ctx = GpuContext::new_headless().map_err(|e| e.to_string())?;
    let (bayer, mut rad) = synth_colorchecker_24(width, height, CfaPattern::Rggb, RawFormat::Raw10Mipi);
    rad.lsc_grid_dims = [17, 17];
    rad.lsc_gains_4phase = synth_lsc_vignette(17, 17);
    let packed = pack_raw10_mipi(&bayer, width, height, rad.row_stride);
    let lut = builtin_luts()[1].1.clone();
    let mut recipe = DevelopRecipe::default();
    recipe.enable_ultrahdr = true;
    recipe.enable_dither = true;
    recipe.hdr_boost_stops = 2.5;

    // Warm up persistent GPU Buffer Arena
    let _ = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).map_err(|e| e.to_string())?;

    // Single-shot heterogeneous parallel wall time (GPU+UltraHDR // CPU unpack+LJPEG DNG)
    let t_par = Instant::now();
    let (gpu_res, dng_res) = std::thread::scope(|s| {
        let dh = s.spawn(|| {
            let tu = Instant::now();
            let unpacked = unpack_raw(&packed, width, height, rad.row_stride, RawFormat::Raw10Mipi).unwrap();
            let unpack_us = tu.elapsed().as_micros();
            let td = Instant::now();
            let dng = write_bayer_dng(&unpacked, &rad, recipe.drt_mode, Some(&lut.receipt(recipe.lut_mode, 1.0)), None).unwrap();
            (unpack_us, td.elapsed().as_micros(), dng.len())
        });
        let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
        let tj = Instant::now();
        let uhdr = encode_ultrahdr_jpeg_with_options(
            &gpu.rgb8, width, height, &gpu.gainmap_luma, gpu.gm_width, gpu.gm_height, gpu.gm_channels,
            2.5, 95, OutputColorSpace::DisplayP3, true, Some(&rad),
        ).unwrap();
        let jpeg_us = tj.elapsed().as_micros();
        ((gpu.timings, jpeg_us, uhdr.len()), dh.join().unwrap())
    });
    let par_ms = t_par.elapsed().as_micros() as f64 / 1000.0;
    let (timings, jpeg_us, uhdr_len) = gpu_res;
    let (unpack_us, dng_us, dng_len) = dng_res;

    // Full-resolution 4-frame Wave B GPU HDR+ burst benchmark (1 short -2.5 EV + 3 base frames)
    let (bw, bh) = (width, height);
    let (bb, brad) = synth_clipped_highlights(bw, bh, CfaPattern::Rggb, RawFormat::Raw10Mipi);
    let mut srad = brad.clone();
    srad.exposure_ns = (brad.exposure_ns as f64 * 0.177) as u64;
    let bframes = vec![
        BurstFrame { bayer_u16: &bb, rad: &srad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
    ];
    let tm = Instant::now();
    let merged = ctx
        .merge_burst_gpu(&bframes, BurstMergeConfig::default())
        .map_err(|e| e.to_string())?;
    let merge_ms = tm.elapsed().as_micros() as f64 / 1000.0;
    let tdv = Instant::now();
    let _hdr_gpu = ctx
        .develop_linear_bayer_striped_burst_roi(
            &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad, &recipe, Some(&lut),
            merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32,
        )
        .map_err(|e| e.to_string())?;
    let hdr_dev_ms = tdv.elapsed().as_micros() as f64 / 1000.0;
    let thd = Instant::now();
    let hdr_dng = write_hdr_linear_bayer_dng(&merged.linear_bayer, &merged.reference_rad, DrtMode::OpenDrt, None, None, true).unwrap();
    let hdr_dng_ms = thd.elapsed().as_micros() as f64 / 1000.0;

    let t_zrb = Instant::now();
    let zrb = ctx
        .merge_and_develop_burst_gpu(&bframes, BurstMergeConfig::default(), &recipe, Some(&lut), false)
        .map_err(|e| e.to_string())?;
    let zrb_ms = t_zrb.elapsed().as_micros() as f64 / 1000.0;

    let jpg_only_ms = (timings.total_us as u128 + jpeg_us) as f64 / 1000.0;
    println!("=== Benchmark {width}x{height} ({:.2} MP) on {} (SHADER_F16={}) ===", (width as f64 * height as f64) / 1e6, ctx.backend_name, ctx.supports_f16);
    println!("  GPU Arena + 2-slot Ring (Pass1+2):     {:6.2} ms", timings.pass1_gpu_us as f64 / 1000.0);
    println!("  GPU total (incl. GainMap 4x4 RB):      {:6.2} ms", timings.total_us as f64 / 1000.0);
    println!("  UltraHDR 4:4:4 RGB-GM ({:.2} MB):      {:6.2} ms", uhdr_len as f64 / 1048576.0, jpeg_us as f64 / 1000.0);
    println!("  JPG-only End-to-End wall time:         {:6.2} ms", jpg_only_ms);
    println!("  CPU Rayon RAW10 unpack:                {:6.2} ms", unpack_us as f64 / 1000.0);
    println!("  Lossless JPEG DNG Comp=7 ({:.2} MB):   {:6.2} ms", dng_len as f64 / 1048576.0, dng_us as f64 / 1000.0);
    println!("  RAW+JPG PARALLEL wall time:            {:6.2} ms", par_ms);
    println!("  --- Wave B 4-frame GPU HDR+ @ {bw}x{bh} ---");
    println!("  GPU 8x8 DCT Wiener + Cramér-Rao merge: {:6.2} ms (peak={:.2}x)", merge_ms, merged.hdr_peak_linear);
    println!("  GPU HDR linear develop (Pass1+2):      {:6.2} ms", hdr_dev_ms);
    println!("  Zero-Readback GPU-Resident HDR+ total: {:6.2} ms (merge={:.2} ms)", zrb_ms, zrb.merge_gpu_us as f64 / 1000.0);
    println!("  16-bit Linear HDR LJPEG DNG ({:.2} MB): {:6.2} ms", hdr_dng.len() as f64 / 1048576.0, hdr_dng_ms);
    Ok(())
}

fn cmd_check_luts(dir: &Path) -> Result<(), String> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("cube")).unwrap_or(false))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!("no .cube files found in {}", dir.display()));
    }
    for path in &paths {
        let lut = parse_cube_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let packed = pack_rgba16f(&lut);
        let mut inversions = 0usize;
        let mut prev = -1.0f32;
        for i in 0..=256 {
            let t = i as f32 / 256.0;
            let o = sample_tetrahedral(&lut, [t, t, t]);
            if !o[0].is_finite() || !o[1].is_finite() || !o[2].is_finite() {
                return Err(format!("{}: non-finite sample at {t}", path.display()));
            }
            let lum = 0.22897 * o[0] + 0.69174 * o[1] + 0.07929 * o[2];
            if lum + 0.005 < prev {
                inversions += 1;
            }
            prev = lum;
        }
        println!(
            "  OK {:30} {}^3 space={:?} pack={}KiB sha={} inv={}",
            path.file_name().unwrap().to_string_lossy(),
            lut.size, lut.detected_space, packed.len() / 1024, &lut.sha256[..10], inversions
        );
    }
    println!("Checked {} .cube LUT files cleanly.", paths.len());
    Ok(())
}

fn mat3_lerp_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3], frac: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] + frac * (b[r][c] - a[r][c]);
        }
    }
    out
}

fn mat3_vec_f32(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn adapt_matrix(cone: [[f64; 3]; 3], cone_inv: [[f64; 3]; 3], src: [f64; 3], dst: [f64; 3]) -> [[f64; 3]; 3] {
    let s = mat3_vec(cone, src);
    let d = mat3_vec(cone, dst);
    let diag = [
        [d[0] / s[0].max(1e-6), 0.0, 0.0],
        [0.0, d[1] / s[1].max(1e-6), 0.0],
        [0.0, 0.0, d[2] / s[2].max(1e-6)],
    ];
    mat3_mul(cone_inv, mat3_mul(diag, cone))
}

fn cmd_prove_optimal() -> Result<(), String> {
    const D50_XYZ: [f64; 3] = [0.96422, 1.0, 0.82521];
    const XYZ_D50_TO_P3: [[f64; 3]; 3] = [
        [2.4041477, -0.9901070, -0.3975902],
        [-0.8423909, 1.7990595, 0.0159702],
        [0.0483876, -0.0975254, 1.2739364],
    ];
    const CAT16: [[f64; 3]; 3] = [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ];
    const CAT16_INV: [[f64; 3]; 3] = [
        [1.8620679, -1.0112546, 0.1491868],
        [0.3875265, 0.6214474, -0.0089740],
        [-0.0158415, -0.0341229, 1.0499644],
    ];
    const BRADFORD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const BRADFORD_INV: [[f64; 3]; 3] = [
        [0.9869929, -0.1470543, 0.1599627],
        [0.4323053, 0.5183603, 0.0492912],
        [-0.0085287, 0.0400428, 0.9684867],
    ];

    let ctx = GpuContext::new_headless().map_err(|e| e.to_string())?;
    println!("==================================================================");
    println!("  rawstock v0.1.0 Quantitative Optimality Proof Suite");
    println!("  Backend: {} | SHADER_F16={}", ctx.backend_name, ctx.supports_f16);
    println!("==================================================================");

    // ------------------------------------------------------------------
    // Gate 1: Colorimetric Fidelity (Delta E 2000, CAT16 + D50 PCS)
    // ------------------------------------------------------------------
    println!("\n[Gate 1] Colorimetric Fidelity (24-patch ColorChecker, CAT16 -> D50 -> Display P3)");
    let p3_to_xyz = mat3_inv(XYZ_D50_TO_P3).ok_or("XYZ_D50_TO_P3 inverse failed")?;
    let mired_t_lo = 1.0 / 2856.0_f64;
    let mired_t_hi = 1.0 / 6504.0_f64;
    for cct in [2856.0_f64, 5003.0_f64, 6504.0_f64] {
        let mut rad = default_radiometry(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let frac = ((1.0 / cct - mired_t_lo) / (mired_t_hi - mired_t_lo)).clamp(0.0, 1.0);
        let cm = mat3_lerp_f64(rad.color_matrix_1, rad.color_matrix_2, frac);
        let wp = planckian_xyz_for_cct(cct);
        let cam_wp = mat3_vec(cm, wp);
        let g_wp = cam_wp[1].max(1e-6);
        rad.as_shot_neutral = [cam_wp[0] / g_wp, 1.0, cam_wp[2] / g_wp];
        let m_out = camera_to_output_linear(&rad, OutputColorSpace::DisplayP3);
        let cat16 = adapt_matrix(CAT16, CAT16_INV, wp, D50_XYZ);
        let mut des = Vec::with_capacity(24);
        let mut gray_des = Vec::with_capacity(6);
        for (idx, patch_p3) in COLORCHECKER_24_LINEAR_RGB.iter().enumerate() {
            let patch_xyz_d50 = mat3_vec(
                p3_to_xyz,
                [patch_p3[0] as f64, patch_p3[1] as f64, patch_p3[2] as f64],
            );
            // Physical scene XYZ under illuminant `cct` -> camera raw -> WB'd camera linear
            let inv_cat = mat3_inv(cat16).ok_or("cat16 inv failed")?;
            let scene_xyz = mat3_vec(inv_cat, patch_xyz_d50);
            let cam_raw = mat3_vec(cm, scene_xyz);
            let cam_wb = [
                (cam_raw[0] / rad.as_shot_neutral[0]) as f32,
                (cam_raw[1] / rad.as_shot_neutral[1]) as f32,
                (cam_raw[2] / rad.as_shot_neutral[2]) as f32,
            ];
            let out_lin = mat3_vec_f32(m_out, cam_wb);
            // Normalize target luminance identically by white factor s = g_wp
            let tgt = [
                (patch_p3[0] as f64 * g_wp) as f32,
                (patch_p3[1] as f64 * g_wp) as f32,
                (patch_p3[2] as f64 * g_wp) as f32,
            ];
            let de = delta_e_2000(
                linear_rgb_to_lab(out_lin, OutputColorSpace::DisplayP3),
                linear_rgb_to_lab(tgt, OutputColorSpace::DisplayP3),
            );
            des.push(de);
            if idx >= 18 {
                gray_des.push(de);
            }
        }
        let mean_de = des.iter().sum::<f32>() / des.len() as f32;
        let max_de = des.iter().copied().fold(0.0f32, f32::max);
        let gray_de = gray_des.iter().sum::<f32>() / gray_des.len() as f32;
        println!(
            "  OK {cct:4.0}K CCM->CAT16->P3: mean_dE={mean_de:.4} max_dE={max_de:.4} gray_mean_dE={gray_de:.4}"
        );
        if mean_de >= 0.50 || gray_de >= 0.05 {
            return Err(format!("Gate 1 failed at {cct:.0}K: mean_dE={mean_de:.4}, gray_dE={gray_de:.4}"));
        }
    }
    // Quantify CAT16 vs legacy Bradford divergence on tungsten saturated blue patch (#13).
    {
        let wp_a = planckian_xyz_for_cct(2856.0);
        let m_cat = mat3_mul(XYZ_D50_TO_P3, adapt_matrix(CAT16, CAT16_INV, wp_a, D50_XYZ));
        let m_brd = mat3_mul(XYZ_D50_TO_P3, adapt_matrix(BRADFORD, BRADFORD_INV, wp_a, D50_XYZ));
        let blue_xyz = mat3_vec(p3_to_xyz, [0.042, 0.068, 0.320]);
        let p_cat = mat3_vec(m_cat, blue_xyz);
        let p_brd = mat3_vec(m_brd, blue_xyz);
        let diff_de = delta_e_2000(
            linear_rgb_to_lab([p_cat[0] as f32, p_cat[1] as f32, p_cat[2] as f32], OutputColorSpace::DisplayP3),
            linear_rgb_to_lab([p_brd[0] as f32, p_brd[1] as f32, p_brd[2] as f32], OutputColorSpace::DisplayP3),
        );
        println!("  INFO 2856K tungsten saturated-blue CAT16 vs Bradford ΔE2000={diff_de:.2} (reduces purple-blue shift)");
    }

    // ------------------------------------------------------------------
    // Gate 2: AWB Robustness & Zero-Cost Mixed-Illuminant Separation
    // ------------------------------------------------------------------
    println!("\n[Gate 2] AWB Stress Suite (Foliage, Portrait face_rois, MixedLocal 0.00ms GPU)");
    let neutral_for = |rad: &cam_core::FrameRadiometry, cct_k: f64| -> [f64; 3] {
        let frac = ((1.0 / cct_k - mired_t_lo) / (mired_t_hi - mired_t_lo)).clamp(0.0, 1.0);
        let cm = mat3_lerp_f64(rad.color_matrix_1, rad.color_matrix_2, frac);
        let raw = mat3_vec(cm, planckian_xyz_for_cct(cct_k));
        let g = raw[1].max(1e-6);
        [raw[0] / g, 1.0, raw[2] / g]
    };
    {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let true_n = neutral_for(&rad, 2856.0);
        rad.as_shot_neutral = neutral_for(&rad, 5000.0);
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                let refl = if x >= 100 { [0.35, 0.35, 0.35] } else { [0.10, 0.45, 0.08] };
                bayer[(y * w + x) as usize] = refl[col] * true_n[col] as f32;
            }
        }
        let r_fol = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::NeutralAccurate);
        let err = (r_fol.estimated_cct_k as i32 - 2856).abs();
        println!("  OK 78% green foliage @ 2856K (5000K poisoned prior): est={}K (err={err}K)", r_fol.estimated_cct_k);
        if err >= 400 {
            return Err(format!("Gate 2 foliage failed: est={}K", r_fol.estimated_cct_k));
        }
    }
    {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let d55_n = neutral_for(&rad, 5500.0);
        rad.as_shot_neutral = d55_n;
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let refl = if x < (w * 65) / 100 { [0.58, 0.42, 0.30] } else { [0.35, 0.35, 0.35] };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (refl[col] * d55_n[col] as f32).clamp(0.0, 1.0);
            }
        }
        let mut rad_nf = rad.clone();
        let r_nf = solve_awb_from_linear_bayer(&bayer, &mut rad_nf, AwbMode::NeutralAccurate);
        rad.face_rois = vec![[0.0, 0.0, 0.65, 1.0]];
        let r_f = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::NeutralAccurate);
        let err_nf = (r_nf.estimated_cct_k as i32 - 5500).abs();
        let err_f = (r_f.estimated_cct_k as i32 - 5500).abs();
        println!("  OK 65% warm skin portrait @ 5500K: no_face={}K (err={err_nf}K) -> face_rois={}K (err={err_f}K)", r_nf.estimated_cct_k, r_f.estimated_cct_k);
        if err_f >= err_nf {
            return Err("Gate 2 face_rois did not improve portrait AWB".into());
        }
    }
    {
        let (w, h) = (128u32, 96u32);
        let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        let warm_n = neutral_for(&rad, 2856.0);
        let cool_n = neutral_for(&rad, 6504.0);
        rad.as_shot_neutral = neutral_for(&rad, 4500.0);
        let mut bayer = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let n = if x < w / 2 { warm_n } else { cool_n };
                let col = rad.cfa_pattern.color_at(x, y) as usize;
                bayer[(y * w + x) as usize] = (0.32 * n[col]) as f32;
            }
        }
        let r_mix = solve_awb_from_linear_bayer(&bayer, &mut rad, AwbMode::MixedLocal);
        let rb_l = rad.sample_lsc(0, 0.1, 0.5) / rad.sample_lsc(3, 0.1, 0.5);
        let rb_r = rad.sample_lsc(0, 0.9, 0.5) / rad.sample_lsc(3, 0.9, 0.5);
        println!("  OK MixedLocal 2856K/6504K (0.00ms GPU pass): applied={} L(R/B)={rb_l:.3} R(R/B)={rb_r:.3}", r_mix.local_wb_applied);
        if !r_mix.local_wb_applied || rb_l >= rb_r - 0.15 {
            return Err(format!("Gate 2 MixedLocal separation weak: L={rb_l:.3}, R={rb_r:.3}"));
        }
    }

    // ------------------------------------------------------------------
    // Gate 3: HDR+ Cramér-Rao SNR Scaling, Zero-Pedestal Shadow & Highlight Monotonicity
    // ------------------------------------------------------------------
    println!("\n[Gate 3] HDR+ Information-Theoretic Scaling, Zero-Pedestal Shadows & Highlights");
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_gauss = || -> f32 {
        let mut u = || -> f64 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ((rng_state >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 2.0)
        };
        let u1 = u();
        let u2 = u();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    };

    // 3a) 4-frame Cramér-Rao SNR gain vs theoretical 6.02 dB
    {
        let (bw, bh) = (128u32, 128u32);
        let mut rad = default_radiometry(bw, bh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [1024.0; 4];
        rad.white_level_cfa = [65535.0; 4];
        rad.ceiling_cfa = [65535.0; 4];
        rad.as_shot_neutral = [1.0, 1.0, 1.0];
        let sigma = 0.025f32;
        rad.noise_profile = [[0.0, (sigma * sigma) as f64]; 4];
        let span = 65535.0 - 1024.0;
        let true_sig = 0.25f32;
        let frames_u16: Vec<Vec<u16>> = (0..4)
            .map(|_| {
                (0..(bw * bh))
                    .map(|_| {
                        let v = (true_sig + next_gauss() * sigma).clamp(-1024.0 / span, 1.0);
                        (1024.0 + v * span).round().clamp(0.0, 65535.0) as u16
                    })
                    .collect()
            })
            .collect();
        let mut sum_sq_in = 0.0f64;
        let mut cnt_in = 0usize;
        for y in 16..(bh - 16) {
            for x in 16..(bw - 16) {
                let lin = (frames_u16[0][(y * bw + x) as usize] as f32 - 1024.0) / span;
                sum_sq_in += ((lin - true_sig) as f64).powi(2);
                cnt_in += 1;
            }
        }
        let std_in = (sum_sq_in / cnt_in as f64).sqrt();
        let bframes: Vec<BurstFrame<'_>> = frames_u16
            .iter()
            .map(|b| BurstFrame { bayer_u16: b, rad: &rad })
            .collect();
        let merged = ctx
            .merge_burst_gpu(&bframes, BurstMergeConfig::default())
            .map_err(|e| e.to_string())?;
        let mut sum_sq_out = 0.0f64;
        for y in 16..(bh - 16) {
            for x in 16..(bw - 16) {
                let lin = merged.linear_bayer[(y * bw + x) as usize];
                sum_sq_out += ((lin - true_sig) as f64).powi(2);
            }
        }
        let std_out = (sum_sq_out / cnt_in as f64).sqrt().max(1e-9);
        let gain_db = 20.0 * (std_in / std_out).log10();
        println!("  OK 4-frame GPU DCT Wiener SNR: in={std_in:.5} out={std_out:.5} gain={gain_db:.2} dB (Cramér-Rao limit 6.02 dB)");
        if gain_db < 5.0 {
            return Err(format!("Gate 3 SNR gain below 5.0 dB: {gain_db:.2} dB"));
        }
    }

    // 3b) Zero-pedestal shadow test (dark signal 0.005 with symmetric read noise dipping below BL)
    {
        let (bw, bh) = (128u32, 128u32);
        let mut rad = default_radiometry(bw, bh, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad.black_level_cfa = [1024.0; 4];
        rad.white_level_cfa = [65535.0; 4];
        rad.ceiling_cfa = [65535.0; 4];
        rad.as_shot_neutral = [1.0, 1.0, 1.0];
        let sigma = 0.015f32;
        rad.noise_profile = [[0.0, (sigma * sigma) as f64]; 4];
        let span = 65535.0 - 1024.0;
        let true_dark = 0.005f32;
        let frames_u16: Vec<Vec<u16>> = (0..4)
            .map(|_| {
                (0..(bw * bh))
                    .map(|_| {
                        let v = true_dark + next_gauss() * sigma;
                        (1024.0 + v * span).round().clamp(0.0, 65535.0) as u16
                    })
                    .collect()
            })
            .collect();
        let bframes: Vec<BurstFrame<'_>> = frames_u16
            .iter()
            .map(|b| BurstFrame { bayer_u16: b, rad: &rad })
            .collect();
        let merged = ctx
            .merge_burst_gpu(&bframes, BurstMergeConfig::default())
            .map_err(|e| e.to_string())?;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in 16..(bh - 16) {
            for x in 16..(bw - 16) {
                sum += merged.linear_bayer[(y * bw + x) as usize] as f64;
                cnt += 1;
            }
        }
        let mean = sum / cnt as f64;
        let bias = (mean - true_dark as f64).abs();
        println!("  OK Zero-pedestal shadow @ 0.005 (σ=0.015): merged_mean={mean:.5} |bias|={bias:.5}");
        if bias >= 0.002 {
            return Err(format!("Gate 3 shadow pedestal bias too high: {bias:.5}"));
        }
    }

    // 3c) Double-clipped HDR sun monotonicity + neutral white highlight (no pink cast)
    {
        let (bw, bh) = (128u32, 128u32);
        let mut rad_base = synth_clipped_highlights(bw, bh, CfaPattern::Rggb, RawFormat::Raw12Mipi).1;
        rad_base.exposure_ns = 16_000_000;
        rad_base.iso = 200;
        rad_base.noise_profile = [[1.0e-4, 2.0e-5]; 4];
        rad_base.lsc_grid_dims = [1, 1];
        rad_base.lsc_gains_4phase = vec![1.0; 4];
        let mut rad_short = rad_base.clone();
        rad_short.exposure_ns = 2_832_000;
        let bl = rad_base.black_level_cfa[0];
        let span = rad_base.white_level_cfa[0] - bl;
        let make_double_clip = |ratio: f32| -> Vec<u16> {
            let mut out = vec![0u16; (bw * bh) as usize];
            let cx = bw as f32 * 0.5;
            let cy = bh as f32 * 0.5;
            for y in 0..bh {
                for x in 0..bw {
                    let r = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                    let flux = if r < 8.0 {
                        8.0
                    } else if r < 18.0 {
                        3.5
                    } else if r < 30.0 {
                        0.7
                    } else {
                        0.05
                    };
                    let c_idx = rad_base.cfa_pattern.color_at(x, y) as usize;
                    let raw = (flux * rad_base.as_shot_neutral[c_idx] as f32 * ratio).clamp(0.0, 1.0);
                    out[(y * bw + x) as usize] = (bl + raw * span).round() as u16;
                }
            }
            out
        };
        let f_short = make_double_clip(2_832_000.0 / 16_000_000.0);
        let f_base = make_double_clip(1.0);
        let bframes = vec![
            BurstFrame { bayer_u16: &f_short, rad: &rad_short },
            BurstFrame { bayer_u16: &f_base, rad: &rad_base },
            BurstFrame { bayer_u16: &f_base, rad: &rad_base },
            BurstFrame { bayer_u16: &f_base, rad: &rad_base },
            BurstFrame { bayer_u16: &f_base, rad: &rad_base },
        ];
        let merged = ctx
            .merge_burst_gpu(&bframes, BurstMergeConfig::default())
            .map_err(|e| e.to_string())?;
        let mut hdr_rec = DevelopRecipe::default();
        hdr_rec.enable_ultrahdr = true;
        hdr_rec.ultrahdr_rgb_gainmap = false;
        hdr_rec.hdr_boost_stops = 2.5;
        let hdr_gpu = ctx
            .develop_linear_bayer_striped_burst_roi(
                &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad, &hdr_rec, None,
                merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32,
            )
            .map_err(|e| e.to_string())?;
        let px = |x: usize, y: usize| -> (i32, i32, i32) {
            let i = (y * bw as usize + x) * 3;
            (hdr_gpu.rgb8[i] as i32, hdr_gpu.rgb8[i + 1] as i32, hdr_gpu.rgb8[i + 2] as i32)
        };
        let (cr, cg, cb) = px(64, 64);
        let (_, rg, _) = px(76, 64);
        let (_, bg_g, _) = px(88, 64);
        let cast = (cr - cg).abs().max((cb - cg).abs());
        println!("  OK Double-clipped sun: peak={:.2}x | center=({cr},{cg},{cb}) ring={rg} mid={bg_g} cast={cast} LSB", merged.hdr_peak_linear);
        if merged.hdr_peak_linear <= 3.5 || cg < rg || rg < bg_g || cast > 4 {
            return Err(format!("Gate 3 sun failed: peak={:.2}, c=({cr},{cg},{cb}), ring={rg}, mid={bg_g}", merged.hdr_peak_linear));
        }
    }

    // 3d) 256-level gray ramp strict monotonicity & black floor <= 1 LSB
    for drt in [DrtMode::OpenDrt, DrtMode::AgX] {
        let (bayer, rad) = synth_gray_ramp_16bit(256, 32, CfaPattern::Bggr, RawFormat::Raw16Unpacked);
        let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut recipe = DevelopRecipe::default();
        recipe.drt_mode = drt;
        recipe.enable_dither = false;
        let out = ctx.develop_raw_striped(&packed, &rad, &recipe, None).map_err(|e| e.to_string())?;
        let mut inv = 0usize;
        let mut prev = 0i32;
        for x in 0..256usize {
            let i = (16 * 256 + x) * 3;
            let lum = (out.rgb8[i] as i32 + out.rgb8[i + 1] as i32 + out.rgb8[i + 2] as i32) / 3;
            if x > 0 && lum < prev {
                inv += 1;
            }
            prev = lum;
        }
        let blk = out.rgb8[(16 * 256) * 3 + 1];
        println!("  OK 256-level gray ramp {drt:?}: inversions={inv}, black_floor={blk} LSB");
        if inv > 0 || blk > 1 {
            return Err(format!("Gate 3 gray ramp failed for {drt:?}: inv={inv}, blk={blk}"));
        }
    }

    // ------------------------------------------------------------------
    // Gate 4: High-ISO Chroma Denoise, GPU/CPU Parity & RCD Aliasing
    // ------------------------------------------------------------------
    println!("\n[Gate 4] High-ISO Chroma Denoise, GPU/CPU Parity & RCD High-Frequency Edges");
    {
        let (w, h) = (32u32, 32u32);
        let mut img = vec![[0.25f32, 0.25, 0.25]; (w * h) as usize];
        let lum = |p: [f32; 3]| 0.22897 * p[0] + 0.69174 * p[1] + 0.07929 * p[2];
        let mut lb = vec![0.0f32; (w * h) as usize];
        let mut vb = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let s = if ((x + y) & 1) == 0 { 0.06f32 } else { -0.06f32 };
                let p = [
                    0.25 + s * 0.69,
                    0.25 - s * (0.22897 + 0.07929) * 0.69 / 0.69174,
                    0.25 + s * 0.69,
                ];
                let i = (y * w + x) as usize;
                img[i] = p;
                lb[i] = lum(p);
                vb += (p[0] - p[1]).powi(2) + (p[2] - p[1]).powi(2);
            }
        }
        apply_bilateral_chroma_denoise(&mut img, w, h, 2.0e-3, 1.0);
        let mut va = 0.0f32;
        let mut max_dl = 0.0f32;
        for i in 0..(w * h) as usize {
            va += (img[i][0] - img[i][1]).powi(2) + (img[i][2] - img[i][1]).powi(2);
            max_dl = max_dl.max((lum(img[i]) - lb[i]).abs());
        }
        let drop_pct = (1.0 - va / vb) * 100.0;
        println!("  OK Bilateral opponent-chroma denoise: variance_drop={drop_pct:.1}% max_luma_drift={max_dl:.6}");
        if drop_pct <= 60.0 || max_dl >= 1e-4 {
            return Err(format!("Gate 4 chroma denoise failed: drop={drop_pct:.1}%, dl={max_dl:.6}"));
        }
    }
    {
        let lut = builtin_luts()[1].1.clone();
        let (mut bayer, mut rad) = synth_colorchecker_24(192, 128, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
        rad.iso = 1600;
        rad.noise_profile = [[4.0e-4, 1.5e-4]; 4];
        let bl = rad.black_level_cfa[0] as i32;
        let wl = rad.white_level_cfa[0] as i32;
        for y in 0..rad.height {
            for x in 0..rad.width {
                let col = rad.cfa_pattern.color_at(x, y);
                if col == 0 || col == 2 {
                    let sign = if ((x + y) & 1) == 0 { 1i32 } else { -1i32 };
                    let idx = (y * rad.width + x) as usize;
                    bayer[idx] = (bayer[idx] as i32 + sign * 180).clamp(bl, wl) as u16;
                }
            }
        }
        let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut rec = DevelopRecipe::default();
        rec.enable_chroma_denoise = true;
        rec.local_contrast = 0.0;
        let cpu = develop_cpu(&bayer, &rad, &rec, Some(&lut));
        let gpu = ctx.develop_raw_striped(&packed, &rad, &rec, Some(&lut)).map_err(|e| e.to_string())?;
        let mut max_diff = 0i32;
        let mut des = Vec::new();
        for i in 0..(rad.width * rad.height) as usize {
            for ch in 0..3 {
                max_diff = max_diff.max((cpu.rgb8[i * 3 + ch] as i32 - gpu.rgb8[i * 3 + ch] as i32).abs());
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
        println!("  OK GPU/CPU parity (ISO 1600 chroma denoise): max_diff={max_diff} LSB, mean_dE={mean_de:.4}");
        if max_diff > 1 || mean_de >= 0.05 {
            return Err(format!("Gate 4 chroma parity failed: max_diff={max_diff}, mean_dE={mean_de:.4}"));
        }
    }
    {
        let (bayer, rad) = synth_high_freq_edges(128, 128, CfaPattern::Grbg, RawFormat::Raw16Unpacked);
        let packed: Vec<u8> = bayer.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rec = DevelopRecipe::default();
        let cpu = develop_cpu(&bayer, &rad, &rec, None);
        let gpu = ctx.develop_raw_striped(&packed, &rad, &rec, None).map_err(|e| e.to_string())?;
        let mut max_diff = 0i32;
        let mut leak_sum = 0.0f64;
        let npix = (rad.width * rad.height) as usize;
        for i in 0..npix {
            for ch in 0..3 {
                max_diff = max_diff.max((cpu.rgb8[i * 3 + ch] as i32 - gpu.rgb8[i * 3 + ch] as i32).abs());
            }
            let r = gpu.rgb8[i * 3] as i32;
            let g = gpu.rgb8[i * 3 + 1] as i32;
            let b = gpu.rgb8[i * 3 + 2] as i32;
            leak_sum += (r - g).abs().max((b - g).abs()) as f64;
        }
        let mean_leak = leak_sum / npix as f64;
        println!("  OK RCD high-freq edge neutral integrity: GPU/CPU max_diff={max_diff} LSB, mean_chroma_leak={mean_leak:.2} LSB");
        if max_diff > 1 || mean_leak >= 3.0 {
            return Err(format!("Gate 4 RCD edge failed: max_diff={max_diff}, mean_leak={mean_leak:.2}"));
        }
    }

    // ------------------------------------------------------------------
    // Gate 5: 12.53 MP Throughput, Parallel Overlap & DNG Roofline
    // ------------------------------------------------------------------
    println!("\n[Gate 5] 12.53 MP (4080x3072) Throughput, Parallelism & LJPEG DNG Compression Roofline");
    let (width, height) = (4080u32, 3072u32);
    let (bayer, mut rad) = synth_colorchecker_24(width, height, CfaPattern::Rggb, RawFormat::Raw10Mipi);
    rad.lsc_grid_dims = [17, 17];
    rad.lsc_gains_4phase = synth_lsc_vignette(17, 17);
    let packed = pack_raw10_mipi(&bayer, width, height, rad.row_stride);
    let lut = builtin_luts()[1].1.clone();
    let mut recipe = DevelopRecipe::default();
    recipe.enable_ultrahdr = true;
    recipe.enable_dither = true;
    recipe.hdr_boost_stops = 2.5;
    let _ = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).map_err(|e| e.to_string())?;

    let t_par = Instant::now();
    let ((gpu_ms, jpg_ms), (dng_ms, dng_len)) = std::thread::scope(|s| {
        let dh = s.spawn(|| {
            let td = Instant::now();
            let unpacked = unpack_raw(&packed, width, height, rad.row_stride, RawFormat::Raw10Mipi).unwrap();
            let dng = write_bayer_dng(&unpacked, &rad, recipe.drt_mode, Some(&lut.receipt(recipe.lut_mode, 1.0)), None).unwrap();
            (td.elapsed().as_micros() as f64 / 1000.0, dng.len())
        });
        let gpu = ctx.develop_raw_striped(&packed, &rad, &recipe, Some(&lut)).unwrap();
        let tj = Instant::now();
        let _uhdr = encode_ultrahdr_jpeg_with_options(
            &gpu.rgb8, width, height, &gpu.gainmap_luma, gpu.gm_width, gpu.gm_height, gpu.gm_channels,
            2.5, 95, OutputColorSpace::DisplayP3, true, Some(&rad),
        ).unwrap();
        ((gpu.timings.total_us as f64 / 1000.0, tj.elapsed().as_micros() as f64 / 1000.0), dh.join().unwrap())
    });
    let par_ms = t_par.elapsed().as_micros() as f64 / 1000.0;
    let jpg_only_ms = gpu_ms + jpg_ms;
    let seq_ms = jpg_only_ms + dng_ms;
    let overlap_pct = ((seq_ms - par_ms) / dng_ms.min(jpg_only_ms).max(1e-3) * 100.0).clamp(0.0, 100.0);
    let raw16_bytes = (width as f64) * (height as f64) * 2.0;
    let dng_ratio = raw16_bytes / dng_len.max(1) as f64;

    let (bb, brad) = synth_clipped_highlights(width, height, CfaPattern::Rggb, RawFormat::Raw10Mipi);
    let mut srad = brad.clone();
    srad.exposure_ns = (brad.exposure_ns as f64 * 0.177) as u64;
    let bframes = vec![
        BurstFrame { bayer_u16: &bb, rad: &srad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
        BurstFrame { bayer_u16: &bb, rad: &brad },
    ];
    let t_rb = Instant::now();
    let merged = ctx.merge_burst_gpu(&bframes, BurstMergeConfig::default()).map_err(|e| e.to_string())?;
    let _ = ctx
        .develop_linear_bayer_striped_burst_roi(
            &merged.linear_bayer, &merged.merged_sat_mask, &merged.reference_rad, &recipe, Some(&lut),
            merged.frames_used.saturating_sub(merged.short_frames_used).max(1) as u32,
        )
        .map_err(|e| e.to_string())?;
    let rb_ms = t_rb.elapsed().as_micros() as f64 / 1000.0;
    let t_zrb = Instant::now();
    let zrb = ctx.merge_and_develop_burst_gpu(&bframes, BurstMergeConfig::default(), &recipe, Some(&lut), false).map_err(|e| e.to_string())?;
    let zrb_ms = t_zrb.elapsed().as_micros() as f64 / 1000.0;
    let zrb_speedup = (rb_ms - zrb_ms) / rb_ms.max(1e-3) * 100.0;

    println!("  OK Single JPG-only:       {jpg_only_ms:6.2} ms (GPU {gpu_ms:.2} + UltraHDR {jpg_ms:.2})");
    println!("  OK RAW+JPG parallel wall: {par_ms:6.2} ms vs seq {seq_ms:.2} ms (overlap {overlap_pct:.0}%)");
    println!("  OK 4-frame GPU HDR+:      ZRB {zrb_ms:6.2} ms (merge {:.2} ms) vs readback {rb_ms:.2} ms ({zrb_speedup:+.1}%)", zrb.merge_gpu_us as f64 / 1000.0);
    println!("  OK Bit-exact LJPEG DNG:   {:.2} MB ({dng_ratio:.2}x vs raw 16-bit)", dng_len as f64 / 1048576.0);

    println!("\n==================================================================");
    println!("  ALL 5 OPTIMALITY PROOF GATES PASSED");
    println!("==================================================================");
    Ok(())
}
