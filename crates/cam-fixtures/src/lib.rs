#![forbid(unsafe_code)]

use cam_core::{CfaPattern, FrameRadiometry, RawFormat};

/// Deterministic 24-patch synthetic ColorChecker linear XYZ-D50 approximations (normalized).
/// Ordered 4 rows x 6 cols, including neutral gray ramp on bottom row.
pub const COLORCHECKER_24_LINEAR_RGB: [[f32; 3]; 24] = [
    // Row 1: dark skin, light skin, blue sky, foliage, blue flower, bluish green
    [0.180, 0.088, 0.056],
    [0.540, 0.300, 0.215],
    [0.115, 0.200, 0.360],
    [0.105, 0.145, 0.052],
    [0.240, 0.220, 0.440],
    [0.145, 0.510, 0.400],
    // Row 2: orange, purplish blue, moderate red, purple, yellow green, orange yellow
    [0.640, 0.205, 0.032],
    [0.075, 0.108, 0.400],
    [0.530, 0.095, 0.112],
    [0.115, 0.045, 0.165],
    [0.370, 0.520, 0.050],
    [0.720, 0.365, 0.030],
    // Row 3: blue, green, red, yellow, magenta, cyan
    [0.042, 0.068, 0.320],
    [0.078, 0.315, 0.062],
    [0.430, 0.045, 0.045],
    [0.760, 0.580, 0.035],
    [0.490, 0.092, 0.310],
    [0.035, 0.275, 0.415],
    // Row 4: white, neutral 8, neutral 6.5, neutral 5, neutral 3.5, black
    [0.900, 0.900, 0.900],
    [0.580, 0.580, 0.580],
    [0.355, 0.355, 0.355],
    [0.195, 0.195, 0.195],
    [0.090, 0.090, 0.090],
    [0.032, 0.032, 0.032],
];

/// Pack 10-bit pixel values (0..=1023) into MIPI RAW10 layout (5 bytes per 4 pixels)
/// with arbitrary `row_stride >= (width / 4) * 5`.
pub fn pack_raw10_mipi(pixels: &[u16], width: u32, height: u32, row_stride: u32) -> Vec<u8> {
    assert_eq!(pixels.len(), (width * height) as usize);
    let min_bytes = (width as usize / 4) * 5;
    let stride = row_stride as usize;
    assert!(stride >= min_bytes && width % 4 == 0);
    let mut out = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        let row_out = &mut out[y * stride..y * stride + stride];
        let row_in = &pixels[y * width as usize..(y + 1) * width as usize];
        for g in 0..(width as usize / 4) {
            let p0 = row_in[g * 4].min(1023);
            let p1 = row_in[g * 4 + 1].min(1023);
            let p2 = row_in[g * 4 + 2].min(1023);
            let p3 = row_in[g * 4 + 3].min(1023);
            let base = g * 5;
            row_out[base] = (p0 >> 2) as u8;
            row_out[base + 1] = (p1 >> 2) as u8;
            row_out[base + 2] = (p2 >> 2) as u8;
            row_out[base + 3] = (p3 >> 2) as u8;
            row_out[base + 4] = ((p0 & 3) | ((p1 & 3) << 2) | ((p2 & 3) << 4) | ((p3 & 3) << 6)) as u8;
        }
    }
    out
}

/// Pack 12-bit pixel values (0..=4095) into MIPI RAW12 layout (3 bytes per 2 pixels).
pub fn pack_raw12_mipi(pixels: &[u16], width: u32, height: u32, row_stride: u32) -> Vec<u8> {
    assert_eq!(pixels.len(), (width * height) as usize);
    let min_bytes = (width as usize / 2) * 3;
    let stride = row_stride as usize;
    assert!(stride >= min_bytes && width % 2 == 0);
    let mut out = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        let row_out = &mut out[y * stride..y * stride + stride];
        let row_in = &pixels[y * width as usize..(y + 1) * width as usize];
        for g in 0..(width as usize / 2) {
            let p0 = row_in[g * 2].min(4095);
            let p1 = row_in[g * 2 + 1].min(4095);
            let base = g * 3;
            row_out[base] = (p0 >> 4) as u8;
            row_out[base + 1] = (p1 >> 4) as u8;
            row_out[base + 2] = ((p0 & 0xF) | ((p1 & 0xF) << 4)) as u8;
        }
    }
    out
}

/// Returns a clean synthetic FrameRadiometry with realistic per-phase black/white levels,
/// valid D65/StdA color matrices, and neutral WB unless overridden.
pub fn default_radiometry(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    format: RawFormat,
) -> FrameRadiometry {
    let max_code = format.max_sensor_code() as f32;
    let black = if format == RawFormat::Raw16Unpacked { 512.0 } else if format == RawFormat::Raw12Mipi { 256.0 } else { 64.0 };
    let stride = match format {
        RawFormat::Raw10Mipi => ((width / 4) * 5 + 15) & !15, // include realistic padding
        RawFormat::Raw12Mipi => ((width / 2) * 3 + 15) & !15,
        RawFormat::Raw16Unpacked => width * 2,
    };
    FrameRadiometry {
        width,
        height,
        row_stride: stride,
        raw_format: format,
        cfa_pattern: cfa,
        active_crop: [0, 0, height, width],
        black_level_cfa: [black, black + 0.5, black + 0.5, black + 1.0],
        white_level_cfa: [max_code; 4],
        ceiling_cfa: [max_code; 4],
        as_shot_neutral: [0.55, 1.0, 0.65],
        analog_balance: [1.0, 1.0, 1.0],
        baseline_exposure_ev: 0.0,
        // Identity-ish camera matrices (XYZ D50 -> Camera) for deterministic synthetic tests
        color_matrix_1: [
            [1.65, -0.45, -0.10],
            [-0.42, 1.32, 0.12],
            [0.02, -0.18, 1.25],
        ],
        color_matrix_2: [
            [1.52, -0.40, -0.08],
            [-0.38, 1.28, 0.10],
            [0.03, -0.14, 1.18],
        ],
        illuminant_1: 17, // StdA 2856K
        illuminant_2: 21, // D65 6504K
        forward_matrix_1: None,
        forward_matrix_2: None,
        lsc_grid_dims: [1, 1],
        lsc_gains_4phase: vec![1.0, 1.0, 1.0, 1.0],
        exposure_ns: 8_333_333,
        iso: 100,
        focus_diopter: 0.5,
        focal_length_mm: 5.5,
        f_number: 1.68,
        timestamp_ns: 1_000_000_000,
        ois_samples: Vec::new(),
        observed_vendor_hdr_bits: 0,
        lens_id: "0".to_string(),
        camera_model: "Rawstock Synthetic Camera".to_string(),
        orientation: 1,
        noise_profile: [[0.0; 2]; 4],
        hot_pixels: Vec::new(),
        post_raw_sensitivity_boost: 100,
        lens_intrinsic: None,
        lens_distortion: None,
        tca_red_poly: [1.0, 0.0, 0.0],
        tca_blue_poly: [1.0, 0.0, 0.0],
        capture_datetime_utc: "2026:12:22 17:30:00".to_string(),
        capture_datetime_offset: "+08:00".to_string(),
        hdr_dcg_active: false,
        hw_hdr_mode: String::new(),
        face_rois: Vec::new(),
        hal_tonemap_curve: Vec::new(),
        vf_prelut_luma_quantiles: Vec::new(),
        vf_prelut_grid_16x12: Vec::new(),
        vf_prelut_rgb_16x12: Vec::new(),
        calibration_transform_1: None,
        calibration_transform_2: None,
        hal_color_transform: None,
        hal_color_gains: None,
        hal_curve_ev: 0.0,
        preview_still_ev_delta: 0.0,
        sensor_pitch_um: 0.0,
        ettr_lift_ev: 0.0,
        preview_color_space: None,
        hal_gains_same_frame: true,
        awb_cct_delta_mired: 0.0,
        vf_snap_age_ms: -1,
        vf_payload_age_ms: -1,
        vf_sensor_ts_valid: true,
        backlit_push_achieved_ev: 0.0,
        unpushed_base_exposure_ns: 0,
        unpushed_base_iso: 0,
        unpushed_base_boost: 100,
        exposure_measured_valid: true,
        baseline_exposure_valid: false,
        backlit_push_eligible: true,
        focal_length_35mm: 0,
        lens_model: String::new(),
        capture_subsec: String::new(),
    }
}

/// Generates a 17x17 4-phase radial vignette + slight edge color cast matching HP5 f/1.68 / OV50M.
pub fn synth_lsc_vignette(rows: u16, cols: u16) -> Vec<f32> {
    let mut out = Vec::with_capacity(4 * rows as usize * cols as usize);
    let phase_tint = [1.08_f32, 1.00, 1.00, 1.05];
    for p in 0..4 {
        for r in 0..rows {
            let v = if rows > 1 { r as f32 / (rows - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
            for c in 0..cols {
                let u = if cols > 1 { c as f32 / (cols - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
                let r2 = (u * u + v * v).min(2.0);
                let gain = 1.0 + 0.55 * r2 * phase_tint[p];
                out.push(gain);
            }
        }
    }
    out
}

/// Returns a fake placeholder sRGB/identity ForwardMatrix commonly emitted by Android HAL DngCreator.
pub fn synth_fake_hal_forward_matrix() -> [[f64; 3]; 3] {
    [
        [0.4360747, 0.3850649, 0.1430804],
        [0.2225045, 0.7168786, 0.0606169],
        [0.0139322, 0.0971045, 0.7141733],
    ]
}

fn encode_sensor_dn(norm: f32, rad: &FrameRadiometry, phase: usize) -> u16 {
    let bl = rad.black_level_cfa[phase];
    let wl = rad.white_level_cfa[phase];
    let dn = bl + norm.clamp(0.0, 1.0) * (wl - bl);
    dn.round().clamp(0.0, rad.raw_format.max_sensor_code() as f32) as u16
}

/// Generates a 24-patch ColorChecker mosaic in linear camera RGB (with inverse WB applied
/// so that applying `rad.wb_gains()` restores exact neutral gray patches).
pub fn synth_colorchecker_24(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    format: RawFormat,
) -> (Vec<u16>, FrameRadiometry) {
    let rad = default_radiometry(width, height, cfa, format);
    let mut bayer = vec![0u16; (width * height) as usize];
    for y in 0..height {
        let row = ((y * 4) / height).min(3) as usize;
        for x in 0..width {
            let col = ((x * 6) / width).min(5) as usize;
            let rgb = COLORCHECKER_24_LINEAR_RGB[row * 6 + col];
            let c_idx = cfa.color_at(x, y) as usize;
            let phase = cfa.phase_at(x, y);
            let raw_val = rgb[c_idx] * rad.as_shot_neutral[c_idx] as f32;
            bayer[(y * width + x) as usize] = encode_sensor_dn(raw_val, &rad, phase);
        }
    }
    (bayer, rad)
}

/// Generates a clipped-highlight scene (bright central disk where G saturates at 1.0 while
/// R and B remain below clipping before WB, which triggers pink highlights if naive WB runs first!).
pub fn synth_clipped_highlights(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    format: RawFormat,
) -> (Vec<u16>, FrameRadiometry) {
    let mut rad = default_radiometry(width, height, cfa, format);
    // Strong WB multipliers make naive clipping turn bright magenta/pink!
    rad.as_shot_neutral = [0.46, 1.0, 0.54];
    rad.lsc_grid_dims = [17, 17];
    rad.lsc_gains_4phase = synth_lsc_vignette(17, 17);
    let mut bayer = vec![0u16; (width * height) as usize];
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let max_r = width.min(height) as f32 * 0.45;
    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt() / max_r;
            // Smooth bright white/sun disk pushing linear intensity up to 2.0 (clips sensor!).
            let intensity = if d < 1.0 { 2.0 * (1.0 - d * d * 0.85) } else { 0.18 };
            let c_idx = cfa.color_at(x, y) as usize;
            let phase = cfa.phase_at(x, y);
            let lsc = rad.sample_lsc(phase, x as f32 / (width - 1) as f32, y as f32 / (height - 1) as f32);
            // Sensor sees light attenuated by vignette & neutral factor
            let sensor_val = (intensity * rad.as_shot_neutral[c_idx] as f32) / lsc;
            bayer[(y * width + x) as usize] = encode_sensor_dn(sensor_val, &rad, phase);
        }
    }
    (bayer, rad)
}

/// Generates a smooth monotonic horizontal neutral gray ramp spanning shadows to highlights.
pub fn synth_gray_ramp_16bit(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    format: RawFormat,
) -> (Vec<u16>, FrameRadiometry) {
    let rad = default_radiometry(width, height, cfa, format);
    let mut bayer = vec![0u16; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let t = x as f32 / (width.saturating_sub(1).max(1)) as f32;
            let c_idx = cfa.color_at(x, y) as usize;
            let phase = cfa.phase_at(x, y);
            // Gamma-spread sensor linear values so shadows & highlights are both densely tested.
            let lin = (0.002 + 0.996 * t * t).min(0.998);
            let raw_val = lin * rad.as_shot_neutral[c_idx] as f32;
            bayer[(y * width + x) as usize] = encode_sensor_dn(raw_val, &rad, phase);
        }
    }
    (bayer, rad)
}

/// Generates high-frequency diagonal edges and radial zone-plate patterns to stress RCD demosaicing.
pub fn synth_high_freq_edges(
    width: u32,
    height: u32,
    cfa: CfaPattern,
    format: RawFormat,
) -> (Vec<u16>, FrameRadiometry) {
    let rad = default_radiometry(width, height, cfa, format);
    let mut bayer = vec![0u16; (width * height) as usize];
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r2 = (dx * dx + dy * dy) / ((width.min(height) as f32) * 0.8);
            let pat = 0.40 + 0.25 * (r2 * 0.35).cos() + 0.15 * ((x as f32 + y as f32) * 0.5).sin();
            let c_idx = cfa.color_at(x, y) as usize;
            let phase = cfa.phase_at(x, y);
            let raw_val = pat * rad.as_shot_neutral[c_idx] as f32;
            bayer[(y * width + x) as usize] = encode_sensor_dn(raw_val, &rad, phase);
        }
    }
    (bayer, rad)
}
