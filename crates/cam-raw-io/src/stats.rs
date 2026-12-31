//! Fast zero-unsafe RAW bit-depth, dynamic-range, sharpness, and noise diagnostics.
//! Used by the one-tap AutoTune profiler to verify 16-bit `RAW_SENSOR`, LOFIC/DCG reality,
//! and whether vendor ISP keys blur fine details or break linearity.

use cam_core::{FrameRadiometry, RawFormat};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct RawBitDepthReport {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub declared_white_level: f32,
    pub black_level_mean: f32,
    pub min_code: u16,
    pub max_code: u16,
    pub p999_code: u16,
    pub codes_above_1023: u32,
    pub codes_above_4095: u32,
    pub codes_above_16383: u32,
    pub lsb_nonzero_mod16_bins: u32,
    pub effective_bits_est: f32,
    pub clip_frac: f32,
    pub effective_dr_stops: f32,
    pub luma_noise_sigma_norm: f32,
    pub chroma_noise_sigma_norm: f32,
    pub laplacian_sharpness: f32,
    pub has_true_gt10bit: bool,
    pub verdict_zh: String,
}

#[inline]
fn decode_pixel_sample(raw: &[u8], x: usize, y: usize, row_stride: usize, fmt: RawFormat) -> u16 {
    let Some(row_off) = y.checked_mul(row_stride) else { return 0; };
    match fmt {
        RawFormat::Raw16Unpacked => {
            let Some(off) = x.checked_mul(2).and_then(|c| row_off.checked_add(c)) else { return 0; };
            if off.checked_add(1).is_some_and(|e| e < raw.len()) {
                u16::from_le_bytes([raw[off], raw[off + 1]])
            } else {
                0
            }
        }
        RawFormat::Raw10Mipi => {
            let grp = x / 4;
            let lane = x % 4;
            let Some(off) = grp.checked_mul(5).and_then(|c| row_off.checked_add(c)) else { return 0; };
            if off.checked_add(4).is_some_and(|e| e < raw.len()) {
                let hi = raw[off + lane] as u16;
                let lo = ((raw[off + 4] >> (lane * 2)) & 0x03) as u16;
                (hi << 2) | lo
            } else {
                0
            }
        }
        RawFormat::Raw12Mipi => {
            let grp = x / 2;
            let lane = x % 2;
            let Some(off) = grp.checked_mul(3).and_then(|c| row_off.checked_add(c)) else { return 0; };
            if off.checked_add(2).is_some_and(|e| e < raw.len()) {
                if lane == 0 {
                    ((raw[off] as u16) << 4) | ((raw[off + 2] & 0x0F) as u16)
                } else {
                    ((raw[off + 1] as u16) << 4) | (((raw[off + 2] >> 4) & 0x0F) as u16)
                }
            } else {
                0
            }
        }
    }
}

/// Computes robust median absolute deviation (scaled to Gaussian sigma).
fn mad_sigma(vals: &mut [f32]) -> f32 {
    if vals.len() < 8 {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = vals[vals.len() / 2];
    for v in vals.iter_mut() {
        *v = (*v - med).abs();
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vals[vals.len() / 2] * 1.4826
}

/// Analyzes packed or unpacked RAW bytes without copying the entire 12.6–200 MP frame.
pub fn analyze_raw_bit_depth(raw: &[u8], rad: &FrameRadiometry) -> RawBitDepthReport {
    let w = rad.width as usize;
    let h = rad.height as usize;
    let stride = rad.row_stride as usize;
    let fmt = rad.raw_format;
    if w < 4 || h < 4 || stride == 0 || raw.is_empty() {
        return RawBitDepthReport {
            width: rad.width, height: rad.height, format: format!("{fmt:?}"),
            declared_white_level: rad.white_level_cfa[0], black_level_mean: 0.0,
            min_code: 0, max_code: 0, p999_code: 0,
            codes_above_1023: 0, codes_above_4095: 0, codes_above_16383: 0,
            lsb_nonzero_mod16_bins: 0, effective_bits_est: 0.0, clip_frac: 0.0,
            effective_dr_stops: 0.0, luma_noise_sigma_norm: 0.0, chroma_noise_sigma_norm: 0.0,
            laplacian_sharpness: 0.0, has_true_gt10bit: false,
            verdict_zh: "RAW 缓冲无效或尺寸过小，跳过位深分析".into(),
        };
    }
    let black_mean = 0.25 * (rad.black_level_cfa[0] + rad.black_level_cfa[1] + rad.black_level_cfa[2] + rad.black_level_cfa[3]);
    let white_max = rad.white_level_cfa.into_iter().fold(1023.0f32, f32::max).max(black_mean + 1.0);
    let span = (white_max - black_mean).max(1.0);

    // Sample Bayer quads on a regular stride targeting ~256k pixels (fast < 10 ms).
    let step_q = (((w / 2) * (h / 2) / 65_536) as f32).sqrt().round().max(1.0) as usize;
    let step = step_q * 2;

    let mut min_code = u16::MAX;
    let mut max_code = 0u16;
    let mut above_1023 = 0u32;
    let mut above_4095 = 0u32;
    let mut above_16383 = 0u32;
    let mut clipped = 0u64;
    let mut total = 0u64;
    let mut lsb_bins = [false; 16];
    let mut hist = vec![0u32; 4096];
    let mut all_samples_hi = Vec::new();

    let mut y = 2usize;
    while y + 2 < h {
        let mut x = 2usize;
        while x + 2 < w {
            for dy in 0..2 {
                for dx in 0..2 {
                    let v = decode_pixel_sample(raw, x + dx, y + dy, stride, fmt);
                    min_code = min_code.min(v);
                    max_code = max_code.max(v);
                    if v > 1023 { above_1023 += 1; }
                    if v > 4095 { above_4095 += 1; }
                    if v > 16383 { above_16383 += 1; }
                    if (v as f32) >= white_max * 0.995 { clipped += 1; }
                    lsb_bins[(v & 0x0F) as usize] = true;
                    if v < 4096 {
                        hist[v as usize] += 1;
                    } else {
                        all_samples_hi.push(v);
                    }
                    total += 1;
                }
            }
            x += step;
        }
        y += step;
    }

    if total == 0 {
        min_code = 0;
    }
    let p999_target = (total as f64 * 0.999) as u64;
    let mut p999_code = max_code;
    let low_total: u64 = hist.iter().map(|&c| c as u64).sum();
    if p999_target < low_total {
        let mut acc = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            acc += c as u64;
            if acc >= p999_target {
                p999_code = i as u16;
                break;
            }
        }
    } else if !all_samples_hi.is_empty() {
        all_samples_hi.sort_unstable();
        let idx = ((p999_target - low_total) as usize).min(all_samples_hi.len() - 1);
        p999_code = all_samples_hi[idx];
    }

    let lsb_nonzero = lsb_bins.iter().filter(|&&b| b).count() as u32;
    let has_true_gt10bit = above_1023 > 0 || (white_max > 1024.0 && lsb_nonzero > 4);
    let effective_bits_est = if max_code <= 1023 && white_max <= 1024.0 {
        10.0
    } else if max_code <= 4095 {
        if lsb_nonzero >= 12 { 12.0 } else { 10.0 + (lsb_nonzero as f32 / 16.0) * 2.0 }
    } else if max_code <= 16383 {
        14.0
    } else {
        16.0
    };

    // High-pass Bayer green Laplacian sharpness + MAD luma/chroma noise on a 128x128 grid.
    let phases = rad.cfa_pattern.rgb_phases();
    let (r_p, g1_p, g2_p, b_p) = (phases[0], phases[1], phases[2], phases[3]);
    let mut luma_hp = Vec::with_capacity(16_384);
    let mut chroma_rg = Vec::with_capacity(16_384);
    let mut lap_energy_sum = 0.0f64;
    let mut lap_count = 0u64;
    let n_step = step.max(4);
    let mut ny = 4usize;
    while ny + 4 < h {
        let mut nx = 4usize;
        while nx + 4 < w {
            let q = |px: usize, py: usize, ph: usize| -> f32 {
                let raw_v = decode_pixel_sample(raw, px + (ph & 1), py + (ph >> 1), stride, fmt) as f32;
                ((raw_v - black_mean) / span).clamp(0.0, 4.0)
            };
            let g0 = 0.5 * (q(nx, ny, g1_p) + q(nx, ny, g2_p));
            let r0 = q(nx, ny, r_p);
            let b0 = q(nx, ny, b_p);
            if g0 > 0.03 && g0 < 0.85 {
                let gl = 0.5 * (q(nx - 2, ny, g1_p) + q(nx - 2, ny, g2_p));
                let gr = 0.5 * (q(nx + 2, ny, g1_p) + q(nx + 2, ny, g2_p));
                let gu = 0.5 * (q(nx, ny - 2, g1_p) + q(nx, ny - 2, g2_p));
                let gd = 0.5 * (q(nx, ny + 2, g1_p) + q(nx, ny + 2, g2_p));
                let lap = gl + gr + gu + gd - 4.0 * g0;
                lap_energy_sum += (lap * lap) as f64;
                lap_count += 1;
                if luma_hp.len() < 16_384 {
                    luma_hp.push(lap * 0.2236); // normalize 4-neighbor Laplacian variance to 1-px noise sigma
                    chroma_rg.push((r0 - g0) - (b0 - g0));
                }
            }
            nx += n_step;
        }
        ny += n_step;
    }

    let luma_noise = mad_sigma(&mut luma_hp);
    let chroma_noise = mad_sigma(&mut chroma_rg) * 0.5;
    let laplacian_sharpness = if lap_count > 0 {
        (lap_energy_sum / lap_count as f64).sqrt() as f32
    } else {
        0.0
    };
    let effective_dr_stops = if luma_noise > 1e-6 {
        let peak_norm = ((p999_code as f32 - black_mean) / span).max(0.01);
        (peak_norm / luma_noise).log2().clamp(0.0, 18.0)
    } else {
        effective_bits_est
    };
    let clip_frac = if total > 0 { clipped as f32 / total as f32 } else { 0.0 };
    let fmt_str = match fmt {
        RawFormat::Raw16Unpacked => "RAW_SENSOR_16BIT",
        RawFormat::Raw12Mipi => "RAW12_MIPI",
        RawFormat::Raw10Mipi => "RAW10_MIPI",
    };

    let verdict_zh = if fmt == RawFormat::Raw16Unpacked && has_true_gt10bit {
        format!(
            "检测到真实高于 10-bit 数据（峰值 {max_code}，超过 1023 采样 {above_1023} 个），继续保持 16-bit RAW_SENSOR"
        )
    } else if fmt == RawFormat::Raw16Unpacked {
        format!(
            "当前为 16-bit 容器（峰值 {max_code}，宣称白电平 {white_max:.0}），本帧高光未突破 1023；保持 16-bit 以兼容 LOFIC/DCG 突发高光"
        )
    } else {
        format!("当前流为 {fmt_str}（峰值 {max_code}），有效估算 {effective_bits_est:.1}-bit")
    };

    RawBitDepthReport {
        width: rad.width,
        height: rad.height,
        format: fmt_str.into(),
        declared_white_level: white_max,
        black_level_mean: black_mean,
        min_code,
        max_code,
        p999_code,
        codes_above_1023: above_1023,
        codes_above_4095: above_4095,
        codes_above_16383: above_16383,
        lsb_nonzero_mod16_bins: lsb_nonzero,
        effective_bits_est,
        clip_frac,
        effective_dr_stops,
        luma_noise_sigma_norm: luma_noise,
        chroma_noise_sigma_norm: chroma_noise,
        laplacian_sharpness,
        has_true_gt10bit,
        verdict_zh,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rad(w: u32, h: u32, fmt: RawFormat, white: f32) -> FrameRadiometry {
        let stride = match fmt {
            RawFormat::Raw16Unpacked => w * 2,
            RawFormat::Raw10Mipi => (w / 4) * 5,
            RawFormat::Raw12Mipi => (w / 2) * 3,
        };
        serde_json::from_value(serde_json::json!({
            "width": w, "height": h, "row_stride": stride,
            "raw_format": match fmt {
                RawFormat::Raw16Unpacked => "Raw16Unpacked",
                RawFormat::Raw10Mipi => "Raw10Mipi",
                RawFormat::Raw12Mipi => "Raw12Mipi",
            },
            "cfa_pattern": "Rggb",
            "active_crop": [0, 0, w, h],
            "black_level_cfa": [64.0, 64.0, 64.0, 64.0],
            "white_level_cfa": [white, white, white, white],
            "ceiling_cfa": [white, white, white, white],
            "as_shot_neutral": [0.5, 1.0, 0.6],
            "analog_balance": [1.0, 1.0, 1.0],
            "baseline_exposure_ev": 0.0,
            "color_matrix_1": [[1,0,0],[0,1,0],[0,0,1]],
            "color_matrix_2": [[1,0,0],[0,1,0],[0,0,1]],
            "illuminant_1": 17, "illuminant_2": 21,
            "lsc_grid_dims": [1, 1],
            "lsc_gains_4phase": [1, 1, 1, 1],
            "exposure_ns": 10000000, "iso": 100, "focus_diopter": 0.0,
            "focal_length_mm": 5.8, "f_number": 1.7, "timestamp_ns": 0,
            "ois_samples": [], "observed_vendor_hdr_bits": 0,
            "lens_id": "2", "camera_model": "Rawstock", "orientation": 1
        }))
        .expect("rad")
    }

    #[test]
    fn detects_true_12bit_inside_raw16_vs_10bit_ceiling() {
        let (w, h) = (64usize, 64usize);
        let mut raw16_hi = vec![0u8; w * h * 2];
        for i in 0..(w * h) {
            let v = (200 + (i * 19) % 2800) as u16;
            raw16_hi[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let rep_hi = analyze_raw_bit_depth(&raw16_hi, &make_rad(64, 64, RawFormat::Raw16Unpacked, 4095.0));
        assert!(rep_hi.has_true_gt10bit);
        assert!(rep_hi.codes_above_1023 > 100);
        assert!(rep_hi.effective_bits_est >= 11.5);

        let mut raw16_10b = vec![0u8; w * h * 2];
        for i in 0..(w * h) {
            let v = (100 + (i * 7) % 900) as u16;
            raw16_10b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        let rep_10 = analyze_raw_bit_depth(&raw16_10b, &make_rad(64, 64, RawFormat::Raw16Unpacked, 1023.0));
        assert!(!rep_10.has_true_gt10bit);
        assert_eq!(rep_10.codes_above_1023, 0);
        assert!((rep_10.effective_bits_est - 10.0).abs() < 1e-3);
    }
}
