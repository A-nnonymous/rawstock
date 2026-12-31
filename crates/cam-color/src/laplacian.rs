use cam_core::P3_LUM;
use rayon::prelude::*;

fn gaussian_blur_5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            row[x] = (src[base + xm2]
                + 4.0 * src[base + xm1]
                + 6.0 * src[base + x]
                + 4.0 * src[base + xp1]
                + src[base + xp2])
                * (1.0 / 16.0);
        }
    });
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let ym2 = y.saturating_sub(2) * w;
        let ym1 = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp1 = (y + 1).min(h - 1) * w;
        let yp2 = (y + 2).min(h - 1) * w;
        for x in 0..w {
            row[x] = (tmp[ym2 + x]
                + 4.0 * tmp[ym1 + x]
                + 6.0 * tmp[y0 + x]
                + 4.0 * tmp[yp1 + x]
                + tmp[yp2 + x])
                * (1.0 / 16.0);
        }
    });
    out
}

fn downsample_2x(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let sy = (y * 2).min(h - 1);
        for x in 0..nw {
            out[y * nw + x] = src[sy * w + (x * 2).min(w - 1)];
        }
    }
    (out, nw, nh)
}

fn upsample_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    let sx_scale = if dw > 1 { (sw.saturating_sub(1)) as f32 / (dw - 1) as f32 } else { 0.0 };
    let sy_scale = if dh > 1 { (sh.saturating_sub(1)) as f32 / (dh - 1) as f32 } else { 0.0 };
    for y in 0..dh {
        let gy = y as f32 * sy_scale;
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = gy - y0 as f32;
        for x in 0..dw {
            let gx = x as f32 * sx_scale;
            let x0 = gx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = gx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[y * dw + x] = top + (bot - top) * fy;
        }
    }
    out
}

/// Zero-halo luminance-only Fast Local Laplacian micro-contrast in log2-luminance space.
/// Preserves full HDR headroom (`> 1.0`) and exact RGB chromaticity ratios (`R:G:B` invariant).
pub fn apply_local_laplacian_luma(rgb: &mut [[f32; 3]], width: u32, height: u32, strength: f32) {
    apply_local_laplacian_luma_damped(rgb, width, height, strength, 0.0, 0.0);
}

/// Noise-damped variant preventing shadow grain amplification under local contrast boosts.
/// Noise-damped multi-scale Local Laplacian using sensor-space `cam_lum` and radial LSC `[g_center, g_corner]`.
#[allow(clippy::too_many_arguments)]
pub fn apply_local_laplacian_luma_damped_with_lsc(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    strength: f32,
    noise_s: f32,
    noise_o: f32,
    cam_lum: [f32; 3],
    lsc_cc: [f32; 2],
) {
    let s = strength.clamp(-0.5, 1.0);
    if s.abs() < 1e-4 || width < 8 || height < 8 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let eps = 1e-4_f32;
    let cx_f = (w.saturating_sub(1)) as f32 * 0.5;
    let cy_f = (h.saturating_sub(1)) as f32 * 0.5;
    let inv_r2_max = 1.0 / (cx_f * cx_f + cy_f * cy_f).max(1.0);
    let g_center = lsc_cc[0].max(0.5);
    let g_corner = lsc_cc[1].max(g_center);

    let mut luma = vec![0.0f32; w * h];
    let mut log_y = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        let p = rgb[i];
        let y = (cam_lum[0] * p[0] + cam_lum[1] * p[1] + cam_lum[2] * p[2]).max(0.0);
        luma[i] = y;
        log_y[i] = (y + eps).log2();
    }

    // 3-level Gaussian pyramid (1, 1/2, 1/4)
    let g0 = gaussian_blur_5(&log_y, w, h);
    let (d1, w1, h1) = downsample_2x(&g0, w, h);
    let g1 = gaussian_blur_5(&d1, w1, h1);
    let (d2, w2, h2) = downsample_2x(&g1, w1, h1);
    let g2 = gaussian_blur_5(&d2, w2, h2);

    // Remap Laplacian detail bands with smooth Gaussian edge-aware gate (zero halos on high-contrast edges!).
    let sigma_r = 0.45_f32; // stops
    let inv_2s2 = 1.0 / (2.0 * sigma_r * sigma_r);
    let remap = |det: f32, weight: f32, damp: f32| -> f32 {
        let gate = (-det * det * inv_2s2).exp();
        det * (1.0 + s * weight * gate * damp)
    };

    let up_g2 = upsample_bilinear(&g2, w2, h2, w1, h1);
    let has_noise = noise_s > 0.0 || noise_o > 0.0;
    let mut damp_full = vec![1.0f32; w * h];
    if has_noise {
        for i in 0..(w * h) {
            let y = i / w;
            let x = i - y * w;
            let dx = x as f32 - cx_f;
            let dy = y as f32 - cy_f;
            let r2 = ((dx * dx + dy * dy) * inv_r2_max).clamp(0.0, 1.0);
            let lsc_est = (g_center + (g_corner - g_center) * r2).max(1.0);
            let y0 = luma[i];
            let v = (lsc_est * noise_s * y0 + lsc_est * lsc_est * noise_o).max(1e-7);
            damp_full[i] = (y0 * y0) / (y0 * y0 + (v * 12.0).max(1e-5));
        }
    }
    let (damp_l1, _, _) = downsample_2x(&damp_full, w, h);
    let mut l1_out = vec![0.0f32; w1 * h1];
    for i in 0..(w1 * h1) {
        let det = g1[i] - up_g2[i];
        l1_out[i] = up_g2[i] + remap(det, 0.75, damp_l1[i]);
    }

    let up_l1 = upsample_bilinear(&l1_out, w1, h1, w, h);
    let mut l_out = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        let det = log_y[i] - up_l1[i];
        l_out[i] = up_l1[i] + remap(det, 1.0, damp_full[i]);
    }

    for i in 0..(w * h) {
        let ratio = (l_out[i] - log_y[i]).clamp(-2.5, 2.5).exp2();
        rgb[i][0] = (rgb[i][0] * ratio).max(0.0);
        rgb[i][1] = (rgb[i][1] * ratio).max(0.0);
        rgb[i][2] = (rgb[i][2] * ratio).max(0.0);
    }
}

pub fn apply_local_laplacian_luma_damped(
    rgb: &mut [[f32; 3]],
    width: u32,
    height: u32,
    strength: f32,
    noise_s: f32,
    noise_o: f32,
) {
    apply_local_laplacian_luma_damped_with_lsc(
        rgb,
        width,
        height,
        strength,
        noise_s,
        noise_o,
        P3_LUM,
        [1.0, 1.0],
    );
}
