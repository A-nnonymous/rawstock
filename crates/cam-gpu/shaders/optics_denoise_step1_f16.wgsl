// Lean Single-Entrypoint Native FP16 Step=1 VST Denoise + Shadow-Localized Luma + Fused FCS & 5x5 LoCA (`v2.0.0`).
// WGSM: 4,800 B (`tile[400]` 3,200 B + `dn_y[400]` f32 1,600 B -> 6 WGs/SP on Adreno 840!).
// Pure-ALU f16 for winsorize/FCS/LoCA while keeping variance/cov/dn_y strictly f32 for 0-LSB shadow parity.

enable f16;

struct OpticsParams {
    width: u32,
    height: u32,
    stripe_y: u32,
    stripe_h: u32,
    out_y_off: u32,
    out_y_h: u32,
    local_contrast: f32,
    psf_strength: f32,
    luma_denoise: f32,
    noise_var: f32,
    tca_enable: u32,
    chroma_denoise: f32,
    denoise_step: u32,
    denoise_flags: u32,
    pad0: u32,
    pad1: u32,
    tca_red: vec4<f32>,
    tca_blue: vec4<f32>,
    denoise_params: vec4<f32>,
    cam_lum_lsc: vec4<f32>,
    lsc_extra: vec4<f32>,
    ldc_k: vec4<f32>,          // .x=shadow_jac, .y=shadow_knee_y, .z=user_denoise_scale, .w=0
    ldc_intr0: vec4<f32>,
    ldc_intr1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<vec2<u32>>;

var<workgroup> tile: array<vec2<u32>, 400>;
var<workgroup> dn_y: array<f32, 400>;

fn tile_stride_w() -> u32 {
    return select(params.pad1, params.width, params.pad1 == 0u);
}

fn pack_rgb(c: vec3<f32>) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(-1.0), vec3<f32>(65000.0));
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, 0.0)));
}

fn unpack_rgb(p: vec2<u32>) -> vec3<f32> {
    let xy = unpack2x16float(p.x);
    let z0 = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, z0.x);
}

fn unpack_rgb_h(p: vec2<u32>) -> vec3<f16> {
    let xy = unpack2x16float(p.x);
    let z0 = unpack2x16float(p.y);
    return vec3<f16>(f16(xy.x), f16(xy.y), f16(z0.x));
}

fn load_px_raw(x: i32, y: i32) -> vec2<u32> {
    let sw = tile_stride_w();
    let cx = u32(clamp(x, 0, i32(sw) - 1));
    let cy = u32(clamp(y, 0, i32(params.stripe_h) - 1));
    return src_rgb[cy * sw + cx];
}

fn bspline_w(ox: i32, oy: i32) -> f32 {
    let wx = select(1.0, 2.0, ox == 0);
    let wy = select(1.0, 2.0, oy == 0);
    return wx * wy;
}

@compute @workgroup_size(16, 16, 1)
fn optics_denoise_step1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sw = tile_stride_w();
    let xl = wg.x * 16u + lid.x;
    let gy = wg.y * 16u + lid.y;
    let yl = params.out_y_off + gy;
    let is_active = (xl < sw && gy < params.out_y_h && yl < params.stripe_h);
    let x = params.pad0 + xl;

    let fcs_loca = (params.denoise_flags & 64u) != 0u;
    let rad_load = select(1u, 2u, fcs_loca);
    let tw = select(18u, 20u, fcs_loca);
    let total_px = select(324u, 400u, fcs_loca);
    let base_x = i32(wg.x * 16u) - i32(rad_load);
    let base_y = i32(params.out_y_off + wg.y * 16u) - i32(rad_load);
    let cam_lum = params.cam_lum_lsc.xyz;

    var ti = lidx;
    while (ti < total_px) {
        let ty = select((ti * 3641u) >> 16u, (ti * 3277u) >> 16u, fcs_loca);
        let tx = ti - ty * tw;
        let pk = load_px_raw(base_x + i32(tx), base_y + i32(ty));
        tile[ti] = pk;
        dn_y[ti] = dot(unpack_rgb(pk), cam_lum);
        ti = ti + 256u;
    }
    workgroupBarrier();

    if (!is_active) {
        return;
    }

    let inv_wg = 1.0 / max(cam_lum.y, 1e-4);
    let cs = clamp(params.chroma_denoise, 0.0, 1.0);
    let ls_base = clamp(params.luma_denoise, 0.0, 1.0);
    let sh_jac = max(params.ldc_k.x, 1.0);
    let sh_knee = clamp(select(params.ldc_k.y, 0.06, params.ldc_k.y <= 0.0), 0.03, 0.12);
    let u_scale = clamp(params.ldc_k.z, 0.0, 1.5);
    let g_center = max(params.cam_lum_lsc.w, 0.5);
    let g_corner = max(params.lsc_extra.x, g_center);
    let shadow_luma_enabled = (u_scale > 1e-4) && (sh_jac > 1.01 || g_corner > 2.5);
    let c_tx = i32(lid.x + rad_load);
    let c_ty = i32(lid.y + rad_load);
    let c_idx = u32(c_ty) * tw + u32(c_tx);
    var rgb = unpack_rgb(tile[c_idx]);

    if (cs > 1e-4 || ls_base > 1e-4 || shadow_luma_enabled) {
        let cx_f = f32(params.width - 1u) * 0.5;
        let cy_f = f32(params.height - 1u) * 0.5;
        let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
        let dx_f = f32(x) - cx_f;
        let dy_f = f32(params.stripe_y + yl) - cy_f;
        let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
        let lsc_est = max(mix(g_center, g_corner, r2_full), 1.0);
        let lsc2 = lsc_est * lsc_est;

        let noise_s = params.denoise_params.x;
        let noise_o = params.denoise_params.y;
        let c_boost = max(params.tca_red.w, 1.0);
        let c_ns = noise_s * c_boost;
        let c_no = noise_o * c_boost;
        let yl_mult = max(params.denoise_params.z, 1.0);
        let wiener_floor = params.denoise_params.w;
        let yl_luma_mult = max(params.lsc_extra.w, 0.8);
        let c_mult = max(params.tca_blue.w, 0.25);
        let wr_g = max(params.lsc_extra.y, 0.5);
        let wb_g = max(params.lsc_extra.z, 0.5);

        let y0_cd = dn_y[c_idx];
        let y0_p = max(y0_cd, 0.0);
        let u0 = rgb.x - y0_cd;
        let v0 = rgb.z - y0_cd;

        let wr2 = cam_lum.x * cam_lum.x;
        let wg2 = cam_lum.y * cam_lum.y;
        let wb2 = cam_lum.z * cam_lum.z;
        let om_wr = 1.0 - cam_lum.x;
        let om_wb = 1.0 - cam_lum.z;
        let var_r = max(lsc_est * wr_g * c_ns * max(rgb.x, 0.0) + lsc2 * (wr_g * wr_g) * c_no, 1e-7);
        let var_g = max(lsc_est * c_ns * max(rgb.y, 0.0) + lsc2 * c_no, 1e-7);
        let var_b = max(lsc_est * wb_g * c_ns * max(rgb.z, 0.0) + lsc2 * (wb_g * wb_g) * c_no, 1e-7);

        let var_u_raw = max(om_wr * om_wr * var_r + wg2 * var_g + wb2 * var_b, 1e-8);
        let var_v_raw = max(wr2 * var_r + wg2 * var_g + om_wb * om_wb * var_b, 1e-8);
        let cov_uv_raw = -cam_lum.x * om_wr * var_r + wg2 * var_g - cam_lum.z * om_wb * var_b;
        let s_oct = 0.95;
        let c_scale = max(2.0 * c_mult, 0.5);
        let su = max(var_u_raw * s_oct * c_scale + 1.0e-6, 1e-6);
        let sv = max(var_v_raw * s_oct * c_scale + 1.0e-6, 1e-6);
        let sc = cov_uv_raw * s_oct * c_scale;
        let det_s = max(max(su * sv - sc * sc, su * sv * 0.15), 1e-12);
        let inv_det_s = 1.0 / det_s;
        let i00 = sv * inv_det_s;
        let i11 = su * inv_det_s;
        let i01 = -sc * inv_det_s;

        let y_shot_scale = (wr2 * wr_g + wg2 + wb2 * wb_g) * 1.35;
        let y_read_scale = (wr2 * wr_g * wr_g + wg2 + wb2 * wb_g * wb_g) * 1.35;
        let alpha_y = lsc_est * noise_s * y_shot_scale;
        let sig2_y = lsc2 * noise_o * y_read_scale;
        let s_adj = sig2_y + 0.375 * alpha_y * alpha_y;
        let v0_y = max(alpha_y * y0_p + s_adj, 1e-7);

        var ls = ls_base;
        if (shadow_luma_enabled) {
            let t_sh = clamp((sh_knee - y0_p) / max(sh_knee - 0.004, 0.01), 0.0, 1.0);
            let w_sh = select(0.0, t_sh * t_sh * (3.0 - 2.0 * t_sh), sh_jac > 1.01);
            let j_eff = 1.0 + (sh_jac - 1.0) * w_sh;
            let t_c = clamp((lsc_est - 2.5) * 0.5, 0.0, 1.0);
            let w_corner = t_c * t_c * (3.0 - 2.0 * t_c);
            let region_w = max(w_sh, w_corner);
            if (region_w > 1e-4) {
                let y_pow = pow(max(y0_p, 0.004), 7.0 / 12.0);
                let sigma_disp = j_eff * sqrt(v0_y) / (2.4 * y_pow);
                let t_s = clamp((sigma_disp - 0.007) / 0.015, 0.0, 1.0);
                let l_sh = t_s * t_s * (3.0 - 2.0 * t_s) * 0.48 * region_w * u_scale;
                ls = max(ls, min(l_sh, 0.65));
            }
        }

        if (cs > 1e-4 || ls > 1e-4) {
            var u_ref = u0;
            var v_ref = v0;
            if ((params.denoise_flags & 1u) != 0u && cs > 1e-4) {
                var u_min1 = f16(65000.0); var u_min2 = f16(65000.0);
                var u_max1 = f16(-65000.0); var u_max2 = f16(-65000.0);
                var v_min1 = f16(65000.0); var v_min2 = f16(65000.0);
                var v_max1 = f16(-65000.0); var v_max2 = f16(-65000.0);
                for (var oy = -1; oy <= 1; oy = oy + 1) {
                    let row_t = u32(c_ty + oy) * tw;
                    for (var ox = -1; ox <= 1; ox = ox + 1) {
                        let idx = row_t + u32(c_tx + ox);
                        let qh = unpack_rgb_h(tile[idx]);
                        let yqh = f16(dn_y[idx]);
                        let uq = qh.x - yqh;
                        let vq = qh.z - yqh;
                        if (uq < u_min1) { u_min2 = u_min1; u_min1 = uq; }
                        else if (uq < u_min2) { u_min2 = uq; }
                        if (uq > u_max1) { u_max2 = u_max1; u_max1 = uq; }
                        else if (uq > u_max2) { u_max2 = uq; }
                        if (vq < v_min1) { v_min2 = v_min1; v_min1 = vq; }
                        else if (vq < v_min2) { v_min2 = vq; }
                        if (vq > v_max1) { v_max2 = v_max1; v_max1 = vq; }
                        else if (vq > v_max2) { v_max2 = vq; }
                    }
                }
                if (u_min2 <= u_max2) { u_ref = clamp(u0, f32(u_min2), f32(u_max2)); }
                if (v_min2 <= v_max2) { v_ref = clamp(v0, f32(v_min2), f32(v_max2)); }
            }

            var sum_u = 0.0;
            var sum_v = 0.0;
            var wsum_c = 0.0;
            if (cs > 1e-4) {
                let du0 = u0 - u_ref;
                let dv0 = v0 - v_ref;
                let ec0 = max(i00 * du0 * du0 + 2.0 * i01 * du0 * dv0 + i11 * dv0 * dv0, 0.0);
                let tc0 = 1.0 + ec0 * (0.5 + 0.125 * ec0);
                let wc0 = 4.0 / (tc0 * tc0);
                sum_u = wc0 * u0;
                sum_v = wc0 * v0;
                wsum_c = wc0;
            }
            var sum_y = 4.0 * y0_cd;
            var wsum_y = 4.0;

            for (var oy = -1; oy <= 1; oy = oy + 1) {
                let row_t = u32(c_ty + oy) * tw;
                for (var ox = -1; ox <= 1; ox = ox + 1) {
                    if (ox == 0 && oy == 0) { continue; }
                    let idx = row_t + u32(c_tx + ox);
                    let yq = dn_y[idx];
                    let vq_y = max(alpha_y * max(yq, 0.0) + s_adj, 1e-7);
                    let dy = yq - y0_cd;
                    let dy2 = dy * dy;
                    let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * min(v0_y, vq_y);
                    let kb = bspline_w(ox, oy);
                    if (cs > 1e-4) {
                        let q = unpack_rgb(tile[idx]);
                        let uq = q.x - yq;
                        let vq_c = q.z - yq;
                        let e_y = dy2 / (2.0 * max(yl_mult * var_y_pair + 5.0e-7, 1e-6));
                        let du = uq - u_ref;
                        let dv = vq_c - v_ref;
                        let e_c = max(i00 * du * du + 2.0 * i01 * du * dv + i11 * dv * dv, 0.0);
                        let e = e_y + e_c;
                        let tc = 1.0 + e * (0.5 + 0.125 * e);
                        let wc = kb / (tc * tc);
                        sum_u = fma(wc, uq, sum_u);
                        sum_v = fma(wc, vq_c, sum_v);
                        wsum_c = wsum_c + wc;
                    }
                    if (ls > 1e-4) {
                        let el = dy2 / (2.0 * max(yl_luma_mult * var_y_pair + 5.0e-7, 1e-6));
                        let tl = 1.0 + el * (0.5 + 0.125 * el);
                        let wy = kb / (tl * tl);
                        sum_y = fma(wy, yq, sum_y);
                        wsum_y = wsum_y + wy;
                    }
                }
            }

            var u_f = select(u0, u0 + (sum_u / max(wsum_c, 1e-6) - u0) * cs, cs > 1e-4);
            var v_f = select(v0, v0 + (sum_v / max(wsum_c, 1e-6) - v0) * cs, cs > 1e-4);
            let y_f = select(y0_cd, y0_cd + (sum_y / max(wsum_y, 1e-6) - y0_cd) * ls, ls > 1e-4);

            if (cs > 1e-4 && (params.denoise_flags & 2u) != 0u && wiener_floor > 1e-4) {
                let r_f = y_f + u_f;
                let g_f = y_f - (cam_lum.x * u_f + cam_lum.z * v_f) * inv_wg;
                let b_f = y_f + v_f;
                var max_c = max(g_f, 0.0);
                var var_max_c = var_g;
                if (r_f >= g_f && r_f >= b_f) { max_c = max(r_f, 0.0); var_max_c = var_r; }
                else if (b_f >= g_f) { max_c = max(b_f, 0.0); var_max_c = var_b; }
                let sh_snr2 = (max_c * max_c) / max(9.0 * var_max_c * 0.055, 1e-8);
                let floor_w = 1.0 / (1.0 + sh_snr2 * sh_snr2);
                let wu = max(var_u_raw * 0.055, 1e-8);
                let wv = max(var_v_raw * 0.055, 1e-8);
                let wc_uv = cov_uv_raw * 0.055;
                let wdet = max(max(wu * wv - wc_uv * wc_uv, wu * wv * 0.15), 1e-14);
                let c2_norm = max((wv * u_f * u_f - 2.0 * wc_uv * u_f * v_f + wu * v_f * v_f) / wdet, 0.0);
                let wiener_k = c2_norm / (c2_norm + 1.2 * wiener_floor);
                let w_gain = mix(1.0, wiener_k, floor_w * cs);
                u_f = u_f * w_gain;
                v_f = v_f * w_gain;
            }

            let g_new = y_f - (cam_lum.x * u_f + cam_lum.z * v_f) * inv_wg;
            rgb = vec3<f32>(y_f + u_f, g_new, y_f + v_f);
        }
    }

    if (fcs_loca) {
        let row_c = u32(c_ty) * tw;
        let q_l2 = unpack_rgb_h(tile[row_c + u32(c_tx - 2)]);
        let q_l1 = unpack_rgb_h(tile[row_c + u32(c_tx - 1)]);
        let q_r1 = unpack_rgb_h(tile[row_c + u32(c_tx + 1)]);
        let q_r2 = unpack_rgb_h(tile[row_c + u32(c_tx + 2)]);
        let q_u2 = unpack_rgb_h(tile[u32(c_ty - 2) * tw + u32(c_tx)]);
        let q_u1 = unpack_rgb_h(tile[u32(c_ty - 1) * tw + u32(c_tx)]);
        let q_d1 = unpack_rgb_h(tile[u32(c_ty + 1) * tw + u32(c_tx)]);
        let q_d2 = unpack_rgb_h(tile[u32(c_ty + 2) * tw + u32(c_tx)]);
        let gl1 = f32(q_l1.y); let gr1 = f32(q_r1.y);
        let gu1 = f32(q_u1.y); let gd1 = f32(q_d1.y);
        let gh = max(abs(gl1 - gr1), abs(rgb.y - 0.5 * (gl1 + gr1)) * 2.0);
        let gv = max(abs(gu1 - gd1), abs(rgb.y - 0.5 * (gu1 + gd1)) * 2.0);
        let wh = (gh * gh) / (gh * gh + gv * gv + 1e-8);
        let g_ref = max(max(max(rgb.y, 0.0), max(max(gl1, gr1), max(gu1, gd1))), 0.02);
        let g_noise_floor = 4.0 * sqrt(max(params.denoise_params.x * max(rgb.y, 0.0) + params.denoise_params.y, 0.0));
        let edge_norm_g = max(max(gh, gv) - g_noise_floor, 0.0) / g_ref;
        let t_fcs = clamp((edge_norm_g - 0.10) / 0.25, 0.0, 1.0);
        let w_fcs = t_fcs * t_fcs * (3.0 - 2.0 * t_fcs) * 0.85;
        if (w_fcs > 1e-4) {
            let drb_c = vec2<f32>(rgb.x - rgb.y, rgb.z - rgb.y);
            let drb_l2 = vec2<f32>(f32(q_l2.x) - f32(q_l2.y), f32(q_l2.z) - f32(q_l2.y));
            let drb_r2 = vec2<f32>(f32(q_r2.x) - f32(q_r2.y), f32(q_r2.z) - f32(q_r2.y));
            let drb_u2 = vec2<f32>(f32(q_u2.x) - f32(q_u2.y), f32(q_u2.z) - f32(q_u2.y));
            let drb_d2 = vec2<f32>(f32(q_d2.x) - f32(q_d2.y), f32(q_d2.z) - f32(q_d2.y));
            var drb_t = mix(clamp(drb_c, min(drb_u2, drb_d2), max(drb_u2, drb_d2)), clamp(drb_c, min(drb_l2, drb_r2), max(drb_l2, drb_r2)), wh);
            let d_cl = rgb.y - gl1; let d_cr = rgb.y - gr1;
            let d_l2l = f32(q_l2.y) - gl1; let d_r2r = f32(q_r2.y) - gr1;
            let alt_h = select(0.0, min(min(abs(d_cl), abs(d_cr)), min(abs(d_l2l), abs(d_r2r))), (d_cl * d_cr > 0.0) && (d_cl * d_l2l > 0.0) && (d_cr * d_r2r > 0.0));
            let d_cu = rgb.y - gu1; let d_cd = rgb.y - gd1;
            let d_u2u = f32(q_u2.y) - gu1; let d_d2d = f32(q_d2.y) - gd1;
            let alt_v = select(0.0, min(min(abs(d_cu), abs(d_cd)), min(abs(d_u2u), abs(d_d2d))), (d_cu * d_cd > 0.0) && (d_cu * d_u2u > 0.0) && (d_cd * d_d2d > 0.0));
            let t_nyq = clamp((max(max(alt_h, alt_v) - g_noise_floor, 0.0) / g_ref - 0.08) / 0.22, 0.0, 1.0);
            let w_nyq = t_nyq * t_nyq * (3.0 - 2.0 * t_nyq);
            drb_t = drb_t * (1.0 - w_nyq);
            rgb.x = rgb.y + mix(drb_c.x, drb_t.x, w_fcs);
            rgb.z = rgb.y + mix(drb_c.y, drb_t.y, w_fcs);
        }

        var min5_y_h = f16(65000.0);
        var max5_y_h = f16(-65000.0);
        var max_idx = c_idx;
        for (var oy = -2; oy <= 2; oy = oy + 1) {
            let r_t = u32(c_ty + oy) * tw;
            for (var ox = -2; ox <= 2; ox = ox + 1) {
                let idx = r_t + u32(c_tx + ox);
                let yq_h = f16(dn_y[idx]);
                min5_y_h = min(min5_y_h, max(yq_h, 0.0h));
                if (yq_h > max5_y_h) { max5_y_h = yq_h; max_idx = idx; }
            }
        }
        let min5_y = f32(min5_y_h);
        let max5_y = f32(max5_y_h);
        let contrast = max5_y / max(min5_y, 1e-4);
        let y_cur = dot(rgb, cam_lum);
        if (contrast > 3.5 && max5_y > 0.12 && y_cur < max5_y * 0.85) {
            let q_max = unpack_rgb(tile[max_idx]);
            let q_hi = max(q_max.x, max(q_max.y, q_max.z));
            let q_lo = min(q_max.x, min(q_max.y, q_max.z));
            let t_n = clamp((0.35 - (q_hi - q_lo) / max(max5_y, 1e-4)) / 0.15, 0.0, 1.0);
            let t_b = clamp((max5_y - 0.12) / 0.18, 0.0, 1.0);
            let w_base = (t_n * t_n * (3.0 - 2.0 * t_n)) * (t_b * t_b * (3.0 - 2.0 * t_b));
            if (w_base > 1e-4) {
                let inv_lum_sum = 1.0 / max(cam_lum.x + cam_lum.y + cam_lum.z, 1e-4);
                let p_exc = min(rgb.x - rgb.y, rgb.z - rgb.y);
                if (p_exc > 0.015) {
                    let t_p = clamp((contrast - 3.5) / 2.5, 0.0, 1.0);
                    let fringe_p = clamp((p_exc - 0.015) / (max(y_cur, 0.05) + p_exc), 0.0, 1.0);
                    let pull_p = clamp((t_p * t_p * (3.0 - 2.0 * t_p)) * w_base * fringe_p * 0.72, 0.0, 0.72);
                    rgb = mix(rgb, vec3<f32>(y_cur * inv_lum_sum), pull_p);
                }
                if (contrast > 4.5) {
                    let g_exc = rgb.y - max(rgb.x, rgb.z);
                    if (g_exc > 0.018) {
                        let y_c2 = dot(rgb, cam_lum);
                        let t_g = clamp((contrast - 4.5) / 3.0, 0.0, 1.0);
                        let fringe_g = clamp((g_exc - 0.018) / (max(y_c2, 0.05) + g_exc), 0.0, 1.0);
                        let pull_g = clamp((t_g * t_g * (3.0 - 2.0 * t_g)) * w_base * fringe_g * 0.65, 0.0, 0.65);
                        rgb = mix(rgb, vec3<f32>(y_c2 * inv_lum_sum), pull_g);
                    }
                }
            }
        }
    }

    dst_rgb[yl * sw + xl] = pack_rgb(rgb);
}
