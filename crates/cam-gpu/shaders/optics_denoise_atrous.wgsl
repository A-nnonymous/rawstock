// Lean Single-Entrypoint À-Trous Denoise (`step=2, 4`) Shader (`v2.0.0` Adreno 840 Split Module).
// WGSM: 4,608 B (`tile[576]` -> 7 WGs/SP on Adreno 840!). Strips ~32 FCS/LoCA/winsorize VGPRs.
// Flat `lidx` cooperative load (2 rounds at step=2, 3 rounds at step=4; 0 warp divergence).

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
    ldc_k: vec4<f32>,
    ldc_intr0: vec4<f32>,
    ldc_intr1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<vec2<u32>>;

var<workgroup> tile: array<vec2<u32>, 576>;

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
fn optics_denoise_atrous(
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

    let st_u = clamp(params.denoise_step, 2u, 4u);
    let st = i32(st_u);
    let is_s4 = (st_u == 4u);
    let tw = select(20u, 24u, is_s4);
    let total_px = select(400u, 576u, is_s4);
    let base_x = i32(wg.x * 16u) - st;
    let base_y = i32(params.out_y_off + wg.y * 16u) - st;

    var ti = lidx;
    while (ti < total_px) {
        let ty = select((ti * 3277u) >> 16u, (ti * 2731u) >> 16u, is_s4);
        let tx = ti - ty * tw;
        tile[ti] = load_px_raw(base_x + i32(tx), base_y + i32(ty));
        ti = ti + 256u;
    }
    workgroupBarrier();

    if (!is_active) {
        return;
    }

    let cam_lum = params.cam_lum_lsc.xyz;
    let inv_wg = 1.0 / max(cam_lum.y, 1e-4);
    let cs = clamp(params.chroma_denoise, 0.0, 1.0);
    let ls_base = clamp(params.luma_denoise, 0.0, 1.0);
    let sh_jac = clamp(params.ldc_k.x, 1.0, 6.0);
    let sh_knee = clamp(params.ldc_k.y, 0.03, 0.12);
    let u_scale = clamp(params.ldc_k.z, 0.0, 1.5);
    let shadow_luma_enabled = (!is_s4 && u_scale > 1e-4 && sh_jac > 1.05);
    let c_tx = i32(lid.x + st_u);
    let c_ty = i32(lid.y + st_u);
    var rgb = unpack_rgb(tile[u32(c_ty) * tw + u32(c_tx)]);

    if (cs > 1e-4 || ls_base > 1e-4 || shadow_luma_enabled) {
        let cx_f = f32(params.width - 1u) * 0.5;
        let cy_f = f32(params.height - 1u) * 0.5;
        let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
        let dx_f = f32(x) - cx_f;
        let dy_f = f32(params.stripe_y + yl) - cy_f;
        let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
        let g_center = max(params.cam_lum_lsc.w, 0.5);
        let g_corner = max(params.lsc_extra.x, g_center);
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
        let s_oct = select(0.70, 0.45, is_s4);

        let y0_cd = dot(rgb, cam_lum);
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

        // SINGLE Color step=2 strictly shadow-only luma increment (        // uses ONLY w_sh, NEVER w_corner; exact 0.000 diff on midtones/highlights/bright corners).
        var ls = ls_base;
        if (shadow_luma_enabled) {
            let t_sh = clamp((sh_knee - y0_p) / max(sh_knee - 0.004, 0.01), 0.0, 1.0);
            let w_sh = t_sh * t_sh * (3.0 - 2.0 * t_sh);
            if (w_sh > 1e-4) {
                let j_eff = 1.0 + (sh_jac - 1.0) * w_sh;
                let y_pow = pow(max(y0_p, 0.004), 7.0 / 12.0);
                let sigma_disp = j_eff * sqrt(v0_y) / (2.4 * y_pow);
                let t_s = clamp((sigma_disp - 0.009) / 0.017, 0.0, 1.0);
                let l_sh = t_s * t_s * (3.0 - 2.0 * t_s) * 0.28 * w_sh * u_scale;
                ls = max(ls, min(l_sh, 0.36));
            }
        }

        var sum_u = 4.0 * u0;
        var sum_v = 4.0 * v0;
        var wsum_c = 4.0;
        var sum_y = 4.0 * y0_cd;
        var wsum_y = 4.0;

        for (var oy = -1; oy <= 1; oy = oy + 1) {
            let row_t = u32(c_ty + oy * st) * tw;
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                if (ox == 0 && oy == 0) { continue; }
                let q = unpack_rgb(tile[row_t + u32(c_tx + ox * st)]);
                let yq = dot(q, cam_lum);
                let vq_y = max(alpha_y * max(yq, 0.0) + s_adj, 1e-7);
                let dy = yq - y0_cd;
                let dy2 = dy * dy;
                let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * min(v0_y, vq_y);
                let kb = bspline_w(ox, oy);
                if (cs > 1e-4) {
                    let uq = q.x - yq;
                    let vq_c = q.z - yq;
                    let e_y = dy2 / (2.0 * max(yl_mult * var_y_pair + 5.0e-7, 1e-6));
                    let du = uq - u0;
                    let dv = vq_c - v0;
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

    dst_rgb[yl * sw + xl] = pack_rgb(rgb);
}
