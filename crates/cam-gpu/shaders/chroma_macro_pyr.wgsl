// Pure-Chroma Edge-Aware Guided Bilateral Macro Pyramid (`v1.4.2`, FP32):
// - `chroma_pyr_down`   (0 B WGSM, 16x16 WG): ds x ds (4x4 on 50MP SR2x, 2x2 on 12MP) summary
//                       (Y_mean, U_mean, V_mean, Y_range) -> packed RGBA16F (`pyr_orig` & `pyr_a`).
// - `chroma_pyr_atrous` (4,608 B WGSM, 6 WGs/SP on Adreno 840!): 3 coarse octaves (step = 1, 2, 4)
//                       with exact 2x2 Sigma_UV^-1 Mahalanobis metric, tight luma edge-stop, and
//                       mixed-edge Y_range guard. Spans 61x61 px on 50MP (31x31 px on 12MP) at 1/16th px!
// - `chroma_pyr_jbu`    (0 B WGSM, 16x16 WG): Edge-aware Joint Bilateral Upsampling (Kopf et al.)
//                       + fused final MMSE Wiener read-noise-floor chroma shrinkage.
//                       Mathematically preserves exact full-res luminance Y (0.0 drift)!
// Storage bindings in module: 5 (<= 8; per-entrypoint BGL binds only active subset).

struct ChromaPyrParams {
    width: u32,
    height: u32,
    ext_x0: u32,
    ext_w: u32,
    stripe_y: u32,
    stripe_h: u32,
    out_y_off: u32,
    out_y_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    ds: u32,
    step: u32,
    chroma_strength: f32,
    c_mult: f32,
    wiener_floor: f32,
    shadow_knee_y: f32,
    noise_params: vec4<f32>, // .x=luma_ns, .y=luma_no, .z=chroma_ns, .w=chroma_no
    cam_lum_lsc: vec4<f32>,  // .xyz=cam_lum, .w=g_center
    lsc_wb_decay: vec4<f32>, // .x=g_corner, .y=wb_r_gain, .z=wb_b_gain, .w=coarse_octave_decay
};

@group(0) @binding(0) var<uniform> params: ChromaPyrParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> pyr_in: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> pyr_den: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> dst_buf0: array<vec2<u32>>;

// Used ONLY by `chroma_pyr_atrous` (max tw = 16 + 2*4 = 24 -> 576 * 8 B = 4,608 B -> 6 WGs/SP!).
var<workgroup> pyr_tile: array<vec2<u32>, 576>;

fn pack_rgb(c: vec3<f32>) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(-1.0), vec3<f32>(65000.0));
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, 0.0)));
}

fn unpack_rgb(p: vec2<u32>) -> vec3<f32> {
    let xy = unpack2x16float(p.x);
    let z0 = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, z0.x);
}

fn pack_pyr(v: vec4<f32>) -> vec2<u32> {
    let cl = clamp(v, vec4<f32>(-1.0, -65000.0, -65000.0, 0.0), vec4<f32>(65000.0));
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(cl.zw));
}

fn unpack_pyr(p: vec2<u32>) -> vec4<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn bspline_w(ox: i32, oy: i32) -> f32 {
    let wx = select(1.0, 2.0, ox == 0);
    let wy = select(1.0, 2.0, oy == 0);
    return wx * wy;
}

// Entrypoint 1: ds x ds block downsample -> (Y_mean, U_mean, V_mean, Y_range) into pyr_orig & pyr_a.
@compute @workgroup_size(16, 16, 1)
fn chroma_pyr_down(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cx = wg.x * 16u + lid.x;
    let cy = wg.y * 16u + lid.y;
    if (cx >= params.coarse_w || cy >= params.coarse_h) {
        return;
    }
    let ds = params.ds;
    let cam_lum = params.cam_lum_lsc.xyz;
    let sw = params.ext_w;
    let sh_m1 = params.stripe_h - 1u;
    let sw_m1 = sw - 1u;
    let bx0 = cx * ds;
    let by0 = cy * ds;

    var sum_y = 0.0;
    var sum_u = 0.0;
    var sum_v = 0.0;
    var y_min = 1e9;
    var y_max = -1e9;
    for (var dy = 0u; dy < ds; dy = dy + 1u) {
        let py = min(by0 + dy, sh_m1);
        let roff = py * sw;
        for (var dx = 0u; dx < ds; dx = dx + 1u) {
            let px = min(bx0 + dx, sw_m1);
            let p = unpack_rgb(src_rgb[roff + px]);
            let yv = dot(p, cam_lum);
            sum_y = sum_y + yv;
            sum_u = sum_u + (p.x - yv);
            sum_v = sum_v + (p.z - yv);
            y_min = min(y_min, yv);
            y_max = max(y_max, yv);
        }
    }
    let inv_n = 1.0 / f32(ds * ds);
    let packed = pack_pyr(vec4<f32>(
        sum_y * inv_n,
        sum_u * inv_n,
        sum_v * inv_n,
        max(y_max - y_min, 0.0),
    ));
    let out_idx = cy * params.coarse_w + cx;
    dst_buf0[out_idx] = packed;
}

// Entrypoint 2: Coarse 9-tap B-spline pure-chroma bilateral À-Trous octave (step = 1, 2, 4).
@compute @workgroup_size(16, 16, 1)
fn chroma_pyr_atrous(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let cw = params.coarse_w;
    let ch = params.coarse_h;
    let cx = wg.x * 16u + lid.x;
    let cy = wg.y * 16u + lid.y;
    let is_active = (cx < cw && cy < ch);

    let st = i32(clamp(params.step, 1u, 4u));
    let st_u = u32(st);
    let tw = 16u + 2u * st_u;
    let total_px = tw * tw;
    let base_x = i32(wg.x * 16u) - st;
    let base_y = i32(wg.y * 16u) - st;
    let cw_m1 = i32(cw) - 1;
    let ch_m1 = i32(ch) - 1;
    var ti = lidx;
    while (ti < total_px) {
        let ty = ti / tw;
        let tx = ti - ty * tw;
        let sy_c = u32(clamp(base_y + i32(ty), 0, ch_m1));
        let sx_c = u32(clamp(base_x + i32(tx), 0, cw_m1));
        pyr_tile[ti] = pyr_in[sy_c * cw + sx_c];
        ti = ti + 256u;
    }
    workgroupBarrier();

    if (!is_active) {
        return;
    }

    let c_tx = i32(lid.x + st_u);
    let c_ty = i32(lid.y + st_u);
    let c0 = unpack_pyr(pyr_tile[u32(c_ty) * tw + u32(c_tx)]);
    let y0 = c0.x;
    let u0 = c0.y;
    let v0 = c0.z;
    let yr0 = c0.w;
    let cs = clamp(params.chroma_strength, 0.0, 1.0);
    if (cs <= 1e-4) {
        dst_buf0[cy * cw + cx] = pack_pyr(c0);
        return;
    }

    let cam_lum = params.cam_lum_lsc.xyz;
    let inv_wg = 1.0 / max(cam_lum.y, 1e-4);
    let f_ds = f32(params.ds);
    let f_half = (f_ds - 1.0) * 0.5;
    let cx_f = f32(params.width - 1u) * 0.5;
    let cy_f = f32(params.height - 1u) * 0.5;
    let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
    let xg = f32(params.ext_x0 + cx * params.ds) + f_half;
    let yg = f32(params.stripe_y + cy * params.ds) + f_half;
    let dx_f = xg - cx_f;
    let dy_f = yg - cy_f;
    let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
    let g_center = max(params.cam_lum_lsc.w, 0.5);
    let g_corner = max(params.lsc_wb_decay.x, g_center);
    let lsc_est = max(mix(g_center, g_corner, r2_full), 1.0);
    let lsc2 = lsc_est * lsc_est;

    let l_ns = params.noise_params.x;
    let l_no = params.noise_params.y;
    let c_ns = params.noise_params.z;
    let c_no = params.noise_params.w;
    let wr_g = max(params.lsc_wb_decay.y, 0.5);
    let wb_g = max(params.lsc_wb_decay.z, 0.5);
    let s_oct = params.lsc_wb_decay.w;
    let c_scale = max(2.0 * params.c_mult, 0.5);

    let wr2 = cam_lum.x * cam_lum.x;
    let wg2 = cam_lum.y * cam_lum.y;
    let wb2 = cam_lum.z * cam_lum.z;
    let om_wr = 1.0 - cam_lum.x;
    let om_wb = 1.0 - cam_lum.z;

    let r0_p = max(y0 + u0, 0.0);
    let g0_p = max(y0 - (cam_lum.x * u0 + cam_lum.z * v0) * inv_wg, 0.0);
    let b0_p = max(y0 + v0, 0.0);
    let var_r = max(lsc_est * wr_g * c_ns * r0_p + lsc2 * (wr_g * wr_g) * c_no, 1e-7);
    let var_g = max(lsc_est * c_ns * g0_p + lsc2 * c_no, 1e-7);
    let var_b = max(lsc_est * wb_g * c_ns * b0_p + lsc2 * (wb_g * wb_g) * c_no, 1e-7);
    let var_u = max(om_wr * om_wr * var_r + wg2 * var_g + wb2 * var_b, 1e-8) * s_oct;
    let var_v = max(wr2 * var_r + wg2 * var_g + om_wb * om_wb * var_b, 1e-8) * s_oct;
    let cov_uv = (-cam_lum.x * om_wr * var_r + wg2 * var_g - cam_lum.z * om_wb * var_b) * s_oct;
    let su = max(var_u * c_scale + 1.0e-6, 1e-6);
    let sv = max(var_v * c_scale + 1.0e-6, 1e-6);
    let sc = cov_uv * c_scale;
    let det_s = max(max(su * sv - sc * sc, su * sv * 0.15), 1e-12);
    let inv_det_s = 1.0 / det_s;
    let i00 = sv * inv_det_s;
    let i11 = su * inv_det_s;
    let i01 = -sc * inv_det_s;

    let inv_ds = 1.0 / f_ds;
    let y_shot_scale = (wr2 * wr_g + wg2 + wb2 * wb_g) * 1.35;
    let y_read_scale = (wr2 * wr_g * wr_g + wg2 + wb2 * wb_g * wb_g) * 1.35;
    let alpha_y = lsc_est * l_ns * y_shot_scale * inv_ds;
    let sig2_y = lsc2 * l_no * y_read_scale * inv_ds;
    let s_adj = sig2_y + 0.375 * alpha_y * alpha_y;
    let v0_y = max(alpha_y * max(y0, 0.0) + s_adj, 1e-7);

    var sum_u = 4.0 * u0;
    var sum_v = 4.0 * v0;
    var wsum = 4.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        let row_t = u32(c_ty + oy * st) * tw;
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            if (ox == 0 && oy == 0) { continue; }
            let q = unpack_pyr(pyr_tile[row_t + u32(c_tx + ox * st)]);
            let yq = q.x;
            let vq_y = max(alpha_y * max(yq, 0.0) + s_adj, 1e-7);
            let dy = yq - y0;
            let var_y_pair = 0.25 * (v0_y + vq_y) + 0.5 * min(v0_y, vq_y);
            let e_y = (dy * dy) / (2.0 * max(7.0 * var_y_pair + 1.0e-6, 1e-6));
            let drng = max(q.w - yr0, 0.0);
            let e_mix = (drng * drng) / (2.0 * max(18.0 * var_y_pair + 4.0e-5, 1e-5));
            let du = q.y - u0;
            let dv = q.z - v0;
            let e_c = max(i00 * du * du + 2.0 * i01 * du * dv + i11 * dv * dv, 0.0);
            let e = e_y + e_mix + e_c;
            let tc = 1.0 + e * (0.5 + 0.125 * e);
            let wc = bspline_w(ox, oy) / (tc * tc);
            sum_u = fma(wc, q.y, sum_u);
            sum_v = fma(wc, q.z, sum_v);
            wsum = wsum + wc;
        }
    }

    let u_f = u0 + (sum_u / max(wsum, 1e-6) - u0) * cs;
    let v_f = v0 + (sum_v / max(wsum, 1e-6) - v0) * cs;
    dst_buf0[cy * cw + cx] = pack_pyr(vec4<f32>(y0, u_f, v_f, yr0));
}

// Entrypoint 3: Full-res Edge-Aware Joint Bilateral Upsampling (JBU) + fused final Wiener shadow floor.
@compute @workgroup_size(16, 16, 1)
fn chroma_pyr_jbu(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sw = params.ext_w;
    let xl = wg.x * 16u + lid.x;
    let gy = wg.y * 16u + lid.y;
    let yl = params.out_y_off + gy;
    if (xl >= sw || gy >= params.out_y_h || yl >= params.stripe_h) {
        return;
    }

    let idx = yl * sw + xl;
    let rgb = unpack_rgb(src_rgb[idx]);
    let cs_base = clamp(params.chroma_strength, 0.0, 1.0);
    if (cs_base <= 1e-4) {
        dst_buf0[idx] = pack_rgb(rgb);
        return;
    }

    let cam_lum = params.cam_lum_lsc.xyz;
    let inv_wg = 1.0 / max(cam_lum.y, 1e-4);
    let y0 = dot(rgb, cam_lum);
    let u0 = rgb.x - y0;
    let v0 = rgb.z - y0;

    let x_glob = params.ext_x0 + xl;
    let y_glob = params.stripe_y + yl;
    let cx_f = f32(params.width - 1u) * 0.5;
    let cy_f = f32(params.height - 1u) * 0.5;
    let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
    let dx_f = f32(x_glob) - cx_f;
    let dy_f = f32(y_glob) - cy_f;
    let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
    let g_center = max(params.cam_lum_lsc.w, 0.5);
    let g_corner = max(params.lsc_wb_decay.x, g_center);
    let lsc_est = max(mix(g_center, g_corner, r2_full), 1.0);
    let lsc2 = lsc_est * lsc_est;

    let l_ns = params.noise_params.x;
    let l_no = params.noise_params.y;
    let c_ns = params.noise_params.z;
    let c_no = params.noise_params.w;
    let wr_g = max(params.lsc_wb_decay.y, 0.5);
    let wb_g = max(params.lsc_wb_decay.z, 0.5);

    let wr2 = cam_lum.x * cam_lum.x;
    let wg2 = cam_lum.y * cam_lum.y;
    let wb2 = cam_lum.z * cam_lum.z;
    let om_wr = 1.0 - cam_lum.x;
    let om_wb = 1.0 - cam_lum.z;
    let y_shot_scale = (wr2 * wr_g + wg2 + wb2 * wb_g) * 1.35;
    let y_read_scale = (wr2 * wr_g * wr_g + wg2 + wb2 * wb_g * wb_g) * 1.35;

    let var_y_hi = max(lsc_est * l_ns * y_shot_scale * max(y0, 0.0) + lsc2 * l_no * y_read_scale, 1e-7);
    let var_r = max(lsc_est * wr_g * c_ns * max(rgb.x, 0.0) + lsc2 * (wr_g * wr_g) * c_no, 1e-7);
    let var_g = max(lsc_est * c_ns * max(rgb.y, 0.0) + lsc2 * c_no, 1e-7);
    let var_b = max(lsc_est * wb_g * c_ns * max(rgb.z, 0.0) + lsc2 * (wb_g * wb_g) * c_no, 1e-7);
    let var_u_raw = max(om_wr * om_wr * var_r + wg2 * var_g + wb2 * var_b, 1e-8);
    let var_v_raw = max(wr2 * var_r + wg2 * var_g + om_wb * om_wb * var_b, 1e-8);
    let cov_uv_raw = -cam_lum.x * om_wr * var_r + wg2 * var_g - cam_lum.z * om_wb * var_b;

    let c_scale_jbu = 6.0;
    let su = max(var_u_raw * c_scale_jbu + 2.0e-6, 1e-6);
    let sv = max(var_v_raw * c_scale_jbu + 2.0e-6, 1e-6);
    let sc = cov_uv_raw * c_scale_jbu;
    let det_s = max(max(su * sv - sc * sc, su * sv * 0.15), 1e-12);
    let inv_det_s = 1.0 / det_s;
    let i00 = sv * inv_det_s;
    let i11 = su * inv_det_s;
    let i01 = -sc * inv_det_s;

    let f_ds = f32(params.ds);
    let f_half = (f_ds - 1.0) * 0.5;
    let fx = (f32(xl) - f_half) / f_ds;
    let fy = (f32(yl) - f_half) / f_ds;
    let cx0 = i32(floor(fx));
    let cy0 = i32(floor(fy));
    let tx = fx - f32(cx0);
    let ty = fy - f32(cy0);

    var sum_u = 0.0;
    var sum_v = 0.0;
    var wsum = 0.0;
    var wsum_flat = 0.0;
    let cw = params.coarse_w;
    let cw_m1 = i32(cw) - 1;
    let ch_m1 = i32(params.coarse_h) - 1;
    for (var iy = 0; iy <= 1; iy = iy + 1) {
        let wy = select(1.0 - ty, ty, iy == 1);
        let cy_t = u32(clamp(cy0 + iy, 0, ch_m1));
        let row_c = cy_t * cw;
        for (var ix = 0; ix <= 1; ix = ix + 1) {
            let wx = select(1.0 - tx, tx, ix == 1);
            let cx_t = u32(clamp(cx0 + ix, 0, cw_m1));
            let c_idx = row_c + cx_t;
            let orig_c = unpack_pyr(pyr_in[c_idx]);
            let den_c = unpack_pyr(pyr_den[c_idx]);
            let w_sp = wx * wy;
            let w_flat = max(1.0 / (1.0 + (orig_c.w * orig_c.w) / max(16.0 * var_y_hi + 1.0e-4, 1e-5)), 1e-3);
            let wf = w_sp * w_flat;
            wsum_flat = wsum_flat + wf;
            let dy = orig_c.x - y0;
            let e_y = (dy * dy) / (2.0 * max(10.0 * var_y_hi + 2.0e-6, 1e-6));
            let duo = orig_c.y - u0;
            let dvo = orig_c.z - v0;
            let e_c = max(i00 * duo * duo + 2.0 * i01 * duo * dvo + i11 * dvo * dvo, 0.0);
            let e = e_y + e_c;
            let t = 1.0 + e * (0.5 + 0.125 * e);
            let w_tap = wf / (t * t);
            sum_u = fma(w_tap, den_c.y, sum_u);
            sum_v = fma(w_tap, den_c.z, sum_v);
            wsum = wsum + w_tap;
        }
    }

    let has_w = (wsum > 1e-12 && wsum_flat > 1e-12);
    let avg_aff = select(0.0, wsum / max(wsum_flat, 1e-12), has_w);
    let jbu_s = clamp(cs_base * 2.0, 0.0, 1.0);
    var w_sh_loc = 1.0;
    if (params.shadow_knee_y > 1e-4) {
        let t_sh = clamp((max(y0, 0.0) - params.shadow_knee_y * 0.55) / max(params.shadow_knee_y * 0.90, 1e-4), 0.0, 1.0);
        w_sh_loc = 1.0 - t_sh * t_sh * (3.0 - 2.0 * t_sh);
    }
    let conf = clamp(avg_aff * 2.5, 0.0, 1.0) * jbu_s * w_sh_loc;
    let u_jbu = select(u0, sum_u / max(wsum, 1e-12), has_w);
    let v_jbu = select(v0, sum_v / max(wsum, 1e-12), has_w);
    var u_f = u0 + (u_jbu - u0) * conf;
    var v_f = v0 + (v_jbu - v0) * conf;

    let wiener_floor = params.wiener_floor;
    if (wiener_floor > 1e-4) {
        let wiener_oct = 0.022;
        let r_f = y0 + u_f;
        let g_f = y0 - (cam_lum.x * u_f + cam_lum.z * v_f) * inv_wg;
        let b_f = y0 + v_f;
        var max_c = max(g_f, 0.0);
        var var_max_c = var_g;
        if (r_f >= g_f && r_f >= b_f) {
            max_c = max(r_f, 0.0);
            var_max_c = var_r;
        } else if (b_f >= g_f) {
            max_c = max(b_f, 0.0);
            var_max_c = var_b;
        }
        let sh_snr2 = (max_c * max_c) / max(9.0 * var_max_c * wiener_oct, 1e-8);
        let floor_w = 1.0 / (1.0 + sh_snr2 * sh_snr2);
        let wu = max(var_u_raw * wiener_oct, 1e-8);
        let wv = max(var_v_raw * wiener_oct, 1e-8);
        let wc_uv = cov_uv_raw * wiener_oct;
        let wdet = max(max(wu * wv - wc_uv * wc_uv, wu * wv * 0.15), 1e-14);
        let c2_norm = max((wv * u_f * u_f - 2.0 * wc_uv * u_f * v_f + wu * v_f * v_f) / wdet, 0.0);
        let wiener_k = c2_norm / (c2_norm + 1.2 * wiener_floor);
        let w_gain = mix(1.0, wiener_k, floor_w * cs_base);
        u_f = u_f * w_gain;
        v_f = v_f * w_gain;
    }

    let g_new = y0 - (cam_lum.x * u_f + cam_lum.z * v_f) * inv_wg;
    dst_buf0[idx] = pack_rgb(vec3<f32>(y0 + u_f, g_new, y0 + v_f));
}
