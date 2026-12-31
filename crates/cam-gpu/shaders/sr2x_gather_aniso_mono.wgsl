// Fused Single-Pass WGSM-Tiled Anisotropic Multi-Frame 2x Super-Resolution (Wronski et al. 2019 gather, `sr2x_gather_aniso_mono.wgsl`).
// v1.3.0 SOTA Co-Design (Adreno 840 Occupancy + 10-Frame ULTRA Dual-Bracket HDR + IQ):
// - Up to 10 source frames (normal + short HDR brackets with per-frame `raw_clip = 0.93 / ratio`!).
// - 64-quad WGSM prepass computes centered 3x3 Bayer ref RGB, tone-compressed `y/(y+1)` noise-calibrated
//   anisotropy tensor `(m_xx, m_yy, m_2xy)`, `g_lw4`, and HDR-noise-aware `inv_ref_var4` ONCE per 2x2 quad (-75% setup ALU!).
// - Cooperative 3x3 shift knot cache (`wg_shifts[90]`) enables seamless bilinear 4-tile warp interpolation at 0 DDR reads!
// - Pure-ALU POW8 `fast_exp_neg8u` + paired coalesced `u32` Bayer loads + WB-invariant green-guided sparse R/B floor.
// - Smooth local-to-global Inpaint Opposed highlight recovery (`alpha_loc = loc_w / (loc_w + 1.5)`).
// Storage bindings: 6 (<= 8). Shared memory: 10,468 bytes (<= 10.6 KiB -> 3 WGs/SP on Adreno 840!).

struct Sr2xParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    out_stripe_y: u32,
    out_stripe_h: u32,
    cfa_pattern: u32,       // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    n_src: u32,             // 0..=10 packed source u16 frames in src_all_u16 (normal + ULTRA short brackets)
    lsc_rows: u32,
    lsc_cols: u32,
    shift_cols: u32,
    shift_rows: u32,
    tile_px: u32,
    frame_u32_stride: u32,  // u32 words per packed frame = ceil(in_w * in_h / 2)
    shift_frame_stride: u32,
    has_sat_mask: u32,      // 1 when ref_sat_u8 contains active saturation weights
    inv_dims: vec4<f32>,    // .x=(cols-1)/(in_w-1), .y=(rows-1)/(in_h-1), .z=cols-1, .w=rows-1
    wb_gains: vec4<f32>,    // .xyz = [R, G, B], .w = 1.0 if direct_iso
    ref_noise_s: vec4<f32>,
    ref_noise_o: vec4<f32>,
    global_rim: vec4<f32>,  // .xy = [global_rg, global_bg], .z = has_global_rim (1.0/0.0)
    frame_ratios: array<vec4<f32>, 3>, // up to 12 slots: 0.93 / ratio (raw_clip!)
    frame_inv_r2: array<vec4<f32>, 3>, // up to 12 slots: 1 / ratio^2
    src_noise_s: array<vec4<f32>, 10>,
    src_noise_o: array<vec4<f32>, 10>,
    src_bl: array<vec4<f32>, 10>,
    src_inv_span: array<vec4<f32>, 10>, // 1 / ((wl - bl) * ratio)
    tile_rect: vec4<u32>,               // .x = ext_x0 (even), .y = ext_w (0 => full out_w)
    rim_grid: array<vec4<f32>, 24>,     // 8x6 spatial highlight-rim diffusion grid (384 B)
    band_row_start: array<vec4<u32>, 3>,
    band_row_count: array<vec4<u32>, 3>,
    band_byte_offset: array<vec4<u32>, 3>,
};

@group(0) @binding(0) var<uniform> params: Sr2xParams;
@group(0) @binding(1) var<storage, read> ref_f16: array<u32>;
@group(0) @binding(2) var<storage, read> src_all_u16: array<u32>;
@group(0) @binding(3) var<storage, read> lsc_grid: array<f32>;
@group(0) @binding(4) var<storage, read> shifts_all: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> ref_sat_u8: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_rgba16f: array<vec2<u32>>;

// Total WGSM: 1600 + 1600 + 2304 + 144 + 4 + 4*1024 + 720 = 10,468 bytes (<= 10.6 KiB -> 3 WGs/SP!).
// Keep `j_tile` strictly typed (no WGSM bitcast aliasing or loop-barrier reclamation: avoids Adreno QGLC SIGSEGV!).
var<workgroup> ref_tile: array<f32, 400>;
var<workgroup> sat_tile: array<f32, 400>;
var<workgroup> j_tile: array<vec4<f32>, 144>;
var<workgroup> lsc_knots: array<vec4<f32>, 9>;
var<workgroup> any_sat_wg: atomic<u32>;
var<workgroup> q_ref_raw4: array<vec4<f32>, 64>;
var<workgroup> q_m: array<vec4<f32>, 64>;       // .xyz = (m_xx, m_yy, m_2xy), .w = local_scale2
var<workgroup> q_g_lw4: array<vec4<f32>, 64>;
var<workgroup> q_irv4: array<vec4<f32>, 64>;
var<workgroup> wg_shifts: array<vec2<f32>, 90>; // 10 frames x 3x3 shift tile knots

fn fetch_rim_cell(cx: u32, cy: u32) -> vec2<f32> {
    let idx = cy * 8u + cx;
    let v4 = params.rim_grid[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
}

fn sample_rim_grid(u: f32, v: f32) -> vec2<f32> {
    let fx = clamp(u, 0.0, 1.0) * 7.0;
    let fy = clamp(v, 0.0, 1.0) * 5.0;
    let x0 = min(u32(floor(fx)), 7u);
    let y0 = min(u32(floor(fy)), 5u);
    let x1 = min(x0 + 1u, 7u);
    let y1 = min(y0 + 1u, 5u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = fetch_rim_cell(x0, y0);
    let c10 = fetch_rim_cell(x1, y0);
    let c01 = fetch_rim_cell(x0, y1);
    let c11 = fetch_rim_cell(x1, y1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn perm_p0(v: vec4<f32>, p0: u32) -> vec4<f32> {
    let sx = select(v, v.yxwz, (p0 & 1u) != 0u);
    return select(sx, sx.zwxy, (p0 & 2u) != 0u);
}

fn fast_exp_neg8u(u: f32) -> f32 {
    var p = fma(fma(fma(-0.1301195, u, 0.4889292), u, -0.9988787), u, 0.9999812);
    p = p * p;
    p = p * p;
    return p * p;
}

fn cfa_lut_word() -> u32 {
    return (0x16496194u >> (params.cfa_pattern << 3u)) & 0xFFu;
}

fn cfa_color_lut(cfa_lut: u32, ph: u32) -> u32 {
    return (cfa_lut >> (ph << 1u)) & 3u;
}

fn wb_gain(col: u32) -> f32 {
    if (col == 0u) { return params.wb_gains.x; }
    if (col == 1u) { return params.wb_gains.y; }
    return params.wb_gains.z;
}

fn src_ratio(fi: u32) -> f32 {
    return params.frame_ratios[fi >> 2u][fi & 3u];
}

fn src_inv_r2(fi: u32) -> f32 {
    return params.frame_inv_r2[fi >> 2u][fi & 3u];
}

fn band_row_start(fi: u32) -> u32 {
    return params.band_row_start[fi >> 2u][fi & 3u];
}

fn band_row_count(fi: u32) -> u32 {
    return params.band_row_count[fi >> 2u][fi & 3u];
}

fn band_word_offset(fi: u32) -> u32 {
    return params.band_byte_offset[fi >> 2u][fi & 3u] >> 2u;
}

fn sample_lsc(phase: u32, x: u32, y: u32) -> f32 {
    let rows = params.lsc_rows;
    let cols = params.lsc_cols;
    if (rows == 0u || cols == 0u) { return 1.0; }
    if (rows == 1u && cols == 1u) { return lsc_grid[phase]; }
    let gx = clamp(f32(x) * params.inv_dims.x, 0.0, params.inv_dims.z);
    let gy = clamp(f32(y) * params.inv_dims.y, 0.0, params.inv_dims.w);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, cols - 1u);
    let y1 = min(y0 + 1u, rows - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let base = phase * rows * cols;
    let g00 = lsc_grid[base + y0 * cols + x0];
    let g10 = lsc_grid[base + y0 * cols + x1];
    let g01 = lsc_grid[base + y1 * cols + x0];
    let g11 = lsc_grid[base + y1 * cols + x1];
    return mix(mix(g00, g10, fx), mix(g01, g11, fx), fy);
}

fn sample_lsc4_wg(x: u32, y: u32, use_cache: bool, gx_lo: u32, gy_lo: u32) -> vec4<f32> {
    if (!use_cache) {
        return vec4<f32>(
            sample_lsc(0u, x, y),
            sample_lsc(1u, x, y),
            sample_lsc(2u, x, y),
            sample_lsc(3u, x, y),
        );
    }
    let rows = params.lsc_rows;
    let cols = params.lsc_cols;
    let gx = clamp(f32(x) * params.inv_dims.x, 0.0, params.inv_dims.z);
    let gy = clamp(f32(y) * params.inv_dims.y, 0.0, params.inv_dims.w);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, cols - 1u);
    let y1 = min(y0 + 1u, rows - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let lx0 = x0 - gx_lo;
    let lx1 = x1 - gx_lo;
    let ly0 = (y0 - gy_lo) * 3u;
    let ly1 = (y1 - gy_lo) * 3u;
    return mix(
        mix(lsc_knots[ly0 + lx0], lsc_knots[ly0 + lx1], fx),
        mix(lsc_knots[ly1 + lx0], lsc_knots[ly1 + lx1], fx),
        fy,
    );
}

fn load_ref_raw(x: u32, y: u32) -> f32 {
    let idx = y * params.in_w + x;
    let v = unpack2x16float(ref_f16[idx >> 1u]);
    return select(v.x, v.y, (idx & 1u) != 0u);
}

fn load_sat_u8(x: u32, y: u32) -> f32 {
    let idx = y * params.in_w + x;
    let word = ref_sat_u8[idx >> 2u];
    return f32((word >> ((idx & 3u) * 8u)) & 0xFFu) * (1.0 / 255.0);
}

fn load_src_dn_band(frame_word_base: u32, row_start: u32, x: u32, y: u32) -> f32 {
    let idx = (y - row_start) * params.in_w + x;
    let word = src_all_u16[frame_word_base + (idx >> 1u)];
    return f32(select(word & 0xFFFFu, word >> 16u, (idx & 1u) != 0u));
}

// 1-px directional Hamilton-Adams tone-compressed green for sharp structure tensor (±1 sensor px = ±2 50MP px!).
fn tile_ha_g_tc(tx_in: i32, ty_in: i32, base_ix: i32, base_iy: i32, lsc_q: vec4<f32>, cfa_lut: u32) -> f32 {
    let tx = clamp(tx_in, 2, 17);
    let ty = clamp(ty_in, 2, 17);
    let gx_u = u32(clamp(base_ix + tx, 0, i32(params.in_w) - 1));
    let gy_u = u32(clamp(base_iy + ty, 0, i32(params.in_h) - 1));
    let ph_c = ((gy_u & 1u) << 1u) | (gx_u & 1u);
    let c0 = cfa_color_lut(cfa_lut, ph_c);
    let r_0 = u32(ty) * 20u;
    let x0 = u32(tx);
    var g_val: f32;
    if (c0 == 1u) {
        g_val = ref_tile[r_0 + x0] * lsc_q[ph_c];
    } else {
        let p_c = ref_tile[r_0 + x0] * lsc_q[ph_c];
        let ph_h = ph_c ^ 1u;
        let ph_v = ph_c ^ 2u;
        let g_l = ref_tile[r_0 + u32(tx - 1)] * lsc_q[ph_h];
        let g_r = ref_tile[r_0 + u32(tx + 1)] * lsc_q[ph_h];
        let g_u = ref_tile[u32(ty - 1) * 20u + x0] * lsc_q[ph_v];
        let g_d = ref_tile[u32(ty + 1) * 20u + x0] * lsc_q[ph_v];
        let c_l2 = ref_tile[r_0 + u32(tx - 2)] * lsc_q[ph_c];
        let c_r2 = ref_tile[r_0 + u32(tx + 2)] * lsc_q[ph_c];
        let c_u2 = ref_tile[u32(ty - 2) * 20u + x0] * lsc_q[ph_c];
        let c_d2 = ref_tile[u32(ty + 2) * 20u + x0] * lsc_q[ph_c];
        let lap_h = 2.0 * p_c - c_l2 - c_r2;
        let lap_v = 2.0 * p_c - c_u2 - c_d2;
        let dh = abs(g_l - g_r) + abs(lap_h);
        let dv = abs(g_u - g_d) + abs(lap_v);
        let wh = dv / (dh + dv + 1e-5);
        let g_min = min(min(g_l, g_r), min(g_u, g_d));
        let g_max = max(max(g_l, g_r), max(g_u, g_d));
        let g_lo = min(g_min * 0.85, g_min * 1.15);
        let g_hi = max(g_max * 1.15, g_max * 0.85);
        let gh = clamp(0.5 * (g_l + g_r) + 0.25 * lap_h, g_lo, g_hi);
        let gv = clamp(0.5 * (g_u + g_d) + 0.25 * lap_v, g_lo, g_hi);
        g_val = mix(gv, gh, wh);
    }
    let g_lin = max(g_val * params.wb_gains.y, 0.0);
    return g_lin / (g_lin + 1.0);
}

// Centered Hamilton-Adams directional 3x3 Bayer demosaic with (C - G) color-difference R/B reconstruction!
fn tile_local_3x3_rgb(base_ix: i32, base_iy: i32, ix: u32, iy: u32, lsc_q: vec4<f32>, cfa_lut: u32) -> vec3<f32> {
    let tx = clamp(i32(ix) - base_ix, 2, 17);
    let ty = clamp(i32(iy) - base_iy, 2, 17);
    let ph_c = ((iy & 1u) << 1u) | (ix & 1u);
    let c0 = cfa_color_lut(cfa_lut, ph_c);
    let r_m2 = u32(ty - 2) * 20u;
    let r_m1 = u32(ty - 1) * 20u;
    let r_0 = u32(ty) * 20u;
    let r_p1 = u32(ty + 1) * 20u;
    let r_p2 = u32(ty + 2) * 20u;
    let xm2 = u32(tx - 2);
    let xm = u32(tx - 1);
    let x0 = u32(tx);
    let xp = u32(tx + 1);
    let xp2 = u32(tx + 2);
    let p_c = ref_tile[r_0 + x0] * lsc_q[ph_c];
    let ph_h = ph_c ^ 1u;
    let ph_v = ph_c ^ 2u;
    let ph_d = ph_c ^ 3u;
    let g_l = ref_tile[r_0 + xm] * lsc_q[ph_h];
    let g_r = ref_tile[r_0 + xp] * lsc_q[ph_h];
    let g_u = ref_tile[r_m1 + x0] * lsc_q[ph_v];
    let g_d = ref_tile[r_p1 + x0] * lsc_q[ph_v];
    let p_h = 0.5 * (g_l + g_r);
    let p_v = 0.5 * (g_u + g_d);
    var r = 0.0;
    var g = 0.0;
    var b = 0.0;
    if (c0 == 1u) {
        g = p_c;
        // Hamilton-Adams (C - G) color-difference interpolation on Green site (0 extra WGSM!)
        let g_l_est = 0.25 * (
            ref_tile[r_0 + xm2] * lsc_q[ph_c] + p_c
          + ref_tile[r_m1 + xm] * lsc_q[ph_d] + ref_tile[r_p1 + xm] * lsc_q[ph_d]
        );
        let g_r_est = 0.25 * (
            p_c + ref_tile[r_0 + xp2] * lsc_q[ph_c]
          + ref_tile[r_m1 + xp] * lsc_q[ph_d] + ref_tile[r_p1 + xp] * lsc_q[ph_d]
        );
        let g_u_est = 0.25 * (
            ref_tile[r_m2 + x0] * lsc_q[ph_c] + p_c
          + ref_tile[r_m1 + xm] * lsc_q[ph_d] + ref_tile[r_m1 + xp] * lsc_q[ph_d]
        );
        let g_d_est = 0.25 * (
            p_c + ref_tile[r_p2 + x0] * lsc_q[ph_c]
          + ref_tile[r_p1 + xm] * lsc_q[ph_d] + ref_tile[r_p1 + xp] * lsc_q[ph_d]
        );
        let ch_cd = g + 0.5 * ((g_l - g_l_est) + (g_r - g_r_est));
        let cv_cd = g + 0.5 * ((g_u - g_u_est) + (g_d - g_d_est));
        if (cfa_color_lut(cfa_lut, ph_h) == 0u) { r = ch_cd; b = cv_cd; } else { r = cv_cd; b = ch_cd; }
    } else {
        let c_l2 = ref_tile[r_0 + xm2] * lsc_q[ph_c];
        let c_r2 = ref_tile[r_0 + xp2] * lsc_q[ph_c];
        let c_u2 = ref_tile[r_m2 + x0] * lsc_q[ph_c];
        let c_d2 = ref_tile[r_p2 + x0] * lsc_q[ph_c];
        let lap_h = 2.0 * p_c - c_l2 - c_r2;
        let lap_v = 2.0 * p_c - c_u2 - c_d2;
        let dh = abs(g_l - g_r) + abs(lap_h);
        let dv = abs(g_u - g_d) + abs(lap_v);
        let wh = dv / (dh + dv + 1e-5);
        let g_min = min(min(g_l, g_r), min(g_u, g_d));
        let g_max = max(max(g_l, g_r), max(g_u, g_d));
        let g_lo = min(g_min * 0.85, g_min * 1.15);
        let g_hi = max(g_max * 1.15, g_max * 0.85);
        let gh = clamp(p_h + 0.25 * lap_h, g_lo, g_hi);
        let gv = clamp(p_v + 0.25 * lap_v, g_lo, g_hi);
        g = mix(gv, gh, wh);
        // P/Q diagonal (C - G) color-difference reconstruction for opposite R/B channel!
        let r_nw = ref_tile[r_m1 + xm] * lsc_q[ph_d];
        let r_ne = ref_tile[r_m1 + xp] * lsc_q[ph_d];
        let r_sw = ref_tile[r_p1 + xm] * lsc_q[ph_d];
        let r_se = ref_tile[r_p1 + xp] * lsc_q[ph_d];
        let g_nw = 0.25 * (ref_tile[r_m1 + xm2] * lsc_q[ph_v] + g_u + ref_tile[r_m2 + xm] * lsc_q[ph_h] + g_l);
        let g_ne = 0.25 * (g_u + ref_tile[r_m1 + xp2] * lsc_q[ph_v] + ref_tile[r_m2 + xp] * lsc_q[ph_h] + g_r);
        let g_sw = 0.25 * (ref_tile[r_p1 + xm2] * lsc_q[ph_v] + g_d + g_l + ref_tile[r_p2 + xm] * lsc_q[ph_h]);
        let g_se = 0.25 * (g_d + ref_tile[r_p1 + xp2] * lsc_q[ph_v] + g_r + ref_tile[r_p2 + xp] * lsc_q[ph_h]);
        let nw = r_nw - g_nw;
        let ne = r_ne - g_ne;
        let sw = r_sw - g_sw;
        let se = r_se - g_se;
        let dp = abs(nw - se) + 0.5 * abs(g_nw - 2.0 * g + g_se);
        let dq = abs(ne - sw) + 0.5 * abs(g_ne - 2.0 * g + g_sw);
        let wp = (1e-5 + dq * dq) / (2e-5 + dp * dp + dq * dq);
        let opp = g + wp * 0.5 * (nw + se) + (1.0 - wp) * 0.5 * (ne + sw);
        if (c0 == 0u) {
            r = p_c;
            b = opp;
        } else {
            b = p_c;
            r = opp;
        }
    }
    return vec3<f32>(r * params.wb_gains.x, g * params.wb_gains.y, b * params.wb_gains.z);
}

fn tile_quad_rgb(base_ix: i32, base_iy: i32, ix: u32, iy: u32, lsc_q: vec4<f32>, cfa_lut: u32) -> vec3<f32> {
    let qx0 = min(ix & ~1u, max(params.in_w, 2u) - 2u);
    let qy0 = min(iy & ~1u, max(params.in_h, 2u) - 2u);
    let tx0 = u32(clamp(i32(qx0) - base_ix, 0, 18));
    let ty0 = u32(clamp(i32(qy0) - base_iy, 0, 18));
    let vals = vec4<f32>(
        ref_tile[ty0 * 20u + tx0] * lsc_q.x,
        ref_tile[ty0 * 20u + tx0 + 1u] * lsc_q.y,
        ref_tile[(ty0 + 1u) * 20u + tx0] * lsc_q.z,
        ref_tile[(ty0 + 1u) * 20u + tx0 + 1u] * lsc_q.w,
    );
    var r = 0.0;
    var g_sum = 0.0;
    var g_cnt = 0.0;
    var b = 0.0;
    for (var ph = 0u; ph < 4u; ph = ph + 1u) {
        let c = cfa_color_lut(cfa_lut, ph);
        let val = vals[ph] * wb_gain(c);
        if (c == 0u) { r = val; }
        else if (c == 1u) { g_sum = g_sum + val; g_cnt = g_cnt + 1.0; }
        else { b = val; }
    }
    return vec3<f32>(r, g_sum / max(g_cnt, 1.0), b);
}

fn pack_rgb(c: vec3<f32>) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(-1.0), vec3<f32>(65000.0));
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, 0.0)));
}

const MONO_AUX_INVALID: f32 = -2.0;

fn pack_rgba(c: vec3<f32>, aux: f32) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(-1.0), vec3<f32>(65000.0));
    let a = clamp(aux, -4.0, 4.0);
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, a)));
}

fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn chromaticity(p: vec3<f32>) -> vec3<f32> {
    let pos = max(p, vec3<f32>(0.0));
    return pos / (pos.x + pos.y + pos.z + 1e-4);
}


@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tile_x = params.tile_rect.x;
    let tile_w = select(params.tile_rect.y, params.out_w, params.tile_rect.y == 0u);
    let ox_l = wg.x * 16u + lid.x;
    let ox = tile_x + ox_l;
    let oy_l = wg.y * 16u + lid.y;
    let oy = params.out_stripe_y + oy_l;
    let valid_out = (ox_l < tile_w && ox < params.out_w && oy_l < params.out_stripe_h && oy < params.out_h);

    let ox0 = tile_x + wg.x * 16u;
    let oy0 = params.out_stripe_y + wg.y * 16u;
    // out_stripe_y is guaranteed even -> q_x0 = ox0/2, q_y0 = oy0/2 spans exactly 8x8 unique (ix0, iy0)!
    let q_x0 = i32(ox0 >> 1u);
    let q_y0 = i32(oy0 >> 1u);
    let base_ix = q_x0 - 5;
    let base_iy = q_y0 - 5;
    let cfa_lut = cfa_lut_word();
    let iw_i = i32(params.in_w);
    let ih_i = i32(params.in_h);
    let n_src = min(params.n_src, 10u);

    // 1. Cooperative 20x20 ref tile + sat tile + <=3x3 LSC knots + 10x3x3 bilinear shift knots!
    let lsc_rows = params.lsc_rows;
    let lsc_cols = params.lsc_cols;
    let x_min_u = u32(clamp(base_ix, 0, iw_i - 1));
    let x_max_u = u32(clamp(base_ix + 19, 0, iw_i - 1));
    let y_min_u = u32(clamp(base_iy, 0, ih_i - 1));
    let y_max_u = u32(clamp(base_iy + 19, 0, ih_i - 1));
    let gx_lo = select(0u, u32(floor(clamp(f32(x_min_u) * params.inv_dims.x, 0.0, params.inv_dims.z))), lsc_cols >= 2u);
    let gx_hi = select(0u, min(u32(floor(clamp(f32(x_max_u) * params.inv_dims.x, 0.0, params.inv_dims.z))) + 1u, lsc_cols - 1u), lsc_cols >= 2u);
    let gy_lo = select(0u, u32(floor(clamp(f32(y_min_u) * params.inv_dims.y, 0.0, params.inv_dims.w))), lsc_rows >= 2u);
    let gy_hi = select(0u, min(u32(floor(clamp(f32(y_max_u) * params.inv_dims.y, 0.0, params.inv_dims.w))) + 1u, lsc_rows - 1u), lsc_rows >= 2u);
    let use_lsc_cache = (lsc_rows >= 2u && lsc_cols >= 2u && (gx_hi - gx_lo) <= 2u && (gy_hi - gy_lo) <= 2u);

    let tp = max(params.tile_px, 1u);
    let inv_tp = 1.0 / f32(tp);
    let sc_m1 = max(params.shift_cols, 1u) - 1u;
    let sr_m1 = max(params.shift_rows, 1u) - 1u;
    let sh_x_lo = u32(floor(clamp((f32(ox0) * 0.5 - 0.25) * inv_tp - 0.5, 0.0, f32(sc_m1))));
    let sh_y_lo = u32(floor(clamp((f32(oy0) * 0.5 - 0.25) * inv_tp - 0.5, 0.0, f32(sr_m1))));

    if (lidx == 0u) {
        atomicStore(&any_sat_wg, 0u);
    }
    if (use_lsc_cache && lidx < 9u) {
        let kx = lidx % 3u;
        let ky = lidx / 3u;
        let cx = min(gx_lo + kx, lsc_cols - 1u);
        let cy = min(gy_lo + ky, lsc_rows - 1u);
        let stride = lsc_rows * lsc_cols;
        let cell = cy * lsc_cols + cx;
        lsc_knots[lidx] = vec4<f32>(
            lsc_grid[cell],
            lsc_grid[stride + cell],
            lsc_grid[2u * stride + cell],
            lsc_grid[3u * stride + cell],
        );
    }
    if (lidx < n_src * 9u) {
        let fi_k = lidx / 9u;
        let k_rem = lidx % 9u;
        let kx = min(sh_x_lo + (k_rem % 3u), sc_m1);
        let ky = min(sh_y_lo + (k_rem / 3u), sr_m1);
        wg_shifts[lidx] = shifts_all[fi_k * params.shift_frame_stride + ky * params.shift_cols + kx];
    }
    var ti = lidx;
    while (ti < 400u) {
        let tx = i32(ti % 20u);
        let ty = i32(ti / 20u);
        let sx = u32(clamp(base_ix + tx, 0, iw_i - 1));
        let sy = u32(clamp(base_iy + ty, 0, ih_i - 1));
        ref_tile[ti] = load_ref_raw(sx, sy);
        if (params.has_sat_mask != 0u) {
            sat_tile[ti] = load_sat_u8(sx, sy);
        }
        ti = ti + 256u;
    }
    workgroupBarrier();

    // 2. Cooperative 12x12 tone-compressed structure tensor + zero-barrier WG saturation reduction.
    if (params.has_sat_mask != 0u) {
        var s_any = sat_tile[lidx] > 1e-4;
        if (lidx + 256u < 400u && sat_tile[lidx + 256u] > 1e-4) {
            s_any = true;
        }
        if (s_any) {
            atomicOr(&any_sat_wg, 1u);
        }
    }
    if (lidx < 144u) {
        let cx_wg = u32(clamp(base_ix + 9, 0, iw_i - 1));
        let cy_wg = u32(clamp(base_iy + 9, 0, ih_i - 1));
        let wg_lsc = sample_lsc4_wg(cx_wg, cy_wg, use_lsc_cache, gx_lo, gy_lo);
        let jx = i32(lidx % 12u);
        let jy = i32(lidx / 12u);
        let tx_j = 3 + jx;
        let ty_j = 3 + jy;
        let dgx = 0.5 * (tile_ha_g_tc(tx_j + 1, ty_j, base_ix, base_iy, wg_lsc, cfa_lut)
                       - tile_ha_g_tc(tx_j - 1, ty_j, base_ix, base_iy, wg_lsc, cfa_lut));
        let dgy = 0.5 * (tile_ha_g_tc(tx_j, ty_j + 1, base_ix, base_iy, wg_lsc, cfa_lut)
                       - tile_ha_g_tc(tx_j, ty_j - 1, base_ix, base_iy, wg_lsc, cfa_lut));
        j_tile[lidx] = vec4<f32>(dgx * dgx, dgy * dgy, dgx * dgy, 0.0);
    }
    workgroupBarrier();

    // 3. Cooperative 64-quad WGSM prepass: computes ref RGB, noise-calibrated anisotropy tensor,
    //    g_lw4, and HDR-aware inv_ref_var4 ONCE per 2x2 output block (-75% setup ALU/SFU!).
    let wb4 = vec4<f32>(
        wb_gain(cfa_color_lut(cfa_lut, 0u)),
        wb_gain(cfa_color_lut(cfa_lut, 1u)),
        wb_gain(cfa_color_lut(cfa_lut, 2u)),
        wb_gain(cfa_color_lut(cfa_lut, 3u)),
    );
    if (lidx < 64u) {
        let qx = lidx & 7u;
        let qy = lidx >> 3u;
        let ix_q = u32(clamp(q_x0 + i32(qx), 0, iw_i - 1));
        let iy_q = u32(clamp(q_y0 + i32(qy), 0, ih_i - 1));
        let lsc_q = sample_lsc4_wg(ix_q, iy_q, use_lsc_cache, gx_lo, gy_lo);
        let ref_c = tile_local_3x3_rgb(base_ix, base_iy, ix_q, iy_q, lsc_q, cfa_lut);

        let g_lw4 = lsc_q * wb4;
        let inv_g_lw4 = 1.0 / max(g_lw4, vec4<f32>(1e-4));
        let floor_raw4 = vec4<f32>(1e-6) * (inv_g_lw4 * inv_g_lw4);
        let r_ref4 = vec4<f32>(
            select(select(ref_c.z, ref_c.y, cfa_color_lut(cfa_lut, 0u) == 1u), ref_c.x, cfa_color_lut(cfa_lut, 0u) == 0u),
            select(select(ref_c.z, ref_c.y, cfa_color_lut(cfa_lut, 1u) == 1u), ref_c.x, cfa_color_lut(cfa_lut, 1u) == 0u),
            select(select(ref_c.z, ref_c.y, cfa_color_lut(cfa_lut, 2u) == 1u), ref_c.x, cfa_color_lut(cfa_lut, 2u) == 0u),
            select(select(ref_c.z, ref_c.y, cfa_color_lut(cfa_lut, 3u) == 1u), ref_c.x, cfa_color_lut(cfa_lut, 3u) == 0u),
        );
        let ref_raw4 = r_ref4 * inv_g_lw4;
        let ref_raw4_pos = max(ref_raw4, vec4<f32>(0.0));
        // Smooth C1 HDR variance boost across [0.88, 0.96] (replaces abrupt 0.935 jump -> zero highlight seams!).
        let hl_t4 = clamp((ref_raw4_pos - vec4<f32>(0.88)) * 12.5, vec4<f32>(0.0), vec4<f32>(1.0));
        let hdr_boost4 = vec4<f32>(1.0) + 15.0 * (hl_t4 * hl_t4 * (vec4<f32>(3.0) - 2.0 * hl_t4));
        let ref_var4 = max((params.ref_noise_s * ref_raw4_pos + params.ref_noise_o) * hdr_boost4, max(vec4<f32>(1e-6), floor_raw4));

        // 3x3 Gaussian-smoothed structure tensor + noise-calibrated anisotropy floor!
        let jc_x = clamp(i32(ix_q) - base_ix - 3, 1, 10);
        let jc_y = clamp(i32(iy_q) - base_iy - 3, 1, 10);
        var sxx = 0.0;
        var syy = 0.0;
        var sxy = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let wy = select(1.0, 2.0, dy == 0);
            let row_o = u32(jc_y + dy) * 12u;
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let wt = wy * select(1.0, 2.0, dx == 0);
                let jv = j_tile[row_o + u32(jc_x + dx)];
                sxx = sxx + wt * jv.x;
                syy = syy + wt * jv.y;
                sxy = sxy + wt * jv.z;
            }
        }
        let jxx = sxx * (1.0 / 16.0);
        let jyy = syy * (1.0 / 16.0);
        let jxy = sxy * (1.0 / 16.0);
        let tr = jxx + jyy;
        let half_diff = 0.5 * (jxx - jyy);
        let disc = sqrt(half_diff * half_diff + jxy * jxy);
        let l1 = tr * 0.5 + disc;
        let l2 = max(tr * 0.5 - disc, 0.0);
        let g_pos = max(ref_c.y, 0.0);
        let g_den = (1.0 + g_pos);
        let g_den2 = g_den * g_den;
        let g_is_xw = cfa_color_lut(cfa_lut, 0u) == 1u;
        let g_lsc = select(0.5 * (lsc_q.y + lsc_q.z), 0.5 * (lsc_q.x + lsc_q.w), g_is_xw);
        let g_ns = select(0.5 * (params.ref_noise_s.y + params.ref_noise_s.z), 0.5 * (params.ref_noise_s.x + params.ref_noise_s.w), g_is_xw);
        let g_no = select(0.5 * (params.ref_noise_o.y + params.ref_noise_o.z), 0.5 * (params.ref_noise_o.x + params.ref_noise_o.w), g_is_xw);
        let var_g_tc = ((g_ns * g_pos * g_lsc + g_no * g_lsc * g_lsc) * params.wb_gains.y * params.wb_gains.y) / (g_den2 * g_den2);
        let aniso_floor = max(1.5e-3, 18.0 * var_g_tc);
        let aniso = clamp((l1 - l2) / (l1 + l2 + aniso_floor), 0.0, 0.90);
        let ex = select(jxy, half_diff + disc, jxx >= jyy);
        let ey = select(-half_diff + disc, jxy, jxx >= jyy);
        let elen = sqrt(ex * ex + ey * ey);
        var cos_t = 1.0;
        var sin_t = 0.0;
        if (elen > 1e-12) {
            let inv_e = 1.0 / elen;
            cos_t = ex * inv_e;
            sin_t = ey * inv_e;
        } else if (jxx < jyy) {
            cos_t = 0.0;
            sin_t = 1.0;
        }
        // Mono Pro reliable-region transverse tightening (zero extra WGSM, zero gather-loop VGPR growth!):
        let g_var_lin = (g_ns * g_pos * g_lsc + g_no * g_lsc * g_lsc) * params.wb_gains.y * params.wb_gains.y;
        let q_n_norm = smoothstep_f(3.0, 6.0, f32(max(params.tile_rect.z, 1u)));
        let q_aniso = smoothstep_f(0.25, 0.65, aniso);
        let q_snr = smoothstep_f(4.0, 10.0, g_pos / sqrt(max(g_var_lin, 1e-12)));
        let q_base = q_n_norm * q_aniso * q_snr;
        var q_pre = 0.0;
        if (q_base > 0.0) {
            let chi_c = chromaticity(ref_c);
            let ix_min = max(0, base_ix + 2);
            let ix_max = min(iw_i - 1, base_ix + 17);
            let iy_min = max(0, base_iy + 2);
            let iy_max = min(ih_i - 1, base_iy + 17);
            var e_chi = 0.0;
            for (var nk = 0u; nk < 4u; nk = nk + 1u) {
                let dnx = select(select(0, 2, nk == 1u), -2, nk == 0u);
                let dny = select(select(0, 2, nk == 3u), -2, nk == 2u);
                let nx_q = u32(clamp(i32(ix_q) + dnx, ix_min, ix_max));
                let ny_q = u32(clamp(i32(iy_q) + dny, iy_min, iy_max));
                let dc = abs(chromaticity(tile_local_3x3_rgb(base_ix, base_iy, nx_q, ny_q, lsc_q, cfa_lut)) - chi_c);
                e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
            }
            let q_chi = 1.0 - smoothstep_f(0.025, 0.10, e_chi);
            var max_sh_grad = 0.0;
            let q_sx0 = u32(floor(clamp(f32(ix_q) * inv_tp - 0.5, 0.0, f32(sc_m1))));
            let q_sy0 = u32(floor(clamp(f32(iy_q) * inv_tp - 0.5, 0.0, f32(sr_m1))));
            let kx0 = select(0u, min(q_sx0 - sh_x_lo, 1u), q_sx0 >= sh_x_lo);
            let ky0 = select(0u, min(q_sy0 - sh_y_lo, 1u), q_sy0 >= sh_y_lo);
            for (var fk = 0u; fk < n_src; fk = fk + 1u) {
                let sb = fk * 9u;
                let s00 = wg_shifts[sb + ky0 * 3u + kx0];
                let s10 = wg_shifts[sb + ky0 * 3u + (kx0 + 1u)];
                let s01 = wg_shifts[sb + (ky0 + 1u) * 3u + kx0];
                max_sh_grad = max(max_sh_grad, max(length(s10 - s00), length(s01 - s00)));
            }
            let q_motion = 1.0 - smoothstep_f(0.35, 1.25, max_sh_grad);
            q_pre = q_base * q_chi * q_motion;
        }
        let sig_across_base = select(0.50, 0.41, n_src >= 7u) - 0.06 * aniso;
        let sig_across = max(0.35, sig_across_base * (1.0 - 0.08 * q_pre));
        let sig_along = 0.56 + 0.26 * aniso;
        let inv_a2_u = 0.0625 / (sig_across * sig_across);
        let inv_l2_u = 0.0625 / (sig_along * sig_along);
        let c2 = cos_t * cos_t;
        let s2 = sin_t * sin_t;
        let m_xx = c2 * inv_a2_u + s2 * inv_l2_u;
        let m_yy = s2 * inv_a2_u + c2 * inv_l2_u;
        let m_2xy = 2.0 * cos_t * sin_t * (inv_a2_u - inv_l2_u);

        q_ref_raw4[lidx] = ref_raw4;
        q_m[lidx] = vec4<f32>(m_xx, m_yy, m_2xy, max(ref_c.y * ref_c.y, 1e-4));
        q_g_lw4[lidx] = g_lw4;
        q_irv4[lidx] = 1.0 / ref_var4;
    }
    workgroupBarrier();

    // Safe early return — zero barriers remain below (keeps Adreno QGLC CFG & VGPR liveness clean!).
    if (!valid_out) {
        return;
    }

    let src_x = f32(ox) * 0.5 - 0.25;
    let src_y = f32(oy) * 0.5 - 0.25;
    let ix0 = u32(clamp(src_x + 0.5, 0.0, f32(params.in_w - 1u)));
    let iy0 = u32(clamp(src_y + 0.5, 0.0, f32(params.in_h - 1u)));

    let qi = ((lid.y >> 1u) << 3u) | (lid.x >> 1u);
    let ref_raw4 = q_ref_raw4[qi];
    let qm = q_m[qi];
    let m_xx = qm.x;
    let m_yy = qm.y;
    let m_2xy = qm.z;
    let local_scale2 = qm.w;
    let g_lw4 = q_g_lw4[qi];
    let inv_ref_var4 = q_irv4[qi];

    let inv_g_lw4 = 1.0 / max(g_lw4, vec4<f32>(1e-4));
    let inv_g2_4 = inv_g_lw4 * inv_g_lw4;
    let floor_raw4 = vec4<f32>(1e-6) * inv_g2_4;
    let ref_raw4_pos = max(ref_raw4, vec4<f32>(0.0));
    let ref_var4 = 1.0 / max(inv_ref_var4, vec4<f32>(1e-8));
    let gden_base4 = fma(ref_var4, vec4<f32>(6.0), (0.015 * local_scale2 + 4.0e-6) * inv_g2_4);

    // Reconstruct ref_c from precomputed quad values (0 extra WGSM!).
    let r_ref4 = ref_raw4 * g_lw4;
    var ref_c = vec3<f32>(0.0);
    var ref_g_cnt = 0.0;
    for (var ph = 0u; ph < 4u; ph = ph + 1u) {
        let ch = cfa_color_lut(cfa_lut, ph);
        if (ch == 0u) { ref_c.x = r_ref4[ph]; }
        else if (ch == 1u) { ref_c.y = ref_c.y + r_ref4[ph]; ref_g_cnt = ref_g_cnt + 1.0; }
        else { ref_c.z = r_ref4[ph]; }
    }
    ref_c.y = ref_c.y / max(ref_g_cnt, 1.0);

    // Bilinear 4-tile shift interpolation weights (read from WGSM wg_shifts, 0 DDR traffic!).
    let fx_c = clamp(src_x * inv_tp - 0.5, 0.0, f32(sc_m1));
    let fy_c = clamp(src_y * inv_tp - 0.5, 0.0, f32(sr_m1));
    let sx0 = u32(floor(fx_c));
    let sy0 = u32(floor(fy_c));
    let sx1 = min(sx0 + 1u, sc_m1);
    let sy1 = min(sy0 + 1u, sr_m1);
    let sfx = fx_c - f32(sx0);
    let sfy = fy_c - f32(sy0);
    let lx0 = min(sx0 - sh_x_lo, 2u);
    let lx1 = min(sx1 - sh_x_lo, 2u);
    let ly0 = min(sy0 - sh_y_lo, 2u) * 3u;
    let ly1 = min(sy1 - sh_y_lo, 2u) * 3u;

    var acc4 = vec4<f32>(0.0);
    var wsum4 = vec4<f32>(0.0);

    // 4. Reference frame 3x3 gather from WGSM ref_tile (0 SFU, 0 exp2, 0 fdiv!).
    let rcx_i = i32(ix0);
    let rcy_i = i32(iy0);
    if (rcx_i >= 1 && rcy_i >= 1 && rcx_i + 1 < iw_i && rcy_i + 1 < ih_i) {
        let p0 = ((u32(rcy_i) & 1u) << 1u) | (u32(rcx_i) & 1u);
        let irv = perm_p0(inv_ref_var4, p0);
        let rt_x = u32(rcx_i - base_ix);
        let rt_y = u32(rcy_i - base_iy);
        let row_m1 = (rt_y - 1u) * 20u + rt_x;
        let row_0 = rt_y * 20u + rt_x;
        let row_p1 = (rt_y + 1u) * 20u + rt_x;
        let bdx = f32(rcx_i) - src_x;
        let bdy = f32(rcy_i) - src_y;
        let dx_m = bdx - 1.0; let dx_0 = bdx; let dx_p = bdx + 1.0;
        let dy_m = bdy - 1.0; let dy_0 = bdy; let dy_p = bdy + 1.0;
        let t_x_m = m_xx * dx_m; let t_x_0 = m_xx * dx_0; let t_x_p = m_xx * dx_p;
        var ac = 0.0; var wc = 0.0;
        var ah = 0.0; var wh = 0.0;
        var av = 0.0; var wv = 0.0;
        var ad = 0.0; var wd = 0.0;

        let rmc = m_yy * dy_m * dy_m; let rml = m_2xy * dy_m;
        let umm = fma(dx_m, t_x_m + rml, rmc);
        if (umm <= 0.489003) { let w = fast_exp_neg8u(umm) * irv.w; ad = fma(w, ref_tile[row_m1 - 1u], ad); wd = wd + w; }
        let um0 = fma(dx_0, t_x_0 + rml, rmc);
        if (um0 <= 0.489003) { let w = fast_exp_neg8u(um0) * irv.z; av = fma(w, ref_tile[row_m1], av); wv = wv + w; }
        let ump = fma(dx_p, t_x_p + rml, rmc);
        if (ump <= 0.489003) { let w = fast_exp_neg8u(ump) * irv.w; ad = fma(w, ref_tile[row_m1 + 1u], ad); wd = wd + w; }

        let r0c = m_yy * dy_0 * dy_0; let r0l = m_2xy * dy_0;
        let u0m = fma(dx_m, t_x_m + r0l, r0c);
        if (u0m <= 0.489003) { let w = fast_exp_neg8u(u0m) * irv.y; ah = fma(w, ref_tile[row_0 - 1u], ah); wh = wh + w; }
        let u00 = fma(dx_0, t_x_0 + r0l, r0c);
        if (u00 <= 0.489003) { let w = fast_exp_neg8u(u00) * irv.x; ac = fma(w, ref_tile[row_0], ac); wc = wc + w; }
        let u0p = fma(dx_p, t_x_p + r0l, r0c);
        if (u0p <= 0.489003) { let w = fast_exp_neg8u(u0p) * irv.y; ah = fma(w, ref_tile[row_0 + 1u], ah); wh = wh + w; }

        let rpc = m_yy * dy_p * dy_p; let rpl = m_2xy * dy_p;
        let upm = fma(dx_m, t_x_m + rpl, rpc);
        if (upm <= 0.489003) { let w = fast_exp_neg8u(upm) * irv.w; ad = fma(w, ref_tile[row_p1 - 1u], ad); wd = wd + w; }
        let up0 = fma(dx_0, t_x_0 + rpl, rpc);
        if (up0 <= 0.489003) { let w = fast_exp_neg8u(up0) * irv.z; av = fma(w, ref_tile[row_p1], av); wv = wv + w; }
        let upp = fma(dx_p, t_x_p + rpl, rpc);
        if (upp <= 0.489003) { let w = fast_exp_neg8u(upp) * irv.w; ad = fma(w, ref_tile[row_p1 + 1u], ad); wd = wd + w; }

        acc4 = perm_p0(vec4<f32>(ac, ah, av, ad), p0);
        wsum4 = perm_p0(vec4<f32>(wc, wh, wv, wd), p0);
    } else {
        for (var rdy = -1; rdy <= 1; rdy = rdy + 1) {
            let sy_i = rcy_i + rdy;
            if (sy_i < 0 || sy_i >= ih_i) { continue; }
            let fdy = f32(sy_i) - src_y;
            let row_c = m_yy * fdy * fdy;
            let row_l = m_2xy * fdy;
            let ry_t = u32(sy_i - base_iy) * 20u;
            for (var rdx = -1; rdx <= 1; rdx = rdx + 1) {
                let sx_i = rcx_i + rdx;
                if (sx_i < 0 || sx_i >= iw_i) { continue; }
                let fdx = f32(sx_i) - src_x;
                let u = fma(fdx, fma(m_xx, fdx, row_l), row_c);
                if (!(u <= 0.489003)) { continue; }
                let ph = ((u32(sy_i) & 1u) << 1u) | (u32(sx_i) & 1u);
                let w = fast_exp_neg8u(u) * inv_ref_var4[ph];
                let raw = ref_tile[ry_t + u32(sx_i - base_ix)];
                acc4[ph] = fma(w, raw, acc4[ph]);
                wsum4[ph] = wsum4[ph] + w;
            }
        }
    }

    // 5. Gather up to 10 band-windowed normal + short HDR source frames directly via L1 cache
    //    (zero loop barriers, zero function-local array allocas, scalar 4-phase coherent ghost rejection!).
    let even_w = (params.in_w & 1u) == 0u;
    let half_w = params.in_w >> 1u;
    let ref_max_raw = max(max(ref_raw4.x, ref_raw4.y), max(ref_raw4.z, ref_raw4.w));

    for (var fi = 0u; fi < n_src; fi = fi + 1u) {
        let b_count = band_row_count(fi);
        if (b_count == 0u) { continue; }
        let inv_r2 = src_inv_r2(fi);
        // Continuous source-availability ramp across exposure ratio [0.18..0.30] and reference
        // brightness [0.55..0.75].
        // Note: `src_ratio(fi)` stores `0.93 / r`, so recover true exposure ratio via `1 / sqrt(inv_r2)`.
        let r_src = inverseSqrt(max(inv_r2, 1e-6));
        let rt_r = clamp((r_src - 0.18) / 0.12, 0.0, 1.0);
        let w_ratio = rt_r * rt_r * (3.0 - 2.0 * rt_r);
        let rt_b = clamp((ref_max_raw - 0.55) / 0.20, 0.0, 1.0);
        let w_bright = rt_b * rt_b * (3.0 - 2.0 * rt_b);
        let src_avail_w = select(1.0, max(w_ratio, w_bright), n_src >= 2u);
        if (src_avail_w <= 1e-4) { continue; }
        let sb = fi * 9u;
        let sh = mix(
            mix(wg_shifts[sb + ly0 + lx0], wg_shifts[sb + ly0 + lx1], sfx),
            mix(wg_shifts[sb + ly1 + lx0], wg_shifts[sb + ly1 + lx1], sfx),
            sfy,
        );
        let cx = src_x + sh.x;
        let cy = src_y + sh.y;
        let cx_i = i32(floor(cx + 0.5));
        let cy_i = i32(floor(cy + 0.5));
        if (!(cx_i + 1 >= 0 && cy_i + 1 >= 0 && cx_i - 1 < iw_i && cy_i - 1 < ih_i)) { continue; }

        let b_start = band_row_start(fi);
        let b_start_i = i32(b_start);
        let b_end_i = b_start_i + i32(b_count);
        let f_base = band_word_offset(fi);
        let raw_clip = src_ratio(fi);
        let neg_bl_sp = params.src_bl[fi];
        let f_inv_sp = params.src_inv_span[fi];
        let var_raw4 = max(params.src_noise_s[fi] * ref_raw4_pos + params.src_noise_o[fi], max(vec4<f32>(1e-6) * inv_r2, floor_raw4));
        let inv_var4 = vec4<f32>(src_avail_w) / var_raw4;
        let inv_gden4 = 1.0 / fma(var_raw4, vec4<f32>(6.0), gden_base4);

        // 4-phase coherent chi-squared ghost rejection per source frame (zero magenta/green ghost rims, zero local arrays!).
        if (even_w && cx_i >= 1 && cy_i >= 1 && cx_i + 1 < iw_i && cy_i + 1 < ih_i
            && (cy_i - 1) >= b_start_i && (cy_i + 1) < b_end_i) {
            let p0 = ((u32(cy_i) & 1u) << 1u) | (u32(cx_i) & 1u);
            let rr_p = perm_p0(ref_raw4, p0);
            let iv_p = perm_p0(inv_var4, p0);
            let ig_p = perm_p0(inv_gden4, p0);
            let sp_p = perm_p0(f_inv_sp, p0);
            let nb_p = perm_p0(neg_bl_sp, p0);

            let x0_u = u32(cx_i - 1);
            let i0 = x0_u >> 1u;
            let odd_x0 = (x0_u & 1u) != 0u;
            let rm1 = f_base + u32((cy_i - 1) - b_start_i) * half_w + i0;
            let r0w = rm1 + half_w;
            let rp1 = r0w + half_w;
            let bdx = f32(cx_i) - cx;
            let bdy = f32(cy_i) - cy;
            let dx_m = bdx - 1.0; let dx_0 = bdx; let dx_p = bdx + 1.0;
            let dy_m = bdy - 1.0; let dy_0 = bdy; let dy_p = bdy + 1.0;
            let t_x_m = m_xx * dx_m; let t_x_0 = m_xx * dx_0; let t_x_p = m_xx * dx_p;

            // VGPR-lean 2-pass over 6 cached packed u32 words (cuts 27 live f32 scalars down to 6 u32 + mask,
            // coalesced 64-bit pair loads, zero WGSM scratch alias, zero loop barriers).
            var wm0 = 0u; var wm1 = 0u;
            var w00 = 0u; var w01 = 0u;
            var wp0 = 0u; var wp1 = 0u;
            var tap_mask = 0u;
            var z2_sum = 0.0;
            var z2_cnt = 0.0;

            let rmc = m_yy * dy_m * dy_m; let rml = m_2xy * dy_m;
            let umm = fma(dx_m, t_x_m + rml, rmc);
            let um0 = fma(dx_0, t_x_0 + rml, rmc);
            let ump = fma(dx_p, t_x_p + rml, rmc);
            if (umm <= 0.489003 || um0 <= 0.489003 || ump <= 0.489003) {
                wm0 = src_all_u16[rm1];
                wm1 = src_all_u16[rm1 + 1u];
                if (umm <= 0.489003 && rr_p.w <= raw_clip) {
                    let raw = fma(f32(select(wm0 & 0xFFFFu, wm0 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                    if (raw <= raw_clip) { let rd = raw - rr_p.w; z2_sum = fma(rd * rd, ig_p.w, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 1u; }
                }
                if (um0 <= 0.489003 && rr_p.z <= raw_clip) {
                    let raw = fma(f32(select(wm0 >> 16u, wm1 & 0xFFFFu, odd_x0)), sp_p.z, nb_p.z);
                    if (raw <= raw_clip) { let rd = raw - rr_p.z; z2_sum = fma(rd * rd, ig_p.z, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 2u; }
                }
                if (ump <= 0.489003 && rr_p.w <= raw_clip) {
                    let raw = fma(f32(select(wm1 & 0xFFFFu, wm1 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                    if (raw <= raw_clip) { let rd = raw - rr_p.w; z2_sum = fma(rd * rd, ig_p.w, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 4u; }
                }
            }

            let r0c = m_yy * dy_0 * dy_0; let r0l = m_2xy * dy_0;
            let u0m = fma(dx_m, t_x_m + r0l, r0c);
            let u00 = fma(dx_0, t_x_0 + r0l, r0c);
            let u0p = fma(dx_p, t_x_p + r0l, r0c);
            if (u0m <= 0.489003 || u00 <= 0.489003 || u0p <= 0.489003) {
                w00 = src_all_u16[r0w];
                w01 = src_all_u16[r0w + 1u];
                if (u0m <= 0.489003 && rr_p.y <= raw_clip) {
                    let raw = fma(f32(select(w00 & 0xFFFFu, w00 >> 16u, odd_x0)), sp_p.y, nb_p.y);
                    if (raw <= raw_clip) { let rd = raw - rr_p.y; z2_sum = fma(rd * rd, ig_p.y, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 8u; }
                }
                if (u00 <= 0.489003 && rr_p.x <= raw_clip) {
                    let raw = fma(f32(select(w00 >> 16u, w01 & 0xFFFFu, odd_x0)), sp_p.x, nb_p.x);
                    if (raw <= raw_clip) { let rd = raw - rr_p.x; z2_sum = fma(rd * rd, ig_p.x, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 16u; }
                }
                if (u0p <= 0.489003 && rr_p.y <= raw_clip) {
                    let raw = fma(f32(select(w01 & 0xFFFFu, w01 >> 16u, odd_x0)), sp_p.y, nb_p.y);
                    if (raw <= raw_clip) { let rd = raw - rr_p.y; z2_sum = fma(rd * rd, ig_p.y, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 32u; }
                }
            }

            let rpc = m_yy * dy_p * dy_p; let rpl = m_2xy * dy_p;
            let upm = fma(dx_m, t_x_m + rpl, rpc);
            let up0 = fma(dx_0, t_x_0 + rpl, rpc);
            let upp = fma(dx_p, t_x_p + rpl, rpc);
            if (upm <= 0.489003 || up0 <= 0.489003 || upp <= 0.489003) {
                wp0 = src_all_u16[rp1];
                wp1 = src_all_u16[rp1 + 1u];
                if (upm <= 0.489003 && rr_p.w <= raw_clip) {
                    let raw = fma(f32(select(wp0 & 0xFFFFu, wp0 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                    if (raw <= raw_clip) { let rd = raw - rr_p.w; z2_sum = fma(rd * rd, ig_p.w, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 64u; }
                }
                if (up0 <= 0.489003 && rr_p.z <= raw_clip) {
                    let raw = fma(f32(select(wp0 >> 16u, wp1 & 0xFFFFu, odd_x0)), sp_p.z, nb_p.z);
                    if (raw <= raw_clip) { let rd = raw - rr_p.z; z2_sum = fma(rd * rd, ig_p.z, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 128u; }
                }
                if (upp <= 0.489003 && rr_p.w <= raw_clip) {
                    let raw = fma(f32(select(wp1 & 0xFFFFu, wp1 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                    if (raw <= raw_clip) { let rd = raw - rr_p.w; z2_sum = fma(rd * rd, ig_p.w, z2_sum); z2_cnt = z2_cnt + 1.0; tap_mask = tap_mask | 256u; }
                }
            }

            if (tap_mask != 0u) {
                let z2_quad = 0.85 * (z2_sum / z2_cnt);
                var ac = 0.0; var wc = 0.0;
                var ah = 0.0; var wh = 0.0;
                var av = 0.0; var wv = 0.0;
                var ad = 0.0; var wd = 0.0;
                if ((tap_mask & 7u) != 0u) {
                    if ((tap_mask & 1u) != 0u) {
                        let raw = fma(f32(select(wm0 & 0xFFFFu, wm0 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                        let rd = raw - rr_p.w;
                        let w = (fast_exp_neg8u(umm) * iv_p.w) / (1.0 + max((rd * rd) * ig_p.w, z2_quad));
                        ad = fma(w, raw, ad); wd = wd + w;
                    }
                    if ((tap_mask & 2u) != 0u) {
                        let raw = fma(f32(select(wm0 >> 16u, wm1 & 0xFFFFu, odd_x0)), sp_p.z, nb_p.z);
                        let rd = raw - rr_p.z;
                        let w = (fast_exp_neg8u(um0) * iv_p.z) / (1.0 + max((rd * rd) * ig_p.z, z2_quad));
                        av = fma(w, raw, av); wv = wv + w;
                    }
                    if ((tap_mask & 4u) != 0u) {
                        let raw = fma(f32(select(wm1 & 0xFFFFu, wm1 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                        let rd = raw - rr_p.w;
                        let w = (fast_exp_neg8u(ump) * iv_p.w) / (1.0 + max((rd * rd) * ig_p.w, z2_quad));
                        ad = fma(w, raw, ad); wd = wd + w;
                    }
                }
                if ((tap_mask & 56u) != 0u) {
                    if ((tap_mask & 8u) != 0u) {
                        let raw = fma(f32(select(w00 & 0xFFFFu, w00 >> 16u, odd_x0)), sp_p.y, nb_p.y);
                        let rd = raw - rr_p.y;
                        let w = (fast_exp_neg8u(u0m) * iv_p.y) / (1.0 + max((rd * rd) * ig_p.y, z2_quad));
                        ah = fma(w, raw, ah); wh = wh + w;
                    }
                    if ((tap_mask & 16u) != 0u) {
                        let raw = fma(f32(select(w00 >> 16u, w01 & 0xFFFFu, odd_x0)), sp_p.x, nb_p.x);
                        let rd = raw - rr_p.x;
                        let w = (fast_exp_neg8u(u00) * iv_p.x) / (1.0 + max((rd * rd) * ig_p.x, z2_quad));
                        ac = fma(w, raw, ac); wc = wc + w;
                    }
                    if ((tap_mask & 32u) != 0u) {
                        let raw = fma(f32(select(w01 & 0xFFFFu, w01 >> 16u, odd_x0)), sp_p.y, nb_p.y);
                        let rd = raw - rr_p.y;
                        let w = (fast_exp_neg8u(u0p) * iv_p.y) / (1.0 + max((rd * rd) * ig_p.y, z2_quad));
                        ah = fma(w, raw, ah); wh = wh + w;
                    }
                }
                if ((tap_mask & 448u) != 0u) {
                    if ((tap_mask & 64u) != 0u) {
                        let raw = fma(f32(select(wp0 & 0xFFFFu, wp0 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                        let rd = raw - rr_p.w;
                        let w = (fast_exp_neg8u(upm) * iv_p.w) / (1.0 + max((rd * rd) * ig_p.w, z2_quad));
                        ad = fma(w, raw, ad); wd = wd + w;
                    }
                    if ((tap_mask & 128u) != 0u) {
                        let raw = fma(f32(select(wp0 >> 16u, wp1 & 0xFFFFu, odd_x0)), sp_p.z, nb_p.z);
                        let rd = raw - rr_p.z;
                        let w = (fast_exp_neg8u(up0) * iv_p.z) / (1.0 + max((rd * rd) * ig_p.z, z2_quad));
                        av = fma(w, raw, av); wv = wv + w;
                    }
                    if ((tap_mask & 256u) != 0u) {
                        let raw = fma(f32(select(wp1 & 0xFFFFu, wp1 >> 16u, odd_x0)), sp_p.w, nb_p.w);
                        let rd = raw - rr_p.w;
                        let w = (fast_exp_neg8u(upp) * iv_p.w) / (1.0 + max((rd * rd) * ig_p.w, z2_quad));
                        ad = fma(w, raw, ad); wd = wd + w;
                    }
                }
                acc4 = acc4 + perm_p0(vec4<f32>(ac, ah, av, ad), p0);
                wsum4 = wsum4 + perm_p0(vec4<f32>(wc, wh, wv, wd), p0);
            }
        } else {
            // Border fallback (<0.1% of pixels): lightweight 2-pass 3x3 (zero function-local arrays!).
            var z2_sum = 0.0;
            var z2_cnt = 0.0;
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let sy_i = cy_i + dy;
                if (sy_i < 0 || sy_i >= ih_i || sy_i < b_start_i || sy_i >= b_end_i) { continue; }
                let fdy = f32(sy_i) - cy;
                let row_c = m_yy * fdy * fdy;
                let row_l = m_2xy * fdy;
                for (var dx = -1; dx <= 1; dx = dx + 1) {
                    let sx_i = cx_i + dx;
                    if (sx_i < 0 || sx_i >= iw_i) { continue; }
                    let fdx = f32(sx_i) - cx;
                    let u = fma(fdx, fma(m_xx, fdx, row_l), row_c);
                    if (!(u <= 0.489003)) { continue; }
                    let ph = ((u32(sy_i) & 1u) << 1u) | (u32(sx_i) & 1u);
                    if (ref_raw4[ph] > raw_clip) { continue; }
                    let raw = fma(load_src_dn_band(f_base, b_start, u32(sx_i), u32(sy_i)), f_inv_sp[ph], neg_bl_sp[ph]);
                    if (raw > raw_clip) { continue; }
                    let rd = raw - ref_raw4[ph];
                    z2_sum = z2_sum + (rd * rd) * inv_gden4[ph];
                    z2_cnt = z2_cnt + 1.0;
                }
            }
            if (z2_cnt > 0.0) {
                let z2_quad = 0.85 * (z2_sum / z2_cnt);
                for (var dy = -1; dy <= 1; dy = dy + 1) {
                    let sy_i = cy_i + dy;
                    if (sy_i < 0 || sy_i >= ih_i || sy_i < b_start_i || sy_i >= b_end_i) { continue; }
                    let fdy = f32(sy_i) - cy;
                    let row_c = m_yy * fdy * fdy;
                    let row_l = m_2xy * fdy;
                    for (var dx = -1; dx <= 1; dx = dx + 1) {
                        let sx_i = cx_i + dx;
                        if (sx_i < 0 || sx_i >= iw_i) { continue; }
                        let fdx = f32(sx_i) - cx;
                        let u = fma(fdx, fma(m_xx, fdx, row_l), row_c);
                        if (!(u <= 0.489003)) { continue; }
                        let ph = ((u32(sy_i) & 1u) << 1u) | (u32(sx_i) & 1u);
                        if (ref_raw4[ph] > raw_clip) { continue; }
                        let raw = fma(load_src_dn_band(f_base, b_start, u32(sx_i), u32(sy_i)), f_inv_sp[ph], neg_bl_sp[ph]);
                        if (raw > raw_clip) { continue; }
                        let rd = raw - ref_raw4[ph];
                        let z2 = (rd * rd) * inv_gden4[ph];
                        let w = (fast_exp_neg8u(u) * inv_var4[ph]) / (1.0 + max(z2, z2_quad));
                        acc4[ph] = fma(w, raw, acc4[ph]);
                        wsum4[ph] = wsum4[ph] + w;
                    }
                }
            }
        }
    }

    // Dimensionless WB/LSC/ISO-invariant effective sample coverage per phase before gain scaling!
    let eff_n4 = wsum4 / max(inv_ref_var4, vec4<f32>(1e-6));
    var eff_n = vec3<f32>(0.0);

    // Apply phase gains ONCE and fold 4 phases into RGB!
    acc4 = acc4 * inv_g_lw4;
    wsum4 = wsum4 * inv_g2_4;
    var acc = vec3<f32>(0.0);
    var wsum = vec3<f32>(0.0);
    for (var ph = 0u; ph < 4u; ph = ph + 1u) {
        let ch = cfa_color_lut(cfa_lut, ph);
        if (ch == 0u) { acc.x = acc.x + acc4[ph]; wsum.x = wsum.x + wsum4[ph]; eff_n.x = eff_n.x + eff_n4[ph]; }
        else if (ch == 1u) { acc.y = acc.y + acc4[ph]; wsum.y = wsum.y + wsum4[ph]; eff_n.y = eff_n.y + eff_n4[ph]; }
        else { acc.z = acc.z + acc4[ph]; wsum.z = wsum.z + wsum4[ph]; eff_n.z = eff_n.z + eff_n4[ph]; }
    }

    let g_out = select(ref_c.y, acc.y / wsum.y, wsum.y > 1e-7);
    var r_out = select(ref_c.x, acc.x / wsum.x, wsum.x > 1e-7);
    var b_out = select(ref_c.z, acc.z / wsum.z, wsum.z > 1e-7);
    // Green-guided sparse R/B chroma floor: prevents subpixel color zippering when R/B coverage is thin!
    let rb_floor = select(0.35, 0.45, n_src >= 7u);
    let inv_rb_floor = 1.0 / rb_floor;
    if (eff_n.y > 0.25) {
        if (eff_n.x < rb_floor) {
            let a_r = clamp(eff_n.x * inv_rb_floor, 0.0, 1.0);
            r_out = mix(max(g_out + (ref_c.x - ref_c.y), 0.0), r_out, a_r);
        }
        if (eff_n.z < rb_floor) {
            let a_b = clamp(eff_n.z * inv_rb_floor, 0.0, 1.0);
            b_out = mix(max(g_out + (ref_c.z - ref_c.y), 0.0), b_out, a_b);
        }
    }
    var p = vec3<f32>(r_out, g_out, b_out);
    // Single calibrated coverage confidence q_cov (matches CPU mono.rs 1:1!).
    var mono_aux = smoothstep_f(0.20, 0.70, min(eff_n.x, eff_n.z))
        * smoothstep_f(0.40, 1.20, eff_n.y);

    // 6. Lightweight local + smooth global-rim Inpaint Opposed highlight recovery!
    if (params.has_sat_mask != 0u && atomicLoad(&any_sat_wg) != 0u) {
        let lx_c = clamp(i32(ix0) - base_ix, 2, 17);
        let ly_c = clamp(i32(iy0) - base_iy, 2, 17);
        let c0 = cfa_color_lut(cfa_lut, ((iy0 & 1u) << 1u) | (ix0 & 1u));
        let s_own = sat_tile[u32(ly_c * 20 + lx_c)];
        var s_r = select(0.0, s_own, c0 == 0u);
        var s_g = select(0.0, s_own, c0 == 1u);
        var s_b = select(0.0, s_own, c0 == 2u);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let sy_w = u32(clamp(base_iy + ly_c + dy, 0, ih_i - 1));
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let sm = sat_tile[u32((ly_c + dy) * 20 + (lx_c + dx))];
                if (sm > 1e-4) {
                    let sx_w = u32(clamp(base_ix + lx_c + dx, 0, iw_i - 1));
                    let nc = cfa_color_lut(cfa_lut, ((sy_w & 1u) << 1u) | (sx_w & 1u));
                    if (nc != c0) {
                        if (nc == 0u) { s_r = max(s_r, sm); }
                        else if (nc == 1u) { s_g = max(s_g, sm); }
                        else { s_b = max(s_b, sm); }
                    }
                }
            }
        }
        let conf = max(s_r, max(s_g, s_b));
        if (conf > 1e-4) {
            let peak = max(p.x, max(p.y, p.z));
            let a_ge_b = p.x >= p.z;
            let g_hi = select(p.z, p.x, a_ge_b);
            let g_lo = select(p.x, p.z, a_ge_b);
            let s_lo = select(s_r, s_b, a_ge_b);
            let w_lo = clamp(1.0 - s_lo, 0.0, 1.0);
            let g_from_rb = (g_hi + w_lo * g_lo) / (1.0 + w_lo);
            let est_g0 = max(p.y, g_from_rb * s_g + p.y * (1.0 - s_g));
            let est_r = max(p.x, est_g0 * s_r + p.x * (1.0 - s_r));
            let est_b = max(p.z, est_g0 * s_b + p.z * (1.0 - s_b));
            let est_g = est_g0;
            let rec_peak = max(max(est_r, max(est_g, est_b)), peak);
            let rec_min = max(min(est_r, min(est_g, est_b)), 0.0);
            let min_clip = min(s_r, min(s_g, s_b));
            let mid_clip = clamp(s_r + s_g + s_b - min_clip - conf, 0.0, 1.0);
            let w_all = clamp(min_clip * min_clip, 0.0, 1.0);
            let nt_min = clamp((rec_min - 0.35) / 0.30, 0.0, 1.0);
            let w_mid = clamp(0.55 * mid_clip * mid_clip * (nt_min * nt_min * (3.0 - 2.0 * nt_min)), 0.0, 0.55);
            let neutral_cap = min(rec_peak, rec_min * 1.22);
            let est_v = vec3<f32>(est_r, est_g, est_b);
            let rec = max(
                mix(est_v, vec3<f32>(rec_peak), w_all),
                est_v + max(vec3<f32>(neutral_cap) - est_v, vec3<f32>(0.0)) * (w_mid * vec3<f32>(s_r, s_g, s_b)),
            );
            p = mix(p, rec, conf);
            let sg_t = clamp((s_g - 0.15) / 0.50, 0.0, 1.0);
            let hi_t = clamp((p.y - 0.55) / 0.30, 0.0, 1.0);
            let w_hi_g = (sg_t * sg_t * (3.0 - 2.0 * sg_t)) * (hi_t * hi_t * (3.0 - 2.0 * hi_t));
            if (w_hi_g > 1e-4) {
                let rb_min = min(p.x, p.z);
                if (rb_min > p.y) {
                    p.y = p.y + (rb_min - p.y) * (w_hi_g * 0.85);
                }
            }
            mono_aux = MONO_AUX_INVALID;
        }
    }

    out_rgba16f[oy_l * tile_w + ox_l] = pack_rgba(p, mono_aux);
}
