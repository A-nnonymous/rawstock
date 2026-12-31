// Pass 1 (Mono Pro f32 variant — v1.9.0 3-WG/SP WGSM <= 10,922 B):
// Full 4-direction LPF-guided Ratio-Corrected Demosaicing (RCD) + Global-Rim Inpaint Opposed + Mono HF Residual.
// Supports RAW10(0), RAW12(1), RAW16(2), pre-merged HDR linear f32 Bayer(3), and planar f16 burst(4).
// Outputs packed RGBA16F (`vec2<u32>`, 8 B/px) HPM stripe (2x less DDR/HPM traffic, fits Adreno 840 18 MB HPM).
// Storage bindings: 4 (<= 8). Shared memory: 10,340 bytes (<= 10,922 bytes -> 3 WGs/SP, 768 threads/SP on Adreno 840).

struct Pass1Params {
    width: u32,
    height: u32,
    row_stride: u32,     // bytes for RAW10/12/16, u32 elements for HDR f32(3) / planar f16(4)
    raw_format: u32,     // 0=RAW10, 1=RAW12, 2=RAW16, 3=HDR_F32_LINEAR, 4=PLANAR_F16_BURST
    cfa_pattern: u32,    // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    lsc_rows: u32,
    lsc_cols: u32,
    stripe_y: u32,
    stripe_h: u32,
    highlight_rec: u32,
    has_sat_mask: u32,
    has_global_rim: u32,
    black_level: vec4<f32>,
    white_level: vec4<f32>,
    ceiling: vec4<f32>,
    wb_gains: vec4<f32>, // .xyz = [R, G, B], .w = 1.0 if downstream chroma denoise active (direct_iso)
    global_rim: vec4<f32>, // .xy = [global_rg, global_bg], .zw = [noise_s, noise_o]
    rim_grid: array<vec4<f32>, 24>,
    noise_s_phase: vec4<f32>, // per-CFA-phase shot noise / eff_n
    noise_o_phase: vec4<f32>, // per-CFA-phase read noise / eff_n
    cam_lum: vec4<f32>,       // .xyz = sensor-space camera RGB luminance weights
};

@group(0) @binding(0) var<uniform> params: Pass1Params;
@group(0) @binding(1) var<storage, read> raw_packed: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<f32>;
@group(0) @binding(3) var<storage, read> sat_override: array<u32>;
@group(0) @binding(4) var<storage, read_write> rgb_out: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> row_bias: array<f32>;

// Tile sizes for 16x16 core (lpf_tile eliminated via dead-buffer aliasing!):
// raw_tile:  30x30 f32 (900 * 4 = 3600 B)
// sat_tile:  26x28 packed 4x f16 per vec2<u32> (182 * 8 = 1456 B, QGLC-safe vec2<u32>)
// grn_tile:  22x22 f32 (484 * 4 = 1936 B) — aliased for Stage 1a-bis (338 Green) & Stage 3c/4 sat_3x3 (400)
// rgb_tile:  20x20 vec2<u32> (400 * 8 = 3200 B) — aliased for Stage 1a (338 pairs) & Stage 1b/2 LPF (288 pairs)
// any_sat_wg: 4 B, lsc_knots: 9 * 16 = 144 B
// Total WGSM = 3600 + 1456 + 1936 + 3200 + 4 + 144 = 10,340 B (<= 10,922 B -> 3 WGs/SP!)
var<workgroup> raw_tile: array<f32, 900>;
var<workgroup> sat_tile: array<vec2<u32>, 182>;
var<workgroup> grn_tile: array<f32, 484>;
var<workgroup> rgb_tile: array<vec2<u32>, 400>;
var<workgroup> any_sat_wg: atomic<u32>;
var<workgroup> lsc_knots: array<vec4<f32>, 9>;

fn load_sat_xy(lx: u32, ly: u32) -> f32 {
    let pk = sat_tile[ly * 7u + (lx >> 2u)];
    let v = unpack2x16float(select(pk.x, pk.y, (lx & 2u) != 0u));
    return select(v.x, v.y, (lx & 1u) != 0u);
}

fn load_sat(idx: u32) -> f32 {
    return load_sat_xy(idx % 26u, idx / 26u);
}

fn load_lpf(idx: u32) -> f32 {
    let pk = rgb_tile[idx >> 1u];
    return bitcast<f32>(select(pk.x, pk.y, (idx & 1u) != 0u));
}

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

fn mirror_coord(i: i32, limit: i32) -> u32 {
    if (limit <= 1) { return 0u; }
    var v = i;
    if (v < 0) { v = -v; }
    if (v >= limit) { v = 2 * (limit - 1) - v; }
    return u32(clamp(v, 0, limit - 1));
}

fn cfa_color(x: u32, y: u32) -> u32 {
    let phase = ((y & 1u) << 1u) | (x & 1u);
    let cfa_lut = (0x16496194u >> (params.cfa_pattern << 3u)) & 0xFFu;
    return (cfa_lut >> (phase << 1u)) & 3u;
}

fn load_u8(byte_idx: u32) -> u32 {
    let word = raw_packed[byte_idx >> 2u];
    return (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn load_sat_override(idx: u32) -> f32 {
    let word = sat_override[idx >> 2u];
    return f32((word >> ((idx & 3u) * 8u)) & 0xFFu) * (1.0 / 255.0);
}

fn safe_lin(v: f32) -> f32 {
    return select(0.0, clamp(v, -1.0, 65000.0), v == v);
}

fn unpack_pixel(x: u32, y: u32) -> f32 {
    if (params.raw_format == 3u) {
        let ly = y - (params.has_sat_mask >> 8u);
        return bitcast<f32>(raw_packed[ly * params.row_stride + x]);
    }
    if (params.raw_format == 4u) {
        let hh = (params.height + 1u) >> 1u;
        let phase = ((y & 1u) << 1u) | (x & 1u);
        let bx = x >> 1u;
        let by = y >> 1u;
        let word_idx = (phase * hh + by) * params.row_stride + (bx >> 1u);
        let v = unpack2x16float(raw_packed[word_idx]);
        return select(v.x, v.y, (bx & 1u) != 0u);
    }
    let row_base = y * params.row_stride;
    if (params.raw_format == 0u) {
        let g = x >> 2u;
        let rem = x & 3u;
        let b = row_base + g * 5u;
        let msb = load_u8(b + rem);
        let full_px = params.width & ~3u;
        let lsb_off = select(params.width - full_px, 4u, x < full_px);
        let lsb = load_u8(b + lsb_off);
        return f32((msb << 2u) | ((lsb >> (rem * 2u)) & 3u));
    } else if (params.raw_format == 1u) {
        let g = x >> 1u;
        let rem = x & 1u;
        let b = row_base + g * 3u;
        let msb = load_u8(b + rem);
        let full_px = params.width & ~1u;
        let lsb_off = select(1u, 2u, x < full_px);
        let lsb = load_u8(b + lsb_off);
        return f32((msb << 4u) | ((lsb >> (rem * 4u)) & 0xFu));
    } else {
        let b = row_base + x * 2u;
        if ((b & 1u) == 0u) {
            let w = raw_packed[b >> 2u];
            return f32((w >> ((b & 2u) * 8u)) & 0xFFFFu);
        }
        return f32(load_u8(b) | (load_u8(b + 1u) << 8u));
    }
}

fn sample_lsc(phase: u32, x: u32, y: u32) -> f32 {
    let rows = params.lsc_rows;
    let cols = params.lsc_cols;
    if (rows == 0u || cols == 0u) { return 1.0; }
    if (rows == 1u && cols == 1u) { return lsc_grid[phase]; }
    let sx = f32(cols - 1u) / f32(max(params.width, 2u) - 1u);
    let sy = f32(rows - 1u) / f32(max(params.height, 2u) - 1u);
    let gx = clamp(f32(x) * sx, 0.0, f32(cols - 1u));
    let gy = clamp(f32(y) * sy, 0.0, f32(rows - 1u));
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

fn sample_lsc_wg(phase: u32, x: u32, y: u32, use_cache: bool, gx_lo: u32, gy_lo: u32, sx: f32, sy: f32) -> f32 {
    if (!use_cache) {
        return sample_lsc(phase, x, y);
    }
    let cols = params.lsc_cols;
    let rows = params.lsc_rows;
    let gx = clamp(f32(x) * sx, 0.0, f32(cols - 1u));
    let gy = clamp(f32(y) * sy, 0.0, f32(rows - 1u));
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
    let g00 = lsc_knots[ly0 + lx0][phase];
    let g10 = lsc_knots[ly0 + lx1][phase];
    let g01 = lsc_knots[ly1 + lx0][phase];
    let g11 = lsc_knots[ly1 + lx1][phase];
    return mix(mix(g00, g10, fx), mix(g01, g11, fx), fy);
}

fn phase_vec(v: vec4<f32>, phase: u32) -> f32 {
    if (phase == 0u) { return v.x; }
    if (phase == 1u) { return v.y; }
    if (phase == 2u) { return v.z; }
    return v.w;
}

fn wb_gain(c: u32) -> f32 {
    if (c == 0u) { return params.wb_gains.x; }
    if (c == 1u) { return params.wb_gains.y; }
    return params.wb_gains.z;
}

fn second_hi_lo_4(a: f32, b: f32, c: f32, d: f32) -> vec2<f32> {
    let ca_hi = max(a, b);
    let ca_lo = min(a, b);
    let cb_hi = max(c, d);
    let cb_lo = min(c, d);
    let hi_min = min(ca_hi, cb_hi);
    let lo_max = max(ca_lo, cb_lo);
    return vec2<f32>(max(hi_min, lo_max), min(hi_min, lo_max));
}

fn eval_dynamic_hot_pixel(
    rx: u32,
    ry: u32,
    core_x0: i32,
    core_y0: i32,
    wi: i32,
    hi: i32,
    ns_hp: f32,
    no_hp: f32,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> f32 {
    let sx = mirror_coord(core_x0 + i32(rx) - 7, wi);
    let sy = mirror_coord(core_y0 + i32(ry) - 7, hi);
    let col = cfa_color(sx, sy);
    let p0 = raw_tile[ry * 30u + rx];
    var n0: f32; var n1: f32; var n2: f32; var n3: f32;
    var n4: f32; var n5: f32; var n6: f32; var n7: f32;
    if (col == 1u) {
        n0 = raw_tile[(ry - 1u) * 30u + rx - 1u];
        n1 = raw_tile[(ry - 1u) * 30u + rx + 1u];
        n2 = raw_tile[(ry + 1u) * 30u + rx - 1u];
        n3 = raw_tile[(ry + 1u) * 30u + rx + 1u];
        n4 = raw_tile[ry * 30u + rx - 2u];
        n5 = raw_tile[ry * 30u + rx + 2u];
        n6 = raw_tile[(ry - 2u) * 30u + rx];
        n7 = raw_tile[(ry + 2u) * 30u + rx];
    } else {
        n0 = raw_tile[ry * 30u + rx - 2u];
        n1 = raw_tile[ry * 30u + rx + 2u];
        n2 = raw_tile[(ry - 2u) * 30u + rx];
        n3 = raw_tile[(ry + 2u) * 30u + rx];
        n4 = raw_tile[(ry - 2u) * 30u + rx - 2u];
        n5 = raw_tile[(ry - 2u) * 30u + rx + 2u];
        n6 = raw_tile[(ry + 2u) * 30u + rx - 2u];
        n7 = raw_tile[(ry + 2u) * 30u + rx + 2u];
    }
    var m1 = max(n0, n1);
    var m2 = min(n0, n1);
    var lo1 = m2;
    var lo2 = m1;
    let sum = n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7;
    m2 = max(m2, min(m1, n2)); m1 = max(m1, n2); lo2 = min(lo2, max(lo1, n2)); lo1 = min(lo1, n2);
    m2 = max(m2, min(m1, n3)); m1 = max(m1, n3); lo2 = min(lo2, max(lo1, n3)); lo1 = min(lo1, n3);
    m2 = max(m2, min(m1, n4)); m1 = max(m1, n4); lo2 = min(lo2, max(lo1, n4)); lo1 = min(lo1, n4);
    m2 = max(m2, min(m1, n5)); m1 = max(m1, n5); lo2 = min(lo2, max(lo1, n5)); lo1 = min(lo1, n5);
    m2 = max(m2, min(m1, n6)); m1 = max(m1, n6); lo2 = min(lo2, max(lo1, n6)); lo1 = min(lo1, n6);
    m2 = max(m2, min(m1, n7)); m1 = max(m1, n7); lo2 = min(lo2, max(lo1, n7)); lo1 = min(lo1, n7);
    let med4 = (sum - m1 - m2 - lo1 - lo2) * 0.25;
    if (!(med4 == med4) || !(p0 == p0)) {
        return p0;
    }
    let bg = max(med4, 0.0);
    let wb0 = max(wb_gain(col), 1e-4);
    let lsc_g = max(sample_lsc_wg(((sy & 1u) << 1u) | (sx & 1u), sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
    let g_eff = wb0 * lsc_g;
    let sigma2 = max(ns_hp * bg * g_eff + no_hp * g_eff * g_eff, 1e-8);
    let d_hot1 = p0 - max(m1, 0.0) * 1.45;
    let d_hot2 = p0 - max(m2, 0.0) * 1.65;
    let is_hot_cand = (d_hot1 > 0.0 && d_hot1 * d_hot1 > 23.04 * sigma2)
                   || (d_hot2 > 0.0 && d_hot2 * d_hot2 > 30.25 * sigma2);
    if (is_hot_cand) {
        let sigma = sqrt(sigma2);
        let wb_min = max(min(params.wb_gains.x, min(params.wb_gains.y, params.wb_gains.z)), 1e-4);
        let wb_ratio = wb_min / wb0;
        let c0 = raw_tile[ry * 30u + rx - 1u];
        let c1 = raw_tile[ry * 30u + rx + 1u];
        let c2 = raw_tile[(ry - 1u) * 30u + rx];
        let c3 = raw_tile[(ry + 1u) * 30u + rx];
        let cross_wb = second_hi_lo_4(c0, c1, c2, c3);
        let in_hl = second_hi_lo_4(n0, n1, n2, n3);
        let out_hl = second_hi_lo_4(n4, n5, n6, n7);
        let p0_cap = min(p0, max(bg, lsc_g * wb_min));
        let optical_support = ((cross_wb.x > (bg + 0.30 * max(p0_cap - bg, 0.0)))
                            && (cross_wb.x > (bg + 2.0 * sigma * wb_ratio)))
                           || (in_hl.y > (max(out_hl.x, 0.0) * 1.35 + 3.5 * sigma));
        if (!optical_support) {
            return med4;
        }
        return p0;
    }
    let d_cold = lo1 - p0;
    if (lo1 > 0.0 && lo1 * lo1 > 42.25 * sigma2 && p0 < lo1 * 0.35 && d_cold > 0.0 && d_cold * d_cold > 30.25 * sigma2) {
        let sigma = sqrt(sigma2);
        let c0 = raw_tile[ry * 30u + rx - 1u];
        let c1 = raw_tile[ry * 30u + rx + 1u];
        let c2 = raw_tile[(ry - 1u) * 30u + rx];
        let c3 = raw_tile[(ry + 1u) * 30u + rx];
        let cross_lo1_wb = min(min(c0, c1), min(c2, c3));
        let dark_support = cross_lo1_wb < min(bg - 0.50 * max(bg - p0, 0.0), bg - 3.0 * sigma);
        if (!dark_support) {
            return med4;
        }
    }
    return p0;
}

fn eval_gr_gb_equilibrate_green(
    rx: u32,
    ry: u32,
    p_idx: u32,
    sx: u32,
    sy: u32,
    ns_hp: f32,
    no_hp: f32,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> f32 {
    let p0 = raw_tile[ry * 30u + rx];
    if (load_sat(p_idx) > 0.05) {
        return p0;
    }
    let s0 = raw_tile[ry * 30u + rx - 2u];
    let s1 = raw_tile[ry * 30u + rx + 2u];
    let s2 = raw_tile[(ry - 2u) * 30u + rx];
    let s3 = raw_tile[(ry + 2u) * 30u + rx];
    let o0 = raw_tile[(ry - 1u) * 30u + rx - 1u];
    let o1 = raw_tile[(ry - 1u) * 30u + rx + 1u];
    let o2 = raw_tile[(ry + 1u) * 30u + rx - 1u];
    let o3 = raw_tile[(ry + 1u) * 30u + rx + 1u];

    let g_same = 0.25 * (s0 + s1 + s2 + s3);
    let g_opp = 0.25 * (o0 + o1 + o2 + o3);
    let sum_g = max(g_same + g_opp, 1e-4);
    let d_gb = g_opp - g_same;
    let rel = abs(d_gb) / sum_g;
    if (rel >= 0.10) {
        return p0;
    }
    let t_rel = clamp((0.10 - rel) / 0.06, 0.0, 1.0);
    let g_rel = t_rel * t_rel * (3.0 - 2.0 * t_rel);

    let min_s = min(p0, min(min(s0, s1), min(s2, s3)));
    let max_s = max(p0, max(max(s0, s1), max(s2, s3)));
    let min_o = min(min(o0, o1), min(o2, o3));
    let max_o = max(max(o0, o1), max(o2, o3));
    let spread = max(max_s - min_s, max_o - min_o);

    let lsc_g = max(sample_lsc_wg(((sy & 1u) << 1u) | (sx & 1u), sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
    let g_mid = max(0.5 * sum_g, 0.0);
    let sigma = sqrt(max(ns_hp * g_mid * lsc_g + no_hp * lsc_g * lsc_g, 1e-10));
    let denom = max(0.18 * sum_g + 4.0 * sigma, 1e-4);
    let r_sp = spread / denom;
    let w_flat = g_rel * exp(-(r_sp * r_sp));
    let max_delta = 0.06 * g_mid;
    let delta = clamp(0.5 * d_gb * w_flat, -max_delta, max_delta);
    return p0 + delta;
}

fn eval_gr_gb_equilibrate(
    rx: u32,
    ry: u32,
    p_idx: u32,
    core_x0: i32,
    core_y0: i32,
    wi: i32,
    hi: i32,
    ns_hp: f32,
    no_hp: f32,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> f32 {
    let sx = mirror_coord(core_x0 + i32(rx) - 7, wi);
    let sy = mirror_coord(core_y0 + i32(ry) - 7, hi);
    if (cfa_color(sx, sy) != 1u) {
        return raw_tile[ry * 30u + rx];
    }
    return eval_gr_gb_equilibrate_green(rx, ry, p_idx, sx, sy, ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
}

fn eval_stage2_rb_green(
    gx: u32,
    gy: u32,
    sx: u32,
    sy: u32,
    col: u32,
    ns: f32,
    no: f32,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> f32 {
    let rx = gx + 4u;
    let ry = gy + 4u;
    let lx = gx + 1u;
    let ly = gy + 1u;
    let eps = 1e-5;
    let p0 = raw_tile[ry * 30u + rx];
    let l0_raw = load_lpf(ly * 24u + lx);
    let l0 = max(l0_raw, eps);
    let lsc_g = max(sample_lsc_wg(((sy & 1u) << 1u) | (sx & 1u), sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
    let g_eff = max(select(params.wb_gains.z, params.wb_gains.x, col == 0u), 1e-4) * lsc_g;
    let dir_eps = eps + (ns * l0 * g_eff + no * g_eff * g_eff) * 2.5;
    let gx_m1 = raw_tile[ry * 30u + rx - 1u];
    let gx_p1 = raw_tile[ry * 30u + rx + 1u];
    let gy_m1 = raw_tile[(ry - 1u) * 30u + rx];
    let gy_p1 = raw_tile[(ry + 1u) * 30u + rx];
    let px_m2 = raw_tile[ry * 30u + rx - 2u];
    let px_p2 = raw_tile[ry * 30u + rx + 2u];
    let py_m2 = raw_tile[(ry - 2u) * 30u + rx];
    let py_p2 = raw_tile[(ry + 2u) * 30u + rx];

    let lh_avg = load_lpf(ly * 24u + lx - 1u) + load_lpf(ly * 24u + lx + 1u);
    let lv_avg = load_lpf((ly - 1u) * 24u + lx) + load_lpf((ly + 1u) * 24u + lx);
    let rh = clamp((2.0 * l0_raw + eps) / (lh_avg + eps), 0.5, 2.0);
    let rv = clamp((2.0 * l0_raw + eps) / (lv_avg + eps), 0.5, 2.0);
    let l0_s = max(l0, 1e-4);
    let p0_s = max(p0, 1e-4);
    let hi_v = max(p0_s, l0_s);
    let lo_v = min(p0_s, l0_s);
    let hp_damp = lo_v / max(1.5 * hi_v - 1.7 * lo_v, lo_v);

    let lp_h = (px_m2 + px_p2 + 2.0 * p0) * 0.25;
    let lp_v = (py_m2 + py_p2 + 2.0 * p0) * 0.25;
    let gh_est = 0.5 * (gx_m1 + gx_p1) * rh + 0.5 * hp_damp * (p0 - lp_h);
    let gv_est = 0.5 * (gy_m1 + gy_p1) * rv + 0.5 * hp_damp * (p0 - lp_v);

    let dh = abs(px_m2 - 2.0 * p0 + px_p2)
        + abs(gx_m1 - gx_p1)
        + 0.5 * (abs(raw_tile[(ry - 1u) * 30u + rx - 2u] - 2.0 * gy_m1 + raw_tile[(ry - 1u) * 30u + rx + 2u])
               + abs(raw_tile[(ry + 1u) * 30u + rx - 2u] - 2.0 * gy_p1 + raw_tile[(ry + 1u) * 30u + rx + 2u]))
        + 0.5 * (abs(raw_tile[(ry - 1u) * 30u + rx - 1u] - raw_tile[(ry - 1u) * 30u + rx + 1u])
               + abs(raw_tile[(ry + 1u) * 30u + rx - 1u] - raw_tile[(ry + 1u) * 30u + rx + 1u]));
    let dv = abs(py_m2 - 2.0 * p0 + py_p2)
        + abs(gy_m1 - gy_p1)
        + 0.5 * (abs(raw_tile[(ry - 2u) * 30u + rx - 1u] - 2.0 * gx_m1 + raw_tile[(ry + 2u) * 30u + rx - 1u])
               + abs(raw_tile[(ry - 2u) * 30u + rx + 1u] - 2.0 * gx_p1 + raw_tile[(ry + 2u) * 30u + rx + 1u]))
        + 0.5 * (abs(raw_tile[(ry - 1u) * 30u + rx - 1u] - raw_tile[(ry + 1u) * 30u + rx - 1u])
               + abs(raw_tile[(ry - 1u) * 30u + rx + 1u] - raw_tile[(ry + 1u) * 30u + rx + 1u]));

    let vh = dir_eps + dh * dh;
    let vv = dir_eps + dv * dv;
    let wh = vv / (vh + vv);
    let wv = 1.0 - wh;
    let g_rcd = wh * gh_est + wv * gv_est;
    if (ns > 0.0 || no > 0.0) {
        let sigma2 = ns * l0 * g_eff + no * g_eff * g_eff;
        let t_lo = 35.0 * sigma2;
        let t_hi = 220.0 * sigma2;
        let e_edge = 0.5 * (dh * dh + dv * dv);
        let u_edge = clamp((e_edge - t_lo) / max(t_hi - t_lo, 1e-12), 0.0, 1.0);
        let alpha_edge = u_edge * u_edge * (3.0 - 2.0 * u_edge);
        let r_iso = select(clamp((4.0 * l0_raw + eps) / (lh_avg + lv_avg + eps), 0.5, 2.0), 1.0, params.wb_gains.w > 0.5);
        let g_iso = 0.25 * (gx_m1 + gx_p1 + gy_m1 + gy_p1) * r_iso;
        return g_iso + (g_rcd - g_iso) * alpha_edge;
    }
    return max(g_rcd, 0.0);
}

fn eval_stage3_green_rgb(
    tx: u32,
    ty: u32,
    sx: u32,
    sy: u32,
    ns_c: f32,
    no_c: f32,
    has_noise_c: bool,
    direct_iso_c: bool,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> vec3<f32> {
    let gx = tx + 1u;
    let gy = ty + 1u;
    let rx = tx + 5u;
    let ry = ty + 5u;
    let g = grn_tile[gy * 22u + gx];
    let eps = 1e-5;
    let ch_x = cfa_color(sx ^ 1u, sy);
    let gl = grn_tile[gy * 22u + gx - 1u];
    let gr = grn_tile[gy * 22u + gx + 1u];
    let gu = grn_tile[(gy - 1u) * 22u + gx];
    let gd = grn_tile[(gy + 1u) * 22u + gx];
    let rl = raw_tile[ry * 30u + rx - 1u];
    let rr = raw_tile[ry * 30u + rx + 1u];
    let ru = raw_tile[(ry - 1u) * 30u + rx];
    let rd = raw_tile[(ry + 1u) * 30u + rx];
    let l_diff = rl - gl;
    let r_diff = rr - gr;
    let u_diff = ru - gu;
    let d_diff = rd - gd;
    var sig2_g = 0.0;
    if (has_noise_c) {
        let g_s = max(g, eps);
        let lsc_c = max(sample_lsc_wg(((sy & 1u) << 1u) | (sx & 1u), sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
        sig2_g = ns_c * g_s * lsc_c + no_c * lsc_c * lsc_c;
    }
    let floor_g = select(1e-7, max(2.0 * sig2_g, 1e-7), has_noise_c);
    let dl = abs(gl - g) + eps;
    let dr = abs(gr - g) + eps;
    let du = abs(gu - g) + eps;
    let dd = abs(gd - g) + eps;
    let dl2 = dl * dl + floor_g;
    let dr2 = dr * dr + floor_g;
    let du2 = du * du + floor_g;
    let dd2 = dd * dd + floor_g;
    var ch = g + (dr2 * l_diff + dl2 * r_diff) / (dl2 + dr2);
    var cv = g + (dd2 * u_diff + du2 * d_diff) / (du2 + dd2);
    if (has_noise_c) {
        let dgl = gl - g;
        let dgr = gr - g;
        let dgu = gu - g;
        let dgd = gd - g;
        let eh = dgl * dgl + dgr * dgr;
        let ev = dgu * dgu + dgd * dgd;
        let uh = clamp((eh - 10.0 * sig2_g) / max(40.0 * sig2_g, 1e-12), 0.0, 1.0);
        let uv = clamp((ev - 10.0 * sig2_g) / max(40.0 * sig2_g, 1e-12), 0.0, 1.0);
        let ah = uh * uh * (3.0 - 2.0 * uh);
        let av = uv * uv * (3.0 - 2.0 * uv);
        let ch_iso = select(g + 0.5 * (l_diff + r_diff), 0.5 * (rl + rr), direct_iso_c);
        let cv_iso = select(g + 0.5 * (u_diff + d_diff), 0.5 * (ru + rd), direct_iso_c);
        ch = ch_iso + (ch - ch_iso) * ah;
        cv = cv_iso + (cv - cv_iso) * av;
    } else {
        ch = max(ch, 0.0);
        cv = max(cv, 0.0);
    }
    if (ch_x == 0u) { return vec3<f32>(ch, g, cv); }
    return vec3<f32>(cv, g, ch);
}

fn eval_stage3_rb_rgb(
    tx: u32,
    ty: u32,
    sx: u32,
    sy: u32,
    col: u32,
    ns_c: f32,
    no_c: f32,
    has_noise_c: bool,
    direct_iso_c: bool,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> vec3<f32> {
    let gx = tx + 1u;
    let gy = ty + 1u;
    let rx = tx + 5u;
    let ry = ty + 5u;
    let g = grn_tile[gy * 22u + gx];
    let eps = 1e-5;
    let gnw = grn_tile[(gy - 1u) * 22u + gx - 1u];
    let gne = grn_tile[(gy - 1u) * 22u + gx + 1u];
    let gsw = grn_tile[(gy + 1u) * 22u + gx - 1u];
    let gse = grn_tile[(gy + 1u) * 22u + gx + 1u];
    let rnw = raw_tile[(ry - 1u) * 30u + rx - 1u];
    let rne = raw_tile[(ry - 1u) * 30u + rx + 1u];
    let rsw = raw_tile[(ry + 1u) * 30u + rx - 1u];
    let rse = raw_tile[(ry + 1u) * 30u + rx + 1u];
    let nw = rnw - gnw;
    let ne = rne - gne;
    let sw = rsw - gsw;
    let se = rse - gse;
    let dp = abs(nw - se) + 0.5 * abs(gnw - 2.0 * g + gse);
    let dq = abs(ne - sw) + 0.5 * abs(gne - 2.0 * g + gsw);
    let vp = eps + dp * dp;
    let vq = eps + dq * dq;
    let wp = vq / (vp + vq);
    let wq = 1.0 - wp;
    var opp = g + wp * 0.5 * (nw + se) + wq * 0.5 * (ne + sw);
    if (has_noise_c) {
        let lsc_c = max(sample_lsc_wg(((sy & 1u) << 1u) | (sx & 1u), sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
        let opp_eff = max(select(params.wb_gains.x, params.wb_gains.z, col == 0u), 1e-4) * lsc_c;
        let sig2_opp = ns_c * max(g, eps) * opp_eff + no_c * opp_eff * opp_eff;
        let e_diag = 0.5 * (dp * dp + dq * dq);
        let ud = clamp((e_diag - 10.0 * sig2_opp) / max(50.0 * sig2_opp, 1e-12), 0.0, 1.0);
        let ad = ud * ud * (3.0 - 2.0 * ud);
        let opp_iso = select(g + 0.25 * (nw + se + ne + sw), 0.25 * (rnw + rne + rsw + rse), direct_iso_c);
        opp = opp_iso + (opp - opp_iso) * ad;
    } else {
        opp = max(opp, 0.0);
    }
    let own = raw_tile[ry * 30u + rx];
    if (col == 0u) { return vec3<f32>(own, g, opp); }
    return vec3<f32>(opp, g, own);
}

fn load_raw_and_sat(
    sx: u32,
    sy: u32,
    in_sat: bool,
    inv_wl_bl: vec4<f32>,
    inv_ceil_bl: vec4<f32>,
    use_lsc_cache: bool,
    gx_lo: u32,
    gy_lo: u32,
    lsc_sx: f32,
    lsc_sy: f32,
) -> vec2<f32> {
    let phase = ((sy & 1u) << 1u) | (sx & 1u);
    let lsc = sample_lsc_wg(phase, sx, sy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
    let col = cfa_color(sx, sy);
    var sm = 0.0;
    if (params.raw_format == 3u || params.raw_format == 4u) {
        var lin = safe_lin(unpack_pixel(sx, sy));
        if (in_sat) {
            if ((params.has_sat_mask & 4u) != 0u) {
                sm = 0.0;
            } else if ((params.has_sat_mask & 1u) != 0u) {
                let ly = sy - (params.has_sat_mask >> 8u);
                sm = load_sat_override(ly * params.width + sx);
            } else {
                let st = clamp((lin - 0.965) * 33.333333, 0.0, 1.0);
                sm = st * st * (3.0 - 2.0 * st);
            }
        }
        if ((params.has_sat_mask & 8u) != 0u && lin < 0.14) {
            let rb = row_bias[sy * 2u + (sx & 1u)];
            if (rb != 0.0) {
                let rt = clamp((lin - 0.04) * 10.0, 0.0, 1.0);
                lin = lin - (1.0 - rt * rt * (3.0 - 2.0 * rt)) * rb;
            }
        }
        return vec2<f32>(lin * lsc * wb_gain(col), sm);
    }
    let bl = phase_vec(params.black_level, phase);
    let dn = unpack_pixel(sx, sy);
    if (in_sat) {
        let norm_c = (dn - bl) * phase_vec(inv_ceil_bl, phase);
        let st = clamp((norm_c - 0.965) * 33.333333, 0.0, 1.0);
        sm = st * st * (3.0 - 2.0 * st);
    }
    var lin = (dn - bl) * phase_vec(inv_wl_bl, phase);
    if ((params.has_sat_mask & 8u) != 0u && lin < 0.14) {
        let rb = row_bias[sy * 2u + (sx & 1u)];
        if (rb != 0.0) {
            let rt = clamp((lin - 0.04) * 10.0, 0.0, 1.0);
            lin = lin - (1.0 - rt * rt * (3.0 - 2.0 * rt)) * rb;
        }
    }
    return vec2<f32>(lin * lsc * wb_gain(col), sm);
}

fn eval_lpf_at(idx: u32) -> f32 {
    let rx = (idx % 24u) + 3u;
    let ry = (idx / 24u) + 3u;
    let p0 = raw_tile[ry * 30u + rx];
    let card = raw_tile[ry * 30u + rx - 1u] + raw_tile[ry * 30u + rx + 1u]
             + raw_tile[(ry - 1u) * 30u + rx] + raw_tile[(ry + 1u) * 30u + rx];
    let diag = raw_tile[(ry - 1u) * 30u + rx - 1u] + raw_tile[(ry - 1u) * 30u + rx + 1u]
             + raw_tile[(ry + 1u) * 30u + rx - 1u] + raw_tile[(ry + 1u) * 30u + rx + 1u];
    return max(0.25 * p0 + 0.125 * card + 0.0625 * diag, 0.0);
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

const MONO_AUX_INVALID: f32 = -2.0;
const MONO_DELTA_EV_CLAMP: f32 = 0.26;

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
    let wi = i32(params.width);
    let hi = i32(params.height);
    let core_x0 = i32(wg.x * 16u);
    let core_y0 = i32(params.stripe_y + wg.y * 16u);

    // Stage 1: Cooperative load of 30x30 raw (450 horizontal pairs -> race-free packed 2x16f sat_tile!)
    // + bit-exact <=3x3 WGSM LSC knot cache.
    let lsc_rows = params.lsc_rows;
    let lsc_cols = params.lsc_cols;
    let lsc_sx = f32(max(lsc_cols, 1u) - 1u) / f32(max(params.width, 2u) - 1u);
    let lsc_sy = f32(max(lsc_rows, 1u) - 1u) / f32(max(params.height, 2u) - 1u);
    let x_min_i = max(min(core_x0 - 7, 2 * (wi - 1) - (core_x0 + 22)), 0);
    let x_max_i = min(max(core_x0 + 22, 7 - core_x0), wi - 1);
    let y_min_i = max(min(core_y0 - 7, 2 * (hi - 1) - (core_y0 + 22)), 0);
    let y_max_i = min(max(core_y0 + 22, 7 - core_y0), hi - 1);
    let gx_lo = select(0u, u32(floor(clamp(f32(x_min_i) * lsc_sx, 0.0, f32(lsc_cols - 1u)))), lsc_cols >= 2u);
    let gx_hi = select(0u, min(u32(floor(clamp(f32(x_max_i) * lsc_sx, 0.0, f32(lsc_cols - 1u)))) + 1u, lsc_cols - 1u), lsc_cols >= 2u);
    let gy_lo = select(0u, u32(floor(clamp(f32(y_min_i) * lsc_sy, 0.0, f32(lsc_rows - 1u)))), lsc_rows >= 2u);
    let gy_hi = select(0u, min(u32(floor(clamp(f32(y_max_i) * lsc_sy, 0.0, f32(lsc_rows - 1u)))) + 1u, lsc_rows - 1u), lsc_rows >= 2u);
    let use_lsc_cache = (lsc_rows >= 2u && lsc_cols >= 2u && (gx_hi - gx_lo) <= 2u && (gy_hi - gy_lo) <= 2u);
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
    workgroupBarrier();
    let inv_wl_bl = vec4<f32>(1.0) / max(params.white_level - params.black_level, vec4<f32>(1.0));
    let inv_ceil_bl = vec4<f32>(1.0) / max(params.ceiling - params.black_level, vec4<f32>(1.0));
    var local_any_sat = false;
    // 30 rows x 8 quads = 240 items (< 256 -> single iteration, 100% race-free vec2<u32> sat_tile writes!).
    // qx=0 -> tx=0..1 (no sat); qx=1..=6 -> tx=2+(qx-1)*4..+3 (4 sat -> whole vec2<u32>); qx=7 -> tx=26..29 (2 sat + 2 non-sat).
    if (lidx < 240u) {
        let qx = lidx & 7u;
        let ty = lidx >> 3u;
        let sy = mirror_coord(core_y0 + i32(ty) - 7, hi);
        let row_off = ty * 30u;
        let row_in_sat = (ty >= 2u && ty < 28u);
        if (qx == 0u) {
            let r0 = load_raw_and_sat(mirror_coord(core_x0 - 7, wi), sy, false, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r1 = load_raw_and_sat(mirror_coord(core_x0 - 6, wi), sy, false, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            raw_tile[row_off] = r0.x;
            raw_tile[row_off + 1u] = r1.x;
        } else if (qx < 7u) {
            let tx0 = 2u + (qx - 1u) * 4u;
            let r0 = load_raw_and_sat(mirror_coord(core_x0 + i32(tx0) - 7, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r1 = load_raw_and_sat(mirror_coord(core_x0 + i32(tx0) - 6, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r2 = load_raw_and_sat(mirror_coord(core_x0 + i32(tx0) - 5, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r3 = load_raw_and_sat(mirror_coord(core_x0 + i32(tx0) - 4, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            raw_tile[row_off + tx0] = r0.x;
            raw_tile[row_off + tx0 + 1u] = r1.x;
            raw_tile[row_off + tx0 + 2u] = r2.x;
            raw_tile[row_off + tx0 + 3u] = r3.x;
            if (row_in_sat) {
                sat_tile[(ty - 2u) * 7u + (qx - 1u)] = vec2<u32>(
                    pack2x16float(vec2<f32>(r0.y, r1.y)),
                    pack2x16float(vec2<f32>(r2.y, r3.y)),
                );
                if (max(max(r0.y, r1.y), max(r2.y, r3.y)) > 1e-4) { local_any_sat = true; }
            }
        } else {
            let r0 = load_raw_and_sat(mirror_coord(core_x0 + 19, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r1 = load_raw_and_sat(mirror_coord(core_x0 + 20, wi), sy, row_in_sat, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r2 = load_raw_and_sat(mirror_coord(core_x0 + 21, wi), sy, false, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let r3 = load_raw_and_sat(mirror_coord(core_x0 + 22, wi), sy, false, inv_wl_bl, inv_ceil_bl, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            raw_tile[row_off + 26u] = r0.x;
            raw_tile[row_off + 27u] = r1.x;
            raw_tile[row_off + 28u] = r2.x;
            raw_tile[row_off + 29u] = r3.x;
            if (row_in_sat) {
                sat_tile[(ty - 2u) * 7u + 6u] = vec2<u32>(
                    pack2x16float(vec2<f32>(r0.y, r1.y)),
                    0u,
                );
                if (max(r0.y, r1.y) > 1e-4) { local_any_sat = true; }
            }
        }
    }
    if (local_any_sat) {
        atomicOr(&any_sat_wg, 1u);
    }
    workgroupBarrier();

    // Stage 1a: Noise-calibrated dynamic Bayer hot/cold impulse suppressor (reuses dead rgb_tile[0..338]!).
    let ns_hp = max(params.global_rim.z, 0.0);
    let no_hp = max(params.global_rim.w, 0.0);
    if ((ns_hp > 0.0 || no_hp > 0.0) && (params.has_sat_mask & 2u) == 0u && params.width >= 5u && params.height >= 5u) {
        var p = lidx;
        while (p < 338u) {
            let i0 = p * 2u;
            let i1 = i0 + 1u;
            let c0 = eval_dynamic_hot_pixel((i0 % 26u) + 2u, (i0 / 26u) + 2u, core_x0, core_y0, wi, hi, ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            let c1 = eval_dynamic_hot_pixel((i1 % 26u) + 2u, (i1 / 26u) + 2u, core_x0, core_y0, wi, hi, ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
            rgb_tile[p] = vec2<u32>(bitcast<u32>(c0), bitcast<u32>(c1));
            p = p + 256u;
        }
        workgroupBarrier();
        if (lidx < 182u) {
            let ly = lidx / 7u;
            let q = lidx % 7u;
            let lx0 = q * 4u;
            let raw_row = (ly + 2u) * 30u + 2u + lx0;
            let p0_idx = (ly * 26u + lx0) >> 1u;
            let pk0 = rgb_tile[p0_idx];
            let c0 = bitcast<f32>(pk0.x);
            let c1 = bitcast<f32>(pk0.y);
            let chg0 = (c0 != raw_tile[raw_row]);
            let chg1 = (c1 != raw_tile[raw_row + 1u]);
            if (chg0) { raw_tile[raw_row] = c0; }
            if (chg1) { raw_tile[raw_row + 1u] = c1; }
            var chg2 = false;
            var chg3 = false;
            if (q < 6u) {
                let pk1 = rgb_tile[p0_idx + 1u];
                let c2 = bitcast<f32>(pk1.x);
                let c3 = bitcast<f32>(pk1.y);
                chg2 = (c2 != raw_tile[raw_row + 2u]);
                chg3 = (c3 != raw_tile[raw_row + 3u]);
                if (chg2) { raw_tile[raw_row + 2u] = c2; }
                if (chg3) { raw_tile[raw_row + 3u] = c3; }
            }
            if (chg0 || chg1 || chg2 || chg3) {
                var sp = sat_tile[lidx];
                if (chg0 || chg1) {
                    var lo = unpack2x16float(sp.x);
                    if (chg0) { lo.x = 0.0; }
                    if (chg1) { lo.y = 0.0; }
                    sp.x = pack2x16float(lo);
                }
                if (chg2 || chg3) {
                    var hi_s = unpack2x16float(sp.y);
                    if (chg2) { hi_s.x = 0.0; }
                    if (chg3) { hi_s.y = 0.0; }
                    sp.y = pack2x16float(hi_s);
                }
                sat_tile[lidx] = sp;
            }
        }
        workgroupBarrier();
    }

    // Stage 1a-bis: Local adaptive Gr/Gb green-channel equilibration on full 26x26 interior [2..=27]^2.
    // Interior tiles pack ONLY the 338 Green sites into dead grn_tile[0..338] (0% warp divergence, 2x less work!).
    if (params.width >= 5u && params.height >= 5u) {
        let no_mirror_26 = (core_x0 >= 5 && core_x0 + 20 < wi && core_y0 >= 5 && core_y0 + 20 < hi);
        if (no_mirror_26) {
            let sx_base26 = u32(core_x0 - 5);
            let sy_base26 = u32(core_y0 - 5);
            var gp = lidx;
            while (gp < 338u) {
                let ly = gp / 13u;
                let sy = sy_base26 + ly;
                let g_x0 = select(1u, 0u, cfa_color(sx_base26, sy) == 1u);
                let lx = (gp % 13u) * 2u + g_x0;
                grn_tile[gp] = eval_gr_gb_equilibrate_green(
                    lx + 2u, ly + 2u, ly * 26u + lx, sx_base26 + lx, sy,
                    ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
                );
                gp = gp + 256u;
            }
            workgroupBarrier();
            gp = lidx;
            while (gp < 338u) {
                let ly = gp / 13u;
                let sy = sy_base26 + ly;
                let g_x0 = select(1u, 0u, cfa_color(sx_base26, sy) == 1u);
                let lx = (gp % 13u) * 2u + g_x0;
                raw_tile[(ly + 2u) * 30u + (lx + 2u)] = grn_tile[gp];
                gp = gp + 256u;
            }
            workgroupBarrier();
        } else {
            var gp = lidx;
            while (gp < 338u) {
                let i0 = gp * 2u;
                let i1 = i0 + 1u;
                let v0 = eval_gr_gb_equilibrate((i0 % 26u) + 2u, (i0 / 26u) + 2u, i0, core_x0, core_y0, wi, hi, ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
                let v1 = eval_gr_gb_equilibrate((i1 % 26u) + 2u, (i1 / 26u) + 2u, i1, core_x0, core_y0, wi, hi, ns_hp, no_hp, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy);
                rgb_tile[gp] = vec2<u32>(bitcast<u32>(v0), bitcast<u32>(v1));
                gp = gp + 256u;
            }
            workgroupBarrier();
            gp = lidx;
            while (gp < 338u) {
                let packed = rgb_tile[gp];
                let i0 = gp * 2u;
                let i1 = i0 + 1u;
                raw_tile[((i0 / 26u) + 2u) * 30u + ((i0 % 26u) + 2u)] = bitcast<f32>(packed.x);
                raw_tile[((i1 / 26u) + 2u) * 30u + ((i1 % 26u) + 2u)] = bitcast<f32>(packed.y);
                gp = gp + 256u;
            }
            workgroupBarrier();
        }
    }

    // Stage 1b: Bayer-balanced 3x3 LPF on 24x24 tile stored into dead rgb_tile[0..288] (0 extra WGSM!).
    var lp = lidx;
    while (lp < 288u) {
        let v0 = eval_lpf_at(lp * 2u);
        let v1 = eval_lpf_at(lp * 2u + 1u);
        rgb_tile[lp] = vec2<u32>(bitcast<u32>(v0), bitcast<u32>(v1));
        lp = lp + 256u;
    }
    workgroupBarrier();

    // Stage 2: Full LPF-guided Ratio-Corrected Green reconstruction on 22x22 tile (CFA-packed 0% warp divergence!).
    let ns_s2 = max(params.global_rim.z, 0.0);
    let no_s2 = max(params.global_rim.w, 0.0);
    let no_mirror_22 = (core_x0 >= 3 && core_x0 + 18 < wi && core_y0 >= 3 && core_y0 + 18 < hi);
    if (no_mirror_22) {
        let sx_base22 = u32(core_x0 - 3);
        let sy_base22 = u32(core_y0 - 3);
        if (lidx < 242u) {
            let gy = lidx / 11u;
            let sy = sy_base22 + gy;
            let g_x0 = select(1u, 0u, cfa_color(sx_base22, sy) == 1u);
            let gx = (lidx % 11u) * 2u + g_x0;
            grn_tile[gy * 22u + gx] = raw_tile[(gy + 4u) * 30u + (gx + 4u)];
        }
        if (lidx < 242u) {
            let gy = lidx / 11u;
            let sy = sy_base22 + gy;
            let g_x0 = select(1u, 0u, cfa_color(sx_base22, sy) == 1u);
            let gx = (lidx % 11u) * 2u + (1u - g_x0);
            let sx = sx_base22 + gx;
            let col = cfa_color(sx, sy);
            grn_tile[gy * 22u + gx] = eval_stage2_rb_green(
                gx, gy, sx, sy, col, ns_s2, no_s2, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
            );
        }
    } else {
        var i = lidx;
        while (i < 484u) {
            let gx = i % 22u;
            let gy = i / 22u;
            let sx = mirror_coord(core_x0 + i32(gx) - 3, wi);
            let sy = mirror_coord(core_y0 + i32(gy) - 3, hi);
            let col = cfa_color(sx, sy);
            if (col == 1u) {
                grn_tile[i] = raw_tile[(gy + 4u) * 30u + (gx + 4u)];
            } else {
                grn_tile[i] = eval_stage2_rb_green(
                    gx, gy, sx, sy, col, ns_s2, no_s2, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
                );
            }
            i = i + 256u;
        }
    }
    workgroupBarrier();

    // Stage 3: 4-direction P/Q diagonal + H/V curvature-weighted (C - G) on 20x20 tile (CFA-packed 0% divergence!).
    let ns_c = max(params.global_rim.z, 0.0);
    let no_c = max(params.global_rim.w, 0.0);
    let has_noise_c = (ns_c > 0.0 || no_c > 0.0);
    let direct_iso_c = params.wb_gains.w > 0.5;
    let no_mirror_20 = (core_x0 >= 2 && core_x0 + 17 < wi && core_y0 >= 2 && core_y0 + 17 < hi);
    if (no_mirror_20) {
        let sx_base20 = u32(core_x0 - 2);
        let sy_base20 = u32(core_y0 - 2);
        if (lidx < 200u) {
            let ty = lidx / 10u;
            let sy = sy_base20 + ty;
            let g_x0 = select(1u, 0u, cfa_color(sx_base20, sy) == 1u);
            let tx = (lidx % 10u) * 2u + g_x0;
            let out_rgb = eval_stage3_green_rgb(
                tx, ty, sx_base20 + tx, sy, ns_c, no_c, has_noise_c, direct_iso_c,
                use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
            );
            rgb_tile[ty * 20u + tx] = pack_rgb(out_rgb);
        }
        if (lidx < 200u) {
            let ty = lidx / 10u;
            let sy = sy_base20 + ty;
            let g_x0 = select(1u, 0u, cfa_color(sx_base20, sy) == 1u);
            let tx = (lidx % 10u) * 2u + (1u - g_x0);
            let sx = sx_base20 + tx;
            let col = cfa_color(sx, sy);
            let out_rgb = eval_stage3_rb_rgb(
                tx, ty, sx, sy, col, ns_c, no_c, has_noise_c, direct_iso_c,
                use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
            );
            rgb_tile[ty * 20u + tx] = pack_rgb(out_rgb);
        }
    } else {
        var i = lidx;
        while (i < 400u) {
            let tx = i % 20u;
            let ty = i / 20u;
            let sx = mirror_coord(core_x0 + i32(tx) - 2, wi);
            let sy = mirror_coord(core_y0 + i32(ty) - 2, hi);
            let col = cfa_color(sx, sy);
            var out_rgb: vec3<f32>;
            if (col == 1u) {
                out_rgb = eval_stage3_green_rgb(
                    tx, ty, sx, sy, ns_c, no_c, has_noise_c, direct_iso_c,
                    use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
                );
            } else {
                out_rgb = eval_stage3_rb_rgb(
                    tx, ty, sx, sy, col, ns_c, no_c, has_noise_c, direct_iso_c,
                    use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy,
                );
            }
            rgb_tile[i] = pack_rgb(out_rgb);
            i = i + 256u;
        }
    }
    workgroupBarrier();

    // Pre-dilate 3x3 max saturation into dead `grn_tile[0..400]` (20x20 covering Stage 3c & Stage 4's 5x5 search!).
    if (atomicLoad(&any_sat_wg) != 0u) {
        var si = lidx;
        while (si < 400u) {
            let dx_i = si % 20u;
            let dy_i = si / 20u;
            let rcx = dx_i + 3u;
            let rcy = dy_i + 3u;
            var n_max = 0.0;
            for (var ky = -1; ky <= 1; ky = ky + 1) {
                let sly = u32(i32(rcy) + ky);
                for (var kx = -1; kx <= 1; kx = kx + 1) {
                    n_max = max(n_max, load_sat_xy(u32(i32(rcx) + kx), sly));
                }
            }
            grn_tile[si] = n_max;
            si = si + 256u;
        }
    }
    workgroupBarrier();

    // Stage 4: Global-Rim + Local Inpaint Opposed & write packed RGBA16F HPM stripe!
    let ox = wg.x * 16u + lid.x;
    let oy_local = wg.y * 16u + lid.y;
    let oy = params.stripe_y + oy_local;
    if (ox >= params.width || oy >= params.height || oy_local >= params.stripe_h) {
        return;
    }

    let c_idx = (lid.y + 2u) * 20u + (lid.x + 2u);
    var p = unpack_rgb(rgb_tile[c_idx]);

    // Stage 3c: Mono Pro CFA-aware regularized HF residual (`delta_raw` in EV, or `-2.0` sentinel if saturated).
    // Defer 9-tap chromaticity() divisions & 8-tap phase check until after (h_c * h_0 > 0 && q_n * q_h > 0)!
    var mono_aux = 0.0;
    let sat_3x3 = select(0.0, grn_tile[c_idx], atomicLoad(&any_sat_wg) != 0u);
    if (sat_3x3 > 1e-4) {
        mono_aux = MONO_AUX_INVALID;
    } else {
        let cam_lum = params.cam_lum.xyz;
        let y_c = dot(p, cam_lum);
        if (y_c == y_c && y_c > 1e-4) {
            let cy_t = lid.y + 2u;
            let cx_t = lid.x + 2u;
            let rm1 = (cy_t - 1u) * 20u;
            let r00 = cy_t * 20u;
            let rp1 = (cy_t + 1u) * 20u;
            let q_nw = unpack_rgb(rgb_tile[rm1 + (cx_t - 1u)]);
            let q_n  = unpack_rgb(rgb_tile[rm1 + cx_t]);
            let q_ne = unpack_rgb(rgb_tile[rm1 + (cx_t + 1u)]);
            let q_w  = unpack_rgb(rgb_tile[r00 + (cx_t - 1u)]);
            let q_e  = unpack_rgb(rgb_tile[r00 + (cx_t + 1u)]);
            let q_sw = unpack_rgb(rgb_tile[rp1 + (cx_t - 1u)]);
            let q_s  = unpack_rgb(rgb_tile[rp1 + cx_t]);
            let q_se = unpack_rgb(rgb_tile[rp1 + (cx_t + 1u)]);
            let p_bar = (4.0 * p + 2.0 * (q_n + q_s + q_w + q_e) + (q_nw + q_ne + q_sw + q_se)) * 0.0625;
            let y_bar = max(dot(p_bar, cam_lum), 0.0);
            let ph_c = ((oy & 1u) << 1u) | (ox & 1u);
            let ch_c = cfa_color(ox, oy);
            let lsc_c = max(sample_lsc_wg(ph_c, ox, oy, use_lsc_cache, gx_lo, gy_lo, lsc_sx, lsc_sy), 1e-4);
            let g_c = max(wb_gain(ch_c) * lsc_c, 1e-4);
            let c_bar = select(select(p_bar.z, p_bar.y, ch_c == 1u), p_bar.x, ch_c == 0u);
            let c_bar_pos = max(c_bar, 0.0);
            let ns_ph = phase_vec(params.noise_s_phase, ph_c);
            let no_ph = phase_vec(params.noise_o_phase, ph_c);
            let v_c = max(ns_ph * g_c * c_bar_pos + no_ph * g_c * g_c, 0.0);
            let inv_sig_c = 1.0 / sqrt(v_c + 1e-12);
            let x_c = raw_tile[(lid.y + 7u) * 30u + (lid.x + 7u)];
            let k_c = clamp((y_bar * c_bar_pos) / (c_bar * c_bar + 9.0 * v_c + 1e-12), 0.0, 1.5);
            let h_c = k_c * (x_c - c_bar);
            let h_0 = y_c - y_bar;
            if (h_c * h_0 > 0.0) {
                let q_n_snr = smoothstep_f(4.0, 10.0, c_bar_pos * inv_sig_c);
                let q_h_snr = smoothstep_f(1.5, 3.5, abs(x_c - c_bar) * inv_sig_c);
                let q_nh = q_n_snr * q_h_snr;
                if (q_nh > 0.0) {
                    let chi_c = chromaticity(p);
                    var e_chi = 0.0;
                    var dc = abs(chromaticity(q_nw) - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_n)  - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_ne) - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_w)  - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_e)  - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_sw) - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_s)  - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    dc = abs(chromaticity(q_se) - chi_c); e_chi = max(e_chi, max(dc.x, max(dc.y, dc.z)));
                    let q_chi = 1.0 - smoothstep_f(0.025, 0.10, e_chi);
                    if (q_chi > 0.0) {
                        let y_l1 = dot(q_w, cam_lum);
                        let y_r1 = dot(q_e, cam_lum);
                        let y_u1 = dot(q_n, cam_lum);
                        let y_d1 = dot(q_s, cam_lum);
                        let a1 = max(max(abs(y_l1 - y_c), abs(y_r1 - y_c)), max(abs(y_u1 - y_c), abs(y_d1 - y_c)));
                        let y_l2 = dot(unpack_rgb(rgb_tile[r00 + (cx_t - 2u)]), cam_lum);
                        let y_r2 = dot(unpack_rgb(rgb_tile[r00 + (cx_t + 2u)]), cam_lum);
                        let y_u2 = dot(unpack_rgb(rgb_tile[(cy_t - 2u) * 20u + cx_t]), cam_lum);
                        let y_d2 = dot(unpack_rgb(rgb_tile[(cy_t + 2u) * 20u + cx_t]), cam_lum);
                        let a2 = max(max(abs(y_l2 - y_c), abs(y_r2 - y_c)), max(abs(y_u2 - y_c), abs(y_d2 - y_c)));
                        let g_g = max(params.wb_gains.y * lsc_c, 1e-4);
                        let sigma_y = sqrt(max(ns_hp * g_g * max(y_c, 0.0) + no_hp * g_g * g_g, 1e-12));
                        let q_phase = smoothstep_f(0.25, 0.75, a2 / (a1 + 3.0 * sigma_y + 1e-5));
                        let q = q_nh * q_chi * q_phase;
                        let alpha_c = select(0.35, 0.60, ch_c == 1u);
                        let cap = 0.06 * y_c;
                        let delta_y = alpha_c * q * clamp(h_c - h_0, -cap, cap);
                        mono_aux = clamp(log2(max(1.0 + delta_y / max(y_c, 1e-4), 0.5)), -MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP);
                    }
                }
            }
        }
    }

    if (params.highlight_rec != 0u && atomicLoad(&any_sat_wg) != 0u && grn_tile[c_idx] > 1e-4) {
        let c0 = cfa_color(ox, oy);
        let s_own = load_sat_xy(lid.x + 5u, lid.y + 5u);
        var s_r = select(0.0, s_own, c0 == 0u);
        var s_g = select(0.0, s_own, c0 == 1u);
        var s_b = select(0.0, s_own, c0 == 2u);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let nry = u32(i32(lid.y) + 5 + dy);
            let sy = mirror_coord(i32(oy) + dy, hi);
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let nrx = u32(i32(lid.x) + 5 + dx);
                let sm = load_sat_xy(nrx, nry);
                if (sm > 0.0) {
                    let sx = mirror_coord(i32(ox) + dx, wi);
                    let nc = cfa_color(sx, sy);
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
        }
    }

    rgb_out[oy_local * params.width + ox] = pack_rgba(p, mono_aux);
}
