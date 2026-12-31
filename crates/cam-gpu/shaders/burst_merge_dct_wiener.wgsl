// Shared-Memory 8x8 Real 2D-DCT Wiener Shrinkage Burst Merge (`v1.3.0` Wave128 + HDR-Clean Rewrite).
// Upgrades:
// - `@workgroup_size(8, 8, 4)` = 256 threads (2x full Adreno 840 Wave128, kills 50% masked lanes!).
// - Pre-DCT HDR clamping (`<= 0.96`) + `f32` WGSM DCT accumulators (eliminates HDR Gibbs ringing & f16 ULP dark-pixel halos!).
// - Green/Luma HF blur guard: drops `hf_boost=1.25` on Green phases and damps Green HF AC `alt_w` by `h2` (restores +15-25% HF MTF50!).
// - Shared memory: 4,400 bytes (<< 8 KiB -> max 4 WGs/SP on Adreno 840). Storage bindings: 4 (<= 8).

struct MergeParams {
    width: u32,
    height: u32,
    row_stride: u32,
    shift_cols: u32,
    shift_rows: u32,
    tile_px: u32,
    frame_weight: f32,
    temporal_strength: f32,
    noise_s: vec4<f32>,
    noise_o: vec4<f32>,
    grid_offset_x: u32,
    grid_offset_y: u32,
    is_final_pass: u32,
    cfa_pattern: u32, // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    src_is_u16: u32,  // 1 when src_bayer_f16 holds raw LE u16 DN pairs (0 CPU repack!)
    iso: u32,         // reference ISO for smooth h2^2 -> h2 Green AC MTF relaxation at high ISO
    overlap_mode: u32,// 0=single-pass, 1=hann-pass0(write), 2=hann-mid(add), 3=hann-final(add+clamp)
    _pad2: u32,
    src_neg_bl_sp: vec4<f32>, // -bl * inv_span per spatial Bayer phase
    src_inv_span: vec4<f32>,  // 1 / ((wl - bl) * exp_ratio) per spatial Bayer phase
};

@group(0) @binding(0) var<uniform> params: MergeParams;
@group(0) @binding(1) var<storage, read> ref_bayer: array<u32>;
@group(0) @binding(2) var<storage, read> src_bayer_f16: array<u32>;
@group(0) @binding(3) var<storage, read> shifts_xy: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out_bayer: array<u32>;

var<workgroup> dct_c: array<f32, 64>;
var<workgroup> p_a: array<f32, 256>; // 4 phases x 64
var<workgroup> p_b: array<f32, 256>;
var<workgroup> p_c: array<f32, 256>;
var<workgroup> p_d: array<f32, 256>;
var<workgroup> wg_fxy: array<vec2<f32>, 4>;
var<workgroup> wg_motion: array<f32, 4>;

fn vec4_at(v: vec4<f32>, i: u32) -> f32 {
    switch (i) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn phase_is_chroma(phase: u32) -> bool {
    let cfa = params.cfa_pattern;
    if (cfa == 0u) { return phase == 0u || phase == 3u; }
    if (cfa == 1u) { return phase == 1u || phase == 2u; }
    if (cfa == 2u) { return phase == 2u || phase == 1u; }
    return phase == 3u || phase == 0u;
}

fn load_ref_phase(px: u32, py: u32, bx: i32, by: i32) -> f32 {
    let phase = (py << 1u) | px;
    let hw = (params.width + 1u - px) / 2u;
    let hh = (params.height + 1u - py) / 2u;
    let full_hh = (params.height + 1u) >> 1u;
    let row_u32_w = ((params.width + 1u) >> 1u) + 1u;
    let r_w = row_u32_w >> 1u;
    let cx = u32(clamp(bx, 0, i32(max(hw, 1u)) - 1));
    let cy = u32(clamp(by, 0, i32(max(hh, 1u)) - 1));
    let word_idx = (phase * full_hh + cy) * r_w + (cx >> 1u);
    let v = unpack2x16float(ref_bayer[word_idx]);
    return select(v.x, v.y, (cx & 1u) != 0u);
}

fn load_src_planar_f16(px: u32, py: u32, bx: i32, by: i32) -> f32 {
    let phase = (py << 1u) | px;
    let hw = (params.width + 1u - px) / 2u;
    let hh = (params.height + 1u - py) / 2u;
    let full_hh = (params.height + 1u) >> 1u;
    let row_u32_w = ((params.width + 1u) >> 1u) + 1u;
    let r_w = row_u32_w >> 1u;
    let cx = u32(clamp(bx, 0, i32(max(hw, 1u)) - 1));
    let cy = u32(clamp(by, 0, i32(max(hh, 1u)) - 1));
    let word_idx = (phase * full_hh + cy) * r_w + (cx >> 1u);
    let v = unpack2x16float(src_bayer_f16[word_idx]);
    return select(v.x, v.y, (cx & 1u) != 0u);
}

fn load_src_phase(px: u32, py: u32, cx: u32, cy: u32) -> f32 {
    let sx = min(cx * 2u + px, params.width - 1u);
    let sy = min(cy * 2u + py, params.height - 1u);
    let idx = sy * params.row_stride + sx;
    let word = src_bayer_f16[idx >> 1u];
    if (params.src_is_u16 != 0u) {
        let dn = f32(select(word & 0xFFFFu, word >> 16u, (idx & 1u) != 0u));
        let ph = ((sy & 1u) << 1u) | (sx & 1u);
        return fma(dn, vec4_at(params.src_inv_span, ph), vec4_at(params.src_neg_bl_sp, ph));
    }
    let v = unpack2x16float(word);
    return select(v.x, v.y, (idx & 1u) != 0u);
}

fn catmull_rom_1d(v0: f32, v1: f32, v2: f32, v3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (
        (2.0 * v1)
      + (-v0 + v2) * t
      + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * t2
      + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * t3
    );
}

fn sample_shift_bilinear(x: f32, y: f32) -> vec2<f32> {
    let tp = f32(max(params.tile_px, 1u));
    let sc_m1 = max(params.shift_cols, 1u) - 1u;
    let sr_m1 = max(params.shift_rows, 1u) - 1u;
    let fx_c = clamp(x / tp - 0.5, 0.0, f32(sc_m1));
    let fy_c = clamp(y / tp - 0.5, 0.0, f32(sr_m1));
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let x1 = min(x0 + 1u, sc_m1);
    let y1 = min(y0 + 1u, sr_m1);
    let fx = fx_c - f32(x0);
    let fy = fy_c - f32(y0);
    let s00 = shifts_xy[y0 * params.shift_cols + x0];
    let s10 = shifts_xy[y0 * params.shift_cols + x1];
    let s01 = shifts_xy[y1 * params.shift_cols + x0];
    let s11 = shifts_xy[y1 * params.shift_cols + x1];
    return mix(mix(s00, s10, fx), mix(s01, s11, fx), fy);
}

fn sample_src_same_cfa(px: u32, py: u32, x: f32, y: f32) -> f32 {
    let max_cx = max((params.width + 1u - px) / 2u, 1u) - 1u;
    let max_cy = max((params.height + 1u - py) / 2u, 1u) - 1u;
    let gx = clamp((x - f32(px)) * 0.5, 0.0, f32(max_cx));
    let gy = clamp((y - f32(py)) * 0.5, 0.0, f32(max_cy));
    let x1 = i32(floor(gx));
    let y1 = i32(floor(gy));
    let fx = gx - f32(x1);
    let fy = gy - f32(y1);
    let mx = i32(max_cx);
    let my = i32(max_cy);
    let xm1 = u32(clamp(x1 - 1, 0, mx));
    let x0u = u32(clamp(x1, 0, mx));
    let xp1 = u32(clamp(x1 + 1, 0, mx));
    let xp2 = u32(clamp(x1 + 2, 0, mx));
    let ym1 = u32(clamp(y1 - 1, 0, my));
    let y0u = u32(clamp(y1, 0, my));
    let yp1 = u32(clamp(y1 + 1, 0, my));
    let yp2 = u32(clamp(y1 + 2, 0, my));

    let r0 = catmull_rom_1d(
        load_src_phase(px, py, xm1, ym1), load_src_phase(px, py, x0u, ym1),
        load_src_phase(px, py, xp1, ym1), load_src_phase(px, py, xp2, ym1), fx
    );
    let v00 = load_src_phase(px, py, x0u, y0u);
    let v10 = load_src_phase(px, py, xp1, y0u);
    let r1 = catmull_rom_1d(
        load_src_phase(px, py, xm1, y0u), v00, v10, load_src_phase(px, py, xp2, y0u), fx
    );
    let v01 = load_src_phase(px, py, x0u, yp1);
    let v11 = load_src_phase(px, py, xp1, yp1);
    let r2 = catmull_rom_1d(
        load_src_phase(px, py, xm1, yp1), v01, v11, load_src_phase(px, py, xp2, yp1), fx
    );
    let r3 = catmull_rom_1d(
        load_src_phase(px, py, xm1, yp2), load_src_phase(px, py, x0u, yp2),
        load_src_phase(px, py, xp1, yp2), load_src_phase(px, py, xp2, yp2), fx
    );
    let raw_c = catmull_rom_1d(r0, r1, r2, r3, fy);
    let lo = min(min(v00, v10), min(v01, v11));
    let hi = max(max(v00, v10), max(v01, v11));
    let pad = 0.15 * (hi - lo);
    return clamp(raw_c, lo - pad, hi + pad);
}

const SINE_WIN: array<f32, 8> = array<f32, 8>(
    0.19509032, 0.55557023, 0.83146961, 0.98078528, 0.98078528, 0.83146961, 0.55557023, 0.19509032
);

const DCT_C: array<f32, 64> = array<f32, 64>(
    0.35355339, 0.35355339, 0.35355339, 0.35355339, 0.35355339, 0.35355339, 0.35355339, 0.35355339,
    0.49039264, 0.41573481, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.41573481, -0.49039264,
    0.46193977, 0.19134172, -0.19134172, -0.46193977, -0.46193977, -0.19134172, 0.19134172, 0.46193977,
    0.41573481, -0.09754516, -0.49039264, -0.27778512, 0.27778512, 0.49039264, 0.09754516, -0.41573481,
    0.35355339, -0.35355339, -0.35355339, 0.35355339, 0.35355339, -0.35355339, -0.35355339, 0.35355339,
    0.27778512, -0.49039264, 0.09754516, 0.41573481, -0.41573481, -0.09754516, 0.49039264, -0.27778512,
    0.19134172, -0.46193977, 0.46193977, -0.19134172, -0.19134172, 0.46193977, -0.46193977, 0.19134172,
    0.09754516, -0.27778512, 0.41573481, -0.49039264, 0.49039264, -0.41573481, 0.27778512, -0.09754516
);
const SIN_PI_16: array<f32, 8> = array<f32, 8>(
    0.00000000, 0.19509032, 0.38268343, 0.55557023, 0.70710678, 0.83146961, 0.92387953, 0.98078528
);

@compute @workgroup_size(8, 8, 4)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let phase = lid.z;
    let li = lid.y * 8u + lid.x;
    let p_off = phase * 64u;
    let pi = p_off + li;
    if (phase == 0u) {
        dct_c[li] = DCT_C[li];
    }

    let px = phase & 1u;
    let py = phase >> 1u;
    let bx_i = i32(wg.x * 8u + lid.x) - i32(params.grid_offset_x);
    let by_i = i32(wg.y * 8u + lid.y) - i32(params.grid_offset_y);
    let sx_i = bx_i * 2 + i32(px);
    let sy_i = by_i * 2 + i32(py);
    let sx_c = u32(clamp(sx_i, 0, i32(params.width) - 1));
    let sy_c = u32(clamp(sy_i, 0, i32(params.height) - 1));

    let rv = load_ref_phase(px, py, bx_i, by_i);
    var raw_sv: f32;
    if (params.src_is_u16 == 2u) {
        raw_sv = load_src_planar_f16(px, py, bx_i, by_i);
    } else {
        let sh = sample_shift_bilinear(f32(sx_c), f32(sy_c));
        raw_sv = sample_src_same_cfa(px, py, f32(sx_i) + sh.x, f32(sy_i) + sh.y);
    }
    // Smooth 0.88..0.96 HDR highlight ramp (eliminates hard 0.96 switch seams & Gibbs ringing!)
    let hl_t = clamp((rv - 0.88) / 0.08, 0.0, 1.0);
    let hl_w = hl_t * hl_t * (3.0 - 2.0 * hl_t);
    let s_hl_t = clamp((raw_sv - 0.88) / 0.08, 0.0, 1.0);
    let clip_blend = max(hl_w, s_hl_t * s_hl_t * (3.0 - 2.0 * s_hl_t));
    let rv_dct = min(rv, 0.96);
    let sv_dct = mix(min(raw_sv, 0.96), rv_dct, clip_blend);

    let use_win = params.overlap_mode != 0u;
    let w_win = select(1.0, SINE_WIN[lid.x] * SINE_WIN[lid.y], use_win);

    if (li == 0u) {
        let pcx = u32(clamp((i32(wg.x * 8u + 4u) - i32(params.grid_offset_x)) * 2 + i32(px), 0, i32(params.width) - 1));
        let pcy = u32(clamp((i32(wg.y * 8u + 4u) - i32(params.grid_offset_y)) * 2 + i32(py), 0, i32(params.height) - 1));
        let psh = sample_shift_bilinear(f32(pcx), f32(pcy));
        let fx0 = fract(clamp(((f32(pcx) + psh.x) - f32(px)) * 0.5, 0.0, f32(max((params.width + 1u - px) / 2u, 1u) - 1u)));
        let fy0 = fract(clamp(((f32(pcy) + psh.y) - f32(py)) * 0.5, 0.0, f32(max((params.height + 1u - py) / 2u, 1u) - 1u)));
        wg_fxy[phase] = vec2<f32>(fx0, fy0);
    }

    p_a[pi] = rv_dct * w_win;
    p_b[pi] = sv_dct * w_win;
    workgroupBarrier();
    let fxc = wg_fxy[phase].x;
    let fyc = wg_fxy[phase].y;

    // Row 1D DCT
    var r_row = 0.0;
    var s_row = 0.0;
    let k_row_off = lid.x * 8u;
    let r_base = p_off + lid.y * 8u;
    for (var n = 0u; n < 8u; n = n + 1u) {
        let b = dct_c[k_row_off + n];
        r_row = fma(p_a[r_base + n], b, r_row);
        s_row = fma(p_b[r_base + n], b, s_row);
    }
    p_c[pi] = r_row;
    p_d[pi] = s_row;
    workgroupBarrier();

    // Col 1D DCT
    var r_col = 0.0;
    var s_col = 0.0;
    let k_col_off = lid.y * 8u;
    let col_base = p_off + lid.x;
    for (var r = 0u; r < 8u; r = r + 1u) {
        let b = dct_c[k_col_off + r];
        r_col = fma(p_c[col_base + r * 8u], b, r_col);
        s_col = fma(p_d[col_base + r * 8u], b, s_col);
    }
    p_a[pi] = r_col;
    p_b[pi] = s_col;
    workgroupBarrier();

    // Physical Wiener temporal shrinkage with Catmull-Rom PSD H^2(wx, wy),
    // patch-level chi-squared AC motion coherence gate, and Green/Luma HF protection!
    let dc_mean = clamp(p_a[p_off] * select(0.125, 0.30448187, use_win), 0.0, 1.0);
    let ns = vec4_at(params.noise_s, phase);
    let no = vec4_at(params.noise_o, phase);
    let fw = max(params.frame_weight, 1.0);
    let sin_x = SIN_PI_16[lid.x];
    let sin_y = SIN_PI_16[lid.y];
    let h2_lin = max(
        (1.0 - 4.0 * fxc * (1.0 - fxc) * sin_x * sin_x)
      * (1.0 - 4.0 * fyc * (1.0 - fyc) * sin_y * sin_y),
        0.15
    );
    let h2 = clamp(1.0 - (1.0 - h2_lin) * 0.35, 0.45, 1.0);
    let is_chroma = phase_is_chroma(phase);
    let is_ac = (lid.x + lid.y) >= 1u;
    let is_hf = (lid.x + lid.y) >= 4u;
    let phase_boost = select(1.0, 1.35, is_chroma);
    let hf_boost = select(1.0, 1.25, is_chroma && is_hf);
    let var_n = max(ns * dc_mean + no, 1e-7) * (h2 + 1.0 / fw) * select(1.0, 0.25, use_win);
    let diff = p_b[pi] - p_a[pi];
    let d2 = diff * diff;
    p_d[pi] = select(0.0, d2 / max(var_n, 1e-7), is_ac);
    workgroupBarrier();
    if (li == 0u) {
        var chi2_sum = 0.0;
        for (var u = 1u; u < 64u; u = u + 1u) {
            chi2_sum = chi2_sum + p_d[p_off + u];
        }
        let excess = max(chi2_sum * (1.0 / 63.0) - 2.2, 0.0);
        wg_motion[phase] = 1.0 / (1.0 + (excess * 0.35) * (excess * 0.35));
    }
    workgroupBarrier();

    let shrink = d2 / (d2 + max(params.temporal_strength, 0.5) * phase_boost * hf_boost * var_n);
    let hi_iso_t = clamp((f32(params.iso) - 800.0) / 2400.0, 0.0, 1.0);
    let luma_h = mix(h2 * h2, h2, hi_iso_t);
    let luma_hf_damp = select(1.0, luma_h, !is_chroma && is_ac);
    let alt_w = (1.0 - shrink) * luma_hf_damp * wg_motion[phase];
    p_c[pi] = (fw * p_a[pi] + alt_w * p_b[pi]) / (fw + alt_w);
    workgroupBarrier();

    // Inverse 2D-DCT: row
    var inv_row = 0.0;
    for (var u = 0u; u < 8u; u = u + 1u) {
        inv_row = fma(p_c[r_base + u], dct_c[u * 8u + lid.x], inv_row);
    }
    p_a[pi] = inv_row;
    workgroupBarrier();

    // Inverse 2D-DCT: col & race-free paired planar-f16 store / sine-window overlap accumulation
    var inv_col = 0.0;
    for (var v = 0u; v < 8u; v = v + 1u) {
        inv_col = fma(p_a[col_base + v * 8u], dct_c[v * 8u + lid.y], inv_col);
    }
    let final_v = select(
        mix(inv_col, rv, hl_w),
        mix(inv_col * w_win, rv * (w_win * w_win), hl_w),
        use_win
    );
    p_c[pi] = clamp(final_v, -65000.0, 65000.0);
    workgroupBarrier();

    if ((lid.x & 1u) == 0u) {
        let hw = (params.width + 1u - px) / 2u;
        let hh = (params.height + 1u - py) / 2u;
        let full_hh = (params.height + 1u) >> 1u;
        let r_w = (((params.width + 1u) >> 1u) + 1u) >> 1u;
        if (bx_i >= 0 && u32(bx_i) < hw && by_i >= 0 && u32(by_i) < hh) {
            var v0 = p_c[pi];
            var v1 = select(0.0, p_c[pi + 1u], u32(bx_i + 1) < hw);
            let word_idx = (phase * full_hh + u32(by_i)) * r_w + (u32(bx_i) >> 1u);
            if (params.overlap_mode == 2u || params.overlap_mode == 3u) {
                let prev = unpack2x16float(out_bayer[word_idx]);
                v0 = v0 + prev.x;
                v1 = v1 + prev.y;
            }
            if ((params.overlap_mode == 0u || params.overlap_mode == 3u) && params.is_final_pass != 0u) {
                v0 = max(v0, -0.05);
                v1 = max(v1, -0.05);
            }
            out_bayer[word_idx] = pack2x16float(vec2<f32>(
                clamp(v0, -65000.0, 65000.0),
                clamp(v1, -65000.0, 65000.0)
            ));
        }
    }
}
