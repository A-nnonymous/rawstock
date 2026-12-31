// Pre-warp single-pass aligned source frame into planar phase-deinterleaved f16 (`src_is_u16 == 2u`).
// Reuses `merge_bgl` (0 extra bind group layouts, 1,024 B workgroup storage, @workgroup_size(8, 8, 4)).
// Turns 4x repeated 16-tap Catmull-Rom global reads in Hann-overlap DCT merge into 1x warp + 4x 1-word coalesced reads!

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
    cfa_pattern: u32,
    src_is_u16: u32,
    iso: u32,
    overlap_mode: u32,
    _pad2: u32,
    src_neg_bl_sp: vec4<f32>,
    src_inv_span: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: MergeParams;
@group(0) @binding(1) var<storage, read> ref_bayer: array<u32>;
@group(0) @binding(2) var<storage, read> src_bayer_f16: array<u32>;
@group(0) @binding(3) var<storage, read> shifts_xy: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out_bayer: array<u32>;

var<workgroup> p_w: array<f32, 256>;

fn vec4_at(v: vec4<f32>, i: u32) -> f32 {
    switch (i) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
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

@compute @workgroup_size(8, 8, 4)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let phase = lid.z;
    let li = lid.y * 8u + lid.x;
    let pi = phase * 64u + li;
    let px = phase & 1u;
    let py = phase >> 1u;
    let bx = wg.x * 8u + lid.x;
    let by = wg.y * 8u + lid.y;
    let hw = (params.width + 1u - px) / 2u;
    let hh = (params.height + 1u - py) / 2u;
    var val = 0.0;
    if (bx < hw && by < hh) {
        let sx = bx * 2u + px;
        let sy = by * 2u + py;
        let sh = sample_shift_bilinear(f32(sx), f32(sy));
        val = clamp(sample_src_same_cfa(px, py, f32(sx) + sh.x, f32(sy) + sh.y), -65000.0, 65000.0);
    }
    p_w[pi] = val;
    workgroupBarrier();

    if ((lid.x & 1u) == 0u && bx < hw && by < hh) {
        let full_hh = (params.height + 1u) >> 1u;
        let r_w = (((params.width + 1u) >> 1u) + 1u) >> 1u;
        let word_idx = (phase * full_hh + by) * r_w + (bx >> 1u);
        let v0 = p_w[pi];
        let v1 = select(0.0, p_w[pi + 1u], bx + 1u < hw);
        out_bayer[word_idx] = pack2x16float(vec2<f32>(v0, v1));
    }
}
