// GPU-Resident Burst Tile Alignment (`burst_align_gpu.wgsl`).
// Runs gyro-seeded coarse-to-fine block matching directly on packed f16 Bayer frames in VRAM,
// outputting `shifts_xy: array<vec2<f32>>` without any CPU pyramid / alignment roundtrip!
// Storage bindings: 4 (<= 8). Shared memory: 0 B (fits L1/HPM easily on Adreno 840).

struct AlignParams {
    width: u32,
    height: u32,
    row_stride: u32,
    cfa_pattern: u32,     // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    shift_cols: u32,
    shift_rows: u32,
    tile_px: u32,         // full-res Bayer pixels per alignment tile (e.g. 64)
    search_radius: i32,   // search radius in full-res pixels around gyro seed (e.g. 12)
    seed_dx: f32,         // global gyro/OIS prior shift X (full-res px)
    seed_dy: f32,         // global gyro/OIS prior shift Y (full-res px)
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: AlignParams;
@group(0) @binding(1) var<storage, read> ref_bayer: array<f32>;
@group(0) @binding(2) var<storage, read> src_bayer_f16: array<u32>;
@group(0) @binding(3) var<storage, read_write> shifts_xy: array<vec2<f32>>;

fn load_src_f16(idx: u32) -> f32 {
    let v = unpack2x16float(src_bayer_f16[idx >> 1u]);
    return select(v.x, v.y, (idx & 1u) != 0u);
}

fn green_phases(cfa: u32) -> vec2<u32> {
    if (cfa == 0u || cfa == 3u) { return vec2<u32>(1u, 2u); }
    return vec2<u32>(0u, 3u);
}

fn sample_ref_g(qx: i32, qy: i32, gp: vec2<u32>) -> f32 {
    let hw = i32(max(params.width / 2u, 1u));
    let hh = i32(max(params.height / 2u, 1u));
    let cx = u32(clamp(qx, 0, hw - 1)) * 2u;
    let cy = u32(clamp(qy, 0, hh - 1)) * 2u;
    let a = ref_bayer[min(cy + (gp.x >> 1u), params.height - 1u) * params.row_stride + min(cx + (gp.x & 1u), params.width - 1u)];
    let b = ref_bayer[min(cy + (gp.y >> 1u), params.height - 1u) * params.row_stride + min(cx + (gp.y & 1u), params.width - 1u)];
    return clamp(0.5 * (a + b), 0.0, 1.0);
}

fn sample_src_g(qx: i32, qy: i32, gp: vec2<u32>) -> f32 {
    let hw = i32(max(params.width / 2u, 1u));
    let hh = i32(max(params.height / 2u, 1u));
    let cx = u32(clamp(qx, 0, hw - 1)) * 2u;
    let cy = u32(clamp(qy, 0, hh - 1)) * 2u;
    let a = load_src_f16(min(cy + (gp.x >> 1u), params.height - 1u) * params.row_stride + min(cx + (gp.x & 1u), params.width - 1u));
    let b = load_src_f16(min(cy + (gp.y >> 1u), params.height - 1u) * params.row_stride + min(cx + (gp.y & 1u), params.width - 1u));
    return clamp(0.5 * (a + b), 0.0, 1.0);
}

fn sad_at(qx0: i32, qy0: i32, half_t: i32, dx_q: i32, dy_q: i32, gp: vec2<u32>) -> f32 {
    var acc = 0.0;
    let step_q = max(half_t / 8, 1);
    for (var y = 0; y < half_t; y = y + step_q) {
        let ry = qy0 + y;
        let sy = ry + dy_q;
        for (var x = 0; x < half_t; x = x + step_q) {
            let rx = qx0 + x;
            let sx = rx + dx_q;
            acc = acc + abs(sample_ref_g(rx, ry, gp) - sample_src_g(sx, sy, gp));
        }
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tx = gid.x;
    let ty = gid.y;
    if (tx >= params.shift_cols || ty >= params.shift_rows) {
        return;
    }
    let gp = green_phases(params.cfa_pattern);
    let half_t = i32(max(params.tile_px / 2u, 8u));
    let qx0 = i32(tx) * half_t;
    let qy0 = i32(ty) * half_t;
    let base_dx = i32(round(params.seed_dx * 0.5));
    let base_dy = i32(round(params.seed_dy * 0.5));
    let rad_q = max(params.search_radius / 2, 2);

    // Coarse step-2 search around gyro seed.
    var best_dx = base_dx;
    var best_dy = base_dy;
    var best_sad = 1e30;
    for (var dy = -rad_q; dy <= rad_q; dy = dy + 2) {
        for (var dx = -rad_q; dx <= rad_q; dx = dx + 2) {
            let s = sad_at(qx0, qy0, half_t, base_dx + dx, base_dy + dy, gp);
            if (s < best_sad) {
                best_sad = s;
                best_dx = base_dx + dx;
                best_dy = base_dy + dy;
            }
        }
    }

    // Fine 1-quad refinement around coarse winner.
    let cx = best_dx;
    let cy = best_dy;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let s = sad_at(qx0, qy0, half_t, cx + dx, cy + dy, gp);
            if (s < best_sad) {
                best_sad = s;
                best_dx = cx + dx;
                best_dy = cy + dy;
            }
        }
    }

    // Parabolic sub-quad interpolation -> subpixel full-res shift.
    let s_l = sad_at(qx0, qy0, half_t, best_dx - 1, best_dy, gp);
    let s_r = sad_at(qx0, qy0, half_t, best_dx + 1, best_dy, gp);
    let s_u = sad_at(qx0, qy0, half_t, best_dx, best_dy - 1, gp);
    let s_d = sad_at(qx0, qy0, half_t, best_dx, best_dy + 1, gp);
    let den_x = s_l - 2.0 * best_sad + s_r;
    let den_y = s_u - 2.0 * best_sad + s_d;
    let sub_x = select(0.0, clamp(0.5 * (s_l - s_r) / den_x, -0.5, 0.5), abs(den_x) > 1e-5);
    let sub_y = select(0.0, clamp(0.5 * (s_u - s_d) / den_y, -0.5, 0.5), abs(den_y) > 1e-5);

    shifts_xy[ty * params.shift_cols + tx] = vec2<f32>(
        (f32(best_dx) + sub_x) * 2.0,
        (f32(best_dy) + sub_y) * 2.0,
    );
}
