// Lean Single-Entrypoint Native FP16 Optics TCA + Brown-Conrady LDC Shader (`v2.0.0` Split Module).
// WGSM: 0 B (8+ WGs/SP). Storage bindings: 2 (<= 8). Pure-ALU f16 (zero 16-bit storage).
// Fused `sample_rgb()` eliminates 3x redundant global loads when `do_ldc && !do_tca` (0.6x ultrawide).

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
    ldc_k: vec4<f32>,
    ldc_intr0: vec4<f32>,
    ldc_intr1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<vec2<u32>>;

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

fn load_px_h(x: i32, y: i32) -> vec3<f16> {
    let sw = tile_stride_w();
    let cx = u32(clamp(x, 0, i32(sw) - 1));
    let cy = u32(clamp(y, 0, i32(params.stripe_h) - 1));
    return unpack_rgb_h(src_rgb[cy * sw + cx]);
}

fn load_px(x: i32, y: i32) -> vec3<f32> {
    let sw = tile_stride_w();
    let cx = u32(clamp(x, 0, i32(sw) - 1));
    let cy = u32(clamp(y, 0, i32(params.stripe_h) - 1));
    return unpack_rgb(src_rgb[cy * sw + cx]);
}

fn sample_rgb(fx_abs: f32, fy_abs: f32) -> vec3<f32> {
    let sw = tile_stride_w();
    let x = clamp(fx_abs, f32(params.pad0), f32(params.pad0) + f32(max(sw, 1u) - 1u));
    let y = clamp(fy_abs, f32(params.stripe_y), f32(params.stripe_y) + f32(max(params.stripe_h, 1u) - 1u));
    let gx0 = i32(floor(x));
    let gy0 = i32(floor(y));
    let dx = f16(x - f32(gx0));
    let dy = f16(y - f32(gy0));
    let x0 = gx0 - i32(params.pad0);
    let y0 = gy0 - i32(params.stripe_y);
    let v00 = load_px_h(x0, y0);
    let v10 = load_px_h(x0 + 1, y0);
    let v01 = load_px_h(x0, y0 + 1);
    let v11 = load_px_h(x0 + 1, y0 + 1);
    let out_h = mix(mix(v00, v10, dx), mix(v01, v11, dx), dy);
    return vec3<f32>(f32(out_h.x), f32(out_h.y), f32(out_h.z));
}

fn sample_ch(ch: u32, fx_abs: f32, fy_abs: f32) -> f32 {
    let sw = tile_stride_w();
    let x = clamp(fx_abs, f32(params.pad0), f32(params.pad0) + f32(max(sw, 1u) - 1u));
    let y = clamp(fy_abs, f32(params.stripe_y), f32(params.stripe_y) + f32(max(params.stripe_h, 1u) - 1u));
    let gx0 = i32(floor(x));
    let gy0 = i32(floor(y));
    let dx = f16(x - f32(gx0));
    let dy = f16(y - f32(gy0));
    let x0 = gx0 - i32(params.pad0);
    let y0 = gy0 - i32(params.stripe_y);
    let v00 = load_px_h(x0, y0)[ch];
    let v10 = load_px_h(x0 + 1, y0)[ch];
    let v01 = load_px_h(x0, y0 + 1)[ch];
    let v11 = load_px_h(x0 + 1, y0 + 1)[ch];
    return f32(mix(mix(v00, v10, dx), mix(v01, v11, dx), dy));
}

@compute @workgroup_size(16, 16, 1)
fn optics_tca(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let sw = tile_stride_w();
    let xl = wg.x * 16u + lid.x;
    let gy = wg.y * 16u + lid.y;
    let yl = params.out_y_off + gy;
    if (xl >= sw || gy >= params.out_y_h || yl >= params.stripe_h) {
        return;
    }
    let xg = params.pad0 + xl;
    let yg = params.stripe_y + yl;
    let do_tca = (params.tca_enable & 1u) != 0u;
    let do_ldc = (params.tca_enable & 2u) != 0u;
    var rgb = vec3<f32>(0.0);
    if (!do_tca && !do_ldc) {
        rgb = load_px(i32(xl), i32(yl));
    } else {
        var gx_src = f32(xg);
        var gy_src = f32(yg);
        if (do_ldc) {
            let k1 = params.ldc_k.x;
            let k2 = params.ldc_k.y;
            let k3 = params.ldc_k.z;
            let k4 = params.ldc_k.w;
            let k5 = params.ldc_intr0.x;
            let fx = params.ldc_intr0.y;
            let fy = params.ldc_intr0.z;
            let cx = params.ldc_intr0.w;
            let cy = params.ldc_intr1.x;
            let skew = params.ldc_intr1.y;
            let sc = params.ldc_intr1.z;
            let xs = cx + (gx_src - cx) * sc;
            let ys = cy + (gy_src - cy) * sc;
            let yi = (ys - cy) / fy;
            let xi = (xs - cx - skew * yi) / fx;
            let r2 = xi * xi + yi * yi;
            let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
            let xc = xi * rad + k4 * (2.0 * xi * yi) + k5 * (r2 + 2.0 * xi * xi);
            let yc = yi * rad + k5 * (2.0 * xi * yi) + k4 * (r2 + 2.0 * yi * yi);
            gx_src = fx * xc + skew * yc + cx;
            gy_src = fy * yc + cy;
        }
        if (do_ldc && !do_tca) {
            rgb = sample_rgb(gx_src, gy_src);
        } else {
            rgb = select(
                load_px(i32(xl), i32(yl)),
                vec3<f32>(0.0, sample_ch(1u, gx_src, gy_src), 0.0),
                do_ldc
            );
            let cx_f = f32(params.width - 1u) * 0.5;
            let cy_f = f32(params.height - 1u) * 0.5;
            let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
            let dx_f = gx_src - cx_f;
            let dy_f = gy_src - cy_f;
            let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
            let r4 = r2_full * r2_full;
            let sr = params.tca_red.x + params.tca_red.y * r2_full + params.tca_red.z * r4;
            let sb = params.tca_blue.x + params.tca_blue.y * r2_full + params.tca_blue.z * r4;
            rgb.x = sample_ch(0u, cx_f + dx_f * sr, cy_f + dy_f * sr);
            rgb.z = sample_ch(2u, cx_f + dx_f * sb, cy_f + dy_f * sb);
        }
    }
    dst_rgb[yl * sw + xl] = pack_rgb(rgb);
}
