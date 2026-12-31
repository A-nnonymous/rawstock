// Lean Single-Entrypoint Native FP16 2-Level À-Trous Local Contrast + 7-Tap Airy PSF Shader (`v2.0.0`).
// WGSM: 4,480 B (`f16` `lc_y[784]` + `lc_ly[784]` + `lc_h[672]` -> 7 WGs/SP on Adreno 840!).
// Pure-ALU f16 (zero 16-bit storage); f32 promotion on forward PSF sum prevents f16 HDR NaN.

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
    tca_red: vec4<f32>,        // psf_w0, w1, w2, w3
    tca_blue: vec4<f32>,
    denoise_params: vec4<f32>, // .x=noise_s, .y=noise_o
    cam_lum_lsc: vec4<f32>,    // .xyz=cam_lum, .w=g_center
    lsc_extra: vec4<f32>,      // .x=g_corner
    ldc_k: vec4<f32>,          // .x=shadow_jac, .y=shadow_knee_y
    ldc_intr0: vec4<f32>,
    ldc_intr1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<vec2<u32>>;

var<workgroup> lc_y: array<f16, 784>;
var<workgroup> lc_ly: array<f16, 784>;
var<workgroup> lc_h: array<f16, 672>;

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

@compute @workgroup_size(16, 16, 1)
fn optics_lc_psf(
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

    let cam_lum = params.cam_lum_lsc.xyz;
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
    let sh_jac = max(params.ldc_k.x, 1.0);
    let sh_knee = clamp(select(params.ldc_k.y, 0.06, params.ldc_k.y <= 0.0), 0.03, 0.12);
    let inv_sh_span = 1.0 / max(sh_knee - 0.004, 0.01);

    let do_lc = abs(params.local_contrast) > 1e-4;
    let do_psf = params.psf_strength > 1e-4;

    // Core load dedup: each thread reads its own core pixel ONCE into `my_pk` (-25% global reads).
    let base_x6 = i32(wg.x * 16u) - 6;
    let base_y6 = i32(params.out_y_off + wg.y * 16u) - 6;
    let my_pk = load_px_raw(i32(xl), i32(yl));
    let my_y = clamp(dot(unpack_rgb(my_pk), cam_lum), 1e-4, 65000.0);
    let core_ti = (lid.y + 6u) * 28u + (lid.x + 6u);
    lc_y[core_ti] = f16(my_y);
    if (do_lc) {
        lc_ly[core_ti] = f16(log2(my_y + 1e-4));
    }

    var hi_k = lidx;
    while (hi_k < 528u) {
        var tx: u32;
        var ty: u32;
        if (hi_k < 168u) {
            ty = (hi_k * 2341u) >> 16u;
            tx = hi_k - ty * 28u;
        } else if (hi_k < 336u) {
            let k = hi_k - 168u;
            let ry = (k * 2341u) >> 16u;
            ty = 22u + ry;
            tx = k - ry * 28u;
        } else if (hi_k < 432u) {
            let k = hi_k - 336u;
            let ry = (k * 10923u) >> 16u;
            ty = 6u + ry;
            tx = k - ry * 6u;
        } else {
            let k = hi_k - 432u;
            let ry = (k * 10923u) >> 16u;
            ty = 6u + ry;
            tx = 22u + (k - ry * 6u);
        }
        let pk = load_px_raw(base_x6 + i32(tx), base_y6 + i32(ty));
        let yp = clamp(dot(unpack_rgb(pk), cam_lum), 1e-4, 65000.0);
        let ti = ty * 28u + tx;
        lc_y[ti] = f16(yp);
        if (do_lc) {
            lc_ly[ti] = f16(log2(yp + 1e-4));
        }
        hi_k = hi_k + 256u;
    }
    workgroupBarrier();

    let y0 = f32(lc_y[core_ti]);
    var y_out = y0;

    if (do_lc) {
        let w0 = f16(0.32935464);
        let w1 = f16(0.24096100);
        let w2 = f16(0.09436168);
        let ly0 = f32(lc_ly[core_ti]);
        var hi = lidx;
        while (hi < 672u) {
            let hy = (hi * 2731u) >> 16u;
            let hx = hi - hy * 24u;
            let r = hy * 28u + hx;
            lc_h[hi] = w2 * (lc_ly[r] + lc_ly[r + 4u])
                     + w1 * (lc_ly[r + 1u] + lc_ly[r + 3u])
                     + w0 * lc_ly[r + 2u];
            hi = hi + 256u;
        }
        workgroupBarrier();
        var vi = lidx;
        while (vi < 576u) {
            let vy = (vi * 2731u) >> 16u;
            let vx = vi - vy * 24u;
            lc_ly[vi] = w2 * (lc_h[vy * 24u + vx] + lc_h[(vy + 4u) * 24u + vx])
                      + w1 * (lc_h[(vy + 1u) * 24u + vx] + lc_h[(vy + 3u) * 24u + vx])
                      + w0 * lc_h[(vy + 2u) * 24u + vx];
            vi = vi + 256u;
        }
        workgroupBarrier();
        let mean_fine = f32(lc_ly[(lid.y + 4u) * 24u + (lid.x + 4u)]);
        hi = lidx;
        while (hi < 384u) {
            let hx = hi & 15u;
            let hy = hi >> 4u;
            let r = hy * 24u + hx;
            lc_h[hi] = w2 * (lc_ly[r] + lc_ly[r + 8u])
                     + w1 * (lc_ly[r + 2u] + lc_ly[r + 6u])
                     + w0 * lc_ly[r + 4u];
            hi = hi + 256u;
        }
        workgroupBarrier();
        let mean_wide = f32(w2 * (lc_h[lid.y * 16u + lid.x] + lc_h[(lid.y + 8u) * 16u + lid.x])
                          + w1 * (lc_h[(lid.y + 2u) * 16u + lid.x] + lc_h[(lid.y + 6u) * 16u + lid.x])
                          + w0 * lc_h[(lid.y + 4u) * 16u + lid.x]);
        let det = 0.35 * (ly0 - mean_fine) + 0.65 * (ly0 - mean_wide);
        let gate = exp2(-(det * det) * 3.5622103);
        let t_sh = clamp((sh_knee - y0) * inv_sh_span, 0.0, 1.0);
        let j_eff = 1.0 + (sh_jac - 1.0) * select(0.0, t_sh * t_sh * (3.0 - 2.0 * t_sh), sh_jac > 1.01);
        let lc_var = max((lsc_est * params.denoise_params.x * y0 + lsc2 * params.denoise_params.y) * (j_eff * j_eff), 1e-7);
        let y0_2 = y0 * y0;
        let lc_damp = y0_2 / (y0_2 + max(lc_var * 18.0, 1e-5));
        let lc_ht = clamp((y0 - 0.85) * 1.3333334, 0.0, 1.0);
        let lc_hdr_damp = 1.0 - 0.75 * (lc_ht * lc_ht * (3.0 - 2.0 * lc_ht));
        let l_new = ly0 + det * params.local_contrast * gate * lc_damp * lc_hdr_damp;
        y_out = max(exp2(l_new) - 1e-4, 1e-4);
        if (do_psf) {
            workgroupBarrier();
        }
    }

    if (do_psf) {
        let pw0 = params.tca_red.x;
        let pw1 = params.tca_red.y;
        let pw2 = params.tca_red.z;
        let pw3 = params.tca_red.w;
        var hi = lidx;
        while (hi < 616u) {
            let hy = (hi * 2979u) >> 16u;
            let hx = hi - hy * 22u;
            let r = hy * 28u + hx;
            let h_sum = pw3 * (f32(lc_y[r]) + f32(lc_y[r + 6u]))
                      + pw2 * (f32(lc_y[r + 1u]) + f32(lc_y[r + 5u]))
                      + pw1 * (f32(lc_y[r + 2u]) + f32(lc_y[r + 4u]))
                      + pw0 * f32(lc_y[r + 3u]);
            lc_h[hi] = f16(clamp(h_sum, 1e-4, 65000.0));
            hi = hi + 256u;
        }
        workgroupBarrier();

        let base_px_i = i32(params.pad0 + wg.x * 16u) - 3;
        let base_py_i = i32(params.stripe_y + params.out_y_off + wg.y * 16u) - 3;
        var pi = lidx;
        while (pi < 484u) {
            let py = (pi * 2979u) >> 16u;
            let px = pi - py * 22u;
            let y_blur_n = max(
                pw3 * (f32(lc_h[py * 22u + px]) + f32(lc_h[(py + 6u) * 22u + px]))
              + pw2 * (f32(lc_h[(py + 1u) * 22u + px]) + f32(lc_h[(py + 5u) * 22u + px]))
              + pw1 * (f32(lc_h[(py + 2u) * 22u + px]) + f32(lc_h[(py + 4u) * 22u + px]))
              + pw0 * f32(lc_h[(py + 3u) * 22u + px]),
                1e-4
            );
            let y0_n = f32(lc_y[(py + 3u) * 28u + (px + 3u)]);
            let dx_n = f32(clamp(base_px_i + i32(px), 0, i32(params.width) - 1)) - cx_f;
            let dy_n = f32(clamp(base_py_i + i32(py), 0, i32(params.height) - 1)) - cy_f;
            let r2_n = clamp((dx_n * dx_n + dy_n * dy_n) * inv_r2_max, 0.0, 1.0);
            let lsc_n = max(mix(g_center, g_corner, r2_n), 1.0);
            let t_sh_n = clamp((sh_knee - y0_n) * inv_sh_span, 0.0, 1.0);
            let j_eff_n = 1.0 + (sh_jac - 1.0) * select(0.0, t_sh_n * t_sh_n * (3.0 - 2.0 * t_sh_n), sh_jac > 1.01);
            let k_damp_n = max((lsc_n * params.denoise_params.x * y0_n + (lsc_n * lsc_n) * params.denoise_params.y) * (6.0 * j_eff_n * j_eff_n), 1e-5);
            let y0_n2 = y0_n * y0_n;
            let hdr_t = clamp((1.25 - y0_n) * 2.5, 0.0, 1.0);
            let hdr_damp = hdr_t * hdr_t * (3.0 - 2.0 * hdr_t);
            let damp_n = (y0_n2 / (y0_n2 + k_damp_n)) * hdr_damp;
            let ratio_raw_n = clamp(y0_n / y_blur_n, 0.5, 2.0);
            lc_ly[pi] = f16(1.0 + (ratio_raw_n - 1.0) * damp_n);
            pi = pi + 256u;
        }
        workgroupBarrier();

        let pw0_h = f16(pw0);
        let pw1_h = f16(pw1);
        let pw2_h = f16(pw2);
        let pw3_h = f16(pw3);
        var ahi = lidx;
        while (ahi < 352u) {
            let hx = ahi & 15u;
            let hy = ahi >> 4u;
            let r = hy * 22u + hx;
            let ah_sum = pw3_h * (lc_ly[r] + lc_ly[r + 6u])
                       + pw2_h * (lc_ly[r + 1u] + lc_ly[r + 5u])
                       + pw1_h * (lc_ly[r + 2u] + lc_ly[r + 4u])
                       + pw0_h * lc_ly[r + 3u];
            lc_h[ahi] = clamp(ah_sum, 0.25h, 4.0h);
            ahi = ahi + 256u;
        }
        workgroupBarrier();

        let rl_corr_h = pw3_h * (lc_h[lid.y * 16u + lid.x] + lc_h[(lid.y + 6u) * 16u + lid.x])
                      + pw2_h * (lc_h[(lid.y + 1u) * 16u + lid.x] + lc_h[(lid.y + 5u) * 16u + lid.x])
                      + pw1_h * (lc_h[(lid.y + 2u) * 16u + lid.x] + lc_h[(lid.y + 4u) * 16u + lid.x])
                      + pw0_h * lc_h[(lid.y + 3u) * 16u + lid.x];
        let gain_psf = clamp(f32(rl_corr_h), 0.6, 1.65);
        var nb_min = y0;
        var nb_max = y0;
        for (var ny = 5u; ny <= 7u; ny = ny + 1u) {
            let r_off = (lid.y + ny) * 28u + lid.x;
            for (var nx = 5u; nx <= 7u; nx = nx + 1u) {
                let nv = f32(lc_y[r_off + nx]);
                nb_min = min(nb_min, nv);
                nb_max = max(nb_max, nv);
            }
        }
        let dy_range = nb_max - nb_min;
        let y_psf_c = clamp(y0 * gain_psf, max(nb_min - 0.025 * dy_range, 1e-4), nb_max + 0.025 * dy_range + 1e-4);
        let psf_eff = clamp(params.psf_strength * (1.0 + 0.28 * r2_full), 0.0, 1.0);
        y_out = y_out * (1.0 + (y_psf_c / max(y0, 1e-4) - 1.0) * psf_eff);
    }

    if (!is_active) {
        return;
    }
    let rgb = unpack_rgb(my_pk);
    let gain = clamp(y_out / max(y0, 1e-4), 0.25, 4.0);
    let t_d = clamp(y0 * 500.0, 0.0, 1.0);
    let gain_s = mix(1.0, gain, t_d * t_d * (3.0 - 2.0 * t_d));
    dst_rgb[yl * sw + xl] = pack_rgb(rgb * gain_s);
}
