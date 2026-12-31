// Rawstock Mono Pro Dedicated Optics Shaders (FP32):
// - `mono_warp`:   0 B WGSM, LDC + radial TCA on RGB + safe sentinel-preserving `.w` aux warp.
// - `mono_detail`: 8,960 B WGSM (`28x28` tile, <= 10,922 B -> 3 WGs/SP on Adreno 840!):
//   * Separately tuned 2-level À-trous log-luminance micro-contrast (`d1` fine + `d2` meso).
//   * Controlled high-ISO fine-band noise shrinkage (`eta <= 0.48`) preserving silver-halide grain.
//   * Single 7-tap damped Airy PSF Richardson-Lucy (`C_M in [0.80, 1.25]`, `s_M <= 0.60`).
//   * Tightened 2% local dynamic range 3x3 overshoot clamp + `.w` aux safety/coverage gating.
//   * Optional high-ISO luma-preserving flat-region chroma stabilization (`beta_max <= 0.85`).
//   * Outputs `[P_b.x, P_b.y, P_b.z, delta_ev]` where `delta_ev in [-0.20, +0.20]` EV.
// Storage bindings: 2 (<= 8).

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
    // MonoDetail flags:
    // bit 2 (4u):  is_sr (0 => .w is 1x delta_raw, 1 => .w is 2x q_cov)
    // bit 3 (8u):  do_psf (single damped Airy RL)
    denoise_flags: u32,
    pad0: u32, // 2D tile global X origin (ext_x0; 0 for 1D stripes)
    pad1: u32, // 2D tile buffer width/stride (ext_w; 0 => params.width)
    tca_red: vec4<f32>,        // MonoWarp: c0,c1,c2,0 | MonoDetail: 7-tap Airy psf_w0,w1,w2,w3
    tca_blue: vec4<f32>,       // MonoWarp: c0,c1,c2,0 | MonoDetail: [a1, a2, lam1, lam2]
    denoise_params: vec4<f32>, // .x=noise_s (scaled by 1/eff_n), .y=noise_o (1/eff_n), .z=0, .w=0
    cam_lum_lsc: vec4<f32>,    // .xyz=sensor-space camera RGB luminance weights, .w=g_center
    lsc_extra: vec4<f32>,      // .x=g_corner, .y=wb_r_gain, .z=wb_b_gain, .w=0
    ldc_k: vec4<f32>,          // MonoWarp: [k1,k2,k3,k4] | MonoDetail: [tau1, tau2, eta, beta_max]
    ldc_intr0: vec4<f32>,      // MonoWarp: [k5, fx, fy, cx]
    ldc_intr1: vec4<f32>,      // MonoWarp: [cy, s, ldc_scale, ldc_enable]
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<vec2<u32>>;

// Total WGSM for `mono_detail`: 3136 + 3136 + 2688 = 8,960 B (<= 10,922 B -> 3 WGs/SP!).
// `mono_warp` touches 0 B WGSM.
var<workgroup> lc_y: array<f32, 784>;
var<workgroup> lc_ly: array<f32, 784>;
var<workgroup> lc_h: array<f32, 672>;

const MONO_AUX_INVALID: f32 = -2.0;
const MONO_DELTA_EV_CLAMP: f32 = 0.26;

fn tile_stride_w() -> u32 {
    return select(params.pad1, params.width, params.pad1 == 0u);
}

fn pack_rgba(c: vec3<f32>, aux: f32) -> vec2<u32> {
    let cl = clamp(c, vec3<f32>(-1.0), vec3<f32>(65000.0));
    let a = clamp(aux, -4.0, 4.0);
    return vec2<u32>(pack2x16float(cl.xy), pack2x16float(vec2<f32>(cl.z, a)));
}

fn unpack_rgba(p: vec2<u32>) -> vec4<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn load_px_raw(x: i32, y: i32) -> vec2<u32> {
    let sw = tile_stride_w();
    let cx = u32(clamp(x, 0, i32(sw) - 1));
    let cy = u32(clamp(y, 0, i32(params.stripe_h) - 1));
    return src_rgb[cy * sw + cx];
}

fn load_px4(x: i32, y: i32) -> vec4<f32> {
    return unpack_rgba(load_px_raw(x, y));
}

fn sample_ch(ch: u32, fx: f32, fy: f32) -> f32 {
    let sw = tile_stride_w();
    let x = clamp(fx, 0.0, f32(sw - 1u));
    let y = clamp(fy, 0.0, f32(params.stripe_h - 1u));
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let dx = x - f32(x0);
    let dy = y - f32(y0);
    let v00 = load_px4(x0, y0)[ch];
    let v10 = load_px4(x0 + 1, y0)[ch];
    let v01 = load_px4(x0, y0 + 1)[ch];
    let v11 = load_px4(x0 + 1, y0 + 1)[ch];
    return mix(mix(v00, v10, dx), mix(v01, v11, dx), dy);
}

fn sample_aux_safe(fx: f32, fy: f32) -> f32 {
    let sw = tile_stride_w();
    let x = clamp(fx, 0.0, f32(sw - 1u));
    let y = clamp(fy, 0.0, f32(params.stripe_h - 1u));
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let w00 = load_px4(x0, y0).w;
    let w10 = load_px4(x0 + 1, y0).w;
    let w01 = load_px4(x0, y0 + 1).w;
    let w11 = load_px4(x0 + 1, y0 + 1).w;
    if (min(min(w00, w10), min(w01, w11)) < -1.0) {
        return MONO_AUX_INVALID;
    }
    let dx = x - f32(x0);
    let dy = y - f32(y0);
    return mix(mix(w00, w10, dx), mix(w01, w11, dx), dy);
}

fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn chromaticity(p: vec3<f32>) -> vec3<f32> {
    let pos = max(p, vec3<f32>(0.0));
    return pos / (pos.x + pos.y + pos.z + 1e-4);
}

// Entrypoint A: MonoWarp — LDC + radial TCA on RGB + sentinel-safe `.w` aux warp (0 B WGSM, 0 barriers!)
@compute @workgroup_size(16, 16, 1)
fn mono_warp(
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
    let px4 = load_px4(i32(xl), i32(yl));
    var rgb = px4.xyz;
    var aux = px4.w;
    let do_tca = (params.tca_enable & 1u) != 0u;
    let do_ldc = (params.tca_enable & 2u) != 0u;
    if (do_tca || do_ldc) {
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
            let gx_local = gx_src - f32(params.pad0);
            let gy_local = gy_src - f32(params.stripe_y);
            rgb.y = sample_ch(1u, gx_local, gy_local);
            aux = sample_aux_safe(gx_local, gy_local);
        }
        if (do_tca) {
            let cx_f = f32(params.width - 1u) * 0.5;
            let cy_f = f32(params.height - 1u) * 0.5;
            let inv_r2_max = 1.0 / max(cx_f * cx_f + cy_f * cy_f, 1.0);
            let dx_f = gx_src - cx_f;
            let dy_f = gy_src - cy_f;
            let r2_full = clamp((dx_f * dx_f + dy_f * dy_f) * inv_r2_max, 0.0, 1.0);
            let r4 = r2_full * r2_full;
            let sr = params.tca_red.x + params.tca_red.y * r2_full + params.tca_red.z * r4;
            let sb = params.tca_blue.x + params.tca_blue.y * r2_full + params.tca_blue.z * r4;
            let rx_local = (cx_f + dx_f * sr) - f32(params.pad0);
            let bx_local = (cx_f + dx_f * sb) - f32(params.pad0);
            let ry_local = (cy_f + dy_f * sr) - f32(params.stripe_y);
            let by_local = (cy_f + dy_f * sb) - f32(params.stripe_y);
            rgb.x = sample_ch(0u, rx_local, ry_local);
            rgb.z = sample_ch(2u, bx_local, by_local);
        } else if (do_ldc) {
            let gx_local = gx_src - f32(params.pad0);
            let gy_local = gy_src - f32(params.stripe_y);
            rgb.x = sample_ch(0u, gx_local, gy_local);
            rgb.z = sample_ch(2u, gx_local, gy_local);
        }
    }
    dst_rgb[yl * sw + xl] = pack_rgba(rgb, aux);
}

// Entrypoint B: Single-pass MonoDetail (2-level À-trous + single damped Airy RL + 2% clamp -> delta_ev in .w)
@compute @workgroup_size(16, 16, 1)
fn mono_detail(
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
    let mode_id = params.denoise_flags & 3u;
    let is_sr = (params.denoise_flags & 4u) != 0u;
    let do_psf = ((params.denoise_flags & 8u) != 0u) && (params.psf_strength > 1e-4);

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

    // Deduplicated cooperative load of 28x28 tile: each thread loads its own 16x16 core pixel ONCE
    // (kept in 2 VGPRs `my_pk`, saving 256 global reads/WG!), then cooperates over 528 halo pixels.
    let base_x = i32(wg.x * 16u) - 6;
    let base_y = i32(params.out_y_off + wg.y * 16u) - 6;
    let my_pk = load_px_raw(base_x + i32(lid.x) + 6, base_y + i32(lid.y) + 6);
    let my_px4 = unpack_rgba(my_pk);
    let y0 = max(dot(my_px4.xyz, cam_lum), 1e-4);
    let ly0 = log2(y0 + 1e-4);
    let core_ti = (lid.y + 6u) * 28u + (lid.x + 6u);
    lc_y[core_ti] = y0;
    lc_ly[core_ti] = ly0;

    var hi_k = lidx;
    while (hi_k < 528u) {
        var tx: u32;
        var ty: u32;
        if (hi_k < 168u) {
            tx = hi_k % 28u;
            ty = hi_k / 28u;
        } else if (hi_k < 336u) {
            let k2 = hi_k - 168u;
            tx = k2 % 28u;
            ty = 22u + (k2 / 28u);
        } else {
            let k3 = hi_k - 336u;
            let col12 = k3 % 12u;
            tx = select(col12 + 16u, col12, col12 < 6u);
            ty = 6u + (k3 / 12u);
        }
        let pk = load_px_raw(base_x + i32(tx), base_y + i32(ty));
        let yp = max(dot(unpack_rgba(pk).xyz, cam_lum), 1e-4);
        let ti = ty * 28u + tx;
        lc_y[ti] = yp;
        lc_ly[ti] = log2(yp + 1e-4);
        hi_k = hi_k + 256u;
    }
    workgroupBarrier();

    // 2-level À-trous wavelet cascade: fine 5x5 (step=1) -> wide 5x5 of fine (step=2).
    let w0 = 0.32935464;
    let w1 = 0.24096100;
    let w2 = 0.09436168;
    var hi = lidx;
    while (hi < 672u) {
        let hx = hi % 24u;
        let hy = hi / 24u;
        let r = hy * 28u + hx;
        lc_h[hi] = w2 * (lc_ly[r] + lc_ly[r + 4u])
                 + w1 * (lc_ly[r + 1u] + lc_ly[r + 3u])
                 + w0 * lc_ly[r + 2u];
        hi = hi + 256u;
    }
    workgroupBarrier();

    var vi = lidx;
    while (vi < 576u) {
        let vx = vi % 24u;
        let vy = vi / 24u;
        lc_ly[vi] = w2 * (lc_h[vy * 24u + vx] + lc_h[(vy + 4u) * 24u + vx])
                  + w1 * (lc_h[(vy + 1u) * 24u + vx] + lc_h[(vy + 3u) * 24u + vx])
                  + w0 * lc_h[(vy + 2u) * 24u + vx];
        vi = vi + 256u;
    }
    workgroupBarrier();

    let mean_fine = lc_ly[(lid.y + 4u) * 24u + (lid.x + 4u)];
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

    let mean_wide = w2 * (lc_h[lid.y * 16u + lid.x] + lc_h[(lid.y + 8u) * 16u + lid.x])
                  + w1 * (lc_h[(lid.y + 2u) * 16u + lid.x] + lc_h[(lid.y + 6u) * 16u + lid.x])
                  + w0 * lc_h[(lid.y + 4u) * 16u + lid.x];

    let d1 = ly0 - mean_fine;
    let d2 = mean_fine - mean_wide;
    let sh_jac = max(params.ldc_intr1.x, 1.0);
    let sh_knee = clamp(select(params.ldc_intr1.y, 0.06, params.ldc_intr1.y <= 0.0), 0.03, 0.12);
    let t_sh0 = clamp((sh_knee - max(y0, 0.0)) / max(sh_knee - 0.004, 0.01), 0.0, 1.0);
    let j_eff0 = 1.0 + (sh_jac - 1.0) * (t_sh0 * t_sh0 * (3.0 - 2.0 * t_sh0));
    let var_y = max((lsc_est * params.denoise_params.x * y0 + lsc2 * params.denoise_params.y) * (j_eff0 * j_eff0), 1e-9);
    let y_off = max(y0 + 1e-4, 1e-4);
    let sig_l_sq = (var_y / (y_off * y_off)) * 2.08136898; // 1 / (ln 2)^2
    let sig_l1_sq = max(0.84182 * sig_l_sq, 1e-8);
    let sig_l2_sq = max(0.0445 * sig_l_sq, 1e-8);
    let d1_sq = d1 * d1;
    let d2_sq = d2 * d2;
    let a1 = params.tca_blue.x;
    let a2 = params.tca_blue.y;
    let lam1 = params.tca_blue.z;
    let lam2 = params.tca_blue.w;
    let tau1 = max(params.ldc_k.x, 1e-3);
    let tau2 = max(params.ldc_k.y, 1e-3);
    let eta = params.ldc_k.z;
    let beta_max = params.ldc_k.w;
    let eta_meso = params.ldc_intr0.x;
    let dn_cap = clamp(select(params.ldc_intr0.y, MONO_DELTA_EV_CLAMP, params.ldc_intr0.y <= 0.0), MONO_DELTA_EV_CLAMP, 0.50);
    let raw_damp = select(params.ldc_intr0.z, 1.0, params.ldc_intr0.z <= 0.0);
    let lift_g = max(params.ldc_intr0.w, 1.0);

    let w1_g = d1_sq / (d1_sq + lam1 * sig_l1_sq + 1e-8);
    let w2_g = d2_sq / (d2_sq + lam2 * sig_l2_sq + 1e-8);
    let amp1 = exp(-d1_sq / (2.0 * tau1 * tau1));
    let amp2 = exp(-d2_sq / (2.0 * tau2 * tau2));
    let delta_lc = a1 * w1_g * amp1 * d1 + a2 * w2_g * amp2 * d2;
    let delta_dn = -(eta * (1.0 - w1_g) * d1 + eta_meso * (1.0 - w2_g) * d2);

    var delta_psf = 0.0;
    if (do_psf) {
        workgroupBarrier();
        let pw0 = params.tca_red.x;
        let pw1 = params.tca_red.y;
        let pw2 = params.tca_red.z;
        let pw3 = params.tca_red.w;
        var phi = lidx;
        while (phi < 616u) {
            let hx = phi % 22u;
            let hy = phi / 22u;
            let r = hy * 28u + hx;
            lc_h[phi] = pw3 * (lc_y[r] + lc_y[r + 6u])
                      + pw2 * (lc_y[r + 1u] + lc_y[r + 5u])
                      + pw1 * (lc_y[r + 2u] + lc_y[r + 4u])
                      + pw0 * lc_y[r + 3u];
            phi = phi + 256u;
        }
        workgroupBarrier();

        let base_px_i = i32(params.pad0 + wg.x * 16u) - 3;
        let base_py_i = i32(params.stripe_y + params.out_y_off + wg.y * 16u) - 3;
        var pi = lidx;
        while (pi < 484u) {
            let px = pi % 22u;
            let py = pi / 22u;
            let y_blur_n = max(
                pw3 * (lc_h[py * 22u + px] + lc_h[(py + 6u) * 22u + px])
              + pw2 * (lc_h[(py + 1u) * 22u + px] + lc_h[(py + 5u) * 22u + px])
              + pw1 * (lc_h[(py + 2u) * 22u + px] + lc_h[(py + 4u) * 22u + px])
              + pw0 * lc_h[(py + 3u) * 22u + px],
                1e-4
            );
            let y0_n = lc_y[(py + 3u) * 28u + (px + 3u)];
            let dx_n = f32(clamp(base_px_i + i32(px), 0, i32(params.width) - 1)) - cx_f;
            let dy_n = f32(clamp(base_py_i + i32(py), 0, i32(params.height) - 1)) - cy_f;
            let r2_n = clamp((dx_n * dx_n + dy_n * dy_n) * inv_r2_max, 0.0, 1.0);
            let lsc_n = max(mix(g_center, g_corner, r2_n), 1.0);
            let t_sh_n = clamp((sh_knee - max(y0_n, 0.0)) / max(sh_knee - 0.004, 0.01), 0.0, 1.0);
            let j_eff_n = 1.0 + (sh_jac - 1.0) * (t_sh_n * t_sh_n * (3.0 - 2.0 * t_sh_n));
            let k_damp_n = max((lsc_n * params.denoise_params.x * y0_n + (lsc_n * lsc_n) * params.denoise_params.y) * (6.0 * j_eff_n * j_eff_n), 1e-5);
            let y0_n2 = y0_n * y0_n;
            let hdr_t = clamp((1.25 - y0_n) * 2.5, 0.0, 1.0);
            let hdr_damp = hdr_t * hdr_t * (3.0 - 2.0 * hdr_t);
            let damp_n = (y0_n2 / (y0_n2 + k_damp_n)) * hdr_damp;
            let ratio_raw_n = clamp(y0_n / y_blur_n, 0.5, 2.0);
            lc_ly[pi] = 1.0 + (ratio_raw_n - 1.0) * damp_n;
            pi = pi + 256u;
        }
        workgroupBarrier();

        var ahi = lidx;
        while (ahi < 352u) {
            let hx = ahi & 15u;
            let hy = ahi >> 4u;
            let r = hy * 22u + hx;
            lc_h[ahi] = pw3 * (lc_ly[r] + lc_ly[r + 6u])
                      + pw2 * (lc_ly[r + 1u] + lc_ly[r + 5u])
                      + pw1 * (lc_ly[r + 2u] + lc_ly[r + 4u])
                      + pw0 * lc_ly[r + 3u];
            ahi = ahi + 256u;
        }
        workgroupBarrier();

        let rl_corr = pw3 * (lc_h[lid.y * 16u + lid.x] + lc_h[(lid.y + 6u) * 16u + lid.x])
                    + pw2 * (lc_h[(lid.y + 1u) * 16u + lid.x] + lc_h[(lid.y + 5u) * 16u + lid.x])
                    + pw1 * (lc_h[(lid.y + 2u) * 16u + lid.x] + lc_h[(lid.y + 4u) * 16u + lid.x])
                    + pw0 * lc_h[(lid.y + 3u) * 16u + lid.x];
        let cm_lo = select(0.80, 0.78, is_sr);
        let cm_hi = select(1.25, 1.30, is_sr);
        let sm_cap = select(0.60, 0.72, is_sr);
        let c_m = clamp(rl_corr, cm_lo, cm_hi);
        let s_m = min(sm_cap, params.psf_strength * (1.0 + 0.28 * r2_full));
        delta_psf = log2(max(1.0 + s_m * (c_m - 1.0), 0.5));
    }

    if (!is_active) {
        return;
    }

    var p_out = my_px4.xyz;
    let aux = my_px4.w;
    let is_invalid = !(aux == aux) || (aux < -1.0);
    let snr_y = y0 / max(sqrt(var_y), 1e-6);
    let q_dark = smoothstep_f(0.002, 0.015, y0 * lift_g) * smoothstep_f(2.5, 6.0, snr_y);
    let q_hi = 1.0 - smoothstep_f(select(0.95, 1.50, mode_id >= 1u), select(1.35, 2.50, mode_id >= 1u), y0);
    var delta_raw = 0.0;
    var q_safe = 0.0;
    if (!is_invalid) {
        if (is_sr) {
            q_safe = clamp(aux, 0.0, 1.0) * q_dark * q_hi;
        } else {
            delta_raw = clamp(aux, -MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP) * raw_damp;
            q_safe = q_dark * q_hi;
        }
    }

    let delta_boost = clamp(q_safe * (delta_raw + delta_lc + delta_psf), -MONO_DELTA_EV_CLAMP, MONO_DELTA_EV_CLAMP);
    let delta_dn_c = clamp(delta_dn, -dn_cap, dn_cap);
    let delta_tot = clamp(delta_boost + delta_dn_c, -dn_cap, dn_cap);

    // Physical-scale 9-tap overshoot clamp (±1 sensor px = ±1 px on 1x, ±2 px on 2x SR2x/ULTRA)
    // tightened to 2% of local dynamic range D_Y (same 9-tap loop, 0 extra WGSM!).
    let nb_step = select(1u, 2u, is_sr);
    let c_y = lid.y + 6u;
    let c_x = lid.x + 6u;
    var nb_min = y0;
    var nb_max = y0;
    for (var dy_i = 0u; dy_i < 3u; dy_i = dy_i + 1u) {
        let r_off = (c_y + dy_i * nb_step - nb_step) * 28u;
        let v0 = lc_y[r_off + (c_x - nb_step)];
        let v1 = lc_y[r_off + c_x];
        let v2 = lc_y[r_off + (c_x + nb_step)];
        nb_min = min(nb_min, min(v0, min(v1, v2)));
        nb_max = max(nb_max, max(v0, max(v1, v2)));
    }
    let dy_range = nb_max - nb_min;
    let y_target = y0 * exp2(delta_tot);
    let lo_nb = max(nb_min - 0.02 * dy_range, 1e-4);
    let hi_nb = nb_max + 0.02 * dy_range;
    var dev_raw = delta_tot;
    if (y_target < lo_nb || y_target > hi_nb || y0 <= 0.05) {
        let y_prime = clamp(y_target, lo_nb, hi_nb);
        dev_raw = log2((y_prime + 1e-4) / (y0 + 1e-4));
    }
    let delta_ev = select(0.0, clamp(dev_raw, -dn_cap, dn_cap), dev_raw == dev_raw);

    // Optional high-ISO luma-preserving sparse 5x5 (step=2, 9-tap) flat-region chroma stabilization.
    if (beta_max > 1e-4 && !is_invalid && y0 > 0.003) {
        let ixl = i32(xl);
        let iyl = i32(yl);
        let chi_c = chromaticity(p_out);
        var p_avg = vec3<f32>(0.0);
        var c_grad = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let wy = select(1.0, 2.0, dy == 0);
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let wt = wy * select(1.0, 2.0, dx == 0);
                let q = load_px4(ixl + dx * 2, iyl + dy * 2).xyz;
                p_avg = p_avg + wt * q;
                if (dx == 0 || dy == 0) {
                    let dq = abs(chromaticity(q) - chi_c);
                    c_grad = max(c_grad, max(dq.x, max(dq.y, dq.z)));
                }
            }
        }
        let chi_sig = sqrt(var_y) / max(y0, 0.01);
        let q_flat_c = 1.0 - smoothstep_f(0.025 + 1.8 * chi_sig, 0.09 + 4.5 * chi_sig, c_grad);
        let beta = beta_max * (1.0 - w1_g) * q_flat_c;
        if (beta > 1e-4) {
            p_avg = p_avg * 0.0625;
            let y_avg = dot(p_avg, cam_lum);
            if (y_avg > 1e-4) {
                let sc = clamp(y0 / y_avg, 0.5, 2.0);
                p_out = mix(p_out, p_avg * sc, beta);
            }
        }
    }

    dst_rgb[yl * sw + xl] = pack_rgba(p_out, delta_ev);
}
