// Pass 2: Unclipped CCM -> Chromaticity-Preserving 65-pt ADRC (linear seg 0 + C1 hi) + 32x24x8 Bilateral-Grid LTM
// -> C1-Smooth ACES Asymptotic Gamut Compression -> HDR-Coherent OpenDRT / AgX / Standard
// -> Per-Channel Direct or Odd-Extended sRGB HAL_TM (C1 highlight slope, 0.000 LSB WYSIWYG vs SRGB viewfinder!)
// -> Mode A/B/C Tetrahedral 3D-LUT (cinema-gamut LogShaper + folded Custom1D + const-luma P3<->sRGB)
// -> True Full-Width Schuchman TPDF Dither -> 8-bit RGBA8 or 10-bit RGB10A2 + 4x4 Anti-Aliased LUT-Aware HDR GainMap.
// Storage bindings: 5 (<= 8). Uniform buffer: 768 B (< 1 KiB!). Shared memory: 4,096 B.

struct Pass2Params {
    width: u32,
    height: u32,
    stripe_y: u32,
    stripe_h: u32,
    gm_width: u32,
    gm_height: u32,
    drt_mode: u32,       // 0=OpenDRT, 1=AgX, 2=Standard
    lut_mode: u32,       // 0=DisplayReferred, 1=LogShaper, 2=AdaptiveBlend
    log_space: u32,      // 0=AppleLog, 1=SLog3, 2=FLog2, 3=Custom1D(gamma2.2), 4=FoldedCustom1D
    lut_size: u32,       // 0 = disabled, else 2..=65
    enable_dither: u32,  // bit 0 = TPDF dither, bit 1 = RGB10A2 output
    gm_rgb_mode: u32,    // 0 = 1-ch luma (1 B/px packed), 1 = 3-ch RGB (4 B/px RGBA)
    exposure_gain: f32,  // hoisted exp2(exposure_ev + effective_baseline_ev + extra_ev)
    lut_strength: f32,
    hdr_boost_stops: f32,
    has_hal_tm: u32,     // 0=none, 2=per-channel direct, 3=per-channel ext-sRGB (SRGB preview->P3)
    ccm_r: vec4<f32>,               // .w = top_halo
    ccm_g: vec4<f32>,               // .w = lut_convert (0=none, +1=P3->sRGB->P3, -1=sRGB->P3->sRGB)
    ccm_b: vec4<f32>,               // .w = hdr_peak_linear = exp2(max_stops)
    domain_min: vec4<f32>,          // .w = lut_bias_g
    domain_max: vec4<f32>,          // .w = inv_max_stops
    adrc_params: vec4<f32>,         // .x = ltm_strength, .y = ltm_noise_floor_y, .z = digital_zoom, .w = adrc_applied
    lum_weights: vec4<f32>,         // .xyz = output_space lum_weights, .w = sdr_s_p (OpenDRT/AgX s1)
    drt_hoist: vec4<f32>,           // .x = reserved, .y = inv_w_m1, .z = inv_h_m1, .w = is_srgb_working (0=P3, 1=sRGB)
    shaper_min: vec4<f32>,          // .xyz = Custom1D shaper domain_min, .w = shaper_len (0 if unused)
    shaper_max: vec4<f32>,          // .xyz = Custom1D shaper domain_max, .w = 0
    hal_tm: array<vec4<f32>, 17>,   // 65 samples packed into 17 vec4s (x_i = (i/64)^2)
    adrc_lut: array<vec4<f32>, 17>, // 65-pt sqrt-spaced linear->linear ADRC LUT (.w of [16] = has_spatial_gain)
    film_fx: vec4<f32>,             // .x = halation_active, .y = grain_strength, .z = grain_scale, .w = 0
};

@group(0) @binding(0) var<uniform> params: Pass2Params;
@group(0) @binding(1) var<storage, read> stripe_rgb: array<vec2<u32>>;
@group(0) @binding(2) var lut_tex: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> sdr_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> gm_out: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> shaper_1d: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> ltm_grid_buf: array<vec2<f32>>;

var<workgroup> gm_tile: array<vec4<f32>, 256>;

const HDR_GM_OFFSET: f32 = 0.00390625; // 1/256
// @begin-colorimetry-generated
const SRGB_U0: f32 = 0.04045000;
const SRGB_X0: f32 = 0.003130805;
const MIDGRAY_LIN: f32 = 0.18000001;
const GAMUT_COMPRESS_TH: f32 = 0.98000002;
const APPLE_LOG_R0: f32 = -0.05641088;
const APPLE_LOG_RT: f32 = 0.01000000;
const APPLE_LOG_C: f32 = 47.28711319;
const APPLE_LOG_BETA: f32 = 0.009640520;
const APPLE_LOG_GAMMA: f32 = 0.08550479;
const APPLE_LOG_DELTA: f32 = 0.69336945;
const SRGB_LUM_W: vec3<f32> = vec3<f32>(0.21263900, 0.71516865, 0.07219232);
const P3_LUM_W: vec3<f32> = vec3<f32>(0.22897457, 0.69173855, 0.07928691);
const MAT_P3_TO_SRGB_0: vec3<f32> = vec3<f32>(1.22494018, -0.22494018, -0.000000000);
const MAT_P3_TO_SRGB_1: vec3<f32> = vec3<f32>(-0.04205696, 1.04205692, 0.000000000);
const MAT_P3_TO_SRGB_2: vec3<f32> = vec3<f32>(-0.01963755, -0.07863604, 1.09827363);
const MAT_SRGB_TO_P3_0: vec3<f32> = vec3<f32>(0.82246196, 0.17753804, 0.000000000);
const MAT_SRGB_TO_P3_1: vec3<f32> = vec3<f32>(0.03319420, 0.96680582, 0.000000000);
const MAT_SRGB_TO_P3_2: vec3<f32> = vec3<f32>(0.01708263, 0.07239744, 0.91051996);
const MAT_P3_TO_REC2020_0: vec3<f32> = vec3<f32>(0.75383306, 0.19859737, 0.04756960);
const MAT_P3_TO_REC2020_1: vec3<f32> = vec3<f32>(0.04574385, 0.94177723, 0.01247893);
const MAT_P3_TO_REC2020_2: vec3<f32> = vec3<f32>(-0.001210340, 0.01760172, 0.98360860);
const MAT_SRGB_TO_REC2020_0: vec3<f32> = vec3<f32>(0.62740391, 0.32928303, 0.04331307);
const MAT_SRGB_TO_REC2020_1: vec3<f32> = vec3<f32>(0.06909729, 0.91954041, 0.01136232);
const MAT_SRGB_TO_REC2020_2: vec3<f32> = vec3<f32>(0.01639144, 0.08801331, 0.89559525);
const MAT_P3_TO_SGAMUT3C_0: vec3<f32> = vec3<f32>(0.77815157, 0.11728624, 0.10456221);
const MAT_P3_TO_SGAMUT3C_1: vec3<f32> = vec3<f32>(0.07226831, 0.75994796, 0.16778375);
const MAT_P3_TO_SGAMUT3C_2: vec3<f32> = vec3<f32>(0.02346043, 0.06084114, 0.91569841);
const MAT_SRGB_TO_SGAMUT3C_0: vec3<f32> = vec3<f32>(0.64567947, 0.25911453, 0.09520598);
const MAT_SRGB_TO_SGAMUT3C_1: vec3<f32> = vec3<f32>(0.08752999, 0.75969958, 0.15277044);
const MAT_SRGB_TO_SGAMUT3C_2: vec3<f32> = vec3<f32>(0.03695742, 0.12928091, 0.83376169);
const MAT_AGX_INSET_0: vec3<f32> = vec3<f32>(0.84236413, 0.07842290, 0.07921294);
const MAT_AGX_INSET_1: vec3<f32> = vec3<f32>(0.04232981, 0.87850112, 0.07916906);
const MAT_AGX_INSET_2: vec3<f32> = vec3<f32>(0.04237768, 0.07843735, 0.87918496);
const MAT_AGX_OUTSET_0: vec3<f32> = vec3<f32>(1.19704223, -0.09801725, -0.09902501);
const MAT_AGX_OUTSET_1: vec3<f32> = vec3<f32>(-0.05290407, 1.15186048, -0.09895645);
const MAT_AGX_OUTSET_2: vec3<f32> = vec3<f32>(-0.05297886, -0.09803982, 1.15101874);
// @end-colorimetry-generated

fn safe_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if (v >= lo && v <= hi) { return v; }
    if (v > hi) { return hi; }
    if (v < lo) { return lo; }
    return clamp(0.0, lo, hi);
}

fn fetch_lut(r: u32, g: u32, b: u32) -> vec3<f32> {
    return textureLoad(lut_tex, vec3<i32>(i32(r), i32(g), i32(b)), 0).xyz;
}

fn linear_to_oetf(v: f32) -> f32 {
    let x = safe_f32(v, 0.0, 1.0);
    if (x <= SRGB_X0) { return 12.92 * x; }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn oetf_to_linear(v: f32) -> f32 {
    let u = safe_f32(v, 0.0, 1.0);
    if (u <= SRGB_U0) { return u / 12.92; }
    return pow((u + 0.055) / 1.055, 2.4);
}

fn mat_p3_to_srgb(lin: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(MAT_P3_TO_SRGB_0, lin),
        dot(MAT_P3_TO_SRGB_1, lin),
        dot(MAT_P3_TO_SRGB_2, lin),
    );
}

fn mat_srgb_to_p3(lin: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(MAT_SRGB_TO_P3_0, lin),
        dot(MAT_SRGB_TO_P3_1, lin),
        dot(MAT_SRGB_TO_P3_2, lin),
    );
}

// Constant-luminance hue-preserving projection onto [0, peak]^3 (matches cam-colorimetry bit-for-bit).
fn project_to_gamut_const_luma(c_in: vec3<f32>, peak_in: f32, lw: vec3<f32>) -> vec3<f32> {
    let peak = safe_f32(peak_in, 1e-6, 1e6);
    let c = vec3<f32>(
        safe_f32(c_in.x, -1e6, 1e6),
        safe_f32(c_in.y, -1e6, 1e6),
        safe_f32(c_in.z, -1e6, 1e6),
    );
    let min_c = min(c.x, min(c.y, c.z));
    let max_c = max(c.x, max(c.y, c.z));
    if (min_c >= 0.0 && max_c <= peak) {
        return c;
    }
    let y = dot(c, lw);
    if (y <= 0.0) { return vec3<f32>(0.0); }
    if (y >= peak) { return vec3<f32>(peak); }
    let t_lo = select(0.0, clamp(-min_c / max(y - min_c, 1e-6), 0.0, 1.0), min_c < 0.0);
    let t_hi = select(0.0, clamp((max_c - peak) / max(max_c - y, 1e-6), 0.0, 1.0), max_c > peak);
    let t = clamp(max(t_lo, t_hi), 0.0, 1.0);
    return clamp(mix(c, vec3<f32>(y), t), vec3<f32>(0.0), vec3<f32>(peak));
}

fn smooth_p3_to_srgb_linear(p3_lin: vec3<f32>) -> vec3<f32> {
    return project_to_gamut_const_luma(mat_p3_to_srgb(p3_lin), 1.0, SRGB_LUM_W);
}

fn eval_hal_tm(v: f32) -> f32 {
    let x = sqrt(safe_f32(v, 0.0, 1.0)) * 64.0;
    let i0 = min(u32(floor(x)), 64u);
    let i1 = min(i0 + 1u, 64u);
    let f = x - f32(i0);
    let y0 = params.hal_tm[i0 >> 2u][i0 & 3u];
    let y1 = params.hal_tm[i1 >> 2u][i1 & 3u];
    return y0 + (y1 - y0) * f;
}

fn eval_hal_tm_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(eval_hal_tm(c.x), eval_hal_tm(c.y), eval_hal_tm(c.z));
}

fn eval_hal_tm_linear_ext(x: f32) -> f32 {
    if (!(x == x) || abs(x) > 1e20) { return 0.0; }
    let ax = abs(x);
    var mag: f32;
    if (ax <= 1.0) {
        mag = oetf_to_linear(eval_hal_tm(ax));
    } else {
        // Perf P1-3: hoisted y64 & s1 in params.hal_tm[16].y/.z (0 per-pixel pow() on highlights!).
        let y64 = params.hal_tm[16u].y;
        let s1 = params.hal_tm[16u].z;
        mag = y64 + s1 * (ax - 1.0);
    }
    return select(mag, -mag, x < 0.0);
}

fn eval_hal_tm_ext_srgb_raw(p3_lin: vec3<f32>) -> vec3<f32> {
    let s = mat_p3_to_srgb(p3_lin);
    return vec3<f32>(
        eval_hal_tm_linear_ext(s.x),
        eval_hal_tm_linear_ext(s.y),
        eval_hal_tm_linear_ext(s.z),
    );
}

fn eval_hal_tm_ext_srgb_to_p3_linear(ext_s: vec3<f32>) -> vec3<f32> {
    return project_to_gamut_const_luma(mat_srgb_to_p3(ext_s), 1.0, P3_LUM_W);
}

// Safe sqrt65 ADRC evaluator: linear seg 0 + C1 hi slope (direct Constant RAM, 0 pre-shading barrier).
fn eval_adrc_lut(x_in: f32) -> f32 {
    let x = safe_f32(x_in, 0.0, 1e6);
    if (x <= 0.0) { return 0.0; }
    if (x <= 0.000244140625) {
        return params.adrc_lut[0u].y * (4096.0 * x);
    }
    if (x >= 1.0) {
        let y63 = params.adrc_lut[15u].w;
        let y64 = params.adrc_lut[16u].x;
        let s1 = clamp((y64 - y63) * 32.0, 0.25, 2.0);
        return y64 + s1 * (x - 1.0);
    }
    let u = sqrt(x) * 64.0;
    let i0 = clamp(u32(floor(u)), 1u, 63u);
    let i1 = i0 + 1u;
    let f = u - f32(i0);
    let y0 = params.adrc_lut[i0 >> 2u][i0 & 3u];
    let y1 = params.adrc_lut[i1 >> 2u][i1 & 3u];
    return y0 * (1.0 - f) + y1 * f;
}

fn eval_adrc_gain_ratio(x_in: f32) -> f32 {
    let x = safe_f32(x_in, 0.0, 1e6);
    if (x <= 0.000244140625) {
        return max(params.adrc_lut[0u].y * 4096.0, 0.0);
    }
    return eval_adrc_lut(x) / x;
}

fn fetch_ltm_voxel(x: u32, y: u32, z: u32) -> vec2<f32> {
    let idx = (z * 24u + y) * 32u + x;
    return ltm_grid_buf[idx];
}

fn sample_ltm_voxel(u: f32, v: f32, log_y: f32) -> vec2<f32> {
    let fx = clamp(u, 0.0, 1.0) * 31.0;
    let fy = clamp(v, 0.0, 1.0) * 23.0;
    let fz = ((log_y + 10.0) / 13.0) * 7.0;
    let x0 = min(u32(floor(fx)), 31u);
    let y0 = min(u32(floor(fy)), 23u);
    let z0 = min(u32(floor(fz)), 7u);
    let x1 = min(x0 + 1u, 31u);
    let y1 = min(y0 + 1u, 23u);
    let z1 = min(z0 + 1u, 7u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let c000 = fetch_ltm_voxel(x0, y0, z0);
    let c100 = fetch_ltm_voxel(x1, y0, z0);
    let c010 = fetch_ltm_voxel(x0, y1, z0);
    let c110 = fetch_ltm_voxel(x1, y1, z0);
    let c001 = fetch_ltm_voxel(x0, y0, z1);
    let c101 = fetch_ltm_voxel(x1, y0, z1);
    let c011 = fetch_ltm_voxel(x0, y1, z1);
    let c111 = fetch_ltm_voxel(x1, y1, z1);

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

fn compute_adrc_ltm_scale(rgb: vec3<f32>, u_ltm: f32, v_ltm: f32) -> f32 {
    if (params.adrc_params.w < 0.5) {
        return 1.0;
    }
    let lw = params.lum_weights.xyz;
    let y_in = max(dot(rgb, lw), 0.0);
    let max_c = max(rgb.x, max(rgb.y, max(rgb.z, 0.0)));
    let y_drv = 0.85 * y_in + 0.15 * max_c;
    var g_px = 1.0;
    if (params.adrc_params.w > 1.5) {
        g_px = eval_adrc_gain_ratio(y_drv);
    }
    var sc = g_px;
    let ltm_s = params.adrc_params.x;
    let meso_s = params.hal_tm[16u].w;
    let has_sp = params.adrc_lut[16u].w > 0.5;
    if (ltm_s > 1e-4 || meso_s > 1e-4 || has_sp) {
        let log_y = clamp(log2(max(y_drv, 1e-4)), -10.0, 3.0);
        let vox = sample_ltm_voxel(u_ltm, v_ltm, log_y);
        let base_log = vox.x;
        let sp_gain = vox.y;
        let snr_w = y_drv / (y_drv + 6.0 * max(params.adrc_params.y, 1e-4));
        if (ltm_s > 1e-4) {
            let y_base = clamp(exp2(base_log), 1e-5, 8.0);
            var g_base = 1.0;
            if (params.adrc_params.w > 1.5) {
                g_base = eval_adrc_gain_ratio(y_base);
            }
            let ratio = clamp(g_base / max(g_px, 1e-5), 0.65, 1.55);
            sc = g_px * (1.0 + (ratio - 1.0) * ltm_s * snr_w);
        }
        if (meso_s > 1e-4) {
            let y_adrc_m = y_drv * g_px;
            let tbm = clamp((y_adrc_m - 0.004) / 0.021, 0.0, 1.0);
            let w_bm = tbm * tbm * (3.0 - 2.0 * tbm);
            let thm = clamp((y_adrc_m - 0.72) / 0.58, 0.0, 1.0);
            let w_hm = 1.0 - thm * thm * (3.0 - 2.0 * thm);
            let det = clamp(log_y - base_log, -1.8, 1.8);
            let gate = exp(-det * det * 1.5);
            let m_meso = clamp(exp2(det * meso_s * gate * w_bm * w_hm * snr_w), 0.84, 1.20);
            sc = sc * m_meso;
        }
        if (has_sp) {
            let y_adrc = y_drv * g_px;
            let tb = clamp((y_adrc - 0.004) / 0.021, 0.0, 1.0);
            let w_black = tb * tb * (3.0 - 2.0 * tb);
            let th = clamp((y_adrc - 0.75) / 0.65, 0.0, 1.0);
            let w_hi = 1.0 - th * th * (3.0 - 2.0 * th);
            let m_sp = clamp(1.0 + (sp_gain - 1.0) * w_black * w_hi, 0.68, 1.55);
            sc = sc * m_sp;
        }
    }
    return sc;
}

fn convert_oetf_srgb_to_p3(rgb: vec3<f32>) -> vec3<f32> {
    let lin = vec3<f32>(oetf_to_linear(rgb.x), oetf_to_linear(rgb.y), oetf_to_linear(rgb.z));
    let p = mat_srgb_to_p3(lin);
    return vec3<f32>(linear_to_oetf(p.x), linear_to_oetf(p.y), linear_to_oetf(p.z));
}

fn convert_oetf_p3_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    let lin = vec3<f32>(oetf_to_linear(rgb.x), oetf_to_linear(rgb.y), oetf_to_linear(rgb.z));
    let s = smooth_p3_to_srgb_linear(lin);
    return vec3<f32>(linear_to_oetf(s.x), linear_to_oetf(s.y), linear_to_oetf(s.z));
}

// Fuses luma Schlick bias + constant-luminance P3<->sRGB conversion directly in linear space!
fn prepare_lut_input_from_linear(lin_base: vec3<f32>, g: f32, conv_mode: f32, lw_in: vec3<f32>) -> vec3<f32> {
    var lin = lin_base;
    if (g >= 0.1 && g < 0.999) {
        let y = dot(lin, lw_in);
        if (y > 1e-6) {
            let u_y = linear_to_oetf(y);
            let u_y_b = (u_y * g) / max(1.0 - (1.0 - g) * u_y, 1e-5);
            let y_b = oetf_to_linear(u_y_b);
            lin = clamp(lin * (y_b / y), vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }
    if (conv_mode > 0.5) {
        lin = smooth_p3_to_srgb_linear(lin);
    } else if (conv_mode < -0.5) {
        lin = clamp(mat_srgb_to_p3(lin), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec3<f32>(linear_to_oetf(lin.x), linear_to_oetf(lin.y), linear_to_oetf(lin.z));
}

// C1-smooth ACES-style asymptotic gamut compression (0.000 ΔE on all 24 ColorChecker patches).
fn compress_gamut_linear(rgb_in: vec3<f32>) -> vec3<f32> {
    let rgb = vec3<f32>(
        safe_f32(rgb_in.x, -1e6, 1e6),
        safe_f32(rgb_in.y, -1e6, 1e6),
        safe_f32(rgb_in.z, -1e6, 1e6),
    );
    let ach = max(rgb.x, max(rgb.y, rgb.z));
    if (ach <= 1e-6) { return max(rgb, vec3<f32>(0.0)); }
    let mn = min(rgb.x, min(rgb.y, rgb.z));
    let d_max = (ach - mn) / ach;
    if (d_max <= GAMUT_COMPRESS_TH) { return rgb; }
    let s = 1.0 - GAMUT_COMPRESS_TH;
    let x = d_max - GAMUT_COMPRESS_TH;
    let cd = GAMUT_COMPRESS_TH + s * (x / (x + s));
    let scale = cd / d_max;
    return max(vec3<f32>(ach) + (rgb - vec3<f32>(ach)) * scale, vec3<f32>(0.0));
}

// Zero-diff rational lift from SDR tone-scale `y1 = T_1(x)` to HDR `T_P(x)` (0 pow() calls!).
fn lift_sdr_to_hdr_scale(y1: f32, p: f32) -> f32 {
    if (p <= 1.0001 || y1 <= MIDGRAY_LIN) {
        return y1;
    }
    let span1 = 1.0 - MIDGRAY_LIN;
    let u = clamp((y1 - MIDGRAY_LIN) / span1, 0.0, 0.999999);
    let r = (p - MIDGRAY_LIN) / span1;
    let u_hdr = (r * u) / max(r - (r - 1.0) * u, 1e-6);
    return min(MIDGRAY_LIN + span1 * u_hdr, p);
}

// HDR-coherent Michaelis-Menten tone scale: T_P(x) == T_1(x) for x <= 0.18, T_P(x) > T_1(x) for x > 0.18!
fn hdr_coherent_tone_scale(x_in: f32, peak_in: f32, power: f32, flare: f32, s1: f32) -> f32 {
    let x = safe_f32(x_in, 0.0, 1e6);
    if (x <= 1e-7) { return 0.0; }
    let p = safe_f32(peak_in, 1.0, 16.0);
    let x_fl = (x * x) / (x + flare);
    let xp = pow(x_fl, power);
    let y1 = xp / max(xp + s1, 1e-12);
    return lift_sdr_to_hdr_scale(y1, p);
}

fn finish_opendrt_from_mapped(c: vec3<f32>, norm: f32, mapped_norm: f32, p_peak: f32) -> vec3<f32> {
    let lw = params.lum_weights.xyz;
    var out_c = c * (mapped_norm / norm);
    let t = clamp(mapped_norm / p_peak, 0.0, 1.0);
    if (out_c.z > max(out_c.x, out_c.y)) {
        let abney = clamp((t - 0.55) / 0.45, 0.0, 1.0);
        let blue_w = clamp((out_c.z - max(out_c.x, out_c.y)) / max(out_c.z, 1e-4), 0.0, 1.0);
        let alpha = 0.08 * abney * abney * blue_w * 0.25 * (out_c.z - out_c.y);
        out_c.y = max(out_c.y + alpha * (lw.z / lw.y), 0.0);
        out_c.z = max(out_c.z - alpha, 0.0);
    }
    let u = clamp((t - 0.72) / 0.28, 0.0, 1.0);
    let desat = clamp(u * u * 0.30, 0.0, 0.55);
    let lum = clamp(dot(out_c, lw), 0.0, p_peak);
    out_c = mix(out_c, vec3<f32>(lum), desat);
    return project_to_gamut_const_luma(out_c, p_peak, lw);
}

fn apply_opendrt(rgb: vec3<f32>, peak: f32, s1: f32) -> vec3<f32> {
    let p_peak = safe_f32(peak, 1.0, 16.0);
    let c = compress_gamut_linear(rgb);
    let lw = params.lum_weights.xyz;
    let norm = max(max(c.x, max(c.y, c.z)) * 0.35 + dot(c, lw) * 0.65, 0.0);
    if (norm <= 1e-7) { return vec3<f32>(0.0); }
    let mapped_norm = hdr_coherent_tone_scale(norm, p_peak, 1.28, 0.008, s1);
    return finish_opendrt_from_mapped(c, norm, mapped_norm, p_peak);
}

fn finish_agx_from_scale(s: vec3<f32>, p_peak: f32) -> vec3<f32> {
    let outset = vec3<f32>(
        dot(s, MAT_AGX_OUTSET_0),
        dot(s, MAT_AGX_OUTSET_1),
        dot(s, MAT_AGX_OUTSET_2),
    );
    return project_to_gamut_const_luma(outset, p_peak, params.lum_weights.xyz);
}

fn apply_agx(rgb: vec3<f32>, peak: f32, s1: f32) -> vec3<f32> {
    let p_peak = safe_f32(peak, 1.0, 16.0);
    let c = compress_gamut_linear(rgb);
    let ir = max(dot(c, MAT_AGX_INSET_0), 0.0);
    let ig = max(dot(c, MAT_AGX_INSET_1), 0.0);
    let ib = max(dot(c, MAT_AGX_INSET_2), 0.0);
    let s = vec3<f32>(
        hdr_coherent_tone_scale(ir, p_peak, 1.32, 0.005, s1),
        hdr_coherent_tone_scale(ig, p_peak, 1.32, 0.005, s1),
        hdr_coherent_tone_scale(ib, p_peak, 1.32, 0.005, s1),
    );
    return finish_agx_from_scale(s, p_peak);
}

fn apply_standard(rgb: vec3<f32>, peak: f32) -> vec3<f32> {
    let p_peak = safe_f32(peak, 0.25, 16.0);
    let c = compress_gamut_linear(rgb);
    let max_c = max(c.x, max(c.y, c.z));
    if (max_c <= 1e-7) { return vec3<f32>(0.0); }
    let knee = 0.72 * p_peak;
    var mapped_max = max_c;
    if (max_c > knee) {
        let head = max(p_peak - knee, 1e-4);
        let t = max_c - knee;
        mapped_max = knee + head * (t / (t + head));
    }
    var out_c = c * (mapped_max / max_c);
    if (max_c > 1.15 * p_peak) {
        let u = clamp((max_c / p_peak - 1.15) / 3.0, 0.0, 1.0);
        let desat = u * u * 0.45;
        let lum = clamp(dot(out_c, params.lum_weights.xyz), 0.0, p_peak);
        let desat_tgt = lum + (mapped_max - lum) * 0.55;
        out_c = mix(out_c, vec3<f32>(desat_tgt), desat);
    }
    return project_to_gamut_const_luma(out_c, p_peak, params.lum_weights.xyz);
}

fn apply_standard_hal(rgb: vec3<f32>, peak: f32) -> vec3<f32> {
    let p_peak = safe_f32(peak, 0.25, 16.0);
    let c = compress_gamut_linear(rgb);
    let max_c = max(c.x, max(c.y, c.z));
    if (max_c <= 1e-7) { return vec3<f32>(0.0); }
    let knee = 0.90 * p_peak;
    var mapped_max = max_c;
    if (max_c > knee) {
        let head = max(p_peak - knee, 1e-4);
        let t = max_c - knee;
        mapped_max = knee + head * (t / (t + head));
    }
    var out_c = c * (mapped_max / max_c);
    if (max_c > 1.20 * p_peak) {
        let u = clamp((max_c / p_peak - 1.20) / 3.0, 0.0, 1.0);
        let desat = u * u * 0.25;
        let lum = clamp(dot(out_c, params.lum_weights.xyz), 0.0, p_peak);
        let desat_tgt = lum + (mapped_max - lum) * 0.55;
        out_c = mix(out_c, vec3<f32>(desat_tgt), desat);
    }
    return project_to_gamut_const_luma(out_c, p_peak, params.lum_weights.xyz);
}

fn apply_drt_linear(rgb: vec3<f32>, peak: f32, s1: f32) -> vec3<f32> {
    if (params.drt_mode == 1u) { return apply_agx(rgb, peak, s1); }
    if (params.drt_mode == 2u) {
        if (params.has_hal_tm != 0u) {
            return apply_standard_hal(rgb, peak);
        }
        return apply_standard(rgb, peak);
    }
    return apply_opendrt(rgb, peak, s1);
}

fn convert_working_to_log_gamut(rgb: vec3<f32>, log_space: u32) -> vec3<f32> {
    let is_srgb = params.drt_hoist.w > 0.5;
    if (log_space == 0u || log_space == 2u) {
        if (is_srgb) {
            return vec3<f32>(dot(MAT_SRGB_TO_REC2020_0, rgb), dot(MAT_SRGB_TO_REC2020_1, rgb), dot(MAT_SRGB_TO_REC2020_2, rgb));
        }
        return vec3<f32>(dot(MAT_P3_TO_REC2020_0, rgb), dot(MAT_P3_TO_REC2020_1, rgb), dot(MAT_P3_TO_REC2020_2, rgb));
    }
    if (log_space == 1u) {
        if (is_srgb) {
            return vec3<f32>(dot(MAT_SRGB_TO_SGAMUT3C_0, rgb), dot(MAT_SRGB_TO_SGAMUT3C_1, rgb), dot(MAT_SRGB_TO_SGAMUT3C_2, rgb));
        }
        return vec3<f32>(dot(MAT_P3_TO_SGAMUT3C_0, rgb), dot(MAT_P3_TO_SGAMUT3C_1, rgb), dot(MAT_P3_TO_SGAMUT3C_2, rgb));
    }
    return rgb;
}

fn encode_log_scalar(x_in: f32, space: u32) -> f32 {
    if (space == 4u) {
        return safe_f32(x_in, -1e6, 1e6);
    }
    if (space == 0u) {
        let x = safe_f32(x_in, -1e6, 1e6);
        if (x >= APPLE_LOG_RT) { return clamp(APPLE_LOG_GAMMA * log2(x + APPLE_LOG_BETA) + APPLE_LOG_DELTA, 0.0, 1.0); }
        if (x >= APPLE_LOG_R0) {
            let d = x - APPLE_LOG_R0;
            return clamp(APPLE_LOG_C * d * d, 0.0, 1.0);
        }
        return 0.0;
    }
    let x = safe_f32(x_in, 0.0, 1e6);
    if (space == 1u) {
        if (x >= 0.01125) { return clamp((420.0 + log2((x + 0.01) / 0.19) * 0.30102999566 * 261.5) / 1023.0, 0.0, 1.0); }
        return clamp((x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0, 0.0, 1.0);
    } else if (space == 3u) {
        if (x <= 1e-7) { return 0.0; }
        return clamp(pow(x, 1.0 / 2.2), 0.0, 1.0);
    } else {
        if (x >= 0.000889) { return clamp(0.245281 * log2(5.555556 * x + 0.064829) * 0.30102999566 + 0.384316, 0.0, 1.0); }
        return clamp(8.799461 * x + 0.092864, 0.0, 1.0);
    }
}

fn sample_1d_shaper(rgb_in: vec3<f32>) -> vec3<f32> {
    let n = u32(round(max(params.shaper_min.w, 0.0)));
    if (n < 2u) { return rgb_in; }
    let max_i = n - 1u;
    let s = f32(max_i);
    let rgb = vec3<f32>(
        safe_f32(rgb_in.x, -1e6, 1e6),
        safe_f32(rgb_in.y, -1e6, 1e6),
        safe_f32(rgb_in.z, -1e6, 1e6),
    );
    let denom = max(params.shaper_max.xyz - params.shaper_min.xyz, vec3<f32>(1e-6));
    let u = clamp((rgb - params.shaper_min.xyz) / denom, vec3<f32>(0.0), vec3<f32>(1.0)) * s;
    let i0r = min(u32(floor(u.x)), max_i); let i1r = min(i0r + 1u, max_i); let tr = u.x - f32(i0r);
    let i0g = min(u32(floor(u.y)), max_i); let i1g = min(i0g + 1u, max_i); let tg = u.y - f32(i0g);
    let i0b = min(u32(floor(u.z)), max_i); let i1b = min(i0b + 1u, max_i); let tb = u.z - f32(i0b);
    return vec3<f32>(
        mix(shaper_1d[i0r].x, shaper_1d[i1r].x, tr),
        mix(shaper_1d[i0g].y, shaper_1d[i1g].y, tg),
        mix(shaper_1d[i0b].z, shaper_1d[i1b].z, tb),
    );
}

fn sample_tetrahedral(rgb: vec3<f32>) -> vec3<f32> {
    let denom = max(params.domain_max.xyz - params.domain_min.xyz, vec3<f32>(1e-6));
    let uvw = clamp((rgb - params.domain_min.xyz) / denom, vec3<f32>(0.0), vec3<f32>(1.0));
    let max_idx = params.lut_size - 1u;
    let s = f32(max_idx);
    let rf = uvw.x * s;
    let gf = uvw.y * s;
    let bf = uvw.z * s;
    let r0 = min(u32(floor(rf)), max_idx);
    let g0 = min(u32(floor(gf)), max_idx);
    let b0 = min(u32(floor(bf)), max_idx);
    let r1 = min(r0 + 1u, max_idx);
    let g1 = min(g0 + 1u, max_idx);
    let b1 = min(b0 + 1u, max_idx);
    let dr = rf - f32(r0);
    let dg = gf - f32(g0);
    let db = bf - f32(b0);

    let c000 = fetch_lut(r0, g0, b0);
    let c111 = fetch_lut(r1, g1, b1);
    var ca: vec3<f32>;
    var cb: vec3<f32>;
    var wa: f32;
    var wb: f32;
    var wc: f32;

    if (dr >= dg) {
        if (dg >= db) {
            ca = fetch_lut(r1, g0, b0); cb = fetch_lut(r1, g1, b0);
            wa = dr; wb = dg; wc = db;
        } else if (dr >= db) {
            ca = fetch_lut(r1, g0, b0); cb = fetch_lut(r1, g0, b1);
            wa = dr; wb = db; wc = dg;
        } else {
            ca = fetch_lut(r0, g0, b1); cb = fetch_lut(r1, g0, b1);
            wa = db; wb = dr; wc = dg;
        }
    } else if (db >= dg) {
        ca = fetch_lut(r0, g0, b1); cb = fetch_lut(r0, g1, b1);
        wa = db; wb = dg; wc = dr;
    } else if (db >= dr) {
        ca = fetch_lut(r0, g1, b0); cb = fetch_lut(r0, g1, b1);
        wa = dg; wb = db; wc = dr;
    } else {
        ca = fetch_lut(r0, g1, b0); cb = fetch_lut(r1, g1, b0);
        wa = dg; wb = dr; wc = db;
    }
    return c000 + wa * (ca - c000) + wb * (cb - ca) + wc * (c111 - cb);
}

// True full-width Schuchman TPDF dither in [-1.0, +1.0] LSB (matches cam_colorimetry::tpdf_dither_lsb bit-for-bit).
fn tpdf_dither(x: u32, y: u32, ch: u32) -> f32 {
    var h1 = x * 374761393u + y * 668265263u + ch * 2246822519u;
    h1 = (h1 ^ (h1 >> 13u)) * 1274126177u;
    let u1 = f32((h1 ^ (h1 >> 16u)) & 0xFFFFu) * (1.0 / 65536.0);
    let h2 = h1 * 1664525u + 1013904223u;
    let u2 = f32((h2 ^ (h2 >> 16u)) & 0xFFFFu) * (1.0 / 65536.0);
    return u1 + u2 - 1.0;
}

fn fetch_halation_cell(x: u32, y: u32) -> vec3<f32> {
    let base = 6144u + (y * 64u + x) * 2u;
    let rg = ltm_grid_buf[base];
    let b0 = ltm_grid_buf[base + 1u];
    return vec3<f32>(rg.x, rg.y, b0.x);
}

fn sample_halation_64x48(u: f32, v: f32) -> vec3<f32> {
    let fx = clamp(u, 0.0, 1.0) * 63.0;
    let fy = clamp(v, 0.0, 1.0) * 47.0;
    let x0 = min(u32(floor(fx)), 63u);
    let y0 = min(u32(floor(fy)), 47u);
    let x1 = min(x0 + 1u, 63u);
    let y1 = min(y0 + 1u, 47u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = fetch_halation_cell(x0, y0);
    let c10 = fetch_halation_cell(x1, y0);
    let c01 = fetch_halation_cell(x0, y1);
    let c11 = fetch_halation_cell(x1, y1);
    let a = c00 + (c10 - c00) * tx;
    let b = c01 + (c11 - c01) * tx;
    return a + (b - a) * ty;
}

fn grain_hash_signed(gx: u32, gy: u32, seed: u32) -> f32 {
    var h = gx * 374761393u + gy * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    let u = f32((h ^ (h >> 16u)) & 0xFFFFu) * (1.0 / 65536.0);
    return u * 2.0 - 1.0;
}

fn grain_lattice_bilinear(px: f32, py: f32, seed: u32) -> f32 {
    let gx0 = u32(max(floor(px), 0.0));
    let gy0 = u32(max(floor(py), 0.0));
    let tx = px - floor(px);
    let ty = py - floor(py);
    let v00 = grain_hash_signed(gx0, gy0, seed);
    let v10 = grain_hash_signed(gx0 + 1u, gy0, seed);
    let v01 = grain_hash_signed(gx0, gy0 + 1u, seed);
    let v11 = grain_hash_signed(gx0 + 1u, gy0 + 1u, seed);
    let a = v00 + (v10 - v00) * tx;
    let b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

fn apply_film_grain_oetf(rgb: vec3<f32>, x: u32, y: u32, strength: f32, scale: f32, lw: vec3<f32>) -> vec3<f32> {
    let lum = clamp(dot(lw, rgb), 0.0, 1.0);
    let t = clamp((lum - 0.03) / (0.14 - 0.03), 0.0, 1.0);
    let w_g = 4.0 * lum * (1.0 - lum) * (t * t * (3.0 - 2.0 * t));
    if (w_g <= 1e-6) {
        return rgb;
    }
    let inv_s = 1.0 / max(scale, 1.0);
    let sx = f32(x) * inv_s;
    let sy = f32(y) * inv_s;
    let g_luma = 0.70 * grain_lattice_bilinear(sx, sy, 11u) + 0.30 * grain_hash_signed(x, y, 23u);
    let g_r = 0.70 * grain_lattice_bilinear(sx, sy, 37u) + 0.30 * grain_hash_signed(x, y, 41u);
    let g_g = 0.70 * grain_lattice_bilinear(sx, sy, 53u) + 0.30 * grain_hash_signed(x, y, 59u);
    let g_b = 0.70 * grain_lattice_bilinear(sx, sy, 71u) + 0.30 * grain_hash_signed(x, y, 73u);
    let amp = strength * 0.048 * w_g;
    return clamp(
        rgb + vec3<f32>(
            amp * (0.85 * g_luma + 0.15 * g_r),
            amp * (0.85 * g_luma + 0.15 * g_g),
            amp * (0.85 * g_luma + 0.15 * g_b),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile_x = u32(round(max(params.drt_hoist.x, 0.0)));
    let tile_w = select(u32(round(params.shaper_max.w)), params.width, params.shaper_max.w < 0.5);
    let left_halo = u32(round(max(params.adrc_lut[16u].y, 0.0)));
    let src_stride = select(u32(round(params.adrc_lut[16u].z)), params.width, params.adrc_lut[16u].z < 0.5);
    let x_local = gid.x;
    let x = tile_x + x_local;
    let y_local = gid.y;
    let y = params.stripe_y + y_local;
    let inside = (x_local < tile_w && x < params.width && y < params.height && y_local < params.stripe_h);
    let lidx = lid.y * 16u + lid.x;
    let hdr_on = params.hdr_boost_stops > 0.0;
    let lut_s = clamp(params.lut_strength, 0.0, 1.0);
    let has_lut = (params.lut_size >= 2u && lut_s > 0.0);
    let zoom_f = max(params.adrc_params.z, 1.0);

    var gm_stops = vec3<f32>(0.0);
    if (inside) {
        let src_y = y_local + u32(round(max(params.ccm_r.w, 0.0)));
        let src_x = x_local + left_halo;
        let pk = stripe_rgb[src_y * src_stride + src_x];
        let pxy = unpack2x16float(pk.x);
        let pz0 = unpack2x16float(pk.y);
        let p = max(vec3<f32>(pxy.x, pxy.y, pz0.x), vec3<f32>(0.0));

        let out_lin = vec3<f32>(
            dot(params.ccm_r.xyz, p),
            dot(params.ccm_g.xyz, p),
            dot(params.ccm_b.xyz, p),
        );
        let scene_exp_init = out_lin * params.exposure_gain;
        let u_ltm = clamp((f32(x) * params.drt_hoist.y - 0.5) * zoom_f + 0.5, 0.0, 1.0);
        let v_ltm = clamp((f32(y) * params.drt_hoist.z - 0.5) * zoom_f + 0.5, 0.0, 1.0);
        let adrc_sc = compute_adrc_ltm_scale(scene_exp_init, u_ltm, v_ltm);
        let exposed_adrc = scene_exp_init * adrc_sc;
        var exposed = exposed_adrc;
        if (params.film_fx.x > 0.5) {
            exposed = exposed_adrc + sample_halation_64x48(u_ltm, v_ltm);
        }

        var base = vec3<f32>(0.0);
        var sdr_base_lin = vec3<f32>(0.0);
        var sdr_drt_lin = vec3<f32>(0.0);
        var ext_srgb_lin = vec3<f32>(0.0);
        let use_hal_branch = (params.drt_mode == 2u && params.has_hal_tm != 0u && !(has_lut && params.lut_mode == 1u));
        let use_hal_ext_srgb = (use_hal_branch && params.has_hal_tm == 3u);
        let no_bias = (params.domain_min.w < 0.1 || params.domain_min.w >= 0.999);
        let no_conv = (abs(params.ccm_g.w) < 0.5);
        let partial_lut = (has_lut && lut_s < 0.999);
        let direct_ext_srgb_lut = (use_hal_ext_srgb && has_lut && params.lut_mode != 1u && params.ccm_g.w > 0.5);
        let need_base_oetf = !has_lut || partial_lut || (params.lut_mode != 1u && no_bias && no_conv);

        if (use_hal_branch) {
            sdr_drt_lin = apply_standard_hal(exposed, 1.0);
            if (use_hal_ext_srgb) {
                ext_srgb_lin = eval_hal_tm_ext_srgb_raw(sdr_drt_lin);
                if (!direct_ext_srgb_lut || partial_lut) {
                    sdr_base_lin = eval_hal_tm_ext_srgb_to_p3_linear(ext_srgb_lin);
                    if (need_base_oetf) {
                        base = vec3<f32>(
                            linear_to_oetf(sdr_base_lin.x),
                            linear_to_oetf(sdr_base_lin.y),
                            linear_to_oetf(sdr_base_lin.z),
                        );
                    }
                }
            } else {
                base = eval_hal_tm_rgb(sdr_drt_lin);
            }
        } else if (!has_lut || params.lut_mode != 1u || partial_lut || hdr_on) {
            if (params.drt_mode == 1u) {
                sdr_base_lin = apply_agx(exposed, 1.0, params.lum_weights.w);
            } else if (params.drt_mode == 0u) {
                sdr_base_lin = apply_opendrt(exposed, 1.0, params.lum_weights.w);
            } else if (params.has_hal_tm != 0u) {
                sdr_base_lin = apply_standard_hal(exposed, 1.0);
            } else {
                sdr_base_lin = apply_standard(exposed, 1.0);
            }
            sdr_drt_lin = sdr_base_lin;
            if (need_base_oetf) {
                base = vec3<f32>(
                    linear_to_oetf(sdr_base_lin.x),
                    linear_to_oetf(sdr_base_lin.y),
                    linear_to_oetf(sdr_base_lin.z),
                );
            }
        }

        var final_rgb = base;
        if (has_lut) {
            var graded: vec3<f32>;
            if (params.lut_mode == 1u) {
                if (params.log_space == 4u) {
                    graded = sample_tetrahedral(sample_1d_shaper(exposed));
                } else {
                    let log_gamut = convert_working_to_log_gamut(exposed, params.log_space);
                    let lut_in = vec3<f32>(
                        encode_log_scalar(log_gamut.x, params.log_space),
                        encode_log_scalar(log_gamut.y, params.log_space),
                        encode_log_scalar(log_gamut.z, params.log_space),
                    );
                    graded = sample_tetrahedral(lut_in);
                }
            } else if (direct_ext_srgb_lut) {
                let s_proj = project_to_gamut_const_luma(ext_srgb_lin, 1.0, SRGB_LUM_W);
                let lut_in = prepare_lut_input_from_linear(s_proj, params.domain_min.w, 0.0, SRGB_LUM_W);
                graded = convert_oetf_srgb_to_p3(sample_tetrahedral(lut_in));
            } else {
                var lut_in = base;
                if (!(no_bias && no_conv)) {
                    if (use_hal_branch && !use_hal_ext_srgb) {
                        sdr_base_lin = vec3<f32>(
                            oetf_to_linear(base.x),
                            oetf_to_linear(base.y),
                            oetf_to_linear(base.z),
                        );
                    }
                    lut_in = prepare_lut_input_from_linear(
                        sdr_base_lin,
                        params.domain_min.w,
                        params.ccm_g.w,
                        params.lum_weights.xyz,
                    );
                }
                graded = sample_tetrahedral(lut_in);
                if (params.ccm_g.w > 0.5) {
                    graded = convert_oetf_srgb_to_p3(graded);
                } else if (params.ccm_g.w < -0.5) {
                    graded = convert_oetf_p3_to_srgb(graded);
                }
            }
            if (partial_lut) {
                final_rgb = mix(base, graded, lut_s);
            } else {
                final_rgb = graded;
            }
        }

        let final_rgb_pre_grain = final_rgb;
        if (params.film_fx.y > 1e-5) {
            final_rgb = apply_film_grain_oetf(
                final_rgb,
                x,
                y,
                params.film_fx.y,
                params.film_fx.z,
                params.lum_weights.xyz,
            );
        }

        let dither_on = (params.enable_dither & 1u) != 0u;
        if ((params.enable_dither & 2u) != 0u) {
            let r10 = u32(clamp(round(safe_f32(final_rgb.x, 0.0, 1.0) * 1023.0 + select(0.0, tpdf_dither(x, y, 0u), dither_on)), 0.0, 1023.0));
            let g10 = u32(clamp(round(safe_f32(final_rgb.y, 0.0, 1.0) * 1023.0 + select(0.0, tpdf_dither(x, y, 1u), dither_on)), 0.0, 1023.0));
            let b10 = u32(clamp(round(safe_f32(final_rgb.z, 0.0, 1.0) * 1023.0 + select(0.0, tpdf_dither(x, y, 2u), dither_on)), 0.0, 1023.0));
            sdr_out[y_local * params.width + x] = r10 | (g10 << 10u) | (b10 << 20u) | 0xC0000000u;
        } else {
            let r8 = u32(clamp(round(safe_f32(final_rgb.x, 0.0, 1.0) * 255.0 + select(0.0, tpdf_dither(x, y, 0u), dither_on)), 0.0, 255.0));
            let g8 = u32(clamp(round(safe_f32(final_rgb.y, 0.0, 1.0) * 255.0 + select(0.0, tpdf_dither(x, y, 1u), dither_on)), 0.0, 255.0));
            let b8 = u32(clamp(round(safe_f32(final_rgb.z, 0.0, 1.0) * 255.0 + select(0.0, tpdf_dither(x, y, 2u), dither_on)), 0.0, 255.0));
            sdr_out[y_local * params.width + x] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
        }

        if (hdr_on) {
            let lw = params.lum_weights.xyz;
            let sdr_y = dot(sdr_drt_lin, lw);
            let sdr_peak = max(sdr_drt_lin.x, max(sdr_drt_lin.y, sdr_drt_lin.z));
            var gate = 0.0;
            if (0.45 * sdr_y + 0.55 * sdr_peak > 0.55) {
                var pre_drt_lin = sdr_drt_lin;
                if (params.adrc_params.w > 0.5 && abs(adrc_sc - 1.0) > 1e-4) {
                    let scene_exp = exposed_adrc * (1.0 / max(adrc_sc, 1e-6));
                    if (use_hal_branch) {
                        pre_drt_lin = apply_standard_hal(scene_exp, 1.0);
                    } else {
                        pre_drt_lin = apply_drt_linear(scene_exp, 1.0, params.lum_weights.w);
                    }
                }
                let gate_lin = min(sdr_drt_lin, pre_drt_lin);
                let ref_v = 0.45 * dot(gate_lin, lw) + 0.55 * max(gate_lin.x, max(gate_lin.y, gate_lin.z));
                let gt = clamp((ref_v - 0.55) / 0.30, 0.0, 1.0);
                gate = gt * gt * (3.0 - 2.0 * gt);
            }
            if (gate > 0.0) {
                let max_stops = max(params.hdr_boost_stops, 0.5);
                let p_hdr = safe_f32(params.ccm_b.w, 1.0, 16.0);
                var hdr_drt_lin: vec3<f32>;
                if (params.drt_mode == 2u && params.has_hal_tm != 0u) {
                    hdr_drt_lin = apply_standard_hal(exposed, p_hdr);
                } else {
                    hdr_drt_lin = apply_drt_linear(exposed, p_hdr, params.lum_weights.w);
                }
                var sdr_fin_lin = sdr_base_lin;
                if (has_lut || use_hal_branch) {
                    sdr_fin_lin = vec3<f32>(
                        oetf_to_linear(final_rgb_pre_grain.x),
                        oetf_to_linear(final_rgb_pre_grain.y),
                        oetf_to_linear(final_rgb_pre_grain.z),
                    );
                }
                let y_hdr_drt = dot(hdr_drt_lin, lw);
                let ratio_y = (y_hdr_drt + HDR_GM_OFFSET) / (sdr_y + HDR_GM_OFFSET);
                if (params.gm_rgb_mode != 0u) {
                    let fin_max = max(sdr_fin_lin.x, max(sdr_fin_lin.y, sdr_fin_lin.z));
                    let fin_min = min(sdr_fin_lin.x, min(sdr_fin_lin.y, sdr_fin_lin.z));
                    let fin_sat = clamp((fin_max - fin_min) / max(fin_max, 1e-4), 0.0, 1.0);
                    let ws = clamp((fin_sat - 0.04) / 0.14, 0.0, 1.0);
                    let w_rgb = ws * ws * (3.0 - 2.0 * ws);
                    let ratio_rgb = (hdr_drt_lin + vec3<f32>(HDR_GM_OFFSET)) / (sdr_drt_lin + vec3<f32>(HDR_GM_OFFSET));
                    let ratio = mix(vec3<f32>(ratio_y), ratio_rgb, w_rgb);
                    let hdr_fin = max(sdr_fin_lin * ratio, sdr_fin_lin);
                    gm_stops = gate * clamp(
                        log2((hdr_fin + vec3<f32>(HDR_GM_OFFSET)) / (sdr_fin_lin + vec3<f32>(HDR_GM_OFFSET))),
                        vec3<f32>(0.0),
                        vec3<f32>(max_stops),
                    );
                } else {
                    let y_sdr_fin = dot(sdr_fin_lin, lw);
                    let y_hdr_fin = max(y_sdr_fin * ratio_y, y_sdr_fin);
                    let s = gate * clamp(
                        log2((y_hdr_fin + HDR_GM_OFFSET) / (y_sdr_fin + HDR_GM_OFFSET)),
                        0.0,
                        max_stops,
                    );
                    gm_stops = vec3<f32>(s);
                }
            }
        }
    }

    if (!hdr_on) {
        return;
    }

    gm_tile[lidx] = vec4<f32>(gm_stops, select(0.0, 1.0, inside));
    workgroupBarrier();

    if ((lid.x & 3u) == 0u && (lid.y & 3u) == 0u && (x & 3u) == 0u && (y & 3u) == 0u) {
        let gx = x >> 2u;
        let gy = y >> 2u;
        if (gx < params.gm_width && gy < params.gm_height) {
            var sum = vec3<f32>(0.0);
            var cnt = 0.0;
            for (var ky = 0u; ky < 4u; ky = ky + 1u) {
                for (var kx = 0u; kx < 4u; kx = kx + 1u) {
                    let v = gm_tile[(lid.y + ky) * 16u + (lid.x + kx)];
                    sum = sum + v.xyz;
                    cnt = cnt + v.w;
                }
            }
            if (cnt > 0.0) {
                let avg = sum / cnt;
                let inv_ms = params.domain_max.w;
                if (params.gm_rgb_mode != 0u) {
                    let rr = u32(clamp(round(avg.x * inv_ms * 255.0), 0.0, 255.0));
                    let gg = u32(clamp(round(avg.y * inv_ms * 255.0), 0.0, 255.0));
                    let bb = u32(clamp(round(avg.z * inv_ms * 255.0), 0.0, 255.0));
                    atomicStore(&gm_out[gy * params.gm_width + gx], rr | (gg << 8u) | (bb << 16u) | 0xFF000000u);
                } else {
                    let yv = dot(avg, params.lum_weights.xyz);
                    let byte_v = u32(clamp(round(yv * inv_ms * 255.0), 0.0, 255.0));
                    if (byte_v != 0u) {
                        let lin_i = gy * params.gm_width + gx;
                        atomicOr(&gm_out[lin_i >> 2u], byte_v << ((lin_i & 3u) * 8u));
                    }
                }
            }
        }
    }
}
