use crate::ccm::{
    mat3_inv, mat3_vec, DISPLAY_P3_TO_SRGB_LINEAR, SRGB_TO_DISPLAY_P3_LINEAR,
};
pub use crate::adrc::{
    adrc_denoise_lift_ev, apply_adrc_ltm_luma_ratio, apply_adrc_ltm_spatial, apply_adrc_luma_ratio,
    effective_ltm_strength, effective_meso_strength, eval_adrc_linear, eval_adrc_lut,
    eval_adrc_target_gray, fit_viewfinder_adrc_luma, fit_viewfinder_adrc_to_hal_curve,
    fit_viewfinder_scalar_ev, fold_color_sync_into_ccm, is_steep_hal_curve,
    resolve_pass2_tone_sync, resolve_pass2_tone_sync_for_lut, resolve_pass2_tone_sync_full,
    resolve_pass2_tone_sync_v2, resolve_pass2_tone_sync_v3, resolve_pass2_tone_sync_with_fallback,
    sample_raw_rgb_quantiles_cam_rgb, sample_raw_rgb_quantiles_linear,
    sample_raw_rgb_quantiles_packed, sample_raw_scene_stats_cam_rgb,
    sample_raw_scene_stats_linear, sample_raw_scene_stats_packed, solve_vf_color_sync_matrix,
    AdrcFit, BilateralLtmGrid, RawSceneStats, VfSpatialLtmGrid, LTM_H, LTM_LEN, LTM_LOG2_MIN,
    LTM_LOG2_SPAN, LTM_W, LTM_Z, VF_LTM_H, VF_LTM_LEN, VF_LTM_W,
};
use cam_colorimetry::{GamutSpace, AGX_INSET_F64, AGX_OUTSET_F32};
pub use cam_core::HDR_GAINMAP_OFFSET;
use cam_core::{lum_weights_for_space, DrtMode, OutputColorSpace};

#[inline]
const fn to_gamut(space: OutputColorSpace) -> GamutSpace {
    match space {
        OutputColorSpace::DisplayP3 => GamutSpace::DisplayP3,
        OutputColorSpace::Srgb => GamutSpace::Srgb,
    }
}

#[inline]
pub const fn lum_weights(space: OutputColorSpace) -> [f32; 3] {
    lum_weights_for_space(space)
}

/// Constant-luminance hue-preserving projection into `[0, peak]^3` (delegated to `cam-colorimetry`).
#[inline]
pub fn project_to_gamut_const_luma(c: [f32; 3], peak: f32, space: OutputColorSpace) -> [f32; 3] {
    cam_colorimetry::project_to_gamut_const_luma_space(c, peak, to_gamut(space))
}

/// Converts linear Display P3 to linear sRGB with constant-luminance, hue-preserving gamut
/// projection into `[0, 1]^3` (100% bit-exact identity on all in-sRGB colors, zero hue bend on
/// wide-gamut Display P3 colors entering sRGB `.cube` LUTs such as Leica M9 / Ricoh GR!).
#[inline]
pub fn smooth_p3_to_srgb_linear(p3_lin: [f32; 3]) -> [f32; 3] {
    let s = mat3_vec(
        DISPLAY_P3_TO_SRGB_LINEAR,
        [p3_lin[0] as f64, p3_lin[1] as f64, p3_lin[2] as f64],
    );
    project_to_gamut_const_luma([s[0] as f32, s[1] as f32, s[2] as f32], 1.0, OutputColorSpace::Srgb)
}

/// Converts OETF-encoded Display P3 RGB to OETF-encoded sRGB with smooth constant-luminance
/// gamut projection (for feeding sRGB `.cube` LUTs without per-channel hue clipping).
#[inline]
pub fn convert_oetf_p3_to_srgb(rgb: [f32; 3]) -> [f32; 3] {
    let lin = [
        oetf_to_linear(rgb[0], OutputColorSpace::DisplayP3),
        oetf_to_linear(rgb[1], OutputColorSpace::DisplayP3),
        oetf_to_linear(rgb[2], OutputColorSpace::DisplayP3),
    ];
    let s = smooth_p3_to_srgb_linear(lin);
    [
        linear_to_oetf(s[0], OutputColorSpace::Srgb),
        linear_to_oetf(s[1], OutputColorSpace::Srgb),
        linear_to_oetf(s[2], OutputColorSpace::Srgb),
    ]
}

/// Converts OETF-encoded sRGB to OETF-encoded Display P3 (returning from an sRGB `.cube` LUT).
#[inline]
pub fn convert_oetf_srgb_to_p3(rgb: [f32; 3]) -> [f32; 3] {
    let lin = [
        oetf_to_linear(rgb[0], OutputColorSpace::Srgb) as f64,
        oetf_to_linear(rgb[1], OutputColorSpace::Srgb) as f64,
        oetf_to_linear(rgb[2], OutputColorSpace::Srgb) as f64,
    ];
    let p = mat3_vec(SRGB_TO_DISPLAY_P3_LINEAR, lin);
    [
        linear_to_oetf(p[0] as f32, OutputColorSpace::DisplayP3),
        linear_to_oetf(p[1] as f32, OutputColorSpace::DisplayP3),
        linear_to_oetf(p[2] as f32, OutputColorSpace::DisplayP3),
    ]
}

/// Canonical normalized AgX inset/outset matrices from `cam-colorimetry`.
pub const AGX_INSET: [[f64; 3]; 3] = AGX_INSET_F64;
pub const AGX_OUTSET: [[f32; 3]; 3] = AGX_OUTSET_F32;

#[inline]
pub fn linear_to_oetf(v: f32, _space: OutputColorSpace) -> f32 {
    cam_colorimetry::linear_to_srgb_oetf(v)
}

#[inline]
pub fn oetf_to_linear(v: f32, _space: OutputColorSpace) -> f32 {
    cam_colorimetry::srgb_oetf_to_linear(v)
}

/// Validates and sanitizes an optional 65-sample `sqrt`-spaced HAL `TONEMAP_CURVE` (`x_i = (i/64)^2`).
pub fn prepare_hal_tonemap_sqrt65(src: &[f32]) -> Option<[f32; 65]> {
    if src.len() != 65 {
        return None;
    }
    let mut out = [0.0f32; 65];
    let mut prev = 0.0f32;
    for (i, &raw) in src.iter().enumerate() {
        if !raw.is_finite() {
            return None;
        }
        let v = raw.clamp(prev, 1.0);
        out[i] = v;
        prev = v;
    }
    if out[64] < 0.5 {
        return None;
    }
    out[0] = 0.0;
    out[64] = 1.0;
    Some(out)
}

/// Evaluates a 65-sample `sqrt`-spaced HAL `TONEMAP_CURVE` (`u = sqrt(v) * 64`).
/// Matches WGSL `eval_hal_tm(v)` bit-for-bit.
#[inline]
pub fn eval_hal_tonemap_sqrt65(v: f32, curve: &[f32; 65]) -> f32 {
    let x = v.clamp(0.0, 1.0).sqrt() * 64.0;
    let i0 = (x.floor() as usize).min(64);
    let i1 = (i0 + 1).min(64);
    let f = x - i0 as f32;
    curve[i0] + (curve[i1] - curve[i0]) * f
}

/// Applies a 65-sample HAL `TONEMAP_CURVE` per-channel (matching Spectra ISP's hardware 1D GTM
/// curve applied to live viewfinder frames). Preserves rich warm reds/woods and deep blues while
/// paired with `HAL_P3` CCM (`prefer_hal_ccm = true`) for 1:1 WYSIWYG viewfinder color alignment.
/// Matches WGSL `eval_hal_tm_rgb` bit-for-bit.
#[inline]
pub fn apply_hal_tonemap_per_channel(sdr_drt: [f32; 3], curve: &[f32; 65]) -> [f32; 3] {
    [
        eval_hal_tonemap_sqrt65(sdr_drt[0], curve),
        eval_hal_tonemap_sqrt65(sdr_drt[1], curve),
        eval_hal_tonemap_sqrt65(sdr_drt[2], curve),
    ]
}

/// Odd-extended scalar linear HAL transfer `EOTF(T_HAL(x))` with exact C1 highlight slope
/// matching at `x = 1.0` (`du/dx|_{1-} = 32`, `s1 = (1 - EOTF(curve[63])) * 32`)!
#[inline]
fn eval_hal_tm_linear_ext(x: f32, curve: &[f32; 65]) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    let mag = if ax <= 1.0 {
        oetf_to_linear(eval_hal_tonemap_sqrt65(ax, curve), OutputColorSpace::Srgb)
    } else {
        let y63 = oetf_to_linear(curve[63], OutputColorSpace::Srgb);
        let y64 = oetf_to_linear(curve[64], OutputColorSpace::Srgb);
        let s1 = ((y64 - y63) * 32.0).clamp(0.25, 2.0);
        y64 + s1 * (ax - 1.0)
    };
    if x < 0.0 { -mag } else { mag }
}

/// Applies Spectra ISP's per-channel `HAL_TM` in **extended linear sRGB** (matching an `SRGB`
/// Camera2 preview stream to **0.000 LSB** on 100% of in-sRGB colors while preserving smooth
/// wide-gamut Display P3 chroma beyond sRGB!). Returns extended linear sRGB before P3 matrix.
#[inline]
pub fn apply_hal_tonemap_per_channel_ext_srgb_raw(p3_lin: [f32; 3], curve: &[f32; 65]) -> [f32; 3] {
    let s = mat3_vec(
        DISPLAY_P3_TO_SRGB_LINEAR,
        [p3_lin[0] as f64, p3_lin[1] as f64, p3_lin[2] as f64],
    );
    [
        eval_hal_tm_linear_ext(s[0] as f32, curve),
        eval_hal_tm_linear_ext(s[1] as f32, curve),
        eval_hal_tm_linear_ext(s[2] as f32, curve),
    ]
}

/// Applies per-channel `HAL_TM` in extended sRGB and converts cleanly back to Display P3 linear `[0, 1]`.
/// Eliminates the 4–14 LSB sRGB-vs-P3 non-commutativity mismatch on Neutral / Fuji / Hasselblad HNCS!
#[inline]
pub fn apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear(
    p3_lin: [f32; 3],
    curve: &[f32; 65],
) -> [f32; 3] {
    let ext_s = apply_hal_tonemap_per_channel_ext_srgb_raw(p3_lin, curve);
    let p = mat3_vec(
        SRGB_TO_DISPLAY_P3_LINEAR,
        [ext_s[0] as f64, ext_s[1] as f64, ext_s[2] as f64],
    );
    project_to_gamut_const_luma([p[0] as f32, p[1] as f32, p[2] as f32], 1.0, OutputColorSpace::DisplayP3)
}

/// Applies per-channel `HAL_TM` in extended sRGB and encodes to Display P3 OETF `[0, 1]`.
#[inline]
pub fn apply_hal_tonemap_per_channel_ext_srgb_to_p3_oetf(
    p3_lin: [f32; 3],
    curve: &[f32; 65],
) -> [f32; 3] {
    let p3 = apply_hal_tonemap_per_channel_ext_srgb_to_p3_linear(p3_lin, curve);
    [
        linear_to_oetf(p3[0], OutputColorSpace::DisplayP3),
        linear_to_oetf(p3[1], OutputColorSpace::DisplayP3),
        linear_to_oetf(p3[2], OutputColorSpace::DisplayP3),
    ]
}

/// Fuses luminance-ratio Schlick mid-gray LUT bias + smooth constant-luminance Display P3 <-> sRGB
/// gamut conversion directly in linear space, matching WGSL `prepare_lut_input_from_linear` bit-for-bit.
#[inline]
pub fn prepare_lut_input_from_linear(
    lin_base: [f32; 3],
    g: f32,
    convert_out_to_lut: bool,
    space: OutputColorSpace,
) -> [f32; 3] {
    let mut lin = lin_base;
    if (0.1..0.999).contains(&g) {
        let lw = lum_weights(space);
        let y = lw[0] * lin[0] + lw[1] * lin[1] + lw[2] * lin[2];
        if y > 1e-6 {
            let u_y = linear_to_oetf(y, space);
            let u_y_b = (u_y * g) / (1.0 - (1.0 - g) * u_y).max(1e-5);
            let y_b = oetf_to_linear(u_y_b, space);
            let sc = y_b / y;
            lin = [
                (lin[0] * sc).clamp(0.0, 1.0),
                (lin[1] * sc).clamp(0.0, 1.0),
                (lin[2] * sc).clamp(0.0, 1.0),
            ];
        }
    }
    let out_space = if convert_out_to_lut {
        if space == OutputColorSpace::DisplayP3 {
            lin = smooth_p3_to_srgb_linear(lin);
            OutputColorSpace::Srgb
        } else {
            let conv = mat3_vec(
                SRGB_TO_DISPLAY_P3_LINEAR,
                [lin[0] as f64, lin[1] as f64, lin[2] as f64],
            );
            lin = [
                (conv[0] as f32).clamp(0.0, 1.0),
                (conv[1] as f32).clamp(0.0, 1.0),
                (conv[2] as f32).clamp(0.0, 1.0),
            ];
            OutputColorSpace::DisplayP3
        }
    } else {
        space
    };
    [
        linear_to_oetf(lin[0], out_space),
        linear_to_oetf(lin[1], out_space),
        linear_to_oetf(lin[2], out_space),
    ]
}

/// Chromaticity-preserving luminance-ratio OETF Schlick LUT bias (`0.461 -> in_mid` on neutral gray,
/// exact `R:G:B` ratio preservation on skin/red/sky). Matches WGSL & GLSL bit-for-bit.
#[inline]
pub fn apply_lut_bias_luma(base: [f32; 3], g: f32, space: OutputColorSpace) -> [f32; 3] {
    if !(0.1..0.999).contains(&g) {
        return base;
    }
    let lin = [
        oetf_to_linear(base[0], space),
        oetf_to_linear(base[1], space),
        oetf_to_linear(base[2], space),
    ];
    prepare_lut_input_from_linear(lin, g, false, space)
}

/// Returns `true` only when a non-identity 3D LUT is actively applied (`strength > 0`).
#[inline]
pub fn has_non_identity_lut(lut_title: Option<&str>, strength: f32) -> bool {
    strength > 0.0
        && lut_title
            .map(|t| !t.eq_ignore_ascii_case("Neutral"))
            .unwrap_or(false)
}

/// Exact inverse of `AGX_INSET` computed in f64 (used by tests to verify constant parity).
pub fn compute_agx_outset_exact() -> [[f64; 3]; 3] {
    mat3_inv(AGX_INSET).expect("AGX_INSET is invertible")
}

/// Pre-DRT Gamut Compression delegated to `cam-colorimetry` (bit-exact on ALL in-gamut `[0, +inf)^3`).
#[inline]
pub fn compress_gamut_linear(rgb: [f32; 3]) -> [f32; 3] {
    cam_colorimetry::compress_gamut_linear(rgb)
}

/// Canonical HDR-coherent OpenDRT delegated to `cam-colorimetry` (zero HDR shadow drop + const-luma Abney).
#[inline]
pub fn apply_opendrt_linear_for_space(
    rgb: [f32; 3],
    peak_nits_ratio: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    cam_colorimetry::apply_opendrt_linear(rgb, peak_nits_ratio, to_gamut(space))
}

#[inline]
pub fn apply_opendrt_linear(rgb: [f32; 3], peak_nits_ratio: f32) -> [f32; 3] {
    apply_opendrt_linear_for_space(rgb, peak_nits_ratio, OutputColorSpace::DisplayP3)
}

/// Canonical HDR-coherent AgX delegated to `cam-colorimetry` (zero hard-clip via const-luma projection).
#[inline]
pub fn apply_agx_linear_for_space(
    rgb: [f32; 3],
    peak_nits_ratio: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    cam_colorimetry::apply_agx_linear(rgb, peak_nits_ratio, to_gamut(space))
}

#[inline]
pub fn apply_agx_linear(rgb: [f32; 3], peak_nits_ratio: f32) -> [f32; 3] {
    apply_agx_linear_for_space(rgb, peak_nits_ratio, OutputColorSpace::DisplayP3)
}

/// Photographic base curve (`DrtMode::Standard`, no HAL curve), delegated to `cam-colorimetry`.
#[inline]
pub fn apply_standard_linear_for_space(
    rgb: [f32; 3],
    peak_nits_ratio: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    cam_colorimetry::apply_standard_linear(rgb, peak_nits_ratio, to_gamut(space))
}

#[inline]
pub fn apply_standard_linear(rgb: [f32; 3], peak_nits_ratio: f32) -> [f32; 3] {
    apply_standard_linear_for_space(rgb, peak_nits_ratio, OutputColorSpace::DisplayP3)
}

/// Photographic base curve (`DrtMode::Standard`) when HAL `TONEMAP_CURVE` is active, delegated to `cam-colorimetry`.
#[inline]
pub fn apply_standard_hal_linear_for_space(
    rgb: [f32; 3],
    peak_nits_ratio: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    cam_colorimetry::apply_standard_hal_linear(rgb, peak_nits_ratio, to_gamut(space))
}

#[inline]
pub fn apply_standard_hal_linear(rgb: [f32; 3], peak_nits_ratio: f32) -> [f32; 3] {
    apply_standard_hal_linear_for_space(rgb, peak_nits_ratio, OutputColorSpace::DisplayP3)
}

#[inline]
pub fn apply_drt_linear_for_space(
    rgb: [f32; 3],
    drt_mode: DrtMode,
    peak_nits_ratio: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    match drt_mode {
        DrtMode::OpenDrt => apply_opendrt_linear_for_space(rgb, peak_nits_ratio, space),
        DrtMode::AgX => apply_agx_linear_for_space(rgb, peak_nits_ratio, space),
        DrtMode::Standard => apply_standard_linear_for_space(rgb, peak_nits_ratio, space),
    }
}

#[inline]
pub fn apply_drt_linear(rgb: [f32; 3], drt_mode: DrtMode, peak_nits_ratio: f32) -> [f32; 3] {
    apply_drt_linear_for_space(rgb, drt_mode, peak_nits_ratio, OutputColorSpace::DisplayP3)
}

/// Applies the chosen Display Rendering Transform and OETF encoding (returns [0, 1] display RGB).
#[inline]
pub fn apply_drt_pixel(
    linear_rgb: [f32; 3],
    drt_mode: DrtMode,
    output_space: OutputColorSpace,
    exposure_ev: f32,
) -> [f32; 3] {
    let ev_gain = 2.0_f32.powf(exposure_ev);
    let exposed = [
        linear_rgb[0] * ev_gain,
        linear_rgb[1] * ev_gain,
        linear_rgb[2] * ev_gain,
    ];
    let mapped = apply_drt_linear_for_space(exposed, drt_mode, 1.0, output_space);
    [
        linear_to_oetf(mapped[0], output_space),
        linear_to_oetf(mapped[1], output_space),
        linear_to_oetf(mapped[2], output_space),
    ]
}

/// Smooth diffuse-white / highlight gate ensuring shadows AND diffuse indoor walls (`<= 0.55` ref)
/// receive `0.0` GainMap while true specular highlights / HDR+ bursts (`>= 0.85` ref) get full OLED headroom!
/// Uses `0.45 * Y + 0.55 * peak_c` so bright neon highlights still lift while deep shadows stay gated.
#[inline]
fn gainmap_shadow_gate_space(sdr_base_lin: [f32; 3], space: OutputColorSpace) -> f32 {
    let lw = lum_weights(space);
    let y = lw[0] * sdr_base_lin[0] + lw[1] * sdr_base_lin[1] + lw[2] * sdr_base_lin[2];
    let peak_c = sdr_base_lin[0].max(sdr_base_lin[1]).max(sdr_base_lin[2]);
    let ref_v = 0.45 * y + 0.55 * peak_c;
    let t = ((ref_v - 0.55) / (0.85 - 0.55)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// LUT-aware coherent per-channel HDR GainMap in log2 stops `[0, max_boost_stops]`.
/// Smoothly blends per-channel ratio toward scalar luminance ratio on low-saturation/B&W outputs
/// so monochrome LUTs (e.g. Leica M9 B&W) NEVER turn into colored neon HDR!
#[inline]
pub fn derive_gainmap_stops_rgb_for_space_gated(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    gate_lin: [f32; 3],
    max_boost_stops: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    let cap = max_boost_stops.max(0.5);
    let eps = HDR_GAINMAP_OFFSET;
    let gate = gainmap_shadow_gate_space(gate_lin, space);
    if gate <= 0.0 {
        return [0.0; 3];
    }
    let lw = lum_weights(space);
    let y_sdr_drt = lw[0] * sdr_drt_lin[0] + lw[1] * sdr_drt_lin[1] + lw[2] * sdr_drt_lin[2];
    let y_hdr_drt = lw[0] * hdr_drt_lin[0] + lw[1] * hdr_drt_lin[1] + lw[2] * hdr_drt_lin[2];
    let ratio_y = (y_hdr_drt + eps) / (y_sdr_drt + eps);
    let fin_max = sdr_final_lin[0].max(sdr_final_lin[1]).max(sdr_final_lin[2]);
    let fin_min = sdr_final_lin[0].min(sdr_final_lin[1]).min(sdr_final_lin[2]);
    let fin_sat = ((fin_max - fin_min) / fin_max.max(1e-4)).clamp(0.0, 1.0);
    // Deadzone 0..4% saturation keeps pure & warm-tinted B&W LUTs strictly achromatic!
    let ws = ((fin_sat - 0.04) / 0.14).clamp(0.0, 1.0);
    let w_rgb = ws * ws * (3.0 - 2.0 * ws);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let ratio_c = (hdr_drt_lin[c] + eps) / (sdr_drt_lin[c] + eps);
        let ratio = ratio_y + (ratio_c - ratio_y) * w_rgb;
        let hdr_final_c = (sdr_final_lin[c] * ratio).max(sdr_final_lin[c]);
        out[c] = ((hdr_final_c + eps) / (sdr_final_lin[c] + eps))
            .log2()
            .clamp(0.0, cap)
            * gate;
    }
    out
}

#[inline]
pub fn derive_gainmap_stops_rgb_for_space(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    max_boost_stops: f32,
    space: OutputColorSpace,
) -> [f32; 3] {
    derive_gainmap_stops_rgb_for_space_gated(
        sdr_drt_lin,
        hdr_drt_lin,
        sdr_final_lin,
        sdr_drt_lin,
        max_boost_stops,
        space,
    )
}

#[inline]
pub fn derive_gainmap_stops_rgb(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    max_boost_stops: f32,
) -> [f32; 3] {
    derive_gainmap_stops_rgb_for_space(
        sdr_drt_lin,
        hdr_drt_lin,
        sdr_final_lin,
        max_boost_stops,
        OutputColorSpace::DisplayP3,
    )
}

/// LUT-aware coherent luminance HDR GainMap in log2 stops `[0, max_boost_stops]`.
#[inline]
pub fn derive_gainmap_stops_luma_for_space_gated(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    gate_lin: [f32; 3],
    max_boost_stops: f32,
    space: OutputColorSpace,
) -> f32 {
    let cap = max_boost_stops.max(0.5);
    let eps = HDR_GAINMAP_OFFSET;
    let gate = gainmap_shadow_gate_space(gate_lin, space);
    if gate <= 0.0 {
        return 0.0;
    }
    let lw = lum_weights(space);
    let y_sdr_drt = lw[0] * sdr_drt_lin[0] + lw[1] * sdr_drt_lin[1] + lw[2] * sdr_drt_lin[2];
    let y_hdr_drt = lw[0] * hdr_drt_lin[0] + lw[1] * hdr_drt_lin[1] + lw[2] * hdr_drt_lin[2];
    let y_sdr_fin = lw[0] * sdr_final_lin[0] + lw[1] * sdr_final_lin[1] + lw[2] * sdr_final_lin[2];
    let ratio = (y_hdr_drt + eps) / (y_sdr_drt + eps);
    let y_hdr_fin = (y_sdr_fin * ratio).max(y_sdr_fin);
    ((y_hdr_fin + eps) / (y_sdr_fin + eps))
        .log2()
        .clamp(0.0, cap)
        * gate
}

/// LUT-aware coherent luminance HDR GainMap in log2 stops `[0, max_boost_stops]`.
#[inline]
pub fn derive_gainmap_stops_luma_for_space(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    max_boost_stops: f32,
    space: OutputColorSpace,
) -> f32 {
    derive_gainmap_stops_luma_for_space_gated(
        sdr_drt_lin,
        hdr_drt_lin,
        sdr_final_lin,
        sdr_drt_lin,
        max_boost_stops,
        space,
    )
}

#[inline]
pub fn derive_gainmap_stops_luma(
    sdr_drt_lin: [f32; 3],
    hdr_drt_lin: [f32; 3],
    sdr_final_lin: [f32; 3],
    max_boost_stops: f32,
) -> f32 {
    derive_gainmap_stops_luma_for_space(
        sdr_drt_lin,
        hdr_drt_lin,
        sdr_final_lin,
        max_boost_stops,
        OutputColorSpace::DisplayP3,
    )
}

/// Derives a single-channel GainMap byte (compatibility helper for tests).
#[inline]
pub fn derive_gainmap_byte(
    linear_rgb: [f32; 3],
    drt_mode: DrtMode,
    exposure_ev: f32,
    max_boost_stops: f32,
) -> u8 {
    let ev_gain = 2.0_f32.powf(exposure_ev);
    let exposed = [
        linear_rgb[0] * ev_gain,
        linear_rgb[1] * ev_gain,
        linear_rgb[2] * ev_gain,
    ];
    let cap = max_boost_stops.max(0.5);
    let sdr = apply_drt_linear(exposed, drt_mode, 1.0);
    let hdr = apply_drt_linear(exposed, drt_mode, 2.0_f32.powf(cap));
    let stops = derive_gainmap_stops_luma(sdr, hdr, sdr, cap);
    ((stops / cap) * 255.0).round().clamp(0.0, 255.0) as u8
}

/// 4x4 box-averaged anti-aliased GainMap downsampler in log2-stops domain.
pub fn downsample_gainmap_4x4_for_space(
    full_stops: &[[f32; 3]],
    width: u32,
    height: u32,
    max_boost_stops: f32,
    rgb_mode: bool,
    space: OutputColorSpace,
) -> (Vec<u8>, u32, u32) {
    let lw = lum_weights(space);
    let w = width as usize;
    let h = height as usize;
    let gm_w = (width / 4).max(1) as usize;
    let gm_h = (height / 4).max(1) as usize;
    let cap = max_boost_stops.max(0.5);
    let channels = if rgb_mode { 3 } else { 1 };
    let mut out = vec![0u8; gm_w * gm_h * channels];
    for gy in 0..gm_h {
        let y0 = gy * 4;
        let y1 = (y0 + 4).min(h);
        for gx in 0..gm_w {
            let x0 = gx * 4;
            let x1 = (x0 + 4).min(w);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let s = full_stops[y * w + x];
                    sum[0] += s[0];
                    sum[1] += s[1];
                    sum[2] += s[2];
                    cnt += 1.0;
                }
            }
            let inv = if cnt > 0.0 { 1.0 / cnt } else { 0.0 };
            let idx = (gy * gm_w + gx) * channels;
            if rgb_mode {
                out[idx] = ((sum[0] * inv / cap) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[idx + 1] = ((sum[1] * inv / cap) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[idx + 2] = ((sum[2] * inv / cap) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                let y = lw[0] * sum[0] + lw[1] * sum[1] + lw[2] * sum[2];
                out[idx] = ((y * inv / cap) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (out, gm_w as u32, gm_h as u32)
}

pub fn downsample_gainmap_4x4(
    full_stops: &[[f32; 3]],
    width: u32,
    height: u32,
    max_boost_stops: f32,
    rgb_mode: bool,
) -> (Vec<u8>, u32, u32) {
    downsample_gainmap_4x4_for_space(
        full_stops,
        width,
        height,
        max_boost_stops,
        rgb_mode,
        OutputColorSpace::DisplayP3,
    )
}

/// True full-width Schuchman TPDF dither in `[-1.0, +1.0]` LSB (delegated to `cam-colorimetry`).
/// Matches WGSL `tpdf_dither(x, y, ch)` bit-for-bit.
#[inline]
pub fn tpdf_dither(x: u32, y: u32, ch: u32) -> f32 {
    cam_colorimetry::tpdf_dither_lsb(x, y, ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bw_output_with_rgb_gainmap_stays_strictly_achromatic() {
        // Red neon source developed through a B&W LUT (R==G==B output)
        let exposed = [4.0f32, 0.05, 0.05];
        let sdr = apply_standard_linear(exposed, 1.0);
        let hdr = apply_standard_linear(exposed, 2.0_f32.powf(2.3));
        let bw_final = [0.65f32, 0.65, 0.65];
        let stops = derive_gainmap_stops_rgb_for_space(sdr, hdr, bw_final, 2.3, OutputColorSpace::DisplayP3);
        assert!(stops[0] > 0.05, "expected positive HDR lift on bright neon highlight, got {stops:?}");
        assert!((stops[0] - stops[1]).abs() < 1e-5 && (stops[1] - stops[2]).abs() < 1e-5,
            "B&W output MUST produce strictly achromatic GainMap stops, got {stops:?}");
        // Low-luminance saturated blue must NOT falsely trigger HDR GainMap!
        let sat_blue = [0.02f32, 0.02, 0.90];
        let gate_blue = gainmap_shadow_gate_space(sat_blue, OutputColorSpace::DisplayP3);
        assert_eq!(gate_blue, 0.0, "saturated low-luma blue must not trigger HDR boost");
    }

    #[test]
    fn agx_outset_is_exact_inverse() {
        let exact = compute_agx_outset_exact();
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (exact[r][c] - AGX_OUTSET[r][c] as f64).abs() < 1e-5,
                    "AGX_OUTSET mismatch at ({r},{c})"
                );
            }
        }
        // Check identity product
        for r in 0..3 {
            for c in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += AGX_OUTSET[r][k] as f64 * AGX_INSET[k][c];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-5, "I[{r},{c}] = {s}");
            }
        }
    }

    #[test]
    fn opendrt_and_agx_anchor_middle_gray_exactly() {
        for peak in [1.0_f32, 2.5, 5.656854] {
            let od = apply_opendrt_linear([0.18, 0.18, 0.18], peak);
            assert!(
                (od[1] - 0.18).abs() < 1e-3,
                "OpenDRT mid-gray drift at peak={peak}: {:?}",
                od
            );
            assert!((od[0] - od[1]).abs() < 1e-4 && (od[2] - od[1]).abs() < 1e-4);

            let ag = apply_agx_linear([0.18, 0.18, 0.18], peak);
            assert!(
                (ag[1] - 0.18).abs() < 1e-3,
                "AgX mid-gray drift at peak={peak}: {:?}",
                ag
            );
            assert!((ag[0] - ag[1]).abs() < 1e-3 && (ag[2] - ag[1]).abs() < 1e-3);
        }
    }

    #[test]
    fn negative_wide_gamut_compresses_smoothly() {
        let out = compress_gamut_linear([1.2, 0.25, -0.18]);
        assert!(out[0] > 0.5 && out[1] > 0.0 && out[2] >= 0.0);
        assert!(out[2] < out[1]);
    }

    #[test]
    fn aces_rgc_preserves_colorchecker_and_compresses_out_of_gamut_blue() {
        // Inside Display P3 reflective gamut (including deep wood & pure sRGB red in P3): 100% untouched!
        for col in [
            [0.54f32, 0.30, 0.215],
            [0.33, 0.15, 0.02],
            [0.8225, 0.0332, 0.0171],
        ] {
            let out = compress_gamut_linear(col);
            for c in 0..3 {
                assert!((out[c] - col[c]).abs() < 1e-6, "in-gamut color {col:?} distorted -> {out:?}");
            }
        }
        // Extreme out-of-gamut blue LED: pulled >= 0 smoothly without hard clip.
        let led = compress_gamut_linear([-0.22, 0.05, 1.45]);
        assert!(led[0] >= 0.0 && led[1] > 0.0 && led[2] > 1.0);
        // Abney highlight compensation leaves neutral gray perfectly achromatic.
        let g = apply_opendrt_linear([3.5, 3.5, 3.5], 1.0);
        assert!((g[0] - g[1]).abs() < 1e-5 && (g[2] - g[1]).abs() < 1e-5);
    }

    #[test]
    fn luma_adrc_and_luma_schlick_preserve_exact_red_chromaticity() {
        let wood = [0.33f32, 0.15, 0.02];
        let mut fit = AdrcFit::identity(0.0);
        for i in 0..=64 {
            let x = (i as f32 / 64.0).powi(2);
            fit.adrc_lut[i] = eval_adrc_linear(x, 1.25, 2.4, 0.15);
        }
        fit.applied = true;
        let boosted = apply_adrc_luma_ratio(wood, fit, OutputColorSpace::DisplayP3);
        let rg_in = wood[0] / wood[1];
        let rb_in = wood[0] / wood[2];
        assert!(((boosted[0] / boosted[1]) - rg_in).abs() < 1e-5, "ADRC drifted R/G");
        assert!(((boosted[0] / boosted[2]) - rb_in).abs() < 1e-4, "ADRC drifted R/B");

        let skin_oetf = [0.72f32, 0.56, 0.46];
        let biased = apply_lut_bias_luma(skin_oetf, 0.60, OutputColorSpace::DisplayP3);
        let lin_in = [
            oetf_to_linear(skin_oetf[0], OutputColorSpace::DisplayP3),
            oetf_to_linear(skin_oetf[1], OutputColorSpace::DisplayP3),
            oetf_to_linear(skin_oetf[2], OutputColorSpace::DisplayP3),
        ];
        let lin_out = [
            oetf_to_linear(biased[0], OutputColorSpace::DisplayP3),
            oetf_to_linear(biased[1], OutputColorSpace::DisplayP3),
            oetf_to_linear(biased[2], OutputColorSpace::DisplayP3),
        ];
        assert!(
            ((lin_out[0] / lin_out[1]) - (lin_in[0] / lin_in[1])).abs() < 1e-4,
            "Luma Schlick drifted skin linear R/G"
        );
    }

    #[test]
    fn agx_and_opendrt_shadows_stay_deep_and_zero_gainmap() {
        for mode in [DrtMode::OpenDrt, DrtMode::AgX] {
            let s1 = apply_drt_pixel([0.001, 0.001, 0.001], mode, OutputColorSpace::DisplayP3, 0.0);
            let s2 = apply_drt_pixel([0.01, 0.01, 0.01], mode, OutputColorSpace::DisplayP3, 0.0);
            assert!(
                s1[1] < 0.01,
                "{mode:?} x=0.001 shadow too lifted: {}",
                s1[1]
            );
            assert!(
                s2[1] < 0.06,
                "{mode:?} x=0.01 shadow too lifted: {}",
                s2[1]
            );
            assert_eq!(
                derive_gainmap_byte([0.05, 0.05, 0.05], mode, 0.0, 2.5),
                0,
                "{mode:?} shadow must have zero GainMap"
            );
        }
    }

    #[test]
    fn standard_drt_preserves_midtone_saturation_and_c1_shoulder() {
        let mid = apply_standard_linear([0.18, 0.18, 0.18], 1.0);
        assert!((mid[1] - 0.18).abs() < 1e-5);
        let red_in = [0.60, 0.08, 0.06];
        let red_rgc = compress_gamut_linear(red_in);
        let red_out = apply_standard_linear(red_in, 1.0);
        for c in 0..3 {
            assert!((red_out[c] - red_rgc[c]).abs() < 1e-5, "Standard DRT should preserve vivid red < knee");
        }
        let w1 = apply_standard_linear([1.0, 1.0, 1.0], 1.0);
        let w4 = apply_standard_linear([4.0, 4.0, 4.0], 1.0);
        assert!((w1[1] - 0.86).abs() < 1e-3, "1.0 -> 0.86 expected, got {}", w1[1]);
        assert!(w4[1] > w1[1] && w4[1] < 1.0, "4.0 shoulder broken: {}", w4[1]);
        let w4_hdr = apply_standard_linear([4.0, 4.0, 4.0], 5.656854);
        assert!((w4_hdr[1] - 4.0).abs() < 1e-3, "HDR linear < knee should stay 1:1, got {}", w4_hdr[1]);
    }

    #[test]
    fn viewfinder_adrc_fit_recovers_spectra_boost_and_keeps_daylight_identity() {
        let mut base = [0.0f32; 65];
        for (i, slot) in base.iter_mut().enumerate() {
            let u = i as f32 / 64.0;
            *slot = linear_to_oetf(u * u, OutputColorSpace::DisplayP3);
        }
        base[0] = 0.0;
        base[64] = 1.0;
        // 1. Daylight with no ADRC: VF == base(RAW) -> must stay identity!
        let day_raw = [0.02f32, 0.05, 0.09, 0.14, 0.20, 0.28, 0.40, 0.58, 0.78];
        let mut day_vf = [0.0f32; 9];
        for i in 0..9 {
            day_vf[i] = eval_hal_tonemap_sqrt65(day_raw[i], &base);
        }
        let (_, fit_day) = fit_viewfinder_adrc_to_hal_curve(&base, &day_raw, &day_vf);
        assert!(!fit_day.applied && (fit_day.g_shadow - 1.0).abs() < 1e-4);

        // 2. High-contrast indoor scene with ~2.4x Spectra ISP ADRC -> must recover smooth monotonic curve!
        let mut hdr_vf = [0.0f32; 9];
        for i in 0..9 {
            hdr_vf[i] = eval_hal_tonemap_sqrt65(eval_adrc_linear(day_raw[i], 1.0, 2.4, 0.15), &base);
        }
        let (composed, fit_hdr) = fit_viewfinder_adrc_to_hal_curve(&base, &day_raw, &hdr_vf);
        assert!(fit_hdr.applied && fit_hdr.g_shadow > 1.8, "failed to recover ADRC: {fit_hdr:?}");
        for w in composed.windows(2) {
            assert!(w[0] <= w[1] + 1e-6, "composed curve non-monotonic: {w:?}");
        }
        assert_eq!(composed[0], 0.0);
        assert_eq!(composed[64], 1.0);
        for i in 0..9 {
            let pred = eval_hal_tonemap_sqrt65(day_raw[i], &composed);
            assert!(
                (pred - hdr_vf[i]).abs() < 0.02,
                "ADRC mismatch at q[{i}]: pred={pred:.4} vs vf={:.4}",
                hdr_vf[i]
            );
        }
    }

    #[test]
    fn adrc_pava_pchip_preserves_per_channel_hal_tm_on_sm8850_ltm_and_keeps_pure_scurve() {
        // Real SM8850 diag[6]/diag[7] shape: (0.05 -> 0.122, 0.18 -> 0.407, 0.50 -> 0.784).
        let anchors: [(f32, f32); 5] = [(0.0, 0.0), (0.05, 0.122), (0.18, 0.407), (0.50, 0.784), (1.0, 1.0)];
        let mut sm_hal = [0.0f32; 65];
        for (i, slot) in sm_hal.iter_mut().enumerate() {
            let u = i as f32 / 64.0;
            let x = u * u;
            let mut y = x;
            for w in anchors.windows(2) {
                if x >= w[0].0 && x <= w[1].0 {
                    let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
                    y = w[0].1 + t * (w[1].1 - w[0].1);
                    break;
                }
            }
            *slot = y;
        }
        // 1. Real VF2/PH4 under-desk SM8850 measurements: MUST KEEP HAL_TM (never drop to sRGB OETF!)
        //    while matching VF2/PH4 quantiles EVEN BETTER than the old dropped-HAL fallback!
        let raw_q = [0.0039f32, 0.0059, 0.0074, 0.0126, 0.0250, 0.0324, 0.0650, 0.1030, 0.2800];
        let vf_q = [0.202f32, 0.162, 0.226, 0.281, 0.408, 0.457, 0.540, 0.617, 0.720];
        let (hal_sel, fit) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &vf_q,
            Some(raw_q),
            0.0,
            false,
        );
        let hal_tm = hal_sel.expect("MUST preserve per-channel SM8850 HAL_TM on LTM preview!");
        assert!(fit.applied && fit.g_shadow >= 4.0, "unexpected fit: {fit:?}");
        // Strict monotonicity across 200 samples through HAL_TM:
        let mut prev = -1.0f32;
        for i in 0..=200 {
            let x = i as f32 / 200.0;
            let xa = eval_adrc_lut(x, &fit.adrc_lut);
            let sdr = apply_standard_hal_linear([xa, xa, xa], 1.0)[1];
            let y = eval_hal_tonemap_sqrt65(sdr, &hal_tm);
            assert!(y >= prev - 1e-6, "non-monotonic ADRC+HAL at x={x}: {y} < {prev}");
            prev = y;
        }
        let mse: f32 = raw_q
            .iter()
            .zip(vf_q.iter())
            .map(|(&r, &v)| {
                let xa = eval_adrc_lut(r, &fit.adrc_lut);
                let p = eval_hal_tonemap_sqrt65(apply_standard_hal_linear([xa, xa, xa], 1.0)[1], &hal_tm);
                (p - v) * (p - v)
            })
            .sum::<f32>()
            / raw_q.len() as f32;
        assert!(
            mse.sqrt() < 0.022,
            "RMSE too high on real SM8850 VF2/PH4 curve with HAL_TM kept: {:.4} ({fit:?})",
            mse.sqrt()
        );
        // Net displayed lift EV (post-HAL) must stay realistic (not inflated by raw pre-HAL gain!).
        let lift = adrc_denoise_lift_ev(fit);
        assert!(lift > 0.6 && lift <= 2.0, "unexpected net ADRC denoise lift EV: {lift}");

        // 2. Pure SM8850 S-curve (no LTM): must preserve hal_tm with identity ADRC!
        let pure_raw = [0.02f32, 0.05, 0.09, 0.14, 0.20, 0.28, 0.40, 0.58, 0.78];
        let pure_vf: [f32; 9] = pure_raw.map(|x| {
            eval_hal_tonemap_sqrt65(apply_standard_hal_linear([x, x, x], 1.0)[1], &sm_hal)
        });
        let (hal_pure, fit_pure) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &pure_vf,
            Some(pure_raw),
            0.0,
            false,
        );
        assert!(hal_pure.is_some() && !fit_pure.applied, "pure S-curve must stay on hal_tm with identity ADRC");
        assert_eq!(adrc_denoise_lift_ev(fit_pure), 0.0);

        // 3. Fewer than 3 valid quantiles on steep HAL (very dark night scene): must safely drop steep HAL!
        let dark_raw = [0.0001f32, 0.0002, 0.0003, 0.0004, 0.0005, 0.0007, 0.0009, 0.002, 0.005];
        let dark_vf = [0.005f32, 0.006, 0.008, 0.010, 0.012, 0.014, 0.018, 0.040, 0.090];
        let (hal_dark, fit_dark) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &dark_vf,
            Some(dark_raw),
            0.35,
            false,
        );
        assert!(hal_dark.is_none() && !fit_dark.applied && (fit_dark.extra_ev - 0.35).abs() < 1e-5);

        // 4. Mild non-steep OEM curve paired with strong preview LTM: keeps curve & fits smoothly!
        let mild_hal: [f32; 65] = std::array::from_fn(|i| {
            let u = i as f32 / 64.0;
            linear_to_oetf(u * u, OutputColorSpace::DisplayP3)
        });
        let (hal_mild, fit_mild) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &mild_hal,
            &vf_q,
            Some(raw_q),
            0.0,
            false,
        );
        assert!(hal_mild.is_some() && fit_mild.applied && fit_mild.g_shadow >= 4.0);
    }

    #[test]
    fn max_c_shoulder_eliminates_saturated_highlight_hard_clipping() {
        // Bright saturated pink [1.25, 0.50, 0.62] used to hard-clip R -> 1.0 (R/G collapsing 2.5 -> 2.0!).
        let pink = [1.25f32, 0.50, 0.62];
        let out = apply_standard_hal_linear(pink, 1.0);
        assert!(out[0] < 1.0 && out[0] > 0.94, "expected smooth shoulder < 1.0, got {out:?}");
        // Exact hue preservation above knee (modulo tiny specular desat strictly above 0.90):
        let rg = out[0] / out[1];
        assert!(rg > 2.35, "bright pink R/G collapsed by hard clipping: {rg:.3} ({out:?})");
        // Smooth P3 -> sRGB constant-luminance projection preserves 100% of in-sRGB colors & vivid P3 red hue!
        let in_srgb_p3 = mat3_vec(SRGB_TO_DISPLAY_P3_LINEAR, [0.8, 0.25, 0.1]);
        let round = smooth_p3_to_srgb_linear([in_srgb_p3[0] as f32, in_srgb_p3[1] as f32, in_srgb_p3[2] as f32]);
        assert!((round[0] - 0.8).abs() < 1e-5 && (round[1] - 0.25).abs() < 1e-5 && (round[2] - 0.1).abs() < 1e-5);
        let p3_red = smooth_p3_to_srgb_linear([0.95, 0.05, 0.05]);
        assert!(p3_red[0] <= 1.0 && p3_red[1] >= 0.0 && p3_red[2] >= 0.0);
        // Constant luminance preserved!
        let y_in = lum_weights(OutputColorSpace::DisplayP3)[0] * 0.95
            + lum_weights(OutputColorSpace::DisplayP3)[1] * 0.05
            + lum_weights(OutputColorSpace::DisplayP3)[2] * 0.05;
        let y_out = lum_weights(OutputColorSpace::Srgb)[0] * p3_red[0]
            + lum_weights(OutputColorSpace::Srgb)[1] * p3_red[1]
            + lum_weights(OutputColorSpace::Srgb)[2] * p3_red[2];
        assert!((y_in - y_out).abs() < 1e-4, "luminance drifted: {y_in} -> {y_out}");
    }

    #[test]
    fn standard_plus_display_lut_keeps_hal_curve_and_logshaper_bypasses() {
        // Synthetic HAL curve that lifts shadows aggressively above plain sRGB OETF.
        let mut lifted_hal = [0.0f32; 65];
        for (i, slot) in lifted_hal.iter_mut().enumerate() {
            let u = i as f32 / 64.0;
            let x = u * u;
            *slot = linear_to_oetf((x * 1.9).min(1.0), OutputColorSpace::DisplayP3);
        }
        lifted_hal[0] = 0.0;
        lifted_hal[64] = 1.0;

        let raw_q = [0.02f32, 0.05, 0.09, 0.14, 0.20, 0.28, 0.40, 0.58, 0.78];
        let mut vf_q = [0.0f32; 9];
        for i in 0..9 {
            vf_q[i] = eval_hal_tonemap_sqrt65(raw_q[i], &lifted_hal);
        }
        // Display-referred mode (bypass_hal_curve = false): keeps HAL curve so ADRC stays identity
        // with zero shadow double-lift and 1.0 -> 1.0 white anchor (matches viewfinder S-curve + LUT!).
        let (hal_disp, fit_disp) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &lifted_hal,
            &vf_q,
            Some(raw_q),
            0.0,
            false,
        );
        assert!(hal_disp.is_some() && !fit_disp.applied);

        // LogShaper (bypass_hal_curve = true): suppresses HAL curve and fits ADRC to standard OETF.
        let (hal_log, fit_log) = resolve_pass2_tone_sync_for_lut(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            &lifted_hal,
            &vf_q,
            Some(raw_q),
            0.0,
            true,
        );
        assert!(hal_log.is_none(), "bypass_hal_curve must suppress hal_out");
        assert!(
            fit_log.applied && (fit_log.k_exp > 1.1 || fit_log.g_shadow > 1.2),
            "expected ADRC to compensate bypassed HAL curve lift, got {fit_log:?}"
        );
    }

    #[test]
    fn hal_tonemap_per_channel_matches_spectra_vf_and_neutral_gray() {
        let knots = [(0.0f32, 0.0f32), (0.05, 0.1216), (0.18, 0.4070), (0.50, 0.7840), (1.0, 1.0)];
        let mut sm_hal = [0.0f32; 65];
        for i in 0..=64 {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = 1.0;
            for w in knots.windows(2) {
                if x <= w[1].0 {
                    let t = ((x - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
                    y = w[0].1 + (w[1].1 - w[0].1) * t;
                    break;
                }
            }
            sm_hal[i] = y;
        }
        // Neutral grays must stay strictly achromatic and match scalar eval_hal_tonemap_sqrt65.
        for g in [0.0f32, 0.01, 0.05, 0.18, 0.50, 0.85, 1.0] {
            let o = apply_hal_tonemap_per_channel([g, g, g], &sm_hal);
            let want = eval_hal_tonemap_sqrt65(g, &sm_hal);
            for ch in o {
                assert!((ch - want).abs() < 1e-6, "gray {g}: got {ch}, want {want}");
            }
        }
        // Real SM8850 v43 wood drawer & blue cap pre-TM linear P3 colors must retain Spectra ISP
        // per-channel R/G and B/G separation (no v1.0.3 red collapse or blue wash-out).
        let to_lin = |u: [f32; 3]| [
            oetf_to_linear(u[0], OutputColorSpace::DisplayP3),
            oetf_to_linear(u[1], OutputColorSpace::DisplayP3),
            oetf_to_linear(u[2], OutputColorSpace::DisplayP3),
        ];
        let wood_lin = to_lin(apply_hal_tonemap_per_channel([0.263, 0.166, 0.063], &sm_hal));
        let wood_in_rg = 0.263f32 / 0.166f32;
        let wood_rg = wood_lin[0] / wood_lin[1].max(1e-5);
        assert!(
            wood_rg >= 1.85 && wood_rg > wood_in_rg * 1.15,
            "wood R/G suppressed: {wood_rg:.3} (input {wood_in_rg:.3}, expected >= 1.85)"
        );

        let blue_lin = to_lin(apply_hal_tonemap_per_channel([0.074, 0.184, 0.559], &sm_hal));
        let blue_bg = blue_lin[2] / blue_lin[1].max(1e-5);
        let blue_rg = blue_lin[0] / blue_lin[1].max(1e-5);
        assert!(blue_bg >= 4.2 && blue_rg <= 0.25, "blue cap washed out: R/G={blue_rg:.3} B/G={blue_bg:.3}");
    }

    #[test]
    fn adrc_11pt_black_anchor_eliminates_veiling_glare_and_preserves_fog() {
        // Real SM8850 steep HAL_TM curve (0.05 -> 0.122, 0.18 -> 0.407, 0.50 -> 0.720)
        let anchors: [(f32, f32); 7] = [
            (0.0, 0.0), (0.01, 0.028), (0.05, 0.122), (0.18, 0.407), (0.50, 0.720), (0.85, 0.945), (1.0, 1.0),
        ];
        let mut sm_hal = [0.0f32; 65];
        for (i, slot) in sm_hal.iter_mut().enumerate() {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = x;
            for w in anchors.windows(2) {
                if x >= w[0].0 && x <= w[1].0 {
                    let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
                    y = w[0].1 + t * (w[1].1 - w[0].1);
                    break;
                }
            }
            *slot = y;
        }
        // 1. Indoor room with RAW veiling glare / noise floor (p02=0.0035) while VF has pure ink blacks (p02=0.000)
        let raw_q11 = [0.0035f32, 0.0070, 0.0150, 0.032, 0.060, 0.095, 0.140, 0.210, 0.300, 0.420, 0.580];
        let vf_q11 = [0.000f32, 0.039, 0.063, 0.155, 0.255, 0.360, 0.458, 0.560, 0.640, 0.720, 0.794];
        let stats = RawSceneStats {
            quantiles: raw_q11[2..11].try_into().unwrap(),
            quantiles_11: raw_q11,
            quantiles_12: [
                raw_q11[0], raw_q11[1], raw_q11[2], raw_q11[3], raw_q11[4], raw_q11[5],
                raw_q11[6], raw_q11[7], raw_q11[8], raw_q11[9], raw_q11[10], 0.72,
            ],
            y_grid_64x48: Vec::new(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: Vec::new(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::default(),
        };
        let (hal_opt, fit, _) = resolve_pass2_tone_sync_v2(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &vf_q11,
            &[],
            Some(&stats),
            0.0,
            false,
        );
        let hal = hal_opt.expect("HAL_TM preserved");
        assert!(fit.applied, "11-pt black-anchored ADRC must apply");
        let eval_oetf = |x: f32| {
            let xa = eval_adrc_lut(x, &fit.adrc_lut);
            eval_hal_tonemap_sqrt65(apply_standard_hal_linear([xa, xa, xa], 1.0)[1], &hal)
        };
        let p02_lsb = eval_oetf(raw_q11[0]) * 255.0;
        let p05_lsb = eval_oetf(raw_q11[1]) * 255.0;
        let p10_lsb = eval_oetf(raw_q11[2]) * 255.0;
        let p50_lsb = eval_oetf(raw_q11[6]) * 255.0;
        assert!(p02_lsb <= 2.0, "black-level veil not locked: p02={p02_lsb:.2} LSB (want <= 2.0)");
        assert!((p05_lsb - vf_q11[1] * 255.0).abs() <= 2.5, "p05 drift: got {p05_lsb:.2}, want {:.2}", vf_q11[1] * 255.0);
        assert!((p10_lsb - vf_q11[2] * 255.0).abs() <= 2.5, "p10 drift: got {p10_lsb:.2}, want {:.2}", vf_q11[2] * 255.0);
        assert!((p50_lsb - vf_q11[6] * 255.0).abs() <= 2.5, "p50 drift: got {p50_lsb:.2}, want {:.2}", vf_q11[6] * 255.0);
        // Zero black-floor noise amplification at LUT knot 1 (x = 1/4096):
        let seg0_gain = fit.adrc_lut[1] * 4096.0;
        assert!(seg0_gain <= 0.50, "black-floor noise amplification at knot 1: gain={seg0_gain:.3}");

        // 2. Foggy/bright scene (vf_p02 = 0.35): must NEVER artificially crush fog into black!
        let fog_raw11 = [0.10f32, 0.12, 0.15, 0.18, 0.21, 0.24, 0.28, 0.33, 0.39, 0.46, 0.55];
        let fog_vf11 = [0.35f32, 0.39, 0.44, 0.49, 0.53, 0.57, 0.61, 0.65, 0.69, 0.74, 0.79];
        let fog_stats = RawSceneStats {
            quantiles: fog_raw11[2..11].try_into().unwrap(),
            quantiles_11: fog_raw11,
            quantiles_12: [
                fog_raw11[0], fog_raw11[1], fog_raw11[2], fog_raw11[3], fog_raw11[4], fog_raw11[5],
                fog_raw11[6], fog_raw11[7], fog_raw11[8], fog_raw11[9], fog_raw11[10], 0.65,
            ],
            y_grid_64x48: Vec::new(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: Vec::new(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::default(),
        };
        let (hal_fog, fit_fog, _) = resolve_pass2_tone_sync_v2(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &fog_vf11,
            &[],
            Some(&fog_stats),
            0.0,
            false,
        );
        let hal_f = hal_fog.unwrap();
        let fog_p02 = eval_hal_tonemap_sqrt65(
            apply_standard_hal_linear([eval_adrc_lut(fog_raw11[0], &fit_fog.adrc_lut); 3], 1.0)[1],
            &hal_f,
        );
        assert!(
            (fog_p02 - fog_vf11[0]).abs() * 255.0 <= 2.5,
            "foggy scene artificially crushed: got {:.1} LSB, want {:.1} LSB",
            fog_p02 * 255.0,
            fog_vf11[0] * 255.0
        );
    }

    #[test]
    fn vf_spatial_ltm_matches_2d_lighting_rejects_uncorrelated_and_locks_blacks() {
        let mut raw_64x48 = vec![0.0f32; 64 * 48];
        let mut vf_16x12 = vec![0.0f32; VF_LTM_LEN];
        for cy in 0..VF_LTM_H {
            for cx in 0..VF_LTM_W {
                // Strong structural luminance pattern across scene + backlit left (+0.32 EV in VF)
                // and overhead-lit right (-0.28 EV in VF)
                let base = 0.04 + 0.35 * ((cy as f32 / 11.0) * 0.7 + ((cx % 4) as f32 / 3.0) * 0.3);
                let ltm_mult = if cx < 8 { 1.28f32 } else { 0.80f32 };
                vf_16x12[cy * VF_LTM_W + cx] = linear_to_oetf((base * ltm_mult).clamp(0.0, 1.0), OutputColorSpace::DisplayP3);
                for dy in 0..4 {
                    for dx in 0..4 {
                        raw_64x48[(cy * 4 + dy) * 64 + (cx * 4 + dx)] = base;
                    }
                }
            }
        }
        let fit = AdrcFit::identity(0.0);
        let sp = VfSpatialLtmGrid::build(&raw_64x48, &vf_16x12, &fit, DrtMode::Standard, None, OutputColorSpace::DisplayP3);
        assert!(sp.correlation >= 0.88 && sp.strength >= 0.40, "expected active VF spatial LTM: corr={} s={}", sp.correlation, sp.strength);
        let g_left = sp.sample_gain(0.15, 0.5);
        let g_right = sp.sample_gain(0.85, 0.5);
        assert!(g_left > 1.12 && g_right < 0.90, "expected left lift >1.12 & right pull <0.90, got ({g_left:.3}, {g_right:.3})");

        // Deep black pixel (0.001) & HDR specular pixel (2.0) MUST stay locked at 1.0x!
        let blk_out = apply_adrc_ltm_spatial([0.001; 3], &fit, None, Some(&sp), 0.15, 0.5, OutputColorSpace::DisplayP3);
        assert!((blk_out[1] - 0.001).abs() < 1e-6, "spatial LTM lifted deep black: {:?}", blk_out);
        let hdr_out = apply_adrc_ltm_spatial([2.0; 3], &fit, None, Some(&sp), 0.15, 0.5, OutputColorSpace::DisplayP3);
        assert!((hdr_out[1] - 2.0).abs() < 1e-5, "spatial LTM altered HDR highlight: {:?}", hdr_out);

        // Uncorrelated / rotated VF grid (simulating rapid camera whip) MUST be rejected!
        let mut bad_vf = vf_16x12.clone();
        bad_vf.reverse();
        let sp_bad = VfSpatialLtmGrid::build(&raw_64x48, &bad_vf, &fit, DrtMode::Standard, None, OutputColorSpace::DisplayP3);
        assert!(sp_bad.strength == 0.0, "uncorrelated VF grid was NOT rejected: corr={} s={}", sp_bad.correlation, sp_bad.strength);
    }

    #[test]
    fn vf_color_sync_matrix_recovers_ipe_color_transform_and_stays_identity_on_monochrome() {
        use crate::ccm::{delta_e_2000, linear_rgb_to_lab};
        // Synthetic SM8850 HAL curve
        let anchors: [(f32, f32); 6] = [
            (0.0, 0.0), (0.05, 0.122), (0.18, 0.407), (0.50, 0.720), (0.85, 0.925), (1.0, 1.0),
        ];
        let mut sm_hal = [0.0f32; 65];
        for (i, slot) in sm_hal.iter_mut().enumerate() {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = x;
            for w in anchors.windows(2) {
                if x >= w[0].0 && x <= w[1].0 {
                    let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
                    y = w[0].1 + t * (w[1].1 - w[0].1);
                    break;
                }
            }
            *slot = y;
        }
        // True Spectra IPE downstream color/SCE/WB-tint matrix (e.g. stillCCM->prevCCM + wood/neutral SCE)
        let m_true: [[f64; 3]; 3] = [
            [0.91, 0.07, 0.02],
            [0.02, 1.01, -0.03],
            [-0.02, 0.05, 0.97],
        ];
        let palette: [[f32; 3]; 12] = [
            [0.32, 0.20, 0.12], // warm wood floor
            [0.18, 0.11, 0.06], // dark cabinet
            [0.40, 0.28, 0.16], // kraft envelope
            [0.24, 0.24, 0.24], // neutral gray felt
            [0.12, 0.16, 0.34], // indigo bag
            [0.52, 0.40, 0.12], // amber organizer
            [0.14, 0.30, 0.18], // foliage green
            [0.46, 0.16, 0.14], // warm red
            [0.15, 0.28, 0.38], // cyan-blue
            [0.36, 0.24, 0.28], // muted magenta
            [0.48, 0.48, 0.48], // white shelf
            [0.09, 0.09, 0.09], // dark shadow gray
        ];
        let mut raw_rgb = vec![[0.0f32; 3]; VF_LTM_LEN];
        let mut vf_rgb_oetf = vec![0.0f32; VF_LTM_LEN * 3];
        for i in 0..VF_LTM_LEN {
            let p = palette[i % palette.len()];
            // Spatial lighting variation (+/-25%) to prove strict exposure orthogonality!
            let spatial_k = 0.80 + 0.45 * ((i / VF_LTM_W) as f32 / 11.0);
            raw_rgb[i] = [p[0], p[1], p[2]];
            let t = mat3_vec(m_true, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let t_exp = [
                (t[0] as f32 * spatial_k).clamp(0.0, 0.90),
                (t[1] as f32 * spatial_k).clamp(0.0, 0.90),
                (t[2] as f32 * spatial_k).clamp(0.0, 0.90),
            ];
            let o = apply_hal_tonemap_per_channel(t_exp, &sm_hal);
            vf_rgb_oetf[i * 3] = o[0];
            vf_rgb_oetf[i * 3 + 1] = o[1];
            vf_rgb_oetf[i * 3 + 2] = o[2];
        }
        let (m_est, corr) = solve_vf_color_sync_matrix(
            &raw_rgb,
            &vf_rgb_oetf,
            Some(&sm_hal),
            OutputColorSpace::DisplayP3,
        )
        .expect("M_sync must converge on chromatic scene with IPE color shift");
        assert!(corr >= 0.90, "expected high luminance correlation, got {corr}");
        // v1.5.0 T1-4: Verify exact chromatic-only luminance invariance (`w^T M_sync = w^T`).
        let lw = lum_weights(OutputColorSpace::DisplayP3);
        let lw64 = [lw[0] as f64, lw[1] as f64, lw[2] as f64];
        for c in 0..3 {
            let col_lum = lw64[0] * m_est[0][c] as f64
                + lw64[1] * m_est[1][c] as f64
                + lw64[2] * m_est[2][c] as f64;
            assert!(
                (col_lum - lw64[c]).abs() < 1e-5,
                "w^T M_sync column {c} violated luminance invariance: got {col_lum:.7}, expected {:.7}",
                lw64[c]
            );
        }
        // Verify ΔE2000 across all 12 diverse patches drops below 1.5 (vs ~4.5+ uncalibrated!)
        // AND per-patch linear Display P3 luminance is strictly preserved by M_sync!
        let mut max_de = 0.0f32;
        for &p in &palette {
            let tgt = mat3_vec(m_true, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let m64 = [
                [m_est[0][0] as f64, m_est[0][1] as f64, m_est[0][2] as f64],
                [m_est[1][0] as f64, m_est[1][1] as f64, m_est[1][2] as f64],
                [m_est[2][0] as f64, m_est[2][1] as f64, m_est[2][2] as f64],
            ];
            let got = mat3_vec(m64, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let y_in = lw64[0] * p[0] as f64 + lw64[1] * p[1] as f64 + lw64[2] * p[2] as f64;
            let y_got = lw64[0] * got[0] + lw64[1] * got[1] + lw64[2] * got[2];
            assert!(
                (y_got - y_in).abs() < 1e-5,
                "M_sync perturbed patch luminance: y_in={y_in:.7}, y_got={y_got:.7}, patch={p:?}"
            );
            let lab_tgt = linear_rgb_to_lab([tgt[0] as f32, tgt[1] as f32, tgt[2] as f32], OutputColorSpace::DisplayP3);
            let lab_got = linear_rgb_to_lab([got[0] as f32, got[1] as f32, got[2] as f32], OutputColorSpace::DisplayP3);
            max_de = max_de.max(delta_e_2000(lab_tgt, lab_got));
        }
        assert!(max_de < 1.5, "M_sync color recovery ΔE2000 too large: max_de={max_de:.3}");

        // Monochrome neutral wall with zero shift must return None (identity, zero drift!).
        let mono_raw = vec![[0.25f32, 0.25, 0.25]; VF_LTM_LEN];
        let mono_o = eval_hal_tonemap_sqrt65(0.25, &sm_hal);
        let mono_vf = vec![mono_o; VF_LTM_LEN * 3];
        assert!(
            solve_vf_color_sync_matrix(&mono_raw, &mono_vf, Some(&sm_hal), OutputColorSpace::DisplayP3).is_none(),
            "identical monochrome wall must stay identity (None)"
        );

        // Dominant single-hue scene (frame-filling red/orange flower with ZERO neutral cells):
        // Neutral white-point prior MUST protect [1,1,1] from cyan-green cast!
        let mut flower_raw = vec![[0.0f32; 3]; VF_LTM_LEN];
        let mut flower_vf = vec![0.0f32; VF_LTM_LEN * 3];
        for i in 0..VF_LTM_LEN {
            let k = 0.20 + 0.15 * ((i % VF_LTM_W) as f32 / 15.0);
            let xr = [2.2 * k, 0.65 * k, 0.55 * k];
            let xt = [1.98 * k, 0.71 * k, 0.61 * k];
            flower_raw[i] = xr;
            let o = apply_hal_tonemap_per_channel(xt, &sm_hal);
            flower_vf[i * 3] = o[0];
            flower_vf[i * 3 + 1] = o[1];
            flower_vf[i * 3 + 2] = o[2];
        }
        if let Some((m_fl, _)) = solve_vf_color_sync_matrix(
            &flower_raw,
            &flower_vf,
            Some(&sm_hal),
            OutputColorSpace::DisplayP3,
        ) {
            let m64 = [
                [m_fl[0][0] as f64, m_fl[0][1] as f64, m_fl[0][2] as f64],
                [m_fl[1][0] as f64, m_fl[1][1] as f64, m_fl[1][2] as f64],
                [m_fl[2][0] as f64, m_fl[2][1] as f64, m_fl[2][2] as f64],
            ];
            let w_out = mat3_vec(m64, [0.5, 0.5, 0.5]);
            let de_w = delta_e_2000(
                linear_rgb_to_lab([0.5, 0.5, 0.5], OutputColorSpace::DisplayP3),
                linear_rgb_to_lab([w_out[0] as f32, w_out[1] as f32, w_out[2] as f32], OutputColorSpace::DisplayP3),
            );
            assert!(
                de_w < 2.5,
                "single-hue flower leaked SCE tint onto neutral white: w_out={w_out:?}, ΔE2000={de_w:.2}"
            );
        }

        // Reversed / uncorrelated viewfinder grid (camera whip) must be cleanly rejected!
        let mut whipped_vf = vec![0.0f32; VF_LTM_LEN * 3];
        for i in 0..VF_LTM_LEN {
            let j = VF_LTM_LEN - 1 - i;
            whipped_vf[i * 3] = vf_rgb_oetf[j * 3];
            whipped_vf[i * 3 + 1] = vf_rgb_oetf[j * 3 + 1];
            whipped_vf[i * 3 + 2] = vf_rgb_oetf[j * 3 + 2];
        }
        assert!(
            solve_vf_color_sync_matrix(&raw_rgb, &whipped_vf, Some(&sm_hal), OutputColorSpace::DisplayP3).is_none(),
            "whipped/uncorrelated VF RGB grid was NOT rejected"
        );
    }

    #[test]
    fn adrc_12pt_anchors_p02_and_p95_without_flattening_scurve() {
        let anchors: [(f32, f32); 6] = [
            (0.0, 0.0), (0.05, 0.122), (0.18, 0.407), (0.50, 0.720), (0.85, 0.925), (1.0, 1.0),
        ];
        let mut sm_hal = [0.0f32; 65];
        for (i, slot) in sm_hal.iter_mut().enumerate() {
            let x = (i as f32 / 64.0).powi(2);
            let mut y = x;
            for w in anchors.windows(2) {
                if x >= w[0].0 && x <= w[1].0 {
                    let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
                    y = w[0].1 + t * (w[1].1 - w[0].1);
                    break;
                }
            }
            *slot = y;
        }
        // Reproduces exact v1.4.3 real indoor shot: vf_p02 = 0.031 (> 0.030!) AND crisp p95 = 0.895!
        let raw_q12 = [
            0.0080f32, 0.0150, 0.0250, 0.0550, 0.0950, 0.1450, 0.2050, 0.2850, 0.3900, 0.5100,
            0.6600, 0.7800,
        ];
        let vf_q12 = [
            0.0310f32, 0.0580, 0.1020, 0.2050, 0.3000, 0.3880, 0.4750, 0.5750, 0.6750, 0.7650,
            0.8400, 0.9050,
        ];
        let stats = RawSceneStats {
            quantiles: raw_q12[2..11].try_into().unwrap(),
            quantiles_11: raw_q12[0..11].try_into().unwrap(),
            quantiles_12: raw_q12,
            y_grid_64x48: Vec::new(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: Vec::new(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::default(),
        };
        let (hal_opt, fit, _, _, _) = resolve_pass2_tone_sync_v3(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &vf_q12,
            &[],
            &[],
            false,
            Some(&stats),
            0.0,
            false,
        );
        let hal = hal_opt.unwrap();
        assert!(fit.applied, "12-pt ADRC must apply");
        let eval_oetf = |x: f32| {
            let xa = eval_adrc_lut(x, &fit.adrc_lut);
            eval_hal_tonemap_sqrt65(apply_standard_hal_linear([xa, xa, xa], 1.0)[1], &hal)
        };
        let p02_err = (eval_oetf(raw_q12[0]) - vf_q12[0]).abs() * 255.0;
        let p05_err = (eval_oetf(raw_q12[1]) - vf_q12[1]).abs() * 255.0;
        let p50_err = (eval_oetf(raw_q12[6]) - vf_q12[6]).abs() * 255.0;
        let p95_err = (eval_oetf(raw_q12[11]) - vf_q12[11]).abs() * 255.0;
        assert!(
            p02_err <= 2.0 && p05_err <= 2.0 && p50_err <= 2.0 && p95_err <= 2.0,
            "12-pt ADRC anchor errors too high: p02={p02_err:.2}, p05={p05_err:.2}, p50={p50_err:.2}, p95={p95_err:.2} LSB"
        );

        // P1-3 regression guard: (a) clipped bright sky (vf_p95 = 0.996 -> filtered out) AND
        // (b) dark night scene (r_p95 = 0.28) MUST NEVER extrapolate y_one > 1.001!
        let mut sky_vf12 = vf_q12;
        sky_vf12[11] = 0.996; // clipped sky filtered out
        let (_, fit_sky, _, _, _) = resolve_pass2_tone_sync_v3(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &sky_vf12,
            &[],
            &[],
            false,
            Some(&stats),
            0.0,
            false,
        );
        assert!(
            fit_sky.adrc_lut[64] <= 1.001,
            "clipped-sky p95 extrapolated y_one > 1.0: got {:.3}",
            fit_sky.adrc_lut[64]
        );
        let night_raw12 = [
            0.002f32, 0.004, 0.008, 0.015, 0.025, 0.040, 0.060, 0.090, 0.130, 0.180, 0.230, 0.280,
        ];
        let night_vf12 = [
            0.020f32, 0.045, 0.090, 0.155, 0.220, 0.290, 0.365, 0.440, 0.515, 0.590, 0.655, 0.710,
        ];
        let night_stats = RawSceneStats {
            quantiles: night_raw12[2..11].try_into().unwrap(),
            quantiles_11: night_raw12[0..11].try_into().unwrap(),
            quantiles_12: night_raw12,
            y_grid_64x48: Vec::new(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: Vec::new(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::default(),
        };
        let (_, fit_night, _, _, _) = resolve_pass2_tone_sync_v3(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &sm_hal,
            &night_vf12,
            &[],
            &[],
            false,
            Some(&night_stats),
            0.0,
            false,
        );
        assert!(
            fit_night.adrc_lut[64] <= 1.001,
            "dark night scene extrapolated midtone slope to y_one > 1.0: got {:.3}",
            fit_night.adrc_lut[64]
        );
    }

    /// Regression test replaying the real-device SM8850 LOFIC high-DR desk + bright monitor scene
    /// (`Shots #7/#8/#9` where pre-ADRC linear Pearson through steep HAL_TM dropped to ~0.35 < 0.55
    /// and caused a catastrophic -2.5 EV dark fallback cliff). Verifies:
    /// 1. Static high-DR monitor+room scene engages ADRC (`g_shadow > 4.0`) + M_sync + Spatial LTM.
    /// 2. Genuine camera whip (spatially reversed/scrambled VF grid) is STILL cleanly rejected!
    #[test]
    fn high_dr_lofic_monitor_scene_preserves_adrc_while_whip_still_rejects() {
        use crate::adrc::{
            eval_adrc_lut, resolve_pass2_tone_sync_v3, BilateralLtmGrid, RawSceneStats,
            VF_LTM_H, VF_LTM_LEN, VF_LTM_W,
        };
        // Exact SM8850 steep HAL_TM curve from real device Diag #7:
        // (0.00 -> 0.000, 0.05 -> 0.12155, 0.18 -> 0.40702, 0.50 -> 0.78397, 1.00 -> 1.000)
        let anchors = [
            (0.0f32, 0.0f32),
            (0.05f32, 0.12155f32),
            (0.18f32, 0.40702f32),
            (0.50f32, 0.78397f32),
            (1.0f32, 1.0f32),
        ];
        let mut sm_hal = [0.0f32; 65];
        for i in 0..65 {
            let u = i as f32 / 64.0;
            let x = u * u;
            let mut val = 1.0f32;
            for w in anchors.windows(2) {
                if x <= w[1].0 {
                    let u0 = w[0].0.sqrt();
                    let u1 = w[1].0.sqrt();
                    let t = ((u - u0) / (u1 - u0).max(1e-6)).clamp(0.0, 1.0);
                    val = w[0].1 + t * (w[1].1 - w[0].1);
                    break;
                }
            }
            sm_hal[i] = val;
        }
        // Build 64x48 linear RAW grid reproducing real desk + monitor geometry (`Photo2_Dark`):
        // left 44% is dark monitor screen (0.0025) studded with self-luminous icons/windows (0.85
        // linear = 18x brighter than wall!); right half is dim room wall (0.038..0.055) and bottom
        // is dark wood desk (0.010..0.022).
        let mut y_grid = vec![0.0f32; 64 * 48];
        let mut rgb_grid = vec![[0.0f32; 3]; VF_LTM_LEN];
        let mut vf_grid = vec![0.0f32; VF_LTM_LEN];
        let mut vf_rgb = vec![0.0f32; VF_LTM_LEN * 3];
        for gy in 0..48usize {
            for gx in 0..64usize {
                let y = if gx < 28 && gy < 32 {
                    // Monitor area: dark screen with sparse 0.85 linear white icon clusters (~12% of monitor)
                    if (gx % 4 == 1 && gy % 4 == 1) || (gx >= 6 && gx < 22 && gy >= 10 && gy < 18 && (gx + gy) % 3 == 0) {
                        0.85
                    } else {
                        0.0025
                    }
                } else if gy >= 34 {
                    // Dim wooden desk & drawers
                    0.010 + 0.012 * (gx as f32 / 63.0)
                } else {
                    // Dim room wall
                    0.038 + 0.018 * (gx as f32 / 63.0)
                };
                y_grid[gy * 64 + gx] = y;
            }
        }
        // Derive Spectra-like compressed viewfinder 16x12 grid & RGB (matching GlZeroCopyPreview.kt:
        // average display-linear yDrv per cell, then apply linear_to_oetf!)
        let mut y_sorted = y_grid.clone();
        y_sorted.sort_by(|a, b| a.total_cmp(b));
        let pcts = [0.02f32, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95];
        let mut raw_q12 = [0.0f32; 12];
        for (k, &p) in pcts.iter().enumerate() {
            raw_q12[k] = y_sorted[((p * (y_sorted.len() - 1) as f32).round() as usize).min(y_sorted.len() - 1)];
        }
        let spectra_sim = |y: f32| -> f32 {
            // Simulate Spectra ~6x shadow/midtone ADRC lift + soft highlight compression
            let lifted = (y * 6.0) / (1.0 + y * 5.0);
            eval_hal_tonemap_sqrt65(lifted.clamp(0.0, 1.0), &sm_hal)
        };
        let mut vf_q12 = [0.0f32; 12];
        for k in 0..12 {
            vf_q12[k] = spectra_sim(raw_q12[k]).clamp(0.01, 0.95);
        }
        for cy in 0..VF_LTM_H {
            for cx in 0..VF_LTM_W {
                let mut acc = 0.0f32;
                let mut vf_disp_lin = 0.0f32;
                for dy in 0..4 {
                    for dx in 0..4 {
                        let yv = y_grid[(cy * 4 + dy) * 64 + (cx * 4 + dx)];
                        acc += yv;
                        vf_disp_lin += oetf_to_linear(spectra_sim(yv), OutputColorSpace::DisplayP3);
                    }
                }
                let ym = acc / 16.0;
                let idx = cy * VF_LTM_W + cx;
                let tint = if cx >= 8 { [1.05, 1.0, 0.92] } else { [0.95, 1.0, 1.05] };
                rgb_grid[idx] = [ym * tint[0], ym * tint[1], ym * tint[2]];
                let vo = linear_to_oetf((vf_disp_lin / 16.0).clamp(0.0, 1.0), OutputColorSpace::DisplayP3);
                vf_grid[idx] = vo;
                vf_rgb[idx * 3] = (vo * 1.03).clamp(0.0, 1.0);
                vf_rgb[idx * 3 + 1] = vo;
                vf_rgb[idx * 3 + 2] = (vo * 0.96).clamp(0.0, 1.0);
            }
        }
        // Confirm this exact fixture actually triggers the old pre-ADRC Pearson < 0.55 failure mode!
        let mut pre_r = [0.0f64; VF_LTM_LEN];
        for i in 0..VF_LTM_LEN {
            let ym = rgb_grid[i][1].clamp(0.0, 1.0);
            pre_r[i] = eval_hal_tonemap_sqrt65(ym, &sm_hal) as f64;
        }
        let mr: f64 = pre_r.iter().sum::<f64>() / VF_LTM_LEN as f64;
        let mv: f64 = vf_grid.iter().map(|&v| v as f64).sum::<f64>() / VF_LTM_LEN as f64;
        let (mut cov, mut vr, mut vv) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..VF_LTM_LEN {
            cov += (pre_r[i] - mr) * (vf_grid[i] as f64 - mv);
            vr += (pre_r[i] - mr).powi(2);
            vv += (vf_grid[i] as f64 - mv).powi(2);
        }
        let old_pre_adrc_pearson = cov / (vr * vv).sqrt();
        assert!(
            old_pre_adrc_pearson < 0.55,
            "fixture must reproduce pre-ADRC linear Pearson collapse (<0.55), got {old_pre_adrc_pearson:.3}"
        );

        let stats = RawSceneStats {
            quantiles: raw_q12[2..11].try_into().unwrap(),
            quantiles_11: raw_q12[0..11].try_into().unwrap(),
            quantiles_12: raw_q12,
            y_grid_64x48: y_grid.clone(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: rgb_grid.clone(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::build_from_grid(&y_grid, 64, 48),
        };

        // 1) Static high-DR scene MUST preserve ADRC + HAL_TM (no -2.5 EV dark fallback!).
        let (hal_ok, fit_ok, sp_ok, _, _) = resolve_pass2_tone_sync_v3(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::Srgb,
            &sm_hal,
            &vf_q12,
            &vf_grid,
            &vf_rgb,
            true,
            Some(&stats),
            -0.385,
            false,
        );
        assert!(hal_ok.is_some(), "HAL_TM must stay active on static high-DR scene");
        assert!(
            fit_ok.applied && fit_ok.g_shadow >= 3.5,
            "static high-DR LOFIC scene must apply ADRC lift (g_shadow={:.2}, applied={})",
            fit_ok.g_shadow,
            fit_ok.applied
        );
        assert!(
            sp_ok.correlation >= 0.70,
            "post-ADRC spatial correlation should be high, got {:.3}",
            sp_ok.correlation
        );
        // Verify wall midtone (0.05 linear) maps within 4 LSB of Spectra viewfinder!
        let wall_oetf = eval_hal_tonemap_sqrt65(
            apply_standard_hal_linear([eval_adrc_lut(0.05, &fit_ok.adrc_lut); 3], 1.0)[1],
            &hal_ok.unwrap(),
        );
        let wall_err_lsb = (wall_oetf - spectra_sim(0.05)).abs() * 255.0;
        assert!(wall_err_lsb <= 4.0, "wall midtone drift {wall_err_lsb:.2} LSB > 4.0");

        // 2) Genuine camera whip (spatially reversed VF grid) MUST STILL be rejected!
        let mut vf_whip = vf_grid.clone();
        vf_whip.reverse();
        let (_, fit_whip, sp_whip, m_whip, _) = resolve_pass2_tone_sync_v3(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::Srgb,
            &sm_hal,
            &vf_q12,
            &vf_whip,
            &vf_rgb,
            true,
            Some(&stats),
            -0.385,
            false,
        );
        assert!(!fit_whip.applied, "camera whip must still fall back safely");
        assert!(m_whip.is_none(), "camera whip must reject M_sync");
        assert!(sp_whip.strength <= 1e-4, "camera whip must disable VF spatial LTM");
    }

    #[test]
    fn v200_adrc_weber_fechner_budget_and_agx_toe_and_shadow_jacobian_damping() {
        use crate::{resolve_pass2_tone_sync_v4, AdrcNoiseBudget};

        let base_r = [0.004f32, 0.008, 0.015, 0.030, 0.055, 0.09, 0.14, 0.21, 0.30, 0.44, 0.64, 0.82];
        let mut vf_q = [0.0f32; 12];
        for i in 0..12 {
            // Strong backlit shadow lift in VF (6.5x deep shadow boost -> smooth midtone -> 1.0x highlights)
            let lift = 1.0 + 5.5 * (-base_r[i] / 0.06).exp();
            vf_q[i] = linear_to_oetf((base_r[i] * lift).clamp(0.0, 1.0), OutputColorSpace::DisplayP3);
        }
        let stats = RawSceneStats {
            quantiles: [base_r[1], base_r[2], base_r[3], base_r[4], base_r[5], base_r[6], base_r[7], base_r[8], base_r[9]],
            quantiles_11: [base_r[0], base_r[1], base_r[2], base_r[3], base_r[4], base_r[5], base_r[6], base_r[7], base_r[8], base_r[9], base_r[10]],
            quantiles_12: base_r,
            y_grid_64x48: Vec::new(),
            rgb_grid_64x48: Vec::new(),
            peak_grid_64x48: Vec::new(),
            rgb_grid_16x12: Vec::new(),
            samples_32x24: Vec::new(),
            ltm_grid: BilateralLtmGrid::default(),
        };
        let noisy_single = AdrcNoiseBudget {
            noise_s: 1.8e-3,
            noise_o: 6.0e-5,
            lsc_typ: 1.4,
            n_eff: 1.0,
        };
        let clean_ultra = AdrcNoiseBudget {
            noise_s: 1.8e-3,
            noise_o: 6.0e-5,
            lsc_typ: 1.4,
            n_eff: 6.5,
        };
        let (_, fit_single, _, _, _) = resolve_pass2_tone_sync_v4(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &[],
            &vf_q,
            &[],
            &[],
            false,
            Some(&stats),
            0.0,
            false,
            Some(noisy_single),
        );
        let (_, fit_ultra, _, _, _) = resolve_pass2_tone_sync_v4(
            DrtMode::Standard,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &[],
            &vf_q,
            &[],
            &[],
            false,
            Some(&stats),
            0.0,
            false,
            Some(clean_ultra),
        );
        let single_g01 = eval_adrc_lut(0.01, &fit_single.adrc_lut) / 0.01;
        let ultra_g01 = eval_adrc_lut(0.01, &fit_ultra.adrc_lut) / 0.01;
        assert!(
            ultra_g01 > single_g01 + 0.5 && fit_ultra.g_shadow > fit_single.g_shadow,
            "Weber-Fechner budget must cap noisy SINGLE shadow lift (g01={single_g01:.2}, g05={:.2}) strictly below 10-frame ULTRA (g01={ultra_g01:.2}, g05={:.2})",
            fit_single.g_shadow,
            fit_ultra.g_shadow
        );
        assert!(
            fit_ultra.shadow_jac > 1.3,
            "lifted shadow Jacobian should exceed 1.3, got {:.2}",
            fit_ultra.shadow_jac
        );
        assert!(
            (AdrcFit::identity(0.0).shadow_jac - 1.0).abs() < 1e-3,
            "identity Jacobian must be ~1.0"
        );

        // Verify P1-1 fix: non-monotonic DRT highlight shoulder must NEVER disable the Weber-Fechner cap at r=0.05..0.08!
        for drt in [DrtMode::Standard, DrtMode::AgX, DrtMode::OpenDrt] {
            let g05 = crate::adrc::weber_fechner_max_gain_for_target(
                0.05,
                noisy_single,
                drt,
                None,
                OutputColorSpace::DisplayP3,
            );
            assert!(
                g05 < 10.0,
                "{drt:?} Weber-Fechner cap collapsed onto shoulder at r=0.05: got {g05:.2}x (must stay < 10x)"
            );
        }

        let (_, fit_agx, _, _, _) = resolve_pass2_tone_sync_v4(
            DrtMode::AgX,
            OutputColorSpace::DisplayP3,
            OutputColorSpace::DisplayP3,
            &[],
            &vf_q,
            &[],
            &[],
            false,
            Some(&stats),
            0.0,
            false,
            Some(clean_ultra),
        );
        assert!(
            fit_agx.applied && fit_agx.g_shadow >= 1.2 && fit_agx.g_shadow <= fit_ultra.g_shadow + 0.8,
            "AgX filmic toe fit must stay active and bounded (g_shadow={:.2}, ultra={:.2})",
            fit_agx.g_shadow,
            fit_ultra.g_shadow
        );
    }
}
