//! Canonical Opto-Electronic / Electro-Optical Transfer Functions (OETF / EOTF) and Cinema Log Encodings.
//!
//! Single source of truth for:
//! - `SrgbPiecewise` (IEC 61966-2-1 with exact C0-aligned threshold `x0 = 0.04045 / 12.92`, zero deadband!)
//! - `Bt709` (exact C0+C1 ITU-R BT.2020-2 continuous form)
//! - `Bt1886` / `PureGamma`
//! - `PqSt2084` (SMPTE ST 2084) & `HlgBt2100` (ARIB STD-B67 / ITU-R BT.2100)
//! - Cinema Log profiles (`AppleLog` w/ preserved `r0 = -0.05641088` negative toe & native `Rec2020`,
//!   `SLog3` w/ native `SGamut3Cine`, `FLog2` w/ native `Rec2020`, `VLog` w/ native `VGamut`)
//! - Exact ICC v4.3 `para` Type 3 s15Fixed16 parameter generation & CICP H.273 codes.

use crate::primaries::GamutSpace;
use crate::types::{sanitize_f32, sanitize_f64};

/// Exact C0-aligned IEC 61966-2-1 sRGB / Display P3 linear threshold:
/// `0.04045 / 12.92 = 0.0031308049535603718` (matches ICC/skcms/CSS; eliminates round-trip knot deadband).
pub const SRGB_U0: f64 = 0.04045;
pub const SRGB_X0: f64 = SRGB_U0 / 12.92;
pub const SRGB_SLOPE: f64 = 12.92;
pub const SRGB_A: f64 = 0.055;
pub const SRGB_GAMMA: f64 = 2.4;

/// Exact mid-gray OETF value `sRGB_OETF(0.18) = 0.461356129500442` (NOT truncated `0.461`).
pub const MIDGRAY_LINEAR: f64 = 0.18;
pub const MIDGRAY_SRGB_OETF: f64 = 0.461356129500442;

/// Continuous C0+C1 ITU-R BT.709 / BT.2020 OETF constants.
pub const BT709_ALPHA: f64 = 1.09929682680944;
pub const BT709_BETA: f64 = 0.018053968510807;

/// Apple Log official constants (Apple Log Profile White Paper, Rec.2020 primaries).
pub const APPLE_LOG_R0: f64 = -0.05641088;
pub const APPLE_LOG_RT: f64 = 0.01;
pub const APPLE_LOG_C: f64 = 47.28711236;
pub const APPLE_LOG_BETA: f64 = 0.00964052;
pub const APPLE_LOG_GAMMA: f64 = 0.08550479;
pub const APPLE_LOG_DELTA: f64 = 0.69336945;

/// Policy for out-of-`[0, 1]` input values during transfer encoding/decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtendedRangePolicy {
    /// Strict SDR `[0.0, 1.0]` clamp.
    ClampUnit,
    /// Odd-symmetric `sign(x) * f(|x|)` for `x < 0`, analytic continuation for `x > 1` (scRGB / ext-sRGB).
    OddExtended,
    /// Clamps `< 0` to `0`, analytic continuation for `x > 1` (linear HDR / DNG V-channel).
    NonNegativeExtended,
}

/// Canonical transfer function specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransferFunction {
    Linear,
    /// IEC 61966-2-1 sRGB / Display P3 piecewise transfer function.
    SrgbPiecewise,
    /// ITU-R BT.709 / BT.2020 continuous OETF.
    Bt709,
    /// Pure power law `x^(1/gamma)` (encode) / `u^gamma` (decode).
    PureGamma(f64),
    /// SMPTE ST 2084 (PQ) normalized to `10,000 cd/m²`, where `1.0` linear = `ref_white_nits` (default 203.0).
    PqSt2084 { ref_white_nits: f64 },
    /// ITU-R BT.2100 HLG OETF (scene-referred `[0, 1]`).
    HlgBt2100,
    /// Apple Log (native Rec.2020, valid down to `r0 = -0.05641088`).
    AppleLog,
    /// Sony S-Log3 (native S-Gamut3 / S-Gamut3.Cine).
    SLog3,
    /// Fujifilm F-Log2 (native F-Gamut / Rec.2020).
    FLog2,
    /// Panasonic V-Log / Leica L-Log (native V-Gamut).
    VLog,
}

impl TransferFunction {
    /// Encodes linear light `x` to non-linear signal `u` in `f64`, with deterministic NaN/Inf sanitization.
    #[inline]
    pub fn encode_f64(self, x: f64, policy: ExtendedRangePolicy) -> f64 {
        let x = sanitize_f64(x, -1e6, 1e6);
        match self {
            Self::Linear => match policy {
                ExtendedRangePolicy::ClampUnit => x.clamp(0.0, 1.0),
                ExtendedRangePolicy::NonNegativeExtended => x.max(0.0),
                ExtendedRangePolicy::OddExtended => x,
            },
            Self::SrgbPiecewise => match policy {
                ExtendedRangePolicy::ClampUnit => srgb_oetf_pos_f64(x.clamp(0.0, 1.0)),
                ExtendedRangePolicy::NonNegativeExtended => srgb_oetf_pos_f64(x.max(0.0)),
                ExtendedRangePolicy::OddExtended => {
                    if x < 0.0 {
                        -srgb_oetf_pos_f64(-x)
                    } else {
                        srgb_oetf_pos_f64(x)
                    }
                }
            },
            Self::Bt709 => match policy {
                ExtendedRangePolicy::ClampUnit => bt709_oetf_pos_f64(x.clamp(0.0, 1.0)),
                ExtendedRangePolicy::NonNegativeExtended => bt709_oetf_pos_f64(x.max(0.0)),
                ExtendedRangePolicy::OddExtended => {
                    if x < 0.0 {
                        -bt709_oetf_pos_f64(-x)
                    } else {
                        bt709_oetf_pos_f64(x)
                    }
                }
            },
            Self::PureGamma(g) => {
                let inv_g = 1.0 / g.max(1e-6);
                match policy {
                    ExtendedRangePolicy::ClampUnit => x.clamp(0.0, 1.0).powf(inv_g),
                    ExtendedRangePolicy::NonNegativeExtended => x.max(0.0).powf(inv_g),
                    ExtendedRangePolicy::OddExtended => x.signum() * x.abs().powf(inv_g),
                }
            }
            Self::PqSt2084 { ref_white_nits } => {
                let y = (x.max(0.0) * ref_white_nits.max(1.0) / 10_000.0).clamp(0.0, 1.0);
                pq_oetf_f64(y)
            }
            Self::HlgBt2100 => hlg_oetf_f64(x.clamp(0.0, 1.0)),
            Self::AppleLog => apple_log_encode_f64(x),
            Self::SLog3 => slog3_encode_f64(x),
            Self::FLog2 => flog2_encode_f64(x),
            Self::VLog => vlog_encode_f64(x),
        }
    }

    /// Decodes non-linear signal `u` back to linear light `x` in `f64`, with deterministic NaN/Inf sanitization.
    #[inline]
    pub fn decode_f64(self, u: f64, policy: ExtendedRangePolicy) -> f64 {
        let u = sanitize_f64(u, -1e6, 1e6);
        match self {
            Self::Linear => match policy {
                ExtendedRangePolicy::ClampUnit => u.clamp(0.0, 1.0),
                ExtendedRangePolicy::NonNegativeExtended => u.max(0.0),
                ExtendedRangePolicy::OddExtended => u,
            },
            Self::SrgbPiecewise => match policy {
                ExtendedRangePolicy::ClampUnit => srgb_eotf_pos_f64(u.clamp(0.0, 1.0)),
                ExtendedRangePolicy::NonNegativeExtended => srgb_eotf_pos_f64(u.max(0.0)),
                ExtendedRangePolicy::OddExtended => {
                    if u < 0.0 {
                        -srgb_eotf_pos_f64(-u)
                    } else {
                        srgb_eotf_pos_f64(u)
                    }
                }
            },
            Self::Bt709 => match policy {
                ExtendedRangePolicy::ClampUnit => bt709_eotf_pos_f64(u.clamp(0.0, 1.0)),
                ExtendedRangePolicy::NonNegativeExtended => bt709_eotf_pos_f64(u.max(0.0)),
                ExtendedRangePolicy::OddExtended => {
                    if u < 0.0 {
                        -bt709_eotf_pos_f64(-u)
                    } else {
                        bt709_eotf_pos_f64(u)
                    }
                }
            },
            Self::PureGamma(g) => {
                let g = g.max(1e-6);
                match policy {
                    ExtendedRangePolicy::ClampUnit => u.clamp(0.0, 1.0).powf(g),
                    ExtendedRangePolicy::NonNegativeExtended => u.max(0.0).powf(g),
                    ExtendedRangePolicy::OddExtended => u.signum() * u.abs().powf(g),
                }
            }
            Self::PqSt2084 { ref_white_nits } => {
                let y = pq_eotf_f64(u.clamp(0.0, 1.0));
                y * (10_000.0 / ref_white_nits.max(1.0))
            }
            Self::HlgBt2100 => hlg_eotf_f64(u.clamp(0.0, 1.0)),
            Self::AppleLog => apple_log_decode_f64(u),
            Self::SLog3 => slog3_decode_f64(u),
            Self::FLog2 => flog2_decode_f64(u),
            Self::VLog => vlog_decode_f64(u),
        }
    }

    #[inline]
    pub fn encode_f32(self, x: f32, policy: ExtendedRangePolicy) -> f32 {
        self.encode_f64(sanitize_f32(x, -1e6, 1e6) as f64, policy) as f32
    }

    #[inline]
    pub fn decode_f32(self, u: f32, policy: ExtendedRangePolicy) -> f32 {
        self.decode_f64(sanitize_f32(u, -1e6, 1e6) as f64, policy) as f32
    }

    /// Canonical primary space paired with cinema log curves (returns `None` for gamut-independent TRCs).
    #[inline]
    pub const fn native_cinema_gamut(self) -> Option<GamutSpace> {
        match self {
            Self::AppleLog => Some(GamutSpace::Rec2020),
            Self::SLog3 => Some(GamutSpace::SGamut3Cine),
            Self::FLog2 => Some(GamutSpace::Rec2020),
            Self::VLog => Some(GamutSpace::VGamut),
            _ => None,
        }
    }

    /// ITU-T H.273 / CICP `transfer_characteristics` enum value.
    #[inline]
    pub const fn cicp_transfer_code(self) -> Option<u16> {
        match self {
            Self::Bt709 => Some(1),
            Self::Linear => Some(8),
            Self::SrgbPiecewise => Some(13),
            Self::PqSt2084 { .. } => Some(16),
            Self::HlgBt2100 => Some(18),
            _ => None,
        }
    }

    /// Exact ICC v4.3 `para` Type 3 `[g, a, b, c, d]` in `s15Fixed16Number` for sRGB/Display P3.
    /// Guarantees `a + b == 65536` (`1.0` exact at `u = 1.0`).
    #[inline]
    pub const fn icc_para_type3_s15f16(self) -> Option<[i32; 5]> {
        match self {
            Self::SrgbPiecewise => {
                // g = 2.4, a = 1/1.055, b = 0.055/1.055, c = 1/12.92, d = 0.04045
                // Exact s15Fixed16: a_fix + b_fix == 65536!
                let g = 157_286; // round(2.4 * 65536) = 157286.4 -> 157286
                let a = 62_119; // round((1/1.055) * 65536) = 62119.43 -> 62119
                let b = 65_536 - a; // 3417 (exact round(0.055/1.055 * 65536) = 3416.57 -> 3417; a + b == 65536!)
                let c = 5_072; // round((1/12.92) * 65536) = 5072.45 -> 5072
                let d = 2_651; // round(0.04045 * 65536) = 2650.93 -> 2651
                Some([g, a, b, c, d])
            }
            _ => None,
        }
    }
}

#[inline]
pub fn srgb_oetf_pos_f64(x: f64) -> f64 {
    if x <= SRGB_X0 {
        SRGB_SLOPE * x
    } else {
        (1.0 + SRGB_A) * x.powf(1.0 / SRGB_GAMMA) - SRGB_A
    }
}

#[inline]
pub fn srgb_eotf_pos_f64(u: f64) -> f64 {
    if u <= SRGB_U0 {
        u / SRGB_SLOPE
    } else {
        ((u + SRGB_A) / (1.0 + SRGB_A)).powf(SRGB_GAMMA)
    }
}

/// Fast `f32` IEC sRGB / Display P3 OETF (`ClampUnit`).
#[inline]
pub fn linear_to_srgb_oetf(v: f32) -> f32 {
    let x = sanitize_f32(v, 0.0, 1.0);
    if x <= SRGB_X0 as f32 {
        (SRGB_SLOPE as f32) * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Fast `f32` IEC sRGB / Display P3 EOTF (`ClampUnit`).
#[inline]
pub fn srgb_oetf_to_linear(v: f32) -> f32 {
    let u = sanitize_f32(v, 0.0, 1.0);
    if u <= SRGB_U0 as f32 {
        u / (SRGB_SLOPE as f32)
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    }
}

/// Fast `f32` odd-extended IEC sRGB OETF (smooth C1 through `0`, unclamped above `1.0`).
#[inline]
pub fn linear_to_srgb_oetf_ext(v: f32) -> f32 {
    let x = sanitize_f32(v, -1e6, 1e6);
    let ax = x.abs();
    let mag = if ax <= SRGB_X0 as f32 {
        (SRGB_SLOPE as f32) * ax
    } else {
        1.055 * ax.powf(1.0 / 2.4) - 0.055
    };
    if x < 0.0 { -mag } else { mag }
}

/// Fast `f32` odd-extended IEC sRGB EOTF (exact inverse of `linear_to_srgb_oetf_ext`).
#[inline]
pub fn srgb_oetf_to_linear_ext(v: f32) -> f32 {
    let u = sanitize_f32(v, -1e6, 1e6);
    let au = u.abs();
    let mag = if au <= SRGB_U0 as f32 {
        au / (SRGB_SLOPE as f32)
    } else {
        ((au + 0.055) / 1.055).powf(2.4)
    };
    if u < 0.0 { -mag } else { mag }
}

#[inline]
fn bt709_oetf_pos_f64(x: f64) -> f64 {
    if x < BT709_BETA {
        4.5 * x
    } else {
        BT709_ALPHA * x.powf(0.45) - (BT709_ALPHA - 1.0)
    }
}

#[inline]
fn bt709_eotf_pos_f64(u: f64) -> f64 {
    let u_cut = 4.5 * BT709_BETA;
    if u < u_cut {
        u / 4.5
    } else {
        ((u + (BT709_ALPHA - 1.0)) / BT709_ALPHA).powf(1.0 / 0.45)
    }
}

#[inline]
fn pq_oetf_f64(y: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = (2523.0 / 4096.0) * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = (2413.0 / 4096.0) * 32.0;
    const C3: f64 = (2392.0 / 4096.0) * 32.0;
    let ym = y.powf(M1);
    ((C1 + C2 * ym) / (1.0 + C3 * ym)).powf(M2)
}

#[inline]
fn pq_eotf_f64(e: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = (2523.0 / 4096.0) * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = (2413.0 / 4096.0) * 32.0;
    const C3: f64 = (2392.0 / 4096.0) * 32.0;
    let ep = e.powf(1.0 / M2);
    let num = (ep - C1).max(0.0);
    let den = (C2 - C3 * ep).max(1e-12);
    (num / den).powf(1.0 / M1)
}

#[inline]
fn hlg_oetf_f64(e: f64) -> f64 {
    const A: f64 = 0.17883277;
    const B: f64 = 1.0 - 4.0 * A;
    const C: f64 = 0.5599107295; // 0.5 - A * ln(4A)
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        A * (12.0 * e - B).ln() + C
    }
}

#[inline]
fn hlg_eotf_f64(u: f64) -> f64 {
    const A: f64 = 0.17883277;
    const B: f64 = 1.0 - 4.0 * A;
    const C: f64 = 0.5599107295;
    if u <= 0.5 {
        (u * u) / 3.0
    } else {
        (((u - C) / A).exp() + B) / 12.0
    }
}

/// Official Apple Log encoding preserving negative linear toe `[R0 = -0.05641088, Rt = 0.01)`.
#[inline]
pub fn apple_log_encode_f64(r: f64) -> f64 {
    if !r.is_finite() {
        return if r.is_nan() || !r.is_sign_positive() {
            0.0
        } else {
            1.0
        };
    }
    if r < APPLE_LOG_R0 {
        0.0
    } else if r < APPLE_LOG_RT {
        let d = r - APPLE_LOG_R0;
        (APPLE_LOG_C * d * d).clamp(0.0, 1.0)
    } else {
        (APPLE_LOG_GAMMA * (r + APPLE_LOG_BETA).log2() + APPLE_LOG_DELTA).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn apple_log_decode_f64(u: f64) -> f64 {
    let u = sanitize_f64(u, 0.0, 1.0);
    let pt = APPLE_LOG_C * (APPLE_LOG_RT - APPLE_LOG_R0) * (APPLE_LOG_RT - APPLE_LOG_R0);
    if u <= 0.0 {
        APPLE_LOG_R0
    } else if u < pt {
        (u / APPLE_LOG_C).sqrt() + APPLE_LOG_R0
    } else {
        2.0f64.powf((u - APPLE_LOG_DELTA) / APPLE_LOG_GAMMA) - APPLE_LOG_BETA
    }
}

#[inline]
pub fn slog3_encode_f64(x: f64) -> f64 {
    let x = sanitize_f64(x, 0.0, 1e6);
    if x >= 0.01125000 {
        ((420.0 + ((x + 0.01) / (0.18 + 0.01)).log10() * 261.5) / 1023.0).clamp(0.0, 1.0)
    } else {
        ((x * (171.2102946929 - 95.0) / 0.01125000 + 95.0) / 1023.0).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn slog3_decode_f64(u: f64) -> f64 {
    let u = sanitize_f64(u, 0.0, 1.0);
    let cut = 171.2102946929 / 1023.0;
    if u >= cut {
        10.0f64.powf((u * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
    } else {
        (u * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0)
    }
}

#[inline]
pub fn flog2_encode_f64(x: f64) -> f64 {
    const A: f64 = 5.555556;
    const B: f64 = 0.064829;
    const C: f64 = 0.245281;
    const D: f64 = 0.384316;
    const E: f64 = 8.799461;
    const F: f64 = 0.092864;
    const CUT: f64 = 0.000889;
    let x = sanitize_f64(x, 0.0, 1e6);
    if x >= CUT {
        (C * (A * x + B).log10() + D).clamp(0.0, 1.0)
    } else {
        (E * x + F).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn flog2_decode_f64(u: f64) -> f64 {
    const A: f64 = 5.555556;
    const B: f64 = 0.064829;
    const C: f64 = 0.245281;
    const D: f64 = 0.384316;
    const E: f64 = 8.799461;
    const F: f64 = 0.092864;
    const CUT_U: f64 = E * 0.000889 + F;
    let u = sanitize_f64(u, 0.0, 1.0);
    if u >= CUT_U {
        (10.0f64.powf((u - D) / C) - B) / A
    } else {
        (u - F) / E
    }
}

#[inline]
pub fn vlog_encode_f64(x: f64) -> f64 {
    const CUT: f64 = 0.01;
    const B: f64 = 0.00873;
    const C: f64 = 0.241514;
    const D: f64 = 0.598206;
    let x = sanitize_f64(x, 0.0, 1e6);
    if x < CUT {
        (5.6 * x + 0.125).clamp(0.0, 1.0)
    } else {
        (C * (x + B).log10() + D).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn vlog_decode_f64(u: f64) -> f64 {
    const CUT_U: f64 = 0.181;
    const B: f64 = 0.00873;
    const C: f64 = 0.241514;
    const D: f64 = 0.598206;
    let u = sanitize_f64(u, 0.0, 1.0);
    if u < CUT_U {
        (u - 0.125) / 5.6
    } else {
        10.0f64.powf((u - D) / C) - B
    }
}
