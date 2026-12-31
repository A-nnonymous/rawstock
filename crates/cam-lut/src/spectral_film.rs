#![forbid(unsafe_code)]
//! Clean-room physical spectral photochemical film emulation engine (`Apache-2.0 OR MIT`).
//!
//! Pipeline (all in `f64`, scene-referred linear `Rec.2020` -> `Display P3` OETF):
//! 1. Public ISO 11664-1 CIE 1931 2-deg CMFs & ISO 11664-2 CIE D65 SPD (380..=780 nm, 5 nm, 81 bins).
//! 2. HDR-safe smooth sigmoid reflectance upsampling (factoring `scale = max(r, g, b)` out before
//!    solving Jakob-Hanika polynomial sigmoid coefficients with damped Levenberg-Marquardt).
//! 3. Asymmetric silver-halide emulsion spectral sensitivity integration.
//! 4. Hurter-Driffield Richards logistic curve + row-sum-1.0 DIR interlayer coupler matrix.
//! 5. Beer-Lambert subtractive CMY dye absorption (primary + secondary side-absorption):
//!    - `PrintPaper`: negative stock -> 3150 K Planckian enlarger w/ auto-solved dichroic filtration
//!      -> optical print paper emulsion & H&D -> paper CMY dyes -> D65 viewing.
//!    - `ReversalSlide`: direct bleached positive dye densities -> D65 lightbox.
//!    - `SilverMono`: panchromatic silver-halide negative -> variable-contrast fiber paper (`r == g == b`).

use crate::cube::Lut3D;
use cam_colorimetry::{
    apple_log_decode_f64, apple_log_encode_f64, project_to_gamut_const_luma_space,
    srgb_oetf_pos_f64, ColorPrimaries, DisplayP3, GamutSpace, Rec2020, D65, WhitePoint,
};
use cam_core::{LogSpace, OutputColorSpace};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

pub const SPECTRAL_BINS: usize = 81;
pub const SPECTRAL_START_NM: f64 = 380.0;
pub const SPECTRAL_STEP_NM: f64 = 5.0;

/// Scene-referred `AppleLog` domain covering slightly below Rec.2020 zero up to ~10.6 linear
/// (`+5.88 EV` above 18% middle gray) with zero wasted 3D lattice nodes.
pub const SPECTRAL_APPLE_LOG_MIN: f32 = 0.145;
pub const SPECTRAL_APPLE_LOG_MAX: f32 = 0.985;

// ISO 11664-1 / CIE S 014-1: CIE 1931 2-Degree Standard Observer (380..=780 nm, 5 nm step).
const CIE_X_BAR: [f64; SPECTRAL_BINS] = [
    0.0013680, 0.0022360, 0.0042430, 0.0076500, 0.0143100, 0.0231900,
    0.0435100, 0.0776300, 0.1343800, 0.2147700, 0.2839000, 0.3285000,
    0.3482800, 0.3480600, 0.3362000, 0.3187000, 0.2908000, 0.2511000,
    0.1953600, 0.1421000, 0.0956400, 0.0579500, 0.0320100, 0.0147000,
    0.0049000, 0.0024000, 0.0093000, 0.0291000, 0.0632700, 0.1096000,
    0.1655000, 0.2257499, 0.2904000, 0.3597000, 0.4334499, 0.5120501,
    0.5945000, 0.6784000, 0.7621000, 0.8425000, 0.9163000, 0.9786000,
    1.0263000, 1.0567000, 1.0622000, 1.0456000, 1.0026000, 0.9384000,
    0.8544499, 0.7514000, 0.6424000, 0.5419000, 0.4479000, 0.3608000,
    0.2835000, 0.2187000, 0.1649000, 0.1212000, 0.0874000, 0.0636000,
    0.0467700, 0.0329000, 0.0227000, 0.0158400, 0.0113592, 0.0081109,
    0.0057903, 0.0041095, 0.0028993, 0.0020492, 0.0014400, 0.0009999,
    0.0006901, 0.0004760, 0.0003323, 0.0002348, 0.0001662, 0.0001174,
    0.0000831, 0.0000587, 0.0000415,
];

const CIE_Y_BAR: [f64; SPECTRAL_BINS] = [
    0.0000390, 0.0000640, 0.0001200, 0.0002170, 0.0003960, 0.0006400,
    0.0012100, 0.0021800, 0.0040000, 0.0073000, 0.0116000, 0.0168400,
    0.0230000, 0.0298000, 0.0380000, 0.0480000, 0.0600000, 0.0739000,
    0.0909800, 0.1126000, 0.1390200, 0.1693000, 0.2080200, 0.2586000,
    0.3230000, 0.4073000, 0.5030000, 0.6082000, 0.7100000, 0.7932000,
    0.8620000, 0.9148501, 0.9540000, 0.9803000, 0.9949501, 1.0000000,
    0.9950000, 0.9786000, 0.9520000, 0.9154000, 0.8700000, 0.8163000,
    0.7570000, 0.6949000, 0.6310000, 0.5668000, 0.5030000, 0.4412000,
    0.3810000, 0.3210000, 0.2650000, 0.2170000, 0.1750000, 0.1382000,
    0.1070000, 0.0816000, 0.0610000, 0.0445800, 0.0320000, 0.0232000,
    0.0170000, 0.0119200, 0.0082100, 0.0057230, 0.0041020, 0.0029290,
    0.0020910, 0.0014840, 0.0010470, 0.0007400, 0.0005200, 0.0003611,
    0.0002492, 0.0001719, 0.0001200, 0.0000848, 0.0000600, 0.0000424,
    0.0000300, 0.0000212, 0.0000150,
];

const CIE_Z_BAR: [f64; SPECTRAL_BINS] = [
    0.0064500, 0.0105500, 0.0200500, 0.0362100, 0.0678500, 0.1102000,
    0.2074000, 0.3713000, 0.6456000, 1.0390501, 1.3856000, 1.6229600,
    1.7470600, 1.7826000, 1.7721100, 1.7441000, 1.6692000, 1.5281000,
    1.2876400, 1.0419000, 0.8129501, 0.6162000, 0.4651800, 0.3533000,
    0.2720000, 0.2123000, 0.1582000, 0.1117000, 0.0782500, 0.0572500,
    0.0421600, 0.0298400, 0.0203000, 0.0134000, 0.0087500, 0.0057500,
    0.0039000, 0.0027500, 0.0021000, 0.0018000, 0.0016500, 0.0014000,
    0.0011000, 0.0010000, 0.0008000, 0.0006000, 0.0003400, 0.0002400,
    0.0001900, 0.0001000, 0.0000500, 0.0000300, 0.0000200, 0.0000100,
    0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000,
    0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000,
    0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000,
    0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000,
    0.0000000, 0.0000000, 0.0000000,
];

// ISO 11664-2 / CIE S 014-2: CIE Standard Illuminant D65 (380..=780 nm, 5 nm step).
const CIE_D65_SPD: [f64; SPECTRAL_BINS] = [
    49.9755000, 52.3118000, 54.6482000, 68.7015000, 82.7549000, 87.1204000,
    91.4860000, 92.4589000, 93.4318000, 90.0570000, 86.6823000, 95.7736000,
    104.8650000, 110.9360000, 117.0080000, 117.4100000, 117.8120000, 116.3360000,
    114.8610000, 115.3920000, 115.9230000, 112.3670000, 108.8110000, 109.0820000,
    109.3540000, 108.5780000, 107.8020000, 106.2960000, 104.7900000, 106.2390000,
    107.6890000, 106.0470000, 104.4050000, 104.2250000, 104.0460000, 102.0230000,
    100.0000000, 98.1671000, 96.3342000, 96.0611000, 95.7880000, 92.2368000,
    88.6856000, 89.3459000, 90.0062000, 89.8026000, 89.5991000, 88.6489000,
    87.6987000, 85.4936000, 83.2886000, 83.4939000, 83.6992000, 81.8630000,
    80.0268000, 80.1207000, 80.2146000, 81.2462000, 82.2778000, 80.2810000,
    78.2842000, 74.0027000, 69.7213000, 70.6652000, 71.6091000, 72.9790000,
    74.3490000, 67.9765000, 61.6040000, 65.7448000, 69.8856000, 72.4863000,
    75.0870000, 69.3398000, 63.5927000, 55.0054000, 46.4182000, 56.6118000,
    66.8054000, 65.0941000, 63.3828000,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectralFilmId {
    DaylightPrint,
    WarmPortrait,
    CinePrint,
    VividPositive,
    SilverPan,
    Portrait160,
    Portrait400,
    Portrait800,
    StudioColor800,
    EditorialScan800,
    DocumentaryMatte,
    UrbanSplitNeg,
    DeepSilverMono,
    CrispPositive,
}

impl SpectralFilmId {
    pub const ALL: [Self; 14] = [
        Self::DaylightPrint,
        Self::WarmPortrait,
        Self::CinePrint,
        Self::VividPositive,
        Self::SilverPan,
        Self::Portrait160,
        Self::Portrait400,
        Self::Portrait800,
        Self::StudioColor800,
        Self::EditorialScan800,
        Self::DocumentaryMatte,
        Self::UrbanSplitNeg,
        Self::DeepSilverMono,
        Self::CrispPositive,
    ];

    pub const fn file_name(self) -> &'static str {
        match self {
            Self::DaylightPrint => "spectral_daylight_print_p3.cube",
            Self::WarmPortrait => "spectral_warm_portrait_p3.cube",
            Self::CinePrint => "spectral_cine_print_p3.cube",
            Self::VividPositive => "spectral_vivid_positive_p3.cube",
            Self::SilverPan => "spectral_silver_pan_p3.cube",
            Self::Portrait160 => "spectral_portrait_160_p3.cube",
            Self::Portrait400 => "spectral_portrait_400_p3.cube",
            Self::Portrait800 => "spectral_portrait_800_p3.cube",
            Self::StudioColor800 => "spectral_studio_color_800_p3.cube",
            Self::EditorialScan800 => "spectral_editorial_scan_800_p3.cube",
            Self::DocumentaryMatte => "spectral_documentary_matte_p3.cube",
            Self::UrbanSplitNeg => "spectral_urban_split_neg_p3.cube",
            Self::DeepSilverMono => "spectral_deep_silver_mono_p3.cube",
            Self::CrispPositive => "spectral_crisp_positive_p3.cube",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::DaylightPrint => "Spectral Daylight Print",
            Self::WarmPortrait => "Spectral Warm Portrait",
            Self::CinePrint => "Spectral Cine Print",
            Self::VividPositive => "Spectral Vivid Positive",
            Self::SilverPan => "Spectral Silver Pan 400",
            Self::Portrait160 => "Spectral Portrait 160",
            Self::Portrait400 => "Spectral Portrait 400",
            Self::Portrait800 => "Spectral Portrait 800",
            Self::StudioColor800 => "Spectral Studio Color 800",
            Self::EditorialScan800 => "Spectral Editorial Scan 800",
            Self::DocumentaryMatte => "Spectral Documentary Matte",
            Self::UrbanSplitNeg => "Spectral Urban Split 400",
            Self::DeepSilverMono => "Spectral Deep Silver Mono",
            Self::CrispPositive => "Spectral Crisp Positive",
        }
    }

    pub const fn ui_label(self) -> &'static str {
        match self {
            Self::DaylightPrint => "日光负片",
            Self::WarmPortrait => "人像暖负",
            Self::CinePrint => "电影印片",
            Self::VividPositive => "鲜明正片",
            Self::SilverPan => "全色银盐",
            Self::Portrait160 => "柔和人像 160",
            Self::Portrait400 => "暖金人像 400",
            Self::Portrait800 => "高感人像 800",
            Self::StudioColor800 => "影棚彩负 800",
            Self::EditorialScan800 => "纪实扫描 800",
            Self::DocumentaryMatte => "纪实低饱和",
            Self::UrbanSplitNeg => "街头青橙",
            Self::DeepSilverMono => "深银高反差",
            Self::CrispPositive => "明快反转",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::DaylightPrint => "Balanced daylight negative + optical print paper (AppleLog Rec.2020 -> Display P3)",
            Self::WarmPortrait => "Warm portrait negative + amber-balanced print paper with long highlight shoulder",
            Self::CinePrint => "Cinema negative + high-density print stock with subtractive cyan-teal shadows",
            Self::VividPositive => "Direct reversal slide with tight spectral peaks and Beer-Lambert dye purity",
            Self::SilverPan => "Panchromatic silver-halide + variable-contrast fiber paper (strictly achromatic)",
            Self::Portrait160 => "Clean-room ISO 160 portrait tabular negative + RA-4 print paper with pastel highlight DIR release",
            Self::Portrait400 => "Clean-room ISO 400 balanced portrait tabular negative + RA-4 print paper with golden skin rolloff",
            Self::Portrait800 => "Clean-room ISO 800 high-speed editorial tabular negative + RA-4 print paper",
            Self::StudioColor800 => "Clean-room ISO 800 tabular negative + high-gamut RA-4 optical print paper",
            Self::EditorialScan800 => "Clean-room ISO 800 tabular negative + narrow-band LED scanner model with scene-linear halation & organic dye-cloud grain",
            Self::DocumentaryMatte => "Clean-room low-saturation documentary negative with cool-slate shadows and neutral clean highlights",
            Self::UrbanSplitNeg => "Clean-room street negative with emerald-slate shadows, warm amber highlights, and subtle optical FX",
            Self::DeepSilverMono => "Clean-room red-weighted panchromatic silver-halide negative + deep D-max fiber paper (strictly achromatic)",
            Self::CrispPositive => "Clean-room balanced reversal slide transparency with crisp microcontrast and smooth positive shoulder",
        }
    }

    /// Self-describing optical film FX parameters emitted via `# rawstock_film_fx:` ONLY when non-zero.
    pub const fn film_fx(self) -> (f32, f32) {
        match self {
            Self::EditorialScan800 => (0.32, 0.22),
            Self::UrbanSplitNeg => (0.18, 0.16),
            _ => (0.0, 0.0),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AsymGauss {
    peak_nm: f64,
    sigma_lo: f64,
    sigma_hi: f64,
    amp: f64,
}

impl AsymGauss {
    #[inline]
    fn eval(self, nm: f64) -> f64 {
        let d = nm - self.peak_nm;
        let s = if d < 0.0 { self.sigma_lo } else { self.sigma_hi };
        self.amp * (-0.5 * (d / s) * (d / s)).exp()
    }
}

#[derive(Debug, Clone, Copy)]
struct DyeProfile {
    primary: AsymGauss,
    secondary: AsymGauss,
    tertiary: AsymGauss,
}

impl DyeProfile {
    #[inline]
    fn eval(self, nm: f64) -> f64 {
        (self.primary.eval(nm) + self.secondary.eval(nm) + self.tertiary.eval(nm)).max(0.0)
    }
}

/// Asymmetric Richards logistic H&D sensitometry curve:
/// `D(h) = d_min + (d_max - d_min) / (1 + exp(-alpha * (h - h0)))^p`
#[derive(Debug, Clone, Copy)]
struct HdCurve {
    d_min: f64,
    d_max: f64,
    alpha: f64,
    h0: f64,
    p: f64,
}

impl HdCurve {
    #[inline]
    fn eval(self, h: f64) -> f64 {
        let z = (-self.alpha * (h - self.h0)).clamp(-60.0, 60.0);
        let denom = (1.0 + z.exp()).powf(self.p);
        self.d_min + (self.d_max - self.d_min) / denom
    }

    #[inline]
    fn delta_d(self, h: f64) -> f64 {
        self.eval(h) - self.d_min
    }
}

#[derive(Debug, Clone, Copy)]
enum StockTopology {
    PrintPaper {
        paper_sens: [AsymGauss; 3],
        paper_hd: [HdCurve; 3],
        paper_dir: [[f64; 3]; 3],
        paper_dyes: [DyeProfile; 3],
        enlarger_k: f64,
    },
    ReversalSlide,
    SilverMono {
        paper_hd: HdCurve,
    },
}

#[derive(Debug, Clone, Copy)]
struct StockSpec {
    _id: SpectralFilmId,
    neg_sens: [AsymGauss; 3],
    neg_hd: [HdCurve; 3],
    dir_matrix: [[f64; 3]; 3],
    /// Smoothly releases DIR interlayer inhibition toward identity in deep highlights (`0.0` = disabled).
    dir_highlight_release: f64,
    dyes: [DyeProfile; 3],
    flare: f64,
    /// Target Display P3 OETF luminance for 18% middle gray.
    midgray_oetf: f64,
    /// Intentional subtle neutral-gray paper tint in linear P3 RGB (multiplies viewing XYZ->RGB).
    neutral_tint_rgb: [f64; 3],
    /// Post-print viewing gamma / contrast polish for tone shoulder separation (`1.0` = raw paper).
    view_contrast_bias: f64,
    /// Shadow floor lift simulating subtle print base / optical flare veil (`0.0..0.008`).
    view_flare: f64,
    topology: StockTopology,
}

/// Precomputed spectral grid and calibrated stock model.
pub struct CalibratedSpectralFilm {
    pub id: SpectralFilmId,
    spec: StockSpec,
    /// Normalized CIE 1931 * D65 weights so flat `R == 1.0` integrates to exact `D65::XYZ`.
    xyz_w: [[f64; SPECTRAL_BINS]; 3],
    /// Normalized D65 illuminant SPD (`Y_D65 == 1.0` sum).
    d65_norm: [f64; SPECTRAL_BINS],
    /// Negative emulsion sensitivity curves normalized so D65 flat `R == 1.0` yields `[1, 1, 1]`.
    neg_sens_norm: [[f64; SPECTRAL_BINS]; 3],
    /// Dye absorbance spectra `[C, M, Y][81]`.
    neg_dye_abs: [[f64; SPECTRAL_BINS]; 3],
    /// For `PrintPaper`: enlarger SPD * paper sensitivity curves `[R, G, B][81]`.
    paper_kernel: [[f64; SPECTRAL_BINS]; 3],
    paper_dye_abs: [[f64; SPECTRAL_BINS]; 3],
    /// Auto-solved dichroic filtration multipliers (PrintPaper) or viewing white balance.
    channel_cal: [f64; 3],
    /// Auto-solved exposure offset in `log10` units so 18% gray hits `midgray_oetf`.
    exposure_log10_shift: f64,
    /// Paper white transmittance baseline for normalization (`1.0` for mono).
    white_xyz_scale: [f64; 3],
    /// Viewing paper base RGB tint normalization factor so neutral gray matches `neutral_tint_rgb`.
    white_norm_rgb: [f64; 3],
    /// Mono panchromatic weights if `SilverMono`.
    mono_sens_norm: [f64; SPECTRAL_BINS],
    mono_midgray_shift: f64,
    mono_white_norm: f64,
}

#[inline]
fn wavelength_nm(i: usize) -> f64 {
    SPECTRAL_START_NM + (i as f64) * SPECTRAL_STEP_NM
}

/// Raw CIE 1931 2-deg * D65 rectangular sum normalized to `Y = 1.0` (matches ISO 11664).
pub fn cie_d65_white_xyz_raw() -> [f64; 3] {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sz = 0.0;
    for i in 0..SPECTRAL_BINS {
        let d = CIE_D65_SPD[i];
        sx += CIE_X_BAR[i] * d;
        sy += CIE_Y_BAR[i] * d;
        sz += CIE_Z_BAR[i] * d;
    }
    [sx / sy, 1.0, sz / sy]
}

fn planckian_spd(kelvin: f64) -> [f64; SPECTRAL_BINS] {
    const C2: f64 = 1.4388e7; // nm * K (ITS-90)
    let mut out = [0.0f64; SPECTRAL_BINS];
    let norm = 560.0f64.powi(-5) / ((C2 / (560.0 * kelvin)).exp() - 1.0);
    for (i, slot) in out.iter_mut().enumerate() {
        let l = wavelength_nm(i);
        let raw = l.powi(-5) / ((C2 / (l * kelvin)).exp() - 1.0);
        *slot = raw / norm;
    }
    out
}

/// Standard photographic negative CMY dye absorbance profiles (effective masked C-41 physics:
/// the integral orange mask cancels ~70% of unwanted secondary cross-absorption during printing).
fn standard_neg_dyes() -> [DyeProfile; 3] {
    [
        // Cyan dye (absorbs 600-690 nm cleanly, minimal residual green/blue crosstalk)
        DyeProfile {
            primary: AsymGauss { peak_nm: 642.0, sigma_lo: 48.0, sigma_hi: 52.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 540.0, sigma_lo: 34.0, sigma_hi: 36.0, amp: 0.025 },
            tertiary: AsymGauss { peak_nm: 435.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.020 },
        },
        // Magenta dye (absorbs 515-575 nm, gentle organic blue secondary ~436 nm)
        DyeProfile {
            primary: AsymGauss { peak_nm: 542.0, sigma_lo: 34.0, sigma_hi: 32.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 436.0, sigma_lo: 26.0, sigma_hi: 24.0, amp: 0.045 },
            tertiary: AsymGauss { peak_nm: 635.0, sigma_lo: 30.0, sigma_hi: 30.0, amp: 0.012 },
        },
        // Yellow dye (absorbs 405-485 nm, subtle warm shoulder ~498 nm)
        DyeProfile {
            primary: AsymGauss { peak_nm: 444.0, sigma_lo: 36.0, sigma_hi: 32.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 498.0, sigma_lo: 20.0, sigma_hi: 18.0, amp: 0.028 },
            tertiary: AsymGauss { peak_nm: 398.0, sigma_lo: 22.0, sigma_hi: 22.0, amp: 0.14 },
        },
    ]
}

/// Optical print paper CMY dye profiles (tight photographic peaks for deep pure reds, rich greens,
/// and clean D65 neutral highlights with zero shadow/highlight crossover).
fn standard_paper_dyes() -> [DyeProfile; 3] {
    [
        DyeProfile {
            primary: AsymGauss { peak_nm: 640.0, sigma_lo: 48.0, sigma_hi: 54.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 545.0, sigma_lo: 32.0, sigma_hi: 32.0, amp: 0.020 },
            tertiary: AsymGauss { peak_nm: 435.0, sigma_lo: 26.0, sigma_hi: 26.0, amp: 0.015 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 543.0, sigma_lo: 32.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 436.0, sigma_lo: 24.0, sigma_hi: 22.0, amp: 0.035 },
            tertiary: AsymGauss { peak_nm: 635.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.010 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 444.0, sigma_lo: 36.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 496.0, sigma_lo: 18.0, sigma_hi: 16.0, amp: 0.020 },
            tertiary: AsymGauss { peak_nm: 398.0, sigma_lo: 22.0, sigma_hi: 22.0, amp: 0.12 },
        },
    ]
}

/// Reversal slide CMY dyes (high-purity narrow absorption bands).
fn slide_dyes() -> [DyeProfile; 3] {
    [
        DyeProfile {
            primary: AsymGauss { peak_nm: 640.0, sigma_lo: 50.0, sigma_hi: 56.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 545.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.015 },
            tertiary: AsymGauss { peak_nm: 432.0, sigma_lo: 24.0, sigma_hi: 24.0, amp: 0.012 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 542.0, sigma_lo: 30.0, sigma_hi: 28.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 434.0, sigma_lo: 22.0, sigma_hi: 20.0, amp: 0.028 },
            tertiary: AsymGauss { peak_nm: 635.0, sigma_lo: 26.0, sigma_hi: 26.0, amp: 0.008 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 443.0, sigma_lo: 36.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 495.0, sigma_lo: 16.0, sigma_hi: 14.0, amp: 0.015 },
            tertiary: AsymGauss { peak_nm: 398.0, sigma_lo: 22.0, sigma_hi: 22.0, amp: 0.12 },
        },
    ]
}

fn paper_sens_standard() -> [AsymGauss; 3] {
    [
        // Aligned closely with cyan/magenta/yellow dye absorption peaks to avoid spectral mismatch.
        AsymGauss { peak_nm: 642.0, sigma_lo: 22.0, sigma_hi: 22.0, amp: 1.0 },
        AsymGauss { peak_nm: 543.0, sigma_lo: 20.0, sigma_hi: 20.0, amp: 1.0 },
        AsymGauss { peak_nm: 446.0, sigma_lo: 20.0, sigma_hi: 20.0, amp: 1.0 },
    ]
}

/// Effective Status M masked C-41 tabular-grain negative dye absorbance profiles:
/// orange masking couplers cancel most unwanted secondary absorption while preserving smooth
/// organic red-orange/green coupling inside the RA-4 optical print stage.
fn c41_tabular_neg_dyes() -> [DyeProfile; 3] {
    [
        DyeProfile {
            primary: AsymGauss { peak_nm: 652.0, sigma_lo: 46.0, sigma_hi: 54.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 545.0, sigma_lo: 32.0, sigma_hi: 34.0, amp: 0.022 },
            tertiary: AsymGauss { peak_nm: 438.0, sigma_lo: 26.0, sigma_hi: 26.0, amp: 0.018 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 545.0, sigma_lo: 33.0, sigma_hi: 31.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 438.0, sigma_lo: 25.0, sigma_hi: 24.0, amp: 0.042 },
            tertiary: AsymGauss { peak_nm: 642.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.011 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 442.0, sigma_lo: 34.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 496.0, sigma_lo: 18.0, sigma_hi: 16.0, amp: 0.024 },
            tertiary: AsymGauss { peak_nm: 396.0, sigma_lo: 20.0, sigma_hi: 20.0, amp: 0.12 },
        },
    ]
}

/// Long-red-shifted RA-4 chromogenic portrait paper sensitivity.
fn paper_sens_ra4_portrait() -> [AsymGauss; 3] {
    [
        AsymGauss { peak_nm: 684.0, sigma_lo: 22.0, sigma_hi: 20.0, amp: 1.0 },
        AsymGauss { peak_nm: 550.0, sigma_lo: 19.0, sigma_hi: 19.0, amp: 1.0 },
        AsymGauss { peak_nm: 454.0, sigma_lo: 19.0, sigma_hi: 18.0, amp: 1.0 },
    ]
}

/// Crisp narrow-band RA-4 studio optical print paper sensitivity.
fn paper_sens_ra4_studio() -> [AsymGauss; 3] {
    [
        AsymGauss { peak_nm: 688.0, sigma_lo: 20.0, sigma_hi: 18.0, amp: 1.0 },
        AsymGauss { peak_nm: 550.0, sigma_lo: 18.0, sigma_hi: 18.0, amp: 1.0 },
        AsymGauss { peak_nm: 456.0, sigma_lo: 18.0, sigma_hi: 17.0, amp: 1.0 },
    ]
}

/// Narrow-band editorial RGB LED scanner sensitivities (clean cyan-cerulean sky separation,
/// organic olive-emerald foliage, crisp golden-amber highlights).
fn scanner_sens_editorial_led() -> [AsymGauss; 3] {
    [
        AsymGauss { peak_nm: 686.0, sigma_lo: 18.0, sigma_hi: 17.0, amp: 1.0 },
        AsymGauss { peak_nm: 540.0, sigma_lo: 19.0, sigma_hi: 17.0, amp: 1.0 },
        AsymGauss { peak_nm: 454.0, sigma_lo: 17.0, sigma_hi: 16.0, amp: 1.0 },
    ]
}

/// Velvety smooth portrait print paper CMY dyes (gentle transitions for flattering skin).
fn portrait_ra4_paper_dyes() -> [DyeProfile; 3] {
    [
        DyeProfile {
            primary: AsymGauss { peak_nm: 644.0, sigma_lo: 48.0, sigma_hi: 54.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 546.0, sigma_lo: 32.0, sigma_hi: 32.0, amp: 0.022 },
            tertiary: AsymGauss { peak_nm: 436.0, sigma_lo: 26.0, sigma_hi: 26.0, amp: 0.016 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 544.0, sigma_lo: 32.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 436.0, sigma_lo: 24.0, sigma_hi: 22.0, amp: 0.036 },
            tertiary: AsymGauss { peak_nm: 636.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.010 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 445.0, sigma_lo: 36.0, sigma_hi: 30.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 497.0, sigma_lo: 18.0, sigma_hi: 16.0, amp: 0.020 },
            tertiary: AsymGauss { peak_nm: 398.0, sigma_lo: 22.0, sigma_hi: 22.0, amp: 0.11 },
        },
    ]
}

/// High-gamut clean RA-4 studio optical print paper CMY dyes (tighter side lobes for deep blues,
/// lush greens, and crisp bright whites).
fn studio_ra4_paper_dyes() -> [DyeProfile; 3] {
    [
        DyeProfile {
            primary: AsymGauss { peak_nm: 642.0, sigma_lo: 46.0, sigma_hi: 52.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 542.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 0.014 },
            tertiary: AsymGauss { peak_nm: 432.0, sigma_lo: 24.0, sigma_hi: 24.0, amp: 0.010 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 541.0, sigma_lo: 29.0, sigma_hi: 27.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 434.0, sigma_lo: 22.0, sigma_hi: 20.0, amp: 0.026 },
            tertiary: AsymGauss { peak_nm: 634.0, sigma_lo: 26.0, sigma_hi: 26.0, amp: 0.008 },
        },
        DyeProfile {
            primary: AsymGauss { peak_nm: 443.0, sigma_lo: 34.0, sigma_hi: 28.0, amp: 1.00 },
            secondary: AsymGauss { peak_nm: 494.0, sigma_lo: 16.0, sigma_hi: 14.0, amp: 0.014 },
            tertiary: AsymGauss { peak_nm: 396.0, sigma_lo: 20.0, sigma_hi: 20.0, amp: 0.10 },
        },
    ]
}

/// Ensures exact row-sum-1.0 DIR inhibition matrix (preserves neutral gray axis identically).
const fn dir_row_sum_1(off_rg: f64, off_rb: f64, off_gr: f64, off_gb: f64, off_br: f64, off_bg: f64) -> [[f64; 3]; 3] {
    [
        [1.0 + off_rg + off_rb, -off_rg, -off_rb],
        [-off_gr, 1.0 + off_gr + off_gb, -off_gb],
        [-off_br, -off_bg, 1.0 + off_br + off_bg],
    ]
}

fn stock_spec(id: SpectralFilmId) -> StockSpec {
    match id {
        SpectralFilmId::DaylightPrint => StockSpec {
            _id: id,
            // Balanced daylight negative: clean neutral gray axis, crisp natural skin & foliage.
            neg_sens: [
                AsymGauss { peak_nm: 620.0, sigma_lo: 30.0, sigma_hi: 26.0, amp: 1.0 },
                AsymGauss { peak_nm: 540.0, sigma_lo: 27.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 448.0, sigma_lo: 26.0, sigma_hi: 24.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.55, alpha: 1.62, h0: 0.04, p: 1.25 },
                HdCurve { d_min: 0.0, d_max: 2.55, alpha: 1.62, h0: 0.04, p: 1.25 },
                HdCurve { d_min: 0.0, d_max: 2.55, alpha: 1.62, h0: 0.04, p: 1.25 },
            ],
            // Match off_br >= off_gr so saturated red highlights stay crimson-coral, never pink-magenta.
            dir_matrix: dir_row_sum_1(0.06, 0.03, 0.04, 0.05, 0.06, 0.05),
            dir_highlight_release: 0.0,
            dyes: standard_neg_dyes(),
            flare: 0.0004,
            midgray_oetf: 0.464,
            neutral_tint_rgb: [1.0, 1.0, 1.0],
            view_contrast_bias: 1.0,
            view_flare: 0.0003,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_standard(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.48, h0: 0.00, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.48, h0: 0.00, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.48, h0: 0.00, p: 0.92 },
                ],
                paper_dir: dir_row_sum_1(0.03, 0.02, 0.02, 0.02, 0.03, 0.03),
                paper_dyes: standard_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::WarmPortrait => StockSpec {
            _id: id,
            // Broader G/R overlap softens skin redness transitions & keeps luminous pastel highlights.
            neg_sens: [
                AsymGauss { peak_nm: 614.0, sigma_lo: 34.0, sigma_hi: 28.0, amp: 1.0 },
                AsymGauss { peak_nm: 544.0, sigma_lo: 28.0, sigma_hi: 28.0, amp: 1.0 },
                AsymGauss { peak_nm: 448.0, sigma_lo: 27.0, sigma_hi: 26.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.50, alpha: 1.54, h0: 0.08, p: 1.30 },
                HdCurve { d_min: 0.0, d_max: 2.50, alpha: 1.54, h0: 0.08, p: 1.30 },
                HdCurve { d_min: 0.0, d_max: 2.50, alpha: 1.54, h0: 0.08, p: 1.30 },
            ],
            dir_matrix: dir_row_sum_1(0.05, 0.02, 0.03, 0.04, 0.05, 0.04),
            dir_highlight_release: 0.0,
            dyes: standard_neg_dyes(),
            flare: 0.0005,
            midgray_oetf: 0.478,
            neutral_tint_rgb: [1.018, 1.000, 0.974],
            view_contrast_bias: 1.0,
            view_flare: 0.0004,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_standard(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.65, alpha: 2.38, h0: 0.02, p: 0.90 },
                    HdCurve { d_min: 0.0, d_max: 2.65, alpha: 2.38, h0: 0.02, p: 0.90 },
                    HdCurve { d_min: 0.0, d_max: 2.65, alpha: 2.38, h0: 0.02, p: 0.90 },
                ],
                paper_dir: dir_row_sum_1(0.02, 0.01, 0.02, 0.02, 0.02, 0.02),
                paper_dyes: standard_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::CinePrint => StockSpec {
            _id: id,
            // Cinema negative + rich print stock: crisp midtones, cool shadow toe, golden highlights.
            neg_sens: [
                AsymGauss { peak_nm: 620.0, sigma_lo: 30.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 536.0, sigma_lo: 25.0, sigma_hi: 23.0, amp: 1.0 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 25.0, sigma_hi: 23.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.65, alpha: 1.64, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.62, alpha: 1.64, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.58, alpha: 1.64, h0: 0.03, p: 1.24 },
            ],
            dir_matrix: dir_row_sum_1(0.07, 0.03, 0.03, 0.05, 0.09, 0.06),
            dir_highlight_release: 0.0,
            dyes: standard_neg_dyes(),
            flare: 0.0004,
            midgray_oetf: 0.456,
            neutral_tint_rgb: [0.994, 1.000, 1.006],
            view_contrast_bias: 1.0,
            view_flare: 0.0003,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_standard(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.85, alpha: 2.42, h0: 0.00, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.78, alpha: 2.42, h0: 0.00, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.72, alpha: 2.42, h0: 0.00, p: 0.92 },
                ],
                paper_dir: dir_row_sum_1(0.03, 0.02, 0.02, 0.03, 0.04, 0.03),
                paper_dyes: standard_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::VividPositive => StockSpec {
            _id: id,
            // Reversal slide: tight spectral peaks + balanced DIR coupler purity -> rich dye saturation.
            neg_sens: [
                AsymGauss { peak_nm: 618.0, sigma_lo: 30.0, sigma_hi: 24.0, amp: 1.0 },
                AsymGauss { peak_nm: 536.0, sigma_lo: 23.0, sigma_hi: 22.0, amp: 1.0 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 22.0, sigma_hi: 20.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.38, h0: 0.08, p: 1.05 },
                HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.38, h0: 0.08, p: 1.05 },
                HdCurve { d_min: 0.0, d_max: 2.75, alpha: 2.38, h0: 0.08, p: 1.05 },
            ],
            // Keep off_br >= off_gr so saturated slide reds roll cleanly through coral-scarlet to white.
            dir_matrix: dir_row_sum_1(0.09, 0.04, 0.02, 0.06, 0.14, 0.08),
            dir_highlight_release: 0.0,
            dyes: slide_dyes(),
            flare: 0.0003,
            midgray_oetf: 0.460,
            neutral_tint_rgb: [1.0, 1.0, 1.0],
            view_contrast_bias: 1.0,
            view_flare: 0.0003,
            topology: StockTopology::ReversalSlide,
        },
        SpectralFilmId::SilverPan => StockSpec {
            _id: id,
            // Panchromatic silver-halide emulsion (red-lifted green-balanced + subtle 660 nm tail).
            neg_sens: [
                AsymGauss { peak_nm: 622.0, sigma_lo: 38.0, sigma_hi: 30.0, amp: 0.42 },
                AsymGauss { peak_nm: 538.0, sigma_lo: 38.0, sigma_hi: 34.0, amp: 0.46 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 34.0, sigma_hi: 30.0, amp: 0.12 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.45, alpha: 1.72, h0: 0.04, p: 1.25 },
                HdCurve { d_min: 0.0, d_max: 2.45, alpha: 1.72, h0: 0.04, p: 1.25 },
                HdCurve { d_min: 0.0, d_max: 2.45, alpha: 1.72, h0: 0.04, p: 1.25 },
            ],
            dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dir_highlight_release: 0.0,
            dyes: standard_neg_dyes(),
            flare: 0.0008,
            midgray_oetf: 0.462,
            neutral_tint_rgb: [1.0, 1.0, 1.0],
            view_contrast_bias: 1.0,
            view_flare: 0.0008,
            topology: StockTopology::SilverMono {
                paper_hd: HdCurve { d_min: 0.0, d_max: 2.55, alpha: 3.15, h0: 0.02, p: 0.90 },
            },
        },
        SpectralFilmId::Portrait160 => StockSpec {
            _id: id,
            // ISO 160 fine-grain portrait tabular negative: clean neutral pastel palette & widest highlight latitude.
            neg_sens: [
                AsymGauss { peak_nm: 616.0, sigma_lo: 32.0, sigma_hi: 27.0, amp: 1.0 },
                AsymGauss { peak_nm: 543.0, sigma_lo: 28.0, sigma_hi: 26.0, amp: 1.0 },
                AsymGauss { peak_nm: 447.0, sigma_lo: 26.0, sigma_hi: 24.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.48, alpha: 1.44, h0: 0.08, p: 1.36 },
                HdCurve { d_min: 0.0, d_max: 2.48, alpha: 1.44, h0: 0.08, p: 1.36 },
                HdCurve { d_min: 0.0, d_max: 2.48, alpha: 1.44, h0: 0.08, p: 1.36 },
            ],
            dir_matrix: dir_row_sum_1(0.05, 0.02, 0.03, 0.04, 0.05, 0.04),
            dir_highlight_release: 0.55,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.0006,
            midgray_oetf: 0.476,
            neutral_tint_rgb: [1.006, 1.000, 0.992],
            view_contrast_bias: 1.0,
            view_flare: 0.0009,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_ra4_portrait(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.48, alpha: 2.18, h0: 0.03, p: 0.88 },
                    HdCurve { d_min: 0.0, d_max: 2.48, alpha: 2.18, h0: 0.03, p: 0.88 },
                    HdCurve { d_min: 0.0, d_max: 2.48, alpha: 2.18, h0: 0.03, p: 0.88 },
                ],
                paper_dir: dir_row_sum_1(0.02, 0.01, 0.01, 0.02, 0.02, 0.02),
                paper_dyes: portrait_ra4_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::Portrait400 => StockSpec {
            _id: id,
            // ISO 400 balanced golden-warm portrait negative: smooth skin separation & sage greens.
            neg_sens: [
                AsymGauss { peak_nm: 615.0, sigma_lo: 33.0, sigma_hi: 28.0, amp: 1.0 },
                AsymGauss { peak_nm: 542.0, sigma_lo: 28.0, sigma_hi: 27.0, amp: 1.0 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 26.0, sigma_hi: 25.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.54, h0: 0.07, p: 1.32 },
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.54, h0: 0.07, p: 1.32 },
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.54, h0: 0.07, p: 1.32 },
            ],
            dir_matrix: dir_row_sum_1(0.06, 0.02, 0.03, 0.04, 0.06, 0.05),
            dir_highlight_release: 0.50,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.0005,
            midgray_oetf: 0.472,
            neutral_tint_rgb: [1.016, 1.000, 0.978],
            view_contrast_bias: 1.0,
            view_flare: 0.0006,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_ra4_portrait(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.58, alpha: 2.30, h0: 0.02, p: 0.90 },
                    HdCurve { d_min: 0.0, d_max: 2.58, alpha: 2.30, h0: 0.02, p: 0.90 },
                    HdCurve { d_min: 0.0, d_max: 2.58, alpha: 2.30, h0: 0.02, p: 0.90 },
                ],
                paper_dir: dir_row_sum_1(0.02, 0.01, 0.02, 0.02, 0.03, 0.02),
                paper_dyes: portrait_ra4_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::Portrait800 => StockSpec {
            _id: id,
            // ISO 800 high-speed editorial negative: punchier contrast, richer amber skin & deep low-light shadows.
            neg_sens: [
                AsymGauss { peak_nm: 618.0, sigma_lo: 32.0, sigma_hi: 27.0, amp: 1.0 },
                AsymGauss { peak_nm: 540.0, sigma_lo: 27.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 445.0, sigma_lo: 25.0, sigma_hi: 24.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.66, alpha: 1.62, h0: 0.04, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.63, alpha: 1.62, h0: 0.04, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.58, alpha: 1.62, h0: 0.04, p: 1.24 },
            ],
            dir_matrix: dir_row_sum_1(0.07, 0.03, 0.03, 0.05, 0.08, 0.06),
            dir_highlight_release: 0.45,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.0004,
            midgray_oetf: 0.464,
            neutral_tint_rgb: [1.014, 1.000, 0.986],
            view_contrast_bias: 1.0,
            view_flare: 0.0004,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_ra4_portrait(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.70, alpha: 2.42, h0: 0.01, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.70, alpha: 2.42, h0: 0.01, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.70, alpha: 2.42, h0: 0.01, p: 0.92 },
                ],
                paper_dir: dir_row_sum_1(0.03, 0.02, 0.02, 0.03, 0.04, 0.03),
                paper_dyes: portrait_ra4_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::StudioColor800 => StockSpec {
            _id: id,
            // ISO 800 high-speed negative core optically printed onto crisp high-gamut RA-4 studio paper.
            neg_sens: [
                AsymGauss { peak_nm: 621.0, sigma_lo: 30.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 539.0, sigma_lo: 25.0, sigma_hi: 24.0, amp: 1.0 },
                AsymGauss { peak_nm: 445.0, sigma_lo: 24.0, sigma_hi: 23.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.68, alpha: 1.64, h0: 0.03, p: 1.22 },
                HdCurve { d_min: 0.0, d_max: 2.66, alpha: 1.64, h0: 0.03, p: 1.22 },
                HdCurve { d_min: 0.0, d_max: 2.62, alpha: 1.64, h0: 0.03, p: 1.22 },
            ],
            // Keep off_br >= off_gr so saturated reds roll cleanly toward ivory-white without magenta shift.
            dir_matrix: dir_row_sum_1(0.08, 0.03, 0.03, 0.06, 0.11, 0.07),
            dir_highlight_release: 0.42,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.0003,
            midgray_oetf: 0.462,
            neutral_tint_rgb: [1.004, 1.000, 0.998],
            view_contrast_bias: 1.0,
            view_flare: 0.0003,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_ra4_studio(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.84, alpha: 2.56, h0: 0.00, p: 0.93 },
                    HdCurve { d_min: 0.0, d_max: 2.84, alpha: 2.56, h0: 0.00, p: 0.93 },
                    HdCurve { d_min: 0.0, d_max: 2.84, alpha: 2.56, h0: 0.00, p: 0.93 },
                ],
                paper_dir: dir_row_sum_1(0.04, 0.02, 0.02, 0.03, 0.05, 0.03),
                paper_dyes: studio_ra4_paper_dyes(),
                enlarger_k: 3200.0,
            },
        },
        SpectralFilmId::EditorialScan800 => StockSpec {
            _id: id,
            // ISO 800 tabular negative digitized via a narrow-band LED editorial scanner model:
            // - Cyan-extended green emulsion (`peak 540, sigma_lo 64, sigma_hi 26`) shifts sky blue
            //   toward clean cyan-cerulean (~201–206° HSV) while keeping foliage organic
            //   olive-emerald, skin golden-peach, and orange/gold balanced for diverse scenes.
            // - Nearly symmetric negative D-max + gentle DIR + `dir_highlight_release = 0.92` keep
            //   highlight hue drift MaxHueΔ < 16° with creamy warm rolloff.
            // - Beer-Lambert balanced deep scanner D-max (`[3.12, 3.46, 3.78]`) anchors 0.005 linear
            //   neutral-warm near Y ≈ 0.052 with zero cyan shadow haze.
            neg_sens: [
                AsymGauss { peak_nm: 624.0, sigma_lo: 26.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 540.0, sigma_lo: 64.0, sigma_hi: 26.0, amp: 1.0 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 23.0, sigma_hi: 22.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.68, alpha: 1.65, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.68, alpha: 1.65, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.67, alpha: 1.65, h0: 0.03, p: 1.24 },
            ],
            dir_matrix: dir_row_sum_1(0.008, 0.006, 0.006, 0.006, 0.012, 0.006),
            dir_highlight_release: 0.92,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.00014,
            midgray_oetf: 0.464,
            neutral_tint_rgb: [1.010, 1.002, 0.988],
            view_contrast_bias: 1.0,
            view_flare: 0.00012,
            topology: StockTopology::PrintPaper {
                paper_sens: scanner_sens_editorial_led(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 3.12, alpha: 2.48, h0: 0.00, p: 0.94 },
                    HdCurve { d_min: 0.0, d_max: 3.46, alpha: 2.48, h0: 0.00, p: 0.94 },
                    HdCurve { d_min: 0.0, d_max: 3.78, alpha: 2.48, h0: 0.00, p: 0.94 },
                ],
                paper_dir: dir_row_sum_1(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                paper_dyes: studio_ra4_paper_dyes(),
                enlarger_k: 3180.0,
            },
        },
        SpectralFilmId::DocumentaryMatte => StockSpec {
            _id: id,
            // Restrained low-saturation documentary negative: broader G/R spectral overlap softens
            // chroma naturally without digital desaturation, paired with cool-slate shadows and
            // clean neutral highlights.
            neg_sens: [
                AsymGauss { peak_nm: 612.0, sigma_lo: 38.0, sigma_hi: 32.0, amp: 1.0 },
                AsymGauss { peak_nm: 542.0, sigma_lo: 34.0, sigma_hi: 32.0, amp: 1.0 },
                AsymGauss { peak_nm: 448.0, sigma_lo: 32.0, sigma_hi: 30.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.58, alpha: 1.56, h0: 0.05, p: 1.26 },
                HdCurve { d_min: 0.0, d_max: 2.56, alpha: 1.56, h0: 0.05, p: 1.26 },
                HdCurve { d_min: 0.0, d_max: 2.52, alpha: 1.56, h0: 0.05, p: 1.26 },
            ],
            dir_matrix: dir_row_sum_1(0.02, 0.01, 0.015, 0.02, 0.02, 0.02),
            dir_highlight_release: 0.50,
            dyes: standard_neg_dyes(),
            flare: 0.0005,
            midgray_oetf: 0.458,
            neutral_tint_rgb: [0.996, 1.000, 1.004],
            view_contrast_bias: 1.0,
            view_flare: 0.0008,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_standard(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.88, alpha: 2.38, h0: 0.01, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.74, alpha: 2.38, h0: 0.01, p: 0.92 },
                    HdCurve { d_min: 0.0, d_max: 2.66, alpha: 2.38, h0: 0.01, p: 0.92 },
                ],
                paper_dir: dir_row_sum_1(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                paper_dyes: standard_paper_dyes(),
                enlarger_k: 3150.0,
            },
        },
        SpectralFilmId::UrbanSplitNeg => StockSpec {
            _id: id,
            // Crisp street split-tone negative: emerald-slate deep shadows transitioning into
            // warm amber mid-highlights with subtle halation & organic dye-cloud grain.
            neg_sens: [
                AsymGauss { peak_nm: 622.0, sigma_lo: 28.0, sigma_hi: 25.0, amp: 1.0 },
                AsymGauss { peak_nm: 535.0, sigma_lo: 26.0, sigma_hi: 24.0, amp: 1.0 },
                AsymGauss { peak_nm: 445.0, sigma_lo: 24.0, sigma_hi: 22.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.68, alpha: 1.66, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.64, alpha: 1.66, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.58, alpha: 1.66, h0: 0.03, p: 1.24 },
            ],
            dir_matrix: dir_row_sum_1(0.06, 0.025, 0.025, 0.045, 0.09, 0.05),
            dir_highlight_release: 0.55,
            dyes: c41_tabular_neg_dyes(),
            flare: 0.0003,
            midgray_oetf: 0.460,
            neutral_tint_rgb: [1.012, 1.000, 0.986],
            view_contrast_bias: 1.0,
            view_flare: 0.0003,
            topology: StockTopology::PrintPaper {
                paper_sens: paper_sens_ra4_studio(),
                paper_hd: [
                    HdCurve { d_min: 0.0, d_max: 2.98, alpha: 2.52, h0: 0.00, p: 0.94 },
                    HdCurve { d_min: 0.0, d_max: 2.78, alpha: 2.52, h0: 0.00, p: 0.94 },
                    HdCurve { d_min: 0.0, d_max: 2.72, alpha: 2.52, h0: 0.00, p: 0.94 },
                ],
                paper_dir: dir_row_sum_1(0.02, 0.01, 0.015, 0.02, 0.03, 0.02),
                paper_dyes: studio_ra4_paper_dyes(),
                enlarger_k: 3180.0,
            },
        },
        SpectralFilmId::DeepSilverMono => StockSpec {
            _id: id,
            // Red-weighted panchromatic silver-halide emulsion + deep fiber paper: dramatic skies,
            // firm D-max anchor (deeper than SilverPan without black crush), strictly achromatic (`r == g == b`).
            neg_sens: [
                AsymGauss { peak_nm: 626.0, sigma_lo: 36.0, sigma_hi: 28.0, amp: 0.54 },
                AsymGauss { peak_nm: 540.0, sigma_lo: 34.0, sigma_hi: 30.0, amp: 0.38 },
                AsymGauss { peak_nm: 446.0, sigma_lo: 30.0, sigma_hi: 26.0, amp: 0.08 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.72, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.72, h0: 0.03, p: 1.24 },
                HdCurve { d_min: 0.0, d_max: 2.54, alpha: 1.72, h0: 0.03, p: 1.24 },
            ],
            dir_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dir_highlight_release: 0.0,
            dyes: standard_neg_dyes(),
            flare: 0.0006,
            midgray_oetf: 0.454,
            neutral_tint_rgb: [1.0, 1.0, 1.0],
            view_contrast_bias: 1.0,
            view_flare: 0.0008,
            topology: StockTopology::SilverMono {
                paper_hd: HdCurve { d_min: 0.0, d_max: 2.58, alpha: 3.05, h0: 0.02, p: 0.90 },
            },
        },
        SpectralFilmId::CrispPositive => StockSpec {
            _id: id,
            // Clean balanced reversal slide: natural-saturation daylight transparency with smooth
            // shoulder curvature and crisp positive separation on a neutral D65 lightbox.
            neg_sens: [
                AsymGauss { peak_nm: 610.0, sigma_lo: 28.0, sigma_hi: 16.0, amp: 1.0 },
                AsymGauss { peak_nm: 540.0, sigma_lo: 26.0, sigma_hi: 24.0, amp: 1.0 },
                AsymGauss { peak_nm: 448.0, sigma_lo: 24.0, sigma_hi: 22.0, amp: 1.0 },
            ],
            neg_hd: [
                HdCurve { d_min: 0.0, d_max: 2.64, alpha: 2.20, h0: 0.08, p: 1.05 },
                HdCurve { d_min: 0.0, d_max: 2.64, alpha: 2.20, h0: 0.08, p: 1.05 },
                HdCurve { d_min: 0.0, d_max: 2.64, alpha: 2.20, h0: 0.08, p: 1.05 },
            ],
            dir_matrix: dir_row_sum_1(0.05, 0.025, 0.015, 0.035, 0.075, 0.04),
            dir_highlight_release: 0.0,
            dyes: slide_dyes(),
            flare: 0.0004,
            midgray_oetf: 0.465,
            neutral_tint_rgb: [1.0, 1.0, 1.0],
            view_contrast_bias: 1.0,
            view_flare: 0.00045,
            topology: StockTopology::ReversalSlide,
        },
    }
}

#[inline]
fn apply_mat3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            c00 * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            c01 * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            c02 * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

#[inline]
fn sigmoid_poly(c: [f64; 3], t: f64) -> f64 {
    let p = (c[0] * t + c[1]) * t + c[2];
    0.5 + 0.5 * p / (1.0 + p * p).sqrt()
}

#[inline]
fn sigmoid_poly_deriv(c: [f64; 3], t: f64) -> (f64, f64) {
    let p = (c[0] * t + c[1]) * t + c[2];
    let q = 1.0 + p * p;
    let inv_sqrt = 1.0 / q.sqrt();
    let r = 0.5 + 0.5 * p * inv_sqrt;
    let dr_dp = 0.5 * inv_sqrt / q;
    (r, dr_dp)
}

impl CalibratedSpectralFilm {
    pub fn build(id: SpectralFilmId) -> Self {
        let spec = stock_spec(id);
        let raw_white = cie_d65_white_xyz_raw();
        let ref_white = D65::XYZ;

        let mut sy = 0.0;
        for i in 0..SPECTRAL_BINS {
            sy += CIE_Y_BAR[i] * CIE_D65_SPD[i];
        }
        let mut d65_norm = [0.0f64; SPECTRAL_BINS];
        let mut xyz_w = [[0.0f64; SPECTRAL_BINS]; 3];
        let sx_scale = ref_white[0] / raw_white[0];
        let sz_scale = ref_white[2] / raw_white[2];
        for i in 0..SPECTRAL_BINS {
            let d = CIE_D65_SPD[i] / sy;
            d65_norm[i] = d;
            xyz_w[0][i] = CIE_X_BAR[i] * d * sx_scale;
            xyz_w[1][i] = CIE_Y_BAR[i] * d;
            xyz_w[2][i] = CIE_Z_BAR[i] * d * sz_scale;
        }

        // Normalize negative emulsion sensitivities so flat D65 R(λ) == 1 yields E = [1, 1, 1].
        let mut neg_sens_norm = [[0.0f64; SPECTRAL_BINS]; 3];
        for c in 0..3 {
            let mut acc = 0.0;
            for i in 0..SPECTRAL_BINS {
                let v = spec.neg_sens[c].eval(wavelength_nm(i));
                neg_sens_norm[c][i] = v;
                acc += v * d65_norm[i];
            }
            let inv = 1.0 / acc.max(1e-12);
            for i in 0..SPECTRAL_BINS {
                neg_sens_norm[c][i] *= inv;
            }
        }

        // Panchromatic silver-halide sensitivity curve (sum of weighted RGB bands + red tail).
        let mut mono_sens_norm = [0.0f64; SPECTRAL_BINS];
        if matches!(spec.topology, StockTopology::SilverMono { .. }) {
            let mut acc = 0.0;
            for i in 0..SPECTRAL_BINS {
                let nm = wavelength_nm(i);
                let tail = 0.06 * (-0.5 * ((nm - 662.0) / 14.0).powi(2)).exp();
                let v = spec.neg_sens[0].eval(nm)
                    + spec.neg_sens[1].eval(nm)
                    + spec.neg_sens[2].eval(nm)
                    + tail;
                mono_sens_norm[i] = v;
                acc += v * d65_norm[i];
            }
            let inv = 1.0 / acc.max(1e-12);
            for v in &mut mono_sens_norm {
                *v *= inv;
            }
        }

        let mut neg_dye_abs = [[0.0f64; SPECTRAL_BINS]; 3];
        for k in 0..3 {
            for i in 0..SPECTRAL_BINS {
                neg_dye_abs[k][i] = spec.dyes[k].eval(wavelength_nm(i));
            }
        }
        // Equivalent Neutral Density (END) normalization on viewing CMY dyes: solve [k_C, k_M, k_Y]
        // so equal dye triple [1.0, 1.0, 1.0] transmits pure neutral D65 gray at OD = 1.0 (0.10 lin)!
        let mut paper_kernel = [[0.0f64; SPECTRAL_BINS]; 3];
        let mut paper_dye_abs = [[0.0f64; SPECTRAL_BINS]; 3];
        if let StockTopology::PrintPaper {
            paper_sens,
            paper_dyes,
            enlarger_k,
            ..
        } = spec.topology
        {
            let enl = planckian_spd(enlarger_k);
            for c in 0..3 {
                let mut acc = 0.0;
                for i in 0..SPECTRAL_BINS {
                    let v = enl[i] * paper_sens[c].eval(wavelength_nm(i));
                    paper_kernel[c][i] = v;
                    acc += v;
                }
                let inv = 1.0 / acc.max(1e-12);
                for i in 0..SPECTRAL_BINS {
                    paper_kernel[c][i] *= inv;
                }
            }
            for k in 0..3 {
                for i in 0..SPECTRAL_BINS {
                    paper_dye_abs[k][i] = paper_dyes[k].eval(wavelength_nm(i));
                }
            }
            Self::normalize_end_dyes(&mut paper_dye_abs, &xyz_w);
            // Normalize negative dyes for unit exposure balance across the enlarger paper bands.
            Self::normalize_end_dyes(&mut neg_dye_abs, &paper_kernel);
        } else if matches!(spec.topology, StockTopology::ReversalSlide) {
            Self::normalize_end_dyes(&mut neg_dye_abs, &xyz_w);
        }

        let mut model = Self {
            id,
            spec,
            xyz_w,
            d65_norm,
            neg_sens_norm,
            neg_dye_abs,
            paper_kernel,
            paper_dye_abs,
            channel_cal: [1.0; 3],
            exposure_log10_shift: 0.0,
            white_xyz_scale: [1.0; 3],
            white_norm_rgb: [1.0; 3],
            mono_sens_norm,
            mono_midgray_shift: 0.0,
            mono_white_norm: 1.0,
        };
        model.calibrate();
        model
    }

    /// Equivalent Neutral Density (END) solver: scales CMY dye spectra `[k_C, k_M, k_Y]` so that
    /// `[1.0, 1.0, 1.0]` transmits exact neutral gray at `OD = 1.0` (`10%` linear in all 3 bands),
    /// eliminating shadow-maroon / highlight-cyan crossover across the entire dynamic range.
    fn normalize_end_dyes(
        dye_abs: &mut [[f64; SPECTRAL_BINS]; 3],
        obs_w: &[[f64; SPECTRAL_BINS]; 3],
    ) {
        // Detect whether `obs_w` is CIE XYZ (sum Y = 1, X ~ 0.95) vs normalized paper sensors (sum = 1).
        let is_xyz = (obs_w[0].iter().sum::<f64>() - D65::XYZ[0]).abs() < 0.02
            && (obs_w[2].iter().sum::<f64>() - D65::XYZ[2]).abs() < 0.02;
        let mut ks = [1.0f64; 3];
        for _ in 0..32 {
            let mut resp = [0.0f64; 3];
            for i in 0..SPECTRAL_BINS {
                let od = ks[0] * dye_abs[0][i] + ks[1] * dye_abs[1][i] + ks[2] * dye_abs[2][i];
                let t = 10.0f64.powf((-od).clamp(-12.0, 2.0));
                resp[0] += t * obs_w[0][i];
                resp[1] += t * obs_w[1][i];
                resp[2] += t * obs_w[2][i];
            }
            let rgb = if is_xyz {
                apply_mat3(DisplayP3::XYZ_TO_RGB, resp)
            } else {
                resp
            };
            // Target linear transmittance = 0.10 (OD = 1.0) identically across R, G, B.
            for c in 0..3 {
                let cur_od = -rgb[c].max(1e-6).log10();
                let err = 1.0 - cur_od;
                ks[c] = (ks[c] + err * 0.65).clamp(0.4, 2.2);
            }
        }
        for k in 0..3 {
            let sc = ks[k];
            for v in &mut dye_abs[k] {
                *v *= sc;
            }
        }
    }

    /// Evaluates Beer-Lambert transmittance of a CMY density triple over the 81-bin grid.
    #[inline]
    fn dye_transmittance(&self, dye_abs: &[[f64; SPECTRAL_BINS]; 3], d: [f64; 3]) -> [f64; SPECTRAL_BINS] {
        let mut t = [0.0f64; SPECTRAL_BINS];
        for i in 0..SPECTRAL_BINS {
            let od = d[0] * dye_abs[0][i] + d[1] * dye_abs[1][i] + d[2] * dye_abs[2][i];
            t[i] = 10.0f64.powf((-od).clamp(-12.0, 2.0));
        }
        t
    }

    #[inline]
    fn transmittance_to_p3_lin(&self, trans: &[f64; SPECTRAL_BINS]) -> [f64; 3] {
        let mut xyz = [0.0f64; 3];
        for i in 0..SPECTRAL_BINS {
            let t = trans[i];
            xyz[0] += t * self.xyz_w[0][i];
            xyz[1] += t * self.xyz_w[1][i];
            xyz[2] += t * self.xyz_w[2][i];
        }
        xyz[0] *= self.white_xyz_scale[0];
        xyz[1] *= self.white_xyz_scale[1];
        xyz[2] *= self.white_xyz_scale[2];
        apply_mat3(DisplayP3::XYZ_TO_RGB, xyz)
    }

    #[inline]
    fn raw_neg_densities(&self, e: [f64; 3], exp_shift: f64) -> [f64; 3] {
        let ref_log = (0.18 + self.spec.flare).log10();
        let mut dd = [0.0f64; 3];
        for c in 0..3 {
            let h = (e[c].max(0.0) + self.spec.flare).log10() - ref_log + exp_shift;
            dd[c] = self.spec.neg_hd[c].delta_d(h);
        }
        let m_dd = apply_mat3(self.spec.dir_matrix, dd);
        let d_dir = if self.spec.dir_highlight_release > 0.0 {
            let mut sum_fill = 0.0;
            for c in 0..3 {
                let span = (self.spec.neg_hd[c].d_max - self.spec.neg_hd[c].d_min).max(1e-6);
                sum_fill += (dd[c] / span).clamp(0.0, 1.0);
            }
            let avg_fill = sum_fill / 3.0;
            let t = ((avg_fill - 0.55) / 0.40).clamp(0.0, 1.0);
            let rel = (self.spec.dir_highlight_release * t * t * (3.0 - 2.0 * t)).clamp(0.0, 1.0);
            [
                (1.0 - rel) * m_dd[0] + rel * dd[0],
                (1.0 - rel) * m_dd[1] + rel * dd[1],
                (1.0 - rel) * m_dd[2] + rel * dd[2],
            ]
        } else {
            m_dd
        };
        [
            (self.spec.neg_hd[0].d_min + d_dir[0]).max(0.0),
            (self.spec.neg_hd[1].d_min + d_dir[1]).max(0.0),
            (self.spec.neg_hd[2].d_min + d_dir[2]).max(0.0),
        ]
    }

    #[inline]
    fn eval_paper_exposure(&self, t_neg: &[f64; SPECTRAL_BINS]) -> [f64; 3] {
        let mut ep = [0.0f64; 3];
        for c in 0..3 {
            let mut acc = 0.0;
            for i in 0..SPECTRAL_BINS {
                acc += t_neg[i] * self.paper_kernel[c][i];
            }
            ep[c] = acc.max(1e-12);
        }
        ep
    }

    #[inline]
    fn eval_color_transmittance(&self, e: [f64; 3], exp_shift: f64, ch_cal: [f64; 3]) -> [f64; SPECTRAL_BINS] {
        let d_neg = self.raw_neg_densities(e, exp_shift);
        match self.spec.topology {
            StockTopology::PrintPaper { paper_hd, paper_dir, .. } => {
                let t_neg = self.dye_transmittance(&self.neg_dye_abs, d_neg);
                let ep = self.eval_paper_exposure(&t_neg);
                // Calibrate negative->paper printing so neutral 18% gray lands symmetrically at `h = 0`.
                let mut dd_p = [0.0f64; 3];
                for c in 0..3 {
                    // Bright scene -> dense negative -> low t_neg -> low paper exposure ep ->
                    // low h_p = +log10(ep * ch_cal) -> low print dye density -> bright paper white!
                    let h_p = (ep[c] * ch_cal[c]).max(1e-12).log10();
                    dd_p[c] = paper_hd[c].delta_d(h_p);
                }
                let dp_dir = apply_mat3(paper_dir, dd_p);
                let d_print = [
                    (paper_hd[0].d_min + dp_dir[0]).max(0.0),
                    (paper_hd[1].d_min + dp_dir[1]).max(0.0),
                    (paper_hd[2].d_min + dp_dir[2]).max(0.0),
                ];
                self.dye_transmittance(&self.paper_dye_abs, d_print)
            }
            StockTopology::ReversalSlide => {
                let d_slide = [
                    (self.spec.neg_hd[0].d_max - d_neg[0]).max(0.0),
                    (self.spec.neg_hd[1].d_max - d_neg[1]).max(0.0),
                    (self.spec.neg_hd[2].d_max - d_neg[2]).max(0.0),
                ];
                self.dye_transmittance(&self.neg_dye_abs, d_slide)
            }
            StockTopology::SilverMono { .. } => [1.0; SPECTRAL_BINS],
        }
    }

    fn calibrate(&mut self) {
        if let StockTopology::SilverMono { paper_hd } = self.spec.topology {
            let ref_log = (0.18 + self.spec.flare).log10();
            let eval_mono_lin = |e: f64, shift: f64, white_norm: f64| -> f64 {
                let h = (e.max(0.0) + self.spec.flare).log10() - ref_log + shift;
                let d_neg = self.spec.neg_hd[0].delta_d(h);
                let t_neg = 10.0f64.powf(-d_neg);
                let d_p = paper_hd.delta_d(t_neg.max(1e-12).log10() + 1.15);
                let raw_r = 10.0f64.powf(-d_p);
                (raw_r / white_norm + self.spec.view_flare).clamp(0.0, 1.0)
            };
            // Find white ceiling at very bright exposure (`E = 256.0`) so highlights roll smoothly -> ~0.996.
            let raw_hi = {
                let h = (256.0 + self.spec.flare).log10() - ref_log;
                let d_neg = self.spec.neg_hd[0].delta_d(h);
                let t_neg = 10.0f64.powf(-d_neg);
                let d_p = paper_hd.delta_d(t_neg.max(1e-12).log10() + 1.15);
                10.0f64.powf(-d_p)
            };
            self.mono_white_norm = raw_hi.max(1e-6);

            let target_lin = {
                let u = self.spec.midgray_oetf;
                ((u + 0.055) / 1.055).powf(2.4)
            };
            // Binary search exposure shift so E = 0.18 hits exact target OETF.
            let mut lo = -1.2f64;
            let mut hi = 1.2f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                let v = eval_mono_lin(0.18, mid, self.mono_white_norm);
                if v < target_lin {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            self.mono_midgray_shift = 0.5 * (lo + hi);
            let check_y = srgb_oetf_pos_f64(eval_mono_lin(0.18, self.mono_midgray_shift, self.mono_white_norm));
            debug_assert!(
                (check_y - self.spec.midgray_oetf).abs() < 0.015,
                "SilverMono midgray calibration did not converge: {check_y} vs {}",
                self.spec.midgray_oetf
            );
            return;
        }

        // First solve `white_norm_rgb` using maximum exposure (`E = 256`) so highlights approach 1.0 cleanly.
        let target_lin_mid = ((self.spec.midgray_oetf + 0.055) / 1.055).powf(2.4);

        if let StockTopology::PrintPaper { paper_hd, .. } = self.spec.topology {
            // Solve dichroic filtration `ch_cal` iteratively so neutral 18% gray lands symmetrically
            // on the print paper curve at exact target neutral density `d_tgt`, while `E = 256` maps to paper white!
            let mut d_tgt_lin = target_lin_mid;
            let d_target_od = (-d_tgt_lin.max(1e-4).log10()).clamp(0.1, 1.8);
            // Invert each paper channel's H&D curve to get target `h_p0`.
            let mut h_p_tgt = [0.0f64; 3];
            for c in 0..3 {
                let mut lo = -2.0f64;
                let mut hi = 2.0f64;
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if paper_hd[c].delta_d(mid) < d_target_od {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                h_p_tgt[c] = 0.5 * (lo + hi);
            }
            let d_neg_mid = self.raw_neg_densities([0.18; 3], 0.0);
            let t_neg_mid = self.dye_transmittance(&self.neg_dye_abs, d_neg_mid);
            let ep_mid = self.eval_paper_exposure(&t_neg_mid);
            for c in 0..3 {
                self.channel_cal[c] = 10.0f64.powf(h_p_tgt[c]) / ep_mid[c].max(1e-12);
            }
            // Refine `exposure_log10_shift` + `white_norm_rgb` together (4 fixed-point passes).
            for _ in 0..4 {
                let t_hi = self.eval_color_transmittance([256.0; 3], self.exposure_log10_shift, self.channel_cal);
                let rgb_hi = self.transmittance_to_p3_lin(&t_hi);
                self.white_norm_rgb = [
                    rgb_hi[0].max(1e-6),
                    rgb_hi[1].max(1e-6),
                    rgb_hi[2].max(1e-6),
                ];
                let t_mid = self.eval_color_transmittance([0.18; 3], self.exposure_log10_shift, self.channel_cal);
                let rgb_mid_raw = self.transmittance_to_p3_lin(&t_mid);
                let rgb_mid = [
                    (rgb_mid_raw[0] / self.white_norm_rgb[0]) * self.spec.neutral_tint_rgb[0],
                    (rgb_mid_raw[1] / self.white_norm_rgb[1]) * self.spec.neutral_tint_rgb[1],
                    (rgb_mid_raw[2] / self.white_norm_rgb[2]) * self.spec.neutral_tint_rgb[2],
                ];
                let y_mid = rgb_mid[0] * DisplayP3::LUMA_WEIGHTS_F64[0]
                    + rgb_mid[1] * DisplayP3::LUMA_WEIGHTS_F64[1]
                    + rgb_mid[2] * DisplayP3::LUMA_WEIGHTS_F64[2];
                // Adjust global printing density target via binary search on `d_tgt_lin`.
                let scale_fix = (target_lin_mid / y_mid.max(1e-6)).clamp(0.4, 2.5);
                d_tgt_lin = (d_tgt_lin * scale_fix).clamp(0.05, 0.55);
                let d_od = -d_tgt_lin.log10();
                for c in 0..3 {
                    let mut lo = -2.0f64;
                    let mut hi = 2.0f64;
                    for _ in 0..48 {
                        let mid = 0.5 * (lo + hi);
                        if paper_hd[c].delta_d(mid) < d_od {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    h_p_tgt[c] = 0.5 * (lo + hi);
                    self.channel_cal[c] = 10.0f64.powf(h_p_tgt[c]) / ep_mid[c].max(1e-12);
                }
            }
            // Final neutral lock so flat 18% gray hits exact `midgray_oetf * neutral_tint_rgb`!
            let t_mid = self.eval_color_transmittance([0.18; 3], 0.0, self.channel_cal);
            let rgb_mid_raw = self.transmittance_to_p3_lin(&t_mid);
            let t_hi = self.eval_color_transmittance([256.0; 3], 0.0, self.channel_cal);
            let rgb_hi = self.transmittance_to_p3_lin(&t_hi);
            self.white_norm_rgb = [
                rgb_hi[0].max(1e-6),
                rgb_hi[1].max(1e-6),
                rgb_hi[2].max(1e-6),
            ];
            let mut y_m = 0.0;
            for c in 0..3 {
                y_m += (rgb_mid_raw[c] / self.white_norm_rgb[c])
                    * self.spec.neutral_tint_rgb[c]
                    * DisplayP3::LUMA_WEIGHTS_F64[c];
            }
            // Fine-tune neutral balance ratios inside `channel_cal` around `rgb_mid` so secondary dye
            // cross-absorption never leaves an unintended green/magenta neutral cast!
            for _ in 0..6 {
                let tm = self.eval_color_transmittance([0.18; 3], 0.0, self.channel_cal);
                let rm = self.transmittance_to_p3_lin(&tm);
                let nrm = [
                    rm[0] / self.white_norm_rgb[0],
                    rm[1] / self.white_norm_rgb[1],
                    rm[2] / self.white_norm_rgb[2],
                ];
                let avg = (nrm[0] + nrm[1] + nrm[2]) / 3.0;
                for c in 0..3 {
                    let ratio = (nrm[c] / avg.max(1e-6)).clamp(0.7, 1.4);
                    // Higher channel_cal -> higher paper exposure -> denser dye -> lower reflectance.
                    self.channel_cal[c] *= ratio.powf(0.45);
                }
                let th = self.eval_color_transmittance([256.0; 3], 0.0, self.channel_cal);
                let rh = self.transmittance_to_p3_lin(&th);
                self.white_norm_rgb = [rh[0].max(1e-6), rh[1].max(1e-6), rh[2].max(1e-6)];
            }
            let _ = y_m;
            // Final binary search on `exposure_log10_shift` to lock exact 18% gray luminance.
            let mut lo = -0.8f64;
            let mut hi = 0.8f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                let tm = self.eval_color_transmittance([0.18; 3], mid, self.channel_cal);
                let rm = self.transmittance_to_p3_lin(&tm);
                let mut y = 0.0;
                for c in 0..3 {
                    y += ((rm[c] / self.white_norm_rgb[c]) * self.spec.neutral_tint_rgb[c] + self.spec.view_flare)
                        * DisplayP3::LUMA_WEIGHTS_F64[c];
                }
                if y < target_lin_mid {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            self.exposure_log10_shift = 0.5 * (lo + hi);
            let th = self.eval_color_transmittance([256.0; 3], self.exposure_log10_shift, self.channel_cal);
            let rh = self.transmittance_to_p3_lin(&th);
            self.white_norm_rgb = [rh[0].max(1e-6), rh[1].max(1e-6), rh[2].max(1e-6)];
        } else {
            // Reversal slide: solve exposure shift so neutral 18% gray hits `target_lin_mid`,
            // and normalize viewing lightbox to slide base transmittance at `E = 256`.
            let th = self.eval_color_transmittance([256.0; 3], 0.0, [1.0; 3]);
            let rh = self.transmittance_to_p3_lin(&th);
            self.white_norm_rgb = [rh[0].max(1e-6), rh[1].max(1e-6), rh[2].max(1e-6)];
            let mut lo = -1.2f64;
            let mut hi = 1.2f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                let tm = self.eval_color_transmittance([0.18; 3], mid, [1.0; 3]);
                let rm = self.transmittance_to_p3_lin(&tm);
                let mut y = 0.0;
                for c in 0..3 {
                    y += ((rm[c] / self.white_norm_rgb[c]) + self.spec.view_flare)
                        * DisplayP3::LUMA_WEIGHTS_F64[c];
                }
                if y < target_lin_mid {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            self.exposure_log10_shift = 0.5 * (lo + hi);
            let th2 = self.eval_color_transmittance([256.0; 3], self.exposure_log10_shift, [1.0; 3]);
            let rh2 = self.transmittance_to_p3_lin(&th2);
            self.white_norm_rgb = [rh2[0].max(1e-6), rh2[1].max(1e-6), rh2[2].max(1e-6)];
            // Lock neutral gray balance identically against minor secondary dye crosstalk.
            let tm = self.eval_color_transmittance([0.18; 3], self.exposure_log10_shift, [1.0; 3]);
            let rm = self.transmittance_to_p3_lin(&tm);
            let avg = (rm[0] / self.white_norm_rgb[0]
                + rm[1] / self.white_norm_rgb[1]
                + rm[2] / self.white_norm_rgb[2])
                / 3.0;
            for c in 0..3 {
                let mid_n = (rm[c] / self.white_norm_rgb[c]).max(1e-6);
                self.white_norm_rgb[c] *= mid_n / avg.max(1e-6);
            }
        }
    }

    /// HDR-safe smooth spectral upsampling from linear `Rec.2020` RGB into physical reflectance
    /// multiplied by `scale` (`R(λ) * scale`), matching CIE XYZ smoothly without negative lobes.
    pub fn upsample_rec2020_to_scaled_reflectance(&self, rec2020_lin: [f64; 3]) -> [f64; SPECTRAL_BINS] {
        let r = rec2020_lin[0].max(0.0);
        let g = rec2020_lin[1].max(0.0);
        let b = rec2020_lin[2].max(0.0);
        let scale = r.max(g).max(b);
        if scale <= 1e-9 || !scale.is_finite() {
            return [0.0; SPECTRAL_BINS];
        }
        let mut u = [r / scale, g / scale, b / scale];
        let min_u = u[0].min(u[1]).min(u[2]);
        let sat = 1.0 - min_u;
        if sat < 1e-7 {
            return [scale; SPECTRAL_BINS];
        }
        // Smooth C1 boundary pull ONLY near the extreme Rec.2020 primary edges (sat > 0.85)
        // so Jakob-Hanika sigmoid coefficients stay well-conditioned everywhere (0% effect in sRGB/P3).
        if sat > 0.85 {
            let lw = Rec2020::LUMA_WEIGHTS_F64;
            let y = lw[0] * u[0] + lw[1] * u[1] + lw[2] * u[2];
            let t = ((sat - 0.85) / 0.15).clamp(0.0, 1.0);
            let pull = 0.14 * t * t;
            for ch in &mut u {
                *ch = *ch + (y - *ch) * pull;
            }
        }
        // Scale target inside (0, 0.96] so flat 1.0 remains exact & bright primaries stay strictly inside (0, 1).
        const FIT_SCALE: f64 = 0.96;
        let u_fit = [u[0] * FIT_SCALE, u[1] * FIT_SCALE, u[2] * FIT_SCALE];
        let xyz_tgt = apply_mat3(Rec2020::RGB_TO_XYZ, u_fit);
        let eff_scale = scale / FIT_SCALE;

        // Initial guess from mean gray value `y`.
        let y_init = xyz_tgt[1].clamp(0.005, 0.995);
        let p_init = (2.0 * y_init - 1.0) / (1.0 - (2.0 * y_init - 1.0).powi(2)).max(1e-6).sqrt();
        let mut c = [0.0, 0.0, p_init.clamp(-12.0, 12.0)];
        let mut lambda_lm = 1e-4;

        let eval_xyz_and_jac = |c_in: [f64; 3]| -> ([f64; 3], [[f64; 3]; 3]) {
            let mut xyz = [0.0f64; 3];
            let mut jac = [[0.0f64; 3]; 3];
            for i in 0..SPECTRAL_BINS {
                let t = (wavelength_nm(i) - 580.0) * (1.0 / 200.0);
                let (rv, dr_dp) = sigmoid_poly_deriv(c_in, t);
                let b0 = t * t * dr_dp;
                let b1 = t * dr_dp;
                let b2 = dr_dp;
                for m in 0..3 {
                    let w = self.xyz_w[m][i];
                    xyz[m] += rv * w;
                    jac[m][0] += w * b0;
                    jac[m][1] += w * b1;
                    jac[m][2] += w * b2;
                }
            }
            (xyz, jac)
        };

        for _ in 0..48 {
            let (xyz, jac) = eval_xyz_and_jac(c);
            let res = [xyz_tgt[0] - xyz[0], xyz_tgt[1] - xyz[1], xyz_tgt[2] - xyz[2]];
            let err = res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
            const REG: f64 = 1e-5;
            let obj = err + REG * (c[0] * c[0] + c[1] * c[1]);
            if err < 1e-12 {
                break;
            }
            // Normal equations `(J^T J + λ diag(J^T J)) δ = J^T r` with matching Tikhonov objective.
            let mut jtj = [[0.0f64; 3]; 3];
            let mut jtr = [0.0f64; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let mut s = 0.0;
                    for m in 0..3 {
                        s += jac[m][a] * jac[m][b];
                    }
                    let damp = if a == b { lambda_lm * s.max(1e-4) + if a < 2 { REG } else { 0.0 } } else { 0.0 };
                    jtj[a][b] = s + damp;
                }
                let mut g_v = 0.0;
                for m in 0..3 {
                    g_v += jac[m][a] * res[m];
                }
                jtr[a] = g_v - if a < 2 { REG * c[a] } else { 0.0 };
            }
            let Some(inv_jtj) = inv3(jtj) else {
                lambda_lm *= 10.0;
                continue;
            };
            let delta = apply_mat3(inv_jtj, jtr);
            let cand = [
                (c[0] + delta[0]).clamp(-30.0, 30.0),
                (c[1] + delta[1]).clamp(-30.0, 30.0),
                (c[2] + delta[2]).clamp(-30.0, 30.0),
            ];
            let mut c_xyz = [0.0f64; 3];
            for i in 0..SPECTRAL_BINS {
                let t = (wavelength_nm(i) - 580.0) * (1.0 / 200.0);
                let rv = sigmoid_poly(cand, t);
                c_xyz[0] += rv * self.xyz_w[0][i];
                c_xyz[1] += rv * self.xyz_w[1][i];
                c_xyz[2] += rv * self.xyz_w[2][i];
            }
            let c_err = (xyz_tgt[0] - c_xyz[0]).powi(2)
                + (xyz_tgt[1] - c_xyz[1]).powi(2)
                + (xyz_tgt[2] - c_xyz[2]).powi(2);
            let c_obj = c_err + REG * (cand[0] * cand[0] + cand[1] * cand[1]);
            if c_obj < obj {
                c = cand;
                lambda_lm = (lambda_lm * 0.3).max(1e-8);
            } else {
                lambda_lm = (lambda_lm * 5.0).min(1e4);
            }
        }

        let mut refl = [0.0f64; SPECTRAL_BINS];
        for i in 0..SPECTRAL_BINS {
            let t = (wavelength_nm(i) - 580.0) * (1.0 / 200.0);
            refl[i] = sigmoid_poly(c, t) * eff_scale;
        }
        refl
    }

    /// Evaluates the physical spectral film stock on a scene-linear `Rec.2020` RGB input,
    /// returning display-referred `Display P3` OETF RGB in `[0, 1]^3`.
    pub fn develop_rec2020_linear(&self, rec2020_lin: [f64; 3]) -> [f64; 3] {
        let refl = self.upsample_rec2020_to_scaled_reflectance(rec2020_lin);
        if let StockTopology::SilverMono { paper_hd } = self.spec.topology {
            let mut e_mono = 0.0;
            for i in 0..SPECTRAL_BINS {
                e_mono += refl[i] * self.d65_norm[i] * self.mono_sens_norm[i];
            }
            let ref_log = (0.18 + self.spec.flare).log10();
            let h = (e_mono.max(0.0) + self.spec.flare).log10() - ref_log + self.mono_midgray_shift;
            let d_neg = self.spec.neg_hd[0].delta_d(h);
            let t_neg = 10.0f64.powf(-d_neg);
            let d_p = paper_hd.delta_d(t_neg.max(1e-12).log10() + 1.15);
            let lin = (10.0f64.powf(-d_p) / self.mono_white_norm + self.spec.view_flare).clamp(0.0, 1.0);
            let u = srgb_oetf_pos_f64(lin).clamp(0.0, 1.0);
            return [u, u, u];
        }

        let mut e = [0.0f64; 3];
        for c in 0..3 {
            let mut acc = 0.0;
            for i in 0..SPECTRAL_BINS {
                acc += refl[i] * self.d65_norm[i] * self.neg_sens_norm[c][i];
            }
            e[c] = acc.max(0.0);
        }
        let trans = self.eval_color_transmittance(e, self.exposure_log10_shift, self.channel_cal);
        let raw_p3 = self.transmittance_to_p3_lin(&trans);
        // Keep negative out-of-P3 values unclamped before C1 asymptotic gamut compression + projection
        // so vivid Rec.2020 cyans never flat-clip at 0.0 and jump across the gamut boundary.
        let lin_p3 = [
            (raw_p3[0] / self.white_norm_rgb[0]) * self.spec.neutral_tint_rgb[0],
            (raw_p3[1] / self.white_norm_rgb[1]) * self.spec.neutral_tint_rgb[1],
            (raw_p3[2] / self.white_norm_rgb[2]) * self.spec.neutral_tint_rgb[2],
        ];
        let mut p3_f32 = [lin_p3[0] as f32, lin_p3[1] as f32, lin_p3[2] as f32];
        if (self.spec.view_contrast_bias - 1.0).abs() > 1e-6 {
            for ch in &mut p3_f32 {
                if *ch > 0.0 {
                    *ch = ch.powf(self.spec.view_contrast_bias as f32);
                }
            }
        }
        let compressed = cam_colorimetry::compress_gamut_linear(p3_f32);
        let proj = project_to_gamut_const_luma_space(compressed, 1.0, GamutSpace::DisplayP3);
        let fl = self.spec.view_flare as f64;
        [
            srgb_oetf_pos_f64((proj[0] as f64 + fl).clamp(0.0, 1.0)).clamp(0.0, 1.0),
            srgb_oetf_pos_f64((proj[1] as f64 + fl).clamp(0.0, 1.0)).clamp(0.0, 1.0),
            srgb_oetf_pos_f64((proj[2] as f64 + fl).clamp(0.0, 1.0)).clamp(0.0, 1.0),
        ]
    }

    /// Evaluates the physical spectral film stock directly on linear `Display P3` RGB.
    pub fn develop_p3_linear(&self, p3_lin: [f64; 3]) -> [f64; 3] {
        let rec = apply_mat3(cam_colorimetry::DISPLAY_P3_TO_REC2020_F64, p3_lin);
        self.develop_rec2020_linear(rec)
    }

    /// Bakes this calibrated spectral film model into an exact `size^3` (`33^3`, clamped `2..=65`) `AppleLog`
    /// scene-referred `Display P3` `Lut3D` (`# rawstock_scene_log: apple_log`).
    pub fn bake_apple_log_lut(&self, size: usize) -> Lut3D {
        let size = size.clamp(2, 65);
        let d_min = SPECTRAL_APPLE_LOG_MIN as f64;
        let d_max = SPECTRAL_APPLE_LOG_MAX as f64;
        let denom = (size - 1) as f64;
        let coords: Vec<(usize, usize, usize)> = (0..size)
            .flat_map(|b| (0..size).flat_map(move |g| (0..size).map(move |r| (r, g, b))))
            .collect();
        let is_mono = matches!(self.spec.topology, StockTopology::SilverMono { .. });

        let data: Vec<[f32; 3]> = coords
            .into_par_iter()
            .map(|(r, g, b)| {
                let ur = d_min + (r as f64 / denom) * (d_max - d_min);
                let ug = d_min + (g as f64 / denom) * (d_max - d_min);
                let ub = d_min + (b as f64 / denom) * (d_max - d_min);
                let lin = [
                    apple_log_decode_f64(ur),
                    apple_log_decode_f64(ug),
                    apple_log_decode_f64(ub),
                ];
                let out = self.develop_rec2020_linear(lin);
                if is_mono {
                    let y = (out[0] as f32).clamp(0.0, 1.0);
                    [y, y, y]
                } else {
                    [
                        (out[0] as f32).clamp(0.0, 1.0),
                        (out[1] as f32).clamp(0.0, 1.0),
                        (out[2] as f32).clamp(0.0, 1.0),
                    ]
                }
            })
            .collect();

        let (film_halation, film_grain) = self.id.film_fx();
        let cube_text = serialize_apple_log_cube(
            self.id.title(),
            self.id.description(),
            size,
            SPECTRAL_APPLE_LOG_MIN,
            SPECTRAL_APPLE_LOG_MAX,
            (film_halation, film_grain),
            &data,
        );
        let mut hasher = Sha256::new();
        hasher.update(cube_text.as_bytes());
        let sha256 = format!("{:x}", hasher.finalize());

        Lut3D {
            title: self.id.title().to_string(),
            size,
            domain_min: [SPECTRAL_APPLE_LOG_MIN; 3],
            domain_max: [SPECTRAL_APPLE_LOG_MAX; 3],
            detected_space: Some(OutputColorSpace::DisplayP3),
            detected_log_space: Some(LogSpace::AppleLog),
            shaper_1d: None,
            data,
            sha256,
            preserve_curve: true,
            anchor_midgray: false,
            film_halation,
            film_grain,
        }
    }

    pub fn serialize_cube(&self, lut: &Lut3D) -> String {
        serialize_apple_log_cube(
            self.id.title(),
            self.id.description(),
            lut.size,
            lut.domain_min[0],
            lut.domain_max[0],
            self.id.film_fx(),
            &lut.data,
        )
    }

    /// Encodes a linear `Rec.2020` value via `cam-colorimetry` `AppleLog` helper.
    #[inline]
    pub fn apple_log_encode_rgb(rec2020_lin: [f64; 3]) -> [f32; 3] {
        [
            apple_log_encode_f64(rec2020_lin[0]) as f32,
            apple_log_encode_f64(rec2020_lin[1]) as f32,
            apple_log_encode_f64(rec2020_lin[2]) as f32,
        ]
    }
}

fn serialize_apple_log_cube(
    title: &str,
    description: &str,
    size: usize,
    dom_min: f32,
    dom_max: f32,
    film_fx: (f32, f32),
    data: &[[f32; 3]],
) -> String {
    let mut s = String::with_capacity(data.len() * 28 + 512);
    s.push_str("# DisplayP3\n");
    s.push_str("# rawstock_no_bias\n");
    s.push_str("# rawstock_scene_log: apple_log\n");
    if film_fx.0 > 0.0 || film_fx.1 > 0.0 {
        s.push_str(&format!(
            "# rawstock_film_fx: halation={:.2} grain={:.2}\n",
            film_fx.0, film_fx.1
        ));
    }
    s.push_str(&format!("# Clean-room physical spectral film model (Apache-2.0 OR MIT): {description}\n"));
    s.push_str(&format!("TITLE \"{title}\"\n"));
    s.push_str(&format!("LUT_3D_SIZE {size}\n"));
    s.push_str(&format!("DOMAIN_MIN {dom_min:.6} {dom_min:.6} {dom_min:.6}\n"));
    s.push_str(&format!("DOMAIN_MAX {dom_max:.6} {dom_max:.6} {dom_max:.6}\n"));
    for &[r, g, b] in data {
        s.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_tetrahedral;
    use cam_colorimetry::{delta_e_2000, linear_rgb_to_lab, srgb_oetf_to_linear};

    #[test]
    fn cie_1931_d65_whitepoint_matches_standard() {
        let w = cie_d65_white_xyz_raw();
        let ref_d65 = D65::XYZ;
        assert!((w[0] - ref_d65[0]).abs() < 2e-4, "D65 X mismatch: {w:?} vs {ref_d65:?}");
        assert!((w[1] - 1.0).abs() < 1e-12);
        assert!((w[2] - ref_d65[2]).abs() < 3e-4, "D65 Z mismatch: {w:?} vs {ref_d65:?}");
    }

    #[test]
    fn spectral_upsampling_preserves_neutrals_and_p3_accuracy() {
        let film = CalibratedSpectralFilm::build(SpectralFilmId::DaylightPrint);
        for &g in &[0.02, 0.18, 1.0, 4.5] {
            let r = film.upsample_rec2020_to_scaled_reflectance([g, g, g]);
            for &v in &r {
                assert!((v - g).abs() < 1e-12, "neutral upsampling drift at {g}: {v}");
            }
        }
        // Check roundtrip CIE XYZ across Display P3 primaries & skin/foliage midtones.
        let samples = [
            [0.8, 0.15, 0.12],
            [0.18, 0.55, 0.14],
            [0.10, 0.25, 0.78],
            [0.52, 0.34, 0.24],
            [0.92, 0.86, 0.20],
            [2.4, 0.8, 0.4],
        ];
        for p3 in samples {
            let rec = apply_mat3(cam_colorimetry::DISPLAY_P3_TO_REC2020_F64, p3);
            let refl = film.upsample_rec2020_to_scaled_reflectance(rec);
            let mut xyz_out = [0.0f64; 3];
            for i in 0..SPECTRAL_BINS {
                for m in 0..3 {
                    xyz_out[m] += refl[i] * film.xyz_w[m][i];
                }
            }
            let xyz_ref = apply_mat3(Rec2020::RGB_TO_XYZ, rec);
            let max_e = (xyz_out[0] - xyz_ref[0])
                .abs()
                .max((xyz_out[1] - xyz_ref[1]).abs())
                .max((xyz_out[2] - xyz_ref[2]).abs());
            let scale = rec[0].max(rec[1]).max(rec[2]);
            // Under Tikhonov pigment smoothness prior (REG=1e-5, |c|<=30), neutral grays stay exact (<1e-12)
            // and saturated Display P3 primaries stay smoothly bounded (< 5% relative XYZ, zero laser spikes).
            assert!(
                max_e / scale < 0.05,
                "spectral upsample XYZ err {max_e} (scale={scale}) for p3={p3:?}"
            );
        }
    }

    #[test]
    fn all_fourteen_stocks_pass_sensitometry_smoothness_and_lut_fidelity() {
        let lw = DisplayP3::LUMA_WEIGHTS_F32;
        for id in SpectralFilmId::ALL {
            let film = CalibratedSpectralFilm::build(id);
            let lut = film.bake_apple_log_lut(33);
            assert_eq!(lut.detected_log_space, Some(LogSpace::AppleLog));
            assert!(lut.preserve_curve && !lut.anchor_midgray);
            assert_eq!(lut.midgray_oetf_bias_g(), 1.0);

            if matches!(id, SpectralFilmId::SilverPan | SpectralFilmId::DeepSilverMono) {
                assert!(lut.is_strictly_achromatic(), "{id:?} must be strictly achromatic");
                assert!(
                    lut.max_adjacent_luma_step() < 0.45,
                    "{id:?} max step {} >= 0.45",
                    lut.max_adjacent_luma_step()
                );
            }

            // 1. Neutral ramp monotonicity + 18% midgray + shadow floor + +5.8 EV ceiling.
            let mut prev_y = -1.0f32;
            for step in 0..=80 {
                let ev = -6.0 + (step as f64) * 0.15;
                let lin = 0.18 * 2.0f64.powf(ev);
                let out = film.develop_rec2020_linear([lin, lin, lin]);
                let y = lw[0] * out[0] as f32 + lw[1] * out[1] as f32 + lw[2] * out[2] as f32;
                assert!(y + 1e-4 >= prev_y, "{id:?} neutral inversion at EV={ev:.2}: {prev_y}->{y}");
                prev_y = y;
            }
            let mid = film.develop_rec2020_linear([0.18, 0.18, 0.18]);
            let mid_y = lw[0] * mid[0] as f32 + lw[1] * mid[1] as f32 + lw[2] * mid[2] as f32;
            assert!(
                (0.43..=0.51).contains(&mid_y),
                "{id:?} midgray OETF {mid_y:.4} outside [0.43, 0.51]"
            );
            let sh = film.develop_rec2020_linear([0.005, 0.005, 0.005]);
            let sh_y = lw[0] * sh[0] as f32 + lw[1] * sh[1] as f32 + lw[2] * sh[2] as f32;
            assert!(sh_y >= 0.045, "{id:?} shadow floor crushed at 0.005 linear: {sh_y:.4}");
            let hi = film.develop_rec2020_linear([10.0, 10.0, 10.0]);
            let hi_y = lw[0] * hi[0] as f32 + lw[1] * hi[1] as f32 + lw[2] * hi[2] as f32;
            assert!(hi_y >= 0.96 && hi_y <= 0.999, "{id:?} +5.8 EV ceiling={hi_y:.4}");

            // 2. Smoothness & interior Laplacian guard on 33^3 table.
            let s = lut.size;
            let mut max_step = 0.0f32;
            let mut max_lap = 0.0f32;
            for b in 0..s {
                for g in 0..s {
                    for r in 0..s {
                        let c = lut.data[(b * s + g) * s + r];
                        if r + 1 < s {
                            let c2 = lut.data[(b * s + g) * s + r + 1];
                            max_step = max_step.max((c2[0] - c[0]).abs().max((c2[1] - c[1]).abs()).max((c2[2] - c[2]).abs()));
                        }
                        if g + 1 < s {
                            let c2 = lut.data[(b * s + g + 1) * s + r];
                            max_step = max_step.max((c2[0] - c[0]).abs().max((c2[1] - c[1]).abs()).max((c2[2] - c[2]).abs()));
                        }
                        if b + 1 < s {
                            let c2 = lut.data[((b + 1) * s + g) * s + r];
                            max_step = max_step.max((c2[0] - c[0]).abs().max((c2[1] - c[1]).abs()).max((c2[2] - c[2]).abs()));
                        }
                        if r > 0 && r + 1 < s && g > 0 && g + 1 < s && b > 0 && b + 1 < s {
                            let nbrs = [
                                lut.data[(b * s + g) * s + r - 1],
                                lut.data[(b * s + g) * s + r + 1],
                                lut.data[(b * s + g - 1) * s + r],
                                lut.data[(b * s + g + 1) * s + r],
                                lut.data[((b - 1) * s + g) * s + r],
                                lut.data[((b + 1) * s + g) * s + r],
                            ];
                            for k in 0..3 {
                                let avg = nbrs.iter().map(|q| q[k]).sum::<f32>() / 6.0;
                                max_lap = max_lap.max((c[k] - avg).abs());
                            }
                        }
                    }
                }
            }
            assert!(max_step <= 0.44, "{id:?} max_step={max_step:.4} > 0.44");
            assert!(max_lap <= 0.12, "{id:?} max_lap={max_lap:.4} > 0.12");

            // 3. Direct spectral vs 33^3 AppleLog tetrahedral interpolation ΔE2000 fidelity.
            let test_p3 = [
                [0.18, 0.18, 0.18],
                [0.52, 0.30, 0.21],
                [0.16, 0.45, 0.13],
                [0.10, 0.24, 0.72],
                [0.75, 0.12, 0.10],
                [0.90, 0.78, 0.18],
                [1.8, 0.65, 0.35],
                [0.04, 0.08, 0.06],
            ];
            let mut max_de = 0.0f64;
            for p3 in test_p3 {
                let rec = apply_mat3(cam_colorimetry::DISPLAY_P3_TO_REC2020_F64, p3);
                let ref_oetf = film.develop_rec2020_linear(rec);
                let lut_in = CalibratedSpectralFilm::apple_log_encode_rgb(rec);
                let lut_oetf = sample_tetrahedral(&lut, lut_in);
                let lab_ref = linear_rgb_to_lab(
                    [
                        srgb_oetf_to_linear(ref_oetf[0] as f32) as f64,
                        srgb_oetf_to_linear(ref_oetf[1] as f32) as f64,
                        srgb_oetf_to_linear(ref_oetf[2] as f32) as f64,
                    ],
                    GamutSpace::DisplayP3,
                );
                let lab_lut = linear_rgb_to_lab(
                    [
                        srgb_oetf_to_linear(lut_oetf[0]) as f64,
                        srgb_oetf_to_linear(lut_oetf[1]) as f64,
                        srgb_oetf_to_linear(lut_oetf[2]) as f64,
                    ],
                    GamutSpace::DisplayP3,
                );
                let de = delta_e_2000(lab_ref, lab_lut) as f64;
                if de > max_de {
                    max_de = de;
                }
            }
            assert!(max_de < 0.75, "{id:?} max 33^3 tetra ΔE2000={max_de:.4}");
        }
    }

    #[test]
    fn portrait_series_and_studio_color_800_ordering_and_differentiation() {
        let lw = DisplayP3::LUMA_WEIGHTS_F32;
        let luma = |o: [f64; 3]| lw[0] * o[0] as f32 + lw[1] * o[1] as f32 + lw[2] * o[2] as f32;
        let p160 = CalibratedSpectralFilm::build(SpectralFilmId::Portrait160);
        let p400 = CalibratedSpectralFilm::build(SpectralFilmId::Portrait400);
        let p800 = CalibratedSpectralFilm::build(SpectralFilmId::Portrait800);
        let st800 = CalibratedSpectralFilm::build(SpectralFilmId::StudioColor800);

        let sh160 = luma(p160.develop_rec2020_linear([0.005; 3]));
        let sh400 = luma(p400.develop_rec2020_linear([0.005; 3]));
        let sh800 = luma(p800.develop_rec2020_linear([0.005; 3]));
        let shst = luma(st800.develop_rec2020_linear([0.005; 3]));
        assert!(
            sh160 > sh400 && sh400 > sh800 && sh800 > shst,
            "expected shadow floor progression P160({sh160:.4}) > P400({sh400:.4}) > P800({sh800:.4}) > St800({shst:.4})"
        );

        for film in [&p160, &p400, &p800, &st800] {
            let y3 = luma(film.develop_rec2020_linear([0.18 * 8.0; 3]));
            let y55 = luma(film.develop_rec2020_linear([0.18 * 2.0f64.powf(5.5); 3]));
            let hi_slope = y55 - y3;
            assert!(
                hi_slope >= 0.035,
                "{:?} highlight headroom slope too flat: {hi_slope:.4}",
                film.id
            );
            // Warm skin patch hue stability across +0..+3 EV.
            let skin_p3 = [0.55, 0.34, 0.24];
            let hue_of = |o: [f64; 3]| -> f64 {
                let r = srgb_oetf_to_linear(o[0] as f32) as f64;
                let g = srgb_oetf_to_linear(o[1] as f32) as f64;
                let b = srgb_oetf_to_linear(o[2] as f32) as f64;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                let d = mx - mn;
                if d < 1e-6 { return 0.0; }
                let h = if (mx - r).abs() < 1e-9 {
                    ((g - b) / d).rem_euclid(6.0)
                } else if (mx - g).abs() < 1e-9 {
                    (b - r) / d + 2.0
                } else {
                    (r - g) / d + 4.0
                };
                h * 60.0
            };
            let h0 = hue_of(film.develop_p3_linear(skin_p3));
            for &ev in &[1.0f64, 2.0, 3.0] {
                let sc = 2.0f64.powf(ev);
                let o = film.develop_p3_linear([skin_p3[0] * sc, skin_p3[1] * sc, skin_p3[2] * sc]);
                let sat = o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);
                if sat > 0.04 {
                    let hd = {
                        let d = (h0 - hue_of(o)).abs() % 360.0;
                        if d > 180.0 { 360.0 - d } else { d }
                    };
                    assert!(hd < 12.0, "{:?} skin hue drift at +{ev} EV: {hd:.2} deg", film.id);
                }
            }
            for base_sat in [[0.75, 0.12, 0.10], [0.14, 0.56, 0.18], [0.12, 0.28, 0.85]] {
                let mut prev_y = -1.0f32;
                for step in 0..=22 {
                    let sc = 2.0f64.powf(step as f64 * 0.25);
                    let y = luma(film.develop_p3_linear([base_sat[0] * sc, base_sat[1] * sc, base_sat[2] * sc]));
                    assert!(
                        y + 2e-4 >= prev_y,
                        "{:?} saturated ramp inversion for {base_sat:?} at step {step}: {prev_y:.5} -> {y:.5}",
                        film.id
                    );
                    prev_y = y;
                }
            }
        }

        // StudioColor800 vs Portrait800 must show clear blue/green chroma differentiation from RA-4 paper.
        let blue_p3 = [0.10, 0.24, 0.72];
        let green_p3 = [0.14, 0.56, 0.18];
        let chroma_of = |o: [f64; 3]| o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);
        let b_p8 = chroma_of(p800.develop_p3_linear(blue_p3));
        let b_st = chroma_of(st800.develop_p3_linear(blue_p3));
        let g_p8 = chroma_of(p800.develop_p3_linear(green_p3));
        let g_st = chroma_of(st800.develop_p3_linear(green_p3));
        assert!(b_st > b_p8 + 0.015, "StudioColor800 blue chroma ({b_st:.4}) should exceed Portrait800 ({b_p8:.4})");
        assert!(g_st > g_p8 + 0.015, "StudioColor800 green chroma ({g_st:.4}) should exceed Portrait800 ({g_p8:.4})");

        // Pin deterministic SHA-256 hashes across all 14 clean-room Rawstock spectral stocks.
        let expected_all: [(SpectralFilmId, &str); 14] = [
            (SpectralFilmId::DaylightPrint, "596a56bef56e708219ccd3217c61852a1d8732b81afaa6916ef72c3b1044cc4e"),
            (SpectralFilmId::WarmPortrait, "3dbf5e7f4ae6e2595767a04ea6e3827303095c5497727708177b1888c6faac6a"),
            (SpectralFilmId::CinePrint, "f90cd2e7a00c4cc938280a2be50eb430ff82cd3dc89d75c62fa238c4df2a6119"),
            (SpectralFilmId::VividPositive, "5aad7a3641db99a260bf9fd3215173a9e8fa03564bf0da37d73fc008c72f066c"),
            (SpectralFilmId::SilverPan, "d3385d497d72e6b3e1928fce22f9c0fd6fac798724e8ed88671d3cda25f38084"),
            (SpectralFilmId::Portrait160, "9ecdc3fae6c4a72fcacbcb38d3f2c2762a5988a30ce7e51cf55fa32349d75dcc"),
            (SpectralFilmId::Portrait400, "396d64e3875be78aa656de1ab38e4be67889bc7ae19bb2616032413ffc8044f4"),
            (SpectralFilmId::Portrait800, "5680b336b520c99085361a3753ec269847e86e5db1b29247605fa1da6f7f07b7"),
            (SpectralFilmId::StudioColor800, "2d5059295ecc029b5bebbb6fff93c1711de86e09692b2983e9d5622d8c5609ea"),
            (SpectralFilmId::EditorialScan800, "3ff391bc045ce5abba773a5b5ae8e36479bf7c76e77663581a17037fcc78f8e1"),
            (SpectralFilmId::DocumentaryMatte, "7bea54188ac2e59be6772992245183145a6dcbd522eb29809f282d91bec18176"),
            (SpectralFilmId::UrbanSplitNeg, "4d1a71e4b5989193314fd040281176dd970315d4f591041698ce4ef7acb3ea24"),
            (SpectralFilmId::DeepSilverMono, "f8b6750b3aaf9b26037d2f360b46a1cb3dcb9728acd669a2caf06405b288750a"),
            (SpectralFilmId::CrispPositive, "01fe8a22d98d2cf0587f42792baa32c277b1787e3dbed558917c787635146546"),
        ];
        let mut seen = std::collections::HashSet::new();
        for (id, want) in expected_all {
            let baked = CalibratedSpectralFilm::build(id).bake_apple_log_lut(33);
            assert!(seen.insert(baked.sha256.clone()), "{id:?} SHA-256 collided with another stock");
            // Exact cross-build bit-level hash pin on Unix libm (Windows CRT/MinGW libm can differ
            // by 1 ULP on 1-2 of 107,811 transcendental f32 nodes).
            #[cfg(not(target_os = "windows"))]
            assert_eq!(baked.sha256, want, "{id:?} SHA-256 drifted");
            #[cfg(target_os = "windows")]
            {
                let _ = want;
                let baked2 = CalibratedSpectralFilm::build(id).bake_apple_log_lut(33);
                assert_eq!(baked.sha256, baked2.sha256, "{id:?} SHA-256 not deterministic on Windows");
            }
        }
    }

    #[test]
    fn four_new_cleanroom_stocks_differentiate_cleanly() {
        let lw = DisplayP3::LUMA_WEIGHTS_F32;
        let luma = |o: [f64; 3]| lw[0] * o[0] as f32 + lw[1] * o[1] as f32 + lw[2] * o[2] as f32;
        let chroma = |o: [f64; 3]| o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);

        let day = CalibratedSpectralFilm::build(SpectralFilmId::DaylightPrint);
        let matte = CalibratedSpectralFilm::build(SpectralFilmId::DocumentaryMatte);
        let urban = CalibratedSpectralFilm::build(SpectralFilmId::UrbanSplitNeg);
        let sp = CalibratedSpectralFilm::build(SpectralFilmId::SilverPan);
        let dsm = CalibratedSpectralFilm::build(SpectralFilmId::DeepSilverMono);
        let crisp = CalibratedSpectralFilm::build(SpectralFilmId::CrispPositive);

        // 1. DocumentaryMatte has strictly lower saturation than DaylightPrint on vivid primaries.
        let red_p3 = [0.65, 0.14, 0.12];
        assert!(
            chroma(matte.develop_p3_linear(red_p3)) < chroma(day.develop_p3_linear(red_p3)) - 0.02,
            "DocumentaryMatte should be less saturated than DaylightPrint"
        );

        // 2. UrbanSplitNeg has non-zero film_fx metadata roundtrip and warm-mid / cool-shadow split.
        let urban_lut = urban.bake_apple_log_lut(33);
        let urban_txt = urban.serialize_cube(&urban_lut);
        assert!(urban_txt.contains("# rawstock_film_fx: halation=0.18 grain=0.16"));
        let parsed_u = crate::parse_cube(urban_txt.as_bytes(), "urban").unwrap();
        assert!((parsed_u.film_halation - 0.18).abs() < 1e-6);
        assert!((parsed_u.film_grain - 0.16).abs() < 1e-6);

        // 3. DeepSilverMono has deeper shadow D-max and darker blue sky than SilverPan (strictly achromatic).
        let sh_sp = luma(sp.develop_rec2020_linear([0.005; 3]));
        let sh_dsm = luma(dsm.develop_rec2020_linear([0.005; 3]));
        assert!(sh_dsm < sh_sp, "DeepSilverMono shadow ({sh_dsm:.4}) should be deeper than SilverPan ({sh_sp:.4})");
        let blue_p3 = [0.08, 0.20, 0.72];
        let b_sp = luma(sp.develop_p3_linear(blue_p3));
        let b_dsm = luma(dsm.develop_p3_linear(blue_p3));
        assert!(b_dsm < b_sp, "DeepSilverMono blue response ({b_dsm:.4}) should be darker than SilverPan ({b_sp:.4})");

        // 4. CrispPositive keeps positive monotonic highlight slope.
        let y3 = luma(crisp.develop_rec2020_linear([0.18 * 8.0; 3]));
        let y55 = luma(crisp.develop_rec2020_linear([0.18 * 2.0f64.powf(5.5); 3]));
        assert!(y55 - y3 >= 0.035, "CrispPositive HiSlope={:.4} too flat", y55 - y3);
    }

    #[test]
    fn editorial_scan_800_colorimetry_and_film_fx_metadata_roundtrip() {
        let lw = DisplayP3::LUMA_WEIGHTS_F32;
        let luma = |o: [f64; 3]| lw[0] * o[0] as f32 + lw[1] * o[1] as f32 + lw[2] * o[2] as f32;
        let hsv_hue = |o: [f64; 3]| -> f64 {
            let (r, g, b) = (o[0], o[1], o[2]);
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let d = mx - mn;
            if d < 1e-6 { return 0.0; }
            let h = if (mx - r).abs() < 1e-9 {
                ((g - b) / d).rem_euclid(6.0)
            } else if (mx - g).abs() < 1e-9 {
                (b - r) / d + 2.0
            } else {
                (r - g) / d + 4.0
            };
            h * 60.0
        };

        let editorial = CalibratedSpectralFilm::build(SpectralFilmId::EditorialScan800);
        let st800 = CalibratedSpectralFilm::build(SpectralFilmId::StudioColor800);
        let lut = editorial.bake_apple_log_lut(33);
        let text = editorial.serialize_cube(&lut);
        assert!(text.contains("# rawstock_film_fx: halation=0.32 grain=0.22"));
        let parsed = crate::parse_cube(text.as_bytes(), "editorial_scan_800").unwrap();
        assert!((parsed.film_halation - 0.32).abs() < 1e-6);
        assert!((parsed.film_grain - 0.22).abs() < 1e-6);
        assert_eq!(parsed.sha256, lut.sha256);

        let sh = editorial.develop_rec2020_linear([0.005; 3]);
        let sh_y = luma(sh);
        let sh_rb = sh[0] - sh[2];
        assert!((0.046..=0.058).contains(&sh_y), "shadow Y={sh_y:.4} outside [0.046, 0.058]");
        assert!((-0.006..=0.012).contains(&sh_rb), "shadow R-B={sh_rb:+.4} not neutral-warm");

        let y3 = luma(editorial.develop_rec2020_linear([0.18 * 8.0; 3]));
        let y55 = luma(editorial.develop_rec2020_linear([0.18 * 2.0f64.powf(5.5); 3]));
        assert!(y55 - y3 >= 0.055, "HiSlope={:.4} < 0.055", y55 - y3);

        let to_srgb_oetf = |p3_o: [f64; 3]| -> [f64; 3] {
            let lin = p3_o.map(|v| cam_colorimetry::srgb_oetf_to_linear(v as f32) as f64);
            let s = apply_mat3(cam_colorimetry::DISPLAY_P3_TO_SRGB_F64, lin);
            s.map(|v| cam_colorimetry::linear_to_srgb_oetf(v.clamp(0.0, 1.0) as f32) as f64)
        };
        let sky_srgb = [98.0 / 255.0, 122.0 / 255.0, 157.0 / 255.0];
        let sky_lin_s = sky_srgb.map(|u| srgb_oetf_to_linear(u as f32) as f64);
        let sky_p3 = apply_mat3(cam_colorimetry::SRGB_TO_DISPLAY_P3_F64, sky_lin_s);
        let h_ed = hsv_hue(to_srgb_oetf(editorial.develop_p3_linear(sky_p3)));
        let h_st = hsv_hue(to_srgb_oetf(st800.develop_p3_linear(sky_p3)));
        assert!((199.0..=207.5).contains(&h_ed), "EditorialScan800 sky sRGB HSV={h_ed:.1} deg");
        assert!(h_st > h_ed + 8.0, "EditorialScan800 sky ({h_ed:.1}) must be cleaner cyan than StudioColor800 ({h_st:.1})");
    }
}
