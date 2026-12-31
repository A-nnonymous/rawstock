//! Static WGSL shader sources and compile-time `naga 31` structural validation.

pub const PASS1_RCD_OPPOSED_F32: &str = include_str!("../shaders/pass1_raw_rcd_opposed.wgsl");
pub const PASS1_RCD_OPPOSED_F16: &str = include_str!("../shaders/pass1_raw_rcd_opposed_f16.wgsl");
pub const PASS2_COLOR_DRT_LUT: &str = include_str!("../shaders/pass2_color_drt_lut.wgsl");
pub const PASS2_COLOR_DRT_LUT_F16: &str = include_str!("../shaders/pass2_color_drt_lut_f16.wgsl");
pub const OPTICS_TCA: &str = include_str!("../shaders/optics_tca.wgsl");
pub const OPTICS_TCA_F16: &str = include_str!("../shaders/optics_tca_f16.wgsl");
pub const OPTICS_DENOISE_STEP1: &str = include_str!("../shaders/optics_denoise_step1.wgsl");
pub const OPTICS_DENOISE_STEP1_F16: &str = include_str!("../shaders/optics_denoise_step1_f16.wgsl");
pub const OPTICS_DENOISE_ATROUS: &str = include_str!("../shaders/optics_denoise_atrous.wgsl");
pub const OPTICS_DENOISE_ATROUS_F16: &str = include_str!("../shaders/optics_denoise_atrous_f16.wgsl");
pub const OPTICS_LC_PSF: &str = include_str!("../shaders/optics_lc_psf.wgsl");
pub const OPTICS_LC_PSF_F16: &str = include_str!("../shaders/optics_lc_psf_f16.wgsl");
pub const OPTICS_PSF_ONLY: &str = include_str!("../shaders/optics_psf_only.wgsl");
pub const OPTICS_PSF_ONLY_F16: &str = include_str!("../shaders/optics_psf_only_f16.wgsl");
pub const CHROMA_MACRO_PYR: &str = include_str!("../shaders/chroma_macro_pyr.wgsl");
pub const CHROMA_MACRO_PYR_F16: &str = include_str!("../shaders/chroma_macro_pyr_f16.wgsl");
pub const BURST_MERGE_DCT_WIENER: &str = include_str!("../shaders/burst_merge_dct_wiener.wgsl");
pub const BURST_MERGE_DCT_WIENER_F16: &str =
    include_str!("../shaders/burst_merge_dct_wiener_f16.wgsl");
pub const BURST_WARP_SRC: &str = include_str!("../shaders/burst_warp_src.wgsl");
pub const BURST_WARP_SRC_F16: &str = include_str!("../shaders/burst_warp_src_f16.wgsl");
pub const SR2X_GATHER_ANISO: &str = include_str!("../shaders/sr2x_gather_aniso.wgsl");
pub const SR2X_GATHER_ANISO_F16: &str = include_str!("../shaders/sr2x_gather_aniso_f16.wgsl");
pub const BURST_ALIGN_GPU: &str = include_str!("../shaders/burst_align_gpu.wgsl");

// Dedicated Rawstock Mono Pro opt-in shaders (original 13 WGSL shaders above stay byte-for-byte frozen!).
pub const PASS1_MONO_RCD_F32: &str = include_str!("../shaders/pass1_mono_rcd.wgsl");
pub const PASS1_MONO_RCD_F16: &str = include_str!("../shaders/pass1_mono_rcd_f16.wgsl");
pub const SR2X_GATHER_ANISO_MONO: &str = include_str!("../shaders/sr2x_gather_aniso_mono.wgsl");
pub const SR2X_GATHER_ANISO_MONO_F16: &str =
    include_str!("../shaders/sr2x_gather_aniso_mono_f16.wgsl");
pub const LOCAL_LAPLACIAN_OPTICS_MONO: &str =
    include_str!("../shaders/local_laplacian_optics_mono.wgsl");
pub const LOCAL_LAPLACIAN_OPTICS_MONO_F16: &str =
    include_str!("../shaders/local_laplacian_optics_mono_f16.wgsl");
pub const PASS2_MONO_DRT_LUT: &str = include_str!("../shaders/pass2_mono_drt_lut.wgsl");
pub const PASS2_MONO_DRT_LUT_F16: &str = include_str!("../shaders/pass2_mono_drt_lut_f16.wgsl");

/// Active compute shaders validated by `naga` and hashed for Vulkan pipeline cache keys.
pub const COMPUTE_SHADERS: &[(&str, &str)] = &[
    ("pass1_raw_rcd_opposed", PASS1_RCD_OPPOSED_F32),
    ("pass1_raw_rcd_opposed_f16", PASS1_RCD_OPPOSED_F16),
    ("pass2_color_drt_lut", PASS2_COLOR_DRT_LUT),
    ("pass2_color_drt_lut_f16", PASS2_COLOR_DRT_LUT_F16),
    ("optics_tca", OPTICS_TCA),
    ("optics_tca_f16", OPTICS_TCA_F16),
    ("optics_denoise_step1", OPTICS_DENOISE_STEP1),
    ("optics_denoise_step1_f16", OPTICS_DENOISE_STEP1_F16),
    ("optics_denoise_atrous", OPTICS_DENOISE_ATROUS),
    ("optics_denoise_atrous_f16", OPTICS_DENOISE_ATROUS_F16),
    ("optics_lc_psf", OPTICS_LC_PSF),
    ("optics_lc_psf_f16", OPTICS_LC_PSF_F16),
    ("optics_psf_only", OPTICS_PSF_ONLY),
    ("optics_psf_only_f16", OPTICS_PSF_ONLY_F16),
    ("chroma_macro_pyr", CHROMA_MACRO_PYR),
    ("chroma_macro_pyr_f16", CHROMA_MACRO_PYR_F16),
    ("burst_merge_dct_wiener", BURST_MERGE_DCT_WIENER),
    ("burst_merge_dct_wiener_f16", BURST_MERGE_DCT_WIENER_F16),
    ("burst_warp_src", BURST_WARP_SRC),
    ("burst_warp_src_f16", BURST_WARP_SRC_F16),
    ("sr2x_gather_aniso", SR2X_GATHER_ANISO),
    ("sr2x_gather_aniso_f16", SR2X_GATHER_ANISO_F16),
    ("burst_align_gpu", BURST_ALIGN_GPU),
];

/// Dedicated opt-in Mono Pro shaders (kept separate from `COMPUTE_SHADERS` so color pipeline cache keys
/// are never invalidated when Mono Pro is unused, while still validated by `validate_all_shaders()` and `spirv-val`).
pub const MONO_COMPUTE_SHADERS: &[(&str, &str)] = &[
    ("pass1_mono_rcd", PASS1_MONO_RCD_F32),
    ("pass1_mono_rcd_f16", PASS1_MONO_RCD_F16),
    ("sr2x_gather_aniso_mono", SR2X_GATHER_ANISO_MONO),
    ("sr2x_gather_aniso_mono_f16", SR2X_GATHER_ANISO_MONO_F16),
    ("local_laplacian_optics_mono", LOCAL_LAPLACIAN_OPTICS_MONO),
    ("local_laplacian_optics_mono_f16", LOCAL_LAPLACIAN_OPTICS_MONO_F16),
    ("pass2_mono_drt_lut", PASS2_MONO_DRT_LUT),
    ("pass2_mono_drt_lut_f16", PASS2_MONO_DRT_LUT_F16),
];

#[derive(Debug, Clone)]
pub struct ShaderStats {
    pub name: &'static str,
    pub storage_buffers: usize,
    pub uniform_buffers: usize,
    pub textures: usize,
    pub uses_f16: bool,
}

/// Parses and validates every active static WGSL module via `naga 31`, enforcing our
/// `<= 8` storage buffers per pass architectural red line and `SHADER_FLOAT16` validation.
pub fn validate_all_shaders() -> Result<Vec<ShaderStats>, String> {
    let mut stats = Vec::new();
    for (name, src, needs_f16) in [
        ("pass1_raw_rcd_opposed", PASS1_RCD_OPPOSED_F32, false),
        ("pass1_raw_rcd_opposed_f16", PASS1_RCD_OPPOSED_F16, true),
        ("pass2_color_drt_lut", PASS2_COLOR_DRT_LUT, false),
        ("pass2_color_drt_lut_f16", PASS2_COLOR_DRT_LUT_F16, true),
        ("optics_tca", OPTICS_TCA, false),
        ("optics_tca_f16", OPTICS_TCA_F16, true),
        ("optics_denoise_step1", OPTICS_DENOISE_STEP1, false),
        ("optics_denoise_step1_f16", OPTICS_DENOISE_STEP1_F16, true),
        ("optics_denoise_atrous", OPTICS_DENOISE_ATROUS, false),
        ("optics_denoise_atrous_f16", OPTICS_DENOISE_ATROUS_F16, true),
        ("optics_lc_psf", OPTICS_LC_PSF, false),
        ("optics_lc_psf_f16", OPTICS_LC_PSF_F16, true),
        ("optics_psf_only", OPTICS_PSF_ONLY, false),
        ("optics_psf_only_f16", OPTICS_PSF_ONLY_F16, true),
        ("chroma_macro_pyr", CHROMA_MACRO_PYR, false),
        ("chroma_macro_pyr_f16", CHROMA_MACRO_PYR_F16, true),
        ("burst_merge_dct_wiener", BURST_MERGE_DCT_WIENER, false),
        ("burst_merge_dct_wiener_f16", BURST_MERGE_DCT_WIENER_F16, true),
        ("burst_warp_src", BURST_WARP_SRC, false),
        ("burst_warp_src_f16", BURST_WARP_SRC_F16, true),
        ("sr2x_gather_aniso", SR2X_GATHER_ANISO, false),
        ("sr2x_gather_aniso_f16", SR2X_GATHER_ANISO_F16, true),
        ("burst_align_gpu", BURST_ALIGN_GPU, false),
        ("pass1_mono_rcd", PASS1_MONO_RCD_F32, false),
        ("pass1_mono_rcd_f16", PASS1_MONO_RCD_F16, true),
        ("sr2x_gather_aniso_mono", SR2X_GATHER_ANISO_MONO, false),
        ("sr2x_gather_aniso_mono_f16", SR2X_GATHER_ANISO_MONO_F16, true),
        ("local_laplacian_optics_mono", LOCAL_LAPLACIAN_OPTICS_MONO, false),
        ("local_laplacian_optics_mono_f16", LOCAL_LAPLACIAN_OPTICS_MONO_F16, true),
        ("pass2_mono_drt_lut", PASS2_MONO_DRT_LUT, false),
        ("pass2_mono_drt_lut_f16", PASS2_MONO_DRT_LUT_F16, true),
    ] {
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("{name}: WGSL parse error: {}", e.emit_to_string(src)))?;

        let mut storage_buffers = 0usize;
        let mut uniform_buffers = 0usize;
        let mut textures = 0usize;
        for (_, var) in module.global_variables.iter() {
            match var.space {
                naga::AddressSpace::Storage { .. } => storage_buffers += 1,
                naga::AddressSpace::Uniform => uniform_buffers += 1,
                naga::AddressSpace::Handle => {
                    if let naga::TypeInner::Image { .. } = module.types[var.ty].inner {
                        textures += 1;
                    }
                }
                _ => {}
            }
        }
        if storage_buffers > 8 {
            return Err(format!(
                "{name}: exceeds 8 storage buffers limit (found {storage_buffers})"
            ));
        }

        let caps = if needs_f16 {
            naga::valid::Capabilities::SHADER_FLOAT16
        } else {
            naga::valid::Capabilities::empty()
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        validator
            .validate(&module)
            .map_err(|e| format!("{name}: naga validation failed: {e:?}"))?;

        stats.push(ShaderStats {
            name,
            storage_buffers,
            uniform_buffers,
            textures,
            uses_f16: needs_f16,
        });
    }
    Ok(stats)
}
