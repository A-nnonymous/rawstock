#![forbid(unsafe_code)]

pub mod builtin;
pub mod cube;
pub mod interp;
pub mod spectral_film;

pub use builtin::{builtin_luts, BuiltinLutId};
pub use cube::{
    effective_film_grain, effective_film_halation, is_film_halation_active,
    is_mono_high_acutance_active, parse_cube, parse_cube_file, Lut1D, Lut3D,
};
pub use interp::{
    apply_log_shaper, apply_log_shaper_from_space, blend_luts, fold_custom_1d_shaper,
    pack_r16f, pack_rgba16f, pack_rgba32f, sample_tetrahedral, sample_trilinear,
};
pub use spectral_film::{
    CalibratedSpectralFilm, SpectralFilmId, SPECTRAL_APPLE_LOG_MAX, SPECTRAL_APPLE_LOG_MIN,
};
