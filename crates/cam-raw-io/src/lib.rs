#![forbid(unsafe_code)]

pub mod dng;
pub mod heif_color;
pub mod jpeg;
pub mod ljpeg;
pub mod p010;
pub mod stats;
pub mod unpack;

pub use dng::{
    encode_fp16_predictor3_row, encode_opcode_list1_bad_pixels, encode_opcode_list2_gainmap,
    encode_opcode_list3_tca, encode_opcode_list3_warp, write_bayer_dng, write_bayer_dng_to_writer,
    write_bayer_dng_with_options, write_hdr_fp16_deflate_bayer_dng_to_writer,
    write_hdr_linear_bayer_dng, write_hdr_linear_bayer_dng_n, write_hdr_linear_bayer_dng_to_writer,
};
pub use heif_color::{
    extract_heif_primary_exif_tiff, inject_heif_display_p3_icc,
    inject_heif_display_p3_icc_and_exif, patch_heif_meta_with_display_p3_icc,
    patch_heif_meta_with_icc, patch_heif_tail_with_display_p3_icc_and_exif,
};
pub use jpeg::{
    build_display_p3_icc, build_exif_tiff, build_heic_exif_tiff, encode_jpeg,
    encode_jpeg_to_writer, encode_jpeg_with_options, encode_ultrahdr_jpeg,
    encode_ultrahdr_jpeg_to_writer, encode_ultrahdr_jpeg_with_options, resolve_exif_focal_35mm,
    resolve_exif_lens_model, sanitize_exif_subsec, StreamedJpegBandEncoder,
};
pub use ljpeg::encode_bayer_strip_ljpeg;
pub use p010::{
    compute_heic_crop_rect, pack_mono_rgb10a2_stripe_into_p010, pack_rgb10_to_p010,
    pack_rgb10_to_p010_into, pack_rgb10_to_p010_into_oriented, pack_rgb10a2_stripe_into_p010,
    pack_rgb8_to_p010, P010PlaneTarget,
};
pub use stats::{analyze_raw_bit_depth, RawBitDepthReport};
pub use unpack::unpack_raw;
pub use cam_colorimetry::YcbcrMatrix;
pub use cam_core::is_placeholder_forward_matrix;
