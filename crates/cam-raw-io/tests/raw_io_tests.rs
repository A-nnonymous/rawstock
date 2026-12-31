use cam_core::{CfaPattern, DrtMode, OutputColorSpace, RawFormat};
use cam_fixtures::{default_radiometry, pack_raw10_mipi, pack_raw12_mipi, synth_fake_hal_forward_matrix, synth_lsc_vignette};
use cam_raw_io::{encode_jpeg, encode_ultrahdr_jpeg, is_placeholder_forward_matrix, unpack_raw, write_bayer_dng};

#[test]
fn raw10_mipi_roundtrip_with_stride() {
    let (w, h) = (64u32, 32u32);
    let stride = 96u32; // padded beyond (64/4)*5=80
    let src: Vec<u16> = (0..(w * h)).map(|i| ((i * 37) % 1024) as u16).collect();
    let packed = pack_raw10_mipi(&src, w, h, stride);
    let unpacked = unpack_raw(&packed, w, h, stride, RawFormat::Raw10Mipi).unwrap();
    assert_eq!(src, unpacked);
}

#[test]
fn raw12_mipi_roundtrip_with_stride() {
    let (w, h) = (64u32, 32u32);
    let stride = 112u32; // padded beyond (64/2)*3=96
    let src: Vec<u16> = (0..(w * h)).map(|i| ((i * 131) % 4096) as u16).collect();
    let packed = pack_raw12_mipi(&src, w, h, stride);
    let unpacked = unpack_raw(&packed, w, h, stride, RawFormat::Raw12Mipi).unwrap();
    assert_eq!(src, unpacked);
}

#[test]
fn dng_has_ascending_tags_big_endian_opcode9_and_strips_fake_fm() {
    let (w, h) = (32u32, 32u32);
    let mut rad = default_radiometry(w, h, CfaPattern::Rggb, RawFormat::Raw16Unpacked);
    rad.lsc_grid_dims = [5, 5];
    rad.lsc_gains_4phase = synth_lsc_vignette(5, 5);
    rad.forward_matrix_1 = Some(synth_fake_hal_forward_matrix());
    assert!(is_placeholder_forward_matrix(&synth_fake_hal_forward_matrix()));

    let pixels = vec![1024u16; (w * h) as usize];
    let dng = write_bayer_dng(&pixels, &rad, DrtMode::OpenDrt, None, None).unwrap();
    assert_eq!(&dng[0..4], b"II*\0");

    let ifd_off = u32::from_le_bytes(dng[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(dng[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
    let mut prev_tag = 0u16;
    let mut opcode_entry = None;
    let mut saw_fm1 = false;
    for i in 0..count {
        let base = ifd_off + 2 + i * 12;
        let tag = u16::from_le_bytes(dng[base..base + 2].try_into().unwrap());
        let off = u32::from_le_bytes(dng[base + 8..base + 12].try_into().unwrap()) as usize;
        if i > 0 {
            assert!(tag > prev_tag, "IFD tags must be strictly ascending: {prev_tag} -> {tag}");
        }
        prev_tag = tag;
        if tag == 50964 {
            saw_fm1 = true;
        }
        if tag == 51009 {
            opcode_entry = Some(off);
        }
    }
    assert!(!saw_fm1, "placeholder ForwardMatrix1 must be stripped!");
    let op_off = opcode_entry.expect("OpcodeList2 tag 51009 must exist");
    let op_count = u32::from_be_bytes(dng[op_off..op_off + 4].try_into().unwrap());
    let op_id = u32::from_be_bytes(dng[op_off + 4..op_off + 8].try_into().unwrap());
    let op_ver = u32::from_be_bytes(dng[op_off + 8..op_off + 12].try_into().unwrap());
    assert_eq!(op_count, 4);
    assert_eq!(op_id, 9);
    assert_eq!(op_ver, 0x0103_0000);
}

#[test]
fn jpeg_and_ultrahdr_have_valid_markers() {
    let rgb = vec![128u8; 32 * 32 * 3];
    let jpg = encode_jpeg(&rgb, 32, 32, 92, OutputColorSpace::DisplayP3).unwrap();
    assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);
    assert!(jpg.windows(12).any(|w| w == b"ICC_PROFILE\0"));

    let gm = vec![64u8; 8 * 8];
    let uhdr = encode_ultrahdr_jpeg(&rgb, 32, 32, &gm, 8, 8, 2.3, 92, OutputColorSpace::DisplayP3).unwrap();
    assert!(uhdr.windows(27).any(|w| w == b"urn:iso:std:iso:ts:21496:-1"));
    assert!(uhdr.windows(4).any(|w| w == b"MPF\0"));
}
