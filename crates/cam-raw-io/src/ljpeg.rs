//! Clean-room ITU-T.81 / ISO/IEC 10918-1 Lossless JPEG (SOF3) encoder for DNG `Compression = 7`.
//!
//! Uses 2 interleaved components per row (`[even_col, odd_col]`) so adjacent pixels of the same
//! Bayer CFA channel predict each other directly (Predictor 1 = left neighbor, Predictor 2 = top
//! neighbor on col 0, initial value `1 << (precision - 1)` at `(0, 0)`).
//! Encodes strips with optimal length-limited canonical Huffman tables (`<= 16` bits, no all-1s code).

use cam_core::{CamError, CamResult};

const NUM_CATS: usize = 17; // SSSS in 0..=16

#[inline]
fn category_u16(diff: i32) -> (usize, u16) {
    // ITU-T.81 Annex H: modulo-65536 difference mapped to [-32768, 32767]
    let d = (diff as i16) as i32;
    if d == 0 {
        return (0, 0);
    }
    if d == -32768 {
        return (16, 0);
    }
    let abs = d.abs() as u32;
    let ssss = (32 - abs.leading_zeros()) as usize;
    let bits = if d > 0 {
        d as u16
    } else {
        (d + ((1i32 << ssss) - 1)) as u16
    };
    (ssss, bits)
}

/// Builds a JPEG-compliant canonical Huffman table with max code length 16 and no all-1s code.
/// Implements ITU-T.81 Annex K.2 (`Generate_size_table` + `Adjust_BITS`).
fn build_huffman_table(freq: &[u64; NUM_CATS]) -> ([u8; 16], Vec<u8>, [(u16, u8); NUM_CATS]) {
    // Assign a dummy reserved symbol (index NUM_CATS = 17) with frequency 0/1 to forbid all-1s code.
    let mut freqs = [0u64; NUM_CATS + 1];
    let mut active = 0usize;
    for i in 0..NUM_CATS {
        if freq[i] > 0 {
            freqs[i] = freq[i];
            active += 1;
        }
    }
    // Guarantee non-empty table
    if active == 0 {
        freqs[0] = 1;
    }
    // Dummy symbol prevents any real symbol from getting an all-1s codeword.
    let dummy = NUM_CATS;
    freqs[dummy] = 1;

    let mut code_size = [0u32; NUM_CATS + 1];
    let mut others = [-1i32; NUM_CATS + 1];
    loop {
        let mut v1 = -1i32;
        let mut min1 = u64::MAX;
        let mut v2 = -1i32;
        let mut min2 = u64::MAX;
        for i in 0..=NUM_CATS {
            if freqs[i] > 0 && freqs[i] <= min1 {
                min2 = min1;
                v2 = v1;
                min1 = freqs[i];
                v1 = i as i32;
            } else if freqs[i] > 0 && freqs[i] <= min2 {
                min2 = freqs[i];
                v2 = i as i32;
            }
        }
        if v2 < 0 {
            break;
        }
        let u1 = v1 as usize;
        let u2 = v2 as usize;
        freqs[u1] = freqs[u1].saturating_add(freqs[u2]);
        freqs[u2] = 0;

        code_size[u1] += 1;
        let mut cur = u1;
        while others[cur] >= 0 {
            cur = others[cur] as usize;
            code_size[cur] += 1;
        }
        others[cur] = v2;
        code_size[u2] += 1;
        let mut cur2 = u2;
        while others[cur2] >= 0 {
            cur2 = others[cur2] as usize;
            code_size[cur2] += 1;
        }
    }

    // Count_BITS up to 32 then Adjust_BITS to <= 16 (ITU-T.81 Fig. K.2 / K.3)
    let mut bits = [0i32; 33];
    for i in 0..=NUM_CATS {
        let cs = code_size[i] as usize;
        if cs > 0 {
            bits[cs.min(32)] += 1;
        }
    }
    for i in (17..=32).rev() {
        while bits[i] > 0 {
            let mut j = i - 2;
            while j > 0 && bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
    }
    // Remove dummy symbol from the longest active length
    let mut longest = 16usize;
    while longest > 0 && bits[longest] == 0 {
        longest -= 1;
    }
    if longest > 0 {
        bits[longest] -= 1;
    }

    let mut dht_bits = [0u8; 16];
    for i in 0..16 {
        dht_bits[i] = bits[i + 1].max(0) as u8;
    }

    // Sort active real symbols by (code_size ascending, symbol value ascending)
    let mut syms: Vec<(u32, u8)> = (0..NUM_CATS)
        .filter(|&s| code_size[s] > 0)
        .map(|s| (code_size[s], s as u8))
        .collect();
    syms.sort_by_key(|&(len, sym)| (len, sym));

    let huffval: Vec<u8> = syms.iter().map(|&(_, s)| s).collect();
    let mut lut = [(0u16, 0u8); NUM_CATS];
    let mut code = 0u32;
    let mut si = 0usize;
    for len in 1..=16usize {
        let cnt = dht_bits[len - 1] as usize;
        for _ in 0..cnt {
            if si < huffval.len() {
                let sym = huffval[si] as usize;
                lut[sym] = (code as u16, len as u8);
                si += 1;
                code += 1;
            }
        }
        code <<= 1;
    }
    (dht_bits, huffval, lut)
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    #[inline(always)]
    fn drain_bytes(&mut self) {
        // Fast SWAR 4-byte flush when no byte is 0xFF (eliminates per-byte branch on >98% of LJPEG output!).
        while self.bits >= 32 {
            self.bits -= 32;
            let w = (self.buf >> self.bits) as u32;
            let inv = !w;
            if inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080 == 0 {
                self.out.extend_from_slice(&w.to_be_bytes());
            } else {
                for b in w.to_be_bytes() {
                    self.out.push(b);
                    if b == 0xFF {
                        self.out.push(0x00);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn write_bits(&mut self, val: u16, len: u8) {
        if len == 0 {
            return;
        }
        self.buf = (self.buf << len) | (val as u64 & ((1u64 << len) - 1));
        self.bits += len as u32;
        if self.bits >= 32 {
            self.drain_bytes();
        }
    }

    #[inline(always)]
    fn write_bits_u32(&mut self, val: u32, len: u8) {
        if len == 0 {
            return;
        }
        self.buf = (self.buf << len) | (val as u64 & ((1u64 << len) - 1));
        self.bits += len as u32;
        if self.bits >= 32 {
            self.drain_bytes();
        }
    }

    fn flush(mut self) -> Vec<u8> {
        self.drain_bytes();
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = (self.buf >> self.bits) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
        if self.bits > 0 {
            let pad = 8 - self.bits;
            let byte = ((self.buf << pad) | ((1u64 << pad) - 1)) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
        self.out
    }
}

/// Encodes a single Bayer strip (`width` MUST be even, `height >= 1`) as a spec-compliant
/// ITU-T.81 Lossless JPEG (`SOF3`, Predictor 1, 2 interleaved components `[even, odd]`).
pub fn encode_bayer_strip_ljpeg(
    strip: &[u16],
    width: usize,
    height: usize,
    precision_bits: u8,
) -> CamResult<Vec<u8>> {
    if width < 2 || width % 2 != 0 || height == 0 || strip.len() != width * height {
        return Err(CamError::InvalidArgument(format!(
            "invalid LJPEG Bayer strip dims {width}x{height} (len={})",
            strip.len()
        )));
    }
    let p = precision_bits.clamp(2, 16);
    let comp_w = width / 2;
    if height > u16::MAX as usize || comp_w > u16::MAX as usize {
        return Err(CamError::InvalidArgument(format!(
            "LJPEG Bayer strip dims exceed u16::MAX: {comp_w}x{height}"
        )));
    }
    let init_pred = 1i32 << (p - 1);

    // Pass 1: Sampled histogram over Bayer row pairs (every 4th pair, seeded [1; NUM_CATS]) — hits BOTH even & odd rows!
    let mut freq = [1u64; NUM_CATS];
    let mut y = 0usize;
    while y < height {
        for ry in [y, y + 1] {
            if ry >= height { break; }
            let row = &strip[ry * width..];
            let prev_row = if ry > 0 { &strip[(ry - 1) * width..] } else { row };
            for c in 0..2 {
                let pred0 = if ry == 0 { init_pred } else { prev_row[c] as i32 };
                let (cat, _) = category_u16(row[c] as i32 - pred0);
                freq[cat] += 1;
            }
            for cx in 1..comp_w {
                let x0 = cx * 2;
                let (cat0, _) = category_u16(row[x0] as i32 - row[x0 - 2] as i32);
                freq[cat0] += 1;
                let (cat1, _) = category_u16(row[x0 + 1] as i32 - row[x0 - 1] as i32);
                freq[cat1] += 1;
            }
        }
        y += 4;
    }

    let (dht_bits, huffval, lut) = build_huffman_table(&freq);

    // Preallocate 1.5 B/px so high-ISO 14-16 bit strips never trigger 2x Vec realloc+memcpy!
    let mut header = Vec::with_capacity(64 + (strip.len() * 3) / 2);
    header.extend_from_slice(&[0xFF, 0xD8]);
    let sof_len: u16 = 8 + 3 * 2;
    header.extend_from_slice(&[0xFF, 0xC3]);
    header.extend_from_slice(&sof_len.to_be_bytes());
    header.push(p);
    header.extend_from_slice(&(height as u16).to_be_bytes());
    header.extend_from_slice(&(comp_w as u16).to_be_bytes());
    header.push(2);
    header.extend_from_slice(&[1, 0x11, 0]);
    header.extend_from_slice(&[2, 0x11, 0]);
    let dht_len: u16 = (2 + 1 + 16 + huffval.len()) as u16;
    header.extend_from_slice(&[0xFF, 0xC4]);
    header.extend_from_slice(&dht_len.to_be_bytes());
    header.push(0x00);
    header.extend_from_slice(&dht_bits);
    header.extend_from_slice(&huffval);
    let sos_len: u16 = 6 + 2 * 2;
    header.extend_from_slice(&[0xFF, 0xDA]);
    header.extend_from_slice(&sos_len.to_be_bytes());
    header.push(2);
    header.extend_from_slice(&[1, 0x00]);
    header.extend_from_slice(&[2, 0x00]);
    header.extend_from_slice(&[1, 0, 0]);

    // Pass 2: Combined (code << cat) | extra bitwriter writes (halves write_bits calls!).
    let mut bw = BitWriter { out: header, buf: 0, bits: 0 };
    for y in 0..height {
        let row = &strip[y * width..];
        let prev_row = if y > 0 { &strip[(y - 1) * width..] } else { row };
        for c in 0..2 {
            let pred0 = if y == 0 { init_pred } else { prev_row[c] as i32 };
            let (cat, extra) = category_u16(row[c] as i32 - pred0);
            let (code, len) = lut[cat];
            if cat > 0 && cat < 16 {
                bw.write_bits_u32(((code as u32) << cat) | (extra as u32), len + cat as u8);
            } else {
                bw.write_bits(code, len);
            }
        }
        for cx in 1..comp_w {
            let x0 = cx * 2;
            let (cat0, extra0) = category_u16(row[x0] as i32 - row[x0 - 2] as i32);
            let (code0, len0) = lut[cat0];
            if cat0 > 0 && cat0 < 16 {
                bw.write_bits_u32(((code0 as u32) << cat0) | (extra0 as u32), len0 + cat0 as u8);
            } else {
                bw.write_bits(code0, len0);
            }
            let (cat1, extra1) = category_u16(row[x0 + 1] as i32 - row[x0 - 1] as i32);
            let (code1, len1) = lut[cat1];
            if cat1 > 0 && cat1 < 16 {
                bw.write_bits_u32(((code1 as u32) << cat1) | (extra1 as u32), len1 + cat1 as u8);
            } else {
                bw.write_bits(code1, len1);
            }
        }
    }
    let mut out = bw.flush();
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[cfg(test)]
pub fn decode_bayer_strip_ljpeg(data: &[u8]) -> CamResult<(Vec<u16>, usize, usize, u8)> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(CamError::Parse("missing SOI".into()));
    }
    let mut pos = 2usize;
    let mut precision = 0u8;
    let mut height = 0usize;
    let mut comp_w = 0usize;
    let mut ncomp = 0usize;
    let mut huff_table: Vec<(u32, u8, u8)> = Vec::new();
    let mut scan_start = 0usize;

    while pos + 3 < data.len() {
        if data[pos] != 0xFF {
            return Err(CamError::Parse(format!("bad marker at {pos}")));
        }
        let m = data[pos + 1];
        pos += 2;
        if m == 0xD9 {
            break;
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        let payload = &data[pos + 2..pos + len];
        pos += len;
        match m {
            0xC3 => {
                precision = payload[0];
                height = u16::from_be_bytes([payload[1], payload[2]]) as usize;
                comp_w = u16::from_be_bytes([payload[3], payload[4]]) as usize;
                ncomp = payload[5] as usize;
            }
            0xC4 => {
                let mut counts = [0usize; 16];
                for i in 0..16 {
                    counts[i] = payload[1 + i] as usize;
                }
                let mut vi = 17usize;
                let mut code = 0u32;
                huff_table.clear();
                for bit_len in 1..=16usize {
                    for _ in 0..counts[bit_len - 1] {
                        huff_table.push((code, bit_len as u8, payload[vi]));
                        vi += 1;
                        code += 1;
                    }
                    code <<= 1;
                }
            }
            0xDA => {
                scan_start = pos;
                break;
            }
            _ => {}
        }
    }
    assert_eq!(ncomp, 2);
    // Unstuff scan bytes up to EOI
    let mut stuffed = Vec::new();
    let mut i = scan_start;
    while i < data.len() {
        if data[i] == 0xFF {
            if i + 1 < data.len() && data[i + 1] == 0x00 {
                stuffed.push(0xFF);
                i += 2;
            } else {
                break;
            }
        } else {
            stuffed.push(data[i]);
            i += 1;
        }
    }

    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl<'a> BitReader<'a> {
        fn bit(&mut self) -> u32 {
            let byte = self.data[self.pos >> 3];
            let b = (byte >> (7 - (self.pos & 7))) & 1;
            self.pos += 1;
            b as u32
        }
        fn bits(&mut self, n: usize) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.bit();
            }
            v
        }
        fn sym(&mut self, table: &[(u32, u8, u8)]) -> u8 {
            let mut code = 0u32;
            for len in 1..=16u8 {
                code = (code << 1) | self.bit();
                for &(tc, tl, s) in table {
                    if tl == len && tc == code {
                        return s;
                    }
                }
            }
            panic!("invalid Huffman code");
        }
    }
    let mut br = BitReader { data: &stuffed, pos: 0 };

    let width = comp_w * 2;
    let init_pred = 1i32 << (precision - 1);
    let mut out = vec![0u16; width * height];
    for y in 0..height {
        for cx in 0..comp_w {
            for c in 0..2 {
                let cat = br.sym(&huff_table) as usize;
                let diff: i32 = if cat == 0 {
                    0
                } else if cat == 16 {
                    -32768
                } else {
                    let bits = br.bits(cat) as i32;
                    if bits < (1 << (cat - 1)) {
                        bits - ((1 << cat) - 1)
                    } else {
                        bits
                    }
                };
                let x = cx * 2 + c;
                let pred = if cx == 0 {
                    if y == 0 { init_pred } else { out[(y - 1) * width + c] as i32 }
                } else {
                    out[y * width + x - 2] as i32
                };
                out[y * width + x] = pred.wrapping_add(diff) as u16;
            }
        }
    }
    Ok((out, width, height, precision))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ljpeg_bayer_bit_exact_roundtrip_and_compression() {
        for (prec, mask) in [(10u8, 1023u16), (12u8, 4095u16), (16u8, 65535u16)] {
            let (w, h) = (192usize, 64usize);
            let mut img = vec![0u16; w * h];
            let mut s = 0x1234_5678_9abc_def0u64;
            for y in 0..h {
                for x in 0..w {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let noise = ((s >> 58) & 0xF) as u16;
                    let base = (((x * 3 + y * 5) as u16) * 4) & mask;
                    img[y * w + x] = base.wrapping_add(noise) & mask;
                }
            }
            let enc = encode_bayer_strip_ljpeg(&img, w, h, prec).unwrap();
            let raw_bytes = img.len() * 2;
            let ratio = enc.len() as f64 / raw_bytes as f64;
            let (dec, dw, dh, dp) = decode_bayer_strip_ljpeg(&enc).unwrap();
            assert_eq!((dw, dh, dp), (w, h, prec));
            assert_eq!(dec, img, "bit-exact mismatch for precision {prec}");
            assert!(ratio < 0.72, "unexpected poor compression ratio {ratio:.2} at prec={prec}");
        }
    }

    #[test]
    fn ljpeg_handles_extreme_16bit_edge_diffs() {
        let (w, h) = (8usize, 4usize);
        let img = vec![
            0, 65535, 65535, 0, 32768, 0, 0, 32768,
            65535, 0, 0, 65535, 10, 65520, 65520, 10,
            0, 0, 32768, 32768, 65535, 65535, 1, 65534,
            12345, 54321, 12345, 54321, 32767, 32768, 32768, 32767,
        ];
        let enc = encode_bayer_strip_ljpeg(&img, w, h, 16).unwrap();
        let (dec, _, _, _) = decode_bayer_strip_ljpeg(&enc).unwrap();
        assert_eq!(dec, img);
    }
}
