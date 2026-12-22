//! A frame whose header disagrees with STREAMINFO (sample rate, bit depth) or
//! states the forbidden block size 65536 is an error, not silently decoded.

use rusty_flac::{decode, DecodeError, Encoder};

fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |mut c, &b| {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
        }
        c
    })
}

fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0u16, |mut c, &b| {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x8005
            } else {
                c << 1
            };
        }
        c
    })
}

/// A 16-bit 44.1 kHz stereo stream whose single frame's header bytes
/// `[2]` and `[3]` (block size / rate, channels / depth) are rewritten, with
/// both CRCs fixed up so only the stated property is wrong. The first frame
/// is #0 with an explicit 16-bit block size: the header is 7 bytes + CRC-8.
fn with_header(edit: impl Fn(&mut [u8])) -> Vec<u8> {
    let pcm: Vec<i32> = (0..2 * 1000).map(|i| (i * 37) % 2000 - 1000).collect();
    let mut enc = Encoder::new(44_100, 2, 16).unwrap();
    enc.push_interleaved(&pcm).unwrap();
    let mut s = enc.finish();
    let f = 8 + 34; // first frame: after "fLaC" and the STREAMINFO block
    assert_eq!(&s[f..f + 2], &[0xFF, 0xF8]);
    edit(&mut s[f..]);
    s[f + 7] = crc8(&s[f..f + 7]);
    let end = s.len() - 2;
    let c = crc16(&s[f..end]);
    s[end..].copy_from_slice(&c.to_be_bytes());
    s
}

#[test]
fn untouched_stream_decodes() {
    assert!(decode(&with_header(|_| {})).is_ok());
}

#[test]
fn frame_sample_rate_must_match_streaminfo() {
    let s = with_header(|h| h[2] = (h[2] & 0xF0) | 10); // 48 kHz
    assert!(matches!(decode(&s), Err(DecodeError::Inconsistent(_))));
    // "See STREAMINFO" is always fine.
    assert!(decode(&with_header(|h| h[2] &= 0xF0)).is_ok());
}

#[test]
fn frame_bit_depth_must_match_streaminfo() {
    let s = with_header(|h| h[3] = (h[3] & 0xF1) | (1 << 1)); // 8-bit
    assert!(matches!(decode(&s), Err(DecodeError::Inconsistent(_))));
    assert!(decode(&with_header(|h| h[3] &= 0xF1)).is_ok()); // "see STREAMINFO"
}

#[test]
fn block_size_65536_is_refused() {
    let s = with_header(|h| h[5..7].copy_from_slice(&[0xFF, 0xFF]));
    assert!(matches!(decode(&s), Err(DecodeError::BadFrameHeader(_))));
}
