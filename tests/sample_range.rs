//! Samples outside the declared bit depth are refused, not coded: the
//! stream would carry values no decoder is required to reproduce, the MD5
//! would be taken over truncated bytes, and a stereo pair at the extremes
//! overflowed `a - b` (panic with overflow checks, wrap in release).

use rusty_flac::{decode, EncodeError, Encoder};

fn out_of_range(r: Result<(), EncodeError>) -> bool {
    matches!(r, Err(EncodeError::SampleOutOfRange(_)))
}

#[test]
fn interleaved_out_of_range_is_refused_at_every_depth() {
    for (bps, ok_max, bad) in [
        (8u32, 127, 128),
        (16, 32_767, 32_768),
        (24, 8_388_607, 8_388_608),
    ] {
        let mut enc = Encoder::new(44_100, 2, bps).unwrap();
        assert!(enc.push_interleaved(&[ok_max, -ok_max - 1]).is_ok());
        assert!(out_of_range(enc.push_interleaved(&[0, bad])));
        assert!(out_of_range(enc.push_interleaved(&[-bad - 1, 0])));
        // The refused push buffered nothing: the stream is the first frame.
        let (_, out) = decode(&enc.finish()).unwrap();
        assert_eq!(out[0], vec![ok_max], "{bps}-bit");
    }
}

#[test]
fn stereo_extremes_do_not_overflow() {
    let mut enc = Encoder::new(44_100, 2, 16).unwrap();
    assert!(out_of_range(enc.push_interleaved(&[i32::MAX, i32::MIN])));
    let mut enc = Encoder::new(44_100, 2, 24).unwrap();
    assert!(out_of_range(enc.push_planar(&[&[i32::MAX], &[i32::MIN]])));
}

#[test]
fn full_scale_still_round_trips() {
    for bps in [8u32, 16, 24, 32] {
        let hi = ((1i64 << (bps - 1)) - 1) as i32;
        let lo = (-(1i64 << (bps - 1))) as i32;
        let pcm: Vec<i32> = (0..2000)
            .map(|i| if i % 2 == 0 { hi } else { lo })
            .collect();
        let mut enc = Encoder::new(44_100, 2, bps).unwrap();
        enc.push_interleaved(&pcm).unwrap();
        let (_, out) = decode(&enc.finish()).unwrap();
        assert_eq!(out[0][0], hi);
        assert_eq!(out[1][0], lo);
    }
}

#[test]
fn s16_bytes_into_an_8_bit_encoder() {
    let mut enc = Encoder::new(44_100, 1, 8).unwrap();
    let wide = 300i16.to_le_bytes();
    assert!(out_of_range(enc.push_s16le_bytes(&wide)));
    assert!(enc.push_s16le_bytes(&100i16.to_le_bytes()).is_ok());
}
