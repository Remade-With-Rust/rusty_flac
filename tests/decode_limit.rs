//! `decode` must not turn a few kilobytes of digital silence into hundreds of
//! megabytes: it honours STREAMINFO's total, and `decode_with_limit` takes a
//! cap from the caller.

use rusty_flac::{decode, decode_with_limit, DecodeError, Encoder, StreamInfo};

/// Eight channels of silence, `blocks` full 65,535-sample blocks, level 0.
fn silence(blocks: usize) -> Vec<u8> {
    let n = 65_535 * blocks;
    let zeros = vec![0i32; n];
    let mut enc = Encoder::new(44_100, 8, 16).unwrap();
    enc.set_compression_level(0);
    enc.set_block_size(65_535).unwrap();
    enc.push_planar(&[&zeros[..]; 8]).unwrap();
    enc.finish()
}

/// Rewrite the total-samples field of STREAMINFO (the 36 bits after the
/// 20-bit rate, 3-bit channels and 5-bit depth fields).
fn with_total(mut stream: Vec<u8>, total: u64) -> Vec<u8> {
    let mut info = StreamInfo::parse(&stream[8..42]).unwrap();
    info.total_samples = total;
    stream[8..42].copy_from_slice(&info.to_bytes());
    stream
}

#[test]
fn stream_is_tiny_and_limit_stops_it() {
    // 100 blocks = 6,553,500 samples x 8 channels = 210 MB of i32 output.
    let stream = silence(100);
    assert!(stream.len() < 5_000, "stream is {} bytes", stream.len());

    let err = decode_with_limit(&stream, 1_000_000).unwrap_err();
    assert!(matches!(err, DecodeError::Inconsistent(_)), "{err:?}");
}

#[test]
fn a_limit_that_fits_decodes_everything() {
    let stream = silence(3);
    let (info, out) = decode_with_limit(&stream, 3 * 65_535).unwrap();
    assert_eq!(info.channels, 8);
    assert_eq!(out[0].len(), 3 * 65_535);
}

#[test]
fn decode_stops_at_streaminfo_total() {
    let stream = with_total(silence(3), 1);
    let err = decode(&stream).unwrap_err();
    assert!(matches!(err, DecodeError::Inconsistent(_)), "{err:?}");
}

#[test]
fn unknown_total_is_not_bounded_by_decode() {
    let stream = with_total(silence(2), 0);
    let (_, out) = decode(&stream).unwrap();
    assert_eq!(out[0].len(), 2 * 65_535);
    assert!(decode_with_limit(&stream, 65_535).is_err());
}
