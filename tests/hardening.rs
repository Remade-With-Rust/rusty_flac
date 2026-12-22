//! Decoding hardening from #46: tags appended after the audio, a hand-built
//! STREAMINFO with an impossible bit depth.

use rusty_flac::{decode, decode_verified, DecodeError, Encoder, FrameDecoder, StreamInfo};

fn stream() -> (Vec<u8>, Vec<i32>) {
    let pcm: Vec<i32> = (0..2 * 10_000)
        .map(|i| ((i as f64 * 0.013).sin() * 9000.0) as i32)
        .collect();
    let mut enc = Encoder::new(44_100, 2, 16).unwrap();
    enc.set_block_size(1000).unwrap();
    enc.push_interleaved(&pcm).unwrap();
    (enc.finish(), pcm)
}

fn with_total(mut s: Vec<u8>, total: u64) -> Vec<u8> {
    let mut info = StreamInfo::parse(&s[8..42]).unwrap();
    info.total_samples = total;
    s[8..42].copy_from_slice(&info.to_bytes());
    s
}

fn id3v1() -> Vec<u8> {
    let mut t = b"TAG".to_vec();
    t.resize(128, b' ');
    t
}

#[test]
fn trailing_tags_end_the_stream() {
    let (s, pcm) = stream();
    let want = decode(&s).unwrap().1;
    assert_eq!(want[0].len(), pcm.len() / 2);
    for tag in [
        id3v1(),
        b"APETAGEX\xd0\x07\0\0".to_vec(),
        b"ID3\x04\0\0\0\0\0\x0a".to_vec(),
    ] {
        let mut t = s.clone();
        t.extend_from_slice(&tag);
        assert_eq!(decode(&t).unwrap().1, want);
        assert_eq!(decode_verified(&t).unwrap().1, want);
        // With no total in STREAMINFO, only a recognised tag is forgiven.
        let u = with_total(t, 0);
        assert_eq!(decode(&u).unwrap().1, want);
    }
}

#[test]
fn any_trailing_bytes_once_the_total_is_reached() {
    let (mut s, _) = stream();
    let want = decode(&s).unwrap().1;
    s.extend_from_slice(&[0x55; 300]);
    assert_eq!(decode(&s).unwrap().1, want);
}

#[test]
fn junk_is_still_an_error_when_it_could_be_damage() {
    let (s, _) = stream();
    // No total stated and not a tag: could be a damaged frame.
    let mut u = with_total(s.clone(), 0);
    u.extend_from_slice(&[0x55; 300]);
    assert!(decode(&u).is_err());
    // A tag after a stream cut short of its stated total: still an error.
    let mut cut = s[..s.len() - 400].to_vec();
    cut.extend_from_slice(&id3v1());
    assert!(decode(&cut).is_err());
    // A tag where the first frame should be: no audio was decoded, so it is
    // not trailing.
    let mut head = s[..42].to_vec();
    head.extend_from_slice(&id3v1());
    assert!(decode(&head).is_err());
}

#[test]
fn frame_decoder_refuses_impossible_bit_depths() {
    let (s, _) = stream();
    let info = StreamInfo::parse(&s[8..42]).unwrap();
    for bps in [0, 33, 40, 64] {
        let mut i = info.clone();
        i.bits_per_sample = bps;
        assert!(
            matches!(FrameDecoder::new(i), Err(DecodeError::Inconsistent(_))),
            "{bps}"
        );
    }
    for bps in [4, 8, 16, 24, 32] {
        let mut i = info.clone();
        i.bits_per_sample = bps;
        assert!(FrameDecoder::new(i).is_ok(), "{bps}");
    }
}
