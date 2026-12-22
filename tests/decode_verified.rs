//! `decode_verified` rejects streams whose frames were dropped, repeated or
//! reordered, whose length disagrees with STREAMINFO, or whose PCM does not
//! match the STREAMINFO MD5. Every one of these passes the CRC checks.

use rusty_flac::{decode, decode_verified, DecodeError, EncodedFrame, Encoder, StreamInfo};

const BLOCK: u32 = 1000;
const FRAMES: usize = 5;

fn frames() -> (StreamInfo, Vec<EncodedFrame>) {
    let mut pcm = Vec::new();
    for i in 0..(BLOCK as usize * FRAMES) {
        let v = ((i as f64 * 0.07).sin() * 8000.0) as i32 + (i as i32 * 31 % 17);
        pcm.push(v);
        pcm.push(v / 2 - 3);
    }
    let mut enc = Encoder::new(44_100, 2, 16).unwrap();
    enc.set_block_size(BLOCK).unwrap();
    enc.push_interleaved(&pcm).unwrap();
    let (frames, info) = enc.finish_frames();
    assert_eq!(frames.len(), FRAMES);
    (info, frames)
}

fn build(info: &StreamInfo, order: &[usize], frames: &[EncodedFrame]) -> Vec<u8> {
    let mut s = info.stream_header();
    for &i in order {
        s.extend_from_slice(&frames[i].data);
    }
    s
}

fn is_inconsistent(r: Result<(StreamInfo, Vec<Vec<i32>>), DecodeError>) -> bool {
    matches!(r, Err(DecodeError::Inconsistent(_)))
}

#[test]
fn intact_stream_passes() {
    let (info, f) = frames();
    let s = build(&info, &[0, 1, 2, 3, 4], &f);
    let (_, out) = decode_verified(&s).unwrap();
    assert_eq!(out[0].len(), BLOCK as usize * FRAMES);
}

#[test]
fn dropped_duplicated_swapped_or_cut_frames_fail() {
    let (info, f) = frames();
    // Each passes the CRC checks. The plain decoder accepts all but the
    // repeat, which it refuses for holding more samples than STREAMINFO says.
    for order in [
        &[0, 1, 2, 3][..],       // last frame cut off
        &[0, 1, 3, 4][..],       // frame 2 missing
        &[0, 1, 2, 2, 3, 4][..], // frame 2 twice
        &[0, 2, 1, 3, 4][..],    // swapped
    ] {
        let s = build(&info, order, &f);
        let repeat = order.len() > f.len();
        assert_eq!(decode(&s).is_ok(), !repeat, "{order:?}");
        assert!(is_inconsistent(decode_verified(&s)), "{order:?}");
    }
}

#[test]
fn md5_mismatch_fails_and_unset_md5_is_skipped() {
    let (mut info, f) = frames();
    let good = info.md5;
    assert_ne!(good, [0; 16]);

    info.md5[0] ^= 1;
    assert!(is_inconsistent(decode_verified(&build(
        &info,
        &[0, 1, 2, 3, 4],
        &f
    ))));

    info.md5 = [0; 16];
    assert!(decode_verified(&build(&info, &[0, 1, 2, 3, 4], &f)).is_ok());
}

#[test]
fn wrong_total_samples_fails() {
    let (mut info, f) = frames();
    for total in [BLOCK as u64 * FRAMES as u64 + 1, BLOCK as u64] {
        info.total_samples = total;
        assert!(is_inconsistent(decode_verified(&build(
            &info,
            &[0, 1, 2, 3, 4],
            &f
        ))));
    }
}

#[test]
fn own_streams_verify_at_every_depth_and_channel_count() {
    for bps in [8u32, 16, 24, 32] {
        for ch in 1..=3usize {
            let amp = (1i64 << (bps - 2)) as f64;
            let pcm: Vec<i32> = (0..3000 * ch)
                .map(|i| ((i as f64 * 0.05).sin() * amp) as i32)
                .collect();
            let mut enc = Encoder::new(48_000, ch as u32, bps).unwrap();
            enc.push_interleaved(&pcm).unwrap();
            let s = enc.finish();
            decode_verified(&s).unwrap_or_else(|e| panic!("{bps}-bit x {ch}: {e}"));
        }
    }
}
