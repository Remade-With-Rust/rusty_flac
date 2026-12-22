//! Every frame header states its sample rate, so the stream stays in the FLAC
//! Subset (RFC 9639 section 7: sample-rate bits 0b0001-0b1110, never 0b0000
//! "see STREAMINFO"). Issue #37.

use rusty_flac::{decode, Encoder};

fn crc8(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
        }
    }
    c
}

/// Parse one frame header: returns (sample-rate code, rate it states, if any).
fn header_rate(f: &[u8]) -> (u8, Option<u32>) {
    assert_eq!((f[0], f[1] & 0xFE), (0xFF, 0xF8), "frame sync");
    let (bs_code, sr_code) = (f[2] >> 4, f[2] & 0x0F);
    let mut p = 4;
    let n = f[p].leading_ones() as usize; // UTF-8-style frame number
    p += n.max(1);
    p += match bs_code {
        6 => 1,
        7 => 2,
        _ => 0,
    };
    let stated = match sr_code {
        1 => Some(88_200),
        2 => Some(176_400),
        3 => Some(192_000),
        4 => Some(8_000),
        5 => Some(16_000),
        6 => Some(22_050),
        7 => Some(24_000),
        8 => Some(32_000),
        9 => Some(44_100),
        10 => Some(48_000),
        11 => Some(96_000),
        12 => {
            p += 1;
            Some(u32::from(f[p - 1]) * 1000)
        }
        13 => {
            p += 2;
            Some(u32::from(u16::from_be_bytes([f[p - 2], f[p - 1]])))
        }
        14 => {
            p += 2;
            Some(u32::from(u16::from_be_bytes([f[p - 2], f[p - 1]])) * 10)
        }
        _ => None,
    };
    assert_eq!(crc8(&f[..p]), f[p], "header CRC-8");
    (sr_code, stated)
}

#[test]
fn every_frame_header_states_its_sample_rate() {
    // One rate per code path: the table, whole kHz, whole Hz, tens of Hz, and a
    // rate none of them can express.
    let cases: &[(u32, u32, Option<u8>)] = &[
        (8_000, 16, Some(4)),
        (11_025, 16, Some(13)),
        (12_000, 16, Some(12)),
        (16_000, 16, Some(5)),
        (22_050, 16, Some(6)),
        (24_000, 16, Some(7)),
        (32_000, 16, Some(8)),
        (44_100, 16, Some(9)),
        (48_000, 24, Some(10)),
        (64_000, 24, Some(12)),
        (88_200, 24, Some(1)),
        (96_000, 24, Some(11)),
        (176_400, 24, Some(2)),
        (192_000, 24, Some(3)),
        (352_800, 24, Some(14)),
        (384_000, 24, Some(14)),
        (655_350, 24, Some(14)),
        (705_600, 24, Some(0)),
        (65_535, 16, Some(13)),
        (100_001, 16, Some(0)),
    ];
    for &(rate, bps, want) in cases {
        let n = 20_000usize; // several frames, the last one short
        let amp = (1i64 << (bps - 2)) as f64;
        let l: Vec<i32> = (0..n)
            .map(|i| (amp * (i as f64 * 0.031).sin()) as i32)
            .collect();
        let r: Vec<i32> = (0..n)
            .map(|i| (amp * (i as f64 * 0.017).cos()) as i32)
            .collect();
        let mut enc = Encoder::new(rate, 2, bps).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let (frames, _) = enc.finish_frames();
        assert!(frames.len() > 2, "{rate}: {} frames", frames.len());
        for (i, f) in frames.iter().enumerate() {
            let (code, stated) = header_rate(&f.data);
            assert_eq!(Some(code), want, "{rate} Hz frame {i}: code {code}");
            if code != 0 {
                assert_eq!(stated, Some(rate), "{rate} Hz frame {i}");
            }
        }
        let mut enc = Encoder::new(rate, 2, bps).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let (info, chans) = decode(&enc.finish()).unwrap();
        assert_eq!(info.sample_rate, rate);
        assert_eq!(chans, vec![l, r], "{rate} Hz round trip");
    }
}

#[test]
fn is_subset_reports_rates_and_block_sizes_the_format_cannot_state() {
    // Rates a frame header can state.
    for rate in [8_000, 44_100, 96_000, 352_800, 384_000, 655_350] {
        assert!(Encoder::new(rate, 2, 16).unwrap().is_subset(), "{rate}");
    }
    // Accepted by `new`, but only STREAMINFO can carry them.
    for rate in [655_351, 768_000, 1_048_575] {
        assert!(!Encoder::new(rate, 2, 16).unwrap().is_subset(), "{rate}");
    }
    // Block size limits: 4608 up to 48 kHz, 16384 above.
    let mut e = Encoder::new(48_000, 2, 16).unwrap();
    e.set_block_size(4608).unwrap();
    assert!(e.is_subset());
    e.set_block_size(4609).unwrap();
    assert!(!e.is_subset());
    let mut e = Encoder::new(96_000, 2, 16).unwrap();
    e.set_block_size(16_384).unwrap();
    assert!(e.is_subset());
    e.set_block_size(16_385).unwrap();
    assert!(!e.is_subset());
}
