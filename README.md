### In The Wild with 25,115 Active Installs
> **In the wild** — [RAG Converter](https://ragconverter.com) uses `rusty_flac` to decode the audio.
> It makes personal and work files AI-readable without them leaving the machine:
> the whole conversion runs as WebAssembly in the browser tab, with nothing
> uploaded and nothing to install.

# rusty_flac

[![crates.io](https://img.shields.io/crates/v/rusty_flac?logo=rust)](https://crates.io/crates/rusty_flac)
[![docs.rs](https://img.shields.io/docsrs/rusty_flac?logo=docsdotrs)](https://docs.rs/rusty_flac)
[![CI](https://github.com/remade-with-rust/rusty_flac/actions/workflows/ci.yml/badge.svg)](https://github.com/remade-with-rust/rusty_flac/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)

**Fast, lossless FLAC encoding and decoding in pure Rust.** No C, no FFI and no
required dependencies.

- **Encodes 2.4–5.3× as fast as the reference `flac -8`** on one core, at close to the
  same file size.
- **Decodes at 1,300–5,500× real time**, about twice as fast as symphonia.
- **Lossless and compatible.** Other FLAC decoders read its files, and it reads theirs.
- **Runs anywhere.** Servers, desktops, WebAssembly and microcontrollers (`no_std`).
- **Free to ship.** Apache-2.0, with no copyleft in the dependency tree.

```sh
cargo add rusty_flac
```

## Performance

One core, whole programs including file access, on one minute of each recording:

| Encoding | Speed against `flac` 1.5.0 | Speed against FFmpeg 8.0.1 | Size against `flac` |
|---|---:|---:|---:|
| CD stereo, level 5 | 1.1–1.5× | 1.7–2.2× | −1.9% to −0.1% |
| CD stereo, level 8 | **2.4–3.5×** | **2.6–3.6×** | −1.0% to +0.6% |
| 96 kHz / 24-bit, level 5 | 1.4× | 1.3× | +1.2% |
| 96 kHz / 24-bit, level 8 | **5.3×** | **2.3×** | +3.9% |

Files are smaller than FFmpeg's in every case, by 0.2% to 1.5%.

| Decoding `flac -8` files | Times real time | vs symphonia 0.5.5 | vs claxon 0.4 | vs FFmpeg 8.0.1 |
|---|---:|---:|---:|---:|
| CD stereo | **2,800–5,500×** | 2.0–2.4× | 2.7–3.4× | 2.6–3.5× |
| 96 kHz / 24-bit | **1,300×** | 2.0× | 2.6× | 3.0× |

<details>
<summary>How this was measured</summary>

The CD clips are guitar, piano, vocals and applause; the 96 kHz clip is a resampled
guitar recording. Every program was pinned to the same core of an x86-64 laptop with
AVX2, under WSL 2, and the programs took turns: 15 rounds for encoding, 20 for decoding
against symphonia and claxon, 9 against FFmpeg. The encoding times include starting
each program, which counts most against FFmpeg. Decoding was timed in-process, and for
FFmpeg as a process less its time to copy the stream. December 2026, version 0.6.0.

</details>

## Encode

```rust
let (left, right) = (vec![0i32; 44_100], vec![0i32; 44_100]);

let mut enc = rusty_flac::Encoder::new(44_100, 2, 16).unwrap();
enc.set_compression_level(8); // 0 (fastest) to 8 (smallest, the default)
enc.push_planar(&[&left, &right]).unwrap();
let flac: Vec<u8> = enc.finish();

let (info, channels) = rusty_flac::decode(&flac).unwrap();
assert_eq!(info.sample_rate, 44_100);
assert_eq!(channels, [left, right]);
```

Samples can also come interleaved (`push_interleaved`) or as bytes (`push_s16le_bytes`,
`push_f32le_bytes`).

**Long recordings** can be written as they arrive, in constant memory:

```rust,no_run
use std::io::{Seek, SeekFrom, Write};

fn record(chunks: impl Iterator<Item = Vec<i32>>) -> std::io::Result<()> {
    let mut enc = rusty_flac::Encoder::new(48_000, 2, 24).unwrap();
    let mut file = std::fs::File::create("out.flac")?;
    // The totals are not known yet and are filled in at the end.
    file.write_all(&enc.stream_info_placeholder().stream_header())?;
    for chunk in chunks {
        enc.push_interleaved(&chunk).unwrap();
        for frame in enc.take_frames() {
            file.write_all(&frame.data)?;
        }
    }
    let (last, info) = enc.finish_frames();
    for frame in last {
        file.write_all(&frame.data)?;
    }
    file.seek(SeekFrom::Start(8))?;
    file.write_all(&info.to_bytes())
}
```

For MP4 or Matroska, each `frame.data` is one packet and `info.metadata_block()` is the
codec configuration. To write many short files, `finish_and_reset` reuses one encoder.

## Decode

`rusty_flac::decode` returns a whole file as one `Vec<i32>` per channel. `Decoder` goes
frame by frame, and can interleave and convert to `i16`, `i32` or `f32` as it goes:

```rust
# let mut enc = rusty_flac::Encoder::new(44_100, 2, 16).unwrap();
# enc.push_interleaved(&[0; 8192]).unwrap();
# let flac = enc.finish();
let mut dec = rusty_flac::Decoder::new(&flac).unwrap();
let mut pcm: Vec<f32> = Vec::new();
while dec.next_frame_interleaved(&mut pcm).unwrap().is_some() {
    // Use `pcm`, then clear it to keep memory constant.
}
```

When a container has already split the stream into packets, use `FrameDecoder`.

## What it supports

| | Encode | Decode |
|---|---|---|
| Bit depth | 8, 16, 24, 32 | 4 to 32 |
| Channels | 1 to 8 | 1 to 8 |
| Prediction | fixed, and LPC to order 12 | fixed, and LPC to order 32 |
| Stereo | left/side, right/side and mid/side, up to 24-bit | all |
| Block size | 16 to 65,535 | any |

It writes audio and the stream header. Tags, cover art and seek tables are not written
yet, and are skipped when decoding.

## Reliability

- **Verified lossless.** Tests encode every kind of content, bit depth, channel count and
  level, and check the result with this decoder and with claxon.
- **Integrity checks.** The decoder verifies both checksums of every frame. The encoder
  writes the MD5 signature that `flac -t` checks.
- **Safe on damaged files.** Corrupt input returns an error. The decoder is fuzzed with
  truncated and bit-flipped streams.
- **The same output everywhere.** AVX2 code is chosen at run time, is tested against
  portable code and writes the same bytes. With the `libm` feature, output is identical
  across platforms.

## Microcontrollers and `no_std`

```toml
[dependencies]
rusty_flac = { version = "0.6", default-features = false, features = ["libm"] }
```

It needs only an allocator. A 4,096-sample mono stream peaks at about 103 KB of heap, a
limit the test suite enforces. On an ESP32-S3, version 0.2.0 encoded 16 kHz mono at 10–17×
real time.

The minimum Rust version is 1.85. CI covers Linux, macOS, Windows, RISC-V and Cortex-M.

## Part of Remade With Rust

`rusty_flac` is the FLAC codec of
**[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**, a pure-Rust
rebuild of FFmpeg with the same command line. More projects are at
**[github.com/Remade-With-Rust](https://github.com/Remade-With-Rust)**.

## License

Apache-2.0. See [LICENSE](LICENSE).

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

**[Mata Network](https://www.mata.network/)** builds sovereign, self-hostable
privacy infrastructure — *"stop sacrificing your privacy for convenience"*:
wallet & identity, a password manager, a contact manager, and a browser
extension that stops your information leaking as you browse.

**Remade With Rust** is our open-source home for the permissively-licensed
building blocks that work depends on — including
[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs) (the
FFmpeg alternative) and [FFAI](https://github.com/Remade-With-Rust/FFAI) (the
AI media toolkit).

→ **[www.mata.network](https://www.mata.network/)**

<!-- /ORG BOILERPLATE -->
