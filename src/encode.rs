//! In-house **FLAC encoder** — lossless, pure Rust, no FFI.
//!
//! Ported from `rff-codec-flac` (built brick by brick; see that crate's
//! `docs/codec-flac-encoder.md` history). The port keeps the *decisions*
//! byte-identical to the original while replacing the primitives underneath:
//! an accumulator bit writer (was bit-by-bit), table CRCs (was bitwise),
//! cached apodization windows (was cos() per sample per subframe), an exact
//! bottom-up sum-merged Rice partition planner (was a full 15-parameter scan
//! per partition per order), and batched MD5 feeding (was per-sample rows).
//!
//! Two ways to drive it:
//!
//! - **Whole stream:** push samples, then [`Encoder::finish`] returns a
//!   complete native FLAC stream — framing, STREAMINFO and MD5 included.
//! - **Streaming:** call [`Encoder::take_frames`] as samples arrive; it
//!   encodes every complete block buffered so far, returns the frames, and
//!   drops those samples, so memory stays at about one block per channel.
//!   [`Encoder::finish_frames`] encodes the tail and returns the final
//!   [`StreamInfo`] (total samples, MD5, frame sizes) to write or patch in.
//!   Containers that carry FLAC (MP4 `dfLa`, Matroska CodecPrivate) take the
//!   frames as packets and the STREAMINFO as configuration.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
#[cfg(all(target_arch = "x86_64", feature = "std"))]
use core::mem::MaybeUninit;

use crate::bitio::BitWriter;
use crate::crc::{crc16, crc8};
use crate::decode::StreamInfo;
use crate::math;
use crate::md5::Md5;

/// Default samples-per-channel per FLAC frame, changed by
/// [`Encoder::set_block_size`]. 4096 is FLAC's usual default; every size is
/// encoded as an explicit 16-bit block size (frame-header block-size code 7).
const BLOCK_SIZE: usize = 4096;
/// The block sizes FLAC allows (STREAMINFO's minimum is 16).
const BLOCK_SIZES: core::ops::RangeInclusive<u32> = 16..=65535;
/// Quantized LPC coefficient precision in bits: 15, the largest the format
/// allows, as libFLAC uses for every depth above 16 bits.
///
/// It was 14. Sharp predictors (high-rate audio, whose top band is nearly
/// empty, reach coefficients of 30-60) lose more to a coarser grid than the
/// extra bit per coefficient costs: at level 8, 96 kHz/24 -3.2% and
/// 384 kHz/24 -4.4%; 48 kHz/16 piano and speech also shrink (-0.45%,
/// -0.13%), 44.1 kHz guitar grows 0.02%. On `flac -8` itself, 14 bits cost
/// 4.4% on the same 96 kHz file.
const LPC_PRECISION: u32 = 15;
/// Highest LPC order searched — subset-compliant.
pub(crate) const LPC_MAX_ORDER: usize = 12;
/// Rice parameters searched. Method 0 (4-bit params) covers k 0..=14; method
/// 1 (Rice2, 5-bit params) extends to k 0..=30 — essential for high-entropy
/// 24-bit residuals, where the optimal parameter sits well above 14.
const RICE_KMAX: usize = 30;
/// Largest parameter expressible in a method-0 (4-bit) partition. 15/31 are
/// the escape codes and are never emitted.
const RICE_KMAX_M0: usize = 14;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Encoder configuration / stream errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// FLAC's channel-assignment field caps independent channels at 8.
    TooManyChannels(u32),
    /// Zero channels.
    NoChannels,
    /// Bits per sample outside the supported 8/16/24/32 set.
    UnsupportedBps(u32),
    /// Sample rate must fit STREAMINFO's 20-bit field and be non-zero.
    BadSampleRate(u32),
    /// push_interleaved got a slice whose length is not a channel multiple.
    RaggedInput,
    /// Block size outside FLAC's 16..=65535.
    BadBlockSize(u32),
    /// A sample does not fit the encoder's bit depth (the offending value).
    SampleOutOfRange(i32),
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EncodeError::TooManyChannels(c) => write!(f, "flac: {c} channels (max 8)"),
            EncodeError::NoChannels => write!(f, "flac: zero channels"),
            EncodeError::UnsupportedBps(b) => write!(f, "flac: unsupported bit depth {b}"),
            EncodeError::BadSampleRate(r) => write!(f, "flac: bad sample rate {r}"),
            EncodeError::RaggedInput => {
                write!(f, "flac: interleaved length not a channel multiple")
            }
            EncodeError::BadBlockSize(b) => write!(f, "flac: bad block size {b}"),
            EncodeError::SampleOutOfRange(v) => {
                write!(f, "flac: sample {v} does not fit the bit depth")
            }
        }
    }
}

impl core::error::Error for EncodeError {}

/// Wiring-audit counters: every decision path in the encoder counts what it
/// chose, so a corpus run can prove no path is silently dead and no fallback
/// is silently hot. Cheap (a few increments per subframe).
#[derive(Debug, Default, Clone)]
pub struct EncodeStats {
    pub frames: u64,
    /// Chosen subframe kinds, over all written subframes.
    pub sub_constant: u64,
    pub sub_verbatim: u64,
    pub sub_fixed: u64,
    pub sub_lpc: u64,
    /// Stereo channel assignments chosen (stereo streams only).
    pub stereo_independent: u64,
    pub stereo_left_side: u64,
    pub stereo_right_side: u64,
    pub stereo_mid_side: u64,
    /// LPC machinery health.
    pub lpc_quantize_failed: u64,
    pub lpc_levinson_exhausted: u64,
    pub lpc_window_second_won: u64,
    /// Histogram of chosen partition orders (0..=8).
    pub partition_orders: [u64; 9],
    /// Fixed-predictor orders chosen (0..=4).
    pub fixed_orders: [u64; 5],
    /// Subframes that shifted out trailing zero bits (wasted-bits path).
    pub sub_wasted_bits: u64,
}

/// Reusable analysis buffers owned by the encoder: the hot per-subframe
/// scratch is allocated once and reused for the encoder's life instead of
/// once per call. On `std` this is what the former thread-local pools did; on
/// `no_std` (no thread-locals) it is the only reuse mechanism, and it is what
/// makes a per-block encode on a small heap affordable. Cleared, never
/// truncated in a way that changes an output byte.
#[derive(Default)]
struct EncodeScratch {
    /// One word buffer shared by the largest analysis stages, which never run
    /// at the same time (see [`zeroed`] for the ones with smaller words): `autocorrelation`'s windowed products (f64 bit
    /// patterns, one per sample) and `plan_partitions`' Rice sums (one row of
    /// `stride` shifted sums per finest partition, `stride` stopping at the
    /// residual's top bit). Shared, the encoder's peak holds the larger of the
    /// two instead of both.
    words: Vec<u64>,
    /// `autocorrelation` output, lags `0..=max_order`.
    autoc: Vec<f64>,
    /// `plan_partitions` per-level Rice parameters for the two coding methods
    /// (transient within a plan; the winner is copied out).
    ks0: Vec<u32>,
    ks1: Vec<u32>,
}

/// One encoded FLAC frame, as [`Encoder::take_frames`] and
/// [`Encoder::finish_frames`] return them: a complete frame (header,
/// subframes, CRC-16), ready to write after the stream header or to hand to a
/// container as one packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedFrame {
    /// The frame bytes.
    pub data: Vec<u8>,
    /// Index of the frame's first sample (per channel) in the stream: its
    /// timestamp in samples.
    pub first_sample: u64,
    /// Samples per channel in the frame (the block size; the last frame may
    /// be shorter).
    pub samples: u32,
}

/// What [`Encoder::take_frames`] has emitted so far.
struct Streaming {
    /// Block size of every frame emitted (fixed once the first is out: FLAC's
    /// fixed-blocksize stream cannot change it mid-stream).
    block_size: usize,
    frame_number: u64,
    /// Samples per channel already emitted.
    samples: u64,
    /// MD5 of the emitted samples, in STREAMINFO's byte layout.
    md5: Md5,
    min_frame: u32,
    max_frame: u32,
    /// Frame writer, reused across calls.
    bw: BitWriter,
}

/// A pure-Rust FLAC encoder. Feed planar or interleaved `i32` samples at the
/// configured bit depth, then [`Encoder::finish`] returns the complete stream
/// — or stream it with [`Encoder::take_frames`] / [`Encoder::finish_frames`].
pub struct Encoder {
    sample_rate: u32,
    channels: usize,
    bps: u32,
    max_lpc_order: usize,
    block_size: usize,
    chans: Vec<Vec<i32>>,
    stats: EncodeStats,
    scratch: EncodeScratch,
    /// LPC windows for the last block size seen; kept across streams by
    /// [`Encoder::finish_and_reset`].
    wins: WindowCache,
    /// Set by the first [`Encoder::take_frames`].
    streaming: Option<Box<Streaming>>,
}

impl Encoder {
    pub fn new(sample_rate: u32, channels: u32, bits_per_sample: u32) -> Result<Self, EncodeError> {
        if channels == 0 {
            return Err(EncodeError::NoChannels);
        }
        if channels > 8 {
            return Err(EncodeError::TooManyChannels(channels));
        }
        if !matches!(bits_per_sample, 8 | 16 | 24 | 32) {
            return Err(EncodeError::UnsupportedBps(bits_per_sample));
        }
        if sample_rate == 0 || sample_rate >= (1 << 20) {
            return Err(EncodeError::BadSampleRate(sample_rate));
        }
        Ok(Encoder {
            sample_rate,
            channels: channels as usize,
            bps: bits_per_sample,
            max_lpc_order: LPC_MAX_ORDER,
            block_size: BLOCK_SIZE,
            chans: vec![Vec::new(); channels as usize],
            stats: EncodeStats::default(),
            scratch: EncodeScratch::default(),
            wins: WindowCache::default(),
            streaming: None,
        })
    }

    /// Whether the stream this encoder writes stays in the FLAC Subset (RFC
    /// 9639 section 7), as far as the settings decide it: the sample rate
    /// must be one a frame header can state (whole kHz up to 255, any rate
    /// up to 65,535 Hz, or tens of Hz up to 655,350 Hz; other rates are
    /// accepted by [`Encoder::new`] but can only be signalled in STREAMINFO),
    /// and the block size at most 16384, or 4608 up to 48 kHz. Encoder
    /// settings other than these (LPC order, partition order) never leave
    /// the Subset.
    pub fn is_subset(&self) -> bool {
        let max_block = if self.sample_rate <= 48_000 {
            4608
        } else {
            16_384
        };
        sample_rate_code(self.sample_rate).0 != 0 && self.block_size <= max_block
    }

    /// `0..=8`, the ffmpeg/libFLAC-style speed-vs-ratio knob (maps onto the max
    /// LPC order searched).
    pub fn set_compression_level(&mut self, level: u32) {
        // Levels 0-2 analyse one window, not two: the second window's
        // autocorrelation, its estimate and (when it is close) its
        // realization are the cost that made these levels nearly as slow as
        // level 5 while producing identical output to one another.
        self.wins.single = level <= 2;
        self.max_lpc_order = if level <= 2 {
            4
        } else if level <= 5 {
            8
        } else {
            12
        };
    }

    /// Samples per channel in every frame but the last, `16..=65535`
    /// (default 4096). Once [`Encoder::take_frames`] has emitted a frame the
    /// stream's block size is fixed, and a later call only affects the next
    /// stream (after [`Encoder::finish_and_reset`]). Sizes above 4608 leave FLAC's streamable subset (above
    /// 16384 for sample rates over 48 kHz). Only 4096 reads its LPC windows
    /// from a static table; any other size builds them (16/24-bit and 32-bit
    /// alike) once and keeps them, across streams too with
    /// [`Encoder::finish_and_reset`].
    pub fn set_block_size(&mut self, block_size: u32) -> Result<(), EncodeError> {
        if !BLOCK_SIZES.contains(&block_size) {
            return Err(EncodeError::BadBlockSize(block_size));
        }
        self.block_size = block_size as usize;
        Ok(())
    }

    /// Reject samples outside `-2^(bps-1)..2^(bps-1)`: they cannot be coded
    /// at this depth, and a decoder would see a different stream than the one
    /// the MD5 was taken over. Nothing is buffered when this fails.
    fn check_range(&self, samples: &[i32]) -> Result<(), EncodeError> {
        if self.bps >= 32 {
            return Ok(());
        }
        let (lo, hi) = (-(1i32 << (self.bps - 1)), (1i32 << (self.bps - 1)) - 1);
        let (min, max) = samples
            .iter()
            .fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        if min < lo {
            return Err(EncodeError::SampleOutOfRange(min));
        }
        if max > hi {
            return Err(EncodeError::SampleOutOfRange(max));
        }
        Ok(())
    }

    /// Append interleaved samples (len must be a channel multiple, each
    /// sample within the encoder's bit depth).
    pub fn push_interleaved(&mut self, samples: &[i32]) -> Result<(), EncodeError> {
        let ch = self.channels;
        if samples.len() % ch != 0 {
            return Err(EncodeError::RaggedInput);
        }
        self.check_range(samples)?;
        // Nothing to add. (The multichannel loop below indexed `samples[c..]`,
        // which panicked on an empty slice for channels past the first.)
        if samples.is_empty() {
            return Ok(());
        }
        if ch == 1 {
            self.chans[0].extend_from_slice(samples);
            return Ok(());
        }
        let n = samples.len() / ch;
        if ch == 2 {
            // Whole frames through `chunks_exact` into reserved space: no
            // capacity check per sample, one pass. `step_by` over the flat
            // slice walked it once per channel, a sample at a time.
            let [l, r] = &mut self.chans[..] else {
                unreachable!("two channels")
            };
            // One pass over the frames writes both channels' reserved tails.
            let (l0, r0) = (l.len(), r.len());
            l.reserve(n);
            r.reserve(n);
            for ((a, b), f) in l.spare_capacity_mut()[..n]
                .iter_mut()
                .zip(&mut r.spare_capacity_mut()[..n])
                .zip(samples.chunks_exact(2))
            {
                a.write(f[0]);
                b.write(f[1]);
            }
            // SAFETY: the loop initialized the `n` slots past each old length.
            unsafe {
                l.set_len(l0 + n);
                r.set_len(r0 + n);
            }
            return Ok(());
        }
        for (c, chan) in self.chans.iter_mut().enumerate() {
            chan.reserve(n);
            chan.extend(samples[c..].iter().step_by(ch));
        }
        Ok(())
    }

    /// Append interleaved little-endian s16 PCM bytes (the WAV `data` layout)
    /// in one pass — no intermediate i32 buffer needed by the caller.
    pub fn push_s16le_bytes(&mut self, bytes: &[u8]) -> Result<(), EncodeError> {
        let ch = self.channels;
        if bytes.len() % (2 * ch) != 0 {
            return Err(EncodeError::RaggedInput);
        }
        // Below 16 bits a 16-bit sample may not fit: refuse before buffering.
        if self.bps < 16 {
            for c in bytes.chunks_exact(2) {
                self.check_range(&[i16::from_le_bytes([c[0], c[1]]) as i32])?;
            }
        }
        let frames = bytes.len() / (2 * ch);
        for chan in self.chans.iter_mut() {
            chan.reserve(frames);
        }
        match ch {
            1 => {
                self.chans[0].extend(
                    bytes
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32),
                );
            }
            2 => {
                let (l, r) = self.chans.split_at_mut(1);
                for c in bytes.chunks_exact(4) {
                    l[0].push(i16::from_le_bytes([c[0], c[1]]) as i32);
                    r[0].push(i16::from_le_bytes([c[2], c[3]]) as i32);
                }
            }
            _ => {
                for row in bytes.chunks_exact(2 * ch) {
                    for (c, chan) in self.chans.iter_mut().enumerate() {
                        chan.push(i16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as i32);
                    }
                }
            }
        }
        Ok(())
    }

    /// Append interleaved little-endian f32 PCM bytes, quantized onto this
    /// encoder's `bits_per_sample` grid (round-half-away, clamped) — the
    /// float-input convention shared with ffmpeg's flac encoder.
    pub fn push_f32le_bytes(&mut self, bytes: &[u8]) -> Result<(), EncodeError> {
        let ch = self.channels;
        if bytes.len() % (4 * ch) != 0 {
            return Err(EncodeError::RaggedInput);
        }
        let scale = (1i64 << (self.bps - 1)) as f32;
        let frames = bytes.len() / (4 * ch);
        for chan in self.chans.iter_mut() {
            chan.reserve(frames);
        }
        let quant = |c: &[u8]| -> i32 {
            let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            math::roundf(s * scale).clamp(-scale, scale - 1.0) as i32
        };
        match ch {
            1 => self.chans[0].extend(bytes.chunks_exact(4).map(quant)),
            2 => {
                let (l, r) = self.chans.split_at_mut(1);
                for c in bytes.chunks_exact(8) {
                    l[0].push(quant(&c[0..4]));
                    r[0].push(quant(&c[4..8]));
                }
            }
            _ => {
                for row in bytes.chunks_exact(4 * ch) {
                    for (c, chan) in self.chans.iter_mut().enumerate() {
                        chan.push(quant(&row[c * 4..c * 4 + 4]));
                    }
                }
            }
        }
        Ok(())
    }

    /// Append per-channel (planar) samples; all planes must be equal length.
    pub fn push_planar(&mut self, planes: &[&[i32]]) -> Result<(), EncodeError> {
        if planes.len() != self.channels {
            return Err(EncodeError::RaggedInput);
        }
        let n = planes[0].len();
        if planes.iter().any(|p| p.len() != n) {
            return Err(EncodeError::RaggedInput);
        }
        for plane in planes {
            self.check_range(plane)?;
        }
        for (chan, plane) in self.chans.iter_mut().zip(planes) {
            chan.extend_from_slice(plane);
        }
        Ok(())
    }

    /// Encode all buffered samples into a complete native FLAC stream.
    ///
    /// After [`Encoder::take_frames`] this returns the stream header (with the
    /// final STREAMINFO) followed by the frames not yet taken; the frames
    /// already taken sit between the two. Streaming callers usually want
    /// [`Encoder::finish_frames`] instead.
    pub fn finish(mut self) -> Vec<u8> {
        self.encode_stream()
    }

    /// STREAMINFO as it stands before encoding: the format and nominal block
    /// size, with the totals unknown (total samples 0, MD5 zero, frame sizes
    /// 0), which the format allows. A streaming writer puts
    /// [`StreamInfo::stream_header`] of this in front of the first frame, and
    /// when it can seek, overwrites the 34 bytes at offset 8 with
    /// [`StreamInfo::to_bytes`] of [`Encoder::finish_frames`]'s final one —
    /// what libFLAC does.
    pub fn stream_info_placeholder(&self) -> StreamInfo {
        let bs = self
            .streaming
            .as_ref()
            .map_or(self.block_size, |s| s.block_size) as u32;
        StreamInfo {
            min_block_size: bs,
            max_block_size: bs,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: self.sample_rate,
            channels: self.channels as u32,
            bits_per_sample: self.bps,
            total_samples: 0,
            md5: [0; 16],
        }
    }

    /// Streaming: encode every complete block buffered so far and return the
    /// frames, in order. The samples they cover are dropped from the buffer
    /// (and folded into the running MD5), so a caller that pushes and takes
    /// in turn holds about one block per channel, however long the stream.
    /// Fewer than one block buffered returns nothing; the remainder waits for
    /// more samples or for [`Encoder::finish_frames`].
    ///
    /// The frames are byte-identical to the ones [`Encoder::finish`] would
    /// have written for the same samples.
    pub fn take_frames(&mut self) -> Vec<EncodedFrame> {
        let n = self.chans.first().map_or(0, |c| c.len());
        let bs = self.stream_state().block_size;
        let full = n / bs * bs;
        self.encode_range(full, bs)
    }

    /// Streaming: encode what is still buffered (the final, possibly short,
    /// frame) and return those frames with the final STREAMINFO — total
    /// samples, MD5 and the smallest and largest frame across the whole
    /// stream. Write it with [`StreamInfo::stream_header`] (or patch it in at
    /// offset 8), or hand it to a container: [`StreamInfo::metadata_block`]
    /// is the `dfLa` / CodecPrivate block.
    pub fn finish_frames(mut self) -> (Vec<EncodedFrame>, StreamInfo) {
        self.finish_streaming()
    }

    /// Encode the rest, close the streaming state, return the last frames
    /// and the final STREAMINFO.
    fn finish_streaming(&mut self) -> (Vec<EncodedFrame>, StreamInfo) {
        let n = self.chans.first().map_or(0, |c| c.len());
        let bs = self.stream_state().block_size;
        let frames = self.encode_range(n, bs);
        let st = self.streaming.take().expect("stream_state set it");
        let (min_frame, max_frame) = if st.frame_number == 0 {
            (0, 0)
        } else {
            (st.min_frame, st.max_frame)
        };
        let info = StreamInfo {
            min_block_size: bs as u32,
            max_block_size: bs as u32,
            min_frame_size: min_frame,
            max_frame_size: max_frame,
            sample_rate: self.sample_rate,
            channels: self.channels as u32,
            bits_per_sample: self.bps,
            total_samples: st.samples,
            md5: st.md5.finalize(),
        };
        (frames, info)
    }

    /// The streaming state, created (and the block size fixed) on first use.
    fn stream_state(&mut self) -> &mut Streaming {
        let (bs, ch, bytes) = (self.block_size, self.channels, (self.bps / 8) as usize);
        self.streaming.get_or_insert_with(|| {
            Box::new(Streaming {
                block_size: bs,
                frame_number: 0,
                samples: 0,
                md5: Md5::new(),
                min_frame: u32::MAX,
                max_frame: 0,
                bw: BitWriter::with_capacity(bs * ch * bytes + 64 + BitWriter::SLACK),
            })
        })
    }

    /// Encode the first `end` buffered samples as frames of `bs` (the last
    /// one shorter when `end` is not a multiple), fold them into the MD5 and
    /// drop them from the buffer.
    fn encode_range(&mut self, end: usize, bs: usize) -> Vec<EncodedFrame> {
        if end == 0 {
            return Vec::new();
        }
        let bps = self.bps;
        let mut st = self.streaming.take().expect("stream_state set it");
        let mut wins = core::mem::take(&mut self.wins);
        wins.wide = bps > 24;
        let mut frames = Vec::with_capacity(end.div_ceil(bs));
        let mut start = 0usize;
        while start < end {
            let len = (end - start).min(bs);
            wins.ensure(len, bs);
            self.encode_frame(st.frame_number, start, len, bps, &wins, &mut st.bw);
            let data = st.bw.bytes().to_vec();
            st.min_frame = st.min_frame.min(data.len() as u32);
            st.max_frame = st.max_frame.max(data.len() as u32);
            frames.push(EncodedFrame {
                data,
                first_sample: st.samples + start as u64,
                samples: len as u32,
            });
            st.frame_number += 1;
            self.stats.frames += 1;
            start += len;
        }
        self.wins = wins;
        self.feed_md5(&mut st.md5, 0, end);
        st.samples += end as u64;
        for chan in &mut self.chans {
            chan.drain(..end);
        }
        self.streaming = Some(st);
        frames
    }

    /// Like [`Encoder::finish`], but also returns the wiring-audit counters.
    pub fn finish_with_stats(mut self) -> (Vec<u8>, EncodeStats) {
        let out = self.encode_stream();
        let stats = core::mem::take(&mut self.stats);
        (out, stats)
    }

    /// Encode all buffered samples into a complete FLAC stream, then start the
    /// next stream on this same encoder (same format and level, counters
    /// reset). The output is byte-identical to [`Encoder::finish`] on a fresh
    /// encoder; what carries over is memory: the sample and analysis buffers
    /// keep their capacity, and the LPC windows of a short final block are
    /// kept, so a caller that closes a stream per chunk stops rebuilding them
    /// (`libm::cos` per taper sample — a soft-float call on chips without an
    /// f64 FPU) and stops re-allocating its scratch on every chunk. The price
    /// is that those buffers stay allocated between chunks.
    pub fn finish_and_reset(&mut self) -> Vec<u8> {
        let out = self.encode_stream();
        for chan in &mut self.chans {
            chan.clear();
        }
        self.stats = EncodeStats::default();
        self.streaming = None;
        out
    }

    /// MD5 of the unencoded audio: interleaved samples, little-endian, at the
    /// coded bit depth — FLAC's STREAMINFO integrity signature.
    fn compute_md5(&self) -> [u8; 16] {
        let mut md5 = Md5::new();
        let n = self.chans.first().map_or(0, |c| c.len());
        self.feed_md5(&mut md5, 0, n);
        md5.finalize()
    }

    /// Feed buffered samples `from..to` into `md5` in STREAMINFO's layout.
    fn feed_md5(&self, md5: &mut Md5, from: usize, to: usize) {
        let bytes_per = (self.bps / 8) as usize;
        let n = to;
        let ch = self.channels;
        // Batch: build interleaved LE rows for a run of frames, hash per chunk.
        const CHUNK_FRAMES: usize = 16 * 1024;
        // Reserve for the first (often only) chunk, not the full CHUNK_FRAMES:
        // a short block used a 32 KiB transient here where 1 KiB sufficed —
        // material on a small no_std heap. resize() still grows it for a long
        // stream, so the per-chunk hashing is unchanged.
        let mut buf: Vec<u8> = Vec::with_capacity(CHUNK_FRAMES.min(n - from) * ch * bytes_per);
        let mut i = from;
        while i < n {
            let end = (i + CHUNK_FRAMES).min(n);
            buf.resize((end - i) * ch * bytes_per, 0);
            match (bytes_per, ch) {
                // The hot shapes fill a preallocated chunk (no per-sample
                // Vec bookkeeping); the rest go generic.
                (2, 1) => {
                    let a = &self.chans[0][i..end];
                    for (out, &v) in buf.chunks_exact_mut(2).zip(a) {
                        out.copy_from_slice(&(v as i16).to_le_bytes());
                    }
                }
                (2, 2) => {
                    // One packed little-endian store per stereo frame (two
                    // 2-byte copies before), which the compiler vectorizes.
                    let (l, r) = (&self.chans[0][i..end], &self.chans[1][i..end]);
                    for ((out, &a), &b) in buf.chunks_exact_mut(4).zip(l).zip(r) {
                        let w = (a as u16 as u32) | ((b as u16 as u32) << 16);
                        out.copy_from_slice(&w.to_le_bytes());
                    }
                }
                (3, 2) => {
                    // Both 24-bit samples of a frame packed into one 48-bit
                    // value and written as six bytes in one copy.
                    let (l, r) = (&self.chans[0][i..end], &self.chans[1][i..end]);
                    for ((out, &a), &b) in buf.chunks_exact_mut(6).zip(l).zip(r) {
                        let w =
                            (a as u32 & 0xff_ffff) as u64 | ((b as u32 & 0xff_ffff) as u64) << 24;
                        out.copy_from_slice(&w.to_le_bytes()[..6]);
                    }
                }
                _ => {
                    for (j, out) in buf.chunks_exact_mut(ch * bytes_per).enumerate() {
                        for c in 0..ch {
                            out[c * bytes_per..(c + 1) * bytes_per]
                                .copy_from_slice(&self.chans[c][i + j].to_le_bytes()[..bytes_per]);
                        }
                    }
                }
            }
            md5.update(&buf);
            i = end;
        }
    }

    fn encode_stream(&mut self) -> Vec<u8> {
        if self.streaming.is_some() {
            return self.encode_stream_after_take();
        }
        // RUSTY_FLAC_TIMING=1 with the `profile` feature: print coarse stage
        // shares to stderr (a measurement tool; a shipped build never reads
        // the environment or prints).
        #[cfg(feature = "profile")]
        let timing = std::env::var_os("RUSTY_FLAC_TIMING").is_some();
        #[cfg(feature = "profile")]
        let t0 = std::time::Instant::now();
        let n = self.chans.first().map_or(0, |c| c.len());
        let bps = self.bps;

        // Whole-stream output estimate: raw size is the ceiling for lossless.
        let raw = n * self.channels * (bps as usize / 8);
        let mut frames: Vec<u8> = Vec::with_capacity(raw / 2 + 4096);
        let (mut min_fs, mut max_fs) = (u32::MAX, 0u32);
        let mut frame_number = 0u64;
        let mut start = 0usize;
        let mut wins = core::mem::take(&mut self.wins);
        wins.wide = bps > 24;
        // One frame writer, reused (cleared) for every frame instead of a
        // fresh allocation per frame. Sized to the raw ceiling of the largest
        // (first) block — blocks are non-increasing, and a lossless frame
        // never exceeds raw — so it never reallocates.
        let first_bs = n.min(self.block_size);
        let mut frame_bw = BitWriter::with_capacity(
            first_bs * self.channels * (bps as usize / 8) + 64 + BitWriter::SLACK,
        );
        while start < n {
            let bs = (n - start).min(self.block_size);
            wins.ensure(bs, self.block_size);
            self.encode_frame(frame_number, start, bs, bps, &wins, &mut frame_bw);
            let flen = frame_bw.bytes().len() as u32;
            min_fs = min_fs.min(flen);
            max_fs = max_fs.max(flen);
            frames.extend_from_slice(frame_bw.bytes());
            start += bs;
            frame_number += 1;
            self.stats.frames += 1;
        }
        self.wins = wins;
        if frames.is_empty() {
            min_fs = 0;
            max_fs = 0;
        }

        #[cfg(feature = "profile")]
        let t_frames = t0.elapsed();
        #[cfg(feature = "profile")]
        let t1 = std::time::Instant::now();

        // STREAMINFO (34 bytes). Block sizes are the NOMINAL blocking (the
        // spec's min/max exclude the final short block, and requires >= 16 —
        // a 5-sample stream still declares its nominal block size, like libFLAC).
        let mut si = BitWriter::with_capacity(34);
        si.write_bits(self.block_size as u64, 16);
        si.write_bits(self.block_size as u64, 16);
        si.write_bits(min_fs as u64, 24);
        si.write_bits(max_fs as u64, 24);
        si.write_bits(self.sample_rate as u64, 20);
        si.write_bits((self.channels as u64) - 1, 3);
        si.write_bits((bps as u64) - 1, 5);
        si.write_bits(n as u64, 36);
        for &byte in &self.compute_md5() {
            si.write_bits(byte as u64, 8);
        }
        let si = si.into_bytes();
        #[cfg(feature = "profile")]
        if timing {
            eprintln!(
                "rusty_flac timing: frames {:.1} ms, md5+streaminfo {:.1} ms",
                t_frames.as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3
            );
        }

        let mut stream = Vec::with_capacity(4 + 4 + si.len() + frames.len());
        stream.extend_from_slice(b"fLaC");
        // Metadata block header: last-block=1, type=0 (STREAMINFO), length=34.
        stream.push(0x80);
        let len = si.len() as u32;
        stream.extend_from_slice(&[(len >> 16) as u8, (len >> 8) as u8, len as u8]);
        stream.extend_from_slice(&si);
        stream.extend_from_slice(&frames);
        stream
    }

    /// [`Encoder::finish`] after [`Encoder::take_frames`]: the final stream
    /// header, then the frames not yet taken.
    fn encode_stream_after_take(&mut self) -> Vec<u8> {
        let (frames, info) = self.finish_streaming();
        let mut out = info.stream_header();
        for f in frames {
            out.extend_from_slice(&f.data);
        }
        out
    }

    fn encode_frame(
        &mut self,
        frame_number: u64,
        start: usize,
        bs: usize,
        bps: u32,
        wins: &WindowCache,
        bw: &mut BitWriter,
    ) {
        // Decide the channel layout: stereo picks the cheapest decorrelation
        // mode; mono / multichannel code each channel independently.
        //
        // Every subframe borrows its samples straight out of `self.chans`
        // instead of copying them: the channel buffers are taken into
        // `held_chans` for the duration of the frame (so the borrows are of a
        // local, disjoint from `self.stats`/`self.scratch`) and restored after
        // the frame is written. Stereo's mid and side are computed, so those
        // subframes own their samples (`Cow::Owned`, moved, not copied).
        let sample_rate = self.sample_rate;
        let held_chans: Vec<Vec<i32>> = core::mem::take(&mut self.chans);
        let (assignment, subframes): (u64, Vec<Subframe<'_>>) = if self.channels == 2 && bps <= 24 {
            // Borrowed from the held channels, so a chosen left or right arm
            // is handed back as a borrow rather than a copy.
            let (assignment, subs) = decide_stereo(
                &held_chans[0][start..start + bs],
                &held_chans[1][start..start + bs],
                bps,
                self.max_lpc_order,
                wins,
                &mut self.stats,
                &mut self.scratch,
            );
            match assignment {
                1 => self.stats.stereo_independent += 1,
                8 => self.stats.stereo_left_side += 1,
                9 => self.stats.stereo_right_side += 1,
                _ => self.stats.stereo_mid_side += 1,
            }
            (assignment, subs)
        } else {
            let max_lpc_order = self.max_lpc_order;
            let seg_windows = wide_seg_windows(max_lpc_order);
            let chans = &held_chans;
            let stats = &mut self.stats;
            let scratch = &mut self.scratch;
            let subs = (0..chans.len())
                .map(|c| {
                    let arm = ArmInput::prepare(&chans[c][start..start + bs], bps);
                    let choice = if bps > 24 {
                        analyze_wide(&arm, max_lpc_order, seg_windows, wins, stats, scratch)
                    } else {
                        analyze_subframe(&arm, max_lpc_order, wins, stats, scratch)
                    };
                    let ebps = arm.ebps;
                    (arm.into_cow(), ebps, choice)
                })
                .collect();
            ((chans.len() as u64) - 1, subs)
        };

        // The frame writer is owned by the caller and cleared here, so a whole
        // stream reuses one buffer instead of allocating one per frame.
        bw.clear();
        // --- frame header ---
        bw.write_bits(0x3FFE, 14); // sync
        bw.write_bits(0, 1); // reserved (mandatory 0)
        bw.write_bits(0, 1); // blocking strategy: fixed block size
        bw.write_bits(7, 4); // block-size code 7 => explicit 16-bit (bs-1) below
        let (sr_code, sr_extra) = sample_rate_code(sample_rate);
        bw.write_bits(sr_code, 4); // explicit, so the stream stays in the FLAC Subset
        bw.write_bits(assignment, 4); // 0/1..7 = independent, 8/9/10 = L-S / R-S / M-S
        bw.write_bits(sample_size_code(bps), 3);
        bw.write_bits(0, 1); // reserved (mandatory 0)
        write_utf8(&mut *bw, frame_number);
        bw.write_bits((bs as u64) - 1, 16); // block size - 1
        if let Some((value, bits)) = sr_extra {
            bw.write_bits(value, bits); // uncommon sample rate (codes 12-14)
        }
        let hcrc = crc8(bw.bytes());
        bw.write_bits(hcrc as u64, 8);

        // --- subframes (each at its own bit depth; side channels use bps+1) ---
        for (samples, sf_bps, choice) in &subframes {
            write_subframe_from(&mut *bw, samples, *sf_bps, choice, &mut self.stats);
        }

        // --- frame footer: pad to byte, then CRC-16 of the whole frame ---
        bw.align_to_byte();
        let fcrc = crc16(bw.bytes());
        bw.write_bits(fcrc as u64, 16);
        // The subframes (and their borrow of held_chans) are written; restore
        // the channel buffers taken for the frame. The frame bytes stay in
        // `bw` for the caller to copy out.
        self.chans = held_chans;
    }
}

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

/// The two apodization windows tried per LPC candidate (Tukey, `alpha` 0.5
/// and 0.2).
const WINDOW_ALPHAS: [f64; 2] = [0.5, 0.2];

/// Window values are Q15 integers: `w` in `[0, 1]` is `round(w · 2^15)`, so
/// the flat middle (exactly 1.0) is `1 << 15` and windowing is an integer
/// multiply — the autocorrelation that follows is exact integer arithmetic.
const WIN_Q: u32 = 15;

/// The wide path's window scale. Q15 rounding error multiplies the signal by
/// noise near 2^-16 in the tapers, a broadband floor about 100 dB under the
/// signal; oversampled content (an empty band above the original
/// bandwidth) needs a predictor that sees far deeper than that. Q30: a
/// 31-bit sample times a Q30 window is below 2^61, still exact in i64.
const WIDE_WIN_Q: u32 = 30;

/// A Tukey window held as its two cosine tapers (Q15): `head` covers samples
/// `0..head.len()`, `tail` the last `tail.len()`, and every sample between
/// them is exactly `1 << WIN_Q` — so it is never stored.
#[derive(Clone, Copy)]
struct Window<'a, T = u16> {
    head: &'a [T],
    tail: &'a [T],
}

/// A window value's integer type and its fixed-point scale: Q15 `u16` on the
/// narrow path, Q30 `u32` on the wide one.
trait TaperWord: Copy {
    /// Fractional bits: the flat middle is `1 << Q`.
    const Q: u32;
    fn widen(self) -> i64;
}

impl TaperWord for u16 {
    const Q: u32 = WIN_Q;
    #[inline(always)]
    fn widen(self) -> i64 {
        self as i64
    }
}

impl TaperWord for u32 {
    const Q: u32 = WIDE_WIN_Q;
    #[inline(always)]
    fn widen(self) -> i64 {
        self as i64
    }
}

/// Owned tapers of one window, for a block size with no static table.
struct Tapers<T = u16> {
    head: Vec<T>,
    tail: Vec<T>,
}

impl<T> Default for Tapers<T> {
    fn default() -> Self {
        Tapers {
            head: Vec::new(),
            tail: Vec::new(),
        }
    }
}

impl<T> Tapers<T> {
    fn view(&self) -> Window<'_, T> {
        Window {
            head: &self.head,
            tail: &self.tail,
        }
    }
}

/// Segments of a block the wide path's extra windows are built from:
/// `(d, i, j)` is samples `n·i/d .. n·j/d`, each under its own Tukey window
/// ([`PIECE_ALPHA`]). A window that is zero outside a segment has the
/// autocorrelation of that segment alone, so partial-Tukey windows need no new
/// window type; and for lags shorter than a gap between two segments no
/// product straddles it, so a punchout window's autocorrelation is the sum of
/// its pieces'.
const PIECES: [(usize, usize, usize); 7] = [
    (2, 0, 1),
    (2, 1, 2),
    (3, 0, 1),
    (3, 1, 2),
    (3, 2, 3),
    (3, 1, 3),
    (3, 0, 2),
];

/// The wide path's extra windows, as the [`PIECES`] each sums: partial
/// Tukey (2) and (3) (libFLAC's `partial_tukey`), then punchout Tukey (3)
/// (the block with one third cut out).
const SEG_WINDOWS: [&[usize]; 8] = [&[0], &[1], &[2], &[3], &[4], &[5], &[2, 4], &[6]];

/// Taper fraction of each piece's own Tukey window: fully tapered (Hann).
/// On a 384 kHz / 32-bit track, 0.5 gave +0.6% and 0.25 +1.6% larger output.
const PIECE_ALPHA: f64 = 1.0;

/// Smallest block the extra windows are tried on (a third of it is the
/// shortest piece, which must hold far more samples than the LPC order).
const SEG_MIN_BLOCK: usize = 256;

/// The wide path's windows for one block size, all in Q30
/// ([`WIDE_WIN_Q`]): the two full-block Tukey windows ([`WINDOW_ALPHAS`])
/// and, for blocks of at least [`SEG_MIN_BLOCK`], the [`PIECES`]. Built at
/// run time (once per block size), so unlike the narrow path's static
/// full-block table they follow the build's `cos`; `--features libm` makes
/// them identical everywhere.
#[derive(Default)]
struct WideWindows {
    /// Block size this set is for (0: none).
    n: usize,
    full: [Tapers<u32>; 2],
    /// Empty below [`SEG_MIN_BLOCK`].
    pieces: Vec<Tapers<u32>>,
}

impl WideWindows {
    fn build(&mut self, n: usize) {
        self.n = n;
        for (t, &alpha) in self.full.iter_mut().zip(&WINDOW_ALPHAS) {
            *t = tukey_tapers_q(n, alpha, q30);
        }
        self.pieces.clear();
        if n >= SEG_MIN_BLOCK {
            for &(d, i, j) in &PIECES {
                let len = n * j / d - n * i / d;
                self.pieces.push(tukey_tapers_q(len, PIECE_ALPHA, q30));
            }
        }
    }
}

/// The windows for the current block size. A [`BLOCK_SIZE`] block reads a
/// static table; the nominal block size set by [`Encoder::set_block_size`]
/// and a stream's short final block each build and keep their own tapers.
#[derive(Default)]
struct WindowCache {
    /// Block size the windows are currently for.
    n: usize,
    /// `n` is the stream's nominal block size (every block but a short last).
    full: bool,
    /// Block size `nominal` was built for (0: none): a nominal block size
    /// other than [`BLOCK_SIZE`], which has no static table.
    nominal_n: usize,
    nominal: [Tapers; 2],
    /// Block size `short` was built for (0: none). Kept apart from `n`, so a
    /// stream's full blocks do not evict its short tail's tapers — the next
    /// stream of the same length reuses them.
    short_n: usize,
    short: [Tapers; 2],
    /// Levels 0-2: analyse with the first window only (see
    /// `set_compression_level`). False -- both windows -- by default.
    single: bool,
    /// Wide path only (32-bit streams): the [`WideWindows`] for full blocks
    /// and for the short final block.
    wide: bool,
    wide_full: WideWindows,
    wide_short: WideWindows,
    /// Taper builds, for the reuse test: a cache that misses is otherwise
    /// invisible, the output being byte-identical either way.
    #[cfg(test)]
    builds: usize,
}

impl WindowCache {
    /// Make the windows for an `n`-sample block of a stream framed at
    /// `nominal` samples.
    fn ensure(&mut self, n: usize, nominal: usize) {
        self.n = n;
        self.full = n == nominal;
        let (built_n, tapers) = if self.full {
            (&mut self.nominal_n, &mut self.nominal)
        } else {
            (&mut self.short_n, &mut self.short)
        };
        if n != BLOCK_SIZE && *built_n != n {
            *built_n = n;
            #[cfg(test)]
            {
                self.builds += 1;
            }
            for (slot, &alpha) in tapers.iter_mut().zip(&WINDOW_ALPHAS) {
                *slot = tukey_tapers(n, alpha);
            }
        }
        if self.wide {
            let set = if self.full {
                &mut self.wide_full
            } else {
                &mut self.wide_short
            };
            if set.n != n {
                set.build(n);
            }
        }
    }

    /// The wide path's windows for the current block.
    fn wide(&self) -> &WideWindows {
        let set = if self.full {
            &self.wide_full
        } else {
            &self.wide_short
        };
        debug_assert!(self.wide && set.n == self.n, "wide windows not built");
        set
    }

    /// Windows the analysis tries: one at levels 0-2, both above.
    fn count(&self) -> usize {
        if self.single {
            1
        } else {
            WINDOW_ALPHAS.len()
        }
    }

    fn get(&self, k: usize) -> Window<'_> {
        if self.n == BLOCK_SIZE {
            full_block_window(k)
        } else if self.full {
            self.nominal[k].view()
        } else {
            self.short[k].view()
        }
    }
}

/// The [`BLOCK_SIZE`] windows: a generated table, identical to
/// [`tukey_tapers`] (gated by `window_table_is_runtime_tukey`). Integer, so
/// one table serves `libm` and platform-libm builds alike.
fn full_block_window(k: usize) -> Window<'static> {
    use crate::window_table::{HEAD_0, HEAD_1, TAIL_0, TAIL_1};
    if k == 0 {
        Window {
            head: &HEAD_0,
            tail: &TAIL_0,
        }
    } else {
        Window {
            head: &HEAD_1,
            tail: &TAIL_1,
        }
    }
}

/// A window value in `[0, 1]` as Q15, rounded half up (`w · 2^15` is exact
/// and far below 2^52, so `+ 0.5` then truncation is exact rounding).
fn q15(w: f64) -> u16 {
    (w * (1u32 << WIN_Q) as f64 + 0.5) as u16
}

/// A Tukey window of `n` samples as its two cosine tapers in Q15: the
/// full-length window's per-sample arithmetic (kept below as the test oracle),
/// evaluated only where the window is not `1.0`. `x = i/(n-1)` is monotonic
/// in `i`, so the head is a prefix and the tail a suffix.
fn tukey_tapers(n: usize, alpha: f64) -> Tapers {
    tukey_tapers_q(n, alpha, q15)
}

/// A window value in `[0, 1]` as Q30, rounded half up (exact as for [`q15`]).
fn q30(w: f64) -> u32 {
    (w * (1u32 << WIDE_WIN_Q) as f64 + 0.5) as u32
}

/// [`tukey_tapers`] at any fixed-point scale `quant`.
fn tukey_tapers_q<T>(n: usize, alpha: f64, quant: fn(f64) -> T) -> Tapers<T> {
    let mut t = Tapers::default();
    if n <= 1 {
        return t;
    }
    let x_of = |i: usize| i as f64 / (n - 1) as f64;
    let mut i = 0;
    while i < n && x_of(i) < alpha / 2.0 {
        let x = x_of(i);
        t.head.push(quant(
            0.5 * (1.0 + math::cos(core::f64::consts::PI * (2.0 * x / alpha - 1.0))),
        ));
        i += 1;
    }
    let mut j = n;
    while j > i && x_of(j - 1) > 1.0 - alpha / 2.0 {
        j -= 1;
    }
    for idx in j..n {
        let x = x_of(idx);
        t.tail.push(quant(
            0.5 * (1.0 + math::cos(core::f64::consts::PI * (2.0 * x / alpha - 2.0 / alpha + 1.0))),
        ));
    }
    t
}

/// Tukey apodization window: flat middle with cosine tapers. The original
/// full-length float form, kept as the oracle for [`tukey_tapers`].
#[cfg(test)]
fn tukey_window(n: usize, alpha: f64) -> Vec<f64> {
    let mut w = vec![1.0f64; n];
    if n <= 1 {
        return w;
    }
    for (i, wi) in w.iter_mut().enumerate() {
        let x = i as f64 / (n - 1) as f64;
        if x < alpha / 2.0 {
            *wi = 0.5 * (1.0 + math::cos(core::f64::consts::PI * (2.0 * x / alpha - 1.0)));
        } else if x > 1.0 - alpha / 2.0 {
            *wi = 0.5
                * (1.0 + math::cos(core::f64::consts::PI * (2.0 * x / alpha - 2.0 / alpha + 1.0)));
        }
    }
    w
}

// ---------------------------------------------------------------------------
// Frame-header helpers
// ---------------------------------------------------------------------------

/// FLAC's UTF-8-style coding of the frame number (fixed blocking strategy).
fn write_utf8(bw: &mut BitWriter, val: u64) {
    if val < 0x80 {
        bw.write_bits(val, 8);
        return;
    }
    let nconts: u32 = if val < 0x800 {
        1
    } else if val < 0x1_0000 {
        2
    } else if val < 0x20_0000 {
        3
    } else if val < 0x400_0000 {
        4
    } else {
        5
    };
    let lead_ones = nconts + 1;
    let prefix = (((1u64 << lead_ones) - 1) << (8 - lead_ones)) & 0xFF;
    bw.write_bits(prefix | (val >> (6 * nconts)), 8);
    for i in (0..nconts).rev() {
        bw.write_bits(0x80 | ((val >> (6 * i)) & 0x3F), 8);
    }
}

/// Frame-header sample-rate code (RFC 9639 section 9.1.2), with the uncommon
/// rate that codes 12-14 append after the block size as `(value, bits)`.
///
/// The FLAC Subset (RFC 9639 section 7) forbids code 0 ("see STREAMINFO"), so
/// every rate the header can state is stated: the eleven table rates, then
/// whole kHz in 8 bits, whole Hz in 16 bits, or tens of Hz in 16 bits. Only a
/// rate none of those can express falls back to code 0, and that stream is
/// outside the Subset however it is written.
fn sample_rate_code(rate: u32) -> (u64, Option<(u64, u32)>) {
    let table = match rate {
        88_200 => 1,
        176_400 => 2,
        192_000 => 3,
        8_000 => 4,
        16_000 => 5,
        22_050 => 6,
        24_000 => 7,
        32_000 => 8,
        44_100 => 9,
        48_000 => 10,
        96_000 => 11,
        _ => 0,
    };
    if table != 0 {
        (table, None)
    } else if rate % 1000 == 0 && rate / 1000 <= 255 {
        (12, Some((u64::from(rate / 1000), 8)))
    } else if rate <= 65_535 {
        (13, Some((u64::from(rate), 16)))
    } else if rate % 10 == 0 && rate / 10 <= 65_535 {
        (14, Some((u64::from(rate / 10), 16)))
    } else {
        (0, None)
    }
}

/// FLAC frame-header sample-size code for a bit depth.
fn sample_size_code(bps: u32) -> u64 {
    match bps {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        32 => 7,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Residual coding — exact Rice costs via per-partition shifted sums
// ---------------------------------------------------------------------------

/// Zigzag-fold a signed residual to the unsigned value FLAC Rice-codes.
#[inline]
fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// The word a shifted sum is kept in: `u32` where every sum of a block fits,
/// `u64` otherwise.
///
/// # Safety
/// Implemented for integers only: any bits are a value, and its alignment is at
/// most that of `u64` (see [`zeroed`]).
unsafe trait SumWord:
    Copy + Default + core::ops::AddAssign + core::ops::Add<Output = Self>
{
    fn from_u32(v: u32) -> Self;
    fn wide(self) -> u64;
}

// SAFETY: an integer.
unsafe impl SumWord for u32 {
    #[inline(always)]
    fn from_u32(v: u32) -> u32 {
        v
    }
    #[inline(always)]
    fn wide(self) -> u64 {
        self.into()
    }
}

// SAFETY: an integer.
unsafe impl SumWord for u64 {
    #[inline(always)]
    fn from_u32(v: u32) -> u64 {
        v.into()
    }
    #[inline(always)]
    fn wide(self) -> u64 {
        self
    }
}

/// `sums[k] = Σ (zigzag(v) >> k)` over a residual slice, for k = 0..=14.
/// The exact Rice bit cost at parameter k is `sums[k] + cnt·(1 + k)` — one
/// pass yields every parameter's exact cost. Integer sums, so the AVX2 path
/// is exact (gated by `rice_sums_avx2_matches_scalar`).
///
/// `out` comes zeroed (the kernels that count block by block add to it).
///
/// Only `out.len()` sums are produced (k = 0..out.len()): the caller sizes
/// `out` to the residual's top bit, above which every sum is zero.
#[inline]
fn rice_sums_into<W: SumWord>(res: &[i32], out: &mut [W]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            // A row of at most 17 sums means every zigzagged value is below
            // 2^16 (`rice_stride`).
            // SAFETY: guarded by the runtime AVX2 and POPCNT checks.
            unsafe {
                if out.len() <= 17 {
                    rice_sums_planes(res, out.len() - 1, out);
                } else {
                    rice_sums_planes_wide(res, out);
                }
            }
            return;
        }
    }
    rice_sums_scalar_into(res, out);
}

/// Scalar shifted sums for k = 0..out.len() — on a chip without SIMD this is
/// one u64 add per sample per k, so stopping at the top bit is the saving.
///
/// `out` is sized by [`rice_stride`]: when it stops short of `RICE_KMAX + 1`,
/// every zigzagged value is below `2^(out.len() - 1)`. If `res.len()` of those
/// also fit 32 bits — always, for 16-bit audio — the sums are accumulated in
/// u32 (exact, and one add per term instead of a 64-bit add with carry on a
/// 32-bit core).
fn rice_sums_scalar_into<W: SumWord>(res: &[i32], out: &mut [W]) {
    let top = out.len() - 1;
    let cnt_bits = usize::BITS - res.len().leading_zeros();
    if out.len() <= RICE_KMAX && top as u32 + cnt_bits <= 32 {
        debug_assert!(
            res.iter().all(|&v| zigzag(v) >> top == 0),
            "row below top bit"
        );
        // Rows of up to 20 sums (all of 16-bit audio) use a body unrolled at
        // that width: every shift an immediate, every accumulator a register
        // (constant indices), no per-k loop. The generic loop below costs 9
        // instructions per (sample, k) on Xtensa (shift-amount setup, load,
        // add, store, loop control); opt-level "s" does not unroll it.
        let mut acc = [0u32; RICE_KMAX];
        let acc = &mut acc[..out.len()];
        if let Some(row) = RICE_ROWS.get(acc.len()) {
            row(res, acc);
        } else {
            for &v in res {
                let u = zigzag(v);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a += u >> k;
                }
            }
        }
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = W::from_u32(a);
        }
        return;
    }
    out.fill(W::default());
    for &v in res {
        let u = zigzag(v);
        for (k, s) in out.iter_mut().enumerate() {
            *s += W::from_u32(u >> k);
        }
    }
}

/// Unrolled u32 row bodies for [`rice_sums_scalar_into`], one per width.
macro_rules! rice_rows {
    ($($name:ident, $n:literal, $($k:literal)+;)+) => {
        $(
            fn $name(res: &[i32], out: &mut [u32]) {
                let mut acc = [0u32; $n];
                for &v in res {
                    let u = zigzag(v);
                    $(acc[$k] += u >> $k;)+
                }
                out.copy_from_slice(&acc);
            }
        )+
    };
}
rice_rows! {
    rice_row_1, 1, 0;
    rice_row_2, 2, 0 1;
    rice_row_3, 3, 0 1 2;
    rice_row_4, 4, 0 1 2 3;
    rice_row_5, 5, 0 1 2 3 4;
    rice_row_6, 6, 0 1 2 3 4 5;
    rice_row_7, 7, 0 1 2 3 4 5 6;
    rice_row_8, 8, 0 1 2 3 4 5 6 7;
    rice_row_9, 9, 0 1 2 3 4 5 6 7 8;
    rice_row_10, 10, 0 1 2 3 4 5 6 7 8 9;
    rice_row_11, 11, 0 1 2 3 4 5 6 7 8 9 10;
    rice_row_12, 12, 0 1 2 3 4 5 6 7 8 9 10 11;
    rice_row_13, 13, 0 1 2 3 4 5 6 7 8 9 10 11 12;
    rice_row_14, 14, 0 1 2 3 4 5 6 7 8 9 10 11 12 13;
    rice_row_15, 15, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14;
    rice_row_16, 16, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15;
    rice_row_17, 17, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16;
    rice_row_18, 18, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17;
    rice_row_19, 19, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18;
    rice_row_20, 20, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19;
}

/// Row bodies by width (index 0 unused: a row always has k = 0).
type RiceRow = fn(&[i32], &mut [u32]);
static RICE_ROWS: [RiceRow; 21] = [
    rice_row_1,
    rice_row_1,
    rice_row_2,
    rice_row_3,
    rice_row_4,
    rice_row_5,
    rice_row_6,
    rice_row_7,
    rice_row_8,
    rice_row_9,
    rice_row_10,
    rice_row_11,
    rice_row_12,
    rice_row_13,
    rice_row_14,
    rice_row_15,
    rice_row_16,
    rice_row_17,
    rice_row_18,
    rice_row_19,
    rice_row_20,
];

/// Number of shifted sums worth keeping for a residual: k = 0..=top, where
/// `top` is the bit length of the largest zigzagged value (capped at
/// RICE_KMAX). Every sum at k >= that bit length is zero, and
/// `best_k_from_sums`' convex scan stops at the first k whose cost rises —
/// which it does at the first all-zero k (cost `cnt·(1+k)` grows by `cnt`) —
/// so a scan over the truncated row chooses exactly what a full one would.
fn rice_stride(res: &[i32]) -> usize {
    let or = res.iter().fold(0u32, |a, &v| a | zigzag(v));
    ((32 - or.leading_zeros()) as usize).min(RICE_KMAX) + 1
}

/// The shifted sums from bit counts, for zigzagged values below 2^16.
///
/// `Σ (u >> k)` is `Σ_j 2^(j-k) · c_j` over the bits `j >= k`, where `c_j` says
/// how many of the values have bit `j` set. So 32 values are turned into byte
/// vectors, each bit position is counted with one mask and one `popcnt`, and
/// the sums follow from the top bit down as `s = 2s + c`: about 3 instructions
/// a value for the whole row, where shifting each value by every `k` took 12.
///
/// # Safety
/// AVX2 and POPCNT must be available. `out` is zeroed, has a place for each of the `bits`, and every
/// zigzagged value is below `2^bits`, with `bits <= 16`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rice_sums_planes<W: SumWord>(res: &[i32], bits: usize, out: &mut [W]) {
    use core::arch::x86_64::*;
    debug_assert!(bits <= 16 && res.iter().all(|&v| zigzag(v) >> bits == 0));
    let mut count = |block: &[i32; 32]| {
        let p = block.as_ptr() as *const __m256i;
        // Zigzagged, then packed to 16 bits (the order of the lanes does not
        // matter to a count).
        let fold = |i: usize| {
            let v = _mm256_loadu_si256(p.add(i));
            _mm256_xor_si256(_mm256_add_epi32(v, v), _mm256_srai_epi32::<31>(v))
        };
        let a = _mm256_packus_epi32(fold(0), fold(1));
        let b = _mm256_packus_epi32(fold(2), fold(3));
        let mut sum = W::default();
        let mut planes = |mut bytes: __m256i, low: usize, n: usize| {
            for k in (low..low + n).rev() {
                let set = (_mm256_movemask_epi8(bytes) as u32).count_ones();
                sum = sum + sum + W::from_u32(set);
                out[k] += sum;
                bytes = _mm256_add_epi8(bytes, bytes);
            }
        };
        if bits > 8 {
            let n = bits - 8;
            let high = _mm256_packus_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b));
            // The top bit in use to bit 7 of its byte.
            planes(
                _mm256_sll_epi16(high, _mm_cvtsi32_si128(8 - n as i32)),
                8,
                n,
            );
        }
        let n = bits.min(8);
        let byte = _mm256_set1_epi16(0xff);
        let low = _mm256_packus_epi16(_mm256_and_si256(a, byte), _mm256_and_si256(b, byte));
        planes(_mm256_sll_epi16(low, _mm_cvtsi32_si128(8 - n as i32)), 0, n);
    };
    let (blocks, rest) = res.split_at(res.len() / 32 * 32);
    for block in blocks.chunks_exact(32) {
        count(block.try_into().expect("32 values"));
    }
    if !rest.is_empty() {
        // Zeros have no bits to count.
        let mut block = [0i32; 32];
        block[..rest.len()].copy_from_slice(rest);
        count(&block);
    }
}

/// [`rice_sums_planes`] for values of up to 32 bits (loud 24-bit and 32-bit
/// audio): four byte planes instead of two.
///
/// # Safety
/// AVX2 and POPCNT must be available. `out` is zeroed, has `1..=RICE_KMAX + 1`
/// places and, unless it has all of them, every zigzagged value is below
/// `2^(out.len() - 1)`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rice_sums_planes_wide<W: SumWord>(res: &[i32], out: &mut [W]) {
    use core::arch::x86_64::*;
    // A full row says nothing of the bits above it.
    let bits = if out.len() > RICE_KMAX {
        32
    } else {
        out.len() - 1
    };
    debug_assert!(res.iter().all(|&v| u64::from(zigzag(v)) >> bits == 0));
    let mut count = |block: &[i32; 32]| {
        let p = block.as_ptr() as *const __m256i;
        let fold = |i: usize| {
            let v = _mm256_loadu_si256(p.add(i));
            _mm256_xor_si256(_mm256_add_epi32(v, v), _mm256_srai_epi32::<31>(v))
        };
        let v = [fold(0), fold(1), fold(2), fold(3)];
        let mut sum = W::default();
        // Count bits `low..low + n`, the top one first; `bytes` holds them.
        let mut planes = |bytes: __m256i, low: usize, n: usize| {
            let mut bytes = _mm256_sll_epi16(bytes, _mm_cvtsi32_si128(8 - n as i32));
            for k in (low..low + n).rev() {
                let set = (_mm256_movemask_epi8(bytes) as u32).count_ones();
                sum = sum + sum + W::from_u32(set);
                if let Some(o) = out.get_mut(k) {
                    *o += sum;
                }
                bytes = _mm256_add_epi8(bytes, bytes);
            }
        };
        // Two vectors of 16-bit halves, bits `low..low + n` (the order of the
        // lanes does not matter to a count).
        let byte = _mm256_set1_epi16(0xff);
        let mut halves = |a: __m256i, b: __m256i, low: usize, n: usize| {
            if n > 8 {
                let (a, b) = (_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b));
                planes(_mm256_packus_epi16(a, b), low + 8, n - 8);
            }
            let (a, b) = (_mm256_and_si256(a, byte), _mm256_and_si256(b, byte));
            planes(_mm256_packus_epi16(a, b), low, n.min(8));
        };
        if bits > 16 {
            let h = v.map(|v| _mm256_srli_epi32::<16>(v));
            let (a, b) = (
                _mm256_packus_epi32(h[0], h[1]),
                _mm256_packus_epi32(h[2], h[3]),
            );
            halves(a, b, 16, bits - 16);
        }
        let half = _mm256_set1_epi32(0xffff);
        let h = v.map(|v| _mm256_and_si256(v, half));
        let (a, b) = (
            _mm256_packus_epi32(h[0], h[1]),
            _mm256_packus_epi32(h[2], h[3]),
        );
        halves(a, b, 0, bits.min(16));
    };
    let (blocks, rest) = res.split_at(res.len() / 32 * 32);
    for block in blocks.chunks_exact(32) {
        count(block.try_into().expect("32 values"));
    }
    if !rest.is_empty() {
        // Zeros have no bits to count.
        let mut block = [0i32; 32];
        block[..rest.len()].copy_from_slice(rest);
        count(&block);
    }
}

/// Best Rice parameter within `0..=kmax` (lowest k on ties) and its exact
/// body bit cost, from precomputed shifted sums. The cost is convex in k
/// (unary halves, suffix grows by cnt), so the scan stops at the first rise.
///
/// The scan starts at the bit length of the mean value, not at k = 0, and
/// walks downhill: down while the step below costs no more (so ties settle
/// on the lowest k), otherwise up while the step above costs less. On a
/// convex cost that is the same answer as the ascending scan
/// (`best_k_scan`, the test oracle), in two or three evaluations where the
/// ascending scan took k + 1 -- the planner runs it on every partition of
/// every level, twice.
#[inline]
fn best_k_from_sums<W: SumWord>(sums: &[W], cnt: u64, kmax: usize) -> (u32, u64) {
    let top = kmax.min(sums.len() - 1);
    let cost = |k: usize| sums[k].wide() + cnt * (1 + k as u64);
    let mean = sums[0].wide().checked_div(cnt).unwrap_or(0);
    let mut k = ((u64::BITS - mean.leading_zeros()) as usize)
        .saturating_sub(1)
        .min(top);
    let mut c = cost(k);
    if k > 0 && cost(k - 1) <= c {
        while k > 0 {
            let d = cost(k - 1);
            if d > c {
                break;
            }
            k -= 1;
            c = d;
        }
    } else {
        while k < top {
            let d = cost(k + 1);
            if d >= c {
                break;
            }
            k += 1;
            c = d;
        }
    }
    (k as u32, c)
}

/// The ascending scan [`best_k_from_sums`] replaced: first rise ends it.
#[cfg(test)]
fn best_k_scan(sums: &[u64], cnt: u64, kmax: usize) -> (u32, u64) {
    let mut best_k = 0u32;
    let mut best = sums[0] + cnt;
    for (k, &s) in sums.iter().enumerate().take(kmax + 1).skip(1) {
        let b = s + cnt * (1 + k as u64);
        if b < best {
            best = b;
            best_k = k as u32;
        } else {
            break; // convex: it only grows from here
        }
    }
    (best_k, best)
}

/// A residual coding plan: the coding method (0 = 4-bit Rice params, 1 =
/// Rice2 5-bit params), the chosen partition order, per-partition parameters,
/// and the residual-body bit cost (Σ param-field + Rice codes).
struct ResidualPlan {
    method: u32,
    partition_order: u32,
    ks: Vec<u32>,
    bits: u64,
}

/// Highest Rice partition order searched (128 partitions of a 4096 block).
///
/// It was 8 (256 partitions of 16 samples): the planner paid for 256 finest
/// partitions on every candidate, each a shifted-sum kernel call on 16
/// samples where its fixed cost dominates. Order 8 changed no file of the
/// corpus. libFLAC's `-8` stops at 6, but 6 costs noise-like content
/// (applause grew 0.40%) and 7 recovers it exactly.
const MAX_PARTITION_ORDER: u32 = 7;

/// Largest usable partition order for a `bs`-sample block with predictor order
/// `p`. Capped at [`MAX_PARTITION_ORDER`].
fn max_partition_order(bs: usize, p: usize) -> u32 {
    let mut po = 0u32;
    while po < MAX_PARTITION_ORDER {
        let next = po + 1;
        if bs & ((1usize << next) - 1) != 0 {
            break; // bs not a multiple of 2^next
        }
        if (bs >> next) <= p {
            break; // partition 0 would be empty
        }
        po = next;
    }
    po
}

/// Choose the best partition order + per-partition Rice parameters, with costs
/// identical to an independent exhaustive scan per order (the original), but
/// computed in ONE pass: shifted sums per finest partition, merged pairwise
/// upward — O(15n) total instead of O(15n) per order.
fn plan_partitions(res: &[i32], bs: usize, p: usize, scratch: &mut EncodeScratch) -> ResidualPlan {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            // SAFETY: guarded by the runtime AVX2 and POPCNT checks.
            return unsafe { plan_partitions_avx2(res, bs, p, scratch) };
        }
    }
    plan_partitions_body(res, bs, p, scratch)
}

/// [`plan_partitions`] compiled for AVX2: its row-width pass (the zigzag OR
/// over the whole residual) ran at the SSE2 baseline, 15 instructions per 8
/// samples, and the finest-level kernels now inline into it. Same body.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn plan_partitions_avx2(
    res: &[i32],
    bs: usize,
    p: usize,
    scratch: &mut EncodeScratch,
) -> ResidualPlan {
    let bits = rice_stride(res) - 1;
    if bits <= 16 && bits as u32 + (usize::BITS - bs.leading_zeros()) <= 31 {
        return plan_rows16_avx2(res, bs, p, bits, &mut scratch.words);
    }
    plan_partitions_body(res, bs, p, scratch)
}

/// [`plan_rows`] for zigzagged values below 2^16: a row is the sums for k =
/// 0..=15 in two vectors, so a partition's costs, their minimum and the first k
/// that has it take a fixed two dozen instructions, and so does a merge with
/// its neighbour a handful. (At k = 16 every sum is zero and the cost no less
/// than at 15, so 16 never wins.)
///
/// # Safety
/// AVX2 and POPCNT must be available. Every zigzagged value is below `2^bits`,
/// `bits <= 16`, and `bs · 2^bits` is below 2^31, so a cost fits `u32`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn plan_rows16_avx2(
    res: &[i32],
    bs: usize,
    p: usize,
    bits: usize,
    words: &mut Vec<u64>,
) -> ResidualPlan {
    use core::arch::x86_64::*;
    const COLS: usize = 16;
    let max_po = max_partition_order(bs, p);
    let parts = 1usize << max_po;
    let sums: &mut [u32] = zeroed(words, parts * COLS);
    // The first partition is shorter by the `p` warm-up samples.
    let (first, rest) = res.split_at((bs >> max_po) - p);
    let mut rows = sums.chunks_exact_mut(COLS);
    rice_sums_planes(first, bits, rows.next().expect("a partition"));
    for (row, part) in rows.zip(rest.chunks_exact(bs >> max_po)) {
        rice_sums_planes(part, bits, row);
    }

    let per_k = [
        _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8),
        _mm256_setr_epi32(9, 10, 11, 12, 13, 14, 15, 16),
    ];
    let load = |row: *const u32| {
        let row = row as *const __m256i;
        [_mm256_loadu_si256(row), _mm256_loadu_si256(row.add(1))]
    };
    let mut ks = [[0u32; 1 << MAX_PARTITION_ORDER]; 2];
    let mut best = ResidualPlan {
        method: 0,
        partition_order: 0,
        ks: Vec::with_capacity(parts),
        bits: u64::MAX,
    };
    for po in (0..=max_po).rev() {
        let n = 1usize << po;
        // Rows `0..n` are within the `parts` rows of `sums`.
        let sums = &mut sums[..n * COLS];
        let cnt = bs >> po;
        let params = |cnt: usize| {
            let cnt = _mm256_set1_epi32(cnt as i32);
            per_k.map(|k| _mm256_mullo_epi32(k, cnt))
        };
        let (all, mut param_cost) = (params(cnt), params(cnt - p));
        let (mut bits0, mut bits1) = (0u64, 0u64);
        for part in 0..n {
            let row = load(sums.as_ptr().add(part * COLS));
            let c0 = _mm256_add_epi32(row[0], param_cost[0]);
            let c1 = _mm256_add_epi32(row[1], param_cost[1]);
            param_cost = all;
            let m = _mm256_min_epu32(c0, c1);
            let m = _mm_min_epu32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0b01_00_11_10>(m));
            let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m));
            let least = _mm256_broadcastd_epi32(m);
            let at = |c| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(c, least)));
            let k = (at(c0) | at(c1) << 8).trailing_zeros();
            let cost = u64::from(_mm_cvtsi128_si32(m) as u32);
            ks[1][part] = k;
            bits1 += cost;
            // Method 0 stops at k = 14.
            let (k, cost) = if k as usize <= RICE_KMAX_M0 {
                (k, cost)
            } else {
                let cnt = if part == 0 { cnt - p } else { cnt };
                best_k_from_sums(&sums[part * COLS..][..COLS], cnt as u64, RICE_KMAX_M0)
            };
            ks[0][part] = k;
            bits0 += cost;
        }
        // A parameter is 4 bits with method 0 and 5 with method 1.
        bits0 += 4 * n as u64;
        bits1 += 5 * n as u64;
        let method = u32::from(bits1 < bits0);
        let bits = bits0.min(bits1);
        // `<=` from the finest level down: the lowest order wins a tie.
        if bits <= best.bits {
            best.method = method;
            best.partition_order = po;
            best.bits = bits;
            best.ks.clear();
            best.ks.extend_from_slice(&ks[method as usize][..n]);
        }
        // Row i = row 2i + row 2i + 1, for the next level; ascending, so a row
        // is read before it is written.
        for i in 0..n / 2 {
            let pair = sums.as_mut_ptr().add(2 * i * COLS);
            let (a, b) = (load(pair), load(pair.add(COLS)));
            let to = sums.as_mut_ptr().add(i * COLS) as *mut __m256i;
            _mm256_storeu_si256(to, _mm256_add_epi32(a[0], b[0]));
            _mm256_storeu_si256(to.add(1), _mm256_add_epi32(a[1], b[1]));
        }
    }
    best
}

#[inline(always)]
fn plan_partitions_body(
    res: &[i32],
    bs: usize,
    p: usize,
    scratch: &mut EncodeScratch,
) -> ResidualPlan {
    let EncodeScratch {
        words, ks0, ks1, ..
    } = scratch;
    let stride = rice_stride(res);
    // Below a full row every value is below 2^(stride - 1), and a sum has at
    // most `bs` of them.
    let count_bits = usize::BITS - bs.leading_zeros();
    if stride <= RICE_KMAX && stride as u32 - 1 + count_bits <= 32 {
        plan_rows::<u32>(res, bs, p, stride, words, ks0, ks1)
    } else {
        plan_rows::<u64>(res, bs, p, stride, words, ks0, ks1)
    }
}

/// [`plan_partitions`] over sums of one word size, in `words`; `ks0` and `ks1`
/// are scratch as well. All three belong to the encoder and are reused for
/// every plan of its life.
#[inline(always)]
fn plan_rows<W: SumWord>(
    res: &[i32],
    bs: usize,
    p: usize,
    stride: usize,
    words: &mut Vec<u64>,
    ks0: &mut Vec<u32>,
    ks1: &mut Vec<u32>,
) -> ResidualPlan {
    let max_po = max_partition_order(bs, p);
    let finest_parts = 1usize << max_po;
    let finest_size = bs >> max_po;
    {
        let sums: &mut [W] = zeroed(words, finest_parts * stride);
        let mut idx = 0usize;
        for (part, row) in sums.chunks_exact_mut(stride).enumerate() {
            let cnt = if part == 0 {
                finest_size - p
            } else {
                finest_size
            };
            rice_sums_into(&res[idx..idx + cnt], row);
            idx += cnt;
        }

        // Cost one level from `sums[..n_part]`, both methods (method 0 pays
        // 4 bits/param but caps k at 14; Rice2 pays 5 for k up to 30). The two
        // per-parameter buffers are reused across every level (cleared, not
        // reallocated) — a fresh pair per level was ~2 × (max_po + 1)
        // allocations per plan, the dominant no_std alloc count. Reserve up
        // front so the first fill does not grow them incrementally.
        ks0.clear();
        ks0.reserve(finest_parts);
        ks1.clear();
        ks1.reserve(finest_parts);

        // Evaluate from the finest level down, merging pairs in place. Taking
        // ties with `<=` while descending reproduces the ascending strict-<
        // search's lowest-po-wins-ties rule. The winning parameters are copied
        // into `best_ks` (one reused buffer) only when a level improves.
        let mut best_method = 0u32;
        let mut best_po = 0u32;
        let mut best_ks: Vec<u32> = Vec::new();
        let mut best_bits = u64::MAX;
        let mut po = max_po;
        loop {
            let n_part = 1usize << po;
            let psize = bs >> po;
            ks0.clear();
            ks1.clear();
            let (mut bits0, mut bits1) = (0u64, 0u64);
            for (part, s) in sums[..n_part * stride].chunks_exact(stride).enumerate() {
                let cnt = if part == 0 { psize - p } else { psize } as u64;
                let (k1, kb1) = best_k_from_sums(s, cnt, RICE_KMAX);
                let (k0, kb0) = if k1 as usize <= RICE_KMAX_M0 {
                    (k1, kb1)
                } else {
                    best_k_from_sums(s, cnt, RICE_KMAX_M0)
                };
                ks0.push(k0);
                ks1.push(k1);
                bits0 += 4 + kb0;
                bits1 += 5 + kb1;
            }
            let (method, bits) = if bits1 < bits0 {
                (1, bits1)
            } else {
                (0, bits0)
            };
            if bits <= best_bits {
                best_method = method;
                best_po = po;
                best_bits = bits;
                best_ks.clear();
                best_ks.extend_from_slice(if method == 1 { ks1 } else { ks0 });
            }
            if po == 0 {
                break;
            }
            // Merge pairs into the front half for the next-coarser level: row
            // i = row 2i + row 2i+1. Row i is written only after rows <= 2i+1
            // are read, so ascending order is safe in place.
            //
            // Through split slices and zipped rows, not `sums[..]` indexing:
            // three bounds checks per element kept the loop scalar at 15
            // instructions an element, a third of the planner. Row 0 is the
            // only one whose destination is one of its own sources, so it is
            // done in place first; every later row's destination lies below
            // both of its sources.
            {
                let (r0, rest) = sums.split_at_mut(stride);
                for (d, &b) in r0.iter_mut().zip(&rest[..stride]) {
                    *d += b;
                }
            }
            for i in 1..n_part / 2 {
                let (head, tail) = sums.split_at_mut(2 * i * stride);
                let (a, b) = tail[..2 * stride].split_at(stride);
                for ((d, &x), &y) in head[i * stride..(i + 1) * stride].iter_mut().zip(a).zip(b) {
                    *d = x + y;
                }
            }
            po -= 1;
        }
        ResidualPlan {
            method: best_method,
            partition_order: best_po,
            ks: best_ks,
            bits: best_bits,
        }
    }
}

/// Write a partitioned Rice residual body.
fn write_partitioned_residual(
    bw: &mut BitWriter,
    res: &[i32],
    bs: usize,
    p: usize,
    plan: &ResidualPlan,
) {
    let n_part = 1usize << plan.partition_order;
    let psize = bs >> plan.partition_order;
    let param_bits = 4 + plan.method;
    let mut idx = 0usize;
    for (part, &k) in plan.ks.iter().enumerate().take(n_part) {
        let cnt = if part == 0 { psize - p } else { psize };
        bw.write_bits(k as u64, param_bits);
        bw.write_rice_run(&res[idx..idx + cnt], k);
        idx += cnt;
    }
}

// ---------------------------------------------------------------------------
// LPC
// ---------------------------------------------------------------------------

/// The shared word buffer as `len` zeroed words of another size, with only as
/// much of it in use as they take.
fn zeroed<W: SumWord>(words: &mut Vec<u64>, len: usize) -> &mut [W] {
    let used = (len * size_of::<W>()).div_ceil(size_of::<u64>());
    regrow(words, used);
    words.resize(used, 0);
    // SAFETY: `words` holds at least `len` words of `W`'s size, initialised, and
    // a `SumWord` is an integer no stricter aligned than `u64`.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), len) }
}

/// The shared word buffer as room for `len` `u32`s, not yet written.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn room(words: &mut Vec<u64>, len: usize) -> &mut [MaybeUninit<u32>] {
    regrow(words, len.div_ceil(2));
    // SAFETY: the capacity is at least `len` `u32`s, suitably aligned, and
    // `MaybeUninit` asks nothing of what is in it.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), len) }
}

/// Every sample after the first with the one before it, through `part`, as
/// [`halves`]; the first with a zero.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
fn pair_up(samples: &[i32], part: impl Fn(i32) -> i32, out: &mut [MaybeUninit<u32>]) {
    assert_eq!(samples.len(), out.len());
    out[0].write(halves(part(samples[0]), 0));
    for (o, w) in out[1..].iter_mut().zip(samples.windows(2)) {
        o.write(halves(part(w[1]), part(w[0])));
    }
}

/// Empty `buf` and make room for `len` words. When it has to grow, the old
/// allocation is freed first: its contents are dead, and a grow through
/// `realloc` would hold old and new at once — on a first-fit embedded heap
/// that is the encoder's peak.
fn regrow(buf: &mut Vec<u64>, len: usize) {
    buf.clear();
    if buf.capacity() < len {
        *buf = Vec::with_capacity(len);
    }
}

/// Autocorrelation of the windowed samples, lags 0..=max_order, in exact
/// integer arithmetic; the result is in the units of the float
/// autocorrelation it replaced (`Σ (s·w)(s'·w')`, kept as `autocorr_f64` in
/// the tests), so Levinson and the order-selection estimate read it as before.
///
/// The windowed samples `x = s·q` (Q15 window `q`) are normalised by a
/// right shift so that `|x| ≤ 2^b` with `2b + ⌈log2 n⌉ ≤ 62`: every product
/// is at most 2^(2b) and a lag sum of at most n of them cannot overflow i64.
/// Integer sums are exact in any order, so host, chip and the AVX2 kernel
/// agree by construction — and on a chip without an f64 FPU each
/// multiply-add is a 32×32→64 multiply and an add instead of two soft-float
/// calls (the stage was 57–78 % of an ESP32-S3 encode;
/// docs/plans/esp32-encoder-cost.md item 2).
fn autocorrelation<T: TaperWord>(
    samples: &[i32],
    max_order: usize,
    win: Window<'_, T>,
    scratch: &mut EncodeScratch,
) -> u32 {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by the runtime AVX2 check.
            return unsafe { autocorrelation_avx2(samples, max_order, win, scratch) };
        }
    }
    autocorrelation_body(samples, max_order, win, scratch)
}

/// [`autocorrelation`] compiled for AVX2: the windowing pass is three
/// element-wise loops (peak fold, flat-middle widen-and-shift, tapered
/// multiply) that the x86-64 baseline vectorizes with SSE2 only -- the middle
/// copy was 15 instructions per four samples, where AVX2 sign-extends four
/// lanes in one. Same body, same integers.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn autocorrelation_avx2<T: TaperWord>(
    samples: &[i32],
    max_order: usize,
    win: Window<'_, T>,
    scratch: &mut EncodeScratch,
) -> u32 {
    autocorrelation_body(samples, max_order, win, scratch)
}

#[inline(always)]
fn autocorrelation_body<T: TaperWord>(
    samples: &[i32],
    max_order: usize,
    win: Window<'_, T>,
    scratch: &mut EncodeScratch,
) -> u32 {
    // Windowed samples and the autocorrelation output are both encoder-owned
    // buffers, reused across every subframe analysis. Result in
    // `scratch.autoc`.
    let w = &mut scratch.words;
    regrow(w, samples.len());
    let big = samples.iter().fold(0u32, |a, &s| a | s.unsigned_abs());
    let sh = window_shift(samples.len(), big, T::Q);
    window_samples(samples, win, sh, w);
    let mut sums = [0i64; 33];
    let sums = &mut sums[..=max_order];
    autocorr_int(w, sums);
    scale_lags(sums, sh, T::Q, &mut scratch.autoc);
    big
}

/// Normalisation shift of a block of `n` samples whose magnitudes OR to `big`:
/// `|x| = |s|·q < 2^(bits(s) + Q)`, so `x >> shift` is at most 2^b in magnitude
/// with `2b + ⌈log2 n⌉ ≤ 62`.
fn window_shift(n: usize, big: u32, q_bits: u32) -> u32 {
    let lg = usize::BITS - n.saturating_sub(1).leading_zeros(); // ⌈log2 n⌉
    let b = (62 - lg) / 2;
    (u32::BITS - big.leading_zeros() + q_bits).saturating_sub(b)
}

/// Append `samples` under `win`, shifted right by `sh`, to `w`.
#[inline(always)]
fn window_samples<T: TaperWord>(samples: &[i32], win: Window<'_, T>, sh: u32, w: &mut Vec<u64>) {
    let (h, t, n) = (win.head.len(), win.tail.len(), samples.len());
    // |s| <= 2^31 (32-bit encode), q <= 2^30: every s·q fits i64.
    let taper = |(&s, &q): (&i32, &T)| ((s as i64 * q.widen()) >> sh) as u64;
    w.extend(samples[..h].iter().zip(win.head).map(taper));
    // The flat middle, (s << Q) >> sh, as one shift of s.
    let middle = &samples[h..n - t];
    if sh <= T::Q {
        let up = T::Q - sh;
        w.extend(middle.iter().map(|&s| ((s as i64) << up) as u64));
    } else {
        let down = sh - T::Q;
        w.extend(middle.iter().map(|&s| ((s >> down) as i64) as u64));
    }
    w.extend(samples[n - t..].iter().zip(win.tail).map(taper));
}

/// The lag sums as the float autocorrelation they stand for: `x = s·w·2^(Q−sh)`,
/// so `Σ x·x' = Σ (s·w)(s'·w') · 2^(2Q−2sh)`.
fn scale_lags(sums: &[i64], sh: u32, q_bits: u32, autoc: &mut Vec<f64>) {
    let scale = pow2(2 * sh as i32 - 2 * q_bits as i32);
    autoc.clear();
    autoc.extend(sums.iter().map(|&v| v as f64 * scale));
}

/// The lag sums of a block's middle, where its first window is flat. The second
/// window's tapers are shorter, so it is flat there too and has the same ones.
struct FlatMiddle {
    /// Samples before and after the middle.
    head: usize,
    tail: usize,
    /// OR of `|s|` over the whole block.
    peak: u32,
    sums: [i64; LPC_MAX_ORDER + 1],
}

/// [`autocorrelation`] for the windows of one block in turn, widest tapers
/// first: the first call leaves the middle's sums in `flat`, and the later ones
/// only go over the edges.
fn autocorrelation_shared(
    samples: &[i32],
    max_order: usize,
    win: Window<'_>,
    scratch: &mut EncodeScratch,
    flat: &mut Option<FlatMiddle>,
) -> u32 {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by the runtime AVX2 check.
        return unsafe { autocorrelation_shared_avx2(samples, max_order, win, scratch, flat) };
    }
    autocorrelation_shared_body(samples, max_order, win, scratch, flat)
}

/// [`autocorrelation_shared`] compiled for AVX2 (see [`autocorrelation_avx2`]).
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn autocorrelation_shared_avx2(
    samples: &[i32],
    max_order: usize,
    win: Window<'_>,
    scratch: &mut EncodeScratch,
    flat: &mut Option<FlatMiddle>,
) -> u32 {
    autocorrelation_shared_body(samples, max_order, win, scratch, flat)
}

#[inline(always)]
fn autocorrelation_shared_body(
    samples: &[i32],
    max_order: usize,
    win: Window<'_>,
    scratch: &mut EncodeScratch,
    flat: &mut Option<FlatMiddle>,
) -> u32 {
    let (n, (h, t)) = (samples.len(), (win.head.len(), win.tail.len()));
    let w = &mut scratch.words;
    let mut sums = [0i64; LPC_MAX_ORDER + 1];
    let sums = &mut sums[..=max_order];
    let (peak, sh) = match flat {
        Some(f) if h <= f.head && t <= f.tail => {
            let sh = window_shift(n, f.peak, WIN_Q);
            sums.copy_from_slice(&f.sums[..=max_order]);
            // Each edge with the `max_order` samples next to it.
            let head = Window { tail: &[], ..win };
            regrow(w, f.head + max_order);
            window_samples(&samples[..f.head + max_order], head, sh, w);
            edge_lags::<true>(w, f.head, sums);
            let tail = Window { head: &[], ..win };
            regrow(w, f.tail + max_order);
            window_samples(&samples[n - f.tail - max_order..], tail, sh, w);
            edge_lags::<false>(w, f.tail, sums);
            (f.peak, sh)
        }
        // No pair of samples may reach from one edge into the other.
        _ if n - h - t > max_order => {
            let peak = samples.iter().fold(0u32, |a, &s| a | s.unsigned_abs());
            let sh = window_shift(n, peak, WIN_Q);
            regrow(w, n);
            window_samples(samples, win, sh, w);
            autocorr_int(&w[h..n - t], sums);
            let mut f = FlatMiddle {
                head: h,
                tail: t,
                peak,
                sums: [0; LPC_MAX_ORDER + 1],
            };
            f.sums[..=max_order].copy_from_slice(sums);
            *flat = Some(f);
            edge_lags::<true>(w, h, sums);
            edge_lags::<false>(w, t, sums);
            (peak, sh)
        }
        _ => return autocorrelation_body(samples, max_order, win, scratch),
    };
    scale_lags(sums, sh, WIN_Q, &mut scratch.autoc);
    peak
}

/// Add to `out[lag]` the products of one edge of `x`, as [`autocorr_int`]: with
/// `AFTER`, each of the first `len` samples times the one `lag` after it, and
/// without, each of the last `len` times the one `lag` before.
#[inline(always)]
fn edge_lags<const AFTER: bool>(x: &[u64], len: usize, out: &mut [i64]) {
    // The partner is always there.
    assert!(len + out.len() <= x.len() + 1);
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if out.len() <= 13 && std::arch::is_x86_feature_detected!("avx2") {
        macro_rules! lags {
            ($($k:literal)+) => {
                match out.len() {
                    // SAFETY: AVX2 was just detected, the bounds asserted above.
                    $($k => unsafe { edge_lags_avx2::<$k, AFTER>(x, len, out) },)+
                    _ => {}
                }
            };
        }
        return lags!(1 2 3 4 5 6 7 8 9 10 11 12 13);
    }
    edge_lags_scalar::<AFTER>(x, len, out);
}

fn edge_lags_scalar<const AFTER: bool>(x: &[u64], len: usize, out: &mut [i64]) {
    let mul = |(&a, &b): (&u64, &u64)| a as i32 as i64 * b as i32 as i64;
    let n = x.len();
    for (lag, o) in out.iter_mut().enumerate() {
        let (edge, partner) = if AFTER {
            (&x[..len], &x[lag..lag + len])
        } else {
            (&x[n - len..], &x[n - len - lag..n - lag])
        };
        *o += edge.iter().zip(partner).map(mul).sum::<i64>();
    }
}

/// # Safety
/// AVX2 must be available, `out.len() == K` and `len + K <= x.len() + 1`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn edge_lags_avx2<const K: usize, const AFTER: bool>(
    x: &[u64],
    len: usize,
    out: &mut [i64],
) {
    use core::arch::x86_64::*;
    let from = x.as_ptr().add(if AFTER { 0 } else { x.len() - len });
    let mut acc = [_mm256_setzero_si256(); K];
    macro_rules! step {
        ($at:expr) => {
            let at = $at;
            let y = _mm256_loadu_si256(at as *const __m256i);
            for (j, a) in acc.iter_mut().enumerate() {
                let partner = if AFTER { at.add(j) } else { at.sub(j) };
                let x = _mm256_loadu_si256(partner as *const __m256i);
                *a = _mm256_add_epi64(*a, _mm256_mul_epi32(x, y));
            }
        };
    }
    let mut done = 0;
    // As in `lag_group`.
    if K <= 10 {
        while done + 8 <= len {
            step!(from.add(done));
            step!(from.add(done + 4));
            done += 8;
        }
    }
    while done + 4 <= len {
        step!(from.add(done));
        done += 4;
    }
    for (j, (o, a)) in out.iter_mut().zip(acc).enumerate() {
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, a);
        *o += lanes.iter().sum::<i64>();
        for i in done..len {
            let partner = if AFTER {
                from.add(i + j)
            } else {
                from.add(i).sub(j)
            };
            *o += *from.add(i) as i32 as i64 * *partner as i32 as i64;
        }
    }
}

/// `2^e` as an f64, exactly (normal range only).
fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// Lag sums `out[lag] = Σ x[i]·x[i+lag]` over normalised windowed samples
/// (i64 bit patterns whose values fit i32).
fn autocorr_int(w: &[u64], out: &mut [i64]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by the runtime AVX2 check.
            unsafe { autocorr_int_avx2(w, out) };
            return;
        }
    }
    autocorr_int_scalar(w, out);
}

/// Scalar lag sums: a sign-extended 32×32→64 multiply and a 64-bit add per
/// term (native `mull`/`mulsh` on Xtensa, no libcall).
///
/// Lags go in pairs: one load of `x[i]` serves both, and the `x[i + lag + 1]`
/// loaded for the second lag is carried into the next step as the first
/// lag's `x[i + 1 + lag]` — two loads per two multiply-adds instead of four.
/// Integer sums, so the pairing cannot change a result.
fn autocorr_int_scalar(w: &[u64], out: &mut [i64]) {
    let n = w.len();
    // Carried values stay i32 and widen only at the multiply: an i64 carried
    // across iterations loses its sign-extension and becomes a full 64×64
    // multiply (measured +1,491,164 instructions over the bench rows).
    let x = |v: u64| v as i32;
    let mul = |a: i32, b: i32| a as i64 * b as i64;
    let mut lag = 0;
    while lag + 2 <= out.len() {
        // Lag + 1 covers i in 0..m; lag covers one more, i = m.
        let m = n - lag - 1;
        let (mut a0, mut a1) = (0i64, 0i64);
        let mut cur = x(w[lag]);
        for (&xi, &next) in w[..m].iter().zip(&w[lag + 1..]) {
            let (xi, next) = (x(xi), x(next));
            a0 += mul(xi, cur);
            a1 += mul(xi, next);
            cur = next;
        }
        a0 += mul(x(w[m]), cur);
        out[lag] = a0;
        out[lag + 1] = a1;
        lag += 2;
    }
    if lag < out.len() {
        out[lag] = w[..n - lag]
            .iter()
            .zip(&w[lag..])
            .map(|(&a, &b)| mul(x(a), x(b)))
            .sum();
    }
}

/// AVX2 lag sums: `_mm256_mul_epi32` is exactly the sign-extended low-32-bit
/// product the scalar twin forms, four samples at a time. Lags go in groups
/// of four sharing each `y` load, one accumulator per lag, so the loop is
/// bound by loads rather than by an add chain. Integer, so neither the lane
/// nor the group order matters (gated by `autocorr_int_avx2_matches_scalar`).
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn autocorr_int_avx2(w: &[u64], out: &mut [i64]) {
    // Lags in groups of up to thirteen: each group loads `x[i]` once for all of
    // its lags, and thirteen accumulators, that load and one product are the
    // most that fit the sixteen ymm registers. So the nine lags of level 5 and
    // the thirteen of level 8 are one pass over the samples each.
    let mut lag0 = 0;
    while lag0 < out.len() {
        let k = (out.len() - lag0).min(13);
        macro_rules! group {
            ($($k:literal)+) => {
                match k {
                    $($k => lag_group::<$k>(w, lag0, out),)+
                    _ => unreachable!("at most 13 lags"),
                }
            };
        }
        group!(1 2 3 4 5 6 7 8 9 10 11 12 13);
        lag0 += k;
    }
}

/// Lags `lag0..lag0 + K` of [`autocorr_int_avx2`]: vector over the range
/// every lag in the group covers, then each lag's own scalar tail.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn lag_group<const K: usize>(w: &[u64], lag0: usize, out: &mut [i64]) {
    use core::arch::x86_64::*;
    let n = w.len();
    let p = w.as_ptr();
    let m = n - (lag0 + K - 1);
    let mut acc = [_mm256_setzero_si256(); K];
    // A macro, not a closure, which stayed out of line for the widest groups
    // with the sums in memory.
    macro_rules! step {
        ($at:expr) => {
            let at = $at;
            let y = _mm256_loadu_si256(at as *const __m256i);
            for (j, a) in acc.iter_mut().enumerate() {
                let x = _mm256_loadu_si256(at.add(lag0 + j) as *const __m256i);
                *a = _mm256_add_epi64(*a, _mm256_mul_epi32(x, y));
            }
        };
    }
    let mut done = 0;
    // Two vectors a trip halve the loop's own share, but need the registers.
    if K <= 10 {
        while done + 8 <= m {
            step!(p.add(done));
            step!(p.add(done + 4));
            done += 8;
        }
    }
    while done + 4 <= m {
        step!(p.add(done));
        done += 4;
    }
    for (j, a) in acc.iter().enumerate() {
        let lag = lag0 + j;
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, *a);
        let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        for i in done..n - lag {
            sum += (w[lag + i] as i32 as i64) * (w[i] as i32 as i64);
        }
        out[lag] = sum;
    }
}

/// The float autocorrelation the integer one replaced — the test oracle.
#[cfg(test)]
fn autocorr_f64(samples: &[i32], win: &[f64], max_order: usize) -> Vec<f64> {
    let x: Vec<f64> = samples
        .iter()
        .zip(win)
        .map(|(&s, &g)| s as f64 * g)
        .collect();
    (0..=max_order)
        .map(|lag| (0..x.len() - lag).map(|i| x[i] * x[i + lag]).sum())
        .collect()
}

/// Levinson-Durbin, error-only pass: fills `errs[i]` with the residual energy
/// after order i+1 and returns how many orders were reachable before the
/// recursion exhausted numerically. No per-order coefficient allocation —
/// [`levinson_coeffs`] re-derives the chosen order's coefficients on demand
/// (O(order²), amortized to nothing next to the O(order·n) autocorrelation).
fn levinson_errs(autoc: &[f64], max_order: usize, errs: &mut [f64; 32]) -> usize {
    let mut lpc = [0.0f64; 32];
    let mut err = autoc[0];
    let mut found = 0usize;
    for i in 0..max_order {
        if err <= 0.0 {
            break; // numerically exhausted; keep the orders found so far
        }
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        for j in 0..(i / 2) {
            let tmp = lpc[j];
            lpc[j] = tmp + r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
        }
        if i & 1 == 1 {
            lpc[i / 2] += r * lpc[i / 2];
        }
        err *= 1.0 - r * r;
        errs[i] = err;
        found = i + 1;
    }
    found
}

/// Coefficients for one specific order, re-running the recursion. The
/// PREDICTOR coefficients are the negation of the AR solution (libFLAC's
/// `lp_coeff = -lpc`).
fn levinson_coeffs(autoc: &[f64], order: usize) -> Vec<f64> {
    let mut lpc = [0.0f64; 32];
    let mut err = autoc[0];
    for i in 0..order {
        debug_assert!(err > 0.0, "caller checked reachability via levinson_errs");
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        for j in 0..(i / 2) {
            let tmp = lpc[j];
            lpc[j] = tmp + r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
        }
        if i & 1 == 1 {
            lpc[i / 2] += r * lpc[i / 2];
        }
        err *= 1.0 - r * r;
    }
    lpc[..order].iter().map(|&c| -c).collect()
}

/// Quantize float LPC coefficients to `precision`-bit integers + a NON-negative
/// shift, with libFLAC-style rounding error feedback.
fn quantize_lpc(lpc: &[f64], precision: u32) -> Option<(Vec<i32>, i32)> {
    let cmax = lpc.iter().fold(0.0f64, |m, &c| m.max(c.abs()));
    if !cmax.is_finite() || cmax <= 0.0 {
        return None;
    }
    let exp = math::floor(math::log2(cmax)) as i32 + 1; // frexp exponent of cmax
    let shift = (precision as i32 - exp - 1).clamp(0, 15);
    let qmax = (1i32 << (precision - 1)) - 1;
    let qmin = -(1i32 << (precision - 1));
    let scale = math::exp2(shift as f64);
    let mut error = 0.0f64;
    let mut qlp = Vec::with_capacity(lpc.len());
    for &c in lpc {
        let v = c * scale + error;
        let q = math::round(v).clamp(qmin as f64, qmax as f64);
        error = v - q;
        qlp.push(q as i32);
    }
    if qlp.iter().all(|&q| q == 0) {
        return None; // no predictive power left after quantization
    }
    Some((qlp, shift))
}

/// LPC residual using the quantized coefficients — exact arithmetic the
/// decoder inverts, so it round-trips losslessly.
///
/// The vector kernels sum in `i32` lanes, two taps to a `vpmaddwd`. Samples
/// that fit `i16` go in whole when `Σ|c|` times their peak proves every partial
/// sum does too. Anything wider is split into its low 12 bits and the rest,
/// which are summed apart: with coefficients below 2^15, at most 12 of them and
/// samples below 2^25 both sums stay below 2^31, and they combine exactly (see
/// [`lpc_residual_split`]). Gated by `lpc_residual_avx2_matches_scalar`.
fn lpc_residual(
    samples: &[i32],
    qlp: &[i32],
    shift: i32,
    order: usize,
    peak: u32,
    pairs: &mut Vec<u64>,
) -> Vec<i32> {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if samples.len() > order + 8
        && order <= LPC_MAX_ORDER
        && std::arch::is_x86_feature_detected!("avx2")
    {
        let sum_abs: u64 = qlp[..order].iter().map(|&c| c.unsigned_abs() as u64).sum();
        let bits = u32::BITS - peak.leading_zeros();
        if bits <= 15 && sum_abs << bits < 1 << 31 {
            // SAFETY: AVX2 checked above, the bounds just proven.
            return unsafe { lpc_residual_pairs(samples, qlp, shift, order, pairs) };
        }
        if bits <= 27 && sum_abs << bits.saturating_sub(SPLIT_BITS).max(SPLIT_BITS) < 1 << 31 {
            // SAFETY: AVX2 checked above, the bounds just proven.
            return unsafe { lpc_residual_split(samples, qlp, shift, order, pairs) };
        }
    }
    let _ = pairs; // only the vector kernels need it
    lpc_residual_scalar(samples, qlp, shift, order, peak)
}

/// Tap pairs of the longest predictor.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const TAP_PAIRS: usize = LPC_MAX_ORDER.div_ceil(2);

/// Two neighbouring samples or coefficients as the `i16` halves of one word.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[inline(always)]
fn halves(first: i32, second: i32) -> u32 {
    (first as u32 & 0xffff) | (second as u32) << 16
}

/// The coefficients in pairs, one pair to a vector. The last of an odd order is
/// paired with a zero, so what stands before the first sample does not matter.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn tap_pairs(qlp: &[i32]) -> [core::arch::x86_64::__m256i; TAP_PAIRS] {
    use core::arch::x86_64::*;
    let mut taps = [_mm256_setzero_si256(); TAP_PAIRS];
    for (t, c) in taps.iter_mut().zip(qlp.chunks(2)) {
        *t = _mm256_set1_epi32(halves(c[0], c.get(1).copied().unwrap_or(0)) as i32);
    }
    taps
}

/// The LPC residual for samples that fit `i16`: one `vpmaddwd` takes two taps in
/// each of eight lanes, over an array that holds every sample with the one
/// before it. `pairs` is scratch.
///
/// # Safety
/// AVX2 must be available, `order` in `1..=LPC_MAX_ORDER`, every |sample| below
/// 2^15 and `Σ|c|` times their bound below 2^31.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn lpc_residual_pairs(
    samples: &[i32],
    qlp: &[i32],
    shift: i32,
    order: usize,
    pairs: &mut Vec<u64>,
) -> Vec<i32> {
    use core::arch::x86_64::*;

    /// `out[i] = x[i] - (Σ c·x >> shift)` for `i` in `order..`, whole vectors
    /// only; returns where it stopped. `T` pairs of taps.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn run<const T: usize>(
        x: &[i32],
        pairs: *const u32,
        taps: &[__m256i; TAP_PAIRS],
        shift: i32,
        order: usize,
        out: *mut i32,
    ) -> usize {
        let taps: &[__m256i; T] = taps[..T].try_into().expect("T pairs");
        let shift = _mm_cvtsi32_si128(shift);
        let mut i = order;
        while i + 8 <= x.len() {
            let mut sum = _mm256_setzero_si256();
            for (t, &c) in taps.iter().enumerate() {
                let x = _mm256_loadu_si256(pairs.add(i - 1 - 2 * t) as *const __m256i);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, c));
            }
            let x = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
            let r = _mm256_sub_epi32(x, _mm256_sra_epi32(sum, shift));
            _mm256_storeu_si256(out.add(i - order) as *mut __m256i, r);
            i += 8;
        }
        i
    }

    let n = samples.len();
    let pairs = room(pairs, n);
    pair_up(samples, |s| s, pairs);
    let taps = tap_pairs(&qlp[..order]);
    let mut res: Vec<i32> = Vec::with_capacity(n - order);
    let out = res.as_mut_ptr();
    let x = pairs.as_ptr().cast();
    let done = match order.div_ceil(2) {
        1 => run::<1>(samples, x, &taps, shift, order, out),
        2 => run::<2>(samples, x, &taps, shift, order, out),
        3 => run::<3>(samples, x, &taps, shift, order, out),
        4 => run::<4>(samples, x, &taps, shift, order, out),
        5 => run::<5>(samples, x, &taps, shift, order, out),
        _ => run::<6>(samples, x, &taps, shift, order, out),
    };
    // SAFETY: `order..done` were written just now.
    res.set_len(done - order);
    for i in done..n {
        let sum: i32 = (0..order).map(|j| qlp[j] * samples[i - 1 - j]).sum();
        res.push(samples[i] - (sum >> shift));
    }
    res
}

/// Where [`lpc_residual_split`] cuts a sample in two.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
const SPLIT_BITS: u32 = 12;

/// The LPC residual for wider samples. With `s = hi · 2^12 + lo`, `0 <= lo <
/// 2^12`, the prediction sum is `H · 2^12 + L` of the sums over the halves, and
/// shifting it right by `n` gives `(H + (L >> 12)) >> (n - 12)` from 12 up and
/// `(H << (12 - n)) + (L >> n)` below: the floor of the whole sum, modulo 2^32
/// as the decoder takes it. `pairs` is scratch.
///
/// # Safety
/// AVX2 must be available, `order` in `1..=LPC_MAX_ORDER`, every |sample| below
/// 2^27 and `Σ|c|` times the bound of either half below 2^31.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn lpc_residual_split(
    samples: &[i32],
    qlp: &[i32],
    shift: i32,
    order: usize,
    pairs: &mut Vec<u64>,
) -> Vec<i32> {
    use core::arch::x86_64::*;

    /// As `run` in [`lpc_residual_pairs`], over the pairs of low and of high
    /// halves.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn run<const T: usize, const SHORT: bool>(
        x: &[i32],
        (low, high): (*const u32, *const u32),
        taps: &[__m256i; TAP_PAIRS],
        shift: u32,
        order: usize,
        out: *mut i32,
    ) -> usize {
        let taps: &[__m256i; T] = taps[..T].try_into().expect("T pairs");
        let rest = _mm_cvtsi32_si128(shift.abs_diff(SPLIT_BITS) as i32);
        let shift = _mm_cvtsi32_si128(shift as i32);
        let mut i = order;
        while i + 8 <= x.len() {
            let mut l = _mm256_setzero_si256();
            let mut h = _mm256_setzero_si256();
            for (t, &c) in taps.iter().enumerate() {
                let at = i - 1 - 2 * t;
                let x = _mm256_loadu_si256(low.add(at) as *const __m256i);
                l = _mm256_add_epi32(l, _mm256_madd_epi16(x, c));
                let x = _mm256_loadu_si256(high.add(at) as *const __m256i);
                h = _mm256_add_epi32(h, _mm256_madd_epi16(x, c));
            }
            let p = if SHORT {
                _mm256_add_epi32(_mm256_sll_epi32(h, rest), _mm256_sra_epi32(l, shift))
            } else {
                let l = _mm256_srai_epi32::<{ SPLIT_BITS as i32 }>(l);
                _mm256_sra_epi32(_mm256_add_epi32(h, l), rest)
            };
            let x = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(out.add(i - order) as *mut __m256i, _mm256_sub_epi32(x, p));
            i += 8;
        }
        i
    }

    let n = samples.len();
    let low = |s: i32| s & ((1 << SPLIT_BITS) - 1);
    let high = |s: i32| s >> SPLIT_BITS;
    let (lows, highs) = room(pairs, 2 * n).split_at_mut(n);
    pair_up(samples, low, lows);
    pair_up(samples, high, highs);
    let taps = tap_pairs(&qlp[..order]);
    let mut res: Vec<i32> = Vec::with_capacity(n - order);
    let out = res.as_mut_ptr();
    let x = (lows.as_ptr().cast(), highs.as_ptr().cast());
    let bits = shift as u32;
    macro_rules! run {
        ($($t:literal)+) => {
            match (order.div_ceil(2), bits < SPLIT_BITS) {
                $(
                    ($t, false) => run::<$t, false>(samples, x, &taps, bits, order, out),
                    ($t, true) => run::<$t, true>(samples, x, &taps, bits, order, out),
                )+
                _ => unreachable!("order is at most LPC_MAX_ORDER"),
            }
        };
    }
    let done = run!(1 2 3 4 5 6);
    // SAFETY: `order..done` were written just now.
    res.set_len(done - order);
    for i in done..n {
        let sum: i64 = (0..order)
            .map(|j| qlp[j] as i64 * samples[i - 1 - j] as i64)
            .sum();
        res.push(samples[i].wrapping_sub((sum >> shift) as i32));
    }
    res
}

/// `peak` is the OR of `|s|` over `samples` (its bit length bounds every
/// sample), as [`autocorrelation`] returns it for the same samples.
fn lpc_residual_scalar(
    samples: &[i32],
    qlp: &[i32],
    shift: i32,
    order: usize,
    peak: u32,
) -> Vec<i32> {
    #[inline(always)]
    fn run<const ORDER: usize>(samples: &[i32], qlp: &[i32], shift: i32) -> Vec<i32> {
        let mut res = Vec::with_capacity(samples.len() - ORDER);
        // i32 coefficients so every product is a 32×32→64 widening multiply
        // (the pattern LLVM lowers to pmuldq lanes).
        let mut coeffs = [0i32; 32];
        coeffs[..ORDER].copy_from_slice(&qlp[..ORDER]);
        for i in ORDER..samples.len() {
            let mut sum: i64 = 0;
            for j in 0..ORDER {
                sum += coeffs[j] as i64 * samples[i - 1 - j] as i64;
            }
            res.push(samples[i].wrapping_sub((sum >> shift) as i32));
        }
        res
    }
    // 32-bit prediction when it provably cannot overflow: every partial sum
    // is bounded by Σ|c|·max|s| < Σ|c|·2^bits(max|s|). When that is below
    // 2^31 the i32 sum equals the i64 one, and so does `sum >> shift` — on a
    // 32-bit core one multiply and one add per tap instead of a widening
    // multiply pair and a 64-bit add with carry. (libFLAC makes the same
    // 32/64-bit split, from bit depths; this one uses the block's own peak,
    // which the autocorrelation already measured — no extra pass.)
    debug_assert_eq!(peak, samples.iter().fold(0, |a, &s| a | s.unsigned_abs()));
    let sum_abs: u64 = qlp[..order].iter().map(|&c| c.unsigned_abs() as u64).sum();
    if sum_abs << (u32::BITS - peak.leading_zeros()) < 1u64 << 31 {
        #[inline(always)]
        fn run32<const ORDER: usize>(samples: &[i32], qlp: &[i32], shift: i32) -> Vec<i32> {
            let mut res = Vec::with_capacity(samples.len() - ORDER);
            let mut coeffs = [0i32; 32];
            coeffs[..ORDER].copy_from_slice(&qlp[..ORDER]);
            for i in ORDER..samples.len() {
                let mut sum: i32 = 0;
                for j in 0..ORDER {
                    sum += coeffs[j] * samples[i - 1 - j];
                }
                res.push(samples[i] - (sum >> shift));
            }
            res
        }
        return match order {
            1 => run32::<1>(samples, qlp, shift),
            2 => run32::<2>(samples, qlp, shift),
            3 => run32::<3>(samples, qlp, shift),
            4 => run32::<4>(samples, qlp, shift),
            5 => run32::<5>(samples, qlp, shift),
            6 => run32::<6>(samples, qlp, shift),
            7 => run32::<7>(samples, qlp, shift),
            8 => run32::<8>(samples, qlp, shift),
            9 => run32::<9>(samples, qlp, shift),
            10 => run32::<10>(samples, qlp, shift),
            11 => run32::<11>(samples, qlp, shift),
            12 => run32::<12>(samples, qlp, shift),
            _ => {
                let mut res = Vec::with_capacity(samples.len() - order);
                for i in order..samples.len() {
                    let mut sum: i32 = 0;
                    for j in 0..order {
                        sum += qlp[j] * samples[i - 1 - j];
                    }
                    res.push(samples[i] - (sum >> shift));
                }
                res
            }
        };
    }
    match order {
        1 => run::<1>(samples, qlp, shift),
        2 => run::<2>(samples, qlp, shift),
        3 => run::<3>(samples, qlp, shift),
        4 => run::<4>(samples, qlp, shift),
        5 => run::<5>(samples, qlp, shift),
        6 => run::<6>(samples, qlp, shift),
        7 => run::<7>(samples, qlp, shift),
        8 => run::<8>(samples, qlp, shift),
        9 => run::<9>(samples, qlp, shift),
        10 => run::<10>(samples, qlp, shift),
        11 => run::<11>(samples, qlp, shift),
        12 => run::<12>(samples, qlp, shift),
        _ => {
            let mut res = Vec::with_capacity(samples.len() - order);
            for i in order..samples.len() {
                let mut sum: i64 = 0;
                for j in 0..order {
                    sum += qlp[j] as i64 * samples[i - 1 - j] as i64;
                }
                res.push(samples[i].wrapping_sub((sum >> shift) as i32));
            }
            res
        }
    }
}

/// A complete LPC subframe candidate + its total bit cost.
struct LpcCandidate {
    order: usize,
    /// Coefficient precision in bits (the subframe's `qlp precision`).
    precision: u32,
    qlp: Vec<i32>,
    shift: i32,
    res: Vec<i32>,
    plan: ResidualPlan,
    bits: u64,
}

/// An estimated (not yet realized) LPC candidate: chosen order + float
/// coefficients + the Levinson bit estimate that ranked it.
#[derive(Clone)]
struct LpcEstimate {
    order: usize,
    coeffs: Vec<f64>,
    est_bits: f64,
    /// OR of `|s|` over the samples this estimate describes (from the
    /// autocorrelation), for the residual's 32-bit bound.
    peak: u32,
}

/// When two windows' estimates are within this relative margin, both are
/// realized exactly and compared — outside it, only the estimated winner is.
/// (The second window wins ~63% of subframes on real music, so it can never
/// be dropped outright; this only prunes the clear-loser realizations.)
const WINDOW_EST_MARGIN: f64 = 0.02;

/// Realize the best LPC subframe from precomputed per-window estimates:
/// realize the estimated winner exactly, and a runner-up only when its
/// estimate is within [`WINDOW_EST_MARGIN`]. None if degenerate.
fn realize_best_window(
    samples: &[i32],
    bps: u32,
    ests: &[Option<LpcEstimate>],
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> Option<LpcCandidate> {
    let best_est = ests
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.as_ref().map(|e| (i, e.est_bits)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?
        .0;

    let mut best: Option<(usize, LpcCandidate)> = None;
    for (widx, est) in ests.iter().enumerate() {
        let Some(est) = est else { continue };
        if widx != best_est {
            let winner = ests[best_est].as_ref().expect("winner exists").est_bits;
            if est.est_bits > winner * (1.0 + WINDOW_EST_MARGIN) {
                continue; // clear loser: skip the expensive realization
            }
        }
        if let Some(c) = realize_lpc(samples, bps, est, stats, &mut *scratch) {
            if best.as_ref().is_none_or(|(_, b)| c.bits < b.bits) {
                best = Some((widx, c));
            }
        }
    }
    let (widx, cand) = best?;
    if widx == 1 {
        stats.lpc_window_second_won += 1;
    }
    Some(cand)
}

/// The cheap half of an LPC candidate: autocorrelation + Levinson + order
/// selection from residual energy. No residual computed yet. `flat`: what this
/// block's windows share, when there will be more than one.
fn lpc_estimate(
    samples: &[i32],
    bps: u32,
    max_order: usize,
    win: Window,
    flat: Option<&mut Option<FlatMiddle>>,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> Option<LpcEstimate> {
    let n = samples.len();
    let peak = match flat {
        Some(flat) => autocorrelation_shared(samples, max_order, win, &mut *scratch, flat),
        None => autocorrelation(samples, max_order, win, &mut *scratch),
    };
    let autoc = &scratch.autoc;
    if autoc[0] <= 0.0 {
        return None;
    }
    let mut errs = [0.0f64; 32];
    let found = levinson_errs(autoc, max_order, &mut errs);
    if found == 0 {
        return None;
    }
    if found < max_order {
        stats.lpc_levinson_exhausted += 1;
    }
    // Pick the order from the Levinson residual energy (header cost vs the
    // entropy of a residual with that variance).
    let mut best_idx = 0usize;
    let mut best_est = f64::INFINITY;
    for (idx, &err) in errs[..found].iter().enumerate() {
        let order = idx + 1;
        let var = err / n as f64;
        let bits_per = if var > 0.0 {
            (0.5 * math::log2(var)).max(0.0)
        } else {
            0.0
        };
        let est = order as f64 * (bps + LPC_PRECISION) as f64 + bits_per * (n - order) as f64;
        if est < best_est {
            best_est = est;
            best_idx = idx;
        }
    }
    let coeffs = levinson_coeffs(autoc, best_idx + 1);
    Some(LpcEstimate {
        order: best_idx + 1,
        coeffs,
        est_bits: best_est,
        peak,
    })
}

/// The expensive half: quantize, compute the exact residual, plan partitions.
fn realize_lpc(
    samples: &[i32],
    bps: u32,
    est: &LpcEstimate,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> Option<LpcCandidate> {
    let n = samples.len();
    let order = est.order;
    let Some((qlp, shift)) = quantize_lpc(&est.coeffs, LPC_PRECISION) else {
        stats.lpc_quantize_failed += 1;
        return None;
    };
    let res = lpc_residual(samples, &qlp, shift, order, est.peak, &mut scratch.words);
    let plan = plan_partitions(&res, n, order, scratch);
    // hdr(8) + warm-up + precision(4) + shift(5) + coeffs + residual hdr(6) + body.
    let bits =
        8 + order as u64 * bps as u64 + 4 + 5 + order as u64 * LPC_PRECISION as u64 + 6 + plan.bits;
    Some(LpcCandidate {
        order,
        precision: LPC_PRECISION,
        qlp,
        shift,
        res,
        plan,
        bits,
    })
}

// ---------------------------------------------------------------------------
// Subframe selection
// ---------------------------------------------------------------------------

/// One-pass FIXED-order estimator: |residual| sums for orders 0..=4 via the
/// direct difference formulas — no allocation, single sweep (the libFLAC
/// order-selection method). Returns the chosen order and its |residual| sum.
/// Integer math, so the AVX2 kernel is exact (gated by
/// `fixed_sums_avx2_matches_scalar`).
fn fixed_order_estimate(samples: &[i32], bps: u32) -> (usize, u64) {
    // The AVX2 lane schedule needs |order-4 residual| < 2^(bps + 3) in i32
    // lanes; wider input takes `fixed_sums_wide` (i64) and never gets here.
    debug_assert!(bps <= 25, "wide input uses fixed_sums_wide");
    let n = samples.len();
    let max_order = 4.min(n.saturating_sub(1));
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    let sums = if n >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by the runtime AVX2 check.
        unsafe { fixed_sums_avx2(samples, bps) }
    } else {
        fixed_sums_scalar(samples)
    };
    #[cfg(not(all(target_arch = "x86_64", feature = "std")))]
    let sums = {
        let _ = bps; // only the AVX2 kernel's lane-width schedule reads it
        fixed_sums_scalar(samples)
    };

    let mut best = 0usize;
    for order in 1..=max_order {
        if sums[order] < sums[best] {
            best = order;
        }
    }
    (best, sums[best])
}

fn fixed_sums_scalar(samples: &[i32]) -> [u64; 5] {
    let n = samples.len();
    let mut sums = [0u64; 5];
    // Ramp-in: orders become defined at i >= order.
    for i in 0..n.min(4) {
        let s = |j: usize| samples[i - j] as i64;
        sums[0] += s(0).unsigned_abs();
        if i >= 1 {
            sums[1] += (s(0) - s(1)).unsigned_abs();
        }
        if i >= 2 {
            sums[2] += (s(0) - 2 * s(1) + s(2)).unsigned_abs();
        }
        if i >= 3 {
            sums[3] += (s(0) - 3 * s(1) + 3 * s(2) - s(3)).unsigned_abs();
        }
    }
    if n <= 4 {
        return sums;
    }
    // Steady state: one pass with the previous sample and the previous
    // order-1..3 differences in registers; the order-k difference is the first
    // difference of the order-(k-1) one, which is the direct formula exactly,
    // as integers. |sample| < 2^25 (24-bit + side), so the order-k difference
    // is below 2^(25+k) <= 2^29: exact in i32, and four samples' worth fits a
    // u32 partial sum, folded into the u64 totals once per 4 samples. (On a
    // 32-bit core: one-instruction subtracts and `abs` instead of 64-bit
    // multiply/add/abs sequences, and no per-sample call.)
    let mut prev = samples[3];
    let mut d1 = samples[3] - samples[2];
    let mut d2 = d1 - (samples[2] - samples[1]);
    let mut d3 = d2 - ((samples[2] - samples[1]) - (samples[1] - samples[0]));
    macro_rules! step {
        ($s0:expr, $p:ident) => {{
            let s0: i32 = $s0;
            let e1 = s0 - prev;
            let e2 = e1 - d1;
            let e3 = e2 - d2;
            let e4 = e3 - d3;
            $p[0] += s0.unsigned_abs();
            $p[1] += e1.unsigned_abs();
            $p[2] += e2.unsigned_abs();
            $p[3] += e3.unsigned_abs();
            $p[4] += e4.unsigned_abs();
            prev = s0;
            d1 = e1;
            d2 = e2;
            d3 = e3;
        }};
    }
    let mut chunks = samples[4..].chunks_exact(4);
    for c in &mut chunks {
        let mut p = [0u32; 5];
        step!(c[0], p);
        step!(c[1], p);
        step!(c[2], p);
        step!(c[3], p);
        for (s, v) in sums.iter_mut().zip(p) {
            *s += v as u64;
        }
    }
    let mut p = [0u32; 5];
    for &s0 in chunks.remainder() {
        step!(s0, p);
    }
    for (s, v) in sums.iter_mut().zip(p) {
        *s += v as u64;
    }
    sums
}

/// 8-lane i32 differences (nested first-differences give every order), then
/// abs + widening u64 accumulation. Bounded: |sample| < 2^25 (24-bit + side),
/// order-4 coefficient sum 16 ⇒ every intermediate fits i32.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn fixed_sums_avx2(samples: &[i32], bps: u32) -> [u64; 5] {
    use core::arch::x86_64::*;
    let n = samples.len();
    debug_assert!(n >= 16);

    // |residual| of order k is below 2^k * 2^(bps - 1), so order 4's is below
    // 2^(bps + 3) and `m` of them sum inside a u32 lane when
    // m <= 2^(29 - bps). The absolute values accumulate in u32 lanes -- two
    // instructions per order per vector -- and widen to the u64 totals once
    // per `m` vectors: every 8192 at 16-bit (never, within a block), every 32
    // at 24. Widening every vector, as before, was six per order.
    let m = 1usize << 29u32.saturating_sub(bps).min(20);
    #[inline(always)]
    unsafe fn widen(acc: &mut __m256i, a: __m256i) {
        let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(a));
        let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(a, 1));
        *acc = _mm256_add_epi64(*acc, _mm256_add_epi64(lo, hi));
    }
    #[inline(always)]
    unsafe fn hsum(acc: __m256i) -> u64 {
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let s = _mm_add_epi64(lo, hi);
        (_mm_cvtsi128_si64(s) as u64).wrapping_add(_mm_extract_epi64(s, 1) as u64)
    }

    let p = samples.as_ptr();
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut a4 = _mm256_setzero_si256();
    let mut i = 4usize;
    while i + 8 <= n {
        let mut b = [_mm256_setzero_si256(); 5];
        // A counted trip, not a two-condition test per vector: the bound
        // check (`cnt < m && i + 8 <= n`) was a quarter of the loop body.
        for _ in 0..m.min((n - i) / 8) {
            let s0 = _mm256_loadu_si256(p.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(p.add(i - 1) as *const __m256i);
            let s2 = _mm256_loadu_si256(p.add(i - 2) as *const __m256i);
            let s3 = _mm256_loadu_si256(p.add(i - 3) as *const __m256i);
            let s4 = _mm256_loadu_si256(p.add(i - 4) as *const __m256i);
            let r1 = _mm256_sub_epi32(s0, s1);
            let d1 = _mm256_sub_epi32(s1, s2); // r1 shifted one sample back
            let r2 = _mm256_sub_epi32(r1, d1);
            let d2 = _mm256_sub_epi32(d1, _mm256_sub_epi32(s2, s3)); // r2 shifted
            let r3 = _mm256_sub_epi32(r2, d2);
            let e2 = _mm256_sub_epi32(_mm256_sub_epi32(s2, s3), _mm256_sub_epi32(s3, s4));
            let d3 = _mm256_sub_epi32(d2, e2); // r3 shifted
            let r4 = _mm256_sub_epi32(r3, d3);
            b[0] = _mm256_add_epi32(b[0], _mm256_abs_epi32(s0));
            b[1] = _mm256_add_epi32(b[1], _mm256_abs_epi32(r1));
            b[2] = _mm256_add_epi32(b[2], _mm256_abs_epi32(r2));
            b[3] = _mm256_add_epi32(b[3], _mm256_abs_epi32(r3));
            b[4] = _mm256_add_epi32(b[4], _mm256_abs_epi32(r4));
            i += 8;
        }
        widen(&mut a0, b[0]);
        widen(&mut a1, b[1]);
        widen(&mut a2, b[2]);
        widen(&mut a3, b[3]);
        widen(&mut a4, b[4]);
    }
    let mut sums = [hsum(a0), hsum(a1), hsum(a2), hsum(a3), hsum(a4)];

    // Head (order-0 covers 0..4 + ramp-in of orders 1..3) and tail, scalar.
    for &v in &samples[..4.min(n)] {
        sums[0] += (v as i64).unsigned_abs();
    }
    for j in 1..n.min(4) {
        let s = |k: usize| samples[j - k] as i64;
        sums[1] += (s(0) - s(1)).unsigned_abs();
        if j >= 2 {
            sums[2] += (s(0) - 2 * s(1) + s(2)).unsigned_abs();
        }
        if j >= 3 {
            sums[3] += (s(0) - 3 * s(1) + 3 * s(2) - s(3)).unsigned_abs();
        }
    }
    for j in i..n {
        let s0 = samples[j] as i64;
        let s1 = samples[j - 1] as i64;
        let s2 = samples[j - 2] as i64;
        let s3 = samples[j - 3] as i64;
        let s4 = samples[j - 4] as i64;
        sums[0] += s0.unsigned_abs();
        sums[1] += (s0 - s1).unsigned_abs();
        sums[2] += (s0 - 2 * s1 + s2).unsigned_abs();
        sums[3] += (s0 - 3 * s1 + 3 * s2 - s3).unsigned_abs();
        sums[4] += (s0 - 4 * s1 + 6 * s2 - 4 * s3 + s4).unsigned_abs();
    }
    sums
}

/// Estimated single-partition Rice bit cost from a |residual| sum: pick the
/// parameter from the folded mean and price `Σ(u>>k) ≈ (Σu)>>k` (error < cnt).
fn rice_bits_estimate(abs_sum: u64, cnt: u64) -> u64 {
    if cnt == 0 {
        return 0;
    }
    let usum = abs_sum.saturating_mul(2); // zigzag(v) ∈ {2|v|, 2|v|−1}
    let mean = usum / cnt;
    let k = if mean > 0 {
        63 - mean.leading_zeros()
    } else {
        0
    }
    .min(RICE_KMAX as u32);
    // Check k−1, k, k+1 — the mean-derived parameter is within one of optimal.
    let mut best = u64::MAX;
    for kk in k.saturating_sub(1)..=(k + 1).min(RICE_KMAX as u32) {
        let bits = cnt * (1 + kk as u64) + (usum >> kk);
        best = best.min(bits);
    }
    best
}

/// The FIXED residual of one order via its direct formula — one vectorizable
/// pass, i32 arithmetic (bounded: |sample| < 2^25, coefficient sum ≤ 16 ⇒
/// |residual| < 2^30).
fn fixed_residual(samples: &[i32], order: usize) -> Vec<i32> {
    let n = samples.len();
    let mut res = Vec::with_capacity(n - order);
    match order {
        0 => res.extend_from_slice(samples),
        1 => {
            for i in 1..n {
                res.push(samples[i].wrapping_sub(samples[i - 1]));
            }
        }
        2 => {
            for i in 2..n {
                res.push(samples[i] - 2 * samples[i - 1] + samples[i - 2]);
            }
        }
        3 => {
            for i in 3..n {
                res.push(samples[i] - 3 * samples[i - 1] + 3 * samples[i - 2] - samples[i - 3]);
            }
        }
        4 => {
            for i in 4..n {
                res.push(
                    samples[i] - 4 * samples[i - 1] + 6 * samples[i - 2] - 4 * samples[i - 3]
                        + samples[i - 4],
                );
            }
        }
        _ => unreachable!("fixed order 0..=4"),
    }
    res
}

/// One coded subframe: its (possibly wasted-shifted) samples, effective bit
/// depth, and chosen encoding.
type Subframe<'a> = (Cow<'a, [i32]>, u32, SubframeChoice);

/// The chosen subframe encoding for a channel + its bit cost.
struct SubframeChoice {
    bits: u64,
    /// Trailing zero bits shifted out of every sample of this subframe
    /// (FLAC's wasted-bits field). The analysis ran on the SHIFTED samples at
    /// `bps - wasted`; `bits` includes the unary wasted-count header cost.
    wasted: u32,
    kind: SubframeKind,
}

/// Trailing zero bits common to every sample of the block (0 for all-zero
/// input — that's the CONSTANT path). This is what ffmpeg/libFLAC strip on
/// 16-bit-content-in-24-bit-container material, worth 8 bits/sample there.
fn detect_wasted(samples: &[i32], bps: u32) -> u32 {
    let mut acc = 0i32;
    for &v in samples {
        acc |= v;
        if acc & 1 != 0 {
            return 0; // early out: any odd sample kills the shift
        }
    }
    if acc == 0 {
        return 0;
    }
    (acc.trailing_zeros()).min(bps - 1)
}

enum SubframeKind {
    Constant(i32),
    Verbatim,
    Fixed {
        order: usize,
        res: Vec<i32>,
        plan: ResidualPlan,
    },
    Lpc(Box<LpcCandidate>),
}

/// The cheap phase of one arm's analysis: constant detection, LPC estimates
/// for every window, the fixed-order estimate — everything short of residual
/// realization. `est_bits` is the arm's estimated subframe cost, used for
/// stereo-mode gating before any expensive realization happens.
#[derive(Default)]
struct ArmEstimate {
    constant: Option<i32>,
    ests: Vec<Option<LpcEstimate>>,
    flat: Option<FlatMiddle>,
    est_bits: u64,
}

/// One arm's analysis input: samples with any wasted bits already shifted
/// out, the effective bit depth, and the wasted count for the header.
struct ArmInput<'a> {
    samples: alloc::borrow::Cow<'a, [i32]>,
    /// Effective coded depth: nominal bps − wasted.
    ebps: u32,
    wasted: u32,
}

impl<'a> ArmInput<'a> {
    /// Detect trailing-zero (wasted) bits and shift them out.
    fn prepare(samples: &'a [i32], bps: u32) -> ArmInput<'a> {
        let wasted = detect_wasted(samples, bps);
        if wasted == 0 {
            ArmInput {
                samples: alloc::borrow::Cow::Borrowed(samples),
                ebps: bps,
                wasted: 0,
            }
        } else {
            ArmInput {
                samples: alloc::borrow::Cow::Owned(samples.iter().map(|&v| v >> wasted).collect()),
                ebps: bps - wasted,
                wasted,
            }
        }
    }

    /// [`ArmInput::prepare`] for computed samples the arm can own outright
    /// (mid, side): with no wasted bits the vector moves in, no copy.
    fn prepare_owned(samples: Vec<i32>, bps: u32) -> ArmInput<'a> {
        let wasted = detect_wasted(&samples, bps);
        if wasted == 0 {
            return ArmInput {
                samples: alloc::borrow::Cow::Owned(samples),
                ebps: bps,
                wasted: 0,
            };
        }
        ArmInput {
            samples: alloc::borrow::Cow::Owned(samples.iter().map(|&v| v >> wasted).collect()),
            ebps: bps - wasted,
            wasted,
        }
    }

    /// Hand back the samples without materializing them: a borrow stays a
    /// borrow (no copy) and an owned shift moves out. The caller must keep the
    /// borrowed source alive until the subframe is written.
    fn into_cow(self) -> Cow<'a, [i32]> {
        self.samples
    }
}

fn estimate_arm(
    arm: &ArmInput<'_>,
    max_lpc_order: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> ArmEstimate {
    let samples: &[i32] = &arm.samples;
    let bps = arm.ebps;
    let n = samples.len();
    if samples.iter().all(|&s| s == samples[0]) {
        return ArmEstimate {
            constant: Some(samples[0]),
            ests: Vec::new(),
            flat: None,
            est_bits: 8 + arm.wasted as u64 + bps as u64,
        };
    }
    let max_order = max_lpc_order.min(n / 2);
    // Phase 1 estimates only the FIRST window — arm/mode ranking correlates
    // strongly across windows, so the second window's estimate is deferred to
    // realization (realize_arm), skipping two autocorrelations per pruned arm.
    let mut flat = None;
    let ests: Vec<Option<LpcEstimate>> = if max_order >= 1 {
        debug_assert_eq!(wins.n, n, "window cache not sized for this block");
        // Sized for every window: realize_arm appends the remaining windows'
        // estimates to this same Vec, so reserving the full window count here
        // saves it a re-grow.
        let mut v = Vec::with_capacity(WINDOW_ALPHAS.len());
        v.push(lpc_estimate(
            samples,
            bps,
            max_order,
            wins.get(0),
            (wins.count() > 1).then_some(&mut flat),
            stats,
            scratch,
        ));
        v
    } else {
        Vec::new()
    };
    let lpc_est = ests
        .iter()
        .flatten()
        .map(|e| e.est_bits)
        .fold(f64::INFINITY, f64::min);
    let verbatim = 8 + n as u64 * bps as u64;
    // The FIXED estimate is computed lazily in realize_arm — for arm RANKING
    // the LPC estimate suffices (FIXED wins only degenerate content, and pure
    // silence is already caught by the constant check above).
    let est_bits = if lpc_est.is_finite() {
        (lpc_est as u64).min(verbatim)
    } else {
        let (fx_order, fx_abs) = fixed_order_estimate(samples, bps);
        let fx_est = 8
            + fx_order as u64 * bps as u64
            + 6
            + rice_bits_estimate(fx_abs, (n - fx_order) as u64);
        fx_est.min(verbatim)
    };
    ArmEstimate {
        constant: None,
        ests,
        flat,
        est_bits: est_bits + arm.wasted as u64,
    }
}

/// The expensive phase: realize the estimated LPC winner (and close runner-up
/// windows), the estimate-gated FIXED plan, and pick the cheapest subframe.
/// The remaining windows' estimates (deferred by phase 1) are computed here.
fn realize_arm(
    arm: &ArmInput<'_>,
    est: ArmEstimate,
    max_lpc_order: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> SubframeChoice {
    let samples: &[i32] = &arm.samples;
    let bps = arm.ebps;
    // The wasted-bits header cost (unary count) rides on every kind's bits so
    // stereo-mode comparisons stay honest.
    let wb = arm.wasted as u64;
    let n = samples.len();
    if let Some(v) = est.constant {
        return SubframeChoice {
            bits: 8 + wb + bps as u64,
            wasted: arm.wasted,
            kind: SubframeKind::Constant(v),
        };
    }

    // Complete the window-estimate set (phase 1 only did window 0). Take the
    // phase-1 estimates by value (they are no longer needed by the caller) so
    // the window-0 estimate and its coefficients are not re-cloned here.
    let max_order = max_lpc_order.min(n / 2);
    let mut all_ests: Vec<Option<LpcEstimate>> = est.ests;
    let mut flat = est.flat;
    if max_order >= 1 {
        for k in all_ests.len()..wins.count() {
            all_ests.push(lpc_estimate(
                samples,
                bps,
                max_order,
                wins.get(k),
                Some(&mut flat),
                stats,
                &mut *scratch,
            ));
        }
    }
    let lpc = realize_best_window(samples, bps, &all_ests, stats, &mut *scratch);
    let lpc_bits = lpc.as_ref().map_or(u64::MAX, |c| c.bits.saturating_add(wb));

    // FIXED: one-pass order estimate, then the exact residual + partition
    // plan only when the estimate says FIXED could still beat the realized
    // LPC candidate (a wide 10% margin — partitioning can undercut the
    // single-partition estimate). LPC wins ~99.6% of real subframes, so this
    // skips the second-most-expensive per-arm stage almost always.
    let (fx_order, fx_abs) = fixed_order_estimate(samples, bps);
    let fx_est =
        8 + fx_order as u64 * bps as u64 + 6 + rice_bits_estimate(fx_abs, (n - fx_order) as u64);
    let fixed = if lpc.is_none() || fx_est <= lpc_bits.saturating_add(lpc_bits / 10) {
        let fx_res = fixed_residual(samples, fx_order);
        let fx_plan = plan_partitions(&fx_res, n, fx_order, &mut *scratch);
        let fixed_bits = 8 + wb + fx_order as u64 * bps as u64 + 6 + fx_plan.bits;
        Some((fx_res, fx_plan, fixed_bits))
    } else {
        None
    };
    let fixed_bits = fixed.as_ref().map_or(u64::MAX, |f| f.2);

    let verbatim_bits = 8 + wb + n as u64 * bps as u64;

    if lpc_bits <= fixed_bits && lpc_bits <= verbatim_bits {
        SubframeChoice {
            bits: lpc_bits,
            wasted: arm.wasted,
            kind: SubframeKind::Lpc(Box::new(lpc.unwrap())),
        }
    } else if let Some((fx_res, fx_plan, fixed_bits)) = fixed {
        if fixed_bits <= verbatim_bits {
            SubframeChoice {
                bits: fixed_bits,
                wasted: arm.wasted,
                kind: SubframeKind::Fixed {
                    order: fx_order,
                    res: fx_res,
                    plan: fx_plan,
                },
            }
        } else {
            SubframeChoice {
                bits: verbatim_bits,
                wasted: arm.wasted,
                kind: SubframeKind::Verbatim,
            }
        }
    } else {
        SubframeChoice {
            bits: verbatim_bits,
            wasted: arm.wasted,
            kind: SubframeKind::Verbatim,
        }
    }
}

/// Write the shared subframe-header prefix: padding bit, 6-bit type, and the
/// wasted-bits flag (+ unary count).
fn write_subframe_header(bw: &mut BitWriter, type_code: u64, wasted: u32, stats: &mut EncodeStats) {
    bw.write_bits(0, 1);
    bw.write_bits(type_code, 6);
    if wasted == 0 {
        bw.write_bits(0, 1);
    } else {
        stats.sub_wasted_bits += 1;
        bw.write_bits(1, 1);
        bw.write_zeros(wasted - 1); // unary: (wasted-1) zeros then a 1
        bw.write_bits(1, 1);
    }
}

fn write_subframe_from(
    bw: &mut BitWriter,
    samples: &[i32],
    bps: u32,
    choice: &SubframeChoice,
    stats: &mut EncodeStats,
) {
    match &choice.kind {
        SubframeKind::Constant(v) => {
            stats.sub_constant += 1;
            write_subframe_header(bw, 0b000000, choice.wasted, stats);
            bw.write_signed(*v as i64, bps);
        }
        SubframeKind::Verbatim => {
            stats.sub_verbatim += 1;
            write_subframe_header(bw, 0b000001, choice.wasted, stats);
            for &s in samples {
                bw.write_signed(s as i64, bps);
            }
        }
        SubframeKind::Fixed { order, res, plan } => {
            stats.sub_fixed += 1;
            stats.fixed_orders[*order] += 1;
            stats.partition_orders[plan.partition_order as usize] += 1;
            // FIXED, order in low 3 bits
            write_subframe_header(bw, 0b001000 | *order as u64, choice.wasted, stats);
            for &s in &samples[..*order] {
                bw.write_signed(s as i64, bps);
            }
            bw.write_bits(plan.method as u64, 2);
            bw.write_bits(plan.partition_order as u64, 4);
            write_partitioned_residual(bw, res, samples.len(), *order, plan);
        }
        SubframeKind::Lpc(c) => {
            stats.sub_lpc += 1;
            stats.partition_orders[c.plan.partition_order as usize] += 1;
            // LPC, (order-1) in low 5 bits
            write_subframe_header(bw, 0b100000 | (c.order as u64 - 1), choice.wasted, stats);
            for &s in &samples[..c.order] {
                bw.write_signed(s as i64, bps); // warm-up
            }
            bw.write_bits((c.precision - 1) as u64, 4); // qlp precision - 1
            bw.write_bits(c.shift as u64 & 0x1F, 5); // shift (non-negative, 5-bit)
            for &q in &c.qlp {
                bw.write_signed(q as i64, c.precision); // coefficients, qlp[0] first
            }
            bw.write_bits(c.plan.method as u64, 2);
            bw.write_bits(c.plan.partition_order as u64, 4);
            write_partitioned_residual(bw, &c.res, samples.len(), c.order, &c.plan);
        }
    }
}

// ---------------------------------------------------------------------------
// Wide (32-bit) subframes
// ---------------------------------------------------------------------------
//
// Above 24 bits the narrow kernels' bounds (|sample| < 2^25, i32 residual
// arithmetic, the AVX2 exactness guards) no longer hold, so the wide path has
// its own residual code: predictions in i64, and a candidate is eligible only
// when every residual fits 30 bits (|r| < 2^30), which keeps the i32 Rice
// machinery (zigzag, shifted sums, `write_rice`) exact. The analysis that is
// bit-depth independent is shared: windowed autocorrelation (exact for
// |sample| <= 2^31, see `autocorrelation`), Levinson, quantization and the
// partition planner. Nothing here runs for bps <= 24.

/// Highest LPC order the wide path searches. 32-bit streams are never
/// subset, so FLAC's 32 would be legal, but on a 384 kHz / 32-bit track 16
/// saved only 0.5% for 25% more encode time.
const WIDE_MAX_ORDER: usize = LPC_MAX_ORDER;

/// Largest residual magnitude (exclusive) the wide path codes.
const WIDE_RES_LIMIT: u64 = 1 << 30;

/// |residual| sums of the FIXED orders 0..=4, in i64 (the narrow
/// [`fixed_sums_scalar`] runs its steady state in i32).
fn fixed_sums_wide(samples: &[i32]) -> [u64; 5] {
    let mut sums = [0u64; 5];
    let x = |i: usize| samples[i] as i64;
    for i in 0..samples.len() {
        sums[0] += x(i).unsigned_abs();
        if i >= 1 {
            sums[1] += (x(i) - x(i - 1)).unsigned_abs();
        }
        if i >= 2 {
            sums[2] += (x(i) - 2 * x(i - 1) + x(i - 2)).unsigned_abs();
        }
        if i >= 3 {
            sums[3] += (x(i) - 3 * x(i - 1) + 3 * x(i - 2) - x(i - 3)).unsigned_abs();
        }
        if i >= 4 {
            sums[4] +=
                (x(i) - 4 * x(i - 1) + 6 * x(i - 2) - 4 * x(i - 3) + x(i - 4)).unsigned_abs();
        }
    }
    sums
}

/// The FIXED residual of one order in i64, or `None` if any residual reaches
/// [`WIDE_RES_LIMIT`].
fn fixed_residual_wide(samples: &[i32], order: usize) -> Option<Vec<i32>> {
    let x = |i: usize| samples[i] as i64;
    let mut res = Vec::with_capacity(samples.len() - order);
    for i in order..samples.len() {
        let r = match order {
            0 => x(i),
            1 => x(i) - x(i - 1),
            2 => x(i) - 2 * x(i - 1) + x(i - 2),
            3 => x(i) - 3 * x(i - 1) + 3 * x(i - 2) - x(i - 3),
            _ => x(i) - 4 * x(i - 1) + 6 * x(i - 2) - 4 * x(i - 3) + x(i - 4),
        };
        if r.unsigned_abs() >= WIDE_RES_LIMIT {
            return None;
        }
        res.push(r as i32);
    }
    Some(res)
}

/// The LPC residual in i64, or `None` if any residual reaches
/// [`WIDE_RES_LIMIT`]. Every product is below 2^31 · 2^13 and a sum of at
/// most 32 of them below 2^49, so the i64 accumulation is exact; the decoder
/// forms the same `sum >> shift`.
fn lpc_residual_wide(samples: &[i32], qlp: &[i32], shift: i32) -> Option<Vec<i32>> {
    #[inline(always)]
    fn run<const ORDER: usize>(samples: &[i32], qlp: &[i32], shift: i32) -> Option<Vec<i32>> {
        let mut coeffs = [0i64; 32];
        for (c, &q) in coeffs.iter_mut().zip(qlp) {
            *c = q as i64;
        }
        let mut res = Vec::with_capacity(samples.len() - ORDER);
        for i in ORDER..samples.len() {
            let mut sum = 0i64;
            for j in 0..ORDER {
                sum += coeffs[j] * samples[i - 1 - j] as i64;
            }
            let r = samples[i] as i64 - (sum >> shift);
            if r.unsigned_abs() >= WIDE_RES_LIMIT {
                return None;
            }
            res.push(r as i32);
        }
        Some(res)
    }
    match qlp.len() {
        1 => run::<1>(samples, qlp, shift),
        2 => run::<2>(samples, qlp, shift),
        3 => run::<3>(samples, qlp, shift),
        4 => run::<4>(samples, qlp, shift),
        5 => run::<5>(samples, qlp, shift),
        6 => run::<6>(samples, qlp, shift),
        7 => run::<7>(samples, qlp, shift),
        8 => run::<8>(samples, qlp, shift),
        9 => run::<9>(samples, qlp, shift),
        10 => run::<10>(samples, qlp, shift),
        11 => run::<11>(samples, qlp, shift),
        12 => run::<12>(samples, qlp, shift),
        order => {
            let mut res = Vec::with_capacity(samples.len() - order);
            for i in order..samples.len() {
                let sum: i64 = qlp
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| c as i64 * samples[i - 1 - j] as i64)
                    .sum();
                let r = samples[i] as i64 - (sum >> shift);
                if r.unsigned_abs() >= WIDE_RES_LIMIT {
                    return None;
                }
                res.push(r as i32);
            }
            Some(res)
        }
    }
}

/// A quantized wide LPC predictor with its exact residual, not yet
/// partition-planned; `est` is its Rice-estimated subframe size.
struct WideResidual {
    order: usize,
    qlp: Vec<i32>,
    shift: i32,
    res: Vec<i32>,
    est: u64,
}

fn wide_lpc_header_bits(order: usize, bps: u32) -> u64 {
    // hdr(8) + warm-up + precision(4) + shift(5) + coeffs + residual hdr(6).
    8 + order as u64 * bps as u64 + 4 + 5 + order as u64 * LPC_PRECISION as u64 + 6
}

impl WideResidual {
    fn plan(self, n: usize, bps: u32, scratch: &mut EncodeScratch) -> LpcCandidate {
        let plan = plan_partitions(&self.res, n, self.order, scratch);
        LpcCandidate {
            order: self.order,
            precision: LPC_PRECISION,
            bits: wide_lpc_header_bits(self.order, bps) + plan.bits,
            qlp: self.qlp,
            shift: self.shift,
            res: self.res,
            plan,
        }
    }
}

/// How many of [`SEG_WINDOWS`] the wide path tries at a compression level
/// (given as its LPC order cap).
fn wide_seg_windows(max_lpc_order: usize) -> usize {
    if max_lpc_order >= 12 {
        SEG_WINDOWS.len() // partial (2), (3) and punchout (3)
    } else if max_lpc_order >= 8 {
        5 // partial (2) and (3)
    } else {
        0
    }
}

/// Windowed autocorrelations (lags `0..=max_order`) of every window the wide
/// path tries: the two full-block Tukey windows, then the first `seg_windows`
/// of [`SEG_WINDOWS`] (when the block is large enough). Each piece's
/// autocorrelation is computed once and shared by the windows containing it.
fn wide_autocs(
    samples: &[i32],
    max_order: usize,
    seg_windows: usize,
    wins: &WindowCache,
    scratch: &mut EncodeScratch,
) -> Vec<[f64; WIDE_MAX_ORDER + 1]> {
    let n = samples.len();
    let set = wins.wide();
    let lags = max_order + 1;
    let mut out = Vec::with_capacity(2 + SEG_WINDOWS.len());
    for w in set.full.iter().take(WINDOW_ALPHAS.len()) {
        autocorrelation(samples, max_order, w.view(), &mut *scratch);
        let mut a = [0.0f64; WIDE_MAX_ORDER + 1];
        a[..lags].copy_from_slice(&scratch.autoc[..lags]);
        out.push(a);
    }
    if set.pieces.is_empty() {
        return out;
    }
    let mut piece_autoc: [Option<[f64; WIDE_MAX_ORDER + 1]>; PIECES.len()] = [None; PIECES.len()];
    for parts in &SEG_WINDOWS[..seg_windows.min(SEG_WINDOWS.len())] {
        let mut autoc = [0.0f64; WIDE_MAX_ORDER + 1];
        for &p in *parts {
            let pa = piece_autoc[p].get_or_insert_with(|| {
                let (d, i, j) = PIECES[p];
                let seg = &samples[n * i / d..n * j / d];
                autocorrelation(seg, max_order, set.pieces[p].view(), &mut *scratch);
                let mut a = [0.0f64; WIDE_MAX_ORDER + 1];
                a[..lags].copy_from_slice(&scratch.autoc[..lags]);
                a
            });
            for (acc, &v) in autoc[..lags].iter_mut().zip(&pa[..lags]) {
                *acc += v;
            }
        }
        out.push(autoc);
    }
    out
}

/// Levinson-Durbin keeping every order's predictor coefficients:
/// `coeffs[o - 1][..o]` for orders `1..=found` (returned). Same recursion as
/// [`levinson_errs`] / [`levinson_coeffs`].
fn levinson_all(
    autoc: &[f64],
    max_order: usize,
    coeffs: &mut [[f64; WIDE_MAX_ORDER]; WIDE_MAX_ORDER],
) -> usize {
    let mut lpc = [0.0f64; WIDE_MAX_ORDER];
    let mut err = autoc[0];
    let mut found = 0usize;
    for i in 0..max_order {
        if err <= 0.0 {
            break;
        }
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        for j in 0..(i / 2) {
            let tmp = lpc[j];
            lpc[j] = tmp + r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
        }
        if i & 1 == 1 {
            lpc[i / 2] += r * lpc[i / 2];
        }
        err *= 1.0 - r * r;
        for (c, &l) in coeffs[i].iter_mut().zip(&lpc[..=i]) {
            *c = -l;
        }
        found = i + 1;
    }
    found
}

/// Exact sums for the residual energy of any predictor of order `p <= maxp`
/// on one block: `Σ_{t=p}^{n-1} (Σ_i a_i x_{t-i})² = Σ_ij a_i a_j C_ij` with
/// `C_ij = Σ_{t=p}^{n-1} x_{t-i} x_{t-j}`, which is the full lag sum `S_k`
/// (`k = |i - j|`) minus the products before `t = p` (`head`) and past the
/// block's end (`tail`). All i128 and exact: on oversampled content the
/// residual energy is ~2^-40 of the signal's, a cancellation an f64 would not
/// survive.
struct WideCov {
    /// `maxp + 1`, the row length of `head` and `tail`.
    w: usize,
    /// `S_k = Σ_{u=k}^{n-1} x_u x_{u-k}`.
    lag: Vec<i128>,
    /// `head[k·w + m] = Σ_{u=k}^{m-1} x_u x_{u-k}` (`k <= m <= maxp`).
    head: Vec<i128>,
    /// `tail[k·w + i] = Σ_{u=n-i}^{n-1} x_u x_{u-k}` (`i <= maxp`).
    tail: Vec<i128>,
}

impl WideCov {
    /// Needs `x.len() >= 2 * maxp`.
    fn new(x: &[i32], maxp: usize) -> WideCov {
        let n = x.len();
        debug_assert!(n >= 2 * maxp);
        let w = maxp + 1;
        // |x| <= 2^31: each product is at most 2^62 and exact in i64; sums
        // of them are taken in i128.
        let prod = |u: usize, k: usize| (x[u] as i64 * x[u - k] as i64) as i128;
        let mut c = WideCov {
            w,
            lag: vec![0; w],
            head: vec![0; w * w],
            tail: vec![0; w * w],
        };
        for k in 0..=maxp {
            c.lag[k] = x[k..]
                .iter()
                .zip(&x[..n - k])
                .map(|(&a, &b)| (a as i64 * b as i64) as i128)
                .sum();
            for m in k + 1..=maxp {
                c.head[k * w + m] = c.head[k * w + m - 1] + prod(m - 1, k);
            }
            for i in 1..=maxp {
                c.tail[k * w + i] = c.tail[k * w + i - 1] + prod(n - i, k);
            }
        }
        c
    }

    /// `C_ij` for an order-`p` predictor.
    #[inline(always)]
    fn c(&self, p: usize, i: usize, j: usize) -> i128 {
        let (i, j) = if i <= j { (i, j) } else { (j, i) };
        let k = j - i;
        self.lag[k] - self.head[k * self.w + p - i] - self.tail[k * self.w + i]
    }

    /// Residual energy of the quantized predictor `qlp`, `shift` (the
    /// decoder's floor, under 1 per sample, is ignored).
    fn energy(&self, qlp: &[i32], shift: i32) -> f64 {
        let p = qlp.len();
        let mut a = [0i64; WIDE_MAX_ORDER + 1];
        a[0] = 1i64 << shift;
        for (ai, &q) in a[1..].iter_mut().zip(qlp) {
            *ai = -(q as i64);
        }
        let a = &a[..=p];
        let mut e = 0i128;
        for (i, &ai) in a.iter().enumerate() {
            let row: i128 = a
                .iter()
                .enumerate()
                .map(|(j, &aj)| aj as i128 * self.c(p, i, j))
                .sum();
            e += ai as i128 * row;
        }
        // |a| <= 2^15 and |C| <= 2^74: at most 13² terms of 2^104, far inside
        // i128. A sum of squares, so never negative.
        e as f64 * pow2(-2 * shift)
    }
}

/// At most this many of the best energy-ranked LPC candidates get their
/// exact residual computed, and only those within [`WIDE_REALIZE_MARGIN`] of
/// the best estimate. On a 384 kHz / 32-bit track 1 / 2 / 4 gave 326.31 /
/// 326.23 / 326.21 MB; realizing every candidate is several times slower.
const WIDE_REALIZE_MAX: usize = 2;
const WIDE_REALIZE_MARGIN: f64 = 0.01;

/// The best wide LPC subframe and the window it came from (index into
/// [`wide_autocs`]). Every window's predictor at every order
/// `1..=max_order` is quantized and ranked by [`WideCov::energy`], the
/// exact residual energy of the *quantized* predictor. The float Levinson
/// error cannot rank them: on oversampled content the predictors are sharp
/// (coefficients up to ~60), and quantization costs some of them far more
/// than others. The best few get their exact residual, re-ranked by a Rice
/// estimate; those within 2% of the best get partition plans.
fn wide_best_lpc(
    samples: &[i32],
    bps: u32,
    max_order: usize,
    seg_windows: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> Option<(usize, LpcCandidate)> {
    let n = samples.len();
    let autocs = wide_autocs(samples, max_order, seg_windows, wins, scratch);
    let cov = WideCov::new(samples, max_order);

    struct Cand {
        est: f64,
        widx: usize,
        qlp: Vec<i32>,
        shift: i32,
    }
    let mut cands: Vec<Cand> = Vec::new();
    let mut coeffs = [[0.0f64; WIDE_MAX_ORDER]; WIDE_MAX_ORDER];
    for (widx, autoc) in autocs.iter().enumerate() {
        if autoc[0] <= 0.0 {
            continue;
        }
        let found = levinson_all(&autoc[..=max_order], max_order, &mut coeffs);
        if found < max_order {
            stats.lpc_levinson_exhausted += 1;
        }
        for o in 1..=found {
            let Some((qlp, shift)) = quantize_lpc(&coeffs[o - 1][..o], LPC_PRECISION) else {
                continue;
            };
            let m = (n - o) as f64;
            let e = cov.energy(&qlp, shift);
            let est = wide_lpc_header_bits(o, bps) as f64 + m * (0.5 * math::log2(e / m)).max(0.0);
            cands.push(Cand {
                est,
                widx,
                qlp,
                shift,
            });
        }
    }
    cands.sort_by(|a, b| a.est.total_cmp(&b.est));

    // Realize residuals best-first: up to WIDE_REALIZE_MAX within the margin
    // of the best estimate, and past them (whatever the margin) only until
    // one residual fits 30 bits.
    let best_est = cands.first()?.est;
    let mut resids: Vec<(usize, WideResidual)> = Vec::new();
    for (rank, c) in cands.into_iter().enumerate() {
        let close =
            rank < WIDE_REALIZE_MAX && c.est <= best_est + best_est.abs() * WIDE_REALIZE_MARGIN;
        if !close && !resids.is_empty() {
            break;
        }
        let Some(res) = lpc_residual_wide(samples, &c.qlp, c.shift) else {
            continue; // too wide
        };
        let order = c.qlp.len();
        let abs: u64 = res.iter().map(|&r| r.unsigned_abs() as u64).sum();
        let est = wide_lpc_header_bits(order, bps) + rice_bits_estimate(abs, res.len() as u64);
        resids.push((
            c.widx,
            WideResidual {
                order,
                qlp: c.qlp,
                shift: c.shift,
                res,
                est,
            },
        ));
    }
    let best_rice = resids.iter().map(|(_, r)| r.est).min()?;
    let mut best: Option<(usize, LpcCandidate)> = None;
    for (widx, r) in resids {
        if r.est > best_rice + best_rice / 50 {
            continue;
        }
        let c = r.plan(n, bps, &mut *scratch);
        if best.as_ref().is_none_or(|(_, b)| c.bits < b.bits) {
            best = Some((widx, c));
        }
    }
    best
}

/// Subframe choice for bit depths above 24 (no stereo decorrelation, so every
/// value stays within 32 bits): CONSTANT, LPC ([`wide_best_lpc`]: the
/// level's windows, every order up to its cap), FIXED 0..=4, or VERBATIM.
/// FIXED is realized only when its estimate is within 10% of the best so far,
/// as on the narrow path. LPC or FIXED candidates whose residuals do not fit
/// 30 bits are skipped.
fn analyze_wide(
    arm: &ArmInput<'_>,
    max_lpc_order: usize,
    seg_windows: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> SubframeChoice {
    let samples: &[i32] = &arm.samples;
    let bps = arm.ebps;
    let wb = arm.wasted as u64;
    let n = samples.len();
    if let Some(&first) = samples.first() {
        if samples.iter().all(|&v| v == first) {
            return SubframeChoice {
                bits: 8 + wb + bps as u64,
                wasted: arm.wasted,
                kind: SubframeKind::Constant(first),
            };
        }
    }
    let mut best = SubframeChoice {
        bits: 8 + wb + n as u64 * bps as u64,
        wasted: arm.wasted,
        kind: SubframeKind::Verbatim,
    };

    // LPC: every (window, order) candidate, ranked by the exact energy of
    // its quantized predictor's residual; only the best few are realized.
    let max_order = max_lpc_order.min(n / 2).min(WIDE_MAX_ORDER);
    if max_order >= 1 {
        debug_assert_eq!(wins.n, n, "window cache not sized for this block");
        if let Some((widx, c)) =
            wide_best_lpc(samples, bps, max_order, seg_windows, wins, stats, scratch)
        {
            if c.bits + wb < best.bits {
                if widx == 1 {
                    stats.lpc_window_second_won += 1;
                }
                best = SubframeChoice {
                    bits: c.bits + wb,
                    wasted: arm.wasted,
                    kind: SubframeKind::Lpc(Box::new(c)),
                };
            }
        }
    }

    // FIXED, cheapest estimate first; a too-wide residual falls through to the
    // next order. Stable sort: ties go to the lower order.
    let sums = fixed_sums_wide(samples);
    let mut orders: Vec<usize> = (0..=4usize.min(n - 1)).collect();
    orders.sort_by_key(|&o| sums[o]);
    for order in orders {
        let est = 8
            + wb
            + order as u64 * bps as u64
            + 6
            + rice_bits_estimate(sums[order], (n - order) as u64);
        if est > best.bits.saturating_add(best.bits / 10) {
            break; // ascending estimates: no later order can win either
        }
        let Some(res) = fixed_residual_wide(samples, order) else {
            continue;
        };
        let plan = plan_partitions(&res, n, order, scratch);
        let bits = 8 + wb + order as u64 * bps as u64 + 6 + plan.bits;
        if bits < best.bits {
            best = SubframeChoice {
                bits,
                wasted: arm.wasted,
                kind: SubframeKind::Fixed { order, res, plan },
            };
        }
        break;
    }
    best
}

/// Choose the cheapest subframe type (CONSTANT / LPC / FIXED / VERBATIM) —
/// the mono / multichannel path (stereo goes through [`decide_stereo`]'s
/// two-phase arm gating instead).
fn analyze_subframe(
    arm: &ArmInput<'_>,
    max_lpc_order: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> SubframeChoice {
    let est = estimate_arm(arm, max_lpc_order, wins, stats, &mut *scratch);
    realize_arm(arm, est, max_lpc_order, wins, stats, scratch)
}

/// Stereo modes whose estimated cost is within this relative margin of the
/// estimated best are realized exactly and compared; the rest are pruned
/// before any residual work.
const STEREO_EST_MARGIN_PCT: u64 = 1;

/// Choose the cheapest of the four FLAC stereo modes for one block.
/// side = L − R (needs bps+1 bits); mid = (L + R) >> 1 (bps).
///
/// Two-phase: every arm (L, R, mid, side) gets a cheap ESTIMATE (window
/// autocorrelations + Levinson + fixed-order sums); only the arms belonging
/// to estimate-competitive modes are REALIZED (residuals, exact Rice plans).
/// The final mode decision uses exact realized costs.
fn decide_stereo<'a>(
    l: &'a [i32],
    r: &'a [i32],
    bps: u32,
    max_lpc_order: usize,
    wins: &WindowCache,
    stats: &mut EncodeStats,
    scratch: &mut EncodeScratch,
) -> (u64, Vec<Subframe<'a>>) {
    // Mid and side in one pass, owned by their arms: a chosen one moves out
    // as the subframe's samples instead of being copied out of a borrow.
    // One fused pass writes both into reserved space (two `extend`s read
    // l and r twice).
    let n = l.len().min(r.len());
    let mut side: Vec<i32> = Vec::with_capacity(n);
    let mut mid: Vec<i32> = Vec::with_capacity(n);
    for (((s, m), &a), &b) in side.spare_capacity_mut()[..n]
        .iter_mut()
        .zip(&mut mid.spare_capacity_mut()[..n])
        .zip(l)
        .zip(r)
    {
        s.write(a - b);
        m.write((a + b) >> 1);
    }
    // SAFETY: the loop above initialized the first `n` slots of both.
    unsafe {
        side.set_len(n);
        mid.set_len(n);
    }

    // Wasted-bits detection + shift per arm, then estimates for all four.
    let arms = [
        ArmInput::prepare(l, bps),
        ArmInput::prepare(r, bps),
        ArmInput::prepare_owned(mid, bps),
        ArmInput::prepare_owned(side, bps + 1),
    ];
    let mut ests = [
        estimate_arm(&arms[0], max_lpc_order, wins, stats, &mut *scratch),
        estimate_arm(&arms[1], max_lpc_order, wins, stats, &mut *scratch),
        estimate_arm(&arms[2], max_lpc_order, wins, stats, &mut *scratch),
        estimate_arm(&arms[3], max_lpc_order, wins, stats, &mut *scratch),
    ];
    // Mode order: independent / left-side / right-side / mid-side.
    let mode_arms: [[usize; 2]; 4] = [[0, 1], [0, 3], [3, 1], [2, 3]];
    let est_costs: Vec<u64> = mode_arms
        .iter()
        .map(|&[a, b]| ests[a].est_bits + ests[b].est_bits)
        .collect();
    let best_est = *est_costs.iter().min().expect("4 modes");
    let cutoff = best_est + best_est * STEREO_EST_MARGIN_PCT / 100;
    let candidate: Vec<bool> = est_costs.iter().map(|&c| c <= cutoff).collect();

    // Phase 2: realize exactly the arms candidate modes need.
    let mut choices: [Option<SubframeChoice>; 4] = [None, None, None, None];
    for (m, &is_cand) in candidate.iter().enumerate() {
        if !is_cand {
            continue;
        }
        for &arm in &mode_arms[m] {
            if choices[arm].is_none() {
                choices[arm] = Some(realize_arm(
                    &arms[arm],
                    core::mem::take(&mut ests[arm]),
                    max_lpc_order,
                    wins,
                    stats,
                    &mut *scratch,
                ));
            }
        }
    }

    // Exact decision over the candidate modes (ties → lowest mode index,
    // matching the original exhaustive search's ordering).
    let mut mode = usize::MAX;
    let mut best_bits = u64::MAX;
    for (m, &is_cand) in candidate.iter().enumerate() {
        if !is_cand {
            continue;
        }
        let [a, b] = mode_arms[m];
        let bits = choices[a].as_ref().expect("realized").bits
            + choices[b].as_ref().expect("realized").bits;
        if bits < best_bits {
            best_bits = bits;
            mode = m;
        }
    }
    debug_assert!(mode < 4);

    // Hand back the two chosen arms: their (possibly wasted-shifted) samples,
    // effective bit depth, and choices.
    let assignment = [1u64, 8, 9, 10][mode];
    let [a, b] = mode_arms[mode];
    let mut arms = arms;
    let mut take_arm = |arm: usize, choices: &mut [Option<SubframeChoice>; 4]| {
        let input = core::mem::replace(
            &mut arms[arm],
            ArmInput {
                samples: alloc::borrow::Cow::Borrowed(&[]),
                ebps: 0,
                wasted: 0,
            },
        );
        let ebps = input.ebps;
        let choice = choices[arm].take().expect("chosen arm realized");
        // A borrow of the held channel stays a borrow; mid/side move out.
        (input.into_cow(), ebps, choice)
    };
    let first = take_arm(a, &mut choices);
    let second = take_arm(b, &mut choices);
    (assignment, vec![first, second])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On content inside the narrow bounds (24-bit), the wide residuals equal
    /// the narrow kernels' exactly: same predictor, same arithmetic result.
    #[test]
    fn wide_residuals_match_narrow_on_24_bit() {
        let mut x = 3u64;
        let s: Vec<i32> = (0..3000)
            .map(|i| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((i as f64 * 0.05).sin() * 8.0e6) as i32 + ((x >> 50) as i32 & 0xFF) - 128
            })
            .collect();
        let peak = s.iter().fold(0, |a, &v| a | v.unsigned_abs());
        for order in 0..=4 {
            assert_eq!(
                fixed_residual_wide(&s, order).unwrap(),
                fixed_residual(&s, order),
                "fixed {order}"
            );
        }
        let sums = fixed_sums_wide(&s);
        assert_eq!(sums, fixed_sums_scalar(&s));
        for order in 1..=LPC_MAX_ORDER {
            for shift in [0, 9, 13] {
                // Coefficients summing to about 1.0 at this shift, so the
                // prediction stays near the signal and residuals fit 30 bits.
                let one = 1i32 << shift;
                let qlp: Vec<i32> = (0..order as i32)
                    .map(|j| one / order as i32 + if j % 2 == 0 { 1 } else { -1 })
                    .collect();
                assert_eq!(
                    lpc_residual_wide(&s, &qlp, shift).unwrap(),
                    lpc_residual_scalar(&s, &qlp, shift, order, peak),
                    "lpc order {order} shift {shift}"
                );
            }
        }
    }

    /// A residual at or beyond 2^30 makes the wide candidate ineligible
    /// instead of wrapping.
    #[test]
    fn wide_residuals_reject_beyond_30_bits() {
        let s = [i32::MAX, i32::MIN, i32::MAX, i32::MIN, 0];
        assert!(fixed_residual_wide(&s, 1).is_none());
        assert!(lpc_residual_wide(&s, &[1], 0).is_none());
        let long: Vec<i32> = (0..40)
            .map(|i| if i % 2 == 0 { i32::MAX } else { i32::MIN })
            .collect();
        assert!(lpc_residual_wide(&long, &[1; 13], 0).is_none());
        let edge = [0, (1 << 30) - 1, 0, -(1 << 30) + 1];
        assert!(fixed_residual_wide(&edge, 0).is_some());
        assert!(fixed_residual_wide(&[0, 1 << 30], 0).is_none());
    }

    /// [`WideCov::energy`] is the quantized predictor's residual energy
    /// exactly: every order, on full-scale 32-bit content and on a block just
    /// long enough for the order, against the sum taken directly in i128.
    #[test]
    fn wide_cov_energy_is_exact() {
        let mut x = 99u64;
        let mut rnd = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 32) as u32 as i32
        };
        for n in [24usize, 25, 500, BLOCK_SIZE] {
            let mut s: Vec<i32> = (0..n).map(|_| rnd()).collect();
            s[0] = i32::MIN;
            s[n - 1] = i32::MAX;
            let cov = WideCov::new(&s, LPC_MAX_ORDER);
            for p in 1..=LPC_MAX_ORDER {
                // Extreme coefficients: the largest |a| the quantizer emits.
                let qlp: Vec<i32> = (0..p)
                    .map(|j| match j % 3 {
                        0 => (1 << 14) - 1,
                        1 => -(1 << 14),
                        _ => rnd() >> 18,
                    })
                    .collect();
                for shift in [0, 9, 15] {
                    let mut want = 0i128;
                    for t in p..n {
                        let mut r = (s[t] as i128) << shift;
                        for (j, &q) in qlp.iter().enumerate() {
                            r -= q as i128 * s[t - 1 - j] as i128;
                        }
                        want += r * r;
                    }
                    let want = want as f64 * pow2(-2 * shift);
                    assert_eq!(cov.energy(&qlp, shift), want, "n={n} p={p} shift={shift}");
                }
            }
        }
    }

    /// The wide path's Q30 windows: the autocorrelation tracks the float one
    /// on full-scale 32-bit content, for the full-block windows and a piece.
    #[test]
    fn wide_autocorrelation_tracks_float() {
        let n = BLOCK_SIZE;
        let s: Vec<i32> = (0..n)
            .map(|i| (2.1e9 * (i as f64 * 0.003).sin() + 1e5 * (i as f64 * 1.7).cos()) as i32)
            .collect();
        let mut cache = WindowCache {
            wide: true,
            ..WindowCache::default()
        };
        cache.ensure(n, BLOCK_SIZE);
        let set = cache.wide();
        assert_eq!(set.pieces.len(), PIECES.len());
        let mut scratch = EncodeScratch::default();
        let mut check = |seg: &[i32], win: Window<'_, u32>, alpha: f64| {
            let want = autocorr_f64(seg, &tukey_window(seg.len(), alpha), 12);
            autocorrelation(seg, 12, win, &mut scratch);
            for (lag, (&got, &w)) in scratch.autoc.iter().zip(&want).enumerate() {
                let err = (got - w).abs() / want[0];
                // The 25-bit normalisation leaves ~1e-9; Q15 windows ~1e-5.
                assert!(err < 1e-7, "len={} lag={lag}: {got} vs {w}", seg.len());
            }
        };
        for (k, &alpha) in WINDOW_ALPHAS.iter().enumerate() {
            check(&s, set.full[k].view(), alpha);
        }
        let (d, i, j) = PIECES[3];
        check(&s[n * i / d..n * j / d], set.pieces[3].view(), PIECE_ALPHA);
    }

    /// The tapers are the full-length window's non-1.0 samples in Q15, and
    /// every sample between them is exactly 1.0 — at every size a stream can
    /// end on (the short final block), plus the degenerate ones.
    #[test]
    fn tukey_tapers_match_full_window() {
        assert_eq!(q15(1.0), 1 << WIN_Q);
        for n in (0..=600).chain([1023, 1024, 3904, 4000, 4095, BLOCK_SIZE]) {
            for &alpha in &WINDOW_ALPHAS {
                let full = tukey_window(n, alpha);
                let t = tukey_tapers(n, alpha);
                let (h, tl) = (t.head.len(), t.tail.len());
                assert!(h + tl <= n, "n={n} alpha={alpha}");
                let q = |v: &[f64]| v.iter().map(|&x| q15(x)).collect::<Vec<_>>();
                assert_eq!(t.head, q(&full[..h]), "head n={n} alpha={alpha}");
                assert_eq!(t.tail, q(&full[n - tl..]), "tail n={n} alpha={alpha}");
                assert!(
                    full[h..n - tl]
                        .iter()
                        .all(|&w| w.to_bits() == 1.0f64.to_bits()),
                    "middle n={n} alpha={alpha}"
                );
            }
        }
    }

    /// A Rice-parameter scan over a row truncated at the residual's top bit
    /// picks the same parameter and cost as the scan over all 31 sums, for
    /// every kmax the planner uses and every magnitude class.
    #[test]
    fn truncated_rice_row_matches_full_row() {
        let mut x = 5u64;
        for bits in 0..=31u32 {
            for n in [1usize, 2, 7, 64, 1024] {
                let res: Vec<i32> = (0..n)
                    .map(|_| {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let v = (x >> 32) as u32 as i64;
                        let m = if bits == 0 {
                            0
                        } else {
                            (1i64 << (bits - 1)) - 1
                        };
                        (if m == 0 { 0 } else { v % (m + 1) - m / 2 }) as i32
                    })
                    .chain(core::iter::once(if bits >= 2 {
                        -(1i32 << (bits - 2))
                    } else {
                        0
                    }))
                    .collect();
                let mut full = [0u64; RICE_KMAX + 1];
                rice_sums_scalar_into(&res, &mut full);
                let stride = rice_stride(&res);
                let mut row = vec![0u64; stride];
                rice_sums_into(&res, &mut row);
                assert_eq!(&full[..stride], &row[..], "bits={bits} n={n}");
                assert!(full[stride..].iter().all(|&s| s == 0) || stride == RICE_KMAX + 1);
                for cnt in [res.len() as u64, res.len() as u64 + 3] {
                    for kmax in [RICE_KMAX_M0, RICE_KMAX] {
                        assert_eq!(
                            best_k_from_sums(&full, cnt, kmax),
                            best_k_from_sums(&row, cnt, kmax),
                            "bits={bits} n={n} cnt={cnt} kmax={kmax}"
                        );
                    }
                }
            }
        }
    }

    /// A reused encoder produces exactly the streams fresh encoders do, chunk
    /// after chunk, across block-size changes (full, short tail, full again,
    /// a different tail, a stream shorter than one block).
    #[test]
    fn finish_and_reset_matches_fresh_encoders() {
        // Under Miri (~1000x slower) the slow level-8 mono configuration is left out; the chunk sequence is unchanged.
        let configs: &[(u32, u32)] = if cfg!(miri) {
            &[(1, 0), (2, 5)]
        } else {
            &[(1, 0), (1, 8), (2, 5)]
        };
        for &(ch, level) in configs {
            let mut reused = Encoder::new(16000, ch, 16).unwrap();
            reused.set_compression_level(level);
            for (k, &n) in [8000usize, 8192, 3904, 8000, 100, 12345, 8000]
                .iter()
                .enumerate()
            {
                let x: Vec<i32> = (0..n * ch as usize)
                    .map(|i| (((i * 7919 + k * 104729) % 2003) as i32 - 1001) * 13)
                    .collect();
                let mut fresh = Encoder::new(16000, ch, 16).unwrap();
                fresh.set_compression_level(level);
                fresh.push_interleaved(&x).unwrap();
                let want = fresh.finish();
                reused.push_interleaved(&x).unwrap();
                let builds = reused.wins.builds;
                assert_eq!(
                    reused.finish_and_reset(),
                    want,
                    "ch={ch} level={level} chunk={k} n={n}"
                );
                // Chunk 3 (8000 = 4096 + a 3904 tail) follows chunk 2 (3904):
                // its tail's tapers must come from the cache.
                if k == 3 {
                    assert_eq!(reused.wins.builds, builds, "tail tapers rebuilt");
                }
            }
        }
    }

    /// A set block size frames the stream at that size — STREAMINFO and
    /// every frame but a short last one — round-trips, and is kept by
    /// `finish_and_reset`; sizes FLAC cannot express are refused.
    #[test]
    fn set_block_size_frames_the_stream() {
        let mut enc = Encoder::new(44100, 2, 16).unwrap();
        for bad in [0, 15, 65536] {
            assert_eq!(enc.set_block_size(bad), Err(EncodeError::BadBlockSize(bad)));
        }
        enc.set_compression_level(8);
        // Under Miri (~1000x slower) the two largest sizes (3 x 65535 frames at level 8) are left out.
        let sizes: &[u32] = if cfg!(miri) {
            &[16, 1152, 1176]
        } else {
            &[16, 1152, 1176, 4608, 65535]
        };
        for &bs in sizes {
            enc.set_block_size(bs).unwrap();
            for n in [3 * bs as usize, 3 * bs as usize + 5] {
                let x: Vec<i32> = (0..n * 2)
                    .map(|i| (((i * 7919) % 2003) as i32 - 1001) * 13)
                    .collect();
                enc.push_interleaved(&x).unwrap();
                let stream = enc.finish_and_reset();
                let mut dec = crate::decode::Decoder::new(&stream).unwrap();
                let info = dec.streaminfo();
                assert_eq!((info.min_block_size, info.max_block_size), (bs, bs));
                let mut out = vec![Vec::new(), Vec::new()];
                let mut sizes = Vec::new();
                while let Some(size) = dec.next_frame(&mut out).unwrap() {
                    sizes.push(size);
                }
                let tail = n % bs as usize;
                let mut want = vec![bs as usize; n / bs as usize];
                if tail != 0 {
                    want.push(tail);
                }
                assert_eq!(sizes, want, "bs={bs} n={n}");
                let left: Vec<i32> = x.iter().step_by(2).copied().collect();
                let right: Vec<i32> = x.iter().skip(1).step_by(2).copied().collect();
                assert_eq!(out, [left, right], "bs={bs} n={n}");
                // The same stream again: nominal and tail windows both cached.
                enc.push_interleaved(&x).unwrap();
                let builds = enc.wins.builds;
                assert_eq!(enc.finish_and_reset(), stream, "bs={bs} n={n}");
                assert_eq!(enc.wins.builds, builds, "bs={bs} n={n}: windows rebuilt");
            }
        }
    }

    /// The i32 fixed-order sums equal the original i64 formulas exactly, at
    /// full-scale 25-bit (side-channel) amplitude and every tail length.
    #[test]
    fn fixed_sums_i32_match_i64_reference() {
        let reference = |x: &[i32]| -> [u64; 5] {
            let mut sums = [0u64; 5];
            sums[0] = x.iter().map(|&v| (v as i64).unsigned_abs()).sum();
            for i in 1..x.len() {
                let s = |j: usize| if i >= j { x[i - j] as i64 } else { 0 };
                sums[1] += (s(0) - s(1)).unsigned_abs();
                if i >= 2 {
                    sums[2] += (s(0) - 2 * s(1) + s(2)).unsigned_abs();
                }
                if i >= 3 {
                    sums[3] += (s(0) - 3 * s(1) + 3 * s(2) - s(3)).unsigned_abs();
                }
                if i >= 4 {
                    sums[4] += (s(0) - 4 * s(1) + 6 * s(2) - 4 * s(3) + s(4)).unsigned_abs();
                }
            }
            sums
        };
        let m = (1i32 << 24) - 1;
        let mut x = 9u64;
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 64, 4095, 4096] {
            for pattern in 0..3 {
                let v: Vec<i32> = (0..n)
                    .map(|i| match pattern {
                        0 => {
                            if i % 2 == 0 {
                                m
                            } else {
                                -m - 1
                            }
                        }
                        1 => {
                            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                            ((x >> 39) as i32) - (1 << 24)
                        }
                        _ => ((i as f64 * 0.3).sin() * 30000.0) as i32,
                    })
                    .collect();
                assert_eq!(
                    fixed_sums_scalar(&v),
                    reference(&v),
                    "n={n} pattern={pattern}"
                );
            }
        }
    }

    /// The u32-accumulated Rice sums equal the u64 ones wherever the u32 path
    /// is taken (and the row is exact at the bound: top bit + count bits = 32).
    #[test]
    fn rice_sums_u32_path_is_exact() {
        let mut x = 21u64;
        for bits in [1u32, 8, 16, 18, 20, 26] {
            for n in [1usize, 16, 64, 4096] {
                let res: Vec<i32> = (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(3);
                        let lim = 1i64 << (bits - 1);
                        (((x >> 20) as i64 % (2 * lim)) - lim) as i32
                    })
                    .collect();
                let stride = rice_stride(&res);
                let mut fast = vec![0u64; stride];
                rice_sums_scalar_into(&res, &mut fast);
                let mut full = [0u64; RICE_KMAX + 1];
                rice_sums_scalar_into(&res, &mut full); // u64 path
                assert_eq!(&full[..stride], &fast[..], "bits={bits} n={n}");
            }
        }
    }

    /// The 32-bit LPC residual path equals the 64-bit one wherever its bound
    /// admits it — including right at the bound — and the bound refuses the
    /// cases that would overflow.
    #[test]
    fn lpc_residual_i32_path_matches_i64() {
        // The i64 reference, or None when a residual would not fit i32 (a
        // predictor the encoder never produces; the i64 path overflows there
        // too).
        let reference = |s: &[i32], q: &[i32], shift: i32| -> Option<Vec<i32>> {
            (q.len()..s.len())
                .map(|i| {
                    let sum: i64 = (0..q.len())
                        .map(|j| q[j] as i64 * s[i - 1 - j] as i64)
                        .sum();
                    i32::try_from(s[i] as i64 - (sum >> shift)).ok()
                })
                .collect()
        };
        let mut x = 5u64;
        let mut rnd = move |m: i64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 20) as i64 % (2 * m + 1)) - m
        };
        let (mut checked, mut on_i32_path) = (0u32, 0u32);
        for order in 1..=14usize {
            for &(amp, cmax) in &[
                (300i64, 9000i64),
                (32767, 16383),
                (32767, 1 << 14),
                ((1 << 24) - 1, 16383),
            ] {
                let s: Vec<i32> = (0..777).map(|_| rnd(amp) as i32).collect();
                let q: Vec<i32> = (0..order).map(|_| rnd(cmax) as i32).collect();
                for shift in [0, 9, 14, 15] {
                    let Some(want) = reference(&s, &q, shift) else {
                        continue;
                    };
                    let big = s.iter().fold(0u32, |a, &v| a | v.unsigned_abs());
                    let sum_abs: u64 = q.iter().map(|&c| c.unsigned_abs() as u64).sum();
                    on_i32_path += (sum_abs << (32 - big.leading_zeros()) < 1u64 << 31) as u32;
                    checked += 1;
                    assert_eq!(
                        lpc_residual_scalar(&s, &q, shift, order, big),
                        want,
                        "order={order} amp={amp} cmax={cmax} shift={shift}"
                    );
                }
            }
        }
        // Both paths were exercised.
        assert!(
            on_i32_path > 20 && checked - on_i32_path > 20,
            "{on_i32_path} of {checked} on the i32 path"
        );
    }

    /// The paired-lag scalar kernel equals the per-lag definition for every
    /// lag count (odd counts take the single-lag tail) and short blocks.
    /// The windows of a block through the shared middle against each on its own.
    #[test]
    fn shared_autocorrelation_matches_separate() {
        let mut x = 77u64;
        for n in [BLOCK_SIZE, 4608, 1153, 192, 40, 27, 16, 3] {
            for bits in [1u32, 15, 24] {
                let s: Vec<i32> = (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(11);
                        (x >> 32) as i32 >> (31 - bits)
                    })
                    .collect();
                let mut cache = WindowCache::default();
                cache.ensure(n, BLOCK_SIZE);
                for order in [1usize, 4, 8, 12] {
                    let order = order.min(n - 1);
                    let (mut a, mut b) = (EncodeScratch::default(), EncodeScratch::default());
                    let mut flat = None;
                    for k in 0..2 {
                        let want = autocorrelation(&s, order, cache.get(k), &mut a);
                        let got =
                            autocorrelation_shared(&s, order, cache.get(k), &mut b, &mut flat);
                        assert_eq!(got, want, "n={n} bits={bits} order={order} window {k}");
                        assert_eq!(
                            b.autoc, a.autoc,
                            "n={n} bits={bits} order={order} window {k}"
                        );
                        let mut c = EncodeScratch::default();
                        let mut flat = None;
                        autocorrelation_shared_body(&s, order, cache.get(k), &mut c, &mut flat);
                        assert_eq!(c.autoc, a.autoc, "body n={n} order={order} window {k}");
                    }
                }
            }
        }
        // The scalar edges against their definition.
        let x: Vec<u64> = (0..60i64)
            .map(|i| (i * i * 37 % 1001 - 500) as u64)
            .collect();
        for len in [0usize, 1, 5, 48] {
            let (mut a, mut b) = ([3i64; 13], [3i64; 13]);
            edge_lags_scalar::<true>(&x, len, &mut a);
            edge_lags_scalar::<false>(&x, len, &mut b);
            for lag in 0..13 {
                let at = |i: usize| x[i] as i64;
                let after: i64 = (0..len).map(|i| at(i) * at(i + lag)).sum();
                let before: i64 = (60 - len..60).map(|i| at(i) * at(i - lag)).sum();
                assert_eq!((a[lag], b[lag]), (3 + after, 3 + before));
            }
            let (mut c, mut d) = ([3i64; 13], [3i64; 13]);
            edge_lags::<true>(&x, len, &mut c);
            edge_lags::<false>(&x, len, &mut d);
            assert_eq!((a, b), (c, d), "len={len}");
        }
    }

    #[test]
    fn autocorr_int_scalar_matches_definition() {
        let mut x = 7u64;
        for n in [2usize, 3, 13, 14, 100, 4096] {
            let w: Vec<u64> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(11);
                    (((x >> 32) as i32) >> 7) as i64 as u64
                })
                .collect();
            for lags in 1..=13.min(n) {
                let want: Vec<i64> = (0..lags)
                    .map(|l| {
                        (0..n - l)
                            .map(|i| w[i] as i32 as i64 * w[i + l] as i32 as i64)
                            .sum()
                    })
                    .collect();
                let mut got = vec![0i64; lags];
                autocorr_int_scalar(&w, &mut got);
                assert_eq!(got, want, "n={n} lags={lags}");
            }
        }
    }

    /// The generated `BLOCK_SIZE` table is `tukey_tapers`, value for value — on
    /// `libm` builds by construction (it is generated with `libm::cos`), and on
    /// platform-libm builds because a last-bit difference in `cos` does not
    /// move a Q15 rounding (checked here on every host the suite runs on).
    /// `RUSTY_FLAC_REGEN_WINDOWS=1` (with `--features libm`) rewrites
    /// `src/window_table.rs`.
    #[test]
    fn window_table_is_runtime_tukey() {
        let tapers = WINDOW_ALPHAS.map(|a| tukey_tapers(BLOCK_SIZE, a));
        #[cfg(feature = "libm")]
        if std::env::var_os("RUSTY_FLAC_REGEN_WINDOWS").is_some() {
            use std::fmt::Write as _;
            let mut src = std::string::String::from(
                "//! Tukey tapers of the two LPC windows for a full block (4096 samples,\n\
                 //! alpha 0.5 and 0.2) in Q15. GENERATED with `libm::cos` by\n\
                 //! `RUSTY_FLAC_REGEN_WINDOWS=1 cargo test --features libm --lib\n\
                 //! window_table_is_runtime_tukey`, which also gates this file against the\n\
                 //! runtime computation. Do not edit.\n",
            );
            for (k, t) in tapers.iter().enumerate() {
                for (name, v) in [("HEAD", &t.head), ("TAIL", &t.tail)] {
                    writeln!(
                        src,
                        "\npub(crate) static {name}_{k}: [u16; {}] = [",
                        v.len()
                    )
                    .unwrap();
                    for chunk in v.chunks(12) {
                        src.push_str("   ");
                        for x in chunk {
                            write!(src, " {x},").unwrap();
                        }
                        src.push('\n');
                    }
                    src.push_str("];\n");
                }
            }
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/window_table.rs");
            std::fs::write(path, src).unwrap();
            return;
        }
        for (k, t) in tapers.iter().enumerate() {
            let w = full_block_window(k);
            assert_eq!(w.head, &t.head[..], "head {k}");
            assert_eq!(w.tail, &t.tail[..], "tail {k}");
        }
    }

    /// The integer autocorrelation tracks the float one it replaced: same
    /// units, relative error far below anything LPC order selection or the
    /// Levinson recursion can see — on quiet, loud, tonal and full-scale
    /// 24-bit content, full and short blocks.
    #[test]
    fn int_autocorrelation_tracks_float() {
        let mut x = 17u64;
        let mut rnd = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        for &(n, amp, tone) in &[
            (BLOCK_SIZE, 300.0, 0.0),
            (BLOCK_SIZE, 30000.0, 0.3),
            (BLOCK_SIZE, 8_000_000.0, 1.0),
            (BLOCK_SIZE, 16_700_000.0, 0.0),
            (3904, 2000.0, 0.5),
            (37, 5.0, 0.0),
        ] {
            let s: Vec<i32> = (0..n)
                .map(|i| (amp * (tone * (i as f64 * 0.02).sin() + (1.0 - tone) * rnd())) as i32)
                .collect();
            let mut cache = WindowCache::default();
            cache.ensure(n, BLOCK_SIZE);
            for (k, &alpha) in WINDOW_ALPHAS.iter().enumerate() {
                let want = autocorr_f64(&s, &tukey_window(n, alpha), 12);
                let mut scratch = EncodeScratch::default();
                autocorrelation(&s, 12, cache.get(k), &mut scratch);
                for (lag, (&got, &w)) in scratch.autoc.iter().zip(&want).enumerate() {
                    let err = (got - w).abs() / want[0];
                    assert!(err < 2e-4, "n={n} amp={amp} k={k} lag={lag}: {got} vs {w}");
                }
            }
        }
    }

    /// The normalisation keeps every lag sum inside i64: full-scale 25-bit
    /// (side-channel) content, the largest block, every lag — checked against
    /// the same sums in i128.
    #[test]
    fn int_autocorrelation_cannot_overflow() {
        let n = BLOCK_SIZE;
        for pattern in 0..3 {
            let s: Vec<i32> = (0..n)
                .map(|i| {
                    let m = (1i32 << 24) - 1;
                    match pattern {
                        0 => m,
                        1 => {
                            if i % 2 == 0 {
                                m
                            } else {
                                -m - 1
                            }
                        }
                        _ => -m - 1,
                    }
                })
                .collect();
            let mut cache = WindowCache::default();
            cache.ensure(n, BLOCK_SIZE);
            let mut scratch = EncodeScratch::default();
            autocorrelation(&s, 32, cache.get(0), &mut scratch);
            let w = &scratch.words;
            for lag in 0..=32 {
                let wide: i128 = (0..n - lag)
                    .map(|i| (w[i] as i32 as i128) * (w[i + lag] as i32 as i128))
                    .sum();
                assert!(wide.abs() < (1i128 << 62), "pattern {pattern} lag {lag}");
                let mut out = [0i64; 33];
                autocorr_int_scalar(w, &mut out);
                assert_eq!(out[lag] as i128, wide, "pattern {pattern} lag {lag}");
            }
        }
    }

    fn sine_stereo(n: usize) -> (Vec<i32>, Vec<i32>) {
        let l: Vec<i32> = (0..n)
            .map(|i| ((i as f64 * 0.05).sin() * 20000.0) as i32)
            .collect();
        let r = vec![1234i32; n];
        (l, r)
    }

    fn decode_with_claxon(stream: &[u8]) -> (u32, u32, u32, Vec<Vec<i32>>) {
        let mut reader = claxon::FlacReader::new(std::io::Cursor::new(stream)).expect("parse");
        let info = reader.streaminfo();
        let ch = info.channels as usize;
        let mut chans = vec![Vec::new(); ch];
        let mut c = 0usize;
        for s in reader.samples() {
            chans[c].push(s.expect("sample"));
            c = (c + 1) % ch;
        }
        (info.sample_rate, info.channels, info.bits_per_sample, chans)
    }

    #[test]
    fn roundtrip_lossless_stereo_s16() {
        let (l, r) = sine_stereo(10_000);
        let mut enc = Encoder::new(44100, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let stream = enc.finish();
        assert_eq!(&stream[..4], b"fLaC");
        let (sr, ch, bps, chans) = decode_with_claxon(&stream);
        assert_eq!((sr, ch, bps), (44100, 2, 16));
        assert_eq!(chans[0], l);
        assert_eq!(chans[1], r);
        // It must actually compress (sine + constant).
        assert!(
            stream.len() < 10_000 * 4 / 2,
            "no compression: {}",
            stream.len()
        );
    }

    #[test]
    fn roundtrip_interleaved_matches_planar() {
        let (l, r) = sine_stereo(5_000);
        let inter: Vec<i32> = l.iter().zip(&r).flat_map(|(&a, &b)| [a, b]).collect();

        let mut e1 = Encoder::new(48000, 2, 16).unwrap();
        e1.push_planar(&[&l, &r]).unwrap();
        let mut e2 = Encoder::new(48000, 2, 16).unwrap();
        e2.push_interleaved(&inter).unwrap();
        assert_eq!(e1.finish(), e2.finish());
    }

    #[test]
    fn compression_level_lossless_and_monotonic() {
        // Noisy-ish deterministic signal so LPC order matters.
        let n = 20_000;
        let mut x = 0i64;
        let s: Vec<i32> = (0..n)
            .map(|i| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = ((x >> 33) & 0xFF) as i32 - 128;
                ((i as f64 * 0.03).sin() * 12000.0) as i32 + noise
            })
            .collect();
        let encode_at = |level: u32| -> Vec<u8> {
            let mut e = Encoder::new(44100, 1, 16).unwrap();
            e.set_compression_level(level);
            e.push_planar(&[&s]).unwrap();
            e.finish()
        };
        let l0 = encode_at(0);
        let l8 = encode_at(8);
        for stream in [&l0, &l8] {
            let (_, _, _, chans) = decode_with_claxon(stream);
            assert_eq!(chans[0], s, "compression-level round-trip is not lossless");
        }
        assert!(l8.len() <= l0.len(), "level 8 larger than level 0");
    }

    #[test]
    fn stats_paths_wired() {
        let (l, r) = sine_stereo(10_000);
        let mut enc = Encoder::new(44100, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let (_, stats) = enc.finish_with_stats();
        assert!(stats.frames > 0);
        assert!(stats.sub_constant > 0, "constant channel not detected");
        assert!(
            stats.sub_lpc + stats.sub_fixed > 0,
            "no predictive subframes"
        );
    }

    /// The AVX2 integer lag sums equal the scalar twin's exactly (integer
    /// sums: any order is the same sum), on every length and tail.
    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn autocorr_int_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 3u64;
        for n in [15usize, 64, 1000, 4096, 4097] {
            let w: Vec<u64> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(99);
                    (((x >> 32) as i32) >> 7) as i64 as u64 // |v| < 2^25
                })
                .collect();
            let mut a = [0i64; 13];
            let mut b = [0i64; 13];
            autocorr_int_scalar(&w, &mut a);
            unsafe { autocorr_int_avx2(&w, &mut b) };
            assert_eq!(a, b, "n={n}");
        }
    }

    /// 16-bit content stored in a 24-bit container (8 zero LSBs per sample)
    /// must trigger the wasted-bits path: dramatically smaller than the naive
    /// coding, still exactly lossless.
    #[test]
    fn wasted_bits_on_16_in_24_content() {
        let n = 20_000;
        let mut x = 5u64;
        let s16: Vec<i32> = (0..n)
            .map(|i| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(11);
                ((i as f64 * 0.02).sin() * 9000.0) as i32 + ((x >> 40) & 0xFF) as i32 - 128
            })
            .collect();
        let s24: Vec<i32> = s16.iter().map(|&v| v << 8).collect();

        let encode = |data: &Vec<i32>, bps: u32| -> Vec<u8> {
            let mut e = Encoder::new(48000, 1, bps).unwrap();
            e.push_planar(&[data]).unwrap();
            e.finish()
        };
        let native16 = encode(&s16, 16);
        let in24 = encode(&s24, 24);

        // Lossless round-trip of the 24-bit stream.
        let (info, chans) = crate::decode::decode(&in24).unwrap();
        assert_eq!(info.bits_per_sample, 24);
        assert_eq!(chans[0], s24, "wasted-bits round-trip broke losslessness");

        // The 24-bit container must cost within ~2% of the true 16-bit coding
        // (8 zero LSBs are shifted out, not Rice-coded).
        let ratio = in24.len() as f64 / native16.len() as f64;
        assert!(
            ratio < 1.02,
            "wasted-bits not engaging: 24-bit container {} B vs 16-bit {} B ({ratio:.3}x)",
            in24.len(),
            native16.len()
        );

        // And the stats counter must show the path fired.
        let mut e = Encoder::new(48000, 1, 24).unwrap();
        e.push_planar(&[&s24]).unwrap();
        let (_, stats) = e.finish_with_stats();
        assert!(stats.sub_wasted_bits > 0, "wasted-bits counter never fired");
    }

    /// The vector planner against the generic one, plan for plan.
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    fn plan_rows16_matches_generic() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("popcnt")
        {
            return;
        }
        let mut x = 5u64;
        for (bs, p) in [
            (4096, 8),
            (4096, 0),
            (4608, 12),
            (1152, 1),
            (17, 2),
            (192, 4),
            (65520, 3),
        ] {
            for bits in 0..=16u32 {
                if bits + (usize::BITS - usize::leading_zeros(bs)) > 31 {
                    continue;
                }
                for shape in 0..3u32 {
                    let mut res: Vec<i32> = (0..bs - p)
                        .map(|i| {
                            x = x.wrapping_mul(6364136223846793005).wrapping_add(7);
                            // Level, ramped and bursty loudness.
                            let loud = match shape {
                                0 => bits,
                                1 => bits * (i / 300 % 4) as u32 / 3,
                                _ => bits >> (4 * u32::from(i / 64 % 5 != 0)),
                            };
                            zigzag_inv((x >> 32) as u32 & ((1u64 << loud) - 1) as u32)
                        })
                        .collect();
                    // The top bit is in use.
                    res[(bs - p) / 2] = zigzag_inv(((1u64 << bits) - 1) as u32);
                    let mut scratch = EncodeScratch::default();
                    let want = plan_partitions_body(&res, bs, p, &mut scratch);
                    assert_eq!(rice_stride(&res), bits as usize + 1);
                    let sums = &mut scratch.words;
                    let got = unsafe { plan_rows16_avx2(&res, bs, p, bits as usize, sums) };
                    let at = format!("bs={bs} p={p} bits={bits} shape={shape}");
                    assert_eq!(got.bits, want.bits, "{at}");
                    assert_eq!(got.method, want.method, "{at}");
                    assert_eq!(got.partition_order, want.partition_order, "{at}");
                    assert_eq!(got.ks, want.ks, "{at}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn zigzag_inv(u: u32) -> i32 {
        ((u >> 1) as i32) ^ -((u & 1) as i32)
    }

    /// The AVX2 shifted-sum kernel is integer math — it must match the scalar
    /// twin EXACTLY on every length (including the empty/short tails).
    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn rice_sums_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("popcnt")
        {
            return;
        }
        let mut x = 11u64;
        for n in [0usize, 1, 3, 16, 255, 4096] {
            let res: Vec<i32> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(7);
                    ((x >> 30) as i32) >> ((x >> 60) & 15) // wide dynamic range
                })
                .collect();
            let mut scalar = [0u64; RICE_KMAX + 1];
            rice_sums_scalar_into(&res, &mut scalar);
            let mut fast = [0u64; RICE_KMAX + 1];
            unsafe { rice_sums_planes_wide(&res, &mut fast) };
            assert_eq!(scalar, fast, "n={n}");
        }
        // The bit-count kernel: every row width, values up to its top bit.
        for n in [0usize, 1, 7, 31, 32, 33, 4096, 65535] {
            for bits in 0..RICE_KMAX as u32 {
                let res: Vec<i32> = (0..n)
                    .map(|i| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(7);
                        let top = ((1u64 << bits) - 1) as u32;
                        let u = if i % 3 == 0 {
                            top
                        } else {
                            (x >> 40) as u32 & top
                        };
                        // un-zigzag so zigzag(v) == u
                        ((u >> 1) as i32) ^ -((u & 1) as i32)
                    })
                    .collect();
                let mut full = [0u64; RICE_KMAX + 1];
                rice_sums_scalar_into(&res, &mut full);
                let width = bits as usize + 1;
                let mut fast = vec![0u64; width];
                unsafe { rice_sums_planes_wide(&res, &mut fast) };
                assert_eq!(&full[..width], &fast[..], "wide n={n} bits={bits}");
                if bits <= 16 {
                    fast.fill(0);
                    unsafe { rice_sums_planes(&res, bits as usize, &mut fast) };
                    assert_eq!(&full[..width], &fast[..], "n={n} bits={bits}");
                }
            }
        }
    }

    /// The AVX2 fixed-order |residual| sums are integer math — exact match
    /// against the scalar twin on every length and alignment.
    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn fixed_sums_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 17u64;
        // Each depth's full-scale domain, including alternating extremes --
        // the worst case for the u32 lane sums between widenings.
        for bps in [16u32, 17, 24, 25] {
            let top = 1i32 << (bps - 1);
            for n in [16usize, 17, 23, 64, 4095, 4096] {
                let s: Vec<i32> = (0..n)
                    .map(|i| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(3);
                        if x >> 62 == 0 {
                            if i % 2 == 0 {
                                top - 1
                            } else {
                                -top
                            }
                        } else {
                            (((x >> 33) as i32) >> ((x >> 59) & 7)).clamp(-top, top - 1)
                        }
                    })
                    .collect();
                assert_eq!(
                    fixed_sums_scalar(&s),
                    unsafe { fixed_sums_avx2(&s, bps) },
                    "bps={bps} n={n}"
                );
            }
        }
    }

    /// The FMA-f64 LPC residual must equal the scalar i64 path exactly on
    /// realistic magnitudes (the dispatcher's range guard keeps it off the
    /// degenerate ones).
    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn lpc_residual_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 23u64;
        let mut rnd = move |m: i64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(13);
            ((x >> 20) as i64 % (2 * m + 1)) - m
        };
        let mut pairs = Vec::new();
        let (mut whole, mut split, mut outside) = (0u32, 0u32, 0u32);
        for order in 1..=LPC_MAX_ORDER {
            // Up to a 24-bit side channel, its extremes included.
            for bits in [1u32, 8, 15, 16, 17, 24, 25] {
                let top = (1i64 << bits) - 1;
                for cmax in [40i64, 900, 16383] {
                    let n = 100 + order;
                    let s: Vec<i32> = (0..n)
                        .map(|i| match i % 9 {
                            3 => top as i32,
                            4 => -top as i32,
                            _ => rnd(top) as i32,
                        })
                        .collect();
                    let q: Vec<i32> = (0..order)
                        .map(|j| if j % 4 == 1 { -cmax } else { rnd(cmax) } as i32)
                        .collect();
                    let peak = s.iter().fold(0, |a: u32, &v| a | v.unsigned_abs());
                    let sum_abs: u64 = q.iter().map(|&c| c.unsigned_abs() as u64).sum();
                    for shift in [0i32, 1, 9, 11, 12, 13, 15] {
                        // Wrapping, as the decoder adds it back.
                        let want: Vec<i32> = (order..n)
                            .map(|i| {
                                let sum: i64 =
                                    (0..order).map(|j| q[j] as i64 * s[i - 1 - j] as i64).sum();
                                outside += u32::from(i32::try_from(sum >> shift).is_err());
                                s[i].wrapping_sub((sum >> shift) as i32)
                            })
                            .collect();
                        let at = format!("order={order} bits={bits} cmax={cmax} shift={shift}");
                        let got = unsafe { lpc_residual_split(&s, &q, shift, order, &mut pairs) };
                        assert_eq!(got, want, "split {at}");
                        split += 1;
                        if bits <= 15 && sum_abs << bits < 1 << 31 {
                            let got =
                                unsafe { lpc_residual_pairs(&s, &q, shift, order, &mut pairs) };
                            assert_eq!(got, want, "whole {at}");
                            whole += 1;
                        }
                        let got = lpc_residual(&s, &q, shift, order, peak, &mut pairs);
                        assert_eq!(got, want, "dispatch {at}");
                    }
                }
            }
        }
        assert!(whole > 300 && split > 1000, "{whole} {split}");
        assert!(outside > 0, "no prediction left i32");
    }

    /// The warm-started search equals the ascending scan on real shifted
    /// sums: every magnitude class, row widths cut short of `kmax`, both
    /// method caps, empty and all-zero partitions.
    #[test]
    fn best_k_matches_ascending_scan() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        // Under Miri (~1000x slower) 160 cases still run every `cnt` class 20 times.
        let cases = if cfg!(miri) { 160 } else { 4000 };
        for case in 0..cases {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let cnt = [0usize, 1, 2, 7, 16, 32, 64, 4096][case % 8];
            let bits = (x >> 58) as u32; // 0..=63 -> magnitude class
            let res: Vec<i32> = (0..cnt)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    if bits % 9 == 0 {
                        0
                    } else {
                        ((x >> 32) as i32) >> (31 - (bits % 26))
                    }
                })
                .collect();
            let mut full = [0u64; RICE_KMAX + 1];
            rice_sums_scalar_into(&res, &mut full);
            let width = 1 + (x as usize >> 3) % (RICE_KMAX + 1);
            let row = &full[..width];
            for kmax in [RICE_KMAX, RICE_KMAX_M0, 0, 3] {
                assert_eq!(
                    best_k_from_sums(row, cnt as u64, kmax),
                    best_k_scan(row, cnt as u64, kmax),
                    "case {case} kmax {kmax} width {width}"
                );
            }
        }
    }

    #[test]
    fn rejects_bad_config() {
        assert!(Encoder::new(44100, 0, 16).is_err());
        assert!(Encoder::new(44100, 9, 16).is_err());
        assert!(Encoder::new(44100, 2, 12).is_err());
        assert!(Encoder::new(0, 2, 16).is_err());
        let mut e = Encoder::new(44100, 2, 16).unwrap();
        assert!(e.push_interleaved(&[1, 2, 3]).is_err());
    }
}
