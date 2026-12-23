//! In-house **FLAC decoder** — streaming per-frame, planar `i32` output.
//!
//! Replaces the claxon dependency: full subset coverage (CONSTANT / VERBATIM /
//! FIXED / LPC subframes, all four stereo assignments, wasted bits, Rice and
//! Rice2 partitions with escape codes), CRC-8 header and CRC-16 frame
//! verification, and 4/8/12/16/20/24/32-bit sample sizes.

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::bitio::{BitReader, RiceCpu};
use crate::crc::{crc16, crc8};
use crate::md5::Md5;
use crate::prof::{self, Ctr, Stage};

/// Parsed STREAMINFO.
#[derive(Debug, Clone, Default)]
pub struct StreamInfo {
    pub min_block_size: u32,
    pub max_block_size: u32,
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub total_samples: u64,
    pub md5: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// Not a FLAC stream (missing `fLaC` marker or STREAMINFO).
    NotFlac,
    /// Stream ended mid-structure.
    Truncated,
    /// A frame header failed to parse or its CRC-8 mismatched.
    BadFrameHeader(&'static str),
    /// Frame CRC-16 mismatched.
    BadFrameCrc,
    /// A subframe used a reserved/invalid coding.
    BadSubframe(&'static str),
    /// Frame parameters disagree with STREAMINFO (channels, rate).
    Inconsistent(&'static str),
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecodeError::NotFlac => write!(f, "flac: not a FLAC stream"),
            DecodeError::Truncated => write!(f, "flac: truncated stream"),
            DecodeError::BadFrameHeader(w) => write!(f, "flac: bad frame header ({w})"),
            DecodeError::BadFrameCrc => write!(f, "flac: frame CRC mismatch"),
            DecodeError::BadSubframe(w) => write!(f, "flac: bad subframe ({w})"),
            DecodeError::Inconsistent(w) => write!(f, "flac: inconsistent stream ({w})"),
        }
    }
}

impl core::error::Error for DecodeError {}

/// Streaming FLAC decoder over a complete in-memory stream.
pub struct Decoder<'a> {
    data: &'a [u8],
    /// Byte offset of the next frame's first byte.
    pos: usize,
    core: FrameDecoder,
    /// Samples per channel decoded so far.
    decoded: u64,
}

/// Decodes FLAC frames handed over one at a time — e.g. the packets a
/// demuxer cuts — given the stream's STREAMINFO. It owns its per-channel
/// scratch, so one `FrameDecoder` serves a whole stream without
/// re-allocating, and nothing needs the `fLaC` header in front of a frame.
/// Same checks as [`Decoder`]: header CRC-8, frame CRC-16, channel count.
pub struct FrameDecoder {
    info: StreamInfo,
    /// Scratch: per-channel decode buffers (channel-assignment domain).
    scratch: Vec<Vec<i32>>,
    /// The side channel of a 32-bit stereo frame (33 bits wide, so it does
    /// not fit the `i32` scratch). Empty until such a frame shows up.
    wide: Vec<i64>,
    /// Blocking strategy (true = variable) and coded frame/sample number of
    /// the frame decoded last.
    last_header: (bool, u64),
}

impl StreamInfo {
    /// The 34-byte STREAMINFO body, as the format lays it out.
    pub fn to_bytes(&self) -> [u8; 34] {
        let mut b = [0u8; 34];
        let put = |b: &mut [u8; 34], at: usize, v: u64, bytes: usize| {
            for k in 0..bytes {
                b[at + k] = (v >> (8 * (bytes - 1 - k))) as u8;
            }
        };
        put(&mut b, 0, u64::from(self.min_block_size), 2);
        put(&mut b, 2, u64::from(self.max_block_size), 2);
        put(&mut b, 4, u64::from(self.min_frame_size), 3);
        put(&mut b, 7, u64::from(self.max_frame_size), 3);
        // rate(20) channels-1(3) bps-1(5) total(36) = 64 bits
        let packed = (u64::from(self.sample_rate) & 0xF_FFFF) << 44
            | (u64::from(self.channels.saturating_sub(1)) & 7) << 41
            | (u64::from(self.bits_per_sample.saturating_sub(1)) & 31) << 36
            | (self.total_samples & 0xF_FFFF_FFFF);
        put(&mut b, 10, packed, 8);
        b[18..].copy_from_slice(&self.md5);
        b
    }

    /// STREAMINFO as a metadata block (marked last, type 0, length 34): the
    /// bytes MP4's `dfLa` box carries after its version and flags, and
    /// Matroska's CodecPrivate after `fLaC`.
    pub fn metadata_block(&self) -> [u8; 38] {
        let mut b = [0u8; 38];
        b[..4].copy_from_slice(&[0x80, 0, 0, 34]);
        b[4..].copy_from_slice(&self.to_bytes());
        b
    }

    /// A native FLAC stream header: `fLaC` + [`Self::metadata_block`]. The
    /// STREAMINFO body starts at offset 8.
    pub fn stream_header(&self) -> Vec<u8> {
        let mut h = Vec::with_capacity(42);
        h.extend_from_slice(b"fLaC");
        h.extend_from_slice(&self.metadata_block());
        h
    }

    /// Parse a STREAMINFO metadata block body (its 34 bytes, without the
    /// 4-byte block header). Longer input is fine; shorter is
    /// [`DecodeError::Truncated`].
    pub fn parse(block: &[u8]) -> Result<StreamInfo, DecodeError> {
        if block.len() < 34 {
            return Err(DecodeError::Truncated);
        }
        Ok(parse_streaminfo(&block[..34]))
    }
}

impl FrameDecoder {
    /// A decoder for frames of the stream `info` describes (1..=8 channels).
    pub fn new(info: StreamInfo) -> Result<FrameDecoder, DecodeError> {
        if info.channels == 0 || info.channels > 8 {
            return Err(DecodeError::Inconsistent("channels"));
        }
        // `StreamInfo`'s fields are public: a hand-built one could ask the
        // bit reader for more than 32 bits at a time.
        if info.bits_per_sample == 0 || info.bits_per_sample > 32 {
            return Err(DecodeError::Inconsistent("bits per sample"));
        }
        let scratch = vec![Vec::new(); info.channels as usize];
        Ok(FrameDecoder {
            info,
            scratch,
            wide: Vec::new(),
            last_header: (false, 0),
        })
    }

    pub fn streaminfo(&self) -> &StreamInfo {
        &self.info
    }

    /// Decode the frame at the start of `data` into `out` (planar, APPENDED
    /// per channel, as [`Decoder::next_frame`]). Returns `(block size, bytes
    /// the frame occupied)`; bytes after it are not looked at.
    pub fn decode_frame(
        &mut self,
        data: &[u8],
        out: &mut [Vec<i32>],
    ) -> Result<(usize, usize), DecodeError> {
        let _frame_scope = prof::scope(Stage::Frame);
        let (bs, ch_assign, used) = self.decode_coded(data)?;
        self.emit_planar(bs, ch_assign, out);
        Ok((bs, used))
    }

    /// Decode the frame at the start of `data` and APPEND it to `out`
    /// interleaved and converted to `S`, as
    /// [`Decoder::next_frame_interleaved`]. Returns `(block size, bytes the
    /// frame occupied)`; on an error `out` is left as it was.
    pub fn decode_frame_interleaved<S: Sample>(
        &mut self,
        data: &[u8],
        out: &mut Vec<S>,
    ) -> Result<(usize, usize), DecodeError> {
        let _frame_scope = prof::scope(Stage::Frame);
        let scale = S::scale(self.info.bits_per_sample)?;
        let (bs, ch_assign, used) = self.decode_coded(data)?;
        let _out_scope = prof::scope(Stage::Output);
        write_interleaved(&self.scratch, bs, ch_assign, scale, out);
        Ok((bs, used))
    }

    /// Stereo reconstruction in the scratch, then append it to `out`.
    fn emit_planar(&mut self, bs: usize, ch_assign: u32, out: &mut [Vec<i32>]) {
        let decorr_scope = prof::scope(Stage::Decorr);
        if let [a, b] = &mut self.scratch[..] {
            decorrelate(ch_assign, &mut a[..bs], &mut b[..bs]);
        }
        drop(decorr_scope);
        let _out_scope = prof::scope(Stage::Output);
        for (o, s) in out.iter_mut().zip(&self.scratch) {
            o.extend_from_slice(&s[..bs]);
        }
    }
}

impl<'a> Decoder<'a> {
    /// Parse the marker + metadata blocks. Fails fast on non-FLAC input.
    pub fn new(data: &'a [u8]) -> Result<Self, DecodeError> {
        if data.len() < 4 + 4 + 34 || &data[..4] != b"fLaC" {
            return Err(DecodeError::NotFlac);
        }
        let mut pos = 4usize;
        let mut info: Option<StreamInfo> = None;
        loop {
            if pos + 4 > data.len() {
                return Err(DecodeError::Truncated);
            }
            let hdr = data[pos];
            let last = hdr & 0x80 != 0;
            let btype = hdr & 0x7F;
            let len = ((data[pos + 1] as usize) << 16)
                | ((data[pos + 2] as usize) << 8)
                | data[pos + 3] as usize;
            pos += 4;
            if pos + len > data.len() {
                return Err(DecodeError::Truncated);
            }
            if btype == 0 {
                if len < 34 {
                    return Err(DecodeError::NotFlac);
                }
                info = Some(parse_streaminfo(&data[pos..pos + 34]));
            }
            pos += len;
            if last {
                break;
            }
        }
        let info = info.ok_or(DecodeError::NotFlac)?;
        let core = FrameDecoder::new(info)?;
        Ok(Decoder {
            data,
            pos,
            core,
            decoded: 0,
        })
    }

    pub fn streaminfo(&self) -> &StreamInfo {
        &self.core.info
    }

    /// Decode the next frame into `out` (planar, one Vec per channel; each
    /// channel's samples are APPENDED). Returns the frame's block size, or
    /// `None` at end of stream.
    pub fn next_frame(&mut self, out: &mut [Vec<i32>]) -> Result<Option<usize>, DecodeError> {
        let _frame_scope = prof::scope(Stage::Frame);
        let Some((bs, ch_assign)) = self.decode_frame()? else {
            return Ok(None);
        };
        self.core.emit_planar(bs, ch_assign, out);
        Ok(Some(bs))
    }

    /// Decode the next frame and APPEND it to `out` interleaved (frame by
    /// frame, channels in stream order), converted to `S`:
    ///
    /// - `i32`: the native-width sample values (what [`Decoder::next_frame`]
    ///   gives, interleaved);
    /// - `f32`: normalised to [-1, 1) as `sample / 2^(bits_per_sample - 1)`
    ///   (exact for up to 24-bit streams);
    /// - `i16`: streams of at most 16 bits, scaled up to the 16-bit grid
    ///   (`sample << (16 - bits_per_sample)`); a wider stream is an
    ///   [`DecodeError::Inconsistent`] error before anything is decoded.
    ///
    /// Stereo decorrelation, interleaving and the conversion are one pass
    /// over the decoded channels, so this is the cheapest way to interleaved
    /// PCM. Returns the frame's block size, or `None` at end of stream; on an
    /// error `out` is left as it was.
    pub fn next_frame_interleaved<S: Sample>(
        &mut self,
        out: &mut Vec<S>,
    ) -> Result<Option<usize>, DecodeError> {
        let _frame_scope = prof::scope(Stage::Frame);
        let scale = S::scale(self.core.info.bits_per_sample)?;
        let Some((bs, ch_assign)) = self.decode_frame()? else {
            return Ok(None);
        };
        let _out_scope = prof::scope(Stage::Output);
        write_interleaved(&self.core.scratch, bs, ch_assign, scale, out);
        Ok(Some(bs))
    }

    /// Decode the next frame into the core's scratch (coded channel
    /// domain). Returns `(block size, channel assignment)`, or `None` at end
    /// of stream. `pos` advances only past a frame that decoded cleanly.
    ///
    /// Bytes after the audio that are not a frame end the stream instead of
    /// failing it: once every sample STREAMINFO promises has been decoded, or,
    /// when it states no total, when they are a tag (ID3v1 `TAG`, APEv2
    /// `APETAGEX`, `ID3`). Taggers append these to FLAC files. More real
    /// frames are still decoded (and [`decode`] refuses a stream that holds
    /// more samples than it says).
    fn decode_frame(&mut self) -> Result<Option<(usize, u32)>, DecodeError> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let rest = &self.data[self.pos..];
        match self.core.decode_coded(rest) {
            Ok((bs, ch_assign, used)) => {
                self.pos += used;
                self.decoded += bs as u64;
                Ok(Some((bs, ch_assign)))
            }
            Err(e) => {
                let total = self.core.info.total_samples;
                let trailing = self.decoded > 0
                    && if total != 0 {
                        self.decoded >= total
                    } else {
                        is_trailing_tag(rest)
                    };
                if trailing {
                    self.pos = self.data.len();
                    Ok(None)
                } else {
                    Err(e)
                }
            }
        }
    }
}

/// Whether `rest` starts with a tag format taggers append after FLAC audio.
fn is_trailing_tag(rest: &[u8]) -> bool {
    rest.starts_with(b"TAG") || rest.starts_with(b"APETAGEX") || rest.starts_with(b"ID3")
}

/// Decode a complete FLAC stream and check it against what its headers say.
///
/// On top of the CRC checks of [`decode`], this verifies that
///
/// - frame numbers (fixed block size) or sample numbers (variable block size)
///   run on without a gap, repeat or reordering, and the blocking strategy
///   does not change;
/// - the number of samples decoded equals STREAMINFO `total_samples`, when
///   that is non-zero;
/// - the MD5 of the decoded PCM equals STREAMINFO `md5`, when that is not all
///   zero (the encoder had no signature to give).
///
/// A failure is [`DecodeError::Inconsistent`]. Hashing costs time, so this is
/// separate from [`decode`]. Output size is bounded as in [`decode`].
pub fn decode_verified(data: &[u8]) -> Result<(StreamInfo, Vec<Vec<i32>>), DecodeError> {
    let mut dec = Decoder::new(data)?;
    let info = dec.streaminfo().clone();
    let expected = info.total_samples.min(8 * data.len() as u64);
    let mut out: Vec<Vec<i32>> = (0..info.channels)
        .map(|_| Vec::with_capacity(expected as usize))
        .collect();
    let (mut frames, mut samples) = (0u64, 0u64);
    let mut strategy = None;
    while let Some(bs) = dec.next_frame(&mut out)? {
        let (variable, number) = dec.core.last_header;
        if *strategy.get_or_insert(variable) != variable {
            return Err(DecodeError::Inconsistent("blocking strategy changed"));
        }
        let want = if variable { samples } else { frames };
        if number != want {
            return Err(DecodeError::Inconsistent("frame number out of sequence"));
        }
        frames += 1;
        samples += bs as u64;
        if info.total_samples != 0 && samples > info.total_samples {
            return Err(DecodeError::Inconsistent("more samples than total_samples"));
        }
    }
    if info.total_samples != 0 && samples != info.total_samples {
        return Err(DecodeError::Inconsistent(
            "fewer samples than total_samples",
        ));
    }
    if info.md5 != [0; 16] && pcm_md5(&out, info.bits_per_sample) != info.md5 {
        return Err(DecodeError::Inconsistent("md5 mismatch"));
    }
    Ok((info, out))
}

/// MD5 of planar samples as STREAMINFO defines it: interleaved, little-endian,
/// each sample sign-extended to a whole number of bytes.
fn pcm_md5(chans: &[Vec<i32>], bps: u32) -> [u8; 16] {
    let width = bps.div_ceil(8) as usize;
    let mut md5 = Md5::new();
    let mut buf = Vec::with_capacity(4096 * chans.len() * width);
    let n = chans.first().map_or(0, Vec::len);
    for start in (0..n).step_by(4096) {
        buf.clear();
        for i in start..(start + 4096).min(n) {
            for c in chans {
                buf.extend_from_slice(&c[i].to_le_bytes()[..width]);
            }
        }
        md5.update(&buf);
    }
    md5.finalize()
}

impl FrameDecoder {
    /// Parse and decode the frame at the start of `data` into `scratch`
    /// (coded channel domain: a stereo pair is still in its coded
    /// assignment), verifying both CRCs. Returns `(block size, channel
    /// assignment, bytes the frame occupied)`.
    fn decode_coded(&mut self, data: &[u8]) -> Result<(usize, u32, usize), DecodeError> {
        prof::count(Ctr::Frames, 1);
        let hdr_scope = prof::scope(Stage::Header);
        let mut br = BitReader::new(data);

        // --- frame header ---
        let sync = br.read_bits(14).ok_or(DecodeError::Truncated)?;
        if sync != 0x3FFE {
            return Err(DecodeError::BadFrameHeader("sync"));
        }
        if br.read_bits(1).ok_or(DecodeError::Truncated)? != 0 {
            return Err(DecodeError::BadFrameHeader("reserved"));
        }
        let variable_blocking = br.read_bits(1).ok_or(DecodeError::Truncated)? != 0;
        let bs_code = br.read_bits(4).ok_or(DecodeError::Truncated)?;
        let sr_code = br.read_bits(4).ok_or(DecodeError::Truncated)?;
        let ch_assign = br.read_bits(4).ok_or(DecodeError::Truncated)?;
        let ss_code = br.read_bits(3).ok_or(DecodeError::Truncated)?;
        if br.read_bits(1).ok_or(DecodeError::Truncated)? != 0 {
            return Err(DecodeError::BadFrameHeader("reserved2"));
        }
        let number = read_utf8(&mut br).ok_or(DecodeError::BadFrameHeader("frame number"))?;
        self.last_header = (variable_blocking, number);

        let bs = match bs_code {
            0 => return Err(DecodeError::BadFrameHeader("blocksize code 0")),
            1 => 192usize,
            2..=5 => 576usize << (bs_code - 2),
            6 => br.read_bits(8).ok_or(DecodeError::Truncated)? as usize + 1,
            7 => br.read_bits(16).ok_or(DecodeError::Truncated)? as usize + 1,
            _ => 256usize << (bs_code - 8),
        };
        // The frame header may restate the sample rate (checked below).
        let frame_rate = match sr_code {
            0 => None,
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
            12 => Some(br.read_bits(8).ok_or(DecodeError::Truncated)? * 1000),
            13 => Some(br.read_bits(16).ok_or(DecodeError::Truncated)?),
            14 => Some(br.read_bits(16).ok_or(DecodeError::Truncated)? * 10),
            _ => return Err(DecodeError::BadFrameHeader("sample-rate code 15")),
        };
        let bps = match ss_code {
            0 => self.info.bits_per_sample,
            1 => 8,
            2 => 12,
            4 => 16,
            5 => 20,
            6 => 24,
            7 => 32,
            _ => return Err(DecodeError::BadFrameHeader("sample-size code")),
        };

        // CRC-8 covers the header bytes up to (not including) the CRC byte.
        debug_assert!(br.is_byte_aligned());
        let hdr_len = br.byte_pos();
        let hcrc = br.read_bits(8).ok_or(DecodeError::Truncated)? as u8;
        if crc8(&data[..hdr_len]) != hcrc {
            return Err(DecodeError::BadFrameHeader("crc8"));
        }
        // RFC 9639 section 9.1.6: a block size of 65536 is forbidden.
        if bs > 65535 {
            return Err(DecodeError::BadFrameHeader("blocksize 65536"));
        }
        // Rate and depth in the header must be the ones STREAMINFO gives (a
        // decoder may stop here, RFC 9639 section 9). The depth also drives
        // `Sample::scale`, which would otherwise scale a frame wrongly. A
        // STREAMINFO rate of 0 (unknown, e.g. a container that does not give
        // one) is not compared.
        if frame_rate.is_some_and(|r| self.info.sample_rate != 0 && r != self.info.sample_rate) {
            return Err(DecodeError::Inconsistent("frame sample rate"));
        }
        if bps != self.info.bits_per_sample {
            return Err(DecodeError::Inconsistent("frame bit depth"));
        }

        // --- channels for this assignment ---
        let (nch, side_ch): (usize, [bool; 2]) = match ch_assign {
            0..=7 => ((ch_assign + 1) as usize, [false, false]),
            8 => (2, [false, true]),  // left/side
            9 => (2, [true, false]),  // side/right
            10 => (2, [false, true]), // mid/side
            _ => return Err(DecodeError::BadFrameHeader("channel assignment")),
        };
        if nch != self.info.channels as usize {
            return Err(DecodeError::Inconsistent("frame channels"));
        }
        drop(hdr_scope);
        prof::count(
            match ch_assign {
                8 => Ctr::LeftSide,
                9 => Ctr::SideRight,
                10 => Ctr::MidSide,
                _ => Ctr::Independent,
            },
            1,
        );

        // --- subframes ---
        let mut wide_side = false;
        for (c, buf) in self.scratch.iter_mut().take(nch).enumerate() {
            let is_side = c < 2 && side_ch[c];
            let sub_bps = bps + u32::from(is_side);
            // Size without re-zeroing what will be overwritten: shrink is
            // O(1), and growth only zero-fills the newly exposed tail once
            // per size change (block sizes are constant within a stream).
            if buf.len() != bs {
                buf.clear();
                buf.resize(bs, 0);
            }
            if sub_bps > 32 {
                // 32-bit stereo side channel: decoded into `wide` (i64), with
                // `buf` holding only its i32 residuals.
                decode_subframe_wide(&mut br, bs, sub_bps, buf, &mut self.wide)?;
                wide_side = true;
            } else {
                decode_subframe(&mut br, bs, sub_bps, buf)?;
            }
        }
        // A wide side channel is undone right here (in i64), so the scratch
        // leaves holding left/right: report the frame as independent.
        let ch_assign = if wide_side {
            let [a, b] = &mut self.scratch[..] else {
                unreachable!("side channels are stereo only")
            };
            undo_wide_side(ch_assign, &mut a[..bs], &mut b[..bs], &self.wide[..bs]);
            1
        } else {
            ch_assign
        };

        // --- footer ---
        let crc_scope = prof::scope(Stage::Crc16);
        br.align_to_byte();
        let frame_len = br.byte_pos();
        let fcrc = br.read_bits(16).ok_or(DecodeError::Truncated)? as u16;
        prof::count(Ctr::CrcBytes, frame_len as u64);
        if crc16(&data[..frame_len]) != fcrc {
            return Err(DecodeError::BadFrameCrc);
        }
        drop(crc_scope);
        Ok((bs, ch_assign, frame_len + 2))
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
    impl Sealed for i16 {}
}

/// Per-stream conversion parameters for a [`Sample`] type.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    /// `1 / 2^(bps - 1)` (f32 output).
    inv: f32,
    /// `16 - bps` (i16 output).
    up: u32,
}

/// Output sample types for [`Decoder::next_frame_interleaved`]: `i32`
/// (native width), `f32` (normalised) and `i16` (streams of at most 16
/// bits). Sealed: the conversions belong to this crate.
pub trait Sample: Copy + Default + sealed::Sealed {
    #[doc(hidden)]
    fn scale(bits_per_sample: u32) -> Result<Scale, DecodeError>;
    #[doc(hidden)]
    fn from_native(v: i32, s: Scale) -> Self;
}

fn base_scale(bps: u32) -> Scale {
    Scale {
        inv: 1.0 / (1u64 << (bps.clamp(1, 32) - 1)) as f32,
        up: 16u32.saturating_sub(bps),
    }
}

impl Sample for i32 {
    fn scale(bps: u32) -> Result<Scale, DecodeError> {
        Ok(base_scale(bps))
    }
    #[inline(always)]
    fn from_native(v: i32, _: Scale) -> i32 {
        v
    }
}

impl Sample for f32 {
    fn scale(bps: u32) -> Result<Scale, DecodeError> {
        Ok(base_scale(bps))
    }
    #[inline(always)]
    fn from_native(v: i32, s: Scale) -> f32 {
        v as f32 * s.inv
    }
}

impl Sample for i16 {
    fn scale(bps: u32) -> Result<Scale, DecodeError> {
        if bps > 16 {
            return Err(DecodeError::Inconsistent(
                "i16 output needs a stream of at most 16 bits per sample",
            ));
        }
        Ok(base_scale(bps))
    }
    #[inline(always)]
    fn from_native(v: i32, s: Scale) -> i16 {
        (v << s.up) as i16
    }
}

/// Decorrelate (stereo), interleave and convert one decoded block from the
/// coded-channel scratch onto the end of `out`, in one pass.
fn write_interleaved<S: Sample>(
    chans: &[Vec<i32>],
    bs: usize,
    ch_assign: u32,
    scale: Scale,
    out: &mut Vec<S>,
) {
    let total = bs * chans.len();
    out.reserve(total);
    let dst = &mut out.spare_capacity_mut()[..total];
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports the feature the twin was compiled for.
        unsafe { fill_interleaved_avx2(chans, bs, ch_assign, scale, dst) };
    } else {
        fill_interleaved(chans, bs, ch_assign, scale, dst);
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    fill_interleaved(chans, bs, ch_assign, scale, dst);
    // SAFETY: the `total` places after the old end were reserved and, by
    // `fill_interleaved`, each written.
    unsafe { out.set_len(out.len() + total) };
}

/// [`fill_interleaved`] compiled for AVX2: the same loops, eight lanes wide.
///
/// # Safety
/// AVX2 must be available.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn fill_interleaved_avx2<S: Sample>(
    chans: &[Vec<i32>],
    bs: usize,
    ch_assign: u32,
    scale: Scale,
    dst: &mut [MaybeUninit<S>],
) {
    fill_interleaved(chans, bs, ch_assign, scale, dst);
}

/// The body of [`write_interleaved`]: writes every place of `dst`, which has
/// `bs` for each channel.
#[inline(always)]
fn fill_interleaved<S: Sample>(
    chans: &[Vec<i32>],
    bs: usize,
    ch_assign: u32,
    scale: Scale,
    dst: &mut [MaybeUninit<S>],
) {
    let nch = chans.len();
    assert_eq!(dst.len(), bs * nch);
    let cv = |v: i32| MaybeUninit::new(S::from_native(v, scale));
    match chans {
        [m] => {
            for (d, &v) in dst.iter_mut().zip(&m[..bs]) {
                *d = cv(v);
            }
        }
        [a, b] => {
            let pairs = dst.chunks_exact_mut(2).zip(a[..bs].iter().zip(&b[..bs]));
            match ch_assign {
                8 => {
                    // left/side: R = L - side
                    for (d, (&l, &s)) in pairs {
                        d[0] = cv(l);
                        d[1] = cv(l.wrapping_sub(s));
                    }
                }
                9 => {
                    // side/right: L = side + R
                    for (d, (&s, &r)) in pairs {
                        d[0] = cv(s.wrapping_add(r));
                        d[1] = cv(r);
                    }
                }
                10 => {
                    // mid/side (the exact i32 form: see `decorrelate`)
                    for (d, (&m, &s)) in pairs {
                        let r = m.wrapping_sub(s >> 1);
                        d[0] = cv(r.wrapping_add(s));
                        d[1] = cv(r);
                    }
                }
                _ => {
                    for (d, (&l, &r)) in pairs {
                        d[0] = cv(l);
                        d[1] = cv(r);
                    }
                }
            }
        }
        _ => {
            for (c, ch) in chans.iter().enumerate() {
                for (d, &v) in dst[c..].iter_mut().step_by(nch).zip(&ch[..bs]) {
                    *d = cv(v);
                }
            }
        }
    }
}

/// Undo a stereo channel assignment in place: `a`/`b` hold the coded
/// channel pair (left/side, side/right, mid/side) and come out as
/// left/right. Independent channels (`ch_assign` 0..=7) are untouched.
///
/// Mid/side in `i32`: with `mid = 2m + (s & 1)`, exactly
/// `(mid + s) >> 1 == m + (s >> 1) + (s & 1)` and
/// `(mid - s) >> 1 == m - (s >> 1)`, so `R = m - (s >> 1)` and `L = R + s`,
/// wrapping, equal the `i64` textbook form truncated to 32 bits for every
/// input (`decorrelate_ref` in the tests). That keeps the lanes 32-bit, so
/// the loops vectorize 4-wide.
fn decorrelate(ch_assign: u32, a: &mut [i32], b: &mut [i32]) {
    match ch_assign {
        8 => {
            // left/side: R = L - side
            for (l, s) in a.iter().zip(b.iter_mut()) {
                *s = l.wrapping_sub(*s);
            }
        }
        9 => {
            // side/right: L = side + R
            for (s, r) in a.iter_mut().zip(b.iter()) {
                *s = s.wrapping_add(*r);
            }
        }
        10 => {
            // mid/side
            for (m, s) in a.iter_mut().zip(b.iter_mut()) {
                let r = m.wrapping_sub(*s >> 1);
                *m = r.wrapping_add(*s);
                *s = r;
            }
        }
        _ => {}
    }
}

fn parse_streaminfo(b: &[u8]) -> StreamInfo {
    let mut br = BitReader::new(b);
    let min_block_size = br.read_bits(16).unwrap();
    let max_block_size = br.read_bits(16).unwrap();
    let min_frame_size = br.read_bits(24).unwrap();
    let max_frame_size = br.read_bits(24).unwrap();
    let sample_rate = br.read_bits(20).unwrap();
    let channels = br.read_bits(3).unwrap() + 1;
    let bits_per_sample = br.read_bits(5).unwrap() + 1;
    let hi = br.read_bits(4).unwrap() as u64;
    let lo = br.read_bits(32).unwrap() as u64;
    let total_samples = (hi << 32) | lo;
    let mut md5 = [0u8; 16];
    for m in md5.iter_mut() {
        *m = br.read_bits(8).unwrap() as u8;
    }
    StreamInfo {
        min_block_size,
        max_block_size,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bits_per_sample,
        total_samples,
        md5,
    }
}

/// FLAC's UTF-8-style frame/sample number (up to 7 bytes / 36 bits).
fn read_utf8(br: &mut BitReader) -> Option<u64> {
    let lead = br.read_bits(8)?;
    if lead & 0x80 == 0 {
        return Some(lead as u64);
    }
    let nconts = (lead as u8).leading_ones() - 1;
    if nconts == 0 || nconts > 6 {
        return None;
    }
    let mut val = (lead as u64) & (0x7F >> nconts);
    for _ in 0..nconts {
        let c = br.read_bits(8)?;
        if c & 0xC0 != 0x80 {
            return None;
        }
        val = (val << 6) | (c as u64 & 0x3F);
    }
    Some(val)
}

/// Decode one subframe into `out` (pre-sized to the block length; every slot
/// is written except explicit zero-runs, which are filled here).
fn decode_subframe(
    br: &mut BitReader,
    bs: usize,
    bps: u32,
    out: &mut [i32],
) -> Result<(), DecodeError> {
    debug_assert_eq!(out.len(), bs);
    prof::count(Ctr::Subframes, 1);
    let hdr_scope = prof::scope(Stage::SubHeader);
    if br.read_bits(1).ok_or(DecodeError::Truncated)? != 0 {
        return Err(DecodeError::BadSubframe("padding bit"));
    }
    let ty = br.read_bits(6).ok_or(DecodeError::Truncated)?;
    let wasted = if br.read_bits(1).ok_or(DecodeError::Truncated)? == 1 {
        br.read_unary().ok_or(DecodeError::Truncated)? + 1
    } else {
        0
    };
    if wasted >= bps {
        return Err(DecodeError::BadSubframe("wasted bits >= bps"));
    }
    let ebps = bps - wasted; // effective coded bit depth

    match ty {
        0b000000 => {
            drop(hdr_scope);
            let _s = prof::scope(Stage::Misc);
            prof::count(Ctr::Constant, 1);
            let v = br.read_signed(ebps).ok_or(DecodeError::Truncated)?;
            out.fill(v);
        }
        0b000001 => {
            drop(hdr_scope);
            let _s = prof::scope(Stage::Misc);
            prof::count(Ctr::Verbatim, 1);
            br.read_signed_run(ebps, out)
                .ok_or(DecodeError::Truncated)?;
        }
        0b001000..=0b001100 => {
            let order = (ty & 0x07) as usize;
            if order > bs {
                return Err(DecodeError::BadSubframe("fixed order > blocksize"));
            }
            for slot in out[..order].iter_mut() {
                *slot = br.read_signed(ebps).ok_or(DecodeError::Truncated)?;
            }
            drop(hdr_scope);
            prof::count(Ctr::FixedSub, 1);
            decode_residual(br, bs, order, out)?;
            let _s = prof::scope(Stage::Fixed);
            restore_fixed(out, order);
        }
        0b100000..=0b111111 => {
            let order = ((ty & 0x1F) + 1) as usize;
            if order > bs {
                return Err(DecodeError::BadSubframe("lpc order > blocksize"));
            }
            for slot in out[..order].iter_mut() {
                *slot = br.read_signed(ebps).ok_or(DecodeError::Truncated)?;
            }
            let prec = br.read_bits(4).ok_or(DecodeError::Truncated)? + 1;
            if prec > 15 {
                return Err(DecodeError::BadSubframe("qlp precision 16"));
            }
            let shift = br.read_signed(5).ok_or(DecodeError::Truncated)?;
            if shift < 0 {
                return Err(DecodeError::BadSubframe("negative shift"));
            }
            let mut qlp = [0i32; 32];
            for q in qlp.iter_mut().take(order) {
                *q = br.read_signed(prec).ok_or(DecodeError::Truncated)?;
            }
            drop(hdr_scope);
            prof::count(Ctr::LpcSub, 1);
            prof::count(Ctr::LpcOrderSum, order as u64);
            prof::count(Ctr::LpcHighOrder, u64::from(order > 12));
            // Accumulator bound: |sum| < 2^(ebps-1) * 2^(prec-1) * order.
            let acc_bits = ebps + prec + (usize::BITS - (order - 1).leading_zeros());
            prof::count(
                if acc_bits <= 32 {
                    Ctr::LpcSamples32
                } else {
                    Ctr::LpcSamples64
                },
                (bs - order) as u64,
            );
            decode_residual(br, bs, order, out)?;
            let _s = prof::scope(Stage::Lpc);
            restore_lpc(out, &qlp[..order], shift as u32, ebps);
        }
        _ => return Err(DecodeError::BadSubframe("reserved type")),
    }

    if wasted > 0 {
        let _s = prof::scope(Stage::Misc);
        for v in out.iter_mut() {
            *v <<= wasted;
        }
    }
    Ok(())
}

/// Decode one subframe wider than 32 bits (the 33-bit side channel of a
/// 32-bit stereo frame) into `out` as `i64`. Residuals still fit `i32` (the
/// format requires it), so they are read into `res` by [`decode_residual`];
/// prediction and the wasted-bits shift run in `i64`. Wrapping arithmetic
/// keeps a hostile stream from panicking; a valid one never wraps (33-bit
/// samples, 15-bit coefficients, at most 32 taps).
fn decode_subframe_wide(
    br: &mut BitReader,
    bs: usize,
    bps: u32,
    res: &mut [i32],
    out: &mut Vec<i64>,
) -> Result<(), DecodeError> {
    debug_assert_eq!(res.len(), bs);
    prof::count(Ctr::Subframes, 1);
    out.clear();
    out.resize(bs, 0);
    if br.read_bits(1).ok_or(DecodeError::Truncated)? != 0 {
        return Err(DecodeError::BadSubframe("padding bit"));
    }
    let ty = br.read_bits(6).ok_or(DecodeError::Truncated)?;
    let wasted = if br.read_bits(1).ok_or(DecodeError::Truncated)? == 1 {
        br.read_unary().ok_or(DecodeError::Truncated)? + 1
    } else {
        0
    };
    if wasted >= bps {
        return Err(DecodeError::BadSubframe("wasted bits >= bps"));
    }
    let ebps = bps - wasted;
    let warm_up = |out: &mut [i64], br: &mut BitReader| -> Result<(), DecodeError> {
        for slot in out.iter_mut() {
            *slot = br.read_signed_wide(ebps).ok_or(DecodeError::Truncated)?;
        }
        Ok(())
    };

    match ty {
        0b000000 => {
            let v = br.read_signed_wide(ebps).ok_or(DecodeError::Truncated)?;
            out.fill(v);
        }
        0b000001 => warm_up(out, br)?,
        0b001000..=0b001100 => {
            let order = (ty & 0x07) as usize;
            if order > bs {
                return Err(DecodeError::BadSubframe("fixed order > blocksize"));
            }
            warm_up(&mut out[..order], br)?;
            decode_residual(br, bs, order, res)?;
            for i in order..bs {
                let x = |k: usize| out[i - k];
                let pred = match order {
                    0 => 0,
                    1 => x(1),
                    2 => x(1).wrapping_mul(2).wrapping_sub(x(2)),
                    3 => x(1).wrapping_sub(x(2)).wrapping_mul(3).wrapping_add(x(3)),
                    _ => x(1)
                        .wrapping_add(x(3))
                        .wrapping_mul(4)
                        .wrapping_sub(x(2).wrapping_mul(6))
                        .wrapping_sub(x(4)),
                };
                out[i] = pred.wrapping_add(res[i] as i64);
            }
        }
        0b100000..=0b111111 => {
            let order = ((ty & 0x1F) + 1) as usize;
            if order > bs {
                return Err(DecodeError::BadSubframe("lpc order > blocksize"));
            }
            warm_up(&mut out[..order], br)?;
            let prec = br.read_bits(4).ok_or(DecodeError::Truncated)? + 1;
            if prec > 15 {
                return Err(DecodeError::BadSubframe("qlp precision 16"));
            }
            let shift = br.read_signed(5).ok_or(DecodeError::Truncated)?;
            if shift < 0 {
                return Err(DecodeError::BadSubframe("negative shift"));
            }
            let mut qlp = [0i64; 32];
            for q in qlp.iter_mut().take(order) {
                *q = br.read_signed(prec).ok_or(DecodeError::Truncated)? as i64;
            }
            decode_residual(br, bs, order, res)?;
            for i in order..bs {
                let mut sum = 0i64;
                for (j, &q) in qlp[..order].iter().enumerate() {
                    sum = sum.wrapping_add(q.wrapping_mul(out[i - 1 - j]));
                }
                out[i] = (sum >> shift).wrapping_add(res[i] as i64);
            }
        }
        _ => return Err(DecodeError::BadSubframe("reserved type")),
    }

    if wasted > 0 {
        for v in out.iter_mut() {
            *v = v.wrapping_shl(wasted);
        }
    }
    Ok(())
}

/// Undo a stereo assignment whose side channel is wide (`side`, i64): the
/// other coded channel is in `a` (left, mid) or `b` (right), and both come
/// out as left/right. Exact in i64; the results fit i32 in a valid stream.
fn undo_wide_side(ch_assign: u32, a: &mut [i32], b: &mut [i32], side: &[i64]) {
    let lr = a.iter_mut().zip(b.iter_mut()).zip(side);
    match ch_assign {
        8 => {
            // left/side: R = L - side
            for ((l, r), &s) in lr {
                *r = (*l as i64).wrapping_sub(s) as i32;
            }
        }
        9 => {
            // side/right: L = side + R
            for ((l, r), &s) in lr {
                *l = s.wrapping_add(*r as i64) as i32;
            }
        }
        _ => {
            // mid/side: mid = (L + R) >> 1 lost the low bit, which side keeps
            for ((m, r), &s) in lr {
                let sum = ((*m as i64) << 1) | (s & 1);
                *m = (sum.wrapping_add(s) >> 1) as i32;
                *r = (sum.wrapping_sub(s) >> 1) as i32;
            }
        }
    }
}

/// Partitioned Rice residual: fills `out[order..]` (warm-ups already in
/// `out[..order]`).
fn decode_residual(
    br: &mut BitReader,
    bs: usize,
    order: usize,
    out: &mut [i32],
) -> Result<(), DecodeError> {
    let _s = prof::scope(Stage::Residual);
    prof::count(Ctr::Residuals, (bs - order) as u64);
    let method = br.read_bits(2).ok_or(DecodeError::Truncated)?;
    let (pbits, escape) = match method {
        0 => (4u32, 15u32),
        1 => (5u32, 31u32),
        _ => return Err(DecodeError::BadSubframe("residual method")),
    };
    let po = br.read_bits(4).ok_or(DecodeError::Truncated)?;
    let n_part = 1usize << po;
    let psize = bs >> po;
    // Partition 0 is short by the warm-up samples, so it must not go negative,
    // and the block must split evenly.
    if bs % n_part != 0 || psize < order {
        return Err(DecodeError::BadSubframe("partition geometry"));
    }
    let cpu = RiceCpu::detect();
    let mut w = order;
    for part in 0..n_part {
        let cnt = if part == 0 { psize - order } else { psize };
        let param = br.read_bits(pbits).ok_or(DecodeError::Truncated)?;
        prof::count(Ctr::Partitions, 1);
        if param == escape {
            prof::count(Ctr::EscapePartitions, 1);
            let raw = br.read_bits(5).ok_or(DecodeError::Truncated)?;
            if raw > 0 {
                br.read_signed_run(raw, &mut out[w..w + cnt])
                    .ok_or(DecodeError::Truncated)?;
            } else {
                out[w..w + cnt].fill(0);
            }
            w += cnt;
        } else {
            br.read_rice_signed_run(param, &mut out[w..w + cnt], cpu)
                .ok_or(DecodeError::Truncated)?;
            w += cnt;
        }
    }
    debug_assert_eq!(w, bs);
    Ok(())
}

/// Invert the fixed polynomial predictors in place (samples after warm-up are
/// residuals on entry, samples on exit).
///
/// The predictor state (the last `order` samples) rides in registers, so a
/// sample's only dependency on the one before it is a scaled add — not a
/// store-to-load round trip through `buf`. Wrapping `i32` arithmetic is
/// exact mod 2^32 in any order, so this equals the textbook form bit for
/// bit (`restore_fixed_ref` in the tests).
fn restore_fixed(buf: &mut [i32], order: usize) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports the feature the kernel was compiled for.
        let done = unsafe {
            match order {
                1 => restore_fixed_avx2::<1>(buf),
                2 => restore_fixed_avx2::<2>(buf),
                3 => restore_fixed_avx2::<3>(buf),
                4 => restore_fixed_avx2::<4>(buf),
                _ => return,
            }
        };
        // The rest, with the last samples restored as its warm-up.
        return restore_fixed_scalar(&mut buf[done - order..], order);
    }
    restore_fixed_scalar(buf, order)
}

/// [`restore_fixed`] eight samples at a time; returns how many samples of `buf`
/// are done.
///
/// A residual of order k is a k-th difference, so undoing it is k running sums
/// one after the other, each over the last one's output. Within a vector a
/// running sum is three shifted adds, and what came before is one more.
///
/// # Safety
/// AVX2 must be available; `ORDER` in `1..=4` and at most `buf.len()`.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn restore_fixed_avx2<const ORDER: usize>(buf: &mut [i32]) -> usize {
    use core::arch::x86_64::*;
    // Where each sum stands after the warm-up: the differences at its last
    // sample, from order ORDER - 1 down to the sample itself.
    let mut carry = [_mm256_setzero_si256(); ORDER];
    let mut diffs = [0i32; ORDER];
    diffs.copy_from_slice(&buf[..ORDER]);
    for (k, c) in carry.iter_mut().rev().enumerate() {
        *c = _mm256_set1_epi32(diffs[ORDER - 1]);
        for i in (k + 1..ORDER).rev() {
            diffs[i] = diffs[i].wrapping_sub(diffs[i - 1]);
        }
    }
    let top = _mm256_set1_epi32(7);
    let mut done = ORDER;
    for block in buf[ORDER..].chunks_exact_mut(8) {
        let at = block.as_mut_ptr() as *mut __m256i;
        let mut v = _mm256_loadu_si256(at);
        for c in &mut carry {
            v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
            v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
            // The lower half's sum into every lane of the upper half.
            let low = _mm256_permute2x128_si256::<0x08>(v, v);
            v = _mm256_add_epi32(v, _mm256_shuffle_epi32::<0xff>(low));
            v = _mm256_add_epi32(v, *c);
            *c = _mm256_permutevar8x32_epi32(v, top);
        }
        _mm256_storeu_si256(at, v);
        done += 8;
    }
    done
}

/// The portable [`restore_fixed`].
fn restore_fixed_scalar(buf: &mut [i32], order: usize) {
    let (warm, rest) = buf.split_at_mut(order);
    match order {
        0 => {}
        1 => {
            let mut p1 = warm[0];
            for x in rest {
                p1 = x.wrapping_add(p1);
                *x = p1;
            }
        }
        2 => {
            let (mut p2, mut p1) = (warm[0], warm[1]);
            for x in rest {
                let v = x.wrapping_add(p1.wrapping_mul(2)).wrapping_sub(p2);
                *x = v;
                (p2, p1) = (p1, v);
            }
        }
        3 => {
            let (mut p3, mut p2, mut p1) = (warm[0], warm[1], warm[2]);
            for x in rest {
                let v = x
                    .wrapping_add(p3)
                    .wrapping_sub(p2.wrapping_mul(3))
                    .wrapping_add(p1.wrapping_mul(3));
                *x = v;
                (p3, p2, p1) = (p2, p1, v);
            }
        }
        4 => {
            let (mut p4, mut p3, mut p2, mut p1) = (warm[0], warm[1], warm[2], warm[3]);
            for x in rest {
                let v = x
                    .wrapping_sub(p4)
                    .wrapping_add(p3.wrapping_mul(4))
                    .wrapping_sub(p2.wrapping_mul(6))
                    .wrapping_add(p1.wrapping_mul(4));
                *x = v;
                (p4, p3, p2, p1) = (p3, p2, p1, v);
            }
        }
        _ => unreachable!(),
    }
}

/// Invert the LPC predictor in place. The recurrence is inherently serial,
/// but const-order specializations let the compiler keep the whole predictor
/// state in registers for the common orders. On x86-64 with AVX2, orders
/// 5..=12 go to [`restore_lpc_ahead`] where 32 bits hold every prediction
/// (16-bit audio, nearly always), and else to [`restore_lpc_avx2`].
///
/// `bps` is the subframe's sample size. A stream whose samples exceed it is
/// broken; what it decodes to is unspecified, as in other decoders.
fn restore_lpc(buf: &mut [i32], qlp: &[i32], shift: u32, bps: u32) {
    let _ = bps; // only the vector kernels need it
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if (5..=12).contains(&qlp.len())
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi2")
    {
        let sum_abs: u64 = qlp.iter().map(|&c| u64::from(c.unsigned_abs())).sum();
        // SAFETY: the CPU supports the features the kernels were compiled for.
        return unsafe {
            if sum_abs << (bps - 1) < 1 << 31 {
                restore_lpc_ahead(buf, qlp, shift)
            } else if qlp.len() <= 8 {
                restore_lpc_o8(buf, qlp, shift)
            } else {
                restore_lpc_avx2(buf, qlp, shift)
            }
        };
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("bmi2") {
        // SAFETY: the CPU supports the feature the kernels were compiled for.
        unsafe {
            match qlp.len() {
                2 => return restore_lpc_short::<2>(buf, qlp, shift),
                3 => return restore_lpc_short::<3>(buf, qlp, shift),
                4 => return restore_lpc_short::<4>(buf, qlp, shift),
                _ => {}
            }
        }
    }
    restore_lpc_scalar(buf, qlp, shift)
}

/// LPC restore for orders 2..=4 with the whole history in registers: four
/// samples a trip, so its members change roles in the source and not by moves,
/// and BMI2's shift, which takes its count from any register.
///
/// # Safety
/// BMI2 must be available; `ORDER` in `2..=4`, `qlp` that long and `buf` at
/// least.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "bmi2")]
unsafe fn restore_lpc_short<const ORDER: usize>(buf: &mut [i32], qlp: &[i32], shift: u32) {
    debug_assert!((2..=4).contains(&ORDER) && qlp.len() == ORDER && buf.len() >= ORDER);
    let c = |j: usize| qlp.get(j).map_or(0, |&v| i64::from(v));
    let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
    let (warm, rest) = buf.split_at_mut(ORDER);
    let h = |lag: usize| ORDER.checked_sub(lag).map_or(0, |i| i64::from(warm[i]));
    let (mut h3, mut h2, mut h1, mut h0) = (h(4), h(3), h(2), h(1));
    macro_rules! step {
        ($slot:expr, $h3:ident, $h2:ident, $h1:ident, $h0:ident) => {{
            let mut sum = c1 * $h1;
            if ORDER > 2 {
                sum += c2 * $h2;
            }
            if ORDER > 3 {
                sum += c3 * $h3;
            }
            // The newest sample last: the recurrence runs through it.
            sum += c0 * $h0;
            let x = $slot.wrapping_add((sum >> shift) as i32);
            *$slot = x;
            i64::from(x)
        }};
    }
    let mut chunks = rest.chunks_exact_mut(4);
    for q in &mut chunks {
        let [s0, s1, s2, s3] = q else { unreachable!() };
        let x0 = step!(s0, h3, h2, h1, h0);
        let x1 = step!(s1, h2, h1, h0, x0);
        let x2 = step!(s2, h1, h0, x0, x1);
        let x3 = step!(s3, h0, x0, x1, x2);
        (h3, h2, h1, h0) = (x0, x1, x2, x3);
    }
    for slot in chunks.into_remainder() {
        let x = step!(slot, h3, h2, h1, h0);
        (h3, h2, h1, h0) = (h2, h1, h0, x);
    }
}

/// LPC restore for orders 5..=12 in 32-bit arithmetic, the older taps ahead of
/// time.
///
/// The recurrence runs through the newest sample, so the four newest are
/// multiplied in general registers, the newest last. A sample's part in the
/// predictions five and more ahead has time: when it is four samples old it is
/// multiplied by all of those coefficients at once, into a vector of pending
/// sums whose lowest lane is the next prediction's. That is one multiply, one
/// add and one shift of the vector per sample, where collecting the older taps
/// per prediction takes two multiplies and a sum across the lanes.
///
/// # Safety
/// AVX2 and BMI2 must be available, `qlp.len()` in `5..=12` and no longer than
/// `buf`. (Where a prediction does not fit 32 bits the result wraps.)
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn restore_lpc_ahead(buf: &mut [i32], qlp: &[i32], shift: u32) {
    use core::arch::x86_64::*;
    let order = qlp.len();
    debug_assert!((5..=12).contains(&order) && buf.len() >= order);
    let c = |j: usize| qlp.get(j).copied().unwrap_or(0);
    let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
    // What the warm-up samples older than four add to the first predictions.
    let mut init = [0i32; 8];
    for (ahead, sum) in init.iter_mut().enumerate() {
        for lag in 5 + ahead..=order {
            *sum = sum.wrapping_add(c(lag - 1).wrapping_mul(buf[order + ahead - lag]));
        }
    }
    let (mut h3, mut h2, mut h1, mut h0) = (
        buf[order - 4],
        buf[order - 3],
        buf[order - 2],
        buf[order - 1],
    );
    // One sample. `oldest` is the one of lag 4: for the next prediction it is of
    // lag 5, the first coefficient in `older`.
    macro_rules! step {
        ($slot:expr, $oldest:ident, $h2:ident, $h1:ident, $h0:ident, $next:expr, $take:expr) => {{
            let sum = $take
                .wrapping_add(c3.wrapping_mul($oldest))
                .wrapping_add(c2.wrapping_mul($h2))
                .wrapping_add(c1.wrapping_mul($h1))
                .wrapping_add(c0.wrapping_mul($h0));
            let x = $slot.wrapping_add(sum >> shift);
            *$slot = x;
            $next;
            x
        }};
    }
    macro_rules! run {
        ($next:ident, $take:ident) => {
            let mut chunks = buf[order..].chunks_exact_mut(4);
            for q in &mut chunks {
                let [s0, s1, s2, s3] = q else { unreachable!() };
                let x0 = step!(s0, h3, h2, h1, h0, $next!(h3), $take!());
                let x1 = step!(s1, h2, h1, h0, x0, $next!(h2), $take!());
                let x2 = step!(s2, h1, h0, x0, x1, $next!(h1), $take!());
                let x3 = step!(s3, h0, x0, x1, x2, $next!(h0), $take!());
                (h3, h2, h1, h0) = (x0, x1, x2, x3);
            }
            for slot in chunks.into_remainder() {
                let x = step!(slot, h3, h2, h1, h0, $next!(h3), $take!());
                (h3, h2, h1, h0) = (h2, h1, h0, x);
            }
        };
    }
    if order <= 8 {
        let older = _mm_setr_epi32(c(4), c(5), c(6), c(7));
        let mut ahead = _mm_loadu_si128(init.as_ptr() as *const __m128i);
        macro_rules! take {
            () => {
                _mm_cvtsi128_si32(ahead)
            };
        }
        macro_rules! next {
            ($x:ident) => {
                ahead = _mm_add_epi32(
                    _mm_srli_si128::<4>(ahead),
                    _mm_mullo_epi32(_mm_set1_epi32($x), older),
                )
            };
        }
        run!(next, take);
    } else {
        let older = _mm256_setr_epi32(c(4), c(5), c(6), c(7), c(8), c(9), c(10), c(11));
        let down = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
        let zero = _mm256_setzero_si256();
        let mut ahead = _mm256_loadu_si256(init.as_ptr() as *const __m256i);
        macro_rules! take {
            () => {
                _mm_cvtsi128_si32(_mm256_castsi256_si128(ahead))
            };
        }
        macro_rules! next {
            ($x:ident) => {
                // The lane that was taken comes round to the top: cleared there.
                ahead = _mm256_add_epi32(
                    _mm256_permutevar8x32_epi32(_mm256_blend_epi32::<1>(ahead, zero), down),
                    _mm256_mullo_epi32(_mm256_set1_epi32($x), older),
                )
            };
        }
        run!(next, take);
    }
}

/// LPC restore for orders 5..=12 with the taps split by age.
///
/// The scalar loop issues `order` 64-bit multiplies per sample (one port),
/// and its newest-sample term is also the recurrence, so the loop sits at
/// both bounds at once. Here the four newest samples ride in general
/// registers (four scalar multiplies, the newest added last), and the taps
/// of lags 5..=12 run on a register-resident 8 x i32 window of older
/// samples: two `vpmuldq` (signed 32 x 32 -> 64, even and odd lanes) and a
/// horizontal add. The window takes in a sample four iterations after it
/// was produced, so the vector side has that long to finish and stays off
/// the recurrence; it is never re-read from `buf`, so there is no
/// store-to-load forwarding hazard. Coefficients past `order` are zero.
///
/// Exact: every product and the sum are exact in i64 (|qlp| < 2^15,
/// |sample| < 2^32, at most 12 taps), so the order of the adds cannot change
/// the result; `restore_lpc_matches_reference` checks it bit for bit.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn restore_lpc_avx2(buf: &mut [i32], qlp: &[i32], shift: u32) {
    use core::arch::x86_64::*;
    let order = qlp.len();
    debug_assert!((5..=12).contains(&order) && buf.len() >= order);
    let c = |j: usize| qlp.get(j).map_or(0i64, |&v| v as i64);
    let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
    // Window lane j holds the sample of lag 5 + j (lane 0 the most recent);
    // `vpmuldq` reads the low dword of each qword, so the even lanes'
    // coefficients sit in `ce` and the odd lanes' (after a 32-bit shift of
    // the window) in `co`.
    let ce = _mm256_set_epi64x(c(10), c(8), c(6), c(4));
    let co = _mm256_set_epi64x(c(11), c(9), c(7), c(5));
    let up = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    let mut init = [0i32; 8];
    for (j, w) in init.iter_mut().enumerate() {
        // lag 5 + j relative to the first restored sample `order`
        if let Some(k) = order.checked_sub(5 + j) {
            *w = buf[k];
        }
    }
    // SAFETY: `init` is 8 readable i32s.
    let mut win = unsafe { _mm256_loadu_si256(init.as_ptr() as *const __m256i) };
    let (mut h0, mut h1, mut h2, mut h3) = (
        buf[order - 1] as i64,
        buf[order - 2] as i64,
        buf[order - 3] as i64,
        buf[order - 4] as i64,
    );
    // One sample: the window's taps, the four newest in registers, and the
    // window advanced with the lag-4 sample `oldest`.
    macro_rules! step {
        ($slot:expr, $oldest:ident, $h2:ident, $h1:ident, $h0:ident) => {{
            let p = _mm256_add_epi64(
                _mm256_mul_epi32(win, ce),
                _mm256_mul_epi32(_mm256_srli_epi64::<32>(win), co),
            );
            let t = _mm_add_epi64(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            let old = _mm_cvtsi128_si64(_mm_add_epi64(t, _mm_unpackhi_epi64(t, t)));
            let sum = old + c3 * $oldest + c2 * $h2 + c1 * $h1 + c0 * $h0;
            let x = $slot.wrapping_add((sum >> shift) as i32);
            *$slot = x;
            win = _mm256_blend_epi32::<1>(
                _mm256_permutevar8x32_epi32(win, up),
                _mm256_set1_epi32($oldest as i32),
            );
            x as i64
        }};
    }
    // Four samples per trip, the history's roles rotated in the source: the
    // per-sample `(h3, h2, h1, h0) = (h2, h1, h0, x)` cost register moves
    // (two-operand `imul` destroys a source), as did loading the shift count
    // into `cl` (BMI2's `sarx` takes it from any register). The arithmetic
    // and the recurrence's dependency chain are unchanged.
    let mut chunks = buf[order..].chunks_exact_mut(4);
    for q in &mut chunks {
        let [s0, s1, s2, s3] = q else { unreachable!() };
        let x0 = step!(s0, h3, h2, h1, h0);
        let x1 = step!(s1, h2, h1, h0, x0);
        let x2 = step!(s2, h1, h0, x0, x1);
        let x3 = step!(s3, h0, x0, x1, x2);
        (h3, h2, h1, h0) = (x0, x1, x2, x3);
    }
    for slot in chunks.into_remainder() {
        let x = step!(slot, h3, h2, h1, h0);
        (h3, h2, h1, h0) = (h2, h1, h0, x);
    }
}

/// [`restore_lpc_avx2`] for orders 5..=8 -- level 5, `flac`'s default, and
/// below: lags 5..=8 are four taps, so the window is one 128-bit register
/// and its horizontal sum one shuffle and add, where the 256-bit window of
/// lags 5..=12 paid a cross-lane extract and a second add stage for taps
/// that are zero at these orders. Same exact i64 arithmetic, same unrolled
/// recurrence.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn restore_lpc_o8(buf: &mut [i32], qlp: &[i32], shift: u32) {
    use core::arch::x86_64::*;
    let order = qlp.len();
    debug_assert!((5..=8).contains(&order) && buf.len() >= order);
    let c = |j: usize| qlp.get(j).map_or(0i64, |&v| v as i64);
    let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
    // Lane j holds the sample of lag 5 + j: even lanes (lags 5, 7) multiply
    // in `ce`, odd lanes (lags 6, 8), after the 32-bit shift, in `co`.
    let ce = _mm_set_epi64x(c(6), c(4));
    let co = _mm_set_epi64x(c(7), c(5));
    let mut init = [0i32; 4];
    for (j, w) in init.iter_mut().enumerate() {
        if let Some(k) = order.checked_sub(5 + j) {
            *w = buf[k];
        }
    }
    // SAFETY: `init` is 4 readable i32s.
    let mut win = unsafe { _mm_loadu_si128(init.as_ptr() as *const __m128i) };
    let (mut h3, mut h2, mut h1, mut h0) = (
        buf[order - 4] as i64,
        buf[order - 3] as i64,
        buf[order - 2] as i64,
        buf[order - 1] as i64,
    );
    macro_rules! step {
        ($slot:expr, $oldest:ident, $h2:ident, $h1:ident, $h0:ident) => {{
            let p = _mm_add_epi64(
                _mm_mul_epi32(win, ce),
                _mm_mul_epi32(_mm_srli_epi64::<32>(win), co),
            );
            let old = _mm_cvtsi128_si64(_mm_add_epi64(p, _mm_unpackhi_epi64(p, p)));
            let sum = old + c3 * $oldest + c2 * $h2 + c1 * $h1 + c0 * $h0;
            let x = $slot.wrapping_add((sum >> shift) as i32);
            *$slot = x;
            // Lags age by one; the lag-4 sample enters lane 0.
            win = _mm_alignr_epi8::<12>(win, _mm_set1_epi32($oldest as i32));
            x as i64
        }};
    }
    let mut chunks = buf[order..].chunks_exact_mut(4);
    for q in &mut chunks {
        let [s0, s1, s2, s3] = q else { unreachable!() };
        let x0 = step!(s0, h3, h2, h1, h0);
        let x1 = step!(s1, h2, h1, h0, x0);
        let x2 = step!(s2, h1, h0, x0, x1);
        let x3 = step!(s3, h0, x0, x1, x2);
        (h3, h2, h1, h0) = (x0, x1, x2, x3);
    }
    for slot in chunks.into_remainder() {
        let x = step!(slot, h3, h2, h1, h0);
        (h3, h2, h1, h0) = (h2, h1, h0, x);
    }
}

/// The portable LPC restore (and the AVX2 kernel's fallback).
fn restore_lpc_scalar(buf: &mut [i32], qlp: &[i32], shift: u32) {
    #[inline(always)]
    fn run<const ORDER: usize>(buf: &mut [i32], qlp: &[i32], shift: u32) {
        let mut coeffs = [0i32; 32];
        coeffs[..ORDER].copy_from_slice(&qlp[..ORDER]);
        for i in ORDER..buf.len() {
            let mut sum = 0i64;
            for j in 0..ORDER {
                sum += coeffs[j] as i64 * buf[i - 1 - j] as i64;
            }
            buf[i] = buf[i].wrapping_add((sum >> shift) as i32);
        }
    }
    match qlp.len() {
        1 => run::<1>(buf, qlp, shift),
        2 => run::<2>(buf, qlp, shift),
        3 => run::<3>(buf, qlp, shift),
        4 => run::<4>(buf, qlp, shift),
        5 => run::<5>(buf, qlp, shift),
        6 => run::<6>(buf, qlp, shift),
        7 => run::<7>(buf, qlp, shift),
        8 => run::<8>(buf, qlp, shift),
        9 => run::<9>(buf, qlp, shift),
        10 => run::<10>(buf, qlp, shift),
        11 => run::<11>(buf, qlp, shift),
        12 => run::<12>(buf, qlp, shift),
        order => {
            for i in order..buf.len() {
                let mut sum = 0i64;
                for (j, &c) in qlp.iter().enumerate() {
                    sum += c as i64 * buf[i - 1 - j] as i64;
                }
                buf[i] = buf[i].wrapping_add((sum >> shift) as i32);
            }
        }
    }
}

/// Decode a complete FLAC stream to `(StreamInfo, planar samples)`.
///
/// When STREAMINFO states a non-zero `total_samples`, decoding stops with
/// [`DecodeError::Inconsistent`] as soon as the frames hold more samples per
/// channel than that. A stream that does not state a total (zero) is not
/// bounded by this function, and a stream may legitimately claim a large
/// total; for untrusted input use [`decode_with_limit`], because silence
/// compresses to well under a byte per thousand samples.
pub fn decode(data: &[u8]) -> Result<(StreamInfo, Vec<Vec<i32>>), DecodeError> {
    decode_with_limit(data, u64::MAX)
}

/// Like [`decode`], but fails with [`DecodeError::Inconsistent`] once the
/// decoded output would exceed `max_samples` samples per channel (the
/// stream's own `total_samples`, if it states one and it is smaller, applies
/// as well). The check runs after each frame, so the output can exceed the
/// limit by at most one block (65,535 samples per channel).
pub fn decode_with_limit(
    data: &[u8],
    max_samples: u64,
) -> Result<(StreamInfo, Vec<Vec<i32>>), DecodeError> {
    let mut dec = Decoder::new(data)?;
    let info = dec.streaminfo().clone();
    let limit = match info.total_samples {
        0 => max_samples,
        total => total.min(max_samples),
    };
    // The header's count is only a claim, and one flipped bit can make it 2^36.
    // Reserve no more than a bit of input per sample accounts for: beyond that
    // (near-silence) the vectors grow as the samples turn up.
    let expected = info.total_samples.min(limit).min(8 * data.len() as u64);
    let mut out: Vec<Vec<i32>> = (0..info.channels)
        .map(|_| Vec::with_capacity(expected as usize))
        .collect();
    while dec.next_frame(&mut out)?.is_some() {
        if out.first().map_or(0, |c| c.len() as u64) > limit {
            return Err(DecodeError::Inconsistent(
                "more samples than STREAMINFO total or the caller's limit",
            ));
        }
    }
    Ok((info, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::Encoder;

    fn test_signal(n: usize) -> (Vec<i32>, Vec<i32>) {
        let mut x = 7u64;
        let l: Vec<i32> = (0..n)
            .map(|i| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((i as f64 * 0.11).sin() * 9000.0) as i32 + ((x >> 40) & 0x3F) as i32 - 32
            })
            .collect();
        let r: Vec<i32> = l.iter().map(|&v| v - (v >> 3)).collect();
        (l, r)
    }

    #[test]
    fn own_encode_decodes_exactly() {
        let (l, r) = test_signal(30_000);
        let mut enc = Encoder::new(44100, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let stream = enc.finish();

        let (info, chans) = decode(&stream).unwrap();
        assert_eq!(info.sample_rate, 44100);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.total_samples, 30_000);
        assert_eq!(chans[0], l);
        assert_eq!(chans[1], r);
    }

    #[test]
    fn matches_claxon_on_own_stream() {
        let (l, r) = test_signal(20_000);
        let mut enc = Encoder::new(48000, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let stream = enc.finish();

        let (_, ours) = decode(&stream).unwrap();

        let mut reader = claxon::FlacReader::new(std::io::Cursor::new(&stream)).unwrap();
        let ch = reader.streaminfo().channels as usize;
        let mut theirs = vec![Vec::new(); ch];
        let mut c = 0;
        for s in reader.samples() {
            theirs[c].push(s.unwrap());
            c = (c + 1) % ch;
        }
        assert_eq!(ours, theirs);
    }

    /// The original fixed restore (every sample reloaded from `buf`): the
    /// oracle for the register-carried loops.
    fn restore_fixed_ref(buf: &mut [i32], order: usize) {
        for i in order..buf.len() {
            let p = |k: usize| buf[i - k];
            let pred = match order {
                0 => 0,
                1 => p(1),
                2 => p(1).wrapping_mul(2).wrapping_sub(p(2)),
                3 => p(1)
                    .wrapping_mul(3)
                    .wrapping_sub(p(2).wrapping_mul(3))
                    .wrapping_add(p(3)),
                _ => p(1)
                    .wrapping_mul(4)
                    .wrapping_sub(p(2).wrapping_mul(6))
                    .wrapping_add(p(3).wrapping_mul(4))
                    .wrapping_sub(p(4)),
            };
            buf[i] = buf[i].wrapping_add(pred);
        }
    }

    /// Orders 0..=4, lengths from exactly `order` up, small and wrapping
    /// (full-range) values: the register-carried restore matches the oracle.
    #[test]
    fn restore_fixed_matches_reference() {
        let mut x = 0xDEAD_BEEF_0BAD_F00Du64;
        let mut rnd = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 32) as u32
        };
        for order in 0..=4usize {
            for trial in 0..40 {
                let n = order + (rnd() % 200) as usize;
                let buf: Vec<i32> = (0..n)
                    .map(|_| {
                        if trial % 3 == 0 {
                            rnd() as i32
                        } else {
                            rnd() as i32 >> 16
                        }
                    })
                    .collect();
                let (mut a, mut b) = (buf.clone(), buf);
                restore_fixed(&mut a, order);
                restore_fixed_ref(&mut b, order);
                assert_eq!(a, b, "order={order} trial={trial}");
            }
        }
    }

    /// The original stereo reconstruction (mid/side through `i64`): the
    /// oracle for the 32-bit `decorrelate`.
    fn decorrelate_ref(ch_assign: u32, a: &mut [i32], b: &mut [i32]) {
        for i in 0..a.len() {
            match ch_assign {
                8 => b[i] = a[i].wrapping_sub(b[i]),
                9 => a[i] = a[i].wrapping_add(b[i]),
                10 => {
                    let mid = ((a[i] as i64) << 1) | ((b[i] as i64) & 1);
                    let side = b[i] as i64;
                    a[i] = ((mid + side) >> 1) as i32;
                    b[i] = ((mid - side) >> 1) as i32;
                }
                _ => {}
            }
        }
    }

    /// Every assignment over random, extreme (i32::MIN / MAX / -1 / 0) and
    /// small values: identical to the `i64` oracle.
    #[test]
    fn decorrelate_matches_reference() {
        let mut x = 0x5555_AAAA_1234_5678u64;
        let mut rnd = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 32) as u32
        };
        let edge = [
            i32::MIN,
            i32::MIN + 1,
            -2,
            -1,
            0,
            1,
            2,
            i32::MAX - 1,
            i32::MAX,
        ];
        for ch_assign in [0u32, 1, 8, 9, 10] {
            let mut a: Vec<i32> = Vec::new();
            let mut b: Vec<i32> = Vec::new();
            for &p in &edge {
                for &q in &edge {
                    a.push(p);
                    b.push(q);
                }
            }
            for i in 0..5000 {
                let (p, q) = (rnd() as i32, rnd() as i32);
                let sh = if i % 2 == 0 { 0 } else { 15 };
                a.push(p >> sh);
                b.push(q >> sh);
            }
            let (mut a1, mut b1) = (a.clone(), b.clone());
            decorrelate(ch_assign, &mut a1, &mut b1);
            decorrelate_ref(ch_assign, &mut a, &mut b);
            assert_eq!((a1, b1), (a, b), "ch_assign={ch_assign}");
        }
    }

    /// `next_frame_interleaved` (i32 / f32 / i16) equals the planar
    /// `next_frame` output interleaved and converted by hand, frame by frame,
    /// for mono, stereo (the encoder picks every assignment over this
    /// signal) and 6 channels, 16- and 8-bit; i16 refuses a 24-bit stream.
    #[test]
    fn interleaved_matches_planar() {
        // Under Miri (~1000x slower) a 9_000-frame signal (two full blocks and a tail) is enough.
        let (l, r) = test_signal(if cfg!(miri) { 9_000 } else { 40_000 });
        let streams: Vec<(Vec<u8>, u32)> = [1usize, 2, 6]
            .iter()
            .flat_map(|&ch| [16u32, 8].into_iter().map(move |bps| (ch, bps)))
            .map(|(ch, bps)| {
                let shift = 16 - bps;
                let chans: Vec<Vec<i32>> = (0..ch)
                    .map(|c| {
                        let src = if c % 2 == 0 { &l } else { &r };
                        src.iter().map(|&v| (v >> shift) + c as i32).collect()
                    })
                    .collect();
                let refs: Vec<&[i32]> = chans.iter().map(|c| c.as_slice()).collect();
                let mut enc = Encoder::new(44100, ch as u32, bps).unwrap();
                enc.push_planar(&refs).unwrap();
                (enc.finish(), bps)
            })
            .collect();
        for (stream, bps) in &streams {
            let mut planar = Decoder::new(stream).unwrap();
            let mut di = Decoder::new(stream).unwrap();
            let mut df = Decoder::new(stream).unwrap();
            let mut ds = Decoder::new(stream).unwrap();
            let nch = planar.streaminfo().channels as usize;
            let inv = 1.0 / (1u64 << (bps - 1)) as f32;
            let (mut oi, mut of, mut os) = (Vec::new(), Vec::new(), Vec::new());
            loop {
                let mut chans = vec![Vec::new(); nch];
                let n = planar.next_frame(&mut chans).unwrap();
                oi.clear();
                of.clear();
                os.clear();
                assert_eq!(di.next_frame_interleaved::<i32>(&mut oi).unwrap(), n);
                assert_eq!(df.next_frame_interleaved::<f32>(&mut of).unwrap(), n);
                assert_eq!(ds.next_frame_interleaved::<i16>(&mut os).unwrap(), n);
                let Some(n) = n else { break };
                for i in 0..n {
                    for c in 0..nch {
                        let v = chans[c][i];
                        assert_eq!(oi[i * nch + c], v);
                        assert_eq!(of[i * nch + c].to_bits(), (v as f32 * inv).to_bits());
                        assert_eq!(os[i * nch + c], (v << (16 - bps)) as i16);
                    }
                }
            }
        }
        // i16 refuses wider streams without consuming a frame.
        let mut enc = Encoder::new(48000, 1, 24).unwrap();
        enc.push_planar(&[&l[..1000]]).unwrap();
        let stream = enc.finish();
        let mut d = Decoder::new(&stream).unwrap();
        let mut o16: Vec<i16> = Vec::new();
        assert!(d.next_frame_interleaved::<i16>(&mut o16).is_err());
        let mut o32: Vec<i32> = Vec::new();
        assert_eq!(
            d.next_frame_interleaved::<i32>(&mut o32).unwrap(),
            Some(1000)
        );
        assert_eq!(o32, l[..1000]);
    }

    /// A `FrameDecoder` fed the frames one at a time (cut by the byte
    /// counts it reports, from a STREAMINFO parsed with `StreamInfo::parse`)
    /// produces exactly what `Decoder` does over the whole stream, planar
    /// and interleaved, and rejects a corrupted frame.
    #[test]
    fn frame_decoder_matches_stream_decoder() {
        let (l, r) = test_signal(25_000);
        let mut enc = Encoder::new(44100, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let stream = enc.finish();
        let mut whole = Decoder::new(&stream).unwrap();
        let mut want: Vec<i32> = Vec::new();
        while whole.next_frame_interleaved(&mut want).unwrap().is_some() {}
        // STREAMINFO body sits after "fLaC" + the 4-byte block header.
        let info = StreamInfo::parse(&stream[8..]).unwrap();
        let first = Decoder::new(&stream).unwrap().pos;
        let mut fd = FrameDecoder::new(info.clone()).unwrap();
        let mut planar = vec![Vec::new(); 2];
        let mut got: Vec<i32> = Vec::new();
        let mut at = first;
        while at < stream.len() {
            let (bs, used) = fd
                .decode_frame_interleaved(&stream[at..], &mut got)
                .unwrap();
            let mut fd2 = FrameDecoder::new(info.clone()).unwrap();
            let (bs2, used2) = fd2
                .decode_frame(&stream[at..at + used], &mut planar)
                .unwrap();
            assert_eq!((bs, used), (bs2, used2));
            at += used;
        }
        assert_eq!(got, want);
        assert_eq!(planar, [l, r]);
        let mut bad = stream[first..].to_vec();
        bad[40] ^= 0x10;
        assert!(fd.decode_frame_interleaved(&bad, &mut got).is_err());
        assert!(StreamInfo::parse(&stream[8..20]).is_err());
    }

    /// The textbook LPC restore (every tap reloaded): the oracle for the
    /// const-order loops and the AVX2 kernel.
    fn restore_lpc_ref(buf: &mut [i32], qlp: &[i32], shift: u32) {
        for i in qlp.len()..buf.len() {
            let mut sum = 0i64;
            for (j, &c) in qlp.iter().enumerate() {
                sum += c as i64 * buf[i - 1 - j] as i64;
            }
            buf[i] = buf[i].wrapping_add((sum >> shift) as i32);
        }
    }

    /// Every order 1..=32, every shift, lengths from exactly `order` up,
    /// extreme coefficients (+-2^14) and full-range (wrapping) samples: the
    /// dispatching restore (AVX2 for 5..=12 where the CPU has it) and the
    /// scalar loops both match the oracle exactly.
    /// The 32-bit kernel gives back samples of every size it is used for, from
    /// residuals made in 64 bits.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn restore_lpc_ahead_inverts_prediction() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("bmi2")
        {
            return;
        }
        let mut x = 0x0123_4567_89AB_CDEFu64;
        let mut rnd = move |m: i64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 24) as i64).rem_euclid(2 * m + 1) - m
        };
        for order in 5..=12usize {
            for bps in [8u32, 16, 17] {
                let top = (1i64 << (bps - 1)) - 1;
                // Coefficients up to the largest sum the dispatch lets through.
                let most = ((1i64 << 31) >> (bps - 1)) - 1;
                for shift in [0u32, 5, 10, 15] {
                    let qlp: Vec<i32> = (0..order)
                        .map(|_| rnd((most / order as i64).min(16383)) as i32)
                        .collect();
                    let n = order + rnd(150).unsigned_abs() as usize;
                    let want: Vec<i32> = (0..n)
                        .map(|i| if i % 7 == 2 { -top - 1 } else { rnd(top) } as i32)
                        .collect();
                    let mut got = want.clone();
                    for i in order..n {
                        let sum: i64 = (0..order)
                            .map(|j| qlp[j] as i64 * want[i - 1 - j] as i64)
                            .sum();
                        got[i] = want[i].wrapping_sub((sum >> shift) as i32);
                    }
                    let mut dispatched = got.clone();
                    unsafe { restore_lpc_ahead(&mut got, &qlp, shift) };
                    assert_eq!(got, want, "order={order} bps={bps} shift={shift}");
                    restore_lpc(&mut dispatched, &qlp, shift, bps);
                    assert_eq!(dispatched, want, "order={order} bps={bps} shift={shift}");
                }
            }
        }
    }

    #[test]
    fn restore_lpc_matches_reference() {
        let mut x = 0x0123_4567_89AB_CDEFu64;
        let mut rnd = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 32) as u32
        };
        for order in 1..=32usize {
            for shift in 0..16u32 {
                let extreme = shift % 5 == 0;
                let qlp: Vec<i32> = (0..order)
                    .map(|_| {
                        if extreme {
                            [-16384, 16383][(rnd() & 1) as usize]
                        } else {
                            rnd() as i32 >> 18
                        }
                    })
                    .collect();
                let n = order + (rnd() % 300) as usize;
                let buf: Vec<i32> = (0..n)
                    .map(|_| {
                        if extreme {
                            rnd() as i32
                        } else {
                            rnd() as i32 >> 15
                        }
                    })
                    .collect();
                let mut want = buf.clone();
                restore_lpc_ref(&mut want, &qlp, shift);
                let mut a = buf.clone();
                restore_lpc(&mut a, &qlp, shift, 32);
                assert_eq!(a, want, "dispatch order={order} shift={shift}");
                let mut b = buf;
                restore_lpc_scalar(&mut b, &qlp, shift);
                assert_eq!(b, want, "scalar order={order} shift={shift}");
            }
        }
    }

    /// A header that claims 2^36 - 1 samples must not make [`decode`] reserve
    /// for them (it aborted the process).
    #[test]
    fn sample_count_is_only_a_claim() {
        let (l, r) = test_signal(5000);
        let mut enc = crate::Encoder::new(44100, 2, 16).unwrap();
        enc.push_planar(&[&l, &r]).unwrap();
        let mut stream = enc.finish();
        // The count's 36 bits end at byte 18 of STREAMINFO, which starts at 8.
        stream[8 + 13] |= 0x0f;
        stream[8 + 14..8 + 18].fill(0xff);
        let (info, out) = decode(&stream).unwrap();
        assert_eq!(info.total_samples, (1 << 36) - 1);
        assert_eq!(out, [l, r]);
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode(b"not a flac stream at all").is_err());
        assert!(decode(b"fLaC").is_err());
    }
}

/// 32-bit stereo with a 33-bit side channel, on hand-built frames: side
/// values out to ±(2^32 − 1), every stereo assignment, and the side coded
/// as CONSTANT, VERBATIM, wasted-bits VERBATIM, FIXED and LPC.
#[cfg(test)]
mod wide_side_tests {
    use super::*;
    use crate::bitio::BitWriter;

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Constant,
        Verbatim,
        Wasted,
        Fixed2,
        Lpc2,
    }

    /// One subframe of `v` at `bps` bits. Residuals go out as one escaped
    /// partition of 31-bit raw values (the widest an escape can declare).
    fn subframe(bw: &mut BitWriter, kind: Kind, v: &[i64], bps: u32) {
        let residual = |bw: &mut BitWriter, res: &[i64]| {
            bw.write_bits(1, 2); // Rice2
            bw.write_bits(0, 4); // partition order 0
            bw.write_bits(31, 5); // escape
            bw.write_bits(31, 5); // raw width (the field's maximum)
            for &r in res {
                assert!(
                    (-(1 << 30)..1 << 30).contains(&r),
                    "residual {r} must fit 31 bits"
                );
                bw.write_bits(r as u64, 31);
            }
        };
        bw.write_bits(0, 1);
        match kind {
            Kind::Constant => {
                assert!(v.iter().all(|&x| x == v[0]));
                bw.write_bits(0b000000, 6);
                bw.write_bits(0, 1);
                bw.write_bits(v[0] as u64, bps);
            }
            Kind::Verbatim => {
                bw.write_bits(0b000001, 6);
                bw.write_bits(0, 1);
                for &x in v {
                    bw.write_bits(x as u64, bps);
                }
            }
            Kind::Wasted => {
                assert!(v.iter().all(|&x| x & 1 == 0));
                bw.write_bits(0b000001, 6);
                bw.write_bits(1, 1); // wasted bits follow, unary k-1 = 0
                bw.write_bits(1, 1);
                for &x in v {
                    bw.write_bits((x >> 1) as u64, bps - 1);
                }
            }
            Kind::Fixed2 => {
                bw.write_bits(0b001010, 6);
                bw.write_bits(0, 1);
                bw.write_bits(v[0] as u64, bps);
                bw.write_bits(v[1] as u64, bps);
                let res: Vec<i64> = (2..v.len())
                    .map(|i| v[i] - (2 * v[i - 1] - v[i - 2]))
                    .collect();
                residual(bw, &res);
            }
            Kind::Lpc2 => {
                let (q, shift) = ([27i64, -12], 4u32);
                bw.write_bits(0b100001, 6); // LPC order 2
                bw.write_bits(0, 1);
                bw.write_bits(v[0] as u64, bps);
                bw.write_bits(v[1] as u64, bps);
                bw.write_bits(15 - 1, 4); // precision 15
                bw.write_bits(shift as u64, 5);
                for c in q {
                    bw.write_bits(c as u64, 15);
                }
                let res: Vec<i64> = (2..v.len())
                    .map(|i| v[i] - ((q[0] * v[i - 1] + q[1] * v[i - 2]) >> shift))
                    .collect();
                residual(bw, &res);
            }
        }
    }

    /// A whole 32-bit stereo frame: header, two subframes, CRCs.
    fn frame(ch_assign: u32, bs: usize, subs: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.write_bits(0x3FFE, 14);
        bw.write_bits(0, 2); // reserved, fixed blocking
        bw.write_bits(7, 4); // explicit 16-bit block size
        bw.write_bits(0, 4); // rate from STREAMINFO
        bw.write_bits(ch_assign as u64, 4);
        bw.write_bits(7, 3); // 32 bits per sample
        bw.write_bits(0, 1);
        bw.write_bits(0, 8); // frame number 0
        bw.write_bits(bs as u64 - 1, 16);
        let c = crc8(bw.bytes());
        bw.write_bits(c as u64, 8);
        subs(&mut bw);
        bw.align_to_byte();
        let c = crc16(bw.bytes());
        bw.write_bits(c as u64, 16);
        bw.into_bytes()
    }

    #[test]
    fn decodes_33_bit_side_channels() {
        const BS: usize = 16;
        const MAX: i64 = i32::MAX as i64;
        const MIN: i64 = i32::MIN as i64;
        type Gen = fn(i64) -> (i64, i64);
        let signals: [(&str, Gen, &[Kind]); 4] = [
            // side = 2^32 - 1 - 12i: the largest 33-bit side there is
            (
                "max side",
                |i| (MAX - 7 * i, MIN + 5 * i),
                &[Kind::Verbatim, Kind::Fixed2, Kind::Lpc2],
            ),
            // side = -(2^32 - 1) + 12i
            (
                "min side",
                |i| (MIN + 3 * i, MAX - 9 * i),
                &[Kind::Verbatim, Kind::Fixed2, Kind::Lpc2],
            ),
            (
                "const side",
                |i| (MAX - i, MIN + 16 - i),
                &[Kind::Constant, Kind::Verbatim],
            ),
            (
                "even side",
                |i| (MAX - 2 * i, MIN + 1 + 4 * i),
                &[Kind::Wasted, Kind::Fixed2],
            ),
        ];
        let info = StreamInfo {
            channels: 2,
            bits_per_sample: 32,
            ..StreamInfo::default()
        };
        let mut dec = FrameDecoder::new(info).unwrap();
        for (name, gen, kinds) in signals {
            let (l, r): (Vec<i64>, Vec<i64>) = (0..BS as i64).map(gen).unzip();
            let side: Vec<i64> = l.iter().zip(&r).map(|(a, b)| a - b).collect();
            let mid: Vec<i64> = l.iter().zip(&r).map(|(a, b)| (a + b) >> 1).collect();
            assert!(side.iter().any(|&s| i32::try_from(s).is_err()), "{name}");
            let want = [
                l.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                r.iter().map(|&v| v as i32).collect::<Vec<_>>(),
            ];
            let want_il: Vec<i32> = (0..BS).flat_map(|i| [want[0][i], want[1][i]]).collect();
            for &kind in kinds {
                for (ch_assign, first, second) in
                    [(8, &l, &side), (9, &side, &r), (10, &mid, &side)]
                {
                    let bytes = frame(ch_assign, BS, |bw| {
                        let (k0, b0) = if ch_assign == 9 {
                            (kind, 33)
                        } else {
                            (Kind::Verbatim, 32)
                        };
                        let (k1, b1) = if ch_assign == 9 {
                            (Kind::Verbatim, 32)
                        } else {
                            (kind, 33)
                        };
                        subframe(bw, k0, first, b0);
                        subframe(bw, k1, second, b1);
                    });
                    let what = format!("{name}, {kind:?} side, assignment {ch_assign}");
                    let mut out = vec![Vec::new(), Vec::new()];
                    let (bs, used) = dec.decode_frame(&bytes, &mut out).expect(&what);
                    assert_eq!((bs, used), (BS, bytes.len()), "{what}");
                    assert_eq!(out, want, "{what}");
                    let mut il: Vec<i32> = Vec::new();
                    dec.decode_frame_interleaved(&bytes, &mut il).expect(&what);
                    assert_eq!(il, want_il, "{what} (interleaved)");
                }
            }
        }
    }
}
