#![cfg_attr(not(feature = "std"), no_std)]
//! # rusty_flac — pure-Rust FLAC codec
//!
//! A self-contained FLAC **encoder + decoder**: no FFI, no required dependencies.
//!
//! - [`Encoder`]: feed planar or interleaved `i32` samples (8/16/24/32-bit, up
//!   to 8 channels), get a complete spec-valid FLAC stream with STREAMINFO MD5
//!   — or stream it frame by frame ([`Encoder::take_frames`]) in constant
//!   memory, with the final [`StreamInfo`] at the end.
//! - [`Decoder`]: streaming per-frame decode of a FLAC stream to planar `i32`,
//!   with CRC verification; [`decode`] is the whole-stream convenience.
//!
//! Lossless is the invariant: `decode(encode(x)) == x` exactly, and every
//! stream interoperates with libFLAC/ffmpeg in both directions.
//!
//! ## `no_std`
//!
//! The crate is `no_std` + `alloc` with `default-features = false` plus the
//! `libm` feature (pure-Rust math for the window design, LPC quantisation and
//! the Rice estimate). The `std` feature adds per-thread scratch reuse and
//! runtime AVX2 detection; the output bytes do not depend on it — only on
//! whether `libm` is in use. The `RUSTY_FLAC_TIMING` stage print needs the
//! `profile` feature.

extern crate alloc;
#[cfg(test)]
extern crate std;

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
compile_error!(
    "rusty_flac without `std` needs the `libm` feature for its floating-point math: \
     `rusty_flac = { version = \"0.1\", default-features = false, features = [\"libm\"] }`"
);

mod bitio;
mod crc;
mod decode;
mod encode;
mod math;
mod md5;
mod prof;
mod window_table;

pub use decode::{
    decode, decode_verified, decode_with_limit, DecodeError, Decoder, FrameDecoder, Sample,
    StreamInfo,
};
pub use encode::{EncodeError, EncodeStats, EncodedFrame, Encoder};

/// Decode stage profiler (the `profile` feature; measurement only).
#[cfg(feature = "profile")]
#[doc(hidden)]
pub mod profile {
    pub use crate::prof::{reset, snapshot, CTR_NAMES, STAGE_NAMES};
}
