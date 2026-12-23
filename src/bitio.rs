//! MSB-first bit I/O — the order FLAC packs bits.
//!
//! The writer keeps a 64-bit accumulator and drains whole bytes, so a
//! `write_bits(v, n)` costs O(bytes emitted), not O(n) single-bit steps.
//! The reader mirrors it: a 64-bit window refilled 4 bytes at a time.

use alloc::vec::Vec;

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    /// Bits currently held in the low end of `acc` (kept < 8 between calls).
    nbits: u32,
}

impl BitWriter {
    /// Values the vector Rice writer makes room for at a time.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    const RICE_CHUNK: usize = 256;

    /// Capacity a frame's writer should have beyond the frame, so that the room
    /// [`Self::write_rice_run`] asks for ahead never makes it grow.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    pub const SLACK: usize = 7 * Self::RICE_CHUNK + 8;
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    pub const SLACK: usize = 0;

    #[cfg(test)]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    pub fn with_capacity(bytes: usize) -> Self {
        BitWriter {
            buf: Vec::with_capacity(bytes),
            acc: 0,
            nbits: 0,
        }
    }

    /// Reset to empty while keeping the allocated buffer, so one writer can be
    /// reused across many frames without reallocating per frame.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.nbits = 0;
    }

    /// Write the low `n` bits of `val`, most-significant bit first. `n <= 56`.
    #[inline]
    pub fn write_bits(&mut self, val: u64, n: u32) {
        debug_assert!(n <= 56);
        let masked = if n >= 64 {
            val
        } else {
            val & ((1u64 << n) - 1)
        };
        self.acc = (self.acc << n) | masked;
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.buf.push((self.acc >> self.nbits) as u8);
        }
    }

    /// Rice-code a run of residuals with one parameter `k` (one partition):
    /// per value the unary quotient, the stop bit and the low `k` bits.
    ///
    /// The accumulator lives in locals for the whole run and drains 32 bits
    /// at a time. Writing each codeword through its own write call stored
    /// the accumulator back and pushed its whole bytes one at a time -- a
    /// `Vec` push, with its capacity check, per byte of every codeword. A
    /// codeword longer than 32 bits (a large escape quotient) leaves the
    /// fast loop for the general path.
    #[inline]
    pub fn write_rice_run(&mut self, res: &[i32], k: u32) {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("bmi2") {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU supports the features the twin was compiled for.
                for res in res.chunks(Self::RICE_CHUNK) {
                    unsafe { self.write_rice_run_avx2(res, k) };
                }
                return;
            }
            // SAFETY: the CPU supports the feature the twin was compiled for.
            return unsafe { self.write_rice_run_bmi2(res, k) };
        }
        self.write_rice_run_body(res, k)
    }

    /// [`BitWriter::write_rice_run`] compiled for BMI2: the per-codeword
    /// `acc << total` and `u >> k` become flag-free `shlx`/`shrx` instead of
    /// a move through `cl` each. Same body, same output.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "bmi1,bmi2")]
    unsafe fn write_rice_run_bmi2(&mut self, res: &[i32], k: u32) {
        self.write_rice_run_body(res, k)
    }

    /// [`BitWriter::write_rice_run`], eight values at a time: their codewords and
    /// lengths are computed side by side, neighbours are joined inside the vector
    /// into words of two and then four codewords, and each word is written with
    /// one store. A step whose words come out too long goes the scalar way.
    ///
    /// # Safety
    /// AVX2 and BMI2 must be available.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn write_rice_run_avx2(&mut self, res: &[i32], k: u32) {
        use core::arch::x86_64::*;
        debug_assert!(k <= 30 && self.nbits < 8);
        /// Longest word that fits the accumulator with up to 7 bits pending.
        const MAX_WORD: u64 = 56;
        let mask = _mm256_set1_epi32(((1u32 << k) - 1) as i32);
        let stop = _mm256_set1_epi32(1 << k);
        let fixed = _mm256_set1_epi32(k as i32 + 1);
        let long = _mm256_set1_epi32(!63);
        let shift = _mm_cvtsi32_si128(k as i32);
        let low = _mm256_set1_epi64x(0xffff_ffff);
        let mut steps = res.chunks_exact(8);
        // A step writes at most eight words' worth of 56 bits, and every store
        // is eight bytes wide: room for all of them at once.
        self.buf.reserve(res.len() * 7 + 8);
        let (mut acc, mut nbits) = (self.acc, u64::from(self.nbits));
        let mut at = self.buf.as_mut_ptr().add(self.buf.len());
        macro_rules! put {
            ($word:expr, $len:expr) => {{
                let len: u64 = $len;
                acc = (acc << len) | $word;
                nbits += len;
                // SAFETY: inside the reservation, see there.
                (at as *mut [u8; 8]).write((acc << (64 - nbits)).to_be_bytes());
                at = at.add((nbits >> 3) as usize);
                nbits &= 7;
            }};
        }
        for step in &mut steps {
            let v = _mm256_loadu_si256(step.as_ptr() as *const __m256i);
            let u = _mm256_xor_si256(_mm256_add_epi32(v, v), _mm256_srai_epi32::<31>(v));
            let q = _mm256_srl_epi32(u, shift);
            if _mm256_testz_si256(q, long) != 0 {
                let code = _mm256_or_si256(_mm256_and_si256(u, mask), stop);
                let len = _mm256_add_epi32(q, fixed);
                // Two codewords to a 64-bit lane, the earlier one above.
                let len2 = _mm256_srli_epi64::<32>(len);
                let pair = _mm256_or_si256(
                    _mm256_sllv_epi64(_mm256_and_si256(code, low), len2),
                    _mm256_srli_epi64::<32>(code),
                );
                let pair_len = _mm256_and_si256(_mm256_add_epi32(len, len2), low);
                // Two such lanes to the lower one.
                let len4 = _mm256_unpackhi_epi64(pair_len, pair_len);
                let quad = _mm256_or_si256(
                    _mm256_sllv_epi64(pair, len4),
                    _mm256_unpackhi_epi64(pair, pair),
                );
                let quad_len = _mm256_add_epi64(pair_len, len4);
                let first = |v| _mm_cvtsi128_si64(_mm256_castsi256_si128(v)) as u64;
                let second = |v| _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(v)) as u64;
                let (a, b) = (first(quad_len), second(quad_len));
                if a <= MAX_WORD && b <= MAX_WORD {
                    put!(first(quad), a);
                    put!(second(quad), b);
                    continue;
                }
                let pairs = [
                    first(pair),
                    _mm_extract_epi64::<1>(_mm256_castsi256_si128(pair)) as u64,
                    second(pair),
                    _mm_extract_epi64::<1>(_mm256_extracti128_si256::<1>(pair)) as u64,
                ];
                let lens = [
                    first(pair_len),
                    _mm_extract_epi64::<1>(_mm256_castsi256_si128(pair_len)) as u64,
                    second(pair_len),
                    _mm_extract_epi64::<1>(_mm256_extracti128_si256::<1>(pair_len)) as u64,
                ];
                if lens.iter().all(|&l| l <= MAX_WORD) {
                    for (w, l) in pairs.into_iter().zip(lens) {
                        put!(w, l);
                    }
                    continue;
                }
            }
            // SAFETY: `at` is within the buffer's capacity and everything below
            // it has been written.
            self.buf.set_len(at.offset_from(self.buf.as_ptr()) as usize);
            (self.acc, self.nbits) = (acc, nbits as u32);
            self.write_rice_run_body(step, k);
            (acc, nbits) = (self.acc, u64::from(self.nbits));
            self.buf.reserve(res.len() * 7 + 8);
            at = self.buf.as_mut_ptr().add(self.buf.len());
        }
        // SAFETY: as above.
        self.buf.set_len(at.offset_from(self.buf.as_ptr()) as usize);
        (self.acc, self.nbits) = (acc, nbits as u32);
        self.write_rice_run_body(steps.remainder(), k);
    }

    #[inline(always)]
    fn write_rice_run_body(&mut self, res: &[i32], k: u32) {
        debug_assert!(k <= 30 && self.nbits < 8);
        let mask = (1u32 << k) - 1;
        let stop = 1u64 << k;
        let mut acc = self.acc;
        let mut nbits = self.nbits;
        for &v in res {
            let u = ((v << 1) ^ (v >> 31)) as u32;
            let q = u >> k;
            let total = q + 1 + k;
            if total <= 32 {
                // nbits < 32 before, so at most 63 pending bits: the 32 just
                // above the newest `nbits` are the oldest, and they drain.
                acc = (acc << total) | stop | (u & mask) as u64;
                nbits += total;
                if nbits >= 32 {
                    nbits -= 32;
                    self.buf
                        .extend_from_slice(&((acc >> nbits) as u32).to_be_bytes());
                }
            } else {
                self.acc = acc;
                self.nbits = nbits;
                self.drain();
                if total <= 56 {
                    self.write_bits(stop | (u & mask) as u64, total);
                } else {
                    self.write_zeros(q);
                    self.write_bits(1, 1);
                    if k > 0 {
                        self.write_bits((u & mask) as u64, k);
                    }
                }
                acc = self.acc;
                nbits = self.nbits;
            }
        }
        self.acc = acc;
        self.nbits = nbits;
        self.drain();
    }

    /// Push the accumulator's whole bytes, leaving fewer than 8 bits pending.
    #[inline]
    fn drain(&mut self) {
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.buf.push((self.acc >> self.nbits) as u8);
        }
    }

    /// Write `val` as an `n`-bit two's-complement signed field. `n <= 56`.
    #[inline]
    pub fn write_signed(&mut self, val: i64, n: u32) {
        self.write_bits(val as u64, n);
    }

    /// Write `q` zero bits — safe for large `q` (a unary Rice quotient).
    #[inline]
    pub fn write_zeros(&mut self, q: u32) {
        let mut q = q;
        // Drain the partial byte, then emit whole zero bytes directly.
        if self.nbits != 0 {
            let take = (8 - self.nbits).min(q);
            self.write_bits(0, take);
            q -= take;
        }
        debug_assert!(self.nbits == 0 || q == 0);
        while q >= 8 {
            self.buf.push(0);
            q -= 8;
        }
        if q > 0 {
            self.write_bits(0, q);
        }
    }

    /// Pad the current partial byte with zero bits so the stream is byte-aligned.
    pub fn align_to_byte(&mut self) {
        if self.nbits != 0 {
            let pad = 8 - self.nbits;
            self.write_bits(0, pad);
        }
        debug_assert_eq!(self.nbits, 0);
    }

    /// The complete bytes written so far. Only meaningful when byte-aligned
    /// (used to CRC a header/frame that has just been aligned).
    pub fn bytes(&self) -> &[u8] {
        debug_assert_eq!(self.nbits, 0, "bytes() called mid-byte");
        &self.buf
    }

    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align_to_byte();
        self.buf
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------
/// MSB-first bit reader over a byte slice, with a LEFT-ALIGNED 64-bit window
/// refilled a word at a time. Reads past the end return `None` (the decoder
/// surfaces that as a truncated-stream error).
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Next unread byte.
    pos: usize,
    /// The next unread bits, left-aligned (bit 63 is the next bit).
    bitbuf: u64,
    /// Valid bits in `bitbuf`.
    nbits: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bitbuf: 0,
            nbits: 0,
        }
    }

    /// Byte offset of the first bit not yet consumed (only meaningful when
    /// byte-aligned).
    pub fn byte_pos(&self) -> usize {
        self.pos - (self.nbits as usize) / 8
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.nbits % 8 == 0
    }

    #[inline]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            // Fast path: splice a big-endian word under the valid bits.
            let w = u64::from_be_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
            self.bitbuf |= w >> self.nbits;
            let take_bytes = (63 - self.nbits) >> 3;
            self.pos += take_bytes as usize;
            self.nbits += take_bytes * 8;
            // Zero the tail below the valid bits — the OR-refill above relies
            // on it (when nbits % 8 != 0 the spliced word overhangs).
            debug_assert!(self.nbits < 64);
            self.bitbuf &= !((1u64 << (64 - self.nbits)) - 1);
        } else {
            while self.nbits <= 56 && self.pos < self.data.len() {
                self.bitbuf |= (self.data[self.pos] as u64) << (56 - self.nbits);
                self.pos += 1;
                self.nbits += 8;
            }
        }
    }

    /// Read `n` bits (n <= 32) MSB-first. `None` past end of stream.
    #[inline]
    pub fn read_bits(&mut self, n: u32) -> Option<u32> {
        debug_assert!(n <= 32);
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return None;
            }
        }
        if n == 0 {
            return Some(0);
        }
        let v = (self.bitbuf >> (64 - n)) as u32;
        self.bitbuf <<= n;
        self.nbits -= n;
        Some(v)
    }

    /// Read an `n`-bit two's-complement signed value (n <= 32).
    #[inline]
    pub fn read_signed(&mut self, n: u32) -> Option<i32> {
        let v = self.read_bits(n)?;
        // Sign-extend from bit n-1.
        let shift = 32 - n;
        Some(((v << shift) as i32) >> shift)
    }

    /// Fill `out` with `n`-bit two's-complement values (n in 1..=32): as
    /// [`Self::read_signed`] for each, but their places in the stream are known
    /// beforehand, so each is loaded from its own and none waits for the last.
    pub fn read_signed_run(&mut self, n: u32, out: &mut [i32]) -> Option<()> {
        debug_assert!((1..=32).contains(&n));
        let start = 8 * self.pos - self.nbits as usize;
        // Values with a whole word from their first byte on.
        let words = self.data.len().saturating_sub(7);
        let near = (8 * words).saturating_sub(start).div_ceil(n as usize);
        let (fast, rest) = out.split_at_mut(near.min(out.len()));
        let mut bit = start;
        for slot in fast.iter_mut() {
            let w = self.data.get(bit / 8..)?.first_chunk::<8>()?;
            let w = u64::from_be_bytes(*w) << (bit % 8);
            *slot = (w as i64 >> (64 - n)) as i32;
            bit += n as usize;
        }
        // Back to the window, from the byte that holds the next bit.
        self.pos = bit / 8;
        (self.bitbuf, self.nbits) = (0, 0);
        self.read_bits((bit % 8) as u32)?;
        for slot in rest {
            *slot = self.read_signed(n)?;
        }
        Some(())
    }

    /// Read an `n`-bit two's-complement signed value for `n` up to 64 (a
    /// 32-bit stream's side channel is 33 bits wide).
    pub fn read_signed_wide(&mut self, n: u32) -> Option<i64> {
        if n <= 32 {
            return self.read_signed(n).map(i64::from);
        }
        let hi = self.read_bits(n - 32)? as u64;
        let lo = self.read_bits(32)? as u64;
        let shift = 64 - n;
        Some((((hi << 32) | lo) << shift) as i64 >> shift)
    }

    /// Read a unary quantity: count of 0 bits before the terminating 1.
    #[inline]
    pub fn read_unary(&mut self) -> Option<u32> {
        let mut q = 0u32;
        loop {
            if self.nbits == 0 {
                self.refill();
                if self.nbits == 0 {
                    return None;
                }
            }
            let window = self.bitbuf;
            let lead = window.leading_zeros();
            if lead >= self.nbits {
                // All valid bits are zero — consume and continue.
                q += self.nbits;
                self.bitbuf = 0;
                self.nbits = 0;
                // No residual has a quotient anywhere near 2^31: refuse the
                // run rather than let it wrap (callers add one and shift it).
                if q > 1 << 31 {
                    return None;
                }
                continue;
            }
            q += lead;
            self.bitbuf <<= lead + 1; // consume the zeros and the 1
            self.nbits -= lead + 1;
            return Some(q);
        }
    }

    /// Skip to the next byte boundary.
    pub fn align_to_byte(&mut self) {
        let drop = self.nbits % 8;
        self.bitbuf <<= drop;
        self.nbits -= drop;
    }

    /// Read one Rice code (unary quotient, then `k` low bits) with a single
    /// refill on the hot path. `k <= 30`.
    #[inline]
    pub fn read_rice(&mut self, k: u32) -> Option<u32> {
        if self.nbits < 48 {
            self.refill();
        }
        let lead = self.bitbuf.leading_zeros();
        // Fast path: the whole code sits in the valid window.
        if lead + 1 + k <= self.nbits {
            let q = lead;
            let consumed = lead + 1;
            let low = if k > 0 {
                ((self.bitbuf << consumed) >> (64 - k)) as u32
            } else {
                0
            };
            self.bitbuf <<= consumed + k;
            self.nbits -= consumed + k;
            return Some(((q as u64) << k) as u32 | low);
        }
        // Slow path (long quotient / end of stream): compose from primitives.
        // The u64 shift tolerates absurd quotients from malformed streams.
        crate::prof::count(crate::prof::Ctr::RiceSlow, 1);
        let q = self.read_unary()?;
        let low = if k > 0 { self.read_bits(k)? } else { 0 };
        Some(((q as u64) << k) as u32 | low)
    }

    /// Fill `out` with Rice codes of parameter `k` (`k <= 30`), un-zigzagged
    /// to signed residuals — exactly `read_rice` + un-zigzag per slot, but
    /// with the window held in registers for the whole run. `None` = the
    /// stream ended mid-run (`out` is then partly written).
    ///
    /// `cpu` is [`RiceCpu::detect`]'s answer, asked for once per residual and not
    /// per run, of which a block can have hundreds.
    #[inline]
    pub fn read_rice_signed_run(&mut self, k: u32, out: &mut [i32], cpu: RiceCpu) -> Option<()> {
        debug_assert!(k <= 30);
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if cpu.0 {
            // SAFETY: `RiceCpu` is only true where `detect` found the features
            // the twin was compiled for.
            return unsafe { self.rice_run_avx2(k, out) };
        }
        debug_assert!(!cpu.0, "only true where there is a twin");
        self.rice_run(k, out)
    }

    /// [`BitReader::read_rice_signed_run`] compiled for AVX2, BMI2 and LZCNT: a
    /// one-instruction `leading_zeros` and flag-free variable shifts, which
    /// is the whole per-code dependency chain, and the sign step eight at a
    /// time. Same body, same output.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn rice_run_avx2(&mut self, k: u32, out: &mut [i32]) -> Option<()> {
        self.rice_run(k, out)
    }

    #[inline(always)]
    fn rice_run(&mut self, k: u32, out: &mut [i32]) -> Option<()> {
        let mut i = 0;
        loop {
            i += self.rice_run_fast(k, &mut out[i..]);
            if i == out.len() {
                return Some(());
            }
            // A code longer than the window, or the last bytes of the
            // stream: one code through the general path, then resume.
            let u = self.read_rice(k)?;
            out[i] = ((u >> 1) as i32) ^ -((u & 1) as i32);
            i += 1;
        }
    }

    /// The register-resident inner loop. Decodes codes while each one fits
    /// the window and an 8-byte refill is in bounds; returns how many slots
    /// of `out` it filled (the rest are left to the general path).
    ///
    /// It goes a fixed number of codes per refill, as many as a full window
    /// nearly always holds at this `k`, so that the branches are predictable:
    /// refilling whenever a code does not fit takes fewer instructions, and up
    /// to 6% more time, because where that happens is not. The bits below the
    /// valid ones are the stream's own next bits or zeros, so a `lead` that runs
    /// into them only makes the code look as long as it is, or longer.
    #[inline(always)]
    fn rice_run_fast(&mut self, k: u32, out: &mut [i32]) -> usize {
        let data = self.data;
        let (mut pos, mut buf, mut n) = (self.pos, self.bitbuf, self.nbits);
        // Two loop constants, not four: the masked form spilled its
        // constants and reloaded three from the stack on every code.
        let (kp1, top) = (k + 1, 63 - k);
        let batch = (56 / (k as usize + 4)).max(1);
        let mut i = 0;
        while i < out.len() {
            let Some(w) = data.get(pos..).and_then(|d| d.first_chunk::<8>()) else {
                break;
            };
            // Splice the next big-endian word under the valid bits. The bits
            // it ORs in below the window are the stream's own next bits, so a
            // later refill ORs identical values (idempotent).
            buf |= u64::from_be_bytes(*w) >> n;
            // Whole bytes up to 56..=63 valid bits.
            pos += ((63 - n) >> 3) as usize;
            n |= 56;
            let before = i;
            let mut codes = batch.min(out.len() - i);
            while codes > 0 {
                let lead = buf.leading_zeros();
                let len = lead + kp1;
                let Some(rest) = n.checked_sub(len) else {
                    break;
                };
                n = rest;
                // Bring the terminating 1 to bit 63: the top k+1 bits are then
                // `2^k | low`, and `lead << k` makes it the value plus 2^k,
                // which `unfold` takes off.
                let t = ((buf << lead) >> top) as u32;
                buf <<= len; // len was at most n, at most 63
                             // SAFETY: `codes + i <= out.len()` at the top of the loop, and
                             // each trip moves one from the one to the other.
                unsafe { *out.get_unchecked_mut(i) = t.wrapping_add(lead << k) as i32 };
                i += 1;
                codes -= 1;
            }
            if i == before {
                break; // does not fit a full window: general path
            }
        }
        self.pos = pos;
        self.bitbuf = buf;
        self.nbits = n;
        unfold(&mut out[..i], k);
        i
    }
}

/// Whether the CPU has what the fast Rice loop is compiled for.
#[derive(Clone, Copy)]
pub struct RiceCpu(bool);

impl RiceCpu {
    pub fn detect() -> Self {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        return RiceCpu(
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt"),
        );
        #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
        RiceCpu(false)
    }
}

/// Turn the `value + 2^k` that the fast loop stores into signed residuals.
/// Apart from it because here it is one vector operation for several codes.
#[inline(always)]
fn unfold(out: &mut [i32], k: u32) {
    for v in out {
        let u = (*v as u32).wrapping_sub(1 << k);
        *v = (u >> 1) as i32 ^ -((u & 1) as i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `write_rice_run` against codewords built one `write_bits` at a time:
    /// every k, values across the 32-bit fast-path boundary and long escape
    /// quotients, starting at every pending-bit offset.
    #[test]
    fn write_rice_run_matches_codewords() {
        // Miri runs ~1000x slower than native: fewer values and a shorter long-quotient range (still past the
        // 64-bit window, so the same escape paths run); k steps by 3 (and always includes 0, 29 and 30).
        let (nvals, qmask, kstep) = if cfg!(miri) {
            (30, 0x3fff, 3)
        } else {
            (300, 0x3ff_ffff, 1)
        };
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for k in (0..=30u32).filter(|k| !cfg!(miri) || k % kstep == 0 || *k >= 29) {
            let vals: Vec<i32> = (0..nvals)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let mag = match i % 7 {
                        0 => (x >> 40) as i32 & qmask, // long quotient at small k
                        1 => 0,
                        _ => ((x >> 20) as i32) >> (31 - k.min(29) - 1),
                    };
                    if x & 1 == 0 {
                        mag
                    } else {
                        -mag
                    }
                })
                .collect();
            for lead in 0..8u32 {
                let mut a = BitWriter::new();
                let mut b = BitWriter::new();
                a.write_bits(0b1011_0110, lead);
                b.write_bits(0b1011_0110, lead);
                a.write_rice_run(&vals, k);
                for &v in &vals {
                    let u = ((v << 1) ^ (v >> 31)) as u32;
                    b.write_zeros(u >> k);
                    b.write_bits(1, 1);
                    if k > 0 {
                        b.write_bits((u & ((1u32 << k) - 1)) as u64, k);
                    }
                }
                assert_eq!(a.into_bytes(), b.into_bytes(), "k={k} lead={lead}");
            }
        }
    }

    #[test]
    fn writer_matches_bit_by_bit_reference() {
        // Reference: naive single-bit writer.
        let mut naive: Vec<u8> = Vec::new();
        let mut cur = 0u8;
        let mut nb = 0u8;
        let mut push_bit = |bit: u8, naive: &mut Vec<u8>| {
            cur = (cur << 1) | bit;
            nb += 1;
            if nb == 8 {
                naive.push(cur);
                cur = 0;
                nb = 0;
            }
        };

        let mut bw = BitWriter::new();
        let vals: &[(u64, u32)] = &[
            (0x3FFE, 14),
            (0, 1),
            (5, 3),
            (0xABCD, 16),
            (1, 1),
            (0x12345678, 32),
            (0x7F, 7),
            (0, 2),
        ];
        for &(v, n) in vals {
            bw.write_bits(v, n);
            for i in (0..n).rev() {
                push_bit(((v >> i) & 1) as u8, &mut naive);
            }
        }
        bw.write_zeros(77);
        for _ in 0..77 {
            push_bit(0, &mut naive);
        }
        bw.write_bits(1, 1);
        push_bit(1, &mut naive);

        let got = bw.into_bytes();
        // Pad naive to byte.
        if nb > 0 {
            naive.push(cur << (8 - nb));
        }
        assert_eq!(got, naive);
    }

    #[test]
    fn reader_round_trips_writer() {
        let mut bw = BitWriter::new();
        bw.write_bits(0x3FFE, 14);
        bw.write_signed(-5, 6);
        bw.write_zeros(40);
        bw.write_bits(1, 1);
        bw.write_bits(0x155, 9);
        bw.write_signed(-1, 17);
        let bytes = bw.into_bytes();

        let mut br = BitReader::new(&bytes);
        assert_eq!(br.read_bits(14), Some(0x3FFE));
        assert_eq!(br.read_signed(6), Some(-5));
        assert_eq!(br.read_unary(), Some(40));
        assert_eq!(br.read_bits(9), Some(0x155));
        assert_eq!(br.read_signed(17), Some(-1));
    }

    #[test]
    fn signed_run_matches_single_reads() {
        let mut x = 99u64;
        let data: Vec<u8> = (0..700)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(3);
                (x >> 50) as u8
            })
            .collect();
        for n in 1..=32u32 {
            for lead in [0u32, 1, 7, 8, 13, 32] {
                // Up to the last whole value, and past it.
                let fit = (8 * data.len() as u32 - lead) / n;
                for len in [0, 1, 5, 100.min(fit), fit - 1, fit, fit + 1] {
                    let (mut a, mut b) = (BitReader::new(&data), BitReader::new(&data));
                    assert_eq!(a.read_bits(lead), b.read_bits(lead));
                    let want: Option<Vec<i32>> = (0..len).map(|_| a.read_signed(n)).collect();
                    let mut got = vec![0; len as usize];
                    let ok = b.read_signed_run(n, &mut got);
                    assert_eq!(ok.map(|()| got), want, "n={n} lead={lead} len={len}");
                    if want.is_some() {
                        assert_eq!(
                            a.read_bits(3),
                            b.read_bits(3),
                            "n={n} lead={lead} len={len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reader_none_past_end() {
        let bytes = [0xFFu8];
        let mut br = BitReader::new(&bytes);
        assert_eq!(br.read_bits(8), Some(0xFF));
        assert_eq!(br.read_bits(1), None);
    }

    /// Per-code `read_rice` + un-zigzag: the oracle for the run decoder.
    fn rice_oracle(br: &mut BitReader, k: u32, n: usize) -> Option<Vec<i32>> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let u = br.read_rice(k)?;
            v.push(((u >> 1) as i32) ^ -((u & 1) as i32));
        }
        Some(v)
    }

    /// Random Rice streams (incl. quotients longer than the window, every
    /// k, runs that end exactly at / past the end of the data, unaligned
    /// starts): the run decoder — both the generic body and, when the CPU
    /// has it, the BMI2 twin — matches the per-code oracle, including where
    /// it stops and what it reports at a truncation.
    #[test]
    fn rice_run_matches_per_code_oracle() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for k in 0..=30u32 {
            for trial in 0..6 {
                let mut bw = BitWriter::new();
                let lead_bits = (rnd() % 8) as u32;
                bw.write_bits(rnd() & 0xFF, lead_bits);
                let n = 1 + (rnd() % 700) as usize;
                for _ in 0..n {
                    let r = rnd();
                    let q = match r % 50 {
                        0 => 30 + (r >> 8) % 140, // long quotient: general path
                        1..=8 => (r >> 8) % 12,
                        _ => (r >> 8) % 3,
                    } as u32;
                    bw.write_zeros(q);
                    bw.write_bits(1, 1);
                    if k > 0 {
                        bw.write_bits(r >> 20, k);
                    }
                }
                let bytes = bw.into_bytes();
                // Whole run, a run that reads past the end, and a cut stream.
                for (len, want) in [
                    (bytes.len(), n),
                    (bytes.len(), n + 3),
                    (bytes.len() * 2 / 3, n),
                ] {
                    let data = &bytes[..len];
                    let mut a = BitReader::new(data);
                    let mut b = BitReader::new(data);
                    a.read_bits(lead_bits);
                    b.read_bits(lead_bits);
                    let want_v = rice_oracle(&mut a, k, want);
                    let mut got = alloc::vec![0i32; want];
                    let got_r = b.read_rice_signed_run(k, &mut got, RiceCpu::detect());
                    assert_eq!(
                        got_r.is_some(),
                        want_v.is_some(),
                        "k={k} t={trial} len={len}"
                    );
                    if let Some(w) = want_v {
                        assert_eq!(got, w, "k={k} t={trial}");
                        assert_eq!(
                            a.read_bits(5),
                            b.read_bits(5),
                            "k={k}: reader state after run"
                        );
                    }
                    // The generic body on its own (the BMI2 twin's oracle).
                    let mut c = BitReader::new(data);
                    c.read_bits(lead_bits);
                    let mut gen = alloc::vec![0i32; want];
                    assert_eq!(c.rice_run(k, &mut gen).is_some(), got_r.is_some());
                    if got_r.is_some() {
                        assert_eq!(gen, got);
                    }
                }
            }
        }
    }

    #[test]
    fn unary_across_byte_boundaries() {
        let mut bw = BitWriter::new();
        for q in [0u32, 1, 7, 8, 9, 63, 64, 65, 200] {
            bw.write_zeros(q);
            bw.write_bits(1, 1);
        }
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        for q in [0u32, 1, 7, 8, 9, 63, 64, 65, 200] {
            assert_eq!(br.read_unary(), Some(q), "q={q}");
        }
    }

    /// A run of zeros longer than any residual quotient (#46) is refused, not
    /// wrapped: 2^31 zero bits is 256 MiB.
    #[test]
    fn read_unary_refuses_an_absurd_run() {
        // 2^31 + 512 zeros, then the terminating 1: a complete code whose
        // quotient no stream can need (callers would add one and shift it).
        let mut zeros = vec![0u8; (1 << 28) + 64];
        zeros.push(0x80);
        assert_eq!(BitReader::new(&zeros).read_unary(), None);
        let mut short = vec![0u8; 1 << 10];
        short.push(0x80);
        assert_eq!(BitReader::new(&short).read_unary(), Some(8 << 10));
    }
}
