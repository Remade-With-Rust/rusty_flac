# Security Policy

`rusty_flac` decodes untrusted FLAC streams, so we take input-handling bugs
seriously. It is pre-1.0 and has not been independently audited.

## Reporting a vulnerability

**Please do not open a public issue for a security problem.**

Report it privately with GitHub's **"Report a vulnerability"** button on the
repository's **Security** tab
([open a draft advisory](https://github.com/Remade-With-Rust/rusty_flac/security/advisories/new)).
Only the maintainers can see it.

Please include:

- the version or commit, and whether you used `decode`, `decode_with_limit`,
  `decode_verified`, `Decoder`, `FrameDecoder` or the encoder;
- a minimal reproducer, ideally the input file or a crashing fuzz case;
- the impact you saw: crash, hang, out-of-bounds access, memory growth, wrong
  output.

We aim to acknowledge within **5 business days** and to agree a disclosure
timeline from there. We credit reporters who want it.

## Scope

In scope:

- **Decoding untrusted input.** Any memory unsafety, panic, hang, or allocation
  out of proportion to the input on a malformed stream. A panic on hostile input
  is a bug.
- **The `unsafe` SIMD kernels** (AVX2, and their scalar twins) when reached
  through the public API.
- **Silently wrong output**, from the decoder or the encoder, on input the API
  accepts.

Out of scope:

- Output size from `decode` on a well-formed stream that really is that long.
  For untrusted input, use `decode_with_limit`: silence compresses to well under
  a byte per thousand samples.
- Invalid streams decoding differently on the AVX2 and portable paths, when
  neither is memory-unsafe.

## Supported versions

Until 1.0, only the latest release receives security fixes.
