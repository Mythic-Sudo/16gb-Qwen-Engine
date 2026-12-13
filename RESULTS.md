# RESULTS

One entry per iteration. Speed numbers appear only when measured on the M6. Everything verified
so far was verified in a Linux workspace without a GPU, as listed.

## Round 1 (no Mac measurements yet)

| iter | change | verified how | result | kept |
|---|---|---|---|---|
| 0 | GGUF reader; CPU dequant for 22 formats; expert layout; expert I/O bench | random blocks of every format compared with an independent decoder (`gguf` package) | 22/22 bit-exact (max error 0) | yes |
| 1 | Metal GEMV kernels for 22 formats; SSD, CPU and Metal probes | kernel source compiled as C++ through a shim; each format's decode run on the CPU against the reference | 22/22 within 1e-4 relative; Metal compile on the Mac pending | yes |
| 2 | `qe-gpu` kernel test tool | Objective-C++ syntax check against stub headers | builds; runs in round 1 on the Mac | yes |
| 3 | OpenAI server with SSE, reasoning_content, thinking budget, stop strings, tool calls as text | 15 protocol checks against a stub backend | 15/15 | yes |
| 4 | Byte-level BPE tokenizer from GGUF metadata | 438 strings vs a reference BPE trained with the same pattern | 438/438 identical | yes |
| 5 | IQ4_XS fast GEMV (input reuse in registers, 8-byte loads, codebook in threadgroup memory, row groups for 512-wide rows) | per-lane routine run for all 32 lanes on the CPU, widths 256 to 4096, partial tiles | exact within 1e-4; speed vs the generic kernel measured in round 1 | yes, pending speed |

## Failures and fixes so far

- The table splice marker also matched a comment and duplicated the tables. Fixed the marker.
- A false Q8_0 failure from cancellation near zero. Fixed the test tolerance, not the kernel.
- Stop strings leaked a partial match into the stream. Fixed with a holdback buffer.
- The Makefile silently built with g++ because `CXX ?=` never overrides make's default. Fixed.
- The SSD benchmark crashed on files under 64 MiB. It now refuses them with a message.
