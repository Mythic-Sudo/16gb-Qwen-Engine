# NOTES

## Provenance statement

This engine contains no copied engine code. Every line of C++, Objective-C++, Metal and Python in
this repository was written for this project. No source from llama.cpp, ggml, MoEShift, Splash,
MLX, vLLM, TensorFold or any other inference engine or library was forked, vendored, copied,
ported or linked. The engine depends only on macOS, Metal, Foundation and the C/C++ standard
library. Python is used for tooling and tests only.

## Data reproduced from format specifications

- IQ grid codebooks (iq2xxs, iq2xs, iq2s, iq3xxs, iq3s, iq1s) and the IQ4_NL 16-value table:
  lookup tables that are part of the GGUF quantization formats' definition. They were extracted
  as numbers by `tools/gen_iq_tables.py` from the format's public header and are stored as data in
  `src/iq_tables.inc`. No code came with them. The IQ sign table is computed (7 bits plus parity),
  not copied.
- Unicode Letter, Mark and Number ranges (`src/unicode_tables.inc`): generated from the Unicode
  Character Database via Python's `unicodedata` (Unicode 15.1.0).
- GGUF container layout, ggml type ids and block layouts: from the public format description.
  The parser and every block decoder were written from that description.

## Test-only tools (never part of the engine)

- The `gguf` Python package's dequantizer is an independent oracle in `tests/test_dequant_ref.py`.
- The HuggingFace `tokenizers` Python package trains a small reference BPE in
  `tests/test_tokenizer.py`.
- A running llama-server or MoEShift is queried over HTTP as a black box by
  `tests/make_reference.py` for reference token ids. None of its code is used.

## Borrowed ideas (idea, source)

- Stream MoE experts from SSD and keep a hot set in RAM: MoEShift, and MoE offloading papers.
- Frequency plus recency (LRFU style) expert cache replacement: MoEShift.
- Look ahead and prefetch the next layer's experts from the current hidden state: MoE offloading
  literature ("pre-gating" style), MoEShift's lookahead.
- Keep more of the model resident when RAM allows, trading RSS for speed: Splash.
- Expert cache has a size sweet spot (bigger is not always faster): the user's own measurements.
- Lossless speculative decoding with an n-gram table and prompt lookup: speculative decoding and
  prompt lookup decoding literature; the n-gram table ships with the model's second shard.
- Layer-major prefill (each layer's experts loaded once for the whole prompt): common practice in
  offloading engines.
- Checkpoint the linear-attention recurrent state at the end of a shared prefix for warm reuse:
  standard prefix caching applied to recurrent state.
- One simdgroup per few rows with simd_sum reductions for quantized GEMV: general Metal practice.
- Byte-level BPE with a regex pre-tokenizer: GPT-2 tokenizer design; the split pattern is the
  Qwen2 pre-tokenizer specification.

## Assumptions (to be checked against the round 1 dump)

- The chat template is ChatML with `<think>` blocks and Qwen3-style `<tool_call>` text.
- The pre-tokenizer is the Qwen2 pattern. If `tokenizer.ggml.pre` names a qwen3 variant, letters
  also absorb combining marks. Round 1's reference ids check this on the real vocabulary.
- The architecture tables in LIMITS.md are assumptions until `dump.json` arrives.
- The user's IQ4_XS file follows the usual recipe (experts IQ4_XS, LM head Q6_K). The engine reads
  each tensor's type from the file, so another recipe works as long as its types are among the 22
  supported formats.
