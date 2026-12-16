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
- Verify drafts in one pass and keep the longest prefix equal to the greedy tokens (lossless):
  speculative decoding papers (Leviathan et al. 2023; Chen et al. 2023); drafts by looking up the
  last tokens earlier in the context: prompt lookup decoding (Saxena, 2023).
- Checkpoint the state before the chat's assistant header so the next turn reuses the prompt:
  prefix caching practice, adapted to recurrent state.
- Group a chunk's (token, expert) pairs by expert and run one grouped matrix product per expert:
  MoE grouped-GEMM practice (for example MegaBlocks).
- Checkpoint the linear-attention recurrent state at the end of a shared prefix for warm reuse:
  standard prefix caching applied to recurrent state.
- One simdgroup per few rows with simd_sum reductions for quantized GEMV: general Metal practice.
- Split-K decode attention (keys split into chunks, partial softmax per chunk, log-sum-exp merge):
  Flash-Decoding (Dao et al., 2023).
- Attention that streams keys once with a running maximum and sum (online softmax), keeping the
  output in registers: FlashAttention (Dao et al., 2022) and the online softmax of Milakov and
  Gimelshein (2018). The Metal kernel `attn_flash` is my own code.
- Tiled attention on matrix-multiply units (scores and outputs as small matrix products per key
  tile, online softmax between them): FlashAttention-2 (Dao, 2023). The `attn_mma` kernel is my own.
- Split-K GEMV (several simdgroups share rows and sum partial dot products) and fusing a residual
  update into the next norm: general GPU tuning practice. Own code.
- Keep the GPU queue fed across a host decision with events instead of ending the command buffer
  (GPU waits on a host-signalled event): general Metal practice (MTLSharedEvent). Own code.
- Prompt GEMMs on the GPU's matrix units through Metal 4 tensor operations (matmul2d from
  MetalPerformancePrimitives, part of the Metal framework): Apple's Metal Performance Primitives
  Programming Guide for the API, and the Claude Code session's own round 10 experiment on this Mac
  (multiply_accumulate mode, half inputs) for the usage. The kernel in kernels_mpp.metal is my own.
- Run a long prompt layer by layer across chunks so each layer's offloaded experts load once: the
  layer-major prefill idea already credited above (MoE offloading practice), extended past one chunk.
- One-row GEMV for small matrices and wider loads for Q6_K: general GPU tuning practice (memory
  coalescing); the kernels are my own.
- Serve all query heads of a kv head from one K/V read in decode attention: grouped-query
  attention (Ainslie et al., 2023) and its common decode kernels.
- LRFU replacement (one decayed score combining recency and frequency): Lee et al., "LRFU: A
  spectrum of policies that subsumes LRU and LFU" (IEEE Trans. Computers, 2001).
- Predict the next MoE layer's experts by applying its router to the current input:
  Pre-gated MoE (Hwang et al., 2024) and AdapMoE-style expert prefetching.
- Gated delta rule for the linear-attention layers: Gated Delta Networks (Yang et al., 2024).
- Concurrent command encoding with explicit barriers between dependent launches: Apple Metal
  documentation (MTLDispatchTypeConcurrent).
  The engine follows the formulas, written independently.
- Hyper-connections (several residual streams mixed by static and dynamic weights): Zhu et al.,
  "Hyper-Connections" (2024). The exact form in this model is assumed until the dump arrives.
- Per-layer embedding rows (PLE): Gemma 3n model description. Form assumed until the dump.
- Multi-token prediction block as a speculative-decoding drafter (enorm/hnorm, eh_proj over the
  concatenated embedding and hidden state, one extra transformer block, shared output head):
  DeepSeek-V3 technical report. Its wiring for hyper-connection streams here is guessed; `qe mtp-test`
  measures the readings.
- Draft head over a subset of frequent tokens (the draft's output matrix cut to them; the verify
  pass keeps the full head, so output is unchanged): FR-Spec (frequency-ranked speculative sampling, 2025).
- Run GPU kernels on CPU threads with emulated simdgroups to test them without a GPU: general
  practice (GPU emulators); the shim here is written from scratch.
- Byte-level BPE with a regex pre-tokenizer: GPT-2 tokenizer design; the split pattern is the
  Qwen2 pre-tokenizer specification.

- Wrapping page-aligned host memory as a Metal buffer without a copy (newBufferWithBytesNoCopy):
  Apple's Metal documentation on unified memory.
- Synthetic-context decode timing (fill the KV cache with random bytes, time decode at depth):
  a common benchmarking practice; no code taken.
- Sizing the expert cache from a peak memory budget after fixed costs: the same idea as
  llama.cpp's and MLX's memory planning in spirit; the formula here is this repo's own.

- Tiled GEMM that decodes a weight tile once into threadgroup memory and multiplies it with
  8x8 simdgroup matrices: Apple's Metal Shading Language specification (simdgroup_matrix) and the
  general tiled-GEMM practice (for example the CUTLASS documentation). The kernel here is its own.
- Chunk-wide delta-rule scan with the state kept on chip across tokens: the usual recurrent-scan
  practice for linear attention (for example the flash-linear-attention project's write-ups).
  This kernel walks tokens in order with the same per-token math as the decode kernel.

- Gated residual streams (read with sigmoid gates over zero-centred RMSNorm of each stream, write
  with 2*sigmoid gates, low-rank down and up projections): NVIDIA Megatron-Bridge API docs for
  `gated_residual` (docstrings only, no code read).
- N-gram memory (hashed 2- and 3-gram rows, a key gate per stream, a short causal convolution):
  the Engram paper, arXiv 2601.07372.
- Layer list, residual-stream count and sparse attention layout of Qwen4-35B-A3B: Sebastian
  Raschka's LLM architecture gallery and the Qwen4 model card README.
- Delta-net sigmoid output gate, n-gram gate with a signed square root, n-gram history reset
  after the eos id, signed int64 hash remainder, raw token ids, untied head, QSA dense up to the
  budget: NVIDIA Megatron-Bridge API docs (`modeling_qwen4_exp`: model, per_layer_embedding,
  qsa, gated_residual) and NeMo AutoModel API docs (`qwen3_8_flash_next`: engram, layers, model).
  Docstrings and prose only, no code read.
- Sparse attention picker (round 40: pooled indexer keys per 4-token block, relu head scores,
  top 2048 keys): Sebastian Raschka's Qwen sparse attention write-up
  (sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention), a dev.to article on what
  changed in Qwen4-35B-A3B (huang_stephen), and psionic issue 1168 (OpenAgentsInc). Prose only;
  the kernels, top-k search and host code are this repo's own.
- Picking unknown layout details by perplexity on plain text: a standard model-debugging
  practice; the search tool is this repo's own.
- Leave-one-layer-out scan, best logit scale and error by position as bug locators: general
  model-debugging practice; the code is this repo's own.
- Splitting one step's GPU work into several command buffers committed early, so the GPU starts
  while the host encodes: general Metal practice from Apple's Metal documentation. Own code.
- Timing each command buffer with GPUStartTime and GPUEndTime: Apple's Metal API documentation.
- Scoring the second half of fixed-size chunks (`qe ppl --chunk`): the scoring rule llama.cpp's
  perplexity tool describes in its documentation, used so the numbers compare. Own code.
- Letting the OS file cache hold experts evicted from our own cache: common practice in engines that
  read weights through mmap; prompted by the user's report of MoEShift's 64k speed (its code not read).
- Splitting query heads over simdgroups to cut registers per lane and raise occupancy: general GPU
  practice (register pressure limits resident threads), own reasoning from the round 22 numbers.
- Treating the query heads that share a kv head as the rows of a matrix product in decode attention
  (grouped-query attention as a small GEMM): general practice for GQA decode, own kernel.
- Splitting each expert read into pieces queued over many threads to raise SSD queue depth: general
  storage practice (NVMe throughput grows with requests in flight), own reasoning from round 22.
- Encoding GPU work ahead and filling its indirect arguments (expert offsets) just before submit, so
  the CPU does no encoding while the GPU idles: general GPU command-buffer practice, own code.
- Warming an expert cache from the routing of the last prompt tokens: own reasoning from round 23
  (decode right after a long prompt read 3x more expert bytes), general cache-warming practice.
- Softmax reductions spread over the lanes of a row with simd shuffles: general GPU reduction
  practice (butterfly reductions), own code.
- Measuring an agent turn as prompt + reply + new tokens with prefix reuse: the coordinator's
  suggestion for this project; own code.
- Keeping streamed (scan) reads from displacing the hot set of a cache: the general idea of
  scan-resistant replacement (as in 2Q and ARC), own code.
- Decoding each weight once for all tokens of a small batch (verify passes): the general idea of
  batched GEMV in speculative decoding, from the speculative decoding papers (Leviathan et al. 2023).
- Checking a lower-precision kernel by teacher-forced perplexity and by whether changed greedy
  choices are near-ties (small top-1 vs top-2 logit gap): the user's rule for this project and
  common practice in quantization evaluation; own code.
- Splitting a causal depthwise convolution over a sequence into an independent per-token pass and
  a pass that reads earlier tokens' inputs (so both run in parallel): standard practice for
  convolution layers in sequence models; own code.
- Reading random table rows ahead of use with many outstanding requests (deep I/O queue) while the
  GPU works on earlier data: general prefetching and I/O queue-depth practice; own code.
- Estimating a quality gate's noise floor by repeating the reference with another summation order:
  common practice in numerical testing; own code.
- Keeping a lower-precision copy of a weight only when the conversion is exact, so results stay bit
  for bit the same: general numerical practice; own code.
- Issuing several independent loads before using any of them so more memory requests are in flight:
  general GPU latency-hiding practice; own code.
- Sizing a cache from a measured peak instead of a sum of estimates: general capacity-planning
  practice; own code.

- Rendering prompts exactly as the model's own chat template does, read from the GGUF metadata and
  reimplemented in C++ (the template is model data, a format spec); jinja2 renders it only in a test.
- Asking the OS scheduler for the interactive service class on latency-critical threads (--qos 1):
  Apple's documented pthread QoS API; own code.
- Typing tool-call arguments by the tool's JSON schema: general practice for function calling; own code.
- Saving prompt prefixes (attention KV and recurrent state) to disk and reloading the longest
  matching one, as a tree of entries that each store only their own span: prefix caching, a known
  serving idea (described in serving-system papers and docs); own code (src/prefix_store.cpp).
- Stopping a request's work when the client disconnects: general web-server practice; own code.
- Reading several layers of expert weights ahead in a prompt, pinned until used: deeper I/O
  pipelining, a general systems idea; own code.
- Guessing the next layer's experts by running its router on the current layer's input: expert
  prefetching from MoE offloading papers (e.g. the "pre-gated" / lookahead-router idea); own code.
- Keeping the generated tokens of a reply instead of re-tokenizing the client's copy: avoids the
  known token-healing / retokenization mismatch of chat servers; own code.
- Tagging cached rows with the computation that produced them, so only bit-identical rows are
  reused: a general cache-validity idea; own code.
- Using idle time between requests to ask the OS to read likely-needed file ranges into its page
  cache (read-ahead advice, F_RDADVISE / posix_fadvise WILLNEED): general OS practice; own code.
- Checking which file pages the OS holds with mincore: a standard POSIX call; own code.

## Assumptions (to be checked against the round 1 dump)

- The chat template is ChatML with `<think>` blocks and Qwen3-style `<tool_call>` text. (Round 51: replaced by the GGUF's own template, see src/chat.cpp.)
- The pre-tokenizer is the Qwen2 pattern. If `tokenizer.ggml.pre` names a qwen3 variant, letters
  also absorb combining marks. Round 1's reference ids check this on the real vocabulary.
- The architecture tables in LIMITS.md are assumptions until `dump.json` arrives.
- The user's IQ4_XS file follows the usual recipe (experts IQ4_XS, LM head Q6_K). The engine reads
  each tensor's type from the file, so another recipe works as long as its types are among the 22
  supported formats.
