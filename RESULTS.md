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

## Round 1b (overnight, still no Mac)

Labels: **verified** (checked here), **measured here** (Linux container CPU, not the Mac),
**simulated** (cache simulator with assumed routing statistics), **expected** (estimate).

| iter | change | how | result | kept |
|---|---|---|---|---|
| 6 | round 1 scripts, bench, reference collector, limits calculator | dry runs on a toy GGUF and the stub server | all steps run | yes |
| 7 | Metal compute-peak probe (fp32 FMA, simdgroup matrix) | shim check of the kernels | builds; numbers come from the Mac | yes |
| 8 | tensor map + metadata-driven layer description; CPU reference forward (gated delta-net, gated full attention with 8-bit KV, MoE with gated shared expert); `qe run`, `qe arch`; server on the real backend | toy qwen-next-like GGUF (4 layers, Q8_0 experts, F16 projections) vs an independent numpy model, 2 delta-net layouts x f32/q8 KV x expert cache on/off | **verified**: logits within 1.7e-4 relative, 0 greedy mismatches over 4 prompts each; mutating any math option (RoPE style, v-head map, norm, router) makes it fail | yes |
| 8b | prefix reuse: delta-net state checkpoint before the last prompt token, KV kept | same test with follow-up prompts; server repeat request | **verified**: identical logits after reuse; repeated prompt reuses 20 of 21 tokens | yes |
| 9 | eviction in O(log n): time-invariant rank (LRFU decayed score orders like log2(s) + lambda*t) in an ordered set, instead of a linear scan with pow() | microbenchmark, 4491 slots, 320 accesses per token | **measured here**: 13.5 us to 0.35 us per access, 4.33 ms to 0.11 ms per token | yes |
| 10 | prefetch credit: a prefetched entry gets half an access and may only evict entries ranked below that (before: rank of an empty slot, so the next miss evicted it) | reasoning + simulator | prefetched entries survive until used | yes |
| 11 | cache simulator (`build/cache_sim`, same CachePolicy code) and `tools/sim_sweep.sh` | 216 configurations, synthetic routing | **simulated**, see below | yes |
| 12 | prefetch with no queue limit | simulator, IQ4_XS 7.5 GB | **simulated**: 13.5 t/s vs 15.7 without prefetch. The SSD saturates with guesses | rejected |
| 13 | prefetch only while at most 2 prefetch reads are queued | simulator | **simulated**: 19.4 t/s vs 15.7 without prefetch (recall 0.9) | yes, default 2 |
| 14 | LFU (pure frequency) | simulator | **simulated**: 9.7 t/s vs 15.7 for LRU; topic drift defeats it | rejected |
| 15 | LRFU decay sweep (0.005 to 0.2 per layer step) | simulator | **simulated**: within 0.5% of LRU on synthetic traces; real traces decide | kept as option |
| 16 | more guesses per layer (12 instead of 8), lookahead 2 layers | simulator | **simulated**: 15.9 and 17.5 t/s vs 18.1; worse | rejected |
| 17 | one read per expert (repacked file) instead of gate/up/down | simulator | **simulated**: +2.5% | yes, needs a repack tool |
| 18 | OS file cache as a second level (pread without F_NOCACHE) | simulator, 2 GB | **simulated**: 0% hits. It is inclusive and smaller than our cache, so it only holds what we already have | rejected |
| 19 | Metal decode-layer kernels: strided RMSNorm, gated RMSNorm, RoPE (NeoX and adjacent), 8-bit KV store, split-K decode attention (one threadgroup per kv head and key chunk serves all 8 query heads, so K/V are read once), log-sum-exp combine with output gate, delta-net unpack/conv/qk-norm/step, router top-k | the kernels run unchanged on CPU threads (thread-per-GPU-thread shim with real simdgroup barriers) against plain double-precision math at real head sizes: 300-token attention with GQA 8, 3 delta-net layouts over 5 steps, router ties for 3 modes | **verified (CPU threads)**: max relative error 4.6e-7; KV quantization bit-identical; tie order matches. A deliberate 1% change to the attention scale fails the test | yes |
| 20 | `qe-gpu test` runs those kernels on real Metal: correctness vs the CPU, attention timed at 15k context for key chunks 32 to 256, delta-net chain time per layer | Objective-C++ check against stub headers | builds; correctness and timing come from the Mac (round 1b) | yes, pending numbers |
| 21 | GGUF split files: all shards opened as one offset space (mmap per shard, expert reads span shards) | toy model written as 3 split files, CPU engine with the expert cache | **verified**: identical logits and tokens to the single file | yes |
| 22 | `qe run --trace` also measures next-layer expert prediction recall (this layer's input through the next router, top-k and top-k+4 guesses) | toy model | works; the real recall replaces the simulator's assumed 0.7 to 0.9 | yes |
| 23 | `tools/round1b_sim.py`: replays the real trace with the Mac's SSD numbers and real recall, sizing the cache for 9, 9.5 and 10 GB peak RSS (resident tensors, 15k KV and 0.6 GB overhead subtracted) | dry run on the toy model | runs; real numbers from round 1b | yes |
| 24 | `run_round1b.sh`: one command for the steps above plus a token-id check against round 1's reference files | dry run on Linux with the toy model | all steps run | yes |

### Simulated decode speed (t/s) by routing statistics

Assumptions: 40 MoE layers, 256 experts, top 8; 0.40 ms compute per layer with everything resident
(LIMITS ceiling 62 t/s); SSD 3.0 GB/s, 80 us per read, queue depth 8; LRU; one read per expert.
`alpha` is the Zipf skew of expert popularity, `rho` the chance an expert is reused from the previous
token. Cells: no prefetch / prefetch at recall 0.7 / recall 0.9. Real routing is unknown until a
trace from the real model (`qe run --trace`) goes through `cache_sim --trace`.

IQ4_XS (1.67 MB per expert):

| cache | alpha 0.6, rho 0.35 | alpha 0.8, rho 0.35 | alpha 1.0, rho 0.35 | alpha 1.2, rho 0.35 |
|---|---|---|---|---|
| 7.5 GB (RSS ~10 GB) | 13.6 / 16.0 / 17.0 | 16.1 / 18.4 / 20.0 | 20.1 / 21.9 / 24.5 | 25.4 / 25.6 / 29.3 |
| 9 GB | 15.9 / 18.4 / 19.9 | 18.8 / 21.1 / 23.3 | 23.4 / 24.7 / 27.9 | 29.3 / 28.6 / 32.9 |
| 10.5 GB (RSS ~13 GB) | 18.7 / 21.3 / 23.4 | 22.1 / 24.2 / 27.1 | 27.4 / 28.1 / 32.0 | 33.5 / 32.1 / 37.0 |

IQ3_XXS (1.20 MB per expert):

| cache | alpha 0.6, rho 0.35 | alpha 0.8, rho 0.35 | alpha 1.0, rho 0.35 | alpha 1.2, rho 0.35 |
|---|---|---|---|---|
| 7.5 GB | 22.7 / 26.6 / 29.5 | 26.4 / 29.8 / 33.5 | 31.8 / 34.0 / 38.6 | 37.7 / 38.0 / 43.5 |
| 9 GB | 28.8 / 33.0 / 36.4 | 32.9 / 36.4 / 40.3 | 38.6 / 40.7 / 45.1 | 44.0 / 44.6 / 49.1 |
| 10.5 GB | 38.5 / 42.7 / 45.5 | 42.5 / 46.0 / 48.7 | 47.4 / 49.6 / 52.1 | 51.5 / 52.6 / 54.9 |

What this says, if the assumptions hold: IQ3_XXS clears 30 t/s under 10 GB for most routing
statistics. IQ4_XS clears 30 t/s only with strongly skewed routing (alpha 1.2) or a cache past the
10 GB RSS goal, and good prefetch. The full grid (rho 0.2/0.35/0.5) is in
`results/sim/sweep_default.jsonl`.

## Round 2 (device forward pass, still no Mac numbers)

| # | change | how checked | result | kept |
|---|---|---|---|---|
| 25 | `Device` interface (`src/device.h`): one kernel source runs on Metal (`src/metal_device.mm`) or on CPU threads through the shim (`build/qe-shim`, tests only) | toy models | builds on both | yes |
| 26 | `GpuModel`: the whole decode step on the device. Resident weights in one page-aligned arena wrapped as one Metal buffer without a copy; expert cache memory wrapped the same way; one host round trip per MoE layer (router ids, cache slots, prefetch from the next layer's router run on the device) plus one per token | toy GGUFs vs the numpy model and the CPU engine, with expert cache, 3 split files and prefix reuse | **verified (CPU threads)**: logits rel err 1.3e-4 / 1.7e-4 (tol 2e-3), 0 greedy mismatches, prefix reuse identical | yes |
| 27 | Hyper-connection and per-layer-embedding glue runs on the host between device steps (CPU code shared) | toy models with HC, PLE and both, device vs CPU | **verified (CPU threads)**: 7.5e-5, 1.9e-5, 6.2e-7, same ids | yes, costs about 2 extra syncs per layer with HC |
| 28 | `qe-server` on the device path; Metal by default on the Mac | server protocol test | passes | yes |
| 29 | shim speed: persistent worker pool, spin-then-block barrier, serial path for kernels with no barriers | toy decode | 1.6 s/token to 0.07 s/token (test time only) | yes |
| 30 | `--fake-past N`: start at depth N with random KV contents, so decode at 15k is timed without a 15k prefill | toy model | works; output text is meaningless by design | yes |
| 31 | automatic expert cache size: budget (10 GB) minus resident weights, 8-bit KV at full context, recurrent state and a 0.6 GB workspace (estimate) | toy model | prints the plan at load | yes, default on the device path and the server |
| 32 | `run_round2.sh`: Metal toy checks, Metal vs CPU ids, reference ids on Metal, decode at 0/1k/4k/8k/15k depth with peak RSS, cache sweep 3/5/7 GB, real 2k prompt, routing trace and simulation, server TTFT | dry run on Linux with the toy model | every step runs; Metal steps report "no device" on Linux as expected | yes |

Not measured yet: everything on Metal. Expected decode speed and RSS stay as in the round 1b
simulation tables until round 2 results arrive.

Failures this round:
- Spawning threads per threadgroup in the shim cost 1.6 s per toy token; replaced by a pool.
- One simdgroup per GEMV threadgroup in the shim made it slower (19 s per token), so the shim
  keeps 4.
- Changing the `qe run` progress line broke a test that parsed it; the test now reads only the
  follow-up lines.

## Round 3 (layer-major prefill, still no Mac numbers)

| # | change | measured on | result | kept |
|---|---|---|---|---|
| 33 | `gemm_<type>` kernels: one weight matrix (or one expert per group) times a list of token rows, for all 22 formats | toy models via the shim | builds; same per-row math as the GEMV | yes |
| 34 | expert cache `acquire_many` (start every missing load, then wait) and `load_ahead` (queue the next MoE layer's experts while this layer computes) | toy models via the shim | tests pass | yes |
| 35 | layer-major prefill: a chunk of prompt tokens goes through one layer before the next; dense projections as one GEMM; MoE pairs grouped by expert so each expert is read once per chunk; attention and delta-net steps reuse the decode kernels per token | toy models via the shim | same logits error as decode (1.30e-4 flat, 1.68e-4 qkvz), 0 greedy mismatches, prefix reuse unchanged, also with chunk 5 and a 1-slot cache (batches of experts); 40-token toy prompt: expert loads 336 to 216 and shim prefill 8.8 to 13.5 t/s at chunk 5 | yes, default chunk 1024 |
| 36 | memory plan subtracts the prefill workspace (estimate: about 0.22 GB at chunk 1024 for the assumed layout) | toy model | prints the plan | yes |
| 37 | `run_round3.sh`: round 2 plus old vs new prefill on 2k tokens, cold 15k prefill at chunks 512 to 4096, server cold and warm TTFT at 15k | dry run on Linux | see HANDOFF | yes |

Not measured yet: prefill speed on Metal. The GEMM still uses the GEMV inner loop per token (no
simdgroup matrices), so prefill is expected to be limited by compute well below 600 t/s; round 3
measures by how much. Estimate, not measured.

Failures this round:
- A helper struct named `V` clashed with the kernel-argument helper `V()`; renamed to `View`.
- A build check grepped for "error" and missed a Python AssertionError; the edit had applied,
  but the check is now done by listing the functions.

## Round 4 (speculative decoding, still no Mac numbers)

| # | change | measured on | result | kept |
|---|---|---|---|---|
| 38 | prompt-lookup speculative decoding: drafts from the last earlier match of the last 3 (then 2) tokens, up to K (default 4, adapts down after a miss); one verify pass runs the fed token and the drafts with logits for each (on the device: the layer-major path, so each expert is read once for the whole pass); accepted drafts are handed out by `sample()`/`feed()` without more compute; on a rejection the recurrent state is restored and only the accepted tokens are run again | toy models, CPU engine and the shim (also with a 1-slot cache and the token-by-token prefill) | with drafts from a corrupted copy of the plain output (every 7th token wrong): 28 of 41 drafts accepted, 4 re-runs, ids identical to `--spec 0`, follow-up prefix reuse identical; prompt lookup on a repeating prompt: ids identical | yes, default `--spec 4` |
| 39 | prefill also checkpoints the state before the last special token near the end of the prompt (the assistant header) | toy model through the server and `bench.sh` | warm request reused 0 tokens before (the next turn re-renders the reply and diverged before the last prompt token); now 1672 of ~1690; warm TTFT 4.40 s to 0.31 s on the toy model | yes |
| 40 | n-gram/draft tensors or keys in the model files (the second shard) are listed at load | toy model (none present) | prints nothing on the toy model | yes; the data is not used until a dump shows its format |
| 41 | `run_round4.sh`: round 3 plus `--spec 0/4/8` on a rewrite-a-file prompt, short and after ~15k tokens, ids compared; reference ids with and without drafts | dry run on Linux | see HANDOFF | yes |

Not measured yet: the speedup. Expected (estimate, not measured): on prompts that copy text
(edits, code rewrites) acceptance is high and each verify pass of 5 tokens costs about the same
expert reads as one token when the experts overlap; on free text few drafts are proposed and the
cost is near zero. On Metal the verify pass uses the grouped GEMM while plain decode uses the
fast IQ4_XS GEMV; they round differently, so at near-ties the ids could differ from `--spec 0`.
Round 4 measures this (`spec_summary.txt`, `check_ref_metal*.txt`).

Failures this round:
- The first toy test expected prompt lookup to find drafts in a random toy model's output; it
  rarely repeats, so 0 to 4 drafts were proposed. Added `--draft-oracle` (drafts from a given
  list) to test acceptance and rejection at every position.
- With every 5th oracle token wrong, the wrong tokens always landed on the fed token, never on a
  draft, so nothing was rejected after the first pass. Changed to every 7th.
- A variable named `nv` shadowed the delta-net head count in the new logits code; the compiler
  caught the type clash, and a second use was fixed by reading the code.

## Round 5 (prompt kernels per chunk, still no Mac numbers)

Iterations 42 to 44. Goal: the per-token pieces of the layer-major prefill. In round 4 a 1024-token
chunk still issued about five delta-net launches per token per delta-net layer, seven attention
launches per token per attention layer, and one router, one expert-mix and one shared-gate launch
per token per MoE layer: about 1.3 million launches for a 15k prompt on this model (count from the
code, not measured). Each launch costs encoder time on the Mac; the Mac run says how much.

- 42 (kept): chunk kernels. `dn_scan` runs the gated delta rule over a whole chunk with each
  32-column slice of the state in threadgroup memory (state crosses device memory twice per chunk
  instead of twice per token); `dn_conv_seq`, `dn_qk_norm_seq`, `dn_unpack_seq` batch the rest of
  the delta-net; attention gets batched q/k norms, `rope_seq`, `kv_store_q8_seq`, and
  `attn_seq_partial` / `attn_seq_combine` (all query tokens of the chunk in one launch, 256 keys
  per threadgroup, token batches sized to a 32 MB partial buffer); `router_topk_seq`,
  `moe_combine_seq` and `add_sig_seq` do the MoE glue once per chunk. Launches per chunk drop to a
  few dozen per layer. On the toy models through the shim the logits are bit-identical to the
  round 4 path (300-token prompt, chunk 128, two attention key chunks, also with the partial
  buffer forced down to 1 token per batch). `--no-seq-kernels` restores round 4.
- 43 (kept): tiled prefill GEMM (`gemm_tile`): 32 rows x 32 tokens per threadgroup, each weight
  sub-block decoded once into threadgroup memory per 32 tokens, products on 8x8 f32 simdgroup
  matrices. Formats: F32, F16, BF16, Q4_0, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS (others keep
  `gemm_grp`). Used when a launch has 8 or more tokens per group on average, so MoE layers use it
  when experts get enough tokens (about 32 per expert at chunk 1024, top-8 of 256). Verify passes
  of speculative decoding keep the old kernel so they still match plain decode bit for bit.
  Toy logits differ from the old path by 8e-6 to 2e-5 relative (summation order), same greedy ids.
  The shim gained simdgroup-matrix emulation; `test_msl_logic` checks each tile decoder against
  the format's dot product. `--no-tile-gemm` restores the old GEMM.
- 44 (kept): `run_round5.sh` adds a cold-prefill A/B on the ~15k prompt: round 5, without tiles,
  without chunk kernels, and both off (= round 4), with generated ids compared.

Expected effect (estimate, not measured): the tiled GEMM removes most of the repeated weight
decoding, which was the largest compute cost of prefill; the chunk kernels remove launch overhead
and the per-token delta-net state traffic (about 1.8 TB over 15k tokens if it came from DRAM).
Attention still reads the whole KV prefix once per query token (about 1.1 TB over 15k tokens,
mostly from cache); query tiles that share key reads are the next step if the Mac shows it
dominating.

Failures this round:
- None of the new kernels failed their first toy comparison. One design bug was caught by reading:
  the batched unpack would have read past a row for layout 1 (no gate in the projection); it now
  skips the gate range there.

## Round 5 on the Mac (measured on the Mac, 2026-12-14)

- Every model run stopped at load: "missing token_embd / output / output_norm roles", 365 tensors
  unmapped. The real file is not the Qwen3.5-like layout the loader assumed (see round 6).
- `qe-gpu test` stopped at "no kernel router_topk" after the GEMV section. Fixed in round 6.
- GEMV on Metal, measured: 100 to 131 GB/s for most formats, Q6_K 65.8 GB/s, IQ4_XS 120.9 GB/s,
  IQ3_XXS 116.4 GB/s, IQ1_S 61.9 GB/s. All 22 formats match the CPU decoder (rel err below 2e-7).
- IQ4_XS expert shapes, measured: gate/up 512x2048 37.2 us (fast_r4), down 2048x512 31.7 us
  (fast_r4); dense 4096x2048 242 us (fast_r8) against 461 us for the plain kernel.

## Round 6 (the real Qwen4 layout, still no forward pass measured on the Mac)

The round 5 dump shows the real layout: 40 main layers plus one MTP block, 30 delta-net and 10
sparse-attention layers, 4 residual streams joined by gated read and write projections, an
n-gram memory table (10.7 GiB, IQ4_NL) added at layer 1, a fused delta-net projection
`attn_qkv_gate`, and indexer tensors on every attention layer. No `attn_norm`, `ffn_norm` or
`output_norm` exists.

- 45 (kept): loader and CPU/GPU forward for that layout. The math comes from public
  descriptions (NOTES.md). The MTP block is skipped. A toy GGUF with the real tensor names,
  shapes and metadata matches an independent numpy model: logits rel err 1.3e-6 (CPU) and 9.6e-7
  (device kernels on CPU threads), 0 greedy mismatches, prefix reuse correct.
  This shows the code matches the equations, not that the equations match the real model.
- 46 (kept): `router_topk` and `router_topk_seq` rewritten so no thread array is indexed by a
  runtime value; both share one function. `MetalCtx::pipe()` now prints the compiler's error
  text when a pipeline fails, so the next failure names its cause. The cause of the round 5
  failure is not known yet (no error text was printed then).
- 47 (kept): `qe ppl`: teacher-forced perplexity of a text. `ple_mode off` turns the n-gram
  memory off for diagnosis.
- 48 (kept): `tools/variant_search.py` and `run_round6.sh`. Each detail the public descriptions
  leave open is a tensor-map option; the search keeps a value only when it lowers perplexity on a
  fixed English paragraph. Random guessing over the vocabulary gives a mean NLL of 12.42, so a
  right reading stands out.

Failures this round:
- A text replace put a new member on a line of joined comments in `gpu_model.h`. Rewritten.
- The shell cannot reach Hugging Face (proxy 403); model cards were read through a web fetch.

## Round 6 on the Mac (measured on the Mac, 2026-12-14)

The run took about one minute; most steps stopped early.
- `qe-gpu test`: "kernel router_topk not found in the library". Cause: `src/metal_kernels.inc`,
  the generated copy of the Metal source, was committed in round 1 and never regenerated. A
  tarball gives every file the same time stamp, so make on the Mac saw it as up to date. Every
  Metal run in rounds 2 to 6 therefore used the round 1 kernels; no kernel added after round 1
  has ever run on Metal. The GEMV numbers from round 5 are from round 1 kernels.
- Every Metal model run stopped at "no Metal kernel dn_conv" (same cause), so the variant search
  produced nothing.
- CPU engine, default reading, 32 tokens of plain English: mean NLL 13.09 (perplexity 483,000),
  top-1 0.000, 17.7 s, peak RSS 6.9 GB. Random guessing gives 12.42, so some part of the layout
  is read wrongly. Which part is not known yet.
- The file was a different upload of the same architecture
  (Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ3_XXS).

## Round 7 (finding the wrong part, still nothing correct measured on the Mac)

- 49 (kept): generated sources (`metal_kernels.inc`, `tensor_map_def.inc`) live in `build/` only
  and are no longer in git. `tests/test_kernel_names.py` (part of make check) fails when a kernel
  the host asks for is missing from `kernels.metal` or from the embedded copy, or when a
  generated file appears in `src/`. `QE_METAL_WARNINGS=1` prints the Metal compiler's warnings.
- 50 (kept): diagnostic options for the CPU engine: `debug_layers N` (run only the first N
  layers, then the output mixer and head) and `debug_skip attn,delta,ffn,engram` (leave those
  sublayers out). The device path refuses them.
- 51 (kept): `tools/variant_search.py` searches by depth on the CPU engine (first 0, 1, 2, 4, 8,
  16 layers, then all), so a wrong detail early in the stack cannot hide right choices later.
  It also records a perplexity profile by depth and an ablation table for the best reading.
  `run_round7.sh` runs it, then compares Metal with the CPU engine on the best reading.

How to read round 7: with a correct reading, depth 0 (embedding straight to the head) should
already land well under 12.4, and NLL should mostly fall as layers are added. The first depth
where it jumps up points at the broken layer kind. In the ablation table, a sublayer kind whose
removal lowers NLL is read wrongly.

## Round 7 on the Mac (measured on the Mac, 2026-12-14)

All numbers from `results/round7_*` on the M6 Mac mini, Heretic v3 GSQ-RCO IQ3_XXS file.
- `qe-gpu test`: every kernel builds and runs on Metal now. One failure: `kv_store_q8` was not
  bit-identical to the CPU quantizer (fast-math division on the GPU; fixed in round 8).
- Mean NLL on 64 tokens of plain English (random guessing: 12.42): CPU defaults 12.678; best
  reading from the search 12.350 (CPU, 64 tokens), 12.399 CPU and 12.413 Metal (32 tokens).
  Metal and the CPU engine agree; both are near random.
- Depth profile: 0: 12.55, 1: 12.71, 2: 13.02, 4: 12.63, 8: 12.28, 12: 12.10, 16: 12.38, all: 12.35.
  Ablation: without attention 12.92, delta-net 12.85, ffn 12.65, n-gram memory 13.37.
- Text from a short prompt and a chat prompt: multilingual garbage.
- Speed on the wrong reading (not meaningful for the goals yet): decode 8.24 t/s at depth 0,
  8.34 t/s at depth 2000; prefill 11.71 t/s on 2544 tokens (token by token); peak RSS 7.44 to 8.24 GB.
- 52 (failed): the depth-wise search kept flips that moved NLL by less than the noise near random
  (for example q_gate split, rope_style adjacent). Round 8 searches at full depth only, with a
  0.05 threshold.

## Round 8 (three formulas fixed from public docs; nothing measured on the Mac yet)

- 53 (kept): delta-net output gate is `sigmoid(z)` on Qwen4-Exp, not `silu(z)` (NeMo AutoModel
  layer docs: the Qwen4-Exp delta-net uses a sigmoid gate where Qwen3.5 uses SiLU; Megatron-Bridge
  docstring "Keep the SiLU convolution while using a separate sigmoid output gate"). Option
  `dn_gate auto|sigmoid|silu`; auto picks sigmoid for qwen4* and silu otherwise. CPU and Metal.
- 54 (kept): n-gram memory gate is `sigmoid(signed_sqrt(<GroupRMSNorm(Wk e)_j, GroupRMSNorm(x)_j>
  / sqrt(C)))` (Megatron-Bridge `per_layer_embedding` docs). Was missing the signed square root.
  Option `eg_gate signed_sqrt|sigmoid`.
- 55 (kept): n-gram history restarts after the ple eos token (shifted lookups that cross it read
  the eos id; conv taps before the segment start read zeros), and the hash remainder follows
  signed int64 arithmetic with a positive remainder (NeMo AutoModel engram docs). Option
  `eg_eos reset|off`. The docs also confirm raw token ids (no vocabulary compression), bigram
  heads before trigram heads, an untied head, and dense attention up to 2048 + 3 tokens.
- 56 (kept): `kv_store_q8` and `kv_store_q8_seq` use exact division (`precise::divide`), so the
  Metal KV cache should match the CPU quantizer bit for bit. The test now prints how many codes
  differ if it still fails.
- 57 (kept): `run_round8.sh` measures the fixed defaults on CPU and Metal, then each fix undone
  alone and all three undone (the round 7 reading), then a full-depth search with a 0.05 threshold.
  The toy reference model (tests/test_cpu_model.py) follows the new formulas, with an eos inside
  the prompt; CPU, shim and split-file runs match it (rel err under 1e-5).
- 58 (kept, test change): with the new gate, one toy's speculative run left its last checkpoint
  one token later than the plain run (follow-up reuse 38 vs 37, same ids). test_spec now asks
  for at least the plain run's reuse and identical ids, which is what the user sees.

## Round 8 on the Mac (measured on the Mac, 2026-12-14)

- GPU tests all pass, including the KV quantizer fixed in iteration 56.
- Mean NLL on 64 tokens of the river prose (random guessing: 12.42): defaults CPU 8.10, Metal 8.19.
  Undoing one fix: delta-net gate 12.29, n-gram gate 9.08, eos reset 8.19; all three 12.78.
- Variant search best: NLL 2.56 (ppl 12.96, top-1 0.44) with `vhead_map tile` (the big step,
  7.76 to 2.71), `eg_where after`, `eg_dilation 1`, `rope_style adjacent`, `ssm_a a_log`.
  CPU and Metal agree on it (2.9943 vs 2.9942 on 32 tokens).
- Depth profile (NLL with only the first k layers): 13.6 at 0, about 12.4 to 12.7 up to 8,
  11.5 to 12.0 at 12 to 24, 7.5 at 32, 2.56 at 40. Ablation: without attention 3.80, without
  delta-net 12.92, without the MoE 9.26, without the n-gram memory 5.11.
- Generation still poor: a short prompt continued as a quiz ("______."), the chat prompt opened a
  think block and then looped. Speculative decoding accepted 21 of 27 drafts.
- Speed (Metal, IQ3_XXS): decode 8.93 t/s at depth 0 (peak RSS 6.93 GB), 8.66 t/s at depth 2000
  (7.19 GB); a 2544-token prompt ran at 12.4 t/s with decode 8.30 t/s (8.46 GB). 121 device syncs
  per token: the gated-residual math ran on the CPU, two syncs per layer.

## Round 9 (defaults from round 8, more checks, gated residual on the GPU; not measured on the Mac)

- 59 (kept): the round 8 best reading is now the default (`vhead_map tile`, `eg_where after`,
  `eg_dilation 1`, `rope_style adjacent`, `ssm_a a_log`). The toy reference model follows it.
- 60 (kept): `qe ppl` reports the best logit scale (a lost factor near the output shows as a best
  scale far from 1), NLL by position bucket (state or rope bugs grow with position), `--nll-out`,
  and `--chunk C`, which scores like a llama.cpp perplexity run for a direct comparison.
- 61 (kept): new map options for the search: `dn_beta 2sigmoid`, `dn_qscale off`, `dn_l2 off`
  (CPU only), `gr_reduce sum`, `out_reduce sum`, `hc_down_div 1`, and `debug_drop` (leave whole
  layers out). `variant_search.py --drop-n` scans each layer: a layer whose removal lowers the
  error is the next suspect.
- 62 (kept): `tools/find_reference.sh` looks for a local llama.cpp build. If found, the round
  compares its perplexity and greedy ids with ours (black box only, no code read or used).
- 63 (kept): the gated-residual read and write run on the device (four new kernels: per-stream
  norm, gates, mix, write). The streams stay in GPU memory; only the n-gram memory at layer 1 goes
  through the CPU. Toy model, shim device: same logits as the CPU path (rel err 1.8e-6 against the
  reference), syncs per token 13 to 6. Estimate for the real model: about 121 to about 42 syncs
  per token, and no host Q8_0 work for the 80 sublayer reads. Speed gain unmeasured.
  `--host-gr` turns it off. The toy model's rank went from 8 to 32 so the GEMV path is tested.
- 64 (failure, fixed): the first device version gave wrong logits on the toy model, because the
  GEMV kernels need input lengths in whole 32-value blocks and the toy rank was 8. The engine now
  checks this and keeps the CPU path when it fails.
- 65 (kept): prompt chunks run layer-major on the device for this model too. Before, the gated
  residual, the n-gram memory and the flat `[q|k|v|z]` projection sent every prompt token through
  the per-token path (round 8: 12.4 t/s on a 2544-token prompt). Now the gated residual runs per
  chunk (GEMMs for the down and up projections), the flat projection's z block is copied out for
  the chunk delta-net kernels, and the n-gram memory runs per chunk with one sync at its layer.
  Toy model on the shim: same greedy ids chunked and token by token. Real-model prompt speed is
  unmeasured; the round measures it at about 2000 and about 15000 tokens and compares the ids with
  a token-by-token run.
- 66 (kept): the n-gram memory's key and value projections (about 41 MB of BF16 weights read per
  token) moved from the CPU to the device: the table rows are gathered on the CPU when the token or
  chunk starts, the projections run as a GEMV or GEMM at its layer, and only the gate and the short
  convolution stay on the CPU. Same logits on the toy model.
- 67 (kept): decode now asks the expert cache for all 8 experts of a layer at once, so the misses
  of one layer are read by the I/O threads in parallel. Before, each miss was waited for before the
  next was requested (round 8 on the Mac: about 35 misses per token, 2241 misses in 64 tokens). Same
  ids on the toy model. Gain unmeasured.
- 68 (kept): decode time is split per token: time blocked on the device (with the device's own busy
  time from the command buffers), time blocked on expert reads, and the rest (host work while the
  GPU idles). `--profile-kernels` runs each kernel in its own command buffer and lists device time
  by kernel. Both go into the JSON and the round summary, so round 9 shows where the 110 ms per
  token of round 8 goes.
- 69 (kept, off by default): `--commit-every N` hands queued work to the GPU every N launches
  without waiting, so the GPU starts while the host still encodes the rest of the step (before,
  nothing ran on the GPU until each sync). Off by default because it is unmeasured on Metal; the
  round runs it once with N = 48 and compares ids and speed with the default.

## Round 9 on the Mac (measured on the Mac, 2026-12-15)

- Best reading: mean NLL 1.357 with `rope_style neox`, `ssm_a a`, `eg_where before`. CPU and
  Metal agree. The chat output with that reading was coherent; with the round 9 defaults it was
  still garbled, so those three defaults were the wrong part.
- Decode: 16.89 t/s, 59.2 ms per token = 43.7 ms blocked on the device (36.4 ms busy) + 13.4 ms
  expert reads + 2.1 ms host. 1367 launches and 42 syncs per token. `--commit-every 48`: 17.24
  t/s, same ids.
- Device time by kernel (profile mode, ms per token): gemv_q6_k 7.20, gemv_q8_0 5.03 (280
  launches), gemv_q5_k 3.61, iq3_s 2.27, attention 2.26, gated-residual norm 1.86, IQ4_XS 1.85,
  f32 1.59. Q6_K ran at about 67 GB/s against about 130 GB/s for the synthetic best.
- Prompt: 2544 tokens at 87.2 t/s (round 8: 12.4), peak 8.44 GB. The tiled GEMM had no IQ3 decoders,
  so the experts fell back to the grouped GEMM. The 15k-token prompt was stopped at 1800 s: the
  chunk attention kernel re-read every key per query and grew with the square of the length.
- Memory: 5.6 GB peak at decode, 8.4 GB at prefill.

## Round 10 (round 9 best reading as defaults, decode kernels, long prompts; not measured on the Mac)

- 70 (kept): the round 9 best reading is the default (`rope_style neox`, `ssm_a a`,
  `eg_where before`). The variant search now tries the old readings as alternatives. The toy
  reference model follows the new defaults; all toy tests pass.
- 71 (kept): three kernel changes for decode, each with a flag to turn it off:
  - Q6_K GEMV (`gemv_q6_k_fast_r2/_r4`): 16 lanes per 256-value block, 32-bit loads of the low and
    high bits, one scale per 16 values. Bit-for-bit sums against the scalar reference in the logic
    test. Estimate: Q6_K from about 67 to about 120 GB/s, about 3.5 ms per token less.
    `--no-fast-q6k` turns it off.
  - One-row GEMV (`gemv1_*`) for matrices with fewer than 4096 rows, so the 280 small Q8_0
    launches per token use 32 lanes per row instead of a full threadgroup per row block.
    `--gemv1-rows 0` turns it off.
  - Register-resident attention (`attn_flash`): one simdgroup holds the query heads of one KV head
    in registers, streams the keys of its chunk once with an online softmax, and writes the same
    partial results as the split-K kernel. Used for decode (chunks of up to 4 per threadgroup) and
    for prompt chunks (4 tokens per threadgroup, chunks of 2048 keys). Matches double precision
    within 3.4e-7 on the shim. Estimate: 15k-token prompt attention from about 39 minutes to about
    10 s. `--no-flash-attn` turns it off.
  - `--commit-every 48` is now the default (round 9: same ids, 2% faster).
- 72 (kept): tiled prompt GEMM decoders for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M,
  so the expert GEMMs in prompt chunks no longer fall back to the grouped GEMM. Each decoder matches
  the CPU dequantizer in the logic test. `qe-gpu test` times the new kernels against the old ones
  on Metal. The prompt now prints a time split (device, expert reads, host), and
  `--profile-prefill` prints device time by kernel per 1000 prompt tokens.
- Note: the fast Q6_K and one-row GEMV sum in a different order than the old kernels, so a greedy id
  can differ after many tokens on a near tie. The round compares ids for each change.

## Round 11 (expert reads overlapped with GPU work; not measured on the Mac)

- 73 (kept): decode hands the cached experts and the shared expert to the GPU before waiting for
  missing experts, then runs the missing ones as a second launch; sums unchanged (router order).
  Missing experts jump ahead of prefetch guesses in the read queue. Toy models on the shim: same
  logits. Estimate: hides part of round 9's 13.4 ms per token of expert reads. Unmeasured.
- 74 (kept): short run script by default (`run_round11.sh`, FULL=1 for the long steps).

## Round 10 measured on the Mac (Claude Code session on the Mac mini, IQ3_XXS model)

- Chat output reads well with the round 9 best defaults.
- Decode 18.0 t/s (55.6 ms per token: device wait 39.8 ms, expert reads 13.6 ms). Q8_0 GEMVs 18%
  of device time, Q6_K 11%.
- Prompt 120 t/s at about 3.2k tokens. Attention 47% of prompt device time, delta-net scan 13%.
- Peak RSS 8.3 GB at 3.2k, 5.6 GB in decode. The 15k prompt was not run.
- Chunked and token-by-token ids differ at token 25 of 32 (likely a near tie, open).

## Round 12 (prompt kernels on the matrix units, decode launches; not measured on the Mac)

- 75 (kept): prompt attention on simdgroup matrices (`attn_mma`): 16-key tiles read once per
  threadgroup for all query heads of a KV head and 4 or 8 tokens, online softmax per tile, same
  partial output as the round 10 split-key kernel. Shim: rel err 3e-07 to 8e-07. Unmeasured.
- 76 (kept): delta-net prompt scan with the 128x8 state slice in registers (`dn_scan_reg`), 4 lanes
  per column, shuffles instead of threadgroup memory. Shim: same output and state (1e-07). Unmeasured.
- 77 (kept): prompt GEMM tiles 64x32 and 64x64 with coalesced stores (`--tile-shape`). Shim: 3e-07.
- 78 (kept): decode Q8_0 GEMV with 8 lanes per block and split-K for short wide matrices. Shim: 1e-07.
- 79 (kept): the gated-residual post step fused into the next layer's norm (one launch less per
  layer). Toy models: same logits.
- 80 (kept): Metal pipelines report their thread limit; the engine falls back from 8 to 4 tokens
  per attention threadgroup, then to the old kernel, if a pipeline cannot run 256 threads.
- 81 (kept): `run_round12.sh` compares each change against its flag-off path.

## Round 13 (decode without per-layer round trips; not measured on the Mac)

- 82 (kept): device events (`Device::gpu_signal/gpu_wait/host_wait/host_signal`; Metal shared
  event, spin wait on the host). With `--event-moe` a decode token is encoded one layer ahead and
  handed over as it goes; the only full wait is the token's end. Each MoE layer: router, signal,
  shared expert, wait, cached experts, wait, experts that were still loading. Expert GEMVs skip a
  matrix whose offset is ~0, so the two passes need no new grid sizes. Shim toy models (flat and
  real, with and without the tiny cache, with and without overlap): same logits as the default.
  Estimate: removes up to 39 of 40 command-buffer round trips per token. Unmeasured.
- 83 (kept): `run_round13.sh` writes one summary file with every number and any failed step, and
  a TARGETS block (decode over 30 t/s, 15k prompt at 600 t/s or more, 64k context decode, peak RSS
  under 10 GB). The 15k prompt is now part of the short run.
- 84 (kept): full unrolling on the register-array loops of attn_mma and dn_scan_reg (the Mac session
  found that without it, per-thread arrays spill to memory). Shim tests unchanged.

## Round 14 (long prompts read each expert once per span; not measured on the Mac)

- 85 (kept): layer-major spans (`--super-chunk 8192`, on by default). Every chunk of a span goes
  through a layer before any goes through the next, so a layer's experts (about 300 MB) stay in the
  cache across the span's chunks. Estimate for a 15k prompt: expert reads drop from about 15 passes
  over most of the 12 GB of experts to about 2. Only the streams and the host-written rope and
  n-gram rows live for the whole span; buffers are swapped to views per chunk (`DBuf::base`).
  Shim toy models (real and flat, cache on and off): same logits and ids as chunk by chunk.
- 86 (kept): `--live FILE` writes generated text token by token; run scripts point every step at
  `results/<round>/live.txt` (link `results/live.txt`).

## Round 15 (prompt GEMMs on Metal 4 tensor operations; not measured on the Mac)

- 87 (kept, off by default): `--tensor-gemm`. Prompt GEMMs with a group of at least 16 tokens
  (`--tensor-gemm-min`) run `gemmm_<type>`: 64 weight rows x 64 tokens per threadgroup, weights and
  activations dequantized to half in threadgroup memory, one matmul2d per 64 inputs into a float
  cooperative tensor. Lives in kernels_mpp.metal, compiled as a second library (Metal 4.0) on first
  use; a failed compile prints `metal: optional tensor-op kernels unavailable: <error>` and the old
  tiles run. The Claude Code session's round 10 experiment with this API measured about 340 t/s
  for 3.2k-token prompts (vs 120 t/s); this kernel is unmeasured. The shim cannot run it, so the
  GPU test now compares gemmt_, gemmtw_ and gemmm_ against the CPU reference and times them.

### Round 12 measured on the Mac (Claude Code session, IQ3_XXS model)

- Quality: GPU perplexity nll 1.0096 (ppl 2.74, top-1 0.739). Chat output correct.
- Decode 18.53 t/s (54.0 ms a token: 37.5 waiting on the device, 32.4 device busy, 14.1 expert
  reads, 2.3 host; 1333 launches and 42 syncs a token). 256 tokens: 18.15 t/s, 7.75 GB.
  At 2000 tokens of context 17.83 t/s.
- Prompt of 3184 tokens: 66 t/s with 64x64 tiles (new default, a regression), 161 t/s with 64x32
  tiles, 160 t/s with the old tile, 118 t/s for the round 11 settings.
- 20744-token prompt: 56 t/s (1024 chunks, 8.31 GB), 41 t/s (4096 chunks, 6.99 GB). Decode after
  it 10.25 and 9.09 t/s: device time grows about 36 ms a token, 3.6 ms per attention layer.
- Largest decode kernels (ms a token): q8_0 GEMV 4.92, Q6_K LM head 3.84, iq3_s 3.28, q8_0 x4
  2.71, gated-residual post norm 2.60, q5_k 2.54. Largest prompt kernels (ms per 1000 tokens):
  q5_k GEMM 3319, q8_0 2838, iq4_xs 2230, q4_k 1313, attention 622.

### Iterations 88 to 91 (round 16, unmeasured on Metal)

88. Tile shape 1 back as the default (64x64 tiles likely spill 16 accumulators).
89. `--moe-span 2048`: prompt MoE over span groups of 2048 tokens. The layer runs in two parts per
    chunk (up to the MoE input, then after the MoE), with one MoE batch for the whole group between
    them. Shim tests match per-chunk results (rel err under 1.4e-4, no greedy mismatches).
90. Decode attention on the matrix-unit kernel attn_mma4 (64 keys per threadgroup, 4 simdgroups)
    instead of flash, whose register arrays likely spill at head dim 256. Same ids on the shim.
91. Decode gated-residual norms with 256 threads a row (gr_norm_w, gr_post_norm_w). They ran as
    4 lone simdgroups per launch; 2.6 ms a token on the Mac.

### Iterations 92 and 93 (round 17, unmeasured on Metal)

92. The GGUF carries one MTP block (blk.40: an attention layer with its own MoE, plus nextn.eh_proj,
    enorm, hnorm and its own stream read hc_head_*). The CPU engine now runs it as a draft source
    under 14 readings of its wiring, and `qe mtp-test` reports how often each reading's draft
    equals the model's next greedy token. The main model can run on Metal meanwhile. Toy model:
    runs on the CPU and the shim with the same results. A reading near 0.6 to 0.8 agreement would
    make MTP speculative decoding the next decode step.
93. Per-token bytes of the real model (round 9 dump): about 2.25 GB a token: LM head 417 MB, delta-net
    and attention projections about 840 MB, gated-residual matrices 360 MB, routed experts about
    330 MB, shared experts 134 MB, routers 86 MB. At the GPU test's 131 GB/s that is about 17 ms a
    token (an estimate), so 30 t/s needs the device at about 20 ms and the expert reads hidden.

### Round 13 measured on the Mac (Claude Code session, IQ3_XXS model)

- Decode 19.48 t/s cold (51.3 ms: device wait 34.9, busy 29.9, expert reads 14.3, host 2.2; 1333 launches, 42 syncs).
  Event hand-over (--event-moe) 18.84, slower (device busy 52.5). Round 11 decode kernels 19.86.
- Prompt at 3184 tokens: default (64x64 tiles) 71.85 t/s, 32x32 tiles 221.68 (best), round 11 kernels 132.17,
  4 key heads per matrix 73.14, no matrix-unit attention 60.21. 15k prompt: 65 t/s (318 s), decode after it 8.71.
- 64k context works: decode 5.6 t/s at 64000 (179.8 ms: device busy 142.1, expert reads 28.2). Peak 7.89 GB.
- Decode after a 3k prompt about 15 t/s, expert reads 25 ms against 14 cold. All id checks same ids.

### Iteration 94 (round 18, unmeasured on Metal)

- 32x32 prompt tiles are the default again (--tile-shape 0): 222 t/s against 72 measured in round 13.
- After a prompt of 64+ new tokens the expert cache caps every entry's score at a quarter access
  (--no-prefill-demote turns it off). Reason (a guess from the cache rules, not measured): prompt
  experts gather many accesses, and a next-layer guess in decode only takes a slot ranked below half
  an access, so after a prompt the guesses found no slot and the reads went one by one.
- run_round18.sh drops the measured event hand-over and round 11 kernel runs, and decodes 128 tokens
  after each prompt to show the effect.

### Round 14 measured on the Mac (Claude Code session, IQ3_XXS model)

- Decode 18.8 t/s at short context, 17.8 t/s over 256 tokens, 5.5 t/s at 64k context. Peak 8.33 GB.
- Layer-major spans raise expert reads after a prompt: 24.9 ms a token against 14.7 without them,
  37.8 against 16.5 after 15k (round 18 demotes prompt experts for this). 32x32 tiles 223 t/s.
- All id checks gave the same ids.

### Iterations 95 and 96 (round 19, unmeasured on Metal)

- 95: decode attention at long context. New kernel attn_dec: a simdgroup takes one key chunk and
  works through it 32 keys at a time; each lane scores its own key for all 8 query heads of the kv
  head (no cross-lane sums per key), one simd_max per head per block, values by shuffles with each lane
  owning 8 output dims. Keys split into about 256 chunks per kv head (--dec-splits, 0 = round 16
  kernels). Reason (estimate): at 64k the old kernels did 8 simd_sums per key or kept 1 of 4
  simdgroups busy; 64k decode was 5.5 t/s with 142 ms a token of device time. Kernel test matches
  the reference at chunks 32, 64, 96, 160 and 320 (max rel err 6e-7).
- 96: --concurrent (off by default): decode launches run in a concurrent encoder with a buffer
  barrier before each, except launches marked independent (k and v projections, k norm and rope,
  delta-net gate projections, shared expert up and gate, next-layer router). The shim runs held
  launches in reverse order to catch a wrong mark: a deliberately wrong mark changed the ids, the
  real marks did not.
- `qe run --ids-file` for prompts too long for the command line. run_round19.sh adds a real
  60000-token prompt with 64 decode tokens after it, and puts the 64k numbers first.

### Round 17 measured on the Mac (Claude Code session, IQ3_XXS model)

- Decode 20.3 t/s short, 12.3 t/s at 15k (matrix-unit attention; flash 10.6), 8.7 t/s at 64k
  (115 ms a token: device busy 80, expert reads 28). Peak 8.0 GB. Perplexity nll 1.0115 on Metal.
- Tensor-op prompt GEMMs (--tensor-gemm): GPU test about 6 TFLOP/s against 0.35 for the simdgroup
  tiles, rel err 3e-4, same ids on every check. Prompt 369 t/s at 3.2k and 251 t/s at 21k with
  --tensor-gemm --moe-span 4096 (default path 246 and 204). At 21k: 83.7 s, device 68.3, host 11.7.
- MTP draft block: best reading agrees with the model's next token 45% of the time (model top-1 on
  the text 62%). Next-layer expert guesses: top-8 recall 0.61, top-12 0.72.

### Iterations 97 to 99 (round 20, unmeasured on Metal)

- 97: tensor-op GEMMs on by default (--no-tensor-gemm), from 32 tokens per expert, MoE spans of 4096
  prompt tokens (all measured better in round 17).
- 98: --tensor-attn: prompt attention on tensor operations (kernels_mpp_attn.metal, its own library
  so a compile failure leaves the GEMMs). 8 query tokens x 8 heads = 64 rows per threadgroup, 32
  keys per tile, S = Q K^T and O += P V as half-input matmuls with float accumulators, online softmax
  on one thread per row. The accumulators' element-to-row layout is not documented; the kernel reads
  it by loading a table of row numbers into an accumulator. qe-gpu test checks the first and last
  prompt token against the CPU and times it next to attn_mma8. Off by default until measured.
- 99: prompt attention picks longer key chunks while at least 256 threadgroups stay (--attn-tgs 0 =
  fixed 2048-key chunks). At 60k context the fixed chunks gave 30 partial results per token and head
  and batches of about 64 tokens; one or two chunks give batches of 1024 or more. Shim ids unchanged.
- tests/test_kernel_names.py no longer overwrites build/metal_kernels.inc (it dropped the optional
  libraries' sources) and knows template instance names.

### Iteration 100 (round 21, unmeasured on Metal)

- The user reports MoEShift at about 20 t/s decode at 64k on the same Mac; ours was 8.7 in round 17
  (115 ms a token: device busy 80, expert reads 28).
- Expert reads go through the OS file cache by default (--no-page-cache = F_NOCACHE as before). Reason
  (estimate): about 35 misses a token at 1.2 MB each, and many are experts our cache evicted a few
  tokens earlier. From the file cache a read is a copy from RAM (about 0.1 ms) instead of an SSD read
  (about 0.4 ms each, measured as 14 ms a token for 35). The file cache is reclaimable memory the OS
  keeps outside the process, so peak RSS is unchanged. Same bytes, so ids cannot change.
- run_round21.sh runs the bypass variants first (before other runs fill the file cache), an 8 GB
  expert cache (`--expert-cache-gb 8`, peak must stay under 10 GB; round 17 peaked at 8.0 GB with the
  automatic size), and vm_stat before and after for the system file cache size. Round 20's speed runs
  no longer use per-kernel profiling (it added about 10 s of host time at 21k tokens).

### Round 18 measured on the Mac (Claude Code session, IQ3_XXS model)

- Decode 21.93 t/s (45.6 ms: device wait 29.0, busy 24.2, expert reads 14.5), 256 tokens 20.98.
  At 15k (fake cache) 13.00 t/s (busy 36.0, expert reads 33.7); at 64k 9.22 t/s (108.4 ms: busy 73.5,
  expert reads 27.3). Peak 8.17 GB.
- Prompt 376 t/s at 3181 tokens and 264 t/s at 21020 (tensor-op GEMMs, MoE spans of 4096). Decode
  after a 3k prompt 18.7 to 20 t/s: demoting the prompt's experts worked.
- Decode device ms a token: Q6_K LM head 3.01, Q8_0 one-row GEMV 2.82 (200 launches), IQ3_S 2.40,
  Q5_K 2.22, IQ4_XS 1.71, Q8_0 x4 1.50, f32 one-row GEMV 1.46 (119 launches), delta-net step 1.20.
- All id checks gave the same ids.

### Iterations 101 and 102 (round 22, unmeasured on Metal)

- 101: attn_dec2, the 64k decode attention with staged keys. attn_dec had each lane read its own
  key row, so one load touched 32 rows 512 bytes apart. attn_dec2 copies a 32-key block into
  threadgroup memory 128 bytes of a row at a time (one contiguous read per instruction, rows padded
  to 33 words against bank conflicts), then scores as before. The sums run in the same order: the
  shim gives partials equal to attn_dec's bit for bit. Default (--dec-kernel 1 = attn_dec). qe-gpu
  test now times both at 300, 15000 and 65536 keys.
- 102: --prefetch-k N (next-layer guesses per MoE layer, default 8) and --prefetch-queue N (guesses
  waiting to be read, default 2). Round 17's guesses: top-8 recall 0.61, top-12 0.72.

## Rounds 19 and 22 measured on the Mac

- Round 19: 64k decode 12.5 t/s (split kernel; 79.8 ms: busy 44.9, expert reads 27.7), 1024 chunks
  12.8, round 16 kernels 9.1, flash 5.6. After a real 60k prompt: decode 11.7 t/s, prompt 125 t/s.
  Short decode 22.2 t/s. Peak 7.98 GB.
- Round 22: 64k decode 12.7 t/s with the round 19 kernel; staged keys (attn_dec2) 12.2, so slower:
  kernel test at 64k keys 20.8 ms over 10 layers for attn_dec, 24.1 for attn_dec2. File cache for
  expert reads, 12 guesses and 6 waiting guesses: no gain. 8 GB expert cache: slower (9.8 t/s at
  64k). Real 60k prompt: 136 t/s, 252 t/s with --tensor-attn, same ppl 2.74 and same ids. After
  it, decode 9.8 t/s (expert reads 45 ms). Short decode 22.5 t/s. Peak 7.56 GB.

## Round 23 measured on the Mac

- Warm 64k decode (256 tokens, fake 64k cache): 14.81 t/s, 67.5 ms = device busy 47.7 + expert reads
  12.2; expert hit rate 95.4% (83.8% over 32 tokens). Short 64k runs 12.0 to 12.5 t/s.
- After the real 60k prompt: 11.09 t/s (busy 48.1, expert reads 34.7). 60k prompt 251.3 t/s.
- Speculative decoding (prompt lookup) at 64k: 9.06 t/s vs 11.1 plain (verify passes cost more
  attention than drafts save); long short-context decode 17.5 vs 16.0. Kept off.
- Short decode 22.1 t/s; prompt 3.2k 373 t/s; peak 7.59 GB; ppl 2.74.
- Kernel test at 64k: attn_dec 22.1 ms per 10 layers, attn_dec2 24.4.

## Iterations 147-148 (round 60, code only): fewer decode launches

- Each of the 81 gated-residual reads in a decode token was five dependent launches (norm, down
  GEMV, gate, up GEMV, mix). Round 49 put the Q8_0 gated-residual GEMVs at 4.8 ms of 36.4 ms device
  time, about 60% of what their 365 MB a token would take at full bandwidth (estimate).
- 147: `--gr-upmix 1` (decode only, Q8_0 up matrix): one kernel, gr_upmix_q8, computes the silu
  gate inputs, the n up rows of one output column and the stream mix, and writes the write gates.
  Each row's sum is formed in the same lane and block order as gemv_q8_0_fast, so the sums match.
  162 fewer dependent launches and no G round trip a token. Toy "real" model with a Q8_0 up matrix
  (new test switch QE_TOY_HC_UP=q8), shim with the normal and the 1-slot cache: logits bit-identical
  to the three-launch path, same 24 ids. Off until measured; run_round60.sh times it at 64k and
  compares the decode choices. Estimate, not measured: 0.5 to 1.5 ms a token.
- 148: `--pair-gemv 1` (decode): this layer's router and the guessed next routers run as one launch
  (grid z picks the matrix, rows of pred_logits_ by E), and the shared expert's gate and up run as
  one launch into the shared row of hg_, and the expert combine and the shared expert's add run as
  one launch (moe_combine_sh, same operations in the same order). Each row is summed by the same
  kernel as before. About 120 fewer launches a token at 40 MoE layers. Toy on the shim (normal cache, 1-slot cache, --prefetch2 2,
  with and without --gr-upmix): logits bit-identical, same ids. Off until measured; round 60 times
  both flags together at 64k.
- 149: `--dn-fuse 1` (decode): each delta-net step ran unpack, conv, q/k norm, step and gated norm
  as five launches. dn_conv_qk does unpack + conv + q/k norm (one simdgroup per q/k head reads the
  projection through the unpack mapping, convolves its channels and normalizes them with the same
  lane-strided sum), dn_step_gate does the step and the gated norm (one threadgroup per v head, its
  outputs in threadgroup memory, the norm sum in the same lane order). About 90 to 120 fewer
  launches a token at 30 delta-net layers. Five toy models (flat, grouped z, flat qkvz, Q8 and F16
  hyper-connection up) on the shim: logits bit-identical, same ids. Off until measured; round 60
  times it with the other two flags at 64k.
- Round 60 also profiles a 20-token turn after a real 16k prompt by kernel.

## Iteration 150 (round 60 measured, round 61 final)

- Round 60 on the Mac: 64k decode 22.9 / 22.4 t/s (busy 32.2 ms, reads 9.5 ms a token). With
  `--gr-upmix 1 --pair-gemv 1`: 1049 launches instead of 1328, same choices, 22.4 t/s: no gain, kept
  off. `--prefill-overlap 1`: same ids at 16k, ppl 2.74 (nll 1.0082), 16k +20-token turns 0.66 to 0.68 s
  against 0.70 to 0.77 s; OpenBot turns mostly 0.02 to 0.2 s faster, one 92-token turn slower
  (2.54 s against 1.53 s, device wait 1.80 s: likely noise, rechecked in round 61). Made default.
- 20-token turn at 16k by kernel (profile mode): prompt matmuls take most of the device time
  (Q8_0 gated-residual 23%, IQ3_S 18%, Q5_K 14%, IQ4_XS 9%).
- Peak RSS 9.60 GB (OpenBot server), test_agent 13 of 13, protocol 43 of 43.
- Round 61 (final defaults): 64k decode 22.2 / 21.6 t/s, with the optional launch flags 22.3 (989
  launches, same choices); OpenBot turns 0.78 to 1.5 s, 640 new tokens 3.17 s; 16k +20-token turns 0.65
  to 0.74 s, same ids on a rerun; ppl 2.74; peak 9.59 GB; test_agent 13/13; protocol 43/43.

## Iteration 146 (round 60, code only): the shared expert runs while the host routes

- Round 59 was stopped after about 6 minutes at the user's word (Mac in use), with no summary.
- In a short prompt chunk each MoE router sync left the GPU with no work, and the next buffer
  started 1.5 to 2.5 ms after hand-over (round 58). Decode avoids this by queueing the shared
  expert after a mark and spinning only to the mark, so the GPU computes while the host routes.
  `--prefill-overlap 1` does the same for prompt chunks when spin is on: same kernels on the same
  inputs, queued before the routed experts instead of after. Toy "real" model on the shim, with the
  normal and the 1-slot expert cache: same ids and follow-up reuse as without it. Off until measured;
  run_round60.sh compares it on OpenBot and 16k turns. Estimate, not measured: most of a short
  turn's 0.2 to 0.3 s of start-up gaps.

## Iteration 145 (round 58 measured; one-pass tail on by default in round 59)

- OpenBot short turns (17 to 38 new tokens): one pass 0.77 to 1.42 s against 0.89 to 1.74 s with three
  passes; syncs 126 to 42 and command buffers about 250 to 82 a turn; start-up gaps 0.28 to 0.19 s.
  Device busy unchanged (0.4 to 0.5 s). 16k agent turns: same ids with and without it (4 replies);
  +30 new 1.26 against 1.29 s, +300 new 2.65 against 2.75 s; one +20 turn took 1.57 s with 1.1 s of
  gaps (0.67 s without), unexplained, round 59 repeats the run. ppl 2.74 (nll 1.0082, unchanged).
  Passes the quality gate, so `--tail-merge 512` is the default from round 59 (`--tail-merge 0` is
  round 57).
- `--prefill-bridge 1` gave no gain on short turns and made a cold 16k prompt 62 s against 34 s
  (gaps 25 s): the event wait at the end of a big buffer stalls the queue. It stays off.
- 64k decode 20.7 and 20.5 t/s (busy about 37 ms). A system process ran at 46% CPU at the start and
  end of the run; round 59 names it in full.

## Iteration 144 (round 58, unmeasured on Metal): a short agent turn in one pass

- A turn's prompt used to run as three passes: the tokens up to the assistant header (checkpoint for
  a reply that changes), the header (checkpoint before the last token), then the last token on the
  decode path. Each pass is about 42 host syncs at the MoE routers. `--tail-merge N` runs a tail of
  up to N tokens as one pass, last token included: the delta-net kernels keep the conv and S state
  after the two picked tokens in the verify slots (`keep_slot`, bit 31 of the keep word), the n-gram
  ring is read from the host copy, and both checkpoints come from those slots. Logits are computed
  for the last row only. If the header checkpoint would leave the n-gram ring's reach, the old path
  runs instead. Toy "real" model on the shim: syncs 18 to 6 for a 21-token prompt, same greedy ids
  as the CPU and the shim without it, logits rel diff 2.2e-6; follow-ups reuse through both
  checkpoints with the same ids.
- `--prefill-bridge 1` (Metal only): at each prompt sync the buffer ends with a wait on an event the
  host opens only after it commits the next buffer, so the GPU sits waiting instead of idling
  between buffers (decode does this already with its MoE events). Falls back to a plain flush on the
  shim, so untested until the Mac runs it.
- Both off by default until round 58 checks them: same ids, ppl, the agent test. Estimate, not
  measured: a 20-token OpenBot turn should drop from about 126 syncs to about 42 and lose most of its
  0.2 to 0.6 s of start-up gaps.
- test_spec required re-runs on every engine, but the shim keeps the delta-net state for every draft
  since iteration 120 and needs none, so it failed on the old code too. Re-runs are now required on
  the CPU only.

## Iteration 143 (round 57 measured)

- 64k decode 20.9 to 21.1 t/s, first and last (47.5 ms: device busy about 36, reads about 10), 42
  syncs and 92 buffers per token, start-up gaps 2.3 ms per token. No thermal warnings.
- OpenBot turns of 17 to 24 new tokens 0.87 to 1.66 s. One 1.22 s turn: device busy 0.50 s, host
  waits 1.12 s, start-up gaps 0.62 s over 249 buffers and 126 syncs. In prompt passes each gap is
  1.5 to 2.5 ms against about 25 us in decode: the GPU runs dry at every router sync.
- 16k turns: +30 new 1.39 s, +300 new 2.84 s. Cold 16k prompt 30.2 s. ppl 2.74, agent 13/13,
  protocol 43/43, peak 9.50 GB.

## Iteration 142 (round 56 measured; round 57 is a measuring round)

- Round 56 on the Mac, no failed steps. 64k decode 21.6 t/s (46.3 ms: device busy 35.6, reads 8.8),
  against 23.1 in round 55 (busy 32.0). Agent turns after a real 16k prompt: +30 new 1.24 s with
  prefill spin against 1.27 s without; +300 new 2.72 s against 3.69 s (same ids). OpenBot turns of
  17 to 37 new tokens 0.89 to 1.37 s, 92 new 1.7 to 1.9 s, 640 new 3.1 to 4.1 s; new chat from the
  SSD store 1.66 to 1.77 s; side request 1.4 to 1.6 s; repeat 0.21 to 0.30 s. Reasoning restored 9
  times when not sent back, with the same turn times. With the next turn's opening tokens fed while
  idle, turns had 5 fewer new tokens (19 against 24), with no clear time change. ppl 2.74, agent
  13/13, protocol 43/43, peak 9.61 GB.
- The 64k drop is all device time, and the decode code did not change in round 56 (prefill spin
  only touches prompt chunks). The Mac had just been used for a game. Round 57 runs 64k decode first
  and last, and with spin off, to tell the machine from the code.
- A short turn's second is still unexplained: in round 55 the host waited on the device 0.66 s while
  the device was busy 0.34 s. Round 57 adds device start-up gaps: for each command buffer, the time
  from its hand-over (or the previous buffer's end) to the GPU starting it. It also adds buffer and
  sync counts per prompt (server log, timings) and per decode token (`qe run`).
- The user's request log was full of the stub test's requests (round 56 summary: 25 lines at one
  second, ttft 0). The test servers now run with `--no-request-log`.

## Iteration 141 (round 56, code only): the next turn's opening tokens run while the agent works

- A reply that ends at the model's end token is always followed by the same template text: the end
  token, a newline, `<|im_start|>`, then `tool` and a newline after a tool call (`user` after an
  answer). The server now feeds those tokens once the reply is sent, while the agent runs its tool
  or the user types (`--no-prefeed` turns it off). A checkpoint at the reply's end comes first, so a
  next prompt that goes another way resumes there as before. A request that arrives stops it between
  tokens (worst case it waits for one token's decode step). The text the model sees does not change;
  the fed tokens are computed one by one, as a reply's own kept tokens have been since round 53.
  Estimate: 5 tokens fewer in each turn's prompt pass, about 0.1 to 0.2 s of a 1 s turn; unmeasured
  on Metal. Stub server: every turn reuses them (cached counts up by the fed tokens), all checks ok.

## Iteration 140 (round 56, code only): short prompt chunks sync as decode does

- An agent turn's prompt chunk (up to 512 tokens, `--prefill-spin N`, 0: off) has one full host
  round trip at every MoE router. These chunks now hand each layer to the GPU once it is encoded and
  spin on a device event at each sync instead of a completion wait, as decode has done since round 37
  (round 39 Mac: decode 22.1 to 23.9 t/s from that change, same ids). Only when the host waits
  changes, so results are the same. Estimate: a few ms to tens of ms off a 24-token turn's 0.8 s;
  unmeasured on Metal. Shim: logits bit-identical with and without it on the three glue models.

## Iteration 139 (round 56, code only): clients that drop earlier reasoning

- A client that sends `chat_template_kwargs.preserve_thinking: false` makes the template drop the
  reasoning of every turn before the last user message. Each new user message then departs from the
  live tokens at the first earlier reply, and the whole history after the system prompt is computed
  again. The request log now names this case. `--preserve-thinking always` keeps the reasoning (the
  template's default) whatever the client asks; off by default, because it changes the prompt the
  client chose. Protocol test on the stub: with the client's false the history is dropped (689 of 744 cached), with `always` it is reused (744 of 744); both log the case.

## Iteration 138 (round 56, code only: the user is using the Mac): agents that drop the reasoning

- The user tested the latest build with a real agent at about 20k context: turns still feel slow.
  The OpenBot test sends each reply back with its `reasoning_content`. Many OpenAI-style clients do
  not (Pi sends it back only with its Qwen thinking format; some send it as `<think>` text in the
  content). The template keeps earlier turns' reasoning (`preserve_thinking` on), so such a turn is
  rendered with an empty think block. The prompt then leaves the live tokens at the reply's first
  token. The reply, its tool calls and everything after them were computed again on every turn
  (stub test: 720 of 776 tokens reused, against 776 when the reasoning comes back).
- 138a: the server keeps the replies it generated (reasoning, answer text, calls with arguments in
  compact JSON, the last 256). An assistant turn that comes back with no reasoning, and whose text
  and calls match a generated reply, gets that reply's reasoning before rendering. Arguments are
  compared after a JSON round trip, so a client that re-serializes them still matches. The prompt is
  then the one a client that replays reasoning sends, the model sees its own earlier reasoning as
  the template intends, and the reply is reused. `--no-restore-reasoning` turns it off.
- 138b: an assistant turn whose content starts with `<think>...</think>` (reasoning sent back as
  text) has that part moved to the think block.
- 138c: one line per request is appended to `~/.cache/qe-requests.log` (moved to `.1` past 4 MB;
  `--request-log F`, `--no-request-log`). It is the server's stderr line plus when the answer
  started after the reasoning, the reasoning token count, the total time, and any restored turns.
  Pasting its last lines shows where real agent turns spend their time with no extra run.
- `tests/test_openbot.py --no-reasoning-back` sends turns back the way Pi does without the Qwen
  format.
- Checks: test_server.sh (stub): reasoning not sent back restored, 776 reused of 720 + 56 (720
  with `--no-restore-reasoning`); arguments re-serialized with indents still match; reasoning sent
  inside the content moves to the think block; the restore is logged.

## Iteration 137 (round 55 measured; round 56 change unmeasured on Metal): tool calls stream as they form

- Round 55 measured: idle read-ahead gave no gain. With it on, OpenBot turns took 0.97 to 3.49 s,
  against 0.85 to 3.00 s with it off. The 16k agent turns took 1.27/2.74 s with it on and
  1.32/2.82 s with it off. The ids were the same. The OS file cache kept only 333 to 576 MB of the
  2 GB asked for, and decode left only 0 to 2% of the experts not in a slot in the file cache. The
  option stays off.
- The 6.5 GB expert cache was slower: 19.2 t/s (reads 14.2 ms). The default stays at 7.0 GB.
- 64k decode was 23.1 t/s (43.3 ms: device 32.0, reads 9.3). Prompt speed was 405 t/s at 60k and
  562 t/s at 16k. ppl 2.74, restores bitwise, agent 13/13, server peak 9.59 GB (9.63 with
  read-ahead).
- Decode after the 60k prompt was 18.0 t/s, against 20.7 in round 54. That run had the 2 s pauses
  and read-ahead on, and this number has moved between 18 and 21 across rounds. It is not
  established as a regression.
- Where the first token's time goes, server side, in a 24-token OpenBot turn at 16k: the prompt's
  batched part 0.74 to 0.82 s (device busy 0.34, host waits on the device 0.66, of which expert
  reads 0.10 to 0.14), the last token 0.04, checkpoints 0.01 to 0.02. Parsing, tokenizing and
  store were 0.00 to 0.02, except store restores from the SSD (0.04 to 0.16).
- The client saw 1.1 to 1.9 s more than that on turns that start with a tool call (A1.2 2.11 s,
  server 0.86; A2.1 2.74 s, server 0.80; A3.1 3.06 s, server 1.52). The gap matched the time to
  generate the call. The server sent a call only once `</tool_call>` was read, so a reply that
  opens with a call showed nothing until the call was complete.
- 137: streamed tool calls arrive as OpenAI streams them. The first piece (index, id, type, name,
  empty arguments) is sent once `<function=name>` is read. Each parameter's text is added to
  `arguments` once its `</parameter>` is read, and `}` comes when the call ends. The joined pieces
  equal the finished call. A JSON-body call is still sent whole at its end. A reply that ends inside
  a call that was already named closes it with the parameters read so far. A repeated parameter
  keeps its first value in a stream (the reply that is not streamed keeps the last). Replies that
  are not streamed are unchanged. Estimate, not measured: the first visible piece of a tool-call
  turn arrives at the server's prompt time plus about 5 tokens of decode (about 0.2 s), so about
  1.0 s for a 24-token turn at 16k, against 2.1 to 2.7 s. The call itself is complete no sooner, so
  the agent runs its tool at the same moment as before.
- Checks: `build/test_toolstream` (new, in `make check`) feeds calls one character at a time:
  1 and 2 calls, no parameters, a JSON body, a repeated parameter, a reply ending inside a call, an
  untyped unknown tool, and text that is not a call. Each call's joined pieces equal it, and the
  name comes before the call ends. test_server.sh merges the streamed pieces as clients do: ok.

## Iteration 136 (round 55, measured in iteration 137): idle read-ahead between requests

- Round 54 measured: going back to chat A 3.06 s (5.05 before; check passes, its reply tokens kept);
  OpenBot turns of 22 to 97 new tokens 0.75 to 2.42 s; side request 1.28 s; restart 3.46 s; repeat
  0.07 s; 64k decode 22.9 t/s (43.7 ms: device 33.0, reads 9.0); a 7.5 GB expert cache was slower,
  20.7 t/s (reads 12.5 ms), same ids: less room for the OS file cache, which serves part of the slot
  misses; after a 60k prompt 20.7; guessed reads on/off equal (1.09/2.57 vs 1.14/2.56 s, same ids,
  kept on); ppl 2.74; restores bitwise; agent 13/13; server peak 9.59 GB.
- Expert waits are small in short turns (0.10 to 0.31 s of 0.75 to 2.42 s), so the rest of the first
  token's time is not read waits. The server now logs and returns where it goes: parse and lock wait,
  tokenizing, the prompt's batched part, its last token, checkpoints, device busy, host waits on the
  device, store, first token (timings `queue_s`, `tokenize_s`, `prompt_batch_s`, `prompt_last_s`,
  `checkpoint_s`, `prompt_device_s`, `prompt_device_wait_s`, `first_token_s`).
- Short agent turns wait on expert reads: a 24-token turn read hundreds of MB of experts that were
  not in a slot. New `--idle-advise-mb N` (off by default until measured): when a request ends, a
  background thread ranks the (layer, expert) pairs by a decayed count of prompt routing choices
  and asks the OS to read the missing ones into its file cache (F_RDADVISE on macOS, WILLNEED on
  Linux), about 96 MB per step with 35 ms pauses, up to N MB, and stops the moment a request
  arrives. No slot is taken, no process memory is used and the model state is not touched, so
  outputs cannot change (shim: same ids with it on and off). Each gap prints how much of the
  experts not in a slot the OS file cache held before and after (mincore on a read-only map).
- `qe run --follow-pause S` puts that gap before each `--follow-new` turn; `test_openbot.py --pause S`
  waits S seconds before each request. qe run also prints, after decode, how much of the experts
  not in a slot the file cache holds, so the decode miss cost can be split into memory and SSD.
- `build/qe-server-shim` (server on the CPU-thread shim, `--gpu-shim`) tests the device path behind
  the server on Linux.

## Iteration 135 (round 54, unmeasured on Metal)

- Round 53 measured: store restores bit-identical on the real model (prefix-test ok); decode at 64k
  23.6 t/s (42.4 ms: device 31.9, expert reads 8.8); after a real 60k prompt 20.6 t/s, 23.2 with
  `--tail-warm 32 --tail-tokens 4096` (same 256 ids); 512 attention splits 20.4 (slower, ids differ
  at token 130); guessed reads for short prompts: +30 turn 1.28 s vs 1.31 off, same ids; 60k prompt
  406 t/s, 16k 566; ppl 2.74; agent test 13 of 13; server peak 9.59 GB (now measured). OpenBot:
  turns 0.80 to 2.80 s, new chat from the SSD 2.05 s, back to chat A 5.05 s (only the shared 16383
  tokens found), restart 3.44 s, repeat 0.06 s. Profile at 64k: attention 6.93 ms, LM head 2.98,
  q8_0 one-row GEMVs 2.84 (200 launches), iq3_s experts 2.65, q5_k 2.22, iq4_xs 1.74.
- Cause of chat A's 5 s: the server kept the token lists of recent chats and replaced a list with
  any new one that shared half of it. Two OpenBot chats share a 16k system prompt, so chat B
  replaced chat A, A's own reply tokens were lost, its re-rendered history no longer matched the
  stored entries past the system prompt. Now a list is replaced only by one that contains it whole
  (8 kept). Stub test added: 0 of 776 reply tokens kept before, 836 after.
- Checkpoints inside a reply are dropped before those inside the prompt, and every prompt
  checkpoint is saved to the store when a chat is replaced (was only the furthest).
- `--tail-warm 32 --tail-tokens 4096` default, applied after prompts of 2048 or more new tokens
  (`--tail-min`); shorter agent turns keep round 53's behavior.

## Iteration 134 (round 53, unmeasured on Metal): faster turns, bit-identical restores, decode after long prompts

- Round 52 on the Mac (from the coordinator's relay): OpenBot-shaped new chat 1.84 s from the SSD
  store (about 35 s before), next turns 0.8 to 3.7 s, back to an earlier chat 1.46 s, repeat 0.09 s,
  after a restart 3.67 s; 64k decode 23.7 t/s, 19.8 after a real 60k prompt; 60k prompt 390 t/s,
  16k 546; read-ahead 3 slower than 1. Faults: the store's restored logits were not bit-identical
  (max diff 0.0115, same top token), prefix-test exited 2, the server's peak memory read 0.
- Cause of the restore mismatch: a prompt's rows depend in their last bits on how it was split
  into passes (kernel choice and spans), so rows of the same tokens computed in other passes differ
  slightly. Reproduced here with a test aid (QE_PARTITION_NOISE scales each pass's rows by a factor
  that depends on the pass): without the fix, restored logits differ by 5.4e-6 on the CPU, the
  pattern seen on the Mac.
- 134a: rows carry their pass history (segments of row ranges with a stream id). The store keeps
  it per entry; a restore keeps live rows only where history matches, and an entry chains to a
  parent only when the parent's rows came from the same passes. Store format v3 (old folders of
  earlier versions are removed). With the noise aid: bit-identical on the CPU and the GPU shim.
- 134b: short prompts read the next layer's experts ahead from a router guess (the next layer's
  router run on this layer's input, the union of each token's top 8). Round 52 had no read-ahead
  for prompts under 128 tokens, which is most agent turns. `--prefill-guess 1` (default; 0 off).
  Toy model on the shim with a tiny cache: same ids, guessed reads 19 issued, 18 used.
- 134c: read-ahead back to 1 layer (round 52: 3 was slower).
- 134d: the server keeps the reply's own tokens. A client sends the reply back as text, which the
  template tokenizes differently from what the model wrote (thinking text, tool-call arguments), so
  the next turn diverged inside the reply and recomputed it. Now the next prompt is spliced onto the
  live tokens at the furthest point where both spell the same bytes with the same control tokens;
  up to 3 checkpoints inside each reply (at control tokens) and the furthest checkpoint inside the
  prompt are saved. Stub test: turn 2 reused 776 of 776 (720 without). `--no-keep-reply-tokens`.
- 134e: per-request expert reads (MB, loads, wait) in timings and the log line.
- 134f: `--tail-tokens N` (256): how many last prompt tokens `--tail-warm` counts. Round 53 times
  `--tail-warm 32 --tail-tokens 4096` on the decode after a real 60k prompt (a cache policy only:
  same ids on the toy model with off, 0 and 32).
- Run script: server peak memory fixed (the stop killed /usr/bin/time too), failed steps name
  their command, 64k decode with 512 attention splits, kernel profile at 64k.
- Checks here: protocol test (incl. reply-token reuse), GPU glue, kernel names, chat template,
  tokenizer, GGUF; shim ids identical to round 52 on 3 toy models; prefix-test bitwise on CPU and
  shim, with and without the noise aid; toy OpenBot test 5 of 5.

## Iteration 133 (round 52, unmeasured on Metal): agent turns and new messages

- Why turns and new messages were slow (reading of the server code; OpenBot traffic not yet logged):
  the server kept one live chat with checkpoints near the prompt end. Any request that left it (a
  second OpenBot thread with the same ~20k system prompt, a side request, a restart) recomputed the
  whole prompt, about 36 s for 20k tokens at 560 t/s (estimate from round 51's 16k rate). Inside
  one chat, turns already extended the last prompt (round 51: 0.5 to 0.9 s warm, 13 of 13).
- 133a: SSD prefix store (src/prefix_store.cpp). Entries form a tree: each file holds the KV rows
  of its own span, the recurrent state at its end and its tokens, and names its parent. Saved at the
  first user message (end of tools and system prompt), at message starts every 8192 tokens, and for
  the live chat whenever a request replaces it by more than 32 tokens. Restore reads only the rows
  past what the live state already shares. 4 GB budget, least recently used leaf dropped first,
  kept across restarts, keyed by model file, size, time and state layout.
- 133b: streamed prompts stop every 8192 tokens if the client has closed the connection.
- 133c: prompts read the next 3 MoE layers' missing experts ahead (was 1), pinned until used (a
  quarter of each cache class at most). Round 31 split a +300 agent turn at 60k depth into device
  2.06 s and reads 1.85 s; deeper read-ahead should let the reads run during the deep attention
  layers (estimate, timed against 1 in round 52).
- 133d: request log (`--log-requests`), the point where each prompt departs from the last one, and
  `timings.cache_source` / store times in responses.
- Checks here: `qe prefix-test` bit-identical logits after a disk restore and after a restart on 3
  toy models (CPU) and on the GPU shim; toy-model qe-server with tests/test_openbot.py: new chat
  reuses 9880 of 9953 tokens from disk (0.32 s against 28 s), back to chat A after another chat and
  a side request 10131 cached, restart reuses the shared prefix, repeated request same reply; shim
  ids unchanged; read-ahead 1, 3, 5 same ids with 3 to 114 cache slots; protocol test, GPU glue,
  kernel names ok.

## Iteration 132 (round 51 measured on the Mac; final state)

- Round 51, true defaults, 64k depth, 512 forced real tokens: 22.9 / 23.3 t/s (43.6 ms: busy 32.5,
  reads 9.4, host 1.8). Same engine as round 50; round 50 timed 384 tokens (21.4 / 21.7).
- Options, same build, same 512 tokens, ids identical to the defaults in every case:
  `--prefetch-k 8` 23.9 t/s (reads 8.6 ms); `--qos 1` 23.2; `--dec-kernel 13` 22.9;
  `--io-threads 16` after a real 16k prompt 25.7 against 26.0.
- After a real 60k prompt 18.0 t/s (55.5 ms: busy 37.1, reads 16.6; round 50: 20.4); after a real
  16k prompt 26.0; short decode 23.4. Prompt: 60k 404 t/s, 16k 566, 2.5k 453. Agent turns after 60k:
  +300 new 3.06 s then 18.7 t/s; +2000 new 8.14 s then 17.0. Peak 9.41 GB. ppl 2.74 (nll 1.0082).
- Server (bench.sh, 3.6k prompt): cold 567 / 581 t/s (first token 6.36 / 6.21 s); warm follow-up first
  token 0.94 / 0.53 s with 3625 / 3626 tokens reused (round 50: 6.30 / 6.16 s, 0 reused); decode
  28.6 / 33.3 t/s; peak 9.24 GB. Protocol test 32 of 32.
- Agent test on the real model (tests/test_agent.py, 13 of 13 passed): thinking streams as
  reasoning_content with no tags in content; reasoning_effort none works; the agent loop called
  list_dir and read_file as well-formed tool_calls; turn 2 reused 1963 of 2111 prompt tokens (first
  token 2.75 s against 3.66 s cold); a repeated prompt took 0.05 s to first token. The jinja2 template
  check was skipped on the Mac (no jinja2 there); it passed 10 of 10 in the cloud build.
- Defaults kept, none flipped: 8 guesses won 0.6 to 1.0 t/s on warm 64k text, but round 49 measured
  decode after agent turns lower with 8 (19.6 / 16.4 against 20.3 / 18.9), and agent use is the
  target; `--qos 1`, kernel 13 and 16 IO threads stay inside run-to-run noise. All stay as options.
- Reading: run-to-run spread is about 1 to 2 t/s (after a real 60k prompt 20.4 in round 50, 18.0 here,
  same code), mostly in SSD expert reads.

## Iteration 131 (round 51, the final round; unmeasured on Metal when written)

- Round 50 measured (true defaults): 64k depth, 384 real tokens 21.4 / 21.7 t/s (46.7 ms: busy 33.9,
  reads 11.1); kernel 13 21.8, F32 routers 21.9; after a real 60k prompt 20.4 (round 49: 18.9);
  after a real 16k prompt 26.1; prompt 60k 405, 16k 567, 2.5k 458 t/s; agent turns +300 3.04 s,
  +2000 7.76 s; peak 9.43 GB; ppl 2.74 (nll 1.0082, same); kernel 13 and bf16 routers logits
  bit-identical at 64k. Server: cold 3.6k prompt 559 / 585 t/s, decode 28.5 / 33.4 t/s, but the warm
  follow-up reused 0 tokens.
- Reading: rounds 44 to 48 gave 24.3 to 24.9 t/s at 64k depth with 8 guesses; round 50 used 4
  (reads 11.1 ms against 6.6 to 8.0). After a real 60k prompt 4 and 8 tie (round 49). Round 51 times
  both on the same 512 tokens as round 44.
- Server findings: the prompt did not follow the model's template (no reasoning-effort line, JSON
  tool format instead of <function=..><parameter=..>, tool results as user turns, the think block
  not opened by the prompt), tool calls came back as text, and the warm follow-up diverged inside
  the assistant header where no checkpoint sat. Fixed: the renderer now follows the GGUF template
  (10 of 10 cases identical to jinja2), message text is tokenized without control tokens, tool calls
  are parsed into tool_calls (streamed and plain, schema-typed arguments), stray non-UTF-8 bytes
  become U+FFFD. Toy model through qe-server (CPU): turn 2 reused 1291 of 1292 prompt tokens,
  turn 3 1346 of 1347.
- M6 (Apple: 12-core CPU with 2 super, 4 performance, 6 efficiency cores; 12-core GPU with neural
  accelerators; 153.6 GB/s at 16 GB): `--qos 1` (interactive class for decode, IO and worker
  threads); `--io-threads 16` timed after a real 16k prompt. Decode attention reads 655 MB at 64k at
  about 79 GB/s, half the memory bandwidth; no new attention kernel in this round.

## Iteration 130 (round 50, the final round, unmeasured on Metal when written)

- Round 49 measured: real 60k prompt, 6.5 GB cache and 8 guesses: prompt 405 t/s, decode after it
  17.0 t/s (busy 40.2, reads 16.8), agent turns +300 3.07 s / +2000 7.81 s, peak 8.80 GB. 7.0 GB:
  18.8 t/s, 3.15 / 7.85 s, peak 9.34 GB. 7.0 GB with 4 guesses: 18.9 t/s, 3.04 / 7.80 s (decode
  after the turns 20.3 / 18.9 t/s vs 19.6 / 16.4), peak 9.36 GB. Same 256 ids in all three.
- Round 49 kernel shares, 64k decode (36.4 ms device): attention kernel 11 8.3 ms (23%), q8_0
  gated-residual GEMVs 4.8, LM head q6_k 3.1 + 0.6, expert and projection GEMVs most of the rest,
  F32 routers 1.6 ms (4.4%). 4k prompt: 1.53 s device per 1000 tokens, prompt attention 7%. 2000
  tokens on 58k of cache: prompt attention 1.93 s per 1000 tokens (55%).
- New defaults (none changes the output): automatic expert cache from round 49's measured peak
  (peak = cache + about 2.3 GB at 64k context, so 7.0 GB at the 10 GB budget); 4 next-layer guesses;
  prompt-lookup drafts off in qe run and qe-server (round 48); decode routers read as bf16 copies
  when every F32 value is bf16-exact (bf16 and f32 GEMVs add the same products in the same order;
  shim logits bit-identical; saves about 86 MB a token, estimate 0.7 ms).
- Option: `--dec-kernel 13`, kernel 11 with the value loads of a full 32-key block issued 8 keys at a
  time (same sums; shim partials equal kernel 1's bit for bit at chunks 32, 96 and 320).
- Round 50 script: every target with true defaults, kernel 13 and F32 routers timed at 64k with
  bitwise logits checks, perplexity, and the server benchmark.

## Iteration 129 (round 49, measurement only)

- Round 45 measured (16k real prompt, 512 forced tokens): 8 guesses 26.9 t/s, 4 guesses 27.1, no
  guesses 27.5, 7.0 GB cache 28.0 (peak 9.35 GB); 64k one draft: no drafts 24.1, all right 19.5.
- Round 48 measured: after a real 60k prompt 17.3 t/s (57.9 ms: busy 41.2, reads 15.3; 74 guessed
  reads per token, 44 used); 16k real 27.8; 60k prompt 414 t/s; agent turns +300 3.10 s, +2000
  7.70 s; peak 9.20 GB. Kept-state one-draft verify at 64k: 14.3 t/s at 45% right, 20.6 at 100%,
  against 24.3 with no drafts. Draft block agreement 44.9% at best. Speculative decoding as built
  loses at every agreement rate, so it stays off.
- Reading (estimate): after the real 60k prompt the SSD carries about 99 expert reads a token
  (about 119 MB, about 40 ms at 3 GB/s), so decode there is bound by SSD reads, not the GPU.
- Round 49 script: device time by kernel at 64k decode, a 4k prompt and a deep 2000-token turn;
  the real 60k prompt with 6.5 GB, 7.0 GB, and 7.0 GB with 4 guesses.

## Iteration 128 (round 48, unmeasured on Metal)

- Round 45 on the Mac spent over 3 hours in `cache_sim --sweep` on its 16k-token trace (the trace
  held the prompt, read token by token). Fixes: decode-only traces (round 46), pending reads found
  by map in cache_sim (2x faster on a synthetic 2000-token trace, same output), 60 s cap per sim,
  and run scripts with a limit on every step and a 25-minute deadline (round 48).

## Iteration 127 (round 47, unmeasured on Metal)

- 127: `qe mtp-test --vocab-cuts N,...` also scores the draft's choice among the first N token ids
  (draft head on a prefix of the output matrix; FR-Spec idea, NOTES). Toy model and shim: runs, same
  output format. Round 47 script = round 46 + mtp-test with cuts 8k to 64k.

## Iteration 126 (round 46, unmeasured on Metal)

- 126: kept-state verify (`--spec-keep 1`, default). Kernel tests: the state kept after token t
  matches a t+1-token scan (dn_scan_reg exact, dn_scan 1e-7, dn_conv_seq exact). Shim: oracle drafts
  at 100% and 50% right, one and three drafts, with and without a 200-token fake past: same ids as
  no drafts; rejected drafts take kept state (8 of 15 passes at k=1) instead of re-runs. ppl 5.95202.
- `--trace` records decode tokens only. Round 45's traced run took its 16k prompt token by token.
- Round 46 script: 16k real prompt with the OS file cache on (two cache sizes, each twice), kept vs
  re-run verify at 64k, real 60k prompt with the file cache on.

## Iteration 125 (round 45, unmeasured on Metal)

- Round 44 measured (64k depth, 512 forced real-text tokens): 6.5 GB 1 class 23.8 t/s (4800 slots),
  2 classes 24.5 (5200), 3 classes 24.7 (5320, peak 8.38 GB), 7.0 GB 3 classes 24.9 (5760, peak
  8.89), 7.5 GB 1 class 24.6; all same ids. After a real 60k prompt with 3 classes 16.7 t/s (59.9 ms:
  busy 41.6, reads 17.0; round 43: 14.3). 60k prompt 406 t/s; agent turns +300 3.05 s, +2000 7.69 s;
  ppl 2.74 (nll 1.0082, same); peak 8.92 GB. Short decode 24.8 (1 class) vs 22.4 (3 classes), busy
  26.8 vs 32.0; rechecked in round 45. llama-server cannot load the model (unknown pre-tokenizer).
- 125: `--cache-classes 3` default. `--prefetch-p`. `--draft-oracle-file`, `--oracle-acc`.
  Shim: same ids (default, split-class hook with evictions and --prefetch-p 0.1), ppl 5.95202;
  oracle drafts at 100% and about 50% right give the same ids as no drafts.
- Round 45 script: real 16k prompt + 512 forced tokens with guess variants; one-draft speculative
  timing at 64k; cache_sim sweep on the recorded routing.

## Iteration 124 (round 44, unmeasured on Metal)

- Round 42 measured: dense 64k decode 23.5 t/s; picker at 8192 keys 28.0, 16384 keys 26.5. 64k-depth
  gate (dense nll 0.82079): picker 2048 +0.00899 (26 changes, 16 not near-ties), 8192 +0.01192,
  16384 +0.01182, all fail; picker stays off. --gemv1-split 23.7 (noise), stays off. llama-server
  found but gave no result. Peak 9.02 GB.
- Round 43 measured (64k depth, 512 forced real-text tokens): 6.5 GB 24.0 t/s (41.6 ms: busy 31.4,
  reads 8.0), guess queue 6 24.1, 12 guesses 23.6, two-ahead 23.2, 7.0 GB 24.8, 7.5 GB 25.2 (peak
  8.84 GB), OS file cache 23.8; all same ids. After a real 60k prompt 14.3 t/s (reads 22.7, recall
  0.433); 60k prompt 404 t/s; ppl 2.74; peak 8.91 GB.
- 124: `--cache-classes N`. Estimate from round 9 tensor sizes: 3 classes put about 11% more experts
  in the same memory (padding efficiency 0.875 -> 0.974). Shim: same ids with 1 and 3 classes and
  with the two-class test hook under evictions; same ppl (5.95202); CPU path same ids.
- Round 44 script: 1 / 2 / 3 classes at 6.5 GB, 7.0 GB with 3, 7.5 GB with 1 on real text at 64k;
  real 60k prompt with 3 classes; reference engine on a 400-token prompt with its log tail.

## Iteration 123 (round 43, unmeasured on Metal)

- Round 41 measured: new defaults 24.1 t/s at 64k (fake cache), 7.0 GB cache 24.2, --no-prefetch
  22.1, --release-ws no gain. After the real 60k prompt 13.6 t/s (73.7 ms: busy 47.0, reads 25.4);
  windows 47.5, 29.9, 24.2 misses per token against 3.7 on the fake cache; decode paging small.
  Agent turns +300 5.79 s, +2000 7.67 s; ppl 2.74; peak 9.00 GB.
- 123: `--force-file` (decode on given real text), guess counters always on, `--prefetch2 N`.
  Shim: same ids with and without `--prefetch2 8`; same ppl (5.95202).
- Round 43 script: real-text decode at 64k depth, 512 tokens, with guess queue 6, 12 guesses,
  two-ahead guesses, 7.0 / 7.5 GB cache, OS file cache; real 60k prompt then 512 tokens.

## Iteration 122 (round 42, unmeasured on Metal)

- Round 40 measured: sparse picker 29.9 t/s at 64k (33.4 ms: busy 27.3, reads 4.4), dense 24.2
  (41.4 ms); 16k gate failed for all 5 readings (reading 0: nll -0.0017, 15 of 513 choices changed,
  6 not near-ties). 60k prompt 405 t/s, agent turns +300 3.02 s, +2000 7.87 s, peak 8.95 GB, decode
  after the real 60k prompt 14.3 t/s (reads 24.2 ms).
- 122: `--gemv1-split`: few-row float and half GEMVs (routers, 2048 columns) on one threadgroup per
  row whose simdgroups share the sub-blocks; each lane's sub-block dots are added in the same order
  as gemv1 before the same simd_sum. Shim: same ids and the same ppl to 5 digits.
- Round 42 script: 64k-depth quality gate for the picker at 2048 / 8192 / 16384 keys against dense,
  reference-engine ids on a 16k prompt (black box), picker and split-GEMV timing at 64k.

## Iteration 121 (round 41, unmeasured on Metal)

- 121: defaults `--sync-mode 2` and `--dec-kernel 11` (round 39 measured: 23.9 t/s at 64k with mode
  2; kernel 11 passed the 16k gate with one near-tie, nll -0.0001). `--release-ws` returns the prompt
  scratch buffers to the OS after each prompt (madvise free-reusable) and reclaims them before the
  next. `qe run` reports decode in windows of 32 tokens and the machine's swapouts, compressions,
  decompressions and pageouts during the prompt and the decode.
- Checks here: shim ids with the new defaults unchanged
  ([229,236,149,72,191,137,53,151,252,161,79,169]), also with `--release-ws`; test_kernel_names,
  test_gpu_glue, objc_check, test_msl_exec ok.

## Iteration 120 (round 40, unmeasured on Metal)

- 120: `--qsa 1`, the sparse attention picker on the 10 attention layers in decode. Device kernels
  qsa_pool (block mean, norm, rope from a table worked out in double at load), qsa_ring (raw keys of
  the open block), qsa_score (4 heads, relu dots summed), qsa_topk (one threadgroup of 1024 threads,
  bitwise search for the k-th score, ties to the lower block, output in block order), and
  attn_decs_256 / attn_decode_partial_sp (attention through a key list; same arithmetic as
  attn_dec / attn_decode_partial). Prompt GEMMs add the indexer keys (BF16, 2048 x 128) and pool them.
- Checks here: test_msl_exec (pooled keys in 4 readings across a ring split, scores, top-k of
  1/17/100/255/299 of 300 with ties, 512 of 16383, sparse attention at hd 256 and 16 against
  double references: all ok). Toy model: shim GPU ids equal the CPU picker ids over 60 tokens
  (sparse from token 64); the prompt path gives the same ids at chunks of 7, 32 and 64; shim ids
  with `--qsa 0` unchanged.
- Estimate (not measured): at 64k decode attention reads about 2050 of 64000 keys per layer, so
  most of attn_decv's 14.1 ms per token (round 35 profile) goes; a guess of 55 to about 42 ms per
  token. Picker cost: about 10 x (score 16000 blocks + top-k), well under 1 ms, also a guess.
- Round 40 gates readings 0, 16, 2, 1, 8 on 16k text (rule unchanged, first pass wins) and times
  64k decode with the best one.

## Iteration 119 (round 39, unmeasured on Metal)

- 119: attm3_256 (`--attm 3`; `--attm 4` = past 4096 keys). Same partials and half-precision math as
  attm2_256. The query rows come straight from device memory: attm3_qh writes them as contiguous
  64 x 64 half blocks per (kv head, 8 tokens, 64 dims), so the kernel no longer copies a query slice
  into threadgroup memory four times per 64-key tile. K and V load 128 dims at a time (two 64 x 64
  blocks), each load feeding two matrix products. Per tile: 11 barriers instead of 18, 32 KiB of
  threadgroup writes instead of 48 (count from the code). Not in the CPU shim (tensor operations);
  qe-gpu test checks it against the double-precision reference on the Mac.
- Estimate (not measured): at 58k depth attm2 runs about 4.9 TFLOP/s against about 7 for the prompt
  GEMMs, so prompt attention has up to about 1.4x to gain.
- Round 39 gates it on the 16k text (rule unchanged) and times the 2000-token turn at 58k depth with
  it; the 60k prompt uses `--attm 4` only if it passes and is 3% or more faster there.
- PQH_ (query rows in half) is 8 tokens per kv head larger, for the last group of 8.

## Iteration 118 (round 38, unmeasured on Metal)

- Round 35 on the Mac: attm2 passed the 16k gate (ppl 1.3503 vs 1.3493, nll +0.00075; 3 of 513
  choices changed, each a near-tie: gaps 0.104/0.080, 0.083/0.017, 0.102/0.036). 60k prompt
  388 t/s (155 s; 296 with attm), agent turn +300 3.13 s, +2000 8.05 s (11.33 with attm). At
  58k depth, 2000 tokens: attm 12.49 s, attm2 9.21 s; attm was 68% of device time there. 2.5k
  prompt: attm2 507 t/s vs attm 520. 64k decode kernel 10 17.7 t/s, 6.5 GB cache 17.9 (19.5 in
  round 34: run-to-run spread; kernel 4 timed 0.89 ms per layer vs 0.68 in round 34). Peak 8.90 GB.
- 118: --attm 0 default: attm2_256 once a chunk's keys pass 4096, attm_256 below.
- Round 38 times a 16k real prompt with --tensor-gemm2 256 and --moe-span 8192 against the default.

## Iteration 117 (round 37, unmeasured on Metal)

- Reading of round 34's 64k decode (51.4 ms per token): device busy 37.7, waiting beyond busy 4.6,
  host work 1.9, expert reads 7.2. Each MoE layer ends a command buffer and the host waits with
  waitUntilCompleted, then routes and encodes the whole next layer before the GPU starts it.
- 117: --sync-mode 1: decode syncs spin on a device event (MetalDevice::signal_mark / spin_until;
  GPU times collected once each buffer completes), and every layer is handed over right after it is
  encoded. --sync-mode 2: also queues the shared expert before the sync, so it runs while the host
  waits for the router and routes (GpuModel::sync_to waits for the mark after router_topk only).
  Same kernels, same order of arithmetic; shim ids identical in modes 0, 1, 2. Off by default
  until measured.

## Iteration 116 (round 36, unmeasured on Metal)

- Round 34 on the Mac: kernel 10 passed the 16k gate (nll -0.00003, 0 of 513 choices changed;
  noise floor kernel 1 again 0, with 512 splits nll +0.00031, 0). Kernel 4 passed too, kernel 8
  failed (1 change, gaps 0.102 / 0.134). 64k decode: kernel 1 14.4 t/s, kernel 10 18.2, kernel 10
  with a 6.5 GB cache and no file cache 19.5 (51.4 ms: busy 37.7, of it attn_decv 13.8; reads 7.2;
  host 1.9). After the real 60k prompt 14.0 t/s (128 tokens, reads 23.3 ms while the cache fills).
  60k prompt 296 t/s (203 s, host 1.6 s; n-gram rows read ahead in 5.7 s). Agent turn +300 3.65 s,
  +2000 11.33 s. 2.5k prompt 526 t/s (510 without read-ahead), short decode 24.2, ppl 2.74, peak
  9.36 GB. Kernel 10 vs 1 at 64k: ids differ from token 21 (near-tie, gaps 0.118 / 0.055).
- qe-gpu test at 64k, pass 1 per layer: kernel 1 2.35 ms, 10 1.41, 3 0.78, 4 0.68, attd16s8p 0.58.
  On Metal kernels 3, 4 and 10 differ from kernel 1 in the last bits (max 5e-9).
- 116: --dec-kernel 11 / 12 (attn_dec11 / attn_dec12): kernel 4 / 3's head split (4 / 2 heads per
  simdgroup) with kernel 10's 16-byte key loads and float4 query reads. Shim: partials and (max,
  sum) bit-identical to kernel 1 at chunks 32, 96, 320. Expected near 0.5 ms per layer at 64k
  (estimate). The gate tries the two fastest float kernels and the fastest half kernel.

## Iteration 115 (round 35, unmeasured on Metal)

- Reading of rounds 31 to 33 (estimate): shallow prompts cost about 1.55 ms of device time per
  token (2.5k prompt, 4.92 s busy); the 60k prompt costs 3.1 ms per token (186 s busy), and the
  +2000 agent turn at 60k depth about 5.1 ms per token (10.2 s busy). So prompt attention is about
  half of the 60k prompt and two thirds of the +2000 turn, running near 2.8 TFLOP/s against
  about 7 for the GEMMs.
- attm_256 reads its 64 x 256 query rows again for every 32-key tile and runs its softmax on 64 of
  256 threads, with 18 barriers per 32 keys.
- 115a: --attm 2 (attm2_256): 64 keys per tile (query reads and barriers per key halved), the
  softmax on all 256 threads (4 per row, simdgroup shuffles), scores stored over the query and key
  slices so threadgroup memory stays at 25 KB. Own library, so a compile failure leaves attm_256.
  Not testable here (tensor operations); qe-gpu test checks it against the double reference.
- prefill_deep: 2000 real prompt tokens on top of 58000 tokens of random cache, timed and with
  --profile-prefill, to split the agent turn's time by kernel.

## Iteration 114 (round 34, unmeasured on Metal)

- Round 32 and 33 on the Mac (coordinator's relay): 64k decode kernel 1 16.5 t/s, attn_dec_256 20.1
  of 44 ms device time; with 7.5 GB cache 16.9. After the real 60k prompt 15.0 t/s with 7.5 GB
  (reads 15.6 ms). Agent turns +300 3.15 s, +2000 12.0 s. 60k prompt 228 t/s (263 s: device wait
  242, host 19.8 of which n-gram rows 18.9). Peak 9.43 GB. Round 32 gate: kernels 7 and 8 passed
  on that round's text; round 33 gate: kernels 4 (float) and 8 failed at one position (16361,
  kernel 1 gap 0.263, theirs 2.1 and 1.8, both with lower nll). qe-gpu test: kernel 4 rel err
  5.39e-7 vs kernel 1 6.34e-7, so the Metal build of kernel 4 does not repeat kernel 1's bits.
- Reading (estimate): the n-gram table is 10.7 GiB, so each prompt token's 4 rows are random SSD
  reads; on 8 pool threads that was about 13k reads/s. Kernel 1 does one threadgroup-memory load
  per multiply-add and indexes its 8-head arrays with a run-time count.
- 114a: --eg-readers 32 (default): at the start of a long prompt a background thread reads every
  token's n-gram rows span by span on 32 threads; each span's rows wait only for that span. Decode
  reads a token's rows together on the pool. Shim: logits identical with 0 and 32.
- 114b: --dec-kernel 10 (attn_decv): kernel 1's per-lane arithmetic with 8 heads fixed at compile
  time and 16-byte key and query loads. Shim: partials and (max, sum) bit-identical to kernel 1
  for 5 chunk sizes. qe-gpu test prints for each kernel whether its Metal output is bit-identical
  to kernel 1's.
- Gate noise floor: kernel 1 runs twice and with 512 splits; candidate mismatches that also
  appear between kernel 1 runs are reported. Pass rule unchanged.
- Expert cache 6.5 GB vs 7.5 GB (no file cache); the smaller wins unless the larger cuts agent
  first-token time by 5% or more.

## Iteration 113 (round 33, unmeasured on Metal)

- Round 31 on the Mac (coordinator's relay): warm 64k decode 21.2 t/s best (47.1 ms: busy 32.2,
  reads 10.5), kernel 8 alone 21.1, kernel 7 20.3. After the real 60k prompt 12.8 t/s (busy 43.2,
  reads 29.3). Agent turn +300: 4.22 s to first token (device 2.06, reads 1.85); +2000: 12.90 s
  (device 10.8). 60k prompt 255 t/s (235 s, 44 s host). 2.5k prompt 391 t/s, short decode 23.0,
  peak 7.43 GB, ppl 2.74, all id checks same. Prompt stream on: 2.5k agent turns first token
  3.93 / 3.80 s vs 9.13 / 5.23 off. 64x128 tiles: GEMM faster (iq3_s 7.04 vs 6.04 TFLOP/s) but the
  2.5k prompt slower (317 vs 391 t/s). pipe-moe 2 raised device busy (31.3 -> 34.8 ms) and slowed
  short decode (23.0 -> 22.1). Concurrent encoder no gain. qe-gpu test at 64k: attd16s8p 6.2 ms
  per 10 layers, attn_dec4 (float) 7.1 ms.
- Reading: with --pipe-moe 2 the command buffer waits on an event while the host reads experts, so
  read stalls count as device busy; the 43 ms after the prompt is mostly expert reads. Off.
- 113: --prompt-stream 1 default. Prompt n-gram memory (gate, value norm, causal conv) over all
  host threads in two passes (--eg-parallel, default 1); the n-gram table rows are read in
  parallel too, and the token embedding rows. Shim: logits bit-identical with 0 and 1, also with
  64- and 10-token chunks (the conv reads the ring across chunks).
- Quality gate now tries kernel 4 (float) and the two fastest kernels from qe-gpu test.
- 7.5 GB expert cache without the OS file cache, on the 64k decode and two agent turns.

## Iteration 112 (round 32, quality gate, unmeasured on Metal)

- User rule (2026-12-15): no quality loss from the model. A speed change becomes default only if
  perplexity on real text stays within noise and every greedy choice that differs from the float
  reference is a near-tie (top-1 minus top-2 logit under 0.1).
- Kernel 7 (half inputs) was default since round 28 without that check, so the decode attention
  default is back to kernel 1 (float sums). The 64k decode default number drops back to about
  16.8 t/s (round 26 Mac) until the gate passes.
- qe ppl --prefix P runs the first P tokens as one prompt and scores the rest token by token
  through the decode kernels; --top-out writes target, argmax and top-2 gap per scored token.
  Shim check: --prefix 100 on the toy model matches the token-by-token run (nll within 4e-5, same
  argmax at all 50 positions).
- qe run --json now has "gaps" (top-2 logit gap per generated token); id comparisons print the gap
  where two runs first differ.
- run_round32.sh: kernel 1 vs 7 (and the fastest kernel from qe-gpu test) and the 64x128 prompt
  tiles on 16000 real tokens + 512 scored at 16k depth, and on the short eval text. The 64k runs and
  the 60k prompt use a kernel only if it passed.

## Iteration 111 (round 31, unmeasured on Metal)

- 111: gemm_mpp2 (gemmm2_*), a 64-row x 128-token tensor-op prompt tile on 8 simdgroups, from
  the same source as gemm_mpp but compiled as its own library (prefix QE_MPP2), so a rejected
  compile leaves the 64 x 64 tile in place. Each step dequantizes 64 x 64 weights and converts
  128 x 64 activations, then one matmul2d; dequantization per multiply-add is half of gemmm_.
  Used when a group averages --tensor-gemm2 N tokens or more (off by default). qe-gpu test checks
  it against the CPU and times it next to gemmm_. Not compiled here (no Metal 4 compiler in the
  cloud); the shim falls back and gives the same ids.

## Iteration 110 (round 30, unmeasured on Metal)

- Round 27 on the Mac (from the coordinator's relay): 64k decode best 20.5 t/s with kernel 7;
  after the real 60k prompt 9.7 t/s with expert reads 39.7 ms a token (tail warm not enough);
  60k prompt 250 t/s; peak 7.45 GB; ppl 2.74. Kernel 7 gave other ids than kernel 1 at 64k with
  the fake (random) cache.
- On those ids: kernel 7 rounds Q, K (q8 times its scale) and the softmax weights to half before
  the tensor products, as Metal flash attention usually does; kernel 1 works in float. With a
  random 64k cache every key scores about the same, so the logits of the top tokens sit close and
  rounding of about 1e-3 can flip one. The GPU test bound for kernel 7 is 2e-2 relative error.
  Round 30 compares kernels 1 and 7 on real text (64 tokens after the 2.5k prompt).
- 110: --prompt-stream 1 (off by default until measured). While a prompt of 64 or more new tokens
  runs, the expert cache neither credits hits nor scores the experts it reads, so the prompt
  evicts its own reads first and the experts the last reply used stay resident (no demote after
  the prompt; tail warm still applies). Toy model on the shim: same ids through two agent turns
  with a 15-slot and a 153-slot cache. Estimate, not measured: decode right after an agent turn
  should start near the warm hit rate instead of the post-prompt one.

## Iteration 109 (round 29, unmeasured on Metal)

- 109: --follow-new takes a list; each agent turn builds on the last (prompt + reply + new tokens)
  and prints its prefill breakdown. The round 29 script runs + 300 then + 2000 after the real 60k
  prompt. Estimate, not measured: a turn of 100 or more new tokens touches about 95% or more of
  every layer's 256 experts (1 - (1 - 8/256)^100), so about 12 GB of experts are read through a
  6.2 GB cache; at 3 GB/s SSD the misses alone could take about 2 s unless the OS file cache holds
  them. That makes expert reads, not compute, the likely floor for short agent turns.

## Iteration 108 (round 28, unmeasured on Metal)

- Round 26 on the Mac: 64k decode 20.2 t/s with tensor-op attention kernel 7 (49.6 ms a token:
  device busy 31.5, expert reads 10.2, host 2.7) against 16.8 with attn_dec. After the real 60k
  prompt 12.0 t/s (reads 42.2 ms, hits 85.3%). 60k prompt 238 t/s, 2.5k 379, short decode 22.8,
  peak 7.43 GB, ppl 2.74. 256 KB pieces 16.8 vs whole slices 16.5; expert-bench: 256 KB pieces
  slower than whole slices for 8 misses (3.99 vs 3.57 ms), 512 KB equal. 64k profile: attention
  8.18 ms a token (24.5%), q6_k 3.1, q8_0 one-row 2.96 (200 launches), iq3_s 2.6, q5_k 2.4.
- 108: defaults --dec-kernel 7 and --io-piece-kb 512 (from those numbers).
- 108b: decode attention kernels 8 and 9 = kernels 7 and 5 with the per-tile softmax spread over
  all lanes of a row (simd shuffle reductions for max and sum) instead of one lane per row walking
  32 keys. Same math up to summation order. qe-gpu test times them at 64k; unmeasured.
- 108c: qe run --follow-new N: after the first reply, an agent turn (prompt + reply + N new
  tokens) runs in the same process and reports time to first token, tokens reused and run. Toy
  check on the shim: 150-token prompt, 8 tokens out, 40 new: reused 157, ran 41. The round 28
  script runs it after the real 60k prompt with 2000 new tokens. Bar (user): MoEShift about 3 s.

## Iteration 107 (round 27, unmeasured on Metal)

- 107: pipelined MoE hand-over in decode (--pipe-moe 1|2, off by default). Each MoE layer's experts
  and the work up to the next router are encoded before the host reads this router; the experts read
  their offsets and order from buffers the host fills later. At each router the host now only waits,
  fills offsets and commits, with no encoding in the GPU's idle gap. 2 spins on a device event the
  commit signals instead of waiting for completion. Missing experts are waited for before the hand-over
  (the cached-first overlap is dropped in this mode; expert math is about 60 us a layer).
  Shim test: same ids for 1 and 2, with and without the expert cache; a deliberately wrong order
  (commit before filling) fails it with 17 mismatches, so the test sees a late fill.
  Estimate: round 23 had about 7.6 ms a token of host time between device steps at 64k (40 round
  trips); this could remove a few ms of it. Unmeasured. With 2, the host is released right after
  each router (an event mid-buffer), so it fills offsets while the shared expert still runs.
- 107b: --tail-warm 0|N. After a prompt (where demote runs), the experts the last 256 prompt tokens
  chose per layer keep a rank above the other prompt experts (0.25 to 2 accesses by how often they
  were chosen); N > 0 also reads up to N missing ones per layer from a separate warm queue that the
  I/O threads serve only when no demand or guess read waits (a token that needs one moves it to the
  front). Manual check on the toy model with a 150-token prompt: same 12 ids with off, 0, 4 and 6,
  with 153 and with 15 cache slots, and with --pipe-moe. Round 23: decode right after the real 60k
  prompt read experts for 34.7 ms a token against 12.2 warm; how much this recovers is unmeasured.

## Iteration 106 (round 26, unmeasured on Metal)

- 106: decode attention on Metal 4 tensor operations (attn_dmpp in kernels_mpp_dec.metal). The
  8 query heads of a kv head are the rows of the matrix products, padded to 16 (or 8); per 32-key
  tile, K goes to half in threadgroup memory, S = Q K^T is one product over all 256 dims, the online
  softmax runs one thread per row, then V replaces K and O += P V. Same partials as attn_dec, so
  attn_combine finishes it. Three variants (--dec-kernel 5, 6, 7), each compiled as its own library
  so a rejected one falls back to attn_dec. Estimate: the prompt kernel moves keys about 6x faster
  than attn_dec, so 64k attention could drop from 22 ms toward 5 ms; unmeasured.

## Iteration 105 (round 25, unmeasured on Metal)

- 105: expert reads in pieces. Round 22 at 64k: 27 ms of expert reads per token, 45 ms after the
  real 60k prompt. Each missing expert went to one I/O thread as 3 reads in a row (gate, up, down,
  about 0.4 MB each), so a layer with 2 or 3 misses kept only 2 or 3 reads in flight on an SSD that
  wants many. Now each part splits into 256 KB pieces queued as separate jobs over all I/O threads;
  the slot turns ready when its last piece lands (--io-piece-kb 0 = round 24, --io-threads N).
  Same bytes in the same places, so same ids: toy model tests pass with 1 KB pieces, 3 threads, on
  the CPU and the GPU shim. expert-bench gains --misses/--piece-kb to time layer reads directly.
  Expected gain is an estimate until the Mac runs it.

## Iteration 104 (round 24, unmeasured on Metal)

- Defaults from round 22: tensor-op prompt attention on (--no-tensor-attn = off), decode kernel 1.
- 104: attn_dech (--dec-kernel 3: 2 heads per simdgroup, 4: 4 heads). attn_dec moves 64k keys at
  about 32 GB/s: each lane holds 64 output values plus 8 scores, so few simdgroups fit on a core and
  the scattered key reads stall. Splitting the 8 query heads over 4 (or 2) simdgroups cuts that to
  16 (or 32) values; the simdgroups sharing a chunk read the same rows, served by the GPU cache after
  the first. Per head the sums run as in attn_dec: the shim gives equal partials, max and sum, bit
  for bit, at chunks 32, 96 and 320.

## Iteration 103 (round 23, unmeasured on Metal)

- 103: gemmn_* (gemm_few), a weight pass for groups of 2 to 7 tokens. gemm_grp decoded each weight
  once per token; speculative verify passes (prompt lookup, 5 tokens) and small expert groups fell
  to it because tiles need 8 tokens and tensor ops 32. gemm_few decodes 8 weights per lane once and
  multiplies them into up to 8 tokens (4 rows per simdgroup). Shim: max rel err 1.7e-7 against a
  double reference for groups of 1, 3, 8 and 11 tokens; toy models give the same ids as the CPU.
  Default on (--no-few-gemm = round 22). The round 23 script times --spec 4 on the long decode and
  after the real 60k prompt, reported apart from plain decode. Estimate, not measured: a verify pass
  costs about one plain token of weight reads plus the extra experts the draft tokens pick.

## Failures and fixes so far

- The table splice marker also matched a comment and duplicated the tables. Fixed the marker.
- A false Q8_0 failure from cancellation near zero. Fixed the test tolerance, not the kernel.
- Stop strings leaked a partial match into the stream. Fixed with a holdback buffer.
- The Makefile silently built with g++ because `CXX ?=` never overrides make's default. Fixed.
- The SSD benchmark crashed on files under 64 MiB. It now refuses them with a message.
- A repeated chat prompt reused 0 tokens: the only state checkpoint sat after the last prompt token,
  past the reusable point. Moved it to just before the last token.
- The threaded Metal shim defined `thread` as a macro before `<thread>` was used, which broke
  the build. Moved the address-space macros after the shim's own code.
- Without split-file support the engine would have read only the first shard of a split model.
  Found while writing the round 1b script; fixed in iteration 21.
- A generated, committed copy of the Metal source went stale for five rounds (see round 6 on
  the Mac). Generated files now live in build/ only, with a test.
- A prefetch-queue limit of 1<<30 overflowed when multiplied by reads per expert, which disabled
  prefetch silently in the simulator. Fixed.
