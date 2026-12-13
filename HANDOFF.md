# HANDOFF

State after round 2 (2026-12-13, iterations 0 to 32). Work paused on the user's request to save
their plan limits; round 2 is packaged and waits for a run on the Mac. Read this first when picking the work up.

## Where things are

- Source and git history: `/mnt/project-files/qwen4-engine/` (one commit per kept iteration).
- Round tarballs: `/mnt/project-files/qwen4-engine-rounds/round<N>.tar.gz`.
- The user runs each round on the M6 Mac mini and sends back `results/round<N>_*.tar.gz`.
- Nothing in this repo has run on the Mac yet unless RESULTS.md says "measured on the Mac".

## What works (verified without a Mac)

- GGUF v2/v3 reader, including split files (`-00001-of-0000N.gguf`) as one model.
- CPU dequantization of 22 formats, bit-exact against an independent decoder.
- Tokenizer (byte-level BPE from GGUF metadata), exact against a reference BPE.
- Tensor-name mapping table (`src/tensor_map.def`) and a metadata-driven layer description
  (`src/arch.*`). `qe arch model.gguf` lists anything the table does not cover (exit code 2).
- CPU reference forward pass (`src/cpu_model.*`): gated full attention with an 8-bit KV cache,
  gated delta-net (flat or grouped projections), MoE with a gated shared expert, prefix reuse
  with delta-net state checkpoints. Matches an independent numpy model on toy GGUFs within
  1.7e-4, 0 greedy mismatches. This is the correctness oracle; it is slow by design.
- Expert cache (`src/expert_cache.*`): fixed slots, async SSD loads, O(log n) LRU/LFU/LRFU
  eviction, next-layer prefetch with a queue limit of 2.
- Cache simulator (`build/cache_sim`) using the same cache code, plus a sweep script.
- Server on the CPU backend (`qe-server -m`), with SSE, reasoning_content, thinking budget,
  tool calls as text and prefix reuse.
- Metal kernels: GEMV for 22 formats (IQ4_XS fast path), and decode-layer kernels (norms, RoPE,
  8-bit KV store, split-K attention, delta-net, router top-k). Decode-layer kernels run on CPU
  threads through `tests/msl_shim` and match double-precision math within 5e-7.

- Device forward pass (`src/gpu_model.*`, `src/metal_device.mm`, `src/device.h`): the whole decode
  step runs on Metal; the host only reads router ids once per MoE layer to fill cache slots and
  prefetch. HC/PLE glue runs on the host between device steps. Verified on toy models through the
  CPU-thread shim (`build/qe-shim`); never run on Metal yet.
- `qe-server` uses Metal by default on the Mac. Expert cache size is automatic from a 10 GB budget.

## What does not exist yet (in priority order)

1. Layer-major batched prefill on the device. Prefill today is token by token (decode path), far
   from 600 t/s. Plan: process a chunk of the prompt (for example 512 tokens) through one layer
   before the next, so each layer's experts are read once per chunk; batched GEMM with simdgroup
   matrices; group tokens by expert; chunked delta-rule scan for delta-net layers; attention with
   query tiles over the 8-bit KV. Check it against `qe run --gpu` logits on toy models.
2. Fewer syncs per token: keep a slot table on the device and only sync on a miss; encode the
   next layers ahead. Move HC/PLE glue onto the device once the real forms are known.
3. Token embedding rows by pread instead of mmap (smaller RSS).
4. Shim adapter for the fast IQ4_XS GEMV, so the toy tests cover it (Metal covers it in `qe-gpu test`).
5. Repack tool: one read per expert (simulated +2.5%).

## Round 2 (`./run_round2.sh model.gguf`)

Supersedes round 1b. Produces a summary table (`summary.txt`): Metal vs CPU ids, reference id
checks, decode t/s and peak RSS at depths 0 to 15k, cache sweep at 15k, a real 2k prompt, routing
recall and the cache simulation, and server TTFT.

## Next steps once round 2 results arrive

1. `check.txt`: the Metal toy checks must pass; if not, the failing kernel is named there.
2. `model1/arch.txt`: map unmapped tensors, fix assumed HC/PLE forms.
3. `metal_vs_cpu.txt` and `check_ref_*.txt`: if ids differ, compare `--logits` of the two engines
   on the shortest failing prompt to find the first wrong layer.
4. `summary.txt`: decode at 15k and `syncs_per_token` decide between sync reduction (step 2 above)
   and expert I/O work; the cache sweep and `sim.txt` decide the IQ4_XS cache size under 10 GB.
5. Then layer-major prefill (step 1 above), measured with `bench.sh`.

## Open assumptions

Listed in NOTES.md. The biggest: the real tensor names and the HC/PLE formulas.
