# HANDOFF

State after round 1b (2026-12-13, iterations 0 to 24). Read this first when picking the work up.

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

## What does not exist yet

- The GPU forward pass that chains those kernels per token (round 2). Plan:
  1. One command buffer per token; expert slot table on the GPU; CPU involved only on a miss.
  2. Layer-major prefill: the whole prompt goes through one layer before the next, so each
     layer's experts are read from SSD once per prompt. Batched GEMM kernels with simdgroup
     matrices for prefill; chunked delta-rule scan for the delta-net layers.
  3. Compare every layer's output against `qe run --logits` on the CPU oracle.
- Hyper-connections and PLE are implemented from assumed formulas and refuse to run if shapes
  differ; the round 1 dump decides.
- A repack tool that stores each expert's gate/up/down together (simulated +2.5%).

## Round 1b (`./run_round1b.sh model.gguf`)

Produces, per model: `arch.txt` (unmapped tensors), a first real forward pass, a token-id check
against round 1's reference files, a routing trace with real next-layer prediction recall, the
simulator replay of that trace at 9 to 10 GB RSS, and GPU timings of the decode kernels.

## Next steps once round 1b results arrive

1. `arch.txt`: map any unmapped tensors in `tensor_map.def`, fix assumed HC/PLE forms.
2. `check_ref.txt`: if ids differ, use `qe run --logits` on the shortest failing prompt and
   compare against the reference server's logits (n_probs) to find the first wrong layer.
3. `sim.txt`: real hit rates decide IQ4_XS feasibility under 10 GB and the cache policy.
4. `gpu_test.txt`: choose the attention chunk size; fix any kernel that fails on Metal.
5. Write the GPU forward pass (above) and measure decode and prefill with `bench.sh`.

## Open assumptions

Listed in NOTES.md. The biggest: the real tensor names and the HC/PLE formulas.
