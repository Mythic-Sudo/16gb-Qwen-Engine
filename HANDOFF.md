# HANDOFF

State at the end of round 1 build (2026-12-13). Read this first when picking the work up.

## Where things are

- Source and git history: `/mnt/project-files/qwen4-engine/` (one commit per kept iteration).
- Round tarballs: `/mnt/project-files/qwen4-engine-rounds/round<N>.tar.gz`.
- The user runs each round on the M6 Mac mini and sends back `results/round<N>_*.tar.gz`.

## What works (verified without a Mac)

- GGUF v2/v3 reader; CPU dequantization of 22 formats, bit-exact against an independent decoder.
- Metal GEMV kernels for the same 22 formats, plus an IQ4_XS fast path; decode math checked on
  the CPU through a C++ shim. They have not yet been compiled by Metal or timed.
- Tokenizer (byte-level BPE from GGUF metadata), exact against a reference BPE.
- OpenAI-compatible server with streaming, reasoning_content, thinking budget, stops and tool
  calls as text, on a stub backend.
- Hardware probes, expert I/O benchmark, limits calculator, bench client, reference-id collector.

## What does not exist yet

- The model forward pass (attention, gated delta net, hyper-connections, PLE, router, experts).
  Deliberately not written before the real tensor names and metadata are known: guessing them
  would mean rewriting. Round 1's dump provides them.
- Expert cache and SSD streaming inside the engine (the I/O pieces exist; the cache does not).

## Next round (round 2), once round 1 results arrive

1. Read `model*/dump.txt` and `info.txt`: tensor names, shapes, types, metadata keys, chat template.
2. Check `gpu_test.txt`: every format compiles and is correct on Metal; compare the IQ4_XS fast
   kernel against the generic one on MoE shapes; fix anything that fails first.
3. Read `ssdbench.json`, `metalbench.json`, `expert_bench_*.json`; rerun `tools/limits.py` with
   them and replace the tables in LIMITS.md.
4. Write the CPU reference forward pass from the dump (slow, exact, f32), check it against
   `ref/len_*.json` token ids, then port layer by layer to Metal, comparing each layer's output
   with the CPU reference.
5. Add routing logs to measure the real expert hit rate per cache size.

## Open assumptions

Listed in NOTES.md. The biggest: architecture details are unknown until the dump.
