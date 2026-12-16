# LIMITS

## Final state (round 60 defaults plus `--prefill-overlap 1`; round 61 on the same defaults: 64k decode 21.6 to 22.2 t/s, turns 0.65 to 1.5 s, ppl 2.74, 9.59 GB)

| Target | Goal | Measured (round 60) |
|---|---|---|
| Decode, warm, 64k depth | > 30 t/s | 22.4 to 22.9 t/s (round 59: 22.8) |
| OpenBot turns, 20k system prompt, warm | near instant | 0.75 to 1.5 s for 17 to 92 new tokens; 3.1 s for 640 |
| Agent follow-up, +20 tokens at 16k | near instant | 0.66 to 0.68 s with `--prefill-overlap 1` (0.70 to 0.77 without) |
| First 16k prompt, cold | > 600 t/s | 30.6 s for 16410 tokens (about 540 t/s, server) |
| Peak memory | < 10 GB | 9.60 GB (OpenBot server), 8.85 GB (64k decode) |
| Quality | no loss | ppl 2.74, nll 1.0082, unchanged since round 43 |

- Round 60 also timed 280 fewer decode launches a token (`--gr-upmix 1 --pair-gemv 1`, same ids):
  no gain (22.4 t/s), because device time (32 ms) is memory traffic, not launch overhead. They stay
  optional, with `--dn-fuse 1`.
- 64k decode a token: about 32 ms on the device and 9.5 ms waiting for SSD expert reads. 30 t/s
  needs both cut.

### Round 51 table (kept for the 60k numbers)

| Target | Goal | Measured (true defaults) | Best seen |
|---|---|---|---|
| Decode, warm, 64k depth | > 30 t/s | 22.9 / 23.3 t/s | 25.2 (round 43, 7.5 GB cache); 23.9 with `--prefetch-k 8` |
| Decode right after a real 60k prompt | > 30 t/s | 18.0 t/s | 20.4 (round 50) |
| Prompt, 60k / 16k | > 600 t/s | 404 / 566 t/s | 414 (round 48) / 567 (round 50) |
| Agent turn, +300 tokens after 60k | < 3 s | 3.06 s | 3.01 s (round 39) |
| Agent follow-up, same prefix (3.6k) | about 1 s | 0.94 / 0.53 s | 0.53 s |
| Peak memory | < 10 GB | 9.41 GB | 8.80 GB (round 49, 6.5 GB cache, slower decode) |
| Quality | no loss | ppl 2.74, nll 1.0082, same as round 43 | |
| Server decode at 3.6k | | 28.6 / 33.3 t/s | 33.4 |

- Decode at 64k is bound by memory traffic: device time is about 31 to 33 ms a token (attention
  reads 655 MB of 8-bit KV at about 79 GB/s, half the M6's 153.6 GB/s; weights about 1.6 GB), plus
  9 to 17 ms of SSD expert reads. 30 t/s needs both cut; not reached without dropping experts or
  quality.
- Prompt: about 404 t/s at 60k (attention 55% of the time deep in the context). 600 t/s at 60k would
  need prompt attention about 2x faster and the other prompt work cut too (estimate).
- Agent turn of 300 new tokens after 60k: about 3.0 s, of which about 1.35 s waits for SSD expert
  reads and about 1.6 s is device time. A turn that resends the same prefix reuses it (round 51).
- Reply reuse (round 53): the next turn keeps the reply's own tokens only where the client's copy
  spells the same bytes; a client that edits the reply (trims thinking, rewrites a tool call)
  recomputes from the edit on.
- Short agent turns (round 55): a 24-token turn at 16k takes about 0.8 s before its first token
  (device 0.34 s, the rest per-layer round trips and 0.1 s of expert reads). A tool call streams from
  its name on (round 56), but the agent can run the tool only when the whole call is generated, at
  decode speed (about 25 t/s at 16k).
- Speculative decoding (prompt lookup or the model's MTP block) loses at 64k even with every draft
  right (round 48), so it is off by default. The sparse attention picker fails the quality gate.
- The automatic cache size is calibrated on this model (peak = cache + about 2.3 GB at 64k context);
  a model with bigger resident weights (an IQ4_XS file) needs that number measured again.

Every number below the first section is an ESTIMATE computed before the engine ran on the Mac. Nothing here is
a measurement. Round 1's run (`./run_round1.sh`) dumps the real GGUF header and measures the M6, and
`tools/limits.py` then recomputes all of this from facts. Those recomputed files land in
`results/round1_*/model*/limits.md` and replace the tables below in round 2.

## Known limits of the round 10 engine on the real Qwen4 layout

These are facts about the code, not estimates.
- Round 10: attention is still dense. The new register-resident attention makes long prompts
  fast, but for contexts above 2048 tokens the result differs from a reference that uses the
  sparse indexer (top 2048). The 15k-token prompt test measures speed and memory, not exactness.
- Round 10: prompts now run layer-major in chunks on the device for this layout (round 9: 87 t/s
  on 2544 tokens). The items below marked round 8 are kept for history.
- Round 40: `--qsa 1` runs a sparse attention picker built from public descriptions of Qwen4's
  indexer (block mean of indexer keys, norm, rope; per-head relu dot scores summed; top 512
  blocks of 4 plus the open block). It runs in decode only; prompts stay dense, and speculative
  decoding is off when it is on. Some details are guesses (see `--qsa-var`), so it is off by
  default until a reading passes the 16k quality gate. Without it, attention runs dense, which
  equals the sparse result only while the context is at most 2048 tokens.
  Round 42 measured it at 64k depth: nll +0.009 with 2048 keys, +0.012 with 8192 and 16384, and
  choices that are not near-ties change. Wider budgets do not help, so the reading of the picker is
  likely wrong. It stays off.
- Black-box reference ids are not available: the installed llama-server (build 12774) stops with
  "unknown pre-tokenizer type: 'qwen4'" (round 44). Correctness rests on the CPU engine, the
  shim and the perplexity checks.
- Gated residual streams and the n-gram memory run on the host CPU between device steps. Decode
  pays several syncs per layer for them, so round 6 decode speed is not representative.
- Prefill on this layout falls back to token-by-token; the layer-major chunk path does not
  cover the residual streams yet.
- The MTP block (blk.40) is skipped. It could later serve as a draft model.
- The n-gram memory reads its rows with pread from the 10.7 GiB table, so the table is not
  mapped into the resident set.
- Details the public descriptions leave open (stream split order, hash combine and token order,
  attention q/gate layout, delta-net v-head mapping) are options chosen by perplexity. As of
  round 7 the engine's predictions on the real model were near random; round 8 fixes three
  formulas but is unmeasured. Until NLL is well under random, greedy ids will not match.

## Method

Decode reads, for every token: all dense weights (attention, router, shared expert, norms), the
LM head, the KV cache of the full-attention layers up to the current position, the recurrent
state of the linear-attention layers, and the 8 routed experts of each of the 40 layers. The time
per token is bounded below by bytes read divided by bandwidth: GPU memory bandwidth for anything
resident, SSD bandwidth for expert misses. SSD reads overlap with GPU work, so the bound is
roughly max(GPU time, SSD time) plus a small non-overlapped share. Kernel launch and sync costs
are added per layer.

`tools/limits.py` implements this. Inputs: the GGUF dump (or the assumed architecture below), the
hardware JSON files from round 1, the RAM budget (10 GB), context (15k) and KV bits (8).

## Assumptions used until the dump arrives

- Architecture is Qwen3.5-35B-A3B-like: 40 layers, hidden 2048, 256 experts with top-8, expert
  FFN 512, one shared expert of 512, vocabulary 248k, one full-attention layer in four
  (16 query heads, 2 KV heads, head dim 256), the rest gated delta-net linear attention.
  Hyper-connections and PLE rows are not counted yet; the dump shows their real size.
- This layout gives 34.6B parameters total and 2.9B active per token, which matches "35B-A3B".
- M6 hardware: GPU read bandwidth 150 GB/s (85% reachable), SSD 3.0 GB/s for 1 MiB random reads
  and 3.5 GB/s sequential (a 256 GB internal SSD is slower than larger ones), 2 us per kernel
  dispatch, about 3 GB for macOS and apps.
- The IQ3_XXS file is described as 15.5 GB; the assumed layout prices it at 13.8 GB, so about
  1.7 GB is in tensors the assumption does not know about (likely PLE rows and the mixed
  higher-bit tensors). The dump settles this.

## IQ4_XS build (the target quality)

No IQ4_XS file has been dumped yet. The estimate re-prices the same parameters with experts at
IQ4_XS (4.25 bits per weight), other matrices at the higher of their current bits and 4.25, and
the LM head at Q6_K, which is the usual recipe for an IQ4_XS GGUF. If the user's IQ4_XS file
uses a different recipe, run `./run_round1.sh` on it and the real numbers replace these.

#### IQ4_XS (ASSUMED (no dump yet): Qwen3.5-35B-A3B-like layout)

- File size estimate: 18.6 GB (experts 17.1, dense 0.76, LM head 0.42)
- One expert in one layer (gate+up+down): 1.67 MB; active experts per token: 535 MB
- Read every token besides experts (dense, head, KV at 15000 ctx, recurrent state): 1393 MB
- Under a 10 GB budget: resident 2.51 GB, expert cache 7.49 GB = 44% of experts; OS page cache may hold ~3.0 GB more
- GPU time per token with every expert hit: 16.1 ms, ceiling 62 t/s
- Cold prefill must stream all experts once: 4.9 s at 3.5 GB/s sequential
- Cold prefill of 15000 tokens: 92 TFLOP; at half of 8.0 TFLOPS peak about 23 s, 656 t/s

| expert hit rate | SSD MB/token | SSD ms | decode bound t/s | SSD GB/s needed for 30 t/s |
|---|---|---|---|---|
| 0.60 | 214 | 71.3 | 13.6 | 6.42 |
| 0.70 | 160 | 53.5 | 17.9 | 4.81 |
| 0.80 | 107 | 35.7 | 26.3 | 3.21 |
| 0.90 | 53 | 17.8 | 49.4 | 1.60 |
| 0.95 | 27 | 8.9 | 62.2 | 0.80 |
| 1.00 | 0 | 0.0 | 62.2 | 0.00 |

## IQ3_XXS build (the current GSQ-RCO file)

#### AS_IS (ASSUMED (no dump yet): Qwen3.5-35B-A3B-like layout)

- File size estimate: 13.8 GB (experts 12.3, dense 0.76, LM head 0.42)
- One expert in one layer (gate+up+down): 1.20 MB; active experts per token: 385 MB
- Read every token besides experts (dense, head, KV at 15000 ctx, recurrent state): 1393 MB
- Under a 10 GB budget: resident 2.51 GB, expert cache 7.49 GB = 61% of experts; OS page cache may hold ~3.0 GB more
- GPU time per token with every expert hit: 14.9 ms, ceiling 67 t/s
- Cold prefill must stream all experts once: 3.5 s at 3.5 GB/s sequential
- Cold prefill of 15000 tokens: 92 TFLOP; at half of 8.0 TFLOPS peak about 23 s, 656 t/s

| expert hit rate | SSD MB/token | SSD ms | decode bound t/s | SSD GB/s needed for 30 t/s |
|---|---|---|---|---|
| 0.60 | 154 | 51.4 | 18.7 | 4.62 |
| 0.70 | 116 | 38.5 | 24.5 | 3.47 |
| 0.80 | 77 | 25.7 | 35.8 | 2.31 |
| 0.90 | 39 | 12.8 | 66.3 | 1.16 |
| 0.95 | 19 | 6.4 | 67.1 | 0.58 |
| 1.00 | 0 | 0.0 | 67.1 | 0.00 |

## What the tables mean for the goals

- The all-resident decode ceiling is about 60 to 67 t/s for both builds, so GPU bandwidth is not
  what stands between the engine and 30 t/s. The expert hit rate and the SSD are.
- For IQ4_XS, 30 t/s needs a hit rate of about 0.82 or better at 3 GB/s, or a faster SSD read
  path. The 10 GB budget holds about 44% of the IQ4_XS experts in our own cache (61% for
  IQ3_XXS). The OS page cache, which does not count toward RSS, can hold roughly 3 GB more, so the
  effective cache is about 60% of IQ4_XS experts.
- Whether 60% of the experts gives an 82% hit rate depends on how skewed routing is over a real
  conversation. Round 1's `expert-bench` uses uniform random routing, which is the worst case;
  round 2 logs real routing from the model and measures the hit rate per cache size.
- Levers if the hit rate falls short, in order of expected value: (1) lossless speculative
  decoding with the n-gram table in the second GGUF shard and prompt lookup, which verifies
  several tokens per pass over the dense weights and reuses expert loads across them; (2)
  prefetching the next layer's experts from the current hidden state, which hides SSD latency
  but does not reduce bytes; (3) placing experts in the cache by measured frequency.
- Decode with the IQ3_XXS file should clear 30 t/s at a hit rate of about 0.75, which the
  larger cache share makes likely.

## Prefill (cold 15k tokens)

- Compute: about 4.7 GFLOP per token for dense plus active experts (the LM head runs only for
  the last token), plus about 18 TFLOP total for causal attention over 15k tokens in 10
  full-attention layers. Total about 89 TFLOP.
- At an assumed 4 TFLOPS reached (half of an assumed 8 TFLOPS matrix peak), that is about 22 s,
  or about 650 to 680 t/s. Round 1 measures the matrix peak (`metalbench`). If the M6 GPU's matrix hardware (Metal tensor operations) is usable, the rate
  could be 2x to 3x higher. Round 2 measures the matrix throughput directly.
- I/O: a 15k-token prompt touches nearly every expert, so prefill processes layer by layer and
  streams each layer's experts once (17 GB for IQ4_XS, about 5 s at 3.5 GB/s), overlapped with
  compute. I/O is not the bound.
- Warm TTFT: with the shared prefix kept in the KV cache and the recurrent state checkpointed
  at the end of the prefix, only the new suffix is computed. A 200-token suffix is expected to
  take well under 1 s.

## Memory (10 GB peak RSS)

- Resident: dense weights 0.76 GB, LM head 0.42 GB, KV cache at 8 bits for 64k context
  1.3 GB (only 10 layers have a KV cache), recurrent state 63 MB, workspace 0.6 GB. Total about
  2.5 GB before the expert cache.
- Expert cache: the rest of the budget, about 7.5 GB, as fixed slots in one Metal buffer so the
  GPU addresses experts by slot offset (the GEMV kernels already take per-matrix offsets).
- The token embedding table is not loaded; one row per token is read from the file.
- The KV cache is sized for 64k but only pages that hold tokens count toward RSS: at the 15k
  working size it is about 0.3 GB, not 1.3 GB. The GPU path allocates it in growing chunks so a
  15k conversation never pays for 64k (planned; expected 1 GB less RSS at 15k).
- With a 10 GB peak RSS target, the expert cache gets about 6.5 GB at 15k context, not 7.5 GB.
  `tools/round1b_sim.py` sizes the cache this way for 9, 9.5 and 10 GB targets.
- Delta-net state: 30 layers x 32 heads x 128 x 128 floats = 63 MB, read and written every token.
  At an assumed 120 GB/s that is about 1 ms per token (3% of the budget at 30 t/s). Keeping it
  in f32 is required for token-exact output.

## Decode budget at 64k context (30 t/s = 33 ms a token)

All figures are estimates from the round 9 tensor dump and round 23 Mac timings, with about
128 GB/s usable memory bandwidth assumed.

- Weights read per token: about 2.25 GB (LM head 0.42, projections 0.84, gated-residual 0.36,
  routed experts 0.33, shared experts 0.13, routers 0.09). At 128 GB/s: about 17 ms.
- 8-bit KV at 64k: 10 layers x 64k x 2 kv heads x 512 bytes = 655 MB, about 5 ms.
- Floor with everything resident and no gaps: about 22 ms (45 t/s).
- Round 23 measured 67.5 ms: attention 22, other device work 25.7, expert reads 12.2 (34.7 right
  after a real 60k prompt), host gaps about 7.6.
- To reach 33 ms: attention to about 6 (round 26), other device work to about 19, reads and host
  gaps together under 3 (rounds 25 and 27). Beyond the floor, verifying 2 tokens per weight pass
  with the model's draft head (45% agreement in round 17) is the remaining lever.

## Decode attention at 15k context

- 10 full-attention layers x 15k tokens x 2 kv heads x (256 + 256) bytes = 154 MB of 8-bit K/V
  per token. The split-K kernel reads each K/V row once for all 8 query heads of its kv head.
  At an assumed 100 GB/s effective that is 1.5 ms per token. `qe-gpu test` times it at 15k.

## Sync points per decode token (to measure in round 2)

As built in round 2: one host round trip per MoE layer (40) plus one per token, so 41 per token
without hyper-connections and about 120 with the host-side HC glue. At an expected 0.1 to 0.2 ms
per round trip (estimate, not measured) that is 4 to 8 ms per token, which alone caps decode
near 120 to 250 t/s without HC and 40 to 80 t/s with HC. Round 2's `syncs_per_token` and decode
numbers decide whether the plan below is needed first or HC moves to the device first.

Measured in round 8: 121 syncs per token and 8.3 to 8.9 t/s decode, with the HC math (Q8_0
down/up matvecs of about 4.4 MB per sublayer) on the CPU. Round 9 moves it to the device; the
estimate is about 42 syncs per token (40 MoE routing, 1 n-gram memory, 1 final). Unmeasured.


- Router top-k must reach the CPU only when an expert misses the cache. Plan: the GPU looks up
  each selected expert in a slot table; on all hits it proceeds without the CPU. On a miss it
  signals the CPU through a shared event, the CPU reads the expert from SSD into a free slot,
  and signals back. Round 1's `metalbench` measures that ping-pong latency.
- One command buffer per token, with layers encoded ahead. The sampled token is the only
  required readback when nothing misses.
