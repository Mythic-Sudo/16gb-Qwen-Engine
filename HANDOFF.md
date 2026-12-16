# HANDOFF

Final state after round 61 (2026-12-16, iterations 0 to 150). Start the server with
`./build/qe-server -m /path/to/model-00001-of-00002.gguf` (port 8095, model mac-mini-local); every
measured win is on by default. Code lives in the private GitHub
repo Mythic-Sudo/16gb-Qwen-Engine, branch main, one commit per round. The cloud thread writes the
code; the Claude Code session on the Mac mini pulls, runs `./run_round<N>.sh` and reports.

### Round 61 (run_round61.sh, the final round)

- Round 60 measured: `--prefill-overlap 1` keeps ids and ppl and makes 16k follow-up turns 0.66-0.68 s
  (0.70-0.77 without), so it is on by default now. `--gr-upmix 1 --pair-gemv 1` cut decode launches
  from 1328 to 1049 a token with the same ids but no speed gain (22.4 t/s): they stay off.
- Round 61 measured the final defaults: 64k decode 21.6 to 22.2 t/s (optional launch flags 22.3,
  same ids), OpenBot turns 0.78 to 1.5 s (640 new tokens 3.2 s), 16k +20-token turns 0.65 to 0.74 s,
  16k ids same on a rerun, ppl 2.74, peak 9.59 GB, test_agent 13 of 13, protocol 43 of 43.

### Round 60 (measured, see LIMITS)

- Round 59 was stopped early with no summary. Round 60 adds `--prefill-overlap 1` (the GPU runs the
  shared expert while the host routes a short chunk) and compares it with the defaults. It also
  times `--gr-upmix 1 --pair-gemv 1 --dn-fuse 1` at 64k (each decode gated-residual read in 3 launches instead of 5; same sums
  on the shim) and profiles a 20-token turn by kernel. Each delta-net step also drops from 5
  launches to 2 under `--dn-fuse 1` (same logits on the shim).

### Round 59 (run_round59.sh, stopped early)

- Round 58 measured: one-pass tail makes short turns 0.1 to 0.3 s faster with the same ids and ppl,
  so it is the default now. The bridge stays off (no gain, cold prompts slower).
- Round 59 checks the default against `--tail-merge 0`, repeats the 16k turns, and names the busy
  system process.

### Round 58 (measured, see RESULTS iteration 145)

- Round 57 measured: short turns 0.9 to 1.7 s, of which 0.2 to 0.6 s is GPU start-up gaps over about
  250 buffers and 126 syncs; 64k decode 21.0.
- Round 58 adds `--tail-merge 512` (a turn's prompt tail in one pass) and `--prefill-bridge 1` (the GPU
  waits at an event between prompt buffers). Both off until the script shows same ids and faster
  turns; then make them default.

### Round 57 (measured, see RESULTS iteration 143)

- Round 56 measured: +300-token turns 2.72 s (was 3.69), short turns about 1 s, 64k decode 21.6.
- Round 57 reports device start-up gaps, buffers and syncs per prompt and per decode token, runs 64k
  decode first, last and with spin off, and splits a 16k turn's prompt time.

### Round 56 (run_round56.sh, pushed 2026-12-16 when the Mac was free)

- Turns that come back without their reasoning (Pi without the Qwen format) get it restored, so the
  reply is reused instead of computed again each turn. `~/.cache/qe-requests.log` holds one line per
  request: after the user has used the agent, its last lines show where real turns spend time.
- A client that turns `preserve_thinking` off is named in the request log ("client asked to drop
  earlier reasoning"); `--preserve-thinking always` (off by default) keeps it. Use it only if the log
  shows that line and the agent's answers look the same.
- Short prompt chunks (up to 512 tokens) sync as decode does (`--prefill-spin 0` turns it off).
  The next run should time 16k OpenBot turns with 512 and 0.
- After a reply, the server feeds the next turn's fixed opening tokens (end token, role header)
  while the agent works (`--no-prefeed` turns it off). The server log says how many it fed each time.
- The next run should run OpenBot with and without `--no-reasoning-back`, and paste the tail of the
  user's own request log.

- Streamed tool calls arrive as OpenAI streams them: the name once `<function=name>` is read, then
  each parameter as it is completed. Round 55 showed the server's own first-token time for a
  24-token turn at 16k was about 0.8 s, but a reply that opens with a call showed nothing until the
  whole call was generated (2.1 to 3.1 s). No run script is pushed while the Mac must stay free.
  The next run should rerun OpenBot (first piece times) and test_agent with streamed calls.
- Next cuts from round 55's parts: in a 24-token turn the device is busy 0.34 s of 0.8 s, and the
  host waits on it 0.66 s with only 0.1 s of read waits. About 0.2 s is per-layer round trips, and
  the device time is the many experts a small batch touches.

### Round 55 (measured, see RESULTS iteration 137)

- Idle read-ahead: no gain, stays off. The 6.5 GB cache was slower, so the default stays at 7.0 GB.

### Round 54 (measured, see RESULTS iteration 136)

- Going back to an earlier chat keeps its reply tokens (chats sharing a system prompt were taken
  for one); prompt checkpoints outlive reply ones; cache fill after long prompts default.
- Run `./run_round54.sh`. Read each OpenBot row's expert MB and wait: short turns are bound by SSD
  reads of missing experts (estimate from round 53's waits); the next step for near-instant turns
  depends on those numbers.

### Round 53 (measured, see RESULTS iteration 135)

- Store restores bit-identical (pass history per row), router-guessed reads for short prompts,
  read-ahead back to 1, the reply's own tokens kept across turns, per-request expert read stats,
  `--tail-tokens`. See RESULTS iteration 134.
- Run `./run_round53.sh`. Keep `--prefill-guess 1` if 16k agent turns are not slower than 0 and ids
  match. Make `--tail-warm 32 --tail-tokens 4096` the default only if decode after the 60k prompt is
  faster with the same ids. Splits 512 vs 256 at 64k: default only if faster with same ids.
- Next: use the 64k kernel profile to pick the decode kernel to rework.

### Round 52 (work reopened 2026-12-16 for agent turns; unmeasured on Metal until its summary)

- Prompt reuse across chats, side requests and restarts: SSD prefix store (src/prefix_store.cpp,
  `--prefix-dir/--prefix-gb/--no-prefix-store`), see USAGE "Prompt reuse". Prompt read-ahead
  `--prefill-ahead 3` (was 1). Client hang-up stops long prompts. `--log-requests DIR` and the
  departure point in each log line show why a real agent's prompt was not reused.
- Run `./run_round52.sh`; tests/test_openbot.py is the OpenBot/Pi-shaped check. Keep read-ahead 3
  only if the 16k and 60k agent turns are faster than with 1 and ids match.
- Next if turns are still slow: read the user's own request log for where OpenBot prompts depart;
  faster deep prompt attention; decode at 64k (attention at full bandwidth).

### Final state (round 51, measured on the Mac)

- Numbers per target: LIMITS.md, first table. Warm decode at 64k 22.9 to 23.3 t/s; 60k prompt 404
  t/s; agent turn +300 after 60k 3.06 s; same-prefix follow-up 0.53 to 0.94 s; peak 9.41 GB; ppl 2.74.
- Defaults (all measured lossless): 8-bit KV, automatic 7.0 GB expert cache with 3 size classes,
  4 next-layer guesses, sync mode 2, decode kernel 11, bf16 copies of the routers, no speculative
  drafts, no sparse picker, effort "high" thinking in the server.
- Options kept for later rounds (same ids, gains within noise): `--prefetch-k 8` (+0.6 to 1.0 t/s on
  warm 64k text, lower after agent turns in round 49), `--qos 1`, `--dec-kernel 13`, `--io-threads 16`.
- Server: follows the model's own chat template; tool calls come back as OpenAI tool_calls;
  reasoning as reasoning_content; agent turns reuse the earlier prompt. tests/test_agent.py passed
  13 of 13 on the real model.
- Tried and dropped: prompt-lookup and MTP speculative decoding (slower at 64k even with every
  draft right), the sparse attention picker (fails the quality gate), attm3 prompt attention (fails
  the gate), gemv1 split, concurrent encoders, event/pipe MoE hand-over, guess filters, releasing
  prompt scratch memory.
- Next steps, by expected gain (estimates): decode attention at full memory bandwidth (8.3 ms
  toward about 4.3 at 64k); faster prompt attention deep in the context (55% of a 60k prompt);
  fewer SSD expert reads right after a long prompt; recalibrate the cache rule for an IQ4_XS file.

### What changed since round 11, and what is untested

- Targets are now at 64k context (user, 2026-12-15): decode over 30 t/s, prompt over 600 t/s.
- Bar from the user: MoEShift decodes about 20 t/s at 64k on the same Mac.
- Agent use (user, 2026-12-15): time to first token on an agent turn matters as much as decode;
  MoEShift takes about 3 s. Prefix reuse already keeps KV and recurrent-state snapshots
  (max_snapshots 4); round 28 measures a 60k prompt then +2000 new tokens (--follow-new).
- Quality rule (user, 2026-12-15): no quality loss. A speed change becomes default only if real-text
  perplexity stays within noise and differing greedy choices are near-ties (top-2 gap under 0.1).
- Round 48: rounds 46/47 cut to about 13 minutes; each step under `limit` with a 25-minute run
  deadline. Future scripts keep that shape (round 45 spent hours in one cache_sim sweep).
- Round 47: round 46 plus `qe mtp-test` again (14 wiring readings of the draft block) with
  `--vocab-cuts`: agreement when the draft picks among the first N token ids only (a cut draft head).
  Decides whether a GPU MTP draft is worth building, and with which reading and head size.
- Round 46: --spec-keep 1 (default): verify passes keep the delta-net conv and S state after each
  token in device slots (dn_conv_seq / dn_scan / dn_scan_reg write slot t when t < SeqArgs.pos0;
  GpuModel::verify_keep / verify_take). A rejected draft copies one slot back (copy_f32) and takes
  that row's logits: no capture() before the pass, no second pass. KV and the n-gram ring are
  position-indexed, so rows of rejected tokens are rewritten later. Not used with the picker on.
  --trace records decode tokens only (--trace-prompt for the old token-by-token prompt).
- Round 45: --cache-classes 3 default (round 44 measured). --prefetch-p P skips next-layer guesses
  whose softmax share of the guessed logits is under P (stats.guess_skipped). qe run
  --draft-oracle-file F (ids from the first prompt token; the fake past is put in front) and
  --oracle-acc A (changes about 1-A of the drafts) time speculative decoding for a draft source of
  a given quality. Note: qe run defaults to --spec 4; arg_after takes the first copy of a flag.
- Round 44: --cache-classes N gives the expert cache N slot sizes (up to N caps chosen to cut
  padding; each MoE layer uses the smallest cap that fits its experts). CachePolicy keeps free and
  evictable lists per class; ExpertCache::layer_slots(il) replaces slot_bytes(). Same slots per
  layer in every class. Test hook QE_CACHE_SPLIT_TEST=1 puts odd layers in a second class.
- Round 43: decode after a real 60k prompt (round 41: 13.6 t/s) has 24 to 47 expert misses per token;
  the fake 64k cache's greedy text repeats and hides that. qe run --force-file feeds real text in
  decode (out still records greedy choices). Guess counters always on (GpuModel::guess1_/guess2_,
  ForwardStats pred2_*, cache_prefetch_hits/cache_prefetches; windows add guess hits per token).
  --prefetch2 N: the router of the MoE layer after next also runs on each layer's input
  (pred_logits_ now 3E floats) and its top N are queued as guesses.
- Round 42: --gemv1-split (gemv1s_f32/f16/bf16: one row per threadgroup, sub-blocks shared by up to
  8 simdgroups, summed per lane in gemv1's order; shim ppl identical). Round 40 measured the picker at
  29.9 t/s at 64k (dense 24.2) but it failed the 16k gate; round 42 gates it at 64k depth with wider
  key budgets and checks a black-box reference engine, if present, to see which computation it runs.
- Round 41: defaults sync_mode 2 and dec_kernel 11 (both measured in round 39; kernel 11 passed the
  16k gate). --release-ws: GpuModel::prefill wraps CpuModel::prefill with workspace_pages(false/true),
  which madvises the prompt-only scratch buffers (Device::scratch_pages, Metal only). qe run prints
  decode windows and VM paging counters. Open question: decode after a real 60k prompt is 15.4 t/s
  against 23.9 on a fake cache; round 41 measures whether paging explains it.
- Round 40: --qsa 1 sparse attention picker in decode (cpu_model.cpp qsa_pick is the reference;
  gpu_model.cpp qsa_keys / qsa_select; kernels qsa_* and attn_decs_*; shim entries in
  tests/shim_device.cpp). --qsa-var bits pick unclear details. Off by default until the gate passes.
- Round 39: --attm 3 / 4 (attm3_256, query rows read from device memory in 64 x 64 blocks, K and V
  128 dims per load; separate library with QE_ATTM3). Unmeasured; default unchanged until it passes
  the gate.
- Round 38: --attm 0 default (attm2_256 past 4096 keys; passed the round 35 gate). Measured round 35:
  60k prompt 388 t/s, agent turn +300 3.13 s, +2000 8.05 s.
- Round 37: --sync-mode 1|2 (decode hand-over: Device::signal_mark / spin_until, GpuModel::sync_to,
  per-layer commit in the decode loop, shared expert before the sync in mode 2). Unmeasured.
- Round 36: --dec-kernel 11 / 12 (attn_dechv in kernels.metal: head split plus wide loads; shim
  bit-identical to kernel 1). Round 34 measured kernel 10 as the gated default: 19.5 t/s at 64k.
- Round 35: --attm 2 (attm2_256 in kernels_mpp_attn.metal under QE_ATTM2, own library
  MetalCtx::load_att2): prompt attention with 64 keys per step and the softmax on all threads.
  Default stays attm_256 until the gate passes. Unmeasured.
- Round 34: --eg-readers 32 (CpuModel::engram_prefetch_start/take/end, engram_row_ids; prompt
  n-gram rows read ahead), --dec-kernel 10 (attn_decv), gate noise floor, 6.5 vs 7.5 GB cache.
  Unmeasured.
- Round 33: --prompt-stream 1 default; prompt n-gram memory on all host threads
  (CpuModel::engram_apply_many, engram_gather_many; --eg-parallel); gate also tries float kernel 4;
  7.5 GB expert cache without file cache tested. pipe-moe, 64x128 tiles, concurrent: measured, off.
- Round 32: --dec-kernel default back to 1 (float); qe ppl --prefix/--top-out; run --json "gaps";
  run_round32.sh gates kernel 7, the fastest kernel and --tensor-gemm2 on 16k real text. Unmeasured.
- Round 31: --tensor-gemm2 N (gemmm2_ 64x128 tensor-op tile, own library MetalCtx::load_optional2).
  Unmeasured.
- Round 30: --prompt-stream 1 (ExpertCache::set_prompt_mode; prompt reads keep the decode set),
  real-text id check of attention kernels 1 vs 7. Unmeasured.
- Round 29: two agent turns (+300, +2000 new tokens) after the 60k prompt. Unmeasured.
- Round 28: defaults --dec-kernel 7 (back to 1 in round 32 until the quality gate passes) and --io-piece-kb 512 (round 26 Mac: 20.2 t/s at 64k);
  attention kernels 8/9 with parallel softmax; concurrent encoder on the best 64k setup; a 2.5k
  prefill profile. Unmeasured.
- Round 27: pipelined MoE hand-over in decode (--pipe-moe 1|2, off; Device::hold, wait_sent,
  spin_wait; GpuModel::pipe_fill / pipe_drain). The script picks the faster of off/1/2 at 64k and
  uses it with the fastest attention kernel for _best and the decode after the 60k prompt. Also
  --tail-warm 0|N (CpuModel::warm_from_tail, ExpertCache::warm with its own warm read queue), chosen
  from three 2.5k-prompt runs for the 60k prompt. Unmeasured.
- Round 26: tensor-op decode attention (--dec-kernel 5/6/7, kernels_mpp_dec.metal, one library per
  variant); the run script picks the fastest correct one from qe-gpu test. Unmeasured.
- Round 25: expert reads split into 256 KB pieces over the I/O threads (--io-piece-kb 0 = old,
  --io-threads N); expert-bench times layer reads by misses and piece size. Unmeasured.
- Round 24: tensor-op prompt attention and decode kernel 1 default (round 22 Mac); head-split
  64k decode attention (--dec-kernel 3 or 4, same ids); 7 GB expert cache tried. Unmeasured.
- Round 23: gemmn_* few-token weight pass for verify passes (default, --no-few-gemm = old);
  speculative decoding timed at 64k after the real prompt. Unmeasured.
- Round 22: attn_dec2 (64k decode attention with staged keys, default, --dec-kernel 1 = old),
  --prefetch-k and --prefetch-queue. Round 18 on the Mac: decode 21.9 t/s, 64k decode 9.2 t/s.
- Round 21: expert reads through the OS file cache by default (--no-page-cache = bypass), 8 GB
  expert cache compared. Unmeasured.
- Round 20: tensor-op GEMMs default, moe-span 4096, --tensor-attn (prompt attention on tensor
  operations, own library, off), longer prompt key chunks (--attn-tgs). Unmeasured. Round 17 on the
  Mac: 64k decode 8.7 t/s, prompt 251 t/s at 21k with tensor-op GEMMs, MTP agreement 45%.
- Round 19: split-K decode attention kernel attn_dec (default, --dec-splits 0 = off), concurrent
  decode encoder (--concurrent, off), qe run --ids-file, a real 60k-token prompt in the run script.
  Unmeasured. Round 14 on the Mac: 64k decode 5.5 t/s.

- Round 18: 32x32 prompt tiles default (round 13 Mac: 222 t/s), prompt experts demoted in the
  cache after a prompt (--no-prefill-demote). Unmeasured.

- Round 17: `qe mtp-test` (MTP draft block readings, CPU draft with the main model on Metal) and a
  traced 256-token decode for the real next-layer expert guess recall. Nothing else changed.

- Round 16: tile shape 1 (64x32) is the default again (round 12 Mac: 161 t/s vs 66 t/s for 64x64).
  `--moe-span 2048`: inside a super-chunk span, the MoE of each layer runs once over 2048 prompt
  tokens (2 chunks of 1024) so each expert is read once per 2048 tokens; `--moe-span 0` is round 15.
  Decode attention on attn_mma4 (`--no-mma-decode` is the flash kernel), aimed at the 10 t/s decode
  after a 20k prompt. Decode residual norms with 256 threads a row (`--no-wide-norm`). Shim tests
  pass; untested on Metal: everything, including the extra workspace for moe-span (about 0.4 GB).

- Round 15: `--tensor-gemm` (off by default), Metal 4 tensor-op prompt GEMM in kernels_mpp.metal,
  compiled apart on first use (`QE_NO_TENSOR_OPS=1` skips it). Entirely untested: compile, results,
  speed. Make it the default once the GPU test passes and the 15k prompt is faster.

- Round 14: `--super-chunk` spans (on by default) and `--live`. Untested on Metal: buffer views
  (`setBuffer` offset = view base + argument offset), real expert-read savings at 15k.

- Round 13: `--event-moe` (off by default). Untested on Metal: shared-event waits inside a command
  buffer, the host spin wait (60 s timeout aborts with a message), and whether the GPU time per
  command buffer now includes the time spent waiting on the host (it likely does).

- Prompt attention on the matrix units (`--mma-attn`), register-state delta-net scan (`--no-dn-reg`),
  64-wide prompt GEMM tiles (`--tile-shape`), faster decode Q8_0 GEMV (`--no-fast-q8`), fused
  gated-residual post step (`--no-fuse-gr`). All pass the CPU-thread shim tests on toy shapes.
  Untested: Metal compile of the new kernels, real speed, threadgroup memory limits (attn_mma8
  with head dim 256 uses 26 KB).
- Open: expert reads during a 15k prompt. Each 1024-token chunk touches nearly all experts of
  every layer (about 12 GB) while the cache holds 6.2 GB, so chunks re-read experts. `LONG=1`
  compares 1024 and 4096-token chunks; a layer-major pass over the whole prompt is the next step
  if reads dominate.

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

1. Faster prefill compute. Round 3 added the layer-major structure (`GpuModel::prefill_chunk`,
   `moe_batch`); round 5 added chunk kernels (`delta_seq`, `attn_seq`, `dn_scan`) and the tiled
   GEMM (`gemm_tile`, 8x8 f32 simdgroup matrices). Still missing: attention with query tiles that
   share key reads, a half-precision tile path, and tile decoders for the IQ2/IQ3/IQ1 formats.
   `pf5_summary.txt` in the round 5 results says which part to take next.
2. Fewer syncs per token: keep a slot table on the device and only sync on a miss; encode the
   next layers ahead. Move HC/PLE glue onto the device once the real forms are known.
3. Token embedding rows by pread instead of mmap (smaller RSS).
4. Shim adapter for the fast IQ4_XS GEMV, so the toy tests cover it (Metal covers it in `qe-gpu test`).
5. Repack tool: one read per expert (simulated +2.5%).

## Round 10 (`./run_round10.sh model-00001-of-00002.gguf`)

Reading the results, in order:
- ppl_gpu and the chat lines: the new defaults should give about 1.36 and readable chat. If chat
  is still garbled, compare with round 9's best_chat run (same reading, other code paths).
- Lines ending "same ids" or "ids DIFFER": each new kernel against the old one. A difference late
  in a 64-token run on a near tie is rounding; a difference in the first tokens is a bug, so turn
  that kernel off by default.
- decode_0 against round 9's 16.9 t/s, and the kernel table: what is left of q6_k and q8_0.
- decode_15000 against decode_15000_oldattn: attention cost at the target context.
- prefill_real and the prefill split and kernel table: what the prompt spends time on now.
- prefill_15k: t/s and peak RSS at the target prompt size (goal above 600 t/s, under 10 GB).
Next steps by likely size: the MoE routing sync per layer (40 per token) and the expert reads
(13 ms per token in round 9); a half-precision tile path for prompt GEMMs; the sparse attention
indexer for contexts above 2048 tokens (see LIMITS.md).

## Round 9 (`./run_round9.sh model-00001-of-00002.gguf`)

Reading the results, in order:
- `reference` lines in summary.txt: if llama.cpp was found, its perplexity on the same text and
  the greedy id match. A reference NLL far below ours confirms a wrong part remains.
- `best_logit_scale`: far from 1 means a scale is lost near the output (output mixer, norms).
- `by_position`: error that grows with position points at state (delta-net) or rope.
- `drops`: layers whose removal lowers the error; look at that layer kind's math first.
- Variant search: any new option kept (delta-net beta/q-scale/l2, mixer reduce, down scale).
- Speed: decode_0 against decode_0_hostgr shows what the device gated residual gained, and the
  two must give the same ids. prefill_real and prefill_15k show the chunked prompt speed;
  prefill_real_tbt is the same prompt token by token and should give the same ids. Each decode
  line now splits the time per token: waiting on the device (and the device's own busy time),
  expert reads, and host work. decode_profile lists device time by kernel. decode_0_commit48 tests
  early hand-off of GPU work; if it gives the same ids and is faster, make it the default. Pick the
  next speed step from that split: large host time means encoding or syncs (the MoE routing sync,
  40 per token, is next); large expert reads mean cache policy or prefetch; large device time
  means the kernels in the profile table.

## Round 8 (`./run_round8.sh model-00001-of-00002.gguf`)

Mean NLL with the fixed defaults on CPU and Metal, then each fix undone (shows which fix moved
NLL), then a full-depth search. If NLL is still near 12.4, the next suspects in order: the
n-gram hash form (xor vs add, token order; the docs only say signed int64 overflow), the
gated-residual split of the 260 down rows, the attention q/gate layout, v-head mapping in the
delta-net. Public API pages used: NVIDIA Megatron-Bridge `modeling_qwen4_exp.*` and NeMo
AutoModel `qwen3_8_flash_next.*` (Qwen3.8-Flash-Next is the same model family as Qwen4-Exp).

## Round 7 (`./run_round7.sh model-00001-of-00002.gguf`)

Finds the wrongly read part on the CPU engine: variant search by depth, a depth profile and an
ablation table (`model1/vs/variant_search.json`, printed in `summary.txt`). Then Metal against the
CPU engine on the best reading; this is the first run of the current kernels on Metal, so expect
`metal: pipeline ... failed:` or "Metal compile failed" lines in `gpu_test.txt` and fix those first.
If no option brings NLL well under 12.4, the profile and ablation point at the layer kind whose
math needs another look (delta-net, attention, MoE, gated residual read, n-gram memory).

## Round 6 (`./run_round6.sh model-00001-of-00002.gguf`)

Round 5 showed the real model layout (RESULTS.md). Round 6 loads it and picks the open details:
`qe ppl` on Metal and on the CPU engine with the default reading, then `tools/variant_search.py`
(about 25 runs per pass), then generation, reference ids and timing with `best.map`.
Reading the results:
- Mean NLL near 12.4 everywhere: a basic part is still wrong (the search only moves one option
  at a time). Compare CPU and Metal NLL first; if they differ, the device path has a bug.
- Mean NLL below about 3 with sensible generated text: the reading is right in substance. Then
  get reference ids (REF_URL) and check exact greedy matches up to 2048 tokens.
- `metal: pipeline ... failed:` lines in `gpu_test.txt` name any kernel the Mac compiler refuses.
Next after round 6: move the residual streams and n-gram memory onto the device, layer-major
prefill for this layout, the sparse indexer once its scoring rule is known, IQ4_XS speed.

## Round 5 (`./run_round5.sh model.gguf`)

Round 4 plus a cold-prefill A/B (`pf5_summary.txt`): new kernels, `--no-tile-gemm`,
`--no-seq-kernels`, both off. If ids differ between the round 5 and round 4 paths at the first
generated tokens, compare `--logits` of `--no-tile-gemm` against both to see which part moved.
If a new kernel fails to compile or crashes on Metal, both flags turn it off while it is fixed.
The stderr lines "tiled prefill GEMM in use for <format>" name the weight formats that got tiles.

## Round 4 (`./run_round4.sh model.gguf`)

Round 3 plus speculative decoding on and off (`spec_summary.txt`: decode t/s, acceptance, ids
compared with `--spec 0`) and reference ids with and without drafts. If ids differ with drafts
on Metal, first try `--no-fast-iq4xs` (same kernel family on both paths); if they still differ,
turn drafts off by default (`--spec 0` in `qe-server`) and compare logits of the verify pass and
plain decode on the first differing step.

Speculative decoding code: `CpuModel::feed`, `sample`, `draft`, `spec_rewind`, `forward_multi`
(CPU default) and `GpuModel::forward_multi` (verify pass through `prefill_chunk` with logits).
The n-gram table in the second shard is not used yet; `qe run` lists any n-gram/draft tensors
or keys at load, and `dump.txt` shows the rest. Next: read that table as a second draft source
when prompt lookup finds nothing.

## Round 3 (`./run_round3.sh model.gguf`)

Round 2 plus the layer-major prefill: old vs new prefill on 2k tokens (generated ids must match,
`prefill_same_ids.txt`), cold prefill of ~15k tokens at chunk sizes 512 to 4096, server TTFT at
~15k tokens.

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
