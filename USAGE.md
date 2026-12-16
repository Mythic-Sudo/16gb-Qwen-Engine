# USAGE

## Build and test

    make            # builds everything; on macOS also the Metal tools
    make check      # unit tests: quant formats, Metal decode logic, GGUF parser, tokenizer, server

Needs Xcode command line tools and Python 3. No other dependencies. The tokenizer test skips
itself unless the Python `tokenizers` package is installed (`make check PYTHON=/path/to/python`).

## Round 1 run (one command)

    ./run_round1.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf [/path/to/iq4_xs.gguf]

Builds, tests, dumps every model given, measures the Mac and packs
`results/round1_<host>_<time>.tar.gz`. Takes about 15 minutes per model (`QUICK=1` for shorter
disk tests). Close other heavy apps first; the SSD and memory numbers are sensitive to them.

Optional: start your reference server (MoEShift or llama-server) with the same model and add
`REF_URL=http://127.0.0.1:<port>` (and `REF_PID=<its pid>` for its peak RSS). The run then
also collects reference token ids and benchmarks that server with the same client.

## Round 1b run (one command)

    ./run_round1b.sh /path/to/model.gguf          # or the -00001-of-0000N.gguf file of a split model

Runs the CPU reference engine on the real model for the first time, checks its token ids against
round 1's reference files (found in `results/round1_*/ref`, or set `REF_URL` to a running
reference server), records a routing trace, replays it through the cache simulator with this
Mac's SSD numbers, and times the GPU decode kernels. Packs `results/round1b_<host>_<time>.tar.gz`.
About 20 to 60 minutes; `QUICK=1` for a shorter run.

## Round 2 run (one command, supersedes round 1b)

    ./run_round2.sh /path/to/model.gguf          # or the -00001-of-0000N.gguf file of a split model

Everything round 1b did, plus the Metal forward pass: toy-model checks on Metal, the first real
Metal run compared with the CPU engine, reference ids on Metal, decode t/s at depths 0 to 15k with
peak RSS, an expert cache sweep, a real 2k-token prompt and a server TTFT test. Prints a summary
table and packs `results/round2_<host>_<time>.tar.gz`. `QUICK=1` for about 15 minutes.

## Round 52 run (agent turns, OpenBot / Pi traffic)

    ./run_round52.sh /path/to/model-00001-of-00002.gguf

About 25 minutes (estimate). Checks the SSD prefix store bit for bit on the real model, runs
OpenBot-shaped traffic through qe-server (`tests/test_openbot.py`: ~20k-token system prompt, Pi's
tools, thinking, tool turns, a new message, a second chat, a side request, then a restart), times
agent turns after a real 16k and 60k prompt with prompt read-ahead 3 vs 1, the 64k decode, perplexity
and the round 51 agent checks. Paste `results/round52_*/summary.txt` back.

## Round 51 run (the final round: M6 options, agent-ready server)

    ./run_round51.sh /path/to/model-00001-of-00002.gguf

About 16 minutes (estimate). Builds, runs the kernel, server and chat-template tests, times 4 vs 8
next-layer guesses, `--qos 1` and kernel 13 at 64k depth, 16 IO threads after a real 16k prompt,
the real 60k prompt with agent turns, a coding-agent loop through qe-server
(`tests/test_agent.py`) and the server benchmark. Paste `results/round51_*/summary.txt` back.

## Daily use (defaults after round 50)

    ./build/qe-server -m /path/to/model-00001-of-00002.gguf      # port 8095, model mac-mini-local
    ./build/qe run /path/to/model.gguf --gpu -p "Hello" -n 128    # one prompt from the shell

Defaults: Metal, 64k context, 8-bit KV, automatic expert cache (7.0 GB at the 10 GB budget; peak
about 9.4 GB measured with 7.0 GB), 4 next-layer guesses, prompt-lookup drafts off, bf16 decode
routers when exact. `--mem-budget-gb N` moves the cache size; `--expert-cache-gb G` sets it.
`--dec-kernel 13` selects the batched-load attention kernel (same sums as the default kernel 11).

Prompt reuse (round 52). The server keeps the live chat in memory and saves prompt prefixes to the
SSD (`~/.cache/qe-prefix`, 4 GB by default, least recently used dropped first, never below 2 GB of
free disk): the end of an agent's fixed part (tools and system prompt, at the first user message),
message starts every 8192 tokens, and the live chat whenever another request replaces it. A new
chat with the same system prompt, a side request (a title, a summary) or a server restart then
reloads the shared part instead of recomputing it. Restored state gives bit-identical logits.

- `--prefix-dir D`, `--prefix-gb G`, `--no-prefix-store`: where, how much, or off
- `--prefix-min N` (1024), `--prefix-gap N` (8192): smallest saved prefix, spacing of saves
- `--abort-every N` (8192): a streamed prompt stops at the next N-token step once the client hangs up
- `--log-requests DIR`: writes every request body as JSON (to see why a prompt was not reused);
  each request's log line already says where its prompt departs from the last one
- `--prefill-ahead N` (1): prompts read the next N MoE layers' missing experts ahead (round 52: 3 slower)
- `--prefill-guess 1|0` (1): prompts under 128 tokens read the next layer's experts from a router guess
- `--no-keep-reply-tokens`: rebuild each prompt from the request's text only (default: the reply's own
  tokens are kept where the request spells the same text, so the next turn reuses the whole reply)
- `--reply-checkpoints N` (3): checkpoints taken inside each reply, at control tokens
- `--tail-warm N` (32), `--tail-tokens N` (4096), `--tail-min N` (2048): after a prompt of tail-min or
  more new tokens, rank (0) or also read (N per layer) the experts its last tail-tokens tokens chose
  most (-1 off; round 53: decode after a 60k prompt 23.2 t/s vs 20.6)
- `--idle-advise-mb N` (0): when a request ends, ask the OS to read up to N MB of the experts recent
  prompts used most and that are not in a slot into its file cache, until the next request arrives
  (round 55; no process memory, outputs unchanged)
- timings also carry `expert_read_mb`, `expert_loads`, `expert_wait_s`, `kept_reply_tokens`
- responses carry `timings.cache_source` (none, live, memory, disk) and the store's read and write
  times; `usage.prompt_tokens_details.cached_tokens` counts reused tokens

## Round 54 run

    git pull && ./run_round55.sh /path/to/model-00001-of-00002.gguf

## Round 50 run (the final round; holds round 49)

    git pull && ./run_round50.sh /path/to/model-00001-of-00002.gguf

Every target with true defaults: real text at 64k depth, a real 2.5k, 16k and 60k prompt, agent
turns of 300 and 2000 new tokens, peak RSS, perplexity, the qe-server protocol test and `bench.sh`.
Times `--dec-kernel 13` and `--no-router-bf16` at 64k with bitwise logits checks. About 16 minutes,
an estimate.

## Round 49 run

    git pull && ./run_round49.sh /path/to/model-00001-of-00002.gguf

Device time by kernel at 64k decode, a 4k prompt and a deep turn; the real 60k prompt with 6.5 and
7.0 GB caches and 4 guesses. About 15 minutes, an estimate.

## Round 48 run (holds rounds 46 and 47)

    git pull && ./run_round48.sh /path/to/model-00001-of-00002.gguf

Rounds 46 and 47 with fewer repeats, about 13 minutes (an estimate). Every step has a hard time
limit and the whole run stops starting steps after 25 minutes (DEADLINE_S overrides). SKIP64=1
skips the 60k prompt.

## Round 47 run (round 45 runs on its own; round 47 holds round 46)

    git pull && ./run_round47.sh /path/to/model-00001-of-00002.gguf

Round 46's tests plus `qe mtp-test` on the eval text with `--vocab-cuts 8192,16384,32768,65536`.
About 18 minutes, an estimate. SKIP64=1 skips the 60k prompt.

## Round 46 run (round 45 runs on its own)

    git pull && ./run_round46.sh /path/to/model-00001-of-00002.gguf

Decode after a real 16k prompt with the OS file cache on (6.5 and 5.5 GB of our own cache, each
twice), one-draft speculative timing at 64k with the kept-state verify (`--spec-keep 1`, default)
against the re-run (`--spec-keep 0`), and a real 60k prompt with the file cache on. About 15
minutes, an estimate. SKIP64=1 skips the 60k prompt.

## Round 45 run (round 44 runs on its own)

    git pull && ./run_round45.sh /path/to/model-00001-of-00002.gguf

Decode after a real 16k prompt on 512 tokens of real text (4 / 6 guesses, `--prefetch-p`, no
guesses, 7.0 GB cache), one-draft speculative timing at 64k with drafts from a list
(`--draft-oracle-file F --oracle-acc A`), and a cache policy simulation on the recorded routing.
`--cache-classes 3` is now the default. About 10 minutes, an estimate.

## Round 44 run (round 43 runs on its own)

    git pull && ./run_round44.sh /path/to/model-00001-of-00002.gguf

Expert cache slots sized per layer (`--cache-classes N`, default 1) on real text at 64k depth, one
real 60k prompt with 3 classes then 512 tokens and agent turns, and a black-box reference engine
check on a 400-token prompt (`SKIP_REF=1` skips it). About 12 minutes, an estimate.

## Round 43 run (round 42 runs on its own)

    git pull && ./run_round43.sh /path/to/model-00001-of-00002.gguf

Decode at 64k depth on real text (`--force-file ids.txt` feeds the given tokens in order, so expert
misses look like a real reply), with guess counters, `--prefetch2 N` (guesses two MoE layers ahead),
guess queue and cache size variants, and one real 60k prompt then 512 tokens. `SKIP64=1` skips the
real prompt. About 12 minutes, an estimate.

## Round 42 run (round 41 runs on its own)

    git pull && ./run_round42.sh /path/to/model-00001-of-00002.gguf

Quality gate at 64k depth for the sparse picker with 2048, 8192 and 16384 keys (`--qsa-topk`), a
black-box reference engine check on a 16k prompt (if one is found; `SKIP_REF=1` skips it), and
64k decode timing with `--gemv1-split`. About 25 minutes, an estimate.

## Round 41 run (round 40 runs on its own)

    git pull && ./run_round41.sh /path/to/model-00001-of-00002.gguf

New defaults `--sync-mode 2 --dec-kernel 11`; `--release-ws` (hand the prompt workspace back to the
OS after each prompt); decode windows of 32 tokens and the machine's paging counters in `qe run`
output and JSON (`windows`, `decode_swapouts`, `decode_decompressions`). Times 64k decode with 6.5
and 7.0 GB expert caches and the real 60k prompt with and without `--release-ws`. Reads round 40's
picker result from `results/round40_*/qsa.txt`. About 15 minutes, an estimate.

## Round 40 run (supersedes rounds 2 to 39)

    git pull && ./run_round40.sh /path/to/model-00001-of-00002.gguf

Sparse attention picker (`--qsa 1`, `--qsa-var 0..31`, `--qsa-topk N`): gated on 16k real text,
then a timed 64k decode with it, plus everything from round 39. About 30 to 40 minutes, an
estimate (up to 5 extra gate runs of about 2 minutes each).

## Round 39 run (supersedes rounds 2 to 38)

    git pull && ./run_round39.sh /path/to/model-00001-of-00002.gguf

New prompt attention attm3 (`--attm 3`, or `--attm 4` past 4096 keys): gated on 16k real text and
timed on a 2000-token turn at 58k depth, plus everything from round 38. About 25 to 30 minutes, an
estimate.

## Round 38 run (supersedes rounds 2 to 37)

    git pull && ./run_round38.sh /path/to/model-00001-of-00002.gguf

Prompt attention attm2 past 4096 keys by default (`--attm 0`; `--attm 1` = the round 20 kernel),
a 16k real prompt with three GEMM layouts, plus everything from rounds 36 and 37. About 22 to 26
minutes, an estimate.

## Round 37 run (supersedes rounds 2 to 36)

    git pull && ./run_round37.sh /path/to/model-00001-of-00002.gguf

Decode sync modes (`--sync-mode 0|1|2`: event spins, per-layer hand-over, shared expert beside the
routing) at 64k and short context, plus everything from rounds 35 and 36. About 22 to 26 minutes,
an estimate.

## Round 36 run (supersedes rounds 2 to 35)

    git pull && ./run_round36.sh /path/to/model-00001-of-00002.gguf

Decode attention kernels 11 and 12 (`--dec-kernel 11|12`, the head-split float kernels with wide
loads) in qe-gpu test and the quality gate, plus everything from round 35. About 22 to 26
minutes, an estimate.

## Round 35 run (supersedes rounds 2 to 34)

    git pull && ./run_round35.sh /path/to/model-00001-of-00002.gguf

Prompt attention kernel attm2 (`--attm 2`, 64 keys per step) in qe-gpu test and the quality gate,
and an agent turn at 64k depth (`prefill_deep`: 2000 real tokens on 58000 tokens of cache, timed
and profiled). About 20 to 24 minutes, an estimate.

## Round 34 run (supersedes rounds 2 to 33)

    git pull && ./run_round34.sh /path/to/model-00001-of-00002.gguf

Decode attention kernel 10 (`--dec-kernel 10`, kernel 1's float arithmetic with wider loads) in the
quality gate, a gate noise floor (kernel 1 twice and with `--dec-splits 512`), prompt n-gram rows
read ahead on 32 threads (`--eg-readers 0` = off), and a 6.5 GB vs 7.5 GB expert cache. About 18
to 22 minutes, an estimate.

## Round 33 run (supersedes rounds 2 to 32)

    git pull && ./run_round33.sh /path/to/model-00001-of-00002.gguf

Round 32's quality gate (now also float kernel 4), prompt n-gram memory on all host threads
(`--eg-parallel 0` = one thread), and a 7.5 GB expert cache without the OS file cache
(`--no-page-cache --expert-cache-gb 7.5`). Prompt stream is on by default. About 18 to 22 minutes,
an estimate.

## Round 32 run (supersedes rounds 2 to 31)

    git pull && ./run_round32.sh /path/to/model-00001-of-00002.gguf

Round 31's run plus a quality gate: faster kernels are used only if they keep perplexity and
greedy choices on real text (16k-token prompt, then 512 scored tokens). Decode attention defaults
to kernel 1 (float). Teacher-forced check by hand:

    ./build/qe ppl MODEL --file text.txt -n 16513 --prefix 16000 --top-out k1.top --gpu --dec-kernel 1

About 18 to 22 minutes, an estimate.

## Round 31 run (supersedes rounds 2 to 30)

    git pull && ./run_round31.sh /path/to/model-00001-of-00002.gguf

Round 30's run plus the 64 x 128 prompt tile (`--tensor-gemm2 64`) on the 2.5k prompt; if it is
faster, the 60k prompt uses it. About 12 to 15 minutes, an estimate.

## Round 30 run (supersedes rounds 2 to 29)

    git pull && ./run_round30.sh /path/to/model-00001-of-00002.gguf

Round 29's run, plus attention kernel 1 vs 7 on real text, and two agent turns on the 2.5k prompt
with `--prompt-stream` off and on; the faster setting runs the 60k prompt. About 12 to 15 minutes,
an estimate.

## Round 29 run (supersedes rounds 2 to 28)

    git pull && ./run_round29.sh /path/to/model-00001-of-00002.gguf

Round 28's run with two agent turns after the real 60k prompt (+300 new tokens, then +2000), each
with its time to first token. About 10 to 14 minutes, an estimate.

## Round 28 run (supersedes rounds 2 to 27)

    git pull && ./run_round28.sh /path/to/model-00001-of-00002.gguf

Round 27's run without the settled piece, thread and expert-bench runs, plus attention kernels 8
and 9 in the kernel pick, the concurrent encoder on the best 64k setup, a prefill profile on the
2.5k prompt, and an agent turn after the real 60k prompt: the same prompt plus the reply plus 2000
new tokens, with its time to first token in the summary. About 10 to 14 minutes, an estimate.

To time an agent turn by hand: `./build/qe run MODEL --ids-file ids.txt -n 64 --follow-new 2000`.

## Round 27 run (supersedes rounds 2 to 26)

    git pull && ./run_round27.sh /path/to/model-00001-of-00002.gguf

Round 26's run, plus the pipelined MoE hand-over (`--pipe-moe 1` or `2`) at 64k and at short
context. The fastest hand-over and attention kernel then run together (`decode_64k_256_best`) and
for the decode after the real 60k prompt. Two more 2.5k-prompt runs compare `--tail-warm 0` and
`16` (warm the expert cache from the prompt's last tokens); the better one runs the 60k prompt.
About 15 to 18 minutes, an estimate.

## Round 26 run (supersedes rounds 2 to 25)

    git pull && ./run_round26.sh /path/to/model-00001-of-00002.gguf

Round 25's short run, plus tensor-op decode attention: qe-gpu test times kernels 5 to 7 at 64k and
the 64k runs use the fastest correct one (`--dec-kernel N`). About 15 minutes, an estimate.

## Round 25 run (supersedes rounds 2 to 24)

    git pull && ./run_round25.sh /path/to/model-00001-of-00002.gguf

A short run (about 15 minutes, an estimate): 64k decode with 256 KB read pieces, whole slices
(`--io-piece-kb 0`) and 16 I/O threads (`--io-threads 16`), a read sweep, short decode, a 2.5k
prompt, the real 60k prompt, perplexity and the chat check. Settled variants are no longer run.

## Round 24 run (supersedes rounds 2 to 23)

    git pull && ./run_round24.sh /path/to/model-00001-of-00002.gguf

Round 23's new runs, plus decode attention kernels 3 and 4 (`--dec-kernel`) at 15k and 64k, after
the real 60k prompt too, and a 7 GB expert cache. Runs measured before were dropped.

## Round 23 run (supersedes rounds 2 to 22)

    git pull && ./run_round23.sh /path/to/model-00001-of-00002.gguf

Everything from round 22, plus speculative decoding (`--spec 4`, same ids) on the long decode and
after the real 60k prompt, with and without the new few-token weight pass (`--no-few-gemm`).

## Round 22 run (supersedes rounds 2 to 21)

    git pull && ./run_round22.sh /path/to/model-00001-of-00002.gguf

Everything unmeasured from rounds 19 to 21, plus the staged-key 64k decode attention against the
round 19 kernel (`--dec-kernel 1`) and `--prefetch-k 12` / `--prefetch-queue 6`. Runs already
measured in earlier rounds were dropped to keep it short.

## Round 21 run (supersedes rounds 2 to 20)

    git pull && ./run_round21.sh /path/to/model-00001-of-00002.gguf

Everything from round 20. Expert reads now use the OS file cache (reclaimable, outside the process);
`--no-page-cache` gives the old bypass, and those runs go first. `--expert-cache-gb 8` is compared at
short context and at 64k.

## Round 20 run (supersedes rounds 2 to 19)

    git pull && ./run_round20.sh /path/to/model-00001-of-00002.gguf

Everything from round 19, with tensor-op GEMMs as the default (`--no-tensor-gemm` compared) and
`--tensor-attn` (prompt attention on tensor operations) compared on a 2.5k, 15k and 60k prompt and in
the perplexity. `--attn-tgs 0` gives round 19's fixed prompt key chunks.

## Round 19 run (supersedes rounds 2 to 18)

    git pull && ./run_round19.sh /path/to/model-00001-of-00002.gguf

64k numbers first: decode at 64000 tokens of context with the new split attention kernel, the round
16 kernels (`--dec-splits 0`) and `--concurrent`, then a real 60000-token prompt with 64 decode
tokens after it. SKIP64=1 leaves the long prompt out. Long prompts from a file of ids:
`qe run MODEL --ids-file ids.txt --gpu`.

## Round 18 run (supersedes rounds 2 to 17)

    git pull && ./run_round18.sh /path/to/model-00001-of-00002.gguf

Everything from round 17 with the measured event hand-over and round 11 kernel runs removed, 32x32
prompt tiles as the default (`--tile-shape 1` compared), and 128 decode tokens after each prompt with
and without `--no-prefill-demote`.

## Round 17 run (one command, short by default, supersedes rounds 2 to 16)

    git pull && ./run_round17.sh /path/to/model-00001-of-00002.gguf
    tail -F results/live.txt      # generated text, word by word, in another terminal

Everything from round 16, plus `qe mtp-test MODEL --file text -n 160 --gpu`: the model's own
next-token draft block under 14 readings, with the share of drafts that match the model's next
token. Paste back `results/round17_*/summary.txt`.

## Round 16 run (one command, short by default, supersedes rounds 2 to 15)

    git pull && ./run_round16.sh /path/to/model-00001-of-00002.gguf
    tail -F results/live.txt      # generated text, word by word, in another terminal

New flags for qe run, qe ppl and qe-server: `--moe-span N` (prompt MoE over N tokens at once,
default 2048, 0 = per chunk), `--no-mma-decode` (decode attention on the flash kernel),
`--no-wide-norm` (decode residual norms with one simdgroup a row). `--tile-shape` default is 1.
Paste back `results/round16_*/summary.txt`.

## Round 15 run (one command, short by default, supersedes rounds 2 to 14)

    git pull && ./run_round15.sh /path/to/model-00001-of-00002.gguf
    tail -F results/live.txt      # generated text, word by word, in another terminal

Adds `--tensor-gemm` (prompt GEMMs on Metal 4 tensor operations, off by default) and
`--tensor-gemm-min N` (smallest average tokens per group that uses it, default 16) to qe run, qe ppl
and qe-server. Compares it with the default in the GPU test, perplexity, a 2.5k and a 15k prompt.
Paste back `results/round15_*/summary.txt`.

## Round 14 run (one command, short by default, supersedes rounds 2 to 13)

    git pull && ./run_round14.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

Paste back `results/round14_<host>_<time>/summary.txt`. Watch the generated text while it runs:

    tail -F results/live.txt

New flags for `qe run` and `qe-server`:
- `--super-chunk N` (default 8192; 0 = off): prompts run layer by layer over spans of N tokens, so
  each layer's experts are read about once per span instead of once per 1024-token chunk. Costs
  about 33 KB per span token for the streams (about 270 MB at 8192, counted in the memory budget).
- `--live FILE` and `--live-title T` (`qe run` only): append each generated token's text to FILE as
  soon as it exists, under a header line.

## Round 13 run (one command, short by default, supersedes rounds 2 to 12)

    git pull && ./run_round13.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 10 to 15 minutes (estimate). Paste back `results/round13_<host>_<time>/summary.txt`; it holds
every number, the flag comparisons, the time splits, a chat sample and any failed step.
New flag for `qe run` and `qe-server`: `--event-moe` (off by default until measured): decode hands
the GPU the whole token at once; the GPU pauses at each MoE router on a shared event while the host
picks the experts and writes their offsets, then runs the cached experts, then the ones still loading.

## Round 12 run (one command, short by default, supersedes rounds 2 to 11)

    git pull && ./run_round12.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 10 to 15 minutes (estimate). `LONG=1` adds the 15k-token prompt with 1024- and 4096-token
chunks; `FULL=1` adds every long step. New flags for `qe run` and `qe-server`, all on by default:
- `--mma-attn 8|4|0`: prompt attention on the matrix units with 8 or 4 tokens per threadgroup; 0
  uses the round 10 kernel.
- `--no-dn-reg`: the round 10 delta-net prompt scan instead of the register-state one.
- `--tile-shape 2|1|0`: prompt GEMM tiles (2 picks 64x64 or 64x32 by tokens per expert, 1 always
  64x32, 0 the round 10 32x32).
- `--no-fast-q8`: the round 10 Q8_0 decode GEMV.
- `--no-fuse-gr`: run the gated-residual post step as its own launch.

## Round 11 run (one command, short by default, supersedes rounds 2 to 10)

    ./run_round11.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 10 to 15 minutes (estimate); `FULL=1` adds the long steps (about 1.5 hours more, estimate).
New flag for `qe run` and `qe-server`: `--no-overlap-io` (wait for all of a layer's expert reads
before any expert runs, the round 10 behaviour).

## Round 10 run (one command, supersedes rounds 2 to 9)

    ./run_round10.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 1 hour (estimate); about 30 to 40 minutes with `SKIP_CHECK=1 SKIP_15K=1` (estimate). Send back `results/round10_<host>_<time>.tar.gz`. Optional: `FULL=1` (decode at 15000 tokens of context),
`SKIP_CHECK=1`, `SKIP_15K=1` (skip the 15k-token prompt), `RUN_SEARCH=1` (short variant search).
New flags for `qe run` and `qe-server`:
- `--no-fast-q6k`: the old Q6_K GEMV.
- `--gemv1-rows N`: one-row GEMV for matrices with fewer than N rows (default 4096; 0 turns it off).
- `--no-flash-attn`: the old split-K decode attention and chunk attention.
- `--flash-chunk N`: keys per attention chunk in prompts (default 2048).
- `--commit-every N`: now 48 by default; 0 waits for each sync as before.
- `--profile-prefill` (`qe run`): device time by kernel during the prompt, per 1000 tokens.
The prompt now always prints a time split: blocked on the device, expert reads, other host work.

## Round 9 run (one command, supersedes rounds 2 to 8)

    ./run_round9.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 1.5 to 2 hours. Send back `results/round9_<host>_<time>.tar.gz`. Optional: `SKIP_SEARCH=1`,
`SKIP_DROP=1` (per-layer scan), `SKIP_REF=1` (no llama.cpp comparison), `REF_BIN_DIR=...`
(folder with llama-server and llama-perplexity, if the script does not find them).
New flags: `--host-gr` (gated-residual math on the CPU, the round 8 path), `--commit-every N`
(hand queued GPU work over every N launches; 0, the default, waits for each sync) and
`--profile-kernels` (device time by kernel during decode; slow). `qe ppl` takes
`--nll-out file` and `--chunk C`. New map options: `opt dn_beta 2sigmoid`, `opt dn_qscale off`,
`opt dn_l2 off`, `opt gr_reduce sum`, `opt out_reduce sum`, `opt hc_down_div 1` and
`opt debug_drop 3,7` (the first three and debug_drop run on the CPU engine only).

## Round 8 run (one command, supersedes rounds 2 to 7)

    ./run_round8.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 1 hour (SKIP_SEARCH=1 skips the 25-minute search). Send back
`results/round8_<host>_<time>.tar.gz`. New map options: `opt dn_gate silu` (old delta-net gate),
`opt eg_gate sigmoid` (no signed square root), `opt eg_eos off` (no history reset at eos).

## Round 7 run (one command, supersedes rounds 2 to 6)

    ./run_round7.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

About 1 hour (QUICK=1: shorter). Send back `results/round7_<host>_<time>.tar.gz`.
Diagnostics on the CPU engine (map file lines): `opt debug_layers 4` runs only the first 4
layers; `opt debug_skip delta,engram` leaves those sublayers out.

## Round 6 run (one command, supersedes rounds 2 to 5)

    ./run_round6.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf

Pass the first file of a split model. Takes about 1 to 2 hours (QUICK=1: shorter). Optional:
`REF_URL=http://127.0.0.1:8080` (a running reference server) or `REF_DIR=dir` for the token-id
check. Send back `results/round6_<host>_<time>.tar.gz`.

Perplexity of any text: `./build/qe ppl model.gguf --file text.txt -n 128 [--gpu] [--map file]`.
A map file holds `opt <name> <value>` lines that override `src/tensor_map.def`; the variant
search writes the best one to `results/round6_*/model1/vs/best.map`.

## Round 5 run (one command, supersedes rounds 3 and 4)

    ./run_round5.sh /path/to/model.gguf

Everything round 4 did, plus a cold prefill of the ~15k-token prompt with the round 5 prompt
kernels on, with `--no-tile-gemm`, with `--no-seq-kernels`, and with both off (the round 4 path),
generated ids compared (`pf5_summary.txt`). Packs `results/round5_<host>_<time>.tar.gz`.
`QUICK=1` for a short run.

Flags (qe run and qe-server): `--no-tile-gemm` uses the per-token GEMM for prompt chunks;
`--no-seq-kernels` uses per-token delta-net, attention and MoE-glue launches in prompt chunks.
Both are on by default and only affect prompt processing.

## Round 4 run (one command, supersedes round 3)

    ./run_round4.sh /path/to/model.gguf

Everything round 3 did, plus speculative decoding measured on and off (`--spec 0`, `4`, `8`) on a
"rewrite this file" prompt, short and after ~15k tokens of context, with the generated ids
compared, and reference ids checked both with drafts on and off. Plain decode speeds (depth
series, cache sweep) run with `--spec 0` so they stay comparable with round 2. Packs
`results/round4_<host>_<time>.tar.gz`. `QUICK=1` for a short run.

## Round 3 run (one command, supersedes round 2)

    ./run_round3.sh /path/to/model.gguf

Everything round 2 did, plus the layer-major prefill: the same 2k prompt with the old
token-by-token prefill and the new one (ids must match), and a cold prefill of a real ~15k-token
prompt at chunk sizes 512, 1024, 2048 and 4096 with peak RSS. The server test now uses a ~15k-token
prompt (cold, then warm). Packs `results/round3_<host>_<time>.tar.gz`. `QUICK=1` for a short run.

## Device (Metal) path

    build/qe run model.gguf -p "text" -n 64 --gpu [--expert-cache-gb auto|G] [--mem-budget-gb 10]
        [--fake-past N] [--attn-chunk 64] [--gemv-sg 4] [--no-fast-iq4xs] [--prefill-chunk 1024] [--json out.json]

- `--expert-cache-gb auto` (default with `--gpu`) sizes the expert cache from the memory budget
  and prints the plan. A number sets it directly.
- `--fake-past N` starts at depth N with random KV contents, to time decode at long context
  without a long prefill. The generated text is meaningless with it.
- `--prefill-chunk N` (default 1024): prompt tokens processed together, one layer at a time.
  Larger chunks read each expert fewer times but use more memory (about 0.2 GB per 1024 tokens,
  subtracted from the automatic cache size). `0` restores the token-by-token prefill. The same
  flag works on `qe-server`.
- `--spec K` (default 4, on `qe run` and `qe-server`): greedy decode proposes up to K draft
  tokens by prompt lookup (the most recent earlier match of the last 3, then 2 tokens) and checks
  them in one pass; only drafts equal to the greedy token are kept, so the output is the same as
  `--spec 0`. Sampling with temperature above 0 does not use drafts. `qe run --logits` turns
  drafts off (it needs every step's logits). `--spec 0` turns it off.
- `build/qe-shim run ... --gpu-shim` runs the same kernels on CPU threads (tests only, slow).

## Tools

    build/qe info <model.gguf> [--all-kv]       metadata, tensor families, expert layout
    build/qe tensors <model.gguf>               every tensor (TSV)
    build/qe plan <model.gguf> [--budget-gb 10] memory split estimate
    build/qe check-tensors <model.gguf>         dequantize sample rows of every tensor
    build/qe tokenize <model.gguf> [-|text]     token ids (JSON); --pieces shows pre-tokens
    build/qe detokenize <model.gguf> ids...     bytes of tokens
    build/qe expert-bench <model.gguf> [--cache] random expert reads from SSD
    build/qe-gpu test [model.gguf]              Metal kernels: correctness and speed (GEMV, attention, delta-net)
    build/qe arch <model.gguf> [--map file]     layer description; lists unmapped tensors (exit 2)
    build/qe run <model.gguf> [-p text | --ids 1,2,3] [-n 32] [--threads N] [--expert-cache-gb G]
                 [--trace routing.txt] [--json out.json] [--logits out.f32] [--f32-kv] [--no-prefetch]
                                                CPU reference engine, greedy; the correctness oracle
    python3 tests/check_ref.py --model M --ref DIR   token ids vs reference files
    build/cache_sim [--trace routing.txt] ...   expert cache simulator (results are simulated)
    python3 tools/round1b_sim.py --dump d.json --run r.json --trace t.txt [--ssd s.json]
    build/metalbench, build/ssdbench <file>, build/cpubw    hardware probes (--json out)
    python3 tools/gguf_dump.py <model.gguf> [--json out]    header dump, no dependencies
    python3 tools/limits.py [--dump d.json] [--hw dir] [--quant IQ4_XS] --md   limits

## Server

    build/qe-server -m <model.gguf> [--port 8095] [--host 127.0.0.1] [--model-name mac-mini-local]
        [--mem-budget-gb 10] [--expert-cache-gb auto|G] [--ctx 65536] [--cpu]
    (Metal by default on the Mac; --cpu selects the slow CPU reference engine)
    build/qe-server --stub [--port 8095]     protocol-only backend for client testing

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE or not).
Request fields: `messages` (roles system, developer, user, assistant, tool; content as a string or
text parts), `stream`, `stream_options`, `max_tokens` / `max_completion_tokens`, `temperature`,
`top_p`, `top_k`, `seed`, `stop`, `tools`, `tool_choice` (`none` leaves calls as text; other values
let the model call, decoding is not constrained), `reasoning_effort` (`none`/`minimal` = off, `low`,
`medium`/`high` = high, `xhigh`), `thinking_budget_tokens` (top level, in `chat_template_kwargs`,
or `thinking.budget_tokens`), `chat_template_kwargs.enable_thinking` and `.preserve_thinking`.

Round 51: the prompt follows the model's own chat template (system line "Reasoning effort is set
to ...", tool schemas, `<tool_call><function=..><parameter=..>` calls, a `tool` role, a generation
prompt that opens the think block); `tests/test_chat_template.py` checks it against the template
rendered by jinja2. Message text is tokenized without control tokens. Reasoning streams as
`reasoning_content`; tool calls come back as OpenAI `tool_calls` (when streaming, as OpenAI streams them:
the first piece names the call as soon as `<function=name>` is generated, then each parameter is
added to `arguments` once it is complete) with `finish_reason` `tool_calls`; arguments are typed by each tool's JSON schema. An assistant
turn sent back without its reasoning, if it matches a reply this server generated, gets that
reasoning back (`--no-restore-reasoning` turns this off); reasoning sent back as `<think>...</think>`
text in the content goes to the think block. A client that sets
`chat_template_kwargs.preserve_thinking` to false drops earlier turns' reasoning, so each new user
message computes the history again; the request log says so, and `--preserve-thinking always` keeps
the reasoning (the template's own default) whatever the client asks. Each request adds one line to
`~/.cache/qe-requests.log` (`--request-log F`, `--no-request-log`): reuse, prompt time, the first
token's parts, when the answer started after the reasoning, and the total. Send
the assistant turn back with its `reasoning_content` and `tool_calls` and the next request reuses
the whole earlier prompt (`usage.prompt_tokens_details.cached_tokens`); without the reasoning (and no restore) it
reuses everything up to that turn. The last chunk carries `usage` and `timings`.
Agent setup (Pi or any OpenAI-compatible agent): base URL `http://127.0.0.1:8095/v1`, model
`mac-mini-local`, any API key.

After each reply the server feeds the tokens every next turn starts with (the end of the reply and
the next role's header) while the agent runs its tool or you type, so the next turn has a little
less to compute. A request that arrives stops it at once. `--no-prefeed` turns it off.

`--tail-merge N` (default 512): a prompt tail of up to N new tokens runs as one pass, the last token
included, with the same checkpoints; `--tail-merge 0` runs it as three passes. `--prefill-bridge 1`
(default off, Metal only): the GPU waits at an event between prompt buffers; measured slower. `--prefill-overlap 1`
(default on since round 61; `--prefill-overlap 0` turns it off): in short prompt chunks the shared expert runs while the host routes; round 60: same ids and ppl, 16k follow-up turns 0.66-0.68 s instead of 0.70-0.77 s. `--gr-upmix 1`
(default off): each decode gated-residual read runs its gate, up GEMV and mix as one launch; round 60: same ids, no speed gain. `--pair-gemv 1`
(default off): decode routers, the shared gate/up, and the expert combine with the shared add run as one launch each; round 60: same ids, no speed gain. `--dn-fuse 1`
(default off): each decode delta-net step runs as two launches instead of five; unmeasured.

`-m` runs the Metal engine on the Mac (`--cpu` for the reference engine). Extra flags: `--threads N`, `--expert-cache-gb G`, `--ctx N`, `--f32-kv`, `--map file`.

## Benchmark

    QE_MODEL=/path/model.gguf ./bench.sh               start this engine's server and bench it
    URL=http://127.0.0.1:8080 PID=<pid> ./bench.sh     bench any running OpenAI-compatible server

Writes `results/bench_<time>.json`: cold prefill t/s for a ~15k prompt, warm TTFT with the same
prefix, decode t/s, and peak RSS when a PID is given.
