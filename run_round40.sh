#!/bin/bash
# Round 40: one command. Supersedes rounds 2 to 39 (their unmeasured checks are kept below).
# New in round 40:
#   --qsa 1: Qwen4's sparse attention picker on the 10 attention layers during decode. Every 4 tokens
#   the model's own indexer keys (indexer.k_proj) are averaged, normed and roped into one key per
#   block; each new token's indexer query (4 heads of 128) scores every block (sum of relu dots) and
#   attention reads only the best 512 blocks (2048 keys) plus the open block. At 64k that is about
#   2050 of 64000 keys per layer. The public write-ups leave a few details open, so --qsa-var picks
#   one reading (bit 1 layer norm, 2 rope pairing, 4 rope on the last dims, 8 rope at the block's
#   last position, 16 norm weight +1 flipped). The quality gate (16k real text, 512 tokens scored at
#   16k depth, where the picker keeps 2048 of 16000 keys) tries reading 0, then others until one
#   passes the unchanged rule. Prompts stay dense. The 64k decode is timed with --qsa 1 and the
#   reading that did best; if one passed, the real 60k prompt run decodes with it.
# New in round 39:
#   --attm 3 (attm3_256): prompt attention that reads the query rows straight from device memory
#   (attm3_qh writes them as contiguous 64 x 64 blocks) instead of copying a query slice into
#   threadgroup memory four times per 64-key tile, and loads K and V 128 dims at a time. Per tile:
#   11 threadgroup barriers instead of 18, 32 KiB of threadgroup writes instead of 48. Same partials
#   and same half-precision math as attm2_256 (products may sum in another order). --attm 4 uses it
#   past 4096 keys, like the default does attm2. qe-gpu test checks it against the double reference;
#   if it compiled and is correct, the 16k quality gate runs it (rule unchanged) and the agent-turn
#   shape at depth (2000 tokens on 58000) runs with it. If it passes the gate and is faster at
#   depth, the 60k prompt uses --attm 4.
# New in round 38:
#   --attm 0 is the default: prompt attention switches to attm2_256 once a chunk's keys pass 4096.
#   16k real prompt with three GEMM layouts: default, --tensor-gemm2 256 (64 x 128 tiles when an
#   expert group averages 256 tokens or more) and --moe-span 8192 (twice the tokens per expert
#   group). Same ids expected; the faster one (by 3% or more) also runs the 60k prompt.
#   Dropped (measured): the attm2 gate (passed in round 35), the gate noise-floor reruns (0 changes
#   twice), attm vs attm2 at 2.5k and at depth.
# Round 35 on the Mac: attm2 passed the 16k gate (3 changes of 513, all near-ties; nll +0.00075).
#   60k prompt 388 t/s with attm2 (296 before), agent turn +300 3.13 s, +2000 8.05 s (11.33),
#   peak 8.90 GB; at 58k depth prompt attention was 68% of device time with attm.
# New in round 37:
#   --sync-mode 1|2 (decode): the host waits for the GPU at each MoE router by spinning on a device
#   event instead of a completion wait, and hands each layer's work over as soon as it is encoded,
#   so the GPU runs it while the host encodes the next layer. Mode 2 also queues the shared expert
#   ahead of the routing, so it runs while the host reads the router and picks the experts. Same
#   kernels and order of arithmetic (shim ids identical). Round 34: about 6.5 ms per 64k token went
#   to gaps between device work and host work (estimate from waiting minus busy, plus host time).
#   Dropped (measured): agent turns with the 7.5 GB cache, n-gram read-ahead off, kernel 10 ids.
# New in round 36:
#   --dec-kernel 11 / 12 (attn_dec11 / attn_dec12): kernels 4 / 3 (4 / 2 heads per simdgroup, the
#   fastest float layout, 0.68 ms per layer at 64k on the Mac) with kernel 10's 16-byte key and
#   query loads. Per head the same arithmetic as kernel 1; shim partials bit-identical to kernel 1.
#   The quality gate now tries the two fastest float kernels and the fastest half-input kernel.
# Round 34 on the Mac: kernel 10 passed the 16k gate (0 of 513 choices changed), 64k decode
#   19.5 t/s with a 6.5 GB cache (busy 37.7 ms, attention 13.8 of it), 60k prompt 296 t/s,
#   agent turn +300 3.65 s, +2000 11.3 s, peak 9.36 GB.
# New in round 35:
#   --attm 2 (attm2_256): prompt attention with 64 keys per step instead of 32 (query slices read and
#   barriers run half as often) and the online softmax on all 256 threads instead of 64. Same partials
#   as attm_256; not bit-identical (half-precision weights summed in another order). qe-gpu test checks
#   it against the double-precision reference and times it; the 16k quality gate decides the default.
#   prefill_deep: 2000 real prompt tokens on top of 58000 tokens of (random) cache, the shape of an
#   agent turn at 64k, with --profile-prefill: where the +2000 turn's 12 s goes; also with --attm 2.
# Round 33 on the Mac: 64k decode 16.5 t/s with float kernel 1 (attention 20.1 of 44 ms device time);
#   kernels 4 and 8 failed the 16k gate at one position (kernel 1 top-2 gap 0.263, theirs 2.1 / 1.8,
#   both with lower perplexity); 60k prompt 228 t/s with 18.9 s of host time reading n-gram rows;
#   7.5 GB expert cache: agent turn first token 2.7 to 3.0 s vs 3.5, peak 9.43 GB.
# New in round 34:
#   --dec-kernel 10 (attn_decv): kernel 1's arithmetic in the same order per lane, with the 8 heads a
#   compile-time constant (loops unroll, per-head arrays stay in registers) and 16-byte key and query
#   loads. Shim: partials and (max, sum) bit-identical to kernel 1. qe-gpu test now prints, for every
#   kernel, whether its output is bit-identical to kernel 1's on the Mac.
#   Gate noise floor: kernel 1 runs the 16k gate twice (_k1b) and with 512 splits (_k1s, float, other
#   chunking). Their differences from _k1 show how much the reference itself moves. The pass rule is
#   unchanged (near-ties only); the summary also prints which candidate mismatches the noise explains.
#   Prompt n-gram rows read ahead for the whole prompt on 32 threads (--eg-readers 32, 0 = off),
#   span by span while the device runs earlier spans; decode reads a token's 4 rows together.
#   Same logits in the shim.
#   Expert cache middle size: agent turns and 64k decode with 6.5 GB (no file cache) against 7.5.
#   Dropped (measured): tail-warm and n-gram thread comparisons, kernel 7 short-text ppl.
# Round 31 on the Mac: warm 64k decode 21.2 t/s best; after the real 60k prompt 12.8 (device "busy"
#   43 ms: with --pipe-moe 2 the GPU waits on an event inside the command buffer while the host
#   reads experts, so read stalls count as busy); agent turn +300 tokens 4.2 s to first token,
#   +2000 12.9 s; 60k prompt 255 t/s with 44 s of host work; prompt stream on cut the 2.5k agent
#   turn's first token from 9.1 to 3.9 s; 64x128 tiles and the concurrent encoder gave no gain.
# New in round 33:
#   --prompt-stream 1 is the default. Pipelined hand-over, wide tiles, concurrent encoder: off and no
#   longer run.
#   Prompt n-gram memory on all host threads (--eg-parallel 1, default; 0 = token by token). Each
#   prompt token's n-gram gate, value norm and causal conv ran on one host thread with a device
#   sync per chunk, the likely source of the 60k prompt's host time. Same arithmetic per token
#   (shim logits bit-identical). The prompt breakdown now prints the n-gram seconds.
#   Quality gate also tries float kernel 4 (heads split over simdgroups, round 31 test: 7.1 ms vs
#   6.2 for the fastest half kernel at 64k) and the two fastest kernels from qe-gpu test.
#   Larger expert cache without the OS file cache (--no-page-cache --expert-cache-gb 7.5) on the
#   64k decode and two agent turns, against the default (6.2 GB, file cache on). Peak must stay
#   under 10 GB.
# Round 32 notes follow.
# New in round 32: a quality gate (user: no quality loss from the model). The decode attention
#   default is back to kernel 1 (float sums). A faster kernel (7 or the fastest from qe-gpu test)
#   and the 64x128 prompt tiles are used only if, on real text, they keep perplexity within noise
#   AND every greedy choice that differs from kernel 1 is a near-tie (top-2 logit gap under 0.1).
#   Test: about 16500 tokens of real text (source and docs); the first 16000 run as one prompt,
#   the next 512 are scored token by token through the decode kernels at 16k depth
#   (qe ppl --prefix 16000 --top-out). Also the short eval text with kernel 1 and kernel 7.
#   Generation id checks now print the top-2 logit gap where the ids first differ.
# Round 31 notes follow.
# New in round 31: --tensor-gemm2 N, a wider tensor-op prompt GEMM tile (64 weight rows x 128
#   tokens, 8 simdgroups) used when a weight group averages N or more tokens. Each dequantized
#   weight feeds twice the tokens, so dequantization work per multiply-add halves. Own library;
#   qe-gpu test times it next to the 64 x 64 tile (TFLOP/s per format). The 2.5k prompt runs with
#   --tensor-gemm2 64; if faster, the 60k prompt uses it. Half inputs as before, so ids may differ
#   slightly; the summary gives the first differing position.
# Round 30 notes follow.
# New in round 30: --prompt-stream 1. While a prompt runs, its expert reads leave the decode working
#   set alone (hits are not credited, misses enter with no score and are evicted first). Round 27 on
#   the Mac: decode after the real 60k prompt read experts for 39.7 ms a token (9.7 t/s) against
#   about 10 warm. For agent turns the reply's hot experts should survive the next prompt.
#   Compared on the 2.5k prompt with two agent turns of +300 tokens (_ps0 vs _ps1); the faster one
#   runs the 60k prompt. Same ids (only which experts sit in the cache changes).
# Also: a real-text check of the decode attention kernels. Round 27: kernel 7 gave other ids than
#   kernel 1 at 64k with a random (fake) cache, where attention is nearly flat and tiny rounding
#   flips close logits. Here kernel 1 and kernel 7 decode 64 tokens after the real 2.5k prompt and
#   the summary gives the first differing position, if any.
# Round 29 notes follow.
# New in round 29: two agent turns after the real 60k prompt: + 300 new tokens (a tool result),
#   then + 2000 more. Each reports time to first token and its prefill breakdown (device, expert
#   reads, host). A turn of 100 or more new tokens touches nearly every expert of every layer.
# Round 28 notes follow.
# New defaults from round 26 on the Mac: --dec-kernel 7 (tensor-op decode attention, 20.2 t/s at
#   64k against 16.8 with attn_dec) and --io-piece-kb 512 (256 KB pieces were slower for 8 misses).
# New in round 28: decode attention kernels 8 and 9 = kernels 7 and 5 with the softmax step spread
#   over all lanes of a row (simd shuffles) instead of one lane per row. qe-gpu test times 1 to 9 at
#   64k keys; the fastest correct one runs decode_64k_256_dkb and the 60k prompt run.
# Also new: --follow-new N, an agent's next turn. After the real 60k prompt and its reply, the run
#   sends the same prompt + the reply + 2000 new tokens and reports the time to first token. Only
#   the new tokens should run (attention KV and the recurrent state are reused from the snapshot
#   taken at the end of the first prompt). Bar: MoEShift about 3 s per agent turn.
#   decode_64k_256_bestc adds --concurrent to the best combination. A 2.5k prompt runs once with
#   --profile-prefill (device time by kernel during the prompt).
# Round 27 (pipelined hand-over, tail warm) is still measured here, since its results came later.
# Measured runs from earlier rounds were dropped to keep the run short (MTP readings, old GEMM tiles,
# prompt experts kept, MoE per chunk, narrow norms, the round 12 decode attention).
# Targets are now at 64k context: decode over 30 t/s and prompt over 600 t/s with about 64000 tokens.
# Bar to beat: MoEShift gets about 20 t/s decode at 64k on this Mac.
# New in round 27: pipelined decode hand-over (--pipe-moe 1|2, off by default). Each MoE layer's
#   experts and all the work up to the next router are encoded before the host reads this router;
#   at the router the host only fills the expert offsets and hands the work over, so no encoding
#   sits in the GPU's idle gap (40 such gaps a token, about 7.6 ms "other" at 64k in round 23).
#   2 = same, but the host spins on a device event instead of a completion wait. Same math, same ids.
#   The script picks the faster of off / 1 / 2 at 64k and uses it, with the fastest attention
#   kernel, for decode_64k_256_best and the decode after the real 60k prompt.
# Also new: --tail-warm 0|N. After a prompt, the experts its last 256 tokens chose keep a rank above
#   the other (demoted) prompt experts; N > 0 also reads up to N of the most chosen missing ones per
#   layer in the background, behind demand reads. Round 23: decode after the real 60k prompt read
#   experts for 34.7 ms a token against 12.2 warm. Compared after the 2.5k prompt; the best setting
#   runs the 60k prompt. Same ids (only which experts sit in the cache changes).
# From round 26 (round 23 on the Mac: warm 64k decode 14.8 t/s, 67.5 ms = device 47.7 + reads 12.2;
#   attn_dec takes about 22 ms of the device time at 64k): decode attention on Metal 4 tensor
#   operations, --dec-kernel 5 (16 rows, 4 simdgroups), 6 (8 rows, 4) or 7 (16 rows, 8). Each variant
#   compiles as its own library; one the compiler rejects falls back to attn_dec with a message.
#   qe-gpu test times all of them at 64k; the run then uses the fastest correct one for the 64k
#   runs marked _dkb and for the decode after the real 60k prompt. Half inputs, so ids may differ.
# From round 25: expert reads are split into 256 KB pieces spread over the I/O threads, so each
#   missing expert keeps several SSD reads in flight instead of 3 in a row on one thread
#   (--io-piece-kb 0 = round 24 whole slices; --io-threads N, default 8). Same bytes, so same ids.
#   qe expert-bench times layer reads for 2, 3 and 8 misses with whole slices and with pieces.
# From round 24 (round 22 on the Mac: 64k decode 12.7 t/s with the round 19 kernel, staged keys
# slower; 60k prompt 252 t/s with tensor attention, same perplexity; file cache and 12 guesses no gain;
# 8 GB expert cache slower):
#   defaults: tensor-op prompt attention on (--no-tensor-attn = off), round 19 decode kernel (--dec-kernel 1).
#   --dec-kernel 3 / 4: 64k decode attention with the 8 query heads split over simdgroups (2 or 4
#   heads each). Fewer registers per lane, so more simdgroups run at once; same sums, same ids.
#   qe-gpu test times kernels 1 to 4 at 64k keys, with 256 and 1024 chunks per kv head.
#   7 GB expert cache tried (peak was 7.6 GB; 8 GB was slower). Runs measured before were dropped.
# From round 23:
#   gemmn_*: a weight pass for groups of 2 to 7 tokens (speculative verify passes, small expert groups)
#   that decodes each weight once and multiplies it into up to 8 tokens, instead of once per token
#   (--no-few-gemm = round 22). Speculative decoding (--spec 4, prompt lookup: drafts copied from
#   earlier text, checked in one pass, same greedy ids) is timed on the long decode and after the
#   real 60k prompt. Its speed depends on how often the text repeats; the 60k prompt is source text
#   repeated 3 times, so lookups hit often there. Both numbers are reported apart from plain decode.
# From round 22:
#   attn_dec2: the 64k decode attention kernel copies each 32-key block into threadgroup memory with
#   contiguous reads before scoring (--dec-kernel 1 = round 19 kernel; same sums, so same ids).
#   qe-gpu test times both at 64k keys. --prefetch-k 12 (more next-layer guesses) and
#   --prefetch-queue 6 (more guesses waiting to be read) are compared at short context and at 64k.
# From round 21: expert reads now go through the OS file cache by default (--no-page-cache = old
#   behaviour, F_NOCACHE). The file cache is reclaimable memory the OS keeps outside the process, so an
#   expert our own cache evicted is often read back from RAM instead of the SSD. The *_nopc runs go
#   first, before other runs fill the file cache. *_ec8 runs try an 8 GB expert cache (peak must stay
#   under 10 GB). vm_stat at the end shows how much file cache the OS held.
# New in round 20 (round 17 on the Mac: tensor-op GEMMs about 17x faster than the old tiles, same ids):
#   tensor-op prompt GEMMs on by default (--no-tensor-gemm = old tiles), from 32 tokens per expert,
#   MoE over 4096 prompt tokens at once (--moe-span).
#   --tensor-attn: prompt attention on tensor operations too (own library; off by default until
#   measured). Compared below on a 2.5k, 15k and 60k prompt. Half-precision inputs, so ids may differ
#   slightly; the perplexity shows whether that matters.
#   prompt attention uses fewer, longer key chunks (--attn-tgs 0 = round 19 chunks).
# From round 19:
#   decode attention at long context: one kernel scores a whole 32-key block per simdgroup (each lane
#   its own key, all 8 query heads of a kv head at once) and splits the keys into about 256 chunks per
#   kv head, so the GPU stays full at 64k (--dec-splits N, default 256, 0 = round 16 kernels).
#   --concurrent: decode launches that do not depend on each other (k and v projections, the delta-net
#   gate projections, the shared expert, the next router) may overlap on the GPU. Off by default.
#   A real 64k prompt: about 60000 tokens of source text, then 64 tokens of decode on that real cache.
# From round 18: prompt experts are demoted after a prompt (--no-prefill-demote), 32x32 tiles default.
# From round 17: "qe mtp-test" scores 14 readings of the model's own draft block (MTP).
# From round 16: --moe-span 2048, --no-wide-norm, --no-mma-decode. From round 15: --tensor-gemm.
# Watch generation live: tail -F results/live.txt
# From round 14: prompts run layer by layer over spans of 8192 tokens (--super-chunk, 0 = off).
# From round 13: --event-moe (decode: one hand-over per token; the GPU pauses at each MoE router on
# an event while the host picks the experts, instead of a full round trip per layer). Off by default
# until measured; this script compares it. Round 12 changes (each behind a flag, all on by default):
#   --mma-attn 8|4|0   prompt attention on the matrix units, keys read once per 16-key tile (0 = round 10 kernel)
#   --no-dn-reg        delta-net prompt scan with state in registers off (round 10 kernel)
#   --tile-shape 2|1|0 prompt GEMM tiles 64x64 / 64x32 / 32x32 (0 = round 10 tiles)
#   --no-fast-q8       decode Q8_0 GEMV with 8 lanes per block and split work off
#   --no-fuse-gr       gated-residual post step fused into the next norm off
#
#   ./run_round40.sh /path/to/model-00001-of-00002.gguf
#
# Short run (user asked for less Mac time): about 18 to 22 minutes with the quality gate, an estimate. Runs settled in
# earlier rounds were dropped. SKIP64=1 leaves the 60k prompt out. FULL=1 adds make check and the
# CPU perplexity.
# Output: results/round33_<host>_<time>.tar.gz and results/.../summary.txt (paste that file back).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round40_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
LIVE="$OUT/live.txt"; : >"$LIVE"; ln -sfn "$(basename "$OUT")/live.txt" results/live.txt
BUDGET_GB=${BUDGET_GB:-10}
PPL_N=256; GEN=64; PF_TOKENS=2500
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
run() { echo "+ $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; local rc=$?; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
limit() { local s=$1 o=$2; shift 2; echo "+ $* (limit ${s}s)" >>"$LOG"
  $TIMECMD perl -e 'alarm shift; exec @ARGV' "$s" "$@" >"$o" 2>"$o.err"; local rc=$?
  grep -E "maximum resident|real" "$o.err" | tail -2 >>"$LOG"; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null;
  clang --version | head -1; python3 --version; git log --oneline 2>/dev/null | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" >>"$LOG"
step "build"
run make -j8
step "unit tests (make check, FULL=1 only)"
[ "${FULL:-0}" = 1 ] && run sh -c "make check >'$OUT/check.txt' 2>&1"
grep -E "metal|FAIL|SKIP|router" "$OUT/check.txt" 2>/dev/null | tee -a "$LOG" | head -20
step "GPU kernels (correctness and the new attention timing)"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|router|metal:|all ok|attn_dec|attd|attm|gemmm_" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -30
# fastest correct decode attention kernel at 64k keys (1 = attn_dec; 5, 6, 7 = tensor operations)
DKB=$(python3 - "$OUT/gpu_test.json" <<'PYK'
import json, sys
def walk(o):
    if isinstance(o, dict):
        if "kernel" in o and "T" in o: yield o
        for v in o.values(): yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)
try: rows = [r for r in walk(json.load(open(sys.argv[1]))) if r.get("T") == 65536 and r.get("ok") and "pass1_ms" in r]
except Exception: rows = []
num = {"attn_decv_256": 10, "attn_dec11_256": 11, "attn_dec12_256": 12, "attn_dec3_256": 3, "attn_dec4_256": 4, "attd16_256": 5, "attd8_256": 6, "attd16s8_256": 7, "attd16s8p_256": 8, "attd16p_256": 9}
base = min([r["pass1_ms"] for r in rows if r["kernel"] == "attn_dec_256"] or [1e9])
best = {}
for r in rows:
    if r["kernel"] in num and r["pass1_ms"] < base: best[num[r["kernel"]]] = min(best.get(num[r["kernel"]], 1e9), r["pass1_ms"])
order = sorted(best, key=lambda k: best[k])
# round 36: the two fastest float kernels (same per-head arithmetic as kernel 1) and the fastest
# half-input tensor kernel, fastest first; the gate keeps the first that passes
fl = [k for k in order if k in (3, 4, 10, 11, 12)][:2]
th = [k for k in order if k in (5, 6, 7, 8, 9)][:1]
cand = sorted(fl + th, key=lambda k: best[k])
print(" ".join(map(str, cand)) if cand else "1")
PYK
)
DKS="$DKB"
echo "  faster decode attention kernels at 64k, fastest first (before the quality gate): $DKS" | tee -a "$LOG"; echo "$DKS" >"$OUT/dks.txt"
# round 35: attm2_256 is a gate candidate if it is correct in every qe-gpu test row and faster than attm_256
PA2=$(python3 - "$OUT/gpu_test.json" <<'PYA'
import json, sys
def walk(o):
    if isinstance(o, dict):
        if "kernel" in o and "T" in o: yield o
        for v in o.values(): yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)
try: rows = list(walk(json.load(open(sys.argv[1]))))
except Exception: rows = []
a1 = [r for r in rows if r["kernel"] == "attm_256" and "pass1_ms" in r]
a2 = [r for r in rows if r["kernel"] == "attm2_256" and "pass1_ms" in r]
ok = bool(a2) and all(r.get("ok") for r in a2) and sum(r["pass1_ms"] for r in a2) < sum(r["pass1_ms"] for r in a1)
print(1 if ok else 0)
PYA
)
echo "  prompt attention attm2_256 correct and faster than attm_256 in qe-gpu test: $PA2" | tee -a "$LOG"
# round 39: attm3_256 is a gate candidate if it compiled and is correct in every qe-gpu test row
PA3=$(python3 - "$OUT/gpu_test.json" <<'PYA'
import json, sys
def walk(o):
    if isinstance(o, dict):
        if "kernel" in o and "T" in o: yield o
        for v in o.values(): yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)
try: rows = list(walk(json.load(open(sys.argv[1]))))
except Exception: rows = []
a2 = [r for r in rows if r["kernel"] == "attm2_256" and "pass1_ms" in r]
a3 = [r for r in rows if r["kernel"] == "attm3_256" and "pass1_ms" in r]
ok = bool(a3) and all(r.get("ok") for r in a3)
print("%d %.3f %.3f" % (1 if ok else 0, sum(r["pass1_ms"] for r in a2), sum(r["pass1_ms"] for r in a3)))
PYA
)
echo "  attm3_256 in qe-gpu test (correct, attm2 ms, attm3 ms): $PA3" | tee -a "$LOG"; echo "$PA3" >"$OUT/pa3_test.txt"
PA3=${PA3%% *}

MODEL="$1"; M="$OUT/model1"; mkdir -p "$M"; echo "$MODEL" >"$M/path.txt"
step "header dump and tensor mapping ($MODEL)"
python3 tools/gguf_dump.py "$MODEL" --json "$M/dump.json" >"$M/dump.txt" 2>&1
./build/qe arch "$MODEL" >"$M/arch.txt" 2>&1; ARC=$?
tail -32 "$M/arch.txt" | tee -a "$LOG"
EXTRA=""; [ $ARC = 2 ] && { echo "  unmapped tensors; running with --allow-unmapped" | tee -a "$LOG"; EXTRA="--allow-unmapped"; }
G="--gpu --mem-budget-gb $BUDGET_GB $EXTRA"
TEXT="$M/eval_text.txt"; cp tests/data/eval_text.txt "$TEXT"
./build/qe tokenize "$MODEL" --pieces - <"$TEXT" >"$M/eval_tokens.txt" 2>&1
echo "  eval text: $(grep -c '^\[' "$M/eval_tokens.txt") tokens" | tee -a "$LOG"

P0="The capital of France is"
idcmp() { # a b label: same ids, or the first position where the generated ids differ
  python3 - "$M/$1.json" "$M/$2.json" "$3" <<'PYC' | tee -a "$LOG"
import json, sys
try:
    a = json.load(open(sys.argv[1]))["output"]; b = json.load(open(sys.argv[2]))["output"]
    ga = json.load(open(sys.argv[1])).get("gaps", []); gb = json.load(open(sys.argv[2])).get("gaps", [])
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    gap = (" (top-2 logit gap there: %.4f / %.4f, %s)" % (ga[k], gb[k], "near-tie" if min(ga[k], gb[k]) < 0.1 else "NOT a near-tie")) if k is not None and k < len(ga) and k < len(gb) else ""
    print("%s: %s" % (sys.argv[3], "same ids (%d tokens)" % len(a) if a == b else "ids differ from token %s of %d%s" % (k, len(a), gap)))
except Exception as e: print("%s: no comparison (%s)" % (sys.argv[3], e))
PYC
}
same() { # a b label
  if cmp -s "$M/$1.txt" "$M/$2.txt"; then echo "$3: same ids" | tee -a "$LOG"; else echo "$3: ids DIFFER (see $1.txt and $2.txt)" | tee -a "$LOG"; fi; }
dec() { # name limit tokens prompt extra args...
  local n=$1 s=$2 k=$3 p=$4; shift 4
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$p" -n $k --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|prefill .* tok" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
vm_stat >"$OUT/vm_stat_start.txt" 2>&1


step "perplexity with the defaults on Metal (whole text; round 9 best reading was 1.357)"
limit 900 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G --dec-kernel 1 --top-out "$M/ppl_gpu.top"
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
step "quality gate: 16000 real tokens as a prompt, then 512 scored token by token at 16k depth (kernel 1 = reference)"
qg() { local n=$1; shift
  limit 1200 "$M/$n.txt" ./build/qe ppl "$MODEL" --file "$OUT/long_prompt.txt" -n 16513 --prefix 16000 --top-out "$M/$n.top" $G "$@"
  cat "$M/$n.txt" | tee -a "$LOG"; }
qg q_k1 --dec-kernel 1
for k in $DKS; do [ "$k" != 1 ] && qg q_k$k --dec-kernel $k; done
[ "$PA3" = 1 ] && qg q_pa3 --dec-kernel 1 --attm 3
python3 - "$M" "$DKS" <<'PYQ' | tee "$OUT/gate.txt" | tee -a "$LOG"
import json, os, sys
m, dks = sys.argv[1], sys.argv[2].split()
def j(n):
    try:
        for ln in open(os.path.join(m, n + ".txt")):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
def tops(n):
    try: return {int(l.split()[0]): l.split() for l in open(os.path.join(m, n + ".top"))}
    except OSError: return {}
def check(cand, ref, label):
    a, b = j(ref), j(cand)
    if not a or not b: print("gate %s: no result" % label); return False
    ta, tb = tops(ref), tops(cand)
    mis = [(p, float(ta[p][3]), float(tb[p][3])) for p in ta if p in tb and ta[p][2] != tb[p][2]]
    d = b["mean_nll"] - a["mean_nll"]
    near = all(min(g1, g2) < 0.1 for _, g1, g2 in mis)
    ok = abs(d) <= 0.005 and near
    print("gate %s: ppl %.4f vs %.4f (nll %+.5f), greedy choices differ at %d of %d scored tokens%s -> %s" % (label, b["ppl"], a["ppl"], d, len(mis), len(ta),
          ("; top-2 gaps there " + ", ".join("%d:%.3f/%.3f" % x for x in sorted(mis)[:8])) if mis else "", "PASS" if ok else "FAIL"))
    return ok
ta1 = tops("q_k1")
noise = set()
for nn, lab in (("q_k1b", "kernel 1 run again"), ("q_k1s", "kernel 1 with 512 splits")):
    a, b = j("q_k1"), j(nn); tb = tops(nn)
    if not a or not b: continue  # round 38: noise floor measured in rounds 34 and 35, no longer run
    mis = sorted((p, float(ta1[p][3]), float(tb[p][3])) for p in ta1 if p in tb and ta1[p][2] != tb[p][2])
    noise |= {p for p, _, _ in mis}
    print("noise floor, %s: nll %+.5f, greedy choices differ at %d of %d%s" % (lab, b["mean_nll"] - a["mean_nll"], len(mis), len(ta1),
          ("; top-2 gaps there " + ", ".join("%d:%.3f/%.3f" % x for x in mis[:8])) if mis else ""))
okn = {}
for k in dks:
    if k == "1": continue
    okn[k] = check("q_k" + k, "q_k1", "kernel %s, 16k real text" % k)
    tk = tops("q_k" + k)
    mk = [p for p in ta1 if p in tk and ta1[p][2] != tk[p][2]]
    if mk: print("  kernel %s mismatches also seen between kernel 1 runs (noise): %d of %d" % (k, sum(p in noise for p in mk), len(mk)))
dk = next((k for k in dks if okn.get(k)), "1")
g2 = False
pa3 = j("q_pa3") is not None and check("q_pa3", "q_k1", "prompt attention attm3_256 (--attm 3), 16k real text")
if j("q_pa3") is not None:
    tk = tops("q_pa3"); mk = [p for p in ta1 if p in tk and ta1[p][2] != tk[p][2]]
    if mk: print("  attm3 mismatches also seen with attm2 in round 35 (16217, 16295, 16307): %d of %d" % (sum(p in (16217, 16295, 16307) for p in mk), len(mk)))
open(os.path.join(os.path.dirname(m), "pa3ok.txt"), "w").write("1\n" if pa3 else "0\n")
open(os.path.join(os.path.dirname(m), "pa.txt"), "w").write("\n")
print("gate result: decode attention kernel %s (candidates: %s)" % (dk, " ".join(dks)))
open(os.path.join(os.path.dirname(m), "dkb.txt"), "w").write(dk + "\n")
open(os.path.join(os.path.dirname(m), "g2ok.txt"), "w").write("1\n" if g2 else "0\n")
PYQ
DKB=$(cat "$OUT/dkb.txt" 2>/dev/null || echo 1)
PA=$(cat "$OUT/pa.txt" 2>/dev/null)
# round 40: sparse attention picker readings, first pass wins (each about 2 minutes, an estimate)
QV=""; QSA_OK=0
for v in 0 16 2 1 8; do
  qg q_qsa$v --dec-kernel 1 --qsa 1 --qsa-var $v
  r=$(python3 - "$M" "q_qsa$v" <<'PYV'
import json, os, sys
m, n = sys.argv[1], sys.argv[2]
def j(x):
    try:
        for ln in open(os.path.join(m, x + ".txt")):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
def tops(x):
    try: return {int(l.split()[0]): l.split() for l in open(os.path.join(m, x + ".top"))}
    except OSError: return {}
a, b = j("q_k1"), j(n)
if not a or not b: print("0 no result"); sys.exit()
ta, tb = tops("q_k1"), tops(n)
mis = sorted((p, float(ta[p][3]), float(tb[p][3])) for p in ta if p in tb and ta[p][2] != tb[p][2])
d = b["mean_nll"] - a["mean_nll"]
ok = abs(d) <= 0.005 and all(min(g1, g2) < 0.1 for _, g1, g2 in mis)
far = sum(1 for _, g1, g2 in mis if min(g1, g2) >= 0.1)
print("%d nll %+.5f, ppl %.4f vs %.4f, greedy choices differ at %d of %d (%d not near-ties) -> %s" % (ok, d, b["ppl"], a["ppl"], len(mis), len(ta), far, "PASS" if ok else "FAIL"))
PYV
)
  echo "gate sparse picker --qsa-var $v, 16k real text: ${r#* }" | tee -a "$OUT/gate_qsa.txt" | tee -a "$LOG"
  [ "${r%% *}" = 1 ] && { QV="--qsa 1 --qsa-var $v"; QSA_OK=1; break; }
done
QBEST=$(python3 - "$M" <<'PYB'
import json, os, sys
best = None
for v in (0, 16, 2, 1, 8):
    try:
        for ln in open(os.path.join(sys.argv[1], "q_qsa%d.txt" % v)):
            if ln.startswith("{"):
                d = json.loads(ln)["mean_nll"]
                if best is None or d < best[0]: best = (d, v)
    except OSError: pass
print(best[1] if best else 0)
PYB
)
echo "  sparse picker: passed=$QSA_OK, reading for the timed runs: $QBEST" | tee -a "$LOG"; echo "$QSA_OK $QBEST" >"$OUT/qsa.txt"
echo "  prompt attention: ${PA:-default (attm2 past 4096 keys)}" | tee -a "$LOG"
echo "  decode attention kernel after the quality gate: $DKB" | tee -a "$LOG"
if [ "${FULL:-0}" = 1 ]; then
  limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N $EXTRA
  cat "$M/ppl_cpu.txt" | tee -a "$LOG"
fi

step "chat with the defaults, Metal (speculative decoding off, then on: the ids must match)"
CHAT="<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
"
STORY="The river runs past the old mill and under a stone bridge before it reaches the town. Every morning"
gen() { # name spec prompt
  limit 1200 "$M/$1.txt" ./build/qe run "$MODEL" -p "$3" -n $GEN --spec $2 $G --json "$M/$1.json" --live "$LIVE" --live-title "$1"
  python3 - "$M/$1.json" "$MODEL" "$M/$1.text" <<'PY'
import json, subprocess, sys
try:
    ids = json.load(open(sys.argv[1]))["output"]
    t = subprocess.run(["./build/qe", "detokenize", sys.argv[2]] + [str(i) for i in ids], capture_output=True).stdout.decode("utf-8", "replace")
    open(sys.argv[3], "w").write(t)
except Exception as e:
    open(sys.argv[3], "w").write("(no output: %s)" % e)
PY
  echo "  $1: $(python3 -c "import sys; print(repr(open(sys.argv[1]).read()[:400]))" "$M/$1.text")" | tee -a "$LOG"
}
gen gen_chat_s0 0 "$CHAT"
gen gen_chat_s4 4 "$CHAT"
python3 - "$M" <<'PY' | tee -a "$LOG"
import json, os, sys
m = sys.argv[1]
try:
    a = json.load(open(os.path.join(m, "gen_chat_s0.json")))["output"]; b = json.load(open(os.path.join(m, "gen_chat_s4.json")))["output"]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    print("  speculative decoding: %s" % ("same ids (lossless)" if a == b else "DIFFERENT ids from position %s" % k))
except Exception as e:
    print("  speculative decoding: no comparison (%s)" % e)
PY



step "64k context: decode at 64000 tokens of context, 256 tokens (target over 30 t/s)"
dec decode_64k_256 1200 256 "$P0" --fake-past 64000
PIPE=0; echo 0 >"$OUT/pipe.txt"
if [ "$DKB" != 1 ]; then dec decode_64k_256_dkb 1200 256 "$P0" --fake-past 64000 --dec-kernel $DKB; idcmp decode_64k_256 decode_64k_256_dkb "64k decode (fake cache), attention kernel $DKB vs kernel 1"; fi
EC75="--no-page-cache --expert-cache-gb 7.5"
REF64=decode_64k_256; [ "$DKB" != 1 ] && REF64=decode_64k_256_dkb
dec decode_64k_256_ec65 1200 256 "$P0" --fake-past 64000 --dec-kernel $DKB --no-page-cache --expert-cache-gb 6.5; same $REF64 decode_64k_256_ec65 "64k decode, 6.5 GB expert cache without file cache"
# round 37: decode sync modes on the 6.5 GB cache run (same ids expected)
dec decode_64k_sm1 1200 256 "$P0" --fake-past 64000 --dec-kernel $DKB --no-page-cache --expert-cache-gb 6.5 --sync-mode 1; same decode_64k_256_ec65 decode_64k_sm1 "64k decode, sync mode 1 vs 0"
dec decode_64k_sm2 1200 256 "$P0" --fake-past 64000 --dec-kernel $DKB --no-page-cache --expert-cache-gb 6.5 --sync-mode 2; same decode_64k_256_ec65 decode_64k_sm2 "64k decode, sync mode 2 vs 0"
SMB=$(python3 - "$M" <<'PYS'
import json, os, sys
def t(n):
    try: return json.load(open(os.path.join(sys.argv[1], n + ".json"))).get("decode_tps", 0)
    except Exception: return 0
b, k = t("decode_64k_256_ec65"), 0
for m in (1, 2):
    if t("decode_64k_sm%d" % m) > max(b, 1e-9) * 1.02: b, k = t("decode_64k_sm%d" % m), m
print(k)
PYS
)
SM="--sync-mode $SMB"; echo "  decode sync mode chosen: $SMB" | tee -a "$LOG"; echo "$SMB" >"$OUT/sm.txt"
# round 40: 64k decode with the sparse picker (random cache and random picker keys: speed only)
dec decode_64k_qsa 1200 256 "$P0" --fake-past 64000 --dec-kernel $DKB --no-page-cache --expert-cache-gb 6.5 $SM --qsa 1 --qsa-var $QBEST
limit 900 "$M/decode_profile_64k_qsa.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --fake-past 64000 --dec-kernel $DKB --qsa 1 --qsa-var $QBEST --profile-kernels --json "$M/decode_profile_64k_qsa.json"
step "decode at short context"
dec decode_0 600 $GEN "$P0"
dec decode_0_sm 600 $GEN "$P0" $SM; same decode_0 decode_0_sm "short decode, sync mode $SMB vs 0"
step "device time by kernel during decode, short context and 64k (one command buffer per kernel, so only the shares count)"
limit 600 "$M/decode_profile.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --profile-kernels --json "$M/decode_profile.json"
limit 900 "$M/decode_profile_64k.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --fake-past 64000 --dec-kernel $DKB --profile-kernels --json "$M/decode_profile_64k.json"

step "a real ${PF_TOKENS}-token prompt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
pre() { local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 64 --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
pre prefill_real 600
pre prefill_real_prof 600 --profile-prefill
step "agent turn shape at 64k: 2000 real prompt tokens on top of 58000 tokens of (random) cache, then 16 tokens"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[1000:3000]))); print('  deep prompt: %d tokens' % len(ids[1000:3000]))" "$OUT/long_ids_all.txt" "$OUT/deep_ids.txt" | tee -a "$LOG"
deep() { local n=$1; shift
  limit 900 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/deep_ids.txt" --fake-past 58000 -n 16 --spec 0 $G --dec-kernel $DKB "$@" --json "$M/$n.json"
  grep -E "^prefill" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
deep prefill_deep
deep prefill_deep_prof --profile-prefill
PA3OK=$(cat "$OUT/pa3ok.txt" 2>/dev/null || echo 0)
if [ "$PA3" = 1 ]; then
  deep prefill_deep_a3 --attm 3
  deep prefill_deep_a3_prof --attm 3 --profile-prefill
  idcmp prefill_deep prefill_deep_a3 "agent turn shape at depth, 16 tokens, attm3 vs attm2"
fi
PA=$(python3 - "$M" "$PA3OK" <<'PYP'
import json, os, sys
def t(n):
    try: return json.load(open(os.path.join(sys.argv[1], n + ".json"))).get("prefill_seconds", 0)
    except Exception: return 0
a, b = t("prefill_deep"), t("prefill_deep_a3")
print("--attm 4" if sys.argv[2] == "1" and b > 0 and a > 0 and b < a * 0.97 else "")
PYP
)
echo "$PA" >"$OUT/pa.txt"
step "16k real prompt: GEMM layouts (default, 64 x 128 tiles from 256 tokens per group, 8192-token expert spans)"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[:16000]))); print('  16k prompt: %d tokens' % len(ids[:16000]))" "$OUT/long_ids_all.txt" "$OUT/ids16k.txt" | tee -a "$LOG"
p16() { local n=$1; shift
  limit 900 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 16 --spec 0 $G --dec-kernel $DKB "$@" --json "$M/$n.json"
  grep -E "^prefill" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
p16 p16_base
p16 p16_g2 --tensor-gemm2 256; idcmp p16_base p16_g2 "16k prompt, 16 tokens, 64 x 128 tiles from 256 tokens vs default"
p16 p16_ms8 --moe-span 8192; idcmp p16_base p16_ms8 "16k prompt, 16 tokens, 8192-token expert spans vs default"
PGB=$(python3 - "$M" <<'PYG'
import json, os, sys
def t(n):
    try: return json.load(open(os.path.join(sys.argv[1], n + ".json"))).get("prefill_tps", 0)
    except Exception: return 0
b, o = t("p16_base"), ""
for n, f in (("p16_g2", "--tensor-gemm2 256"), ("p16_ms8", "--moe-span 8192")):
    if t(n) > max(b, 1e-9) * 1.03: b, o = t(n), f
print(o)
PYG
)
echo "  prompt GEMM layout for the 60k prompt: ${PGB:-default}" | tee -a "$LOG"; echo "$PGB" >"$OUT/pgb.txt"
G2=0; PS=1
EC65="--no-page-cache --expert-cache-gb 6.5"
pre agent_ec65 600 --follow-new 300,300 $EC65 $SM
grep -E "^follow-up turn" "$M/agent_ec65.txt.err" | tee -a "$LOG"
EXP="$EC65"
echo "  expert cache for the 60k prompt: $EXP" | tee -a "$LOG"; echo "$EXP" >"$OUT/ec.txt"
TW=0
echo "  tail warm for the 60k prompt: --tail-warm $TW" | tee -a "$LOG"; echo "$TW" >"$OUT/tw.txt"

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 64k prompt: about 60000 tokens, then 128 tokens of decode on that cache (targets: prompt 600 t/s, decode 30 t/s)"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  p64() { local n=$1; shift
    limit 3000 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 128 --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
    grep -E "^prefill|^decode time" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
  p64 prefill_64k --dec-kernel $DKB --tail-warm $TW $EXP $PA $SM $PGB $QV --follow-new 300,2000
  grep -E "^follow-up turn" "$M/prefill_64k.txt.err" | tee -a "$LOG"
fi

vm_stat >"$OUT/vm_stat_end.txt" 2>&1
step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def first_json(p):
    try:
        for ln in open(p, errors="replace"):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
    return None
def rss(p):
    try:
        for ln in open(p + ".err", errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
    return None
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
tps = lambda n, k="decode_tps": (jget(n) or {}).get(k, 0)
def io(n):
    d = jget(n)
    return "%.1f t/s (reads %.1f ms, busy %.1f ms)" % (d.get("decode_tps", 0), d.get("expert_io_ms_per_token", 0), d.get("device_busy_ms_per_token", 0)) if d else "no result"
def hits(n):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
            if "expert hits" in ln:
                h, mi = int(ln.split("expert hits")[1].split()[0]), int(ln.split("misses")[1].split()[0])
                return "%.1f%%" % (100.0 * h / max(1, h + mi))
    except Exception: pass
    return "-"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
print("QUALITY (user: no quality loss; kernel 1 = float reference)")
try: print("".join("  " + l for l in open(os.path.join(out, "gate.txt"))), end="")
except OSError: print("  no gate result")
print("round 26/32: tensor-op decode attention; _dkb = kernel that passed the quality gate (%s); prefill_64k decodes with it too" % open(os.path.join(out, "dkb.txt")).read().strip() if os.path.exists(os.path.join(out, "dkb.txt")) else "round 26: no kernel choice")
def fol(n):
    f = (jget(n) or {}).get("follow", [])
    return "; ".join("+%d: first token %.2f s, decode %.1f t/s" % (x["new"], x["ttft_s"], x["decode_tps"]) for x in f) or "no result"
def pline(n):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
            if ln.startswith("prefill time"): return ln.strip()
    except OSError: pass
    return "no result"
pd = lambda n: (jget(n) or {}).get("prefill_seconds", 0)
try: qs = open(os.path.join(out, "qsa.txt")).read().split()
except OSError: qs = ["0", "?"]
print("round 40: sparse attention picker (--qsa 1): gate %s; 64k decode %s vs dense %s; reading %s%s" % ("PASSED" if qs[0] == "1" else "not passed",
      io("decode_64k_qsa"), io("decode_64k_sm%s" % open(os.path.join(out, "sm.txt")).read().strip() if os.path.exists(os.path.join(out, "sm.txt")) and open(os.path.join(out, "sm.txt")).read().strip() != "0" else "decode_64k_256_ec65"),
      qs[1], "; the 60k prompt run decodes with it" if qs[0] == "1" else ""))
try: print("".join("  " + l for l in open(os.path.join(out, "gate_qsa.txt"))), end="")
except OSError: print("  no picker gate result")
try:
    t = open(os.path.join(m, "decode_profile_64k_qsa.txt.err"), errors="replace").read(); i = t.find("device time by kernel during decode")
    print("  64k decode profile with the picker: " + (" | ".join(x.strip() for x in t[i:].splitlines()[1:11]) if i >= 0 else "no result"))
except OSError: print("  64k decode profile with the picker: no result")
print("round 39: agent turn shape at 64k (2000 real tokens on 58000 of cache): attm2 %.2f s, attm3 %.2f s (round 35: attm 12.49 s, attm2 9.21 s)" % (pd("prefill_deep"), pd("prefill_deep_a3")))
try: print("  qe-gpu test (correct, attm2 ms, attm3 ms): " + open(os.path.join(out, "pa3_test.txt")).read().strip())
except OSError: pass
print("  prompt attention for the 60k prompt: " + ((open(os.path.join(out, "pa.txt")).read().strip() or "default (attm2 past 4096 keys)") if os.path.exists(os.path.join(out, "pa.txt")) else "?"))
for n in ("prefill_deep", "prefill_deep_a3"): print("  %-15s %s" % (n, pline(n)))
for n in ("prefill_deep_prof", "prefill_deep_a3_prof"):
    try:
        t = open(os.path.join(m, n + ".txt.err"), errors="replace").read(); i = t.find("device time by kernel during prefill")
        print("  profile %s: " % n + (" | ".join(x.strip() for x in t[i:].splitlines()[1:9]) if i >= 0 else "no result"))
    except OSError: print("  profile %s: no result" % n)
print("round 38: 16k real prompt: default %.0f t/s, 64x128 tiles from 256 tokens %.0f t/s, 8192-token expert spans %.0f t/s; chosen: %s" % (
      tps("p16_base", "prefill_tps"), tps("p16_g2", "prefill_tps"), tps("p16_ms8", "prefill_tps"),
      (open(os.path.join(out, "pgb.txt")).read().strip() or "default") if os.path.exists(os.path.join(out, "pgb.txt")) else "?"))
for n in ("p16_base", "p16_g2", "p16_ms8"): print("  %-9s %s" % (n, pline(n)))
print("round 37: decode sync modes, 64k (6.5 GB cache): mode 0 %s" % io("decode_64k_256_ec65"))
print("                                  mode 1 %s" % io("decode_64k_sm1"))
print("                                  mode 2 %s" % io("decode_64k_sm2"))
print("  chosen: mode %s; short decode mode 0 %s, chosen mode %s" % (open(os.path.join(out, "sm.txt")).read().strip() if os.path.exists(os.path.join(out, "sm.txt")) else "?", io("decode_0"), io("decode_0_sm")))
print("  2.5k prompt, two agent turns of +300 (6.5 GB, chosen sync mode): decode %.1f, %s" % (tps("agent_ec65"), fol("agent_ec65")))
try:
    pg = json.load(open(os.path.join(out, "gpu_test.json"))).get("prompt_gemm", [])
    tf = {r["kernel"]: r for r in pg}
    print("  GEMM TFLOP/s (64x64 / 64x128 tensor tiles): " + "; ".join("%s %.2f / %s" % (t, tf["gemmm_" + t]["TFLOPs"], ("%.2f%s" % (tf["gemmm2_" + t]["TFLOPs"], "" if tf["gemmm2_" + t]["ok"] else " FAIL")) if "gemmm2_" + t in tf else "-") for t in ("q8_0", "q6_k", "iq3_s", "iq3_xxs", "iq4_xs") if "gemmm_" + t in tf))
except Exception as e: print("  GEMM TFLOP/s: no result (%s)" % e)
print("agent turn = 60k prompt + reply + 300 new tokens, then + 2000 more")
d64 = max(tps(n) for n in ("decode_64k_256", "decode_64k_256_dkb", "decode_64k_256_ec65", "decode_64k_sm1", "decode_64k_sm2"))
d64q = tps("decode_64k_qsa")
pj = jget("prefill_64k") or {}
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s:  after the real 60k prompt %.1f t/s; fake 64k cache best dense %.1f t/s, sparse picker %.1f t/s  %s" % (tps("prefill_64k"), d64, d64q, "MET" if max(d64, tps("prefill_64k")) > 30 else "not yet"))
print("  prompt at 64k over 600 t/s: %s" % ("%.0f t/s (%d tokens, %.0f s)" % (pj.get("prefill_tps", 0), pj.get("prefill_tokens_run", 0), pj.get("prefill_seconds", 0)) if pj else "no result"))
print("  agent turn time to first token (bar: MoEShift about 3 s): %s" % ("; ".join("+%d new: %.2f s (reused %d, ran %d)" % (f["new"], f["ttft_s"], f["reused"], f["ran"]) for f in pj.get("follow", [])) or "no result"))
print("  peak RSS under 10 GB:       worst %.2f GB  %s" % (max(rs) if rs else 0, "MET" if rs and max(rs) < 10 else "check"))
print("  bar: MoEShift about 20 t/s at 64k")
print("64k decode, 256 tokens: default (kernel 1) %s, hits %s" % (io("decode_64k_256"), hits("decode_64k_256")))
print("                        gated kernel %s %s" % (open(os.path.join(out, "dkb.txt")).read().strip() if os.path.exists(os.path.join(out, "dkb.txt")) else "?", io("decode_64k_256_dkb")))
print("agent turns after the 60k prompt: decode %s" % ", ".join("%.1f t/s" % f["decode_tps"] for f in pj.get("follow", [])))
print("after the real 60k prompt: %s, hits %s" % (io("prefill_64k"), hits("prefill_64k")))
print("short decode: %s; 2.5k prompt %.0f t/s" % (io("decode_0"), tps("prefill_real", "prefill_tps")))
d = first_json(os.path.join(m, "ppl_gpu.txt"))
print("ppl_gpu  %s" % ("%d tokens: mean nll %.4f, ppl %.2f, top1 %.3f" % (d["scored"], d["mean_nll"], d["ppl"], d["top1"]) if d else "no result"))
for n in ("gen_chat_s0",):
    try: print("%s: %r" % (n, open(os.path.join(m, n + ".text"), errors="replace").read()[:200]))
    except OSError: print("%s: no result" % n)
for n in ("prefill_64k", "decode_64k_qsa", "decode_64k_256", "decode_64k_256_dkb", "decode_64k_256_ec65", "decode_64k_sm1", "decode_64k_sm2", "decode_0", "decode_0_sm"):
    d = jget(n)
    if d and d.get("decode_ms_per_token"):
        print("%-15s per token %.1f ms: waiting on device %.1f (busy %.1f), expert reads %.1f, host %.1f" % (n, d["decode_ms_per_token"],
              d["device_wait_ms_per_token"], d["device_busy_ms_per_token"], d["expert_io_ms_per_token"], d["host_ms_per_token"]))
for n in ("decode_64k_256", "prefill_64k"):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
            if "prediction recall" in ln or ln.startswith("expert cache:"): print(n + ": " + ln.strip())
    except OSError: pass
for f in ("decode_profile.txt.err", "decode_profile_64k.txt.err", "decode_profile_64k_qsa.txt.err"):
    try:
        t = open(os.path.join(m, f), errors="replace").read(); i = t.find("device time by kernel during decode")
        print(f.split(".")[0] + ": " + (" | ".join(x.strip() for x in t[i:].splitlines()[1:13]) if i >= 0 else "no result"))
    except OSError: print(f.split(".")[0] + ": no result")
try:
    for ln in open(os.path.join(m, "prefill_64k.txt.err"), errors="replace"):
        if ln.startswith("prefill time") or ln.startswith("follow-up turn") or ln.startswith("n-gram rows:"): print("prefill_64k: " + ln.strip())
except OSError: pass
try:
    t = open(os.path.join(m, "prefill_real_prof.txt.err"), errors="replace").read(); i = t.find("device time by kernel during prefill")
    print("prefill profile (2.5k): " + (" | ".join(x.strip() for x in t[i:].splitlines()[1:13]) if i >= 0 else "no result"))
except OSError: print("prefill profile: no result")
PY
{ echo "--- id checks"; grep -E "long-context decode attention|concurrent|expert cache:" "$M"/decode_64k.txt.err "$M"/decode_0_conc.txt.err 2>/dev/null | head -3; grep -E ": same ids|ids DIFFER|ids differ|speculative decoding:" "$LOG"
  echo "--- prompt attention kernels (attm = 32 keys per step, attm2 = 64, attm3 = query rows from device)"; grep -E "attm" "$OUT/gpu_test.txt" 2>/dev/null | head -9
  echo "--- GPU kernel test (64k decode attention: kernels 1 to 12; attn_decv = 10, attn_dec11/12 = 11/12)"; grep -E "FAIL|attn_dec|attd|all ok" "$OUT/gpu_test.txt" 2>/dev/null | grep -E "T=65536|FAIL|skip|all ok" | head -18
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Generated text of every step: $(pwd)/$LIVE"
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
