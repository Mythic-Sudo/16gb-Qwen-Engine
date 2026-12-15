#!/bin/bash
# Round 23: one command. Supersedes rounds 2 to 22 (their unmeasured checks are kept below).
# Measured runs from earlier rounds were dropped to keep the run short (MTP readings, old GEMM tiles,
# prompt experts kept, MoE per chunk, narrow norms, the round 12 decode attention).
# Targets are now at 64k context: decode over 30 t/s and prompt over 600 t/s with about 64000 tokens.
# Bar to beat: MoEShift gets about 20 t/s decode at 64k on this Mac.
# New in round 23:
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
#   ./run_round23.sh /path/to/model-00001-of-00002.gguf
#
# The core run takes about 40 to 70 minutes (estimate; the two 60k prompts may take 30). SKIP64=1
# leaves the 64k prompt out. LONG=1 adds more 15k and 64k variants. FULL=1 adds make check, the CPU
# perplexity and the variant search.
# Output: results/round23_<host>_<time>.tar.gz and results/.../summary.txt (paste that file back).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round23_${HOST}_${TS}"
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
grep -E "FAIL|router|metal:|all ok|attn_dec|attm_|gemmm_" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -20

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
same() { # a b label
  if cmp -s "$M/$1.txt" "$M/$2.txt"; then echo "$3: same ids" | tee -a "$LOG"; else echo "$3: ids DIFFER (see $1.txt and $2.txt)" | tee -a "$LOG"; fi; }
dec() { # name limit tokens prompt extra args...
  local n=$1 s=$2 k=$3 p=$4; shift 4
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$p" -n $k --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|prefill .* tok" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
step "expert reads that bypass the OS file cache (round 20 behaviour), before other runs fill it"
vm_stat >"$OUT/vm_stat_start.txt" 2>&1
dec decode_0_nopc 600 $GEN "$P0" --no-page-cache
dec decode_64k_nopc 900 32 "$P0" --fake-past 64000 --no-page-cache
grep -E "memory plan|expert cache:" "$M/decode_0_nopc.txt.err" | head -2 | tee -a "$LOG"


step "perplexity with the defaults on Metal (whole text; round 9 best reading was 1.357)"
limit 900 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
limit 900 "$M/ppl_gpu_tattn.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G --tensor-attn
cat "$M/ppl_gpu_tattn.txt" | tee -a "$LOG"; grep -E "metal:|qe:|tensor-op" "$M/ppl_gpu_tattn.txt.err" | head -5 | tee -a "$LOG"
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



P0="The capital of France is"
same() { # a b label
  if cmp -s "$M/$1.txt" "$M/$2.txt"; then echo "$3: same ids" | tee -a "$LOG"; else echo "$3: ids DIFFER (see $1.txt and $2.txt)" | tee -a "$LOG"; fi; }
dec() { # name limit tokens prompt extra args...
  local n=$1 s=$2 k=$3 p=$4; shift 4
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$p" -n $k --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|prefill .* tok" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }

step "64k context first: decode at 64000 tokens of context (target over 30 t/s): new kernel, round 16 kernels, flash"
dec decode_64k 900 32 "$P0" --fake-past 64000
dec decode_64k_256 1200 256 "$P0" --fake-past 64000   # 32 tokens are mostly a cold expert cache; 256 shows the warm rate
dec decode_64k_mma 900 32 "$P0" --fake-past 64000 --dec-splits 0; same decode_64k decode_64k_mma "64k decode attention: split kernel vs matrix units"
dec decode_64k_dk1 900 32 "$P0" --fake-past 64000 --dec-kernel 1; same decode_64k decode_64k_dk1 "64k decode attention: staged keys vs round 19 kernel"
dec decode_64k_pf12 900 32 "$P0" --fake-past 64000 --prefetch-k 12; same decode_64k decode_64k_pf12 "64k decode, 12 expert guesses vs 8"
dec decode_64k_pq6 900 32 "$P0" --fake-past 64000 --prefetch-queue 6; same decode_64k decode_64k_pq6 "64k decode, 6 waiting guesses vs 2"
dec decode_64k_conc 900 32 "$P0" --fake-past 64000 --concurrent; same decode_64k decode_64k_conc "64k decode, concurrent launches vs serial"
dec decode_64k_s64 900 32 "$P0" --fake-past 64000 --dec-splits 64
dec decode_64k_s1024 900 32 "$P0" --fake-past 64000 --dec-splits 1024
dec decode_64k_ec8 900 32 "$P0" --fake-past 64000 --expert-cache-gb 8; same decode_64k decode_64k_ec8 "64k decode, 8 GB expert cache vs automatic"
step "decode at 15000 tokens of context"
dec decode_15k 900 32 "$P0" --fake-past 15000
dec decode_15k_mma 900 32 "$P0" --fake-past 15000 --dec-splits 0; same decode_15k decode_15k_mma "15k decode attention: split kernel vs matrix units"
step "decode at short context: defaults, concurrent launches, narrow norms (ids must match)"
dec decode_0 600 $GEN "$P0"
dec decode_0_conc 600 $GEN "$P0" --concurrent; same decode_0 decode_0_conc "decode, concurrent launches vs serial"
dec decode_0_pf12 600 $GEN "$P0" --prefetch-k 12; same decode_0 decode_0_pf12 "decode, 12 expert guesses vs 8"
dec decode_0_pq6 600 $GEN "$P0" --prefetch-queue 6; same decode_0 decode_0_pq6 "decode, 6 waiting guesses vs 2"
same decode_0 decode_0_nopc "decode, OS file cache vs bypass"
dec decode_0_ec8 600 $GEN "$P0" --expert-cache-gb 8; same decode_0 decode_0_ec8 "decode, 8 GB expert cache vs automatic"
dec decode_long 900 256 "$STORY"
dec decode_trace 900 256 "$STORY" --trace "$M/routing_trace.txt"; same decode_long decode_trace "long decode, with the routing trace"
dec decode_long_conc 900 256 "$STORY" --concurrent; same decode_long decode_long_conc "long decode, concurrent launches vs serial"
decs() { # name limit tokens prompt extra args... (speculative decoding, prompt lookup, 4 drafts)
  local n=$1 s=$2 k=$3 p=$4; shift 4
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$p" -n $k --spec 4 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|^speculative" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
decs decode_long_spec 900 256 "$STORY"; same decode_long decode_long_spec "long decode, speculative vs plain"
decs decode_long_spec_nofew 900 256 "$STORY" --no-few-gemm; same decode_long decode_long_spec_nofew "long decode, speculative with round 22 verify GEMMs vs plain"
step "device time by kernel during decode (one command buffer per kernel, so only the shares count)"
limit 600 "$M/decode_profile.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --profile-kernels --json "$M/decode_profile.json"
grep -A40 "decode time per token" "$M/decode_profile.txt.err" | tee -a "$LOG"

step "a real ${PF_TOKENS}-token prompt: new path and round 9 attention (ids must match), with the time split"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
pre() { local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 128 --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
pre prefill_real 900
pre prefill_tattn 900 --tensor-attn; same prefill_real prefill_tattn "prompt, tensor-op attention vs matrix-unit attention (half precision, small differences possible)"
# kernel tables come from separate runs: profile mode puts every kernel in its own command buffer,
# which adds host time (about 10 s of 84 s at 21k tokens in round 17, an estimate)
pre prefill_real_prof 900 --profile-prefill
grep -A30 "device time by kernel during prefill" "$M/prefill_real_prof.txt.err" | head -24 | tee -a "$LOG"
pre prefill_tattn_prof 900 --tensor-attn --profile-prefill
grep -A30 "device time by kernel during prefill" "$M/prefill_tattn_prof.txt.err" | head -24 | tee -a "$LOG"
pre prefill_tgs0 900 --attn-tgs 0; same prefill_real prefill_tgs0 "prompt, long key chunks vs round 19 chunks"
pre prefill_conc 900 --concurrent; same prefill_real prefill_conc "prompt then decode, concurrent launches vs serial"

step "a 15k-token prompt (target over 600 t/s); LONG=1 also runs 4096-token chunks"
PROMPT15=$(python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); print((t * 4)[:60000])" "$OUT/long_prompt.txt")
V15="tattn:--tensor-attn"; [ "${LONG:-0}" = 1 ] && V15="tattn:--tensor-attn tgs0:--attn-tgs_0 moe2k:--moe-span_2048 simd:--no-tensor-gemm"
for V in $V15; do
  N=${V%%:*}; A=${V#*:}; A=${A//_/ }
  limit 1500 "$M/prefill_15k_$N.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --spec 0 $G $A --json "$M/prefill_15k_$N.json" --live "$LIVE" --live-title "prefill_15k_$N"
  grep -E "^prefill|^decode time" "$M/prefill_15k_$N.txt.err" | tail -3 | tee -a "$LOG"
done
CHUNKS=1024; { [ "${LONG:-0}" = 1 ] || [ "${FULL:-0}" = 1 ]; } && CHUNKS="1024 4096"
for C in $CHUNKS; do
  limit 1500 "$M/prefill_15k_c$C.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --spec 0 $G --prefill-chunk $C --json "$M/prefill_15k_c$C.json" --live "$LIVE" --live-title "prefill_15k_c$C"
  grep -E "^prefill|^decode time" "$M/prefill_15k_c$C.txt.err" | tail -3 | tee -a "$LOG"
done
limit 1500 "$M/prefill_15k_prof.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 4 --spec 0 $G --tensor-attn --profile-prefill --json "$M/prefill_15k_prof.json"
grep -A30 "device time by kernel during prefill" "$M/prefill_15k_prof.txt.err" | head -24 | tee -a "$LOG"

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 64k prompt: about 60000 tokens, then 64 tokens of decode on that cache (targets: prompt 600 t/s, decode 30 t/s)"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  p64() { local n=$1; shift
    limit 3000 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 256 --spec ${PSPEC:-0} $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
    grep -E "^prefill|^decode time|^speculative" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
  p64 prefill_64k_tattn --tensor-attn
  p64 prefill_64k
  PSPEC=4 p64 prefill_64k_spec; same prefill_64k prefill_64k_spec "64k decode after the real prompt, speculative vs plain"
  if [ "${LONG:-0}" = 1 ] || [ "${FULL:-0}" = 1 ]; then p64 prefill_64k_tgs0 --attn-tgs 0; p64 prefill_64k_mma --dec-splits 0; fi
fi

if [ "${FULL:-0}" = 1 ]; then
  step "FULL: the same prompt token by token, decode at 15000 tokens of context, variant search"
  pre prefill_real_tbt 2400 --prefill-chunk 0; same prefill_real prefill_real_tbt "chunked prompt vs token by token"
  dec decode_15000 1800 $GEN "$P0" --fake-past 15000
  python3 tools/variant_search.py "$MODEL" --out "$M/vs" --text "$TEXT" -n $PPL_N --depths all --min-gain 0.03 --timeout 1800 -- $EXTRA \
    2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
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
print("round 23: few-token verify GEMMs (default; *_nofew = round 22); *_spec = speculative decoding (prompt lookup, same ids), reported apart")
print("round 22: 64k decode attention with staged keys (default; *_dk1 = round 19 kernel); *_pf12 = 12 expert guesses; *_pq6 = 6 waiting guesses")
print("round 18 on the Mac: decode 21.9 t/s, 64k decode 9.2 t/s (busy 73.5, expert reads 27.3), prompt 376 t/s at 3.2k and 264 t/s at 21k, peak 8.17 GB")
print("round 21: expert reads through the OS file cache by default (*_nopc = bypass, round 20 behaviour); *_ec8 = 8 GB expert cache")
print("round 20: tensor-op GEMMs and moe-span 4096 default (*_simd = old tiles); *_tattn = --tensor-attn; *_tgs0 = round 19 key chunks")
print("round 17 on the Mac: decode 20.3 t/s, 64k decode 8.7 t/s, prompt 369 t/s at 3.2k and 251 t/s at 21k (tensor-op GEMMs), peak 8.0 GB")
print("round 19: decode attention split kernel (default; *_mma = --dec-splits 0, *_flash = round 12 kernel, *_s64/_s1024 = splits); *_conc = --concurrent")
print("round 13/14 on the Mac: decode 19.5 t/s, 64k decode 5.6 t/s (busy 142 ms), prompt 222 t/s at 3.2k (32x32 tiles), 15k prompt 65 t/s, peak 8.3 GB")
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
tps = lambda n, k="decode_tps": (jget(n) or {}).get(k, 0)
d64n = ("decode_64k", "decode_64k_256", "decode_64k_mma", "decode_64k_dk1", "decode_64k_pf12", "decode_64k_pq6", "decode_64k_conc", "decode_64k_s64", "decode_64k_s1024", "decode_64k_nopc", "decode_64k_ec8")
d64 = max(tps(n) for n in d64n)
P64N = ("prefill_64k", "prefill_64k_spec", "prefill_64k_tattn", "prefill_64k_tgs0", "prefill_64k_mma")
p64 = max(tps(n, "prefill_tps") for n in P64N)
r64 = max(tps(n) for n in P64N if n != "prefill_64k_spec")
dec = [tps(n) for n in ("decode_long", "decode_long_conc", "decode_0", "decode_0_conc", "decode_0_pf12", "decode_0_pq6", "decode_0_nopc", "decode_0_ec8")]
P15N = ("prefill_15k_c1024", "prefill_15k_c4096", "prefill_15k_tattn", "prefill_15k_tgs0", "prefill_15k_moe2k", "prefill_15k_simd")
p15 = [tps(n, "prefill_tps") for n in P15N]
p25 = max(tps(n, "prefill_tps") for n in ("prefill_real", "prefill_tattn", "prefill_tgs0", "prefill_conc"))
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
pbest = max(P64N, key=lambda n: tps(n, "prefill_tps"))
pj = jget(pbest)
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s:   %s  %s" % ("%.1f t/s after the real 60k prompt; %.1f t/s best with a fake 64k cache" % (r64, d64), "MET" if max(r64, d64) > 30 else "not yet"))
print("  prompt at 64k over 600 t/s:  %s  %s" % ("%.0f t/s (%s, %d tokens, %.0f s; default %.0f, tensor attention %.0f)" % (p64, pbest, pj.get("prefill_tokens_run", 0), pj.get("prefill_seconds", 0), tps("prefill_64k", "prefill_tps"), tps("prefill_64k_tattn", "prefill_tps")) if pj else "NO RESULT", "MET" if p64 >= 600 else "not yet"))
print("  64k decode by kernel:        " + ", ".join("%s %.1f" % (n[11:] or "split", tps(n)) for n in d64n))
print("  peak RSS under 10 GB:        worst %.2f GB (64k prompt %s)  %s" % (max(rs) if rs else 0, "%.2f GB" % rss(os.path.join(m, "prefill_64k.txt")) if rss(os.path.join(m, "prefill_64k.txt")) else "-", "MET" if rs and max(rs) < 10 else "check"))
print("  short context:               decode best %.1f t/s; prompt 15k %.0f t/s, 2.5k %.0f t/s; decode at 15k %.1f (mma %.1f)" % (
      max(dec), max(p15), p25, tps("decode_15k"), tps("decode_15k_mma")))
def io(n):
    d = jget(n) or {}
    return "%.1f t/s, expert reads %.1f ms" % (d.get("decode_tps", 0), d.get("expert_io_ms_per_token", 0)) if d else "no result"
print("  bar: MoEShift about 20 t/s at 64k")
def sp(n):
    d = jget(n) or {}
    return "%.1f t/s (%d of %d drafts accepted, %d passes)" % (d.get("decode_tps", 0), d.get("spec_accepted", 0), d.get("spec_drafted", 0), d.get("spec_passes", 0)) if d else "no result"
def hits(n):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
            if "expert hits" in ln:
                h, mi = int(ln.split("expert hits")[1].split()[0]), int(ln.split("misses")[1].split()[0])
                return "%s %.1f%% hits of %d" % (n, 100.0 * h / max(1, h + mi), h + mi)
    except Exception: pass
    return n + " -"
d = jget("decode_64k_256")
print("  64k decode over 256 tokens (warm expert cache): %s; expert cache %s" % (
      "%.1f t/s, expert reads %.1f ms, busy %.1f ms" % (d.get("decode_tps", 0), d.get("expert_io_ms_per_token", 0), d.get("device_busy_ms_per_token", 0)) if d else "no result",
      ", ".join(hits(n) for n in ("decode_64k", "decode_64k_256", "prefill_64k", "decode_long", "decode_0"))))
print("  speculative (prompt lookup): 64k after the real prompt %s vs plain %.1f; long decode %s, round 22 GEMMs %s, plain %.1f" % (
      sp("prefill_64k_spec"), tps("prefill_64k"), sp("decode_long_spec"), sp("decode_long_spec_nofew"), tps("decode_long")))
print("  OS file cache for expert reads: 64k on %s, off %s; short on %s, off %s; 8 GB expert cache: 64k %s, short %s" % (
      io("decode_64k"), io("decode_64k_nopc"), io("decode_0"), io("decode_0_nopc"), io("decode_64k_ec8"), io("decode_0_ec8")))
def vmfile(f):
    try:
        t = open(os.path.join(out, f), errors="replace").read(); pg = 16384
        for ln in t.splitlines():
            if "page size of" in ln: pg = int(ln.split("page size of")[1].split()[0])
            if ln.startswith("File-backed pages"): return int(ln.split(":")[1].strip().rstrip(".")) * pg / 1e9
    except Exception: pass
    return None
a, b = vmfile("vm_stat_start.txt"), vmfile("vm_stat_end.txt")
print("  OS file cache (file-backed pages, whole system): start %s, end %s" % ("%.2f GB" % a if a else "-", "%.2f GB" % b if b else "-"))
for f in ("decode_0_nopc.txt.err", "decode_0.txt.err"):
    try:
        for ln in open(os.path.join(m, f), errors="replace"):
            if ln.startswith("memory plan") or ln.startswith("expert cache:"): print("  " + ln.strip())
    except OSError: pass
try:
    mt = json.loads(open(os.path.join(m, "mtp_test.txt")).read().strip().splitlines()[-1])
    print("MTP draft: model top-1 on the text %.3f; best reading %s agrees %.3f" % (mt["model_text_top1"], mt["best"], mt["best_agree"]))
    print("  " + ", ".join("%s %.2f" % (v["variant"], v["agree"]) for v in mt["variants"]))
except Exception: print("MTP draft: no result")
dt = jget("decode_trace")
if dt: print("expert guesses (next layer's router on this layer's input): top-8 recall %.3f, top-12 recall %.3f" % (dt.get("pred_recall_k", 0), dt.get("pred_recall_k4", 0)))
try:
    for ln in open(os.path.join(m, "decode_trace.txt.err"), errors="replace"):
        if "expert hits" in ln: print("decode_trace: " + ln.strip())
except OSError: pass
for n in ("ppl_gpu", "ppl_gpu_tattn", "ppl_cpu"):
    d = first_json(os.path.join(m, n + ".txt"))
    print("%-8s %s" % (n, "%d tokens: mean nll %.4f, ppl %.2f, top1 %.3f" % (d["scored"], d["mean_nll"], d["ppl"], d["top1"]) if d else "no result"))
for n in ("gen_chat_s0", "gen_chat_s4"):
    try: print("%s: %r" % (n, open(os.path.join(m, n + ".text"), errors="replace").read()[:300]))
    except OSError: print("%s: no result" % n)
try: print(open(os.path.join(m, "variant_search.txt"), errors="replace").read().strip().splitlines()[-1])
except Exception: pass
for n in P64N + d64n + ("decode_15k", "decode_15k_mma",
          "decode_0", "decode_0_conc", "decode_0_pf12", "decode_0_pq6", "decode_0_nopc", "decode_0_ec8", "decode_long", "decode_long_conc", "decode_long_spec", "decode_long_spec_nofew", "decode_15000",
          "prefill_real", "prefill_tattn", "prefill_tgs0", "prefill_conc",
          "prefill_real_tbt", "prefill_real_prof", "prefill_tattn_prof", "prefill_15k_prof") + P15N:
    try:
        d = json.load(open(os.path.join(m, n + ".json")))
        r = rss(os.path.join(m, n + ".txt"))
        print("%-20s prefill %8.2f t/s (%d tokens, %.1f s), decode %6.2f t/s, peak RSS %s" % (n, d["prefill_tps"], d["prefill_tokens_run"],
              d["prefill_seconds"], d["decode_tps"], "%.2f GB" % r if r else "-"))
        if d.get("decode_ms_per_token"):
            print("%-20s   per token %.1f ms: waiting on device %.1f (device busy %.1f), expert reads %.1f, host %.1f; %.0f launches, %.1f syncs" % (
                "", d["decode_ms_per_token"], d["device_wait_ms_per_token"], d["device_busy_ms_per_token"], d["expert_io_ms_per_token"],
                d["host_ms_per_token"], d["launches_per_token"], d["decode_syncs_per_token"]))
    except Exception: print("%-20s no result" % n)
for f, key in (("decode_profile.txt.err", "device time by kernel during decode"), ("prefill_15k_prof.txt.err", "device time by kernel during prefill"),
               ("prefill_real_prof.txt.err", "device time by kernel during prefill"),
               ("prefill_tattn_prof.txt.err", "device time by kernel during prefill")):
    try:
        t = open(os.path.join(m, f), errors="replace").read(); i = t.find(key)
        print("\n".join(t[i:].splitlines()[:14]) if i >= 0 else key + ": no result")
    except OSError: print(key + ": no result")
for f in [n + ".txt.err" for n in P64N + ("prefill_real", "prefill_tattn") + P15N]:
    try:
        for ln in open(os.path.join(m, f), errors="replace"):
            if ln.startswith("prefill time"): print(f.split(".")[0] + ": " + ln.strip())
    except OSError: pass
PY
{ echo "--- id checks"; grep -E "long-context decode attention|concurrent|expert cache:" "$M"/decode_64k.txt.err "$M"/decode_0_conc.txt.err 2>/dev/null | head -3; grep -E ": same ids|ids DIFFER|speculative decoding:" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|attn_dec|attm_|all ok|gemmm_|skip" "$OUT/gpu_test.txt" 2>/dev/null | head -30
  echo "--- tensor ops"; cat "$OUT/gpu_test.txt" "$M"/*.err 2>/dev/null | grep -E "metal: optional|tensor-op prefill GEMM|tensor-op attention" | sort | uniq -c | cut -c1-1600 | head -8
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Generated text of every step: $(pwd)/$LIVE"
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
