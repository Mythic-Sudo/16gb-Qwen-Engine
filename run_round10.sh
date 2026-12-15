#!/bin/bash
# Round 10: one command. Supersedes rounds 2 to 9.
# Round 9's best reading (neox rope, ssm_a as A, n-gram memory before its layer; nll 1.357) is now the
# default, so plain chat output should read well. New in this round, each compared with the old path:
#   - Q6_K decode GEMV (output head, attention output) with half the loads of the old kernel
#   - one-row GEMV for small matrices (Q8_0 gated residual and shared experts)
#   - register-resident attention with online softmax, for decode and for prompt chunks
#     (round 9's 15k-token prompt did not finish; this replaces the slow prompt attention)
#   - tiled prompt GEMM for the IQ expert formats (round 9 fell back to the slow grouped GEMM)
#   - early GPU hand-off every 48 launches is now the default (round 9: same ids, a bit faster)
#   - a prefill time split and a per-kernel prefill table
#
#   ./run_round10.sh /path/to/model-00001-of-00002.gguf
#
# Takes about 1 hour (estimate). Optional environment:
#   SKIP_CHECK=1      skip make check (about 5 minutes)
#   FULL=1            also time decode at 15000 tokens of context, new and old attention
#   SKIP_15K=1        skip the 15k-token prompt (up to 40 minutes if it is still slow)
#   RUN_SEARCH=1      run the short variant search of the CPU engine (about 30 minutes)
#   BUDGET_GB=10      peak RSS target used for the automatic expert cache size
# Output: results/round10_<host>_<time>.tar.gz (send that file back) and a summary at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,23p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round10_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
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
step "unit tests incl. Metal forward pass on toy models (make check)"
[ "${SKIP_CHECK:-0}" = 1 ] || run sh -c "make check >'$OUT/check.txt' 2>&1"
grep -E "metal|FAIL|SKIP|router" "$OUT/check.txt" | tee -a "$LOG" | head -20
step "GPU kernels"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|router|metal:|all ok" "$OUT/gpu_test.txt" | tee -a "$LOG" | head -10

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

step "perplexity with the new defaults: Metal (whole text) and CPU ($PPL_N tokens); round 9 best was 1.357"
limit 1800 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 --nll-out "$M/nll_gpu.txt" $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N $EXTRA
cat "$M/ppl_cpu.txt" | tee -a "$LOG"; grep -E "ssm_|decided: (delta|gated|n-gram)" "$M/ppl_cpu.txt.err" | head -8 | tee -a "$LOG"

step "generation with the new defaults, Metal (speculative decoding off, then on: the ids must match)"
CHAT="<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
"
STORY="The river runs past the old mill and under a stone bridge before it reaches the town. Every morning"
gen() { # name spec prompt
  limit 1200 "$M/$1.txt" ./build/qe run "$MODEL" -p "$3" -n $GEN --spec $2 $G --json "$M/$1.json"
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
gen gen_short_s0 0 "The capital of France is"
gen gen_story_s0 0 "$STORY"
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


if [ "${RUN_SEARCH:-0}" = 1 ]; then
  step "short variant search on the CPU engine ($PPL_N tokens): the old readings are now the alternatives"
  python3 tools/variant_search.py "$MODEL" --out "$M/vs" --text "$TEXT" -n $PPL_N --depths all --min-gain 0.03 --timeout 1800 -- $EXTRA \
    2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
fi

P0="The capital of France is"
same() { # a b label
  if cmp -s "$M/$1.txt" "$M/$2.txt"; then echo "$3: same ids" | tee -a "$LOG"; else echo "$3: ids DIFFER (see $1.txt and $2.txt)" | tee -a "$LOG"; fi; }
dec() { # name limit extra args...
  local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n $GEN --spec 0 $G "$@" --json "$M/$n.json"
  grep -E "^decode time|prefill" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }

step "decode speed at depth 0, and the new kernels each turned off (ids must match)"
dec decode_0 1200
dec decode_0_oldattn 1200 --no-flash-attn;  same decode_0 decode_0_oldattn "register-resident decode attention vs old"
dec decode_0_oldq6k 1200 --no-fast-q6k;     same decode_0 decode_0_oldq6k "Q6_K decode GEMV vs old"
dec decode_0_nogemv1 1200 --gemv1-rows 0;   same decode_0 decode_0_nogemv1 "one-row GEMV vs old"
dec decode_0_commit0 1200 --commit-every 0; same decode_0 decode_0_commit0 "hand-off every 48 launches vs one buffer"
step "device time by kernel during decode (one command buffer per kernel, so only the shares count)"
limit 1200 "$M/decode_profile.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --profile-kernels --json "$M/decode_profile.json"
grep -A40 "decode time per token" "$M/decode_profile.txt.err" | tee -a "$LOG"

step "decode speed at depth 2000 (random past); depth 15000, new and old attention, with FULL=1"
dec decode_2000 1200 --fake-past 2000
if [ "${FULL:-0}" = 1 ]; then
  dec decode_15000 1800 --fake-past 15000
  dec decode_15000_oldattn 1800 --fake-past 15000 --no-flash-attn
  same decode_15000 decode_15000_oldattn "decode at 15000, new attention vs old"
fi

step "a real ${PF_TOKENS}-token prompt: new path, old attention, token by token (ids must match), then the prefill split"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
pre() { local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 32 --spec 0 $G "$@" --json "$M/$n.json"
  grep -E "^prefill" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
pre prefill_real 1800
pre prefill_real_oldattn 1800 --no-flash-attn; same prefill_real prefill_real_oldattn "prompt with new attention vs old"
pre prefill_real_tbt 2400 --prefill-chunk 0;   same prefill_real prefill_real_tbt "chunked prompt vs token by token"
pre prefill_real_profile 1800 --profile-prefill
grep -A40 "device time by kernel during prefill" "$M/prefill_real_profile.txt.err" | head -30 | tee -a "$LOG"

if [ "${SKIP_15K:-0}" != 1 ]; then
  step "a 15k-token prompt (the target size): prompt speed and peak memory, then a warm follow-up"
  PROMPT15=$(python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); print((t * 4)[:60000])" "$OUT/long_prompt.txt")
  limit 2400 "$M/prefill_15k.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --spec 0 $G --json "$M/prefill_15k.json"
  grep -E "^prefill|^decode time" "$M/prefill_15k.txt.err" | tail -3 | tee -a "$LOG"
fi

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
print("round 9 best reading: mean nll 1.357; random guessing would give 12.42")
for n in ("ppl_gpu", "ppl_cpu"):
    d = first_json(os.path.join(m, n + ".txt"))
    print("%-8s %s" % (n, "%d tokens: mean nll %.4f, ppl %.2f, top1 %.3f" % (d["scored"], d["mean_nll"], d["ppl"], d["top1"]) if d else "no result"))
for n in ("gen_short_s0", "gen_story_s0", "gen_chat_s0", "gen_chat_s4"):
    try: print("%s: %r" % (n, open(os.path.join(m, n + ".text"), errors="replace").read()[:300]))
    except OSError: print("%s: no result" % n)
try: print(open(os.path.join(m, "variant_search.txt"), errors="replace").read().strip().splitlines()[-1])
except Exception: pass
for n in ("decode_0", "decode_0_oldattn", "decode_0_oldq6k", "decode_0_nogemv1", "decode_0_commit0", "decode_2000",
          "decode_15000", "decode_15000_oldattn", "prefill_real", "prefill_real_oldattn", "prefill_real_tbt", "prefill_15k"):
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
for f, key in (("decode_profile.txt.err", "device time by kernel during decode"), ("prefill_real_profile.txt.err", "device time by kernel during prefill")):
    try:
        t = open(os.path.join(m, f), errors="replace").read(); i = t.find(key)
        print("\n".join(t[i:].splitlines()[:14]) if i >= 0 else key + ": no result")
    except OSError: print(key + ": no result")
for f in ("prefill_real.txt.err", "prefill_15k.txt.err"):
    try:
        for ln in open(os.path.join(m, f), errors="replace"):
            if ln.startswith("prefill time"): print(f.split(".")[0] + ": " + ln.strip())
    except OSError: pass
PY
grep -E ": same ids|ids DIFFER|speculative decoding:" "$LOG" | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
