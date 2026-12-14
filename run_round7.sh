#!/bin/bash
# Round 7: one command. Supersedes rounds 2 to 6.
# Round 6 found two problems: (1) every Metal kernel added after round 1 was missing on the Mac,
# because a stale generated copy of the shader source was shipped (now generated in build/ only;
# so rounds 2 to 6 never ran their Metal kernels), and (2) the CPU engine gave a mean NLL of 13.1
# on plain English, worse than random guessing (12.4): some part of the layout is read wrongly.
# This round finds which part, on the CPU engine:
#   1. make check, GPU kernel self-test (first run of the current kernels on Metal)
#   2. variant search by depth: the first K layers only, K = 0, 1, 2, 4, 8, 16, all; each open
#      detail kept only if perplexity drops (tools/variant_search.py, writes best.map)
#   3. perplexity profile by depth and an ablation table (each kind of sublayer left out)
#   4. with the best reading: Metal vs CPU perplexity, a short generation, decode and prefill timing
#
#   ./run_round7.sh /path/to/model-00001-of-00002.gguf
#
# Optional environment:
#   REF_DIR=dir / REF_URL=http://127.0.0.1:8080   reference ids (same as earlier rounds)
#   QUICK=1        short version (one search pass, shorter texts)
#   BUDGET_GB=10   peak RSS target used for the automatic expert cache size
# Output: results/round7_<host>_<time>.tar.gz (send that file back) and a summary at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,20p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round7_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
QUICK=${QUICK:-0}
BUDGET_GB=${BUDGET_GB:-10}
PPL_N=64; DEPTHS=0,1,2,4,8,16,all; GEN=64; PF_TOKENS=2000
[ "$QUICK" = "1" ] && { PPL_N=40; DEPTHS=0,2,8,all; GEN=32; PF_TOKENS=1000; }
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
grep -E "FAIL|router|metal:" "$OUT/gpu_test.txt" | tee -a "$LOG" | head -10

MODEL="$1"; M="$OUT/model1"; mkdir -p "$M"; echo "$MODEL" >"$M/path.txt"
step "header dump and tensor mapping ($MODEL)"
python3 tools/gguf_dump.py "$MODEL" --json "$M/dump.json" >"$M/dump.txt" 2>&1
./build/qe arch "$MODEL" >"$M/arch.txt" 2>&1; ARC=$?
tail -30 "$M/arch.txt" | tee -a "$LOG"
EXTRA=""; [ $ARC = 2 ] && { echo "  unmapped tensors; running with --allow-unmapped" | tee -a "$LOG"; EXTRA="--allow-unmapped"; }
G="--gpu --mem-budget-gb $BUDGET_GB $EXTRA"
python3 -c "import sys; sys.path.insert(0, 'tools'); import variant_search as v; open(sys.argv[1], 'w').write(v.TEXT)" "$M/ppl_text.txt"

step "perplexity, default reading, CPU reference engine ($PPL_N tokens)"
limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n $PPL_N $EXTRA
cat "$M/ppl_cpu.txt" | tee -a "$LOG"; grep -i "token\|warn" "$M/ppl_cpu.txt.err" | head -5 | tee -a "$LOG"
./build/qe tokenize "$MODEL" --pieces - <"$M/ppl_text.txt" >"$M/ppl_tokens.txt" 2>&1
head -c 1500 "$M/ppl_tokens.txt" >>"$LOG"

step "variant search by depth on the CPU engine (depths $DEPTHS, $PPL_N tokens each)"
python3 tools/variant_search.py "$MODEL" --out "$M/vs" -n $PPL_N --depths $DEPTHS --timeout 1200 -- $EXTRA 2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
BEST="$M/vs/best.map"; [ -s "$BEST" ] || { echo "# no search result" >"$BEST"; }
cat "$BEST" | tee -a "$LOG"

step "best reading: CPU reference engine vs Metal on 32 tokens"
limit 2400 "$M/ppl_cpu_best.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n 32 --map "$BEST" $EXTRA
cat "$M/ppl_cpu_best.txt" | tee -a "$LOG"
limit 1800 "$M/ppl_gpu_best.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n 32 --map "$BEST" $G
cat "$M/ppl_gpu_best.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu_best.txt.err" | head -5 | tee -a "$LOG"

step "best reading: short generation"
limit 1200 "$M/gen_short.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n 24 --map "$BEST" $G --json "$M/gen_short.json"
grep -E "^text|prefill" "$M/gen_short.txt.err" | tee -a "$LOG"
limit 1200 "$M/gen_chat.txt" ./build/qe run "$MODEL" -p "<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
" -n 48 --map "$BEST" $G --json "$M/gen_chat.json"
grep -E "^text|prefill" "$M/gen_chat.txt.err" | tee -a "$LOG"

REF=${REF_DIR:-$(ls -td results/round1*/ref 2>/dev/null | head -1)}
if [ -n "${REF_URL:-}" ]; then
  step "reference token ids from $REF_URL"; REF="$OUT/ref"
  run python3 tests/make_reference.py --url "$REF_URL" --out "$REF" --lengths 1,2,7,33,257
fi
if [ -n "$REF" ] && [ -d "$REF" ]; then
  step "greedy ids vs reference ($REF), best reading, Metal"
  limit 3600 "$M/check_ref_gpu.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len 300 --json "$M/check_ref_gpu.json" -- --map "$BEST" $G --spec 0
  tail -8 "$M/check_ref_gpu.txt" | tee -a "$LOG"
else
  echo "  no reference ids (set REF_URL or REF_DIR); skipped the token-id check" | tee -a "$LOG"
fi

step "best reading: decode speed (depth 0 and 2000) and a real ${PF_TOKENS}-token prompt"
limit 1800 "$M/decode_0.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --map "$BEST" $G --json "$M/decode_0.json"
grep prefill "$M/decode_0.txt.err" | tee -a "$LOG"
limit 1800 "$M/decode_2000.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --fake-past 2000 --map "$BEST" $G --json "$M/decode_2000.json"
grep prefill "$M/decode_2000.txt.err" | tee -a "$LOG"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
limit 3600 "$M/prefill_real.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 32 --map "$BEST" $G --json "$M/prefill_real.json"
grep prefill "$M/prefill_real.txt.err" | tee -a "$LOG"

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import glob, json, os, sys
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
print("random guessing over 248320 tokens would give mean nll 12.42")
for n in ("ppl_cpu", "ppl_cpu_best", "ppl_gpu_best"):
    d = first_json(os.path.join(m, n + ".txt"))
    print("%-13s %s" % (n, "mean nll %.4f, ppl %.2f, top1 %.3f, %.0f s" % (d["mean_nll"], d["ppl"], d["top1"], d["seconds"]) if d else "no result"))
try:
    vs = json.load(open(os.path.join(m, "vs", "variant_search.json")))
    print("variant search: best %s (mean nll %s) after %d runs" % (vs.get("best"), vs.get("best_mean_nll"), len(vs["runs"])))
    print("profile by depth: %s" % vs.get("profile"))
    print("ablation: %s" % vs.get("ablation"))
except Exception as e:
    print("variant search: no result (%s)" % e)
for n in ("gen_short", "gen_chat"):
    try:
        t = [l for l in open(os.path.join(m, n + ".txt.err"), errors="replace") if l.startswith("text:")]
        print("%s: %s" % (n, t[0].strip()[:300] if t else "no text"))
    except OSError: print("%s: no result" % n)
for n in ("decode_0", "decode_2000", "prefill_real"):
    try:
        d = json.load(open(os.path.join(m, n + ".json")))
        r = rss(os.path.join(m, n + ".txt"))
        print("%-12s prefill %8.2f t/s (%d tokens), decode %6.2f t/s, peak RSS %s" % (n, d["prefill_tps"], d["prefill_tokens_run"],
              d["decode_tps"], "%.2f GB" % r if r else "-"))
    except Exception: print("%-12s no result" % n)
p = os.path.join(m, "check_ref_gpu.txt")
if os.path.exists(p): print("check_ref: " + (open(p, errors="replace").read().strip().splitlines() or ["(empty)"])[-1])
PY
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
