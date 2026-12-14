#!/bin/bash
# Round 8: one command. Supersedes rounds 2 to 7.
# Round 7 showed Metal and the CPU engine agree, but both gave near-random predictions (mean NLL
# 12.35 against 12.42 for guessing). Public framework docs (NVIDIA Megatron-Bridge and NeMo
# AutoModel API pages for Qwen4-Exp) showed three formulas that the engine had wrong:
#   - the delta-net output gate is sigmoid(z), not silu(z) (30 of the 40 layers)
#   - the n-gram memory gate is sigmoid(signed_sqrt(<k, q>/sqrt(d))), not sigmoid(<k, q>/sqrt(d))
#   - the n-gram history and its conv restart after the ple eos token
# This round measures the fixed defaults first (CPU and Metal), then the old reading for comparison,
# then flips one open detail at a time at full depth (kept only if NLL drops by more than 0.05).
#
#   ./run_round8.sh /path/to/model-00001-of-00002.gguf
#
# Optional environment:
#   REF_DIR=dir / REF_URL=http://127.0.0.1:8080   reference ids (same as earlier rounds)
#   QUICK=1        short version (shorter texts)
#   SKIP_SEARCH=1  skip the variant search (about 25 minutes)
#   BUDGET_GB=10   peak RSS target used for the automatic expert cache size
# Output: results/round8_<host>_<time>.tar.gz (send that file back) and a summary at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,19p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round8_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
QUICK=${QUICK:-0}
BUDGET_GB=${BUDGET_GB:-10}
PPL_N=64; GEN=64; PF_TOKENS=2000
[ "$QUICK" = "1" ] && { PPL_N=40; GEN=32; PF_TOKENS=1000; }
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

step "perplexity, fixed defaults, CPU reference engine ($PPL_N tokens)"
limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n $PPL_N $EXTRA
cat "$M/ppl_cpu.txt" | tee -a "$LOG"; grep -iE "gate|n-gram|token|warn" "$M/ppl_cpu.txt.err" | head -8 | tee -a "$LOG"
./build/qe tokenize "$MODEL" --pieces - <"$M/ppl_text.txt" >"$M/ppl_tokens.txt" 2>&1
head -c 1500 "$M/ppl_tokens.txt" >>"$LOG"
step "perplexity, fixed defaults, Metal ($PPL_N tokens)"
limit 1800 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n $PPL_N $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
step "perplexity, each fix undone alone and all undone (round 7 reading), Metal ($PPL_N tokens)"
for v in "dn_gate silu" "eg_gate sigmoid" "eg_eos off" "ALL"; do
  name=$(echo "$v" | tr ' ' '_'); mp="$M/undo_$name.map"
  if [ "$v" = ALL ]; then printf 'opt dn_gate silu\nopt eg_gate sigmoid\nopt eg_eos off\n' >"$mp"; else echo "opt $v" >"$mp"; fi
  limit 1800 "$M/ppl_undo_$name.txt" ./build/qe ppl "$MODEL" --file "$M/ppl_text.txt" -n $PPL_N --map "$mp" $G
  echo "  undo $v: $(head -1 "$M/ppl_undo_$name.txt")" | tee -a "$LOG"
done

if [ "${SKIP_SEARCH:-0}" = 1 ]; then
  echo "# search skipped" >"$M/best.map"; BEST="$M/best.map"
else
  step "variant search at full depth on the CPU engine ($PPL_N tokens, keep only gains above 0.05)"
  python3 tools/variant_search.py "$MODEL" --out "$M/vs" -n $PPL_N --depths all --min-gain 0.05 --timeout 1200 -- $EXTRA 2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
  BEST="$M/vs/best.map"; [ -s "$BEST" ] || { echo "# no search result" >"$BEST"; }
fi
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
for n in ("ppl_cpu", "ppl_gpu", "ppl_undo_dn_gate_silu", "ppl_undo_eg_gate_sigmoid", "ppl_undo_eg_eos_off", "ppl_undo_ALL", "ppl_cpu_best", "ppl_gpu_best"):
    d = first_json(os.path.join(m, n + ".txt"))
    print("%-25s %s" % (n, "mean nll %.4f, ppl %.2f, top1 %.3f, %.0f s" % (d["mean_nll"], d["ppl"], d["top1"], d["seconds"]) if d else "no result"))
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
