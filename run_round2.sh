#!/bin/bash
# Round 2: one command. Supersedes round 1b (runs everything it did) and adds the GPU (Metal) path:
#   - toy-model checks of the Metal forward pass against numpy and the CPU engine (make check)
#   - first real run on Metal, compared token by token with the CPU reference engine
#   - greedy token ids vs reference files on Metal (and short prompts on the CPU engine)
#   - decode speed at depths 0..15k (synthetic context: random KV, see USAGE) with peak RSS
#   - expert cache size sweep at 15k depth, routing trace + cache simulation, server TTFT smoke test
#
#   ./run_round2.sh /path/to/model.gguf [/path/to/another.gguf]
#
# Split models: pass the first file (...-00001-of-0000N.gguf). Optional environment:
#   REF_DIR=dir / REF_URL=http://127.0.0.1:8080   reference ids (same as round 1b)
#   QUICK=1        short version (about 15 minutes)
#   BUDGET_GB=10   peak RSS target used for the automatic expert cache size
# Output: results/round2_<host>_<time>.tar.gz (send that file back) and a summary table at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,17p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round2_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
QUICK=${QUICK:-0}
BUDGET_GB=${BUDGET_GB:-10}
MAXLEN=300; TRACE_TOKENS=1500; DEPTHS="0 1000 4000 8000 15000"; GEN=128
[ "$QUICK" = "1" ] && { MAXLEN=33; TRACE_TOKENS=600; DEPTHS="0 15000"; GEN=48; }
THREADS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)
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
run sh -c "make check >'$OUT/check.txt' 2>&1"
grep -E "metal|FAIL|SKIP" "$OUT/check.txt" | tee -a "$LOG" | head -20
step "GPU kernels"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
SSD=$(ls -t results/round1*/ssdbench.json results/round1*/ssdbench_used.json 2>/dev/null | head -1)
[ -z "$SSD" ] && { step "SSD benchmark"; SSD="$OUT/ssdbench.json"; run ./build/ssdbench "$1" --seconds 1.5 --json "$SSD"; }
cp "$SSD" "$OUT/ssdbench_used.json" 2>/dev/null
REF=${REF_DIR:-$(ls -td results/round1*/ref 2>/dev/null | head -1)}
if [ -n "${REF_URL:-}" ]; then
  step "reference token ids from $REF_URL"; REF="$OUT/ref"
  run python3 tests/make_reference.py --url "$REF_URL" --out "$REF" --lengths 1,2,7,33,257
fi
cat src/cpu_model.cpp src/gpu_model.cpp HANDOFF.md NOTES.md src/server_main.cpp 2>/dev/null | head -c 400000 >"$OUT/trace_prompt.txt"
PROMPT_SHORT="The capital of France is"

i=0
for MODEL in "$@"; do
  i=$((i + 1)); M="$OUT/model$i"; mkdir -p "$M"; echo "$MODEL" >"$M/path.txt"
  step "model $i: header dump and tensor mapping ($MODEL)"
  python3 tools/gguf_dump.py "$MODEL" --json "$M/dump.json" >"$M/dump.txt" 2>&1
  ./build/qe arch "$MODEL" >"$M/arch.txt" 2>&1; ARC=$?
  tail -25 "$M/arch.txt" >>"$LOG"
  EXTRA=""; [ $ARC = 2 ] && { echo "  unmapped tensors; running with --allow-unmapped" | tee -a "$LOG"; EXTRA="--allow-unmapped"; }
  G="--gpu --mem-budget-gb $BUDGET_GB $EXTRA"

  step "model $i: first Metal run and the same prompt on the CPU reference engine"
  limit 900 "$M/metal_short.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n 16 $G --json "$M/metal_short.json"
  tail -3 "$M/metal_short.txt.err" | tee -a "$LOG"
  limit 1800 "$M/cpu_short.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n 16 --threads "$THREADS" --expert-cache-gb 6 $EXTRA --json "$M/cpu_short.json"
  python3 - "$M/metal_short.json" "$M/cpu_short.json" <<'PY' | tee -a "$LOG" | tee "$M/metal_vs_cpu.txt"
import json, sys
try:
    a, b = (json.load(open(p))["output"] for p in sys.argv[1:3])
except Exception as e:
    print("metal vs cpu: missing output (%s)" % e); sys.exit()
n = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
print("metal vs cpu: %s (metal %s, cpu %s)" % ("same %d ids" % min(len(a), len(b)) if n is None else "first difference at %d" % n, a, b))
PY
  if [ -n "$REF" ] && [ -d "$REF" ] && [ $i = 1 ]; then
    step "model $i: greedy ids vs reference on Metal (prompts up to $MAXLEN tokens)"
    limit 3600 "$M/check_ref_metal.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len "$MAXLEN" --n 32 \
      --json "$M/check_ref_metal.json" -- $G
    tee -a "$LOG" <"$M/check_ref_metal.txt"
    step "model $i: greedy ids vs reference on the CPU engine (short prompts)"
    limit 3600 "$M/check_ref_cpu.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len 33 --n 32 \
      --json "$M/check_ref_cpu.json" -- --threads "$THREADS" --expert-cache-gb 6 $EXTRA
    tee -a "$LOG" <"$M/check_ref_cpu.txt"
  else
    echo "  no reference ids (set REF_URL or REF_DIR); skipped the token-id check" | tee -a "$LOG"
  fi

  step "model $i: decode speed at depths $DEPTHS (synthetic context, automatic cache)"
  for D in $DEPTHS; do
    limit 1200 "$M/decode_$D.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n $GEN $G --fake-past $D --json "$M/decode_$D.json"
    grep -E "memory plan|prefill" "$M/decode_$D.txt.err" | tail -1 | tee -a "$LOG"
  done
  step "model $i: real 2000-token prompt (token-by-token prefill on Metal), then decode"
  P2=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:8000])" "$OUT/trace_prompt.txt")
  limit 1800 "$M/real_2k.txt" ./build/qe run "$MODEL" -p "$P2" -n $GEN $G --json "$M/real_2k.json"
  grep prefill "$M/real_2k.txt.err" | tee -a "$LOG"
  step "model $i: expert cache size sweep at depth 15000"
  for C in 3 5 7; do
    limit 1200 "$M/cache_$C.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n $GEN --gpu --expert-cache-gb $C $EXTRA --fake-past 15000 --json "$M/cache_$C.json"
    grep prefill "$M/cache_$C.txt.err" | tee -a "$LOG"
  done
  step "model $i: routing trace over a ${TRACE_TOKENS}-token prompt (Metal)"
  PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/trace_prompt.txt" "$TRACE_TOKENS")
  limit 3600 "$M/run_trace.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 64 $G --trace "$M/trace.txt" --json "$M/run_trace.json"
  if [ -s "$M/trace.txt" ] && [ -s "$M/run_trace.json" ]; then
    python3 tools/round1b_sim.py --dump "$M/dump.json" --run "$M/run_trace.json" --trace "$M/trace.txt" \
      --ssd "$SSD" --json "$M/sim.json" >"$M/sim.txt" 2>&1
    tail -12 "$M/sim.txt" | tee -a "$LOG"
    gzip -f "$M/trace.txt"
  fi
  if [ $i = 1 ]; then
    step "model $i: server on Metal, 2000-token prompt, TTFT and decode through the API"
    limit 1800 "$M/bench_server.txt" env QE_MODEL="$MODEL" SERVER_ARGS="--mem-budget-gb $BUDGET_GB $EXTRA" PROMPT_TOKENS=2000 GEN=64 RUNS=2 \
      OUT="$M/bench_server.json" ./bench.sh
    tail -5 "$M/bench_server.txt" | tee -a "$LOG"
  fi
done

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import glob, json, os, sys
out = sys.argv[1]
def rss(p):
    try:
        for ln in open(p + ".err", errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
    return None
rows = []
for mdir in sorted(glob.glob(os.path.join(out, "model*"))):
    for f in sorted(glob.glob(os.path.join(mdir, "*.json"))):
        name = os.path.basename(f)[:-5]
        if name in ("dump", "sim") or name.startswith("check_ref") or name == "bench_server": continue
        try: d = json.load(open(f))
        except Exception: continue
        rows.append((os.path.basename(mdir), name, d.get("backend", "")[:10], d.get("fake_past", 0), d.get("prefill_tps", 0),
                     d.get("decode_tps", 0), d.get("syncs_per_token", 0), rss(f[:-5] + ".txt")))
print("%-7s %-13s %-10s %6s %9s %9s %6s %8s" % ("model", "run", "backend", "depth", "prefill", "decode", "syncs", "peakRSS"))
for r in rows:
    print("%-7s %-13s %-10s %6s %9.2f %9.2f %6.1f %8s" % (r[:7] + ("%.2f GB" % r[7] if r[7] else "-",)))
for f in sorted(glob.glob(os.path.join(out, "model*", "check_ref_*.txt"))):
    print(os.path.relpath(f, out) + ": " + (open(f, errors="replace").read().strip().splitlines() or ["(empty)"])[-1])
for f in sorted(glob.glob(os.path.join(out, "model*", "metal_vs_cpu.txt"))):
    print(os.path.relpath(f, out) + ": " + open(f, errors="replace").read().strip()[:200])
PY
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
