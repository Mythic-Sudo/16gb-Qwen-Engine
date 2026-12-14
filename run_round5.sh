#!/bin/bash
# Round 5: one command. Supersedes rounds 3 and 4 (runs everything they did) and measures the new
# prompt-processing kernels (on by default):
#   - NEW: cold prefill of the ~15k-token prompt with the round 5 kernels, then with each one off
#     (--no-tile-gemm, --no-seq-kernels, both off = round 4), generated ids compared
# From round 4 (speculative decoding, on by default, --spec 0 turns it off):
#   - decode with --spec 0 / 4 / 8 on a "rewrite this file" prompt (short, and after ~15k
#     tokens of context), generated ids compared between on and off; reference ids also with --spec 0
# From round 3:
#   - toy-model checks of the Metal forward pass against numpy and the CPU engine (make check)
#   - first real run on Metal, compared token by token with the CPU reference engine
#   - greedy token ids vs reference files on Metal (and short prompts on the CPU engine)
#   - plain decode speed at depths 0..15k (synthetic context: random KV, see USAGE) with peak RSS
#   - cold prefill of a real ~15k-token prompt at chunk sizes 512..4096, and the old
#     token-by-token prefill on 2k tokens for comparison
#   - expert cache size sweep at 15k depth, routing trace + cache simulation,
#     server cold and warm TTFT on a ~15k-token prompt
#
#   ./run_round5.sh /path/to/model.gguf [/path/to/another.gguf]
#
# Split models: pass the first file (...-00001-of-0000N.gguf). Optional environment:
#   REF_DIR=dir / REF_URL=http://127.0.0.1:8080   reference ids (same as round 1b)
#   QUICK=1        short version (about 15 minutes)
#   BUDGET_GB=10   peak RSS target used for the automatic expert cache size
# Output: results/round5_<host>_<time>.tar.gz (send that file back) and a summary table at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,25p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round5_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
QUICK=${QUICK:-0}
BUDGET_GB=${BUDGET_GB:-10}
MAXLEN=300; TRACE_TOKENS=1500; DEPTHS="0 1000 4000 8000 15000"; GEN=128; PF_TOKENS=15000; CHUNKS="512 1024 2048 4096"; SRV_TOKENS=15000; SPEC_CTX=15000; SPECS="0 4 8"
[ "$QUICK" = "1" ] && { MAXLEN=33; TRACE_TOKENS=600; DEPTHS="0 15000"; GEN=48; PF_TOKENS=4000; CHUNKS="1024 4096"; SRV_TOKENS=4000; SPEC_CTX=4000; SPECS="0 4"; }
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
    step "model $i: greedy ids vs reference on Metal with --spec 0 (short prompts)"
    limit 1800 "$M/check_ref_metal_nospec.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len 33 --n 32 \
      --json "$M/check_ref_metal_nospec.json" -- $G --spec 0
    tee -a "$LOG" <"$M/check_ref_metal_nospec.txt"
    step "model $i: greedy ids vs reference on the CPU engine (short prompts)"
    limit 3600 "$M/check_ref_cpu.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len 33 --n 32 \
      --json "$M/check_ref_cpu.json" -- --threads "$THREADS" --expert-cache-gb 6 $EXTRA
    tee -a "$LOG" <"$M/check_ref_cpu.txt"
  else
    echo "  no reference ids (set REF_URL or REF_DIR); skipped the token-id check" | tee -a "$LOG"
  fi

  step "model $i: plain decode speed (--spec 0) at depths $DEPTHS (synthetic context, automatic cache)"
  for D in $DEPTHS; do
    limit 1200 "$M/decode_$D.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n $GEN $G --spec 0 --fake-past $D --json "$M/decode_$D.json"
    grep -E "memory plan|prefill" "$M/decode_$D.txt.err" | tail -1 | tee -a "$LOG"
  done
  step "model $i: real 2000-token prompt, old token-by-token prefill (--prefill-chunk 0), then decode"
  P2=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:8000])" "$OUT/trace_prompt.txt")
  limit 1800 "$M/real_2k_tbt.txt" ./build/qe run "$MODEL" -p "$P2" -n $GEN $G --prefill-chunk 0 --json "$M/real_2k_tbt.json"
  grep prefill "$M/real_2k_tbt.txt.err" | tee -a "$LOG"
  step "model $i: same 2000-token prompt, layer-major prefill (chunk 1024)"
  limit 1800 "$M/real_2k.txt" ./build/qe run "$MODEL" -p "$P2" -n $GEN $G --json "$M/real_2k.json"
  grep prefill "$M/real_2k.txt.err" | tee -a "$LOG"
  python3 - "$M/real_2k_tbt.json" "$M/real_2k.json" <<'PY' | tee -a "$LOG" | tee "$M/prefill_same_ids.txt"
import json, sys
try:
    a, b = (json.load(open(p))["output"] for p in sys.argv[1:3])
except Exception as e:
    print("token-by-token vs layer-major: missing output (%s)" % e); sys.exit()
n = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
print("token-by-token vs layer-major prefill: %s" % ("same %d generated ids" % min(len(a), len(b)) if n is None else "first difference at %d" % n))
PY
  step "model $i: cold prefill of a real ${PF_TOKENS}-token prompt, chunk sizes $CHUNKS"
  PF=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/trace_prompt.txt" "$PF_TOKENS")
  for C in $CHUNKS; do
    limit 2400 "$M/prefill_c$C.txt" ./build/qe run "$MODEL" -p "$PF" -n 32 $G --prefill-chunk $C --json "$M/prefill_c$C.json"
    grep -E "memory plan|prefill" "$M/prefill_c$C.txt.err" | tail -2 | tee -a "$LOG"
  done
  step "model $i: round 5 prompt kernels on and off, cold prefill of the ${PF_TOKENS}-token prompt (chunk 1024)"
  for V in "r5:" "notile:--no-tile-gemm" "noseq:--no-seq-kernels" "r4:--no-tile-gemm --no-seq-kernels"; do
    N=${V%%:*}; F=${V#*:}
    limit 2400 "$M/pf5_$N.txt" ./build/qe run "$MODEL" -p "$PF" -n 32 $G --spec 0 $F --json "$M/pf5_$N.json"
    echo "  $N ($F): $(grep -E '^prefill' "$M/pf5_$N.txt.err" | tail -1)" | tee -a "$LOG"
  done
  grep -h "tiled prefill GEMM\|chunk kernels" "$M"/pf5_r5.txt.err | sort -u | tee -a "$LOG"
  python3 - "$M" <<'PY' | tee -a "$LOG" | tee "$M/pf5_summary.txt"
import json, os, sys
m = sys.argv[1]
runs = {}
for n in ("r5", "notile", "noseq", "r4"):
    try: runs[n] = json.load(open(os.path.join(m, "pf5_%s.json" % n)))
    except Exception: pass
base = runs.get("r4")
for n, d in runs.items():
    same = ""
    if base and n != "r4":
        a, b = d.get("output", []), base.get("output", [])
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        same = ", ids vs round 4 path: " + ("same %d" % min(len(a), len(b)) if k is None else "first difference at %d" % k)
    print("prefill %-7s %8.1f t/s%s" % (n, d.get("prefill_tps", 0), same))
PY
  step "model $i: speculative decoding on and off (--spec $SPECS), rewrite-a-file prompt, short and after ${SPEC_CTX} tokens"
  python3 - "$OUT/trace_prompt.txt" "$SPEC_CTX" "$M" <<'PY'
import sys
src = open(sys.argv[1], errors="replace").read()
code = open("src/expert_cache.h", errors="replace").read()
ask = ("<|im_start|>user\nRewrite this C++ header exactly as it is, but rename the class ExpertCache to SlotCache. "
       "Output only the code.\n\n" + code + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
open(sys.argv[3] + "/spec_prompt_short.txt", "w").write(ask)
ctx = src[: int(sys.argv[2]) * 4]
open(sys.argv[3] + "/spec_prompt_long.txt", "w").write("<|im_start|>system\nContext:\n" + ctx + "<|im_end|>\n" + ask)
PY
  for P in short long; do
    for K in $SPECS; do
      limit 2400 "$M/spec_${P}_$K.txt" ./build/qe run "$MODEL" -p "$(cat "$M/spec_prompt_$P.txt")" -n $GEN $G --spec $K --json "$M/spec_${P}_$K.json"
      grep -E "prefill|speculative" "$M/spec_${P}_$K.txt.err" | tee -a "$LOG"
    done
  done
  python3 - "$M" $SPECS <<'PY' | tee -a "$LOG" | tee "$M/spec_summary.txt"
import json, sys
m, ks = sys.argv[1], sys.argv[2:]
for p in ("short", "long"):
    try:
        runs = {k: json.load(open("%s/spec_%s_%s.json" % (m, p, k))) for k in ks}
    except Exception as e:
        print("spec %s: missing output (%s)" % (p, e)); continue
    base = runs[ks[0]]["output"]
    for k in ks:
        r = runs[k]
        o = r["output"]
        n = next((i for i in range(min(len(o), len(base))) if o[i] != base[i]), None)
        same = "same ids as --spec %s" % ks[0] if n is None and len(o) == len(base) else "ids differ at %s" % n
        print("spec %-5s --spec %s: decode %.2f t/s, %s of %s drafts accepted in %s passes, %s" % (p, k, r.get("decode_tps", 0),
              r.get("spec_accepted", 0), r.get("spec_drafted", 0), r.get("spec_passes", 0), same))
PY
  step "model $i: expert cache size sweep at depth 15000"
  for C in 3 5 7; do
    limit 1200 "$M/cache_$C.txt" ./build/qe run "$MODEL" -p "$PROMPT_SHORT" -n $GEN --gpu --expert-cache-gb $C $EXTRA --spec 0 --fake-past 15000 --json "$M/cache_$C.json"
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
    step "model $i: server on Metal, ${SRV_TOKENS}-token prompt, cold and warm TTFT and decode through the API"
    limit 3600 "$M/bench_server.txt" env QE_MODEL="$MODEL" SERVER_ARGS="--mem-budget-gb $BUDGET_GB $EXTRA" PROMPT_TOKENS=$SRV_TOKENS GEN=64 RUNS=2 \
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
for f in sorted(glob.glob(os.path.join(out, "model*", "pf5_summary.txt"))) + sorted(glob.glob(os.path.join(out, "model*", "spec_summary.txt"))):
    print(open(f, errors="replace").read().strip())
for f in sorted(glob.glob(os.path.join(out, "model*", "metal_vs_cpu.txt"))):
    print(os.path.relpath(f, out) + ": " + open(f, errors="replace").read().strip()[:200])
PY
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
