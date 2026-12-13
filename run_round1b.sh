#!/bin/bash
# Round 1b: one command. Builds, tests, runs the CPU reference engine on the real model (first
# real forward pass), checks it against reference token ids, records a routing trace, replays it
# through the expert-cache simulator with this Mac's SSD numbers, and times the new GPU decode
# kernels. Packs everything into one tarball to send back.
#
#   ./run_round1b.sh /path/to/model.gguf [/path/to/another.gguf]
#
# Split models: pass the first file (...-00001-of-0000N.gguf); the others are found next to it.
# Optional environment:
#   REF_DIR=results/round1_.../ref  reference ids made in round 1 (found automatically if present)
#   REF_URL=http://127.0.0.1:8080   a running llama-server/MoEShift with the SAME model: makes REF_DIR
#   TRACE_TOKENS=1500               prompt length for the routing trace (longer = better cache data)
#   CACHE_GB=6                      expert cache of the CPU reference run
#   QUICK=1                         skip the reference check above 33 tokens and use a 600-token trace
# Output: results/round1b_<host>_<time>.tar.gz (send that file back). Takes about 20-60 minutes;
# most of it is the CPU reference engine, which is slow by design (it is the correctness oracle).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,18p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round1b_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
TRACE_TOKENS=${TRACE_TOKENS:-1500}
MAXLEN=300
[ "${QUICK:-0}" = "1" ] && { TRACE_TOKENS=600; MAXLEN=33; }
CACHE_GB=${CACHE_GB:-6}
THREADS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
run() { echo "+ $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; local rc=$?; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }
# run with a time limit (seconds) and peak memory: limit SECS outfile cmd...
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
limit() { local s=$1 o=$2; shift 2; echo "+ $* (limit ${s}s)" >>"$LOG"
  $TIMECMD perl -e 'alarm shift; exec @ARGV' "$s" "$@" >"$o" 2>"$o.err"; local rc=$?
  grep -E "maximum resident|real" "$o.err" | tail -2 >>"$LOG"; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null;
  clang --version | head -1; python3 --version; git log --oneline | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" >>"$LOG"

step "build"
run make -j8
step "unit tests (make check)"
run make check

step "GPU: decode-layer kernels (router, delta-net, attention at 15k) and GEMV formats"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|attention|delta-net|router" "$OUT/gpu_test.txt" | tee -a "$LOG" | head -20

# SSD numbers from round 1, if that run happened in this folder
SSD=$(ls -t results/round1_*/ssdbench.json 2>/dev/null | head -1)
[ -z "$SSD" ] && { step "SSD benchmark (no round 1 result found)"; SSD="$OUT/ssdbench.json"; run ./build/ssdbench "$1" --seconds 1.5 --json "$SSD"; }
cp "$SSD" "$OUT/ssdbench_used.json" 2>/dev/null

REF=${REF_DIR:-$(ls -td results/round1_*/ref 2>/dev/null | head -1)}
if [ -n "${REF_URL:-}" ]; then
  step "reference token ids from $REF_URL"
  REF="$OUT/ref"
  run python3 tests/make_reference.py --url "$REF_URL" --out "$REF" --lengths 1,2,7,33,257
fi

# prompt for the routing trace: this repo's own sources and docs (code plus English, like an agent prompt)
cat src/cpu_model.cpp HANDOFF.md src/expert_cache.cpp README* NOTES.md src/server_main.cpp 2>/dev/null | head -c 400000 >"$OUT/trace_prompt.txt"

i=0
for MODEL in "$@"; do
  i=$((i + 1))
  M="$OUT/model$i"
  mkdir -p "$M"
  echo "$MODEL" >"$M/path.txt"
  step "model $i: header dump and tensor mapping ($MODEL)"
  python3 tools/gguf_dump.py "$MODEL" --json "$M/dump.json" >"$M/dump.txt" 2>&1
  ./build/qe arch "$MODEL" >"$M/arch.txt" 2>&1
  ARC=$?
  cat "$M/arch.txt" | tail -25 >>"$LOG"
  EXTRA=""
  if [ $ARC = 2 ]; then
    echo "  some tensors are not in the mapping table yet (see model$i/arch.txt); running with --allow-unmapped to learn more" | tee -a "$LOG"
    EXTRA="--allow-unmapped"
  fi
  step "model $i: first forward pass on the CPU reference engine (short)"
  limit 1200 "$M/run_short.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n 16 --threads "$THREADS" \
    --expert-cache-gb "$CACHE_GB" --json "$M/run_short.json" $EXTRA
  tail -4 "$M/run_short.txt.err" | tee -a "$LOG"
  if [ -n "$REF" ] && [ -d "$REF" ] && [ $i = 1 ]; then
    step "model $i: greedy token ids vs reference ($REF, prompts up to $MAXLEN tokens)"
    limit 5400 "$M/check_ref.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REF" --max-len "$MAXLEN" --n 32 \
      --json "$M/check_ref.json" -- --threads "$THREADS" --expert-cache-gb "$CACHE_GB" $EXTRA
    cat "$M/check_ref.txt" | tee -a "$LOG"
  else
    echo "  no reference ids (set REF_URL or REF_DIR); skipped the token-id check" | tee -a "$LOG"
  fi
  step "model $i: routing trace over a ${TRACE_TOKENS}-token prompt"
  PROMPT=$(python3 - "$OUT/trace_prompt.txt" "$TRACE_TOKENS" <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
print(t[: int(sys.argv[2]) * 4])  # about 4 characters per token
PY
)
  limit 5400 "$M/run_trace.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 64 --threads "$THREADS" \
    --expert-cache-gb "$CACHE_GB" --trace "$M/trace.txt" --json "$M/run_trace.json" $EXTRA
  tail -4 "$M/run_trace.txt.err" | tee -a "$LOG"
  if [ -s "$M/trace.txt" ] && [ -s "$M/run_trace.json" ]; then
    step "model $i: expert cache simulation on the real trace (simulated, 9-10 GB RSS targets)"
    python3 tools/round1b_sim.py --dump "$M/dump.json" --run "$M/run_trace.json" --trace "$M/trace.txt" \
      --ssd "$SSD" --json "$M/sim.json" 2>&1 | tee "$M/sim.txt" | tee -a "$LOG"
    gzip -k "$M/trace.txt"
    rm -f "$M/trace.txt"
  fi
done

step "pack"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
