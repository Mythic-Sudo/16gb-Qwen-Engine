#!/bin/bash
# Round 1: one command that builds, tests, dumps the model header(s), measures the Mac, and packs
# everything into one tarball to send back.
#
#   ./run_round1.sh /path/to/model-00001-of-00002.gguf [/path/to/another.gguf ...]
#
# Pass the IQ3_XXS file, an IQ4_XS file, or both (each is dumped and benchmarked separately).
# Optional environment:
#   REF_URL=http://127.0.0.1:8080   a running llama-server or MoEShift with the SAME model; reference
#                                   token ids are collected from it (black box, HTTP only), and it
#                                   is benchmarked with the same client as this engine (REF_PID=its pid
#                                   adds its peak RSS)
#   QUICK=1                         shorter disk benchmarks (about 5 minutes instead of 15)
# Output: results/round1_<host>_<time>/ and results/round1_<host>_<time>.tar.gz (send the .tar.gz back).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,13p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round1_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
SECS=4; [ "${QUICK:-0}" = "1" ] && SECS=1.5
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
run() { echo "+ $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; local rc=$?; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null;
  xcrun --show-sdk-version 2>/dev/null; clang --version | head -1; python3 --version; git log --oneline | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" | tee -a "$LOG" >/dev/null
df -h . >>"$OUT/system.txt" 2>&1
vm_stat >>"$OUT/system.txt" 2>&1

step "build"
run make -j8
step "unit tests (make check)"
run make check

step "hardware: CPU memory bandwidth"
run ./build/cpubw --json "$OUT/cpubw.json"
step "hardware: Metal device facts, GPU bandwidth, dispatch and sync latency"
run ./build/metalbench --json "$OUT/metalbench.json"

i=0
for MODEL in "$@"; do
  i=$((i + 1))
  M="$OUT/model$i"
  mkdir -p "$M"
  echo "$MODEL" >"$M/path.txt"
  ls -l "$MODEL" "${MODEL%00001-of-00002.gguf}"* >>"$M/path.txt" 2>&1
  step "model $i: header dump ($MODEL)"
  run python3 tools/gguf_dump.py "$MODEL" --json "$M/dump.json"
  python3 tools/gguf_dump.py "$MODEL" >"$M/dump.txt" 2>&1
  ./build/qe info "$MODEL" --all-kv >"$M/info.txt" 2>&1
  ./build/qe tensors "$MODEL" >"$M/tensors.tsv" 2>&1
  ./build/qe plan "$MODEL" >"$M/plan.txt" 2>&1
  step "model $i: dequantize sample rows of every tensor"
  run sh -c "./build/qe check-tensors '$MODEL' >'$M/check_tensors.txt' 2>&1"
  step "model $i: tokenizer on sample text"
  printf '<|im_start|>user\nHello, world! Привіт 你好 café 12345\n<|im_end|>\n' | ./build/qe tokenize "$MODEL" - >"$M/tokenize_sample.txt" 2>&1
  step "model $i: GPU kernels on the model's own tensors"
  run sh -c "./build/qe-gpu test '$MODEL' --json '$M/gpu_test.json' >'$M/gpu_test.txt' 2>&1"
  if [ "$i" = "1" ]; then
    step "hardware: SSD on the model file (seq, random, with and without cache)"
    run ./build/ssdbench "$MODEL" --seconds "$SECS" --json "$OUT/ssdbench.json"
  fi
  step "model $i: expert reads from SSD (cache off, then cache on)"
  run ./build/qe expert-bench "$MODEL" --tokens 48 --json "$M/expert_bench_nocache.json"
  run ./build/qe expert-bench "$MODEL" --tokens 48 --cache --json "$M/expert_bench_cache.json"
  step "model $i: limits from the dump and the measured hardware"
  python3 tools/limits.py --dump "$M/dump.json" --hw "$OUT" --json "$M/limits.json" >/dev/null 2>>"$LOG"
  python3 tools/limits.py --dump "$M/dump.json" --hw "$OUT" --md >"$M/limits.md" 2>>"$LOG"
  python3 tools/limits.py --dump "$M/dump.json" --hw "$OUT" --quant IQ4_XS --md >"$M/limits_iq4xs.md" 2>>"$LOG"
done

if [ -n "${REF_URL:-}" ]; then
  step "reference token ids from $REF_URL"
  run python3 tests/make_reference.py --url "$REF_URL" --out "$OUT/ref"
  run python3 tests/check_ref_tokenize.py "$1" "$OUT/ref/tokenize.json"
  step "baseline: the reference server benchmarked with this repo's client (15k prompt)"
  run env URL="$REF_URL" PID="${REF_PID:-}" RUNS=1 OUT="$OUT/bench_reference.json" ./bench.sh
fi

step "pack"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
