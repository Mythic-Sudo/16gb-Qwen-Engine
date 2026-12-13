#!/usr/bin/env bash
# Sensitivity sweep of the expert-cache simulator over assumed routing statistics. SIMULATED.
# usage: tools/sim_sweep.sh [out.jsonl] [extra cache_sim args, e.g. --ssd-gbps 2.5 --layer-ms 0.45]
set -euo pipefail
OUT=${1:-results/sim/sweep.jsonl}; shift || true
SIM=${SIM:-./build/cache_sim}
mkdir -p "$(dirname "$OUT")"
jobs=()
for q in iq4xs iq3xxs; do for b in 7.5 9 10.5; do for a in 0.6 0.8 1.0 1.2; do for r in 0.2 0.35 0.5; do
  for pf in "--no-prefetch" "--acc 0.9 --pf-max-queue 2" "--acc 0.7 --pf-max-queue 2"; do
    jobs+=("$SIM --json --tokens 800 --warm 300 --policy lru --parts 1 --quant $q --budget-gb $b --alpha $a --rho $r $pf $*")
  done; done; done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$(nproc 2>/dev/null || sysctl -n hw.ncpu)" -I{} sh -c '{}' > "$OUT"
echo "wrote $(wc -l < "$OUT") rows to $OUT"
