#!/bin/bash
# Round 45: one command. Round 44 is measured by its own run; nothing unmeasured is carried.
# Reading of rounds 41 to 43: after a real prompt, decode has 25 to 47 expert misses per token
#   (14.3 t/s after a real 60k prompt), while real text on a fake 64k cache settles near 4: a real
#   context spreads the routing. The SSD gives about 3 GB/s (round 25), so the misses and the wasted
#   guessed reads (about 14 of 31 per token after the real prompt) share it.
# New in round 45:
#   Tests run on a real 16k prompt, then 512 tokens of real text fed in order (--force-file), so
#   every variant decodes the same tokens over a real context; a 16k prompt costs about 30 s against
#   about 150 s for 60k (estimates).
#   --prefetch-p P: skip a guess whose softmax share of the guessed router logits is below P.
#   Variants: 4 and 6 guesses, P 0.05 and 0.15, no guesses, 7.0 GB cache.
#   --cache-classes 3 is now the default (round 44: same ids and nll, 64k real text 24.7 vs 23.8 t/s,
#   after a real 60k prompt 16.7 vs 14.3). The short-decode check repeats 1 vs 3 classes (round 44
#   showed 24.8 vs 22.4 there, likely run order).
#   One-draft speculative decoding at 64k with drafts from a list that is right about 100, 60 or 45%
#   of the time (--draft-oracle-file, --oracle-acc): what a draft source such as the model's own MTP
#   block would gain before its own cost.
#   Cache policy simulation (tools/cache_sim) on the 16k run's recorded routing.
#
#   ./run_round45.sh /path/to/model-00001-of-00002.gguf
#
# About 10 minutes, an estimate.
# Output: results/round45_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round45_${HOST}_${TS}"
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
step "GPU kernels (correctness only)"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -10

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


EC65="--no-page-cache --expert-cache-gb 6.5"
BASE="$EC65"; BASE7="--no-page-cache --expert-cache-gb 7.0"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); f = ids[20000:20512]; open(sys.argv[2], 'w').write(','.join(map(str, f))); print('  forced real text: %d tokens' % len(f))" "$OUT/long_ids_all.txt" "$OUT/force.txt" | tee -a "$LOG"

python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[:16000]))); print('  16k prompt: %d tokens' % min(len(ids), 16000))" "$OUT/long_ids_all.txt" "$OUT/ids16k.txt" | tee -a "$LOG"

step "short decode: same ids with unsure guesses skipped"
dec decode_0 600 $GEN "$P0" $BASE
dec decode_0_pp 600 $GEN "$P0" $BASE --prefetch-p 0.15; same decode_0 decode_0_pp "short decode, --prefetch-p 0.15 vs off"
dec decode_0_cc1 600 $GEN "$P0" $BASE --cache-classes 1; same decode_0 decode_0_cc1 "short decode, 1 cache class vs 3"

step "real 16k prompt, then 512 tokens of real text fed in order"
r16() { local n=$1; shift
  limit 1200 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 512 --spec 0 $G --force-file "$OUT/force.txt" "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time|recall" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
r16 r16_base $BASE
r16 r16_pk4 $BASE --prefetch-k 4; idcmp r16_base r16_pk4 "16k real, 4 guesses vs 8"
r16 r16_pk6 $BASE --prefetch-k 6; idcmp r16_base r16_pk6 "16k real, 6 guesses vs 8"
r16 r16_pp05 $BASE --prefetch-p 0.05; idcmp r16_base r16_pp05 "16k real, guesses under 0.05 skipped vs all"
r16 r16_pp15 $BASE --prefetch-p 0.15; idcmp r16_base r16_pp15 "16k real, guesses under 0.15 skipped vs all"
r16 r16_nopf $BASE --no-prefetch --trace "$M/trace_r16.txt"; idcmp r16_base r16_nopf "16k real, no guesses vs 8"
r16 r16_ec7 $BASE7; idcmp r16_base r16_ec7 "16k real, 7.0 vs 6.5 GB cache"

step "one-draft speculative decoding at 64k depth, drafts from a list (how fast a draft source would be)"
dec o64_base 900 256 "$P0" --fake-past 64000 $BASE
python3 -c "import json, sys; d = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, d['prompt'] + d['output'])))" "$M/o64_base.json" "$OUT/oracle.txt" 2>>"$LOG"
for a in 1 0.6 0.45; do
  limit 900 "$M/o64_acc$a.txt" ./build/qe run "$MODEL" -p "$P0" -n 256 --spec 1 $G --fake-past 64000 $BASE --draft-oracle-file "$OUT/oracle.txt" --oracle-acc $a --json "$M/o64_acc$a.json"
  grep -E "^decode time|^speculative" "$M/o64_acc$a.txt.err" | tail -2 | tee -a "$LOG"
  idcmp o64_base o64_acc$a "64k, one draft at about $a right vs no drafts"
done

step "cache policy simulation on the recorded routing (simulated numbers, SSD 3 GB/s model)"
make -s build/cache_sim >>"$LOG" 2>&1
if [ -x build/cache_sim ] && [ -s "$M/trace_r16.txt" ]; then
  for gb in 6.5 7.3; do ./build/cache_sim --trace "$M/trace_r16.txt" --expert-mb 1.2 --budget-gb $gb --acc 0.45 --sweep; done >"$OUT/sim.txt" 2>&1
  cat "$OUT/sim.txt" >>"$LOG"
fi
vm_stat >"$OUT/vm_stat_end.txt" 2>&1

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def rss(p):
    try:
        for ln in open(p + ".err", errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
def io(n):
    d = jget(n)
    return "%.1f t/s (%.1f ms: busy %.1f, reads %.1f, host %.1f)" % (d.get("decode_tps", 0), d.get("decode_ms_per_token", 0), d.get("device_busy_ms_per_token", 0),
           d.get("expert_io_ms_per_token", 0), d.get("host_ms_per_token", 0)) if d else "no result"
def wins(n):
    d = jget(n) or {}; w = d.get("windows", [])
    if not w: return "no windows"
    sel = w if len(w) <= 6 else [w[0], w[1], w[2], w[len(w) // 2], w[-2], w[-1]]
    return " ".join("%.0f/%.0f/%.0f/%.1f/%.1f" % tuple((x + [0] * 5)[:5]) for x in sel)
def guess(n):
    d = jget(n) or {}
    return "recall %.3f (k+4 %.3f), two-ahead %.3f, guessed reads %d used %d" % (d.get("pred_recall_k", 0), d.get("pred_recall_k4", 0),
           d.get("pred2_recall", 0), d.get("guess_reads", 0), d.get("guess_used", 0)) if d else "no result"
def ecache(n):
    try: return "; ".join(l.strip() for l in open(os.path.join(m, n + ".txt.err"), errors="replace") if l.startswith("expert cache:"))[:300]
    except OSError: return "?"
def guess2(n):
    d = jget(n) or {}
    return "recall %.3f (k+4 %.3f), guessed reads %d used %d skipped %d" % (d.get("pred_recall_k", 0), d.get("pred_recall_k4", 0),
           d.get("guess_reads", 0), d.get("guess_used", 0), d.get("guess_skipped", 0)) if d else "no result"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
names = ("r16_base", "r16_pk4", "r16_pk6", "r16_pp05", "r16_pp15", "r16_nopf", "r16_ec7")
best = max(((jget(n) or {}).get("decode_tps", 0), n) for n in names)
print("TARGETS (at 64k context; this round measures at 16k, 64k numbers are in rounds 43 and 44)")
print("  decode over 30 t/s: after a real 16k prompt, real text best %.1f t/s (%s)" % best)
print("  prompt 16k: %.0f t/s" % (jget("r16_base") or {}).get("prefill_tps", 0))
print("  peak RSS: worst %.2f GB" % (max(rs) if rs else 0))
print("round 45: real 16k prompt, then 512 tokens of real text fed in order (windows of 32: ms/busy/reads/misses/guess hits per token)")
for n, lab in zip(names, ("6.5 GB, 8 guesses", "4 guesses", "6 guesses", "skip guesses under 0.05", "skip guesses under 0.15",
                          "no guesses", "7.0 GB")):
    pk = rss(os.path.join(m, n + ".txt"))
    print("  %-30s %s, peak %s" % (lab, io(n), "%.2f GB" % pk if pk else "?"))
    print("    windows %s" % wins(n))
    print("    %s" % guess2(n))
print("short decode (3 classes, now default): %s; skip under 0.15: %s; 1 class: %s" % (io("decode_0"), io("decode_0_pp"), io("decode_0_cc1")))
def spec(n):
    d = jget(n) or {}
    return "%s; passes %d, drafts right %d of %d, re-runs %d" % (io(n), d.get("spec_passes", 0), d.get("spec_accepted", 0), d.get("spec_drafted", 0), d.get("spec_reruns", 0)) if d else "no result"
print("one draft per pass at 64k depth (drafts from a list; a draft model would add its own cost):")
for n, lab in (("o64_base", "no drafts"), ("o64_acc1", "all right"), ("o64_acc0.6", "about 60% right"), ("o64_acc0.45", "about 45% right")):
    print("  %-16s %s" % (lab, spec(n) if n != "o64_base" else io(n)))
print("cache policy simulation on the 16k run's routing (SIMULATED; hit rates are the useful part):")
try:
    import re
    for l in open(os.path.join(out, "sim.txt")):
        f = l.split()
        if len(f) < 14 or "|" not in f: continue
        h = re.search(r"hit\s+([0-9.]+)%", l); mb = re.search(r"([0-9.]+) MB/tok", l)
        print("  %-5s %-8s %s %s  hit %s%%  %s MB/tok" % (f[0], f[1], f[2], f[4], h.group(1) if h else "?", mb.group(1) if mb else "?"))
except OSError: print("  no simulation")
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
