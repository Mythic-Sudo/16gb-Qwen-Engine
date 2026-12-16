#!/bin/bash
# Round 43: one command. Round 42 is measured by its own run; nothing unmeasured is carried.
# Round 41 on the Mac: decode after a real 60k prompt ran 13.6 t/s against 24.1 on the fake 64k cache.
#   Its 32-token windows showed 24 to 47 expert misses per token against about 4 on the fake cache;
#   machine paging during decode was small. The fake cache's greedy text repeats itself and uses few
#   experts, so it hides the cost of real text.
# New in round 43:
#   --force-file: decode feeds real text (the repo's sources) token by token at 64k fake depth, so
#   expert misses look like a real reply. 512 tokens each, in windows of 32.
#   Guess counters always on: next-layer recall, two-ahead recall, guessed reads issued and used.
#   --prefetch2 N: also guess N experts of the MoE layer after next (more time for the read).
#   Variants on real text: guess queue 6, 12 guesses, two-ahead guesses, cache 7.0 and 7.5 GB,
#   OS file cache on. One real 60k prompt then 512 tokens, to check the forced runs against it, then agent turns of
#   +300 and +2000 (round 41's +300 turn took 5.79 s against 3.02 in round 40).
#
#   ./run_round43.sh /path/to/model-00001-of-00002.gguf
#
# About 12 minutes, an estimate. SKIP64=1 skips the real 60k prompt.
# Output: results/round43_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round43_${HOST}_${TS}"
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
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); f = ids[20000:20512]; open(sys.argv[2], 'w').write(','.join(map(str, f))); print('  forced real text: %d tokens' % len(f))" "$OUT/long_ids_all.txt" "$OUT/force.txt" | tee -a "$LOG"

step "short decode and ppl: guess counters on, same ids"
dec decode_0 600 $GEN "$P0"
dec decode_0_p2 600 $GEN "$P0" --prefetch2 8; same decode_0 decode_0_p2 "short decode, --prefetch2 8 vs default"
limit 900 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
cat "$M/ppl.txt" | tee -a "$LOG"

step "64k depth (fake cache), 512 tokens of real text fed in order: expert misses of a real reply"
f64() { local n=$1; shift
  limit 1200 "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n 512 --spec 0 $G --fake-past 64000 --force-file "$OUT/force.txt" "$@" --json "$M/$n.json"
  grep -E "^decode time|recall" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
f64 f64_base $EC65
f64 f64_pq6 $EC65 --prefetch-queue 6; idcmp f64_base f64_pq6 "64k real text, guess queue 6 vs 2"
f64 f64_pk12 $EC65 --prefetch-k 12 --prefetch-queue 6; idcmp f64_base f64_pk12 "64k real text, 12 guesses vs 8"
f64 f64_p2 $EC65 --prefetch2 8 --prefetch-queue 6; idcmp f64_base f64_p2 "64k real text, two-ahead guesses vs off"
f64 f64_ec7 --no-page-cache --expert-cache-gb 7.0; idcmp f64_base f64_ec7 "64k real text, 7.0 vs 6.5 GB cache"
f64 f64_ec75 --no-page-cache --expert-cache-gb 7.5; idcmp f64_base f64_ec75 "64k real text, 7.5 vs 6.5 GB cache"
f64 f64_pc --expert-cache-gb 6.5; idcmp f64_base f64_pc "64k real text, OS file cache on vs off"
f64 f64_fake0 $EC65 --force-file /dev/null
dec decode_64k 1200 256 "$P0" --fake-past 64000 $EC65

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 60k prompt, then 512 tokens (as in round 41, longer reply)"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  limit 3000 "$M/prefill_64k.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 512 --spec 0 $G $EC65 --follow-new 300,2000 --json "$M/prefill_64k.json" --live "$LIVE" --live-title prefill_64k
  grep -E "^prefill|^decode time|^decode windows|recall|^follow-up turn" "$M/prefill_64k.txt.err" | tail -10 | tee -a "$LOG"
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
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
best = max(((jget(n) or {}).get("decode_tps", 0), n) for n in ("f64_base", "f64_pq6", "f64_pk12", "f64_p2", "f64_ec7", "f64_ec75", "f64_pc"))
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s: real text (forced) best %.1f t/s (%s); after a real 60k prompt %.1f t/s; fake greedy %.1f t/s" % (
      best[0], best[1], (jget("prefill_64k") or {}).get("decode_tps", 0), (jget("decode_64k") or {}).get("decode_tps", 0)))
print("  prompt at 64k: %.0f t/s" % (jget("prefill_64k") or {}).get("prefill_tps", 0))
print("  agent turn first token (bar: MoEShift about 3 s; round 40: 3.02 / 7.87 s, round 41: 5.79 / 7.67 s): %s" % ("; ".join(
      "+%d new: %.2f s, then %.1f t/s" % (f["new"], f["ttft_s"], f["decode_tps"]) for f in (jget("prefill_64k") or {}).get("follow", [])) or "no result"))
print("  peak RSS: worst %.2f GB" % (max(rs) if rs else 0))
print("round 43: 64k depth, 512 tokens of real text fed in order (windows of 32: ms/busy/reads/misses/guess hits per token; first 3, middle, last 2)")
for n, lab in (("f64_base", "6.5 GB, queue 2, 8 guesses"), ("f64_pq6", "guess queue 6"), ("f64_pk12", "12 guesses, queue 6"),
               ("f64_p2", "two-ahead 8, queue 6"), ("f64_ec7", "7.0 GB cache"), ("f64_ec75", "7.5 GB cache"), ("f64_pc", "6.5 GB + OS file cache"),
               ("f64_fake0", "greedy (no forcing), 512")):
    pk = rss(os.path.join(m, n + ".txt"))
    print("  %-26s %s, peak %s" % (lab, io(n), "%.2f GB" % pk if pk else "?"))
    print("    windows %s" % wins(n))
    print("    %s" % guess(n))
print("  fake greedy 256 (round 41 shape): %s" % io("decode_64k"))
print("after a real 60k prompt, 512 tokens: %s" % io("prefill_64k"))
print("    windows %s" % wins("prefill_64k"))
print("    %s" % guess("prefill_64k"))
print("short decode: %s; with --prefetch2 8: %s" % (io("decode_0"), io("decode_0_p2")))
print("  %s" % guess("decode_0_p2"))
try:
    d = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{"))); print("ppl_gpu %d tokens: mean nll %.4f, ppl %.2f (round 41: 1.0082, 2.74)" % (d["scored"], d["mean_nll"], d["ppl"]))
except Exception: print("ppl_gpu: no result")
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
