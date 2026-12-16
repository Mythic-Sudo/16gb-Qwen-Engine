#!/bin/bash
# Round 41: one command. Round 40 is measured by its own run; this round keeps nothing unmeasured from it.
# New in round 41:
#   Defaults now --sync-mode 2 and --dec-kernel 11 (round 39 on the Mac: sync mode 2 gave 23.9 t/s
#   at 64k against 22.1 for mode 0; kernel 11 passed the 16k quality gate with 1 near-tie and nll
#   -0.0001). --sync-mode 0 --dec-kernel 1 gives the old behaviour.
#   Decode after the real 60k prompt ran at 15.4 t/s against 23.9 on a fake 64k cache (expert reads
#   23.2 ms against 7.4, device busy 39.9 against 32.7, with more cache hits). Guess: memory pressure
#   left by the prompt's workspace (the OS compresses or pages out our memory or drops its file cache).
#   qe run now prints the decode in windows of 32 tokens (ms, busy, reads, misses per token) and the
#   machine's paging counters during the prompt and the decode (host_statistics64). --release-ws
#   hands the prompt workspace pages back to the OS after each prompt (madvise free-reusable, the
#   pages come back zero-cost on the next prompt). Same arithmetic, so same ids.
#   The real 60k prompt runs twice: as before (with agent turns +300 and +2000), and with --release-ws.
#   --no-prefetch timed at 64k (the guess router is a second float GEMV per layer).
#   A 7.0 GB expert cache is timed at 64k (6.5 GB now; round 33 peak was 9.43 GB at 7.5).
#   If round 40's sparse picker passed its gate on this Mac (results/round40_*/qsa.txt), the 60k
#   prompt runs decode with that reading.
#
#   ./run_round41.sh /path/to/model-00001-of-00002.gguf
#
# About 15 minutes, an estimate. SKIP64=1 leaves the 60k prompts out.
# Output: results/round41_<host>_<time>/summary.txt (paste that file back).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round41_${HOST}_${TS}"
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

step "round 40 picker result on this Mac"
R40=$(ls -td results/round40_*/ 2>/dev/null | head -1)
QV=""
if [ -n "$R40" ] && [ -f "$R40/qsa.txt" ]; then
  read QOK QVAR <"$R40/qsa.txt"
  [ "$QOK" = 1 ] && QV="--qsa 1 --qsa-var $QVAR"
fi
echo "  round 40 dir: ${R40:-none}; sparse picker for the 60k prompt: ${QV:-off}" | tee -a "$LOG"; echo "${QV:-off}" >"$OUT/qv.txt"
EC65="--no-page-cache --expert-cache-gb 6.5"

step "perplexity with the new defaults on Metal (kernel 11, sync mode 2; round 39: ppl 2.74)"
limit 900 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"

step "64k context decode, 256 tokens, new defaults (6.5 and 7.0 GB expert cache)"
dec decode_64k 1200 256 "$P0" --fake-past 64000 $EC65
dec decode_64k_ec7 1200 256 "$P0" --fake-past 64000 --no-page-cache --expert-cache-gb 7.0; same decode_64k decode_64k_ec7 "64k decode, 7.0 vs 6.5 GB expert cache"
dec decode_64k_rws 1200 256 "$P0" --fake-past 64000 $EC65 --release-ws; same decode_64k decode_64k_rws "64k decode, --release-ws vs off"
# the next layer's router run as a guess costs a second 256 x 2048 float GEMV per layer (about 80 MB a token)
dec decode_64k_npf 1200 256 "$P0" --fake-past 64000 $EC65 --no-prefetch; same decode_64k decode_64k_npf "64k decode, --no-prefetch vs default"
step "short decode and a real 2.5k prompt"
dec decode_0 600 $GEN "$P0"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
limit 600 "$M/prefill_real.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 64 --spec 0 $G $EC65 --follow-new 300,300 --json "$M/prefill_real.json" --live "$LIVE" --live-title prefill_real
grep -E "^prefill|^decode time|^follow-up turn" "$M/prefill_real.txt.err" | tail -5 | tee -a "$LOG"

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 64k prompt, twice: as before (with agent turns), then with --release-ws"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  p64() { local n=$1; shift
    limit 3000 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 128 --spec 0 $G $EC65 $QV "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
    grep -E "^prefill|^decode time|^decode windows|^machine paging|^follow-up turn" "$M/$n.txt.err" | tail -8 | tee -a "$LOG"; }
  p64 prefill_64k --follow-new 300,2000
  p64 prefill_64k_rws --release-ws
  idcmp prefill_64k prefill_64k_rws "60k prompt + 128 tokens, --release-ws vs off"
fi
vm_stat >"$OUT/vm_stat_end.txt" 2>&1

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def first_json(p):
    try:
        for ln in open(p, errors="replace"):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
def rss(p):
    try:
        for ln in open(p + ".err", errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
tps = lambda n, k="decode_tps": (jget(n) or {}).get(k, 0)
def io(n):
    d = jget(n)
    return "%.1f t/s (%.1f ms: busy %.1f, reads %.1f, host %.1f)" % (d.get("decode_tps", 0), d.get("decode_ms_per_token", 0), d.get("device_busy_ms_per_token", 0),
           d.get("expert_io_ms_per_token", 0), d.get("host_ms_per_token", 0)) if d else "no result"
def errline(n, pre):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
            if ln.startswith(pre): return ln.strip()
    except OSError: pass
    return pre + ": no result"
def wins(n):
    w = (jget(n) or {}).get("windows", [])
    return " ".join("%.0f/%.0f/%.0f/%.2f" % tuple(x) for x in w) or "none"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
pj = jget("prefill_64k") or {}; pr = jget("prefill_64k_rws") or {}
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s: fake cache %.1f t/s (7.0 GB cache %.1f); after the real 60k prompt %.1f, with --release-ws %.1f  %s" % (
      tps("decode_64k"), tps("decode_64k_ec7"), tps("prefill_64k"), tps("prefill_64k_rws"), "MET" if max(tps("decode_64k"), tps("prefill_64k"), tps("prefill_64k_rws")) > 30 else "not yet"))
print("  prompt at 64k over 600 t/s: %s" % ("%.0f t/s (%d tokens, %.0f s)" % (pj.get("prefill_tps", 0), pj.get("prefill_tokens_run", 0), pj.get("prefill_seconds", 0)) if pj else "no result"))
print("  agent turn first token (bar: MoEShift about 3 s): %s" % ("; ".join("+%d new: %.2f s" % (f["new"], f["ttft_s"]) for f in pj.get("follow", [])) or "no result"))
print("  peak RSS under 10 GB: worst %.2f GB  %s" % (max(rs) if rs else 0, "MET" if rs and max(rs) < 10 else "check"))
try: print("  sparse picker in the 60k runs: " + open(os.path.join(out, "qv.txt")).read().strip())
except OSError: pass
print("round 41: decode after the real 60k prompt (windows of 32 tokens: ms/busy/reads/misses per token)")
for n in ("prefill_64k", "prefill_64k_rws"):
    print("  %-16s %s" % (n, io(n)))
    print("    windows %s" % wins(n))
    print("    " + errline(n, "machine paging"))
    print("    peak %.2f GB" % (rss(os.path.join(m, n + ".txt")) or 0))
for n in ("decode_64k", "decode_64k_ec7", "decode_64k_rws", "decode_64k_npf"):
    print("  %-16s %s, windows %s, peak %.2f GB" % (n, io(n), wins(n), rss(os.path.join(m, n + ".txt")) or 0))
print("  " + errline("decode_64k", "machine paging"))
for n in ("decode_64k", "decode_64k_npf", "prefill_64k"):
    print("  %s: %s | %s" % (n, errline(n, "prefill "), errline(n, "next-layer expert prediction")))
print("short decode %s; 2.5k prompt %.0f t/s; turns %s" % (io("decode_0"), tps("prefill_real", "prefill_tps"),
      "; ".join("+%d: %.2f s" % (f["new"], f["ttft_s"]) for f in (jget("prefill_real") or {}).get("follow", [])) or "none"))
d = first_json(os.path.join(m, "ppl_gpu.txt"))
print("ppl_gpu (new defaults) %s" % ("%d tokens: mean nll %.4f, ppl %.2f, top1 %.3f" % (d["scored"], d["mean_nll"], d["ppl"], d["top1"]) if d else "no result"))
for n in ("prefill_64k", "prefill_64k_rws"): print(n + ": " + errline(n, "prefill time"))
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
