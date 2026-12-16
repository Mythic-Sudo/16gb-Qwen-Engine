#!/bin/bash
# Round 49: a short measurement before the final round 50. No new engine code.
#   1. Where decode time goes at 64k depth: device time by kernel (one command buffer per kernel,
#      so only the shares count).
#   2. Where prompt time goes: a 4k prompt and 2000 tokens on top of 58000 of cache, by kernel.
#   3. The real 60k prompt, then 256 tokens and two agent turns (+300, +2000), with the OS file
#      cache on, three ways: 6.5 GB cache (default), 7.0 GB, and 7.0 GB with 4 guesses per layer
#      instead of 8. Round 48 measured 17.3 t/s after this prompt: the SSD (about 3 GB/s) carries
#      about 25 misses and 74 guessed reads per token there.
#
#   ./run_round49.sh /path/to/model-00001-of-00002.gguf
#
# About 15 minutes, an estimate; every step has a hard limit and the run stops at 25 minutes.
# Output: results/round49_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,30p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round49_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
LIVE="$OUT/live.txt"; : >"$LIVE"; ln -sfn "$(basename "$OUT")/live.txt" results/live.txt
BUDGET_GB=${BUDGET_GB:-10}
PPL_N=256; GEN=64; PF_TOKENS=2500
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
run() { echo "+ $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; local rc=$?; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
# whole-run deadline: no step starts past it, and none runs beyond it (25 minutes; DEADLINE_S overrides)
T_END=$(( $(date +%s) + ${DEADLINE_S:-1500} ))
limit() { local s=$1 o=$2; shift 2; local left=$(( T_END - $(date +%s) ))
  if [ $left -le 5 ]; then echo "+ $* (skipped: past the run deadline)" | tee -a "$LOG"; : >"$o"; echo "skipped: past the run deadline" >"$o.err"; return 0; fi
  [ $s -gt $left ] && s=$left
  echo "+ $* (limit ${s}s)" >>"$LOG"
  $TIMECMD perl -e 'alarm shift; exec @ARGV' "$s" "$@" >"$o" 2>"$o.err"; local rc=$?
  grep -E "maximum resident|real" "$o.err" | tail -2 >>"$LOG"; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null;
  clang --version | head -1; python3 --version; git log --oneline 2>/dev/null | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" >>"$LOG"
step "build"
limit 600 "$OUT/make.txt" make -j8
step "unit tests (make check, FULL=1 only)"
[ "${FULL:-0}" = 1 ] && run sh -c "make check >'$OUT/check.txt' 2>&1"
grep -E "metal|FAIL|SKIP|router" "$OUT/check.txt" 2>/dev/null | tee -a "$LOG" | head -20
step "GPU kernels (correctness only)"
limit 180 "$OUT/gpu_test.txt" ./build/qe-gpu test --json "$OUT/gpu_test.json"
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


PC65="--expert-cache-gb 6.5"; PC70="--expert-cache-gb 7.0"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[:4000]))); open(sys.argv[3], 'w').write(','.join(map(str, ids[1000:3000]))); print('  4k prompt and 2k deep prompt ready')" "$OUT/long_ids_all.txt" "$OUT/ids4k.txt" "$OUT/deep_ids.txt" | tee -a "$LOG"

step "device time by kernel: decode at 64k depth (16 tokens), a 4k prompt, 2000 tokens on 58000 of cache"
limit 240 "$M/prof_dec64.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G $PC65 --fake-past 64000 --profile-kernels --json "$M/prof_dec64.json"
limit 240 "$M/prof_pre4k.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids4k.txt" -n 2 --spec 0 $G $PC65 --profile-prefill --json "$M/prof_pre4k.json"
limit 240 "$M/prof_deep.txt" ./build/qe run "$MODEL" --ids-file "$OUT/deep_ids.txt" --fake-past 58000 -n 2 --spec 0 $G $PC65 --profile-prefill --json "$M/prof_deep.json"

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 60k prompt with the OS file cache on, then 256 tokens and agent turns, three cache setups"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  p64() { local n=$1; shift
    limit 400 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 256 --spec 0 $G "$@" --follow-new 300,2000 --json "$M/$n.json" --live "$LIVE" --live-title "$n"
    grep -E "^prefill|^decode time|recall|^follow-up turn" "$M/$n.txt.err" | tail -8 | tee -a "$LOG"; }
  p64 p64_65 $PC65
  p64 p64_70 $PC70; idcmp p64_65 p64_70 "60k real, 7.0 vs 6.5 GB cache"
  p64 p64_70k4 $PC70 --prefetch-k 4; idcmp p64_65 p64_70k4 "60k real, 7.0 GB and 4 guesses vs 6.5 GB and 8"
fi
vm_stat >"$OUT/vm_stat_end.txt" 2>&1

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, re, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def rss(n):
    try:
        for ln in open(os.path.join(m, n + ".txt.err"), errors="replace"):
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
    return " ".join("%.0f/%.0f/%.0f/%.1f/%.1f" % tuple((x + [0] * 5)[:5]) for x in w)
def lines(n, pat, k=3):
    try: return [l.rstrip() for l in open(os.path.join(m, n + ".txt.err"), errors="replace") if re.search(pat, l)][:k]
    except OSError: return []
def kern(n, head, k=14):
    try: t = open(os.path.join(m, n + ".txt.err"), errors="replace").read().splitlines()
    except OSError: return ["  no result"]
    i = next((j for j, l in enumerate(t) if l.startswith(head)), None)
    if i is None: return ["  no profile"]
    body = [l for l in t[i + 1:] if l.startswith("  ")]
    tot = [l for l in body if l.split()[0] == "total"]
    body = [l for l in body if l.split()[0] != "total"]
    return ["  " + " ".join(l.split()[:3]) for l in body[:k]] + ["  " + " ".join(tot[0].split()[:2]) if tot else "  total ?"]
print("TARGETS (at 64k context): decode over 30 t/s, prompt over 600 t/s, agent turn first token under 3 s, peak under 10 GB")
for n, lab in (("p64_65", "6.5 GB cache, 8 guesses (default)"), ("p64_70", "7.0 GB cache, 8 guesses"), ("p64_70k4", "7.0 GB cache, 4 guesses")):
    d = jget(n) or {}
    print("real 60k prompt, %s:" % lab)
    print("  prompt %.0f t/s; decode after it %s; peak %s" % (d.get("prefill_tps", 0), io(n), "%.2f GB" % rss(n) if rss(n) else "?"))
    print("  agent turns: " + ("; ".join("+%d new: %.2f s, then %.1f t/s" % (f["new"], f["ttft_s"], f["decode_tps"]) for f in d.get("follow", [])) or "no result"))
    print("  windows (ms/busy/reads/misses/guess hits per token): %s" % wins(n))
    print("  recall %.3f, guessed reads %d used %d" % (d.get("pred_recall_k", 0), d.get("guess_reads", 0), d.get("guess_used", 0)))
    for l in lines(n, r"^prefill time", 3): print("  " + l[:240])
print("device time by kernel, decode at 64k depth (ms per token, share):")
print("\n".join(kern("prof_dec64", "device time by kernel during decode")))
print("  run: %s" % io("prof_dec64"))
print("device time by kernel, 4k prompt (ms per 1000 tokens, share):")
print("\n".join(kern("prof_pre4k", "device time by kernel during prefill")))
for l in lines("prof_pre4k", r"^prefill time", 1): print("  " + l[:240])
print("device time by kernel, 2000 tokens on 58000 of cache (ms per 1000 tokens, share):")
print("\n".join(kern("prof_deep", "device time by kernel during prefill")))
for l in lines("prof_deep", r"^prefill time", 1): print("  " + l[:240])
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
