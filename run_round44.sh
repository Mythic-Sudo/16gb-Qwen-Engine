#!/bin/bash
# Round 44: one command. Round 43 is measured by its own run; nothing unmeasured is carried.
# Round 43 on the Mac (64k depth, 512 forced real-text tokens): 6.5 GB cache 24.0 t/s, 7.0 GB 24.8,
#   7.5 GB 25.2; guess queue 6, 12 guesses, two-ahead guesses and the OS file cache gave nothing.
#   After a real 60k prompt: 14.3 t/s (reads 22.7 ms per token).
# New in round 44:
#   --cache-classes N: expert cache slots sized per layer. Experts differ in size by layer
#   (0.73 to 1.35 MB); one slot size wastes about 12% of the cache. 3 classes fit about 11% more
#   experts in the same memory (an estimate from the tensor sizes). Same ids expected.
#   Reference engine check again, on a short prompt, with its log tail in the summary
#   (round 42 found llama-server but got no result).
#
#   ./run_round44.sh /path/to/model-00001-of-00002.gguf
#
# About 12 minutes, an estimate. SKIP64=1 skips the real 60k prompt, SKIP_REF=1 the reference engine.
# Output: results/round44_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round44_${HOST}_${TS}"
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

step "short decode and ppl with 3 cache classes: same ids, same nll"
dec decode_0 600 $GEN "$P0"
dec decode_0_cc3 600 $GEN "$P0" --cache-classes 3; same decode_0 decode_0_cc3 "short decode, 3 cache classes vs 1"
limit 900 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G --cache-classes 3
cat "$M/ppl.txt" | tee -a "$LOG"

step "64k depth (fake cache), 512 tokens of real text fed in order"
f64() { local n=$1; shift
  limit 1200 "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n 512 --spec 0 $G --fake-past 64000 --force-file "$OUT/force.txt" "$@" --json "$M/$n.json"
  grep -E "^decode time|recall|^expert cache" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
f64 f64_base $EC65
f64 f64_cc2 $EC65 --cache-classes 2; idcmp f64_base f64_cc2 "64k real text, 2 cache classes vs 1"
f64 f64_cc3 $EC65 --cache-classes 3; idcmp f64_base f64_cc3 "64k real text, 3 cache classes vs 1"
f64 f64_ec7_cc3 --no-page-cache --expert-cache-gb 7.0 --cache-classes 3; idcmp f64_base f64_ec7_cc3 "64k real text, 7.0 GB + 3 classes vs 6.5 GB"
f64 f64_ec75 --no-page-cache --expert-cache-gb 7.5; idcmp f64_base f64_ec75 "64k real text, 7.5 vs 6.5 GB cache"

if [ "${SKIP_REF:-0}" != 1 ]; then
  step "reference engine (black box) on a 400-token real prompt, 32 greedy tokens"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[1000:1400])))" "$OUT/long_ids_all.txt" "$OUT/ids_ref.txt"
  limit 600 "$M/ref_ours.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids_ref.txt" -n 32 --spec 0 $G $EC65 --json "$M/ref_ours.json"
  REF_ALL=1 bash tools/find_reference.sh >"$OUT/ref_bins.txt" 2>&1; cat "$OUT/ref_bins.txt" | tee -a "$LOG"
  : >"$OUT/ref_server.log"
  for RS in $(awk '$1=="server"{print $2}' "$OUT/ref_bins.txt"); do
    echo "=== $RS" >>"$OUT/ref_server.log"
    "$RS" --version >>"$OUT/ref_server.log" 2>&1
    "$RS" -m "$MODEL" -c 4096 --port 8097 >>"$OUT/ref_server.log" 2>&1 &
    RPID=$!
    python3 - "$OUT/ids_ref.txt" "$M/ref.json" "$RPID" "$RS" <<'PYR' 2>&1 | tee -a "$LOG"
import json, os, sys, time, urllib.request
def alive(pid):
    try: os.kill(int(pid), 0); return True
    except Exception: return False
url = "http://127.0.0.1:8097"
t0 = time.time()
while time.time() - t0 < 240:
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            if r.status == 200: break
    except Exception: pass
    if not alive(sys.argv[3]): print("reference %s exited (log tail in summary)" % sys.argv[4]); sys.exit()
    time.sleep(3)
else:
    print("reference %s did not come up in 240 s" % sys.argv[4]); sys.exit()
ids = [int(x) for x in open(sys.argv[1]).read().split(",")]
body = {"prompt": ids, "n_predict": 32, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
        "cache_prompt": False, "seed": 0, "return_tokens": True, "samplers": ["top_k"]}
try:
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: d = json.loads(r.read())
    toks = d.get("tokens")
    if toks is None: print("reference returned no token ids; keys: %s" % sorted(d)[:12]); sys.exit()
    json.dump({"output": toks}, open(sys.argv[2], "w")); print("reference %s: %d tokens in %.0f s" % (sys.argv[4], len(toks), time.time() - t0))
except Exception as e: print("reference request failed: %s" % e)
PYR
    kill $RPID 2>/dev/null; sleep 3; kill -9 $RPID 2>/dev/null; wait $RPID 2>/dev/null
    [ -s "$M/ref.json" ] && break
  done
  idcmp ref ref_ours "400-token real prompt, 32 tokens, ours vs the reference engine"
fi

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 60k prompt with 3 cache classes, then 512 tokens and agent turns"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  limit 3000 "$M/prefill_64k.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 512 --spec 0 $G $EC65 --cache-classes 3 --follow-new 300,2000 --json "$M/prefill_64k.json" --live "$LIVE" --live-title prefill_64k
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
def ecache(n):
    try: return "; ".join(l.strip() for l in open(os.path.join(m, n + ".txt.err"), errors="replace") if l.startswith("expert cache:"))[:300]
    except OSError: return "?"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
best = max(((jget(n) or {}).get("decode_tps", 0), n) for n in ("f64_base", "f64_cc2", "f64_cc3", "f64_ec7_cc3", "f64_ec75"))
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s: real text (forced) best %.1f t/s (%s); after a real 60k prompt %.1f t/s (round 43: 14.3)" % (
      best[0], best[1], (jget("prefill_64k") or {}).get("decode_tps", 0)))
print("  prompt at 64k: %.0f t/s" % (jget("prefill_64k") or {}).get("prefill_tps", 0))
print("  agent turn first token (bar: MoEShift about 3 s; round 40: 3.02 / 7.87 s): %s" % ("; ".join(
      "+%d new: %.2f s, then %.1f t/s" % (f["new"], f["ttft_s"], f["decode_tps"]) for f in (jget("prefill_64k") or {}).get("follow", [])) or "no result"))
print("  peak RSS: worst %.2f GB" % (max(rs) if rs else 0))
print("round 44: 64k depth, 512 tokens of real text fed in order (windows of 32: ms/busy/reads/misses/guess hits per token; first 3, middle, last 2)")
print("  round 43 same shape: 6.5 GB 24.0, 7.0 GB 24.8, 7.5 GB 25.2 t/s")
for n, lab in (("f64_base", "6.5 GB, 1 class"), ("f64_cc2", "6.5 GB, 2 classes"), ("f64_cc3", "6.5 GB, 3 classes"),
               ("f64_ec7_cc3", "7.0 GB, 3 classes"), ("f64_ec75", "7.5 GB, 1 class")):
    pk = rss(os.path.join(m, n + ".txt"))
    print("  %-18s %s, peak %s" % (lab, io(n), "%.2f GB" % pk if pk else "?"))
    print("    windows %s" % wins(n))
    print("    %s" % ecache(n))
print("after a real 60k prompt (3 classes), 512 tokens: %s" % io("prefill_64k"))
print("    windows %s" % wins("prefill_64k"))
print("    %s" % guess("prefill_64k"))
pk = rss(os.path.join(m, "prefill_64k.txt")); print("    peak %s" % ("%.2f GB" % pk if pk else "?"))
print("short decode: %s; 3 classes: %s" % (io("decode_0"), io("decode_0_cc3")))
try:
    d = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{"))); print("ppl_gpu (3 classes) %d tokens: mean nll %.4f, ppl %.2f (round 43: 1.0082, 2.74)" % (d["scored"], d["mean_nll"], d["ppl"]))
except Exception: print("ppl_gpu: no result")
print("reference engine:")
try: print("".join("  " + l for l in open(os.path.join(out, "ref_bins.txt"))), end="")
except OSError: print("  not run")
try:
    t = open(os.path.join(out, "ref_server.log"), errors="replace").read().splitlines()
    keep = [l for l in t if l.startswith("===") or "version" in l.lower() or "error" in l.lower() or "unknown" in l.lower() or "failed" in l.lower()]
    for l in (keep[:8] + ["  ... last lines:"] + t[-6:]) if t else []: print("  " + l[:200])
except OSError: pass
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
