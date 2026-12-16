#!/bin/bash
# Round 42: one command. Round 41 is measured by its own run; nothing unmeasured is carried.
# Round 40 on the Mac: the sparse attention picker (--qsa 1, 2048 keys) decoded 29.9 t/s at 64k against
#   24.2 dense, but on 16k real text it changed 15 of 513 greedy choices (6 not near-ties), so it stays
#   off. Its perplexity was lower than dense (nll -0.0017 with reading 0).
# New in round 42:
#   Which computation is the reference? The model's GGUF carries the indexer and top_k 2048, so it was
#   trained with the picker, but the exact details are guesses. If a llama.cpp-compatible server is on
#   this Mac (tools/find_reference.sh), it runs as a black box on the 16k real prompt and its 48 greedy
#   ids are compared with ours dense and with the picker (readings 0 and 1). No code of it is used.
#   Quality gate at real 64k depth: 60000 distinct real tokens (the repo's own sources and docs) as a
#   prompt, then 512 scored token by token; dense (default) is the reference, the picker runs with
#   2048, 8192 and 16384 keys. Same pass rule as before.
#   64k decode timed with the picker at 8192 and 16384 keys, and with --gemv1-split (float router
#   GEMVs split over simdgroups; same sums, shim bit-identical).
#
#   ./run_round42.sh /path/to/model-00001-of-00002.gguf
#
# About 25 minutes, an estimate. SKIP_REF=1 skips the reference engine; SKIP_GATE=1 the 64k gate.
# Output: results/round42_<host>_<time>/summary.txt (paste that file back).
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round42_${HOST}_${TS}"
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
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[:16000]))); print('  16k prompt: %d tokens' % len(ids[:16000]))" "$OUT/long_ids_all.txt" "$OUT/ids16k.txt" | tee -a "$LOG"

step "16k real prompt, 48 greedy tokens: ours dense, ours with the picker (readings 0 and 1)"
r16() { local n=$1; shift
  limit 900 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 48 --spec 0 $G $EC65 "$@" --json "$M/$n.json"
  grep -E "^prefill" "$M/$n.txt.err" | tail -1 | tee -a "$LOG"; }
r16 r16_dense
r16 r16_qsa0 --qsa 1 --qsa-var 0
r16 r16_qsa1 --qsa 1 --qsa-var 1
idcmp r16_dense r16_qsa0 "16k prompt, 48 tokens, picker reading 0 vs dense"
idcmp r16_dense r16_qsa1 "16k prompt, 48 tokens, picker reading 1 vs dense"

if [ "${SKIP_REF:-0}" != 1 ]; then
  step "reference engine (black box) on the same 16k prompt, if one is on this Mac"
  bash tools/find_reference.sh >"$OUT/ref_bins.txt" 2>&1; cat "$OUT/ref_bins.txt" | tee -a "$LOG"
  RS=$(awk '$1=="server"{print $2}' "$OUT/ref_bins.txt")
  if [ -n "$RS" ]; then
    "$RS" -m "$MODEL" -c 20480 --port 8097 >"$OUT/ref_server.log" 2>&1 &
    RPID=$!
    python3 - "$OUT/ids16k.txt" "$M/r16_ref.json" "$RPID" <<'PYR' 2>&1 | tee -a "$LOG"
import json, os, sys, time, urllib.request
def alive(pid):
    try: os.kill(int(pid), 0); return True
    except Exception: return False
url = "http://127.0.0.1:8097"
t0 = time.time()
while time.time() - t0 < 300:
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            if r.status == 200: break
    except Exception: pass
    if not alive(sys.argv[3]): print("reference server exited (see ref_server.log)"); sys.exit()
    time.sleep(3)
else:
    print("reference server did not come up in 300 s"); sys.exit()
ids = [int(x) for x in open(sys.argv[1]).read().split(",")]
body = {"prompt": ids, "n_predict": 48, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
        "cache_prompt": False, "seed": 0, "return_tokens": True, "samplers": ["top_k"]}
try:
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r: d = json.loads(r.read())
    toks = d.get("tokens")
    if toks is None: print("reference server returned no token ids"); sys.exit()
    json.dump({"output": toks}, open(sys.argv[2], "w")); print("reference: %d tokens in %.0f s" % (len(toks), time.time() - t0))
except Exception as e: print("reference request failed: %s" % e)
PYR
    kill $RPID 2>/dev/null; sleep 3; kill -9 $RPID 2>/dev/null; wait $RPID 2>/dev/null
    tail -5 "$OUT/ref_server.log" >>"$LOG"
    for n in r16_dense r16_qsa0 r16_qsa1; do idcmp r16_ref $n "16k prompt, 48 tokens, $n vs the reference engine"; done
  else echo "  no reference server binary found on this Mac" | tee -a "$LOG"; fi
fi

if [ "${SKIP_GATE:-0}" != 1 ]; then
  step "quality gate at 64k depth: 60000 distinct real tokens as a prompt, then 512 scored token by token"
  cat src/*.cpp src/*.h src/*.mm src/*.metal *.md tests/*.py tools/*.py 2>/dev/null | head -c 600000 >"$OUT/gate64.txt"
  g64() { local n=$1; shift
    limit 1500 "$M/$n.txt" ./build/qe ppl "$MODEL" --file "$OUT/gate64.txt" -n 60513 --prefix 60000 --top-out "$M/$n.top" $G $EC65 "$@"
    cat "$M/$n.txt" | tee -a "$LOG"; grep -E "^prefill" "$M/$n.txt.err" | tail -1 | tee -a "$LOG"; }
  g64 g64_dense
  g64 g64_q2k --qsa 1 --qsa-var 0
  g64 g64_q8k --qsa 1 --qsa-var 0 --qsa-topk 8192
  g64 g64_q16k --qsa 1 --qsa-var 0 --qsa-topk 16384
  python3 - "$M" <<'PYQ' | tee "$OUT/gate64.txt.res" | tee -a "$LOG"
import json, os, sys
m = sys.argv[1]
def j(x):
    try:
        for ln in open(os.path.join(m, x + ".txt")):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
def tops(x):
    try: return {int(l.split()[0]): l.split() for l in open(os.path.join(m, x + ".top"))}
    except OSError: return {}
a = j("g64_dense"); ta = tops("g64_dense")
print("dense reference: %s" % ("scored %d, ppl %.4f, nll %.5f" % (a["scored"], a["ppl"], a["mean_nll"]) if a else "no result"))
for n, lab in (("g64_q2k", "2048 keys"), ("g64_q8k", "8192 keys"), ("g64_q16k", "16384 keys")):
    b = j(n)
    if not a or not b: print("gate picker %s at 64k: no result" % lab); continue
    tb = tops(n)
    mis = sorted((p, float(ta[p][3]), float(tb[p][3])) for p in ta if p in tb and ta[p][2] != tb[p][2])
    d = b["mean_nll"] - a["mean_nll"]
    far = sum(1 for _, g1, g2 in mis if min(g1, g2) >= 0.1)
    ok = abs(d) <= 0.005 and far == 0
    print("gate picker %s at 64k: nll %+.5f, ppl %.4f vs %.4f, greedy choices differ at %d of %d (%d not near-ties) -> %s" % (lab, d, b["ppl"], a["ppl"], len(mis), len(ta), far, "PASS" if ok else "FAIL"))
PYQ
fi

step "64k decode timing: picker at 8192 and 16384 keys, split router GEMVs"
dec decode_64k 1200 256 "$P0" --fake-past 64000 $EC65
dec decode_64k_q8k 1200 256 "$P0" --fake-past 64000 $EC65 --qsa 1 --qsa-var 0 --qsa-topk 8192
dec decode_64k_q16k 1200 256 "$P0" --fake-past 64000 $EC65 --qsa 1 --qsa-var 0 --qsa-topk 16384
dec decode_64k_g1s 1200 256 "$P0" --fake-past 64000 $EC65 --gemv1-split; same decode_64k decode_64k_g1s "64k decode, --gemv1-split vs default"
dec decode_0 600 $GEN "$P0"
dec decode_0_g1s 600 $GEN "$P0" --gemv1-split; same decode_0 decode_0_g1s "short decode, --gemv1-split vs default"
limit 900 "$M/decode_profile_64k_g1s.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --fake-past 64000 --gemv1-split --profile-kernels --json "$M/decode_profile_64k_g1s.json"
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
tps = lambda n, k="decode_tps": (jget(n) or {}).get(k, 0)
def io(n):
    d = jget(n)
    return "%.1f t/s (%.1f ms: busy %.1f, reads %.1f, host %.1f)" % (d.get("decode_tps", 0), d.get("decode_ms_per_token", 0), d.get("device_busy_ms_per_token", 0),
           d.get("expert_io_ms_per_token", 0), d.get("host_ms_per_token", 0)) if d else "no result"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
print("TARGETS (at 64k context)")
print("  64k decode (fake cache): dense %s" % io("decode_64k"))
print("    picker 8192 keys %s" % io("decode_64k_q8k"))
print("    picker 16384 keys %s" % io("decode_64k_q16k"))
print("    dense, split router GEMVs %s" % io("decode_64k_g1s"))
print("  short decode: %s; split router GEMVs %s" % (io("decode_0"), io("decode_0_g1s")))
print("  peak RSS: worst %.2f GB" % (max(rs) if rs else 0))
print("QUALITY at 64k depth (dense = reference; rule: |nll| <= 0.005 and only near-ties)")
try: print("".join("  " + l for l in open(os.path.join(out, "gate64.txt.res"))), end="")
except OSError: print("  no gate result")
print("REFERENCE ENGINE (black box) on the 16k real prompt")
try: print("".join("  " + l for l in open(os.path.join(out, "ref_bins.txt"))), end="")
except OSError: print("  skipped")
for n in ("r16_dense", "r16_qsa0", "r16_qsa1", "r16_ref"):
    d = jget(n); print("  %-10s %s" % (n, " ".join(map(str, d["output"][:48])) if d else "no result"))
try:
    t = open(os.path.join(m, "decode_profile_64k_g1s.txt.err"), errors="replace").read(); i = t.find("device time by kernel during decode")
    print("profile 64k with split router GEMVs: " + (" | ".join(x.strip() for x in t[i:].splitlines()[1:11]) if i >= 0 else "no result"))
except OSError: print("profile: no result")
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|ids differ" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
