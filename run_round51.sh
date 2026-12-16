#!/bin/bash
# Round 51, the FINAL round (tuned for the Apple M6 and for coding agents). Same build measures every
# target with true defaults, plus lossless options (scheduling or load order only, same sums):
#   - next-layer guesses 4 (default) vs 8: round 50's warm 64k decode fell to 21.4 t/s from 24.3-24.9
#     in rounds 44-48, and 4 guesses is the one default that changed for that run
#   - --qos 1: decode, IO and worker threads ask macOS for the interactive class (M6: 2 super,
#     4 performance and 6 efficiency CPU cores; keeps them off the efficiency cores)
#   - --dec-kernel 13 again (round 50: 21.8 vs 21.4 / 21.7, logits bit-identical)
#   - --io-threads 16 after a real 16k prompt (more SSD reads in flight; M6 storage)
# Server (new): the prompt follows the model's own chat template (checked against jinja2 when it is
# installed), tool calls come back as OpenAI tool_calls (streamed and plain), and agent turns reuse
# the earlier prompt. tests/test_agent.py runs a coding-agent loop with thinking and tools.
#
#   ./run_round51.sh /path/to/model-00001-of-00002.gguf
#
# About 16 minutes, an estimate; every step has a hard limit and the run stops starting steps after
# 25 minutes. Output: results/round51_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,19p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round51_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
LIVE="$OUT/live.txt"; : >"$LIVE"; ln -sfn "$(basename "$OUT")/live.txt" results/live.txt
BUDGET_GB=${BUDGET_GB:-10}
GEN=64
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
T_END=$(( $(date +%s) + ${DEADLINE_S:-1500} ))
limit() { local s=$1 o=$2; shift 2; local left=$(( T_END - $(date +%s) ))
  if [ $left -le 5 ]; then echo "+ $* (skipped: past the run deadline)" | tee -a "$LOG"; : >"$o"; echo "skipped: past the run deadline" >"$o.err"; return 0; fi
  [ $s -gt $left ] && s=$left
  echo "+ $* (limit ${s}s)" >>"$LOG"
  $TIMECMD perl -e 'alarm shift; exec @ARGV' "$s" "$@" >"$o" 2>"$o.err"; local rc=$?
  grep -E "maximum resident|real" "$o.err" | tail -2 >>"$LOG"; echo "  -> exit $rc" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null; git log --oneline 2>/dev/null | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" >>"$LOG"
step "build"
limit 600 "$OUT/make.txt" make -j8
step "GPU kernels (correctness, includes kernel 13 vs kernel 1 bit for bit)"
limit 180 "$OUT/gpu_test.txt" ./build/qe-gpu test --json "$OUT/gpu_test.json"
grep -E "FAIL|all ok|attn_dec1[13]_256" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -10
step "server protocol test (stub backend)"
limit 120 "$OUT/server_test.txt" bash tests/test_server.sh
grep -cE "^ok" "$OUT/server_test.txt" | sed 's/^/  ok checks: /' | tee -a "$LOG"; grep -E "^FAIL" "$OUT/server_test.txt" | head -5 | tee -a "$LOG"
step "chat template test: server prompt vs the model's template rendered by jinja2"
make -s build/chat_render >/dev/null 2>&1
if python3 -c "import jinja2" 2>/dev/null; then limit 60 "$OUT/template_test.txt" python3 tests/test_chat_template.py
else echo "test_chat_template: skipped (python3 has no jinja2; checked in the cloud build: 10 of 10 same)" >"$OUT/template_test.txt"; fi
tail -1 "$OUT/template_test.txt" | tee -a "$LOG"

MODEL="$1"; M="$OUT/model1"; mkdir -p "$M"; echo "$MODEL" >"$M/path.txt"
./build/qe arch "$MODEL" >"$M/arch.txt" 2>&1; ARC=$?
EXTRA=""; [ $ARC = 2 ] && EXTRA="--allow-unmapped"
G="--gpu --mem-budget-gb $BUDGET_GB $EXTRA"
TEXT="$M/eval_text.txt"; cp tests/data/eval_text.txt "$TEXT"
P0="The capital of France is"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 - "$OUT" <<'PYT' | tee -a "$LOG"
import json, os, sys
o = sys.argv[1]; ids = json.load(open(os.path.join(o, "long_ids_all.txt")))
w = lambda n, v: open(os.path.join(o, n), "w").write(",".join(map(str, v)))
w("force.txt", ids[20000:20512]); w("ids16k.txt", ids[:16000]); w("ids2500.txt", ids[:2500])
print("  long text %d tokens: forced 512, 16k, 2.5k prompts written" % len(ids))
PYT
python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  60k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"

idcmp() { python3 - "$M/$1.json" "$M/$2.json" "$3" <<'PYC' | tee -a "$LOG"
import json, sys
try:
    a = json.load(open(sys.argv[1]))["output"]; b = json.load(open(sys.argv[2]))["output"]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    print("%s: %s" % (sys.argv[3], "same ids (%d tokens)" % len(a) if a == b else "ids differ from token %s of %d" % (k, len(a))))
except Exception as e: print("%s: no comparison (%s)" % (sys.argv[3], e))
PYC
}
lgcmp() { if [ -s "$M/$1.bin" ] && cmp -s "$M/$1.bin" "$M/$2.bin"; then echo "$3: logits bit-identical ($(wc -c <"$M/$1.bin") bytes)" | tee -a "$LOG"
  else echo "$3: logits DIFFER or missing" | tee -a "$LOG"; fi; }

step "quality: perplexity on the eval text (defaults; round 43/44: nll 1.0082, ppl 2.74)"
limit 300 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
grep "^{" "$M/ppl.txt" | tee -a "$LOG"; grep -h "memory plan" "$M/ppl.txt.err" | tee -a "$LOG"

step "short decode (defaults)"
limit 180 "$M/decode_0.txt" ./build/qe run "$MODEL" -p "$P0" -n $GEN $G --json "$M/decode_0.json" --live "$LIVE" --live-title decode_0
grep -E "^decode time" "$M/decode_0.txt.err" | tee -a "$LOG"

step "64k depth (fake cache), 512 tokens of real text fed in order: defaults, 8 guesses, --qos 1, kernel 13"
f64() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n 512 $G --fake-past 64000 --force-file "$OUT/force.txt" "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|recall" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
f64 f64_def
f64 f64_pk8 --prefetch-k 8
f64 f64_qos --qos 1
f64 f64_k13 --dec-kernel 13
f64 f64_def2
idcmp f64_def f64_pk8 "64k, 8 guesses vs 4"; idcmp f64_def f64_qos "64k, --qos 1 vs off"; idcmp f64_def f64_k13 "64k, kernel 13 vs 11"

step "real 2.5k prompt (defaults), then 64 tokens"
limit 240 "$M/p2k.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids2500.txt" -n 64 $G --json "$M/p2k.json" --live "$LIVE" --live-title p2k
grep -E "^prefill|^decode time" "$M/p2k.txt.err" | tail -2 | tee -a "$LOG"

step "real 16k prompt then 512 tokens of real text: defaults, 16 IO threads"
r16() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 512 $G --force-file "$OUT/force.txt" "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }
r16 r16
r16 r16_io16 --io-threads 16
idcmp r16 r16_io16 "16k, 16 IO threads vs 8"

if [ "${SKIP64:-0}" != 1 ]; then
  step "real 60k prompt (true defaults), 256 tokens, agent turns of 300 and 2000 new tokens"
  limit 420 "$M/p64.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 256 $G --follow-new 300,2000 --json "$M/p64.json" --live "$LIVE" --live-title p64
  grep -E "^prefill|^decode time|^follow-up turn|memory plan" "$M/p64.txt.err" | tail -8 | tee -a "$LOG"
fi

step "agent test: qe-server with its defaults, coding-agent loop with thinking and tools"
./build/qe-server -m "$MODEL" --port 8096 >"$M/agent_server.log" 2>&1 &
SPID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8096/health >/dev/null 2>&1 && break; sleep 1; done
limit 420 "$M/agent.txt" python3 tests/test_agent.py --url http://127.0.0.1:8096 --json "$M/agent.json"
kill $SPID 2>/dev/null; sleep 2; kill -9 $SPID 2>/dev/null
grep -E "^FAIL|^turns|^test_agent" "$M/agent.txt" | cut -c1-400 | tee -a "$LOG"

step "server benchmark: qe-server with its defaults, ~4k-token cold prompt, warm follow-up, 128 tokens, 2 runs"
limit 420 "$M/bench.txt" env QE_MODEL="$MODEL" PROMPT_TOKENS=4000 GEN=128 RUNS=2 PORT=8095 OUT="$M/bench.json" ./bench.sh
pkill -f "build/qe-server -m $MODEL --port 8095" 2>/dev/null  # in case the time limit stopped bench.sh first
tail -12 "$M/bench.txt" | tee -a "$LOG"; grep -h "memory plan\|expert cache" results/bench_server.log 2>/dev/null | head -2 | tee -a "$LOG"

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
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
def tps(n): return (jget(n) or {}).get("decode_tps", 0)
def ptps(n): return (jget(n) or {}).get("prefill_tps", 0)
def grepf(n, key):
    try: return [l.strip() for l in open(os.path.join(m, n), errors="replace") if key in l]
    except OSError: return []
p64 = jget("p64") or {}
names = [f for f in os.listdir(m) if f.endswith(".txt") and os.path.exists(os.path.join(m, f + ".err"))]
rs = [(rss(f[:-4]) or 0, f[:-4]) for f in names]
print("ROUND 51 (FINAL, M6 + agents), true defaults unless named")
print("TARGETS at 64k context:")
print("  decode > 30 t/s: real text at 64k depth %.1f / %.1f t/s (two runs; round 50: 21.4 / 21.7 at 384 tokens; round 44: 24.9); after a real 60k prompt %s; after a real 16k prompt %.1f t/s"
      % (tps("f64_def"), tps("f64_def2"), ("%.1f t/s" % p64.get("decode_tps", 0)) if p64 else "no result", tps("r16")))
print("  prompt > 600 t/s: 60k %.0f t/s; 16k %.0f; 2.5k %.0f" % (p64.get("prefill_tps", 0), ptps("r16"), ptps("p2k")))
print("  agent turn first token < 3 s (MoEShift ~3 s): " + ("; ".join("+%d new: %.2f s, then %.1f t/s" % (f["new"], f["ttft_s"], f["decode_tps"]) for f in p64.get("follow", [])) or "no result"))
pk = [r for r in rs if r[0]]
print("  peak RSS < 10 GB: 60k run %.2f GB; worst of all runs %.2f GB (%s)" % (rss("p64") or 0, max(pk)[0] if pk else 0, max(pk)[1] if pk else "?"))
for l in (grepf("p64.txt.err", "memory plan") or grepf("ppl.txt.err", "memory plan"))[:1]: print("  " + l[:260])
try:
    d = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{")))
    print("quality: eval text %d tokens, mean nll %.4f, ppl %.2f (round 43/44: 1.0082, 2.74)" % (d["scored"], d["mean_nll"], d["ppl"]))
except Exception as e: print("quality: no ppl result (%s)" % e)
print("64k real text, per variant:")
for n, lab in (("f64_def", "defaults (4 guesses)"), ("f64_pk8", "--prefetch-k 8"), ("f64_qos", "--qos 1"), ("f64_k13", "--dec-kernel 13"), ("f64_def2", "defaults again")):
    print("  %-21s %s" % (lab, io(n)))
print("after a real 60k prompt: %s" % io("p64"))
print("after a real 16k prompt: %s; --io-threads 16: %s" % (io("r16"), io("r16_io16")))
print("short decode: %s" % io("decode_0"))
try:
    b = json.load(open(os.path.join(m, "bench.json")))
    for i, r in enumerate(b.get("runs", [])):
        print("server bench run %d: cold %d tokens %.0f t/s (first token %.2f s); warm follow-up first token %.2f s (%s cached); decode %.1f t/s over %s tokens"
              % (i + 1, r.get("cold_prompt_tokens", 0), r.get("cold_prefill_tps", 0), r.get("cold_ttft_s", 0), r.get("warm_ttft_s", 0),
                 r.get("warm_cached_tokens"), r.get("decode_tps", 0), r.get("decode_tokens")))
    print("server bench peak RSS %.2f GB" % b.get("peak_rss_GB", 0))
except Exception as e: print("server bench: no result (%s)" % e)
try:
    for l in open(os.path.join(m, "agent.txt"), errors="replace"):
        if l.startswith(("FAIL", "turns", "test_agent")): print("agent " + l.strip()[:600])
except OSError: print("agent test: no result")
PY
{ echo "--- checks"; grep -E "same ids|ids differ|bit-identical|DIFFER|no comparison" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok|attn_dec1[13]_256" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- server protocol test"; echo "ok $(grep -cE '^ok' "$OUT/server_test.txt" 2>/dev/null), FAIL $(grep -cE '^FAIL' "$OUT/server_test.txt" 2>/dev/null)"
  echo "--- chat template"; tail -1 "$OUT/template_test.txt" 2>/dev/null
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
