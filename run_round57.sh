#!/bin/bash
# Round 57: where a short agent turn's second goes, and whether the 64k decode drop (round 56:
# 21.6 t/s, device busy 35.6 ms against 32.0 in round 55) is the code or the machine.
#   - new: device start-up gaps (GPU idle from hand-over to start) per prompt and per decode token
#   - 64k decode first (machine fresh), with prefill spin on and off, and again at the end
#   - OpenBot with the next turn's opening tokens fed while the agent works (round 56 change)
#   - test servers no longer write to the user's request log
#
#   ./run_round57.sh /path/to/model-00001-of-00002.gguf
#
# About 18 minutes, an estimate; every step has a hard limit and the run stops starting steps after
# 30 minutes. Output: results/round57_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,15p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round57_${HOST}_${TS}"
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
  grep -E "maximum resident|real" "$o.err" | tail -2 >>"$LOG"; echo "  -> exit $rc ($(basename "$o"): $(echo "$*" | cut -c1-120))" | tee -a "$LOG"; return 0; }

step "system"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null; git log --oneline 2>/dev/null | head -3; } >"$OUT/system.txt" 2>&1
cat "$OUT/system.txt" >>"$LOG"
step "build"
limit 600 "$OUT/make.txt" make -j8
step "GPU kernels (correctness)"
limit 180 "$OUT/gpu_test.txt" ./build/qe-gpu test --json "$OUT/gpu_test.json"
grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -10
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
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    print("%s: %s" % (sys.argv[3], "same ids (%d tokens)" % len(a) if a == b else "ids differ from token %s of %d" % (k, len(a))))
except Exception as e: print("%s: no comparison (%s)" % (sys.argv[3], e))
PYC
}
lgcmp() { if [ -s "$M/$1.bin" ] && cmp -s "$M/$1.bin" "$M/$2.bin"; then echo "$3: logits bit-identical ($(wc -c <"$M/$1.bin") bytes)" | tee -a "$LOG"
  else echo "$3: logits DIFFER or missing" | tee -a "$LOG"; fi; }

f64() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n 384 $G --fake-past 64000 --force-file "$OUT/force.txt" --json "$M/$n.json" --live "$LIVE" --live-title "$n" "$@"
  grep -E "^decode time|^decode device start-up" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }

step "64k depth decode, 384 tokens of real text, first thing (round 55: 23.1, round 56: 21.6)"
pmset -g therm 2>/dev/null | grep -iE "limit|warning" | head -3 >"$OUT/therm_start.txt"
f64 f64_a
step "64k depth decode with --prefill-spin 0 (rules the round 56 change in or out)"
f64 f64_s0 --prefill-spin 0
idcmp f64_a f64_s0 "64k decode, prefill spin on vs off"

step "OpenBot-shaped agent traffic (defaults), fresh prefix store"
PS="$OUT/prefix_store"; rm -rf "$PS"
srv() { local n=$1; shift; $TIMECMD ./build/qe-server -m "$MODEL" --port 8096 --prefix-dir "$PS" --request-log "$M/$n.reqlog" "$@" >"$M/$n.log" 2>"$M/$n.err" &
  SPID=$!; for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8096/health >/dev/null 2>&1 && break; sleep 1; done; }
srv_stop() { local port=${1:-8096}
  pkill -INT -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 40); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  pkill -9 -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 10); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  kill -9 $SPID 2>/dev/null; sleep 1; }
srv openbot_server
limit 720 "$M/openbot.txt" python3 tests/test_openbot.py --url http://127.0.0.1:8096 --sys-tokens 20000 --think 128 --max-tokens 400 --pause 2 --json "$M/openbot.json"
srv_stop
grep -E "^ok|^FAIL|^test_openbot" "$M/openbot.txt" | cut -c1-200 | tee -a "$LOG"
rm -rf "$PS"

step "agent turns after a real 16k prompt (+30, +300 new), with the prompt time split"
limit 300 "$M/a16.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 64 $G --follow-new 30,300 --follow-pause 2 --json "$M/a16.json" --live "$LIVE" --live-title a16
grep -E "^prefill|^follow-up turn" "$M/a16.txt.err" | tail -6 | tee -a "$LOG"

step "quality: perplexity on the eval text (round 56: ppl 2.74)"
limit 300 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
grep "^{" "$M/ppl.txt" | tee -a "$LOG"

step "agent test (round 51 checks): thinking, tools, reuse"
$TIMECMD ./build/qe-server -m "$MODEL" --port 8097 --no-prefix-store --no-request-log >"$M/agent_server.log" 2>"$M/agent_server.err" &
SPID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8097/health >/dev/null 2>&1 && break; sleep 1; done
limit 300 "$M/agent.txt" python3 tests/test_agent.py --url http://127.0.0.1:8097 --json "$M/agent.json"
srv_stop 8097
grep -E "^FAIL|^test_agent" "$M/agent.txt" | cut -c1-300 | tee -a "$LOG"

step "64k depth decode again, at the end (warm machine)"
f64 f64_z
pmset -g therm 2>/dev/null | grep -iE "limit|warning" | head -3 >"$OUT/therm_end.txt"

step "summary"
python3 - "$OUT" <<'PY2' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, re, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def rss(n):
    try:
        for ln in open(os.path.join(m, n), errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
def lines(n):
    try: return open(os.path.join(m, n), errors="replace").read().splitlines()
    except OSError: return []
def dec(n):
    d = jget(n) or {}
    t = lines(n + ".txt.err")
    l = [x for x in t if x.startswith("decode time per token")]
    g = re.search(r"per token: ([\d.]+) ms.*blocked on device ([\d.]+) \(device busy ([\d.]+).*expert reads ([\d.]+) \+ other host work ([\d.]+); ([\d.]+) kernel launches, ([\d.]+) syncs", l[-1]) if l else None
    gp = [x for x in t if x.startswith("decode device start-up gaps")]
    gg = re.search(r"gaps: ([\d.]+) ms per token over ([\d.]+) command", gp[-1]) if gp else None
    s = "%.1f t/s" % d.get("decode_tps", 0)
    if g: s += " | %s ms: device wait %s (busy %s), reads %s, host %s | %s launches, %s syncs" % g.groups()
    if gg: s += " | start-up gaps %s ms over %s buffers a token" % gg.groups()
    return s
print("ROUND 57 (where a short agent turn's time goes; is the 64k decode drop the code or the machine), defaults unless named")
print("64k decode, first:            " + dec("f64_a"))
print("64k decode, prefill spin 0:   " + dec("f64_s0"))
print("64k decode, at the end:       " + dec("f64_z"))
print("targets: 64k decode 30+ t/s (round 55: 23.1, round 56: 21.6)")
for th in ("therm_start.txt", "therm_end.txt"):
    try: print("thermal %s: %s" % (th[6:-4], open(os.path.join(out, th)).read().strip().replace("\n", "; ") or "no warnings"))
    except OSError: pass
d = jget("openbot")
if not d: print("OpenBot: no result")
else:
    print("OpenBot (s; server parts: batch, device busy, host waits on device, start-up gaps / buffers / syncs, reads waited, first token):")
    for r in d["rows"]:
        p = r.get("parts", {})
        print("  %-8s %5.2f | new %4s (%s) | batch %.2f busy %.2f devwait %.2f gaps %.3f/%d/%d reads %.2f first %.2f | %3s out %4.1f t/s"
              % (r["req"], r["ttft_s"], r.get("new"), r["source"], p.get("prompt_batch_s", 0), p.get("prompt_device_s", 0),
                 p.get("prompt_device_wait_s", 0), p.get("prompt_device_gap_s", 0), int(p.get("prompt_device_buffers", 0)),
                 int(p.get("prompt_syncs", 0)), r.get("expert_wait_s", 0), p.get("first_token_s", 0), r["out"], r["decode_tps"]))
    for ok, msg in d["checks"]:
        if not ok: print("  FAIL " + msg)
    print("  checks: %d of %d ok" % (sum(1 for ok, _ in d["checks"] if ok), len(d["checks"])))
    fed = [x for x in lines("openbot_server.err") if "fed the next turn" in x]
    print("  next-turn tokens fed while idle: %d times; last: %s" % (len(fed), fed[-1][13:100] if fed else "none"))
a = jget("a16") or {}
f = a.get("follow", [])
print("agent turns after 16k: " + ("; ".join("+%d new: %.2f s (reads %.2f s), then %.1f t/s" % (x["new"], x["ttft_s"], x.get("io_s", 0), x["decode_tps"]) for x in f) if f else "no result"))
for x in lines("a16.txt.err"):
    if x.startswith(("prefill time", "prefill device start-up")): print("  " + x[:230])
try:
    q = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{")))
    print("quality: mean nll %.4f, ppl %.2f (round 56: 1.0082, 2.74)" % (q["mean_nll"], q["ppl"]))
except Exception as e: print("quality: no ppl result (%s)" % e)
print("peak RSS: OpenBot server %.2f GB, agent test server %.2f GB, 64k decode %.2f GB (target under 10)" % (rss("openbot_server.err") or 0, rss("agent_server.err") or 0, rss("f64_a.txt.err") or 0))
for l in lines("agent.txt"):
    if l.startswith(("FAIL", "test_agent")): print("agent " + l.strip()[:300])
PY2
{ echo "--- checks"; grep -E "same ids|ids differ|no comparison" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- server protocol test"; echo "ok $(grep -cE '^ok' "$OUT/server_test.txt" 2>/dev/null), FAIL $(grep -cE '^FAIL' "$OUT/server_test.txt" 2>/dev/null)"
  echo "--- steps that failed"; grep -E "exit [1-9]" "$LOG" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err "$M"/*.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back, whole: $(pwd)/$OUT/summary.txt"
