#!/bin/bash
# (Held: rename to run_round60.sh in the repo root when the user says the Mac is free. Round 59 was
# stopped early with no summary; this script repeats its checks.)
# Round 60: the GPU runs the shared expert while the host routes a short prompt chunk.
#   - round 58: at each of a short turn's 40 router syncs the GPU went idle and took 1.5 to 2.5 ms to
#     start the next buffer. --prefill-overlap 1 queues the shared expert before the sync (as decode
#     does), so the GPU is still busy when the routed experts arrive. Same kernels, same inputs.
#   - OpenBot and 16k agent turns: defaults against --prefill-overlap 1; ids compared
#   - 64k decode with --gr-upmix 1: gate, up GEMV and mix of each gated-residual read in one launch
#     plus --pair-gemv 1: routers, shared gate/up, combine + shared add as one launch each (about 280 fewer
#     dependent launches a token; same logits on the shim); choices compared
#   - a kernel profile of a 20-token turn at 16k (where its 0.4 to 0.5 s of device time goes)
#   - busy processes named in full, 64k decode first and last
#
#   ./run_round60.sh /path/to/model-00001-of-00002.gguf
#
# About 20 minutes, an estimate; every step has a hard limit and the run stops starting steps after
# 35 minutes. Output: results/round60_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 4,18p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round60_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
LIVE="$OUT/live.txt"; : >"$LIVE"; ln -sfn "$(basename "$OUT")/live.txt" results/live.txt
BUDGET_GB=${BUDGET_GB:-10}
GEN=64
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
T_END=$(( $(date +%s) + ${DEADLINE_S:-1800} ))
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

PO="--prefill-overlap 1"
step "busy processes before the run"
ps -Ao pid,%cpu,rss,comm -r 2>/dev/null | head -8 >"$OUT/ps_start.txt"; cat "$OUT/ps_start.txt" >>"$LOG"
step "64k depth decode, 384 tokens of real text, first thing (round 57: 20.9 to 21.1)"
pmset -g therm 2>/dev/null | grep -iE "limit|warning" | head -3 >"$OUT/therm_start.txt"
f64 f64_a

PS="$OUT/prefix_store"
srv() { local n=$1; shift; $TIMECMD ./build/qe-server -m "$MODEL" --port 8096 --prefix-dir "$PS" --request-log "$M/$n.reqlog" "$@" >"$M/$n.log" 2>"$M/$n.err" &
  SPID=$!; for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8096/health >/dev/null 2>&1 && break; sleep 1; done; }
srv_stop() { local port=${1:-8096}
  pkill -INT -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 40); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  pkill -9 -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 10); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  kill -9 $SPID 2>/dev/null; sleep 1; }
ob() { local n=$1; shift; rm -rf "$PS"; srv "${n}_server" "$@"
  limit 600 "$M/$n.txt" python3 tests/test_openbot.py --url http://127.0.0.1:8096 --sys-tokens 20000 --think 128 --max-tokens 400 --pause 2 --json "$M/$n.json"
  srv_stop; grep -E "^ok|^FAIL|^test_openbot" "$M/$n.txt" | cut -c1-200 | tee -a "$LOG"; rm -rf "$PS"; }
step "OpenBot-shaped agent traffic: defaults"
ob ob_base
step "OpenBot: --prefill-overlap 1 (shared expert while the host routes)"
ob ob_po $PO

outcmp() { python3 - "$M/$1.txt" "$M/$2.txt" "$3" <<'PYC' | tee -a "$LOG"
import sys
def outs(p):
    try: return [l.strip() for l in open(p, errors="replace") if l.startswith("[")]
    except OSError: return []
a, b = outs(sys.argv[1]), outs(sys.argv[2])
if not a or not b: print("%s: no comparison" % sys.argv[3])
else:
    d = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
    print("%s: %s" % (sys.argv[3], "same ids (%d replies)" % len(a) if not d and len(a) == len(b) else "ids differ in reply %s of %d" % (d[0] if d else min(len(a), len(b)), len(a))))
PYC
}
a16() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 64 $G --follow-new 30,300,20,20,20 --follow-pause 2 --json "$M/$n.json" --live "$LIVE" --live-title $n "$@"
  grep -E "^follow-up turn" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
step "agent turns after a real 16k prompt (+30, +300, three +20 new): defaults, overlap, defaults again"
a16 a16_base
a16 a16_po $PO
a16 a16_again
outcmp a16_base a16_po "16k agent turns, defaults vs --prefill-overlap 1"
outcmp a16_base a16_again "16k agent turns, defaults run twice"

FL="--gr-upmix 1 --pair-gemv 1"
step "64k depth decode with $FL (about 280 fewer dependent launches a token)"
f64 f64_um $FL
outcmp f64_a f64_um "64k decode choices, defaults vs $FL"

step "kernel profile of a 20-token agent turn after a real 16k prompt (one command buffer per kernel)"
limit 400 "$M/prof_turn.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 16 $G --follow-new 20 --profile-prefill --json "$M/prof_turn.json"
grep -E "^follow-up turn" "$M/prof_turn.txt.err" | tail -1 | tee -a "$LOG"

step "quality: perplexity on the eval text, --prefill-overlap 1 (round 58: ppl 2.74)"
limit 300 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G $PO
grep "^{" "$M/ppl.txt" | tee -a "$LOG"

step "agent test (round 51 checks), --prefill-overlap 1: thinking, tools, reuse"
$TIMECMD ./build/qe-server -m "$MODEL" --port 8097 --no-prefix-store --no-request-log $PO >"$M/agent_server.log" 2>"$M/agent_server.err" &
SPID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8097/health >/dev/null 2>&1 && break; sleep 1; done
limit 300 "$M/agent.txt" python3 tests/test_agent.py --url http://127.0.0.1:8097 --json "$M/agent.json"
srv_stop 8097
grep -E "^FAIL|^test_agent" "$M/agent.txt" | cut -c1-300 | tee -a "$LOG"

step "64k depth decode again, at the end"
ps -Ao pid,%cpu,rss,comm -r 2>/dev/null | head -8 >"$OUT/ps_end.txt"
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
print("ROUND 60 (shared expert while the host routes a short chunk), defaults unless named")
print("64k decode, first:            " + dec("f64_a"))
print("64k decode, at the end:       " + dec("f64_z"))
print("64k decode, fewer launches:   " + dec("f64_um") + "  (--gr-upmix 1 --pair-gemv 1)")
print("targets: 64k decode 30+ t/s (round 57: 21.0, round 58: 20.6)")
for th in ("therm_start.txt", "therm_end.txt"):
    try: print("thermal %s: %s" % (th[6:-4], open(os.path.join(out, th)).read().strip().replace("\n", "; ") or "no warnings"))
    except OSError: pass
for pf in ("ps_start.txt", "ps_end.txt"):
    try: print("busy processes %s: %s" % (pf[3:-4], " | ".join("%s %s%% cpu" % (os.path.basename(l.split(None, 3)[3]) if len(l.split()) > 3 else "?", l.split()[1]) for l in open(os.path.join(out, pf)).read().splitlines()[1:5])))
    except OSError: pass
for name, label in (("ob_base", "defaults"), ("ob_po", "--prefill-overlap 1")):
    d = jget(name)
    if not d: print("OpenBot %s: no result" % label); continue
    print("OpenBot %s (s | new | batch busy devwait gaps/buffers/syncs | one pass):" % label)
    for r in d["rows"]:
        p = r.get("parts", {})
        print("  %-8s %5.2f | new %4s (%s) | %.2f %.2f %.2f %.3f/%d/%d | %s | %3s out %4.1f t/s"
              % (r["req"], r["ttft_s"], r.get("new"), r["source"], p.get("prompt_batch_s", 0), p.get("prompt_device_s", 0),
                 p.get("prompt_device_wait_s", 0), p.get("prompt_device_gap_s", 0), int(p.get("prompt_device_buffers", 0)),
                 int(p.get("prompt_syncs", 0)), "yes" if p.get("prompt_one_pass") else "no", r["out"], r["decode_tps"]))
    bad = [msg for ok, msg in d["checks"] if not ok]
    for msg in bad: print("  FAIL " + msg)
    print("  checks: %d of %d ok" % (len(d["checks"]) - len(bad), len(d["checks"])))
for name in ("a16_base", "a16_po", "a16_again"):
    a = jget(name) or {}
    f = a.get("follow", [])
    print("16k turns %-8s " % name[4:] + ("; ".join("+%d new: %.2f s, then %.1f t/s" % (x["new"], x["ttft_s"], x["decode_tps"]) for x in f) if f else "no result"))
    for x in lines(name + ".txt.err"):
        if x.startswith(("prefill device start-up", "gpu: prompt tail")): print("  " + x[:200])
try:
    t = lines("prof_turn.txt.err")
    i = max(j for j, l in enumerate(t) if l.startswith("device time by kernel during prefill"))
    print("device time by kernel, 20-token turn at 16k (ms per 1000 prompt tokens, share, launches; profile mode):")
    for l in [l for l in t[i + 1:] if l.startswith("  ")][:16]: print("  " + " ".join(l.split()))
except Exception as e: print("turn kernel profile: no result (%s)" % e)
try:
    q = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{")))
    print("quality (overlap on): mean nll %.4f, ppl %.2f (round 58: 1.0082, 2.74)" % (q["mean_nll"], q["ppl"]))
except Exception as e: print("quality: no ppl result (%s)" % e)
print("peak RSS: OpenBot server %.2f GB, agent test server %.2f GB, 64k decode %.2f GB (target under 10)" % (rss("ob_base_server.err") or 0, rss("agent_server.err") or 0, rss("f64_a.txt.err") or 0))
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
