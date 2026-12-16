#!/bin/bash
# Round 55: near-instant agent turns. Same lossless rules.
#   - idle read-ahead (--idle-advise-mb N): between requests the server asks macOS to read the
#     experts the recent prompts used most, and that are not in a slot, into its file cache
#     (F_RDADVISE). The next turn's missing experts then come from memory, not the SSD. It costs no
#     process memory, evicts no slot and does not touch the model state, so outputs cannot change.
#     OpenBot traffic with a 2 s pause between requests (a tool runs, a person types): off, then on.
#   - the same on agent turns after 16k and 60k prompts (--follow-pause 2).
#   - each idle gap prints how much of the missing experts the OS file cache held before and after.
#
#   ./run_round55.sh /path/to/model-00001-of-00002.gguf
#
# About 25 minutes, an estimate; every step has a hard limit and the run stops starting steps after
# 35 minutes. Output: results/round55_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,15p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round55_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
LIVE="$OUT/live.txt"; : >"$LIVE"; ln -sfn "$(basename "$OUT")/live.txt" results/live.txt
BUDGET_GB=${BUDGET_GB:-10}
GEN=64
step() { echo; echo "===== $* =====" | tee -a "$LOG"; }
TIMECMD=""; [ "$(uname)" = Darwin ] && TIMECMD="/usr/bin/time -l"
T_END=$(( $(date +%s) + ${DEADLINE_S:-2100} ))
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

step "prefix store on the real model: restored logits vs computed (bit for bit)"
limit 300 "$M/prefix_test.txt" ./build/qe prefix-test "$MODEL" $G --tokens 3000 --prefix-dir "$OUT/pt_store"
grep "^{" "$M/prefix_test.txt" | tee -a "$LOG"; grep "^prefix-test" "$M/prefix_test.txt.err" | tee -a "$LOG"
rm -rf "$OUT/pt_store"

step "OpenBot-shaped agent traffic: qe-server with its defaults and a fresh prefix store"
PS="$OUT/prefix_store"; rm -rf "$PS"
srv() { local n=$1; shift; $TIMECMD ./build/qe-server -m "$MODEL" --port 8096 --prefix-dir "$PS" --log-requests "$OUT/requests" "$@" >"$M/$n.log" 2>"$M/$n.err" &
  SPID=$!; for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8096/health >/dev/null 2>&1 && break; sleep 1; done; }
srv_stop() { local port=${1:-8096}  # under /usr/bin/time, SPID is time's: stop only the server (its command line starts with
  # ./build/qe-server; time's starts with /usr/bin/time), so time lives on and prints the peak (round 52 killed time too)
  pkill -INT -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 40); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  pkill -9 -f "^\./build/qe-server -m .* --port $port" 2>/dev/null; for _ in $(seq 1 10); do kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
  kill -9 $SPID 2>/dev/null; sleep 1; }
srv openbot_server --idle-advise-mb 0
limit 720 "$M/openbot.txt" python3 tests/test_openbot.py --url http://127.0.0.1:8096 --sys-tokens 20000 --think 128 --max-tokens 400 --pause 2 --json "$M/openbot.json"
srv_stop
grep -E "first token|^ok|^FAIL|^test_openbot" "$M/openbot.txt" | cut -c1-240 | tee -a "$LOG"

step "OpenBot again with idle read-ahead 2048 MB (fresh prefix store, same 2 s pauses)"
PS="$OUT/prefix_store2"; rm -rf "$PS"
vm_stat >"$OUT/vm_before.txt" 2>/dev/null
srv openbot_adv --idle-advise-mb 2048
limit 720 "$M/openbot_adv.txt" python3 tests/test_openbot.py --url http://127.0.0.1:8096 --sys-tokens 20000 --think 128 --max-tokens 400 --pause 2 --json "$M/openbot_adv.json"
vm_stat >"$OUT/vm_after.txt" 2>/dev/null
srv_stop
grep -E "first token|^ok|^FAIL|^test_openbot" "$M/openbot_adv.txt" | cut -c1-240 | tee -a "$LOG"
grep "idle read-ahead" "$M/openbot_adv.err" | head -20 | tee -a "$LOG"

step "OpenBot after a server restart: a new chat (the shared prefix from the SSD), idle read-ahead 2048 MB"
srv openbot_server2 --idle-advise-mb 2048
limit 240 "$M/openbot2.txt" python3 tests/test_openbot.py --url http://127.0.0.1:8096 --sys-tokens 20000 --think 128 --max-tokens 400 --pause 2 --phase restart --json "$M/openbot2.json"
srv_stop
grep -E "first token|^ok|^FAIL|^test_openbot" "$M/openbot2.txt" | cut -c1-240 | tee -a "$LOG"
grep -h "qe-server\] prompt\|prefix store\|departs\|extends the live\|kept .* live" "$M/openbot_server.err" "$M/openbot_adv.err" "$M/openbot_server2.err" 2>/dev/null | cut -c1-300 >"$OUT/server_lines.txt"
rm -rf "$OUT/requests"

step "agent turns after a real 16k prompt (+30, +300 new), a 2 s pause before each: idle read-ahead off, then 2048 MB"
a16() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 64 $G --follow-new 30,300 --follow-pause 2 "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^follow-up turn|^idle read-ahead" "$M/$n.txt.err" | tail -5 | tee -a "$LOG"; }
a16 a16_a0 --idle-advise-mb 0
a16 a16_a1 --idle-advise-mb 2048
idcmp a16_a1 a16_a0 "16k agent turns, idle read-ahead on vs off"

if [ "${SKIP64:-0}" != 1 ]; then
  step "real 60k prompt (defaults), 256 tokens, agent turns of 300 and 2000 new tokens after a 2 s pause with idle read-ahead 2048 MB"
  limit 420 "$M/p64.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 256 $G --follow-new 300,2000 --follow-pause 2 --idle-advise-mb 2048 --json "$M/p64.json" --live "$LIVE" --live-title p64
  grep -E "^prefill|^decode time|^follow-up turn|warmed|^idle read-ahead" "$M/p64.txt.err" | tail -9 | tee -a "$LOG"
fi

step "64k depth decode, 512 tokens of real text (defaults; round 51: 22.9 / 23.3 t/s)"
limit 300 "$M/f64_def.txt" ./build/qe run "$MODEL" -p "$P0" -n 512 $G --fake-past 64000 --force-file "$OUT/force.txt" --json "$M/f64_def.json" --live "$LIVE" --live-title f64_def
grep -E "^decode time|^after decode" "$M/f64_def.txt.err" | tail -2 | tee -a "$LOG"

step "64k depth decode with a 6.5 GB expert cache (default 7.0; round 54: 7.5 GB was slower, 20.7 vs 22.9), 256 tokens of real text"
limit 240 "$M/f64_c65.txt" ./build/qe run "$MODEL" -p "$P0" -n 256 $G --fake-past 64000 --force-file "$OUT/force.txt" --expert-cache-gb 6.5 --json "$M/f64_c65.json" --live "$LIVE" --live-title f64_c65
grep -E "^decode time|^after decode" "$M/f64_c65.txt.err" | tail -2 | tee -a "$LOG"
idcmp f64_def f64_c65 "64k decode, cache 7.0 vs 6.5 GB (first 256)"

step "quality: perplexity on the eval text (defaults; round 51: nll 1.0082, ppl 2.74)"
limit 300 "$M/ppl.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
grep "^{" "$M/ppl.txt" | tee -a "$LOG"

step "agent test (round 51 checks): thinking, tools, reuse"
$TIMECMD ./build/qe-server -m "$MODEL" --port 8097 --no-prefix-store >"$M/agent_server.log" 2>"$M/agent_server.err" &
SPID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8097/health >/dev/null 2>&1 && break; sleep 1; done
limit 300 "$M/agent.txt" python3 tests/test_agent.py --url http://127.0.0.1:8097 --json "$M/agent.json"
srv_stop 8097
grep -E "^FAIL|^test_agent" "$M/agent.txt" | cut -c1-300 | tee -a "$LOG"

step "summary"
python3 - "$OUT" <<'PY2' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def rss(n):
    try:
        for ln in open(os.path.join(m, n), errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
def tps(n): return (jget(n) or {}).get("decode_tps", 0)
def turns(n):
    d = jget(n) or {}
    f = d.get("follow", [])
    return ("prompt %.0f t/s; " % d.get("prefill_tps", 0) + "; ".join("+%d new: %.2f s (expert waits %.2f s incl. decode), then %.1f t/s" % (x["new"], x["ttft_s"], x.get("io_s", 0), x["decode_tps"]) for x in f)) if f else "no result"
def dec(n):
    try: t = open(os.path.join(m, n + ".txt.err"), errors="replace").read().splitlines()
    except OSError: return ""
    l = [x for x in t if x.startswith("decode time per token")]
    if not l: return ""
    import re
    g = re.search(r"per token: ([\d.]+) ms.*device busy ([\d.]+).*expert reads ([\d.]+)", l[-1])
    return " (%s ms a token, device busy %s, expert reads %s)" % g.groups() if g else ""
print("ROUND 55 (idle read-ahead between requests), defaults unless named")
p64 = jget("p64") or {}
print("decode at 64k depth (real text): %.1f t/s%s (round 54: 22.9)" % (tps("f64_def"), dec("f64_def")))
for n in ("f64_def", "f64_c65", "p64"):
    try: print("  %s %s" % (n, next(l.strip() for l in open(os.path.join(m, n + ".txt.err"), errors="replace") if l.startswith("after decode"))))
    except Exception: pass
print("  6.5 GB expert cache: %.1f t/s%s, peak %.2f GB (round 54: 7.5 GB 20.7 t/s, reads 12.48 ms)" % (tps("f64_c65"), dec("f64_c65"), rss("f64_c65.txt.err") or 0))
print("decode after a real 60k prompt (cache fill now default): %.1f t/s%s (round 54: 20.7)" % (p64.get("decode_tps", 0), dec("p64")))
print("prompt: 60k %.0f t/s (round 54: 406); 16k %.0f t/s (round 54: 556)" % (p64.get("prefill_tps", 0), (jget("a16_a0") or {}).get("prefill_tps", 0)))
print("agent turns after 16k, 2 s pause, idle read-ahead off: " + turns("a16_a0"))
print("agent turns after 16k, 2 s pause, idle read-ahead 2048 MB: " + turns("a16_a1"))
print("agent turns after 60k, 2 s pause, idle read-ahead 2048 MB (round 54 no pause: +300 2.97 s, +2000 7.74 s): " + turns("p64"))
def idle_lines(n, k=4):
    try: return [l.strip() for l in open(os.path.join(m, n), errors="replace") if l.startswith("idle read-ahead")][:k]
    except OSError: return []
for n in ("a16_a1.txt.err", "p64.txt.err", "openbot_adv.err"):
    for l in idle_lines(n): print("  %s: %s" % (n.split(".")[0], l[16:260]))
try:
    d = json.loads(next(l for l in open(os.path.join(m, "ppl.txt")) if l.startswith("{")))
    print("quality: eval text %d tokens, mean nll %.4f, ppl %.2f (round 51: 1.0082, 2.74)" % (d["scored"], d["mean_nll"], d["ppl"]))
except Exception as e: print("quality: no ppl result (%s)" % e)
try: print("prefix store, real model: " + next(l for l in open(os.path.join(m, "prefix_test.txt")) if l.startswith("{")).strip())
except Exception as e: print("prefix store test: no result (%s)" % e)
for f, lab in (("openbot", "OpenBot test, 2 s pauses, idle read-ahead off"), ("openbot_adv", "OpenBot test, 2 s pauses, idle read-ahead 2048 MB"), ("openbot2", "OpenBot after restart, idle read-ahead 2048 MB")):
    d = jget(f)
    if not d: print(lab + ": no result"); continue
    print(lab + ":")
    for r in d["rows"]:
        p = r.get("parts", {})
        print("  %-8s %5.2f s | prompt %5s, cached %5s (%s), new %4s | experts %4d MB, waited %.2f s | %3s out %4.1f t/s%s | parse %.2f tok %.2f batch %.2f last %.2f ckpt %.2f dev %.2f devwait %.2f store %.2f/%.2f first %.2f"
              % (r["req"], r["ttft_s"], r["prompt"], r["cached"], r["source"], r.get("new"), r.get("expert_mb", 0), r.get("expert_wait_s", 0),
                 r["out"], r["decode_tps"], (" " + "+".join(r["calls"])) if r["calls"] else "",
                 p.get("queue_s", 0), p.get("tokenize_s", 0), p.get("prompt_batch_s", 0), p.get("prompt_last_s", 0), p.get("checkpoint_s", 0),
                 p.get("prompt_device_s", 0), p.get("prompt_device_wait_s", 0), p.get("store_restore_s", 0), p.get("store_save_s", 0), p.get("first_token_s", 0)))
    for ok, msg in d["checks"]: print("  %s %s" % ("ok  " if ok else "FAIL", msg))
print("peak RSS: server (OpenBot) %.2f GB, with idle read-ahead %.2f GB, after restart %.2f GB, agent test server %.2f GB; 60k run %.2f GB; 64k decode %.2f GB" % (rss("openbot_server.err") or 0, rss("openbot_adv.err") or 0, rss("openbot_server2.err") or 0, rss("agent_server.err") or 0, rss("p64.txt.err") or 0, rss("f64_def.txt.err") or 0))
try:
    for l in open(os.path.join(m, "agent.txt"), errors="replace"):
        if l.startswith(("FAIL", "test_agent")): print("agent " + l.strip()[:300])
except OSError: print("agent test: no result")
PY2
{ echo "--- checks"; grep -E "same ids|ids differ|no comparison" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|all ok" "$OUT/gpu_test.txt" 2>/dev/null | head -5
  echo "--- memory (vm_stat before / after the read-ahead OpenBot run)"; for f in vm_before vm_after; do grep -E "Pages free|File-backed|Pages purgeable|Pageouts|Swapouts" "$OUT/$f.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; echo; done
  echo "--- server protocol test"; echo "ok $(grep -cE '^ok' "$OUT/server_test.txt" 2>/dev/null), FAIL $(grep -cE '^FAIL' "$OUT/server_test.txt" 2>/dev/null)"
  echo "--- chat template"; tail -1 "$OUT/template_test.txt" 2>/dev/null
  echo "--- server lines (departure points)"; grep -oE "departs[^|]*|extends the live[^|]*|kept [0-9]+ live[^|]*" "$OUT/server_lines.txt" 2>/dev/null | cut -c1-160 | head -30
  echo "--- steps that failed"; grep -E "exit [1-9]" "$LOG" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err "$M"/*.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
