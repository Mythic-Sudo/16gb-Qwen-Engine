#!/bin/bash
# Round 48: round 47 cut to about 13 minutes, every step under a hard time limit (round 45 spent
# hours in one cache simulation). Same questions as rounds 46 and 47, fewer repeats.
# Round 47's text:
# Round 46's text, kept as it stands:
# Reading so far: after a real prompt, decode has about 25 expert misses per token (16.7 t/s after
#   a real 60k prompt with a 6.5 GB cache and the OS file cache bypassed), while real text on a fake
#   64k cache settles near 4. The scripts since round 34 bypass the OS file cache; the engine's own
#   default reads through it. A miss served from the file cache is a copy from RAM, and file cache
#   is reclaimable memory outside the process (peak RSS does not count it).
# New in round 46:
#   Tests on a real 16k prompt then 512 tokens of real text, with the OS file cache on: 6.5 GB and
#   5.5 GB of our own cache, each run twice (the second run starts with the file cache the first
#   left, as a long-running server would).
#   A real 60k prompt with the file cache on, then 512 tokens and two agent turns (round 44 had
#   16.7 t/s and 3.05 / 7.69 s with it bypassed).
#   Speculative verify passes keep the delta-net state after each token on the device
#   (--spec-keep 1, default): a rejected draft costs one state copy instead of a host snapshot
#   before the pass and a second pass after it. Timed with listed drafts at 64k depth.
#   --trace now records decode tokens only (round 45's traced run went through its 16k prompt token
#   by token); --trace-prompt keeps the old behaviour.
#   Forced text may take drafts now: a 16k real prompt with one draft per pass from the forced text
#   itself (right where the model would choose the text), kept state vs re-run: speculative timing
#   on a real context with real expert misses.
#
# New in round 47:
#   qe mtp-test on the eval text: how often each of 14 readings of the draft block's wiring picks the
#   model's next-next token, and the same with the draft's choice cut to the first N token ids (a
#   smaller draft head reads a fraction of the 417 MB output matrix). Main model on Metal, drafts on
#   the CPU. About 2 to 4 minutes, an estimate.
#
#   ./run_round48.sh /path/to/model-00001-of-00002.gguf
#
# About 13 minutes, an estimate; every step has a hard limit. SKIP64=1 skips the real 60k prompt.
# Output: results/round46_<host>_<time>/summary.txt (paste that file back).
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,40p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round48_${HOST}_${TS}"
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


EC65="--no-page-cache --expert-cache-gb 6.5"
BASE="$EC65"; BASE7="--no-page-cache --expert-cache-gb 7.0"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
./build/qe tokenize "$MODEL" - <"$OUT/long_prompt.txt" >"$OUT/long_ids_all.txt" 2>"$OUT/long_tok.err"
python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); f = ids[20000:20512]; open(sys.argv[2], 'w').write(','.join(map(str, f))); print('  forced real text: %d tokens' % len(f))" "$OUT/long_ids_all.txt" "$OUT/force.txt" | tee -a "$LOG"

python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, ids[:16000]))); print('  16k prompt: %d tokens' % min(len(ids), 16000))" "$OUT/long_ids_all.txt" "$OUT/ids16k.txt" | tee -a "$LOG"

PC65="--expert-cache-gb 6.5"; PC55="--expert-cache-gb 5.5"
step "short decode"
dec decode_0 180 $GEN "$P0" $BASE
dec decode_0_pc 180 $GEN "$P0" $PC65; same decode_0 decode_0_pc "short decode, OS file cache on vs bypassed"

step "real 16k prompt, then 512 tokens of real text fed in order"
r16() { local n=$1; shift
  limit 300 "$M/$n.txt" ./build/qe run "$MODEL" --ids-file "$OUT/ids16k.txt" -n 512 --spec ${SPEC:-0} $G --force-file "$OUT/force.txt" "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time|recall" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
vm_stat >"$OUT/vm_stat_r16_start.txt" 2>&1
r16 r16_base $BASE --trace "$M/trace_r16.txt"
r16 r16_pc $PC65; idcmp r16_base r16_pc "16k real, OS file cache on vs bypassed"
r16 r16_pc_b $PC65; idcmp r16_base r16_pc_b "16k real, OS file cache on, second run"
r16 r16_pc55_b $PC55; idcmp r16_base r16_pc55_b "16k real, 5.5 GB + OS file cache, second run"
vm_stat >"$OUT/vm_stat_r16_end.txt" 2>&1
step "real 16k prompt, 512 forced tokens, one draft per pass from the forced text (right when the model's choice is the text's)"
python3 -c "import sys; a = open(sys.argv[1]).read().strip(); b = open(sys.argv[2]).read().strip(); open(sys.argv[3], 'w').write(a + ',' + b)" "$OUT/ids16k.txt" "$OUT/force.txt" "$OUT/oracle16.txt"
SPEC=1 r16 r16_s1 $BASE --draft-oracle-file "$OUT/oracle16.txt"; idcmp r16_base r16_s1 "16k real, one draft (kept state) vs none"

step "one-draft speculative decoding at 64k depth, drafts from a list, kept state vs re-run"
dec o64_base 300 256 "$P0" --fake-past 64000 $BASE
python3 -c "import json, sys; d = json.load(open(sys.argv[1])); open(sys.argv[2], 'w').write(','.join(map(str, d['prompt'] + d['output'])))" "$M/o64_base.json" "$OUT/oracle.txt" 2>>"$LOG"
o64() { local n=$1 a=$2; shift 2
  limit 240 "$M/$n.txt" ./build/qe run "$MODEL" -p "$P0" -n 256 --spec 1 $G --fake-past 64000 $BASE --draft-oracle-file "$OUT/oracle.txt" --oracle-acc $a "$@" --json "$M/$n.json"
  grep -E "^decode time|^speculative" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"
  idcmp o64_base $n "64k, one draft at about $a right ($*) vs no drafts"; }
o64 o64_k45 0.45
o64 o64_r45 0.45 --spec-keep 0
o64 o64_k100 1

step "draft block (MTP) agreement, 14 readings, vocabulary cuts"
limit 420 "$M/mtp_test.txt" ./build/qe mtp-test "$MODEL" --file "$TEXT" -n 160 $G $BASE --vocab-cuts 8192,16384,32768,65536
grep -E "^mtp " "$M/mtp_test.txt.err" | head -20 | tee -a "$LOG"

step "cache policy simulation on the recorded decode routing (simulated numbers, SSD 3 GB/s model)"
make -s build/cache_sim >>"$LOG" 2>&1
if [ -x build/cache_sim ] && [ -s "$M/trace_r16.txt" ]; then
  for gb in 6.5 7.3; do perl -e 'alarm shift; exec @ARGV' 60 ./build/cache_sim --trace "$M/trace_r16.txt" --expert-mb 1.2 --budget-gb $gb --acc 0.45 --sweep; done >"$OUT/sim.txt" 2>&1
  cat "$OUT/sim.txt" >>"$LOG"
fi

if [ "${SKIP64:-0}" != 1 ]; then
  step "a real 60k prompt with the OS file cache on, then 512 tokens and agent turns"
  python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); open(sys.argv[2], 'w').write((t * 3)[:400000])" "$OUT/long_prompt.txt" "$OUT/prompt64.txt"
  ./build/qe tokenize "$MODEL" - <"$OUT/prompt64.txt" >"$OUT/prompt64_ids_all.txt" 2>"$OUT/prompt64_tok.err"
  python3 -c "import json, sys; ids = json.load(open(sys.argv[1])); n = min(len(ids), 60000); open(sys.argv[2], 'w').write(','.join(map(str, ids[:n]))); print('  64k prompt: %d tokens' % n)" "$OUT/prompt64_ids_all.txt" "$OUT/prompt64_ids.txt" | tee -a "$LOG"
  limit 900 "$M/prefill_64k.txt" ./build/qe run "$MODEL" --ids-file "$OUT/prompt64_ids.txt" -n 512 --spec 0 $G $PC65 --follow-new 300,2000 --json "$M/prefill_64k.json" --live "$LIVE" --live-title prefill_64k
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
def guess2(n):
    d = jget(n) or {}
    return "recall %.3f (k+4 %.3f), guessed reads %d used %d skipped %d" % (d.get("pred_recall_k", 0), d.get("pred_recall_k4", 0),
           d.get("guess_reads", 0), d.get("guess_used", 0), d.get("guess_skipped", 0)) if d else "no result"
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
names = ("r16_base", "r16_pc", "r16_pc_b", "r16_pc55_b")
best = max(((jget(n) or {}).get("decode_tps", 0), n) for n in names)
f64 = jget("prefill_64k") or {}
print("TARGETS (at 64k context)")
print("  decode at 64k over 30 t/s: after a real 60k prompt, file cache on: %s (round 44, bypassed: 16.7)" % io("prefill_64k"))
print("  after a real 16k prompt, real text best %.1f t/s (%s)" % best)
print("  prompt 60k: %.0f t/s (round 44: 406); 16k: %.0f t/s" % (f64.get("prefill_tps", 0), (jget("r16_base") or {}).get("prefill_tps", 0)))
print("  agent turn first token (bar: MoEShift about 3 s; round 44: 3.05 / 7.69 s): " + ("; ".join(
      "+%d new: %.2f s, then %.1f t/s" % (f["new"], f["ttft_s"], f["decode_tps"]) for f in f64.get("follow", [])) or "no result"))
print("  peak RSS: worst %.2f GB" % (max(rs) if rs else 0))
print("round 46: real 16k prompt, then 512 tokens of real text fed in order (windows of 32: ms/busy/reads/misses/guess hits per token)")
for n, lab in zip(names, ("6.5 GB, file cache bypassed", "6.5 GB + file cache", "6.5 GB + file cache, again",
                          "5.5 GB + file cache, 2nd run")):
    pk = rss(os.path.join(m, n + ".txt"))
    print("  %-28s %s, peak %s" % (lab, io(n), "%.2f GB" % pk if pk else "?"))
    print("    windows %s" % wins(n))
    print("    %s" % guess2(n))
if f64:
    print("after a real 60k prompt, file cache on: %s, peak %s" % (io("prefill_64k"), "%.2f GB" % (rss(os.path.join(m, "prefill_64k.txt")) or 0)))
    print("    windows %s" % wins("prefill_64k"))
    print("    %s" % guess2("prefill_64k"))
def vmfree(fn):
    try:
        t = open(os.path.join(out, fn)).read()
        import re
        g = lambda k: int(re.search(k + r":\s+(\d+)", t).group(1)) if re.search(k + r":\s+(\d+)", t) else 0
        return "free %.1f GB, file-backed %.1f GB" % (g("Pages free") * 16384 / 1e9, g("File-backed pages") * 16384 / 1e9)
    except Exception: return "?"
print("system memory before / after the 16k runs: %s / %s" % (vmfree("vm_stat_r16_start.txt"), vmfree("vm_stat_r16_end.txt")))
print("short decode: bypassed %s; file cache %s" % (io("decode_0"), io("decode_0_pc")))
def spec(n):
    d = jget(n) or {}
    return "%s; passes %d, drafts right %d of %d, re-runs %d, kept-state rewinds %d" % (io(n), d.get("spec_passes", 0), d.get("spec_accepted", 0), d.get("spec_drafted", 0), d.get("spec_reruns", 0), d.get("spec_kept", 0)) if d else "no result"
print("one draft per pass after a real 16k prompt, drafts = the forced text (right where the model's choice is the text's):")
for n, lab in (("r16_s1", "kept state"),):
    print("  %-12s %s" % (lab, spec(n)))
    print("    windows %s" % wins(n))
print("one draft per pass at 64k depth (drafts from a list; a draft model would add its own cost):")
for n, lab in (("o64_base", "no drafts"), ("o64_k45", "45% right, kept"), ("o64_r45", "45% right, re-run"), ("o64_k100", "all right")):
    print("  %-18s %s" % (lab, spec(n) if n != "o64_base" else io(n)))
try:
    mt = json.loads(open(os.path.join(m, "mtp_test.txt")).read().strip().splitlines()[-1])
    print("draft block (MTP) on %d eval tokens: model's own choice is the text's %.1f%%; best reading %s agrees %.1f%%" % (
          mt["scored"], 100 * mt["model_text_top1"], mt["best"], 100 * mt["best_agree"]))
    for v in sorted(mt["variants"], key=lambda v: -v["agree"]):
        print("  %-26s %5.1f%%  cuts %s" % (v["variant"], 100 * v["agree"], " ".join(
              "%dk:%.1f%%(in %.0f%%)" % (c["n"] // 1024, 100 * c["agree"], 100 * c["model_in_cut"]) for c in v.get("cuts", []))))
except Exception as e: print("draft block (MTP): no result (%s)" % e)
print("cache policy simulation on the 16k run's decode routing (SIMULATED; hit rates are the useful part):")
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
