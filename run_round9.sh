#!/bin/bash
# Round 9: one command. Supersedes rounds 2 to 8.
# Round 8's best reading (v heads tiled over k heads, adjacent rope pairs, ssm_a as A_log, n-gram
# conv dilation 1, n-gram memory after its layer) took the mean NLL from 12.42 (random) to 2.56,
# and is now the default. Generation still loops, so this round looks for what is left:
#   - a longer test text (prose, numbers, Python code, questions and answers), about 450 tokens
#   - error by position (a curve that rises points at the recurrent state or rope)
#   - the logit scale that fits best (far from 1 points at the output mixer or a lost factor)
#   - new delta-net variants (write strength, query scale, L2 norm) and output-mixer variants
#   - each of the 40 layers left out alone: a layer whose removal lowers the error is computed wrongly
#   - speculative decoding on and off must give the same tokens
#   - a reference engine (llama.cpp's llama-server / llama-perplexity, or MoEShift's), if one is on
#     this Mac, used only as a black box: its perplexity on the same text and its greedy token ids
#
#   ./run_round9.sh /path/to/model-00001-of-00002.gguf
#
# Takes about 1.5 to 2 hours. Optional environment:
#   REF_BIN_DIR=dir   folder holding llama-server / llama-perplexity (otherwise searched for)
#   SKIP_REF=1        skip the reference engine steps
#   SKIP_SEARCH=1     skip the variant search (about 30 minutes)
#   SKIP_DROP=1       skip leaving out one layer at a time (about 30 minutes)
#   BUDGET_GB=10      peak RSS target used for the automatic expert cache size
# Output: results/round9_<host>_<time>.tar.gz (send that file back) and a summary at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,26p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round9_${HOST}_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
BUDGET_GB=${BUDGET_GB:-10}
PPL_N=256; DROP_N=128; GEN=64; PF_TOKENS=2000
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
step "unit tests incl. Metal forward pass on toy models (make check)"
[ "${SKIP_CHECK:-0}" = 1 ] || run sh -c "make check >'$OUT/check.txt' 2>&1"
grep -E "metal|FAIL|SKIP|router" "$OUT/check.txt" | tee -a "$LOG" | head -20
step "GPU kernels"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|router|metal:|all ok" "$OUT/gpu_test.txt" | tee -a "$LOG" | head -10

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

step "perplexity with the new defaults: Metal (whole text) and CPU ($PPL_N tokens)"
limit 1800 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 --nll-out "$M/nll_gpu.txt" $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N $EXTRA
cat "$M/ppl_cpu.txt" | tee -a "$LOG"; grep -E "ssm_|decided: (delta|gated|n-gram)" "$M/ppl_cpu.txt.err" | head -8 | tee -a "$LOG"

step "generation with the new defaults, Metal (speculative decoding off, then on: the ids must match)"
CHAT="<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
"
STORY="The river runs past the old mill and under a stone bridge before it reaches the town. Every morning"
gen() { # name spec prompt
  limit 1200 "$M/$1.txt" ./build/qe run "$MODEL" -p "$3" -n $GEN --spec $2 $G --json "$M/$1.json"
  python3 - "$M/$1.json" "$MODEL" "$M/$1.text" <<'PY'
import json, subprocess, sys
try:
    ids = json.load(open(sys.argv[1]))["output"]
    t = subprocess.run(["./build/qe", "detokenize", sys.argv[2]] + [str(i) for i in ids], capture_output=True).stdout.decode("utf-8", "replace")
    open(sys.argv[3], "w").write(t)
except Exception as e:
    open(sys.argv[3], "w").write("(no output: %s)" % e)
PY
  echo "  $1: $(python3 -c "import sys; print(repr(open(sys.argv[1]).read()[:400]))" "$M/$1.text")" | tee -a "$LOG"
}
gen gen_short_s0 0 "The capital of France is"
gen gen_story_s0 0 "$STORY"
gen gen_chat_s0 0 "$CHAT"
gen gen_chat_s4 4 "$CHAT"
python3 - "$M" <<'PY' | tee -a "$LOG"
import json, os, sys
m = sys.argv[1]
try:
    a = json.load(open(os.path.join(m, "gen_chat_s0.json")))["output"]; b = json.load(open(os.path.join(m, "gen_chat_s4.json")))["output"]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    print("  speculative decoding: %s" % ("same ids (lossless)" if a == b else "DIFFERENT ids from position %s" % k))
except Exception as e:
    print("  speculative decoding: no comparison (%s)" % e)
PY

if [ "${SKIP_SEARCH:-0}" = 1 ]; then
  echo "# search skipped" >"$M/best.map"; BEST="$M/best.map"
else
  step "variant search on the CPU engine ($PPL_N tokens, keep gains above 0.03), last-layer profile, ablation, each layer left out"
  DROPARG="--drop-n $DROP_N"; [ "${SKIP_DROP:-0}" = 1 ] && DROPARG=""
  python3 tools/variant_search.py "$MODEL" --out "$M/vs" --text "$TEXT" -n $PPL_N --depths all --min-gain 0.03 --timeout 1800 \
    --profile 16,24,32,34,36,38,39,all $DROPARG -- $EXTRA 2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
  BEST="$M/vs/best.map"; [ -s "$BEST" ] || { echo "# no search result" >"$BEST"; }
fi
cat "$BEST" | tee -a "$LOG"
# the device path does not take the CPU-only delta-net variants; speed runs use the rest of the reading
GBEST="$M/best_gpu.map"; grep -vE "dn_beta|dn_qscale|dn_l2" "$BEST" >"$GBEST"

step "best reading: CPU vs Metal ($PPL_N tokens) and generation"
limit 2400 "$M/ppl_cpu_best.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N --map "$BEST" $EXTRA
cat "$M/ppl_cpu_best.txt" | tee -a "$LOG"
limit 1800 "$M/ppl_gpu_best.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N --map "$GBEST" $G
cat "$M/ppl_gpu_best.txt" | tee -a "$LOG"
if cmp -s <(grep -v '^#' "$BEST") <(grep -v '^#' "$GBEST"); then BRUN="--map $BEST $G"; else BRUN="--map $BEST $EXTRA"; echo "  best reading uses CPU-only options: generation on the CPU engine" | tee -a "$LOG"; fi
gbest() { limit 2400 "$M/$1.txt" ./build/qe run "$MODEL" -p "$2" -n 48 --spec 0 $BRUN --json "$M/$1.json"
  python3 -c "
import json, subprocess, sys
try:
    ids = json.load(open(sys.argv[1]))['output']
    t = subprocess.run(['./build/qe', 'detokenize', sys.argv[2]] + [str(i) for i in ids], capture_output=True).stdout.decode('utf-8', 'replace')
except Exception as e: t = '(no output: %s)' % e
open(sys.argv[3], 'w').write(t); print('  $1: ' + repr(t[:400]))" "$M/$1.json" "$MODEL" "$M/$1.text" | tee -a "$LOG"; }
gbest best_story "$STORY"
gbest best_chat "$CHAT"

REFOUT="$M/ref"; mkdir -p "$REFOUT"
if [ "${SKIP_REF:-0}" != 1 ]; then
  step "reference engine (black box): search"
  tools/find_reference.sh >"$REFOUT/found.txt" 2>&1; cat "$REFOUT/found.txt" | tee -a "$LOG"
  RSRV=$(awk '$1=="server"{print $2}' "$REFOUT/found.txt"); RPPL=$(awk '$1=="perplexity"{print $2}' "$REFOUT/found.txt")
  if [ -n "$RPPL" ]; then
    step "reference perplexity on the same text (chunks of 128, second half scored) vs this engine"
    limit 2400 "$REFOUT/llama_perplexity.txt" "$RPPL" -m "$MODEL" -f "$TEXT" -c 128 -b 128 -ngl 99
    grep -E "Final estimate|error|failed|unknown" "$REFOUT/llama_perplexity.txt" "$REFOUT/llama_perplexity.txt.err" | tail -4 | tee -a "$LOG"
    limit 1800 "$M/ppl_gpu_chunk128.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 --chunk 128 $G
    cat "$M/ppl_gpu_chunk128.txt" | tee -a "$LOG"
  fi
  if [ -n "$RSRV" ]; then
    step "reference greedy token ids from llama-server on port 18095"
    "$RSRV" -m "$MODEL" --port 18095 -c 4096 -ngl 99 >"$REFOUT/server.log" 2>&1 &
    SPID=$!
    for i in $(seq 1 180); do curl -s http://127.0.0.1:18095/health 2>/dev/null | grep -q ok && break; kill -0 $SPID 2>/dev/null || break; sleep 2; done
    if curl -s http://127.0.0.1:18095/health 2>/dev/null | grep -q ok; then
      limit 2400 "$REFOUT/make_reference.txt" python3 tests/make_reference.py --url http://127.0.0.1:18095 --out "$REFOUT/ids" --lengths 1,7,33,257 --n-predict 32
      tail -3 "$REFOUT/make_reference.txt" | tee -a "$LOG"
    else
      echo "  llama-server did not start (see ref/server.log)" | tee -a "$LOG"; tail -5 "$REFOUT/server.log" | tee -a "$LOG"
    fi
    kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
    if ls "$REFOUT/ids"/len_*.json >/dev/null 2>&1; then
      step "greedy ids vs reference, this engine (best reading, speculative decoding off)"
      limit 3600 "$M/check_ref.txt" python3 tests/check_ref.py --model "$MODEL" --ref "$REFOUT/ids" --max-len 300 --n 32 --json "$M/check_ref.json" -- $BRUN --spec 0
      tail -8 "$M/check_ref.txt" | tee -a "$LOG"
      limit 600 "$M/check_ref_tokenize.txt" python3 tests/check_ref_tokenize.py "$MODEL" "$REFOUT/ids/tokenize.json"
      tail -4 "$M/check_ref_tokenize.txt" | tee -a "$LOG"
    fi
  fi
  [ -z "$RSRV$RPPL" ] && echo "  no reference engine found (set REF_BIN_DIR to the folder with llama-server / llama-perplexity)" | tee -a "$LOG"
fi

step "speed with the best reading: decode at depth 0 and 2000, and a real ${PF_TOKENS}-token prompt (Metal)"
limit 1800 "$M/decode_0.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --map "$GBEST" $G --json "$M/decode_0.json"
grep prefill "$M/decode_0.txt.err" | tee -a "$LOG"
# the same run with the gated-residual math back on the CPU (round 8 path): speed and ids compared
limit 1800 "$M/decode_0_hostgr.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --map "$GBEST" $G --host-gr --json "$M/decode_0_hostgr.json"
grep prefill "$M/decode_0_hostgr.txt.err" | tee -a "$LOG"
if cmp -s "$M/decode_0.txt" "$M/decode_0_hostgr.txt"; then echo "device gated residual: same ids as the CPU path" | tee -a "$LOG"
else echo "device gated residual: ids DIFFER from the CPU path (see decode_0*.txt)" | tee -a "$LOG"; fi
# early hand-off of queued GPU work (every 48 launches): speed and ids compared with decode_0
limit 1800 "$M/decode_0_commit48.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --map "$GBEST" $G --commit-every 48 --json "$M/decode_0_commit48.json"
grep prefill "$M/decode_0_commit48.txt.err" | tee -a "$LOG"
if cmp -s "$M/decode_0.txt" "$M/decode_0_commit48.txt"; then echo "early hand-off: same ids as decode_0" | tee -a "$LOG"
else echo "early hand-off: ids DIFFER from decode_0 (see decode_0*.txt)" | tee -a "$LOG"; fi
# device time by kernel (one command buffer per kernel, so this run is slow; only the shares count)
limit 1800 "$M/decode_profile.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n 16 --spec 0 --map "$GBEST" $G --profile-kernels --json "$M/decode_profile.json"
grep -A40 "decode time per token" "$M/decode_profile.txt.err" | tee -a "$LOG"
limit 1800 "$M/decode_2000.txt" ./build/qe run "$MODEL" -p "The capital of France is" -n $GEN --spec 0 --fake-past 2000 --map "$GBEST" $G --json "$M/decode_2000.json"
grep prefill "$M/decode_2000.txt.err" | tee -a "$LOG"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
limit 3600 "$M/prefill_real.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 32 --map "$GBEST" $G --json "$M/prefill_real.json"
grep prefill "$M/prefill_real.txt.err" | tee -a "$LOG"
# the same prompt token by token (the round 8 path): the chunked prompt must give the same ids
limit 3600 "$M/prefill_real_tbt.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 32 --map "$GBEST" $G --prefill-chunk 0 --json "$M/prefill_real_tbt.json"
grep prefill "$M/prefill_real_tbt.txt.err" | tee -a "$LOG"
# a 15k-token prompt (the target size), chunked; prompt speed and peak memory
PROMPT15=$(python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); print((t * 4)[:60000])" "$OUT/long_prompt.txt")
limit 1800 "$M/prefill_15k.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --map "$GBEST" $G --json "$M/prefill_15k.json"
grep prefill "$M/prefill_15k.txt.err" | tee -a "$LOG"
if cmp -s "$M/prefill_real.txt" "$M/prefill_real_tbt.txt"; then echo "chunked prompt: same ids as token by token" | tee -a "$LOG"
else echo "chunked prompt: ids DIFFER from token by token (see prefill_real*.txt)" | tee -a "$LOG"; fi

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, re, sys
out = sys.argv[1]; m = os.path.join(out, "model1")
def first_json(p):
    try:
        for ln in open(p, errors="replace"):
            if ln.startswith("{"): return json.loads(ln)
    except OSError: pass
    return None
def rss(p):
    try:
        for ln in open(p + ".err", errors="replace"):
            if "maximum resident" in ln: return int(ln.split()[0]) / 1e9
    except OSError: pass
    return None
print("random guessing over 248320 tokens would give mean nll 12.42; round 8 best was 2.56 on a 64-token text")
for n in ("ppl_gpu", "ppl_cpu", "ppl_cpu_best", "ppl_gpu_best", "ppl_gpu_chunk128"):
    d = first_json(os.path.join(m, n + ".txt"))
    if d: print("%-17s %d tokens: mean nll %.4f, ppl %.2f, top1 %.3f, best logit scale %s, by position %s" % (
        n, d["scored"], d["mean_nll"], d["ppl"], d["top1"], d.get("best_logit_scale"), d.get("by_position")))
    else: print("%-17s no result" % n)
try:
    t = open(os.path.join(m, "ref", "llama_perplexity.txt"), errors="replace").read() + open(os.path.join(m, "ref", "llama_perplexity.txt.err"), errors="replace").read()
    f = re.findall(r"Final estimate: PPL = ([0-9.]+)", t)
    print("reference llama-perplexity (chunks of 128): %s" % ("PPL %s, mean nll %.4f" % (f[-1], __import__("math").log(float(f[-1]))) if f else "no result"))
except OSError: print("reference llama-perplexity: not run")
for n in ("check_ref", "check_ref_tokenize"):
    p = os.path.join(m, n + ".txt")
    if os.path.exists(p): print("%s: %s" % (n, (open(p, errors="replace").read().strip().splitlines() or ["(empty)"])[-1]))
try:
    vs = json.load(open(os.path.join(m, "vs", "variant_search.json")))
    print("variant search: best %s (mean nll %s) after %d runs" % (vs.get("best"), vs.get("best_mean_nll"), len(vs["runs"])))
    print("profile by depth: %s" % vs.get("profile"))
    print("ablation: %s" % vs.get("ablation"))
    dr = vs.get("drops") or {}
    if dr:
        base = dr.get("none")
        ranked = sorted(((v, k) for k, v in dr.items() if k != "none" and v is not None))
        print("layer left out alone, lowest error first (with none left out %s): %s" % (base, ", ".join("%s: %.3f" % (k, v) for v, k in ranked[:8])))
except Exception as e:
    print("variant search: no result (%s)" % e)
for n in ("gen_short_s0", "gen_story_s0", "gen_chat_s0", "gen_chat_s4", "best_story", "best_chat"):
    try: print("%s: %r" % (n, open(os.path.join(m, n + ".text"), errors="replace").read()[:300]))
    except OSError: print("%s: no result" % n)
for n in ("decode_0", "decode_0_hostgr", "decode_0_commit48", "decode_2000", "prefill_real", "prefill_real_tbt", "prefill_15k"):
    try:
        d = json.load(open(os.path.join(m, n + ".json")))
        r = rss(os.path.join(m, n + ".txt"))
        print("%-15s prefill %8.2f t/s (%d tokens), decode %6.2f t/s, peak RSS %s, syncs/token %s" % (n, d["prefill_tps"], d["prefill_tokens_run"],
              d["decode_tps"], "%.2f GB" % r if r else "-", d.get("syncs_per_token", "-")))
        if d.get("decode_ms_per_token"):
            print("%-15s   per token %.1f ms: waiting on device %.1f (device busy %.1f), expert reads %.1f, host %.1f; %.0f launches, %.1f syncs" % (
                "", d["decode_ms_per_token"], d["device_wait_ms_per_token"], d["device_busy_ms_per_token"], d["expert_io_ms_per_token"],
                d["host_ms_per_token"], d["launches_per_token"], d["decode_syncs_per_token"]))
    except Exception: print("%-15s no result" % n)
try:
    t = open(os.path.join(m, "decode_profile.txt.err"), errors="replace").read()
    i = t.find("device time by kernel")
    print("\n".join(t[i:].splitlines()[:14]) if i >= 0 else "kernel profile: no result")
except OSError: print("kernel profile: no result")
PY
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Done. Send back this file: $(pwd)/$OUT.tar.gz"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
