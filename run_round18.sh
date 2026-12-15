#!/bin/bash
# Round 18: one command, short by default. Supersedes rounds 2 to 16.
# New in round 18: the model carries its own next-token draft block (MTP, blk.40 nextn.*). Its wiring is
# not documented, so "qe mtp-test" runs 14 readings of it over the eval text (main model on Metal,
# draft block on the CPU) and prints how often each reading's draft matches the model's next token.
# A good reading (60 to 80% is typical for such blocks, an estimate) makes speculative decoding with
# the block worth building; it would be the largest decode gain left. Also decode residual norms with
# 256 threads a row (--no-wide-norm) and decode attention on the matrix units (--no-mma-decode).
# From round 16: in layer-major spans each layer's MoE runs over 2048 prompt tokens at once
# (--moe-span, 0 = per 1024-token chunk), so each expert multiplies about 64 tokens per weight read
# instead of 32, and the host picks experts once per 2048 tokens. Compared below with 0 and 4096.
# From round 15: --tensor-gemm runs prompt GEMMs on Metal 4 tensor operations (the GPU's matrix
# units), from a second library compiled only when asked. If it does not compile, the engine prints
# why (a "metal: optional tensor-op kernels" line, copied into the summary) and keeps the old tiles.
# This script compares it against the default on the GPU test, perplexity, a 2.5k and a 15k prompt.
# Watch generation live: tail -F results/live.txt
# From round 14: prompts run layer by layer over spans of 8192 tokens (--super-chunk, 0 = off).
# From round 13: --event-moe (decode: one hand-over per token; the GPU pauses at each MoE router on
# an event while the host picks the experts, instead of a full round trip per layer). Off by default
# until measured; this script compares it. Round 12 changes (each behind a flag, all on by default):
#   --mma-attn 8|4|0   prompt attention on the matrix units, keys read once per 16-key tile (0 = round 10 kernel)
#   --no-dn-reg        delta-net prompt scan with state in registers off (round 10 kernel)
#   --tile-shape 2|1|0 prompt GEMM tiles 64x64 / 64x32 / 32x32 (0 = round 10 tiles)
#   --no-fast-q8       decode Q8_0 GEMV with 8 lanes per block and split work off
#   --no-fuse-gr       gated-residual post step fused into the next norm off
#
#   ./run_round18.sh /path/to/model-00001-of-00002.gguf
#
# The core run takes about 10 to 15 minutes (estimate). LONG=1 adds the 15k-token prompt with
# 1024- and 4096-token chunks. FULL=1 adds make check, the CPU perplexity and the variant search.
# Output: results/round18_<host>_<time>.tar.gz (send that file back) and a summary at the end.
set -u
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then sed -n 2,16p "$0"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
HOST=$(hostname -s 2>/dev/null || echo mac)
OUT="results/round18_${HOST}_${TS}"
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
step "GPU kernels (correctness and the new attention timing)"
run sh -c "./build/qe-gpu test --json '$OUT/gpu_test.json' >'$OUT/gpu_test.txt' 2>&1"
grep -E "FAIL|router|metal:|all ok|attn_mma|pass1|gemmm_|gemmtw_" "$OUT/gpu_test.txt" 2>/dev/null | tee -a "$LOG" | head -20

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


step "perplexity with the defaults on Metal (whole text; round 9 best reading was 1.357)"
limit 900 "$M/ppl_gpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G
cat "$M/ppl_gpu.txt" | tee -a "$LOG"; grep -E "metal:|qe:" "$M/ppl_gpu.txt.err" | head -5 | tee -a "$LOG"
limit 900 "$M/ppl_gpu_tensor.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n 100000 $G --tensor-gemm
cat "$M/ppl_gpu_tensor.txt" | tee -a "$LOG"; grep -E "metal:|qe:|tensor-op" "$M/ppl_gpu_tensor.txt.err" | head -5 | tee -a "$LOG"
if [ "${FULL:-0}" = 1 ]; then
  limit 2400 "$M/ppl_cpu.txt" ./build/qe ppl "$MODEL" --file "$TEXT" -n $PPL_N $EXTRA
  cat "$M/ppl_cpu.txt" | tee -a "$LOG"
fi

step "MTP draft block: agreement of each reading with the model's next token (main model on Metal)"
limit 1500 "$M/mtp_test.txt" ./build/qe mtp-test "$MODEL" --file "$TEXT" -n 160 $G
cat "$M/mtp_test.txt" | cut -c1-400 | tee -a "$LOG"; grep -E "^mtp |qe:|MTP" "$M/mtp_test.txt.err" | head -20 | tee -a "$LOG"

step "chat with the defaults, Metal (speculative decoding off, then on: the ids must match)"
CHAT="<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
"
STORY="The river runs past the old mill and under a stone bridge before it reaches the town. Every morning"
gen() { # name spec prompt
  limit 1200 "$M/$1.txt" ./build/qe run "$MODEL" -p "$3" -n $GEN --spec $2 $G --json "$M/$1.json" --live "$LIVE" --live-title "$1"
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



P0="The capital of France is"
same() { # a b label
  if cmp -s "$M/$1.txt" "$M/$2.txt"; then echo "$3: same ids" | tee -a "$LOG"; else echo "$3: ids DIFFER (see $1.txt and $2.txt)" | tee -a "$LOG"; fi; }
dec() { # name limit tokens prompt extra args...
  local n=$1 s=$2 k=$3 p=$4; shift 4
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$p" -n $k --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^decode time|prefill .* tok" "$M/$n.txt.err" | tail -2 | tee -a "$LOG"; }

step "decode: defaults, event hand-over (ids must match), and the round 12 decode changes off"
dec decode_0 600 $GEN "$P0"
dec decode_0_narrow 600 $GEN "$P0" --no-wide-norm; same decode_0 decode_0_narrow "wide residual norms vs one simdgroup a row"
step "longer decode (256 tokens, the expert cache warms up), and at 2000 tokens of context"
dec decode_long 900 256 "$STORY"
dec decode_trace 900 256 "$STORY" --trace "$M/routing_trace.txt"; same decode_long decode_trace "long decode, with the routing trace"
dec decode_2000 600 $GEN "$P0" --fake-past 2000
dec decode_2000_flash 600 $GEN "$P0" --fake-past 2000 --no-mma-decode; same decode_2000 decode_2000_flash "decode attention: matrix units vs flash, 2000 past"
step "decode at 15000 tokens of context (round 12: 10 t/s after a 20k prompt): matrix-unit attention vs flash"
dec decode_15k 900 32 "$P0" --fake-past 15000
dec decode_15k_flash 900 32 "$P0" --fake-past 15000 --no-mma-decode; same decode_15k decode_15k_flash "decode attention: matrix units vs flash, 15000 past"
step "64k context: decode at 64000 tokens of context (target: works, over 30 t/s, under 10 GB)"
dec decode_64k 900 32 "$P0" --fake-past 64000
step "device time by kernel during decode (one command buffer per kernel, so only the shares count)"
limit 600 "$M/decode_profile.txt" ./build/qe run "$MODEL" -p "$P0" -n 16 --spec 0 $G --profile-kernels --json "$M/decode_profile.json"
grep -A40 "decode time per token" "$M/decode_profile.txt.err" | tee -a "$LOG"

step "a real ${PF_TOKENS}-token prompt: new path and round 9 attention (ids must match), with the time split"
cat src/cpu_model.cpp HANDOFF.md NOTES.md 2>/dev/null | head -c 200000 >"$OUT/long_prompt.txt"
PROMPT=$(python3 -c "import sys; print(open(sys.argv[1], errors='replace').read()[:int(sys.argv[2])*4])" "$OUT/long_prompt.txt" "$PF_TOKENS")
pre() { local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 32 --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill" "$M/$n.txt.err" | tail -3 | tee -a "$LOG"; }
pre() { local n=$1 s=$2; shift 2
  limit $s "$M/$n.txt" ./build/qe run "$MODEL" -p "$PROMPT" -n 128 --spec 0 $G "$@" --json "$M/$n.json" --live "$LIVE" --live-title "$n"
  grep -E "^prefill|^decode time" "$M/$n.txt.err" | tail -4 | tee -a "$LOG"; }
pre prefill_real 900 --profile-prefill
pre prefill_nodemote 900 --no-prefill-demote; same prefill_real prefill_nodemote "prompt then decode, prompt experts demoted vs kept"
pre prefill_tile1 900 --tile-shape 1; same prefill_real prefill_tile1 "prompt, 32x32 tiles vs 64x32"
grep -A30 "device time by kernel during prefill" "$M/prefill_real.txt.err" | head -24 | tee -a "$LOG"
pre prefill_tensor 900 --tensor-gemm --profile-prefill; same prefill_real prefill_tensor "prompt, tensor-op GEMM vs simdgroup tiles (half precision, small differences possible)"
grep -A30 "device time by kernel during prefill" "$M/prefill_tensor.txt.err" | head -24 | tee -a "$LOG"
pre prefill_tensor32 900 --tensor-gemm --tensor-gemm-min 32
pre prefill_moe0 900 --moe-span 0; same prefill_real prefill_moe0 "prompt, MoE over 2048 tokens vs per chunk"
pre prefill_tensor_moe4k 900 --tensor-gemm --moe-span 4096

step "a 15k-token prompt (target over 600 t/s); LONG=1 also runs 4096-token chunks"
PROMPT15=$(python3 -c "import sys; t=open(sys.argv[1], errors='replace').read(); print((t * 4)[:60000])" "$OUT/long_prompt.txt")
for V in "tensor:--tensor-gemm" "tensor_moe4k:--tensor-gemm --moe-span 4096" "moe0:--moe-span 0"; do
  N=${V%%:*}; A=${V#*:}
  limit 1500 "$M/prefill_15k_$N.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --spec 0 $G $A --profile-prefill --json "$M/prefill_15k_$N.json" --live "$LIVE" --live-title "prefill_15k_$N"
  grep -E "^prefill|^decode time" "$M/prefill_15k_$N.txt.err" | tail -3 | tee -a "$LOG"
done
CHUNKS=1024; { [ "${LONG:-0}" = 1 ] || [ "${FULL:-0}" = 1 ]; } && CHUNKS="1024 4096"
for C in $CHUNKS; do
  limit 1500 "$M/prefill_15k_c$C.txt" ./build/qe run "$MODEL" -p "$PROMPT15" -n 16 --spec 0 $G --prefill-chunk $C --profile-prefill --json "$M/prefill_15k_c$C.json" --live "$LIVE" --live-title "prefill_15k_c$C"
  grep -E "^prefill|^decode time" "$M/prefill_15k_c$C.txt.err" | tail -3 | tee -a "$LOG"
done

if [ "${FULL:-0}" = 1 ]; then
  step "FULL: the same prompt token by token, decode at 15000 tokens of context, variant search"
  pre prefill_real_tbt 2400 --prefill-chunk 0; same prefill_real prefill_real_tbt "chunked prompt vs token by token"
  dec decode_15000 1800 $GEN "$P0" --fake-past 15000
  python3 tools/variant_search.py "$MODEL" --out "$M/vs" --text "$TEXT" -n $PPL_N --depths all --min-gain 0.03 --timeout 1800 -- $EXTRA \
    2>&1 | tee "$M/variant_search.txt" | tee -a "$LOG"
fi

step "summary"
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt" | tee -a "$LOG"
import json, os, sys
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
print("round 16: MoE over 2048 prompt tokens by default (*_moe0 = per chunk, *_moe4k = 4096); --tensor-gemm = Metal 4 tensor ops (*_tensor)")
print("round 18: MTP draft readings (mtp_test); *_narrow = --no-wide-norm, *_flash = --no-mma-decode")
print("round 12 on the Mac: decode 18.5 t/s, prompt 161 t/s at 3.2k (64x32 tiles), 20k prompt 56 t/s then decode 10.3 t/s, peak 8.3 GB")
def jget(n):
    try: return json.load(open(os.path.join(m, n + ".json")))
    except Exception: return None
dec = [(jget(n) or {}).get("decode_tps", 0) for n in ("decode_long", "decode_0", "decode_0_narrow")]
p15 = [(jget(n) or {}).get("prefill_tps", 0) for n in ("prefill_15k_c1024", "prefill_15k_c4096", "prefill_15k_tensor", "prefill_15k_tensor_moe4k", "prefill_15k_moe0")]
p25 = max((jget(n) or {}).get("prefill_tps", 0) for n in ("prefill_real", "prefill_nodemote", "prefill_tile1", "prefill_tensor", "prefill_tensor32", "prefill_tensor_moe4k", "prefill_moe0"))
d64 = jget("decode_64k")
rs = [r for r in (rss(os.path.join(m, n)) for n in os.listdir(m) if n.endswith(".txt") and os.path.exists(os.path.join(m, n + ".err"))) if r]
try:
    mt = json.loads(open(os.path.join(m, "mtp_test.txt")).read().strip().splitlines()[-1])
    print("MTP draft: model top-1 on the text %.3f; best reading %s agrees %.3f" % (mt["model_text_top1"], mt["best"], mt["best_agree"]))
    print("  " + ", ".join("%s %.2f" % (v["variant"], v["agree"]) for v in mt["variants"]))
except Exception: print("MTP draft: no result")
dt = jget("decode_trace")
if dt: print("expert guesses (next layer's router on this layer's input): top-8 recall %.3f, top-12 recall %.3f" % (dt.get("pred_recall_k", 0), dt.get("pred_recall_k4", 0)))
try:
    for ln in open(os.path.join(m, "decode_trace.txt.err"), errors="replace"):
        if "expert hits" in ln: print("decode_trace: " + ln.strip())
except OSError: pass
print("TARGETS")
print("  decode over 30 t/s:          best %.1f t/s  %s" % (max(dec), "MET" if max(dec) > 30 else "not yet"))
print("  prompt at least 600 t/s:     15k %.0f t/s, 2.5k %.0f t/s  %s" % (max(p15), p25, "MET" if max(p15) >= 600 else "not yet"))
d15 = jget("decode_15k")
print("  decode at 15k context:       %s" % ("%.1f t/s (flash %.1f)" % (d15["decode_tps"], (jget("decode_15k_flash") or {}).get("decode_tps", 0)) if d15 else "NO RESULT"))
print("  64k context works:           %s" % ("yes, decode %.1f t/s at 64000" % d64["decode_tps"] if d64 else "NO RESULT"))
print("  peak RSS under 10 GB:        worst %.2f GB  %s" % (max(rs) if rs else 0, "MET" if rs and max(rs) < 10 else "check"))
for n in ("ppl_gpu", "ppl_gpu_tensor", "ppl_cpu"):
    d = first_json(os.path.join(m, n + ".txt"))
    print("%-8s %s" % (n, "%d tokens: mean nll %.4f, ppl %.2f, top1 %.3f" % (d["scored"], d["mean_nll"], d["ppl"], d["top1"]) if d else "no result"))
for n in ("gen_chat_s0", "gen_chat_s4"):
    try: print("%s: %r" % (n, open(os.path.join(m, n + ".text"), errors="replace").read()[:300]))
    except OSError: print("%s: no result" % n)
try: print(open(os.path.join(m, "variant_search.txt"), errors="replace").read().strip().splitlines()[-1])
except Exception: pass
for n in ("decode_0", "decode_0_narrow", "decode_long", "decode_2000", "decode_2000_flash",
          "decode_15k", "decode_15k_flash", "decode_64k", "decode_15000",
          "prefill_real", "prefill_tensor", "prefill_tensor32", "prefill_moe0", "prefill_tensor_moe4k",
          "prefill_real_tbt", "prefill_15k_c1024", "prefill_15k_tensor", "prefill_15k_tensor_moe4k", "prefill_15k_moe0", "prefill_15k_c4096"):
    try:
        d = json.load(open(os.path.join(m, n + ".json")))
        r = rss(os.path.join(m, n + ".txt"))
        print("%-20s prefill %8.2f t/s (%d tokens, %.1f s), decode %6.2f t/s, peak RSS %s" % (n, d["prefill_tps"], d["prefill_tokens_run"],
              d["prefill_seconds"], d["decode_tps"], "%.2f GB" % r if r else "-"))
        if d.get("decode_ms_per_token"):
            print("%-20s   per token %.1f ms: waiting on device %.1f (device busy %.1f), expert reads %.1f, host %.1f; %.0f launches, %.1f syncs" % (
                "", d["decode_ms_per_token"], d["device_wait_ms_per_token"], d["device_busy_ms_per_token"], d["expert_io_ms_per_token"],
                d["host_ms_per_token"], d["launches_per_token"], d["decode_syncs_per_token"]))
    except Exception: print("%-20s no result" % n)
for f, key in (("decode_profile.txt.err", "device time by kernel during decode"), ("prefill_real.txt.err", "device time by kernel during prefill"),
               ("prefill_tensor.txt.err", "device time by kernel during prefill")):
    try:
        t = open(os.path.join(m, f), errors="replace").read(); i = t.find(key)
        print("\n".join(t[i:].splitlines()[:14]) if i >= 0 else key + ": no result")
    except OSError: print(key + ": no result")
for f in ("prefill_real.txt.err", "prefill_tensor.txt.err", "prefill_15k_c1024.txt.err", "prefill_15k_tensor.txt.err", "prefill_15k_tensor_moe4k.txt.err", "prefill_15k_moe0.txt.err", "prefill_15k_c4096.txt.err"):
    try:
        for ln in open(os.path.join(m, f), errors="replace"):
            if ln.startswith("prefill time"): print(f.split(".")[0] + ": " + ln.strip())
    except OSError: pass
PY
{ echo "--- id checks"; grep -E ": same ids|ids DIFFER|speculative decoding:" "$LOG"
  echo "--- GPU kernel test"; grep -E "FAIL|attn_mma|pass1|all ok|gemmm_|gemmtw_|skip" "$OUT/gpu_test.txt" 2>/dev/null | head -24
  echo "--- tensor ops"; cat "$OUT/gpu_test.txt" "$M"/*.err 2>/dev/null | grep -E "metal: optional|tensor-op prefill GEMM" | sort | uniq -c | cut -c1-1600 | head -6
  echo "--- steps that failed (command, then exit code)"; grep -B1 -E "exit [1-9]" "$LOG" | grep -E "^\+|exit" | cut -c1-200 | head -20
  for f in "$M"/*.txt.err; do grep -lE "error|failed|did not reach|QE_CHECK" "$f" >/dev/null 2>&1 && { echo "--- errors in $(basename "$f")"; grep -E "error|failed|did not reach" "$f" | head -3; }; done
} | tee -a "$OUT/summary.txt"
tar -czf "$OUT.tar.gz" -C results "$(basename "$OUT")"
echo
echo "Generated text of every step: $(pwd)/$LIVE"
echo "Done. Paste this file back: $(pwd)/$OUT/summary.txt"
grep -E "exit [1-9]" "$LOG" >/dev/null && echo "(some steps reported errors; they are in the log, send it anyway)"
