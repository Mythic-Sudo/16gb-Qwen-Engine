#!/bin/bash
# Benchmark an OpenAI-compatible server and write JSON.
#
#   ./bench.sh                         start ./build/qe-server with $QE_MODEL, bench it, stop it
#   URL=http://127.0.0.1:8080 PID=1234 ./bench.sh   bench a server that is already running
#                                      (MoEShift, llama-server, or this engine); PID enables peak RSS
# Options via environment: SERVER_ARGS (extra qe-server flags), PROMPT_TOKENS (15000), GEN (256), RUNS (2), PORT (8095), OUT (results/bench_<time>.json)
set -eu
cd "$(dirname "$0")"
PORT=${PORT:-8095}
OUT=${OUT:-results/bench_$(date +%Y%m%d_%H%M%S).json}
mkdir -p "$(dirname "$OUT")"
STARTED=""
if [ -z "${URL:-}" ]; then
  : "${QE_MODEL:?set QE_MODEL=/path/to/model-00001-of-00002.gguf, or URL= for a running server}"
  make -s build/qe-server
  ./build/qe-server -m "$QE_MODEL" --port "$PORT" ${SERVER_ARGS:-} >results/bench_server.log 2>&1 &
  STARTED=$!
  PID=$STARTED
  URL="http://127.0.0.1:$PORT"
  for _ in $(seq 1 600); do curl -sf "$URL/health" >/dev/null 2>&1 && break; sleep 1
    kill -0 "$STARTED" 2>/dev/null || { echo "server exited; see results/bench_server.log"; tail -5 results/bench_server.log; exit 1; }
  done
fi
python3 tools/bench_client.py --url "$URL" --prompt-tokens "${PROMPT_TOKENS:-15000}" --gen "${GEN:-256}" \
  --runs "${RUNS:-2}" ${PID:+--pid "$PID"} --json "$OUT"
[ -n "$STARTED" ] && kill "$STARTED" 2>/dev/null || true
echo "wrote $OUT"
