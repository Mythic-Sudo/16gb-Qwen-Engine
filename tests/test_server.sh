#!/bin/bash
# Protocol test of qe-server with the stub backend: models list, plain and streaming chat,
# reasoning_content split, thinking budget, enable_thinking=false, tool messages, bad input.
set -u
cd "$(dirname "$0")/.."
PORT=${PORT:-18095}
./build/qe-server --stub --port $PORT 2>/tmp/qe_server_test.log &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for i in $(seq 50); do curl -s localhost:$PORT/health >/dev/null && break; sleep 0.1; done
python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
fails = 0
def check(cond, msg):
    global fails
    print(("ok   " if cond else "FAIL ") + msg)
    fails += 0 if cond else 1
def post(body, stream=False):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        raw = r.read().decode()
    if not stream:
        return json.loads(raw)
    events = [l[6:] for l in raw.split("\n") if l.startswith("data: ")]
    return events
m = json.loads(urllib.request.urlopen(base + "/v1/models").read())
check(m["data"][0]["id"] == "mac-mini-local", "model id is mac-mini-local")
msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "héllo wörld 🙂"}]
r = post({"model": "mac-mini-local", "messages": msgs})
c = r["choices"][0]["message"]
check(c["content"] == "You said: héllo wörld 🙂", "plain content: " + repr(c["content"]))
check("step by step" in c.get("reasoning_content", ""), "reasoning_content split out")
check(r["choices"][0]["finish_reason"] == "stop", "finish_reason stop")
ev = post({"messages": msgs, "stream": True}, stream=True)
check(ev[-1] == "[DONE]", "stream ends with [DONE]")
chunks = [json.loads(e) for e in ev[:-1]]
content = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
reasoning = "".join(ch["choices"][0]["delta"].get("reasoning_content", "") for ch in chunks)
check(content == "You said: héllo wörld 🙂", "stream content reassembles: " + repr(content))
check(reasoning.strip().startswith("The user said"), "stream reasoning reassembles")
check("usage" in chunks[-1], "final chunk carries usage")
r = post({"messages": msgs, "thinking_budget_tokens": 10})
rc = r["choices"][0]["message"].get("reasoning_content", "")
check(len(rc) <= 12 and r["choices"][0]["message"]["content"].startswith("You said"), "thinking budget cuts reasoning: " + repr(rc))
r = post({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})
check("reasoning_content" not in r["choices"][0]["message"], "enable_thinking=false gives no reasoning")
r = post({"messages": msgs, "max_tokens": 5})
check(r["choices"][0]["finish_reason"] == "length", "max_tokens gives finish_reason length")
r = post({"messages": msgs, "stop": ["wörld"], "chat_template_kwargs": {"enable_thinking": False}})
check(r["choices"][0]["message"]["content"] == "You said: héllo ", "stop string trims content: " + repr(r["choices"][0]["message"]["content"]))
tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
conv = msgs + [{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
        "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]},
       {"role": "tool", "tool_call_id": "1", "content": "file body"}, {"role": "user", "content": "thanks"}]
r = post({"messages": conv, "tools": tools})
check(r["choices"][0]["message"]["content"] == "You said: thanks", "tool-call conversation renders")
check(r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, "prefix reuse visible in usage")
try:
    urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=b"{bad", headers={}))
    check(False, "bad JSON rejected")
except urllib.error.HTTPError as e:
    check(e.code == 400, "bad JSON gives 400")
print("test_server: ok" if not fails else f"test_server: {fails} FAILURES")
sys.exit(1 if fails else 0)
PY
