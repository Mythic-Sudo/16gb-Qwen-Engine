#!/bin/bash
# Protocol test of qe-server with the stub backend: models list, plain and streaming chat,
# reasoning_content split, thinking budget, enable_thinking=false, tool messages, bad input.
set -u
cd "$(dirname "$0")/.."
PORT=${PORT:-18095}
./build/qe-server --stub --port $PORT --no-request-log 2>/tmp/qe_server_test.log &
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
# tool calls: the model's <tool_call><function=..> text comes back as OpenAI tool_calls
tools2 = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object",
           "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}]
ask = [{"role": "system", "content": "agent"}, {"role": "user", "content": "CALL a.txt"}]
r = post({"messages": ask, "tools": tools2})
m0 = r["choices"][0]["message"]
tc = m0.get("tool_calls") or []
check(r["choices"][0]["finish_reason"] == "tool_calls", "finish_reason tool_calls")
check(len(tc) == 1 and tc[0]["function"]["name"] == "read_file" and tc[0]["type"] == "function" and tc[0]["id"].startswith("call_"),
      "tool call parsed: " + json.dumps(tc))
check(len(tc) == 1 and json.loads(tc[0]["function"]["arguments"]) == {"path": "a.txt", "limit": 5}, "arguments typed by schema")
check(m0.get("content") == "Let me check.", "content beside the call: " + repr(m0.get("content")))
check("step by step" in m0.get("reasoning_content", ""), "reasoning with tools")
ev = post({"messages": ask, "tools": tools2, "stream": True}, stream=True)
chunks = [json.loads(e) for e in ev[:-1]]
check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first chunk names the role")
stc = [t for ch in chunks for t in ch["choices"][0]["delta"].get("tool_calls", [])]
# pieces join by index, as OpenAI clients merge them: the first names the call, the rest add arguments
merged = {}
for t in stc:
    m = merged.setdefault(t["index"], {"id": None, "name": None, "arguments": ""})
    if t.get("id"): m["id"] = t["id"]
    if t.get("function", {}).get("name"): m["name"] = t["function"]["name"]
    m["arguments"] += t.get("function", {}).get("arguments", "")
check(len(merged) == 1 and 0 in merged and merged[0]["id"] and merged[0]["name"] == "read_file" and json.loads(merged[0]["arguments"])["path"] == "a.txt", "streamed tool call: " + json.dumps(stc))
check(stc and stc[0].get("id") and stc[0].get("type") == "function", "first streamed piece names the call")
check(chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", "streamed finish_reason tool_calls")
check("<tool_call>" not in "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks), "no call markup in streamed content")
r = post({"messages": ask, "tools": tools2, "tool_choice": "none"})
check("<tool_call>" in r["choices"][0]["message"]["content"] and not r["choices"][0]["message"].get("tool_calls"), "tool_choice none leaves text")
first_prompt = r["usage"]["prompt_tokens"]
turn2 = ask + [{"role": "assistant", "content": m0.get("content"), "reasoning_content": m0.get("reasoning_content"), "tool_calls": tc},
               {"role": "tool", "tool_call_id": tc[0]["id"] if tc else "x", "content": "file body"}]
r = post({"messages": turn2, "tools": tools2})
check(r["choices"][0]["message"]["content"] == "Tool said: file body", "tool result turn: " + repr(r["choices"][0]["message"]["content"]))
check(r["usage"]["prompt_tokens_details"]["cached_tokens"] >= first_prompt - 1, "agent turn reuses the earlier prompt (%d of %d)" %
      (r["usage"]["prompt_tokens_details"]["cached_tokens"], first_prompt))
r = post({"messages": msgs, "reasoning_effort": "none"})
check("reasoning_content" not in r["choices"][0]["message"], "reasoning_effort none gives no reasoning")
r = post({"messages": [{"role": "developer", "content": "d"}, {"role": "user", "content": [{"type": "text", "text": "parts"}]}]})
check(r["choices"][0]["message"]["content"] == "You said: parts", "developer role and content parts")
for bad, what in (({"messages": msgs, "reasoning_effort": "huge"}, "bad reasoning_effort"),
                  ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "image part"),
                  ({"messages": [{"role": "wizard", "content": "x"}]}, "unknown role")):
    try:
        post(bad); check(False, what + " rejected")
    except urllib.error.HTTPError as e:
        check(e.code == 400, what + " gives 400")
try:
    urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=b"{bad", headers={}))
    check(False, "bad JSON rejected")
except urllib.error.HTTPError as e:
    check(e.code == 400, "bad JSON gives 400")
print("test_server: ok" if not fails else f"test_server: {fails} FAILURES")
sys.exit(1 if fails else 0)
PY
R=$?
# round 53: a reply written in other tokens than the template's text gives comes back reused (stub
# that generates 4-byte pieces)
kill $PID 2>/dev/null; wait $PID 2>/dev/null
QE_STUB_WORDS=1 ./build/qe-server --stub --port $PORT --no-request-log 2>/tmp/qe_server_test2.log &
PID=$!
for i in $(seq 50); do curl -s localhost:$PORT/health >/dev/null && break; sleep 0.1; done
python3 - "$PORT" <<'PY2' || R=1
import json, sys, urllib.request
port = sys.argv[1]
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())
tools = [{"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}]
msgs = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "CALL notes.txt"}]
r1 = post({"model": "m", "messages": msgs, "tools": tools})
m1 = r1["choices"][0]["message"]
P1, G1 = r1["usage"]["prompt_tokens"], r1["usage"]["completion_tokens"]
msgs.append({"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning_content") or "", "tool_calls": m1.get("tool_calls")})
msgs.append({"role": "tool", "tool_call_id": (m1.get("tool_calls") or [{}])[0].get("id", "x"), "content": "line one"})
r2 = post({"model": "m", "messages": msgs, "tools": tools})
c2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
ok = c2 >= P1 + G1
print(("ok   " if ok else "FAIL ") + "the reply's own tokens are reused on the next turn (%d cached of %d + %d)" % (c2, P1, G1))
# a second chat with the same system prompt, then back to the first: its reply tokens are still kept
post({"model": "m", "messages": [msgs[0], {"role": "user", "content": "CALL other.txt"}], "tools": tools})
r3 = post({"model": "m", "messages": msgs + [{"role": "user", "content": "thanks"}], "tools": tools})
k3 = int(r3.get("timings", {}).get("kept_reply_tokens", 0))
ok3 = k3 >= P1 + G1
print(("ok   " if ok3 else "FAIL ") + "back in the first chat after a second one, its reply tokens are kept (%d of %d + %d)" % (k3, P1, G1))
# round 56: an agent that does not send the reasoning back (Pi without the Qwen thinking format)
# gets it restored, so the reply's tokens are still reused
msgs4 = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "CALL plain.txt"}]
r4 = post({"model": "m", "messages": msgs4, "tools": tools})
m4 = r4["choices"][0]["message"]
P4, G4 = r4["usage"]["prompt_tokens"], r4["usage"]["completion_tokens"]
msgs4.append({"role": "assistant", "content": m4.get("content") or "", "tool_calls": m4.get("tool_calls")})
msgs4.append({"role": "tool", "tool_call_id": (m4.get("tool_calls") or [{}])[0].get("id", "x"), "content": "line one"})
r5 = post({"model": "m", "messages": msgs4, "tools": tools})
c5 = r5["usage"]["prompt_tokens_details"]["cached_tokens"]
ok5 = bool(m4.get("reasoning_content")) and c5 >= P4 + G4
print(("ok   " if ok5 else "FAIL ") + "reasoning not sent back is restored, the reply is reused (%d cached of %d + %d)" % (c5, P4, G4))
# with the arguments re-serialized by the client (spaces, other key order is not matched)
msgs6 = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "CALL spaced.txt"}]
r6 = post({"model": "m", "messages": msgs6, "tools": tools})
m6 = r6["choices"][0]["message"]
tc6 = json.loads(json.dumps(m6.get("tool_calls")))
for t in tc6 or []: t["function"]["arguments"] = json.dumps(json.loads(t["function"]["arguments"]), indent=1)
msgs6.append({"role": "assistant", "content": m6.get("content"), "tool_calls": tc6})
msgs6.append({"role": "tool", "tool_call_id": "x", "content": "line one"})
r7 = post({"model": "m", "messages": msgs6, "tools": tools})
c7 = r7["usage"]["prompt_tokens_details"]["cached_tokens"]
ok7 = c7 >= r6["usage"]["prompt_tokens"] + r6["usage"]["completion_tokens"]
print(("ok   " if ok7 else "FAIL ") + "re-serialized arguments still match (%d cached)" % c7)
# reasoning sent back as text in the content
msgs8 = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "CALL text.txt"}]
r8 = post({"model": "m", "messages": msgs8, "tools": tools})
m8 = r8["choices"][0]["message"]
msgs8.append({"role": "assistant", "content": "<think>" + (m8.get("reasoning_content") or "") + "</think>" + (m8.get("content") or ""), "tool_calls": m8.get("tool_calls")})
msgs8.append({"role": "tool", "tool_call_id": "x", "content": "line one"})
r9 = post({"model": "m", "messages": msgs8, "tools": tools})
c9 = r9["usage"]["prompt_tokens_details"]["cached_tokens"]
ok9 = c9 >= r8["usage"]["prompt_tokens"] + r8["usage"]["completion_tokens"]
print(("ok   " if ok9 else "FAIL ") + "reasoning sent back inside the content goes to the think block (%d cached)" % c9)
sys.exit(0 if ok and ok3 and ok5 and ok7 and ok9 else 1)
PY2
grep -q "restored the reasoning of 1 earlier reply" /tmp/qe_server_test2.log && echo "ok   restore is logged" || { echo "FAIL restore is not logged"; R=1; }
# round 56: a client that sets preserve_thinking false drops earlier reasoning on a new user message;
# the log names it, and --preserve-thinking always keeps the history reused
for MODE in client always; do
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  QE_STUB_WORDS=1 ./build/qe-server --stub --port $PORT --preserve-thinking $MODE --no-request-log 2>/tmp/qe_server_test3.log &
  PID=$!
  for i in $(seq 50); do curl -s localhost:$PORT/health >/dev/null && break; sleep 0.1; done
  python3 - "$PORT" "$MODE" <<'PY3' || R=1
import json, sys, urllib.request
port, mode = sys.argv[1], sys.argv[2]
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())
tools = [{"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
kw = {"preserve_thinking": False}
msgs = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "CALL drop.txt"}]
r1 = post({"model": "m", "messages": msgs, "tools": tools, "chat_template_kwargs": kw})
m1 = r1["choices"][0]["message"]
P1, G1 = r1["usage"]["prompt_tokens"], r1["usage"]["completion_tokens"]
msgs += [{"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning_content") or "", "tool_calls": m1.get("tool_calls")},
         {"role": "tool", "tool_call_id": "x", "content": "line one"}, {"role": "user", "content": "thanks"}]
r2 = post({"model": "m", "messages": msgs, "tools": tools, "chat_template_kwargs": kw})
c2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
ok = (c2 >= P1 + G1) if mode == "always" else (c2 < P1 + G1)
want = "kept and reused" if mode == "always" else "dropped as the client asked"
print(("ok   " if ok else "FAIL ") + "preserve_thinking false, --preserve-thinking %s: earlier reasoning %s (%d cached of %d + %d)" % (mode, want, c2, P1, G1))
sys.exit(0 if ok else 1)
PY3
  grep -q "client asked to drop earlier reasoning" /tmp/qe_server_test3.log && echo "ok   dropped reasoning is logged ($MODE)" || { echo "FAIL dropped reasoning is not logged ($MODE)"; R=1; }
done
kill $PID 2>/dev/null; wait $PID 2>/dev/null
exit $R

