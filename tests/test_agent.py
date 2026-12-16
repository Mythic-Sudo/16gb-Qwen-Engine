#!/usr/bin/env python3
"""Agent-style check of a running qe-server with the real model: thinking, streamed and plain
answers, tool calls in and out, tool results over several turns, and prompt reuse between turns.
Requests are shaped like a coding agent's (stream_options.include_usage, max_completion_tokens,
reasoning_effort, store=false, tools). Prints one line per check and a compact table of turns.

  python3 tests/test_agent.py --url http://127.0.0.1:8095 [--json out.json]
"""
import json, sys, time, urllib.request

a = sys.argv
arg = lambda f, d: a[a.index(f) + 1] if f in a else d
URL = arg("--url", "http://127.0.0.1:8095").rstrip("/")
BUDGET = int(arg("--think", "256"))
fails, checks, turns = 0, [], []


def check(cond, msg):
    global fails
    checks.append((bool(cond), msg))
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    fails += 0 if cond else 1


def chat(messages, tools=None, stream=True, max_tokens=512, effort="high", extra=None):
    body = {"model": "mac-mini-local", "messages": messages, "stream": stream, "max_completion_tokens": max_tokens,
            "temperature": 0, "store": False, "reasoning_effort": effort, "thinking_budget_tokens": BUDGET}
    if stream: body["stream_options"] = {"include_usage": True}
    if tools: body["tools"] = tools
    if extra: body.update(extra)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    out = {"content": "", "reasoning": "", "calls": {}, "finish": None, "usage": {}, "ttft": None, "role": None}
    with urllib.request.urlopen(req, timeout=900) as r:
        if not stream:
            j = json.loads(r.read())
            m = j["choices"][0]["message"]
            out.update(content=m.get("content") or "", reasoning=m.get("reasoning_content") or "", finish=j["choices"][0]["finish_reason"],
                       usage=j.get("usage", {}), ttft=j.get("timings", {}).get("ttft_s"), role=m.get("role"),
                       calls={i: c for i, c in enumerate(m.get("tool_calls") or [])})
            return out
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            ev = json.loads(data)
            if ev.get("usage"): out["usage"] = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("role"): out["role"] = d["role"]
                if (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")) and out["ttft"] is None:
                    out["ttft"] = time.time() - t0
                out["content"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or ""
                for tc in d.get("tool_calls") or []:
                    c = out["calls"].setdefault(tc.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"): c["id"] = tc["id"]
                    f = tc.get("function") or {}
                    c["function"]["name"] += f.get("name") or ""
                    c["function"]["arguments"] += f.get("arguments") or ""
                if ch.get("finish_reason"): out["finish"] = ch["finish_reason"]
    return out


def note(label, r):
    u = r["usage"]
    turns.append({"turn": label, "ttft_s": round(r["ttft"] or 0, 2), "prompt": u.get("prompt_tokens"),
                  "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "out": u.get("completion_tokens"),
                  "reasoning_chars": len(r["reasoning"]), "calls": [c["function"]["name"] for c in r["calls"].values()], "finish": r["finish"]})


# 1. plain thinking answer, streamed
r = chat([{"role": "user", "content": "What is 17 times 23? Reply with the number only."}], max_tokens=600)
note("math", r)
check(r["role"] == "assistant", "stream names the assistant role")
check(len(r["reasoning"].strip()) > 0, "thinking streams as reasoning_content (%d chars)" % len(r["reasoning"]))
check("391" in r["content"], "answer in content: %r" % r["content"][:60])
check("<think>" not in r["content"] and "</think>" not in r["content"], "no think tags in content")
check(r["finish"] == "stop", "finish_reason stop (%s)" % r["finish"])

# 2. thinking off
r = chat([{"role": "user", "content": "Say hello in one word."}], effort="none", max_tokens=32)
check(r["reasoning"] == "" and r["content"].strip() != "", "reasoning_effort none: answer only (%r)" % r["content"][:40])

# 3. coding agent loop with tools
TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List the entries of a directory.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory path"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file and return its contents.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer", "description": "Optional line limit"}},
                    "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command and return stdout and stderr.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a text file, replacing it.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
]
RULES = "\n".join("- Rule %d: prefer small, verifiable steps; read files before editing them; explain changes briefly; "
                  "never invent file contents; use the tools for anything about the workspace." % i for i in range(1, 41))
SYSTEM = ("You are a coding agent working in a user's repository through tools. Call a tool whenever you need "
          "information about the workspace. When you have enough information, answer the user directly.\n\n" + RULES)
FAKE = {"list_dir": "README.md\nsrc/\ntests/\nMakefile\nbench.sh",
        "read_file": "# qwen4-engine\nA from-scratch Metal inference engine for Qwen4-35B-A3B on a 16 GB Mac mini, "
                     "with an OpenAI-compatible server on port 8095.\n",
        "bash": "README.md  Makefile  bench.sh  src  tests\n", "write_file": "ok"}
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Look at the files in the current directory, read README.md, and tell me in one sentence what this project is."}]
prev_prompt, all_calls, final = None, 0, None
for step in range(5):
    r = chat(msgs, tools=TOOLS, max_tokens=700)
    note("agent %d" % (step + 1), r)
    cached = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    if prev_prompt is not None:
        check(cached >= prev_prompt - 1, "turn %d reuses the earlier prompt (%d cached of the last prompt's %d)" % (step + 1, cached, prev_prompt))
    prev_prompt = r["usage"].get("prompt_tokens") or 0
    calls = [r["calls"][k] for k in sorted(r["calls"])]
    if not calls:
        final = r
        break
    all_calls += len(calls)
    good = r["finish"] == "tool_calls"
    for c in calls:
        try:
            args = json.loads(c["function"]["arguments"])
        except ValueError:
            args = None
        good = good and c["function"]["name"] in FAKE and isinstance(args, dict) and bool(c["id"])
    check(good, "turn %d tool calls well formed: %s" % (step + 1, ", ".join(c["function"]["name"] + c["function"]["arguments"][:60] for c in calls)))
    check("<tool_call>" not in r["content"] and "<function=" not in r["content"], "turn %d no call markup in content" % (step + 1))
    msgs.append({"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"], "tool_calls": calls})
    for c in calls:
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": FAKE.get(c["function"]["name"], "error: unknown tool")})
check(all_calls >= 1, "the model called tools (%d calls)" % all_calls)
check(final is not None and final["finish"] == "stop" and final["content"].strip() != "", "final answer after the tools")
check(final is not None and ("engine" in final["content"].lower() or "inference" in final["content"].lower()),
      "answer uses the tool result: %r" % (final["content"][:100] if final else None))

# 4. the same first agent request without streaming
r = chat(msgs[:2], tools=TOOLS, stream=False, max_tokens=700)
note("plain", r)
check(r["finish"] == "tool_calls" and len(r["calls"]) >= 1 and r["content"].find("<tool_call>") < 0,
      "non-streamed response carries tool_calls (%s)" % r["finish"])

print("turns: " + " | ".join("%s: ttft %.2fs, prompt %s, cached %s, out %s%s" % (t["turn"], t["ttft_s"], t["prompt"], t["cached"], t["out"],
                                                                            (", calls " + "+".join(t["calls"])) if t["calls"] else "") for t in turns))
print("test_agent: ok %d, FAIL %d" % (len(checks) - fails, fails))
if "--json" in a:
    json.dump({"checks": checks, "turns": turns}, open(arg("--json", ""), "w"), indent=1)
sys.exit(1 if fails else 0)
