#!/usr/bin/env python3
"""OpenBot / Pi shaped agent traffic against a running qe-server, timing the first token of every request.

The client sends what a Pi-based agent sends: a long fixed system prompt (about --sys-tokens tokens of
agent rules, skills and workspace notes, ending with the date and working directory like Pi's), Pi's
coding tools (read, bash, edit, write, grep, find, ls), thinking on with a budget, streamed answers with
usage, and the whole history on every request with earlier reasoning sent back as reasoning_content.

Phases (--phase all runs 1 to 4; the run script restarts the server and then runs --phase restart):
  1. chat A: first request (cold), tool turns until the answer, then a new user message, more turns
  2. chat B: a new chat with the same system prompt and tools (another OpenBot thread)
  3. a side request (a short title prompt with no tools), then chat A again with one more message
  4. chat A's last request repeated: the reply must be the same text (greedy)
  restart: a new chat C on a fresh server (the shared prefix comes back from the SSD)

Prints one line per request and writes --json. Exit 1 when a check fails.

  python3 tests/test_openbot.py --url http://127.0.0.1:8095 [--sys-tokens 20000] [--phase all|restart] [--pause S] [--no-reasoning-back] [--json f]
"""
import json, random, sys, time, urllib.request

a = sys.argv
arg = lambda f, d: a[a.index(f) + 1] if f in a else d
URL = arg("--url", "http://127.0.0.1:8095").rstrip("/")
SYS_TOKENS = int(arg("--sys-tokens", "20000"))
PHASE = arg("--phase", "all")
BUDGET = int(arg("--think", "256"))
MAXTOK = int(arg("--max-tokens", "700"))
NO_REASONING_BACK = "--no-reasoning-back" in sys.argv
# round 55: seconds between requests (a tool runs, a person types); the server may use the gap
PAUSE = float(arg("--pause", "0"))
rows, checks, fails = [], [], 0


def check(cond, msg):
    global fails
    checks.append((bool(cond), msg))
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    fails += 0 if cond else 1


# ------------------------------------------------------------------ the fixed prefix (deterministic)
def system_prompt(target_tokens):
    rnd = random.Random(52)
    words = ("agent workspace repository branch commit test build file function module error log user task "
             "thread message tool result review change config server client request response cache memory "
             "plan step check note skill channel schedule report summary context history output input").split()
    verbs = "read write check run keep update avoid prefer confirm explain list compare fix verify record".split()
    parts = ["You are an expert coding assistant operating inside OpenBot, a multi-agent workspace. "
             "You help users by reading files, executing commands, editing code, and writing new files.\n\n"
             "Available tools:\n- read: Read file contents\n- bash: Execute bash commands (ls, grep, find, etc.)\n"
             "- edit: Make surgical edits to files (find exact text and replace)\n- write: Create or overwrite files\n"
             "- grep: Search file contents\n- find: Find files by name\n- ls: List directory contents\n\n"
             "Guidelines:\n- Use bash for file operations like ls, rg, find\n- Use read to examine files before editing\n"
             "- Use edit for precise changes (old text must match exactly)\n- Be concise in your responses\n"
             "- Show file paths clearly when working with files\n"]
    n_chars, sec = 0, 0
    while n_chars < target_tokens * 4:  # about 4 characters a token for this kind of text
        sec += 1
        lines = ["\n## Workspace skill %d: %s %s\n" % (sec, rnd.choice(words), rnd.choice(words))]
        for r in range(rnd.randint(6, 14)):
            s = " ".join(rnd.choice(words) for _ in range(rnd.randint(6, 16)))
            lines.append("- %s the %s %s: %s.\n" % (rnd.choice(verbs).capitalize(), rnd.choice(words), rnd.choice(words), s))
        if sec % 5 == 0:
            lines.append("```json\n" + json.dumps({"name": "skill_%d" % sec, "triggers": rnd.sample(words, 4),
                                                   "limits": {"max_files": rnd.randint(5, 50), "timeout_s": rnd.randint(10, 600)}}) + "\n```\n")
        part = "".join(lines)
        parts.append(part)
        n_chars += len(part)
    parts.append("\nCurrent date: 2026-12-16\nCurrent working directory: /Users/me/projects/demo")
    return "".join(parts)


def tool(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    tool("read", "Read the contents of a file. Supports text files and images. For text files, output is truncated "
         "to 2000 lines or 50KB. Use offset/limit for large files.",
         {"path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
          "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
          "limit": {"type": "number", "description": "Maximum number of lines to read"}}, ["path"]),
    tool("bash", "Execute a bash command in the current working directory. Returns stdout and stderr.",
         {"command": {"type": "string", "description": "Bash command to execute"},
          "timeout": {"type": "number", "description": "Timeout in seconds (optional)"}}, ["command"]),
    tool("edit", "Edit a file by replacing exact text. The oldText must match exactly (including whitespace).",
         {"path": {"type": "string"}, "oldText": {"type": "string"}, "newText": {"type": "string"}}, ["path", "oldText", "newText"]),
    tool("write", "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
         {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    tool("grep", "Search file contents for a pattern. Returns matching lines with file paths and line numbers.",
         {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"]),
    tool("find", "Search for files by glob pattern.", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"]),
    tool("ls", "List directory contents.", {"path": {"type": "string"}}, []),
]

README = ("# demo\n\nA small web service that turns uploaded CSV files into charts.\n\n## Layout\n- src/server.py: HTTP routes\n"
          "- src/charts.py: chart rendering\n- tests/: pytest suite\n\n## Running\n    pip install -r requirements.txt\n"
          "    python -m src.server --port 8000\n")
SERVER = "\n".join("def route_%d(request):\n    data = parse(request.body)\n    return render(data, kind='%s')\n" % (i, k)
                   for i, k in enumerate(["bar", "line", "pie", "scatter"] * 6))


def fake_tool(name, args):
    p = str(args.get("path") or args.get("pattern") or args.get("command") or "")
    if name == "ls" or (name == "bash" and p.strip().startswith("ls")):
        return "README.md\nrequirements.txt\nsrc/\ntests/\n"
    if name == "read":
        return README if "README" in p else SERVER if "server" in p else "flask==3.0\nmatplotlib==3.9\n"
    if name in ("grep", "find"):
        return "src/server.py:3:    return render(data, kind='bar')\nsrc/charts.py:12:def render(data, kind):\n"
    if name == "bash":
        return "README.md  requirements.txt  src  tests\n"
    return "ok"


def stream(messages, label, tools=True, think=True, max_tokens=None):
    body = {"model": "mac-mini-local", "messages": messages, "stream": True, "stream_options": {"include_usage": True},
            "max_completion_tokens": max_tokens or MAXTOK, "temperature": 0, "store": False}
    if think: body["thinking_budget_tokens"] = BUDGET
    else: body["reasoning_effort"] = "none"
    if tools: body["tools"] = TOOLS
    if PAUSE > 0 and rows: time.sleep(PAUSE)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    out = {"content": "", "reasoning": "", "calls": {}, "finish": None, "usage": {}, "timings": {}, "ttft": None}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            ev = json.loads(data)
            if ev.get("usage"): out["usage"] = ev["usage"]
            if ev.get("timings"): out["timings"] = ev["timings"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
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
    u, tm = out["usage"], out["timings"]
    row = {"req": label, "ttft_s": round(out["ttft"] or 0, 2), "prompt": u.get("prompt_tokens"),
           "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "new": tm.get("prompt_n"),
           "source": tm.get("cache_source"), "store_read_mb": round(tm.get("store_read_mb", 0)), "restore_s": round(tm.get("store_restore_s", 0), 2),
           "store_write_mb": round(tm.get("store_written_mb", 0)), "save_s": round(tm.get("store_save_s", 0), 2),
           "out": u.get("completion_tokens"), "decode_tps": round(tm.get("decode_tps", 0), 1), "finish": out["finish"],
           "calls": [c["function"]["name"] for c in out["calls"].values()],
           "expert_mb": round(tm.get("expert_read_mb", 0)), "expert_wait_s": round(tm.get("expert_wait_s", 0), 2),
           "kept_reply": int(tm.get("kept_reply_tokens", 0)), "prompt_s": round(tm.get("prefill_s", 0), 2),
           # round 55: where the first token's time went (server side)
           "parts": {k: round(tm.get(k, 0), 3) for k in ("queue_s", "tokenize_s", "prompt_batch_s", "prompt_last_s", "checkpoint_s",
                                                         "prompt_device_s", "prompt_device_wait_s", "first_token_s", "store_restore_s", "store_save_s",
                                                         "prompt_device_gap_s", "prompt_device_buffers", "prompt_syncs", "prompt_one_pass")}}
    rows.append(row)
    print("%-14s first token %6.2fs | prompt %6s cached %6s new %5s from %-6s | store read %4d MB %.2fs, wrote %4d MB %.2fs | out %4s %5.1f t/s %s%s | prompt %.2fs, experts %d MB, waited %.2fs, kept reply %d"
          % (label, row["ttft_s"], row["prompt"], row["cached"], row["new"], row["source"], row["store_read_mb"], row["restore_s"],
             row["store_write_mb"], row["save_s"], row["out"], row["decode_tps"], row["finish"],
             (" " + "+".join(row["calls"])) if row["calls"] else "", row["prompt_s"], row["expert_mb"], row["expert_wait_s"], row["kept_reply"]), flush=True)
    return out


def agent_loop(msgs, label, max_steps=4):
    """Runs tool turns until the model answers. Returns the reply of the last request."""
    for step in range(max_steps):
        r = stream(msgs, "%s.%d" % (label, step + 1))
        calls = [r["calls"][k] for k in sorted(r["calls"])]
        # --no-reasoning-back: send the turn back without its reasoning, as Pi does without the Qwen
        # thinking format (round 56: the server restores it)
        back = {} if NO_REASONING_BACK else {"reasoning_content": r["reasoning"]}
        msgs.append({"role": "assistant", "content": r["content"], **back,
                     **({"tool_calls": calls} if calls else {})})
        if not calls:
            return r
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except ValueError:
                args = {}
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": fake_tool(c["function"]["name"], args)})
    return r


SYS = system_prompt(SYS_TOKENS)
result = {"sys_chars": len(SYS)}
if PHASE == "all":
    A = [{"role": "system", "content": SYS},
         {"role": "user", "content": "What does this project do? Look at the files first, then answer in two sentences."}]
    agent_loop(A, "A1")
    first = rows[0]
    check(first["prompt"] and first["prompt"] >= SYS_TOKENS * 0.6, "system prompt is long: %s tokens" % first["prompt"])
    for i in range(1, len(rows)):
        check((rows[i]["cached"] or 0) >= (rows[i - 1]["prompt"] or 0) - 1,
              "%s reuses the last prompt (%s cached of %s)" % (rows[i]["req"], rows[i]["cached"], rows[i - 1]["prompt"]))
    n0 = len(rows)
    A.append({"role": "user", "content": "Which file renders the charts? Check with grep before you answer."})
    agent_loop(A, "A2")
    check((rows[n0]["cached"] or 0) >= (rows[n0 - 1]["prompt"] or 0) - 1,
          "new message A2 reuses the chat (%s cached of %s)" % (rows[n0]["cached"], rows[n0 - 1]["prompt"]))
    # another thread with the same agent: same system prompt and tools
    B = [{"role": "system", "content": SYS}, {"role": "user", "content": "List the files in src and tell me how many there are."}]
    nb = len(rows)
    agent_loop(B, "B1", max_steps=2)
    check((rows[nb]["cached"] or 0) >= (first["prompt"] or 0) * 0.8,
          "new chat B reuses the shared prefix (%s cached, from %s)" % (rows[nb]["cached"], rows[nb]["source"]))
    # a side request (a title for the chat), then back to chat A
    stream([{"role": "user", "content": "Write a 4-word title for a chat about CSV charts."}], "side", tools=False, think=False, max_tokens=24)
    A.append({"role": "user", "content": "Thanks. In one sentence, how would I run the tests?"})
    na = len(rows)
    r_last = agent_loop(A, "A3", max_steps=2)
    check((rows[na]["cached"] or 0) >= (rows[nb - 1]["prompt"] or 0) - 1,
          "back in chat A after B and the side request (%s cached, from %s)" % (rows[na]["cached"], rows[na]["source"]))
    # the last request again: the same greedy reply
    again = stream(A[:-1], "A3 again")
    check(again["content"] == r_last["content"] and again["reasoning"] == r_last["reasoning"],
          "repeated request gives the same reply (%d chars)" % len(r_last["content"]))
else:
    C = [{"role": "system", "content": SYS}, {"role": "user", "content": "Is there a requirements file? Answer yes or no after checking."}]
    agent_loop(C, "C1", max_steps=2)
    check(rows[0]["source"] == "disk" and (rows[0]["cached"] or 0) >= SYS_TOKENS * 0.6,
          "after a restart the shared prefix comes from the SSD (%s cached, from %s)" % (rows[0]["cached"], rows[0]["source"]))

print("test_openbot %s: ok %d, FAIL %d" % (PHASE, len(checks) - fails, fails))
if "--json" in a:
    result.update(rows=rows, checks=checks)
    json.dump(result, open(arg("--json", ""), "w"), indent=1)
sys.exit(1 if fails else 0)
