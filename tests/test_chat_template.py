#!/usr/bin/env python3
"""The server's prompt renderer (src/chat.cpp) against the model's own chat template, rendered with
jinja2 as transformers renders it (tojson = json.dumps(ensure_ascii=False), trim_blocks,
lstrip_blocks, generation blocks pass through). The template text is the GGUF's
tokenizer.chat_template (tests/data/chat_template.jinja, model data). Tool-call arguments go to the
C++ renderer as JSON strings, as OpenAI clients send them, and to jinja2 as dicts."""
import copy, json, subprocess, sys, os
import jinja2
from jinja2.ext import Extension
from jinja2 import nodes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)

def raise_exception(m):
    raise RuntimeError(m)

env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
tmpl = env.from_string(open(os.path.join(ROOT, "tests/data/chat_template.jinja")).read())

def ref(case):
    kw = {"messages": case["messages"], "add_generation_prompt": True}
    if case.get("tools"): kw["tools"] = case["tools"]
    eff = case.get("effort", "high")
    if eff == "off": kw["enable_thinking"] = False
    else: kw["reasoning_effort"] = eff
    if "preserve_thinking" in case: kw["preserve_thinking"] = case["preserve_thinking"]
    return tmpl.render(**kw)

def ours(case):
    c = copy.deepcopy(case)
    for m in c["messages"]:
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            if isinstance(f.get("arguments"), dict): f["arguments"] = json.dumps(f["arguments"])
    r = subprocess.run([os.path.join(ROOT, "build/chat_render")], input=json.dumps(c).encode(), capture_output=True)
    return r.stdout.decode()

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file. Returns ünïcode text.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                         "required": ["path"]}}},
         {"function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}},
         {"name": "bare", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}]
call = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
    "plain": {"messages": [{"role": "user", "content": "hi"}]},
    "system low": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "héllo 🙂"}], "effort": "low"},
    "off": {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": " b \n"}, {"role": "user", "content": "c"}], "effort": "off"},
    "xhigh": {"messages": [{"role": "user", "content": "x"}], "effort": "xhigh"},
    "tools": {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "read a.txt"}], "tools": TOOLS},
    "reasoning kept": {"messages": [{"role": "user", "content": "q1"},
                                    {"role": "assistant", "reasoning_content": "\n think 1 \n", "content": "\nans 1\n"},
                                    {"role": "user", "content": "q2"}]},
    "reasoning dropped": {"messages": [{"role": "user", "content": "q1"},
                                       {"role": "assistant", "reasoning_content": "think 1", "content": "ans 1"},
                                       {"role": "user", "content": "q2"},
                                       {"role": "assistant", "reasoning": "think 2", "content": "ans 2"}],
                          "preserve_thinking": False},
    "agent loop": {"tools": TOOLS, "messages": [
        {"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "fix it"},
        {"role": "assistant", "reasoning_content": "I need files.", "content": "", "tool_calls": [
            call("c1", "read_file", {"path": "a.txt", "limit": 5}), call("c2", "bash", {"cmd": "ls -la"})]},
        {"role": "tool", "tool_call_id": "c2", "content": "a.txt\nb.txt"},
        {"role": "tool", "tool_call_id": "c1", "content": "line \"1\""},
        {"role": "assistant", "content": "Done.", "tool_calls": [call("c3", "bare", {"x": 1.5, "y": [1, {"z": True}], "s": "é"})]},
        {"role": "tool", "tool_call_id": "zz", "content": "unmatched"},
        {"role": "tool", "tool_call_id": "c3", "content": [{"type": "text", "text": "part"}]},
        {"role": "user", "content": [{"type": "text", "text": "and "}, {"type": "text", "text": "more"}]}]},
    "developer": {"messages": [{"role": "developer", "content": "dev rules"}, {"role": "user", "content": "u"}]},
    "null content": {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": None,
                     "tool_calls": [call("a", "read_file", {"path": "x"})]}, {"role": "tool", "tool_call_id": "a", "content": "y"}], "tools": TOOLS},
}
fails = 0
for name, case in cases.items():
    want, got = ref(case), ours(case)
    ok = want == got
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
        print("  first difference at", i, "\n  template:", repr(want[max(0, i - 60):i + 60]), "\n  ours:    ", repr(got[max(0, i - 60):i + 60]))
print("test_chat_template: ok" if not fails else f"test_chat_template: {fails} FAILURES")
sys.exit(1 if fails else 0)
