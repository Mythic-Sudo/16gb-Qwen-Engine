// Streamed tool calls (round 56): fed one character at a time, the pieces of each call joined must equal
// the finished call (id, name, arguments), and the name must come before the call ends.
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "../src/chat.h"
#include "../src/json.h"

using namespace qe;

static int fails = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++fails;
}

static void run(const char* name, const std::string& text, const JValue* tools, bool truncated, int want_calls) {
    ToolCallParser p(tools);
    std::string content;
    std::vector<ToolCall> calls;
    std::vector<ToolDelta> deltas;
    std::map<int, size_t> head_at;  // character count when the call was named
    std::map<int, std::string> id, nm, args;
    for (size_t i = 0; i < text.size(); ++i) {
        std::vector<ToolDelta> d;
        p.feed(text.substr(i, 1), &content, &calls, &d);
        for (auto& x : d) {
            if (x.with_head) { head_at[x.index] = i + 1; id[x.index] = x.id; nm[x.index] = x.name; }
            args[x.index] += x.args;
        }
    }
    std::vector<ToolDelta> d;
    p.flush(&content, &calls, &d);
    for (auto& x : d) {
        if (x.with_head) { head_at[x.index] = text.size(); id[x.index] = x.id; nm[x.index] = x.name; }
        args[x.index] += x.args;
    }
    bool ok = (int)calls.size() == want_calls && head_at.size() == calls.size();
    for (size_t k = 0; ok && k < calls.size(); ++k) {
        ok = id[(int)k] == calls[k].id && nm[(int)k] == calls[k].name && args[(int)k] == calls[k].arguments;
        JValue j;
        std::string err;
        ok = ok && json_parse(args[(int)k], &j, &err) && j.kind == JValue::OBJ;
    }
    std::string desc = std::string(name) + ": " + std::to_string(calls.size()) + " calls";
    for (auto& c : calls) desc += " " + c.name + c.arguments;
    if (!content.empty()) desc += " | content " + content;
    check(ok, desc);
    (void)truncated;
}

int main() {
    JValue tools;
    std::string err;
    json_parse(R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"opts":{"type":"object"}}}}},
                   {"type":"function","function":{"name":"ls","parameters":{"type":"object","properties":{"dir":{"type":"string"}}}}}])",
               &tools, &err);
    run("one call", "Let me look.\n<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>", &tools, false, 1);
    run("two calls", "<tool_call>\n<function=read>\n<parameter=path>\nx \"q\" <b>\n</parameter>\n<parameter=opts>\n{\"a\": [1,2]}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=ls>\n<parameter=dir>\n.\n</parameter>\n</function>\n</tool_call>", &tools, false, 2);
    run("no parameters", "<tool_call>\n<function=ls>\n</function>\n</tool_call>", &tools, false, 1);
    run("json body", "<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"dir\": \"/tmp\"}}\n</tool_call>", &tools, false, 1);
    run("same parameter twice", "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>", &tools, false, 1);
    run("reply ends inside a call", "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n<parameter=lim", &tools, true, 1);
    run("unknown tool, untyped", "<tool_call>\n<function=other>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>", &tools, false, 1);
    run("not a call", "<tool_call>\nhello\n</tool_call> after", &tools, false, 0);
    // the name comes as soon as <function=name> is read, well before the call ends
    {
        ToolCallParser p(&tools);
        std::string c;
        std::vector<ToolCall> calls;
        std::vector<ToolDelta> d;
        p.feed("<tool_call>\n<function=read>\n<parameter=path>\n", &c, &calls, &d);
        check(d.size() == 1 && d[0].with_head && d[0].name == "read" && calls.empty(), "named before the call ends");
    }
    std::printf("test_toolstream: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
