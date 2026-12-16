// Chat prompt rendering, streamed-output splitting (reasoning vs content) and tool-call parsing.
// Original code. The layout follows the model's own chat template (tokenizer.chat_template in the
// GGUF, read in round 8): a system block that states the reasoning effort, optional tool schemas,
// <tool_call><function=..><parameter=..> calls, a separate "tool" role, and a generation prompt that
// opens the think block. The template is a format spec; this is a C++ reimplementation of it.
#pragma once
#include "json.h"
#include <string>
#include <vector>

namespace qe {

struct ChatFormat {
    std::string im_start = "<|im_start|>", im_end = "<|im_end|>";
    std::string think_open = "<think>", think_close = "</think>";
};

struct ChatOptions {
    std::string effort = "high";   // xhigh, high, low or off (off: empty think block, answer directly)
    bool preserve_thinking = true; // keep earlier turns' reasoning in the prompt (template default)
};

// One piece of the rendered prompt. Template text (special=true) may hold control tokens such as
// <|im_start|>; message data (special=false) is tokenized as plain text, so a message can never
// smuggle in a control token.
struct ChatSeg {
    std::string text;
    bool special;
};

// messages: OpenAI array; tools: OpenAI "tools" array or null. Returns false with *err on input
// the template rejects (unknown role, unsupported content part).
bool render_chat(const ChatFormat& f, const JValue& messages, const JValue* tools, const ChatOptions& o,
                 std::vector<ChatSeg>* out, std::string* err);
std::string join_segs(const std::vector<ChatSeg>& s);

// JSON text as Python's json.dumps(ensure_ascii=False) writes it (", " and ": " separators), which
// is what the template's tojson filter produces.
std::string py_json(const JValue& v);

// Incremental splitter: feed decoded text, get reasoning / content deltas. Tags split across
// tokens are held back until they can be decided.
class ThinkSplitter {
public:
    ThinkSplitter(const ChatFormat& f, bool starts_inside_think) : f_(f), in_think_(starts_inside_think) {}
    void feed(const std::string& text, std::string* reasoning, std::string* content);
    void flush(std::string* reasoning, std::string* content);
    bool in_think() const { return in_think_; }
    bool seen_close() const { return seen_close_; }

private:
    const ChatFormat& f_;
    bool in_think_;
    bool seen_close_ = false;
    bool strip_nl_ = false;
    std::string pending_;
};

struct ToolCall {
    std::string id, name, arguments;  // arguments: compact JSON object text
};

// A streamed piece of a tool call, as OpenAI streams them: the first piece of a call carries its id
// and name (with_head), later pieces add text to its arguments. The pieces of one call, joined, give
// the finished call's arguments.
struct ToolDelta {
    int index = 0;
    bool with_head = false;
    std::string id, name, args;
};

// Pulls <tool_call>...</tool_call> blocks out of the content stream. Text outside the blocks passes
// through; a tail that could start a block is held back. Both the model's own format
// (<function=name><parameter=p>value</parameter></function>) and a JSON body {"name","arguments"}
// are read. Parameter values become JSON by the tool's schema type (strings stay strings).
class ToolCallParser {
public:
    explicit ToolCallParser(const JValue* tools) : tools_(tools) {}
    // deltas (optional): the calls as they form, named as soon as <function=name> is read and each
    // parameter added once its </parameter> is read (round 56: an agent sees the call start right after
    // the prompt, not after the whole call is generated)
    void feed(const std::string& text, std::string* content, std::vector<ToolCall>* calls,
              std::vector<ToolDelta>* deltas = nullptr);
    void flush(std::string* content, std::vector<ToolCall>* calls,
               std::vector<ToolDelta>* deltas = nullptr);  // an unfinished block comes back as text
    int count() const { return n_calls_; }

private:
    bool parse_block(const std::string& body, ToolCall* c) const;
    void stream_part(std::vector<ToolDelta>* deltas);
    // the call being read: named and partly streamed (head_sent), its id, and its arguments text so far
    bool head_sent_ = false;
    std::string cur_id_, cur_name_, streamed_;
    const JValue* param_schema(const std::string& fn, const std::string& param) const;
    const JValue* tools_;
    std::string pending_;
    bool in_call_ = false;
    int n_calls_ = 0;
};

}  // namespace qe
