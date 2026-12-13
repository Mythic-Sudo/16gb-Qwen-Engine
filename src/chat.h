// Chat prompt rendering and streamed-output splitting (reasoning vs content). Original code.
// ASSUMPTION (round 1): Qwen ChatML layout with <think> blocks and <tool_call> text. Round 2 checks
// it against tokenizer.chat_template from the real GGUF and adjusts.
#pragma once
#include "json.h"
#include <string>

namespace qe {

struct ChatFormat {
    std::string im_start = "<|im_start|>", im_end = "<|im_end|>";
    std::string think_open = "<think>", think_close = "</think>";
};

// messages: OpenAI array; tools: OpenAI "tools" array or null.
// enable_thinking=false pre-fills an empty think block so the model answers directly.
std::string render_chat(const ChatFormat& f, const JValue& messages, const JValue* tools, bool enable_thinking);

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

}  // namespace qe
