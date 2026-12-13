// Original code.
#include "chat.h"

namespace qe {

static std::string content_text(const JValue* c) {
    if (!c) return "";
    if (c->kind == JValue::STR) return c->s;
    if (c->kind == JValue::ARR) {  // [{type:text,text:...}, ...]
        std::string r;
        for (auto& part : c->a)
            if (part.kind == JValue::OBJ && part.get_str("type") == "text") r += part.get_str("text");
        return r;
    }
    return "";
}

std::string render_chat(const ChatFormat& f, const JValue& messages, const JValue* tools, bool enable_thinking) {
    std::string out;
    size_t start = 0;
    std::string system;
    bool has_system = false;
    if (!messages.a.empty() && messages.a[0].get_str("role") == "system") {
        system = content_text(messages.a[0].get("content"));
        has_system = true;
        start = 1;
    }
    bool has_tools = tools && tools->kind == JValue::ARR && !tools->a.empty();
    if (has_system || has_tools) {
        out += f.im_start + "system\n" + system;
        if (has_tools) {
            if (has_system) out += "\n\n";
            out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            for (auto& t : tools->a) out += "\n" + t.dump();
            out += "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                   "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
                   "<args-json-object>}\n</tool_call>";
        }
        out += f.im_end + "\n";
    }
    for (size_t i = start; i < messages.a.size(); ++i) {
        const JValue& m = messages.a[i];
        std::string role = m.get_str("role");
        std::string text = content_text(m.get("content"));
        if (role == "tool") {
            bool prev_tool = i > start && messages.a[i - 1].get_str("role") == "tool";
            bool next_tool = i + 1 < messages.a.size() && messages.a[i + 1].get_str("role") == "tool";
            if (!prev_tool) out += f.im_start + "user";
            out += "\n<tool_response>\n" + text + "\n</tool_response>";
            if (!next_tool) out += f.im_end + "\n";
            continue;
        }
        if (role == "assistant") {
            out += f.im_start + "assistant\n";
            std::string reasoning = m.get_str("reasoning_content");
            if (!reasoning.empty()) out += f.think_open + "\n" + reasoning + "\n" + f.think_close + "\n\n";
            out += text;
            if (const JValue* tc = m.get("tool_calls")) {
                for (auto& call : tc->a) {
                    const JValue* fn = call.get("function");
                    if (!fn) continue;
                    JValue c = JValue::obj();
                    c.set("name", JValue::str(fn->get_str("name")));
                    const JValue* args = fn->get("arguments");
                    JValue parsed;
                    std::string err;
                    if (args && args->kind == JValue::STR && json_parse(args->s, &parsed, &err)) c.set("arguments", parsed);
                    else if (args) c.set("arguments", *args);
                    if (!text.empty() || &call != &tc->a.front()) out += "\n";
                    out += "<tool_call>\n" + c.dump() + "\n</tool_call>";
                }
            }
            out += f.im_end + "\n";
            continue;
        }
        out += f.im_start + role + "\n" + text + f.im_end + "\n";
    }
    out += f.im_start + "assistant\n";
    if (!enable_thinking) out += f.think_open + "\n\n" + f.think_close + "\n\n";
    return out;
}

// longest suffix of s that is a proper prefix of tag
static size_t partial_tag(const std::string& s, const std::string& tag) {
    size_t maxk = std::min(s.size(), tag.size() - 1);
    for (size_t k = maxk; k > 0; --k)
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

void ThinkSplitter::feed(const std::string& text, std::string* reasoning, std::string* content) {
    pending_ += text;
    for (;;) {
        if (strip_nl_) {  // drop the newlines that conventionally follow a tag, even across tokens
            size_t k = 0;
            while (k < pending_.size() && pending_[k] == '\n') ++k;
            pending_.erase(0, k);
            if (!pending_.empty()) strip_nl_ = false;
        }
        const std::string& tag = in_think_ ? f_.think_close : f_.think_open;
        size_t p = pending_.find(tag);
        if (p != std::string::npos) {
            std::string before = pending_.substr(0, p);
            (in_think_ ? *reasoning : *content) += before;
            pending_.erase(0, p + tag.size());
            if (in_think_) seen_close_ = true;
            in_think_ = !in_think_;
            strip_nl_ = true;
            continue;
        }
        size_t keep = partial_tag(pending_, tag);
        (in_think_ ? *reasoning : *content) += pending_.substr(0, pending_.size() - keep);
        pending_.erase(0, pending_.size() - keep);
        return;
    }
}

void ThinkSplitter::flush(std::string* reasoning, std::string* content) {
    (in_think_ ? *reasoning : *content) += pending_;
    pending_.clear();
}

}  // namespace qe
