// Original code.
#include "chat.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace qe {

// ---------------------------------------------------------------- Python-style JSON (tojson)
static std::string py_num(double n) {
    char buf[40];
    if (std::isfinite(n) && n == std::floor(n) && std::fabs(n) < 1e15) {
        std::snprintf(buf, sizeof buf, "%lld", (long long)n);
        return buf;
    }
    for (int p = 1; p <= 17; ++p) {  // shortest text that reads back the same (Python repr)
        std::snprintf(buf, sizeof buf, "%.*g", p, n);
        if (std::strtod(buf, nullptr) == n) break;
    }
    return buf;
}

std::string py_json(const JValue& v) {
    switch (v.kind) {
        case JValue::NUL: return "null";
        case JValue::BOOL: return v.b ? "true" : "false";
        case JValue::NUM: return py_num(v.n);
        case JValue::STR: return "\"" + json_escape(v.s) + "\"";
        case JValue::ARR: {
            std::string r = "[";
            for (size_t i = 0; i < v.a.size(); ++i) { if (i) r += ", "; r += py_json(v.a[i]); }
            return r + "]";
        }
        case JValue::OBJ: {
            std::string r = "{";
            for (size_t i = 0; i < v.o.size(); ++i) {
                if (i) r += ", ";
                r += "\"" + json_escape(v.o[i].first) + "\": " + py_json(v.o[i].second);
            }
            return r + "}";
        }
    }
    return "null";
}

static std::string strip(const std::string& s) {
    const char* ws = " \t\n\r\f\v";
    size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(ws);
    return s.substr(a, b - a + 1);
}

static bool has_key(const JValue& o, const std::string& k) {
    if (o.kind != JValue::OBJ) return false;
    for (auto& kv : o.o) if (kv.first == k) return true;
    return false;
}

// render_content of the template: string, list of parts, null, or anything else as JSON
static bool content_text(const JValue* c, std::string* out, std::string* err) {
    out->clear();
    if (!c || c->kind == JValue::NUL) return true;
    if (c->kind == JValue::STR) { *out = c->s; return true; }
    if (c->kind == JValue::ARR) {
        for (auto& part : c->a) {
            if (part.kind == JValue::STR) { *out += part.s; continue; }
            std::string ty = part.kind == JValue::OBJ ? part.get_str("type") : "";
            if (ty == "text") { *out += part.get_str("text"); continue; }
            *err = ty.empty() ? "unexpected content part" : "content part type '" + ty + "' is not supported by this server (text only)";
            return false;
        }
        return true;
    }
    *out = py_json(*c);
    return true;
}

static std::string reasoning_text(const JValue* r) {
    if (!r || r->kind == JValue::NUL) return "";
    if (r->kind == JValue::STR) return r->s;
    if (r->kind == JValue::ARR) {
        std::string s;
        for (auto& it : r->a) {
            if (it.kind == JValue::STR) s += it.s;
            else if (it.kind == JValue::OBJ && (!has_key(it, "type") || it.get_str("type") == "text" ||
                                                (it.get("type") && it.get("type")->kind == JValue::NUL)))
                s += it.get_str("text");
            else s += py_json(it);
        }
        return s;
    }
    return py_json(*r);
}

static bool text_only(const JValue* c) {
    if (!c || c->kind == JValue::NUL || c->kind == JValue::STR) return true;
    if (c->kind == JValue::ARR) {
        for (auto& p : c->a)
            if (p.kind != JValue::STR && !(p.kind == JValue::OBJ && p.get_str("type") == "text")) return false;
        return true;
    }
    return false;
}

static std::string id_text(const JValue* v) {  // Jinja's "| string" of an id
    if (!v) return "";
    if (v->kind == JValue::STR) return v->s;
    if (v->kind == JValue::NUM) return py_num(v->n);
    return v->dump();
}

bool render_chat(const ChatFormat& f, const JValue& messages, const JValue* tools, const ChatOptions& o,
                 std::vector<ChatSeg>* out, std::string* err) {
    out->clear();
    auto T = [&](const std::string& s) { if (!s.empty()) out->push_back({s, true}); };
    auto D = [&](const std::string& s) { if (!s.empty()) out->push_back({s, false}); };
    if (o.effort != "xhigh" && o.effort != "high" && o.effort != "low" && o.effort != "off") {
        *err = "unexpected reasoning effort '" + o.effort + "' (xhigh, high, low or off)";
        return false;
    }
    // system block: the effort line, then the tool schemas
    T(f.im_start + "system\nReasoning effort is set to " + o.effort + ".");
    if (tools && tools->kind == JValue::ARR && !tools->a.empty()) {
        T("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (auto& t : tools->a) {
            if (t.kind != JValue::OBJ) { *err = "each tool must be an object"; return false; }
            if (t.get_str("type") == "function" && t.get("function")) D(py_json(t));
            else {
                JValue w = JValue::obj();
                w.set("type", JValue::str("function"));
                w.set("function", t.get("function") ? *t.get("function") : t);
                D(py_json(w));
            }
            T("\n");
        }
        T("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
          "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    T(f.im_end + "\n");

    // tool results answering one assistant turn are put in the order of its calls, when every
    // result names a call id that turn made and all are text
    std::vector<const JValue*> msgs;
    {
        std::vector<std::string> call_ids;
        std::vector<std::pair<int, const JValue*>> pending;
        bool unresolved = false;
        auto flush = [&]() {
            if (!unresolved)
                std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (auto& p : pending) msgs.push_back(p.second);
            pending.clear();
            unresolved = false;
        };
        for (size_t i = 0; i <= messages.a.size(); ++i) {
            const JValue* m = i < messages.a.size() ? &messages.a[i] : nullptr;
            if (m && m->kind != JValue::OBJ) { *err = "each message must be an object"; return false; }
            if (!m || m->get_str("role") != "tool") {
                flush();
                if (m) {
                    if (m->get_str("role") == "assistant") {
                        call_ids.clear();
                        if (const JValue* tc = m->get("tool_calls"))
                            for (auto& c : tc->a)
                                if (c.kind == JValue::OBJ && c.get("id") && c.get("id")->kind != JValue::NUL) call_ids.push_back(id_text(c.get("id")));
                    }
                    msgs.push_back(m);
                }
            } else {
                if (!text_only(m->get("content"))) unresolved = true;
                const JValue* cid = m->get("tool_call_id");
                int pos = -1;
                if (cid && cid->kind != JValue::NUL)
                    for (size_t k = 0; k < call_ids.size(); ++k)
                        if (call_ids[k] == id_text(cid)) { pos = (int)k; break; }
                if (pos < 0) unresolved = true;
                pending.push_back({pos, m});
            }
        }
    }
    int last_user = -1;
    if (!o.preserve_thinking)
        for (size_t i = 0; i < msgs.size(); ++i)
            if (msgs[i]->get_str("role") == "user") last_user = (int)i;

    for (size_t i = 0; i < msgs.size(); ++i) {
        const JValue& m = *msgs[i];
        std::string role = m.get_str("role");
        if (role == "developer") role = "system";
        std::string text;
        if (!content_text(m.get("content"), &text, err)) return false;
        if (role == "system" || role == "user") {
            T(f.im_start + role + "\n");
            D(text);
            T(f.im_end + "\n");
        } else if (role == "assistant") {
            std::string reasoning;
            if (!o.preserve_thinking && (int)i < last_user) reasoning = "";
            else if (has_key(m, "reasoning_content")) reasoning = strip(reasoning_text(m.get("reasoning_content")));
            else if (has_key(m, "reasoning")) reasoning = strip(reasoning_text(m.get("reasoning")));
            std::string content = strip(text);
            T(f.im_start + "assistant\n" + f.think_open);
            if (o.effort == "off" && reasoning.empty()) T(f.think_close);
            else { D(reasoning); T(f.think_close); }
            D(content);
            if (const JValue* tc = m.get("tool_calls")) {
                for (auto& call : tc->a) {
                    if (call.kind != JValue::OBJ) continue;
                    const JValue* fn = call.get("function");
                    const JValue& src = fn && fn->kind == JValue::OBJ ? *fn : call;
                    T("<tool_call>\n<function=");
                    D(src.get_str("name"));
                    T(">\n");
                    const JValue* args = src.get("arguments");
                    JValue parsed;
                    std::string perr;
                    if (args && args->kind == JValue::STR && json_parse(args->s, &parsed, &perr)) args = &parsed;
                    if (args && args->kind == JValue::OBJ) {
                        for (auto& kv : args->o) {
                            T("<parameter=");
                            D(kv.first);
                            T(">\n");
                            D(kv.second.kind == JValue::STR ? kv.second.s : py_json(kv.second));
                            T("\n</parameter>\n");
                        }
                    }
                    T("</function>\n</tool_call>");
                }
            }
            T(f.im_end + "\n");
        } else if (role == "tool") {
            T(f.im_start + "tool\n");
            D(text);
            T("\n" + f.im_end + "\n");
        } else {
            *err = "unexpected message role '" + role + "' (system, developer, user, assistant or tool)";
            return false;
        }
    }
    T(f.im_start + "assistant\n" + f.think_open);
    if (o.effort == "off") T(f.think_close);
    return true;
}

std::string join_segs(const std::vector<ChatSeg>& s) {
    std::string r;
    for (auto& x : s) r += x.text;
    return r;
}

// ---------------------------------------------------------------- reasoning splitter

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

// ---------------------------------------------------------------- tool calls

static const char* kOpen = "<tool_call>";
static const char* kClose = "</tool_call>";

static std::string new_call_id() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* hex = "0123456789abcdef";
    std::string s = "call_";
    uint64_t a = rng(), b = rng();
    for (int i = 0; i < 12; ++i) { s += hex[a & 15]; a >>= 4; }
    for (int i = 0; i < 12; ++i) { s += hex[b & 15]; b >>= 4; }
    return s;
}

const JValue* ToolCallParser::param_schema(const std::string& fn, const std::string& param) const {
    if (!tools_ || tools_->kind != JValue::ARR) return nullptr;
    for (auto& t : tools_->a) {
        const JValue* f = t.get("function");
        if (!f) f = &t;
        if (f->get_str("name") != fn) continue;
        const JValue* ps = f->get("parameters");
        const JValue* props = ps ? ps->get("properties") : nullptr;
        return props ? props->get(param) : nullptr;
    }
    return nullptr;
}

// one parameter value as JSON, guided by the schema's type
static JValue param_value(const std::string& raw, const JValue* schema) {
    std::string type;
    if (schema) {
        const JValue* ty = schema->get("type");
        if (ty && ty->kind == JValue::STR) type = ty->s;
        else if (ty && ty->kind == JValue::ARR)  // ["string","null"] and the like: the first non-null type
            for (auto& x : ty->a) if (x.kind == JValue::STR && x.s != "null") { type = x.s; break; }
        if (type.empty() && (schema->get("enum") || schema->get("const"))) type = "string";
    }
    if (type == "string") return JValue::str(raw);
    JValue v;
    std::string err;
    std::string t = strip(raw);
    if (!t.empty() && json_parse(t, &v, &err)) {
        if (!type.empty()) return v;                                     // typed: number, boolean, object, array, ...
        if (v.kind == JValue::OBJ || v.kind == JValue::ARR) return v;    // untyped: structured values only
    }
    return JValue::str(raw);
}

bool ToolCallParser::parse_block(const std::string& body0, ToolCall* c) const {
    std::string body = strip(body0);
    if (!body.empty() && body[0] == '{') {  // {"name": ..., "arguments": {...}}
        JValue j;
        std::string err;
        if (!json_parse(body, &j, &err) || j.kind != JValue::OBJ) return false;
        c->name = j.get_str("name");
        const JValue* a = j.get("arguments");
        if (!a) a = j.get("parameters");
        if (a && a->kind == JValue::STR) c->arguments = a->s;
        else c->arguments = a ? a->dump() : "{}";
        return !c->name.empty();
    }
    const std::string fo = "<function=";
    if (body.compare(0, fo.size(), fo) != 0) return false;
    size_t gt = body.find('>', fo.size());
    if (gt == std::string::npos) return false;
    c->name = strip(body.substr(fo.size(), gt - fo.size()));
    JValue args = JValue::obj();
    size_t p = gt + 1;
    const std::string po = "<parameter=", pc = "</parameter>";
    for (;;) {
        size_t s = body.find(po, p);
        if (s == std::string::npos) break;
        size_t e = body.find('>', s + po.size());
        if (e == std::string::npos) return false;
        std::string pname = strip(body.substr(s + po.size(), e - s - po.size()));
        size_t vs = e + 1;
        size_t ve = body.find(pc, vs);
        if (ve == std::string::npos) return false;
        std::string val = body.substr(vs, ve - vs);
        if (!val.empty() && val[0] == '\n') val.erase(0, 1);  // the template puts one newline on each side
        if (!val.empty() && val.back() == '\n') val.pop_back();
        args.set(pname, param_value(val, param_schema(c->name, pname)));
        p = ve + pc.size();
    }
    c->arguments = args.dump();
    return !c->name.empty();
}

// the open call's part that can be streamed now: its name once <function=name> is complete, then its
// arguments up to the last complete parameter (the object's closing brace waits for the end of the call)
void ToolCallParser::stream_part(std::vector<ToolDelta>* deltas) {
    if (!deltas || !in_call_) return;
    const std::string fo = "<function=", pc = "</parameter>";
    size_t b = pending_.find_first_not_of(" \t\r\n");
    if (b == std::string::npos || pending_.compare(b, std::min(fo.size(), pending_.size() - b), fo, 0,
                                                   std::min(fo.size(), pending_.size() - b)) != 0)
        return;  // a JSON body, or not yet known: sent whole when the call ends
    if (pending_.size() - b < fo.size()) return;
    size_t gt = pending_.find('>', b + fo.size());
    if (gt == std::string::npos) return;
    if (!head_sent_) {
        std::string name = strip(pending_.substr(b + fo.size(), gt - b - fo.size()));
        if (name.empty() || name.find_first_of("<\n") != std::string::npos) return;
        head_sent_ = true;
        cur_id_ = new_call_id();
        cur_name_ = name;
        ToolDelta d;
        d.index = n_calls_;
        d.with_head = true;
        d.id = cur_id_;
        d.name = cur_name_;
        deltas->push_back(d);
    }
    size_t lp = pending_.rfind(pc);
    if (lp == std::string::npos || lp < gt) return;
    ToolCall part;
    if (!parse_block(pending_.substr(0, lp + pc.size()), &part) || part.name != cur_name_) return;
    std::string a = part.arguments;
    if (a.size() < 2 || a.back() != '}') return;
    a.pop_back();  // open object: more parameters may follow
    if (a.size() <= streamed_.size() || a.compare(0, streamed_.size(), streamed_) != 0) return;
    ToolDelta d;
    d.index = n_calls_;
    d.args = a.substr(streamed_.size());
    streamed_ = a;
    deltas->push_back(d);
}

void ToolCallParser::feed(const std::string& text, std::string* content, std::vector<ToolCall>* calls,
                          std::vector<ToolDelta>* deltas) {
    pending_ += text;
    for (;;) {
        if (!in_call_) {
            size_t p = pending_.find(kOpen);
            if (p != std::string::npos) {
                std::string before = pending_.substr(0, p);
                // whitespace between calls (or right before the first) is layout, not an answer
                if (n_calls_ == 0 || !strip(before).empty()) *content += n_calls_ ? strip(before) : before;
                pending_.erase(0, p + std::string(kOpen).size());
                in_call_ = true;
                head_sent_ = false;
                cur_id_.clear();
                cur_name_.clear();
                streamed_.clear();
                continue;
            }
            size_t keep = partial_tag(pending_, kOpen);
            std::string out = pending_.substr(0, pending_.size() - keep);
            if (n_calls_ > 0) {  // after a call, hold whitespace: it is dropped if another call follows
                size_t lead = out.find_first_not_of(" \t\n\r");
                if (lead == std::string::npos) return;
            }
            *content += out;
            pending_.erase(0, pending_.size() - keep);
            return;
        }
        size_t q = pending_.find(kClose);
        if (q == std::string::npos) { stream_part(deltas); return; }
        ToolCall c;
        bool ok = parse_block(pending_.substr(0, q), &c);
        if (head_sent_) {
            // the call is already announced: it stays a call with that id and name; its arguments end
            // as streamed when the rest cannot be read the same way
            c.id = cur_id_;
            c.name = cur_name_;
            const std::string open = streamed_.empty() ? "{" : streamed_;
            if (!ok || c.arguments.size() < open.size() || c.arguments.compare(0, open.size(), open) != 0)
                c.arguments = open + "}";
            ok = true;
        } else if (ok) {
            c.id = new_call_id();
        }
        if (ok) {
            if (deltas) {
                ToolDelta d;
                d.index = n_calls_;
                if (!head_sent_) { d.with_head = true; d.id = c.id; d.name = c.name; d.args = c.arguments; }
                else d.args = c.arguments.substr(streamed_.size());
                if (d.with_head || !d.args.empty()) deltas->push_back(d);
            }
            calls->push_back(c);
            ++n_calls_;
        } else {
            *content += std::string(kOpen) + pending_.substr(0, q) + kClose;  // not a call we can read: pass it on
        }
        pending_.erase(0, q + std::string(kClose).size());
        in_call_ = false;
        head_sent_ = false;
        streamed_.clear();
    }
}

void ToolCallParser::flush(std::string* content, std::vector<ToolCall>* calls, std::vector<ToolDelta>* deltas) {
    if (in_call_ && head_sent_) {
        // the reply ended inside an announced call: close it with the parameters read so far
        ToolCall c;
        c.id = cur_id_;
        c.name = cur_name_;
        c.arguments = (streamed_.empty() ? std::string("{") : streamed_) + "}";
        if (deltas) {
            ToolDelta d;
            d.index = n_calls_;
            d.args = streamed_.empty() ? std::string("{}") : std::string("}");
            deltas->push_back(d);
        }
        calls->push_back(c);
        ++n_calls_;
    } else if (in_call_) {
        *content += std::string(kOpen) + pending_;
    } else if (n_calls_ == 0 || !strip(pending_).empty()) {
        *content += n_calls_ ? strip(pending_) : pending_;
    }
    pending_.clear();
    in_call_ = false;
    head_sent_ = false;
    streamed_.clear();
}

}  // namespace qe
