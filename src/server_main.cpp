// qe-server: OpenAI-compatible /v1/chat/completions (streaming SSE and plain), /v1/models, /health.
// Single user: one generation at a time, later requests wait. Original code.
//
// Round 1 ships with a stub backend (--stub) so the protocol layer can be tested end to end;
// the Metal engine backend plugs into the same interface in a later round.
#include "backend.h"
#include "cpu_model.h"
#include "gpu_model.h"
#include "chat.h"
#include "http.h"
#include "json.h"
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <sys/stat.h>

using namespace qe;

// Stub: "tokens" are UTF-8 code points of a canned reply that echoes the last user message. It
// exercises reasoning splitting, the thinking budget, stop strings and SSE without a model.
class StubBackend : public Backend {
public:
    std::string name() const override { return "stub"; }
    int context_size() const override { return 65536; }
    std::vector<int32_t> tokenize(const std::string& text) override {
        std::vector<int32_t> t;
        for (size_t i = 0; i < text.size();) {
            unsigned char c = (unsigned char)text[i];
            size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            t.push_back((int32_t)intern(text.substr(i, n)));
            i += n;
        }
        return t;
    }
    std::string token_text(int32_t tok) override { return tok == EOG ? "" : vocab_[(size_t)tok]; }
    bool is_eog(int32_t tok) override { return tok == EOG; }
    PrefillStats prefill(const std::vector<int32_t>& tokens) override {
        PrefillStats s;
        s.prompt_tokens = (int)tokens.size();
        size_t k = 0;
        while (k < tokens.size() && k < state_.size() && tokens[k] == state_[k]) ++k;
        s.reused_tokens = (int)k;
        state_ = tokens;
        // reply: reasoning unless the prompt pre-closed the think block (the prompt opens it), then
        // echo the last user line; "CALL ..." asks for a tool call; after a tool result, echo it
        std::string prompt;
        for (auto t : tokens) prompt += vocab_[(size_t)t];
        size_t a = prompt.rfind("<|im_start|>assistant\n");
        size_t b = a == std::string::npos ? std::string::npos : prompt.rfind("<|im_start|>", a == 0 ? 0 : a - 1);
        std::string block = b == std::string::npos ? "" : prompt.substr(b + 12, a - b - 12);
        size_t nl = block.find('\n');
        std::string role = block.substr(0, nl), last = nl == std::string::npos ? "" : block.substr(nl + 1);
        size_t e = last.find("<|im_end|>");
        if (e != std::string::npos) last.resize(e);
        while (!last.empty() && last.back() == '\n') last.pop_back();
        bool closed = prompt.size() >= 8 && prompt.compare(prompt.size() - 8, 8, "</think>") == 0;
        std::string answer = role == "tool" ? "Tool said: " + last : "You said: " + last;
        if (role != "tool" && last.compare(0, 5, "CALL ") == 0)
            answer = "Let me check.<tool_call>\n<function=read_file>\n<parameter=path>\n" + last.substr(5) +
                     "\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>";
        reply_ = (closed ? "" : "The user said something. Let me think about it carefully step by step.</think>") + answer;
        replay_ = tokenize(reply_);
        if (std::getenv("QE_STUB_WORDS")) {
            // generate in 4-byte pieces: the next prompt's text is the same, its tokens are not
            replay_.clear();
            for (size_t i = 0; i < reply_.size(); i += 4) replay_.push_back(intern(reply_.substr(i, 4)));
        }
        pos_ = 0;
        return s;
    }
    int32_t sample(const SampleParams&) override { return pos_ < replay_.size() ? replay_[pos_] : EOG; }
    void feed(int32_t tok) override {
        state_.push_back(tok);
        if (pos_ < replay_.size() && replay_[pos_] == tok) { ++pos_; return; }
        // forced token (e.g. thinking budget): skip the rest of the canned reasoning
        size_t close = reply_.find("</think>");
        if (close != std::string::npos && tok == intern(">")) {
            std::string after = reply_.substr(close + 8);
            replay_ = tokenize(after);
            pos_ = 0;
        }
    }

private:
    static const int32_t EOG = 0;
    std::vector<std::string> vocab_{""};
    std::vector<int32_t> state_, replay_;
    std::string reply_;
    size_t pos_ = 0;
    int32_t intern(const std::string& s) {
        for (size_t i = 1; i < vocab_.size(); ++i) if (vocab_[i] == s) return (int32_t)i;
        vocab_.push_back(s);
        return (int32_t)vocab_.size() - 1;
    }
};

struct ServerCfg {
    std::string host = "127.0.0.1";
    int port = 8095;
    std::string model_name = "mac-mini-local";
    int default_max_tokens = 8192;
    std::string log_dir;  // --log-requests DIR: each request body is written there (for checking an agent's traffic)
    bool keep_reply_tokens = true;  // --no-keep-reply-tokens: always use the template text's own tokens
    int reply_checkpoints = 3;      // --reply-checkpoints N: reuse points kept while a reply is generated
    // round 56: an assistant turn sent back without its reasoning gets the reasoning this server
    // generated for it (--no-restore-reasoning: render it as sent)
    bool restore_reasoning = true;
    // round 56: one line per request (the stderr line) appended to this file (--request-log F,
    // --no-request-log); empty: off
    std::string req_log;
    // round 56: --preserve-thinking always: keep earlier turns' reasoning even when a client asks the
    // template to drop it (chat_template_kwargs.preserve_thinking false). Dropping it makes every new
    // user message depart from the live tokens at the first earlier reply, so the whole history after
    // the system prompt is computed again. Off by default: the client's choice is followed.
    bool force_preserve = false;
    // round 56: --no-prefeed. After a reply that ends at the model's end token, the server feeds the
    // fixed text every next turn starts with (<|im_end|>, newline, <|im_start|>, then "tool" after a
    // tool call or "user" after an answer) while the agent runs its tool or the user types. The next
    // prompt then starts those tokens further on. A checkpoint at the reply's end comes first, so a
    // next prompt that goes another way resumes from there as before. A request that arrives stops it
    // between tokens. The tokens are the template's own; the model state is the one a prompt with them
    // would reach (fed one by one, as the reply's own tokens are kept since round 53).
    bool prefeed = true;
};

// round 52: what the previous request's prompt was, to log where a new one departs from it
static std::vector<int32_t> g_last_toks;
static int32_t g_im_start = -1;
// round 53: the engine's live tokens (the last prompt plus every token fed while answering it)
static std::vector<int32_t> g_live;
// and those of the last few chats (an agent's side request, then back to the chat)
static std::vector<std::vector<int32_t>> g_lives;
// round 56: chat requests waiting for the engine, and a count of generations (the prefeed step after
// a reply runs only while no other request has started or waits)
static std::atomic<int> g_waiting{0};
static std::atomic<uint64_t> g_gens{0};

// round 56: feeds `toks` after the reply generation `gen` left in the engine (see ServerCfg::prefeed).
// Runs on its own thread once the request's handler has let go of the engine and closed the reply.
static void prefeed_after(Backend* be, std::mutex* mu, std::vector<int32_t> toks, uint64_t gen) {
    std::lock_guard<std::mutex> lk(*mu);
    if (g_gens.load() != gen || g_waiting.load() > 0 || toks.empty()) return;
    if ((int)(g_live.size() + toks.size()) + 2 > be->context_size()) return;
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    be->idle_end();
    be->checkpoint();  // the reply's end: a next prompt that departs inside the fed text resumes here
    size_t n = 0;
    for (; n < toks.size(); ++n) {
        if (g_waiting.load() > 0) break;
        be->set_feed_room((int)(toks.size() - n - 1));
        be->feed(toks[n]);
        g_live.push_back(toks[n]);
    }
    be->idle_begin();
    const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "[qe-server] fed the next turn's first %zu of %zu template tokens in %.3fs while idle%s\n", n, toks.size(),
                 t1 - t0, n < toks.size() ? " (a request arrived)" : "");
}

// round 56: the replies this server generated, to give an assistant turn sent back without its
// reasoning the reasoning it had. Agents that do not replay reasoning (Pi without the Qwen thinking
// format, most OpenAI-style clients) re-render each reply with an empty think block; the prompt then
// departs from the live tokens at the reply's first token and the reply, the tool results and
// everything after were computed again on every turn. The template keeps earlier turns' reasoning
// (preserve_thinking is on by default), so the restored turn is the one a client that replays
// reasoning sends.
struct GenReply {
    std::string reasoning, content;          // stripped, as the template renders them
    std::vector<std::pair<std::string, std::string>> calls;  // name, arguments (compact JSON)
};
static std::vector<GenReply> g_replies;

static std::string strip_ws(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

static std::string norm_args(const JValue* args) {
    if (!args) return "{}";
    JValue parsed;
    std::string err;
    if (args->kind == JValue::STR) {
        if (json_parse(args->s, &parsed, &err)) return parsed.dump();
        return args->s;
    }
    return args->dump();
}

// fills reasoning_content of assistant turns that come without one and match a generated reply;
// returns how many were filled (msgs is changed only then)
static int restore_reasoning(JValue* msgs) {
    if (g_replies.empty() || msgs->kind != JValue::ARR) return 0;
    int n = 0;
    for (auto& m : msgs->a) {
        if (m.kind != JValue::OBJ || m.get_str("role") != "assistant") continue;
        const JValue* r = m.get("reasoning_content");
        if (!r) r = m.get("reasoning");
        if (r && !(r->kind == JValue::NUL || (r->kind == JValue::STR && strip_ws(r->s).empty()) || (r->kind == JValue::ARR && r->a.empty())))
            continue;
        const JValue* c = m.get("content");
        // a client that sends the reasoning back as text in the content ("<think>...</think>answer"):
        // the template's place for it is the think block
        if (c && c->kind == JValue::STR) {
            const std::string t = strip_ws(c->s), op = "<think>", cl = "</think>";
            const size_t e = t.find(cl);
            if (t.compare(0, op.size(), op) == 0 && e != std::string::npos) {
                const std::string rs = strip_ws(t.substr(op.size(), e - op.size())), rest = strip_ws(t.substr(e + cl.size()));
                m.set("reasoning_content", JValue::str(rs));
                m.set("content", JValue::str(rest));
                ++n;
                continue;
            }
        }
        std::string content;
        if (c && c->kind == JValue::STR) content = strip_ws(c->s);
        else if (c && c->kind == JValue::ARR) {
            for (auto& it : c->a)
                if (it.kind == JValue::OBJ && it.get_str("type") == "text") content += it.get_str("text");
                else if (it.kind == JValue::STR) content += it.s;
            content = strip_ws(content);
        } else if (c && c->kind != JValue::NUL) continue;
        std::vector<std::pair<std::string, std::string>> calls;
        if (const JValue* tc = m.get("tool_calls"))
            for (auto& call : tc->a) {
                if (call.kind != JValue::OBJ) continue;
                const JValue* fn = call.get("function");
                const JValue& src = fn && fn->kind == JValue::OBJ ? *fn : call;
                calls.push_back({src.get_str("name"), norm_args(src.get("arguments"))});
            }
        for (auto it = g_replies.rbegin(); it != g_replies.rend(); ++it) {
            if (it->reasoning.empty() || it->content != content || it->calls != calls) continue;
            m.set("reasoning_content", JValue::str(it->reasoning));
            ++n;
            break;
        }
    }
    return n;
}

static void remember_reply(const std::string& reasoning, const std::string& content, const std::vector<ToolCall>& calls) {
    GenReply g;
    g.reasoning = strip_ws(reasoning);
    g.content = strip_ws(content);
    if (g.reasoning.empty()) return;
    for (auto& c : calls) {
        JValue a;
        std::string err;
        g.calls.push_back({c.name, json_parse(c.arguments, &a, &err) ? a.dump() : c.arguments});
    }
    g_replies.push_back(std::move(g));
    if (g_replies.size() > 256) g_replies.erase(g_replies.begin());
}

static void appendf(std::string* s, const char* fmt, ...) {
    char b[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (n > 0) s->append(b, (size_t)std::min(n, (int)sizeof b - 1));
}

static void remember_live() {
    if (g_live.empty()) return;
    int best = -1;
    size_t bl = 0;
    for (size_t h = 0; h < g_lives.size(); ++h) {
        size_t d = 0;
        while (d < g_lives[h].size() && d < g_live.size() && g_lives[h][d] == g_live[d]) ++d;
        if (d > bl) { bl = d; best = (int)h; }
    }
    // replace only a list the new one fully contains (the same chat, carried on). Round 53 Mac: two
    // OpenBot chats share a 16k system prompt, so "shares most of it" took chat B for chat A, chat A's
    // own reply tokens were lost and going back to it recomputed about 1300 tokens (5 s)
    if (best >= 0 && bl == g_lives[(size_t)best].size()) g_lives.erase(g_lives.begin() + best);
    g_lives.push_back(g_live);
    if (g_lives.size() > 8) g_lives.erase(g_lives.begin());
}

// round 53: the model's own reply comes back in the next request as text, and the template's text
// often splits into other tokens than the model wrote (or its whitespace differs after a control
// token). A recurrent model cannot step back, so the first differing token used to cost the whole
// reply again. Walk the live tokens and the new prompt's tokens from where they first differ while
// their bytes agree and control tokens pair up one for one; at the furthest point where both lists
// are on a token boundary, splice: the live tokens up to there, then the new prompt's own tokens.
// The text the model sees is exactly the new prompt's text; only its split into tokens follows what
// the model generated. Returns the number of live tokens kept (0: no gain).
static size_t splice_live(Backend& be, const std::vector<int32_t>& live, std::vector<int32_t>* toks) {
    const std::vector<int32_t>& C = *toks;
    size_t d = 0;
    while (d < live.size() && d < C.size() && live[d] == C[d]) ++d;
    if (d == live.size() || d == C.size()) return 0;
    size_t i = d, j = d, K = d, J = d;
    std::string bl, bc;
    for (size_t guard = 0; guard < 4 * (live.size() + C.size()) + 16; ++guard) {
        if (bl.empty() && bc.empty()) {
            K = i; J = j;
            if (i == live.size() || j == C.size()) break;
            const bool cl = be.is_control(live[i]), cc = be.is_control(C[j]);
            if (cl || cc) {
                if (cl && cc && live[i] == C[j]) { ++i; ++j; continue; }
                break;
            }
            bl = be.token_text(live[i++]);
            bc = be.token_text(C[j++]);
            continue;
        }
        const size_t n = std::min(bl.size(), bc.size());
        if (bl.compare(0, n, bc, 0, n) != 0) break;
        bl.erase(0, n);
        bc.erase(0, n);
        if (!bl.empty()) {
            if (j == C.size() || be.is_control(C[j])) break;
            bc += be.token_text(C[j++]);
        } else if (!bc.empty()) {
            if (i == live.size() || be.is_control(live[i])) break;
            bl += be.token_text(live[i++]);
        }
    }
    if (K <= d) return 0;
    std::vector<int32_t> out(live.begin(), live.begin() + (long)K);
    out.insert(out.end(), C.begin() + (long)J, C.end());
    toks->swap(out);
    return K;
}

static std::string now_id() {
    static std::atomic<uint64_t> n{0};
    return "chatcmpl-" + std::to_string((long long)std::time(nullptr)) + "-" + std::to_string(++n);
}

static void send_error(HttpWriter& w, int status, const std::string& msg) {
    JValue e = JValue::obj(), inner = JValue::obj();
    inner.set("message", JValue::str(msg));
    inner.set("type", JValue::str(status == 400 ? "invalid_request_error" : "server_error"));
    e.set("error", inner);
    w.respond(status, "application/json", e.dump());
}

// Valid UTF-8 prefix length of s (holds back an incomplete trailing sequence).
static size_t utf8_complete(const std::string& s) {
    size_t n = s.size(), i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) != 0x80) {
            size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return (n - (i - 1) >= need) ? n : i - 1;
        }
        --i;
        ++back;
    }
    return n;
}

// OpenAI reasoning_effort words to the template's efforts
static bool map_effort(const std::string& e, std::string* out) {
    if (e == "none" || e == "minimal" || e == "off") *out = "off";
    else if (e == "low") *out = "low";
    else if (e == "medium" || e == "high") *out = "high";
    else if (e == "xhigh" || e == "max") *out = "xhigh";
    else return false;
    return true;
}

// Replace bytes that are not valid UTF-8 with U+FFFD (a stray byte token would break JSON clients).
static std::string utf8_clean(const std::string& s) {
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = n > 0 && i + n <= s.size();
        for (size_t k = 1; ok && k < n; ++k) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (ok && n > 1) {  // no overlong forms or surrogates
            uint32_t cp = n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
            for (size_t k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
            ok = (n == 2 && cp >= 0x80) || (n == 3 && cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) || (n == 4 && cp >= 0x10000 && cp <= 0x10FFFF);
        }
        if (ok) { r.append(s, i, n); i += n; }
        else { r += "\xEF\xBF\xBD"; ++i; }
    }
    return r;
}

static void handle_chat(Backend& be, std::mutex& gen_mu, const ServerCfg& cfg, const HttpRequest& req, HttpWriter& w) {
    const double t_arrive = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    JValue body;
    std::string err;
    if (!json_parse(req.body, &body, &err) || body.kind != JValue::OBJ) return send_error(w, 400, "invalid JSON: " + err);
    const JValue* msgs = body.get("messages");
    if (!msgs || msgs->kind != JValue::ARR || msgs->a.empty()) return send_error(w, 400, "messages must be a non-empty array");
    bool stream = body.get_bool("stream", false);
    int max_tokens = (int)body.get_num("max_tokens", body.get_num("max_completion_tokens", cfg.default_max_tokens));
    if (max_tokens <= 0) max_tokens = cfg.default_max_tokens;
    SampleParams sp;
    sp.temperature = (float)body.get_num("temperature", 0.0);
    sp.top_p = (float)body.get_num("top_p", 1.0);
    sp.top_k = (int)body.get_num("top_k", 0);
    sp.seed = (uint64_t)body.get_num("seed", 0);
    // thinking controls: reasoning_effort (OpenAI words or the template's), enable_thinking,
    // thinking_budget_tokens (top level, in chat_template_kwargs, or thinking.budget_tokens)
    ChatOptions co;
    std::string preserve_note;
    int think_budget = (int)body.get_num("thinking_budget_tokens", -1);
    bool enable_thinking = true;
    std::string effort_in = body.get_str("reasoning_effort");
    if (const JValue* r = body.get("reasoning"))  // {"effort": "..."} (Responses-style)
        if (r->kind == JValue::OBJ && effort_in.empty()) effort_in = r->get_str("effort");
    if (const JValue* kw = body.get("chat_template_kwargs")) {
        enable_thinking = kw->get_bool("enable_thinking", true);
        think_budget = (int)kw->get_num("thinking_budget_tokens", think_budget);
        co.preserve_thinking = kw->get_bool("preserve_thinking", true);
        if (!co.preserve_thinking) {
            preserve_note = cfg.force_preserve ? " | client asked to drop earlier reasoning (kept: --preserve-thinking always)"
                                               : " | client asked to drop earlier reasoning (history recomputed on each new user message)";
            if (cfg.force_preserve) co.preserve_thinking = true;
        }
        if (!kw->get_str("reasoning_effort").empty()) effort_in = kw->get_str("reasoning_effort");
    }
    if (const JValue* th = body.get("thinking")) {  // {"type":"enabled","budget_tokens":N}
        if (th->kind == JValue::OBJ) {
            if (th->get_str("type") == "disabled") enable_thinking = false;
            think_budget = (int)th->get_num("budget_tokens", think_budget);
        }
    }
    if (!effort_in.empty() && !map_effort(effort_in, &co.effort))
        return send_error(w, 400, "unknown reasoning_effort '" + effort_in + "' (none, low, medium, high, xhigh)");
    if (think_budget == 0 || !enable_thinking) co.effort = "off";
    std::vector<std::string> stops;
    if (const JValue* st = body.get("stop")) {
        if (st->kind == JValue::STR) stops.push_back(st->s);
        for (auto& x : st->a) if (x.kind == JValue::STR && !x.s.empty()) stops.push_back(x.s);
    }
    // tools: tool_choice "none" leaves calls as text; "auto", "required" and a named function all
    // let the model call (decoding is not constrained)
    const JValue* tools = body.get("tools");
    if (tools && (tools->kind != JValue::ARR || tools->a.empty())) tools = nullptr;
    bool parse_tools = tools != nullptr;
    if (const JValue* tc = body.get("tool_choice"))
        if (tc->kind == JValue::STR && tc->s == "none") parse_tools = false;
    ChatFormat fmt;
    std::vector<ChatSeg> segs;
    g_waiting.fetch_add(1);
    std::lock_guard<std::mutex> lk(gen_mu);  // single user: serialize generations
    g_waiting.fetch_sub(1);
    const uint64_t my_gen = ++g_gens;
    // round 56: set once the reply has ended at the end token; started when this handler returns
    std::vector<int32_t> prefeed_toks;
    struct PrefeedLater {
        Backend& be; std::mutex& mu; std::vector<int32_t>& toks; uint64_t gen;
        ~PrefeedLater() { if (!toks.empty()) std::thread(prefeed_after, &be, &mu, std::move(toks), gen).detach(); }
    } prefeed_later{be, gen_mu, prefeed_toks, my_gen};
    int restored = 0;
    JValue msgs_fixed;
    if (cfg.restore_reasoning && co.preserve_thinking && !g_replies.empty()) {
        msgs_fixed = *msgs;
        restored = restore_reasoning(&msgs_fixed);
        if (restored) msgs = &msgs_fixed;
    }
    if (!render_chat(fmt, *msgs, tools, co, &segs, &err)) return send_error(w, 400, err);
    be.idle_end();
    struct IdleAgain { Backend& b; ~IdleAgain() { b.idle_begin(); } } idle_again{be};  // round 55
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::vector<int32_t> toks;
    for (auto& sg : segs) {
        std::vector<int32_t> t = sg.special ? be.tokenize(sg.text) : be.tokenize_plain(sg.text);
        toks.insert(toks.end(), t.begin(), t.end());
    }
    size_t kept_live = 0;
    if (cfg.keep_reply_tokens) {
        remember_live();
        std::vector<int32_t> best;
        for (const auto& h : g_lives) {
            std::vector<int32_t> c = toks;
            const size_t k = splice_live(be, h, &c);
            if (k > kept_live) { kept_live = k; best.swap(c); }
        }
        if (kept_live) toks.swap(best);
    }
    if ((int)toks.size() + 1 > be.context_size()) return send_error(w, 400, "prompt exceeds the context window");
    max_tokens = std::min(max_tokens, be.context_size() - (int)toks.size());
    if (!cfg.log_dir.empty()) {
        static int nreq = 0;
        char nm[64];
        std::snprintf(nm, sizeof nm, "/req_%05d.json", ++nreq);
        if (FILE* f = std::fopen((cfg.log_dir + nm).c_str(), "w")) { std::fwrite(req.body.data(), 1, req.body.size(), f); std::fclose(f); }
    }
    std::string departs;
    {   // where this prompt departs from the previous request's (message index counts message starts)
        if (g_im_start < 0) { auto t = be.tokenize("<|im_start|>"); if (t.size() == 1) g_im_start = t[0]; }
        size_t d = 0;
        while (d < g_last_toks.size() && d < toks.size() && g_last_toks[d] == toks[d]) ++d;
        int msg = -1;
        for (size_t i = 0; i < d && i < toks.size(); ++i) msg += toks[i] == g_im_start;
        char b[96];
        if (g_last_toks.empty()) b[0] = 0;
        else if (d == g_last_toks.size()) std::snprintf(b, sizeof b, " | extends the last prompt (%zu)", d);
        else std::snprintf(b, sizeof b, " | departs from the last prompt at %zu of %zu (message %d)", d, g_last_toks.size(), std::max(0, msg));
        departs = b;
        g_last_toks = toks;
        // where it departs from the live tokens (prompt + reply), with the text around it: shows what
        // still costs a recompute after the splice
        size_t e = 0;
        while (e < g_live.size() && e < toks.size() && g_live[e] == toks[e]) ++e;
        if (!g_live.empty() && e < g_live.size() && e < toks.size()) {
            auto txt = [&](const std::vector<int32_t>& v, size_t a) {
                std::string r;
                for (size_t q = a; q < v.size() && q < a + 12; ++q) r += be.token_text(v[q]);
                std::string o;
                for (unsigned char ch : r) {
                    if (ch == '\n') o += "\\n";
                    else if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
                    else if (ch < 32) o += '?';
                    else o += (char)ch;
                }
                return o;
            };
            char b2[160];
            std::snprintf(b2, sizeof b2, " | departs from the live tokens at %zu of %zu", e, g_live.size());
            departs += b2;
            departs += " (live \"" + txt(g_live, e) + "\" new \"" + txt(toks, e) + "\")";
        } else if (!g_live.empty() && e == g_live.size()) {
            departs += " | extends the live tokens";
        }
        if (kept_live) departs += " | kept " + std::to_string(kept_live) + " live tokens";
    }
    g_live = toks;
    const double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (stream) be.set_abort([&w]() { return w.peer_closed(); });
    else be.set_abort(nullptr);
    PrefillStats ps = be.prefill(toks);
    be.set_abort(nullptr);
    if (ps.aborted) {
        g_live.clear();
        std::fprintf(stderr, "[qe-server] prompt %d: client went away after %.1fs; the %s tokens done stay reusable\n", ps.prompt_tokens,
                     ps.seconds, "prompt");
        return;
    }
    double t_first = 0, t_answer = 0;  // first token; first answer text or tool call (after the reasoning)
    std::string id = now_id();
    long created = (long)std::time(nullptr);
    if (stream) w.start_sse();

    auto base_chunk = [&]() {
        JValue c = JValue::obj();
        c.set("id", JValue::str(id));
        c.set("object", JValue::str("chat.completion.chunk"));
        c.set("created", JValue::num((double)created));
        c.set("model", JValue::str(cfg.model_name));
        return c;
    };
    auto call_json = [](const ToolCall& tc, int index, bool with_index) {
        JValue j = JValue::obj(), fn = JValue::obj();
        if (with_index) j.set("index", JValue::num(index));
        j.set("id", JValue::str(tc.id));
        j.set("type", JValue::str("function"));
        fn.set("name", JValue::str(tc.name));
        fn.set("arguments", JValue::str(tc.arguments));
        j.set("function", fn);
        return j;
    };
    auto delta_json = [](const ToolDelta& d) {
        JValue j = JValue::obj(), fn = JValue::obj();
        j.set("index", JValue::num(d.index));
        if (d.with_head) {
            j.set("id", JValue::str(d.id));
            j.set("type", JValue::str("function"));
            fn.set("name", JValue::str(d.name));
        }
        fn.set("arguments", JValue::str(d.args));
        j.set("function", fn);
        return j;
    };
    int n_calls_sent = 0;
    // round 56: a stream carries each call as it forms (deltas); the finished calls are for the reply
    // that is not streamed
    auto chunk = [&](const std::string& reasoning, const std::string& content, const std::vector<ToolCall>& calls,
                     const std::vector<ToolDelta>& deltas, bool role) {
        JValue c = base_chunk();
        JValue choice = JValue::obj(), delta = JValue::obj();
        choice.set("index", JValue::num(0));
        if (role) delta.set("role", JValue::str("assistant"));
        if (!reasoning.empty()) delta.set("reasoning_content", JValue::str(reasoning));
        if (!content.empty()) delta.set("content", JValue::str(content));
        if (!deltas.empty()) {
            JValue arr = JValue::arr();
            for (auto& d : deltas) arr.push(delta_json(d));
            delta.set("tool_calls", arr);
        } else if (!calls.empty()) {
            JValue arr = JValue::arr();
            for (auto& tc : calls) arr.push(call_json(tc, n_calls_sent++, true));
            delta.set("tool_calls", arr);
        }
        choice.set("delta", delta);
        choice.set("finish_reason", JValue());
        JValue arr = JValue::arr();
        arr.push(choice);
        c.set("choices", arr);
        w.send_event(c.dump());
    };
    if (stream) chunk("", "", {}, {}, true);  // first chunk names the role, as OpenAI's does

    // the prompt ends inside the think block the template opened (or after an empty one when
    // thinking is off)
    ThinkSplitter split(fmt, co.effort != "off");
    ToolCallParser tparse(tools);
    std::string all_reasoning, all_content, bytes_pending, held;
    std::vector<ToolCall> all_calls;
    int n_gen = 0, n_think = 0, n_ckpt = 0;
    const char* finish = "length";
    bool ended_eog = false;
    std::vector<int32_t> forced;
    if (think_budget > 0) forced = be.tokenize(fmt.think_close);
    size_t forced_pos = SIZE_MAX;
    // visible text after the reasoning: tool calls out first, then stop strings
    auto visible = [&](std::string c, std::vector<ToolCall>* calls, std::vector<ToolDelta>* deltas, bool* stopped, bool last) {
        if (parse_tools) {
            std::string out;
            tparse.feed(c, &out, calls, stream ? deltas : nullptr);
            if (last) tparse.flush(&out, calls, stream ? deltas : nullptr);
            c.swap(out);
        }
        if (stops.empty()) return c;
        held += c;
        c.clear();
        for (auto& s : stops) {
            size_t p = held.find(s);
            if (p != std::string::npos) { c = held.substr(0, p); held.clear(); *stopped = true; return c; }
        }
        size_t keep = 0;
        if (!last)
            for (auto& s : stops)
                for (size_t k = std::min(held.size(), s.size() - 1); k > keep; --k)
                    if (held.compare(held.size() - k, k, s, 0, k) == 0) { keep = k; break; }
        c = held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
        return c;
    };
    while (n_gen < max_tokens) {
        int32_t tok;
        if (forced_pos < forced.size()) tok = forced[forced_pos++];
        else tok = be.sample(sp);
        if (be.is_eog(tok)) { finish = "stop"; ended_eog = true; break; }
        if (n_gen == 0) t_first = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        be.set_feed_room(max_tokens - n_gen - 1);  // feeds left after this one
        // a reuse point before each control token of the reply (</think>, <tool_call>): the next
        // request re-renders this reply and may differ from it right there
        if (n_ckpt < cfg.reply_checkpoints && be.is_control(tok)) { be.checkpoint(); ++n_ckpt; }
        be.feed(tok);
        g_live.push_back(tok);
        ++n_gen;
        bytes_pending += be.token_text(tok);
        size_t ok = utf8_complete(bytes_pending);
        std::string piece = utf8_clean(bytes_pending.substr(0, ok));
        bytes_pending.erase(0, ok);
        std::string r, c;
        split.feed(piece, &r, &c);
        if (split.in_think()) ++n_think;
        if (think_budget > 0 && split.in_think() && n_think >= think_budget && forced_pos == SIZE_MAX) forced_pos = 0;
        bool stopped = false;
        std::vector<ToolCall> calls;
        std::vector<ToolDelta> deltas;
        c = visible(c, &calls, &deltas, &stopped, false);
        all_reasoning += r;
        all_content += c;
        all_calls.insert(all_calls.end(), calls.begin(), calls.end());
        if (t_answer == 0 && (!strip_ws(c).empty() || !calls.empty() || !deltas.empty()))
            t_answer = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (stream && (!r.empty() || !c.empty() || !calls.empty() || !deltas.empty())) chunk(r, c, calls, deltas, false);
        if (stream && !w.alive()) return;  // client went away
        if (stopped) { finish = "stop"; break; }
    }
    {
        std::string r, c;
        split.feed(utf8_clean(bytes_pending), &r, &c);
        split.flush(&r, &c);
        bool stopped = false;
        std::vector<ToolCall> calls;
        std::vector<ToolDelta> deltas;
        c = visible(c, &calls, &deltas, &stopped, true);
        all_reasoning += r;
        all_content += c;
        all_calls.insert(all_calls.end(), calls.begin(), calls.end());
        if (stream && (!r.empty() || !c.empty() || !calls.empty() || !deltas.empty())) chunk(r, c, calls, deltas, false);
    }
    if (!all_calls.empty() && finish == std::string("stop")) finish = "tool_calls";
    if (cfg.prefeed && ended_eog && !g_live.empty()) {
        // the template's text after an assistant turn (chat.cpp): end, newline, then the next role
        prefeed_toks = be.tokenize(fmt.im_end + "\n");
        std::vector<int32_t> t2 = be.tokenize(fmt.im_start + (all_calls.empty() ? "user\n" : "tool\n"));
        prefeed_toks.insert(prefeed_toks.end(), t2.begin(), t2.end());
    }
    double t_end = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double ttft = (t_first > 0 ? t_first : t_end) - t0;
    double decode_s = t_first > 0 ? t_end - t_first : 0;
    std::string L;
    appendf(&L, "[qe-server] prompt %d (reused %d from %s) ttft %.3fs prefill %.1f t/s | gen %d tok %.2f t/s | %d tool calls | finish %s%s",
                 ps.prompt_tokens, ps.reused_tokens, ps.source.c_str(), ttft,
                 ps.seconds > 0 ? (ps.prompt_tokens - ps.reused_tokens) / ps.seconds : 0.0, n_gen,
                 decode_s > 0 && n_gen > 1 ? (n_gen - 1) / decode_s : 0.0, (int)all_calls.size(), finish, departs.c_str());
    if (ps.expert_bytes) appendf(&L, " | prompt read %.0f MB of experts (%llu loads), waited %.2fs", ps.expert_bytes / 1e6,
                                      (unsigned long long)ps.expert_loads, ps.io_wait_s);
    if (ps.disk_read || ps.disk_written)
        appendf(&L, " | store: read %.0f MB in %.3fs, wrote %d prefix%s %.0f MB in %.3fs", ps.disk_read / 1e6, ps.restore_s, ps.saves,
                     ps.saves == 1 ? "" : "es", ps.disk_written / 1e6, ps.save_s);
    // round 55: where the first token's time went
    appendf(&L, " | ttft parts: parse+wait %.3f, tokens %.3f, prompt %.3f (batch %.3f, last token %.3f, checkpoints %.3f, device busy %.3f, host waited on device %.3f, on reads %.3f, store %.3f), first token %.3f",
                 t0 - t_arrive, t_pre - t0, ps.seconds, ps.batch_s, ps.last_s, ps.snap_s, ps.dev_busy_s, ps.dev_wait_s, ps.io_wait_s,
                 ps.restore_s + ps.save_s, t_first > 0 ? t_first - t_pre - ps.seconds : 0.0);
    appendf(&L, " | device start-up gaps %.3f over %llu buffers, %llu syncs%s", ps.dev_gap_s, (unsigned long long)ps.dev_bufs,
            (unsigned long long)ps.dev_syncs, ps.merged_tail ? ", one pass" : "");
    remember_reply(all_reasoning, all_content, all_calls);
    if (t_answer == 0) t_answer = t_end;
    appendf(&L, " | answer after %.3fs (%d reasoning tokens), total %.2fs%s", t_answer - t_arrive, n_think, t_end - t_arrive,
            (restored ? (" | restored the reasoning of " + std::to_string(restored) + " earlier repl" + (restored == 1 ? "y" : "ies")) : std::string()).c_str());
    L += preserve_note;
    std::fprintf(stderr, "%s\n", L.c_str());
    if (!cfg.req_log.empty()) {
        struct stat st;
        if (::stat(cfg.req_log.c_str(), &st) == 0 && st.st_size > (4 << 20)) std::rename(cfg.req_log.c_str(), (cfg.req_log + ".1").c_str());
        if (FILE* f = std::fopen(cfg.req_log.c_str(), "a")) {
            char tb[32];
            std::time_t now = std::time(nullptr);
            std::strftime(tb, sizeof tb, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
            std::fprintf(f, "%s %s\n", tb, L.c_str());
            std::fclose(f);
        }
    }
    JValue usage = JValue::obj();
    usage.set("prompt_tokens", JValue::num(ps.prompt_tokens));
    usage.set("completion_tokens", JValue::num(n_gen));
    usage.set("total_tokens", JValue::num(ps.prompt_tokens + n_gen));
    JValue details = JValue::obj();
    details.set("cached_tokens", JValue::num(ps.reused_tokens));
    usage.set("prompt_tokens_details", details);
    JValue cdetails = JValue::obj();
    cdetails.set("reasoning_tokens", JValue::num(n_think));
    usage.set("completion_tokens_details", cdetails);
    JValue timings = JValue::obj();
    timings.set("ttft_s", JValue::num(ttft));
    timings.set("prompt_n", JValue::num(ps.prompt_tokens - ps.reused_tokens));
    timings.set("cached_n", JValue::num(ps.reused_tokens));
    timings.set("cache_source", JValue::str(ps.source));
    timings.set("prefill_s", JValue::num(ps.seconds));
    timings.set("store_read_mb", JValue::num(ps.disk_read / 1e6));
    timings.set("store_restore_s", JValue::num(ps.restore_s));
    timings.set("store_written_mb", JValue::num(ps.disk_written / 1e6));
    timings.set("store_save_s", JValue::num(ps.save_s));
    timings.set("expert_read_mb", JValue::num(ps.expert_bytes / 1e6));
    timings.set("expert_loads", JValue::num((double)ps.expert_loads));
    timings.set("expert_wait_s", JValue::num(ps.io_wait_s));
    timings.set("kept_reply_tokens", JValue::num((double)kept_live));
    timings.set("queue_s", JValue::num(t0 - t_arrive));
    timings.set("tokenize_s", JValue::num(t_pre - t0));
    timings.set("prompt_batch_s", JValue::num(ps.batch_s));
    timings.set("prompt_last_s", JValue::num(ps.last_s));
    timings.set("checkpoint_s", JValue::num(ps.snap_s));
    timings.set("prompt_device_s", JValue::num(ps.dev_busy_s));
    timings.set("prompt_device_wait_s", JValue::num(ps.dev_wait_s));
    timings.set("prompt_device_gap_s", JValue::num(ps.dev_gap_s));
    timings.set("prompt_device_buffers", JValue::num((double)ps.dev_bufs));
    timings.set("prompt_syncs", JValue::num((double)ps.dev_syncs));
    timings.set("prompt_one_pass", JValue::boolean(ps.merged_tail));
    timings.set("first_token_s", JValue::num(t_first > 0 ? t_first - t_pre - ps.seconds : 0.0));
    timings.set("decode_tps", JValue::num(decode_s > 0 && n_gen > 1 ? (n_gen - 1) / decode_s : 0.0));
    if (stream) {
        JValue c = base_chunk();
        JValue choice = JValue::obj();
        choice.set("index", JValue::num(0));
        choice.set("delta", JValue::obj());
        choice.set("finish_reason", JValue::str(finish));
        JValue arr = JValue::arr();
        arr.push(choice);
        c.set("choices", arr);
        c.set("usage", usage);
        c.set("timings", timings);
        w.send_event(c.dump());
        w.send_event("[DONE]");
        return;
    }
    JValue resp = JValue::obj();
    resp.set("id", JValue::str(id));
    resp.set("object", JValue::str("chat.completion"));
    resp.set("created", JValue::num((double)created));
    resp.set("model", JValue::str(cfg.model_name));
    JValue msg = JValue::obj();
    msg.set("role", JValue::str("assistant"));
    msg.set("content", all_content.empty() && !all_calls.empty() ? JValue() : JValue::str(all_content));
    if (!all_reasoning.empty()) msg.set("reasoning_content", JValue::str(all_reasoning));
    if (!all_calls.empty()) {
        JValue arr = JValue::arr();
        for (size_t i = 0; i < all_calls.size(); ++i) arr.push(call_json(all_calls[i], (int)i, false));
        msg.set("tool_calls", arr);
    }
    JValue choice = JValue::obj();
    choice.set("index", JValue::num(0));
    choice.set("message", msg);
    choice.set("finish_reason", JValue::str(finish));
    JValue arr = JValue::arr();
    arr.push(choice);
    resp.set("choices", arr);
    resp.set("usage", usage);
    resp.set("timings", timings);
    w.respond(200, "application/json", resp.dump());
}

int main(int argc, char** argv) {
    ServerCfg cfg;
    if (const char* home = std::getenv("HOME")) {
        const std::string d = std::string(home) + "/.cache";
        ::mkdir(d.c_str(), 0755);
        cfg.req_log = d + "/qe-requests.log";
    }
    std::string model;
    bool stub = false;
    CpuOptions copt;
    GpuOptions gopt;
    bool concurrent = false;  // --concurrent: independent decode launches may run together
    int commit_every = 48;  // --commit-every N: hand queued work to the GPU every N launches (0: at each sync)
#ifdef __APPLE__
    bool gpu = true;   // Metal by default on the Mac; --cpu selects the CPU reference engine
#else
    bool gpu = false;
#endif
    bool shim = false;
    copt.expert_cache_gb = -1;  // automatic size from --mem-budget-gb
    {   // round 52: prompt prefixes saved on the SSD (system prompt and tools, chats left for a side request)
        const char* home = std::getenv("HOME");
        copt.prefix_dir = std::string(home && *home ? home : "/tmp") + "/.cache/qe-prefix";
        copt.prefix_gb = 4;
    }
    copt.spec_k = 0;            // prompt-lookup drafts off (round 48 Mac: a verify pass at 64k costs more than the tokens it saves, even with every draft right); --spec 4 turns them on
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--port") cfg.port = std::atoi(next().c_str());
        else if (a == "--host") cfg.host = next();
        else if (a == "--model-name") cfg.model_name = next();
        else if (a == "-m" || a == "--model") model = next();
        else if (a == "--stub") stub = true;
        else if (a == "--max-tokens") cfg.default_max_tokens = std::atoi(next().c_str());
        else if (a == "--threads") copt.threads = std::atoi(next().c_str());
        else if (a == "--ctx") copt.n_ctx = std::atoi(next().c_str());
        else if (a == "--qsa") copt.qsa = std::atoi(next().c_str());
        else if (a == "--qsa-var") copt.qsa_var = std::atoi(next().c_str());
        else if (a == "--qsa-topk") copt.qsa_topk = std::atoi(next().c_str());
        else if (a == "--map") copt.map_path = next();
        else if (a == "--allow-unmapped") copt.allow_unmapped = true;
        else if (a == "--f32-kv") copt.kv_q8 = false;
        else if (a == "--expert-cache-gb") { std::string v = next(); copt.expert_cache_gb = v == "auto" ? -1.0 : std::atof(v.c_str()); }
        else if (a == "--mem-budget-gb") copt.mem_budget_gb = std::atof(next().c_str());
        else if (a == "--no-page-cache") copt.page_cache = false;
        else if (a == "--io-threads") copt.io_threads = std::atoi(next().c_str());
        else if (a == "--io-piece-kb") copt.io_piece_kb = std::atoi(next().c_str());
        else if (a == "--prefetch-k") copt.prefetch_k = std::atoi(next().c_str());
        else if (a == "--prefetch2") copt.prefetch2 = std::atoi(next().c_str());
        else if (a == "--prefetch-p") copt.prefetch_p = (float)std::atof(next().c_str());
        else if (a == "--spec-keep") copt.spec_keep = std::atoi(next().c_str());
        else if (a == "--cache-classes") copt.cache_classes = std::atoi(next().c_str());
        else if (a == "--prefetch-queue") copt.prefetch_queue = std::atoi(next().c_str());
        else if (a == "--gpu") gpu = true;
        else if (a == "--gpu-shim") gpu = shim = true;  // tests: build/qe-server-shim
        else if (a == "--cpu") gpu = false;
        else if (a == "--attn-chunk") gopt.attn_chunk = std::atoi(next().c_str());
        else if (a == "--gemv-sg") gopt.gemv_sg = std::atoi(next().c_str());
        else if (a == "--prefill-chunk") gopt.prefill_chunk = std::atoi(next().c_str());
        else if (a == "--no-seq-kernels") gopt.seq_kernels = false;
        else if (a == "--host-gr") gopt.dev_gr = false;
        else if (a == "--commit-every") commit_every = std::atoi(next().c_str());
        else if (a == "--concurrent") concurrent = true;
        else if (a == "--no-tile-gemm") gopt.tile_gemm = false;
        else if (a == "--tensor-gemm") gopt.tensor_gemm = true;
        else if (a == "--no-tensor-gemm") gopt.tensor_gemm = false;
        else if (a == "--tensor-attn") gopt.tensor_attn = true;
        else if (a == "--no-tensor-attn") gopt.tensor_attn = false;
        else if (a == "--attn-tgs") gopt.attn_tgs = std::atoi(next().c_str());
        else if (a == "--tensor-gemm-min") gopt.tensor_gemm_min = std::atoi(next().c_str());
        else if (a == "--no-fast-q6k") gopt.fast_q6k = false;
        else if (a == "--no-overlap-io") gopt.overlap_io = false;
        else if (a == "--prefill-ahead" && i + 1 < argc) gopt.prefill_ahead = std::atoi(argv[++i]);
        else if (a == "--prefill-guess" && i + 1 < argc) gopt.prefill_guess = std::atoi(argv[++i]);
        else if (a == "--prefill-spin" && i + 1 < argc) gopt.prefill_spin = std::atoi(argv[++i]);
        else if (a == "--tail-merge" && i + 1 < argc) gopt.tail_merge = std::atoi(argv[++i]);
        else if (a == "--prefill-overlap" && i + 1 < argc) gopt.prefill_overlap = std::atoi(argv[++i]);
        else if (a == "--gr-upmix" && i + 1 < argc) gopt.gr_upmix = std::atoi(argv[++i]);
        else if (a == "--pair-gemv" && i + 1 < argc) gopt.pair_gemv = std::atoi(argv[++i]);
        else if (a == "--dn-fuse" && i + 1 < argc) gopt.dn_fuse = std::atoi(argv[++i]);
        else if (a == "--prefill-bridge" && i + 1 < argc) gopt.prefill_bridge = std::atoi(argv[++i]);
        else if (a == "--no-keep-reply-tokens") cfg.keep_reply_tokens = false;
        else if (a == "--no-restore-reasoning") cfg.restore_reasoning = false;
        else if (a == "--preserve-thinking") {
            const std::string v = next();
            if (v == "always") cfg.force_preserve = true;
            else if (v == "client") cfg.force_preserve = false;
            else { std::fprintf(stderr, "--preserve-thinking takes always or client\n"); return 1; }
        }
        else if (a == "--request-log") cfg.req_log = next();
        else if (a == "--no-request-log") cfg.req_log.clear();
        else if (a == "--reply-checkpoints" && i + 1 < argc) cfg.reply_checkpoints = std::atoi(argv[++i]);
        else if (a == "--gemv1-rows") gopt.gemv1_rows = std::atoi(next().c_str());
        else if (a == "--no-flash-attn") gopt.flash_attn = false;
        else if (a == "--flash-chunk") gopt.flash_chunk = std::atoi(next().c_str());
        else if (a == "--no-fuse-gr") gopt.fuse_gr = false;
        else if (a == "--event-moe") gopt.event_moe = true;
        else if (a == "--pipe-moe") gopt.pipe_moe = std::atoi(next().c_str());
        else if (a == "--super-chunk") gopt.super_chunk = std::atoi(next().c_str());
        else if (a == "--no-mma-decode") gopt.mma_decode = false;
        else if (a == "--dec-splits") gopt.dec_splits = std::atoi(next().c_str());
        else if (a == "--dec-kernel") gopt.dec_kernel = std::atoi(next().c_str());
        else if (a == "--no-few-gemm") gopt.few_gemm = false;
        else if (a == "--no-wide-norm") gopt.wide_norm = false;
        else if (a == "--moe-span") gopt.moe_span = std::atoi(next().c_str());
        else if (a == "--no-fast-q8") gopt.fast_q8 = false;
        else if (a == "--gemv1-split") gopt.gemv1_split = true;
        else if (a == "--no-router-bf16") gopt.router_bf16 = false;
        else if (a == "--tile-shape") gopt.tile_shape = std::atoi(next().c_str());
        else if (a == "--no-dn-reg") gopt.dn_reg = false;
        else if (a == "--mma-attn") gopt.mma_attn = std::atoi(next().c_str());
        else if (a == "--spec") copt.spec_k = std::atoi(next().c_str());
        else if (a == "--no-prefetch") copt.prefetch = false;
        else if (a == "--no-prefill-demote") copt.prefill_demote = false;
        else if (a == "--tail-warm") copt.tail_warm = std::atoi(next().c_str());
        else if (a == "--tail-min") copt.tail_min = std::atoi(next().c_str());
        else if (a == "--no-prefeed") cfg.prefeed = false;
        else if (a == "--idle-advise-mb") copt.idle_advise_mb = std::atoi(next().c_str());
        else if (a == "--tail-tokens") copt.tail_tokens = std::atoi(next().c_str());
        else if (a == "--tensor-gemm2") gopt.tensor_gemm2 = std::atoi(next().c_str());
        else if (a == "--eg-parallel") gopt.eg_parallel = std::atoi(next().c_str());
        else if (a == "--eg-readers") gopt.eg_readers = std::atoi(next().c_str());
        else if (a == "--attm") gopt.attm = std::atoi(next().c_str());
        else if (a == "--sync-mode") gopt.sync_mode = std::atoi(next().c_str());
        else if (a == "--release-ws") gopt.release_ws = true;
        else if (a == "--prompt-stream") copt.prompt_stream = std::atoi(next().c_str());
        else if (a == "--prefix-dir") copt.prefix_dir = next();
        else if (a == "--prefix-gb") copt.prefix_gb = std::atof(next().c_str());
        else if (a == "--prefix-gap") copt.prefix_gap = std::atoi(next().c_str());
        else if (a == "--prefix-min") copt.prefix_min = std::atoi(next().c_str());
        else if (a == "--no-prefix-store") copt.prefix_gb = 0;
        else if (a == "--abort-every") copt.abort_every = std::atoi(next().c_str());
        else if (a == "--log-requests") cfg.log_dir = next();
        else if (a == "--qos") thread_qos_level() = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown flag %s\nusage: qe-server [--stub] [-m model.gguf] [--port 8095] [--host 127.0.0.1] [--model-name mac-mini-local] [--threads N] [--ctx N] [--map f] [--allow-unmapped] [--f32-kv] [--expert-cache-gb G|auto] [--mem-budget-gb 10] [--gpu|--cpu] [--attn-chunk N] [--gemv-sg N] [--prefill-chunk 1024] [--no-seq-kernels] [--no-tile-gemm] [--no-tensor-gemm] [--tensor-gemm-min 32] [--no-tensor-attn] [--attn-tgs 256] [--host-gr] [--commit-every 48] [--concurrent] [--no-fast-q6k] [--no-fast-q8] [--no-fuse-gr] [--event-moe] [--pipe-moe 0|1|2] [--super-chunk 8192] [--moe-span 4096] [--no-mma-decode] [--dec-splits 256|0] [--dec-kernel 1..13] [--no-few-gemm] [--no-wide-norm] [--gemv1-rows 4096] [--no-flash-attn] [--flash-chunk 2048] [--mma-attn 8|4|0] [--no-dn-reg] [--tile-shape 1|2|0] [--no-overlap-io] [--prefill-ahead 1] [--prefill-guess 1|0] [--prefill-spin 512|0] [--tail-merge 512|0] [--prefill-overlap 1|0] [--gr-upmix 0|1] [--pair-gemv 0|1] [--dn-fuse 0|1] [--prefill-bridge 0|1] [--no-keep-reply-tokens] [--reply-checkpoints 3] [--spec 0] [--spec-keep 1|0] [--no-prefetch] [--no-page-cache] [--io-threads 8] [--io-piece-kb 512] [--prefetch-k 4] [--prefetch2 0] [--prefetch-p 0] [--cache-classes 3] [--prefetch-queue 2] [--no-prefill-demote] [--tail-warm 32|0|-1] [--tail-tokens 4096] [--tail-min 2048] [--idle-advise-mb 0] [--prompt-stream 0|1] [--tensor-gemm2 0|N] [--eg-parallel 1|0] [--eg-readers 32|0] [--attm 0..4] [--sync-mode 2|1|0] [--qos 0|1] [--release-ws] [--qsa 0|1] [--qsa-var 0..31] [--qsa-topk N] [--prefix-dir D] [--prefix-gb 4] [--prefix-gap 8192] [--prefix-min 1024] [--no-prefix-store] [--abort-every 8192] [--log-requests DIR] [--no-restore-reasoning] [--preserve-thinking client|always] [--no-prefeed] [--request-log FILE] [--no-request-log]\n", a.c_str()); return 1; }
    }
    apply_thread_qos();
    std::unique_ptr<Device> dev;  // declared before the backend: destroyed after it
    std::unique_ptr<Backend> be;
    if (stub || model.empty()) {
        if (!stub) std::fprintf(stderr, "[qe-server] no engine backend in this round yet; starting the stub backend\n");
        be.reset(new StubBackend());
    } else {
        std::string err;
        if (gpu) {
            dev.reset(shim ? make_shim_device() : make_metal_device(&err));
            if (!dev) { std::fprintf(stderr, "[qe-server] no Metal device: %s\n", err.c_str()); return 1; }
            dev->commit_every = commit_every;
            dev->concurrent = concurrent;
            auto* m = new GpuModel();
            if (!m->load_gpu(model, copt, gopt, dev.get(), &err)) { std::fprintf(stderr, "[qe-server] %s\n", err.c_str()); delete m; return 1; }
            be.reset(m);
        } else {
            auto* m = new CpuModel();
            if (!m->load(model, copt, &err)) { std::fprintf(stderr, "[qe-server] %s\n", err.c_str()); delete m; return 1; }
            be.reset(m);
        }
    }
    std::mutex gen_mu;
    std::fprintf(stderr, "[qe-server] %s backend, model name '%s', listening on http://%s:%d\n", be->name().c_str(),
                 cfg.model_name.c_str(), cfg.host.c_str(), cfg.port);
    bool ok = http_serve(cfg.host, cfg.port, [&](const HttpRequest& req, HttpWriter& w) {
        if (req.method == "OPTIONS") return (void)w.respond(200, "text/plain", "");
        if (req.path == "/health") return (void)w.respond(200, "application/json", "{\"status\":\"ok\"}");
        if (req.path == "/v1/models" && req.method == "GET") {
            JValue m = JValue::obj(), list = JValue::arr(), d = JValue::obj();
            m.set("id", JValue::str(cfg.model_name));
            m.set("object", JValue::str("model"));
            m.set("owned_by", JValue::str("local"));
            m.set("context_length", JValue::num(be->context_size()));
            list.push(m);
            d.set("object", JValue::str("list"));
            d.set("data", list);
            return (void)w.respond(200, "application/json", d.dump());
        }
        if (req.path == "/v1/chat/completions") {
            if (req.method != "POST") return send_error(w, 405, "use POST");
            return handle_chat(*be, gen_mu, cfg, req, w);
        }
        send_error(w, 404, "unknown path " + req.path);
    });
    if (!ok) { std::fprintf(stderr, "[qe-server] cannot listen on %s:%d\n", cfg.host.c_str(), cfg.port); return 1; }
    return 0;
}
