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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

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
        // reply: think block unless the prompt pre-closed it, then echo the last user line
        std::string prompt;
        for (auto t : tokens) prompt += vocab_[(size_t)t];
        size_t u = prompt.rfind("<|im_start|>user\n");
        std::string last = u == std::string::npos ? "" : prompt.substr(u + 17);
        size_t e = last.find("<|im_end|>");
        if (e != std::string::npos) last.resize(e);
        bool prefilled_think = prompt.size() >= 19 && prompt.compare(prompt.size() - 19, 19, "<think>\n\n</think>\n\n") == 0;
        reply_ = (prefilled_think ? "" : "<think>\nThe user said something. Let me think about it carefully step by step.\n</think>\n\n") +
                 std::string("You said: ") + last;
        replay_ = tokenize(reply_);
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
};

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

static void handle_chat(Backend& be, std::mutex& gen_mu, const ServerCfg& cfg, const HttpRequest& req, HttpWriter& w) {
    JValue body;
    std::string err;
    if (!json_parse(req.body, &body, &err) || body.kind != JValue::OBJ) return send_error(w, 400, "invalid JSON: " + err);
    const JValue* msgs = body.get("messages");
    if (!msgs || msgs->kind != JValue::ARR || msgs->a.empty()) return send_error(w, 400, "messages must be a non-empty array");
    bool stream = body.get_bool("stream", false);
    int max_tokens = (int)body.get_num("max_tokens", body.get_num("max_completion_tokens", cfg.default_max_tokens));
    SampleParams sp;
    sp.temperature = (float)body.get_num("temperature", 0.0);
    sp.top_p = (float)body.get_num("top_p", 1.0);
    sp.top_k = (int)body.get_num("top_k", 0);
    sp.seed = (uint64_t)body.get_num("seed", 0);
    // thinking controls: thinking_budget_tokens (top level or inside chat_template_kwargs), enable_thinking
    int think_budget = (int)body.get_num("thinking_budget_tokens", -1);
    bool enable_thinking = true;
    if (const JValue* kw = body.get("chat_template_kwargs")) {
        enable_thinking = kw->get_bool("enable_thinking", true);
        think_budget = (int)kw->get_num("thinking_budget_tokens", think_budget);
    }
    if (const JValue* th = body.get("thinking")) {  // {"type":"enabled","budget_tokens":N}
        if (th->get_str("type") == "disabled") enable_thinking = false;
        think_budget = (int)th->get_num("budget_tokens", think_budget);
    }
    if (think_budget == 0) enable_thinking = false;
    std::vector<std::string> stops;
    if (const JValue* st = body.get("stop")) {
        if (st->kind == JValue::STR) stops.push_back(st->s);
        for (auto& x : st->a) if (x.kind == JValue::STR) stops.push_back(x.s);
    }
    ChatFormat fmt;
    std::string prompt = render_chat(fmt, *msgs, body.get("tools"), enable_thinking);

    std::lock_guard<std::mutex> lk(gen_mu);  // single user: serialize generations
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::vector<int32_t> toks = be.tokenize(prompt);
    if ((int)toks.size() + 1 > be.context_size()) return send_error(w, 400, "prompt exceeds the context window");
    max_tokens = std::min(max_tokens, be.context_size() - (int)toks.size());
    PrefillStats ps = be.prefill(toks);
    double t_first = 0;
    std::string id = now_id();
    long created = (long)std::time(nullptr);
    if (stream) w.start_sse();

    auto chunk = [&](const std::string& reasoning, const std::string& content, const char* finish) {
        JValue c = JValue::obj();
        c.set("id", JValue::str(id));
        c.set("object", JValue::str("chat.completion.chunk"));
        c.set("created", JValue::num((double)created));
        c.set("model", JValue::str(cfg.model_name));
        JValue choice = JValue::obj(), delta = JValue::obj();
        choice.set("index", JValue::num(0));
        if (!reasoning.empty()) delta.set("reasoning_content", JValue::str(reasoning));
        if (!content.empty()) delta.set("content", JValue::str(content));
        choice.set("delta", delta);
        choice.set("finish_reason", finish ? JValue::str(finish) : JValue());
        JValue arr = JValue::arr();
        arr.push(choice);
        c.set("choices", arr);
        w.send_event(c.dump());
    };

    // the prompt ends inside a think block when thinking is on and the template opened it; here the
    // model opens it itself, so start outside
    ThinkSplitter split(fmt, false);
    std::string all_reasoning, all_content, bytes_pending, held;
    int n_gen = 0, n_think = 0;
    const char* finish = "length";
    std::vector<int32_t> forced;
    if (think_budget > 0) forced = be.tokenize("\n" + fmt.think_close + "\n\n");
    size_t forced_pos = SIZE_MAX;
    while (n_gen < max_tokens) {
        int32_t tok;
        if (forced_pos < forced.size()) tok = forced[forced_pos++];
        else tok = be.sample(sp);
        if (be.is_eog(tok)) { finish = "stop"; break; }
        if (n_gen == 0) t_first = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        be.set_feed_room(max_tokens - n_gen - 1);  // feeds left after this one
        be.feed(tok);
        ++n_gen;
        bytes_pending += be.token_text(tok);
        size_t ok = utf8_complete(bytes_pending);
        std::string piece = bytes_pending.substr(0, ok);
        bytes_pending.erase(0, ok);
        std::string r, c;
        split.feed(piece, &r, &c);
        if (split.in_think()) ++n_think;
        if (think_budget > 0 && split.in_think() && n_think >= think_budget && forced_pos == SIZE_MAX) forced_pos = 0;
        // stop strings apply to visible content; hold back any tail that could start a stop string
        bool stopped = false;
        if (!stops.empty()) {
            held += c;
            c.clear();
            for (auto& s : stops) {
                size_t p = held.find(s);
                if (p != std::string::npos) { c = held.substr(0, p); held.clear(); stopped = true; break; }
            }
            if (!stopped) {
                size_t keep = 0;
                for (auto& s : stops)
                    for (size_t k = std::min(held.size(), s.size() - 1); k > keep; --k)
                        if (held.compare(held.size() - k, k, s, 0, k) == 0) { keep = k; break; }
                c = held.substr(0, held.size() - keep);
                held.erase(0, held.size() - keep);
            }
        }
        all_reasoning += r;
        all_content += c;
        if (stream && (!r.empty() || !c.empty())) chunk(r, c, nullptr);
        if (stream && !w.alive()) return;  // client went away
        if (stopped) { finish = "stop"; break; }
    }
    {
        std::string r, c;
        split.feed(bytes_pending, &r, &c);
        split.flush(&r, &c);
        if (finish != std::string("stop") || held.empty()) c = held + c;
        all_reasoning += r;
        all_content += c;
        if (stream && (!r.empty() || !c.empty())) chunk(r, c, nullptr);
    }
    double t_end = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double ttft = (t_first > 0 ? t_first : t_end) - t0;
    double decode_s = t_first > 0 ? t_end - t_first : 0;
    std::fprintf(stderr, "[qe-server] prompt %d (reused %d) ttft %.3fs prefill %.1f t/s | gen %d tok %.2f t/s | finish %s\n",
                 ps.prompt_tokens, ps.reused_tokens, ttft,
                 ps.seconds > 0 ? (ps.prompt_tokens - ps.reused_tokens) / ps.seconds : 0.0, n_gen,
                 decode_s > 0 && n_gen > 1 ? (n_gen - 1) / decode_s : 0.0, finish);
    JValue usage = JValue::obj();
    usage.set("prompt_tokens", JValue::num(ps.prompt_tokens));
    usage.set("completion_tokens", JValue::num(n_gen));
    usage.set("total_tokens", JValue::num(ps.prompt_tokens + n_gen));
    JValue details = JValue::obj();
    details.set("cached_tokens", JValue::num(ps.reused_tokens));
    usage.set("prompt_tokens_details", details);
    JValue timings = JValue::obj();
    timings.set("ttft_s", JValue::num(ttft));
    timings.set("decode_tps", JValue::num(decode_s > 0 && n_gen > 1 ? (n_gen - 1) / decode_s : 0.0));
    if (stream) {
        JValue c = JValue::obj();
        c.set("id", JValue::str(id));
        c.set("object", JValue::str("chat.completion.chunk"));
        c.set("created", JValue::num((double)created));
        c.set("model", JValue::str(cfg.model_name));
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
    msg.set("content", JValue::str(all_content));
    if (!all_reasoning.empty()) msg.set("reasoning_content", JValue::str(all_reasoning));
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
    copt.expert_cache_gb = -1;  // automatic size from --mem-budget-gb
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
        else if (a == "--tensor-gemm2") gopt.tensor_gemm2 = std::atoi(next().c_str());
        else if (a == "--eg-parallel") gopt.eg_parallel = std::atoi(next().c_str());
        else if (a == "--eg-readers") gopt.eg_readers = std::atoi(next().c_str());
        else if (a == "--attm") gopt.attm = std::atoi(next().c_str());
        else if (a == "--sync-mode") gopt.sync_mode = std::atoi(next().c_str());
        else if (a == "--release-ws") gopt.release_ws = true;
        else if (a == "--prompt-stream") copt.prompt_stream = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown flag %s\nusage: qe-server [--stub] [-m model.gguf] [--port 8095] [--host 127.0.0.1] [--model-name mac-mini-local] [--threads N] [--ctx N] [--map f] [--allow-unmapped] [--f32-kv] [--expert-cache-gb G|auto] [--mem-budget-gb 10] [--gpu|--cpu] [--attn-chunk N] [--gemv-sg N] [--prefill-chunk 1024] [--no-seq-kernels] [--no-tile-gemm] [--no-tensor-gemm] [--tensor-gemm-min 32] [--no-tensor-attn] [--attn-tgs 256] [--host-gr] [--commit-every 48] [--concurrent] [--no-fast-q6k] [--no-fast-q8] [--no-fuse-gr] [--event-moe] [--pipe-moe 0|1|2] [--super-chunk 8192] [--moe-span 4096] [--no-mma-decode] [--dec-splits 256|0] [--dec-kernel 1..13] [--no-few-gemm] [--no-wide-norm] [--gemv1-rows 4096] [--no-flash-attn] [--flash-chunk 2048] [--mma-attn 8|4|0] [--no-dn-reg] [--tile-shape 1|2|0] [--no-overlap-io] [--spec 0] [--spec-keep 1|0] [--no-prefetch] [--no-page-cache] [--io-threads 8] [--io-piece-kb 512] [--prefetch-k 4] [--prefetch2 0] [--prefetch-p 0] [--cache-classes 3] [--prefetch-queue 2] [--no-prefill-demote] [--tail-warm -1|0|N] [--prompt-stream 0|1] [--tensor-gemm2 0|N] [--eg-parallel 1|0] [--eg-readers 32|0] [--attm 0..4] [--sync-mode 2|1|0] [--release-ws] [--qsa 0|1] [--qsa-var 0..31] [--qsa-topk N]\n", a.c_str()); return 1; }
    }
    std::unique_ptr<Device> dev;  // declared before the backend: destroyed after it
    std::unique_ptr<Backend> be;
    if (stub || model.empty()) {
        if (!stub) std::fprintf(stderr, "[qe-server] no engine backend in this round yet; starting the stub backend\n");
        be.reset(new StubBackend());
    } else {
        std::string err;
        if (gpu) {
            dev.reset(make_metal_device(&err));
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
