// Original code.
#include "arch.h"
#include "quant.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

namespace qe {

#include "tensor_map_def.inc"  // QE_TENSOR_MAP_DEF, generated from src/tensor_map.def

const char* default_tensor_map() { return QE_TENSOR_MAP_DEF; }

static std::vector<std::string> split_bar(const std::string& s) {
    std::vector<std::string> r;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find('|', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) r.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return r;
}

bool TensorMap::parse(const std::string& text, std::string* err) {
    std::istringstream in(text);
    std::string line;
    int ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        size_t h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        std::istringstream ls(line);
        std::string kind, name, val;
        if (!(ls >> kind)) continue;
        if (!(ls >> name >> val)) { *err = "tensor map line " + std::to_string(ln) + ": expected '<kind> <name> <value>'"; return false; }
        if (kind == "key") keys[name] = split_bar(val);
        else if (kind == "role") roles[name] = split_bar(val);
        else if (kind == "opt") opts[name] = val;
        else { *err = "tensor map line " + std::to_string(ln) + ": unknown kind '" + kind + "'"; return false; }
    }
    return true;
}

std::string TensorMap::opt(const std::string& k, const std::string& def) const {
    auto it = opts.find(k);
    return it == opts.end() ? def : it->second;
}

bool load_tensor_map(const std::string& path, TensorMap* m, std::string* err) {
    if (!m->parse(default_tensor_map(), err)) return false;
    if (path.empty()) return true;
    std::ifstream f(path);
    if (!f) { *err = "cannot open tensor map " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    return m->parse(ss.str(), err);  // later lines override built-in ones
}

static std::string subst(std::string s, const std::string& arch, int il) {
    for (size_t p; (p = s.find("{arch}")) != std::string::npos;) s.replace(p, 6, arch);
    for (size_t p; (p = s.find("{L}")) != std::string::npos;) s.replace(p, 3, std::to_string(il));
    return s;
}

static double mean_of(GGUFFile& f, const GTensor* t) {
    if (!t || !qtraits(t->type).dequant) return 1.0;
    std::vector<float> v((size_t)t->nelements());
    dequant_row(t->type, f.tensor_data(*t), v.data(), t->nelements());
    double s = 0;
    for (float x : v) s += x;
    return v.empty() ? 1.0 : s / v.size();
}

bool ArchConfig::load(GGUFFile& f, const TensorMap& m, std::string* err) {
    arch = f.arch();
    auto key_int = [&](const char* k, int def) -> int {
        auto it = m.keys.find(k);
        if (it == m.keys.end()) return def;
        for (auto& c : it->second) {
            const GValue* v = f.get(subst(c, arch, 0));
            if (!v) continue;
            if (v->type == GVType::ARRAY) {  // per-layer arrays: take the maximum
                int64_t mx = 0;
                for (uint64_t i = 0; i < v->arr_n; ++i) mx = std::max<int64_t>(mx, v->arr_i(i));
                return (int)mx;
            }
            return (int)f.get_int(subst(c, arch, 0), def);
        }
        return def;
    };
    auto key_f = [&](const char* k, float def) -> float {
        auto it = m.keys.find(k);
        if (it == m.keys.end()) return def;
        for (auto& c : it->second)
            if (const GValue* v = f.get(subst(c, arch, 0))) return (float)v->as_float();
        return def;
    };
    n_layer = key_int("n_layer", 0);
    n_embd = key_int("n_embd", 0);
    n_head = key_int("n_head", 0);
    n_head_kv = key_int("n_head_kv", n_head);
    hd_k = key_int("head_dim_k", n_head ? n_embd / std::max(n_head, 1) : 0);
    hd_v = key_int("head_dim_v", hd_k);
    rms_eps = key_f("rms_eps", 1e-6f);
    rope_base = key_f("rope_base", 1e6f);
    rope_dims = key_int("rope_dims", hd_k);
    n_expert = key_int("n_expert", 0);
    n_expert_used = key_int("n_expert_used", 0);
    expert_ff = key_int("expert_ff", 0);
    shared_ff = key_int("shared_ff", 0);
    ssm_conv = key_int("ssm_conv", 4);
    ssm_dk = key_int("ssm_dk", 0);
    ssm_nk = key_int("ssm_nk", 0);
    ssm_nv = key_int("ssm_nv", 0);
    int inner = key_int("ssm_inner", 0);
    ssm_dv = ssm_nv ? inner / ssm_nv : 0;
    hc_n = std::max(1, key_int("hc_n", 1));
    hc_rank = key_int("hc_rank", 0);
    n_nextn = key_int("n_nextn", 0);
    ple_ngram = key_int("ple_ngram", 0);
    ple_heads = key_int("ple_heads", 0);
    ple_convk = key_int("ple_conv", 4);
    idx_heads = key_int("idx_heads", 0);
    idx_dim = key_int("idx_dim", 0);
    idx_topk = key_int("idx_topk", 0);
    auto key_arr = [&](const char* k) -> std::vector<int64_t> {
        std::vector<int64_t> out;
        auto it = m.keys.find(k);
        if (it == m.keys.end()) return out;
        for (auto& c : it->second)
            if (const GValue* v = f.get(subst(c, arch, 0))) {
                if (v->type == GVType::ARRAY) for (uint64_t i = 0; i < v->arr_n; ++i) out.push_back(v->arr_i(i));
                else out.push_back(f.get_int(subst(c, arch, 0), 0));
                break;
            }
        return out;
    };
    ple_mult = key_arr("ple_mult");
    ple_off = key_arr("ple_offsets");
    ple_vocab = key_arr("ple_vocab");
    for (int64_t x : key_arr("ple_layers")) ple_layers.push_back((int)x);
    for (int64_t x : key_arr("compress")) compress.push_back((int)x);
    {
        auto pv = key_arr("ple_pad");
        if (!pv.empty()) ple_pad = pv[0];
    }
    ple_dim = key_int("ple_dim", 0);
    n_ctx_train = key_int("n_ctx_train", 0);
    const int n_block = n_layer;
    if (n_nextn > 0 && n_nextn < n_layer) n_layer -= n_nextn;
    if (n_layer <= 0 || n_embd <= 0) { *err = "metadata lacks block_count / embedding_length (check the key lines of the tensor map)"; return false; }

    std::set<std::string> claimed;
    auto resolve = [&](const std::string& role, int il) -> const GTensor* {
        auto it = m.roles.find(role);
        if (it == m.roles.end()) return nullptr;
        for (auto& c : it->second) {
            const GTensor* t = f.tensor(subst(c, arch, il));
            if (t) { claimed.insert(t->name); return t; }
        }
        return nullptr;
    };
    for (auto& r : m.roles) {
        if (r.second.empty() || r.second[0].find("{L}") != std::string::npos) continue;
        if (const GTensor* t = resolve(r.first, 0)) g[r.first] = t;
    }
    if (!g.count("output") && g.count("tok_embd")) {
        g["output"] = g["tok_embd"];
        log.push_back("LM head tied to token_embd");
    }
    layers.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        LayerDesc& L = layers[il];
        L.il = il;
        for (auto& r : m.roles) {
            if (r.second.empty() || r.second[0].find("{L}") == std::string::npos) continue;
            if (const GTensor* t = resolve(r.first, il)) L.t[r.first] = t;
        }
        if (L.has("wq")) L.kind = LayerKind::FULL_ATTN;
        else if (L.has("ssm_out")) L.kind = LayerKind::DELTA_NET;
    }
    if (n_block > n_layer) {  // MTP block: same roles as a main layer, numbered after the stack
        LayerDesc& L = mtp.L;
        L.il = n_layer;
        for (auto& r : m.roles) {
            if (r.second.empty() || r.second[0].find("{L}") == std::string::npos) continue;
            if (const GTensor* t = resolve(r.first, n_layer)) L.t[r.first] = t;
        }
        if (L.has("wq")) L.kind = LayerKind::FULL_ATTN;
        else if (L.has("ssm_out")) L.kind = LayerKind::DELTA_NET;
        auto nx = [&](const char* s) -> const GTensor* {
            const GTensor* t = f.tensor("blk." + std::to_string(n_layer) + ".nextn." + s + ".weight");
            if (t) claimed.insert(t->name);
            return t;
        };
        mtp.eh = nx("eh_proj"); mtp.enorm = nx("enorm"); mtp.hnorm = nx("hnorm");
        mtp.head_norm = nx("hc_head_norm"); mtp.head_down = nx("hc_head_down"); mtp.head_up = nx("hc_head_up");
    }
    for (auto& t : f.tensors) {
        if (claimed.count(t.name)) continue;
        int bl = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &bl) == 1 && bl >= n_layer && bl < n_block) { skipped.push_back(t.name); continue; }
        unmapped.push_back(t.name);
    }
    if (!skipped.empty())
        log.push_back(std::to_string(n_nextn) + " MTP block(s) after layer " + std::to_string(n_layer - 1) + ": " +
                      std::to_string(skipped.size()) + " tensors not tied to a role");
    if (mtp.ok()) log.push_back("MTP block " + std::to_string(n_layer) + ": " + std::to_string(mtp.L.t.size()) + " layer tensors + nextn " +
                                (mtp.head_down ? "with its own stream read" : "without a stream read") + " (draft source for --mtp)");
    if (const GTensor* te = gt("tok_embd")) n_vocab = (int)te->ne[1];

    // ---- options
    std::string o = m.opt("norm_plus_one", "auto");
    if (o == "auto") {
        const GTensor* probe = layers.empty() ? nullptr : layers[0].get("attn_norm");
        std::string pname = "blk.0 attn_norm";
        if (!probe)
            for (auto& L : layers)
                if ((probe = L.get("q_norm"))) { pname = "blk." + std::to_string(L.il) + " attn_q_norm"; break; }
        double mu = mean_of(f, probe);
        norm_plus_one = std::fabs(mu) < 0.25;
        log.push_back("norm_plus_one=" + std::string(norm_plus_one ? "yes" : "no") + " (mean of " + pname + " = " +
                      std::to_string(mu) + ")");
    } else norm_plus_one = o == "yes";
    o = m.opt("q_gate", "auto");
    if (o == "auto") {
        q_gate = QG_NONE;
        for (auto& L : layers)
            if (const GTensor* wq = L.get("wq")) {
                q_gate = wq->ne[1] == 2LL * n_head * hd_k ? QG_PER_HEAD : QG_NONE;
                break;
            }
        log.push_back(std::string("q_gate=") + (q_gate == QG_PER_HEAD ? "per_head (wq rows = 2 x heads x head_dim)" : "no"));
    } else q_gate = o == "per_head" ? QG_PER_HEAD : o == "split" ? QG_SPLIT : QG_NONE;
    rope_neox = m.opt("rope_style", "neox") != "adjacent";
    qkv_grouped = m.opt("qkv_layout", "flat") == "grouped";
    ba_grouped = m.opt("ba_layout", "flat") == "grouped";
    vhead_interleave = m.opt("vhead_map", "interleave") != "tile";
    o = m.opt("ssm_a", "auto");
    if (o == "auto") {
        ssm_a_is_log = false;
        for (auto& L : layers)
            if (const GTensor* a = L.get("ssm_a")) {
                std::vector<float> v((size_t)a->nelements());
                dequant_row(a->type, f.tensor_data(*a), v.data(), a->nelements());
                bool all_neg = true;
                for (float x : v) all_neg = all_neg && x < 0;
                ssm_a_is_log = !all_neg;
                log.push_back(std::string("ssm_a holds ") + (ssm_a_is_log ? "A_log (some values >= 0)" : "A = -exp(A_log) (all negative)"));
                break;
            }
    } else ssm_a_is_log = o == "a_log";
    router = m.opt("router", "softmax_norm");
    shared_gate = m.opt("shared_gate", "sigmoid");
    hc_mode = m.opt("hc_mode", "auto");
    if (hc_mode == "auto") {
        hc_mode = "dynamic_tanh";
        for (auto& L : layers) if (L.has("hc_attn_down") && L.has("hc_attn_up")) { hc_mode = "gated_residual"; break; }
    }
    hc_npo = m.opt("hc_norm_plus_one", "auto");
    hc_read_first = m.opt("hc_split", "read_first") != "write_first";
    hc_init_copy = m.opt("hc_init", "copy") != "first";
    if (gr()) log.push_back(std::string("hyper-connections: gated residual, ") + std::to_string(hc_n) + " streams, rank " +
                            std::to_string(hc_rank) + (hc_read_first ? ", down rows [read | write]" : ", down rows [write | read]") +
                            (hc_init_copy ? ", embedding copied to every stream" : ", embedding in stream 0"));
    ple_mode = m.opt("ple_mode", "auto");
    if (ple_mode == "auto") {
        ple_mode = "gemma3n";
        for (auto& L : layers) if (L.has("eg_key") && L.has("eg_value")) { ple_mode = "engram"; break; }
    }
    {
        std::string h = m.opt("eg_hash", "xor_cur_first");
        eg_hash = h == "xor_old_first" ? 1 : h == "add_cur_first" ? 2 : 0;
        ple_eos = ple_pad;
        if (m.opt("eg_pad", "ple_pad") == "skip") ple_pad = -1;
        ple_dil = m.opt("eg_dilation", "ngram") == "1" ? 1 : std::max(1, ple_ngram);
        eg_before = m.opt("eg_where", "before") != "after";
        eg_signed_sqrt = m.opt("eg_gate", "signed_sqrt") != "sigmoid";
        eg_reset_eos = m.opt("eg_eos", "reset") != "off";
    }
    {   // Qwen4-Exp: sigmoid gate (NeMo AutoModel / Megatron-Bridge docs); Qwen3-Next / 3.5: silu
        const bool q4 = arch.find("qwen4") != std::string::npos;
        const std::string g = m.opt("dn_gate", "auto");
        dn_gate_sigmoid = g == "auto" ? q4 : g == "sigmoid";
    }
    log.push_back(std::string("delta-net output gate: ") + (dn_gate_sigmoid ? "sigmoid(z)" : "silu(z)"));
    dn_beta2 = m.opt("dn_beta", "sigmoid") == "2sigmoid";
    dn_qscale = m.opt("dn_qscale", "on") != "off";
    dn_l2 = m.opt("dn_l2", "on") != "off";
    gr_sum = m.opt("gr_reduce", "mean") == "sum";
    out_sum = m.opt("out_reduce", "mean") == "sum";
    hc_div = m.opt("hc_down_div", "n") != "1";
    if (dn_beta2 || !dn_qscale || !dn_l2)
        log.push_back(std::string("delta-net variant: beta ") + (dn_beta2 ? "2 sigmoid(b)" : "sigmoid(b)") +
                      ", q scale " + (dn_qscale ? "on" : "off") + ", q/k L2 norm " + (dn_l2 ? "on" : "off") + " (CPU engine only)");
    if (gr_sum || out_sum || !hc_div)
        log.push_back(std::string("gated residual variant: sublayer read ") + (gr_sum ? "sum" : "mean") + ", output mixer " +
                      (out_sum ? "sum" : "mean") + ", down input " + (hc_div ? "/ n" : "not divided"));
    // value ranges of the small per-head delta-net tensors, so a run log shows what the file stores
    for (auto& L : layers) {
        const GTensor* a = L.get("ssm_a");
        const GTensor* dt = L.get("ssm_dt");
        if (!a || !dt) continue;
        auto range = [&](const GTensor* t, const char* nm) {
            std::vector<float> v((size_t)t->nelements());
            dequant_row(t->type, f.tensor_data(*t), v.data(), t->nelements());
            float lo = v[0], hi = v[0];
            double s = 0;
            for (float x : v) { lo = std::min(lo, x); hi = std::max(hi, x); s += x; }
            char b[160];
            std::snprintf(b, sizeof b, "%s first delta-net layer: min %.4g mean %.4g max %.4g", nm, lo, s / v.size(), hi);
            log.push_back(b);
        };
        range(a, "ssm_a");
        range(dt, "ssm_dt");
        break;
    }
    dbg_layers = std::atoi(m.opt("debug_layers", "-1").c_str());
    {
        const std::string sk = m.opt("debug_skip", "none");
        dbg_skip = (sk.find("attn") != std::string::npos ? 1u : 0u) | (sk.find("delta") != std::string::npos ? 2u : 0u) |
                   (sk.find("ffn") != std::string::npos ? 4u : 0u) | (sk.find("engram") != std::string::npos ? 8u : 0u);
        {
            const std::string dr = m.opt("debug_drop", "none");
            if (dr != "none") {
                std::stringstream ss(dr);
                std::string it;
                while (std::getline(ss, it, ',')) if (!it.empty()) dbg_drop.push_back(std::atoi(it.c_str()));
                log.push_back("DIAGNOSTIC: layers [" + dr + "] left out (CPU engine only; outputs are not the model's)");
            }
        }
        if (dbg_layers >= 0 || dbg_skip)
            log.push_back("DIAGNOSTIC: first " + (dbg_layers >= 0 ? std::to_string(dbg_layers) : std::string("all")) +
                          " layers, skipping [" + sk + "] (CPU engine only; outputs are not the model's)");
    }
    if (engram()) {
        char b[256];
        std::snprintf(b, sizeof b, "n-gram memory: orders 2..%d, %d heads each, row dim %d, conv %d dilation %d, hash %s, pad id %lld, %s the layer, gate %s, eos %s",
                      ple_ngram, ple_heads, ple_dim, ple_convk, ple_dil, eg_hash == 1 ? "xor_old_first" : eg_hash == 2 ? "add_cur_first" : "xor_cur_first",
                      (long long)ple_pad, eg_before ? "before" : "after", eg_signed_sqrt ? "sigmoid(signed_sqrt)" : "sigmoid",
                      eg_reset_eos ? "resets history" : "ignored");
        log.push_back(b);
    }
    if (idx_topk > 0) log.push_back("sparse attention indexer present (top " + std::to_string(idx_topk) + "): attention runs dense unless --qsa 1; dense is exact only up to " +
                                    std::to_string(idx_topk) + " tokens of context (see LIMITS.md)");

    // derive delta-net sizes from tensors when metadata is missing
    for (auto& L : layers) {
        if (L.kind != LayerKind::DELTA_NET) continue;
        if (!ssm_nv) if (const GTensor* dt = L.get("ssm_dt")) ssm_nv = (int)dt->ne[0];
        if (!ssm_dv) if (const GTensor* nw = L.get("ssm_norm")) ssm_dv = (int)nw->ne[0];
        if (const GTensor* c = L.get("ssm_conv")) {
            ssm_conv = (int)c->ne[0];
            if (ssm_nk && !ssm_dk) ssm_dk = (int)((c->ne[1] - (int64_t)ssm_nv * ssm_dv) / (2 * ssm_nk));
        }
        break;
    }
    return true;
}

std::string ArchConfig::summary() const {
    char b[1024];
    int nf = 0, nd = 0, nm = 0;
    for (auto& L : layers) {
        nf += L.kind == LayerKind::FULL_ATTN;
        nd += L.kind == LayerKind::DELTA_NET;
        nm += L.moe();
    }
    std::snprintf(b, sizeof b,
                  "arch %s: %d layers (%d full attention, %d delta-net, %d MoE), embd %d, vocab %d\n"
                  "  attention: %d heads, %d kv heads, head dim %d/%d, rope dims %d base %.0f, eps %g\n"
                  "  experts: %d (top %d), ff %d, shared ff %d\n"
                  "  delta-net: conv %d, k heads %d x %d, v heads %d x %d\n"
                  "  hyper-connections n=%d (%s), per-layer embedding dim %d (%s)\n",
                  arch.c_str(), n_layer, nf, nd, nm, n_embd, n_vocab, n_head, n_head_kv, hd_k, hd_v, rope_dims,
                  rope_base, rms_eps, n_expert, n_expert_used, expert_ff, shared_ff, ssm_conv, ssm_nk, ssm_dk, ssm_nv,
                  ssm_dv, hc_n, hc_mode.c_str(), ple_dim, ple_mode.c_str());
    std::string s = b;
    for (auto& l : log) s += "  decided: " + l + "\n";
    if (!unmapped.empty()) {
        s += "  UNMAPPED tensors (" + std::to_string(unmapped.size()) + "):";
        for (size_t i = 0; i < unmapped.size() && i < 24; ++i) s += " " + unmapped[i];
        if (unmapped.size() > 24) s += " ...";
        s += "\n";
    }
    return s;
}

}  // namespace qe
