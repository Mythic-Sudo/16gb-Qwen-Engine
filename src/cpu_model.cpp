// CPU reference forward pass. Original code. Math per layer kind is described in comments; the
// forms of hyper-connections and per-layer embeddings are assumptions until the real GGUF is seen
// (the loader refuses to run if their tensors have shapes these forms do not expect).
#include "cpu_model.h"
#include <sys/stat.h>
#include <cstdlib>
#include "model_info.h"
#include "io_pool.h"
#include "quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sys/mman.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace qe {

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
static inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

struct CpuModel::EgPrefetch {
    int pos0 = 0, n = 0, span = 0, nh = 0;
    uint64_t rb = 0;
    std::vector<int64_t> ids;   // n * nh row indices (-1: zero row)
    std::vector<uint8_t> raw;   // n * nh * rb raw rows
    std::mutex mu;
    std::condition_variable cv;
    int spans_done = 0;
    std::atomic<bool> failed{false}, stop{false};
    std::thread driver;
    double wall_s = 0;
};

CpuModel::~CpuModel() {
    idle_end();
    engram_prefetch_end();
    ecache_.reset();
    if (ecache_mem_) munmap(ecache_mem_, ecache_bytes_);
}

bool CpuModel::load(const std::string& path, const CpuOptions& o, std::string* err) {
    opt_ = o;
    model_path_ = path;
    if (!file_.open(path, err)) return false;
    TensorMap m;
    if (!load_tensor_map(o.map_path, &m, err)) return false;
    if (!cfg_.load(file_, m, err)) return false;
    if (!tok_.load(file_, err)) return false;
    std::fprintf(stderr, "%s", cfg_.summary().c_str());
    {   // n-gram / draft data shipped with the model (for example in the second shard): reported, not
        // used yet. Its format is unknown until a dump shows it; drafts come from prompt lookup.
        auto lower = [](std::string x) { for (char& ch : x) ch = (char)std::tolower((unsigned char)ch); return x; };
        auto hit = [&](const std::string& n) { std::string l = lower(n); return l.find("ngram") != std::string::npos ||
            l.find("n_gram") != std::string::npos || l.find("draft") != std::string::npos || l.find("lookup") != std::string::npos; };
        int nt = 0, nk = 0;
        for (auto& t : file_.tensors) if (hit(t.name)) { if (nt++ < 8) std::fprintf(stderr, "n-gram/draft tensor: %s\n", t.name.c_str()); }
        for (auto& kv : file_.kv) if (hit(kv.first)) { if (nk++ < 8) std::fprintf(stderr, "n-gram/draft key: %s\n", kv.first.c_str()); }
        if (nt || nk) std::fprintf(stderr, "model carries n-gram/draft data (%d tensors, %d keys): not used yet, drafts come from prompt lookup\n", nt, nk);
    }
    if (!cfg_.unmapped.empty() && !o.allow_unmapped) {
        *err = std::to_string(cfg_.unmapped.size()) +
               " tensors are not used by any role in the tensor map (listed above). The math for them is not implemented or "
               "the map needs their names; refusing to run (override with --allow-unmapped).";
        return false;
    }
    for (auto& L : cfg_.layers)
        if (L.kind == LayerKind::NONE) { *err = "layer " + std::to_string(L.il) + " has neither attention nor delta-net tensors"; return false; }
    if (!cfg_.gt("tok_embd") || !cfg_.gt("output") || (!cfg_.gt("out_norm") && !(cfg_.gr() && cfg_.gt("hc_out_norm")))) {
        *err = "missing token_embd / output / output_norm (or output_hc_*) roles";
        return false;
    }
    if (cfg_.hc_n > 1 && cfg_.gr()) {
        for (auto& L : cfg_.layers)
            for (const char* r : {"hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up"})
                if (!L.has(r)) { *err = "gated residual: blk." + std::to_string(L.il) + " lacks role " + r; return false; }
        if (!cfg_.gt("hc_out_down") || !cfg_.gt("hc_out_up")) { *err = "gated residual: missing output_hc_down / output_hc_up"; return false; }
    } else if (cfg_.hc_n > 1) {
        // Implemented form (Hyper-Connections, static + dynamic tanh): see forward(). Anything else
        // is refused rather than guessed.
        for (auto& L : cfg_.layers)
            for (const char* r : {"hc_attn_static", "hc_ffn_static"}) {
                const GTensor* t = L.get(r);
                if (!t || t->nelements() != (int64_t)(cfg_.hc_n + 1) * (cfg_.hc_n + 1)) {
                    *err = "hyper-connection tensors do not match the implemented form (blk." + std::to_string(L.il) + " " + r +
                           "); round 2 implements the real form from the dump";
                    return false;
                }
            }
    }
    if (cfg_.engram()) {
        const int orders = cfg_.ple_ngram - 1, nh = orders * cfg_.ple_heads;
        const GTensor* pe = cfg_.gt("ple_embd");
        if (orders < 1 || !pe || pe->ne[0] != cfg_.ple_dim || (int)cfg_.ple_mult.size() < cfg_.ple_ngram ||
            (int)cfg_.ple_off.size() < nh || (int)cfg_.ple_vocab.size() < nh) {
            *err = "n-gram memory metadata does not match the implemented form (ngram_size, heads_per_ngram, layer_multipliers, "
                   "head_offsets, head_vocab_sizes, per_layer_token_embd)";
            return false;
        }
        for (int l : cfg_.ple_layers) {
            if (l < 0 || l >= cfg_.n_layer) { *err = "ple.layers names a layer outside the stack"; return false; }
            const LayerDesc& L = cfg_.layers[l];
            for (const char* r : {"eg_key", "eg_value", "eg_conv", "eg_norm_q", "eg_norm_k", "eg_norm_c"})
                if (!L.has(r)) { *err = "n-gram memory: blk." + std::to_string(l) + " lacks role " + r; return false; }
            if (L.get("eg_value")->ne[0] != (int64_t)nh * cfg_.ple_dim) { *err = "n-gram memory: ple_value input is not heads x row dim"; return false; }
        }
        eg_ring_n_ = std::max(16, (cfg_.ple_convk - 1) * cfg_.ple_dil + 1);
        eg_ring_.assign((size_t)eg_ring_n_ * cfg_.hc_n * cfg_.n_embd, 0.f);
    }
    int nt = o.threads > 0 ? o.threads : (int)std::max(1u, std::thread::hardware_concurrency());
    pool_.reset(new ThreadPool(nt));
    int64_t maxcols = cfg_.n_embd;
    for (auto& t : file_.tensors) maxcols = std::max<int64_t>(maxcols, t.ne[0]);
    scratch_.assign(nt, std::vector<float>((size_t)maxcols));
    kv_.resize(cfg_.n_layer + 1);  // + the MTP block's attention
    ds_.resize(cfg_.n_layer);
    const int conv_dim = 2 * cfg_.ssm_nk * cfg_.ssm_dk + cfg_.ssm_nv * cfg_.ssm_dv;
    for (auto& L : cfg_.layers)
        if (L.kind == LayerKind::DELTA_NET) {
            ds_[L.il].conv.assign((size_t)(cfg_.ssm_conv - 1) * conv_dim, 0.f);
            ds_[L.il].S.assign((size_t)cfg_.ssm_nv * cfg_.ssm_dk * cfg_.ssm_dv, 0.f);
        }
    if (o.expert_cache_gb < 0) {
        // automatic size: what is left of the memory budget after the resident weights, the 8-bit
        // KV cache at full context, the recurrent state and a workspace allowance (estimates)
        ModelLayout ml;
        std::string e2;
        double resident = 0;
        if (ml.analyze(file_, &e2)) resident = (double)(ml.resident_total - ml.token_embd_bytes);
        double kv = 0, st = 0;
        for (auto& L : cfg_.layers) {
            if (L.kind == LayerKind::FULL_ATTN) kv += (double)o.n_ctx * cfg_.n_head_kv * (cfg_.hd_k + cfg_.hd_v + 8);
            else st += ((double)(cfg_.ssm_conv - 1) * conv_dim + (double)cfg_.ssm_nv * cfg_.ssm_dk * cfg_.ssm_dv) * 4;
        }
        const double work = 0.6e9 + (double)cfg_.n_vocab * 4 * 2;  // activations, logits, staging, process (estimate)
        const double pw = extra_workspace_bytes();
        const double left = o.mem_budget_gb * 1e9 - resident * 1.02 - kv - st - work - pw;
        // round 50: the sum above is an estimate. Round 49 measured peak RSS = expert cache + about 2.3 GB on
        // Qwen4-35B-A3B at n_ctx 65536 after a real 60k prompt (6.5 GB -> 8.80 GB, 7.0 GB -> 9.34 GB). So the
        // plan keeps 3.0 GB for everything else (0.6 GB margin) plus any KV beyond the 0.7 GB measured,
        // and goes by that measured rule (the estimate is printed for comparison); never more than all
        // the experts. Calibrated on this model: a model with bigger resident weights needs a new measure.
        const double meas = o.mem_budget_gb * 1e9 - 3.0e9 - std::max(0.0, kv - 0.7e9);
        double pick = meas;
        if (ml.expert_total > 0) pick = std::min(pick, (double)ml.expert_total * 1.02);
        opt_.expert_cache_gb = std::max(0.5, pick / 1e9);
        std::fprintf(stderr, "memory plan (budget %.1f GB): resident %.2f GB, KV at %d tokens %.2f GB, recurrent state %.2f GB, "
                             "workspace %.2f GB -> estimate leaves %.2f GB, measured rule %.2f GB -> expert cache %.2f GB\n",
                     o.mem_budget_gb, resident / 1e9, o.n_ctx, kv / 1e9, st / 1e9, (work + pw) / 1e9, left / 1e9, meas / 1e9,
                     opt_.expert_cache_gb);
    }
    if (opt_.expert_cache_gb > 0) {
        // slot cache: parts per (layer, expert) in the order gate, up, (gate_up), down
        std::vector<std::vector<std::vector<ExpertPart>>> parts(cfg_.n_layer);
        std::vector<uint64_t> lsz((size_t)cfg_.n_layer, 0);  // padded bytes of one expert, per MoE layer
        for (auto& L : cfg_.layers) {
            if (!L.moe()) continue;
            parts[L.il].resize(cfg_.n_expert);
            uint64_t sz = 0;
            for (const char* r : {"exp_gate", "exp_up", "exp_gate_up", "exp_down"}) {
                const GTensor* t = L.get(r);
                if (!t) continue;
                uint64_t sl = t->nbytes / cfg_.n_expert;
                for (int e = 0; e < cfg_.n_expert; ++e) parts[L.il][e].push_back({t->file_offset + e * sl, sl});
                sz += (sl + 63) & ~63ull;
            }
            lsz[(size_t)L.il] = sz;
        }
        // round 44: slot size classes. Mixed-quant models have expert sizes that differ by layer (one
        // file here: 0.73 to 1.35 MB); one slot size for all wastes the difference. Pick up to
        // cache_classes slot sizes (each a real layer size, the largest always one of them) so the
        // padding is smallest, give each layer the smallest class that fits, and the same number of
        // slots per layer as one class would (each class holds slots for its layers).
        std::vector<uint64_t> vals;
        for (uint64_t v : lsz) if (v) vals.push_back(v);
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
        QE_CHECK(!vals.empty(), "no MoE layers for the expert cache");
        const int K = std::max(1, std::min<int>(o.cache_classes, (int)vals.size()));
        auto cap_of = [](const std::vector<uint64_t>& caps, uint64_t v) {
            for (uint64_t c : caps) if (c >= v) return c;
            return caps.back();
        };
        std::vector<uint64_t> caps{vals.back()};
        {   // greedy: add the cap that saves the most padding, K - 1 times (exact for small K in practice)
            for (int it = 1; it < K; ++it) {
                uint64_t bestv = 0, bestu = ~0ull;
                for (uint64_t v : vals) {
                    if (std::find(caps.begin(), caps.end(), v) != caps.end()) continue;
                    std::vector<uint64_t> c2 = caps;
                    c2.push_back(v);
                    std::sort(c2.begin(), c2.end());
                    uint64_t u = 0;
                    for (uint64_t x : lsz) if (x) u += cap_of(c2, x);
                    if (u < bestu) { bestu = u; bestv = v; }
                }
                if (!bestv) break;
                caps.push_back(bestv);
                std::sort(caps.begin(), caps.end());
            }
        }
        // test hook (shim): odd MoE layers in a second, larger class, so one-size toy models run the
        // multi-class paths too
        const bool split_test = std::getenv("QE_CACHE_SPLIT_TEST") != nullptr;
        if (split_test) caps = {caps.back(), caps.back() + 4096};
        std::vector<int> lcls((size_t)cfg_.n_layer, 0), per((size_t)caps.size(), 0);
        uint64_t per_layer_bytes = 0;  // one slot for every MoE layer
        for (size_t l = 0; l < lsz.size(); ++l) {
            if (!lsz[l]) continue;
            uint64_t c = cap_of(caps, lsz[l]);
            if (split_test && (l & 1)) c = caps.back();
            lcls[l] = (int)(std::find(caps.begin(), caps.end(), c) - caps.begin());
            ++per[(size_t)lcls[l]];
            per_layer_bytes += c;
        }
        const int spl = (int)(opt_.expert_cache_gb * 1e9 / (double)per_layer_bytes);  // slots per layer
        std::vector<int> cslots(caps.size(), 0);
        int nslots = 0;
        uint64_t total = 0;
        for (size_t c = 0; c < caps.size(); ++c) { cslots[c] = spl * per[c]; nslots += cslots[c]; total += caps[c] * (uint64_t)cslots[c]; }
        QE_CHECK(spl >= 1 && nslots >= 2 * cfg_.n_expert_used, "expert cache too small");
        // page-aligned anonymous memory: pages are committed only when a slot is first filled, and
        // the GPU path wraps the same memory as one Metal buffer without a copy
        ecache_bytes_ = ((size_t)total + 16383) & ~(size_t)16383;
        void* mem = mmap(nullptr, ecache_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        QE_CHECK(mem != MAP_FAILED, "cannot reserve %.2f GB for the expert cache", ecache_bytes_ / 1e9);
        ecache_mem_ = (uint8_t*)mem;
        QE_CHECK(files_.open(file_.shard_paths(), !o.page_cache), "cannot open %s for expert streaming", path.c_str());
        ecache_.reset(new ExpertCache(&files_, parts, ecache_mem_, caps, cslots, lcls, std::max(1, o.io_threads), CachePolicy::LRFU, 0.02));
        const uint64_t slot = caps.back();
        {
            std::string cl;
            for (size_t c = 0; c < caps.size(); ++c) cl += (c ? ", " : "") + std::to_string(cslots[c]) + " x " + std::to_string(caps[c] / 1000) + " KB";
            std::fprintf(stderr, "expert cache: %d slots per MoE layer in %zu size class(es): %s\n", spl, caps.size(), cl.c_str());
        }
        ecache_->piece_bytes = (uint64_t)std::max(0, o.io_piece_kb) << 10;
        ecache_->max_prefetch_queue = std::max(0, o.prefetch_queue);
        std::fprintf(stderr, "expert cache: %d slots, largest %.2f MB (%.2f GB), reads %s, %d threads, %s\n", nslots, slot / 1e6, total / 1e9,
                     o.page_cache ? "through the OS file cache" : "bypass the OS file cache (F_NOCACHE)", std::max(1, o.io_threads),
                     o.io_piece_kb > 0 ? (std::to_string(o.io_piece_kb) + " KB pieces").c_str() : "one read per tensor slice");
    }
    return true;
}

const std::vector<float>& CpuModel::vec(const GTensor* t) {
    auto it = vec_cache_.find(t);
    if (it != vec_cache_.end()) return it->second;
    std::vector<float> v((size_t)t->nelements());
    dequant_row(t->type, file_.tensor_data(*t), v.data(), t->nelements());
    return vec_cache_[t] = std::move(v);
}

void CpuModel::rmsnorm(const float* x, const GTensor* w, float* y, int n, bool plus_one) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float sc = 1.0f / std::sqrt((float)(ss / n) + cfg_.rms_eps);
    if (!w) { for (int i = 0; i < n; ++i) y[i] = x[i] * sc; return; }
    const std::vector<float>& wv = vec(w);
    const float add = plus_one ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) y[i] = x[i] * sc * (wv[(size_t)i % wv.size()] + add);
}

void CpuModel::matvec_ptr(uint32_t type, const uint8_t* base, uint64_t row_bytes, int64_t rows, int64_t cols,
                          const float* x, float* y) {
    pool_->parallel_for(rows, [&](int64_t b, int64_t e, int ti) {
        float* buf = scratch_[ti].data();
        for (int64_t r = b; r < e; ++r) {
            dequant_row(type, base + (uint64_t)r * row_bytes, buf, cols);
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int64_t i = 0;
            for (; i + 4 <= cols; i += 4) { s0 += buf[i] * x[i]; s1 += buf[i + 1] * x[i + 1]; s2 += buf[i + 2] * x[i + 2]; s3 += buf[i + 3] * x[i + 3]; }
            for (; i < cols; ++i) s0 += buf[i] * x[i];
            y[r] = (s0 + s1) + (s2 + s3);
        }
    });
}

void CpuModel::matvec(const GTensor* t, uint64_t byte_off, int64_t rows, const float* x, float* y) {
    matvec_ptr(t->type, file_.tensor_data(*t) + byte_off, qrow_bytes(t->type, t->ne[0]), rows, t->ne[0], x, y);
}

// ---------------------------------------------------------------- full attention
// q (optionally packed with an output gate), k, v projections; per-head RMS norm of q and k;
// rotary embedding on the first rope_dims of each head; causal softmax attention over the KV
// cache (8-bit per token-head with an absmax scale, or f32); output gate sigmoid; output proj.
void CpuModel::attn_full(int il, const float* a, int pos, float* out, int rope_pos) {
    const LayerDesc& L = lay(il);
    const int nh = cfg_.n_head, nkv = cfg_.n_head_kv, hd = cfg_.hd_k, hdv = cfg_.hd_v;
    const GTensor* wq = L.get("wq");
    std::vector<float> qf((size_t)wq->ne[1]), q((size_t)nh * hd), gate, k((size_t)nkv * hd), v((size_t)nkv * hdv);
    matvec(wq, 0, wq->ne[1], a, qf.data());
    if (cfg_.q_gate == ArchConfig::QG_PER_HEAD) {
        gate.resize((size_t)nh * hd);
        for (int h = 0; h < nh; ++h) {
            std::memcpy(&q[(size_t)h * hd], &qf[(size_t)h * 2 * hd], hd * 4);
            std::memcpy(&gate[(size_t)h * hd], &qf[(size_t)h * 2 * hd + hd], hd * 4);
        }
    } else if (cfg_.q_gate == ArchConfig::QG_SPLIT) {
        std::memcpy(q.data(), qf.data(), q.size() * 4);
        gate.assign(qf.begin() + (long)q.size(), qf.begin() + (long)(2 * q.size()));
    } else {
        q = qf;
    }
    matvec(L.get("wk"), 0, (int64_t)nkv * hd, a, k.data());
    matvec(L.get("wv"), 0, (int64_t)nkv * hdv, a, v.data());
    for (int h = 0; h < nh; ++h) rmsnorm(&q[(size_t)h * hd], L.get("q_norm"), &q[(size_t)h * hd], hd, cfg_.norm_plus_one);
    for (int h = 0; h < nkv; ++h) rmsnorm(&k[(size_t)h * hd], L.get("k_norm"), &k[(size_t)h * hd], hd, cfg_.norm_plus_one);
    const int rd = std::min(cfg_.rope_dims, hd);
    auto rope = [&](float* x) {
        for (int i = 0; i < rd / 2; ++i) {
            double th = (rope_pos >= 0 ? rope_pos : pos) * std::pow((double)cfg_.rope_base, -2.0 * i / rd);
            float c = (float)std::cos(th), s = (float)std::sin(th);
            int i0 = cfg_.rope_neox ? i : 2 * i, i1 = cfg_.rope_neox ? i + rd / 2 : 2 * i + 1;
            float x0 = x[i0], x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
        }
    };
    for (int h = 0; h < nh; ++h) rope(&q[(size_t)h * hd]);
    for (int h = 0; h < nkv; ++h) rope(&k[(size_t)h * hd]);
    // append to cache
    KVLayer& c = kv_[il];
    if (opt_.kv_q8) {
        auto put = [&](const float* src, int d, std::vector<int8_t>& dst, std::vector<float>& sc) {
            for (int h = 0; h < nkv; ++h) {
                const float* x = src + (size_t)h * d;
                float mx = 0;
                for (int i = 0; i < d; ++i) mx = std::max(mx, std::fabs(x[i]));
                float s = mx / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
                size_t at = ((size_t)pos * nkv + h) * d;
                if (dst.size() < at + d) dst.resize(at + d);
                if (sc.size() < (size_t)pos * nkv + h + 1) sc.resize((size_t)pos * nkv + h + 1);
                for (int i = 0; i < d; ++i) dst[at + i] = (int8_t)std::lrint(x[i] * inv);
                sc[(size_t)pos * nkv + h] = s;
            }
        };
        put(k.data(), hd, c.k8, c.ks);
        put(v.data(), hdv, c.v8, c.vs);
    } else {
        c.kf.resize((size_t)(pos + 1) * nkv * hd);
        c.vf.resize((size_t)(pos + 1) * nkv * hdv);
        std::memcpy(&c.kf[(size_t)pos * nkv * hd], k.data(), k.size() * 4);
        std::memcpy(&c.vf[(size_t)pos * nkv * hdv], v.data(), v.size() * 4);
    }
    std::vector<float> o((size_t)nh * hdv, 0.f);
    std::vector<int> keys;  // round 40: positions the sparse picker chose (empty: all)
    if (qsa_at(il)) qsa_pick(il, a, pos, keys);
    const int T = keys.empty() ? pos + 1 : (int)keys.size();
    const float scale = 1.0f / std::sqrt((float)hd);
    pool_->parallel_for(nh, [&](int64_t hb, int64_t he, int) {
        std::vector<float> sc((size_t)T);
        for (int64_t h = hb; h < he; ++h) {
            const int kh = (int)(h / (nh / nkv));
            const float* qh = &q[(size_t)h * hd];
            float mx = -1e30f;
            for (int j = 0; j < T; ++j) {
                const int t = keys.empty() ? j : keys[(size_t)j];
                float s = 0;
                if (opt_.kv_q8) {
                    const int8_t* kr = &c.k8[((size_t)t * nkv + kh) * hd];
                    for (int i = 0; i < hd; ++i) s += qh[i] * (float)kr[i];
                    s *= c.ks[(size_t)t * nkv + kh];
                } else {
                    const float* kr = &c.kf[((size_t)t * nkv + kh) * hd];
                    for (int i = 0; i < hd; ++i) s += qh[i] * kr[i];
                }
                sc[j] = s * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j < T; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
            float* oh = &o[(size_t)h * hdv];
            for (int j = 0; j < T; ++j) {
                const int t = keys.empty() ? j : keys[(size_t)j];
                float p = (float)(sc[j] / sum);
                if (opt_.kv_q8) {
                    const int8_t* vr = &c.v8[((size_t)t * nkv + kh) * hdv];
                    float pv = p * c.vs[(size_t)t * nkv + kh];
                    for (int i = 0; i < hdv; ++i) oh[i] += pv * (float)vr[i];
                } else {
                    const float* vr = &c.vf[((size_t)t * nkv + kh) * hdv];
                    for (int i = 0; i < hdv; ++i) oh[i] += p * vr[i];
                }
            }
        }
    });
    if (!gate.empty())
        for (size_t i = 0; i < o.size(); ++i) o[i] *= sigm(gate[i]);
    const GTensor* wo = L.get("wo");
    matvec(wo, 0, wo->ne[1], o.data(), out);
}

// ---------------------------------------------------------------- sparse attention picker (round 40)
// The model's QSA indexer, from its public description (NOTES.md): per attention layer, a raw key per
// token (k_proj); every bs tokens (attention.compress_ratios) the block's mean raw key, normed (k_norm)
// and rotated at the block's position, is one pooled key. The query (q_proj: idx_heads heads of
// idx_dim, q_norm per head, rotated at its position) scores each finished block as the sum over heads
// of relu(q_h . key_b). When there are more finished blocks than top_k / bs, attention reads only the
// best top_k / bs blocks (ties to the lower block) and the unfinished block's tokens; otherwise all.
bool CpuModel::qsa_at(int il) const {
    if (!opt_.qsa || il >= cfg_.n_layer || cfg_.idx_dim <= 0 || cfg_.idx_heads <= 0 || cfg_.idx_dim % 4 || cfg_.idx_heads > 8 ||
        cfg_.idx_dim > 256 || qsa_keep() <= 0)
        return false;
    const LayerDesc& L = lay(il);
    return L.kind == LayerKind::FULL_ATTN && L.has("idx_q") && L.has("idx_k") && L.has("idx_q_norm") && L.has("idx_k_norm") &&
           qsa_bs(il) > 0;
}
int CpuModel::qsa_bs(int il) const {
    return il < (int)cfg_.compress.size() && cfg_.compress[(size_t)il] > 0 ? cfg_.compress[(size_t)il] : 4;
}
int CpuModel::qsa_rd() const { return std::max(0, std::min(cfg_.rope_dims, cfg_.idx_dim / 2) / 2 * 2); }

void CpuModel::qsa_rope(float* x, int p) {
    const int rd = qsa_rd(), h = rd / 2, off = qsa_roff();
    const bool neox = qsa_neox();
    for (int i = 0; i < h; ++i) {
        const double th = p * std::pow((double)cfg_.rope_base, -2.0 * i / rd);
        const float c = (float)std::cos(th), s = (float)std::sin(th);
        const int i0 = off + (neox ? i : 2 * i), i1 = off + (neox ? i + h : 2 * i + 1);
        const float x0 = x[i0], x1 = x[i1];
        x[i0] = x0 * c - x1 * s;
        x[i1] = x0 * s + x1 * c;
    }
}

void CpuModel::qsa_pick(int il, const float* a, int pos, std::vector<int>& keys) {
    const LayerDesc& L = lay(il);
    const int nhi = cfg_.idx_heads, dim = cfg_.idx_dim, bs = qsa_bs(il);
    KVLayer& c = kv_[il];
    if (c.iring.size() != (size_t)bs * dim) c.iring.assign((size_t)bs * dim, 0.f);
    std::vector<float> ik((size_t)dim);
    matvec(L.get("idx_k"), 0, dim, a, ik.data());
    std::memcpy(&c.iring[(size_t)(pos % bs) * dim], ik.data(), (size_t)dim * 4);
    if ((pos + 1) % bs == 0) {  // block pos / bs is finished: pool it
        const int b = pos / bs;
        std::vector<float> x((size_t)dim);
        for (int d = 0; d < dim; ++d) {
            float s = 0;
            for (int j = 0; j < bs; ++j) s += c.iring[(size_t)j * dim + d];
            x[(size_t)d] = s / (float)bs;
        }
        double mu = 0, ss = 0;
        if (opt_.qsa_var & 1) {
            for (float v : x) mu += v;
            mu /= dim;
        }
        for (float v : x) ss += ((double)v - mu) * ((double)v - mu);
        const float sc = 1.0f / std::sqrt((float)(ss / dim) + cfg_.rms_eps);
        const std::vector<float>& w = vec(L.get("idx_k_norm"));
        const float add = qsa_plus_one(L.get("idx_k_norm")) ? 1.0f : 0.0f;
        for (int d = 0; d < dim; ++d) x[(size_t)d] = (float)(x[(size_t)d] - mu) * sc * (w[(size_t)d % w.size()] + add);
        qsa_rope(x.data(), b * bs + ((opt_.qsa_var & 8) ? bs - 1 : 0));
        if (c.ipool.size() < (size_t)(b + 1) * dim) c.ipool.resize((size_t)(b + 1) * dim);
        std::memcpy(&c.ipool[(size_t)b * dim], x.data(), (size_t)dim * 4);
    }
    const int npool = (pos + 1) / bs, keep = qsa_keep() / bs;
    if (npool <= keep) return;  // everything fits: dense
    std::vector<float> iq((size_t)nhi * dim);
    matvec(L.get("idx_q"), 0, nhi * dim, a, iq.data());
    const bool po = qsa_plus_one(L.get("idx_q_norm"));
    for (int h = 0; h < nhi; ++h) {
        rmsnorm(&iq[(size_t)h * dim], L.get("idx_q_norm"), &iq[(size_t)h * dim], dim, po);
        qsa_rope(&iq[(size_t)h * dim], pos);
    }
    std::vector<float> sc((size_t)npool);
    for (int b = 0; b < npool; ++b) {
        float tot = 0;
        for (int h = 0; h < nhi; ++h) {
            float s = 0;  // in groups of 4, as the device kernel adds
            const float* x = &iq[(size_t)h * dim];
            const float* k = &c.ipool[(size_t)b * dim];
            for (int d = 0; d < dim; d += 4) s += x[d] * k[d] + x[d + 1] * k[d + 1] + x[d + 2] * k[d + 2] + x[d + 3] * k[d + 3];
            tot += std::max(s, 0.0f);
        }
        sc[(size_t)b] = tot;
    }
    std::vector<int> idx((size_t)npool);
    for (int b = 0; b < npool; ++b) idx[(size_t)b] = b;
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return sc[(size_t)x] > sc[(size_t)y]; });
    idx.resize((size_t)keep);
    std::sort(idx.begin(), idx.end());
    keys.clear();
    keys.reserve((size_t)keep * bs + bs);
    for (int b : idx) for (int j = 0; j < bs; ++j) keys.push_back(b * bs + j);
    for (int t = npool * bs; t <= pos; ++t) keys.push_back(t);
}

// ---------------------------------------------------------------- gated delta net
// Projections give conv channels [q | k | v] (nk*dk, nk*dk, nv*dv), the output gate z (nv*dv),
// and per v-head beta/alpha. Causal depthwise conv (kernel ssm_conv) + SiLU over the channels;
// q, k L2-normalized per k head, q scaled by 1/sqrt(dk). Per v head h with k head kh:
//   g = A * softplus(alpha + dt_bias), beta = sigmoid(beta_raw)
//   S = exp(g) * S;  delta = beta * (v - S^T k);  S += k delta^T;  o = S^T q
// then o = RMSNorm(o) * w_norm * SiLU(z) per head, and the output projection.
void CpuModel::delta_net(int il, const float* a, float* out) {
    const LayerDesc& L = lay(il);
    const int nk = cfg_.ssm_nk, nv = cfg_.ssm_nv, dk = cfg_.ssm_dk, dv = cfg_.ssm_dv, K = cfg_.ssm_conv;
    const int ratio = nv / nk;
    const int qk_dim = nk * dk, v_dim = nv * dv, conv_dim = 2 * qk_dim + v_dim;
    std::vector<float> x((size_t)conv_dim), z((size_t)v_dim), b((size_t)nv), al((size_t)nv);
    if (const GTensor* w = L.get("ssm_qkvz_flat")) {
        // [q | k | v] (flat, as attn_qkv) then z
        std::vector<float> t((size_t)w->ne[1]);
        matvec(w, 0, w->ne[1], a, t.data());
        std::memcpy(x.data(), t.data(), (size_t)conv_dim * 4);
        std::memcpy(z.data(), t.data() + conv_dim, (size_t)v_dim * 4);
    } else if (const GTensor* w = L.get("ssm_qkvz")) {
        // combined projection, grouped per k head: [q dk | k dk | v ratio*dv | z ratio*dv]
        std::vector<float> t((size_t)w->ne[1]);
        matvec(w, 0, w->ne[1], a, t.data());
        const int grp = 2 * dk + 2 * ratio * dv;
        for (int g = 0; g < nk; ++g) {
            const float* s = &t[(size_t)g * grp];
            std::memcpy(&x[(size_t)g * dk], s, dk * 4);
            std::memcpy(&x[(size_t)qk_dim + g * dk], s + dk, dk * 4);
            std::memcpy(&x[(size_t)2 * qk_dim + (size_t)g * ratio * dv], s + 2 * dk, (size_t)ratio * dv * 4);
            std::memcpy(&z[(size_t)g * ratio * dv], s + 2 * dk + ratio * dv, (size_t)ratio * dv * 4);
        }
    } else {
        const GTensor* wqkv = L.get("ssm_qkv");
        std::vector<float> t((size_t)conv_dim);
        matvec(wqkv, 0, conv_dim, a, t.data());
        if (cfg_.qkv_grouped) {
            const int grp = 2 * dk + ratio * dv;
            for (int g = 0; g < nk; ++g) {
                const float* s = &t[(size_t)g * grp];
                std::memcpy(&x[(size_t)g * dk], s, dk * 4);
                std::memcpy(&x[(size_t)qk_dim + g * dk], s + dk, dk * 4);
                std::memcpy(&x[(size_t)2 * qk_dim + (size_t)g * ratio * dv], s + 2 * dk, (size_t)ratio * dv * 4);
            }
        } else {
            x = t;
        }
        matvec(L.get("ssm_z"), 0, v_dim, a, z.data());
    }
    if (const GTensor* w = L.get("ssm_ba")) {
        std::vector<float> t((size_t)2 * nv);
        matvec(w, 0, 2 * nv, a, t.data());
        if (cfg_.ba_grouped) {
            for (int g = 0; g < nk; ++g)
                for (int r = 0; r < ratio; ++r) {
                    b[(size_t)g * ratio + r] = t[(size_t)g * 2 * ratio + r];
                    al[(size_t)g * ratio + r] = t[(size_t)g * 2 * ratio + ratio + r];
                }
        } else {
            std::memcpy(b.data(), t.data(), nv * 4);
            std::memcpy(al.data(), t.data() + nv, nv * 4);
        }
    } else {
        matvec(L.get("ssm_beta"), 0, nv, a, b.data());
        matvec(L.get("ssm_alpha"), 0, nv, a, al.data());
    }
    // causal conv over the channels, state holds the previous K-1 inputs
    DeltaState& st = ds_[il];
    const std::vector<float>& cw = vec(L.get("ssm_conv"));
    const std::vector<float>* cb = L.has("ssm_conv_b") ? &vec(L.get("ssm_conv_b")) : nullptr;
    std::vector<float> y((size_t)conv_dim);
    for (int ch = 0; ch < conv_dim; ++ch) {
        float s = cb ? (*cb)[ch] : 0.f;
        for (int j = 0; j < K - 1; ++j) s += cw[(size_t)ch * K + j] * st.conv[(size_t)j * conv_dim + ch];
        s += cw[(size_t)ch * K + K - 1] * x[ch];
        y[ch] = silu(s);
    }
    if (K > 1) {
        std::memmove(st.conv.data(), st.conv.data() + conv_dim, (size_t)(K - 2) * conv_dim * 4);
        std::memcpy(st.conv.data() + (size_t)(K - 2) * conv_dim, x.data(), (size_t)conv_dim * 4);
    }
    float* q = y.data();
    float* k = y.data() + qk_dim;
    float* v = y.data() + 2 * qk_dim;
    for (int g = 0; g < nk; ++g) {
        if (cfg_.dn_l2)
            for (float* p : {q + (size_t)g * dk, k + (size_t)g * dk}) {
                double ss = 0;
                for (int i = 0; i < dk; ++i) ss += (double)p[i] * p[i];
                float inv = 1.0f / std::sqrt((float)ss + 1e-6f);
                for (int i = 0; i < dk; ++i) p[i] *= inv;
            }
        const float qs = cfg_.dn_qscale ? 1.0f / std::sqrt((float)dk) : 1.0f;
        for (int i = 0; i < dk; ++i) q[(size_t)g * dk + i] *= qs;
    }
    const std::vector<float>& A = vec(L.get("ssm_a"));
    const std::vector<float>& dt = vec(L.get("ssm_dt"));
    std::vector<float> o((size_t)v_dim);
    pool_->parallel_for(nv, [&](int64_t hb, int64_t he, int) {
        std::vector<float> kv((size_t)dv);
        for (int64_t h = hb; h < he; ++h) {
            const int kh = cfg_.vhead_interleave ? (int)(h / ratio) : (int)(h % nk);
            const float Ah = cfg_.ssm_a_is_log ? -std::exp(A[h]) : A[h];
            const float g = Ah * softplus(al[h] + dt[h]);
            const float eg = std::exp(g), beta = (cfg_.dn_beta2 ? 2.0f : 1.0f) * sigm(b[h]);
            float* S = &st.S[(size_t)h * dk * dv];
            const float* kk = k + (size_t)kh * dk;
            const float* qq = q + (size_t)kh * dk;
            const float* vv = v + (size_t)h * dv;
            std::fill(kv.begin(), kv.end(), 0.f);
            for (int i = 0; i < dk; ++i) {
                float* row = S + (size_t)i * dv;
                for (int j = 0; j < dv; ++j) { row[j] *= eg; kv[j] += row[j] * kk[i]; }
            }
            for (int j = 0; j < dv; ++j) kv[j] = beta * (vv[j] - kv[j]);  // delta
            float* oh = &o[(size_t)h * dv];
            std::fill(oh, oh + dv, 0.f);
            for (int i = 0; i < dk; ++i) {
                float* row = S + (size_t)i * dv;
                for (int j = 0; j < dv; ++j) { row[j] += kk[i] * kv[j]; oh[j] += row[j] * qq[i]; }
            }
        }
    });
    for (int h = 0; h < nv; ++h) {
        float* oh = &o[(size_t)h * dv];
        rmsnorm(oh, L.get("ssm_norm"), oh, dv, false);
        if (cfg_.dn_gate_sigmoid) for (int j = 0; j < dv; ++j) oh[j] *= sigm(z[(size_t)h * dv + j]);
        else for (int j = 0; j < dv; ++j) oh[j] *= silu(z[(size_t)h * dv + j]);
    }
    const GTensor* wo = L.get("ssm_out");
    matvec(wo, 0, wo->ne[1], o.data(), out);
}

// ---------------------------------------------------------------- feed-forward / MoE
// Router: softmax over all experts, top-k (ties to the lower index), renormalized. Each expert
// is SwiGLU: down(SiLU(gate x) * up x). Shared expert scaled by sigmoid(w . x).
void CpuModel::ffn(int il, const float* bx, float* out, const float* next_in) {
    const LayerDesc& L = lay(il);
    const bool main = il < cfg_.n_layer;  // the MTP block reads its experts from the file
    const int d = cfg_.n_embd;
    std::fill(out, out + d, 0.f);
    auto swiglu = [&](uint32_t tg, const uint8_t* g, const uint8_t* u, const uint8_t* gu, uint32_t td, const uint8_t* dn,
                      int ff, float w, uint64_t rb_in, uint64_t rb_dn) {
        std::vector<float> hg((size_t)ff), hu((size_t)ff), y((size_t)d);
        if (gu) {
            std::vector<float> t((size_t)2 * ff);
            matvec_ptr(tg, gu, rb_in, 2 * ff, d, bx, t.data());
            std::memcpy(hg.data(), t.data(), ff * 4);
            std::memcpy(hu.data(), t.data() + ff, ff * 4);
        } else {
            matvec_ptr(tg, g, rb_in, ff, d, bx, hg.data());
            matvec_ptr(tg, u, rb_in, ff, d, bx, hu.data());
        }
        for (int i = 0; i < ff; ++i) hg[i] = silu(hg[i]) * hu[i];
        matvec_ptr(td, dn, rb_dn, d, ff, hg.data(), y.data());
        for (int i = 0; i < d; ++i) out[i] += w * y[i];
    };
    if (L.moe()) {
        const int E = cfg_.n_expert, topk = cfg_.n_expert_used;
        std::vector<float> r((size_t)E);
        matvec(L.get("router"), 0, E, bx, r.data());
        std::vector<int> idx((size_t)E);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<float> p((size_t)E);
        if (cfg_.router == "sigmoid_norm") {
            for (int e = 0; e < E; ++e) p[e] = sigm(r[e]);
        } else {
            float mx = *std::max_element(r.begin(), r.end());
            double s = 0;
            for (int e = 0; e < E; ++e) { p[e] = std::exp(r[e] - mx); s += p[e]; }
            for (int e = 0; e < E; ++e) p[e] = (float)(p[e] / s);
        }
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int x, int y) { return p[x] > p[y] || (p[x] == p[y] && x < y); });
        double ws = 0;
        for (int j = 0; j < topk; ++j) ws += p[idx[j]];
        const bool renorm = cfg_.router != "softmax";
        if (trace_routing && main) {
            routing_trace.emplace_back(idx.begin(), idx.begin() + topk);
            // how well did the previous MoE layer's guess (its input through this router) match?
            if (pred_layer_ == il) {
                for (int j = 0; j < topk; ++j)
                    for (size_t g = 0; g < pred_ids_.size(); ++g)
                        if (pred_ids_[g] == idx[j]) { stats.pred_hit_k += g < (size_t)topk; stats.pred_hit_k12 += g < (size_t)topk + 4; }
                stats.pred_total += topk;
            }
            pred_layer_ = -1;
        }
        // prefetch: guess the next MoE layer's experts by applying its router to this input
        if (main && next_in && ((ecache_ && opt_.prefetch) || trace_routing)) {
            for (int nl = il + 1; nl < cfg_.n_layer; ++nl) {
                const LayerDesc& N = cfg_.layers[nl];
                if (!N.moe()) continue;
                std::vector<float> rn((size_t)E);
                matvec(N.get("router"), 0, E, next_in, rn.data());
                std::vector<int> ni((size_t)E);
                std::iota(ni.begin(), ni.end(), 0);
                const int keep = std::min(E, topk + 4);
                std::partial_sort(ni.begin(), ni.begin() + keep, ni.end(), [&](int x, int y) { return rn[x] > rn[y]; });
                if (ecache_ && opt_.prefetch)
                    for (int j = 0; j < topk; ++j) ecache_->prefetch(nl, ni[j]);
                if (trace_routing) { pred_layer_ = nl; pred_ids_.assign(ni.begin(), ni.begin() + keep); }
                break;
            }
        }
        const GTensor* tg = L.get("exp_gate");
        const GTensor* tu = L.get("exp_up");
        const GTensor* tgu = L.get("exp_gate_up");
        const GTensor* td = L.get("exp_down");
        const GTensor* tin = tgu ? tgu : tg;
        const int ff = (int)(tgu ? tgu->ne[1] / 2 : tg->ne[1]);
        const uint64_t rb_in = qrow_bytes(tin->type, tin->ne[0]), rb_dn = qrow_bytes(td->type, td->ne[0]);
        for (int j = 0; j < topk; ++j) {
            const int e = idx[j];
            const float w = renorm ? (float)(p[e] / ws) : p[e];
            if (ecache_ && main) {
                bool hit = false;
                const uint8_t* s = ecache_->acquire(il, e, &hit);
                (hit ? stats.expert_hits : stats.expert_misses)++;
                const auto& po = ecache_->part_offsets(il);
                if (tgu) swiglu(tin->type, nullptr, nullptr, s + po[0], td->type, s + po[1], ff, w, rb_in, rb_dn);
                else swiglu(tin->type, s + po[0], s + po[1], nullptr, td->type, s + po[2], ff, w, rb_in, rb_dn);
                ecache_->release(il, e);
            } else {
                auto sl = [&](const GTensor* t) { return file_.tensor_data(*t) + (uint64_t)e * (t->nbytes / E); };
                if (tgu) swiglu(tin->type, nullptr, nullptr, sl(tgu), td->type, sl(td), ff, w, rb_in, rb_dn);
                else swiglu(tin->type, sl(tg), sl(tu), nullptr, td->type, sl(td), ff, w, rb_in, rb_dn);
            }
        }
        if (ecache_ && main) ecache_->step();
        if (const GTensor* sg = L.get("sh_gate")) {
            const GTensor* su = L.get("sh_up");
            const GTensor* sd = L.get("sh_down");
            float w = 1.0f;
            if (const GTensor* gi = L.get("sh_gate_inp")) {
                const std::vector<float>& gv = vec(gi);
                float s = 0;
                for (int i = 0; i < d; ++i) s += gv[i] * bx[i];
                w = sigm(s);
            }
            swiglu(sg->type, file_.tensor_data(*sg), file_.tensor_data(*su), nullptr, sd->type, file_.tensor_data(*sd),
                   (int)sg->ne[1], w, qrow_bytes(sg->type, sg->ne[0]), qrow_bytes(sd->type, sd->ne[0]));
        }
    } else if (const GTensor* g = L.get("ffn_gate")) {
        const GTensor* u = L.get("ffn_up");
        const GTensor* dn = L.get("ffn_down");
        swiglu(g->type, file_.tensor_data(*g), file_.tensor_data(*u), nullptr, dn->type, file_.tensor_data(*dn), (int)g->ne[1],
               1.0f, qrow_bytes(g->type, g->ne[0]), qrow_bytes(dn->type, dn->ne[0]));
    }
}

// ---------------------------------------------------------------- one token through the model
// per-layer embeddings, gemma3n-style (assumption): inputs_l = (norm_l(P x0 / sqrt(d)) + E[tok]_l * sqrt(p)) / sqrt(2)
bool CpuModel::ple_on() const { return cfg_.ple_dim > 0 && cfg_.ple_mode != "off" && cfg_.gt("ple_embd"); }

void CpuModel::ple_begin(int32_t tok, const float* x) {
    const int d = cfg_.n_embd, pd = cfg_.ple_dim, nl = cfg_.n_layer;
    ple_inputs_.assign((size_t)nl * pd, 0.f);
    const GTensor* pe = cfg_.gt("ple_embd");
    std::vector<float> e((size_t)nl * pd), pr((size_t)nl * pd);
    dequant_row(pe->type, file_.tensor_data(*pe) + (uint64_t)tok * qrow_bytes(pe->type, pe->ne[0]), e.data(), (int64_t)nl * pd);
    if (const GTensor* pm = cfg_.gt("ple_model_proj")) matvec(pm, 0, (int64_t)nl * pd, x, pr.data());
    const float s1 = 1.0f / std::sqrt((float)d), s2 = std::sqrt((float)pd), s3 = 1.0f / std::sqrt(2.0f);
    for (int l = 0; l < nl; ++l) {
        float* p = &pr[(size_t)l * pd];
        for (int i = 0; i < pd; ++i) p[i] *= s1;
        rmsnorm(p, cfg_.gt("ple_proj_norm"), p, pd, cfg_.norm_plus_one);
        for (int i = 0; i < pd; ++i) ple_inputs_[(size_t)l * pd + i] = (p[i] + e[(size_t)l * pd + i] * s2) * s3;
    }
}

// adds layer il's per-layer embedding contribution to every residual row (rows x d)
void CpuModel::ple_apply(int il, float* res, int rows) {
    const LayerDesc& L = cfg_.layers[il];
    if (!L.has("ple_gate") || !L.has("ple_proj")) return;
    const int d = cfg_.n_embd, pd = cfg_.ple_dim;
    std::vector<float> g((size_t)pd), p((size_t)d);
    matvec(L.get("ple_gate"), 0, pd, res, g.data());
    for (int i = 0; i < pd; ++i) g[i] = gelu_tanh(g[i]) * ple_inputs_[(size_t)il * pd + i];
    matvec(L.get("ple_proj"), 0, d, g.data(), p.data());
    rmsnorm(p.data(), L.get("ple_post_norm"), p.data(), d, cfg_.norm_plus_one);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < d; ++i) res[(size_t)r * d + i] += p[i];
}

// Hyper-connection sublayer wrapper (assumed form, after the Hyper-Connections paper).
// static: (n+1) x (n+1) row-major, row 0 = [unused, beta_1..n], row 1+i = [alpha_m_i, alpha_r_i,1..n]
// dyn (optional): d -> n+2 rows; per residual row i, from RMSNorm(H_i):
//   [alpha_m_i, alpha_r_i,*] += s0 * tanh(W[0..n] h), beta_i += s1 * tanh(W[n+1] h)
// sublayer input = sum_i alpha_m_i H_i; after it: H'_i = sum_j alpha_r_j,i H_j + beta_i * out
bool CpuModel::zero_centred(const GTensor* w) {
    if (cfg_.hc_npo == "yes") return true;
    if (cfg_.hc_npo == "no") return false;
    auto it = zc_cache_.find(w);
    if (it != zc_cache_.end()) return it->second;
    const std::vector<float>& v = vec(w);
    double s = 0;
    for (float x : v) s += x;
    const bool r = std::fabs(v.empty() ? 1.0 : s / v.size()) < 0.25;
    return zc_cache_[w] = r;
}

// Gated residual read (qwen4exp). Shapes: norm n*d, down n*d -> rank (+ n write logits), up rank -> n*d.
//   xn_i = RMSNorm(H_i) * w_i;  u = concat(xn) / n;  [r | s] = down u
//   g = sigmoid(up silu(r));  in = (1/n) sum_i g_i * xn_i;  write gate_i = 2 sigmoid(s_i)
void CpuModel::gr_read(const GTensor* nw, const GTensor* down, const GTensor* up, const std::vector<float>& H, float* in,
                       float* wgate) {
    const int n = cfg_.hc_n, d = cfg_.n_embd, nd = n * d;
    const int R = (int)up->ne[0], rows = (int)down->ne[1];
    std::vector<float> xn((size_t)nd), u((size_t)nd), dw((size_t)rows), r((size_t)R), g((size_t)nd);
    const std::vector<float>& w = vec(nw);
    const float add = zero_centred(nw) ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        const float* h = &H[(size_t)i * d];
        double ss = 0;
        for (int k = 0; k < d; ++k) ss += (double)h[k] * h[k];
        const float sc = 1.0f / std::sqrt((float)(ss / d) + cfg_.rms_eps);
        for (int k = 0; k < d; ++k) xn[(size_t)i * d + k] = h[k] * sc * (w[(size_t)i * d + k] + add);
    }
    const float inv = 1.0f / (float)n;
    const float dinv = cfg_.hc_div ? inv : 1.0f;
    const float rinv = (wgate ? cfg_.gr_sum : cfg_.out_sum) ? 1.0f : inv;  // wgate == nullptr: the output mixer
    for (int k = 0; k < nd; ++k) u[k] = xn[k] * dinv;
    matvec(down, 0, rows, u.data(), dw.data());
    const bool has_w = rows >= R + n;
    const int roff = (has_w && !cfg_.hc_read_first) ? n : 0, woff = cfg_.hc_read_first ? R : 0;
    for (int j = 0; j < R; ++j) r[j] = silu(dw[(size_t)roff + j]);
    matvec(up, 0, nd, r.data(), g.data());
    for (int k = 0; k < d; ++k) {
        float acc = 0;
        for (int i = 0; i < n; ++i) acc += sigm(g[(size_t)i * d + k]) * xn[(size_t)i * d + k];
        in[k] = acc * rinv;
    }
    if (wgate) for (int i = 0; i < n; ++i) wgate[i] = has_w ? 2.0f * sigm(dw[(size_t)woff + i]) : 1.0f;
}

void CpuModel::hc_pre(const LayerDesc& L, const char* pre, const std::vector<float>& H, HcCoef& co, float* in) {
    const int n = cfg_.hc_n, d = cfg_.n_embd;
    std::string ps(pre);
    if (cfg_.gr()) {
        co.gr = true;
        co.wb.assign((size_t)n, 0.f);
        gr_read(L.get((ps + "_norm").c_str()), L.get((ps + "_down").c_str()), L.get((ps + "_up").c_str()), H, in, co.wb.data());
        return;
    }
    const std::vector<float>& S = vec(L.get((ps + "_static").c_str()));
    const int m = n + 1;
    co.wa.assign((size_t)n, 0.f);
    co.wr.assign((size_t)n * n, 0.f);
    co.wb.assign((size_t)n, 0.f);
    for (int i = 0; i < n; ++i) {
        co.wb[i] = S[1 + i];
        co.wa[i] = S[(size_t)(1 + i) * m];
        for (int j = 0; j < n; ++j) co.wr[(size_t)i * n + j] = S[(size_t)(1 + i) * m + 1 + j];
    }
    if (cfg_.hc_mode == "dynamic_tanh" && L.has((ps + "_dyn").c_str())) {
        const GTensor* W = L.get((ps + "_dyn").c_str());
        const std::vector<float>& sc = vec(L.get((ps + "_scale").c_str()));
        std::vector<float> hn((size_t)d), dyn((size_t)(n + 2));
        for (int i = 0; i < n; ++i) {
            rmsnorm(&H[(size_t)i * d], L.get((ps + "_norm").c_str()), hn.data(), d, false);
            matvec(W, 0, n + 2, hn.data(), dyn.data());
            co.wa[i] += sc[0] * std::tanh(dyn[0]);
            for (int j = 0; j < n; ++j) co.wr[(size_t)i * n + j] += sc[0] * std::tanh(dyn[1 + j]);
            co.wb[i] += sc[1] * std::tanh(dyn[n + 1]);
        }
    }
    std::fill(in, in + d, 0.f);
    for (int i = 0; i < n; ++i)
        for (int k2 = 0; k2 < d; ++k2) in[k2] += co.wa[i] * H[(size_t)i * d + k2];
}

void CpuModel::hc_post(std::vector<float>& H, const HcCoef& co, const float* out) {
    const int n = cfg_.hc_n, d = cfg_.n_embd;
    if (co.gr) {  // streams kept; each gets its own scaled copy of the sublayer output
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < d; ++k) H[(size_t)i * d + k] += co.wb[i] * out[k];
        return;
    }
    std::vector<float> nh((size_t)n * d, 0.f);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            float w = co.wr[(size_t)j * n + i];
            if (w == 0) continue;
            for (int k2 = 0; k2 < d; ++k2) nh[(size_t)i * d + k2] += w * H[(size_t)j * d + k2];
        }
    for (int i = 0; i < n; ++i)
        for (int k2 = 0; k2 < d; ++k2) nh[(size_t)i * d + k2] += co.wb[i] * out[k2];
    H.swap(nh);
}

bool CpuModel::engram_at(int il) const {
    if (!cfg_.engram()) return false;
    for (int l : cfg_.ple_layers) if (l == il) return true;
    return false;
}

// N-gram memory (qwen4exp "ple"; idea: Engram, conditional memory via scalable lookup). For each
// order o = 2..N and head h: hash the last o token ids with the per-position multipliers, take it
// modulo the head's table size, add the head offset, read that 128-wide row of the shared table.
// e = rows of all heads; k = W_K e (one key per stream), v = W_V e (shared);
// alpha_m = sigmoid(signed_sqrt(<RMSNorm(H_m), RMSNorm(k_m)> / sqrt(d))); u_m = alpha_m v;
// c_m = RMSNorm(u_m); y_m = causal depthwise conv (kernel K, dilation) over c_m; H_m += silu(y_m) + u_m.
void CpuModel::engram(int il, int pos, int32_t tok, std::vector<float>& H) {
    const LayerDesc& L = cfg_.layers[il];
    const int n = cfg_.hc_n, d = cfg_.n_embd;
    std::vector<float> e((size_t)engram_dim()), k((size_t)n * d), v((size_t)d);
    engram_gather(pos, tok, e.data());
    matvec(L.get("eg_key"), 0, (int64_t)n * d, e.data(), k.data());
    matvec(L.get("eg_value"), 0, d, e.data(), v.data());
    engram_apply(il, pos, k.data(), v.data(), H.data());
}

int CpuModel::engram_dim() const { return (cfg_.ple_ngram - 1) * cfg_.ple_heads * cfg_.ple_dim; }

// table rows of the hashed n-grams ending at pos (records tok in the history); e: engram_dim() floats
void CpuModel::engram_gather(int pos, int32_t tok, float* eo) {
    if ((int)eg_hist_.size() <= pos) eg_hist_.resize((size_t)pos + 1, 0);
    eg_hist_[(size_t)pos] = tok;
    // round 34: one token's rows are a few random SSD reads; issue them together on the pool
    const int pd = cfg_.ple_dim, nh = (cfg_.ple_ngram - 1) * cfg_.ple_heads;
    if (!pool_ || nh < 2 || nh > 64) { engram_rows(pos, eo); return; }
    const GTensor* pe = cfg_.gt("ple_embd");
    const uint64_t rb = qrow_bytes(pe->type, pd);
    int64_t rows[64];
    engram_row_ids(pos, rows);
    std::atomic<bool> bad{false};
    pool_->parallel_for(nh, [&](int64_t b, int64_t e, int) {
        std::vector<uint8_t> raw(rb);
        for (int64_t hh = b; hh < e; ++hh) {
            float* dst = eo + (size_t)hh * pd;
            if (rows[hh] < 0) { std::fill(dst, dst + pd, 0.f); continue; }
            if (!file_.read_at(*pe, (uint64_t)rows[hh] * rb, raw.data(), rb)) { bad = true; continue; }
            dequant_row(pe->type, raw.data(), dst, pd);
        }
    });
    QE_CHECK(!bad, "n-gram table read failed");
}

void CpuModel::engram_gather_many(int pos0, const int32_t* toks, int n, float* out) {
    if (n <= 0) return;
    if (engram_prefetch_take(pos0, n, out)) return;
    const double t0 = now_sec();
    if ((int)eg_hist_.size() < pos0 + n) eg_hist_.resize((size_t)(pos0 + n), 0);
    for (int t = 0; t < n; ++t) eg_hist_[(size_t)(pos0 + t)] = toks[t];
    const size_t E = (size_t)engram_dim();
    auto body = [&](int64_t b, int64_t e, int) { for (int64_t t = b; t < e; ++t) engram_rows(pos0 + (int)t, out + (size_t)t * E); };
    if (pool_ && n >= 8) pool_->parallel_for(n, body);
    else body(0, n, 0);
    host_eg_s += now_sec() - t0;
}

void CpuModel::engram_row_ids(int pos, int64_t* rows) const {
    const int N = cfg_.ple_ngram, hp = cfg_.ple_heads;
    // Token `shift` steps back; crossing the start of the sequence, or (eg_eos reset) passing a
    // ple.eos_token_id token, gives the pad id (Megatron-Bridge docs: "Token shift steps back, or
    // eos_token_id when that crosses a segment start").
    const int64_t eos = cfg_.ple_eos;
    auto back = [&](int shift) -> int64_t {
        for (int j = 1; j <= shift; ++j) {
            const int p = pos - j;
            if (p < 0) return cfg_.ple_pad;
            if (cfg_.eg_reset_eos && eos >= 0 && (int64_t)eg_hist_[(size_t)p] == eos) return eos;
        }
        return (int64_t)eg_hist_[(size_t)(pos - shift)];
    };
    auto tok_at = [&](int p) -> int64_t { return back(pos - p); };
    for (int o = 2; o <= N; ++o) {
        if (pos - (o - 1) < 0 && cfg_.ple_pad < 0) {  // incomplete n-gram, no pad id: zero rows
            for (int h = 0; h < hp; ++h) rows[(o - 2) * hp + h] = -1;
            continue;
        }
        uint64_t mix = 0;
        for (int j = 0; j < o; ++j) {
            // j-th token of the n-gram: newest first (xor_cur_first / add) or oldest first
            const int64_t t = cfg_.eg_hash == 1 ? tok_at(pos - (o - 1) + j) : tok_at(pos - j);
            const uint64_t prod = (uint64_t)t * (uint64_t)cfg_.ple_mult[(size_t)j];
            mix = j == 0 ? prod : cfg_.eg_hash == 2 ? mix + prod : (mix ^ prod);
        }
        for (int h = 0; h < hp; ++h) {
            const int hh = (o - 2) * hp + h;
            // signed int64 arithmetic with a positive remainder (NeMo AutoModel docs: "signed int64
            // overflow, positive remainders"); identical to unsigned for xor, differs for add on overflow
            const int64_t pm = (int64_t)cfg_.ple_vocab[(size_t)hh];
            int64_t rem = (int64_t)mix % pm;
            if (rem < 0) rem += pm;
            rows[hh] = cfg_.ple_off[(size_t)hh] + rem;
        }
    }
}

void CpuModel::engram_rows(int pos, float* eo) {
    const int pd = cfg_.ple_dim, nh = (cfg_.ple_ngram - 1) * cfg_.ple_heads;
    const GTensor* pe = cfg_.gt("ple_embd");
    const uint64_t rb = qrow_bytes(pe->type, pd);
    int64_t rows[64];
    QE_CHECK(nh <= 64, "too many n-gram heads");
    engram_row_ids(pos, rows);
    std::vector<uint8_t> raw(rb);
    for (int hh = 0; hh < nh; ++hh) {
        float* e = eo + (size_t)hh * pd;
        if (rows[hh] < 0) { std::fill(e, e + pd, 0.f); continue; }
        QE_CHECK(file_.read_at(*pe, (uint64_t)rows[hh] * rb, raw.data(), rb), "n-gram table read failed");
        dequant_row(pe->type, raw.data(), e, pd);
    }
}

void CpuModel::engram_prefetch_start(int pos0, const int32_t* toks, int n, int span) {
    engram_prefetch_end();
    if (eg_readers_ <= 0 || n <= 0 || !cfg_.engram() || !ple_on()) return;
    const GTensor* pe = cfg_.gt("ple_embd");
    if (!pe) return;
    if ((int)eg_hist_.size() < pos0 + n) eg_hist_.resize((size_t)(pos0 + n), 0);
    for (int t = 0; t < n; ++t) eg_hist_[(size_t)(pos0 + t)] = toks[t];
    EgPrefetch* P = new EgPrefetch();
    P->pos0 = pos0; P->n = n; P->span = std::max(1, span);
    P->nh = (cfg_.ple_ngram - 1) * cfg_.ple_heads;
    P->rb = qrow_bytes(pe->type, cfg_.ple_dim);
    P->ids.resize((size_t)n * P->nh);
    P->raw.resize((size_t)n * P->nh * P->rb);
    EgPrefetch* p = P;
    const int readers = eg_readers_;
    p->driver = std::thread([this, p, pe, readers]() {
        const double t0 = now_sec();
        const int nsp = (p->n + p->span - 1) / p->span;
        for (int s = 0; s < nsp && !p->stop; ++s) {
            const int b = s * p->span, e = std::min(p->n, b + p->span);
            const size_t m = (size_t)(e - b) * p->nh;
            for (int t = b; t < e; ++t) engram_row_ids(p->pos0 + t, &p->ids[(size_t)t * p->nh]);
            std::atomic<size_t> next{0};
            auto work = [&]() {
                for (;;) {
                    const size_t k0 = next.fetch_add(8);
                    if (k0 >= m || p->stop) return;
                    const size_t k1 = std::min(m, k0 + 8);
                    for (size_t k = k0; k < k1; ++k) {
                        const size_t gi = (size_t)b * p->nh + k;
                        const int64_t r = p->ids[gi];
                        if (r < 0) continue;
                        if (!file_.read_at(*pe, (uint64_t)r * p->rb, &p->raw[gi * p->rb], p->rb)) p->failed = true;
                    }
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < readers; ++i) th.emplace_back(work);
            work();
            for (auto& t : th) t.join();
            {
                std::lock_guard<std::mutex> lk(p->mu);
                p->spans_done = s + 1;
            }
            p->cv.notify_all();
        }
        p->wall_s = now_sec() - t0;
        std::lock_guard<std::mutex> lk(p->mu);
        p->spans_done = 1 << 30;
        p->cv.notify_all();
    });
    egpf_ = P;
}

bool CpuModel::engram_prefetch_take(int pos0, int n, float* out) {
    EgPrefetch* p = egpf_;
    if (!p || n <= 0 || pos0 < p->pos0 || pos0 + n > p->pos0 + p->n) return false;
    const double t0 = now_sec();
    const int need = (pos0 + n - p->pos0 + p->span - 1) / p->span;  // spans covering the last token
    {
        std::unique_lock<std::mutex> lk(p->mu);
        p->cv.wait(lk, [&] { return p->spans_done >= need; });
    }
    QE_CHECK(!p->failed, "n-gram table read failed");
    const int pd = cfg_.ple_dim, nh = p->nh;
    const GTensor* pe = cfg_.gt("ple_embd");
    const size_t E = (size_t)engram_dim();
    auto body = [&](int64_t b, int64_t e, int) {
        for (int64_t t = b; t < e; ++t) {
            const size_t ti = (size_t)(pos0 - p->pos0 + t);
            for (int hh = 0; hh < nh; ++hh) {
                float* d = out + (size_t)t * E + (size_t)hh * pd;
                const size_t gi = ti * nh + hh;
                if (p->ids[gi] < 0) std::fill(d, d + pd, 0.f);
                else dequant_row(pe->type, &p->raw[gi * p->rb], d, pd);
            }
        }
    };
    if (pool_ && n >= 64) pool_->parallel_for(n, body);
    else body(0, n, 0);
    host_eg_s += now_sec() - t0;
    return true;
}

void CpuModel::engram_prefetch_end() {
    if (!egpf_) return;
    egpf_->stop = true;
    if (egpf_->driver.joinable()) egpf_->driver.join();
    std::fprintf(stderr, "n-gram rows: %d tokens read ahead in %.2f s on %d threads\n", egpf_->n, egpf_->wall_s, eg_readers_);
    delete egpf_;
    egpf_ = nullptr;
}

// key gate per stream, value, conv over the recent gated values; adds into the n streams H
void CpuModel::engram_apply(int il, int pos, const float* k, const float* v, float* H) {
    const LayerDesc& L = cfg_.layers[il];
    const int n = cfg_.hc_n, d = cfg_.n_embd, K = cfg_.ple_convk, dil = cfg_.ple_dil;
    const int64_t eos = cfg_.ple_eos;
    // first position of the current segment (conv taps before it read zeros)
    int seg0 = 0;
    if (cfg_.eg_reset_eos && eos >= 0)
        for (int p = pos; p > 0 && p > pos - (K - 1) * dil; --p)
            if ((int64_t)eg_hist_[(size_t)(p - 1)] == eos) { seg0 = p; break; }
    const GTensor *wq = L.get("eg_norm_q"), *wk = L.get("eg_norm_k"), *wc = L.get("eg_norm_c");
    const std::vector<float>&vq = vec(wq), &vk = vec(wk), &vc = vec(wc), &cw = vec(L.get("eg_conv"));
    const float aq = zero_centred(wq) ? 1.f : 0.f, ak = zero_centred(wk) ? 1.f : 0.f, ac = zero_centred(wc) ? 1.f : 0.f;
    auto rms = [&](const float* x) {
        double ss = 0;
        for (int i = 0; i < d; ++i) ss += (double)x[i] * x[i];
        return 1.0f / std::sqrt((float)(ss / d) + cfg_.rms_eps);
    };
    float* cur = &eg_ring_[(size_t)(pos % eg_ring_n_) * n * d];
    std::vector<float> u((size_t)n * d);
    for (int m = 0; m < n; ++m) {
        const float* h = H + (size_t)m * d;
        const float* km = &k[(size_t)m * d];
        const float sh = rms(h), sk = rms(km);
        double dot = 0;
        for (int i = 0; i < d; ++i)
            dot += (double)(h[i] * sh * (vq[(size_t)m * d + i] + aq)) * (km[i] * sk * (vk[(size_t)m * d + i] + ak));
        double sc = dot / std::sqrt((double)d);
        if (cfg_.eg_signed_sqrt) sc = sc < 0 ? -std::sqrt(-sc) : std::sqrt(sc);  // signed square root
        const float al = sigm((float)sc);
        float* um = &u[(size_t)m * d];
        for (int i = 0; i < d; ++i) um[i] = al * v[i];
        const float su = rms(um);
        for (int i = 0; i < d; ++i) cur[(size_t)m * d + i] = um[i] * su * (vc[(size_t)m * d + i] + ac);
    }
    for (int ch = 0; ch < n * d; ++ch) {
        float y = 0;
        for (int j = 0; j < K; ++j) {
            const int p = pos - (K - 1 - j) * dil;
            if (p < seg0) continue;
            y += cw[(size_t)ch * K + j] * eg_ring_[(size_t)(p % eg_ring_n_) * n * d + ch];
        }
        H[ch] += silu(y) + u[(size_t)ch];
    }
}

// round 33: engram_apply for nt tokens at once, on all pool threads, same arithmetic per token.
// Pass 1: gate, u and the normed value c of every token (independent). Pass 2: the causal conv
// reads c of this chunk or, before pos0, the ring. Then the ring takes the chunk's last c rows.
void CpuModel::engram_apply_many(int il, int pos0, int nt, const float* Kk, const float* Vv, float* Hh) {
    const LayerDesc& L = cfg_.layers[il];
    const int n = cfg_.hc_n, d = cfg_.n_embd, K = cfg_.ple_convk, dil = cfg_.ple_dil;
    const size_t nd = (size_t)n * d;
    const int64_t eos = cfg_.ple_eos;
    const GTensor *wq = L.get("eg_norm_q"), *wk = L.get("eg_norm_k"), *wc = L.get("eg_norm_c");
    const std::vector<float>&vq = vec(wq), &vk = vec(wk), &vc = vec(wc), &cw = vec(L.get("eg_conv"));
    const float aq = zero_centred(wq) ? 1.f : 0.f, ak = zero_centred(wk) ? 1.f : 0.f, ac = zero_centred(wc) ? 1.f : 0.f;
    auto rms = [&](const float* x) {
        double ss = 0;
        for (int i = 0; i < d; ++i) ss += (double)x[i] * x[i];
        return 1.0f / std::sqrt((float)(ss / d) + cfg_.rms_eps);
    };
    std::vector<float> U((size_t)nt * nd), C((size_t)nt * nd);
    auto pass1 = [&](int64_t tb, int64_t te, int) {
        for (int64_t t = tb; t < te; ++t) {
            const float* H = Hh + (size_t)t * nd;
            const float* k = Kk + (size_t)t * nd;
            const float* v = Vv + (size_t)t * d;
            float* u = &U[(size_t)t * nd];
            float* cur = &C[(size_t)t * nd];
            for (int m = 0; m < n; ++m) {
                const float* h = H + (size_t)m * d;
                const float* km = &k[(size_t)m * d];
                const float sh = rms(h), sk = rms(km);
                double dot = 0;
                for (int i = 0; i < d; ++i)
                    dot += (double)(h[i] * sh * (vq[(size_t)m * d + i] + aq)) * (km[i] * sk * (vk[(size_t)m * d + i] + ak));
                double sc = dot / std::sqrt((double)d);
                if (cfg_.eg_signed_sqrt) sc = sc < 0 ? -std::sqrt(-sc) : std::sqrt(sc);
                const float al = sigm((float)sc);
                float* um = &u[(size_t)m * d];
                for (int i = 0; i < d; ++i) um[i] = al * v[i];
                const float su = rms(um);
                for (int i = 0; i < d; ++i) cur[(size_t)m * d + i] = um[i] * su * (vc[(size_t)m * d + i] + ac);
            }
        }
    };
    auto pass2 = [&](int64_t tb, int64_t te, int) {
        for (int64_t t = tb; t < te; ++t) {
            const int pos = pos0 + (int)t;
            int seg0 = 0;
            if (cfg_.eg_reset_eos && eos >= 0)
                for (int p = pos; p > 0 && p > pos - (K - 1) * dil; --p)
                    if ((int64_t)eg_hist_[(size_t)(p - 1)] == eos) { seg0 = p; break; }
            float* H = Hh + (size_t)t * nd;
            const float* u = &U[(size_t)t * nd];
            for (size_t ch = 0; ch < nd; ++ch) {
                float y = 0;
                for (int j = 0; j < K; ++j) {
                    const int p = pos - (K - 1 - j) * dil;
                    if (p < seg0) continue;
                    const float cv = p >= pos0 ? C[(size_t)(p - pos0) * nd + ch] : eg_ring_[(size_t)(p % eg_ring_n_) * nd + ch];
                    y += cw[ch * K + j] * cv;
                }
                H[ch] += silu(y) + u[ch];
            }
        }
    };
    if (pool_ && nt >= 8) { pool_->parallel_for(nt, pass1); pool_->parallel_for(nt, pass2); }
    else { pass1(0, nt, 0); pass2(0, nt, 0); }
    for (int t = std::max(0, nt - eg_ring_n_); t < nt; ++t)
        std::memcpy(&eg_ring_[(size_t)((pos0 + t) % eg_ring_n_) * nd], &C[(size_t)t * nd], nd * 4);
}

void CpuModel::forward(int32_t tok, int pos, bool want_logits) {
    const int d = cfg_.n_embd;
    const GTensor* te = cfg_.gt("tok_embd");
    std::vector<float> x((size_t)d), a((size_t)d), t((size_t)d), bvec((size_t)d), in((size_t)d);
    dequant_row(te->type, file_.tensor_data(*te) + (uint64_t)tok * qrow_bytes(te->type, te->ne[0]), x.data(), d);
    const bool ple = ple_on() && !cfg_.engram();
    if (ple) ple_begin(tok, x.data());
    // hyper-connections: residual kept as n streams H[n][d]
    const int n = cfg_.hc_n;
    const bool gr = n > 1 && cfg_.gr();
    std::vector<float> H;
    if (n > 1) {
        H.assign((size_t)n * d, 0.f);
        for (int r = 0; r < n; ++r)
            if (r == 0 || !gr || cfg_.hc_init_copy) std::memcpy(&H[(size_t)r * d], x.data(), (size_t)d * 4);
    }
    HcCoef co;
    const int nl_run = cfg_.dbg_layers >= 0 ? std::min(cfg_.dbg_layers, cfg_.n_layer) : cfg_.n_layer;
    const unsigned skip = cfg_.dbg_skip;
    for (int il = 0; il < nl_run; ++il) {
        const LayerDesc& L = cfg_.layers[il];
        if (!cfg_.dbg_drop.empty() && std::find(cfg_.dbg_drop.begin(), cfg_.dbg_drop.end(), il) != cfg_.dbg_drop.end()) continue;
        const bool eg_here = !(skip & 8u) && engram_at(il);
        if (cfg_.eg_before && eg_here) engram(il, pos, tok, H);
        const float* xin = x.data();
        const bool skip_mix = (skip & (L.kind == LayerKind::FULL_ATTN ? 1u : 2u)) != 0;
        if (!skip_mix) {
        if (n > 1) { hc_pre(L, "hc_attn", H, co, in.data()); xin = in.data(); }
        if (gr) std::memcpy(a.data(), xin, (size_t)d * 4);  // the read is already normed
        else rmsnorm(xin, L.get("attn_norm"), a.data(), d, cfg_.norm_plus_one);
        if (L.kind == LayerKind::FULL_ATTN) attn_full(il, a.data(), pos, t.data());
        else delta_net(il, a.data(), t.data());
        if (n > 1) hc_post(H, co, t.data());
        else for (int i = 0; i < d; ++i) x[i] += t[i];
        }
        if (!(skip & 4u)) {
        if (n > 1) { hc_pre(L, "hc_ffn", H, co, in.data()); xin = in.data(); }
        else xin = x.data();
        if (gr) std::memcpy(bvec.data(), xin, (size_t)d * 4);
        else rmsnorm(xin, L.get("ffn_norm"), bvec.data(), d, cfg_.norm_plus_one);
        ffn(il, bvec.data(), t.data(), bvec.data());
        if (n > 1) hc_post(H, co, t.data());
        else for (int i = 0; i < d; ++i) x[i] += t[i];
        }
        if (!cfg_.eg_before && eg_here) engram(il, pos, tok, H);
        if (ple) {
            if (n > 1) ple_apply(il, H.data(), n);
            else ple_apply(il, x.data(), 1);
        }
    }
    ++stats.tokens;
    if (gr) {  // learned output contraction of the streams (replaces the final norm)
        if (keep_streams || mtp_ok()) last_H_ = H;
        if (!want_logits) return;
        gr_read(cfg_.gt("hc_out_norm"), cfg_.gt("hc_out_down"), cfg_.gt("hc_out_up"), H, a.data(), nullptr);
    } else {
        if (n > 1) {  // collapse the n copies (sum; assumption)
            std::fill(x.begin(), x.end(), 0.f);
            for (int r = 0; r < n; ++r) for (int i = 0; i < d; ++i) x[i] += H[(size_t)r * d + i];
        }
        if (!want_logits) return;
        rmsnorm(x.data(), cfg_.gt("out_norm"), a.data(), d, cfg_.norm_plus_one);
    }
    const GTensor* ow = cfg_.gt("output");
    logits_.resize((size_t)ow->ne[1]);
    matvec(ow, 0, ow->ne[1], a.data(), logits_.data());
}

// ---------------------------------------------------------------- MTP draft (variants, see cpu_model.h)
std::vector<CpuModel::MtpVariant> CpuModel::mtp_variants() {
    std::vector<MtpVariant> v;
    for (int fam : {0, 2, 1})
        for (int ef = 1; ef >= 0; --ef)
            for (int po = 0; po <= 1; ++po)
                for (int hw = 0; hw <= (fam == 1 ? 0 : 1); ++hw) {
                    if (fam == 2 && (po || hw)) continue;
                    MtpVariant m;
                    m.fam = fam; m.e_first = ef != 0; m.pos_off = po; m.hn_whole = hw != 0;
                    v.push_back(m);
                }
    return v;
}

std::string CpuModel::mtp_name(const MtpVariant& v) {
    char b[96];
    std::snprintf(b, sizeof b, "fam%d_%s_pos%+d%s", v.fam, v.e_first ? "eh" : "he", v.pos_off, v.hn_whole ? "_hnwhole" : "");
    return b;
}

int32_t CpuModel::mtp_draft(const MtpVariant& v, int vi, int32_t next, int pos, int slot) {
    const ArchConfig::Mtp& M = cfg_.mtp;
    const int n = cfg_.hc_n, d = cfg_.n_embd, nd = n * d, il = cfg_.n_layer;
    QE_CHECK(mtp_ok() && (int)last_H_.size() == nd, "MTP draft needs the gated-residual streams of a forward pass");
    if ((int)mtp_kv_.size() <= vi) mtp_kv_.resize((size_t)vi + 1);
    std::swap(kv_[(size_t)il], mtp_kv_[(size_t)vi]);
    auto normw = [&](const float* x, int len, const GTensor* w, int woff, float* y) {
        const std::vector<float>& wv = vec(w);
        const float add = zero_centred(w) ? 1.0f : 0.0f;
        double ss = 0;
        for (int k = 0; k < len; ++k) ss += (double)x[k] * x[k];
        const float sc = 1.0f / std::sqrt((float)(ss / len) + cfg_.rms_eps);
        for (int k = 0; k < len; ++k) y[k] = x[k] * sc * (wv[(size_t)woff + k] + add);
    };
    std::vector<float> e((size_t)d), en((size_t)d), cat((size_t)2 * d), x((size_t)d), H((size_t)nd, 0.f);
    const GTensor* te = cfg_.gt("tok_embd");
    dequant_row(te->type, file_.tensor_data(*te) + (uint64_t)next * qrow_bytes(te->type, te->ne[0]), e.data(), d);
    normw(e.data(), d, M.enorm, 0, en.data());
    auto eh = [&](const float* h, float* out) {
        std::memcpy(&cat[v.e_first ? 0 : (size_t)d], en.data(), (size_t)d * 4);
        std::memcpy(&cat[v.e_first ? (size_t)d : 0], h, (size_t)d * 4);
        matvec(M.eh, 0, d, cat.data(), out);
    };
    if (v.fam == 1) {
        std::vector<float> h((size_t)d);
        gr_read(M.hnorm, M.head_down ? M.head_down : cfg_.gt("hc_out_down"), M.head_up ? M.head_up : cfg_.gt("hc_out_up"), last_H_, h.data(), nullptr);
        eh(h.data(), x.data());
        for (int r = 0; r < n; ++r)
            if (r == 0 || cfg_.hc_init_copy) std::memcpy(&H[(size_t)r * d], x.data(), (size_t)d * 4);
    } else {
        std::vector<float> hn((size_t)nd);
        if (v.hn_whole) normw(last_H_.data(), nd, M.hnorm, 0, hn.data());
        else for (int r = 0; r < n; ++r) normw(&last_H_[(size_t)r * d], d, M.hnorm, r * d, &hn[(size_t)r * d]);
        for (int r = 0; r < n; ++r) eh(&hn[(size_t)r * d], &H[(size_t)r * d]);
    }
    const LayerDesc& L = M.L;
    HcCoef co;
    std::vector<float> in((size_t)d), t((size_t)d);
    hc_pre(L, "hc_attn", H, co, in.data());
    if (L.kind == LayerKind::FULL_ATTN) attn_full(il, in.data(), slot, t.data(), pos + v.pos_off);
    else QE_CHECK(false, "MTP block without attention is not implemented");
    hc_post(H, co, t.data());
    hc_pre(L, "hc_ffn", H, co, in.data());
    ffn(il, in.data(), t.data(), nullptr);
    hc_post(H, co, t.data());
    std::vector<float> a((size_t)d);
    if (v.fam == 0 && M.head_norm && M.head_down && M.head_up) gr_read(M.head_norm, M.head_down, M.head_up, H, a.data(), nullptr);
    else gr_read(cfg_.gt("hc_out_norm"), cfg_.gt("hc_out_down"), cfg_.gt("hc_out_up"), H, a.data(), nullptr);
    std::swap(kv_[(size_t)il], mtp_kv_[(size_t)vi]);
    const GTensor* ow = cfg_.gt("output");
    std::vector<float>& lg = mtp_logits;
    lg.resize((size_t)ow->ne[1]);
    matvec(ow, 0, ow->ne[1], a.data(), lg.data());
    return (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
}

// ---------------------------------------------------------------- state, prefix reuse, sampling
void CpuModel::capture_into(Snapshot& s) {
    s.pos = (int)cur_.size();
    s.delta = ds_;
    s.eg = eg_ring_;
    s.qring.clear();
    for (int il = 0; il < cfg_.n_layer; ++il)
        if (qsa_at(il) && !kv_[il].iring.empty()) s.qring.insert(s.qring.end(), kv_[il].iring.begin(), kv_[il].iring.end());
}

void CpuModel::take_snapshot() {
    for (auto& o : snaps_) if (o.pos == (int)cur_.size()) return;
    Snapshot s;
    if ((int)snaps_.size() + 1 > opt_.max_snapshots && !snaps_.empty()) {
        // round 54: drop the oldest checkpoint inside a reply first (keeping the newest one), so the
        // checkpoints inside the prompt survive (the next turn re-renders the reply and diverges inside
        // it; round 53 Mac: going back to an earlier chat found only the shared prefix)
        // round 55: the dropped checkpoint's buffers take the new one (about 70 MB not allocated anew)
        int drop = 0, nrep = cur_.size() > prompt_end_ ? 1 : 0, first_rep = -1;
        for (int i = 0; i < (int)snaps_.size(); ++i)
            if ((size_t)snaps_[i].pos > prompt_end_) { if (first_rep < 0) first_rep = i; ++nrep; }
        if (nrep >= 2 && first_rep >= 0) drop = first_rep;
        s = std::move(snaps_[(size_t)drop]);
        snaps_.erase(snaps_.begin() + drop);
    }
    capture_into(s);
    snaps_.push_back(std::move(s));
}

// round 58: as take_snapshot, for position pos from a slot kept by tail_pass (cur_ may be past pos)
void CpuModel::take_snapshot_kept(int slot, int pos) {
    for (auto& o : snaps_) if (o.pos == pos) return;
    Snapshot s;
    if ((int)snaps_.size() + 1 > opt_.max_snapshots && !snaps_.empty()) {
        int drop = 0, first_rep = -1, nrep = 0;
        for (int i = 0; i < (int)snaps_.size(); ++i)
            if ((size_t)snaps_[i].pos > prompt_end_) { if (first_rep < 0) first_rep = i; ++nrep; }
        if (nrep >= 2 && first_rep >= 0) drop = first_rep;
        s = std::move(snaps_[(size_t)drop]);
        snaps_.erase(snaps_.begin() + drop);
    }
    capture_kept(s, slot, pos);
    snaps_.push_back(std::move(s));
}

void CpuModel::reset_state() {
    for (auto& s : ds_) { std::fill(s.conv.begin(), s.conv.end(), 0.f); std::fill(s.S.begin(), s.S.end(), 0.f); }
    std::fill(eg_ring_.begin(), eg_ring_.end(), 0.f);
}

void CpuModel::restore(const Snapshot& s) {
    ds_ = s.delta;
    if (!s.eg.empty()) eg_ring_ = s.eg;
    size_t at = 0;
    for (int il = 0; il < cfg_.n_layer; ++il)
        if (qsa_at(il) && !kv_[il].iring.empty() && at + kv_[il].iring.size() <= s.qring.size()) {
            std::copy(s.qring.begin() + (long)at, s.qring.begin() + (long)(at + kv_[il].iring.size()), kv_[il].iring.begin());
            at += kv_[il].iring.size();
        }
    lin_trunc((size_t)s.pos);
    cur_.resize((size_t)s.pos);
    // KV beyond pos is simply overwritten; truncate f32/q8 storage logically via cur_.size()
}

// test aid (QE_PARTITION_NOISE=1): make a prompt pass's KV rows depend slightly on how the prompt was
// split into passes, as the Metal kernels' results do on the Mac, so the CPU and shim builds can test
// that the prefix store never mixes rows of different splits
void CpuModel::add_partition_noise(int p0, int n) {
    const float f = 1.0f + 1e-4f * (float)((((unsigned)p0 * 2654435761u) ^ ((unsigned)n * 40503u)) % 97u + 1u);
    for (int il : kv_layers_)
        if (kv_row_bytes(il, 2) >= 4) {
            float* k = (float*)kv_rows(il, 2, p0, n);
            for (size_t i = 0; i < (size_t)n * kv_row_bytes(il, 2) / 4; ++i) k[i] *= f;
        }
}

static uint64_t new_stream_id() {
    static uint64_t x = 0;
    if (!x) {
        std::random_device rd;
        x = ((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)(now_sec() * 1e9);
    }
    // splitmix64 step
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return z ? z : 1;
}

void CpuModel::lin_sync() {
    const size_t L = lin_.empty() ? 0 : (size_t)lin_.back().first, C = cur_.size();
    const size_t cut = std::min({lin_cut_, L, C});
    lin_cut_ = (size_t)-1;
    if (cut < L) {
        lin_ = lin_prefix(lin_, cut);
        lin_open_ = false;
    }
    const size_t E = lin_.empty() ? 0 : (size_t)lin_.back().first;
    if (C > E) {
        if (lin_open_ && !lin_.empty()) lin_.back().first = C;
        else lin_.push_back({(uint64_t)C, new_stream_id()});
        lin_open_ = true;
    }
}

// ---------------------------------------------------------------- round 52: prefixes on the SSD
size_t CpuModel::kv_row_bytes(int il, int w) const {
    if (!opt_.kv_q8 || opt_.qsa) return 0;
    const int nkv = cfg_.n_head_kv;
    switch (w) {
        case 0: return (size_t)nkv * cfg_.hd_k;
        case 1: return (size_t)nkv * cfg_.hd_v;
        default: return (size_t)nkv * 4;
    }
    (void)il;
}

uint8_t* CpuModel::kv_rows(int il, int w, int p0, int cnt) {
    KVLayer& c = kv_[(size_t)il];
    const size_t r = kv_row_bytes(il, w), need = (size_t)(p0 + cnt) * r;
    switch (w) {
        case 0: if (c.k8.size() < need) c.k8.resize(need); return (uint8_t*)c.k8.data() + (size_t)p0 * r;
        case 1: if (c.v8.size() < need) c.v8.resize(need); return (uint8_t*)c.v8.data() + (size_t)p0 * r;
        case 2: if (c.ks.size() * 4 < need) c.ks.resize(need / 4); return (uint8_t*)c.ks.data() + (size_t)p0 * r;
        default: if (c.vs.size() * 4 < need) c.vs.resize(need / 4); return (uint8_t*)c.vs.data() + (size_t)p0 * r;
    }
}

std::vector<const std::vector<float>*> CpuModel::snap_parts(const Snapshot& s) const {
    std::vector<const std::vector<float>*> p;
    for (const auto& d : s.delta) { p.push_back(&d.conv); p.push_back(&d.S); }
    p.push_back(&s.eg);
    p.push_back(&s.qring);
    return p;
}

void CpuModel::store_init() {
    if (store_tried_) return;
    store_tried_ = true;
    if (opt_.prefix_gb <= 0 || opt_.prefix_dir.empty()) return;
    if (!opt_.kv_q8 || opt_.qsa) { std::fprintf(stderr, "prefix store: off (needs the 8-bit KV cache and dense attention)\n"); return; }
    kv_layers_.clear();
    std::vector<size_t> rows;
    for (const LayerDesc& L : cfg_.layers)
        if (L.kind == LayerKind::FULL_ATTN) {
            kv_layers_.push_back(L.il);
            for (int w = 0; w < 4; ++w) rows.push_back(kv_row_bytes(L.il, w));
        }
    {
        std::vector<int32_t> t = tok_.encode("<|im_start|>", true);
        if (t.size() == 1) im_start_ = t[0];
        std::vector<int32_t> u = tok_.encode("<|im_start|>user\n", true);
        if (u.size() >= 2 && u[0] == im_start_) user_seq_.assign(u.begin() + 1, u.end());
    }
    // the folder is keyed by everything that shapes the saved bytes: the model file, this engine's state
    // layout, and which engine (device or reference) computed them
    struct stat st;
    std::memset(&st, 0, sizeof st);
    ::stat(model_path_.c_str(), &st);
    Snapshot probe = capture();
    std::string fp = "qe-prefix v3|" + name() + "|" + model_path_ + "|" + std::to_string((long long)st.st_size) + "|" +
                     std::to_string((long long)st.st_mtime) + "|layers " + std::to_string(cfg_.n_layer) + "|parts";
    for (auto* p : snap_parts(probe)) fp += " " + std::to_string(p->size());
    fp += "|rows";
    for (size_t r : rows) fp += " " + std::to_string(r);
    auto st_ = std::make_unique<PrefixStore>();
    std::string err;
    if (!st_->open(opt_.prefix_dir, fp, opt_.prefix_gb, rows, &err)) {
        std::fprintf(stderr, "prefix store: off (%s)\n", err.c_str());
        return;
    }
    std::fprintf(stderr, "prefix store: %s, %zu saved prefixes (%.2f GB of %.1f GB)\n", st_->dir().c_str(), st_->count(),
                 st_->total_bytes() / 1e9, opt_.prefix_gb);
    pstore_ = std::move(st_);
}

uint64_t CpuModel::store_save(const Snapshot& s, PrefillStats* ps) {
    if (!pstore_ || s.pos <= 0 || (size_t)s.pos > cur_.size()) return 0;
    if (pstore_->has(cur_.data(), (size_t)s.pos)) return 0;
    lin_sync();
    const double t0 = now_sec();
    auto kv = [&](int k, int w, int p0, int cnt) { return kv_rows(kv_layers_[(size_t)k], w, p0, cnt); };
    const uint64_t b = pstore_->save(cur_.data(), s.pos, lin_, snap_parts(s), kv);
    if (ps) {
        ps->save_s += now_sec() - t0;
        ps->disk_written += b;
        ps->saves += b > 0;
    }
    return b;
}

bool CpuModel::store_restore(int ei, PrefillStats* ps) {
    const PrefixStore::Entry& e = pstore_->entry(ei);
    // live KV rows are kept only where they are the entry's rows bit for bit: same tokens is not enough,
    // the device's results depend on how the prompt was split into passes (round 52 Mac: 0.0115)
    lin_sync();
    size_t valid = 0;
    while (valid < cur_.size() && valid < e.toks.size() && cur_[valid] == e.toks[valid]) ++valid;
    valid = std::min(valid, lin_common(lin_, e.lin));
    const std::vector<int32_t> toks = e.toks;  // the store may reorder entries
    const Lineage lin = e.lin;
    const double t0 = now_sec();
    std::vector<std::vector<float>> parts;
    uint64_t rd = 0;
    auto kv = [&](int k, int w, int p0, int cnt) { return kv_rows(kv_layers_[(size_t)k], w, p0, cnt); };
    if (!pstore_->load(ei, (int)valid, &parts, kv, &rd)) {
        // rows past `valid` may be half written: the live state ends at `valid` with no state for it
        lin_trunc(valid);
        cur_.resize(valid);
        restore_kept_ = valid;
        return false;
    }
    Snapshot s;
    s.pos = (int)toks.size();
    const size_t nl = parts.size() >= 2 ? (parts.size() - 2) / 2 : 0;
    s.delta.resize(nl);
    for (size_t l = 0; l < nl; ++l) { s.delta[l].conv = std::move(parts[2 * l]); s.delta[l].S = std::move(parts[2 * l + 1]); }
    if (parts.size() >= 2) { s.eg = std::move(parts[parts.size() - 2]); s.qring = std::move(parts.back()); }
    restore(s);
    cur_ = toks;
    // the live rows are now the entry's; new rows start a new stream
    lin_ = lin;
    lin_cut_ = (size_t)-1;
    lin_open_ = false;
    restore_kept_ = valid;
    if (eg_hist_.size() < toks.size()) eg_hist_.resize(toks.size(), 0);
    std::copy(toks.begin(), toks.end(), eg_hist_.begin());
    ps->restore_s += now_sec() - t0;
    ps->disk_read += rd;
    ps->disk_tokens = (int)toks.size();
    return true;
}

PrefillStats CpuModel::prefill(const std::vector<int32_t>& tokens) {
    PrefillStats ps;
    ps.prompt_tokens = (int)tokens.size();
    pending_.clear();
    consumed_ = 0;
    double t0 = now_sec();
    QE_CHECK(!tokens.empty(), "empty prompt");
    QE_CHECK((int)tokens.size() <= opt_.n_ctx, "prompt longer than the context (%d)", opt_.n_ctx);
    store_init();
    const uint64_t loads0 = ecache_ ? ecache_->loads : 0, bytes0 = ecache_ ? ecache_->bytes_read : 0;
    const double io0 = io_wait_total();
    double db0 = 0, dw0 = 0, dg0 = 0;
    uint64_t dbf0 = 0, dsy0 = 0;
    dev_totals(&db0, &dw0);
    dev_more(&dg0, &dbf0, &dsy0);
    auto io_stats = [&]() {
        if (ecache_) { ps.expert_loads = ecache_->loads - loads0; ps.expert_bytes = ecache_->bytes_read - bytes0; }
        ps.io_wait_s = io_wait_total() - io0;
        double db = 0, dw = 0;
        dev_totals(&db, &dw);
        ps.dev_busy_s = db - db0;
        ps.dev_wait_s = dw - dw0;
        double dg = 0;
        uint64_t dbf = 0, dsy = 0;
        dev_more(&dg, &dbf, &dsy);
        ps.dev_gap_s = dg - dg0;
        ps.dev_bufs = dbf - dbf0;
        ps.dev_syncs = dsy - dsy0;
    };
    size_t lcp = 0;
    while (lcp < cur_.size() && lcp < tokens.size() && cur_[lcp] == tokens[lcp]) ++lcp;
    // need at least one token to run for logits
    const size_t limit = std::min(lcp, tokens.size() - 1);
    // the live state's best reusable point: all of it, a checkpoint, or nothing
    size_t live = 0;
    int live_snap = -1;
    bool live_spec = false;
    if (cur_.size() <= limit) {
        live = cur_.size();
    } else {
        for (int i = 0; i < (int)snaps_.size(); ++i)
            if ((size_t)snaps_[i].pos <= limit && (live_snap < 0 || snaps_[i].pos > snaps_[live_snap].pos)) live_snap = i;
        if (live_snap >= 0) live = (size_t)snaps_[live_snap].pos;
        // the state saved before the last speculative verify pass counts too (generation that ran past
        // the caller's output)
        if (spec_valid_ && (size_t)spec_save_.pos <= limit && (size_t)spec_save_.pos > live) { live_spec = true; live = (size_t)spec_save_.pos; }
    }
    // the store's longest saved prefix of this prompt
    const int de = pstore_ ? pstore_->find(tokens.data(), tokens.size(), tokens.size() - 1) : -1;
    const size_t disk = de >= 0 ? (size_t)pstore_->entry(de).n : 0;
    const bool use_disk = de >= 0 && disk > live + 32;
    if (pstore_ && cur_.size() > limit) {
        // this request replaces the live chat past `limit`: keep its furthest checkpoint on the SSD first
        // (worth it past 32 tokens: on the real model even a short re-read costs a second of expert reads),
        // so going back to it (after a side request or another chat) does not recompute it
        // round 53: reply checkpoints (round 53) sit inside the generated reply, which the next request
        // may render as other tokens; also keep the furthest point inside the last prompt
        int far = -1, farp = -1;
        for (int i = 0; i < (int)snaps_.size(); ++i) {
            if (far < 0 || snaps_[i].pos > snaps_[far].pos) far = i;
            if ((size_t)snaps_[i].pos <= prompt_end_ && (farp < 0 || snaps_[i].pos > snaps_[farp].pos)) farp = i;
        }
        const size_t kept = use_disk ? disk : live;
        // every checkpoint inside the last prompt, in order (the earlier one sits before the assistant
        // header, where the next turn's re-rendered reply departs), then the furthest one
        std::vector<int> ord;
        for (int i = 0; i < (int)snaps_.size(); ++i)
            if (i != far && (size_t)snaps_[i].pos <= prompt_end_ && snaps_[i].pos >= opt_.prefix_min && (size_t)snaps_[i].pos > kept + 32) ord.push_back(i);
        std::sort(ord.begin(), ord.end(), [&](int x, int y) { return snaps_[x].pos < snaps_[y].pos; });
        for (int i : ord) store_save(snaps_[i], &ps);
        (void)farp;
        if (far >= 0 && snaps_[far].pos >= opt_.prefix_min && (size_t)snaps_[far].pos > kept + 32) store_save(snaps_[far], &ps);
    }
    if (use_disk) {
        if (store_restore(de, &ps)) {
            ps.source = "disk";
            // a checkpoint past the kept live rows holds a recurrent state of the rows that were replaced
            snaps_.erase(std::remove_if(snaps_.begin(), snaps_.end(), [&](const Snapshot& s) { return (size_t)s.pos > restore_kept_; }), snaps_.end());
        } else {
            std::fprintf(stderr, "prefix store: restore failed, recomputing\n");
            reset_state();
            lin_trunc(0);
            cur_.clear();
            snaps_.clear();
        }
    } else if (cur_.size() > limit) {
        const double ts = now_sec();
        if (live_spec) restore(spec_save_);
        else if (live_snap >= 0) restore(snaps_[live_snap]);
        else {
            reset_state();
            lin_trunc(0);
            cur_.clear();
        }
        ps.source = cur_.empty() ? "none" : live_spec || live_snap >= 0 ? "memory" : "live";
        ps.snap_s += now_sec() - ts;
    } else {
        ps.source = cur_.empty() ? "none" : "live";
    }
    // drop snapshots that no longer describe a prefix of the new token list
    snaps_.erase(std::remove_if(snaps_.begin(), snaps_.end(), [&](const Snapshot& s) { return (size_t)s.pos > lcp && (size_t)s.pos > (size_t)ps.disk_tokens; }), snaps_.end());
    ps.reused_tokens = (int)cur_.size();
    prompt_end_ = tokens.size();  // checkpoints past this are inside the reply (take_snapshot drops those first)
    tail_ids_.clear();
    const size_t last = tokens.size() - 1;
    if (cur_.size() < last) {
        size_t i0 = cur_.size();
        const bool stream = ecache_ && opt_.prompt_stream > 0 && last - i0 >= 64;
        if (stream) ecache_->set_prompt_mode(true);
        // stops: 1 = checkpoint in memory, 2 = save to the store, 4 = abort check
        std::vector<std::pair<size_t, int>> cuts;
        // checkpoint before the last special token near the end (the start of the assistant header in a
        // chat prompt): the next turn re-renders this turn's reply and can diverge right after it,
        // before the last prompt token
        for (size_t i = last; i-- > i0 + 1 && i + 64 > last;)
            if (tok_.is_special(tokens[i])) { cuts.push_back({i, 1}); break; }
        if (pstore_ && im_start_ >= 0) {
            // store boundaries: the start of the second message (after the system prompt and tools), then
            // message starts at least prefix_gap tokens past the last saved one
            const int ds = pstore_->find(tokens.data(), tokens.size(), last);
            size_t prev = ds >= 0 ? (size_t)pstore_->entry(ds).n : 0;
            bool first = true, first_user = true;
            for (size_t i = 1; i < last; ++i) {
                if (tokens[i] != im_start_) continue;
                // the start of the first user message ends everything an agent sends the same way in
                // every chat (effort line, tools, its own system prompt): always a store boundary
                const bool is_user = !user_seq_.empty() && i + user_seq_.size() < tokens.size() &&
                                     std::equal(user_seq_.begin(), user_seq_.end(), tokens.begin() + (long)i + 1);
                const bool want = (first || (is_user && first_user)) ? i >= (size_t)opt_.prefix_min
                                                                     : i >= prev + (size_t)std::max(1, opt_.prefix_gap);
                first = false;
                if (is_user) first_user = false;
                if (!want) continue;
                prev = i;
                if (i > i0 && !pstore_->has(tokens.data(), i)) cuts.push_back({i, 2});
            }
        }
        if (abort_ && opt_.abort_every > 0)
            for (size_t p = i0 + (size_t)opt_.abort_every; p < last; p += (size_t)opt_.abort_every) cuts.push_back({p, 4});
        std::sort(cuts.begin(), cuts.end());
        // round 58: a short prompt whose only stop is the checkpoint before the assistant header runs as
        // one pass, last token included; both checkpoints come from state the pass keeps (one pass has
        // one host round trip per MoE router instead of three)
        if (!partition_noise_ && i0 < last) {
            size_t cp = 0;
            bool plain = true;
            for (const auto& ct : cuts) {
                if (ct.second != 1 || ct.first <= i0 || cp) plain = false;
                else cp = ct.first;
            }
            // the n-gram ring keeps eg_ring_n_ positions: the checkpoint's conv window must still be in it
            const size_t win = cfg_.engram() ? (size_t)std::max(1, (cfg_.ple_convk - 1) * cfg_.ple_dil + 1) : 0;
            if (cp && win && last + 1 - cp + win > (size_t)eg_ring_n_ + 1) plain = false;  // keep that checkpoint: run the cuts
            if (plain && last + 1 - i0 < 0x7fff) {
                const double tb = now_sec();
                if (tail_pass(tokens.data() + i0, (int)(last + 1 - i0), (int)i0, cp ? (int)(cp - i0) : 0, (int)(last - i0))) {
                    ps.batch_s += now_sec() - tb;
                    ps.merged_tail = true;
                    const double ts = now_sec();
                    cur_.insert(cur_.end(), tokens.begin() + (long)i0, tokens.begin() + (long)last);
                    if (cp) take_snapshot_kept(0, (int)cp);
                    take_snapshot_kept(1, (int)last);
                    cur_.push_back(tokens[last]);
                    ps.snap_s += now_sec() - ts;
                    i0 = last + 1;
                    cuts.clear();
                }
            }
        }
        if (i0 <= last) cuts.push_back({last, 0});
        for (size_t c = 0; c < cuts.size(); ++c) {
            const size_t at = cuts[c].first;
            int kind = cuts[c].second;
            while (c + 1 < cuts.size() && cuts[c + 1].first == at) kind |= cuts[++c].second;
            if (at > i0) {
                const double tb = now_sec();
                forward_batch(tokens.data() + i0, (int)(at - i0), (int)i0);
                ps.batch_s += now_sec() - tb;
                if (partition_noise_) add_partition_noise((int)i0, (int)(at - i0));
                cur_.insert(cur_.end(), tokens.begin() + i0, tokens.begin() + at);
                i0 = at;
            }
            if (kind & 2) store_save(capture(), &ps);
            if (kind & 1) { const double ts = now_sec(); take_snapshot(); ps.snap_s += now_sec() - ts; }
            if ((kind & 4) && abort_ && abort_()) {
                // the client went away: keep what is done (the live state ends here) and stop
                if (stream) ecache_->set_prompt_mode(false);
                ps.aborted = true;
                io_stats();
                ps.seconds = now_sec() - t0;
                spec_valid_ = false;
                return ps;
            }
        }
        // round 13 Mac: decode after a 3k prompt read experts for 25 ms a token against 14 cold, the
        // prompt's many-times-used experts kept the next-layer guesses from finding a slot
        const bool tw = opt_.tail_warm >= 0 && last - (size_t)ps.reused_tokens >= (size_t)std::max(1, opt_.tail_min);
        if (stream) {
            ecache_->set_prompt_mode(false);
            if (tw) warm_from_tail();
        } else if (ecache_ && opt_.prefill_demote && last - (size_t)ps.reused_tokens >= 64) {
            ecache_->demote(0.25);
            if (tw) warm_from_tail();
        }
    }
    if (ps.merged_tail) {  // the tail pass ran the last token and kept its checkpoint
        spec_valid_ = false;
        spec_cur_k_ = opt_.spec_k;
        prompt_end_ = tokens.size();
        io_stats();
        ps.seconds = now_sec() - t0;
        return ps;
    }
    // checkpoint the recurrent state just before the last prompt token: a repeated prompt and
    // the next chat turn (which diverges at or after the end of this prompt) both resume here
    {
        const double ts = now_sec();
        take_snapshot();
        ps.snap_s += now_sec() - ts;
    }
    const double tl = now_sec();
    forward(tokens[last], (int)last, true);
    ps.last_s = now_sec() - tl;
    cur_.push_back(tokens[last]);
    spec_valid_ = false;
    spec_cur_k_ = opt_.spec_k;
    prompt_end_ = tokens.size();
    io_stats();
    ps.seconds = now_sec() - t0;
    return ps;
}

void CpuModel::forward_batch(const int32_t* toks, int n, int pos0) {
    for (int i = 0; i < n; ++i) forward(toks[i], pos0 + i, false);
}

bool CpuModel::fake_past(int, int32_t) { return false; }  // the CPU reference grows its KV per token

void CpuModel::forward_multi(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am) {
    if (am) am->clear();
    for (int i = 0; i < n; ++i) {
        forward(toks[i], pos0 + i, am != nullptr || i == n - 1);
        if (am) am->push_back((int32_t)(std::max_element(logits_.begin(), logits_.end()) - logits_.begin()));
    }
}

// prompt lookup: find the most recent earlier occurrence of the last 3 (then 2) tokens of
// cur_ + next and propose the tokens that followed it
std::vector<int32_t> CpuModel::draft(int32_t next, int k) const {
    std::vector<int32_t> out;
    if (k <= 0) return out;
    const size_t L = cur_.size() + 1;
    if (!draft_oracle.empty()) {
        for (size_t j = L; j < draft_oracle.size() && (int)out.size() < k; ++j) out.push_back(draft_oracle[j]);
        return out;
    }
    auto at = [&](size_t i) { return i + 1 == L ? next : cur_[i]; };
    const size_t lookback = 1 << 16;
    for (size_t N = 3; N >= 2 && out.empty(); --N) {
        if (L < N + 1) continue;
        const size_t lo = L > lookback + N ? L - lookback - N : 0;
        for (size_t i = L - N; i-- > lo;) {  // candidate start i < L - N: at least one token follows
            size_t m = 0;
            while (m < N && at(i + m) == at(L - N + m)) ++m;
            if (m < N) continue;
            for (size_t j = i + N; j < L && (int)out.size() < k; ++j) out.push_back(at(j));
            break;
        }
    }
    return out;
}

void CpuModel::spec_rewind(size_t consumed) {
    // state = spec_save_ + spec_seq_[0 .. 1 + consumed): the fed token and the drafts read so far
    const int n = (int)(1 + consumed);
    if (spec_kept_) {  // the verify pass kept that state on the device
        verify_take((int)consumed);
        lin_trunc((size_t)spec_save_.pos + (size_t)n);
        cur_.resize((size_t)spec_save_.pos + (size_t)n);
        spec_seq_.resize((size_t)n);
        pending_.clear();
        consumed_ = 0;
        ++stats.spec_kept;
        return;
    }
    restore(spec_save_);
    forward_multi(spec_seq_.data(), n, spec_save_.pos, nullptr);
    cur_.insert(cur_.end(), spec_seq_.begin(), spec_seq_.begin() + n);
    spec_seq_.resize((size_t)n);
    pending_.clear();
    consumed_ = 0;
    ++stats.spec_reruns;
}

void CpuModel::feed(int32_t tok) {
    if (consumed_ < pending_.size()) {
        // accepted drafts: the state already holds them, unless the caller feeds something else
        if (tok == pending_[consumed_]) {
            if (++consumed_ == pending_.size()) { pending_.clear(); consumed_ = 0; }
            return;
        }
        spec_rewind(consumed_);
    }
    QE_CHECK((int)cur_.size() < opt_.n_ctx, "context full");
    const int room = std::min({spec_room, spec_cur_k_, opt_.n_ctx - (int)cur_.size() - 1});
    std::vector<int32_t> d = greedy_ && opt_.spec_k > 0 && !opt_.qsa ? draft(tok, room) : std::vector<int32_t>();
    if (d.empty()) {
        forward(tok, (int)cur_.size(), true);
        cur_.push_back(tok);
        return;
    }
    // verify: run tok and the drafts in one pass; draft j is right if it equals the greedy token
    // after the tokens before it. Output is identical to plain greedy decode by construction.
    spec_seq_.assign(1, tok);
    spec_seq_.insert(spec_seq_.end(), d.begin(), d.end());
    std::vector<int32_t> am;
    const int p0 = (int)cur_.size();
    spec_kept_ = opt_.spec_keep && verify_keep(spec_seq_.data(), (int)spec_seq_.size(), p0, &am);
    if (spec_kept_) {
        spec_valid_ = false;
        spec_save_ = Snapshot();
        spec_save_.pos = p0;
    } else {
        spec_save_ = capture();
        spec_valid_ = true;
        forward_multi(spec_seq_.data(), (int)spec_seq_.size(), p0, &am);
    }
    size_t j = 0;
    while (j < d.size() && d[j] == am[j]) ++j;
    if (std::getenv("QE_SPEC_DEBUG")) { std::fprintf(stderr, "spec p0 %d tok %d:", p0, tok); for (size_t q = 0; q < d.size(); ++q) std::fprintf(stderr, " %d/%d", d[q], am[q]); std::fprintf(stderr, " -> %zu\n", j); }
    ++stats.spec_passes;
    stats.spec_drafted += d.size();
    stats.spec_accepted += j;
    if (j == d.size()) {
        cur_.insert(cur_.end(), spec_seq_.begin(), spec_seq_.end());
        spec_cur_k_ = std::min(opt_.spec_k, spec_cur_k_ + 1);
    } else if (spec_kept_) {
        // the device kept the state after tok and each accepted draft: take it, no re-run
        verify_take((int)j);
        spec_seq_.resize(1 + j);
        cur_.insert(cur_.end(), spec_seq_.begin(), spec_seq_.end());
        ++stats.spec_kept;
        if (j == 0) spec_cur_k_ = std::max(1, spec_cur_k_ / 2);
    } else {
        // the state holds rejected drafts: go back and run only tok and the accepted ones
        restore(spec_save_);
        spec_seq_.resize(1 + j);
        forward_multi(spec_seq_.data(), (int)spec_seq_.size(), p0, nullptr);
        cur_.insert(cur_.end(), spec_seq_.begin(), spec_seq_.end());
        ++stats.spec_reruns;
        if (j == 0) spec_cur_k_ = std::max(1, spec_cur_k_ / 2);
    }
    pending_.assign(d.begin(), d.begin() + (long)j);
    consumed_ = 0;
}

int32_t CpuModel::sample(const SampleParams& p) {
    greedy_ = p.temperature <= 0;
    if (consumed_ < pending_.size()) {
        if (greedy_) return pending_[consumed_];
        spec_rewind(consumed_);  // sampling: drafts only apply to greedy decode
    }
    const std::vector<float>& l = logits_;
    if (p.temperature <= 0) return (int32_t)(std::max_element(l.begin(), l.end()) - l.begin());  // first max
    if (rng_seed_ != p.seed) { rng_.seed(p.seed); rng_seed_ = p.seed; }
    std::vector<int> idx(l.size());
    std::iota(idx.begin(), idx.end(), 0);
    int k = p.top_k > 0 ? std::min<int>(p.top_k, (int)l.size()) : (int)l.size();
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    std::vector<double> pr((size_t)k);
    double mx = l[idx[0]], s = 0;
    for (int i = 0; i < k; ++i) { pr[i] = std::exp((l[idx[i]] - mx) / p.temperature); s += pr[i]; }
    double cum = 0;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        cum += pr[i] / s;
        if (cum >= p.top_p) { cut = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < cut; ++i) tot += pr[i];
    double r = std::uniform_real_distribution<double>(0, tot)(rng_);
    for (int i = 0; i < cut; ++i) {
        r -= pr[i];
        if (r <= 0) return idx[i];
    }
    return idx[cut - 1];
}

// keep the router ids of the last tail_tokens (256) prompt tokens of layer il (chunks arrive in token order)
void CpuModel::note_tail(int il, const int* ids, int nt, int topk) {
    const size_t keep = (size_t)std::max(16, opt_.tail_tokens) * topk;
    if (tail_ids_.size() <= (size_t)il) tail_ids_.resize((size_t)il + 1);
    auto& v = tail_ids_[(size_t)il];
    const size_t n = (size_t)nt * topk, take = std::min(n, keep);
    v.insert(v.end(), ids + (n - take), ids + n);
    if (opt_.idle_advise_mb > 0) {
        const size_t E = (size_t)cfg_.n_expert;
        if (prof_.size() != (size_t)cfg_.n_layer * E) prof_.assign((size_t)cfg_.n_layer * E, 0.f);
        for (size_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && (size_t)ids[i] < E && (size_t)il < (size_t)cfg_.n_layer) prof_[(size_t)il * E + (size_t)ids[i]] += 1.f;
    }
    if (v.size() > keep) v.erase(v.begin(), v.begin() + (long)(v.size() - keep));
}

// after a prompt: the experts its last tokens chose are the best guess for the first decode tokens,
// so they keep a rank above the other prompt experts (demoted to 0.25 accesses); tail_warm N > 0 also
// reads up to N of the most chosen missing ones per layer, behind demand reads
uint64_t CpuModel::cache_prefetch_hits() const { return ecache_ ? ecache_->prefetch_hits : 0; }
uint64_t CpuModel::cache_prefetches() const { return ecache_ ? ecache_->prefetches_issued : 0; }

void CpuModel::warm_from_tail() {
    const int E = cfg_.n_expert;
    int nl = 0, nw = 0;
    for (size_t il = 0; il < tail_ids_.size(); ++il) {
        const auto& v = tail_ids_[il];
        if (v.empty()) continue;
        std::vector<int> cnt((size_t)E, 0);
        for (int e : v) if (e >= 0 && e < E) ++cnt[(size_t)e];
        std::vector<int> ord;
        for (int e = 0; e < E; ++e) if (cnt[(size_t)e] >= 2) ord.push_back(e);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t)a] > cnt[(size_t)b]; });
        const double ntok = (double)v.size() / std::max(1, cfg_.n_expert_used);
        int loads = 0;
        for (int e : ord) {
            const double w = std::min(2.0, 0.25 + 8.0 * cnt[(size_t)e] / ntok);
            const bool load = loads < opt_.tail_warm;
            ecache_->warm((int)il, e, w, load);
            loads += load;
            ++nw;
        }
        ++nl;
    }
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "expert cache: warmed %d experts over %d layers from the prompt's last %d tokens (--tail-warm %d)\n", nw, nl,
                     opt_.tail_tokens, opt_.tail_warm);
    }
}

// round 55: the gap between server requests. Missing experts are read into the OS file cache
// (F_RDADVISE / WILLNEED), so the next prompt's misses cost a copy instead of an SSD read. Nothing
// here touches the model state or the slots, so outputs cannot change.
void CpuModel::idle_begin() {
    idle_end();
    if (opt_.idle_advise_mb <= 0 || !ecache_ || !opt_.page_cache || prof_.empty()) return;
    const int E = cfg_.n_expert;
    std::vector<std::pair<float, int>> sc;
    for (size_t i = 0; i < prof_.size(); ++i)
        if (prof_[i] > 0) sc.push_back({prof_[i], (int)i});
    for (auto& p : prof_) p *= 0.5f;  // older prompts count half per request
    std::sort(sc.begin(), sc.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
    std::vector<std::pair<int, int>> order;
    order.reserve(sc.size());
    for (auto& p : sc) order.push_back({p.second / E, p.second % E});
    {
        std::lock_guard<std::mutex> g(idle_m_);
        idle_stop_ = false;
    }
    idle_th_ = std::thread(&CpuModel::idle_run, this, std::move(order), (uint64_t)opt_.idle_advise_mb << 20);
}

void CpuModel::idle_end() {
    if (!idle_th_.joinable()) return;
    {
        std::lock_guard<std::mutex> g(idle_m_);
        idle_stop_ = true;
    }
    idle_cv_.notify_all();
    idle_th_.join();
}

void CpuModel::idle_run(std::vector<std::pair<int, int>> order, uint64_t budget) {
    // paced: about 96 MB per step, then a pause, so the SSD queue stays short and a request that
    // arrives meets at most one step of advice ahead of its own reads
    const uint64_t step = 96ull << 20;
    uint64_t done = 0, since = 0;
    int n = 0;
    uint64_t miss0 = 0, cach0 = 0;
    const auto tc0 = std::chrono::steady_clock::now();
    ecache_->missing_cached(&miss0, &cach0);  // before: how much of the slot misses the OS already holds
    const double scan_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    for (auto& le : order) {
        if (done >= budget) break;
        {
            std::unique_lock<std::mutex> g(idle_m_);
            if (idle_stop_) break;
            if (since >= step) {
                if (idle_cv_.wait_for(g, std::chrono::milliseconds(35), [&] { return idle_stop_; })) break;
                since = 0;
            }
        }
        if (ecache_->resident(le.first, le.second)) continue;
        const uint64_t b = ecache_->advise(le.first, le.second);
        done += b;
        since += b;
        ++n;
    }
    idle_advised_bytes += done;
    const bool stopped = [&] { std::lock_guard<std::mutex> g(idle_m_); return idle_stop_; }();
    uint64_t miss1 = 0, cach1 = 0;
    if (!stopped) {  // after: wait a little for the reads, then look again (a diagnostic only)
        std::unique_lock<std::mutex> g(idle_m_);
        idle_cv_.wait_for(g, std::chrono::milliseconds(300), [&] { return idle_stop_; });
    }
    if (!stopped) ecache_->missing_cached(&miss1, &cach1);
    std::fprintf(stderr, "idle read-ahead: experts not in a slot %.0f MB, in the OS file cache %.0f MB before (scan %.3fs); asked %d experts, %.0f MB (--idle-advise-mb %d)%s",
                 miss0 / 1048576.0, cach0 / 1048576.0, scan_s, n, (double)done / 1048576.0, opt_.idle_advise_mb, stopped ? ", stopped by a request\n" : "");
    if (!stopped) std::fprintf(stderr, "; in the OS file cache after %.0f MB\n", cach1 / 1048576.0);
}

}  // namespace qe
