// Forward pass on a Device. Original code.
//
// One token: host writes the embedding row and the rotary table, then queues every layer's kernels.
// The only device round trip inside a token is at each MoE router: the host reads the chosen
// expert ids, makes sure those experts sit in the slot cache, and writes their slot offsets for
// the expert GEMVs. Everything else (norms, attention, delta-net, shared expert) stays queued.
#include "gpu_model.h"
#include <random>
#include "io_pool.h"
#include "quant.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sys/mman.h>

namespace qe {

// host mirrors of the kernel argument structs (src/kernels.metal)
struct GemvArgsH { uint32_t nrows, ncols; uint64_t row_bytes, w_stride; uint32_t x_stride, y_stride; };
struct NormArgsH { uint32_t n, nrows; float eps, add; uint32_t has_w, stride; };
struct RopeArgsH { uint32_t nheads, hd, rd, neox, row_stride; };
struct KvArgsH { uint32_t nkv, hd, hdv, pos; };
struct AttnArgsH { uint32_t nh, nkv, hd, hdv, T, chunk; float scale; uint32_t q_stride; };
struct CombArgsH { uint32_t nh, hdv, nch, has_gate, gate_stride; };
struct DnArgsH { uint32_t nk, dk, nv, dv, kconv, layout, ba_grouped, vhead_interleave, a_is_log, has_conv_bias; };
struct TopkArgsH { uint32_t n, k, mode; };
struct SwArgsH { uint32_t ff, gstride, n; };
struct MixArgsH { uint32_t d, k, accumulate; };
struct SeqArgsH { uint32_t nt, x_stride, y_stride, pos0; };
struct CombSeqH { uint32_t nt, T0, chunk, nchs, gate_tok_stride, out_tok_stride; };
struct FlashArgsH { uint32_t mode, nsg; };
struct QsaMapH { uint32_t n4, tail0, bs; };
struct QsaArgsH { uint32_t dim, bs, b0, pos0, nt, rd, roff, neox, ln; float eps, add; uint32_t nb, k, nhi; };
static_assert(sizeof(GemvArgsH) == 32, "GemvArgs layout");
static_assert(sizeof(DnArgsH) == 40, "DnArgs layout");


GpuModel::~GpuModel() {
    idle_end();
    if (arena_host_) munmap(arena_host_, arena_bytes_);
}

void GpuModel::dev_more(double* gap, uint64_t* bufs, uint64_t* syncs_out) const {
    *gap = dev_ ? dev_->gap_s : 0;
    *bufs = dev_ ? dev_->bufs_done : 0;
    *syncs_out = syncs;
}

void GpuModel::dev_totals(double* busy, double* wait) const {
    *busy = dev_ ? dev_->gpu_s : 0;
    *wait = dev_ ? dev_->wait_s : 0;
}

// the register-resident attention kernel holds up to 8 heads x 256 dims per lane set
bool GpuModel::flash_ok() const {
    const ArchConfig& c = cfg_;
    const int nkv = std::max(1, c.n_head_kv);
    return gopt_.flash_attn && c.n_head % nkv == 0 && c.n_head / nkv <= 8 && c.hd_k <= 256 && c.hd_v <= 256 &&
           dev_->has_kernel("attn_flash");
}

// matrix-unit prompt attention: compile-time head dims, at most 8 query heads per kv head
std::string GpuModel::mma_kernel() const {
    const ArchConfig& c = cfg_;
    const int nkv = std::max(1, c.n_head_kv);
    if (gopt_.mma_attn != 4 && gopt_.mma_attn != 8) return "";
    if (c.n_head % nkv != 0 || c.n_head / nkv > 8 || c.hd_k != c.hd_v) return "";
    if (c.hd_k != 256 && c.hd_k != 128 && c.hd_k != 64 && c.hd_k != 16) return "";
    // 8 tokens per threadgroup needs 256 threads; fall back to 4 when the compiled kernel allows fewer
    for (int nsg = gopt_.mma_attn; nsg >= 4; nsg -= 4) {
        const std::string n = "attn_mma" + std::to_string(nsg) + "_" + std::to_string(c.hd_k);
        if (dev_->has_kernel(n) && dev_->max_threads(n) >= (uint32_t)(32 * nsg)) return n;
    }
    return "";
}

// rows = output rows of all matrices in the launch together
std::string GpuModel::gemv_name(uint32_t type, uint32_t ncols, uint64_t rows) const {
    const bool few = gopt_.gemv1_rows > 0 && rows < (uint64_t)gopt_.gemv1_rows;
    if (type == T_IQ4_XS && gopt_.fast_iq4xs && ncols % 256 == 0 && dev_->has_kernel("gemv_iq4_xs_fast_r4"))
        return "gemv_iq4_xs_fast_r4";
    if (type == T_Q6_K && gopt_.fast_q6k && ncols % 256 == 0) {
        const char* k = few ? "gemv_q6_k_fast_r2" : "gemv_q6_k_fast_r4";
        if (dev_->has_kernel(k)) return k;
    }
    if (type == T_Q8_0 && gopt_.fast_q8) {
        const char* k = few ? "gemv_q8_0_fast_r1" : "gemv_q8_0_fast_r4";
        if (dev_->has_kernel(k)) return k;
    }
    std::string tn;
    for (const char* p = qname(type); *p; ++p) tn += (char)std::tolower((unsigned char)*p);
    if (few && gopt_.gemv1_split && ncols % 32 == 0 && ncols <= 32768 && dev_->has_kernel("gemv1s_" + tn)) return "gemv1s_" + tn;
    if (few && dev_->has_kernel("gemv1_" + tn)) return "gemv1_" + tn;
    return "gemv_" + tn;
}

GpuModel::W GpuModel::add_weight(const GTensor* t, bool as_vec, int as_type) {
    W w;
    if (!t) return w;
    w.t = t;
    w.cols = t->ne[0];
    w.rows = t->nelements() / t->ne[0];
    w.type = as_type >= 0 ? (uint32_t)as_type : as_vec ? (uint32_t)T_F32 : t->type;
    w.row_bytes = qrow_bytes(w.type, w.cols);
    w.off = arena_bytes_;  // during the sizing pass: running total
    arena_bytes_ = align_up(arena_bytes_ + w.row_bytes * (uint64_t)w.rows, 256);
    w.slot = (int)offs_host_.size();
    offs_host_.push_back(w.off);
    return w;
}

GpuModel::GrW GpuModel::add_gr(const GTensor* norm, const GTensor* down, const GTensor* up) {
    GrW g;
    if (!norm || !down || !up) return g;
    g.norm = add_weight(norm, true);
    g.down = add_weight(down, false);
    g.up = add_weight(up, false);
    g.add = zero_centred(norm) ? 1.0f : 0.0f;
    return g;
}

bool GpuModel::load_gpu(const std::string& path, const CpuOptions& o, const GpuOptions& g, Device* dev, std::string* err) {
    gopt_ = g;  // before load: the automatic cache size subtracts the prefill workspace
    eg_readers_ = g.eg_readers;
    if (!load(path, o, err)) return false;
    dev_ = dev;
    const ArchConfig& c = cfg_;
    const bool want_dev_gr = c.hc_n > 1 && c.gr() && g.dev_gr;
    if (!o.kv_q8) { *err = "GPU path needs the 8-bit KV cache"; return false; }
    if (c.cpu_only_opts()) { *err = "dn_beta / dn_qscale / dn_l2 variants run on the CPU engine only (drop --gpu)"; return false; }
    if (c.dbg_layers >= 0 || c.dbg_skip || !c.dbg_drop.empty()) { *err = "debug_layers / debug_skip / debug_drop run on the CPU engine only (drop --gpu)"; return false; }
    if (c.n_head_kv > 0 && c.n_head / c.n_head_kv > 16) { *err = "GPU attention supports at most 16 query heads per KV head"; return false; }
    // the CPU state is not used on this path
    for (auto& s : ds_) { std::vector<float>().swap(s.conv); std::vector<float>().swap(s.S); }

    // ---- resident weights: sizing pass, then one page-aligned arena filled with pread
    auto vecw = [&](const LayerDesc& L, const char* r) { return add_weight(L.get(r), true); };
    auto matw = [&](const LayerDesc& L, const char* r) { return add_weight(L.get(r), false); };
    lw_.resize(c.n_layer);
    for (const LayerDesc& L : c.layers) {
        LayerW& w = lw_[L.il];
        w.attn_norm = vecw(L, "attn_norm"); w.ffn_norm = vecw(L, "ffn_norm");
        w.wq = matw(L, "wq"); w.wk = matw(L, "wk"); w.wv = matw(L, "wv"); w.wo = matw(L, "wo");
        w.q_norm = vecw(L, "q_norm"); w.k_norm = vecw(L, "k_norm");
        w.qkv = matw(L, "ssm_qkv"); w.qkvz = matw(L, "ssm_qkvz"); w.z = matw(L, "ssm_z");
        if (!w.qkv && !w.qkvz && L.has("ssm_qkvz_flat")) { w.qkv = matw(L, "ssm_qkvz_flat"); w.qkvz_flat = true; qkvz_flat_ = true; }
        w.ba = matw(L, "ssm_ba"); w.beta = matw(L, "ssm_beta"); w.alpha = matw(L, "ssm_alpha");
        w.conv = vecw(L, "ssm_conv"); w.conv_b = vecw(L, "ssm_conv_b"); w.dt = vecw(L, "ssm_dt"); w.a = vecw(L, "ssm_a");
        w.ssm_norm = vecw(L, "ssm_norm"); w.ssm_out = matw(L, "ssm_out");
        w.router = matw(L, "router");
        // round 50: the routers are stored as F32 but hold bf16 values in this model; a bf16 copy halves
        // the decode router reads (this layer's router and the next layer's guess, about 170 MB a token).
        // The bf16 and f32 GEMV kernels add the same products in the same order and bf16 -> float is
        // exact, so the logits are bit-identical; the copy is dropped at load if any value is not exact.
        if (g.router_bf16 && w.router && w.router.t->type == T_F32 && w.router.cols % 32 == 0)
            w.router16 = add_weight(w.router.t, false, (int)T_BF16);
        w.sh_gate = matw(L, "sh_gate"); w.sh_up = matw(L, "sh_up"); w.sh_down = matw(L, "sh_down");
        w.sh_gate_inp = vecw(L, "sh_gate_inp");
        w.ffn_gate = matw(L, "ffn_gate"); w.ffn_up = matw(L, "ffn_up"); w.ffn_down = matw(L, "ffn_down");
        if (qsa_at(L.il)) {  // round 40 sparse attention picker
            w.iq = matw(L, "idx_q"); w.ik = matw(L, "idx_k"); w.iqn = vecw(L, "idx_q_norm"); w.ikn = vecw(L, "idx_k_norm");
            w.iq_add = qsa_plus_one(L.get("idx_q_norm")) ? 1.0f : 0.0f;
            w.ik_add = qsa_plus_one(L.get("idx_k_norm")) ? 1.0f : 0.0f;
        }
        if (L.kind == LayerKind::DELTA_NET && !w.ssm_norm) { *err = "delta-net layer without ssm_norm"; return false; }
        if (want_dev_gr) {
            w.gr_attn = add_gr(L.get("hc_attn_norm"), L.get("hc_attn_down"), L.get("hc_attn_up"));
            w.gr_ffn = add_gr(L.get("hc_ffn_norm"), L.get("hc_ffn_down"), L.get("hc_ffn_up"));
            if (c.engram() && engram_at(L.il)) { w.eg_key = matw(L, "eg_key"); w.eg_value = matw(L, "eg_value"); }
        }
        if (L.moe()) {
            const GTensor* tg = L.get("exp_gate");
            const GTensor* tgu = L.get("exp_gate_up");
            const GTensor* td = L.get("exp_down");
            w.fused_gu = tgu != nullptr;
            const GTensor* tin = tgu ? tgu : tg;
            w.eg_type = tin->type;
            w.eu_type = tgu ? tgu->type : L.get("exp_up")->type;
            w.ed_type = td->type;
            w.eg_rb = qrow_bytes(tin->type, tin->ne[0]);
            w.ed_rb = qrow_bytes(td->type, td->ne[0]);
            if (!ecache_) {
                // no slot cache: experts stay in the arena (small models and tests)
                const char* roles[4] = {"exp_gate", "exp_up", "exp_gate_up", "exp_down"};
                for (int p = 0; p < 4; ++p)
                    if (const GTensor* t = L.get(roles[p])) {
                        W e = add_weight(t, false);
                        w.exp_arena_off[p] = e.off;
                        w.exp_stride[p] = t->nbytes / c.n_expert;
                    }
                experts_resident_ = true;
            }
        }
    }
    out_norm_ = add_weight(c.gt("out_norm"), true);
    output_ = add_weight(c.gt("output"), false);
    if (want_dev_gr) {
        gr_out_ = add_gr(c.gt("hc_out_norm"), c.gt("hc_out_down"), c.gt("hc_out_up"));
        dev_gr_ = (bool)gr_out_;
        for (const LayerW& w : lw_) dev_gr_ = dev_gr_ && w.gr_attn && w.gr_ffn;
        // the GEMV kernels need input lengths in whole 32-value blocks
        auto ok32 = [](const GrW& g) { return g.down.cols % 32 == 0 && g.up.cols % 32 == 0; };
        if (dev_gr_) {
            bool ok = ok32(gr_out_);
            for (const LayerW& w : lw_) ok = ok && ok32(w.gr_attn) && ok32(w.gr_ffn);
            if (!ok) {
                std::fprintf(stderr, "gpu: gated-residual rank is not a multiple of 32; its math stays on the CPU\n");
                dev_gr_ = false;
            }
        }
    }
    if (dev_gr_ && c.engram()) {
        dev_eg_ = engram_dim() % 32 == 0;
        for (const LayerDesc& L : c.layers)
            if (engram_at(L.il)) dev_eg_ = dev_eg_ && lw_[L.il].eg_key && lw_[L.il].eg_value;
    }
    if (dev_gr_)
        std::fprintf(stderr, "gpu: gated-residual math on the device (%d streams)%s\n", c.hc_n,
                     !c.engram() ? "" : dev_eg_ ? "; n-gram key/value projections on the device, its gate on the CPU (one sync at its layer)"
                                               : "; n-gram memory on the CPU (one sync at its layer)");
    else if (c.hc_n > 1 || ple_on())
        std::fprintf(stderr, "gpu: hyper-connection / per-layer-embedding math runs on the CPU between device steps "
                             "(extra syncs per layer)\n");
    arena_bytes_ = align_up(arena_bytes_, 16384);
    void* mem = mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) { *err = "cannot allocate the weight arena"; return false; }
    arena_host_ = (uint8_t*)mem;
    {
        FileSet fs;
        if (!fs.open(file_.shard_paths(), true)) { *err = "cannot open the model files"; return false; }
        std::vector<uint8_t> tmp;
        auto fill = [&](const W& w) {
            if (!w) return;
            if (w.type == w.t->type) {
                QE_CHECK(fs.pread(arena_host_ + w.off, w.t->nbytes, w.t->file_offset), "read %s", w.t->name.c_str());
            } else {
                tmp.resize(w.t->nbytes);
                QE_CHECK(fs.pread(tmp.data(), w.t->nbytes, w.t->file_offset), "read %s", w.t->name.c_str());
                dequant_row(w.t->type, tmp.data(), (float*)(arena_host_ + w.off), w.t->nelements());
            }
        };
        for (const LayerW& w : lw_)
            for (const W* p : {&w.attn_norm, &w.ffn_norm, &w.wq, &w.wk, &w.wv, &w.wo, &w.q_norm, &w.k_norm, &w.qkv, &w.qkvz, &w.z, &w.ba,
                               &w.beta, &w.alpha, &w.conv, &w.conv_b, &w.dt, &w.a, &w.ssm_norm, &w.ssm_out, &w.router, &w.sh_gate,
                               &w.sh_up, &w.sh_down, &w.sh_gate_inp, &w.ffn_gate, &w.ffn_up, &w.ffn_down})
                fill(*p);
        for (const LayerW& w : lw_)
            for (const GrW* g : {&w.gr_attn, &w.gr_ffn}) { fill(g->norm); fill(g->down); fill(g->up); }
        for (const LayerW& w : lw_) { fill(w.eg_key); fill(w.eg_value); fill(w.iq); fill(w.ik); fill(w.iqn); fill(w.ikn); }
        fill(gr_out_.norm); fill(gr_out_.down); fill(gr_out_.up);
        if (experts_resident_)
            for (const LayerDesc& L : c.layers)
                if (L.moe())
                    for (const char* r : {"exp_gate", "exp_up", "exp_gate_up", "exp_down"})
                        if (const GTensor* t = L.get(r)) {
                            const int p = std::string(r) == "exp_gate" ? 0 : std::string(r) == "exp_up" ? 1 : std::string(r) == "exp_gate_up" ? 2 : 3;
                            QE_CHECK(fs.pread(arena_host_ + lw_[L.il].exp_arena_off[p], t->nbytes, t->file_offset), "read %s",
                                     t->name.c_str());
                        }
        // bf16 decode copies of the F32 routers (round 50), kept only if every value converts exactly
        router16_ok_ = false;
        bool any16 = false, exact = true;
        uint64_t b16 = 0;
        for (const LayerW& w : lw_) {
            if (!w.router16) continue;
            any16 = true;
            const GTensor* t = w.router16.t;
            tmp.resize(t->nbytes);
            QE_CHECK(fs.pread(tmp.data(), t->nbytes, t->file_offset), "read %s", t->name.c_str());
            const uint32_t* src = (const uint32_t*)tmp.data();
            uint16_t* dst = (uint16_t*)(arena_host_ + w.router16.off);
            const size_t n = (size_t)t->nelements();
            for (size_t i = 0; i < n; ++i) {
                if (src[i] & 0xffffu) exact = false;
                dst[i] = (uint16_t)(src[i] >> 16);
            }
            b16 += (uint64_t)n * 2;
        }
        if (any16) {
            router16_ok_ = exact;
            if (exact) std::fprintf(stderr, "gpu: decode routers read as bf16 (exact copies of the F32 routers, %.0f MB)\n", b16 / 1e6);
            else std::fprintf(stderr, "gpu: routers are not bf16-exact; decode keeps the F32 routers\n");
        }
        fill(out_norm_);
        fill(output_);
        // token embeddings are read one row per token (see forward); keep a file handle for that
    }
    arena_ = dev_->wrap(arena_host_, arena_bytes_);
    offs_tab_ = dev_->alloc(offs_host_.size() * 8);
    std::memcpy(offs_tab_.host, offs_host_.data(), offs_host_.size() * 8);
    if (ecache_) ecache_buf_ = dev_->wrap(ecache_mem_, ecache_bytes_);
    if (g.pair_gemv > 0) {
        // offsets for launches that run several same-shaped matrices on one input (grid z)
        const auto same = [](const W& a, const W& b) { return a && b && a.type == b.type && a.cols == b.cols && a.rows == b.rows && a.row_bytes == b.row_bytes; };
        pair_offs_ = dev_->alloc((size_t)c.n_layer * 5 * 8);
        uint64_t* po = pair_offs_.as<uint64_t>();
        pair_router_.assign((size_t)c.n_layer, 1);
        pair_shared_.assign((size_t)c.n_layer, 0);
        auto rw = [&](int il) -> const W& { return router16_ok_ && lw_[il].router16 ? lw_[il].router16 : lw_[il].router; };
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerW& w = lw_[il];
            uint64_t* e = po + (size_t)il * 5;
            for (int k = 0; k < 5; ++k) e[k] = ~0ull;
            if (c.layers[il].moe() && w.router) {
                e[0] = rw(il).off;
                const int nl = next_moe_layer(il), nl2 = nl >= 0 ? next_moe_layer(nl) : -1;
                if (nl >= 0 && same(rw(il), rw(nl))) {
                    e[1] = rw(nl).off;
                    pair_router_[(size_t)il] = 2;
                    if (nl2 >= 0 && same(rw(il), rw(nl2))) { e[2] = rw(nl2).off; pair_router_[(size_t)il] = 3; }
                }
            }
            if (same(w.sh_gate, w.sh_up)) { e[3] = w.sh_gate.off; e[4] = w.sh_up.off; pair_shared_[(size_t)il] = 1; }
        }
        std::fprintf(stderr, "gpu: routers and shared gate/up run as shared-input launches in decode\n");
    }

    // ---- state and activations
    const int d = c.n_embd, nh = c.n_head, nkv = c.n_head_kv, hd = c.hd_k, hdv = c.hd_v;
    const int nk = c.ssm_nk, nv = c.ssm_nv, dk = c.ssm_dk, dv = c.ssm_dv, K = c.ssm_conv;
    const int conv_dim = 2 * nk * dk + nv * dv;
    const int nctx = o.n_ctx;
    kc_.resize(c.n_layer); vc_.resize(c.n_layer); ks_.resize(c.n_layer); vs_.resize(c.n_layer);
    conv_.resize(c.n_layer); S_.resize(c.n_layer);
    int64_t max_q = d, max_proj = 1, max_ff = 1;
    for (const LayerDesc& L : c.layers) {
        const LayerW& w = lw_[L.il];
        if (L.kind == LayerKind::FULL_ATTN) {
            kc_[L.il] = dev_->alloc((size_t)nctx * nkv * hd);
            vc_[L.il] = dev_->alloc((size_t)nctx * nkv * hdv);
            ks_[L.il] = dev_->alloc((size_t)nctx * nkv * 4);
            vs_[L.il] = dev_->alloc((size_t)nctx * nkv * 4);
            state_bytes_ += (size_t)nctx * nkv * (hd + hdv + 8);
            max_q = std::max<int64_t>(max_q, w.wq.rows);
            if (qsa_at(L.il)) {  // pooled indexer keys, one per finished block, and the raw keys of the open block
                if (ipool_.empty()) { ipool_.resize(c.n_layer); iring_.resize(c.n_layer); }
                const size_t bs = (size_t)qsa_bs(L.il), dim = (size_t)c.idx_dim;
                ipool_[L.il] = dev_->alloc(((size_t)nctx / bs + 1) * dim * 4);
                iring_[L.il] = dev_->alloc(bs * dim * 4);
                state_bytes_ += ((size_t)nctx / bs + 1 + bs) * dim * 4;
                qsa_dev_ = true;
            }
        } else {
            conv_[L.il] = dev_->alloc((size_t)std::max(1, K - 1) * conv_dim * 4);
            S_[L.il] = dev_->alloc((size_t)nv * dk * dv * 4);
            state_bytes_ += (size_t)((K - 1) * conv_dim + nv * dk * dv) * 4;
            if (w.qkvz) max_proj = std::max<int64_t>(max_proj, w.qkvz.rows);
            if (w.qkv) max_proj = std::max<int64_t>(max_proj, w.qkv.rows);
        }
        if (L.moe()) {
            const GTensor* tin = L.get(w.fused_gu ? "exp_gate_up" : "exp_gate");
            max_ff = std::max<int64_t>(max_ff, w.fused_gu ? tin->ne[1] / 2 : tin->ne[1]);
        }
        if (w.sh_gate) max_ff = std::max<int64_t>(max_ff, w.sh_gate.rows);
        if (w.ffn_gate) max_ff = std::max<int64_t>(max_ff, w.ffn_gate.rows);
    }
    const int topk = std::max(1, c.n_expert_used), E = std::max(1, c.n_expert);
    max_chunks_ = (nctx + g.attn_chunk - 1) / g.attn_chunk;
    x_ = dev_->alloc(d * 4); a_ = dev_->alloc(d * 4); t_ = dev_->alloc(d * 4); b_ = dev_->alloc(d * 4);
    if (dev_gr_) {
        int64_t rows = gr_out_.down.rows, R = gr_out_.up.cols;
        for (const LayerW& w : lw_)
            for (const GrW* g : {&w.gr_attn, &w.gr_ffn}) { rows = std::max(rows, g->down.rows); R = std::max(R, g->up.cols); }
        const size_t nd = (size_t)c.hc_n * d;
        H_ = dev_->alloc(nd * 4); XN_ = dev_->alloc(nd * 4); G_ = dev_->alloc(nd * 4);
        DW_ = dev_->alloc((size_t)rows * 4); R_ = dev_->alloc((size_t)R * 4); WG_ = dev_->alloc((size_t)c.hc_n * 4 + 4);
        gr_rows_ = (uint32_t)rows;
        gr_rank_ = (uint32_t)R;
        if (dev_eg_) { EGE_ = dev_->alloc((size_t)engram_dim() * 4); EGK_ = dev_->alloc(nd * 4); EGV_ = dev_->alloc((size_t)d * 4); }
    }
    qf_ = dev_->alloc(max_q * 4); k_ = dev_->alloc((size_t)nkv * hd * 4 + 4); v_ = dev_->alloc((size_t)nkv * hdv * 4 + 4);
    o_ = dev_->alloc((size_t)nh * hdv * 4 + 4);
    po_ = dev_->alloc((size_t)nh * max_chunks_ * hdv * 4 + 4);
    pml_ = dev_->alloc((size_t)nh * max_chunks_ * 2 * 4 + 4);
    cs_ = dev_->alloc((size_t)std::max(1, c.rope_dims) * 4);
    if (qsa_dev_) {
        const size_t dim = (size_t)c.idx_dim, nhi = (size_t)c.idx_heads, rd = (size_t)std::max(2, qsa_rd());
        int bmin = 1 << 30;
        for (const LayerDesc& L : c.layers) if (qsa_at(L.il)) bmin = std::min(bmin, qsa_bs(L.il));
        const size_t nb = (size_t)nctx / bmin + 1;
        iq_ = dev_->alloc(nhi * dim * 4); ik_ = dev_->alloc(dim * 4); isc_ = dev_->alloc(nb * 4);
        isel_ = dev_->alloc(((size_t)qsa_keep() / bmin + 1) * 4); qcs_ = dev_->alloc(rd * 4);
        // cos/sin per block position, worked out in double once (same angles as the host picker)
        bcs_ = dev_->alloc(nb * rd * 4);
        for (const LayerDesc& L : c.layers) {
            if (!qsa_at(L.il)) continue;
            const int bs = qsa_bs(L.il);
            float* t = bcs_.as<float>();
            for (size_t b = 0; b < nb; ++b) {
                const double p = (double)b * bs + ((opt_.qsa_var & 8) ? bs - 1 : 0);
                for (size_t i = 0; i < rd / 2; ++i) {
                    const double th = p * std::pow((double)c.rope_base, -2.0 * (double)i / (double)rd);
                    t[b * rd + i] = (float)std::cos(th); t[b * rd + rd / 2 + i] = (float)std::sin(th);
                }
            }
            break;  // every picker layer shares the block size of the first (checked below)
        }
        for (const LayerDesc& L : c.layers)
            if (qsa_at(L.il) && qsa_bs(L.il) != bmin) { if (err) *err = "qsa: mixed block sizes"; return false; }
        std::fprintf(stderr, "gpu: sparse attention picker on: %d keys per layer past %d, blocks of %d\n", qsa_keep(), qsa_keep(), bmin);
    }
    dproj_ = dev_->alloc(max_proj * 4); dx_ = dev_->alloc((size_t)conv_dim * 4 + 4); dz_ = dev_->alloc((size_t)nv * dv * 4 + 4);
    dba_ = dev_->alloc((size_t)2 * nv * 4 + 4); dy_ = dev_->alloc((size_t)conv_dim * 4 + 4);
    do_ = dev_->alloc((size_t)nv * dv * 4 + 4); do2_ = dev_->alloc((size_t)nv * dv * 4 + 4);
    logits_buf_ = dev_->alloc((size_t)output_.rows * 4);
    rids_ = dev_->alloc((size_t)c.n_layer * topk * 4); rwts_ = dev_->alloc((size_t)c.n_layer * topk * 4);
    pred_logits_ = dev_->alloc((size_t)3 * E * 4);  // this layer, next MoE layer guess, the one after (--prefetch2)
    eoffs_ = dev_->alloc((size_t)c.n_layer * 3 * topk * 8);
    eoffs2_ = dev_->alloc((size_t)c.n_layer * 3 * topk * 8);
    // one row more than the routed experts: the shared expert's own scratch (it runs alongside them)
    hg_ = dev_->alloc((size_t)(topk + 1) * 2 * max_ff * 4); hu_ = dev_->alloc((size_t)(topk + 1) * max_ff * 4);
    hs_ = dev_->alloc((size_t)(topk + 1) * max_ff * 4); max_ff_ = (uint32_t)max_ff;
    rperm_ = dev_->alloc((size_t)c.n_layer * topk * 4); ys_ = dev_->alloc((size_t)(topk + 1) * d * 4); sgl_ = dev_->alloc(16);
    // prefill workspace: rows for one prompt chunk (pages are committed when first touched)
    pchunk_ = std::max(0, std::min(g.prefill_chunk, nctx));
    if (pchunk_ > 1) {
        const size_t P = (size_t)pchunk_;
        // MoE rows: a whole MoE group of a layer-major span when that is on, else one chunk
        moe_span_ = 0;
        if (dev_gr_ && g.super_chunk > pchunk_ && g.moe_span > pchunk_) {
            const int sup = (int)std::min<int64_t>(g.super_chunk / (int64_t)P * (int64_t)P, nctx);
            moe_span_ = std::min(g.moe_span / pchunk_ * pchunk_, sup);
            if (moe_span_ <= pchunk_) moe_span_ = 0;
        }
        const size_t PM = moe_span_ > 0 ? (size_t)moe_span_ : P, PK = PM * topk;
        int64_t qrow = 1;
        for (const LayerDesc& L : c.layers) if (L.kind == LayerKind::FULL_ATTN) qrow = std::max<int64_t>(qrow, lw_[L.il].wq.rows);
        PX_ = dev_->alloc(P * d * 4); PA_ = dev_->alloc(P * d * 4); PB_ = dev_->alloc(PM * d * 4); PT_ = dev_->alloc(PM * d * 4);
        PQ_ = dev_->alloc(P * qrow * 4); PK_ = dev_->alloc(P * nkv * hd * 4 + 4); PV_ = dev_->alloc(P * nkv * hdv * 4 + 4);
        PO_ = dev_->alloc(P * nh * hdv * 4 + 4); PCS_ = dev_->alloc(P * std::max(1, c.rope_dims) * 4);
        PPROJ_ = dev_->alloc(P * max_proj * 4); PZ_ = dev_->alloc(P * nv * dv * 4 + 4); PBA_ = dev_->alloc(P * 2 * nv * 4 + 4);
        PO2_ = dev_->alloc(P * nv * dv * 4 + 4); PRL_ = dev_->alloc(PM * E * 4); PRLG_ = dev_->alloc((size_t)std::min<size_t>(PM, kGuessRows) * E * 4); PIDS_ = dev_->alloc(PK * 4);
        PWTS_ = dev_->alloc(PK * 4); PSG_ = dev_->alloc(PM * 4);
        PHG_ = dev_->alloc(PK * 2 * max_ff * 4); PHU_ = dev_->alloc(PK * max_ff * 4); PHS_ = dev_->alloc(PK * max_ff * 4);
        PYS_ = dev_->alloc((PK + PM) * d * 4);
        if (qsa_dev_) PIK_ = dev_->alloc(P * (size_t)c.idx_dim * 4);
        IDN_ = dev_->alloc(PK * 4); GD_ = dev_->alloc(16); GD1_ = dev_->alloc(16); GD1_.as<uint32_t>()[1] = 1; XT_ = dev_->alloc(PK * 4); XP_ = dev_->alloc(PK * 4);
        GRP_ = dev_->alloc((size_t)E * 8 + 8); GOFF_ = dev_->alloc((size_t)3 * E * 8 + 8);
        for (size_t i = 0; i < PK; ++i) IDN_.as<uint32_t>()[i] = (uint32_t)i;
        if (dev_gr_) {
            const size_t nd = (size_t)c.hc_n * d;
            PH_ = dev_->alloc(P * nd * 4); PXN_ = dev_->alloc(P * nd * 4); PG_ = dev_->alloc(P * nd * 4);
            PDW_ = dev_->alloc(P * gr_rows_ * 4); PR_ = dev_->alloc(P * gr_rank_ * 4); PWG_ = dev_->alloc(PM * c.hc_n * 4 + 4);  // write gates live from the MoE input to its residual step
            if (dev_eg_) {
                PEGE_ = dev_->alloc(P * engram_dim() * 4); PEGK_ = dev_->alloc(P * nd * 4); PEGV_ = dev_->alloc(P * d * 4);
            }
        }
        if (dev_gr_ && g.super_chunk > (int)P) {
            // layer-major super-chunks: the per-token state that lives across layers (streams), and the
            // host-written rows (rope, n-gram), for every token of the span; scratch stays chunk-sized
            super_ = (int)std::min<int64_t>(g.super_chunk / (int64_t)P * (int64_t)P, nctx);
            const size_t S = (size_t)super_, nd = (size_t)c.hc_n * d;
            HS_ = dev_->alloc(S * nd * 4);
            CSS_ = dev_->alloc(S * std::max(1, c.rope_dims) * 4);
            if (dev_eg_) EGS_ = dev_->alloc(S * engram_dim() * 4);
            GDS_ = dev_->alloc((S / P + 1) * 16);
            if (moe_span_ > 0) GDM_ = dev_->alloc((S / (size_t)moe_span_ + 1) * 16);
        }
        if (g.seq_kernels) {
            if (conv_dim > 0) PDX_ = dev_->alloc(P * (size_t)conv_dim * 4 + 4);
            if (nh > 0 && hdv > 0) {
                const int ach = (g.flash_attn || g.mma_attn) && g.flash_chunk > 0 ? std::min(seq_chunk_, g.flash_chunk) : seq_chunk_;
                const size_t maxch = (size_t)(nctx + ach - 1) / ach;
                const size_t per_tok = (size_t)nh * maxch * hdv * 4;
                size_t po_cap = (size_t)32 << 20;
                if (const char* e = std::getenv("QE_ATTN_PARTIAL_BYTES")) po_cap = (size_t)std::atoll(e);  // test hook
                const size_t po_bytes = std::max(per_tok, std::min(P * per_tok, po_cap));
                PPO_ = dev_->alloc(po_bytes);
                PPML_ = dev_->alloc(po_bytes / (size_t)hdv * 2 + 8);
                if (g.tensor_attn && hd == 256 && hdv == 256 && nh % std::max(1, nkv) == 0 && nh / std::max(1, nkv) <= 8) {
                    qh_tokens_ = (int)std::min<size_t>(P, 2048);
                    PQH_ = dev_->alloc((size_t)(qh_tokens_ + 8) * std::max(1, nkv) * 8 * hd * 2);  // + 8: attm3 groups of 8 tokens
                }
            }
        }
        double ws = 0;
        for (const DBuf* b : {&PX_, &PA_, &PB_, &PT_, &PQ_, &PK_, &PV_, &PO_, &PCS_, &PPROJ_, &PZ_, &PBA_, &PO2_, &PRL_, &PIDS_, &PWTS_,
                              &PSG_, &PHG_, &PHU_, &PHS_, &PYS_, &IDN_, &XT_, &XP_, &PDX_, &PPO_, &PPML_, &PH_, &PXN_, &PG_, &PDW_, &PR_, &PWG_, &PEGE_, &PEGK_, &PEGV_, &PIK_})
            ws += (double)b->bytes;
        std::fprintf(stderr, "gpu: layer-major prefill in chunks of %d tokens, workspace %.2f GB at most\n", pchunk_, ws / 1e9);
    }
    if (pchunk_ > 1 && (o.spec_k > 0 || g.tail_merge > 0)) {  // round 58: the tail pass needs one row
        plg_rows_ = std::min(pchunk_, std::max(1, o.spec_k + 1));
        PLG_ = dev_->alloc((size_t)plg_rows_ * output_.rows * 4);
    }
    std::fprintf(stderr, "gpu: %s, resident weights %.2f GB, state at n_ctx %d: %.2f GB\n", dev_->name().c_str(), arena_bytes_ / 1e9,
                 nctx, state_bytes_ / 1e9);
    return true;
}

// ---------------------------------------------------------------- launch helpers
void GpuModel::gemv_raw(uint32_t type, const DBuf& wbuf, const DBuf& offs, uint64_t offs_at, int nmat, uint32_t nrows,
                        uint32_t ncols, uint64_t row_bytes, uint32_t x_stride, uint32_t y_stride, const DBuf& x, uint64_t xoff,
                        const DBuf& y, uint64_t yoff, uint64_t name_rows) {
    Launch l;
    l.fn = gemv_name(type, ncols, name_rows ? name_rows : (uint64_t)nrows * (uint64_t)std::max(1, nmat));
    const bool fast = l.fn.find("_fast_r") != std::string::npos;
    const uint32_t NR = fast ? (uint32_t)(l.fn.back() - '0') : (l.fn.compare(0, 6, "gemv1_") == 0 ? 1 : 4),
                   SG = (uint32_t)std::max(1, gopt_.gemv_sg);
    GemvArgsH ga{nrows, ncols, row_bytes, 0, x_stride, y_stride};
    l.args = {B(wbuf), B(x, xoff), B(y, yoff), V(ga), B(offs, offs_at)};
    if (l.fn.compare(0, 15, "gemv_q8_0_fast_") == 0) {
        // all simdgroups of a threadgroup share NR rows and split the blocks (up to 8 ways, 16+ blocks each)
        const uint32_t nr = (uint32_t)(l.fn.back() - '0'), nblk = ncols / 32;
        const uint32_t sgs = std::max(1u, std::min(8u, nblk / 16));
        l.grid[0] = (nrows + nr - 1) / nr;
        l.grid[2] = (uint32_t)nmat;
        l.tg[0] = 32 * sgs;
        l.tg_mem = 4 * sgs * nr;
        dev_->launch(l);
        return;
    }
    if (l.fn.compare(0, 7, "gemv1s_") == 0) {
        // round 42: one row per threadgroup, its sub-blocks shared by up to 8 simdgroups (same sums as gemv1)
        const uint32_t nsub = ncols / 32, sgs = std::max(1u, std::min(8u, nsub / 32));
        l.grid[0] = nrows;
        l.grid[2] = (uint32_t)nmat;
        l.tg[0] = 32 * sgs;
        l.tg_mem = 4 * nsub;
        dev_->launch(l);
        return;
    }
    l.grid[0] = (nrows + NR * SG - 1) / (NR * SG);
    l.grid[2] = (uint32_t)nmat;
    l.tg[0] = 32 * SG;
    if (fast && type == T_IQ4_XS) l.tg_mem = 64;
    dev_->launch(l);
}

void GpuModel::gemv(const W& w, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff) {
    gemv_raw(w.type, arena_, offs_tab_, (uint64_t)w.slot * 8, 1, (uint32_t)w.rows, (uint32_t)w.cols, w.row_bytes, 0, 0, x, xoff, y, yoff);
}

// y row yi[t] = W x row xi[t] for every row of every group (see gemm_grp in kernels.metal)
void GpuModel::gemm_raw(uint32_t type, const DBuf& wbuf, View offs, View grp, View xi, View yi, int ngroups, uint32_t nrows,
                        uint32_t ncols, uint64_t row_bytes, uint32_t xs, uint32_t ys, View x, View y, int avg_tok, int max_tok) {
    Launch l;
    std::string tn;
    for (const char* p = qname(type); *p; ++p) tn += (char)std::tolower((unsigned char)*p);
    if (gopt_.tensor_gemm && gopt_.tensor_gemm2 > 0 && avg_tok >= gopt_.tensor_gemm2 && max_tok > 0 && ncols % 64 == 0 &&
        dev_->has_kernel("gemmm2_" + tn) && dev_->max_threads("gemmm2_" + tn) >= 256u) {
        // round 31: 64 weight rows x 128 tokens per threadgroup of 8 simdgroups
        GemvArgsH ga{nrows, ncols, row_bytes, 0, xs, ys};
        l.fn = "gemmm2_" + tn;
        l.args = {B(wbuf), B(*x.b, x.off), B(*y.b, y.off), V(ga), B(*offs.b, offs.off), B(*grp.b, grp.off), B(*xi.b, xi.off),
                  B(*yi.b, yi.off)};
        l.grid[0] = (nrows + 63) / 64;
        l.grid[1] = ((uint32_t)max_tok + 127) / 128;
        l.grid[2] = (uint32_t)ngroups;
        l.tg[0] = 256;
        l.tg_mem = 64 * 128 * 4;
        dev_->launch(l);
        if (std::find(tile_types_said_.begin(), tile_types_said_.end(), l.fn) == tile_types_said_.end()) {
            tile_types_said_.push_back(l.fn);
            std::fprintf(stderr, "gpu: tensor-op prefill GEMM %s in use (64 x 128 tiles)\n", l.fn.c_str());
        }
        return;
    }
    if (gopt_.tensor_gemm && avg_tok >= gopt_.tensor_gemm_min && max_tok > 0 && ncols % 64 == 0 &&
        dev_->has_kernel("gemmm_" + tn)) {
        // Metal 4 tensor-op tile: 64 weight rows x 64 tokens per threadgroup of 4 simdgroups
        GemvArgsH ga{nrows, ncols, row_bytes, 0, xs, ys};
        l.fn = "gemmm_" + tn;
        l.args = {B(wbuf), B(*x.b, x.off), B(*y.b, y.off), V(ga), B(*offs.b, offs.off), B(*grp.b, grp.off), B(*xi.b, xi.off),
                  B(*yi.b, yi.off)};
        l.grid[0] = (nrows + 63) / 64;
        l.grid[1] = ((uint32_t)max_tok + 63) / 64;
        l.grid[2] = (uint32_t)ngroups;
        l.tg[0] = 128;
        l.tg_mem = 64 * 64 * 4;
        dev_->launch(l);
        if (std::find(tile_types_said_.begin(), tile_types_said_.end(), l.fn) == tile_types_said_.end()) {
            tile_types_said_.push_back(l.fn);
            std::fprintf(stderr, "gpu: tensor-op prefill GEMM %s in use (64 x 64 tiles)\n", l.fn.c_str());
        }
        return;
    }
    if (tile_ok_ && gopt_.tile_gemm && avg_tok >= 8 && max_tok > 0 && ncols % 32 == 0 && dev_->has_kernel("gemmt_" + tn)) {
        // one TR x TC output tile per threadgroup; grid y covers the largest group (others exit early)
        GemvArgsH ga{nrows, ncols, row_bytes, 0, xs, ys};
        uint32_t TR = 32, TC = 32;
        const char* pre = "gemmt_";
        if (gopt_.tile_shape == 1 || (gopt_.tile_shape == 2 && avg_tok < 48)) { TR = 64; pre = "gemmt64_"; }
        else if (gopt_.tile_shape == 2) { TR = 64; TC = 64; pre = "gemmtw_"; }
        if (!dev_->has_kernel(pre + tn)) { TR = 32; TC = 32; pre = "gemmt_"; }
        l.fn = pre + tn;
        l.args = {B(wbuf), B(*x.b, x.off), B(*y.b, y.off), V(ga), B(*offs.b, offs.off), B(*grp.b, grp.off), B(*xi.b, xi.off),
                  B(*yi.b, yi.off)};
        l.grid[0] = (nrows + TR - 1) / TR;
        l.grid[1] = ((uint32_t)max_tok + TC - 1) / TC;
        l.grid[2] = (uint32_t)ngroups;
        l.tg[0] = 128;
        l.tg_mem = std::max(32 * (TR + TC), TR * TC) * 4;
        dev_->launch(l);
        if (std::find(tile_types_said_.begin(), tile_types_said_.end(), l.fn) == tile_types_said_.end()) {
            tile_types_said_.push_back(l.fn);
            std::fprintf(stderr, "gpu: tiled prefill GEMM %s in use (%u x %u tiles)\n", l.fn.c_str(), TR, TC);
        }
        return;
    }
    l.fn = "gemm_" + tn;
    // round 23: groups of a few tokens decode each weight once for up to 8 tokens
    if (gopt_.few_gemm && max_tok >= 2 && ncols % 32 == 0 && dev_->has_kernel("gemmn_" + tn)) l.fn = "gemmn_" + tn;
    const uint32_t NR = 4, SG = (uint32_t)std::max(1, gopt_.gemv_sg);
    GemvArgsH ga{nrows, ncols, row_bytes, 0, xs, ys};
    l.args = {B(wbuf), B(*x.b, x.off), B(*y.b, y.off), V(ga), B(*offs.b, offs.off), B(*grp.b, grp.off), B(*xi.b, xi.off),
              B(*yi.b, yi.off)};
    l.grid[0] = (nrows + NR * SG - 1) / (NR * SG);
    l.grid[2] = (uint32_t)ngroups;
    l.tg[0] = 32 * SG;
    dev_->launch(l);
}

// dense weight over the first nt rows of x (row stride xs floats) into y (row stride ys floats)
void GpuModel::gemm(const W& w, const DBuf& x, uint32_t xs, const DBuf& y, uint64_t yoff, uint32_t ys, int nt) {
    // the dense group in GD_ holds the row count of the current chunk
    gemm_raw(w.type, arena_, {&offs_tab_, (uint64_t)w.slot * 8}, {&GD_, 0}, {&IDN_, 0}, {&IDN_, 0}, 1, (uint32_t)w.rows,
             (uint32_t)w.cols, w.row_bytes, xs, ys, {&x, 0}, {&y, yoff}, nt, nt);
}

void GpuModel::norm_rows(const DBuf& x, uint64_t xoff, const W& w, const DBuf& y, uint64_t yoff, int n, int nrows, int stride,
                         bool plus_one) {
    Launch l;
    l.fn = "rms_norm_rows";
    NormArgsH na{(uint32_t)n, (uint32_t)nrows, cfg_.rms_eps, plus_one ? 1.0f : 0.0f, w ? 1u : 0u, (uint32_t)stride};
    l.args = {B(x, xoff), w ? B(arena_, w.off) : B(x, xoff), B(y, yoff), V(na)};
    l.grid[0] = (uint32_t)nrows;
    dev_->launch(l);
}

void GpuModel::add(const DBuf& x, const DBuf& y, int n, float s) {
    Launch l;
    l.fn = "add_scaled";
    l.args = {B(x), B(y), V(s)};
    l.grid[0] = (uint32_t)n;
    l.tg[0] = 256;
    l.by_threads = true;
    dev_->launch(l);
}

// gated-residual read on the device (mirrors CpuModel::gr_read): in = mixed sublayer input;
// write_gates: also leave the n write gates in WG_ for gr_post_dev
struct GrArgsH { uint32_t d, n, R, roff, woff, has_w; float dinv, rinv, eps, add; uint32_t dws; };
void GpuModel::gr_pre_dev(const GrW& g, const DBuf& in, bool write_gates, int nt) {
    const ArchConfig& c = cfg_;
    const int n = c.hc_n, d = c.n_embd;
    const int R = (int)g.up.cols, rows = (int)g.down.rows;
    const bool has_w = rows >= R + n;
    const float inv = 1.0f / (float)n;
    const bool ch = nt > 0;
    const int T = ch ? nt : 1;
    const DBuf &H = ch ? PH_ : H_, &XN = ch ? PXN_ : XN_, &DW = ch ? PDW_ : DW_, &Rb = ch ? PR_ : R_, &G = ch ? PG_ : G_,
               &WG = ch ? PWG_ : WG_;
    GrArgsH ga{(uint32_t)d, (uint32_t)n, (uint32_t)R, (uint32_t)((has_w && !c.hc_read_first) ? n : 0),
               (uint32_t)(c.hc_read_first ? R : 0), has_w ? 1u : 0u, c.hc_div ? inv : 1.0f,
               (write_gates ? c.gr_sum : c.out_sum) ? 1.0f : inv, c.rms_eps, g.add, (uint32_t)rows};
    if (post_pend_ && post_nt_ != nt) gr_flush_post();
    const bool wide = !ch && gopt_.wide_norm && dev_->has_kernel("gr_norm_w") && dev_->has_kernel("gr_post_norm_w");  // decode: 256 threads a row
    if (post_pend_) {
        Launch l;
        l.fn = wide ? "gr_post_norm_w" : "gr_post_norm";
        l.args = {B(H), B(arena_, g.norm.off), B(XN), V(ga), B(WG), B(*post_pend_)};
        l.grid[0] = (uint32_t)(n * T);
        if (wide) { l.tg[0] = 256; l.tg_mem = 32; }
        dev_->launch(l);
        post_pend_ = nullptr;
    } else {
        Launch l;
        l.fn = wide ? "gr_norm_w" : "gr_norm";
        l.args = {B(H), B(arena_, g.norm.off), B(XN), V(ga)};
        l.grid[0] = (uint32_t)(n * T);
        if (wide) { l.tg[0] = 256; l.tg_mem = 32; }
        dev_->launch(l);
    }
    if (ch) gemm(g.down, XN, (uint32_t)(n * d), DW, 0, (uint32_t)rows, nt);
    else gemv(g.down, XN, 0, DW, 0);
    // round 61: decode reads finish in one launch (silu gate, Q8_0 up GEMV and stream mix together)
    if (!ch && gopt_.gr_upmix > 0 && g.up.type == T_Q8_0 && gopt_.fast_q8 && n <= 8 && R % 32 == 0 &&
        (uint32_t)g.up.rows == (uint32_t)(n * d) && dev_->has_kernel("gr_upmix_q8")) {
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "gpu: gated-residual gate, up GEMV and mix run as one launch\n"); }
        const uint32_t nblk = (uint32_t)R / 32, sgs = std::max(1u, std::min(8u, nblk / 16));
        GemvArgsH gv{(uint32_t)g.up.rows, (uint32_t)R, g.up.row_bytes, 0, 0, 0};
        Launch l;
        l.fn = "gr_upmix_q8";
        l.args = {B(arena_), B(DW), B(XN), B(in), B(WG), V(ga), V(gv), B(offs_tab_, (uint64_t)g.up.slot * 8)};
        l.grid[0] = (uint32_t)d;
        l.tg[0] = 32 * sgs;
        l.tg_mem = 4 * sgs * 8;
        dev_->launch(l);
        return;
    }
    {
        Launch l;
        l.fn = "gr_gate";
        l.args = {B(DW), B(Rb), B(WG), V(ga)};
        l.grid[0] = (uint32_t)(R + n);
        l.grid[1] = (uint32_t)T;
        l.tg[0] = 64;
        l.by_threads = true;
        dev_->launch(l);
    }
    if (ch) gemm(g.up, Rb, (uint32_t)R, G, 0, (uint32_t)(n * d), nt);
    else gemv(g.up, Rb, 0, G, 0);
    {
        Launch l;
        l.fn = "gr_mix";
        l.args = {B(G), B(XN), B(in), V(ga)};
        l.grid[0] = (uint32_t)d;
        l.grid[1] = (uint32_t)T;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
    }
}

void GpuModel::gr_post_dev(const DBuf& out, int nt) {
    if (post_pend_) gr_flush_post();
    if (gopt_.fuse_gr && dev_->has_kernel("gr_post_norm")) {
        post_pend_ = &out;
        post_nt_ = nt;
        return;
    }
    post_pend_ = &out;
    post_nt_ = nt;
    gr_flush_post();
}

void GpuModel::gr_flush_post() {
    if (!post_pend_) return;
    const DBuf& out = *post_pend_;
    const int nt = post_nt_;
    post_pend_ = nullptr;
    const int n = cfg_.hc_n, d = cfg_.n_embd;
    GrArgsH ga{(uint32_t)d, (uint32_t)n, 0, 0, 0, 0, 1.0f, 1.0f, 0.0f, 0.0f, 0};
    Launch l;
    l.fn = "gr_post";
    l.args = {B(nt > 0 ? PH_ : H_), B(nt > 0 ? PWG_ : WG_), B(out), V(ga)};
    l.grid[0] = (uint32_t)(n * d);
    l.grid[1] = (uint32_t)std::max(1, nt);
    l.tg[0] = 256;
    l.by_threads = true;
    dev_->launch(l);
}

// n-gram memory with the key / value projections on the device: the table rows were gathered on the
// host when the token (or chunk) started; the gate and convolution run on the host per token, in order
void GpuModel::engram_dev(int il, const int32_t* toks, int pos0, int nt) {
    const LayerW& w = lw_[il];
    const int n = cfg_.hc_n, d = cfg_.n_embd, E = engram_dim();
    const bool ch = nt > 0;
    if (ch) {
        gemm(w.eg_key, PEGE_, (uint32_t)E, PEGK_, 0, (uint32_t)(n * d), nt);
        gemm(w.eg_value, PEGE_, (uint32_t)E, PEGV_, 0, (uint32_t)d, nt);
    } else {
        gemv(w.eg_key, EGE_, 0, EGK_, 0);
        gemv(w.eg_value, EGE_, 0, EGV_, 0);
    }
    flush();
    const size_t nd = (size_t)n * d;
    const int T = ch ? nt : 1;
    const float *K = (ch ? PEGK_ : EGK_).as<float>(), *V = (ch ? PEGV_ : EGV_).as<float>();
    float* H = (ch ? PH_ : H_).as<float>();
    const double t0 = now_sec();
    if (ch && gopt_.eg_parallel) engram_apply_many(il, pos0, T, K, V, H);
    else
        for (int t = 0; t < T; ++t) engram_apply(il, pos0 + t, K + (size_t)t * nd, V + (size_t)t * d, H + (size_t)t * nd);
    if (ch) host_eg_s += now_sec() - t0;
    (void)toks;
}

// n-gram memory of a prompt chunk on the host, token by token in order (its history and
// convolution ring advance per token); the streams of token t are row block t of PH_
void GpuModel::host_engram_rows(int il, const int32_t* toks, int pos0, int nt) {
    gr_flush_post();
    if (dev_eg_) { engram_dev(il, toks, pos0, nt); return; }
    flush();
    const size_t nd = (size_t)cfg_.hc_n * cfg_.n_embd;
    float* Hd = PH_.as<float>();
    std::vector<float> Hh(nd);
    for (int t = 0; t < nt; ++t) {
        std::memcpy(Hh.data(), Hd + (size_t)t * nd, nd * 4);
        engram(il, pos0 + t, toks[t], Hh);
        std::memcpy(Hd + (size_t)t * nd, Hh.data(), nd * 4);
    }
}

bool GpuModel::event_moe() const {
    return gopt_.event_moe && dev_->has_events() && !dev_->per_kernel;
}

// event_moe: the GPU has stopped after layer p.il's router (and shared expert); pick the experts,
// write both offset tables, let it run the cached ones, then the rest once they are read
void GpuModel::moe_service(const MoePend& p) {
    const ArchConfig& c = cfg_;
    const LayerW& w = lw_[p.il];
    const int topk = c.n_expert_used;
    {
        const double t0 = now_sec();
        dev_->host_wait(p.sig);
        ev_wait_s += now_sec() - t0;
    }
    const std::vector<int> idv = moe_route_host(p.il, p.nl);
    uint64_t* e1 = eoffs_.as<uint64_t>() + (size_t)p.il * 3 * topk;
    uint64_t* e2 = eoffs2_.as<uint64_t>() + (size_t)p.il * 3 * topk;
    std::vector<const uint8_t*> slots;
    std::vector<char> ready((size_t)topk, 1);
    if (ecache_) {
        uint64_t hits = 0;
        const double t0 = now_sec();
        slots = ecache_->acquire_many(p.il, idv, &hits, gopt_.overlap_io ? &ready : nullptr);
        io_s += now_sec() - t0;
        stats.expert_hits += hits;
        stats.expert_misses += (uint64_t)topk - hits;
    }
    bool missing = false;
    for (int j = 0; j < topk; ++j) {
        const int e = idv[(size_t)j];
        uint64_t o[3] = {~0ull, ~0ull, ~0ull};
        if (ecache_) {
            held_.push_back({p.il, e});
            const auto& po = ecache_->part_offsets(p.il);
            const uint64_t base = (uint64_t)(slots[(size_t)j] - ecache_mem_);
            if (w.fused_gu) { o[0] = base + po[0]; o[2] = base + po[1]; }
            else { o[0] = base + po[0]; o[1] = base + po[1]; o[2] = base + po[2]; }
        } else {
            if (w.fused_gu) o[0] = w.exp_arena_off[2] + (uint64_t)e * w.exp_stride[2];
            else {
                o[0] = w.exp_arena_off[0] + (uint64_t)e * w.exp_stride[0];
                o[1] = w.exp_arena_off[1] + (uint64_t)e * w.exp_stride[1];
            }
            o[2] = w.exp_arena_off[3] + (uint64_t)e * w.exp_stride[3];
        }
        const bool r = ready[(size_t)j] != 0;
        missing |= !r;
        for (int k = 0; k < 3; ++k) {
            e1[(size_t)k * topk + j] = r ? o[k] : ~0ull;
            e2[(size_t)k * topk + j] = r ? ~0ull : o[k];
        }
    }
    if (ecache_) ecache_->step();
    dev_->host_signal(p.wa);
    if (missing) {
        std::vector<const uint8_t*> wait;
        for (int j = 0; j < topk; ++j) if (!ready[(size_t)j]) wait.push_back(slots[(size_t)j]);
        const double t0 = now_sec();
        ecache_->wait_slots(wait);
        io_s += now_sec() - t0;
    }
    dev_->host_signal(p.wb);
    ++ev_services;
}

void GpuModel::moe_service_all() {
    while (!moe_pend_.empty()) {
        const MoePend p0 = moe_pend_.front();
        moe_pend_.erase(moe_pend_.begin());
        moe_service(p0);
    }
}

// pipe_moe: the GPU has (or will have, once wait_sent returns) the router of layer il; its experts
// are already encoded behind work the host has not handed over, reading the offsets and the order
// written here when they run
void GpuModel::pipe_fill(int il, int nl) {
    const LayerW& w = lw_[il];
    const int topk = cfg_.n_expert_used;
    const std::vector<int> idv = moe_route_host(il, nl);
    std::vector<const uint8_t*> slots;
    if (ecache_) {
        uint64_t hits = 0;
        const double t0 = now_sec();
        slots = ecache_->acquire_many(il, idv, &hits, nullptr);  // waits for missing experts
        io_s += now_sec() - t0;
        stats.expert_hits += hits;
        stats.expert_misses += (uint64_t)topk - hits;
    }
    uint64_t* eo = eoffs_.as<uint64_t>() + (size_t)il * 3 * topk;
    uint32_t* perm = rperm_.as<uint32_t>() + (size_t)il * topk;
    for (int j = 0; j < topk; ++j) {
        const int e = idv[(size_t)j];
        perm[j] = (uint32_t)j;
        if (ecache_) {
            held_.push_back({il, e});
            const auto& po = ecache_->part_offsets(il);
            const uint64_t base = (uint64_t)(slots[(size_t)j] - ecache_mem_);
            if (w.fused_gu) { eo[j] = base + po[0]; eo[2 * topk + j] = base + po[1]; }
            else { eo[j] = base + po[0]; eo[topk + j] = base + po[1]; eo[2 * topk + j] = base + po[2]; }
        } else {
            if (w.fused_gu) eo[j] = w.exp_arena_off[2] + (uint64_t)e * w.exp_stride[2];
            else {
                eo[j] = w.exp_arena_off[0] + (uint64_t)e * w.exp_stride[0];
                eo[topk + j] = w.exp_arena_off[1] + (uint64_t)e * w.exp_stride[1];
            }
            eo[2 * topk + j] = w.exp_arena_off[3] + (uint64_t)e * w.exp_stride[3];
        }
    }
    if (ecache_) ecache_->step();
    ++pipe_fills;
}

// pipe_moe: launches stay with the host until each MoE hand-over (see ffn_layer) for one token
void GpuModel::pipe_begin() {
    pipe_on_ = gopt_.pipe_moe > 0 && !event_moe() && !dev_->per_kernel;
    dev_->hold = pipe_on_;
    dev_->spin_wait = pipe_on_ && gopt_.pipe_moe == 2;
    dev_->spin_flush = !pipe_on_ && !event_moe() && !dev_->per_kernel && gopt_.sync_mode >= 1;
    static bool said_sync = false;
    if (dev_->spin_flush && !said_sync) {
        said_sync = true;
        std::fprintf(stderr, "gpu: decode sync mode %d (event spins, each layer handed over when encoded%s)\n", gopt_.sync_mode,
                     gopt_.sync_mode >= 2 ? ", shared expert beside the host's routing" : "");
    }
    static bool said = false;
    if (pipe_on_ && !said) {
        said = true;
        std::fprintf(stderr, "gpu: pipelined MoE hand-over in decode (--pipe-moe %d)\n", gopt_.pipe_moe);
    }
}

void GpuModel::pipe_end() {
    pipe_on_ = false;
    dev_->hold = false;
    dev_->spin_wait = false;
    dev_->spin_flush = false;
}

void GpuModel::pipe_drain() {
    if (pipe_il_ < 0) return;
    dev_->wait_sent();
    const int il = pipe_il_, nl = pipe_nl_;
    pipe_il_ = pipe_nl_ = -1;
    pipe_fill(il, nl);
}

// round 37: as flush(), but waits only until the device passes mark mk (signal_mark); work queued
// after the mark may still run. Slots held by earlier layers are released: their work precedes the mark.
void GpuModel::sync_to(uint64_t mk) {
    gr_flush_post();
    moe_service_all();
    pipe_drain();
    dev_->spin_until(mk);
    ++syncs;
    if (ecache_)
        for (auto& h : held_) ecache_->release(h.first, h.second);
    held_.clear();
}

void GpuModel::flush() {
    gr_flush_post();
    moe_service_all();
    pipe_drain();
    if (bridge_) dev_->flush_bridge();
    else dev_->flush();
    ++syncs;
    if (ecache_)
        for (auto& h : held_) ecache_->release(h.first, h.second);
    held_.clear();
}

// ---------------------------------------------------------------- layers
void GpuModel::attn_layer(int il, int pos) {
    const LayerW& w = lw_[il];
    gemv(w.wq, a_, 0, qf_, 0);
    ov(); gemv(w.wk, a_, 0, k_, 0);
    ov(); gemv(w.wv, a_, 0, v_, 0);
    int qsel = 0;
    if (qsa_dev_ && qsa_at(il)) {  // round 40: the picker's key for this token, then its block choice
        ov(); gemv(w.ik, a_, 0, ik_, 0);
        ov(); gemv(w.iq, a_, 0, iq_, 0);
        qsa_keys(il, pos, 1, {&ik_, 0});
        qsel = qsa_select(il, pos);
    }
    attn_mid(il, pos, {&qf_, 0}, {&k_, 0}, {&v_, 0}, {&o_, 0}, {&cs_, 0}, qsel);
    gemv(w.wo, o_, 0, t_, 0);
}

// Round 40 sparse attention picker (Qwen4 "QSA", from public descriptions; see NOTES.md).
// Pools the raw indexer keys of every finished block of bs tokens: tokens before pos0 come from the
// ring of the open block, tokens pos0..pos0+nt-1 from src rows; then keeps the open block's raw keys.
void GpuModel::qsa_keys(int il, int pos0, int nt, View src) {
    const ArchConfig& c = cfg_;
    const LayerW& w = lw_[il];
    const int bs = qsa_bs(il);
    const int nbk = (pos0 + nt) / bs - pos0 / bs;
    QsaArgsH qa{(uint32_t)c.idx_dim, (uint32_t)bs, (uint32_t)(pos0 / bs), (uint32_t)pos0, (uint32_t)nt, (uint32_t)qsa_rd(),
                (uint32_t)qsa_roff(), qsa_neox() ? 1u : 0u, (opt_.qsa_var & 1) ? 1u : 0u, c.rms_eps, w.ik_add, 0u, 0u,
                (uint32_t)c.idx_heads};
    if (nbk > 0) {
        Launch l;
        l.fn = "qsa_pool";
        l.args = {B(*src.b, src.off), B(iring_[il]), B(ipool_[il]), B(arena_, w.ikn.off), B(bcs_), V(qa)};
        l.grid[0] = (uint32_t)nbk;
        l.tg[0] = 32;
        l.tg_mem = (uint32_t)c.idx_dim * 4;
        dev_->launch(l);
    }
    Launch l;
    l.fn = "qsa_ring";
    l.args = {B(*src.b, src.off), B(iring_[il]), V(qa)};
    l.grid[0] = (uint32_t)c.idx_dim;
    l.grid[1] = (uint32_t)std::min(nt, bs);
    l.tg[0] = (uint32_t)std::min(c.idx_dim, 128);
    l.by_threads = true;
    dev_->launch(l);
}

int GpuModel::qsa_select(int il, int pos) {
    const ArchConfig& c = cfg_;
    const LayerW& w = lw_[il];
    const int bs = qsa_bs(il), npool = (pos + 1) / bs, keep = qsa_keep() / bs;
    if (npool <= keep) return 0;
    const int dim = c.idx_dim, nhi = c.idx_heads, rd = qsa_rd();
    norm_rows(iq_, 0, w.iqn, iq_, 0, dim, nhi, dim, w.iq_add != 0);
    if (rd >= 2) {
        Launch l;
        l.fn = "rope";
        RopeArgsH ra{(uint32_t)nhi, (uint32_t)dim, (uint32_t)rd, qsa_neox() ? 1u : 0u, (uint32_t)dim};
        l.args = {B(iq_, (uint64_t)qsa_roff() * 4), B(qcs_), V(ra)};
        l.grid[0] = (uint32_t)(rd / 2);
        l.grid[1] = (uint32_t)nhi;
        l.tg[0] = (uint32_t)std::min(rd / 2, 64);
        l.by_threads = true;
        dev_->launch(l);
    }
    QsaArgsH qa{(uint32_t)dim, (uint32_t)bs, 0u, 0u, 0u, (uint32_t)rd, 0u, 0u, 0u, 0.f, 0.f, (uint32_t)npool, (uint32_t)keep,
                (uint32_t)nhi};
    {
        Launch l;
        l.fn = "qsa_score";
        l.args = {B(iq_), B(ipool_[il]), B(isc_), V(qa)};
        l.grid[0] = (uint32_t)((npool + 255) / 256);
        l.tg[0] = 256;
        l.tg_mem = (uint32_t)(nhi * dim * 4);
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "qsa_topk";
        l.args = {B(isc_), B(isel_), V(qa)};
        l.grid[0] = 1;
        l.tg[0] = 1024;
        l.tg_mem = 4496;
        dev_->launch(l);
    }
    return keep;
}

void GpuModel::attn_mid(int il, int pos, View q, View k, View v, View o, View cs, int qsel) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nh = c.n_head, nkv = c.n_head_kv, hd = c.hd_k, hdv = c.hd_v;
    const int rd = std::min(c.rope_dims, hd);
    uint32_t qstride = hd;
    uint64_t gate_off = 0;
    bool has_gate = false;
    if (c.q_gate == ArchConfig::QG_PER_HEAD) { qstride = 2 * hd; gate_off = (uint64_t)hd * 4; has_gate = true; }
    else if (c.q_gate == ArchConfig::QG_SPLIT) { gate_off = (uint64_t)nh * hd * 4; has_gate = true; }
    norm_rows(*q.b, q.off, w.q_norm, *q.b, q.off, hd, nh, (int)qstride, c.norm_plus_one);
    ov(); norm_rows(*k.b, k.off, w.k_norm, *k.b, k.off, hd, nkv, hd, c.norm_plus_one);
    if (rd >= 2) {
        for (int which = 0; which < 2; ++which) {
            if (which) ov();  // rope of k: independent of rope of q
            Launch l;
            l.fn = "rope";
            RopeArgsH ra{(uint32_t)(which ? nkv : nh), (uint32_t)hd, (uint32_t)rd, c.rope_neox ? 1u : 0u, which ? (uint32_t)hd : qstride};
            l.args = {which ? B(*k.b, k.off) : B(*q.b, q.off), B(*cs.b, cs.off), V(ra)};
            l.grid[0] = (uint32_t)(rd / 2);
            l.grid[1] = ra.nheads;
            l.tg[0] = (uint32_t)std::min(rd / 2, 64);
            l.by_threads = true;
            dev_->launch(l);
        }
    }
    {
        Launch l;
        l.fn = "kv_store_q8";
        KvArgsH ka{(uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, (uint32_t)pos};
        l.args = {B(*k.b, k.off), B(*v.b, v.off), B(kc_[il]), B(vc_[il]), B(ks_[il]), B(vs_[il]), V(ka)};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = 2;
        dev_->launch(l);
    }
    uint32_t T = (uint32_t)pos + 1, chunk = (uint32_t)gopt_.attn_chunk, nch = (T + chunk - 1) / chunk;
    QE_CHECK((int)nch <= max_chunks_, "position past the context");
    const int G = nh / std::max(1, nkv);
    if (qsel > 0) {
        // round 40: attention over the picked blocks plus the open tail, through a key list
        const uint32_t bs = (uint32_t)qsa_bs(il), np = T / bs;
        const QsaMapH mp{(uint32_t)qsel * bs, np * bs, bs};
        T = mp.n4 + (T - np * bs);
        const std::string ds = "attn_decs_" + std::to_string(hd);
        const AttnArgsH aa0{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        Launch l;
        if (gopt_.dec_splits > 0 && nh % std::max(1, nkv) == 0 && G <= 8 && hd == hdv && hd % 128 == 0 && dev_->has_kernel(ds)) {
            const uint32_t base = (uint32_t)std::max(32, (gopt_.attn_chunk + 31) / 32 * 32);
            const uint32_t want = (T + (uint32_t)gopt_.dec_splits - 1) / (uint32_t)gopt_.dec_splits;
            chunk = std::max(base, (want + 31) / 32 * 32);
            nch = (T + chunk - 1) / chunk;
            AttnArgsH aa = aa0;
            aa.chunk = chunk;
            l.fn = ds;
            l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa), V(SeqArgsH{1, 0, nch, 0}),
                      B(isel_), V(mp)};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = (nch + 3) / 4;
            l.tg[0] = 128;
            l.tg_mem = (uint32_t)(8 * hd * 4);
        } else {
            nch = (T + chunk - 1) / chunk;
            l.fn = "attn_decode_partial_sp";
            l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa0), B(isel_), V(mp)};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = nch;
            l.tg_mem = 4 * ((uint32_t)G * hd + (uint32_t)G * chunk);
        }
        QE_CHECK((int)nch <= max_chunks_, "picker chunks");
        dev_->launch(l);
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "gpu: sparse decode attention (%s, %u keys of %d)\n", l.fn.c_str(), T, pos + 1); }
    }
    // 1: attn_dec (all 8 heads per simdgroup), 2: staged keys (round 22, slower on the Mac),
    // 3 / 4: heads split over simdgroups, 2 or 4 heads each (round 24)
    // 5 / 6 / 7: tensor operations (round 26: attd16_256, attd8_256, attd16s8_256; QB rows, NSG simdgroups)
    const int dkn = gopt_.dec_kernel;
    // 10: attn_decv (round 34), kernel 1's arithmetic with 8 heads fixed at compile time and wide loads
    // 11 / 12: kernels 4 / 3 with kernel 10's wide loads (round 35)
    std::string dk = (dkn == 2 ? "attn_dec2_" : dkn == 3 ? "attn_dec3_" : dkn == 4 ? "attn_dec4_" : (dkn == 10 && G == 8) ? "attn_decv_"
                      : dkn == 11 ? "attn_dec11_" : dkn == 12 ? "attn_dec12_" : dkn == 13 ? "attn_dec13_" : "attn_dec_") + std::to_string(hd);
    uint32_t dqb = 0, dnsg = 0;
    // 8 / 9: as 7 / 5 with the softmax on all threads (round 28: attd16s8p_256, attd16p_256)
    if (dkn >= 5 && dkn <= 9 && hd == 256 && hdv == 256) {
        const std::string tn = dkn == 5 ? "attd16_256" : dkn == 6 ? "attd8_256" : dkn == 7 ? "attd16s8_256" : dkn == 8 ? "attd16s8p_256" : "attd16p_256";
        dqb = dkn == 6 ? 8u : 16u;
        dnsg = (dkn == 7 || dkn == 8) ? 8u : 4u;
        if (dev_->has_kernel(tn) && dev_->max_threads(tn) >= 32u * dnsg) dk = tn;
        else {
            dqb = dnsg = 0;
            static bool warned = false;
            if (!warned) { warned = true; std::fprintf(stderr, "gpu: tensor-op decode attention %s unavailable; using the round 19 kernel\n", tn.c_str()); }
        }
    }
    if (!dev_->has_kernel(dk)) dk = "attn_dec_" + std::to_string(hd);
    const uint32_t cpt = dqb ? 1u : (dk.compare(0, 9, "attn_dec3") == 0 || dk.compare(0, 11, "attn_dec12_") == 0) ? 1u
                       : (dk.compare(0, 9, "attn_dec4") == 0 || dk.compare(0, 11, "attn_dec11_") == 0 || dk.compare(0, 11, "attn_dec13_") == 0) ? 2u : 4u;  // chunks per threadgroup
    if (qsel > 0) {
        // launched above
    } else if (gopt_.dec_splits > 0 && nh % std::max(1, nkv) == 0 && G <= 8 && hd == hdv && hd % 128 == 0 && dev_->has_kernel(dk)) {
        // round 19: every lane scores its own key, chunks sized so a long context makes about
        // dec_splits chunks per kv head (round 13 Mac: 64-key chunks took decode to 5.6 t/s at 64k)
        const uint32_t base = (uint32_t)std::max(32, (gopt_.attn_chunk + 31) / 32 * 32);
        const uint32_t want = (T + (uint32_t)gopt_.dec_splits - 1) / (uint32_t)gopt_.dec_splits;
        chunk = std::max(base, (want + 31) / 32 * 32);
        nch = (T + chunk - 1) / chunk;
        Launch l;
        l.fn = dk;
        AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa), V(SeqArgsH{1, 0, nch, 0})};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = (nch + cpt - 1) / cpt;
        l.tg[0] = dqb ? 32 * dnsg : 128;
        l.tg_mem = dqb ? (dqb * 716 + 16384 + 15) / 16 * 16 : (uint32_t)(8 * hd * 4 + (dk.compare(0, 9, "attn_dec2") == 0 ? 4 * 32 * 33 * 4 : 0));
        dev_->launch(l);
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "gpu: long-context decode attention (%s, about %d chunks per kv head)\n", dk.c_str(), gopt_.dec_splits); }
    } else {
    std::string dmma;
    if (gopt_.mma_decode && gopt_.mma_attn > 0 && nh % std::max(1, nkv) == 0 && nh / std::max(1, nkv) <= 8 && hd == hdv) {
        dmma = "attn_mma4_" + std::to_string(hd);
        if (!dev_->has_kernel(dmma) || dev_->max_threads(dmma) < 128) dmma.clear();
    }
    if (!dmma.empty()) {
        // one query token: the 8 query heads of a kv head are the rows of the matrix products; each
        // threadgroup takes one 64-key chunk (round 12 Mac: the per-lane kernel took 3.6 ms a layer at 20k)
        Launch l;
        l.fn = dmma;
        AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa), V(SeqArgsH{1, 0, nch, 0})};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = nch;
        l.grid[2] = 1;
        l.tg[0] = 128;
        l.tg_mem = (uint32_t)(16 * std::max(hd, hdv) + 4 * 320) * 4;
        dev_->launch(l);
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "gpu: matrix-unit decode attention (%s, %u keys per threadgroup)\n", dmma.c_str(), chunk); }
    } else if (flash_ok()) {
        Launch l;
        l.fn = "attn_flash";
        AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        const uint32_t nsg = 4;
        l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa),
                  V(SeqArgsH{1, 0, nch, 0}), V(FlashArgsH{0, nsg})};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = (nch + nsg - 1) / nsg;
        l.tg[0] = 32 * nsg;
        dev_->launch(l);
    } else {
        Launch l;
        l.fn = "attn_decode_partial";
        AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        l.args = {B(*q.b, q.off), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa)};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = nch;
        const uint32_t G = (uint32_t)(nh / nkv);
        l.tg_mem = 4 * (G * hd + G * chunk);
        dev_->launch(l);
    }
    }
    {
        Launch l;
        l.fn = "attn_combine";
        CombArgsH ca{(uint32_t)nh, (uint32_t)hdv, nch, has_gate ? 1u : 0u, qstride};
        l.args = {B(po_), B(pml_), B(*q.b, q.off + gate_off), B(*o.b, o.off), V(ca)};
        l.grid[0] = (uint32_t)hdv;
        l.grid[1] = (uint32_t)nh;
        l.tg[0] = (uint32_t)std::min(hdv, 128);
        l.by_threads = true;
        dev_->launch(l);
    }
}

void GpuModel::delta_layer(int il) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nv = c.ssm_nv;
    if (w.qkvz) gemv(w.qkvz, a_, 0, dproj_, 0);
    else if (w.qkvz_flat) gemv(w.qkv, a_, 0, dproj_, 0);  // z rows follow the conv channels
    else {
        gemv(w.qkv, a_, 0, dproj_, 0);
        ov(); gemv(w.z, a_, 0, dz_, 0);
    }
    // the projections all read a_ and write their own buffers
    if (w.ba) { ov(); gemv(w.ba, a_, 0, dba_, 0); }
    else {
        ov(); gemv(w.beta, a_, 0, dba_, 0);
        ov(); gemv(w.alpha, a_, 0, dba_, (uint64_t)nv * 4);
    }
    const uint64_t zoff = (uint64_t)(2 * c.ssm_nk * c.ssm_dk + nv * c.ssm_dv) * 4;
    if (w.qkvz_flat) delta_mid(il, {&dproj_, 0}, {&dproj_, zoff}, {&dba_, 0}, {&do2_, 0});
    else delta_mid(il, {&dproj_, 0}, {&dz_, 0}, {&dba_, 0}, {&do2_, 0});
    gemv(w.ssm_out, do2_, 0, t_, 0);
}

// proj: qkvz or qkv projection of one token; z: its gate (unused with qkvz, which carries z);
// ba: beta then alpha; out: gated, normed output (input of ssm_out)
void GpuModel::delta_mid(int il, View proj, View z, View ba, View out) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nk = c.ssm_nk, nv = c.ssm_nv, dk = c.ssm_dk, dv = c.ssm_dv, K = c.ssm_conv;
    const int conv_dim = 2 * nk * dk + nv * dv;
    DnArgsH da{(uint32_t)nk, (uint32_t)dk, (uint32_t)nv, (uint32_t)dv, (uint32_t)K, 0, c.ba_grouped ? 1u : 0u,
               c.vhead_interleave ? 1u : 0u, c.ssm_a_is_log ? 1u : 0u, w.conv_b ? 1u : 0u};
    if (!w.ba) da.ba_grouped = 0;
    View xsrc = proj, zsrc = z;
    const uint32_t lay = w.qkvz ? 2u : (c.qkv_grouped ? 1u : 0u);
    if (gopt_.dn_fuse > 0 && dv <= 1024 && dev_->has_kernel("dn_conv_qk") && dev_->has_kernel("dn_step_gate")) {
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "gpu: delta-net decode step runs as two launches (conv + q/k norm, step + gated norm)\n"); }
        DnArgsH u = da;
        u.layout = lay;
        {
            Launch l;
            l.fn = "dn_conv_qk";
            l.args = {B(*proj.b, proj.off), B(conv_[il]), B(arena_, w.conv.off),
                      w.conv_b ? B(arena_, w.conv_b.off) : B(arena_, w.conv.off), B(dy_), V(u)};
            l.grid[0] = (uint32_t)(2 * nk + (nv * dv + 31) / 32);
            l.tg[0] = 32;
            dev_->launch(l);
        }
        {
            struct DnGateArgsH { float eps; uint32_t sigmoid_gate, z_mapped; } ga{c.rms_eps, c.dn_gate_sigmoid ? 1u : 0u,
                                                                                 lay == 2 ? 1u : 0u};
            View zz = lay == 2 ? proj : z;
            Launch l;
            l.fn = "dn_step_gate";
            l.args = {B(dy_), B(*ba.b, ba.off), B(arena_, w.a.off), B(arena_, w.dt.off), B(S_[il]),
                      B(arena_, w.ssm_norm.off), B(*zz.b, zz.off), B(*out.b, out.off), V(u), V(ga)};
            l.grid[1] = (uint32_t)nv;  // threadgroups: one per v head, dv threads rounded up to a simdgroup
            l.tg[0] = (uint32_t)((dv + 31) / 32 * 32);
            l.tg_mem = (uint32_t)((4 * (dv + 1) + 15) / 16 * 16);
            dev_->launch(l);
        }
        return;
    }
    auto unpack = [&](uint32_t layout, uint32_t n) {
        Launch l;
        l.fn = "dn_unpack";
        DnArgsH u = da;
        u.layout = layout;
        l.args = {B(*proj.b, proj.off), B(dx_), B(dz_), V(u)};
        l.grid[0] = n;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
        xsrc = {&dx_, 0};
    };
    if (w.qkvz) {
        unpack(2, (uint32_t)(conv_dim + nv * dv));
        zsrc = {&dz_, 0};
    } else if (c.qkv_grouped) {
        unpack(1, (uint32_t)conv_dim);
    }
    {
        Launch l;
        l.fn = "dn_conv";
        l.args = {B(*xsrc.b, xsrc.off), B(conv_[il]), B(arena_, w.conv.off), w.conv_b ? B(arena_, w.conv_b.off) : B(arena_, w.conv.off),
                  B(dy_), V(da)};
        l.grid[0] = (uint32_t)conv_dim;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "dn_qk_norm";
        l.args = {B(dy_), V(da)};
        l.grid[0] = (uint32_t)(2 * nk);
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "dn_step";
        l.args = {B(dy_), B(*ba.b, ba.off), B(arena_, w.a.off), B(arena_, w.dt.off), B(S_[il]), B(do_), V(da)};
        l.grid[0] = (uint32_t)dv;
        l.grid[1] = (uint32_t)nv;
        l.tg[0] = (uint32_t)std::min(dv, 128);
        l.by_threads = true;
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "rms_norm_gate";
        NormArgsH na{(uint32_t)dv, (uint32_t)nv, c.rms_eps, 0.0f, c.dn_gate_sigmoid ? 3u : 1u, (uint32_t)dv};
        l.args = {B(do_), B(arena_, w.ssm_norm.off), B(*zsrc.b, zsrc.off), B(*out.b, out.off), V(na)};
        l.grid[0] = (uint32_t)nv;
        dev_->launch(l);
    }
}

// Delta-net middle part for a whole prompt chunk: PPROJ_ (projection rows, prow floats each), PZ_,
// PBA_ -> PO2_ (gated, normed output rows). Five launches per layer instead of five per token.
bool GpuModel::dn_seq_ok() const {
    const ArchConfig& c = cfg_;
    return gopt_.seq_kernels && PDX_.host && c.ssm_conv <= 9 && (32 + 2) * c.ssm_dk * 4 <= 28 * 1024;
}

bool GpuModel::delta_seq(int il, int nt, uint32_t prow) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nk = c.ssm_nk, nv = c.ssm_nv, dk = c.ssm_dk, dv = c.ssm_dv, K = c.ssm_conv;
    if (!dn_seq_ok()) return false;
    // slots written by this pass (bit 31: the round 58 tail pass's two picked tokens, see keep_slot)
    const uint32_t keep = (dn_keep_ & 0x80000000u) ? dn_keep_ : dn_keep_ && (int)dn_keep_ < nt ? dn_keep_ : 0;
    const uint32_t conv_dim = (uint32_t)(2 * nk * dk + nv * dv), vd = (uint32_t)(nv * dv);
    DnArgsH da{(uint32_t)nk, (uint32_t)dk, (uint32_t)nv, (uint32_t)dv, (uint32_t)K, 0, c.ba_grouped ? 1u : 0u,
               c.vhead_interleave ? 1u : 0u, c.ssm_a_is_log ? 1u : 0u, w.conv_b ? 1u : 0u};
    if (!w.ba) da.ba_grouped = 0;
    const DBuf* xb = &PPROJ_;
    uint32_t xs = prow;
    if (w.qkvz || c.qkv_grouped) {
        Launch l;
        l.fn = "dn_unpack_seq";
        DnArgsH u = da;
        u.layout = w.qkvz ? 2u : 1u;
        l.args = {B(PPROJ_), B(PDX_), B(PZ_), V(u), V(SeqArgsH{(uint32_t)nt, prow, conv_dim, 0})};
        l.grid[0] = conv_dim + (w.qkvz ? vd : 0);
        l.grid[1] = (uint32_t)nt;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
        xb = &PDX_;
        xs = conv_dim;
    }
    {
        Launch l;
        l.fn = "dn_conv_seq";
        l.args = {B(*xb), B(conv_[il]), B(arena_, w.conv.off), w.conv_b ? B(arena_, w.conv_b.off) : B(arena_, w.conv.off),
                  B(PDX_), V(da), V(SeqArgsH{(uint32_t)nt, xs, conv_dim, keep}), keep ? B(Csave_[il]) : B(conv_[il])};
        l.grid[0] = conv_dim;
        l.tg[0] = 64;
        l.by_threads = true;
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "dn_qk_norm_seq";
        l.args = {B(PDX_), V(da), V(SeqArgsH{(uint32_t)nt, conv_dim, conv_dim, 0})};
        l.grid[0] = (uint32_t)(2 * nk * nt);
        dev_->launch(l);
    }
    {
        Launch l;
        const std::string reg = "dn_scan_reg_" + std::to_string(dk);
        const bool use_reg = gopt_.dn_reg && (dk == 128 || dk == 64 || dk == 16) && dev_->has_kernel(reg);
        l.fn = use_reg ? reg : "dn_scan";
        l.args = {B(PDX_), B(PBA_), B(arena_, w.a.off), B(arena_, w.dt.off), B(S_[il]), B(PO2_), V(da),
                  V(SeqArgsH{(uint32_t)nt, conv_dim, vd, keep}), keep ? B(Ssave_[il]) : B(S_[il])};
        l.grid[0] = use_reg ? (uint32_t)(dv + 7) / 8 : (uint32_t)(dv + 31) / 32;
        l.grid[1] = (uint32_t)nv;
        if (!use_reg) l.tg_mem = (uint32_t)(4 * (32 + 2) * dk);
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "rms_norm_gate";  // rows are (token, v head); in place on PO2_
        NormArgsH na{(uint32_t)dv, (uint32_t)(nv * nt), c.rms_eps, 0.0f, c.dn_gate_sigmoid ? 3u : 1u, (uint32_t)dv};
        l.args = {B(PO2_), B(arena_, w.ssm_norm.off), B(PZ_), B(PO2_), V(na)};
        l.grid[0] = (uint32_t)(nv * nt);
        dev_->launch(l);
    }
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "gpu: delta-net chunk kernels in use\n"); }
    return true;
}

// Attention middle part for a whole prompt chunk at positions pos0..: PQ_ (qrow floats per token),
// PK_, PV_ -> PO_. q/k norms, rope and the KV store run once for the chunk; attention runs in
// token batches sized to the partial-result buffer.
bool GpuModel::attn_seq(int il, int pos0, int nt, uint32_t qrow) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nh = c.n_head, nkv = c.n_head_kv, hd = c.hd_k, hdv = c.hd_v;
    const uint32_t G = (uint32_t)(nh / std::max(1, nkv));
    uint32_t sch = (uint32_t)seq_chunk_;
    const std::string mma = mma_kernel();
    const bool flash = flash_ok() || !mma.empty();
    if (flash && gopt_.flash_chunk > 0) sch = (uint32_t)gopt_.flash_chunk;
    if (!gopt_.seq_kernels || !PPO_.host || (!flash && (G > 16 || 4 * G * (hd + sch) > 28 * 1024))) return false;
    const int rd = std::min(c.rope_dims, hd);
    uint32_t qstride = hd;
    uint64_t gate_off = 0;
    bool has_gate = false;
    if (c.q_gate == ArchConfig::QG_PER_HEAD) { qstride = 2 * hd; gate_off = (uint64_t)hd * 4; has_gate = true; }
    else if (c.q_gate == ArchConfig::QG_SPLIT) { gate_off = (uint64_t)nh * hd * 4; has_gate = true; }
    if (qrow == (uint32_t)nh * qstride) norm_rows(PQ_, 0, w.q_norm, PQ_, 0, hd, nh * nt, (int)qstride, c.norm_plus_one);
    else
        for (int t = 0; t < nt; ++t)
            norm_rows(PQ_, (uint64_t)t * qrow * 4, w.q_norm, PQ_, (uint64_t)t * qrow * 4, hd, nh, (int)qstride, c.norm_plus_one);
    norm_rows(PK_, 0, w.k_norm, PK_, 0, hd, nkv * nt, hd, c.norm_plus_one);
    if (rd >= 2) {
        for (int which = 0; which < 2; ++which) {
            Launch l;
            l.fn = "rope_seq";
            RopeArgsH ra{(uint32_t)(which ? nkv : nh), (uint32_t)hd, (uint32_t)rd, c.rope_neox ? 1u : 0u, which ? (uint32_t)hd : qstride};
            l.args = {which ? B(PK_) : B(PQ_), B(PCS_), V(ra), V(SeqArgsH{(uint32_t)nt, which ? (uint32_t)(nkv * hd) : qrow, 0, 0})};
            l.grid[0] = (uint32_t)(rd / 2);
            l.grid[1] = ra.nheads * (uint32_t)nt;
            l.tg[0] = (uint32_t)std::min(rd / 2, 64);
            l.by_threads = true;
            dev_->launch(l);
        }
    }
    {
        Launch l;
        l.fn = "kv_store_q8_seq";
        KvArgsH ka{(uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, (uint32_t)pos0};
        l.args = {B(PK_), B(PV_), B(kc_[il]), B(vc_[il]), B(ks_[il]), B(vs_[il]), V(ka)};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = 2;
        l.grid[2] = (uint32_t)nt;
        dev_->launch(l);
    }
    // tensor-op kernel (--tensor-attn): 8 query tokens per threadgroup of 8 simdgroups
    const bool tatt = gopt_.tensor_attn && qh_tokens_ > 0 && PQH_.host && dev_->has_kernel("attm_256") &&
                      dev_->has_kernel("attm_qh") && dev_->max_threads("attm_256") >= 256u;
    // round 35: --attm 2 picks attm2_256 (64 keys per step, softmax on all threads), same partials
    // round 38: --attm 0 (default) picks attm2_256 once the chunk's keys pass 4096 (round 35 Mac: it
    // passed the 16k quality gate, cut the +2000 turn at 60k from 12.5 to 9.2 s, 2.5k prompt 507 vs 520)
    const bool want2 = gopt_.attm == 2 || (gopt_.attm == 0 && pos0 + nt > 4096);
    const bool tatt2 = tatt && want2 && dev_->has_kernel("attm2_256") && dev_->max_threads("attm2_256") >= 256u;
    // round 39: --attm 3 picks attm3_256 (query rows from device memory, 128 dims per K/V load), same partials;
    // --attm 4 picks it once the chunk's keys pass 4096, like --attm 0 does attm2
    const bool want3 = gopt_.attm == 3 || (gopt_.attm == 4 && pos0 + nt > 4096);
    const bool tatt3 = tatt && want3 && dev_->has_kernel("attm3_256") && dev_->has_kernel("attm3_qh") &&
                       dev_->max_threads("attm3_256") >= 256u;
    const uint32_t tok_per_tg = tatt ? 8u : !mma.empty() ? (mma[8] == '8' ? 8u : 4u) : 4u;
    if ((tatt || !mma.empty()) && gopt_.attn_tgs > 0) {
        // fewer, longer key chunks while the grid keeps at least attn_tgs threadgroups: each chunk
        // writes a partial result per token and head, so long prompts spent most of the time there
        const uint32_t per_chunk = (uint32_t)nkv * (((uint32_t)nt + tok_per_tg - 1) / tok_per_tg);
        const uint32_t want = std::max<uint32_t>(1, ((uint32_t)gopt_.attn_tgs + per_chunk - 1) / per_chunk);
        const uint32_t tend_all = (uint32_t)(pos0 + nt);
        uint32_t s2 = (tend_all + want - 1) / want;
        s2 = (s2 + 63) / 64 * 64;
        sch = std::max(sch, s2);
    }
    const uint32_t nchs_all = ((uint32_t)(pos0 + nt) + sch - 1) / sch;
    const size_t per_tok = (size_t)nh * nchs_all * hdv * 4;
    int bmax = (int)std::max<size_t>(1, PPO_.bytes / per_tok);
    if (tatt) bmax = std::min(bmax, qh_tokens_);
    for (int tb = 0; tb < nt; tb += bmax) {
        const int bn = std::min(bmax, nt - tb);
        const uint32_t T0 = (uint32_t)(pos0 + tb + 1), nchs = ((uint32_t)(pos0 + tb + bn) + sch - 1) / sch;
        if (tatt) {
            AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T0, sch, 1.0f / std::sqrt((float)hd), qstride};
            {
                Launch l;
                l.fn = tatt3 ? "attm3_qh" : "attm_qh";
                l.args = {B(PQ_, (uint64_t)tb * qrow * 4), B(PQH_), V(aa), V(SeqArgsH{(uint32_t)bn, qrow, nchs, 0})};
                l.grid[0] = (uint32_t)hd;
                l.grid[1] = 8u * (uint32_t)nkv;
                l.grid[2] = (uint32_t)bn;
                l.tg[0] = (uint32_t)std::min(hd, 256);
                l.by_threads = true;
                dev_->launch(l);
            }
            Launch l;
            l.fn = tatt3 ? "attm3_256" : tatt2 ? "attm2_256" : "attm_256";
            l.args = {B(PQH_), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(PPO_), B(PPML_), V(aa),
                      V(SeqArgsH{(uint32_t)bn, qrow, nchs, 0})};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = nchs;
            l.grid[2] = ((uint32_t)bn + 7) / 8;
            l.tg[0] = 256;
            l.tg_mem = 25600;
            dev_->launch(l);
        } else if (!mma.empty()) {
            Launch l;
            l.fn = mma;
            AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T0, sch, 1.0f / std::sqrt((float)hd), qstride};
            const uint32_t nsg = mma[8] == '8' ? 8u : 4u;  // attn_mma<nsg>_<hd>
            l.args = {B(PQ_, (uint64_t)tb * qrow * 4), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(PPO_), B(PPML_), V(aa),
                      V(SeqArgsH{(uint32_t)bn, qrow, nchs, 0})};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = nchs;
            l.grid[2] = ((uint32_t)bn + nsg - 1) / nsg;
            l.tg[0] = 32 * nsg;
            l.tg_mem = (uint32_t)(16 * std::max(hd, hdv) + nsg * 320) * 4;
            dev_->launch(l);
        } else if (flash) {
            Launch l;
            l.fn = "attn_flash";
            AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T0, sch, 1.0f / std::sqrt((float)hd), qstride};
            const uint32_t nsg = 4;
            l.args = {B(PQ_, (uint64_t)tb * qrow * 4), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(PPO_), B(PPML_), V(aa),
                      V(SeqArgsH{(uint32_t)bn, qrow, nchs, 0}), V(FlashArgsH{1, nsg})};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = nchs;
            l.grid[2] = ((uint32_t)bn + nsg - 1) / nsg;
            l.tg[0] = 32 * nsg;
            dev_->launch(l);
        } else {
            Launch l;
            l.fn = "attn_seq_partial";
            AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T0, sch, 1.0f / std::sqrt((float)hd), qstride};
            l.args = {B(PQ_, (uint64_t)tb * qrow * 4), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(PPO_), B(PPML_), V(aa),
                      V(SeqArgsH{(uint32_t)bn, qrow, nchs, 0})};
            l.grid[0] = (uint32_t)nkv;
            l.grid[1] = nchs;
            l.grid[2] = (uint32_t)bn;
            l.tg_mem = 4 * (G * hd + G * sch);
            dev_->launch(l);
        }
        {
            Launch l;
            l.fn = "attn_seq_combine";
            CombArgsH ca{(uint32_t)nh, (uint32_t)hdv, 0, has_gate ? 1u : 0u, qstride};
            CombSeqH cs{(uint32_t)bn, T0, sch, nchs, qrow, (uint32_t)(nh * hdv)};
            l.args = {B(PPO_), B(PPML_), B(PQ_, (uint64_t)tb * qrow * 4 + gate_off), B(PO_, (uint64_t)tb * nh * hdv * 4), V(ca), V(cs)};
            l.grid[0] = (uint32_t)hdv;
            l.grid[1] = (uint32_t)nh;
            l.grid[2] = (uint32_t)bn;
            l.tg[0] = (uint32_t)std::min(hdv, 128);
            l.by_threads = true;
            dev_->launch(l);
        }
    }
    static bool said3 = false;
    if (tatt3 && !said3) {
        said3 = true;
        std::fprintf(stderr, "gpu: prompt attention attm3_256 on (--attm %d, from %d keys)\n", gopt_.attm, pos0 + nt);
    }
    static bool said2 = false;
    if (tatt2 && !tatt3 && !said2 && gopt_.attm == 0) {
        said2 = true;
        std::fprintf(stderr, "gpu: prompt attention attm2_256 from %d keys on (--attm 0)\n", pos0 + nt);
    }
    static bool said = false;
    if (!said) {
        said = true;
        if (tatt)
            std::fprintf(stderr, "gpu: tensor-op attention (%s) in use for prompt chunks (keys per threadgroup %u)\n", tatt2 ? "attm2_256" : "attm_256", sch);
        else if (!mma.empty())
            std::fprintf(stderr, "gpu: matrix-unit attention (%s) in use for prompt chunks (keys per threadgroup %u)\n", mma.c_str(), sch);
        else
            std::fprintf(stderr, "gpu: %s attention kernels in use for prompt chunks (keys per %s %u)\n", flash ? "register-resident" : "chunk",
                         flash ? "simdgroup" : "threadgroup", sch);
    }
    return true;
}

void GpuModel::ffn_layer(int il) {
    const LayerW& w = lw_[il];
    const LayerDesc& L = cfg_.layers[il];
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    auto swiglu = [&](const DBuf& g, uint64_t goff, const DBuf& u, uint64_t uoff, uint32_t ff, uint32_t gstride, uint32_t nmat,
                      uint64_t yoff = 0) {
        Launch l;
        l.fn = "swiglu_s";
        SwArgsH sa{ff, gstride, ff * nmat};
        l.args = {B(g, goff), B(u, uoff), B(hs_, yoff), V(sa)};
        l.grid[0] = ff * nmat;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
    };
    if (L.moe()) {
        const int E = c.n_expert, topk = c.n_expert_used;
        const uint32_t mode = c.router == "sigmoid_norm" ? 2u : c.router == "softmax" ? 1u : 0u;
        const uint64_t yo = (uint64_t)topk * d * 4;
        bool sh_done = false;
        auto shared_expert = [&]() {
            const uint32_t sff = (uint32_t)w.sh_gate.rows;
            const uint64_t go = (uint64_t)topk * 2 * max_ff_ * 4, uo = (uint64_t)topk * max_ff_ * 4;
            if (gopt_.pair_gemv > 0 && pair_offs_.bytes && pair_shared_[(size_t)il]) {
                // gate rows then up rows in hg_'s shared-expert row (2 * max_ff_ floats of room)
                gemv_raw(w.sh_gate.type, arena_, pair_offs_, ((uint64_t)il * 5 + 3) * 8, 2, sff, (uint32_t)w.sh_gate.cols,
                         w.sh_gate.row_bytes, 0, sff, b_, 0, hg_, go, sff);
                swiglu(hg_, go, hg_, go + (uint64_t)sff * 4, sff, sff, 1, uo);
            } else {
                gemv(w.sh_gate, b_, 0, hg_, go);
                ov(); gemv(w.sh_up, b_, 0, hu_, uo);
                swiglu(hg_, go, hu_, uo, sff, sff, 1, uo);
            }
            gemv(w.sh_down, hs_, uo, ys_, yo);
            if (w.sh_gate_inp) ov();  // reads b_, writes sgl_ only
            if (w.sh_gate_inp)
                gemv_raw(T_F32, arena_, offs_tab_, (uint64_t)w.sh_gate_inp.slot * 8, 1, 1, (uint32_t)d, (uint64_t)d * 4, 0, 0, b_, 0, sgl_, 0);
        };
        // next MoE layer's router on this input: a guess at its experts (prefetch, recall stats);
        // it writes the second half of pred_logits_, so it may run beside this layer's router
        int nl = -1;
        if ((ecache_ && opt_.prefetch) || trace_routing)
            for (int j = il + 1; j < c.n_layer; ++j)
                if (c.layers[j].moe()) { nl = j; break; }
        const int nl2 = nl >= 0 && ecache_ && opt_.prefetch && opt_.prefetch2 > 0 ? next_moe_layer(nl) : -1;
        const int want = nl < 0 ? 1 : nl2 < 0 ? 2 : 3;
        const W& r0 = router16_ok_ && w.router16 ? w.router16 : w.router;
        if (gopt_.pair_gemv > 0 && pair_offs_.bytes && want > 1 && pair_router_[(size_t)il] >= want) {
            // round 61: this router and the guesses in one launch (grid z: rows of pred_logits_ by E)
            gemv_raw(r0.type, arena_, pair_offs_, (uint64_t)il * 5 * 8, want, (uint32_t)E, (uint32_t)r0.cols, r0.row_bytes, 0,
                     (uint32_t)E, b_, 0, pred_logits_, 0, (uint64_t)r0.rows);
        } else {
            gemv(r0, b_, 0, pred_logits_, 0);
            if (nl >= 0) { ov(); gemv(router16_ok_ && lw_[nl].router16 ? lw_[nl].router16 : lw_[nl].router, b_, 0, pred_logits_, (uint64_t)E * 4); }
            // round 43: --prefetch2 N also guesses the MoE layer after nl from this input (more lead time)
            if (nl2 >= 0) { ov(); gemv(router16_ok_ && lw_[nl2].router16 ? lw_[nl2].router16 : lw_[nl2].router, b_, 0, pred_logits_, (uint64_t)2 * E * 4); }
        }
        {
            Launch l;
            l.fn = "router_topk";
            TopkArgsH ta{(uint32_t)E, (uint32_t)topk, mode};
            l.args = {B(pred_logits_), B(rids_, (uint64_t)il * topk * 4), B(rwts_, (uint64_t)il * topk * 4), V(ta)};
            dev_->launch(l);
        }
        // pipe_moe 2: the host may read this router while the shared expert below still runs
        if (pipe_on_ && !event_moe()) dev_->mark();
        // event_moe: no round trip here; the GPU signals the router, runs the shared expert, then
        // waits for the host's offsets twice (cached experts, then the ones still loading)
        const bool ev = event_moe();
        const bool pipe = pipe_on_ && !ev;
        std::vector<int> idv;
        MoePend pend{il, nl, 0, 0, 0};
        if (ev) {
            pend.sig = ++ev_val_; pend.wa = ++ev_val_; pend.wb = ++ev_val_;
            dev_->gpu_signal(pend.sig);
        } else if (!pipe) {
            if (dev_->spin_flush && gopt_.sync_mode >= 2 && w.sh_gate) {
                // round 37: the shared expert needs no routing, so it runs while the host waits for the
                // router and routes; the host waits only for the mark after router_topk
                const uint64_t mk = dev_->signal_mark();
                shared_expert();
                sh_done = true;
                sync_to(mk);
            } else
                flush();
            idv = moe_route_host(il, nl);
        }
        // slot offsets of the chosen experts: gate (or gate_up), up, down
        int nready = topk;
        std::vector<int> ord;
        std::vector<const uint8_t*> slots;
        if (!ev && !pipe) {
            uint64_t* eo = eoffs_.as<uint64_t>() + (size_t)il * 3 * topk;
            // overlap: experts already in the cache (and the shared expert) go to the GPU while the
            // missing ones are read; the misses follow in a second launch. All misses of the layer are
            // queued before waiting on any, so the I/O threads read them in parallel.
            const bool ovl = ecache_ && gopt_.overlap_io;
            std::vector<char> ready;
            if (ecache_) {
                uint64_t hits = 0;
                const double t0 = now_sec();
                slots = ecache_->acquire_many(il, idv, &hits, ovl ? &ready : nullptr);
                io_s += now_sec() - t0;
                stats.expert_hits += hits;
                stats.expert_misses += (uint64_t)topk - hits;
            }
            // launch order: resident experts first, then the ones still loading (router order otherwise)
            for (int j = 0; j < topk; ++j) if (!ovl || ready[(size_t)j]) ord.push_back(j);
            nready = (int)ord.size();
            for (int j = 0; j < topk; ++j) if (ovl && !ready[(size_t)j]) ord.push_back(j);
            uint32_t* perm = rperm_.as<uint32_t>() + (size_t)il * topk;  // router position -> launch row
            for (int q = 0; q < topk; ++q) {
                const int j = ord[(size_t)q], e = idv[(size_t)j];
                perm[j] = (uint32_t)q;
                if (ecache_) {
                    const uint8_t* sp = slots[(size_t)j];
                    held_.push_back({il, e});
                    const auto& po = ecache_->part_offsets(il);
                    const uint64_t base = (uint64_t)(sp - ecache_mem_);
                    if (w.fused_gu) { eo[q] = base + po[0]; eo[2 * topk + q] = base + po[1]; }
                    else { eo[q] = base + po[0]; eo[topk + q] = base + po[1]; eo[2 * topk + q] = base + po[2]; }
                } else {
                    if (w.fused_gu) eo[q] = w.exp_arena_off[2] + (uint64_t)e * w.exp_stride[2];
                    else {
                        eo[q] = w.exp_arena_off[0] + (uint64_t)e * w.exp_stride[0];
                        eo[topk + q] = w.exp_arena_off[1] + (uint64_t)e * w.exp_stride[1];
                    }
                    eo[2 * topk + q] = w.exp_arena_off[3] + (uint64_t)e * w.exp_stride[3];
                }
            }
            if (ecache_) ecache_->step();
        }
        const DBuf& wb = ecache_ ? ecache_buf_ : arena_;
        const uint64_t eo_at = (uint64_t)il * 3 * topk * 8;
        const GTensor* tin = L.get(w.fused_gu ? "exp_gate_up" : "exp_gate");
        const uint32_t ff = (uint32_t)(w.fused_gu ? tin->ne[1] / 2 : tin->ne[1]);
        // the shared expert first: it needs nothing from the cache (scratch row topk of hg_/hu_/hs_)
        if (w.sh_gate && !sh_done) shared_expert();
        // routed experts in launch rows [a, b); the kernel choice follows all topk rows, as before
        auto experts = [&](int a, int bq, const DBuf& tab) {
            const int n = bq - a;
            if (n <= 0) return;
            const uint64_t A = (uint64_t)a;
            // the routed rows of hg_ / hu_ / hs_ / ys_ are not the shared expert's (row topk), and the
            // shared expert's last launches read b_ / hs_ row topk only
            ov();
            if (w.fused_gu) {
                gemv_raw(w.eg_type, wb, tab, eo_at + A * 8, n, 2 * ff, (uint32_t)d, w.eg_rb, 0, 2 * ff, b_, 0, hg_, A * 2 * ff * 4,
                         (uint64_t)topk * 2 * ff);
                swiglu(hg_, A * 2 * ff * 4, hg_, A * 2 * ff * 4 + (uint64_t)ff * 4, ff, 2 * ff, (uint32_t)n, A * ff * 4);
            } else {
                gemv_raw(w.eg_type, wb, tab, eo_at + A * 8, n, ff, (uint32_t)d, w.eg_rb, 0, ff, b_, 0, hg_, A * ff * 4,
                         (uint64_t)topk * ff);
                ov();
                gemv_raw(w.eu_type, wb, tab, eo_at + ((uint64_t)topk + A) * 8, n, ff, (uint32_t)d, w.eg_rb, 0, ff, b_, 0, hu_,
                         A * ff * 4, (uint64_t)topk * ff);
                swiglu(hg_, A * ff * 4, hu_, A * ff * 4, ff, ff, (uint32_t)n, A * ff * 4);
            }
            gemv_raw(w.ed_type, wb, tab, eo_at + ((uint64_t)2 * topk + A) * 8, n, (uint32_t)d, ff, w.ed_rb, ff, (uint32_t)d, hs_,
                     A * ff * 4, ys_, A * d * 4, (uint64_t)topk * d);
        };
        if (ev) {
            uint32_t* perm = rperm_.as<uint32_t>() + (size_t)il * topk;  // rows stay in router order
            for (int j = 0; j < topk; ++j) perm[j] = (uint32_t)j;
            dev_->gpu_wait(pend.wa);
            experts(0, topk, eoffs_);   // rows of experts still loading are skipped (offset ~0)
            dev_->gpu_wait(pend.wb);
            experts(0, topk, eoffs2_);  // the rest; swiglu recomputes the first pass's rows unchanged
            moe_pend_.push_back(pend);
        } else if (pipe) {
            // fill the previous MoE layer's offsets (its router ran in the work handed over last),
            // hand over everything up to this router and shared expert, then encode this layer's
            // experts; they run only after the next hand-over, once pipe_fill has written their offsets
            pipe_drain();
            dev_->commit();
            experts(0, topk, eoffs_);
            pipe_il_ = il;
            pipe_nl_ = nl;
        } else
            experts(0, nready, eoffs_);
        if (!ev && !pipe && nready < topk) {
            dev_->commit();  // the GPU works on these while the reads finish
            std::vector<const uint8_t*> wait;
            for (int q = nready; q < topk; ++q) wait.push_back(slots[(size_t)ord[(size_t)q]]);
            const double t0 = now_sec();
            ecache_->wait_slots(wait);
            io_s += now_sec() - t0;
            experts(nready, topk, eoffs_);
        }
        const bool comb_sh = w.sh_gate && gopt_.pair_gemv > 0 && dev_->has_kernel("moe_combine_sh");
        if (comb_sh) {
            // round 61: the combine and the shared expert's add as one launch (same operations)
            Launch l;
            l.fn = "moe_combine_sh";
            MixArgsH ma{(uint32_t)d, (uint32_t)topk, 0};
            l.args = {B(ys_), B(rwts_, (uint64_t)il * topk * 4), B(t_), V(ma), B(rperm_, (uint64_t)il * topk * 4), B(ys_, yo),
                      B(sgl_), V((uint32_t)(w.sh_gate_inp ? 1 : 0))};
            l.grid[0] = (uint32_t)d;
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        } else {
            // experts summed in router order whatever the launch order (same sums as before)
            Launch l;
            l.fn = "moe_combine_perm";
            MixArgsH ma{(uint32_t)d, (uint32_t)topk, 0};
            l.args = {B(ys_), B(rwts_, (uint64_t)il * topk * 4), B(t_), V(ma), B(rperm_, (uint64_t)il * topk * 4)};
            l.grid[0] = (uint32_t)d;
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        }
        if (w.sh_gate && !comb_sh) {
            Launch l;
            if (w.sh_gate_inp) {
                l.fn = "add_sig";
                l.args = {B(t_), B(ys_, yo), B(sgl_)};
            } else {
                l.fn = "add_scaled";
                l.args = {B(t_), B(ys_, yo), V(1.0f)};
            }
            l.grid[0] = (uint32_t)d;
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        }
        if (ev) {
            // hand this layer to the GPU, then serve the previous one: the host encodes one layer
            // ahead while the GPU runs, and reads a router only once the GPU has reached it
            dev_->commit();
            while (moe_pend_.size() > 1) {
                const MoePend p0 = moe_pend_.front();
                moe_pend_.erase(moe_pend_.begin());
                moe_service(p0);
            }
        }
    } else if (w.ffn_gate) {
        const uint32_t ff = (uint32_t)w.ffn_gate.rows;
        gemv(w.ffn_gate, b_, 0, hg_, 0);
        ov(); gemv(w.ffn_up, b_, 0, hu_, 0);
        swiglu(hg_, 0, hu_, 0, ff, ff, 1);
        gemv(w.ffn_down, hs_, 0, t_, 0);
    } else {
        if (pipe_on_) flush();  // held launches of the last MoE layer write t_
        std::memset(t_.host, 0, (size_t)d * 4);  // no feed-forward: nothing queued reads t_ yet
    }
}

// read the router's choice for layer il (the device must have finished it), record the routing
// trace, and queue the guessed experts of the next MoE layer nl for loading
int GpuModel::next_moe_layer(int il) const {
    for (int j = il + 1; j < cfg_.n_layer; ++j)
        if (cfg_.layers[j].moe()) return j;
    return -1;
}

std::vector<int> GpuModel::moe_route_host(int il, int nl) {
    const ArchConfig& c = cfg_;
    const int E = c.n_expert, topk = c.n_expert_used;
    const int* ids = rids_.as<int>() + (size_t)il * topk;
    if (trace_routing) routing_trace.emplace_back(ids, ids + topk);
    // guess quality, always counted in decode (round 43): ids of the real top-k found in the
    // next-layer guess's top-k / top-(k+4), and in the two-ahead guess's top-k
    if (guess1_.size() != (size_t)c.n_layer) { guess1_.assign((size_t)c.n_layer, {}); guess2_.assign((size_t)c.n_layer, {}); }
    {
        auto& g1 = guess1_[(size_t)il];
        auto& g2 = guess2_[(size_t)il];
        if (!g1.empty()) {
            for (int j = 0; j < topk; ++j)
                for (size_t g = 0; g < g1.size(); ++g)
                    if (g1[g] == ids[j]) { stats.pred_hit_k += g < (size_t)topk; stats.pred_hit_k12 += g < (size_t)topk + 4; }
            stats.pred_total += topk;
        }
        if (!g2.empty()) {
            for (int j = 0; j < topk; ++j)
                for (size_t g = 0; g < g2.size() && g < (size_t)topk; ++g) stats.pred2_hit_k += g2[g] == ids[j];
            stats.pred2_total += topk;
        }
        g1.clear();
        g2.clear();
    }
    auto top = [&](const float* rn, int keep) {
        std::vector<int> ni((size_t)E);
        std::iota(ni.begin(), ni.end(), 0);
        std::partial_sort(ni.begin(), ni.begin() + keep, ni.end(), [&](int x, int y) { return rn[x] > rn[y]; });
        ni.resize((size_t)keep);
        return ni;
    };
    if (nl >= 0) {
        const int npf = std::min(E, opt_.prefetch_k > 0 ? opt_.prefetch_k : topk);
        const int keep = std::min(E, std::max(topk + 4, npf));
        const std::vector<int> ni = top(pred_logits_.as<float>() + E, keep);
        if (ecache_ && opt_.prefetch) {
            // round 45: a guess the router is unsure of costs SSD time the real misses need
            float thr = -1e30f;
            if (opt_.prefetch_p > 0) {
                const float* rn = pred_logits_.as<float>() + E;
                const float mx = rn[ni[0]];
                double z = 0;
                for (int e = 0; e < E; ++e) z += std::exp((double)rn[e] - mx);
                thr = mx + (float)std::log(opt_.prefetch_p * z);  // p_j >= P  <=>  logit_j >= mx + log(P * z)
            }
            for (int j = 0; j < npf; ++j) {
                if (pred_logits_.as<float>()[E + ni[j]] < thr) { ++stats.guess_skipped; continue; }
                ecache_->prefetch(nl, ni[j]);
            }
        }
        if ((ecache_ && opt_.prefetch) || trace_routing) guess1_[(size_t)nl].assign(ni.begin(), ni.begin() + std::min(keep, topk + 4));
        const int nl2 = (ecache_ && opt_.prefetch && opt_.prefetch2 > 0) ? next_moe_layer(nl) : -1;
        if (nl2 >= 0) {
            const int n2 = std::min(E, std::max(opt_.prefetch2, topk));
            const std::vector<int> n2i = top(pred_logits_.as<float>() + 2 * E, n2);
            for (int j = 0; j < std::min(n2, opt_.prefetch2); ++j) ecache_->prefetch(nl2, n2i[j]);
            guess2_[(size_t)nl2].assign(n2i.begin(), n2i.begin() + topk);
        }
    }
    const std::vector<int> idv(ids, ids + topk);
    for (int j = 0; j < topk; ++j) QE_CHECK(idv[j] >= 0 && idv[j] < E, "router returned expert %d", idv[j]);
    return idv;
}

// ---------------------------------------------------------------- token
void GpuModel::forward(int32_t tok, int pos, bool want_logits) {
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    // the device is idle here (every token ends with a flush), so host writes are safe
    {
        const GTensor* te = c.gt("tok_embd");
        const uint64_t rb = qrow_bytes(te->type, te->ne[0]);
        dequant_row(te->type, file_.tensor_data(*te) + (uint64_t)tok * rb, x_.as<float>(), d);
    }
    const int rd = std::min(c.rope_dims, c.hd_k);
    if (rd >= 2) {
        float* cs = cs_.as<float>();
        for (int i = 0; i < rd / 2; ++i) {
            double th = pos * std::pow((double)c.rope_base, -2.0 * i / rd);
            cs[i] = (float)std::cos(th);
            cs[rd / 2 + i] = (float)std::sin(th);
        }
    }
    if (qsa_dev_) {  // the picker's query rope (its own width)
        const int qr = qsa_rd();
        float* q = qcs_.as<float>();
        for (int i = 0; i < qr / 2; ++i) {
            const double th = pos * std::pow((double)c.rope_base, -2.0 * i / qr);
            q[i] = (float)std::cos(th);
            q[qr / 2 + i] = (float)std::sin(th);
        }
    }
    const int n = c.hc_n;
    const bool gr = n > 1 && c.gr();
    const bool ple = ple_on() && !c.engram();
    if (dev_gr_) {
        // the streams live in H_ on the device; only the n-gram memory needs them on the host
        float* Hd = H_.as<float>();
        for (int r = 0; r < n; ++r) {
            if (r == 0 || c.hc_init_copy) std::memcpy(&Hd[(size_t)r * d], x_.host, (size_t)d * 4);
            else std::memset(&Hd[(size_t)r * d], 0, (size_t)d * 4);
        }
        if (dev_eg_) engram_gather(pos, tok, EGE_.as<float>());  // device idle: host write is safe
        pipe_begin();
        std::vector<float> Hh;
        auto host_engram = [&](int il) {
            gr_flush_post();
            if (dev_eg_) { engram_dev(il, &tok, pos, 0); return; }
            flush();
            Hh.assign(Hd, Hd + (size_t)n * d);
            engram(il, pos, tok, Hh);
            std::memcpy(Hd, Hh.data(), Hh.size() * 4);
        };
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerDesc& L = c.layers[il];
            const LayerW& w = lw_[il];
            if (c.eg_before && engram_at(il)) host_engram(il);
            gr_pre_dev(w.gr_attn, a_, true);
            if (L.kind == LayerKind::FULL_ATTN) attn_layer(il, pos);
            else delta_layer(il);
            gr_post_dev(t_);
            gr_pre_dev(w.gr_ffn, b_, true);
            ffn_layer(il);
            gr_post_dev(t_);
            if (dev_->spin_flush) dev_->commit();  // round 37: the GPU starts on this layer while the host encodes the next
            if (!c.eg_before && engram_at(il)) host_engram(il);
        }
        if (want_logits) {
            gr_pre_dev(gr_out_, a_, false);
            gemv(output_, a_, 0, logits_buf_, 0);
        }
        flush();
        pipe_end();
        ++stats.tokens;
        if (keep_streams) last_H_.assign(Hd, Hd + (size_t)n * d);  // MTP draft input
        if (want_logits) {
            logits_.resize((size_t)output_.rows);
            std::memcpy(logits_.data(), logits_buf_.host, logits_.size() * 4);
        }
        return;
    }
    if (ple) ple_begin(tok, x_.as<float>());
    std::vector<float> H;
    HcCoef co;
    pipe_begin();  // every host access below follows a flush(), which hands over the pending layer
    if (n > 1) {
        H.assign((size_t)n * d, 0.f);
        for (int r = 0; r < n; ++r)
            if (r == 0 || !gr || c.hc_init_copy) std::memcpy(&H[(size_t)r * d], x_.host, (size_t)d * 4);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerDesc& L = c.layers[il];
        const LayerW& w = lw_[il];
        if (c.eg_before && engram_at(il)) engram(il, pos, tok, H);
        // with hyper-connections the residual rows live on the host; the gated-residual read is the
        // sublayer input itself (already normed), the older forms are normed on the device
        if (gr) hc_pre(L, "hc_attn", H, co, a_.as<float>());
        else {
            if (n > 1) hc_pre(L, "hc_attn", H, co, x_.as<float>());
            norm_rows(x_, 0, w.attn_norm, a_, 0, d, 1, d, c.norm_plus_one);
        }
        if (L.kind == LayerKind::FULL_ATTN) attn_layer(il, pos);
        else delta_layer(il);
        if (n > 1) {
            flush();
            hc_post(H, co, t_.as<float>());
            hc_pre(L, "hc_ffn", H, co, gr ? b_.as<float>() : x_.as<float>());
        } else {
            add(x_, t_, d);
        }
        if (!gr) norm_rows(x_, 0, w.ffn_norm, b_, 0, d, 1, d, c.norm_plus_one);
        ffn_layer(il);
        if (n > 1) {
            flush();
            hc_post(H, co, t_.as<float>());
            if (!c.eg_before && engram_at(il)) engram(il, pos, tok, H);
            if (ple) ple_apply(il, H.data(), n);
        } else {
            add(x_, t_, d);
            if (ple) { flush(); ple_apply(il, x_.as<float>(), 1); }
            else if (dev_->spin_flush) dev_->commit();
        }
    }
    if (gr) {
        if (want_logits) gr_read(c.gt("hc_out_norm"), c.gt("hc_out_down"), c.gt("hc_out_up"), H, a_.as<float>(), nullptr);
    } else if (n > 1) {  // collapse the n copies (sum, as the CPU path)
        float* x = x_.as<float>();
        std::fill(x, x + d, 0.f);
        for (int r = 0; r < n; ++r) for (int i = 0; i < d; ++i) x[i] += H[(size_t)r * d + i];
    }
    if (want_logits) {
        if (!gr) norm_rows(x_, 0, out_norm_, a_, 0, d, 1, d, c.norm_plus_one);
        gemv(output_, a_, 0, logits_buf_, 0);
    }
    flush();
    pipe_end();
    ++stats.tokens;
    if (want_logits) {
        logits_.resize((size_t)output_.rows);
        std::memcpy(logits_.data(), logits_buf_.host, logits_.size() * 4);
    }
}

// ---------------------------------------------------------------- prefill (layer-major)
// prompt chunks run on the device unless a part of the forward pass only exists per token: the older
// hyper-connection forms and the gemma-style per-layer embedding still run their glue on the host
bool GpuModel::chunk_ok() const {
    const ArchConfig& c = cfg_;
    if (c.hc_n > 1 && !dev_gr_) return false;
    if (ple_on() && !(c.engram() && dev_gr_)) return false;
    return true;
}

void GpuModel::forward_batch(const int32_t* toks, int n, int pos0) {
    // token by token where the glue runs on the host per token, or for routing traces (per-token order)
    if (pchunk_ < 2 || n < 2 || !chunk_ok() || (trace_routing && trace_prompt)) {
        CpuModel::forward_batch(toks, n, pos0);
        return;
    }
    if (super_ > pchunk_ && n > pchunk_) {
        if (dev_eg_) engram_prefetch_start(pos0, toks, n, super_);
        for (int i = 0; i < n; i += super_) prefill_super(toks + i, std::min(super_, n - i), pos0 + i);
        engram_prefetch_end();
        if (ecache_) ecache_->release_ahead();
        return;
    }
    for (int i = 0; i < n; i += pchunk_) prefill_chunk(toks + i, std::min(pchunk_, n - i), pos0 + i);
    if (ecache_) ecache_->release_ahead();
}

// a span of up to super_ prompt tokens, layer by layer: every chunk of the span goes through layer il
// before any goes through il + 1, so each layer's experts are read from the SSD about once per span
// (one chunk at a time, a 15k prompt re-reads most of the 12 GB of experts for every chunk). Only the
// streams (n rows per token) and the host-written rows live for the whole span. Gated-residual path only.
void GpuModel::prefill_super(const int32_t* toks, int n, int pos0) {
    const ArchConfig& c = cfg_;
    const int d = c.n_embd, hn = c.hc_n, P = pchunk_;
    const size_t nd = (size_t)hn * d;
    const int rd = std::min(c.rope_dims, c.hd_k), rdc = std::max(1, c.rope_dims);
    flush();  // device idle: the host writes below are safe
    tile_ok_ = true;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "gpu: prompt runs layer by layer over spans of up to %d tokens", super_);
        if (moe_span_ > 0) std::fprintf(stderr, ", MoE over %d tokens at once", moe_span_);
        std::fprintf(stderr, "\n");
    }
    {
        const GTensor* te = c.gt("tok_embd");
        const uint64_t rb = qrow_bytes(te->type, te->ne[0]);
        float* Hs = HS_.as<float>();
        float* cs0 = CSS_.as<float>();
        const uint8_t* tdata = file_.tensor_data(*te);  // map once; the rows below read it on all threads
        auto init_rows = [&](int64_t tb, int64_t te_, int) {
        for (int t = (int)tb; t < (int)te_; ++t) {
            float* h = Hs + (size_t)t * nd;
            dequant_row(te->type, tdata + (uint64_t)toks[t] * rb, h, d);
            for (int r = 1; r < hn; ++r) {
                if (c.hc_init_copy) std::memcpy(h + (size_t)r * d, h, (size_t)d * 4);
                else std::memset(h + (size_t)r * d, 0, (size_t)d * 4);
            }
            if (rd >= 2) {
                float* cs = cs0 + (size_t)t * rd;
                for (int i = 0; i < rd / 2; ++i) {
                    double th = (pos0 + t) * std::pow((double)c.rope_base, -2.0 * i / rd);
                    cs[i] = (float)std::cos(th);
                    cs[rd / 2 + i] = (float)std::sin(th);
                }
            }
        }
        };
        if (pool_ && n >= 64) pool_->parallel_for(n, init_rows);
        else init_rows(0, n, 0);
        if (dev_eg_) engram_gather_many(pos0, toks, n, EGS_.as<float>());
    }
    const int nch = (n + P - 1) / P;
    for (int ch = 0; ch < nch; ++ch) {
        GDS_.as<uint32_t>()[ch * 4 + 0] = 0;
        GDS_.as<uint32_t>()[ch * 4 + 1] = (uint32_t)std::min(P, n - ch * P);
    }
    const int M = moe_span_ > 0 ? moe_span_ : P, ngr = (n + M - 1) / M;  // MoE groups: whole chunks
    for (int gi = 0; gi < ngr && moe_span_ > 0; ++gi) {
        GDM_.as<uint32_t>()[gi * 4 + 0] = 0;
        GDM_.as<uint32_t>()[gi * 4 + 1] = (uint32_t)std::min(M, n - gi * M);
    }
    const DBuf sPH = PH_, sPCS = PCS_, sPEGE = PEGE_, sGD = GD_, sPB = PB_, sPT = PT_, sPWG = PWG_;
    auto views = [&](int ch, int g0) {  // chunk ch of the MoE group starting at token g0
        const int t0 = ch * P, nt = std::min(P, n - t0);
        PH_ = view_of(HS_, (uint64_t)t0 * nd * 4, (size_t)nt * nd * 4);
        PCS_ = view_of(CSS_, (uint64_t)t0 * std::max(rd, 1) * 4, (size_t)nt * rdc * 4);
        if (dev_eg_) PEGE_ = view_of(EGS_, (uint64_t)t0 * engram_dim() * 4, (size_t)nt * engram_dim() * 4);
        GD_ = view_of(GDS_, (uint64_t)ch * 16, 16);
        PB_ = view_of(sPB, (uint64_t)(t0 - g0) * d * 4, (size_t)nt * d * 4);
        PT_ = view_of(sPT, (uint64_t)(t0 - g0) * d * 4, (size_t)nt * d * 4);
        PWG_ = view_of(sPWG, (uint64_t)(t0 - g0) * hn * 4, (size_t)nt * hn * 4);
        return nt;
    };
    for (int il = 0; il < c.n_layer; ++il) {
        if (moe_span_ <= 0) {
            for (int ch = 0; ch < nch; ++ch) {
                const int nt = views(ch, ch * P);
                prefill_layer(il, toks + ch * P, nt, pos0 + ch * P);
                gr_flush_post();  // a deferred residual step belongs to this chunk's streams
            }
            continue;
        }
        // each MoE group: the mixers of its chunks, one MoE over all their tokens, then the residual steps
        for (int gi = 0; gi < ngr; ++gi) {
            const int g0 = gi * M, gn = std::min(M, n - g0), ch0 = g0 / P, ch1 = (g0 + gn + P - 1) / P;
            for (int ch = ch0; ch < ch1; ++ch) {
                const int nt = views(ch, g0);
                prefill_layer(il, toks + ch * P, nt, pos0 + ch * P, 1);
                gr_flush_post();
            }
            PB_ = view_of(sPB, 0, (size_t)gn * d * 4);
            PT_ = view_of(sPT, 0, (size_t)gn * d * 4);
            GD_ = view_of(GDM_, (uint64_t)gi * 16, 16);
            moe_batch(il, gn);
            for (int ch = ch0; ch < ch1; ++ch) {
                const int nt = views(ch, g0);
                prefill_layer(il, toks + ch * P, nt, pos0 + ch * P, 2);
                gr_flush_post();
            }
        }
    }
    PH_ = sPH; PCS_ = sPCS; PEGE_ = sPEGE; GD_ = sGD; PB_ = sPB; PT_ = sPT; PWG_ = sPWG;
    flush();
    tile_ok_ = false;
    stats.tokens += (uint64_t)n;
}

void GpuModel::forward_multi(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am) {
    if (n < 2 || n > plg_rows_ || n > pchunk_ || !chunk_ok() || trace_routing) {
        CpuModel::forward_multi(toks, n, pos0, am);
        return;
    }
    prefill_chunk(toks, n, pos0, am, true);
}

// round 46: a verify pass that keeps the delta-net state after each of its first n-1 tokens in
// device slots, so a rejected draft costs a copy of one slot instead of a host snapshot before the
// pass and a second pass after it. Attention KV and the n-gram ring are indexed by position: the
// rows of rejected tokens are written again when those positions are decoded for real.
bool GpuModel::verify_keep(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am) {
    if (n < 2 || n > plg_rows_ || n > pchunk_ || !chunk_ok() || trace_routing || !dn_seq_ok() || !ipool_.empty()) return false;
    if (keep_slots_ < n - 1) {
        const ArchConfig& c = cfg_;
        const int slots = std::max(n - 1, plg_rows_ - 1);
        Csave_.assign(c.n_layer, DBuf());
        Ssave_.assign(c.n_layer, DBuf());
        for (int il = 0; il < c.n_layer; ++il)
            if (S_[il].host) {
                Csave_[il] = dev_->alloc((size_t)slots * conv_[il].bytes);
                Ssave_[il] = dev_->alloc((size_t)slots * S_[il].bytes);
                state_bytes_ += (size_t)slots * (conv_[il].bytes + S_[il].bytes);
            }
        keep_slots_ = slots;
    }
    dn_keep_ = (uint32_t)(n - 1);
    prefill_chunk(toks, n, pos0, am, true);
    dn_keep_ = 0;
    keep_n_ = n;
    return true;
}

// round 58: a short prompt's last pass in one chunk (see GpuOpts::tail_merge). a, b: keep the
// delta-net state after the first a (slot 0) and b (slot 1) tokens of the pass, 0: none
bool GpuModel::tail_pass(const int32_t* toks, int n, int pos0, int a, int b) {
    if (gopt_.tail_merge <= 0 || n < 2 || n > pchunk_ || n > gopt_.tail_merge || !chunk_ok() || trace_routing || !dn_seq_ok() ||
        !ipool_.empty() || a < 0 || b < 0 || a > n || b > n || n >= 0x7fff || plg_rows_ < 1) {
        return false;
    }
    if (keep_slots_ < 2) {
        const ArchConfig& c = cfg_;
        const int slots = std::max(2, plg_rows_ - 1);
        Csave_.assign(c.n_layer, DBuf());
        Ssave_.assign(c.n_layer, DBuf());
        for (int il = 0; il < c.n_layer; ++il)
            if (S_[il].host) {
                Csave_[il] = dev_->alloc((size_t)slots * conv_[il].bytes);
                Ssave_[il] = dev_->alloc((size_t)slots * S_[il].bytes);
                state_bytes_ += (size_t)slots * (conv_[il].bytes + S_[il].bytes);
            }
        keep_slots_ = slots;
    }
    dn_keep_ = (a || b) ? 0x80000000u | (uint32_t)a | ((uint32_t)b << 15) : 0u;
    logits_last_ = true;
    struct Off { GpuModel* m; ~Off() { m->dn_keep_ = 0; m->logits_last_ = false; } } off{this};
    prefill_chunk(toks, n, pos0, nullptr, true);
    keep_n_ = 0;  // the slots no longer hold a verify pass
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "gpu: prompt tail in one pass (%d tokens, checkpoints after %d and %d)\n", n, a, b); }
    return true;
}

void GpuModel::capture_kept(Snapshot& s, int slot, int pos) {
    QE_CHECK(slot >= 0 && slot < 2 && slot < keep_slots_, "capture_kept: no slot %d", slot);
    s.pos = pos;
    s.delta.resize(cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) { s.delta[il].conv.clear(); s.delta[il].S.clear(); continue; }
        const float* cv = Csave_[il].as<float>() + (size_t)slot * (conv_[il].bytes / 4);
        const float* sv = Ssave_[il].as<float>() + (size_t)slot * (S_[il].bytes / 4);
        s.delta[il].conv.assign(cv, cv + conv_[il].bytes / 4);
        s.delta[il].S.assign(sv, sv + S_[il].bytes / 4);
    }
    // the n-gram ring is indexed by position: rows past pos are written again before they are read
    s.eg = eg_ring_;
    s.qring.clear();
}

void GpuModel::verify_take(int j) {
    QE_CHECK(j >= 0 && j < keep_n_ - 1 && j < keep_slots_, "verify_take: no kept state for token %d", j);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) continue;
        for (int part = 0; part < 2; ++part) {
            const DBuf& dst = part ? S_[il] : conv_[il];
            const DBuf& src = part ? Ssave_[il] : Csave_[il];
            Launch l;
            l.fn = "copy_f32";
            l.args = {B(src, (uint64_t)j * dst.bytes), B(dst)};
            l.grid[0] = (uint32_t)(dst.bytes / 4);
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        }
    }
    flush();
    const size_t nvoc = (size_t)output_.rows;
    const float* lg = PLG_.as<float>() + (size_t)j * nvoc;
    logits_.assign(lg, lg + nvoc);
}

void GpuModel::prefill_chunk(const int32_t* toks, int nt, int pos0, std::vector<int32_t>* am, bool want_logits) {
    tile_ok_ = !want_logits;  // verify passes keep the per-token GEMM (bit-identical to decode)
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    // the device is idle here (every chunk and token ends with a flush): host writes are safe
    {
        const GTensor* te = c.gt("tok_embd");
        const uint64_t rb = qrow_bytes(te->type, te->ne[0]);
        for (int t = 0; t < nt; ++t)
            dequant_row(te->type, file_.tensor_data(*te) + (uint64_t)toks[t] * rb, PX_.as<float>() + (size_t)t * d, d);
    }
    const int rd = std::min(c.rope_dims, c.hd_k);
    if (rd >= 2)
        for (int t = 0; t < nt; ++t) {
            float* cs = PCS_.as<float>() + (size_t)t * rd;
            for (int i = 0; i < rd / 2; ++i) {
                double th = (pos0 + t) * std::pow((double)c.rope_base, -2.0 * i / rd);
                cs[i] = (float)std::cos(th);
                cs[rd / 2 + i] = (float)std::sin(th);
            }
        }
    GD_.as<uint32_t>()[0] = 0;
    GD_.as<uint32_t>()[1] = (uint32_t)nt;
    const int hn = c.hc_n;
    if (dev_gr_) {  // every token's streams start as its embedding (or embedding, zeros, ...)
        const float* X = PX_.as<float>();
        float* Hd = PH_.as<float>();
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < hn; ++r) {
                float* dst = Hd + ((size_t)t * hn + r) * d;
                if (r == 0 || c.hc_init_copy) std::memcpy(dst, X + (size_t)t * d, (size_t)d * 4);
                else std::memset(dst, 0, (size_t)d * 4);
            }
        if (dev_eg_) engram_gather_many(pos0, toks, nt, PEGE_.as<float>());
    }
    // round 56: a short chunk (an agent turn) has a full round trip at every MoE router; spin on an
    // event at each one and hand each layer over once encoded, as decode does (round 39 Mac: decode
    // 22.1 -> 23.9 t/s from the same change, same ids)
    const bool spin = gopt_.prefill_spin > 0 && nt <= gopt_.prefill_spin && !dev_->per_kernel && !dev_->spin_flush &&
                      !dev_->hold && dev_->has_events();
    if (spin) dev_->spin_flush = true;
    // round 58: syncs inside the chunk leave the GPU waiting at an event until the host hands over more
    bridge_ = spin && gopt_.prefill_bridge > 0;
    struct SpinOff { GpuModel* m; bool on; ~SpinOff() { if (on) m->dev_->spin_flush = false; m->bridge_ = false; } } spin_off{this, spin};
    for (int il = 0; il < c.n_layer; ++il) {
        prefill_layer(il, toks, nt, pos0);
        if (spin) dev_->commit();  // the GPU starts on this layer while the host encodes the next
    }
    bridge_ = false;  // the chunk's last sync leaves nothing waiting
    const uint32_t nvoc = (uint32_t)output_.rows;
    if (want_logits) {
        if (dev_gr_) gr_pre_dev(gr_out_, PA_, false, nt);
        else norm_rows(PX_, 0, out_norm_, PA_, 0, d, nt, d, c.norm_plus_one);
        if (logits_last_)  // round 58 tail pass: the last row's logits only (row 0 of PLG_)
            gemm_raw(output_.type, arena_, {&offs_tab_, (uint64_t)output_.slot * 8}, {&GD1_, 0}, {&IDN_, 0}, {&IDN_, 0}, 1, nvoc,
                     (uint32_t)output_.cols, output_.row_bytes, d, nvoc, {&PA_, (uint64_t)(nt - 1) * d * 4}, {&PLG_, 0}, 1, 1);
        else gemm(output_, PA_, d, PLG_, 0, nvoc, nt);
    }
    flush();
    tile_ok_ = false;
    stats.tokens += (uint64_t)nt;
    if (want_logits) {
        const float* lg = PLG_.as<float>();
        if (am && !logits_last_) {
            am->clear();
            for (int t = 0; t < nt; ++t) {
                const float* r = lg + (size_t)t * nvoc;
                am->push_back((int32_t)(std::max_element(r, r + nvoc) - r));
            }
        }
        const size_t lr = logits_last_ ? 0 : (size_t)(nt - 1);
        logits_.assign(lg + lr * nvoc, lg + (lr + 1) * nvoc);
    }
}

// one layer of a prompt chunk (rows in the P* buffers; streams in PH_ on the gated-residual path)
void GpuModel::prefill_layer(int il, const int32_t* toks, int nt, int pos0, int part) {
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    const int rd = std::min(c.rope_dims, c.hd_k);
    const int nh = c.n_head, nkv = c.n_head_kv, hd = c.hd_k, hdv = c.hd_v, nv = c.ssm_nv, dv = c.ssm_dv;
    const LayerDesc& L = c.layers[il];
    const LayerW& w = lw_[il];
    if (part == 2) {  // after a span-wide MoE: this chunk's residual step and n-gram memory
        gr_post_dev(PT_, nt);
        if (!c.eg_before && engram_at(il)) host_engram_rows(il, toks, pos0, nt);
        return;
    }
    if (dev_gr_) {
        if (c.eg_before && engram_at(il)) host_engram_rows(il, toks, pos0, nt);
        gr_pre_dev(w.gr_attn, PA_, true, nt);
    } else {
        norm_rows(PX_, 0, w.attn_norm, PA_, 0, d, nt, d, c.norm_plus_one);
    }
    if (L.kind == LayerKind::FULL_ATTN) {
        const uint32_t qrow = (uint32_t)w.wq.rows;
        gemm(w.wq, PA_, d, PQ_, 0, qrow, nt);
        gemm(w.wk, PA_, d, PK_, 0, nkv * hd, nt);
        gemm(w.wv, PA_, d, PV_, 0, nkv * hdv, nt);
        if (qsa_dev_ && qsa_at(il)) {  // round 40: the picker's keys of the prompt rows (prompt attention stays dense)
            gemm(w.ik, PA_, d, PIK_, 0, (uint32_t)cfg_.idx_dim, nt);
            qsa_keys(il, pos0, nt, {&PIK_, 0});
        }
        if (!attn_seq(il, pos0, nt, qrow)) {
            for (int t = 0; t < nt; ++t)
                attn_mid(il, pos0 + t, {&PQ_, (uint64_t)t * qrow * 4}, {&PK_, (uint64_t)t * nkv * hd * 4},
                         {&PV_, (uint64_t)t * nkv * hdv * 4}, {&PO_, (uint64_t)t * nh * hdv * 4},
                         {&PCS_, (uint64_t)t * std::max(rd, 1) * 4});
        }
        gemm(w.wo, PO_, nh * hdv, PT_, 0, d, nt);
    } else {
        const uint32_t prow = (uint32_t)(w.qkvz ? w.qkvz.rows : w.qkv.rows);
        if (w.qkvz) gemm(w.qkvz, PA_, d, PPROJ_, 0, prow, nt);
        else if (w.qkvz_flat) {
            // [q|k|v|z]: the conv channels come first in each row; copy the z block out for the gate
            gemm(w.qkv, PA_, d, PPROJ_, 0, prow, nt);
            const uint32_t zoff = (uint32_t)(2 * c.ssm_nk * c.ssm_dk + nv * dv);
            Launch l;
            l.fn = "copy_rows";
            const uint32_t ca[2] = {(uint32_t)(nv * dv), prow};
            l.args = {B(PPROJ_, (uint64_t)zoff * 4), B(PZ_), V(ca)};
            l.grid[0] = ca[0];
            l.grid[1] = (uint32_t)nt;
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        } else {
            gemm(w.qkv, PA_, d, PPROJ_, 0, prow, nt);
            gemm(w.z, PA_, d, PZ_, 0, nv * dv, nt);
        }
        if (w.ba) gemm(w.ba, PA_, d, PBA_, 0, 2 * nv, nt);
        else {
            gemm(w.beta, PA_, d, PBA_, 0, 2 * nv, nt);
            gemm(w.alpha, PA_, d, PBA_, (uint64_t)nv * 4, 2 * nv, nt);
        }
        if (!delta_seq(il, nt, prow)) {
            for (int t = 0; t < nt; ++t)
                delta_mid(il, {&PPROJ_, (uint64_t)t * prow * 4}, {&PZ_, (uint64_t)t * nv * dv * 4},
                          {&PBA_, (uint64_t)t * 2 * nv * 4}, {&PO2_, (uint64_t)t * nv * dv * 4});
        }
        gemm(w.ssm_out, PO2_, nv * dv, PT_, 0, d, nt);
    }
    if (dev_gr_) {
        gr_post_dev(PT_, nt);
        gr_pre_dev(w.gr_ffn, PB_, true, nt);
        if (part == 1) return;  // the caller runs the MoE over several chunks
        moe_batch(il, nt);
        gr_post_dev(PT_, nt);
        if (!c.eg_before && engram_at(il)) host_engram_rows(il, toks, pos0, nt);
        return;
    }
    add(PX_, PT_, nt * d);
    norm_rows(PX_, 0, w.ffn_norm, PB_, 0, d, nt, d, c.norm_plus_one);
    moe_batch(il, nt);
    add(PX_, PT_, nt * d);
}

// feed-forward of a prompt chunk: PB_ (normed input rows) -> PT_
void GpuModel::moe_batch(int il, int nt) {
    const LayerW& w = lw_[il];
    const LayerDesc& L = cfg_.layers[il];
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    auto swiglu = [&](const DBuf& g, uint64_t goff, const DBuf& u, uint64_t uoff, uint32_t ff, uint32_t gstride, uint32_t nmat) {
        Launch l;
        l.fn = "swiglu_s";
        SwArgsH sa{ff, gstride, ff * nmat};
        l.args = {B(g, goff), B(u, uoff), B(PHS_), V(sa)};
        l.grid[0] = ff * nmat;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
    };
    if (L.moe()) {
        const int E = c.n_expert, topk = c.n_expert_used;
        const uint32_t mode = c.router == "sigmoid_norm" ? 2u : c.router == "softmax" ? 1u : 0u;
        gemm(w.router, PB_, d, PRL_, 0, E, nt);
        // a short prompt: guess the next MoE layer's experts from these rows with its own router
        int gl = -1;
        if (ecache_ && opt_.prefetch && gopt_.prefill_guess > 0 && (int64_t)nt * topk < 4 * E && nt <= (int)kGuessRows && PRLG_.bytes) {
            for (int j = il + 1; j < c.n_layer; ++j) if (c.layers[j].moe()) { gl = j; break; }
            if (gl >= 0) gemm(lw_[gl].router, PB_, d, PRLG_, 0, E, nt);
        }
        if (gopt_.seq_kernels) {
            Launch l;
            l.fn = "router_topk_seq";
            TopkArgsH ta{(uint32_t)E, (uint32_t)topk, mode};
            l.args = {B(PRL_), B(PIDS_), B(PWTS_), V(ta)};
            l.grid[0] = (uint32_t)nt;
            dev_->launch(l);
        } else {
            for (int t = 0; t < nt; ++t) {
                Launch l;
                l.fn = "router_topk";
                TopkArgsH ta{(uint32_t)E, (uint32_t)topk, mode};
                l.args = {B(PRL_, (uint64_t)t * E * 4), B(PIDS_, (uint64_t)t * topk * 4), B(PWTS_, (uint64_t)t * topk * 4), V(ta)};
                dev_->launch(l);
            }
        }
        // the shared expert (and its gate) over the chunk's rows: rows after the pair rows of PYS_
        auto shared_rows = [&]() {
            const uint32_t sff = (uint32_t)w.sh_gate.rows;
            const uint64_t yo = (uint64_t)nt * topk * d * 4;
            gemm(w.sh_gate, PB_, d, PHG_, 0, sff, nt);
            gemm(w.sh_up, PB_, d, PHU_, 0, sff, nt);
            swiglu(PHG_, 0, PHU_, 0, sff, sff, (uint32_t)nt);
            gemm(w.sh_down, PHS_, sff, PYS_, yo, d, nt);
            if (w.sh_gate_inp)
                gemm_raw(T_F32, arena_, {&offs_tab_, (uint64_t)w.sh_gate_inp.slot * 8}, {&GD_, 0}, {&IDN_, 0}, {&IDN_, 0}, 1, 1,
                         (uint32_t)d, (uint64_t)d * 4, d, 1, {&PB_, 0}, {&PSG_, 0});
        };
        // round 59: a short chunk (spin on) runs the shared expert while the host routes, as decode
        // does (sync_mode 2), so the GPU still has work when the experts arrive instead of going idle
        // (round 58 Mac: 1.5 to 2.5 ms of start-up gap at each of a short turn's 40 router syncs).
        // Same kernels on the same inputs, only queued earlier; its scratch rows are written before
        // the routed experts reuse them, in queue order.
        const bool sh_early = w.sh_gate && gopt_.prefill_overlap > 0 && dev_->spin_flush && gopt_.sync_mode >= 2 &&
                              !dev_->per_kernel;
        if (sh_early) {
            static bool said = false;
            if (!said) { said = true; std::fprintf(stderr, "gpu: shared expert runs while the host routes (short prompt chunks)\n"); }
            const uint64_t mk = dev_->signal_mark();
            shared_rows();
            sync_to(mk);
        } else
            flush();
        // group the chunk's (token, expert) pairs by expert
        const int* ids = PIDS_.as<int>();
        if (opt_.tail_warm >= 0) note_tail(il, ids, nt, topk);
        std::vector<std::vector<uint32_t>> by_e((size_t)E);
        for (int p = 0; p < nt * topk; ++p) {
            QE_CHECK(ids[p] >= 0 && ids[p] < E, "router returned expert %d", ids[p]);
            by_e[(size_t)ids[p]].push_back((uint32_t)p);
        }
        std::vector<int> used;
        for (int e = 0; e < E; ++e) if (!by_e[(size_t)e].empty()) used.push_back(e);
        // the next MoE layer will need most of its experts too: start reading them now, so the SSD
        // works while the device computes this layer (only when the chunk is large enough)
        int nl = -1;
        for (int j = il + 1; j < c.n_layer; ++j) if (c.layers[j].moe()) { nl = j; break; }
        const DBuf& wb = ecache_ ? ecache_buf_ : arena_;
        const GTensor* tin = L.get(w.fused_gu ? "exp_gate_up" : "exp_gate");
        const uint32_t ff = (uint32_t)(w.fused_gu ? tin->ne[1] / 2 : tin->ne[1]);
        // experts in batches the cache can pin at once
        const size_t batch = ecache_ ? (size_t)std::max(1, ecache_->layer_slots(il) / 2) : used.size();
        uint32_t* xt = XT_.as<uint32_t>();
        uint32_t* xp = XP_.as<uint32_t>();
        uint32_t* grp = GRP_.as<uint32_t>();
        uint64_t* go = GOFF_.as<uint64_t>();
        for (size_t b0 = 0; b0 < used.size(); b0 += batch) {
            const size_t b1 = std::min(used.size(), b0 + batch), G = b1 - b0;
            std::vector<int> es(used.begin() + (long)b0, used.begin() + (long)b1);
            std::vector<const uint8_t*> slots;
            if (ecache_) {
                uint64_t hits = 0;
                const double t0 = now_sec();
                slots = ecache_->acquire_many(il, es, &hits);
                io_s += now_sec() - t0;
                stats.expert_hits += hits;
                stats.expert_misses += G - hits;
                for (int e : es) held_.push_back({il, e});
                if (b0 == 0 && gl >= 0) {
                    // union of each row's top-k under the next layer's router; entered as guesses, so
                    // they only take slots ranked below a fresh half access (the decode set stays)
                    const float* rl = PRLG_.as<float>();
                    std::vector<char> want((size_t)E, 0);
                    std::vector<int> ix((size_t)E);
                    for (int t = 0; t < nt; ++t) {
                        const float* r = rl + (size_t)t * E;
                        std::iota(ix.begin(), ix.end(), 0);
                        std::partial_sort(ix.begin(), ix.begin() + topk, ix.end(), [&](int x, int y) { return r[x] > r[y]; });
                        for (int q = 0; q < topk; ++q) want[(size_t)ix[(size_t)q]] = 1;
                    }
                    std::vector<int> gs;
                    for (int e = 0; e < E; ++e) if (want[(size_t)e]) gs.push_back(e);
                    ecache_->load_ahead(gl, gs, false, true);
                }
                if (b0 == 0 && nl >= 0 && opt_.prefetch && (int64_t)nt * topk >= 4 * E) {
                    std::vector<int> all((size_t)E);
                    std::iota(all.begin(), all.end(), 0);
                    // round 52: several layers ahead, held until used, so the SSD keeps reading
                    // through the attention layers' long compute in deep prompts
                    const int depth = std::max(1, gopt_.prefill_ahead);
                    for (int j = nl, got = 0; j < c.n_layer && got < depth; ++j) {
                        if (!c.layers[j].moe()) continue;
                        ecache_->load_ahead(j, all, depth > 1);
                        ++got;
                    }
                }
            }
            uint32_t at = 0, maxc = 0;
            for (size_t g = 0; g < G; ++g) {
                const int e = es[g];
                maxc = std::max(maxc, (uint32_t)by_e[(size_t)e].size());
                grp[2 * g] = at;
                grp[2 * g + 1] = (uint32_t)by_e[(size_t)e].size();
                for (uint32_t p : by_e[(size_t)e]) { xt[at] = p / (uint32_t)topk; xp[at] = p; ++at; }
                if (ecache_) {
                    const auto& po = ecache_->part_offsets(il);
                    const uint64_t base = (uint64_t)(slots[g] - ecache_mem_);
                    if (w.fused_gu) { go[g] = base + po[0]; go[2 * G + g] = base + po[1]; }
                    else { go[g] = base + po[0]; go[G + g] = base + po[1]; go[2 * G + g] = base + po[2]; }
                } else {
                    if (w.fused_gu) go[g] = w.exp_arena_off[2] + (uint64_t)e * w.exp_stride[2];
                    else {
                        go[g] = w.exp_arena_off[0] + (uint64_t)e * w.exp_stride[0];
                        go[G + g] = w.exp_arena_off[1] + (uint64_t)e * w.exp_stride[1];
                    }
                    go[2 * G + g] = w.exp_arena_off[3] + (uint64_t)e * w.exp_stride[3];
                }
            }
            const int avg = (int)(at / (uint32_t)G);
            if (w.fused_gu) {
                gemm_raw(w.eg_type, wb, {&GOFF_, 0}, {&GRP_, 0}, {&XT_, 0}, {&XP_, 0}, (int)G, 2 * ff, (uint32_t)d, w.eg_rb, d, 2 * ff,
                         {&PB_, 0}, {&PHG_, 0}, avg, (int)maxc);
            } else {
                gemm_raw(w.eg_type, wb, {&GOFF_, 0}, {&GRP_, 0}, {&XT_, 0}, {&XP_, 0}, (int)G, ff, (uint32_t)d, w.eg_rb, d, ff,
                         {&PB_, 0}, {&PHG_, 0}, avg, (int)maxc);
                gemm_raw(w.eu_type, wb, {&GOFF_, G * 8}, {&GRP_, 0}, {&XT_, 0}, {&XP_, 0}, (int)G, ff, (uint32_t)d, w.eg_rb, d, ff,
                         {&PB_, 0}, {&PHU_, 0}, avg, (int)maxc);
            }
            // the down projection reads and writes pair rows
            if (w.fused_gu) swiglu(PHG_, 0, PHG_, (uint64_t)ff * 4, ff, 2 * ff, (uint32_t)(nt * topk));
            else swiglu(PHG_, 0, PHU_, 0, ff, ff, (uint32_t)(nt * topk));
            gemm_raw(w.ed_type, wb, {&GOFF_, 2 * G * 8}, {&GRP_, 0}, {&XP_, 0}, {&XP_, 0}, (int)G, (uint32_t)d, ff, w.ed_rb, ff, d,
                     {&PHS_, 0}, {&PYS_, 0}, avg, (int)maxc);
            if (b1 < used.size()) flush();  // the next batch rewrites the group tables
        }
        if (gopt_.seq_kernels) {
            Launch l;
            l.fn = "moe_combine_seq";
            MixArgsH ma{(uint32_t)d, (uint32_t)topk, 0};
            l.args = {B(PYS_), B(PWTS_), B(PT_), V(ma), V((uint32_t)nt)};
            l.grid[0] = (uint32_t)(d * nt);
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        } else {
            for (int t = 0; t < nt; ++t) {
                Launch l;
                l.fn = "moe_combine";
                MixArgsH ma{(uint32_t)d, (uint32_t)topk, 0};
                l.args = {B(PYS_, (uint64_t)t * topk * d * 4), B(PWTS_, (uint64_t)t * topk * 4), B(PT_, (uint64_t)t * d * 4), V(ma)};
                l.grid[0] = (uint32_t)d;
                l.tg[0] = 256;
                l.by_threads = true;
                dev_->launch(l);
            }
        }
        if (ecache_) ecache_->step();
        if (w.sh_gate) {
            const uint64_t yo = (uint64_t)nt * topk * d * 4;  // shared-expert rows after the pair rows
            if (!sh_early) shared_rows();
            if (w.sh_gate_inp) {
                if (gopt_.seq_kernels) {
                    Launch l;
                    l.fn = "add_sig_seq";
                    l.args = {B(PT_), B(PYS_, yo), B(PSG_), V(std::array<uint32_t, 2>{(uint32_t)d, (uint32_t)nt})};
                    l.grid[0] = (uint32_t)(d * nt);
                    l.tg[0] = 256;
                    l.by_threads = true;
                    dev_->launch(l);
                } else
                for (int t = 0; t < nt; ++t) {
                    Launch l;
                    l.fn = "add_sig";
                    l.args = {B(PT_, (uint64_t)t * d * 4), B(PYS_, yo + (uint64_t)t * d * 4), B(PSG_, (uint64_t)t * 4)};
                    l.grid[0] = (uint32_t)d;
                    l.tg[0] = 256;
                    l.by_threads = true;
                    dev_->launch(l);
                }
            } else {
                Launch l;
                l.fn = "add_scaled";
                l.args = {B(PT_), B(PYS_, yo), V(1.0f)};
                l.grid[0] = (uint32_t)(nt * d);
                l.tg[0] = 256;
                l.by_threads = true;
                dev_->launch(l);
            }
        }
    } else if (w.ffn_gate) {
        const uint32_t ff = (uint32_t)w.ffn_gate.rows;
        gemm(w.ffn_gate, PB_, d, PHG_, 0, ff, nt);
        gemm(w.ffn_up, PB_, d, PHU_, 0, ff, nt);
        swiglu(PHG_, 0, PHU_, 0, ff, ff, (uint32_t)nt);
        gemm(w.ffn_down, PHS_, ff, PT_, 0, d, nt);
    } else {
        flush();
        std::memset(PT_.host, 0, (size_t)nt * d * 4);
    }
}

// ---------------------------------------------------------------- state
// prefill workspace for one chunk (estimate used by the memory plan; matches the allocation in load_gpu
// up to the attention and delta-net rows, which are small next to the expert rows)
double GpuModel::extra_workspace_bytes() const {
    const ArchConfig& c = cfg_;
    const double P = std::max(0, gopt_.prefill_chunk), K = std::max(1, c.n_expert_used);
    const double ff = std::max({c.expert_ff, c.shared_ff, 1});
    // gated residual on the device: streams, normed streams and gate logits per token (3 n d), plus down/rank rows
    double gr = c.hc_n > 1 ? 3.0 * c.hc_n * c.n_embd + 2.0 * (c.hc_rank + c.hc_n) + c.hc_n : 0;
    if (c.engram()) gr += (double)(c.ple_ngram - 1) * c.ple_heads * c.ple_dim + (c.hc_n + 1.0) * c.n_embd;  // n-gram rows, keys, value
    double sup = 0;  // super-chunk spans: streams plus rope and n-gram rows for every token of the span
    if (P >= 2 && c.hc_n > 1 && gopt_.super_chunk > P)
        sup = std::floor(gopt_.super_chunk / P) * P * 4.0 * (c.hc_n * c.n_embd + std::max(1, c.rope_dims) +
                                                            (c.engram() ? (c.ple_ngram - 1.0) * c.ple_heads * c.ple_dim : 0.0));
    double moe = 0;  // MoE rows beyond one chunk when the MoE runs over several chunks of a span
    if (P >= 2 && c.hc_n > 1 && gopt_.super_chunk > P && gopt_.moe_span > P) {
        const double M = std::min(std::floor(gopt_.moe_span / P) * P, std::floor(gopt_.super_chunk / P) * P);
        if (M > P) moe = (M - P) * 4 * (K * (4 * ff + c.n_embd) + 3.0 * c.n_embd + c.n_expert + 5 * K + 1);
    }
    const double qsa = opt_.qsa ? P * 4.0 * c.idx_dim : 0;  // round 40 picker keys of a prompt chunk
    return P < 2 ? 0 : P * 4 * (K * (4 * ff + c.n_embd) + 20.0 * c.n_embd + c.n_expert + 4 * K + gr) + sup + moe + qsa;
}

void GpuModel::workspace_pages(bool release) {
    if (!gopt_.release_ws) return;
    for (const DBuf* b : {&PX_, &PA_, &PB_, &PT_, &PQ_, &PK_, &PV_, &PO_, &PPROJ_, &PZ_, &PO2_, &PRL_, &PHG_, &PHU_, &PHS_, &PYS_,
                          &PPO_, &PPML_, &PH_, &PXN_, &PG_, &PEGE_, &PEGK_, &PEGV_, &HS_, &CSS_, &EGS_, &PIK_, &PQH_})
        dev_->scratch_pages(*b, release);
}

bool GpuModel::fake_past(int n, int32_t tok) {
    if (n <= 0 || n >= opt_.n_ctx) return false;
    std::mt19937 r(7);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!kc_[il].host) continue;
        // only the first n positions matter; fill them so attention reads real bytes
        const int nkv = cfg_.n_head_kv;
        const size_t kb = kc_[il].bytes / opt_.n_ctx * n, vb = vc_[il].bytes / opt_.n_ctx * n;
        uint8_t* k = kc_[il].as<uint8_t>(); uint8_t* v = vc_[il].as<uint8_t>();
        for (size_t i = 0; i < kb; ++i) k[i] = (uint8_t)r();
        for (size_t i = 0; i < vb; ++i) v[i] = (uint8_t)r();
        float* ks = ks_[il].as<float>(); float* vs = vs_[il].as<float>();
        for (size_t i = 0; i < (size_t)n * nkv; ++i) ks[i] = vs[i] = 0.01f;
        if (il < (int)ipool_.size() && ipool_[il].host) {  // picker keys of the fake blocks
            float* p = ipool_[il].as<float>();
            const size_t m = std::min(ipool_[il].bytes / 4, (size_t)(n / qsa_bs(il)) * (size_t)cfg_.idx_dim);
            for (size_t i = 0; i < m; ++i) p[i] = (float)((int)(r() % 2001) - 1000) / 1000.0f;
        }
    }
    reset_state();
    snaps_.clear();
    lin_trunc(0);
    cur_.assign(n, tok);
    return true;
}

void GpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (conv_[il].host) std::memset(conv_[il].host, 0, conv_[il].bytes);
        if (S_[il].host) std::memset(S_[il].host, 0, S_[il].bytes);
    }
    std::fill(eg_ring_.begin(), eg_ring_.end(), 0.f);
}

// round 52: the KV cache is position-major in host-visible buffers, so saved rows are read and
// written in place (the device is idle between requests)
size_t GpuModel::kv_row_bytes(int il, int w) const {
    if (!opt_.kv_q8 || opt_.qsa || il >= (int)kc_.size() || !kc_[(size_t)il].host) return 0;
    return CpuModel::kv_row_bytes(il, w);
}

uint8_t* GpuModel::kv_rows(int il, int w, int p0, int cnt) {
    const DBuf& b = w == 0 ? kc_[(size_t)il] : w == 1 ? vc_[(size_t)il] : w == 2 ? ks_[(size_t)il] : vs_[(size_t)il];
    const size_t r = CpuModel::kv_row_bytes(il, w);
    QE_CHECK((size_t)(p0 + cnt) * r <= b.bytes, "KV rows out of range");
    return b.as<uint8_t>() + (size_t)p0 * r;
}

void GpuModel::capture_into(Snapshot& s) {
    s.pos = (int)cur_.size();
    s.delta.resize(cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) { s.delta[il].conv.clear(); s.delta[il].S.clear(); continue; }
        s.delta[il].conv.assign(conv_[il].as<float>(), conv_[il].as<float>() + conv_[il].bytes / 4);
        s.delta[il].S.assign(S_[il].as<float>(), S_[il].as<float>() + S_[il].bytes / 4);
    }
    s.eg = eg_ring_;
    s.qring.clear();
    for (size_t il = 0; il < iring_.size(); ++il)
        if (iring_[il].host) s.qring.insert(s.qring.end(), iring_[il].as<float>(), iring_[il].as<float>() + iring_[il].bytes / 4);
}

void GpuModel::restore(const Snapshot& s) {
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) continue;
        std::memcpy(conv_[il].host, s.delta[il].conv.data(), conv_[il].bytes);
        std::memcpy(S_[il].host, s.delta[il].S.data(), S_[il].bytes);
    }
    if (!s.eg.empty()) eg_ring_ = s.eg;
    size_t at = 0;
    for (size_t il = 0; il < iring_.size(); ++il)
        if (iring_[il].host && at + iring_[il].bytes / 4 <= s.qring.size()) {
            std::memcpy(iring_[il].host, s.qring.data() + at, iring_[il].bytes);
            at += iring_[il].bytes / 4;
        }
    lin_trunc((size_t)s.pos);
    cur_.resize((size_t)s.pos);
}

}  // namespace qe
