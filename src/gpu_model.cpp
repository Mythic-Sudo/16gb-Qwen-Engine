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
static_assert(sizeof(GemvArgsH) == 32, "GemvArgs layout");
static_assert(sizeof(DnArgsH) == 40, "DnArgs layout");


GpuModel::~GpuModel() {
    if (arena_host_) munmap(arena_host_, arena_bytes_);
}

std::string GpuModel::gemv_name(uint32_t type, uint32_t ncols) const {
    if (type == T_IQ4_XS && gopt_.fast_iq4xs && ncols % 256 == 0 && dev_->has_kernel("gemv_iq4_xs_fast_r4"))
        return "gemv_iq4_xs_fast_r4";
    std::string s = "gemv_";
    for (const char* p = qname(type); *p; ++p) s += (char)std::tolower((unsigned char)*p);
    return s;
}

GpuModel::W GpuModel::add_weight(const GTensor* t, bool as_vec) {
    W w;
    if (!t) return w;
    w.t = t;
    w.cols = t->ne[0];
    w.rows = t->nelements() / t->ne[0];
    w.type = as_vec ? (uint32_t)T_F32 : t->type;
    w.row_bytes = qrow_bytes(w.type, w.cols);
    w.off = arena_bytes_;  // during the sizing pass: running total
    arena_bytes_ = align_up(arena_bytes_ + w.row_bytes * (uint64_t)w.rows, 256);
    w.slot = (int)offs_host_.size();
    offs_host_.push_back(w.off);
    return w;
}

bool GpuModel::load_gpu(const std::string& path, const CpuOptions& o, const GpuOptions& g, Device* dev, std::string* err) {
    if (!load(path, o, err)) return false;
    dev_ = dev;
    gopt_ = g;
    const ArchConfig& c = cfg_;
    if (c.hc_n > 1 || ple_on())
        std::fprintf(stderr, "gpu: hyper-connection / per-layer-embedding math runs on the CPU between device steps "
                             "(extra syncs per layer until the real forms are known)\n");
    if (!o.kv_q8) { *err = "GPU path needs the 8-bit KV cache"; return false; }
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
        w.ba = matw(L, "ssm_ba"); w.beta = matw(L, "ssm_beta"); w.alpha = matw(L, "ssm_alpha");
        w.conv = vecw(L, "ssm_conv"); w.conv_b = vecw(L, "ssm_conv_b"); w.dt = vecw(L, "ssm_dt"); w.a = vecw(L, "ssm_a");
        w.ssm_norm = vecw(L, "ssm_norm"); w.ssm_out = matw(L, "ssm_out");
        w.router = matw(L, "router");
        w.sh_gate = matw(L, "sh_gate"); w.sh_up = matw(L, "sh_up"); w.sh_down = matw(L, "sh_down");
        w.sh_gate_inp = vecw(L, "sh_gate_inp");
        w.ffn_gate = matw(L, "ffn_gate"); w.ffn_up = matw(L, "ffn_up"); w.ffn_down = matw(L, "ffn_down");
        if (L.kind == LayerKind::DELTA_NET && !w.ssm_norm) { *err = "delta-net layer without ssm_norm"; return false; }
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
        if (experts_resident_)
            for (const LayerDesc& L : c.layers)
                if (L.moe())
                    for (const char* r : {"exp_gate", "exp_up", "exp_gate_up", "exp_down"})
                        if (const GTensor* t = L.get(r)) {
                            const int p = std::string(r) == "exp_gate" ? 0 : std::string(r) == "exp_up" ? 1 : std::string(r) == "exp_gate_up" ? 2 : 3;
                            QE_CHECK(fs.pread(arena_host_ + lw_[L.il].exp_arena_off[p], t->nbytes, t->file_offset), "read %s",
                                     t->name.c_str());
                        }
        fill(out_norm_);
        fill(output_);
        // token embeddings are read one row per token (see forward); keep a file handle for that
    }
    arena_ = dev_->wrap(arena_host_, arena_bytes_);
    offs_tab_ = dev_->alloc(offs_host_.size() * 8);
    std::memcpy(offs_tab_.host, offs_host_.data(), offs_host_.size() * 8);
    if (ecache_) ecache_buf_ = dev_->wrap(ecache_mem_, ecache_bytes_);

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
    qf_ = dev_->alloc(max_q * 4); k_ = dev_->alloc((size_t)nkv * hd * 4 + 4); v_ = dev_->alloc((size_t)nkv * hdv * 4 + 4);
    o_ = dev_->alloc((size_t)nh * hdv * 4 + 4);
    po_ = dev_->alloc((size_t)nh * max_chunks_ * hdv * 4 + 4);
    pml_ = dev_->alloc((size_t)nh * max_chunks_ * 2 * 4 + 4);
    cs_ = dev_->alloc((size_t)std::max(1, c.rope_dims) * 4);
    dproj_ = dev_->alloc(max_proj * 4); dx_ = dev_->alloc((size_t)conv_dim * 4 + 4); dz_ = dev_->alloc((size_t)nv * dv * 4 + 4);
    dba_ = dev_->alloc((size_t)2 * nv * 4 + 4); dy_ = dev_->alloc((size_t)conv_dim * 4 + 4);
    do_ = dev_->alloc((size_t)nv * dv * 4 + 4); do2_ = dev_->alloc((size_t)nv * dv * 4 + 4);
    logits_buf_ = dev_->alloc((size_t)output_.rows * 4);
    rids_ = dev_->alloc((size_t)c.n_layer * topk * 4); rwts_ = dev_->alloc((size_t)c.n_layer * topk * 4);
    pred_logits_ = dev_->alloc((size_t)2 * E * 4);
    eoffs_ = dev_->alloc((size_t)c.n_layer * 3 * topk * 8);
    hg_ = dev_->alloc((size_t)topk * 2 * max_ff * 4); hu_ = dev_->alloc((size_t)topk * max_ff * 4);
    hs_ = dev_->alloc((size_t)topk * max_ff * 4); ys_ = dev_->alloc((size_t)(topk + 1) * d * 4); sgl_ = dev_->alloc(16);
    std::fprintf(stderr, "gpu: %s, resident weights %.2f GB, state at n_ctx %d: %.2f GB\n", dev_->name().c_str(), arena_bytes_ / 1e9,
                 nctx, state_bytes_ / 1e9);
    return true;
}

// ---------------------------------------------------------------- launch helpers
void GpuModel::gemv_raw(uint32_t type, const DBuf& wbuf, const DBuf& offs, uint64_t offs_at, int nmat, uint32_t nrows,
                        uint32_t ncols, uint64_t row_bytes, uint32_t x_stride, uint32_t y_stride, const DBuf& x, uint64_t xoff,
                        const DBuf& y, uint64_t yoff) {
    Launch l;
    l.fn = gemv_name(type, ncols);
    const bool fast = l.fn.find("_fast_r") != std::string::npos;
    const uint32_t NR = fast ? (uint32_t)(l.fn.back() - '0') : 4, SG = (uint32_t)std::max(1, gopt_.gemv_sg);
    GemvArgsH ga{nrows, ncols, row_bytes, 0, x_stride, y_stride};
    l.args = {B(wbuf), B(x, xoff), B(y, yoff), V(ga), B(offs, offs_at)};
    l.grid[0] = (nrows + NR * SG - 1) / (NR * SG);
    l.grid[2] = (uint32_t)nmat;
    l.tg[0] = 32 * SG;
    if (fast) l.tg_mem = 64;
    dev_->launch(l);
}

void GpuModel::gemv(const W& w, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff) {
    gemv_raw(w.type, arena_, offs_tab_, (uint64_t)w.slot * 8, 1, (uint32_t)w.rows, (uint32_t)w.cols, w.row_bytes, 0, 0, x, xoff, y, yoff);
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

void GpuModel::flush() {
    dev_->flush();
    ++syncs;
    if (ecache_)
        for (auto& h : held_) ecache_->release(h.first, h.second);
    held_.clear();
}

// ---------------------------------------------------------------- layers
void GpuModel::attn_layer(int il, int pos) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nh = c.n_head, nkv = c.n_head_kv, hd = c.hd_k, hdv = c.hd_v;
    const int rd = std::min(c.rope_dims, hd);
    uint32_t qstride = hd;
    uint64_t gate_off = 0;
    bool has_gate = false;
    if (c.q_gate == ArchConfig::QG_PER_HEAD) { qstride = 2 * hd; gate_off = (uint64_t)hd * 4; has_gate = true; }
    else if (c.q_gate == ArchConfig::QG_SPLIT) { gate_off = (uint64_t)nh * hd * 4; has_gate = true; }
    gemv(w.wq, a_, 0, qf_, 0);
    gemv(w.wk, a_, 0, k_, 0);
    gemv(w.wv, a_, 0, v_, 0);
    norm_rows(qf_, 0, w.q_norm, qf_, 0, hd, nh, (int)qstride, c.norm_plus_one);
    norm_rows(k_, 0, w.k_norm, k_, 0, hd, nkv, hd, c.norm_plus_one);
    if (rd >= 2) {
        for (int which = 0; which < 2; ++which) {
            Launch l;
            l.fn = "rope";
            RopeArgsH ra{(uint32_t)(which ? nkv : nh), (uint32_t)hd, (uint32_t)rd, c.rope_neox ? 1u : 0u, which ? (uint32_t)hd : qstride};
            l.args = {B(which ? k_ : qf_), B(cs_), V(ra)};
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
        l.args = {B(k_), B(v_), B(kc_[il]), B(vc_[il]), B(ks_[il]), B(vs_[il]), V(ka)};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = 2;
        dev_->launch(l);
    }
    const uint32_t T = (uint32_t)pos + 1, chunk = (uint32_t)gopt_.attn_chunk, nch = (T + chunk - 1) / chunk;
    QE_CHECK((int)nch <= max_chunks_, "position past the context");
    {
        Launch l;
        l.fn = "attn_decode_partial";
        AttnArgsH aa{(uint32_t)nh, (uint32_t)nkv, (uint32_t)hd, (uint32_t)hdv, T, chunk, 1.0f / std::sqrt((float)hd), qstride};
        l.args = {B(qf_), B(kc_[il]), B(ks_[il]), B(vc_[il]), B(vs_[il]), B(po_), B(pml_), V(aa)};
        l.grid[0] = (uint32_t)nkv;
        l.grid[1] = nch;
        const uint32_t G = (uint32_t)(nh / nkv);
        l.tg_mem = 4 * (G * hd + G * chunk);
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "attn_combine";
        CombArgsH ca{(uint32_t)nh, (uint32_t)hdv, nch, has_gate ? 1u : 0u, qstride};
        l.args = {B(po_), B(pml_), B(qf_, gate_off), B(o_), V(ca)};
        l.grid[0] = (uint32_t)hdv;
        l.grid[1] = (uint32_t)nh;
        l.tg[0] = (uint32_t)std::min(hdv, 128);
        l.by_threads = true;
        dev_->launch(l);
    }
    gemv(w.wo, o_, 0, t_, 0);
}

void GpuModel::delta_layer(int il) {
    const LayerW& w = lw_[il];
    const ArchConfig& c = cfg_;
    const int nk = c.ssm_nk, nv = c.ssm_nv, dk = c.ssm_dk, dv = c.ssm_dv, K = c.ssm_conv;
    const int conv_dim = 2 * nk * dk + nv * dv;
    DnArgsH da{(uint32_t)nk, (uint32_t)dk, (uint32_t)nv, (uint32_t)dv, (uint32_t)K, 0, c.ba_grouped ? 1u : 0u,
               c.vhead_interleave ? 1u : 0u, c.ssm_a_is_log ? 1u : 0u, w.conv_b ? 1u : 0u};
    const DBuf* xsrc = &dproj_;
    auto unpack = [&](uint32_t layout, uint32_t n) {
        Launch l;
        l.fn = "dn_unpack";
        DnArgsH u = da;
        u.layout = layout;
        l.args = {B(dproj_), B(dx_), B(dz_), V(u)};
        l.grid[0] = n;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
        xsrc = &dx_;
    };
    if (w.qkvz) {
        gemv(w.qkvz, a_, 0, dproj_, 0);
        unpack(2, (uint32_t)(conv_dim + nv * dv));
    } else {
        gemv(w.qkv, a_, 0, dproj_, 0);
        if (c.qkv_grouped) unpack(1, (uint32_t)conv_dim);
        gemv(w.z, a_, 0, dz_, 0);
    }
    if (w.ba) {
        gemv(w.ba, a_, 0, dba_, 0);
    } else {
        gemv(w.beta, a_, 0, dba_, 0);
        gemv(w.alpha, a_, 0, dba_, (uint64_t)nv * 4);
        da.ba_grouped = 0;
    }
    {
        Launch l;
        l.fn = "dn_conv";
        l.args = {B(*xsrc), B(conv_[il]), B(arena_, w.conv.off), w.conv_b ? B(arena_, w.conv_b.off) : B(arena_, w.conv.off), B(dy_), V(da)};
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
        l.args = {B(dy_), B(dba_), B(arena_, w.a.off), B(arena_, w.dt.off), B(S_[il]), B(do_), V(da)};
        l.grid[0] = (uint32_t)dv;
        l.grid[1] = (uint32_t)nv;
        l.tg[0] = (uint32_t)std::min(dv, 128);
        l.by_threads = true;
        dev_->launch(l);
    }
    {
        Launch l;
        l.fn = "rms_norm_gate";
        NormArgsH na{(uint32_t)dv, (uint32_t)nv, c.rms_eps, 0.0f, 1u, (uint32_t)dv};
        l.args = {B(do_), B(arena_, w.ssm_norm.off), B(dz_), B(do2_), V(na)};
        l.grid[0] = (uint32_t)nv;
        dev_->launch(l);
    }
    gemv(w.ssm_out, do2_, 0, t_, 0);
}

void GpuModel::ffn_layer(int il) {
    const LayerW& w = lw_[il];
    const LayerDesc& L = cfg_.layers[il];
    const ArchConfig& c = cfg_;
    const int d = c.n_embd;
    auto swiglu = [&](const DBuf& g, uint64_t goff, const DBuf& u, uint64_t uoff, uint32_t ff, uint32_t gstride, uint32_t nmat) {
        Launch l;
        l.fn = "swiglu_s";
        SwArgsH sa{ff, gstride, ff * nmat};
        l.args = {B(g, goff), B(u, uoff), B(hs_), V(sa)};
        l.grid[0] = ff * nmat;
        l.tg[0] = 256;
        l.by_threads = true;
        dev_->launch(l);
    };
    if (L.moe()) {
        const int E = c.n_expert, topk = c.n_expert_used;
        const uint32_t mode = c.router == "sigmoid_norm" ? 2u : c.router == "softmax" ? 1u : 0u;
        gemv(w.router, b_, 0, pred_logits_, 0);
        {
            Launch l;
            l.fn = "router_topk";
            TopkArgsH ta{(uint32_t)E, (uint32_t)topk, mode};
            l.args = {B(pred_logits_), B(rids_, (uint64_t)il * topk * 4), B(rwts_, (uint64_t)il * topk * 4), V(ta)};
            dev_->launch(l);
        }
        // next MoE layer's router on this input: a guess at its experts (prefetch, recall stats)
        int nl = -1;
        if ((ecache_ && opt_.prefetch) || trace_routing)
            for (int j = il + 1; j < c.n_layer; ++j)
                if (c.layers[j].moe()) { nl = j; break; }
        if (nl >= 0) gemv(lw_[nl].router, b_, 0, pred_logits_, (uint64_t)E * 4);
        flush();
        const int* ids = rids_.as<int>() + (size_t)il * topk;
        if (trace_routing) {
            routing_trace.emplace_back(ids, ids + topk);
            if (pred_layer_ == il) {
                for (int j = 0; j < topk; ++j)
                    for (size_t g = 0; g < pred_ids_.size(); ++g)
                        if (pred_ids_[g] == ids[j]) { stats.pred_hit_k += g < (size_t)topk; stats.pred_hit_k12 += g < (size_t)topk + 4; }
                stats.pred_total += topk;
            }
            pred_layer_ = -1;
        }
        if (nl >= 0) {
            const float* rn = pred_logits_.as<float>() + E;
            std::vector<int> ni((size_t)E);
            std::iota(ni.begin(), ni.end(), 0);
            const int keep = std::min(E, topk + 4);
            std::partial_sort(ni.begin(), ni.begin() + keep, ni.end(), [&](int x, int y) { return rn[x] > rn[y]; });
            if (ecache_ && opt_.prefetch)
                for (int j = 0; j < topk; ++j) ecache_->prefetch(nl, ni[j]);
            if (trace_routing) { pred_layer_ = nl; pred_ids_.assign(ni.begin(), ni.begin() + keep); }
        }
        // slot offsets of the chosen experts: gate (or gate_up), up, down
        uint64_t* eo = eoffs_.as<uint64_t>() + (size_t)il * 3 * topk;
        for (int j = 0; j < topk; ++j) {
            const int e = ids[j];
            QE_CHECK(e >= 0 && e < E, "router returned expert %d", e);
            if (ecache_) {
                bool hit = false;
                const uint8_t* s = ecache_->acquire(il, e, &hit);
                (hit ? stats.expert_hits : stats.expert_misses)++;
                held_.push_back({il, e});
                const auto& po = ecache_->part_offsets(il);
                const uint64_t base = (uint64_t)(s - ecache_mem_);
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
        const DBuf& wb = ecache_ ? ecache_buf_ : arena_;
        const uint64_t eo_at = (uint64_t)il * 3 * topk * 8;
        const GTensor* tin = L.get(w.fused_gu ? "exp_gate_up" : "exp_gate");
        const uint32_t ff = (uint32_t)(w.fused_gu ? tin->ne[1] / 2 : tin->ne[1]);
        if (w.fused_gu) {
            gemv_raw(w.eg_type, wb, eoffs_, eo_at, topk, 2 * ff, (uint32_t)d, w.eg_rb, 0, 2 * ff, b_, 0, hg_, 0);
            swiglu(hg_, 0, hg_, (uint64_t)ff * 4, ff, 2 * ff, (uint32_t)topk);
        } else {
            gemv_raw(w.eg_type, wb, eoffs_, eo_at, topk, ff, (uint32_t)d, w.eg_rb, 0, ff, b_, 0, hg_, 0);
            gemv_raw(w.eu_type, wb, eoffs_, eo_at + (uint64_t)topk * 8, topk, ff, (uint32_t)d, w.eg_rb, 0, ff, b_, 0, hu_, 0);
            swiglu(hg_, 0, hu_, 0, ff, ff, (uint32_t)topk);
        }
        gemv_raw(w.ed_type, wb, eoffs_, eo_at + (uint64_t)2 * topk * 8, topk, (uint32_t)d, ff, w.ed_rb, ff, (uint32_t)d, hs_, 0, ys_, 0);
        {
            Launch l;
            l.fn = "moe_combine";
            MixArgsH ma{(uint32_t)d, (uint32_t)topk, 0};
            l.args = {B(ys_), B(rwts_, (uint64_t)il * topk * 4), B(t_), V(ma)};
            l.grid[0] = (uint32_t)d;
            l.tg[0] = 256;
            l.by_threads = true;
            dev_->launch(l);
        }
        if (w.sh_gate) {
            const uint32_t sff = (uint32_t)w.sh_gate.rows;
            const uint64_t yo = (uint64_t)topk * d * 4;
            gemv(w.sh_gate, b_, 0, hg_, 0);
            gemv(w.sh_up, b_, 0, hu_, 0);
            swiglu(hg_, 0, hu_, 0, sff, sff, 1);
            gemv(w.sh_down, hs_, 0, ys_, yo);
            if (w.sh_gate_inp) {
                gemv_raw(T_F32, arena_, offs_tab_, (uint64_t)w.sh_gate_inp.slot * 8, 1, 1, (uint32_t)d, (uint64_t)d * 4, 0, 0, b_, 0, sgl_, 0);
                Launch l;
                l.fn = "add_sig";
                l.args = {B(t_), B(ys_, yo), B(sgl_)};
                l.grid[0] = (uint32_t)d;
                l.tg[0] = 256;
                l.by_threads = true;
                dev_->launch(l);
            } else {
                Launch l;
                l.fn = "add_scaled";
                l.args = {B(t_), B(ys_, yo), V(1.0f)};
                l.grid[0] = (uint32_t)d;
                l.tg[0] = 256;
                l.by_threads = true;
                dev_->launch(l);
            }
        }
    } else if (w.ffn_gate) {
        const uint32_t ff = (uint32_t)w.ffn_gate.rows;
        gemv(w.ffn_gate, b_, 0, hg_, 0);
        gemv(w.ffn_up, b_, 0, hu_, 0);
        swiglu(hg_, 0, hu_, 0, ff, ff, 1);
        gemv(w.ffn_down, hs_, 0, t_, 0);
    } else {
        std::memset(t_.host, 0, (size_t)d * 4);  // no feed-forward: nothing queued reads t_ yet
    }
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
    const int n = c.hc_n;
    const bool ple = ple_on();
    if (ple) ple_begin(tok, x_.as<float>());
    std::vector<float> H;
    HcCoef co;
    if (n > 1) {
        H.assign((size_t)n * d, 0.f);
        for (int r = 0; r < n; ++r) std::memcpy(&H[(size_t)r * d], x_.host, (size_t)d * 4);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        const LayerDesc& L = c.layers[il];
        const LayerW& w = lw_[il];
        // with hyper-connections the residual rows live on the host; x_ carries the mixed sublayer input
        if (n > 1) hc_pre(L, "hc_attn", H, co, x_.as<float>());
        norm_rows(x_, 0, w.attn_norm, a_, 0, d, 1, d, c.norm_plus_one);
        if (L.kind == LayerKind::FULL_ATTN) attn_layer(il, pos);
        else delta_layer(il);
        if (n > 1) {
            flush();
            hc_post(H, co, t_.as<float>());
            hc_pre(L, "hc_ffn", H, co, x_.as<float>());
        } else {
            add(x_, t_, d);
        }
        norm_rows(x_, 0, w.ffn_norm, b_, 0, d, 1, d, c.norm_plus_one);
        ffn_layer(il);
        if (n > 1) {
            flush();
            hc_post(H, co, t_.as<float>());
            if (ple) ple_apply(il, H.data(), n);
        } else {
            add(x_, t_, d);
            if (ple) { flush(); ple_apply(il, x_.as<float>(), 1); }
        }
    }
    if (n > 1) {  // collapse the n copies (sum, as the CPU path)
        float* x = x_.as<float>();
        std::fill(x, x + d, 0.f);
        for (int r = 0; r < n; ++r) for (int i = 0; i < d; ++i) x[i] += H[(size_t)r * d + i];
    }
    if (want_logits) {
        norm_rows(x_, 0, out_norm_, a_, 0, d, 1, d, c.norm_plus_one);
        gemv(output_, a_, 0, logits_buf_, 0);
    }
    flush();
    ++stats.tokens;
    if (want_logits) {
        logits_.resize((size_t)output_.rows);
        std::memcpy(logits_.data(), logits_buf_.host, logits_.size() * 4);
    }
}

// ---------------------------------------------------------------- state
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
    }
    reset_state();
    snaps_.clear();
    cur_.assign(n, tok);
    return true;
}

void GpuModel::reset_state() {
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (conv_[il].host) std::memset(conv_[il].host, 0, conv_[il].bytes);
        if (S_[il].host) std::memset(S_[il].host, 0, S_[il].bytes);
    }
}

void GpuModel::take_snapshot() {
    Snapshot s;
    s.pos = (int)cur_.size();
    for (auto& o : snaps_) if (o.pos == s.pos) return;
    s.delta.resize(cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) continue;
        s.delta[il].conv.assign(conv_[il].as<float>(), conv_[il].as<float>() + conv_[il].bytes / 4);
        s.delta[il].S.assign(S_[il].as<float>(), S_[il].as<float>() + S_[il].bytes / 4);
    }
    snaps_.push_back(std::move(s));
    if ((int)snaps_.size() > opt_.max_snapshots) snaps_.erase(snaps_.begin());
}

void GpuModel::restore(const Snapshot& s) {
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!S_[il].host) continue;
        std::memcpy(conv_[il].host, s.delta[il].conv.data(), conv_[il].bytes);
        std::memcpy(S_[il].host, s.delta[il].S.data(), S_[il].bytes);
    }
    cur_.resize((size_t)s.pos);
}

}  // namespace qe
