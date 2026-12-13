// Forward pass on a compute Device (Metal on the Mac; the same kernel source on CPU threads in
// tests). Loading, tokenizer, prefix reuse and sampling come from CpuModel; this class replaces
// the per-token math and keeps all state (KV, delta-net, activations) in device buffers.
// Original code.
#pragma once
#include "cpu_model.h"
#include "device.h"

namespace qe {

struct GpuOptions {
    int attn_chunk = 64;      // keys per threadgroup in split-K decode attention
    bool fast_iq4xs = true;   // use the IQ4_XS-specific GEMV where shapes allow
    int gemv_sg = 4;          // simdgroups per GEMV threadgroup
};

class GpuModel : public CpuModel {
public:
    // dev is owned by the caller and must outlive the model
    bool load_gpu(const std::string& path, const CpuOptions& o, const GpuOptions& g, Device* dev, std::string* err);
    ~GpuModel() override;
    std::string name() const override { return "gpu:" + dev_->name(); }
    uint64_t resident_bytes() const { return arena_bytes_; }
    uint64_t state_bytes() const { return state_bytes_; }
    bool fake_past(int n, int32_t tok) override;
    uint64_t syncs = 0;  // device round trips (flushes) so far

protected:
    void forward(int32_t tok, int pos, bool want_logits) override;
    void reset_state() override;
    void restore(const Snapshot& s) override;
    void take_snapshot() override;

private:
    struct W {  // a weight in the resident arena
        const GTensor* t = nullptr;
        uint64_t off = 0;     // byte offset in the arena
        uint32_t type = 0;    // stored type (vectors are stored as F32)
        uint64_t row_bytes = 0;
        int64_t cols = 0, rows = 0;
        int slot = -1;        // index in the offsets table (for gemv)
        explicit operator bool() const { return t != nullptr; }
    };
    struct LayerW {
        W attn_norm, ffn_norm, wq, wk, wv, wo, q_norm, k_norm;
        W qkv, qkvz, z, ba, beta, alpha, conv, conv_b, dt, a, ssm_norm, ssm_out;
        W router, sh_gate, sh_up, sh_down, sh_gate_inp, ffn_gate, ffn_up, ffn_down;
        // routed experts: types and row sizes (data lives in the cache or the arena)
        uint32_t eg_type = 0, eu_type = 0, ed_type = 0;
        uint64_t eg_rb = 0, ed_rb = 0;
        bool fused_gu = false;
        uint64_t exp_arena_off[4] = {0, 0, 0, 0};  // without the cache: gate, up, gate_up, down tensor offsets
        uint64_t exp_stride[4] = {0, 0, 0, 0};
    };

    W add_weight(const GTensor* t, bool as_vec);
    void gemv(const W& w, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff);
    void gemv_raw(uint32_t type, const DBuf& wbuf, const DBuf& offs, uint64_t offs_at, int nmat, uint32_t nrows, uint32_t ncols,
                  uint64_t row_bytes, uint32_t x_stride, uint32_t y_stride, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff);
    void norm_rows(const DBuf& x, uint64_t xoff, const W& w, const DBuf& y, uint64_t yoff, int n, int nrows, int stride, bool plus_one);
    void add(const DBuf& x, const DBuf& y, int n, float s = 1.0f);
    void flush();
    void attn_layer(int il, int pos);
    void delta_layer(int il);
    void ffn_layer(int il);
    std::string gemv_name(uint32_t type, uint32_t ncols) const;

    Device* dev_ = nullptr;
    GpuOptions gopt_;
    std::vector<LayerW> lw_;
    W out_norm_, output_;
    // arena of resident weights (host memory wrapped as one device buffer)
    uint8_t* arena_host_ = nullptr;
    uint64_t arena_bytes_ = 0;
    DBuf arena_, offs_tab_, ecache_buf_;
    std::vector<uint64_t> offs_host_;
    bool experts_resident_ = false;
    // state and activations
    std::vector<DBuf> kc_, vc_, ks_, vs_, conv_, S_;
    DBuf x_, a_, t_, b_, qf_, k_, v_, o_, po_, pml_, cs_;
    DBuf dproj_, dx_, dz_, dba_, dy_, do_, do2_;
    DBuf logits_buf_, rids_, rwts_, pred_logits_, eoffs_, hg_, hu_, hs_, ys_, sgl_;
    uint64_t state_bytes_ = 0;
    int max_chunks_ = 0;
    std::vector<std::pair<int, int>> held_;  // experts pinned until the device has used them
};

}  // namespace qe
