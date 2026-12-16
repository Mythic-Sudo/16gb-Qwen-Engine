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
    int prefill_chunk = 1024; // prompt tokens per layer-major prefill chunk (0: token by token)
    bool tile_gemm = true;    // tiled simdgroup-matrix GEMM for prompt chunks where the format has one
    bool tensor_gemm = true;  // prompt GEMMs on Metal 4 tensor operations (kernels_mpp.metal) where they compile
    int tensor_gemm_min = 32; // ... for groups that average at least this many tokens
    bool tensor_attn = true;  // prompt attention on Metal 4 tensor operations (kernels_mpp_attn.metal; round 22 Mac: 252 vs 136 t/s at 60k, same ppl)
    int attn_tgs = 256;       // prompt attention: use longer key chunks while at least this many threadgroups stay (0 = fixed chunks)
    int tile_shape = 0;       // 0: 32x32 tiles (default: round 13 Mac, 222 t/s at 3.2k vs 72 for 2; round 12: 161 for 1); 1: 64 rows x 32 tokens; 2: 64x64 when a group averages 48+ tokens
    bool seq_kernels = true;  // chunk-wide delta-net / attention / router kernels in prefill (false: per-token launches)
    bool dev_gr = true;       // gated-residual (hyper-connection) math on the device (false: on the CPU between device steps)
    bool router_bf16 = true;  // round 50: decode reads a bf16 copy of each F32 router when every value is bf16-exact (same sums)
    bool gemv1_split = false; // round 42: float/half few-row GEMVs split over simdgroups, same sums (--gemv1-split)
    bool fast_q8 = true;      // Q8_0-specific GEMV (8 lanes per block, split-K over simdgroups for short wide matrices)
    bool fast_q6k = true;     // Q6_K-specific GEMV (16 lanes per block, 32-bit loads) where shapes allow
    int gemv1_rows = 4096;    // GEMVs with fewer output rows (all matrices together) use one row per simdgroup (0: off)
    bool flash_attn = true;   // register-resident attention kernel for decode and prompt chunks (false: round 9 kernels)
    int flash_chunk = 2048;   // keys per simdgroup in prompt-chunk attention with the flash kernel
    bool fuse_gr = true;      // run each gated-residual post step inside the next sublayer's norm launch
    bool dn_reg = true;       // prompt-chunk delta-net scan with the state in registers (false: threadgroup-memory dn_scan)
    int mma_attn = 8;         // prompt-chunk attention on the matrix units, query tokens per threadgroup (4 or 8; 0: off)
    // round 53: short prompts (under 4 experts' worth of rows per expert): read the next MoE layer's
    // likely experts while this layer runs, guessed with that layer's router on this layer's rows (as
    // decode does per token). Only reads move; results are bit-identical. 0: off
    int prefill_guess = 1;
    // round 56: prompt chunks of up to this many tokens (agent turns) sync as decode does in sync mode
    // 1: each layer is handed to the GPU once encoded, and each sync spins on a device event instead of
    // a completion wait. Only when the host waits changes, not what runs: same results. 0: off
    int prefill_spin = 512;
    // round 58: a short prompt's tail (the assistant header and the last token) runs in the same chunk
    // as the rest, and the checkpoints inside it come from delta-net state kept by the chunk kernels;
    // the prompt runs as one pass instead of three (each pass has a host round trip at every MoE
    // router). Rows run with the per-token GEMMs, as speculative verify passes do. 0: off
    int tail_merge = 512;
    // round 58: at each MoE router sync of a short prompt chunk, the GPU waits at an event in the
    // synced buffer until the host has handed over the next one, instead of running out of work
    // while the host groups the experts (start-up gaps). Same work, same results. 0: off
    int prefill_bridge = 0;
    // round 59: in a short chunk (spin on), queue the shared expert before the router sync, so the GPU
    // runs it while the host routes (same kernels and inputs; 0: after the routed experts, as before)
    int prefill_overlap = 1;  // round 60: same ids and ppl, 16k follow-up turns 0.66-0.68 s vs 0.70-0.77 s
    // round 61: decode gated-residual reads run gate, Q8_0 up GEMV and mix as one launch (0: three launches)
    int gr_upmix = 0;
    // round 61: decode GEMVs on the same input as one launch (this and the guessed routers; shared gate
    // and up); each row is summed as before, only grid z picks the matrix (0: separate launches)
    int pair_gemv = 0;
    // round 61: delta-net decode step as two launches: unpack+conv+q/k norm, step+gated norm (0: five)
    int dn_fuse = 0;
    int prefill_ahead = 1;    // prompts: read the next N MoE layers' missing experts ahead (round 52 Mac: 3 was slower)
    bool overlap_io = true;   // decode: start the cached experts and the shared expert while missing experts load
    bool wide_norm = true;    // decode gated-residual norms with 256 threads a row (gr_norm_w)
    int dec_splits = 256;     // long-context decode attention (attn_dec): about this many key chunks per kv head, 0 = off
    bool few_gemm = true;     // gemmn_* for groups of 2+ tokens below the tile sizes (verify passes); false: gemm_grp
    // round 37 decode sync: 0 = completion waits; 1 = spin on a device event at each sync and hand each
    // layer's work over as soon as it is encoded; 2 = 1 and the shared expert runs while the host routes
    bool release_ws = false;  // round 41: after a prompt, let the OS take back the prompt workspace's pages
    int sync_mode = 2;        // round 41 default (round 39 Mac: 64k decode 23.9 t/s vs 22.1 with mode 0, same ids)
    int attm = 0;             // prompt attention kernel: 1 = attm_256 (32 keys per step), 2 = attm2_256 (64), 0 = attm2 past 4096 keys (round 38), 3 = attm3_256 (round 39), 4 = attm3 past 4096 keys
    int eg_readers = 32;      // round 34: prompt n-gram rows read ahead on this many threads (0 = off)
    int eg_parallel = 1;      // round 33: prompt n-gram gate and conv on all host threads (0 = token by token)
    int dec_kernel = 11;      // round 41 default: kernel 1's per-head arithmetic, heads split, wide loads (round 39 gate: nll -0.0001, 1 near-tie of 513; 7.4 vs 22.0 ms per 10 layers at 64k). 1: attn_dec, float sums (round 19). 7: tensor-op attd16s8, half inputs (round 26 Mac: 20.2 t/s at 64k vs 16.8), default again only after the round 32 quality gate; 2: staged keys (round 22), 3 / 4: heads split over simdgroups (round 24)
    bool mma_decode = true;   // decode attention on the matrix-unit kernel (attn_mma4), 64 keys per threadgroup
    int moe_span = 4096;      // in layer-major spans: run each layer's MoE over this many prompt tokens at once
                              // (more tokens per expert in one GEMM; 0 or <= the chunk: per chunk)
    int super_chunk = 8192;   // prompt tokens run layer by layer through all their chunks (each layer's experts
                              // then load once for the whole span; 0: one chunk at a time)
    bool event_moe = false;   // decode: one hand-over per token; the GPU stops at each MoE router on an event
                              // while the host picks the experts (false: a full round trip per MoE layer)
    int pipe_moe = 0;
    int tensor_gemm2 = 0;     // round 31: 64 x 128 tensor-op tiles when a group averages this many tokens (0 = off)         // decode: 1 = each MoE layer's experts and everything up to the next router are
                              // encoded before the host reads this router; the host then only fills the offsets
                              // and hands the work over (no encoding in the GPU's idle gap); 2 = same, waiting on
                              // a device event instead of a completion wait; 0 = off (round trip per MoE layer)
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
    double extra_workspace_bytes() const override;
    uint64_t syncs = 0;  // device round trips (flushes) so far
    uint64_t pipe_fills = 0;  // pipe_moe: MoE layers whose offsets were filled after their work was encoded
    uint64_t ev_services = 0;  // event_moe: MoE layers served by the host without a round trip
    double ev_wait_s = 0;      // event_moe: host time spent waiting for the GPU to reach a router
    double io_wait_total() const override { return io_s; }
    void dev_totals(double* busy, double* wait) const override;
    void dev_more(double* gap, uint64_t* bufs, uint64_t* syncs) const override;
    double io_s = 0;     // host time blocked in the expert cache waiting for expert loads

protected:
    void forward(int32_t tok, int pos, bool want_logits) override;
    void forward_batch(const int32_t* toks, int n, int pos0) override;
    void reset_state() override;
    void restore(const Snapshot& s) override;
    void capture_into(Snapshot& s) override;
    size_t kv_row_bytes(int il, int w) const override;
    uint8_t* kv_rows(int il, int w, int p0, int cnt) override;
    void forward_multi(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am) override;
    bool verify_keep(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am) override;
    void verify_take(int j) override;
    bool tail_pass(const int32_t* toks, int n, int pos0, int a, int b) override;
    void capture_kept(Snapshot& s, int slot, int pos) override;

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
    struct GrW {  // gated-residual read weights (norm per stream, down with write-gate rows, up)
        W norm, down, up;
        float add = 0;
        explicit operator bool() const { return (bool)down; }
    };
    struct LayerW {
        W attn_norm, ffn_norm, wq, wk, wv, wo, q_norm, k_norm;
        W qkv, qkvz, z, ba, beta, alpha, conv, conv_b, dt, a, ssm_norm, ssm_out;
        bool qkvz_flat = false;  // qkv holds [q|k|v|z] (z rows after the conv channels)
        W router, sh_gate, sh_up, sh_down, sh_gate_inp, ffn_gate, ffn_up, ffn_down;
        W router16;  // round 50: bf16 copy of an F32 router for decode GEMVs (empty when not exact)
        // routed experts: types and row sizes (data lives in the cache or the arena)
        uint32_t eg_type = 0, eu_type = 0, ed_type = 0;
        uint64_t eg_rb = 0, ed_rb = 0;
        bool fused_gu = false;
        uint64_t exp_arena_off[4] = {0, 0, 0, 0};  // without the cache: gate, up, gate_up, down tensor offsets
        uint64_t exp_stride[4] = {0, 0, 0, 0};
        GrW gr_attn, gr_ffn;
        W eg_key, eg_value;  // n-gram memory key / value projections (device path)
        W iq, ik, iqn, ikn;  // sparse attention picker (round 40): q_proj, k_proj, q_norm, k_norm
        float iq_add = 0, ik_add = 0;  // picker norms: weight + add
    };

    W add_weight(const GTensor* t, bool as_vec, int as_type = -1);
    bool router16_ok_ = false;
    GrW add_gr(const GTensor* norm, const GTensor* down, const GTensor* up);
    // nt == 0: one decode token (H_, XN_, ...); nt > 0: the first nt rows of a prompt chunk (PH_, PXN_, ...)
    void gr_pre_dev(const GrW& g, const DBuf& in, bool write_gates, int nt = 0);
    void gr_post_dev(const DBuf& out, int nt = 0);
    void gr_flush_post();                 // launch a deferred gr_post (fuse_gr) on its own
    // the next launch is independent of every launch since the last barrier (concurrent encoder only)
    void ov() { dev_->overlap_next = dev_->concurrent; }
    void prefill_layer(int il, const int32_t* toks, int nt, int pos0, int part = 0);  // part 1: up to the MoE input, 2: after the MoE

    void prefill_super(const int32_t* toks, int n, int pos0);
    DBuf HS_, CSS_, EGS_, GDS_;           // super-chunk prefill: streams, rope rows, n-gram rows, chunk sizes
    DBuf GDM_;                            // dense row counts of the MoE groups of a span
    int moe_span_ = 0;                    // tokens per MoE group in a span (0: per chunk)
    int super_ = 0;                       // tokens per layer-major super-chunk (0: off)
    // event_moe: a MoE layer whose router the host still has to read (device event values)
    struct MoePend { int il, nl; uint64_t sig, wa, wb; };
    std::vector<MoePend> moe_pend_;
    uint64_t ev_val_ = 0;
    DBuf eoffs2_;                         // second-pass expert offsets (experts still loading)
    bool event_moe() const;
    int next_moe_layer(int il) const;
    std::vector<std::vector<int>> guess1_, guess2_;  // round 43: pending expert guesses per layer (recall stats)
    std::vector<int> moe_route_host(int il, int nl);  // read the router, trace, prefetch the next layer's guess
    void moe_service(const MoePend& p);
    void moe_service_all();
    // pipe_moe: the MoE layer whose experts are encoded but whose offsets the host has not filled yet
    int pipe_il_ = -1, pipe_nl_ = -1;
    bool pipe_on_ = false;
    void pipe_fill(int il, int nl);  // read the router of layer il, load its experts, write offsets and order
    void pipe_begin();
    void pipe_end();
    void pipe_drain();               // wait for the handed-over work, then pipe_fill the pending layer
    const DBuf* post_pend_ = nullptr;     // deferred gr_post: sublayer output, token count
    int post_nt_ = 0;
    void host_engram_rows(int il, const int32_t* toks, int pos0, int nt);
    bool chunk_ok() const;
    void gemv(const W& w, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff);
    void gemv_raw(uint32_t type, const DBuf& wbuf, const DBuf& offs, uint64_t offs_at, int nmat, uint32_t nrows, uint32_t ncols,
                  uint64_t row_bytes, uint32_t x_stride, uint32_t y_stride, const DBuf& x, uint64_t xoff, const DBuf& y, uint64_t yoff,
                  uint64_t name_rows = 0);  // name_rows: rows that pick the kernel (0: nrows * nmat)
    void norm_rows(const DBuf& x, uint64_t xoff, const W& w, const DBuf& y, uint64_t yoff, int n, int nrows, int stride, bool plus_one);
    void add(const DBuf& x, const DBuf& y, int n, float s = 1.0f);
    void sync_to(uint64_t mk);
    void flush();
    void attn_layer(int il, int pos);
    void delta_layer(int il);
    struct View { const DBuf* b; uint64_t off; };  // a buffer view (bytes)
    // per-token middle of a layer (everything between the input and output projections)
    // qsel > 0: attend only to the qsel blocks in isel_ plus the unfinished block (round 40 picker)
    void attn_mid(int il, int pos, View q, View k, View v, View o, View cs, int qsel = 0);
    // round 40 sparse attention picker on the device: raw keys of nt tokens (rows at src) into the
    // ring and the pooled keys of the blocks they finish; then (decode) the query, scores and top-k.
    // qsa_select returns the blocks chosen (0: attention stays dense)
    bool qsa_dev_ = false;
    std::vector<DBuf> ipool_, iring_;
    DBuf iq_, ik_, isc_, isel_, qcs_, bcs_, PIK_;
    void qsa_keys(int il, int pos0, int nt, View src);
    int qsa_select(int il, int pos);
public:
    void workspace_pages(bool release);  // round 41: --release-ws around each prompt
    PrefillStats prefill(const std::vector<int32_t>& tokens) override {
        workspace_pages(false);
        PrefillStats s = CpuModel::prefill(tokens);
        workspace_pages(true);
        return s;
    }
private:
    void delta_mid(int il, View proj, View z, View ba, View out);
    bool delta_seq(int il, int nt, uint32_t prow);           // whole chunk in a few launches; false: not usable
    bool attn_seq(int il, int pos0, int nt, uint32_t qrow);  // same for attention
    void router_seq(int nt);
    // prefill: one prompt chunk through every layer, each layer over all tokens of the chunk
    void prefill_chunk(const int32_t* toks, int nt, int pos0, std::vector<int32_t>* am = nullptr, bool want_logits = false);
    void gemm(const W& w, const DBuf& x, uint32_t xs, const DBuf& y, uint64_t yoff, uint32_t ys, int nt);
    void gemm_raw(uint32_t type, const DBuf& wbuf, View offs, View grp, View xi, View yi, int ngroups, uint32_t nrows, uint32_t ncols,
                  uint64_t row_bytes, uint32_t xs, uint32_t ys, View x, View y,
                  int avg_tok = 0, int max_tok = 0);  // tokens per group: average and largest (0: unknown, no tiles)
    void moe_batch(int il, int nt);
    void ffn_layer(int il);
    std::string gemv_name(uint32_t type, uint32_t ncols, uint64_t rows = 1u << 30) const;
    bool flash_ok() const;
    std::string mma_kernel() const;  // matrix-unit prompt attention kernel name, empty when it can't run

    Device* dev_ = nullptr;
    GpuOptions gopt_;
    std::vector<LayerW> lw_;
    W out_norm_, output_;
    GrW gr_out_;
    bool dev_gr_ = false;  // gated residual runs on the device (H_ holds the streams)
    DBuf H_, XN_, DW_, R_, G_, WG_;
    DBuf PH_, PXN_, PDW_, PR_, PG_, PWG_;  // the same for prompt chunks
    bool dev_eg_ = false;  // n-gram key / value projections on the device (gather and gate stay on the CPU)
    DBuf EGE_, EGK_, EGV_, PEGE_, PEGK_, PEGV_;
    void engram_dev(int il, const int32_t* toks, int pos0, int nt);
    uint32_t gr_rows_ = 0, gr_rank_ = 0;  // largest down rows / rank
    uint32_t max_ff_ = 1;  // largest expert / shared / dense ff (scratch row length)
    DBuf rperm_;           // decode MoE: position of each routed expert in the launch order (per layer)
    // arena of resident weights (host memory wrapped as one device buffer)
    uint8_t* arena_host_ = nullptr;
    uint64_t arena_bytes_ = 0;
    DBuf arena_, offs_tab_, ecache_buf_;
    DBuf pair_offs_;  // round 61 (--pair-gemv): per layer [router, next router, router after, shared gate, shared up]
    std::vector<uint8_t> pair_router_, pair_shared_;  // per layer: matrices in the router launch (1..3); shared pair ok
    std::vector<uint64_t> offs_host_;
    bool experts_resident_ = false;
    // state and activations
    std::vector<DBuf> kc_, vc_, ks_, vs_, conv_, S_;
    std::vector<DBuf> Csave_, Ssave_;  // verify_keep: conv and S state after each token of a verify pass (slots)
    int keep_slots_ = 0, keep_n_ = 0;  // slots allocated; tokens in the last kept verify pass
    uint32_t dn_keep_ = 0;             // delta_seq: keep the state after each of the first dn_keep_ tokens
    bool bridge_ = false;              // round 58: flush() leaves the GPU waiting at an event (prefill_bridge)
    bool logits_last_ = false;         // prefill_chunk: logits of the last row only (round 58 tail pass)
    DBuf GD1_;                         // dense group of one row
    bool dn_seq_ok() const;
    DBuf x_, a_, t_, b_, qf_, k_, v_, o_, po_, pml_, cs_;
    DBuf dproj_, dx_, dz_, dba_, dy_, do_, do2_;
    DBuf logits_buf_, rids_, rwts_, pred_logits_, eoffs_, hg_, hu_, hs_, ys_, sgl_;
    uint64_t state_bytes_ = 0;
    int max_chunks_ = 0;
    std::vector<std::pair<int, int>> held_;
    // prefill workspace (rows of the prompt chunk)
    int pchunk_ = 0;
    DBuf PX_, PA_, PB_, PT_, PQ_, PK_, PV_, PO_, PCS_, PPROJ_, PZ_, PBA_, PO2_, PRL_, PIDS_, PWTS_, PSG_;
    static constexpr size_t kGuessRows = 128;
    DBuf PRLG_;  // round 53: next MoE layer's router on this layer's rows (read guesses for short prompts)
    DBuf PHG_, PHU_, PHS_, PYS_, IDN_, GD_, XT_, XP_, GRP_, GOFF_;
    DBuf PDX_, PPO_, PPML_;  // chunk kernels: delta-net conv rows, attention partials
    DBuf PQH_;               // tensor-op prompt attention: query rows in half (attm_qh)
    int qh_tokens_ = 0;      // tokens PQH_ holds
    int seq_chunk_ = 256;                       // keys per threadgroup in the chunk attention kernel
    std::vector<std::string> tile_types_said_;
    bool tile_ok_ = false;    // this chunk may use gemm_tile (off in verify passes, which must match decode bit for bit)
    bool qkvz_flat_ = false;  // some delta-net layer has the fused flat [q|k|v|z] projection (prefill runs per token)
    DBuf PLG_;           // logits rows of a verify pass (speculative decoding)
    int plg_rows_ = 0;  // experts pinned until the device has used them
};

}  // namespace qe
