// CPU reference implementation of the full forward pass, driven by ArchConfig. Exact f32 math,
// multithreaded, meant as the correctness reference for the Metal path and as a working (slow)
// backend for the server. Original code.
#pragma once
#include "arch.h"
#include "backend.h"
#include "expert_cache.h"
#include "prefix_store.h"
#include "thread_pool.h"
#include "tokenizer.h"
#include <functional>
#include <memory>
#include <cstdlib>
#include <random>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace qe {

struct CpuOptions {
    int threads = 0;              // 0 = hardware concurrency
    int n_ctx = 65536;
    bool kv_q8 = true;            // 8-bit KV cache (per token-head scale); false = f32
    std::string map_path;         // tensor map override
    bool allow_unmapped = false;
    double expert_cache_gb = 0;   // 0: experts read through mmap; >0: own slot cache with pread; <0: size it from mem_budget_gb
    double mem_budget_gb = 10;    // peak RSS target used by the automatic cache size
    bool prefetch = true;         // with the slot cache: predict next layer's experts
    int prefetch_k = 4;           // next-layer guesses loaded per MoE layer in decode (0 = top-k); round 49: 4 beat 8 after a real 60k prompt
    float prefetch_p = 0;         // round 45: skip a guess whose softmax share of the guessed router logits is below this
    int cache_classes = 3;        // round 44: expert slot size classes (1 = one slot size, the largest expert); default 3 since round 45
    int prefetch2 = 0;            // round 43: also guess this many experts of the MoE layer after next (device decode)
    int prefetch_queue = 2;       // guesses allowed to wait in the read queue
    int io_threads = 8;           // expert read threads
    int io_piece_kb = 512;        // round 26 Mac: 256 KB slower than whole slices for 8 misses, 512 equal; expert reads split into pieces of this size (0: one read per tensor slice)
    bool page_cache = true;       // slot cache reads go through the OS file cache (reclaimable, not process
                                  // memory), so a re-read of an evicted expert often skips the SSD; false: F_NOCACHE
    bool prefill_demote = true;   // after a prompt, let decode guesses displace the experts the prompt loaded
    int prompt_stream = 1;        // round 30: prompt reads do not displace the decode working set (no demote); default since round 33 (round 31 Mac: +300 agent turn first token 3.9 s vs 9.1 off)
    int tail_min = 2048;          // round 54: tail_warm runs only after prompts of at least this many new tokens
    int tail_warm = 32;           // round 54 default (round 53 Mac: decode after a real 60k prompt 23.2 t/s vs 20.6, same ids)
                                  // after a prompt (with demote): -1 off; 0 = keep the experts the prompt's last
                                  // 256 tokens used ranked above the rest; N > 0 = also read up to N of the
                                  // most used missing ones per layer in the background
    int tail_tokens = 4096;       // round 53: prompt tokens whose expert choices tail_warm counts (the last N; 256 before round 54)
    // round 55: between server requests, ask the OS to read up to this many MB of missing experts
    // into its file cache, most prompt-used first (0: off). Costs no process memory and evicts no slot
    int idle_advise_mb = 0;
    int max_snapshots = 4;        // recurrent-state checkpoints kept for prefix reuse
    // round 52: prompt prefixes on the SSD (prefix_store.h). prefix_gb 0: off. Saved at the end of the
    // first message (system prompt and tools) when it is at least prefix_min tokens, then at message
    // starts every prefix_gap tokens, and the live chat's last checkpoint before another request
    // replaces it (a side request, a new chat)
    std::string prefix_dir;
    double prefix_gb = 0;
    int prefix_gap = 8192;
    int prefix_min = 1024;
    int abort_every = 8192;       // prompt tokens between abort checks
    int spec_k = 0;               // greedy decode: up to this many draft tokens from prompt lookup (0 = off)
    int spec_keep = 1;            // verify passes keep the recurrent state after each token on the device (no capture, no re-run)
    // round 40: the model's sparse attention picker (QSA indexer). 0: dense attention (as before);
    // 1: each attention layer reads only the top_k tokens its indexer picks (blocks of 4) plus the
    // unfinished block. The device path picks in decode only; prompts stay dense there (LIMITS.md).
    int qsa = 0;
    // reading of the unpublished details, bits: 1 key norm as layer norm (else RMS), 2 rotary pairs
    // the other way round from the main attention's, 4 rotary on the last dims (else the first),
    // 8 pooled key rotated at the block's last token (else its first), 16 norm weights read the other
    // way (w vs 1 + w) from the automatic choice
    int qsa_var = 0;
    int qsa_topk = 0;             // tokens the picker keeps (0: the model's top_k)
};

struct ForwardStats {
    uint64_t tokens = 0;
    uint64_t expert_hits = 0, expert_misses = 0, prefetch_used = 0;
    // next-layer prediction quality (with trace_routing): ids of the real top-k found in the guess's top-k / top-(k+4)
    uint64_t pred_hit_k = 0, pred_hit_k12 = 0, pred_total = 0, pred2_hit_k = 0, pred2_total = 0, guess_skipped = 0;
    double seconds = 0;
    // speculative decoding: verify passes, draft tokens proposed, draft tokens accepted, re-runs after a rejection
    uint64_t spec_passes = 0, spec_drafted = 0, spec_accepted = 0, spec_reruns = 0, spec_kept = 0;
};

class CpuModel : public Backend {
public:
    bool load(const std::string& path, const CpuOptions& o, std::string* err);
    ~CpuModel() override;

    std::string name() const override { return "cpu-reference"; }
    int context_size() const override { return opt_.n_ctx; }
    std::vector<int32_t> tokenize(const std::string& text) override { return tok_.encode(text, true); }
    std::vector<int32_t> tokenize_plain(const std::string& text) override { return tok_.encode(text, false); }
    std::string token_text(int32_t t) override { return tok_.token_bytes(t); }
    bool is_eog(int32_t t) override { return tok_.is_eog(t); }
    bool is_control(int32_t t) override { return tok_.is_special(t); }
    void checkpoint() override { take_snapshot(); }
    virtual double io_wait_total() const { return 0; }
    virtual void dev_totals(double* busy, double* wait) const { *busy = *wait = 0; }  // round 55
    virtual void dev_more(double* gap, uint64_t* bufs, uint64_t* syncs) const { *gap = 0; *bufs = *syncs = 0; }  // round 57
    PrefillStats prefill(const std::vector<int32_t>& tokens) override;
    int32_t sample(const SampleParams& p) override;
    void feed(int32_t tok) override;
    void set_feed_room(int n) override { spec_room = n; }
    void set_abort(std::function<bool()> f) override { abort_ = std::move(f); }
    // test aid: change the prefix store settings and open it again on the next prompt
    void set_prefix_options(const CpuOptions& o) {
        opt_.prefix_dir = o.prefix_dir; opt_.prefix_gb = o.prefix_gb; opt_.prefix_gap = o.prefix_gap; opt_.prefix_min = o.prefix_min;
        pstore_.reset(); store_tried_ = false;
    }

    const std::vector<float>& logits() const { return logits_; }
    const ArchConfig& arch() const { return cfg_; }
    Tokenizer& tokenizer() { return tok_; }
    // benchmark aid: pretend n tokens (all `tok`) are already in the context, with random KV contents
    // and the recurrent state left as is. Decode speed at depth n can then be measured without a
    // long prefill. Output is meaningless. Returns false where the backend has no support.
    virtual bool fake_past(int n, int32_t tok);
    // device workspace the automatic expert cache size must leave room for (after cfg_ is known)
    virtual double extra_workspace_bytes() const { return 0; }
    ForwardStats stats;
    // speculative decoding: the caller sets how many more tokens it will feed after the next one
    // (drafts never run past it, so the state ends where the caller's output ends)
    int spec_room = 1 << 30;
    // test aid: drafts are read from this token list (index = position) instead of prompt lookup
    std::vector<int32_t> draft_oracle;
    // per-layer routing trace (expert ids chosen), appended when trace_routing is set
    bool trace_routing = false;
    bool trace_prompt = false;  // also trace prompt tokens (runs the prompt token by token: slow)
    std::vector<std::vector<int32_t>> routing_trace;  // one entry per (token, moe layer)

    // MTP draft (the model's own next-token block). The exact wiring is not documented, so variants:
    //   fam 0: per-stream: x_r = eh_proj([enorm(e), hnorm_r(H_r)]) for each stream r, MTP layer on the
    //          4 streams, logits from the block's own stream read (nextn.hc_head_*)
    //   fam 1: h = stream read of H (hnorm, nextn.hc_head_*), x = eh_proj([enorm(e), h]) into the
    //          streams as at the input, MTP layer, logits from the model's output read
    //   fam 2: as fam 0, logits from the model's output read
    //   e_first: [enorm(e), h] (true) or [h, enorm(e)]; pos_off: rotary position p + pos_off;
    //   hn_whole: hnorm over all n*d values at once (fam 0/2) instead of per stream
    struct MtpVariant { int fam = 0; bool e_first = true; int pos_off = 0; bool hn_whole = false; };
    static std::vector<MtpVariant> mtp_variants();
    static std::string mtp_name(const MtpVariant& v);
    bool mtp_ok() const { return cfg_.mtp.ok() && cfg_.hc_n > 1 && cfg_.gr(); }
    // draft the token after `next` from the streams of the last forward (position pos), into the
    // MTP KV slot `slot` (variant v keeps its own cache); returns the argmax
    int32_t mtp_draft(const MtpVariant& v, int vi, int32_t next, int pos, int slot);
    std::vector<float> last_H_;  // streams after the last layer of the last forward (gated residual)
    std::vector<float> mtp_logits;  // logits of the last MTP draft (qe mtp-test scores vocabulary cuts on them)
    bool keep_streams = false;   // device path: copy them back after each token (MTP tests)
    double ngram_s() const { return host_eg_s; }
    // round 43: expert-cache guess counters (0 without the slot cache)
    uint64_t cache_prefetch_hits() const;
    uint64_t cache_prefetches() const;  // host seconds reading n-gram rows in prompts

protected:
    struct KVLayer {
        std::vector<int8_t> k8, v8;
        std::vector<float> ks, vs;   // scales per (token, kv head)
        std::vector<float> kf, vf;   // f32 mode
        std::vector<float> iring;    // sparse picker: raw keys of the unfinished block (bs x dim)
        std::vector<float> ipool;    // sparse picker: pooled key per finished block (dim each)
    };
    struct DeltaState {
        std::vector<float> conv;  // (ssm_conv - 1) x conv_dim, oldest first
        std::vector<float> S;     // nv x dk x dv
    };
    struct Snapshot {
        int pos = 0;
        std::vector<DeltaState> delta;
        std::vector<float> hc;  // unused for now (hyper-connection state is per token)
        std::vector<float> eg;  // n-gram memory: conv input history ring
        std::vector<float> qring;  // sparse picker: every attention layer's ring (unfinished block)
    };

    virtual void forward(int32_t tok, int pos, bool want_logits);
    // prompt tokens whose logits are not needed (all but the last): the device path runs them
    // layer-major in chunks; the default runs them one by one
    virtual void forward_batch(const int32_t* toks, int n, int pos0);
    // run n tokens from pos0 with logits for every one; argmax (first max) after each goes to am
    // (if not null), and logits_ ends as the logits after the last token
    virtual void forward_multi(const int32_t* toks, int n, int pos0, std::vector<int32_t>* am);
    // verify pass that keeps the recurrent state after each of the first n-1 tokens; false: not
    // supported here (the caller captures and re-runs instead)
    virtual bool verify_keep(const int32_t*, int, int, std::vector<int32_t>*) { return false; }
    // after verify_keep: make the state and logits those after token j of that pass (j < n-1)
    virtual void verify_take(int) {}
    // round 58: run n prompt tokens from pos0 in one pass with logits after the last, keeping the
    // recurrent state after a tokens (slot 0) and after b tokens (slot 1) of the pass (0: none);
    // false: not supported here (the caller runs the cuts one by one)
    virtual bool tail_pass(const int32_t*, int, int, int, int) { return false; }
    // after tail_pass: a snapshot at position pos from kept slot `slot`
    virtual void capture_kept(Snapshot&, int, int) {}
    void take_snapshot_kept(int slot, int pos);
    std::vector<int32_t> draft(int32_t next, int k) const;  // prompt lookup over cur_ + next
    void spec_rewind(size_t consumed);                      // drop unread accepted drafts
    virtual void reset_state();  // zero the recurrent state (no reusable prefix)
    void attn_full(int il, const float* a, int pos, float* out, int rope_pos = -1);
    // sparse attention picker (round 40)
    bool qsa_at(int il) const;     // layer il picks its keys
    int qsa_bs(int il) const;      // tokens per block
    int qsa_rd() const;            // rotary dims of the picker's queries and keys
    bool qsa_neox() const { return cfg_.rope_neox != ((opt_.qsa_var & 2) != 0); }
    int qsa_roff() const { return (opt_.qsa_var & 4) ? cfg_.idx_dim - qsa_rd() : 0; }
    int qsa_keep() const { return opt_.qsa_topk > 0 ? opt_.qsa_topk : cfg_.idx_topk; }
    bool qsa_plus_one(const GTensor* w) { return zero_centred(w) != ((opt_.qsa_var & 16) != 0); }
    void qsa_rope(float* x, int p);  // one head of the picker
    // store the token's raw picker key, pool a finished block, and when the layer has more finished
    // blocks than it keeps, list the attended positions in keys (left empty: all)
    void qsa_pick(int il, const float* a, int pos, std::vector<int>& keys);
    const LayerDesc& lay(int il) const { return il < cfg_.n_layer ? cfg_.layers[il] : cfg_.mtp.L; }
    std::vector<KVLayer> mtp_kv_;  // one MTP KV cache per variant (swapped into kv_[n_layer])
    void delta_net(int il, const float* a, float* out);
    void ffn(int il, const float* b, float* out, const float* next_in);
    void matvec(const GTensor* t, uint64_t byte_off, int64_t rows, const float* x, float* y);
    void matvec_ptr(uint32_t type, const uint8_t* base, uint64_t row_bytes, int64_t rows, int64_t cols, const float* x, float* y);
    const std::vector<float>& vec(const GTensor* t);
    void rmsnorm(const float* x, const GTensor* w, float* y, int n, bool plus_one);
    struct HcCoef { std::vector<float> wa, wr, wb; bool gr = false; };
    // gated residual read: per-stream RMSNorm, gates from the low-rank mixer, gated mean of the
    // normed streams -> in (d); write gates (n, may be null) = 2 sigmoid(down rows of the inject part)
    void gr_read(const GTensor* nw, const GTensor* down, const GTensor* up, const std::vector<float>& H, float* in, float* wgate);
    bool zero_centred(const GTensor* w);  // gated-residual / n-gram norm weights stored as w (scale 1+w)
    // n-gram memory (Engram-style) of layer il at position pos, added to the streams H
    void engram(int il, int pos, int32_t tok, std::vector<float>& H);
    int engram_dim() const;
    void engram_gather(int pos, int32_t tok, float* e);
    // round 33: the rows of n tokens at once, read on all pool threads (each row is a small random
    // read of the n-gram table; one at a time they kept the host busy through long prompts)
    void engram_gather_many(int pos0, const int32_t* toks, int n, float* out);
    void engram_rows(int pos, float* e);
    // table row index of each of the engram_dim()/ple_dim heads for pos (-1: a zero row); thread-safe
    void engram_row_ids(int pos, int64_t* rows) const;
    // round 34: background reads of a whole prompt's n-gram rows, span by span, on many reader
    // threads (deep SSD queue), so later spans' rows arrive while the device runs earlier spans
    struct EgPrefetch;
    EgPrefetch* egpf_ = nullptr;          // owned; deleted in engram_prefetch_end
    int eg_readers_ = 0;                   // 0: no prefetch; else reader threads per span
    void engram_prefetch_start(int pos0, const int32_t* toks, int n, int span);
    bool engram_prefetch_take(int pos0, int n, float* out);  // false: not covered by the prefetch
    void engram_prefetch_end();
    void engram_apply_many(int il, int pos0, int nt, const float* K, const float* V, float* H);   // rows for pos from the recorded history (thread-safe)
    double host_eg_s = 0;                  // host seconds in n-gram row reads (prompts)
    void engram_apply(int il, int pos, const float* k, const float* v, float* H);
    bool engram_at(int il) const;
    std::vector<int32_t> eg_hist_;  // token at each position (n-gram keys)
    std::vector<float> eg_ring_;    // normed gated values of the last eg_ring_n_ positions (conv input)
    int eg_ring_n_ = 0;
    std::map<const GTensor*, bool> zc_cache_;
    void hc_pre(const LayerDesc& L, const char* pre, const std::vector<float>& H, HcCoef& co, float* in);
    void hc_post(std::vector<float>& H, const HcCoef& co, const float* out);
    bool ple_on() const;
    void ple_begin(int32_t tok, const float* x);
    void ple_apply(int il, float* res, int rows);
    virtual void restore(const Snapshot& s);
    Snapshot capture() { Snapshot s; capture_into(s); return s; }  // recurrent state at cur_.size()
    // round 55: fill s, reusing its buffers (a dropped checkpoint's memory: no new pages, no page faults)
    virtual void capture_into(Snapshot& s);
    void take_snapshot();
    // round 52: KV rows of attention layer il, array w (0 K, 1 V, 2 K scales, 3 V scales): bytes per
    // position (0: not stored as rows) and a pointer to cnt rows from p0 (storage grown to fit)
    virtual size_t kv_row_bytes(int il, int w) const;
    virtual uint8_t* kv_rows(int il, int w, int p0, int cnt);
    void store_init();
    uint64_t store_save(const Snapshot& s, PrefillStats* ps);
    bool store_restore(int e, PrefillStats* ps);
    std::vector<const std::vector<float>*> snap_parts(const Snapshot& s) const;
    std::unique_ptr<PrefixStore> pstore_;
    bool store_tried_ = false;
    std::vector<int> kv_layers_;  // attention layers with KV rows, in store order
    int32_t im_start_ = -1;       // message start token (store boundaries)
    std::vector<int32_t> user_seq_;  // the tokens after it that start a user message
    std::string model_path_;
    std::function<bool()> abort_;
    // round 53: lineage of the live KV rows [0, cur_.size()) (see prefix_store.h). lin_cut_ is the lowest
    // position cur_ was cut back to since the last lin_sync (rows from there on were recomputed);
    // lin_open_: the last segment is this process's own uninterrupted computation and may grow.
    Lineage lin_;
    size_t lin_cut_ = (size_t)-1;
    bool lin_open_ = false;
    size_t restore_kept_ = 0;
    size_t prompt_end_ = 0;  // length of the last prompt (reply checkpoints lie past it)  // live rows the last store restore kept
    void lin_trunc(size_t t) { lin_cut_ = std::min(lin_cut_, t); }
    void lin_sync();
    const bool partition_noise_ = std::getenv("QE_PARTITION_NOISE") != nullptr;
    void add_partition_noise(int p0, int n);

    CpuOptions opt_;
    GGUFFile file_;
    ArchConfig cfg_;
    Tokenizer tok_;
    std::unique_ptr<ThreadPool> pool_;
    std::map<const GTensor*, std::vector<float>> vec_cache_;
    std::vector<KVLayer> kv_;
    std::vector<DeltaState> ds_;
    std::vector<Snapshot> snaps_;
    std::vector<int32_t> cur_;  // tokens whose effect is in the state
    std::vector<float> logits_;
    std::vector<std::vector<float>> scratch_;  // per-thread dequant rows
    std::mt19937_64 rng_;
    uint64_t rng_seed_ = ~0ull;
    FileSet files_;  // declared before the cache, which reads through it
    std::unique_ptr<ExpertCache> ecache_;
    // routing of the last prompt tokens per layer (router ids, topk per token), for tail_warm
    std::vector<std::vector<int>> tail_ids_;
    void note_tail(int il, const int* ids, int nt, int topk);
    void warm_from_tail();
    // round 55: decayed count of each (layer, expert) choice in prompts; idle read-ahead order
    std::vector<float> prof_;
    std::thread idle_th_;
    std::mutex idle_m_;
    std::condition_variable idle_cv_;
    bool idle_stop_ = false;
    void idle_run(std::vector<std::pair<int, int>> order, uint64_t budget);
public:
    void idle_begin() override;
    void idle_end() override;
    uint64_t idle_advised_bytes = 0;
    // round 55: of the experts not in a slot now, bytes in total and bytes the OS file cache holds
    void file_cache_report(uint64_t* missing, uint64_t* cached) { *missing = *cached = 0; if (ecache_) ecache_->missing_cached(missing, cached); }
protected:
    uint8_t* ecache_mem_ = nullptr;
    size_t ecache_bytes_ = 0;
    int pred_layer_ = -1;
    std::vector<int> pred_ids_;
    std::vector<float> ple_inputs_;  // per-layer inputs of the current token (PLE)
    // speculative decoding state: accepted drafts not yet returned by sample(), the state before
    // the verify pass (at spec_save_.pos) and the tokens after it that are in the state
    std::vector<int32_t> pending_, spec_seq_;
    size_t consumed_ = 0;
    Snapshot spec_save_;
    bool spec_valid_ = false, greedy_ = true, spec_kept_ = false;  // spec_kept_: the last verify used verify_keep
    int spec_cur_k_ = 0;
};

}  // namespace qe
