// Metadata-driven description of the model: hyperparameters, per-layer tensor bindings and math
// options, all resolved through the mapping table (src/tensor_map.def). Original code.
#pragma once
#include "gguf.h"
#include <map>
#include <string>
#include <vector>

namespace qe {

enum class LayerKind { FULL_ATTN, DELTA_NET, NONE };

struct TensorMap {
    std::map<std::string, std::vector<std::string>> keys, roles;
    std::map<std::string, std::string> opts;
    bool parse(const std::string& text, std::string* err);
    std::string opt(const std::string& k, const std::string& def) const;
};

struct LayerDesc {
    int il = 0;
    LayerKind kind = LayerKind::NONE;
    std::map<std::string, const GTensor*> t;  // role -> tensor
    const GTensor* get(const char* role) const {
        auto it = t.find(role);
        return it == t.end() ? nullptr : it->second;
    }
    bool has(const char* role) const { return get(role) != nullptr; }
    bool moe() const { return has("router"); }
};

struct ArchConfig {
    std::string arch;
    int n_layer = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, hd_k = 0, hd_v = 0;
    float rms_eps = 1e-6f, rope_base = 1e6f;
    int rope_dims = 0;
    int n_expert = 0, n_expert_used = 0, expert_ff = 0, shared_ff = 0;
    int ssm_conv = 4, ssm_dk = 0, ssm_nk = 0, ssm_nv = 0, ssm_dv = 0;
    int hc_n = 1, ple_dim = 0;
    int hc_rank = 0, n_nextn = 0;            // gated-residual low rank; MTP blocks after the main stack
    std::vector<std::string> skipped;        // tensors of MTP blocks not tied to a role
    // the first MTP block (next-token draft): its layer roles plus the nextn.* tensors by name
    struct Mtp {
        LayerDesc L;
        const GTensor *eh = nullptr, *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr, *head_down = nullptr,
                      *head_up = nullptr;
        bool ok() const { return eh && enorm && hnorm && L.kind != LayerKind::NONE; }
    } mtp;
    // gated residual options
    bool hc_read_first = true, hc_init_copy = true;
    std::string hc_npo = "auto";  // gated-residual / n-gram norm weights zero-centered: auto|yes|no
    // n-gram memory (Engram-style)
    std::vector<int> ple_layers;
    int ple_ngram = 0, ple_heads = 0, ple_convk = 4, ple_dil = 1;
    int64_t ple_pad = -1, ple_eos = -1;  // pad id for history before the start; eos id that restarts it
    std::vector<int64_t> ple_mult, ple_off, ple_vocab;
    int eg_hash = 0;  // 0 xor_cur_first, 1 xor_old_first, 2 add_cur_first
    int dbg_layers = -1;   // diagnostics: run only the first N layers (CPU engine), -1 = all
    std::vector<int> dbg_drop;  // diagnostics: whole layers left out (CPU engine)
    unsigned dbg_skip = 0;  // diagnostics: 1 attention, 2 delta-net, 4 ffn/MoE, 8 n-gram memory sublayers skipped (CPU engine)
    bool eg_before = true;
    bool eg_signed_sqrt = true;  // n-gram gate: sigmoid(signed_sqrt(<k, q>/sqrt(d))) (Megatron-Bridge docs) | plain sigmoid
    bool eg_reset_eos = true;    // n-gram history and conv taps restart after a ple.eos_token_id token
    bool dn_gate_sigmoid = true; // delta-net output gate: sigmoid(z) (Qwen4-Exp) | silu(z) (Qwen3-Next/3.5)
    bool dn_beta2 = false;       // delta-net write strength 2 sigmoid(b) instead of sigmoid(b) (CPU engine only)
    bool dn_qscale = true;       // delta-net query scaled by 1/sqrt(dk) (CPU engine only when off)
    bool dn_l2 = true;           // delta-net q, k L2-normalized per head (CPU engine only when off)
    bool gr_sum = false;         // gated-residual sublayer read: sum over streams instead of mean
    bool out_sum = false;        // output mixer: sum over streams instead of mean
    bool hc_div = true;          // gated-residual down projection input divided by the stream count
    bool cpu_only_opts() const { return dn_beta2 || !dn_qscale || !dn_l2; }
    // sparse attention (QSA) metadata: indexer loaded, attention computed dense for now
    int idx_heads = 0, idx_dim = 0, idx_topk = 0;
    std::vector<int> compress;
    bool gr() const { return hc_mode == "gated_residual"; }
    bool engram() const { return ple_mode == "engram"; }
    int n_ctx_train = 0;
    // decided options
    bool norm_plus_one = false;
    enum { QG_NONE, QG_PER_HEAD, QG_SPLIT } q_gate = QG_NONE;
    bool rope_neox = true;
    bool qkv_grouped = false, ba_grouped = false, vhead_interleave = true;
    bool ssm_a_is_log = false;
    std::string router = "softmax_norm", shared_gate = "sigmoid", hc_mode, ple_mode;
    // global tensors
    std::map<std::string, const GTensor*> g;
    const GTensor* gt(const char* role) const {
        auto it = g.find(role);
        return it == g.end() ? nullptr : it->second;
    }
    std::vector<LayerDesc> layers;
    std::vector<std::string> unmapped;  // tensors no role claimed
    std::vector<std::string> log;       // decisions taken at load (printed by the loader)

    bool load(GGUFFile& f, const TensorMap& m, std::string* err);
    std::string summary() const;
};

// built-in table (src/tensor_map.def), and loading an override file
const char* default_tensor_map();
bool load_tensor_map(const std::string& path_or_empty, TensorMap* m, std::string* err);

}  // namespace qe
