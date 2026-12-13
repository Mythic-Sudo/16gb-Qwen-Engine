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
