// Generic model inspection: tensor families, routed-expert layout, memory plan.
// Uses only GGUF conventions ("blk.N." layer prefix, 3-D expert tensors whose last
// dimension equals <arch>.expert_count). No architecture details are assumed. Original code.
#pragma once
#include "gguf.h"
#include <vector>

namespace qe {

struct ExpertTensor {
    const GTensor* t;
    uint64_t slice_bytes;  // bytes of one expert's slice
};

struct MoeLayer {
    int layer;
    std::vector<ExpertTensor> tensors;
    uint64_t expert_bytes() const {  // bytes to load one expert of this layer
        uint64_t s = 0;
        for (auto& e : tensors) s += e.slice_bytes;
        return s;
    }
};

struct ModelLayout {
    std::string arch;
    int64_t n_layer = 0, n_expert = 0, n_expert_used = 0, n_embd = 0, n_vocab = 0, n_ctx_train = 0;
    std::vector<MoeLayer> moe;            // one per layer that has routed experts
    uint64_t expert_total = 0;            // all routed-expert bytes
    uint64_t resident_total = 0;          // everything else
    uint64_t token_embd_bytes = 0;        // tensors read one row per token (embedding tables)
    std::vector<const GTensor*> resident;

    bool analyze(const GGUFFile& f, std::string* err);
    // bytes of non-expert weights that a decode step streams (all resident tensors except
    // pure lookup tables, which touch one row)
    uint64_t resident_streamed_per_token() const { return resident_total - token_embd_bytes; }
    uint64_t active_expert_bytes_per_token() const;
};

int layer_of(const std::string& name);         // -1 when not a "blk.N." tensor
std::string family_of(const std::string& name); // name with the layer number replaced by '*'

}  // namespace qe
