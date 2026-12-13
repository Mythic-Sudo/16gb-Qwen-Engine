// Original code.
#include "model_info.h"
#include <algorithm>
#include <map>

namespace qe {

int layer_of(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return -1;
    size_t i = 4;
    int v = 0;
    bool any = false;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') { v = v * 10 + (name[i] - '0'); ++i; any = true; }
    if (!any || i >= name.size() || name[i] != '.') return -1;
    return v;
}

std::string family_of(const std::string& name) {
    int l = layer_of(name);
    if (l < 0) return name;
    size_t dot = name.find('.', 4);
    return "blk.*" + name.substr(dot);
}

// A tensor is treated as an embedding-style lookup table (one row read per token) when its
// family name says so. These are GGUF naming conventions shared by all architectures.
static bool is_lookup_table(const std::string& fam) {
    return fam == "token_embd.weight" || fam.find("per_layer_token_embd") != std::string::npos ||
           fam.find("token_embd") != std::string::npos;
}

bool ModelLayout::analyze(const GGUFFile& f, std::string* err) {
    arch = f.arch();
    n_layer = f.arch_int("block_count", 0);
    n_expert = f.arch_int("expert_count", 0);
    n_expert_used = f.arch_int("expert_used_count", 0);
    n_embd = f.arch_int("embedding_length", 0);
    n_ctx_train = f.arch_int("context_length", 0);
    if (const GValue* v = f.get("tokenizer.ggml.tokens")) n_vocab = (int64_t)v->arr_n;

    if (n_expert == 0) {
        // fall back to the most common last dimension of 3-D blk tensors
        std::map<int64_t, int> cnt;
        for (auto& t : f.tensors)
            if (t.n_dims == 3 && layer_of(t.name) >= 0) cnt[t.ne[2]]++;
        int best = 0;
        for (auto& kv : cnt) if (kv.second > best) { best = kv.second; n_expert = kv.first; }
    }
    std::map<int, MoeLayer> by_layer;
    for (auto& t : f.tensors) {
        int l = layer_of(t.name);
        bool is_exp = n_expert > 1 && t.n_dims == 3 && t.ne[2] == n_expert && l >= 0;
        if (is_exp) {
            if (t.nbytes % (uint64_t)n_expert) { *err = "expert tensor not divisible by n_expert: " + t.name; return false; }
            MoeLayer& ml = by_layer[l];
            ml.layer = l;
            ml.tensors.push_back({&t, t.nbytes / (uint64_t)n_expert});
            expert_total += t.nbytes;
        } else {
            resident.push_back(&t);
            resident_total += t.nbytes;
            if (is_lookup_table(family_of(t.name))) token_embd_bytes += t.nbytes;
        }
    }
    for (auto& kv : by_layer) moe.push_back(kv.second);
    // tied embeddings: with no separate output matrix the embedding table is also the LM head,
    // which is streamed in full every token
    if (!f.tensor("output.weight")) {
        if (const GTensor* te = f.tensor("token_embd.weight")) token_embd_bytes -= te->nbytes;
    }
    return true;
}

uint64_t ModelLayout::active_expert_bytes_per_token() const {
    uint64_t s = 0;
    for (auto& l : moe) s += l.expert_bytes() * (uint64_t)n_expert_used;
    return s;
}

}  // namespace qe
