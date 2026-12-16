// Prompt prefixes kept on the SSD: the 8-bit KV rows of the attention layers plus the recurrent
// state at the prefix's end, so a new chat, a side request or a restart that shares a long prompt
// start (an agent's system prompt and tools) skips recomputing it. Entries form a tree: each file
// holds the KV rows of its own span [n0, n) and names its parent (the entry for [0, n0)), so a
// conversation saved at several points writes each row once. Original code.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace qe {

// Where KV rows came from: segments (end position, stream id) covering [0, n) in order. A stream id
// names one uninterrupted computation; two states whose lineages agree over [0, x) hold bit-identical
// KV rows there. The device's results depend on how a prompt was split into passes, so rows of the
// same tokens computed in another pass can differ in the last bits.
using Lineage = std::vector<std::pair<uint64_t, uint64_t>>;
// number of leading positions on which two lineages agree
size_t lin_common(const Lineage& a, const Lineage& b);
// a lineage cut to [0, n)
Lineage lin_prefix(const Lineage& a, size_t n);

class PrefixStore {
public:
    struct Entry {
        uint64_t id = 0, parent = 0;  // parent 0: none (n0 == 0)
        int n0 = 0, n = 0;
        std::vector<int32_t> toks;    // all n tokens
        std::string path;
        uint64_t bytes = 0;
        double used = 0;              // last use (unix seconds)
        Lineage lin;                  // which computation made each KV row (see lin_common)
    };
    // rows[k*4 + w]: bytes per position of KV array w (0 K, 1 V, 2 K scales, 3 V scales) of KV layer k
    bool open(const std::string& dir, const std::string& fingerprint, double budget_gb, const std::vector<size_t>& rows,
              std::string* err);
    bool on() const { return on_; }
    // longest entry with n <= limit whose tokens are a prefix of toks[0..len); -1: none
    int find(const int32_t* toks, size_t len, size_t limit) const;
    bool has(const int32_t* toks, size_t n) const;  // an entry for exactly toks[0..n)
    const Entry& entry(int i) const { return ents_[(size_t)i]; }
    // kv(k, w, p0, cnt): pointer to cnt contiguous rows of array w of KV layer k starting at position p0
    using KvRows = std::function<uint8_t*(int k, int w, int p0, int cnt)>;
    // save toks[0..n) with the recurrent state parts (float arrays) at n and the live rows' lineage; the
    // KV rows of [n0, n) are read through kv, where n0 is the longest saved prefix below n whose rows are
    // the live rows bit for bit (same lineage). Returns bytes written (0: skipped).
    uint64_t save(const int32_t* toks, int n, const Lineage& lin, const std::vector<const std::vector<float>*>& parts,
                  const KvRows& kv);
    // load entry i: its state parts, and the KV rows of [from, n) (rows below `from` are already right)
    bool load(int i, int from, std::vector<std::vector<float>>* parts, const KvRows& kv, uint64_t* bytes_read);
    std::string dir() const { return dir_; }
    size_t count() const { return ents_.size(); }
    uint64_t total_bytes() const;

private:
    bool read_header(const std::string& path, Entry* e, std::vector<uint64_t>* part_n, uint64_t* hdr_bytes) const;
    void evict(uint64_t incoming);
    void touch(int i);
    int index_of(uint64_t id) const;
    bool on_ = false;
    std::string dir_;
    uint64_t budget_ = 0, next_id_ = 1;
    std::vector<size_t> rows_;
    std::vector<Entry> ents_;
};

}  // namespace qe
