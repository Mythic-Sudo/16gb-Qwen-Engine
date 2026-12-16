// Routed-expert cache: fixed-size slots in one buffer, frequency+recency replacement, async loads
// from the model file with page-cache bypass, prefetch hints. The policy part is separate so the
// offline simulator (tools/cache_sim) runs exactly the same replacement code. Original code.
#pragma once
#include "io_pool.h"
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qe {

// Pure bookkeeping: which (layer, expert) sits in which slot, and who to evict.
// Eviction is O(log n): every policy's ranking is kept as a time-invariant key in an ordered set.
// For LRFU the decayed score s * 2^(-lambda (now - last)) orders like log2(s) + lambda * last,
// which does not change while a slot is idle, so no rescoring is needed as time passes.
class CachePolicy {
public:
    enum Kind { LRU, LFU, LRFU };
    void init(int nslots, Kind k, double lambda) { init_classes(std::vector<int>{nslots}, k, lambda); }
    // round 44: slots in size classes (class c owns counts[c] consecutive slots); a key only ever
    // takes a slot of its own class, and each class evicts among its own slots
    void init_classes(const std::vector<int>& counts, Kind k, double lambda);
    static uint64_t key(int layer, int expert) { return ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert; }
    int find(uint64_t k) const {
        auto it = map_.find(k);
        return it == map_.end() ? -1 : it->second;
    }
    void touch(int slot, double weight = 1.0);   // an access at the current time
    // slot to hold key k (k must be absent): a free slot or the lowest-ranked unpinned one; -1 if none
    int place(uint64_t k, int cls = 0);
    // like place() but only takes a free slot or evicts a slot ranked below `min_rank`
    // (used by prefetch so a guess never pushes out something more valuable)
    int place_if_below(uint64_t k, double min_rank, int cls = 0);
    double rank_of_new(double weight = 1.0) const;  // rank a slot would get from one access now
    void tick() { ++now_; }                       // advance time (one unit per layer step)
    uint64_t now() const { return now_; }
    void pin(int slot);
    void unpin(int slot);
    uint64_t slot_key(int slot) const { return slots_[slot].key; }
    int nslots() const { return (int)slots_.size(); }
    int used() const { return (int)map_.size(); }
    double score(int slot) const;  // current decayed score (reporting)
    void demote(double s);         // cap every resident score at s, as if accessed now
    struct Slot { uint64_t key = ~0ull; double score = 0; uint64_t last = 0; int pins = 0; double rank = 0; };
private:
    double rank(const Slot& x) const;
    std::vector<Slot> slots_;
    std::unordered_map<uint64_t, int> map_;
    std::vector<int> cls_;                                     // class of each slot
    std::vector<std::vector<int>> free_;                       // per class
    std::vector<std::set<std::pair<double, int>>> evictable_;  // per class: (rank, slot) for occupied, unpinned slots
    Kind kind_ = LRFU;
    double lambda_ = 0.01;
    uint64_t now_ = 1;
};

struct ExpertPart { uint64_t file_off; uint64_t bytes; };  // one tensor's slice of one expert

class ExpertCache {
public:
    // parts[layer][expert] = the slices to load (gate, up, down...) laid back to back in a slot.
    // base: nslots * slot_bytes of caller-owned memory (a Metal buffer on the GPU path).
    // round 44: slots come in size classes: class c holds class_slots[c] slots of class_bytes[c] bytes,
    // laid out one class after another from base; layer_class[layer] picks the class of its experts
    ExpertCache(const FileSet* files, std::vector<std::vector<std::vector<ExpertPart>>> parts, uint8_t* base,
                const std::vector<uint64_t>& class_bytes, const std::vector<int>& class_slots, const std::vector<int>& layer_class,
                int io_threads, CachePolicy::Kind kind, double lambda);
    ~ExpertCache();
    // Blocks until (layer, expert) is resident; pins it. hit: was it already there (or loading)?
    const uint8_t* acquire(int layer, int expert, bool* hit);
    void release(int layer, int expert);
    void prefetch(int layer, int expert);  // start an async load if absent and a slot is free to take
    // prefill: start every missing load first, then wait for all; pins each. Returns slot addresses
    // in the order of `experts` and counts hits.
    // ready != nullptr: do not wait; ready[i] says whether experts[i] is resident now (the rest are
    // loading into the returned slots; wait for them with wait_slots)
    std::vector<const uint8_t*> acquire_many(int layer, const std::vector<int>& experts, uint64_t* hits,
                                             std::vector<char>* ready = nullptr);
    void wait_slots(const std::vector<const uint8_t*>& slots);
    // prefill: queue loads (not guesses) for experts the next layer will need, without waiting
    // hold: keep each started read pinned until acquire_many takes it (or release_ahead), so a read
    // started several layers early is not evicted by the reads in between (round 52)
    // guess: enter as prefetch guesses (take only slots ranked below a fresh half access)
    void load_ahead(int layer, const std::vector<int>& experts, bool hold = false, bool guess = false);
    void release_ahead();
    void step() { std::lock_guard<std::mutex> g(m_); pol_.tick(); }
    // after a prompt: cap every resident entry's score at s accesses, so next-layer guesses in decode
    // can displace prompt-loaded experts at once (they had many accesses and blocked the guesses)
    void demote(double s) { std::lock_guard<std::mutex> g(m_); pol_.demote(s); }
    // round 30: while a prompt runs, its reads leave the decode working set alone: a hit is not
    // credited and a miss enters with no score, so later prompt reads evict prompt-loaded slots
    // first and the experts decode used stay resident for the next reply (agent turns)
    void set_prompt_mode(bool on) { std::lock_guard<std::mutex> g(m_); prompt_mode_ = on; }
    // after a prompt: credit a resident expert with w accesses; a missing one is read in the
    // background (behind demand reads) when load is set and a slot ranked below w is free to take
    void warm(int layer, int expert, double w, bool load);
    // round 55: is (layer, expert) in a slot (or loading into one)?
    bool resident(int layer, int expert) { std::lock_guard<std::mutex> g(m_); return pol_.find(CachePolicy::key(layer, expert)) >= 0; }
    // round 55: ask the OS to read the expert's bytes into its file cache; returns the bytes asked for
    uint64_t advise(int layer, int expert) const;
    // round 55: of the experts not in a slot, bytes in total and bytes the OS file cache holds now
    void missing_cached(uint64_t* total, uint64_t* cached);
    int nslots() const { return pol_.nslots(); }
    int layer_slots(int layer) const { return class_slots_[(size_t)layer_cls_[(size_t)layer]]; }  // slots its experts can use
    // offsets of each part inside a slot
    const std::vector<uint64_t>& part_offsets(int layer) const { return part_off_[layer]; }
    int max_prefetch_queue = 2;
    // reads are split into pieces of this many bytes (0: one read per part), so one missing expert
    // keeps several I/O threads busy instead of one (round 25; the SSD needs queue depth)
    uint64_t piece_bytes = 256 << 10;
    uint64_t loads = 0, prefetches_issued = 0, prefetch_hits = 0, bytes_read = 0;

private:
    enum St : uint8_t { EMPTY, LOADING, READY };
    void io_loop();
    int start_load(uint64_t k, bool is_prefetch);  // m_ held; returns slot or -1
    const FileSet* files_;
    std::vector<std::vector<std::vector<ExpertPart>>> parts_;
    std::vector<std::vector<uint64_t>> part_off_;
    uint8_t* base_;
    std::vector<uint64_t> slot_off_;  // byte offset of each slot from base_ (ascending)
    std::vector<int> layer_cls_, class_slots_;
    uint8_t* addr(int s) const { return base_ + slot_off_[(size_t)s]; }
    int cls_of_key(uint64_t k) const { return layer_cls_[(size_t)(k >> 32)]; }
    CachePolicy pol_;
    std::vector<St> st_;
    std::vector<uint8_t> was_prefetch_;
    std::mutex m_;
    std::condition_variable cv_, io_cv_;
    struct Job { int slot; uint32_t part; uint64_t off, len; bool first; };  // one piece of one part
    std::deque<Job> q_;
    std::deque<Job> qw_;              // warm-up reads after a prompt, served when q_ is empty
    std::vector<uint8_t> in_qw_;      // slot has pieces in qw_
    void promote_warm(int s);
    std::vector<uint32_t> pending_;  // pieces still to land, per slot
    std::vector<uint64_t> slot_key_;  // the key being loaded into each slot
    std::vector<std::thread> io_;
    bool stop_ = false;
    bool prompt_mode_ = false;
    std::unordered_map<uint64_t, int> ahead_;  // key -> slot pinned by load_ahead(hold)
    std::vector<int> ahead_n_;                  // such pins per size class
};

}  // namespace qe
