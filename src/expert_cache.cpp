// Original code.
#include "expert_cache.h"
#include "common.h"
#include "io_pool.h"
#include <algorithm>
#include <cmath>

namespace qe {

void CachePolicy::init_classes(const std::vector<int>& counts, Kind k, double lambda) {
    int n = 0;
    for (int c : counts) n += c;
    slots_.assign((size_t)n, Slot());
    cls_.assign((size_t)n, 0);
    map_.clear();
    free_.assign(counts.size(), {});
    evictable_.assign(counts.size(), {});
    int s0 = 0;
    for (size_t c = 0; c < counts.size(); ++c) {
        for (int i = s0 + counts[c] - 1; i >= s0; --i) { free_[c].push_back(i); cls_[(size_t)i] = (int)c; }
        s0 += counts[c];
    }
    kind_ = k;
    lambda_ = lambda;
    now_ = 1;
}

double CachePolicy::rank(const Slot& x) const {
    switch (kind_) {
        case LRU: return (double)x.last;
        case LFU: return x.score + 1e-12 * (double)x.last;
        default: return std::log2(std::max(x.score, 1e-300)) + lambda_ * (double)x.last;
    }
}

double CachePolicy::rank_of_new(double w) const {
    Slot x;
    x.score = w;
    x.last = now_;
    return rank(x);
}

double CachePolicy::score(int s) const {
    const Slot& x = slots_[s];
    if (kind_ == LRFU) return x.score * std::pow(2.0, -lambda_ * (double)(now_ - x.last));
    return kind_ == LRU ? (double)x.last : x.score;
}

void CachePolicy::touch(int s, double w) {
    Slot& x = slots_[s];
    const bool in = x.pins == 0 && x.key != ~0ull;
    if (in) evictable_[(size_t)cls_[(size_t)s]].erase({x.rank, s});
    if (kind_ == LRFU) x.score = x.score * std::pow(2.0, -lambda_ * (double)(now_ - x.last)) + w;
    else x.score += w;
    x.last = now_;
    x.rank = rank(x);
    if (in) evictable_[(size_t)cls_[(size_t)s]].insert({x.rank, s});
}

void CachePolicy::demote(double cap) {
    for (int s = 0; s < (int)slots_.size(); ++s) {
        Slot& x = slots_[s];
        if (x.key == ~0ull) continue;
        const bool in = x.pins == 0;
        if (in) evictable_[(size_t)cls_[(size_t)s]].erase({x.rank, s});
        double cur = kind_ == LRFU ? x.score * std::pow(2.0, -lambda_ * (double)(now_ - x.last)) : x.score;
        x.score = std::min(cur, cap);
        if (kind_ == LRFU || kind_ == LRU) x.last = now_;
        x.rank = rank(x);
        if (in) evictable_[(size_t)cls_[(size_t)s]].insert({x.rank, s});
    }
}

void CachePolicy::pin(int s) {
    Slot& x = slots_[s];
    if (x.pins++ == 0 && x.key != ~0ull) evictable_[(size_t)cls_[(size_t)s]].erase({x.rank, s});
}

void CachePolicy::unpin(int s) {
    Slot& x = slots_[s];
    if (--x.pins == 0 && x.key != ~0ull) evictable_[(size_t)cls_[(size_t)s]].insert({x.rank, s});
}

int CachePolicy::place_if_below(uint64_t k, double min_rank, int cls) {
    auto& fr = free_[(size_t)cls];
    auto& ev = evictable_[(size_t)cls];
    int s = -1;
    if (!fr.empty()) {
        s = fr.back();
        fr.pop_back();
    } else {
        if (ev.empty()) return -1;
        auto it = ev.begin();
        if (it->first >= min_rank) return -1;
        s = it->second;
        ev.erase(it);
        map_.erase(slots_[s].key);
    }
    Slot& x = slots_[s];
    x = Slot();
    x.key = k;
    x.last = now_;
    x.rank = rank(x);
    map_[k] = s;
    evictable_[(size_t)cls_[(size_t)s]].insert({x.rank, s});
    return s;
}

int CachePolicy::place(uint64_t k, int cls) { return place_if_below(k, 1e300, cls); }

ExpertCache::ExpertCache(const FileSet* files, std::vector<std::vector<std::vector<ExpertPart>>> parts, uint8_t* base,
                         const std::vector<uint64_t>& class_bytes, const std::vector<int>& class_slots, const std::vector<int>& layer_class,
                         int io_threads, CachePolicy::Kind kind, double lambda)
    : files_(files), parts_(std::move(parts)), base_(base), layer_cls_(layer_class), class_slots_(class_slots) {
    pol_.init_classes(class_slots, kind, lambda);
    int nslots = 0;
    uint64_t off = 0;
    for (size_t c = 0; c < class_slots.size(); ++c)
        for (int i = 0; i < class_slots[c]; ++i, ++nslots) { slot_off_.push_back(off); off += class_bytes[c]; }
    layer_cls_.resize(parts_.size(), 0);
    st_.assign(nslots, EMPTY);
    was_prefetch_.assign(nslots, 0);
    pending_.assign(nslots, 0);
    in_qw_.assign(nslots, 0);
    slot_key_.assign(nslots, 0);
    part_off_.resize(parts_.size());
    for (size_t l = 0; l < parts_.size(); ++l) {
        if (parts_[l].empty()) continue;
        uint64_t o = 0;
        for (auto& p : parts_[l][0]) {
            part_off_[l].push_back(o);
            o += (p.bytes + 63) & ~63ull;
        }
        QE_CHECK(o <= class_bytes[(size_t)layer_cls_[l]], "expert of layer %zu (%llu bytes) does not fit its slot class", l, (unsigned long long)o);
    }
    for (int i = 0; i < std::max(1, io_threads); ++i) io_.emplace_back([this] { apply_thread_qos(); io_loop(); });
}

ExpertCache::~ExpertCache() {
    {
        std::lock_guard<std::mutex> g(m_);
        stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& t : io_) t.join();
}

void ExpertCache::io_loop() {
    for (;;) {
        Job job;
        uint64_t k;
        {
            std::unique_lock<std::mutex> lk(m_);
            io_cv_.wait(lk, [&] { return stop_ || !q_.empty() || !qw_.empty(); });
            if (stop_) return;
            std::deque<Job>& q = q_.empty() ? qw_ : q_;  // warm-up reads only when nothing else waits
            job = q.front();
            q.pop_front();
            k = slot_key_[job.slot];
        }
        const int layer = (int)(k >> 32), e = (int)(k & 0xffffffffu);
        const ExpertPart& p = parts_[layer][e][job.part];
        uint8_t* dst = addr(job.slot) + part_off_[layer][job.part] + job.off;
        QE_CHECK(files_->pread(dst, job.len, p.file_off + job.off), "expert read failed");
        bool done;
        {
            std::lock_guard<std::mutex> g(m_);
            bytes_read += job.len;
            done = --pending_[job.slot] == 0;
            if (done) {
                in_qw_[job.slot] = 0;
                st_[job.slot] = READY;
                pol_.unpin(job.slot);  // the loader's pin
            }
        }
        if (done) cv_.notify_all();
    }
}

int ExpertCache::start_load(uint64_t k, bool is_prefetch) {
    // a prefetch guess enters with half an access of credit and may only displace entries ranked
    // below that; a demand load takes the lowest-ranked unpinned slot
    const double pw = 0.5;
    int s = is_prefetch ? pol_.place_if_below(k, pol_.rank_of_new(pw), cls_of_key(k)) : pol_.place(k, cls_of_key(k));
    if (s < 0) return -1;
    if (is_prefetch) pol_.touch(s, pw);
    st_[s] = LOADING;
    was_prefetch_[s] = is_prefetch;
    pol_.pin(s);  // held until the read lands
    slot_key_[s] = k;
    const int layer = (int)(k >> 32), e = (int)(k & 0xffffffffu);
    const auto& ps = parts_[layer][e];
    uint32_t n = 0;
    for (uint32_t i = 0; i < (uint32_t)ps.size(); ++i) {
        const uint64_t step = piece_bytes > 0 ? std::max<uint64_t>(piece_bytes, 1024) : ps[i].bytes;
        for (uint64_t o = 0; o < ps[i].bytes; o += step) {
            q_.push_back(Job{s, i, o, std::min(step, ps[i].bytes - o), n == 0});
            ++n;
        }
    }
    if (n == 0) {  // an empty expert: nothing to read
        st_[s] = READY;
        pol_.unpin(s);
    }
    pending_[s] = n;
    ++loads;
    if (n > 1) io_cv_.notify_all(); else io_cv_.notify_one();
    return s;
}

const uint8_t* ExpertCache::acquire(int layer, int expert, bool* hit) {
    uint64_t k = CachePolicy::key(layer, expert);
    std::unique_lock<std::mutex> lk(m_);
    int s = pol_.find(k);
    *hit = s >= 0;
    if (s >= 0 && was_prefetch_[s]) { ++prefetch_hits; was_prefetch_[s] = 0; }
    if (s >= 0) promote_warm(s);
    if (s < 0) {
        while ((s = start_load(k, false)) < 0) cv_.wait(lk);  // every slot pinned: wait for one to free
        // demand loads jump the queue ahead of prefetches
        // (its pieces are the last ones pushed; move them to the front, in order)
        if (q_.size() > pending_[s]) std::rotate(q_.begin(), q_.end() - pending_[s], q_.end());
    }
    if (!prompt_mode_) pol_.touch(s);
    pol_.pin(s);
    cv_.wait(lk, [&] { return st_[s] == READY; });
    return addr(s);
}

void ExpertCache::release(int layer, int expert) {
    std::lock_guard<std::mutex> g(m_);
    int s = pol_.find(CachePolicy::key(layer, expert));
    if (s >= 0) pol_.unpin(s);
    cv_.notify_all();
}

void ExpertCache::prefetch(int layer, int expert) {
    std::lock_guard<std::mutex> g(m_);
    uint64_t k = CachePolicy::key(layer, expert);
    if (pol_.find(k) >= 0) return;
    // a guess must never queue ahead of real work: keep at most max_prefetch_queue guesses waiting
    // (cache_sim: unlimited prefetch saturated the SSD and lost 14%; a limit of 2 gained 24%)
    int queued = 0;
    for (auto& j : q_) queued += was_prefetch_[j.slot] && j.first;
    if (queued >= max_prefetch_queue) return;
    if (start_load(k, true) >= 0) ++prefetches_issued;
}

std::vector<const uint8_t*> ExpertCache::acquire_many(int layer, const std::vector<int>& experts, uint64_t* hits,
                                                    std::vector<char>* ready) {
    std::vector<int> slot(experts.size(), -1);
    std::unique_lock<std::mutex> lk(m_);
    bool demand = false;
    for (size_t i = 0; i < experts.size(); ++i) {
        uint64_t k = CachePolicy::key(layer, experts[i]);
        int s = pol_.find(k);
        if (s >= 0) {
            ++*hits;
            if (was_prefetch_[s]) { ++prefetch_hits; was_prefetch_[s] = 0; }
            promote_warm(s);
        } else {
            while ((s = start_load(k, false)) < 0) cv_.wait(lk);  // all pinned: wait for a slot
            demand = true;
        }
        if (!prompt_mode_) pol_.touch(s);
        pol_.pin(s);
        if (!ahead_.empty()) {
            auto it = ahead_.find(k);
            if (it != ahead_.end()) {
                pol_.unpin(it->second);
                --ahead_n_[(size_t)cls_of_key(k)];
                ahead_.erase(it);
            }
        }
        slot[i] = s;
    }
    // demand loads go ahead of queued prefetch guesses (their order among themselves is kept)
    if (demand && q_.size() > 1)
        std::stable_partition(q_.begin(), q_.end(), [&](const Job& j) { return !was_prefetch_[j.slot]; });
    std::vector<const uint8_t*> out(experts.size());
    if (ready) ready->assign(experts.size(), 0);
    for (size_t i = 0; i < experts.size(); ++i) {
        const int s = slot[i];
        if (ready) (*ready)[i] = st_[s] == READY;
        else cv_.wait(lk, [&] { return st_[s] == READY; });
        out[i] = addr(s);
    }
    return out;
}

void ExpertCache::wait_slots(const std::vector<const uint8_t*>& slots) {
    std::unique_lock<std::mutex> lk(m_);
    for (const uint8_t* p : slots) {
        const int s = (int)(std::upper_bound(slot_off_.begin(), slot_off_.end(), (uint64_t)(p - base_)) - slot_off_.begin()) - 1;
        cv_.wait(lk, [&] { return st_[s] == READY; });
    }
}

// m_ held: a warm-up read that a token now needs moves from the warm queue to the front of the
// demand queue (its pieces keep their order)
void ExpertCache::promote_warm(int s) {
    if (!in_qw_[s]) return;
    in_qw_[s] = 0;
    std::vector<Job> mine;
    for (auto it = qw_.begin(); it != qw_.end();) {
        if (it->slot == s) { mine.push_back(*it); it = qw_.erase(it); }
        else ++it;
    }
    q_.insert(q_.begin(), mine.begin(), mine.end());
}

uint64_t ExpertCache::advise(int layer, int expert) const {
    uint64_t n = 0;
    for (const auto& pt : parts_[(size_t)layer][(size_t)expert]) {
        files_->advise(pt.file_off, pt.bytes);
        n += pt.bytes;
    }
    return n;
}

void ExpertCache::missing_cached(uint64_t* total, uint64_t* cached) {
    uint64_t t = 0, c = 0;
    for (size_t l = 0; l < parts_.size(); ++l)
        for (size_t e = 0; e < parts_[l].size(); ++e) {
            if (parts_[l][e].empty() || resident((int)l, (int)e)) continue;
            for (const auto& pt : parts_[l][e]) {
                t += pt.bytes;
                c += files_->cached(pt.file_off, pt.bytes);
            }
        }
    *total = t;
    *cached = c;
}

void ExpertCache::warm(int layer, int expert, double w, bool load) {
    std::lock_guard<std::mutex> g(m_);
    const uint64_t k = CachePolicy::key(layer, expert);
    int s = pol_.find(k);
    if (s >= 0) { pol_.touch(s, w); return; }
    if (!load) return;
    s = pol_.place_if_below(k, pol_.rank_of_new(w), cls_of_key(k));
    if (s < 0) return;
    pol_.touch(s, w);
    st_[s] = LOADING;
    was_prefetch_[s] = 1;
    pol_.pin(s);
    slot_key_[s] = k;
    const auto& ps = parts_[layer][expert];
    uint32_t n = 0;
    for (uint32_t i = 0; i < (uint32_t)ps.size(); ++i) {
        const uint64_t step = piece_bytes > 0 ? std::max<uint64_t>(piece_bytes, 1024) : ps[i].bytes;
        for (uint64_t o = 0; o < ps[i].bytes; o += step) {
            qw_.push_back(Job{s, i, o, std::min(step, ps[i].bytes - o), n == 0});
            ++n;
        }
    }
    if (n == 0) { st_[s] = READY; pol_.unpin(s); }
    pending_[s] = n;
    in_qw_[s] = n > 0;
    ++loads;
    ++prefetches_issued;
    io_cv_.notify_all();
}

void ExpertCache::load_ahead(int layer, const std::vector<int>& experts, bool hold, bool guess) {
    std::lock_guard<std::mutex> g(m_);
    const int c = layer_cls_[(size_t)layer];
    if (hold) {
        if (ahead_n_.size() != class_slots_.size()) ahead_n_.assign(class_slots_.size(), 0);
        // held pins never take more than a quarter of the class, so demand reads always find slots
        if (ahead_n_[(size_t)c] + (int)experts.size() > class_slots_[(size_t)c] / 4) return;
    }
    for (int e : experts) {
        uint64_t k = CachePolicy::key(layer, e);
        if (pol_.find(k) >= 0) continue;
        const int s = start_load(k, guess);
        if (s < 0) break;  // nothing evictable left: stop, the demand path will load the rest
        if (guess) ++prefetches_issued;
        if (hold) {
            pol_.pin(s);
            ahead_[k] = s;
            ++ahead_n_[(size_t)c];
        }
    }
}

void ExpertCache::release_ahead() {
    {
        std::lock_guard<std::mutex> g(m_);
        for (auto& kv : ahead_) pol_.unpin(kv.second);
        ahead_.clear();
        std::fill(ahead_n_.begin(), ahead_n_.end(), 0);
    }
    cv_.notify_all();
}

}  // namespace qe
