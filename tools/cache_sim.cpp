// Expert-cache and prefetch simulator. Original code.
//
// Replays a routing trace (synthetic, or recorded with `qe run --trace`) through the same
// CachePolicy the engine uses, with a simple model of the SSD (bandwidth, per-read latency,
// queue depth, demand reads served before prefetches) and of GPU compute per layer, and reports
// hit rate, bytes read and decode tokens/s. Every number it prints is SIMULATED under the stated
// assumptions; the real trace and the real SSD curve come from the Mac.
#include "expert_cache.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace qe;

struct Cfg {
    int layers = 40, experts = 256, topk = 8;
    double expert_mb = 1.67;   // IQ4_XS estimate (LIMITS.md); IQ3_XXS 1.20
    double budget_gb = 7.5;
    std::string policy = "lrfu";
    double lambda = 0.05;      // per layer step
    int tokens = 3000, warm = 1000;
    double alpha = 0.8, rho = 0.35, mix = 0.5;
    int seg = 400;             // tokens per topic segment
    double acc = 0.75;         // predictor recall for the next layer's experts
    int pk = 8;                // number of guesses per layer
    int la = 1;                // lookahead in layers (1 = predict l+1 during l)
    double acc_decay = 0.8;    // recall multiplier per extra lookahead layer
    double ssd_gbps = 3.0, lat_us = 80;
    int qd = 8, parts = 3;     // reads per expert: 3 = gate/up/down as stored, 1 = repacked
    double layer_ms = 0.403;   // compute per layer with everything resident (LIMITS ceiling 62 t/s)
    double issue_frac = 0.5;   // where in layer l the prediction for l+la is issued
    bool prefetch = true;
    double pf_weight = 0.5;    // credit a prefetched entry gets; it may only evict entries ranked below that
    int pf_max_queue = 1 << 20; // drop a prefetch when this many prefetch reads are already queued
    double l2_gb = 0, l2_gbps = 12;  // OS file cache behind our cache (pread without F_NOCACHE): size, copy speed
    uint64_t seed = 1;
    std::string trace;
};

// ------------------------------------------------------------------ traces
using Trace = std::vector<std::vector<std::vector<int>>>;  // [token][layer] -> experts

static std::vector<double> zipf(int n, double a, std::mt19937_64& rng) {
    std::vector<double> w(n);
    std::vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    double s = 0;
    for (int i = 0; i < n; ++i) { w[perm[i]] = 1.0 / std::pow(i + 1.0, a); s += w[perm[i]]; }
    for (auto& x : w) x /= s;
    return w;
}

static int draw(const std::vector<double>& p, const std::vector<char>& taken, std::mt19937_64& rng) {
    double tot = 0;
    for (size_t i = 0; i < p.size(); ++i) if (!taken[i]) tot += p[i];
    double r = std::uniform_real_distribution<double>(0, tot)(rng);
    for (size_t i = 0; i < p.size(); ++i) {
        if (taken[i]) continue;
        r -= p[i];
        if (r <= 0) return (int)i;
    }
    for (size_t i = p.size(); i-- > 0;) if (!taken[i]) return (int)i;
    return 0;
}

static Trace synth(const Cfg& c) {
    std::mt19937_64 rng(c.seed);
    const int T = c.warm + c.tokens;
    std::vector<std::vector<double>> glob(c.layers), loc(c.layers);
    for (int l = 0; l < c.layers; ++l) glob[l] = zipf(c.experts, c.alpha, rng);
    Trace tr(T, std::vector<std::vector<int>>(c.layers));
    std::uniform_real_distribution<double> U(0, 1);
    for (int t = 0; t < T; ++t) {
        if (t % c.seg == 0)
            for (int l = 0; l < c.layers; ++l) loc[l] = zipf(c.experts, c.alpha, rng);
        for (int l = 0; l < c.layers; ++l) {
            std::vector<double> p(c.experts);
            for (int e = 0; e < c.experts; ++e) p[e] = (1 - c.mix) * glob[l][e] + c.mix * loc[l][e];
            std::vector<char> taken(c.experts, 0);
            auto& out = tr[t][l];
            std::vector<int> prev = t ? tr[t - 1][l] : std::vector<int>();
            std::shuffle(prev.begin(), prev.end(), rng);
            size_t pi = 0;
            while ((int)out.size() < c.topk) {
                int e;
                if (pi < prev.size() && U(rng) < c.rho) e = prev[pi++];
                else e = draw(p, taken, rng);
                if (taken[e]) continue;
                taken[e] = 1;
                out.push_back(e);
            }
        }
    }
    return tr;
}

static bool load_trace(const Cfg& c, Trace* tr) {
    FILE* f = std::fopen(c.trace.c_str(), "r");
    if (!f) return false;
    std::vector<std::vector<int>> rows;
    char line[4096];
    while (std::fgets(line, sizeof line, f)) {
        std::vector<int> r;
        for (char* p = std::strtok(line, " \t\r\n"); p; p = std::strtok(nullptr, " \t\r\n")) r.push_back(std::atoi(p));
        if (!r.empty()) rows.push_back(r);
    }
    std::fclose(f);
    tr->clear();
    for (size_t i = 0; i + c.layers <= rows.size(); i += c.layers)
        tr->emplace_back(rows.begin() + (long)i, rows.begin() + (long)i + c.layers);
    return !tr->empty();
}

// ------------------------------------------------------------------ SSD model
// One bandwidth-shared device: reads are served one at a time at full bandwidth (a fluid
// approximation of qd parallel reads), each paying lat/qd of bandwidth time for its setup and
// landing lat after its transfer ends. Demand reads are served before queued prefetches.
struct Ssd {
    double gbps, lat, qd;
    double t = 0;  // device busy until
    struct Req { uint64_t key; double bytes, issue; bool demand; };
    std::deque<Req> dq, pq;
    std::unordered_map<uint64_t, double> ready;  // key -> time its data is usable
    double busy = 0, bytes = 0;
    std::unordered_map<uint64_t, int> inpq;  // keys queued in pq (round 47: pending() was a scan, hours on long traces)
    void submit(uint64_t k, double b, double at, bool demand) { (demand ? dq : pq).push_back({k, b, at, demand}); if (!demand) ++inpq[k]; }
    bool pending(uint64_t k) const { auto it = inpq.find(k); return it != inpq.end() && it->second > 0; }
    void unq(uint64_t k) { auto it = inpq.find(k); if (it != inpq.end() && --it->second <= 0) inpq.erase(it); }
    void promote(uint64_t k, double at) {
        if (!pending(k)) return;
        for (auto it = pq.begin(); it != pq.end(); ++it)
            if (it->key == k) { Req r = *it; pq.erase(it); unq(k); r.demand = true; r.issue = std::max(r.issue, at); dq.push_back(r); return; }
    }
    bool step(double until) {  // serve one request that can start before `until`
        std::deque<Req>* q = nullptr;
        if (!dq.empty() && dq.front().issue <= t) q = &dq;  // a waiting demand read always goes first
        else {
            double sd = dq.empty() ? 1e300 : std::max(t, dq.front().issue);
            double sp = pq.empty() ? 1e300 : std::max(t, pq.front().issue);
            if (sd == 1e300 && sp == 1e300) return false;
            q = sd <= sp ? &dq : &pq;
        }
        Req r = q->front();
        double start = std::max(t, r.issue);
        if (start >= until) return false;
        q->pop_front();
        if (q == &pq) unq(r.key);
        double dur = r.bytes / (gbps * 1e9) + lat / qd;
        t = start + dur;
        busy += dur;
        bytes += r.bytes;
        ready[r.key] = t + lat * (1 - 1 / qd);
        return true;
    }
    void run_until(double until) { while (step(until)) {} }
    double wait_for(uint64_t k) {  // serve until k has landed; returns its ready time
        for (;;) {
            auto it = ready.find(k);
            if (it != ready.end()) return it->second;
            if (!step(1e300)) return t;
        }
    }
};

// ------------------------------------------------------------------ simulation
struct Result {
    double l2_hit = 0;
    double tps = 0, hit = 0, partial = 0, bytes_tok = 0, stall_frac = 0, util = 0, pf_used = 0, pf_issued_tok = 0;
};

static Result simulate(const Cfg& c, const Trace& tr) {
    const double eb = c.expert_mb * 1e6;
    int nslots = (int)(c.budget_gb * 1e9 / eb);
    nslots = std::max(nslots, 2 * c.topk + c.pk * c.la);
    CachePolicy pol;
    pol.init(nslots, c.policy == "lru" ? CachePolicy::LRU : c.policy == "lfu" ? CachePolicy::LFU : CachePolicy::LRFU, c.lambda);
    Ssd ssd{c.ssd_gbps, c.lat_us * 1e-6, (double)c.qd, 0, {}, {}, {}, 0, 0};  // NOLINT
    Ssd mem{c.l2_gbps, 10e-6, 4.0, 0, {}, {}, {}, 0, 0};  // copies out of the OS file cache
    // the OS file cache, modeled as LRU over whole experts; reads that hit it skip the SSD
    const size_t l2_cap = (size_t)(c.l2_gb * 1e9 / eb);
    std::list<uint64_t> l2_lru;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> l2_map;
    std::unordered_map<uint64_t, Ssd*> dev_of;  // which device serves a key's current load
    uint64_t l2_hits = 0, l2_meas = 0;
    std::mt19937_64 rng(c.seed * 7919 + 1);
    std::uniform_real_distribution<double> U(0, 1);
    std::unordered_map<uint64_t, bool> from_pf;  // resident key came from a prefetch and was not yet used
    double now = 0, t_meas = 0, b_meas = 0, busy_meas = 0, stall = 0;
    uint64_t hits = 0, partial = 0, misses = 0, pf_issued = 0, pf_used = 0;
    const int T = (int)tr.size();
    const int nl = (int)tr[0].size();
    auto issue_load = [&](uint64_t k, double at, bool demand) {
        Ssd* d = &ssd;
        if (l2_cap) {
            auto it = l2_map.find(k);
            if (it != l2_map.end()) { l2_lru.erase(it->second); d = &mem; ++l2_hits; }
            l2_lru.push_front(k);
            l2_map[k] = l2_lru.begin();
            if (l2_lru.size() > l2_cap) { l2_map.erase(l2_lru.back()); l2_lru.pop_back(); }
        }
        dev_of[k] = d;
        for (int i = 0; i < c.parts; ++i) { d->ready.erase(k * 4 + (uint64_t)i); d->submit(k * 4 + (uint64_t)i, eb / c.parts, at, demand); }
    };
    auto ready_time = [&](uint64_t k, double need, bool demand) {
        double r = 0;
        Ssd* d = dev_of.count(k) ? dev_of[k] : &ssd;
        for (int i = 0; i < c.parts; ++i) {
            uint64_t kk = k * 4 + (uint64_t)i;
            if (demand && d->pending(kk)) d->promote(kk, need);
            r = std::max(r, d->wait_for(kk));
        }
        return r;
    };
    auto landed_by = [&](uint64_t k, double need) {
        Ssd* d = dev_of.count(k) ? dev_of[k] : &ssd;
        for (int i = 0; i < c.parts; ++i) {
            auto r = d->ready.find(k * 4 + (uint64_t)i);
            if (r == d->ready.end() || r->second > need) return false;
        }
        return true;
    };
    for (int t = 0; t < T; ++t) {
        if (t == c.warm) { t_meas = now; b_meas = ssd.bytes; busy_meas = ssd.busy; hits = partial = misses = pf_issued = pf_used = 0; stall = 0; l2_meas = l2_hits; }
        for (int l = 0; l < nl; ++l) {
            // prefetch for layer l + la, issued partway through layer l
            const int tl = l + c.la;
            if (c.prefetch && tl < nl) {
                const double acc = c.acc * std::pow(c.acc_decay, c.la - 1);
                const double at = now + c.issue_frac * c.layer_ms * 1e-3;
                std::vector<int> guess;
                std::vector<char> in(c.experts, 0);
                for (int e : tr[t][tl]) if (U(rng) < acc) { guess.push_back(e); in[e] = 1; }
                std::uniform_int_distribution<int> R(0, c.experts - 1);
                while ((int)guess.size() < c.pk) { int e = R(rng); if (!in[e]) { in[e] = 1; guess.push_back(e); } }
                for (int e : guess) {
                    uint64_t k = CachePolicy::key(tl, e);
                    if (pol.find(k) >= 0) continue;
                    if ((int)ssd.pq.size() >= c.pf_max_queue * c.parts) break;
                    int s = pol.place_if_below(k, pol.rank_of_new(c.pf_weight));
                    if (s < 0) continue;
                    pol.touch(s, c.pf_weight);
                    issue_load(k, at, false);
                    from_pf[k] = true;
                    ++pf_issued;
                }
            }
            // demand for layer l
            double need = now, done = now;
            std::vector<int> slots;
            for (int e : tr[t][l]) {
                uint64_t k = CachePolicy::key(l, e);
                int s = pol.find(k);
                if (s < 0) {
                    s = pol.place(k);
                    if (s < 0) { std::fprintf(stderr, "cache too small for one layer\n"); std::exit(1); }
                    issue_load(k, need, true);
                    from_pf.erase(k);
                    ++misses;
                } else {
                    auto it = from_pf.find(k);
                    if (it != from_pf.end()) { ++pf_used; from_pf.erase(it); }
                    (landed_by(k, need) ? hits : partial)++;
                }
                pol.touch(s, 1.0);
                pol.pin(s);
                slots.push_back(s);
            }
            for (int e : tr[t][l]) done = std::max(done, ready_time(CachePolicy::key(l, e), need, true));
            stall += done - now;
            now = done + c.layer_ms * 1e-3;
            ssd.run_until(now);  // background prefetch progress during compute
            mem.run_until(now);
            for (int s : slots) pol.unpin(s);
            pol.tick();
        }
    }
    Result r;
    const int meas = T - c.warm;
    const double el = now - t_meas;
    const double acc = (double)(hits + partial + misses);
    r.tps = meas / el;
    r.hit = hits / acc;
    r.partial = partial / acc;
    r.bytes_tok = (ssd.bytes - b_meas) / meas;
    r.stall_frac = stall / el;
    r.util = (ssd.busy - busy_meas) / el;
    r.pf_used = pf_issued ? (double)pf_used / pf_issued : 0;
    r.pf_issued_tok = (double)pf_issued / meas;
    r.l2_hit = (double)(l2_hits - l2_meas) / std::max(1.0, (double)(misses + pf_issued));
    return r;
}

static void usage() {
    std::fprintf(stderr,
        "usage: cache_sim [options]   (all results are simulated)\n"
        "  --quant iq4xs|iq3xxs | --expert-mb X     bytes per (layer, expert)\n"
        "  --budget-gb G  --policy lru|lfu|lrfu  --lambda L\n"
        "  --trace file (lines of expert ids, token-major, --layers lines per token) | synthetic:\n"
        "  --alpha A (zipf skew)  --rho R (reuse from previous token)  --mix M --seg N (topic drift)\n"
        "  --acc A --pk N --la N  (prefetch recall, guesses per layer, lookahead)  --no-prefetch\n"
        "  --pf-weight W (credit of a prefetched entry)  --pf-max-queue N (drop prefetches beyond N queued)\n"
        "  --ssd-gbps G --lat-us U --qd N --parts 3|1 --layer-ms M  --l2-gb G --l2-gbps B (OS file cache)\n"
        "  --tokens N --warm N --seed S --sweep (grid over policy/budget/prefetch) --json\n");
}

int main(int argc, char** argv) {
    Cfg c;
    bool sweep = false, json = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> const char* { if (i + 1 >= argc) { usage(); std::exit(1); } return argv[++i]; };
        if (a == "--quant") { std::string q = nx(); c.expert_mb = q == "iq3xxs" ? 1.20 : 1.67; }
        else if (a == "--expert-mb") c.expert_mb = std::atof(nx());
        else if (a == "--budget-gb") c.budget_gb = std::atof(nx());
        else if (a == "--policy") c.policy = nx();
        else if (a == "--lambda") c.lambda = std::atof(nx());
        else if (a == "--trace") c.trace = nx();
        else if (a == "--layers") c.layers = std::atoi(nx());
        else if (a == "--experts") c.experts = std::atoi(nx());
        else if (a == "--topk") c.topk = std::atoi(nx());
        else if (a == "--alpha") c.alpha = std::atof(nx());
        else if (a == "--rho") c.rho = std::atof(nx());
        else if (a == "--mix") c.mix = std::atof(nx());
        else if (a == "--seg") c.seg = std::atoi(nx());
        else if (a == "--acc") c.acc = std::atof(nx());
        else if (a == "--pk") c.pk = std::atoi(nx());
        else if (a == "--la") c.la = std::atoi(nx());
        else if (a == "--no-prefetch") c.prefetch = false;
        else if (a == "--ssd-gbps") c.ssd_gbps = std::atof(nx());
        else if (a == "--lat-us") c.lat_us = std::atof(nx());
        else if (a == "--qd") c.qd = std::atoi(nx());
        else if (a == "--parts") c.parts = std::atoi(nx());
        else if (a == "--layer-ms") c.layer_ms = std::atof(nx());
        else if (a == "--pf-weight") c.pf_weight = std::atof(nx());
        else if (a == "--pf-max-queue") c.pf_max_queue = std::atoi(nx());
        else if (a == "--l2-gb") c.l2_gb = std::atof(nx());
        else if (a == "--l2-gbps") c.l2_gbps = std::atof(nx());
        else if (a == "--tokens") c.tokens = std::atoi(nx());
        else if (a == "--warm") c.warm = std::atoi(nx());
        else if (a == "--seed") c.seed = std::strtoull(nx(), nullptr, 10);
        else if (a == "--sweep") sweep = true;
        else if (a == "--json") json = true;
        else { usage(); return 1; }
    }
    Trace tr;
    if (!c.trace.empty()) {
        if (!load_trace(c, &tr)) { std::fprintf(stderr, "cannot read trace %s\n", c.trace.c_str()); return 1; }
        c.warm = std::min<int>(c.warm, (int)tr.size() / 3);
    } else {
        tr = synth(c);
    }
    auto print = [&](const Cfg& x, const Result& r) {
        if (json)
            std::printf("{\"policy\":\"%s\",\"lambda\":%g,\"budget_gb\":%g,\"expert_mb\":%g,\"prefetch\":%d,\"acc\":%g,\"pk\":%d,\"la\":%d,"
                        "\"parts\":%d,\"alpha\":%g,\"rho\":%g,\"tps\":%.2f,\"hit\":%.4f,\"partial\":%.4f,\"mb_per_tok\":%.1f,"
                        "\"stall\":%.3f,\"ssd_util\":%.3f,\"pf_used\":%.3f,\"l2_gb\":%g,\"l2_hit\":%.3f,\"simulated\":true}\n",
                        x.policy.c_str(), x.lambda, x.budget_gb, x.expert_mb, x.prefetch, x.acc, x.pk, x.la, x.parts, x.alpha,
                        x.rho, r.tps, r.hit, r.partial, r.bytes_tok / 1e6, r.stall_frac, r.util, r.pf_used, x.l2_gb, r.l2_hit);
        else
            std::printf("%-5s l=%-5g %4.1fGB %4.2fMB pf=%d acc=%.2f pk=%-2d la=%d parts=%d | %6.2f t/s  hit %5.1f%% late %4.1f%%  %6.1f MB/tok  stall %4.1f%%  ssd %4.1f%%  pf-used %4.1f%%  l2 %.1fGB hit %4.1f%%\n",
                        x.policy.c_str(), x.lambda, x.budget_gb, x.expert_mb, x.prefetch, x.acc, x.pk, x.la, x.parts, r.tps,
                        100 * r.hit, 100 * r.partial, r.bytes_tok / 1e6, 100 * r.stall_frac, 100 * r.util, 100 * r.pf_used, x.l2_gb, 100 * r.l2_hit);
        std::fflush(stdout);
    };
    if (!sweep) { print(c, simulate(c, tr)); return 0; }
    for (std::string pol : {"lru", "lfu", "lrfu"})
        for (double lam : (pol == "lrfu" ? std::vector<double>{0.005, 0.02, 0.05, 0.2} : std::vector<double>{0}))
            for (bool pf : {false, true}) {
                Cfg x = c;
                x.policy = pol;
                x.lambda = lam;
                x.prefetch = pf;
                print(x, simulate(x, tr));
            }
    return 0;
}
