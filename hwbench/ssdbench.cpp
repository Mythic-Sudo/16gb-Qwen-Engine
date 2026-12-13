// SSD throughput on a real file: sequential and random reads, several sizes and queue depths,
// with the page cache bypassed (F_NOCACHE) and with it (second pass over a warmed region).
// Original code. Usage: ssdbench <file> [--seconds 2] [--json out.json]
#include "io_pool.h"
#include <algorithm>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace qe;

struct Res { std::string name; int qd; uint64_t size; double gbs, iops, ms_per_op; };

static Res run(const std::string& path, const char* name, bool nocache, bool sequential, uint64_t bsize, int qd,
               double seconds, uint64_t region_off, uint64_t region_len, uint64_t seed) {
    IOPool pool(std::vector<std::string>{path}, qd, nocache);
    size_t buflen = (size_t)(bsize * (uint64_t)qd);
    void* buf = nullptr;
    QE_CHECK(posix_memalign(&buf, 16384, buflen) == 0, "alloc");
    std::memset(buf, 0, buflen);
    std::mt19937_64 rng(seed);
    uint64_t nblocks = region_len / bsize;
    uint64_t seq_pos = 0, bytes = 0, ops = 0;
    double t0 = now_sec();
    std::vector<ReadReq> reqs((size_t)qd);
    while (now_sec() - t0 < seconds) {
        for (int i = 0; i < qd; ++i) {
            uint64_t blk = sequential ? (seq_pos++ % nblocks) : (rng() % nblocks);
            reqs[(size_t)i] = {region_off + blk * bsize, bsize, (uint8_t*)buf + bsize * (uint64_t)i};
        }
        bytes += pool.read_all(reqs);
        ops += (uint64_t)qd;
    }
    double dt = now_sec() - t0;
    std::free(buf);
    return {name, qd, bsize, bytes / dt / 1e9, ops / dt, dt * 1e3 / ((double)ops / qd)};
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ssdbench <file> [--seconds S] [--json out]\n"); return 1; }
    std::string path = argv[1];
    double secs = 2.0;
    std::string json;
    for (int i = 2; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--seconds")) secs = std::atof(argv[i + 1]);
        if (!std::strcmp(argv[i], "--json")) json = argv[i + 1];
    }
    struct stat st;
    QE_CHECK(stat(path.c_str(), &st) == 0, "stat %s", path.c_str());
    uint64_t fsz = (uint64_t)st.st_size;
    std::vector<Res> all;
    auto pr = [&](const Res& r) {
        std::printf("%-26s size %8llu KiB  qd %2d : %7.2f GB/s  %9.0f IOPS  %7.3f ms/batch\n", r.name.c_str(),
                    (unsigned long long)(r.size >> 10), r.qd, r.gbs, r.iops, r.ms_per_op);
        std::fflush(stdout);
        all.push_back(r);
    };
    QE_CHECK(fsz >= (64ull << 20), "file too small for the SSD benchmark (%llu bytes, need >= 64 MiB)", (unsigned long long)fsz);
    uint64_t region = fsz - (fsz % (16ull << 20));
    // 1) sequential, page cache bypassed
    for (int qd : {1, 4, 8, 16}) pr(run(path, "seq_nocache", true, true, 8ull << 20, qd, secs, 0, region, 1));
    // 2) random, page cache bypassed: expert-sized and smaller reads
    for (uint64_t sz : {64ull << 10, 256ull << 10, 1ull << 20, 4ull << 20})
        for (int qd : {1, 8, 32}) pr(run(path, "rand_nocache", true, false, sz, qd, secs, 0, region, sz + (uint64_t)qd));
    // 3) page cache: warm a 1 GiB region, then random reads inside it
    uint64_t warm = std::min<uint64_t>(region, 1ull << 30);
    run(path, "warmup", false, true, 8ull << 20, 8, 3.0, 0, warm, 9);
    for (uint64_t sz : {256ull << 10, 1ull << 20})
        for (int qd : {1, 8}) pr(run(path, "rand_pagecache_warm", false, false, sz, qd, secs, 0, warm, 77));
    if (!json.empty()) {
        FILE* f = std::fopen(json.c_str(), "w");
        if (f) {
            std::fprintf(f, "{\"file\": \"%s\", \"file_bytes\": %llu, \"runs\": [", path.c_str(), (unsigned long long)fsz);
            for (size_t i = 0; i < all.size(); ++i)
                std::fprintf(f, "%s{\"name\": \"%s\", \"qd\": %d, \"size\": %llu, \"GBps\": %.4f, \"iops\": %.1f}",
                             i ? ", " : "", all[i].name.c_str(), all[i].qd, (unsigned long long)all[i].size, all[i].gbs,
                             all[i].iops);
            std::fprintf(f, "]}\n");
            std::fclose(f);
        }
    }
    return 0;
}
