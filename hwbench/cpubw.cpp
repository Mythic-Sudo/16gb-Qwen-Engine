// CPU-side memory bandwidth (read and copy) across thread counts. Original code.
// Usage: cpubw [--gb 2] [--json out.json]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t read_sum(const uint64_t* p, size_t n) {
    uint64_t a = 0, b = 0, c = 0, d = 0;
    for (size_t i = 0; i + 4 <= n; i += 4) { a += p[i]; b ^= p[i + 1]; c += p[i + 2]; d ^= p[i + 3]; }
    return a + b + c + d;
}

int main(int argc, char** argv) {
    double gb = 2.0;
    std::string json;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--gb")) gb = std::atof(argv[i + 1]);
        if (!std::strcmp(argv[i], "--json")) json = argv[i + 1];
    }
    size_t bytes = (size_t)(gb * (1ull << 30));
    size_t n = bytes / 8;
    uint64_t* src = (uint64_t*)std::aligned_alloc(16384, bytes);
    uint64_t* dst = (uint64_t*)std::aligned_alloc(16384, bytes);
    for (size_t i = 0; i < n; ++i) src[i] = i * 2654435761u;
    std::memset(dst, 1, bytes);
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<unsigned> counts = {1, 2, 4, 8};
    if (hw > 8) counts.push_back(hw);
    std::string js = "{\"buffer_bytes\": " + std::to_string(bytes) + ", \"read\": [";
    std::string jc = "], \"copy\": [";
    volatile uint64_t sink = 0;
    for (unsigned t : counts) {
        double best_r = 0, best_c = 0;
        for (int rep = 0; rep < 5; ++rep) {
            std::vector<std::thread> th;
            std::vector<uint64_t> part(t);
            double t0 = now();
            for (unsigned k = 0; k < t; ++k)
                th.emplace_back([&, k] { size_t a = n * k / t, b = n * (k + 1) / t; part[k] = read_sum(src + a, b - a); });
            for (auto& x : th) x.join();
            double dt = now() - t0;
            for (auto v : part) sink += v;
            best_r = std::max(best_r, bytes / dt / 1e9);
            th.clear();
            t0 = now();
            for (unsigned k = 0; k < t; ++k)
                th.emplace_back([&, k] { size_t a = n * k / t, b = n * (k + 1) / t; std::memcpy(dst + a, src + a, (b - a) * 8); });
            for (auto& x : th) x.join();
            dt = now() - t0;
            best_c = std::max(best_c, 2.0 * bytes / dt / 1e9);  // read + write traffic
        }
        std::printf("threads %2u: read %7.1f GB/s   copy (r+w) %7.1f GB/s\n", t, best_r, best_c);
        js += (t == counts[0] ? "" : ", ") + std::string("{\"threads\": ") + std::to_string(t) + ", \"GBps\": " + std::to_string(best_r) + "}";
        jc += (t == counts[0] ? "" : ", ") + std::string("{\"threads\": ") + std::to_string(t) + ", \"GBps\": " + std::to_string(best_c) + "}";
    }
    if (!json.empty()) {
        FILE* f = std::fopen(json.c_str(), "w");
        if (f) { std::fprintf(f, "%s%s]}\n", js.c_str(), jc.c_str()); std::fclose(f); }
    }
    std::free(src);
    std::free(dst);
    return (int)(sink & 0);
}
