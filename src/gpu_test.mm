// qe-gpu: Metal kernel correctness (vs CPU reference) and bandwidth per quant format, on random
// blocks and, when a model is given, on the model's own tensors. Original code.
// Usage: qe-gpu test [model.gguf] [--json out.json]
#include "gguf.h"
#include "metal_ctx.h"
#include "model_info.h"
#include "quant.h"
#include "random_blocks.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

using namespace qe;

struct GemvArgsHost {
    uint32_t nrows, ncols;
    uint64_t row_bytes, w_stride;
    uint32_t x_stride, y_stride;
};
static_assert(sizeof(GemvArgsHost) == 32, "layout must match kernels.metal");

static const uint32_t ALL_TYPES[] = {T_F32, T_F16, T_BF16, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0, T_IQ4_NL,
                                     T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S,
                                     T_IQ3_XXS, T_IQ3_S, T_IQ4_XS, T_IQ1_S, T_IQ1_M};

static double max_rel_err(const float* got, const float* ref, size_t n) {
    double scale = 0, worst = 0;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, (double)std::fabs(ref[i]));
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs((double)got[i] - ref[i]) / (scale + 1e-20));
    return worst;
}

// Encode one batched GEMV kernel `reps` times in one command buffer; returns GPU seconds per
// dispatch. offs holds nmat offsets per rep (if it holds only nmat, every rep reuses them).
static double run_gemv_k(MetalCtx& m, const std::string& kname, uint32_t NR, uint32_t tg_mem, uint32_t type,
                         id<MTLBuffer> w, const std::vector<uint64_t>& offs, uint32_t nmat, id<MTLBuffer> x,
                         id<MTLBuffer> y, uint32_t nrows, uint32_t ncols, uint32_t x_stride, int reps) {
    id<MTLComputePipelineState> p = m.pipe(kname);
    QE_CHECK(p != nil, "no kernel %s", kname.c_str());
    GemvArgsHost a{nrows, ncols, qrow_bytes(type, ncols), 0, x_stride, nrows};
    id<MTLBuffer> ob = m.buffer(offs.size() * 8);
    std::memcpy(ob.contents, offs.data(), offs.size() * 8);
    const uint32_t SG = 4;
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:w offset:0 atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e setBuffer:ob offset:0 atIndex:4];
    if (tg_mem) [e setThreadgroupMemoryLength:tg_mem atIndex:0];
    const bool per_rep = offs.size() >= (size_t)nmat * reps && reps > 1;
    for (int r = 0; r < reps; ++r) {
        if (per_rep) [e setBufferOffset:(NSUInteger)r * nmat * 8 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((nrows + NR * SG - 1) / (NR * SG), 1, nmat)
          threadsPerThreadgroup:MTLSizeMake(32 * SG, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    QE_CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed: %s",
             cb.error ? cb.error.localizedDescription.UTF8String : "?");
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

static double run_gemv(MetalCtx& m, uint32_t type, id<MTLBuffer> w, const std::vector<uint64_t>& offs, id<MTLBuffer> x,
                       id<MTLBuffer> y, uint32_t nrows, uint32_t ncols, uint32_t x_stride, int reps) {
    return run_gemv_k(m, gemv_kernel_name(type), 4, 0, type, w, offs, (uint32_t)offs.size(), x, y, nrows, ncols, x_stride, reps);
}

struct KVariant { const char* name; uint32_t NR, tg_mem; };
static const KVariant IQ4XS_VARIANTS[] = {{"gemv_iq4_xs", 4, 0}, {"gemv_iq4_xs_fast_r4", 4, 64}, {"gemv_iq4_xs_fast_r8", 8, 64}};

// IQ4_XS kernel variants on decode-shaped MoE work: 8 experts out of a 256-expert pool too big for
// the GPU caches, fresh random experts on each dispatch. Shapes: (rows x cols) per expert.
static int bench_iq4xs_variants(MetalCtx& m, std::mt19937& rng, std::string* js) {
    int fails = 0;
    struct Shape { const char* what; uint32_t rows, cols, x_stride; };
    const Shape shapes[] = {{"expert gate/up 512x2048", 512, 2048, 0}, {"expert down 2048x512", 2048, 512, 512},
                            {"expert gate+up fused 1024x2048", 1024, 2048, 0}, {"dense 4096x2048", 4096, 2048, 0}};
    std::printf("\n== IQ4_XS GEMV variants, MoE decode shapes (8 of 256 experts, cold) ==\n");
    *js += ", \"iq4xs_variants\": [";
    bool first = true;
    for (const Shape& sh : shapes) {
        const uint32_t pool = sh.rows >= 4096 ? 8 : 256, nmat = 8, reps = 64;
        uint64_t rb = qrow_bytes(T_IQ4_XS, sh.cols), eb = rb * sh.rows;
        id<MTLBuffer> w = m.buffer(eb * pool);
        uint8_t* wp = (uint8_t*)w.contents;
        for (uint64_t r = 0; r < (uint64_t)sh.rows * pool; ++r) {
            if (r < 64) fill_random_row(T_IQ4_XS, wp + rb * r, rb, rng);
            else std::memcpy(wp + rb * r, wp + rb * (r % 64), rb);
        }
        id<MTLBuffer> x = m.buffer(4ull * sh.cols * nmat), y = m.buffer(4ull * sh.rows * nmat);
        float* xp = (float*)x.contents;
        for (uint32_t i = 0; i < sh.cols * nmat; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
        std::vector<uint64_t> offs((size_t)nmat * reps);
        for (size_t i = 0; i < offs.size(); ++i) offs[i] = eb * (sh.rows >= 4096 ? (i % nmat) : (rng() % pool));
        std::vector<uint64_t> first_offs(offs.begin(), offs.begin() + nmat);
        std::vector<float> ref((size_t)sh.rows * nmat);
        for (uint32_t z = 0; z < nmat; ++z)
            for (uint32_t r = 0; r < sh.rows; ++r)
                ref[z * sh.rows + r] = dot_row_ref(T_IQ4_XS, wp + first_offs[z] + rb * r, xp + z * sh.x_stride, sh.cols);
        for (const KVariant& v : IQ4XS_VARIANTS) {
            run_gemv_k(m, v.name, v.NR, v.tg_mem, T_IQ4_XS, w, first_offs, nmat, x, y, sh.rows, sh.cols, sh.x_stride, 1);
            double e = max_rel_err((float*)y.contents, ref.data(), ref.size());
            bool ok = e < 1e-4;
            fails += ok ? 0 : 1;
            double sec = run_gemv_k(m, v.name, v.NR, v.tg_mem, T_IQ4_XS, w, offs, nmat, x, y, sh.rows, sh.cols, sh.x_stride, reps);
            double gbs = (double)eb * nmat / sec / 1e9;
            std::printf("%s %-32s %-22s %7.1f us  %6.1f GB/s  rel err %.1e\n", ok ? "ok  " : "FAIL", sh.what, v.name, sec * 1e6, gbs, e);
            char b[320];
            std::snprintf(b, sizeof b, "%s{\"shape\": \"%s\", \"kernel\": \"%s\", \"ok\": %s, \"us\": %.2f, \"GBps\": %.2f}",
                          first ? "" : ", ", sh.what, v.name, ok ? "true" : "false", sec * 1e6, gbs);
            *js += b;
            first = false;
        }
    }
    *js += "]";
    return fails;
}


int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2 || std::strcmp(argv[1], "test") != 0) {
            std::fprintf(stderr, "usage: qe-gpu test [model.gguf] [--json out.json]\n");
            return 1;
        }
        std::string model, json;
        for (int i = 2; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--json") && i + 1 < argc) { json = argv[++i]; continue; }
            model = argv[i];
        }
        MetalCtx m;
        std::string err;
        if (!m.init(&err)) { std::fprintf(stderr, "qe-gpu: %s\n", err.c_str()); return 1; }
        std::mt19937 rng(5);
        int fails = 0;
        std::string js = "{\"device\": \"" + std::string(m.dev.name.UTF8String) + "\", \"synthetic\": [";
        std::printf("== GEMV per format: random blocks, correctness vs CPU reference, bandwidth ==\n");
        bool first = true;
        for (uint32_t t : ALL_TYPES) {
            // correctness: 37 rows (not a multiple of the tile) x 2048, batch of 3 matrices with distinct inputs
            const uint32_t nr = 37, nc = 2048, nb = 3;
            uint64_t rb = qrow_bytes(t, nc);
            id<MTLBuffer> w = m.buffer(rb * nr * nb);
            uint8_t* wp = (uint8_t*)w.contents;
            for (uint32_t r = 0; r < nr * nb; ++r) fill_random_row(t, wp + rb * r, rb, rng);
            id<MTLBuffer> x = m.buffer(4ull * nc * nb), y = m.buffer(4ull * nr * nb);
            float* xp = (float*)x.contents;
            for (uint32_t i = 0; i < nc * nb; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
            std::vector<uint64_t> offs = {0, rb * nr * 2, rb * nr};  // out-of-order matrix offsets (MoE style)
            run_gemv(m, t, w, offs, x, y, nr, nc, nc, 1);
            std::vector<float> ref(nr * nb);
            for (uint32_t z = 0; z < nb; ++z)
                for (uint32_t r = 0; r < nr; ++r) ref[z * nr + r] = dot_row_ref(t, wp + offs[z] + rb * r, xp + z * nc, nc);
            double e = max_rel_err((float*)y.contents, ref.data(), ref.size());
            bool ok = e < 1e-4;
            fails += ok ? 0 : 1;
            // bandwidth: ~192 MiB matrix 2048 wide
            uint32_t big_rows = (uint32_t)std::max<uint64_t>(64, (192ull << 20) / rb);
            id<MTLBuffer> wb = m.buffer(rb * big_rows);
            uint8_t* bp = (uint8_t*)wb.contents;
            for (uint32_t r = 0; r < 64; ++r) fill_random_row(t, bp + rb * r, rb, rng);
            for (uint32_t r = 64; r < big_rows; ++r) std::memcpy(bp + rb * r, bp + rb * (r % 64), rb);
            id<MTLBuffer> yb = m.buffer(4ull * big_rows);
            run_gemv(m, t, wb, {0}, x, yb, big_rows, nc, 0, 1);  // warm
            double sec = run_gemv(m, t, wb, {0}, x, yb, big_rows, nc, 0, 5);
            double gbs = (double)rb * big_rows / sec / 1e9;
            std::printf("%s %-8s rel err %.2e   %6.1f GB/s  (%.3f ms for %s)\n", ok ? "ok  " : "FAIL", qname(t), e, gbs,
                        sec * 1e3, human_bytes((double)rb * big_rows).c_str());
            char b[256];
            std::snprintf(b, sizeof b, "%s{\"type\": \"%s\", \"ok\": %s, \"rel_err\": %.3e, \"GBps\": %.3f}", first ? "" : ", ",
                          qname(t), ok ? "true" : "false", e, gbs);
            js += b;
            first = false;
        }
        js += "]";

        // rms_norm and swiglu
        {
            const uint32_t n = 2048;
            float eps = 1e-6f;
            id<MTLBuffer> x = m.buffer(4 * n * 2), w = m.buffer(4 * n), y = m.buffer(4 * n * 2);
            float* xp = (float*)x.contents; float* wp = (float*)w.contents;
            for (uint32_t i = 0; i < 2 * n; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
            for (uint32_t i = 0; i < n; ++i) wp[i] = 0.5f + (rng() % 100) * 1e-2f;
            id<MTLCommandBuffer> cb = [m.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:m.pipe("rms_norm")];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&n length:4 atIndex:3];
            [e setBytes:&eps length:4 atIndex:4];
            [e setThreadgroupMemoryLength:32 * 4 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::vector<float> ref(2 * n);
            for (int r = 0; r < 2; ++r) {
                double ss = 0;
                for (uint32_t i = 0; i < n; ++i) ss += (double)xp[r * n + i] * xp[r * n + i];
                double sc = 1.0 / std::sqrt(ss / n + eps);
                for (uint32_t i = 0; i < n; ++i) ref[r * n + i] = (float)(xp[r * n + i] * sc * wp[i]);
            }
            double er = max_rel_err((float*)y.contents, ref.data(), ref.size());
            std::printf("%s rms_norm rel err %.2e\n", er < 1e-5 ? "ok  " : "FAIL", er);
            fails += er < 1e-5 ? 0 : 1;
        }

        fails += bench_iq4xs_variants(m, rng, &js);

        // model tensors: one tensor (or expert slice) per quant type present
        if (!model.empty()) {
            GGUFFile f;
            ModelLayout ml;
            if (!f.open(model, &err) || !ml.analyze(f, &err)) { std::fprintf(stderr, "qe-gpu: %s\n", err.c_str()); return 1; }
            std::printf("\n== GEMV on the model's own tensors ==\n");
            js += ", \"model\": [";
            std::set<std::string> seen;
            bool f1 = true;
            for (auto& t : f.tensors) {
                if (t.n_dims < 2 || !qtraits(t.type).dequant || gemv_kernel_name(t.type).empty()) continue;
                if (t.ne[0] % 32) continue;
                std::string key = std::string(qname(t.type)) + (t.n_dims == 3 ? "/3d" : "/2d") + "/" + std::to_string(t.ne[0]);
                if (seen.count(key)) continue;
                seen.insert(key);
                uint64_t rb = qrow_bytes(t.type, t.ne[0]);
                uint32_t rows = (uint32_t)std::min<int64_t>(t.ne[1], 1 << 20);  // one 2-D slice (expert 0 for 3-D)
                uint64_t bytes = rb * rows;
                id<MTLBuffer> w = m.buffer(bytes);
                std::memcpy(w.contents, f.tensor_data(t), bytes);
                id<MTLBuffer> x = m.buffer(4ull * t.ne[0]), y = m.buffer(4ull * rows);
                float* xp = (float*)x.contents;
                for (int64_t i = 0; i < t.ne[0]; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
                run_gemv(m, t.type, w, {0}, x, y, rows, (uint32_t)t.ne[0], 0, 1);
                double sec = run_gemv(m, t.type, w, {0}, x, y, rows, (uint32_t)t.ne[0], 0, 5);
                uint32_t check_rows = std::min<uint32_t>(rows, 256);
                std::vector<float> ref(check_rows);
                for (uint32_t r = 0; r < check_rows; ++r) ref[r] = dot_row_ref(t.type, (uint8_t*)w.contents + rb * r, xp, t.ne[0]);
                double e = max_rel_err((float*)y.contents, ref.data(), check_rows);
                bool ok = e < 1e-4;
                fails += ok ? 0 : 1;
                double gbs = bytes / sec / 1e9;
                std::printf("%s %-40s %-8s [%lld x %u] rel err %.2e  %6.1f GB/s  %.3f ms\n", ok ? "ok  " : "FAIL", t.name.c_str(),
                            qname(t.type), (long long)t.ne[0], rows, e, gbs, sec * 1e3);
                char b[384];
                std::snprintf(b, sizeof b, "%s{\"tensor\": \"%s\", \"type\": \"%s\", \"cols\": %lld, \"rows\": %u, \"ok\": %s, \"GBps\": %.3f, \"ms\": %.4f}",
                              f1 ? "" : ", ", t.name.c_str(), qname(t.type), (long long)t.ne[0], rows, ok ? "true" : "false", gbs, sec * 1e3);
                js += b;
                f1 = false;
            }
            js += "]";
        }
        js += ", \"failures\": " + std::to_string(fails) + "}";
        std::printf("\nqe-gpu test: %s\n", fails ? (std::to_string(fails) + " FAILURES").c_str() : "all ok");
        if (!json.empty()) {
            FILE* jf = std::fopen(json.c_str(), "w");
            if (jf) { std::fputs(js.c_str(), jf); std::fputs("\n", jf); std::fclose(jf); }
        }
        return fails ? 2 : 0;
    }
}
