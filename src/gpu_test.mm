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
#include <cstring>
#include <functional>
#include <random>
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


// Round 10 decode GEMV variants on the shapes that took most decode time in round 9: Q6_K output
// head and delta-net output, Q8_0 gated-residual and shared-expert matrices, F32 routers.
// The matrix is reused across reps (dense weights, as in decode); bandwidth is per dispatch.
static int bench_decode_variants(MetalCtx& m, std::mt19937& rng, std::string* js) {
    struct Case { uint32_t type; const char* what; uint32_t rows, cols; std::vector<KVariant> vs; };
    const std::vector<KVariant> q6 = {{"gemv_q6_k", 4, 0}, {"gemv_q6_k_fast_r2", 2, 0}, {"gemv_q6_k_fast_r4", 4, 0}, {"gemv1_q6_k", 1, 0}};
    const std::vector<KVariant> q8 = {{"gemv_q8_0", 4, 0}, {"gemv1_q8_0", 1, 0}};
    const std::vector<KVariant> f32 = {{"gemv_f32", 4, 0}, {"gemv1_f32", 1, 0}};
    const std::vector<Case> cases = {
        {T_Q6_K, "output head slice 65536x2048", 65536, 2048, q6}, {T_Q6_K, "ssm_out 2048x4096", 2048, 4096, q6},
        {T_Q8_0, "gr down_inject 260x8192", 260, 8192, q8}, {T_Q8_0, "gr up 8192x256", 8192, 256, q8},
        {T_Q8_0, "shared expert 512x2048", 512, 2048, q8}, {T_F32, "router 256x2048", 256, 2048, f32}};
    int fails = 0;
    std::printf("\n== decode GEMV variants (round 10) ==\n");
    *js += ", \"decode_variants\": [";
    bool first = true;
    for (const Case& c : cases) {
        const uint64_t rb = qrow_bytes(c.type, c.cols), eb = rb * c.rows;
        id<MTLBuffer> w = m.buffer(eb);
        uint8_t* wp = (uint8_t*)w.contents;
        for (uint32_t r = 0; r < c.rows; ++r) {
            if (r < 64) fill_random_row(c.type, wp + rb * r, rb, rng);
            else std::memcpy(wp + rb * r, wp + rb * (r % 64), rb);
        }
        id<MTLBuffer> x = m.buffer(4ull * c.cols), y = m.buffer(4ull * c.rows);
        float* xp = (float*)x.contents;
        for (uint32_t i = 0; i < c.cols; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
        std::vector<float> ref(c.rows);
        for (uint32_t r = 0; r < std::min<uint32_t>(c.rows, 64); ++r) ref[r] = dot_row_ref(c.type, wp + rb * r, xp, c.cols);
        for (const KVariant& v : c.vs) {
            if (!m.pipe(v.name)) { std::printf("skip %s (no kernel)\n", v.name); continue; }
            run_gemv_k(m, v.name, v.NR, v.tg_mem, c.type, w, {0}, 1, x, y, c.rows, c.cols, 0, 1);
            const uint32_t nchk = std::min<uint32_t>(c.rows, 64);
            double e = max_rel_err((float*)y.contents, ref.data(), nchk);
            bool ok = e < 1e-4;
            fails += ok ? 0 : 1;
            double sec = run_gemv_k(m, v.name, v.NR, v.tg_mem, c.type, w, {0}, 1, x, y, c.rows, c.cols, 0, 50);
            double gbs = (double)eb / sec / 1e9;
            std::printf("%s %-30s %-20s %8.1f us  %6.1f GB/s  rel err %.1e\n", ok ? "ok  " : "FAIL", c.what, v.name, sec * 1e6, gbs, e);
            char b[320];
            std::snprintf(b, sizeof b, "%s{\"shape\": \"%s\", \"kernel\": \"%s\", \"ok\": %s, \"us\": %.2f, \"GBps\": %.2f}",
                          first ? "" : ", ", c.what, v.name, ok ? "true" : "false", sec * 1e6, gbs);
            *js += b;
            first = false;
        }
    }
    *js += "]";
    return fails;
}

// ---- decode-layer kernels on real Metal: correctness vs CPU reference, plus timing at 15k context ----
struct NormArgsH { uint32_t n, nrows; float eps, add; uint32_t has_w, stride; };
struct AttnArgsH { uint32_t nh, nkv, hd, hdv, T, chunk; float scale; uint32_t q_stride; };
struct CombArgsH { uint32_t nh, hdv, nch, has_gate, gate_stride; };
struct KvArgsH { uint32_t nkv, hd, hdv, pos; };
struct SeqArgsH { uint32_t nt, x_stride, y_stride, pos0; };
struct FlashArgsH { uint32_t mode, nsg; };
struct CombSeqH { uint32_t nt, T0, chunk, nchs, gate_tok_stride, out_tok_stride; };
struct DnArgsH { uint32_t nk, dk, nv, dv, kconv, layout, ba_grouped, vhead_interleave, a_is_log, has_conv_bias; };
struct TopkArgsH { uint32_t n, k, mode; };

// Encodes `reps` dispatches of one kernel; returns GPU seconds per dispatch.
static double run_k(MetalCtx& m, const char* name, const std::function<void(id<MTLComputeCommandEncoder>)>& bind,
                    MTLSize grid, MTLSize tg, bool by_threads, uint32_t tg_mem, int reps) {
    id<MTLComputePipelineState> p = m.pipe(name);
    QE_CHECK(p != nil, "no kernel %s", name);
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    bind(e);
    if (tg_mem) [e setThreadgroupMemoryLength:(tg_mem + 15) / 16 * 16 atIndex:0];
    for (int r = 0; r < reps; ++r) {
        if (by_threads) [e dispatchThreads:grid threadsPerThreadgroup:tg];
        else [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    QE_CHECK(cb.status == MTLCommandBufferStatusCompleted, "%s failed: %s", name,
             cb.error ? cb.error.localizedDescription.UTF8String : "?");
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

static void q8_row_ref(const float* x, int n, int8_t* q, float* s) {
    float mx = 0;
    for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
    *s = mx / 127.0f;
    float inv = *s > 0 ? 1.0f / *s : 0.0f;
    for (int i = 0; i < n; ++i) q[i] = (int8_t)std::lrint(x[i] * inv);
}

// Attention: real dims (16 q heads, 2 kv heads, head dim 256, gated). Checks T=300 against the CPU,
// then times both passes at T=15000 for several chunk sizes. Returns failures.
static int test_decode_attention(MetalCtx& m, std::mt19937& rng, std::string* js) {
    const uint32_t nh = 16, nkv = 2, hd = 256, hdv = 256, G = nh / nkv;
    auto rf = [&](float s) { return std::uniform_real_distribution<float>(-s, s)(rng); };
    int fails = 0;
    *js += ", \"attention\": [";
    bool first = true;
    for (uint32_t T : {300u, 15000u, 65536u}) {
        id<MTLBuffer> kc = m.buffer((size_t)T * nkv * hd), vc = m.buffer((size_t)T * nkv * hdv);
        id<MTLBuffer> ks = m.buffer(4ull * T * nkv), vs = m.buffer(4ull * T * nkv);
        id<MTLBuffer> kin = m.buffer(4ull * nkv * hd), vin = m.buffer(4ull * nkv * hdv);
        std::vector<int8_t> rk((size_t)T * nkv * hd), rv((size_t)T * nkv * hdv);
        std::vector<float> rks(T * nkv), rvs(T * nkv);
        const uint32_t store_check = std::min<uint32_t>(T, 64);  // the GPU store kernel writes the first rows
        for (uint32_t t = 0; t < T; ++t) {
            float* kp = (float*)kin.contents; float* vp = (float*)vin.contents;
            for (uint32_t i = 0; i < nkv * hd; ++i) kp[i] = rf(2.0f);
            for (uint32_t i = 0; i < nkv * hdv; ++i) vp[i] = rf(2.0f);
            for (uint32_t h = 0; h < nkv; ++h) {
                q8_row_ref(kp + h * hd, hd, &rk[((size_t)t * nkv + h) * hd], &rks[t * nkv + h]);
                q8_row_ref(vp + h * hdv, hdv, &rv[((size_t)t * nkv + h) * hdv], &rvs[t * nkv + h]);
            }
            if (t < store_check) {
                KvArgsH ka{nkv, hd, hdv, t};
                run_k(m, "kv_store_q8", [&](id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:kin offset:0 atIndex:0]; [e setBuffer:vin offset:0 atIndex:1];
                    [e setBuffer:kc offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                    [e setBuffer:ks offset:0 atIndex:4]; [e setBuffer:vs offset:0 atIndex:5];
                    [e setBytes:&ka length:sizeof ka atIndex:6];
                }, MTLSizeMake(nkv, 2, 1), MTLSizeMake(32, 1, 1), false, 0, 1);
            }
        }
        bool same = !std::memcmp(kc.contents, rk.data(), (size_t)store_check * nkv * hd) &&
                    !std::memcmp(vc.contents, rv.data(), (size_t)store_check * nkv * hdv) &&
                    !std::memcmp(ks.contents, rks.data(), 4ull * store_check * nkv) &&
                    !std::memcmp(vs.contents, rvs.data(), 4ull * store_check * nkv);
        if (T == 300) {
            std::printf("%s kv_store_q8 bit-identical to the CPU quantizer (%u tokens)\n", same ? "ok  " : "FAIL", store_check);
            if (!same) {  // say how far off: differing int8 codes and the largest scale difference
                size_t nk = (size_t)store_check * nkv * hd, nv = (size_t)store_check * nkv * hdv, bad = 0;
                int worst = 0;
                const int8_t *gk = (const int8_t*)kc.contents, *gv = (const int8_t*)vc.contents;
                for (size_t i = 0; i < nk; ++i) if (gk[i] != rk[i]) { ++bad; worst = std::max(worst, std::abs(gk[i] - rk[i])); }
                for (size_t i = 0; i < nv; ++i) if (gv[i] != rv[i]) { ++bad; worst = std::max(worst, std::abs(gv[i] - rv[i])); }
                double sd = 0;
                const float *gks = (const float*)ks.contents, *gvs = (const float*)vs.contents;
                for (size_t i = 0; i < (size_t)store_check * nkv; ++i)
                    sd = std::max(sd, (double)std::max(std::fabs(gks[i] - rks[i]), std::fabs(gvs[i] - rvs[i])));
                std::printf("     %zu of %zu codes differ (largest by %d), largest scale difference %.3g\n", bad, nk + nv, worst, sd);
            }
            fails += !same;
        }
        // fill the rest of the cache from the reference
        std::memcpy(kc.contents, rk.data(), rk.size()); std::memcpy(vc.contents, rv.data(), rv.size());
        std::memcpy(ks.contents, rks.data(), rks.size() * 4); std::memcpy(vs.contents, rvs.data(), rvs.size() * 4);
        id<MTLBuffer> q = m.buffer(4ull * nh * 2 * hd), out = m.buffer(4ull * nh * hdv);
        float* qp = (float*)q.contents;
        for (uint32_t i = 0; i < nh * 2 * hd; ++i) qp[i] = rf(1.0f);
        const float scale = 1.0f / std::sqrt((float)hd);
        std::vector<float> ref(nh * hdv);
        for (uint32_t h = 0; h < nh; ++h) {
            uint32_t kh = h / G;
            std::vector<double> sc(T);
            double mx = -1e300, L = 0;
            for (uint32_t t = 0; t < T; ++t) {
                double s = 0;
                const int8_t* kr = &rk[((size_t)t * nkv + kh) * hd];
                for (uint32_t d = 0; d < hd; ++d) s += (double)qp[h * 2 * hd + d] * kr[d];
                sc[t] = s * rks[t * nkv + kh] * scale;
                mx = std::max(mx, sc[t]);
            }
            for (auto& s : sc) { s = std::exp(s - mx); L += s; }
            std::vector<double> o(hdv, 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                const int8_t* vr = &rv[((size_t)t * nkv + kh) * hdv];
                double w = sc[t] * rvs[t * nkv + kh];
                for (uint32_t d = 0; d < hdv; ++d) o[d] += w * vr[d];
            }
            for (uint32_t d = 0; d < hdv; ++d) {
                double g = qp[h * 2 * hd + hd + d];
                ref[h * hdv + d] = (float)(o[d] / L / (1 + std::exp(-g)));
            }
        }
        // long-context decode kernels as the engine runs them: about 256 chunks per kv head (round 19
        // attn_dec, round 22 attn_dec2 with staged keys, round 24 attn_dec3/4 with heads split), and
        // the head-split kernels again with about 1024 chunks per kv head
        std::vector<float> k1out;
        for (uint32_t splits : {256u, 1024u}) {
            k1out.clear();
            const uint32_t want = (T + splits - 1) / splits, chunk = std::max(32u, (want + 31) / 32 * 32), nch = (T + chunk - 1) / chunk;
            id<MTLBuffer> po = m.buffer(4ull * nh * nch * hdv), pml = m.buffer(8ull * nh * nch);
            AttnArgsH aa{nh, nkv, hd, hdv, T, chunk, scale, 2 * hd};
            SeqArgsH sa{1, 0, nch, 0};
            CombArgsH ca{nh, hdv, nch, 1, 2 * hd};
            auto bind1 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:po offset:0 atIndex:5];
                [e setBuffer:pml offset:0 atIndex:6]; [e setBytes:&aa length:sizeof aa atIndex:7];
                [e setBytes:&sa length:sizeof sa atIndex:8];
            };
            auto bind2 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:po offset:0 atIndex:0]; [e setBuffer:pml offset:0 atIndex:1];
                [e setBuffer:q offset:4 * hd atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
                [e setBytes:&ca length:sizeof ca atIndex:4];
            };
            // round 26: tensor-op kernels attd16_256 (16 rows, 4 simdgroups), attd8_256 (8 rows, 4),
            // attd16s8_256 (16 rows, 8), each from its own library; half inputs, so a looser tolerance
            for (const char* kn : {"attn_dec_256", "attn_decv_256", "attn_dec2_256", "attn_dec3_256", "attn_dec4_256", "attn_dec11_256", "attn_dec12_256", "attn_dec13_256", "attd16_256", "attd8_256", "attd16s8_256", "attd16s8p_256", "attd16p_256"}) {
                const std::string ks_(kn);
                const bool td = ks_.compare(0, 4, "attd") == 0;
                if (splits != 256 && (kn[8] == '2' || td)) continue;
                id<MTLComputePipelineState> pp = m.pipe(kn);
                const bool staged = !td && kn[8] == '2';
                const uint32_t dqb = ks_ == "attd8_256" ? 8 : 16, nthr = (ks_ == "attd16s8_256" || ks_ == "attd16s8p_256") ? 256 : 128;
                const uint32_t cpt = td ? 1 : (kn[8] == '3' || ks_ == "attn_dec12_256") ? 1 : (kn[8] == '4' || ks_ == "attn_dec11_256" || ks_ == "attn_dec13_256") ? 2 : 4;
                const uint32_t tgm = td ? (dqb * 716 + 16384 + 15) / 16 * 16 : 8 * hd * 4 + (staged ? 4 * 32 * 33 * 4 : 0);
                if (pp == nil || pp.maxTotalThreadsPerThreadgroup < nthr) {
                    std::printf("skip %s%s%s\n", kn, td ? ": " : "", td ? (m.dec_err.empty() ? "max threads too low" : m.dec_err.substr(0, 400).c_str()) : "");
                    continue;
                }
                std::memset(out.contents, 0, out.length);
                const MTLSize grid = MTLSizeMake(nkv, (nch + cpt - 1) / cpt, 1), tgs = MTLSizeMake(nthr, 1, 1);
                run_k(m, kn, bind1, grid, tgs, false, tgm, 1);
                run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, 1);
                const double e = max_rel_err((float*)out.contents, ref.data(), ref.size());
                const bool ok = e < (td ? 2e-2 : 1e-4);
                fails += !ok;
                // round 34: exact comparison with kernel 1's output (bitwise), so a kernel meant to keep
                // kernel 1's arithmetic shows whether the Metal compiler kept it
                const float* ov = (const float*)out.contents;
                if (ks_ == "attn_dec_256") k1out.assign(ov, ov + ref.size());
                std::string bits;
                if (ks_ != "attn_dec_256" && k1out.size() == ref.size()) {
                    size_t nd = 0; double md = 0;
                    for (size_t i = 0; i < ref.size(); ++i)
                        if (std::memcmp(&ov[i], &k1out[i], 4) != 0) { ++nd; md = std::max(md, (double)std::fabs(ov[i] - k1out[i])); }
                    char bb[96];
                    std::snprintf(bb, sizeof bb, "  vs kernel 1: %s", nd == 0 ? "bit-identical" : "");
                    bits = bb;
                    if (nd) { std::snprintf(bb, sizeof bb, "%zu of %zu values differ (max %.2e)", nd, ref.size(), md); bits += bb; }
                }
                const int reps = T > 1000 ? 20 : 5;
                const double s1 = run_k(m, kn, bind1, grid, tgs, false, tgm, reps);
                const double s2 = run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, reps);
                const double gbs = ((double)T * nkv * (hd + hdv + 8)) / s1 / 1e9;
                std::printf("%s %s T=%-5u chunk %-4u rel err %.2e  pass1 %.3f ms (%5.1f GB/s of KV)  pass2 %.3f ms; x10 layers %.1f ms%s\n",
                            ok ? "ok  " : "FAIL", kn, T, chunk, e, s1 * 1e3, gbs, s2 * 1e3, 10 * (s1 + s2) * 1e3, bits.c_str());
                char b[256];
                std::snprintf(b, sizeof b, "%s{\"kernel\": \"%s\", \"T\": %u, \"chunk\": %u, \"ok\": %s, \"pass1_ms\": %.4f, \"pass2_ms\": %.4f, \"kv_GBps\": %.2f}",
                              first ? "" : ", ", kn, T, chunk, ok ? "true" : "false", s1 * 1e3, s2 * 1e3, gbs);
                *js += b;
                first = false;
            }
        }
        if (T > 20000) continue;  // 64k: only the long-context decode kernels
        for (uint32_t chunk : {32u, 64u, 128u, 256u}) {
            const uint32_t nch = (T + chunk - 1) / chunk;
            id<MTLBuffer> po = m.buffer(4ull * nh * nch * hdv), pml = m.buffer(8ull * nh * nch);
            AttnArgsH aa{nh, nkv, hd, hdv, T, chunk, scale, 2 * hd};
            CombArgsH ca{nh, hdv, nch, 1, 2 * hd};
            auto bind1 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:po offset:0 atIndex:5];
                [e setBuffer:pml offset:0 atIndex:6]; [e setBytes:&aa length:sizeof aa atIndex:7];
            };
            auto bind2 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:po offset:0 atIndex:0]; [e setBuffer:pml offset:0 atIndex:1];
                [e setBuffer:q offset:4 * hd atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
                [e setBytes:&ca length:sizeof ca atIndex:4];
            };
            const uint32_t tgm = 4 * (G * hd + G * chunk);
            run_k(m, "attn_decode_partial", bind1, MTLSizeMake(nkv, nch, 1), MTLSizeMake(32, 1, 1), false, tgm, 1);
            run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, 1);
            double e = max_rel_err((float*)out.contents, ref.data(), ref.size());
            bool ok = e < 1e-4;
            fails += !ok;
            const int reps = T > 1000 ? 20 : 5;
            double s1 = run_k(m, "attn_decode_partial", bind1, MTLSizeMake(nkv, nch, 1), MTLSizeMake(32, 1, 1), false, tgm, reps);
            double s2 = run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, reps);
            double gbs = ((double)T * nkv * (hd + hdv + 8)) / s1 / 1e9;
            std::printf("%s attention T=%-5u chunk %-3u rel err %.2e  pass1 %.3f ms (%5.1f GB/s of KV)  pass2 %.3f ms\n",
                        ok ? "ok  " : "FAIL", T, chunk, e, s1 * 1e3, gbs, s2 * 1e3);
            char b[256];
            std::snprintf(b, sizeof b, "%s{\"T\": %u, \"chunk\": %u, \"ok\": %s, \"pass1_ms\": %.4f, \"pass2_ms\": %.4f, \"kv_GBps\": %.2f}",
                          first ? "" : ", ", T, chunk, ok ? "true" : "false", s1 * 1e3, s2 * 1e3, gbs);
            *js += b;
            first = false;
        }
        // round 10 register-resident kernel: decode mode (4 chunks per threadgroup), then prompt mode
        // (nt query tokens at the end of the cache, 4 tokens per threadgroup) timed per query token
        for (uint32_t chunk : {64u, 128u, 256u}) {
            const uint32_t nch = (T + chunk - 1) / chunk, nsg = 4;
            id<MTLBuffer> po = m.buffer(4ull * nh * nch * hdv), pml = m.buffer(8ull * nh * nch);
            AttnArgsH aa{nh, nkv, hd, hdv, T, chunk, scale, 2 * hd};
            SeqArgsH sa{1, 0, nch, 0};
            FlashArgsH fa{0, nsg};
            CombArgsH ca{nh, hdv, nch, 1, 2 * hd};
            auto bind1 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:q offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:po offset:0 atIndex:5];
                [e setBuffer:pml offset:0 atIndex:6]; [e setBytes:&aa length:sizeof aa atIndex:7];
                [e setBytes:&sa length:sizeof sa atIndex:8]; [e setBytes:&fa length:sizeof fa atIndex:9];
            };
            auto bind2 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:po offset:0 atIndex:0]; [e setBuffer:pml offset:0 atIndex:1];
                [e setBuffer:q offset:4 * hd atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
                [e setBytes:&ca length:sizeof ca atIndex:4];
            };
            const MTLSize grid = MTLSizeMake(nkv, (nch + nsg - 1) / nsg, 1), tgs = MTLSizeMake(32 * nsg, 1, 1);
            run_k(m, "attn_flash", bind1, grid, tgs, false, 0, 1);
            run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, 1);
            double e = max_rel_err((float*)out.contents, ref.data(), ref.size());
            bool ok = e < 1e-4;
            fails += !ok;
            const int reps = T > 1000 ? 20 : 5;
            double s1 = run_k(m, "attn_flash", bind1, grid, tgs, false, 0, reps);
            double s2 = run_k(m, "attn_combine", bind2, MTLSizeMake(hdv, nh, 1), MTLSizeMake(64, 1, 1), true, 0, reps);
            double gbs = ((double)T * nkv * (hd + hdv + 8)) / s1 / 1e9;
            std::printf("%s flash attention T=%-5u chunk %-3u rel err %.2e  pass1 %.3f ms (%5.1f GB/s of KV)  pass2 %.3f ms\n",
                        ok ? "ok  " : "FAIL", T, chunk, e, s1 * 1e3, gbs, s2 * 1e3);
            char b[256];
            std::snprintf(b, sizeof b, ", {\"kernel\": \"attn_flash\", \"T\": %u, \"chunk\": %u, \"ok\": %s, \"pass1_ms\": %.4f, \"pass2_ms\": %.4f, \"kv_GBps\": %.2f}",
                          T, chunk, ok ? "true" : "false", s1 * 1e3, s2 * 1e3, gbs);
            *js += b;
        }
        {
            // prompt mode: the last nt tokens of a T-token prompt; reference for the last one only
            const uint32_t nt = T > 1000 ? 256 : 64, T0 = T - nt + 1, ch = 2048, nchs = (T + ch - 1) / ch, nsg = 4, qrow = nh * 2 * hd;
            id<MTLBuffer> qs = m.buffer(4ull * nt * qrow), o3 = m.buffer(4ull * nt * nh * hdv);
            float* qsp = (float*)qs.contents;
            for (uint32_t t = 0; t < nt; ++t) std::memcpy(qsp + (size_t)t * qrow, qp, 4ull * qrow);  // every token asks the same
            id<MTLBuffer> po = m.buffer(4ull * nt * nh * nchs * hdv), pml = m.buffer(8ull * nt * nh * nchs);
            AttnArgsH aa{nh, nkv, hd, hdv, T0, ch, scale, 2 * hd};
            SeqArgsH sa{nt, qrow, nchs, 0};
            FlashArgsH fa{1, nsg};
            CombArgsH ca{nh, hdv, 0, 1, 2 * hd};
            CombSeqH cs{nt, T0, ch, nchs, qrow, nh * hdv};
            auto bind1 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:qs offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:po offset:0 atIndex:5];
                [e setBuffer:pml offset:0 atIndex:6]; [e setBytes:&aa length:sizeof aa atIndex:7];
                [e setBytes:&sa length:sizeof sa atIndex:8]; [e setBytes:&fa length:sizeof fa atIndex:9];
            };
            auto bind2 = [&](id<MTLComputeCommandEncoder> e) {
                [e setBuffer:po offset:0 atIndex:0]; [e setBuffer:pml offset:0 atIndex:1];
                [e setBuffer:qs offset:4 * hd atIndex:2]; [e setBuffer:o3 offset:0 atIndex:3];
                [e setBytes:&ca length:sizeof ca atIndex:4]; [e setBytes:&cs length:sizeof cs atIndex:5];
            };
            const MTLSize grid = MTLSizeMake(nkv, nchs, (nt + nsg - 1) / nsg), tgs = MTLSizeMake(32 * nsg, 1, 1);
            double s1 = run_k(m, "attn_flash", bind1, grid, tgs, false, 0, 1);
            double s2 = run_k(m, "attn_seq_combine", bind2, MTLSizeMake(hdv, nh, nt), MTLSizeMake(64, 1, 1), true, 0, 1);
            // the last token sees all T keys: same as the decode reference
            double e = max_rel_err((float*)o3.contents + (size_t)(nt - 1) * nh * hdv, ref.data(), ref.size());
            bool ok = e < 1e-4;
            fails += !ok;
            std::printf("%s flash attention, prompt mode: %u query tokens ending at T=%-5u rel err %.2e  %.2f ms (%.1f us per token per layer)\n",
                        ok ? "ok  " : "FAIL", nt, T, e, (s1 + s2) * 1e3, (s1 + s2) * 1e6 / nt);
            char b[256];
            std::snprintf(b, sizeof b, ", {\"kernel\": \"attn_flash_prompt\", \"T\": %u, \"nt\": %u, \"ok\": %s, \"ms\": %.4f}",
                          T, nt, ok ? "true" : "false", (s1 + s2) * 1e3);
            *js += b;
            // matrix-unit kernel on the same inputs, 4 and 8 query tokens per threadgroup
            for (uint32_t mn : {8u, 4u}) {
                const std::string kn = "attn_mma" + std::to_string(mn) + "_256";
                id<MTLComputePipelineState> pp = m.pipe(kn.c_str());
                if (pp == nil || pp.maxTotalThreadsPerThreadgroup < 32 * mn) {
                    std::printf("skip %s (max threads %u)\n", kn.c_str(), pp == nil ? 0u : (unsigned)pp.maxTotalThreadsPerThreadgroup);
                    continue;
                }
                std::memset(o3.contents, 0, o3.length);
                auto bindm = [&](id<MTLComputeCommandEncoder> e) {
                    [e setBuffer:qs offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                    [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                    [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:po offset:0 atIndex:5];
                    [e setBuffer:pml offset:0 atIndex:6]; [e setBytes:&aa length:sizeof aa atIndex:7];
                    [e setBytes:&sa length:sizeof sa atIndex:8];
                };
                const uint32_t tgm = (16 * 256 + mn * 320) * 4;
                const MTLSize gm = MTLSizeMake(nkv, nchs, (nt + mn - 1) / mn), tm = MTLSizeMake(32 * mn, 1, 1);
                run_k(m, kn.c_str(), bindm, gm, tm, false, tgm, 1);
                run_k(m, "attn_seq_combine", bind2, MTLSizeMake(hdv, nh, nt), MTLSizeMake(64, 1, 1), true, 0, 1);
                double em = max_rel_err((float*)o3.contents + (size_t)(nt - 1) * nh * hdv, ref.data(), ref.size());
                double m1 = run_k(m, kn.c_str(), bindm, gm, tm, false, tgm, 3);
                bool okm = em < 1e-4;
                fails += !okm;
                std::printf("%s %s, prompt mode: %u query tokens ending at T=%-5u rel err %.2e  %.2f ms pass 1 (flash %.2f ms, %.1fx)\n",
                            okm ? "ok  " : "FAIL", kn.c_str(), nt, T, em, m1 * 1e3, s1 * 1e3, s1 / std::max(m1, 1e-9));
                std::snprintf(b, sizeof b, ", {\"kernel\": \"%s\", \"T\": %u, \"nt\": %u, \"ok\": %s, \"pass1_ms\": %.4f, \"flash_pass1_ms\": %.4f}",
                              kn.c_str(), T, nt, okm ? "true" : "false", m1 * 1e3, s1 * 1e3);
                *js += b;
            }
            // round 20: tensor-op kernel (attm_256, 8 tokens per threadgroup of 8 simdgroups) with the
            // chunk above and with one chunk for all keys; checks the first and the last token
            {
                auto refk = [&](uint32_t nk) {  // reference output for the shared query over the first nk keys
                    std::vector<float> r(nh * hdv);
                    for (uint32_t h = 0; h < nh; ++h) {
                        const uint32_t kh = h / G;
                        std::vector<double> sc(nk);
                        double mx = -1e300, L = 0;
                        for (uint32_t t = 0; t < nk; ++t) {
                            double sum = 0;
                            const int8_t* kr = &rk[((size_t)t * nkv + kh) * hd];
                            for (uint32_t d = 0; d < hd; ++d) sum += (double)qp[h * 2 * hd + d] * kr[d];
                            sc[t] = sum * rks[t * nkv + kh] * scale;
                            mx = std::max(mx, sc[t]);
                        }
                        for (auto& v : sc) { v = std::exp(v - mx); L += v; }
                        std::vector<double> o(hdv, 0.0);
                        for (uint32_t t = 0; t < nk; ++t) {
                            const int8_t* vr = &rv[((size_t)t * nkv + kh) * hdv];
                            const double w = sc[t] * rvs[t * nkv + kh];
                            for (uint32_t d = 0; d < hdv; ++d) o[d] += w * vr[d];
                        }
                        for (uint32_t d = 0; d < hdv; ++d) {
                            const double g = qp[h * 2 * hd + hd + d];
                            r[h * hdv + d] = (float)(o[d] / L / (1 + std::exp(-g)));
                        }
                    }
                    return r;
                };
                const std::vector<float> ref0 = refk(T0);
                for (const char* an : {"attm_256", "attm2_256", "attm3_256"}) {
                    const std::string ans(an);
                    const std::string& aerr = ans == "attm3_256" ? m.att3_err : ans == "attm2_256" ? m.att2_err : m.att_err;
                    const char* qk = ans == "attm3_256" ? "attm3_qh" : "attm_qh";
                    id<MTLComputePipelineState> pa = m.pipe(an);
                    if (pa == nil || pa.maxTotalThreadsPerThreadgroup < 256 || m.pipe(qk) == nil) {
                        std::printf("skip %s (tensor-op attention: %s)\n", an, pa == nil ? (aerr.empty() ? "not compiled" : aerr.substr(0, 300).c_str()) : m.pipe(qk) == nil ? "no query prep kernel" : "max threads below 256");
                    } else {
                        id<MTLBuffer> qh = m.buffer(2ull * (nt + 8) * nkv * 8 * hd);
                        for (uint32_t chx : {ch, T}) {
                            const uint32_t ncx = (T + chx - 1) / chx;
                            id<MTLBuffer> pox = m.buffer(4ull * nt * nh * ncx * hdv), pmlx = m.buffer(8ull * nt * nh * ncx);
                            AttnArgsH ax{nh, nkv, hd, hdv, T0, chx, scale, 2 * hd};
                            SeqArgsH sx{nt, qrow, ncx, 0};
                            CombSeqH csx{nt, T0, chx, ncx, qrow, nh * hdv};
                            std::memset(o3.contents, 0, o3.length);
                            auto bq = [&](id<MTLComputeCommandEncoder> e) {
                                [e setBuffer:qs offset:0 atIndex:0]; [e setBuffer:qh offset:0 atIndex:1];
                                [e setBytes:&ax length:sizeof ax atIndex:2]; [e setBytes:&sx length:sizeof sx atIndex:3];
                            };
                            auto ba = [&](id<MTLComputeCommandEncoder> e) {
                                [e setBuffer:qh offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:pox offset:0 atIndex:5];
                                [e setBuffer:pmlx offset:0 atIndex:6]; [e setBytes:&ax length:sizeof ax atIndex:7];
                                [e setBytes:&sx length:sizeof sx atIndex:8];
                            };
                            auto bc = [&](id<MTLComputeCommandEncoder> e) {
                                [e setBuffer:pox offset:0 atIndex:0]; [e setBuffer:pmlx offset:0 atIndex:1];
                                [e setBuffer:qs offset:4 * hd atIndex:2]; [e setBuffer:o3 offset:0 atIndex:3];
                                [e setBytes:&ca length:sizeof ca atIndex:4]; [e setBytes:&csx length:sizeof csx atIndex:5];
                            };
                            const MTLSize ga = MTLSizeMake(nkv, ncx, (nt + 7) / 8), ta = MTLSizeMake(256, 1, 1);
                            double sq = run_k(m, qk, bq, MTLSizeMake(hd, 8 * nkv, nt), MTLSizeMake(256, 1, 1), true, 0, 1);
                            run_k(m, an, ba, ga, ta, false, 25600, 1);
                            run_k(m, "attn_seq_combine", bc, MTLSizeMake(hdv, nh, nt), MTLSizeMake(64, 1, 1), true, 0, 1);
                            const double eL = max_rel_err((float*)o3.contents + (size_t)(nt - 1) * nh * hdv, ref.data(), ref.size());
                            const double e0 = max_rel_err((float*)o3.contents, ref0.data(), ref0.size());
                            const double ta1 = run_k(m, an, ba, ga, ta, false, 25600, 3);
                            // matrix-unit kernel with the same chunk, for the time
                            const uint32_t tgm = (16 * 256 + 8 * 320) * 4;
                            auto bm = [&](id<MTLComputeCommandEncoder> e) {
                                [e setBuffer:qs offset:0 atIndex:0]; [e setBuffer:kc offset:0 atIndex:1];
                                [e setBuffer:ks offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
                                [e setBuffer:vs offset:0 atIndex:4]; [e setBuffer:pox offset:0 atIndex:5];
                                [e setBuffer:pmlx offset:0 atIndex:6]; [e setBytes:&ax length:sizeof ax atIndex:7];
                                [e setBytes:&sx length:sizeof sx atIndex:8];
                            };
                            const double tm1 = m.pipe("attn_mma8_256") != nil
                                                   ? run_k(m, "attn_mma8_256", bm, MTLSizeMake(nkv, ncx, (nt + 7) / 8), MTLSizeMake(256, 1, 1), false, tgm, 3)
                                                   : 0.0;
                            const bool oka = eL < 2e-2 && e0 < 2e-2;  // half-precision inputs
                            fails += !oka;
                            std::printf("%s %s tensor-op attention, prompt: %u tokens ending at T=%-5u chunk %-5u rel err first %.2e last %.2e  "
                                        "%.2f ms pass 1 + %.2f ms q prep (attn_mma8 %.2f ms, %.1fx)\n",
                                        oka ? "ok  " : "FAIL", an, nt, T, chx, e0, eL, ta1 * 1e3, sq * 1e3, tm1 * 1e3, tm1 / std::max(ta1 + sq, 1e-9));
                            char b[320];
                            std::snprintf(b, sizeof b, ", {\"kernel\": \"%s\", \"T\": %u, \"nt\": %u, \"chunk\": %u, \"ok\": %s, \"pass1_ms\": %.4f, \"qprep_ms\": %.4f, \"mma8_pass1_ms\": %.4f}",
                                          an, T, nt, chx, oka ? "true" : "false", ta1 * 1e3, sq * 1e3, tm1 * 1e3);
                            *js += b;
                        }
                    }
                }
            }
        }
    }
    *js += "]";
    return fails;
}

// Delta-net chain at real dims (16 k heads x 128, 32 v heads x 128, conv 4), 4 steps vs the CPU
// formulas, then the time of one token's chain. Returns failures.
static int test_decode_deltanet(MetalCtx& m, std::mt19937& rng, std::string* js) {
    const uint32_t nk = 16, dk = 128, nv = 32, dv = 128, K = 4, ratio = nv / nk;
    const uint32_t qk = nk * dk, vd = nv * dv, cd = 2 * qk + vd;
    auto rf = [&](float s) { return std::uniform_real_distribution<float>(-s, s)(rng); };
    DnArgsH a{nk, dk, nv, dv, K, 0, 0, 1, 0, 1};
    id<MTLBuffer> x = m.buffer(4ull * cd), z = m.buffer(4ull * vd), st = m.buffer(4ull * (K - 1) * cd);
    id<MTLBuffer> cw = m.buffer(4ull * cd * K), cb = m.buffer(4ull * cd), y = m.buffer(4ull * cd);
    id<MTLBuffer> ba = m.buffer(8ull * nv), A = m.buffer(4ull * nv), dt = m.buffer(4ull * nv);
    id<MTLBuffer> S = m.buffer(4ull * nv * dk * dv), o = m.buffer(4ull * vd), nw = m.buffer(4ull * dv), out = m.buffer(4ull * vd);
    std::memset(st.contents, 0, st.length); std::memset(S.contents, 0, S.length);
    float *cwp = (float*)cw.contents, *cbp = (float*)cb.contents, *Ap = (float*)A.contents, *dtp = (float*)dt.contents, *nwp = (float*)nw.contents;
    for (uint32_t i = 0; i < cd * K; ++i) cwp[i] = rf(0.5f);
    for (uint32_t i = 0; i < cd; ++i) cbp[i] = rf(0.1f);
    for (uint32_t h = 0; h < nv; ++h) { Ap[h] = -std::exp(rf(0.5f)); dtp[h] = rf(0.5f); }
    for (uint32_t i = 0; i < dv; ++i) nwp[i] = 1.0f + rf(0.2f);
    std::vector<double> rst((K - 1) * cd, 0.0), rS((size_t)nv * dk * dv, 0.0);
    NormArgsH na{dv, nv, 1e-6f, 0.0f, 1, dv};
    auto chain = [&](int reps) {
        double t = 0;
        t += run_k(m, "dn_conv", [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:st offset:0 atIndex:1]; [e setBuffer:cw offset:0 atIndex:2];
            [e setBuffer:cb offset:0 atIndex:3]; [e setBuffer:y offset:0 atIndex:4]; [e setBytes:&a length:sizeof a atIndex:5];
        }, MTLSizeMake(cd, 1, 1), MTLSizeMake(64, 1, 1), true, 0, reps);
        t += run_k(m, "dn_qk_norm", [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:y offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1];
        }, MTLSizeMake(2 * nk, 1, 1), MTLSizeMake(32, 1, 1), false, 0, reps);
        t += run_k(m, "dn_step", [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:y offset:0 atIndex:0]; [e setBuffer:ba offset:0 atIndex:1]; [e setBuffer:A offset:0 atIndex:2];
            [e setBuffer:dt offset:0 atIndex:3]; [e setBuffer:S offset:0 atIndex:4]; [e setBuffer:o offset:0 atIndex:5];
            [e setBytes:&a length:sizeof a atIndex:6];
        }, MTLSizeMake(dv, nv, 1), MTLSizeMake(64, 1, 1), true, 0, reps);
        t += run_k(m, "rms_norm_gate", [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:o offset:0 atIndex:0]; [e setBuffer:nw offset:0 atIndex:1]; [e setBuffer:z offset:0 atIndex:2];
            [e setBuffer:out offset:0 atIndex:3]; [e setBytes:&na length:sizeof na atIndex:4];
        }, MTLSizeMake(nv, 1, 1), MTLSizeMake(32, 1, 1), false, 0, reps);
        return t;
    };
    double worst = 0;
    for (int step = 0; step < 4; ++step) {
        float *xp = (float*)x.contents, *zp = (float*)z.contents, *bap = (float*)ba.contents;
        for (uint32_t i = 0; i < cd; ++i) xp[i] = rf(1.0f);
        for (uint32_t i = 0; i < vd; ++i) zp[i] = rf(1.0f);
        for (uint32_t i = 0; i < 2 * nv; ++i) bap[i] = rf(1.0f);
        chain(1);
        std::vector<double> ry(cd);
        for (uint32_t c = 0; c < cd; ++c) {
            double s = cbp[c];
            for (uint32_t j = 0; j + 1 < K; ++j) s += cwp[c * K + j] * rst[j * cd + c];
            s += cwp[c * K + K - 1] * (double)xp[c];
            ry[c] = s / (1 + std::exp(-s));
            for (uint32_t j = 0; j + 2 < K; ++j) rst[j * cd + c] = rst[(j + 1) * cd + c];
            rst[(K - 2) * cd + c] = xp[c];
        }
        for (uint32_t r = 0; r < 2 * nk; ++r) {
            double s = 0;
            for (uint32_t i = 0; i < dk; ++i) s += ry[r * dk + i] * ry[r * dk + i];
            double sc = 1 / std::sqrt(s + 1e-6) * (r < nk ? 1 / std::sqrt((double)dk) : 1.0);
            for (uint32_t i = 0; i < dk; ++i) ry[r * dk + i] *= sc;
        }
        std::vector<float> ref(vd);
        for (uint32_t h = 0; h < nv; ++h) {
            uint32_t kh = h / ratio;
            double g = Ap[h] * std::log1p(std::exp((double)bap[nv + h] + dtp[h])), eg = std::exp(g);
            double beta = 1 / (1 + std::exp(-(double)bap[h]));
            std::vector<double> oh(dv);
            for (uint32_t j = 0; j < dv; ++j) {
                double kv = 0, acc = 0;
                for (uint32_t i = 0; i < dk; ++i) kv += rS[((size_t)h * dk + i) * dv + j] * eg * ry[qk + kh * dk + i];
                double delta = beta * (ry[2 * qk + h * dv + j] - kv);
                for (uint32_t i = 0; i < dk; ++i) {
                    double& s = rS[((size_t)h * dk + i) * dv + j];
                    s = s * eg + ry[qk + kh * dk + i] * delta;
                    acc += s * ry[kh * dk + i];
                }
                oh[j] = acc;
            }
            double ss = 0;
            for (double v : oh) ss += v * v;
            double sc = 1 / std::sqrt(ss / dv + 1e-6);
            for (uint32_t j = 0; j < dv; ++j) {
                double zz = zp[h * dv + j];
                ref[h * dv + j] = (float)(oh[j] * sc * nwp[j] * zz / (1 + std::exp(-zz)));
            }
        }
        worst = std::max(worst, max_rel_err((float*)out.contents, ref.data(), vd));
    }
    bool ok = worst < 1e-4;
    double ms = chain(50) * 1e3;
    std::printf("%s delta-net chain, real dims, 4 steps rel err %.2e  %.3f ms per layer (conv+norm+step+gate)\n",
                ok ? "ok  " : "FAIL", worst, ms);
    char b[160];
    std::snprintf(b, sizeof b, ", \"deltanet\": {\"ok\": %s, \"ms_per_layer\": %.4f}", ok ? "true" : "false", ms);
    *js += b;
    return !ok;
}

static int test_router_topk(MetalCtx& m, std::mt19937& rng) {
    int fails = 0;
    const uint32_t n = 256, k = 8;
    id<MTLBuffer> lg = m.buffer(4 * n), ids = m.buffer(4 * k), w = m.buffer(4 * k);
    for (uint32_t mode = 0; mode < 3; ++mode) {
        float* lp = (float*)lg.contents;
        for (uint32_t i = 0; i < n; ++i) lp[i] = std::uniform_real_distribution<float>(-3, 3)(rng);
        lp[7] = lp[11] = lp[200] = 4.0f;  // exact ties
        TopkArgsH ta{n, k, mode};
        run_k(m, "router_topk", [&](id<MTLComputeCommandEncoder> e) {
            [e setBuffer:lg offset:0 atIndex:0]; [e setBuffer:ids offset:0 atIndex:1];
            [e setBuffer:w offset:0 atIndex:2]; [e setBytes:&ta length:sizeof ta atIndex:3];
        }, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1), false, 0, 1);
        std::vector<double> p(n);
        double mx = 4.0, s = 0;
        for (uint32_t e = 0; e < n; ++e) { p[e] = mode == 2 ? 1 / (1 + std::exp(-(double)lp[e])) : std::exp(lp[e] - mx); s += p[e]; }
        if (mode != 2) for (auto& v : p) v /= s;
        std::vector<int> idx(n);
        for (uint32_t e = 0; e < n; ++e) idx[e] = (int)e;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
        double tot = 0, err = 0;
        bool ok = true;
        for (uint32_t r = 0; r < k; ++r) tot += p[idx[r]];
        for (uint32_t r = 0; r < k; ++r) {
            ok = ok && ((int*)ids.contents)[r] == idx[r];
            err = std::max(err, std::fabs(((float*)w.contents)[r] - (mode == 1 ? p[idx[r]] : p[idx[r]] / tot)));
        }
        ok = ok && err < 1e-5;
        std::printf("%s router_topk mode %u (256 experts, ties) weight err %.1e\n", ok ? "ok  " : "FAIL", mode, err);
        fails += !ok;
    }
    return fails;
}

// Prompt GEMM kernels (one dense group of ntok tokens): gemmt_ / gemmt64_ / gemmtw_ simdgroup tiles
// and the optional gemmm_ tensor-op tile. Returns GPU seconds per dispatch, or -1 if the kernel is missing.
static double run_gemm_k(MetalCtx& m, const std::string& kname, uint32_t TR, uint32_t TC, uint32_t tg_mem, uint32_t type,
                         id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t nrows, uint32_t ncols, uint32_t ntok,
                         int reps) {
    id<MTLComputePipelineState> p = m.pipe(kname);
    if (p == nil) return -1;
    GemvArgsHost a{nrows, ncols, qrow_bytes(type, ncols), 0, ncols, nrows};
    uint64_t off0 = 0;
    uint32_t grp[2] = {0, ntok};
    id<MTLBuffer> idx = m.buffer(4ull * ntok);
    for (uint32_t i = 0; i < ntok; ++i) ((uint32_t*)idx.contents)[i] = i;
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:w offset:0 atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e setBytes:&off0 length:8 atIndex:4];
    [e setBytes:grp length:8 atIndex:5];
    [e setBuffer:idx offset:0 atIndex:6];
    [e setBuffer:idx offset:0 atIndex:7];
    [e setThreadgroupMemoryLength:tg_mem atIndex:0];
    for (int r = 0; r < reps; ++r)
        [e dispatchThreadgroups:MTLSizeMake((nrows + TR - 1) / TR, (ntok + TC - 1) / TC, 1)
          threadsPerThreadgroup:MTLSizeMake(kname.compare(0, 7, "gemmm2_") == 0 ? 256 : 128, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    QE_CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed: %s",
             cb.error ? cb.error.localizedDescription.UTF8String : "?");
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

static int test_prompt_gemm(MetalCtx& m, std::mt19937& rng, std::string* js) {
    std::printf("\n== prompt GEMM tiles: simdgroup tiles vs Metal 4 tensor ops (gemmm_) ==\n");
    int fails = 0;
    *js += ", \"prompt_gemm\": [";
    bool first = true;
    struct K { const char* pre; uint32_t TR, TC, mem; };
    const K ks[] = {{"gemmt_", 32, 32, 32 * 32 * 4 * 2}, {"gemmtw_", 64, 64, 64 * 64 * 4}, {"gemmm_", 64, 64, 64 * 64 * 4},
                    {"gemmm2_", 64, 128, 64 * 128 * 4}};
    const uint32_t types[] = {T_Q8_0, T_Q6_K, T_IQ3_S, T_IQ3_XXS, T_IQ4_XS};
    for (uint32_t t : types) {
        // correctness: 200 rows x 2048 inputs x 300 tokens (neither a multiple of 64)
        const uint32_t nr = 200, nc = 2048, nt = 300;
        uint64_t rb = qrow_bytes(t, nc);
        id<MTLBuffer> w = m.buffer(rb * nr), x = m.buffer(4ull * nc * nt), y = m.buffer(4ull * nr * nt);
        uint8_t* wp = (uint8_t*)w.contents;
        for (uint32_t r = 0; r < nr; ++r) fill_random_row(t, wp + rb * r, rb, rng);
        float* xp = (float*)x.contents;
        for (uint32_t i = 0; i < nc * nt; ++i) xp[i] = (int)(rng() % 2001 - 1000) * 1e-3f;
        // CPU reference on a sample of 600 (token, row) pairs
        std::vector<std::pair<uint32_t, uint32_t>> smp;
        for (int i = 0; i < 600; ++i) smp.push_back({(uint32_t)(rng() % nt), (uint32_t)(rng() % nr)});
        std::vector<float> ref, got;
        for (auto& pr : smp) ref.push_back(dot_row_ref(t, wp + rb * pr.second, xp + (size_t)pr.first * nc, nc));
        // speed: 2048 rows x 2048 inputs x 1024 tokens (an attention-sized projection over one prompt chunk)
        const uint32_t br = 2048, bt = 1024;
        id<MTLBuffer> wb = m.buffer(rb * br), xb = m.buffer(4ull * nc * bt), yb = m.buffer(4ull * br * bt);
        uint8_t* bp = (uint8_t*)wb.contents;
        for (uint32_t r = 0; r < 64; ++r) fill_random_row(t, bp + rb * r, rb, rng);
        for (uint32_t r = 64; r < br; ++r) std::memcpy(bp + rb * r, bp + rb * (r % 64), rb);
        std::memcpy(xb.contents, xp, 4ull * nc * nt);
        for (const K& k : ks) {
            std::string kn = std::string(k.pre) + gemv_kernel_name(t).substr(5);
            std::memset(y.contents, 0, 4ull * nr * nt);
            if (run_gemm_k(m, kn, k.TR, k.TC, k.mem, t, w, x, y, nr, nc, nt, 1) < 0) {
                std::printf("skip %-9s %-8s not available%s%s\n", k.pre, qname(t), m.opt_err.empty() ? "" : ": ",
                            m.opt_err.empty() ? "" : "see the metal: line above");
                continue;
            }
            got.clear();
            for (auto& pr : smp) got.push_back(((float*)y.contents)[(size_t)pr.first * nr + pr.second]);
            double e = max_rel_err(got.data(), ref.data(), ref.size());
            const double tol = k.pre[4] == 'm' ? 1e-2 : 1e-4;  // gemmm_ and gemmm2_  // the tensor-op tile works in half precision
            bool ok = e < tol;
            fails += !ok;
            run_gemm_k(m, kn, k.TR, k.TC, k.mem, t, wb, xb, yb, br, nc, bt, 1);  // warm
            double sec = run_gemm_k(m, kn, k.TR, k.TC, k.mem, t, wb, xb, yb, br, nc, bt, 5);
            double tf = 2.0 * br * nc * bt / sec / 1e12;
            std::printf("%s %-9s %-8s rel err %.2e   %7.3f ms  %5.2f TFLOP/s (2048x2048 x 1024 tokens)\n", ok ? "ok  " : "FAIL",
                        k.pre, qname(t), e, sec * 1e3, tf);
            char b[256];
            std::snprintf(b, sizeof b, "%s{\"kernel\": \"%s\", \"ok\": %s, \"rel_err\": %.3e, \"ms\": %.4f, \"TFLOPs\": %.3f}",
                          first ? "" : ", ", kn.c_str(), ok ? "true" : "false", e, sec * 1e3, tf);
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

        fails += test_prompt_gemm(m, rng, &js);
        fails += bench_iq4xs_variants(m, rng, &js);
        fails += bench_decode_variants(m, rng, &js);

        std::printf("\n== decode-layer kernels: attention, delta-net, router ==\n");
        fails += test_router_topk(m, rng);
        fails += test_decode_deltanet(m, rng, &js);
        fails += test_decode_attention(m, rng, &js);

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
