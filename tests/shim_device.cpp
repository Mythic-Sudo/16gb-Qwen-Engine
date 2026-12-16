// Device implementation that runs kernels.metal on CPU threads (tests/msl_shim with
// QE_SHIM_THREADS). Slow; only for testing the GPU forward pass on machines without Metal.
// Original code.
#include "common.h"
#include "device.h"
#define QE_SHIM_THREADS 1
#include "qe_msl_shim.cpp"
#include <cstdlib>
#include <algorithm>
#include <deque>
#include <functional>
#include <map>

namespace qe {
namespace {

template <class T> T* P(const Launch& l, int i) {
    const KArg& a = l.args.at((size_t)i);
    if (a.buf) return (T*)((char*)a.buf->host + a.off);
    return (T*)a.bytes.data();
}

using Fn = std::function<void(const Launch&)>;

// runs `body(group, tid, lane, sg, gid)` for every GPU thread; gid = thread position in grid
// serial: the kernel uses no simdgroup ops or barriers, so its threads can run one after another
static void run(const Launch& l, const std::function<void(uint3, uint, uint, uint, uint3)>& body, bool serial = false) {
    uint3 groups{l.grid[0], l.grid[1], l.grid[2]};
    const uint tx = l.tg[0] * l.tg[1] * l.tg[2];
    if (l.by_threads) groups = uint3{(l.grid[0] + l.tg[0] - 1) / l.tg[0], (l.grid[1] + l.tg[1] - 1) / l.tg[1],
                                     (l.grid[2] + l.tg[2] - 1) / l.tg[2]};
    if (serial) {
        for (uint z = 0; z < groups.z; ++z)
            for (uint y = 0; y < groups.y; ++y)
                for (uint x = 0; x < groups.x; ++x)
                    for (uint tid = 0; tid < tx; ++tid) {
                        uint3 g{x, y, z};
                        uint3 gid{g.x * l.tg[0] + tid % l.tg[0], g.y * l.tg[1] + (tid / l.tg[0]) % l.tg[1], g.z * l.tg[2] + tid / (l.tg[0] * l.tg[1])};
                        if (l.by_threads && (gid.x >= l.grid[0] || gid.y >= l.grid[1] || gid.z >= l.grid[2])) continue;
                        body(g, tid, tid % 32, tid / 32, gid);
                    }
        return;
    }
    qe_shim::dispatch(groups, tx, [&](uint3 g, uint tid, uint lane, uint sg) {
        uint3 gid{g.x * l.tg[0] + tid % l.tg[0], g.y * l.tg[1] + (tid / l.tg[0]) % l.tg[1], g.z * l.tg[2] + tid / (l.tg[0] * l.tg[1])};
        if (l.by_threads && (gid.x >= l.grid[0] || gid.y >= l.grid[1] || gid.z >= l.grid[2])) return;
        body(g, tid, lane, sg, gid);
    });
}

static std::map<std::string, Fn>& table() {
    static std::map<std::string, Fn> t;
    if (!t.empty()) return t;
#define GEMV(T, name)                                                                                              \
    t["gemv_" name] = [](const Launch& l) {                                                                        \
        const uint sgs = l.tg[0] / 32;                                                                             \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            gemv<T, 4>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), g, sg, \
                       lane, sgs);                                                                                 \
        });                                                                                                        \
    };
    GEMV(F32T, "f32") GEMV(F16T, "f16") GEMV(BF16T, "bf16") GEMV(Q4_0T, "q4_0") GEMV(Q4_1T, "q4_1")
    GEMV(Q5_0T, "q5_0") GEMV(Q5_1T, "q5_1") GEMV(Q8_0T, "q8_0") GEMV(IQ4_NLT, "iq4_nl") GEMV(Q2_KT, "q2_k")
    GEMV(Q3_KT, "q3_k") GEMV(Q4_KT, "q4_k") GEMV(Q5_KT, "q5_k") GEMV(Q6_KT, "q6_k") GEMV(IQ2_XXST, "iq2_xxs")
    GEMV(IQ2_XST, "iq2_xs") GEMV(IQ2_ST, "iq2_s") GEMV(IQ3_XXST, "iq3_xxs") GEMV(IQ3_ST, "iq3_s")
    GEMV(IQ4_XST, "iq4_xs") GEMV(IQ1_ST, "iq1_s") GEMV(IQ1_MT, "iq1_m")
#undef GEMV
#define GEMV1(T, name)                                                                                             \
    t["gemv1_" name] = [](const Launch& l) {                                                                       \
        const uint sgs = l.tg[0] / 32;                                                                             \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            gemv<T, 1>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), g, sg, \
                       lane, sgs);                                                                                 \
        });                                                                                                        \
    };
    GEMV1(F32T, "f32") GEMV1(F16T, "f16") GEMV1(BF16T, "bf16") GEMV1(Q8_0T, "q8_0") GEMV1(Q4_KT, "q4_k")
    GEMV1(Q5_KT, "q5_k") GEMV1(Q6_KT, "q6_k") GEMV1(IQ4_XST, "iq4_xs") GEMV1(IQ4_NLT, "iq4_nl")
#undef GEMV1
#define GEMV1S(T, name)                                                                                            \
    t["gemv1s_" name] = [](const Launch& l) {                                                                      \
        const uint sgs = l.tg[0] / 32, ng = l.grid[0] * l.grid[1] * l.grid[2];                                     \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                    \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];            \
            gemv1s<T>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), g, sg,   \
                      lane, sgs, tgm);                                                                             \
        });                                                                                                        \
    };
    GEMV1S(F32T, "f32") GEMV1S(F16T, "f16") GEMV1S(BF16T, "bf16")
#undef GEMV1S
#define Q80F(NR)                                                                                                   \
    t["gemv_q8_0_fast_r" #NR] = [](const Launch& l) {                                                              \
        const uint sgs = l.tg[0] / 32, ng = l.grid[0] * l.grid[1] * l.grid[2];                                     \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                    \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];            \
            gemv_q8_0_fast<NR>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), \
                               g, sg, lane, sgs, tgm);                                                             \
        });                                                                                                        \
    };
    Q80F(1) Q80F(2) Q80F(4)
#undef Q80F
#define Q6KF(NR)                                                                                                   \
    t["gemv_q6_k_fast_r" #NR] = [](const Launch& l) {                                                              \
        const uint sgs = l.tg[0] / 32;                                                                             \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            gemv_q6k_fast<NR>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), \
                              g, sg, lane, sgs);                                                                   \
        });                                                                                                        \
    };
    Q6KF(2) Q6KF(4)
#undef Q6KF
    t["attn_flash"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {
            attn_flash(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),
                       P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), *P<FlashArgs>(l, 9), g, sg, lane);
        });
    };
#define AMMA(HD, NSG, name)                                                                                            \
    t[name] = [](const Launch& l) {                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                         \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                    \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                 \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];            \
            attn_mma<HD, HD, NSG>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4),        \
                             P<float>(l, 5), P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, tid, sg,     \
                             lane, tgm);                                                                           \
        });                                                                                                        \
    };
    AMMA(256, 4, "attn_mma4_256") AMMA(256, 8, "attn_mma8_256") AMMA(128, 4, "attn_mma4_128") AMMA(128, 8, "attn_mma8_128")
    AMMA(64, 4, "attn_mma4_64") AMMA(64, 8, "attn_mma8_64") AMMA(16, 4, "attn_mma4_16") AMMA(16, 8, "attn_mma8_16")
#undef AMMA
#define ADEC(HD, name, K)                                                                                              \
    t[name] = [](const Launch& l) {                                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                             \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                        \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];                \
            K<HD, HD>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),        \
                      P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, tid, sg, lane, tgm);                  \
        });                                                                                                            \
    };
    ADEC(256, "attn_dec_256", attn_dec) ADEC(128, "attn_dec_128", attn_dec)
    ADEC(256, "attn_dec2_256", attn_dec2) ADEC(128, "attn_dec2_128", attn_dec2)
#undef ADEC
#define ADECH(HD, name, HPS)                                                                                           \
    t[name] = [](const Launch& l) {                                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                             \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                        \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];                \
            attn_dech<HD, HD, HPS>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4),           \
                                   P<float>(l, 5), P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, tid, sg, lane, tgm); \
        });                                                                                                            \
    };
    ADECH(256, "attn_dec3_256", 2) ADECH(128, "attn_dec3_128", 2) ADECH(256, "attn_dec4_256", 4) ADECH(128, "attn_dec4_128", 4)
#undef ADECH
#define ADECHV(HD, name, HPS)                                                                                           \
    t[name] = [](const Launch& l) {                                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                             \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                        \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];                \
            attn_dechv<HD, HD, HPS>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4),           \
                                   P<float>(l, 5), P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, tid, sg, lane, tgm); \
        });                                                                                                            \
    };
    ADECHV(256, "attn_dec11_256", 4) ADECHV(128, "attn_dec11_128", 4) ADECHV(256, "attn_dec12_256", 2) ADECHV(128, "attn_dec12_128", 2)
#undef ADECHV
#define ADECHW(HD, name, HPS)                                                                                           \
    t[name] = [](const Launch& l) {                                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                             \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                        \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];                \
            attn_dechw<HD, HD, HPS>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4),           \
                                   P<float>(l, 5), P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, tid, sg, lane, tgm); \
        });                                                                                                            \
    };
    ADECHW(256, "attn_dec13_256", 4) ADECHW(128, "attn_dec13_128", 4)
#undef ADECHW
#define GEMM(T, name)                                                                                              \
    t["gemm_" name] = [](const Launch& l) {                                                                        \
        const uint sgs = l.tg[0] / 32;                                                                             \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            gemm_grp<T, 4>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4),    \
                           P<uint2>(l, 5), P<uint>(l, 6), P<uint>(l, 7), g, sg, lane, sgs);                        \
        });                                                                                                        \
    };
    GEMM(F32T, "f32") GEMM(F16T, "f16") GEMM(BF16T, "bf16") GEMM(Q4_0T, "q4_0") GEMM(Q4_1T, "q4_1")
    GEMM(Q5_0T, "q5_0") GEMM(Q5_1T, "q5_1") GEMM(Q8_0T, "q8_0") GEMM(IQ4_NLT, "iq4_nl") GEMM(Q2_KT, "q2_k")
    GEMM(Q3_KT, "q3_k") GEMM(Q4_KT, "q4_k") GEMM(Q5_KT, "q5_k") GEMM(Q6_KT, "q6_k") GEMM(IQ2_XXST, "iq2_xxs")
    GEMM(IQ2_XST, "iq2_xs") GEMM(IQ2_ST, "iq2_s") GEMM(IQ3_XXST, "iq3_xxs") GEMM(IQ3_ST, "iq3_s")
    GEMM(IQ4_XST, "iq4_xs") GEMM(IQ1_ST, "iq1_s") GEMM(IQ1_MT, "iq1_m")
#undef GEMM
#define GEMMN(T, name)                                                                                             \
    t["gemmn_" name] = [](const Launch& l) {                                                                       \
        const uint sgs = l.tg[0] / 32;                                                                             \
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {                                                     \
            gemm_few<T, 4, 8>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), \
                              P<uint2>(l, 5), P<uint>(l, 6), P<uint>(l, 7), g, sg, lane, sgs);                    \
        });                                                                                                        \
    };
    GEMMN(DQ_F32, "f32") GEMMN(DQ_F16, "f16") GEMMN(DQ_BF16, "bf16") GEMMN(DQ_Q4_0, "q4_0") GEMMN(DQ_Q8_0, "q8_0")
    GEMMN(DQ_IQ4_NL, "iq4_nl") GEMMN(DQ_Q4_K, "q4_k") GEMMN(DQ_Q5_K, "q5_k") GEMMN(DQ_Q6_K, "q6_k") GEMMN(DQ_IQ4_XS, "iq4_xs")
    GEMMN(DQ_IQ2_XXS, "iq2_xxs") GEMMN(DQ_IQ2_XS, "iq2_xs") GEMMN(DQ_IQ2_S, "iq2_s") GEMMN(DQ_IQ3_XXS, "iq3_xxs")
    GEMMN(DQ_IQ3_S, "iq3_s") GEMMN(DQ_IQ1_S, "iq1_s") GEMMN(DQ_IQ1_M, "iq1_m")
#undef GEMMN
#define GEMMT1(T, name, pre, TR, TC)                                                                               \
    t[pre name] = [](const Launch& l) {                                                                            \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                         \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                    \
        run(l, [&](uint3 g, uint tid, uint, uint sg, uint3) {                                                      \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];            \
            gemm_tile<T, TR, TC>(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GemvArgs>(l, 3), P<ulong>(l, 4), \
                         P<uint2>(l, 5), P<uint>(l, 6), P<uint>(l, 7), g, tid, sg, tgm);                           \
        });                                                                                                        \
    };
#define GEMMT(T, name) GEMMT1(T, name, "gemmt_", 32, 32) GEMMT1(T, name, "gemmt64_", 64, 32) GEMMT1(T, name, "gemmtw_", 64, 64)
    GEMMT(DQ_F32, "f32") GEMMT(DQ_F16, "f16") GEMMT(DQ_BF16, "bf16") GEMMT(DQ_Q4_0, "q4_0") GEMMT(DQ_Q8_0, "q8_0")
    GEMMT(DQ_IQ4_NL, "iq4_nl") GEMMT(DQ_Q4_K, "q4_k") GEMMT(DQ_Q5_K, "q5_k") GEMMT(DQ_Q6_K, "q6_k") GEMMT(DQ_IQ4_XS, "iq4_xs")
    GEMMT(DQ_IQ2_XXS, "iq2_xxs") GEMMT(DQ_IQ2_XS, "iq2_xs") GEMMT(DQ_IQ2_S, "iq2_s") GEMMT(DQ_IQ3_XXS, "iq3_xxs")
    GEMMT(DQ_IQ3_S, "iq3_s") GEMMT(DQ_IQ1_S, "iq1_s") GEMMT(DQ_IQ1_M, "iq1_m")
#undef GEMMT
    t["swiglu"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { swiglu(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), g.x); }, true);
    };
    t["add_scaled"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { add_scaled(P<float>(l, 0), P<float>(l, 1), *P<float>(l, 2), g.x); }, true);
    };
    t["copy_rows"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { copy_rows(P<float>(l, 0), P<float>(l, 1), *P<RowCopyArgs>(l, 2), uint2{g.x, g.y}); }, true);
    };
    t["gr_norm"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            gr_norm(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GrArgs>(l, 3), g.x, lane);
        });
    };
    t["gr_post_norm"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            gr_post_norm(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GrArgs>(l, 3), P<float>(l, 4), P<float>(l, 5), g.x, lane);
        });
    };
    t["gr_gate"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { gr_gate(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GrArgs>(l, 3), uint2{g.x, g.y}); }, true);
    };
    t["gr_upmix_q8"] = [](const Launch& l) {
        const uint sgs = l.tg[0] / 32, ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3) {
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            gr_upmix_q8(P<uchar>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), *P<GrArgs>(l, 5),
                        *P<GemvArgs>(l, 6), P<ulong>(l, 7), g, sg, lane, sgs, tgm);
        });
    };
    t["gr_mix"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { gr_mix(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GrArgs>(l, 3), uint2{g.x, g.y}); }, true);
    };
    t["gr_post"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { gr_post(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<GrArgs>(l, 3), uint2{g.x, g.y}); }, true);
    };
    t["rms_norm_rows"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            rms_norm_rows(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<NormArgs>(l, 3), g.x, lane);
        });
    };
    t["rms_norm_gate"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            rms_norm_gate(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), *P<NormArgs>(l, 4), g.x, lane);
        });
    };
    t["rope"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { rope(P<float>(l, 0), P<float>(l, 1), *P<RopeArgs>(l, 2), uint2{g.x, g.y}); }, true);
    };
    t["kv_store_q8"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            kv_store_q8(P<float>(l, 0), P<float>(l, 1), P<char>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),
                        *P<KvArgs>(l, 6), uint2{g.x, g.y}, lane);
        });
    };
    t["attn_decode_partial"] = [](const Launch& l) {
        // threadgroup memory is per threadgroup: one block per group, shared by its threads
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            float* tgm = &sm[(size_t)(g.y * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            attn_decode_partial(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4),
                                P<float>(l, 5), P<float>(l, 6), *P<AttnArgs>(l, 7), uint2{g.x, g.y}, lane, tgm);
        });
    };
    // round 40 sparse attention picker
    t["attn_decode_partial_sp"] = [](const Launch& l) {
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            float* tgm = &sm[(size_t)(g.y * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            attn_decode_partial_sp(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),
                                   P<float>(l, 6), *P<AttnArgs>(l, 7), P<uint>(l, 8), *P<QsaMap>(l, 9), uint2{g.x, g.y}, lane, tgm);
        });
    };
#define ADECS(HD, name)                                                                                                \
    t[name] = [](const Launch& l) {                                                                                    \
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];                                                             \
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));                                                        \
        run(l, [&](uint3 g, uint tid, uint lane, uint sg, uint3) {                                                     \
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];                \
            attn_decs<HD, HD>(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5), \
                              P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), P<uint>(l, 9), *P<QsaMap>(l, 10), g, tid, \
                              sg, lane, tgm);                                                                          \
        });                                                                                                            \
    };
    ADECS(256, "attn_decs_256") ADECS(128, "attn_decs_128")
#undef ADECS
    t["qsa_pool"] = [](const Launch& l) {
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            qsa_pool(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), *P<QsaArgs>(l, 5), g.x, lane,
                     &sm[(size_t)g.x * (l.tg_mem / 4 + 1)]);
        });
    };
    t["qsa_ring"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { qsa_ring(P<float>(l, 0), P<float>(l, 1), *P<QsaArgs>(l, 2), uint2{g.x, g.y}); }, true);
    };
    t["qsa_score"] = [](const Launch& l) {
        const uint ng = l.grid[0];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint tid, uint, uint, uint3) {
            qsa_score(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<QsaArgs>(l, 3), g.x, tid, &sm[(size_t)g.x * (l.tg_mem / 4 + 1)]);
        });
    };
    t["qsa_topk"] = [](const Launch& l) {
        std::vector<float> sm(l.tg_mem / 4 + 1);
        run(l, [&](uint3, uint tid, uint lane, uint sg, uint3) { qsa_topk(P<float>(l, 0), P<uint>(l, 1), *P<QsaArgs>(l, 2), tid, sg, lane, sm.data()); });
    };
    t["attn_combine"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            attn_combine(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), *P<CombArgs>(l, 4), uint2{g.x, g.y});
        }, true);
    };
    t["dn_unpack"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { dn_unpack(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<DnArgs>(l, 3), g.x); }, true);
    };
    t["dn_conv"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            dn_conv(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), *P<DnArgs>(l, 5), g.x);
        }, true);
    };
    t["dn_qk_norm"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) { dn_qk_norm(P<float>(l, 0), *P<DnArgs>(l, 1), g.x, lane); });
    };
    t["dn_step"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            dn_step(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), P<float>(l, 5),
                    *P<DnArgs>(l, 6), uint2{g.x, g.y});
        }, true);
    };
    t["dn_conv_qk"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            dn_conv_qk(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), *P<DnArgs>(l, 5), g.x, lane);
        });
    };
    t["dn_step_gate"] = [](const Launch& l) {
        const uint ng = l.grid[0] * l.grid[1];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint sg, uint3 gid) {
            float* tgm = &sm[(size_t)(g.y * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            dn_step_gate(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), P<float>(l, 5),
                         P<float>(l, 6), P<float>(l, 7), *P<DnArgs>(l, 8), *P<DnGateArgs>(l, 9), uint2{gid.x, gid.y},
                         lane, sg, tgm);
        });
    };
    t["router_topk"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint lane, uint, uint3) { router_topk(P<float>(l, 0), P<int>(l, 1), P<float>(l, 2), *P<TopkArgs>(l, 3), lane); });
    };
    t["swiglu_s"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { swiglu_s(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<SwArgs>(l, 3), g.x); }, true);
    };
    t["moe_combine"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { moe_combine(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<MixArgs>(l, 3), g.x); }, true);
    };
    t["moe_combine_sh"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            moe_combine_sh(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<MixArgs>(l, 3), P<uint>(l, 4), P<float>(l, 5),
                           P<float>(l, 6), *P<uint>(l, 7), g.x);
        }, true);
    };
    t["moe_combine_perm"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            moe_combine_perm(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<MixArgs>(l, 3), P<uint>(l, 4), g.x);
        }, true);
    };
    t["add_sig"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { add_sig(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), g.x); }, true);
    };
    t["scale_f32"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { scale_f32(P<float>(l, 0), *P<float>(l, 1), g.x); }, true);
    };
    t["copy_f32"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { copy_f32(P<float>(l, 0), P<float>(l, 1), g.x); }, true);
    };
    t["dn_unpack_seq"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            dn_unpack_seq(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<DnArgs>(l, 3), *P<SeqArgs>(l, 4), uint2{g.x, g.y});
        }, true);
    };
    t["dn_conv_seq"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            dn_conv_seq(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), *P<DnArgs>(l, 5),
                        *P<SeqArgs>(l, 6), P<float>(l, 7), g.x);
        }, true);
    };
    t["dn_qk_norm_seq"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) { dn_qk_norm_seq(P<float>(l, 0), *P<DnArgs>(l, 1), *P<SeqArgs>(l, 2), g.x, lane); });
    };
#define DNR(DK)                                                                                                    \
    t["dn_scan_reg_" #DK] = [](const Launch& l) {                                                                  \
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {                                                        \
            dn_scan_reg<DK>(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4),        \
                            P<float>(l, 5), *P<DnArgs>(l, 6), *P<SeqArgs>(l, 7), P<float>(l, 8), uint2{g.x, g.y}, lane); \
        });                                                                                                        \
    };
    DNR(128) DNR(64) DNR(16)
#undef DNR
    t["dn_scan"] = [](const Launch& l) {
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            float* tgm = &sm[(size_t)(g.y * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            dn_scan(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), P<float>(l, 4), P<float>(l, 5),
                    *P<DnArgs>(l, 6), *P<SeqArgs>(l, 7), P<float>(l, 8), uint2{g.x, g.y}, lane, tgm);
        });
    };
    t["rope_seq"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            rope_seq(P<float>(l, 0), P<float>(l, 1), *P<RopeArgs>(l, 2), *P<SeqArgs>(l, 3), uint2{g.x, g.y});
        }, true);
    };
    t["kv_store_q8_seq"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            kv_store_q8_seq(P<float>(l, 0), P<float>(l, 1), P<char>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),
                            *P<KvArgs>(l, 6), g, lane);
        });
    };
    t["attn_seq_partial"] = [](const Launch& l) {
        const uint ng = l.grid[0] * l.grid[1] * l.grid[2];
        std::vector<float> sm((size_t)ng * (l.tg_mem / 4 + 1));
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            float* tgm = &sm[(size_t)((g.z * l.grid[1] + g.y) * l.grid[0] + g.x) * (l.tg_mem / 4 + 1)];
            attn_seq_partial(P<float>(l, 0), P<char>(l, 1), P<float>(l, 2), P<char>(l, 3), P<float>(l, 4), P<float>(l, 5),
                             P<float>(l, 6), *P<AttnArgs>(l, 7), *P<SeqArgs>(l, 8), g, lane, tgm);
        });
    };
    t["attn_seq_combine"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            attn_seq_combine(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), P<float>(l, 3), *P<CombArgs>(l, 4), *P<CombSeq>(l, 5), g);
        }, true);
    };
    t["router_topk_seq"] = [](const Launch& l) {
        run(l, [&](uint3 g, uint, uint lane, uint, uint3) {
            router_topk_seq(P<float>(l, 0), P<int>(l, 1), P<float>(l, 2), *P<TopkArgs>(l, 3), g.x, lane);
        });
    };
    t["moe_combine_seq"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) {
            moe_combine_seq(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<MixArgs>(l, 3), *P<uint>(l, 4), g.x);
        }, true);
    };
    t["add_sig_seq"] = [](const Launch& l) {
        run(l, [&](uint3, uint, uint, uint, uint3 g) { add_sig_seq(P<float>(l, 0), P<float>(l, 1), P<float>(l, 2), *P<uint2>(l, 3), g.x); }, true);
    };
    return t;
}

class ShimDevice : public Device {
public:
    std::string name() const override { return "cpu-threads (msl shim)"; }
    DBuf alloc(size_t bytes) override {
        DBuf b;
        b.bytes = bytes;
        b.host = std::calloc(1, bytes ? bytes : 16);
        owned_.push_back(b.host);
        return b;
    }
    DBuf wrap(const void* p, size_t bytes) override { DBuf b; b.host = (void*)p; b.bytes = bytes; return b; }
    void run(const Launch& l) {
        auto it = table().find(l.fn);
        QE_CHECK(it != table().end(), "shim device: no adapter for kernel %s", l.fn.c_str());
        const double t0 = per_kernel ? now_sec() : 0;
        it->second(l);  // runs as soon as nothing queued before it waits: in-order execution is all a queue guarantees
        ++launches;
        ++launches_total;
        if (per_kernel) {
            auto& e = kernel_s[l.fn];
            e.first += now_sec() - t0;
            e.second += 1;
        }
    }
    void launch(const Launch& l) override {
        // concurrent mode: launches marked independent (overlap_next) are held with the launch that
        // opened their group and run in reverse order at the next barrier, so a launch wrongly marked
        // independent reads stale data here, as it could on the GPU
        const bool ov = overlap_next;
        overlap_next = false;
        if (!concurrent) { launch0(l); return; }
        if (!ov) release();
        grp_.push_back(l);
    }
    void release() {
        std::vector<Launch> g;
        g.swap(grp_);
        for (size_t i = g.size(); i-- > 0;) launch0(g[i]);
    }
    void launch0(const Launch& l) {
        if (hold) { held_.push_back(l); return; }
        if (q_.empty()) run(l);
        else q_.push_back({0, 0, l});
    }
    // events: launches queue up behind a wait the host has not signalled yet
    bool has_events() const override { return true; }
    void gpu_signal(uint64_t v) override {
        release();
        if (q_.empty()) dev_v_ = std::max(dev_v_, v);
        else q_.push_back({1, v, Launch()});
    }
    void gpu_wait(uint64_t v) override {
        release();
        if (q_.empty() && host_v_ >= v) return;
        q_.push_back({2, v, Launch()});
    }
    void host_signal(uint64_t v) override { host_v_ = std::max(host_v_, v); drain(); }
    void host_wait(uint64_t v) override {
        release();
        drain();
        QE_CHECK(dev_v_ >= v, "shim device: host waits for %llu, device stopped at %llu", (unsigned long long)v,
                 (unsigned long long)dev_v_);
    }
    // hold: launches wait here until commit, so a host write before the commit is seen by them
    void commit() override {
        release();
        std::vector<Launch> h;
        h.swap(held_);
        for (const Launch& l : h) {
            if (q_.empty()) run(l);
            else q_.push_back({0, 0, l});
        }
    }
    void wait_sent() override { drain(); }
    void flush() override {
        commit();
        drain();
        QE_CHECK(q_.empty(), "shim device: flush while the device waits for the host");
    }
    bool has_kernel(const std::string& k) const override { return table().count(k) != 0; }
    ~ShimDevice() override { for (void* p : owned_) std::free(p); }
    uint64_t launches = 0;

private:
    std::vector<Launch> held_;  // hold: launches not handed over yet
    std::vector<Launch> grp_;  // concurrent mode: the launches since the last barrier
    struct Item { int kind; uint64_t v; Launch l; };  // kind 0 launch, 1 signal, 2 wait
    void drain() {
        while (!q_.empty()) {
            Item& it = q_.front();
            if (it.kind == 2 && host_v_ < it.v) return;
            if (it.kind == 1) dev_v_ = std::max(dev_v_, it.v);
            if (it.kind == 0) { Launch l = std::move(it.l); q_.pop_front(); run(l); continue; }
            q_.pop_front();
        }
    }
    std::deque<Item> q_;
    uint64_t host_v_ = 0, dev_v_ = 0;
    std::vector<void*> owned_;
};

}  // namespace

Device* make_shim_device() { return new ShimDevice(); }

}  // namespace qe
