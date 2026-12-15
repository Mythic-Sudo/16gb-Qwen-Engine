// Runs the per-format sub-block dot products from kernels.metal on the CPU (via tests/msl_shim)
// and compares them with the CPU reference dequantizer. Catches decode-math errors in the Metal
// kernels without a GPU. Original code.
#include "qe_msl_shim.cpp"
#include "quant.h"
#include "random_blocks.h"
#include <cstring>
#include <random>
#include <vector>
#include <cstdio>
#include <algorithm>
#include <type_traits>

struct NoDQ {};
// D: the tiled-GEMM decoder of the same format (gemm_tile's deq8); its 8-value pieces dotted with x
// must give the same sub-block sums as T::dot
template <typename T, typename D = NoDQ>
static int check(uint32_t type, const char* name, std::mt19937& rng) {
    const int ncols = 1024;
    const qe::QTraits& q = qe::qtraits(type);
    size_t row_bytes = qe::qrow_bytes(type, ncols);
    int fails = 0;
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<uint8_t> row(row_bytes);
        for (auto& b : row) b = (uint8_t)rng();
        // sane fp16 scales at known offsets (random bits may be inf/nan)
        auto put_half = [&](size_t off) { uint16_t h = qe::float_to_half(0.001f + (rng() % 1000) * 1e-5f); memcpy(&row[off], &h, 2); };
        for (size_t blk = 0; blk < row_bytes / q.bytes; ++blk) {
            size_t o = blk * q.bytes;
            switch (type) {
                case qe::T_Q4_1: case qe::T_Q5_1: case qe::T_Q4_K: case qe::T_Q5_K: put_half(o); put_half(o + 2); break;
                case qe::T_Q2_K: put_half(o + 80); put_half(o + 82); break;
                case qe::T_Q3_K: put_half(o + 108); break;
                case qe::T_Q6_K: put_half(o + 208); break;
                case qe::T_F32: case qe::T_F16: case qe::T_BF16: case qe::T_IQ1_M: break;
                default: put_half(o); break;
            }
        }
        if (type == qe::T_F16) for (size_t i = 0; i < row_bytes; i += 2) { uint16_t h = qe::float_to_half((int)(rng() % 2000 - 1000) * 1e-3f); memcpy(&row[i], &h, 2); }
        if (type == qe::T_F32) for (size_t i = 0; i < row_bytes; i += 4) { float f = (int)(rng() % 2000 - 1000) * 1e-3f; memcpy(&row[i], &f, 4); }
        if (type == qe::T_BF16) for (size_t i = 0; i < row_bytes; i += 2) { row[i + 1] = (uint8_t)(0x3C + rng() % 4) | (rng() & 0x80); }
        if (type == qe::T_IQ1_M) for (size_t blk = 0; blk < row_bytes / q.bytes; ++blk) { uint8_t* s = &row[blk * q.bytes + 48]; uint16_t h = qe::float_to_half(0.01f);
                for (int i = 0; i < 4; ++i) { s[2 * i + 1] = (uint8_t)((s[2 * i + 1] & 0x0F) | (((h >> (4 * i)) & 0xF) << 4)); } }
        std::vector<float> x(ncols);
        for (auto& v : x) v = (int)(rng() % 2001 - 1000) * 1e-3f;
        double ref = qe::dot_row_ref(type, row.data(), x.data(), ncols);
        double got = 0;
        for (int sb = 0; sb < ncols / 32; ++sb) {
            int blk = sb / T::SUBS, ib = sb % T::SUBS;
            got += T::dot(row.data() + (size_t)blk * T::BYTES, ib, x.data() + sb * 32);
        }
        double err = std::fabs(got - ref) / std::max(std::fabs(ref), 0.1);
        if (!(err < 1e-4)) { if (fails++ < 2) std::printf("  %s trial %d: gpu-logic %.6g ref %.6g\n", name, trial, got, ref); }
        if constexpr (!std::is_same<D, NoDQ>::value) {
            static_assert(D::BYTES == T::BYTES && D::SUBS == T::SUBS, "tile decoder layout");
            double gd = 0;
            for (int sb = 0; sb < ncols / 32; ++sb) {
                int blk = sb / D::SUBS, ib = sb % D::SUBS;
                for (int part = 0; part < 4; ++part) {
                    float w[8];
                    D::deq8(row.data() + (size_t)blk * D::BYTES, ib, part, w);
                    for (int j = 0; j < 8; ++j) gd += (double)w[j] * x[(size_t)sb * 32 + part * 8 + j];
                }
            }
            double e2 = std::fabs(gd - ref) / std::max(std::fabs(ref), 0.1);
            if (!(e2 < 1e-4)) { if (fails++ < 2) std::printf("  %s trial %d: tile decoder %.6g ref %.6g\n", name, trial, gd, ref); }
        }
    }
    std::printf("%s %-8s%s\n", fails ? "FAIL" : "ok  ", name, std::is_same<D, NoDQ>::value ? "" : " (+ tiled-GEMM decoder)");
    return fails ? 1 : 0;
}

// Runs the IQ4_XS fast kernel's per-lane routine for all 32 lanes of a simdgroup on the CPU and
// checks the per-row sums against the reference, for several widths (row-group splitting) and
// partial last tiles.
template <int NR>
static int check_iq4xs_fast(std::mt19937& rng) {
    int fails = 0;
    for (uint ncols : {256u, 512u, 768u, 2048u, 4096u}) {
        const uint nrows = 11;
        size_t rb = qe::qrow_bytes(qe::T_IQ4_XS, ncols);
        std::vector<uint8_t> wbuf(rb * nrows + 8);
        uint8_t* wm = wbuf.data();
        for (auto& b : wbuf) b = (uint8_t)rng();
        for (size_t o = 0; o + 136 <= rb * nrows; o += 136) { uint16_t h = qe::float_to_half(0.001f + (rng() % 1000) * 1e-5f); memcpy(wm + o, &h, 2); }
        std::vector<float> x(ncols);
        for (auto& v : x) v = (int)(rng() % 2001 - 1000) * 1e-3f;
        float kv[16];
        for (int i = 0; i < 16; ++i) kv[i] = IQ4NL_V[i];
        for (uint row0 = 0; row0 < nrows; row0 += NR) {
            float tot[NR] = {};
            for (uint lane = 0; lane < 32; ++lane) {
                float acc[NR] = {};
                iq4xs_lane<NR>(wm, x.data(), row0, nrows, rb, ncols, lane, kv, acc);
                for (int r = 0; r < NR; ++r) tot[r] += acc[r];
            }
            for (int r = 0; r < NR && row0 + r < nrows; ++r) {
                double ref = qe::dot_row_ref(qe::T_IQ4_XS, wm + rb * (row0 + r), x.data(), (int)ncols);
                double e = std::fabs(tot[r] - ref) / std::max(std::fabs(ref), 0.1);
                if (!(e < 1e-4)) { if (fails < 5) std::printf("FAIL iq4_xs_fast r%d ncols %u row %u: %g vs %g\n", NR, ncols, row0 + r, tot[r], ref); ++fails; }
            }
        }
    }
    std::printf("%s IQ4_XS fast kernel NR=%d\n", fails ? "FAIL" : "ok  ", NR);
    return fails ? 1 : 0;
}

template <int NR>
static int check_q6k_fast(std::mt19937& rng) {
    int fails = 0;
    for (uint ncols : {256u, 512u, 2048u, 4096u}) {
        const uint nrows = 7;
        const size_t rb = qe::qrow_bytes(qe::T_Q6_K, ncols);
        std::vector<uint8_t> w(rb * nrows);
        for (uint r = 0; r < nrows; ++r) qe::fill_random_row(qe::T_Q6_K, &w[rb * r], rb, rng);
        std::vector<float> x(ncols);
        for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        for (uint row0 = 0; row0 < nrows; row0 += NR) {
            float tot[NR] = {};
            for (uint lane = 0; lane < 32; ++lane) {
                float acc[NR] = {};
                q6k_lane<NR>(w.data(), x.data(), row0, nrows, rb, ncols, lane, acc);
                for (int r = 0; r < NR; ++r) tot[r] += acc[r];
            }
            for (int r = 0; r < NR && row0 + r < nrows; ++r) {
                double ref = qe::dot_row_ref(qe::T_Q6_K, w.data() + rb * (row0 + r), x.data(), (int)ncols);
                double e = std::fabs(tot[r] - ref) / std::max(std::fabs(ref), 0.1);
                if (!(e < 1e-4)) { if (fails < 5) std::printf("FAIL q6_k_fast r%d ncols %u row %u: %g vs %g\n", NR, ncols, row0 + r, tot[r], ref); ++fails; }
            }
        }
    }
    std::printf("%s Q6_K fast kernel NR=%d\n", fails ? "FAIL" : "ok  ", NR);
    return fails ? 1 : 0;
}

int main() {
    std::mt19937 rng(11);
    int f = 0;
    f += check<F32T, DQ_F32>(qe::T_F32, "F32", rng);
    f += check<F16T, DQ_F16>(qe::T_F16, "F16", rng);
    f += check<BF16T, DQ_BF16>(qe::T_BF16, "BF16", rng);
    f += check<Q4_0T, DQ_Q4_0>(qe::T_Q4_0, "Q4_0", rng);
    f += check<Q4_1T>(qe::T_Q4_1, "Q4_1", rng);
    f += check<Q5_0T>(qe::T_Q5_0, "Q5_0", rng);
    f += check<Q5_1T>(qe::T_Q5_1, "Q5_1", rng);
    f += check<Q8_0T, DQ_Q8_0>(qe::T_Q8_0, "Q8_0", rng);
    f += check<IQ4_NLT, DQ_IQ4_NL>(qe::T_IQ4_NL, "IQ4_NL", rng);
    f += check<Q2_KT>(qe::T_Q2_K, "Q2_K", rng);
    f += check<Q3_KT>(qe::T_Q3_K, "Q3_K", rng);
    f += check<Q4_KT, DQ_Q4_K>(qe::T_Q4_K, "Q4_K", rng);
    f += check<Q5_KT, DQ_Q5_K>(qe::T_Q5_K, "Q5_K", rng);
    f += check<Q6_KT, DQ_Q6_K>(qe::T_Q6_K, "Q6_K", rng);
    f += check<IQ2_XXST, DQ_IQ2_XXS>(qe::T_IQ2_XXS, "IQ2_XXS", rng);
    f += check<IQ2_XST, DQ_IQ2_XS>(qe::T_IQ2_XS, "IQ2_XS", rng);
    f += check<IQ2_ST, DQ_IQ2_S>(qe::T_IQ2_S, "IQ2_S", rng);
    f += check<IQ3_XXST, DQ_IQ3_XXS>(qe::T_IQ3_XXS, "IQ3_XXS", rng);
    f += check<IQ3_ST, DQ_IQ3_S>(qe::T_IQ3_S, "IQ3_S", rng);
    f += check<IQ4_XST, DQ_IQ4_XS>(qe::T_IQ4_XS, "IQ4_XS", rng);
    f += check<IQ1_ST, DQ_IQ1_S>(qe::T_IQ1_S, "IQ1_S", rng);
    f += check<IQ1_MT, DQ_IQ1_M>(qe::T_IQ1_M, "IQ1_M", rng);
    f += check_iq4xs_fast<4>(rng);
    f += check_iq4xs_fast<8>(rng);
    f += check_q6k_fast<2>(rng);
    f += check_q6k_fast<4>(rng);
    std::printf(f ? "test_msl_logic: %d FAILURES\n" : "test_msl_logic: ok\n", f);
    return f ? 1 : 0;
}
