// Original code.
// Optional prompt GEMM on Metal 4 tensor operations (MetalPerformancePrimitives matmul2d), which
// run on the GPU's matrix units on newer chips. This file is appended to kernels.metal and compiled
// as a second library only when the engine asks for a "gemmm_" kernel (--tensor-gemm). If the OS or
// the compiler lacks tensor operations, that compile fails, the engine prints why and keeps the
// simdgroup tiles of kernels.metal. Not part of the CPU test shim.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// One 64 x 64 output tile (weight rows x tokens) per threadgroup of 4 simdgroups, 64 inputs per step.
// Each step dequantizes 64 weight rows and converts 64 token rows to half in threadgroup memory
// ([row][k] and [token][k]), then one matmul2d accumulates into a float cooperative tensor.
// The result is staged as [token][row] floats and stored per token row, like gemm_tile.
// Same buffers and grid as gemm_tile<T, 64, 64>; needs ncols % 64 == 0; threadgroup memory 16 KiB.
template <typename T>
kernel void gemm_mpp(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                     device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                     device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     threadgroup uchar* sm [[threadgroup(0)]]) {
    constexpr uint TR = 64, TC = 64, BK = 64;
    const uint g = tg.z, row0 = tg.x * TR, tok0 = tg.y * TC;
    const uint2 gr = grp[g];
    if (tok0 >= gr.y || row0 >= a.nrows) return;  // uniform over the threadgroup
    const uint ntok = min(TC, gr.y - tok0), nrow = min(TR, a.nrows - row0);
    threadgroup half* Ws = (threadgroup half*)sm;  // [row][k], TR x BK
    threadgroup half* Xs = Ws + TR * BK;           // [token][k], TC x BK
    device const uchar* wz = w + offs[g];
    const uint r = tid / 4, part = tid % 4;  // job row (and row + 32) and its 8-value part
    device const uchar* wrow[2];
    device const float* xrow[2];
    for (uint i = 0; i < 2; ++i) {
        wrow[i] = wz + ulong(row0 + min(r + 32 * i, nrow - 1)) * a.row_bytes;
        xrow[i] = x + ulong(xi[gr.x + tok0 + min(r + 32 * i, ntok - 1)]) * a.x_stride;
    }
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TC, TR, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(Xs, dextents<int32_t, 2>(BK, TC));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(Ws, dextents<int32_t, 2>(BK, TR));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint nstep = a.ncols / BK;
    for (uint ks = 0; ks < nstep; ++ks) {
        for (uint s = 0; s < 2; ++s) {
            const uint sb = 2 * ks + s, blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
            for (uint i = 0; i < 2; ++i) {
                float v[8];
                T::deq8(wrow[i] + ulong(blk) * T::BYTES, int(ib), int(part), v);
                const uint rr = r + 32 * i;
                threadgroup half* d = Ws + rr * BK + s * 32 + part * 8;
                for (int j = 0; j < 8; ++j) d[j] = rr < nrow ? half(v[j]) : half(0.0f);
                device const float* xp = xrow[i] + sb * 32 + part * 8;
                const uint tt = r + 32 * i;
                threadgroup half* e = Xs + tt * BK + s * 32 + part * 8;
                // clamp to the half range so one large activation cannot become infinity
                for (int j = 0; j < 8; ++j) e[j] = tt < ntok ? half(clamp(xp[j], -65000.0f, 65000.0f)) : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sm;  // [token][row], reuses the input tiles
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(Cs, dextents<int32_t, 2>(TR, TC));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TR * TC; e += 128) {
        const uint t = e / TR, rr = e - t * TR;
        if (t < ntok && rr < nrow) y[ulong(yi[gr.x + tok0 + t]) * a.y_stride + row0 + rr] = Cs[e];
    }
}

#define QE_GEMM_MPP(T, name) \
    template [[host_name("gemmm_" name)]] kernel void gemm_mpp<T>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, threadgroup uchar*);

QE_GEMM_MPP(DQ_F32, "f32")
QE_GEMM_MPP(DQ_F16, "f16")
QE_GEMM_MPP(DQ_BF16, "bf16")
QE_GEMM_MPP(DQ_Q4_0, "q4_0")
QE_GEMM_MPP(DQ_Q8_0, "q8_0")
QE_GEMM_MPP(DQ_IQ4_NL, "iq4_nl")
QE_GEMM_MPP(DQ_Q4_K, "q4_k")
QE_GEMM_MPP(DQ_Q5_K, "q5_k")
QE_GEMM_MPP(DQ_Q6_K, "q6_k")
QE_GEMM_MPP(DQ_IQ4_XS, "iq4_xs")
QE_GEMM_MPP(DQ_IQ2_XXS, "iq2_xxs")
QE_GEMM_MPP(DQ_IQ2_XS, "iq2_xs")
QE_GEMM_MPP(DQ_IQ2_S, "iq2_s")
QE_GEMM_MPP(DQ_IQ3_XXS, "iq3_xxs")
QE_GEMM_MPP(DQ_IQ3_S, "iq3_s")
QE_GEMM_MPP(DQ_IQ1_S, "iq1_s")
QE_GEMM_MPP(DQ_IQ1_M, "iq1_m")

#ifdef QE_MPP2
// Round 31: a wider tile for prompts with many tokens per weight group. 64 weight rows x 128 tokens
// per threadgroup of 8 simdgroups (256 threads), 64 inputs per step: each dequantized weight value
// now feeds 128 tokens instead of 64, so the dequantization work per multiply-add halves.
// Threadgroup memory: weights 8 KiB + tokens 16 KiB, then the 32 KiB result stage (reused).
// Compiled as its own library (the host prefixes "#define QE_MPP2"), so if this tile is rejected
// the 64 x 64 one above still loads. Same buffers as gemm_mpp; grid y counts 128-token tiles.
template <typename T>
kernel void gemm_mpp2(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                      device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                      device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      threadgroup uchar* sm [[threadgroup(0)]]) {
    constexpr uint TR = 64, TC = 128, BK = 64, NT = 256;
    const uint g = tg.z, row0 = tg.x * TR, tok0 = tg.y * TC;
    const uint2 gr = grp[g];
    if (tok0 >= gr.y || row0 >= a.nrows) return;  // uniform over the threadgroup
    const uint ntok = min(TC, gr.y - tok0), nrow = min(TR, a.nrows - row0);
    threadgroup half* Ws = (threadgroup half*)sm;  // [row][k], TR x BK
    threadgroup half* Xs = Ws + TR * BK;           // [token][k], TC x BK
    device const uchar* wz = w + offs[g];
    // job j = tid + NT * i covers 8 values: row (or token) j / 8, 32-value half s = (j / 4) % 2, part j % 4
    const uint s = (tid / 4) % 2, part = tid % 4, r = tid / 8;  // r: 0..31
    device const uchar* wrow[2];
    device const float* xrow[4];
    for (uint i = 0; i < 2; ++i) wrow[i] = wz + ulong(row0 + min(r + 32 * i, nrow - 1)) * a.row_bytes;
    for (uint i = 0; i < 4; ++i) xrow[i] = x + ulong(xi[gr.x + tok0 + min(r + 32 * i, ntok - 1)]) * a.x_stride;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TC, TR, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(Xs, dextents<int32_t, 2>(BK, TC));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(Ws, dextents<int32_t, 2>(BK, TR));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint nstep = a.ncols / BK;
    for (uint ks = 0; ks < nstep; ++ks) {
        const uint sb = 2 * ks + s, blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
        for (uint i = 0; i < 2; ++i) {
            float v[8];
            T::deq8(wrow[i] + ulong(blk) * T::BYTES, int(ib), int(part), v);
            const uint rr = r + 32 * i;
            threadgroup half* d = Ws + rr * BK + s * 32 + part * 8;
            for (int j = 0; j < 8; ++j) d[j] = rr < nrow ? half(v[j]) : half(0.0f);
        }
        for (uint i = 0; i < 4; ++i) {
            const uint tt = r + 32 * i;
            device const float* xp = xrow[i] + sb * 32 + part * 8;
            threadgroup half* e = Xs + tt * BK + s * 32 + part * 8;
            for (int j = 0; j < 8; ++j) e[j] = tt < ntok ? half(clamp(xp[j], -65000.0f, 65000.0f)) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)sm;  // [token][row], reuses the input tiles
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(Cs, dextents<int32_t, 2>(TR, TC));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TR * TC; e += NT) {
        const uint t = e / TR, rr = e - t * TR;
        if (t < ntok && rr < nrow) y[ulong(yi[gr.x + tok0 + t]) * a.y_stride + row0 + rr] = Cs[e];
    }
}

#define QE_GEMM_MPP2(T, name) \
    template [[host_name("gemmm2_" name)]] kernel void gemm_mpp2<T>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, threadgroup uchar*);

QE_GEMM_MPP2(DQ_F16, "f16")
QE_GEMM_MPP2(DQ_Q8_0, "q8_0")
QE_GEMM_MPP2(DQ_Q4_K, "q4_k")
QE_GEMM_MPP2(DQ_Q5_K, "q5_k")
QE_GEMM_MPP2(DQ_Q6_K, "q6_k")
QE_GEMM_MPP2(DQ_IQ4_XS, "iq4_xs")
QE_GEMM_MPP2(DQ_IQ3_XXS, "iq3_xxs")
QE_GEMM_MPP2(DQ_IQ3_S, "iq3_s")
QE_GEMM_MPP2(DQ_IQ2_XXS, "iq2_xxs")
QE_GEMM_MPP2(DQ_IQ2_XS, "iq2_xs")
QE_GEMM_MPP2(DQ_IQ2_S, "iq2_s")
#endif
