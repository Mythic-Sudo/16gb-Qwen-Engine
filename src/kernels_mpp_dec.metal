// Original code.
// Optional decode attention on Metal 4 tensor operations (MetalPerformancePrimitives matmul2d),
// for long contexts (--dec-kernel 5 to 9). Appended to kernels.metal and compiled once per
// variant as its own library on the first request for an "attd" kernel: the host defines
// QE_ATTD_VARIANT before this text, so a variant the compiler rejects leaves the others, the prompt
// attention library and the GEMM library alone; the engine then keeps attn_dec.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// 8 bytes of int8 codes times a scale, into 8 halves of threadgroup memory
inline void attd_q8_to_half(device const char* src, float sc, threadgroup half* d) {
    const uint2 w = *((device const uint2*)src);
    d[0] = half(float(int(w.x << 24) >> 24) * sc);
    d[1] = half(float(int(w.x << 16) >> 24) * sc);
    d[2] = half(float(int(w.x << 8) >> 24) * sc);
    d[3] = half(float(int(w.x) >> 24) * sc);
    d[4] = half(float(int(w.y << 24) >> 24) * sc);
    d[5] = half(float(int(w.y << 16) >> 24) * sc);
    d[6] = half(float(int(w.y << 8) >> 24) * sc);
    d[7] = half(float(int(w.y) >> 24) * sc);
}

// Decode attention pass 1 for one query token, same partials as attn_dec (unnormalized output, max
// and sum per head and key chunk; attn_combine finishes it).
// Threadgroup = (kv head kh, key chunk c), NSG simdgroups. Rows of the matrix products are the G
// query heads of kh (G <= 8), padded with zero rows to QB. The whole query (QB x 256, half, scaled)
// sits in threadgroup memory for the chunk. Per tile of 32 keys: K (32 x 256) to half, S = Q K^T in
// one product over all 256 dims, one thread per row runs the online softmax and writes P in half,
// the output accumulator (QB x 256, float) is rescaled by its rows' correction, V (32 x 256) to half
// over K's space, O += P V in one product.
// The accumulator's element-to-row mapping is not documented, so it is read once at the start: a
// table of row numbers is loaded into an accumulator of the same type.
// Threadgroup memory: QB*716 + 16384 bytes, rounded up to 16 (27840 for QB = 16).
// PSM: the softmax of a tile runs on all threads (NT / QB lanes per row, reductions by simdgroup
// shuffles) instead of one thread per row (round 28; variants 4 and 5)
template <uint QB, uint NSG, bool PSM>
kernel void attn_dmpp(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                      device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                      device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                      device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], threadgroup uchar* sm [[threadgroup(0)]]) {
    constexpr uint HD = 256, KB = 32, NT = 32 * NSG;
    const uint kh = tg.x, c = tg.y, G = a.nh / a.nkv, nchs = s.y_stride;
    if (c >= nchs) return;
    const uint t0 = c * a.chunk;
    if (t0 >= a.T) return;
    const uint tend = min(a.T, t0 + a.chunk);
    threadgroup half* Qs = (threadgroup half*)sm;                 // [QB rows][256]
    threadgroup half* KVs = Qs + QB * HD;                          // [32 keys][256]   16 KiB
    threadgroup float* Sf = (threadgroup float*)(KVs + KB * HD);   // [QB rows][32]
    threadgroup half* Ps = (threadgroup half*)(Sf + QB * KB);      // [QB rows][32]
    threadgroup float* rm = (threadgroup float*)(Ps + QB * KB);    // max, sum, correction per row
    threadgroup float* rl = rm + QB;
    threadgroup float* ra = rl + QB;

    using namespace mpp::tensor_ops;
    constexpr auto dS = matmul2d_descriptor(QB, KB, HD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(QB, HD, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<NSG>> opS;
    matmul2d<dO, execution_simdgroups<NSG>> opO;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(Qs, dextents<int32_t, 2>(HD, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(KVs, dextents<int32_t, 2>(HD, KB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(KVs, dextents<int32_t, 2>(HD, KB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(KB, QB));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Sf, dextents<int32_t, 2>(KB, QB));
    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto O = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto RowO = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    {   // row number of each accumulator element
        threadgroup float* Rf = (threadgroup float*)sm;  // [QB rows][256] floats, over Qs and KVs
        for (uint e = tid; e < QB * HD; e += NT) Rf[e] = float(e / HD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(Rf, dextents<int32_t, 2>(HD, QB));
        RowO.load(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < O.get_capacity(); ++i)
        if (O.is_valid_element(i)) O[i] = 0.0f;
    for (uint e = tid; e < QB * HD; e += NT) {  // the query, scaled, in half; rows past G are zero
        const uint r = e / HD, d = e - r * HD;
        const float v = r < G ? q[ulong(kh * G + r) * a.q_stride + d] * a.scale : 0.0f;
        Qs[e] = half(clamp(v, -65000.0f, 65000.0f));
    }
    if (tid < QB) { rm[tid] = -INFINITY; rl[tid] = 0.0f; ra[tid] = 1.0f; }
    for (uint kt0 = t0; kt0 < tend; kt0 += KB) {
        for (uint e = tid; e < KB * HD / 8; e += NT) {  // K tile: 32 keys x 256 dims, 8 per copy
            const uint j = e / (HD / 8), p = e % (HD / 8), t = kt0 + j;
            threadgroup half* d = KVs + j * HD + p * 8;
            if (t < tend) {
                const ulong row = ulong(t) * a.nkv + kh;
                attd_q8_to_half(kc + row * HD + p * 8, ks[row], d);
            } else {
                for (uint i = 0; i < 8; ++i) d[i] = half(0.0f);
            }
        }
        for (uint16_t i = 0; i < S.get_capacity(); ++i)
            if (S.is_valid_element(i)) S[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opS.run(tQ, tK, S);
        S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < KB * HD / 8; e += NT) {  // V tile over K's space (all products of K are done)
            const uint j = e / (HD / 8), p = e % (HD / 8), t = kt0 + j;
            threadgroup half* d = KVs + j * HD + p * 8;
            if (t < tend) {
                const ulong row = ulong(t) * a.nkv + kh;
                attd_q8_to_half(vc + row * HD + p * 8, vs[row], d);
            } else {
                for (uint i = 0; i < 8; ++i) d[i] = half(0.0f);
            }
        }
        if (PSM) {
            constexpr uint LPR = NT / QB, KPL = KB / LPR;  // lanes per row (a power of 2, at most 32), keys per lane
            const uint r = tid / LPR, l = tid % LPR;
            const uint tvis = r < G ? tend : 0u;
            float sv[KPL];
            float mx = -INFINITY;
            for (uint i = 0; i < KPL; ++i) {
                const uint j = l + i * LPR;
                sv[i] = kt0 + j < tvis ? Sf[r * KB + j] : -INFINITY;
                mx = max(mx, sv[i]);
            }
            for (uint o = LPR / 2; o > 0; o /= 2) mx = max(mx, simd_shuffle_xor(mx, ushort(o)));
            const float m0 = rm[r], mn = max(m0, mx);
            float alpha = 1.0f, sum = 0.0f;
            for (uint i = 0; i < KPL; ++i) {
                const uint j = l + i * LPR;
                const half ph = (mn == -INFINITY || sv[i] == -INFINITY) ? half(0.0f) : half(exp(sv[i] - mn));
                Ps[r * KB + j] = ph;
                sum += float(ph);  // the sum matches the half weights used for V
            }
            if (mn != -INFINITY) alpha = exp(m0 - mn);
            for (uint o = LPR / 2; o > 0; o /= 2) sum += simd_shuffle_xor(sum, ushort(o));
            if (l == 0) {
                if (mn != -INFINITY) rm[r] = mn;
                rl[r] = rl[r] * alpha + sum;
                ra[r] = alpha;
            }
        } else if (tid < QB) {
            const uint r = tid;
            const uint tvis = r < G ? tend : 0u;  // this row sees keys < tvis
            float mx = -INFINITY;
            for (uint j = 0; j < KB; ++j)
                if (kt0 + j < tvis) mx = max(mx, Sf[r * KB + j]);
            const float m0 = rm[r], mn = max(m0, mx);
            float alpha = 1.0f, sum = 0.0f;
            if (mn == -INFINITY) {
                for (uint j = 0; j < KB; ++j) Ps[r * KB + j] = half(0.0f);
            } else {
                alpha = exp(m0 - mn);
                for (uint j = 0; j < KB; ++j) {
                    const float p = kt0 + j < tvis ? exp(Sf[r * KB + j] - mn) : 0.0f;
                    const half ph = half(p);
                    Ps[r * KB + j] = ph;
                    sum += float(ph);  // the sum matches the half weights used for V
                }
                rm[r] = mn;
            }
            rl[r] = rl[r] * alpha + sum;
            ra[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < O.get_capacity(); ++i)
            if (O.is_valid_element(i)) O[i] *= ra[uint(RowO[i])];
        opO.run(tP, tV, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Of = (threadgroup float*)sm;  // [QB rows][256] staging over Qs and KVs
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(Of, dextents<int32_t, 2>(HD, QB));
    O.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < G * HD; e += NT) {
        const uint r = e / HD, d = e - r * HD;
        po[(ulong(kh * G + r) * nchs + c) * HD + d] = Of[e];
    }
    if (tid < G) {
        const ulong hc = ulong(kh * G + tid) * nchs + c;
        pml[hc * 2] = rm[tid];
        pml[hc * 2 + 1] = rl[tid];
    }
}

#ifndef QE_ATTD_VARIANT
#define QE_ATTD_VARIANT 1
#endif
#if QE_ATTD_VARIANT == 1
template [[host_name("attd16_256")]] kernel void attn_dmpp<16, 4, false>(
    device const float*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
#elif QE_ATTD_VARIANT == 2
template [[host_name("attd8_256")]] kernel void attn_dmpp<8, 4, false>(
    device const float*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
#elif QE_ATTD_VARIANT == 3
template [[host_name("attd16s8_256")]] kernel void attn_dmpp<16, 8, false>(
    device const float*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
#elif QE_ATTD_VARIANT == 4
template [[host_name("attd16s8p_256")]] kernel void attn_dmpp<16, 8, true>(
    device const float*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
#elif QE_ATTD_VARIANT == 5
template [[host_name("attd16p_256")]] kernel void attn_dmpp<16, 4, true>(
    device const float*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
#endif
