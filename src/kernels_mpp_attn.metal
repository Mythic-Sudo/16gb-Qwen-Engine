// Original code.
// Optional prompt attention on Metal 4 tensor operations (MetalPerformancePrimitives matmul2d).
// Appended to kernels.metal and compiled as its own library on the first request for an "attm_"
// kernel (--tensor-attn), apart from the tensor-op GEMM library, so a compile failure here leaves the
// GEMMs alone; the engine then keeps attn_mma. Not part of the CPU test shim.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Query rows for attm_256, in half, scaled by a.scale, laid out [kv head][token][8 rows][hd]: row g of
// kv head kh is query head kh * G + g, rows past G are zero. Grid by threads (hd, 8 * nkv, nt).
kernel void attm_qh(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]],
                    constant AttnArgs& a [[buffer(2)]], constant SeqArgs& s [[buffer(3)]],
                    uint3 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, r = gid.y, t = gid.z;
    if (d >= a.hd || r >= 8 * a.nkv || t >= s.nt) return;
    const uint kh = r / 8, g = r % 8, G = a.nh / a.nkv;
    const float v = g < G ? q[ulong(t) * s.x_stride + ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    qh[((ulong(kh) * s.nt + t) * 8 + g) * a.hd + d] = half(clamp(v, -65000.0f, 65000.0f));
}

// 8 bytes of int8 codes times a scale, into 8 halves of threadgroup memory
inline void attm_q8_to_half(device const char* src, float sc, threadgroup half* d) {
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

// Prompt attention pass 1 on tensor operations, same partials as attn_mma (unnormalized output, max,
// sum per token, head and key chunk), so attn_seq_combine finishes it.
// Threadgroup = (kv head kh, key chunk c, 8 query tokens), 8 simdgroups. Its 64 query rows are
// (token, head) pairs: row 8 * token + g. Per tile of 32 keys: S = Q K^T in four 64-dim slices
// (half inputs, float accumulator), S goes to threadgroup memory, one thread per row runs the online
// softmax (causal mask per token) and writes P in half, every thread rescales its part of the four
// 64 x 64 output accumulators by its rows' correction, then O += P V in four 64-dim slices.
// The accumulators' element-to-row mapping is not documented, so it is read once at the start: a
// table of row numbers is loaded into an accumulator of the same type.
// Threadgroup memory: 25600 bytes. HD = HDV = 256.
template <uint HD>
kernel void attn_mpp(device const half* qh [[buffer(0)]], device const char* kc [[buffer(1)]],
                     device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                     device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                     device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                     constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], threadgroup uchar* sm [[threadgroup(0)]]) {
    static_assert(HD == 256, "four 64-dim output slices");
    constexpr uint QB = 64, KB = 32, DS = 64, NS = HD / DS, NT = 256;
    const uint kh = tg.x, c = tg.y, G = a.nh / a.nkv, nchs = s.y_stride;
    const uint tokf = tg.z * 8;
    if (tokf >= s.nt || c >= nchs) return;  // uniform over the threadgroup
    const uint ntk = min(8u, s.nt - tokf);
    const uint t0 = c * a.chunk;
    const uint Tl = a.T + tokf + ntk - 1;  // keys seen by the last token here
    if (t0 >= Tl) return;
    const uint tend = min(Tl, t0 + a.chunk);
    threadgroup half* Qs = (threadgroup half*)sm;                 // [64 rows][64]     8 KiB
    threadgroup half* KVs = Qs + QB * DS;                          // [32 keys][64]     4 KiB
    threadgroup float* Sf = (threadgroup float*)(KVs + KB * DS);   // [64 rows][32]     8 KiB
    threadgroup half* Ps = (threadgroup half*)(Sf + QB * KB);      // [64 rows][32]     4 KiB
    threadgroup float* rm = (threadgroup float*)(Ps + QB * KB);    // max, sum, correction per row
    threadgroup float* rl = rm + QB;
    threadgroup float* ra = rl + QB;

    using namespace mpp::tensor_ops;
    constexpr auto dS = matmul2d_descriptor(QB, KB, DS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(QB, DS, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<8>> opS;
    matmul2d<dO, execution_simdgroups<8>> opO;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(Qs, dextents<int32_t, 2>(DS, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(KVs, dextents<int32_t, 2>(DS, KB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(KVs, dextents<int32_t, 2>(DS, KB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(KB, QB));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Sf, dextents<int32_t, 2>(KB, QB));
    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto O0 = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto O1 = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto O2 = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto O3 = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto RowO = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    {   // row number of each accumulator element
        threadgroup float* Rf = (threadgroup float*)sm;  // [64 rows][64], 16 KiB over Qs, KVs and Sf
        for (uint e = tid; e < QB * DS; e += NT) Rf[e] = float(e / DS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(Rf, dextents<int32_t, 2>(DS, QB));
        RowO.load(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < O0.get_capacity(); ++i)
        if (O0.is_valid_element(i)) { O0[i] = 0.0f; O1[i] = 0.0f; O2[i] = 0.0f; O3[i] = 0.0f; }
    if (tid < QB) { rm[tid] = -INFINITY; rl[tid] = 0.0f; ra[tid] = 1.0f; }
    device const half* qb = qh + (ulong(kh) * s.nt + tokf) * 8 * HD;
    for (uint kt0 = t0; kt0 < tend; kt0 += KB) {
        for (uint16_t i = 0; i < S.get_capacity(); ++i)
            if (S.is_valid_element(i)) S[i] = 0.0f;
        for (uint ds = 0; ds < NS; ++ds) {
            for (uint e = tid; e < QB * DS / 8; e += NT) {  // Q slice, 8 halves per copy
                const uint r = e / 8, p = e % 8;
                uint4 v = uint4(0);
                if (r / 8 < ntk) v = *((device const uint4*)(qb + ulong(r) * HD + ds * DS + p * 8));
                *((threadgroup uint4*)(Qs + r * DS + p * 8)) = v;
            }
            {   // K slice: 32 keys x 64 dims, 8 per thread
                const uint j = tid / 8, p = tid % 8, t = kt0 + j;
                threadgroup half* d = KVs + j * DS + p * 8;
                if (t < tend) {
                    const ulong row = ulong(t) * a.nkv + kh;
                    attm_q8_to_half(kc + row * HD + ds * DS + p * 8, ks[row], d);
                } else {
                    for (uint i = 0; i < 8; ++i) d[i] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opS.run(tQ, tK, S);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QB) {
            const uint r = tid, tl = r / 8, g = r % 8;
            const bool live = tl < ntk && g < G;
            const uint tvis = live ? min(tend, a.T + tokf + tl) : 0u;  // this row sees keys < tvis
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
        for (uint16_t i = 0; i < O0.get_capacity(); ++i) {
            if (!O0.is_valid_element(i)) continue;
            const float al = ra[uint(RowO[i])];
            O0[i] *= al; O1[i] *= al; O2[i] *= al; O3[i] *= al;
        }
        for (uint ds = 0; ds < NS; ++ds) {
            {   // V slice: 32 keys x 64 dims
                const uint j = tid / 8, p = tid % 8, t = kt0 + j;
                threadgroup half* d = KVs + j * DS + p * 8;
                if (t < tend) {
                    const ulong row = ulong(t) * a.nkv + kh;
                    attm_q8_to_half(vc + row * HD + ds * DS + p * 8, vs[row], d);
                } else {
                    for (uint i = 0; i < 8; ++i) d[i] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ds == 0) opO.run(tP, tV, O0);
            else if (ds == 1) opO.run(tP, tV, O1);
            else if (ds == 2) opO.run(tP, tV, O2);
            else opO.run(tP, tV, O3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* Of = (threadgroup float*)sm;  // [64 rows][64] staging, 16 KiB
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(Of, dextents<int32_t, 2>(DS, QB));
    for (uint ds = 0; ds < NS; ++ds) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ds == 0) O0.store(tO);
        else if (ds == 1) O1.store(tO);
        else if (ds == 2) O2.store(tO);
        else O3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < QB * DS; e += NT) {
            const uint r = e / DS, d = e - r * DS, tl = r / 8, g = r % 8, tok = tokf + tl;
            if (tl < ntk && g < G && t0 < a.T + tok)
                po[(ulong(tok) * a.nh * nchs + ulong(kh * G + g) * nchs + c) * HD + ds * DS + d] = Of[e];
        }
    }
    if (tid < QB) {
        const uint r = tid, tl = r / 8, g = r % 8, tok = tokf + tl;
        if (tl < ntk && g < G && t0 < a.T + tok) {
            const ulong hc = ulong(tok) * a.nh * nchs + ulong(kh * G + g) * nchs + c;
            pml[hc * 2] = rm[r];
            pml[hc * 2 + 1] = rl[r];
        }
    }
}

template [[host_name("attm_256")]] kernel void attn_mpp<256>(
    device const half*, device const char*, device const float*, device const char*, device const float*,
    device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, threadgroup uchar*);
