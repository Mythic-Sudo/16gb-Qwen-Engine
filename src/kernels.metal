// qe Metal kernels. Original code. Every kernel has a CPU reference in quant.cpp / reference.cpp
// and is checked against it by `qe-gpu test`.
//
// Quantized GEMV design (decode): rows are split into 32-element sub-blocks. Each simdgroup owns NR
// output rows; its 32 lanes walk the NR * (ncols/32) sub-blocks, so lanes stay busy even for narrow
// matrices (expert down-projections). Per-row partial sums are reduced with simd_sum.
#include <metal_stdlib>
using namespace metal;

// The format codebook tables are spliced in at the next line by tools/embed.py
#pragma QE_TABLES

constant float IQ4NL_V[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint rd16(device const uchar* p) { return uint(p[0]) | (uint(p[1]) << 8); }
static inline uint rd32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
static inline float rdh(device const uchar* p) { return float(as_type<half>(ushort(rd16(p)))); }
static inline uchar sign7(uint v) { return uchar(v | ((popcount(v) & 1u) << 7)); }
static inline float sg(uint s, int j) { return ((s >> j) & 1u) ? -1.0f : 1.0f; }
static inline float gb(ulong g, int i) { return float(uchar(g >> (8 * i))); }
static inline float gs(ulong g, int i) { return float(char(uchar(g >> (8 * i)))); }

// ---- per-format dot product of one 32-element sub-block `ib` of the block at `b` with x[0..31]
struct F32T { static constant constexpr int BYTES = 128; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        device const float* w = (device const float*)b; float s = 0;
        for (int j = 0; j < 32; ++j) s += w[j] * x[j]; return s; } };
struct F16T { static constant constexpr int BYTES = 64; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        device const half* w = (device const half*)b; float s = 0;
        for (int j = 0; j < 32; ++j) s += float(w[j]) * x[j]; return s; } };
struct BF16T { static constant constexpr int BYTES = 64; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        device const ushort* w = (device const ushort*)b; float s = 0;
        for (int j = 0; j < 32; ++j) s += as_type<float>(uint(w[j]) << 16) * x[j]; return s; } };
struct Q4_0T { static constant constexpr int BYTES = 18; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b); device const uchar* q = b + 2; float s = 0;
        for (int j = 0; j < 16; ++j) s += (float(q[j] & 15) - 8) * x[j] + (float(q[j] >> 4) - 8) * x[j + 16];
        return d * s; } };
struct Q4_1T { static constant constexpr int BYTES = 20; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b), m = rdh(b + 2); device const uchar* q = b + 4; float s = 0, sx = 0;
        for (int j = 0; j < 16; ++j) { s += float(q[j] & 15) * x[j] + float(q[j] >> 4) * x[j + 16]; sx += x[j] + x[j + 16]; }
        return d * s + m * sx; } };
struct Q5_0T { static constant constexpr int BYTES = 22; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b); uint qh = rd32(b + 2); device const uchar* q = b + 6; float s = 0;
        for (int j = 0; j < 16; ++j) {
            s += (float((q[j] & 15) | (((qh >> j) & 1u) << 4)) - 16) * x[j];
            s += (float((q[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16) * x[j + 16]; }
        return d * s; } };
struct Q5_1T { static constant constexpr int BYTES = 24; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b), m = rdh(b + 2); uint qh = rd32(b + 4); device const uchar* q = b + 8; float s = 0, sx = 0;
        for (int j = 0; j < 16; ++j) {
            s += float((q[j] & 15) | (((qh >> j) & 1u) << 4)) * x[j];
            s += float((q[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) * x[j + 16];
            sx += x[j] + x[j + 16]; }
        return d * s + m * sx; } };
struct Q8_0T { static constant constexpr int BYTES = 34; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b); device const char* q = (device const char*)(b + 2); float s = 0;
        for (int j = 0; j < 32; ++j) s += float(q[j]) * x[j];
        return d * s; } };
struct IQ4_NLT { static constant constexpr int BYTES = 18; static constant constexpr int SUBS = 1;
    static float dot(device const uchar* b, int, device const float* x) {
        float d = rdh(b); device const uchar* q = b + 2; float s = 0;
        for (int j = 0; j < 16; ++j) s += IQ4NL_V[q[j] & 15] * x[j] + IQ4NL_V[q[j] >> 4] * x[j + 16];
        return d * s; } };

struct Q2_KT { static constant constexpr int BYTES = 84; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        int h = ib >> 2, sh = 2 * (ib & 3);
        float d = rdh(b + 80), dmin = rdh(b + 82);
        device const uchar* q = b + 16 + 32 * h;
        float acc = 0;
        for (int p = 0; p < 2; ++p) {
            uchar sc = b[h * 8 + (ib & 3) * 2 + p];
            float s = 0, sx = 0;
            for (int l = 0; l < 16; ++l) { s += float((q[l + 16 * p] >> sh) & 3) * x[16 * p + l]; sx += x[16 * p + l]; }
            acc += d * float(sc & 15) * s - dmin * float(sc >> 4) * sx;
        }
        return acc; } };
struct Q3_KT { static constant constexpr int BYTES = 110; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        int h = ib >> 2, sh = 2 * (ib & 3);
        device const uchar* hm = b;
        device const uchar* q = b + 32 + 32 * h;
        device const uchar* sb = b + 96;
        float d = rdh(b + 108);
        uint m = 1u << (h * 4 + (ib & 3));
        float acc = 0;
        for (int p = 0; p < 2; ++p) {
            int i = h * 8 + (ib & 3) * 2 + p;
            int lo = i < 8 ? (sb[i] & 15) : (sb[i - 8] >> 4);
            int hi = (sb[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
            float dl = d * float((lo | (hi << 4)) - 32);
            float s = 0;
            for (int l = 0; l < 16; ++l) {
                int idx = l + 16 * p;
                int v = int((q[idx] >> sh) & 3) - ((hm[idx] & m) ? 0 : 4);
                s += float(v) * x[16 * p + l];
            }
            acc += dl * s;
        }
        return acc; } };
static inline void k_sm(int j, device const uchar* s, thread int& sc, thread int& mn) {
    if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
struct Q4_KT { static constant constexpr int BYTES = 144; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b), dmin = rdh(b + 2);
        int sc, mn; k_sm(ib, b + 4, sc, mn);
        device const uchar* q = b + 16 + 32 * (ib >> 1);
        int shift = (ib & 1) * 4;
        float s = 0, sx = 0;
        for (int l = 0; l < 32; ++l) { s += float((q[l] >> shift) & 15) * x[l]; sx += x[l]; }
        return d * float(sc) * s - dmin * float(mn) * sx; } };
struct Q5_KT { static constant constexpr int BYTES = 176; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b), dmin = rdh(b + 2);
        int sc, mn; k_sm(ib, b + 4, sc, mn);
        device const uchar* qh = b + 16;
        device const uchar* q = b + 48 + 32 * (ib >> 1);
        int shift = (ib & 1) * 4;
        float s = 0, sx = 0;
        for (int l = 0; l < 32; ++l) {
            s += float(((q[l] >> shift) & 15) | (((qh[l] >> ib) & 1) << 4)) * x[l];
            sx += x[l]; }
        return d * float(sc) * s - dmin * float(mn) * sx; } };
struct Q6_KT { static constant constexpr int BYTES = 210; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        int h = ib >> 2, qt = ib & 3;
        device const uchar* ql = b + 64 * h + ((qt & 1) ? 32 : 0);
        device const uchar* qh = b + 128 + 32 * h;
        device const char* sc = (device const char*)(b + 192 + 8 * h);
        float d = rdh(b + 208);
        int nsh = (qt >> 1) * 4, hsh = 2 * qt;
        float acc = 0;
        for (int g = 0; g < 2; ++g) {
            float s = 0;
            for (int l = 16 * g; l < 16 * g + 16; ++l)
                s += float(int(((ql[l] >> nsh) & 15) | (((qh[l] >> hsh) & 3) << 4)) - 32) * x[l];
            acc += float(sc[g + 2 * qt]) * s;
        }
        return d * acc; } };

struct IQ2_XXST { static constant constexpr int BYTES = 66; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        device const uchar* q = b + 2 + 8 * ib;
        uint aux = rd32(q + 4);
        float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        float s = 0;
        for (int l = 0; l < 4; ++l) {
            ulong g = QE_IQ2XXS_GRID[q[l]];
            uint sn = sign7((aux >> (7 * l)) & 127u);
            for (int j = 0; j < 8; ++j) s += gb(g, j) * sg(sn, j) * x[8 * l + j];
        }
        return db * s; } };
struct IQ2_XST { static constant constexpr int BYTES = 74; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        uchar sc = b[66 + ib];
        float acc = 0;
        for (int l = 0; l < 4; ++l) {
            uint v = rd16(b + 2 + 2 * (4 * ib + l));
            ulong g = QE_IQ2XS_GRID[v & 511u];
            uint sn = sign7(v >> 9);
            float s = 0;
            for (int j = 0; j < 8; ++j) s += gb(g, j) * sg(sn, j) * x[8 * l + j];
            acc += (0.5f + float(l < 2 ? (sc & 15) : (sc >> 4))) * s;
        }
        return d * 0.25f * acc; } };
struct IQ2_ST { static constant constexpr int BYTES = 82; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        uchar sc = b[74 + ib], qh = b[66 + ib];
        float acc = 0;
        for (int l = 0; l < 4; ++l) {
            uint idx = uint(b[2 + 4 * ib + l]) | (uint((qh >> (2 * l)) & 3) << 8);
            ulong g = QE_IQ2S_GRID[idx];
            uint sn = b[34 + 4 * ib + l];
            float s = 0;
            for (int j = 0; j < 8; ++j) s += gb(g, j) * sg(sn, j) * x[8 * l + j];
            acc += (0.5f + float(l < 2 ? (sc & 15) : (sc >> 4))) * s;
        }
        return d * 0.25f * acc; } };
struct IQ3_XXST { static constant constexpr int BYTES = 98; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        device const uchar* qs = b + 2 + 8 * ib;
        uint aux = rd32(b + 66 + 4 * ib);
        float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        float s = 0;
        for (int l = 0; l < 4; ++l) {
            uint sn = sign7((aux >> (7 * l)) & 127u);
            uint g0 = QE_IQ3XXS_GRID[qs[2 * l]], g1 = QE_IQ3XXS_GRID[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) s += gb(g0, j) * sg(sn, j) * x[8 * l + j];
            for (int j = 0; j < 4; ++j) s += gb(g1, j) * sg(sn, j + 4) * x[8 * l + 4 + j];
        }
        return db * s; } };
struct IQ3_ST { static constant constexpr int BYTES = 110; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        device const uchar* qs = b + 2 + 8 * ib;
        uchar qh = b[66 + ib];
        device const uchar* sn = b + 74 + 4 * ib;
        uchar scb = b[106 + ib / 2];
        int nib = (ib & 1) ? (scb >> 4) : (scb & 15);
        float s = 0;
        for (int l = 0; l < 4; ++l) {
            uint i0 = uint(qs[2 * l]) | (uint((qh >> (2 * l)) & 1) << 8);
            uint i1 = uint(qs[2 * l + 1]) | (uint((qh >> (2 * l + 1)) & 1) << 8);
            uint g0 = QE_IQ3S_GRID[i0], g1 = QE_IQ3S_GRID[i1];
            for (int j = 0; j < 4; ++j) s += gb(g0, j) * sg(sn[l], j) * x[8 * l + j];
            for (int j = 0; j < 4; ++j) s += gb(g1, j) * sg(sn[l], j + 4) * x[8 * l + 4 + j];
        }
        return d * float(1 + 2 * nib) * s; } };
struct IQ4_XST { static constant constexpr int BYTES = 136; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        uint sh = rd16(b + 2);
        int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3) << 4);
        device const uchar* q = b + 8 + 16 * ib;
        float s = 0;
        for (int j = 0; j < 16; ++j) s += IQ4NL_V[q[j] & 15] * x[j] + IQ4NL_V[q[j] >> 4] * x[j + 16];
        return d * float(ls - 32) * s; } };
struct IQ1_ST { static constant constexpr int BYTES = 50; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        float d = rdh(b);
        uint h = rd16(b + 34 + 2 * ib);
        float dl = d * float(2 * ((h >> 12) & 7) + 1);
        float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        float s = 0;
        for (int l = 0; l < 4; ++l) {
            ulong g = QE_IQ1S_GRID[uint(b[2 + 4 * ib + l]) | (((h >> (3 * l)) & 7u) << 8)];
            for (int j = 0; j < 8; ++j) s += (gs(g, j) + delta) * x[8 * l + j];
        }
        return dl * s; } };
struct IQ1_MT { static constant constexpr int BYTES = 56; static constant constexpr int SUBS = 8;
    static float dot(device const uchar* b, int ib, device const float* x) {
        uint sc0 = rd16(b + 48), sc1 = rd16(b + 50), sc2 = rd16(b + 52), sc3 = rd16(b + 54);
        ushort db = ushort((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        float d = float(as_type<half>(db));
        uint sc = rd16(b + 48 + 2 * (ib / 2));
        float dl0 = d * float(2 * ((sc >> (6 * (ib & 1))) & 7) + 1);
        float dl1 = d * float(2 * ((sc >> (6 * (ib & 1) + 3)) & 7) + 1);
        float acc = 0;
        for (int l = 0; l < 4; ++l) {
            uchar hb = b[32 + 2 * ib + l / 2];
            uint hi = (l & 1) ? (hb >> 4) : (hb & 15);
            ulong g = QE_IQ1S_GRID[uint(b[4 * ib + l]) | ((hi & 7u) << 8)];
            float delta = (hi & 8u) ? -0.125f : 0.125f;
            float s = 0;
            for (int j = 0; j < 8; ++j) s += (gs(g, j) + delta) * x[8 * l + j];
            acc += (l < 2 ? dl0 : dl1) * s;
        }
        return acc; } };

struct GemvArgs {
    uint nrows;      // output rows
    uint ncols;      // input length (multiple of 32)
    ulong row_bytes; // bytes per weight row
    ulong w_stride;  // bytes between consecutive matrices (MoE: unused, offsets buffer used instead)
    uint x_stride;   // floats between input vectors of consecutive matrices (0 = shared input)
    uint y_stride;   // floats between outputs of consecutive matrices
};

// y[z][r] = dot(W_z row r, x_z); z = grid z (batch of matrices; 1 for plain GEMV).
// offs: per-z byte offset of W_z inside `w` (lets MoE experts live anywhere in a cache buffer).
template <typename T, int NR>
kernel void gemv(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                 device const ulong* offs [[buffer(4)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint z = tg.z;
    const uint row0 = (tg.x * sgs + sg_id) * NR;
    if (row0 >= a.nrows) return;
    device const uchar* wz = w + offs[z];
    device const float* xz = x + z * a.x_stride;
    const uint nsub = a.ncols / 32;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint s = lane; s < nsub * NR; s += 32) {
        uint r = s / nsub, sb = s - r * nsub;
        if (row0 + r >= a.nrows) continue;
        device const uchar* rowp = wz + ulong(row0 + r) * a.row_bytes;
        uint blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
        acc[r] += T::dot(rowp + ulong(blk) * T::BYTES, int(ib), xz + sb * 32);
    }
    for (int r = 0; r < NR; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.nrows) y[z * a.y_stride + row0 + r] = v;
    }
}

#define QE_GEMV(T, name) \
    template [[host_name("gemv_" name)]] kernel void gemv<T, 4>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        uint3, uint, uint, uint);

QE_GEMV(F32T, "f32")
QE_GEMV(F16T, "f16")
QE_GEMV(BF16T, "bf16")
QE_GEMV(Q4_0T, "q4_0")
QE_GEMV(Q4_1T, "q4_1")
QE_GEMV(Q5_0T, "q5_0")
QE_GEMV(Q5_1T, "q5_1")
QE_GEMV(Q8_0T, "q8_0")
QE_GEMV(IQ4_NLT, "iq4_nl")
QE_GEMV(Q2_KT, "q2_k")
QE_GEMV(Q3_KT, "q3_k")
QE_GEMV(Q4_KT, "q4_k")
QE_GEMV(Q5_KT, "q5_k")
QE_GEMV(Q6_KT, "q6_k")
QE_GEMV(IQ2_XXST, "iq2_xxs")
QE_GEMV(IQ2_XST, "iq2_xs")
QE_GEMV(IQ2_ST, "iq2_s")
QE_GEMV(IQ3_XXST, "iq3_xxs")
QE_GEMV(IQ3_ST, "iq3_s")
QE_GEMV(IQ4_XST, "iq4_xs")
QE_GEMV(IQ1_ST, "iq1_s")
QE_GEMV(IQ1_MT, "iq1_m")

// ---------------------------------------------------------------- grouped multi-token GEMM (prefill)
// Group g = one weight matrix (byte offset offs[g]) applied to grp[g].y input rows. Row t of the
// group reads x row xi[grp[g].x + t] and writes y row yi[grp[g].x + t] (x_stride / y_stride floats
// per row). Each simdgroup owns NR weight rows and walks the group's tokens, so the weight bytes
// come from device memory once per threadgroup and from cache for the other tokens. Dense layers
// use one group over the whole prompt chunk; MoE layers use one group per expert in the chunk.
template <typename T, int NR>
kernel void gemm_grp(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                     device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                     device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint g = tg.z;
    const uint row0 = (tg.x * sgs + sg_id) * NR;
    if (row0 >= a.nrows) return;
    device const uchar* wz = w + offs[g];
    const uint nsub = a.ncols / 32;
    const uint2 gr = grp[g];
    for (uint t = 0; t < gr.y; ++t) {
        device const float* xz = x + ulong(xi[gr.x + t]) * a.x_stride;
        float acc[NR];
        for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
        for (uint s = lane; s < nsub * NR; s += 32) {
            uint r = s / nsub, sb = s - r * nsub;
            if (row0 + r >= a.nrows) continue;
            device const uchar* rowp = wz + ulong(row0 + r) * a.row_bytes;
            uint blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
            acc[r] += T::dot(rowp + ulong(blk) * T::BYTES, int(ib), xz + sb * 32);
        }
        device float* yz = y + ulong(yi[gr.x + t]) * a.y_stride;
        for (int r = 0; r < NR; ++r) {
            float v = simd_sum(acc[r]);
            if (lane == 0 && row0 + r < a.nrows) yz[row0 + r] = v;
        }
    }
}

#define QE_GEMM(T, name) \
    template [[host_name("gemm_" name)]] kernel void gemm_grp<T, 4>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, uint, uint);

QE_GEMM(F32T, "f32")
QE_GEMM(F16T, "f16")
QE_GEMM(BF16T, "bf16")
QE_GEMM(Q4_0T, "q4_0")
QE_GEMM(Q4_1T, "q4_1")
QE_GEMM(Q5_0T, "q5_0")
QE_GEMM(Q5_1T, "q5_1")
QE_GEMM(Q8_0T, "q8_0")
QE_GEMM(IQ4_NLT, "iq4_nl")
QE_GEMM(Q2_KT, "q2_k")
QE_GEMM(Q3_KT, "q3_k")
QE_GEMM(Q4_KT, "q4_k")
QE_GEMM(Q5_KT, "q5_k")
QE_GEMM(Q6_KT, "q6_k")
QE_GEMM(IQ2_XXST, "iq2_xxs")
QE_GEMM(IQ2_XST, "iq2_xs")
QE_GEMM(IQ2_ST, "iq2_s")
QE_GEMM(IQ3_XXST, "iq3_xxs")
QE_GEMM(IQ3_ST, "iq3_s")
QE_GEMM(IQ4_XST, "iq4_xs")
QE_GEMM(IQ1_ST, "iq1_s")
QE_GEMM(IQ1_MT, "iq1_m")

// ---------------------------------------------------------------- IQ4_XS fast GEMV (decode path)
// Differences from the generic gemv: each lane loads its 32-float input sub-block once into
// registers and reuses it for every row it owns; the 16 weight bytes come in as two 8-byte loads;
// the 16-entry codebook sits in threadgroup memory. When a row has fewer than 32 sub-blocks
// (e.g. 512-wide expert down projections) the simdgroup splits into row groups so no lane idles.
// Requirements (host checks): ncols % 256 == 0, weight offsets 8-byte aligned.
template <int NR>
static inline void iq4xs_lane(device const uchar* wz, device const float* xz, uint row0, uint nrows, ulong row_bytes,
                              uint ncols, uint lane, threadgroup const float* kv, thread float* acc) {
    const uint nsub = ncols / 32;
    uint rg = 1;
    while (rg * 2 <= uint(NR) && nsub * rg * 2 <= 32) rg *= 2;
    const uint rpg = uint(NR) / rg;
    const uint g = rg > 1 ? lane / nsub : 0;
    const uint l0 = rg > 1 ? lane - g * nsub : lane;
    const uint step = rg > 1 ? nsub : 32;
    if (g >= rg) return;
    for (uint sb = l0; sb < nsub; sb += step) {
        float xs[32];
        device const float* xp = xz + sb * 32;
        for (int i = 0; i < 32; ++i) xs[i] = xp[i];
        const uint blk = sb >> 3, ib = sb & 7;
        for (uint rr = 0; rr < rpg; ++rr) {
            const uint r = g * rpg + rr;
            if (row0 + r >= nrows) break;
            device const uchar* b = wz + ulong(row0 + r) * row_bytes + ulong(blk) * 136;
            const float d = rdh(b);
            const uint sh = rd16(b + 2);
            const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3) << 4);
            device const uint2* q2 = (device const uint2*)(b + 8 + 16 * ib);
            const uint2 qa = q2[0], qb = q2[1];
            const uint w[4] = {qa.x, qa.y, qb.x, qb.y};
            float s = 0;
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) {
                    const uint v = (w[k] >> (8 * j)) & 255u;
                    s += kv[v & 15u] * xs[4 * k + j] + kv[v >> 4] * xs[4 * k + j + 16];
                }
            acc[r] += d * float(ls - 32) * s;
        }
    }
}

template <int NR>
kernel void gemv_iq4xs_fast(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                            device const ulong* offs [[buffer(4)]], threadgroup float* kv [[threadgroup(0)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sgs [[simdgroups_per_threadgroup]]) {
    if (tid < 16) kv[tid] = IQ4NL_V[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint z = tg.z;
    const uint row0 = (tg.x * sgs + sg_id) * NR;
    if (row0 >= a.nrows) return;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    iq4xs_lane<NR>(w + offs[z], x + z * a.x_stride, row0, a.nrows, a.row_bytes, a.ncols, lane, kv, acc);
    for (int r = 0; r < NR; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.nrows) y[z * a.y_stride + row0 + r] = v;
    }
}

#define QE_GEMV_IQ4XS(NR) \
    template [[host_name("gemv_iq4_xs_fast_r" #NR)]] kernel void gemv_iq4xs_fast<NR>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        threadgroup float*, uint3, uint, uint, uint, uint);
QE_GEMV_IQ4XS(4)
QE_GEMV_IQ4XS(8)

// ---------------------------------------------------------------- Q6_K fast GEMV (decode path)
// The generic gemv gives each lane one 32-value sub-block of a Q6_K block, so four lanes re-read the
// same high-bit bytes and every weight byte is a separate load. Here 16 lanes share a block (two
// blocks per simdgroup step): lane (h, l4) of the block takes positions l4..l4+3 of half h, loads
// 4 low-bit bytes at l and at l+32 and 4 high-bit bytes once (32-bit loads), and produces the 16
// values y[l], y[l+32], y[l+64], y[l+96] those bytes encode (format layout: ql low/high nibbles,
// qh 2-bit pairs, scales[l/16 + 0,2,4,6]). x is read once per block and reused for NR rows.
// Requirements (host checks): ncols % 256 == 0, weight offsets even (blocks are 210 bytes).
static inline uint ld32h(device const uchar* p) {
    device const ushort* u = (device const ushort*)p;
    return uint(u[0]) | (uint(u[1]) << 16);
}
template <int NR>
static inline void q6k_lane(device const uchar* wz, device const float* xz, uint row0, uint nrows, ulong row_bytes,
                            uint ncols, uint lane, thread float* acc) {
    const uint nblk = ncols / 256;
    const uint bo = lane >> 4, il = lane & 15, h = il >> 3, l4 = (il & 7) * 4, is = l4 >> 4;
    for (uint blk = bo; blk < nblk; blk += 2) {
        device const float* xb = xz + blk * 256 + 128 * h + l4;
        float x0[4], x1[4], x2[4], x3[4];
        for (int k = 0; k < 4; ++k) { x0[k] = xb[k]; x1[k] = xb[32 + k]; x2[k] = xb[64 + k]; x3[k] = xb[96 + k]; }
        for (int r = 0; r < NR; ++r) {
            if (row0 + r >= nrows) break;
            device const uchar* b = wz + ulong(row0 + r) * row_bytes + ulong(blk) * 210;
            const uint qa = ld32h(b + 64 * h + l4), qb = ld32h(b + 64 * h + 32 + l4), qh = ld32h(b + 128 + 32 * h + l4);
            device const char* sc = (device const char*)(b + 192 + 8 * h + is);
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < 4; ++k) {
                const uint a8 = (qa >> (8 * k)) & 255u, b8 = (qb >> (8 * k)) & 255u, h8 = (qh >> (8 * k)) & 255u;
                s0 += float(int((a8 & 15u) | ((h8 & 3u) << 4)) - 32) * x0[k];
                s1 += float(int((b8 & 15u) | (((h8 >> 2) & 3u) << 4)) - 32) * x1[k];
                s2 += float(int((a8 >> 4) | (((h8 >> 4) & 3u) << 4)) - 32) * x2[k];
                s3 += float(int((b8 >> 4) | ((h8 >> 6) << 4)) - 32) * x3[k];
            }
            acc[r] += rdh(b + 208) * (float(sc[0]) * s0 + float(sc[2]) * s1 + float(sc[4]) * s2 + float(sc[6]) * s3);
        }
    }
}

template <int NR>
kernel void gemv_q6k_fast(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                          device const ulong* offs [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint z = tg.z;
    const uint row0 = (tg.x * sgs + sg_id) * NR;
    if (row0 >= a.nrows) return;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    q6k_lane<NR>(w + offs[z], x + z * a.x_stride, row0, a.nrows, a.row_bytes, a.ncols, lane, acc);
    for (int r = 0; r < NR; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.nrows) y[z * a.y_stride + row0 + r] = v;
    }
}
#define QE_GEMV_Q6K(NR) \
    template [[host_name("gemv_q6_k_fast_r" #NR)]] kernel void gemv_q6k_fast<NR>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        uint3, uint, uint, uint);
QE_GEMV_Q6K(2)
QE_GEMV_Q6K(4)

// ---------------------------------------------------------------- one row per simdgroup
// gemv<T, 1>: for matrices with few rows and long rows (router logits, gated-residual down
// projections, 256 x 2048 and 260 x 8192) four rows per simdgroup leave most of the GPU idle.
#define QE_GEMV1(T, name) \
    template [[host_name("gemv1_" name)]] kernel void gemv<T, 1>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        uint3, uint, uint, uint);
QE_GEMV1(F32T, "f32")
QE_GEMV1(F16T, "f16")
QE_GEMV1(BF16T, "bf16")
QE_GEMV1(Q8_0T, "q8_0")
QE_GEMV1(Q4_KT, "q4_k")
QE_GEMV1(Q5_KT, "q5_k")
QE_GEMV1(Q6_KT, "q6_k")
QE_GEMV1(IQ4_XST, "iq4_xs")
QE_GEMV1(IQ4_NLT, "iq4_nl")

// ---------------------------------------------------------------- small generic ops
// RMS norm: y = x / sqrt(mean(x^2) + eps) * w   (one threadgroup per row)
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], constant float& eps [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint tsz [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sgi [[simdgroup_index_in_threadgroup]], threadgroup float* part [[threadgroup(0)]]) {
    device const float* xr = x + ulong(row) * n;
    float s = 0;
    for (uint i = tid; i < n; i += tsz) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sgi] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float t = lane < (tsz + 31) / 32 ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(part[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tsz) y[ulong(row) * n + i] = xr[i] * scale * w[i];
}

// y = silu(g) * u
kernel void swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                   device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float v = g[i];
    y[i] = v / (1.0f + exp(-v)) * u[i];
}

// ================================================================ decode-layer kernels
// One token at a time, f32 activations. Each kernel keeps simd_* calls in uniform control flow
// and uses threadgroup memory only through [[threadgroup(0)]] arguments, so the same source runs
// on the CPU under tests/msl_shim (QE_SHIM_THREADS) for the correctness tests.

struct NormArgs { uint n; uint nrows; float eps; float add; uint has_w; uint stride; };  // stride: floats between rows
// y = x * rsqrt(mean(x^2) + eps) * (w + add). One simdgroup (32 threads) per row; also used per
// head (rows = heads, n = head_dim) for q/k norms and the delta-net output norm.
kernel void rms_norm_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device float* y [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float* xr = x + ulong(row) * a.stride;
    device float* yr = y + ulong(row) * a.stride;
    float s = 0;
    for (uint i = lane; i < a.n; i += 32) s += xr[i] * xr[i];
    s = simd_sum(s);
    const float sc = rsqrt(s / float(a.n) + a.eps);
    for (uint i = lane; i < a.n; i += 32) yr[i] = xr[i] * sc * (a.has_w ? w[i] + a.add : 1.0f);
}

// y = rmsnorm(x) * w * gate(z)  (delta-net output gate; weights not zero-centered)
// gate: sigmoid(z) when bit 1 of has_w is set (Qwen4-Exp), else silu(z)
kernel void rms_norm_gate(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device const float* z [[buffer(2)]], device float* y [[buffer(3)]],
                          constant NormArgs& a [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float* xr = x + ulong(row) * a.stride;
    float s = 0;
    for (uint i = lane; i < a.n; i += 32) s += xr[i] * xr[i];
    s = simd_sum(s);
    const float sc = rsqrt(s / float(a.n) + a.eps);
    for (uint i = lane; i < a.n; i += 32) {
        float zz = z[ulong(row) * a.stride + i];
        const float sg = 1.0f / (1.0f + exp(-zz));
        y[ulong(row) * a.stride + i] = xr[i] * sc * (w[i] + a.add) * ((a.has_w & 2u) ? sg : zz * sg);
    }
}

struct RopeArgs { uint nheads; uint hd; uint rd; uint neox; uint row_stride; };
// Rotary embedding on the first rd dims of each head. cs holds cos[rd/2] then sin[rd/2] for this
// position, computed on the host in double precision (large angles lose accuracy in float).
// row_stride: floats between heads (lets q be rotated inside a [q | gate] per-head layout).
kernel void rope(device float* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                 constant RopeArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, h = gid.y, half_rd = a.rd / 2;
    if (i >= half_rd || h >= a.nheads) return;
    device float* xh = x + ulong(h) * a.row_stride;
    const uint i0 = a.neox ? i : 2 * i, i1 = a.neox ? i + half_rd : 2 * i + 1;
    const float c = cs[i], s = cs[half_rd + i];
    const float x0 = xh[i0], x1 = xh[i1];
    xh[i0] = x0 * c - x1 * s;
    xh[i1] = x0 * s + x1 * c;
}

struct KvArgs { uint nkv; uint hd; uint hdv; uint pos; };
// Append one token to the 8-bit KV cache: per (token, kv head) absmax scale, round to nearest even.
// Grid: (nkv, 2) threadgroups of 32 threads; y = 0 stores K, y = 1 stores V.
kernel void kv_store_q8(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                        device char* kc [[buffer(2)]], device char* vc [[buffer(3)]],
                        device float* ks [[buffer(4)]], device float* vs [[buffer(5)]],
                        constant KvArgs& a [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x;
    const bool isv = tg.y == 1;
    const uint d = isv ? a.hdv : a.hd;
    device const float* src = (isv ? v : k) + ulong(h) * d;
    float m = 0;
    for (uint i = lane; i < d; i += 32) m = max(m, fabs(src[i]));
    m = simd_max(m);
    // exact IEEE division (fast-math division is approximate) so the cache matches the CPU quantizer bit for bit
    const float s = precise::divide(m, 127.0f), inv = s > 0 ? precise::divide(1.0f, s) : 0.0f;
    device char* dst = (isv ? vc : kc) + (ulong(a.pos) * a.nkv + h) * d;
    for (uint i = lane; i < d; i += 32) dst[i] = char(rint(src[i] * inv));
    if (lane == 0) (isv ? vs : ks)[ulong(a.pos) * a.nkv + h] = s;
}

struct AttnArgs { uint nh; uint nkv; uint hd; uint hdv; uint T; uint chunk; float scale; uint q_stride; };
// Split-K decode attention over the 8-bit cache, pass 1. One threadgroup (32 threads) per
// (kv head, chunk of keys); it serves all G = nh/nkv query heads of that kv head, so each K/V
// row is read once per token, not G times. Lanes split keys for the scores and split dims for
// the output. Writes unnormalized partial outputs plus (max, sum) per (head, chunk).
// Threadgroup memory: G*hd (queries) + G*chunk (probabilities) floats. G <= 16.
kernel void attn_decode_partial(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                                device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                                device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                                device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                threadgroup float* sm [[threadgroup(0)]]) {
    const uint kh = tg.x, c = tg.y, G = a.nh / a.nkv;
    const uint nch = (a.T + a.chunk - 1) / a.chunk;
    const uint t0 = c * a.chunk, t1 = min(a.T, t0 + a.chunk);
    threadgroup float* qs = sm;
    threadgroup float* ps = sm + G * a.hd;
    for (uint i = lane; i < G * a.hd; i += 32) {
        uint g = i / a.hd, d = i - g * a.hd;
        qs[i] = q[ulong(kh * G + g) * a.q_stride + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lmax[16];
    for (uint g = 0; g < 16; ++g) lmax[g] = -INFINITY;
    for (uint t = t0 + lane; t < t1; t += 32) {
        device const char* kr = kc + (ulong(t) * a.nkv + kh) * a.hd;
        float acc[16];
        for (uint g = 0; g < G; ++g) acc[g] = 0.0f;
        for (uint d = 0; d < a.hd; ++d) {
            const float kv = float(kr[d]);
            for (uint g = 0; g < G; ++g) acc[g] += qs[g * a.hd + d] * kv;
        }
        const float sk = ks[ulong(t) * a.nkv + kh] * a.scale;
        for (uint g = 0; g < G; ++g) {
            const float sc = acc[g] * sk;
            ps[g * a.chunk + (t - t0)] = sc;
            lmax[g] = max(lmax[g], sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < G; ++g) {
        const float m = simd_max(lmax[g]);
        float l = 0;
        for (uint t = t0 + lane; t < t1; t += 32) {
            const float p = exp(ps[g * a.chunk + (t - t0)] - m);
            ps[g * a.chunk + (t - t0)] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) {
            pml[(ulong(kh * G + g) * nch + c) * 2] = m;
            pml[(ulong(kh * G + g) * nch + c) * 2 + 1] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lane; d < a.hdv; d += 32) {
        float acc[16];
        for (uint g = 0; g < G; ++g) acc[g] = 0.0f;
        for (uint t = t0; t < t1; ++t) {
            const float vv = float(vc[(ulong(t) * a.nkv + kh) * a.hdv + d]) * vs[ulong(t) * a.nkv + kh];
            for (uint g = 0; g < G; ++g) acc[g] += ps[g * a.chunk + (t - t0)] * vv;
        }
        for (uint g = 0; g < G; ++g) po[(ulong(kh * G + g) * nch + c) * a.hdv + d] = acc[g];
    }
}

struct CombArgs { uint nh; uint hdv; uint nch; uint has_gate; uint gate_stride; };
// Pass 2: merge the chunks of each head (log-sum-exp rescale), then the optional output gate
// sigmoid(gate). Grid: (hdv, nh) threads.
kernel void attn_combine(device const float* po [[buffer(0)]], device const float* pml [[buffer(1)]],
                         device const float* gate [[buffer(2)]], device float* out [[buffer(3)]],
                         constant CombArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, h = gid.y;
    if (d >= a.hdv || h >= a.nh) return;
    float M = -INFINITY;
    for (uint c = 0; c < a.nch; ++c) M = max(M, pml[(ulong(h) * a.nch + c) * 2]);
    float L = 0, o = 0;
    for (uint c = 0; c < a.nch; ++c) {
        const float f = exp(pml[(ulong(h) * a.nch + c) * 2] - M);
        L += f * pml[(ulong(h) * a.nch + c) * 2 + 1];
        o += f * po[(ulong(h) * a.nch + c) * a.hdv + d];
    }
    o /= L;
    if (a.has_gate) {
        const float gv = gate[ulong(h) * a.gate_stride + d];
        o *= 1.0f / (1.0f + exp(-gv));
    }
    out[ulong(h) * a.hdv + d] = o;
}

struct DnArgs {
    uint nk; uint dk; uint nv; uint dv; uint kconv;
    uint layout;      // 0: flat [q|k|v] + separate z; 1: grouped per k head [q k v..]; 2: grouped [q k v.. z..]
    uint ba_grouped;  // beta/alpha rows: 0 flat [b..|a..], 1 per k head [b(ratio) a(ratio)]
    uint vhead_interleave;
    uint a_is_log;
    uint has_conv_bias;
};
// Reorders the input projection of a delta-net layer into conv channels [q | k | v] and the gate z.
// Grid: conv_dim + nv*dv threads. Not needed for layout 0 (then src is used directly).
kernel void dn_unpack(device const float* src [[buffer(0)]], device float* xo [[buffer(1)]], device float* zo [[buffer(2)]],
                      constant DnArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint ratio = a.nv / a.nk, qk = a.nk * a.dk, vd = a.nv * a.dv, conv_dim = 2 * qk + vd;
    if (i >= conv_dim + vd) return;
    const uint grp = 2 * a.dk + ratio * a.dv * (a.layout == 2 ? 2 : 1);
    uint g, off;
    if (i < qk) { g = i / a.dk; off = i % a.dk; }
    else if (i < 2 * qk) { g = (i - qk) / a.dk; off = a.dk + (i - qk) % a.dk; }
    else if (i < conv_dim) { g = (i - 2 * qk) / (ratio * a.dv); off = 2 * a.dk + (i - 2 * qk) % (ratio * a.dv); }
    else { g = (i - conv_dim) / (ratio * a.dv); off = 2 * a.dk + ratio * a.dv + (i - conv_dim) % (ratio * a.dv); }
    const float v = src[ulong(g) * grp + off];
    if (i < conv_dim) xo[i] = v;
    else if (a.layout == 2) zo[i - conv_dim] = v;
}

// Causal depthwise conv over the channels, then SiLU; shifts the state. One thread per channel.
// state: (kconv-1) x conv_dim, oldest first.
kernel void dn_conv(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                    device const float* cw [[buffer(2)]], device const float* cb [[buffer(3)]],
                    device float* y [[buffer(4)]], constant DnArgs& a [[buffer(5)]], uint ch [[thread_position_in_grid]]) {
    const uint conv_dim = 2 * a.nk * a.dk + a.nv * a.dv, K = a.kconv;
    if (ch >= conv_dim) return;
    float s = a.has_conv_bias ? cb[ch] : 0.0f;
    for (uint j = 0; j + 1 < K; ++j) s += cw[ulong(ch) * K + j] * state[ulong(j) * conv_dim + ch];
    const float xi = x[ch];
    s += cw[ulong(ch) * K + K - 1] * xi;
    for (uint j = 0; j + 2 < K; ++j) state[ulong(j) * conv_dim + ch] = state[ulong(j + 1) * conv_dim + ch];
    if (K > 1) state[ulong(K - 2) * conv_dim + ch] = xi;
    y[ch] = s / (1.0f + exp(-s));
}

// L2-normalize q and k per k head (rows 0..nk-1 are q, nk..2nk-1 are k); q also scaled by
// 1/sqrt(dk). One simdgroup per row, in place on the conv output.
kernel void dn_qk_norm(device float* y [[buffer(0)]], constant DnArgs& a [[buffer(1)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float* r = y + ulong(row) * a.dk;
    float s = 0;
    for (uint i = lane; i < a.dk; i += 32) s += r[i] * r[i];
    s = simd_sum(s);
    float sc = 1.0f / sqrt(s + 1e-6f);
    if (row < a.nk) sc *= 1.0f / sqrt(float(a.dk));
    for (uint i = lane; i < a.dk; i += 32) r[i] *= sc;
}

// Gated delta rule, one token. One thread per (state column j, v head h); each thread walks its
// column of S (dk entries, coalesced across threads):
//   g = A softplus(alpha + dt), S *= exp(g), delta = sigmoid(beta) (v - S^T k), S += k delta^T, o = S^T q
kernel void dn_step(device const float* y [[buffer(0)]], device const float* ba [[buffer(1)]],
                    device const float* A [[buffer(2)]], device const float* dt [[buffer(3)]],
                    device float* S [[buffer(4)]], device float* o [[buffer(5)]], constant DnArgs& a [[buffer(6)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, h = gid.y;
    if (j >= a.dv || h >= a.nv) return;
    const uint ratio = a.nv / a.nk;
    const uint kh = a.vhead_interleave ? h / ratio : h % a.nk;
    float braw, araw;
    if (a.ba_grouped) {
        const uint g = h / ratio, r = h % ratio;
        braw = ba[g * 2 * ratio + r];
        araw = ba[g * 2 * ratio + ratio + r];
    } else {
        braw = ba[h];
        araw = ba[a.nv + h];
    }
    const float Ah = a.a_is_log ? -exp(A[h]) : A[h];
    const float xa = araw + dt[h];
    const float sp = xa > 20.0f ? xa : log(1.0f + exp(xa));
    const float eg = exp(Ah * sp), beta = 1.0f / (1.0f + exp(-braw));
    device const float* q = y + ulong(kh) * a.dk;
    device const float* k = y + ulong(a.nk + kh) * a.dk;
    const float v = y[2 * a.nk * a.dk + ulong(h) * a.dv + j];
    device float* Sh = S + ulong(h) * a.dk * a.dv;
    float kv = 0;
    for (uint i = 0; i < a.dk; ++i) kv += Sh[ulong(i) * a.dv + j] * k[i];
    const float delta = beta * (v - eg * kv);
    float acc = 0;
    for (uint i = 0; i < a.dk; ++i) {
        const float s = Sh[ulong(i) * a.dv + j] * eg + k[i] * delta;
        Sh[ulong(i) * a.dv + j] = s;
        acc += s * q[i];
    }
    o[ulong(h) * a.dv + j] = acc;
}

struct TopkArgs { uint n; uint k; uint mode; };  // mode 0: softmax + renorm, 1: softmax, 2: sigmoid + renorm
// Router: probabilities over n experts (n <= 512), top-k (ties to the lower index), weights.
// One simdgroup.
// Shared body of the router kernels: one simdgroup handles one row of n logits.
// No thread array is indexed by a runtime value (a pick is cleared by a compare loop),
// and lane r keeps pick r in registers.
static inline void topk_row(device const float* lg, device int* ids, device float* wts,
                            constant TopkArgs& a, uint lane) {
    float p[16];
    float m = -INFINITY;
    for (uint j = 0; j < 16; ++j) {
        const uint e = lane + 32 * j;
        p[j] = e < a.n ? lg[e] : -INFINITY;
        m = max(m, p[j]);
    }
    if (a.mode == 2) {
        for (uint j = 0; j < 16; ++j) p[j] = lane + 32 * j < a.n ? 1.0f / (1.0f + exp(-p[j])) : -INFINITY;
    } else {
        m = simd_max(m);
        float sum = 0;
        for (uint j = 0; j < 16; ++j) { p[j] = lane + 32 * j < a.n ? exp(p[j] - m) : 0.0f; sum += p[j]; }
        sum = simd_sum(sum);
        for (uint j = 0; j < 16; ++j) p[j] = lane + 32 * j < a.n ? p[j] / sum : -INFINITY;
    }
    float tot = 0, my_val = 0;
    uint my_idx = 0;
    for (uint r = 0; r < a.k; ++r) {
        float best = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0; j < 16; ++j)
            if (p[j] > best) { best = p[j]; bi = lane + 32 * j; }  // j ascending: lowest index wins ties
        const float top = simd_max(best);
        const uint win = simd_min(best == top ? bi : 0xffffffffu);
        for (uint j = 0; j < 16; ++j)
            if (lane + 32 * j == win) p[j] = -INFINITY;
        if (lane == r) { my_val = top; my_idx = win; }
        tot += top;
    }
    if (lane < a.k) {
        ids[lane] = int(my_idx);
        wts[lane] = a.mode != 1 ? my_val / tot : my_val;
    }
}

kernel void router_topk(device const float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                        device float* wts [[buffer(2)]], constant TopkArgs& a [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]]) {
    topk_row(logits, ids, wts, a, lane);
}

// x += y * scale (residual add with optional weight)
// y[t*n + i] = x[t*xs + i] for i < n (gid.y = row): pulls a column block out of wider rows
struct RowCopyArgs { uint n; uint xs; };
kernel void copy_rows(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant RowCopyArgs& a [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.n) return;
    y[ulong(gid.y) * a.n + gid.x] = x[ulong(gid.y) * a.xs + gid.x];
}

// ================================================================ gated residual (qwen4exp hyper-connections)
// The n residual streams live on the device as H (n rows of d floats). Read for a sublayer:
//   xn_i = RMSNorm(H_i) * (w_i + add);  dw = W_down xn (scaled by dinv here);  r = silu(dw[roff..])
//   g = W_up r;  in = rinv * sum_i sigmoid(g_i) * xn_i;  write gate_i = 2 sigmoid(dw[woff + i])
// Post step after the sublayer: H_i += gate_i * out.
// Prompt chunks: grid y (or the row index of gr_norm) walks the tokens; dws = floats per token in dw.
struct GrArgs { uint d; uint n; uint R; uint roff; uint woff; uint has_w; float dinv; float rinv; float eps; float add; uint dws; };

// one simdgroup per (token, stream) row: xn row = H row normed, times the weight row of its stream
kernel void gr_norm(device const float* H [[buffer(0)]], device const float* w [[buffer(1)]], device float* xn [[buffer(2)]],
                    constant GrArgs& a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    device const float* h = H + ulong(row) * a.d;
    device const float* wr = w + ulong(row % a.n) * a.d;
    device float* y = xn + ulong(row) * a.d;
    float s = 0;
    for (uint i = lane; i < a.d; i += 32) s += h[i] * h[i];
    s = simd_sum(s);
    const float sc = rsqrt(s / float(a.d) + a.eps);
    for (uint i = lane; i < a.d; i += 32) y[i] = h[i] * sc * (wr[i] + a.add);
}

// threads 0..R-1: r = silu(dinv * dw[roff + j]); threads R..R+n-1: write gates
kernel void gr_gate(device const float* dw [[buffer(0)]], device float* r [[buffer(1)]], device float* wg [[buffer(2)]],
                    constant GrArgs& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    dw += ulong(gid.y) * a.dws;
    r += ulong(gid.y) * a.R;
    wg += ulong(gid.y) * a.n;
    if (i < a.R) {
        const float v = dw[a.roff + i] * a.dinv;
        r[i] = v / (1.0f + exp(-v));
    } else if (i < a.R + a.n) {
        const uint j = i - a.R;
        wg[j] = a.has_w ? 2.0f / (1.0f + exp(-dw[a.woff + j] * a.dinv)) : 1.0f;
    }
}

// in[k] = rinv * sum_i sigmoid(g[i*d + k]) * xn[i*d + k]
kernel void gr_mix(device const float* g [[buffer(0)]], device const float* xn [[buffer(1)]], device float* in [[buffer(2)]],
                   constant GrArgs& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint k = gid.x;
    if (k >= a.d) return;
    g += ulong(gid.y) * a.n * a.d;
    xn += ulong(gid.y) * a.n * a.d;
    in += ulong(gid.y) * a.d;
    float acc = 0;
    for (uint i = 0; i < a.n; ++i) {
        const ulong o = ulong(i) * a.d + k;
        acc += xn[o] / (1.0f + exp(-g[o]));
    }
    in[k] = acc * a.rinv;
}

// H[i*d + k] += wg[i] * t[k]
kernel void gr_post(device float* H [[buffer(0)]], device const float* wg [[buffer(1)]], device const float* t [[buffer(2)]],
                    constant GrArgs& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint idx = gid.x;
    if (idx >= a.n * a.d) return;
    H[ulong(gid.y) * a.n * a.d + idx] += wg[ulong(gid.y) * a.n + idx / a.d] * t[ulong(gid.y) * a.d + idx % a.d];
}

kernel void add_scaled(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                       constant float& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    x[i] += y[i] * s;
}

// ================================================================ forward-pass glue kernels
struct SwArgs { uint ff; uint gstride; uint n; };  // n = matrices * ff
// y[j*ff + r] = silu(g[j*gstride + r]) * u[j*gstride + r]  (gate/up per expert, separate or fused rows)
kernel void swiglu_s(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     device float* y [[buffer(2)]], constant SwArgs& a [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const uint j = i / a.ff, r = i - j * a.ff;
    const float v = g[ulong(j) * a.gstride + r];
    y[i] = v / (1.0f + exp(-v)) * u[ulong(j) * a.gstride + r];
}

struct MixArgs { uint d; uint k; uint accumulate; };
// out[i] (+)= sum_j w[j] * ys[j*d + i], experts summed in index order (same order as the CPU path)
kernel void moe_combine(device const float* ys [[buffer(0)]], device const float* w [[buffer(1)]],
                        device float* out [[buffer(2)]], constant MixArgs& a [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.d) return;
    float s = a.accumulate ? out[i] : 0.0f;
    for (uint j = 0; j < a.k; ++j) s += w[j] * ys[ulong(j) * a.d + i];
    out[i] = s;
}

// moe_combine with the expert rows in launch order: row perm[j] holds router position j, and the
// sum still runs over j in router order, so the result does not depend on the launch order
kernel void moe_combine_perm(device const float* ys [[buffer(0)]], device const float* w [[buffer(1)]],
                             device float* out [[buffer(2)]], constant MixArgs& a [[buffer(3)]],
                             device const uint* perm [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.d) return;
    float s = a.accumulate ? out[i] : 0.0f;
    for (uint j = 0; j < a.k; ++j) s += w[j] * ys[ulong(perm[j]) * a.d + i];
    out[i] = s;
}

// x[i] += y[i] * sigmoid(s[0])   (shared-expert gate computed on the device)
kernel void add_sig(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                    device const float* s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    x[i] += y[i] * (1.0f / (1.0f + exp(-s[0])));
}

// x[i] *= s
kernel void scale_f32(device float* x [[buffer(0)]], constant float& s [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[i] *= s;
}

// y[i] = x[i]
kernel void copy_f32(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i];
}

// ================================================================ prompt-chunk kernels (round 5)
// Each of these does for a whole prompt chunk what a decode kernel does for one token, in one
// launch, with the same arithmetic in the same order per token. Token t of the chunk is grid
// index y (or z) unless noted. They replace thousands of tiny launches per chunk.

struct SeqArgs { uint nt; uint x_stride; uint y_stride; uint pos0; };  // strides in floats per token

// dn_unpack for nt tokens: src rows x_stride apart; x rows conv_dim apart, z rows nv*dv apart.
kernel void dn_unpack_seq(device const float* src [[buffer(0)]], device float* xo [[buffer(1)]], device float* zo [[buffer(2)]],
                          constant DnArgs& a [[buffer(3)]], constant SeqArgs& s [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint ratio = a.nv / a.nk, qk = a.nk * a.dk, vd = a.nv * a.dv, conv_dim = 2 * qk + vd;
    const uint i = gid.x, t = gid.y;
    if (i >= conv_dim + (a.layout == 2 ? vd : 0) || t >= s.nt) return;
    const uint grp = 2 * a.dk + ratio * a.dv * (a.layout == 2 ? 2 : 1);
    uint g, off;
    if (i < qk) { g = i / a.dk; off = i % a.dk; }
    else if (i < 2 * qk) { g = (i - qk) / a.dk; off = a.dk + (i - qk) % a.dk; }
    else if (i < conv_dim) { g = (i - 2 * qk) / (ratio * a.dv); off = 2 * a.dk + (i - 2 * qk) % (ratio * a.dv); }
    else { g = (i - conv_dim) / (ratio * a.dv); off = 2 * a.dk + ratio * a.dv + (i - conv_dim) % (ratio * a.dv); }
    const float v = src[ulong(t) * s.x_stride + ulong(g) * grp + off];
    if (i < conv_dim) xo[ulong(t) * conv_dim + i] = v;
    else if (a.layout == 2) zo[ulong(t) * vd + i - conv_dim] = v;
}

// dn_conv over nt tokens. One thread per channel walks the tokens in order; the conv state stays
// in registers (kconv <= 9). In place is fine (x == y with equal strides): each thread reads its
// channel of token t before writing it.
kernel void dn_conv_seq(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                        device const float* cw [[buffer(2)]], device const float* cb [[buffer(3)]],
                        device float* y [[buffer(4)]], constant DnArgs& a [[buffer(5)]], constant SeqArgs& s [[buffer(6)]],
                        uint ch [[thread_position_in_grid]]) {
    const uint conv_dim = 2 * a.nk * a.dk + a.nv * a.dv, K = a.kconv;
    if (ch >= conv_dim) return;
    float st[8];
    for (uint j = 0; j + 1 < K; ++j) st[j] = state[ulong(j) * conv_dim + ch];
    for (uint t = 0; t < s.nt; ++t) {
        float sum = a.has_conv_bias ? cb[ch] : 0.0f;
        for (uint j = 0; j + 1 < K; ++j) sum += cw[ulong(ch) * K + j] * st[j];
        const float xi = x[ulong(t) * s.x_stride + ch];
        sum += cw[ulong(ch) * K + K - 1] * xi;
        for (uint j = 0; j + 2 < K; ++j) st[j] = st[j + 1];
        if (K > 1) st[K - 2] = xi;
        y[ulong(t) * s.y_stride + ch] = sum / (1.0f + exp(-sum));
    }
    for (uint j = 0; j + 1 < K; ++j) state[ulong(j) * conv_dim + ch] = st[j];
}

// dn_qk_norm for nt tokens: threadgroup = token * 2nk + row; token rows x_stride floats apart.
kernel void dn_qk_norm_seq(device float* y [[buffer(0)]], constant DnArgs& a [[buffer(1)]], constant SeqArgs& s [[buffer(2)]],
                           uint tgi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tgi / (2 * a.nk), row = tgi - t * (2 * a.nk);
    device float* r = y + ulong(t) * s.x_stride + ulong(row) * a.dk;
    float ss = 0;
    for (uint i = lane; i < a.dk; i += 32) ss += r[i] * r[i];
    ss = simd_sum(ss);
    float sc = 1.0f / sqrt(ss + 1e-6f);
    if (row < a.nk) sc *= 1.0f / sqrt(float(a.dk));
    for (uint i = lane; i < a.dk; i += 32) r[i] *= sc;
}

// Gated delta rule over nt tokens (the dn_step math, token after token). One threadgroup of 32
// threads per (block of 32 state columns, v head); the block's dk x 32 slice of S stays in
// threadgroup memory for the whole chunk, so S crosses device memory twice per chunk instead of
// twice per token. q and k of the current token are staged in threadgroup memory.
// y rows x_stride floats apart (conv output: q | k | v), ba rows 2*nv apart, o rows y_stride apart.
// Threadgroup memory: (32 + 2) * dk floats.
kernel void dn_scan(device const float* y [[buffer(0)]], device const float* ba [[buffer(1)]],
                    device const float* A [[buffer(2)]], device const float* dt [[buffer(3)]],
                    device float* S [[buffer(4)]], device float* o [[buffer(5)]], constant DnArgs& a [[buffer(6)]],
                    constant SeqArgs& s [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], threadgroup float* sm [[threadgroup(0)]]) {
    const uint h = tg.y, j = tg.x * 32 + lane;
    const bool act = j < a.dv;
    threadgroup float* Ss = sm;
    threadgroup float* qs = sm + 32 * a.dk;
    threadgroup float* ks = qs + a.dk;
    const uint ratio = a.nv / a.nk;
    const uint kh = a.vhead_interleave ? h / ratio : h % a.nk;
    const float Ah = a.a_is_log ? -exp(A[h]) : A[h];
    device float* Sh = S + ulong(h) * a.dk * a.dv;
    if (act)
        for (uint i = 0; i < a.dk; ++i) Ss[i * 32 + lane] = Sh[ulong(i) * a.dv + j];
    for (uint t = 0; t < s.nt; ++t) {
        device const float* yt = y + ulong(t) * s.x_stride;
        device const float* bat = ba + ulong(t) * 2 * a.nv;
        float braw, araw;
        if (a.ba_grouped) {
            const uint g = h / ratio, r = h % ratio;
            braw = bat[g * 2 * ratio + r];
            araw = bat[g * 2 * ratio + ratio + r];
        } else {
            braw = bat[h];
            araw = bat[a.nv + h];
        }
        const float xa = araw + dt[h];
        const float sp = xa > 20.0f ? xa : log(1.0f + exp(xa));
        const float eg = exp(Ah * sp), beta = 1.0f / (1.0f + exp(-braw));
        for (uint i = lane; i < a.dk; i += 32) {
            qs[i] = yt[ulong(kh) * a.dk + i];
            ks[i] = yt[ulong(a.nk + kh) * a.dk + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (act) {
            const float v = yt[2 * a.nk * a.dk + ulong(h) * a.dv + j];
            float kv = 0;
            for (uint i = 0; i < a.dk; ++i) kv += Ss[i * 32 + lane] * ks[i];
            const float delta = beta * (v - eg * kv);
            float acc = 0;
            for (uint i = 0; i < a.dk; ++i) {
                const float sv = Ss[i * 32 + lane] * eg + ks[i] * delta;
                Ss[i * 32 + lane] = sv;
                acc += sv * qs[i];
            }
            o[ulong(t) * s.y_stride + ulong(h) * a.dv + j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act)
        for (uint i = 0; i < a.dk; ++i) Sh[ulong(i) * a.dv + j] = Ss[i * 32 + lane];
}

// rope for nt tokens: gid.y = token * nheads + head; token rows x_stride floats apart; cs rows
// rd floats apart (per-token cos | sin).
kernel void rope_seq(device float* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                     constant RopeArgs& a [[buffer(2)]], constant SeqArgs& s [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, half_rd = a.rd / 2;
    const uint t = gid.y / a.nheads, h = gid.y - t * a.nheads;
    if (i >= half_rd || t >= s.nt) return;
    device float* xh = x + ulong(t) * s.x_stride + ulong(h) * a.row_stride;
    device const float* ct = cs + ulong(t) * a.rd;
    const uint i0 = a.neox ? i : 2 * i, i1 = a.neox ? i + half_rd : 2 * i + 1;
    const float c = ct[i], sn = ct[half_rd + i];
    const float x0 = xh[i0], x1 = xh[i1];
    xh[i0] = x0 * c - x1 * sn;
    xh[i1] = x0 * sn + x1 * c;
}

// kv_store_q8 for nt tokens at positions pos0.. : threadgroup (kv head, k|v, token).
kernel void kv_store_q8_seq(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device char* kc [[buffer(2)]], device char* vc [[buffer(3)]],
                            device float* ks [[buffer(4)]], device float* vs [[buffer(5)]],
                            constant KvArgs& a [[buffer(6)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.z, pos = a.pos + t;
    const bool isv = tg.y == 1;
    const uint d = isv ? a.hdv : a.hd;
    device const float* src = (isv ? v : k) + (ulong(t) * a.nkv + h) * d;
    float m = 0;
    for (uint i = lane; i < d; i += 32) m = max(m, fabs(src[i]));
    m = simd_max(m);
    // exact IEEE division (fast-math division is approximate) so the cache matches the CPU quantizer bit for bit
    const float sc = precise::divide(m, 127.0f), inv = sc > 0 ? precise::divide(1.0f, sc) : 0.0f;
    device char* dst = (isv ? vc : kc) + (ulong(pos) * a.nkv + h) * d;
    for (uint i = lane; i < d; i += 32) dst[i] = char(rint(src[i] * inv));
    if (lane == 0) (isv ? vs : ks)[ulong(pos) * a.nkv + h] = sc;
}

// Causal attention for nt query tokens at positions pos0.., pass 1. Like attn_decode_partial with
// a token axis: threadgroup (kv head, key chunk, token); token t sees keys 0..pos0+t. Chunks past
// a token's last key write nothing. po / pml: token-major, nchs = s.y_stride chunks per head.
// a.T = keys seen by token 0 (pos0 + 1); q token rows s.x_stride floats apart.
kernel void attn_seq_partial(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                             device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                             device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                             device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                             constant SeqArgs& s [[buffer(8)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             threadgroup float* sm [[threadgroup(0)]]) {
    const uint kh = tg.x, c = tg.y, tok = tg.z, G = a.nh / a.nkv;
    const uint T = a.T + tok, nchs = s.y_stride;
    const uint t0 = c * a.chunk, t1 = min(T, t0 + a.chunk);
    if (t0 >= T) return;
    device const float* qt = q + ulong(tok) * s.x_stride;
    device float* pot = po + ulong(tok) * a.nh * nchs * a.hdv;
    device float* pmlt = pml + ulong(tok) * a.nh * nchs * 2;
    threadgroup float* qs = sm;
    threadgroup float* ps = sm + G * a.hd;
    for (uint i = lane; i < G * a.hd; i += 32) {
        uint g = i / a.hd, d = i - g * a.hd;
        qs[i] = qt[ulong(kh * G + g) * a.q_stride + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lmax[16];
    for (uint g = 0; g < 16; ++g) lmax[g] = -INFINITY;
    for (uint t = t0 + lane; t < t1; t += 32) {
        device const char* kr = kc + (ulong(t) * a.nkv + kh) * a.hd;
        float acc[16];
        for (uint g = 0; g < G; ++g) acc[g] = 0.0f;
        for (uint d = 0; d < a.hd; ++d) {
            const float kv = float(kr[d]);
            for (uint g = 0; g < G; ++g) acc[g] += qs[g * a.hd + d] * kv;
        }
        const float sk = ks[ulong(t) * a.nkv + kh] * a.scale;
        for (uint g = 0; g < G; ++g) {
            const float sc = acc[g] * sk;
            ps[g * a.chunk + (t - t0)] = sc;
            lmax[g] = max(lmax[g], sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < G; ++g) {
        const float m = simd_max(lmax[g]);
        float l = 0;
        for (uint t = t0 + lane; t < t1; t += 32) {
            const float p = exp(ps[g * a.chunk + (t - t0)] - m);
            ps[g * a.chunk + (t - t0)] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) {
            pmlt[(ulong(kh * G + g) * nchs + c) * 2] = m;
            pmlt[(ulong(kh * G + g) * nchs + c) * 2 + 1] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lane; d < a.hdv; d += 32) {
        float acc[16];
        for (uint g = 0; g < G; ++g) acc[g] = 0.0f;
        for (uint t = t0; t < t1; ++t) {
            const float vv = float(vc[(ulong(t) * a.nkv + kh) * a.hdv + d]) * vs[ulong(t) * a.nkv + kh];
            for (uint g = 0; g < G; ++g) acc[g] += ps[g * a.chunk + (t - t0)] * vv;
        }
        for (uint g = 0; g < G; ++g) pot[(ulong(kh * G + g) * nchs + c) * a.hdv + d] = acc[g];
    }
}

// Register-resident split-K attention over the 8-bit cache, pass 1 (decode and prompt chunks).
// One simdgroup per (kv head, key chunk, query token). Lane i holds dims i, i+32, .. of the G query
// heads (pre-scaled) and of their running outputs; for each key it reads the 8-bit K and V rows once
// (32 consecutive bytes per load step across the simdgroup), gets the G scores with simd_sum and
// updates a per-head online softmax (running max, sum, rescaled output). No threadgroup memory and no
// per-key scratch, so long contexts cost one pass over K and V. Output format = attn_seq_partial.
// f.mode 0 (decode): the nsg simdgroups of a threadgroup take chunks tg.y * nsg + sg of token tg.z.
// f.mode 1 (prompt): they take tokens tg.z * nsg + sg of chunk tg.y, so they read the same keys.
// Limits (host checks): G <= 8, hd <= 256, hdv <= 256.
struct FlashArgs { uint mode; uint nsg; };
kernel void attn_flash(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                       device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                       device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                       device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                       constant SeqArgs& s [[buffer(8)]], constant FlashArgs& f [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint kh = tg.x;
    const uint c = f.mode == 0 ? tg.y * f.nsg + sg : tg.y;
    const uint tok = f.mode == 0 ? tg.z : tg.z * f.nsg + sg;
    const uint G = a.nh / a.nkv, nchs = s.y_stride;
    if (tok >= s.nt || c >= nchs) return;
    const uint T = a.T + tok;
    const uint t0 = c * a.chunk;
    if (t0 >= T) return;
    const uint t1 = min(T, t0 + a.chunk);
    const uint nd = (a.hd + 31) / 32, nv = (a.hdv + 31) / 32;
    device const float* qt = q + ulong(tok) * s.x_stride;
    float qr[8][8], o[8][8], m[8], l[8];
    for (uint g = 0; g < 8; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < 8; ++i) { qr[g][i] = 0.0f; o[g][i] = 0.0f; }
    }
    for (uint g = 0; g < G; ++g)
        for (uint i = 0; i < nd; ++i) {
            const uint d = lane + 32 * i;
            if (d < a.hd) qr[g][i] = qt[ulong(kh * G + g) * a.q_stride + d] * a.scale;
        }
    for (uint t = t0; t < t1; ++t) {
        const ulong row = ulong(t) * a.nkv + kh;
        device const char* kr = kc + row * a.hd;
        device const char* vr = vc + row * a.hdv;
        float kv[8], vv[8];
        for (uint i = 0; i < 8; ++i) { kv[i] = 0.0f; vv[i] = 0.0f; }
        for (uint i = 0; i < nd; ++i) { const uint d = lane + 32 * i; if (d < a.hd) kv[i] = float(kr[d]); }
        const float sk = ks[row], sv = vs[row];
        for (uint i = 0; i < nv; ++i) { const uint d = lane + 32 * i; if (d < a.hdv) vv[i] = float(vr[d]) * sv; }
        for (uint g = 0; g < G; ++g) {
            float p = 0.0f;
            for (uint i = 0; i < nd; ++i) p += qr[g][i] * kv[i];
            const float sc = simd_sum(p) * sk;
            if (sc > m[g]) {
                const float corr = exp(m[g] - sc);
                l[g] *= corr;
                for (uint i = 0; i < nv; ++i) o[g][i] *= corr;
                m[g] = sc;
            }
            const float e = exp(sc - m[g]);
            l[g] += e;
            for (uint i = 0; i < nv; ++i) o[g][i] += e * vv[i];
        }
    }
    device float* pot = po + ulong(tok) * a.nh * nchs * a.hdv;
    device float* pmlt = pml + ulong(tok) * a.nh * nchs * 2;
    for (uint g = 0; g < G; ++g) {
        const ulong hc = ulong(kh * G + g) * nchs + c;
        for (uint i = 0; i < nv; ++i) {
            const uint d = lane + 32 * i;
            if (d < a.hdv) pot[hc * a.hdv + d] = o[g][i];
        }
        if (lane == 0) { pmlt[hc * 2] = m[g]; pmlt[hc * 2 + 1] = l[g]; }
    }
}

// Pass 2 for nt tokens: grid (hdv, nh, nt) threads. Token t has ceil((T0 + t) / chunk) chunks.
// Gate: a.gate_stride floats per head, gate_tok_stride per token; output rows out_tok_stride apart.
struct CombSeq { uint nt; uint T0; uint chunk; uint nchs; uint gate_tok_stride; uint out_tok_stride; };
kernel void attn_seq_combine(device const float* po [[buffer(0)]], device const float* pml [[buffer(1)]],
                             device const float* gate [[buffer(2)]], device float* out [[buffer(3)]],
                             constant CombArgs& a [[buffer(4)]], constant CombSeq& s [[buffer(5)]],
                             uint3 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, h = gid.y, tok = gid.z;
    if (d >= a.hdv || h >= a.nh || tok >= s.nt) return;
    const uint T = s.T0 + tok, nch = (T + s.chunk - 1) / s.chunk;
    device const float* pmlt = pml + ulong(tok) * a.nh * s.nchs * 2;
    device const float* pot = po + ulong(tok) * a.nh * s.nchs * a.hdv;
    float M = -INFINITY;
    for (uint c = 0; c < nch; ++c) M = max(M, pmlt[(ulong(h) * s.nchs + c) * 2]);
    float L = 0, o = 0;
    for (uint c = 0; c < nch; ++c) {
        const float f = exp(pmlt[(ulong(h) * s.nchs + c) * 2] - M);
        L += f * pmlt[(ulong(h) * s.nchs + c) * 2 + 1];
        o += f * pot[(ulong(h) * s.nchs + c) * a.hdv + d];
    }
    o /= L;
    if (a.has_gate) {
        const float gv = gate[ulong(tok) * s.gate_tok_stride + ulong(h) * a.gate_stride + d];
        o *= 1.0f / (1.0f + exp(-gv));
    }
    out[ulong(tok) * s.out_tok_stride + ulong(h) * a.hdv + d] = o;
}

// router_topk for nt tokens: threadgroup t (32 threads) handles token t (logits rows a.n apart).
kernel void router_topk_seq(device const float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                            device float* wts [[buffer(2)]], constant TopkArgs& a [[buffer(3)]],
                            uint tgi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    topk_row(logits + ulong(tgi) * a.n, ids + ulong(tgi) * a.k, wts + ulong(tgi) * a.k, a, lane);
}

// moe_combine for nt tokens: i over nt*d; pair rows of token t are t*k .. t*k+k-1.
kernel void moe_combine_seq(device const float* ys [[buffer(0)]], device const float* w [[buffer(1)]],
                            device float* out [[buffer(2)]], constant MixArgs& a [[buffer(3)]],
                            constant uint& nt [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.d * nt) return;
    const uint t = i / a.d, r = i - t * a.d;
    float s = a.accumulate ? out[i] : 0.0f;
    for (uint j = 0; j < a.k; ++j) s += w[ulong(t) * a.k + j] * ys[(ulong(t) * a.k + j) * a.d + r];
    out[i] = s;
}

// add_sig for nt tokens: x[i] += y[i] * sigmoid(s[i / d])
kernel void add_sig_seq(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                        device const float* s [[buffer(2)]], constant uint2& dn [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= dn.x * dn.y) return;
    x[i] += y[i] * (1.0f / (1.0f + exp(-s[i / dn.x])));
}

// ================================================================ tiled prefill GEMM (round 5)
// For prompt chunks. A threadgroup of 128 threads (4 simdgroups) computes a 32-row x 32-token
// output tile of one group (same group layout as gemm_grp). Per 32-wide k step it decodes the
// 32 x 32 weight tile once into threadgroup memory and stages the 32 token rows next to it, then
// each simdgroup multiplies a 16 x 16 block with 8x8 simdgroup matrices (f32). Weights are decoded
// once per 32 tokens instead of once per token. Only formats with a deq8 below have this path;
// the rest keep gemm_grp. Threadgroup memory: 2 * 32 * 32 floats.
// deq8(b, ib, part, w): elements part*8 .. part*8+7 of 32-element sub-block ib of the block at b.
struct DQ_F32 { static constant constexpr int BYTES = 128; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        device const float* p = (device const float*)b + 8 * part;
        for (int j = 0; j < 8; ++j) w[j] = p[j]; } };
struct DQ_F16 { static constant constexpr int BYTES = 64; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        device const half* p = (device const half*)b + 8 * part;
        for (int j = 0; j < 8; ++j) w[j] = float(p[j]); } };
struct DQ_BF16 { static constant constexpr int BYTES = 64; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        device const ushort* p = (device const ushort*)b + 8 * part;
        for (int j = 0; j < 8; ++j) w[j] = as_type<float>(uint(p[j]) << 16); } };
struct DQ_Q8_0 { static constant constexpr int BYTES = 34; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        const float d = rdh(b);
        device const char* q = (device const char*)(b + 2) + 8 * part;
        for (int j = 0; j < 8; ++j) w[j] = d * float(q[j]); } };
struct DQ_Q4_0 { static constant constexpr int BYTES = 18; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        const float d = rdh(b);
        device const uchar* q = b + 2 + 8 * (part & 1);
        const int sh = part >= 2 ? 4 : 0;
        for (int j = 0; j < 8; ++j) w[j] = d * (float((q[j] >> sh) & 15) - 8); } };
struct DQ_IQ4_NL { static constant constexpr int BYTES = 18; static constant constexpr int SUBS = 1;
    static void deq8(device const uchar* b, int, int part, thread float* w) {
        const float d = rdh(b);
        device const uchar* q = b + 2 + 8 * (part & 1);
        const int sh = part >= 2 ? 4 : 0;
        for (int j = 0; j < 8; ++j) w[j] = d * IQ4NL_V[(q[j] >> sh) & 15]; } };
struct DQ_IQ4_XS { static constant constexpr int BYTES = 136; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int part, thread float* w) {
        const float d = rdh(b);
        const uint sh = rd16(b + 2);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        device const uchar* q = b + 8 + 16 * ib + 8 * (part & 1);
        const int s4 = part >= 2 ? 4 : 0;
        for (int j = 0; j < 8; ++j) w[j] = dl * IQ4NL_V[(q[j] >> s4) & 15]; } };
struct DQ_Q4_K { static constant constexpr int BYTES = 144; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int part, thread float* w) {
        const float d = rdh(b), dmin = rdh(b + 2);
        int sc, mn; k_sm(ib, b + 4, sc, mn);
        const float a = d * float(sc), m = dmin * float(mn);
        device const uchar* q = b + 16 + 32 * (ib >> 1) + 8 * part;
        const int shift = (ib & 1) * 4;
        for (int j = 0; j < 8; ++j) w[j] = a * float((q[j] >> shift) & 15) - m; } };
struct DQ_Q5_K { static constant constexpr int BYTES = 176; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int part, thread float* w) {
        const float d = rdh(b), dmin = rdh(b + 2);
        int sc, mn; k_sm(ib, b + 4, sc, mn);
        const float a = d * float(sc), m = dmin * float(mn);
        device const uchar* qh = b + 16 + 8 * part;
        device const uchar* q = b + 48 + 32 * (ib >> 1) + 8 * part;
        const int shift = (ib & 1) * 4;
        for (int j = 0; j < 8; ++j) w[j] = a * float(((q[j] >> shift) & 15) | (((qh[j] >> ib) & 1) << 4)) - m; } };
struct DQ_Q6_K { static constant constexpr int BYTES = 210; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int part, thread float* w) {
        const int h = ib >> 2, qt = ib & 3;
        device const uchar* ql = b + 64 * h + ((qt & 1) ? 32 : 0) + 8 * part;
        device const uchar* qh = b + 128 + 32 * h + 8 * part;
        device const char* sc = (device const char*)(b + 192 + 8 * h);
        const float a = rdh(b + 208) * float(sc[(part >> 1) + 2 * qt]);
        const int nsh = (qt >> 1) * 4, hsh = 2 * qt;
        for (int j = 0; j < 8; ++j) w[j] = a * float(int(((ql[j] >> nsh) & 15) | (((qh[j] >> hsh) & 3) << 4)) - 32); } };

// IQ formats (expert weights): part = group l of 8 values in sub-block ib; same math as the dot
// structs above, written out as values.
struct DQ_IQ2_XXS { static constant constexpr int BYTES = 66; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        device const uchar* q = b + 2 + 8 * ib;
        const uint aux = rd32(q + 4);
        const float db = rdh(b) * (0.5f + float(aux >> 28)) * 0.25f;
        const ulong g = QE_IQ2XXS_GRID[q[l]];
        const uint sn = sign7((aux >> (7 * l)) & 127u);
        for (int j = 0; j < 8; ++j) w[j] = db * gb(g, j) * sg(sn, j); } };
struct DQ_IQ2_XS { static constant constexpr int BYTES = 74; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        const uchar sc = b[66 + ib];
        const uint v = rd16(b + 2 + 2 * (4 * ib + l));
        const ulong g = QE_IQ2XS_GRID[v & 511u];
        const uint sn = sign7(v >> 9);
        const float a = rdh(b) * 0.25f * (0.5f + float(l < 2 ? (sc & 15) : (sc >> 4)));
        for (int j = 0; j < 8; ++j) w[j] = a * gb(g, j) * sg(sn, j); } };
struct DQ_IQ2_S { static constant constexpr int BYTES = 82; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        const uchar sc = b[74 + ib], qh = b[66 + ib];
        const uint idx = uint(b[2 + 4 * ib + l]) | (uint((qh >> (2 * l)) & 3) << 8);
        const ulong g = QE_IQ2S_GRID[idx];
        const uint sn = b[34 + 4 * ib + l];
        const float a = rdh(b) * 0.25f * (0.5f + float(l < 2 ? (sc & 15) : (sc >> 4)));
        for (int j = 0; j < 8; ++j) w[j] = a * gb(g, j) * sg(sn, j); } };
struct DQ_IQ3_XXS { static constant constexpr int BYTES = 98; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        device const uchar* qs = b + 2 + 8 * ib;
        const uint aux = rd32(b + 66 + 4 * ib);
        const float db = rdh(b) * (0.5f + float(aux >> 28)) * 0.5f;
        const uint sn = sign7((aux >> (7 * l)) & 127u);
        const uint g0 = QE_IQ3XXS_GRID[qs[2 * l]], g1 = QE_IQ3XXS_GRID[qs[2 * l + 1]];
        for (int j = 0; j < 4; ++j) { w[j] = db * gb(g0, j) * sg(sn, j); w[j + 4] = db * gb(g1, j) * sg(sn, j + 4); } } };
struct DQ_IQ3_S { static constant constexpr int BYTES = 110; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        device const uchar* qs = b + 2 + 8 * ib;
        const uchar qh = b[66 + ib];
        const uint sn = b[74 + 4 * ib + l];
        const uchar scb = b[106 + ib / 2];
        const int nib = (ib & 1) ? (scb >> 4) : (scb & 15);
        const float a = rdh(b) * float(1 + 2 * nib);
        const uint i0 = uint(qs[2 * l]) | (uint((qh >> (2 * l)) & 1) << 8);
        const uint i1 = uint(qs[2 * l + 1]) | (uint((qh >> (2 * l + 1)) & 1) << 8);
        const uint g0 = QE_IQ3S_GRID[i0], g1 = QE_IQ3S_GRID[i1];
        for (int j = 0; j < 4; ++j) { w[j] = a * gb(g0, j) * sg(sn, j); w[j + 4] = a * gb(g1, j) * sg(sn, j + 4); } } };
struct DQ_IQ1_S { static constant constexpr int BYTES = 50; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        const uint h = rd16(b + 34 + 2 * ib);
        const float dl = rdh(b) * float(2 * ((h >> 12) & 7) + 1);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        const ulong g = QE_IQ1S_GRID[uint(b[2 + 4 * ib + l]) | (((h >> (3 * l)) & 7u) << 8)];
        for (int j = 0; j < 8; ++j) w[j] = dl * (gs(g, j) + delta); } };
struct DQ_IQ1_M { static constant constexpr int BYTES = 56; static constant constexpr int SUBS = 8;
    static void deq8(device const uchar* b, int ib, int l, thread float* w) {
        const uint sc0 = rd16(b + 48), sc1 = rd16(b + 50), sc2 = rd16(b + 52), sc3 = rd16(b + 54);
        const ushort db = ushort((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = float(as_type<half>(db));
        const uint sc = rd16(b + 48 + 2 * (ib / 2));
        const float dl = d * float(2 * ((sc >> (6 * (ib & 1) + (l < 2 ? 0 : 3))) & 7) + 1);
        const uchar hb = b[32 + 2 * ib + l / 2];
        const uint hi = (l & 1) ? (hb >> 4) : (hb & 15);
        const ulong g = QE_IQ1S_GRID[uint(b[4 * ib + l]) | ((hi & 7u) << 8)];
        const float delta = (hi & 8u) ? -0.125f : 0.125f;
        for (int j = 0; j < 8; ++j) w[j] = dl * (gs(g, j) + delta); } };

template <typename T>
kernel void gemm_tile(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                      device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                      device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]], threadgroup float* sm [[threadgroup(0)]]) {
    const uint g = tg.z, row0 = tg.x * 32, tok0 = tg.y * 32;
    const uint2 gr = grp[g];
    if (tok0 >= gr.y || row0 >= a.nrows) return;  // uniform over the threadgroup
    const uint ntok = min(32u, gr.y - tok0), nrow = min(32u, a.nrows - row0);
    threadgroup float* Ws = sm;         // [row][k]
    threadgroup float* Xs = sm + 1024;  // [token][k]
    device const uchar* wz = w + offs[g];
    const uint nsub = a.ncols / 32;
    const uint r = tid / 4, part = tid % 4;
    device const uchar* wrow = wz + ulong(row0 + min(r, nrow - 1)) * a.row_bytes;
    device const float* xrow = x + ulong(xi[gr.x + tok0 + min(r, ntok - 1)]) * a.x_stride;
    const uint sr = (sg_id / 2) * 16, st = (sg_id % 2) * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
    for (uint sb = 0; sb < nsub; ++sb) {
        float v[8];
        const uint blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
        T::deq8(wrow + ulong(blk) * T::BYTES, int(ib), int(part), v);
        for (int j = 0; j < 8; ++j) Ws[r * 32 + part * 8 + j] = r < nrow ? v[j] : 0.0f;
        device const float* xp = xrow + sb * 32 + part * 8;
        for (int j = 0; j < 8; ++j) Xs[r * 32 + part * 8 + j] = r < ntok ? xp[j] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, Ws + (sr + 0) * 32 + kk, 32);
            simdgroup_load(a1, Ws + (sr + 8) * 32 + kk, 32);
            simdgroup_load(b0, Xs + (st + 0) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(b1, Xs + (st + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // stage C [row][token] in Ws, then each thread writes 8 rows of one token
    simdgroup_store(c00, Ws + (sr + 0) * 32 + st + 0, 32);
    simdgroup_store(c01, Ws + (sr + 0) * 32 + st + 8, 32);
    simdgroup_store(c10, Ws + (sr + 8) * 32 + st + 0, 32);
    simdgroup_store(c11, Ws + (sr + 8) * 32 + st + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = tid / 4;
    if (t < ntok) {
        device float* yr = y + ulong(yi[gr.x + tok0 + t]) * a.y_stride + row0;
        for (uint j = 0; j < 8; ++j) {
            const uint rr = part * 8 + j;
            if (rr < nrow) yr[rr] = Ws[rr * 32 + t];
        }
    }
}

#define QE_GEMM_TILE(T, name) \
    template [[host_name("gemmt_" name)]] kernel void gemm_tile<T>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, uint, threadgroup float*);

QE_GEMM_TILE(DQ_F32, "f32")
QE_GEMM_TILE(DQ_F16, "f16")
QE_GEMM_TILE(DQ_BF16, "bf16")
QE_GEMM_TILE(DQ_Q4_0, "q4_0")
QE_GEMM_TILE(DQ_Q8_0, "q8_0")
QE_GEMM_TILE(DQ_IQ4_NL, "iq4_nl")
QE_GEMM_TILE(DQ_Q4_K, "q4_k")
QE_GEMM_TILE(DQ_Q5_K, "q5_k")
QE_GEMM_TILE(DQ_Q6_K, "q6_k")
QE_GEMM_TILE(DQ_IQ4_XS, "iq4_xs")
QE_GEMM_TILE(DQ_IQ2_XXS, "iq2_xxs")
QE_GEMM_TILE(DQ_IQ2_XS, "iq2_xs")
QE_GEMM_TILE(DQ_IQ2_S, "iq2_s")
QE_GEMM_TILE(DQ_IQ3_XXS, "iq3_xxs")
QE_GEMM_TILE(DQ_IQ3_S, "iq3_s")
QE_GEMM_TILE(DQ_IQ1_S, "iq1_s")
QE_GEMM_TILE(DQ_IQ1_M, "iq1_m")
