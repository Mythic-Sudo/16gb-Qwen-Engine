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

#define QE_UNROLL _Pragma("clang loop unroll(full)")  // keep per-thread arrays in registers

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
    if (row0 >= a.nrows || offs[z] == ~0ul) return;  // ~0: matrix skipped (decode MoE pass)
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
    if (row0 >= a.nrows || offs[z] == ~0ul) return;  // ~0: matrix skipped (decode MoE pass)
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
    if (row0 >= a.nrows || offs[z] == ~0ul) return;  // ~0: matrix skipped (decode MoE pass)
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

// ---------------------------------------------------------------- Q8_0 fast GEMV (decode path)
// The generic gemv gives each lane a whole 34-byte block and reads it byte by byte. Here 8 lanes share
// a block (4 blocks per simdgroup step): each lane loads 4 quant bytes as one 32-bit value and 4
// consecutive x values, so a step reads 136 contiguous weight bytes per row. All simdgroups of the
// threadgroup work on the same NR rows and split the blocks between them (split-K), then add their
// sums through threadgroup memory: short wide matrices (gated-residual down projections, 264 x 8192)
// get sgs times more simdgroups than rows. Threadgroup memory: sgs * NR floats.
static inline int sb8(uint q, uint k) { return int(q << (24 - 8 * k)) >> 24; }
template <int NR>
kernel void gemv_q8_0_fast(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                           device const ulong* offs [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]],
                           threadgroup float* part [[threadgroup(0)]]) {
    const uint z = tg.z, row0 = tg.x * NR;
    if (row0 >= a.nrows || offs[z] == ~0ul) return;  // uniform over the threadgroup; ~0: skipped
    device const uchar* wz = w + offs[z];
    device const float* xz = x + z * a.x_stride;
    const uint nblk = a.ncols / 32, bs = lane / 8, l4 = (lane % 8) * 4;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint blk = sg_id * 4 + bs; blk < nblk; blk += sgs * 4) {
        device const float* xb = xz + blk * 32 + l4;
        const float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        for (int r = 0; r < NR; ++r) {
            if (row0 + r >= a.nrows) break;
            device const uchar* b = wz + ulong(row0 + r) * a.row_bytes + ulong(blk) * 34;
            const uint q = ld32h(b + 2 + l4);
            acc[r] += rdh(b) * (float(sb8(q, 0)) * x0 + float(sb8(q, 1)) * x1 + float(sb8(q, 2)) * x2 + float(sb8(q, 3)) * x3);
        }
    }
    for (int r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
    if (sgs == 1) {
        if (lane == 0)
            for (int r = 0; r < NR; ++r)
                if (row0 + r < a.nrows) y[z * a.y_stride + row0 + r] = acc[r];
        return;
    }
    if (lane == 0)
        for (int r = 0; r < NR; ++r) part[sg_id * NR + r] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lane < uint(NR) && row0 + lane < a.nrows) {
        float v = 0.0f;
        for (uint s2 = 0; s2 < sgs; ++s2) v += part[s2 * NR + lane];
        y[z * a.y_stride + row0 + lane] = v;
    }
}
#define QE_GEMV_Q80(NR) \
    template [[host_name("gemv_q8_0_fast_r" #NR)]] kernel void gemv_q8_0_fast<NR>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        uint3, uint, uint, uint, threadgroup float*);
QE_GEMV_Q80(1)
QE_GEMV_Q80(2)
QE_GEMV_Q80(4)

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

// ---------------------------------------------------------------- one row per threadgroup, split (round 42)
// gemv<T, 1> gives each lane the sub-blocks lane, lane + 32, lane + 64, ... of one row, summed in that
// order. Here the threadgroup's simdgroups take those sub-blocks in turns (simdgroup g the g-th, g + sgs-th,
// ...), park each lane's sub-block dots in threadgroup memory, and simdgroup 0 adds them per lane in the
// same order before the same simd_sum: the same float operations as gemv1, on sgs times more simdgroups.
// Threadgroup memory: nsub floats (one per sub-block).
template <typename T>
kernel void gemv1s(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                   device const ulong* offs [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]],
                   threadgroup float* part [[threadgroup(0)]]) {
    const uint z = tg.z, row = tg.x;
    if (row >= a.nrows || offs[z] == ~0ul) return;  // uniform over the threadgroup
    device const uchar* rowp = w + offs[z] + ulong(row) * a.row_bytes;
    device const float* xz = x + z * a.x_stride;
    const uint nsub = a.ncols / 32;
    for (uint sb = sg_id * 32 + lane; sb < nsub; sb += sgs * 32) {
        uint blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
        part[sb] = T::dot(rowp + ulong(blk) * T::BYTES, int(ib), xz + sb * 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id != 0) return;
    float acc = 0.0f;
    for (uint sb = lane; sb < nsub; sb += 32) acc += part[sb];
    float v = simd_sum(acc);
    if (lane == 0) y[z * a.y_stride + row] = v;
}
#define QE_GEMV1S(T, name) \
    template [[host_name("gemv1s_" name)]] kernel void gemv1s<T>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        uint3, uint, uint, uint, threadgroup float*);
QE_GEMV1S(F32T, "f32")
QE_GEMV1S(F16T, "f16")
QE_GEMV1S(BF16T, "bf16")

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
struct QsaMap { uint n4; uint tail0; uint bs; };
// Round 40, the model's sparse attention picker (QSA): with SP a kernel reads a list of keys instead of
// positions 0..T-1. Key i of the list is position bs sel[i / bs] + i % bs (blocks chosen by qsa_topk)
// for i < n4, then the tail of the unfinished block: tail0 + (i - n4).
inline uint qe_kmap(uint t, device const uint* sel, QsaMap m) {
    return t < m.n4 ? sel[t / m.bs] * m.bs + t % m.bs : t - m.n4 + m.tail0;
}
template <bool SP>
inline void attn_decode_partial_impl(device const float* q, device const char* kc, device const float* ks,
                                     device const char* vc, device const float* vs, device float* po, device float* pml,
                                     constant AttnArgs& a, uint2 tg, uint lane, threadgroup float* sm,
                                     device const uint* sel, QsaMap mp) {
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
        const ulong tr = SP ? qe_kmap(t, sel, mp) : t;
        device const char* kr = kc + (tr * a.nkv + kh) * a.hd;
        float acc[16];
        for (uint g = 0; g < G; ++g) acc[g] = 0.0f;
        for (uint d = 0; d < a.hd; ++d) {
            const float kv = float(kr[d]);
            for (uint g = 0; g < G; ++g) acc[g] += qs[g * a.hd + d] * kv;
        }
        const float sk = ks[tr * a.nkv + kh] * a.scale;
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
            const ulong tr = SP ? qe_kmap(t, sel, mp) : t;
            const float vv = float(vc[(tr * a.nkv + kh) * a.hdv + d]) * vs[tr * a.nkv + kh];
            for (uint g = 0; g < G; ++g) acc[g] += ps[g * a.chunk + (t - t0)] * vv;
        }
        for (uint g = 0; g < G; ++g) po[(ulong(kh * G + g) * nch + c) * a.hdv + d] = acc[g];
    }
}

kernel void attn_decode_partial(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                                device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                                device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                                device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                threadgroup float* sm [[threadgroup(0)]]) {
    attn_decode_partial_impl<false>(q, kc, ks, vc, vs, po, pml, a, tg, lane, sm, nullptr, QsaMap{0, 0, 1});
}
// sparse form (round 40): a.T is the length of the key list
kernel void attn_decode_partial_sp(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                                   device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                                   device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                                   device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                                   device const uint* sel [[buffer(8)]], constant QsaMap& mp [[buffer(9)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                   threadgroup float* sm [[threadgroup(0)]]) {
    attn_decode_partial_impl<true>(q, kc, ks, vc, vs, po, pml, a, tg, lane, sm, sel, QsaMap{mp.n4, mp.tail0, mp.bs});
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

// Source index in the input projection of conv channel (or gate channel, i >= conv_dim) i: the
// same mapping dn_unpack applies (layout 0: identity).
static inline uint dn_src_index(uint i, constant DnArgs& a) {
    if (a.layout == 0) return i;
    const uint ratio = a.nv / a.nk, qk = a.nk * a.dk, vd = a.nv * a.dv, conv_dim = 2 * qk + vd;
    const uint grp = 2 * a.dk + ratio * a.dv * (a.layout == 2 ? 2 : 1);
    uint g, off;
    if (i < qk) { g = i / a.dk; off = i % a.dk; }
    else if (i < 2 * qk) { g = (i - qk) / a.dk; off = a.dk + (i - qk) % a.dk; }
    else if (i < conv_dim) { g = (i - 2 * qk) / (ratio * a.dv); off = 2 * a.dk + (i - 2 * qk) % (ratio * a.dv); }
    else { g = (i - conv_dim) / (ratio * a.dv); off = 2 * a.dk + ratio * a.dv + (i - conv_dim) % (ratio * a.dv); }
    return g * grp + off;
}

// dn_conv for one channel (same arithmetic, same order): returns silu(conv) and shifts the state.
static inline float dn_conv_ch(float xi, uint ch, device float* state, device const float* cw,
                               device const float* cb, constant DnArgs& a) {
    const uint conv_dim = 2 * a.nk * a.dk + a.nv * a.dv, K = a.kconv;
    float s = a.has_conv_bias ? cb[ch] : 0.0f;
    for (uint j = 0; j + 1 < K; ++j) s += cw[ulong(ch) * K + j] * state[ulong(j) * conv_dim + ch];
    s += cw[ulong(ch) * K + K - 1] * xi;
    for (uint j = 0; j + 2 < K; ++j) state[ulong(j) * conv_dim + ch] = state[ulong(j + 1) * conv_dim + ch];
    if (K > 1) state[ulong(K - 2) * conv_dim + ch] = xi;
    return s / (1.0f + exp(-s));
}

// dn_unpack + dn_conv + dn_qk_norm of one decode token in one launch. 32 threads per threadgroup.
// Threadgroups 0..2nk-1 each own one q or k head: lane i convolves channels lane, lane+32, ..
// of that head (as dn_conv does), then L2-normalizes them with the same lane-strided sum and
// simd_sum as dn_qk_norm. The rest convolve the v channels, 32 per threadgroup. The input is read
// through dn_src_index, so no unpack launch is needed. Results match the three launches bit for bit.
kernel void dn_conv_qk(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                       device const float* cw [[buffer(2)]], device const float* cb [[buffer(3)]],
                       device float* y [[buffer(4)]], constant DnArgs& a [[buffer(5)]],
                       uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint conv_dim = 2 * a.nk * a.dk + a.nv * a.dv;
    if (t < 2 * a.nk) {
        device float* r = y + ulong(t) * a.dk;
        for (uint i = lane; i < a.dk; i += 32) {
            const uint ch = t * a.dk + i;
            r[i] = dn_conv_ch(x[dn_src_index(ch, a)], ch, state, cw, cb, a);
        }
        float s = 0;
        for (uint i = lane; i < a.dk; i += 32) s += r[i] * r[i];
        s = simd_sum(s);
        float sc = 1.0f / sqrt(s + 1e-6f);
        if (t < a.nk) sc *= 1.0f / sqrt(float(a.dk));
        for (uint i = lane; i < a.dk; i += 32) r[i] *= sc;
        return;
    }
    const uint ch = 2 * a.nk * a.dk + (t - 2 * a.nk) * 32 + lane;
    if (ch >= conv_dim) return;
    y[ch] = dn_conv_ch(x[dn_src_index(ch, a)], ch, state, cw, cb, a);
}

struct DnGateArgs { float eps; uint sigmoid_gate; uint z_mapped; };
// dn_step + rms_norm_gate of one decode token in one launch. One threadgroup of dv threads per
// v head h (grid dv x nv). Thread j runs dn_step's column j unchanged; the head's outputs go to
// threadgroup memory, simdgroup 0 forms the same lane-strided sum of squares as rms_norm_gate,
// and every thread writes its gated, normed output. z: the gate rows, or the raw projection when
// z_mapped (layout 2), read through dn_src_index. Results match the two launches bit for bit.
kernel void dn_step_gate(device const float* y [[buffer(0)]], device const float* ba [[buffer(1)]],
                         device const float* A [[buffer(2)]], device const float* dt [[buffer(3)]],
                         device float* S [[buffer(4)]], device const float* nw [[buffer(5)]],
                         device const float* z [[buffer(6)]], device float* out [[buffer(7)]],
                         constant DnArgs& a [[buffer(8)]], constant DnGateArgs& g [[buffer(9)]],
                         uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg_id [[simdgroup_index_in_threadgroup]], threadgroup float* ho [[threadgroup(0)]]) {
    const uint j = gid.x, h = gid.y;
    const bool live = j < a.dv && h < a.nv;
    float acc = 0;
    if (live) {
        const uint ratio = a.nv / a.nk;
        const uint kh = a.vhead_interleave ? h / ratio : h % a.nk;
        float braw, araw;
        if (a.ba_grouped) {
            const uint gg = h / ratio, r = h % ratio;
            braw = ba[gg * 2 * ratio + r];
            araw = ba[gg * 2 * ratio + ratio + r];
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
        for (uint i = 0; i < a.dk; ++i) {
            const float s = Sh[ulong(i) * a.dv + j] * eg + k[i] * delta;
            Sh[ulong(i) * a.dv + j] = s;
            acc += s * q[i];
        }
        ho[j] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float s = 0;
        for (uint i = lane; i < a.dv; i += 32) s += ho[i] * ho[i];
        s = simd_sum(s);
        if (lane == 0) ho[a.dv] = rsqrt(s / float(a.dv) + g.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) return;
    const float sc = ho[a.dv];
    const uint conv_dim = 2 * a.nk * a.dk + a.nv * a.dv;
    const float zz = g.z_mapped ? z[dn_src_index(conv_dim + h * a.dv + j, a)] : z[ulong(h) * a.dv + j];
    const float sg = 1.0f / (1.0f + exp(-zz));
    out[ulong(h) * a.dv + j] = acc * sc * (nw[j] + 0.0f) * (g.sigmoid_gate ? sg : zz * sg);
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

// gr_post of the previous sublayer fused with gr_norm of the next one: one simdgroup per (token, stream)
// row adds wg * out to its H row, stores it, and writes the normed row, so H is read once instead of
// twice and one launch per sublayer boundary goes away. Same rows and arguments as gr_norm, plus the
// previous sublayer's write gates (n per token) and output (d per token).
kernel void gr_post_norm(device float* H [[buffer(0)]], device const float* w [[buffer(1)]], device float* xn [[buffer(2)]],
                         constant GrArgs& a [[buffer(3)]], device const float* wg [[buffer(4)]], device const float* t [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tok = row / a.n, i = row - tok * a.n;
    device float* h = H + ulong(row) * a.d;
    device const float* wr = w + ulong(i) * a.d;
    device const float* tr = t + ulong(tok) * a.d;
    device float* y = xn + ulong(row) * a.d;
    const float gi = wg[ulong(tok) * a.n + i];
    float s = 0;
    for (uint k = lane; k < a.d; k += 32) {
        const float v = h[k] + gi * tr[k];
        h[k] = v;
        s += v * v;
    }
    s = simd_sum(s);
    const float sc = rsqrt(s / float(a.d) + a.eps);
    for (uint k = lane; k < a.d; k += 32) y[k] = h[k] * sc * (wr[k] + a.add);
}

// Decode versions of gr_norm / gr_post_norm: 256 threads per (token, stream) row instead of 32, so
// one token's 4 rows of 2048 do not run as 4 lone simdgroups (round 12 Mac: 32 us per launch).
// Threadgroup memory: 8 floats.
kernel void gr_norm_w(device const float* H [[buffer(0)]], device const float* w [[buffer(1)]], device float* xn [[buffer(2)]],
                      constant GrArgs& a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float* red [[threadgroup(0)]]) {
    device const float* h = H + ulong(row) * a.d;
    device const float* wr = w + ulong(row % a.n) * a.d;
    device float* y = xn + ulong(row) * a.d;
    float s = 0;
    for (uint i = tid; i < a.d; i += 256) s += h[i] * h[i];
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint j = 0; j < 8; ++j) s += red[j];
    const float sc = rsqrt(s / float(a.d) + a.eps);
    for (uint i = tid; i < a.d; i += 256) y[i] = h[i] * sc * (wr[i] + a.add);
}

kernel void gr_post_norm_w(device float* H [[buffer(0)]], device const float* w [[buffer(1)]], device float* xn [[buffer(2)]],
                           constant GrArgs& a [[buffer(3)]], device const float* wg [[buffer(4)]], device const float* t [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           threadgroup float* red [[threadgroup(0)]]) {
    const uint tok = row / a.n, i = row - tok * a.n;
    device float* h = H + ulong(row) * a.d;
    device const float* wr = w + ulong(i) * a.d;
    device const float* tr = t + ulong(tok) * a.d;
    device float* y = xn + ulong(row) * a.d;
    const float gi = wg[ulong(tok) * a.n + i];
    float s = 0;
    for (uint k = tid; k < a.d; k += 256) {
        const float v = h[k] + gi * tr[k];
        h[k] = v;
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint j = 0; j < 8; ++j) s += red[j];
    const float sc = rsqrt(s / float(a.d) + a.eps);
    for (uint k = tid; k < a.d; k += 256) y[k] = h[k] * sc * (wr[k] + a.add);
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

// ---------------------------------------------------------------- gated-residual read tail (decode)
// round 61: gr_gate + the Q8_0 up GEMV + gr_mix in one launch. Threadgroup k computes the n up rows
// k, d + k, ..., (n-1) d + k (the n stream gates of output column k) and mixes them at once, so the
// gate and mix launches and the G round trip go away (2 of the 5 dependent launches of each of the
// 81 gated-residual reads per token). Each row's sum is formed exactly as gemv_q8_0_fast forms it
// (same lanes, same block order, same split-K reduction), and the silu input and the mix are the
// expressions of gr_gate and gr_mix, so the result matches the three-launch path. Threadgroup 0 also
// writes the n write gates. Threadgroup memory: sgs * 8 floats. n <= 8.
kernel void gr_upmix_q8(device const uchar* w [[buffer(0)]], device const float* dw [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* in [[buffer(3)]],
                        device float* wg [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                        constant GemvArgs& ga [[buffer(6)]], device const ulong* offs [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]],
                        threadgroup float* part [[threadgroup(0)]]) {
    const uint k = tg.x;
    if (k >= a.d) return;
    if (k == 0 && sg_id == 0 && lane < a.n)
        wg[lane] = a.has_w ? 2.0f / (1.0f + exp(-dw[a.woff + lane] * a.dinv)) : 1.0f;
    device const uchar* wz = w + offs[0];
    const uint nblk = ga.ncols / 32, bs = lane / 8, l4 = (lane % 8) * 4;
    float acc[8];
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (uint blk = sg_id * 4 + bs; blk < nblk; blk += sgs * 4) {
        device const float* db = dw + a.roff + blk * 32 + l4;
        const float v0 = db[0] * a.dinv, v1 = db[1] * a.dinv, v2 = db[2] * a.dinv, v3 = db[3] * a.dinv;
        const float x0 = v0 / (1.0f + exp(-v0)), x1 = v1 / (1.0f + exp(-v1)), x2 = v2 / (1.0f + exp(-v2)),
                    x3 = v3 / (1.0f + exp(-v3));
        QE_UNROLL for (uint r = 0; r < 8; ++r) {  // fixed bound keeps acc in registers
            if (r >= a.n) break;
            device const uchar* b = wz + ulong(r * a.d + k) * ga.row_bytes + ulong(blk) * 34;
            const uint q = ld32h(b + 2 + l4);
            acc[r] += rdh(b) * (float(sb8(q, 0)) * x0 + float(sb8(q, 1)) * x1 + float(sb8(q, 2)) * x2 + float(sb8(q, 3)) * x3);
        }
    }
    QE_UNROLL for (uint r = 0; r < 8; ++r) if (r < a.n) acc[r] = simd_sum(acc[r]);
    if (sgs > 1) {
        if (lane == 0)
            QE_UNROLL for (uint r = 0; r < 8; ++r) if (r < a.n) part[sg_id * 8 + r] = acc[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id != 0) return;
        QE_UNROLL for (uint r = 0; r < 8; ++r) {
            if (r >= a.n) break;
            float v = 0.0f;
            for (uint s2 = 0; s2 < sgs; ++s2) v += part[s2 * 8 + r];
            acc[r] = v;
        }
    }
    if (sg_id != 0 || lane != 0) return;
    float m = 0;
    QE_UNROLL for (uint i = 0; i < 8; ++i) {
        if (i >= a.n) break;
        const ulong o = ulong(i) * a.d + k;
        m += xn[o] / (1.0f + exp(-acc[i]));
    }
    in[k] = m * a.rinv;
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

// round 61 (--pair-gemv): moe_combine_perm (accumulate 0) and the shared expert's add in one launch:
// out = sum_j w[j] ys[perm[j]] then out += ysh * g with g = sigmoid(s[0]) (has_s) or 1, the same
// operations in the same order as the two launches
kernel void moe_combine_sh(device const float* ys [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* out [[buffer(2)]], constant MixArgs& a [[buffer(3)]],
                           device const uint* perm [[buffer(4)]], device const float* ysh [[buffer(5)]],
                           device const float* sg [[buffer(6)]], constant uint& has_s [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= a.d) return;
    float s = 0.0f;
    for (uint j = 0; j < a.k; ++j) s += w[j] * ys[ulong(perm[j]) * a.d + i];
    const float g = has_s ? (1.0f / (1.0f + exp(-sg[0]))) : 1.0f;
    out[i] = s + ysh[i] * g;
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

// delta-net chunk passes: which slot keeps the state after token t (-1: none). k = SeqArgs.pos0:
// plain, the first k tokens keep slots 0..k-1 (speculative verify); with bit 31 set (round 58,
// prompt tail), token a-1 keeps slot 0 and token b-1 slot 1, where a = bits 0..14, b = bits 15..29
inline int keep_slot(uint t, uint k) {
    if ((k & 0x80000000u) == 0) return t < k ? int(t) : -1;
    const uint a = k & 0x7fffu, b = (k >> 15) & 0x7fffu;
    return t + 1 == a ? 0 : t + 1 == b ? 1 : -1;
}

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
                        device float* csave [[buffer(7)]], uint ch [[thread_position_in_grid]]) {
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
        const int ks = keep_slot(t, s.pos0);  // keep the state after token t (speculative verify, prompt tail)
        if (ks >= 0)
            for (uint j = 0; j + 1 < K; ++j) csave[(ulong(ks) * (K - 1) + j) * conv_dim + ch] = st[j];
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
                    constant SeqArgs& s [[buffer(7)]], device float* Ssave [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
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
            const int ks = keep_slot(t, s.pos0);  // keep the state after token t (speculative verify, prompt tail)
            if (ks >= 0)
                for (uint i = 0; i < a.dk; ++i)
                    Ssave[(ulong(ks) * a.nv + h) * a.dk * a.dv + ulong(i) * a.dv + j] = Ss[i * 32 + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act)
        for (uint i = 0; i < a.dk; ++i) Sh[ulong(i) * a.dv + j] = Ss[i * 32 + lane];
}

// dn_scan with the state in registers: one simdgroup per (8 state columns, v head); lane = column
// (lane / 4) x quarter (lane % 4), and each lane keeps DK / 4 rows of its column in registers for the
// whole chunk. The two dot products per token (S^T k and S^T q) are summed over the 4 lanes of a
// column with two shuffles, so there is no threadgroup memory and no barrier; q and k rows are read
// straight from device memory (the same addresses across the 8 columns, served by the cache).
// 4x the simdgroups of dn_scan and a quarter of the serial work per lane. Same arguments as dn_scan.
template <uint DK>
kernel void dn_scan_reg(device const float* y [[buffer(0)]], device const float* ba [[buffer(1)]],
                        device const float* A [[buffer(2)]], device const float* dt [[buffer(3)]],
                        device float* S [[buffer(4)]], device float* o [[buffer(5)]], constant DnArgs& a [[buffer(6)]],
                        constant SeqArgs& s [[buffer(7)]], device float* Ssave [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = DK / 4;
    const uint h = tg.y, qd = lane % 4, j = tg.x * 8 + lane / 4;
    const bool act = j < a.dv;
    const uint jc = act ? j : 0;
    const uint ratio = a.nv / a.nk;
    const uint kh = a.vhead_interleave ? h / ratio : h % a.nk;
    const float Ah = a.a_is_log ? -exp(A[h]) : A[h];
    const float dth = dt[h];
    device float* Sh = S + ulong(h) * DK * a.dv;
    const uint i0 = qd * R;
    float st[R];
    QE_UNROLL
    for (uint r = 0; r < R; ++r) st[r] = Sh[ulong(i0 + r) * a.dv + jc];
    for (uint t = 0; t < s.nt; ++t) {
        device const float* yt = y + ulong(t) * s.x_stride;
        device const float* bat = ba + ulong(t) * 2 * a.nv;
        float braw, araw;
        if (a.ba_grouped) {
            const uint g = h / ratio, rr = h % ratio;
            braw = bat[g * 2 * ratio + rr];
            araw = bat[g * 2 * ratio + ratio + rr];
        } else {
            braw = bat[h];
            araw = bat[a.nv + h];
        }
        const float xa = araw + dth;
        const float sp = xa > 20.0f ? xa : log(1.0f + exp(xa));
        const float eg = exp(Ah * sp), beta = 1.0f / (1.0f + exp(-braw));
        device const float* qv = yt + ulong(kh) * DK + i0;
        device const float* kv = yt + ulong(a.nk + kh) * DK + i0;
        const float v = yt[2 * a.nk * DK + ulong(h) * a.dv + jc];
        float p = 0.0f;
        QE_UNROLL
        for (uint r = 0; r < R; ++r) p += st[r] * kv[r];
        p += simd_shuffle_xor(p, 1);
        p += simd_shuffle_xor(p, 2);
        const float delta = beta * (v - eg * p);
        float acc = 0.0f;
        QE_UNROLL
        for (uint r = 0; r < R; ++r) {
            st[r] = st[r] * eg + kv[r] * delta;
            acc += st[r] * qv[r];
        }
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        if (act && qd == 0) o[ulong(t) * s.y_stride + ulong(h) * a.dv + j] = acc;
        const int ks = keep_slot(t, s.pos0);  // keep the state after token t (speculative verify, prompt tail)
        if (act && ks >= 0)
            QE_UNROLL
            for (uint r = 0; r < R; ++r) Ssave[(ulong(ks) * a.nv + h) * DK * a.dv + ulong(i0 + r) * a.dv + j] = st[r];
    }
    if (act)
        QE_UNROLL
        for (uint r = 0; r < R; ++r) Sh[ulong(i0 + r) * a.dv + j] = st[r];
}
#define QE_DN_SCAN_REG(DK) \
    template [[host_name("dn_scan_reg_" #DK)]] kernel void dn_scan_reg<DK>(device const float*, device const float*, \
        device const float*, device const float*, device float*, device float*, constant DnArgs&, constant SeqArgs&, device float*, uint2, uint);
QE_DN_SCAN_REG(128)
QE_DN_SCAN_REG(64)
QE_DN_SCAN_REG(16)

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

// Long-context decode attention, pass 1 (round 19). One query token; grid (kv head, chunk groups of 4),
// 128 threads; simdgroup sg of threadgroup y takes key chunk c = 4y + sg (a.chunk keys, a multiple of
// 32). The G <= 8 query heads of the kv head sit in threadgroup memory (8 * HD floats). Per block of 32
// keys every lane scores its own key for all G heads (no cross-lane sums), the block's maximum per
// head is one simd_max, and for the values each lane owns HDV / 32 output dims and takes the 32
// probabilities by shuffles. K and V rows are read once each per token, 4 bytes at a time. Writes the
// same partials as attn_flash mode 0 (unnormalized output, max, sum) for attn_combine.
inline float qe_b0(uint w) { return float(int(w << 24) >> 24); }
inline float qe_b1(uint w) { return float(int(w << 16) >> 24); }
inline float qe_b2(uint w) { return float(int(w << 8) >> 24); }
inline float qe_b3(uint w) { return float(int(w) >> 24); }
// Round 40: SP reads the key list of the sparse attention picker (qe_kmap, see attn_decode_partial_impl).
template <uint HD, uint HDV, bool SP>
inline void attn_dec_impl(device const float* q, device const char* kc, device const float* ks, device const char* vc,
                          device const float* vs, device float* po, device float* pml, constant AttnArgs& a,
                          constant SeqArgs& s, uint3 tg, uint tid, uint sg, uint lane, threadgroup float* qs,
                          device const uint* sel, QsaMap mp) {
    constexpr uint NV = HDV / 32;  // output dims per lane (HDV a multiple of 128: whole words per lane)
    const uint kh = tg.x, G = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < G ? q[ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tg.y * 4 + sg, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    float m[8], l[8], pr[8], o[8][NV];
    for (uint g = 0; g < 8; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint t = b0 + lane;
        const bool ok = t < t1;
        float sc[8];
        for (uint g = 0; g < 8; ++g) sc[g] = 0.0f;
        if (ok) {
            const ulong row = ulong(SP ? qe_kmap(t, sel, mp) : t) * a.nkv + kh;
            device const uint* kr = (device const uint*)(kc + row * HD);
            for (uint i = 0; i < HD / 4; ++i) {
                const uint w = kr[i];
                const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                for (uint g = 0; g < G; ++g) {
                    threadgroup const float* qg = qs + g * HD + 4 * i;
                    sc[g] += qg[0] * k0 + qg[1] * k1 + qg[2] * k2 + qg[3] * k3;
                }
            }
            const float sk = ks[row];
            for (uint g = 0; g < 8; ++g) sc[g] *= sk;
        }
        for (uint g = 0; g < G; ++g) {
            const float sv = ok ? sc[g] : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float p = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + p;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = p;
        }
        const uint nb = min(32u, t1 - b0);
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(SP ? qe_kmap(b0 + j, sel, mp) : b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < G; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < G; ++g) {
        const ulong hc = ulong(kh * G + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
template <uint HD, uint HDV>
kernel void attn_dec(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                     device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                     device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                     device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                     constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    attn_dec_impl<HD, HDV, false>(q, kc, ks, vc, vs, po, pml, a, s, tg, tid, sg, lane, qs, nullptr, QsaMap{0, 0, 1});
}
// sparse form: a.T is the length of the key list; buffer 9 the chosen blocks, buffer 10 the list map
template <uint HD, uint HDV>
kernel void attn_decs(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                      device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                      device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                      device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      constant SeqArgs& s [[buffer(8)]], device const uint* sel [[buffer(9)]],
                      constant QsaMap& mp [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    attn_dec_impl<HD, HDV, true>(q, kc, ks, vc, vs, po, pml, a, s, tg, tid, sg, lane, qs, sel, QsaMap{mp.n4, mp.tail0, mp.bs});
}
#define QE_ATTN_DEC(HD, HDV, name) \
    template [[host_name(name)]] kernel void attn_dec<HD, HDV>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DEC(256, 256, "attn_dec_256")
QE_ATTN_DEC(128, 128, "attn_dec_128")
#define QE_ATTN_DECS(HD, HDV, name) \
    template [[host_name(name)]] kernel void attn_decs<HD, HDV>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, device const uint*, constant QsaMap&, \
        uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DECS(256, 256, "attn_decs_256")
QE_ATTN_DECS(128, 128, "attn_decs_128")

// Round 34: attn_dec with the same arithmetic in the same order per lane (kernel 10), aimed at the
// same partials bit for bit. Differences from attn_dec: the head count is a compile-time 8 (the host
// uses it only when nh / nkv == 8), so every per-head loop unrolls and the per-head arrays stay in
// registers; each lane reads its key row 16 bytes at a time (uint4) and the queries 4 floats at a time
// (float4 from threadgroup memory), a quarter of the load instructions. Each score is still
// sc[g] += q0 k0 + q1 k1 + q2 k2 + q3 k3 over the words in order.
template <uint HD, uint HDV>
kernel void attn_decv(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                      device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                      device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                      device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    constexpr uint NV = HDV / 32;
    constexpr uint G = 8;
    const uint kh = tg.x, Gr = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < Gr ? q[ulong(kh * Gr + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tg.y * 4 + sg, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    float m[G], l[G], pr[G], o[G][NV];
    for (uint g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    threadgroup const float4* q4 = (threadgroup const float4*)qs;
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint t = b0 + lane;
        const bool ok = t < t1;
        float sc[G];
        for (uint g = 0; g < G; ++g) sc[g] = 0.0f;
        if (ok) {
            const ulong row = ulong(t) * a.nkv + kh;
            device const uint4* kr = (device const uint4*)(kc + row * HD);
            for (uint i4 = 0; i4 < HD / 16; ++i4) {
                const uint4 w4 = kr[i4];
                for (uint u = 0; u < 4; ++u) {
                    const uint w = w4[u];
                    const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                    for (uint g = 0; g < G; ++g) {
                        const float4 qg = q4[g * (HD / 4) + 4 * i4 + u];
                        sc[g] += qg.x * k0 + qg.y * k1 + qg.z * k2 + qg.w * k3;
                    }
                }
            }
            const float sk = ks[row];
            for (uint g = 0; g < G; ++g) sc[g] *= sk;
        }
        for (uint g = 0; g < G; ++g) {
            const float sv = ok ? sc[g] : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float p = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + p;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = p;
        }
        const uint nb = min(32u, t1 - b0);
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < G; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < G; ++g) {
        const ulong hc = ulong(kh * G + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
#define QE_ATTN_DECV(HD, HDV, name) \
    template [[host_name(name)]] kernel void attn_decv<HD, HDV>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DECV(256, 256, "attn_decv_256")
QE_ATTN_DECV(128, 128, "attn_decv_128")

// Long-context decode attention, pass 1, staged keys (round 22). Same grid, chunks and partials as
// attn_dec. attn_dec has every lane read its own key row from device memory, so one load
// instruction touches 32 rows 512 bytes apart. Here the simdgroup first copies the 32 key rows of a
// block into its own slice of threadgroup memory, 128 bytes of each row per pass with all 32 lanes
// reading one row together (one contiguous 128-byte read per instruction), rows padded to 33 words
// so that each lane then reads its own row with no bank conflicts. Values and the softmax are as in
// attn_dec. Threadgroup memory: 8 * HD floats of queries, then 4 simdgroups x 32 rows x 33 words.
template <uint HD, uint HDV>
kernel void attn_dec2(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                      device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                      device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                      device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    constexpr uint NV = HDV / 32;
    constexpr uint RW = 33;  // padded row length in words (32 words = 128 key bytes per pass)
    const uint kh = tg.x, G = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < G ? q[ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint* kst = (threadgroup uint*)(qs + 8 * HD) + sg * 32 * RW;
    const uint c = tg.y * 4 + sg, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    float m[8], l[8], pr[8], o[8][NV];
    for (uint g = 0; g < 8; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint nb = min(32u, t1 - b0);
        const bool ok = lane < nb;
        float sc[8];
        for (uint g = 0; g < 8; ++g) sc[g] = 0.0f;
        for (uint p = 0; p < HD / 128; ++p) {
            simdgroup_barrier(mem_flags::mem_threadgroup);  // the previous pass's reads are done
            for (uint j = 0; j < 32; ++j) {
                uint w = 0;
                if (j < nb) w = ((device const uint*)(kc + (ulong(b0 + j) * a.nkv + kh) * HD + p * 128))[lane];
                kst[j * RW + lane] = w;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const uint* kr = kst + lane * RW;
            for (uint i = 0; i < 32; ++i) {
                const uint w = kr[i];
                const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                for (uint g = 0; g < G; ++g) {
                    threadgroup const float* qg = qs + g * HD + p * 128 + 4 * i;
                    sc[g] += qg[0] * k0 + qg[1] * k1 + qg[2] * k2 + qg[3] * k3;
                }
            }
        }
        const float sk = ok ? ks[ulong(b0 + lane) * a.nkv + kh] : 0.0f;
        for (uint g = 0; g < G; ++g) {
            const float sv = ok ? sc[g] * sk : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float pp = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + pp;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = pp;
        }
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < G; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < G; ++g) {
        const ulong hc = ulong(kh * G + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
#define QE_ATTN_DEC2(HD, HDV, name) \
    template [[host_name(name)]] kernel void attn_dec2<HD, HDV>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DEC2(256, 256, "attn_dec2_256")
QE_ATTN_DEC2(128, 128, "attn_dec2_128")

// Long-context decode attention, pass 1, heads split over simdgroups (round 24). attn_dec gives one
// simdgroup all 8 query heads of a kv head: 64 output registers per lane plus 8 scores, so few
// simdgroups fit on a core and the scattered key loads are not hidden (round 22 Mac: 20.8 ms over 10
// layers at 64k keys, about 32 GB/s). Here a simdgroup takes HPS heads of a chunk (HPS 2: 16 output
// registers), and the 8 / HPS simdgroups that share a chunk read the same key and value rows, which
// the GPU cache serves after the first. Per head the sums run exactly as in attn_dec, so the partials
// are equal bit for bit. Threadgroup = 4 simdgroups = 4 * HPS / 8 chunks. Grid (nkv, ceil(nch / CPT)).
// Threadgroup memory: 8 * HD floats of queries.
template <uint HD, uint HDV, uint HPS>
kernel void attn_dech(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                      device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                      device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                      device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    constexpr uint NV = HDV / 32, CPT = 4 * HPS / 8, SPC = 4 / CPT;
    const uint kh = tg.x, G = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < G ? q[ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tg.y * CPT + sg / SPC, g0 = (sg % SPC) * HPS, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T || g0 >= G) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    const uint ng = min(HPS, G - g0);
    threadgroup const float* qh = qs + g0 * HD;
    float m[HPS], l[HPS], pr[HPS], o[HPS][NV];
    for (uint g = 0; g < HPS; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint t = b0 + lane;
        const bool ok = t < t1;
        float sc[HPS];
        for (uint g = 0; g < HPS; ++g) sc[g] = 0.0f;
        if (ok) {
            const ulong row = ulong(t) * a.nkv + kh;
            device const uint* kr = (device const uint*)(kc + row * HD);
            for (uint i = 0; i < HD / 4; ++i) {
                const uint w = kr[i];
                const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                for (uint g = 0; g < HPS; ++g) {
                    threadgroup const float* qg = qh + g * HD + 4 * i;
                    sc[g] += qg[0] * k0 + qg[1] * k1 + qg[2] * k2 + qg[3] * k3;
                }
            }
            const float sk = ks[row];
            for (uint g = 0; g < HPS; ++g) sc[g] *= sk;
        }
        for (uint g = 0; g < HPS; ++g) {
            const float sv = ok ? sc[g] : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float p = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + p;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = p;
        }
        const uint nb = min(32u, t1 - b0);
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < HPS; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < ng; ++g) {
        const ulong hc = ulong(kh * G + g0 + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
#define QE_ATTN_DECH(HD, HDV, HPS, name) \
    template [[host_name(name)]] kernel void attn_dech<HD, HDV, HPS>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DECH(256, 256, 2, "attn_dec3_256")
QE_ATTN_DECH(128, 128, 2, "attn_dec3_128")
QE_ATTN_DECH(256, 256, 4, "attn_dec4_256")
QE_ATTN_DECH(128, 128, 4, "attn_dec4_128")

// Round 35: kernels 3 / 4 (heads split over simdgroups) with kernel 10's loads: each lane reads its
// key row 16 bytes at a time (uint4) and its heads' queries 4 floats at a time (float4 from
// threadgroup memory). Per head the score is still sc += q0 k0 + q1 k1 + q2 k2 + q3 k3 over the words
// in order, so in the shim the partials equal attn_dec's bit for bit. Same grid and threadgroup
// memory as attn_dech. 11 = 4 heads per simdgroup, 12 = 2.
template <uint HD, uint HDV, uint HPS>
kernel void attn_dechv(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                       device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                       device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                       device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                       constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    constexpr uint NV = HDV / 32, CPT = 4 * HPS / 8, SPC = 4 / CPT;
    const uint kh = tg.x, G = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < G ? q[ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tg.y * CPT + sg / SPC, g0 = (sg % SPC) * HPS, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T || g0 >= G) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    const uint ng = min(HPS, G - g0);
    threadgroup const float4* q4 = (threadgroup const float4*)(qs + g0 * HD);
    float m[HPS], l[HPS], pr[HPS], o[HPS][NV];
    for (uint g = 0; g < HPS; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint t = b0 + lane;
        const bool ok = t < t1;
        float sc[HPS];
        for (uint g = 0; g < HPS; ++g) sc[g] = 0.0f;
        if (ok) {
            const ulong row = ulong(t) * a.nkv + kh;
            device const uint4* kr = (device const uint4*)(kc + row * HD);
            for (uint i4 = 0; i4 < HD / 16; ++i4) {
                const uint4 w4 = kr[i4];
                for (uint u = 0; u < 4; ++u) {
                    const uint w = w4[u];
                    const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                    for (uint g = 0; g < HPS; ++g) {
                        const float4 qg = q4[g * (HD / 4) + 4 * i4 + u];
                        sc[g] += qg.x * k0 + qg.y * k1 + qg.z * k2 + qg.w * k3;
                    }
                }
            }
            const float sk = ks[row];
            for (uint g = 0; g < HPS; ++g) sc[g] *= sk;
        }
        for (uint g = 0; g < HPS; ++g) {
            const float sv = ok ? sc[g] : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float p = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + p;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = p;
        }
        const uint nb = min(32u, t1 - b0);
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < HPS; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < ng; ++g) {
        const ulong hc = ulong(kh * G + g0 + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
#define QE_ATTN_DECHV(HD, HDV, HPS, name) \
    template [[host_name(name)]] kernel void attn_dechv<HD, HDV, HPS>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DECHV(256, 256, 4, "attn_dec11_256")
QE_ATTN_DECHV(128, 128, 4, "attn_dec11_128")
QE_ATTN_DECHV(256, 256, 2, "attn_dec12_256")
QE_ATTN_DECHV(128, 128, 2, "attn_dec12_128")

// Round 50: kernel 11 with the value loads of a full 32-key block issued 8 keys at a time.
template <uint HD, uint HDV, uint HPS>
kernel void attn_dechw(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                       device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                       device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                       device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                       constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], threadgroup float* qs [[threadgroup(0)]]) {
    constexpr uint NV = HDV / 32, CPT = 4 * HPS / 8, SPC = 4 / CPT;
    const uint kh = tg.x, G = a.nh / a.nkv, nchs = s.y_stride;
    for (uint e = tid; e < 8 * HD; e += 128) {
        const uint g = e / HD, d = e - g * HD;
        qs[e] = g < G ? q[ulong(kh * G + g) * a.q_stride + d] * a.scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tg.y * CPT + sg / SPC, g0 = (sg % SPC) * HPS, T = a.T;
    const uint t0 = c * a.chunk;
    if (c >= nchs || t0 >= T || g0 >= G) return;  // uniform over the simdgroup
    const uint t1 = min(T, t0 + a.chunk);
    const uint ng = min(HPS, G - g0);
    threadgroup const float4* q4 = (threadgroup const float4*)(qs + g0 * HD);
    float m[HPS], l[HPS], pr[HPS], o[HPS][NV];
    for (uint g = 0; g < HPS; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        for (uint i = 0; i < NV; ++i) o[g][i] = 0.0f;
    }
    for (uint b0 = t0; b0 < t1; b0 += 32) {
        const uint t = b0 + lane;
        const bool ok = t < t1;
        float sc[HPS];
        for (uint g = 0; g < HPS; ++g) sc[g] = 0.0f;
        if (ok) {
            const ulong row = ulong(t) * a.nkv + kh;
            device const uint4* kr = (device const uint4*)(kc + row * HD);
            for (uint i4 = 0; i4 < HD / 16; ++i4) {
                const uint4 w4 = kr[i4];
                for (uint u = 0; u < 4; ++u) {
                    const uint w = w4[u];
                    const float k0 = qe_b0(w), k1 = qe_b1(w), k2 = qe_b2(w), k3 = qe_b3(w);
                    for (uint g = 0; g < HPS; ++g) {
                        const float4 qg = q4[g * (HD / 4) + 4 * i4 + u];
                        sc[g] += qg.x * k0 + qg.y * k1 + qg.z * k2 + qg.w * k3;
                    }
                }
            }
            const float sk = ks[row];
            for (uint g = 0; g < HPS; ++g) sc[g] *= sk;
        }
        for (uint g = 0; g < HPS; ++g) {
            const float sv = ok ? sc[g] : -INFINITY;
            const float mn = max(m[g], simd_max(sv));
            const float corr = exp(m[g] - mn);
            const float p = ok ? exp(sv - mn) : 0.0f;
            l[g] = l[g] * corr + p;
            for (uint i = 0; i < NV; ++i) o[g][i] *= corr;
            m[g] = mn;
            pr[g] = p;
        }
        const uint nb = min(32u, t1 - b0);
        if (nb == 32) {
            // round 50: a full block of 32 keys loads the value words of 8 keys before using any
            // of them (more loads in flight); the products are added in the same order as below
            for (uint j0 = 0; j0 < 32; j0 += 8) {
                uint vw[8][NV / 4];
                float svb[8];
                for (uint jj = 0; jj < 8; ++jj) {
                    const ulong row = ulong(b0 + j0 + jj) * a.nkv + kh;
                    device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
                    for (uint i = 0; i < NV / 4; ++i) vw[jj][i] = vr[i];
                    svb[jj] = vs[row];
                }
                for (uint jj = 0; jj < 8; ++jj) {
                    const float svs = svb[jj];
                    float vv[NV];
                    for (uint i = 0; i < NV / 4; ++i) {
                        const uint w = vw[jj][i];
                        vv[4 * i] = qe_b0(w) * svs;
                        vv[4 * i + 1] = qe_b1(w) * svs;
                        vv[4 * i + 2] = qe_b2(w) * svs;
                        vv[4 * i + 3] = qe_b3(w) * svs;
                    }
                    for (uint g = 0; g < HPS; ++g) {
                        const float pj = simd_shuffle(pr[g], (ushort)(j0 + jj));
                        for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
                    }
                }
            }
            continue;
        }
        for (uint j = 0; j < nb; ++j) {
            const ulong row = ulong(b0 + j) * a.nkv + kh;
            device const uint* vr = (device const uint*)(vc + row * HDV) + lane * (NV / 4);
            const float svs = vs[row];
            float vv[NV];
            for (uint i = 0; i < NV / 4; ++i) {
                const uint w = vr[i];
                vv[4 * i] = qe_b0(w) * svs;
                vv[4 * i + 1] = qe_b1(w) * svs;
                vv[4 * i + 2] = qe_b2(w) * svs;
                vv[4 * i + 3] = qe_b3(w) * svs;
            }
            for (uint g = 0; g < HPS; ++g) {
                const float pj = simd_shuffle(pr[g], (ushort)j);
                for (uint i = 0; i < NV; ++i) o[g][i] += pj * vv[i];
            }
        }
    }
    for (uint g = 0; g < ng; ++g) {
        const ulong hc = ulong(kh * G + g0 + g) * nchs + c;
        for (uint i = 0; i < NV; ++i) po[hc * HDV + lane * NV + i] = o[g][i];
        const float L = simd_sum(l[g]);
        if (lane == 0) { pml[hc * 2] = m[g]; pml[hc * 2 + 1] = L; }
    }
}
#define QE_ATTN_DECHW(HD, HDV, HPS, name) \
    template [[host_name(name)]] kernel void attn_dechw<HD, HDV, HPS>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_DECHW(256, 256, 4, "attn_dec13_256")
QE_ATTN_DECHW(128, 128, 4, "attn_dec13_128")

// Prompt-chunk attention on the matrix units (pass 1, same output format as attn_flash mode 1).
// Threadgroup = (kv head kh, key chunk c, NSG query tokens); simdgroup sg takes token tg.z * NSG + sg and
// holds its G <= 8 query heads as the 8 rows of 8x8 matrices: Q (pre-scaled, zero rows past G) and the
// running output O stay in registers. Per tile of 16 keys the threadgroup converts the 8-bit K rows to
// floats (times the row scale) in threadgroup memory, each simdgroup computes S = Q K^T (8 x 16), the
// online softmax runs on 8 lanes (one row each), O is rescaled with a diagonal matrix only when a row
// maximum moved, then the same tile buffer takes the V rows and O += P V. K and V are read once per
// threadgroup instead of once per token, and the dot products run as simdgroup matrix products.
// HD, HDV: head dims (multiples of 8, at most 256), compile-time so the matrix arrays stay in registers.
// Threadgroup memory: 16 * max(HD, HDV) + NSG * 320 floats; NSG * 32 threads.
template <uint HD, uint HDV, uint NSG>
kernel void attn_mma(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                     device const float* ks [[buffer(2)]], device const char* vc [[buffer(3)]],
                     device const float* vs [[buffer(4)]], device float* po [[buffer(5)]],
                     device float* pml [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                     constant SeqArgs& s [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], threadgroup float* sm [[threadgroup(0)]]) {
    constexpr uint KT = 16, MD = HD > HDV ? HD : HDV, NB = HD / 8, NBV = HDV / 8;
    const uint kh = tg.x, c = tg.y, G = a.nh / a.nkv, nchs = s.y_stride;
    const uint tokf = tg.z * NSG;
    if (tokf >= s.nt || c >= nchs) return;  // uniform over the threadgroup
    const uint t0 = c * a.chunk;
    const uint tokl = min(s.nt, tokf + NSG) - 1;
    const uint Tl = a.T + tokl;  // keys seen by the last token of the threadgroup
    if (t0 >= Tl) return;        // uniform: no token here sees this chunk
    const uint tend = min(Tl, t0 + a.chunk);
    const uint tok = tokf + sg;
    const uint tokc = min(tok, s.nt - 1);
    const uint T = a.T + tokc;
    const bool live = tok < s.nt && t0 < T;
    threadgroup float* tile = sm;
    threadgroup float* my = sm + KT * MD + sg * 320;  // S [8][16], P [8][16], D [8][8]
    device const float* qt = q + ulong(tokc) * s.x_stride;
    simdgroup_float8x8 Q[NB], O[NBV];
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    QE_UNROLL
    for (uint b = 0; b < NB; ++b) {
        for (uint e = lane; e < 64; e += 32) {
            const uint r = e / 8, cc = e % 8;
            my[e] = r < G ? qt[ulong(kh * G + r) * a.q_stride + b * 8 + cc] * a.scale : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(Q[b], my, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    QE_UNROLL
    for (uint b = 0; b < NBV; ++b) O[b] = zero;
    for (uint e = lane; e < 64; e += 32) my[256 + e] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const uint tvis = min(T, tend);  // this token sees keys < tvis
    for (uint kt0 = t0; kt0 < tend; kt0 += KT) {
        for (uint e = tid; e < KT * HD; e += NSG * 32) {
            const uint j = e / HD, d = e - j * HD, t = kt0 + j;
            const ulong row = ulong(t) * a.nkv + kh;
            tile[e] = t < tend ? float(kc[row * HD + d]) * ks[row] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S0 = zero, S1 = zero;
        QE_UNROLL
        for (uint b = 0; b < NB; ++b) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, tile + b * 8, HD, ulong2(0, 0), true);
            simdgroup_load(k1, tile + 8 * HD + b * 8, HD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Q[b], k0, S0);
            simdgroup_multiply_accumulate(S1, Q[b], k1, S1);
        }
        simdgroup_store(S0, my, 16);
        simdgroup_store(S1, my + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = 1.0f;
        if (lane < 8) {
            const uint r = lane;
            float mx = -INFINITY;
            for (uint j = 0; j < KT; ++j)
                if (live && kt0 + j < tvis) mx = max(mx, my[r * 16 + j]);
            const float mn = max(m, mx);
            float sum = 0.0f;
            if (mn == -INFINITY) {
                for (uint j = 0; j < KT; ++j) my[128 + r * 16 + j] = 0.0f;
            } else {
                alpha = exp(m - mn);
                for (uint j = 0; j < KT; ++j) {
                    const float p = live && kt0 + j < tvis ? exp(my[r * 16 + j] - mn) : 0.0f;
                    my[128 + r * 16 + j] = p;
                    sum += p;
                }
                m = mn;
            }
            l = l * alpha + sum;
            my[256 + r * 9] = alpha;
        }
        const bool resc = simd_min(alpha != 1.0f ? 0u : 1u) == 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 P0, P1;
        simdgroup_load(P0, my + 128, 16);
        simdgroup_load(P1, my + 136, 16);
        if (resc) {
            simdgroup_float8x8 D;
            simdgroup_load(D, my + 256, 8);
            QE_UNROLL
            for (uint b = 0; b < NBV; ++b) simdgroup_multiply_accumulate(O[b], D, O[b], zero);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone is done with the K tile
        for (uint e = tid; e < KT * HDV; e += NSG * 32) {
            const uint j = e / HDV, d = e - j * HDV, t = kt0 + j;
            const ulong row = ulong(t) * a.nkv + kh;
            tile[e] = t < tend ? float(vc[row * HDV + d]) * vs[row] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        QE_UNROLL
        for (uint b = 0; b < NBV; ++b) {
            simdgroup_float8x8 v0, v1;
            simdgroup_load(v0, tile + b * 8, HDV);
            simdgroup_load(v1, tile + 8 * HDV + b * 8, HDV);
            simdgroup_multiply_accumulate(O[b], P0, v0, O[b]);
            simdgroup_multiply_accumulate(O[b], P1, v1, O[b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // before the next K tile overwrites V
    }
    if (!live) return;
    device float* pot = po + ulong(tok) * a.nh * nchs * HDV;
    device float* pmlt = pml + ulong(tok) * a.nh * nchs * 2;
    if (G == 8) {
        QE_UNROLL
        for (uint b = 0; b < NBV; ++b) simdgroup_store(O[b], pot + (ulong(kh) * 8 * nchs + c) * HDV + b * 8, ulong(nchs) * HDV);
    } else {
        QE_UNROLL
        for (uint b = 0; b < NBV; ++b) {
            simdgroup_store(O[b], my, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                const uint r = e / 8, cc = e % 8;
                if (r < G) pot[(ulong(kh * G + r) * nchs + c) * HDV + b * 8 + cc] = my[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane < G) {
        const ulong hc = ulong(kh * G + lane) * nchs + c;
        pmlt[hc * 2] = m;
        pmlt[hc * 2 + 1] = l;
    }
}

#define QE_ATTN_MMA(HD, HDV, NSG, name) \
    template [[host_name(name)]] kernel void attn_mma<HD, HDV, NSG>( \
        device const float*, device const char*, device const float*, device const char*, device const float*, \
        device float*, device float*, constant AttnArgs&, constant SeqArgs&, uint3, uint, uint, uint, threadgroup float*);
QE_ATTN_MMA(256, 256, 4, "attn_mma4_256")
QE_ATTN_MMA(256, 256, 8, "attn_mma8_256")
QE_ATTN_MMA(128, 128, 4, "attn_mma4_128")
QE_ATTN_MMA(128, 128, 8, "attn_mma8_128")
QE_ATTN_MMA(64, 64, 4, "attn_mma4_64")
QE_ATTN_MMA(64, 64, 8, "attn_mma8_64")
QE_ATTN_MMA(16, 16, 4, "attn_mma4_16")
QE_ATTN_MMA(16, 16, 8, "attn_mma8_16")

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

// Tiled GEMM for prompt chunks: one TR x TC output tile (weight rows x tokens) per threadgroup of
// 128 threads. Per 32-column step the threadgroup dequantizes TR weight rows (8 values per thread and
// job) and copies TC token rows into threadgroup memory, then the 4 simdgroups (2 x 2) each multiply
// a (TR/2) x (TC/2) block with 8x8 matrix products. The finished tile is staged transposed
// ([token][row]) so the stores of a token row are contiguous. Bigger tiles reuse each dequantized
// weight value for more tokens and each token value for more rows.
// Threadgroup memory: max(32 (TR + TC), TR TC) floats.
template <typename T, uint TR, uint TC>
kernel void gemm_tile(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                      device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                      device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]], threadgroup float* sm [[threadgroup(0)]]) {
    constexpr uint MR = TR / 16, MC = TC / 16;  // 8x8 blocks per simdgroup along rows / tokens
    const uint g = tg.z, row0 = tg.x * TR, tok0 = tg.y * TC;
    const uint2 gr = grp[g];
    if (tok0 >= gr.y || row0 >= a.nrows) return;  // uniform over the threadgroup
    const uint ntok = min(TC, gr.y - tok0), nrow = min(TR, a.nrows - row0);
    threadgroup float* Ws = sm;            // [row][k], TR x 32
    threadgroup float* Xs = sm + TR * 32;  // [token][k], TC x 32
    device const uchar* wz = w + offs[g];
    const uint nsub = a.ncols / 32;
    const uint r = tid / 4, part = tid % 4;  // job row (plus 32 per extra job) and its 8-value part
    device const uchar* wrow[TR / 32];
    device const float* xrow[TC / 32];
    for (uint i = 0; i < TR / 32; ++i) wrow[i] = wz + ulong(row0 + min(r + 32 * i, nrow - 1)) * a.row_bytes;
    for (uint i = 0; i < TC / 32; ++i) xrow[i] = x + ulong(xi[gr.x + tok0 + min(r + 32 * i, ntok - 1)]) * a.x_stride;
    const uint sr = (sg_id / 2) * (TR / 2), st = (sg_id % 2) * (TC / 2);
    simdgroup_float8x8 acc[MR][MC];
    for (uint i = 0; i < MR; ++i)
        for (uint j = 0; j < MC; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint sb = 0; sb < nsub; ++sb) {
        const uint blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
        for (uint i = 0; i < TR / 32; ++i) {
            float v[8];
            T::deq8(wrow[i] + ulong(blk) * T::BYTES, int(ib), int(part), v);
            const uint rr = r + 32 * i;
            for (int j = 0; j < 8; ++j) Ws[rr * 32 + part * 8 + j] = rr < nrow ? v[j] : 0.0f;
        }
        for (uint i = 0; i < TC / 32; ++i) {
            device const float* xp = xrow[i] + sb * 32 + part * 8;
            const uint tt = r + 32 * i;
            for (int j = 0; j < 8; ++j) Xs[tt * 32 + part * 8 + j] = tt < ntok ? xp[j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 am[MR], bm[MC];
            for (uint i = 0; i < MR; ++i) simdgroup_load(am[i], Ws + (sr + 8 * i) * 32 + kk, 32);
            for (uint j = 0; j < MC; ++j) simdgroup_load(bm[j], Xs + (st + 8 * j) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < MR; ++i)
                for (uint j = 0; j < MC; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // stage C transposed as [token][row] (TR floats per token), then store token rows
    for (uint i = 0; i < MR; ++i)
        for (uint j = 0; j < MC; ++j) simdgroup_store(acc[i][j], sm + (st + 8 * j) * TR + sr + 8 * i, TR, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TR * TC; e += 128) {
        const uint t = e / TR, rr = e - t * TR;
        if (t < ntok && rr < nrow) y[ulong(yi[gr.x + tok0 + t]) * a.y_stride + row0 + rr] = sm[e];
    }
}

#define QE_GEMM_TILE(T, name) \
    template [[host_name("gemmt_" name)]] kernel void gemm_tile<T, 32, 32>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, uint, threadgroup float*); \
    template [[host_name("gemmt64_" name)]] kernel void gemm_tile<T, 64, 32>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, uint, threadgroup float*); \
    template [[host_name("gemmtw_" name)]] kernel void gemm_tile<T, 64, 64>( \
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

// ================================================================ few-token GEMM (round 23)
// For groups of a few tokens (speculative-decoding verify passes, small MoE groups). gemm_grp walks
// the tokens outside the weight loop and decodes every weight once per token; here each lane decodes
// 8 weights once (deq8) and applies them to up to NT tokens held in registers, so a pass over 2 to 8
// tokens decodes and reads the weights once. Same group layout as gemm_grp; NR rows per simdgroup;
// groups with more than NT tokens are taken NT at a time.
template <typename T, int NR, int NT>
kernel void gemm_few(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                     device const ulong* offs [[buffer(4)]], device const uint2* grp [[buffer(5)]],
                     device const uint* xi [[buffer(6)]], device const uint* yi [[buffer(7)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint g = tg.z;
    const uint row0 = (tg.x * sgs + sg_id) * NR;
    if (row0 >= a.nrows) return;
    device const uchar* wz = w + offs[g];
    const uint nu = a.ncols / 8;  // 8-weight units per row
    const uint2 gr = grp[g];
    for (uint t0 = 0; t0 < gr.y; t0 += NT) {
        const uint nt = min(uint(NT), gr.y - t0);
        device const float* xz[NT];
        for (int t = 0; t < NT; ++t) xz[t] = x + ulong(xi[gr.x + t0 + min(uint(t), nt - 1)]) * a.x_stride;
        float acc[NR][NT];
        for (int r = 0; r < NR; ++r)
            for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
        for (int r = 0; r < NR; ++r) {
            if (row0 + r >= a.nrows) break;
            device const uchar* rowp = wz + ulong(row0 + r) * a.row_bytes;
            for (uint u = lane; u < nu; u += 32) {
                const uint sb = u >> 2, part = u & 3, blk = sb / T::SUBS, ib = sb - blk * T::SUBS;
                float wv[8];
                T::deq8(rowp + ulong(blk) * T::BYTES, int(ib), int(part), wv);
                for (int t = 0; t < NT; ++t) {
                    if (uint(t) >= nt) break;
                    device const float* xp = xz[t] + u * 8;
                    float sum = 0.0f;
                    for (int j = 0; j < 8; ++j) sum += wv[j] * xp[j];
                    acc[r][t] += sum;
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            if (uint(t) >= nt) break;
            device float* yz = y + ulong(yi[gr.x + t0 + t]) * a.y_stride;
            for (int r = 0; r < NR; ++r) {
                const float v = simd_sum(acc[r][t]);
                if (lane == 0 && row0 + r < a.nrows) yz[row0 + r] = v;
            }
        }
    }
}
#define QE_GEMM_N(T, name) \
    template [[host_name("gemmn_" name)]] kernel void gemm_few<T, 4, 8>( \
        device const uchar*, device const float*, device float*, constant GemvArgs&, device const ulong*, \
        device const uint2*, device const uint*, device const uint*, uint3, uint, uint, uint);
QE_GEMM_N(DQ_F32, "f32")
QE_GEMM_N(DQ_F16, "f16")
QE_GEMM_N(DQ_BF16, "bf16")
QE_GEMM_N(DQ_Q4_0, "q4_0")
QE_GEMM_N(DQ_Q8_0, "q8_0")
QE_GEMM_N(DQ_IQ4_NL, "iq4_nl")
QE_GEMM_N(DQ_Q4_K, "q4_k")
QE_GEMM_N(DQ_Q5_K, "q5_k")
QE_GEMM_N(DQ_Q6_K, "q6_k")
QE_GEMM_N(DQ_IQ4_XS, "iq4_xs")
QE_GEMM_N(DQ_IQ2_XXS, "iq2_xxs")
QE_GEMM_N(DQ_IQ2_XS, "iq2_xs")
QE_GEMM_N(DQ_IQ2_S, "iq2_s")
QE_GEMM_N(DQ_IQ3_XXS, "iq3_xxs")
QE_GEMM_N(DQ_IQ3_S, "iq3_s")
QE_GEMM_N(DQ_IQ1_S, "iq1_s")
QE_GEMM_N(DQ_IQ1_M, "iq1_m")

// ---------------------------------------------------------------- round 40: QSA sparse attention picker
// Each attention layer has a small indexer. Per token: a raw key (k_proj, dim floats). Every bs tokens:
// the mean of the block's raw keys, normed with k_norm (RMS, or layer norm when a.ln) and rotated at
// the block's position (bcs row b), is one pooled key. A query (q_proj: nhi heads of dim, q_norm per
// head, rotated at its own position; rms_norm_rows and rope) scores every finished block as the sum
// over heads of relu(q_h . key_b); the k best blocks and the unfinished block's tokens are the keys the
// attention reads (attn_decs / attn_decode_partial_sp).
struct QsaArgs { uint dim; uint bs; uint b0; uint pos0; uint nt; uint rd; uint roff; uint neox;
                 uint ln; float eps; float add; uint nb; uint k; uint nhi; };

// pooled keys of blocks b0 + group: raw rows from src (token t >= pos0: row t - pos0) or from the ring
// (tokens of a block that began before this call). One simdgroup per block; dim <= 256.
kernel void qsa_pool(device const float* src [[buffer(0)]], device const float* ring [[buffer(1)]],
                     device float* pool [[buffer(2)]], device const float* w [[buffer(3)]],
                     device const float* bcs [[buffer(4)]], constant QsaArgs& a [[buffer(5)]],
                     uint gx [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                     threadgroup float* xs [[threadgroup(0)]]) {
    const uint b = a.b0 + gx;
    for (uint d = lane; d < a.dim; d += 32) {
        float s = 0;
        for (uint j = 0; j < a.bs; ++j) {
            const uint t = b * a.bs + j;
            s += t >= a.pos0 ? src[ulong(t - a.pos0) * a.dim + d] : ring[(t % a.bs) * a.dim + d];
        }
        xs[d] = s / float(a.bs);
    }
    float mu = 0;
    if (a.ln) {
        for (uint d = lane; d < a.dim; d += 32) mu += xs[d];
        mu = simd_sum(mu) / float(a.dim);
    }
    float ss = 0;
    for (uint d = lane; d < a.dim; d += 32) ss += (xs[d] - mu) * (xs[d] - mu);
    ss = simd_sum(ss);
    const float sc = rsqrt(ss / float(a.dim) + a.eps);
    for (uint d = lane; d < a.dim; d += 32) xs[d] = (xs[d] - mu) * sc * (w[d] + a.add);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = pool + ulong(b) * a.dim;
    device const float* cs = bcs + ulong(b) * a.rd;
    const uint h = a.rd / 2;
    for (uint d = lane; d < a.dim; d += 32) {
        float y = xs[d];
        if (d >= a.roff && d - a.roff < a.rd) {
            const uint r = d - a.roff;
            const uint i = a.neox ? r % h : r / 2;
            const uint i0 = a.neox ? i : 2 * i, i1 = a.neox ? i + h : 2 * i + 1;
            const bool first = a.neox ? r < h : (r & 1u) == 0;
            const float c = cs[i], sn = cs[h + i];
            const float x0 = xs[a.roff + i0], x1 = xs[a.roff + i1];
            y = first ? x0 * c - x1 * sn : x0 * sn + x1 * c;
        }
        out[d] = y;
    }
}

// the raw keys of the last min(nt, bs) tokens go to ring row t % bs (the unfinished block). Grid (dim, rows) threads.
kernel void qsa_ring(device const float* src [[buffer(0)]], device float* ring [[buffer(1)]],
                     constant QsaArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, j = gid.y, m = min(a.nt, a.bs);
    if (d >= a.dim || j >= m) return;
    const uint t = a.pos0 + a.nt - m + j;
    ring[(t % a.bs) * a.dim + d] = src[ulong(t - a.pos0) * a.dim + d];
}

// score of finished block b = group * 256 + thread: sum over the nhi (<= 8) query heads of relu(q_h . key_b).
// The queries sit in threadgroup memory (nhi * dim floats, dim a multiple of 4).
kernel void qsa_score(device const float* q [[buffer(0)]], device const float* pool [[buffer(1)]],
                      device float* sc [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                      uint gx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      threadgroup float* qs [[threadgroup(0)]]) {
    for (uint e = tid; e < a.nhi * a.dim; e += 256) qs[e] = q[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = gx * 256 + tid;
    if (b >= a.nb) return;
    device const float4* kr = (device const float4*)(pool + ulong(b) * a.dim);
    threadgroup const float4* q4 = (threadgroup const float4*)qs;
    const uint n4 = a.dim / 4;
    float s[8];
    for (uint h = 0; h < 8; ++h) s[h] = 0.0f;
    for (uint i = 0; i < n4; ++i) {
        const float4 k = kr[i];
        for (uint h = 0; h < a.nhi; ++h) {
            const float4 x = q4[h * n4 + i];
            s[h] += x.x * k.x + x.y * k.y + x.z * k.z + x.w * k.w;
        }
    }
    float tot = 0.0f;
    for (uint h = 0; h < a.nhi; ++h) tot += max(s[h], 0.0f);
    sc[b] = tot;
}

// The a.k best of a.nb block scores (all >= 0), ties to the lower block, written in block order to sel.
// One threadgroup of 1024 threads; thread i holds blocks [i per, (i + 1) per), per = ceil(nb / 1024) <= 32.
// The k-th best value is found bit by bit (31 counting rounds on the scores' bit patterns, which order
// like the values for non-negative floats); then every thread knows how many of its blocks to keep
// from two prefix sums (ties counted in block order). Threadgroup memory: 1121 words.
kernel void qsa_topk(device const float* sc [[buffer(0)]], device uint* sel [[buffer(1)]],
                     constant QsaArgs& a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     threadgroup float* tm [[threadgroup(0)]]) {
    const uint nb = a.nb, K = a.k, per = (nb + 1023) / 1024;
    const uint b0 = tid * per, nv = b0 < nb ? min(per, nb - b0) : 0u;
    uint u[32];
    for (uint j = 0; j < 32; ++j) u[j] = j < nv ? (as_type<uint>(max(sc[b0 + j], 0.0f)) & 0x7fffffffu) : 0u;
    uint tau = 0;
    for (int bit = 30; bit >= -1; --bit) {
        // the last round (bit -1) counts the blocks strictly above tau
        const uint cand = bit >= 0 ? (tau | (1u << uint(bit))) : tau;
        float c = 0.0f;
        for (uint j = 0; j < 32; ++j) c += (j < nv && (bit >= 0 ? u[j] >= cand : u[j] > cand)) ? 1.0f : 0.0f;
        c = simd_sum(c);
        threadgroup float* r = tm + uint(bit + 2) % 2 * 32;
        if (lane == 0) r[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 32; ++i) tot += r[i];
        if (bit >= 0) { if (tot >= float(K)) tau = cand; }
        else tm[64] = tot;  // read below after the next barrier
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint need = K - uint(tm[64]);  // ties at tau to keep, lowest blocks first
    uint ngt = 0, neq = 0;
    for (uint j = 0; j < 32; ++j) {
        ngt += (j < nv && u[j] > tau) ? 1u : 0u;
        neq += (j < nv && u[j] == tau) ? 1u : 0u;
    }
    threadgroup uint* E = (threadgroup uint*)(tm + 65);
    threadgroup uint* S = E + 1024;
    // exclusive prefix sums over the threads in order (lane 0 of each simdgroup, then thread 0):
    // first of the ties, then of the blocks each thread keeps
    E[tid] = neq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint s = 0;
        for (uint i = 0; i < 32; ++i) { const uint x = E[sg * 32 + i]; E[sg * 32 + i] = s; s += x; }
        S[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s = 0;
        for (uint i = 0; i < 32; ++i) { const uint x = S[i]; S[i] = s; s += x; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eqb = E[tid] + S[sg];
    const uint take = eqb >= need ? 0u : min(neq, need - eqb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    E[tid] = ngt + take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint s = 0;
        for (uint i = 0; i < 32; ++i) { const uint x = E[sg * 32 + i]; E[sg * 32 + i] = s; s += x; }
        S[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s = 0;
        for (uint i = 0; i < 32; ++i) { const uint x = S[i]; S[i] = s; s += x; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = E[tid] + S[sg], te = 0;
    for (uint j = 0; j < 32; ++j) {
        if (j >= nv) break;
        bool keep = u[j] > tau;
        if (!keep && u[j] == tau && te < take) { keep = true; ++te; }
        if (keep && at < K) sel[at++] = b0 + j;
    }
}
