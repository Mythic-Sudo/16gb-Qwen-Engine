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
