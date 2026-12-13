// CPU reference dequantization for GGUF block formats. Written from the block-layout
// specifications (field order, scale encodings, codebook indexing). Original code.
// These routines are the golden reference that every GPU kernel is tested against.
#include "quant.h"
#include <vector>

namespace qe {

#include "iq_tables.inc"

static const int8_t IQ4NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,  38,  53,  69,  89,  113};

// 7 sign bits + 1 implied parity bit (the 8th sign makes the count of negatives even).
struct SignTable {
    uint8_t v[128];
    SignTable() {
        for (int i = 0; i < 128; ++i) {
            int pop = __builtin_popcount((unsigned)i);
            v[i] = (uint8_t)(i | ((pop & 1) ? 0x80 : 0));
        }
    }
};
static const SignTable SIGNS;

static inline float sgn(uint8_t signs, int j) { return (signs >> j) & 1 ? -1.0f : 1.0f; }
static inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static inline float rdh(const uint8_t* p) { return half_to_float(rd16(p)); }
// i-th signed byte of a packed grid entry
static inline int g8(uint64_t g, int i) { return (int)(uint8_t)(g >> (8 * i)); }

static const QTraits TRAITS[T_COUNT_] = {
    /* 0 */ {"F32", 1, 4, true},       /* 1 */ {"F16", 1, 2, true},
    /* 2 */ {"Q4_0", 32, 18, true},    /* 3 */ {"Q4_1", 32, 20, true},
    /* 4 */ {nullptr, 0, 0, false},    /* 5 */ {nullptr, 0, 0, false},
    /* 6 */ {"Q5_0", 32, 22, true},    /* 7 */ {"Q5_1", 32, 24, true},
    /* 8 */ {"Q8_0", 32, 34, true},    /* 9 */ {"Q8_1", 32, 36, false},
    /*10 */ {"Q2_K", 256, 84, true},   /*11 */ {"Q3_K", 256, 110, true},
    /*12 */ {"Q4_K", 256, 144, true},  /*13 */ {"Q5_K", 256, 176, true},
    /*14 */ {"Q6_K", 256, 210, true},  /*15 */ {"Q8_K", 256, 292, false},
    /*16 */ {"IQ2_XXS", 256, 66, true},/*17 */ {"IQ2_XS", 256, 74, true},
    /*18 */ {"IQ3_XXS", 256, 98, true},/*19 */ {"IQ1_S", 256, 50, true},
    /*20 */ {"IQ4_NL", 32, 18, true},  /*21 */ {"IQ3_S", 256, 110, true},
    /*22 */ {"IQ2_S", 256, 82, true},  /*23 */ {"IQ4_XS", 256, 136, true},
    /*24 */ {"I8", 1, 1, false},       /*25 */ {"I16", 1, 2, false},
    /*26 */ {"I32", 1, 4, false},      /*27 */ {"I64", 1, 8, false},
    /*28 */ {"F64", 1, 8, false},      /*29 */ {"IQ1_M", 256, 56, true},
    /*30 */ {"BF16", 1, 2, true},      /*31 */ {nullptr, 0, 0, false},
    /*32 */ {nullptr, 0, 0, false},    /*33 */ {nullptr, 0, 0, false},
    /*34 */ {"TQ1_0", 256, 54, false}, /*35 */ {"TQ2_0", 256, 66, false},
    /*36 */ {nullptr, 0, 0, false},    /*37 */ {nullptr, 0, 0, false},
    /*38 */ {nullptr, 0, 0, false},    /*39 */ {"MXFP4", 32, 17, false},
};
static const QTraits UNKNOWN = {"UNKNOWN", 0, 0, false};

const QTraits& qtraits(uint32_t t) {
    if (t >= T_COUNT_ || TRAITS[t].name == nullptr) return UNKNOWN;
    return TRAITS[t];
}
const char* qname(uint32_t t) { return qtraits(t).name; }
uint64_t qrow_bytes(uint32_t t, int64_t n) {
    const QTraits& q = qtraits(t);
    if (q.block == 0) return 0;
    return (uint64_t)(n / q.block) * (uint64_t)q.bytes;
}
double qbpw(uint32_t t) {
    const QTraits& q = qtraits(t);
    return q.block ? 8.0 * q.bytes / q.block : 0.0;
}

// ---------------------------------------------------------------- 32-element formats
static void dq_q4_0(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* q = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = ((q[j] & 0xF) - 8) * d;
        y[j + 16] = ((q[j] >> 4) - 8) * d;
    }
}
static void dq_q4_1(const uint8_t* b, float* y) {
    float d = rdh(b), m = rdh(b + 2);
    const uint8_t* q = b + 4;
    for (int j = 0; j < 16; ++j) {
        y[j] = (q[j] & 0xF) * d + m;
        y[j + 16] = (q[j] >> 4) * d + m;
    }
}
static void dq_q5_0(const uint8_t* b, float* y) {
    float d = rdh(b);
    uint32_t qh = rd32(b + 2);
    const uint8_t* q = b + 6;
    for (int j = 0; j < 16; ++j) {
        int hi0 = (qh >> j) & 1, hi1 = (qh >> (j + 16)) & 1;
        y[j] = (((q[j] & 0xF) | (hi0 << 4)) - 16) * d;
        y[j + 16] = (((q[j] >> 4) | (hi1 << 4)) - 16) * d;
    }
}
static void dq_q5_1(const uint8_t* b, float* y) {
    float d = rdh(b), m = rdh(b + 2);
    uint32_t qh = rd32(b + 4);
    const uint8_t* q = b + 8;
    for (int j = 0; j < 16; ++j) {
        int hi0 = (qh >> j) & 1, hi1 = (qh >> (j + 16)) & 1;
        y[j] = ((q[j] & 0xF) | (hi0 << 4)) * d + m;
        y[j + 16] = ((q[j] >> 4) | (hi1 << 4)) * d + m;
    }
}
static void dq_q8_0(const uint8_t* b, float* y) {
    float d = rdh(b);
    const int8_t* q = (const int8_t*)(b + 2);
    for (int j = 0; j < 32; ++j) y[j] = q[j] * d;
}
static void dq_iq4_nl(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* q = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * IQ4NL_VALUES[q[j] & 0xF];
        y[j + 16] = d * IQ4NL_VALUES[q[j] >> 4];
    }
}

// ---------------------------------------------------------------- K-quants (256)
// 6-bit scale/min pairs packed into 12 bytes (Q4_K, Q5_K)
static inline void k_scale_min(int j, const uint8_t* s, int* sc, int* mn) {
    if (j < 4) {
        *sc = s[j] & 63;
        *mn = s[j + 4] & 63;
    } else {
        *sc = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        *mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}
// layout: scales[16], qs[64], d, dmin
static void dq_q2_k(const uint8_t* b, float* y) {
    const uint8_t* sc = b;
    const uint8_t* q = b + 16;
    float d = rdh(b + 80), dmin = rdh(b + 82);
    int is = 0;
    for (int half = 0; half < 2; ++half) {
        for (int shift = 0; shift < 8; shift += 2) {
            for (int part = 0; part < 2; ++part) {
                uint8_t s = sc[is++];
                float dl = d * (s & 0xF), ml = dmin * (s >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16 * part] >> shift) & 3) - ml;
            }
        }
        q += 32;
    }
}
// layout: hmask[32], qs[64], scales[12], d
static void dq_q3_k(const uint8_t* b, float* y) {
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const uint8_t* s = b + 96;
    float d = rdh(b + 108);
    // 16 six-bit scales: low 4 bits from bytes 0..7 (two nibbles each), high 2 bits from bytes 8..11
    int scales[16];
    for (int i = 0; i < 16; ++i) {
        int lo = (i < 8) ? (s[i] & 0xF) : (s[i - 8] >> 4);
        int hi = (s[8 + (i % 4)] >> (2 * (i / 4))) & 3;
        scales[i] = (lo | (hi << 4)) - 32;
    }
    int is = 0;
    uint8_t m = 1;
    for (int half = 0; half < 2; ++half) {
        for (int shift = 0; shift < 8; shift += 2) {
            for (int part = 0; part < 2; ++part) {
                float dl = d * scales[is++];
                for (int l = 0; l < 16; ++l) {
                    int idx = l + 16 * part;
                    int v = ((q[idx] >> shift) & 3) - ((hm[idx] & m) ? 0 : 4);
                    *y++ = dl * v;
                }
            }
            m <<= 1;
        }
        q += 32;
    }
}
// layout: d, dmin, scales[12], qs[128]
static void dq_q4_k(const uint8_t* b, float* y) {
    float d = rdh(b), dmin = rdh(b + 2);
    const uint8_t* s = b + 4;
    const uint8_t* q = b + 16;
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        k_scale_min(2 * j, s, &sc0, &m0);
        k_scale_min(2 * j + 1, s, &sc1, &m1);
        for (int l = 0; l < 32; ++l) *y++ = d * sc0 * (q[l] & 0xF) - dmin * m0;
        for (int l = 0; l < 32; ++l) *y++ = d * sc1 * (q[l] >> 4) - dmin * m1;
        q += 32;
    }
}
// layout: d, dmin, scales[12], qh[32], qs[128]
static void dq_q5_k(const uint8_t* b, float* y) {
    float d = rdh(b), dmin = rdh(b + 2);
    const uint8_t* s = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* q = b + 48;
    for (int j = 0; j < 4; ++j) {
        int sc0, m0, sc1, m1;
        k_scale_min(2 * j, s, &sc0, &m0);
        k_scale_min(2 * j + 1, s, &sc1, &m1);
        for (int l = 0; l < 32; ++l)
            *y++ = d * sc0 * ((q[l] & 0xF) | (((qh[l] >> (2 * j)) & 1) << 4)) - dmin * m0;
        for (int l = 0; l < 32; ++l)
            *y++ = d * sc1 * ((q[l] >> 4) | (((qh[l] >> (2 * j + 1)) & 1) << 4)) - dmin * m1;
        q += 32;
    }
}
// layout: ql[128], qh[64], scales[16] (int8), d
static void dq_q6_k(const uint8_t* b, float* y) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    float d = rdh(b + 208);
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            int g = l / 16;
            int v0 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int v1 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int v2 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int v3 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[g + 0] * v0;
            y[l + 32] = d * sc[g + 2] * v1;
            y[l + 64] = d * sc[g + 4] * v2;
            y[l + 96] = d * sc[g + 6] * v3;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// ---------------------------------------------------------------- IQ formats (256)
// layout: d, qs[64] as 32 x u16: per 32 weights two u32: 4 grid bytes, then 4x7 sign bits + 4-bit scale
static void dq_iq2_xxs(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* q = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* grid_idx = q + 8 * ib;
        uint32_t aux = rd32(q + 8 * ib + 4);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            uint64_t g = QE_IQ2XXS_GRID[grid_idx[l]];
            uint8_t s = SIGNS.v[(aux >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) *y++ = db * g8(g, j) * sgn(s, j);
        }
    }
}
// layout: d, qs[32] u16 (9-bit grid index | 7-bit sign index), scales[8]
static void dq_iq2_xs(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* q = b + 2;
    const uint8_t* sc = b + 66;
    for (int ib = 0; ib < 8; ++ib) {
        float db0 = d * (0.5f + (sc[ib] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (sc[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            uint16_t v = rd16(q + 2 * (4 * ib + l));
            uint64_t g = QE_IQ2XS_GRID[v & 511];
            uint8_t s = SIGNS.v[v >> 9];
            float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) *y++ = dl * g8(g, j) * sgn(s, j);
        }
    }
}
// layout: d, qs[32] (grid low bits), signs[32], qh[8], scales[8]
static void dq_iq2_s(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* qs = b + 2;
    const uint8_t* signs = b + 34;
    const uint8_t* qh = b + 66;
    const uint8_t* sc = b + 74;
    for (int ib = 0; ib < 8; ++ib) {
        float db0 = d * (0.5f + (sc[ib] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (sc[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            int idx = qs[4 * ib + l] | (((qh[ib] >> (2 * l)) & 3) << 8);
            uint64_t g = QE_IQ2S_GRID[idx];
            uint8_t s = signs[4 * ib + l];
            float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) *y++ = dl * g8(g, j) * sgn(s, j);
        }
    }
}
// layout: d, qs[64] grid indices, then 8 x u32 (4x7 sign bits + 4-bit scale)
static void dq_iq3_xxs(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* qs = b + 2;
    const uint8_t* ss = b + 66;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux = rd32(ss + 4 * ib);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            uint8_t s = SIGNS.v[(aux >> (7 * l)) & 127];
            uint32_t g0 = QE_IQ3XXS_GRID[qs[8 * ib + 2 * l]];
            uint32_t g1 = QE_IQ3XXS_GRID[qs[8 * ib + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) *y++ = db * g8(g0, j) * sgn(s, j);
            for (int j = 0; j < 4; ++j) *y++ = db * g8(g1, j) * sgn(s, j + 4);
        }
    }
}
// layout: d, qs[64], qh[8], signs[32], scales[4]
static void dq_iq3_s(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* signs = b + 74;
    const uint8_t* sc = b + 106;
    for (int ib = 0; ib < 8; ++ib) {
        int nib = (ib & 1) ? (sc[ib / 2] >> 4) : (sc[ib / 2] & 0xF);
        float db = d * (1 + 2 * nib);
        for (int l = 0; l < 4; ++l) {
            int i0 = qs[8 * ib + 2 * l] | (((qh[ib] >> (2 * l)) & 1) << 8);
            int i1 = qs[8 * ib + 2 * l + 1] | (((qh[ib] >> (2 * l + 1)) & 1) << 8);
            uint32_t g0 = QE_IQ3S_GRID[i0], g1 = QE_IQ3S_GRID[i1];
            uint8_t s = signs[4 * ib + l];
            for (int j = 0; j < 4; ++j) *y++ = db * g8(g0, j) * sgn(s, j);
            for (int j = 0; j < 4; ++j) *y++ = db * g8(g1, j) * sgn(s, j + 4);
        }
    }
}
// layout: d, scales_h (u16), scales_l[4], qs[128]
static void dq_iq4_xs(const uint8_t* b, float* y) {
    float d = rdh(b);
    uint16_t sh = rd16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* q = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j] = dl * IQ4NL_VALUES[q[j] & 0xF];
            y[j + 16] = dl * IQ4NL_VALUES[q[j] >> 4];
        }
        y += 32;
        q += 16;
    }
}
// IQ1 grids hold values in {-1,0,1} stored as signed bytes.
static const float IQ1_DELTA = 0.125f;
// layout: d, qs[32], qh[8] u16 (3-bit scale | sign of delta | 4x3 grid high bits)
static void dq_iq1_s(const uint8_t* b, float* y) {
    float d = rdh(b);
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 34;
    for (int ib = 0; ib < 8; ++ib) {
        uint16_t h = rd16(qh + 2 * ib);
        float dl = d * (2 * ((h >> 12) & 7) + 1);
        float delta = (h & 0x8000) ? -IQ1_DELTA : IQ1_DELTA;
        for (int l = 0; l < 4; ++l) {
            uint64_t g = QE_IQ1S_GRID[qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8)];
            for (int j = 0; j < 8; ++j) *y++ = dl * ((int8_t)(uint8_t)(g >> (8 * j)) + delta);
        }
    }
}
// layout: qs[32], qh[16], scales[8] (4 x u16; the fp16 block scale is spread over their top nibbles)
static void dq_iq1_m(const uint8_t* b, float* y) {
    const uint8_t* qs = b;
    const uint8_t* qh = b + 32;
    const uint8_t* scb = b + 48;
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) sc[i] = rd16(scb + 2 * i);
    uint16_t dbits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) |
                                (sc[3] & 0xF000));
    float d = half_to_float(dbits);
    for (int ib = 0; ib < 8; ++ib) {
        int s0 = (sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7;
        int s1 = (sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7;
        float dl0 = d * (2 * s0 + 1), dl1 = d * (2 * s1 + 1);
        for (int l = 0; l < 4; ++l) {
            uint8_t h = qh[2 * ib + l / 2];
            int hi = (l & 1) ? (h >> 4) : (h & 0xF);
            int idx = qs[4 * ib + l] | ((hi & 7) << 8);
            float delta = (hi & 8) ? -IQ1_DELTA : IQ1_DELTA;
            float dl = l < 2 ? dl0 : dl1;
            uint64_t g = QE_IQ1S_GRID[idx];
            for (int j = 0; j < 8; ++j) *y++ = dl * ((int8_t)(uint8_t)(g >> (8 * j)) + delta);
        }
    }
}

typedef void (*BlockFn)(const uint8_t*, float*);

static BlockFn block_fn(uint32_t t) {
    switch (t) {
        case T_Q4_0: return dq_q4_0;
        case T_Q4_1: return dq_q4_1;
        case T_Q5_0: return dq_q5_0;
        case T_Q5_1: return dq_q5_1;
        case T_Q8_0: return dq_q8_0;
        case T_IQ4_NL: return dq_iq4_nl;
        case T_Q2_K: return dq_q2_k;
        case T_Q3_K: return dq_q3_k;
        case T_Q4_K: return dq_q4_k;
        case T_Q5_K: return dq_q5_k;
        case T_Q6_K: return dq_q6_k;
        case T_IQ2_XXS: return dq_iq2_xxs;
        case T_IQ2_XS: return dq_iq2_xs;
        case T_IQ2_S: return dq_iq2_s;
        case T_IQ3_XXS: return dq_iq3_xxs;
        case T_IQ3_S: return dq_iq3_s;
        case T_IQ4_XS: return dq_iq4_xs;
        case T_IQ1_S: return dq_iq1_s;
        case T_IQ1_M: return dq_iq1_m;
        default: return nullptr;
    }
}

void dequant_row(uint32_t t, const void* src, float* dst, int64_t n) {
    const uint8_t* p = (const uint8_t*)src;
    switch (t) {
        case T_F32: std::memcpy(dst, p, (size_t)n * 4); return;
        case T_F16:
            for (int64_t i = 0; i < n; ++i) dst[i] = half_to_float(rd16(p + 2 * i));
            return;
        case T_BF16:
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_float(rd16(p + 2 * i));
            return;
        default: break;
    }
    const QTraits& q = qtraits(t);
    BlockFn fn = block_fn(t);
    QE_CHECK(fn != nullptr && q.block > 0, "dequant not implemented for type %u (%s)", t, q.name);
    QE_CHECK(n % q.block == 0, "row length %lld not a multiple of block %d", (long long)n, q.block);
    int64_t nb = n / q.block;
    for (int64_t i = 0; i < nb; ++i) fn(p + i * q.bytes, dst + i * q.block);
}

float dot_row_ref(uint32_t t, const void* row, const float* x, int64_t n) {
    std::vector<float> tmp((size_t)n);
    dequant_row(t, row, tmp.data(), n);
    double acc = 0;
    for (int64_t i = 0; i < n; ++i) acc += (double)tmp[i] * x[i];
    return (float)acc;
}

}  // namespace qe
