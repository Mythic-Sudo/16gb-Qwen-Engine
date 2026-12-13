// Quantized block formats: traits and CPU reference dequantization.
// Implemented from the published block layouts. Original code.
#pragma once
#include "common.h"

namespace qe {

enum QType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8,
    T_Q8_1 = 9, T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21,
    T_IQ2_S = 22, T_IQ4_XS = 23, T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28,
    T_IQ1_M = 29, T_BF16 = 30, T_TQ1_0 = 34, T_TQ2_0 = 35, T_MXFP4 = 39,
    T_COUNT_ = 40,
};

struct QTraits {
    const char* name;
    int block;      // elements per block (0 = unknown type)
    int bytes;      // bytes per block
    bool dequant;   // CPU dequant implemented
};

const QTraits& qtraits(uint32_t t);
const char* qname(uint32_t t);
// bytes for n elements (n must be a multiple of the block size)
uint64_t qrow_bytes(uint32_t t, int64_t n);
// bits per weight
double qbpw(uint32_t t);

// Dequantize n consecutive elements starting at a block boundary.
void dequant_row(uint32_t t, const void* src, float* dst, int64_t n);

// Reference dot product of a quantized row (n elements) with an f32 vector.
float dot_row_ref(uint32_t t, const void* row, const float* x, int64_t n);

}  // namespace qe
