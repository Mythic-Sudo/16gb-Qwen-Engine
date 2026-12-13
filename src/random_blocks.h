// Random but well-formed quantized rows for kernel tests (finite fp16 scales). Original code.
#pragma once
#include "quant.h"
#include <random>
#include <vector>

namespace qe {

inline void fill_random_row(uint32_t type, uint8_t* row, size_t row_bytes, std::mt19937& rng) {
    const QTraits& q = qtraits(type);
    for (size_t i = 0; i < row_bytes; ++i) row[i] = (uint8_t)rng();
    auto put_half = [&](size_t off) {
        uint16_t h = float_to_half(0.001f + (rng() % 1000) * 1e-5f);
        std::memcpy(&row[off], &h, 2);
    };
    if (type == T_F16) {
        for (size_t i = 0; i < row_bytes; i += 2) { uint16_t h = float_to_half((int)(rng() % 2000 - 1000) * 1e-3f); std::memcpy(&row[i], &h, 2); }
        return;
    }
    if (type == T_F32) {
        for (size_t i = 0; i < row_bytes; i += 4) { float f = (int)(rng() % 2000 - 1000) * 1e-3f; std::memcpy(&row[i], &f, 4); }
        return;
    }
    if (type == T_BF16) {
        for (size_t i = 0; i < row_bytes; i += 2) row[i + 1] = (uint8_t)((0x3C + rng() % 4) | (rng() & 0x80));
        return;
    }
    for (size_t blk = 0; blk < row_bytes / (size_t)q.bytes; ++blk) {
        size_t o = blk * (size_t)q.bytes;
        switch (type) {
            case T_Q4_1: case T_Q5_1: case T_Q4_K: case T_Q5_K: put_half(o); put_half(o + 2); break;
            case T_Q2_K: put_half(o + 80); put_half(o + 82); break;
            case T_Q3_K: put_half(o + 108); break;
            case T_Q6_K: put_half(o + 208); break;
            case T_IQ1_M: {
                uint8_t* s = &row[o + 48];
                uint16_t h = float_to_half(0.01f);
                for (int i = 0; i < 4; ++i) s[2 * i + 1] = (uint8_t)((s[2 * i + 1] & 0x0F) | (((h >> (4 * i)) & 0xF) << 4));
                break;
            }
            default: put_half(o); break;
        }
    }
}

}  // namespace qe
