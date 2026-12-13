// Self-checks that need no oracle: fp16 conversions, block traits. Original code.
#include "common.h"
#include "quant.h"
#include <cmath>
using namespace qe;
int main() {
    int fails = 0;
    // every finite half -> float -> half must round-trip exactly
    for (uint32_t h = 0; h < 65536; ++h) {
        uint16_t x = (uint16_t)h;
        if (((x >> 10) & 0x1F) == 0x1F) continue;
        float f = half_to_float(x);
        uint16_t back = float_to_half(f);
        if (back != x) { if (fails++ < 5) std::printf("half roundtrip fail %04x -> %g -> %04x\n", x, f, back); }
    }
    // known values
    if (half_to_float(0x3C00) != 1.0f || half_to_float(0xC000) != -2.0f || half_to_float(0x0001) != std::ldexp(1.0f, -24)) {
        std::printf("half known-value fail\n"); fails++;
    }
    if (float_to_half(65520.0f) != 0x7C00) { std::printf("overflow rounding fail\n"); fails++; }
    // traits: bytes per block consistent with bits per weight of the published layouts
    struct { uint32_t t; double bpw; } exp[] = {{T_Q8_0, 8.5}, {T_Q4_K, 4.5}, {T_Q6_K, 6.5625}, {T_IQ3_XXS, 3.0625},
        {T_IQ3_S, 3.4375}, {T_IQ2_XXS, 2.0625}, {T_IQ2_S, 2.5625}, {T_IQ4_XS, 4.25}};
    for (auto& e : exp) if (std::fabs(qbpw(e.t) - e.bpw) > 1e-9) { std::printf("bpw %s %g != %g\n", qname(e.t), qbpw(e.t), e.bpw); fails++; }
    std::printf(fails ? "test_quant: %d FAILURES\n" : "test_quant: ok\n", fails);
    return fails ? 1 : 0;
}
