#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

struct Mxfp6WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
};

// Validates an MXFP6 (mxfp6_e3m2_g32_e8m0 or mxfp6_e2m3_g32_e8m0) Weight in g32_scale_rows16_v1.
Mxfp6WeightGeometry validate_mxfp6_weight(const Weight& weight, const char* operation);

struct Mxfp6Operands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;  // packed 4-to-3 bytes [rows, (k / 4) * 3]
    const std::uint8_t* scales; // UE8M0 [rows / 16][k / 32][16]
    int rows, k, tokens;
};

inline Mxfp6Operands mxfp6_operands(const Tensor& x, const Weight& w) {
    return {static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), w.n, w.k, x.ne[1]};
}

} // namespace infernix::ops::detail
