#pragma once

// InferNix ops - OCP MXFP4 (E2M1, g32 E8M0) stored-matrix decode kernel.
// E2M1 code c: magnitude LUT[c & 7], negated when bit 3 is set; scales are UE8M0 words.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float e2m1_value(unsigned code) {
    constexpr float kLut[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
    return kLut[code & 15U];
}

// One thread writes eight contiguous BF16 values (16 bytes): one 4-byte code word (8 nibbles of
// the token's group) scaled by the group's UE8M0 scale. Adjacent threads cover adjacent 16-byte
// output chunks, so the stores are coalesced; the per-group scale is read once per four threads.
__global__ void mxfp4_dequant_kernel(const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out, std::int32_t n,
                                     std::int32_t k) {
    const std::int32_t chunks = k / 8;
    const std::int32_t groups = k / 32;
    const std::int32_t row    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t chunk  = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n || chunk >= chunks) return;
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(
        codes + static_cast<std::int64_t>(row) * (k / 2) + static_cast<std::int64_t>(chunk) * 4);
    const std::int32_t group = chunk >> 2;
    const std::uint8_t e = scales[((row >> 4) * groups + group) * 16 + (row & 15)];
    const float scale = ldexpf(1.0F, static_cast<int>(e) - 127);
    __nv_bfloat162 values[4];
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (word >> (8 * i)) & 0xFFU;
        values[i] = __floats2bfloat162_rn(e2m1_value(byte & 15U) * scale,
                                          e2m1_value(byte >> 4) * scale);
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(row) * k +
                              static_cast<std::int64_t>(chunk) * 8) =
        *reinterpret_cast<const uint4*>(values);
}

} // namespace infernix::ops
