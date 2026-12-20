#pragma once

// infernix::ops - fused OCP MXFP4 (E2M1, g32 E8M0) weight projection: decode inside the GEMV.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float mxfp4_linear_ue8m0_to_fp32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); } // 2^-127 (subnormal)
    if (s == 255U) { return __uint_as_float(0x7FC00000U); } // NaN
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ float2 mxfp4_linear_pair_to_float2(unsigned byte) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(byte & 0xFFU));
    return __half22float2(out.h2);
}

// One warp computes one output row (n) for one token column (t). Each lane handles eight
// contiguous K elements: one 4-byte code word and one UE8M0 group scale (eight elements lie inside
// one 32-element group). Adjacent lanes read adjacent code words and adjacent 16-byte x chunks,
// and 32 lanes cover 256 K elements per iteration.
template <int kWarps>
__global__ void mxfp4_linear_kernel(const std::uint8_t* __restrict__ codes,
                                    const std::uint8_t* __restrict__ scales,
                                    const __nv_bfloat16* __restrict__ x,
                                    __nv_bfloat16* __restrict__ out, std::int32_t n,
                                    std::int32_t k, std::int32_t m) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    const std::int32_t col  = static_cast<std::int32_t>(blockIdx.y);
    if (row >= n || col >= m) return;
    const std::int32_t groups = k / 32;
    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (k / 2);
    const std::uint8_t* scale_tile =
        scales + static_cast<std::int64_t>(row >> 4) * groups * 16 + (row & 15);
    const __nv_bfloat16* x_col = x + static_cast<std::int64_t>(col) * k;
    float acc                  = 0.0F;
    for (std::int32_t base = 0; base < k; base += 256) {
        const std::int32_t element = base + lane * 8;
        if (element >= k) { break; }
        const std::int32_t group = element >> 5;
        const float scale        = mxfp4_linear_ue8m0_to_fp32(scale_tile[group * 16]);
        const std::uint32_t word =
            *reinterpret_cast<const std::uint32_t*>(code_row + static_cast<std::int64_t>(element) / 2);
        const uint4 packed_x =
            *reinterpret_cast<const uint4*>(x_col + static_cast<std::int64_t>(element));
        const __nv_bfloat162* values_x = reinterpret_cast<const __nv_bfloat162*>(&packed_x);
        float group_acc = 0.0F;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 w    = mxfp4_linear_pair_to_float2(word >> (8 * j));
            const float2 pair = __bfloat1622float2(values_x[j]);
            group_acc         = fmaf(w.x, pair.x, group_acc);
            group_acc         = fmaf(w.y, pair.y, group_acc);
        }
        acc = fmaf(group_acc, scale, acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) {
        out[static_cast<std::int64_t>(col) * n + row] = __float2bfloat16_rn(acc);
    }
}

} // namespace infernix::ops
