#pragma once

// infernix::ops - CUDA kernels for Pixtral 2D complex-interleaved RoPE and channel-outer
// spatial unfold (Mistral3PatchMerger).

#include "ops/common/canonical_math.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

namespace pixtral_vision_detail {

constexpr int kThreads     = 256;
constexpr int kMaxHalfDim  = 64; // supports head_dim <= 128

struct PixtralInvFreqs {
    // inv[j] for j in [0, head_dim / 2):
    //   j < R (R = head_dim / 4): theta^(-4*j / head_dim)          [height axis]
    //   j >= R (m = j - R):       theta^(-(4*m + 2) / head_dim)    [width axis]
    float inv[kMaxHalfDim];
};

__device__ __forceinline__ float2 load_bf16_pair(const std::uint16_t* p) {
    const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(p);
    return {canon::f32_from_bits(w << 16), canon::f32_from_bits(w & 0xFFFF0000U)};
}

__device__ __forceinline__ void store_bf16_pair(std::uint16_t* p, float a, float b) {
    const std::uint32_t w =
        std::uint32_t{canon::f32_to_bf16_rn(a)} | (std::uint32_t{canon::f32_to_bf16_rn(b)} << 16);
    *reinterpret_cast<std::uint32_t*>(p) = w;
}

} // namespace pixtral_vision_detail

__global__ void __launch_bounds__(pixtral_vision_detail::kThreads)
    pixtral_rope_2d_kernel(std::uint16_t* __restrict__ q, std::uint16_t* __restrict__ k,
                           const __grid_constant__ pixtral_vision_detail::PixtralInvFreqs freqs,
                           std::int32_t width, std::int32_t heads, std::int32_t head_dim,
                           std::int32_t tokens) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.y);
    if (token >= tokens) { return; }
    const std::int32_t half_dim   = head_dim >> 1;
    const std::int32_t total_pair = heads * half_dim;
    const std::int32_t pair =
        static_cast<std::int32_t>(blockIdx.x) * pixtral_vision_detail::kThreads +
        static_cast<std::int32_t>(threadIdx.x);
    if (pair >= total_pair) { return; }

    const std::int32_t j      = pair % half_dim;
    const std::int32_t axis_r = half_dim >> 1; // head_dim / 4
    const std::int32_t row    = token / width;
    const std::int32_t col    = token - row * width;
    const float pos           = static_cast<float>(j < axis_r ? row : col);
    const float angle         = pos * freqs.inv[j];
    float s, c;
    sincosf(angle, &s, &c);

    const std::int64_t off =
        static_cast<std::int64_t>(token) * heads * head_dim + static_cast<std::int64_t>(pair) * 2;

    const float2 qv = pixtral_vision_detail::load_bf16_pair(q + off);
    pixtral_vision_detail::store_bf16_pair(q + off, fmaf(qv.x, c, -qv.y * s),
                                           fmaf(qv.x, s, qv.y * c));

    const float2 kv = pixtral_vision_detail::load_bf16_pair(k + off);
    pixtral_vision_detail::store_bf16_pair(k + off, fmaf(kv.x, c, -kv.y * s),
                                           fmaf(kv.x, s, kv.y * c));
}

// Channel-outer 2D spatial unfold matching F.unfold(image_grid, merge_size, merge_size):
//   out[d * M^2 + ky * M + kx, r_m * W_m + c_m] = x[d, (r_m * M + ky) * W_p + (c_m * M + kx)]
// Grid: ((D + kThreads - 1) / kThreads, H_m * W_m), Block: kThreads.
__global__ void __launch_bounds__(pixtral_vision_detail::kThreads)
    pixtral_patch_merge_unfold_kernel(const std::uint16_t* __restrict__ x,
                                      std::uint16_t* __restrict__ out, std::int32_t d_dim,
                                      std::int32_t width, std::int32_t merge_size,
                                      std::int32_t w_merged, std::int32_t total_merged) {
    const std::int32_t m = static_cast<std::int32_t>(blockIdx.y);
    if (m >= total_merged) { return; }
    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x) * pixtral_vision_detail::kThreads +
                           static_cast<std::int32_t>(threadIdx.x);
    if (d >= d_dim) { return; }

    const std::int32_t r_m  = m / w_merged;
    const std::int32_t c_m  = m - r_m * w_merged;
    const std::int32_t m2   = merge_size * merge_size;
    const std::int64_t d_in = static_cast<std::int64_t>(d);

    std::uint16_t* dst = out + static_cast<std::int64_t>(m) * d_dim * m2 +
                         static_cast<std::int64_t>(d) * m2;
    if (merge_size == 2) {
        const std::int64_t t00 = static_cast<std::int64_t>(r_m * 2) * width + (c_m * 2);
        const std::int64_t t01 = t00 + 1;
        const std::int64_t t10 = t00 + width;
        const std::int64_t t11 = t10 + 1;
        const std::uint16_t v00 = x[t00 * d_dim + d_in];
        const std::uint16_t v01 = x[t01 * d_dim + d_in];
        const std::uint16_t v10 = x[t10 * d_dim + d_in];
        const std::uint16_t v11 = x[t11 * d_dim + d_in];
        const std::uint64_t packed =
            static_cast<std::uint64_t>(v00) | (static_cast<std::uint64_t>(v01) << 16) |
            (static_cast<std::uint64_t>(v10) << 32) | (static_cast<std::uint64_t>(v11) << 48);
        *reinterpret_cast<std::uint64_t*>(dst) = packed;
        return;
    }
    int k = 0;
    for (int ky = 0; ky < merge_size; ++ky) {
        const std::int64_t row_base = static_cast<std::int64_t>(r_m * merge_size + ky) * width +
                                      static_cast<std::int64_t>(c_m) * merge_size;
        for (int kx = 0; kx < merge_size; ++kx) {
            dst[k++] = x[(row_base + kx) * d_dim + d_in];
        }
    }
}

} // namespace infernix::ops
