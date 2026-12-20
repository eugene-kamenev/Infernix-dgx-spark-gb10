#pragma once

// infernix::ops - packed-MoE column gather and accumulate kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void column_gather_kernel(const __nv_bfloat16* __restrict__ src,
                                     const std::int32_t* __restrict__ ids,
                                     __nv_bfloat16* __restrict__ dst, std::int32_t c,
                                     std::int32_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(c) * n) return;
    const std::int32_t col = static_cast<std::int32_t>(idx % c);
    const std::int32_t i = static_cast<std::int32_t>(idx / c);
    dst[idx] = src[col + static_cast<std::int64_t>(ids[i]) * c];
}

__global__ void column_accumulate_kernel(const __nv_bfloat16* __restrict__ src,
                                         const std::int32_t* __restrict__ ids,
                                         const float* __restrict__ weights,
                                         float* __restrict__ dst, std::int32_t c, std::int32_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(c) * n) return;
    const std::int32_t col = static_cast<std::int32_t>(idx % c);
    const std::int32_t i = static_cast<std::int32_t>(idx / c);
    const std::int64_t target = col + static_cast<std::int64_t>(ids[i]) * c;
    dst[target] += __bfloat162float(src[idx]) * weights[i];
}

} // namespace infernix::ops
