#pragma once

// infernix::ops - NemoChonk grouped gated RMSNorm kernel (SiLU gate before the norm).

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void gated_rmsnorm_groups_kernel(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ weight,
                                            const __nv_bfloat16* __restrict__ gate,
                                            __nv_bfloat16* __restrict__ out, std::int32_t d,
                                            std::int32_t group_size, float eps) {
    __shared__ float sums[32];
    const std::int32_t group = blockIdx.x;
    const std::int32_t t = blockIdx.y;
    const std::int64_t base = static_cast<std::int64_t>(group) * group_size +
                              static_cast<std::int64_t>(t) * d;
    float local = 0.0F;
    for (std::int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const std::int64_t idx = base + i;
        const float xv = __bfloat162float(x[idx]);
        const float zv = __bfloat162float(gate[idx]);
        const float y = xv * (zv / (1.0F + expf(-zv)));
        local = fmaf(y, y, local);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFU, local, offset);
    }
    const std::int32_t lane = threadIdx.x & 31;
    const std::int32_t warp = threadIdx.x >> 5;
    if (lane == 0) sums[warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        const std::int32_t warps = (blockDim.x + 31) / 32;
        for (std::int32_t w = 0; w < warps; ++w) total += sums[w];
        sums[0] = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    const float inv = sums[0];
    for (std::int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const std::int64_t idx = base + i;
        const float xv = __bfloat162float(x[idx]);
        const float zv = __bfloat162float(gate[idx]);
        const float y = xv * (zv / (1.0F + expf(-zv)));
        const std::int64_t feature = static_cast<std::int64_t>(group) * group_size + i;
        out[idx] = __float2bfloat16_rn(y * inv * __bfloat162float(weight[feature]));
    }
}

} // namespace infernix::ops
