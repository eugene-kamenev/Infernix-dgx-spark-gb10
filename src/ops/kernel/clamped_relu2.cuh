#pragma once

// infernix::ops - NemoChonk tanh-clamped squared ReLU kernel.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void clamped_relu2_kernel(const __nv_bfloat16* __restrict__ x,
                                     __nv_bfloat16* __restrict__ out, std::int64_t n,
                                     float clamp_scale) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float value = __bfloat162float(x[i]);
    // The clamped value stays FP32: the reference squares it before the single BF16 store
    // (relu(scale * tanh(x / scale)).square().to(x.dtype)).
    const float clamped = clamp_scale * tanhf(value / clamp_scale);
    const float r = clamped > 0.0F ? clamped : 0.0F;
    out[i] = __float2bfloat16_rn(r * r);
}

} // namespace infernix::ops
