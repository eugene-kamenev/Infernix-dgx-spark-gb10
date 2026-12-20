#pragma once

// infernix::ops - NemoChonk GDP Householder expansion and compaction kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

// Flat element of [key_dim, key_heads, H*T] for logical (i, h, col): i + (h + col * key_heads) * key_dim.
__global__ void gdp_q_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out,
                             std::int32_t key_heads, std::int32_t key_dim, std::int32_t tokens,
                             std::int32_t householder, std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t i = static_cast<std::int32_t>(idx % key_dim);
    const std::int64_t rest = idx / key_dim;
    const std::int32_t h = static_cast<std::int32_t>(rest % key_heads);
    const std::int64_t col = rest / key_heads;
    const std::int32_t t = static_cast<std::int32_t>(col / householder);
    const std::int32_t j = static_cast<std::int32_t>(col % householder);
    out[idx] = j == householder - 1
                   ? q[static_cast<std::int64_t>(h) * key_dim + i +
                       static_cast<std::int64_t>(t) * key_heads * key_dim]
                   : __float2bfloat16(0.0F);
}

__global__ void gdp_k_kernel(const __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ out,
                             std::int32_t key_heads, std::int32_t key_dim, std::int32_t tokens,
                             std::int32_t householder, std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t i = static_cast<std::int32_t>(idx % key_dim);
    const std::int64_t rest = idx / key_dim;
    const std::int32_t h = static_cast<std::int32_t>(rest % key_heads);
    const std::int64_t col = rest / key_heads;
    const std::int32_t t = static_cast<std::int32_t>(col / householder);
    const std::int32_t j = static_cast<std::int32_t>(col % householder);
    const std::int64_t source_row = (static_cast<std::int64_t>(h) * householder + j) * key_dim + i;
    out[idx] = k[source_row + static_cast<std::int64_t>(t) * key_heads * householder * key_dim];
}

__global__ void gdp_v_kernel(const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                             std::int32_t value_heads, std::int32_t value_dim, std::int32_t state_dim,
                             std::int32_t tokens, std::int32_t householder, std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t i = static_cast<std::int32_t>(idx % state_dim);
    const std::int64_t rest = idx / state_dim;
    const std::int32_t h = static_cast<std::int32_t>(rest % value_heads);
    const std::int64_t col = rest / value_heads;
    const std::int32_t t = static_cast<std::int32_t>(col / householder);
    const std::int32_t j = static_cast<std::int32_t>(col % householder);
    if (i >= value_dim) {
        out[idx] = __float2bfloat16(0.0F);
        return;
    }
    const std::int64_t source_row = (static_cast<std::int64_t>(h) * householder + j) * value_dim + i;
    out[idx] = v[source_row + static_cast<std::int64_t>(t) * value_heads * householder * value_dim];
}

__global__ void gdp_g_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ a_log,
                             const __nv_bfloat16* __restrict__ dt_bias, float* __restrict__ out,
                             std::int32_t value_heads, std::int32_t tokens, std::int32_t householder,
                             float lower_bound, bool has_lower_bound, std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t h = static_cast<std::int32_t>(idx % value_heads);
    const std::int64_t col = idx / value_heads;
    const std::int32_t t = static_cast<std::int32_t>(col / householder);
    const std::int32_t j = static_cast<std::int32_t>(col % householder);
    if (j != 0) {
        out[idx] = 0.0F;
        return;
    }
    const float x = static_cast<float>(__bfloat162float(a[static_cast<std::int64_t>(h) + static_cast<std::int64_t>(t) * value_heads])) +
                    __bfloat162float(dt_bias[h]);
    const float sp = x > 20.0F ? x : log1pf(expf(x));
    float g = -expf(__bfloat162float(a_log[h])) * sp;
    if (has_lower_bound && g < lower_bound) g = lower_bound;
    out[idx] = g;
}

__global__ void gdp_beta_kernel(const __nv_bfloat16* __restrict__ beta, float* __restrict__ out,
                                std::int32_t value_heads, std::int32_t tokens, std::int32_t householder,
                                std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t h = static_cast<std::int32_t>(idx % value_heads);
    const std::int64_t col = idx / value_heads;
    const std::int32_t t = static_cast<std::int32_t>(col / householder);
    const std::int32_t j = static_cast<std::int32_t>(col % householder);
    const std::int64_t source = (static_cast<std::int64_t>(h) * householder + j) +
                                static_cast<std::int64_t>(t) * value_heads * householder;
    const float x = __bfloat162float(beta[source]);
    out[idx] = 1.0F / (1.0F + expf(-x));
}

__global__ void gdp_compact_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   std::int32_t state_dim, std::int32_t value_dim, std::int32_t heads,
                                   std::int32_t tokens, std::int32_t householder, std::int64_t n) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const std::int32_t i = static_cast<std::int32_t>(idx % value_dim);
    const std::int64_t rest = idx / value_dim;
    const std::int32_t h = static_cast<std::int32_t>(rest % heads);
    const std::int64_t t = rest / heads;
    const std::int64_t col = t * householder + (householder - 1);
    dst[idx] = src[(static_cast<std::int64_t>(i) + (static_cast<std::int64_t>(h) + col * heads) * state_dim)];
}

} // namespace infernix::ops
