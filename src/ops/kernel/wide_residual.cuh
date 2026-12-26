#pragma once

// infernix::ops - NemoChonk wide-residual read+norm and write kernels.

#include "core/pdl.cuh"
#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float wide_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// One block per token; blockDim.x threads cover H with a strided loop.
template <int kThreads>
__global__ void wide_residual_read_kernel(const __nv_bfloat16* __restrict__ streams,
                                          const __nv_bfloat16* __restrict__ read_logit,
                                          const __nv_bfloat16* __restrict__ weight,
                                          __nv_bfloat16* __restrict__ out, std::int32_t h,
                                          std::int32_t s_count, float eps) {
    __shared__ float factors[8];
    __shared__ float sums[32];
    const std::int32_t t = blockIdx.x;
    if (threadIdx.x < 8) {
        const float factor =
            threadIdx.x < s_count
                ? __bfloat162float(__float2bfloat16_rn(wide_sigmoid(__bfloat162float(read_logit[threadIdx.x]))))
                : 0.0F;
        factors[threadIdx.x] = factor;
    }
    __syncthreads();

    float local = 0.0F;
    for (std::int32_t i = threadIdx.x; i < h; i += kThreads) {
        float mix = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const __nv_bfloat16 v = streams[(static_cast<std::int64_t>(s) * h + i) + static_cast<std::int64_t>(t) * s_count * h];
            mix = fmaf(factors[s], __bfloat162float(v), mix);
        }
        const float x = __bfloat162float(__float2bfloat16_rn(mix));
        local = fmaf(x, x, local);
    }
    // Warp reduction, then one atomic per warp into the block sum.
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFU, local, offset);
    }
    const std::int32_t lane = threadIdx.x & 31;
    const std::int32_t warp = threadIdx.x >> 5;
    if (lane == 0) sums[warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        const std::int32_t warps = (kThreads + 31) / 32;
        for (std::int32_t w = 0; w < warps; ++w) total += sums[w];
        sums[0] = rsqrtf(total / static_cast<float>(h) + eps);
    }
    __syncthreads();
    const float inv_rms = sums[0];
    for (std::int32_t i = threadIdx.x; i < h; i += kThreads) {
        float mix = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const __nv_bfloat16 v = streams[(static_cast<std::int64_t>(s) * h + i) + static_cast<std::int64_t>(t) * s_count * h];
            mix = fmaf(factors[s], __bfloat162float(v), mix);
        }
        const float x = __bfloat162float(__float2bfloat16_rn(mix));
        out[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(t) * h] =
            __float2bfloat16_rn(x * inv_rms * __bfloat162float(weight[i]));
    }
}

template <int kThreads>
__global__ void wide_residual_write_kernel(const __nv_bfloat16* __restrict__ streams,
                                           const __nv_bfloat16* __restrict__ update,
                                           const __nv_bfloat16* __restrict__ write_logit,
                                           const __nv_bfloat16* __restrict__ retention_logit,
                                           __nv_bfloat16* __restrict__ out, std::int32_t h,
                                           std::int32_t s_count, float max_forget,
                                           std::int64_t n) {
    __shared__ float write_factors[8];
    __shared__ float retention_factors[8];
    if (threadIdx.x < 8) {
        if (threadIdx.x < s_count) {
            // The reference casts both factors to the streams' dtype before the update
            // (write.to(residuals.dtype), retention.to(residuals.dtype)).
            write_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[threadIdx.x]))));
            retention_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[threadIdx.x]))));
        } else {
            write_factors[threadIdx.x] = 0.0F;
            retention_factors[threadIdx.x] = 1.0F;
        }
    }
    __syncthreads();
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= n) return;
    const std::int64_t rows = static_cast<std::int64_t>(s_count) * h;
    const std::int32_t t = static_cast<std::int32_t>(idx / rows);
    const std::int32_t row = static_cast<std::int32_t>(idx % rows);
    const std::int32_t s = row / h;
    const std::int32_t i = row % h;
    const float x = __bfloat162float(streams[idx]);
    const float u = __bfloat162float(update[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(t) * h]);
    // residuals * retention is materialized as BF16 before addcmul(update, write) in the
    // reference; the product and the sum are then FP32, rounded once to BF16.
    const float retained = __bfloat162float(__float2bfloat16_rn(x * retention_factors[s]));
    const float v = __fmaf_rn(u, write_factors[s], retained);
    out[idx] = __float2bfloat16_rn(v);
}

// Single-read register-cached specialization for H=3072 (kThreads=256 -> 12 elems/thread).
template <int kThreads = 256>
__global__ void __launch_bounds__(kThreads)
    wide_residual_read_3072_kernel(const __nv_bfloat16* __restrict__ streams,
                                   const __nv_bfloat16* __restrict__ read_logit,
                                   const __nv_bfloat16* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ out, std::int32_t s_count,
                                   float eps) {
    constexpr std::int32_t kH = 3072;
    __shared__ float factors[8];
    __shared__ float sums[8];
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid < 8) {
        factors[tid] = tid < s_count
                           ? __bfloat162float(__float2bfloat16_rn(
                                 wide_sigmoid(__bfloat162float(read_logit[tid]))))
                           : 0.0F;
    }
    __syncthreads();

    const __nv_bfloat16* s_base = streams + static_cast<std::int64_t>(t) * s_count * kH;
    float cached[12];
    float local = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4 = it * (kThreads * 4) + tid * 4;
        float m0 = 0.0F, m1 = 0.0F, m2 = 0.0F, m3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const float f = factors[s];
            const uint2 v = *reinterpret_cast<const uint2*>(s_base + static_cast<std::int64_t>(s) * kH + i4);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(v2[0]);
            const float2 f1 = __bfloat1622float2(v2[1]);
            m0 = fmaf(f, f0.x, m0);
            m1 = fmaf(f, f0.y, m1);
            m2 = fmaf(f, f1.x, m2);
            m3 = fmaf(f, f1.y, m3);
        }
        const float c0 = __bfloat162float(__float2bfloat16_rn(m0));
        const float c1 = __bfloat162float(__float2bfloat16_rn(m1));
        const float c2 = __bfloat162float(__float2bfloat16_rn(m2));
        const float c3 = __bfloat162float(__float2bfloat16_rn(m3));
        cached[it * 4 + 0] = c0;
        cached[it * 4 + 1] = c1;
        cached[it * 4 + 2] = c2;
        cached[it * 4 + 3] = c3;
        local = fmaf(c0, c0, local);
        local = fmaf(c1, c1, local);
        local = fmaf(c2, c2, local);
        local = fmaf(c3, c3, local);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFU, local, offset);
    }
    if ((tid & 31) == 0) sums[tid >> 5] = local;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (int w = 0; w < 8; ++w) total += sums[w];
        sums[0] = rsqrtf(total / static_cast<float>(kH) + eps);
    }
    __syncthreads();
    const float inv_rms = sums[0];
    __nv_bfloat16* o_base = out + static_cast<std::int64_t>(t) * kH;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4 = it * (kThreads * 4) + tid * 4;
        const uint2 wv = *reinterpret_cast<const uint2*>(weight + i4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 fw0 = __bfloat1622float2(w2[0]);
        const float2 fw1 = __bfloat1622float2(w2[1]);
        __nv_bfloat162 o2[2];
        o2[0] = __floats2bfloat162_rn(cached[it * 4 + 0] * inv_rms * fw0.x,
                                      cached[it * 4 + 1] * inv_rms * fw0.y);
        o2[1] = __floats2bfloat162_rn(cached[it * 4 + 2] * inv_rms * fw1.x,
                                      cached[it * 4 + 3] * inv_rms * fw1.y);
        *reinterpret_cast<uint2*>(o_base + i4) = *reinterpret_cast<const uint2*>(o2);
    }
}

template <int kThreads>
__global__ void wide_residual_write_2d_kernel(const __nv_bfloat16* __restrict__ streams,
                                              const __nv_bfloat16* __restrict__ update,
                                              const __nv_bfloat16* __restrict__ write_logit,
                                              const __nv_bfloat16* __restrict__ retention_logit,
                                              __nv_bfloat16* __restrict__ out, std::int32_t h,
                                              std::int32_t s_count, float max_forget) {
    __shared__ float write_factors[8];
    __shared__ float retention_factors[8];
    if (threadIdx.x < 8) {
        if (threadIdx.x < s_count) {
            write_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[threadIdx.x]))));
            retention_factors[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[threadIdx.x]))));
        } else {
            write_factors[threadIdx.x] = 0.0F;
            retention_factors[threadIdx.x] = 1.0F;
        }
    }
    __syncthreads();
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * kThreads + static_cast<std::int32_t>(threadIdx.x);
    if (i >= h) return;
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const float u = __bfloat162float(update[static_cast<std::int64_t>(t) * h + i]);
    const std::int64_t base = static_cast<std::int64_t>(t) * s_count * h + i;
    for (std::int32_t s = 0; s < s_count; ++s) {
        const std::int64_t idx = base + static_cast<std::int64_t>(s) * h;
        const float x = __bfloat162float(streams[idx]);
        const float retained = __bfloat162float(__float2bfloat16_rn(x * retention_factors[s]));
        out[idx] = __float2bfloat16_rn(__fmaf_rn(u, write_factors[s], retained));
    }
}

// Fused wide_residual_write + wide_residual_read_3072: writes updated streams once and computes
// RMSNorm read directly from register-cached mix values (eliminates one full [S, 3072, T] read).
template <int kThreads = 256>
__global__ void __launch_bounds__(kThreads)
    wide_residual_write_read_3072_kernel(const __nv_bfloat16* __restrict__ streams,
                                         const __nv_bfloat16* __restrict__ update,
                                         const __nv_bfloat16* __restrict__ write_logit,
                                         const __nv_bfloat16* __restrict__ retention_logit,
                                         const __nv_bfloat16* __restrict__ read_logit,
                                         const __nv_bfloat16* __restrict__ weight,
                                         __nv_bfloat16* __restrict__ streams_out,
                                         __nv_bfloat16* __restrict__ read_out,
                                         std::int32_t s_count, float max_forget, float eps) {
    constexpr std::int32_t kH = 3072;
    __shared__ float wf[8];
    __shared__ float rf[8];
    __shared__ float rd[8];
    __shared__ float sums[8];
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid < 8) {
        if (tid < s_count) {
            wf[tid] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[tid]))));
            rf[tid] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[tid]))));
            rd[tid] = __bfloat162float(__float2bfloat16_rn(
                wide_sigmoid(__bfloat162float(read_logit[tid]))));
        } else {
            wf[tid] = 0.0F;
            rf[tid] = 1.0F;
            rd[tid] = 0.0F;
        }
    }
    __syncthreads();

    const __nv_bfloat16* s_in  = streams + static_cast<std::int64_t>(t) * s_count * kH;
    __nv_bfloat16* s_out       = streams_out + static_cast<std::int64_t>(t) * s_count * kH;
    const __nv_bfloat16* u_col = update + static_cast<std::int64_t>(t) * kH;

    float cached[12];
    float local = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4 = it * (kThreads * 4) + tid * 4;
        const uint2 uv = *reinterpret_cast<const uint2*>(u_col + i4);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 fu0 = __bfloat1622float2(u2[0]);
        const float2 fu1 = __bfloat1622float2(u2[1]);
        float m0 = 0.0F, m1 = 0.0F, m2 = 0.0F, m3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const float w_f = wf[s];
            const float r_f = rf[s];
            const float r_d = rd[s];
            const std::int64_t off = static_cast<std::int64_t>(s) * kH + i4;
            const uint2 xv = *reinterpret_cast<const uint2*>(s_in + off);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 fx0 = __bfloat1622float2(x2[0]);
            const float2 fx1 = __bfloat1622float2(x2[1]);
            const float y0 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(fu0.x, w_f, __bfloat162float(__float2bfloat16_rn(fx0.x * r_f)))));
            const float y1 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(fu0.y, w_f, __bfloat162float(__float2bfloat16_rn(fx0.y * r_f)))));
            const float y2 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(fu1.x, w_f, __bfloat162float(__float2bfloat16_rn(fx1.x * r_f)))));
            const float y3 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(fu1.y, w_f, __bfloat162float(__float2bfloat16_rn(fx1.y * r_f)))));
            __nv_bfloat162 y2p[2];
            y2p[0] = __floats2bfloat162_rn(y0, y1);
            y2p[1] = __floats2bfloat162_rn(y2, y3);
            *reinterpret_cast<uint2*>(s_out + off) = *reinterpret_cast<const uint2*>(y2p);
            m0 = fmaf(r_d, y0, m0);
            m1 = fmaf(r_d, y1, m1);
            m2 = fmaf(r_d, y2, m2);
            m3 = fmaf(r_d, y3, m3);
        }
        const float c0 = __bfloat162float(__float2bfloat16_rn(m0));
        const float c1 = __bfloat162float(__float2bfloat16_rn(m1));
        const float c2 = __bfloat162float(__float2bfloat16_rn(m2));
        const float c3 = __bfloat162float(__float2bfloat16_rn(m3));
        cached[it * 4 + 0] = c0;
        cached[it * 4 + 1] = c1;
        cached[it * 4 + 2] = c2;
        cached[it * 4 + 3] = c3;
        local = fmaf(c0, c0, local);
        local = fmaf(c1, c1, local);
        local = fmaf(c2, c2, local);
        local = fmaf(c3, c3, local);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFU, local, offset);
    }
    if ((tid & 31) == 0) sums[tid >> 5] = local;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (int w = 0; w < 8; ++w) total += sums[w];
        sums[0] = rsqrtf(total / static_cast<float>(kH) + eps);
    }
    __syncthreads();
    const float inv_rms = sums[0];
    __nv_bfloat16* o_base = read_out + static_cast<std::int64_t>(t) * kH;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4 = it * (kThreads * 4) + tid * 4;
        const uint2 wv = *reinterpret_cast<const uint2*>(weight + i4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 fw0 = __bfloat1622float2(w2[0]);
        const float2 fw1 = __bfloat1622float2(w2[1]);
        __nv_bfloat162 o2[2];
        o2[0] = __floats2bfloat162_rn(cached[it * 4 + 0] * inv_rms * fw0.x,
                                      cached[it * 4 + 1] * inv_rms * fw0.y);
        o2[1] = __floats2bfloat162_rn(cached[it * 4 + 2] * inv_rms * fw1.x,
                                      cached[it * 4 + 3] * inv_rms * fw1.y);
        *reinterpret_cast<uint2*>(o_base + i4) = *reinterpret_cast<const uint2*>(o2);
    }
}

// Vectorized standalone write for H=3072 (replaces unvectorized 2B wide_residual_write_2d_kernel).
template <int kThreads = 256>
__global__ void __launch_bounds__(kThreads)
    wide_residual_write_3072_kernel(const __nv_bfloat16* __restrict__ streams,
                                    const __nv_bfloat16* __restrict__ update,
                                    const __nv_bfloat16* __restrict__ write_logit,
                                    const __nv_bfloat16* __restrict__ retention_logit,
                                    __nv_bfloat16* __restrict__ out, std::int32_t s_count,
                                    float max_forget) {
    constexpr std::int32_t kH = 3072;
    __shared__ float wf[8];
    __shared__ float rf[8];
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid < 8) {
        if (tid < s_count) {
            wf[tid] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[tid]))));
            rf[tid] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[tid]))));
        } else {
            wf[tid] = 0.0F;
            rf[tid] = 1.0F;
        }
    }
    __syncthreads();

    const __nv_bfloat16* s_in  = streams + static_cast<std::int64_t>(t) * s_count * kH;
    __nv_bfloat16* s_out       = out + static_cast<std::int64_t>(t) * s_count * kH;
    const __nv_bfloat16* u_col = update + static_cast<std::int64_t>(t) * kH;

#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4    = it * (kThreads * 4) + tid * 4;
        const uint2 uv           = *reinterpret_cast<const uint2*>(u_col + i4);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 fu0         = __bfloat1622float2(u2[0]);
        const float2 fu1         = __bfloat1622float2(u2[1]);
        for (std::int32_t s = 0; s < s_count; ++s) {
            const float w_f          = wf[s];
            const float r_f          = rf[s];
            const std::int64_t off   = static_cast<std::int64_t>(s) * kH + i4;
            const uint2 xv           = *reinterpret_cast<const uint2*>(s_in + off);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 fx0         = __bfloat1622float2(x2[0]);
            const float2 fx1         = __bfloat1622float2(x2[1]);
            const float y0 = __fmaf_rn(fu0.x, w_f, __bfloat162float(__float2bfloat16_rn(fx0.x * r_f)));
            const float y1 = __fmaf_rn(fu0.y, w_f, __bfloat162float(__float2bfloat16_rn(fx0.y * r_f)));
            const float y2 = __fmaf_rn(fu1.x, w_f, __bfloat162float(__float2bfloat16_rn(fx1.x * r_f)));
            const float y3 = __fmaf_rn(fu1.y, w_f, __bfloat162float(__float2bfloat16_rn(fx1.y * r_f)));
            __nv_bfloat162 y2p[2];
            y2p[0] = __floats2bfloat162_rn(y0, y1);
            y2p[1] = __floats2bfloat162_rn(y2, y3);
            *reinterpret_cast<uint2*>(s_out + off) = *reinterpret_cast<const uint2*>(y2p);
        }
    }
}

// Broadcast emb [3072, T] to streams_out [3072, S, T] + bit-exact read1 (and optional read2).
template <int kThreads = 256, bool kSecondRead = false>
__global__ void __launch_bounds__(kThreads)
    wide_residual_expand_read2_3072_kernel(const __nv_bfloat16* __restrict__ emb,
                                           const __nv_bfloat16* __restrict__ read_logit1,
                                           const __nv_bfloat16* __restrict__ weight1,
                                           const __nv_bfloat16* __restrict__ read_logit2,
                                           const __nv_bfloat16* __restrict__ weight2,
                                           __nv_bfloat16* __restrict__ streams_out,
                                           __nv_bfloat16* __restrict__ read_out1,
                                           __nv_bfloat16* __restrict__ read_out2,
                                           std::int32_t s_count, float eps) {
    constexpr std::int32_t kH = 3072;
    __shared__ float rd1[8];
    __shared__ float rd2[8];
    __shared__ float sums1[8];
    __shared__ float sums2[8];
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid < 8) {
        if (tid < s_count) {
            rd1[tid] = __bfloat162float(__float2bfloat16_rn(
                wide_sigmoid(__bfloat162float(read_logit1[tid]))));
            if constexpr (kSecondRead) {
                rd2[tid] = __bfloat162float(__float2bfloat16_rn(
                    wide_sigmoid(__bfloat162float(read_logit2[tid]))));
            }
        } else {
            rd1[tid] = 0.0F;
            if constexpr (kSecondRead) rd2[tid] = 0.0F;
        }
    }
    __syncthreads();

    const __nv_bfloat16* e_col = emb + static_cast<std::int64_t>(t) * kH;
    __nv_bfloat16* s_out       = streams_out + static_cast<std::int64_t>(t) * s_count * kH;

    __nv_bfloat162 cached1[6];
    __nv_bfloat162 cached2[6];
    float local1 = 0.0F;
    float local2 = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4    = it * (kThreads * 4) + tid * 4;
        const uint2 ev           = *reinterpret_cast<const uint2*>(e_col + i4);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&ev);
        const float2 fe0         = __bfloat1622float2(e2[0]);
        const float2 fe1         = __bfloat1622float2(e2[1]);
        float m1_0 = 0.0F, m1_1 = 0.0F, m1_2 = 0.0F, m1_3 = 0.0F;
        float m2_0 = 0.0F, m2_1 = 0.0F, m2_2 = 0.0F, m2_3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            *reinterpret_cast<uint2*>(s_out + static_cast<std::int64_t>(s) * kH + i4) = ev;
            const float f1 = rd1[s];
            m1_0           = fmaf(f1, fe0.x, m1_0);
            m1_1           = fmaf(f1, fe0.y, m1_1);
            m1_2           = fmaf(f1, fe1.x, m1_2);
            m1_3           = fmaf(f1, fe1.y, m1_3);
            if constexpr (kSecondRead) {
                const float f2 = rd2[s];
                m2_0           = fmaf(f2, fe0.x, m2_0);
                m2_1           = fmaf(f2, fe0.y, m2_1);
                m2_2           = fmaf(f2, fe1.x, m2_2);
                m2_3           = fmaf(f2, fe1.y, m2_3);
            }
        }
        const __nv_bfloat162 p1_0 = __floats2bfloat162_rn(m1_0, m1_1);
        const __nv_bfloat162 p1_1 = __floats2bfloat162_rn(m1_2, m1_3);
        cached1[it * 2 + 0]       = p1_0;
        cached1[it * 2 + 1]       = p1_1;
        const float2 c1_0         = __bfloat1622float2(p1_0);
        const float2 c1_1         = __bfloat1622float2(p1_1);
        local1                    = fmaf(c1_0.x, c1_0.x, local1);
        local1                    = fmaf(c1_0.y, c1_0.y, local1);
        local1                    = fmaf(c1_1.x, c1_1.x, local1);
        local1                    = fmaf(c1_1.y, c1_1.y, local1);
        if constexpr (kSecondRead) {
            const __nv_bfloat162 p2_0 = __floats2bfloat162_rn(m2_0, m2_1);
            const __nv_bfloat162 p2_1 = __floats2bfloat162_rn(m2_2, m2_3);
            cached2[it * 2 + 0]       = p2_0;
            cached2[it * 2 + 1]       = p2_1;
            const float2 c2_0         = __bfloat1622float2(p2_0);
            const float2 c2_1         = __bfloat1622float2(p2_1);
            local2                    = fmaf(c2_0.x, c2_0.x, local2);
            local2                    = fmaf(c2_0.y, c2_0.y, local2);
            local2                    = fmaf(c2_1.x, c2_1.x, local2);
            local2                    = fmaf(c2_1.y, c2_1.y, local2);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local1 += __shfl_down_sync(0xFFFFFFFFU, local1, offset);
        if constexpr (kSecondRead) { local2 += __shfl_down_sync(0xFFFFFFFFU, local2, offset); }
    }
    if ((tid & 31) == 0) {
        sums1[tid >> 5] = local1;
        if constexpr (kSecondRead) { sums2[tid >> 5] = local2; }
    }
    __syncthreads();
    if (tid == 0) {
        float tot1 = 0.0F;
        for (int w = 0; w < 8; ++w) tot1 += sums1[w];
        sums1[0] = rsqrtf(tot1 / static_cast<float>(kH) + eps);
        if constexpr (kSecondRead) {
            float tot2 = 0.0F;
            for (int w = 0; w < 8; ++w) tot2 += sums2[w];
            sums2[0] = rsqrtf(tot2 / static_cast<float>(kH) + eps);
        }
    }
    __syncthreads();
    const float inv_rms1   = sums1[0];
    const float inv_rms2   = kSecondRead ? sums2[0] : 0.0F;
    __nv_bfloat16* o1_base = read_out1 + static_cast<std::int64_t>(t) * kH;
    __nv_bfloat16* o2_base = kSecondRead ? (read_out2 + static_cast<std::int64_t>(t) * kH) : nullptr;
    pdl::trigger_dependents();
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4     = it * (kThreads * 4) + tid * 4;
        const uint2 wv1           = *reinterpret_cast<const uint2*>(weight1 + i4);
        const __nv_bfloat162* w1p = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const float2 fw1_0        = __bfloat1622float2(w1p[0]);
        const float2 fw1_1        = __bfloat1622float2(w1p[1]);
        const float2 c1_0         = __bfloat1622float2(cached1[it * 2 + 0]);
        const float2 c1_1         = __bfloat1622float2(cached1[it * 2 + 1]);
        __nv_bfloat162 o1p[2];
        o1p[0] = __floats2bfloat162_rn(c1_0.x * inv_rms1 * fw1_0.x, c1_0.y * inv_rms1 * fw1_0.y);
        o1p[1] = __floats2bfloat162_rn(c1_1.x * inv_rms1 * fw1_1.x, c1_1.y * inv_rms1 * fw1_1.y);
        *reinterpret_cast<uint2*>(o1_base + i4) = *reinterpret_cast<const uint2*>(o1p);
        if constexpr (kSecondRead) {
            const uint2 wv2           = *reinterpret_cast<const uint2*>(weight2 + i4);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv2);
            const float2 fw2_0        = __bfloat1622float2(w2p[0]);
            const float2 fw2_1        = __bfloat1622float2(w2p[1]);
            const float2 c2_0         = __bfloat1622float2(cached2[it * 2 + 0]);
            const float2 c2_1         = __bfloat1622float2(cached2[it * 2 + 1]);
            __nv_bfloat162 o2p[2];
            o2p[0] =
                __floats2bfloat162_rn(c2_0.x * inv_rms2 * fw2_0.x, c2_0.y * inv_rms2 * fw2_0.y);
            o2p[1] =
                __floats2bfloat162_rn(c2_1.x * inv_rms2 * fw2_1.x, c2_1.y * inv_rms2 * fw2_1.y);
            *reinterpret_cast<uint2*>(o2_base + i4) = *reinterpret_cast<const uint2*>(o2p);
        }
    }
}

// Bit-exact fused wide_residual_write + 1 or 2 read+RMSNorms for H=3072.
// Packs BF16-rounded mix values into __nv_bfloat162[6] per read (12 regs total for 2 reads,
// 0 spills). `kWriteOut=false` skips dead stream writes on the final readout layer.
template <int kThreads = 256, bool kSecondRead = false, bool kWriteOut = true>
__global__ void __launch_bounds__(kThreads)
    wide_residual_write_read2_3072_kernel(const __nv_bfloat16* streams_arg,
                                          const __nv_bfloat16* update_arg,
                                          const __nv_bfloat16* __restrict__ write_logit,
                                          const __nv_bfloat16* __restrict__ retention_logit,
                                          const __nv_bfloat16* __restrict__ read_logit1,
                                          const __nv_bfloat16* __restrict__ weight1,
                                          const __nv_bfloat16* __restrict__ read_logit2,
                                          const __nv_bfloat16* __restrict__ weight2,
                                          __nv_bfloat16* __restrict__ streams_out,
                                          __nv_bfloat16* __restrict__ read_out1,
                                          __nv_bfloat16* __restrict__ read_out2,
                                          std::int32_t s_count, float max_forget, float eps) {
    constexpr std::int32_t kH = 3072;
    __shared__ float wf[8];
    __shared__ float rf[8];
    __shared__ float rd1[8];
    __shared__ float rd2[8];
    __shared__ float sums1[8];
    __shared__ float sums2[8];
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid < 8) {
        if (tid < s_count) {
            wf[tid] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[tid]))));
            rf[tid] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[tid]))));
            rd1[tid] = __bfloat162float(__float2bfloat16_rn(
                wide_sigmoid(__bfloat162float(read_logit1[tid]))));
            if constexpr (kSecondRead) {
                rd2[tid] = __bfloat162float(__float2bfloat16_rn(
                    wide_sigmoid(__bfloat162float(read_logit2[tid]))));
            }
        } else {
            wf[tid]  = 0.0F;
            rf[tid]  = 1.0F;
            rd1[tid] = 0.0F;
            if constexpr (kSecondRead) rd2[tid] = 0.0F;
        }
    }
    pdl::enter();
    const __nv_bfloat16* __restrict__ streams = pdl::after_wait_restrict(streams_arg);
    const __nv_bfloat16* __restrict__ update  = pdl::after_wait_restrict(update_arg);
    __syncthreads();

    const __nv_bfloat16* s_in  = streams + static_cast<std::int64_t>(t) * s_count * kH;
    __nv_bfloat16* s_out =
        kWriteOut ? (streams_out + static_cast<std::int64_t>(t) * s_count * kH) : nullptr;
    const __nv_bfloat16* u_col = update + static_cast<std::int64_t>(t) * kH;

    __nv_bfloat162 cached1[6];
    __nv_bfloat162 cached2[6];
    float local1 = 0.0F;
    float local2 = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4    = it * (kThreads * 4) + tid * 4;
        const uint2 uv           = *reinterpret_cast<const uint2*>(u_col + i4);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 fu0         = __bfloat1622float2(u2[0]);
        const float2 fu1         = __bfloat1622float2(u2[1]);
        float m1_0 = 0.0F, m1_1 = 0.0F, m1_2 = 0.0F, m1_3 = 0.0F;
        float m2_0 = 0.0F, m2_1 = 0.0F, m2_2 = 0.0F, m2_3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const float w_f          = wf[s];
            const float r_f          = rf[s];
            const float r_d1         = rd1[s];
            const std::int64_t off   = static_cast<std::int64_t>(s) * kH + i4;
            const uint2 xv           = *reinterpret_cast<const uint2*>(s_in + off);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 fx0         = __bfloat1622float2(x2[0]);
            const float2 fx1         = __bfloat1622float2(x2[1]);
            const __nv_bfloat162 y2p0 = __floats2bfloat162_rn(
                __fmaf_rn(fu0.x, w_f, __bfloat162float(__float2bfloat16_rn(fx0.x * r_f))),
                __fmaf_rn(fu0.y, w_f, __bfloat162float(__float2bfloat16_rn(fx0.y * r_f))));
            const __nv_bfloat162 y2p1 = __floats2bfloat162_rn(
                __fmaf_rn(fu1.x, w_f, __bfloat162float(__float2bfloat16_rn(fx1.x * r_f))),
                __fmaf_rn(fu1.y, w_f, __bfloat162float(__float2bfloat16_rn(fx1.y * r_f))));
            if constexpr (kWriteOut) {
                __nv_bfloat162 y2p[2]                  = {y2p0, y2p1};
                *reinterpret_cast<uint2*>(s_out + off) = *reinterpret_cast<const uint2*>(y2p);
            }
            const float2 fy0 = __bfloat1622float2(y2p0);
            const float2 fy1 = __bfloat1622float2(y2p1);
            m1_0             = fmaf(r_d1, fy0.x, m1_0);
            m1_1             = fmaf(r_d1, fy0.y, m1_1);
            m1_2             = fmaf(r_d1, fy1.x, m1_2);
            m1_3             = fmaf(r_d1, fy1.y, m1_3);
            if constexpr (kSecondRead) {
                const float r_d2 = rd2[s];
                m2_0             = fmaf(r_d2, fy0.x, m2_0);
                m2_1             = fmaf(r_d2, fy0.y, m2_1);
                m2_2             = fmaf(r_d2, fy1.x, m2_2);
                m2_3             = fmaf(r_d2, fy1.y, m2_3);
            }
        }
        const __nv_bfloat162 p1_0 = __floats2bfloat162_rn(m1_0, m1_1);
        const __nv_bfloat162 p1_1 = __floats2bfloat162_rn(m1_2, m1_3);
        cached1[it * 2 + 0]       = p1_0;
        cached1[it * 2 + 1]       = p1_1;
        const float2 c1_0         = __bfloat1622float2(p1_0);
        const float2 c1_1         = __bfloat1622float2(p1_1);
        local1                    = fmaf(c1_0.x, c1_0.x, local1);
        local1                    = fmaf(c1_0.y, c1_0.y, local1);
        local1                    = fmaf(c1_1.x, c1_1.x, local1);
        local1                    = fmaf(c1_1.y, c1_1.y, local1);
        if constexpr (kSecondRead) {
            const __nv_bfloat162 p2_0 = __floats2bfloat162_rn(m2_0, m2_1);
            const __nv_bfloat162 p2_1 = __floats2bfloat162_rn(m2_2, m2_3);
            cached2[it * 2 + 0]       = p2_0;
            cached2[it * 2 + 1]       = p2_1;
            const float2 c2_0         = __bfloat1622float2(p2_0);
            const float2 c2_1         = __bfloat1622float2(p2_1);
            local2                    = fmaf(c2_0.x, c2_0.x, local2);
            local2                    = fmaf(c2_0.y, c2_0.y, local2);
            local2                    = fmaf(c2_1.x, c2_1.x, local2);
            local2                    = fmaf(c2_1.y, c2_1.y, local2);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local1 += __shfl_down_sync(0xFFFFFFFFU, local1, offset);
        if constexpr (kSecondRead) { local2 += __shfl_down_sync(0xFFFFFFFFU, local2, offset); }
    }
    if ((tid & 31) == 0) {
        sums1[tid >> 5] = local1;
        if constexpr (kSecondRead) { sums2[tid >> 5] = local2; }
    }
    __syncthreads();
    if (tid == 0) {
        float tot1 = 0.0F;
        for (int w = 0; w < 8; ++w) tot1 += sums1[w];
        sums1[0] = rsqrtf(tot1 / static_cast<float>(kH) + eps);
        if constexpr (kSecondRead) {
            float tot2 = 0.0F;
            for (int w = 0; w < 8; ++w) tot2 += sums2[w];
            sums2[0] = rsqrtf(tot2 / static_cast<float>(kH) + eps);
        }
    }
    __syncthreads();
    const float inv_rms1   = sums1[0];
    const float inv_rms2   = kSecondRead ? sums2[0] : 0.0F;
    __nv_bfloat16* o1_base = read_out1 + static_cast<std::int64_t>(t) * kH;
    __nv_bfloat16* o2_base = kSecondRead ? (read_out2 + static_cast<std::int64_t>(t) * kH) : nullptr;
    pdl::trigger_dependents();
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4     = it * (kThreads * 4) + tid * 4;
        const uint2 wv1           = *reinterpret_cast<const uint2*>(weight1 + i4);
        const __nv_bfloat162* w1p = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const float2 fw1_0        = __bfloat1622float2(w1p[0]);
        const float2 fw1_1        = __bfloat1622float2(w1p[1]);
        const float2 c1_0         = __bfloat1622float2(cached1[it * 2 + 0]);
        const float2 c1_1         = __bfloat1622float2(cached1[it * 2 + 1]);
        __nv_bfloat162 o1p[2];
        o1p[0] = __floats2bfloat162_rn(c1_0.x * inv_rms1 * fw1_0.x, c1_0.y * inv_rms1 * fw1_0.y);
        o1p[1] = __floats2bfloat162_rn(c1_1.x * inv_rms1 * fw1_1.x, c1_1.y * inv_rms1 * fw1_1.y);
        *reinterpret_cast<uint2*>(o1_base + i4) = *reinterpret_cast<const uint2*>(o1p);
        if constexpr (kSecondRead) {
            const uint2 wv2           = *reinterpret_cast<const uint2*>(weight2 + i4);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv2);
            const float2 fw2_0        = __bfloat1622float2(w2p[0]);
            const float2 fw2_1        = __bfloat1622float2(w2p[1]);
            const float2 c2_0         = __bfloat1622float2(cached2[it * 2 + 0]);
            const float2 c2_1         = __bfloat1622float2(cached2[it * 2 + 1]);
            __nv_bfloat162 o2p[2];
            o2p[0] =
                __floats2bfloat162_rn(c2_0.x * inv_rms2 * fw2_0.x, c2_0.y * inv_rms2 * fw2_0.y);
            o2p[1] =
                __floats2bfloat162_rn(c2_1.x * inv_rms2 * fw2_1.x, c2_1.y * inv_rms2 * fw2_1.y);
            *reinterpret_cast<uint2*>(o2_base + i4) = *reinterpret_cast<const uint2*>(o2p);
        }
    }
}

// Per-128-group symmetric INT8 HcI8Residual expand + exact BF16 layer-0 read1/read2 (H=3072, S<=8).
// Each warp owns one contiguous 128-element group per iteration (`it * 8 + warp`, 24 groups total),
// quantizing in registers via warp-shuffle max reduction with ZERO stream SMEM and 1 pass.
template <int kThreads = 256, bool kSecondRead = false>
__global__ void __launch_bounds__(kThreads)
    wide_residual_expand_read2_i8_3072_kernel(const __nv_bfloat16* __restrict__ emb,
                                              const __nv_bfloat16* __restrict__ read_logit1,
                                              const __nv_bfloat16* __restrict__ weight1,
                                              const __nv_bfloat16* __restrict__ read_logit2,
                                              const __nv_bfloat16* __restrict__ weight2,
                                              std::int8_t* __restrict__ streams_i8_out,
                                              float* __restrict__ scales_out,
                                              __nv_bfloat16* __restrict__ read_out1,
                                              __nv_bfloat16* __restrict__ read_out2,
                                              std::int32_t s_count, float eps) {
    constexpr std::int32_t kH      = 3072;
    constexpr std::int32_t kGroups = 24;
    __shared__ float rd1[8];
    __shared__ float rd2[8];
    __shared__ float sums1[8];
    __shared__ float sums2[8];
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    if (tid < 8) {
        if (tid < s_count) {
            rd1[tid] = __bfloat162float(__float2bfloat16_rn(
                wide_sigmoid(__bfloat162float(read_logit1[tid]))));
            if constexpr (kSecondRead) {
                rd2[tid] = __bfloat162float(__float2bfloat16_rn(
                    wide_sigmoid(__bfloat162float(read_logit2[tid]))));
            }
        } else {
            rd1[tid] = 0.0F;
            if constexpr (kSecondRead) rd2[tid] = 0.0F;
        }
    }
    __syncthreads();

    const __nv_bfloat16* e_col = emb + static_cast<std::int64_t>(t) * kH;
    std::int8_t* s_out         = streams_i8_out + static_cast<std::int64_t>(t) * s_count * kH;
    float* sc_base             = scales_out + static_cast<std::int64_t>(t) * s_count * kGroups;

    __nv_bfloat162 cached1[6];
    __nv_bfloat162 cached2[6];
    float local1 = 0.0F;
    float local2 = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4    = it * (kThreads * 4) + tid * 4;
        const std::int32_t g     = it * 8 + warp;
        const uint2 ev           = *reinterpret_cast<const uint2*>(e_col + i4);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&ev);
        const float2 fe0         = __bfloat1622float2(e2[0]);
        const float2 fe1         = __bfloat1622float2(e2[1]);
        float amax = fmaxf(fmaxf(fabsf(fe0.x), fabsf(fe0.y)), fmaxf(fabsf(fe1.x), fabsf(fe1.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
        }
        const float sc     = fmaxf(amax * (1.0F / 127.0F), 1e-12F);
        const float inv_sc = 1.0F / sc;
        const char4 q = make_char4(
            static_cast<signed char>(__float2int_rn(fminf(fmaxf(fe0.x * inv_sc, -127.0F), 127.0F))),
            static_cast<signed char>(__float2int_rn(fminf(fmaxf(fe0.y * inv_sc, -127.0F), 127.0F))),
            static_cast<signed char>(__float2int_rn(fminf(fmaxf(fe1.x * inv_sc, -127.0F), 127.0F))),
            static_cast<signed char>(__float2int_rn(fminf(fmaxf(fe1.y * inv_sc, -127.0F), 127.0F))));

        float m1_0 = 0.0F, m1_1 = 0.0F, m1_2 = 0.0F, m1_3 = 0.0F;
        float m2_0 = 0.0F, m2_1 = 0.0F, m2_2 = 0.0F, m2_3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            *reinterpret_cast<char4*>(s_out + static_cast<std::int64_t>(s) * kH + i4) = q;
            if (lane == 0) { sc_base[static_cast<std::int64_t>(s) * kGroups + g] = sc; }
            const float f1 = rd1[s];
            m1_0           = fmaf(f1, fe0.x, m1_0);
            m1_1           = fmaf(f1, fe0.y, m1_1);
            m1_2           = fmaf(f1, fe1.x, m1_2);
            m1_3           = fmaf(f1, fe1.y, m1_3);
            if constexpr (kSecondRead) {
                const float f2 = rd2[s];
                m2_0           = fmaf(f2, fe0.x, m2_0);
                m2_1           = fmaf(f2, fe0.y, m2_1);
                m2_2           = fmaf(f2, fe1.x, m2_2);
                m2_3           = fmaf(f2, fe1.y, m2_3);
            }
        }
        const __nv_bfloat162 p1_0 = __floats2bfloat162_rn(m1_0, m1_1);
        const __nv_bfloat162 p1_1 = __floats2bfloat162_rn(m1_2, m1_3);
        cached1[it * 2 + 0]       = p1_0;
        cached1[it * 2 + 1]       = p1_1;
        const float2 c1_0         = __bfloat1622float2(p1_0);
        const float2 c1_1         = __bfloat1622float2(p1_1);
        local1                    = fmaf(c1_0.x, c1_0.x, local1);
        local1                    = fmaf(c1_0.y, c1_0.y, local1);
        local1                    = fmaf(c1_1.x, c1_1.x, local1);
        local1                    = fmaf(c1_1.y, c1_1.y, local1);
        if constexpr (kSecondRead) {
            const __nv_bfloat162 p2_0 = __floats2bfloat162_rn(m2_0, m2_1);
            const __nv_bfloat162 p2_1 = __floats2bfloat162_rn(m2_2, m2_3);
            cached2[it * 2 + 0]       = p2_0;
            cached2[it * 2 + 1]       = p2_1;
            const float2 c2_0         = __bfloat1622float2(p2_0);
            const float2 c2_1         = __bfloat1622float2(p2_1);
            local2                    = fmaf(c2_0.x, c2_0.x, local2);
            local2                    = fmaf(c2_0.y, c2_0.y, local2);
            local2                    = fmaf(c2_1.x, c2_1.x, local2);
            local2                    = fmaf(c2_1.y, c2_1.y, local2);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local1 += __shfl_down_sync(0xFFFFFFFFU, local1, offset);
        if constexpr (kSecondRead) { local2 += __shfl_down_sync(0xFFFFFFFFU, local2, offset); }
    }
    if (lane == 0) {
        sums1[warp] = local1;
        if constexpr (kSecondRead) { sums2[warp] = local2; }
    }
    __syncthreads();
    if (tid == 0) {
        float tot1 = 0.0F;
        for (int w = 0; w < 8; ++w) tot1 += sums1[w];
        sums1[0] = rsqrtf(tot1 / static_cast<float>(kH) + eps);
        if constexpr (kSecondRead) {
            float tot2 = 0.0F;
            for (int w = 0; w < 8; ++w) tot2 += sums2[w];
            sums2[0] = rsqrtf(tot2 / static_cast<float>(kH) + eps);
        }
    }
    __syncthreads();
    const float inv_rms1   = sums1[0];
    const float inv_rms2   = kSecondRead ? sums2[0] : 0.0F;
    __nv_bfloat16* o1_base = read_out1 + static_cast<std::int64_t>(t) * kH;
    __nv_bfloat16* o2_base = kSecondRead ? (read_out2 + static_cast<std::int64_t>(t) * kH) : nullptr;
    pdl::trigger_dependents();
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4     = it * (kThreads * 4) + tid * 4;
        const uint2 wv1           = *reinterpret_cast<const uint2*>(weight1 + i4);
        const __nv_bfloat162* w1p = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const float2 fw1_0        = __bfloat1622float2(w1p[0]);
        const float2 fw1_1        = __bfloat1622float2(w1p[1]);
        const float2 c1_0         = __bfloat1622float2(cached1[it * 2 + 0]);
        const float2 c1_1         = __bfloat1622float2(cached1[it * 2 + 1]);
        __nv_bfloat162 o1p[2];
        o1p[0] = __floats2bfloat162_rn(c1_0.x * inv_rms1 * fw1_0.x, c1_0.y * inv_rms1 * fw1_0.y);
        o1p[1] = __floats2bfloat162_rn(c1_1.x * inv_rms1 * fw1_1.x, c1_1.y * inv_rms1 * fw1_1.y);
        *reinterpret_cast<uint2*>(o1_base + i4) = *reinterpret_cast<const uint2*>(o1p);
        if constexpr (kSecondRead) {
            const uint2 wv2           = *reinterpret_cast<const uint2*>(weight2 + i4);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv2);
            const float2 fw2_0        = __bfloat1622float2(w2p[0]);
            const float2 fw2_1        = __bfloat1622float2(w2p[1]);
            const float2 c2_0         = __bfloat1622float2(cached2[it * 2 + 0]);
            const float2 c2_1         = __bfloat1622float2(cached2[it * 2 + 1]);
            __nv_bfloat162 o2p[2];
            o2p[0] =
                __floats2bfloat162_rn(c2_0.x * inv_rms2 * fw2_0.x, c2_0.y * inv_rms2 * fw2_0.y);
            o2p[1] =
                __floats2bfloat162_rn(c2_1.x * inv_rms2 * fw2_1.x, c2_1.y * inv_rms2 * fw2_1.y);
            *reinterpret_cast<uint2*>(o2_base + i4) = *reinterpret_cast<const uint2*>(o2p);
        }
    }
}

// Per-128-group symmetric INT8 HcI8Residual fused write + read1/read2 (H=3072, S<=8).
// Single-pass warp-group quantization: ZERO stream SMEM, ~50 regs, 0 spills, race-free in-place
// aliasing (`streams_i8_out == streams_i8`, `scales_out == scales`), ~3x lower RMS error than FP8.
template <int kThreads = 256, bool kSecondRead = false, bool kWriteOut = true>
__global__ void __launch_bounds__(kThreads)
    wide_residual_write_read2_i8_3072_kernel(const std::int8_t* __restrict__ streams_i8,
                                             const float* __restrict__ scales,
                                             const __nv_bfloat16* __restrict__ update,
                                             const __nv_bfloat16* __restrict__ write_logit,
                                             const __nv_bfloat16* __restrict__ retention_logit,
                                             const __nv_bfloat16* __restrict__ read_logit1,
                                             const __nv_bfloat16* __restrict__ weight1,
                                             const __nv_bfloat16* __restrict__ read_logit2,
                                             const __nv_bfloat16* __restrict__ weight2,
                                             std::int8_t* __restrict__ streams_i8_out,
                                             float* __restrict__ scales_out,
                                             __nv_bfloat16* __restrict__ read_out1,
                                             __nv_bfloat16* __restrict__ read_out2,
                                             std::int32_t s_count, float max_forget, float eps) {
    constexpr std::int32_t kH      = 3072;
    constexpr std::int32_t kGroups = 24;
    __shared__ float wf[8];
    __shared__ float rf[8];
    __shared__ float rd1[8];
    __shared__ float rd2[8];
    __shared__ float sums1[8];
    __shared__ float sums2[8];
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    if (tid < 8) {
        if (tid < s_count) {
            wf[tid] = __bfloat162float(__float2bfloat16_rn(
                2.0F * wide_sigmoid(__bfloat162float(write_logit[tid]))));
            rf[tid] = __bfloat162float(__float2bfloat16_rn(
                1.0F - max_forget * wide_sigmoid(-__bfloat162float(retention_logit[tid]))));
            rd1[tid] = __bfloat162float(__float2bfloat16_rn(
                wide_sigmoid(__bfloat162float(read_logit1[tid]))));
            if constexpr (kSecondRead) {
                rd2[tid] = __bfloat162float(__float2bfloat16_rn(
                    wide_sigmoid(__bfloat162float(read_logit2[tid]))));
            }
        } else {
            wf[tid]  = 0.0F;
            rf[tid]  = 1.0F;
            rd1[tid] = 0.0F;
            if constexpr (kSecondRead) rd2[tid] = 0.0F;
        }
    }
    __syncthreads();

    const std::int8_t* s_in = streams_i8 + static_cast<std::int64_t>(t) * s_count * kH;
    const float* sc_in      = scales + static_cast<std::int64_t>(t) * s_count * kGroups;
    std::int8_t* s_out =
        kWriteOut ? (streams_i8_out + static_cast<std::int64_t>(t) * s_count * kH) : nullptr;
    float* sc_out =
        kWriteOut ? (scales_out + static_cast<std::int64_t>(t) * s_count * kGroups) : nullptr;
    const __nv_bfloat16* u_col = update + static_cast<std::int64_t>(t) * kH;

    __nv_bfloat162 cached1[6];
    __nv_bfloat162 cached2[6];
    float local1 = 0.0F;
    float local2 = 0.0F;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4    = it * (kThreads * 4) + tid * 4;
        const std::int32_t g     = it * 8 + warp;
        const uint2 uv           = *reinterpret_cast<const uint2*>(u_col + i4);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const float2 fu0         = __bfloat1622float2(u2[0]);
        const float2 fu1         = __bfloat1622float2(u2[1]);
        float m1_0 = 0.0F, m1_1 = 0.0F, m1_2 = 0.0F, m1_3 = 0.0F;
        float m2_0 = 0.0F, m2_1 = 0.0F, m2_2 = 0.0F, m2_3 = 0.0F;
        for (std::int32_t s = 0; s < s_count; ++s) {
            const float w_f          = wf[s];
            const float r_f          = rf[s];
            const float r_d1         = rd1[s];
            const std::int64_t off   = static_cast<std::int64_t>(s) * kH + i4;
            const std::int64_t s_idx = static_cast<std::int64_t>(s) * kGroups + g;
            float prev_sc            = 0.0F;
            if (lane == 0) { prev_sc = sc_in[s_idx]; }
            prev_sc          = __shfl_sync(0xFFFFFFFFU, prev_sc, 0);
            const float sc_r = prev_sc * r_f;
            const char4 xv   = *reinterpret_cast<const char4*>(s_in + off);
            const __nv_bfloat162 y2p0 = __floats2bfloat162_rn(
                __fmaf_rn(fu0.x, w_f, static_cast<float>(xv.x) * sc_r),
                __fmaf_rn(fu0.y, w_f, static_cast<float>(xv.y) * sc_r));
            const __nv_bfloat162 y2p1 = __floats2bfloat162_rn(
                __fmaf_rn(fu1.x, w_f, static_cast<float>(xv.z) * sc_r),
                __fmaf_rn(fu1.y, w_f, static_cast<float>(xv.w) * sc_r));
            const float2 fy0 = __bfloat1622float2(y2p0);
            const float2 fy1 = __bfloat1622float2(y2p1);
            if constexpr (kWriteOut) {
                float amax =
                    fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, sh));
                }
                const float sc     = fmaxf(amax * (1.0F / 127.0F), 1e-12F);
                const float inv_sc = 1.0F / sc;
                const char4 q      = make_char4(
                    static_cast<signed char>(
                        __float2int_rn(fminf(fmaxf(fy0.x * inv_sc, -127.0F), 127.0F))),
                    static_cast<signed char>(
                        __float2int_rn(fminf(fmaxf(fy0.y * inv_sc, -127.0F), 127.0F))),
                    static_cast<signed char>(
                        __float2int_rn(fminf(fmaxf(fy1.x * inv_sc, -127.0F), 127.0F))),
                    static_cast<signed char>(
                        __float2int_rn(fminf(fmaxf(fy1.y * inv_sc, -127.0F), 127.0F))));
                *reinterpret_cast<char4*>(s_out + off) = q;
                if (lane == 0) { sc_out[s_idx] = sc; }
            }
            m1_0 = fmaf(r_d1, fy0.x, m1_0);
            m1_1 = fmaf(r_d1, fy0.y, m1_1);
            m1_2 = fmaf(r_d1, fy1.x, m1_2);
            m1_3 = fmaf(r_d1, fy1.y, m1_3);
            if constexpr (kSecondRead) {
                const float r_d2 = rd2[s];
                m2_0             = fmaf(r_d2, fy0.x, m2_0);
                m2_1             = fmaf(r_d2, fy0.y, m2_1);
                m2_2             = fmaf(r_d2, fy1.x, m2_2);
                m2_3             = fmaf(r_d2, fy1.y, m2_3);
            }
        }
        const __nv_bfloat162 p1_0 = __floats2bfloat162_rn(m1_0, m1_1);
        const __nv_bfloat162 p1_1 = __floats2bfloat162_rn(m1_2, m1_3);
        cached1[it * 2 + 0]       = p1_0;
        cached1[it * 2 + 1]       = p1_1;
        const float2 c1_0         = __bfloat1622float2(p1_0);
        const float2 c1_1         = __bfloat1622float2(p1_1);
        local1                    = fmaf(c1_0.x, c1_0.x, local1);
        local1                    = fmaf(c1_0.y, c1_0.y, local1);
        local1                    = fmaf(c1_1.x, c1_1.x, local1);
        local1                    = fmaf(c1_1.y, c1_1.y, local1);
        if constexpr (kSecondRead) {
            const __nv_bfloat162 p2_0 = __floats2bfloat162_rn(m2_0, m2_1);
            const __nv_bfloat162 p2_1 = __floats2bfloat162_rn(m2_2, m2_3);
            cached2[it * 2 + 0]       = p2_0;
            cached2[it * 2 + 1]       = p2_1;
            const float2 c2_0         = __bfloat1622float2(p2_0);
            const float2 c2_1         = __bfloat1622float2(p2_1);
            local2                    = fmaf(c2_0.x, c2_0.x, local2);
            local2                    = fmaf(c2_0.y, c2_0.y, local2);
            local2                    = fmaf(c2_1.x, c2_1.x, local2);
            local2                    = fmaf(c2_1.y, c2_1.y, local2);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local1 += __shfl_down_sync(0xFFFFFFFFU, local1, offset);
        if constexpr (kSecondRead) { local2 += __shfl_down_sync(0xFFFFFFFFU, local2, offset); }
    }
    if (lane == 0) {
        sums1[warp] = local1;
        if constexpr (kSecondRead) { sums2[warp] = local2; }
    }
    __syncthreads();
    if (tid == 0) {
        float tot1 = 0.0F;
        for (int w = 0; w < 8; ++w) tot1 += sums1[w];
        sums1[0] = rsqrtf(tot1 / static_cast<float>(kH) + eps);
        if constexpr (kSecondRead) {
            float tot2 = 0.0F;
            for (int w = 0; w < 8; ++w) tot2 += sums2[w];
            sums2[0] = rsqrtf(tot2 / static_cast<float>(kH) + eps);
        }
    }
    __syncthreads();
    const float inv_rms1   = sums1[0];
    const float inv_rms2   = kSecondRead ? sums2[0] : 0.0F;
    __nv_bfloat16* o1_base = read_out1 + static_cast<std::int64_t>(t) * kH;
    __nv_bfloat16* o2_base = kSecondRead ? (read_out2 + static_cast<std::int64_t>(t) * kH) : nullptr;
    pdl::trigger_dependents();
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const std::int32_t i4     = it * (kThreads * 4) + tid * 4;
        const uint2 wv1           = *reinterpret_cast<const uint2*>(weight1 + i4);
        const __nv_bfloat162* w1p = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const float2 fw1_0        = __bfloat1622float2(w1p[0]);
        const float2 fw1_1        = __bfloat1622float2(w1p[1]);
        const float2 c1_0         = __bfloat1622float2(cached1[it * 2 + 0]);
        const float2 c1_1         = __bfloat1622float2(cached1[it * 2 + 1]);
        __nv_bfloat162 o1p[2];
        o1p[0] = __floats2bfloat162_rn(c1_0.x * inv_rms1 * fw1_0.x, c1_0.y * inv_rms1 * fw1_0.y);
        o1p[1] = __floats2bfloat162_rn(c1_1.x * inv_rms1 * fw1_1.x, c1_1.y * inv_rms1 * fw1_1.y);
        *reinterpret_cast<uint2*>(o1_base + i4) = *reinterpret_cast<const uint2*>(o1p);
        if constexpr (kSecondRead) {
            const uint2 wv2           = *reinterpret_cast<const uint2*>(weight2 + i4);
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv2);
            const float2 fw2_0        = __bfloat1622float2(w2p[0]);
            const float2 fw2_1        = __bfloat1622float2(w2p[1]);
            const float2 c2_0         = __bfloat1622float2(cached2[it * 2 + 0]);
            const float2 c2_1         = __bfloat1622float2(cached2[it * 2 + 1]);
            __nv_bfloat162 o2p[2];
            o2p[0] =
                __floats2bfloat162_rn(c2_0.x * inv_rms2 * fw2_0.x, c2_0.y * inv_rms2 * fw2_0.y);
            o2p[1] =
                __floats2bfloat162_rn(c2_1.x * inv_rms2 * fw2_1.x, c2_1.y * inv_rms2 * fw2_1.y);
            *reinterpret_cast<uint2*>(o2_base + i4) = *reinterpret_cast<const uint2*>(o2p);
        }
    }
}

} // namespace infernix::ops
