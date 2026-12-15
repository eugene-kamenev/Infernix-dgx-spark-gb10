#include "infernix/ops/hyper_connection.h"

#include "ops/hyper_connection/hyper_connection_down_norm.h"
#include "ops/hyper_connection/hyper_connection_mix_fused.h"
#include "ops/hyper_connection/hyper_connection_up_collapse.h"

#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("hyper_connection: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

bool contiguous_2d(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[2] == 1 && t.ne[3] == 1;
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += scratch[w]; }
    return total;
}

// One CTA per (stream, column). Each thread loads its elements d = tid, tid + 256, ... and their
// weights before any arithmetic (one memory round trip instead of two serial passes) and keeps the
// same per-thread order and block reduction.
constexpr int kNormPerThread = 16; // hidden <= 4096

__device__ __forceinline__ float norm_value(bf16 w) { return __bfloat162float(w); }
__device__ __forceinline__ float norm_value(float w) { return w; }

// The norm weights are BF16, or FP32 (NVIDIA FP4-Local's trained norms).
template <class Norm = bf16, int PerThread = kNormPerThread, bool Full = false>
__global__ void __launch_bounds__(kThreads) norm_kernel(const bf16* __restrict__ residual,
                                                        const Norm* __restrict__ weight, int hidden,
                                                        int width, float eps, bf16* __restrict__ out) {
    __shared__ float scratch[kThreads / 32];
    const int s = blockIdx.x;
    const int t = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                   : static_cast<int>(blockIdx.y);
    const bf16* x = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    bf16* y       = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    const Norm* w = weight + static_cast<std::size_t>(s) * hidden;
    bf16 xs[PerThread];
    Norm ws[PerThread];
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (Full || d < hidden) {
            xs[i] = x[d];
            ws[i] = w[d];
        }
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        if (Full || threadIdx.x + i * kThreads < hidden) {
            const float v = __bfloat162float(xs[i]);
            sum += v * v;
        }
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (Full || d < hidden) {
            y[d] = __float2bfloat16_rn(__bfloat162float(xs[i]) * inv * (1.0F + norm_value(ws[i])));
        }
    }
}

template <class Norm = bf16, int PerThread = kNormPerThread, bool Full = false>
__global__ void __launch_bounds__(kThreads) inject_norm_kernel(const bf16* __restrict__ y_in,
                                                               const float* __restrict__ inject,
                                                               bf16* __restrict__ residual,
                                                               const Norm* __restrict__ weight, int hidden,
                                                               int streams, int width, float eps,
                                                               bf16* __restrict__ out) {
    pdl::enter();
    __shared__ float scratch[kThreads / 32];
    const int s     = blockIdx.x;
    const int t     = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                       : static_cast<int>(blockIdx.y);
    const float sc  = inject[static_cast<std::size_t>(t) * streams + s];
    const bf16* yin = y_in + static_cast<std::size_t>(t) * hidden;
    bf16* x         = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    bf16* y         = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    const Norm* w   = weight + static_cast<std::size_t>(s) * hidden;
    bf16 xs[PerThread];
    Norm ws[PerThread];
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (Full || d < hidden) {
            const bf16 r = __float2bfloat16_rn(__bfloat162float(x[d]) + sc * __bfloat162float(yin[d]));
            x[d]         = r;
            xs[i]        = r;
            ws[i]        = w[d];
        }
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        if (Full || threadIdx.x + i * kThreads < hidden) {
            const float v = __bfloat162float(xs[i]);
            sum += v * v;
        }
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (Full || d < hidden) {
            y[d] = __float2bfloat16_rn(__bfloat162float(xs[i]) * inv * (1.0F + norm_value(ws[i])));
        }
    }
}

constexpr int kVec8Threads = 320; // 320 * 8 = 2560
constexpr int kVec8Threads2048 = 256; // 256 * 8 = 2048

template <class Norm, int Threads = kVec8Threads>
__global__ void __launch_bounds__(Threads) norm_vec8_kernel(const bf16* __restrict__ residual,
                                                                 const Norm* __restrict__ weight, int hidden,
                                                                 int width, float eps, bf16* __restrict__ out) {
    pdl::enter();
    __shared__ float scratch[Threads / 32];
    const int s   = blockIdx.x;
    const int t   = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                     : static_cast<int>(blockIdx.y);
    const int d   = threadIdx.x * 8;
    const bf16* x = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    bf16* y       = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    const Norm* w = weight + static_cast<std::size_t>(s) * hidden + d;

    const uint4 x_packed = *reinterpret_cast<const uint4*>(x);
    const bf16* xs       = reinterpret_cast<const bf16*>(&x_packed);
    float wf[8];
    if constexpr (sizeof(Norm) == 4) {
        const float4 w0 = *reinterpret_cast<const float4*>(w);
        const float4 w1 = *reinterpret_cast<const float4*>(w + 4);
        wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
        wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
    } else {
        const uint4 w_packed = *reinterpret_cast<const uint4*>(w);
        const bf16* ws       = reinterpret_cast<const bf16*>(&w_packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) { wf[j] = __bfloat162float(ws[j]); }
    }

    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __bfloat162float(xs[j]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    uint4 y_packed;
    bf16* ys = reinterpret_cast<bf16*>(&y_packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ys[j] = __float2bfloat16_rn(__bfloat162float(xs[j]) * inv * (1.0F + wf[j]));
    }
    *reinterpret_cast<uint4*>(y) = y_packed;
}

template <class Norm, int Threads = kVec8Threads>
__global__ void __launch_bounds__(Threads) inject_norm_vec8_kernel(const bf16* __restrict__ y_in,
                                                                        const float* __restrict__ inject,
                                                                        bf16* __restrict__ residual,
                                                                        const Norm* __restrict__ weight, int hidden,
                                                                        int streams, int width, float eps,
                                                                        bf16* __restrict__ out) {
    pdl::enter();
    __shared__ float scratch[Threads / 32];
    const int s     = blockIdx.x;
    const int t     = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                       : static_cast<int>(blockIdx.y);
    const int d     = threadIdx.x * 8;
    const float sc  = inject[static_cast<std::size_t>(t) * streams + s];
    const bf16* yin = y_in + static_cast<std::size_t>(t) * hidden + d;
    bf16* x         = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    bf16* y         = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    const Norm* w   = weight + static_cast<std::size_t>(s) * hidden + d;

    const uint4 x_in_packed   = *reinterpret_cast<const uint4*>(x);
    const uint4 yin_in_packed = *reinterpret_cast<const uint4*>(yin);
    const bf16* x_in          = reinterpret_cast<const bf16*>(&x_in_packed);
    const bf16* yin_in        = reinterpret_cast<const bf16*>(&yin_in_packed);

    uint4 x_out_packed;
    bf16* xs = reinterpret_cast<bf16*>(&x_out_packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        xs[j] = __float2bfloat16_rn(__bfloat162float(x_in[j]) + sc * __bfloat162float(yin_in[j]));
    }
    *reinterpret_cast<uint4*>(x) = x_out_packed;

    float wf[8];
    if constexpr (sizeof(Norm) == 4) {
        const float4 w0 = *reinterpret_cast<const float4*>(w);
        const float4 w1 = *reinterpret_cast<const float4*>(w + 4);
        wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
        wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
    } else {
        const uint4 w_packed = *reinterpret_cast<const uint4*>(w);
        const bf16* ws       = reinterpret_cast<const bf16*>(&w_packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) { wf[j] = __bfloat162float(ws[j]); }
    }

    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __bfloat162float(xs[j]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    uint4 y_packed;
    bf16* ys = reinterpret_cast<bf16*>(&y_packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ys[j] = __float2bfloat16_rn(__bfloat162float(xs[j]) * inv * (1.0F + wf[j]));
    }
    *reinterpret_cast<uint4*>(y) = y_packed;
}

template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads) inv_rms_vec8_kernel(const bf16* __restrict__ residual, int hidden,
                                                               int streams, int width, float eps,
                                                               float* __restrict__ inv_rms) {
    pdl::enter();
    __shared__ float scratch[Threads / 32];
    const int s   = blockIdx.x;
    const int t   = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                     : static_cast<int>(blockIdx.y);
    const int d   = threadIdx.x * 8;
    const bf16* x = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    const uint4 x_packed = *reinterpret_cast<const uint4*>(x);
    const bf16* xs       = reinterpret_cast<const bf16*>(&x_packed);
    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __bfloat162float(xs[j]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    if (threadIdx.x == 0) {
        inv_rms[static_cast<std::size_t>(t) * streams + s] = inv;
    }
}

template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads) inject_inv_rms_vec8_kernel(const bf16* __restrict__ y_in,
                                                                      const float* __restrict__ inject,
                                                                      bf16* __restrict__ residual, int hidden,
                                                                      int streams, int width, float eps,
                                                                      float* __restrict__ inv_rms) {
    pdl::enter();
    __shared__ float scratch[Threads / 32];
    const int s     = blockIdx.x;
    const int t     = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                       : static_cast<int>(blockIdx.y);
    const int d     = threadIdx.x * 8;
    const float sc  = inject[static_cast<std::size_t>(t) * streams + s];
    const bf16* yin = y_in + static_cast<std::size_t>(t) * hidden + d;
    bf16* x         = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;

    const uint4 x_in_packed   = *reinterpret_cast<const uint4*>(x);
    const uint4 yin_in_packed = *reinterpret_cast<const uint4*>(yin);
    const bf16* x_in          = reinterpret_cast<const bf16*>(&x_in_packed);
    const bf16* yin_in        = reinterpret_cast<const bf16*>(&yin_in_packed);

    uint4 x_out_packed;
    bf16* xs = reinterpret_cast<bf16*>(&x_out_packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        xs[j] = __float2bfloat16_rn(__bfloat162float(x_in[j]) + sc * __bfloat162float(yin_in[j]));
    }
    *reinterpret_cast<uint4*>(x) = x_out_packed;

    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __bfloat162float(xs[j]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
    if (threadIdx.x == 0) {
        inv_rms[static_cast<std::size_t>(t) * streams + s] = inv;
    }
}

__device__ __forceinline__ float block_max_and_sum(float val_max, float val_sum, float* scratch_max,
                                                   float* scratch_sum) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val_max = fmaxf(val_max, __shfl_xor_sync(0xFFFFFFFFU, val_max, offset));
        val_sum += __shfl_xor_sync(0xFFFFFFFFU, val_sum, offset);
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        scratch_max[warp] = val_max;
        scratch_sum[warp] = val_sum;
    }
    __syncthreads();
    float tot_max = 0.0F;
    float tot_sum = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) {
        tot_max = fmaxf(tot_max, scratch_max[w]);
        tot_sum += scratch_sum[w];
    }
    if (threadIdx.x == 0) { scratch_max[0] = tot_max; }
    __syncthreads();
    return tot_sum;
}

template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads) quantize_fp8_vec8_kernel(const bf16* __restrict__ residual,
                                                                    std::uint8_t* __restrict__ h_fp8,
                                                                    float* __restrict__ h_scale,
                                                                    float* __restrict__ eff_inv_rms, int hidden,
                                                                    int streams, int width, float eps) {
    __shared__ float scratch[2][Threads / 32];
    const int s = blockIdx.x;
    const int t = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                   : static_cast<int>(blockIdx.y);
    const int d = threadIdx.x * 8;
    const std::size_t off = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    const uint4 r_packed  = *reinterpret_cast<const uint4*>(residual + off);
    const bf16* rs        = reinterpret_cast<const bf16*>(&r_packed);
    float v[8];
    float local_max = 0.0F;
    float local_sum = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j]      = __bfloat162float(rs[j]);
        local_max = fmaxf(local_max, fabsf(v[j]));
        local_sum += v[j] * v[j];
    }
    const float tot_sum = block_max_and_sum(local_max, local_sum, scratch[0], scratch[1]);
    const float sc      = fmaxf(scratch[0][0] * (1.0F / 448.0F), 1e-12F);
    const float inv_sc  = 1.0F / sc;
    uint2 out_fp8;
    auto* out_u16 = reinterpret_cast<std::uint16_t*>(&out_fp8);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_fp8x2_storage_t pk =
            __nv_cvt_float2_to_fp8x2(make_float2(v[2 * p] * inv_sc, v[2 * p + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        out_u16[p] = static_cast<std::uint16_t>(pk);
    }
    *reinterpret_cast<uint2*>(h_fp8 + off) = out_fp8;
    if (threadIdx.x == 0) {
        const std::size_t st_idx = static_cast<std::size_t>(t) * streams + s;
        const float inv_rms_true = rsqrtf(tot_sum / static_cast<float>(hidden) + eps);
        h_scale[st_idx]          = sc;
        eff_inv_rms[st_idx]      = sc * inv_rms_true;
    }
}

template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads) dequantize_fp8_vec8_kernel(const std::uint8_t* __restrict__ h_fp8,
                                                                      const float* __restrict__ h_scale,
                                                                      bf16* __restrict__ residual, int hidden,
                                                                      int streams, int width) {
    const int s           = blockIdx.x;
    const int t           = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                             : static_cast<int>(blockIdx.y);
    const int d           = threadIdx.x * 8;
    const std::size_t off = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
    const float sc        = h_scale[static_cast<std::size_t>(t) * streams + s];
    const uint2 r_fp8     = *reinterpret_cast<const uint2*>(h_fp8 + off);
    const auto* pairs_u16 = reinterpret_cast<const std::uint16_t*>(&r_fp8);
    uint4 out_packed;
    auto* out_bf2 = reinterpret_cast<__nv_bfloat162*>(&out_packed);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(pairs_u16[p], __NV_E4M3);
        const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
        out_bf2[p]             = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    }
    *reinterpret_cast<uint4*>(residual + off) = out_packed;
}

template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads) inject_inv_rms_fp8_vec8_kernel(
    const bf16* __restrict__ y_in, const float* __restrict__ inject, std::uint8_t* __restrict__ h_fp8,
    float* __restrict__ h_scale, int hidden, int streams, int width, float eps, float* __restrict__ eff_inv_rms) {
    pdl::enter();
    __shared__ float scratch[2][Threads / 32];
    const int s             = blockIdx.x;
    const int t             = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                               : static_cast<int>(blockIdx.y);
    const int d             = threadIdx.x * 8;
    const std::size_t st_i  = static_cast<std::size_t>(t) * streams + s;
    const float inj         = inject[st_i];
    const float prev_sc     = h_scale[st_i];
    const bf16* yin         = y_in + static_cast<std::size_t>(t) * hidden + d;
    std::uint8_t* x_fp8     = h_fp8 + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;

    const uint2 x_in_fp8      = *reinterpret_cast<const uint2*>(x_fp8);
    const auto* x_pairs_u16   = reinterpret_cast<const std::uint16_t*>(&x_in_fp8);
    const uint4 yin_in_packed = *reinterpret_cast<const uint4*>(yin);
    const bf16* yin_in        = reinterpret_cast<const bf16*>(&yin_in_packed);

    float v[8];
    float local_max = 0.0F;
    float local_sum = 0.0F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(x_pairs_u16[p], __NV_E4M3);
        const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
        v[2 * p]               = f2.x * prev_sc + inj * __bfloat162float(yin_in[2 * p]);
        v[2 * p + 1]           = f2.y * prev_sc + inj * __bfloat162float(yin_in[2 * p + 1]);
        local_max              = fmaxf(local_max, fmaxf(fabsf(v[2 * p]), fabsf(v[2 * p + 1])));
        local_sum += v[2 * p] * v[2 * p] + v[2 * p + 1] * v[2 * p + 1];
    }
    const float tot_sum = block_max_and_sum(local_max, local_sum, scratch[0], scratch[1]);
    const float new_sc  = fmaxf(scratch[0][0] * (1.0F / 448.0F), 1e-12F);
    const float inv_sc  = 1.0F / new_sc;
    uint2 out_fp8;
    auto* out_u16 = reinterpret_cast<std::uint16_t*>(&out_fp8);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_fp8x2_storage_t pk =
            __nv_cvt_float2_to_fp8x2(make_float2(v[2 * p] * inv_sc, v[2 * p + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        out_u16[p] = static_cast<std::uint16_t>(pk);
    }
    *reinterpret_cast<uint2*>(x_fp8) = out_fp8;
    if (threadIdx.x == 0) {
        const float inv_rms_true = rsqrtf(tot_sum / static_cast<float>(hidden) + eps);
        h_scale[st_i]            = new_sc;
        eff_inv_rms[st_i]        = new_sc * inv_rms_true;
    }
}

// Single-CTA-per-token variant for streams == 4: reads y_in[t, 0..hidden-1] once instead of 4x.
template <int Threads = kVec8Threads2048>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 4 : 3) inject_inv_rms_fp8_all4_vec8_kernel(
    const bf16* __restrict__ y_in, const float* __restrict__ inject, std::uint8_t* __restrict__ h_fp8,
    float* __restrict__ h_scale, int hidden, int width, float eps, float* __restrict__ eff_inv_rms) {
    pdl::enter();
    constexpr int kWarps = Threads / 32;
    __shared__ float scratch_max[2][kWarps];
    __shared__ float scratch_sum[2][kWarps];
    const int t = gridDim.y > 1024 ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
                                   : static_cast<int>(blockIdx.y);
    const int d    = threadIdx.x * 8;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);

    const uint4 yin_in_packed = *reinterpret_cast<const uint4*>(y_in + static_cast<std::size_t>(t) * hidden + d);
    const bf16* yin_in        = reinterpret_cast<const bf16*>(&yin_in_packed);
    float yin_f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { yin_f[i] = __bfloat162float(yin_in[i]); }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const std::size_t st_i = static_cast<std::size_t>(t) * 4 + s;
        const float inj        = inject[st_i];
        const float prev_sc    = h_scale[st_i];
        std::uint8_t* x_fp8    = h_fp8 + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
        const uint2 x_in_fp8   = *reinterpret_cast<const uint2*>(x_fp8);
        const auto* x_pairs    = reinterpret_cast<const std::uint16_t*>(&x_in_fp8);

        float v[8];
        float local_max = 0.0F;
        float local_sum = 0.0F;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(x_pairs[p], __NV_E4M3);
            const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
            v[2 * p]               = f2.x * prev_sc + inj * yin_f[2 * p];
            v[2 * p + 1]           = f2.y * prev_sc + inj * yin_f[2 * p + 1];
            local_max              = fmaxf(local_max, fmaxf(fabsf(v[2 * p]), fabsf(v[2 * p + 1])));
            local_sum += v[2 * p] * v[2 * p] + v[2 * p + 1] * v[2 * p + 1];
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, offset));
            local_sum += __shfl_xor_sync(0xFFFFFFFFU, local_sum, offset);
        }
        const int slot = s & 1;
        if (lane == 0) {
            scratch_max[slot][warp] = local_max;
            scratch_sum[slot][warp] = local_sum;
        }
        __syncthreads();
        float tot_max = 0.0F;
        float tot_sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tot_max = fmaxf(tot_max, scratch_max[slot][w]);
            tot_sum += scratch_sum[slot][w];
        }
        const float new_sc = fmaxf(tot_max * (1.0F / 448.0F), 1e-12F);
        const float inv_sc = 1.0F / new_sc;
        uint2 out_fp8;
        auto* out_u16 = reinterpret_cast<std::uint16_t*>(&out_fp8);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __nv_fp8x2_storage_t pk =
                __nv_cvt_float2_to_fp8x2(make_float2(v[2 * p] * inv_sc, v[2 * p + 1] * inv_sc),
                                         __NV_SATFINITE, __NV_E4M3);
            out_u16[p] = static_cast<std::uint16_t>(pk);
        }
        *reinterpret_cast<uint2*>(x_fp8) = out_fp8;
        if (threadIdx.x == 0) {
            const float inv_rms_true = rsqrtf(tot_sum / static_cast<float>(hidden) + eps);
            h_scale[st_i]            = new_sc;
            eff_inv_rms[st_i]        = new_sc * inv_rms_true;
        }
    }
}

__device__ __forceinline__ void load_norm8(const bf16* __restrict__ ptr, float (&out)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const auto* p   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(p[i]);
        out[2 * i]      = f2.x;
        out[2 * i + 1]  = f2.y;
    }
}

__device__ __forceinline__ void load_norm8(const float* __restrict__ ptr, float (&out)[8]) {
    const float4 r0 = *reinterpret_cast<const float4*>(ptr);
    const float4 r1 = *reinterpret_cast<const float4*>(ptr + 4);
    out[0]          = r0.x;
    out[1]          = r0.y;
    out[2]          = r0.z;
    out[3]          = r0.w;
    out[4]          = r1.x;
    out[5]          = r1.y;
    out[6]          = r1.z;
    out[7]          = r1.w;
}

template <class NormWeight, int Threads, bool HasInject>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 4 : 3) hc_fp8_inject_norm_winj_kernel(
    const bf16* __restrict__ y_in, const float* __restrict__ pending_inject,
    std::uint8_t* __restrict__ h_fp8, float* __restrict__ h_scale,
    const NormWeight* __restrict__ norm_weight, const std::uint8_t* __restrict__ w_inj_fp8,
    int hidden, int width, float eps, std::uint8_t* __restrict__ hn_fp8,
    float* __restrict__ inject_out) {
    pdl::enter();
    constexpr int kWarps = Threads / 32;
    __shared__ float scratch_max[2][kWarps];
    __shared__ float scratch_sum[2][kWarps];
    __shared__ float scratch_inj[4][kWarps];

    const int t    = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x) * 8;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);

    const uint4 yin_in_packed = *reinterpret_cast<const uint4*>(y_in + static_cast<std::size_t>(t) * hidden + d);
    const bf16* yin_in        = reinterpret_cast<const bf16*>(&yin_in_packed);
    float yin_f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { yin_f[i] = __bfloat162float(yin_in[i]); }

    float inj_acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const std::size_t st_i = static_cast<std::size_t>(t) * 4 + s;
        const float pinj       = pending_inject[st_i];
        const float prev_sc    = h_scale[st_i];
        const std::size_t col  = static_cast<std::size_t>(s) * hidden + d;
        const std::size_t off  = static_cast<std::size_t>(t) * width + col;
        std::uint8_t* x_fp8    = h_fp8 + off;
        const uint2 x_in_fp8   = *reinterpret_cast<const uint2*>(x_fp8);
        const auto* x_pairs    = reinterpret_cast<const std::uint16_t*>(&x_in_fp8);

        float nw[8];
        load_norm8(norm_weight + col, nw);

        float v[8];
        float local_max = 0.0F;
        float local_sum = 0.0F;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(x_pairs[p], __NV_E4M3);
            const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
            v[2 * p]               = f2.x * prev_sc + pinj * yin_f[2 * p];
            v[2 * p + 1]           = f2.y * prev_sc + pinj * yin_f[2 * p + 1];
            local_max              = fmaxf(local_max, fmaxf(fabsf(v[2 * p]), fabsf(v[2 * p + 1])));
            local_sum += v[2 * p] * v[2 * p] + v[2 * p + 1] * v[2 * p + 1];
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, offset));
            local_sum += __shfl_xor_sync(0xFFFFFFFFU, local_sum, offset);
        }
        const int slot = s & 1;
        if (lane == 0) {
            scratch_max[slot][warp] = local_max;
            scratch_sum[slot][warp] = local_sum;
        }
        __syncthreads();
        float tot_max = 0.0F;
        float tot_sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tot_max = fmaxf(tot_max, scratch_max[slot][w]);
            tot_sum += scratch_sum[slot][w];
        }
        const float new_sc       = fmaxf(tot_max * (1.0F / 448.0F), 1e-12F);
        const float inv_sc       = 1.0F / new_sc;
        const float inv_rms_true = rsqrtf(tot_sum / static_cast<float>(hidden) + eps);
        if (threadIdx.x == 0) { h_scale[st_i] = new_sc; }

        uint2 out_fp8;
        auto* out_u16 = reinterpret_cast<std::uint16_t*>(&out_fp8);
        uint2 hn_out_fp8;
        auto* hn_u16 = reinterpret_cast<std::uint16_t*>(&hn_out_fp8);
        float hn_f[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            out_u16[p] = static_cast<std::uint16_t>(__nv_cvt_float2_to_fp8x2(
                make_float2(v[2 * p] * inv_sc, v[2 * p + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3));
            const float hn0 = v[2 * p] * inv_rms_true * (1.0F + nw[2 * p]);
            const float hn1 = v[2 * p + 1] * inv_rms_true * (1.0F + nw[2 * p + 1]);
            hn_u16[p]       = static_cast<std::uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(hn0, hn1), __NV_SATFINITE, __NV_E4M3));
            if constexpr (HasInject) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(hn_u16[p], __NV_E4M3);
                const float2 hf2       = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                hn_f[2 * p]            = hf2.x;
                hn_f[2 * p + 1]        = hf2.y;
            }
        }
        *reinterpret_cast<uint2*>(x_fp8)      = out_fp8;
        *reinterpret_cast<uint2*>(hn_fp8 + off) = hn_out_fp8;

        if constexpr (HasInject) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint2 wr_fp8 =
                    *reinterpret_cast<const uint2*>(w_inj_fp8 + static_cast<std::size_t>(r) * width + col);
                const auto* wr_u16 = reinterpret_cast<const std::uint16_t*>(&wr_fp8);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const __half2_raw wraw = __nv_cvt_fp8x2_to_halfraw2(wr_u16[p], __NV_E4M3);
                    const float2 wf2       = __half22float2(*reinterpret_cast<const __half2*>(&wraw));
                    inj_acc[r] += wf2.x * hn_f[2 * p] + wf2.y * hn_f[2 * p + 1];
                }
            }
        }
    }

    if constexpr (HasInject) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                inj_acc[r] += __shfl_xor_sync(0xFFFFFFFFU, inj_acc[r], offset);
            }
            if (lane == 0) { scratch_inj[r][warp] = inj_acc[r]; }
        }
        __syncthreads();
        if (threadIdx.x < 4U) {
            const int r = static_cast<int>(threadIdx.x);
            float tot   = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { tot += scratch_inj[r][w]; }
            const float v = __bfloat162float(__float2bfloat16_rn(tot)) * 0.25F;
            inject_out[static_cast<std::size_t>(t) * 4 + r] = 2.0F * sigmoidf(v);
        }
    }
}

template <class NormWeight, int Threads, bool HasInject>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 4 : 3) hc_fp8_norm_winj_kernel(
    const std::uint8_t* __restrict__ h_fp8, const float* __restrict__ eff_inv_rms,
    const NormWeight* __restrict__ norm_weight, const std::uint8_t* __restrict__ w_inj_fp8,
    int hidden, int width, std::uint8_t* __restrict__ hn_fp8, float* __restrict__ inject_out) {
    pdl::enter();
    constexpr int kWarps = Threads / 32;
    __shared__ float scratch_inj[4][kWarps];

    const int t    = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x) * 8;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31U);

    float inj_acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float eff_inv   = eff_inv_rms[static_cast<std::size_t>(t) * 4 + s];
        const std::size_t col = static_cast<std::size_t>(s) * hidden + d;
        const std::size_t off = static_cast<std::size_t>(t) * width + col;
        const uint2 x_in_fp8  = *reinterpret_cast<const uint2*>(h_fp8 + off);
        const auto* x_pairs   = reinterpret_cast<const std::uint16_t*>(&x_in_fp8);

        float nw[8];
        load_norm8(norm_weight + col, nw);

        uint2 hn_out_fp8;
        auto* hn_u16 = reinterpret_cast<std::uint16_t*>(&hn_out_fp8);
        float hn_f[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(x_pairs[p], __NV_E4M3);
            const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
            const float hn0        = f2.x * eff_inv * (1.0F + nw[2 * p]);
            const float hn1        = f2.y * eff_inv * (1.0F + nw[2 * p + 1]);
            hn_u16[p]              = static_cast<std::uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(hn0, hn1), __NV_SATFINITE, __NV_E4M3));
            if constexpr (HasInject) {
                const __half2_raw nraw = __nv_cvt_fp8x2_to_halfraw2(hn_u16[p], __NV_E4M3);
                const float2 nf2       = __half22float2(*reinterpret_cast<const __half2*>(&nraw));
                hn_f[2 * p]            = nf2.x;
                hn_f[2 * p + 1]        = nf2.y;
            }
        }
        *reinterpret_cast<uint2*>(hn_fp8 + off) = hn_out_fp8;

        if constexpr (HasInject) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint2 wr_fp8 =
                    *reinterpret_cast<const uint2*>(w_inj_fp8 + static_cast<std::size_t>(r) * width + col);
                const auto* wr_u16 = reinterpret_cast<const std::uint16_t*>(&wr_fp8);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const __half2_raw wraw = __nv_cvt_fp8x2_to_halfraw2(wr_u16[p], __NV_E4M3);
                    const float2 wf2       = __half22float2(*reinterpret_cast<const __half2*>(&wraw));
                    inj_acc[r] += wf2.x * hn_f[2 * p] + wf2.y * hn_f[2 * p + 1];
                }
            }
        }
    }

    if constexpr (HasInject) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                inj_acc[r] += __shfl_xor_sync(0xFFFFFFFFU, inj_acc[r], offset);
            }
            if (lane == 0) { scratch_inj[r][warp] = inj_acc[r]; }
        }
        __syncthreads();
        if (threadIdx.x < 4U) {
            const int r = static_cast<int>(threadIdx.x);
            float tot   = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { tot += scratch_inj[r][w]; }
            const float v = __bfloat162float(__float2bfloat16_rn(tot)) * 0.25F;
            inject_out[static_cast<std::size_t>(t) * 4 + r] = 2.0F * sigmoidf(v);
        }
    }
}

void launch_hc_fp8_norm_winj(const Tensor& res_s, const Tensor& inv_s, const Tensor& norm_weight,
                             const std::uint8_t* w_inj_fp8, int hidden, int threads, Tensor& hn_s,
                             Tensor* inj_s, cudaStream_t stream) {
    const pdl::LaunchConfig cfg{dim3(1, res_s.ne[1]), dim3(threads), 0, stream};
    auto* hn_ptr             = static_cast<std::uint8_t*>(hn_s.data);
    float* inj_ptr           = inj_s != nullptr ? static_cast<float*>(inj_s->data) : nullptr;
    const auto* res_ptr      = static_cast<const std::uint8_t*>(res_s.data);
    const auto* inv_ptr      = static_cast<const float*>(inv_s.data);
    const bool has_inj       = inj_ptr != nullptr;
    auto dispatch            = [&]<class NormWeight, int Threads>() {
        if (has_inj) {
            return pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    hc_fp8_norm_winj_kernel<NormWeight, Threads, true>, res_ptr, inv_ptr,
                                    static_cast<const NormWeight*>(norm_weight.data), w_inj_fp8, hidden,
                                    res_s.ne[0], hn_ptr, inj_ptr);
        }
        return pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                hc_fp8_norm_winj_kernel<NormWeight, Threads, false>, res_ptr, inv_ptr,
                                static_cast<const NormWeight*>(norm_weight.data), w_inj_fp8, hidden,
                                res_s.ne[0], hn_ptr, inj_ptr);
    };
    cudaError_t st = cudaSuccess;
    if (norm_weight.dtype == DType::FP32) {
        st = (threads == kVec8Threads) ? dispatch.template operator()<float, kVec8Threads>()
                                       : dispatch.template operator()<float, kVec8Threads2048>();
    } else {
        st = (threads == kVec8Threads) ? dispatch.template operator()<bf16, kVec8Threads>()
                                       : dispatch.template operator()<bf16, kVec8Threads2048>();
    }
    if (st != cudaSuccess) { check_launch("hc_fp8_norm_winj"); }
}

void launch_hc_fp8_inject_norm_winj(const Tensor& y_s, const Tensor& pinj_s, Tensor& res_s,
                                    Tensor& rsc_s, const Tensor& norm_weight,
                                    const std::uint8_t* w_inj_fp8, int hidden, int threads, float eps,
                                    Tensor& hn_s, Tensor* inj_s, cudaStream_t stream) {
    const pdl::LaunchConfig cfg{dim3(1, y_s.ne[1]), dim3(threads), 0, stream};
    const auto* y_ptr    = static_cast<const bf16*>(y_s.data);
    const auto* pinj_ptr = static_cast<const float*>(pinj_s.data);
    auto* res_ptr        = static_cast<std::uint8_t*>(res_s.data);
    auto* rsc_ptr        = static_cast<float*>(rsc_s.data);
    auto* hn_ptr         = static_cast<std::uint8_t*>(hn_s.data);
    float* inj_ptr       = inj_s != nullptr ? static_cast<float*>(inj_s->data) : nullptr;
    const bool has_inj   = inj_ptr != nullptr;
    auto dispatch        = [&]<class NormWeight, int Threads>() {
        if (has_inj) {
            return pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    hc_fp8_inject_norm_winj_kernel<NormWeight, Threads, true>, y_ptr, pinj_ptr,
                                    res_ptr, rsc_ptr, static_cast<const NormWeight*>(norm_weight.data),
                                    w_inj_fp8, hidden, res_s.ne[0], eps, hn_ptr, inj_ptr);
        }
        return pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                hc_fp8_inject_norm_winj_kernel<NormWeight, Threads, false>, y_ptr, pinj_ptr,
                                res_ptr, rsc_ptr, static_cast<const NormWeight*>(norm_weight.data),
                                w_inj_fp8, hidden, res_s.ne[0], eps, hn_ptr, inj_ptr);
    };
    cudaError_t st = cudaSuccess;
    if (norm_weight.dtype == DType::FP32) {
        st = (threads == kVec8Threads) ? dispatch.template operator()<float, kVec8Threads>()
                                       : dispatch.template operator()<float, kVec8Threads2048>();
    } else {
        st = (threads == kVec8Threads) ? dispatch.template operator()<bf16, kVec8Threads>()
                                       : dispatch.template operator()<bf16, kVec8Threads2048>();
    }
    if (st != cudaSuccess) { check_launch("hc_fp8_inject_norm_winj"); }
}

__global__ void prepack_down_q8_to_fp8_kernel(const std::uint8_t* __restrict__ codes,
                                              const std::uint16_t* __restrict__ scales, int n, int k,
                                              int kg, std::uint8_t* __restrict__ dst) {
    const int row  = static_cast<int>(blockIdx.y);
    const int col8 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (col8 >= k) { return; }
    std::uint8_t* out_p = dst + static_cast<std::size_t>(row) * k + col8;
    if (row >= n) {
        *reinterpret_cast<uint2*>(out_p) = uint2{0u, 0u};
        return;
    }
    const int gg            = col8 >> 5;
    const std::size_t gi    = static_cast<std::size_t>(row) * kg + gg;
    const float sc          = __half2float(__ushort_as_half(scales[gi]));
    const uint2 packed      = *reinterpret_cast<const uint2*>(codes + gi * 32 + (col8 & 31));
    std::uint16_t out_u16[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
        const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
        const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
        out_u16[pair]       = __nv_cvt_float2_to_fp8x2(
            make_float2(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(out_p) = *reinterpret_cast<const uint2*>(out_u16);
}

__global__ void prepack_up_q8_to_fp8_kernel(const std::uint8_t* __restrict__ codes,
                                            const std::uint16_t* __restrict__ scales, int hidden, int k,
                                            int kg, std::uint8_t* __restrict__ dst) {
    const int panel = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int k8    = k >> 3;
    const int total = 128 * k8;
    for (int item = tid; item < total; item += 256) {
        const int lrow         = item / k8;
        const int col8         = (item % k8) << 3;
        const int grow         = (lrow >> 5) * hidden + panel * 32 + (lrow & 31);
        const int gg           = col8 >> 5;
        const std::size_t gi   = static_cast<std::size_t>(grow) * kg + gg;
        const float sc         = __half2float(__ushort_as_half(scales[gi]));
        const uint2 packed     = *reinterpret_cast<const uint2*>(codes + gi * 32 + (col8 & 31));
        std::uint16_t out_u16[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
            const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
            const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
            out_u16[pair]       = __nv_cvt_float2_to_fp8x2(
                make_float2(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc), __NV_SATFINITE, __NV_E4M3);
        }
        std::uint8_t* out_p = dst + (static_cast<std::size_t>(panel) * 128 + lrow) * k + col8;
        *reinterpret_cast<uint2*>(out_p) = *reinterpret_cast<const uint2*>(out_u16);
    }
}

__global__ void gates_kernel(const bf16* __restrict__ z, int rows, int rank, int streams, int columns,
                             bf16* __restrict__ mix, float* __restrict__ inject) {
    pdl::enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= rows || t >= columns) { return; }
    const float scale = 1.0F / static_cast<float>(streams);
    const float v     = __bfloat162float(z[static_cast<std::size_t>(t) * rows + i]) * scale;
    if (i < rank) {
        mix[static_cast<std::size_t>(t) * rank + i] = __float2bfloat16_rn(v * sigmoidf(v));
    } else if (inject != nullptr) {
        inject[static_cast<std::size_t>(t) * streams + (i - rank)] = 2.0F * sigmoidf(v);
    }
}

// The SiLU half of z in V-element register-cached vectors (one load, one store per 8 or 4 rows); the
// injection rows stay scalar. Elementwise, so the bits do not depend on V or the thread mapping.
template <int V>
__global__ void gates_vec_kernel(const bf16* __restrict__ z, int rows, int rank, int streams,
                                 bf16* __restrict__ mix, float* __restrict__ inject) {
    pdl::enter();
    const int item    = threadIdx.x;
    const int t       = blockIdx.y;
    const int vectors = rank / V;
    if (item < vectors) {
        unsigned bits[V / 2];
        if constexpr (V == 8) {
            const uint4 packed =
                *reinterpret_cast<const uint4*>(z + static_cast<std::size_t>(t) * rows + item * V);
            bits[0] = packed.x;
            bits[1] = packed.y;
            bits[2] = packed.z;
            bits[3] = packed.w;
        } else {
            const uint2 packed =
                *reinterpret_cast<const uint2*>(z + static_cast<std::size_t>(t) * rows + item * V);
            bits[0] = packed.x;
            bits[1] = packed.y;
        }
        unsigned out[V / 2];
        const float scale = 1.0F / static_cast<float>(streams);
#pragma unroll
        for (int g = 0; g < V / 2; ++g) {
            const __nv_bfloat162 in = *reinterpret_cast<const __nv_bfloat162*>(&bits[g]);
            const float v0          = __bfloat162float(in.x) * scale;
            const float v1          = __bfloat162float(in.y) * scale;
            const __nv_bfloat162 r  = __floats2bfloat162_rn(v0 * sigmoidf(v0), v1 * sigmoidf(v1));
            out[g]                  = *reinterpret_cast<const unsigned*>(&r);
        }
        if constexpr (V == 8) {
            const uint4 packed{out[0], out[1], out[2], out[3]};
            *reinterpret_cast<uint4*>(mix + static_cast<std::size_t>(t) * rank + item * V) = packed;
        } else {
            const uint2 packed{out[0], out[1]};
            *reinterpret_cast<uint2*>(mix + static_cast<std::size_t>(t) * rank + item * V) = packed;
        }
    } else if (inject != nullptr && item - vectors < streams) {
        const float scale = 1.0F / static_cast<float>(streams);
        const float v = __bfloat162float(z[static_cast<std::size_t>(t) * rows + rank + (item - vectors)]) * scale;
        inject[static_cast<std::size_t>(t) * streams + (item - vectors)] = 2.0F * sigmoidf(v);
    }
}

// gates_kernel over z's rows from two projections: the rank mix rows from z_mix [rank, T], the S injection rows
// from z_inject [S, T] (a hyper-connection whose injection rows are their own projection).
__global__ void gates_split_kernel(const bf16* __restrict__ z_mix, const bf16* __restrict__ z_inject, int rank,
                                   int streams, int columns, bf16* __restrict__ mix, float* __restrict__ inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank + streams) { return; }
    const float scale = 1.0F / static_cast<float>(streams);
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        if (i < rank) {
            const float v = __bfloat162float(z_mix[static_cast<std::size_t>(t) * rank + i]) * scale;
            mix[static_cast<std::size_t>(t) * rank + i] = __float2bfloat16_rn(v * sigmoidf(v));
        } else {
            const float v = __bfloat162float(z_inject[static_cast<std::size_t>(t) * streams + (i - rank)]) * scale;
            inject[static_cast<std::size_t>(t) * streams + (i - rank)] = 2.0F * sigmoidf(v);
        }
    }
}

__global__ void collapse_kernel(const bf16* __restrict__ logits, const bf16* __restrict__ normalized,
                                int hidden, int streams, int columns, bf16* __restrict__ out) {
    pdl::enter();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    float sum = 0.0F;
    for (int s = 0; s < streams; ++s) {
        const std::size_t i = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
        sum += sigmoidf(__bfloat162float(logits[i])) * __bfloat162float(normalized[i]);
    }
    out[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(sum / static_cast<float>(streams));
}

__global__ void inject_kernel(const bf16* __restrict__ y, const float* __restrict__ inject, int hidden,
                              int streams, int columns, bf16* __restrict__ residual) {
    // A programmatic dependent; its small grid lets the next mixer launch and fetch its weights at once.
    pdl::enter();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const float v           = __bfloat162float(y[static_cast<std::size_t>(t) * hidden + d]);
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        bf16& r = residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d];
        r       = __float2bfloat16_rn(__bfloat162float(r) + inject[static_cast<std::size_t>(t) * streams + s] * v);
    }
}

__global__ void expand_kernel(const bf16* __restrict__ x, int hidden, int streams, int columns,
                              bf16* __restrict__ residual) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const bf16 v            = x[static_cast<std::size_t>(t) * hidden + d];
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d] = v;
    }
}

__launch_bounds__(320) __global__ void collapse_vec8_kernel(const bf16* __restrict__ logits,
                                                            const bf16* __restrict__ normalized, int hidden,
                                                            int streams, int columns, bf16* __restrict__ out) {
    pdl::enter();
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    float sum[8]            = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    for (int s = 0; s < streams; ++s) {
        const std::size_t i   = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
        const uint4 l_packed  = *reinterpret_cast<const uint4*>(logits + i);
        const uint4 n_packed  = *reinterpret_cast<const uint4*>(normalized + i);
        const bf16* l_bf16    = reinterpret_cast<const bf16*>(&l_packed);
        const bf16* n_bf16    = reinterpret_cast<const bf16*>(&n_packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum[j] += sigmoidf(__bfloat162float(l_bf16[j])) * __bfloat162float(n_bf16[j]);
        }
    }
    const float inv_streams = static_cast<float>(streams);
    uint4 out_packed;
    bf16* out_bf16 = reinterpret_cast<bf16*>(&out_packed);
#pragma unroll
    for (int j = 0; j < 8; ++j) { out_bf16[j] = __float2bfloat16_rn(sum[j] / inv_streams); }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(t) * hidden + d) = out_packed;
}

__launch_bounds__(320) __global__ void inject_vec8_kernel(const bf16* __restrict__ y, const float* __restrict__ inject,
                                                          int hidden, int streams, int columns,
                                                          bf16* __restrict__ residual) {
    pdl::enter();
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const uint4 y_packed = *reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(t) * hidden + d);
    const bf16* y_bf16   = reinterpret_cast<const bf16*>(&y_packed);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = __bfloat162float(y_bf16[j]); }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        const float inj = inject[static_cast<std::size_t>(t) * streams + s];
        uint4* r_ptr    = reinterpret_cast<uint4*>(
            residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d);
        uint4 r_packed = *r_ptr;
        bf16* r        = reinterpret_cast<bf16*>(&r_packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) { r[j] = __float2bfloat16_rn(__bfloat162float(r[j]) + inj * v[j]); }
        *r_ptr = r_packed;
    }
}

__launch_bounds__(320) __global__ void expand_vec8_kernel(const bf16* __restrict__ x, int hidden, int streams,
                                                          int columns, bf16* __restrict__ residual) {
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const uint4 v           = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * hidden + d);
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        *reinterpret_cast<uint4*>(
            residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d) = v;
    }
}

bool aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

bool aligned_8(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U;
}

// out column t (row pitch `pitch` elements) = the mean of the streams, summed in stream order.
__global__ void stream_mean_kernel(const bf16* __restrict__ residual, int hidden, int streams, int columns,
                                   std::int64_t pitch, bf16* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    const bf16* column      = residual + static_cast<std::size_t>(t) * width + d;
    float sum               = 0.0F;
    for (int s = 0; s < streams; ++s) { sum += __bfloat162float(column[static_cast<std::size_t>(s) * hidden]); }
    out[static_cast<std::size_t>(t) * pitch + d] = __float2bfloat16_rn(sum / static_cast<float>(streams));
}

__launch_bounds__(320) __global__ void stream_mean_vec8_kernel(const bf16* __restrict__ residual, int hidden,
                                                               int streams, int columns, std::int64_t pitch,
                                                               bf16* __restrict__ out) {
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    const bf16* column      = residual + static_cast<std::size_t>(t) * width + d;
    float sum[8]            = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    for (int s = 0; s < streams; ++s) {
        const uint4 r_packed = *reinterpret_cast<const uint4*>(column + static_cast<std::size_t>(s) * hidden);
        const bf16* r_vals   = reinterpret_cast<const bf16*>(&r_packed);
#pragma unroll
        for (int k = 0; k < 8; ++k) { sum[k] += __bfloat162float(r_vals[k]); }
    }
    const float inv_s = 1.0F / static_cast<float>(streams);
    uint4 out_packed;
    bf16* out_vals = reinterpret_cast<bf16*>(&out_packed);
#pragma unroll
    for (int k = 0; k < 8; ++k) { out_vals[k] = __float2bfloat16_rn(sum[k] * inv_s); }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(t) * pitch + d) = out_packed;
}

// The composed route's helper (external entry point defined below in namespace infernix::ops).

void hyper_connection_inject_norm(const Tensor& y, const Tensor& inject, Tensor& residual,
                                  const Tensor& weight, std::int32_t streams, float eps, Tensor& out,
                                  cudaStream_t stream) {
    require(streams > 0 && contiguous_2d(y, DType::BF16) && contiguous_2d(inject, DType::FP32) &&
                contiguous_2d(residual, DType::BF16) && contiguous_2d(out, DType::BF16) &&
                (contiguous_2d(weight, DType::BF16) || contiguous_2d(weight, DType::FP32)),
            "inject norm requires contiguous tensors and a BF16 or FP32 weight");
    const int width = residual.ne[0], columns = residual.ne[1];
    require(width % streams == 0 && (width / streams) % 8 == 0 && weight.ne[0] == width &&
                weight.ne[1] == 1 && out.ne[0] == width && out.ne[1] == columns && columns > 0 &&
                y.ne[0] == width / streams && y.ne[1] == columns && inject.ne[0] == streams &&
                inject.ne[1] == columns,
            "inject norm shapes disagree");
    require(eps > 0, "norm epsilon must be positive");
    require(width / streams <= kThreads * kNormPerThread, "norm streams are wider than 4096");
    const int hidden = width / streams;
    const bool aligned =
        aligned_16(y.data) && aligned_16(residual.data) && aligned_16(weight.data) && aligned_16(out.data);
    const bool vec8_2560 = hidden == kVec8Threads * 8 && aligned;
    const bool vec8_2048 = hidden == kVec8Threads2048 * 8 && aligned;
    const pdl::Dependency dep = columns <= 16 ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized;
    const pdl::LaunchConfig cfg{dim3(streams, columns),
                                dim3(vec8_2560 ? kVec8Threads : (vec8_2048 ? kVec8Threads2048 : kThreads)), 0, stream};
    cudaError_t status = cudaSuccess;
    if (weight.dtype == DType::FP32) {
        if (vec8_2560) {
            status = pdl::launch_with(dep, cfg, inject_norm_vec8_kernel<float, kVec8Threads>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const float*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else if (vec8_2048) {
            status = pdl::launch_with(dep, cfg, inject_norm_vec8_kernel<float, kVec8Threads2048>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const float*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else if (hidden == kThreads * 10) {
            status = pdl::launch_with(dep, cfg, inject_norm_kernel<float, 10, true>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const float*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else {
            status = pdl::launch_with(dep, cfg, inject_norm_kernel<float>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const float*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        }
    } else {
        if (vec8_2560) {
            status = pdl::launch_with(dep, cfg, inject_norm_vec8_kernel<bf16, kVec8Threads>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else if (vec8_2048) {
            status = pdl::launch_with(dep, cfg, inject_norm_vec8_kernel<bf16, kVec8Threads2048>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else if (hidden == kThreads * 10) {
            status = pdl::launch_with(dep, cfg, inject_norm_kernel<bf16, 10, true>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        } else {
            status = pdl::launch_with(dep, cfg, inject_norm_kernel<bf16>,
                                      static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                                      static_cast<bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                                      hidden, streams, width, eps, static_cast<bf16*>(out.data));
        }
    }
    if (status != cudaSuccess) { check_launch("inject norm"); }
}

void hyper_connection_gates(const Tensor& z, std::int32_t rank, std::int32_t streams, Tensor& mix,
                            Tensor* inject, cudaStream_t stream) {
    require(contiguous_2d(z, DType::BF16) && contiguous_2d(mix, DType::BF16) && rank > 0 && streams > 0,
            "gates require contiguous BF16 tensors");
    const int columns = z.ne[1];
    const int rows    = rank + (inject != nullptr ? streams : 0);
    require(z.ne[0] == rows && mix.ne[0] == rank && mix.ne[1] == columns && columns > 0,
            "gates shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams &&
                    inject->ne[1] == columns,
                "gates inject output must be FP32 [S, T]");
    }
    // z's column pitch is rank + streams, so Flash-Next's 324-row z admits 4-element vectors, not
    // 8, whenever the injection rows are present; 8-element vectors need the whole pitch 16-byte
    // aligned. One CTA per column covers rank / V + streams threads. The vector consumer serves the
    // verification widths (at most 16 columns, where multi-row verification lands): launched as a
    // programmatic dependent it overlaps the down projection's tail there, while from 17 columns the
    // scalar serialized form measured faster in both parts — the early-launched gates' CTAs hold SM
    // slots ahead of the down projection's later waves, and the one-CTA-per-column grid loses to the
    // wide scalar grid's latency at prefill widths (infernix_hyper_connection_bench, GB10,
    // interleaved: T = 32 +1.4% programmatic and +0.8% vector-serialized vs HEAD's scalar serialized).
    const bf16* zdata     = static_cast<const bf16*>(z.data);
    bf16* mixdata         = static_cast<bf16*>(mix.data);
    float* injectdata     = inject != nullptr ? static_cast<float*>(inject->data) : nullptr;
    const int inject_rows = inject != nullptr ? streams : 0;
    if (columns <= 16 && rank % 8 == 0 && (inject == nullptr || rows % 8 == 0) && aligned_16(z.data) &&
        aligned_16(mix.data) && rank / 8 + inject_rows <= 1024) {
        const dim3 block((rank / 8 + inject_rows + 31) / 32 * 32);
        if (pdl::launch_consumer({dim3(1, columns), block, 0, stream}, gates_vec_kernel<8>, zdata, rows, rank,
                                 streams, mixdata, injectdata) != cudaSuccess) {
            check_launch("gates");
        }
        return;
    }
    if (columns <= 16 && rank % 4 == 0 && (inject == nullptr || rows % 4 == 0) && aligned_8(z.data) &&
        aligned_8(mix.data) && rank / 4 + inject_rows <= 1024) {
        const dim3 block((rank / 4 + inject_rows + 31) / 32 * 32);
        if (pdl::launch_consumer({dim3(1, columns), block, 0, stream}, gates_vec_kernel<4>, zdata, rows, rank,
                                 streams, mixdata, injectdata) != cudaSuccess) {
            check_launch("gates");
        }
        return;
    }
    if (pdl::launch_with(pdl::Dependency::Serialized,
                         {dim3((rows + kThreads - 1) / kThreads, columns), dim3(kThreads), 0, stream}, gates_kernel,
                         zdata, rows, rank, streams, columns, mixdata, injectdata) != cudaSuccess) {
        check_launch("gates");
    }
}

void hyper_connection_gates_split(const Tensor& z_mix, const Tensor& z_inject, std::int32_t rank, std::int32_t streams,
                                  Tensor& mix, Tensor& inject, cudaStream_t stream) {
    require(contiguous_2d(z_mix, DType::BF16) && contiguous_2d(z_inject, DType::BF16) && contiguous_2d(mix, DType::BF16) &&
                contiguous_2d(inject, DType::FP32) && rank > 0 && streams > 0,
            "split gates require contiguous BF16 rows and an FP32 inject output");
    const int columns = z_mix.ne[1];
    require(z_mix.ne[0] == rank && z_inject.ne[0] == streams && z_inject.ne[1] == columns && mix.ne[0] == rank &&
                mix.ne[1] == columns && inject.ne[0] == streams && inject.ne[1] == columns && columns > 0,
            "split gates shapes disagree");
    gates_split_kernel<<<dim3((rank + streams + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(z_mix.data), static_cast<const bf16*>(z_inject.data), rank, streams, columns,
        static_cast<bf16*>(mix.data), static_cast<float*>(inject.data));
    check_launch("split gates");
}

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The composed route's intermediates: Rn, z, m and u in BF16, then the projections' own workspace.
std::size_t composed_bytes(const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
                           std::int32_t rank, std::int32_t max_tokens) {
    const auto width = static_cast<std::size_t>(up.n);
    const auto T     = static_cast<std::size_t>(max_tokens);
    (void)streams;
    return align256(width * T * 2) + align256(static_cast<std::size_t>(down.n) * T * 2) +
           align256(static_cast<std::size_t>(rank) * T * 2) + align256(width * T * 2) +
           std::max(linear_workspace_capacity_bytes(down.qtype, down.n, down.k, policy, 1, max_tokens),
                    linear_workspace_capacity_bytes(up.qtype, up.n, up.k, policy, 1, max_tokens));
}

} // namespace

namespace detail {

void hc_collapse(const Tensor& u, const Tensor& normalized, std::int32_t streams, Tensor& x, cudaStream_t stream) {
    require(contiguous_2d(u, DType::BF16) && contiguous_2d(normalized, DType::BF16) &&
                contiguous_2d(x, DType::BF16) && streams > 0,
            "collapse requires contiguous BF16 tensors");
    const int width = u.ne[0], columns = u.ne[1], hidden = x.ne[0];
    require(width == streams * hidden && normalized.ne[0] == width && normalized.ne[1] == columns &&
                x.ne[1] == columns && columns > 0,
            "collapse shapes disagree");
    // The same width rule as the gates: programmatic at the verification widths, serialized from 17
    // columns where the up projection's grid is multi-wave and the waiting consumer would hold its
    // later CTAs' SM slots (see hyper_connection_gates).
    const pdl::Dependency dependency =
        columns <= 16 ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized;
    if (hidden % 8 == 0 && aligned_16(u.data) && aligned_16(normalized.data) && aligned_16(x.data)) {
        const int vec_elems = hidden / 8;
        const int threads   = (vec_elems <= 320 && vec_elems % 32 == 0) ? vec_elems : kThreads;
        if (pdl::launch_with(dependency, {dim3((vec_elems + threads - 1) / threads, columns), dim3(threads), 0, stream},
                             collapse_vec8_kernel, static_cast<const bf16*>(u.data),
                             static_cast<const bf16*>(normalized.data), hidden, streams, columns,
                             static_cast<bf16*>(x.data)) != cudaSuccess) {
            check_launch("collapse");
        }
        return;
    }
    if (pdl::launch_with(dependency, {dim3((hidden + kThreads - 1) / kThreads, columns), dim3(kThreads), 0, stream},
                         collapse_kernel, static_cast<const bf16*>(u.data),
                         static_cast<const bf16*>(normalized.data), hidden, streams, columns,
                         static_cast<bf16*>(x.data)) != cudaSuccess) {
        check_launch("collapse");
    }
}

void hc_mix_from_normalized(const Tensor& normalized, const Weight& down, const Weight& up, LinearPolicy policy,
                            std::int32_t streams, std::int32_t rank, std::int32_t T, std::int32_t hidden,
                            Tensor& x, Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream,
                            LinearRoutes routes = LinearRoutes::Exact) {
    Tensor z = workspace.alloc(DType::BF16, {down.n, T});
    linear(normalized, down, z, policy, workspace, stream, routes);
    Tensor m = workspace.alloc(DType::BF16, {rank, T});
    hyper_connection_gates(z, rank, streams, m, inject, stream);
    if (hc_up_collapse_supported(up, hidden, streams, T)) {
        // Q8 W_up beyond the fused decode route: u stays in the MMA tile (bit-identical, §19.3.23).
        hc_up_collapse(m, up, normalized, streams, x, stream);
        return;
    }
    Tensor u = workspace.alloc(DType::BF16, {up.n, T});
    linear(m, up, u, policy, workspace, stream, routes);
    hc_collapse(u, normalized, streams, x, stream);
}

} // namespace detail

void hyper_connection_norm(const Tensor& residual, const Tensor& weight, std::int32_t streams,
                           float eps, Tensor& out, cudaStream_t stream) {
    require(streams > 0 && contiguous_2d(residual, DType::BF16) && contiguous_2d(out, DType::BF16) &&
                (contiguous_2d(weight, DType::BF16) || contiguous_2d(weight, DType::FP32)),
            "norm requires contiguous BF16 tensors and a BF16 or FP32 weight");
    const int width = residual.ne[0], columns = residual.ne[1];
    require(width % streams == 0 && (width / streams) % 8 == 0 && weight.ne[0] == width &&
                weight.ne[1] == 1 && out.ne[0] == width && out.ne[1] == columns && columns > 0,
            "norm shapes disagree");
    require(eps > 0, "norm epsilon must be positive");
    require(width / streams <= kThreads * kNormPerThread, "norm streams are wider than 4096");
    const int hidden = width / streams;
    const bool aligned = aligned_16(residual.data) && aligned_16(weight.data) && aligned_16(out.data);
    const bool vec8_2560 = hidden == kVec8Threads * 8 && aligned;
    const bool vec8_2048 = hidden == kVec8Threads2048 * 8 && aligned;
    if (vec8_2560 || vec8_2048) {
        const pdl::Dependency dep = columns <= 16 ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized;
        const pdl::LaunchConfig cfg{dim3(streams, columns),
                                    dim3(vec8_2560 ? kVec8Threads : kVec8Threads2048), 0, stream};
        const cudaError_t status =
            vec8_2560
                ? (weight.dtype == DType::FP32
                       ? pdl::launch_with(dep, cfg, norm_vec8_kernel<float, kVec8Threads>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const float*>(weight.data), hidden, width, eps,
                                          static_cast<bf16*>(out.data))
                       : pdl::launch_with(dep, cfg, norm_vec8_kernel<bf16, kVec8Threads>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(weight.data), hidden, width, eps,
                                          static_cast<bf16*>(out.data)))
                : (weight.dtype == DType::FP32
                       ? pdl::launch_with(dep, cfg, norm_vec8_kernel<float, kVec8Threads2048>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const float*>(weight.data), hidden, width, eps,
                                          static_cast<bf16*>(out.data))
                       : pdl::launch_with(dep, cfg, norm_vec8_kernel<bf16, kVec8Threads2048>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(weight.data), hidden, width, eps,
                                          static_cast<bf16*>(out.data)));
        if (status != cudaSuccess) { check_launch("norm"); }
        return;
    }
    if (weight.dtype == DType::FP32) {
        if (hidden == kThreads * 10) {
            norm_kernel<float, 10, true><<<dim3(streams, columns), kThreads, 0, stream>>>(
                static_cast<const bf16*>(residual.data), static_cast<const float*>(weight.data),
                hidden, width, eps, static_cast<bf16*>(out.data));
        } else {
            norm_kernel<float><<<dim3(streams, columns), kThreads, 0, stream>>>(
                static_cast<const bf16*>(residual.data), static_cast<const float*>(weight.data),
                hidden, width, eps, static_cast<bf16*>(out.data));
        }
    } else {
        if (hidden == kThreads * 10) {
            norm_kernel<bf16, 10, true><<<dim3(streams, columns), kThreads, 0, stream>>>(
                static_cast<const bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                hidden, width, eps, static_cast<bf16*>(out.data));
        } else {
            norm_kernel<bf16><<<dim3(streams, columns), kThreads, 0, stream>>>(
                static_cast<const bf16*>(residual.data), static_cast<const bf16*>(weight.data),
                hidden, width, eps, static_cast<bf16*>(out.data));
        }
    }
    check_launch("norm");
}

bool hyper_connection_mix_is_fused(const Weight& down, const Weight& up, std::int32_t hidden,
                                   std::int32_t streams, std::int32_t rank, std::int32_t columns) {
    return columns > 0 && detail::hc_mix_fused_supported(down, up, hidden, streams, rank, columns);
}

bool hyper_connection_mix_inv_rms_supported(const Weight& down, const Weight& up,
                                            const Tensor& norm_weight, std::int32_t hidden,
                                            std::int32_t streams, std::int32_t rank,
                                            std::int32_t columns) {
    if (hidden != kVec8Threads2048 * 8 && hidden != kVec8Threads * 8) { return false; }
    return detail::hc_down_norm_gates_supported(down, norm_weight, hidden, streams, rank, columns) &&
           detail::hc_up_collapse_norm_supported(up, norm_weight, hidden, streams, columns);
}

void hyper_connection_mix_with_inv_rms(const Tensor& residual, const Tensor& norm_weight,
                                       const Tensor& inv_rms, const Weight& down, const Weight& up,
                                       std::int32_t streams, std::int32_t rank, Tensor& x,
                                       Tensor* inject, WorkspaceArena& workspace,
                                       cudaStream_t stream) {
    require((contiguous_2d(residual, DType::BF16) || contiguous_2d(residual, DType::U8)) &&
                contiguous_2d(x, DType::BF16) && contiguous_2d(inv_rms, DType::FP32) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) &&
                streams > 0 && rank > 0,
            "mix_with_inv_rms requires contiguous tensors");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden &&
                inv_rms.ne[0] == streams && inv_rms.ne[1] == T &&
                norm_weight.ne[0] == residual.ne[0] && down.k == residual.ne[0] &&
                up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix_with_inv_rms shapes disagree");
    auto scope = workspace.scope();
    if (residual.dtype == DType::U8 && T >= 256 && streams == 4 &&
        down.prepacked_fp8 != nullptr && up.prepacked_fp8 != nullptr &&
        hyper_connection_mix_inv_rms_supported(down, up, norm_weight, hidden, streams, rank, T)) {
        constexpr std::int32_t kSlab = 1024;
        const int threads            = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
        const std::int32_t alloc_t   = std::min(T, kSlab + 256);
        Tensor hn_fp8                = workspace.alloc(DType::U8, {residual.ne[0], alloc_t});
        Tensor mix_fp8               = workspace.alloc(DType::U8, {rank, alloc_t});
        const auto* w_inj_fp8 =
            (inject != nullptr) ? (down.prepacked_fp8 + static_cast<std::size_t>(rank) * residual.ne[0])
                                : nullptr;
        for (std::int32_t t0 = 0; t0 < T;) {
            std::int32_t n = std::min(kSlab, T - t0);
            if (T - (t0 + n) > 0 && T - (t0 + n) < 256) { n = T - t0; }
            const Tensor res_s = residual.slice(1, t0, n);
            const Tensor inv_s = inv_rms.slice(1, t0, n);
            Tensor x_s         = x.slice(1, t0, n);
            Tensor hn_s        = hn_fp8.slice(1, 0, n);
            Tensor mix_s       = mix_fp8.slice(1, 0, n);
            std::optional<Tensor> inj_s;
            if (inject != nullptr) { inj_s = inject->slice(1, t0, n); }
            launch_hc_fp8_norm_winj(res_s, inv_s, norm_weight, w_inj_fp8, hidden, threads, hn_s,
                                    inj_s ? &*inj_s : nullptr, stream);
            detail::hc_down_hn_fp8_gates(hn_s, down, streams, rank, mix_s, stream);
            detail::hc_up_collapse_hn_fp8(mix_s, up, hn_s, streams, x_s, stream);
            t0 += n;
        }
        return;
    }
    Tensor m   = workspace.alloc(DType::BF16, {rank, T});
    detail::hc_down_norm_gates(residual, norm_weight, inv_rms, down, streams, rank, m, inject, stream);
    detail::hc_up_collapse_norm(m, up, residual, norm_weight, inv_rms, streams, x, stream);
}

void hyper_connection_mix_normalized(const Tensor& normalized, const Weight& down, const Weight& up,
                                     LinearPolicy policy, std::int32_t streams, std::int32_t rank, Tensor& x,
                                     Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream,
                                     LinearRoutes routes) {
    require(contiguous_2d(normalized, DType::BF16) && contiguous_2d(x, DType::BF16) && streams > 0 && rank > 0,
            "mix_normalized requires contiguous BF16 tensors");
    const std::int32_t T = normalized.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && normalized.ne[0] == streams * hidden &&
                down.k == normalized.ne[0] && up.n == normalized.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix_normalized shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams && inject->ne[1] == T,
                "mix_normalized inject output must be FP32 [S, T]");
    }
    auto scope = workspace.scope();
    detail::hc_mix_from_normalized(normalized, down, up, policy, streams, rank, T, hidden, x, inject, workspace,
                                   stream, routes);
}

namespace {

// The composed route's last steps from the gates' m: W_up m and the collapse into x, or the up + collapse route that
// keeps u on chip where it serves the call.
void compose_up(const Tensor& m, const Weight& up_bf16, const Tensor& normalized, LinearPolicy policy,
                std::int32_t streams, Tensor& x, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t T = m.ne[1], hidden = x.ne[0];
    if (detail::hc_up_collapse_supported(up_bf16, hidden, streams, T)) {
        // Q8 W_up beyond the fused decode route: u stays in the MMA tile (bit-identical, §19.3.23).
        detail::hc_up_collapse(m, up_bf16, normalized, streams, x, stream);
        return;
    }
    Tensor u = workspace.alloc(DType::BF16, {up_bf16.n, T});
    linear(m, up_bf16, u, policy, workspace, stream);
    detail::hc_collapse(u, normalized, streams, x, stream);
}

} // namespace

void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) && streams > 0 &&
                rank > 0,
            "mix requires contiguous BF16 tensors and a BF16 or FP32 norm weight");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && norm_weight.ne[0] == residual.ne[0] &&
                down.k == residual.ne[0] && up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams && inject->ne[1] == T,
                "mix inject output must be FP32 [S, T]");
    }
    require(eps > 0, "mix epsilon must be positive");
    auto scope = workspace.scope();
    if (detail::hc_mix_fused_supported(down, up, hidden, streams, rank, T)) {
        const DeviceSpan partials = workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
        detail::hc_mix_fused(residual, norm_weight, down, up, streams, rank, eps, x, inject, partials.data, stream);
        return;
    }
    if (aligned_16(residual.data) &&
        hyper_connection_mix_inv_rms_supported(down, up, norm_weight, hidden, streams, rank, T)) {
        Tensor inv_rms = workspace.alloc(DType::FP32, {streams, T});
        const int threads = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
        const pdl::LaunchConfig cfg{dim3(streams, T), dim3(threads), 0, stream};
        const cudaError_t st =
            (threads == kVec8Threads)
                ? pdl::launch_with(pdl::Dependency::Serialized, cfg, inv_rms_vec8_kernel<kVec8Threads>,
                                   static_cast<const bf16*>(residual.data), hidden, streams, residual.ne[0], eps,
                                   static_cast<float*>(inv_rms.data))
                : pdl::launch_with(pdl::Dependency::Serialized, cfg, inv_rms_vec8_kernel<kVec8Threads2048>,
                                   static_cast<const bf16*>(residual.data), hidden, streams, residual.ne[0], eps,
                                   static_cast<float*>(inv_rms.data));
        if (st != cudaSuccess) { check_launch("inv_rms"); }
        hyper_connection_mix_with_inv_rms(residual, norm_weight, inv_rms, down, up, streams, rank, x, inject,
                                          workspace, stream);
        return;
    }
    Tensor normalized = workspace.alloc(DType::BF16, {residual.ne[0], T});
    hyper_connection_norm(residual, norm_weight, streams, eps, normalized, stream);
    detail::hc_mix_from_normalized(normalized, down, up, policy, streams, rank, T, hidden, x, inject, workspace,
                                   stream, routes);
}

void hyper_connection_inject_mix(const Tensor& y, const Tensor& pending_inject, Tensor& residual,
                                 const Tensor& norm_weight, const Weight& down, const Weight& up,
                                 LinearPolicy policy, std::int32_t streams, std::int32_t rank, float eps,
                                 Tensor& x, Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream,
                                 LinearRoutes routes, Tensor* residual_fp8_scale) {
    const bool fp8_res = residual.dtype == DType::U8;
    require((fp8_res ? (contiguous_2d(residual, DType::U8) && residual_fp8_scale != nullptr &&
                        contiguous_2d(*residual_fp8_scale, DType::FP32))
                     : contiguous_2d(residual, DType::BF16)) &&
                contiguous_2d(x, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) && streams > 0 &&
                rank > 0,
            "inject mix requires contiguous tensors and a BF16 or FP32 norm weight");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && norm_weight.ne[0] == residual.ne[0] &&
                down.k == residual.ne[0] && up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "inject mix shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams && inject->ne[1] == T,
                "inject mix output must be FP32 [S, T]");
    }
    require(eps > 0, "inject mix epsilon must be positive");
    require(inject == nullptr || inject->data != pending_inject.data,
            "inject mix: the mix's injects would overwrite the pending ones");
    auto scope = workspace.scope();
    if (fp8_res) {
        require(aligned_16(y.data) && aligned_16(residual.data) &&
                    (hidden == kVec8Threads * 8 || hidden == kVec8Threads2048 * 8) &&
                    hyper_connection_mix_inv_rms_supported(down, up, norm_weight, hidden, streams, rank, T),
                "inject mix FP8 residual requires aligned vec8 inv_rms route");
        const int threads = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
        auto run_inject = [&](const Tensor& y_s, const Tensor& pinj_s, Tensor& res_s,
                              Tensor& rsc_s, Tensor& inv_s) {
            if (streams == 4) {
                const pdl::LaunchConfig cfg{dim3(1, y_s.ne[1]), dim3(threads), 0, stream};
                const cudaError_t st =
                    (threads == kVec8Threads)
                        ? pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                           inject_inv_rms_fp8_all4_vec8_kernel<kVec8Threads>,
                                           static_cast<const bf16*>(y_s.data),
                                           static_cast<const float*>(pinj_s.data),
                                           static_cast<std::uint8_t*>(res_s.data),
                                           static_cast<float*>(rsc_s.data), hidden, res_s.ne[0], eps,
                                           static_cast<float*>(inv_s.data))
                        : pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                           inject_inv_rms_fp8_all4_vec8_kernel<kVec8Threads2048>,
                                           static_cast<const bf16*>(y_s.data),
                                           static_cast<const float*>(pinj_s.data),
                                           static_cast<std::uint8_t*>(res_s.data),
                                           static_cast<float*>(rsc_s.data), hidden, res_s.ne[0], eps,
                                           static_cast<float*>(inv_s.data));
                if (st != cudaSuccess) { check_launch("inject_inv_rms_fp8_all4"); }
            } else {
                const pdl::LaunchConfig cfg{dim3(streams, y_s.ne[1]), dim3(threads), 0, stream};
                const cudaError_t st =
                    (threads == kVec8Threads)
                        ? pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                           inject_inv_rms_fp8_vec8_kernel<kVec8Threads>,
                                           static_cast<const bf16*>(y_s.data),
                                           static_cast<const float*>(pinj_s.data),
                                           static_cast<std::uint8_t*>(res_s.data),
                                           static_cast<float*>(rsc_s.data), hidden, streams, res_s.ne[0],
                                           eps, static_cast<float*>(inv_s.data))
                        : pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                           inject_inv_rms_fp8_vec8_kernel<kVec8Threads2048>,
                                           static_cast<const bf16*>(y_s.data),
                                           static_cast<const float*>(pinj_s.data),
                                           static_cast<std::uint8_t*>(res_s.data),
                                           static_cast<float*>(rsc_s.data), hidden, streams, res_s.ne[0],
                                           eps, static_cast<float*>(inv_s.data));
                if (st != cudaSuccess) { check_launch("inject_inv_rms_fp8"); }
            }
        };
        if (T >= 256 && streams == 4 && down.prepacked_fp8 != nullptr && up.prepacked_fp8 != nullptr) {
            constexpr std::int32_t kSlab = 1024;
            const std::int32_t alloc_t   = std::min(T, kSlab + 256);
            Tensor hn_fp8                = workspace.alloc(DType::U8, {residual.ne[0], alloc_t});
            Tensor mix_fp8               = workspace.alloc(DType::U8, {rank, alloc_t});
            const auto* w_inj_fp8 =
                (inject != nullptr) ? (down.prepacked_fp8 + static_cast<std::size_t>(rank) * residual.ne[0])
                                    : nullptr;
            for (std::int32_t t0 = 0; t0 < T;) {
                std::int32_t n = std::min(kSlab, T - t0);
                if (T - (t0 + n) > 0 && T - (t0 + n) < 256) { n = T - t0; }
                const Tensor y_s    = y.slice(1, t0, n);
                const Tensor pinj_s = pending_inject.slice(1, t0, n);
                Tensor res_s        = residual.slice(1, t0, n);
                Tensor rsc_s        = residual_fp8_scale->slice(1, t0, n);
                Tensor x_s          = x.slice(1, t0, n);
                Tensor hn_s         = hn_fp8.slice(1, 0, n);
                Tensor mix_s        = mix_fp8.slice(1, 0, n);
                std::optional<Tensor> inj_s;
                if (inject != nullptr) { inj_s = inject->slice(1, t0, n); }
                launch_hc_fp8_inject_norm_winj(y_s, pinj_s, res_s, rsc_s, norm_weight, w_inj_fp8, hidden,
                                               threads, eps, hn_s, inj_s ? &*inj_s : nullptr, stream);
                detail::hc_down_hn_fp8_gates(hn_s, down, streams, rank, mix_s, stream);
                detail::hc_up_collapse_hn_fp8(mix_s, up, hn_s, streams, x_s, stream);
                t0 += n;
            }
            return;
        }
        Tensor eff_inv_rms = workspace.alloc(DType::FP32, {streams, T});
        run_inject(y, pending_inject, residual, *residual_fp8_scale, eff_inv_rms);
        hyper_connection_mix_with_inv_rms(residual, norm_weight, eff_inv_rms, down, up, streams, rank, x, inject,
                                          workspace, stream);
        return;
    }
    if (detail::hc_mix_fused_supported(down, up, hidden, streams, rank, T)) {
        const DeviceSpan partials = workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
        detail::hc_inject_mix_fused(y, pending_inject, residual, norm_weight, down, up, streams, rank, eps, x, inject,
                                    partials.data, stream);
        return;
    }
    if (aligned_16(y.data) && aligned_16(residual.data) &&
        hyper_connection_mix_inv_rms_supported(down, up, norm_weight, hidden, streams, rank, T)) {
        Tensor inv_rms = workspace.alloc(DType::FP32, {streams, T});
        const int threads = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
        const pdl::LaunchConfig cfg{dim3(streams, T), dim3(threads), 0, stream};
        const cudaError_t st =
            (threads == kVec8Threads)
                ? pdl::launch_with(pdl::Dependency::Serialized, cfg, inject_inv_rms_vec8_kernel<kVec8Threads>,
                                   static_cast<const bf16*>(y.data), static_cast<const float*>(pending_inject.data),
                                   static_cast<bf16*>(residual.data), hidden, streams, residual.ne[0], eps,
                                   static_cast<float*>(inv_rms.data))
                : pdl::launch_with(pdl::Dependency::Serialized, cfg, inject_inv_rms_vec8_kernel<kVec8Threads2048>,
                                   static_cast<const bf16*>(y.data), static_cast<const float*>(pending_inject.data),
                                   static_cast<bf16*>(residual.data), hidden, streams, residual.ne[0], eps,
                                   static_cast<float*>(inv_rms.data));
        if (st != cudaSuccess) { check_launch("inject_inv_rms"); }
        hyper_connection_mix_with_inv_rms(residual, norm_weight, inv_rms, down, up, streams, rank, x, inject,
                                          workspace, stream);
        return;
    }
    Tensor normalized = workspace.alloc(DType::BF16, {residual.ne[0], T});
    hyper_connection_inject_norm(y, pending_inject, residual, norm_weight, streams, eps, normalized, stream);
    detail::hc_mix_from_normalized(normalized, down, up, policy, streams, rank, T, hidden, x, inject, workspace,
                                   stream, routes);
}

void hyper_connection_mix_split(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                const Weight& inject_rows, const Weight& up, LinearPolicy policy,
                                LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, float eps,
                                Tensor& x, Tensor& inject, WorkspaceArena& workspace, cudaStream_t stream) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) && streams > 0 &&
                rank > 0,
            "split mix requires contiguous BF16 tensors and a BF16 or FP32 norm weight");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && norm_weight.ne[0] == residual.ne[0] &&
                down.k == residual.ne[0] && inject_rows.k == residual.ne[0] && up.n == residual.ne[0] &&
                up.k == rank && down.n == rank && inject_rows.n == streams,
            "split mix shapes disagree");
    require(contiguous_2d(inject, DType::FP32) && inject.ne[0] == streams && inject.ne[1] == T,
            "split mix inject output must be FP32 [S, T]");
    require(eps > 0, "split mix epsilon must be positive");
    auto scope = workspace.scope();
    Tensor normalized = workspace.alloc(DType::BF16, {residual.ne[0], T});
    hyper_connection_norm(residual, norm_weight, streams, eps, normalized, stream);
    Tensor z_mix    = workspace.alloc(DType::BF16, {rank, T});
    Tensor z_inject = workspace.alloc(DType::BF16, {streams, T});
    linear(normalized, down, z_mix, policy, workspace, stream);
    linear(normalized, inject_rows, z_inject, inject_policy, workspace, stream);
    Tensor m = workspace.alloc(DType::BF16, {rank, T});
    hyper_connection_gates_split(z_mix, z_inject, rank, streams, m, inject, stream);
    compose_up(m, up, normalized, policy, streams, x, workspace, stream);
}

std::size_t hyper_connection_mix_workspace_capacity_bytes(const Weight& down, const Weight& up, LinearPolicy policy,
                                                          std::int32_t streams, std::int32_t rank,
                                                          std::int32_t max_tokens) {
    require(max_tokens > 0 && streams > 0 && rank > 0, "mix workspace needs positive T, streams and rank");
    std::size_t bytes = composed_bytes(down, up, policy, streams, rank, max_tokens);
    for (std::int32_t T = 1; T <= std::min(max_tokens, detail::kHcMixFusedMaxColumns); ++T) {
        bytes = std::max(bytes, detail::hc_mix_fused_workspace_bytes(down.n, streams, T) + 256);
    }
    return bytes;
}

std::size_t hyper_connection_mix_split_workspace_capacity_bytes(const Weight& down, const Weight& inject_rows,
                                                                const Weight& up, LinearPolicy policy,
                                                                LinearPolicy inject_policy, std::int32_t streams,
                                                                std::int32_t rank, std::int32_t max_tokens) {
    require(max_tokens > 0 && streams > 0 && rank > 0, "split mix workspace needs positive T, streams and rank");
    // hyper_connection_mix's over down alone (a call without injects runs it), then the injection rows' z and their
    // linear's scratch.
    const auto T = static_cast<std::size_t>(max_tokens);
    return hyper_connection_mix_workspace_capacity_bytes(down, up, policy, streams, rank, max_tokens) +
           align256(static_cast<std::size_t>(streams) * T * 2) +
           linear_workspace_capacity_bytes(inject_rows.qtype, inject_rows.n, inject_rows.k, inject_policy, 1,
                                           max_tokens);
}

void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(y, DType::BF16) && contiguous_2d(inject, DType::FP32) &&
                contiguous_2d(residual, DType::BF16),
            "inject requires contiguous tensors");
    const int hidden = y.ne[0], columns = y.ne[1], streams = inject.ne[0];
    require(inject.ne[1] == columns && residual.ne[0] == streams * hidden && residual.ne[1] == columns &&
                columns > 0,
            "inject shapes disagree");
    if (hidden % 8 == 0 && aligned_16(y.data) && aligned_16(residual.data)) {
        const int vec_elems = hidden / 8;
        const int threads   = (vec_elems <= 320 && vec_elems % 32 == 0) ? vec_elems : kThreads;
        if (pdl::launch_consumer({dim3((vec_elems + threads - 1) / threads, columns), dim3(threads), 0, stream},
                                 inject_vec8_kernel, static_cast<const bf16*>(y.data),
                                 static_cast<const float*>(inject.data), hidden, streams, columns,
                                 static_cast<bf16*>(residual.data)) != cudaSuccess) {
            check_launch("inject");
        }
        return;
    }
    if (pdl::launch_consumer({dim3((hidden + kThreads - 1) / kThreads, columns), dim3(kThreads), 0, stream},
                             inject_kernel, static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                             hidden, streams, columns, static_cast<bf16*>(residual.data)) != cudaSuccess) {
        check_launch("inject");
    }
}

void hyper_connection_expand(const Tensor& x, std::int32_t streams, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(x, DType::BF16) && contiguous_2d(residual, DType::BF16) && streams > 0,
            "expand requires contiguous BF16 tensors");
    const int hidden = x.ne[0], columns = x.ne[1];
    require(residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0,
            "expand shapes disagree");
    if (hidden % 8 == 0 && aligned_16(x.data) && aligned_16(residual.data)) {
        const int vec_elems = hidden / 8;
        const int threads   = (vec_elems <= 320 && vec_elems % 32 == 0) ? vec_elems : kThreads;
        expand_vec8_kernel<<<dim3((vec_elems + threads - 1) / threads, columns), threads, 0, stream>>>(
            static_cast<const bf16*>(x.data), hidden, streams, columns, static_cast<bf16*>(residual.data));
        check_launch("expand");
        return;
    }
    expand_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(x.data), hidden, streams, columns, static_cast<bf16*>(residual.data));
    check_launch("expand");
}

void hyper_connection_stream_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                                  cudaStream_t stream) {
    require(contiguous_2d(residual, DType::BF16) && streams > 0 && out.data != nullptr &&
                out.dtype == DType::BF16 && out.ne[2] == 1 && out.ne[3] == 1 && out.nb[0] == 2 &&
                out.nb[1] % 2 == 0 && out.nb[1] >= 2LL * out.ne[0],
            "stream mean requires a contiguous BF16 residual and BF16 output columns");
    const int hidden        = out.ne[0], columns = out.ne[1];
    const std::int64_t pitch = out.nb[1] / 2;
    require(residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0,
            "stream mean shapes disagree");
    if (hidden % 8 == 0 && pitch % 8 == 0 && aligned_16(residual.data) && aligned_16(out.data)) {
        const int vec_elems = hidden / 8;
        const int threads   = (vec_elems <= 320 && vec_elems % 32 == 0) ? vec_elems : kThreads;
        stream_mean_vec8_kernel<<<dim3((vec_elems + threads - 1) / threads, columns), threads, 0, stream>>>(
            static_cast<const bf16*>(residual.data), hidden, streams, columns, pitch,
            static_cast<bf16*>(out.data));
        check_launch("stream mean");
        return;
    }
    stream_mean_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(residual.data), hidden, streams, columns, pitch,
        static_cast<bf16*>(out.data));
    check_launch("stream mean");
}

void hyper_connection_quantize_fp8(const Tensor& residual_bf16, Tensor& h_fp8, Tensor& h_scale,
                                   Tensor& eff_inv_rms, std::int32_t streams, float eps,
                                   cudaStream_t stream) {
    require(contiguous_2d(residual_bf16, DType::BF16) && contiguous_2d(h_fp8, DType::U8) &&
                contiguous_2d(h_scale, DType::FP32) && contiguous_2d(eff_inv_rms, DType::FP32) &&
                streams > 0 && eps > 0.0F,
            "quantize_fp8 requires contiguous BF16/U8/FP32 tensors");
    const std::int32_t T = residual_bf16.ne[1], W = residual_bf16.ne[0], hidden = W / streams;
    require(T > 0 && W == streams * hidden && h_fp8.ne[0] == W && h_fp8.ne[1] == T &&
                h_scale.ne[0] == streams && h_scale.ne[1] == T &&
                eff_inv_rms.ne[0] == streams && eff_inv_rms.ne[1] == T &&
                (hidden == kVec8Threads * 8 || hidden == kVec8Threads2048 * 8),
            "quantize_fp8 shapes disagree");
    const int threads = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
    if (threads == kVec8Threads) {
        quantize_fp8_vec8_kernel<kVec8Threads><<<dim3(streams, T), threads, 0, stream>>>(
            static_cast<const bf16*>(residual_bf16.data), static_cast<std::uint8_t*>(h_fp8.data),
            static_cast<float*>(h_scale.data), static_cast<float*>(eff_inv_rms.data), hidden, streams, W, eps);
    } else {
        quantize_fp8_vec8_kernel<kVec8Threads2048><<<dim3(streams, T), threads, 0, stream>>>(
            static_cast<const bf16*>(residual_bf16.data), static_cast<std::uint8_t*>(h_fp8.data),
            static_cast<float*>(h_scale.data), static_cast<float*>(eff_inv_rms.data), hidden, streams, W, eps);
    }
    check_launch("quantize_fp8");
}

void hyper_connection_dequantize_fp8(const Tensor& h_fp8, const Tensor& h_scale, Tensor& residual_bf16,
                                     std::int32_t streams, cudaStream_t stream) {
    require(contiguous_2d(h_fp8, DType::U8) && contiguous_2d(h_scale, DType::FP32) &&
                contiguous_2d(residual_bf16, DType::BF16) && streams > 0,
            "dequantize_fp8 requires contiguous U8/FP32/BF16 tensors");
    const std::int32_t T = h_fp8.ne[1], W = h_fp8.ne[0], hidden = W / streams;
    require(T > 0 && W == streams * hidden && residual_bf16.ne[0] == W && residual_bf16.ne[1] == T &&
                h_scale.ne[0] == streams && h_scale.ne[1] == T &&
                (hidden == kVec8Threads * 8 || hidden == kVec8Threads2048 * 8),
            "dequantize_fp8 shapes disagree");
    const int threads = (hidden == kVec8Threads * 8) ? kVec8Threads : kVec8Threads2048;
    if (threads == kVec8Threads) {
        dequantize_fp8_vec8_kernel<kVec8Threads><<<dim3(streams, T), threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(h_fp8.data), static_cast<const float*>(h_scale.data),
            static_cast<bf16*>(residual_bf16.data), hidden, streams, W);
    } else {
        dequantize_fp8_vec8_kernel<kVec8Threads2048><<<dim3(streams, T), threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(h_fp8.data), static_cast<const float*>(h_scale.data),
            static_cast<bf16*>(residual_bf16.data), hidden, streams, W);
    }
    check_launch("dequantize_fp8");
}

HcPrepackedFp8Bytes hyper_connection_prepack_fp8_bytes(const Weight& down, const Weight& up,
                                                       std::int32_t hidden, std::int32_t streams,
                                                       std::int32_t rank) noexcept {
    if (streams != 4 || rank != 256 || (hidden != 2048 && hidden != 2560) || (hidden % 32) != 0) {
        return {};
    }
    if (down.qtype != QType::Q8_G32_FP16 || down.layout != QuantLayout::RowSplit ||
        down.qdata == nullptr || down.scales == nullptr ||
        down.n < 256 || down.n > 260 || down.k != streams * hidden || down.padded_shape[1] != down.k) {
        return {};
    }
    if (up.qtype != QType::Q8_G32_FP16 || up.layout != QuantLayout::RowSplit ||
        up.qdata == nullptr || up.scales == nullptr ||
        up.n != streams * hidden || up.k != rank || up.padded_shape[1] != up.k) {
        return {};
    }
    const std::int32_t padded_down_rows = down.n <= 256 ? 256 : 264;
    return {
        .down = static_cast<std::size_t>(padded_down_rows) * down.k,
        .up   = static_cast<std::size_t>(up.n) * up.k,
    };
}

void hyper_connection_prepack_fp8(const Weight& down, const Weight& up, std::int32_t hidden,
                                  std::int32_t streams, std::int32_t rank, std::uint8_t* down_fp8,
                                  std::uint8_t* up_fp8, cudaStream_t stream) {
    const HcPrepackedFp8Bytes bytes = hyper_connection_prepack_fp8_bytes(down, up, hidden, streams, rank);
    require(bytes.down > 0 && bytes.up > 0 && down_fp8 != nullptr && up_fp8 != nullptr,
            "prepack_fp8 requires supported Q8_G32_FP16 HC weights");
    const int padded_down_rows = down.n <= 256 ? 256 : 264;
    const int down_kg          = down.padded_shape[1] / 32;
    const int down_k8          = down.k / 8;
    const int down_threads     = 256;
    const dim3 down_grid(static_cast<unsigned>((down_k8 + down_threads - 1) / down_threads),
                         static_cast<unsigned>(padded_down_rows));
    prepack_down_q8_to_fp8_kernel<<<down_grid, down_threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(down.qdata), static_cast<const std::uint16_t*>(down.scales),
        down.n, down.k, down_kg, down_fp8);
    check_launch("prepack_down_fp8");

    const int panels = hidden / 32;
    const int up_kg  = up.padded_shape[1] / 32;
    prepack_up_q8_to_fp8_kernel<<<static_cast<unsigned>(panels), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(up.qdata), static_cast<const std::uint16_t*>(up.scales),
        hidden, up.k, up_kg, up_fp8);
    check_launch("prepack_up_fp8");
}

} // namespace infernix::ops
