#pragma once

// infernix::ops - Native V=64, K=128 Gated DeltaProduct (GDP) kernels.

#include "infernix/ops/speculative_tree.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

namespace gdp_scan_detail {

constexpr int kKeyDim    = 128;
constexpr int kScanWarps = 8;
constexpr float kL2Eps   = 1.0e-6F;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float softplusf(float x) {
    return x > 20.0F ? x : log1pf(expf(x));
}

__device__ __forceinline__ __half float_to_half_sat(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.0F), 65504.0F));
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* ptr);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_state4<__half>(const __half* ptr) {
    const uint2 raw   = *reinterpret_cast<const uint2*>(ptr);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    const float2 lo   = __half22float2(h2[0]);
    const float2 hi   = __half22float2(h2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <>
__device__ __forceinline__ float4 load_state4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    const uint2 raw          = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 lo          = __bfloat1622float2(b2[0]);
    const float2 hi          = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* ptr, float4 v);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_state4<__half>(__half* ptr, float4 v) {
    __half2 h2[2];
    h2[0] = __halves2half2(float_to_half_sat(v.x), float_to_half_sat(v.y));
    h2[1] = __halves2half2(float_to_half_sat(v.z), float_to_half_sat(v.w));
    *reinterpret_cast<uint2*>(ptr) = *reinterpret_cast<const uint2*>(h2);
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(__nv_bfloat16* ptr, float4 v) {
    __nv_bfloat162 b2[2];
    b2[0] = __floats2bfloat162_rn(v.x, v.y);
    b2[1] = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(ptr) = *reinterpret_cast<const uint2*>(b2);
}

} // namespace gdp_scan_detail

template <typename StateT>
__global__ void __launch_bounds__(256)
    gdp_state_widen_to_fp32_kernel(const StateT* __restrict__ src, float* __restrict__ dst,
                                   std::int64_t n4) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    *reinterpret_cast<float4*>(dst + i * 4) = gdp_scan_detail::load_state4(src + i * 4);
}

template <typename StateT>
__global__ void __launch_bounds__(256)
    gdp_state_narrow_from_fp32_kernel(const float* __restrict__ src, StateT* __restrict__ dst,
                                      std::int64_t n4) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    gdp_scan_detail::store_state4(dst + i * 4, *reinterpret_cast<const float4*>(src + i * 4));
}

// One block per token (256 threads = 8 warps):
//   - Warps cooperatively L2-normalize all q ([heads]) and k ([heads * H]) 128-wide vectors
//     from BF16 -> FP32.
//   - Threads compute decay = exp(max(lb, -exp(a_log) * softplus(a + dt_bias))) and beta = sigmoid(b).
__global__ void __launch_bounds__(256)
    gdp_prepare_native_kernel(const __nv_bfloat16* __restrict__ qc,
                              const __nv_bfloat16* __restrict__ kc,
                              const __nv_bfloat16* __restrict__ a,
                              const __nv_bfloat16* __restrict__ beta_logits,
                              const __nv_bfloat16* __restrict__ a_log,
                              const __nv_bfloat16* __restrict__ dt_bias,
                              float* __restrict__ q_norm, float* __restrict__ k_norm,
                              float* __restrict__ decay, float* __restrict__ beta,
                              std::int32_t heads, std::int32_t h_steps, float lower_bound,
                              bool has_lower_bound) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    const std::int32_t n_qk = heads * (1 + h_steps);

    for (std::int32_t vec = warp; vec < n_qk; vec += 8) {
        const bool is_q = vec < heads;
        const std::int32_t local_v = is_q ? vec : (vec - heads);
        const std::int64_t q_base =
            (static_cast<std::int64_t>(t) * heads + local_v) * gdp_scan_detail::kKeyDim;
        const std::int64_t k_base =
            (static_cast<std::int64_t>(t) * heads * h_steps + local_v) * gdp_scan_detail::kKeyDim;
        const __nv_bfloat16* src = is_q ? (qc + q_base) : (kc + k_base);
        float* dst               = is_q ? (q_norm + q_base) : (k_norm + k_base);

        const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 p0 = __bfloat1622float2(pairs[0]);
        const float2 p1 = __bfloat1622float2(pairs[1]);
        const float ss  = gdp_scan_detail::warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y);
        const float inv = rsqrtf(ss + gdp_scan_detail::kL2Eps);
        *reinterpret_cast<float4*>(dst + lane * 4) =
            make_float4(p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv);
    }

    for (std::int32_t i = tid; i < heads; i += 256) {
        const float x  = __bfloat162float(a[static_cast<std::int64_t>(t) * heads + i]) +
                         __bfloat162float(dt_bias[i]);
        const float sp = gdp_scan_detail::softplusf(x);
        float g        = -expf(__bfloat162float(a_log[i])) * sp;
        if (has_lower_bound && g < lower_bound) { g = lower_bound; }
        decay[static_cast<std::int64_t>(t) * heads + i] = expf(g);
    }
    const std::int32_t n_beta = heads * h_steps;
    for (std::int32_t i = tid; i < n_beta; i += 256) {
        const float x = __bfloat162float(beta_logits[static_cast<std::int64_t>(t) * n_beta + i]);
        beta[static_cast<std::int64_t>(t) * n_beta + i] = 1.0F / (1.0F + expf(-x));
    }
}

// One warp owns one (head, v_row) row of the state S[K=128, V, heads] (4 elements per lane).
// Widens StateT (float / __half / __nv_bfloat16) to FP32 registers, executes all `tokens` steps
// with `kH` Householder reflections in FP32, and stores once to StateT.
template <int kH, typename StateT = float>
__device__ __forceinline__ void gdp_scan_warp(const float* __restrict__ q_norm,
                                              const float* __restrict__ k_norm,
                                              const __nv_bfloat16* __restrict__ v,
                                              const float* __restrict__ decay,
                                              const float* __restrict__ beta,
                                              const StateT* __restrict__ ssm_in,
                                              StateT* __restrict__ ssm_out,
                                              __nv_bfloat16* __restrict__ out,
                                              std::int32_t heads, std::int32_t v_dim,
                                              std::int32_t tokens, float q_scale) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * gdp_scan_detail::kScanWarps + warp;
    if (row >= heads * v_dim) return;
    const std::int32_t h     = row / v_dim;
    const std::int32_t v_row = row % v_dim;

    const std::int64_t s_off = static_cast<std::int64_t>(row) * gdp_scan_detail::kKeyDim + lane * 4;
    const float4 sv = gdp_scan_detail::load_state4(ssm_in + s_off);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float d = decay[static_cast<std::int64_t>(t) * heads + h];
        s0 *= d;
        s1 *= d;
        s2 *= d;
        s3 *= d;

#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const std::int64_t hv = static_cast<std::int64_t>(t) * kh_stride + h * kH + j;
            const float4 kv = *reinterpret_cast<const float4*>(
                k_norm + hv * gdp_scan_detail::kKeyDim + lane * 4);
            const float bt = beta[hv];
            const float vt = __bfloat162float(v[hv * v_dim + v_row]);
            float dot = fmaf(s0, kv.x, fmaf(s1, kv.y, fmaf(s2, kv.z, s3 * kv.w)));
            dot = gdp_scan_detail::warp_sum(dot);
            const float delta = bt * (vt - dot);
            s0 = fmaf(delta, kv.x, s0);
            s1 = fmaf(delta, kv.y, s1);
            s2 = fmaf(delta, kv.z, s2);
            s3 = fmaf(delta, kv.w, s3);
        }

        if (out != nullptr) {
            const std::int64_t qh = static_cast<std::int64_t>(t) * heads + h;
            const float4 qv = *reinterpret_cast<const float4*>(
                q_norm + qh * gdp_scan_detail::kKeyDim + lane * 4);
            float od = fmaf(s0, qv.x, fmaf(s1, qv.y, fmaf(s2, qv.z, s3 * qv.w)));
            od = gdp_scan_detail::warp_sum(od);
            if (lane == 0) {
                out[qh * v_dim + v_row] = __float2bfloat16_rn(od * q_scale);
            }
        }
    }

    if (ssm_out != nullptr) {
        gdp_scan_detail::store_state4(ssm_out + s_off, make_float4(s0, s1, s2, s3));
    }
}

template <int kH, typename StateT = float>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_scan_native_kernel(const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                           const __nv_bfloat16* __restrict__ v, const float* __restrict__ decay,
                           const float* __restrict__ beta, const StateT* __restrict__ ssm_in,
                           StateT* __restrict__ ssm_out, __nv_bfloat16* __restrict__ out,
                           std::int32_t heads, std::int32_t v_dim, std::int32_t tokens,
                           float q_scale) {
    gdp_scan_warp<kH, StateT>(q_norm, k_norm, v, decay, beta, ssm_in, ssm_out, out, heads, v_dim,
                              tokens, q_scale);
}

// Replay `kept` tokens across all GDP layers (`blockIdx.y`) in ONE launch (no output writes).
template <int kH, typename StateT = float>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_commit_multilayer_kernel(const float* __restrict__ k_norm_rec,
                                 const __nv_bfloat16* __restrict__ v_rec,
                                 const float* __restrict__ decay_rec,
                                 const float* __restrict__ beta_rec,
                                 const std::uint64_t* __restrict__ ssm_ptrs,
                                 std::int32_t heads, std::int32_t v_dim, std::int32_t kept,
                                 std::int32_t window_stride) {
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    StateT* ssm = reinterpret_cast<StateT*>(ssm_ptrs[layer]);
    const std::int64_t layer_t = static_cast<std::int64_t>(layer) * window_stride;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    gdp_scan_warp<kH, StateT>(nullptr,
                              k_norm_rec + layer_t * kh_stride * gdp_scan_detail::kKeyDim,
                              v_rec + layer_t * kh_stride * v_dim,
                              decay_rec + layer_t * heads,
                              beta_rec + layer_t * kh_stride,
                              ssm, ssm, nullptr, heads, v_dim, kept, 0.0F);
}

// Update the (taps - 1)-column conv state across `layers` GDP layers in one launch.
// `in_rec` holds pre-conv BF16 [width, window_stride, layers].
__global__ void __launch_bounds__(256)
    gdp_conv_commit_multilayer_kernel(const __nv_bfloat16* __restrict__ in_rec,
                                      const std::uint64_t* __restrict__ state_ptrs,
                                      std::int32_t width, std::int32_t taps, std::int32_t kept,
                                      std::int32_t window_stride) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= width) return;
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(state_ptrs[layer]);
    const __nv_bfloat16* src =
        in_rec + static_cast<std::int64_t>(layer) * window_stride * width;
    const std::int32_t n = taps - 1;
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t t = kept - n + i;
        st[static_cast<std::int64_t>(i) * width + c] =
            t >= 0 ? src[static_cast<std::int64_t>(t) * width + c]
                   : st[static_cast<std::int64_t>(n + t) * width + c];
    }
}

// Batched multi-lane (`blockIdx.z = b`) form of gdp_commit_multilayer_kernel.
template <int kH, typename StateT = float>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_commit_multilayer_batch_kernel(GdpSsmCommitBatchDesc desc, std::int32_t heads,
                                       std::int32_t v_dim, std::int32_t window_stride) {
    const std::int32_t b    = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t kept = desc.kept[b];
    if (kept <= 0) return;
    const std::int32_t layer     = static_cast<std::int32_t>(blockIdx.y);
    StateT* ssm                  = reinterpret_cast<StateT*>(desc.ssm_ptrs[b][layer]);
    const std::int64_t layer_t   = static_cast<std::int64_t>(layer) * window_stride;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    const auto* k_norm_rec       = static_cast<const float*>(desc.k_norm_rec[b]);
    const auto* v_rec            = static_cast<const __nv_bfloat16*>(desc.v_rec[b]);
    const auto* decay_rec        = static_cast<const float*>(desc.decay_rec[b]);
    const auto* beta_rec         = static_cast<const float*>(desc.beta_rec[b]);
    gdp_scan_warp<kH, StateT>(nullptr,
                              k_norm_rec + layer_t * kh_stride * gdp_scan_detail::kKeyDim,
                              v_rec + layer_t * kh_stride * v_dim,
                              decay_rec + layer_t * heads,
                              beta_rec + layer_t * kh_stride,
                              ssm, ssm, nullptr, heads, v_dim, kept, 0.0F);
}

// Batched multi-lane (`blockIdx.z = b`) form of gdp_conv_commit_multilayer_kernel.
__global__ void __launch_bounds__(256)
    gdp_conv_commit_multilayer_batch_kernel(GdpConvCommitBatchDesc desc, std::int32_t width,
                                            std::int32_t taps, std::int32_t window_stride) {
    const std::int32_t b    = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t kept = desc.kept[b];
    if (kept <= 0) return;
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= width) return;
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    __nv_bfloat16* st        = reinterpret_cast<__nv_bfloat16*>(desc.state_ptrs[b][layer]);
    const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(desc.in_rec[b]) +
                               static_cast<std::int64_t>(layer) * window_stride * width;
    const std::int32_t n = taps - 1;
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t t = kept - n + i;
        st[static_cast<std::int64_t>(i) * width + c] =
            t >= 0 ? src[static_cast<std::int64_t>(t) * width + c]
                   : st[static_cast<std::int64_t>(n + t) * width + c];
    }
}

// Commit 3-tap conv state along an accepted tree path `path[0 .. kept-1]` across `layers` layers.
__global__ void __launch_bounds__(256)
    gdp_conv_commit_multilayer_path_kernel(const __nv_bfloat16* __restrict__ in_rec,
                                           const std::uint64_t* __restrict__ state_ptrs,
                                           const std::int32_t* __restrict__ path,
                                           std::int32_t width, std::int32_t taps, std::int32_t kept,
                                           std::int32_t window_stride) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= width) return;
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    __nv_bfloat16* st        = reinterpret_cast<__nv_bfloat16*>(state_ptrs[layer]);
    const __nv_bfloat16* src = in_rec + static_cast<std::int64_t>(layer) * window_stride * width;
    const std::int32_t n     = taps - 1;
    // Fast register-staged path for NemoChonk's 4-tap conv (n == 3).
    if (n == 3) {
        const __nv_bfloat16 old0 = st[c];
        const __nv_bfloat16 old1 = st[static_cast<std::int64_t>(width) + c];
        const __nv_bfloat16 old2 = st[static_cast<std::int64_t>(2) * width + c];
        __nv_bfloat16 out_s[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const std::int32_t step = kept - 3 + i;
            if (step >= 0) {
                const std::int32_t col = path[step];
                out_s[i]               = src[static_cast<std::int64_t>(col) * width + c];
            } else {
                const int oi = 3 + step;
                out_s[i]     = (oi == 0) ? old0 : ((oi == 1) ? old1 : old2);
            }
        }
        st[c]                                   = out_s[0];
        st[static_cast<std::int64_t>(width) + c]     = out_s[1];
        st[static_cast<std::int64_t>(2) * width + c] = out_s[2];
        return;
    }
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t step = kept - n + i;
        if (step >= 0) {
            const std::int32_t col = path[step];
            st[static_cast<std::int64_t>(i) * width + c] =
                src[static_cast<std::int64_t>(col) * width + c];
        } else {
            st[static_cast<std::int64_t>(i) * width + c] =
                st[static_cast<std::int64_t>(n + step) * width + c];
        }
    }
}

// Replay accepted tree path `path[0 .. kept-1]` across all GDP layers (`blockIdx.y`) in ONE launch.
template <int kH, typename StateT = float>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_commit_multilayer_path_kernel(const float* __restrict__ k_norm_rec,
                                      const __nv_bfloat16* __restrict__ v_rec,
                                      const float* __restrict__ decay_rec,
                                      const float* __restrict__ beta_rec,
                                      const std::uint64_t* __restrict__ ssm_ptrs,
                                      const std::int32_t* __restrict__ path, std::int32_t heads,
                                      std::int32_t v_dim, std::int32_t kept,
                                      std::int32_t window_stride) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * gdp_scan_detail::kScanWarps + warp;
    if (row >= heads * v_dim) return;
    const std::int32_t h     = row / v_dim;
    const std::int32_t v_row = row % v_dim;
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);

    StateT* ssm = reinterpret_cast<StateT*>(ssm_ptrs[layer]);
    const std::int64_t s_off = static_cast<std::int64_t>(row) * gdp_scan_detail::kKeyDim + lane * 4;
    const float4 sv          = gdp_scan_detail::load_state4(ssm + s_off);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    const std::int64_t layer_t   = static_cast<std::int64_t>(layer) * window_stride;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    const float* k_base          = k_norm_rec + layer_t * kh_stride * gdp_scan_detail::kKeyDim;
    const __nv_bfloat16* v_base  = v_rec + layer_t * kh_stride * v_dim;
    const float* d_base          = decay_rec + layer_t * heads;
    const float* b_base          = beta_rec + layer_t * kh_stride;

    for (std::int32_t step = 0; step < kept; ++step) {
        const std::int32_t t = path[step];
        if (t < 0 || t >= window_stride) break;
        const float d = d_base[static_cast<std::int64_t>(t) * heads + h];
        s0 *= d;
        s1 *= d;
        s2 *= d;
        s3 *= d;
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const std::int64_t hv = static_cast<std::int64_t>(t) * kh_stride + h * kH + j;
            const float4 kv       = *reinterpret_cast<const float4*>(
                k_base + hv * gdp_scan_detail::kKeyDim + lane * 4);
            const float bt    = b_base[hv];
            const float vt    = __bfloat162float(v_base[hv * v_dim + v_row]);
            float dot         = fmaf(s0, kv.x, fmaf(s1, kv.y, fmaf(s2, kv.z, s3 * kv.w)));
            dot               = gdp_scan_detail::warp_sum(dot);
            const float delta = bt * (vt - dot);
            s0                = fmaf(delta, kv.x, s0);
            s1                = fmaf(delta, kv.y, s1);
            s2                = fmaf(delta, kv.z, s2);
            s3                = fmaf(delta, kv.w, s3);
        }
    }
    gdp_scan_detail::store_state4(ssm + s_off, make_float4(s0, s1, s2, s3));
}

// SMEM-chunked 2-v_row/warp GDP prefill scan for V_dim % 16 == 0.
// Stages C=8 tokens of q_norm/k_norm/v/decay/beta in SMEM (~17 KiB), cutting global q/k reads
// by 16x vs gdp_scan_native_kernel while keeping exact FP32 recurrence state.
template <int kH, typename StateT = float>
__global__ void __launch_bounds__(256)
    gdp_scan_prefill_chunked_kernel(const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    const __nv_bfloat16* __restrict__ v,
                                    const float* __restrict__ decay,
                                    const float* __restrict__ beta,
                                    const StateT* __restrict__ ssm_in,
                                    StateT* __restrict__ ssm_out,
                                    __nv_bfloat16* __restrict__ out,
                                    std::int32_t heads, std::int32_t v_dim,
                                    std::int32_t tokens, float q_scale) {
    constexpr int kChunk = 16;
    constexpr int kK     = gdp_scan_detail::kKeyDim; // 128
    constexpr int kVTile = 16;                       // 8 warps * 2 v_rows/warp

    const std::int32_t v_tiles = v_dim / kVTile;
    const std::int32_t head    = static_cast<std::int32_t>(blockIdx.x) / v_tiles;
    const std::int32_t v_tile  = static_cast<std::int32_t>(blockIdx.x) % v_tiles;
    if (head >= heads) return;

    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp  = tid >> 5;
    const std::int32_t lane  = tid & 31;
    const std::int32_t v0    = v_tile * kVTile + warp * 2;
    const std::int32_t v1    = v0 + 1;
    const std::int32_t k_off = lane * 4;

    __shared__ float s_q[kChunk][kK];
    __shared__ float s_k[kChunk][kH][kK];
    __shared__ __nv_bfloat16 s_v[kChunk][kH][kVTile];
    __shared__ float s_decay[kChunk];
    __shared__ float s_beta[kChunk][kH];

    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    const std::int64_t s_off0    = (static_cast<std::int64_t>(head) * v_dim + v0) * kK + k_off;
    const std::int64_t s_off1    = (static_cast<std::int64_t>(head) * v_dim + v1) * kK + k_off;
    float4 sv0 = gdp_scan_detail::load_state4(ssm_in + s_off0);
    float4 sv1 = gdp_scan_detail::load_state4(ssm_in + s_off1);

    for (std::int32_t t0 = 0; t0 < tokens; t0 += kChunk) {
        const std::int32_t c_len = min(kChunk, tokens - t0);
        // Load q_norm [c_len, 128] (c_len * 32 float4).
        for (std::int32_t u = tid; u < c_len * 32; u += 256) {
            const std::int32_t dt = u >> 5;
            const std::int32_t kk = (u & 31) << 2;
            const std::int64_t qh = static_cast<std::int64_t>(t0 + dt) * heads + head;
            *reinterpret_cast<float4*>(&s_q[dt][kk]) =
                *reinterpret_cast<const float4*>(q_norm + qh * kK + kk);
        }
        // Load k_norm [c_len, kH, 128].
        for (std::int32_t u = tid; u < c_len * kH * 32; u += 256) {
            const std::int32_t dt  = u / (kH * 32);
            const std::int32_t rem = u % (kH * 32);
            const std::int32_t hh  = rem >> 5;
            const std::int32_t kk  = (rem & 31) << 2;
            const std::int64_t kh  = (static_cast<std::int64_t>(t0 + dt) * heads + head) * kH + hh;
            *reinterpret_cast<float4*>(&s_k[dt][hh][kk]) =
                *reinterpret_cast<const float4*>(k_norm + kh * kK + kk);
        }
        // Load v [c_len, kH, 16].
        for (std::int32_t u = tid; u < c_len * kH * kVTile; u += 256) {
            const std::int32_t dt  = u / (kH * kVTile);
            const std::int32_t rem = u % (kH * kVTile);
            const std::int32_t hh  = rem >> 4;
            const std::int32_t vi  = rem & 15;
            const std::int64_t kh  = (static_cast<std::int64_t>(t0 + dt) * heads + head) * kH + hh;
            s_v[dt][hh][vi]        = v[kh * v_dim + v_tile * kVTile + vi];
        }
        if (tid < c_len) {
            s_decay[tid] = decay[static_cast<std::int64_t>(t0 + tid) * heads + head];
        }
        for (std::int32_t u = tid; u < c_len * kH; u += 256) {
            const std::int32_t dt = u / kH;
            const std::int32_t hh = u % kH;
            s_beta[dt][hh] = beta[static_cast<std::int64_t>(t0 + dt) * kh_stride + head * kH + hh];
        }
        __syncthreads();

        for (std::int32_t dt = 0; dt < c_len; ++dt) {
            const float d  = s_decay[dt];
            const float4 q = *reinterpret_cast<const float4*>(&s_q[dt][k_off]);
            sv0.x *= d; sv0.y *= d; sv0.z *= d; sv0.w *= d;
            sv1.x *= d; sv1.y *= d; sv1.z *= d; sv1.w *= d;
#pragma unroll
            for (int hh = 0; hh < kH; ++hh) {
                const float bt  = s_beta[dt][hh];
                const float4 kv = *reinterpret_cast<const float4*>(&s_k[dt][hh][k_off]);
                const float v0f = __bfloat162float(s_v[dt][hh][warp * 2]);
                const float v1f = __bfloat162float(s_v[dt][hh][warp * 2 + 1]);
                float dot0 = sv0.x * kv.x + sv0.y * kv.y + sv0.z * kv.z + sv0.w * kv.w;
                float dot1 = sv1.x * kv.x + sv1.y * kv.y + sv1.z * kv.z + sv1.w * kv.w;
                dot0 = gdp_scan_detail::warp_sum(dot0);
                dot1 = gdp_scan_detail::warp_sum(dot1);
                const float del0 = (v0f - dot0) * bt;
                const float del1 = (v1f - dot1) * bt;
                sv0.x = fmaf(kv.x, del0, sv0.x);
                sv0.y = fmaf(kv.y, del0, sv0.y);
                sv0.z = fmaf(kv.z, del0, sv0.z);
                sv0.w = fmaf(kv.w, del0, sv0.w);
                sv1.x = fmaf(kv.x, del1, sv1.x);
                sv1.y = fmaf(kv.y, del1, sv1.y);
                sv1.z = fmaf(kv.z, del1, sv1.z);
                sv1.w = fmaf(kv.w, del1, sv1.w);
            }
            if (out != nullptr) {
                float od0 = sv0.x * q.x + sv0.y * q.y + sv0.z * q.z + sv0.w * q.w;
                float od1 = sv1.x * q.x + sv1.y * q.y + sv1.z * q.z + sv1.w * q.w;
                od0 = gdp_scan_detail::warp_sum(od0);
                od1 = gdp_scan_detail::warp_sum(od1);
                if (lane == 0) {
                    const std::int64_t qh = static_cast<std::int64_t>(t0 + dt) * heads + head;
                    out[qh * v_dim + v0] = __float2bfloat16_rn(od0 * q_scale);
                    out[qh * v_dim + v1] = __float2bfloat16_rn(od1 * q_scale);
                }
            }
        }
        __syncthreads();
    }

    gdp_scan_detail::store_state4(ssm_out + s_off0, sv0);
    gdp_scan_detail::store_state4(ssm_out + s_off1, sv1);
}

// ============================================================================
// Batched multi-lane GDP scan & 4-tap depthwise causal conv1d + SiLU.
// ============================================================================
template <int kH, typename StateT = float>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_scan_batched_lanes_kernel(const float* __restrict__ q_norm,
                                  const float* __restrict__ k_norm,
                                  const __nv_bfloat16* __restrict__ v,
                                  const float* __restrict__ decay,
                                  const float* __restrict__ beta,
                                  const std::uint64_t* __restrict__ ssm_in_ptrs,
                                  const std::uint64_t* __restrict__ ssm_out_ptrs,
                                  __nv_bfloat16* __restrict__ out,
                                  std::int32_t heads, std::int32_t v_dim,
                                  std::int32_t tokens_per_lane, float q_scale) {
    const std::int32_t lane_idx  = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t t_base    = static_cast<std::int64_t>(lane_idx) * tokens_per_lane;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    const StateT* ssm_in         = reinterpret_cast<const StateT*>(ssm_in_ptrs[lane_idx]);
    StateT* ssm_out =
        ssm_out_ptrs != nullptr ? reinterpret_cast<StateT*>(ssm_out_ptrs[lane_idx]) : nullptr;
    gdp_scan_warp<kH, StateT>(q_norm + t_base * heads * gdp_scan_detail::kKeyDim,
                              k_norm + t_base * kh_stride * gdp_scan_detail::kKeyDim,
                              v + t_base * kh_stride * v_dim,
                              decay + t_base * heads,
                              beta + t_base * kh_stride,
                              ssm_in, ssm_out,
                              out != nullptr ? (out + t_base * heads * v_dim) : nullptr,
                              heads, v_dim, tokens_per_lane, q_scale);
}

// Tree-structured batched multi-lane GDP scan (`tokens_per_lane <= 16`, 4 warps/CTA = 128 threads).
// Assigns compact SMEM checkpoint slots ONLY to nodes whose state will be reloaded later by a
// non-contiguous child (`p != t - 1`), skipping all leaf & chain-only stores. For `nodes <= 8`,
// `kTreeWarps=8, kMaxCkpts=6` uses 24 KiB SMEM (4 CTAs/SM = 32 warps/SM = 67% occ on GB10, 2x
// higher occupancy than the 16-node `<4, 12>` path).
template <int kH, typename StateT = float, int kTreeWarps = 4, int kMaxCkpts = 12>
__global__ void __launch_bounds__(kTreeWarps * 32, (kMaxCkpts <= 5) ? 4 : 3)
    gdp_scan_batched_lanes_tree_kernel(const float* __restrict__ q_norm,
                                       const float* __restrict__ k_norm,
                                       const __nv_bfloat16* __restrict__ v,
                                       const float* __restrict__ decay,
                                       const float* __restrict__ beta,
                                       const std::uint64_t* __restrict__ ssm_in_ptrs,
                                       __nv_bfloat16* __restrict__ out,
                                       const SpeculativeTreeRow* __restrict__ tree_rows,
                                       std::int32_t heads, std::int32_t v_dim,
                                       std::int32_t tokens_per_lane, float q_scale) {
    __shared__ float4 s_ckpt[kMaxCkpts][kTreeWarps][32];
    __shared__ std::int8_t s_parent[16];
    __shared__ std::int8_t s_slot[16];
    __shared__ std::int8_t s_last_use[16];

    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t row      = static_cast<std::int32_t>(blockIdx.x) * kTreeWarps + warp;
    const std::int32_t lane_idx = static_cast<std::int32_t>(blockIdx.y);
    const SpeculativeTreeRow& tr = tree_rows[lane_idx];
    const std::int32_t nodes     = min(tokens_per_lane, max(1, tr.nodes));

    if (tid == 0) {
        for (int t = 0; t < 16; ++t) {
            s_parent[t]   = (t == 0) ? static_cast<std::int8_t>(-1)
                                     : (t < nodes ? tr.parent[t] : static_cast<std::int8_t>(-1));
            s_slot[t]     = static_cast<std::int8_t>(-1);
            s_last_use[t] = static_cast<std::int8_t>(-1);
        }
        for (int t = 1; t < nodes; ++t) {
            const int p = static_cast<int>(s_parent[t]);
            if (p >= 0 && p != t - 1) { s_last_use[p] = static_cast<std::int8_t>(t); }
        }
        // Liveness-based slot reuse: any rooted tree of N nodes in any topological order (DFS,
        // BFS, or arbitrary) has at most floor(N / 2) simultaneously live parents, since each
        // live parent < t has at least one distinct child >= t.
        unsigned free_mask = (1U << kMaxCkpts) - 1U;
        for (int t = 0; t < nodes; ++t) {
            const int p = static_cast<int>(s_parent[t]);
            if (p >= 0 && static_cast<int>(s_last_use[p]) == t && s_slot[p] >= 0) {
                free_mask |= (1U << s_slot[p]);
            }
            if (s_last_use[t] >= 0) {
                const int sl = __ffs(static_cast<int>(free_mask)) - 1;
                if (sl >= 0 && sl < kMaxCkpts) {
                    s_slot[t] = static_cast<std::int8_t>(sl);
                    free_mask &= ~(1U << sl);
                }
            }
        }
    }
    __syncthreads();
    if (row >= heads * v_dim) return;

    const std::int32_t h         = row / v_dim;
    const std::int32_t v_row     = row % v_dim;
    const std::int64_t t_base    = static_cast<std::int64_t>(lane_idx) * tokens_per_lane;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;

    const StateT* ssm_in     = reinterpret_cast<const StateT*>(ssm_in_ptrs[lane_idx]);
    const std::int64_t s_off = static_cast<std::int64_t>(row) * gdp_scan_detail::kKeyDim + lane * 4;
    const float4 sv_init     = gdp_scan_detail::load_state4(ssm_in + s_off);
    float s0 = sv_init.x, s1 = sv_init.y, s2 = sv_init.z, s3 = sv_init.w;
    std::int32_t prev_node = -1;

    const float* q_base         = q_norm + t_base * heads * gdp_scan_detail::kKeyDim;
    const float* k_base         = k_norm + t_base * kh_stride * gdp_scan_detail::kKeyDim;
    const __nv_bfloat16* v_base = v + t_base * kh_stride * v_dim;
    const float* d_base         = decay + t_base * heads;
    const float* b_base         = beta + t_base * kh_stride;
    __nv_bfloat16* o_base       = out != nullptr ? (out + t_base * heads * v_dim) : nullptr;

    for (std::int32_t t = 0; t < nodes; ++t) {
        const std::int32_t p = static_cast<std::int32_t>(s_parent[t]);
        if (p != prev_node) {
            const int sl    = (p >= 0) ? static_cast<int>(s_slot[p]) : -1;
            const float4 sv = (sl >= 0) ? s_ckpt[sl][warp][lane] : sv_init;
            s0              = sv.x;
            s1              = sv.y;
            s2              = sv.z;
            s3              = sv.w;
        }
        const float d = d_base[static_cast<std::int64_t>(t) * heads + h];
        s0 *= d;
        s1 *= d;
        s2 *= d;
        s3 *= d;
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const std::int64_t hv = static_cast<std::int64_t>(t) * kh_stride + h * kH + j;
            const float4 kv       = *reinterpret_cast<const float4*>(
                k_base + hv * gdp_scan_detail::kKeyDim + lane * 4);
            const float bt    = b_base[hv];
            const float vt    = __bfloat162float(v_base[hv * v_dim + v_row]);
            float dot         = fmaf(s0, kv.x, fmaf(s1, kv.y, fmaf(s2, kv.z, s3 * kv.w)));
            dot               = gdp_scan_detail::warp_sum(dot);
            const float delta = bt * (vt - dot);
            s0                = fmaf(delta, kv.x, s0);
            s1                = fmaf(delta, kv.y, s1);
            s2                = fmaf(delta, kv.z, s2);
            s3                = fmaf(delta, kv.w, s3);
        }
        if (o_base != nullptr) {
            const std::int64_t qh = static_cast<std::int64_t>(t) * heads + h;
            const float4 qv       = *reinterpret_cast<const float4*>(
                q_base + qh * gdp_scan_detail::kKeyDim + lane * 4);
            float od = fmaf(s0, qv.x, fmaf(s1, qv.y, fmaf(s2, qv.z, s3 * qv.w)));
            od       = gdp_scan_detail::warp_sum(od);
            if (lane == 0) {
                o_base[qh * v_dim + v_row] = __float2bfloat16_rn(od * q_scale);
            }
        }
        const int my_sl = static_cast<int>(s_slot[t]);
        if (my_sl >= 0) { s_ckpt[my_sl][warp][lane] = make_float4(s0, s1, s2, s3); }
        prev_node = t;
    }
}

// Batched multi-lane 4-tap depthwise causal conv1d + SiLU (`weight` [width, 4], `state` [width, 3]).
// If `rec_ptrs != nullptr`, writes pre-conv `x` to `rec_ptrs[lane]` and leaves live `state` untouched;
// otherwise shifts live `state` in place.
__global__ void __launch_bounds__(256)
    gdp_conv1d_silu_batched_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ weight,
                                   const std::uint64_t* __restrict__ state_ptrs,
                                   const std::uint64_t* __restrict__ rec_ptrs,
                                   __nv_bfloat16* __restrict__ out,
                                   std::int32_t width, std::int32_t tokens_per_lane) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) * 256 +
                           static_cast<std::int32_t>(threadIdx.x);
    if (c >= width) return;
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t W = static_cast<std::int64_t>(width);

    const float w0 = __bfloat162float(weight[c]);
    const float w1 = __bfloat162float(weight[W + c]);
    const float w2 = __bfloat162float(weight[2 * W + c]);
    const float w3 = __bfloat162float(weight[3 * W + c]);

    __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(state_ptrs[b]);
    __nv_bfloat16 s0  = st[c];
    __nv_bfloat16 s1  = st[W + c];
    __nv_bfloat16 s2  = st[2 * W + c];

    __nv_bfloat16* rec = rec_ptrs != nullptr ? reinterpret_cast<__nv_bfloat16*>(rec_ptrs[b]) : nullptr;
    const std::int64_t tok0 = static_cast<std::int64_t>(b) * tokens_per_lane;
    for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
        const std::int64_t idx = (tok0 + t) * W + c;
        const __nv_bfloat16 xt = x[idx];
        if (rec != nullptr) { rec[static_cast<std::int64_t>(t) * W + c] = xt; }
        float acc = w0 * __bfloat162float(s0);
        acc       = fmaf(w1, __bfloat162float(s1), acc);
        acc       = fmaf(w2, __bfloat162float(s2), acc);
        acc       = fmaf(w3, __bfloat162float(xt), acc);
        const float y = acc / (1.0F + expf(-acc));
        out[idx]      = __float2bfloat16_rn(y);
        s0            = s1;
        s1            = s2;
        s2            = xt;
    }
    if (rec == nullptr) {
        st[c]         = s0;
        st[W + c]     = s1;
        st[2 * W + c] = s2;
    }
}

namespace gdp_conv_detail {

__device__ __forceinline__ uint2 silu_conv4_bf16x4(uint2 s0, uint2 s1, uint2 s2, uint2 xt,
                                                   uint2 w0, uint2 w1, uint2 w2, uint2 w3) {
    const auto* s0b = reinterpret_cast<const __nv_bfloat162*>(&s0);
    const auto* s1b = reinterpret_cast<const __nv_bfloat162*>(&s1);
    const auto* s2b = reinterpret_cast<const __nv_bfloat162*>(&s2);
    const auto* xtb = reinterpret_cast<const __nv_bfloat162*>(&xt);
    const auto* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const auto* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1);
    const auto* w2b = reinterpret_cast<const __nv_bfloat162*>(&w2);
    const auto* w3b = reinterpret_cast<const __nv_bfloat162*>(&w3);

    const float2 f_s0_0 = __bfloat1622float2(s0b[0]), f_s0_1 = __bfloat1622float2(s0b[1]);
    const float2 f_s1_0 = __bfloat1622float2(s1b[0]), f_s1_1 = __bfloat1622float2(s1b[1]);
    const float2 f_s2_0 = __bfloat1622float2(s2b[0]), f_s2_1 = __bfloat1622float2(s2b[1]);
    const float2 f_xt_0 = __bfloat1622float2(xtb[0]), f_xt_1 = __bfloat1622float2(xtb[1]);
    const float2 f_w0_0 = __bfloat1622float2(w0b[0]), f_w0_1 = __bfloat1622float2(w0b[1]);
    const float2 f_w1_0 = __bfloat1622float2(w1b[0]), f_w1_1 = __bfloat1622float2(w1b[1]);
    const float2 f_w2_0 = __bfloat1622float2(w2b[0]), f_w2_1 = __bfloat1622float2(w2b[1]);
    const float2 f_w3_0 = __bfloat1622float2(w3b[0]), f_w3_1 = __bfloat1622float2(w3b[1]);

    const float a0 = fmaf(f_w3_0.x, f_xt_0.x, fmaf(f_w2_0.x, f_s2_0.x, fmaf(f_w1_0.x, f_s1_0.x, f_w0_0.x * f_s0_0.x)));
    const float a1 = fmaf(f_w3_0.y, f_xt_0.y, fmaf(f_w2_0.y, f_s2_0.y, fmaf(f_w1_0.y, f_s1_0.y, f_w0_0.y * f_s0_0.y)));
    const float a2 = fmaf(f_w3_1.x, f_xt_1.x, fmaf(f_w2_1.x, f_s2_1.x, fmaf(f_w1_1.x, f_s1_1.x, f_w0_1.x * f_s0_1.x)));
    const float a3 = fmaf(f_w3_1.y, f_xt_1.y, fmaf(f_w2_1.y, f_s2_1.y, fmaf(f_w1_1.y, f_s1_1.y, f_w0_1.y * f_s0_1.y)));

    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0 / (1.0F + expf(-a0)), a1 / (1.0F + expf(-a1)));
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(a2 / (1.0F + expf(-a2)), a3 / (1.0F + expf(-a3)));
    return make_uint2(*reinterpret_cast<const unsigned*>(&p0),
                      *reinterpret_cast<const unsigned*>(&p1));
}

__device__ __forceinline__ uint2 load_conv4_bf16x4(const __nv_bfloat16* __restrict__ raw,
                                                   const __nv_bfloat16* __restrict__ state,
                                                   const __nv_bfloat16* __restrict__ weight,
                                                   std::int64_t width, std::int32_t tok_abs,
                                                   std::int64_t ch) {
    const auto load_x = [&](std::int32_t t_in) -> uint2 {
        const __nv_bfloat16* ptr =
            (t_in >= 0) ? (raw + static_cast<std::int64_t>(t_in) * width + ch)
                        : (state + static_cast<std::int64_t>(t_in + 3) * width + ch);
        return *reinterpret_cast<const uint2*>(ptr);
    };
    const uint2 s0 = load_x(tok_abs - 3);
    const uint2 s1 = load_x(tok_abs - 2);
    const uint2 s2 = load_x(tok_abs - 1);
    const uint2 xt = load_x(tok_abs);
    const uint2 w0 = *reinterpret_cast<const uint2*>(weight + ch);
    const uint2 w1 = *reinterpret_cast<const uint2*>(weight + width + ch);
    const uint2 w2 = *reinterpret_cast<const uint2*>(weight + 2 * width + ch);
    const uint2 w3 = *reinterpret_cast<const uint2*>(weight + 3 * width + ch);
    return silu_conv4_bf16x4(s0, s1, s2, xt, w0, w1, w2, w3);
}

} // namespace gdp_conv_detail

// Fused batched multi-lane 4-tap depthwise conv1d + SiLU + GDP prepare (Q/K L2-norm, V conv out,
// decay, beta) in a single launch. Eliminates intermediate qc/kc DRAM writes and reads.
// Grid: dim3(ceil((heads*(1+h_steps) + ceil(v_w/128)) / 8), lanes), Block: 256 (8 warps).
__global__ void __launch_bounds__(256)
    gdp_conv_prepare_batched_lanes_kernel(
        const __nv_bfloat16* __restrict__ q_raw, const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw, const __nv_bfloat16* __restrict__ q_conv_w,
        const __nv_bfloat16* __restrict__ k_conv_w, const __nv_bfloat16* __restrict__ v_conv_w,
        const std::uint64_t* __restrict__ qc_ptrs, const std::uint64_t* __restrict__ kc_ptrs,
        const std::uint64_t* __restrict__ vc_ptrs, const std::uint64_t* __restrict__ qrec_ptrs,
        const std::uint64_t* __restrict__ krec_ptrs, const std::uint64_t* __restrict__ vrec_ptrs,
        const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ beta_logits,
        const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
        float* __restrict__ q_norm, float* __restrict__ k_norm, __nv_bfloat16* __restrict__ vc,
        float* __restrict__ decay, float* __restrict__ beta, std::int32_t heads,
        std::int32_t h_steps, std::int32_t v_w, std::int32_t tokens_per_lane, float lower_bound,
        bool has_lower_bound,
        const std::uint64_t* __restrict__ vout_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ knorm_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ decay_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ beta_rec_ptrs = nullptr) {
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t w_idx  = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    const std::int32_t b      = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t tok0   = static_cast<std::int64_t>(b) * tokens_per_lane;
    const std::int32_t n_qk   = heads * (1 + h_steps);
    const std::int32_t v_vecs = (v_w + 127) >> 7;
    if (w_idx >= n_qk + v_vecs) return;

    if (w_idx < n_qk) {
        const bool is_q          = (w_idx < heads);
        const std::int32_t vec   = is_q ? w_idx : (w_idx - heads);
        const std::int64_t W     = static_cast<std::int64_t>(is_q ? heads : (heads * h_steps)) * 128;
        const std::int64_t ch    = static_cast<std::int64_t>(vec) * 128 + lane * 4;
        const __nv_bfloat16* raw = is_q ? q_raw : k_raw;
        const __nv_bfloat16* cw  = is_q ? q_conv_w : k_conv_w;
        __nv_bfloat16* st        = reinterpret_cast<__nv_bfloat16*>(is_q ? qc_ptrs[b] : kc_ptrs[b]);
        const std::uint64_t* rps = is_q ? qrec_ptrs : krec_ptrs;
        __nv_bfloat16* rec       = rps != nullptr ? reinterpret_cast<__nv_bfloat16*>(rps[b]) : nullptr;
        float* dst_norm          = is_q ? q_norm : k_norm;

        const uint2 w0 = *reinterpret_cast<const uint2*>(cw + ch);
        const uint2 w1 = *reinterpret_cast<const uint2*>(cw + W + ch);
        const uint2 w2 = *reinterpret_cast<const uint2*>(cw + 2 * W + ch);
        const uint2 w3 = *reinterpret_cast<const uint2*>(cw + 3 * W + ch);
        uint2 s0       = *reinterpret_cast<const uint2*>(st + ch);
        uint2 s1       = *reinterpret_cast<const uint2*>(st + W + ch);
        uint2 s2       = *reinterpret_cast<const uint2*>(st + 2 * W + ch);

        for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
            const std::int64_t row = (tok0 + t) * W + ch;
            const uint2 xt         = *reinterpret_cast<const uint2*>(raw + row);
            if (rec != nullptr) {
                *reinterpret_cast<uint2*>(rec + static_cast<std::int64_t>(t) * W + ch) = xt;
            }
            const uint2 y_raw = gdp_conv_detail::silu_conv4_bf16x4(s0, s1, s2, xt, w0, w1, w2, w3);
            const auto* yb    = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
            const float2 p0   = __bfloat1622float2(yb[0]);
            const float2 p1   = __bfloat1622float2(yb[1]);
            const float ss =
                gdp_scan_detail::warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y);
            const float inv = rsqrtf(ss + gdp_scan_detail::kL2Eps);
            const float4 n4 = make_float4(p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv);
            *reinterpret_cast<float4*>(dst_norm + row) = n4;
            if (!is_q && knorm_rec_ptrs != nullptr) {
                float* knorm_rec = reinterpret_cast<float*>(knorm_rec_ptrs[b]);
                *reinterpret_cast<float4*>(knorm_rec + static_cast<std::int64_t>(t) * W + ch) = n4;
            }
            s0 = s1;
            s1 = s2;
            s2 = xt;
        }
        if (rec == nullptr) {
            *reinterpret_cast<uint2*>(st + ch)         = s0;
            *reinterpret_cast<uint2*>(st + W + ch)     = s1;
            *reinterpret_cast<uint2*>(st + 2 * W + ch) = s2;
        }
        // Piggyback decay and beta on the first two warps of each lane.
        if (w_idx == 0) {
            float* dec_rec = decay_rec_ptrs != nullptr
                                 ? reinterpret_cast<float*>(decay_rec_ptrs[b])
                                 : nullptr;
            for (std::int32_t i = lane; i < heads; i += 32) {
                const float neg_exp_a = -expf(__bfloat162float(a_log[i]));
                const float dtb       = __bfloat162float(dt_bias[i]);
                for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
                    const std::int64_t idx = (tok0 + t) * heads + i;
                    const float x          = __bfloat162float(a[idx]) + dtb;
                    float g                = neg_exp_a * gdp_scan_detail::softplusf(x);
                    if (has_lower_bound && g < lower_bound) { g = lower_bound; }
                    const float dv = expf(g);
                    decay[idx] = dv;
                    if (dec_rec != nullptr) {
                        dec_rec[static_cast<std::int64_t>(t) * heads + i] = dv;
                    }
                }
            }
        } else if (w_idx == 1) {
            const std::int32_t n_beta = heads * h_steps;
            float* bt_rec = beta_rec_ptrs != nullptr
                                ? reinterpret_cast<float*>(beta_rec_ptrs[b])
                                : nullptr;
            for (std::int32_t i = lane; i < n_beta; i += 32) {
                for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
                    const std::int64_t idx = (tok0 + t) * n_beta + i;
                    const float x          = __bfloat162float(beta_logits[idx]);
                    const float bv         = 1.0F / (1.0F + expf(-x));
                    beta[idx]              = bv;
                    if (bt_rec != nullptr) {
                        bt_rec[static_cast<std::int64_t>(t) * n_beta + i] = bv;
                    }
                }
            }
        }
        return;
    }

    // V conv1d + SiLU -> vc.
    const std::int64_t W  = static_cast<std::int64_t>(v_w);
    const std::int64_t ch = static_cast<std::int64_t>(w_idx - n_qk) * 128 + lane * 4;
    if (ch >= W) return;
    __nv_bfloat16* st  = reinterpret_cast<__nv_bfloat16*>(vc_ptrs[b]);
    __nv_bfloat16* rec = vrec_ptrs != nullptr ? reinterpret_cast<__nv_bfloat16*>(vrec_ptrs[b]) : nullptr;
    const uint2 w0     = *reinterpret_cast<const uint2*>(v_conv_w + ch);
    const uint2 w1     = *reinterpret_cast<const uint2*>(v_conv_w + W + ch);
    const uint2 w2     = *reinterpret_cast<const uint2*>(v_conv_w + 2 * W + ch);
    const uint2 w3     = *reinterpret_cast<const uint2*>(v_conv_w + 3 * W + ch);
    uint2 s0           = *reinterpret_cast<const uint2*>(st + ch);
    uint2 s1           = *reinterpret_cast<const uint2*>(st + W + ch);
    uint2 s2           = *reinterpret_cast<const uint2*>(st + 2 * W + ch);
    for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
        const std::int64_t row = (tok0 + t) * W + ch;
        const uint2 xt         = *reinterpret_cast<const uint2*>(v_raw + row);
        if (rec != nullptr) {
            *reinterpret_cast<uint2*>(rec + static_cast<std::int64_t>(t) * W + ch) = xt;
        }
        const uint2 v_out = gdp_conv_detail::silu_conv4_bf16x4(s0, s1, s2, xt, w0, w1, w2, w3);
        *reinterpret_cast<uint2*>(vc + row) = v_out;
        if (vout_rec_ptrs != nullptr) {
            __nv_bfloat16* vout_rec = reinterpret_cast<__nv_bfloat16*>(vout_rec_ptrs[b]);
            *reinterpret_cast<uint2*>(vout_rec + static_cast<std::int64_t>(t) * W + ch) = v_out;
        }
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    if (rec == nullptr) {
        *reinterpret_cast<uint2*>(st + ch)         = s0;
        *reinterpret_cast<uint2*>(st + W + ch)     = s1;
        *reinterpret_cast<uint2*>(st + 2 * W + ch) = s2;
    }
}

// Tree-structured form of gdp_conv_prepare_batched_lanes_kernel: chases 3 parent hops via
// `tree_rows[b].parent` into `raw` / committed `st[0..2]` (exact for depth 0, 1, 2, >= 3).
// 2 warps/CTA (64 threads, 66 CTAs for NemoChonk across all 48 GB10 SMs) with 8 KiB SMEM
// caching all 16 tree positions without DRAM fallback.
__global__ void __launch_bounds__(64, 8)
    gdp_conv_prepare_batched_lanes_tree_kernel(
        const __nv_bfloat16* __restrict__ q_raw, const __nv_bfloat16* __restrict__ k_raw,
        const __nv_bfloat16* __restrict__ v_raw, const __nv_bfloat16* __restrict__ q_conv_w,
        const __nv_bfloat16* __restrict__ k_conv_w, const __nv_bfloat16* __restrict__ v_conv_w,
        const std::uint64_t* __restrict__ qc_ptrs, const std::uint64_t* __restrict__ kc_ptrs,
        const std::uint64_t* __restrict__ vc_ptrs, const std::uint64_t* __restrict__ qrec_ptrs,
        const std::uint64_t* __restrict__ krec_ptrs, const std::uint64_t* __restrict__ vrec_ptrs,
        const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ beta_logits,
        const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
        float* __restrict__ q_norm, float* __restrict__ k_norm, __nv_bfloat16* __restrict__ vc,
        float* __restrict__ decay, float* __restrict__ beta,
        const SpeculativeTreeRow* __restrict__ tree_rows, std::int32_t heads,
        std::int32_t h_steps, std::int32_t v_w, std::int32_t tokens_per_lane, float lower_bound,
        bool has_lower_bound,
        const std::uint64_t* __restrict__ vout_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ knorm_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ decay_rec_ptrs = nullptr,
        const std::uint64_t* __restrict__ beta_rec_ptrs = nullptr) {
    const std::int32_t tid    = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp   = tid >> 5;
    const std::int32_t lane   = tid & 31;
    const std::int32_t w_idx  = static_cast<std::int32_t>(blockIdx.x) * 2 + warp;
    const std::int32_t b      = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t tok0   = static_cast<std::int64_t>(b) * tokens_per_lane;
    const std::int32_t n_qk   = heads * (1 + h_steps);
    const std::int32_t v_vecs = (v_w + 127) >> 7;

    __shared__ uint2 s_hist[16][2][32];
    __shared__ std::int8_t s_par[16];
    const SpeculativeTreeRow& tr = tree_rows[b];
    const std::int32_t nodes     = min(tokens_per_lane, max(1, tr.nodes));
    if (tid < 16) {
        s_par[tid] = (tid > 0 && tid < nodes) ? tr.parent[tid] : static_cast<std::int8_t>(-1);
    }
    __syncthreads();
    if (w_idx >= n_qk + v_vecs) return;

    if (w_idx < n_qk) {
        const bool is_q          = (w_idx < heads);
        const std::int32_t vec   = is_q ? w_idx : (w_idx - heads);
        const std::int64_t W     = static_cast<std::int64_t>(is_q ? heads : (heads * h_steps)) * 128;
        const std::int64_t ch    = static_cast<std::int64_t>(vec) * 128 + lane * 4;
        const __nv_bfloat16* raw = is_q ? q_raw : k_raw;
        const __nv_bfloat16* cw  = is_q ? q_conv_w : k_conv_w;
        const __nv_bfloat16* st  = reinterpret_cast<const __nv_bfloat16*>(is_q ? qc_ptrs[b] : kc_ptrs[b]);
        const std::uint64_t* rps = is_q ? qrec_ptrs : krec_ptrs;
        __nv_bfloat16* rec       = rps != nullptr ? reinterpret_cast<__nv_bfloat16*>(rps[b]) : nullptr;
        float* dst_norm          = is_q ? q_norm : k_norm;

        const uint2 w0  = *reinterpret_cast<const uint2*>(cw + ch);
        const uint2 w1  = *reinterpret_cast<const uint2*>(cw + W + ch);
        const uint2 w2  = *reinterpret_cast<const uint2*>(cw + 2 * W + ch);
        const uint2 w3  = *reinterpret_cast<const uint2*>(cw + 3 * W + ch);
        const uint2 st0 = *reinterpret_cast<const uint2*>(st + ch);
        const uint2 st1 = *reinterpret_cast<const uint2*>(st + W + ch);
        const uint2 st2 = *reinterpret_cast<const uint2*>(st + 2 * W + ch);

        const auto fetch = [&](int p) -> uint2 {
            if (p >= 0) {
                return (p < 16) ? s_hist[p][warp][lane]
                                : *reinterpret_cast<const uint2*>(raw + (tok0 + p) * W + ch);
            }
            if (p == -1) return st2;
            if (p == -2) return st1;
            return st0;
        };

        for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
            const std::int64_t row = (tok0 + t) * W + ch;
            const uint2 xt         = *reinterpret_cast<const uint2*>(raw + row);
            if (t < 16) { s_hist[t][warp][lane] = xt; }
            if (rec != nullptr) {
                *reinterpret_cast<uint2*>(rec + static_cast<std::int64_t>(t) * W + ch) = xt;
            }
            const int p1 = (t > 0 && t < nodes) ? static_cast<int>(s_par[t]) : -1;
            const int p2 = (p1 >= 0) ? static_cast<int>(s_par[p1]) : (p1 - 1);
            const int p3 = (p2 >= 0) ? static_cast<int>(s_par[p2]) : (p2 - 1);
            const uint2 y_raw = gdp_conv_detail::silu_conv4_bf16x4(
                fetch(p3), fetch(p2), fetch(p1), xt, w0, w1, w2, w3);
            const auto* yb  = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
            const float2 f0 = __bfloat1622float2(yb[0]);
            const float2 f1 = __bfloat1622float2(yb[1]);
            const float ss =
                gdp_scan_detail::warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
            const float inv = rsqrtf(ss + gdp_scan_detail::kL2Eps);
            const float4 n4 = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
            *reinterpret_cast<float4*>(dst_norm + row) = n4;
            if (!is_q && knorm_rec_ptrs != nullptr) {
                float* knorm_rec = reinterpret_cast<float*>(knorm_rec_ptrs[b]);
                *reinterpret_cast<float4*>(knorm_rec + static_cast<std::int64_t>(t) * W + ch) = n4;
            }
        }
        if (w_idx == 0) {
            float* dec_rec = decay_rec_ptrs != nullptr
                                 ? reinterpret_cast<float*>(decay_rec_ptrs[b])
                                 : nullptr;
            for (std::int32_t i = lane; i < heads; i += 32) {
                const float neg_exp_a = -expf(__bfloat162float(a_log[i]));
                const float dtb       = __bfloat162float(dt_bias[i]);
                for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
                    const std::int64_t idx = (tok0 + t) * heads + i;
                    const float x          = __bfloat162float(a[idx]) + dtb;
                    float g                = neg_exp_a * gdp_scan_detail::softplusf(x);
                    if (has_lower_bound && g < lower_bound) { g = lower_bound; }
                    const float dv = expf(g);
                    decay[idx] = dv;
                    if (dec_rec != nullptr) {
                        dec_rec[static_cast<std::int64_t>(t) * heads + i] = dv;
                    }
                }
            }
        } else if (w_idx == 1) {
            const std::int32_t n_beta = heads * h_steps;
            float* bt_rec = beta_rec_ptrs != nullptr
                                ? reinterpret_cast<float*>(beta_rec_ptrs[b])
                                : nullptr;
            for (std::int32_t i = lane; i < n_beta; i += 32) {
                for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
                    const std::int64_t idx = (tok0 + t) * n_beta + i;
                    const float x          = __bfloat162float(beta_logits[idx]);
                    const float bv         = 1.0F / (1.0F + expf(-x));
                    beta[idx]              = bv;
                    if (bt_rec != nullptr) {
                        bt_rec[static_cast<std::int64_t>(t) * n_beta + i] = bv;
                    }
                }
            }
        }
        return;
    }

    // V conv1d + SiLU -> vc.
    const std::int64_t W  = static_cast<std::int64_t>(v_w);
    const std::int64_t ch = static_cast<std::int64_t>(w_idx - n_qk) * 128 + lane * 4;
    if (ch >= W) return;
    const __nv_bfloat16* st = reinterpret_cast<const __nv_bfloat16*>(vc_ptrs[b]);
    __nv_bfloat16* rec      = vrec_ptrs != nullptr ? reinterpret_cast<__nv_bfloat16*>(vrec_ptrs[b]) : nullptr;
    const uint2 w0          = *reinterpret_cast<const uint2*>(v_conv_w + ch);
    const uint2 w1          = *reinterpret_cast<const uint2*>(v_conv_w + W + ch);
    const uint2 w2          = *reinterpret_cast<const uint2*>(v_conv_w + 2 * W + ch);
    const uint2 w3          = *reinterpret_cast<const uint2*>(v_conv_w + 3 * W + ch);
    const uint2 st0         = *reinterpret_cast<const uint2*>(st + ch);
    const uint2 st1         = *reinterpret_cast<const uint2*>(st + W + ch);
    const uint2 st2         = *reinterpret_cast<const uint2*>(st + 2 * W + ch);

    const auto fetch = [&](int p) -> uint2 {
        if (p >= 0) {
            return (p < 16) ? s_hist[p][warp][lane]
                            : *reinterpret_cast<const uint2*>(v_raw + (tok0 + p) * W + ch);
        }
        if (p == -1) return st2;
        if (p == -2) return st1;
        return st0;
    };

    for (std::int32_t t = 0; t < tokens_per_lane; ++t) {
        const std::int64_t row = (tok0 + t) * W + ch;
        const uint2 xt         = *reinterpret_cast<const uint2*>(v_raw + row);
        if (t < 16) { s_hist[t][warp][lane] = xt; }
        if (rec != nullptr) {
            *reinterpret_cast<uint2*>(rec + static_cast<std::int64_t>(t) * W + ch) = xt;
        }
        const int p1 = (t > 0 && t < nodes) ? static_cast<int>(s_par[t]) : -1;
        const int p2 = (p1 >= 0) ? static_cast<int>(s_par[p1]) : (p1 - 1);
        const int p3 = (p2 >= 0) ? static_cast<int>(s_par[p2]) : (p2 - 1);
        const uint2 v_out = gdp_conv_detail::silu_conv4_bf16x4(
            fetch(p3), fetch(p2), fetch(p1), xt, w0, w1, w2, w3);
        *reinterpret_cast<uint2*>(vc + row) = v_out;
        if (vout_rec_ptrs != nullptr) {
            __nv_bfloat16* vout_rec = reinterpret_cast<__nv_bfloat16*>(vout_rec_ptrs[b]);
            *reinterpret_cast<uint2*>(vout_rec + static_cast<std::int64_t>(t) * W + ch) = v_out;
        }
    }
}

// Update q_state, k_state, v_state ([W, 3] BF16) from the last 3 tokens of q/k/v in one launch.
__global__ void __launch_bounds__(256)
    gdp_conv_state_tail_kernel(const __nv_bfloat16* __restrict__ q_raw,
                               const __nv_bfloat16* __restrict__ k_raw,
                               const __nv_bfloat16* __restrict__ v_raw,
                               __nv_bfloat16* __restrict__ q_state,
                               __nv_bfloat16* __restrict__ k_state,
                               __nv_bfloat16* __restrict__ v_state, std::int32_t q_w,
                               std::int32_t k_w, std::int32_t v_w, std::int32_t tokens) {
    const std::int32_t which = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t W     = which == 0 ? q_w : (which == 1 ? k_w : v_w);
    const std::int64_t c     = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= W) return;
    const __nv_bfloat16* raw = which == 0 ? q_raw : (which == 1 ? k_raw : v_raw);
    __nv_bfloat16* st        = which == 0 ? q_state : (which == 1 ? k_state : v_state);
    __nv_bfloat16 s[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const std::int32_t t = tokens - 3 + i;
        s[i] = t >= 0 ? raw[static_cast<std::int64_t>(t) * W + c]
                      : st[static_cast<std::int64_t>(3 + t) * W + c];
    }
    st[c]         = s[0];
    st[W + c]     = s[1];
    st[2 * W + c] = s[2];
}

// ============================================================================
// 2-Stage WY-48 Tensor-Core GDP Prefill (K=128, V=64, H=3, chunk=16 tokens = 48 steps).
// Stage 1 (gdp_wy48_prep_kernel): 100% parallel across (chunks, heads) — computes T_inv, U_v, W_k, QK.
// Stage 2 (gdp_wy48_scan_kernel): 96 CTAs (24 heads x 4 v_slices = 2 CTAs/SM on GB10) — pure mma_bf16 scan.
// ============================================================================
namespace gdp_wy48_detail {

constexpr int kQkDim        = 128;
constexpr int kValueDim     = 64;
constexpr int kValueSlice   = 16;
constexpr int kHouseholders = 3;
constexpr int kChunkTokens  = 16;
constexpr int kChunkSteps   = kChunkTokens * kHouseholders; // 48
constexpr int kThreads      = 256;
constexpr int kSStride      = 132;
constexpr int kKStride      = 136;
constexpr int kAStride      = 52;
constexpr int kVStride      = 20;

struct alignas(128) Wy48ChunkEntry {
    __nv_bfloat16 Q_norm[kChunkTokens * kQkDim];  //  4,096 B
    __nv_bfloat16 K_norm[kChunkSteps * kQkDim];   // 12,288 B
    __nv_bfloat16 W_k[kChunkSteps * kQkDim];      // 12,288 B
    __nv_bfloat16 U_v[kChunkSteps * kValueDim];   //  6,144 B
    __nv_bfloat16 QK[kChunkTokens * kChunkSteps]; //  1,536 B
    float G[kChunkSteps];                         //    192 B
    std::uint8_t pad[64];                         //     64 B
};
static_assert(sizeof(Wy48ChunkEntry) == 36608, "Wy48ChunkEntry size mismatch");

struct Wy48PrepShared {
    __nv_bfloat16 K[kChunkSteps * kKStride];
    __nv_bfloat16 Q[kChunkTokens * kKStride];
    float A[kChunkSteps * kAStride];
    union {
        struct {
            float B[kChunkSteps * kVStride];
            float C[kChunkSteps * kVStride];
        } inv;
        struct {
            __nv_bfloat16 T_bf16[kChunkSteps * 56];
            __nv_bfloat16 V_sc[kChunkSteps * 72];
        } wy;
    };
    float G[kChunkSteps];
    float beta[kChunkSteps];
    float g_tok[kChunkTokens];
};
static_assert(sizeof(Wy48PrepShared) <= 49 * 1024, "Wy48PrepShared must fit 2 CTAs/SM");

struct Wy48ScanShared {
    float S[kValueSlice * kSStride];
    __nv_bfloat16 S_bf16[kValueSlice * kKStride];
    __nv_bfloat16 WK_or_K[kChunkSteps * kKStride];
    __nv_bfloat16 Q[kChunkTokens * kKStride];
    __nv_bfloat16 Delta[kChunkSteps * 24];
    __nv_bfloat16 DeltaT[kValueSlice * 56];
    __nv_bfloat16 QK[kChunkTokens * 56];
    float QS[kChunkTokens * kVStride];
    float G[kChunkSteps];
};
static_assert(sizeof(Wy48ScanShared) <= 49 * 1024, "Wy48ScanShared must fit 2 CTAs/SM");

__device__ __forceinline__ void ldmatrix_x4_wy(unsigned& r0, unsigned& r1, unsigned& r2,
                                               unsigned& r3, const void* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_wy(unsigned& r0, unsigned& r1, const void* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_wy(unsigned& r0, unsigned& r1, const void* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_16x8_k16_tf32_wy(const float* A_base, int a_stride,
                                                     const float* B_base, int b_stride,
                                                     float* C_base, int c_stride, int n_half,
                                                     int g, int t4, float scale, bool accumulate) {
    const int r0 = g;
    const int r1 = g + 8;
    const int c0 = n_half * 8 + 2 * t4;
    const int c1 = c0 + 1;
    const int bc = n_half * 8 + g;
    float acc0   = accumulate ? C_base[r0 * c_stride + c0] : 0.0F;
    float acc1   = accumulate ? C_base[r0 * c_stride + c1] : 0.0F;
    float acc2   = accumulate ? C_base[r1 * c_stride + c0] : 0.0F;
    float acc3   = accumulate ? C_base[r1 * c_stride + c1] : 0.0F;
#pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
        const float a0 = A_base[r0 * a_stride + ks + t4];
        const float a1 = A_base[r1 * a_stride + ks + t4];
        const float a2 = A_base[r0 * a_stride + ks + t4 + 4];
        const float a3 = A_base[r1 * a_stride + ks + t4 + 4];
        const float b0 = B_base[(ks + t4) * b_stride + bc];
        const float b1 = B_base[(ks + t4 + 4) * b_stride + bc];
        mma_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    C_base[r0 * c_stride + c0] = acc0 * scale;
    C_base[r0 * c_stride + c1] = acc1 * scale;
    C_base[r1 * c_stride + c0] = acc2 * scale;
    C_base[r1 * c_stride + c1] = acc3 * scale;
}

} // namespace gdp_wy48_detail

template <bool kFusedBf16, bool kFusedConv = false>
__global__ void __launch_bounds__(gdp_wy48_detail::kThreads, 2)
    gdp_wy48_prep_kernel(const void* __restrict__ q_in,
                         const void* __restrict__ k_in,
                         const __nv_bfloat16* __restrict__ v,
                         const void* __restrict__ a_or_decay,
                         const void* __restrict__ b_or_beta,
                         const __nv_bfloat16* __restrict__ a_log,
                         const __nv_bfloat16* __restrict__ dt_bias,
                         float lower_bound, bool has_lower_bound,
                         gdp_wy48_detail::Wy48ChunkEntry* __restrict__ ws_all,
                         std::int32_t heads, std::int32_t tokens, std::int32_t num_chunks,
                         const __nv_bfloat16* __restrict__ q_conv_w = nullptr,
                         const __nv_bfloat16* __restrict__ k_conv_w = nullptr,
                         const __nv_bfloat16* __restrict__ v_conv_w = nullptr,
                         const __nv_bfloat16* __restrict__ q_state = nullptr,
                         const __nv_bfloat16* __restrict__ k_state = nullptr,
                         const __nv_bfloat16* __restrict__ v_state = nullptr,
                         std::int32_t tok_offset = 0) {
    using namespace gdp_wy48_detail;
    extern __shared__ unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<Wy48PrepShared*>(smem_raw);

    const int chunk_idx   = static_cast<int>(blockIdx.x);
    const int h           = static_cast<int>(blockIdx.y);
    const int chunk_start = chunk_idx * kChunkTokens;
    if (chunk_start >= tokens) return;

    const int chunk_len   = min(kChunkTokens, tokens - chunk_start);
    const int chunk_steps = chunk_len * kHouseholders;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int g           = lane >> 2;
    const int t4          = lane & 3;
    const int a_row_off   = lane & 15;
    const int a_col_off   = (lane >> 4) * 8;
    const int b_row_off   = lane & 7;
    const int b_col_off   = ((lane >> 3) & 1) * 8;

    Wy48ChunkEntry* ws = ws_all + static_cast<std::int64_t>(h) * num_chunks + chunk_idx;
    const float neg_exp_alog = kFusedBf16 ? -expf(__bfloat162float(a_log[h])) : 0.0F;
    const float dt_b         = kFusedBf16 ? __bfloat162float(dt_bias[h]) : 0.0F;

    // 1. Load Q[16, 128] + g_tok (either fused BF16 L2-norm + softplus or pre-prepared FP32).
    for (int ct = warp; ct < kChunkTokens; ct += 8) {
        if (ct < chunk_len) {
            const int tok = chunk_start + ct;
            const std::int64_t q_base = (static_cast<std::int64_t>(tok) * heads + h) * kQkDim;
            uint2 out_raw;
            if constexpr (kFusedBf16) {
                const auto* qc = static_cast<const __nv_bfloat16*>(q_in);
                uint2 raw;
                if constexpr (kFusedConv) {
                    const std::int64_t q_w = static_cast<std::int64_t>(heads) * kQkDim;
                    const std::int64_t ch  = static_cast<std::int64_t>(h) * kQkDim + lane * 4;
                    raw = gdp_conv_detail::load_conv4_bf16x4(qc, q_state, q_conv_w, q_w,
                                                             tok_offset + tok, ch);
                } else {
                    raw = *reinterpret_cast<const uint2*>(qc + q_base + lane * 4);
                }
                const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 fp0 = __bfloat1622float2(pairs[0]);
                const float2 fp1 = __bfloat1622float2(pairs[1]);
                const float ss = gdp_scan_detail::warp_sum(
                    fp0.x * fp0.x + fp0.y * fp0.y + fp1.x * fp1.x + fp1.y * fp1.y);
                const float inv        = rsqrtf(ss + gdp_scan_detail::kL2Eps);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(fp0.x * inv, fp0.y * inv);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(fp1.x * inv, fp1.y * inv);
                out_raw.x = *reinterpret_cast<const unsigned*>(&p0);
                out_raw.y = *reinterpret_cast<const unsigned*>(&p1);
                if (lane == 0) {
                    const auto* a = static_cast<const __nv_bfloat16*>(a_or_decay);
                    const float ax = __bfloat162float(a[static_cast<std::int64_t>(tok) * heads + h]) + dt_b;
                    float gv       = neg_exp_alog * gdp_scan_detail::softplusf(ax);
                    if (has_lower_bound && gv < lower_bound) { gv = lower_bound; }
                    sm.g_tok[ct] = gv;
                }
            } else {
                const auto* q_norm = static_cast<const float*>(q_in);
                const float4 qv = *reinterpret_cast<const float4*>(q_norm + q_base + lane * 4);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(qv.x, qv.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(qv.z, qv.w);
                out_raw.x = *reinterpret_cast<const unsigned*>(&p0);
                out_raw.y = *reinterpret_cast<const unsigned*>(&p1);
                if (lane == 0) {
                    const auto* decay = static_cast<const float*>(a_or_decay);
                    const float dv    = decay[static_cast<std::int64_t>(tok) * heads + h];
                    sm.g_tok[ct]      = logf(fmaxf(dv, 1.0e-30F));
                }
            }
            *reinterpret_cast<uint2*>(&sm.Q[ct * kKStride + lane * 4])     = out_raw;
            *reinterpret_cast<uint2*>(&ws->Q_norm[ct * kQkDim + lane * 4]) = out_raw;
        } else {
            const uint2 z = make_uint2(0U, 0U);
            *reinterpret_cast<uint2*>(&sm.Q[ct * kKStride + lane * 4])     = z;
            *reinterpret_cast<uint2*>(&ws->Q_norm[ct * kQkDim + lane * 4]) = z;
            if (lane == 0) { sm.g_tok[ct] = 0.0F; }
        }
    }

    // 2. Load K[48, 128] + beta[48] (fused BF16 L2-norm + sigmoid or pre-prepared FP32).
    for (int cs = warp; cs < kChunkSteps; cs += 8) {
        if (cs < chunk_steps) {
            const int tok = chunk_start + (cs / kHouseholders);
            const int j   = cs % kHouseholders;
            const std::int64_t kv_slot =
                (static_cast<std::int64_t>(tok) * heads + h) * kHouseholders + j;
            uint2 out_raw;
            if constexpr (kFusedBf16) {
                const auto* kc = static_cast<const __nv_bfloat16*>(k_in);
                uint2 raw;
                if constexpr (kFusedConv) {
                    const std::int64_t k_w =
                        static_cast<std::int64_t>(heads) * kHouseholders * kQkDim;
                    const std::int64_t ch =
                        (static_cast<std::int64_t>(h) * kHouseholders + j) * kQkDim + lane * 4;
                    raw = gdp_conv_detail::load_conv4_bf16x4(kc, k_state, k_conv_w, k_w,
                                                             tok_offset + tok, ch);
                } else {
                    raw = *reinterpret_cast<const uint2*>(kc + kv_slot * kQkDim + lane * 4);
                }
                const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 fp0 = __bfloat1622float2(pairs[0]);
                const float2 fp1 = __bfloat1622float2(pairs[1]);
                const float ss = gdp_scan_detail::warp_sum(
                    fp0.x * fp0.x + fp0.y * fp0.y + fp1.x * fp1.x + fp1.y * fp1.y);
                const float inv         = rsqrtf(ss + gdp_scan_detail::kL2Eps);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(fp0.x * inv, fp0.y * inv);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(fp1.x * inv, fp1.y * inv);
                out_raw.x = *reinterpret_cast<const unsigned*>(&p0);
                out_raw.y = *reinterpret_cast<const unsigned*>(&p1);
                if (lane == 0) {
                    const auto* bl = static_cast<const __nv_bfloat16*>(b_or_beta);
                    sm.beta[cs]    = 1.0F / (1.0F + expf(-__bfloat162float(bl[kv_slot])));
                }
            } else {
                const auto* k_norm = static_cast<const float*>(k_in);
                const float4 kv = *reinterpret_cast<const float4*>(k_norm + kv_slot * kQkDim + lane * 4);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(kv.x, kv.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(kv.z, kv.w);
                out_raw.x = *reinterpret_cast<const unsigned*>(&p0);
                out_raw.y = *reinterpret_cast<const unsigned*>(&p1);
                if (lane == 0) {
                    const auto* beta = static_cast<const float*>(b_or_beta);
                    sm.beta[cs]      = beta[kv_slot];
                }
            }
            *reinterpret_cast<uint2*>(&sm.K[cs * kKStride + lane * 4])     = out_raw;
            *reinterpret_cast<uint2*>(&ws->K_norm[cs * kQkDim + lane * 4]) = out_raw;
        } else {
            const uint2 z = make_uint2(0U, 0U);
            *reinterpret_cast<uint2*>(&sm.K[cs * kKStride + lane * 4])     = z;
            *reinterpret_cast<uint2*>(&ws->K_norm[cs * kQkDim + lane * 4]) = z;
            if (lane == 0) { sm.beta[cs] = 0.0F; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0F;
        for (int ct = 0; ct < kChunkTokens; ++ct) {
            acc += sm.g_tok[ct];
            sm.G[3 * ct + 0]  = acc;
            sm.G[3 * ct + 1]  = acc;
            sm.G[3 * ct + 2]  = acc;
            ws->G[3 * ct + 0] = acc;
            ws->G[3 * ct + 1] = acc;
            ws->G[3 * ct + 2] = acc;
        }
    }
    __syncthreads();

    // 3. Gram matrix A[48, 48] via ldmatrix + mma_bf16.
    for (int tile = warp; tile < 18; tile += 8) {
        const int mt = tile / 6;
        const int nt = tile % 6;
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = nt * 8 + 2 * t4;
        const int c1 = c0 + 1;
        if (mt * 16 + 15 <= nt * 8) {
            sm.A[r0 * kAStride + c0] = 0.0F;
            sm.A[r0 * kAStride + c1] = 0.0F;
            sm.A[r1 * kAStride + c0] = 0.0F;
            sm.A[r1 * kAStride + c1] = 0.0F;
            continue;
        }
        float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
#pragma unroll
        for (int ks = 0; ks < kQkDim; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_wy(a0, a1, a2, a3, &sm.K[(mt * 16 + a_row_off) * kKStride + ks + a_col_off]);
            ldmatrix_x2_wy(b0, b1, &sm.K[(nt * 8 + b_row_off) * kKStride + ks + b_col_off]);
            mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }
        const auto store_a = [&](int r, int c, float v_dot) {
            sm.A[r * kAStride + c] =
                (r > c) ? (sm.beta[r] * expf(sm.G[r] - sm.G[c]) * v_dot)
                        : ((r == c) ? 1.0F : 0.0F);
        };
        store_a(r0, c0, acc0);
        store_a(r0, c1, acc1);
        store_a(r1, c0, acc2);
        store_a(r1, c1, acc3);
    }
    __syncthreads();

    // 4. Block-16 parallel lower-triangular inversion of A -> T_inv.
    if (warp < 3) {
        const int base = warp * 16;
        const int col  = lane;
        for (int row = 1; row < 16; ++row) {
            float inv_v = 0.0F;
            if (col < row) {
                float sum = sm.A[(base + row) * kAStride + base + col];
                for (int p = col + 1; p < row; ++p) {
                    sum = fmaf(sm.A[(base + row) * kAStride + base + p],
                               sm.A[(base + p) * kAStride + base + col], sum);
                }
                inv_v = -sum;
            }
            __syncwarp();
            if (col < row) { sm.A[(base + row) * kAStride + base + col] = inv_v; }
            __syncwarp();
        }
    }
    __syncthreads();

    if (warp < 2) {
        mma_16x8_k16_tf32_wy(&sm.A[16 * kAStride + 0], kAStride, &sm.A[0 * kAStride + 0], kAStride,
                             &sm.inv.B[0 * kVStride + 0], kVStride, warp, g, t4, 1.0F, false);
    } else if (warp < 4) {
        mma_16x8_k16_tf32_wy(&sm.A[32 * kAStride + 16], kAStride, &sm.A[16 * kAStride + 16], kAStride,
                             &sm.inv.B[16 * kVStride + 0], kVStride, warp - 2, g, t4, 1.0F, false);
    } else if (warp < 6) {
        mma_16x8_k16_tf32_wy(&sm.A[32 * kAStride + 0], kAStride, &sm.A[0 * kAStride + 0], kAStride,
                             &sm.inv.C[0 * kVStride + 0], kVStride, warp - 4, g, t4, 1.0F, false);
    }
    __syncthreads();

    if (warp < 2) {
        mma_16x8_k16_tf32_wy(&sm.A[16 * kAStride + 16], kAStride, &sm.inv.B[0 * kVStride + 0], kVStride,
                             &sm.A[16 * kAStride + 0], kAStride, warp, g, t4, -1.0F, false);
    } else if (warp < 4) {
        mma_16x8_k16_tf32_wy(&sm.A[32 * kAStride + 32], kAStride, &sm.inv.B[16 * kVStride + 0], kVStride,
                             &sm.inv.B[32 * kVStride + 0], kVStride, warp - 2, g, t4, -1.0F, false);
    }
    __syncthreads();

    if (warp < 2) {
        mma_16x8_k16_tf32_wy(&sm.A[32 * kAStride + 16], kAStride, &sm.A[16 * kAStride + 0], kAStride,
                             &sm.inv.C[0 * kVStride + 0], kVStride, warp, g, t4, 1.0F, true);
    }
    __syncthreads();

    if (warp < 2) {
        mma_16x8_k16_tf32_wy(&sm.A[32 * kAStride + 32], kAStride, &sm.inv.C[0 * kVStride + 0], kVStride,
                             &sm.A[32 * kAStride + 0], kAStride, warp, g, t4, -1.0F, false);
    }
    {
        const int r = tid >> 4;
        const int c = tid & 15;
        sm.A[(32 + r) * kAStride + 16 + c] = sm.inv.B[(32 + r) * kVStride + c];
    }
    __syncthreads();

    // 5. Convert T_inv -> T_bf16[48, 56] and load beta * V -> V_sc[48, 72].
    for (int i = tid; i < kChunkSteps * kChunkSteps; i += kThreads) {
        const int r = i / kChunkSteps;
        const int c = i - r * kChunkSteps;
        sm.wy.T_bf16[r * 56 + c] = __float2bfloat16_rn(sm.A[r * kAStride + c]);
    }
    for (int i = tid; i < kChunkSteps * 8; i += kThreads) {
        const int r  = i >> 3;
        const int c8 = (i & 7) << 3;
        if (r < chunk_steps) {
            const int tok = chunk_start + (r / kHouseholders);
            const int j   = r % kHouseholders;
            const std::int64_t kv_slot =
                (static_cast<std::int64_t>(tok) * heads + h) * kHouseholders + j;
            uint4 raw;
            if constexpr (kFusedConv) {
                const std::int64_t v_w =
                    static_cast<std::int64_t>(heads) * kHouseholders * kValueDim;
                const std::int64_t ch =
                    (static_cast<std::int64_t>(h) * kHouseholders + j) * kValueDim + c8;
                const uint2 r0 = gdp_conv_detail::load_conv4_bf16x4(v, v_state, v_conv_w, v_w,
                                                                    tok_offset + tok, ch);
                const uint2 r1 = gdp_conv_detail::load_conv4_bf16x4(v, v_state, v_conv_w, v_w,
                                                                    tok_offset + tok, ch + 4);
                raw = make_uint4(r0.x, r0.y, r1.x, r1.y);
            } else {
                raw = *reinterpret_cast<const uint4*>(v + kv_slot * kValueDim + c8);
            }
            const float bv         = sm.beta[r];
            const unsigned ws4[4]  = {raw.x, raw.y, raw.z, raw.w};
            unsigned out4[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws4[p]));
                const __nv_bfloat162 bp = __floats2bfloat162_rn(f.x * bv, f.y * bv);
                out4[p] = *reinterpret_cast<const unsigned*>(&bp);
            }
            *reinterpret_cast<uint4*>(&sm.wy.V_sc[r * 72 + c8]) =
                make_uint4(out4[0], out4[1], out4[2], out4[3]);
        } else {
            *reinterpret_cast<uint4*>(&sm.wy.V_sc[r * 72 + c8]) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    __syncthreads();

    // 6. U_v[48, 64] = T_bf16 @ V_sc AND QK[16, 48] = exp(G[3r+2] - G[c]) * (Q @ K^T).
    for (int tile = warp; tile < 24; tile += 8) {
        const int mt      = tile >> 3;
        const int nt      = tile & 7;
        const int r0      = mt * 16 + g;
        const int r1      = r0 + 8;
        const int c0      = nt * 8 + 2 * t4;
        const int k_limit = (mt + 1) * 16;
        float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
        for (int ks = 0; ks < k_limit; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_wy(a0, a1, a2, a3, &sm.wy.T_bf16[(mt * 16 + a_row_off) * 56 + ks + a_col_off]);
            ldmatrix_x2_trans_wy(b0, b1, &sm.wy.V_sc[(ks + a_row_off) * 72 + nt * 8]);
            mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }
        *reinterpret_cast<__nv_bfloat162*>(&ws->U_v[r0 * kValueDim + c0]) = __floats2bfloat162_rn(acc0, acc1);
        *reinterpret_cast<__nv_bfloat162*>(&ws->U_v[r1 * kValueDim + c0]) = __floats2bfloat162_rn(acc2, acc3);
    }

    if (warp < 6) {
        const int nt = warp;
        const int r0 = g;
        const int r1 = g + 8;
        const int c0 = nt * 8 + 2 * t4;
        const int c1 = c0 + 1;
        float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
#pragma unroll
        for (int ks = 0; ks < kQkDim; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_wy(a0, a1, a2, a3, &sm.Q[a_row_off * kKStride + ks + a_col_off]);
            ldmatrix_x2_wy(b0, b1, &sm.K[(nt * 8 + b_row_off) * kKStride + ks + b_col_off]);
            mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }
        const auto qk_val = [&](int r, int c, float d) {
            const int lim = 3 * r + 2;
            return (c <= lim) ? (expf(sm.G[lim] - sm.G[c]) * d) : 0.0F;
        };
        *reinterpret_cast<__nv_bfloat162*>(&ws->QK[r0 * kChunkSteps + c0]) =
            __floats2bfloat162_rn(qk_val(r0, c0, acc0), qk_val(r0, c1, acc1));
        *reinterpret_cast<__nv_bfloat162*>(&ws->QK[r1 * kChunkSteps + c0]) =
            __floats2bfloat162_rn(qk_val(r1, c0, acc2), qk_val(r1, c1, acc3));
    }
    __syncthreads();

    // 7. Scale sm.K in-place by beta[r] * exp(G[r]), then W_k[48, 128] = T_bf16 @ K_scaled.
    for (int i = tid; i < kChunkSteps * 16; i += kThreads) {
        const int r           = i >> 4;
        const int c8          = (i & 15) << 3;
        const float sc        = sm.beta[r] * expf(sm.G[r]);
        const uint4 raw       = *reinterpret_cast<const uint4*>(&sm.K[r * kKStride + c8]);
        const unsigned ws4[4] = {raw.x, raw.y, raw.z, raw.w};
        unsigned out4[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws4[p]));
            const __nv_bfloat162 bp = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            out4[p] = *reinterpret_cast<const unsigned*>(&bp);
        }
        *reinterpret_cast<uint4*>(&sm.K[r * kKStride + c8]) =
            make_uint4(out4[0], out4[1], out4[2], out4[3]);
    }
    __syncthreads();

    for (int tile = warp; tile < 48; tile += 8) {
        const int mt      = tile >> 4;
        const int nt      = tile & 15;
        const int r0      = mt * 16 + g;
        const int r1      = r0 + 8;
        const int c0      = nt * 8 + 2 * t4;
        const int k_limit = (mt + 1) * 16;
        float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
        for (int ks = 0; ks < k_limit; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            ldmatrix_x4_wy(a0, a1, a2, a3, &sm.wy.T_bf16[(mt * 16 + a_row_off) * 56 + ks + a_col_off]);
            ldmatrix_x2_trans_wy(b0, b1, &sm.K[(ks + a_row_off) * kKStride + nt * 8]);
            mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }
        *reinterpret_cast<__nv_bfloat162*>(&ws->W_k[r0 * kQkDim + c0]) = __floats2bfloat162_rn(acc0, acc1);
        *reinterpret_cast<__nv_bfloat162*>(&ws->W_k[r1 * kQkDim + c0]) = __floats2bfloat162_rn(acc2, acc3);
    }
}

__global__ void __launch_bounds__(gdp_wy48_detail::kThreads, 2)
    gdp_wy48_scan_kernel(const gdp_wy48_detail::Wy48ChunkEntry* __restrict__ ws_all,
                         const float* __restrict__ state_in,
                         float* __restrict__ state_out,
                         __nv_bfloat16* __restrict__ core_out,
                         std::int32_t heads, std::int32_t tokens, std::int32_t num_chunks,
                         float q_scale) {
    using namespace gdp_wy48_detail;
    extern __shared__ unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<Wy48ScanShared*>(smem_raw);

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t4        = lane & 3;
    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) * 8;
    const int b_row_off = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 8;

    const int h       = static_cast<int>(blockIdx.x);
    const int v_slice = static_cast<int>(blockIdx.y);
    const int v_off   = v_slice * kValueSlice;

    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kValueDim + v_off) * kQkDim;
    for (int i = tid; i < kValueSlice * kQkDim; i += kThreads) {
        const int r    = i >> 7;
        const int c    = i & 127;
        const float sv = state_in[state_base + i];
        sm.S[r * kSStride + c]      = sv;
        sm.S_bf16[r * kKStride + c] = __float2bfloat16_rn(sv);
    }
    __syncthreads();

    const Wy48ChunkEntry* ws_base = ws_all + static_cast<std::int64_t>(h) * num_chunks;
    for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int chunk_start   = chunk_idx * kChunkTokens;
        const int chunk_len     = min(kChunkTokens, tokens - chunk_start);
        const Wy48ChunkEntry* ws = ws_base + chunk_idx;

        for (int i = tid; i < kChunkSteps * 16; i += kThreads) {
            const int r  = i >> 4;
            const int c8 = (i & 15) << 3;
            *reinterpret_cast<uint4*>(&sm.WK_or_K[r * kKStride + c8]) =
                *reinterpret_cast<const uint4*>(&ws->W_k[r * kQkDim + c8]);
        }
        {
            const int r  = tid >> 4;
            const int c8 = (tid & 15) << 3;
            *reinterpret_cast<uint4*>(&sm.Q[r * kKStride + c8]) =
                *reinterpret_cast<const uint4*>(&ws->Q_norm[r * kQkDim + c8]);
        }
        if (tid < kChunkTokens * 6) {
            const int r  = tid / 6;
            const int c8 = (tid - r * 6) << 3;
            *reinterpret_cast<uint4*>(&sm.QK[r * 56 + c8]) =
                *reinterpret_cast<const uint4*>(&ws->QK[r * kChunkSteps + c8]);
        }
        if (tid < kChunkSteps) { sm.G[tid] = ws->G[tid]; }
        __syncthreads();

        const float g_end = sm.G[kChunkSteps - 1];
        if (warp < 6) {
            const int mt = warp >> 1;
            const int nt = warp & 1;
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + 2 * t4;
            const int c1 = c0 + 1;
            float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
#pragma unroll
            for (int ks = 0; ks < kQkDim; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_wy(a0, a1, a2, a3, &sm.WK_or_K[(mt * 16 + a_row_off) * kKStride + ks + a_col_off]);
                ldmatrix_x2_wy(b0, b1, &sm.S_bf16[(nt * 8 + b_row_off) * kKStride + ks + b_col_off]);
                mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const float dec0 = expf(g_end - sm.G[r0]);
            const float dec1 = expf(g_end - sm.G[r1]);
            const float d00  = __bfloat162float(ws->U_v[r0 * kValueDim + v_off + c0]) - acc0;
            const float d01  = __bfloat162float(ws->U_v[r0 * kValueDim + v_off + c1]) - acc1;
            const float d10  = __bfloat162float(ws->U_v[r1 * kValueDim + v_off + c0]) - acc2;
            const float d11  = __bfloat162float(ws->U_v[r1 * kValueDim + v_off + c1]) - acc3;
            sm.Delta[r0 * 24 + c0]  = __float2bfloat16_rn(d00);
            sm.Delta[r0 * 24 + c1]  = __float2bfloat16_rn(d01);
            sm.Delta[r1 * 24 + c0]  = __float2bfloat16_rn(d10);
            sm.Delta[r1 * 24 + c1]  = __float2bfloat16_rn(d11);
            sm.DeltaT[c0 * 56 + r0] = __float2bfloat16_rn(d00 * dec0);
            sm.DeltaT[c1 * 56 + r0] = __float2bfloat16_rn(d01 * dec0);
            sm.DeltaT[c0 * 56 + r1] = __float2bfloat16_rn(d10 * dec1);
            sm.DeltaT[c1 * 56 + r1] = __float2bfloat16_rn(d11 * dec1);
        } else {
            const int nt = warp - 6;
            const int r0 = g;
            const int r1 = g + 8;
            const int c0 = nt * 8 + 2 * t4;
            const int c1 = c0 + 1;
            float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
#pragma unroll
            for (int ks = 0; ks < kQkDim; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_wy(a0, a1, a2, a3, &sm.Q[a_row_off * kKStride + ks + a_col_off]);
                ldmatrix_x2_wy(b0, b1, &sm.S_bf16[(nt * 8 + b_row_off) * kKStride + ks + b_col_off]);
                mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const float dec0          = expf(sm.G[3 * r0 + 2]);
            const float dec1          = expf(sm.G[3 * r1 + 2]);
            sm.QS[r0 * kVStride + c0] = acc0 * dec0;
            sm.QS[r0 * kVStride + c1] = acc1 * dec0;
            sm.QS[r1 * kVStride + c0] = acc2 * dec1;
            sm.QS[r1 * kVStride + c1] = acc3 * dec1;
        }
        __syncthreads();

        for (int i = tid; i < kChunkSteps * 16; i += kThreads) {
            const int r  = i >> 4;
            const int c8 = (i & 15) << 3;
            *reinterpret_cast<uint4*>(&sm.WK_or_K[r * kKStride + c8]) =
                *reinterpret_cast<const uint4*>(&ws->K_norm[r * kQkDim + c8]);
        }
        __syncthreads();

        if (warp < 2 && core_out != nullptr) {
            const int nt = warp;
            const int r0 = g;
            const int r1 = g + 8;
            const int c0 = nt * 8 + 2 * t4;
            float acc0   = sm.QS[r0 * kVStride + c0];
            float acc1   = sm.QS[r0 * kVStride + c0 + 1];
            float acc2   = sm.QS[r1 * kVStride + c0];
            float acc3   = sm.QS[r1 * kVStride + c0 + 1];
#pragma unroll
            for (int ks = 0; ks < kChunkSteps; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_wy(a0, a1, a2, a3, &sm.QK[a_row_off * 56 + ks + a_col_off]);
                ldmatrix_x2_trans_wy(b0, b1, &sm.Delta[(ks + a_row_off) * 24 + nt * 8]);
                mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            if (r0 < chunk_len) {
                const std::int64_t o0 =
                    (static_cast<std::int64_t>(chunk_start + r0) * heads + h) * kValueDim + v_off;
                *reinterpret_cast<__nv_bfloat162*>(&core_out[o0 + c0]) =
                    __floats2bfloat162_rn(acc0 * q_scale, acc1 * q_scale);
            }
            if (r1 < chunk_len) {
                const std::int64_t o1 =
                    (static_cast<std::int64_t>(chunk_start + r1) * heads + h) * kValueDim + v_off;
                *reinterpret_cast<__nv_bfloat162*>(&core_out[o1 + c0]) =
                    __floats2bfloat162_rn(acc2 * q_scale, acc3 * q_scale);
            }
        }

        const float alpha_end = expf(g_end);
        for (int nt = warp; nt < 16; nt += 8) {
            const int r0 = g;
            const int r1 = g + 8;
            const int c0 = nt * 8 + 2 * t4;
            const int c1 = c0 + 1;
            float acc0   = alpha_end * sm.S[r0 * kSStride + c0];
            float acc1   = alpha_end * sm.S[r0 * kSStride + c1];
            float acc2   = alpha_end * sm.S[r1 * kSStride + c0];
            float acc3   = alpha_end * sm.S[r1 * kSStride + c1];
#pragma unroll
            for (int ks = 0; ks < kChunkSteps; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_wy(a0, a1, a2, a3, &sm.DeltaT[a_row_off * 56 + ks + a_col_off]);
                ldmatrix_x2_trans_wy(b0, b1, &sm.WK_or_K[(ks + a_row_off) * kKStride + nt * 8]);
                mma_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            sm.S[r0 * kSStride + c0]      = acc0;
            sm.S[r0 * kSStride + c1]      = acc1;
            sm.S[r1 * kSStride + c0]      = acc2;
            sm.S[r1 * kSStride + c1]      = acc3;
            sm.S_bf16[r0 * kKStride + c0] = __float2bfloat16_rn(acc0);
            sm.S_bf16[r0 * kKStride + c1] = __float2bfloat16_rn(acc1);
            sm.S_bf16[r1 * kKStride + c0] = __float2bfloat16_rn(acc2);
            sm.S_bf16[r1 * kKStride + c1] = __float2bfloat16_rn(acc3);
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        for (int i = tid; i < kValueSlice * kQkDim; i += kThreads) {
            const int r = i >> 7;
            const int c = i & 127;
            state_out[state_base + i] = sm.S[r * kSStride + c];
        }
    }
}

} // namespace infernix::ops
