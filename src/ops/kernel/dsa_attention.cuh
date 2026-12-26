#pragma once

// infernix::ops - NemoChonk DSA sparse MQA attention kernel (K and V are separate tensors).

#include "infernix/ops/dsa_attention.h"
#include "ops/linear/fp8/fp8_a16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops {

namespace dsa_fp8_detail {

__device__ __forceinline__ uint4 unpack_fp8x8_to_bf16x8(uint2 packed) {
    return make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(packed.x & 0xFFFFU),
                      detail::fp8_e4m3x2_to_bf16x2_bits(packed.x >> 16),
                      detail::fp8_e4m3x2_to_bf16x2_bits(packed.y & 0xFFFFU),
                      detail::fp8_e4m3x2_to_bf16x2_bits(packed.y >> 16));
}

__device__ __forceinline__ float decode_fp8_e4m3(std::uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = code;
    return static_cast<float>(f);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

template <bool kFp8>
__device__ __forceinline__ void copy_or_quant_row_warp(const __nv_bfloat16* __restrict__ row_in,
                                                       void* __restrict__ row_out_raw,
                                                       float* __restrict__ scale_out,
                                                       std::int32_t d, std::int32_t lane) {
    const std::int32_t n8 = d >> 3;
    const uint4* src4     = reinterpret_cast<const uint4*>(row_in);
    if constexpr (!kFp8) {
        uint4* dst4 = reinterpret_cast<uint4*>(row_out_raw);
        for (std::int32_t i = lane; i < n8; i += 32) { dst4[i] = src4[i]; }
    } else {
        float amax = 0.0F;
        for (std::int32_t i = lane; i < n8; i += 32) {
            const uint4 raw          = src4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b2[p]);
                amax           = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        amax              = warp_max(amax);
        const float scale = fmaxf(amax * (1.0F / 448.0F), 1.0e-12F);
        const float inv   = 1.0F / scale;
        if (lane == 0) { *scale_out = scale; }
        uint2* dst2 = reinterpret_cast<uint2*>(row_out_raw);
        for (std::int32_t i = lane; i < n8; i += 32) {
            const uint4 raw          = src4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            std::uint16_t p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(b2[j]);
                p[j] = __nv_cvt_float2_to_fp8x2(make_float2(f.x * inv, f.y * inv),
                                                __NV_SATFINITE, __NV_E4M3);
            }
            dst2[i] = make_uint2(static_cast<std::uint32_t>(p[0]) |
                                     (static_cast<std::uint32_t>(p[1]) << 16),
                                 static_cast<std::uint32_t>(p[2]) |
                                     (static_cast<std::uint32_t>(p[3]) << 16));
        }
    }
}

template <bool kFp8>
__device__ __forceinline__ void layernorm_and_write_row_warp(
    const __nv_bfloat16* __restrict__ row_in, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, float eps, void* __restrict__ row_out_raw,
    float* __restrict__ scale_out, std::int32_t d, std::int32_t lane) {
    // Fast register-resident path for NemoChonk indexer head_dim == 128 (4 elements per lane).
    if (d == 128) {
        const uint2 raw          = *reinterpret_cast<const uint2*>(row_in + lane * 4);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 fx0         = __bfloat1622float2(x2[0]);
        const float2 fx1         = __bfloat1622float2(x2[1]);
        const float mean         = warp_sum(fx0.x + fx0.y + fx1.x + fx1.y) * (1.0F / 128.0F);
        const float d0           = fx0.x - mean;
        const float d1           = fx0.y - mean;
        const float d2           = fx1.x - mean;
        const float d3           = fx1.y - mean;
        const float var          = warp_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0F / 128.0F);
        const float inv_std      = rsqrtf(var + eps);

        const uint2 wr           = *reinterpret_cast<const uint2*>(w + lane * 4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 fw0         = __bfloat1622float2(w2[0]);
        const float2 fw1         = __bfloat1622float2(w2[1]);
        float2 fb0               = make_float2(0.0F, 0.0F);
        float2 fb1               = make_float2(0.0F, 0.0F);
        if (b != nullptr) {
            const uint2 br           = *reinterpret_cast<const uint2*>(b + lane * 4);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&br);
            fb0                      = __bfloat1622float2(b2[0]);
            fb1                      = __bfloat1622float2(b2[1]);
        }
        // Match BF16 LayerNorm semantic boundary before FP8 quantization.
        const __nv_bfloat162 y0b =
            __floats2bfloat162_rn(fmaf(d0 * inv_std, fw0.x, fb0.x), fmaf(d1 * inv_std, fw0.y, fb0.y));
        const __nv_bfloat162 y1b =
            __floats2bfloat162_rn(fmaf(d2 * inv_std, fw1.x, fb1.x), fmaf(d3 * inv_std, fw1.y, fb1.y));
        if constexpr (!kFp8) {
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(row_out_raw) + lane * 4) =
                make_uint2(*reinterpret_cast<const unsigned*>(&y0b),
                           *reinterpret_cast<const unsigned*>(&y1b));
        } else {
            const float2 y0   = __bfloat1622float2(y0b);
            const float2 y1   = __bfloat1622float2(y1b);
            float amax        = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y1.x), fabsf(y1.y)));
            amax              = warp_max(amax);
            const float scale = fmaxf(amax * (1.0F / 448.0F), 1.0e-12F);
            const float inv   = 1.0F / scale;
            if (lane == 0) { *scale_out = scale; }
            const std::uint16_t p0 =
                __nv_cvt_float2_to_fp8x2(make_float2(y0.x * inv, y0.y * inv), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p1 =
                __nv_cvt_float2_to_fp8x2(make_float2(y1.x * inv, y1.y * inv), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(row_out_raw) + lane * 4) =
                static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
        }
        return;
    }

    // General D != 128 path (two-pass over row_in).
    float sum = 0.0F;
    for (std::int32_t i = lane; i < d; i += 32) { sum += __bfloat162float(row_in[i]); }
    const float mean = warp_sum(sum) / static_cast<float>(d);
    float sq = 0.0F;
    for (std::int32_t i = lane; i < d; i += 32) {
        const float df = __bfloat162float(row_in[i]) - mean;
        sq += df * df;
    }
    const float inv_std = rsqrtf(warp_sum(sq) / static_cast<float>(d) + eps);
    if constexpr (!kFp8) {
        auto* dst = static_cast<__nv_bfloat16*>(row_out_raw);
        for (std::int32_t i = lane; i < d; i += 32) {
            const float df = __bfloat162float(row_in[i]) - mean;
            const float bv = b != nullptr ? __bfloat162float(b[i]) : 0.0F;
            dst[i]         = __float2bfloat16_rn(fmaf(df * inv_std, __bfloat162float(w[i]), bv));
        }
    } else {
        float amax = 0.0F;
        for (std::int32_t i = lane; i < d; i += 32) {
            const float df = __bfloat162float(row_in[i]) - mean;
            const float bv = b != nullptr ? __bfloat162float(b[i]) : 0.0F;
            const float yv = __bfloat162float(
                __float2bfloat16_rn(fmaf(df * inv_std, __bfloat162float(w[i]), bv)));
            amax = fmaxf(amax, fabsf(yv));
        }
        amax              = warp_max(amax);
        const float scale = fmaxf(amax * (1.0F / 448.0F), 1.0e-12F);
        const float inv   = 1.0F / scale;
        if (lane == 0) { *scale_out = scale; }
        auto* dst = static_cast<std::uint8_t*>(row_out_raw);
        for (std::int32_t i = lane; i < d; i += 32) {
            const float df = __bfloat162float(row_in[i]) - mean;
            const float bv = b != nullptr ? __bfloat162float(b[i]) : 0.0F;
            const float yv = __bfloat162float(
                __float2bfloat16_rn(fmaf(df * inv_std, __bfloat162float(w[i]), bv)));
            dst[i] = __nv_cvt_float_to_fp8(yv * inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

} // namespace dsa_fp8_detail

// Fused prefill/MTP single-launch K/V/IK append (with optional fused LayerNorm on IK).
template <bool kFp8Kv, bool kFp8Ik>
__global__ void __launch_bounds__(256)
    dsa_append_kvi_fused_kernel(const __nv_bfloat16* __restrict__ k_src,
                                const __nv_bfloat16* __restrict__ v_src,
                                const __nv_bfloat16* __restrict__ ik_src,
                                const __nv_bfloat16* __restrict__ ik_w,
                                const __nv_bfloat16* __restrict__ ik_b, float eps,
                                void* __restrict__ k_dst, void* __restrict__ v_dst,
                                void* __restrict__ ik_dst, float* __restrict__ ks_dst,
                                float* __restrict__ vs_dst, float* __restrict__ iks_dst,
                                std::int32_t kd, std::int32_t id, std::int32_t rows) {
    const std::int32_t warp  = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane  = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t r     = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    const std::int32_t which = static_cast<std::int32_t>(blockIdx.y);
    if (r >= rows) return;

    if (which == 0) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            k_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(k_dst) + static_cast<std::size_t>(r) * row_bytes,
            kFp8Kv ? (ks_dst + r) : nullptr, kd, lane);
    } else if (which == 1) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            v_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(v_dst) + static_cast<std::size_t>(r) * row_bytes,
            kFp8Kv ? (vs_dst + r) : nullptr, kd, lane);
    } else {
        const std::size_t row_bytes = static_cast<std::size_t>(id) * (kFp8Ik ? 1U : 2U);
        void* dst_row = static_cast<std::uint8_t*>(ik_dst) + static_cast<std::size_t>(r) * row_bytes;
        if (ik_w != nullptr) {
            dsa_fp8_detail::layernorm_and_write_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, ik_w, ik_b, eps, dst_row,
                kFp8Ik ? (iks_dst + r) : nullptr, id, lane);
        } else {
            dsa_fp8_detail::copy_or_quant_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, dst_row,
                kFp8Ik ? (iks_dst + r) : nullptr, id, lane);
        }
    }
}

// Fused multi-lane batched decode K/V/IK append (1 launch across all B <= 8 lanes per DSA layer).
template <bool kFp8Kv, bool kFp8Ik>
__global__ void __launch_bounds__(256)
    dsa_batch_append_kvi_kernel(const __nv_bfloat16* __restrict__ k_src,
                                const __nv_bfloat16* __restrict__ v_src,
                                const __nv_bfloat16* __restrict__ ik_src,
                                const __nv_bfloat16* __restrict__ ik_w,
                                const __nv_bfloat16* __restrict__ ik_b, float eps,
                                DsaBatchCacheTargets targets, std::int32_t lanes,
                                std::int32_t tokens_per_lane, std::int32_t kd, std::int32_t id) {
    const std::int32_t warp  = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane  = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t r     = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    const std::int32_t which = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t total = lanes * tokens_per_lane;
    if (r >= total) return;
    const std::int32_t b  = r / tokens_per_lane;
    const std::int32_t lt = r - b * tokens_per_lane;

    if (which == 0) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            k_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(targets.k_dst[b]) + static_cast<std::size_t>(lt) * row_bytes,
            kFp8Kv ? (targets.ks_dst[b] + lt) : nullptr, kd, lane);
    } else if (which == 1) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            v_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(targets.v_dst[b]) + static_cast<std::size_t>(lt) * row_bytes,
            kFp8Kv ? (targets.vs_dst[b] + lt) : nullptr, kd, lane);
    } else {
        const std::size_t row_bytes = static_cast<std::size_t>(id) * (kFp8Ik ? 1U : 2U);
        void* dst_row =
            static_cast<std::uint8_t*>(targets.ik_dst[b]) + static_cast<std::size_t>(lt) * row_bytes;
        if (ik_w != nullptr) {
            dsa_fp8_detail::layernorm_and_write_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, ik_w, ik_b, eps, dst_row,
                kFp8Ik ? (targets.iks_dst[b] + lt) : nullptr, id, lane);
        } else {
            dsa_fp8_detail::copy_or_quant_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, dst_row,
                kFp8Ik ? (targets.iks_dst[b] + lt) : nullptr, id, lane);
        }
    }
}

// Device-descriptor variant of `dsa_batch_append_kvi_kernel` for monolithic CUDA Graph capture.
template <bool kFp8Kv, bool kFp8Ik>
__global__ void __launch_bounds__(256)
    dsa_batch_append_kvi_device_kernel(const __nv_bfloat16* __restrict__ k_src,
                                       const __nv_bfloat16* __restrict__ v_src,
                                       const __nv_bfloat16* __restrict__ ik_src,
                                       const __nv_bfloat16* __restrict__ ik_w,
                                       const __nv_bfloat16* __restrict__ ik_b, float eps,
                                       const DsaGraphLayerDesc* __restrict__ desc,
                                       std::int32_t lanes, std::int32_t tokens_per_lane,
                                       std::int32_t kd, std::int32_t id) {
    const std::int32_t warp  = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane  = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t r     = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    const std::int32_t which = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t total = lanes * tokens_per_lane;
    if (r >= total) return;
    const std::int32_t b   = r / tokens_per_lane;
    const std::int32_t lt  = r - b * tokens_per_lane;
    const std::int32_t pos = desc->start_pos[b] + lt;

    if (which == 0) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            k_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(desc->k_ptr[b]) + static_cast<std::size_t>(pos) * row_bytes,
            kFp8Kv ? (desc->ks_ptr[b] + pos) : nullptr, kd, lane);
    } else if (which == 1) {
        const std::size_t row_bytes = static_cast<std::size_t>(kd) * (kFp8Kv ? 1U : 2U);
        dsa_fp8_detail::copy_or_quant_row_warp<kFp8Kv>(
            v_src + static_cast<std::int64_t>(r) * kd,
            static_cast<std::uint8_t*>(desc->v_ptr[b]) + static_cast<std::size_t>(pos) * row_bytes,
            kFp8Kv ? (desc->vs_ptr[b] + pos) : nullptr, kd, lane);
    } else {
        const std::size_t row_bytes = static_cast<std::size_t>(id) * (kFp8Ik ? 1U : 2U);
        void* dst_row =
            static_cast<std::uint8_t*>(desc->ik_ptr[b]) + static_cast<std::size_t>(pos) * row_bytes;
        if (ik_w != nullptr) {
            dsa_fp8_detail::layernorm_and_write_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, ik_w, ik_b, eps, dst_row,
                kFp8Ik ? (desc->iks_ptr[b] + pos) : nullptr, id, lane);
        } else {
            dsa_fp8_detail::copy_or_quant_row_warp<kFp8Ik>(
                ik_src + static_cast<std::int64_t>(r) * id, dst_row,
                kFp8Ik ? (desc->iks_ptr[b] + pos) : nullptr, id, lane);
        }
    }
}

// Row-wise BF16 [D, rows] -> FP8 E4M3FN [D, rows] + FP32 scales [rows].
// 8 warps/block (1 warp per row); coalesced uint4 BF16 reads and uint2 FP8 writes.
template <bool kAligned>
__global__ void __launch_bounds__(256)
    dsa_quantize_fp8_rows_kernel(const __nv_bfloat16* __restrict__ src,
                                 std::uint8_t* __restrict__ dst_fp8,
                                 float* __restrict__ dst_scales, std::int32_t d,
                                 std::int32_t rows) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t r    = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    if (r >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<std::int64_t>(r) * d;
    std::uint8_t* row_out       = dst_fp8 + static_cast<std::int64_t>(r) * d;

    float amax = 0.0F;
    if constexpr (kAligned) {
        const std::int32_t n8 = d >> 3;
        const uint4* src4     = reinterpret_cast<const uint4*>(row_in);
        for (std::int32_t i = lane; i < n8; i += 32) {
            const uint4 raw          = src4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b2[p]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (std::int32_t i = lane; i < d; i += 32) {
            amax = fmaxf(amax, fabsf(__bfloat162float(row_in[i])));
        }
    }
    amax              = dsa_fp8_detail::warp_max(amax);
    const float scale = fmaxf(amax * (1.0F / 448.0F), 1.0e-12F);
    const float inv   = 1.0F / scale;
    if (lane == 0) { dst_scales[r] = scale; }

    if constexpr (kAligned) {
        const std::int32_t n8 = d >> 3;
        const uint4* src4     = reinterpret_cast<const uint4*>(row_in);
        uint2* dst2           = reinterpret_cast<uint2*>(row_out);
        for (std::int32_t i = lane; i < n8; i += 32) {
            const uint4 raw          = src4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            std::uint16_t p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(b2[j]);
                p[j] = __nv_cvt_float2_to_fp8x2(make_float2(f.x * inv, f.y * inv),
                                                __NV_SATFINITE, __NV_E4M3);
            }
            dst2[i] = make_uint2(static_cast<std::uint32_t>(p[0]) |
                                     (static_cast<std::uint32_t>(p[1]) << 16),
                                 static_cast<std::uint32_t>(p[2]) |
                                     (static_cast<std::uint32_t>(p[3]) << 16));
        }
    } else {
        for (std::int32_t i = lane; i < d; i += 32) {
            const float v = __bfloat162float(row_in[i]) * inv;
            row_out[i]    = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

__global__ void __launch_bounds__(32)
    dsa_mask_indexer_scores_tree_kernel(float* __restrict__ scores,
                                        const std::int32_t* __restrict__ tree_masks,
                                        std::int32_t n, std::int32_t start_position,
                                        std::int32_t width) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t c = static_cast<std::int32_t>(threadIdx.x);
    if (t >= width || c >= width) return;
    const std::int32_t col = start_position + c;
    if (col < 0 || col >= n) return;
    const std::uint32_t mask = static_cast<std::uint32_t>(tree_masks[t]);
    if (((mask >> c) & 1U) == 0U) {
        scores[static_cast<std::int64_t>(t) * n + col] = __int_as_float(0x7fc00000);
    }
}

__global__ void __launch_bounds__(64)
    dsa_compact_tree_kv_kernel(DsaCompactTreeTargets targets, std::int32_t start_position,
                               std::int32_t kd, std::int32_t id, bool fp8_kv, bool fp8_ik,
                               const std::int32_t* __restrict__ accepted_path, std::int32_t kept) {
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t which = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);

    void* base           = nullptr;
    float* scales        = nullptr;
    std::size_t row_bytes = 0;
    if (which == 0) {
        base      = targets.k_base[layer];
        scales    = fp8_kv ? targets.ks_base[layer] : nullptr;
        row_bytes = static_cast<std::size_t>(kd) * (fp8_kv ? 1U : 2U);
    } else if (which == 1) {
        base      = targets.v_base[layer];
        scales    = fp8_kv ? targets.vs_base[layer] : nullptr;
        row_bytes = static_cast<std::size_t>(kd) * (fp8_kv ? 1U : 2U);
    } else {
        base      = targets.ik_base[layer];
        scales    = fp8_ik ? targets.iks_base[layer] : nullptr;
        row_bytes = static_cast<std::size_t>(id) * (fp8_ik ? 1U : 2U);
    }
    if (base == nullptr) return;

    // Compact strictly increasing accepted_path[step] -> step in ascending order within one CTA
    // per (layer, buffer) so in-place copies (e.g. accepted_path = [0, 2, 3]) never WAR-race.
    for (std::int32_t step = 1; step < kept; ++step) {
        const std::int32_t src_col = accepted_path[step];
        if (src_col != step && src_col >= 0) {
            const std::int64_t src_pos = static_cast<std::int64_t>(start_position) + src_col;
            const std::int64_t dst_pos = static_cast<std::int64_t>(start_position) + step;
            const std::uint8_t* src_row =
                static_cast<const std::uint8_t*>(base) + src_pos * row_bytes;
            std::uint8_t* dst_row = static_cast<std::uint8_t*>(base) + dst_pos * row_bytes;
            if ((row_bytes & 15U) == 0U) {
                const std::size_t n16 = row_bytes >> 4;
                const auto* s16       = reinterpret_cast<const uint4*>(src_row);
                auto* d16             = reinterpret_cast<uint4*>(dst_row);
                for (std::size_t i = static_cast<std::size_t>(tid); i < n16; i += 64U) {
                    d16[i] = s16[i];
                }
            } else {
                for (std::size_t i = static_cast<std::size_t>(tid); i < row_bytes; i += 64U) {
                    dst_row[i] = src_row[i];
                }
            }
            if (tid == 0 && scales != nullptr) { scales[dst_pos] = scales[src_pos]; }
        }
        __syncthreads();
    }
}

template <int kThreads, bool kFp8Kv = false>
__global__ void dsa_attention_kernel(const __nv_bfloat16* __restrict__ q,
                                     const void* __restrict__ k_raw,
                                     const void* __restrict__ v_raw,
                                     const float* __restrict__ k_scales,
                                     const float* __restrict__ v_scales,
                                     const std::int32_t* __restrict__ idx,
                                     std::int32_t start_position,
                                     __nv_bfloat16* __restrict__ out, std::int32_t d,
                                     std::int32_t heads, std::int32_t tokens, std::int32_t n,
                                     std::int32_t topk, float scale,
                                     const std::int32_t* __restrict__ tree_masks = nullptr) {
    extern __shared__ float scores[];
    __shared__ float scratch[32];
    const std::int32_t t = blockIdx.x;
    const std::int32_t h = blockIdx.y;
    const std::int32_t* ids = idx != nullptr ? idx + static_cast<std::int64_t>(t) * topk : nullptr;
    const std::int32_t causal_len = min(n, start_position + t + 1);
    const __nv_bfloat16* qp = q + static_cast<std::int64_t>(h) * d + static_cast<std::int64_t>(t) * heads * d;

    // Pass 1: scores.
    const std::uint32_t t_mask =
        tree_masks != nullptr ? static_cast<std::uint32_t>(tree_masks[t]) : 0xFFFFFFFFU;
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) {
        std::int32_t id = ids != nullptr ? ids[j] : (j < causal_len ? j : -1);
        if (tree_masks != nullptr && id >= start_position) {
            const std::int32_t rel = id - start_position;
            if (rel >= 32 || (((t_mask >> rel) & 1U) == 0U)) { id = -1; }
        }
        if (id < 0 || id >= n) {
            scores[j] = -3.402823e38F;
            continue;
        }
        float acc = 0.0F;
        if constexpr (kFp8Kv) {
            const std::uint8_t* kp = static_cast<const std::uint8_t*>(k_raw) + static_cast<std::int64_t>(id) * d;
            for (std::int32_t i = 0; i < d; ++i) {
                acc = fmaf(__bfloat162float(qp[i]), dsa_fp8_detail::decode_fp8_e4m3(kp[i]), acc);
            }
            scores[j] = (scale * k_scales[id]) * acc;
        } else {
            const __nv_bfloat16* kp = static_cast<const __nv_bfloat16*>(k_raw) + static_cast<std::int64_t>(id) * d;
            for (std::int32_t i = 0; i < d; ++i) {
                acc = fmaf(__bfloat162float(qp[i]), __bfloat162float(kp[i]), acc);
            }
            scores[j] = scale * acc;
        }
    }
    __syncthreads();
    // Block max.
    float local = -3.402823e38F;
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) local = fmaxf(local, scores[j]);
    for (int offset = 16; offset > 0; offset >>= 1) local = fmaxf(local, __shfl_down_sync(0xFFFFFFFFU, local, offset));
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -3.402823e38F;
        for (int w = 0; w < kThreads / 32; ++w) m = fmaxf(m, scratch[w]);
        scratch[0] = m;
    }
    __syncthreads();
    const float m = scratch[0];

    // Pass 2: probabilities and their sum.
    float local_sum = 0.0F;
    for (std::int32_t j = threadIdx.x; j < topk; j += kThreads) {
        const float s = scores[j];
        const float p = s > -3.0e38F ? expf(s - m) : 0.0F;
        scores[j] = p;
        local_sum += p;
    }
    for (int offset = 16; offset > 0; offset >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFU, local_sum, offset);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) total += scratch[w];
        scratch[0] = total;
    }
    __syncthreads();
    const float l = scratch[0];
    const float inv = l > 0.0F ? 1.0F / l : 0.0F;

    // Pass 3: weighted V sum.
    __nv_bfloat16* op = out + static_cast<std::int64_t>(h) * d + static_cast<std::int64_t>(t) * heads * d;
    for (std::int32_t i = threadIdx.x; i < d; i += kThreads) {
        float acc = 0.0F;
        for (std::int32_t j = 0; j < topk; ++j) {
            std::int32_t id = ids != nullptr ? ids[j] : (j < causal_len ? j : -1);
            if (tree_masks != nullptr && id >= start_position) {
                const std::int32_t rel = id - start_position;
                if (rel >= 32 || (((t_mask >> rel) & 1U) == 0U)) { id = -1; }
            }
            if (id < 0 || id >= n) continue;
            const float p = scores[j];
            if (p == 0.0F) continue;
            if constexpr (kFp8Kv) {
                const auto* vp = static_cast<const std::uint8_t*>(v_raw);
                acc = fmaf(p * v_scales[id],
                           dsa_fp8_detail::decode_fp8_e4m3(vp[static_cast<std::int64_t>(id) * d + i]),
                           acc);
            } else {
                const auto* vp = static_cast<const __nv_bfloat16*>(v_raw);
                acc = fmaf(p, __bfloat162float(vp[static_cast<std::int64_t>(id) * d + i]), acc);
            }
        }
        op[i] = __float2bfloat16_rn(acc * inv);
    }
}

namespace dsa_flash_detail {

constexpr int kD       = 256;
constexpr int kH       = 16;
constexpr int kTileN   = 32;
constexpr int kKvLd    = 264; // 528 B row stride (16B aligned, avoids bank conflict storms)
constexpr int kWarps   = 8;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ std::uint32_t pack2_bf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const std::uint32_t a = __bfloat16_as_ushort(lo);
    const std::uint32_t b = __bfloat16_as_ushort(hi);
    return a | (b << 16);
}

__device__ __forceinline__ std::uint32_t load_bf16x2(const __nv_bfloat16* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ void mma_m16n8k16(float (&c)[4], const std::uint32_t (&a)[4],
                                             std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

} // namespace dsa_flash_detail

// Flash-MQA BF16 Tensor Core kernel specialized for NemoChonk (D=256, H=16).
// One CTA processes all 16 query heads of a single token (or one split-K slice of its keys),
// loading K and V tiles ONCE into shared memory and sharing them across all 16 heads.
template <bool kSplitK, bool kFp8Kv = false, bool kFastExp2 = false>
__global__ void __launch_bounds__(dsa_flash_detail::kThreads)
    dsa_flash_mqa_256x16_kernel(const __nv_bfloat16* __restrict__ q,
                                const void* __restrict__ k_raw,
                                const void* __restrict__ v_raw,
                                const float* __restrict__ k_scales,
                                const float* __restrict__ v_scales,
                                const std::int32_t* __restrict__ idx,
                                std::int32_t start_position,
                                __nv_bfloat16* __restrict__ out,
                                float* __restrict__ part_o,
                                float* __restrict__ part_m,
                                float* __restrict__ part_l,
                                std::int32_t tokens, std::int32_t n,
                                std::int32_t topk, std::int32_t splits,
                                float scale,
                                const std::int32_t* __restrict__ tree_masks = nullptr) {
    using namespace dsa_flash_detail;
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t s_id = kSplitK ? static_cast<std::int32_t>(blockIdx.y) : 0;
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t gid  = lane >> 2;
    const std::int32_t l4   = lane & 3;

    const std::int32_t* ids       = idx != nullptr ? idx + static_cast<std::int64_t>(t) * topk : nullptr;
    const std::int32_t causal_len = min(n, start_position + t + 1);
    const std::int32_t active_k   = ids != nullptr ? topk : causal_len;

    const std::int32_t chunk_k = kSplitK ? (((active_k + splits - 1) / splits + kTileN - 1) / kTileN) * kTileN
                                         : active_k;
    const std::int32_t j_begin = kSplitK ? s_id * chunk_k : 0;
    const std::int32_t j_end   = kSplitK ? min(active_k, j_begin + chunk_k) : active_k;

    __shared__ __align__(16) __nv_bfloat16 smem_q[kH][kKvLd];
    __shared__ __align__(16) __nv_bfloat16 smem_k[kTileN][kKvLd];
    __shared__ __align__(16) __nv_bfloat16 smem_v[kTileN][kKvLd];
    __shared__ float smem_s[kH][kTileN];
    __shared__ float smem_s_hi[kH][kTileN];
    __shared__ __align__(16) __nv_bfloat16 smem_p[kH][kTileN];
    __shared__ std::int32_t s_idx[kTileN];
    __shared__ float s_ks[kTileN];
    __shared__ float s_vs[kTileN];
    __shared__ float s_m[kH];
    __shared__ float s_l[kH];
    __shared__ float s_alpha[kH];

    // Load Q [16, 256] (512 uint4 loads -> 2 per thread).
    const __nv_bfloat16* q_base = q + static_cast<std::int64_t>(t) * kH * kD;
    for (std::int32_t u = tid; u < (kH * kD) / 8; u += kThreads) {
        const std::int32_t r  = u >> 5;
        const std::int32_t c8 = (u & 31) * 8;
        *reinterpret_cast<uint4*>(&smem_q[r][c8]) =
            *reinterpret_cast<const uint4*>(q_base + r * kD + c8);
    }
    if (tid < kH) {
        s_m[tid]     = -3.402823e38F;
        s_l[tid]     = 0.0F;
        s_alpha[tid] = 1.0F;
    }

    float o_acc[4][4] = {};
    __syncthreads();

    const std::uint32_t t_mask =
        tree_masks != nullptr ? static_cast<std::uint32_t>(tree_masks[t]) : 0xFFFFFFFFU;
    for (std::int32_t j0 = j_begin; j0 < j_end; j0 += kTileN) {
        if (tid < kTileN) {
            const std::int32_t j = j0 + tid;
            const std::int32_t id = j < j_end ? (ids != nullptr ? ids[j] : (j < causal_len ? j : -1)) : -1;
            std::int32_t valid_id = (id >= 0 && id < n) ? id : -1;
            if (tree_masks != nullptr && valid_id >= start_position) {
                const std::int32_t rel = valid_id - start_position;
                if (rel >= 32 || (((t_mask >> rel) & 1U) == 0U)) { valid_id = -1; }
            }
            s_idx[tid] = valid_id;
            if constexpr (kFp8Kv) {
                s_ks[tid] = valid_id >= 0 ? k_scales[valid_id] : 0.0F;
                s_vs[tid] = valid_id >= 0 ? v_scales[valid_id] : 0.0F;
            }
        }
        __syncthreads();

        // Load K and V tiles [32, 256] ONCE (BF16: uint4; FP8: uint2 -> 2x less DRAM!).
        for (std::int32_t u = tid; u < (kTileN * kD) / 8; u += kThreads) {
            const std::int32_t r  = u >> 5;
            const std::int32_t c8 = (u & 31) * 8;
            const std::int32_t id = s_idx[r];
            uint4 kv = make_uint4(0U, 0U, 0U, 0U);
            uint4 vv = make_uint4(0U, 0U, 0U, 0U);
            if (id >= 0) {
                if constexpr (kFp8Kv) {
                    const auto* k8 = static_cast<const std::uint8_t*>(k_raw);
                    const auto* v8 = static_cast<const std::uint8_t*>(v_raw);
                    const uint2 kp = *reinterpret_cast<const uint2*>(k8 + static_cast<std::int64_t>(id) * kD + c8);
                    const uint2 vp = *reinterpret_cast<const uint2*>(v8 + static_cast<std::int64_t>(id) * kD + c8);
                    kv = dsa_fp8_detail::unpack_fp8x8_to_bf16x8(kp);
                    vv = dsa_fp8_detail::unpack_fp8x8_to_bf16x8(vp);
                } else {
                    const auto* k16 = static_cast<const __nv_bfloat16*>(k_raw);
                    const auto* v16 = static_cast<const __nv_bfloat16*>(v_raw);
                    kv = *reinterpret_cast<const uint4*>(k16 + static_cast<std::int64_t>(id) * kD + c8);
                    vv = *reinterpret_cast<const uint4*>(v16 + static_cast<std::int64_t>(id) * kD + c8);
                }
            }
            *reinterpret_cast<uint4*>(&smem_k[r][c8]) = kv;
            *reinterpret_cast<uint4*>(&smem_v[r][c8]) = vv;
        }
        __syncthreads();

        // QK^T: all 8 warps active (warps 0..3 compute k0=0..112, warps 4..7 compute k0=128..240
        // for the 4 N-tiles of 8 columns each), then warps 0..3 merge and apply scale/mask.
        {
            const std::int32_t w_hi   = warp >> 2;
            const std::int32_t w_n    = warp & 3;
            const std::int32_t n_base = w_n * 8;
            const std::int32_t k_beg  = w_hi * (kD / 2);
            const std::int32_t k_end  = k_beg + (kD / 2);
            float s_acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (std::int32_t k0 = k_beg; k0 < k_end; k0 += 16) {
                const std::int32_t kk = k0 + l4 * 2;
                std::uint32_t a_frag[4];
                a_frag[0] = load_bf16x2(&smem_q[gid][kk]);
                a_frag[1] = load_bf16x2(&smem_q[gid + 8][kk]);
                a_frag[2] = load_bf16x2(&smem_q[gid][kk + 8]);
                a_frag[3] = load_bf16x2(&smem_q[gid + 8][kk + 8]);
                const std::uint32_t b0 = load_bf16x2(&smem_k[n_base + gid][kk]);
                const std::uint32_t b1 = load_bf16x2(&smem_k[n_base + gid][kk + 8]);
                mma_m16n8k16(s_acc, a_frag, b0, b1);
            }
            const std::int32_t c0 = n_base + l4 * 2;
            const std::int32_t c1 = c0 + 1;
            if (w_hi == 1) {
                smem_s_hi[gid][c0]     = s_acc[0];
                smem_s_hi[gid][c1]     = s_acc[1];
                smem_s_hi[gid + 8][c0] = s_acc[2];
                smem_s_hi[gid + 8][c1] = s_acc[3];
            }
            __syncthreads();
            if (w_hi == 0) {
                const bool v0   = s_idx[c0] >= 0;
                const bool v1   = s_idx[c1] >= 0;
                const float se  = kFastExp2 ? (scale * 1.4426950408889634074F) : scale;
                const float sc0 = kFp8Kv ? (se * s_ks[c0]) : se;
                const float sc1 = kFp8Kv ? (se * s_ks[c1]) : se;
                smem_s[gid][c0]     = v0 ? ((s_acc[0] + smem_s_hi[gid][c0]) * sc0) : -3.402823e38F;
                smem_s[gid][c1]     = v1 ? ((s_acc[1] + smem_s_hi[gid][c1]) * sc1) : -3.402823e38F;
                smem_s[gid + 8][c0] = v0 ? ((s_acc[2] + smem_s_hi[gid + 8][c0]) * sc0) : -3.402823e38F;
                smem_s[gid + 8][c1] = v1 ? ((s_acc[3] + smem_s_hi[gid + 8][c1]) * sc1) : -3.402823e38F;
            }
        }
        __syncthreads();

        // Online softmax: each warp handles 2 heads (w and w + 8), 1 lane per key in tile.
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const std::int32_t r = warp + rh * 8;
            const float s = smem_s[r][lane];
            float rmax = s;
            for (int off = 16; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFU, rmax, off));
            }
            const float m_old = s_m[r];
            float m_new = m_old;
            float alpha = 1.0F;
            float p     = 0.0F;
            if (rmax > -3.0e38F) {
                m_new = fmaxf(m_old, rmax);
                if constexpr (kFastExp2) {
                    alpha = m_old > -3.0e38F ? exp2f(m_old - m_new) : 0.0F;
                    p     = s > -3.0e38F ? exp2f(s - m_new) : 0.0F;
                } else {
                    alpha = m_old > -3.0e38F ? expf(m_old - m_new) : 0.0F;
                    p     = s > -3.0e38F ? expf(s - m_new) : 0.0F;
                }
            }
            smem_p[r][lane] = __float2bfloat16_rn(kFp8Kv ? (p * s_vs[lane]) : p);
            float rsum = p;
            for (int off = 16; off > 0; off >>= 1) {
                rsum += __shfl_xor_sync(0xFFFFFFFFU, rsum, off);
            }
            if (lane == 0) {
                s_alpha[r] = alpha;
                s_m[r]     = m_new;
                s_l[r]     = s_l[r] * alpha + rsum;
            }
        }
        __syncthreads();

        // PV: all 8 warps own 32 D-columns each (4 m16n8k16 tiles).
        const float a0 = s_alpha[gid];
        const float a1 = s_alpha[gid + 8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            o_acc[ni][0] *= a0;
            o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1;
            o_acc[ni][3] *= a1;
        }
        const std::int32_t d_base = warp * 32;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const std::int32_t k0 = ks * 16 + l4 * 2;
            std::uint32_t a_frag[4];
            a_frag[0] = load_bf16x2(&smem_p[gid][k0]);
            a_frag[1] = load_bf16x2(&smem_p[gid + 8][k0]);
            a_frag[2] = load_bf16x2(&smem_p[gid][k0 + 8]);
            a_frag[3] = load_bf16x2(&smem_p[gid + 8][k0 + 8]);
            // Use ldmatrix.m8n8.x4.trans to load two 16x8 V tiles (32 B/lane) per instruction
            // instead of 32 scalar LDS.U16 + 16 pack2_bf16 ops.
            const std::int32_t lm_k = ks * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
            const std::int32_t lm_d_off = (lane >> 4) * 8;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const std::int32_t d_col = d_base + pair * 16 + lm_d_off;
                const std::uint32_t smem_addr =
                    static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem_v[lm_k][d_col]));
                std::uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(smem_addr));
                mma_m16n8k16(o_acc[pair * 2 + 0], a_frag, b0, b1);
                mma_m16n8k16(o_acc[pair * 2 + 1], a_frag, b2, b3);
            }
        }
        __syncthreads();
    }

    const std::int32_t d_base = warp * 32;
    if constexpr (kSplitK) {
        const std::int64_t split_base = (static_cast<std::int64_t>(s_id) * tokens + t) * kH;
        if (tid < kH) {
            part_m[split_base + tid] = s_m[tid];
            part_l[split_base + tid] = s_l[tid];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::int32_t dc = d_base + ni * 8 + l4 * 2;
            float* dst0 = part_o + (split_base + gid) * kD + dc;
            float* dst1 = part_o + (split_base + gid + 8) * kD + dc;
            dst0[0] = o_acc[ni][0];
            dst0[1] = o_acc[ni][1];
            dst1[0] = o_acc[ni][2];
            dst1[1] = o_acc[ni][3];
        }
    } else {
        const float l0 = s_l[gid];
        const float l1 = s_l[gid + 8];
        const float inv0 = l0 > 0.0F ? 1.0F / l0 : 0.0F;
        const float inv1 = l1 > 0.0F ? 1.0F / l1 : 0.0F;
        __nv_bfloat16* o_base = out + static_cast<std::int64_t>(t) * kH * kD;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::int32_t dc = d_base + ni * 8 + l4 * 2;
            __nv_bfloat16* dst0 = o_base + gid * kD + dc;
            __nv_bfloat16* dst1 = o_base + (gid + 8) * kD + dc;
            dst0[0] = __float2bfloat16_rn(o_acc[ni][0] * inv0);
            dst0[1] = __float2bfloat16_rn(o_acc[ni][1] * inv0);
            dst1[0] = __float2bfloat16_rn(o_acc[ni][2] * inv1);
            dst1[1] = __float2bfloat16_rn(o_acc[ni][3] * inv1);
        }
    }
}

template <bool kFastExp2 = false>
__global__ void __launch_bounds__(256)
    dsa_flash_mqa_splitk_merge_kernel(const float* __restrict__ part_o,
                                      const float* __restrict__ part_m,
                                      const float* __restrict__ part_l,
                                      __nv_bfloat16* __restrict__ out,
                                      std::int32_t tokens, std::int32_t splits) {
    constexpr int kD = dsa_flash_detail::kD;
    constexpr int kH = dsa_flash_detail::kH;
    const std::int32_t dc = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t h  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t t  = static_cast<std::int32_t>(blockIdx.x);

    __shared__ float s_w[64];
    __shared__ float s_inv;
    if (splits <= 64) {
        if (dc == 0) {
            float m_max = -3.402823e38F;
            for (std::int32_t s = 0; s < splits; ++s) {
                const std::int64_t idx = (static_cast<std::int64_t>(s) * tokens + t) * kH + h;
                if (part_l[idx] > 0.0F) { m_max = fmaxf(m_max, part_m[idx]); }
            }
            float l_sum = 0.0F;
            if (m_max > -3.0e38F) {
                for (std::int32_t s = 0; s < splits; ++s) {
                    const std::int64_t idx = (static_cast<std::int64_t>(s) * tokens + t) * kH + h;
                    const float ls         = part_l[idx];
                    if (ls > 0.0F) {
                        const float w = kFastExp2 ? exp2f(part_m[idx] - m_max)
                                                  : expf(part_m[idx] - m_max);
                        s_w[s]        = w;
                        l_sum         = fmaf(ls, w, l_sum);
                    } else {
                        s_w[s] = 0.0F;
                    }
                }
            } else {
                for (std::int32_t s = 0; s < splits; ++s) s_w[s] = 0.0F;
            }
            s_inv = l_sum > 0.0F ? (1.0F / l_sum) : 0.0F;
        }
        __syncthreads();
        float acc = 0.0F;
        if (s_inv > 0.0F) {
            for (std::int32_t s = 0; s < splits; ++s) {
                const float w = s_w[s];
                if (w > 0.0F) {
                    const std::int64_t idx = (static_cast<std::int64_t>(s) * tokens + t) * kH + h;
                    acc                    = fmaf(part_o[idx * kD + dc], w, acc);
                }
            }
        }
        out[(static_cast<std::int64_t>(t) * kH + h) * kD + dc] =
            __float2bfloat16_rn(acc * s_inv);
        return;
    }

    float m_max = -3.402823e38F;
    for (std::int32_t s = 0; s < splits; ++s) {
        const std::int64_t idx = (static_cast<std::int64_t>(s) * tokens + t) * kH + h;
        if (part_l[idx] > 0.0F) {
            m_max = fmaxf(m_max, part_m[idx]);
        }
    }
    float acc = 0.0F;
    float l_sum = 0.0F;
    if (m_max > -3.0e38F) {
        for (std::int32_t s = 0; s < splits; ++s) {
            const std::int64_t idx = (static_cast<std::int64_t>(s) * tokens + t) * kH + h;
            const float ls = part_l[idx];
            if (ls > 0.0F) {
                const float w = kFastExp2 ? exp2f(part_m[idx] - m_max)
                                          : expf(part_m[idx] - m_max);
                acc   = fmaf(part_o[idx * kD + dc], w, acc);
                l_sum = fmaf(ls, w, l_sum);
            }
        }
    }
    const float inv = l_sum > 0.0F ? 1.0F / l_sum : 0.0F;
    out[(static_cast<std::int64_t>(t) * kH + h) * kD + dc] = __float2bfloat16_rn(acc * inv);
}

// Multi-lane batched split-K Flash-MQA kernel (grid: (tokens_per_lane, splits, lanes)).
// Writes partials laid out for `dsa_flash_mqa_splitk_merge_kernel` with `total_tokens = lanes * tokens_per_lane`.
template <bool kFp8Kv, bool kFastExp2 = false, bool kFromDeviceDesc = false>
__device__ __forceinline__ void
dsa_flash_mqa_256x16_batched_impl(const __nv_bfloat16* __restrict__ q,
                                  const void* k_raw, const void* v_raw,
                                  const float* k_scales, const float* v_scales,
                                  std::int32_t n, std::int32_t pos0,
                                  const std::int32_t* __restrict__ idx,
                                  float* __restrict__ part_o, float* __restrict__ part_m,
                                  float* __restrict__ part_l, std::int32_t lanes,
                                  std::int32_t tokens_per_lane, std::int32_t topk,
                                  std::int32_t splits, float scale,
                                  const std::int32_t* __restrict__ tree_masks = nullptr) {
    using namespace dsa_flash_detail;
    const std::int32_t lt   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t s_id = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t b    = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes || lt >= tokens_per_lane) return;
    const std::int32_t t            = b * tokens_per_lane + lt;
    const std::int32_t total_tokens = lanes * tokens_per_lane;
    const std::int32_t tid          = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp         = tid >> 5;
    const std::int32_t lane         = tid & 31;
    const std::int32_t gid          = lane >> 2;
    const std::int32_t l4           = lane & 3;

    const std::int32_t* ids    = idx != nullptr ? idx + static_cast<std::int64_t>(t) * topk : nullptr;
    const std::int32_t tmask   = (tree_masks != nullptr) ? tree_masks[t] : 0;
    const std::int32_t causal_len = (tree_masks != nullptr) ? n : min(n, pos0 + lt + 1);
    const std::int32_t active_k   = ids != nullptr ? topk : causal_len;

    const std::int32_t chunk_k =
        (((active_k + splits - 1) / splits + kTileN - 1) / kTileN) * kTileN;
    const std::int32_t j_begin = s_id * chunk_k;
    const std::int32_t j_end   = min(active_k, j_begin + chunk_k);

    __shared__ __align__(16) __nv_bfloat16 smem_q[kH][kKvLd];
    __shared__ __align__(16) __nv_bfloat16 smem_k[kTileN][kKvLd];
    __shared__ __align__(16) __nv_bfloat16 smem_v[kTileN][kKvLd];
    __shared__ float smem_s[kH][kTileN];
    __shared__ float smem_s_hi[kH][kTileN];
    __shared__ __align__(16) __nv_bfloat16 smem_p[kH][kTileN];
    __shared__ std::int32_t s_idx[kTileN];
    __shared__ float s_ks[kTileN];
    __shared__ float s_vs[kTileN];
    __shared__ float s_m[kH];
    __shared__ float s_l[kH];
    __shared__ float s_alpha[kH];

    const __nv_bfloat16* q_base = q + static_cast<std::int64_t>(t) * kH * kD;
    for (std::int32_t u = tid; u < (kH * kD) / 8; u += kThreads) {
        const std::int32_t r  = u >> 5;
        const std::int32_t c8 = (u & 31) * 8;
        *reinterpret_cast<uint4*>(&smem_q[r][c8]) =
            *reinterpret_cast<const uint4*>(q_base + r * kD + c8);
    }
    if (tid < kH) {
        s_m[tid]     = -3.402823e38F;
        s_l[tid]     = 0.0F;
        s_alpha[tid] = 1.0F;
    }

    float o_acc[4][4] = {};
    __syncthreads();

    for (std::int32_t j0 = j_begin; j0 < j_end; j0 += kTileN) {
        if (tid < kTileN) {
            const std::int32_t j  = j0 + tid;
            const std::int32_t id = j < j_end ? (ids != nullptr ? ids[j] : (j < causal_len ? j : -1)) : -1;
            const bool tree_ok    = (tree_masks == nullptr || id < pos0)
                                        ? true
                                        : (((id - pos0) < 32) && (((tmask >> (id - pos0)) & 1) != 0));
            const std::int32_t valid_id = (id >= 0 && id < n && tree_ok) ? id : -1;
            s_idx[tid] = valid_id;
            if constexpr (kFp8Kv) {
                s_ks[tid] = valid_id >= 0 ? k_scales[valid_id] : 0.0F;
                s_vs[tid] = valid_id >= 0 ? v_scales[valid_id] : 0.0F;
            }
        }
        __syncthreads();

        for (std::int32_t u = tid; u < (kTileN * kD) / 8; u += kThreads) {
            const std::int32_t row = u >> 5;
            const std::int32_t c8  = (u & 31) * 8;
            const std::int32_t id  = s_idx[row];
            if (id >= 0) {
                if constexpr (kFp8Kv) {
                    const uint2 kp = *reinterpret_cast<const uint2*>(
                        static_cast<const std::uint8_t*>(k_raw) + static_cast<std::int64_t>(id) * kD + c8);
                    const uint2 vp = *reinterpret_cast<const uint2*>(
                        static_cast<const std::uint8_t*>(v_raw) + static_cast<std::int64_t>(id) * kD + c8);
                    *reinterpret_cast<uint4*>(&smem_k[row][c8]) = dsa_fp8_detail::unpack_fp8x8_to_bf16x8(kp);
                    *reinterpret_cast<uint4*>(&smem_v[row][c8]) = dsa_fp8_detail::unpack_fp8x8_to_bf16x8(vp);
                } else {
                    *reinterpret_cast<uint4*>(&smem_k[row][c8]) = *reinterpret_cast<const uint4*>(
                        static_cast<const __nv_bfloat16*>(k_raw) + static_cast<std::int64_t>(id) * kD + c8);
                    *reinterpret_cast<uint4*>(&smem_v[row][c8]) = *reinterpret_cast<const uint4*>(
                        static_cast<const __nv_bfloat16*>(v_raw) + static_cast<std::int64_t>(id) * kD + c8);
                }
            } else {
                const uint4 z = make_uint4(0U, 0U, 0U, 0U);
                *reinterpret_cast<uint4*>(&smem_k[row][c8]) = z;
                *reinterpret_cast<uint4*>(&smem_v[row][c8]) = z;
            }
        }
        __syncthreads();

        const std::int32_t n_tile = warp & 3;
        const std::int32_t k_half = warp >> 2;
        const std::int32_t n_base = n_tile * 8;
        const std::int32_t k_beg  = k_half * 128;
        float s_acc[4]            = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const std::int32_t k0 = k_beg + ks;
            const std::uint32_t qa_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&smem_q[lane & 15][k0 + ((lane >> 4) * 8)]));
            std::uint32_t a_frag[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                         : "r"(qa_addr));
            const std::uint32_t kb_addr = static_cast<std::uint32_t>(
                __cvta_generic_to_shared(&smem_k[n_base + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]));
            std::uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(kb_addr));
            mma_m16n8k16(s_acc, a_frag, b0, b1);
        }
        float (*dst_s)[kTileN] = k_half == 0 ? smem_s : smem_s_hi;
        dst_s[gid][n_base + l4 * 2]         = s_acc[0];
        dst_s[gid][n_base + l4 * 2 + 1]     = s_acc[1];
        dst_s[gid + 8][n_base + l4 * 2]     = s_acc[2];
        dst_s[gid + 8][n_base + l4 * 2 + 1] = s_acc[3];
        __syncthreads();

        if (warp < 8) {
            const float eff_scale = kFastExp2 ? (scale * 1.4426950408889634074F) : scale;
            const float sc        = kFp8Kv ? (eff_scale * s_ks[lane]) : eff_scale;
            const std::int32_t id = s_idx[lane];
            for (int r_pass = 0; r_pass < 2; ++r_pass) {
                const std::int32_t h = warp * 2 + r_pass;
                const float score =
                    (id >= 0) ? ((smem_s[h][lane] + smem_s_hi[h][lane]) * sc) : -3.402823e38F;
                float row_max = score;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFU, row_max, off));
                }
                const float m_old = s_m[h];
                float m_new       = m_old;
                float alpha       = 1.0F;
                float p_val       = 0.0F;
                if (row_max > -3.0e38F) {
                    m_new = fmaxf(m_old, row_max);
                    if constexpr (kFastExp2) {
                        alpha = m_old > -3.0e38F ? exp2f(m_old - m_new) : 0.0F;
                        p_val = score > -3.0e38F ? exp2f(score - m_new) : 0.0F;
                    } else {
                        alpha = m_old > -3.0e38F ? expf(m_old - m_new) : 0.0F;
                        p_val = score > -3.0e38F ? expf(score - m_new) : 0.0F;
                    }
                }
                smem_p[h][lane] = __float2bfloat16_rn(kFp8Kv ? (p_val * s_vs[lane]) : p_val);
                float p_sum     = p_val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    p_sum += __shfl_xor_sync(0xFFFFFFFFU, p_sum, off);
                }
                if (lane == 0) {
                    s_alpha[h] = alpha;
                    s_m[h]     = m_new;
                    s_l[h]     = s_l[h] * alpha + p_sum;
                }
            }
        }
        __syncthreads();

        const float a0 = s_alpha[gid];
        const float a1 = s_alpha[gid + 8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            o_acc[ni][0] *= a0;
            o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1;
            o_acc[ni][3] *= a1;
        }
        const std::int32_t d_base = warp * 32;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const std::int32_t k0 = ks * 16 + l4 * 2;
            std::uint32_t a_frag[4];
            a_frag[0] = load_bf16x2(&smem_p[gid][k0]);
            a_frag[1] = load_bf16x2(&smem_p[gid + 8][k0]);
            a_frag[2] = load_bf16x2(&smem_p[gid][k0 + 8]);
            a_frag[3] = load_bf16x2(&smem_p[gid + 8][k0 + 8]);
            const std::int32_t lm_k     = ks * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
            const std::int32_t lm_d_off = (lane >> 4) * 8;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const std::int32_t d_col = d_base + pair * 16 + lm_d_off;
                const std::uint32_t smem_addr =
                    static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem_v[lm_k][d_col]));
                std::uint32_t b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(smem_addr));
                mma_m16n8k16(o_acc[pair * 2 + 0], a_frag, b0, b1);
                mma_m16n8k16(o_acc[pair * 2 + 1], a_frag, b2, b3);
            }
        }
        __syncthreads();
    }

    const std::int32_t d_base     = warp * 32;
    const std::int64_t split_base = (static_cast<std::int64_t>(s_id) * total_tokens + t) * kH;
    if (tid < kH) {
        part_m[split_base + tid] = s_m[tid];
        part_l[split_base + tid] = s_l[tid];
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const std::int32_t dc = d_base + ni * 8 + l4 * 2;
        float* dst0 = part_o + (split_base + gid) * kD + dc;
        float* dst1 = part_o + (split_base + gid + 8) * kD + dc;
        dst0[0] = o_acc[ni][0];
        dst0[1] = o_acc[ni][1];
        dst1[0] = o_acc[ni][2];
        dst1[1] = o_acc[ni][3];
    }
}

template <bool kFp8Kv, bool kFastExp2 = false>
__global__ void __launch_bounds__(256)
    dsa_flash_mqa_256x16_batched_kernel(const __nv_bfloat16* __restrict__ q,
                                        DsaBatchAttendDesc desc,
                                        const std::int32_t* __restrict__ idx,
                                        float* __restrict__ part_o, float* __restrict__ part_m,
                                        float* __restrict__ part_l, std::int32_t lanes,
                                        std::int32_t tokens_per_lane, std::int32_t topk,
                                        std::int32_t splits, float scale) {
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes) return;
    dsa_flash_mqa_256x16_batched_impl<kFp8Kv, kFastExp2>(
        q, desc.k_ptr[b], desc.v_ptr[b], desc.ks_ptr[b], desc.vs_ptr[b], desc.n[b],
        desc.start_pos[b], idx, part_o, part_m, part_l, lanes, tokens_per_lane, topk, splits,
        scale);
}

template <bool kFp8Kv, bool kFastExp2 = false>
__global__ void __launch_bounds__(256)
    dsa_flash_mqa_256x16_batched_device_kernel(const __nv_bfloat16* __restrict__ q,
                                               const DsaGraphLayerDesc* __restrict__ desc,
                                               const std::int32_t* __restrict__ idx,
                                               float* __restrict__ part_o,
                                               float* __restrict__ part_m,
                                               float* __restrict__ part_l, std::int32_t lanes,
                                               std::int32_t tokens_per_lane, std::int32_t topk,
                                               std::int32_t splits, float scale,
                                               const std::int32_t* __restrict__ tree_masks) {
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes) return;
    dsa_flash_mqa_256x16_batched_impl<kFp8Kv, kFastExp2>(
        q, desc->k_ptr[b], desc->v_ptr[b], desc->ks_ptr[b], desc->vs_ptr[b], desc->n[b],
        desc->start_pos[b], idx, part_o, part_m, part_l, lanes, tokens_per_lane, topk, splits,
        scale, tree_masks);
}

} // namespace infernix::ops
