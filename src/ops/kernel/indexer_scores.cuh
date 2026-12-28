#pragma once

// infernix::ops - DeepSeek-V4.1 indexer scores kernel (ds41_ref.py Layer.indexer):
// score[d, t] = sum_h relu(dot(q[:, h, t], k[:, d])) * wts[h, t].
// Layouts: q [head_dim, heads, T] (i + head_dim*(h + heads*t)); k [head_dim, n] (i + head_dim*d);
// wts [heads, T] (h + heads*t); out FP32 [n, T] (d + n*t).

#include "infernix/ops/indexer_scores.h"
#include "ops/linear/fp8/fp8_a16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops {

__global__ void indexer_scores_fp8_kernel(const __nv_bfloat16* __restrict__ q,
                                          const std::uint8_t* __restrict__ k,
                                          const float* __restrict__ k_scales,
                                          const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                          float* __restrict__ out, std::int32_t head_dim,
                                          std::int32_t heads, std::int32_t n,
                                          std::int32_t columns) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= n || t >= columns) return;
    const std::uint8_t* kd = k + static_cast<std::int64_t>(d) * head_dim;
    const float ks         = k_scales[d];
    float acc              = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh = q + static_cast<std::int64_t>(h) * head_dim +
                                  static_cast<std::int64_t>(t) * heads * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            __nv_fp8_e4m3 fv;
            fv.__x = kd[i];
            dot += __bfloat162float(qh[i]) * static_cast<float>(fv);
        }
        const float w = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
        acc += fmaxf(dot, 0.0f) * w;
    }
    out[static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n) * t] = acc * ks;
}

__global__ void indexer_scores_kernel(const __nv_bfloat16* __restrict__ q,
                                      const __nv_bfloat16* __restrict__ k,
                                      const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                      float* __restrict__ out, std::int32_t head_dim,
                                      std::int32_t heads, std::int32_t n, std::int32_t columns) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= n || t >= columns) return;
    const __nv_bfloat16* kd = k + static_cast<std::int64_t>(d) * head_dim;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh =
            q + static_cast<std::int64_t>(h) * head_dim + static_cast<std::int64_t>(t) * heads * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_dim; ++i)
            dot += __bfloat162float(qh[i]) * __bfloat162float(kd[i]);
        const float w = __bfloat162float(__float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
        acc += fmaxf(dot, 0.0f) * w;
    }
    out[static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n) * t] = acc;
}

// Tiled indexer scores kernel: stages q[heads, head_dim] and scaled BF16-rounded wts[heads] in
// dynamic SMEM per CTA and streams k with uint4 (8 BF16 elements) loads.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    indexer_scores_tiled_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                float* __restrict__ out, std::int32_t head_dim,
                                std::int32_t heads, std::int32_t n, std::int32_t columns) {
    extern __shared__ __nv_bfloat16 smem_raw[];
    __nv_bfloat16* s_q = smem_raw;
    float* s_w = reinterpret_cast<float*>(s_q + static_cast<std::int64_t>(heads) * head_dim);

    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (t >= columns) return;

    const std::int32_t q_u4 = (heads * head_dim) >> 3;
    const uint4* q_src =
        reinterpret_cast<const uint4*>(q + static_cast<std::int64_t>(t) * heads * head_dim);
    uint4* q_dst = reinterpret_cast<uint4*>(s_q);
    for (std::int32_t i = tid; i < q_u4; i += kThreads) {
        q_dst[i] = q_src[i];
    }
    for (std::int32_t h = tid; h < heads; h += kThreads) {
        s_w[h] = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
    }
    __syncthreads();

    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x) * kThreads + tid;
    if (d >= n) return;
    const uint4* kd = reinterpret_cast<const uint4*>(k + static_cast<std::int64_t>(d) * head_dim);
    const std::int32_t dim_u4 = head_dim >> 3;

    float acc = 0.0F;
    for (std::int32_t h = 0; h < heads; ++h) {
        const uint4* qh = reinterpret_cast<const uint4*>(s_q + static_cast<std::int64_t>(h) * head_dim);
        float dot = 0.0F;
        for (std::int32_t i = 0; i < dim_u4; ++i) {
            const uint4 qv = qh[i];
            const uint4 kv = kd[i];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fq = __bfloat1622float2(q2[j]);
                const float2 fk = __bfloat1622float2(k2[j]);
                dot = fmaf(fq.x, fk.x, dot);
                dot = fmaf(fq.y, fk.y, dot);
            }
        }
        acc = fmaf(fmaxf(dot, 0.0F), s_w[h], acc);
    }
    out[static_cast<std::int64_t>(d) + static_cast<std::int64_t>(n) * t] = acc;
}

// Native BF16 Tensor-Core (mma.sync.aligned.m16n8k16) indexer scores kernel for head_dim == 128,
// heads <= 4 (NemoChonk exact geometry). Packs up to 4 consecutive query columns into the 16 M
// rows of m16n8k16 (4x less K DRAM bandwidth and 4x fewer CTAs with identical FP32 arithmetic!).
// When kFp8K=true, streams FP8 E4M3FN keys with 2x less DRAM bandwidth and applies k_scales once.
template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_tc_d128_kernel(const __nv_bfloat16* __restrict__ q,
                                  const void* __restrict__ k_raw,
                                  const float* __restrict__ k_scales,
                                  const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                  float* __restrict__ out, std::int32_t heads, std::int32_t n,
                                  std::int32_t columns) {
    const std::int32_t tok_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t t_base   = static_cast<std::int32_t>(blockIdx.y) * 4;
    if (tok_base >= n || t_base >= columns) return;

    __shared__ alignas(16) __nv_bfloat16 s_q[16 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[16];
    __shared__ float s_ks[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, n - tok_base);

    // Load up to 4 queries x 4 heads = 16 rows into s_q[16, 136] (2 rows per warp).
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const std::int32_t row = warp + pass * 8;
        const std::int32_t qi  = row >> 2;
        const std::int32_t h   = row & 3;
        const std::int32_t t   = t_base + qi;
        uint4* q_dst           = reinterpret_cast<uint4*>(&s_q[row * 136]);
        if (t < columns && h < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(t) * heads + h) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[row] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[h + heads * t]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[row] = 0.0F; }
        }
    }
    if constexpr (kFp8K) {
        if (tid < 64) { s_ks[tid] = (tid < tile_valid) ? k_scales[tok_base + tid] : 0.0F; }
    }

    // Load 64 keys K[tok_base..tok_base+63, 128] (BF16: uint4; FP8: uint2 -> 2x less DRAM!).
    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (k_i < tile_valid) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    // s0, s1 belong to row g (query g>>2, head g&3); s2, s3 belong to row g+8 (query 2+(g>>2)).
    float v0 = s_w[g] * fmaxf(s0, 0.0F);
    float v1 = s_w[g] * fmaxf(s1, 0.0F);
    float v2 = s_w[g + 8] * fmaxf(s2, 0.0F);
    float v3 = s_w[g + 8] * fmaxf(s3, 0.0F);
    v0 += __shfl_xor_sync(0xFFFFFFFFU, v0, 8);
    v0 += __shfl_xor_sync(0xFFFFFFFFU, v0, 4);
    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 8);
    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 4);
    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 8);
    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 4);
    v3 += __shfl_xor_sync(0xFFFFFFFFU, v3, 8);
    v3 += __shfl_xor_sync(0xFFFFFFFFU, v3, 4);
    if ((g & 3) == 0) {
        const std::int32_t q_lo = t_base + (g >> 2);
        const std::int32_t q_hi = q_lo + 2;
        const std::int32_t k0   = warp * 8 + 2 * t4;
        const std::int32_t k1   = k0 + 1;
        const float ks0         = kFp8K ? s_ks[k0] : 1.0F;
        const float ks1         = kFp8K ? s_ks[k1] : 1.0F;
        if (q_lo < columns) {
            const std::int64_t row_off = static_cast<std::int64_t>(n) * q_lo + tok_base;
            if (k0 < tile_valid) { out[row_off + k0] = kFp8K ? (v0 * ks0) : v0; }
            if (k1 < tile_valid) { out[row_off + k1] = kFp8K ? (v1 * ks1) : v1; }
        }
        if (q_hi < columns) {
            const std::int64_t row_off = static_cast<std::int64_t>(n) * q_hi + tok_base;
            if (k0 < tile_valid) { out[row_off + k0] = kFp8K ? (v2 * ks0) : v2; }
            if (k1 < tile_valid) { out[row_off + k1] = kFp8K ? (v3 * ks1) : v3; }
        }
    }
}

// Pool consecutive indexer queries and head weights in blocks of 8 tokens (QsaBlk8Pool).
__global__ void __launch_bounds__(128)
    indexer_pool_q_blk8_kernel(const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ wts,
                               __nv_bfloat16* __restrict__ q_blk,
                               __nv_bfloat16* __restrict__ wts_blk,
                               std::int32_t* __restrict__ len_blk,
                               std::int32_t* __restrict__ coarse_len_blk,
                               std::int32_t coarse_group,
                               std::int32_t* __restrict__ fine_len_blk,
                               std::int32_t fine_cand,
                               std::int32_t head_dim, std::int32_t heads,
                               std::int32_t tokens, std::int32_t start_pos) {
    const std::int32_t b   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t0  = b * 8;
    const std::int32_t t1  = min(t0 + 8, tokens);
    const float inv_cnt    = 1.0F / static_cast<float>(t1 - t0);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);

    if (tid == 0) {
        const std::int32_t pos0 = start_pos + t0;
        len_blk[b]              = pos0;
        if (coarse_len_blk != nullptr && coarse_group > 0) {
            coarse_len_blk[b] = pos0 / coarse_group;
        }
        if (fine_len_blk != nullptr && fine_cand > 0) { fine_len_blk[b] = fine_cand; }
    }
    if (tid < heads) {
        float wsum = 0.0F;
        for (std::int32_t t = t0; t < t1; ++t) {
            wsum += __bfloat162float(wts[tid + static_cast<std::int64_t>(heads) * t]);
        }
        wts_blk[tid + static_cast<std::int64_t>(heads) * b] = __float2bfloat16_rn(wsum * inv_cnt);
    }
    for (std::int32_t i = tid; i < head_dim; i += static_cast<std::int32_t>(blockDim.x)) {
        for (std::int32_t h = 0; h < heads; ++h) {
            float acc = 0.0F;
            for (std::int32_t t = t0; t < t1; ++t) {
                acc += __bfloat162float(
                    q[i + static_cast<std::int64_t>(head_dim) * (h + static_cast<std::int64_t>(heads) * t)]);
            }
            q_blk[i + static_cast<std::int64_t>(head_dim) * (h + static_cast<std::int64_t>(heads) * b)] =
                __float2bfloat16_rn(acc * inv_cnt);
        }
    }
}

// Pool consecutive indexer keys (BF16 or FP8 E4M3FN) into coarse mean keys BF16 [head_dim, n_coarse].
template <bool kFp8K>
__global__ void __launch_bounds__(128)
    indexer_pool_k_coarse_kernel(const void* __restrict__ k_raw,
                                 const float* __restrict__ k_scales,
                                 __nv_bfloat16* __restrict__ k_coarse,
                                 std::int32_t head_dim, std::int32_t n_coarse,
                                 std::int32_t group_size) {
    const std::int32_t cb  = static_cast<std::int32_t>(blockIdx.x);
    if (cb >= n_coarse) return;
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t k0  = cb * group_size;
    const float inv_g      = 1.0F / static_cast<float>(group_size);
    for (std::int32_t i = tid; i < head_dim; i += static_cast<std::int32_t>(blockDim.x)) {
        float acc = 0.0F;
        for (std::int32_t g = 0; g < group_size; ++g) {
            const std::int64_t row = static_cast<std::int64_t>(k0 + g) * head_dim + i;
            if constexpr (kFp8K) {
                __nv_fp8_e4m3 fv;
                fv.__x = static_cast<const std::uint8_t*>(k_raw)[row];
                acc = fmaf(static_cast<float>(fv), k_scales[k0 + g], acc);
            } else {
                acc += __bfloat162float(static_cast<const __nv_bfloat16*>(k_raw)[row]);
            }
        }
        k_coarse[static_cast<std::int64_t>(cb) * head_dim + i] = __float2bfloat16_rn(acc * inv_g);
    }
}

// Tensor-Core gathered candidate indexer scorer for QsaHier64_16 (head_dim == 128, heads <= 4).
// Scores pooled query block b against candidate keys expanded from coarse_idx[:, b] (each coarse
// block expands to group_size tokens) plus the causal tail tokens [pos0 & ~(G-1), pos0).
// Invalid slots emit NaN so indexer_topk excludes them.
template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_gathered_tc_d128_kernel(const __nv_bfloat16* __restrict__ q,
                                           const void* __restrict__ k_raw,
                                           const float* __restrict__ k_scales,
                                           const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                           const std::int32_t* __restrict__ coarse_idx,
                                           std::int32_t k_coarse, std::int32_t start_pos,
                                           std::int32_t group_size, float* __restrict__ out,
                                           std::int32_t heads, std::int32_t n,
                                           std::int32_t columns) {
    const std::int32_t n_cand   = k_coarse * group_size + group_size;
    const std::int32_t c_base   = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t b        = static_cast<std::int32_t>(blockIdx.y);
    if (c_base >= n_cand || b >= columns) return;

    __shared__ alignas(16) __nv_bfloat16 s_q[4 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[4];
    __shared__ float s_ks[64];
    __shared__ std::int32_t s_kid[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, n_cand - c_base);
    const std::int32_t gmask      = group_size - 1;
    const std::int32_t gshift     = __ffs(group_size) - 1;
    const std::int32_t main_cands = k_coarse * group_size;
    const std::int32_t pos0       = start_pos + b * 8;
    const std::int32_t tail_base  = pos0 & ~gmask;
    const std::int32_t tail_cnt   = pos0 & gmask;
    const std::int32_t* c_col     = coarse_idx + static_cast<std::int64_t>(k_coarse) * b;

    if (warp < 4) {
        if (warp < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(b) * heads + warp) * 128);
            uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[warp] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[warp + heads * b]) * wts_scale));
            }
        } else {
            uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[warp] = 0.0F; }
        }
    }
    if (tid < 64) {
        std::int32_t kid = -1;
        if (tid < tile_valid) {
            const std::int32_t c = c_base + tid;
            if (c < main_cands) {
                const std::int32_t cb = c_col[c >> gshift];
                if (cb >= 0) {
                    const std::int32_t cand = (cb << gshift) + (c & gmask);
                    if (cand < pos0 && cand < n) { kid = cand; }
                }
            } else {
                const std::int32_t toff = c - main_cands;
                if (toff < tail_cnt && (tail_base + toff) < n) { kid = tail_base + toff; }
            }
        }
        s_kid[tid] = kid;
        if constexpr (kFp8K) { s_ks[tid] = kid >= 0 ? k_scales[kid] : 0.0F; }
    }
    __syncthreads();

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    const std::int32_t kid   = s_kid[k_i];
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (kid >= 0) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = (lane & 15) < 4 ? (lane & 15) : 0;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (g < 4) {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 8);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 4);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 8);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 4);
        if (g == 0) {
            const std::int32_t k0      = warp * 8 + 2 * t4;
            const std::int32_t k1      = k0 + 1;
            const std::int64_t row_off = static_cast<std::int64_t>(n_cand) * b + c_base;
            const float qnan           = __int_as_float(0x7fc00000);
            if (k0 < tile_valid) {
                out[row_off + k0] = (s_kid[k0] >= 0) ? (kFp8K ? (v0 * s_ks[k0]) : v0) : qnan;
            }
            if (k1 < tile_valid) {
                out[row_off + k1] = (s_kid[k1] >= 0) ? (kFp8K ? (v1 * s_ks[k1]) : v1) : qnan;
            }
        }
    }
}

template <bool kFp8K = false>
__global__ void indexer_scores_gathered_kernel(const __nv_bfloat16* __restrict__ q,
                                               const void* __restrict__ k_raw,
                                               const float* __restrict__ k_scales,
                                               const __nv_bfloat16* __restrict__ wts,
                                               float wts_scale,
                                               const std::int32_t* __restrict__ coarse_idx,
                                               std::int32_t k_coarse, std::int32_t start_pos,
                                               std::int32_t group_size, float* __restrict__ out,
                                               std::int32_t head_dim, std::int32_t heads,
                                               std::int32_t n, std::int32_t columns) {
    const std::int32_t n_cand = k_coarse * group_size + group_size;
    const std::int32_t c      = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t b      = static_cast<std::int32_t>(blockIdx.y);
    if (c >= n_cand || b >= columns) return;
    const std::int32_t gmask      = group_size - 1;
    const std::int32_t gshift     = __ffs(group_size) - 1;
    const std::int32_t main_cands = k_coarse * group_size;
    const std::int32_t pos0       = start_pos + b * 8;
    std::int32_t kid              = -1;
    if (c < main_cands) {
        const std::int32_t cb = coarse_idx[(c >> gshift) + static_cast<std::int64_t>(k_coarse) * b];
        if (cb >= 0) {
            const std::int32_t cand = (cb << gshift) + (c & gmask);
            if (cand < pos0 && cand < n) { kid = cand; }
        }
    } else {
        const std::int32_t toff = c - main_cands;
        const std::int32_t tcnt = pos0 & gmask;
        const std::int32_t tbas = pos0 & ~gmask;
        if (toff < tcnt && (tbas + toff) < n) { kid = tbas + toff; }
    }
    const std::int64_t out_i = static_cast<std::int64_t>(n_cand) * b + c;
    if (kid < 0) {
        out[out_i] = __int_as_float(0x7fc00000);
        return;
    }
    float acc = 0.0F;
    for (std::int32_t h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh = q + static_cast<std::int64_t>(h) * head_dim +
                                  static_cast<std::int64_t>(b) * heads * head_dim;
        float dot = 0.0F;
        for (std::int32_t i = 0; i < head_dim; ++i) {
            float kv;
            if constexpr (kFp8K) {
                __nv_fp8_e4m3 fv;
                fv.__x = static_cast<const std::uint8_t*>(k_raw)[static_cast<std::int64_t>(kid) * head_dim + i];
                kv = static_cast<float>(fv);
            } else {
                kv = __bfloat162float(
                    static_cast<const __nv_bfloat16*>(k_raw)[static_cast<std::int64_t>(kid) * head_dim + i]);
            }
            dot += __bfloat162float(qh[i]) * kv;
        }
        const float w = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(wts[h + heads * b]) * wts_scale));
        acc += fmaxf(dot, 0.0F) * w;
    }
    out[out_i] = kFp8K ? (acc * k_scales[kid]) : acc;
}

// Broadcast pooled block-8 top-k indices idx_blk[k_pool, B] (k_pool == top_k - 8) to per-token
// out_idx[top_k, T], appending the r+1 local causal keys [pos0 .. pos0+r] in ascending order.
// When kRemap=true (QsaHier64_16), remaps candidate slots through coarse_idx[k_coarse, B].
template <bool kRemap>
__global__ void __launch_bounds__(256)
    indexer_broadcast_blk8_idx_kernel(const std::int32_t* __restrict__ idx_blk,
                                      const std::int32_t* __restrict__ coarse_idx,
                                      std::int32_t k_coarse, std::int32_t coarse_group,
                                      std::int32_t* __restrict__ out_idx, std::int32_t top_k,
                                      std::int32_t k_pool, std::int32_t start_pos,
                                      std::int32_t tokens) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= tokens) return;
    const std::int32_t b          = t >> 3;
    const std::int32_t r          = t & 7;
    const std::int32_t pos0       = start_pos + (b << 3);
    const std::int32_t causal_len = pos0 + r + 1;
    std::int32_t* dst             = out_idx + static_cast<std::int64_t>(top_k) * t;

    if (causal_len <= top_k) {
        for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
            dst[j] = j < causal_len ? j : -1;
        }
        return;
    }

    const std::int32_t* src   = idx_blk + static_cast<std::int64_t>(k_pool) * b;
    const std::int32_t* c_col = kRemap ? (coarse_idx + static_cast<std::int64_t>(k_coarse) * b) : nullptr;
    const std::int32_t gmask  = kRemap ? (coarse_group - 1) : 0;
    const std::int32_t gshift = kRemap ? (__ffs(coarse_group) - 1) : 0;
    const std::int32_t main_c = kRemap ? (k_coarse * coarse_group) : 0;
    const std::int32_t tbase  = kRemap ? (pos0 & ~gmask) : 0;

    for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
        if (j < k_pool) {
            const std::int32_t v = src[j];
            if constexpr (kRemap) {
                if (v < 0) {
                    dst[j] = -1;
                } else if (v < main_c) {
                    const std::int32_t cb = c_col[v >> gshift];
                    dst[j]                = cb >= 0 ? ((cb << gshift) + (v & gmask)) : -1;
                } else {
                    const std::int32_t toff = v - main_c;
                    dst[j]                  = (tbase + toff) < pos0 ? (tbase + toff) : -1;
                }
            } else {
                dst[j] = v;
            }
        } else {
            const std::int32_t loc = j - k_pool;
            dst[j]                 = (loc <= r) ? (pos0 + loc) : -1;
        }
    }
}

// Expand cached historical top-k indices cached_idx[0 .. k_hist - 1] (all < base_pos, ascending)
// into out_idx[top_k, tokens] for consecutive decode tokens [pos .. pos + tokens - 1], appending
// the exact causal recent window [base_pos .. pos + t] in ascending order and padding with -1.
__global__ void __launch_bounds__(256)
    indexer_expand_cached_idx_kernel(const std::int32_t* __restrict__ cached_idx,
                                     std::int32_t* __restrict__ out_idx, std::int32_t top_k,
                                     std::int32_t k_hist, std::int32_t base_pos, std::int32_t pos,
                                     std::int32_t tokens) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= tokens) return;
    std::int32_t* dst             = out_idx + static_cast<std::int64_t>(top_k) * t;
    const std::int32_t recent_cnt = (pos + t + 1) - base_pos;
    for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
        if (j < k_hist) {
            dst[j] = cached_idx[j];
        } else {
            const std::int32_t r = j - k_hist;
            dst[j]               = (r < recent_cnt) ? (base_pos + r) : -1;
        }
    }
}

// --- Multi-lane batched decode/verify indexer kernels (lanes <= 8, 1 launch across all lanes) ---

static __global__ void __launch_bounds__(128)
    indexer_pool_q_blk8_batch_kernel(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ wts,
                                     __nv_bfloat16* __restrict__ q_blk,
                                     __nv_bfloat16* __restrict__ wts_blk,
                                     std::int32_t* __restrict__ len_blk,
                                     std::int32_t* __restrict__ coarse_len_blk,
                                     std::int32_t coarse_group,
                                     std::int32_t* __restrict__ fine_len_blk,
                                     std::int32_t fine_cand, DsaIndexerBatchDesc desc,
                                     std::int32_t head_dim, std::int32_t heads,
                                     std::int32_t tokens_per_lane, std::int32_t lanes) {
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.x);
    if (b >= lanes) return;
    const std::int32_t t0  = b * tokens_per_lane;
    const std::int32_t t1  = t0 + tokens_per_lane;
    const float inv_cnt    = 1.0F / static_cast<float>(tokens_per_lane);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t pos = desc.start_pos[b];

    if (tid == 0) {
        len_blk[b] = (tokens_per_lane == 1) ? (pos + 1) : pos;
        if (coarse_len_blk != nullptr && coarse_group > 0) {
            coarse_len_blk[b] = pos / coarse_group;
        }
        if (fine_len_blk != nullptr && fine_cand > 0) { fine_len_blk[b] = fine_cand; }
    }
    if (tid < heads) {
        float wsum = 0.0F;
        for (std::int32_t t = t0; t < t1; ++t) {
            wsum += __bfloat162float(wts[tid + static_cast<std::int64_t>(heads) * t]);
        }
        wts_blk[tid + static_cast<std::int64_t>(heads) * b] = __float2bfloat16_rn(wsum * inv_cnt);
    }
    for (std::int32_t i = tid; i < head_dim; i += static_cast<std::int32_t>(blockDim.x)) {
        for (std::int32_t h = 0; h < heads; ++h) {
            float acc = 0.0F;
            for (std::int32_t t = t0; t < t1; ++t) {
                acc += __bfloat162float(
                    q[i + static_cast<std::int64_t>(head_dim) *
                              (h + static_cast<std::int64_t>(heads) * t)]);
            }
            q_blk[i + static_cast<std::int64_t>(head_dim) *
                          (h + static_cast<std::int64_t>(heads) * b)] =
                __float2bfloat16_rn(acc * inv_cnt);
        }
    }
}

template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_tc_d128_batch_kernel(const __nv_bfloat16* __restrict__ q,
                                        DsaIndexerBatchDesc desc,
                                        const __nv_bfloat16* __restrict__ wts, float wts_scale,
                                        float* __restrict__ out, std::int32_t heads,
                                        std::int32_t out_stride, std::int32_t lanes) {
    const std::int32_t tok_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t b        = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes) return;
    const std::int32_t n = desc.n[b];
    if (tok_base >= n) return;
    const void* k_raw     = desc.k_ptr[b];
    const float* k_scales = desc.ks_ptr[b];

    __shared__ alignas(16) __nv_bfloat16 s_q[4 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[4];
    __shared__ float s_ks[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, n - tok_base);

    if (warp < 4) {
        uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
        if (warp < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(b) * heads + warp) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[warp] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[warp + heads * b]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[warp] = 0.0F; }
        }
    }
    if constexpr (kFp8K) {
        if (tid < 64) { s_ks[tid] = (tid < tile_valid) ? k_scales[tok_base + tid] : 0.0F; }
    }

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (k_i < tile_valid) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = (lane & 15) < 4 ? (lane & 15) : 0;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (g < 4) {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 8);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 4);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 8);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 4);
        if (g == 0) {
            const std::int32_t k0      = warp * 8 + 2 * t4;
            const std::int32_t k1      = k0 + 1;
            const std::int64_t row_off = static_cast<std::int64_t>(out_stride) * b + tok_base;
            if (k0 < tile_valid) { out[row_off + k0] = kFp8K ? (v0 * s_ks[k0]) : v0; }
            if (k1 < tile_valid) { out[row_off + k1] = kFp8K ? (v1 * s_ks[k1]) : v1; }
        }
    }
}

template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_gathered_tc_d128_batch_kernel(const __nv_bfloat16* __restrict__ q,
                                                 DsaIndexerBatchDesc desc,
                                                 const __nv_bfloat16* __restrict__ wts,
                                                 float wts_scale,
                                                 const std::int32_t* __restrict__ coarse_idx,
                                                 std::int32_t k_coarse, std::int32_t group_size,
                                                 float* __restrict__ out, std::int32_t heads,
                                                 std::int32_t lanes) {
    const std::int32_t n_cand = k_coarse * group_size + group_size;
    const std::int32_t c_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t b      = static_cast<std::int32_t>(blockIdx.z);
    if (c_base >= n_cand || b >= lanes) return;

    const void* k_raw     = desc.k_ptr[b];
    const float* k_scales = desc.ks_ptr[b];
    const std::int32_t n  = desc.n[b];
    const std::int32_t pos0 = desc.start_pos[b];

    __shared__ alignas(16) __nv_bfloat16 s_q[4 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[4];
    __shared__ float s_ks[64];
    __shared__ std::int32_t s_kid[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, n_cand - c_base);
    const std::int32_t gmask      = group_size - 1;
    const std::int32_t gshift     = __ffs(group_size) - 1;
    const std::int32_t main_cands = k_coarse * group_size;
    const std::int32_t tail_base  = pos0 & ~gmask;
    const std::int32_t tail_cnt   = pos0 & gmask;
    const std::int32_t* c_col     = coarse_idx + static_cast<std::int64_t>(k_coarse) * b;

    if (warp < 4) {
        uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
        if (warp < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(b) * heads + warp) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[warp] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[warp + heads * b]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[warp] = 0.0F; }
        }
    }
    if (tid < 64) {
        std::int32_t kid = -1;
        if (tid < tile_valid) {
            const std::int32_t c = c_base + tid;
            if (c < main_cands) {
                const std::int32_t cb = c_col[c >> gshift];
                if (cb >= 0) {
                    const std::int32_t cand = (cb << gshift) + (c & gmask);
                    if (cand < pos0 && cand < n) { kid = cand; }
                }
            } else {
                const std::int32_t toff = c - main_cands;
                if (toff < tail_cnt && (tail_base + toff) < n) { kid = tail_base + toff; }
            }
        }
        s_kid[tid] = kid;
        if constexpr (kFp8K) { s_ks[tid] = kid >= 0 ? k_scales[kid] : 0.0F; }
    }
    __syncthreads();

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    const std::int32_t kid   = s_kid[k_i];
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (kid >= 0) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = (lane & 15) < 4 ? (lane & 15) : 0;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (g < 4) {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 8);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 4);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 8);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 4);
        if (g == 0) {
            const std::int32_t k0      = warp * 8 + 2 * t4;
            const std::int32_t k1      = k0 + 1;
            const std::int64_t row_off = static_cast<std::int64_t>(n_cand) * b + c_base;
            const float qnan           = __int_as_float(0x7fc00000);
            if (k0 < tile_valid) {
                out[row_off + k0] = (s_kid[k0] >= 0) ? (kFp8K ? (v0 * s_ks[k0]) : v0) : qnan;
            }
            if (k1 < tile_valid) {
                out[row_off + k1] = (s_kid[k1] >= 0) ? (kFp8K ? (v1 * s_ks[k1]) : v1) : qnan;
            }
        }
    }
}

template <bool kRemap>
__global__ void __launch_bounds__(256)
    indexer_broadcast_blk8_idx_batch_kernel(const std::int32_t* __restrict__ idx_blk,
                                            const std::int32_t* __restrict__ coarse_idx,
                                            std::int32_t k_coarse, std::int32_t coarse_group,
                                            std::int32_t* __restrict__ out_idx,
                                            DsaIndexerBatchDesc desc, std::int32_t top_k,
                                            std::int32_t k_pool, std::int32_t tokens_per_lane,
                                            std::int32_t lanes) {
    const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    if (r >= tokens_per_lane || b >= lanes) return;
    const std::int32_t pos0       = desc.start_pos[b];
    const std::int32_t causal_len = pos0 + r + 1;
    std::int32_t* dst =
        out_idx + static_cast<std::int64_t>(top_k) * (b * tokens_per_lane + r);

    if (causal_len <= top_k) {
        for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
            dst[j] = j < causal_len ? j : -1;
        }
        return;
    }

    const std::int32_t* src   = idx_blk + static_cast<std::int64_t>(k_pool) * b;
    const std::int32_t* c_col = kRemap ? (coarse_idx + static_cast<std::int64_t>(k_coarse) * b) : nullptr;
    const std::int32_t gmask  = kRemap ? (coarse_group - 1) : 0;
    const std::int32_t gshift = kRemap ? (__ffs(coarse_group) - 1) : 0;
    const std::int32_t main_c = kRemap ? (k_coarse * coarse_group) : 0;
    const std::int32_t tbase  = kRemap ? (pos0 & ~gmask) : 0;

    for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
        if (j < k_pool) {
            const std::int32_t v = src[j];
            if constexpr (kRemap) {
                if (v < 0) {
                    dst[j] = -1;
                } else if (v < main_c) {
                    const std::int32_t cb = c_col[v >> gshift];
                    dst[j]                = cb >= 0 ? ((cb << gshift) + (v & gmask)) : -1;
                } else {
                    const std::int32_t toff = v - main_c;
                    dst[j]                  = (tbase + toff) < pos0 ? (tbase + toff) : -1;
                }
            } else {
                dst[j] = v;
            }
        } else {
            const std::int32_t loc = j - k_pool;
            dst[j]                 = (loc <= r) ? (pos0 + loc) : -1;
        }
    }
}

// --- Device-descriptor variants for monolithic CUDA-Graph-captured sparse/hierarchical/tree DSA ---

static __global__ void __launch_bounds__(128)
    indexer_pool_q_blk8_batch_device_kernel(const __nv_bfloat16* __restrict__ q,
                                            const __nv_bfloat16* __restrict__ wts,
                                            __nv_bfloat16* __restrict__ q_blk,
                                            __nv_bfloat16* __restrict__ wts_blk,
                                            std::int32_t* __restrict__ len_blk,
                                            std::int32_t* __restrict__ coarse_len_blk,
                                            std::int32_t coarse_group,
                                            std::int32_t* __restrict__ fine_len_blk,
                                            std::int32_t fine_cand,
                                            const DsaGraphLayerDesc* __restrict__ d_desc,
                                            std::int32_t head_dim, std::int32_t heads,
                                            std::int32_t tokens_per_lane, std::int32_t lanes) {
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.x);
    if (b >= lanes) return;
    const std::int32_t t0  = b * tokens_per_lane;
    const std::int32_t t1  = t0 + tokens_per_lane;
    const float inv_cnt    = 1.0F / static_cast<float>(tokens_per_lane);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t pos = d_desc->start_pos[b];

    if (tid == 0) {
        len_blk[b] = (tokens_per_lane == 1) ? (pos + 1) : pos;
        if (coarse_len_blk != nullptr && coarse_group > 0) {
            coarse_len_blk[b] = pos / coarse_group;
        }
        if (fine_len_blk != nullptr && fine_cand > 0) { fine_len_blk[b] = fine_cand; }
    }
    if (tid < heads) {
        float wsum = 0.0F;
        for (std::int32_t t = t0; t < t1; ++t) {
            wsum += __bfloat162float(wts[tid + static_cast<std::int64_t>(heads) * t]);
        }
        wts_blk[tid + static_cast<std::int64_t>(heads) * b] = __float2bfloat16_rn(wsum * inv_cnt);
    }
    for (std::int32_t i = tid; i < head_dim; i += static_cast<std::int32_t>(blockDim.x)) {
        for (std::int32_t h = 0; h < heads; ++h) {
            float acc = 0.0F;
            for (std::int32_t t = t0; t < t1; ++t) {
                acc += __bfloat162float(
                    q[i + static_cast<std::int64_t>(head_dim) *
                              (h + static_cast<std::int64_t>(heads) * t)]);
            }
            q_blk[i + static_cast<std::int64_t>(head_dim) *
                          (h + static_cast<std::int64_t>(heads) * b)] =
                __float2bfloat16_rn(acc * inv_cnt);
        }
    }
}

template <bool kFp8K = false, bool kUseCoarse = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_tc_d128_batch_device_kernel(const __nv_bfloat16* __restrict__ q,
                                               const DsaGraphLayerDesc* __restrict__ d_desc,
                                               const __nv_bfloat16* __restrict__ wts,
                                               float wts_scale, float* __restrict__ out,
                                               std::int32_t heads, std::int32_t out_stride,
                                               std::int32_t lanes) {
    const std::int32_t tok_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t b        = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes) return;
    const std::int32_t n     = kUseCoarse ? d_desc->n_coarse[b] : d_desc->n[b];
    const std::int32_t limit = min(n, out_stride);
    if (tok_base >= limit) return;
    const void* k_raw     = kUseCoarse ? d_desc->ik_coarse_ptr[b] : d_desc->ik_ptr[b];
    const float* k_scales = kUseCoarse ? nullptr : d_desc->iks_ptr[b];

    __shared__ alignas(16) __nv_bfloat16 s_q[4 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[4];
    __shared__ float s_ks[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, limit - tok_base);

    if (warp < 4) {
        uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
        if (warp < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(b) * heads + warp) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[warp] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[warp + heads * b]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[warp] = 0.0F; }
        }
    }
    if constexpr (kFp8K && !kUseCoarse) {
        if (tid < 64) { s_ks[tid] = (tid < tile_valid) ? k_scales[tok_base + tid] : 0.0F; }
    }

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (k_i < tile_valid) {
        if constexpr (kFp8K && !kUseCoarse) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = (lane & 15) < 4 ? (lane & 15) : 0;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (g < 4) {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 8);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 4);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 8);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 4);
        if (g == 0) {
            const std::int32_t k0      = warp * 8 + 2 * t4;
            const std::int32_t k1      = k0 + 1;
            const std::int64_t row_off = static_cast<std::int64_t>(out_stride) * b + tok_base;
            if (k0 < tile_valid) { out[row_off + k0] = (kFp8K && !kUseCoarse) ? (v0 * s_ks[k0]) : v0; }
            if (k1 < tile_valid) { out[row_off + k1] = (kFp8K && !kUseCoarse) ? (v1 * s_ks[k1]) : v1; }
        }
    }
}

template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_gathered_tc_d128_batch_device_kernel(
        const __nv_bfloat16* __restrict__ q, const DsaGraphLayerDesc* __restrict__ d_desc,
        const __nv_bfloat16* __restrict__ wts, float wts_scale,
        const std::int32_t* __restrict__ coarse_idx, std::int32_t k_coarse,
        std::int32_t group_size, float* __restrict__ out, std::int32_t heads, std::int32_t lanes) {
    const std::int32_t n_cand = k_coarse * group_size + group_size;
    const std::int32_t c_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t b      = static_cast<std::int32_t>(blockIdx.z);
    if (c_base >= n_cand || b >= lanes) return;

    const void* k_raw       = d_desc->ik_ptr[b];
    const float* k_scales   = d_desc->iks_ptr[b];
    const std::int32_t n    = d_desc->n[b];
    const std::int32_t pos0 = d_desc->start_pos[b];

    __shared__ alignas(16) __nv_bfloat16 s_q[4 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[4];
    __shared__ float s_ks[64];
    __shared__ std::int32_t s_kid[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, n_cand - c_base);
    const std::int32_t gmask      = group_size - 1;
    const std::int32_t gshift     = __ffs(group_size) - 1;
    const std::int32_t main_cands = k_coarse * group_size;
    const std::int32_t tail_base  = pos0 & ~gmask;
    const std::int32_t tail_cnt   = pos0 & gmask;
    const std::int32_t* c_col     = coarse_idx + static_cast<std::int64_t>(k_coarse) * b;

    if (warp < 4) {
        uint4* q_dst = reinterpret_cast<uint4*>(&s_q[warp * 136]);
        if (warp < heads) {
            const uint4* q_src = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(b) * heads + warp) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[warp] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[warp + heads * b]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[warp] = 0.0F; }
        }
    }
    if (tid < 64) {
        std::int32_t kid = -1;
        if (tid < tile_valid) {
            const std::int32_t c = c_base + tid;
            if (c < main_cands) {
                const std::int32_t cb = c_col[c >> gshift];
                if (cb >= 0) {
                    const std::int32_t cand = (cb << gshift) + (c & gmask);
                    if (cand < pos0 && cand < n) { kid = cand; }
                }
            } else {
                const std::int32_t toff = c - main_cands;
                if (toff < tail_cnt && (tail_base + toff) < n) { kid = tail_base + toff; }
            }
        }
        s_kid[tid] = kid;
        if constexpr (kFp8K) { s_ks[tid] = kid >= 0 ? k_scales[kid] : 0.0F; }
    }
    __syncthreads();

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    const std::int32_t kid   = s_kid[k_i];
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (kid >= 0) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) + static_cast<std::int64_t>(kid) * 128 +
                k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = (lane & 15) < 4 ? (lane & 15) : 0;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (g < 4) {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 8);
        v0 += __shfl_xor_sync(0x0000FFFFU, v0, 4);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 8);
        v1 += __shfl_xor_sync(0x0000FFFFU, v1, 4);
        if (g == 0) {
            const std::int32_t k0      = warp * 8 + 2 * t4;
            const std::int32_t k1      = k0 + 1;
            const std::int64_t row_off = static_cast<std::int64_t>(n_cand) * b + c_base;
            const float qnan           = __int_as_float(0x7fc00000);
            if (k0 < tile_valid) {
                out[row_off + k0] = (s_kid[k0] >= 0) ? (kFp8K ? (v0 * s_ks[k0]) : v0) : qnan;
            }
            if (k1 < tile_valid) {
                out[row_off + k1] = (s_kid[k1] >= 0) ? (kFp8K ? (v1 * s_ks[k1]) : v1) : qnan;
            }
        }
    }
}

template <bool kRemap>
__global__ void __launch_bounds__(256)
    indexer_broadcast_blk8_idx_batch_device_kernel(const std::int32_t* __restrict__ idx_blk,
                                                   const std::int32_t* __restrict__ coarse_idx,
                                                   std::int32_t k_coarse, std::int32_t coarse_group,
                                                   std::int32_t* __restrict__ out_idx,
                                                   const DsaGraphLayerDesc* __restrict__ d_desc,
                                                   std::int32_t top_k, std::int32_t k_pool,
                                                   std::int32_t tokens_per_lane,
                                                   std::int32_t lanes) {
    const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    if (r >= tokens_per_lane || b >= lanes) return;
    const std::int32_t pos0       = d_desc->start_pos[b];
    const std::int32_t causal_len = pos0 + r + 1;
    std::int32_t* dst =
        out_idx + static_cast<std::int64_t>(top_k) * (b * tokens_per_lane + r);

    if (causal_len <= top_k) {
        for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
            dst[j] = j < causal_len ? j : -1;
        }
        return;
    }

    const std::int32_t* src   = idx_blk + static_cast<std::int64_t>(k_pool) * b;
    const std::int32_t* c_col = kRemap ? (coarse_idx + static_cast<std::int64_t>(k_coarse) * b) : nullptr;
    const std::int32_t gmask  = kRemap ? (coarse_group - 1) : 0;
    const std::int32_t gshift = kRemap ? (__ffs(coarse_group) - 1) : 0;
    const std::int32_t main_c = kRemap ? (k_coarse * coarse_group) : 0;
    const std::int32_t tbase  = kRemap ? (pos0 & ~gmask) : 0;

    for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < top_k; j += 256) {
        if (j < k_pool) {
            const std::int32_t v = src[j];
            if constexpr (kRemap) {
                if (v < 0) {
                    dst[j] = -1;
                } else if (v < main_c) {
                    const std::int32_t cb = c_col[v >> gshift];
                    dst[j]                = cb >= 0 ? ((cb << gshift) + (v & gmask)) : -1;
                } else {
                    const std::int32_t toff = v - main_c;
                    dst[j]                  = (tbase + toff) < pos0 ? (tbase + toff) : -1;
                }
            } else {
                dst[j] = v;
            }
        } else {
            const std::int32_t loc = j - k_pool;
            dst[j]                 = (loc <= r) ? (pos0 + loc) : -1;
        }
    }
}

template <bool kFp8K = false>
__global__ void __launch_bounds__(256, 4)
    indexer_scores_tc_d128_unpooled_batch_device_kernel(
        const __nv_bfloat16* __restrict__ q, const DsaGraphLayerDesc* __restrict__ d_desc,
        const __nv_bfloat16* __restrict__ wts, float wts_scale, float* __restrict__ out,
        std::int32_t heads, std::int32_t out_stride, std::int32_t tokens_per_lane,
        std::int32_t lanes) {
    const std::int32_t tok_base = static_cast<std::int32_t>(blockIdx.x) * 64;
    const std::int32_t t_base   = static_cast<std::int32_t>(blockIdx.y) * 4;
    const std::int32_t b        = static_cast<std::int32_t>(blockIdx.z);
    if (b >= lanes || t_base >= tokens_per_lane) return;
    const std::int32_t n     = d_desc->n[b];
    const std::int32_t limit = min(n, out_stride);
    if (tok_base >= limit) return;
    const void* k_raw     = d_desc->ik_ptr[b];
    const float* k_scales = d_desc->iks_ptr[b];

    __shared__ alignas(16) __nv_bfloat16 s_q[16 * 136];
    __shared__ alignas(16) __nv_bfloat16 s_k[64 * 136];
    __shared__ float s_w[16];
    __shared__ float s_ks[64];

    const std::int32_t tid        = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp       = tid >> 5;
    const std::int32_t lane       = tid & 31;
    const std::int32_t tile_valid = min(64, limit - tok_base);
    const std::int32_t col_base   = b * tokens_per_lane;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const std::int32_t row = warp + pass * 8;
        const std::int32_t qi  = row >> 2;
        const std::int32_t h   = row & 3;
        const std::int32_t r   = t_base + qi;
        uint4* q_dst           = reinterpret_cast<uint4*>(&s_q[row * 136]);
        if (r < tokens_per_lane && h < heads) {
            const std::int32_t col = col_base + r;
            const uint4* q_src     = reinterpret_cast<const uint4*>(
                q + (static_cast<std::int64_t>(col) * heads + h) * 128);
            if (lane < 16) { q_dst[lane] = q_src[lane]; }
            if (lane == 0) {
                s_w[row] = __bfloat162float(
                    __float2bfloat16_rn(__bfloat162float(wts[h + heads * col]) * wts_scale));
            }
        } else {
            if (lane < 16) { q_dst[lane] = make_uint4(0U, 0U, 0U, 0U); }
            if (lane == 0) { s_w[row] = 0.0F; }
        }
    }
    if constexpr (kFp8K) {
        if (tid < 64) { s_ks[tid] = (tid < tile_valid) ? k_scales[tok_base + tid] : 0.0F; }
    }

    const std::int32_t k_i   = tid >> 2;
    const std::int32_t k_seg = (tid & 3) * 32;
    uint4* k_dst             = reinterpret_cast<uint4*>(&s_k[k_i * 136 + k_seg]);
    if (k_i < tile_valid) {
        if constexpr (kFp8K) {
            const uint2* k_src = reinterpret_cast<const uint2*>(
                static_cast<const std::uint8_t*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint2 p = k_src[blk];
                k_dst[blk]    = make_uint4(detail::fp8_e4m3x2_to_bf16x2_bits(p.x & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.x >> 16),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y & 0xFFFFU),
                                           detail::fp8_e4m3x2_to_bf16x2_bits(p.y >> 16));
            }
        } else {
            const uint4* k_src = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(k_raw) +
                static_cast<std::int64_t>(tok_base + k_i) * 128 + k_seg);
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = k_src[blk]; }
        }
    } else {
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) { k_dst[blk] = zero; }
    }
    __syncthreads();

    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        const unsigned a_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row * 136 + ks + a_col]));
        const unsigned b_addr =
            static_cast<unsigned>(__cvta_generic_to_shared(&s_k[(warp * 8 + b_row) * 136 + ks + b_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(b_addr));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    const std::int32_t k0 = warp * 8 + 2 * t4;
    const std::int32_t k1 = k0 + 1;

    // Rows 0..7 (queries 0 and 1, heads 0..3)
    {
        float v0 = s_w[g] * fmaxf(s0, 0.0F);
        float v1 = s_w[g] * fmaxf(s1, 0.0F);
        v0 += __shfl_xor_sync(0xFFFFFFFFU, v0, 8);
        v0 += __shfl_xor_sync(0xFFFFFFFFU, v0, 4);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 4);
        if ((g & 3) == 0) {
            const std::int32_t qi = g >> 2;
            const std::int32_t r  = t_base + qi;
            if (r < tokens_per_lane) {
                const std::int64_t row_off =
                    static_cast<std::int64_t>(out_stride) * (col_base + r) + tok_base;
                if (k0 < tile_valid) { out[row_off + k0] = kFp8K ? (v0 * s_ks[k0]) : v0; }
                if (k1 < tile_valid) { out[row_off + k1] = kFp8K ? (v1 * s_ks[k1]) : v1; }
            }
        }
    }
    // Rows 8..15 (queries 2 and 3, heads 0..3)
    {
        float v2 = s_w[g + 8] * fmaxf(s2, 0.0F);
        float v3 = s_w[g + 8] * fmaxf(s3, 0.0F);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 4);
        v3 += __shfl_xor_sync(0xFFFFFFFFU, v3, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFU, v3, 4);
        if ((g & 3) == 0) {
            const std::int32_t qi = 2 + (g >> 2);
            const std::int32_t r  = t_base + qi;
            if (r < tokens_per_lane) {
                const std::int64_t row_off =
                    static_cast<std::int64_t>(out_stride) * (col_base + r) + tok_base;
                if (k0 < tile_valid) { out[row_off + k0] = kFp8K ? (v2 * s_ks[k0]) : v2; }
                if (k1 < tile_valid) { out[row_off + k1] = kFp8K ? (v3 * s_ks[k1]) : v3; }
            }
        }
    }
}

static __global__ void __launch_bounds__(32)
    dsa_unpooled_lens_and_tree_mask_device_kernel(float* __restrict__ scores,
                                                  std::int32_t* __restrict__ out_lens,
                                                  const DsaGraphLayerDesc* __restrict__ d_desc,
                                                  const std::int32_t* __restrict__ tree_masks,
                                                  std::int32_t out_stride,
                                                  std::int32_t tokens_per_lane,
                                                  std::int32_t lanes) {
    const std::int32_t r = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t c = static_cast<std::int32_t>(threadIdx.x);
    if (r >= tokens_per_lane || b >= lanes) return;
    const std::int32_t col_idx  = b * tokens_per_lane + r;
    const std::int32_t start_pos = d_desc->start_pos[b];
    if (c == 0) { out_lens[col_idx] = start_pos + r + 1; }
    if (tree_masks != nullptr && c < tokens_per_lane) {
        const std::int32_t n   = d_desc->n[b];
        const std::int32_t pos = start_pos + c;
        if (pos >= 0 && pos < n && pos < out_stride) {
            const std::uint32_t mask = static_cast<std::uint32_t>(tree_masks[col_idx]);
            if (((mask >> c) & 1U) == 0U) {
                scores[static_cast<std::int64_t>(col_idx) * out_stride + pos] =
                    __int_as_float(0x7fc00000);
            }
        }
    }
}

}  // namespace infernix::ops
