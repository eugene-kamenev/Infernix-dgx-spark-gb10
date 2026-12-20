#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk DSA sparse MQA attention (reference `sparse_mqa.py`): for every query column t and
 * query head h, over the selected KV rows `idx[j, t]` (ascending, -1 padded):
 *
 *   score[j]   = scale * sum_d fp32(q[d, h, t]) * fp32(k[d, idx[j, t]])       // idx < 0 selects nothing
 *   m          = max_j score[j]
 *   p[j]       = exp(score[j] - m)
 *   l          = sum_j p[j]
 *   out[d,h,t] = bf16( (sum_j p[j] * fp32(v[d, idx[j, t]])) / l )              // 0 when l == 0
 *
 * q/out are contiguous BF16 [D, H, T]; k/v are contiguous BF16 [D, n] (single KV head); idx is
 * contiguous I32 [K, T] with values in [0, n) or -1. All arithmetic is FP32 from the represented
 * BF16 inputs; the output is rounded once to BF16. scale finite; K > 0; T > 0; n > 0.
 */
void dsa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                   Tensor& out, float scale, cudaStream_t stream = nullptr);

/**
 * Same attention with identity causal keys when `idx` is null (all keys `0 .. start_position + t`
 * are attended without materializing an index tensor).
 */
void dsa_attention_maybe_sparse(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor* idx, std::int32_t start_position, Tensor& out,
                                float scale, cudaStream_t stream = nullptr,
                                WorkspaceArena* workspace = nullptr,
                                const Tensor* k_scales = nullptr,
                                const Tensor* v_scales = nullptr,
                                bool batch_split_attention = false);

/**
 * Row-quantize BF16 [D, T] to FP8 E4M3FN [D, T] with per-row FP32 scales [T] (`scale = max(|row|)/448`).
 * `D` must be positive and a multiple of 8.
 */
void dsa_quantize_fp8_rows(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                           cudaStream_t stream = nullptr);

/**
 * Fused single-launch K/V/IK cache append for prefill & MTP: copies or FP8-quantizes k_bf16 and
 * v_bf16 into k_dst/v_dst, and optionally applies LayerNorm (when ik_norm_w != nullptr) before
 * copying or FP8-quantizing ik_in_bf16 into ik_dst — eliminating intermediate BF16 IK DRAM traffic.
 */
void dsa_append_kvi_fused(const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_in_bf16,
                          const Tensor* ik_norm_w, const Tensor* ik_norm_b, float norm_eps,
                          Tensor& k_dst, Tensor& v_dst, Tensor& ik_dst, Tensor* ks_dst,
                          Tensor* vs_dst, Tensor* iks_dst, cudaStream_t stream = nullptr);

struct DsaBatchCacheTargets {
    static constexpr std::int32_t kMaxLanes = 8;
    void* k_dst[kMaxLanes]{};
    void* v_dst[kMaxLanes]{};
    void* ik_dst[kMaxLanes]{};
    float* ks_dst[kMaxLanes]{};
    float* vs_dst[kMaxLanes]{};
    float* iks_dst[kMaxLanes]{};
};

/**
 * Fused multi-lane K/V/IK cache append for batched decode (lanes <= 8): appends all B lanes'
 * K, V, and IK rows (BF16 or FP8 E4M3FN + scales) in ONE single kernel launch per DSA layer.
 */
void dsa_batch_append_kvi(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& k_bf16,
                          const Tensor& v_bf16, const Tensor& ik_bf16,
                          const DsaBatchCacheTargets& targets, bool fp8_kv, bool fp8_ik,
                          cudaStream_t stream = nullptr);

/** Fill contiguous I32 `lens[i] = start_value + i` on device (avoids host-stack async memcpy). */
void fill_causal_lens(Tensor& lens, std::int32_t start_value, cudaStream_t stream = nullptr);

} // namespace infernix::ops
