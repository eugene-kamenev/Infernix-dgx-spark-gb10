#pragma once

#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 sparse-attention indexer scores (design §4; ds41_ref.py `Layer.indexer`). For
 * every reachable compressed position d and query position t:
 *
 *   score[d, t] = sum_h relu( sum_i q[i, h, t] * k[i, d] ) * wts[h, t]      (h in [0, 32))
 *
 * q is the fp4-quantized index query BF16 [head_dim = 128, heads = 32, T] (the rope'd
 * wq_b output); k is the fp4-quantized index key BF16 [head_dim, n]; wts is BF16 [heads, T]
 * (the weights projection). The reference scales it by Dh^-0.5 * H^-0.5 in BF16
 * (`F.linear(x, proj) * c`), so the score uses bf16(wts * wts_scale): the program passes the
 * linear's output and the scale, and the Op reproduces that rounding. The output is FP32
 * [n, T] (the logits before the reachability mask and the top-k / candidate-block selection,
 * which the select Op applies). All arithmetic is FP32 from the represented BF16 inputs; the
 * oracle is the same formula in FP64. head_dim, heads, n, T > 0; wts_scale finite; the
 * tensors are contiguous.
 */
void indexer_scores(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                    std::int32_t heads, std::int32_t head_dim, float wts_scale,
                    cudaStream_t stream = nullptr, const Tensor* k_scales = nullptr);

/**
 * Pool consecutive indexer queries in blocks of 8 tokens for prefill QsaBlk8Pool.
 * q: BF16 [head_dim, heads, T]; wts: BF16 [heads, T];
 * q_blk: BF16 [head_dim, heads, B]; wts_blk: BF16 [heads, B];
 * len_blk: I32 [B] (= start_pos + b * 8);
 * coarse_len_blk: optional I32 [B] (= (start_pos + b * 8) / coarse_group when coarse_group > 0).
 */
void indexer_pool_q_blk8(const Tensor& q, const Tensor& wts, Tensor& q_blk, Tensor& wts_blk,
                         Tensor& len_blk, std::int32_t start_pos, cudaStream_t stream = nullptr,
                         Tensor* coarse_len_blk = nullptr, std::int32_t coarse_group = 0,
                         Tensor* fine_len_blk = nullptr, std::int32_t fine_cand = 0);

/**
 * Pool consecutive indexer keys (BF16 or FP8_E4M3FN with k_scales) into coarse mean keys
 * BF16 [head_dim, n_coarse] with group_size tokens per coarse block (QsaHier64_16).
 */
void indexer_pool_k_coarse(const Tensor& k, Tensor& k_coarse, std::int32_t group_size,
                           cudaStream_t stream = nullptr, const Tensor* k_scales = nullptr);

/**
 * Score pooled indexer queries q [head_dim, heads, B] against gathered candidate keys selected
 * by coarse_idx I32 [k_coarse, B] (expanding each coarse block to group_size tokens) plus any
 * causal tail tokens [((start_pos+8b)&~(G-1)), start_pos+8b). Invalid slots receive NaN.
 * out: FP32 [k_coarse * group_size + group_size, B].
 */
void indexer_scores_gathered(const Tensor& q, const Tensor& k, const Tensor& wts,
                             const Tensor& coarse_idx, std::int32_t start_pos,
                             std::int32_t group_size, Tensor& out, std::int32_t heads,
                             std::int32_t head_dim, float wts_scale,
                             cudaStream_t stream = nullptr, const Tensor* k_scales = nullptr);

/**
 * Broadcast block-8 pooled top-k indices idx_blk [k_pool, B] (k_pool == top_k - 8) to per-token
 * out_idx [top_k, T], enforcing strict causality and appending the local block keys [pos0..pos0+r].
 * If coarse_idx != nullptr (QsaHier64_16), remaps candidate slot indices through coarse_idx.
 */
void indexer_broadcast_blk8_idx(const Tensor& idx_blk, Tensor& out_idx, std::int32_t start_pos,
                                cudaStream_t stream = nullptr, const Tensor* coarse_idx = nullptr,
                                std::int32_t coarse_group = 0);

/**
 * Expand cached historical top-k indices cached_idx [top_k] (first k_hist entries < base_pos,
 * ascending) into out_idx [top_k, T] for consecutive decode tokens [pos .. pos + T - 1],
 * appending exact causal recent tokens [base_pos .. pos + t] in ascending order and padding
 * remaining slots with -1. Requires base_pos <= pos and (pos + T - base_pos) <= (top_k - k_hist).
 */
void indexer_expand_cached_idx(const Tensor& cached_idx, Tensor& out_idx, std::int32_t k_hist,
                               std::int32_t base_pos, std::int32_t pos,
                               cudaStream_t stream = nullptr);

struct DsaIndexerBatchDesc {
    static constexpr std::int32_t kMaxLanes = 8;
    const void* k_ptr[kMaxLanes]{};
    const float* ks_ptr[kMaxLanes]{};
    std::int32_t n[kMaxLanes]{};
    std::int32_t start_pos[kMaxLanes]{};
};

void indexer_pool_q_blk8_batch(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                               const Tensor& wts, Tensor& q_blk, Tensor& wts_blk, Tensor& len_blk,
                               const DsaIndexerBatchDesc& desc, cudaStream_t stream = nullptr,
                               Tensor* coarse_len_blk = nullptr, std::int32_t coarse_group = 0,
                               Tensor* fine_len_blk = nullptr, std::int32_t fine_cand = 0);

void indexer_scores_batch(std::int32_t lanes, const Tensor& q, const DsaIndexerBatchDesc& desc,
                          const Tensor& wts, Tensor& out, std::int32_t heads, std::int32_t head_dim,
                          float wts_scale, bool fp8_k, std::int32_t max_n,
                          cudaStream_t stream = nullptr);

void indexer_scores_gathered_batch(std::int32_t lanes, const Tensor& q,
                                   const DsaIndexerBatchDesc& desc, const Tensor& wts,
                                   const Tensor& coarse_idx, std::int32_t group_size, Tensor& out,
                                   std::int32_t heads, std::int32_t head_dim, float wts_scale,
                                   bool fp8_k, cudaStream_t stream = nullptr);

void indexer_broadcast_blk8_idx_batch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                      const Tensor& idx_blk, Tensor& out_idx,
                                      const DsaIndexerBatchDesc& desc,
                                      cudaStream_t stream = nullptr,
                                      const Tensor* coarse_idx = nullptr,
                                      std::int32_t coarse_group = 0);

// Device-descriptor variants for monolithic CUDA-Graph-captured sparse/hierarchical/tree DSA.
void indexer_pool_q_blk8_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                      const Tensor& q, const Tensor& wts, Tensor& q_blk,
                                      Tensor& wts_blk, Tensor& len_blk,
                                      const DsaGraphLayerDesc* d_desc,
                                      cudaStream_t stream = nullptr,
                                      Tensor* coarse_len_blk = nullptr,
                                      std::int32_t coarse_group = 0,
                                      Tensor* fine_len_blk = nullptr,
                                      std::int32_t fine_cand = 0);

void indexer_scores_batch_device(std::int32_t lanes, const Tensor& q,
                                 const DsaGraphLayerDesc* d_desc, bool use_coarse,
                                 const Tensor& wts, Tensor& out, std::int32_t heads,
                                 std::int32_t head_dim, float wts_scale, bool fp8_k,
                                 std::int32_t bucket_n, cudaStream_t stream = nullptr);

void indexer_scores_gathered_batch_device(std::int32_t lanes, const Tensor& q,
                                          const DsaGraphLayerDesc* d_desc, const Tensor& wts,
                                          const Tensor& coarse_idx, std::int32_t group_size,
                                          Tensor& out, std::int32_t heads, std::int32_t head_dim,
                                          float wts_scale, bool fp8_k,
                                          cudaStream_t stream = nullptr);

void indexer_broadcast_blk8_idx_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                             const Tensor& idx_blk, Tensor& out_idx,
                                             const DsaGraphLayerDesc* d_desc,
                                             cudaStream_t stream = nullptr,
                                             const Tensor* coarse_idx = nullptr,
                                             std::int32_t coarse_group = 0);

void indexer_scores_unpooled_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                          const Tensor& q, const DsaGraphLayerDesc* d_desc,
                                          const Tensor& wts, Tensor& out, Tensor& out_lens,
                                          std::int32_t heads, std::int32_t head_dim,
                                          float wts_scale, bool fp8_k, std::int32_t bucket_n,
                                          const std::int32_t* tree_masks = nullptr,
                                          cudaStream_t stream = nullptr);

}  // namespace infernix::ops
