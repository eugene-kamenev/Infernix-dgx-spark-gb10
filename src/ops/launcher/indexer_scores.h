#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 indexer scores Op
// (ds41_ref.py Layer.indexer).

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void indexer_scores_launch(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                           std::int32_t heads, std::int32_t head_dim, float wts_scale,
                           std::int32_t multiprocessor_count, cudaStream_t stream,
                           const Tensor* k_scales = nullptr);

void indexer_pool_q_blk8_launch(const Tensor& q, const Tensor& wts, Tensor& q_blk, Tensor& wts_blk,
                                Tensor& len_blk, std::int32_t start_pos, cudaStream_t stream,
                                Tensor* coarse_len_blk, std::int32_t coarse_group,
                                Tensor* fine_len_blk, std::int32_t fine_cand);

void indexer_pool_k_coarse_launch(const Tensor& k, Tensor& k_coarse, std::int32_t group_size,
                                  cudaStream_t stream, const Tensor* k_scales);

void indexer_scores_gathered_launch(const Tensor& q, const Tensor& k, const Tensor& wts,
                                    const Tensor& coarse_idx, std::int32_t start_pos,
                                    std::int32_t group_size, Tensor& out, std::int32_t heads,
                                    std::int32_t head_dim, float wts_scale, cudaStream_t stream,
                                    const Tensor* k_scales);

void indexer_broadcast_blk8_idx_launch(const Tensor& idx_blk, Tensor& out_idx,
                                       std::int32_t start_pos, cudaStream_t stream,
                                       const Tensor* coarse_idx, std::int32_t coarse_group);

void indexer_expand_cached_idx_launch(const Tensor& cached_idx, Tensor& out_idx,
                                      std::int32_t k_hist, std::int32_t base_pos,
                                      std::int32_t pos, cudaStream_t stream);

}  // namespace infernix::ops::detail
