// infernix::ops - DeepSeek-V4.1 indexer scores wrapper: validation and launcher dispatch
// (ds41_ref.py Layer.indexer).
#include "infernix/ops/indexer_scores.h"

#include "ops/launcher/indexer_scores.h"

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::ops {

void indexer_scores(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                    std::int32_t heads, std::int32_t head_dim, float wts_scale, cudaStream_t stream,
                    const Tensor* k_scales) {
    if (heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("indexer_scores: heads and head_dim must be positive");
    }
    if (q.data == nullptr || q.dtype != DType::BF16 || q.ne[0] != head_dim || q.ne[1] != heads ||
        q.ne[2] <= 0 || q.ne[3] != 1 || !q.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: q must be contiguous BF16 [head_dim, heads, T]");
    }
    const std::int32_t columns = q.ne[2];
    const bool fp8_k = (k.dtype == DType::FP8_E4M3FN);
    if (k.data == nullptr || (!fp8_k && k.dtype != DType::BF16) || k.ne[0] != head_dim ||
        k.ne[1] <= 0 || k.ne[2] != 1 || k.ne[3] != 1 || !k.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: k must be contiguous BF16 or FP8_E4M3FN [head_dim, n]");
    }
    if (fp8_k && (k_scales == nullptr || k_scales->data == nullptr ||
                  k_scales->dtype != DType::FP32 || !k_scales->is_contiguous() ||
                  k_scales->ne[0] != k.ne[1])) {
        throw std::invalid_argument("indexer_scores: FP8 k requires contiguous FP32 [n] k_scales");
    }
    if (wts.data == nullptr || wts.dtype != DType::BF16 || wts.ne[0] != heads ||
        wts.ne[1] != columns || wts.ne[2] != 1 || wts.ne[3] != 1 || !wts.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: wts must be contiguous BF16 [heads, T]");
    }
    if (out.data == nullptr || out.dtype != DType::FP32 || out.ne[0] != k.ne[1] ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: out must be contiguous FP32 [n, T]");
    }
    if (!std::isfinite(wts_scale)) {
        throw std::invalid_argument("indexer_scores: wts_scale must be finite");
    }
    detail::indexer_scores_launch(q, k, wts, out, heads, head_dim, wts_scale, 0, stream, k_scales);
}

void indexer_pool_q_blk8(const Tensor& q, const Tensor& wts, Tensor& q_blk, Tensor& wts_blk,
                         Tensor& len_blk, std::int32_t start_pos, cudaStream_t stream,
                         Tensor* coarse_len_blk, std::int32_t coarse_group,
                         Tensor* fine_len_blk, std::int32_t fine_cand) {
    if (q.data == nullptr || q.dtype != DType::BF16 || !q.is_contiguous() ||
        wts.data == nullptr || wts.dtype != DType::BF16 || !wts.is_contiguous() ||
        q_blk.data == nullptr || q_blk.dtype != DType::BF16 || !q_blk.is_contiguous() ||
        wts_blk.data == nullptr || wts_blk.dtype != DType::BF16 || !wts_blk.is_contiguous() ||
        len_blk.data == nullptr || len_blk.dtype != DType::I32 || !len_blk.is_contiguous()) {
        throw std::invalid_argument("indexer_pool_q_blk8: invalid tensor dtypes/contiguity");
    }
    const std::int32_t d = q.ne[0], h = q.ne[1], t = q.ne[2];
    const std::int32_t b = (t + 7) / 8;
    if (d <= 0 || h <= 0 || t <= 0 || q_blk.ne[0] != d || q_blk.ne[1] != h || q_blk.ne[2] != b ||
        wts.ne[0] != h || wts.ne[1] != t || wts_blk.ne[0] != h || wts_blk.ne[1] != b ||
        len_blk.ne[0] != b) {
        throw std::invalid_argument("indexer_pool_q_blk8: shape mismatch");
    }
    if (coarse_len_blk != nullptr &&
        (coarse_len_blk->data == nullptr || coarse_len_blk->dtype != DType::I32 ||
         coarse_len_blk->ne[0] != b || coarse_group <= 0)) {
        throw std::invalid_argument("indexer_pool_q_blk8: invalid coarse_len_blk");
    }
    if (fine_len_blk != nullptr &&
        (fine_len_blk->data == nullptr || fine_len_blk->dtype != DType::I32 ||
         fine_len_blk->ne[0] != b || fine_cand <= 0)) {
        throw std::invalid_argument("indexer_pool_q_blk8: invalid fine_len_blk");
    }
    detail::indexer_pool_q_blk8_launch(q, wts, q_blk, wts_blk, len_blk, start_pos, stream,
                                       coarse_len_blk, coarse_group, fine_len_blk, fine_cand);
}

void indexer_pool_k_coarse(const Tensor& k, Tensor& k_coarse, std::int32_t group_size,
                           cudaStream_t stream, const Tensor* k_scales) {
    const bool fp8_k = (k.dtype == DType::FP8_E4M3FN);
    if (k.data == nullptr || (!fp8_k && k.dtype != DType::BF16) || !k.is_contiguous() ||
        k_coarse.data == nullptr || k_coarse.dtype != DType::BF16 || !k_coarse.is_contiguous()) {
        throw std::invalid_argument("indexer_pool_k_coarse: invalid tensor dtypes/contiguity");
    }
    if (group_size <= 0 || k.ne[0] <= 0 || k_coarse.ne[0] != k.ne[0] ||
        k_coarse.ne[1] <= 0 || k_coarse.ne[1] * group_size > k.ne[1]) {
        throw std::invalid_argument("indexer_pool_k_coarse: shape/group mismatch");
    }
    if (fp8_k && (k_scales == nullptr || k_scales->data == nullptr ||
                  k_scales->dtype != DType::FP32 || k_scales->ne[0] != k.ne[1])) {
        throw std::invalid_argument("indexer_pool_k_coarse: FP8 k requires FP32 [n] k_scales");
    }
    detail::indexer_pool_k_coarse_launch(k, k_coarse, group_size, stream, k_scales);
}

void indexer_scores_gathered(const Tensor& q, const Tensor& k, const Tensor& wts,
                             const Tensor& coarse_idx, std::int32_t start_pos,
                             std::int32_t group_size, Tensor& out, std::int32_t heads,
                             std::int32_t head_dim, float wts_scale, cudaStream_t stream,
                             const Tensor* k_scales) {
    const bool fp8_k = (k.dtype == DType::FP8_E4M3FN);
    if (heads <= 0 || head_dim <= 0 || group_size <= 0 || (group_size & (group_size - 1)) != 0 ||
        !std::isfinite(wts_scale)) {
        throw std::invalid_argument("indexer_scores_gathered: invalid scalar arguments");
    }
    if (q.data == nullptr || q.dtype != DType::BF16 || !q.is_contiguous() ||
        q.ne[0] != head_dim || q.ne[1] != heads || q.ne[2] <= 0) {
        throw std::invalid_argument("indexer_scores_gathered: invalid q");
    }
    const std::int32_t b = q.ne[2];
    if (k.data == nullptr || (!fp8_k && k.dtype != DType::BF16) || !k.is_contiguous() ||
        k.ne[0] != head_dim || k.ne[1] <= 0) {
        throw std::invalid_argument("indexer_scores_gathered: invalid k");
    }
    if (fp8_k && (k_scales == nullptr || k_scales->data == nullptr ||
                  k_scales->dtype != DType::FP32 || k_scales->ne[0] != k.ne[1])) {
        throw std::invalid_argument("indexer_scores_gathered: FP8 k requires k_scales");
    }
    if (wts.data == nullptr || wts.dtype != DType::BF16 || !wts.is_contiguous() ||
        wts.ne[0] != heads || wts.ne[1] != b) {
        throw std::invalid_argument("indexer_scores_gathered: invalid wts");
    }
    if (coarse_idx.data == nullptr || coarse_idx.dtype != DType::I32 ||
        !coarse_idx.is_contiguous() || coarse_idx.ne[0] <= 0 || coarse_idx.ne[1] != b) {
        throw std::invalid_argument("indexer_scores_gathered: invalid coarse_idx");
    }
    const std::int32_t n_cand = coarse_idx.ne[0] * group_size + group_size;
    if (out.data == nullptr || out.dtype != DType::FP32 || !out.is_contiguous() ||
        out.ne[0] != n_cand || out.ne[1] != b) {
        throw std::invalid_argument("indexer_scores_gathered: invalid out");
    }
    detail::indexer_scores_gathered_launch(q, k, wts, coarse_idx, start_pos, group_size, out,
                                           heads, head_dim, wts_scale, stream, k_scales);
}

void indexer_broadcast_blk8_idx(const Tensor& idx_blk, Tensor& out_idx, std::int32_t start_pos,
                                cudaStream_t stream, const Tensor* coarse_idx,
                                std::int32_t coarse_group) {
    if (idx_blk.data == nullptr || idx_blk.dtype != DType::I32 || !idx_blk.is_contiguous() ||
        out_idx.data == nullptr || out_idx.dtype != DType::I32 || !out_idx.is_contiguous()) {
        throw std::invalid_argument("indexer_broadcast_blk8_idx: invalid dtypes/contiguity");
    }
    const std::int32_t k_pool = idx_blk.ne[0], b = idx_blk.ne[1];
    const std::int32_t top_k = out_idx.ne[0], t = out_idx.ne[1];
    const bool valid_k_pool = (t == 1) ? (k_pool == top_k - 1 || k_pool == top_k - 8)
                                       : (k_pool == top_k - 8);
    if (top_k <= 8 || !valid_k_pool || t <= 0 || b != (t + 7) / 8) {
        throw std::invalid_argument("indexer_broadcast_blk8_idx: shape mismatch");
    }
    if (coarse_idx != nullptr &&
        (coarse_idx->data == nullptr || coarse_idx->dtype != DType::I32 ||
         !coarse_idx->is_contiguous() || coarse_idx->ne[0] <= 0 || coarse_idx->ne[1] != b ||
         coarse_group <= 0 || (coarse_group & (coarse_group - 1)) != 0)) {
        throw std::invalid_argument("indexer_broadcast_blk8_idx: invalid coarse_idx");
    }
    detail::indexer_broadcast_blk8_idx_launch(idx_blk, out_idx, start_pos, stream, coarse_idx,
                                              coarse_group);
}

void indexer_expand_cached_idx(const Tensor& cached_idx, Tensor& out_idx, std::int32_t k_hist,
                               std::int32_t base_pos, std::int32_t pos, cudaStream_t stream) {
    if (cached_idx.data == nullptr || cached_idx.dtype != DType::I32 ||
        !cached_idx.is_contiguous() || out_idx.data == nullptr || out_idx.dtype != DType::I32 ||
        !out_idx.is_contiguous()) {
        throw std::invalid_argument("indexer_expand_cached_idx: invalid dtypes/contiguity");
    }
    const std::int32_t top_k = out_idx.ne[0], tokens = out_idx.ne[1];
    if (top_k <= 0 || tokens <= 0 || k_hist < 0 || k_hist > top_k || cached_idx.ne[0] < k_hist ||
        base_pos < 0 || pos < base_pos || (pos + tokens - base_pos) > (top_k - k_hist)) {
        throw std::invalid_argument("indexer_expand_cached_idx: invalid bounds/shapes");
    }
    detail::indexer_expand_cached_idx_launch(cached_idx, out_idx, k_hist, base_pos, pos, stream);
}

void indexer_pool_q_blk8_batch(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                               const Tensor& wts, Tensor& q_blk, Tensor& wts_blk, Tensor& len_blk,
                               const DsaIndexerBatchDesc& desc, cudaStream_t stream,
                               Tensor* coarse_len_blk, std::int32_t coarse_group,
                               Tensor* fine_len_blk, std::int32_t fine_cand) {
    if (lanes <= 0 || lanes > DsaIndexerBatchDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 8) {
        throw std::invalid_argument("indexer_pool_q_blk8_batch: invalid lanes/tokens_per_lane");
    }
    detail::indexer_pool_q_blk8_batch_launch(lanes, tokens_per_lane, q, wts, q_blk, wts_blk,
                                             len_blk, desc, stream, coarse_len_blk, coarse_group,
                                             fine_len_blk, fine_cand);
}

void indexer_scores_batch(std::int32_t lanes, const Tensor& q, const DsaIndexerBatchDesc& desc,
                          const Tensor& wts, Tensor& out, std::int32_t heads, std::int32_t head_dim,
                          float wts_scale, bool fp8_k, std::int32_t max_n, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaIndexerBatchDesc::kMaxLanes || head_dim != 128 || heads <= 0 ||
        heads > 4 || max_n <= 0) {
        throw std::invalid_argument("indexer_scores_batch: invalid arguments");
    }
    detail::indexer_scores_batch_launch(lanes, q, desc, wts, out, heads, head_dim, wts_scale, fp8_k,
                                        max_n, stream);
}

void indexer_scores_gathered_batch(std::int32_t lanes, const Tensor& q,
                                   const DsaIndexerBatchDesc& desc, const Tensor& wts,
                                   const Tensor& coarse_idx, std::int32_t group_size, Tensor& out,
                                   std::int32_t heads, std::int32_t head_dim, float wts_scale,
                                   bool fp8_k, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaIndexerBatchDesc::kMaxLanes || head_dim != 128 || heads <= 0 ||
        heads > 4 || group_size <= 0 || (group_size & (group_size - 1)) != 0) {
        throw std::invalid_argument("indexer_scores_gathered_batch: invalid arguments");
    }
    detail::indexer_scores_gathered_batch_launch(lanes, q, desc, wts, coarse_idx, group_size, out,
                                                 heads, head_dim, wts_scale, fp8_k, stream);
}

void indexer_broadcast_blk8_idx_batch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                      const Tensor& idx_blk, Tensor& out_idx,
                                      const DsaIndexerBatchDesc& desc, cudaStream_t stream,
                                      const Tensor* coarse_idx, std::int32_t coarse_group) {
    if (lanes <= 0 || lanes > DsaIndexerBatchDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 8) {
        throw std::invalid_argument("indexer_broadcast_blk8_idx_batch: invalid arguments");
    }
    detail::indexer_broadcast_blk8_idx_batch_launch(lanes, tokens_per_lane, idx_blk, out_idx, desc,
                                                    stream, coarse_idx, coarse_group);
}

void indexer_pool_q_blk8_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                      const Tensor& q, const Tensor& wts, Tensor& q_blk,
                                      Tensor& wts_blk, Tensor& len_blk,
                                      const DsaGraphLayerDesc* d_desc, cudaStream_t stream,
                                      Tensor* coarse_len_blk, std::int32_t coarse_group,
                                      Tensor* fine_len_blk, std::int32_t fine_cand) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 8 || d_desc == nullptr) {
        throw std::invalid_argument("indexer_pool_q_blk8_batch_device: invalid arguments");
    }
    detail::indexer_pool_q_blk8_batch_device_launch(lanes, tokens_per_lane, q, wts, q_blk, wts_blk,
                                                    len_blk, d_desc, stream, coarse_len_blk,
                                                    coarse_group, fine_len_blk, fine_cand);
}

void indexer_scores_batch_device(std::int32_t lanes, const Tensor& q,
                                 const DsaGraphLayerDesc* d_desc, bool use_coarse,
                                 const Tensor& wts, Tensor& out, std::int32_t heads,
                                 std::int32_t head_dim, float wts_scale, bool fp8_k,
                                 std::int32_t bucket_n, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || d_desc == nullptr ||
        head_dim != 128 || heads <= 0 || heads > 4 || bucket_n <= 0) {
        throw std::invalid_argument("indexer_scores_batch_device: invalid arguments");
    }
    detail::indexer_scores_batch_device_launch(lanes, q, d_desc, use_coarse, wts, out, heads,
                                               head_dim, wts_scale, fp8_k, bucket_n, stream);
}

void indexer_scores_gathered_batch_device(std::int32_t lanes, const Tensor& q,
                                          const DsaGraphLayerDesc* d_desc, const Tensor& wts,
                                          const Tensor& coarse_idx, std::int32_t group_size,
                                          Tensor& out, std::int32_t heads, std::int32_t head_dim,
                                          float wts_scale, bool fp8_k, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || d_desc == nullptr ||
        head_dim != 128 || heads <= 0 || heads > 4 || group_size <= 0 ||
        (group_size & (group_size - 1)) != 0) {
        throw std::invalid_argument("indexer_scores_gathered_batch_device: invalid arguments");
    }
    detail::indexer_scores_gathered_batch_device_launch(lanes, q, d_desc, wts, coarse_idx,
                                                        group_size, out, heads, head_dim, wts_scale,
                                                        fp8_k, stream);
}

void indexer_broadcast_blk8_idx_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                             const Tensor& idx_blk, Tensor& out_idx,
                                             const DsaGraphLayerDesc* d_desc, cudaStream_t stream,
                                             const Tensor* coarse_idx, std::int32_t coarse_group) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 8 || d_desc == nullptr) {
        throw std::invalid_argument("indexer_broadcast_blk8_idx_batch_device: invalid arguments");
    }
    detail::indexer_broadcast_blk8_idx_batch_device_launch(lanes, tokens_per_lane, idx_blk, out_idx,
                                                           d_desc, stream, coarse_idx,
                                                           coarse_group);
}

void indexer_scores_unpooled_batch_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                          const Tensor& q, const DsaGraphLayerDesc* d_desc,
                                          const Tensor& wts, Tensor& out, Tensor& out_lens,
                                          std::int32_t heads, std::int32_t head_dim,
                                          float wts_scale, bool fp8_k, std::int32_t bucket_n,
                                          const std::int32_t* tree_masks, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 16 || d_desc == nullptr || head_dim != 128 || heads <= 0 || heads > 4 ||
        bucket_n <= 0) {
        throw std::invalid_argument("indexer_scores_unpooled_batch_device: invalid arguments");
    }
    detail::indexer_scores_unpooled_batch_device_launch(
        lanes, tokens_per_lane, q, d_desc, wts, out, out_lens, heads, head_dim, wts_scale, fp8_k,
        bucket_n, tree_masks, stream);
}

}  // namespace infernix::ops
