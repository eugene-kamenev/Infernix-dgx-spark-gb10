// infernix::ops - NemoChonk DSA sparse MQA attention wrapper.
#include "infernix/ops/dsa_attention.h"

#include "ops/launcher/dsa_attention.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void dsa_attention_maybe_sparse(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor* idx, std::int32_t start_position, Tensor& out,
                                float scale, cudaStream_t stream, WorkspaceArena* workspace,
                                const Tensor* k_scales, const Tensor* v_scales,
                                bool batch_split_attention, const std::int32_t* tree_masks) {
    if (q.data == nullptr || q.dtype != DType::BF16 || !q.is_contiguous() ||
        out.data == nullptr || out.dtype != DType::BF16 || !out.is_contiguous()) {
        throw std::invalid_argument("dsa_attention: q/out must be contiguous BF16");
    }
    const bool fp8_kv = (k.dtype == DType::FP8_E4M3FN || v.dtype == DType::FP8_E4M3FN);
    if (fp8_kv) {
        if (k.data == nullptr || v.data == nullptr || k.dtype != DType::FP8_E4M3FN ||
            v.dtype != DType::FP8_E4M3FN || !k.is_contiguous() || !v.is_contiguous()) {
            throw std::invalid_argument("dsa_attention: FP8 k/v must both be contiguous FP8_E4M3FN");
        }
        if (k_scales == nullptr || v_scales == nullptr || k_scales->data == nullptr ||
            v_scales->data == nullptr || k_scales->dtype != DType::FP32 ||
            v_scales->dtype != DType::FP32 || !k_scales->is_contiguous() ||
            !v_scales->is_contiguous() || k_scales->ne[0] != k.ne[1] ||
            v_scales->ne[0] != v.ne[1]) {
            throw std::invalid_argument("dsa_attention: FP8 k/v require contiguous FP32 [n] scales");
        }
    } else {
        if (k.data == nullptr || v.data == nullptr || k.dtype != DType::BF16 ||
            v.dtype != DType::BF16 || !k.is_contiguous() || !v.is_contiguous()) {
            throw std::invalid_argument("dsa_attention: k/v must be contiguous BF16");
        }
    }
    const std::int32_t d = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const std::int32_t n = k.ne[1];
    if (d <= 0 || heads <= 0 || tokens <= 0 || n <= 0) {
        throw std::invalid_argument("dsa_attention: invalid shapes");
    }
    if (idx != nullptr) {
        if (idx->data == nullptr || idx->dtype != DType::I32 || !idx->is_contiguous()) {
            throw std::invalid_argument("dsa_attention: idx must be contiguous I32");
        }
        const std::int32_t topk = idx->ne[0];
        if (topk <= 0 || topk > 4096 || idx->ne[1] != tokens || idx->ne[2] != 1 || idx->ne[3] != 1) {
            throw std::invalid_argument("dsa_attention: expected idx [K,T]");
        }
    } else if (n > 4096 || start_position < 0) {
        throw std::invalid_argument("dsa_attention: identity mode requires n <= 4096 and start_position >= 0");
    }
    if (q.ne[3] != 1 || k.ne[0] != d || k.ne[2] != 1 || k.ne[3] != 1 || v.ne[0] != d ||
        v.ne[1] != n || v.ne[2] != 1 || v.ne[3] != 1 || out.ne[0] != d || out.ne[1] != heads ||
        out.ne[2] != tokens || out.ne[3] != 1) {
        throw std::invalid_argument("dsa_attention: expected q/out [D,H,T], k/v [D,n], idx [K,T]");
    }
    if (!std::isfinite(scale)) { throw std::invalid_argument("dsa_attention: scale must be finite"); }
    detail::dsa_attention_launch(q, k, v, idx, start_position, out, scale, stream, workspace,
                                 k_scales, v_scales, batch_split_attention, tree_masks);
}

void dsa_mask_indexer_scores_tree(Tensor& scores, const std::int32_t* tree_masks,
                                  std::int32_t start_position, cudaStream_t stream) {
    if (scores.data == nullptr || scores.dtype != DType::FP32 || !scores.is_contiguous() ||
        tree_masks == nullptr || scores.ne[1] <= 0 || scores.ne[1] > 32) {
        throw std::invalid_argument("dsa_mask_indexer_scores_tree: invalid arguments");
    }
    detail::dsa_mask_indexer_scores_tree_launch(scores, tree_masks, start_position, stream);
}

void dsa_compact_tree_kv(std::int32_t layers, const DsaCompactTreeTargets& targets,
                         std::int32_t start_position, std::int32_t kd, std::int32_t id,
                         bool fp8_kv, bool fp8_ik, const std::int32_t* accepted_path,
                         std::int32_t kept, cudaStream_t stream) {
    if (layers <= 0 || layers > DsaCompactTreeTargets::kMaxLayers || accepted_path == nullptr ||
        kd <= 0 || id <= 0) {
        throw std::invalid_argument("dsa_compact_tree_kv: invalid arguments");
    }
    if (kept <= 1) return;
    detail::dsa_compact_tree_kv_launch(layers, targets, start_position, kd, id, fp8_kv, fp8_ik,
                                       accepted_path, kept, stream);
}

void dsa_quantize_fp8_rows(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                           cudaStream_t stream) {
    if (src_bf16.data == nullptr || src_bf16.dtype != DType::BF16 || !src_bf16.is_contiguous() ||
        dst_fp8.data == nullptr || dst_fp8.dtype != DType::FP8_E4M3FN || !dst_fp8.is_contiguous() ||
        dst_scales.data == nullptr || dst_scales.dtype != DType::FP32 ||
        !dst_scales.is_contiguous()) {
        throw std::invalid_argument("dsa_quantize_fp8_rows: invalid tensor dtypes/contiguity");
    }
    const std::int32_t d = src_bf16.ne[0], rows = src_bf16.ne[1];
    if (d <= 0 || (d & 7) != 0 || rows <= 0 || src_bf16.ne[2] != 1 || src_bf16.ne[3] != 1 ||
        dst_fp8.ne[0] != d || dst_fp8.ne[1] != rows || dst_fp8.ne[2] != 1 || dst_fp8.ne[3] != 1 ||
        dst_scales.ne[0] != rows || dst_scales.ne[1] != 1) {
        throw std::invalid_argument("dsa_quantize_fp8_rows: expected [D, T] (D%8==0) and scales [T]");
    }
    detail::dsa_quantize_fp8_rows_launch(src_bf16, dst_fp8, dst_scales, stream);
}

void dsa_append_kvi_fused(const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_in_bf16,
                          const Tensor* ik_norm_w, const Tensor* ik_norm_b, float norm_eps,
                          Tensor& k_dst, Tensor& v_dst, Tensor& ik_dst, Tensor* ks_dst,
                          Tensor* vs_dst, Tensor* iks_dst, cudaStream_t stream) {
    if (k_bf16.data == nullptr || v_bf16.data == nullptr || ik_in_bf16.data == nullptr ||
        k_bf16.dtype != DType::BF16 || v_bf16.dtype != DType::BF16 ||
        ik_in_bf16.dtype != DType::BF16 || !k_bf16.is_contiguous() || !v_bf16.is_contiguous() ||
        !ik_in_bf16.is_contiguous()) {
        throw std::invalid_argument("dsa_append_kvi_fused: source tensors must be contiguous BF16");
    }
    const std::int32_t kd = k_bf16.ne[0], id = ik_in_bf16.ne[0], rows = k_bf16.ne[1];
    if (kd <= 0 || (kd & 7) != 0 || id <= 0 || (id & 7) != 0 || rows <= 0 ||
        v_bf16.ne[0] != kd || v_bf16.ne[1] != rows || ik_in_bf16.ne[1] != rows ||
        k_dst.ne[0] != kd || k_dst.ne[1] != rows || v_dst.ne[0] != kd || v_dst.ne[1] != rows ||
        ik_dst.ne[0] != id || ik_dst.ne[1] != rows || k_dst.dtype != v_dst.dtype) {
        throw std::invalid_argument("dsa_append_kvi_fused: shape or dtype mismatch");
    }
    const bool fp8_kv = (k_dst.dtype == DType::FP8_E4M3FN);
    const bool fp8_ik = (ik_dst.dtype == DType::FP8_E4M3FN);
    if (fp8_kv && (ks_dst == nullptr || vs_dst == nullptr || ks_dst->ne[0] != rows ||
                   vs_dst->ne[0] != rows)) {
        throw std::invalid_argument("dsa_append_kvi_fused: FP8 kv requires ks/vs scales");
    }
    if (fp8_ik && (iks_dst == nullptr || iks_dst->ne[0] != rows)) {
        throw std::invalid_argument("dsa_append_kvi_fused: FP8 ik requires iks scales");
    }
    detail::dsa_append_kvi_fused_launch(k_bf16, v_bf16, ik_in_bf16, ik_norm_w, ik_norm_b, norm_eps,
                                        k_dst, v_dst, ik_dst, ks_dst, vs_dst, iks_dst, stream);
}

void dsa_batch_append_kvi(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& k_bf16,
                          const Tensor& v_bf16, const Tensor& ik_bf16,
                          const DsaBatchCacheTargets& targets, bool fp8_kv, bool fp8_ik,
                          cudaStream_t stream, const Tensor* ik_norm_w, const Tensor* ik_norm_b,
                          float norm_eps) {
    if (lanes <= 0 || lanes > DsaBatchCacheTargets::kMaxLanes || tokens_per_lane <= 0 ||
        k_bf16.data == nullptr || v_bf16.data == nullptr || ik_bf16.data == nullptr ||
        k_bf16.dtype != DType::BF16 || v_bf16.dtype != DType::BF16 ||
        ik_bf16.dtype != DType::BF16 || k_bf16.ne[1] != lanes * tokens_per_lane ||
        v_bf16.ne[0] != k_bf16.ne[0] || v_bf16.ne[1] != k_bf16.ne[1] ||
        ik_bf16.ne[1] != k_bf16.ne[1] || (k_bf16.ne[0] & 7) != 0 || (ik_bf16.ne[0] & 7) != 0) {
        throw std::invalid_argument("dsa_batch_append_kvi: invalid arguments");
    }
    detail::dsa_batch_append_kvi_launch(lanes, tokens_per_lane, k_bf16, v_bf16, ik_bf16, targets,
                                        fp8_kv, fp8_ik, stream, ik_norm_w, ik_norm_b, norm_eps);
}

void dsa_attention_batched(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                           const DsaBatchAttendDesc& desc, const Tensor* idx, Tensor& out,
                           float scale, bool fp8_kv, bool batch_split_attention,
                           WorkspaceArena& workspace, cudaStream_t stream) {
    if (lanes <= 0 || lanes > DsaBatchAttendDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 16 || q.data == nullptr || out.data == nullptr ||
        q.dtype != DType::BF16 || out.dtype != DType::BF16 || q.ne[0] != 256 || q.ne[1] != 16 ||
        q.ne[2] != lanes * tokens_per_lane || out.ne[0] != 256 || out.ne[1] != 16 ||
        out.ne[2] != lanes * tokens_per_lane || !std::isfinite(scale)) {
        throw std::invalid_argument("dsa_attention_batched: invalid arguments");
    }
    detail::dsa_attention_batched_launch(lanes, tokens_per_lane, q, desc, idx, out, scale, fp8_kv,
                                         batch_split_attention, workspace, stream);
}

void dsa_batch_append_kvi_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                 const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_bf16,
                                 const DsaGraphLayerDesc* d_desc, bool fp8_kv, bool fp8_ik,
                                 cudaStream_t stream, const Tensor* ik_norm_w,
                                 const Tensor* ik_norm_b, float norm_eps) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || tokens_per_lane <= 0 ||
        d_desc == nullptr || k_bf16.data == nullptr || v_bf16.data == nullptr ||
        ik_bf16.data == nullptr) {
        throw std::invalid_argument("dsa_batch_append_kvi_device: invalid arguments");
    }
    detail::dsa_batch_append_kvi_device_launch(lanes, tokens_per_lane, k_bf16, v_bf16, ik_bf16,
                                               d_desc, fp8_kv, fp8_ik, stream, ik_norm_w,
                                               ik_norm_b, norm_eps);
}

void dsa_attention_batched_device(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                                  const DsaGraphLayerDesc* d_desc, const Tensor* idx, Tensor& out,
                                  float scale, bool fp8_kv, bool batch_split_attention,
                                  std::int32_t splits, WorkspaceArena& workspace,
                                  cudaStream_t stream, const std::int32_t* tree_masks) {
    if (lanes <= 0 || lanes > DsaGraphLayerDesc::kMaxLanes || tokens_per_lane <= 0 ||
        tokens_per_lane > 16 || d_desc == nullptr || q.data == nullptr || out.data == nullptr ||
        q.dtype != DType::BF16 || out.dtype != DType::BF16 || q.ne[0] != 256 || q.ne[1] != 16 ||
        q.ne[2] != lanes * tokens_per_lane || out.ne[0] != 256 || out.ne[1] != 16 ||
        out.ne[2] != lanes * tokens_per_lane || !std::isfinite(scale)) {
        throw std::invalid_argument("dsa_attention_batched_device: invalid arguments");
    }
    detail::dsa_attention_batched_device_launch(lanes, tokens_per_lane, q, d_desc, idx, out, scale,
                                                fp8_kv, batch_split_attention, splits, workspace,
                                                stream, tree_masks);
}

void dsa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                   Tensor& out, float scale, cudaStream_t stream) {
    dsa_attention_maybe_sparse(q, k, v, &idx, 0, out, scale, stream);
}

void fill_causal_lens(Tensor& lens, std::int32_t start_value, cudaStream_t stream) {
    if (lens.data == nullptr || lens.dtype != DType::I32 || !lens.is_contiguous()) {
        throw std::invalid_argument("fill_causal_lens: lens must be contiguous I32");
    }
    if (lens.ne[0] <= 0 || lens.ne[1] != 1 || lens.ne[2] != 1 || lens.ne[3] != 1) {
        throw std::invalid_argument("fill_causal_lens: lens must be 1-D");
    }
    detail::fill_causal_lens_launch(lens, start_value, stream);
}

void mtp_pack_verify_inputs(const std::int32_t* draft_grid, std::int32_t* batch_ids,
                            std::int32_t* drafts_kb, const std::int32_t* cand_step,
                            std::int32_t* cand_kb, const float* q_step, float* q_kb,
                            std::int32_t B, std::int32_t K, std::int32_t C, cudaStream_t stream) {
    detail::mtp_pack_verify_inputs_launch(draft_grid, batch_ids, drafts_kb, cand_step, cand_kb,
                                          q_step, q_kb, B, K, C, stream);
}

void dflash2_apply_ngram_hints(Tensor& candidate_ids, Tensor& scores, const Tensor& ngram_hints,
                               const Tensor& ngram_match_lens, std::int32_t K, std::int32_t B,
                               bool is_tree, cudaStream_t stream) {
    if (K <= 0 || B <= 0 || candidate_ids.data == nullptr || scores.data == nullptr ||
        ngram_hints.data == nullptr || ngram_match_lens.data == nullptr) {
        return;
    }
    detail::dflash2_apply_ngram_hints_launch(candidate_ids, scores, ngram_hints, ngram_match_lens,
                                             K, B, is_tree, stream);
}

void mtp_pack_root_fork_verify_inputs(const std::int32_t* draft_grid,
                                      const std::int32_t* top_rows_0, std::int32_t* batch_ids,
                                      std::int32_t* drafts_kb, const std::int32_t* cand_step,
                                      std::int32_t* cand_kb, const float* q_step, float* q_kb,
                                      std::int32_t K, std::int32_t C, std::uint64_t seed,
                                      std::int32_t pos_0, cudaStream_t stream) {
    detail::mtp_pack_root_fork_verify_inputs_launch(draft_grid, top_rows_0, batch_ids, drafts_kb,
                                                    cand_step, cand_kb, q_step, q_kb, K, C, seed,
                                                    pos_0, stream);
}

} // namespace infernix::ops
