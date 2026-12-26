#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* idx,
                          std::int32_t start_position, Tensor& out, float scale,
                          cudaStream_t stream, WorkspaceArena* workspace,
                          const Tensor* k_scales = nullptr, const Tensor* v_scales = nullptr,
                          bool batch_split_attention = false,
                          const std::int32_t* tree_masks = nullptr);
void dsa_mask_indexer_scores_tree_launch(Tensor& scores, const std::int32_t* tree_masks,
                                         std::int32_t start_position, cudaStream_t stream);
void dsa_compact_tree_kv_launch(std::int32_t layers, const DsaCompactTreeTargets& targets,
                                std::int32_t start_position, std::int32_t kd, std::int32_t id,
                                bool fp8_kv, bool fp8_ik, const std::int32_t* accepted_path,
                                std::int32_t kept, cudaStream_t stream);
void dsa_quantize_fp8_rows_launch(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                                  cudaStream_t stream);
void dsa_append_kvi_fused_launch(const Tensor& k_bf16, const Tensor& v_bf16,
                                 const Tensor& ik_in_bf16, const Tensor* ik_norm_w,
                                 const Tensor* ik_norm_b, float norm_eps, Tensor& k_dst,
                                 Tensor& v_dst, Tensor& ik_dst, Tensor* ks_dst, Tensor* vs_dst,
                                 Tensor* iks_dst, cudaStream_t stream);
void dsa_batch_append_kvi_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                 const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_bf16,
                                 const DsaBatchCacheTargets& targets, bool fp8_kv, bool fp8_ik,
                                 cudaStream_t stream, const Tensor* ik_norm_w = nullptr,
                                 const Tensor* ik_norm_b = nullptr, float norm_eps = 1.0e-6F);
void dsa_attention_batched_launch(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                                  const DsaBatchAttendDesc& desc, const Tensor* idx, Tensor& out,
                                  float scale, bool fp8_kv, bool batch_split_attention,
                                  WorkspaceArena& workspace, cudaStream_t stream);
void dsa_batch_append_kvi_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                        const Tensor& k_bf16, const Tensor& v_bf16,
                                        const Tensor& ik_bf16, const DsaGraphLayerDesc* d_desc,
                                        bool fp8_kv, bool fp8_ik, cudaStream_t stream,
                                        const Tensor* ik_norm_w = nullptr,
                                        const Tensor* ik_norm_b = nullptr, float norm_eps = 1.0e-6F);
void dsa_attention_batched_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                         const Tensor& q, const DsaGraphLayerDesc* d_desc,
                                         const Tensor* idx, Tensor& out, float scale, bool fp8_kv,
                                         bool batch_split_attention, std::int32_t splits,
                                         WorkspaceArena& workspace, cudaStream_t stream,
                                         const std::int32_t* tree_masks = nullptr);
void fill_causal_lens_launch(Tensor& lens, std::int32_t start_value, cudaStream_t stream);
void mtp_pack_verify_inputs_launch(const std::int32_t* draft_grid, std::int32_t* batch_ids,
                                   std::int32_t* drafts_kb, const std::int32_t* cand_step,
                                   std::int32_t* cand_kb, const float* q_step, float* q_kb,
                                   std::int32_t B, std::int32_t K, std::int32_t C,
                                   cudaStream_t stream);
void dflash2_apply_ngram_hints_launch(Tensor& candidate_ids, Tensor& scores,
                                      const Tensor& ngram_hints, const Tensor& ngram_match_lens,
                                      std::int32_t K, std::int32_t B, bool is_tree,
                                      cudaStream_t stream);
void mtp_pack_root_fork_verify_inputs_launch(const std::int32_t* draft_grid,
                                             const std::int32_t* top_rows_0,
                                             std::int32_t* batch_ids, std::int32_t* drafts_kb,
                                             const std::int32_t* cand_step, std::int32_t* cand_kb,
                                             const float* q_step, float* q_kb, std::int32_t K,
                                             std::int32_t C, std::uint64_t seed, std::int32_t pos_0,
                                             cudaStream_t stream);

} // namespace infernix::ops::detail
