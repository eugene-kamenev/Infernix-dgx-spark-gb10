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
 * are attended without materializing an index tensor). When `tree_masks != nullptr` (device
 * I32 [tokens]), key `id >= start_position` is attended by query `t` only when bit
 * `(id - start_position)` of `tree_masks[t]` is set (exact tree-structured causal masking).
 */
void dsa_attention_maybe_sparse(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor* idx, std::int32_t start_position, Tensor& out,
                                float scale, cudaStream_t stream = nullptr,
                                WorkspaceArena* workspace = nullptr,
                                const Tensor* k_scales = nullptr,
                                const Tensor* v_scales = nullptr,
                                bool batch_split_attention = false,
                                const std::int32_t* tree_masks = nullptr);

/**
 * Mask non-ancestor tree columns in `scores` (FP32 [n, W], W <= 32) to quiet NaN before
 * `indexer_topk`, so sparse indexer top-k selection considers only `id < start_position` and
 * tree ancestors (`(tree_masks[t] >> (id - start_position)) & 1 != 0`).
 */
void dsa_mask_indexer_scores_tree(Tensor& scores, const std::int32_t* tree_masks,
                                  std::int32_t start_position, cudaStream_t stream = nullptr);

struct DsaCompactTreeTargets {
    static constexpr std::int32_t kMaxLayers = 16;
    void* k_base[kMaxLayers]{};
    void* v_base[kMaxLayers]{};
    void* ik_base[kMaxLayers]{};
    float* ks_base[kMaxLayers]{};
    float* vs_base[kMaxLayers]{};
    float* iks_base[kMaxLayers]{};
};

/**
 * Compact winning tree-branch KV/IK cache rows (and FP8 scales) across `layers` DSA layers in
 * one kernel launch: for each `step` in `[1, kept - 1]` with `c = accepted_path[step] != step`,
 * copies row `start_position + c` onto `start_position + step`. Sources (> main_depth) and
 * destinations (<= main_depth) are disjoint.
 */
void dsa_compact_tree_kv(std::int32_t layers, const DsaCompactTreeTargets& targets,
                         std::int32_t start_position, std::int32_t kd, std::int32_t id,
                         bool fp8_kv, bool fp8_ik, const std::int32_t* accepted_path,
                         std::int32_t kept, cudaStream_t stream = nullptr);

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
                          cudaStream_t stream = nullptr, const Tensor* ik_norm_w = nullptr,
                          const Tensor* ik_norm_b = nullptr, float norm_eps = 1.0e-6F);

struct DsaBatchAttendDesc {
    static constexpr std::int32_t kMaxLanes = 8;
    const void* k_ptr[kMaxLanes]{};
    const void* v_ptr[kMaxLanes]{};
    const float* ks_ptr[kMaxLanes]{};
    const float* vs_ptr[kMaxLanes]{};
    std::int32_t n[kMaxLanes]{};
    std::int32_t start_pos[kMaxLanes]{};
};

// Device-resident descriptor for CUDA-Graph-captured single-graph batched DSA append + attend
// (dense, pooled sparse, hierarchical, and unpooled/tree sparse).
struct DsaGraphLayerDesc {
    static constexpr std::int32_t kMaxLanes = 8;
    void* k_ptr[kMaxLanes]{};
    void* v_ptr[kMaxLanes]{};
    void* ik_ptr[kMaxLanes]{};
    void* ik_coarse_ptr[kMaxLanes]{};
    float* ks_ptr[kMaxLanes]{};
    float* vs_ptr[kMaxLanes]{};
    float* iks_ptr[kMaxLanes]{};
    std::int32_t start_pos[kMaxLanes]{};
    std::int32_t n[kMaxLanes]{};
    std::int32_t n_coarse[kMaxLanes]{};
};

/**
 * Device-descriptor variant of `dsa_batch_append_kvi` for CUDA Graph capture: computes per-lane
 * write offsets from `d_desc->start_pos[b]` on device.
 */
void dsa_batch_append_kvi_device(std::int32_t lanes, std::int32_t tokens_per_lane,
                                 const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_bf16,
                                 const DsaGraphLayerDesc* d_desc, bool fp8_kv, bool fp8_ik,
                                 cudaStream_t stream = nullptr, const Tensor* ik_norm_w = nullptr,
                                 const Tensor* ik_norm_b = nullptr, float norm_eps = 1.0e-6F);

/**
 * Device-descriptor variant of `dsa_attention_batched` for CUDA Graph capture (dense or sparse).
 * `splits` is fixed at graph capture time (e.g. `min(cap_splits, wave_splits)`).
 */
void dsa_attention_batched_device(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                                  const DsaGraphLayerDesc* d_desc, const Tensor* idx, Tensor& out,
                                  float scale, bool fp8_kv, bool batch_split_attention,
                                  std::int32_t splits, WorkspaceArena& workspace,
                                  cudaStream_t stream = nullptr,
                                  const std::int32_t* tree_masks = nullptr);

/**
 * Multi-lane batched split-K Flash-MQA attention across `lanes <= 8` lanes in 2 kernel launches
 * (split-K + merge) instead of `2 * lanes` launches. `q` and `out` are contiguous BF16
 * `[256, 16, lanes * tokens_per_lane]`; `idx` is either null (identity causal for all lanes) or
 * contiguous I32 `[topk, lanes * tokens_per_lane]`.
 */
void dsa_attention_batched(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                           const DsaBatchAttendDesc& desc, const Tensor* idx, Tensor& out,
                           float scale, bool fp8_kv, bool batch_split_attention,
                           WorkspaceArena& workspace, cudaStream_t stream = nullptr);

/** Fill contiguous I32 `lens[i] = start_value + i` on device (avoids host-stack async memcpy). */
void fill_causal_lens(Tensor& lens, std::int32_t start_value, cudaStream_t stream = nullptr);

/**
 * Single-kernel transpose/pack of MTP draft outputs for batched trunk verification:
 *   - `draft_grid [B, K+1]` -> `batch_ids [K+1, B]`
 *   - When `drafts_kb != nullptr`: `draft_grid[b, 1..K]` -> `drafts_kb [K, B]`
 *   - When `cand_kb != nullptr` and `q_kb != nullptr`:
 *       `cand_step [C, B, K]` -> `cand_kb [C, K, B]`
 *       `q_step [C, B, K]`    -> `q_kb [C, K, B]`
 * Replaces up to `3*B + 1` D2D `cudaMemcpy2DAsync` calls with one 1-CTA kernel launch.
 */
void mtp_pack_verify_inputs(const std::int32_t* draft_grid, std::int32_t* batch_ids,
                            std::int32_t* drafts_kb, const std::int32_t* cand_step,
                            std::int32_t* cand_kb, const float* q_step, float* q_kb,
                            std::int32_t B, std::int32_t K, std::int32_t C,
                            cudaStream_t stream = nullptr);

/**
 * Boost DFlash2 candidate scores with medium-length (5..11-token) SuffixAutomaton n-gram hints
 * before candidate_selector_tree / candidate_selector_path (100% lossless via proposal_q).
 */
void dflash2_apply_ngram_hints(Tensor& candidate_ids, Tensor& scores, const Tensor& ngram_hints,
                               const Tensor& ngram_match_lens, std::int32_t K, std::int32_t B,
                               bool is_tree, cudaStream_t stream = nullptr);

/**
 * Single-kernel pack for B == 1 zero-extra-step MTP root-fork mini-tree (W_tree = K + 2):
 * copies draft_grid[0..K] -> batch_ids[0..K], draft_grid[1..K] -> drafts_kb[0..K-1],
 * and fills column K + 1 (drafts_kb[K] = d_alt, batch_ids[K + 1] = d_alt >= 0 ? d_alt : anchor).
 * For greedy (q_step == nullptr), d_alt = top_rows_0[1]; for sampled, draws d_alt without
 * replacement from (cand_step[0..C-1], q_step[0..C-1]) excluding d_0 = draft_grid[1].
 */
void mtp_pack_root_fork_verify_inputs(const std::int32_t* draft_grid,
                                      const std::int32_t* top_rows_0, std::int32_t* batch_ids,
                                      std::int32_t* drafts_kb, const std::int32_t* cand_step,
                                      std::int32_t* cand_kb, const float* q_step, float* q_kb,
                                      std::int32_t K, std::int32_t C, std::uint64_t seed,
                                      std::int32_t pos_0, cudaStream_t stream = nullptr);

} // namespace infernix::ops
