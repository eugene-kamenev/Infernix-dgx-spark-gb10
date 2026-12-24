#pragma once

// SPDX-License-Identifier: Apache-2.0
//
// Tiered 3-bit Hot + 1.008-bit Cold Hadamard-32 + Exact BF16/Q8 Top-128 Refinement LM-Head Op.
// Adapted from ALDRISE Engine's Apache-2.0 tiered Hadamard-32 LM-head kernels and integrated with
// Infernix's ScreenedCompactOut contract (ids [cap, T], logits [cap, T], counts [T]).

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/screened_head.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

inline constexpr std::int32_t kTieredLmHeadTopK    = 128;
inline constexpr std::int32_t kTieredLmHeadHotRows = 32768;

struct TieredLmHeadWeights {
    std::int32_t vocab_rows  = 0;
    std::int32_t valid_rows  = 0;
    std::int32_t hidden      = 0;
    std::int32_t hot_rows    = 0;
    std::int32_t cold_rows   = 0;
    std::int32_t padded_rows = 0;
    float ws2_3b             = 1.0F;
    bool custom_ordered      = false;

    DeviceBuffer w_q3_hot;
    DeviceBuffer w_s3_hot;
    DeviceBuffer w_hot_ids;
    DeviceBuffer w_q1_cold;
    DeviceBuffer w_rs1_cold;
    DeviceBuffer w_cold_ids;
    // Exact per-row L2 quantization residual norm ||w_v - w_hat_v||_2 * 1.0001f (FP32 [valid_rows])
    // for provable 0-TV Cauchy-Schwarz upper-bound screening: |dot(w_v - w_hat_v, x)| <= row_radius[v] * ||x||_2.
    DeviceBuffer row_radius;

    [[nodiscard]] bool valid() const noexcept {
        return (hidden == 2048 || hidden == 3072) && valid_rows >= kTieredLmHeadTopK &&
               padded_rows > 0 && row_radius.p != nullptr;
    }

    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return w_q3_hot.bytes + w_s3_hot.bytes + w_hot_ids.bytes + w_q1_cold.bytes + w_rs1_cold.bytes +
               w_cold_ids.bytes + row_radius.bytes;
    }
};

// Build the tiered 3-bit hot + 1-bit cold Hadamard-32 index on GPU at model load time from either
// a BF16 output_head ([H, V]), a RowSplit Q8_G32_FP16 output_head ([V, H]), or a RowSplit
// FP8_E4M3FN_ROW_BF16 output_head ([V, H]) for H in {2048, 3072}. When `custom_order` is non-null,
// it must point to a host permutation of [0, valid_rows) placing priority tokens first (used for
// zero-VRAM draft shortlists via `max_scan_rows` while preserving full-vocabulary exact target
// verification when `max_scan_rows == 0`).
[[nodiscard]] TieredLmHeadWeights build_tiered_lm_head(const Tensor& bf16_head, const Weight& q8_head,
                                                       std::int32_t valid_rows, cudaStream_t stream,
                                                       std::int32_t hot_rows_cap = kTieredLmHeadHotRows,
                                                       const std::int32_t* custom_order = nullptr);

// Transient workspace bytes required by tiered_lm_head_compact for up to `max_columns` (1..64).
[[nodiscard]] std::size_t tiered_lm_head_workspace_bytes(std::int32_t max_columns);

// Pass-1 (Had-32 pre-rot + 3-bit/1-bit TC Top-32 per CTA + Top-128 merge) followed by Pass-2 exact
// rescoring of up to min(cap, min(policy.rescored, 128)) candidates per column within `policy.margin`
// of the column's best Pass-1 score (keeping at least min(2, valid_rows) rows) using `bf16_head` or
// `q8_head`. Updates `policy.counters` and audits against `policy.audit_exact_logits` when set.
// When `max_scan_rows > 0`, Pass-1 scans only the leading `min(padded_rows, align32(max_scan_rows))`
// ordered rows (must be >= kTieredLmHeadTopK); `0` scans the full vocabulary.
// Outputs match ScreenedCompactOut: ids I32 [cap, T] (cap >= 32), logits FP32 [cap, T], counts I32 [T].
void tiered_lm_head_compact(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                            const TieredLmHeadWeights& tiered, const ScreenedHeadPolicy& policy, Tensor& ids,
                            Tensor& logits, Tensor& counts, WorkspaceArena& work, cudaStream_t stream,
                            std::int32_t max_scan_rows = 0);

// Same Pass-1 + Pass-2 exact rescore over Top-64 candidates, followed by a deterministic Top-16
// descending sort on the exact rescored logits (matching ops::linear_topk's [16, T] contract for
// DFlash2 --lm-head-draft proposals). Zero-TV: only affects draft proposals, never target verification.
// When `max_scan_rows > 0`, Pass-1 scans only the leading `max_scan_rows` priority-ordered rows
// (e.g. 65536 codebook-norm-ordered tokens = 24 MiB L2-resident) while target verification still
// scans the full vocabulary losslessly with `max_scan_rows = 0`.
void tiered_lm_head_topk(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                         const TieredLmHeadWeights& tiered, Tensor& candidate_ids,
                         Tensor& candidate_scores, WorkspaceArena& work, cudaStream_t stream,
                         std::int32_t max_scan_rows = 0);

// Same Pass-1 + Pass-2 exact rescore over Top-64 candidates, followed by a deterministic Top-16
// descending sort on the exact rescored logits converted to Top-64 log-probabilities
// (`logit_i - logsumexp(top64)`), matching `screened_head_top_fp8`'s [16, T] contract for sampled
// MTP drafting.
void tiered_lm_head_top_logprobs(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                                 const TieredLmHeadWeights& tiered, Tensor& rows_out,
                                 Tensor& logprobs_out, WorkspaceArena& work, cudaStream_t stream,
                                 std::int32_t max_scan_rows = 0);

// Same Pass-1 + Pass-2 exact rescore over Top-64 candidates, followed by deterministic argmax
// (ties broken by lowest token ID) written to `token_out` I32 [>= T]. When `top_logprob_out` is
// non-null (FP32 [>= T]), also writes the top-1 log-probability over the exact Top-64 candidates
// (`<= 0`) in the same warp with zero extra memory reads.
void tiered_lm_head_argmax(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                           const TieredLmHeadWeights& tiered, Tensor& token_out,
                           WorkspaceArena& work, cudaStream_t stream,
                           Tensor* top_logprob_out = nullptr, std::int32_t max_scan_rows = 0);

} // namespace infernix::ops
