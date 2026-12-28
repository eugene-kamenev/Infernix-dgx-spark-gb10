#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops {

/**
 * Op family: the compressed indexer of Hy4.1 Flash's sparse attention. Every 4 consecutive tokens of a
 * sequence form a group (group g = tokens 4g..4g+3) with one learned 128-wide key; a query attends the
 * best 511 complete groups before its own plus, always and unscored, its own group.
 *
 * Token t, from the model's three projections as ops::projection_fp32 gives them (FP32 results whose bits do
 * not depend on the call's width; a BF16 linear() is not width-invariant):
 *   k_t   = RMSNorm(raw_t; token_norm)                            FP32, kept in the ring
 * Group g, from k_{4g..4g+3}, all in FP32:
 *   v_i   = value k_{4g+i}      z_i = gate k_{4g+i} + bias_i      (128 x 128 matrices, bias [4, 128])
 *   u     = sum_i softmax_i(z)_i * v_i                            per channel
 *   key_g = BF16(rot(RMSNorm(u; group_norm); rope of token 4g))   channels 64..127 rotated in adjacent pairs
 * Query column c at position p, head h of 16:
 *   q_h   = BF16(rot(raw_q_h; rope of p))
 *   score_g = sum_h w_h * relu(<q_h, key_g>)    for g < p / 4     FP32
 * RMSNorm(x; w) = x / sqrt(mean(x^2) + eps) * w. The reference's constant factor 1 / sqrt(16 * 128) on the
 * score is omitted: it changes no selection. Keys and queries are rounded once, after the rotation; the BF16
 * reference also rounds the projections, the token keys and both rotation inputs.
 *
 * Rotary: rot(x)[2j], [2j + 1] = x[2j] cos a_j - x[2j+1] sin a_j, x[2j+1] cos a_j + x[2j] sin a_j with
 * a_j = position * float32(theta^(-2j / 64)), j < 32; the angle is formed in FP64. With rope_positions the
 * position of pair j is h's where j % 3 == 1, w's where j % 3 == 2 (both j < 30) and t's elsewhere
 * (interleaved sections [12, 10, 10]).
 */

inline constexpr std::int32_t kGroupTokens       = 4;
inline constexpr std::int32_t kGroupKeyWidth     = 128;
inline constexpr std::int32_t kGroupQueryHeads   = 16;
inline constexpr std::int32_t kGroupListEntries  = 512; // 511 earlier groups and the query's own
inline constexpr std::int32_t kGroupRecentTokens = 64;

/// Weights of one layer's indexer after its three linear projections. Contiguous.
struct GroupIndexWeights {
    Tensor token_norm;    ///< BF16 [128]
    Tensor value;         ///< FP32 [128 inputs, 128 outputs]
    Tensor gate;          ///< FP32 [128 inputs, 128 outputs]
    Tensor position_bias; ///< FP32 [128, 4]
    Tensor group_norm;    ///< FP32 [128]
    float eps        = 1e-5F;
    float rope_theta = 1e7F;
};

/// One layer's state; `rows` covers every table row a batch names, `pages` every page a table names.
///   group_pages  BF16 [32, 64, 1, pages]: group g's key is the 256-byte run at token slot 4g & 63 of the
///                sequence's page table[4g >> 6]. Only complete groups are ever written.
///   recent_keys  FP32 [128, 64, rows]: k_t of the row's last 64 written positions, t at slot t & 63.
///   recent_rope  I32 [3, 64, rows]: their (t, h, w) rotary positions.
struct GroupIndexState {
    Tensor group_pages;
    Tensor recent_keys;
    Tensor recent_rope;
};

/// `batch` sequences of `width` consecutive tokens; column c is token c % width of sequence c / width.
struct GroupIndexBatch {
    std::int32_t batch = 0;
    std::int32_t width = 0;
    Tensor positions;      ///< I32 [batch * width]: logical positions, consecutive in a sequence
    Tensor table_rows;     ///< I32 [batch]
    Tensor block_tables;   ///< I32 [pages per row, rows]
    Tensor rope_positions; ///< I32 [3, batch * width], or empty: every axis equals `positions`
};

/**
 * Op: appends the call's tokens and completes their groups. raw_keys is FP32 [128, columns].
 *
 * Reads the ring for the tokens of a group that began before the call, writes the keys of the groups the
 * call completes, then writes the ring slots of each sequence's last 64 columns. A token's and a group's
 * stored bits depend only on the group's own tokens, never on how the sequence was cut into calls, on the
 * batch, or on other columns. Everything written is provisional: a caller may take columns back while the ring
 * holds the open group's earlier tokens. Stream-ordered, no
 * host synchronization; positions are read on the device.
 */
void group_index_update(const Tensor& raw_keys, const GroupIndexWeights& weights,
                        const GroupIndexState& state, const GroupIndexBatch& batch,
                        cudaStream_t stream = nullptr);

/// Transient bytes of group_index_select for every call of up to `columns` columns whose positions are
/// below `max_context`.
[[nodiscard]] std::size_t group_index_select_workspace_bytes(std::int32_t columns,
                                                             std::int32_t max_context);

/**
 * Op: writes every column's attended groups. raw_queries is FP32 [2048, columns] (head h at 128 h),
 * head_weights FP32 [16, columns]; groups I32 [512, columns], counts I32 [columns].
 *
 * Column c at position p: groups[0 .. counts - 1] ascend strictly; the last entry is p / 4, the own group,
 * of which only tokens up to p are visible; the entries before it are the min(511, p / 4) best complete
 * earlier groups, equal scores taken from the lower id. Unused entries are -1.
 *
 * One scoring routine serves every width: a score is one fixed sequence of FP32 operations on its query and
 * key, so the list depends only on the column's own inputs and the sequence's keys. Scores must be finite.
 * Requires max_context to be a bound on every position + 1. Stream-ordered.
 */
void group_index_select(const Tensor& raw_queries, const Tensor& head_weights, float rope_theta,
                        const GroupIndexState& state, const GroupIndexBatch& batch,
                        std::int32_t max_context, std::span<std::byte> workspace, Tensor& groups,
                        Tensor& counts, cudaStream_t stream = nullptr);

/// Debug check of lists against the positions they were made for: every column's count is min(511, p / 4) + 1,
/// its last entry is p / 4 (so a consumer that derives the own group from p and one that reads the list agree),
/// its entries ascend strictly and the rest are -1. Copies the lists to the host and waits for `stream`; throws
/// std::logic_error naming the first bad column. Not for production passes.
void group_index_check_lists(const Tensor& positions, const Tensor& groups, const Tensor& counts,
                             cudaStream_t stream = nullptr);

} // namespace infernix::ops
