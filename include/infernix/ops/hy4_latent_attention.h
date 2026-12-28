#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Op family: Hy4.1 Flash latent attention (gated MLA with a learned sink), kept in latent space.
 *
 * Each layer caches ONE row of 576 BF16 values per token: 512 normalized latent values followed by a
 * 64-wide rotary key that every head shares. With q_h = [qn_h (192) ; qr_h (64)] the layer's query of
 * head h, W_k,h [192 x 512] and W_v,h [256 x 512] the head's two parts of kv_b_proj, and J(c) the
 * tokens column c attends, the reference attention
 *
 *   k_hj = [W_k,h c_j ; r_j],  v_hj = W_v,h c_j,  z_hj = <[qn_h ; rot(qr_h)], k_hj> / 16
 *   [p_h ; p_sink] = softmax([z_h ; sink_h]),     o_h  = sum_j p_hj v_hj
 *
 * equals, without ever expanding K or V,
 *
 *   qa_h = [W_k,h^T qn_h ; rot(qr_h)]  (576),  z_hj = <qa_h, row_j> / 16,
 *   o_h  = W_v,h (sum_j p_hj c_j).
 *
 * The sink is one more softmax entry: its logit sink_h is NOT divided by 16 and its value is zero.
 *
 * Two layer kinds: sliding (64 heads, J = the last 512 tokens INCLUDING the query's own, rotary base
 * 1e4) and sparse (32 heads, J = a list of 4-token groups made by group_index_select, base 1e7).
 *
 * State. A sliding layer keeps a ring (slot = position % ring), a sparse layer 64-token pages. Every
 * write is provisional: committing n of the T columns just written changes only the caller's length, and
 * later columns overwrite in place. See latent_ring_max_rollback for the ring's limit.
 */

inline constexpr std::int32_t kLatentRowWidth     = 576; ///< 512 latent + 64 rotary key
inline constexpr std::int32_t kLatentValueWidth   = 512;
inline constexpr std::int32_t kLatentRopeWidth    = 64;
inline constexpr std::int32_t kLatentHeadDim      = 256; ///< query (192 + 64 rotary) and output width
inline constexpr std::int32_t kLatentWindow       = 512; ///< sliding layers, current token included
inline constexpr std::int32_t kLatentRing         = 640; ///< default ring: ten 64-token pages
inline constexpr std::int32_t kLatentMaxAttended  = 2048;
inline constexpr std::int32_t kLatentNarrowColumns = 8;
inline constexpr std::int32_t kLatentGroupEntries    = 512; ///< list entries per column of the target's own passes
inline constexpr std::int32_t kLatentMaxGroupEntries = 576; ///< narrow calls: room for a drafted block after a full list

/// Tokens that may be taken back from a ring after they were written: with `high` the highest length
/// ever written, truncating to n is exact while high - n <= ring - window + 1 (the oldest row the next
/// query needs, n + 1 - window, must not have been overwritten by row high - 1). 129 for 640 / 512.
[[nodiscard]] constexpr std::int32_t latent_ring_max_rollback(std::int32_t ring,
                                                              std::int32_t window = kLatentWindow) {
    return ring - window + 1;
}

/// inv_freq[i] = 1 / theta^(2i / 64), FP32 constants as in the reference. The angle position * inv_freq
/// is formed in FP64, as group_index does.
struct LatentRope {
    float inv_freq[kLatentRopeWidth / 2];
};
[[nodiscard]] LatentRope make_latent_rope(float theta);

/// `batch` sequences of `width` consecutive tokens; column c = b * width + w. Read on the device, so
/// a captured graph serves any position. The convention of group_index.h.
struct LatentBatch {
    Tensor positions;     ///< I32 [batch * width]
    Tensor table_rows;    ///< I32 [batch]: ring row / page-table row of each sequence
    Tensor block_tables;  ///< I32 [pages per row, rows]; only for paged caches
    Tensor rope_positions; ///< optional I32 [3, batch * width] (t, h, w); empty: all equal positions
    std::int32_t batch = 1;
    std::int32_t width = 0;
};

/// ring > 0: BF16 [576, ring, rows]. ring == 0: BF16 [576, 64, 1, pages] through block_tables.
struct LatentCache {
    Tensor rows;
    std::int32_t ring = 0;
};

/// One per-head stack of 512-wide rows, stored as the artifact stores it (never transposed):
/// key_b [heads * 192, 512], value_b [heads * 256, 512]. scales empty: BF16 values. Otherwise E4M3FN
/// codes with one BF16 multiplier per row (row_scale_v1's two planes).
struct LatentMatrix {
    const void* values = nullptr;
    const void* scales = nullptr;
};

/// The selected groups of every column, as ops::group_index_select writes them: ascending ids of
/// 4-token groups, the query's own group last; counts in 1..entries. Every group but the last is read as
/// four whole tokens, the last up to the query's position. Calls of at most 8 columns may use longer lists
/// (a drafted block attends a target row's 512 groups and its own).
struct LatentGroups {
    Tensor groups; ///< I32 [entries, columns], entries = 512, or 512..576 for at most 8 columns
    Tensor counts; ///< I32 [columns]
};

/**
 * Op: cache rows. For every column: row[0..511] = bf16(x (mean x^2 + eps)^-1/2 norm) over the first 512
 * values of kv_a (BF16 [576, columns], the raw kv_a projection), row[512..575] = bf16(rot(kv_a[512..])),
 * the pairs (2i, 2i+1) turned by position * inv_freq[i]. FP32 inside, one rounding.
 *
 * Writes `rows` (BF16 [576, columns]) and/or `cache`; either may be null. A ring receives only the last
 * min(width, ring) columns of each sequence. Do NOT pass a ring here when width > ring - window + 1:
 * the call's own queries still need the rows it would overwrite. Use `rows`, then latent_rows_store
 * after the attention. Pages keep every row, so a sparse layer always stores first.
 */
void latent_rows(const Tensor& kv_a, const Tensor& norm, float eps, const LatentRope& rope,
                 const LatentBatch& batch, Tensor* rows, const LatentCache* cache, cudaStream_t stream);

/// Copies finished rows into the cache (a ring: the last min(width, ring) of each sequence).
void latent_rows_store(const Tensor& rows, const LatentBatch& batch, const LatentCache& cache,
                       cudaStream_t stream);

struct LatentAttentionInputs {
    Tensor query;              ///< BF16 [256, heads, columns]: q_b's output
    const LatentRope* rope = nullptr; ///< rotates the query's last 64 values; null: already rotated
    LatentMatrix key_b, value_b;
    Tensor sink;               ///< FP32 [heads]
    LatentCache cache;
    /// This call's own rows, BF16 [576, columns], not stored in the cache; every token at or past its sequence's
    /// first position is read from here, so a sequence's positions are consecutive. Windows, or groups with at
    /// most 8 columns.
    const Tensor* rows = nullptr;
    const LatentGroups* groups = nullptr; ///< sparse layers; null: the last `window` tokens
    std::int32_t window = kLatentWindow;
    const Tensor* gate = nullptr; ///< BF16 [256, heads, columns]: linear_gate's output
};

[[nodiscard]] std::size_t latent_attention_workspace_bytes(std::int32_t heads, std::int32_t max_columns);

/**
 * Op: attention, out[e, h, c] = bf16(o_h[e] * sigmoid(gate[e, h, c])), or bf16(o_h[e]) without a gate.
 * out is BF16 [256, heads, columns], the input of o_proj.
 *
 * Numeric: FP32 throughout. Tensor-core operands that are not BF16 already (the absorbed query, the
 * probabilities, the latent sums) enter as a BF16 pair, value and remainder, so they carry about 16
 * bits. The only BF16 rounding is the output's. Oracle: the first formula above in FP64.
 * A column's bits depend only on its own inputs and its cache rows within one route (columns <= 8, or
 * more than 8).
 *
 * heads is 64 (window) or 32 (groups or window). out may not alias an input.
 */
void latent_attention(const LatentAttentionInputs& inputs, const LatentBatch& batch, void* workspace,
                      std::size_t workspace_bytes, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
