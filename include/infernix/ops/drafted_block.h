#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op family: the parts of a DFly2.1 drafted block that no other op computes. One sequence; the block's row j
 * stands at token position `position` + j and drafts the token after it. FP32 arithmetic, one rounding where
 * the output is BF16. Oracle: tests/ops/test_drafted_block.cpp. No workspace.
 */

/**
 * The groups each block row attends: the list of the target's row `target_row`, which stands at position - 1,
 * then every later group up to the row's own, floor((position + j) / 4).
 *
 * target_groups I32 [E, rows] and target_counts I32 [rows] are group_index_select's (own group last).
 * groups I32 [E', width] with E' >= E + 2, counts I32 [width]; width 1..8, position >= 1. Entries past a count
 * are not written.
 */
void drafted_block_groups(const Tensor& target_groups, const Tensor& target_counts, std::int32_t target_row,
                          std::int32_t position, Tensor& groups, Tensor& counts, cudaStream_t stream);

/// x[:, r] += gates[r] * fused for r < min(3, width). x BF16 [D, width]; gates and fused BF16 [D].
void drafted_block_fuse(const Tensor& fused, const Tensor (&gates)[3], Tensor& x, cudaStream_t stream);

/// out = silu(a0 + b0) * (a1 + b1), where a = [a0; a1] and b = [b0; b1] are FP32 [2 W] and out is BF16 [W].
/// A gated layer whose input is a concatenation: a and b are the two halves' products.
void gated_sum(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

/**
 * One slot's corrected logits and its confidence:
 *
 *   l = scales[slot] * low,   logits[v] = base[v] + sum_r output[v, r] l[r],
 *   confidence = sigmoid(sum_d weight[d] hidden[d] + sum_r weight[D + r] l[r] + bias).
 *
 * base and logits FP32 [V] (may be the same storage), output BF16 [V, 128] row-major, low BF16 [128], scales
 * BF16 [slots], hidden BF16 [D], weight BF16 [D + 128], bias BF16 [1], confidence FP32 [1]. V a multiple of 256.
 * The confidence depends on the tokens before this slot, never on the slot's own token.
 */
void drafted_logits(const Tensor& base, const Weight& output, const Tensor& low, const Tensor& scales, std::int32_t slot,
                    const Tensor& hidden, const Tensor& weight, const Tensor& bias, Tensor& logits, Tensor& confidence,
                    cudaStream_t stream);

} // namespace infernix::ops
