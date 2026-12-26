#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace infernix::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, weight is contiguous BF16 [D], and eps
 * is positive and finite. Input, weight, and output must not overlap. The oracle evaluates `ideal`
 * naively in FP64 from the represented inputs. The BF16 output is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Kernel reduction, staging, and accumulator precision are implementation choices. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

/**
 * Fused dual-output plain RMSNorm over a shared BF16 input `x [H, T]`: computes `inv_rms` once
 * and writes `out1 = rmsnorm(x, w1, eps)` and `out2 = rmsnorm(x, w2, eps)` in one launch.
 * Requires contiguous 16B-aligned BF16 tensors with `H % 8 == 0` and `H <= 4096`.
 */
void rmsnorm_dual(const Tensor& x, const Tensor& w1, const Tensor& w2, float eps, Tensor& out1,
                  Tensor& out2, cudaStream_t stream);

/**
 * Fused MTP input preparation: gathers BF16 `embedding_table[tokens[t], :]`, applies plain
 * RMSNorm with `emb_norm_weight` into `cat_out[0..H-1, t]`, and applies plain RMSNorm to
 * `prev_hiddens[:, t]` with `hid_norm_weight` into `cat_out[H..2*H-1, t]` in one launch.
 * Requires dense BF16 `embedding_table` (`[H, V]`), contiguous 16B-aligned BF16 `prev_hiddens [H, T]`,
 * `emb_norm_weight [H]`, `hid_norm_weight [H]`, `cat_out [2*H, T]`, `H % 8 == 0`, `H <= 4096`.
 */
void mtp_embed_dual_rmsnorm_concat(const Tensor& tokens, const Tensor& embedding_table,
                                   const Tensor& prev_hiddens, const Tensor& emb_norm_weight,
                                   const Tensor& hid_norm_weight, float eps, Tensor& cat_out,
                                   cudaStream_t stream);

} // namespace infernix::ops
