#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: engram_lookup_norm. For each token t and lookup head h, over the head's D = 96 values:
 *
 *   e[d]        = rows[d, h, t]
 *   out[hD+d,t] = bf16(e[d] (mean e^2 + eps)^-1/2 weight[d, h])
 *
 * rows BF16 [D, heads, T]; weight BF16 [D, heads]; out BF16 [heads*D, T]. All contiguous, out 16-byte
 * aligned. An absent row is all zeros and gives zeros. eps is torch.nn.RMSNorm's default, FP32 epsilon,
 * in both references. The oracle is the formula in FP64.
 */
void engram_lookup_norm(const Tensor& rows, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream);

struct EngramGateWeights {
    Tensor bias;       ///< BF16 [H, S+1]: the S key projections' biases, then the value projection's
    Tensor key_norm;   ///< BF16 [H, S]
    Tensor query_norm; ///< BF16 [H, S]
    Tensor pre_gamma;  ///< BF16 [H]
    Tensor scales;     ///< BF16 [H, S]: the ungated branch's per-stream scales
};

/**
 * Op: engram_gate. Adds the gated lookup to each of the S = 4 residual streams in place:
 *
 *   K_s = projected[sH + d] + bias[d, s],  V = projected[SH + d] + bias[d, S]
 *   n(v)      = v (mean v^2 + eps)^-1/2
 *   dot_s     = H^-1/2 sum_d n(K_s)[d] key_norm[d, s] n(R_s)[d] query_norm[d, s]
 *   gate_s    = sigmoid(sign(dot_s) sqrt(max(|dot_s|, 1e-6)))              (sign(0) = 0)
 *   R_s[d]    = bf16(R_s[d] + (gate_s + scales[d, s]) pre_gamma[d] n(V)[d])
 *
 * projected BF16 [(S+1)H, T] is the bias-free product of the row-concatenated key projections and
 * value projection [(S+1)H, heads*D] with engram_lookup_norm's output. residual BF16 [S*H, T],
 * stream-major. live, when not null, is I32 [T]: a column with live = 0 (padding and visual tokens own
 * no n-gram) keeps its residual bits. The oracle is the formula in FP64; intermediates are FP32. A
 * column's bits do not depend on T or on the other columns. H = 3072; contiguous, 16-byte aligned.
 */
void engram_gate(const Tensor& projected, const EngramGateWeights& weights, const Tensor* live, float eps,
                 Tensor& residual, cudaStream_t stream);

} // namespace infernix::ops
