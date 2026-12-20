#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Decodes a stored pre-packed OCP MXFP4 matrix (qtype MXFP4_E2M1_G32_E8M0, layout
 * g32_scale_rows16_v1, logical [N, K]) into a BF16 matrix:
 *
 *     W[n, k] = e2m1(code[n, k]) * 2^(e[n, k / 32] - 127)
 *
 * `w.n = N`, `w.k = K` (K a multiple of 32, N a multiple of 16); the code plane is [N, K / 2]
 * bytes (two E2M1 codes per byte, the even K coordinate in the low nibble) and the scale plane is
 * the rows16 tiling of the UE8M0 group words. `out` is a contiguous BF16 tensor with ne
 * {K, N, 1, 1}: its flat storage is the row-major [N, K] matrix (the engine's feature-major view
 * of a BF16 weight). Every 4-bit code is finite; the decoded values are exact in BF16 for the
 * admitted scale words.
 */
void mxfp4_dequant(const Weight& w, Tensor& out, cudaStream_t stream = nullptr);

} // namespace infernix::ops
