#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * Fused OCP MXFP4 weight projection: out[n, t] = sum_k decode(w)[n, k] * fp32(x[k, t]), where the
 * stored weight is `mxfp4_e2m1_g32_e8m0` in `g32_scale_rows16_v1` (E2M1 codes, two per K byte, one
 * UE8M0 scale per 32 K elements in 16-row tiles). `x` is contiguous BF16 [K, M] and `out`
 * contiguous BF16 [N, M]; the weight is decoded in-kernel (no BF16 weight materialization), the
 * products and reductions are FP32 and the store is BF16. N % 16 == 0, K % 32 == 0, M >= 1.
 * The oracle decodes the weight exactly (e2m1 * 2^(scale - 127)) and evaluates the dot products
 * in FP64 from the represented BF16 x.
 */
void mxfp4_linear(const Weight& w, const Tensor& x, Tensor& out, cudaStream_t stream = nullptr);

} // namespace infernix::ops
