#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * Gathers the token columns `ids[i]` of `src` into `dst`:
 *
 *   dst[c, i] = src[c, ids[i]]
 *
 * src contiguous BF16 [C, T]; ids contiguous I32 [N] with values in [0, T); dst contiguous BF16
 * [C, N]. Inputs and output must not overlap.
 */
void column_gather(const Tensor& src, const Tensor& ids, Tensor& dst, cudaStream_t stream = nullptr);

/**
 * Accumulates `weights[i] * src[:, i]` into the FP32 column `dst[:, ids[i]]`:
 *
 *   dst[c, ids[i]] += fp32(src[c, i]) * weights[i]
 *
 * src contiguous BF16 [C, N]; ids contiguous I32 [N] (distinct within one call, in [0, T));
 * weights contiguous FP32 [N]; dst contiguous FP32 [C, T]. Sequential calls on one stream
 * accumulate an expert's outputs over the tokens it serves.
 */
void column_accumulate(const Tensor& src, const Tensor& ids, const Tensor& weights, Tensor& dst,
                       cudaStream_t stream = nullptr);

} // namespace infernix::ops
