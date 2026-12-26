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

} // namespace infernix::ops
