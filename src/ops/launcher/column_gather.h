#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void column_gather_launch(const Tensor& src, const Tensor& ids, Tensor& dst, cudaStream_t stream);

} // namespace infernix::ops::detail
