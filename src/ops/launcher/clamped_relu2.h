#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void clamped_relu2_launch(const Tensor& x, Tensor& out, float clamp_scale, cudaStream_t stream);

} // namespace infernix::ops::detail
