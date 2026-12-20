#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void mxfp4_linear_launch(const Weight& w, const Tensor& x, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops::detail
