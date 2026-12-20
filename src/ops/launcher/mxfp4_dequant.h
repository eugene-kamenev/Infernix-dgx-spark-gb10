#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void mxfp4_dequant_launch(const Weight& w, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops::detail
