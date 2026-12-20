#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops::detail {

void gated_rmsnorm_groups_launch(const Tensor& x, const Tensor& weight, const Tensor& gate, float eps,
                                 std::int32_t group_size, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops::detail
