#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops::detail {

void sigmoid_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, const Tensor& scores,
                           Tensor& idx, Tensor& wt, std::int32_t k, std::int32_t experts,
                           std::int32_t topk, float route_scale, cudaStream_t stream,
                           bool allow_mma = true, float mass_cap_override = -1.0F,
                           std::int32_t out_topk = 0);

} // namespace infernix::ops::detail
