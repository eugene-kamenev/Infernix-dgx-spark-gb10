#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

void pixtral_rope_2d_launch(Tensor& q, Tensor& k, std::int32_t height, std::int32_t width,
                            float theta, cudaStream_t stream);

void pixtral_patch_merge_unfold_launch(const Tensor& x, Tensor& out, std::int32_t height,
                                       std::int32_t width, std::int32_t merge_size,
                                       cudaStream_t stream);

} // namespace infernix::ops::detail
