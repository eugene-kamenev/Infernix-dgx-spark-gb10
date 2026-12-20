#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * NemoChonk tanh-clamped squared ReLU (reference `moe.py` `clamped_relu2`):
 *
 *   c   = bf16( clamp_scale * tanh( fp32(x) / clamp_scale ) )
 *   out = bf16( fp32(relu(c)) * fp32(relu(c)) )
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors (the expert/dense intermediate width by
 * tokens). clamp_scale > 0 and finite. `out` must not alias `x`.
 */
void clamped_relu2(const Tensor& x, Tensor& out, float clamp_scale, cudaStream_t stream = nullptr);

} // namespace infernix::ops
