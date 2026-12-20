#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk GDP output norm (reference FLA `rms_norm_ref`, norm_before_gate=False, group_size =
 * head value dim): per group g of `group_size` contiguous features (ne[0] split into groups):
 *
 *   y[d, t]   = fp32(x[d,t]) * silu(fp32(gate[d,t]))         // gate before norm, FP32
 *   inv[t, g] = rsqrt( (1/group_size) * sum_{d in g} y[d,t]^2 + eps )
 *   out[d, t] = bf16( y[d,t] * inv[t, g] * fp32(weight[d]) )
 *
 * x, gate, out are contiguous BF16 [D, T]; weight is BF16 [D]; D % group_size == 0.
 */
void gated_rmsnorm_groups(const Tensor& x, const Tensor& weight, const Tensor& gate, float eps,
                          std::int32_t group_size, Tensor& out, cudaStream_t stream = nullptr);

} // namespace infernix::ops
