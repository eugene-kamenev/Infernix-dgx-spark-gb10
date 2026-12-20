#pragma once

#include "core/tensor.h"
#include "infernix/ops/gdp_prepare.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void gdp_prepare_launch(const GdpPrepareConfig& config, const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                        Tensor& g_out, Tensor& beta_out, cudaStream_t stream);

void gdp_compact_launch(const Tensor& src, Tensor& dst, std::int32_t value_dim,
                        std::int32_t householder, cudaStream_t stream);

} // namespace infernix::ops::detail
