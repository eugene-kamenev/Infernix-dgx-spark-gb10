#pragma once

#include "core/weight.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

[[nodiscard]] std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                                std::int32_t input_rows,
                                                                LinearPolicy policy,
                                                                std::int32_t min_tokens,
                                                                std::int32_t max_tokens);

[[nodiscard]] bool nvfp4_linear_column_invariant_route(std::int32_t output_rows,
                                                       std::int32_t input_rows) noexcept;

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream,
                    LinearRoutes routes = LinearRoutes::Exact);

[[nodiscard]] bool nvfp4_gated_rmsnorm_supported(const Weight& weight, const Tensor& norm_weight,
                                                 std::int32_t head_dim, LinearPolicy policy,
                                                 LinearRoutes routes, std::int32_t columns) noexcept;

void nvfp4_gated_rmsnorm_dispatch(const Tensor& x, const Tensor& z, const Tensor& norm_weight,
                                  std::int32_t head_dim, bool sigmoid_gate, float eps,
                                  const Weight& weight, Tensor& out, LinearPolicy policy,
                                  WorkspaceArena* workspace, cudaStream_t stream,
                                  LinearRoutes routes = LinearRoutes::Exact);

bool nvfp4_multi_k3072_launch(const Tensor& x, std::span<const Weight* const> weights,
                              std::span<Tensor* const> outs, cudaStream_t stream);

} // namespace infernix::ops::detail
