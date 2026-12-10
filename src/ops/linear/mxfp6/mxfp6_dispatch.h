#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr std::int32_t kMxfp6A8MinTokens = 64;

[[nodiscard]] std::size_t mxfp6_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                                LinearPolicy policy, std::int32_t min_tokens,
                                                                std::int32_t max_tokens);

void mxfp6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy, LinearRoutes routes,
                    WorkspaceArena* workspace, cudaStream_t stream);

void mxfp6_linear_swiglu_dispatch(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                                  LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream);

void mxfp6_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, LinearPolicy policy,
                              LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream);

void mxfp6_gdn_conv_snapshot_dispatch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                      Tensor& conv_states, const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, Tensor& query, Tensor& key, Tensor& value,
                                      Tensor& z, cudaStream_t stream,
                                      LinearRoutes routes = LinearRoutes::Exact);

} // namespace infernix::ops::detail
