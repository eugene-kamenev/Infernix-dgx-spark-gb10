#pragma once

// Generic fallback for row-scaled FP8 (fp8_e4m3fn_row_bf16 / fp8_e4m3fn_row_f32) shapes that do
// not have a dedicated /shapes/ registration (e.g. NemoChonk trunk and output head). Dispatches
// aligned BF16-output prefill shapes (N % 128 == 0, K % 128 == 0, T >= 17) to Blackwell TMA+MMA
// Tensor Core kernels (A8 when permitted, A16 otherwise), and tuned streaming GEMV for T <= 8.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

std::size_t fp8_generic_workspace_capacity_bytes(QType qtype, std::int32_t n, std::int32_t k,
                                                 LinearPolicy policy, std::int32_t min_tokens,
                                                 std::int32_t max_tokens);

void fp8_generic_launch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                        WorkspaceArena* workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
