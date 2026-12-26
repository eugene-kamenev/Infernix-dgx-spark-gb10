#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// Internal A4 GEMM schedules that the projection selects per token band. Exposed so the bench can
// sweep them directly and retune the band edges for the current device.
enum class Nvfp4AttnInputA4ScheduleId {
    M32N64,
    M32N128,
    M64N128,
    M128N128Pipelined,
    M128N128Resident,
    Tma128,
    Tma256,
};

struct Nvfp4AttnInputA4Problem {
    std::int32_t input_rows;
    std::int32_t query_rows;
    std::int32_t kv_rows;
    std::int32_t parent_rows;
    std::int32_t padded_k;
    std::int32_t cols;
};

[[nodiscard]] std::size_t nvfp4_attn_input_workspace_capacity_bytes(LinearPolicy policy,
                                                                    std::int32_t min_tokens,
                                                                    std::int32_t max_tokens);

// A16ColumnInvariant: one sliced-K schedule family (8 K-warps) for every T, so a column's
// arithmetic does not depend on the call's other columns.
void nvfp4_attn_input_invariant_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                       Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream);
void nvfp4_attn_input_a16_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                 Tensor& k, Tensor& v, cudaStream_t stream);

// Muse Glimmer 1.5 DFlash2 drafter's [6144, 6656] NVFP4 Q/K/V parent (q=4096, k=1024, v=1024).
void nvfp4_dflash2_attn_input_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k,
                                     Tensor& v, cudaStream_t stream);

void nvfp4_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                    Tensor& k, Tensor& v, cudaStream_t stream);

void nvfp4_attn_input_a4_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                Tensor& k, Tensor& v, Nvfp4A4Workspace workspace,
                                cudaStream_t stream);

// Shared by the ordinary A4 launcher and the fused RMSNorm entry: the TMA cutoff and the tiled
// activation-scale plane that route reads. The quantizer that feeds the TMA route must write the
// same layout, so both entries derive it here.
[[nodiscard]] inline constexpr bool nvfp4_attn_input_tma_route(std::int32_t tokens) {
    return tokens >= 129;
}

[[nodiscard]] inline constexpr Nvfp4ScaleLayout nvfp4_attn_input_scale_layout(std::int32_t tokens) {
    return !nvfp4_attn_input_tma_route(tokens) ? Nvfp4ScaleLayout::RowMajor
           : tokens <= 384                     ? Nvfp4ScaleLayout::Tiled128
                                               : Nvfp4ScaleLayout::Tiled256;
}

void launch_nvfp4_attn_input_fused_rmsnorm_quantize(const Tensor& residual,
                                                    const Tensor& norm_weight, float eps,
                                                    float input_scale_divisor,
                                                    Nvfp4A4Workspace workspace,
                                                    Nvfp4ScaleLayout layout, cudaStream_t stream);

void nvfp4_attn_input_fused_rmsnorm_launch(const Tensor& residual, const Tensor& norm_weight,
                                           float eps, const Weight& weight, Tensor& q, Tensor& gate,
                                           Tensor& k, Tensor& v, WorkspaceArena& workspace,
                                           cudaStream_t stream);

void nvfp4_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                               Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena* workspace,
                               cudaStream_t stream);

const char* nvfp4_attn_input_a4_schedule_name(Nvfp4AttnInputA4ScheduleId schedule) noexcept;
bool nvfp4_attn_input_a4_candidate_is_legal(Nvfp4AttnInputA4ScheduleId schedule,
                                            const Nvfp4AttnInputA4Problem& problem) noexcept;
void nvfp4_attn_input_a4_execute_candidate(Nvfp4AttnInputA4ScheduleId schedule, const Tensor& x,
                                           const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                                           Tensor& v, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
