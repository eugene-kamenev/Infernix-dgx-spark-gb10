#include "core/weight.h"
#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_plan.h"
#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_kernels.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rmsnorm.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::size_t align256(std::size_t bytes) noexcept { return (bytes + 255U) & ~std::size_t{255U}; }

constexpr std::size_t workspace_bytes(std::int32_t hidden, std::int32_t tokens) noexcept {
    return static_cast<std::size_t>(hidden) * static_cast<std::size_t>(tokens) *
           sizeof(std::uint16_t);
}

} // namespace

std::size_t bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(std::int32_t hidden,
                                                                       std::int32_t min_width,
                                                                       std::int32_t max_width,
                                                                       std::int32_t min_batch,
                                                                       std::int32_t max_batch,
                                                                       QType qtype) {
    if (hidden != 5120 && hidden != 2560 && hidden != 3072 && hidden != 2304 && hidden != 2048 &&
        hidden != 6656) {
        throw std::invalid_argument(
            "dynamic grouped conv prepare workspace: H must be 5120, 2560, 3072, 2304, 2048 or 6656");
    }
    if (min_width < 2 || max_width > 24 || min_width > max_width || min_batch < 1 ||
        max_batch > 8 || min_batch > max_batch) {
        throw std::invalid_argument("dynamic grouped conv prepare workspace: invalid W/B interval");
    }
    const std::int32_t max_cols = max_width * max_batch;
    const std::size_t base_ws   = workspace_bytes(hidden, max_cols);
    if (qtype == QType::NVFP4 && hidden == 3072) {
        const std::size_t coeff_ws = align256(static_cast<std::size_t>(1536) *
                                              static_cast<std::size_t>(max_cols) *
                                              sizeof(std::uint16_t));
        const std::size_t lin_ws =
            ops::linear_workspace_capacity_bytes(QType::NVFP4, 1536, 3072,
                                                 ops::LinearPolicy::A16Only, 1, max_cols);
        return align256(base_ws) + coeff_ws + align256(lin_ws) + 256U;
    }
    return base_ws;
}

void bf16_dynamic_grouped_conv_prepare_dispatch(const Tensor& residual, const Tensor& norm,
                                                float eps, const Tensor& base, const Weight& weight,
                                                Tensor& prepared, Tensor& finish,
                                                WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope              = workspace.scope();
    const std::int32_t rows = residual.ne[0];
    const std::int32_t cols = residual.ne[1] * residual.ne[2];
    const auto span         = workspace.alloc_bytes(workspace_bytes(rows, cols));
    Tensor normalized(span.data, DType::BF16, {rows, residual.ne[1], residual.ne[2]});
    rmsnorm(residual, norm, eps, false, normalized, stream);
    if (weight.qtype == QType::NVFP4) {
        Tensor coeffs = workspace.alloc(DType::BF16, {weight.n, cols});
        ops::linear(normalized.view({rows, cols}), weight, coeffs, ops::LinearPolicy::A16Only,
                    workspace, stream);
        bf16_dynamic_grouped_conv_prepare_apply_launch(normalized, base, coeffs, prepared, finish,
                                                       base.ne[1], stream);
        return;
    }
    if (cols <= 64) {
        bf16_dynamic_grouped_conv_prepare_fused_sliced_launch(normalized, base, weight, prepared,
                                                              finish, stream);
    } else {
        bf16_dynamic_grouped_conv_prepare_fused_tma_launch(normalized, base, weight, prepared,
                                                           finish, stream);
    }
}

} // namespace infernix::ops::detail
