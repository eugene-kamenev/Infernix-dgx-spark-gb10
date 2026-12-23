#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail {
namespace {

template <class ActivationGeometry, bool Rht16>
void launch_quantize_exact_rht16(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                                 Nvfp4ScaleLayout layout, cudaStream_t stream, bool reciprocal) {
    const std::int32_t tokens = x.ne[1];
    constexpr int kThreads    = 256;
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    // The tiled plane is allocated and addressed over whole tiles, so its launch has to reach the
    // padding of the last one; the row-major plane stops at the real token count.
    const std::int32_t written_tokens =
        layout != Nvfp4ScaleLayout::RowMajor ? nvfp4_a4_padded_tokens(tokens, layout) : tokens;
    const std::int32_t tasks = written_tokens * ActivationGeometry::kGroupsPerRow;
    const int blocks         = (tasks + kThreads - 1) / kThreads;
    // The tiled plane exists only for a K whose group count divides into whole tiles. Registered
    // Ks all do; gating the instantiation keeps a future K that does not out of a hard compile
    // error and into a runtime message.
    if constexpr (ActivationGeometry::kGroupsPerRow % kNvfp4ScaleTileGroups == 0) {
        if (layout != Nvfp4ScaleLayout::RowMajor) {
            if (layout == Nvfp4ScaleLayout::Tiled128) {
                if (reciprocal) {
                    nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads,
                                             Nvfp4ScaleLayout::Tiled128, true, Rht16>
                        <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales,
                                                          tokens, written_tokens,
                                                          weight.input_scale_divisor);
                } else {
                    nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads,
                                             Nvfp4ScaleLayout::Tiled128, false, Rht16>
                        <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales,
                                                          tokens, written_tokens,
                                                          weight.input_scale_divisor);
                }
            } else {
                if (reciprocal) {
                    nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads,
                                             Nvfp4ScaleLayout::Tiled256, true, Rht16>
                        <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales,
                                                          tokens, written_tokens,
                                                          weight.input_scale_divisor);
                } else {
                    nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads,
                                             Nvfp4ScaleLayout::Tiled256, false, Rht16>
                        <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales,
                                                          tokens, written_tokens,
                                                          weight.input_scale_divisor);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    } else if (layout != Nvfp4ScaleLayout::RowMajor) {
        throw std::invalid_argument("nvfp4 A4 tiled scales need K groups in whole tiles");
    }
    // The row-major plane feeds the MMA routes, the decode widths a CUDA Graph captures.
    if (reciprocal) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(blocks), dim3(kThreads), 0, stream},
            nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads, Nvfp4ScaleLayout::RowMajor,
                                     true, Rht16>,
            input, workspace.codes, workspace.scales, tokens, written_tokens,
            weight.input_scale_divisor));
        return;
    }
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(blocks), dim3(kThreads), 0, stream},
        nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads, Nvfp4ScaleLayout::RowMajor, false,
                                 Rht16>,
        input, workspace.codes, workspace.scales, tokens, written_tokens,
        weight.input_scale_divisor));
}

template <class ActivationGeometry>
void launch_quantize_exact(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                           Nvfp4ScaleLayout layout, cudaStream_t stream, bool reciprocal) {
    if (weight.layout == QuantLayout::BlockScaleK16M128x4Rht16) {
        launch_quantize_exact_rht16<ActivationGeometry, true>(x, weight, workspace, layout, stream,
                                                            reciprocal);
    } else {
        launch_quantize_exact_rht16<ActivationGeometry, false>(x, weight, workspace, layout, stream,
                                                             reciprocal);
    }
}

template <class ActivationGeometry, int Terms, Nvfp4ScaleLayout Layout, bool Rht16>
void launch_residual_exact_rht16(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                                 cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    constexpr int kThreads    = 256;
    const std::int32_t written_tokens =
        Layout != Nvfp4ScaleLayout::RowMajor ? nvfp4_a4_padded_tokens(tokens, Layout) : tokens;
    const pdl::Dependency dep =
        (Layout == Nvfp4ScaleLayout::RowMajor && tokens <= 16) ? pdl::Dependency::Programmatic
                                                               : pdl::Dependency::Serialized;
    if (workspace.row_scales != nullptr) {
        constexpr int kRowScaleThreads =
            ActivationGeometry::kGroupsPerRow <= 64
                ? 64
                : (ActivationGeometry::kGroupsPerRow == 96
                       ? 96
                       : (ActivationGeometry::kGroupsPerRow == 128
                              ? 128
                              : (ActivationGeometry::kGroupsPerRow <= 160
                                     ? 160
                                     : (ActivationGeometry::kGroupsPerRow == 192
                                            ? 192
                                            : (ActivationGeometry::kGroupsPerRow == 384 ? 384 : 256)))));
        CUDA_CHECK(pdl::launch_with(
            dep, {dim3(written_tokens), dim3(kRowScaleThreads), 0, stream},
            nvfp4_a4_row_scaled_residual_quantize_kernel<ActivationGeometry, kRowScaleThreads, Terms,
                                                         Layout, Rht16>,
            static_cast<const __nv_bfloat16*>(x.data), workspace.codes, workspace.scales,
            workspace.row_scales, tokens, static_cast<std::int64_t>(workspace.code_plane),
            static_cast<std::int64_t>(workspace.scale_plane)));
        return;
    }
    const int blocks =
        (written_tokens * ActivationGeometry::kGroupsPerRow + kThreads - 1) / kThreads;
    CUDA_CHECK(pdl::launch_with(
        dep, {dim3(blocks), dim3(kThreads), 0, stream},
        nvfp4_a4_residual_quantize_kernel<ActivationGeometry, kThreads, Terms, Layout, Rht16>,
        static_cast<const __nv_bfloat16*>(x.data), workspace.codes, workspace.scales, tokens,
        written_tokens, weight.input_scale_divisor,
        static_cast<std::int64_t>(workspace.code_plane),
        static_cast<std::int64_t>(workspace.scale_plane)));
}

template <class ActivationGeometry, int Terms, Nvfp4ScaleLayout Layout>
void launch_residual_exact(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                           cudaStream_t stream) {
    if (weight.layout == QuantLayout::BlockScaleK16M128x4Rht16) {
        launch_residual_exact_rht16<ActivationGeometry, Terms, Layout, true>(x, weight, workspace,
                                                                           stream);
    } else {
        launch_residual_exact_rht16<ActivationGeometry, Terms, Layout, false>(x, weight, workspace,
                                                                            stream);
    }
}

template <class ActivationGeometry, int kTerms>
void launch_residual(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                     Nvfp4ScaleLayout layout, cudaStream_t stream) {
    if (layout == Nvfp4ScaleLayout::Tiled128 || layout == Nvfp4ScaleLayout::Tiled256) {
        // The 128-token tile feeds the prefill band's residual GEMM and the 256-token tile its wide
        // band; both address the plane in whole scale tiles, which a K must supply in whole.
        const bool tiled_128 = layout == Nvfp4ScaleLayout::Tiled128;
        if constexpr (ActivationGeometry::kGroupsPerRow % kNvfp4ScaleTileGroups == 0) {
            if (tiled_128) {
                launch_residual_exact<ActivationGeometry, kTerms, Nvfp4ScaleLayout::Tiled128>(
                    x, weight, workspace, stream);
            } else {
                launch_residual_exact<ActivationGeometry, kTerms, Nvfp4ScaleLayout::Tiled256>(
                    x, weight, workspace, stream);
            }
            return;
        }
        throw std::invalid_argument("nvfp4 A4 residual tiled scales need K groups in whole tiles");
    }
    launch_residual_exact<ActivationGeometry, kTerms, Nvfp4ScaleLayout::RowMajor>(x, weight,
                                                                                 workspace, stream);
}

// Row-major planes feed the MMA routes; the token-tiled scale planes the TMA routes.
void launch_nvfp4_a4_residual_quantize(const Tensor& x, const Weight& weight,
                                       Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout,
                                       cudaStream_t stream) {
    if ((layout != Nvfp4ScaleLayout::RowMajor && layout != Nvfp4ScaleLayout::Tiled128 &&
         layout != Nvfp4ScaleLayout::Tiled256) ||
        (workspace.terms != 1 && workspace.terms != kNvfp4A4ResidualTerms)) {
        throw std::invalid_argument("nvfp4 A4 residual: row-major or token-tiled planes");
    }
    const std::size_t tokens = static_cast<std::size_t>(x.ne[1]);
    const std::size_t scale_tokens =
        layout == Nvfp4ScaleLayout::RowMajor
            ? tokens
            : static_cast<std::size_t>(nvfp4_a4_padded_tokens(x.ne[1], layout));
    if (workspace.code_plane < tokens * (static_cast<std::size_t>(weight.k) / 2) ||
        workspace.scale_plane < scale_tokens * (static_cast<std::size_t>(weight.k) / 16)) {
        throw std::invalid_argument("nvfp4 A4 residual: planes smaller than the call");
    }
    const auto dispatch_k = [&]<int kTerms>() {
        switch (weight.k) {
        case Nvfp4Activation512Geometry::kInputRows:
            launch_residual<Nvfp4Activation512Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation768Geometry::kInputRows:
            launch_residual<Nvfp4Activation768Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation1536Geometry::kInputRows:
            launch_residual<Nvfp4Activation1536Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation2048Geometry::kInputRows:
            launch_residual<Nvfp4Activation2048Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation2560Geometry::kInputRows:
            launch_residual<Nvfp4Activation2560Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation3072Geometry::kInputRows:
            launch_residual<Nvfp4Activation3072Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation4096Geometry::kInputRows:
            launch_residual<Nvfp4Activation4096Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation5120Geometry::kInputRows:
            launch_residual<Nvfp4Activation5120Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation6144Geometry::kInputRows:
            launch_residual<Nvfp4Activation6144Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation12288Geometry::kInputRows:
            launch_residual<Nvfp4Activation12288Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        case Nvfp4Activation17408Geometry::kInputRows:
            launch_residual<Nvfp4Activation17408Geometry, kTerms>(x, weight, workspace, layout, stream);
            return;
        default:
            throw std::invalid_argument("nvfp4 A4 residual quantize: unsupported K");
        }
    };
    if (workspace.terms == 1) {
        dispatch_k.template operator()<1>();
    } else {
        dispatch_k.template operator()<kNvfp4A4ResidualTerms>();
    }
}

} // namespace

void launch_nvfp4_a4_quantize(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                              Nvfp4ScaleLayout layout, cudaStream_t stream,
                              bool reciprocal_quotient) {
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("nvfp4 A4 requires caller workspace");
    }
    if (workspace.terms > 1 || workspace.row_scales != nullptr) {
        launch_nvfp4_a4_residual_quantize(x, weight, workspace, layout, stream);
        return;
    }
    // The tiled layout writes the padding of the last tile, so it needs a plane allocated over the
    // padded token count. Check that here, where the layout is acted on, rather than trust each
    // caller to have sized it that way.
    if (layout != Nvfp4ScaleLayout::RowMajor) {
        const std::size_t needed =
            static_cast<std::size_t>(nvfp4_a4_padded_tokens(x.ne[1], layout)) *
            (static_cast<std::size_t>(weight.k) / 16);
        if (workspace.scale_bytes < needed) {
            throw std::invalid_argument(
                "nvfp4 A4 tiled scales need a plane allocated over whole token tiles");
        }
    }
    switch (weight.k) {
    case Nvfp4Activation512Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation512Geometry>(x, weight, workspace, layout, stream,
                                                          reciprocal_quotient);
        return;
    case Nvfp4Activation1536Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation1536Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation2048Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation2048Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation2560Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation2560Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation3072Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation3072Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation4096Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation4096Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation5120Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation5120Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation6144Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation6144Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation6656Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation6656Geometry>(x, weight, workspace, layout, stream,
                                                           reciprocal_quotient);
        return;
    case Nvfp4Activation12288Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation12288Geometry>(x, weight, workspace, layout, stream,
                                                            reciprocal_quotient);
        return;
    case Nvfp4Activation17408Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation17408Geometry>(x, weight, workspace, layout, stream,
                                                            reciprocal_quotient);
        return;
    case Nvfp4Activation19968Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation19968Geometry>(x, weight, workspace, layout, stream,
                                                            reciprocal_quotient);
        return;
    default:
        throw std::invalid_argument("nvfp4 A4 quantize: unsupported K");
    }
}

void launch_nvfp4_rht16_bf16(const Tensor& x, __nv_bfloat16* output, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || x.ne[0] <= 0 || (x.ne[0] % 16) != 0 || x.ne[1] <= 0 ||
        output == nullptr) {
        throw std::invalid_argument("nvfp4 RHT-16 BF16 transform: invalid tensor geometry");
    }
    const std::int64_t groups =
        static_cast<std::int64_t>(x.ne[1]) * (static_cast<std::int64_t>(x.ne[0]) / 16);
    constexpr int kThreads = 256;
    const int blocks       = static_cast<int>((groups + kThreads - 1) / kThreads);
    nvfp4_rht16_bf16_kernel<kThreads><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), output, groups);
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_a4_gated_rmsnorm_quantize(const Tensor& x, const Tensor& z,
                                            const Tensor& norm_weight, bool sigmoid_gate, float eps,
                                            const Weight& weight, Nvfp4A4Workspace workspace,
                                            Nvfp4ScaleLayout layout, cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr ||
        workspace.row_scales == nullptr ||
        (layout != Nvfp4ScaleLayout::Tiled128 && layout != Nvfp4ScaleLayout::Tiled256) ||
        weight.k != Nvfp4Activation4096Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 A4 gated rmsnorm quantize: unsupported geometry");
    }
    const std::int32_t tokens         = x.ne[1];
    const std::int32_t written_tokens = nvfp4_a4_padded_tokens(tokens, layout);
    const auto* x_ptr   = static_cast<const __nv_bfloat16*>(x.data);
    const auto* z_ptr   = static_cast<const __nv_bfloat16*>(z.data);
    const auto* w_ptr   = static_cast<const __nv_bfloat16*>(norm_weight.data);
    const bool rht16    = weight.layout == QuantLayout::BlockScaleK16M128x4Rht16;
    if (layout == Nvfp4ScaleLayout::Tiled128) {
        if (rht16) {
            nvfp4_a4_gated_rmsnorm_quantize_kernel<Nvfp4ScaleLayout::Tiled128, true>
                <<<written_tokens, 256, 0, stream>>>(x_ptr, z_ptr, w_ptr, workspace.codes,
                                                     workspace.scales, workspace.row_scales,
                                                     tokens, written_tokens, eps, sigmoid_gate);
        } else {
            nvfp4_a4_gated_rmsnorm_quantize_kernel<Nvfp4ScaleLayout::Tiled128, false>
                <<<written_tokens, 256, 0, stream>>>(x_ptr, z_ptr, w_ptr, workspace.codes,
                                                     workspace.scales, workspace.row_scales,
                                                     tokens, written_tokens, eps, sigmoid_gate);
        }
    } else {
        if (rht16) {
            nvfp4_a4_gated_rmsnorm_quantize_kernel<Nvfp4ScaleLayout::Tiled256, true>
                <<<written_tokens, 256, 0, stream>>>(x_ptr, z_ptr, w_ptr, workspace.codes,
                                                     workspace.scales, workspace.row_scales,
                                                     tokens, written_tokens, eps, sigmoid_gate);
        } else {
            nvfp4_a4_gated_rmsnorm_quantize_kernel<Nvfp4ScaleLayout::Tiled256, false>
                <<<written_tokens, 256, 0, stream>>>(x_ptr, z_ptr, w_ptr, workspace.codes,
                                                     workspace.scales, workspace.row_scales,
                                                     tokens, written_tokens, eps, sigmoid_gate);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
