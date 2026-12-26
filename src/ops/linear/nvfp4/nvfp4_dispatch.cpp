#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
const std::array kShapes{&kNvfp4N14336K5120, &kNvfp4N16384K5120, &kNvfp4N34816K5120,
                         &kNvfp4N5120K6144, &kNvfp4N5120K17408, &kNvfp4N16384K2560,
                         &kNvfp4N13952K2560, &kNvfp4N12800K2560, &kNvfp4N2560K6144,
                         &kNvfp4N2048K2560, &kNvfp4N6144K2560, &kNvfp4N512K2560,
                         &kNvfp4N128K2560, &kNvfp4N10240K2560, &kNvfp4N2560K2560,
                         &kNvfp4N1280K2560, &kNvfp4N2560K640, &kNvfp4N13824K2304, &kNvfp4N2304K6912,
                         &kNvfp4N12288K2048, &kNvfp4N2048K4096, &kNvfp4N9856K2048, &kNvfp4N1024K2048,
                         &kNvfp4N2048K512, &kNvfp4N10240K2048,
                         &kNvfp4N3072K3072, &kNvfp4N9216K3072, &kNvfp4N4608K3072,
                         &kNvfp4N3072K1536, &kNvfp4N1536K3072, &kNvfp4N4096K3072,
                         &kNvfp4N3072K4096, &kNvfp4N256K3072, &kNvfp4N512K3072,
                         &kNvfp4N768K3072, &kNvfp4N3072K768, &kNvfp4N12288K3072,
                         &kNvfp4N24576K3072, &kNvfp4N5120K3072, &kNvfp4N3072K12288,
                         &kNvfp4N3072K15360, &kNvfp4N3072K6144,
                         &kNvfp4N8704K6656, &kNvfp4N6656K4096,
                         &kNvfp4N39936K6656, &kNvfp4N6656K19968,
                         &kNvfp4N6656K33280, &kNvfp4N8960K1536,
                         &kNvfp4N10496K2048, &kNvfp4N1536K2048, &kNvfp4N2048K12288,
                         &kNvfp4N2048K2048, &kNvfp4N2048K6144, &kNvfp4N2560K2048,
                         &kNvfp4N4096K6144, &kNvfp4N4224K2048, &kNvfp4N6144K2048,
                         &kNvfp4N8192K2048};

const Nvfp4LinearShape& resolve_shape(std::int32_t n, std::int32_t k, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    for (const auto* shape : kShapes) {
        if (shape->n == n && shape->k == k) {
            if (column_invariant(policy) && shape->invariant == nullptr)
                throw std::invalid_argument("nvfp4 linear: unsupported policy");
            return *shape;
        }
    }
    throw std::invalid_argument("nvfp4 linear: unsupported shape");
}

bool uses_pair(const Nvfp4LinearShape& shape, LinearPolicy policy, LinearRoutes routes,
               std::int32_t tokens) {
    return (allows_a4_residual(policy) || has_route(routes, LinearRoutes::Nvfp4A4Pair)) &&
           shape.pair != nullptr && tokens >= shape.pair_min_tokens &&
           !(allows_a4(policy) && shape.uses_a4(tokens, tokens));
}

bool nvfp4_single_term_prefill_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("INFERNIX_PREFILL_NVFP4_A4_TERMS");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
}
} // namespace

bool nvfp4_linear_column_invariant_route(std::int32_t output_rows,
                                         std::int32_t input_rows) noexcept {
    for (const auto* shape : kShapes)
        if (shape->n == output_rows && shape->k == input_rows) return shape->invariant != nullptr;
    return false;
}

std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    if (column_invariant(policy)) return 0;
    if (allows_a4_residual(policy) && shape.residual != nullptr)
        return shape.residual_bytes(max_tokens);
    const std::size_t a4 = allows_a4(policy) && shape.uses_a4(min_tokens, max_tokens)
                               ? nvfp4_a4_workspace_capacity_bytes(max_tokens, k)
                               : 0;
    const std::size_t pair =
        shape.pair != nullptr && max_tokens >= shape.pair_min_tokens
            ? nvfp4_a4_workspace_capacity_bytes(max_tokens, k, kNvfp4A4ResidualTerms, true)
            : 0;
    const std::size_t rht16_a16 =
        static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(k) * sizeof(std::uint16_t);
    return std::max({a4, pair, rht16_a16});
}

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream, LinearRoutes routes) {
    validate_nvfp4_weight(weight, "nvfp4 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("nvfp4 linear: T must be positive");
    const auto& shape = resolve_shape(weight.n, weight.k, policy);
    if (column_invariant(policy)) {
        shape.invariant(x, weight, out, stream);
        return;
    }
    if (allows_a4_residual(policy) && shape.residual != nullptr) {
        if (workspace == nullptr)
            throw std::invalid_argument("nvfp4 A4 residual linear requires caller workspace");
        shape.residual(x, weight, out, *workspace, stream);
        return;
    }
    if (uses_pair(shape, policy, routes, x.ne[1])) {
        if (workspace == nullptr)
            throw std::invalid_argument("nvfp4 A4 pair linear requires caller workspace");
        auto scope = workspace->scope();
        const bool k_tma_ok = weight.k == 512 || weight.k == 768 || weight.k == 1536 ||
                              weight.k == 2048 || weight.k == 2560 || weight.k == 3072 ||
                              weight.k == 4096 || weight.k == 5120 || weight.k == 6144 ||
                              weight.k == 12288 || weight.k == 17408;
        if (nvfp4_single_term_prefill_enabled() && x.ne[1] >= 64 && k_tma_ok) {
            const bool narrow = nvfp4_a4_prefer_narrow_token_tile(weight.n, weight.k, x.ne[1]);
            const Nvfp4ScaleLayout layout =
                narrow ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256;
            const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, 1, true);
            launch_nvfp4_a4_quantize(x, weight, scratch, layout, stream);
            const auto operands = nvfp4_a4_operands(weight, scratch, x.ne[1], layout);
            if (narrow) {
                launch_nvfp4_a4_tma_linear_narrow(operands, static_cast<__nv_bfloat16*>(out.data),
                                                  stream);
            } else {
                launch_nvfp4_a4_tma_linear(operands, static_cast<__nv_bfloat16*>(out.data), stream);
            }
            return;
        }
        const auto scratch =
            allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, kNvfp4A4ResidualTerms, true);
        shape.pair(x, weight, out, scratch, stream);
        return;
    }
    if (!allows_a4(policy) || !shape.uses_a4(x.ne[1], x.ne[1])) {
        if (weight.layout == QuantLayout::BlockScaleK16M128x4Rht16) {
            if (x.ne[1] == 1 && shape.a16_rht16_decode != nullptr) {
                shape.a16_rht16_decode(x, weight, out, stream);
                return;
            }
            if (workspace == nullptr)
                throw std::invalid_argument("nvfp4 RHT-16 A16 linear requires caller workspace");
            auto scope   = workspace->scope();
            Tensor x_rot = workspace->alloc(DType::BF16, {weight.k, x.ne[1]});
            launch_nvfp4_rht16_bf16(x, static_cast<__nv_bfloat16*>(x_rot.data), stream);
            shape.a16(x_rot, weight, out, stream);
            return;
        }
        return shape.a16(x, weight, out, stream);
    }
    if (workspace == nullptr)
        throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
    auto scope         = workspace->scope();
    const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k);
    shape.a4(x, weight, out, scratch, stream);
}

bool nvfp4_gated_rmsnorm_supported(const Weight& weight, const Tensor& norm_weight,
                                   std::int32_t head_dim, LinearPolicy policy,
                                   LinearRoutes routes, std::int32_t columns) noexcept {
    if (!nvfp4_single_term_prefill_enabled() || columns < 256 || head_dim != 128 ||
        weight.qtype != QType::NVFP4 || weight.k != 4096 || weight.n <= 0 ||
        (weight.n % 128) != 0 || weight.qdata == nullptr || weight.scales == nullptr ||
        !(weight.input_scale_divisor > 0.0F && std::isfinite(weight.input_scale_divisor)) ||
        norm_weight.data == nullptr || norm_weight.dtype != DType::BF16 ||
        !norm_weight.is_contiguous() || norm_weight.ne[0] != 128 ||
        (reinterpret_cast<std::uintptr_t>(norm_weight.data) % 16) != 0 ||
        !valid_linear_policy(policy) || column_invariant(policy)) {
        return false;
    }
    for (const auto* shape : kShapes) {
        if (shape->n == weight.n && shape->k == weight.k) {
            return uses_pair(*shape, policy, routes, columns);
        }
    }
    return false;
}

void nvfp4_gated_rmsnorm_dispatch(const Tensor& x, const Tensor& z, const Tensor& norm_weight,
                                  std::int32_t head_dim, bool sigmoid_gate, float eps,
                                  const Weight& weight, Tensor& out, LinearPolicy policy,
                                  WorkspaceArena* workspace, cudaStream_t stream,
                                  LinearRoutes routes) {
    validate_nvfp4_weight(weight, "nvfp4 gated rmsnorm linear");
    if (!nvfp4_gated_rmsnorm_supported(weight, norm_weight, head_dim, policy, routes, x.ne[1]) ||
        x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != weight.k || x.ne[1] <= 0 ||
        z.dtype != DType::BF16 || !z.is_contiguous() || z.ne[0] != weight.k || z.ne[1] != x.ne[1] ||
        out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[0] != weight.n ||
        out.ne[1] != x.ne[1] || !(eps > 0.0F && std::isfinite(eps)) || workspace == nullptr ||
        (reinterpret_cast<std::uintptr_t>(x.data) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(z.data) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data) % 16) != 0) {
        throw std::invalid_argument("nvfp4 gated rmsnorm linear: unsupported shape or alignment");
    }
    auto scope         = workspace->scope();
    const bool narrow  = nvfp4_a4_prefer_narrow_token_tile(weight.n, weight.k, x.ne[1]);
    const Nvfp4ScaleLayout layout =
        narrow ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256;
    const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, 1, true);
    launch_nvfp4_a4_gated_rmsnorm_quantize(x, z, norm_weight, sigmoid_gate, eps, weight, scratch,
                                           layout, stream);
    const auto operands = nvfp4_a4_operands(weight, scratch, x.ne[1], layout);
    if (narrow) {
        launch_nvfp4_a4_tma_linear_narrow(operands, static_cast<__nv_bfloat16*>(out.data), stream);
    } else {
        launch_nvfp4_a4_tma_linear(operands, static_cast<__nv_bfloat16*>(out.data), stream);
    }
}
} // namespace infernix::ops::detail
