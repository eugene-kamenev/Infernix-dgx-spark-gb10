#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

#include <cstdlib>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
// Qwen4-35B-A3B QSA input + indexer projection [9856, 2048] (A16-only).
using Geometry = Nvfp4Geometry<9856, 2048>;
using Gemv =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;

Nvfp4Launch select_a16(int tokens) {
    if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2, 2>>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 4, 1, 2>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 1, 2>>;
    if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
    if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

template <class Output>
void launch_routes(const Nvfp4A16Operands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    const int tokens = operands.tokens;
    if (tokens == 1) {
        launch_nvfp4_a16_gemv<Nvfp4ScheduleInstance<Gemv, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 16) {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 4, 2, 2>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 24) {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<24, 4, 1, 2>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 32) {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<32, 4, 1, 2>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 48) {
        launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<
            Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 64) {
        launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<
            Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 96) {
        launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<
            Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    if (tokens <= 192) {
        launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<
            Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>, Geometry::kInputRows>>(
            operands, output, epilogue, stream);
        return;
    }
    launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<
        Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, Geometry::kInputRows>>(
        operands, output, epilogue, stream);
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N9856K2048{
    9856,
    2048,
    launch_a16,
    nullptr,
    uses_a4,
    launch_nvfp4_a4_pair_r64,
    52,
    nvfp4_linear_a16_gemv_rht16<Geometry, Gemv>};

void launch_nvfp4_n9856_k2048_split(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                    Tensor& k, Tensor& v, Tensor& iq, Tensor& ik,
                                    cudaStream_t stream, LinearPolicy policy, LinearRoutes routes,
                                    WorkspaceArena* workspace) {
    const LinearBf16SegmentedOutput<4096, 4096, 512, 512, 512, 128> output{
        {static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(gate.data),
         static_cast<__nv_bfloat16*>(k.data), static_cast<__nv_bfloat16*>(v.data),
         static_cast<__nv_bfloat16*>(iq.data), static_cast<__nv_bfloat16*>(ik.data)}};
    if ((allows_a4_residual(policy) || has_route(routes, LinearRoutes::Nvfp4A4Pair)) &&
        x.ne[1] >= 52 && workspace != nullptr) {
        auto scope = workspace->scope();
        static const bool single_term_prefill = [] {
            const char* env = std::getenv("INFERNIX_PREFILL_NVFP4_A4_TERMS");
            return env != nullptr && env[0] == '1' && env[1] == '\0';
        }();
        if (single_term_prefill && x.ne[1] >= 256 &&
            weight.input_scale_divisor > 0.0F && std::isfinite(weight.input_scale_divisor)) {
            const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, 1, true);
            launch_nvfp4_a4_quantize(x, weight, scratch, Nvfp4ScaleLayout::Tiled128, stream);
            const auto operands =
                nvfp4_a4_operands(weight, scratch, x.ne[1], Nvfp4ScaleLayout::Tiled128);
            using TmaSchedSingle128 = Nvfp4ScheduleInstance<
                Nvfp4A4TmaMmaSchedule<128, 4, 1, kNvfp4A4TmaWeightCodeL2_128B, 1, 128>,
                Geometry::kInputRows>;
            launch_nvfp4_a4_tma_mma<TmaSchedSingle128>(operands, output, LinearIdentityEpilogue{},
                                                       stream, Nvfp4IdentityRows{},
                                                       pdl::Dependency::Programmatic);
            return;
        }
        const auto scratch =
            allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, kNvfp4A4ResidualTerms, true);
        launch_nvfp4_a4_quantize(x, weight, scratch, Nvfp4ScaleLayout::Tiled128, stream);
        const auto operands =
            nvfp4_a4_operands(weight, scratch, x.ne[1], Nvfp4ScaleLayout::Tiled128);
        if (x.ne[1] <= 128) {
            using TmaSched64 = Nvfp4ScheduleInstance<
                Nvfp4A4TmaMmaSchedule<128, 3, 1, kNvfp4A4TmaWeightCodeL2_128B,
                                      kNvfp4A4ResidualTerms, 64>,
                Geometry::kInputRows>;
            launch_nvfp4_a4_tma_mma<TmaSched64>(operands, output, LinearIdentityEpilogue{}, stream,
                                                Nvfp4IdentityRows{}, pdl::Dependency::Programmatic);
        } else {
            using TmaSched128 = Nvfp4ScheduleInstance<
                Nvfp4A4TmaMmaSchedule<128, 3, 1, kNvfp4A4TmaWeightCodeL2_128B,
                                      kNvfp4A4ResidualTerms, 128>,
                Geometry::kInputRows>;
            launch_nvfp4_a4_tma_mma<TmaSched128>(operands, output, LinearIdentityEpilogue{}, stream,
                                                 Nvfp4IdentityRows{}, pdl::Dependency::Programmatic);
        }
        return;
    }
    if (weight.layout == QuantLayout::BlockScaleK16M128x4Rht16) {
        if (workspace == nullptr)
            throw std::invalid_argument("nvfp4 RHT-16 A16 split linear requires caller workspace");
        auto scope   = workspace->scope();
        Tensor x_rot = workspace->alloc(DType::BF16, {weight.k, x.ne[1]});
        launch_nvfp4_rht16_bf16(x, static_cast<__nv_bfloat16*>(x_rot.data), stream);
        launch_routes(nvfp4_a16_operands(x_rot, weight), output, stream);
        return;
    }
    launch_routes(nvfp4_a16_operands(x, weight), output, stream);
}
} // namespace infernix::ops::detail
