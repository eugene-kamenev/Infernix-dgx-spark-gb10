#include "core/device.h"
#include "core/layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_epilogue.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kGateUpRows   = 1024;
constexpr std::int32_t kIntermediate = 512;
constexpr std::int32_t kInputRows    = 2048;

template <bool Rht16>
void launch_decode_shared(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>,
        kInputRows>;
    launch_nvfp4_a16_gemv<S, LinearBf16Output, Nvfp4SwiGluEpilogue, Nvfp4SwiGluRows<1>, Rht16>(
        nvfp4_a16_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), kIntermediate},
        Nvfp4SwiGluEpilogue{}, stream, Nvfp4SwiGluRows<1>{});
}

void launch_sliced_shared(const Tensor& x, const Weight& w, Tensor& y, bool invariant,
                          cudaStream_t stream) {
    const auto operands = nvfp4_a16_operands(x, w);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(y.data), kIntermediate};
    if (x.ne[1] <= 16) {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 8, 2>, kInputRows>>(
            operands, output, Nvfp4SwiGluEpilogue{}, stream, Nvfp4SwiGluRows<8>{});
    } else if (invariant) {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<32, 8, 2>, kInputRows>>(
            operands, output, Nvfp4SwiGluEpilogue{}, stream, Nvfp4SwiGluRows<8>{});
    } else {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Nvfp4SlicedInstance<32, 4, 2>, kInputRows>>(
            operands, output, Nvfp4SwiGluEpilogue{}, stream, Nvfp4SwiGluRows<8>{});
    }
}

} // namespace

void nvfp4_linear_swiglu_shared_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                       LinearPolicy policy, WorkspaceArena& workspace,
                                       cudaStream_t stream) {
    if (weight.n != kGateUpRows || weight.k != kInputRows || out.ne[0] != kIntermediate ||
        x.ne[1] <= 0 || x.ne[1] > 32) {
        throw std::invalid_argument("nvfp4 linear_swiglu [1024, 2048]: unsupported shape or T");
    }
    const bool invariant = column_invariant(policy);
    const bool rht16     = weight.layout == QuantLayout::BlockScaleK16M128x4Rht16;
    if (!invariant && x.ne[1] == 1) {
        if (rht16) {
            launch_decode_shared<true>(x, weight, out, stream);
        } else {
            launch_decode_shared<false>(x, weight, out, stream);
        }
        return;
    }
    if (rht16) {
        auto scope   = workspace.scope();
        Tensor x_rot = workspace.alloc(DType::BF16, {kInputRows, x.ne[1]});
        launch_nvfp4_rht16_bf16(x, static_cast<__nv_bfloat16*>(x_rot.data), stream);
        launch_sliced_shared(x_rot, weight, out, invariant, stream);
        return;
    }
    launch_sliced_shared(x, weight, out, invariant, stream);
}

} // namespace infernix::ops::detail
