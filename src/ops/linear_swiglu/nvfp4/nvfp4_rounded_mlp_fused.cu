// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h): Muse Glimmer 1.5's fused MLP.
// The gate/up projection's epilogue (MMA at T < 256, TMA from T >= 256) applies the rounded SwiGLU
// and encodes the product directly as the down projection's A4 activation plane (row-major codes,
// row-major or tiled scales to match the down route), so neither BF16 product reaches global memory.
#include "infernix/ops/linear_swiglu.h"

#include "core/arena.h"
#include "ops/linear/nvfp4/nvfp4_a4_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_geometry.h"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear_swiglu/token_major_mma_epilogue.cuh"

#include <stdexcept>

namespace infernix::ops {
namespace {

using namespace detail;

constexpr std::int32_t kHidden = 6656, kInner = 19968;

// The model's own steps: BF16 gate and up values, silu(gate) rounded to BF16, then the
// product, which the caller rounds to BF16. Codes use the reciprocal quotient so a column's
// bits do not depend on the call width.
struct RoundedSwiGluProduct {
    static constexpr bool kReciprocalCodes = true;
    __device__ __forceinline__ static float value(float gate, float up) {
        const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
        return rounded(silu(rounded(gate))) * rounded(up);
    }
};

template <class Schedule, Nvfp4ScaleLayout DownLayout>
void launch_gate_up_mma(const Nvfp4A4Operands& operands, const Nvfp4A4Workspace& product,
                        float divisor, cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<Schedule, kHidden>;
    SwiGluA4PlanesEpilogue<1, DownLayout, RoundedSwiGluProduct> epilogue{};
    epilogue.codes               = product.codes;
    epilogue.scales              = product.scales;
    epilogue.code_plane          = product.code_plane;
    epilogue.scale_plane         = product.scale_plane;
    epilogue.input_scale_divisor = divisor;
    epilogue.down_input_rows     = kInner;
    launch_nvfp4_a4_mma<S>(operands, LinearBf16Output{nullptr, kInner}, epilogue, stream,
                           SwiGluTokenMajorMmaRows<S>{}, pdl::Dependency::Programmatic);
}

template <Nvfp4ScaleLayout Layout>
void launch_gate_up(const Nvfp4A4Operands& operands, const Nvfp4A4Workspace& product, float divisor,
                    cudaStream_t stream) {
    using Schedule = Nvfp4ScheduleInstance<
        Nvfp4A4TmaMmaSchedule<256, 3, 1, kNvfp4A4TmaWeightCodeL2_128B>, kHidden>;
    SwiGluA4PlanesEpilogue<1, Layout, RoundedSwiGluProduct> epilogue{};
    epilogue.codes               = product.codes;
    epilogue.scales              = product.scales;
    epilogue.code_plane          = product.code_plane;
    epilogue.scale_plane         = product.scale_plane;
    epilogue.input_scale_divisor = divisor;
    epilogue.down_input_rows     = kInner;
    launch_nvfp4_a4_tma_mma<Schedule>(operands, LinearBf16Output{nullptr, kInner}, epilogue, stream,
                                      SwiGluTokenMajorMmaRows<Schedule>{});
}

struct Planes {
    Nvfp4A4Workspace input, product;
};
template <class Arena>
Planes allocate(Arena& arena, std::int32_t tokens) {
    return {allocate_nvfp4_a4_workspace(arena, tokens, kHidden),
            allocate_nvfp4_a4_workspace(arena, tokens, kInner)};
}

bool calibrated(const Weight& w, std::int32_t n, std::int32_t k) {
    return w.qtype == QType::NVFP4 && w.n == n && w.k == k && w.input_scale > 0.F;
}

} // namespace

bool rounded_mlp_fused_nvfp4_eligible(const Weight& gate_up, const Weight& down,
                                      std::int32_t tokens) {
    return tokens >= kRoundedMlpFusedMinTokens && calibrated(gate_up, 2 * kInner, kHidden) &&
           calibrated(down, kHidden, kInner);
}

std::size_t rounded_mlp_fused_nvfp4_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens < kRoundedMlpFusedMinTokens) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate(layout, max_tokens);
    return layout.peak_bytes(1);
}

void rounded_mlp_fused_nvfp4(const Tensor& x, const Weight& gate_up, const Weight& down, Tensor& out,
                             WorkspaceArena& ws, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (!rounded_mlp_fused_nvfp4_eligible(gate_up, down, tokens) || x.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || x.ne[0] != kHidden || out.ne[0] != kHidden ||
        out.ne[1] != tokens || !x.data || !out.data) {
        throw std::invalid_argument("rounded_mlp_fused_nvfp4: operands outside its profile");
    }
    auto scope          = ws.scope();
    const Planes planes = allocate(ws, tokens);
    if (tokens < 256) {
        using DownGeom         = Nvfp4Geometry<kHidden, kInner>;
        using T16R64           = Nvfp4A4MmaSchedule<16, 64, 256, 1, 4, 2, 2>;
        using T32R64           = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
        using T32R128          = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
        using T64R128          = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
        using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
        using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;
        launch_nvfp4_a4_quantize(x, gate_up, planes.input, Nvfp4ScaleLayout::RowMajor, stream, true);
        const Nvfp4A4Operands operands =
            nvfp4_a4_operands(gate_up, planes.input, tokens, Nvfp4ScaleLayout::RowMajor);
        if (tokens <= 128) {
            if (tokens <= 16) {
                launch_gate_up_mma<T16R64, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, T16R64>(down, out, planes.product, tokens, stream);
            } else if (tokens <= 32) {
                launch_gate_up_mma<T32R128, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, T32R64>(down, out, planes.product, tokens, stream);
            } else if (tokens <= 64) {
                launch_gate_up_mma<T64R128, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, T128R128Resident>(down, out, planes.product, tokens,
                                                                stream);
            } else {
                launch_gate_up_mma<T128R128Pipelined, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, T128R128Resident>(down, out, planes.product, tokens,
                                                                stream);
            }
            return;
        }
        launch_gate_up_mma<T128R128Pipelined, Nvfp4ScaleLayout::Tiled128>(
            operands, planes.product, down.input_scale_divisor, stream);
        launch_nvfp4_a4_tma_linear(
            nvfp4_a4_operands(down, planes.product, tokens, Nvfp4ScaleLayout::Tiled128),
            static_cast<__nv_bfloat16*>(out.data), stream);
        return;
    }
    const auto in_layout   = Nvfp4ScaleLayout::Tiled256;
    const auto down_layout = nvfp4_n6656_k19968_tma_layout(tokens);
    launch_nvfp4_a4_quantize(x, gate_up, planes.input, in_layout, stream, true);
    const Nvfp4A4Operands operands = nvfp4_a4_operands(gate_up, planes.input, tokens, in_layout);
    if (down_layout == Nvfp4ScaleLayout::Tiled128) {
        launch_gate_up<Nvfp4ScaleLayout::Tiled128>(operands, planes.product,
                                                   down.input_scale_divisor, stream);
    } else {
        launch_gate_up<Nvfp4ScaleLayout::Tiled256>(operands, planes.product,
                                                   down.input_scale_divisor, stream);
    }
    launch_nvfp4_a4_tma_linear(nvfp4_a4_operands(down, planes.product, tokens, down_layout),
                               static_cast<__nv_bfloat16*>(out.data), stream);
}

} // namespace infernix::ops
