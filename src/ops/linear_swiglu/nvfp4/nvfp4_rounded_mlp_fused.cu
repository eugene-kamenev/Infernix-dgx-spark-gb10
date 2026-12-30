// rounded_mlp_fused_nvfp4 (include/infernix/ops/linear_swiglu.h): Muse Glimmer 1.5's fused MLP.
// The gate/up projection's epilogue (MMA at T < 256, TMA from T >= 256) applies the rounded SwiGLU
// and encodes the product directly as the down projection's A4 activation plane (row-major codes,
// row-major or tiled scales to match the down route), so neither BF16 product reaches global memory.
#include "infernix/ops/linear_swiglu.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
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
// Exhaustively verified over all 65,536 BF16 values on sm_121a: __expf(-g) + rcp.approx.f32
// (without .ftz) rounds to the exact same BF16 bits as g / (1 + expf(-g)) while eliminating
// all software fdiv CALL/FCHK sequences from the fused TMA/MMA epilogues.
struct RoundedSwiGluProduct {
    static constexpr bool kReciprocalCodes = true;
    __device__ __forceinline__ static float value(float gate, float up) {
        const auto rounded = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
        const float g      = rounded(gate);
        const float denom  = 1.0f + __expf(-g);
        float rcp;
        asm("rcp.approx.f32 %0, %1;" : "=f"(rcp) : "f"(denom));
        return rounded(__fmul_rn(g, rcp)) * rounded(up);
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
                                      SwiGluTokenMajorMmaRows<Schedule>{},
                                      pdl::Dependency::Programmatic);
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

// Bit-exact fusion of Muse Glimmer's post_residual_next (residual_rms_fused.cu) and
// nvfp4_a4_quantize_kernel (Reciprocal = true, Rht16 = false) for H = 6656. Preserves the exact
// thread i, i+256, ... reduction order and BF16 rounding of post_residual_next, stages the rounded
// BF16 normed row in shared memory (13,312 B), and encodes all 416 K16 groups (13 full warps of 32
// groups) bank-conflict-free via load_nvfp4_warp_coalesced_k16.
template <bool Cut, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(256, 2) void post_residual_next_a4_quantize_kernel(
    const __nv_bfloat16* __restrict__ branch, const __nv_bfloat16* __restrict__ post_gain,
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ next_gain,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales, int tokens,
    float post_eps, float next_eps, float input_scale_divisor, DirectionCut cut) {
    using BF       = __nv_bfloat16;
    using Geometry = Nvfp4Activation6656Geometry;
    constexpr int kThreads       = 256;
    constexpr int kFeaturesPerTh = kHidden / kThreads; // 26
    constexpr int kGroupsPerRow  = kHidden / 16;       // 416 = 13 * 32
    static_assert(kHidden % kThreads == 0 && (kGroupsPerRow % 32) == 0);

    pdl::enter();
    const int tid          = static_cast<int>(threadIdx.x);
    const int total_blocks = static_cast<int>(gridDim.x);
    const int token        = (Layout != Nvfp4ScaleLayout::RowMajor && total_blocks > 256)
                                 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                 : static_cast<int>(blockIdx.x);
    if (token >= tokens) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            for (int group = tid * 4; group < kGroupsPerRow; group += kThreads * 4) {
                store_vec(scales + nvfp4_tiled_scale_offset<Geometry, Layout>(token, group),
                          std::uint32_t{0});
            }
        }
        return;
    }

    const auto base = static_cast<std::size_t>(token) * kHidden;
    __shared__ float post_tree[kThreads], next_tree[kThreads];
    __shared__ alignas(16) BF smem_next[kHidden];
    BF hold[kFeaturesPerTh];
    float post_sq = 0.F;
#pragma unroll
    for (int j = 0; j < kFeaturesPerTh; ++j) {
        const BF b    = branch[base + tid + j * kThreads];
        hold[j]       = b;
        const float v = __bfloat162float(b);
        post_sq += v * v;
    }
    const float post_inv = rmsnorm_generic_inv(post_sq, post_tree, kHidden, post_eps);
    float next_sq        = 0.F;
    float removed        = 0.F;
    if constexpr (Cut) {
        __shared__ float cut_tree[kThreads];
        if (cut.lane_on == nullptr || cut.lane_on[cut.slots[token / cut.width]] != 0) {
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < kFeaturesPerTh; ++j) {
                const int feature = tid + j * kThreads;
                const BF post     = __float2bfloat16_rn(rmsnorm_epilogue<RmsEpilogue::Offset>(
                    __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]),
                    0.F));
                dot += cut.direction[feature] * __bfloat162float(post);
            }
            cut_tree[tid] = dot;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) { cut_tree[tid] += cut_tree[tid + stride]; }
                __syncthreads();
            }
            removed = cut.alpha * cut_tree[0];
        }
    }
#pragma unroll
    for (int j = 0; j < kFeaturesPerTh; ++j) {
        const int feature = tid + j * kThreads;
        const auto idx    = base + feature;
        const BF post     = __float2bfloat16_rn(rmsnorm_epilogue<RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
        float added = __bfloat162float(post);
        if constexpr (Cut) {
            if (removed != 0.F) { added = fmaf(-removed, cut.direction[feature], added); }
        }
        const BF sum  = __float2bfloat16_rn(__bfloat162float(residual[idx]) + added);
        residual[idx] = sum;
        hold[j]       = sum;
        const float v = __bfloat162float(sum);
        next_sq += v * v;
    }
    const float next_inv = rmsnorm_generic_inv(next_sq, next_tree, kHidden, next_eps);
#pragma unroll
    for (int j = 0; j < kFeaturesPerTh; ++j) {
        const int feature  = tid + j * kThreads;
        smem_next[feature] = __float2bfloat16_rn(rmsnorm_epilogue<RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), next_inv, __bfloat162float(next_gain[feature]), 0.F));
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int base_group = (warp + pass * 8) * 32;
        if (base_group >= kGroupsPerRow) { break; }
        uint4 p0{}, p1{};
        load_nvfp4_warp_coalesced_k16(smem_next + base_group * 16, lane, p0, p1);
        const int group = base_group + (lane >> 1) + ((lane & 1) ? 16 : 0);
        const Nvfp4QuantizedK16 quantized =
            quantize_nvfp4_k16_packed<true, false>(p0, p1, input_scale_divisor);
        store_vec(codes + static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8,
                  make_uint2(quantized.codes_lo, quantized.codes_hi));
        std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + group;
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
        }
        store_nvfp4_scale_quad<true>(scales, scale_offset, quantized.scale, tid);
    }
    pdl::trigger_dependents();
}

void run_rounded_mlp_quantized(const Planes& planes, std::int32_t tokens, const Weight& gate_up,
                               const Weight& down, Tensor& out, cudaStream_t stream) {
    if (tokens < 256) {
        using DownGeom          = Nvfp4Geometry<kHidden, kInner>;
        // GB10 (sm_121a): BlockK=512 doubles contiguous LPDDR5X weight bursts (128B -> 256B/row)
        // and halves K-loop barriers (K=6656=13*512, K=19968=39*512); Cache::ca keeps small
        // activation planes hot in L1/L2. Bit-exact against BlockK=256 (same K64 accumulation order).
        using GateUpT16         = Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 2, 2, Cache::cg, Cache::ca>;
        using GateUpT32         = Nvfp4A4MmaSchedule<32, 128, 512, 2, 4, 2, 1, Cache::cg, Cache::ca>;
        using GateUpT64         = Nvfp4A4MmaSchedule<64, 64, 512, 4, 2, 2, 1, Cache::cg, Cache::ca>;
        using DownT16           = Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 2, 3, Cache::cg, Cache::ca>;
        using DownT32           = Nvfp4A4MmaSchedule<32, 32, 512, 2, 2, 2, 3, Cache::cg, Cache::ca>;
        using DownT64           = Nvfp4A4MmaSchedule<64, 32, 512, 2, 2, 2, 2, Cache::cg, Cache::ca>;
        using T128R64           = Nvfp4A4MmaSchedule<128, 64, 256, 4, 2, 2, 1>;
        using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
        using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;
        const Nvfp4A4Operands operands =
            nvfp4_a4_operands(gate_up, planes.input, tokens, Nvfp4ScaleLayout::RowMajor);
        if (tokens <= 128) {
            if (tokens <= 16) {
                launch_gate_up_mma<GateUpT16, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, DownT16>(down, out, planes.product, tokens, stream);
            } else if (tokens <= 32) {
                launch_gate_up_mma<GateUpT32, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, DownT32>(down, out, planes.product, tokens, stream);
            } else if (tokens <= 64) {
                launch_gate_up_mma<GateUpT64, Nvfp4ScaleLayout::RowMajor>(
                    operands, planes.product, down.input_scale_divisor, stream);
                nvfp4_linear_a4_mma<DownGeom, DownT64>(down, out, planes.product, tokens, stream);
            } else {
                launch_gate_up_mma<T128R64, Nvfp4ScaleLayout::RowMajor>(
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
    const Nvfp4A4Operands operands = nvfp4_a4_operands(gate_up, planes.input, tokens, in_layout);
    if (down_layout == Nvfp4ScaleLayout::Tiled128) {
        launch_gate_up<Nvfp4ScaleLayout::Tiled128>(operands, planes.product,
                                                   down.input_scale_divisor, stream);
        if (tokens > 256) {
            launch_nvfp4_a4_tma_linear_narrow(
                nvfp4_a4_operands(down, planes.product, tokens, down_layout),
                static_cast<__nv_bfloat16*>(out.data), stream);
            return;
        }
    } else {
        launch_gate_up<Nvfp4ScaleLayout::Tiled256>(operands, planes.product,
                                                   down.input_scale_divisor, stream);
    }
    launch_nvfp4_a4_tma_linear(nvfp4_a4_operands(down, planes.product, tokens, down_layout),
                               static_cast<__nv_bfloat16*>(out.data), stream);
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

bool rounded_mlp_fused_nvfp4_linked() noexcept { return true; }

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
    const auto in_layout =
        tokens < 256 ? Nvfp4ScaleLayout::RowMajor : Nvfp4ScaleLayout::Tiled256;
    launch_nvfp4_a4_quantize(x, gate_up, planes.input, in_layout, stream, true);
    run_rounded_mlp_quantized(planes, tokens, gate_up, down, out, stream);
}

void rounded_mlp_fused_nvfp4_from_residual(const Tensor& branch, const Tensor& post_gain,
                                           Tensor& residual, const Tensor& next_gain,
                                           float post_eps, float next_eps, const Weight& gate_up,
                                           const Weight& down, Tensor& out, WorkspaceArena& ws,
                                           cudaStream_t stream, const DirectionCut& cut) {
    const std::int32_t tokens = branch.ne[1];
    const auto bf16_2d        = [](const Tensor& t, int rows) {
        return t.data && t.dtype == DType::BF16 && t.ne[0] == kHidden && t.ne[1] == rows &&
               t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() &&
               reinterpret_cast<std::uintptr_t>(t.data) % alignof(__nv_bfloat16) == 0;
    };
    if (!rounded_mlp_fused_nvfp4_eligible(gate_up, down, tokens) || !bf16_2d(branch, tokens) ||
        !bf16_2d(post_gain, 1) || !bf16_2d(residual, tokens) || !bf16_2d(next_gain, 1) ||
        !bf16_2d(out, tokens)) {
        throw std::invalid_argument(
            "rounded_mlp_fused_nvfp4_from_residual: operands outside its profile");
    }
    if (cut.active() && (reinterpret_cast<std::uintptr_t>(cut.direction) % alignof(float) != 0 ||
                         !(cut.alpha > 0.F) || !(cut.alpha <= 4.F) || cut.width < 1 ||
                         (cut.lane_on != nullptr && cut.slots == nullptr))) {
        throw std::invalid_argument("rounded_mlp_fused_nvfp4_from_residual: invalid cut");
    }
    auto scope          = ws.scope();
    const Planes planes = allocate(ws, tokens);
    const auto launch   = [&](auto layout_tag) {
        constexpr Nvfp4ScaleLayout kLayout = decltype(layout_tag)::value;
        const int blocks = kLayout == Nvfp4ScaleLayout::RowMajor
                               ? tokens
                               : nvfp4_a4_padded_tokens(tokens, kLayout);
        const auto kernel = cut.active() ? post_residual_next_a4_quantize_kernel<true, kLayout>
                                         : post_residual_next_a4_quantize_kernel<false, kLayout>;
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream}, kernel,
            static_cast<const __nv_bfloat16*>(branch.data),
            static_cast<const __nv_bfloat16*>(post_gain.data),
            static_cast<__nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(next_gain.data), planes.input.codes,
            planes.input.scales, tokens, post_eps, next_eps, gate_up.input_scale_divisor, cut));
    };
    if (tokens < 256) {
        launch(std::integral_constant<Nvfp4ScaleLayout, Nvfp4ScaleLayout::RowMajor>{});
    } else {
        launch(std::integral_constant<Nvfp4ScaleLayout, Nvfp4ScaleLayout::Tiled256>{});
    }
    run_rounded_mlp_quantized(planes, tokens, gate_up, down, out, stream);
}

} // namespace infernix::ops
