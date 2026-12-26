#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_kernels.h"
#include "ops/linear/bf16/bf16_template_launch.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr int kGroupWidth = 16;

template <int Hidden, int Taps, class S>
struct GroupedCoefficients : Bf16ScheduleInstance<S, Hidden> {
    static constexpr int kGroups = Hidden / kGroupWidth;
    static constexpr int kPlanes = 2 * Taps;
    // kPlanes adjacent coefficient rows belong to one group. Native P remains [side, tap, group].
    __device__ __forceinline__ static int weight_row(int row) {
        return (row % kPlanes) * kGroups + row / kPlanes;
    }
};

template <int Hidden, int Taps>
struct InputConvolution {
    enum { kSlicedTile = true };
    static constexpr int kGroups = Hidden / kGroupWidth;
    static constexpr int kPlanes = 2 * Taps;

    template <class S>
    __device__ __forceinline__ void finish_sliced_tile(DynamicConvFusedOutputs out,
                                                       const float* coefficients, int row0,
                                                       int token0, int, int tokens) const {
        constexpr int groups_per_tile = S::kBlockRows / kPlanes;
        constexpr int pairs_per_tile  = groups_per_tile * (kGroupWidth / 2);
        const int columns             = min(S::kBlockTokens, tokens - token0);
        for (int item = threadIdx.x; item < columns * pairs_per_tile; item += S::kThreads) {
            const int column       = item / pairs_per_tile;
            const int token        = token0 + column;
            const int pos_in_block = token % out.width;
            const int local        = item - column * pairs_per_tile;
            const int g            = local / (kGroupWidth / 2);
            const int h            = row0 / kPlanes * kGroupWidth + local * 2;
            const auto offset      = static_cast<std::int64_t>(token) * Hidden + h;
            const auto c           = column * S::kBlockRows + kPlanes * g;
            const float d0         = coefficients[c];
            const float2 base0 =
                __bfloat1622float2(load_vec<__nv_bfloat162>(out.base + h));
            const float2 norm0 =
                __bfloat1622float2(load_vec<__nv_bfloat162>(out.normalized + offset));
            float2 value{(base0.x + d0) * norm0.x, (base0.y + d0) * norm0.y};
#pragma unroll
            for (int tap = 1; tap < Taps; ++tap) {
                if (pos_in_block >= tap) {
                    const float dt = coefficients[c + tap];
                    const float2 baset = __bfloat1622float2(
                        load_vec<__nv_bfloat162>(out.base + tap * Hidden + h));
                    const float2 normt = __bfloat1622float2(
                        load_vec<__nv_bfloat162>(out.normalized + offset - tap * Hidden));
                    value.x = fmaf(baset.x + dt, normt.x, value.x);
                    value.y = fmaf(baset.y + dt, normt.y, value.y);
                }
            }
            store_vec(out.prepared + offset, __floats2bfloat162_rn(value.x, value.y));
        }
        for (int item = threadIdx.x; item < columns * groups_per_tile * Taps; item += S::kThreads) {
            const int group  = item % groups_per_tile;
            const int tap    = (item / groups_per_tile) % Taps;
            const int column = item / (groups_per_tile * Taps);
            const int token  = token0 + column;
            const auto offset =
                (static_cast<std::int64_t>(token) * Taps + tap) * kGroups + row0 / kPlanes + group;
            out.finish[offset] = __float2bfloat16_rn(
                coefficients[column * S::kBlockRows + group * kPlanes + Taps + tap]);
        }
    }
};

template <int Hidden, int Taps, int Columns, int Warps, int WarpK>
void run_sliced(const Tensor& normalized, const Tensor& base, const Weight& projection,
                Tensor& prepared, Tensor& finish, cudaStream_t stream) {
    using S = GroupedCoefficients<
        Hidden, Taps,
        Bf16A16SlicedKMmaSchedule<16, Columns, Warps, WarpK, 2, Cache::cg, Cache::cg, 1, 7>>;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(normalized.data),
                            static_cast<const __nv_bfloat16*>(projection.qdata),
                            (Hidden / kGroupWidth) * 2 * Taps, Hidden,
                            normalized.ne[1] * normalized.ne[2]};
    const DynamicConvFusedOutputs out{static_cast<const __nv_bfloat16*>(normalized.data),
                                      static_cast<const __nv_bfloat16*>(base.data),
                                      static_cast<__nv_bfloat16*>(prepared.data),
                                      static_cast<__nv_bfloat16*>(finish.data), normalized.ne[1]};
    launch_bf16_a16_sliced_k_mma<S>(p, out, InputConvolution<Hidden, Taps>{}, stream,
                                    pdl::Dependency::Programmatic);
}

template <int Hidden, int Taps>
void launch_hidden_sliced(const Tensor& normalized, const Tensor& base, const Weight& projection,
                          Tensor& prepared, Tensor& finish, cudaStream_t stream) {
    const int columns  = normalized.ne[1] * normalized.ne[2];
    constexpr int Wide = Hidden % 512 == 0 ? 16 : 8;
    if (columns <= 8)
        return run_sliced<Hidden, Taps, 8, Wide, 32>(normalized, base, projection, prepared, finish,
                                                     stream);
    if (columns <= 16)
        return run_sliced<Hidden, Taps, 16, Wide, 32>(normalized, base, projection, prepared,
                                                      finish, stream);
    if (columns <= 32)
        return run_sliced<Hidden, Taps, 32, Wide, 32>(normalized, base, projection, prepared,
                                                      finish, stream);
    if (columns <= 64)
        return run_sliced<Hidden, Taps, 64, 8, 32>(normalized, base, projection, prepared, finish,
                                                   stream);
    throw std::logic_error("dynamic grouped conv prepare: sliced route requires columns <= 64");
}

} // namespace

void bf16_dynamic_grouped_conv_prepare_fused_sliced_launch(const Tensor& normalized,
                                                           const Tensor& base,
                                                           const Weight& projection,
                                                           Tensor& prepared, Tensor& finish,
                                                           cudaStream_t stream) {
    if (base.ne[1] == 4) {
        if (normalized.ne[0] == 3072) {
            return launch_hidden_sliced<3072, 4>(normalized, base, projection, prepared, finish,
                                                 stream);
        }
        throw std::logic_error("dynamic grouped conv prepare: unregistered 4-tap hidden width");
    }
    switch (normalized.ne[0]) {
    case 5120:
        return launch_hidden_sliced<5120, 2>(normalized, base, projection, prepared, finish, stream);
    case 2560:
        return launch_hidden_sliced<2560, 2>(normalized, base, projection, prepared, finish, stream);
    case 3072:
        return launch_hidden_sliced<3072, 2>(normalized, base, projection, prepared, finish, stream);
    case 2304:
        return launch_hidden_sliced<2304, 2>(normalized, base, projection, prepared, finish, stream);
    case 2048:
        return launch_hidden_sliced<2048, 2>(normalized, base, projection, prepared, finish, stream);
    case 6656:
        return launch_hidden_sliced<6656, 2>(normalized, base, projection, prepared, finish, stream);
    }
    throw std::logic_error("dynamic grouped conv prepare: unregistered hidden width");
}

namespace {

template <int Hidden, int Taps>
__global__ void __launch_bounds__(256)
    apply_conv_prepare_kernel(const __nv_bfloat16* __restrict__ normalized,
                              const __nv_bfloat16* __restrict__ base,
                              const __nv_bfloat16* __restrict__ coeffs,
                              __nv_bfloat16* __restrict__ prepared,
                              __nv_bfloat16* __restrict__ finish, int width) {
    constexpr int kGroups    = Hidden / kGroupWidth;
    constexpr int kCoeffRows = 2 * Taps * kGroups;
    const int col            = static_cast<int>(blockIdx.y);
    const int pos_in_block   = col % width;
    const int vec_idx        = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int h              = vec_idx * 8;
    if (h < Hidden) {
        const int g        = h / kGroupWidth;
        const auto col_off = static_cast<std::int64_t>(col) * Hidden + h;
        const auto c_base  = static_cast<std::int64_t>(col) * kCoeffRows;
        const float d0     = __bfloat162float(coeffs[c_base + g]);
        const uint4 b0_u4  = *reinterpret_cast<const uint4*>(base + h);
        const uint4 n0_u4  = *reinterpret_cast<const uint4*>(normalized + col_off);
        const auto* b0     = reinterpret_cast<const __nv_bfloat162*>(&b0_u4);
        const auto* n0     = reinterpret_cast<const __nv_bfloat162*>(&n0_u4);
        float2 value[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 bf = __bfloat1622float2(b0[i]);
            const float2 nf = __bfloat1622float2(n0[i]);
            value[i]        = {(bf.x + d0) * nf.x, (bf.y + d0) * nf.y};
        }
#pragma unroll
        for (int tap = 1; tap < Taps; ++tap) {
            if (pos_in_block >= tap) {
                const float dt    = __bfloat162float(coeffs[c_base + tap * kGroups + g]);
                const uint4 bt_u4 = *reinterpret_cast<const uint4*>(base + tap * Hidden + h);
                const uint4 nt_u4 =
                    *reinterpret_cast<const uint4*>(normalized + col_off - tap * Hidden);
                const auto* bt = reinterpret_cast<const __nv_bfloat162*>(&bt_u4);
                const auto* nt = reinterpret_cast<const __nv_bfloat162*>(&nt_u4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 bf = __bfloat1622float2(bt[i]);
                    const float2 nf = __bfloat1622float2(nt[i]);
                    value[i].x      = fmaf(bf.x + dt, nf.x, value[i].x);
                    value[i].y      = fmaf(bf.y + dt, nf.y, value[i].y);
                }
            }
        }
        uint4 out_u4;
        auto* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) { out_b2[i] = __floats2bfloat162_rn(value[i].x, value[i].y); }
        *reinterpret_cast<uint4*>(prepared + col_off) = out_u4;
        if ((h & (kGroupWidth - 1)) == 0) {
#pragma unroll
            for (int tap = 0; tap < Taps; ++tap) {
                finish[(static_cast<std::int64_t>(col) * Taps + tap) * kGroups + g] =
                    coeffs[c_base + (Taps + tap) * kGroups + g];
            }
        }
    }
}

} // namespace

void bf16_dynamic_grouped_conv_prepare_apply_launch(const Tensor& normalized, const Tensor& base,
                                                    const Tensor& coeffs, Tensor& prepared,
                                                    Tensor& finish, std::int32_t taps,
                                                    cudaStream_t stream) {
    const int hidden = normalized.ne[0];
    const int width  = normalized.ne[1];
    const int cols   = width * normalized.ne[2];
    const dim3 grid((hidden / 8 + 255) / 256, cols);
    if (hidden == 3072 && taps == 4) {
        apply_conv_prepare_kernel<3072, 4><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data),
            static_cast<const __nv_bfloat16*>(base.data),
            static_cast<const __nv_bfloat16*>(coeffs.data),
            static_cast<__nv_bfloat16*>(prepared.data), static_cast<__nv_bfloat16*>(finish.data),
            width);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    throw std::logic_error("dynamic grouped conv prepare apply: unregistered (H, taps)");
}

} // namespace infernix::ops::detail
