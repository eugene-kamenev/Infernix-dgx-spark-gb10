#pragma once

// Zero-repack multi-projection NVFP4 A16 kernels for shared-input K=3072 decode/verify projections
// (NemoChonk DSA [wq, wk, wv] and GDP [wq, wk, wv, wo_gate]). Every sub-weight has N_m % 256 == 0,
// so every CTA belongs 100% to a single sub-weight and executes the exact same inner math as the
// single-projection GEMV / SIMT / sliced-K MMA kernels.

#include "ops/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_simt.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"

#include <cstdint>

namespace infernix::ops::detail {

struct Nvfp4MultiDesc {
    static constexpr int kMaxParts = 4;
    const std::uint8_t* codes[kMaxParts]{};
    const std::uint8_t* scales[kMaxParts]{};
    __nv_bfloat16* out[kMaxParts]{};
    float alpha[kMaxParts]{};
    int rows[kMaxParts]{};
    int cta_end[kMaxParts]{};
    int parts = 0;
};

__device__ __forceinline__ int nvfp4_multi_locate(const Nvfp4MultiDesc& desc, int block,
                                                  int& local_block) {
    int prev = 0;
#pragma unroll
    for (int m = 0; m < Nvfp4MultiDesc::kMaxParts; ++m) {
        if (m < desc.parts && block < desc.cta_end[m]) {
            local_block = block - prev;
            return m;
        }
        prev = desc.cta_end[m];
    }
    local_block = 0;
    return 0;
}

template <class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_gemv_multi_kernel(const __nv_bfloat16* x, Nvfp4MultiDesc desc) {
    using Geometry = Nvfp4Geometry<128, Schedule::kStaticK>;
    static_assert(Schedule::kBlockRows % 4 == 0 && 128 % Schedule::kBlockRows == 0);
    int local_block = 0;
    const int m     = nvfp4_multi_locate(desc, static_cast<int>(blockIdx.x), local_block);
    const std::uint8_t* __restrict__ codes  = desc.codes[m];
    const std::uint8_t* __restrict__ scales = desc.scales[m];
    const float alpha                       = desc.alpha[m];
    const int rows                          = desc.rows[m];
    LinearBf16Output output{desc.out[m], rows};
    LinearIdentityEpilogue epilogue{};
    Nvfp4IdentityRows policy{};

    __shared__ Nvfp4A16GemvSharedStorage<Geometry, Schedule> shared;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int local0 = warp * Schedule::kRowsPerWarp;
    nvfp4_stage_a16_scales<Geometry, Schedule>(scales, shared, local_block, rows, policy);
    pdl::enter_streaming();
    const auto* __restrict__ x_r = pdl::after_wait_restrict(x);
    int parent[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
        parent[r] = nvfp4_a16_parent_row<Schedule>(local_block, local0 + r, rows, policy);
    }
    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule, false>(x_r, codes, scales, shared, alpha, parent, local0,
                                                  lane, accumulators);
    pdl::trigger_dependents();
    float totals[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
        float sum = 0;
#pragma unroll
        for (int c = 0; c < Schedule::kAccumulatorChains; ++c) sum += accumulators[r][c];
        totals[r] = warp_reduce_sum(sum);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            const float value[1]{totals[r]};
            linear_finish_row(output, epilogue, parent[r], 0, value, 1, nullptr);
        }
    }
}

template <class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_simt_multi_kernel(const __nv_bfloat16* x, Nvfp4MultiDesc desc, int tokens) {
    using Geometry             = Nvfp4Geometry<128, Schedule::kStaticK>;
    constexpr int ActiveTokens = Schedule::kTokenCapacity;
    static_assert(ActiveTokens >= 1 && Schedule::kBlockTokens == ActiveTokens);
    static_assert(Schedule::kBlockRows % 4 == 0 && 128 % Schedule::kBlockRows == 0);
    int local_block = 0;
    const int m     = nvfp4_multi_locate(desc, static_cast<int>(blockIdx.x), local_block);
    const std::uint8_t* __restrict__ codes  = desc.codes[m];
    const std::uint8_t* __restrict__ scales = desc.scales[m];
    const float alpha                       = desc.alpha[m];
    const int rows                          = desc.rows[m];
    LinearBf16Output output{desc.out[m], rows};
    LinearIdentityEpilogue epilogue{};
    Nvfp4IdentityRows policy{};

    __shared__ Nvfp4A16SimtSharedStorage<Geometry, ActiveTokens, Schedule> shared;
    nvfp4_stage_a16_scales<Geometry, Schedule>(scales, shared.gemv, local_block, rows, policy);
    pdl::enter_streaming();
    const auto* __restrict__ x_r = pdl::after_wait_restrict(x);
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int rg     = warp / Schedule::kWarpsPerRow;
    const int wr     = warp % Schedule::kWarpsPerRow;
    const int local0 = rg * Schedule::kRowsPerWarp;
    int parent[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
        parent[r] = nvfp4_a16_parent_row<Schedule>(local_block, local0 + r, rows, policy);
    }
    float acc[Schedule::kRowsPerWarp][Schedule::kBlockTokens][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_simt_rows<Geometry, ActiveTokens, Schedule>(
        x_r, codes, scales, shared, alpha, parent, local0, 0, wr, lane, acc, tokens);
    pdl::trigger_dependents();
    float totals[Schedule::kRowsPerWarp][Schedule::kBlockTokens];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Schedule::kBlockTokens; ++t) {
            float sum = 0;
#pragma unroll
            for (int c = 0; c < Schedule::kAccumulatorChains; ++c) sum += acc[r][t][c];
            sum = warp_reduce_sum(sum);
            if constexpr (Schedule::kWarpsPerRow == 1)
                totals[r][t] = sum;
            else if (lane == 0)
                shared.partials[rg][r][t][wr] = sum;
        }
    }
    if constexpr (Schedule::kWarpsPerRow > 1) {
        __syncthreads();
        if (wr == 0) {
#pragma unroll
            for (int r = 0; r < Schedule::kRowsPerWarp; ++r)
#pragma unroll
                for (int t = 0; t < Schedule::kBlockTokens; ++t) {
                    const float sum =
                        lane < Schedule::kWarpsPerRow ? shared.partials[rg][r][t][lane] : 0.0f;
                    totals[r][t] = warp_reduce_sum(sum);
                }
        }
    }
    if (wr == 0 && lane == 0) {
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            linear_finish_row(output, epilogue, parent[r], 0, totals[r],
                              min(Schedule::kBlockTokens, tokens));
        }
    }
}

template <class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_sliced_k_multi_kernel(const __nv_bfloat16* x, Nvfp4MultiDesc desc, int k, int tokens) {
    int local_block = 0;
    const int m     = nvfp4_multi_locate(desc, static_cast<int>(blockIdx.x), local_block);
    Nvfp4A16Operands operands{x, desc.codes[m], desc.scales[m], desc.rows[m], k, tokens,
                              desc.alpha[m]};
    nvfp4_a16_sliced_k_mma_body<Schedule, LinearBf16Output, LinearIdentityEpilogue,
                                Nvfp4IdentityRows>(
        operands, LinearBf16Output{desc.out[m], desc.rows[m]}, LinearIdentityEpilogue{},
        Nvfp4IdentityRows{}, local_block, 0);
}

} // namespace infernix::ops::detail
