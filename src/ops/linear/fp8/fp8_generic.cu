// Generic row-scaled FP8 linear fallback:
// - Aligned prefill (N % 128 == 0, K % 128 == 0, T >= 17, BF16 output, BF16 scales):
//   Blackwell TMA+MMA Tensor Core kernels (A8 E4M3xE4M3 when AllowA8, A16 BF16 otherwise).
// - Skinny decode / verify (T <= 8): streaming ld.global.cg GEMV with 4 accumulator chains.
// - Unaligned / small / FP32-output prefill: tiled A16 fallback.

#include "ops/linear/fp8/fp8_generic.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail {
namespace {

using GenTma32x64  = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using GenTma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using GenMidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, kGb10SplitWaveCtas, 4, 8>;
using GenBulkG8 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1, Fp8MmaRaster::Grouped, 8>,
                           kGb10SplitWaveCtas, 4, 8>;

bool eligible_for_tma(QType qtype, std::int32_t n, std::int32_t k, std::int32_t t,
                      DType out_dtype) noexcept {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 && out_dtype == DType::BF16 && t >= 17 &&
           n >= 128 && (n % 128 == 0) && k >= 128 && (k % 128 == 0);
}

std::size_t generic_partial_bytes(std::int32_t max_tokens) noexcept {
    return max_tokens > 192 ? std::max(GenMidBulk::kPartialBytes, GenBulkG8::kPartialBytes) : 0;
}

// Dynamic-K per-token E4M3 activation quantization (any K % 128 == 0).
__global__ __launch_bounds__(256, 2) void fp8_a8_quantize_dynamic_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    __shared__ float warp_maxima[kWarps];
    __shared__ float token_scale;

    pdl::enter();
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int octets  = k >> 3; // 8 BF16 values = 16 bytes per iteration
    const auto* in_v  = reinterpret_cast<const uint4*>(input + static_cast<std::int64_t>(token) * k);
    auto* out_v       = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);

    float maximum = 0.0F;
    for (int idx = tid; idx < octets; idx += kThreads) {
        const uint4 words = __ldg(in_v + idx);
        const std::uint32_t pairs[4]{words.x, words.y, words.z, words.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = bf16x2_bits_to_float2(pairs[p]);
            maximum        = fmaxf(maximum, fabsf(v.x));
            maximum        = fmaxf(maximum, fabsf(v.y));
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < kWarps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int idx = tid; idx < octets; idx += kThreads) {
        const uint4 words = __ldg(in_v + idx);
        const std::uint32_t pairs[4]{words.x, words.y, words.z, words.w};
        std::uint16_t out[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = bf16x2_bits_to_float2(pairs[p]);
            out[p]         = __nv_cvt_float2_to_fp8x2(
                make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
        }
        out_v[idx] =
            make_uint2(static_cast<std::uint32_t>(out[0]) | (static_cast<std::uint32_t>(out[1]) << 16),
                       static_cast<std::uint32_t>(out[2]) | (static_cast<std::uint32_t>(out[3]) << 16));
    }
    if (tid == 0) { scales[token] = scale; }
}

template <class Schedule>
void launch_generic_a8_tma(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
                           cudaStream_t stream) {
    launch_fp8_a8_tma_mma<Schedule>(
        fp8_a8_operands(w, scratch, x.ne[1]),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, LinearIdentityEpilogue{},
        stream, scratch.partials);
}

template <class Schedule>
void launch_generic_a16_tma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_fp8_a16_tma_mma<Schedule>(
        fp8_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}

template <class ScaleT>
__device__ __forceinline__ float read_scale(const ScaleT* scales, std::int32_t row) {
    if constexpr (std::is_same_v<ScaleT, __nv_bfloat16>) {
        return __bfloat162float(__ldg(scales + row));
    } else {
        return __ldg(scales + row);
    }
}

__device__ __forceinline__ void decode_fp8x4(std::uint32_t word, float2& lo, float2& hi) {
    __nv_fp8x2_e4m3 p0, p1;
    p0.__x = static_cast<std::uint16_t>(word & 0xFFFFU);
    p1.__x = static_cast<std::uint16_t>(word >> 16);
    lo     = static_cast<float2>(p0);
    hi     = static_cast<float2>(p1);
}

__device__ __forceinline__ uint4 load_cg_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

// High-bandwidth skinny GEMV (T <= 8): streams 16 E4M3 codes/lane per step via ld.global.cg,
// reuses loaded weights across all `Tokens` columns, and keeps 4 independent accumulator chains.
template <int Tokens, int Warps, int RowsPerWarp, class ScaleT, class OutT>
__global__ void __launch_bounds__(Warps * 32)
    fp8_generic_gemv_kernel(const __nv_bfloat16* x, const std::uint8_t* __restrict__ codes,
                            const ScaleT* __restrict__ scales, OutT* __restrict__ out,
                            std::int32_t N, std::int32_t K) {
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t chunks = K >> 4;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    float s0[RowsPerWarp][Tokens] = {};
    float s1[RowsPerWarp][Tokens] = {};
    float s2[RowsPerWarp][Tokens] = {};
    float s3[RowsPerWarp][Tokens] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row) * K);
    }

    pdl::enter_streaming();
    for (std::int32_t chunk = lane; chunk < chunks; chunk += 32) {
        uint4 w[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) { w[r] = load_cg_u4(rows[r] + chunk); }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
            const uint4 x_lo   = __ldg(x_row + chunk * 2 + 0);
            const uint4 x_hi   = __ldg(x_row + chunk * 2 + 1);
            const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
            const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
            const float2 b0 = __bfloat1622float2(xv_lo[0]);
            const float2 b1 = __bfloat1622float2(xv_lo[1]);
            const float2 b2 = __bfloat1622float2(xv_lo[2]);
            const float2 b3 = __bfloat1622float2(xv_lo[3]);
            const float2 b4 = __bfloat1622float2(xv_hi[0]);
            const float2 b5 = __bfloat1622float2(xv_hi[1]);
            const float2 b6 = __bfloat1622float2(xv_hi[2]);
            const float2 b7 = __bfloat1622float2(xv_hi[3]);
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[r]);
                float2 a0, a1, a2, a3, a4, a5, a6, a7;
                decode_fp8x4(wv[0], a0, a1);
                decode_fp8x4(wv[1], a2, a3);
                decode_fp8x4(wv[2], a4, a5);
                decode_fp8x4(wv[3], a6, a7);
                s0[r][t] = fmaf(a0.x, b0.x, fmaf(a4.x, b4.x, s0[r][t]));
                s1[r][t] = fmaf(a0.y, b0.y, fmaf(a4.y, b4.y, s1[r][t]));
                s2[r][t] = fmaf(a1.x, b1.x, fmaf(a5.x, b5.x, s2[r][t]));
                s3[r][t] = fmaf(a1.y, b1.y, fmaf(a5.y, b5.y, s3[r][t]));
                s0[r][t] = fmaf(a2.x, b2.x, fmaf(a6.x, b6.x, s0[r][t]));
                s1[r][t] = fmaf(a2.y, b2.y, fmaf(a6.y, b6.y, s1[r][t]));
                s2[r][t] = fmaf(a3.x, b3.x, fmaf(a7.x, b7.x, s2[r][t]));
                s3[r][t] = fmaf(a3.y, b3.y, fmaf(a7.y, b7.y, s3[r][t]));
            }
        }
    }
    pdl::trigger_dependents();

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = first + r;
        const float s          = row < N ? read_scale(scales, row) : 0.0F;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float v = (s0[r][t] + s1[r][t]) + (s2[r][t] + s3[r][t]);
            v       = warp_reduce_sum(v);
            if (lane == 0 && row < N) {
                const float val = v * s;
                if constexpr (std::is_same_v<OutT, float>) {
                    out[static_cast<std::int64_t>(t) * N + row] = val;
                } else {
                    out[static_cast<std::int64_t>(t) * N + row] = __float2bfloat16_rn(val);
                }
            }
        }
    }
}

// Tiled A16 fallback for unaligned, small, T=9..16, or FP32-output prefill shapes.
template <int Warps, int RowsPerWarp, class ScaleT, class OutT>
__global__ void __launch_bounds__(Warps * 32)
    fp8_generic_tiled_kernel(const __nv_bfloat16* x, const std::uint8_t* __restrict__ codes,
                             const ScaleT* __restrict__ scales, OutT* __restrict__ out,
                             std::int32_t N, std::int32_t K, std::int32_t T) {
    constexpr int kTileT      = 8;
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t chunks = K >> 4;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    const std::int32_t t0     = static_cast<std::int32_t>(blockIdx.y) * kTileT;
    float sums[RowsPerWarp][kTileT] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row) * K);
    }

    for (std::int32_t chunk = lane; chunk < chunks; chunk += 32) {
        uint4 w[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) { w[r] = load_cg_u4(rows[r] + chunk); }
#pragma unroll
        for (int dt = 0; dt < kTileT; ++dt) {
            const std::int32_t t = t0 + dt;
            if (t >= T) break;
            const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
            const uint4 x_lo   = __ldg(x_row + chunk * 2 + 0);
            const uint4 x_hi   = __ldg(x_row + chunk * 2 + 1);
            const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
            const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[r]);
                float2 a0, a1, a2, a3, a4, a5, a6, a7;
                decode_fp8x4(wv[0], a0, a1);
                decode_fp8x4(wv[1], a2, a3);
                decode_fp8x4(wv[2], a4, a5);
                decode_fp8x4(wv[3], a6, a7);
                const float2 b0 = __bfloat1622float2(xv_lo[0]);
                const float2 b1 = __bfloat1622float2(xv_lo[1]);
                const float2 b2 = __bfloat1622float2(xv_lo[2]);
                const float2 b3 = __bfloat1622float2(xv_lo[3]);
                const float2 b4 = __bfloat1622float2(xv_hi[0]);
                const float2 b5 = __bfloat1622float2(xv_hi[1]);
                const float2 b6 = __bfloat1622float2(xv_hi[2]);
                const float2 b7 = __bfloat1622float2(xv_hi[3]);
                float acc       = sums[r][dt];
                acc             = fmaf(a0.x, b0.x, acc);
                acc             = fmaf(a0.y, b0.y, acc);
                acc             = fmaf(a1.x, b1.x, acc);
                acc             = fmaf(a1.y, b1.y, acc);
                acc             = fmaf(a2.x, b2.x, acc);
                acc             = fmaf(a2.y, b2.y, acc);
                acc             = fmaf(a3.x, b3.x, acc);
                acc             = fmaf(a3.y, b3.y, acc);
                acc             = fmaf(a4.x, b4.x, acc);
                acc             = fmaf(a4.y, b4.y, acc);
                acc             = fmaf(a5.x, b5.x, acc);
                acc             = fmaf(a5.y, b5.y, acc);
                acc             = fmaf(a6.x, b6.x, acc);
                acc             = fmaf(a6.y, b6.y, acc);
                acc             = fmaf(a7.x, b7.x, acc);
                acc             = fmaf(a7.y, b7.y, acc);
                sums[r][dt]     = acc;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = first + r;
        const float s          = row < N ? read_scale(scales, row) : 0.0F;
#pragma unroll
        for (int dt = 0; dt < kTileT; ++dt) {
            const std::int32_t t = t0 + dt;
            if (t >= T) break;
            float v = warp_reduce_sum(sums[r][dt]);
            if (lane == 0 && row < N) {
                const float val = v * s;
                if constexpr (std::is_same_v<OutT, float>) {
                    out[static_cast<std::int64_t>(t) * N + row] = val;
                } else {
                    out[static_cast<std::int64_t>(t) * N + row] = __float2bfloat16_rn(val);
                }
            }
        }
    }
}

template <class ScaleT, class OutT>
void dispatch_typed(const __nv_bfloat16* x, const std::uint8_t* codes, const ScaleT* scales,
                    OutT* out, std::int32_t N, std::int32_t K, std::int32_t T,
                    cudaStream_t stream) {
    constexpr int kWarps = 8;
    if (T == 1) {
        constexpr int kRowsPerWarp = 4;
        const unsigned grid_x =
            static_cast<unsigned>((N + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
        const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kWarps * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    fp8_generic_gemv_kernel<1, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                    x, codes, scales, out, N, K));
        return;
    }
    constexpr int kRowsPerWarp = 2;
    const unsigned grid_x =
        static_cast<unsigned>((N + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
    if (T <= 8) {
        const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kWarps * 32), 0, stream};
        switch (T) {
        case 2:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<2, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 3:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<3, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 4:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<4, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 5:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<5, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 6:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<6, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 7:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<7, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        default:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<8, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        }
    }
    const unsigned grid_y = static_cast<unsigned>((T + 7) / 8);
    const pdl::LaunchConfig cfg{dim3(grid_x, grid_y), dim3(kWarps * 32), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                fp8_generic_tiled_kernel<kWarps, kRowsPerWarp, ScaleT, OutT>,
                                x, codes, scales, out, N, K, T));
}

} // namespace

std::size_t fp8_generic_workspace_capacity_bytes(QType qtype, std::int32_t n, std::int32_t k,
                                                 LinearPolicy policy, std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    (void)min_tokens;
    if (!allows_a8(policy) || qtype != QType::FP8_E4M3FN_ROW_BF16 || max_tokens < 17 ||
        n < 128 || (n % 128 != 0) || k < 128 || (k % 128 != 0)) {
        return 0;
    }
    return fp8_a8_workspace_capacity_bytes(max_tokens, k, generic_partial_bytes(max_tokens));
}

void fp8_generic_launch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                        WorkspaceArena* workspace, cudaStream_t stream) {
    if (weight.k % 16 != 0) {
        throw std::invalid_argument("fp8 generic linear: K must be a multiple of 16");
    }
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];

    if (eligible_for_tma(weight.qtype, N, K, T, out.dtype)) {
        if (allows_a8(policy) && workspace != nullptr) {
            auto scope         = workspace->scope();
            const auto scratch = allocate_fp8_a8_workspace(*workspace, T, K, generic_partial_bytes(T));
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned>(T)), dim3(256), 0, stream},
                fp8_a8_quantize_dynamic_kernel, static_cast<const __nv_bfloat16*>(x.data),
                scratch.codes, scratch.scales, K));
            if (T <= 64) {
                launch_generic_a8_tma<GenTma32x64>(x, weight, out, scratch, stream);
            } else if (T <= 192) {
                launch_generic_a8_tma<GenTma64x128>(x, weight, out, scratch, stream);
            } else if (T <= 1024) {
                launch_generic_a8_tma<GenMidBulk>(x, weight, out, scratch, stream);
            } else {
                launch_generic_a8_tma<GenBulkG8>(x, weight, out, scratch, stream);
            }
            return;
        }
        if (T <= 128) {
            launch_generic_a16_tma<Fp8A16TmaT64R128>(x, weight, out, stream);
        } else {
            launch_generic_a16_tma<Fp8A16TmaT128R128G8>(x, weight, out, stream);
        }
        return;
    }

    const auto* xp    = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes = static_cast<const std::uint8_t*>(weight.qdata);
    if (weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        const auto* scales = static_cast<const float*>(weight.scales);
        if (out.dtype == DType::FP32) {
            dispatch_typed(xp, codes, scales, static_cast<float*>(out.data), N, K, T, stream);
        } else {
            dispatch_typed(xp, codes, scales, static_cast<__nv_bfloat16*>(out.data), N, K, T, stream);
        }
    } else {
        const auto* scales = static_cast<const __nv_bfloat16*>(weight.scales);
        if (out.dtype == DType::FP32) {
            dispatch_typed(xp, codes, scales, static_cast<float*>(out.data), N, K, T, stream);
        } else {
            dispatch_typed(xp, codes, scales, static_cast<__nv_bfloat16*>(out.data), N, K, T, stream);
        }
    }
}

} // namespace infernix::ops::detail
