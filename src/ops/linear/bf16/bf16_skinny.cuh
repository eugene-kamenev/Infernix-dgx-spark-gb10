#pragma once

// The skinny GEMV of decode-sized BF16 calls (T <= 8). Every instance accumulates a column in the same
// order (lane l reads chunks l, l + 32, ... in order; a fixed warp butterfly), so the instances differ
// only in speed: a shape selector may choose a different instance per width without changing bits.

#include "core/device.h"
#include "core/pdl.cuh"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/bf16/bf16_launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops::detail {

// Every token column's FMAs over one 16-byte chunk of a warp's rows, in the order the skinny
// kernel's bits are defined by: per token, per row, the chunk's 8 products in k order.
template <int Tokens, int RowsPerWarp>
__device__ __forceinline__ void skinny_accumulate(const __nv_bfloat16* __restrict__ x, std::int32_t K,
                                                  std::int32_t chunk, const uint4 (&w)[RowsPerWarp],
                                                  float (&sums)[RowsPerWarp][Tokens]) {
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const uint4 xp = __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K) + chunk);
        const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w[r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(wv[i]);
                const float2 b = __bfloat1622float2(xv[i]);
                sums[r][t]     = fmaf(a.x, b.x, sums[r][t]);
                sums[r][t]     = fmaf(a.y, b.y, sums[r][t]);
            }
        }
    }
}

// Clamped variant for tail tiles (cnt < Tokens) so `sums[r][t]` is always statically indexed
// in registers (eliminating local-memory spills and +240-300% latency cliffs at T = 9..15).
template <int Tokens, int RowsPerWarp>
__device__ __forceinline__ void skinny_accumulate_clamped(const __nv_bfloat16* __restrict__ x,
                                                          std::int32_t K, std::int32_t chunk,
                                                          std::int32_t cnt,
                                                          const uint4 (&w)[RowsPerWarp],
                                                          float (&sums)[RowsPerWarp][Tokens]) {
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const std::int32_t col = min(t, cnt - 1);
        const uint4 xp =
            __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(col) * K) + chunk);
        const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w[r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(wv[i]);
                const float2 b = __bfloat1622float2(xv[i]);
                sums[r][t]     = fmaf(a.x, b.x, sums[r][t]);
                sums[r][t]     = fmaf(a.y, b.y, sums[r][t]);
            }
        }
    }
}

// Small-T path of the runtime-shape fallback: each warp owns RowsPerWarp weight rows, reads them
// once in 16-byte chunks and accumulates every token column from them, so a decode-sized call
// streams the weight at close to memory bandwidth instead of re-tiling it per 32 tokens. Lane l
// accumulates chunks l, l + 32, ... in order and the warp reduces by a fixed butterfly, so an
// output's bits depend only on K, whatever the instance.
//
// Instances: the default (8 warps, 2 rows per warp) loads a chunk per loop iteration. The small-N
// instance (2 warps, 1 row per warp, Preload = chunks per lane) serves weights of at most
// kSkinnySmallNRows rows, such as the Qwen4Exp GDN control [96, 2560]: its grid spreads over N / 2
// CTAs instead of N / 16, and each lane issues all of its chunk loads before the first FMA.
template <int Tokens, int Warps, int RowsPerWarp, int Preload, class Out>
__global__ void __launch_bounds__(Warps * 32)
    bf16_skinny_gemv_kernel(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
                            Out* __restrict__ out, std::int32_t N, std::int32_t K) {
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x % 32);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x / 32);
    const std::int32_t chunks = K / 8;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    float sums[RowsPerWarp][Tokens] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(row) * K);
    }
    if constexpr (Preload > 0) {
        uint4 loaded[Preload][RowsPerWarp];
#pragma unroll
        for (int i = 0; i < Preload; ++i) {
            const std::int32_t chunk = lane + 32 * i;
            if (chunk < chunks) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) { loaded[i][r] = __ldcs(rows[r] + chunk); }
            }
        }
        pdl::enter();
        const auto* __restrict__ x_r = pdl::after_wait_restrict(x);
#pragma unroll
        for (int i = 0; i < Preload; ++i) {
            const std::int32_t chunk = lane + 32 * i;
            if (chunk < chunks) { skinny_accumulate<Tokens, RowsPerWarp>(x_r, K, chunk, loaded[i], sums); }
        }
    } else {
        uint4 w0[RowsPerWarp]{};
        if (lane < chunks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) { w0[r] = __ldcs(rows[r] + lane); }
        }
        pdl::enter();
        const auto* __restrict__ x_r = pdl::after_wait_restrict(x);
        if (lane < chunks) { skinny_accumulate<Tokens, RowsPerWarp>(x_r, K, lane, w0, sums); }
        for (std::int32_t chunk = lane + 32; chunk < chunks; chunk += 32) {
            uint4 w[RowsPerWarp];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) { w[r] = __ldcs(rows[r] + chunk); }
            skinny_accumulate<Tokens, RowsPerWarp>(x_r, K, chunk, w, sums);
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float v = sums[r][t];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && first + r < N) {
                if constexpr (std::is_same_v<Out, float>) {
                    out[static_cast<std::int64_t>(t) * N + first + r] = v;
                } else {
                    out[static_cast<std::int64_t>(t) * N + first + r] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

template <int Tokens, int Warps, int RowsPerWarp, int Preload>
void launch_bf16_skinny_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t rows_per_block = Warps * RowsPerWarp;
    const dim3 grid(static_cast<unsigned>((weight.n + rows_per_block - 1) / rows_per_block));
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ws = static_cast<const __nv_bfloat16*>(weight.qdata);
    // FP32 output: a vocabulary head's logits (the runtime-shape fallback is its BF16 route).
    const pdl::LaunchConfig cfg{grid, dim3(static_cast<unsigned>(Warps * 32)), 0, stream};
    if (out.dtype == DType::FP32) {
        CUDA_CHECK(pdl::launch_consumer(cfg, bf16_skinny_gemv_kernel<Tokens, Warps, RowsPerWarp, Preload, float>, xs, ws,
                                        static_cast<float*>(out.data), weight.n, weight.k));
    } else {
        CUDA_CHECK(pdl::launch_consumer(cfg, bf16_skinny_gemv_kernel<Tokens, Warps, RowsPerWarp, Preload, __nv_bfloat16>,
                                        xs, ws, static_cast<__nv_bfloat16*>(out.data), weight.n, weight.k));
    }
}

// Multi-chunk tiled skinny GEMV for T > 8 on small-N weights (N <= 256, K % 8 == 0):
// blockIdx.y selects an 8-token slice [t0, min(T, t0 + 8)), keeping the exact same FP32
// k-chunk accumulation order as bf16_skinny_gemv_kernel while avoiding the 1-CTA general TC GEMM.
template <int Warps, int RowsPerWarp, int Preload, class Out>
__global__ void __launch_bounds__(Warps * 32)
    bf16_skinny_gemv_tiled_kernel(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
                                  Out* __restrict__ out, std::int32_t N, std::int32_t K,
                                  std::int32_t T) {
    const std::int32_t t0     = static_cast<std::int32_t>(blockIdx.y) * 8;
    const std::int32_t cnt    = min(8, T - t0);
    if (cnt <= 0) return;
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x % 32);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x / 32);
    const std::int32_t chunks = K / 8;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    float sums[RowsPerWarp][8] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(row) * K);
    }
    const auto accum_tile = [&](const __nv_bfloat16* __restrict__ x_tile, std::int32_t chunk,
                                const uint4 (&w)[RowsPerWarp]) {
        if (cnt == 8) {
            skinny_accumulate<8, RowsPerWarp>(x_tile, K, chunk, w, sums);
        } else {
            skinny_accumulate_clamped<8, RowsPerWarp>(x_tile, K, chunk, cnt, w, sums);
        }
    };
    if constexpr (Preload > 0) {
        uint4 loaded[Preload][RowsPerWarp];
#pragma unroll
        for (int i = 0; i < Preload; ++i) {
            const std::int32_t chunk = lane + 32 * i;
            if (chunk < chunks) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) { loaded[i][r] = __ldcs(rows[r] + chunk); }
            }
        }
        pdl::enter();
        const auto* __restrict__ x_tile =
            pdl::after_wait_restrict(x) + static_cast<std::int64_t>(t0) * K;
#pragma unroll
        for (int i = 0; i < Preload; ++i) {
            const std::int32_t chunk = lane + 32 * i;
            if (chunk < chunks) { accum_tile(x_tile, chunk, loaded[i]); }
        }
    } else {
        uint4 w0[RowsPerWarp]{};
        if (lane < chunks) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) { w0[r] = __ldcs(rows[r] + lane); }
        }
        pdl::enter();
        const auto* __restrict__ x_tile =
            pdl::after_wait_restrict(x) + static_cast<std::int64_t>(t0) * K;
        if (lane < chunks) { accum_tile(x_tile, lane, w0); }
        for (std::int32_t chunk = lane + 32; chunk < chunks; chunk += 32) {
            uint4 w[RowsPerWarp];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) { w[r] = __ldcs(rows[r] + chunk); }
            accum_tile(x_tile, chunk, w);
        }
    }
    Out* __restrict__ out_tile = out + static_cast<std::int64_t>(t0) * N;
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float v = sums[r][t];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (t < cnt && lane == 0 && first + r < N) {
                if constexpr (std::is_same_v<Out, float>) {
                    out_tile[static_cast<std::int64_t>(t) * N + first + r] = v;
                } else {
                    out_tile[static_cast<std::int64_t>(t) * N + first + r] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

template <int Warps, int RowsPerWarp, int Preload>
void launch_bf16_skinny_gemv_tiled(const Tensor& x, const Weight& weight, Tensor& out,
                                   cudaStream_t stream) {
    constexpr std::int32_t rows_per_block = Warps * RowsPerWarp;
    const std::int32_t T                  = x.ne[1];
    const dim3 grid(static_cast<unsigned>((weight.n + rows_per_block - 1) / rows_per_block),
                    static_cast<unsigned>((T + 7) / 8));
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ws = static_cast<const __nv_bfloat16*>(weight.qdata);
    const pdl::LaunchConfig cfg{grid, dim3(static_cast<unsigned>(Warps * 32)), 0, stream};
    if (out.dtype == DType::FP32) {
        CUDA_CHECK(pdl::launch_consumer(cfg, bf16_skinny_gemv_tiled_kernel<Warps, RowsPerWarp, Preload, float>,
                                        xs, ws, static_cast<float*>(out.data), weight.n, weight.k, T));
    } else {
        CUDA_CHECK(pdl::launch_consumer(cfg, bf16_skinny_gemv_tiled_kernel<Warps, RowsPerWarp, Preload, __nv_bfloat16>,
                                        xs, ws, static_cast<__nv_bfloat16*>(out.data), weight.n, weight.k, T));
    }
}

// The instance <Warps, RowsPerWarp, Preload> for a call of `tokens` columns (1..8). Preload > 0 must
// cover every chunk of a row (Preload * 32 * 8 >= K).
template <int Warps, int RowsPerWarp, int Preload>
Bf16Launch bf16_skinny_launch(std::int32_t tokens) {
    switch (tokens) {
    case 1: return launch_bf16_skinny_gemv<1, Warps, RowsPerWarp, Preload>;
    case 2: return launch_bf16_skinny_gemv<2, Warps, RowsPerWarp, Preload>;
    case 3: return launch_bf16_skinny_gemv<3, Warps, RowsPerWarp, Preload>;
    case 4: return launch_bf16_skinny_gemv<4, Warps, RowsPerWarp, Preload>;
    case 5: return launch_bf16_skinny_gemv<5, Warps, RowsPerWarp, Preload>;
    case 6: return launch_bf16_skinny_gemv<6, Warps, RowsPerWarp, Preload>;
    case 7: return launch_bf16_skinny_gemv<7, Warps, RowsPerWarp, Preload>;
    default: return launch_bf16_skinny_gemv<8, Warps, RowsPerWarp, Preload>;
    }
}

// Shared-input dual skinny BF16 GEMV (Warps=2, RowsPerWarp=1, Preload=0, K % 8 == 0, 16-byte
// aligned): fuses two small-N BF16 projections sharing `x` (e.g. GDP [w_decay(24), w_beta(72)]
// -> 48 CTAs = 1.00 exact GB10 wave, or DSA [ix.wk(128), ix.weights_proj(4)] -> 66 CTAs) with
// bit-identical FP32 accumulation and zero spills.
template <int Tokens, int Warps = 2>
__global__ void __launch_bounds__(Warps * 32)
    bf16_dual_skinny_gemv_kernel(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ w0,
                                 __nv_bfloat16* __restrict__ out0, std::int32_t N0,
                                 const __nv_bfloat16* __restrict__ w1,
                                 __nv_bfloat16* __restrict__ out1, std::int32_t N1,
                                 std::int32_t K) {
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t chunks = K >> 3;
    const std::int32_t row    = static_cast<std::int32_t>(blockIdx.x) * Warps + warp;
    const bool in0            = row < N0;
    const std::int32_t lrow   = in0 ? row : (row - N0);
    const std::int32_t N_use  = in0 ? N0 : N1;
    const __nv_bfloat16* w_use = in0 ? w0 : w1;
    __nv_bfloat16* out_use     = in0 ? out0 : out1;
    const std::int32_t safe_r  = min(lrow, N_use - 1);
    const uint4* row_ptr =
        reinterpret_cast<const uint4*>(w_use + static_cast<std::int64_t>(safe_r) * K);

    float sums[1][Tokens] = {};
    uint4 w_first[1]{};
    if (lane < chunks) { w_first[0] = __ldcs(row_ptr + lane); }
    pdl::enter();
    const auto* __restrict__ x_r = pdl::after_wait_restrict(x);
    if (lane < chunks) { skinny_accumulate<Tokens, 1>(x_r, K, lane, w_first, sums); }
    for (std::int32_t chunk = lane + 32; chunk < chunks; chunk += 32) {
        uint4 w_cur[1];
        w_cur[0] = __ldcs(row_ptr + chunk);
        skinny_accumulate<Tokens, 1>(x_r, K, chunk, w_cur, sums);
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float v = sums[0][t];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
        }
        if (lane == 0 && lrow < N_use) {
            out_use[static_cast<std::int64_t>(t) * N_use + lrow] = __float2bfloat16_rn(v);
        }
    }
}

template <int Tokens>
void launch_bf16_dual_skinny_t(const Tensor& x, const Weight& w0, Tensor& out0, const Weight& w1,
                               Tensor& out1, cudaStream_t stream) {
    constexpr std::int32_t kWarps = 2;
    const std::int32_t total_n    = w0.n + w1.n;
    const dim3 grid(static_cast<unsigned>((total_n + kWarps - 1) / kWarps));
    const pdl::LaunchConfig cfg{grid, dim3(kWarps * 32U), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(
        cfg, bf16_dual_skinny_gemv_kernel<Tokens, kWarps>,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w0.qdata),
        static_cast<__nv_bfloat16*>(out0.data), w0.n, static_cast<const __nv_bfloat16*>(w1.qdata),
        static_cast<__nv_bfloat16*>(out1.data), w1.n, w0.k));
}

} // namespace infernix::ops::detail
