#pragma once

// General-purpose BF16 x BF16 GEMM fallback for shapes the specialised bf16 linear path does not
// tile (for example a full-precision vocab projection kept as BF16 by a QAT checkpoint). Computes
// out[T, N] = x[T, K] * weight[N, K]^T with an fp32 accumulation and a BF16 store, matching the
// contiguous token-major layout of the specialised kernels (or an FP32 store: Out = float, a vocabulary
// head's logits). Tiling is fixed and the extents are runtime, so any (N, K, T) is handled without a
// per-shape instantiation.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {
constexpr std::int32_t kTileN         = 32;
constexpr std::int32_t kTileT         = 32;
constexpr std::int32_t kTileK         = 32;
constexpr std::int32_t kThreads       = 256;
constexpr std::int32_t kThreadCols    = kThreads / 16;      // 16
constexpr std::int32_t kRowsPerThread = kTileN / 16;        // 2
constexpr std::int32_t kColsPerThread = kTileT / kThreadCols;  // 2

// An output element from its FP32 sum: rounded to BF16, or the sum itself.
__device__ __forceinline__ void bf16_linear_store(__nv_bfloat16* out, float value) { *out = __float2bfloat16_rn(value); }
__device__ __forceinline__ void bf16_linear_store(float* out, float value) { *out = value; }

template <class Out>
__global__ void bf16_general_gemm_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ weight,
                                         Out* __restrict__ out, std::int32_t N,
                                         std::int32_t K, std::int32_t T) {
    __shared__ __nv_bfloat16 ws[kTileN][kTileK + 1];
    __shared__ __nv_bfloat16 wx[kTileT][kTileK + 1];

    const std::int32_t out_row0 = static_cast<std::int32_t>(blockIdx.x) * kTileN;
    const std::int32_t token0   = static_cast<std::int32_t>(blockIdx.y) * kTileT;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);

    const std::int32_t trow = tid / kThreadCols;  // 0..15
    const std::int32_t tcol = tid % kThreadCols;  // 0..15

    float accum[kRowsPerThread][kColsPerThread] = {};

    for (std::int32_t k0 = 0; k0 < K; k0 += kTileK) {
        for (std::int32_t i = tid; i < kTileN * kTileK; i += kThreads) {
            const std::int32_t r  = i / kTileK;
            const std::int32_t c  = i % kTileK;
            const std::int32_t gr = out_row0 + r;
            const std::int32_t gc = k0 + c;
            ws[r][c + 1] = (gr < N && gc < K)
                               ? weight[static_cast<std::int64_t>(gr) * K + gc]
                               : __float2bfloat16_rn(0.0f);
        }
        for (std::int32_t i = tid; i < kTileT * kTileK; i += kThreads) {
            const std::int32_t r  = i / kTileK;
            const std::int32_t c  = i % kTileK;
            const std::int32_t gr = token0 + r;
            const std::int32_t gc = k0 + c;
            wx[r][c + 1] = (gr < T && gc < K)
                               ? x[static_cast<std::int64_t>(gr) * K + gc]
                               : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (std::int32_t rr = 0; rr < kRowsPerThread; ++rr) {
            const std::int32_t row = trow * kRowsPerThread + rr;
#pragma unroll
            for (std::int32_t cc = 0; cc < kColsPerThread; ++cc) {
                const std::int32_t col = tcol * kColsPerThread + cc;
                float sum = accum[rr][cc];
#pragma unroll
                for (std::int32_t kk = 0; kk < kTileK; ++kk) {
                    sum = fmaf(static_cast<float>(wx[col][kk + 1]),
                               static_cast<float>(ws[row][kk + 1]), sum);
                }
                accum[rr][cc] = sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (std::int32_t rr = 0; rr < kRowsPerThread; ++rr) {
        const std::int32_t row = out_row0 + trow * kRowsPerThread + rr;
        if (row < N) {
#pragma unroll
            for (std::int32_t cc = 0; cc < kColsPerThread; ++cc) {
                const std::int32_t col = token0 + tcol * kColsPerThread + cc;
                if (col < T) { bf16_linear_store(&out[static_cast<std::int64_t>(col) * N + row], accum[rr][cc]); }
            }
        }
    }
}

// BF16 Tensor-Core (mma.sync.aligned.m16n8k16) general GEMM for any (N > 0, K % 16 == 0, T > 8),
// covering non-32-aligned projections such as NemoChonk w_decay [24, 3072], w_beta [72, 3072],
// and weights_proj [4, 3072] without falling back to the scalar SIMT loop.
// Tile: 64 tokens x 32 rows x 32 K, 8 warps (4x2 -> 16 tokens x 16 rows per warp = 8 floats/thread).
template <class Out>
__global__ void __launch_bounds__(256)
    bf16_general_tc_gemm_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ weight,
                                Out* __restrict__ out, std::int32_t N,
                                std::int32_t K, std::int32_t T) {
    constexpr int kBm     = 64;
    constexpr int kBn     = 32;
    constexpr int kBk     = 32;
    constexpr int kSmemLd = 40; // 80 B/row (bank-conflict-free)

    const std::int32_t n0   = static_cast<std::int32_t>(blockIdx.x) * kBn;
    const std::int32_t m0   = static_cast<std::int32_t>(blockIdx.y) * kBm;
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp >> 1; // 0..3 (16 tokens each)
    const std::int32_t wn   = warp & 1;  // 0..1 (16 rows each)
    const std::int32_t gid  = lane >> 2;
    const std::int32_t l4   = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 smem_x[2][kBm][kSmemLd];
    __shared__ __align__(16) __nv_bfloat16 smem_w[2][kBn][kSmemLd];

    const auto load_stage = [&](int st, std::int32_t k0) {
        // 256 threads load 64x32 X (256 uint4 -> 1/thread) and 32x32 W (128 uint4 -> tid < 128).
        const std::int32_t xr = tid >> 2;      // 0..63
        const std::int32_t xc = (tid & 3) * 8; // 0, 8, 16, 24
        const std::int32_t tm = m0 + xr;
        uint4 vx = make_uint4(0U, 0U, 0U, 0U);
        if (tm < T && k0 + xc < K) {
            vx = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tm) * K + k0 + xc);
        }
        *reinterpret_cast<uint4*>(&smem_x[st][xr][xc]) = vx;

        if (tid < 128) {
            const std::int32_t wr = tid >> 2;      // 0..31
            const std::int32_t wc = (tid & 3) * 8; // 0, 8, 16, 24
            const std::int32_t nr = n0 + wr;
            uint4 vw = make_uint4(0U, 0U, 0U, 0U);
            if (nr < N && k0 + wc < K) {
                vw = *reinterpret_cast<const uint4*>(
                    weight + static_cast<std::int64_t>(nr) * K + k0 + wc);
            }
            *reinterpret_cast<uint4*>(&smem_w[st][wr][wc]) = vw;
        }
    };

    float acc[2][4] = {};
    const std::int32_t k_steps = (K + kBk - 1) / kBk;
    load_stage(0, 0);
    __syncthreads();

    for (std::int32_t ks = 0; ks < k_steps; ++ks) {
        const int st = ks & 1;
        if (ks + 1 < k_steps) { load_stage(st ^ 1, (ks + 1) * kBk); }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kk = sub * 16 + l4 * 2;
            const int mb = wm * 16;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&smem_x[st][mb + gid][kk]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&smem_x[st][mb + gid + 8][kk]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&smem_x[st][mb + gid][kk + 8]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&smem_x[st][mb + gid + 8][kk + 8]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nr = wn * 16 + ni * 8 + gid;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&smem_w[st][nr][kk]);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&smem_w[st][nr][kk + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const std::int32_t t0 = m0 + wm * 16 + gid;
    const std::int32_t t1 = t0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const std::int32_t r0 = n0 + wn * 16 + ni * 8 + l4 * 2;
        const std::int32_t r1 = r0 + 1;
        if (t0 < T) {
            if (r0 < N) bf16_linear_store(&out[static_cast<std::int64_t>(t0) * N + r0], acc[ni][0]);
            if (r1 < N) bf16_linear_store(&out[static_cast<std::int64_t>(t0) * N + r1], acc[ni][1]);
        }
        if (t1 < T) {
            if (r0 < N) bf16_linear_store(&out[static_cast<std::int64_t>(t1) * N + r0], acc[ni][2]);
            if (r1 < N) bf16_linear_store(&out[static_cast<std::int64_t>(t1) * N + r1], acc[ni][3]);
        }
    }
}

} // namespace infernix::ops::detail
