#pragma once

// Hardware-F2FP SIMT GEMV decode kernel for packed MXFP6 (e3m2 / e2m3, UE8M0 group-32 scales in
// g32_scale_rows16_v1), serving Linear, segmented GDN, fused SwiGLU, and GDN conv-snapshot at T = 1..4
// when LinearRoutes::Q8SlicedK is active (outside --reproducible / A16ColumnInvariant).
//
// For K % 128 == 0, every K=128 block is 96 packed bytes = 24 uint32_t words (3 exact 32B sectors).
// Lanes 0..23 issue one coalesced 4-byte load each, warp-shuffle 24-bit element groups to all 32
// lanes (4 elements per lane), widen in 4 straight-line instructions via Blackwell `cvt.rn.f16x2`
// (`F2FP`), scale by UE8M0, accumulate in FP32 across K, and warp-reduce.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/mxfp6/mxfp6_codec.cuh"
#include "ops/linear/mxfp6/mxfp6_format.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

template <int WarpsPerCta, int MinBlocksPerSm, bool IsE3M2, bool SwiGlu, int Cols, class Output>
__global__ __launch_bounds__(WarpsPerCta * 32, MinBlocksPerSm) void mxfp6_f2fp_gemv_kernel(
    Mxfp6Operands operands, Output output) {
    static_assert(Cols >= 1 && Cols <= 4);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int out_rows = SwiGlu ? (operands.rows >> 1) : operands.rows;
    const int row      = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;

    pdl::wait_for_dependencies();
    if (row >= out_rows) { return; }
    const auto* act_x = pdl::after_wait_restrict(operands.x);

    const int k          = operands.k;
    const int tiles_k    = k >> 7;
    const int row_bytes  = (k >> 2) * 3;
    const int total_grps = k >> 5;

    const std::uint8_t* code_row0 =
        operands.codes + static_cast<std::int64_t>(row) * row_bytes;
    const std::uint8_t* scale_row0 =
        operands.scales + static_cast<std::int64_t>(row >> 4) * total_grps * 16 + (row & 15);
    const std::uint8_t* code_row1 =
        SwiGlu ? (operands.codes + static_cast<std::int64_t>(out_rows + row) * row_bytes) : nullptr;
    const std::uint8_t* scale_row1 =
        SwiGlu ? (operands.scales +
                  static_cast<std::int64_t>((out_rows + row) >> 4) * total_grps * 16 +
                  ((out_rows + row) & 15))
               : nullptr;

    const int w_idx      = (3 * lane) >> 2;
    const int w_hi_idx   = (w_idx < 23) ? (w_idx + 1) : 23;
    const int w_phase    = lane & 3;
    const int g_in_tile  = lane >> 3;

    float acc0[Cols] = {};
    float acc1[Cols] = {};

    const auto eval_row_chunk = [&](const std::uint8_t* c_row, const std::uint8_t* s_row, int kt,
                                    const uint2 (&xv)[Cols], float (&acc)[Cols]) {
        const unsigned raw_w =
            (lane < 24) ? __ldg(reinterpret_cast<const std::uint32_t*>(c_row + kt * 96) + lane)
                        : 0U;
        unsigned s_byte = 0U;
        if (lane < 4) { s_byte = static_cast<unsigned>(__ldg(s_row + (kt * 4 + lane) * 16)); }
        s_byte = __shfl_sync(0xFFFFFFFFU, s_byte, g_in_tile);
        const unsigned sc_bf16x2 = mxfp8_scale_bf16x2(s_byte);

        const unsigned lo_w = __shfl_sync(0xFFFFFFFFU, raw_w, w_idx);
        const unsigned hi_w = __shfl_sync(0xFFFFFFFFU, raw_w, w_hi_idx);
        unsigned bits24;
        if (w_phase == 0) {
            bits24 = lo_w;
        } else if (w_phase == 1) {
            bits24 = (lo_w >> 24) | (hi_w << 8);
        } else if (w_phase == 2) {
            bits24 = (lo_w >> 16) | (hi_w << 16);
        } else {
            bits24 = lo_w >> 8;
        }

        const unsigned w01_packed =
            mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(bits24 & 0xFFFU, sc_bf16x2);
        const unsigned w23_packed =
            mxfp6_pair12_to_scaled_bf16x2<IsE3M2>((bits24 >> 12) & 0xFFFU, sc_bf16x2);
        __nv_bfloat162 w01_bf, w23_bf;
        std::memcpy(&w01_bf, &w01_packed, sizeof(w01_bf));
        std::memcpy(&w23_bf, &w23_packed, sizeof(w23_bf));
        const float2 w01 = __bfloat1622float2(w01_bf);
        const float2 w23 = __bfloat1622float2(w23_bf);

#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const float2 a01 = bf16x2_bits_to_float2(xv[c].x);
            const float2 a23 = bf16x2_bits_to_float2(xv[c].y);
            float sum        = fmaf(w01.x, a01.x, acc[c]);
            sum              = fmaf(w01.y, a01.y, sum);
            sum              = fmaf(w23.x, a23.x, sum);
            acc[c]           = fmaf(w23.y, a23.y, sum);
        }
    };

#pragma unroll 2
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int x_off = (kt << 7) + (lane << 2);
        uint2 xv[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            xv[c] = load_ldg<uint2>(act_x + static_cast<std::int64_t>(c) * k + x_off);
        }
        eval_row_chunk(code_row0, scale_row0, kt, xv, acc0);
        if constexpr (SwiGlu) { eval_row_chunk(code_row1, scale_row1, kt, xv, acc1); }
    }

#pragma unroll
    for (int c = 0; c < Cols; ++c) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[c] += __shfl_xor_sync(0xFFFFFFFFU, acc0[c], off);
            if constexpr (SwiGlu) { acc1[c] += __shfl_xor_sync(0xFFFFFFFFU, acc1[c], off); }
        }
    }

    pdl::trigger_dependents();

    if (lane == 0) {
        if constexpr (SwiGlu) {
#pragma unroll
            for (int c = 0; c < Cols; ++c) {
                output.store(row, c, silu(acc0[c]) * acc1[c]);
            }
        } else if constexpr (requires(const float (&arr)[Cols]) {
                                 output.store_row(0, 0, arr, Cols);
                             }) {
            output.store_row(row, 0, acc0, Cols);
        } else {
#pragma unroll
            for (int c = 0; c < Cols; ++c) { output.store(row, c, acc0[c]); }
        }
    }
}

} // namespace infernix::ops::detail
