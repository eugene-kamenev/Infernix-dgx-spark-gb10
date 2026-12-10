#pragma once

// Column-invariant pipelined Tensor Core kernels for packed MXFP6 (e3m2 / e2m3, UE8M0 group-32 scales
// in g32_scale_rows16_v1):
// 1. Mxfp6A16 MMA (m16n8k16 bf16.bf16, FP32 accumulate in ascending K across all T >= 1):
//    3-stage / 2-stage cp.async DMA pipeline streaming activations, scales, and raw packed 6-bit
//    weights directly into bank-conflict-free 80-byte-strided SMEM rows. Every schedule (BT=16..64,
//    BR=16..128) executes the identical ascending-K m16n8k16 reduction chain per (row, token), so
//    every column is 100% bit-identical across all call widths T = 1..16384 (including paired-row
//    fused LinearSwiGLU and segmented GDN input projections).
// 2. Native Blackwell sm_121a Mxfp6A8 MMA (m16n8k32 kind::mxf8f6f4.block_scale f32.e4m3.{e3m2,e2m3}):
//    BF16 activations quantized on-the-fly via fp8_a8_block32, packed 6-bit weights loaded via
//    vectorized 16-byte LDG.E.128 (3 uint4 loads/thread) and unpacked into swizzled SMEM.

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/mxfp6/mxfp6_codec.cuh"
#include "ops/linear/mxfp6/mxfp6_format.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops::detail {

struct Mxfp6A8Operands {
    const std::uint8_t* x;                   // quantized E4M3 activations [T][K]
    const std::uint32_t* x_block_scales;     // packed UE8M0 words [K / 128][scale_stride]
    const std::uint8_t* codes;               // packed 6-bit weights [N][(K / 4) * 3]
    const std::uint8_t* weight_block_scales; // UE8M0 [N / 16][K / 32][16]
    int rows, k, tokens, x_scale_stride;
};

__device__ __forceinline__ void mxfp6_cp_async_16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

// Grouped-8 CTA rasterization keeps weight tiles resident in L2 across token tiles.
__device__ __forceinline__ void mxfp6_grouped_coordinates(int linear, int row_tiles, int token_tiles,
                                                          int& row_tile, int& token_tile) {
    if (token_tiles <= 1) {
        row_tile   = linear;
        token_tile = 0;
        return;
    }
    constexpr int kGroupRows = 8;
    const int group_span     = kGroupRows * token_tiles;
    const int group          = linear / group_span;
    const int first_row      = group * kGroupRows;
    const int active_rows    = min(kGroupRows, row_tiles - first_row);
    const int within         = linear - group * group_span;
    row_tile                 = first_row + within % active_rows;
    token_tile               = within / active_rows;
}

template <int BT, int BR, int WarpTokens, int WarpRows, int Stages, int MinBlocks>
struct Mxfp6A16Schedule {
    static constexpr int kBlockTokens    = BT;
    static constexpr int kBlockRows      = BR;
    static constexpr int kBlockK         = 64;
    static constexpr int kWarpTokens     = WarpTokens;
    static constexpr int kWarpRows       = WarpRows;
    static constexpr int kWarpsTokens    = BT / WarpTokens;
    static constexpr int kWarpsRows      = BR / WarpRows;
    static constexpr int kWarps          = kWarpsTokens * kWarpsRows;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kMmaTokens      = WarpTokens / 16;
    static constexpr int kMmaRows        = WarpRows / 8;
    static constexpr int kStages         = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocks;

    static constexpr int kActStageBytes   = BT * kBlockK * 2;
    static constexpr int kWStride         = 80; // 20 SMEM banks: gcd(20, 32) = 4 -> 8 warp rows hit 8 disjoint quadrants
    static constexpr int kWStageBytes     = BR * kWStride;
    static constexpr int kScaleStageBytes = ((BR / 16) * 2 * 16 + 127) / 128 * 128;
    static constexpr int kPipelineBytes   = Stages * (kActStageBytes + kWStageBytes + kScaleStageBytes);
    static constexpr int kOutStageBytes   = BT * (BR + 8) * 2;
    static constexpr int kSmemBytes       = kPipelineBytes > kOutStageBytes ? kPipelineBytes : kOutStageBytes;
};

// Medium prefill fallback schedule for K % 128 != 0 or partial row tiles (17 <= T <= 64)
using Mxfp6A16T32R64S3 = Mxfp6A16Schedule<32, 64, 32, 16, 3, 3>;

// Wide prefill fallback schedule for K % 128 != 0 or partial row tiles (T > 64)
using Mxfp6A16T64R128S2 = Mxfp6A16Schedule<64, 128, 32, 32, 2, 2>;

// Warp-specialized mbarrier ring schedules (BK = 128: 96B = 6 x 16B = 3 exact 32B sectors per row)
template <int BT, int BR, int WarpTokens, int WarpRows, int ProducerWarps, int Stages, int MinBlocks>
struct Mxfp6A16RingSchedule {
    static constexpr int kBlockTokens     = BT;
    static constexpr int kBlockRows       = BR;
    static constexpr int kBlockK          = 128;
    static constexpr int kWarpTokens      = WarpTokens;
    static constexpr int kWarpRows        = WarpRows;
    static constexpr int kWarpsTokens     = BT / WarpTokens;
    static constexpr int kWarpsRows       = BR / WarpRows;
    static constexpr int kWarps           = kWarpsTokens * kWarpsRows; // consumer warps
    static constexpr int kThreads         = kWarps * 32;               // consumer threads (for store helper)
    static constexpr int kProducerWarps   = ProducerWarps;
    static constexpr int kProducerThreads = ProducerWarps * 32;
    static constexpr int kCtaThreads      = kProducerThreads + kThreads;
    static constexpr int kMmaTokens       = WarpTokens / 16;
    static constexpr int kMmaRows         = WarpRows / 8;
    static constexpr int kStages          = Stages;
    static constexpr int kMinBlocksPerSm  = MinBlocks;

    static constexpr int kActHalfBytes    = BT * 128;
    static constexpr int kActStageBytes   = 2 * kActHalfBytes; // BT * 256 B
    static constexpr int kWStride         = 112;               // >= 96 B, 16B aligned, 28 banks (gcd(28,32)=4: conflict-free)
    static constexpr int kWStageBytes     = BR * kWStride;
    static constexpr int kScaleStageBytes = ((BR / 16) * 4 * 16 + 127) / 128 * 128;
    static constexpr int kPipelineBytes   = Stages * (kActStageBytes + kWStageBytes + kScaleStageBytes);
    static constexpr int kOutStageBytes   = BT * (BR + 8) * 2;
    static constexpr int kStorageBytes =
        ((kPipelineBytes > kOutStageBytes ? kPipelineBytes : kOutStageBytes) + 127) / 128 * 128;
    static constexpr int kBarrierBytes = 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
    static constexpr int kSmemBytes    = kStorageBytes + kBarrierBytes;
    static_assert(kSmemBytes <= 99 * 1024, "MXFP6 A16 ring schedule exceeds 99 KiB dynamic SMEM");
};

using Mxfp6RingT16R16K128S3       = Mxfp6A16RingSchedule<16, 16, 16, 8, 2, 3, 5>;
using Mxfp6RingT16R32K128S3       = Mxfp6A16RingSchedule<16, 32, 16, 8, 2, 3, 4>;
using Mxfp6RingSwiGluT16R32K128S3 = Mxfp6A16RingSchedule<16, 32, 16, 16, 2, 3, 4>;
using Mxfp6RingT16R64K128S3       = Mxfp6A16RingSchedule<16, 64, 16, 16, 4, 3, 2>;
using Mxfp6RingT32R64K128S3       = Mxfp6A16RingSchedule<32, 64, 32, 16, 2, 3, 2>;

__device__ __forceinline__ void mxfp6_cp_async_arrive(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_addr(barrier)) : "memory");
}

__device__ __forceinline__ void mxfp6_consumer_barrier(int consumer_threads) {
    asm volatile("bar.sync 1, %0;\n" ::"r"(consumer_threads) : "memory");
}

// -----------------------------------------------------------------------------
// Warp-Independent Register-Pipelined Narrow A16 MMA (T = 1..16, Linear / GDN / SwiGLU)
// -----------------------------------------------------------------------------
// Each warp independently computes 8 output rows across all T <= 16 tokens with zero CTA-wide
// `__syncthreads()` barriers, 3-stage register prefetching of immutable 6-bit weights + UE8M0
// scales (starting before `pdl::wait_for_dependencies()` to overlap DRAM fetch with the producer
// tail), zero dummy activation loads for inactive tokens `t >= T`, and the exact ascending-K
// `m16n8k16` reduction chain so every output bit matches `mxfp6_a16_mma_kernel` bit-for-bit.
template <int WarpsPerCta, int MinBlocksPerSm, bool IsE3M2, bool Aligned16, bool TokensLe8, bool SwiGlu,
          class Output>
__global__ __launch_bounds__(WarpsPerCta * 32, MinBlocksPerSm) void mxfp6_a16_narrow_mma_kernel(
    Mxfp6Operands operands, Output output) {
    constexpr int kBranches = SwiGlu ? 2 : 1;
    constexpr int BK        = 64;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int q_id         = lane >> 2;
    const int sub4         = lane & 3;
    const int g0           = (lane >> 1) & 1;
    const int pair_shift   = (lane & 1) * 12;
    const int out_rows     = SwiGlu ? (operands.rows >> 1) : operands.rows;
    const int warp_out_row = (static_cast<int>(blockIdx.x) * WarpsPerCta + warp) * 8;
    const int k            = operands.k;
    const int tiles_k      = (k + BK - 1) / BK;
    const int row_bytes    = (k >> 2) * 3;
    const int total_grps   = k >> 5;
    const bool active_warp = warp_out_row < out_rows;

    const auto fetch_weight_tile = [&](int kt, uint4 (&qw)[kBranches], unsigned (&qscale)[kBranches]) {
        if (!active_warp) { return; }
        const int packed_off = kt * 48;
        const int g_base     = kt * 2;
#pragma unroll
        for (int br = 0; br < kBranches; ++br) {
            const int w_row = (br == 0 ? 0 : out_rows) + warp_out_row + q_id;
            uint4 wv        = make_uint4(0U, 0U, 0U, 0U);
            if constexpr (Aligned16) {
                if (sub4 < 3) {
                    const auto* ptr = reinterpret_cast<const uint4*>(
                        operands.codes + static_cast<std::int64_t>(w_row) * row_bytes + packed_off);
                    wv = load_ldg<uint4>(ptr + sub4);
                }
            } else {
                const int valid_u2 = (kt * BK + BK <= k) ? 6 : 3;
                if (sub4 < 3) {
                    const auto* ptr2 = reinterpret_cast<const uint2*>(
                        operands.codes + static_cast<std::int64_t>(w_row) * row_bytes + packed_off);
                    const int idx0 = sub4 * 2;
                    if (idx0 < valid_u2) {
                        const uint2 a = load_ldg<uint2>(ptr2 + idx0);
                        wv.x          = a.x;
                        wv.y          = a.y;
                    }
                    if (idx0 + 1 < valid_u2) {
                        const uint2 b = load_ldg<uint2>(ptr2 + idx0 + 1);
                        wv.z          = b.x;
                        wv.w          = b.y;
                    }
                }
            }
            qw[br] = wv;

            unsigned packed_e8 = 0x7F7FU;
            if (sub4 == 3) {
                const std::uint8_t* sp =
                    operands.scales +
                    (static_cast<std::int64_t>(w_row >> 4) * total_grps + g_base) * 16 + (w_row & 15);
                const unsigned e0 = __ldg(sp);
                const unsigned e1 = (Aligned16 || (g_base + 1 < total_grps)) ? __ldg(sp + 16) : 0x7FU;
                packed_e8         = e0 | (e1 << 8);
            }
            qscale[br] = packed_e8;
        }
    };

    uint4 cur_qw[kBranches]    = {};
    uint4 pf1_qw[kBranches]    = {};
    uint4 pf2_qw[kBranches]    = {};
    unsigned cur_qs[kBranches] = {};
    unsigned pf1_qs[kBranches] = {};
    unsigned pf2_qs[kBranches] = {};

    // Prefetch first two immutable weight tiles before ACQBULK to overlap DRAM latency with producer tail.
    fetch_weight_tile(0, cur_qw, cur_qs);
    if (1 < tiles_k) { fetch_weight_tile(1, pf1_qw, pf1_qs); }

    pdl::wait_for_dependencies();
    const auto* act_x = pdl::after_wait_restrict(operands.x);

    float acc[kBranches][4] = {};

    if (active_warp) {
        const bool active_t0 = q_id < operands.tokens;
        const bool active_t1 = !TokensLe8 && ((q_id + 8) < operands.tokens);

#pragma unroll 1
        for (int kt = 0; kt < tiles_k; ++kt) {
            if (kt + 2 < tiles_k) { fetch_weight_tile(kt + 2, pf2_qw, pf2_qs); }

            unsigned scale0[kBranches];
            unsigned scale1[kBranches];
#pragma unroll
            for (int br = 0; br < kBranches; ++br) {
                const unsigned packed_e8 = __shfl_sync(0xffffffffU, cur_qs[br], 3, 4);
                scale0[br]               = mxfp8_scale_bf16x2(packed_e8 & 0xFFU);
                scale1[br]               = mxfp8_scale_bf16x2((packed_e8 >> 8) & 0xFFU);
            }

            const int k_base = kt * BK;
            auto step_k = [&](auto step_tag) {
                constexpr int KStep = decltype(step_tag)::value;
                const int k_col     = k_base + KStep * 16;
                if constexpr (!Aligned16) {
                    if (k_col >= k) { return; }
                }

                unsigned a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
                if (active_t0) {
                    const auto* xp0 =
                        reinterpret_cast<const std::uint32_t*>(act_x + static_cast<std::int64_t>(q_id) * k + k_col);
                    a0 = xp0[sub4];
                    a2 = xp0[4 + sub4];
                }
                if constexpr (!TokensLe8) {
                    if (active_t1) {
                        const auto* xp1 = reinterpret_cast<const std::uint32_t*>(
                            act_x + static_cast<std::int64_t>(q_id + 8) * k + k_col);
                        a1 = xp1[sub4];
                        a3 = xp1[4 + sub4];
                    }
                }

#pragma unroll
                for (int br = 0; br < kBranches; ++br) {
                    unsigned w0, w1, w2;
                    if constexpr (KStep == 0) {
                        w0 = __shfl_sync(0xffffffffU, cur_qw[br].x, 0, 4);
                        w1 = __shfl_sync(0xffffffffU, cur_qw[br].y, 0, 4);
                        w2 = __shfl_sync(0xffffffffU, cur_qw[br].z, 0, 4);
                    } else if constexpr (KStep == 1) {
                        w0 = __shfl_sync(0xffffffffU, cur_qw[br].w, 0, 4);
                        w1 = __shfl_sync(0xffffffffU, cur_qw[br].x, 1, 4);
                        w2 = __shfl_sync(0xffffffffU, cur_qw[br].y, 1, 4);
                    } else if constexpr (KStep == 2) {
                        w0 = __shfl_sync(0xffffffffU, cur_qw[br].z, 1, 4);
                        w1 = __shfl_sync(0xffffffffU, cur_qw[br].w, 1, 4);
                        w2 = __shfl_sync(0xffffffffU, cur_qw[br].x, 2, 4);
                    } else {
                        w0 = __shfl_sync(0xffffffffU, cur_qw[br].y, 2, 4);
                        w1 = __shfl_sync(0xffffffffU, cur_qw[br].z, 2, 4);
                        w2 = __shfl_sync(0xffffffffU, cur_qw[br].w, 2, 4);
                    }

                    const unsigned bits24_0 = g0 ? ((w0 >> 24) | (w1 << 8)) : w0;
                    const unsigned bits24_1 = g0 ? (w2 >> 8) : ((w1 >> 16) | (w2 << 16));
                    const unsigned pair0    = (bits24_0 >> pair_shift) & 0xFFFU;
                    const unsigned pair1    = (bits24_1 >> pair_shift) & 0xFFFU;
                    const unsigned sc       = (KStep < 2) ? scale0[br] : scale1[br];
                    const unsigned b0       = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair0, sc);
                    const unsigned b1       = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair1, sc);
                    mma_bf16(acc[br][0], acc[br][1], acc[br][2], acc[br][3], a0, a1, a2, a3, b0, b1);
                }
            };

            step_k(std::integral_constant<int, 0>{});
            step_k(std::integral_constant<int, 1>{});
            step_k(std::integral_constant<int, 2>{});
            step_k(std::integral_constant<int, 3>{});

#pragma unroll
            for (int br = 0; br < kBranches; ++br) {
                cur_qw[br] = pf1_qw[br];
                cur_qs[br] = pf1_qs[br];
                pf1_qw[br] = pf2_qw[br];
                pf1_qs[br] = pf2_qs[br];
            }
        }
    }

    pdl::trigger_dependents();

    constexpr bool kVectorOut = requires(uint4 vec) { output.store_vector(0, 0, vec); };
    __shared__ __align__(16) __nv_bfloat162 warp_out_smem[WarpsPerCta][16][4];

    if (active_warp) {
        const auto eval_val = [&](int idx) -> float {
            if constexpr (SwiGlu) {
                return silu(acc[0][idx]) * acc[1][idx];
            } else {
                return acc[0][idx];
            }
        };

        if constexpr (!kVectorOut) {
            const int row = warp_out_row + 2 * sub4;
            if (q_id < operands.tokens) {
                output.store(row, q_id, eval_val(0));
                output.store(row + 1, q_id, eval_val(1));
            }
            if constexpr (!TokensLe8) {
                const int token1 = q_id + 8;
                if (token1 < operands.tokens) {
                    output.store(row, token1, eval_val(2));
                    output.store(row + 1, token1, eval_val(3));
                }
            }
        } else {
            warp_out_smem[warp][q_id][sub4] = __floats2bfloat162_rn(eval_val(0), eval_val(1));
            if constexpr (!TokensLe8) {
                warp_out_smem[warp][q_id + 8][sub4] = __floats2bfloat162_rn(eval_val(2), eval_val(3));
            }
            __syncwarp();
            if (lane < operands.tokens) {
                const uint4 vals = load_vec<uint4>(&warp_out_smem[warp][lane][0]);
                output.store_vector(warp_out_row, lane, vals);
            }
        }
    }
}

template <class Schedule, bool FullTokens, bool SwiGlu, bool NamedConsumerBarrier = false, class Output>
__device__ __forceinline__ void mxfp6_store_a16_tile(
    Output output, __nv_bfloat16* shared_output,
    const float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int out_row_begin, int token_begin,
    int out_rows, int tokens, int warp, int lane) {
    constexpr int BT       = Schedule::kBlockTokens;
    constexpr int kOutRows = SwiGlu ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    constexpr int kOutMmaR = SwiGlu ? (Schedule::kMmaRows / 2) : Schedule::kMmaRows;
    constexpr int kWarpOut = SwiGlu ? (Schedule::kWarpRows / 2) : Schedule::kWarpRows;
    constexpr int stride   = kOutRows + 8;

    const int tid        = warp * 32 + lane;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row   = warp % Schedule::kWarpsRows;
    const int acc_token  = lane >> 2;
    const int acc_row    = 2 * (lane & 3);

    const auto eval_val = [&](int mt, int mr, int idx) -> float {
        const float v = accumulators[mt][mr][idx];
        if constexpr (SwiGlu) {
            return silu(v) * accumulators[mt][mr + kOutMmaR][idx];
        } else {
            return v;
        }
    };

    constexpr bool kVectorOut =
        (kOutRows % 8 == 0) && requires(uint4 vec) { output.store_vector(0, 0, vec); };

    if constexpr (!kVectorOut) {
        (void)shared_output;
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int token0 = token_begin + warp_token * Schedule::kWarpTokens + mt * 16 + acc_token;
            const int token1 = token0 + 8;
#pragma unroll
            for (int mr = 0; mr < kOutMmaR; ++mr) {
                const int row = out_row_begin + warp_row * kWarpOut + mr * 8 + acc_row;
                if (row < out_rows) {
                    if (FullTokens || token0 < tokens) {
                        output.store(row, token0, eval_val(mt, mr, 0));
                        if (row + 1 < out_rows) { output.store(row + 1, token0, eval_val(mt, mr, 1)); }
                    }
                    if (FullTokens || token1 < tokens) {
                        output.store(row, token1, eval_val(mt, mr, 2));
                        if (row + 1 < out_rows) { output.store(row + 1, token1, eval_val(mt, mr, 3)); }
                    }
                }
            }
        }
    } else {
        if constexpr (!NamedConsumerBarrier) { __syncthreads(); }
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int local_t0 = warp_token * Schedule::kWarpTokens + mt * 16 + acc_token;
            const int local_t1 = local_t0 + 8;
#pragma unroll
            for (int mr = 0; mr < kOutMmaR; ++mr) {
                const int local_r = warp_row * kWarpOut + mr * 8 + acc_row;
                auto* dst0        = reinterpret_cast<__nv_bfloat162*>(shared_output + local_t0 * stride + local_r);
                auto* dst1        = reinterpret_cast<__nv_bfloat162*>(shared_output + local_t1 * stride + local_r);
                *dst0             = __floats2bfloat162_rn(eval_val(mt, mr, 0), eval_val(mt, mr, 1));
                *dst1             = __floats2bfloat162_rn(eval_val(mt, mr, 2), eval_val(mt, mr, 3));
            }
        }
        if constexpr (NamedConsumerBarrier) {
            mxfp6_consumer_barrier(Schedule::kThreads);
        } else {
            __syncthreads();
        }
        constexpr int kVectorsPerToken = kOutRows / 8;
        const int active_bt            = FullTokens ? BT : min(BT, tokens - token_begin);
        const int total_vectors        = active_bt * kVectorsPerToken;
        for (int task = tid; task < total_vectors; task += Schedule::kThreads) {
            const int local_t = task / kVectorsPerToken;
            const int vec_r   = task - local_t * kVectorsPerToken;
            const int out_row = out_row_begin + vec_r * 8;
            const int token   = token_begin + local_t;
            if (out_row < out_rows) {
                const uint4 vals = load_vec<uint4>(shared_output + local_t * stride + vec_r * 8);
                output.store_vector(out_row, token, vals);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Warp-Specialized mbarrier Ring Column-Invariant Exact A16 MMA (BK = 128, complete row/K tiles)
// -----------------------------------------------------------------------------
// Dedicated cp.async.cg producer warps stream 96B/row (= 6 x 16B = 3 exact 32B sectors) weight
// tiles + UE8M0 scales + active activation rows into a 128B-aligned SMEM ring (starting immutable
// weights/scales before `pdl::wait_for_dependencies()`), while dedicated consumer warps execute
// hardware `F2FP` (`cvt.rn.f16x2.{e3m2x2,e2m3x2}`) + ascending-K `m16n8k16` MMA with zero global
// loads and zero `__syncthreads()` inside the K-loop. Every column is 100% bit-identical to
// `mxfp6_a16_mma_kernel` and `mxfp6_a16_narrow_mma_kernel` across all T >= 1.
template <class Schedule, bool IsE3M2, bool FullTokens, bool SwiGlu, class Output>
__global__ __launch_bounds__(Schedule::kCtaThreads, Schedule::kMinBlocksPerSm) void mxfp6_a16_ring_mma_kernel(
    Mxfp6Operands operands, Output output) {
    static_assert(!SwiGlu || (Schedule::kMmaRows >= 2 && (Schedule::kBlockRows / 2) % 16 == 0));

    constexpr int BT              = Schedule::kBlockTokens;
    constexpr int BR              = Schedule::kBlockRows;
    constexpr int BK              = Schedule::kBlockK; // 128
    constexpr int S               = Schedule::kStages;
    constexpr int kOutRowsPerCta  = SwiGlu ? (BR / 2) : BR;
    constexpr int kActHalfBytes   = Schedule::kActHalfBytes;
    constexpr int kActStageBytes  = Schedule::kActStageBytes;
    constexpr int kWStride        = Schedule::kWStride;
    constexpr int kWStageBytes    = Schedule::kWStageBytes;
    constexpr int kScaleStageSize = Schedule::kScaleStageBytes;

    const int out_rows      = SwiGlu ? (operands.rows / 2) : operands.rows;
    const int row_tiles     = out_rows / kOutRowsPerCta;
    const int tok_tiles     = div_up(operands.tokens, BT);
    int row_tile, token_tile;
    mxfp6_grouped_coordinates(static_cast<int>(blockIdx.x), row_tiles, tok_tiles, row_tile, token_tile);
    const int out_row_begin = row_tile * kOutRowsPerCta;
    const int tok_begin     = token_tile * BT;
    const int k             = operands.k;
    const int tiles_k       = k / BK;
    const int row_bytes     = (k >> 2) * 3;
    const int total_grps    = k >> 5;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* act_smem   = smem_raw;
    auto* w_smem     = act_smem + S * kActStageBytes;
    auto* scale_smem = w_smem + S * kWStageBytes;
    auto* full_bar   = reinterpret_cast<std::uint64_t*>(smem_raw + Schedule::kStorageBytes);
    auto* empty_bar  = full_bar + S;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            cta_mbarrier_init(full_bar + s, Schedule::kProducerThreads);
            cta_mbarrier_init(empty_bar + s, Schedule::kWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    const auto global_weight_row = [&](int local_r) -> int {
        if constexpr (SwiGlu) {
            return (local_r < BR / 2) ? (out_row_begin + local_r) : (out_rows + out_row_begin + (local_r - BR / 2));
        } else {
            return out_row_begin + local_r;
        }
    };

    const int cta_tid = static_cast<int>(threadIdx.x);
    if (cta_tid < Schedule::kProducerThreads) {
        const auto copy_weights = [&](int kt, int stage) {
            auto* w_dst          = w_smem + stage * kWStageBytes;
            auto* s_dst          = scale_smem + stage * kScaleStageSize;
            const int packed_off = kt * 96;
            for (int i = cta_tid; i < BR * 8; i += Schedule::kProducerThreads) {
                const int c = i & 7;
                if (c < 6) {
                    const int r   = i >> 3;
                    const int row = global_weight_row(r);
                    mxfp6_cp_async_16(
                        w_dst + r * kWStride + c * 16,
                        operands.codes + static_cast<std::int64_t>(row) * row_bytes + packed_off + c * 16, true);
                }
            }
            for (int i = cta_tid; i < (BR / 16) * 4; i += Schedule::kProducerThreads) {
                const int rt     = i >> 2;
                const int g      = i & 3;
                const int w_row0 = global_weight_row(rt * 16);
                mxfp6_cp_async_16(
                    s_dst + i * 16,
                    operands.scales + (static_cast<std::int64_t>(w_row0 >> 4) * total_grps + kt * 4 + g) * 16, true);
            }
        };

        if (tiles_k > 0) { copy_weights(0, 0); }

        pdl::wait_for_dependencies();
        const auto* act_x     = pdl::after_wait_restrict(operands.x);
        const int active_rows = FullTokens ? BT : min(BT, operands.tokens - tok_begin);

        const auto copy_activations = [&](int kt, int stage) {
            auto* a_stage    = act_smem + stage * kActStageBytes;
            const int k_base = kt * BK;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                auto* a_half = a_stage + half * kActHalfBytes;
                for (int i = cta_tid; i < active_rows * 8; i += Schedule::kProducerThreads) {
                    const int r = i >> 3;
                    const int c = i & 7;
                    mxfp6_cp_async_16(a_half + r * 128 + ((c ^ (r & 7)) << 4),
                                      act_x + static_cast<std::int64_t>(tok_begin + r) * k + k_base + half * 64 +
                                          c * 8,
                                      true);
                }
            }
        };

        for (int kt = 0; kt < tiles_k; ++kt) {
            const int stage = kt % S;
            if (kt >= S) {
                cta_mbarrier_wait(empty_bar + stage, 1U ^ (static_cast<unsigned>(kt / S) & 1U));
                copy_weights(kt, stage);
            } else if (kt > 0) {
                copy_weights(kt, stage);
            }
            copy_activations(kt, stage);
            mxfp6_cp_async_arrive(full_bar + stage);
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();
        return;
    }

    pdl::wait_for_dependencies();
    const int cons_tid   = cta_tid - Schedule::kProducerThreads;
    const int warp       = cons_tid >> 5;
    const int lane       = cons_tid & 31;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row   = warp % Schedule::kWarpsRows;

    const int a_matrix     = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_byte       = (a_matrix >> 1) * 16;
    const int b_row_offset = lane >> 2;
    const int g0           = (lane >> 1) & 1;
    const int pair_shift   = (lane & 1) * 12;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};

    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        cta_mbarrier_wait(full_bar + stage, static_cast<unsigned>(kt / S) & 1U);

        const auto* act_stage   = act_smem + stage * kActStageBytes;
        const auto* w_stage     = w_smem + stage * kWStageBytes;
        const auto* scale_stage = scale_smem + stage * kScaleStageSize;

#pragma unroll
        for (int k_step = 0; k_step < 8; ++k_step) {
            unsigned a[Schedule::kMmaTokens][4];
            const auto* act_half = act_stage + (k_step >> 2) * kActHalfBytes;
            const int logical_a  = (k_step & 3) * 32 + a_byte;
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int t_row = warp_token * Schedule::kWarpTokens + mt * 16 + a_row_offset;
                ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            smem_addr(act_half + t_row * 128 + (logical_a ^ ((t_row & 7) << 4))));
            }
            unsigned b[Schedule::kMmaRows][2];
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                int w_row;
                if constexpr (SwiGlu) {
                    constexpr int kHalfMma  = Schedule::kMmaRows / 2;
                    constexpr int kHalfWarp = Schedule::kWarpRows / 2;
                    w_row = (mr >= kHalfMma ? (BR / 2) : 0) + warp_row * kHalfWarp + (mr % kHalfMma) * 8 +
                            b_row_offset;
                } else {
                    w_row = warp_row * Schedule::kWarpRows + mr * 8 + b_row_offset;
                }
                const auto* base32 =
                    reinterpret_cast<const std::uint32_t*>(w_stage + w_row * kWStride + k_step * 12);
                const unsigned w0       = base32[0];
                const unsigned w1       = base32[1];
                const unsigned w2       = base32[2];
                const unsigned bits24_0 = g0 ? ((w0 >> 24) | (w1 << 8)) : w0;
                const unsigned bits24_1 = g0 ? (w2 >> 8) : ((w1 >> 16) | (w2 << 16));
                const unsigned pair0    = (bits24_0 >> pair_shift) & 0xFFFU;
                const unsigned pair1    = (bits24_1 >> pair_shift) & 0xFFFU;
                const unsigned scale    = mxfp8_scale_bf16x2(
                    scale_stage[(w_row >> 4) * 64 + (k_step >> 1) * 16 + (w_row & 15)]);
                b[mr][0] = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair0, scale);
                b[mr][1] = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair1, scale);
            }
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    mma_bf16(accumulators[mt][mr][0], accumulators[mt][mr][1], accumulators[mt][mr][2],
                             accumulators[mt][mr][3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[mr][0], b[mr][1]);
                }
            }
        }

        __syncwarp();
        if (lane == 0) { cta_mbarrier_arrive(empty_bar + stage); }
    }

    pdl::trigger_dependents();
    __syncthreads();
    mxfp6_store_a16_tile<Schedule, FullTokens, SwiGlu, true>(
        output, reinterpret_cast<__nv_bfloat16*>(smem_raw), accumulators, out_row_begin, tok_begin, out_rows,
        operands.tokens, warp, lane);
}

// -----------------------------------------------------------------------------
// Pipelined Column-Invariant Exact A16 MMA (all T >= 1, Linear / GDN / SwiGLU)
// -----------------------------------------------------------------------------
template <class Schedule, bool IsE3M2, bool Aligned16, bool FullTokens, bool SwiGlu, class Output>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void mxfp6_a16_mma_kernel(
    Mxfp6Operands operands, Output output) {
    static_assert(!SwiGlu || (Schedule::kMmaRows >= 2 && (Schedule::kBlockRows / 2) % 16 == 0));

    constexpr int BT              = Schedule::kBlockTokens;
    constexpr int BR              = Schedule::kBlockRows;
    constexpr int BK              = Schedule::kBlockK;
    constexpr int S               = Schedule::kStages;
    constexpr int kOutRowsPerCta  = SwiGlu ? (BR / 2) : BR;
    constexpr int kActStageBytes  = Schedule::kActStageBytes;
    constexpr int kWStride        = Schedule::kWStride;
    constexpr int kWStageBytes    = Schedule::kWStageBytes;
    constexpr int kScaleStageSize = Schedule::kScaleStageBytes;

    const int out_rows      = SwiGlu ? (operands.rows / 2) : operands.rows;
    const int row_tiles     = div_up(out_rows, kOutRowsPerCta);
    const int tok_tiles     = div_up(operands.tokens, BT);
    int row_tile, token_tile;
    mxfp6_grouped_coordinates(static_cast<int>(blockIdx.x), row_tiles, tok_tiles, row_tile, token_tile);
    const int out_row_begin = row_tile * kOutRowsPerCta;
    const int tok_begin     = token_tile * BT;
    const int k             = operands.k;
    const int tiles_k       = (k + BK - 1) / BK;
    const int row_bytes     = (k >> 2) * 3;
    const int total_grps    = k >> 5;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row   = warp % Schedule::kWarpsRows;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* act_smem   = smem_raw;
    auto* w_smem     = act_smem + S * kActStageBytes;
    auto* scale_smem = w_smem + S * kWStageBytes;

    pdl::wait_for_dependencies();
    const auto* act_x = pdl::after_wait_restrict(operands.x);

    const auto global_weight_row = [&](int local_r) -> int {
        if constexpr (SwiGlu) {
            return (local_r < BR / 2) ? (out_row_begin + local_r) : (out_rows + out_row_begin + (local_r - BR / 2));
        } else {
            return out_row_begin + local_r;
        }
    };

    const auto issue_stage = [&](int kt, int stage) {
        if (kt < tiles_k) {
            auto* act_dst    = act_smem + stage * kActStageBytes;
            auto* w_dst      = w_smem + stage * kWStageBytes;
            auto* s_dst      = scale_smem + stage * kScaleStageSize;
            const int k_base = kt * BK;

            constexpr int kActCopies = BT * (BK / 8);
            for (int task = tid; task < kActCopies; task += Schedule::kThreads) {
                const int local_t = task >> 3;
                const int seg     = task & 7;
                const int token   = tok_begin + local_t;
                const int kk      = k_base + seg * 8;
                const bool valid  = (FullTokens || token < operands.tokens) && (kk < k);
                void* dst         = act_dst + local_t * 128 + ((seg ^ (local_t & 7)) << 4);
                const void* src   = valid ? (act_x + static_cast<std::int64_t>(token) * k + kk) : act_x;
                mxfp6_cp_async_16(dst, src, valid);
            }

            constexpr int kScaleCopies = (BR / 16) * 2;
            for (int st = tid; st < kScaleCopies; st += Schedule::kThreads) {
                const int rt     = st >> 1;
                const int g_off  = st & 1;
                const int g_idx  = kt * 2 + g_off;
                const int w_row0 = global_weight_row(rt * 16);
                const bool valid = (w_row0 < operands.rows) && (g_idx < total_grps);
                void* dst        = s_dst + st * 16;
                const void* src  = valid ? (operands.scales +
                                            (static_cast<std::int64_t>(w_row0 >> 4) * total_grps + g_idx) * 16)
                                         : operands.scales;
                mxfp6_cp_async_16(dst, src, valid);
            }

            const int packed_off = kt * 48;
            if constexpr (Aligned16) {
                // 4 lanes per row (sub = 0, 1, 2 active -> 3 x 16B = 48B coalesced cp.async per row).
                constexpr int kWeightTasks = BR * 4;
                for (int task = tid; task < kWeightTasks; task += Schedule::kThreads) {
                    const int local_r = task >> 2;
                    const int sub     = task & 3;
                    if (sub < 3) {
                        const int row    = global_weight_row(local_r);
                        const bool valid = row < operands.rows;
                        void* dst        = w_dst + local_r * kWStride + sub * 16;
                        const void* src  = valid ? (operands.codes + static_cast<std::int64_t>(row) * row_bytes +
                                                    packed_off + sub * 16)
                                                 : operands.codes;
                        mxfp6_cp_async_16(dst, src, valid);
                    }
                }
            } else {
                // K % 64 == 32 tail shapes: row_bytes is 8-byte aligned (multiple of 24B).
                const int valid_u2 = (k_base + 64 <= k) ? 6 : 3;
                constexpr int kWeightU2Tasks = BR * 8;
                for (int task = tid; task < kWeightU2Tasks; task += Schedule::kThreads) {
                    const int local_r = task >> 3;
                    const int sub     = task & 7;
                    if (sub < 6) {
                        const int row = global_weight_row(local_r);
                        uint2 val{0U, 0U};
                        if (row < operands.rows && sub < valid_u2) {
                            const auto* ptr = reinterpret_cast<const uint2*>(
                                operands.codes + static_cast<std::int64_t>(row) * row_bytes + packed_off);
                            val = load_ldg<uint2>(ptr + sub);
                        }
                        *reinterpret_cast<uint2*>(w_dst + local_r * kWStride + sub * 8) = val;
                    }
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int a_matrix     = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_byte       = (a_matrix >> 1) * 16;
    const int b_row_offset = lane >> 2;
    const int g0           = (lane >> 1) & 1;
    const int pair_shift   = (lane & 1) * 12;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};

#pragma unroll
    for (int s = 0; s < S - 1; ++s) { issue_stage(s, s); }
    if constexpr (S == 3) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

#pragma unroll 1
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int cur     = kt % S;
        const int preload = (kt + S - 1) % S;
        issue_stage(kt + S - 1, preload);

        const auto* act_stage   = act_smem + cur * kActStageBytes;
        const auto* w_stage     = w_smem + cur * kWStageBytes;
        const auto* scale_stage = scale_smem + cur * kScaleStageSize;
        const int k_base        = kt * BK;

#pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            if (Aligned16 || (k_base + k_step * 16 < k)) {
                unsigned a[Schedule::kMmaTokens][4];
#pragma unroll
                for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                    const int t_row   = warp_token * Schedule::kWarpTokens + mt * 16 + a_row_offset;
                    const int logical = k_step * 32 + a_byte;
                    ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                smem_addr(act_stage + t_row * 128 + (logical ^ ((t_row & 7) << 4))));
                }
                unsigned b[Schedule::kMmaRows][2];
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    int w_row;
                    if constexpr (SwiGlu) {
                        constexpr int kHalfMma  = Schedule::kMmaRows / 2;
                        constexpr int kHalfWarp = Schedule::kWarpRows / 2;
                        w_row = (mr >= kHalfMma ? (BR / 2) : 0) + warp_row * kHalfWarp +
                                (mr % kHalfMma) * 8 + b_row_offset;
                    } else {
                        w_row = warp_row * Schedule::kWarpRows + mr * 8 + b_row_offset;
                    }
                    const auto* base32 =
                        reinterpret_cast<const std::uint32_t*>(w_stage + w_row * kWStride + k_step * 12);
                    const unsigned w0       = base32[0];
                    const unsigned w1       = base32[1];
                    const unsigned w2       = base32[2];
                    const unsigned bits24_0 = g0 ? ((w0 >> 24) | (w1 << 8)) : w0;
                    const unsigned bits24_1 = g0 ? (w2 >> 8) : ((w1 >> 16) | (w2 << 16));
                    const unsigned pair0    = (bits24_0 >> pair_shift) & 0xFFFU;
                    const unsigned pair1    = (bits24_1 >> pair_shift) & 0xFFFU;
                    const unsigned scale    = mxfp8_scale_bf16x2(
                        scale_stage[(w_row >> 4) * 32 + (k_step >> 1) * 16 + (w_row & 15)]);
                    b[mr][0] = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair0, scale);
                    b[mr][1] = mxfp6_pair12_to_scaled_bf16x2<IsE3M2>(pair1, scale);
                }
#pragma unroll
                for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
#pragma unroll
                    for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                        mma_bf16(accumulators[mt][mr][0], accumulators[mt][mr][1], accumulators[mt][mr][2],
                                 accumulators[mt][mr][3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[mr][0],
                                 b[mr][1]);
                    }
                }
            }
        }

        if (kt + 1 < tiles_k) {
            if constexpr (S == 3) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    pdl::trigger_dependents();
    mxfp6_store_a16_tile<Schedule, FullTokens, SwiGlu>(output, reinterpret_cast<__nv_bfloat16*>(smem_raw),
                                                       accumulators, out_row_begin, tok_begin, out_rows,
                                                       operands.tokens, warp, lane);
}

// -----------------------------------------------------------------------------
// High-throughput Native sm_121a mxf8f6f4 MMA (BT=64, BR=128, BK=128, Stages=2, 256 threads)
// -----------------------------------------------------------------------------
template <bool IsE3M2, bool FullTokens, bool SwiGlu, class Output>
__global__ __launch_bounds__(256, 2) void mxfp6_a8_mma_kernel(Mxfp6A8Operands operands, Output output) {
    using Schedule               = Mxfp6A16T64R128S2;
    constexpr int BT             = 64;
    constexpr int BR             = 128;
    constexpr int BK             = 128;
    constexpr int S              = 2;
    constexpr int kOutRowsPerCta = SwiGlu ? (BR / 2) : BR;
    constexpr int kActStageBytes = BT * BK; // 8192 B
    constexpr int kWStageBytes   = BR * BK; // 16384 B

    const int out_rows      = SwiGlu ? (operands.rows / 2) : operands.rows;
    const int row_tiles     = div_up(out_rows, kOutRowsPerCta);
    const int tok_tiles     = div_up(operands.tokens, BT);
    int row_tile, token_tile;
    mxfp6_grouped_coordinates(static_cast<int>(blockIdx.x), row_tiles, tok_tiles, row_tile, token_tile);
    const int out_row_begin = row_tile * kOutRowsPerCta;
    const int tok_begin     = token_tile * BT;
    const int k             = operands.k;
    const int tiles_k       = k / BK;
    const int row_bytes     = (k >> 2) * 3;
    const int total_grps    = k >> 5;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_token = warp >> 2;
    const int warp_row   = warp & 3;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* act_smem = smem_raw;
    auto* w_smem   = act_smem + S * kActStageBytes;

    pdl::wait_for_dependencies();
    const auto* act_x    = pdl::after_wait_restrict(operands.x);
    const auto* x_scales = pdl::after_wait_restrict(operands.x_block_scales);

    const auto global_weight_row = [&](int local_r) -> int {
        if constexpr (SwiGlu) {
            return (local_r < BR / 2) ? (out_row_begin + local_r) : (out_rows + out_row_begin + (local_r - BR / 2));
        } else {
            return out_row_begin + local_r;
        }
    };

    const auto issue_async_stage = [&](int kt, int stage, uint4 (&pw)[3]) {
        auto* act_dst    = act_smem + stage * kActStageBytes;
        const int k_base = kt * BK;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int task    = tid + iter * 256;
            const int local_t = task >> 3;
            const int seg     = task & 7;
            const int token   = tok_begin + local_t;
            const bool valid  = FullTokens || token < operands.tokens;
            void* dst         = act_dst + local_t * 128 + ((seg ^ (local_t & 7)) << 4);
            const void* src   = valid ? (act_x + static_cast<std::int64_t>(token) * k + k_base + seg * 16) : act_x;
            mxfp6_cp_async_16(dst, src, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // Vectorized 16B global weight loads: 256 threads = 128 rows x 2 halves (48B = 3 uint4 per half-row).
        const int local_r    = tid >> 1;
        const int half       = tid & 1;
        const int row        = global_weight_row(local_r);
        const int packed_off = kt * 96 + half * 48;
        if (row < operands.rows) {
            const auto* ptr = reinterpret_cast<const uint4*>(
                operands.codes + static_cast<std::int64_t>(row) * row_bytes + packed_off);
            pw[0] = load_ldg<uint4>(ptr + 0);
            pw[1] = load_ldg<uint4>(ptr + 1);
            pw[2] = load_ldg<uint4>(ptr + 2);
        } else {
            pw[0] = pw[1] = pw[2] = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    const auto commit_weights_stage = [&](int stage, const uint4 (&pw)[3]) {
        auto* w_dst       = w_smem + stage * kWStageBytes;
        const int local_r = tid >> 1;
        const int half    = tid & 1;
        const unsigned w[12] = {pw[0].x, pw[0].y, pw[0].z, pw[0].w, pw[1].x, pw[1].y,
                                pw[1].z, pw[1].w, pw[2].x, pw[2].y, pw[2].z, pw[2].w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int chunk   = half * 4 + c;
            const unsigned a0 = w[c * 3 + 0];
            const unsigned a1 = w[c * 3 + 1];
            const unsigned a2 = w[c * 3 + 2];
            const unsigned u0 = mxfp6_unpack4_to_u32(a0);
            const unsigned u1 = mxfp6_unpack4_to_u32((a0 >> 24) | (a1 << 8));
            const unsigned u2 = mxfp6_unpack4_to_u32((a1 >> 16) | (a2 << 16));
            const unsigned u3 = mxfp6_unpack4_to_u32(a2 >> 8);
            *reinterpret_cast<uint4*>(w_dst + local_r * 128 + ((chunk ^ (local_r & 7)) << 4)) =
                make_uint4(u0, u1, u2, u3);
        }
    };

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int scale_token   = warp_token * 32 + (((lane & 1) << 3) | (lane >> 2));

    float accumulators[2][4][4] = {};
    uint4 cur_pw[3];
    uint4 next_pw[3];

    issue_async_stage(0, 0, cur_pw);
    commit_weights_stage(0, cur_pw);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

#pragma unroll 1
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < tiles_k) { issue_async_stage(kt + 1, nxt, next_pw); }

        unsigned scale_a[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t = tok_begin + scale_token + mt * 16;
            scale_a[mt] = (FullTokens || t < operands.tokens)
                              ? x_scales[static_cast<std::int64_t>(kt) * operands.x_scale_stride + t]
                              : 0x7F7F7F7FU;
        }
        unsigned scale_b[4];
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
            int local_r;
            if constexpr (SwiGlu) {
                local_r = (mr >= 2 ? 64 : 0) + warp_row * 16 + (mr & 1) * 8 + (lane >> 2);
            } else {
                local_r = warp_row * 32 + mr * 8 + (lane >> 2);
            }
            const int row = global_weight_row(local_r);
            if (row < operands.rows) {
                const std::uint8_t* groups =
                    operands.weight_block_scales +
                    (static_cast<std::size_t>(row >> 4) * total_grps + static_cast<std::size_t>(kt) * 4) * 16 +
                    (row & 15);
                scale_b[mr] = static_cast<unsigned>(__ldg(groups)) |
                              (static_cast<unsigned>(__ldg(groups + 16)) << 8) |
                              (static_cast<unsigned>(__ldg(groups + 32)) << 16) |
                              (static_cast<unsigned>(__ldg(groups + 48)) << 24);
            } else {
                scale_b[mr] = 0x7F7F7F7FU;
            }
        }

        const auto* act_stage = act_smem + cur * kActStageBytes;
        const auto* w_stage   = w_smem + cur * kWStageBytes;

        auto step = [&](auto k_step_tag) {
            constexpr int KStep = decltype(k_step_tag)::value;
            unsigned a[2][4];
            unsigned b[4][2];
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                int row;
                if constexpr (SwiGlu) {
                    row = (mr >= 2 ? 64 : 0) + warp_row * 16 + (mr & 1) * 8 + b_row_offset;
                } else {
                    row = warp_row * 32 + mr * 8 + b_row_offset;
                }
                const int logical_byte  = KStep * 32 + b_column_byte;
                const int physical_byte = logical_byte ^ ((row & 7) << 4);
                ldmatrix_x2(b[mr][0], b[mr][1], smem_addr(w_stage + row * BK + physical_byte));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int row           = warp_token * 32 + mt * 16 + a_row_offset;
                const int logical_byte  = KStep * 32 + a_column_byte;
                const int physical_byte = logical_byte ^ ((row & 7) << 4);
                ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], smem_addr(act_stage + row * BK + physical_byte));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    mma_mxfp6_e4m3_block_scaled<IsE3M2, KStep, KStep>(
                        accumulators[mt][mr][0], accumulators[mt][mr][1], accumulators[mt][mr][2],
                        accumulators[mt][mr][3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[mr][0], b[mr][1],
                        scale_a[mt], scale_b[mr]);
                }
            }
        };
        step(std::integral_constant<int, 0>{});
        step(std::integral_constant<int, 1>{});
        step(std::integral_constant<int, 2>{});
        step(std::integral_constant<int, 3>{});

        if (kt + 1 < tiles_k) {
            commit_weights_stage(nxt, next_pw);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    pdl::trigger_dependents();
    mxfp6_store_a16_tile<Schedule, FullTokens, SwiGlu>(output, reinterpret_cast<__nv_bfloat16*>(smem_raw),
                                                       accumulators, out_row_begin, tok_begin, out_rows,
                                                       operands.tokens, warp, lane);
}

} // namespace infernix::ops::detail
