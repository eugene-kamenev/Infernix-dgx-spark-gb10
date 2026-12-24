// SPDX-License-Identifier: Apache-2.0
//
// Tiered 3-bit Hot + 1.008-bit Cold Hadamard-32 Pass-1 + Exact BF16/Q8 Top-128 Refinement LM-Head.
// Adapted from ALDRISE Engine's Apache-2.0 tiered Hadamard-32 LM-head kernels for Blackwell
// (sm_120a / sm_121a), extended to quantize and rescore both BF16 and RowSplit Q8_G32_FP16 heads.

#include "infernix/ops/tiered_lm_head.h"
#include "ops/screened_head/screened_head_launch.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kMaxHidden    = 3072;
constexpr int kCtaGrid      = 240;
constexpr int kMaxChunkCols = 24;

enum class TieredHeadKind : int { Bf16 = 0, Q8 = 1, Fp8 = 2 };

inline void require(bool cond, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string("tiered_lm_head: ") + msg); }
}

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t b) {
    __nv_fp8_e4m3 f;
    memcpy(&f, &b, 1);
    return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t encode_fp8_e4m3_nonneg(float x) {
    __nv_fp8_e4m3 f = __nv_fp8_e4m3(fminf(fmaxf(x, 0.0f), 448.0f));
    uint8_t b       = 0u;
    memcpy(&b, &f, 1);
    return b;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                     uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off)); }
    return v;
}

__device__ __forceinline__ float had32_warp(float x, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, x, s);
        x       = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.17677669529663688f; // 1 / sqrt(32)
}

// Optimal Gaussian Lloyd-Max 3-bit sign-magnitude levels.
__device__ __forceinline__ float decode_u3_lm(uint32_t q) {
    float a = (q & 1u) ? 0.75601f : 0.24509f;
    float b = (q & 1u) ? 2.15195f : 1.34391f;
    float w = (q & 2u) ? b : a;
    return (q & 4u) ? -w : w;
}

__device__ __forceinline__ uint32_t quant_u3_lm(float x, float& dq_out) {
    const uint32_t sgn = (x < 0.0f) ? 4u : 0u;
    const float a      = fabsf(x);
    uint32_t mag;
    if (a < 0.50055f)
        mag = 0u;
    else if (a < 1.04996f)
        mag = 1u;
    else if (a < 1.74793f)
        mag = 2u;
    else
        mag = 3u;
    const uint32_t q = sgn | mag;
    dq_out           = decode_u3_lm(q);
    return q;
}

__device__ __forceinline__ void init_lm3_lut_h2(__half2 sLUT[64], int tid) {
    if (tid < 64) { sLUT[tid] = __floats2half2_rn(decode_u3_lm(tid & 7u), decode_u3_lm((tid >> 3) & 7u)); }
}

__device__ __forceinline__ void unpack16_u3_lut_lo(uint32_t u0, uint32_t u1, const __half2* __restrict__ sLUT,
                                                   __half2 wh[8]) {
    wh[0] = sLUT[u0 & 63u];
    wh[1] = sLUT[(u0 >> 6) & 63u];
    wh[2] = sLUT[(u0 >> 12) & 63u];
    wh[3] = sLUT[(u0 >> 18) & 63u];
    wh[4] = sLUT[(u0 >> 24) & 63u];
    wh[5] = sLUT[u1 & 63u];
    wh[6] = sLUT[(u1 >> 6) & 63u];
    wh[7] = sLUT[(u1 >> 12) & 63u];
}

__device__ __forceinline__ void unpack16_u3_lut_hi(uint32_t u0, uint32_t u1, uint32_t u2,
                                                   const __half2* __restrict__ sLUT, __half2 wh[8]) {
    wh[0]        = sLUT[(u1 >> 18) & 63u];
    wh[1]        = sLUT[(u1 >> 24) & 63u];
    wh[2]        = sLUT[u2 & 63u];
    wh[3]        = sLUT[(u2 >> 6) & 63u];
    wh[4]        = sLUT[(u2 >> 12) & 63u];
    wh[5]        = sLUT[(u2 >> 18) & 63u];
    wh[6]        = sLUT[(u2 >> 24) & 63u];
    uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
    uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
    wh[7]        = sLUT[q30 | (q31 << 3)];
}

__device__ __forceinline__ uint32_t u1_pair_h2_u32(uint32_t w16, int shift) {
    const uint32_t b2 = (w16 >> shift);
    return 0x3C003C00u | ((b2 & 1u) << 15) | ((b2 & 2u) << 30);
}

__device__ __forceinline__ void store16_u1_sW(uint32_t w16, __half2* sW_row, int sw_lane) {
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(u1_pair_h2_u32(w16, 0), u1_pair_h2_u32(w16, 2), u1_pair_h2_u32(w16, 4), u1_pair_h2_u32(w16, 6));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        u1_pair_h2_u32(w16, 8), u1_pair_h2_u32(w16, 10), u1_pair_h2_u32(w16, 12), u1_pair_h2_u32(w16, 14));
}

__device__ __forceinline__ uint64_t pack_max_val_id(float val, uint32_t id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    // Lower id wins ties: store ~id in low 32 bits? Keep exact id in low 32 bits for direct unpack.
    return (static_cast<uint64_t>(ord) << 32) | id;
}

__device__ __forceinline__ float unpack_max_val(uint64_t pkt) {
    const uint32_t ord  = static_cast<uint32_t>(pkt >> 32);
    const uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint64_t warp_bitonic_desc32(uint64_t val, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, val, j);
            bool dir       = ((lane & k) == 0);
            bool lo        = ((lane & j) == 0);
            bool take_max  = (dir == lo);
            val            = take_max ? (val >= other ? val : other) : (val <= other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_merge_top32_desc(uint64_t a, uint64_t b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t v     = (a >= b_rev) ? a : b_rev;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        bool lo    = ((lane & j) == 0);
        v          = lo ? (v >= o ? v : o) : (v <= o ? v : o);
    }
    return v;
}

__device__ __forceinline__ void warp_split_desc32(uint64_t& a, uint64_t& b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t top32 = (a >= b_rev) ? a : b_rev;
    uint64_t bot32 = (a >= b_rev) ? b_rev : a;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o_t = __shfl_xor_sync(0xffffffffu, top32, j);
        uint64_t o_b = __shfl_xor_sync(0xffffffffu, bot32, j);
        bool lo_lane = ((lane & j) == 0);
        top32        = lo_lane ? (top32 >= o_t ? top32 : o_t) : (top32 <= o_t ? top32 : o_t);
        bot32        = lo_lane ? (bot32 >= o_b ? bot32 : o_b) : (bot32 <= o_b ? bot32 : o_b);
    }
    a = top32;
    b = bot32;
}

__device__ __forceinline__ void warp_merge_top128_desc(uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3,
                                                       uint64_t inc, int lane) {
    warp_split_desc32(r0, inc, lane);
    warp_split_desc32(r1, inc, lane);
    warp_split_desc32(r2, inc, lane);
    r3 = warp_merge_top32_desc(r3, inc, lane);
}

// ============================================================================
// Load-time GPU quantizers (supports both BF16 and RowSplit Q8_G32_FP16 heads)
// ============================================================================

__global__ void init_tiered_ids_kernel(int32_t* hot_ids, int hot_rows, int32_t* cold_ids, int cold_rows,
                                       int valid_rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < hot_rows) { hot_ids[i] = i; }
    if (i < cold_rows) {
        const int gid = hot_rows + i;
        cold_ids[i]   = (gid < valid_rows) ? gid : -1;
    }
}

template <int kHidden, TieredHeadKind Kind>
__device__ __forceinline__ float load_head_elem(const bf16* bf16_head, const int8_t* q8_codes,
                                                const __half* q8_scales, const uint8_t* fp8_codes,
                                                const bf16* fp8_scales, int padded_k, int64_t gid,
                                                int g, int lane) {
    if constexpr (Kind == TieredHeadKind::Q8) {
        const float sc = __half2float(q8_scales[gid * (padded_k / 32) + g]);
        return static_cast<float>(q8_codes[gid * padded_k + g * 32 + lane]) * sc;
    } else if constexpr (Kind == TieredHeadKind::Fp8) {
        const float sc = __bfloat162float(fp8_scales[gid]);
        return decode_fp8_e4m3(fp8_codes[gid * kHidden + g * 32 + lane]) * sc;
    } else {
        return __bfloat162float(bf16_head[gid * kHidden + g * 32 + lane]);
    }
}

template <int kHidden, TieredHeadKind Kind>
__global__ void hot_amax_kernel(const bf16* __restrict__ bf16_head, const int8_t* __restrict__ q8_codes,
                                const __half* __restrict__ q8_scales, const uint8_t* __restrict__ fp8_codes,
                                const bf16* __restrict__ fp8_scales, int padded_k,
                                const int32_t* __restrict__ hot_ids, uint32_t* __restrict__ out_amax_bits,
                                int hot_total) {
    constexpr int kGroups = kHidden / 32;
    const int r           = static_cast<int>(blockIdx.x);
    if (r >= hot_total) return;
    const int lane    = static_cast<int>(threadIdx.x);
    const int64_t gid = hot_ids[r];
    float am          = 0.0f;
#pragma unroll 4
    for (int g = 0; g < kGroups; ++g) {
        float v = load_head_elem<kHidden, Kind>(bf16_head, q8_codes, q8_scales, fp8_codes, fp8_scales,
                                                padded_k, gid, g, lane);
        float h = had32_warp(v, lane);
        am      = fmaxf(am, fabsf(h));
    }
    am = warp_max(am);
    if (lane == 0 && isfinite(am) && am > 0.0f) { atomicMax(out_amax_bits, __float_as_uint(am)); }
}

template <int kHidden, TieredHeadKind Kind>
__global__ void quant_hot_3bit_kernel(const bf16* __restrict__ bf16_head, const int8_t* __restrict__ q8_codes,
                                      const __half* __restrict__ q8_scales,
                                      const uint8_t* __restrict__ fp8_codes,
                                      const bf16* __restrict__ fp8_scales, int padded_k,
                                      const int32_t* __restrict__ hot_ids, uint4* __restrict__ dst_q3,
                                      uint32_t* __restrict__ dst_s3, float* __restrict__ dst_radius,
                                      int hot_total, float ws2_3b) {
    constexpr int kSuperGroups = kHidden / 128;
    const int r                = static_cast<int>(blockIdx.x);
    if (r >= hot_total) return;
    const int lane        = static_cast<int>(threadIdx.x);
    const int64_t gid     = hot_ids[r];
    const int n_blk       = r >> 5;
    const int row_lane    = r & 31;
    static constexpr float kMults[9] = {0.55f, 0.65f, 0.74f, 0.82f, 0.90f, 0.96f, 1.02f, 1.10f, 1.20f};

    __shared__ uint32_t s_q[32];
    float row_err2  = 0.0f;
    float row_norm2 = 0.0f;

    for (int sg = 0; sg < kSuperGroups; ++sg) {
        uint32_t words[12];
        uint32_t sc_pack = 0u;
        for (int g4 = 0; g4 < 4; ++g4) {
            float v = load_head_elem<kHidden, Kind>(bf16_head, q8_codes, q8_scales, fp8_codes,
                                                    fp8_scales, padded_k, gid, sg * 4 + g4, lane);
            float h      = had32_warp(v, lane);
            float g_amax = warp_max(fabsf(h));

            uint8_t best_sfp8 = 0u;
            uint32_t best_q   = 0u;
            if (g_amax > 1e-20f) {
                const float base_s = g_amax / (2.15195f * ws2_3b);
                float best_err     = 1e30f;
                best_sfp8          = encode_fp8_e4m3_nonneg(base_s);
                uint8_t prev_sfp8  = 255u;
                for (int mi = 0; mi < 9; ++mi) {
                    const uint8_t s_fp8 = encode_fp8_e4m3_nonneg(base_s * kMults[mi]);
                    if (mi > 0 && s_fp8 == prev_sfp8) continue;
                    prev_sfp8         = s_fp8;
                    const float eff_s = decode_fp8_e4m3(s_fp8) * ws2_3b;
                    if (eff_s <= 1e-20f) continue;
                    float dq          = 0.0f;
                    const uint32_t q  = quant_u3_lm(h / eff_s, dq);
                    const float d     = h - dq * eff_s;
                    const float err   = warp_sum(d * d);
                    if (err < best_err) {
                        best_err  = err;
                        best_sfp8 = s_fp8;
                        best_q    = q;
                    }
                }
            }
            const float eff_s = decode_fp8_e4m3(best_sfp8) * ws2_3b;
            const float h_hat = (eff_s > 0.0f) ? (decode_u3_lm(best_q) * eff_s) : 0.0f;
            const float diff  = h - h_hat;
            row_err2 += diff * diff;
            row_norm2 += h * h;

            s_q[lane] = best_q;
            __syncwarp();
            if (lane == 0) {
                sc_pack |= static_cast<uint32_t>(best_sfp8) << (8 * g4);
                uint32_t a = 0u, b = 0u, c = 0u;
#pragma unroll
                for (int j = 0; j < 10; ++j) {
                    a |= (s_q[j] & 7u) << (3 * j);
                    b |= (s_q[10 + j] & 7u) << (3 * j);
                    c |= (s_q[20 + j] & 7u) << (3 * j);
                }
                a |= (s_q[30] & 3u) << 30;
                b |= (s_q[31] & 3u) << 30;
                c |= ((s_q[30] >> 2) & 1u) << 30;
                c |= ((s_q[31] >> 2) & 1u) << 31;
                words[g4 * 3 + 0] = a;
                words[g4 * 3 + 1] = b;
                words[g4 * 3 + 2] = c;
            }
            __syncwarp();
        }
        if (lane == 0) {
            const int64_t q_base              = (static_cast<int64_t>(n_blk) * kSuperGroups + sg) * 96;
            dst_q3[q_base + 0 * 32 + row_lane] = make_uint4(words[0], words[1], words[2], words[3]);
            dst_q3[q_base + 1 * 32 + row_lane] = make_uint4(words[4], words[5], words[6], words[7]);
            dst_q3[q_base + 2 * 32 + row_lane] = make_uint4(words[8], words[9], words[10], words[11]);
            dst_s3[(static_cast<int64_t>(n_blk) * kSuperGroups + sg) * 32 + row_lane] = sc_pack;
        }
    }
    row_err2  = warp_sum(row_err2);
    row_norm2 = warp_sum(row_norm2);
    if (lane == 0 && dst_radius != nullptr) {
        dst_radius[gid] = sqrtf(fmaxf(row_err2, 1e-6f * row_norm2)) * 1.0001f;
    }
}

template <int kHidden, TieredHeadKind Kind>
__global__ void quant_cold_1bit_kernel(const bf16* __restrict__ bf16_head, const int8_t* __restrict__ q8_codes,
                                       const __half* __restrict__ q8_scales,
                                       const uint8_t* __restrict__ fp8_codes,
                                       const bf16* __restrict__ fp8_scales, int padded_k,
                                       const int32_t* __restrict__ cold_ids, uint4* __restrict__ dst_q1,
                                       __half* __restrict__ dst_rs1, float* __restrict__ dst_radius,
                                       int cold_rows) {
    constexpr int kSuperGroups = kHidden / 128;
    const int r                = static_cast<int>(blockIdx.x);
    if (r >= cold_rows) return;
    const int lane     = static_cast<int>(threadIdx.x);
    const int32_t gid  = cold_ids[r];
    const int n_blk    = r >> 5;
    const int row_lane = r & 31;
    if (gid < 0) {
        if (lane == 0) {
            for (int sg = 0; sg < kSuperGroups; ++sg) {
                dst_q1[(static_cast<int64_t>(n_blk) * kSuperGroups + sg) * 32 + row_lane] =
                    make_uint4(0u, 0u, 0u, 0u);
            }
            dst_rs1[r] = __float2half(0.0f);
        }
        return;
    }

    float sum_sq  = 0.0f;
    float sum_abs = 0.0f;
    for (int sg = 0; sg < kSuperGroups; ++sg) {
        uint32_t words[4];
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            float v = load_head_elem<kHidden, Kind>(bf16_head, q8_codes, q8_scales, fp8_codes,
                                                    fp8_scales, padded_k, gid, sg * 4 + g4, lane);
            float h   = had32_warp(v, lane);
            sum_sq   += h * h;
            sum_abs  += fabsf(h);
            words[g4] = __ballot_sync(0xffffffffu, h < 0.0f);
        }
        if (lane == 0) {
            dst_q1[(static_cast<int64_t>(n_blk) * kSuperGroups + sg) * 32 + row_lane] =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
    sum_sq  = warp_sum(sum_sq);
    sum_abs = warp_sum(sum_abs);
    if (lane == 0) {
        const float rs    = (sum_abs > 1e-12f) ? (sum_sq / sum_abs) : 0.0f;
        const __half rs_h = __float2half(rs);
        dst_rs1[r]        = rs_h;
        if (dst_radius != nullptr) {
            const float rs_q = __half2float(rs_h);
            const float err2 = sum_sq - 2.0f * rs_q * sum_abs + static_cast<float>(kHidden) * rs_q * rs_q;
            dst_radius[gid]  = sqrtf(fmaxf(err2, 1e-6f * sum_sq)) * 1.0001f;
        }
    }
}

// ============================================================================
// Runtime Pass-1: Had-32 pre-rot + 240-CTA TC Top-32 + Top-128 merge
// ============================================================================

template <int kHidden>
__global__ void had32_prerot_kernel(const bf16* __restrict__ X, __half2* __restrict__ X_had_h2,
                                    float* __restrict__ X_sc, int M) {
    constexpr int kGroupsPerWarp = (kHidden / 32) / 8;
    constexpr int kHalf2Stride   = kHidden / 2;
    const int m                  = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const bf16* col = X + static_cast<int64_t>(m) * kHidden;
    float hv[kGroupsPerWarp];
    float am = 0.0f;
#pragma unroll
    for (int p = 0; p < kGroupsPerWarp; ++p) {
        int g   = wid * kGroupsPerWarp + p;
        float v = __bfloat162float(col[g * 32 + lane]);
        float h = had32_warp(v, lane);
        hv[p]   = h;
        am      = fmaxf(am, fabsf(h));
    }
    am = warp_max(am);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); }
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0]    = sc;
            X_sc[m]  = sc;
        }
    }
    __syncthreads();
    const float inv = 1.0f / sw[0];
    __half2* dst    = X_had_h2 + static_cast<int64_t>(m) * kHalf2Stride;
#pragma unroll
    for (int p = 0; p < kGroupsPerWarp; ++p) {
        int g         = wid * kGroupsPerWarp + p;
        float vs      = hv[p] * inv;
        float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) { dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner); }
    }
}

template <int kHidden, int M_TILES>
__device__ __forceinline__ void run_tiered_tc_top32(const __half2* __restrict__ X_had_h2,
                                                    const float* __restrict__ X_sc, const uint4* __restrict__ W_q3_hot,
                                                    const uint32_t* __restrict__ W_s3_hot,
                                                    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
                                                    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
                                                    const int32_t* __restrict__ W_cold_ids,
                                                    uint64_t* __restrict__ cta_top32, int M, int V_r) {
    constexpr int kSuperGroups = kHidden / 128;
    constexpr int kHalf2Stride = kHidden / 2;
    const int tid             = static_cast<int>(threadIdx.x);
    const int wid             = tid >> 5;
    const int lane            = tid & 31;
    const int eff_hot         = (W_q3_hot != nullptr) ? min(hot_total, V_r) : 0;
    const int hot_total_vblk  = eff_hot >> 5;
    const int hot_total_tiles = (hot_total_vblk + 3) >> 2;
    const int cold_rows       = max(0, V_r - eff_hot);
    const int cold_vblk       = cold_rows >> 5;
    const int cold_tiles      = (cold_vblk + 3) >> 2;

    constexpr int SX_M     = M_TILES * 8;
    constexpr int kXStages = (M_TILES == 1) ? 2 : 1;
    __shared__ __half2 sLUT3[64];
    __shared__ __half2 s_W[4][32][8];
    __shared__ __half2 s_X[kXStages][SX_M][64];
    __shared__ uint64_t s_cta_top[SX_M][32];
    __shared__ uint64_t s_inc[4][32];
    __shared__ uint64_t s_min_top[SX_M];

    init_lm3_lut_h2(sLUT3, tid);
    for (int m = wid; m < SX_M; m += 4) s_cta_top[m][lane] = 0ULL;
    if (tid < SX_M) s_min_top[tid] = 0ULL;
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r    = lane & 15;
    const int ld_c    = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r    = lane & 7;
    const int xb_c0   = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r   = lane >> 2;
    const int t4      = lane & 3;
    float* my_out     = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto flush_top32 = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt, float r0_0,
                           float r0_1, float r0_2, float r0_3, float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0;
        my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2;
        my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0;
        my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2;
        my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
#pragma unroll 1
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m        = m_base + ml;
            const float xsc    = X_sc[m];
            const uint64_t pkt = valid_w ? pack_max_val_id(my_out[ml * 32 + lane] * row_sc * xsc, vocab_gid) : 0ULL;
            if (!__syncthreads_or(pkt > s_min_top[m])) continue;
            s_inc[wid][lane] = warp_bitonic_desc32(pkt, lane);
            __syncthreads();
            if (wid == 0) {
                uint64_t top = s_cta_top[m][lane];
                top          = warp_merge_top32_desc(top, s_inc[0][lane], lane);
                top          = warp_merge_top32_desc(top, s_inc[1][lane], lane);
                top          = warp_merge_top32_desc(top, s_inc[2][lane], lane);
                top          = warp_merge_top32_desc(top, s_inc[3][lane], lane);
                s_cta_top[m][lane] = top;
                if (lane == 31) s_min_top[m] = top;
            }
            __syncthreads();
        }
    };

    // Tier 1: Hot rows in 3-bit Lloyd-Max Had-32
#pragma unroll 1
    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < hot_total_tiles; t_idx += kCtaGrid) {
        const int h_vblk   = t_idx * 4 + wid;
        const bool valid_w = (h_vblk < hot_total_vblk);
        const int64_t qb   = static_cast<int64_t>(h_vblk) * kSuperGroups * 3 * 32;
        const int64_t sb   = static_cast<int64_t>(h_vblk) * kSuperGroups * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

#pragma unroll 1
        for (int sg = 0; sg < kSuperGroups; ++sg) {
            const int stg = (kXStages == 2) ? (sg & 1) : 0;
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
            uint32_t sp = 0u;
            if (valid_w) {
                const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
                q0                 = ld_cs_u4(W_q3_hot + qoff + 0 * 32);
                q1                 = ld_cs_u4(W_q3_hot + qoff + 1 * 32);
                q2                 = ld_cs_u4(W_q3_hot + qoff + 2 * 32);
                sp                 = ld_cs_u32(W_s3_hot + sb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m      = idx >> 4;
                int g4     = (idx >> 2) & 3;
                int c4     = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv   = (m < M)
                                 ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * kHalf2Stride +
                                                                sg * 64 + g4 * 16)[c4]
                                 : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[stg][m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if (g4 == 0) {
                        u0 = q0.x;
                        u1 = q0.y;
                        u2 = q0.z;
                    } else if (g4 == 1) {
                        u0 = q0.w;
                        u1 = q1.x;
                        u2 = q1.y;
                    } else if (g4 == 2) {
                        u0 = q1.z;
                        u1 = q1.w;
                        u2 = q2.x;
                    } else {
                        u0 = q2.y;
                        u1 = q2.z;
                        u2 = q2.w;
                    }
                    const __half2 sc =
                        __float2half2_rn(decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] =
                            *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] =
                            *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[stg][xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[stg][8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[stg][16 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] =
                            *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] =
                            *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[stg][xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[stg][8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[stg][16 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                }
            }
            if constexpr (kXStages == 1) { __syncthreads(); }
        }
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]) : 0u;
        flush_top32(vgid, valid_w, ws2_3b, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) {
                __syncthreads();
                flush_top32(vgid, valid_w, ws2_3b, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            }
        }
        if constexpr (M_TILES >= 3) {
            if (M > 16) {
                __syncthreads();
                flush_top32(vgid, valid_w, ws2_3b, 16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
            }
        }
        __syncthreads();
    }

    // Tier 2: Cold rows in unbiased 1.008-bit Had-32
    const int c_start = (static_cast<int>(blockIdx.x) + (hot_total_tiles % kCtaGrid)) % kCtaGrid;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += kCtaGrid) {
        const int c_vblk   = t_idx * 4 + wid;
        const bool valid_w = (c_vblk < cold_vblk);
        const int64_t qb   = static_cast<int64_t>(c_vblk) * kSuperGroups * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

#pragma unroll 1
        for (int sg = 0; sg < kSuperGroups; ++sg) {
            const int stg = (kXStages == 2) ? (sg & 1) : 0;
            uint4 q0 = make_uint4(0, 0, 0, 0);
            if (valid_w) { q0 = ld_cs_u4(W_q1 + qb + static_cast<int64_t>(sg) * 32 + lane); }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m      = idx >> 4;
                int g4     = (idx >> 2) & 3;
                int c4     = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv   = (m < M)
                                 ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * kHalf2Stride +
                                                                sg * 64 + g4 * 16)[c4]
                                 : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[stg][m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                    const int xoff   = g4 * 16;
                    {
                        store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[stg][xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[stg][8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[stg][16 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                    {
                        store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[stg][xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[stg][8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[stg][16 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2)
                            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3)
                            mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    }
                }
            }
            if constexpr (kXStages == 1) { __syncthreads(); }
        }
        const int c_row       = c_vblk * 32 + lane;
        const int32_t raw_gid = valid_w ? W_cold_ids[c_row] : -1;
        const bool row_valid  = valid_w && (raw_gid >= 0);
        const uint32_t vgid   = row_valid ? static_cast<uint32_t>(raw_gid) : 0u;
        const float row_sc    = row_valid ? __half2float(W_rs1[c_row]) : 0.0f;
        flush_top32(vgid, row_valid, row_sc, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) {
                __syncthreads();
                flush_top32(vgid, row_valid, row_sc, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            }
        }
        if constexpr (M_TILES >= 3) {
            if (M > 16) {
                __syncthreads();
                flush_top32(vgid, row_valid, row_sc, 16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
            }
        }
        __syncthreads();
    }

    for (int m = wid; m < M; m += 4) {
        const int64_t dst     = (static_cast<int64_t>(m) * kCtaGrid + static_cast<int64_t>(blockIdx.x)) * 32;
        cta_top32[dst + lane] = s_cta_top[m][lane];
    }
}

template <int kHidden>
__global__ void __launch_bounds__(128, 6)
tiered_tc_top32_m8(const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
                   const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
                   const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
                   const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
                   const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r) {
    run_tiered_tc_top32<kHidden, 1>(X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1,
                                    W_cold_ids, cta_top32, M, V_r);
}

template <int kHidden>
__global__ void __launch_bounds__(128, 6)
tiered_tc_top32_m16(const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
                    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
                    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
                    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
                    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r) {
    run_tiered_tc_top32<kHidden, 2>(X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1,
                                    W_cold_ids, cta_top32, M, V_r);
}

template <int kHidden>
__global__ void __launch_bounds__(128, 5)
tiered_tc_top32_m24(const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
                    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
                    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
                    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
                    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r) {
    run_tiered_tc_top32<kHidden, 3>(X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1,
                                    W_cold_ids, cta_top32, M, V_r);
}

__global__ void merge_top128_compact_kernel(const uint64_t* __restrict__ cta_top32, int32_t* __restrict__ out_ids,
                                            int32_t* __restrict__ out_counts, int M, int cap, int max_kept,
                                            int min_ranks, float margin, ScreenedHeadCounters* counters) {
    constexpr int kBlocksPerWarp = kCtaGrid / 8; // 30
    const int m                  = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * kCtaGrid * 32;

    __shared__ uint64_t s_w[8][4][32];
    __shared__ int s_valid[8];
    __shared__ int s_within[8];
    __shared__ float s_threshold;
    __shared__ int s_kept;

    uint64_t r0  = cta_top32[base + (wid * kBlocksPerWarp + 0) * 32 + lane];
    uint64_t r1  = 0ULL, r2 = 0ULL, r3 = 0ULL;
    int my_valid = (r0 != 0ULL) ? 1 : 0;
#pragma unroll 1
    for (int blk = 1; blk < kBlocksPerWarp; ++blk) {
        const uint64_t inc = cta_top32[base + (wid * kBlocksPerWarp + blk) * 32 + lane];
        if (inc != 0ULL) { ++my_valid; }
        warp_merge_top128_desc(r0, r1, r2, r3, inc, lane);
    }
    if (counters != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { my_valid += __shfl_xor_sync(0xffffffffu, my_valid, off); }
        if (lane == 0) { s_valid[wid] = my_valid; }
    }
    s_w[wid][0][lane] = r0;
    s_w[wid][1][lane] = r1;
    s_w[wid][2][lane] = r2;
    s_w[wid][3][lane] = r3;
    __syncthreads();
    if (wid < 4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 4][k][lane], lane); }
        s_w[wid][0][lane] = r0;
        s_w[wid][1][lane] = r1;
        s_w[wid][2][lane] = r2;
        s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid < 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 2][k][lane], lane); }
        s_w[wid][0][lane] = r0;
        s_w[wid][1][lane] = r1;
        s_w[wid][2][lane] = r2;
        s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { warp_merge_top128_desc(r0, r1, r2, r3, s_w[1][k][lane], lane); }
        const uint64_t top_pkt = __shfl_sync(0xffffffffu, r0, 0);
        const float top_score  = (top_pkt != 0ULL) ? unpack_max_val(top_pkt) : -CUDART_INF_F;
        const float threshold  = top_score - margin;
        const bool v0 = (r0 != 0ULL), v1 = (r1 != 0ULL), v2 = (r2 != 0ULL), v3 = (r3 != 0ULL);
        int w128 = (v0 && unpack_max_val(r0) >= threshold ? 1 : 0) +
                   (v1 && unpack_max_val(r1) >= threshold ? 1 : 0) +
                   (v2 && unpack_max_val(r2) >= threshold ? 1 : 0) +
                   (v3 && unpack_max_val(r3) >= threshold ? 1 : 0);
        int n128 = (v0 ? 1 : 0) + (v1 ? 1 : 0) + (v2 ? 1 : 0) + (v3 ? 1 : 0);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w128 += __shfl_xor_sync(0xffffffffu, w128, off);
            n128 += __shfl_xor_sync(0xffffffffu, n128, off);
        }
        const int kept         = min(min(max(w128, min_ranks), max_kept), n128);
        const int32_t first_id = (top_pkt != 0ULL) ? static_cast<int32_t>(top_pkt & 0xFFFFFFFFull) : 0;
        int32_t* col_ids       = out_ids + static_cast<int64_t>(m) * cap;
        if (lane < cap) { col_ids[lane] = (lane < kept) ? static_cast<int32_t>(r0 & 0xFFFFFFFFull) : first_id; }
        if (32 + lane < cap) {
            col_ids[32 + lane] = (32 + lane < kept) ? static_cast<int32_t>(r1 & 0xFFFFFFFFull) : first_id;
        }
        if (64 + lane < cap) {
            col_ids[64 + lane] = (64 + lane < kept) ? static_cast<int32_t>(r2 & 0xFFFFFFFFull) : first_id;
        }
        if (96 + lane < cap) {
            col_ids[96 + lane] = (96 + lane < kept) ? static_cast<int32_t>(r3 & 0xFFFFFFFFull) : first_id;
        }
        for (int i = 128 + lane; i < cap; i += 32) { col_ids[i] = first_id; }
        if (lane == 0) {
            out_counts[m] = kept;
            if (counters != nullptr) {
                s_threshold = threshold;
                s_kept      = kept;
            }
        }
    }
    if (counters != nullptr) {
        __syncthreads();
        const float thresh = s_threshold;
        int my_within      = 0;
        for (int i = tid; i < kCtaGrid * 32; i += 256) {
            const uint64_t pkt = cta_top32[base + i];
            if (pkt != 0ULL && unpack_max_val(pkt) >= thresh) { ++my_within; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { my_within += __shfl_xor_sync(0xffffffffu, my_within, off); }
        if (lane == 0) { s_within[wid] = my_within; }
        __syncthreads();
        if (tid == 0) {
            int total_valid  = 0;
            int total_within = 0;
            for (int w = 0; w < 8; ++w) {
                total_valid += s_valid[w];
                total_within += s_within[w];
            }
            const int kept_val  = s_kept;
            const int by_cap    = max(total_within - kept_val, 0);
            const int by_margin = max(total_valid - max(total_within, kept_val), 0);
            atomicAdd(&counters->columns, 1ULL);
            atomicAdd(&counters->list_candidates, static_cast<unsigned long long>(total_valid));
            atomicAdd(&counters->rescored, static_cast<unsigned long long>(kept_val));
            if (by_margin > 0) { atomicAdd(&counters->margin_dropped, static_cast<unsigned long long>(by_margin)); }
            if (by_cap > 0) { atomicAdd(&counters->cap_dropped, static_cast<unsigned long long>(by_cap)); }
        }
    }
}

constexpr int kAuditThreads = 512;
constexpr int kAuditWarps   = kAuditThreads / 32;

__device__ __forceinline__ bool audit_ranks_above(float v, int r, float w, int s) {
    return v > w || (v == w && r < s);
}

__global__ void __launch_bounds__(kAuditThreads)
tiered_compact_audit_kernel(const float* __restrict__ exact_logits, const float* __restrict__ screened_logits,
                            const int32_t* __restrict__ ids, const int32_t* __restrict__ counts, int vocab_rows,
                            int valid_rows, int stride, ScreenedHeadCounters* counters) {
    __shared__ float s_val[kAuditWarps];
    __shared__ int s_row[kAuditWarps];
    __shared__ int s_found;

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int column = static_cast<int>(blockIdx.x);

    const float* col_exact = exact_logits + static_cast<std::size_t>(column) * vocab_rows;
    float best_v           = -CUDART_INF_F;
    int best_r             = INT_MAX;
    for (int r = tid; r < valid_rows; r += kAuditThreads) {
        const float v = __ldcg(col_exact + r);
        if (audit_ranks_above(v, r, best_v, best_r)) {
            best_v = v;
            best_r = r;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int orow = __shfl_xor_sync(0xffffffffu, best_r, offset);
        if (audit_ranks_above(ov, orow, best_v, best_r)) {
            best_v = ov;
            best_r = orow;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_row[warp] = best_r;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = lane < kAuditWarps ? s_val[lane] : -CUDART_INF_F;
        best_r = lane < kAuditWarps ? s_row[lane] : INT_MAX;
#pragma unroll
        for (int offset = kAuditWarps / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int orow = __shfl_xor_sync(0xffffffffu, best_r, offset);
            if (audit_ranks_above(ov, orow, best_v, best_r)) {
                best_v = ov;
                best_r = orow;
            }
        }
        if (lane == 0) { s_row[0] = best_r; }
    }
    __syncthreads();
    const int exact_best_row = s_row[0];

    if (tid == 0) { s_found = 0; }
    __syncthreads();
    const int count         = counts[column];
    const int32_t* entries  = ids + static_cast<std::size_t>(column) * stride;
    const float* scores     = screened_logits + static_cast<std::size_t>(column) * stride;
    best_v                  = -CUDART_INF_F;
    best_r                  = INT_MAX;
    for (int i = tid; i < count; i += kAuditThreads) {
        const int row = entries[i];
        if (row == exact_best_row) { s_found = 1; }
        const float v = scores[i];
        if (audit_ranks_above(v, row, best_v, best_r)) {
            best_v = v;
            best_r = row;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int orow = __shfl_xor_sync(0xffffffffu, best_r, offset);
        if (audit_ranks_above(ov, orow, best_v, best_r)) {
            best_v = ov;
            best_r = orow;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_row[warp] = best_r;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = lane < kAuditWarps ? s_val[lane] : -CUDART_INF_F;
        best_r = lane < kAuditWarps ? s_row[lane] : INT_MAX;
#pragma unroll
        for (int offset = kAuditWarps / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int orow = __shfl_xor_sync(0xffffffffu, best_r, offset);
            if (audit_ranks_above(ov, orow, best_v, best_r)) {
                best_v = ov;
                best_r = orow;
            }
        }
        if (lane == 0) { s_row[0] = best_r; }
    }
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&counters->audited_columns, 1ULL);
        if (s_found == 0) { atomicAdd(&counters->candidate_misses, 1ULL); }
        if (s_row[0] != exact_best_row) { atomicAdd(&counters->top1_mismatches, 1ULL); }
    }
}

void validate_tiered_policy(const ScreenedHeadPolicy& policy) {
    require(std::isfinite(policy.margin) && policy.margin >= 0.0F, "margin must be finite and non-negative");
    require(policy.rescored >= 32 && policy.rescored <= 256 && policy.rescored % 32 == 0,
            "rescored rows must be a multiple of 32 in [32, 256]");
    require(policy.counters == nullptr ||
                reinterpret_cast<std::uintptr_t>(policy.counters) % alignof(unsigned long long) == 0,
            "counters must be 8-byte aligned");
    require(policy.audit_exact_logits == nullptr ||
                (policy.counters != nullptr &&
                 reinterpret_cast<std::uintptr_t>(policy.audit_exact_logits) % alignof(float) == 0),
            "audit_exact_logits requires non-null counters and 4-byte alignment");
}

// Exact Q8_G32_FP16 rescore of the top-out_k candidates per column (4 warps/CTA for 48-SM GB10
// concurrency; L1-cached x_col via __ldg, streaming weights via __ldcs).
template <int kHidden>
__global__ void __launch_bounds__(128)
q8_compact_rescore_kernel(const bf16* __restrict__ X, const int8_t* __restrict__ codes,
                          const __half* __restrict__ scales, int padded_k, int columns, int cap, int out_k,
                          const int32_t* __restrict__ ids, const int32_t* __restrict__ counts,
                          float* __restrict__ out_logits) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int col  = e / out_k;
    const int idx  = e % out_k;
    if (col >= columns || idx >= __ldcg(counts + col)) return;

    const int64_t slot = static_cast<int64_t>(col) * cap + idx;
    const int64_t row  = static_cast<int64_t>(__ldcg(ids + slot));
    const bf16* x_col  = X + static_cast<int64_t>(col) * kHidden;
    const auto* w      = reinterpret_cast<const uint2*>(codes + row * padded_k);
    const __half* srow = scales + row * (padded_k / 32);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / 8 / 32; ++i) {
        const int chunk    = lane + 32 * i;
        const uint2 packed = __ldcs(w + chunk);
        const float scale  = __half2float(__ldcs(srow + chunk / 4));
        const uint4 xp     = __ldg(reinterpret_cast<const uint4*>(x_col + chunk * 8));
        const bf16* xv     = reinterpret_cast<const bf16*>(&xp);
        const auto* wv     = reinterpret_cast<const int8_t*>(&packed);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { wf[j] = static_cast<float>(wv[j]) * scale; }
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum = fmaf(wf[j], __bfloat162float(xv[j]), sum); }
    }
    sum = warp_sum(sum);
    if (lane == 0) { out_logits[slot] = sum; }
}

// Exact FP8_E4M3FN_ROW_BF16 rescore of the top-out_k candidates per column (4 warps/CTA for 48-SM
// GB10 concurrency; L1-cached x_col via __ldg, streaming weights via __ldcs).
template <int kHidden>
__global__ void __launch_bounds__(128)
fp8_compact_rescore_kernel(const bf16* __restrict__ X, const uint8_t* __restrict__ codes,
                           const bf16* __restrict__ row_scales, int columns, int cap, int out_k,
                           const int32_t* __restrict__ ids, const int32_t* __restrict__ counts,
                           float* __restrict__ out_logits) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e    = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int col  = e / out_k;
    const int idx  = e % out_k;
    if (col >= columns || idx >= __ldcg(counts + col)) return;

    const int64_t slot = static_cast<int64_t>(col) * cap + idx;
    const int64_t row  = static_cast<int64_t>(__ldcg(ids + slot));
    const bf16* x_col  = X + static_cast<int64_t>(col) * kHidden;
    const auto* w_row  = reinterpret_cast<const uint4*>(codes + row * kHidden);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / 16 / 32; ++i) {
        const int chunk    = lane + 32 * i;
        const uint4 wv     = __ldcs(w_row + chunk);
        const uint4 xl     = __ldg(reinterpret_cast<const uint4*>(x_col + chunk * 16 + 0));
        const uint4 xh     = __ldg(reinterpret_cast<const uint4*>(x_col + chunk * 16 + 8));
        const uint8_t* wb  = reinterpret_cast<const uint8_t*>(&wv);
        const bf16* x_lo   = reinterpret_cast<const bf16*>(&xl);
        const bf16* x_hi   = reinterpret_cast<const bf16*>(&xh);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum = fmaf(decode_fp8_e4m3(wb[j]), __bfloat162float(x_lo[j]), sum);
            sum = fmaf(decode_fp8_e4m3(wb[j + 8]), __bfloat162float(x_hi[j]), sum);
        }
    }
    sum = warp_sum(sum) * __bfloat162float(__ldcs(row_scales + row));
    if (lane == 0) { out_logits[slot] = sum; }
}

template <class Fn>
void with_tiered_hidden(int hidden, Fn&& fn) {
    if (hidden == 2048) {
        fn(std::integral_constant<int, 2048>{});
    } else if (hidden == 3072) {
        fn(std::integral_constant<int, 3072>{});
    } else {
        throw std::invalid_argument("tiered_lm_head: only hidden_size in {2048, 3072} is supported");
    }
}

} // namespace

TieredLmHeadWeights build_tiered_lm_head(const Tensor& bf16_head, const Weight& q8_head, std::int32_t valid_rows,
                                         cudaStream_t stream, std::int32_t hot_rows_cap,
                                         const std::int32_t* custom_order) {
    const bool is_quant = q8_head.qdata != nullptr;
    const bool is_bf16  = bf16_head.data != nullptr;
    require(is_quant != is_bf16, "exactly one of bf16_head or quant head must be provided");

    TieredHeadKind kind     = TieredHeadKind::Bf16;
    std::int32_t vocab_rows = 0;
    std::int32_t hidden     = 0;
    std::int32_t padded_k   = 0;
    if (is_quant) {
        if (q8_head.qtype == QType::Q8_G32_FP16 && q8_head.layout == QuantLayout::RowSplit) {
            kind     = TieredHeadKind::Q8;
            padded_k = static_cast<std::int32_t>(q8_head.padded_shape[1]);
        } else if (q8_head.qtype == QType::FP8_E4M3FN_ROW_BF16 && q8_head.scales != nullptr) {
            kind     = TieredHeadKind::Fp8;
            padded_k = static_cast<std::int32_t>(q8_head.k);
        } else {
            throw std::invalid_argument(
                "tiered_lm_head: quant head must be RowSplit Q8_G32_FP16 or FP8_E4M3FN_ROW_BF16");
        }
        vocab_rows = static_cast<std::int32_t>(q8_head.n);
        hidden     = static_cast<std::int32_t>(q8_head.k);
    } else {
        require(bf16_head.dtype == DType::BF16 && bf16_head.is_contiguous(), "bf16_head must be contiguous BF16");
        hidden     = static_cast<std::int32_t>(bf16_head.ne[0]);
        vocab_rows = static_cast<std::int32_t>(bf16_head.ne[1]);
        padded_k   = hidden;
    }
    require(hidden == 2048 || hidden == 3072, "only hidden_size in {2048, 3072} is supported");
    require(valid_rows >= kTieredLmHeadTopK && valid_rows <= vocab_rows, "invalid valid_rows");

    const std::size_t super_groups = static_cast<std::size_t>(hidden / 128);
    TieredLmHeadWeights out;
    out.vocab_rows  = vocab_rows;
    out.valid_rows  = valid_rows;
    out.hidden      = hidden;
    out.hot_rows       = std::max<std::int32_t>(0, std::min<std::int32_t>(hot_rows_cap, valid_rows) & ~31);
    out.cold_rows      = ((valid_rows - out.hot_rows) + 31) & ~31;
    out.padded_rows    = out.hot_rows + out.cold_rows;
    out.custom_ordered = (custom_order != nullptr);

    if (out.hot_rows > 0) {
        out.w_q3_hot = DeviceBuffer(static_cast<std::size_t>(out.hot_rows / 32) * super_groups *
                                    3ULL * 32ULL * sizeof(uint4));
        out.w_s3_hot = DeviceBuffer(static_cast<std::size_t>(out.hot_rows / 32) * super_groups *
                                    32ULL * sizeof(uint32_t));
        out.w_hot_ids = DeviceBuffer(static_cast<std::size_t>(out.hot_rows) * sizeof(int32_t));
    }
    if (out.cold_rows > 0) {
        out.w_q1_cold = DeviceBuffer(static_cast<std::size_t>(out.cold_rows / 32) * super_groups *
                                     32ULL * sizeof(uint4));
        out.w_rs1_cold = DeviceBuffer(static_cast<std::size_t>(out.cold_rows) * sizeof(__half));
        out.w_cold_ids = DeviceBuffer(static_cast<std::size_t>(out.cold_rows) * sizeof(int32_t));
    }
    out.row_radius = DeviceBuffer(static_cast<std::size_t>(out.valid_rows) * sizeof(float));

    if (custom_order != nullptr) {
        if (out.hot_rows > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out.w_hot_ids.p, custom_order,
                                       static_cast<std::size_t>(out.hot_rows) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        if (out.cold_rows > 0) {
            std::vector<int32_t> h_cold(static_cast<std::size_t>(out.cold_rows), -1);
            const std::int32_t live_cold = valid_rows - out.hot_rows;
            std::memcpy(h_cold.data(), custom_order + out.hot_rows,
                        static_cast<std::size_t>(live_cold) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(out.w_cold_ids.p, h_cold.data(),
                                       h_cold.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    } else {
        const int max_ids = std::max(out.hot_rows, out.cold_rows);
        if (max_ids > 0) {
            init_tiered_ids_kernel<<<(max_ids + 255) / 256, 256, 0, stream>>>(
                static_cast<int32_t*>(out.w_hot_ids.p), out.hot_rows, static_cast<int32_t*>(out.w_cold_ids.p),
                out.cold_rows, out.valid_rows);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    const bf16* bf16_ptr     = (kind == TieredHeadKind::Bf16) ? static_cast<const bf16*>(bf16_head.data) : nullptr;
    const int8_t* q8_codes   = (kind == TieredHeadKind::Q8) ? static_cast<const int8_t*>(q8_head.qdata) : nullptr;
    const __half* q8_scales  = (kind == TieredHeadKind::Q8) ? static_cast<const __half*>(q8_head.scales) : nullptr;
    const uint8_t* fp8_codes = (kind == TieredHeadKind::Fp8) ? static_cast<const uint8_t*>(q8_head.qdata) : nullptr;
    const bf16* fp8_scales   = (kind == TieredHeadKind::Fp8) ? static_cast<const bf16*>(q8_head.scales) : nullptr;

    auto dispatch_build = [&]<int H>(std::integral_constant<int, H>) {
        auto run_kind = [&]<TieredHeadKind K>() {
            if (out.hot_rows > 0) {
                DeviceBuffer amax_buf(sizeof(uint32_t));
                CUDA_CHECK(cudaMemsetAsync(amax_buf.p, 0, sizeof(uint32_t), stream));
                hot_amax_kernel<H, K><<<out.hot_rows, 32, 0, stream>>>(
                    bf16_ptr, q8_codes, q8_scales, fp8_codes, fp8_scales, padded_k,
                    static_cast<const int32_t*>(out.w_hot_ids.p), static_cast<uint32_t*>(amax_buf.p),
                    out.hot_rows);
                CUDA_CHECK(cudaGetLastError());

                uint32_t amax_bits = 0u;
                CUDA_CHECK(cudaMemcpyAsync(&amax_bits, amax_buf.p, sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                float max_amax = 0.0f;
                std::memcpy(&max_amax, &amax_bits, sizeof(float));
                out.ws2_3b = (max_amax > 1e-12f) ? (max_amax / (2.15195f * 448.0f)) : 1e-6f;

                quant_hot_3bit_kernel<H, K><<<out.hot_rows, 32, 0, stream>>>(
                    bf16_ptr, q8_codes, q8_scales, fp8_codes, fp8_scales, padded_k,
                    static_cast<const int32_t*>(out.w_hot_ids.p), static_cast<uint4*>(out.w_q3_hot.p),
                    static_cast<uint32_t*>(out.w_s3_hot.p), static_cast<float*>(out.row_radius.p),
                    out.hot_rows, out.ws2_3b);
                CUDA_CHECK(cudaGetLastError());
            }
            if (out.cold_rows > 0) {
                quant_cold_1bit_kernel<H, K><<<out.cold_rows, 32, 0, stream>>>(
                    bf16_ptr, q8_codes, q8_scales, fp8_codes, fp8_scales, padded_k,
                    static_cast<const int32_t*>(out.w_cold_ids.p), static_cast<uint4*>(out.w_q1_cold.p),
                    static_cast<__half*>(out.w_rs1_cold.p), static_cast<float*>(out.row_radius.p),
                    out.cold_rows);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (kind == TieredHeadKind::Bf16) {
            run_kind.template operator()<TieredHeadKind::Bf16>();
        } else if (kind == TieredHeadKind::Q8) {
            run_kind.template operator()<TieredHeadKind::Q8>();
        } else {
            run_kind.template operator()<TieredHeadKind::Fp8>();
        }
    };
    with_tiered_hidden(hidden, dispatch_build);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

std::size_t tiered_lm_head_workspace_bytes(std::int32_t max_columns) {
    require(max_columns >= 1 && max_columns <= kScreenedHeadMaxColumns, "max_columns must be in [1, 64]");
    const auto align256 = [](std::size_t n) noexcept { return (n + 255ULL) & ~255ULL; };
    const std::size_t m = static_cast<std::size_t>(std::min(max_columns, kMaxChunkCols));
    return align256(m * static_cast<std::size_t>(kMaxHidden / 2) * sizeof(__half2)) +
           align256(m * sizeof(float)) +
           align256(m * static_cast<std::size_t>(kCtaGrid) * 32ULL * sizeof(uint64_t)) +
           align256(static_cast<std::size_t>(max_columns) * 64ULL * 8ULL) +
           align256(static_cast<std::size_t>(max_columns) * 4ULL) + 4096ULL;
}

void tiered_lm_head_compact(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                            const TieredLmHeadWeights& tiered, const ScreenedHeadPolicy& policy, Tensor& ids,
                            Tensor& logits, Tensor& counts, WorkspaceArena& work, cudaStream_t stream,
                            std::int32_t max_scan_rows) {
    validate_tiered_policy(policy);
    require(tiered.valid(), "tiered weights not initialized");
    const std::int32_t hidden = tiered.hidden;
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] == hidden &&
                x.ne[1] >= 1 && x.ne[1] <= kScreenedHeadMaxColumns,
            "x must be contiguous BF16 [hidden, T] with T in [1, 64]");
    const bool is_quant = q8_head.qdata != nullptr;
    const bool is_bf16  = bf16_head.data != nullptr;
    require(is_quant != is_bf16, "exactly one of bf16_head or quant head must be provided");
    const bool is_fp8 = is_quant && q8_head.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const bool is_q8  = is_quant && q8_head.qtype == QType::Q8_G32_FP16;
    require(is_bf16 || is_q8 || is_fp8, "unsupported head weight type");

    const std::int32_t T         = static_cast<std::int32_t>(x.ne[1]);
    const std::int32_t cap       = static_cast<std::int32_t>(ids.ne[0]);
    const std::int32_t out_k     = std::min({cap, policy.rescored, kTieredLmHeadTopK});
    const std::int32_t min_ranks = std::min<std::int32_t>(is_fp8 ? 4 : 2, tiered.valid_rows);
    require(cap >= 32 && ids.ne[1] == T && logits.ne[0] == cap && logits.ne[1] == T && counts.ne[0] == T,
            "ids/logits must be [cap >= 32, T] and counts [T]");

    auto scope          = work.scope();
    const int chunk_max = std::min(T, kMaxChunkCols);
    auto* x_had_h2      = static_cast<__half2*>(
        work.alloc_bytes(static_cast<std::size_t>(chunk_max) * static_cast<std::size_t>(hidden / 2) *
                         sizeof(__half2))
            .data);
    auto* x_sc = static_cast<float*>(work.alloc_bytes(static_cast<std::size_t>(chunk_max) * sizeof(float)).data);
    auto* cta_top32 = static_cast<uint64_t*>(
        work.alloc_bytes(static_cast<std::size_t>(chunk_max) * kCtaGrid * 32ULL * sizeof(uint64_t)).data);

    const auto* w_q3_hot   = tiered.hot_rows > 0 ? static_cast<const uint4*>(tiered.w_q3_hot.p) : nullptr;
    const auto* w_s3_hot   = tiered.hot_rows > 0 ? static_cast<const uint32_t*>(tiered.w_s3_hot.p) : nullptr;
    const auto* w_hot_ids  = tiered.hot_rows > 0 ? static_cast<const int32_t*>(tiered.w_hot_ids.p) : nullptr;
    const auto* w_q1_cold  = tiered.cold_rows > 0 ? static_cast<const uint4*>(tiered.w_q1_cold.p) : nullptr;
    const auto* w_rs1_cold = tiered.cold_rows > 0 ? static_cast<const __half*>(tiered.w_rs1_cold.p) : nullptr;
    const auto* w_cold_ids = tiered.cold_rows > 0 ? static_cast<const int32_t*>(tiered.w_cold_ids.p) : nullptr;

    const auto* x_base  = static_cast<const bf16*>(x.data);
    auto* ids_base      = static_cast<int32_t*>(ids.data);
    auto* counts_base   = static_cast<int32_t*>(counts.data);

    require(max_scan_rows == 0 || max_scan_rows >= kTieredLmHeadTopK,
            "max_scan_rows must be 0 or >= kTieredLmHeadTopK");
    const int scan_rows =
        (max_scan_rows >= kTieredLmHeadTopK)
            ? static_cast<int>(std::min<std::int64_t>(
                  tiered.padded_rows, (static_cast<std::int64_t>(max_scan_rows) + 31) & ~31LL))
            : tiered.padded_rows;

    with_tiered_hidden(hidden, [&]<int H>(std::integral_constant<int, H>) {
        for (int col0 = 0; col0 < T; col0 += kMaxChunkCols) {
            const int M = std::min(kMaxChunkCols, T - col0);
            had32_prerot_kernel<H><<<M, 256, 0, stream>>>(
                x_base + static_cast<int64_t>(col0) * H, x_had_h2, x_sc, M);
            CUDA_CHECK(cudaGetLastError());

            if (M <= 8) {
                tiered_tc_top32_m8<H><<<kCtaGrid, 128, 0, stream>>>(
                    x_had_h2, x_sc, w_q3_hot, w_s3_hot, w_hot_ids, tiered.hot_rows, tiered.ws2_3b,
                    w_q1_cold, w_rs1_cold, w_cold_ids, cta_top32, M, scan_rows);
            } else if (M <= 16) {
                tiered_tc_top32_m16<H><<<kCtaGrid, 128, 0, stream>>>(
                    x_had_h2, x_sc, w_q3_hot, w_s3_hot, w_hot_ids, tiered.hot_rows, tiered.ws2_3b,
                    w_q1_cold, w_rs1_cold, w_cold_ids, cta_top32, M, scan_rows);
            } else {
                tiered_tc_top32_m24<H><<<kCtaGrid, 128, 0, stream>>>(
                    x_had_h2, x_sc, w_q3_hot, w_s3_hot, w_hot_ids, tiered.hot_rows, tiered.ws2_3b,
                    w_q1_cold, w_rs1_cold, w_cold_ids, cta_top32, M, scan_rows);
            }
            CUDA_CHECK(cudaGetLastError());

            merge_top128_compact_kernel<<<M, 256, 0, stream>>>(
                cta_top32, ids_base + static_cast<int64_t>(col0) * cap, counts_base + col0, M, cap,
                out_k, min_ranks, policy.margin, policy.counters);
            CUDA_CHECK(cudaGetLastError());
        }

        // Pass-2: exact rescore of the top-out_k candidates per column (4 warps/CTA).
        if (is_fp8) {
            const int total_warps = T * out_k;
            const int grid        = (total_warps + 3) / 4;
            fp8_compact_rescore_kernel<H><<<grid, 128, 0, stream>>>(
                x_base, static_cast<const uint8_t*>(q8_head.qdata),
                static_cast<const bf16*>(q8_head.scales), T, cap, out_k, ids_base, counts_base,
                static_cast<float*>(logits.data));
            CUDA_CHECK(cudaGetLastError());
        } else if (is_q8) {
            const int total_warps = T * out_k;
            const int grid        = (total_warps + 3) / 4;
            q8_compact_rescore_kernel<H><<<grid, 128, 0, stream>>>(
                x_base, static_cast<const int8_t*>(q8_head.qdata),
                static_cast<const __half*>(q8_head.scales), static_cast<int>(q8_head.padded_shape[1]),
                T, cap, out_k, ids_base, counts_base, static_cast<float*>(logits.data));
            CUDA_CHECK(cudaGetLastError());
        } else {
            detail::screened_head::bf16_rescore_compact(x, bf16_head.data, H, T, ids_base, counts_base,
                                                        cap, static_cast<float*>(logits.data), stream);
        }
    });
    if (policy.counters != nullptr && policy.audit_exact_logits != nullptr) {
        tiered_compact_audit_kernel<<<T, kAuditThreads, 0, stream>>>(
            policy.audit_exact_logits, static_cast<const float*>(logits.data), ids_base, counts_base,
            tiered.vocab_rows, tiered.valid_rows, cap, policy.counters);
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

__global__ __launch_bounds__(32) void argmax_from_compact_kernel(
    const int32_t* __restrict__ in_ids, const float* __restrict__ in_logits,
    const int32_t* __restrict__ counts, int T, int cap, int32_t* __restrict__ out_tokens,
    float* __restrict__ out_top_logprob) {
    const int col  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (col >= T) { return; }
    const int n           = counts[col];
    const int64_t in_base = static_cast<int64_t>(col) * cap;
    float best_sc         = -3.402823466e38f;
    int best_id           = 0x7fffffff;
    for (int i = lane; i < n; i += 32) {
        const float sc = in_logits[in_base + i];
        const int id   = in_ids[in_base + i];
        if (sc > best_sc || (sc == best_sc && id < best_id)) {
            best_sc = sc;
            best_id = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
        const int o_id   = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
            best_sc = o_sc;
            best_id = o_id;
        }
    }
    if (out_top_logprob != nullptr) {
        float sum_exp = 0.0f;
        for (int i = lane; i < n; i += 32) {
            sum_exp += __expf(in_logits[in_base + i] - best_sc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
        }
        if (lane == 0) {
            out_top_logprob[col] = (n > 0) ? -__logf(fmaxf(sum_exp, 1.0f)) : 0.0f;
        }
    }
    if (lane == 0) { out_tokens[col] = (best_id == 0x7fffffff) ? 0 : best_id; }
}

// One warp per column: reads 64 exact-rescored candidates (2 per lane) and extracts the exact
// descending Top-16 (ties broken by lower token id) into candidate_ids [16, T] and
// candidate_scores [16, T]. Zero shared memory, zero local stack spills.
__global__ __launch_bounds__(32) void sort_top16_from_compact_kernel(
    const int32_t* __restrict__ in_ids, const float* __restrict__ in_logits,
    const int32_t* __restrict__ counts, int T, int cap, int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores) {
    const int col  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (col >= T) { return; }
    const int n            = counts[col];
    const int64_t in_base  = static_cast<int64_t>(col) * cap;
    const int64_t out_base = static_cast<int64_t>(col) * 16;

    const int i0 = lane;
    const int i1 = lane + 32;
    int id0      = (i0 < n) ? in_ids[in_base + i0] : 0x7fffffff;
    float sc0    = (i0 < n) ? in_logits[in_base + i0] : -3.402823466e38f;
    int id1      = (i1 < n) ? in_ids[in_base + i1] : 0x7fffffff;
    float sc1    = (i1 < n) ? in_logits[in_base + i1] : -3.402823466e38f;

#pragma unroll 1
    for (int rank = 0; rank < 16; ++rank) {
        const bool pick1 = (sc1 > sc0) || (sc1 == sc0 && id1 < id0);
        float best_sc    = pick1 ? sc1 : sc0;
        int best_id      = pick1 ? id1 : id0;
        int best_slot    = pick1 ? i1 : i0;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            const int o_id   = __shfl_xor_sync(0xffffffffu, best_id, off);
            const int o_slot = __shfl_xor_sync(0xffffffffu, best_slot, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
                best_sc   = o_sc;
                best_id   = o_id;
                best_slot = o_slot;
            }
        }
        if (lane == 0) {
            out_ids[out_base + rank]    = best_id;
            out_scores[out_base + rank] = best_sc;
        }
        if (best_slot == i0) {
            sc0 = -3.402823466e38f;
            id0 = 0x7fffffff;
        } else if (best_slot == i1) {
            sc1 = -3.402823466e38f;
            id1 = 0x7fffffff;
        }
    }
}

// Same Top-16 descending sort over Top-64 exact-rescored candidates, subtracting the Top-64
// log-sum-exp so outputs are normalized log-probabilities (`<= 0`) with exact relative logit diffs.
__global__ __launch_bounds__(32) void sort_top16_logprobs_from_compact_kernel(
    const int32_t* __restrict__ in_ids, const float* __restrict__ in_logits,
    const int32_t* __restrict__ counts, int T, int cap, int32_t* __restrict__ out_ids,
    float* __restrict__ out_logprobs) {
    const int col  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (col >= T) { return; }
    const int n            = counts[col];
    const int64_t in_base  = static_cast<int64_t>(col) * cap;
    const int64_t out_base = static_cast<int64_t>(col) * 16;

    const int i0 = lane;
    const int i1 = lane + 32;
    int id0      = (i0 < n) ? in_ids[in_base + i0] : 0x7fffffff;
    float sc0    = (i0 < n) ? in_logits[in_base + i0] : -3.402823466e38f;
    int id1      = (i1 < n) ? in_ids[in_base + i1] : 0x7fffffff;
    float sc1    = (i1 < n) ? in_logits[in_base + i1] : -3.402823466e38f;

    float max_sc = fmaxf(sc0, sc1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_sc = fmaxf(max_sc, __shfl_xor_sync(0xffffffffu, max_sc, off));
    }
    float sum_exp = ((i0 < n) ? __expf(sc0 - max_sc) : 0.0f) +
                    ((i1 < n) ? __expf(sc1 - max_sc) : 0.0f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
    }
    const float log_sum = __logf(fmaxf(sum_exp, 1.0f));

#pragma unroll 1
    for (int rank = 0; rank < 16; ++rank) {
        const bool pick1 = (sc1 > sc0) || (sc1 == sc0 && id1 < id0);
        float best_sc    = pick1 ? sc1 : sc0;
        int best_id      = pick1 ? id1 : id0;
        int best_slot    = pick1 ? i1 : i0;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            const int o_id   = __shfl_xor_sync(0xffffffffu, best_id, off);
            const int o_slot = __shfl_xor_sync(0xffffffffu, best_slot, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
                best_sc   = o_sc;
                best_id   = o_id;
                best_slot = o_slot;
            }
        }
        if (lane == 0) {
            out_ids[out_base + rank]      = (best_id == 0x7fffffff) ? 0 : best_id;
            out_logprobs[out_base + rank] = fminf(0.0f, (best_sc - max_sc) - log_sum);
        }
        if (best_slot == i0) {
            sc0 = -3.402823466e38f;
            id0 = 0x7fffffff;
        } else if (best_slot == i1) {
            sc1 = -3.402823466e38f;
            id1 = 0x7fffffff;
        }
    }
}

} // namespace

void tiered_lm_head_topk(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                         const TieredLmHeadWeights& tiered, Tensor& candidate_ids,
                         Tensor& candidate_scores, WorkspaceArena& work, cudaStream_t stream,
                         std::int32_t max_scan_rows) {
    const std::int32_t T = static_cast<std::int32_t>(x.ne[1]);
    require(candidate_ids.dtype == DType::I32 && candidate_scores.dtype == DType::FP32 &&
                candidate_ids.ne[0] == 16 && candidate_ids.ne[1] == T &&
                candidate_scores.ne[0] == 16 && candidate_scores.ne[1] == T,
            "tiered_lm_head_topk: candidate_ids/scores must be [16, T]");
    constexpr std::int32_t kCap = 64;
    auto scope                  = work.scope();
    Tensor tmp_ids              = work.alloc(DType::I32, {kCap, T});
    Tensor tmp_logits           = work.alloc(DType::FP32, {kCap, T});
    Tensor tmp_counts           = work.alloc(DType::I32, {T});
    ScreenedHeadPolicy policy{.margin = std::numeric_limits<float>::max(), .rescored = kCap};
    tiered_lm_head_compact(x, bf16_head, q8_head, tiered, policy, tmp_ids, tmp_logits, tmp_counts, work, stream,
                           max_scan_rows);
    sort_top16_from_compact_kernel<<<T, 32, 0, stream>>>(
        static_cast<const int32_t*>(tmp_ids.data), static_cast<const float*>(tmp_logits.data),
        static_cast<const int32_t*>(tmp_counts.data), T, kCap,
        static_cast<int32_t*>(candidate_ids.data), static_cast<float*>(candidate_scores.data));
    CUDA_CHECK(cudaGetLastError());
}

void tiered_lm_head_top_logprobs(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                                 const TieredLmHeadWeights& tiered, Tensor& rows_out,
                                 Tensor& logprobs_out, WorkspaceArena& work, cudaStream_t stream,
                                 std::int32_t max_scan_rows) {
    const std::int32_t T = static_cast<std::int32_t>(x.ne[1]);
    require(rows_out.data != nullptr && logprobs_out.data != nullptr &&
                rows_out.is_contiguous() && logprobs_out.is_contiguous() &&
                rows_out.dtype == DType::I32 && logprobs_out.dtype == DType::FP32 &&
                rows_out.ne[0] == 16 && rows_out.ne[1] == T &&
                rows_out.ne[2] == 1 && rows_out.ne[3] == 1 &&
                logprobs_out.ne[0] == 16 && logprobs_out.ne[1] == T &&
                logprobs_out.ne[2] == 1 && logprobs_out.ne[3] == 1,
            "tiered_lm_head_top_logprobs: rows_out/logprobs_out must be contiguous [16, T]");
    constexpr std::int32_t kCap = 64;
    auto scope                  = work.scope();
    Tensor tmp_ids              = work.alloc(DType::I32, {kCap, T});
    Tensor tmp_logits           = work.alloc(DType::FP32, {kCap, T});
    Tensor tmp_counts           = work.alloc(DType::I32, {T});
    ScreenedHeadPolicy policy{.margin = std::numeric_limits<float>::max(), .rescored = kCap};
    tiered_lm_head_compact(x, bf16_head, q8_head, tiered, policy, tmp_ids, tmp_logits, tmp_counts,
                           work, stream, max_scan_rows);
    sort_top16_logprobs_from_compact_kernel<<<T, 32, 0, stream>>>(
        static_cast<const int32_t*>(tmp_ids.data), static_cast<const float*>(tmp_logits.data),
        static_cast<const int32_t*>(tmp_counts.data), T, kCap,
        static_cast<int32_t*>(rows_out.data), static_cast<float*>(logprobs_out.data));
    CUDA_CHECK(cudaGetLastError());
}

void tiered_lm_head_argmax(const Tensor& x, const Tensor& bf16_head, const Weight& q8_head,
                           const TieredLmHeadWeights& tiered, Tensor& token_out,
                           WorkspaceArena& work, cudaStream_t stream, Tensor* top_logprob_out,
                           std::int32_t max_scan_rows) {
    const std::int32_t T = static_cast<std::int32_t>(x.ne[1]);
    require(token_out.data != nullptr && token_out.dtype == DType::I32 &&
                token_out.is_contiguous() && token_out.ne[0] >= T,
            "tiered_lm_head_argmax: token_out must be contiguous I32 [>= T]");
    float* conf_ptr = nullptr;
    if (top_logprob_out != nullptr) {
        require(top_logprob_out->data != nullptr && top_logprob_out->dtype == DType::FP32 &&
                    top_logprob_out->is_contiguous() && top_logprob_out->ne[0] >= T,
                "tiered_lm_head_argmax: top_logprob_out must be contiguous FP32 [>= T]");
        conf_ptr = static_cast<float*>(top_logprob_out->data);
    }
    constexpr std::int32_t kCap = 64;
    auto scope                  = work.scope();
    Tensor tmp_ids              = work.alloc(DType::I32, {kCap, T});
    Tensor tmp_logits           = work.alloc(DType::FP32, {kCap, T});
    Tensor tmp_counts           = work.alloc(DType::I32, {T});
    ScreenedHeadPolicy policy{.margin = std::numeric_limits<float>::max(), .rescored = kCap};
    tiered_lm_head_compact(x, bf16_head, q8_head, tiered, policy, tmp_ids, tmp_logits, tmp_counts,
                           work, stream, max_scan_rows);
    argmax_from_compact_kernel<<<T, 32, 0, stream>>>(
        static_cast<const int32_t*>(tmp_ids.data), static_cast<const float*>(tmp_logits.data),
        static_cast<const int32_t*>(tmp_counts.data), T, kCap,
        static_cast<int32_t*>(token_out.data), conf_ptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
