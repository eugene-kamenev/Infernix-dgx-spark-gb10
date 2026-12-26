#include "infernix/ops/lossless_nemochonk.h"

#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/lossless/cr_math.cuh"
#include "ops/lossless/wide.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

// Zero-stack (STACK=0, LOCAL=0), zero-atomic exact lossless operations for NemoChonkForCausalLM.
// - Fast exact warp reductions use register I128 (63-binade dynamic range) + warp shuffles,
//   falling back to non-atomic single-lane __shared__ Wide<10> only on extreme binade gaps/NaN/Inf.
// - Routed MXFP4 MoE groups all K_top * T slots by expert on GPU into M_TILE=16 tiles so each
//   expert's weights are loaded once per 16 tokens with zero shared-memory atomics.

namespace infernix::ops {
namespace {

using lossless::add_i128;
using lossless::add_shifted_in_range;
using lossless::bf16_of_dd;
using lossless::cr_exp;
using lossless::cr_rsqrt;
using lossless::cr_sigmoid;
using lossless::cr_sigmoid_bf16;
using lossless::cr_silu;
using lossless::cr_softplus;
using lossless::cr_tanh;
using lossless::DD;
using lossless::dd_add;
using lossless::dd_div;
using lossless::dd_two_prod;
using lossless::I128;
using lossless::magnitude_i128;

void require(bool cond, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string("lossless nemochonk op: ") + msg); }
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// ------------------------------------------------------------------------- Non-atomic SharedWide helpers

// Plain non-atomic single-lane add of m * 2^position into shared chunk[0..Words-1].
__device__ __forceinline__ void swide_add_single(long long* chunk, long long m, int position) {
    const int word = position >> 5;
    const int shift = position & 31;
    const long long shifted = m * (1LL << shift);
    const long long low = shifted & 0xFFFFFFFFLL;
    chunk[word] += low;
    chunk[word + 1] += (shifted - low) >> 32;
}

__device__ __forceinline__ void sf32sum_add_single(long long* chunk, int& flags, float v) {
    const std::uint32_t bits = __float_as_uint(v);
    const int field = static_cast<int>((bits >> 23) & 0xFF);
    const int mant = static_cast<int>(bits & 0x7FFFFF);
    if (field == 255) {
        if (mant != 0) {
            flags |= 1;
        } else if (bits >> 31) {
            flags |= 4;
        } else {
            flags |= 2;
        }
        return;
    }
    if ((bits & 0x7FFFFFFFU) == 0U) { return; }
    const long long M = field == 0 ? mant : (0x800000 | mant);
    const long long s = (bits >> 31) ? -M : M;
    const int pos = field == 0 ? 1 : field;
    swide_add_single(chunk, s & 0xFFFLL, pos);
    swide_add_single(chunk, s >> 12, pos + 12);
}

__device__ __forceinline__ bool swide_finish(const long long* chunk, std::uint32_t* mag, int words) {
    long long carry = 0;
    for (int i = 0; i < words; ++i) {
        const long long v = chunk[i] + carry;
        mag[i] = static_cast<std::uint32_t>(v & 0xFFFFFFFFLL);
        carry = v >> 32;
    }
    const bool negative = carry < 0;
    if (negative) {
        unsigned long long c = 1;
        for (int i = 0; i < words; ++i) {
            const unsigned long long v = static_cast<unsigned long long>(~mag[i]) + c;
            mag[i] = static_cast<std::uint32_t>(v);
            c = v >> 32;
        }
    }
    return negative;
}

__device__ __forceinline__ bool swide_divide_small(std::uint32_t* mag, int words, std::uint32_t divisor) {
    unsigned long long rem = 0;
    for (int i = words - 1; i >= 0; --i) {
        const unsigned long long cur = (rem << 32) | mag[i];
        mag[i] = static_cast<std::uint32_t>(cur / divisor);
        rem = cur % divisor;
    }
    return rem != 0;
}

__device__ std::uint32_t swide_round(const std::uint32_t* mag, int words, int unit, bool negative, bool bf16,
                                     bool sticky_below = false) {
    const int prec = bf16 ? 8 : 24;
    int top = -1;
    for (int i = words - 1; i >= 0; --i) {
        if (top < 0 && mag[i] != 0) { top = 32 * i + 31 - __clz(mag[i]); }
    }
    const std::uint32_t sign = negative ? (bf16 ? 0x8000U : 0x80000000U) : 0U;
    if (top < 0) { return sign; }
    const int exponent = top + unit;
    const int ulp = max(exponent - prec + 1, -126 - prec + 1);
    const int shift = ulp - unit;
    std::uint64_t q = 0;
    bool half = false;
    bool sticky = sticky_below;
    if (shift <= 0) {
        q = static_cast<std::uint64_t>(mag[0]) | (words > 1 ? (static_cast<std::uint64_t>(mag[1]) << 32) : 0ULL);
        q <<= -shift;
    } else {
        const int word = shift / 32;
        const int bit = shift % 32;
        std::uint64_t two = 0;
        if (word < words) { two = mag[word]; }
        if (word + 1 < words) { two |= static_cast<std::uint64_t>(mag[word + 1]) << 32; }
        q = (two >> bit) & ((1ULL << prec) - 1ULL);
        const int round_bit = shift - 1;
        half = (round_bit / 32 < words) && (((mag[round_bit / 32] >> (round_bit % 32)) & 1U) != 0U);
        for (int i = 0; i < words; ++i) {
            const int lo = 32 * i;
            if (lo >= round_bit) { continue; }
            const int n = min(32, round_bit - lo);
            const std::uint32_t mk = n == 32 ? 0xFFFFFFFFU : ((1U << n) - 1U);
            if ((mag[i] & mk) != 0U) { sticky = true; }
        }
    }
    const bool up = half && (sticky || (q & 1ULL) != 0ULL);
    if (up) { ++q; }
    int e = ulp;
    if (q >= (1ULL << prec)) {
        q >>= 1;
        ++e;
    }
    if (q == 0ULL) { return sign; }
    if (q < (1ULL << (prec - 1))) { return sign | static_cast<std::uint32_t>(q); }
    const int biased = e + prec - 1 + 127;
    if (biased >= 255) { return sign | (bf16 ? 0x7F80U : 0x7F800000U); }
    return sign | (static_cast<std::uint32_t>(biased) << (prec - 1)) |
           static_cast<std::uint32_t>(q - (1ULL << (prec - 1)));
}

__device__ __forceinline__ float sf32sum_result(const long long* chunk, int flags, std::uint32_t* mag) {
    if ((flags & 1) || ((flags & 2) && (flags & 4))) { return NAN; }
    if (flags & 2) { return INFINITY; }
    if (flags & 4) { return -INFINITY; }
    const bool neg = swide_finish(chunk, mag, 10);
    return __uint_as_float(swide_round(mag, 10, -150, neg, false));
}

__device__ __forceinline__ float sf32sum_mean(const long long* chunk, int flags, std::uint32_t* mag12,
                                              std::uint32_t divisor) {
    if ((flags & 1) || ((flags & 2) && (flags & 4))) { return NAN; }
    if (flags & 2) { return INFINITY; }
    if (flags & 4) { return -INFINITY; }
    const bool neg = swide_finish(chunk, mag12 + 2, 10);
    mag12[0] = 0U;
    mag12[1] = 0U;
    const bool sticky = swide_divide_small(mag12, 12, divisor);
    return __uint_as_float(swide_round(mag12, 12, -150 - 64, neg, false, sticky));
}

// Zero-atomic warp-level exact F32Sum (or mean when divisor > 0) over NPerLane floats per lane.
// Uses register I128 + warp shuffles on the 99.99999% fast path (63-binade range), falling back
// to single-lane non-atomic __shared__ Wide<10> on extreme binade gaps / NaN / Inf.
template <int NPerLane>
__device__ __forceinline__ float warp_exact_f32_sum(const float (&vals)[NPerLane],
                                                    long long* s_fb_chunk,
                                                    std::uint32_t* s_mag,
                                                    std::uint32_t divisor = 0U) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int emax = 0;
    bool nonfinite = false;
#pragma unroll
    for (int r = 0; r < NPerLane; ++r) {
        const std::uint32_t b = __float_as_uint(vals[r]);
        const int field = static_cast<int>((b >> 23) & 0xFFU);
        if (field == 255) {
            nonfinite = true;
        } else if ((b & 0x7FFFFFFFU) != 0U) {
            const int e = (field == 0) ? 1 : field;
            if (e > emax) { emax = e; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFU, emax, off));
    }
    const bool any_nf = __any_sync(0xFFFFFFFFU, nonfinite);
    if (emax == 0 && !any_nf) { return 0.0F; }

    const int base_e = max(1, emax - 63);
    bool wide_span = false;
    if (!any_nf) {
#pragma unroll
        for (int r = 0; r < NPerLane; ++r) {
            const std::uint32_t b = __float_as_uint(vals[r]);
            if ((b & 0x7FFFFFFFU) != 0U) {
                const int field = static_cast<int>((b >> 23) & 0xFFU);
                const int e = (field == 0) ? 1 : field;
                if (e < base_e) { wide_span = true; }
            }
        }
    }
    const bool use_fast = !any_nf && !__any_sync(0xFFFFFFFFU, wide_span);

    if (use_fast) {
        I128 acc{0ULL, 0LL};
#pragma unroll
        for (int r = 0; r < NPerLane; ++r) {
            const std::uint32_t b = __float_as_uint(vals[r]);
            if ((b & 0x7FFFFFFFU) == 0U) { continue; }
            const int field = static_cast<int>((b >> 23) & 0xFFU);
            const int mant = static_cast<int>(b & 0x7FFFFFU);
            const long long M = (field == 0) ? mant : (0x800000 | mant);
            const long long s = (b >> 31) ? -M : M;
            const int e = (field == 0) ? 1 : field;
            add_shifted_in_range(acc, s, e - base_e);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            I128 other;
            other.lo = __shfl_xor_sync(0xFFFFFFFFU, acc.lo, off);
            other.hi = __shfl_xor_sync(0xFFFFFFFFU, acc.hi, off);
            acc = add_i128(acc, other);
        }
        float res = 0.0F;
        if (lane == 0) {
            std::uint32_t mag4[4];
            const bool neg = magnitude_i128(acc, mag4);
            if (divisor == 0U) {
                s_mag[0] = mag4[0];
                s_mag[1] = mag4[1];
                s_mag[2] = mag4[2];
                s_mag[3] = mag4[3];
                res = __uint_as_float(swide_round(s_mag, 4, base_e - 150, neg, false));
            } else {
                s_mag[0] = 0U;
                s_mag[1] = 0U;
                s_mag[2] = mag4[0];
                s_mag[3] = mag4[1];
                s_mag[4] = mag4[2];
                s_mag[5] = mag4[3];
                const bool sticky = swide_divide_small(s_mag, 6, divisor);
                res = __uint_as_float(swide_round(s_mag, 6, base_e - 150 - 64, neg, false, sticky));
            }
        }
        return __shfl_sync(0xFFFFFFFFU, res, 0);
    }

    // Rare exact fallback: non-atomic single-lane accumulation into shared Wide<10>.
    if (lane < 10) { s_fb_chunk[lane] = 0LL; }
    __syncwarp();
    int flags = 0;
    for (int l = 0; l < 32; ++l) {
        if (lane == l) {
#pragma unroll
            for (int r = 0; r < NPerLane; ++r) { sf32sum_add_single(s_fb_chunk, flags, vals[r]); }
        }
        __syncwarp();
    }
    const int all_flags = __reduce_or_sync(0xFFFFFFFFU, flags);
    float res = 0.0F;
    if (lane == 0) {
        res = (divisor == 0U) ? sf32sum_result(s_fb_chunk, all_flags, s_mag)
                              : sf32sum_mean(s_fb_chunk, all_flags, s_mag, divisor);
    }
    return __shfl_sync(0xFFFFFFFFU, res, 0);
}

// ------------------------------------------------------------------------- 1. MXFP4 lossless linear & tiled MoE

__device__ __forceinline__ int e2m1_twice(std::uint8_t nibble) {
    static constexpr int kMag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int v = kMag[nibble & 7U];
    return (nibble & 8U) ? -v : v;
}

// Zero-atomic warp-shuffle MXFP4 linear (4 warps per block, 1 warp per (row, col)).
__global__ void __launch_bounds__(128)
    lossless_mxfp4_linear_kernel(const std::uint16_t* __restrict__ x,
                                 const std::uint8_t* __restrict__ codes,
                                 const std::uint8_t* __restrict__ scales,
                                 void* __restrict__ out,
                                 int n, int k, int m, bool out_fp32) {
    __shared__ long long s_chunks[4][20];
    __shared__ std::uint32_t s_mag[4][20];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int col = static_cast<int>(blockIdx.y);
    if (row >= n || col >= m) { return; }

    if (lane < 20) { s_chunks[warp][lane] = 0LL; }
    __syncwarp();
    int flags = 0;

    const std::uint16_t* x_col = x + static_cast<std::size_t>(col) * k;
    const std::uint8_t* w_row = codes + static_cast<std::size_t>(row) * (k / 2);
    const std::size_t sc_tile = static_cast<std::size_t>(row >> 4) * (k / 32) * 16U + (row & 15);

    const int groups = k / 32;
    for (int g = 0; g < groups; ++g) {
        const std::uint8_t sc = scales[sc_tile + static_cast<std::size_t>(g) * 16U];
        const int idx = g * 32 + lane;
        const std::uint16_t xb = x_col[idx];
        const int xexp = static_cast<int>((xb >> 7) & 0xFFU);
        const int xmant = static_cast<int>(xb & 0x7FU);
        const std::uint8_t byte = w_row[idx >> 1];
        const std::uint8_t nib = (idx & 1) ? (byte >> 4) : (byte & 0xFU);
        const int W = (sc == 255U) ? 0 : e2m1_twice(nib);

        const bool nf = (xexp == 255);
        const bool nz = !nf && (W != 0) && ((xb & 0x7FFFU) != 0U);
        const int ex = nz ? ((xexp == 0) ? 1 : xexp) : 0;
        int emax = ex;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { emax = max(emax, __shfl_xor_sync(0xFFFFFFFFU, emax, off)); }
        const bool any_nf = __any_sync(0xFFFFFFFFU, nf);
        if (!any_nf && emax == 0) { continue; }

        const int base_ex = max(1, emax - 42);
        const bool fast = !any_nf && !__any_sync(0xFFFFFFFFU, nz && ex < base_ex);
        if (fast) {
            const int mx = (xexp == 0) ? xmant : (0x80 | xmant);
            const int sx = (xb >> 15) ? -mx : mx;
            long long term = nz ? (static_cast<long long>(W * sx) << (ex - base_ex)) : 0LL;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) { term += __shfl_xor_sync(0xFFFFFFFFU, term, off); }
            if (lane == 0 && term != 0LL) {
                const int pos = static_cast<int>(sc) + base_ex + 10;
                const long long lo = term & 0x3FFFFFFFLL;
                const long long hi = term >> 30;
                swide_add_single(s_chunks[warp], lo, pos);
                if (hi != 0LL) { swide_add_single(s_chunks[warp], hi, pos + 30); }
            }
        } else {
            for (int l = 0; l < 32; ++l) {
                if (lane == l) {
                    if (nf) {
                        if (xmant != 0 || W == 0) {
                            flags |= 1;
                        } else {
                            const bool neg = ((xb >> 15) != 0) != (W < 0);
                            flags |= neg ? 4 : 2;
                        }
                    } else if (nz) {
                        const int mx = (xexp == 0) ? xmant : (0x80 | xmant);
                        const int sx = (xb >> 15) ? -mx : mx;
                        swide_add_single(s_chunks[warp], static_cast<long long>(W * sx), static_cast<int>(sc) + ex + 10);
                    }
                }
                __syncwarp();
            }
        }
    }
    const int all_flags = __reduce_or_sync(0xFFFFFFFFU, flags);
    if (lane == 0) {
        std::uint32_t bits = 0U;
        if ((all_flags & 1) || ((all_flags & 2) && (all_flags & 4))) {
            bits = out_fp32 ? 0x7FC00000U : 0x7FC0U;
        } else if (all_flags & 2) {
            bits = out_fp32 ? 0x7F800000U : 0x7F80U;
        } else if (all_flags & 4) {
            bits = out_fp32 ? 0xFF800000U : 0xFF80U;
        } else {
            const bool neg = swide_finish(s_chunks[warp], s_mag[warp], 20);
            bits = swide_round(s_mag[warp], 20, -272, neg, !out_fp32);
        }
        const std::size_t out_idx = static_cast<std::size_t>(col) * n + row;
        if (out_fp32) {
            static_cast<std::uint32_t*>(out)[out_idx] = bits;
        } else {
            static_cast<std::uint16_t*>(out)[out_idx] = static_cast<std::uint16_t>(bits);
        }
    }
}

struct LosslessMoeTile {
    std::int32_t expert;
    std::int32_t start;
    std::int32_t count;
};

constexpr int kMoeTileM = 16;

// Column max BF16 exponent prepass: 1 warp per column.
__global__ void __launch_bounds__(128)
    lossless_bf16_col_emax_kernel(const std::uint16_t* __restrict__ x,
                                  std::uint8_t* __restrict__ col_emax,
                                  int k, int cols) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = static_cast<int>(blockIdx.x) * 4 + warp;
    if (col >= cols) { return; }

    const std::uint16_t* x_col = x + static_cast<std::size_t>(col) * k;
    int emax = 0;
    bool nf = false;
    for (int i = lane; i < k; i += 32) {
        const std::uint16_t xb = x_col[i];
        const int xexp = static_cast<int>((xb >> 7) & 0xFFU);
        if (xexp == 255) {
            nf = true;
        } else if ((xb & 0x7FFFU) != 0U) {
            const int ex = (xexp == 0) ? 1 : xexp;
            if (ex > emax) { emax = ex; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { emax = max(emax, __shfl_xor_sync(0xFFFFFFFFU, emax, off)); }
    const bool any_nf = __any_sync(0xFFFFFFFFU, nf);
    if (lane == 0) { col_emax[col] = static_cast<std::uint8_t>(any_nf ? 255 : emax); }
}

// Single-block GPU counting sort + M_TILE=16 tile builder (E <= 512, zero host sync).
__global__ void __launch_bounds__(512)
    lossless_mxfp4_moe_build_tiles_kernel(const std::int32_t* __restrict__ r_idx,
                                          std::int32_t* __restrict__ sorted_slots,
                                          LosslessMoeTile* __restrict__ tiles,
                                          int experts, int total_slots, int max_tiles) {
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 512) { s_cnt[tid] = 0; }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 512) {
        const int e = r_idx[s];
        if (e >= 0 && e < experts) { atomicAdd(&s_cnt[e], 1); }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int t_idx = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = s_cnt[e];
            s_cur[e] = acc;
            for (int st = 0; st < c; st += kMoeTileM) {
                const int cnt = min(kMoeTileM, c - st);
                tiles[t_idx++] = LosslessMoeTile{e, acc + st, cnt};
            }
            acc += c;
        }
        for (; t_idx < max_tiles; ++t_idx) {
            tiles[t_idx] = LosslessMoeTile{-1, 0, 0};
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 512) {
        const int e = r_idx[s];
        if (e >= 0 && e < experts) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_slots[dst] = s;
        }
    }
}

__device__ __forceinline__ unsigned pack_e2m1_4(std::uint16_t raw2bytes) {
    const std::uint8_t b0 = static_cast<std::uint8_t>(e2m1_twice(static_cast<std::uint8_t>(raw2bytes & 0xFU)));
    const std::uint8_t b1 = static_cast<std::uint8_t>(e2m1_twice(static_cast<std::uint8_t>((raw2bytes >> 4) & 0xFU)));
    const std::uint8_t b2 = static_cast<std::uint8_t>(e2m1_twice(static_cast<std::uint8_t>((raw2bytes >> 8) & 0xFU)));
    const std::uint8_t b3 = static_cast<std::uint8_t>(e2m1_twice(static_cast<std::uint8_t>((raw2bytes >> 12) & 0xFU)));
    return static_cast<unsigned>(b0) | (static_cast<unsigned>(b1) << 8) |
           (static_cast<unsigned>(b2) << 16) | (static_cast<unsigned>(b3) << 24);
}

// 2-grid (hi 0..21 + lo 22..43 binades) INT8 Tensor Core (m16n8k32) expert-tiled MXFP4 MoE projection:
// 4 warps = 32 output rows x 16 tokens per CTA, register I128 accumulators, ~4.3 KiB SMEM, STACK=0.
template <int Stage>
__global__ void __launch_bounds__(128)
    lossless_mxfp4_moe_tc_kernel(const std::uint16_t* __restrict__ x,
                                 const std::uint8_t* __restrict__ col_emax,
                                 const std::int32_t* __restrict__ sorted_slots,
                                 const LosslessMoeTile* __restrict__ tiles,
                                 const std::int64_t* __restrict__ expert_table,
                                 std::uint16_t* __restrict__ out,
                                 int* __restrict__ fb_count,
                                 std::uint32_t* __restrict__ fb_bitmap,
                                 int n, int k, int top_k) {
    __shared__ __align__(16) std::uint8_t s_limb[4][kMoeTileM][32];
    __shared__ __align__(16) std::uint8_t s_limb_lo[4][kMoeTileM][32];
    __shared__ std::uint8_t s_base_ex[kMoeTileM];
    __shared__ std::uint8_t s_lo_base_ex[kMoeTileM];
    __shared__ std::uint8_t s_mode[kMoeTileM];
    __shared__ std::int32_t s_slots[kMoeTileM];
    __shared__ std::uint8_t s_cemax[kMoeTileM];
    __shared__ int s_any_lo;

    const LosslessMoeTile td = tiles[blockIdx.y];
    if (td.expert < 0) { return; }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3
    const int row_base = static_cast<int>(blockIdx.x) * 32 + warp * 8;
    const int cnt = td.count;

    if (tid < cnt) {
        const int slot = sorted_slots[td.start + tid];
        s_slots[tid] = slot;
        const int x_col_idx = (Stage == 0) ? (slot / top_k) : slot;
        s_cemax[tid] = col_emax[x_col_idx];
    } else if (tid < kMoeTileM) {
        s_slots[tid] = 0;
        s_cemax[tid] = 0;
    }
    __syncthreads();

    const auto* codes = reinterpret_cast<const std::uint8_t*>(
        expert_table[static_cast<std::size_t>(td.expert) * 4 + (Stage == 0 ? 0 : 2)]);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(
        expert_table[static_cast<std::size_t>(td.expert) * 4 + (Stage == 0 ? 1 : 3)]);
    const int groups = k / 32;

    // 1. Precompute max scale byte per weight row (8 rows per warp, 4 sub-lanes per row)
    const int my_row_scan = row_base + grp;
    int my_smax = 0;
    if (my_row_scan < n) {
        const std::size_t sc_tile = static_cast<std::size_t>(my_row_scan >> 4) * groups * 16U + (my_row_scan & 15);
        for (int g = sub; g < groups; g += 4) {
            const std::uint8_t sc = scales[sc_tile + static_cast<std::size_t>(g) * 16U];
            if (sc != 255U && static_cast<int>(sc) > my_smax) { my_smax = static_cast<int>(sc); }
        }
    }
    my_smax = max(my_smax, __shfl_xor_sync(0xFFFFFFFFU, my_smax, 1));
    my_smax = max(my_smax, __shfl_xor_sync(0xFFFFFFFFU, my_smax, 2));
    const int smax_n0 = __shfl_sync(0xFFFFFFFFU, my_smax, (2 * sub) * 4);
    const int smax_n1 = __shfl_sync(0xFFFFFFFFU, my_smax, (2 * sub + 1) * 4);

    const int m0 = grp;
    const int m1 = grp + 8;
    const int r0 = row_base + 2 * sub;
    const int r1 = row_base + 2 * sub + 1;
    const int cemax0 = static_cast<int>(s_cemax[m0]);
    const int cemax1 = static_cast<int>(s_cemax[m1]);

    const int unit_pos[4] = {
        smax_n0 + cemax0 + 10 - 63,
        smax_n1 + cemax0 + 10 - 63,
        smax_n0 + cemax1 + 10 - 63,
        smax_n1 + cemax1 + 10 - 63,
    };
    I128 acc[4] = {{0ULL, 0LL}, {0ULL, 0LL}, {0ULL, 0LL}, {0ULL, 0LL}};
    std::uint32_t inexact_bits = 0U;
    if (cemax0 == 255) { inexact_bits |= 0x3U; }
    if (cemax1 == 255) { inexact_bits |= 0xCU; }

    const std::uint8_t* w_row_grp = (my_row_scan < n) ? (codes + static_cast<std::size_t>(my_row_scan) * (k / 2)) : nullptr;
    const std::size_t sc_tile_grp = (my_row_scan < n) ? (static_cast<std::size_t>(my_row_scan >> 4) * groups * 16U + (my_row_scan & 15)) : 0U;

    // 2. Main K-group loop on INT8 Tensor Cores (m16n8k32, 2-grid hi + optional lo covering 44 binades)
    for (int g = 0; g < groups; ++g) {
        if (tid == 0) { s_any_lo = 0; }
        __syncthreads();
        for (int m = warp; m < kMoeTileM; m += 4) {
            if (m < cnt) {
                const int slot = s_slots[m];
                const int x_col_idx = (Stage == 0) ? (slot / top_k) : slot;
                const std::uint16_t xb = x[static_cast<std::size_t>(x_col_idx) * k + g * 32 + lane];
                const int xexp = static_cast<int>((xb >> 7) & 0xFFU);
                const int xmant = static_cast<int>(xb & 0x7FU);
                const bool nf = (xexp == 255);
                const bool nz = !nf && ((xb & 0x7FFFU) != 0U);
                const int ex = nz ? ((xexp == 0) ? 1 : xexp) : 0;
                int emax = ex;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) { emax = max(emax, __shfl_xor_sync(0xFFFFFFFFU, emax, off)); }
                const bool any_nf = __any_sync(0xFFFFFFFFU, nf);
                const int hi_base = max(1, emax - 21);
                const int lo_base = max(1, emax - 43);
                const bool ok = !any_nf && (emax == 0 || !__any_sync(0xFFFFFFFFU, nz && ex < lo_base));
                std::uint32_t u_hi = 0U;
                std::uint32_t u_lo = 0U;
                bool has_lo = false;
                if (ok && nz) {
                    const int mx = (xexp == 0) ? xmant : (0x80 | xmant);
                    const int sx = (xb >> 15) ? -mx : mx;
                    if (ex >= hi_base) {
                        u_hi = static_cast<std::uint32_t>(sx << (ex - hi_base));
                    } else {
                        u_lo = static_cast<std::uint32_t>(sx << (ex - lo_base));
                        has_lo = true;
                    }
                }
                s_limb[0][m][lane] = static_cast<std::uint8_t>(u_hi & 0xFFU);
                s_limb[1][m][lane] = static_cast<std::uint8_t>((u_hi >> 8) & 0xFFU);
                s_limb[2][m][lane] = static_cast<std::uint8_t>((u_hi >> 16) & 0xFFU);
                s_limb[3][m][lane] = static_cast<std::uint8_t>((u_hi >> 24) & 0xFFU);
                s_limb_lo[0][m][lane] = static_cast<std::uint8_t>(u_lo & 0xFFU);
                s_limb_lo[1][m][lane] = static_cast<std::uint8_t>((u_lo >> 8) & 0xFFU);
                s_limb_lo[2][m][lane] = static_cast<std::uint8_t>((u_lo >> 16) & 0xFFU);
                s_limb_lo[3][m][lane] = static_cast<std::uint8_t>((u_lo >> 24) & 0xFFU);
                const bool col_has_lo = __any_sync(0xFFFFFFFFU, has_lo);
                if (lane == 0) {
                    s_base_ex[m] = static_cast<std::uint8_t>(hi_base);
                    s_lo_base_ex[m] = static_cast<std::uint8_t>(lo_base);
                    s_mode[m] = ok ? (emax == 0 ? 2U : 1U) : 0U;
                    if (col_has_lo) { atomicOr(&s_any_lo, 1); }
                }
            } else {
                s_limb[0][m][lane] = 0U;
                s_limb[1][m][lane] = 0U;
                s_limb[2][m][lane] = 0U;
                s_limb[3][m][lane] = 0U;
                s_limb_lo[0][m][lane] = 0U;
                s_limb_lo[1][m][lane] = 0U;
                s_limb_lo[2][m][lane] = 0U;
                s_limb_lo[3][m][lane] = 0U;
                if (lane == 0) {
                    s_base_ex[m] = 1U;
                    s_lo_base_ex[m] = 1U;
                    s_mode[m] = 2U;
                }
            }
        }
        __syncthreads();

        if (m0 < cnt && s_mode[m0] == 0U) { inexact_bits |= 0x3U; }
        if (m1 < cnt && s_mode[m1] == 0U) { inexact_bits |= 0xCU; }

        unsigned b0 = 0U, b1 = 0U;
        int sc_grp = 0;
        if (w_row_grp != nullptr) {
            const std::uint8_t sc = scales[sc_tile_grp + static_cast<std::size_t>(g) * 16U];
            if (sc != 255U) {
                sc_grp = static_cast<int>(sc);
                const std::uint16_t raw0 = *reinterpret_cast<const std::uint16_t*>(w_row_grp + g * 16 + 2 * sub);
                const std::uint16_t raw1 = *reinterpret_cast<const std::uint16_t*>(w_row_grp + g * 16 + 8 + 2 * sub);
                b0 = pack_e2m1_4(raw0);
                b1 = pack_e2m1_4(raw1);
            }
        }
        const int sc_n0 = __shfl_sync(0xFFFFFFFFU, sc_grp, (2 * sub) * 4);
        const int sc_n1 = __shfl_sync(0xFFFFFFFFU, sc_grp, (2 * sub + 1) * 4);

        // Hi grid MMA
        {
            int p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0}, p2[4] = {0, 0, 0, 0}, p3[4] = {0, 0, 0, 0};
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb[0][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb[0][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb[0][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb[0][m1][16 + 4 * sub]);
                mma_u8s8_k32(p0[0], p0[1], p0[2], p0[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb[1][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb[1][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb[1][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb[1][m1][16 + 4 * sub]);
                mma_u8s8_k32(p1[0], p1[1], p1[2], p1[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb[2][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb[2][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb[2][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb[2][m1][16 + 4 * sub]);
                mma_u8s8_k32(p2[0], p2[1], p2[2], p2[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb[3][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb[3][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb[3][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb[3][m1][16 + 4 * sub]);
                mma_s8s8_k32_zero(p3[0], p3[1], p3[2], p3[3], a0, a1, a2, a3, b0, b1);
            }
            const int be0 = static_cast<int>(s_base_ex[m0]);
            const int be1 = static_cast<int>(s_base_ex[m1]);
            const int pos_arr[4] = {sc_n0 + be0 + 10, sc_n1 + be0 + 10, sc_n0 + be1 + 10, sc_n1 + be1 + 10};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const long long S = static_cast<long long>(p0[i]) + (static_cast<long long>(p1[i]) << 8) +
                                    (static_cast<long long>(p2[i]) << 16) + (static_cast<long long>(p3[i]) << 24);
                if (S != 0LL) {
                    const int shift = pos_arr[i] - unit_pos[i];
                    if (shift >= 0) {
                        add_shifted_in_range(acc[i], S, shift);
                    } else {
                        inexact_bits |= (1U << i);
                    }
                }
            }
        }

        // Optional Lo grid MMA (only when at least one element in the group lies 22..43 binades below emax)
        if (s_any_lo != 0) {
            int p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0}, p2[4] = {0, 0, 0, 0}, p3[4] = {0, 0, 0, 0};
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb_lo[0][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb_lo[0][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb_lo[0][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb_lo[0][m1][16 + 4 * sub]);
                mma_u8s8_k32(p0[0], p0[1], p0[2], p0[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb_lo[1][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb_lo[1][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb_lo[1][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb_lo[1][m1][16 + 4 * sub]);
                mma_u8s8_k32(p1[0], p1[1], p1[2], p1[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb_lo[2][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb_lo[2][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb_lo[2][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb_lo[2][m1][16 + 4 * sub]);
                mma_u8s8_k32(p2[0], p2[1], p2[2], p2[3], a0, a1, a2, a3, b0, b1);
            }
            {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&s_limb_lo[3][m0][4 * sub]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&s_limb_lo[3][m1][4 * sub]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&s_limb_lo[3][m0][16 + 4 * sub]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&s_limb_lo[3][m1][16 + 4 * sub]);
                mma_s8s8_k32_zero(p3[0], p3[1], p3[2], p3[3], a0, a1, a2, a3, b0, b1);
            }
            const int lbe0 = static_cast<int>(s_lo_base_ex[m0]);
            const int lbe1 = static_cast<int>(s_lo_base_ex[m1]);
            const int pos_arr[4] = {sc_n0 + lbe0 + 10, sc_n1 + lbe0 + 10, sc_n0 + lbe1 + 10, sc_n1 + lbe1 + 10};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const long long S = static_cast<long long>(p0[i]) + (static_cast<long long>(p1[i]) << 8) +
                                    (static_cast<long long>(p2[i]) << 16) + (static_cast<long long>(p3[i]) << 24);
                if (S != 0LL) {
                    const int shift = pos_arr[i] - unit_pos[i];
                    if (shift >= 0) {
                        add_shifted_in_range(acc[i], S, shift);
                    } else {
                        inexact_bits |= (1U << i);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: reuse s_limb (2048 bytes) as 128 x 4 uint32_t mag buffer (0 stack!)
    auto* s_mag_all = reinterpret_cast<std::uint32_t*>(&s_limb[0][0][0]);
    std::uint32_t* my_mag = s_mag_all + tid * 4;
    const int m_arr[4] = {m0, m0, m1, m1};
    const int r_arr[4] = {r0, r1, r0, r1};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m_arr[i] < cnt && r_arr[i] < n) {
            const std::size_t out_idx = static_cast<std::size_t>(s_slots[m_arr[i]]) * n + r_arr[i];
            if ((inexact_bits & (1U << i)) == 0U) {
                std::uint32_t mag4[4];
                const bool neg = magnitude_i128(acc[i], mag4);
                my_mag[0] = mag4[0];
                my_mag[1] = mag4[1];
                my_mag[2] = mag4[2];
                my_mag[3] = mag4[3];
                const std::uint32_t bits = swide_round(my_mag, 4, unit_pos[i] - 272, neg, true);
                out[out_idx] = static_cast<std::uint16_t>(bits);
            } else {
                atomicOr(&fb_bitmap[out_idx >> 5], 1U << (out_idx & 31));
                atomicAdd(fb_count, 1);
            }
        }
    }
}

// Uncapped bitmap exact fallback kernel (exits in <2 us when *fb_count == 0; STACK=0).
template <int Stage>
__global__ void __launch_bounds__(128)
    lossless_mxfp4_moe_bitmap_fallback_kernel(const std::uint16_t* __restrict__ x,
                                              const std::int32_t* __restrict__ r_idx,
                                              const std::int64_t* __restrict__ expert_table,
                                              std::uint16_t* __restrict__ out,
                                              const int* __restrict__ fb_count,
                                              const std::uint32_t* __restrict__ fb_bitmap,
                                              int n, int k, int top_k, std::size_t total_outputs) {
    if (*fb_count == 0) { return; }
    __shared__ long long s_chunks[4][20];
    __shared__ std::uint32_t s_mag[4][20];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t global_warp = static_cast<std::size_t>(blockIdx.x) * 4U + warp;
    const std::size_t total_warps = static_cast<std::size_t>(gridDim.x) * 4U;
    const std::size_t bitmap_words = (total_outputs + 31U) >> 5;
    const int groups = k / 32;

    for (std::size_t w_idx = global_warp; w_idx < bitmap_words; w_idx += total_warps) {
        std::uint32_t word = fb_bitmap[w_idx];
        while (word != 0U) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            word &= (word - 1U);
            const std::size_t out_idx = (w_idx << 5) + static_cast<std::size_t>(bit);
            if (out_idx >= total_outputs) { break; }
            const int slot = static_cast<int>(out_idx / static_cast<std::size_t>(n));
            const int row = static_cast<int>(out_idx % static_cast<std::size_t>(n));
            const int expert = r_idx[slot];
            if (expert < 0) { continue; }

            const auto* codes = reinterpret_cast<const std::uint8_t*>(
                expert_table[static_cast<std::size_t>(expert) * 4 + (Stage == 0 ? 0 : 2)]);
            const auto* scales = reinterpret_cast<const std::uint8_t*>(
                expert_table[static_cast<std::size_t>(expert) * 4 + (Stage == 0 ? 1 : 3)]);
            const int x_col_idx = (Stage == 0) ? (slot / top_k) : slot;
            const std::uint16_t* x_col = x + static_cast<std::size_t>(x_col_idx) * k;
            const std::uint8_t* w_row = codes + static_cast<std::size_t>(row) * (k / 2);
            const std::size_t sc_tile = static_cast<std::size_t>(row >> 4) * groups * 16U + (row & 15);

            if (lane < 20) { s_chunks[warp][lane] = 0LL; }
            __syncwarp();
            int flags = 0;

            for (int g = 0; g < groups; ++g) {
                const std::uint8_t sc = scales[sc_tile + static_cast<std::size_t>(g) * 16U];
                const int idx = g * 32 + lane;
                const std::uint16_t xb = x_col[idx];
                const int xexp = static_cast<int>((xb >> 7) & 0xFFU);
                const int xmant = static_cast<int>(xb & 0x7FU);
                const std::uint8_t byte = w_row[idx >> 1];
                const std::uint8_t nib = (idx & 1) ? (byte >> 4) : (byte & 0xFU);
                const int W = (sc == 255U) ? 0 : e2m1_twice(nib);

                const bool nf = (xexp == 255);
                const bool nz = !nf && (W != 0) && ((xb & 0x7FFFU) != 0U);
                const int ex = nz ? ((xexp == 0) ? 1 : xexp) : 0;
                int emax = ex;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) { emax = max(emax, __shfl_xor_sync(0xFFFFFFFFU, emax, off)); }
                const bool any_nf = __any_sync(0xFFFFFFFFU, nf);
                if (!any_nf && emax == 0) { continue; }
                const int base_ex = max(1, emax - 42);
                const bool fast = !any_nf && !__any_sync(0xFFFFFFFFU, nz && ex < base_ex);
                if (fast) {
                    const int mx = (xexp == 0) ? xmant : (0x80 | xmant);
                    const int sx = (xb >> 15) ? -mx : mx;
                    long long term = nz ? (static_cast<long long>(W * sx) << (ex - base_ex)) : 0LL;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) { term += __shfl_xor_sync(0xFFFFFFFFU, term, off); }
                    if (lane == 0 && term != 0LL) {
                        const int pos = static_cast<int>(sc) + base_ex + 10;
                        const long long lo = term & 0x3FFFFFFFLL;
                        const long long hi = term >> 30;
                        swide_add_single(s_chunks[warp], lo, pos);
                        if (hi != 0LL) { swide_add_single(s_chunks[warp], hi, pos + 30); }
                    }
                } else {
                    for (int l = 0; l < 32; ++l) {
                        if (lane == l) {
                            if (nf) {
                                if (xmant != 0 || W == 0) {
                                    flags |= 1;
                                } else {
                                    const bool neg = ((xb >> 15) != 0) != (W < 0);
                                    flags |= neg ? 4 : 2;
                                }
                            } else if (nz) {
                                const int mx = (xexp == 0) ? xmant : (0x80 | xmant);
                                const int sx = (xb >> 15) ? -mx : mx;
                                swide_add_single(s_chunks[warp], static_cast<long long>(W * sx),
                                                 static_cast<int>(sc) + ex + 10);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            const int all_flags = __reduce_or_sync(0xFFFFFFFFU, flags);
            if (lane == 0) {
                std::uint32_t bits = 0U;
                if ((all_flags & 1) || ((all_flags & 2) && (all_flags & 4))) {
                    bits = 0x7FC0U;
                } else if (all_flags & 2) {
                    bits = 0x7F80U;
                } else if (all_flags & 4) {
                    bits = 0xFF80U;
                } else {
                    const bool neg = swide_finish(s_chunks[warp], s_mag[warp], 20);
                    bits = swide_round(s_mag[warp], 20, -272, neg, true);
                }
                out[out_idx] = static_cast<std::uint16_t>(bits);
            }
        }
    }
}

// ------------------------------------------------------------------------- 2. Wide residual & norms

__global__ void __launch_bounds__(256)
    lossless_wide_residual_expand_kernel(const std::uint16_t* __restrict__ emb,
                                         std::uint16_t* __restrict__ streams,
                                         int h, int s, int t) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(h) * s * t;
    if (idx >= total) { return; }
    const int i = static_cast<int>(idx % static_cast<std::size_t>(h));
    const int col = static_cast<int>(idx / (static_cast<std::size_t>(h) * s));
    streams[idx] = emb[static_cast<std::size_t>(col) * h + i];
}

__global__ void __launch_bounds__(256)
    lossless_wide_residual_read_rmsnorm_kernel(const std::uint16_t* __restrict__ streams,
                                               const std::uint16_t* __restrict__ read_logits,
                                               const std::uint16_t* __restrict__ norm_weight,
                                               std::uint16_t* __restrict__ normed_out,
                                               std::uint16_t* __restrict__ x_out,
                                               int h, int s, float eps) {
    __shared__ long long s_chunk[10];
    __shared__ std::uint32_t s_mag[12];
    __shared__ int s_flags;
    __shared__ float s_inv;
    __shared__ float s_fac[8];

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < s) { s_fac[tid] = bf16_to_f32(cr_sigmoid_bf16(bf16_to_f32(read_logits[tid]))); }
    if (tid < 10) { s_chunk[tid] = 0LL; }
    if (tid == 0) { s_flags = 0; }
    __syncthreads();

    const std::uint16_t* st = streams + static_cast<std::size_t>(t) * s * h;
    for (int i = tid; i < h; i += 256) {
        DD acc = {0.0, 0.0};
        for (int j = 0; j < s; ++j) {
            const double p = static_cast<double>(s_fac[j]) *
                             static_cast<double>(bf16_to_f32(st[static_cast<std::size_t>(j) * h + i]));
            acc = dd_add(acc, {p, 0.0});
        }
        const std::uint16_t xb = bf16_of_dd(acc);
        if (x_out != nullptr) { x_out[static_cast<std::size_t>(t) * h + i] = xb; }
        const float xf = bf16_to_f32(xb);
        const float sq = __fmul_rn(xf, xf);
        const std::uint32_t bits = __float_as_uint(sq);
        const int field = static_cast<int>((bits >> 23) & 0xFF);
        const int mant = static_cast<int>(bits & 0x7FFFFF);
        if (field == 255) {
            atomicOr(&s_flags, mant != 0 ? 1 : ((bits >> 31) ? 4 : 2));
        } else if ((bits & 0x7FFFFFFFU) != 0U) {
            const long long M = field == 0 ? mant : (0x800000 | mant);
            const int pos = field == 0 ? 1 : field;
            const long long lo_m = M & 0xFFFLL;
            const long long hi_m = M >> 12;
            const int w0 = pos >> 5, sh0 = pos & 31;
            const long long sh_lo = lo_m * (1LL << sh0);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0]), static_cast<unsigned long long>(sh_lo & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0 + 1]), static_cast<unsigned long long>((sh_lo - (sh_lo & 0xFFFFFFFFLL)) >> 32));
            const int pos1 = pos + 12;
            const int w1 = pos1 >> 5, sh1 = pos1 & 31;
            const long long sh_hi = hi_m * (1LL << sh1);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1]), static_cast<unsigned long long>(sh_hi & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1 + 1]), static_cast<unsigned long long>((sh_hi - (sh_hi & 0xFFFFFFFFLL)) >> 32));
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float mean = sf32sum_mean(s_chunk, s_flags, s_mag, static_cast<std::uint32_t>(h));
        s_inv = cr_rsqrt(__fadd_rn(mean, eps));
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < h; i += 256) {
        float xf = 0.0F;
        if (x_out != nullptr) {
            xf = bf16_to_f32(x_out[static_cast<std::size_t>(t) * h + i]);
        } else {
            DD acc = {0.0, 0.0};
            for (int j = 0; j < s; ++j) {
                const double p = static_cast<double>(s_fac[j]) *
                                 static_cast<double>(bf16_to_f32(st[static_cast<std::size_t>(j) * h + i]));
                acc = dd_add(acc, {p, 0.0});
            }
            xf = bf16_to_f32(bf16_of_dd(acc));
        }
        const float w = bf16_to_f32(norm_weight[i]);
        normed_out[static_cast<std::size_t>(t) * h + i] = f32_to_bf16(__fmul_rn(__fmul_rn(xf, inv), w));
    }
}

__global__ void __launch_bounds__(256)
    lossless_wide_residual_write_kernel(std::uint16_t* __restrict__ streams,
                                        const std::uint16_t* __restrict__ update,
                                        const std::uint16_t* __restrict__ write_logits,
                                        const std::uint16_t* __restrict__ retention_logits,
                                        float max_forget, int h, int s, int t) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < s) {
        const float wf = bf16_to_f32(f32_to_bf16(__fmul_rn(2.0F, cr_sigmoid(bf16_to_f32(write_logits[tid])))));
        const float fg = __fmul_rn(max_forget, cr_sigmoid(-bf16_to_f32(retention_logits[tid])));
        const float rf = bf16_to_f32(f32_to_bf16(__fadd_rn(1.0F, -fg)));
        s_wf[tid] = wf;
        s_rf[tid] = rf;
    }
    __syncthreads();

    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
    const std::size_t total = static_cast<std::size_t>(h) * s * t;
    if (idx >= total) { return; }
    const int i = static_cast<int>(idx % static_cast<std::size_t>(h));
    const std::size_t rem = idx / static_cast<std::size_t>(h);
    const int j = static_cast<int>(rem % static_cast<std::size_t>(s));
    const int col = static_cast<int>(rem / static_cast<std::size_t>(s));

    const float u = bf16_to_f32(update[static_cast<std::size_t>(col) * h + i]);
    const float st = bf16_to_f32(streams[idx]);
    const float retained = bf16_to_f32(f32_to_bf16(__fmul_rn(st, s_rf[j])));
    const DD sum = dd_add(dd_two_prod(static_cast<double>(u), static_cast<double>(s_wf[j])),
                          {static_cast<double>(retained), 0.0});
    streams[idx] = bf16_of_dd(sum);
}

__global__ void __launch_bounds__(256)
    lossless_plain_rmsnorm_kernel(const std::uint16_t* __restrict__ x,
                                  const std::uint16_t* __restrict__ weight,
                                  std::uint16_t* __restrict__ out,
                                  int h, float eps) {
    __shared__ long long s_chunk[10];
    __shared__ std::uint32_t s_mag[12];
    __shared__ int s_flags;
    __shared__ float s_inv;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 10) { s_chunk[tid] = 0LL; }
    if (tid == 0) { s_flags = 0; }
    __syncthreads();

    const std::uint16_t* x_col = x + static_cast<std::size_t>(t) * h;
    for (int i = tid; i < h; i += 256) {
        const float xf = bf16_to_f32(x_col[i]);
        const float sq = __fmul_rn(xf, xf);
        const std::uint32_t bits = __float_as_uint(sq);
        const int field = static_cast<int>((bits >> 23) & 0xFF);
        const int mant = static_cast<int>(bits & 0x7FFFFF);
        if (field == 255) {
            atomicOr(&s_flags, mant != 0 ? 1 : ((bits >> 31) ? 4 : 2));
        } else if ((bits & 0x7FFFFFFFU) != 0U) {
            const long long M = field == 0 ? mant : (0x800000 | mant);
            const int pos = field == 0 ? 1 : field;
            const long long lo_m = M & 0xFFFLL;
            const long long hi_m = M >> 12;
            const int w0 = pos >> 5, sh0 = pos & 31;
            const long long sh_lo = lo_m * (1LL << sh0);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0]), static_cast<unsigned long long>(sh_lo & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0 + 1]), static_cast<unsigned long long>((sh_lo - (sh_lo & 0xFFFFFFFFLL)) >> 32));
            const int pos1 = pos + 12;
            const int w1 = pos1 >> 5, sh1 = pos1 & 31;
            const long long sh_hi = hi_m * (1LL << sh1);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1]), static_cast<unsigned long long>(sh_hi & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1 + 1]), static_cast<unsigned long long>((sh_hi - (sh_hi & 0xFFFFFFFFLL)) >> 32));
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float mean = sf32sum_mean(s_chunk, s_flags, s_mag, static_cast<std::uint32_t>(h));
        s_inv = cr_rsqrt(__fadd_rn(mean, eps));
    }
    __syncthreads();

    const float inv = s_inv;
    std::uint16_t* o_col = out + static_cast<std::size_t>(t) * h;
    for (int i = tid; i < h; i += 256) {
        const float xf = bf16_to_f32(x_col[i]);
        const float w = bf16_to_f32(weight[i]);
        o_col[i] = f32_to_bf16(__fmul_rn(__fmul_rn(xf, inv), w));
    }
}

__global__ void __launch_bounds__(256)
    lossless_layernorm_kernel(const std::uint16_t* __restrict__ x,
                              const std::uint16_t* __restrict__ weight,
                              const std::uint16_t* __restrict__ bias,
                              std::uint16_t* __restrict__ out,
                              int d, float eps) {
    __shared__ long long s_chunk[10];
    __shared__ std::uint32_t s_mag[12];
    __shared__ int s_flags;
    __shared__ float s_mean;
    __shared__ float s_inv;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint16_t* x_col = x + static_cast<std::size_t>(t) * d;

    auto add_at = [&](float v) {
        const std::uint32_t bits = __float_as_uint(v);
        const int field = static_cast<int>((bits >> 23) & 0xFF);
        const int mant = static_cast<int>(bits & 0x7FFFFF);
        if (field == 255) {
            atomicOr(&s_flags, mant != 0 ? 1 : ((bits >> 31) ? 4 : 2));
        } else if ((bits & 0x7FFFFFFFU) != 0U) {
            const long long M = field == 0 ? mant : (0x800000 | mant);
            const long long s = (bits >> 31) ? -M : M;
            const int pos = field == 0 ? 1 : field;
            const long long lo_m = s & 0xFFFLL;
            const long long hi_m = s >> 12;
            const int w0 = pos >> 5, sh0 = pos & 31;
            const long long sh_lo = lo_m * (1LL << sh0);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0]), static_cast<unsigned long long>(sh_lo & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w0 + 1]), static_cast<unsigned long long>((sh_lo - (sh_lo & 0xFFFFFFFFLL)) >> 32));
            const int pos1 = pos + 12;
            const int w1 = pos1 >> 5, sh1 = pos1 & 31;
            const long long sh_hi = hi_m * (1LL << sh1);
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1]), static_cast<unsigned long long>(sh_hi & 0xFFFFFFFFLL));
            atomicAdd(reinterpret_cast<unsigned long long*>(&s_chunk[w1 + 1]), static_cast<unsigned long long>((sh_hi - (sh_hi & 0xFFFFFFFFLL)) >> 32));
        }
    };

    if (tid < 10) { s_chunk[tid] = 0LL; }
    if (tid == 0) { s_flags = 0; }
    __syncthreads();
    for (int i = tid; i < d; i += 256) { add_at(bf16_to_f32(x_col[i])); }
    __syncthreads();
    if (tid == 0) { s_mean = sf32sum_mean(s_chunk, s_flags, s_mag, static_cast<std::uint32_t>(d)); }
    __syncthreads();

    if (tid < 10) { s_chunk[tid] = 0LL; }
    if (tid == 0) { s_flags = 0; }
    __syncthreads();
    const float mean = s_mean;
    for (int i = tid; i < d; i += 256) {
        const float dx = __fadd_rn(bf16_to_f32(x_col[i]), -mean);
        add_at(__fmul_rn(dx, dx));
    }
    __syncthreads();
    if (tid == 0) {
        const float var = sf32sum_mean(s_chunk, s_flags, s_mag, static_cast<std::uint32_t>(d));
        s_inv = cr_rsqrt(__fadd_rn(var, eps));
    }
    __syncthreads();

    const float inv = s_inv;
    std::uint16_t* o_col = out + static_cast<std::size_t>(t) * d;
    for (int i = tid; i < d; i += 256) {
        const float dx = __fadd_rn(bf16_to_f32(x_col[i]), -mean);
        float y = __fmul_rn(__fmul_rn(dx, inv), bf16_to_f32(weight[i]));
        if (bias != nullptr) { y = __fadd_rn(y, bf16_to_f32(bias[i])); }
        o_col[i] = f32_to_bf16(y);
    }
}

__global__ void __launch_bounds__(256)
    lossless_clamped_relu2_init_lut_kernel(std::uint16_t* __restrict__ lut, float clamp_scale) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= 32768) { return; }
    if (b > 0x7F80) {
        lut[b] = 0x7FC0U;
        return;
    }
    const float v = bf16_to_f32(static_cast<std::uint16_t>(b));
    const float clamped = __fmul_rn(clamp_scale, cr_tanh(__fdiv_rn(v, clamp_scale)));
    const float r = clamped > 0.0F ? clamped : 0.0F;
    lut[b] = f32_to_bf16(__fmul_rn(r, r));
}

__global__ void __launch_bounds__(256)
    lossless_clamped_relu2_kernel(const std::uint16_t* __restrict__ x,
                                  std::uint16_t* __restrict__ out,
                                  const std::uint16_t* __restrict__ lut,
                                  std::size_t n, float clamp_scale) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    const std::uint16_t bits = x[idx];
    if (lut != nullptr && !lossless::noise_active()) {
        out[idx] = (bits < 0x8000U) ? __ldg(&lut[bits]) : (((bits & 0x7FFFU) > 0x7F80U) ? 0x7FC0U : 0U);
        return;
    }
    const float v = bf16_to_f32(bits);
    const float clamped = __fmul_rn(clamp_scale, cr_tanh(__fdiv_rn(v, clamp_scale)));
    const float r = clamped > 0.0F ? clamped : 0.0F;
    out[idx] = f32_to_bf16(__fmul_rn(r, r));
}

// ------------------------------------------------------------------------- 3. Zero-atomic GDP scan & gated norm

// Grid: ((vd + 3) / 4, heads), block: 128 threads (4 warps = 4 v_rows per CTA, 0 __syncthreads() in loop!).
__global__ void __launch_bounds__(128)
    lossless_gdp_scan_kernel(const std::uint16_t* __restrict__ qc,
                             const std::uint16_t* __restrict__ kc,
                             const std::uint16_t* __restrict__ vc,
                             const std::uint16_t* __restrict__ a_in,
                             const std::uint16_t* __restrict__ dt_bias,
                             const void* __restrict__ a_log,
                             bool a_log_fp32,
                             const std::uint16_t* __restrict__ b_in,
                             float* __restrict__ ssm_state,
                             std::uint16_t* __restrict__ compact_out,
                             int heads, int householder, int kd, int vd, int tokens,
                             bool has_lb, float lb) {
    __shared__ long long s_wchunk[4][10];
    __shared__ std::uint32_t s_wmag[4][12];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int v_row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (v_row >= vd || h >= heads) { return; }

    float s_val[4];
    const std::size_t s_base = (static_cast<std::size_t>(h) * vd + v_row) * kd;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_val[r] = (ssm_state != nullptr) ? ssm_state[s_base + lane + 32 * r] : 0.0F;
    }

    const float q_scale = cr_rsqrt(static_cast<float>(kd));
    const float a_log_h = a_log_fp32 ? static_cast<const float*>(a_log)[h]
                                     : bf16_to_f32(static_cast<const std::uint16_t*>(a_log)[h]);
    const float exp_alog = cr_exp(a_log_h);
    const float bias_h = bf16_to_f32(dt_bias[h]);
    const int h_v = heads * householder;

    for (int t = 0; t < tokens; ++t) {
        const float xa = __fadd_rn(bf16_to_f32(a_in[static_cast<std::size_t>(t) * heads + h]), bias_h);
        float g = -__fmul_rn(exp_alog, cr_softplus(xa));
        if (has_lb && g < lb) { g = lb; }
        const float dec = cr_exp(g);
#pragma unroll
        for (int r = 0; r < 4; ++r) { s_val[r] = __fmul_rn(s_val[r], dec); }

        for (int j = 0; j < householder; ++j) {
            const int hv = h * householder + j;
            const std::uint16_t* k_ptr = kc + (static_cast<std::size_t>(t) * h_v + hv) * kd;
            float kv[4], ksq[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kv[r] = bf16_to_f32(k_ptr[lane + 32 * r]);
                ksq[r] = __fmul_rn(kv[r], kv[r]);
            }
            const float ss = warp_exact_f32_sum(ksq, s_wchunk[warp], s_wmag[warp]);
            const float inv_k = cr_rsqrt(__fadd_rn(ss, 1e-6F));
            float kn[4], prod[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kn[r] = __fmul_rn(kv[r], inv_k);
                prod[r] = __fmul_rn(s_val[r], kn[r]);
            }
            const float dot = warp_exact_f32_sum(prod, s_wchunk[warp], s_wmag[warp]);
            const float beta = cr_sigmoid(bf16_to_f32(b_in[static_cast<std::size_t>(t) * h_v + hv]));
            const float vv = bf16_to_f32(vc[(static_cast<std::size_t>(t) * h_v + hv) * vd + v_row]);
            const float delta = __fmul_rn(beta, __fadd_rn(vv, -dot));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_val[r] = __fadd_rn(s_val[r], __fmul_rn(delta, kn[r]));
            }
        }

        const std::uint16_t* q_ptr = qc + (static_cast<std::size_t>(t) * heads + h) * kd;
        float qv[4], qsq[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            qv[r] = bf16_to_f32(q_ptr[lane + 32 * r]);
            qsq[r] = __fmul_rn(qv[r], qv[r]);
        }
        const float ss_q = warp_exact_f32_sum(qsq, s_wchunk[warp], s_wmag[warp]);
        const float inv_q = cr_rsqrt(__fadd_rn(ss_q, 1e-6F));
        float qprod[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float qn = __fmul_rn(qv[r], inv_q);
            qprod[r] = __fmul_rn(s_val[r], qn);
        }
        const float od = warp_exact_f32_sum(qprod, s_wchunk[warp], s_wmag[warp]);
        if (lane == 0) {
            compact_out[(static_cast<std::size_t>(t) * heads + h) * vd + v_row] =
                f32_to_bf16(__fmul_rn(od, q_scale));
        }
    }

    if (ssm_state != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) { ssm_state[s_base + lane + 32 * r] = s_val[r]; }
    }
}

// Grid: (groups, tokens), block: 32 threads (1 warp per group, group_size == 64 -> 2 elems/lane, 0 atomics).
__global__ void __launch_bounds__(32)
    lossless_gated_rmsnorm_groups_kernel(const std::uint16_t* __restrict__ x,
                                         const std::uint16_t* __restrict__ gate,
                                         const std::uint16_t* __restrict__ weight,
                                         std::uint16_t* __restrict__ out,
                                         int groups, int group_size, float eps) {
    __shared__ long long s_chunk[10];
    __shared__ std::uint32_t s_mag[12];

    const int g = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int width = groups * group_size;
    const std::size_t base = static_cast<std::size_t>(t) * width + g * group_size;

    float y[2], ysq[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = lane + 32 * r;
        if (i < group_size) {
            const float xf = bf16_to_f32(x[base + i]);
            const float gf = bf16_to_f32(gate[base + i]);
            y[r] = __fmul_rn(xf, cr_silu(gf));
            ysq[r] = __fmul_rn(y[r], y[r]);
        } else {
            y[r] = 0.0F;
            ysq[r] = 0.0F;
        }
    }
    const float mean = warp_exact_f32_sum(ysq, s_chunk, s_mag, static_cast<std::uint32_t>(group_size));
    const float inv = cr_rsqrt(__fadd_rn(mean, eps));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = lane + 32 * r;
        if (i < group_size) {
            const float w = bf16_to_f32(weight[g * group_size + i]);
            out[base + i] = f32_to_bf16(__fmul_rn(__fmul_rn(y[r], inv), w));
        }
    }
}

// ------------------------------------------------------------------------- 4. Zero-atomic DSA indexer & attention

// Grid: ((n_keys + 3) / 4, tokens), block: 128 threads (4 warps = 4 keys per CTA, 0 __syncthreads(), 0 atomics).
__global__ void __launch_bounds__(128)
    lossless_dsa_indexer_scores_kernel(const std::uint16_t* __restrict__ iq,
                                       const std::uint16_t* __restrict__ ik,
                                       const std::uint16_t* __restrict__ iw,
                                       float* __restrict__ scores,
                                       int ih, int id, int n_keys, int start_pos) {
    __shared__ long long s_wchunk[4][10];
    __shared__ std::uint32_t s_wmag[4][12];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t = static_cast<int>(blockIdx.y);
    if (d >= n_keys) { return; }

    const int pos = start_pos + t;
    if (d > pos) {
        if (lane == 0) { scores[static_cast<std::size_t>(t) * n_keys + d] = -INFINITY; }
        return;
    }

    const std::uint16_t* ik_col = ik + static_cast<std::size_t>(d) * id;
    float kv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { kv[r] = bf16_to_f32(ik_col[lane + 32 * r]); }

    const float wts_scale = cr_rsqrt(static_cast<float>(id * ih));
    float h_term[1] = {0.0F};
    for (int h = 0; h < ih; ++h) {
        const std::uint16_t* iq_col = iq + (static_cast<std::size_t>(t) * ih + h) * id;
        float prod[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { prod[r] = __fmul_rn(bf16_to_f32(iq_col[lane + 32 * r]), kv[r]); }
        const float dot = warp_exact_f32_sum(prod, s_wchunk[warp], s_wmag[warp]);
        if (lane == h) {
            const float w_h = bf16_to_f32(
                f32_to_bf16(__fmul_rn(bf16_to_f32(iw[static_cast<std::size_t>(t) * ih + h]), wts_scale)));
            h_term[0] = __fmul_rn(dot > 0.0F ? dot : 0.0F, w_h);
        }
    }
    const float sc = warp_exact_f32_sum(h_term, s_wchunk[warp], s_wmag[warp]);
    if (lane == 0) { scores[static_cast<std::size_t>(t) * n_keys + d] = sc; }
}

// Grid: (hq, tokens), block: 256 threads (8 warps in parallel over keys, cached s_probs[2048], 0 atomics).
__global__ void __launch_bounds__(256)
    lossless_dsa_sparse_attention_kernel(const std::uint16_t* __restrict__ q,
                                         const std::uint16_t* __restrict__ k,
                                         const std::uint16_t* __restrict__ v,
                                         const std::int32_t* __restrict__ idx,
                                         std::uint16_t* __restrict__ out,
                                         int hq, int d_dim, int n_keys, int top_k, int start_pos) {
    __shared__ float s_probs[2048];
    __shared__ float s_q[256];
    __shared__ long long s_wchunk[8][10];
    __shared__ std::uint32_t s_wmag[8][12];
    __shared__ float s_wmax[8];
    __shared__ DD s_den;

    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h >= hq) { return; }

    s_q[tid] = bf16_to_f32(q[(static_cast<std::size_t>(t) * hq + h) * d_dim + tid]);
    __syncthreads();

    const int pos = start_pos + t;
    const int count = (idx != nullptr) ? top_k : min(n_keys, pos + 1);
    const std::int32_t* idx_col = (idx != nullptr) ? (idx + static_cast<std::size_t>(t) * top_k) : nullptr;
    const float scale = cr_rsqrt(static_cast<float>(d_dim));

    // Pass 1: 8 warps compute exact dot products for different keys in parallel (0 __syncthreads() in loop!)
    float local_max = -INFINITY;
    for (int j = warp; j < count; j += 8) {
        const int key_pos = (idx_col != nullptr) ? idx_col[j] : j;
        if (key_pos < 0 || key_pos > pos || key_pos >= n_keys) {
            if (lane == 0) { s_probs[j] = -INFINITY; }
            continue;
        }
        const std::uint16_t* k_col = k + static_cast<std::size_t>(key_pos) * d_dim;
        float prod[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = lane + 32 * r;
            prod[r] = __fmul_rn(s_q[c], bf16_to_f32(k_col[c]));
        }
        const float dot = warp_exact_f32_sum(prod, s_wchunk[warp], s_wmag[warp]);
        if (lane == 0) {
            const float sc = __fmul_rn(dot, scale);
            s_probs[j] = sc;
            if (sc > local_max) { local_max = sc; }
        }
    }
    if (lane == 0) { s_wmax[warp] = local_max; }
    __syncthreads();

    if (tid == 0) {
        float m = -INFINITY;
        for (int w = 0; w < 8; ++w) { if (s_wmax[w] > m) { m = s_wmax[w]; } }
        s_wmax[0] = m;
    }
    __syncthreads();
    const float m = s_wmax[0];

    // Pass 1b: exp(sc - m) in parallel across all 256 threads
    for (int j = tid; j < count; j += 256) {
        const float sc = s_probs[j];
        s_probs[j] = (sc == -INFINITY) ? 0.0F : cr_exp(__fadd_rn(sc, -m));
    }
    __syncthreads();

    // Pass 2: each thread c in [0..255] accumulates DD num[c] across cached s_probs[j] (0 __syncthreads() in loop!)
    DD num = {0.0, 0.0};
    DD den = {0.0, 0.0};
    for (int j = 0; j < count; ++j) {
        const int key_pos = (idx_col != nullptr) ? idx_col[j] : j;
        if (key_pos < 0 || key_pos > pos || key_pos >= n_keys) { continue; }
        const float p = s_probs[j];
        if (tid == 0) { den = dd_add(den, {static_cast<double>(p), 0.0}); }
        const float vv = bf16_to_f32(v[static_cast<std::size_t>(key_pos) * d_dim + tid]);
        num = dd_add(num, dd_two_prod(static_cast<double>(p), static_cast<double>(vv)));
    }
    if (tid == 0) { s_den = den; }
    __syncthreads();

    out[(static_cast<std::size_t>(t) * hq + h) * d_dim + tid] = bf16_of_dd(dd_div(num, s_den));
}

// Per-column FP8 E4M3FN round-trip (matching copy_or_quant_row_warp in dsa_attention.cuh).
__global__ void __launch_bounds__(256)
    lossless_dsa_fp8_roundtrip_kernel(const std::uint16_t* __restrict__ x,
                                      std::uint16_t* __restrict__ out,
                                      int d_dim, int n_cols) {
    __shared__ float s_amax[8];
    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (col >= n_cols) { return; }

    const std::size_t base = static_cast<std::size_t>(col) * d_dim;
    float am = 0.0F;
    for (int i = tid; i < d_dim; i += 256) {
        am = fmaxf(am, fabsf(bf16_to_f32(x[base + i])));
    }
    for (int off = 16; off > 0; off >>= 1) { am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFU, am, off)); }
    if (lane == 0) { s_amax[warp] = am; }
    __syncthreads();
    if (tid == 0) {
        float m = 0.0F;
        for (int w = 0; w < 8; ++w) { m = fmaxf(m, s_amax[w]); }
        s_amax[0] = m;
    }
    __syncthreads();
    const float scale = fmaxf(s_amax[0] * (1.0F / 448.0F), 1.0e-12F);
    const float inv = 1.0F / scale;
    for (int i = tid; i < d_dim; i += 256) {
        const float v = bf16_to_f32(x[base + i]);
        const __nv_fp8_e4m3 q(v * inv);
        out[base + i] = f32_to_bf16(static_cast<float>(q) * scale);
    }
}

// ------------------------------------------------------------------------- 5. Sigmoid router & MoE combine

__global__ void __launch_bounds__(256)
    lossless_sigmoid_router_kernel(const float* __restrict__ logits,
                                   const float* __restrict__ bias,
                                   std::int32_t* __restrict__ idx,
                                   float* __restrict__ wt,
                                   int experts, int top_k, float routed_scale) {
    __shared__ float s_sig[1024];
    __shared__ float s_sel[1024];
    __shared__ long long s_chunk[10];
    __shared__ std::uint32_t s_mag[10];

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<std::size_t>(t) * experts;

    for (int e = tid; e < experts; e += 256) {
        const float sig = cr_sigmoid(row[e]);
        s_sig[e] = sig;
        s_sel[e] = __fadd_rn(sig, bias[e]);
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < 10; ++i) { s_chunk[i] = 0LL; }
        int flags = 0;
        std::int32_t* dst_idx = idx + static_cast<std::size_t>(t) * top_k;
        float* dst_wt = wt + static_cast<std::size_t>(t) * top_k;
        for (int j = 0; j < top_k; ++j) {
            float best_val = -INFINITY;
            int best_e = -1;
            for (int e = 0; e < experts; ++e) {
                const float v = s_sel[e];
                if (v > best_val || (v == best_val && (best_e < 0 || e < best_e))) {
                    best_val = v;
                    best_e = e;
                }
            }
            dst_idx[j] = best_e;
            dst_wt[j] = s_sig[best_e];
            sf32sum_add_single(s_chunk, flags, s_sig[best_e]);
            s_sel[best_e] = -INFINITY;
        }
        const float sum_s = sf32sum_result(s_chunk, flags, s_mag);
        const float inv = sum_s > 0.0F ? __fdiv_rn(routed_scale, sum_s) : 0.0F;
        for (int j = 0; j < top_k; ++j) {
            dst_wt[j] = __fmul_rn(dst_wt[j], inv);
        }
    }
}

__global__ void __launch_bounds__(256)
    lossless_moe_combine_weighted_kernel(const std::uint16_t* __restrict__ part,
                                         const float* __restrict__ wt,
                                         std::uint16_t* __restrict__ out,
                                         int h, int top_k, int tokens) {
    const int row = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (row >= h || t >= tokens) { return; }

    DD acc = {0.0, 0.0};
    for (int j = 0; j < top_k; ++j) {
        const float p = bf16_to_f32(part[(static_cast<std::size_t>(t) * top_k + j) * h + row]);
        const float w = wt[static_cast<std::size_t>(t) * top_k + j];
        acc = dd_add(acc, dd_two_prod(static_cast<double>(p), static_cast<double>(w)));
    }
    out[static_cast<std::size_t>(t) * h + row] = bf16_of_dd(acc);
}

} // namespace

void lossless_mxfp4_linear(const Tensor& x, const Weight& weight, const Tensor& out, cudaStream_t stream) {
    require(x.dtype == DType::BF16, "mxfp4_linear x must be BF16");
    require(out.dtype == DType::BF16 || out.dtype == DType::FP32, "mxfp4_linear out must be BF16 or FP32");
    require(weight.qtype == QType::MXFP4_E2M1_G32_E8M0, "mxfp4_linear weight must be MXFP4_E2M1_G32_E8M0");
    const int k = x.ne[0];
    const int m = x.ne[1];
    const int n = out.ne[0];
    require(weight.k == k && weight.n == n && out.ne[1] == m, "mxfp4_linear shape mismatch");
    if (n == 0 || m == 0) { return; }
    const dim3 grid(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>(m));
    lossless_mxfp4_linear_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        out.data, n, k, m, out.dtype == DType::FP32);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t lossless_mxfp4_moe_tile_scratch_bytes(std::int32_t experts, std::int32_t total_slots,
                                                  std::int32_t max_n) {
    const auto up256 = [](std::size_t b) { return (b + 255U) & ~std::size_t{255U}; };
    const std::size_t slots_b = up256(static_cast<std::size_t>(total_slots) * sizeof(std::int32_t));
    const std::size_t max_tiles = static_cast<std::size_t>((total_slots + kMoeTileM - 1) / kMoeTileM + experts);
    const std::size_t tiles_b = up256(max_tiles * sizeof(LosslessMoeTile));
    const std::size_t emax_b = up256(static_cast<std::size_t>(total_slots) * sizeof(std::uint8_t));
    const std::size_t fb_cnt_b = 256U;
    const std::size_t bitmap_words = (static_cast<std::size_t>(max_n) * total_slots + 31U) >> 5;
    const std::size_t bitmap_b = up256(bitmap_words * sizeof(std::uint32_t));
    return slots_b + tiles_b + emax_b + fb_cnt_b + bitmap_b;
}

void lossless_mxfp4_moe_routed(const Tensor& routed_in, const Tensor& r_idx, const Tensor& expert_table,
                               const Tensor& h1_scratch, const Tensor& tile_scratch, const Tensor& part_out,
                               std::int32_t experts, float clamp_scale, cudaStream_t stream,
                               const Tensor* relu2_lut) {
    const int latent = routed_in.ne[0];
    const int top_k = r_idx.ne[0];
    const int tokens = r_idx.ne[1];
    const int inter = h1_scratch.ne[0];
    const int total_slots = top_k * tokens;
    require(experts > 0 && experts <= 512, "lossless_mxfp4_moe_routed requires experts in 1..512");
    if (total_slots == 0) { return; }

    const auto up256 = [](std::size_t b) { return (b + 255U) & ~std::size_t{255U}; };
    const int max_tiles = (total_slots + kMoeTileM - 1) / kMoeTileM + experts;
    const std::size_t slots_b = up256(static_cast<std::size_t>(total_slots) * sizeof(std::int32_t));
    const std::size_t tiles_b = up256(static_cast<std::size_t>(max_tiles) * sizeof(LosslessMoeTile));
    const std::size_t emax_b = up256(static_cast<std::size_t>(total_slots) * sizeof(std::uint8_t));

    auto* base = static_cast<std::uint8_t*>(tile_scratch.data);
    auto* sorted_slots = reinterpret_cast<std::int32_t*>(base);
    auto* tiles = reinterpret_cast<LosslessMoeTile*>(base + slots_b);
    auto* col_emax = base + slots_b + tiles_b;
    auto* fb_count = reinterpret_cast<int*>(base + slots_b + tiles_b + emax_b);
    auto* fb_bitmap = reinterpret_cast<std::uint32_t*>(base + slots_b + tiles_b + emax_b + 256U);

    lossless_mxfp4_moe_build_tiles_kernel<<<1, 512, 0, stream>>>(
        static_cast<const std::int32_t*>(r_idx.data), sorted_slots, tiles, experts, total_slots, max_tiles);
    CUDA_CHECK(cudaGetLastError());

    // Stage 0 (w1)
    const std::size_t out0_total = static_cast<std::size_t>(inter) * total_slots;
    const std::size_t bm0_bytes = ((out0_total + 31U) >> 5) * sizeof(std::uint32_t);
    lossless_bf16_col_emax_kernel<<<static_cast<unsigned>((tokens + 3) / 4), 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(routed_in.data), col_emax, latent, tokens);
    CUDA_CHECK(cudaMemsetAsync(fb_count, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(fb_bitmap, 0, bm0_bytes, stream));
    const dim3 g1(static_cast<unsigned>((inter + 31) / 32), static_cast<unsigned>(max_tiles));
    lossless_mxfp4_moe_tc_kernel<0><<<g1, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(routed_in.data), col_emax, sorted_slots, tiles,
        static_cast<const std::int64_t*>(expert_table.data),
        static_cast<std::uint16_t*>(h1_scratch.data), fb_count, fb_bitmap, inter, latent, top_k);
    CUDA_CHECK(cudaGetLastError());
    lossless_mxfp4_moe_bitmap_fallback_kernel<0><<<1024, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(routed_in.data),
        static_cast<const std::int32_t*>(r_idx.data),
        static_cast<const std::int64_t*>(expert_table.data),
        static_cast<std::uint16_t*>(h1_scratch.data), fb_count, fb_bitmap, inter, latent, top_k, out0_total);
    CUDA_CHECK(cudaGetLastError());

    lossless_clamped_relu2(h1_scratch, h1_scratch, clamp_scale, stream, relu2_lut);

    // Stage 1 (w2)
    const std::size_t out1_total = static_cast<std::size_t>(latent) * total_slots;
    const std::size_t bm1_bytes = ((out1_total + 31U) >> 5) * sizeof(std::uint32_t);
    lossless_bf16_col_emax_kernel<<<static_cast<unsigned>((total_slots + 3) / 4), 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(h1_scratch.data), col_emax, inter, total_slots);
    CUDA_CHECK(cudaMemsetAsync(fb_count, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(fb_bitmap, 0, bm1_bytes, stream));
    const dim3 g2(static_cast<unsigned>((latent + 31) / 32), static_cast<unsigned>(max_tiles));
    lossless_mxfp4_moe_tc_kernel<1><<<g2, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(h1_scratch.data), col_emax, sorted_slots, tiles,
        static_cast<const std::int64_t*>(expert_table.data),
        static_cast<std::uint16_t*>(part_out.data), fb_count, fb_bitmap, latent, inter, top_k);
    CUDA_CHECK(cudaGetLastError());
    lossless_mxfp4_moe_bitmap_fallback_kernel<1><<<1024, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(h1_scratch.data),
        static_cast<const std::int32_t*>(r_idx.data),
        static_cast<const std::int64_t*>(expert_table.data),
        static_cast<std::uint16_t*>(part_out.data), fb_count, fb_bitmap, latent, inter, top_k, out1_total);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_wide_residual_expand(const Tensor& emb, const Tensor& streams, cudaStream_t stream) {
    require(emb.dtype == DType::BF16 && streams.dtype == DType::BF16, "wide_residual_expand requires BF16");
    const int h = emb.ne[0];
    const int t = emb.ne[1];
    const int s = streams.ne[1];
    require(streams.ne[0] == h && streams.ne[2] == t, "wide_residual_expand shape mismatch");
    const std::size_t total = static_cast<std::size_t>(h) * s * t;
    if (total == 0) { return; }
    lossless_wide_residual_expand_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(emb.data), static_cast<std::uint16_t*>(streams.data), h, s, t);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_wide_residual_read_rmsnorm(const Tensor& streams, const Tensor& read_logits,
                                         const Tensor& norm_weight, const Tensor& normed_out,
                                         const Tensor& x_out, float eps, cudaStream_t stream) {
    const int h = streams.ne[0];
    const int s = streams.ne[1];
    const int t = streams.ne[2];
    require(s > 0 && s <= 8, "wide_residual_read_rmsnorm streams must be in 1..8");
    if (t == 0) { return; }
    lossless_wide_residual_read_rmsnorm_kernel<<<static_cast<unsigned>(t), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(streams.data),
        static_cast<const std::uint16_t*>(read_logits.data),
        static_cast<const std::uint16_t*>(norm_weight.data),
        static_cast<std::uint16_t*>(normed_out.data),
        static_cast<std::uint16_t*>(x_out.data),
        h, s, eps);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_wide_residual_write(const Tensor& streams, const Tensor& update,
                                  const Tensor& write_logits, const Tensor& retention_logits,
                                  float max_forget, cudaStream_t stream) {
    const int h = streams.ne[0];
    const int s = streams.ne[1];
    const int t = streams.ne[2];
    const std::size_t total = static_cast<std::size_t>(h) * s * t;
    if (total == 0) { return; }
    lossless_wide_residual_write_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<std::uint16_t*>(streams.data),
        static_cast<const std::uint16_t*>(update.data),
        static_cast<const std::uint16_t*>(write_logits.data),
        static_cast<const std::uint16_t*>(retention_logits.data),
        max_forget, h, s, t);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_plain_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& out, float eps,
                            cudaStream_t stream) {
    const int h = x.ne[0];
    const int t = x.ne[1];
    if (t == 0) { return; }
    lossless_plain_rmsnorm_kernel<<<static_cast<unsigned>(t), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint16_t*>(weight.data),
        static_cast<std::uint16_t*>(out.data),
        h, eps);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_layernorm(const Tensor& x, const Tensor& weight, const Tensor* bias, const Tensor& out,
                        float eps, cudaStream_t stream) {
    const int d = x.ne[0];
    const int t = x.ne[1];
    if (t == 0) { return; }
    lossless_layernorm_kernel<<<static_cast<unsigned>(t), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint16_t*>(weight.data),
        bias != nullptr ? static_cast<const std::uint16_t*>(bias->data) : nullptr,
        static_cast<std::uint16_t*>(out.data),
        d, eps);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_clamped_relu2_init_lut(Tensor& lut, float clamp_scale, cudaStream_t stream) {
    require(lut.numel() >= 32768, "lossless_clamped_relu2_init_lut requires >= 32768 entries");
    lossless_clamped_relu2_init_lut_kernel<<<128, 256, 0, stream>>>(
        static_cast<std::uint16_t*>(lut.data), clamp_scale);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_clamped_relu2(const Tensor& x, const Tensor& out, float clamp_scale, cudaStream_t stream,
                            const Tensor* lut) {
    const std::size_t n = static_cast<std::size_t>(x.ne[0]) * x.ne[1] * x.ne[2] * x.ne[3];
    if (n == 0) { return; }
    lossless_clamped_relu2_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<std::uint16_t*>(out.data),
        lut != nullptr ? static_cast<const std::uint16_t*>(lut->data) : nullptr,
        n, clamp_scale);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_gdp_scan(const Tensor& qc, const Tensor& kc, const Tensor& vc,
                       const Tensor& a_in, const Tensor& dt_bias, const Tensor& a_log,
                       const Tensor& b_in, const Tensor* ssm_state, const Tensor& compact_out,
                       std::int32_t householder, bool has_decay_lower_bound,
                       float decay_lower_bound, cudaStream_t stream) {
    const int kd = qc.ne[0];
    const int heads = qc.ne[1];
    const int tokens = qc.ne[2];
    const int vd = vc.ne[0];
    require(kd == 128, "lossless_gdp_scan requires kd == 128");
    if (tokens == 0) { return; }
    const dim3 grid(static_cast<unsigned>((vd + 3) / 4), static_cast<unsigned>(heads));
    lossless_gdp_scan_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(qc.data),
        static_cast<const std::uint16_t*>(kc.data),
        static_cast<const std::uint16_t*>(vc.data),
        static_cast<const std::uint16_t*>(a_in.data),
        static_cast<const std::uint16_t*>(dt_bias.data),
        a_log.data,
        a_log.dtype == DType::FP32,
        static_cast<const std::uint16_t*>(b_in.data),
        ssm_state != nullptr ? static_cast<float*>(ssm_state->data) : nullptr,
        static_cast<std::uint16_t*>(compact_out.data),
        heads, householder, kd, vd, tokens, has_decay_lower_bound, decay_lower_bound);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_gated_rmsnorm_groups(const Tensor& x, const Tensor& gate, const Tensor& weight,
                                   const Tensor& out, std::int32_t groups, float eps,
                                   cudaStream_t stream) {
    const int width = x.ne[0];
    const int tokens = x.ne[1];
    require(width % groups == 0, "lossless_gated_rmsnorm_groups width % groups != 0");
    const int group_size = width / groups;
    require(group_size <= 64, "lossless_gated_rmsnorm_groups requires group_size <= 64");
    if (tokens == 0) { return; }
    const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(tokens));
    lossless_gated_rmsnorm_groups_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint16_t*>(gate.data),
        static_cast<const std::uint16_t*>(weight.data),
        static_cast<std::uint16_t*>(out.data),
        groups, group_size, eps);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_dsa_indexer_scores(const Tensor& iq, const Tensor& ik, const Tensor& iw,
                                 const Tensor& scores, std::int32_t start_pos,
                                 cudaStream_t stream) {
    const int id = iq.ne[0];
    const int ih = iq.ne[1];
    const int tokens = iq.ne[2];
    const int n_keys = ik.ne[1];
    require(id == 128 && ih <= 32, "lossless_dsa_indexer_scores requires id==128, ih<=32");
    if (tokens == 0 || n_keys == 0) { return; }
    const dim3 grid(static_cast<unsigned>((n_keys + 3) / 4), static_cast<unsigned>(tokens));
    lossless_dsa_indexer_scores_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const std::uint16_t*>(iq.data),
        static_cast<const std::uint16_t*>(ik.data),
        static_cast<const std::uint16_t*>(iw.data),
        static_cast<float*>(scores.data),
        ih, id, n_keys, start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_dsa_sparse_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor* idx, const Tensor& out, std::int32_t start_pos,
                                   cudaStream_t stream) {
    const int d_dim = q.ne[0];
    const int hq = q.ne[1];
    const int tokens = q.ne[2];
    const int n_keys = k.ne[1];
    const int top_k = idx != nullptr ? idx->ne[0] : 0;
    require(d_dim == 256, "lossless_dsa_sparse_attention requires d_dim == 256");
    require((idx != nullptr ? top_k : n_keys) <= 2048, "lossless_dsa_sparse_attention supports <= 2048 keys per query");
    if (tokens == 0) { return; }
    const dim3 grid(static_cast<unsigned>(hq), static_cast<unsigned>(tokens));
    lossless_dsa_sparse_attention_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(q.data),
        static_cast<const std::uint16_t*>(k.data),
        static_cast<const std::uint16_t*>(v.data),
        idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
        static_cast<std::uint16_t*>(out.data),
        hq, d_dim, n_keys, top_k, start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_dsa_fp8_roundtrip(const Tensor& x, const Tensor& out, cudaStream_t stream) {
    const int d_dim = x.ne[0];
    const int n_cols = x.ne[1];
    if (n_cols == 0 || d_dim == 0) { return; }
    lossless_dsa_fp8_roundtrip_kernel<<<static_cast<unsigned>(n_cols), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<std::uint16_t*>(out.data),
        d_dim, n_cols);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_sigmoid_router(const Tensor& logits, const Tensor& bias, const Tensor& idx,
                             const Tensor& wt, std::int32_t top_k, float routed_scale,
                             cudaStream_t stream) {
    const int experts = logits.ne[0];
    const int tokens = logits.ne[1];
    require(experts <= 1024, "lossless_sigmoid_router requires experts <= 1024");
    if (tokens == 0) { return; }
    lossless_sigmoid_router_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const float*>(logits.data),
        static_cast<const float*>(bias.data),
        static_cast<std::int32_t*>(idx.data),
        static_cast<float*>(wt.data),
        experts, top_k, routed_scale);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_moe_combine_weighted(const Tensor& part, const Tensor& wt, const Tensor& out,
                                   std::int32_t top_k, cudaStream_t stream) {
    const int h = out.ne[0];
    const int tokens = out.ne[1];
    if (h == 0 || tokens == 0) { return; }
    const dim3 grid(static_cast<unsigned>((h + 255) / 256), static_cast<unsigned>(tokens));
    lossless_moe_combine_weighted_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(part.data),
        static_cast<const float*>(wt.data),
        static_cast<std::uint16_t*>(out.data),
        h, top_k, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
