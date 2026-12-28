#pragma once

// Shared device helpers of the latent attention kernels (include/infernix/ops/hy4_latent_attention.h). Some follow
// a4501150/ninferpro @ 0245fa9d, src/ops/mla_attention/mla_attention.cu (Apache-2.0); see narrow.cuh.

#include "infernix/ops/hy4_latent_attention.h"

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/sincos_reduced.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::latent {

using bf16 = __nv_bfloat16;

inline constexpr int kRow     = kLatentRowWidth;
inline constexpr int kValue   = kLatentValueWidth;
inline constexpr int kRotary  = kLatentRopeWidth;
inline constexpr int kHead    = kLatentHeadDim;
inline constexpr int kPlain   = kHead - kRotary; // the query's unrotated part
inline constexpr float kScale = 1.0F / 16.0F;

// 16-byte chunk `chunk` of row `row` in a shared BF16 plane of `Width` columns. XORing the chunk with
// the row's low bits puts the eight rows of an ldmatrix on eight different bank groups; Width / 8 is a
// multiple of 8, so the permutation stays inside the row.
template <int Width>
__device__ __forceinline__ int swizzled(int row, int chunk) {
    static_assert(Width % 64 == 0);
    return row * Width + ((chunk ^ (row & 7)) << 3);
}

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

// (a, b) as BF16 pairs hi + lo: lo is the BF16 rounding of what hi leaves, about 16 bits together.
__device__ __forceinline__ void split_bf16(float a, float b, unsigned& hi, unsigned& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    hi                     = *reinterpret_cast<const unsigned*>(&h);
    lo                     = pack_bf16(a - __bfloat162float(h.x), b - __bfloat162float(h.y));
}

// The low two bytes of `codes` as an exact BF16 pair. The seven magnitude bits placed at BF16's
// exponent/mantissa boundary read as the value times 2^-120, subnormal codes included.
__device__ __forceinline__ unsigned e4m3_pair_to_bf16(unsigned codes) {
    const unsigned spread = (codes & 0xFFU) | ((codes & 0xFF00U) << 8);
    const unsigned small  = (spread & 0x007F007FU) << 4;
    const unsigned gain   = 0x7B807B80U; // 2^120
    const __nv_bfloat162 v =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&small), *reinterpret_cast<const __nv_bfloat162*>(&gain));
    return *reinterpret_cast<const unsigned*>(&v) | ((spread & 0x00800080U) << 8);
}

// What a kernel needs to find columns and cache rows.
struct Address {
    const std::int32_t* positions;
    const std::int32_t* table_rows;
    const std::int32_t* tables;
    const std::int32_t* rope_positions;
    int table_stride, width;
    bf16* cache;
    int ring;
    const bf16* rows; // the call's own rows, or null

    __device__ __forceinline__ std::int64_t slot(int sequence, int position) const {
        return slot_of(table_rows[sequence], position);
    }
    __device__ __forceinline__ std::int64_t slot_of(std::int64_t row, int position) const {
        if (ring > 0) { return row * ring + position % ring; }
        return static_cast<std::int64_t>(tables[row * table_stride + (position >> kPagedKVPageShift)]) *
                   kPagedKVPageSize +
               (position & kPagedKVPageMask);
    }
    __device__ __forceinline__ const bf16* row(int sequence, int first_position, int position) const {
        if (rows != nullptr && position >= first_position) {
            return rows + (static_cast<std::int64_t>(sequence) * width + position - first_position) * kRow;
        }
        return cache + slot(sequence, position) * kRow;
    }
    // The same with table_rows[sequence] already read, for loops over tokens.
    __device__ __forceinline__ const bf16* row_of(std::int64_t row, int sequence, int first_position, int position) const {
        if (rows != nullptr && position >= first_position) {
            return rows + (static_cast<std::int64_t>(sequence) * width + position - first_position) * kRow;
        }
        return cache + slot_of(row, position) * kRow;
    }
    // The rotary position of pair i (0..31): image rows interleave t, h, w over the first 30 pairs.
    __device__ __forceinline__ int rope_position(int column, int pair) const {
        if (rope_positions == nullptr) { return positions[column]; }
        return rope_positions[3 * static_cast<std::int64_t>(column) + (pair < 30 ? pair % 3 : 0)];
    }
};

// The tokens a column attends, ascending.
struct Attended {
    const std::int32_t* groups;
    const std::int32_t* counts;
    int window;
    int stride; // entries kept per column of `groups`

    __device__ __forceinline__ int total(int column, int position) const {
        if (groups != nullptr) { return 4 * (counts[column] - 1) + (position & 3) + 1; }
        return min(position + 1, window);
    }
    __device__ __forceinline__ int token(int column, int position, int total, int i) const {
        if (groups != nullptr) { return 4 * groups[static_cast<std::int64_t>(column) * stride + (i >> 2)] + (i & 3); }
        return position + 1 - total + i;
    }
};

// Turns a pair by position * frequency. The angle is formed in FP64, as in ops/group_index.h: an FP32
// product is off by up to 0.004 rad at position 131,072.
__device__ __forceinline__ void rotate(int position, float frequency, float& even, float& odd) {
    float s, c;
    sincos_turns(static_cast<double>(position) * static_cast<double>(frequency), &s, &c);
    const float e = even, o = odd;
    even = e * c - o * s;
    odd  = e * s + o * c;
}

} // namespace infernix::ops::latent
