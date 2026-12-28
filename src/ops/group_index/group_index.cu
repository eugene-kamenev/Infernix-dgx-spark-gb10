// The compressed indexer of Hy4.1 Flash's sparse attention (include/infernix/ops/group_index.h): token-key
// ring, gated group keys, query rotation and scoring. The selection itself is group_topk.cu.
//
// State layout (paged keys, 64-slot ring read before it is rewritten) and the Tensor Core scoring tile follow
// a4501150/ninferpro @ 0245fa9d, src/ops/dsa_indexer/dsa_indexer.cu (Apache-2.0). The maths differs: RMS norms
// instead of a layer norm, projected values, a second norm after pooling, rotary on keys and queries, 16 heads,
// and candidates that end before the query's own group.
//
// Every FP32 sum whose order could depend on a launch shape is written with explicit __fmaf_rn / __fadd_rn in
// one shared function, so that all shapes give the same bits.

#include "infernix/ops/group_index.h"

#include "core/device.h"
#include "ops/common/dynamic_shared.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/sincos_reduced.cuh"
#include "ops/group_index/group_index_internal.h"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {

namespace {

using bf16 = __nv_bfloat16;
using detail::group_index_require;
using detail::kPriorGroups;

constexpr int kWidth      = kGroupKeyWidth;
constexpr int kHeads      = kGroupQueryHeads;
constexpr int kRing       = kGroupRecentTokens;
constexpr int kPageGroups = kPagedKVPageSize / kGroupTokens; // 16
constexpr int kRopeBase   = 64;                              // first rotated channel
constexpr int kRopePairs  = 32;

struct InverseFrequencies {
    float at[kRopePairs];
};

// FP32 arithmetic, as the trained model evaluates these constants.
InverseFrequencies inverse_frequencies(float theta) {
    InverseFrequencies f;
    for (int j = 0; j < kRopePairs; ++j) { f.at[j] = 1.0F / std::pow(theta, static_cast<float>(2 * j) / 64.0F); }
    return f;
}

// The (t, h, w) axis whose position rotates pair j: interleaved sections [12, 10, 10].
__device__ __forceinline__ int rope_axis(int j) { return j < 30 ? j % 3 : 0; }

// x[d] of a rotated pair, given its partner; `odd` tells which element x is.
__device__ __forceinline__ float rotate(float x, float partner, bool odd, int position, float frequency) {
    float s, c;
    sincos_turns(static_cast<double>(position) * static_cast<double>(frequency), &s, &c);
    return odd ? __fmaf_rn(x, c, __fmul_rn(partner, s)) : __fmaf_rn(x, c, -__fmul_rn(partner, s));
}

// Sum over the 128 channels of a 128-thread CTA, one fixed tree.
__device__ __forceinline__ float channel_sum(float v, float* spot) {
    for (int o = 16; o > 0; o >>= 1) { v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, o)); }
    if (threadIdx.x % 32 == 0) { spot[threadIdx.x / 32] = v; }
    __syncthreads();
    const float total = __fadd_rn(__fadd_rn(spot[0], spot[1]), __fadd_rn(spot[2], spot[3]));
    __syncthreads();
    return total;
}

// This thread's channel of RMSNorm(x; w).
__device__ __forceinline__ float rms_normalized(float x, float w, float eps, float* spot) {
    const float square = channel_sum(__fmul_rn(x, x), spot);
    return __fmul_rn(__fmul_rn(x, rsqrtf(__fmaf_rn(square, 1.0F / kWidth, eps))), w);
}

struct Slots {
    const std::int32_t* positions;
    const std::int32_t* table_rows;
    const std::int32_t* tables;
    const std::int32_t* rope; // [3, columns] or null
    int width, table_stride;
};

constexpr int kPoolGroups = 8; // group slots per CTA, which share one read of the matrices

// Grid (group tiles of a sequence, sequences), one thread per channel. Completes groups
// first .. last - 1 = p0 / 4 .. (p0 + width) / 4 - 1 of each sequence.
__global__ void __launch_bounds__(kWidth)
    group_pool_kernel(const float* raw, Slots at, const bf16* token_norm, const float* value,
                      const float* gate, const float* bias, const float* group_norm, float eps,
                      __grid_constant__ const InverseFrequencies frequencies, const float* recent, const std::int32_t* recent_rope,
                      bf16* pages) {
    __shared__ float key[kPoolGroups * kGroupTokens][kWidth];
    __shared__ float spot[4];
    const int b = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int row = at.table_rows[b], p0 = at.positions[b * at.width];
    const int first = p0 / kGroupTokens + static_cast<int>(blockIdx.x) * kPoolGroups;
    const int count = min(kPoolGroups, (p0 + at.width) / kGroupTokens - first);
    if (count <= 0) { return; }
    const float token_weight = __bfloat162float(token_norm[d]);
    for (int i = 0; i < count * kGroupTokens; ++i) {
        const int token = first * kGroupTokens + i;
        if (token >= p0) {
            const std::int64_t column = static_cast<std::int64_t>(b) * at.width + (token - p0);
            key[i][d] = rms_normalized(raw[column * kWidth + d], token_weight, eps, spot);
        } else {
            key[i][d] = recent[(static_cast<std::int64_t>(row) * kRing + (token & (kRing - 1))) * kWidth + d];
        }
    }
    __syncthreads();
    const float* value_row = value + d * kWidth;
    const float* gate_row  = gate + d * kWidth;
    for (int g = 0; g < count; ++g) {
        float v[kGroupTokens] = {}, z[kGroupTokens] = {};
        for (int k = 0; k < kWidth; ++k) {
            const float wv = value_row[k], wz = gate_row[k];
#pragma unroll
            for (int i = 0; i < kGroupTokens; ++i) {
                const float x = key[g * kGroupTokens + i][k];
                v[i]          = __fmaf_rn(wv, x, v[i]);
                z[i]          = __fmaf_rn(wz, x, z[i]);
            }
        }
        float peak = -INFINITY;
#pragma unroll
        for (int i = 0; i < kGroupTokens; ++i) {
            z[i] = __fadd_rn(z[i], bias[i * kWidth + d]);
            peak = fmaxf(peak, z[i]);
        }
        float total = 0.0F, sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kGroupTokens; ++i) {
            const float e = expf(z[i] - peak);
            total         = __fadd_rn(total, e);
            sum           = __fmaf_rn(e, v[i], sum);
        }
        float u = rms_normalized(__fdiv_rn(sum, total), group_norm[d], eps, spot);

        const int token     = (first + g) * kGroupTokens;
        const float partner = __shfl_xor_sync(0xFFFFFFFFU, u, 1);
        if (d >= kRopeBase) {
            const int pair = (d - kRopeBase) / 2, axis = rope_axis(pair);
            int position = token;
            if (at.rope != nullptr) {
                position = token >= p0 ? at.rope[(static_cast<std::int64_t>(b) * at.width + (token - p0)) * 3 + axis]
                                       : recent_rope[(static_cast<std::int64_t>(row) * kRing + (token & (kRing - 1))) * 3 + axis];
            }
            u = rotate(u, partner, (d & 1) != 0, position, frequencies.at[pair]);
        }
        const std::int32_t* table = at.tables + static_cast<std::int64_t>(row) * at.table_stride;
        const std::int64_t page   = table[token >> kPagedKVPageShift];
        pages[(page * kPageGroups + (first + g) % kPageGroups) * kWidth + d] = __float2bfloat16_rn(u);
    }
}

// One CTA per column of each sequence's last 64, one thread per channel: the ring's slots.
__global__ void __launch_bounds__(kWidth)
    group_append_kernel(const float* raw, Slots at, const bf16* token_norm, float eps, float* recent,
                        std::int32_t* recent_rope) {
    __shared__ float spot[4];
    const int b = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int kept            = min(at.width, kRing);
    const std::int64_t column = static_cast<std::int64_t>(b) * at.width + at.width - kept + blockIdx.x;
    const int p               = at.positions[column];
    const std::int64_t slot   = static_cast<std::int64_t>(at.table_rows[b]) * kRing + (p & (kRing - 1));
    recent[slot * kWidth + d] =
        rms_normalized(raw[column * kWidth + d], __bfloat162float(token_norm[d]), eps, spot);
    if (d < 3) { recent_rope[slot * 3 + d] = at.rope != nullptr ? at.rope[column * 3 + d] : p; }
}

// ------------------------------------------------------------------------------------------------ select

// Columns [first_column, first_column + columns) of rows [first_row, first_row + rows).
struct ColumnBlock {
    int first_row, rows, first_column, columns;
    __host__ __device__ int absolute(int relative, int width) const {
        return (first_row + relative / columns) * width + first_column + relative % columns;
    }
};

// One CTA per column: the 16 rotated queries, 128 threads x 16 channels. A column that keeps every group
// needs no scores, so nothing is written for it.
__global__ void __launch_bounds__(kWidth)
    group_query_kernel(const float* raw, Slots at, ColumnBlock block, __grid_constant__ const InverseFrequencies frequencies, bf16* out) {
    const int c = static_cast<int>(blockIdx.x), d = static_cast<int>(threadIdx.x);
    const std::int64_t t = block.absolute(c, at.width);
    const int p          = at.positions[t];
    if (p / kGroupTokens <= kPriorGroups) { return; }
    const int pair     = (d - kRopeBase) / 2;
    const int position = d < kRopeBase || at.rope == nullptr ? p : at.rope[t * 3 + rope_axis(pair)];
    float s = 0.0F, k = 1.0F;
    if (d >= kRopeBase) {
        sincos_turns(static_cast<double>(position) * static_cast<double>(frequencies.at[pair]), &s, &k);
    }
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float x       = raw[(t * kHeads + h) * kWidth + d];
        const float partner = __shfl_xor_sync(0xFFFFFFFFU, x, 1);
        float y             = x;
        if (d >= kRopeBase) {
            y = (d & 1) != 0 ? __fmaf_rn(x, k, __fmul_rn(partner, s)) : __fmaf_rn(x, k, -__fmul_rn(partner, s));
        }
        out[(static_cast<std::int64_t>(c) * kHeads + h) * kWidth + d] = __float2bfloat16_rn(y);
    }
}

constexpr int kStepPages  = 4; // key pages a CTA scores per step, one per warp of a column pair
constexpr int kStepGroups = kStepPages * kPageGroups;
constexpr int kChunks     = kWidth / 8; // 16-byte chunks of a BF16 row

__device__ __forceinline__ int swizzled(int row, int chunk) { return row * kWidth + ((chunk ^ (row & 7)) << 3); }
__device__ __forceinline__ unsigned shared_address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// THE scoring arithmetic: the scores of one page's 16 groups for `Columns` columns, by one warp. For each
// (head, group) eight m16n8k16 steps accumulate the dot product over ascending channels from zero; then
//   lane partial = w_h relu(dot_h) + w_{h+8} relu(dot_{h+8})   (FMA from the first product), h = lane / 4
// and the eight partials are added in the butterfly order 4, 8, 16. Lanes 0-3 return the scores of groups
// 8 n + 2 lane and 8 n + 2 lane + 1 in out[column][n].
//
// A warp keeps its columns' query fragments in registers for the whole walk.
struct QueryFragments {
    unsigned at[kChunks / 2][4];
    __device__ __forceinline__ void load(const bf16* queries) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
        for (int k = 0; k < kChunks / 2; ++k) {
            ldmatrix_x4(at[k][0], at[k][1], at[k][2], at[k][3], shared_address(queries + swizzled(lane & 15, 2 * k + (lane >> 4))));
        }
    }
};

template <int Columns>
__device__ __forceinline__ void score_page(const QueryFragments* queries, const float* weights, const bf16* keys,
                                           float (&out)[Columns][2][2]) {
    const int lane = static_cast<int>(threadIdx.x) & 31, head = lane >> 2;
    const int key_row = 8 * (lane >> 4) + (lane & 7), key_chunk = (lane >> 3) & 1;
    float acc[Columns][2][4] = {};
#pragma unroll
    for (int k = 0; k < kChunks / 2; ++k) {
        unsigned b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, shared_address(keys + swizzled(key_row, 2 * k + key_chunk)));
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const unsigned(&a)[4] = queries[c].at[k];
            mma_bf16(acc[c][0][0], acc[c][0][1], acc[c][0][2], acc[c][0][3], a[0], a[1], a[2], a[3], b0, b1);
            mma_bf16(acc[c][1][0], acc[c][1][1], acc[c][1][2], acc[c][1][3], a[0], a[1], a[2], a[3], b2, b3);
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const float w0 = weights[c * kHeads + head], w1 = weights[c * kHeads + head + 8];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                float s = __fmaf_rn(w1, fmaxf(acc[c][n][2 + side], 0.0F), __fmul_rn(w0, fmaxf(acc[c][n][side], 0.0F)));
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) { s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFU, s, o)); }
                out[c][n][side] = s;
            }
        }
    }
}

template <int Pairs>
struct ScoreShared {
    bf16 queries[2 * Pairs][kHeads * kWidth];     // swizzled rows
    bf16 keys[2][kStepGroups * kWidth];           // two stages, swizzled rows
    float weights[2 * Pairs][kHeads];
    int groups[2 * Pairs];                        // scored groups of a column, 0 when it keeps all
};

// Grid (slices, column tiles of a row x rows). A CTA holds 2 * Pairs columns' queries and walks every
// gridDim.x-th step of 64 groups; warp (pair, page) scores one page for two columns.
template <int Pairs>
__global__ void __launch_bounds__(Pairs* kStepPages * 32)
    group_score_kernel(const bf16* queries, const float* weights, const bf16* pages, Slots at, ColumnBlock block,
                       float* scores, int stride) {
    constexpr int kThreads = Pairs * kStepPages * 32, kColumns = 2 * Pairs;
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto& sh      = *reinterpret_cast<ScoreShared<Pairs>*>(dynamic_shared);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int tiles = (block.columns + kColumns - 1) / kColumns;
    const int r = static_cast<int>(blockIdx.y) / tiles, first = static_cast<int>(blockIdx.y) % tiles * kColumns;
    const int live     = min(kColumns, block.columns - first);
    const int relative = r * block.columns + first;
    const std::int64_t absolute = block.absolute(relative, at.width);
    int most        = 0;
    unsigned scored = 0; // bit c: column c needs scores, so group_query_kernel wrote its queries
    for (int c = 0; c < live; ++c) {
        const int n = at.positions[absolute + c] / kGroupTokens;
        most        = max(most, n);
        scored |= (n > kPriorGroups ? 1U : 0U) << c;
        if (tid == c) { sh.groups[c] = n > kPriorGroups ? n : 0; }
    }
    const int steps = (most + kStepGroups - 1) / kStepGroups;
    if (most <= kPriorGroups || static_cast<int>(blockIdx.x) >= steps) { return; }
    for (int c = live; c < kColumns; ++c) {
        if (tid == c) { sh.groups[c] = 0; }
    }
    for (int i = tid; i < live * kHeads * kChunks; i += kThreads) {
        const int chunk = i % kChunks, h = i / kChunks % kHeads, c = i / (kChunks * kHeads);
        const auto* query = reinterpret_cast<const uint4*>(queries + (static_cast<std::int64_t>(relative + c) * kHeads + h) * kWidth + chunk * 8);
        *reinterpret_cast<uint4*>(sh.queries[c] + swizzled(h, chunk)) = (scored >> c & 1U) != 0 ? *query : make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < live * kHeads; i += kThreads) {
        sh.weights[i / kHeads][i % kHeads] = weights[absolute * kHeads + i];
    }
    const std::int32_t* table =
        at.tables + static_cast<std::int64_t>(at.table_rows[block.first_row + r]) * at.table_stride;
    const auto load = [&](int step, int stage) {
#pragma unroll
        for (int i = tid; i < kStepGroups * kChunks; i += kThreads) {
            const int chunk = i % kChunks, slot = i / kChunks;
            const int group  = step * kStepGroups + slot;
            const bool valid = group < most;
            const bf16* source =
                valid ? pages + (static_cast<std::int64_t>(table[group / kPageGroups]) * kPageGroups + group % kPageGroups) * kWidth + chunk * 8
                      : pages;
            cp_async_zfill<16, Cache::cg>(
                sh.keys[stage] + slot / kPageGroups * kPageGroups * kWidth + swizzled(slot % kPageGroups, chunk), source,
                valid ? 16 : 0);
        }
        cp_commit();
    };
    const int page = (tid >> 5) % kStepPages, pair = (tid >> 5) / kStepPages;
    int stage = 0;
    load(static_cast<int>(blockIdx.x), 0);
    __syncthreads(); // the staged queries, weights and bounds
    QueryFragments fragments[2];
    fragments[0].load(sh.queries[2 * pair]);
    fragments[1].load(sh.queries[2 * pair + 1]); // of an absent column: loaded, never used
    for (int step = static_cast<int>(blockIdx.x); step < steps; step += static_cast<int>(gridDim.x)) {
        const int next = step + static_cast<int>(gridDim.x);
        if (next < steps) {
            load(next, stage ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const int base = step * kStepGroups + page * kPageGroups;
        const int n0 = sh.groups[2 * pair], n1 = sh.groups[2 * pair + 1];
        if (base < max(n0, n1)) {
            const bf16* keys = sh.keys[stage] + page * kPageGroups * kWidth;
            float out[2][2][2];
            if (n1 > 0) {
                score_page<2>(fragments, sh.weights[2 * pair], keys, out);
            } else {
                score_page<1>(fragments, sh.weights[2 * pair], keys, reinterpret_cast<float(&)[1][2][2]>(out));
            }
            if (lane < 4) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float* row = scores + static_cast<std::size_t>(relative + 2 * pair + c) * stride;
                    const int n = c == 0 ? n0 : n1;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int group = base + 8 * (i >> 1) + 2 * lane + (i & 1);
                        if (group < n) { row[group] = out[c][i >> 1][i & 1]; }
                    }
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }
}

// ------------------------------------------------------------------------------------------------ host

int multiprocessors() {
    static const int count = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    return count;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

bool shaped(const Tensor& t, DType type, std::int64_t elements, int first) {
    return t.data != nullptr && t.dtype == type && t.is_contiguous() && t.numel() == elements && t.ne[0] == first;
}

Slots checked_slots(const GroupIndexBatch& b) {
    group_index_require(b.batch > 0 && b.width > 0, "the batch is empty");
    const std::int64_t columns = static_cast<std::int64_t>(b.batch) * b.width;
    group_index_require(shaped(b.positions, DType::I32, columns, static_cast<int>(columns)), "positions must be I32 [columns]");
    group_index_require(shaped(b.table_rows, DType::I32, b.batch, b.batch), "table_rows must be I32 [batch]");
    group_index_require(b.block_tables.data != nullptr && b.block_tables.dtype == DType::I32 &&
                            b.block_tables.is_contiguous(),
                        "block_tables must be I32 [pages per row, rows]");
    const bool rope = b.rope_positions.data != nullptr;
    group_index_require(!rope || shaped(b.rope_positions, DType::I32, 3 * columns, 3), "rope_positions must be I32 [3, columns]");
    return {static_cast<const std::int32_t*>(b.positions.data), static_cast<const std::int32_t*>(b.table_rows.data),
            static_cast<const std::int32_t*>(b.block_tables.data),
            rope ? static_cast<const std::int32_t*>(b.rope_positions.data) : nullptr, b.width, b.block_tables.ne[0]};
}

void require_pages(const GroupIndexState& state) {
    const Tensor& p = state.group_pages;
    group_index_require(p.data != nullptr && p.dtype == DType::BF16 && p.is_contiguous() && p.ne[0] == 32 &&
                            p.ne[1] == kPagedKVPageSize && p.ne[2] == 1,
                        "group_pages must be BF16 [32, 64, 1, pages]");
}

// Columns scored and selected per pass: bounds the score rows held in scratch.
constexpr int kPassColumns = 128;

struct SelectLayout {
    int stride;
    std::size_t queries, scores, topk, total;
};

SelectLayout select_layout(int columns, int max_context) {
    const auto align = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const auto pass  = static_cast<std::size_t>(std::min(columns, kPassColumns));
    SelectLayout l{};
    l.stride  = (max_context / kGroupTokens + 1 + 31) / 32 * 32;
    l.queries = 0;
    l.scores  = align(pass * kHeads * kWidth * sizeof(bf16));
    l.topk    = l.scores + align(pass * l.stride * sizeof(float));
    l.total   = l.topk + align(detail::group_topk_state_bytes(static_cast<int>(pass)));
    return l;
}

} // namespace

detail::GroupScorePlace detail::group_index_score_place(std::int32_t columns, std::int32_t max_context) {
    const SelectLayout l = select_layout(columns, max_context);
    return {l.scores, l.stride};
}

void group_index_update(const Tensor& raw_keys, const GroupIndexWeights& w, const GroupIndexState& state,
                        const GroupIndexBatch& batch, cudaStream_t stream) {
    const Slots at             = checked_slots(batch);
    const std::int64_t columns = static_cast<std::int64_t>(batch.batch) * batch.width;
    require_pages(state);
    group_index_require(shaped(raw_keys, DType::FP32, kWidth * columns, kWidth), "raw_keys must be FP32 [128, columns]");
    group_index_require(shaped(w.token_norm, DType::BF16, kWidth, kWidth), "token_norm must be BF16 [128]");
    group_index_require(shaped(w.value, DType::FP32, kWidth * kWidth, kWidth) && shaped(w.gate, DType::FP32, kWidth * kWidth, kWidth),
                        "value and gate must be FP32 [128, 128]");
    group_index_require(shaped(w.position_bias, DType::FP32, kWidth * kGroupTokens, kWidth), "position_bias must be FP32 [128, 4]");
    group_index_require(shaped(w.group_norm, DType::FP32, kWidth, kWidth), "group_norm must be FP32 [128]");
    group_index_require(w.eps > 0.0F && w.rope_theta > 0.0F, "eps and rope_theta must be positive");
    const Tensor& ring = state.recent_keys;
    group_index_require(ring.data != nullptr && ring.dtype == DType::FP32 && ring.is_contiguous() && ring.ne[0] == kWidth &&
                            ring.ne[1] == kRing && shaped(state.recent_rope, DType::I32, std::int64_t{3} * kRing * ring.ne[2], 3),
                        "recent_keys must be FP32 [128, 64, rows] and recent_rope I32 [3, 64, rows]");
    const auto* raw  = static_cast<const float*>(raw_keys.data);
    const auto* norm = static_cast<const bf16*>(w.token_norm.data);
    // Groups first: they read the ring slots that the append then rewrites. A call of `width` tokens completes
    // at most ceil(width / 4) groups.
    const int tiles = ceil_div(ceil_div(batch.width, kGroupTokens), kPoolGroups);
    const auto rows = static_cast<unsigned>(batch.batch);
    group_pool_kernel<<<dim3(static_cast<unsigned>(tiles), rows), dim3(kWidth), 0, stream>>>(
        raw, at, norm, static_cast<const float*>(w.value.data), static_cast<const float*>(w.gate.data),
        static_cast<const float*>(w.position_bias.data), static_cast<const float*>(w.group_norm.data), w.eps,
        inverse_frequencies(w.rope_theta), static_cast<const float*>(ring.data),
        static_cast<const std::int32_t*>(state.recent_rope.data), static_cast<bf16*>(state.group_pages.data));
    CUDA_CHECK(cudaGetLastError());
    group_append_kernel<<<dim3(static_cast<unsigned>(std::min(batch.width, kRing)), rows), dim3(kWidth), 0, stream>>>(
        raw, at, norm, w.eps, static_cast<float*>(ring.data), static_cast<std::int32_t*>(state.recent_rope.data));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t group_index_select_workspace_bytes(std::int32_t columns, std::int32_t max_context) {
    group_index_require(columns > 0 && max_context > 0, "columns and max_context must be positive");
    return select_layout(columns, max_context).total;
}

void group_index_select(const Tensor& raw_queries, const Tensor& head_weights, float rope_theta,
                        const GroupIndexState& state, const GroupIndexBatch& batch, std::int32_t max_context,
                        std::span<std::byte> workspace, Tensor& groups, Tensor& counts, cudaStream_t stream) {
    const Slots at             = checked_slots(batch);
    const std::int64_t columns = static_cast<std::int64_t>(batch.batch) * batch.width;
    require_pages(state);
    group_index_require(raw_queries.data != nullptr && raw_queries.dtype == DType::FP32 && raw_queries.is_contiguous() &&
                            raw_queries.numel() == columns * kHeads * kWidth,
                        "raw_queries must be FP32 [2048, columns]");
    group_index_require(shaped(head_weights, DType::FP32, columns * kHeads, kHeads), "head_weights must be FP32 [16, columns]");
    group_index_require(shaped(groups, DType::I32, columns * kGroupListEntries, kGroupListEntries), "groups must be I32 [512, columns]");
    group_index_require(shaped(counts, DType::I32, columns, static_cast<int>(columns)), "counts must be I32 [columns]");
    group_index_require(rope_theta > 0.0F && max_context > 0, "rope_theta and max_context must be positive");
    const SelectLayout l = select_layout(static_cast<int>(columns), max_context);
    group_index_require(workspace.data() != nullptr && workspace.size() >= l.total, "the workspace is too small");
    auto* queries = reinterpret_cast<bf16*>(workspace.data() + l.queries);
    auto* scores  = reinterpret_cast<float*>(workspace.data() + l.scores);
    const InverseFrequencies frequencies = inverse_frequencies(rope_theta);
    const int max_groups                 = max_context / kGroupTokens;
    const int max_steps                  = std::max(1, ceil_div(max_groups, kStepGroups));

    // Either one row's columns in passes, or several whole rows per pass.
    const int pass_columns = std::min(batch.width, kPassColumns), pass_rows = kPassColumns / pass_columns;
    for (int row = 0; row < batch.batch; row += pass_rows) {
        for (int column = 0; column < batch.width; column += pass_columns) {
            const ColumnBlock block{row, std::min(pass_rows, batch.batch - row), column,
                                    std::min(pass_columns, batch.width - column)};
            const int scored = block.rows * block.columns;
            if (max_groups > kPriorGroups) {
                group_query_kernel<<<dim3(static_cast<unsigned>(scored)), dim3(kWidth), 0, stream>>>(
                    static_cast<const float*>(raw_queries.data), at, block, frequencies, queries);
                CUDA_CHECK(cudaGetLastError());
                const auto score = [&]<int Pairs>() {
                    const int tiles  = block.rows * ceil_div(block.columns, 2 * Pairs);
                    const int slices = std::clamp(multiprocessors() * (Pairs == 4 ? 1 : 2) / tiles, 1, max_steps);
                    const int shared = detail::prepare_dynamic_shared<sizeof(ScoreShared<Pairs>), group_score_kernel<Pairs>, true>();
                    group_score_kernel<Pairs><<<dim3(static_cast<unsigned>(slices), static_cast<unsigned>(tiles)),
                                                dim3(Pairs * kStepPages * 32), shared, stream>>>(
                        queries, static_cast<const float*>(head_weights.data),
                        static_cast<const bf16*>(state.group_pages.data), at, block, scores, l.stride);
                    CUDA_CHECK(cudaGetLastError());
                };
                if (block.columns > 4) {
                    score.template operator()<4>();
                } else if (block.columns > 2) {
                    score.template operator()<2>();
                } else {
                    score.template operator()<1>();
                }
            }
            detail::group_topk(at.positions, batch.width, block.first_row, block.rows, block.first_column,
                               block.columns, scores, l.stride, max_groups, workspace.data() + l.topk,
                               static_cast<std::int32_t*>(groups.data), static_cast<std::int32_t*>(counts.data), stream);
        }
    }
}

void group_index_check_lists(const Tensor& positions, const Tensor& groups, const Tensor& counts, cudaStream_t stream) {
    const std::int64_t columns = positions.numel();
    group_index_require(shaped(positions, DType::I32, columns, static_cast<int>(columns)) &&
                            shaped(groups, DType::I32, columns * kGroupListEntries, kGroupListEntries) &&
                            shaped(counts, DType::I32, columns, static_cast<int>(columns)),
                        "the check needs I32 positions [columns], groups [512, columns] and counts [columns]");
    std::vector<std::int32_t> p(columns), n(columns), list(columns * kGroupListEntries);
    CUDA_CHECK(cudaMemcpyAsync(p.data(), positions.data, positions.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(n.data(), counts.data, counts.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(list.data(), groups.data, groups.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::int64_t c = 0; c < columns; ++c) {
        const std::int32_t* entry = &list[c * kGroupListEntries];
        const int own             = p[c] / kGroupTokens;
        bool good                 = n[c] == std::min(own, kPriorGroups) + 1 && entry[n[c] - 1] == own && entry[0] >= 0;
        for (int i = 1; good && i < kGroupListEntries; ++i) { good = i < n[c] ? entry[i - 1] < entry[i] : entry[i] == -1; }
        if (!good) {
            throw std::logic_error("group index: malformed list in column " + std::to_string(c) + " at position " + std::to_string(p[c]));
        }
    }
}

} // namespace infernix::ops
