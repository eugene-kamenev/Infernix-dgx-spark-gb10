// Exact selection of a query's 511 best earlier groups plus its own (group_index_internal.h).
//
// The radix select is taken from a4501150/ninferpro @ 0245fa9d, src/ops/common/exact_topk_select.cu
// (Apache-2.0), itself moved out of Infernix's src/ops/qsa/qsa_select.cu. Changed here: a column's bound is
// position / 4 (its own group is not a candidate), scores may have either sign, and every column gets an
// explicit ascending list that ends with its own group, also when no group has to be dropped.

#include "ops/group_index/group_index_internal.h"

#include "core/device.h"
#include "infernix/ops/group_index.h"
#include "ops/common/score_id_order.cuh"

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

constexpr int kThreads      = 512;
constexpr int kBins         = 2048;
constexpr int kBinShift     = 21;
constexpr int kCandidates   = 4096;
constexpr int kMaxSlices    = 8;
constexpr int kSliceGroups  = 4096;

constexpr unsigned kFullMask = 0xFFFFFFFFU;

struct SelectShared {
    using Scan = cub::BlockScan<int, kThreads>;
    typename Scan::TempStorage scan;
    unsigned radix[256];
    int pick_digit, pick_above, pick_count; // radix_threshold's digit
    int bin, bin_above, bin_count;          // the score bin holding the top-th score
    unsigned candidates;                    // keys appended to this CTA's candidate buffer
    unsigned long long and_key, or_key;     // over this CTA's share of the bin's keys
    int last;                               // this CTA arrived last at its column
};

// The monotone bin of a finite score of either sign: bits [31:21] of its ordered bits.
__device__ __forceinline__ int score_bin(float score) {
    return static_cast<int>((ordered_score_bits(score) >> kBinShift) & (kBins - 1));
}

// First block of slice s of S over n blocks; multiples of 4 so float4 loads stay aligned.
__host__ __device__ __forceinline__ int slice_begin(int n, int s, int slices) {
    if (s >= slices) { return n; }
    return static_cast<int>((static_cast<std::int64_t>(n) * s / slices) & ~std::int64_t{3});
}

// Walks scores [lo, hi) of a column (lo a multiple of 4) in chunks of 128, each warp one chunk at
// a time with kWalkBatch chunks' loads in flight. Lane l sees scores base..base+3, base = lo +
// 128 chunk + 4 l; `valid` masks those < hi. Calls are warp-uniform.
constexpr int kWalkBatch = 4; // 128-score chunks each warp keeps in flight

template <int Warps, class Visit>
__device__ __forceinline__ void walk_scores(const float* column, int lo, int hi, Visit&& visit) {
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int chunks = (hi - lo + 127) / 128;
    for (int first = warp; first < chunks; first += Warps * kWalkBatch) {
        float4 v[kWalkBatch];
#pragma unroll
        for (int u = 0; u < kWalkBatch; ++u) {
            const int base = lo + (first + u * Warps) * 128 + 4 * lane;
            v[u]           = base < hi ? *reinterpret_cast<const float4*>(column + base)
                                       : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
#pragma unroll
        for (int u = 0; u < kWalkBatch; ++u) {
            const int chunk = first + u * Warps;
            if (chunk >= chunks) { break; }
            const int base    = lo + chunk * 128 + 4 * lane;
            const int left    = hi - base;
            const unsigned ok = left >= 4 ? 0xFU : left > 0 ? (1U << left) - 1 : 0U;
            visit(chunk, base, v[u], ok);
        }
    }
}

// Lanes 8m..8m+7 hold four flags each of scores 32m..32m+31 of a chunk; lane 8m returns the word.
__device__ __forceinline__ unsigned chunk_word(unsigned nibble, int lane) {
    unsigned word = nibble << (4 * (lane & 7));
    word |= __shfl_xor_sync(kFullMask, word, 1);
    word |= __shfl_xor_sync(kFullMask, word, 2);
    word |= __shfl_xor_sync(kFullMask, word, 4);
    return word;
}

__device__ void score_histogram(const float* column, int lo, int hi, unsigned* hist) {
    walk_scores<kThreads / 32>(column, lo, hi, [&](int, int, float4 v, unsigned ok) {
        const float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((ok >> k) & 1U) { atomicAdd(hist + score_bin(s[k]), 1U); }
        }
    });
}

// The bin holding the top-th highest score: sh.bin, the count above it and its own count.
__device__ void find_score_bin(const unsigned* hist, int top, SelectShared& sh) {
    const int tid = static_cast<int>(threadIdx.x);
    int count[4], local = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        count[k] = static_cast<int>(hist[kBins - 1 - 4 * tid - k]);
        local += count[k];
    }
    int above = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(local, above);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (above < top && top <= above + count[k]) {
            sh.bin       = kBins - 1 - 4 * tid - k;
            sh.bin_above = above;
            sh.bin_count = count[k];
        }
        above += count[k];
    }
    __syncthreads();
}

// One pass over scores [lo, hi): scores above the bin set their bit in `bitmap` (word w holds
// scores lo + 32 w ..), the bin's scores append their order keys to `candidates` (up to
// kCandidates; `count` counts them all) and fold into sh.and_key / sh.or_key.
__device__ void filter_scores(const float* column, int lo, int hi, int bin, unsigned* bitmap,
                              std::uint64_t* candidates, unsigned* count, SelectShared& sh) {
    const int lane             = static_cast<int>(threadIdx.x) % 32;
    unsigned long long and_key = ~0ULL, or_key = 0;
    walk_scores<kThreads / 32>(
        column, lo, hi, [&](int chunk, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
            unsigned above = 0, inside = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if ((ok >> k) & 1U) {
                    const int b = score_bin(s[k]);
                    above |= static_cast<unsigned>(b > bin) << k;
                    inside |= static_cast<unsigned>(b == bin) << k;
                }
            }
            const unsigned word = chunk_word(above, lane);
            if ((lane & 7) == 0) { bitmap[chunk * 4 + lane / 8] = word; }
            const int mine = __popc(inside);
            if (__any_sync(kFullMask, mine != 0)) {
                int inclusive = mine;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int other = __shfl_up_sync(kFullMask, inclusive, o);
                    if (lane >= o) { inclusive += other; }
                }
                unsigned start = 0;
                if (lane == 31) { start = atomicAdd(count, static_cast<unsigned>(inclusive)); }
                start    = __shfl_sync(kFullMask, start, 31);
                int slot = static_cast<int>(start) + inclusive - mine;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if ((inside >> k) & 1U) {
                        const std::uint64_t key = score_id_order_key(s[k], base + k);
                        if (slot < kCandidates) { candidates[slot] = key; }
                        ++slot;
                        and_key &= key;
                        or_key |= key;
                    }
                }
            }
        });
    const unsigned and_hi = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key >> 32));
    const unsigned and_lo = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key));
    const unsigned or_hi  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key >> 32));
    const unsigned or_lo  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key));
    if (lane == 0) {
        atomicAnd(&sh.and_key, (static_cast<unsigned long long>(and_hi) << 32) | and_lo);
        atomicOr(&sh.or_key, (static_cast<unsigned long long>(or_hi) << 32) | or_lo);
    }
}

// Keys of the candidate buffer.
struct CandidateKeys {
    const std::uint64_t* keys;
    int count;

    template <class F>
    __device__ __forceinline__ void for_each(F&& f) const {
        for (int i = static_cast<int>(threadIdx.x); i < count; i += kThreads) {
            f(keys[i]);
        }
    }
};

// Keys of the bin's scores, read from the column (when the bin exceeds the candidate buffer).
struct BinKeys {
    const float* column;
    int n;
    int bin;

    template <class F>
    __device__ __forceinline__ void for_each(F&& f) const {
        walk_scores<kThreads / 32>(
            column, 0, n, [&](int, int base, float4 v, unsigned ok) {
                const float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (((ok >> k) & 1U) && score_bin(s[k]) == bin) {
                        f(score_id_order_key(s[k], base + k));
                    }
                }
            });
    }
};

// Warp 0: the digit holding the `remaining`-th highest key among sh.radix's 256 bins.
__device__ __forceinline__ void choose_digit(SelectShared& sh, int remaining) {
    const int lane = static_cast<int>(threadIdx.x);
    int count[8], local = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        count[k] = static_cast<int>(sh.radix[255 - 8 * lane - k]);
        local += count[k];
    }
    int inclusive = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(kFullMask, inclusive, o);
        if (lane >= o) { inclusive += other; }
    }
    int above = inclusive - local;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (above < remaining && remaining <= above + count[k]) {
            sh.pick_digit = 255 - 8 * lane - k;
            sh.pick_above = above;
            sh.pick_count = count[k];
        }
        above += count[k];
    }
}

// The `needed`-th highest of a set of distinct 64-bit keys, as a threshold T: exactly `needed` keys
// of the set are >= T. Radix select, 8 bits a pass from the highest bit in which the keys differ
// (and_keys / or_keys over the set), stopping once a digit's keys are all taken. Block-wide.
template <class Keys>
__device__ std::uint64_t radix_threshold(const Keys& keys, int needed, std::uint64_t and_keys,
                                         std::uint64_t or_keys, SelectShared& sh) {
    const std::uint64_t differ = and_keys ^ or_keys;
    if (differ == 0) { return or_keys; } // a single key
    const int top      = 63 - __clzll(static_cast<long long>(differ));
    std::uint64_t mask = top == 63 ? 0 : ~((std::uint64_t{2} << top) - 1); // bits every key shares
    std::uint64_t prefix = or_keys & mask;
    int remaining        = needed;
    int high             = top;
    for (;;) {
        const int low             = high >= 7 ? high - 7 : 0;
        const unsigned digit_mask = (2U << (high - low)) - 1;
        for (int i = static_cast<int>(threadIdx.x); i < 256; i += kThreads) {
            sh.radix[i] = 0;
        }
        __syncthreads();
        keys.for_each([&](std::uint64_t key) {
            if ((key & mask) == prefix) {
                atomicAdd(&sh.radix[static_cast<unsigned>(key >> low) & digit_mask], 1U);
            }
        });
        __syncthreads();
        if (threadIdx.x < 32) { choose_digit(sh, remaining); }
        __syncthreads();
        remaining -= sh.pick_above;
        const bool done = sh.pick_count == remaining || low == 0;
        prefix |= static_cast<std::uint64_t>(sh.pick_digit) << low;
        mask |= static_cast<std::uint64_t>(digit_mask) << low;
        __syncthreads(); // every thread has read sh.pick_* before the next pass or caller reuses sh
        if (done) { return prefix; }
        high = low - 1;
    }
}

// Writes (bit positions of words[0..nwords)) in ascending order to out. Block-wide.
__device__ void compact_words(const unsigned* words, int nwords, std::int32_t* out, SelectShared& sh) {
    const int per   = (nwords + kThreads - 1) / kThreads;
    const int begin = min(nwords, static_cast<int>(threadIdx.x) * per);
    const int end   = min(nwords, begin + per);
    int local       = 0;
    for (int w = begin; w < end; ++w) { local += __popc(words[w]); }
    int offset = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(local, offset);
    for (int w = begin; w < end; ++w) {
        unsigned bits = words[w];
        while (bits != 0) {
            out[offset++] = 32 * w + (__ffs(static_cast<int>(bits)) - 1);
            bits &= bits - 1;
        }
    }
}

// Grid (slices, scored columns). Each CTA adds the histogram of its slice of the column into the column's
// global histogram (zeroed before the launch); the last CTA to arrive finds the bin of the 511th score,
// filters the column (bitmap above the bin, candidates in it), selects among the candidates by radix and
// writes the ids in ascending order.
__global__ void __launch_bounds__(kThreads)
    group_topk_kernel(const std::int32_t* positions, int width, int first_row, int first_column, int columns,
                      const float* scores, int stride, unsigned* histograms, unsigned* arrivals,
                      std::int32_t* groups, std::int32_t* counts) {
    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    __shared__ SelectShared sh;
    const int c     = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    const int slice = static_cast<int>(blockIdx.x), slices = static_cast<int>(gridDim.x);
    const int t     = (first_row + c / columns) * width + first_column + c % columns;
    const int n     = positions[t] / kGroupTokens;
    std::int32_t* list = groups + static_cast<std::size_t>(t) * kGroupListEntries;
    if (n <= kPriorGroups) {
        if (slice == 0) {
            for (int i = tid; i < kGroupListEntries; i += kThreads) { list[i] = i <= n ? i : -1; }
            if (tid == 0) { counts[t] = n + 1; }
        }
        return;
    }
    const float* column = scores + static_cast<std::size_t>(c) * stride;
    auto* hist = reinterpret_cast<unsigned*>(dynamic_smem); // [kBins], later the candidates
    for (int i = tid; i < kBins; i += kThreads) { hist[i] = 0; }
    __syncthreads();
    score_histogram(column, slice_begin(n, slice, slices), slice_begin(n, slice + 1, slices), hist);
    __syncthreads();
    unsigned* column_hist = histograms + static_cast<std::size_t>(c) * kBins;
    for (int i = tid; i < kBins; i += kThreads) {
        if (hist[i] != 0) { atomicAdd(column_hist + i, hist[i]); }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { sh.last = atomicAdd(arrivals + c, 1U) + 1 == static_cast<unsigned>(slices); }
    __syncthreads();
    if (sh.last == 0) { return; }
    __threadfence();

    for (int i = tid; i < kBins; i += kThreads) { hist[i] = __ldcg(column_hist + i); }
    if (tid == 0) {
        sh.candidates = 0;
        sh.and_key    = ~0ULL;
        sh.or_key     = 0;
    }
    __syncthreads();
    find_score_bin(hist, kPriorGroups, sh);
    const int bin = sh.bin, needed = kPriorGroups - sh.bin_above, in_bin = sh.bin_count;
    auto* candidates = reinterpret_cast<std::uint64_t*>(dynamic_smem); // the histogram has been read
    auto* bitmap = reinterpret_cast<unsigned*>(dynamic_smem + sizeof(std::uint64_t) * kCandidates);
    filter_scores(column, 0, n, bin, bitmap, candidates, &sh.candidates, sh);
    __syncthreads();
    const bool buffered         = in_bin <= kCandidates;
    const std::uint64_t and_key = sh.and_key, or_key = sh.or_key;
    const std::uint64_t threshold =
        buffered ? radix_threshold(CandidateKeys{candidates, in_bin}, needed, and_key, or_key, sh)
                 : radix_threshold(BinKeys{column, n, bin}, needed, and_key, or_key, sh);
    if (buffered) {
        for (int i = tid; i < in_bin; i += kThreads) {
            const std::uint64_t key = candidates[i];
            if (key >= threshold) {
                const int id = id_from_order_key(key);
                atomicOr(bitmap + id / 32, 1U << (id % 32));
            }
        }
    } else {
        const int lane = tid % 32;
        walk_scores<kThreads / 32>(column, 0, n, [&](int chunk, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
            unsigned chosen  = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (((ok >> k) & 1U) && score_bin(s[k]) == bin &&
                    score_id_order_key(s[k], base + k) >= threshold) {
                    chosen |= 1U << k;
                }
            }
            const unsigned word = chunk_word(chosen, lane);
            if ((lane & 7) == 0) { bitmap[chunk * 4 + lane / 8] |= word; }
        });
    }
    __syncthreads();
    compact_words(bitmap, (n + 31) / 32, list, sh);
    if (tid == 0) {
        list[kPriorGroups] = n;
        counts[t]          = kGroupListEntries;
    }
}

} // namespace

std::size_t group_topk_state_bytes(int columns) {
    return sizeof(std::uint32_t) * static_cast<std::size_t>(columns) * (kBins + 1);
}

void group_topk(const std::int32_t* positions, int width, int first_row, int rows, int first_column,
                int columns, const float* scores, int stride, int max_groups, void* state,
                std::int32_t* groups, std::int32_t* counts, cudaStream_t stream) {
    const int scored = rows * columns;
    auto* words      = static_cast<std::uint32_t*>(state);
    CUDA_CHECK(cudaMemsetAsync(state, 0, group_topk_state_bytes(scored), stream));
    static const int sms = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    // One bit per group, whole 128-score chunks, after the candidate buffer.
    const std::size_t smem = sizeof(std::uint64_t) * kCandidates + 16 * ((max_groups + 127) / 128 + 1);
    if (smem > 40 * 1024) { // contexts past roughly 256K tokens
        CUDA_CHECK(cudaFuncSetAttribute(group_topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
    }
    const int slices = std::clamp(std::min((max_groups + kSliceGroups - 1) / kSliceGroups,
                                           (4 * sms + scored - 1) / scored),
                                  1, kMaxSlices);
    group_topk_kernel<<<dim3(static_cast<unsigned>(slices), static_cast<unsigned>(scored)), dim3(kThreads), smem,
                        stream>>>(positions, width, first_row, first_column, columns, scores, stride, words,
                                  words + static_cast<std::size_t>(scored) * kBins, groups, counts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
