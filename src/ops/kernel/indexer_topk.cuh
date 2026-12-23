#pragma once

// infernix::ops - DeepSeek-V4.1 / NemoChonk indexer top-k selection kernel (ds41_ref.py
// Layer.indexer). One block per query column. Short contexts use an exact bitonic score/position
// sort; full-selection columns compact their non-NaN positions in ascending order; general long
// contexts use a 3-pass (11+11+10 bit) radix selection matching the score-descending,
// position-ascending order and emitting selected positions in ascending order. The tie rule is
// lower position first.

#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace infernix::ops {

namespace indexer_topk_detail {

// Monotonic IEEE-754 float -> uint32 key (larger float -> larger key). Canonicalize -0.0 to +0.0
// so the two zeros compare equal, as the float tie rule requires.
__device__ __forceinline__ std::uint32_t order_key(float value) {
    if (value == 0.0F) { value = 0.0F; }
    const std::uint32_t u = __float_as_uint(value);
    return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

__device__ __forceinline__ bool ordered_before(float va, int pa, float vb, int pb) {
    if (pa == INT_MAX) return false;
    if (pb == INT_MAX) return true;
    return (va > vb) || (va == vb && pa < pb);
}

constexpr int kRadixThreads = 1024;
constexpr int kRadixWarps = kRadixThreads / 32;
constexpr int kRadixHistBins = 2048;

struct TopRadixShared {
    std::uint32_t hist[kRadixHistBins];
    std::uint32_t total_valid;
    std::uint32_t thr_bin;
    std::uint32_t need;
    std::uint32_t eq_total;
    int32_t wsum[32];
};

}  // namespace indexer_topk_detail

// For short contexts, sort the score/position pairs once instead of rescanning the entire score
// vector for every selected position. The first network orders by score descending, position
// ascending; a second network sorts the selected positions for the Op's ascending output.
__global__ void indexer_topk_small_kernel(const float* __restrict__ scores,
                                          const std::int32_t* __restrict__ lens,
                                          const std::uint8_t* __restrict__ blocks,
                                          std::int32_t* __restrict__ out, std::int32_t clen,
                                          std::int32_t columns, std::int32_t topk,
                                          std::int32_t offset, std::int32_t nb) {
    __shared__ float values[1024];
    __shared__ int positions[1024];
    __shared__ int has_nan;
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) return;
    int padded = 1;
    while (padded < clen) padded <<= 1;
    const int len = lens[t];

    if (blocks == nullptr && topk == clen) {
        // The normal score route is finite, so write the identity positions in parallel. Keep the
        // exact NaN behavior through the compact fallback, since NaNs are not candidates in the
        // repeated-max definition.
        if (tid == 0) { has_nan = 0; }
        __syncthreads();
        for (int d = tid; d < len && d < clen; d += static_cast<int>(blockDim.x)) {
            if (isnan(scores[d + clen * t])) { atomicExch(&has_nan, 1); }
        }
        __syncthreads();
        if (has_nan == 0) {
            for (int d = tid; d < topk; d += static_cast<int>(blockDim.x)) {
                out[d + topk * t] = d < len ? d + offset : -1;
            }
            return;
        }
        if (tid == 0) {
            int written = 0;
            for (int d = 0; d < (len < clen ? len : clen); ++d) {
                if (!isnan(scores[d + clen * t])) out[written++ + topk * t] = d + offset;
            }
            while (written < topk) out[written++ + topk * t] = -1;
        }
        return;
    }

    for (int d = tid; d < padded; d += static_cast<int>(blockDim.x)) {
        bool kept = d < len && (blocks == nullptr || blocks[(d >> 3) + nb * t] != 0);
        float score = kept ? scores[d + clen * t] : -INFINITY;
        int position = d < clen ? d : INT_MAX;
        // The repeated-max implementation ignores NaNs. Map them to its non-candidate sentinel.
        if (isnan(score)) position = INT_MAX;
        values[d] = score;
        positions[d] = position;
    }
    __syncthreads();

    for (int width = 2; width <= padded; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < padded; i += static_cast<int>(blockDim.x)) {
                const int other = i ^ stride;
                if (other > i) {
                    const bool ascending = (i & width) == 0;
                    const bool before = indexer_topk_detail::ordered_before(
                        values[i], positions[i], values[other], positions[other]);
                    if ((ascending && !before) || (!ascending && before)) {
                        const float value = values[i];
                        const int position = positions[i];
                        values[i] = values[other];
                        positions[i] = positions[other];
                        values[other] = value;
                        positions[other] = position;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Keep only the selected positions and pad the remaining lanes with an ascending-sort sentinel.
    for (int i = tid; i < padded; i += static_cast<int>(blockDim.x)) {
        positions[i] = i < topk ? positions[i] : INT_MAX;
    }
    __syncthreads();
    for (int width = 2; width <= padded; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < padded; i += static_cast<int>(blockDim.x)) {
                const int other = i ^ stride;
                if (other > i) {
                    const bool ascending = (i & width) == 0;
                    const int a = positions[i], b = positions[other];
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        positions[i] = b;
                        positions[other] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += static_cast<int>(blockDim.x)) {
        const int position = positions[i];
        out[i + topk * t] = position < len ? position + offset : -1;
    }
}

// Full selection (topk == clen, no block mask): every column position is selected, so scores
// cannot change the result. The normal finite-score route writes identity positions in parallel;
// NaNs are compacted out in ascending position order.
__global__ void indexer_topk_full_kernel(const float* __restrict__ scores,
                                        const std::int32_t* __restrict__ lens,
                                        std::int32_t* __restrict__ out, std::int32_t clen,
                                        std::int32_t columns, std::int32_t topk,
                                        std::int32_t offset) {
    __shared__ int has_nan;
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if (t >= columns) return;
    const int len = lens[t];
    if (tid == 0) { has_nan = 0; }
    __syncthreads();
    for (int d = tid; d < len && d < clen; d += bdim) {
        if (isnan(scores[d + clen * t])) { atomicExch(&has_nan, 1); }
    }
    __syncthreads();
    if (has_nan == 0) {
        for (int d = tid; d < topk; d += bdim) {
            out[d + topk * t] = d < len ? d + offset : -1;
        }
        return;
    }
    if (tid == 0) {
        int written = 0;
        for (int d = 0; d < (len < clen ? len : clen); ++d) {
            if (!isnan(scores[d + clen * t])) out[written++ + topk * t] = d + offset;
        }
        while (written < topk) out[written++ + topk * t] = -1;
    }
}

namespace indexer_topk_detail {

// Direct hardware shared-memory atomicAdd: on sm_121a (GB10), hardware SMEM atomics are 27-30%
// faster than emulated warp-leader peer aggregation because Pass 1/Pass 2 mantissa bins (and
// non-zero Pass 0 scores) scatter across 2048/1024 bins, where peer-aggregation serializes up to
// 32 warp-sync iterations per element.
__device__ __forceinline__ void hist_add_warp(std::uint32_t* hist, bool valid,
                                               std::uint32_t bin, int /*lane*/) {
    if (valid) { atomicAdd(&hist[bin], 1U); }
}

// Reverse suffix scan over the 2048-bin histogram: find the bin containing `want` (1-based from
// the highest key) and report the number of items strictly above it and equal to it.
__device__ __forceinline__ void find_thr_bin_2048(TopRadixShared& sm, std::uint32_t want) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b0 = tid * 2;
    const int b1 = b0 + 1;
    const std::uint32_t c0 = sm.hist[b0];
    const std::uint32_t c1 = sm.hist[b1];
    std::uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) sm.wsum[warp] = static_cast<int32_t>(pair_above);
    __syncthreads();
    std::uint32_t wv = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, wv, o);
        if (lane + o < 32) wv += y;
    }
    const std::uint32_t hi_val = __shfl_sync(0xFFFFFFFFU, wv, warp < 31 ? warp + 1 : 31);
    const std::uint32_t hi_warps = warp < 31 ? hi_val : 0U;
    const std::uint32_t above_b0 = pair_above + hi_warps;
    const std::uint32_t above_b1 = above_b0 - c0;
    const std::uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = static_cast<std::uint32_t>(b1);
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = static_cast<std::uint32_t>(b0);
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

// Reverse suffix scan over the 1024-bin histogram (one 10-bit bin per thread).
__device__ __forceinline__ void find_thr_bin_1024(TopRadixShared& sm, std::uint32_t want) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const std::uint32_t c0 = sm.hist[tid];
    std::uint32_t above = c0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) sm.wsum[warp] = static_cast<int32_t>(above);
    __syncthreads();
    std::uint32_t wv = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, wv, o);
        if (lane + o < 32) wv += y;
    }
    const std::uint32_t hi_val = __shfl_sync(0xFFFFFFFFU, wv, warp < 31 ? warp + 1 : 31);
    const std::uint32_t hi_warps = warp < 31 ? hi_val : 0U;
    const std::uint32_t at_or_above = above + hi_warps;
    const std::uint32_t strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = static_cast<std::uint32_t>(tid);
        sm.need = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ int block_excl_scan(int32_t* scratch, int cnt, int& total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    int wv = scratch[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xFFFFFFFFU, wv, 31);
    const int prev = __shfl_sync(0xFFFFFFFFU, wv, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? prev : 0;
    return before + (inc - cnt);
}

// Load four consecutive scores at [bidx, bidx+4). Every position below `clen` is a candidate:
// positions outside `len` or blocked by the block mask behave as score -inf (their masked key is
// order_key(-inf)), matching the repeated-max/oracle definition, and reachable NaNs are
// non-candidates. Candidate entries receive monotonic keys and set their bits in `vmask`.
__device__ __forceinline__ void load4_keys(const float* __restrict__ col, int clen, int len,
                                           const std::uint8_t* __restrict__ block_col,
                                           std::int64_t bidx, bool aligned16,
                                           std::uint32_t (&keys)[4], std::uint8_t& vmask) {
    keys[0] = keys[1] = keys[2] = keys[3] = 0U;
    vmask = 0U;
    const std::uint32_t neg_inf_key = order_key(-INFINITY);
    if (block_col == nullptr && aligned16 && bidx + 4 <= clen) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(col + bidx));
        const float v[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::int64_t d = bidx + q;
            if (d >= len) {
                keys[q] = neg_inf_key;
                vmask |= static_cast<std::uint8_t>(1U << q);
            } else if (!isnan(v[q])) {
                keys[q] = order_key(v[q]);
                vmask |= static_cast<std::uint8_t>(1U << q);
            }
        }
        return;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const std::int64_t d = bidx + q;
        if (d >= clen) break;
        const bool reachable =
            d < len && (block_col == nullptr || block_col[d >> 3] != 0);
        if (!reachable) {
            keys[q] = neg_inf_key;
            vmask |= static_cast<std::uint8_t>(1U << q);
            continue;
        }
        const float v = col[d];
        if (isnan(v)) continue;
        keys[q] = order_key(v);
        vmask |= static_cast<std::uint8_t>(1U << q);
    }
}

// Three-pass (11+11+10 bit) radix top-k for one score column, exact against the repeated-max
// (score descending, position ascending) contract. Emits selected positions in ascending order.
__global__ void __launch_bounds__(kRadixThreads)
    indexer_topk_radix_kernel(const float* __restrict__ scores,
                              const std::int32_t* __restrict__ lens,
                              const std::uint8_t* __restrict__ blocks,
                              std::int32_t* __restrict__ out, std::int32_t clen,
                              std::int32_t columns, std::int32_t topk, std::int32_t offset,
                              std::int32_t nb) {
    __shared__ TopRadixShared sm;
    __shared__ int32_t scan_a[32];
    __shared__ int32_t scan_b[32];

    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int len = min(max(lens[t], 0), clen);
    if (len <= 0) {
        for (int i = tid; i < topk; i += kRadixThreads) out[i + topk * t] = -1;
        return;
    }
    const int limit = clen;
    const float* col = scores + static_cast<std::int64_t>(clen) * t;
    const std::uint8_t* block_col =
        blocks != nullptr ? blocks + static_cast<std::int64_t>(nb) * t : nullptr;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(col) & 15U) == 0U);

    // Pass 0: histogram of the top 11 order-key bits over all valid entries.
    sm.hist[tid] = 0U;
    sm.hist[tid + kRadixThreads] = 0U;
    __syncthreads();
    for (std::int64_t chunk = 0; chunk < limit; chunk += static_cast<std::int64_t>(4 * kRadixThreads)) {
        const std::int64_t bidx =
            chunk + static_cast<std::int64_t>(tid) * 4;
        std::uint32_t keys[4];
        std::uint8_t vmask = 0U;
        load4_keys(col, limit, len, block_col, bidx, aligned16, keys, vmask);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok = ((vmask >> q) & 1U) != 0U;
            hist_add_warp(sm.hist, ok, ok ? (keys[q] >> 21) : 0U, lane);
        }
    }
    __syncthreads();

    // Total valid count (also detects the no-selection-cut case).
    {
        std::uint32_t pair = sm.hist[tid] + sm.hist[tid + kRadixThreads];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, pair, o);
            if (lane + o < 32) pair += y;
        }
        if (lane == 0) sm.wsum[tid >> 5] = static_cast<int32_t>(pair);
        __syncthreads();
        std::uint32_t wv = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, wv, o);
            if (lane + o < 32) wv += y;
        }
        if (tid == 0) sm.total_valid = wv;
        __syncthreads();
    }

    const bool select_all = sm.total_valid <= static_cast<std::uint32_t>(topk);
    std::uint32_t pre = 0U;
    std::uint32_t mask = 0U;
    std::uint32_t want_ties = 0U;
    if (!select_all) {
        find_thr_bin_2048(sm, static_cast<std::uint32_t>(topk));
        pre = sm.thr_bin << 21;
        mask = 0xFFE00000U;
        want_ties = sm.need;
        bool need_more = want_ties < sm.eq_total;

        if (need_more) {
            sm.hist[tid] = 0U;
            sm.hist[tid + kRadixThreads] = 0U;
            __syncthreads();
            for (std::int64_t chunk = 0; chunk < limit;
                 chunk += static_cast<std::int64_t>(4 * kRadixThreads)) {
                const std::int64_t bidx = chunk + static_cast<std::int64_t>(tid) * 4;
                std::uint32_t keys[4];
                std::uint8_t vmask = 0U;
                load4_keys(col, limit, len, block_col, bidx, aligned16, keys, vmask);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool ok = ((vmask >> q) & 1U) != 0U &&
                                    ((keys[q] & mask) == pre);
                    hist_add_warp(sm.hist, ok, ok ? ((keys[q] >> 10) & 0x7FFU) : 0U, lane);
                }
            }
            __syncthreads();
            find_thr_bin_2048(sm, want_ties);
            pre |= sm.thr_bin << 10;
            mask |= 0x001FFC00U;
            want_ties = sm.need;
            need_more = want_ties < sm.eq_total;
        }
        if (need_more) {
            sm.hist[tid] = 0U;
            __syncthreads();
            for (std::int64_t chunk = 0; chunk < limit;
                 chunk += static_cast<std::int64_t>(4 * kRadixThreads)) {
                const std::int64_t bidx = chunk + static_cast<std::int64_t>(tid) * 4;
                std::uint32_t keys[4];
                std::uint8_t vmask = 0U;
                load4_keys(col, limit, len, block_col, bidx, aligned16, keys, vmask);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool ok = ((vmask >> q) & 1U) != 0U &&
                                    ((keys[q] & mask) == pre);
                    hist_add_warp(sm.hist, ok, ok ? (keys[q] & 0x3FFU) : 0U, lane);
                }
            }
            __syncthreads();
            find_thr_bin_1024(sm, want_ties);
            pre |= sm.thr_bin;
            mask = 0xFFFFFFFFU;
            want_ties = sm.need;
        }
    }

    // Emit selected positions in ascending index order. Within a chunk, keep higher keys and the
    // first `want_ties` threshold-equal keys (lowest positions), using exact block prefix scans.
    int ties_taken = 0;
    int out_base = 0;
    for (std::int64_t chunk = 0; chunk < limit;
         chunk += static_cast<std::int64_t>(4 * kRadixThreads)) {
        const std::int64_t bidx = chunk + static_cast<std::int64_t>(tid) * 4;
        std::uint32_t keys[4];
        std::uint8_t vmask = 0U;
        load4_keys(col, limit, len, block_col, bidx, aligned16, keys, vmask);
        std::uint8_t above_m = 0U;
        std::uint8_t tie_m = 0U;
        int n_tie = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((vmask >> q) & 1U) {
                if (select_all) {
                    above_m = static_cast<std::uint8_t>(above_m | (1U << q));
                } else {
                    const std::uint32_t km = keys[q] & mask;
                    if (km > pre) {
                        above_m = static_cast<std::uint8_t>(above_m | (1U << q));
                    } else if (km == pre) {
                        tie_m = static_cast<std::uint8_t>(tie_m | (1U << q));
                        ++n_tie;
                    }
                }
            }
        }
        int all_t = 0;
        const int tie_off = block_excl_scan(scan_a, n_tie, all_t);
        std::uint8_t keep_m = above_m;
        int t_cur = ties_taken + tie_off;
        if (!select_all) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((tie_m >> q) & 1U) {
                    if (t_cur < static_cast<int>(want_ties)) {
                        keep_m = static_cast<std::uint8_t>(keep_m | (1U << q));
                    }
                    ++t_cur;
                }
            }
        }
        const int n_keep = __popc(static_cast<unsigned>(keep_m));
        int total_keep = 0;
        const int out_off = block_excl_scan(scan_b, n_keep, total_keep);
        int r_cur = out_base + out_off;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((keep_m >> q) & 1U) {
                const int position = static_cast<int>(bidx) + q;
                out[r_cur++ + topk * t] = position < len ? position + offset : -1;
            }
        }
        ties_taken += all_t;
        out_base += total_keep;
        __syncthreads();
    }
    for (int i = out_base + tid; i < topk; i += kRadixThreads) {
        out[i + topk * t] = -1;
    }
}

// --- Multi-CTA split-N exact radix top-k for deep context (clen >= 32768, blocks == nullptr) ---
inline constexpr int kSplitNThreads = 256;
inline constexpr int kSplitNWarpCnt = kSplitNThreads / 32; // 8

struct SplitTopKMeta {
    std::uint32_t pre;
    std::uint32_t mask;
    std::uint32_t want_ties;
    std::uint32_t total_valid;
    std::int32_t select_all;
    std::int32_t need_more;
};

__device__ __forceinline__ int block_excl_scan_256(int32_t* scratch, int cnt, int& total) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc        = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    int wv = (lane < kSplitNWarpCnt) ? scratch[lane] : 0;
#pragma unroll
    for (int o = 1; o < kSplitNWarpCnt; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, wv, o);
        if (lane >= o) wv += y;
    }
    total            = __shfl_sync(0xFFFFFFFFU, wv, kSplitNWarpCnt - 1);
    const int prev   = __shfl_sync(0xFFFFFFFFU, wv, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? prev : 0;
    return before + (inc - cnt);
}

__device__ __forceinline__ void split_bounds(int s, int splits, int clen,
                                             std::int64_t& s_beg, std::int64_t& s_end) {
    const std::int64_t chunk = (((static_cast<std::int64_t>(clen) + splits - 1) / splits) + 3) & ~3LL;
    s_beg                    = static_cast<std::int64_t>(s) * chunk;
    s_end                    = min(static_cast<std::int64_t>(clen), s_beg + chunk);
}

template <int kPass>
__global__ void __launch_bounds__(kSplitNThreads)
    indexer_topk_split_hist_kernel(const float* __restrict__ scores,
                                   const std::int32_t* __restrict__ lens,
                                   const SplitTopKMeta* __restrict__ meta,
                                   std::uint32_t* __restrict__ part_hist,
                                   std::int32_t clen, std::int32_t splits) {
    constexpr int kBins = (kPass == 2) ? 1024 : 2048;
    __shared__ std::uint32_t s_hist[kBins];

    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kPass > 0) {
        if (meta[t].select_all || !meta[t].need_more) return;
    }
    const int len = min(max(lens[t], 0), clen);
    if (len <= 0) return;

    for (int i = tid; i < kBins; i += kSplitNThreads) s_hist[i] = 0U;
    __syncthreads();

    std::int64_t s_beg = 0, s_end = 0;
    split_bounds(s, splits, clen, s_beg, s_end);
    const float* col     = scores + static_cast<std::int64_t>(clen) * t;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(col) & 15U) == 0U);
    const std::uint32_t pre  = (kPass > 0) ? meta[t].pre : 0U;
    const std::uint32_t mask = (kPass > 0) ? meta[t].mask : 0U;

    for (std::int64_t bidx = s_beg + static_cast<std::int64_t>(tid) * 4; bidx < s_end;
         bidx += static_cast<std::int64_t>(4 * kSplitNThreads)) {
        std::uint32_t keys[4];
        std::uint8_t vmask = 0U;
        load4_keys(col, static_cast<int>(s_end), len, nullptr, bidx, aligned16, keys, vmask);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (((vmask >> q) & 1U) == 0U) continue;
            if constexpr (kPass == 0) {
                atomicAdd(&s_hist[keys[q] >> 21], 1U);
            } else if constexpr (kPass == 1) {
                if ((keys[q] & mask) == pre) atomicAdd(&s_hist[(keys[q] >> 10) & 0x7FFU], 1U);
            } else {
                if ((keys[q] & mask) == pre) atomicAdd(&s_hist[keys[q] & 0x3FFU], 1U);
            }
        }
    }
    __syncthreads();

    std::uint32_t* dst =
        part_hist + (static_cast<std::int64_t>(t) * splits + s) * static_cast<std::int64_t>(kBins);
    for (int i = tid; i < kBins; i += kSplitNThreads) { dst[i] = s_hist[i]; }
}

template <int kPass>
__global__ void __launch_bounds__(kRadixThreads)
    indexer_topk_split_reduce_kernel(const std::uint32_t* __restrict__ part_hist,
                                     const std::int32_t* __restrict__ lens,
                                     SplitTopKMeta* __restrict__ meta,
                                     std::int32_t clen, std::int32_t topk, std::int32_t splits) {
    constexpr int kBins = (kPass == 2) ? 1024 : 2048;
    __shared__ TopRadixShared sm;

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int len  = min(max(lens[t], 0), clen);
    if (len <= 0) {
        if (kPass == 0 && tid == 0) {
            meta[t] = SplitTopKMeta{0U, 0U, 0U, 0U, 1, 0};
        }
        return;
    }
    if constexpr (kPass > 0) {
        if (meta[t].select_all || !meta[t].need_more) return;
    }

    const std::uint32_t* base =
        part_hist + static_cast<std::int64_t>(t) * splits * static_cast<std::int64_t>(kBins);
    if constexpr (kPass < 2) {
        std::uint32_t s0 = 0U, s1 = 0U;
        for (int s = 0; s < splits; ++s) {
            s0 += base[static_cast<std::int64_t>(s) * kBins + tid];
            s1 += base[static_cast<std::int64_t>(s) * kBins + tid + kRadixThreads];
        }
        sm.hist[tid]                 = s0;
        sm.hist[tid + kRadixThreads] = s1;
    } else {
        std::uint32_t s0 = 0U;
        for (int s = 0; s < splits; ++s) {
            s0 += base[static_cast<std::int64_t>(s) * kBins + tid];
        }
        sm.hist[tid] = s0;
    }
    __syncthreads();

    if constexpr (kPass == 0) {
        std::uint32_t pair = sm.hist[tid] + sm.hist[tid + kRadixThreads];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, pair, o);
            if (lane + o < 32) pair += y;
        }
        if (lane == 0) sm.wsum[tid >> 5] = static_cast<int32_t>(pair);
        __syncthreads();
        std::uint32_t wv = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t y = __shfl_down_sync(0xFFFFFFFFU, wv, o);
            if (lane + o < 32) wv += y;
        }
        if (tid == 0) sm.total_valid = wv;
        __syncthreads();
        if (sm.total_valid <= static_cast<std::uint32_t>(topk)) {
            if (tid == 0) {
                meta[t] = SplitTopKMeta{0U, 0U, 0U, sm.total_valid, 1, 0};
            }
            return;
        }
        find_thr_bin_2048(sm, static_cast<std::uint32_t>(topk));
        if (tid == 0) {
            meta[t] = SplitTopKMeta{sm.thr_bin << 21, 0xFFE00000U, sm.need, sm.total_valid, 0,
                                    sm.need < sm.eq_total ? 1 : 0};
        }
    } else if constexpr (kPass == 1) {
        find_thr_bin_2048(sm, meta[t].want_ties);
        if (tid == 0) {
            meta[t].pre |= sm.thr_bin << 10;
            meta[t].mask |= 0x001FFC00U;
            meta[t].want_ties = sm.need;
            meta[t].need_more = sm.need < sm.eq_total ? 1 : 0;
        }
    } else {
        find_thr_bin_1024(sm, meta[t].want_ties);
        if (tid == 0) {
            meta[t].pre |= sm.thr_bin;
            meta[t].mask      = 0xFFFFFFFFU;
            meta[t].want_ties = sm.need;
            meta[t].need_more = 0;
        }
    }
}

__global__ void __launch_bounds__(kSplitNThreads)
    indexer_topk_split_count_kernel(const float* __restrict__ scores,
                                    const std::int32_t* __restrict__ lens,
                                    const SplitTopKMeta* __restrict__ meta,
                                    std::int32_t* __restrict__ gt_cnt,
                                    std::int32_t* __restrict__ eq_cnt,
                                    std::int32_t clen, std::int32_t splits) {
    __shared__ int32_t s_wgt[kSplitNWarpCnt];
    __shared__ int32_t s_weq[kSplitNWarpCnt];

    const int s    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int len  = min(max(lens[t], 0), clen);
    if (len <= 0) {
        if (tid == 0) {
            gt_cnt[t * splits + s] = 0;
            eq_cnt[t * splits + s] = 0;
        }
        return;
    }

    const SplitTopKMeta m = meta[t];
    std::int64_t s_beg = 0, s_end = 0;
    split_bounds(s, splits, clen, s_beg, s_end);
    const float* col     = scores + static_cast<std::int64_t>(clen) * t;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(col) & 15U) == 0U);

    int my_gt = 0, my_eq = 0;
    for (std::int64_t bidx = s_beg + static_cast<std::int64_t>(tid) * 4; bidx < s_end;
         bidx += static_cast<std::int64_t>(4 * kSplitNThreads)) {
        std::uint32_t keys[4];
        std::uint8_t vmask = 0U;
        load4_keys(col, static_cast<int>(s_end), len, nullptr, bidx, aligned16, keys, vmask);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (((vmask >> q) & 1U) == 0U) continue;
            if (m.select_all) {
                ++my_gt;
            } else {
                const std::uint32_t km = keys[q] & m.mask;
                if (km > m.pre) ++my_gt;
                else if (km == m.pre) ++my_eq;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_gt += __shfl_down_sync(0xFFFFFFFFU, my_gt, o);
        my_eq += __shfl_down_sync(0xFFFFFFFFU, my_eq, o);
    }
    if (lane == 0) {
        s_wgt[warp] = my_gt;
        s_weq[warp] = my_eq;
    }
    __syncthreads();
    if (warp == 0) {
        int g = (lane < kSplitNWarpCnt) ? s_wgt[lane] : 0;
        int e = (lane < kSplitNWarpCnt) ? s_weq[lane] : 0;
#pragma unroll
        for (int o = kSplitNWarpCnt / 2; o > 0; o >>= 1) {
            g += __shfl_down_sync(0xFFFFFFFFU, g, o);
            e += __shfl_down_sync(0xFFFFFFFFU, e, o);
        }
        if (lane == 0) {
            gt_cnt[t * splits + s] = g;
            eq_cnt[t * splits + s] = e;
        }
    }
}

__global__ void __launch_bounds__(32)
    indexer_topk_split_prefix_kernel(const SplitTopKMeta* __restrict__ meta,
                                     const std::int32_t* __restrict__ gt_cnt,
                                     const std::int32_t* __restrict__ eq_cnt,
                                     std::int32_t* __restrict__ out_base_arr,
                                     std::int32_t* __restrict__ tie_base_arr,
                                     std::int32_t* __restrict__ total_out_arr,
                                     std::int32_t splits) {
    const int t = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0) return;
    const int want_ties = meta[t].select_all ? 0 : static_cast<int>(meta[t].want_ties);
    int out_acc         = 0;
    int tie_acc         = 0;
    for (int s = 0; s < splits; ++s) {
        const int g         = gt_cnt[t * splits + s];
        const int e         = eq_cnt[t * splits + s];
        const int rem_ties  = max(0, want_ties - tie_acc);
        const int take_ties = min(e, rem_ties);
        out_base_arr[t * splits + s] = out_acc;
        tie_base_arr[t * splits + s] = tie_acc;
        out_acc += g + take_ties;
        tie_acc += e;
    }
    total_out_arr[t] = out_acc;
}

__global__ void __launch_bounds__(kSplitNThreads)
    indexer_topk_split_emit_kernel(const float* __restrict__ scores,
                                   const std::int32_t* __restrict__ lens,
                                   const SplitTopKMeta* __restrict__ meta,
                                   const std::int32_t* __restrict__ out_base_arr,
                                   const std::int32_t* __restrict__ tie_base_arr,
                                   const std::int32_t* __restrict__ total_out_arr,
                                   std::int32_t* __restrict__ out,
                                   std::int32_t clen, std::int32_t topk, std::int32_t offset,
                                   std::int32_t splits) {
    __shared__ int32_t scan_a[kSplitNWarpCnt];
    __shared__ int32_t scan_b[kSplitNWarpCnt];

    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int len = min(max(lens[t], 0), clen);
    if (len <= 0) {
        if (s == 0) {
            for (int i = tid; i < topk; i += kSplitNThreads) out[i + topk * t] = -1;
        }
        return;
    }

    const SplitTopKMeta m = meta[t];
    std::int64_t s_beg = 0, s_end = 0;
    split_bounds(s, splits, clen, s_beg, s_end);
    const float* col     = scores + static_cast<std::int64_t>(clen) * t;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(col) & 15U) == 0U);

    int out_base   = out_base_arr[t * splits + s];
    int ties_taken = tie_base_arr[t * splits + s];
    for (std::int64_t chunk = s_beg; chunk < s_end;
         chunk += static_cast<std::int64_t>(4 * kSplitNThreads)) {
        const std::int64_t bidx = chunk + static_cast<std::int64_t>(tid) * 4;
        std::uint32_t keys[4];
        std::uint8_t vmask = 0U;
        load4_keys(col, static_cast<int>(s_end), len, nullptr, bidx, aligned16, keys, vmask);
        std::uint8_t above_m = 0U;
        std::uint8_t tie_m   = 0U;
        int n_tie            = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((vmask >> q) & 1U) {
                if (m.select_all) {
                    above_m = static_cast<std::uint8_t>(above_m | (1U << q));
                } else {
                    const std::uint32_t km = keys[q] & m.mask;
                    if (km > m.pre) {
                        above_m = static_cast<std::uint8_t>(above_m | (1U << q));
                    } else if (km == m.pre) {
                        tie_m = static_cast<std::uint8_t>(tie_m | (1U << q));
                        ++n_tie;
                    }
                }
            }
        }
        int all_t           = 0;
        const int tie_off   = block_excl_scan_256(scan_a, n_tie, all_t);
        std::uint8_t keep_m = above_m;
        int t_cur           = ties_taken + tie_off;
        if (!m.select_all) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((tie_m >> q) & 1U) {
                    if (t_cur < static_cast<int>(m.want_ties)) {
                        keep_m = static_cast<std::uint8_t>(keep_m | (1U << q));
                    }
                    ++t_cur;
                }
            }
        }
        const int n_keep  = __popc(static_cast<unsigned>(keep_m));
        int total_keep    = 0;
        const int out_off = block_excl_scan_256(scan_b, n_keep, total_keep);
        int r_cur         = out_base + out_off;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((keep_m >> q) & 1U) {
                const int position        = static_cast<int>(bidx) + q;
                out[r_cur++ + topk * t] = position < len ? position + offset : -1;
            }
        }
        ties_taken += all_t;
        out_base += total_keep;
        __syncthreads();
    }
    if (s == splits - 1) {
        const int tot = total_out_arr[t];
        for (int i = tot + tid; i < topk; i += kSplitNThreads) { out[i + topk * t] = -1; }
    }
}

}  // namespace indexer_topk_detail

}  // namespace infernix::ops
