#pragma once

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace infernix::ops {

inline constexpr int kContextQueryHeadDim  = 128;
inline constexpr int kContextQueryQHeads   = 32;
inline constexpr int kContextQueryKVHeads  = 8;
inline constexpr int kContextQueryGroup    = 4;
// Maximum split-KV partitions for context attention (capped at 64 in dense/context/launch.cu;
// replaces the 85 = 170/2 RTX 5090 SM constant).
inline constexpr int kContextQueryMaxSplit = 64;
// One warp merges one (query head, token) row, so a reduce CTA runs this many rows.
inline constexpr int kContextQueryReduceWarps = 4;

__device__ __forceinline__ int context_query_swz(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ unsigned context_query_swz_addr(unsigned lane_base, unsigned ck,
                                                           unsigned as, unsigned r) {
    return lane_base + ((ck | as) ^ r);
}

template <int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_q_index(int q_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(QHeads) * token);
}

template <int KVHeads = kContextQueryKVHeads>
__device__ __forceinline__ std::int64_t context_query_query_kv_index(int kv_head, int d,
                                                                     int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(KVHeads) * token);
}

template <int Tokens, int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_partial_index(int q_head, int d, int token,
                                                                    int split) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(QHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split));
}

template <int Tokens, int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_stat_index(int q_head, int token, int split) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(QHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split);
}

template <int Group = kContextQueryGroup>
__device__ __forceinline__ void context_query_row_to_qt(int row, int kv_head, int& q_head,
                                                        int& token) {
    token             = row / Group;
    const int q_local = row - token * Group;
    q_head            = kv_head * Group + q_local;
}

// On GB10 a split-KV CTA reserves 2 * KeyBlock * 128 * 2 bytes of dynamic SMEM (16 KiB at
// KeyBlock = 32, 32 KiB at 64), so registers, not SMEM, cap residency at 65,536 regs/SM.
// KeyBlock = 32 leaves SMEM slack, so clamping to 168 (4-warp) / 170 (<=3-warp) registers buys
// 3-4 CTAs/SM with zero spills; a 128-CTA T=16 split grid then runs as one wave on 48 SMs.
// A KeyBlock = 64 CTA holds 32 KiB, so a third resident CTA would need <= 170 registers, which
// ptxas only reaches by spilling (measured STACK 40-72 B) -- that route keeps its 2-CTA bound.
// Above 4 warps (>128 threads/CTA, e.g. GQA group=8 at T=9..16), cap at 1 block/SM to prevent spills.
template <int WarpsPerCta, int KeyBlock>
inline constexpr int kContextQueryMinBlocksPerSm =
    KeyBlock != 32 ? 2 : (WarpsPerCta <= 3 ? 4 : (WarpsPerCta == 4 ? 3 : 1));

template <typename ContextPolicy, int KeyBlock, int Threads, int KVHeads = kContextQueryKVHeads>
__device__ __forceinline__ void
context_query_stage_tile(__nv_bfloat16* dst, const __nv_bfloat16* context,
                         const __nv_bfloat16* query, int key0, int valid_keys, bool query_tile,
                         int kv_head, int physical_page, ContextPolicy& policy, int tid) {
    constexpr int VecsPerRow        = kContextQueryHeadDim / 8;
    const std::int64_t context_tile = policy.context_tile(kv_head, key0, physical_page);
    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
        const int row      = chunk / VecsPerRow;
        const int d        = (chunk - row * VecsPerRow) * 8;
        const bool live    = row < valid_keys;
        const int safe_row = live ? row : 0;
        const std::int64_t src_index =
            query_tile ? context_query_query_kv_index<KVHeads>(kv_head, d, safe_row)
                       : policy.context_index(context_tile, d, live ? key0 + row : 0, safe_row);
        const __nv_bfloat16* src = query_tile ? query + src_index : context + src_index;
        __nv_bfloat16* smem      = &dst[row * kContextQueryHeadDim + context_query_swz(row, d)];
        cp_async_zfill<16, Cache::cg>(smem, src, live ? 16 : 0);
    }
}

template <typename ContextPolicy, int KeyBlock, int Threads, int KVHeads = kContextQueryKVHeads>
__device__ __forceinline__ void
context_query_stage_v_tile(__half* dst, const __half* context, const __nv_bfloat16* query, int key0,
                           int valid_keys, bool query_tile, int kv_head, int physical_page,
                           ContextPolicy& policy, int tid) {
    constexpr int VecsPerRow = kContextQueryHeadDim / 8;
    if (query_tile) {
        for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
            const int row                = chunk / VecsPerRow;
            const int d                  = (chunk - row * VecsPerRow) * 8;
            const bool live              = row < valid_keys;
            const std::int64_t src_index = context_query_query_kv_index<KVHeads>(kv_head, d, live ? row : 0);
            const int4 values = live ? bf16x8_bits_to_f16x8_bits(load_vec<int4>(query + src_index))
                                     : make_int4(0, 0, 0, 0);
            store_vec(&dst[row * kContextQueryHeadDim + context_query_swz(row, d)], values);
        }
        return;
    }

    const std::int64_t context_tile = policy.context_tile(kv_head, key0, physical_page);
    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
        const int row      = chunk / VecsPerRow;
        const int d        = (chunk - row * VecsPerRow) * 8;
        const bool live    = row < valid_keys;
        const int safe_row = live ? row : 0;
        const std::int64_t src_index =
            policy.context_index(context_tile, d, live ? key0 + row : 0, safe_row);
        __half* smem = &dst[row * kContextQueryHeadDim + context_query_swz(row, d)];
        cp_async_zfill<16, Cache::cg>(smem, context + src_index, live ? 16 : 0);
    }
}

template <typename ContextPolicy, int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput,
          int QHeads = kContextQueryQHeads, int KVHeads = kContextQueryKVHeads, typename Partial>
__device__ __forceinline__ void context_query_split_partial_body(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ valid_columns,
    const __nv_bfloat16* __restrict__ context_k, const __half* __restrict__ context_v,
    ContextPolicy policy, int length, int max_context, int split_capacity, float scale,
    Partial* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out) {
    static_assert(std::is_same_v<Partial, float> || std::is_same_v<Partial, __nv_bfloat16>);
    static_assert(Tokens >= 1 && Tokens <= 16);
    static_assert(QHeads % KVHeads == 0);
    constexpr int Group = QHeads / KVHeads;
    static_assert(WarpsPerCta == (Tokens * Group + 15) / 16);
    static_assert(KeyBlock == 32 || KeyBlock == 64);

    constexpr int D             = kContextQueryHeadDim;
    constexpr int Wc            = WarpsPerCta;
    constexpr int Threads       = Wc * 32;
    constexpr int Br            = Wc * 16;
    constexpr int RowCount      = Tokens * Group;
    constexpr int QKNt          = KeyBlock / 8;
    constexpr int QKKs          = D / 16;
    constexpr int PVNt          = D / 8;
    constexpr int PVKs          = KeyBlock / 16;
    constexpr int RowBytes      = D * static_cast<int>(sizeof(__half));
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(RowCount <= Br);
    const int kv_head = static_cast<int>(blockIdx.x);
    const int split   = static_cast<int>(blockIdx.y);
    const int batch   = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(D) * QHeads * Tokens;
    constexpr std::int64_t QueryKvElements =
        static_cast<std::int64_t>(D) * KVHeads * Tokens;
    constexpr std::int64_t PartialElements = QueryElements;
    constexpr std::int64_t StatElements    = static_cast<std::int64_t>(QHeads) * Tokens;
    q += QueryElements * batch;
    query_k += QueryKvElements * batch;
    query_v += QueryKvElements * batch;
    out += QueryElements * batch;
    if constexpr (!DirectOutput) {
        partial_acc += PartialElements * split_capacity * batch;
        partial_m += StatElements * split_capacity * batch;
        partial_l += StatElements * split_capacity * batch;
    }
    const int valid = valid_columns[batch];
    if (kv_head >= KVHeads || split >= split_capacity || length < 0 ||
        length > max_context || valid < 0 || valid > Tokens) {
        return;
    }
    if (valid == 0) {
        if constexpr (DirectOutput) {
            constexpr int VecsPerKVHead = D * Group / 8;
            constexpr int OutputVecs    = Tokens * VecsPerKVHead;
            constexpr int TokenStride   = D * QHeads;
            for (int unit = tid; unit < OutputVecs; unit += Threads) {
                const int token  = unit / VecsPerKVHead;
                const int vector = unit - token * VecsPerKVHead;
                const int offset =
                    token * TokenStride + kv_head * (D * Group) + vector * 8;
                store_vec(&out[offset], make_int4(0, 0, 0, 0));
            }
        }
        // Split routes delegate physical-tail zeroing to the reduce kernel.
        return;
    }

    const int context_count = policy.context_count(length);
    const int context_start = length - context_count;
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    if (split >= active_splits) { return; }

    const int tile_begin =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * split) / active_splits);
    const int tile_end =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * (split + 1)) / active_splits);
    const bool owns_query        = split == active_splits - 1;
    const int context_tile_count = tile_end - tile_begin;
    const int iterations         = context_tile_count + (owns_query ? 1 : 0);

    policy.template prime<Tokens, KeyBlock>(context_tile_count, context_start, tile_begin, lane);

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* k_s = shared;
    __half* v_s        = reinterpret_cast<__half*>(shared + KeyBlock * D);

    // The two K/V buffers together hold at least Br rows. Use them once as Q staging, then retain
    // all Q MMA fragments in registers for the complete split.
    for (int chunk = tid; chunk < Br * (D / 8); chunk += Threads) {
        const int row = chunk / (D / 8);
        const int d   = (chunk - row * (D / 8)) * 8;
        int q_head = 0, token = 0;
        context_query_row_to_qt<Group>(row, kv_head, q_head, token);
        const bool live = row < RowCount && token < valid;
        const __nv_bfloat16* src =
            q + context_query_q_index<QHeads>(live ? q_head : 0, d, live ? token : 0);
        __nv_bfloat16* dst = &shared[row * D + context_query_swz(row, d)];
        cp_async_zfill<16, Cache::cg>(dst, src, live ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const int warp_row0   = warp * 16;
    const int row0        = warp_row0 + gid;
    const int row1        = row0 + 8;
    const int q_position0 = policy.query_position(row0 < RowCount ? row0 / Group : 0);
    const int q_position1 = policy.query_position(row1 < RowCount ? row1 / Group : 0);
    unsigned af_q[QKKs][4];
#pragma unroll
    for (int ks = 0; ks < QKKs; ++ks) {
        const int row = warp_row0 + a_rowoff;
        const int col = ks * 16 + a_coloff;
        ldmatrix_x4(af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3],
                    smem_addr(&shared[row * D + context_query_swz(row, col)]));
    }
    __syncthreads();

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int item = 0; item < 4; ++item) { acc[n][item] = 0.0f; }
    }
    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const unsigned v_sbase     = smem_addr(v_s);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    auto tile_metadata = [&](int iteration, bool& is_query, int& key0, int& valid_keys) {
        is_query = iteration >= context_tile_count;
        if (is_query) {
            key0       = 0;
            valid_keys = valid;
        } else {
            key0       = context_start + (tile_begin + iteration) * KeyBlock;
            valid_keys = min(KeyBlock, length - key0);
        }
    };
    bool current_is_query = false;
    int current_key0      = 0;
    int current_valid     = 0;
    tile_metadata(0, current_is_query, current_key0, current_valid);
    int current_page = 0;
    if constexpr (ContextPolicy::PageMapped) {
        current_page =
            current_is_query ? 0 : policy.template page<Tokens>(current_key0, lane, FullMask);
    }
    context_query_stage_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
        k_s, context_k, query_k, current_key0, current_valid, current_is_query, kv_head,
        current_page, policy, tid);
    cp_commit();

    for (int iteration = 0; iteration < iterations; ++iteration) {
        cp_wait<0>();
        __syncthreads();

        context_query_stage_v_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
            v_s, context_v, query_v, current_key0, current_valid, current_is_query, kv_head,
            current_page, policy, tid);
        cp_commit();

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < QKKs; ++ks) {
                unsigned bf[2];
                const int brow = nt * 8 + b_rin;
                const int bcol = ks * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(&k_s[brow * D + context_query_swz(brow, bcol)]));
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[ks][0],
                         af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[0], bf[1]);
            }
        }

        cp_wait<0>();
        __syncthreads();

        bool next_is_query = false;
        int next_key0      = 0;
        int next_valid     = 0;
        int next_page      = 0;
        if (iteration + 1 < iterations) {
            tile_metadata(iteration + 1, next_is_query, next_key0, next_valid);
            if constexpr (ContextPolicy::PageMapped) {
                next_page = next_is_query
                                ? 0
                                : (!current_is_query && (next_key0 >> 6) == (current_key0 >> 6)
                                       ? current_page
                                       : policy.template page<Tokens>(next_key0, lane, FullMask));
            }
            context_query_stage_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
                k_s, context_k, query_k, next_key0, next_valid, next_is_query, kv_head, next_page,
                policy, tid);
            cp_commit();
        }

        float block_m0 = -CUDART_INF_F;
        float block_m1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0       = nt * 8 + 2 * lid;
            const int col1       = col0 + 1;
            const bool row0_live = row0 < RowCount && row0 / Group < valid;
            const bool row1_live = row1 < RowCount && row1 / Group < valid;
            // A query tile's key is the query row of its column: the policy decides which query
            // rows a row sees (all of them, or those at or before it).
            const int token0 = row0 / Group;
            const int token1 = row1 / Group;
            const bool allow00 =
                row0_live && col0 < current_valid &&
                (current_is_query ? policy.allow_query(token0, col0)
                                  : policy.allow_context(q_position0, current_key0 + col0));
            const bool allow01 =
                row0_live && col1 < current_valid &&
                (current_is_query ? policy.allow_query(token0, col1)
                                  : policy.allow_context(q_position0, current_key0 + col1));
            const bool allow10 =
                row1_live && col0 < current_valid &&
                (current_is_query ? policy.allow_query(token1, col0)
                                  : policy.allow_context(q_position1, current_key0 + col0));
            const bool allow11 =
                row1_live && col1 < current_valid &&
                (current_is_query ? policy.allow_query(token1, col1)
                                  : policy.allow_context(q_position1, current_key0 + col1));
            score[nt][0] = allow00 ? score[nt][0] * scale : -CUDART_INF_F;
            score[nt][1] = allow01 ? score[nt][1] * scale : -CUDART_INF_F;
            score[nt][2] = allow10 ? score[nt][2] * scale : -CUDART_INF_F;
            score[nt][3] = allow11 ? score[nt][3] * scale : -CUDART_INF_F;
            block_m0     = fmaxf(block_m0, fmaxf(score[nt][0], score[nt][1]));
            block_m1     = fmaxf(block_m1, fmaxf(score[nt][2], score[nt][3]));
        }
        block_m0 = warp_max<4>(block_m0, FullMask);
        block_m1 = warp_max<4>(block_m1, FullMask);

        const float next_m0 = fmaxf(m0, block_m0);
        const float next_m1 = fmaxf(m1, block_m1);
        const float alpha0  = m0 == -CUDART_INF_F ? 0.0f : exp2_approx((m0 - next_m0) * Log2E);
        const float alpha1  = m1 == -CUDART_INF_F ? 0.0f : exp2_approx((m1 - next_m1) * Log2E);

        unsigned p_frag[PVKs][4];
        float block_l0 = 0.0f;
        float block_l1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 =
                score[nt][0] > -CUDART_INF_F ? exp2_approx((score[nt][0] - next_m0) * Log2E) : 0.0f;
            const float p01 =
                score[nt][1] > -CUDART_INF_F ? exp2_approx((score[nt][1] - next_m0) * Log2E) : 0.0f;
            const float p10 =
                score[nt][2] > -CUDART_INF_F ? exp2_approx((score[nt][2] - next_m1) * Log2E) : 0.0f;
            const float p11 =
                score[nt][3] > -CUDART_INF_F ? exp2_approx((score[nt][3] - next_m1) * Log2E) : 0.0f;
            block_l0 += p00 + p01;
            block_l1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_f16x2(p00, p01);
                p_frag[pk][1] = pack_f16x2(p10, p11);
            } else {
                p_frag[pk][2] = pack_f16x2(p00, p01);
                p_frag[pk][3] = pack_f16x2(p10, p11);
            }
        }
        block_l0 = warp_sum<4>(block_l0, FullMask);
        block_l1 = warp_sum<4>(block_l1, FullMask);

        l0 = l0 * alpha0 + block_l0;
        l1 = l1 * alpha1 + block_l1;
        m0 = next_m0;
        m1 = next_m1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        constexpr int PVTilePairs = (PVNt + 1) / 2;
        constexpr int PVLoads     = PVKs * PVTilePairs;
        unsigned vf[2][4];
        ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                      context_query_swz_addr(v_lane_base, 0u, v_as, v_r));
#pragma unroll
        for (int load = 0; load < PVLoads; ++load) {
            const int pk   = load / PVTilePairs;
            const int n2   = (load % PVTilePairs) * 2;
            const int cur  = load & 1;
            const int next = cur ^ 1;
            if (load + 1 < PVLoads) {
                const int next_pk = (load + 1) / PVTilePairs;
                const int next_n2 = ((load + 1) % PVTilePairs) * 2;
                ldmatrix_x4_t(vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                              context_query_swz_addr(
                                  v_lane_base + static_cast<unsigned>(next_pk * 16 * RowBytes),
                                  static_cast<unsigned>(next_n2 << 4), v_as, v_r));
            }
            mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0], p_frag[pk][1],
                    p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
            if (n2 + 1 < PVNt) {
                mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                        p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][2],
                        vf[cur][3]);
            }
        }

        current_is_query = next_is_query;
        current_key0     = next_key0;
        current_valid    = next_valid;
        current_page     = next_page;
    }

    if constexpr (!DirectOutput) {
        if (lid == 0) {
            const int row0 = warp_row0 + gid;
            const int row1 = row0 + 8;
            if (row0 < RowCount) {
                int q_head = 0, token = 0;
                context_query_row_to_qt<Group>(row0, kv_head, q_head, token);
                partial_m[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = m0;
                partial_l[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = l0;
            }
            if (row1 < RowCount) {
                int q_head = 0, token = 0;
                context_query_row_to_qt<Group>(row1, kv_head, q_head, token);
                partial_m[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = m1;
                partial_l[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = l1;
            }
        }
    }

#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0   = n * 8 + 2 * lid;
        const int row0 = warp_row0 + gid;
        const int row1 = row0 + 8;
        if (row0 < RowCount) {
            int q_head = 0, token = 0;
            context_query_row_to_qt<Group>(row0, kv_head, q_head, token);
            if constexpr (DirectOutput) {
                const float inv_l = l0 > 0.0f ? 1.0f / l0 : 0.0f;
                const auto dst    = context_query_q_index<QHeads>(q_head, d0, token);
                store_vec(&out[dst], pack_bf16x2(acc[n][0] * inv_l, acc[n][1] * inv_l));
            } else {
                const auto dst = context_query_partial_index<Tokens, QHeads>(q_head, d0, token, split);
                if constexpr (std::is_same_v<Partial, float>)
                    store_vec(&partial_acc[dst], make_float2(acc[n][0], acc[n][1]));
                else
                    store_vec(&partial_acc[dst], pack_bf16x2(acc[n][0], acc[n][1]));
            }
        }
        if (row1 < RowCount) {
            int q_head = 0, token = 0;
            context_query_row_to_qt<Group>(row1, kv_head, q_head, token);
            if constexpr (DirectOutput) {
                const float inv_l = l1 > 0.0f ? 1.0f / l1 : 0.0f;
                const auto dst    = context_query_q_index<QHeads>(q_head, d0, token);
                store_vec(&out[dst], pack_bf16x2(acc[n][2] * inv_l, acc[n][3] * inv_l));
            } else {
                const auto dst = context_query_partial_index<Tokens, QHeads>(q_head, d0, token, split);
                if constexpr (std::is_same_v<Partial, float>)
                    store_vec(&partial_acc[dst], make_float2(acc[n][2], acc[n][3]));
                else
                    store_vec(&partial_acc[dst], pack_bf16x2(acc[n][2], acc[n][3]));
            }
        }
    }
}

// Merges the split-KV partials for WarpsPerBlock (query head, token) rows per CTA: one warp owns a
// row and each lane takes four consecutive head dimensions. The row statistics need only warp
// collectives, so the merge has no block barrier and no 128-thread shared-memory tree, and each
// split's rescale weight is computed once and reused by its four output dimensions.
template <typename Partial, int Tokens, int KeyBlock, int WarpsPerBlock, int MaxSplits,
          int QHeads = kContextQueryQHeads>
__device__ __forceinline__ void
context_query_reduce_body(const Partial* __restrict__ partial_acc,
                          const float* __restrict__ partial_m, const float* __restrict__ partial_l,
                          int length, int context_count,
                          const std::int32_t* __restrict__ valid_columns, int max_context,
                          int split_capacity, __nv_bfloat16* __restrict__ out) {
    static_assert(std::is_same_v<Partial, float> || std::is_same_v<Partial, __nv_bfloat16>);
    static_assert(WarpsPerBlock >= 1 && WarpsPerBlock <= 8);
    static_assert(kContextQueryHeadDim == 4 * 32, "one warp covers a head at four dimensions/lane");
    constexpr unsigned Mask = 0xffffffffu;
    __shared__ float weights[WarpsPerBlock][MaxSplits];

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int batch      = static_cast<int>(blockIdx.z);
    const int output_row = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const int token      = output_row / QHeads;
    const int q_head     = output_row - token * QHeads;
    if (warp >= WarpsPerBlock || token >= Tokens) { return; }

    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(kContextQueryHeadDim) * QHeads * Tokens;
    constexpr std::int64_t StatElements = static_cast<std::int64_t>(QHeads) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    out += QueryElements * batch;

    const int d0             = lane * 4;
    const std::int64_t out_i = context_query_q_index<QHeads>(q_head, d0, token);
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
        store_vec(&out[out_i], make_uint2(0U, 0U));
        return;
    }

    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;

    float local_m = -CUDART_INF_F;
    for (int split = lane; split < active_splits; split += 32) {
        local_m = fmaxf(local_m, partial_m[context_query_stat_index<Tokens, QHeads>(q_head, token, split)]);
    }
    const float global_m = warp_max<32>(local_m, Mask);

    float local_l = 0.0f;
    for (int split = lane; split < active_splits; split += 32) {
        const auto stat      = context_query_stat_index<Tokens, QHeads>(q_head, token, split);
        const float weight   = expf(partial_m[stat] - global_m);
        weights[warp][split] = weight;
        local_l += partial_l[stat] * weight;
    }
    const float global_l = warp_sum<32>(local_l, Mask);
    __syncwarp(Mask);

    float numerator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int split = 0; split < active_splits; ++split) {
        const float weight = weights[warp][split];
        const auto src     = context_query_partial_index<Tokens, QHeads>(q_head, d0, token, split);
        if constexpr (std::is_same_v<Partial, float>) {
            const float4 value = load_vec<float4>(&partial_acc[src]);
            numerator[0] += value.x * weight;
            numerator[1] += value.y * weight;
            numerator[2] += value.z * weight;
            numerator[3] += value.w * weight;
        } else {
            float value[4];
            load_bf16x4(value, &partial_acc[src]);
            numerator[0] += value[0] * weight;
            numerator[1] += value[1] * weight;
            numerator[2] += value[2] * weight;
            numerator[3] += value[3] * weight;
        }
    }

    if (global_l <= 0.0f) {
        store_vec(&out[out_i], make_uint2(0U, 0U));
        return;
    }
    const std::uint32_t lo = pack_bf16x2(numerator[0] / global_l, numerator[1] / global_l);
    const std::uint32_t hi = pack_bf16x2(numerator[2] / global_l, numerator[3] / global_l);
    store_vec(&out[out_i], make_uint2(lo, hi));
}

} // namespace infernix::ops
