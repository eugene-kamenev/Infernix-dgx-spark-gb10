#pragma once

#include "ops/softmax_attention/common/context_query.cuh"
#include "core/pdl.cuh"

namespace infernix::ops {

template <bool Cyclic = true>
struct SlidingWindowAttentionPolicy {
    static constexpr bool PageMapped = false;

    const std::int32_t* positions;
    int padded_context;
    // When Cyclic: ring mask (window - 1); otherwise unused (linear full context).
    int window_mask;
    // Causal: a query row sees the query rows at or before it; otherwise every live query row.
    bool causal;

    __device__ __forceinline__ int context_count(int value) const {
        if constexpr (Cyclic) {
            return min(value, window_mask);
        } else {
            return value;
        }
    }

    __device__ __forceinline__ int query_position(int token) const { return positions[token]; }

    __device__ __forceinline__ bool allow_context(int query, int key) const {
        if constexpr (Cyclic) {
            return key >= query - window_mask;
        } else {
            return true;
        }
    }

    __device__ __forceinline__ bool allow_query(int query_token, int key_token) const {
        return !causal || key_token <= query_token;
    }

    __device__ __forceinline__ std::int64_t context_tile(int kv_head, int, int) const {
        return static_cast<std::int64_t>(kContextQueryHeadDim) * padded_context * kv_head;
    }

    __device__ __forceinline__ std::int64_t context_index(std::int64_t tile, int d, int position,
                                                          int) const {
        const int slot = Cyclic ? (position & window_mask) : position;
        return tile + d + static_cast<std::int64_t>(kContextQueryHeadDim) * slot;
    }

    template <int Tokens, int KeyBlock>
    __device__ __forceinline__ void prime(int, int, int, int) {}
};

// DirectOutput with Cyclic=false (layer 4 full context at length <= 96, <= 64 CTAs on 48 SMs)
// runs at <= 2 CTAs/SM anyway; allowing 2 blocks/SM (2 warps/subpartition -> 255 regs) at
// WarpsPerCta=3 avoids the stack spill ptxas hits under the 3-warp/subpartition 168-reg clamp
// while keeping 4 blocks/SM on every split-KV and cyclic kernel.
template <int WarpsPerCta, int KeyBlock, bool DirectOutput, bool Cyclic>
inline constexpr int kSlidingWindowMinBlocksPerSm =
    (!Cyclic && DirectOutput && KeyBlock == 32 && WarpsPerCta == 3)
        ? 2
        : kContextQueryMinBlocksPerSm<WarpsPerCta, KeyBlock>;

template <int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput,
          int QHeads = kContextQueryQHeads, int KVHeads = kContextQueryKVHeads,
          bool Cyclic = true>
__launch_bounds__(WarpsPerCta * 32,
                  kSlidingWindowMinBlocksPerSm<WarpsPerCta, KeyBlock, DirectOutput, Cyclic>)
    __global__ void sliding_window_attention_split_partial_kernel(
        const __nv_bfloat16* q, const __nv_bfloat16* query_k,
        const __nv_bfloat16* query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ lanes,
        const __nv_bfloat16* context_k, const __half* context_v,
        int padded_context, int window_mask, bool causal, int max_context, int split_capacity,
        float scale, float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l, __nv_bfloat16* __restrict__ out) {
    pdl::enter_streaming();
    const int batch = static_cast<int>(blockIdx.z);
    const std::int64_t lane_elements =
        static_cast<std::int64_t>(kContextQueryHeadDim) * padded_context * KVHeads;
    context_k += lane_elements * lanes[batch];
    context_v += lane_elements * lanes[batch];
    const std::int32_t* batch_positions = positions + static_cast<std::int64_t>(Tokens) * batch;
    SlidingWindowAttentionPolicy<Cyclic> policy{
        .positions      = batch_positions,
        .padded_context = padded_context,
        .window_mask    = window_mask,
        .causal         = causal,
    };
    context_query_split_partial_body<SlidingWindowAttentionPolicy<Cyclic>, Tokens, WarpsPerCta,
                                     KeyBlock, DirectOutput, QHeads, KVHeads>(
        q, query_k, query_v, valid_columns, context_k, context_v, policy,
        DirectOutput && valid_columns[batch] == 0 ? 0 : batch_positions[0], max_context,
        split_capacity, scale, partial_acc, partial_m, partial_l, out);
}

template <int Tokens, int KeyBlock, int WarpsPerBlock, int QHeads = kContextQueryQHeads>
__launch_bounds__(WarpsPerBlock * 32, 2) __global__ void sliding_window_attention_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, int window_mask, int max_context,
    int split_capacity, __nv_bfloat16* __restrict__ out) {
    pdl::enter();
    const int length =
        positions[static_cast<std::int64_t>(Tokens) * static_cast<int>(blockIdx.z)];
    const int context_count = window_mask > 0 ? min(length, window_mask) : length;
    context_query_reduce_body<float, Tokens, KeyBlock, WarpsPerBlock, 32, QHeads>(
        partial_acc, partial_m, partial_l, length, context_count, valid_columns,
        max_context, split_capacity, out);
}

} // namespace infernix::ops
