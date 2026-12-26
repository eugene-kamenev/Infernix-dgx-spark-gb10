#include "ops/softmax_attention/sliding_window/launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/softmax_attention/sliding_window/kernel.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

template <int Tokens, int QHeads, int KVHeads, class Launch>
void dispatch_token_case(Launch&& launch) {
    constexpr int Group = QHeads / KVHeads;
    constexpr int Warps = (Tokens * Group + 15) / 16;
    launch.template operator()<Tokens, Warps, QHeads, KVHeads>();
}

template <int QHeads, int KVHeads, class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(TOKENS)                                         \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS, QHeads, KVHeads>(launch);                                      \
        return
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(1);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(2);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(3);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(4);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(5);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(6);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(7);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(8);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(9);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(10);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(11);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(12);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(13);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(14);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(15);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(16);
        INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(24);
#undef INFERNIX_SLIDING_WINDOW_ATTENTION_TOKEN_CASE
    default:
        throw std::invalid_argument("sliding_window_attention: unsupported T");
    }
}

} // namespace

namespace {

template <bool PaddedToPacked>
__global__ void __launch_bounds__(256)
sliding_window_pad_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                               int rows, int heads, int tokens, int padded, int batch) {
    const int from_t = PaddedToPacked ? padded : tokens;
    const int to_t   = PaddedToPacked ? tokens : padded;
    const std::int64_t total =
        static_cast<std::int64_t>(rows) * heads * to_t * batch;
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) { return; }
    std::int64_t lane = index;
    const int d = static_cast<int>(lane % rows);
    lane /= rows;
    const int h = static_cast<int>(lane % heads);
    lane /= heads;
    const int t = static_cast<int>(lane % to_t);
    const int b = static_cast<int>(lane / to_t);
    const std::int64_t src_index =
        d + static_cast<std::int64_t>(rows) *
                (h + static_cast<std::int64_t>(heads) * (t + static_cast<std::int64_t>(from_t) * b));
    if (PaddedToPacked || t < tokens) {
        dst[index] = src[src_index];
    } else {
        dst[index] = __float2bfloat16(0.0F);
    }
}

__global__ void __launch_bounds__(256)
sliding_window_pad_positions_kernel(const std::int32_t* __restrict__ src, std::int32_t* __restrict__ dst,
                                    int tokens, int padded, int batch) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= padded * batch) { return; }
    const int t = index % padded;
    const int b = index / padded;
    dst[index] = src[(t < tokens ? t : tokens - 1) + tokens * b];
}

} // namespace

void sliding_window_pad_bf16_launch(const void* src, void* dst, int rows, int heads, int tokens,
                                    int padded, int batch, bool padded_to_packed, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * heads *
                               (padded_to_packed ? tokens : padded) * batch;
    if (total <= 0) { return; }
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    if (padded_to_packed) {
        sliding_window_pad_bf16_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), rows, heads,
            tokens, padded, batch);
    } else {
        sliding_window_pad_bf16_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), rows, heads,
            tokens, padded, batch);
    }
    CUDA_CHECK(cudaGetLastError());
}

void sliding_window_pad_positions_launch(const std::int32_t* src, std::int32_t* dst, int tokens,
                                         int padded, int batch, cudaStream_t stream) {
    const int total = padded * batch;
    if (total <= 0) { return; }
    sliding_window_pad_positions_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        src, dst, tokens, padded, batch);
    CUDA_CHECK(cudaGetLastError());
}

SlidingWindowAttentionPlan
sliding_window_attention_resolve_plan(std::uint32_t window, SlidingWindowMask mask,
                                      std::int32_t tokens, std::int32_t batch,
                                      SlidingWindowAttentionExecutionEnvelope envelope,
                                      AttentionHeadGeometry geometry) {
    if (window != 0 && window != 2048 && window != 4096 && window != 8192) {
        throw std::invalid_argument("sliding_window_attention plan: unsupported window");
    }
    if (geometry.head_dim != kContextQueryHeadDim ||
        !((geometry.query_heads == 32 && geometry.kv_heads == 8) ||
          (geometry.query_heads == 24 && geometry.kv_heads == 8) ||
          (geometry.query_heads == 16 && geometry.kv_heads == 2))) {
        throw std::invalid_argument("sliding_window_attention plan: unsupported head geometry");
    }
    if (window == 0 && !(geometry.query_heads == 24 && geometry.kv_heads == 8)) {
        throw std::invalid_argument(
            "sliding_window_attention plan: full linear context requires 24/8 head geometry");
    }
    if (tokens < 1 || tokens > 24 || batch < 1 || batch > 8) {
        throw std::invalid_argument(
            "sliding_window_attention plan: T must be 1..24 and B must be 1..8");
    }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("sliding_window_attention plan: invalid envelope");
    }
    // Keep enough independent KV-head CTAs for small batches, but limit repeated Q loads,
    // FP32 partial writes and merge traffic as the batch/query block grows.
    const int direct_context_limit = window == 2048 && tokens > 8 && batch >= 6 ? 128 : 96;
    // The direct-output form keeps the whole score/accumulator live in registers; its wide-T
    // instantiations spill (T=17..22). Wide blocks always take the split-KV route, whose output is
    // the same after the merge.
    const bool direct = tokens <= 16 && envelope.max_context <= static_cast<std::uint32_t>(direct_context_limit);
    constexpr int key_block          = 32;
    const int reduce_warps           = 4;
    const std::uint32_t context_rows =
        window > 0 ? std::min(envelope.max_context, window - 1u) : envelope.max_context;
    const std::int32_t context_tiles = (context_rows + key_block - 1u) / key_block;
    int split_limit = 24;
    if (geometry.kv_heads == 8) {
        // GB10 (48 SMs, 4 CTAs/SM = 192 CTAs/wave): with KH=8, wave-exact CTA counts require
        // split_limit * batch to be a multiple of 6 (24*1=24 -> 192 CTAs, 12*2=24 -> 192 CTAs,
        // 6*3=18 -> 144 CTAs, 6*4=24 -> 192 CTAs, 3*8=24 -> 192 CTAs).
        if (batch == 1) {
            split_limit = 24;
        } else if (batch == 2) {
            split_limit = 12;
        } else if (batch <= 4) {
            split_limit = 6;
        } else {
            split_limit = 3;
        }
    } else if (tokens <= 4) {
        split_limit = batch <= 2 ? 32 : batch <= 6 ? 16 : 8;
    } else if (tokens <= 8) {
        split_limit = batch == 1 ? 32 : batch == 2 ? 16 : 8;
        if (batch >= 6) split_limit = std::min(split_limit, std::max(4, context_tiles / 4));
    } else {
        split_limit = batch <= 2 ? 16 : batch <= 5 ? 8 : 4;
        if (batch >= 2) {
            const int tiles_per_split = batch == 2 ? 2 : 4;
            split_limit = std::min(split_limit, std::max(4, context_tiles / tiles_per_split));
        }
    }
    const std::int32_t group = geometry.query_heads / geometry.kv_heads;
    return {
        .route =
            direct ? SlidingWindowAttentionRoute::Direct : SlidingWindowAttentionRoute::SplitKv,
        .tokens         = tokens,
        .warps          = (tokens * group + 15) / 16,
        .query_heads    = geometry.query_heads,
        .kv_heads       = geometry.kv_heads,
        .key_block      = key_block,
        .reduce_warps   = reduce_warps,
        .split_capacity = direct ? 1 : std::min(split_limit, std::max(1, context_tiles)),
        .max_context    = static_cast<std::int32_t>(envelope.max_context),
        .window         = static_cast<std::int32_t>(window),
        .causal         = mask == SlidingWindowMask::Causal,
    };
}

const char* sliding_window_attention_route_name(SlidingWindowAttentionRoute route) {
    switch (route) {
    case SlidingWindowAttentionRoute::Direct:
        return "direct";
    case SlidingWindowAttentionRoute::SplitKv:
        return "split_kv";
    }
    return "unknown";
}

void sliding_window_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     const Tensor& lanes, float scale,
                                     const CyclicKVCacheLayerView& context,
                                     const SlidingWindowAttentionPlan& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream) {
    const bool direct      = plan.route == SlidingWindowAttentionRoute::Direct;
    const bool valid_cache = plan.window > 0
                                 ? context.capacity == static_cast<std::uint32_t>(plan.window)
                                 : (context.capacity > 0U &&
                                    context.capacity >= static_cast<std::uint32_t>(plan.max_context));
    if ((plan.window != 0 && plan.window != 2048 && plan.window != 4096 && plan.window != 8192) ||
        !valid_cache ||
        q.ne[1] != plan.query_heads || query_k.ne[1] != plan.kv_heads ||
        context.num_kv_heads != static_cast<std::uint32_t>(plan.kv_heads) ||
        plan.key_block != 32 || plan.reduce_warps != 4 ||
        plan.split_capacity < 1 || plan.split_capacity > kSlidingWindowMaxSplits ||
        (direct && plan.split_capacity != 1))
        throw std::invalid_argument("sliding_window_attention: inconsistent plan");
    const int window_mask = plan.window > 0 ? plan.window - 1 : 0;
    const auto launch_with_heads = [&]<int QHeads, int KVHeads, bool Cyclic>() {
        dispatch_tokens<QHeads, KVHeads>(q.ne[2], [&]<int Tokens, int Warps, int QH, int KH>() {
            constexpr int KeyBlock = 32;
            constexpr std::size_t SmemBytes =
                std::max<std::size_t>(2U * KeyBlock, static_cast<std::size_t>(Warps) * 16U) *
                kContextQueryHeadDim * sizeof(__nv_bfloat16);
            if (plan.warps != Warps)
                throw std::invalid_argument("sliding_window_attention: inconsistent query layout");
            // Window determines visibility and ring addressing (0 = full linear context), not the MMA storage layout.
            const auto partial = [&]<bool Direct>() {
                const dim3 grid(KH, Direct ? 1 : plan.split_capacity, q.ne[3]);
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(grid), dim3(Warps * 32), SmemBytes, stream},
                    sliding_window_attention_split_partial_kernel<Tokens, Warps, KeyBlock, Direct,
                                                                  QH, KH, Cyclic>,
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(query_k.data),
                    static_cast<const __nv_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(lanes.data),
                    static_cast<const __nv_bfloat16*>(context.k.data),
                    static_cast<const __half*>(context.v.data),
                    static_cast<int>(context.padded_capacity), window_mask, plan.causal,
                    plan.max_context, Direct ? 1 : plan.split_capacity, scale,
                    static_cast<float*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__nv_bfloat16*>(out.data)));
                CUDA_CHECK(cudaGetLastError());
            };
            if constexpr (Tokens > 16) {
                partial.template operator()<false>();
            } else if (direct) {
                partial.template operator()<true>();
                return;
            } else {
                partial.template operator()<false>();
            }
            const auto reduce = [&]<int ReduceWarps>() {
                constexpr int Rows = QH * Tokens;
                const dim3 grid((Rows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(grid), dim3(ReduceWarps * 32), 0, stream},
                    sliding_window_attention_reduce_kernel<Tokens, KeyBlock, ReduceWarps, QH>,
                    static_cast<const float*>(partial_acc.data),
                    static_cast<const float*>(partial_m.data),
                    static_cast<const float*>(partial_l.data),
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<const std::int32_t*>(valid_columns.data), window_mask,
                    plan.max_context, plan.split_capacity, static_cast<__nv_bfloat16*>(out.data)));
                CUDA_CHECK(cudaGetLastError());
            };
            if (plan.reduce_warps == 4)
                reduce.template operator()<4>();
            else
                reduce.template operator()<1>();
        });
    };
    if (plan.query_heads == 16) {
        launch_with_heads.template operator()<16, 2, true>();
    } else if (plan.query_heads == 24) {
        if (plan.window > 0) {
            launch_with_heads.template operator()<24, 8, true>();
        } else {
            launch_with_heads.template operator()<24, 8, false>();
        }
    } else {
        launch_with_heads.template operator()<32, 8, true>();
    }
}

} // namespace infernix::ops::detail
