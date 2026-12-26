#pragma once

#include "infernix/ops/sliding_window_attention.h"

namespace infernix::ops::detail {

inline constexpr std::int32_t kSlidingWindowMaxSplits = 32;

enum class SlidingWindowAttentionRoute {
    Direct,
    SplitKv,
};

struct SlidingWindowAttentionPlan {
    SlidingWindowAttentionRoute route;
    std::int32_t tokens;
    std::int32_t warps;
    std::int32_t query_heads;
    std::int32_t kv_heads;
    std::int32_t key_block;
    std::int32_t reduce_warps;
    std::int32_t split_capacity;
    std::int32_t max_context;
    std::int32_t window;
    bool causal;
};

[[nodiscard]] SlidingWindowAttentionPlan
sliding_window_attention_resolve_plan(std::uint32_t window, SlidingWindowMask mask,
                                      std::int32_t tokens, std::int32_t batch,
                                      SlidingWindowAttentionExecutionEnvelope envelope,
                                      AttentionHeadGeometry geometry = {128, 32, 8});
[[nodiscard]] const char* sliding_window_attention_route_name(SlidingWindowAttentionRoute route);

void sliding_window_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     const Tensor& lanes, float scale,
                                     const CyclicKVCacheLayerView& context,
                                     const SlidingWindowAttentionPlan& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream);

// T=17..23 are served by the clean T=24 kernel (the T=17..20 split variants spill two registers):
// the query K/V/out planes are padded/truncated [rows, heads, T, B] <-> [rows, heads, 24, B], and
// the positions plane repeats its last column. `padded_to_packed` selects the copy-back direction.
void sliding_window_pad_bf16_launch(const void* src, void* dst, int rows, int heads, int tokens,
                                    int padded, int batch, bool padded_to_packed, cudaStream_t stream);
void sliding_window_pad_positions_launch(const std::int32_t* src, std::int32_t* dst, int tokens,
                                         int padded, int batch, cudaStream_t stream);

} // namespace infernix::ops::detail
