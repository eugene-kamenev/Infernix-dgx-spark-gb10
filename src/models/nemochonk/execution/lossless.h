#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace infernix::models::nemochonk::execution {

class NemoChonkExpertCache;

// Optional sink to capture each layer's hidden state at a single column (for ScoreOptions::prompt_hidden_states).
struct PromptHiddenStatesSink {
    std::vector<std::vector<float>> layers;
};

[[nodiscard]] std::uint64_t lossless_workspace_bytes(const Config& config, std::uint32_t max_tokens,
                                                     std::uint32_t max_context);

// Exact lossless trunk forward for NemoChonkForCausalLM.
// - When state == nullptr: stateless window over token_ids [T] at positions 0 .. T - 1.
// - When state != nullptr: stateful generation/prefill advancing state->position by T (using BF16 KV/ik
//   caches and FP32 SSM state).
// - When design_reference == true: applies exact FP8 E4M3FN 128-group round-trip to DSA K/V (if
//   config.text.indexer.fp8_kv_cache) and indexer K (if config.text.indexer.fp8_indexer).
void lossless_trunk_forward(const Parameters& p, const Tensor& token_ids, SequenceState* state,
                            const Tensor& final_hidden, DeviceArena& arena, cudaStream_t stream,
                            bool design_reference = false, PromptHiddenStatesSink* hidden_sink = nullptr,
                            std::int32_t sink_column = -1,
                            NemoChonkExpertCache* expert_cache = nullptr);

// Exact lossless LM head: hidden BF16 [H, T] -> logits FP32 or BF16 [vocab, T].
void lossless_lm_head(const Parameters& p, const Tensor& hidden, Tensor& logits,
                      DeviceArena& arena, cudaStream_t stream);

} // namespace infernix::models::nemochonk::execution
