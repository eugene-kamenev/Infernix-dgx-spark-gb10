#pragma once

// Stateless DFlash2 block-diffusion drafter execution for NemoChonk:
// - Materializes target block-readout features into the drafter's hybrid per-layer KV caches
//   (cyclic sliding-window rings on sliding_attention layers + full linear KV cache on
//   full_attention layers, with per-layer RoPE / NoPE).
// - Proposes masked blocks of width W in [2, 16] across B in [1, 8] lanes using fused 2/4-tap
//   dynamic grouped convolutions, Q8 attention projections, Q8 or NVFP4 MLP projections, hybrid
//   sliding-window + full-context attention, screened FP8 (or full) head top-16 candidates, and
//   the candidate-selector path walk.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::nemochonk::execution {

struct DFlash2ContextCall {
    Tensor features;        // contiguous BF16 [feature_width, W, B]
    Tensor positions;       // contiguous device I32 [W, B]
    Tensor counts;          // contiguous device I32 [B]
    Tensor slots;           // contiguous device I32 [B]
    std::uint32_t min_count = 0;
    std::uint32_t max_count = 0;
};

struct DFlash2ProposalCall {
    Tensor anchors;         // contiguous device I32 [B]
    Tensor frontiers;       // contiguous device I32 [B]
    Tensor valid_columns;   // contiguous device I32 [B]
    Tensor slots;           // contiguous device I32 [B]
    const ops::SamplingConfig* configs = nullptr; // device SamplingConfig[B]
    std::int32_t batch      = 0;
    std::int32_t width      = 0; // W = K + 1 in [2, 16]
    Tensor ids;             // contiguous device I32 [W, B] (scratch/output)
    Tensor positions;       // contiguous device I32 [W, B] (scratch/output)
    Tensor drafts;          // contiguous device I32 [K, B] (or [tree_shape.nodes - 1, B] in tree mode)
    Tensor candidates;      // contiguous device I32 [16, K, B] (or [16, tree_shape.nodes - 1, B])
    Tensor proposal_q;      // contiguous device FP32 [16, K, B] (or [16, tree_shape.nodes - 1, B])
    Tensor confidence;      // contiguous device FP32 [K, B] (optional; unused in tree mode)
    // Optional zero-extra-pass tree proposal (candidate_selector_tree). When tree_shape.nodes > 0,
    // `width` must equal `tree_shape.main_depth + 1` (K = main_depth).
    ops::SpeculativeTreeShape tree_shape{};
    Tensor current_extents;    // contiguous device I32 [B] (W_tree - 1 for tree rows)
    Tensor tree_rows;          // contiguous device I32 [kSpeculativeTreeRowWords, B]
    Tensor tree_masks;         // contiguous device I32 [tree_shape.nodes, B]
    Tensor tree_valid_columns; // contiguous device I32 [B]
    // Optional upper bound on active context length (0 = max_context_) for right-sized
    // sliding_window_attention Direct vs SplitKv planning.
    std::uint32_t max_context_hint = 0;
    // Optional medium-length (5..11-token) SuffixAutomaton n-gram hints (W2-T05):
    // ngram_hints I32 [16, B] (-1 = none), ngram_match_lens I32 [B].
    Tensor ngram_hints;
    Tensor ngram_match_lens;
};

// Device bytes required for all DFlash2 per-layer KV caches across `lanes` lanes and `max_context`
// tokens (sliding layers allocate cyclic rings of `config.window`, full layers allocate linear
// caches of `max_context`).
[[nodiscard]] std::size_t dflash2_kv_cache_bytes(const DFlash2Config& config, std::int32_t lanes,
                                                 std::uint32_t max_context);

// Build non-owning per-layer KV cache views over caller-owned 256-byte-aligned device storage of
// size `dflash2_kv_cache_bytes(config, lanes, max_context)`.
[[nodiscard]] std::vector<CyclicKVCacheLayerView>
dflash2_kv_cache_views(const DFlash2Config& config, std::int32_t lanes, std::uint32_t max_context,
                       std::uint8_t* base);

// Bytes and views for only the fixed cyclic sliding-window DFlash2 layers (full-attention layers
// are left empty so callers can back them from a dynamic shared VMM pool).
[[nodiscard]] std::size_t dflash2_sliding_kv_cache_bytes(const DFlash2Config& config,
                                                           std::int32_t lanes);
[[nodiscard]] std::vector<CyclicKVCacheLayerView>
dflash2_sliding_kv_cache_views(const DFlash2Config& config, std::int32_t lanes,
                               std::uint8_t* base);

class DFlash2 {
public:
    static constexpr std::int32_t kMaxContextChunk       = 2048;
    static constexpr std::int32_t kBatchedContextColumns = 64;

    DFlash2(const Parameters& parameters, const DFlash2Config& config, DeviceContext& device,
            WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> kv_layers,
            std::uint32_t max_context);

    // Project and materialize target features into all DFlash2 layers' KV caches.
    // Supports single-lane chunks up to W <= 2048 columns (callers chunk wider prefills at
    // kMaxContextChunk) and batched calls up to W <= 64, B <= 8.
    void materialize(const DFlash2ContextCall& call);

    // Propose a W-wide block (K = W - 1 drafts) across B lanes. Safe for CUDA Graph capture.
    void propose(const DFlash2ProposalCall& call);

    // Transient workspace bytes needed for both `materialize` and `propose`.
    [[nodiscard]] static std::size_t workspace_bytes(const TextConfig& text,
                                                     const DFlash2Config& config,
                                                     std::int32_t max_batch, std::int32_t max_width,
                                                     std::int32_t context_columns,
                                                     std::uint32_t max_context,
                                                     bool screened_head);

private:
    void head_candidates(const Tensor& hidden, Tensor& ids, Tensor& scores);

    const Parameters& parameters_;
    const DFlash2Parameters& p_;
    const DFlash2Config& config_;
    const TextConfig& text_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    std::vector<CyclicKVCacheLayerView> kv_;
    std::uint32_t max_context_ = 0;
};

} // namespace infernix::models::nemochonk::execution
