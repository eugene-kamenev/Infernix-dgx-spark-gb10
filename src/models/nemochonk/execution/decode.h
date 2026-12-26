#pragma once

// NemoChonk per-sequence decode state, dual-stream MoE overlap state, and segmented CUDA Graph
// structures for single- and multi-lane decode/verify/MTP execution.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/dsa_attention.h"
#include "models/nemochonk/execution/parameters.h"

#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <vector>

namespace infernix::models::nemochonk::execution {

struct LayerDecodeState {
    Tensor k_cache, v_cache;          // DSA layers: [256, capacity] BF16 or FP8_E4M3FN
    Tensor k_scales, v_scales;        // DSA layers (FP8 KV only): [capacity] FP32
    Tensor ik_cache;                  // DSA layers: [128, capacity] BF16 or FP8_E4M3FN
    Tensor ik_scales;                 // DSA layers (FP8 indexer only): [capacity] FP32
    Tensor ik_coarse;                 // DSA layers: [128, max(1, capacity / 8)] BF16 coarse block means
    std::int32_t ik_coarse_count = 0; // valid coarse blocks [0 .. ik_coarse_count - 1]
    Tensor cached_idx;                // DSA layers: [top_k] I32 (cached historical indices)
    std::int32_t cached_idx_pos = -1; // history boundary when cached_idx was populated (<0 = invalid)
    std::int32_t cached_idx_k   = 0;  // valid historical count in cached_idx[0..k-1]
    Tensor q_conv, k_conv, v_conv;    // GDP layers: [width, 3] BF16
    Tensor ssm;                       // GDP layers: [128, value_head_dim (64), value_heads] FP32/FP16/BF16
};

struct SequenceState {
    std::int32_t position = 0;            // tokens already processed
    std::int32_t capacity = 0;            // cache columns (max position + 1)
    std::vector<LayerDecodeState> layers; // one per text block
    LayerDecodeState mtp;                 // the MTP layer's DSA caches
    std::int32_t mtp_position = 0;

    void invalidate_cached_idx() noexcept {
        for (auto& ls : layers) {
            ls.cached_idx_pos = -1;
            ls.cached_idx_k   = 0;
        }
        mtp.cached_idx_pos = -1;
        mtp.cached_idx_k   = 0;
    }

    void invalidate_indexer_cache() noexcept {
        invalidate_cached_idx();
        for (auto& ls : layers) { ls.ik_coarse_count = 0; }
        mtp.ik_coarse_count = 0;
    }
};

[[nodiscard]] std::size_t sequence_state_bytes(const TextConfig& t, std::int32_t capacity,
                                               DType ssm_dtype = DType::FP32,
                                               bool fp8_kv = false, bool fp8_indexer = false,
                                               bool allocate_kv = true, bool allocate_mtp = true);
[[nodiscard]] SequenceState sequence_state_view(const TextConfig& t, std::int32_t capacity,
                                                std::uint8_t* base,
                                                DType ssm_dtype = DType::FP32,
                                                bool fp8_kv = false, bool fp8_indexer = false,
                                                bool allocate_kv = true, bool allocate_mtp = true);

// Optional non-blocking side stream + private workspace for overlapping shortcut-routed MoE
// with GDP/DSA + shared FFN (100% CUDA-Graph capturable via fork/join events).
struct MoeSideStream {
    cudaStream_t stream           = nullptr;
    cudaEvent_t ev_shortcut_ready = nullptr;
    cudaEvent_t ev_moe_done       = nullptr;
    std::unique_ptr<DeviceArena> arena;
    bool enabled                  = false;

    MoeSideStream() = default;
    ~MoeSideStream() noexcept;
    MoeSideStream(const MoeSideStream&)            = delete;
    MoeSideStream& operator=(const MoeSideStream&) = delete;

    void init(std::size_t arena_bytes = 16ULL << 20);
};

// Captured position-independent CUDA Graph segments of one lane's legacy decode_forward.
struct DecodeGraph {
    struct DsaRecord {
        std::int32_t layer = 0;
        Tensor q, k, v, iq, ik, iw, attn;
        Tensor ik_norm_w, ik_norm_b;
        float ik_norm_eps = 1.0e-6F;
    };

    const void* params = nullptr;
    void* state_base   = nullptr;
    void* hidden       = nullptr;
    void* logits       = nullptr;
    std::int32_t* d_token  = nullptr;
    float* d_scores        = nullptr; // [capacity] FP32
    std::int32_t* d_lens   = nullptr; // [1] I32
    std::int32_t* d_idx    = nullptr; // [top_k] I32
    std::unique_ptr<DeviceArena> dsa_arena;
    std::vector<cudaGraphExec_t> segments;
    std::vector<DsaRecord> dsa_records;

    DecodeGraph() = default;
    ~DecodeGraph() noexcept;
    DecodeGraph(const DecodeGraph&)            = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
};

// Shared device scratch owned once per Program and reused across all cached BatchDecodeGraph
// slots (only one BatchDecodeGraph replays at a time on the execution stream).
struct BatchGraphSharedScratch {
    std::unique_ptr<DeviceArena> graph_arena;
    std::unique_ptr<DeviceArena> dsa_arena;
    std::uint64_t* h_gdp_ptrs = nullptr; // pinned host [11 * gdp_layers * kMaxLanes] U64
    std::uint64_t* d_gdp_ptrs = nullptr; // [11 * gdp_layers * kMaxLanes] U64
    std::int32_t gdp_layers   = 0;
    ops::DsaGraphLayerDesc* h_dsa_descs = nullptr; // pinned host [dsa_layers]
    ops::DsaGraphLayerDesc* d_dsa_descs = nullptr; // device [dsa_layers]
    std::int32_t dsa_layers             = 0;
    float* d_scores           = nullptr; // [capacity * lanes * tokens_per_lane] FP32
    std::int32_t scores_cap   = 0;
    std::int32_t* d_lens      = nullptr; // [max(16, lanes * tokens_per_lane)] I32
    std::int32_t lens_cap     = 0;
    std::int32_t* d_idx       = nullptr; // [top_k * lanes * tokens_per_lane] I32
    std::int32_t idx_cap      = 0;
    std::uint64_t scratch_epoch = 1;

    BatchGraphSharedScratch() = default;
    ~BatchGraphSharedScratch() noexcept;
    BatchGraphSharedScratch(const BatchGraphSharedScratch&)            = delete;
    BatchGraphSharedScratch& operator=(const BatchGraphSharedScratch&) = delete;
};

// Captured segmented CUDA Graph for batched multi-lane decode/verify (B * T_per_lane <= 64).
// Lane-agnostic: per-lane GDP pointers are refreshed in `d_gdp_ptrs` before replay and DSA
// runs outside the captured segments, so cached graphs hit regardless of which lane IDs are active.
struct BatchDecodeGraph {
    static constexpr std::int32_t kMaxLanes = 8;

    struct DsaRecord {
        std::int32_t layer = 0;
        Tensor q, k, v, iq, ik, iw, attn;
        Tensor ik_norm_w, ik_norm_b;
        float ik_norm_eps = 1.0e-6F;
    };

    const void* params            = nullptr;
    std::int32_t lanes            = 0;
    std::int32_t tokens_per_lane  = 0;
    bool recording                = false;
    bool allow_draft_prune        = false;
    std::uint64_t base_token_mask = 0;
    std::uint64_t lead_token_mask = 0;
    bool use_moe_side             = false;
    void* ids_ptr                 = nullptr;
    void* hidden_ptr              = nullptr;
    void* logits_ptr              = nullptr;
    void* screened_ptr            = nullptr;
    void* compact_ids_ptr         = nullptr;
    void* compact_logits_ptr      = nullptr;
    void* compact_counts_ptr      = nullptr;
    std::int32_t compact_cap      = 0;
    void* feature_sink_ptr        = nullptr;
    std::vector<std::uint32_t> feature_layers;
    const void* tree_rows_ptr     = nullptr;
    const void* tree_masks_ptr    = nullptr;
    std::int32_t dsa_graph_mode   = 0; // 0 = 9-seg, 1 = dense, 2 = hier, 3 = blk8/T1, 4 = unpooled/tree
    std::int32_t dsa_graph_param  = 0; // splits (mode 1), bucket_coarse (mode 2), bucket_n (modes 3/4)
    std::uint64_t captured_scratch_epoch = 0;

    BatchGraphSharedScratch* shared = nullptr;
    std::unique_ptr<DeviceArena> graph_arena;
    std::unique_ptr<DeviceArena> dsa_arena;
    std::uint64_t* h_gdp_ptrs = nullptr; // pinned host [11 * gdp_layers * kMaxLanes] U64
    std::uint64_t* d_gdp_ptrs = nullptr; // [11 * gdp_layers * kMaxLanes] U64
    std::int32_t gdp_layers   = 0;
    ops::DsaGraphLayerDesc* h_dsa_descs = nullptr; // pinned host [dsa_layers]
    ops::DsaGraphLayerDesc* d_dsa_descs = nullptr; // device [dsa_layers]
    std::int32_t dsa_layers             = 0;
    float* d_scores           = nullptr; // [capacity * lanes * tokens_per_lane] FP32
    std::int32_t scores_cap   = 0;
    std::int32_t* d_lens      = nullptr; // [max(16, lanes * tokens_per_lane)] I32
    std::int32_t lens_cap     = 0;
    std::int32_t* d_idx       = nullptr; // [top_k * lanes * tokens_per_lane] I32
    std::int32_t idx_cap      = 0;
    std::uint64_t scratch_epoch = 1;
    std::uint64_t lru_tick    = 0;

    std::vector<cudaGraphExec_t> segments;
    std::vector<DsaRecord> dsa_records;

    BatchDecodeGraph() = default;
    ~BatchDecodeGraph() noexcept;
    BatchDecodeGraph(const BatchDecodeGraph&)            = delete;
    BatchDecodeGraph& operator=(const BatchDecodeGraph&) = delete;

    void reset_segments() noexcept;
};

// Captured 2-segment CUDA Graph for batched multi-lane MTP draft steps (B <= 8).
struct MtpStepGraph {
    static constexpr std::int32_t kMaxLanes = 8;

    const void* params         = nullptr;
    std::int32_t lanes         = 0;
    bool use_moe_side          = false;
    void* tokens_ptr           = nullptr;
    void* prev_h_ptr           = nullptr;
    void* out_h_ptr            = nullptr;
    void* logits_ptr           = nullptr;
    void* screened_ptr         = nullptr;
    void* screened_conf_ptr    = nullptr;
    void* screened_top_rows    = nullptr;
    void* screened_top_lps     = nullptr;
    const void* sampled_cfgs   = nullptr;
    void* sampled_pos          = nullptr;
    void* sampled_tok_out      = nullptr;
    void* sampled_cand         = nullptr;
    void* sampled_q            = nullptr;
    void* sampled_conf         = nullptr;
    void* sampled_prior        = nullptr;
    std::uint32_t sampled_draw = 0;

    std::unique_ptr<DeviceArena> graph_arena;
    std::unique_ptr<DeviceArena> dsa_arena;
    float* d_scores         = nullptr;
    std::int32_t scores_cap = 0;
    std::int32_t* d_lens    = nullptr;
    std::int32_t* d_idx     = nullptr;
    std::int32_t idx_cap    = 0;
    std::uint64_t lru_tick  = 0;

    DecodeGraph::DsaRecord dsa_record{};
    cudaGraphExec_t seg_pre  = nullptr;
    cudaGraphExec_t seg_post = nullptr;

    MtpStepGraph() = default;
    ~MtpStepGraph() noexcept;
    MtpStepGraph(const MtpStepGraph&)            = delete;
    MtpStepGraph& operator=(const MtpStepGraph&) = delete;

    void reset_segments() noexcept;
};

class NemoChonkExpertCache;
void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, DecodeGraph* graph = nullptr,
                    NemoChonkExpertCache* expert_cache = nullptr);

} // namespace infernix::models::nemochonk::execution
