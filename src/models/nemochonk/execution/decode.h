#pragma once

// NemoChonk per-sequence decode state, dual-stream MoE overlap state, and segmented CUDA Graph
// structures for single- and multi-lane decode/verify/MTP execution.

#include "core/arena.h"
#include "core/device.h"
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

    void invalidate_indexer_cache() noexcept {
        for (auto& ls : layers) {
            ls.cached_idx_pos = -1;
            ls.cached_idx_k   = 0;
        }
        mtp.cached_idx_pos = -1;
        mtp.cached_idx_k   = 0;
    }
};

[[nodiscard]] std::size_t sequence_state_bytes(const TextConfig& t, std::int32_t capacity,
                                               DType ssm_dtype = DType::FP32,
                                               bool fp8_kv = false, bool fp8_indexer = false);
[[nodiscard]] SequenceState sequence_state_view(const TextConfig& t, std::int32_t capacity,
                                                std::uint8_t* base,
                                                DType ssm_dtype = DType::FP32,
                                                bool fp8_kv = false, bool fp8_indexer = false);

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

// Captured segmented CUDA Graph for batched multi-lane decode/verify (B * T_per_lane <= 16),
// owning private graph workspace + GDP pointer tables + split-K DSA scratch so multiple cached
// graphs never collide.
struct BatchDecodeGraph {
    static constexpr std::int32_t kMaxLanes = 8;

    struct DsaRecord {
        std::int32_t layer = 0;
        Tensor q, k, v, iq, ik, iw, attn;
    };

    const void* params            = nullptr;
    std::int32_t lanes            = 0;
    std::int32_t tokens_per_lane  = 0;
    bool recording                = false;
    bool allow_draft_prune        = false;
    std::uint32_t base_token_mask = 0;
    bool use_moe_side             = false;
    void* ids_ptr                 = nullptr;
    void* hidden_ptr              = nullptr;
    void* logits_ptr              = nullptr;
    void* screened_ptr            = nullptr;
    std::array<void*, kMaxLanes> state_keys{};
    std::array<void*, kMaxLanes> replay_keys{};

    std::unique_ptr<DeviceArena> graph_arena;
    std::unique_ptr<DeviceArena> dsa_arena;
    std::uint64_t* d_gdp_ptrs = nullptr; // [7 * gdp_layers * kMaxLanes] U64
    std::int32_t gdp_layers   = 0;
    float* d_scores           = nullptr; // [capacity * tokens_per_lane] FP32
    std::int32_t scores_cap   = 0;
    std::int32_t* d_lens      = nullptr; // [8] I32
    std::int32_t* d_idx       = nullptr; // [top_k * 8] I32
    std::int32_t idx_cap      = 0;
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
    void* screened_top_rows    = nullptr;
    void* screened_top_lps     = nullptr;
    std::array<void*, kMaxLanes> state_keys{};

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

void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, DecodeGraph* graph = nullptr);

} // namespace infernix::models::nemochonk::execution
