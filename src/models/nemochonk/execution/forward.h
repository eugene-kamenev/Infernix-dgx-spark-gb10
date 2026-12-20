#pragma once

// NemoChonk prefill, batched decode/verify, and MTP draft forwards.

#include "core/arena.h"
#include "core/device.h"
#include "models/nemochonk/execution/fast_path_flags.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::models::nemochonk::execution {

struct SequenceState;
struct MoeSideStream;
struct BatchDecodeGraph;
struct MtpStepGraph;

// Vision embedding overlay for a prefill/MTP chunk: replaces `emb[:, indices[i]]` with
// `embeddings[:, i]` right after token embedding gather.
struct VisionOverlay {
    Tensor embeddings; // contiguous BF16 [hidden_size, count]
    Tensor indices;    // contiguous device I32 [count] in [0, chunk_tokens)
};

// Recorded per-layer GDP window for single-launch multi-layer replay after speculative verify.
// All pointers are caller-owned device buffers; `window_stride` is the max verify tokens (<= 16).
struct GdpReplayRecord {
    std::int32_t gdp_layers    = 0;
    std::int32_t window_stride = 0;
    std::int32_t q_width       = 0;
    std::int32_t k_width       = 0;
    std::int32_t v_width       = 0;
    std::int32_t heads         = 0;
    std::int32_t householder   = 0;
    std::int32_t key_dim       = 0;
    std::int32_t value_dim     = 0;
    DType ssm_dtype            = DType::FP32;
    std::uint16_t* q_in_rec    = nullptr; // [q_width, window_stride, gdp_layers] BF16
    std::uint16_t* k_in_rec    = nullptr; // [k_width, window_stride, gdp_layers] BF16
    std::uint16_t* v_in_rec    = nullptr; // [v_width, window_stride, gdp_layers] BF16
    float* k_norm_rec          = nullptr; // [key_dim, heads*H, window_stride, gdp_layers]
    std::uint16_t* v_out_rec   = nullptr; // [v_width, window_stride, gdp_layers] BF16
    float* decay_rec           = nullptr; // [heads, window_stride, gdp_layers]
    float* beta_rec            = nullptr; // [heads*H, window_stride, gdp_layers]
    std::uint64_t* d_ssm_ptrs  = nullptr; // [gdp_layers]
    std::uint64_t* d_qc_ptrs   = nullptr; // [gdp_layers]
    std::uint64_t* d_kc_ptrs   = nullptr; // [gdp_layers]
    std::uint64_t* d_vc_ptrs   = nullptr; // [gdp_layers]
};

void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state = nullptr, MoeSideStream* moe_side = nullptr,
                     const ForwardFastPaths& fast = {}, const VisionOverlay* vision = nullptr);

void verify_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, GdpReplayRecord* replay = nullptr,
                    const ForwardFastPaths& fast = {});

// Batched multi-lane decode/verify forward across `lanes` sequences (each `tokens_per_lane`
// contiguous tokens, `lanes * tokens_per_lane <= 8`): shares all 40 layers' dense & MoE weights,
// supports dual-stream shortcut MoE overlap, draft expert pruning, screened-head greedy argmax,
// and segmented CUDA Graph capture/replay across the 8 DSA layers.
void batch_trunk_forward(const Parameters& p, const Config& c, std::int32_t lanes,
                         std::int32_t tokens_per_lane, const Tensor& ids, Tensor& hidden,
                         Tensor* logits, Tensor* screened_out, WorkspaceArena& arena,
                         DeviceExecutionView execution, SequenceState* const* states,
                         GdpReplayRecord* const* replays = nullptr,
                         bool allow_draft_prune = false, std::uint32_t base_token_mask = 0xFFU,
                         MoeSideStream* moe_side = nullptr, BatchDecodeGraph* graph = nullptr,
                         const ForwardFastPaths& fast = {});

// Commit `kept` verified tokens from `*replay` onto all GDP layers' live states in one batch.
void commit_gdp_replay(const GdpReplayRecord& replay, std::int32_t kept, cudaStream_t stream);

// Single-lane MTP draft step (legacy caller compatibility).
void mtp_step(const Parameters& p, const Config& c, const Tensor& token, const Tensor& prev_hidden,
              Tensor& out_hidden, Tensor* logits, WorkspaceArena& arena,
              DeviceExecutionView execution, SequenceState& state,
              const ForwardFastPaths& fast = {});

// Batched multi-lane MTP draft step across `lanes` sequences (`lanes <= 8`), sharing MTP weights,
// supporting dual-stream MoE, screened-head argmax or screened top-n logprobs, and 2-segment
// CUDA Graph capture/replay.
void mtp_step_batch(const Parameters& p, const Config& c, std::int32_t lanes, const Tensor& tokens,
                    const Tensor& prev_hiddens, Tensor& out_hiddens, Tensor* logits,
                    Tensor* screened_out, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState* const* states, MoeSideStream* moe_side = nullptr,
                    MtpStepGraph* graph = nullptr, const ForwardFastPaths& fast = {},
                    Tensor* screened_top_rows = nullptr, Tensor* screened_top_logprobs = nullptr);

void mtp_append_history(const Parameters& p, const Config& c, const Tensor& next_tokens,
                        const Tensor& prev_hiddens, WorkspaceArena& arena,
                        DeviceExecutionView execution, SequenceState& state,
                        std::int32_t start_pos, const ForwardFastPaths& fast = {},
                        const VisionOverlay* vision = nullptr);

} // namespace infernix::models::nemochonk::execution
