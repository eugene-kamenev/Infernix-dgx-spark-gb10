#pragma once

// NemoChonk prefill, batched decode/verify, and MTP draft forwards.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/sampling.h"
#include "models/nemochonk/execution/fast_path_flags.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <span>

namespace infernix::models::nemochonk::execution {

struct SequenceState;
struct MoeSideStream;
struct BatchDecodeGraph;
struct MtpStepGraph;
class NemoChonkExpertCache;

// Optional DFlash2 target-feature capture sink (block_readout taps): captures each tapped block's
// completed normed readout (`attn_in` for layers < N-1, `hidden` for layer N-1) into contiguous
// BF16 [layers.size() * hidden_size, tokens] via cudaMemcpy2DAsync (CUDA-Graph capturable).
struct DFlashFeatureSink {
    std::span<const std::uint32_t> layers;
    std::uint16_t* destination = nullptr;
};

// Optional compact screened-head output (FP8 exact rescore of <= cap candidates per column,
// avoiding the full [vocab, tokens] logits projection in sampled / banned decode & verify).
struct CompactHeadOutput {
    Tensor ids;    // I32 [cap, tokens]
    Tensor logits; // FP32 [cap, tokens]
    Tensor counts; // I32 [tokens]
};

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
                     const ForwardFastPaths& fast = {}, const VisionOverlay* vision = nullptr,
                     const DFlashFeatureSink* features = nullptr,
                     NemoChonkExpertCache* expert_cache = nullptr);

void verify_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, GdpReplayRecord* replay = nullptr,
                    const ForwardFastPaths& fast = {},
                    const DFlashFeatureSink* features = nullptr,
                    NemoChonkExpertCache* expert_cache = nullptr);

// Batched multi-lane decode/verify forward across `lanes` sequences (each `tokens_per_lane`
// contiguous tokens, `lanes * tokens_per_lane <= 64`): shares all 40 layers' dense & MoE weights,
// supports dual-stream shortcut MoE overlap, draft expert pruning, screened-head greedy argmax or
// compact screened candidates, DFlash2 target-feature tap capture, and segmented CUDA Graph
// capture/replay across the 8 DSA layers.
struct BatchDsaGraphPlan {
    std::int32_t mode  = 0; // 0 = 9-seg, 1 = dense, 2 = hier, 3 = blk8/T1, 4 = unpooled/tree
    std::int32_t param = 0; // splits (mode 1), bucket_coarse (mode 2), bucket_n (modes 3/4)
};

[[nodiscard]] BatchDsaGraphPlan plan_batch_dsa_graph_mode(const Config& c, std::int32_t lanes,
                                                          std::int32_t tokens_per_lane,
                                                          SequenceState* const* states,
                                                          const ForwardFastPaths& fast,
                                                          bool has_tree_masks = false) noexcept;

void batch_trunk_forward(const Parameters& p, const Config& c, std::int32_t lanes,
                         std::int32_t tokens_per_lane, const Tensor& ids, Tensor& hidden,
                         Tensor* logits, Tensor* screened_out, WorkspaceArena& arena,
                         DeviceExecutionView execution, SequenceState* const* states,
                         GdpReplayRecord* const* replays = nullptr,
                         bool allow_draft_prune = false, std::uint64_t base_token_mask = ~0ULL,
                         MoeSideStream* moe_side = nullptr, BatchDecodeGraph* graph = nullptr,
                         const ForwardFastPaths& fast = {},
                         const DFlashFeatureSink* features = nullptr,
                         CompactHeadOutput* compact_out = nullptr,
                         const Tensor* tree_rows = nullptr,
                         const Tensor* tree_masks = nullptr,
                         std::uint64_t lead_token_mask = 0ULL,
                         NemoChonkExpertCache* expert_cache = nullptr);

// Commit `kept` verified tokens from `*replay` onto all GDP layers' live states in one batch.
void commit_gdp_replay(const GdpReplayRecord& replay, std::int32_t kept, cudaStream_t stream);

// Batched multi-lane form of commit_gdp_replay across `lanes` (1..8): collapses 4*B per-lane
// launches into 4 parallel batched launches (`gridDim.z = lanes`).
void commit_gdp_replay_batch(std::int32_t lanes, const GdpReplayRecord* const* replays,
                             const std::int32_t* kepts, cudaStream_t stream);

// Commit `kept` verified tree-path tokens (`d_accepted_path[0 .. kept-1]`) from `*replay` onto
// all GDP layers' live conv and SSM states in one batch.
void commit_gdp_replay_path(const GdpReplayRecord& replay, const std::int32_t* d_accepted_path,
                            std::int32_t kept, cudaStream_t stream);

// Compact winning tree-branch DSA KV/IK rows (`start_pos + d_accepted_path[j] -> start_pos + j`)
// across all DSA layers of `state` in a single kernel launch.
void compact_dsa_tree_kv(const Config& c, SequenceState& state, std::int32_t start_pos,
                         const std::int32_t* d_accepted_path, std::int32_t kept,
                         cudaStream_t stream);

// Single-lane MTP draft step (legacy caller compatibility).
void mtp_step(const Parameters& p, const Config& c, const Tensor& token, const Tensor& prev_hidden,
              Tensor& out_hidden, Tensor* logits, WorkspaceArena& arena,
              DeviceExecutionView execution, SequenceState& state,
              const ForwardFastPaths& fast = {}, NemoChonkExpertCache* expert_cache = nullptr);

// Batched multi-lane MTP draft step across `lanes` sequences (`lanes <= 8`), sharing MTP weights,
// supporting dual-stream MoE, screened-head argmax or screened top-n logprobs, and 2-segment
// CUDA Graph capture/replay.
// Optional sampled-draft tail captured inside MtpStepGraph::seg_post (MTP-T07).
struct MtpSampledDraftArgs {
    const ops::SamplingConfig* configs = nullptr;
    Tensor pos;
    std::uint32_t draw = 0;
    Tensor tok_out;
    Tensor cand_out;
    Tensor q_out;
    Tensor conf_out;
    Tensor prior_drafts;
};

void mtp_step_batch(const Parameters& p, const Config& c, std::int32_t lanes, const Tensor& tokens,
                    const Tensor& prev_hiddens, Tensor& out_hiddens, Tensor* logits,
                    Tensor* screened_out, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState* const* states, MoeSideStream* moe_side = nullptr,
                    MtpStepGraph* graph = nullptr, const ForwardFastPaths& fast = {},
                    Tensor* screened_top_rows = nullptr, Tensor* screened_top_logprobs = nullptr,
                    Tensor* screened_conf = nullptr, std::int32_t intra_round_reuse_win = 0,
                    MtpSampledDraftArgs* sampled_draft = nullptr,
                    NemoChonkExpertCache* expert_cache = nullptr);

void mtp_append_history(const Parameters& p, const Config& c, const Tensor& next_tokens,
                        const Tensor& prev_hiddens, WorkspaceArena& arena,
                        DeviceExecutionView execution, SequenceState& state,
                        std::int32_t start_pos, const ForwardFastPaths& fast = {},
                        const VisionOverlay* vision = nullptr);

// Batched multi-lane MTP KV history refresh across `lanes` active lanes (`lanes <= 8`), where
// `next_tokens` [T_tot] and `prev_hiddens` [H, T_tot] pack all lanes' refresh tokens contiguously
// (`sum_b counts[b] == T_tot`), sharing `mtp.input_projection`, `wk`, `wv`, and `ml.indexer.wk`
// weight reads across all lanes in one pass.
void mtp_append_history_batch(const Parameters& p, const Config& c, std::int32_t lanes,
                              const Tensor& next_tokens, const Tensor& prev_hiddens,
                              WorkspaceArena& arena, DeviceExecutionView execution,
                              SequenceState* const* states, const std::int32_t* start_positions,
                              const std::int32_t* counts, const ForwardFastPaths& fast = {});

} // namespace infernix::models::nemochonk::execution
