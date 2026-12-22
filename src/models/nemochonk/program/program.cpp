// infernix::models::nemochonk - the Program: lanes, their decode states, the prefill and decode
// calls, sampling and the commit of each round.

#include "models/nemochonk/program/program.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/nvtx.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/top_logprobs.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/vision_tower.h"
#include "models/qwen3_5/program/ngram_proposer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>

namespace infernix::models::nemochonk {
namespace detail {

struct ImageTag {
    std::uint32_t first_token  = 0;
    std::uint32_t token_count  = 0;
    std::uint64_t content_hash = 0;
    friend bool operator==(const ImageTag&, const ImageTag&) noexcept = default;
};

struct QuoteImpl {};
struct ResumeStateImpl {
    std::vector<TokenId> tokens;
    std::vector<PreparedVisionImage> images;
    std::vector<ImageTag> image_tags;
    std::uint32_t prompt_len              = 0;
    std::uint32_t generated               = 0;
    TokenId last                          = -1;
    bool was_decode_ready                 = false;
    std::uint64_t prefill_ns              = 0;
    std::uint64_t decode_ns               = 0;
    std::uint64_t speculative_rounds      = 0;
    std::uint64_t speculative_drafted     = 0;
    std::uint64_t speculative_accepted    = 0;
    std::uint64_t speculative_fallbacks   = 0;
    std::uint64_t ngram_rounds            = 0;
    std::uint64_t ngram_drafted           = 0;
    std::uint64_t ngram_accepted          = 0;
    std::array<std::uint64_t, 7> speculative_accepted_at{};
    std::array<std::uint64_t, 7> speculative_full_rounds_by_length{};
};

struct BasePlanImpl {
    std::vector<TokenId> tokens;
    std::vector<PreparedVisionImage> images;
    std::vector<ImageTag> image_tags;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary summary;
};

struct ContractAccess {
    static SequenceHandle handle(const void* owner, std::uint32_t lane, std::uint64_t epoch) {
        SequenceHandle h;
        h.owner_ = owner;
        h.lane_ = lane;
        h.epoch_ = epoch;
        return h;
    }
    static const void* owner(SequenceHandle h) noexcept { return h.owner_; }
    static std::uint32_t lane(SequenceHandle h) noexcept { return h.lane_; }
    static std::uint64_t epoch(SequenceHandle h) noexcept { return h.epoch_; }
    static ResumeStateImpl* resume(ResumeState* r) noexcept { return r != nullptr ? r->impl_.get() : nullptr; }
    static const ResumeStateImpl* resume(const ResumeState* r) noexcept {
        return r != nullptr ? r->impl_.get() : nullptr;
    }
    static ResumeState make_resume(std::unique_ptr<ResumeStateImpl> impl, std::uint32_t frontier) noexcept {
        return ResumeState(std::move(impl), frontier);
    }
    static void set_pending(PendingBatch& p, const void* owner, std::uint64_t transaction,
                            std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                            std::span<const std::int32_t> counts, std::uint32_t stride,
                            runtime::ExecutionTiming timing,
                            std::span<const runtime::PendingRowFailure> failures = {}) {
        p.owner_ = owner;
        p.transaction_ = transaction;
        p.row_count_ = rows.size();
        p.row_failures_.fill(runtime::PendingRowFailure::None);
        for (std::size_t i = 0; i < rows.size() && i < kMaximumConcurrency; ++i) {
            p.rows_[i] = rows[i];
            if (i < failures.size()) { p.row_failures_[i] = failures[i]; }
        }
        p.tokens_ = tokens;
        p.row_counts_ = counts;
        p.row_stride_ = stride;
        p.timing_ = timing;
    }
};

} // namespace detail

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept
    : impl_(std::move(impl)), frontier_(frontier) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

namespace {

// The forward's workspace for a prefill of `T` columns: the per-column allocations of the
// prefill_forward (the arena peak is one layer's scope over the persistent outer buffers) plus a
// margin for the fixed expert-dequant and chunk buffers.
std::uint64_t forward_workspace_bytes(const Config& c, std::uint32_t T,
                                      std::uint32_t max_context) {
    const TextConfig& t = c.text;
    const std::uint64_t h = t.hidden_size;
    const std::uint64_t columns = T;
    // The outer buffers: the embedding, the two wide-residual stream sets, attn_in, mixer, ffn_in
    // and update ([H, T] BF16 each; the streams [H, S, T] BF16 each).
    const std::uint64_t outer = h * columns * (4 * t.residual.streams + 10);

    // GDP: the projections, the conv outputs, q/k/v prepared views, the decay/beta FP32 arrays,
    // the recurrent output and the compacted gated-norm input.
    const std::uint64_t key_w = t.gdp.key_width();
    const std::uint64_t k_w   = t.gdp.k_width();
    const std::uint64_t v_w   = t.gdp.value_width();
    const std::uint64_t v_h   = t.gdp.value_heads;
    const std::uint64_t hh    = t.gdp.householder;
    const std::uint64_t kd    = t.gdp.key_head_dim;
    const std::uint64_t vd    = t.gdp.value_head_dim;
    const std::uint64_t gdp =
        columns * (2 * (key_w + k_w + 2 * v_w + v_h + v_h * hh) + 2 * (key_w + k_w + v_w) +
                   2 * (2 * kd * t.gdp.key_heads * hh + 128 * v_h * hh) + 8 * v_h * hh +
                   2 * 128 * v_h * hh + 4 * vd * v_h) +
        4096;

    // DSA: the q/k/v and indexer projections, the attention output, the chunked score tile
    // (capped at 64 MiB; dsa_attention_params shrinks the chunk width at long contexts) and the
    // index tile ([top_k, len] I32).
    const std::uint64_t q_w = t.attention.query_width();
    const std::uint64_t kv  = t.attention.key_width();
    const std::uint64_t score_bytes =
        std::min<std::uint64_t>(64ULL << 20,
                                4 * static_cast<std::uint64_t>(max_context) *
                                    std::min<std::uint64_t>(columns, 256));
    const std::uint64_t dsa =
        columns * 2 * (2 * q_w + 2 * kv + h + t.indexer.heads * t.indexer.head_dim + 2 * t.indexer.head_dim +
                       t.indexer.heads) +
        score_bytes + 4 * t.indexer.top_k * 256 + 4096;

    // The dense FFN: its intermediate is four times the hidden size in this family (the config
    // does not carry it); ten byte-columns of [2 * 4H, T] cover the up projection and its input.
    const std::uint64_t dense = columns * 2 * (2 * 4 * h) + 1024;

    // MoE: the shortcut, the latent routing path, the shared expert, the router pairs, and
    // GPU-grouped prefill scratch (chunked internally at <= 16384 for A4, <= 2048 for BF16).
    const std::uint64_t moe_chunk_bf16 = std::min<std::uint64_t>(columns, 2048ULL);
    const std::uint64_t moe_chunk_a4   = std::min<std::uint64_t>(columns, 16384ULL);
    const std::uint64_t moe_scratch_bf16 =
        moe_chunk_bf16 * static_cast<std::uint64_t>(t.moe.top_k) *
            (2ULL * t.moe.intermediate + 2ULL * t.moe.latent + 8ULL) +
        (8ULL << 20);
    const std::uint64_t moe_scratch_a4 =
        moe_chunk_a4 * static_cast<std::uint64_t>(t.moe.top_k) *
            (t.moe.intermediate / 2ULL + t.moe.intermediate / 32ULL + 2ULL * t.moe.latent + 16ULL) +
        (16ULL << 20);
    const std::uint64_t moe_prefill_scratch = std::max(moe_scratch_bf16, moe_scratch_a4);
    const std::uint64_t moe =
        columns * (8 * h + 10 * t.moe.latent + 10 * t.moe.intermediate + 8 * t.moe.top_k) +
        moe_prefill_scratch;
    // FP8 A8 activation quantization codes + scales + split-K partials scratch.
    const std::uint64_t a8_scratch = columns * 12288ULL + (64ULL << 20);
    return outer + std::max({gdp, dsa, dense, moe}) + a8_scratch + (32ULL << 20);
}

// The io layout's byte total: every section 16-byte aligned (the sampling configs and the ops'
// vector reads need it), the per-lane arrays contiguous.
std::uint64_t io_bytes(std::uint32_t concurrency, std::uint32_t vocab, std::uint32_t H,
                       std::uint32_t head_bytes) {
    const auto align = [](std::uint64_t x) { return (x + 15) & ~15ULL; };
    std::uint64_t off = 0;
    off += align(std::uint64_t{concurrency} * sizeof(ops::SamplingConfig));  // d_configs
    off += align(std::uint64_t{concurrency} * vocab * 4);                    // counts
    off += align(std::uint64_t{concurrency} * H * 2);                        // hidden
    off += align(std::uint64_t{concurrency} * vocab * head_bytes);           // logits
    off += align(std::uint64_t{concurrency} * 4);                            // ids
    off += align(std::uint64_t{concurrency} * 4);                            // positions
    off += align(std::uint64_t{concurrency} * 4);                            // sampled
    const std::uint64_t mwords = (std::uint64_t{vocab} + 31ULL) / 32ULL;
    const std::uint64_t mslots = std::max<std::uint64_t>(concurrency, 16ULL);
    off += align(mslots * mwords * 4ULL);                                    // d_masks
    return off + 16;
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk program: ") + what + ": " + cudaGetErrorString(status));
    }
}

} // namespace

namespace detail {

class ProgramImpl {
public:
    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions o)
        : params(parameters), config(parameters.config()), text(params.config().text), options(std::move(o)) {
        stream    = device.stream;
        execution = device.execution_view();
        vocab     = static_cast<std::int32_t>(text.vocab_size);
        H         = static_cast<std::int32_t>(text.hidden_size);
        S         = static_cast<std::int32_t>(text.residual.streams);
        W         = S * H;
        head_bytes = text.head_fp32 ? 4U : 2U;
        max_context = options.max_context;
        concurrency = std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency, kMaximumConcurrency));
        prefill_chunk = std::max<std::uint32_t>(1, options.prefill_chunk);
        const DType ssm_dtype = options.fast_paths.fp16_gdn_state
                                    ? DType::FP16
                                    : (options.fast_paths.bf16_gdn_state ? DType::BF16 : DType::FP32);
        const bool fp8_kv     = options.fast_paths.fp8_kv_cache;
        const bool fp8_ik     = options.fast_paths.fp8_indexer;
        max_cached_tokens     = options.fast_paths.free_cache_resume
                                    ? max_context
                                    : std::min<std::uint32_t>(max_context, fp8_kv ? 65536U : 32768U);
        // State capacity follows the full request window; prompt activation/workspace storage
        // follows the bounded prefill chunk. DSA still needs one max-context-by-256 score tile.
        state_bytes = execution::sequence_state_bytes(text, static_cast<std::int32_t>(max_context),
                                                      ssm_dtype, fp8_kv, fp8_ik);
        lanes.resize(concurrency);
        h_configs.resize(concurrency);

        // The states: one decode state image per lane.
        check_cuda(cudaMalloc(&state_base, state_bytes * concurrency), "the state allocation");
        states.reserve(concurrency);
        for (std::uint32_t i = 0; i < concurrency; ++i) {
            states.push_back(execution::sequence_state_view(
                text, static_cast<std::int32_t>(max_context), state_base + state_bytes * i,
                ssm_dtype, fp8_kv, fp8_ik));
        }
        const std::uint32_t workspace_columns = std::min(max_context, prefill_chunk);
        std::uint64_t forward_bytes =
            forward_workspace_bytes(config, workspace_columns, max_context);
        if (options.enable_vision && config.vision.has_value()) {
            const std::uint32_t max_p = options.vision_max_patches > 0
                                            ? options.vision_max_patches
                                            : (config.vision->max_image_size / config.vision->patch_size) *
                                                  (config.vision->max_image_size / config.vision->patch_size);
            forward_bytes = std::max(
                forward_bytes,
                execution::vision_workspace_bytes(config, static_cast<std::int32_t>(max_p)));
        }
        const std::uint32_t spec_max_k = std::min<std::uint32_t>(
            15U, std::max<std::uint32_t>(7U, std::max(options.mtp_draft_tokens,
                                                      options.ngram_draft_tokens)));
        const std::uint64_t sample_bytes = std::max<std::uint64_t>(
            ops::sampling_workspace_capacity_bytes(vocab, 1, static_cast<std::int32_t>(concurrency)),
            ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                vocab, ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
                static_cast<std::int32_t>(spec_max_k), 1, static_cast<std::int32_t>(concurrency)));
        plan.state = state_bytes * concurrency;
        plan.workspace = forward_bytes + sample_bytes;
        plan.io = io_bytes(concurrency, static_cast<std::uint32_t>(vocab), static_cast<std::uint32_t>(H),
                           head_bytes);
        arena = std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.workspace));
        check_cuda(cudaMalloc(&io, static_cast<std::size_t>(plan.io)), "the io allocation");
        std::uint8_t* cursor = static_cast<std::uint8_t*>(io);
        const auto align = [&](std::uint64_t x) {
            cursor = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(cursor) + 15) & ~std::uintptr_t{15});
            (void)x;
        };
        align(0);
        d_configs = cursor;
        cursor += concurrency * sizeof(ops::SamplingConfig);
        align(0);
        counts = reinterpret_cast<std::int32_t*>(cursor);
        cursor += static_cast<std::size_t>(concurrency) * vocab * 4;
        align(0);
        hidden = cursor;
        cursor += static_cast<std::size_t>(concurrency) * H * 2;
        align(0);
        logits = cursor;
        cursor += static_cast<std::size_t>(concurrency) * vocab * head_bytes;
        align(0);
        ids = reinterpret_cast<TokenId*>(cursor);
        cursor += concurrency * sizeof(TokenId);
        align(0);
        positions = reinterpret_cast<std::int32_t*>(cursor);
        cursor += concurrency * 4;
        align(0);
        sampled = reinterpret_cast<TokenId*>(cursor);
        cursor += concurrency * sizeof(TokenId);
        align(0);
        mask_words = (static_cast<std::size_t>(vocab) + 31U) / 32U;
        mask_slots = std::max<std::size_t>(concurrency, 16U);
        d_masks = reinterpret_cast<std::uint32_t*>(cursor);
        cursor += mask_slots * mask_words * sizeof(std::uint32_t);
        check_cuda(cudaMallocHost(&h_masks, mask_slots * mask_words * sizeof(std::uint32_t)),
                   "the host mask buffer allocation");
        decode_graphs.resize(concurrency);
        if (options.use_cuda_graph) {
            for (std::uint32_t i = 0; i < concurrency; ++i) {
                decode_graphs[i] = std::make_unique<execution::DecodeGraph>();
            }
        }
        moe_side.init(256ULL << 20);
        constexpr std::size_t kMaxVerifyToks = 16;
        check_cuda(cudaMalloc(&d_batch_ids, kMaxVerifyToks * sizeof(TokenId)),
                   "the batch ids allocation");
        check_cuda(cudaMalloc(&d_batch_argmax, kMaxVerifyToks * sizeof(TokenId)),
                   "the batch argmax allocation");
        check_cuda(cudaMalloc(&d_draft_grid, kMaximumConcurrency * 16 * sizeof(TokenId)),
                   "the draft grid allocation");
        check_cuda(cudaMalloc(&d_batch_hidden, kMaxVerifyToks * static_cast<std::size_t>(H) * 2),
                   "the batch hidden allocation");
        check_cuda(cudaMalloc(&d_mtp_h_a, kMaximumConcurrency * static_cast<std::size_t>(H) * 2),
                   "the mtp_h_a allocation");
        check_cuda(cudaMalloc(&d_mtp_h_b, kMaximumConcurrency * static_cast<std::size_t>(H) * 2),
                   "the mtp_h_b allocation");
        check_cuda(cudaMalloc(&d_prefill_carry, kMaximumConcurrency * static_cast<std::size_t>(H) * 2),
                   "the prefill_carry allocation");
        mtp_draft_tokens = params.mtp.has_value() ? std::min<std::uint32_t>(options.mtp_draft_tokens, 7U) : 0U;
        ngram_draft_tokens = std::min<std::uint32_t>(options.ngram_draft_tokens, 15U);
        ngram_min_match    = std::clamp<std::uint32_t>(options.ngram_min_match, 4U, 64U);
        if (mtp_draft_tokens > 0 || ngram_draft_tokens > 0) {
            gdp_replay_records.resize(concurrency);
            init_gdp_replay_records();
            check_cuda(cudaMalloc(&last_hiddens, static_cast<std::size_t>(concurrency) * H * 2),
                       "the last_hidden allocation");
            check_cuda(cudaMalloc(&mtp_hiddens, static_cast<std::size_t>(concurrency) * H * 2),
                       "the mtp_hidden allocation");
            check_cuda(cudaMalloc(&d_argmax_out, static_cast<std::size_t>(concurrency) * 16 * sizeof(TokenId)),
                       "the argmax output allocation");
            check_cuda(cudaMalloc(&d_verify_logits, kMaxVerifyToks * static_cast<std::size_t>(vocab) * head_bytes),
                       "the verify logits allocation");
            check_cuda(cudaMalloc(&d_batch_configs, kMaximumConcurrency * sizeof(ops::SamplingConfig)),
                       "the batch sampling configs allocation");
            check_cuda(cudaMalloc(&d_top_rows, 16 * kMaximumConcurrency * sizeof(std::int32_t)),
                       "the top rows allocation");
            check_cuda(cudaMalloc(&d_top_lps, 16 * kMaximumConcurrency * sizeof(float)),
                       "the top logprobs allocation");
            check_cuda(cudaMalloc(&d_draft_pos, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the draft positions allocation");
            check_cuda(cudaMalloc(&d_cand_step, 16 * kMaximumConcurrency * 16 * sizeof(std::int32_t)),
                       "the cand step allocation");
            check_cuda(cudaMalloc(&d_cand_kb, 16 * kMaximumConcurrency * 16 * sizeof(std::int32_t)),
                       "the cand kb allocation");
            check_cuda(cudaMalloc(&d_q_step, 16 * kMaximumConcurrency * 16 * sizeof(float)),
                       "the q step allocation");
            check_cuda(cudaMalloc(&d_q_kb, 16 * kMaximumConcurrency * 16 * sizeof(float)),
                       "the q kb allocation");
            check_cuda(cudaMalloc(&d_conf_step, kMaximumConcurrency * sizeof(float)),
                       "the conf step allocation");
            check_cuda(cudaMalloc(&d_drafts_kb, kMaximumConcurrency * 16 * sizeof(std::int32_t)),
                       "the drafts kb allocation");
            check_cuda(cudaMalloc(&d_spec_extents, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec extents allocation");
            check_cuda(cudaMalloc(&d_spec_lengths, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec lengths allocation");
            check_cuda(cudaMalloc(&d_spec_anchors, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec anchors allocation");
            check_cuda(cudaMalloc(&d_spec_counts, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec counts allocation");
            check_cuda(cudaMalloc(&d_spec_accepted, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec accepted allocation");
            check_cuda(cudaMalloc(&d_spec_licensed, kMaxVerifyToks * sizeof(std::int32_t)),
                       "the spec licensed allocation");
            check_cuda(cudaMalloc(&d_target_dummy, kMaxVerifyToks * sizeof(std::int32_t)),
                       "the spec target dummy allocation");
        }
        check_cuda(cudaMemsetAsync(io, 0, static_cast<std::size_t>(plan.io), stream), "the io zero");
    }

    ~ProgramImpl() {
        for (auto& lane : lanes) {
            if (lane.vision_emb_buf != nullptr) {
                cudaFree(lane.vision_emb_buf);
                lane.vision_emb_buf = nullptr;
            }
        }
        for (auto& snap : prefix_cache) {
            if (snap.gdp_buf != nullptr) cudaFree(snap.gdp_buf);
            if (snap.tail_kv_buf != nullptr) cudaFree(snap.tail_kv_buf);
            if (snap.last_hidden_buf != nullptr) cudaFree(snap.last_hidden_buf);
        }
        prefix_cache.clear();
        for (auto& blk : kv_blocks) {
            if (blk.device_buf != nullptr) cudaFree(blk.device_buf);
        }
        kv_blocks.clear();
        if (d_target_dummy != nullptr) cudaFree(d_target_dummy);
        if (d_spec_licensed != nullptr) cudaFree(d_spec_licensed);
        if (d_spec_accepted != nullptr) cudaFree(d_spec_accepted);
        if (d_spec_counts != nullptr) cudaFree(d_spec_counts);
        if (d_spec_anchors != nullptr) cudaFree(d_spec_anchors);
        if (d_spec_lengths != nullptr) cudaFree(d_spec_lengths);
        if (d_spec_extents != nullptr) cudaFree(d_spec_extents);
        if (d_drafts_kb != nullptr) cudaFree(d_drafts_kb);
        if (d_conf_step != nullptr) cudaFree(d_conf_step);
        if (d_q_kb != nullptr) cudaFree(d_q_kb);
        if (d_q_step != nullptr) cudaFree(d_q_step);
        if (d_cand_kb != nullptr) cudaFree(d_cand_kb);
        if (d_cand_step != nullptr) cudaFree(d_cand_step);
        if (d_draft_pos != nullptr) cudaFree(d_draft_pos);
        if (d_top_lps != nullptr) cudaFree(d_top_lps);
        if (d_top_rows != nullptr) cudaFree(d_top_rows);
        if (d_batch_configs != nullptr) cudaFree(d_batch_configs);
        if (d_verify_logits != nullptr) cudaFree(d_verify_logits);
        if (d_prefill_carry != nullptr) cudaFree(d_prefill_carry);
        if (d_mtp_h_b != nullptr) cudaFree(d_mtp_h_b);
        if (d_mtp_h_a != nullptr) cudaFree(d_mtp_h_a);
        if (d_batch_hidden != nullptr) cudaFree(d_batch_hidden);
        if (d_draft_grid != nullptr) cudaFree(d_draft_grid);
        if (d_batch_argmax != nullptr) cudaFree(d_batch_argmax);
        if (d_batch_ids != nullptr) cudaFree(d_batch_ids);
        if (d_argmax_out != nullptr) cudaFree(d_argmax_out);
        if (mtp_hiddens != nullptr) cudaFree(mtp_hiddens);
        if (last_hiddens != nullptr) cudaFree(last_hiddens);
        for (void* p : gdp_replay_allocs) {
            if (p != nullptr) cudaFree(p);
        }
        if (io != nullptr) cudaFree(io);
        if (h_masks != nullptr) cudaFreeHost(h_masks);
        if (state_base != nullptr) cudaFree(state_base);
        arena.reset();
    }

    void init_gdp_replay_records() {
        std::vector<std::uint32_t> gdp_layer_ids;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] == MixerKind::Gdp) gdp_layer_ids.push_back(l);
        }
        if (gdp_layer_ids.empty()) return;
        const auto& gc = text.gdp;
        const std::int32_t gl = static_cast<std::int32_t>(gdp_layer_ids.size());
        const std::int32_t ws = 16; // max verify window (MTP K<=7 or N-gram K<=15 -> T<=16)
        const std::int32_t heads = static_cast<std::int32_t>(gc.key_heads);
        const std::int32_t kd    = static_cast<std::int32_t>(gc.key_head_dim);
        const std::int32_t vd    = static_cast<std::int32_t>(gc.value_head_dim);
        const std::int32_t hh    = static_cast<std::int32_t>(gc.householder);
        const std::int32_t qw    = heads * kd;
        const std::int32_t kw    = heads * hh * kd;
        const std::int32_t vw    = static_cast<std::int32_t>(gc.value_heads) * hh * vd;

        const auto alloc_dev = [&](std::size_t bytes, const char* what) -> void* {
            void* ptr = nullptr;
            check_cuda(cudaMalloc(&ptr, bytes), what);
            gdp_replay_allocs.push_back(ptr);
            return ptr;
        };

        for (std::uint32_t i = 0; i < concurrency; ++i) {
            auto& rec         = gdp_replay_records[i];
            rec.gdp_layers    = gl;
            rec.window_stride = ws;
            rec.q_width       = qw;
            rec.k_width       = kw;
            rec.v_width       = vw;
            rec.heads         = heads;
            rec.householder   = hh;
            rec.key_dim       = kd;
            rec.value_dim     = vd;
            rec.ssm_dtype     = options.fast_paths.fp16_gdn_state
                                    ? DType::FP16
                                    : (options.fast_paths.bf16_gdn_state ? DType::BF16 : DType::FP32);
            const std::size_t lt = static_cast<std::size_t>(gl) * ws;
            rec.q_in_rec  = static_cast<std::uint16_t*>(alloc_dev(lt * qw * 2, "gdp q_in_rec"));
            rec.k_in_rec  = static_cast<std::uint16_t*>(alloc_dev(lt * kw * 2, "gdp k_in_rec"));
            rec.v_in_rec  = static_cast<std::uint16_t*>(alloc_dev(lt * vw * 2, "gdp v_in_rec"));
            rec.k_norm_rec = static_cast<float*>(alloc_dev(lt * heads * hh * kd * 4, "gdp k_norm_rec"));
            rec.v_out_rec = static_cast<std::uint16_t*>(alloc_dev(lt * vw * 2, "gdp v_out_rec"));
            rec.decay_rec = static_cast<float*>(alloc_dev(lt * heads * 4, "gdp decay_rec"));
            rec.beta_rec  = static_cast<float*>(alloc_dev(lt * heads * hh * 4, "gdp beta_rec"));
            rec.d_ssm_ptrs = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp ssm_ptrs"));
            rec.d_qc_ptrs  = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp qc_ptrs"));
            rec.d_kc_ptrs  = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp kc_ptrs"));
            rec.d_vc_ptrs  = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp vc_ptrs"));

            std::vector<std::uint64_t> h_ssm(gl), h_qc(gl), h_kc(gl), h_vc(gl);
            for (std::int32_t g = 0; g < gl; ++g) {
                const auto& ls = states[i].layers[gdp_layer_ids[g]];
                h_ssm[g] = reinterpret_cast<std::uint64_t>(ls.ssm.data);
                h_qc[g]  = reinterpret_cast<std::uint64_t>(ls.q_conv.data);
                h_kc[g]  = reinterpret_cast<std::uint64_t>(ls.k_conv.data);
                h_vc[g]  = reinterpret_cast<std::uint64_t>(ls.v_conv.data);
            }
            check_cuda(cudaMemcpy(rec.d_ssm_ptrs, h_ssm.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp ssm_ptrs upload");
            check_cuda(cudaMemcpy(rec.d_qc_ptrs, h_qc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp qc_ptrs upload");
            check_cuda(cudaMemcpy(rec.d_kc_ptrs, h_kc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp kc_ptrs upload");
            check_cuda(cudaMemcpy(rec.d_vc_ptrs, h_vc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp vc_ptrs upload");
        }
    }

    void zero_gdp_state(std::uint32_t lane_index) {
        auto& st = states[lane_index];
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            auto& ls = st.layers[l];
            for (Tensor* t : {&ls.q_conv, &ls.k_conv, &ls.v_conv, &ls.ssm}) {
                check_cuda(cudaMemsetAsync(t->data, 0, t->bytes(), stream), "GDP state zero");
            }
        }
        st.position = 0;
        st.mtp_position = 0;
        st.invalidate_indexer_cache();
    }

    static constexpr std::size_t kMaxPrefixEntries  = 48;
    static constexpr std::uint32_t kPrefixBlockToks = 2048;
    static constexpr std::size_t kMaxPrefixBlocks   = 256; // 524,288 deduplicated KV tokens (512K shared pool)
    static constexpr std::uint32_t kTapStep         = 4096;
    std::uint32_t max_cached_tokens                 = 32768;

    struct PrefixKvBlock {
        bool valid                   = false;
        std::uint64_t key_hash       = 0;
        std::uint64_t prev_hash      = 0;
        std::uint32_t block_index    = 0;
        std::uint32_t ref_count      = 0;
        std::uint64_t lru_tick       = 0;
        std::vector<TokenId> tokens;
        std::uint8_t* device_buf     = nullptr;
        std::size_t device_cap       = 0;
    };

    struct PrefixSnapshot {
        std::vector<TokenId> tokens;
        std::vector<ImageTag> image_tags;
        bool is_endpoint             = false;
        std::uint64_t lru_tick       = 0;
        std::vector<std::uint32_t> block_ids;
        std::uint32_t tail_len       = 0;
        std::uint8_t* gdp_buf        = nullptr;
        std::size_t gdp_cap          = 0;
        std::uint8_t* tail_kv_buf    = nullptr;
        std::size_t tail_kv_cap      = 0;
        std::uint8_t* last_hidden_buf = nullptr;
    };

    static std::vector<ImageTag> build_image_tags(const std::vector<PreparedVisionImage>& imgs) {
        std::vector<ImageTag> out;
        out.reserve(imgs.size());
        for (const auto& img : imgs) {
            out.push_back(ImageTag{img.first_token, img.token_count, img.content_hash});
        }
        return out;
    }

    static std::vector<ImageTag> tags_for_prefix(const std::vector<ImageTag>& tags, std::uint32_t len) {
        std::vector<ImageTag> out;
        for (const auto& t : tags) {
            if (t.first_token < len) { out.push_back(t); }
        }
        return out;
    }

    static bool tags_cut_mid_image(const std::vector<ImageTag>& tags, std::uint32_t len) noexcept {
        for (const auto& t : tags) {
            if (t.first_token < len && len < t.first_token + t.token_count) { return true; }
        }
        return false;
    }

    static bool tags_match_prefix(const std::vector<ImageTag>& a, const std::vector<ImageTag>& b,
                                  std::uint32_t len) noexcept {
        std::size_t ia = 0, ib = 0;
        while (true) {
            const bool has_a = ia < a.size() && a[ia].first_token < len;
            const bool has_b = ib < b.size() && b[ib].first_token < len;
            if (!has_a && !has_b) { return true; }
            if (has_a != has_b || !(a[ia] == b[ib])) { return false; }
            ++ia;
            ++ib;
        }
    }

    static std::uint64_t hash_block_step(std::uint64_t prev_hash, std::uint32_t block_index,
                                         const TokenId* toks, std::uint32_t count,
                                         const std::vector<ImageTag>& tags = {}) noexcept {
        std::uint64_t h = prev_hash ^ (static_cast<std::uint64_t>(block_index) * 0x9E3779B97F4A7C15ULL);
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i])) +
                              0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBULL;
            h ^= x ^ (x >> 31);
        }
        const std::uint32_t block_end = (block_index + 1U) * kPrefixBlockToks;
        for (const auto& t : tags) {
            if (t.first_token >= block_end) { break; }
            std::uint64_t x = t.content_hash ^ (static_cast<std::uint64_t>(t.first_token) << 32) ^
                              static_cast<std::uint64_t>(t.token_count);
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBULL;
            h ^= x ^ (x >> 31);
        }
        return h;
    }

    std::size_t gdp_snapshot_bytes() const {
        std::size_t bytes = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            const auto& ls = states[0].layers[l];
            bytes += ls.q_conv.bytes() + ls.k_conv.bytes() + ls.v_conv.bytes() + ls.ssm.bytes();
        }
        return bytes;
    }

    std::size_t kv_range_bytes(std::uint32_t start_col, std::uint32_t count) const {
        if (count == 0) return 0;
        const std::size_t kd     = text.attention.head_dim;
        const std::size_t id     = text.indexer.head_dim;
        const bool fp8_kv        = options.fast_paths.fp8_kv_cache;
        const bool fp8_ik        = options.fast_paths.fp8_indexer;
        const std::size_t kv_e   = fp8_kv ? 1U : 2U;
        const std::size_t ik_e   = fp8_ik ? 1U : 2U;
        std::size_t dsa_layers   = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) ++dsa_layers;
        }
        const std::size_t per_layer =
            static_cast<std::size_t>(count) *
            (2 * kd * kv_e + (fp8_kv ? 8U : 0U) + id * ik_e + (fp8_ik ? 4U : 0U));
        const std::uint32_t m_count = (start_col == 0) ? (count > 0 ? count - 1U : 0U) : count;
        const std::size_t mtp_bytes =
            (params.mtp.has_value() && states[0].mtp.k_cache.data != nullptr)
                ? static_cast<std::size_t>(m_count) * (2 * kd * 2 + id * ik_e + (fp8_ik ? 4U : 0U))
                : 0;
        return dsa_layers * per_layer + mtp_bytes;
    }

    void copy_kv_range(std::uint32_t lane_index, std::uint8_t* buf, std::uint32_t start_col,
                       std::uint32_t count, bool to_state) {
        if (count == 0 || buf == nullptr) return;
        auto& st             = states[lane_index];
        std::size_t koff     = 0;
        const std::size_t kd = text.attention.head_dim;
        const std::size_t id = text.indexer.head_dim;
        const bool fp8_kv    = options.fast_paths.fp8_kv_cache;
        const bool fp8_ik    = options.fast_paths.fp8_indexer;
        const std::size_t kv_row = kd * (fp8_kv ? 1U : 2U);
        const std::size_t ik_row = id * (fp8_ik ? 1U : 2U);
        const std::size_t kv_b   = static_cast<std::size_t>(count) * kv_row;
        const std::size_t ik_b   = static_cast<std::size_t>(count) * ik_row;
        const std::size_t sc_b   = static_cast<std::size_t>(count) * 4U;
        const auto xfer = [&](void* state_ptr, std::size_t bytes, const char* what) {
            if (to_state) {
                check_cuda(cudaMemcpyAsync(state_ptr, buf + koff, bytes, cudaMemcpyDeviceToDevice, stream), what);
            } else {
                check_cuda(cudaMemcpyAsync(buf + koff, state_ptr, bytes, cudaMemcpyDeviceToDevice, stream), what);
            }
            koff += bytes;
        };
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] == MixerKind::Gdp) continue;
            auto& ls = st.layers[l];
            xfer(static_cast<std::uint8_t*>(ls.k_cache.data) + static_cast<std::size_t>(start_col) * kv_row, kv_b, "prefix k");
            xfer(static_cast<std::uint8_t*>(ls.v_cache.data) + static_cast<std::size_t>(start_col) * kv_row, kv_b, "prefix v");
            if (fp8_kv) {
                xfer(static_cast<std::uint8_t*>(ls.k_scales.data) + static_cast<std::size_t>(start_col) * 4U, sc_b, "prefix ks");
                xfer(static_cast<std::uint8_t*>(ls.v_scales.data) + static_cast<std::size_t>(start_col) * 4U, sc_b, "prefix vs");
            }
            xfer(static_cast<std::uint8_t*>(ls.ik_cache.data) + static_cast<std::size_t>(start_col) * ik_row, ik_b, "prefix ik");
            if (fp8_ik) {
                xfer(static_cast<std::uint8_t*>(ls.ik_scales.data) + static_cast<std::size_t>(start_col) * 4U, sc_b, "prefix iks");
            }
        }
        const std::uint32_t m_start = (start_col == 0) ? 0U : (start_col - 1U);
        const std::uint32_t m_count = (start_col == 0) ? (count > 0 ? count - 1U : 0U) : count;
        if (params.mtp.has_value() && st.mtp.k_cache.data != nullptr && m_count > 0) {
            const std::size_t mkv_row = kd * 2U;
            const std::size_t mkv     = static_cast<std::size_t>(m_count) * mkv_row;
            const std::size_t mik     = static_cast<std::size_t>(m_count) * ik_row;
            const std::size_t msc     = static_cast<std::size_t>(m_count) * 4U;
            xfer(static_cast<std::uint8_t*>(st.mtp.k_cache.data) + static_cast<std::size_t>(m_start) * mkv_row, mkv, "prefix mtp k");
            xfer(static_cast<std::uint8_t*>(st.mtp.v_cache.data) + static_cast<std::size_t>(m_start) * mkv_row, mkv, "prefix mtp v");
            xfer(static_cast<std::uint8_t*>(st.mtp.ik_cache.data) + static_cast<std::size_t>(m_start) * ik_row, mik, "prefix mtp ik");
            if (fp8_ik) {
                xfer(static_cast<std::uint8_t*>(st.mtp.ik_scales.data) + static_cast<std::size_t>(m_start) * 4U, msc, "prefix mtp iks");
            }
        }
    }

    void release_snapshot_blocks(PrefixSnapshot& s) {
        for (std::uint32_t bid : s.block_ids) {
            if (bid < kv_blocks.size() && kv_blocks[bid].ref_count > 0) {
                kv_blocks[bid].ref_count -= 1;
            }
        }
        s.block_ids.clear();
        s.tail_len = 0;
    }

    void evict_snapshot_index(std::size_t snap_idx) {
        if (snap_idx >= prefix_cache.size()) return;
        release_snapshot_blocks(prefix_cache[snap_idx]);
        prefix_cache[snap_idx].tokens.clear();
        prefix_cache[snap_idx].image_tags.clear();
        prefix_cache[snap_idx].lru_tick = 0;
        ++prefix_cache_epoch_;
    }

    std::uint32_t acquire_kv_block(std::uint32_t lane_index, std::uint32_t block_index,
                                   std::uint64_t key_hash, std::uint64_t prev_hash,
                                   const TokenId* block_toks) {
        // 1. Content-addressed dedup hit across all cached prefixes & taps.
        for (std::uint32_t i = 0; i < kv_blocks.size(); ++i) {
            auto& b = kv_blocks[i];
            if (b.valid && b.block_index == block_index && b.key_hash == key_hash &&
                b.prev_hash == prev_hash && b.tokens.size() == kPrefixBlockToks &&
                std::equal(b.tokens.begin(), b.tokens.end(), block_toks)) {
                b.ref_count += 1;
                b.lru_tick = ++prefix_lru_clock;
                prefix_stats_.blocks_reattached += 1;
                return i;
            }
        }
        // 2. Reuse a zero-refcount LRU block slot if available or at pool cap.
        std::uint32_t slot = UINT32_MAX;
        std::uint64_t best_lru = UINT64_MAX;
        for (std::uint32_t i = 0; i < kv_blocks.size(); ++i) {
            if (!kv_blocks[i].valid || kv_blocks[i].ref_count == 0) {
                if (kv_blocks[i].lru_tick < best_lru) {
                    best_lru = kv_blocks[i].lru_tick;
                    slot     = i;
                }
            }
        }
        if (slot == UINT32_MAX && kv_blocks.size() < kMaxPrefixBlocks) {
            slot = static_cast<std::uint32_t>(kv_blocks.size());
            kv_blocks.emplace_back();
        }
        // 3. If every block is referenced and we are at cap, evict oldest snapshot(s) to free blocks.
        while (slot == UINT32_MAX && !prefix_cache.empty()) {
            std::size_t oldest_idx = 0;
            std::uint64_t oldest_tick = UINT64_MAX;
            for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
                if (!prefix_cache[i].tokens.empty() && prefix_cache[i].lru_tick < oldest_tick) {
                    oldest_tick = prefix_cache[i].lru_tick;
                    oldest_idx  = i;
                }
            }
            if (oldest_tick == UINT64_MAX) break;
            evict_snapshot_index(oldest_idx);
            for (std::uint32_t i = 0; i < kv_blocks.size(); ++i) {
                if (kv_blocks[i].ref_count == 0 && kv_blocks[i].lru_tick < best_lru) {
                    best_lru = kv_blocks[i].lru_tick;
                    slot     = i;
                }
            }
        }
        if (slot == UINT32_MAX) return UINT32_MAX;

        auto& b = kv_blocks[slot];
        if (b.valid) { prefix_stats_.evicted_blocks += 1; }
        const std::uint32_t start_col = block_index * kPrefixBlockToks;
        const std::size_t need = kv_range_bytes(start_col, kPrefixBlockToks);
        if (need > b.device_cap) {
            if (b.device_buf != nullptr) cudaFree(b.device_buf);
            b.device_buf = nullptr;
            check_cuda(cudaMalloc(&b.device_buf, need), "prefix kv block alloc");
            b.device_cap = need;
        }
        copy_kv_range(lane_index, b.device_buf, start_col, kPrefixBlockToks, /*to_state=*/false);
        b.valid       = true;
        b.key_hash    = key_hash;
        b.prev_hash   = prev_hash;
        b.block_index = block_index;
        b.ref_count   = 1;
        b.lru_tick    = ++prefix_lru_clock;
        b.tokens.assign(block_toks, block_toks + kPrefixBlockToks);
        prefix_stats_.blocks_inserted += 1;
        return slot;
    }

    void save_prefix_snapshot(std::uint32_t lane_index, const std::vector<TokenId>& toks,
                              const std::uint8_t* last_h_ptr, bool is_endpoint) {
        if (!options.context_cache_enabled) return;
        const std::uint32_t len = static_cast<std::uint32_t>(toks.size());
        if (len == 0 || len > max_cached_tokens || last_h_ptr == nullptr) return;
        const auto& lane_tags = lanes[lane_index].image_tags;
        if (tags_cut_mid_image(lane_tags, len)) return;
        const std::vector<ImageTag> prefix_tags = tags_for_prefix(lane_tags, len);
        // Reuse existing exact-match slot if present (zero KV copy!).
        for (auto& s : prefix_cache) {
            if (s.tokens == toks && s.image_tags == prefix_tags) {
                s.lru_tick = ++prefix_lru_clock;
                s.is_endpoint = s.is_endpoint || is_endpoint;
                for (std::uint32_t bid : s.block_ids) {
                    if (bid < kv_blocks.size()) kv_blocks[bid].lru_tick = s.lru_tick;
                }
                return;
            }
        }
        PrefixSnapshot* target = nullptr;
        for (auto& s : prefix_cache) {
            if (s.tokens.empty()) {
                target = &s;
                break;
            }
        }
        if (target == nullptr) {
            if (prefix_cache.size() >= kMaxPrefixEntries) {
                auto oldest = std::min_element(
                    prefix_cache.begin(), prefix_cache.end(),
                    [](const PrefixSnapshot& a, const PrefixSnapshot& b) {
                        return a.lru_tick < b.lru_tick;
                    });
                release_snapshot_blocks(*oldest);
                target = &(*oldest);
            } else {
                prefix_cache.emplace_back();
                target = &prefix_cache.back();
            }
        }

        const std::uint32_t num_blocks = len / kPrefixBlockToks;
        const std::uint32_t tail_len   = len % kPrefixBlockToks;
        std::vector<std::uint32_t> new_blocks;
        new_blocks.reserve(num_blocks);
        std::uint64_t rolling_hash = 0xCBF29CE484222325ULL;
        for (std::uint32_t b = 0; b < num_blocks; ++b) {
            const std::uint64_t prev_h = rolling_hash;
            rolling_hash = hash_block_step(prev_h, b, toks.data() + b * kPrefixBlockToks,
                                           kPrefixBlockToks, prefix_tags);
            const std::uint32_t bid = acquire_kv_block(
                lane_index, b, rolling_hash, prev_h, toks.data() + b * kPrefixBlockToks);
            if (bid == UINT32_MAX) {
                for (std::uint32_t got : new_blocks) {
                    if (got < kv_blocks.size() && kv_blocks[got].ref_count > 0) {
                        kv_blocks[got].ref_count -= 1;
                    }
                }
                return;
            }
            new_blocks.push_back(bid);
        }

        target->tokens      = toks;
        target->image_tags  = prefix_tags;
        target->is_endpoint = is_endpoint;
        target->lru_tick    = ++prefix_lru_clock;
        target->block_ids   = std::move(new_blocks);
        target->tail_len    = tail_len;

        const std::size_t gb = gdp_snapshot_bytes();
        const std::size_t tb = kv_range_bytes(num_blocks * kPrefixBlockToks, tail_len);
        const std::size_t hb = static_cast<std::size_t>(H) * 2;
        if (gb > target->gdp_cap) {
            if (target->gdp_buf != nullptr) cudaFree(target->gdp_buf);
            target->gdp_buf = nullptr;
            check_cuda(cudaMalloc(&target->gdp_buf, gb), "prefix gdp alloc");
            target->gdp_cap = gb;
        }
        if (tb > target->tail_kv_cap) {
            if (target->tail_kv_buf != nullptr) cudaFree(target->tail_kv_buf);
            target->tail_kv_buf = nullptr;
            check_cuda(cudaMalloc(&target->tail_kv_buf, tb), "prefix tail kv alloc");
            target->tail_kv_cap = tb;
        }
        if (target->last_hidden_buf == nullptr) {
            check_cuda(cudaMalloc(&target->last_hidden_buf, hb), "prefix hidden alloc");
        }

        auto& st = states[lane_index];
        std::size_t goff = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            auto& ls = st.layers[l];
            for (const Tensor* t : {&ls.q_conv, &ls.k_conv, &ls.v_conv, &ls.ssm}) {
                const std::size_t b = t->bytes();
                check_cuda(cudaMemcpyAsync(target->gdp_buf + goff, t->data, b,
                                           cudaMemcpyDeviceToDevice, stream),
                           "prefix gdp save");
                goff += b;
            }
        }
        if (tail_len > 0) {
            copy_kv_range(lane_index, target->tail_kv_buf, num_blocks * kPrefixBlockToks, tail_len,
                          /*to_state=*/false);
        }
        check_cuda(cudaMemcpyAsync(target->last_hidden_buf, last_h_ptr, hb,
                                   cudaMemcpyDeviceToDevice, stream),
                   "prefix hidden save");
        if (is_endpoint) {
            prefix_stats_.endpoints_created += 1;
        } else {
            prefix_stats_.taps_created += 1;
        }
        ++prefix_cache_epoch_;
    }

    void restore_prefix_snapshot(std::uint32_t lane_index, PrefixSnapshot& snap) {
        const std::uint32_t len = static_cast<std::uint32_t>(snap.tokens.size());
        snap.lru_tick           = ++prefix_lru_clock;
        auto& st                = states[lane_index];
        std::size_t goff        = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            auto& ls = st.layers[l];
            for (Tensor* t : {&ls.q_conv, &ls.k_conv, &ls.v_conv, &ls.ssm}) {
                const std::size_t b = t->bytes();
                check_cuda(cudaMemcpyAsync(t->data, snap.gdp_buf + goff, b,
                                           cudaMemcpyDeviceToDevice, stream),
                           "prefix gdp restore");
                goff += b;
            }
        }
        for (std::size_t b = 0; b < snap.block_ids.size(); ++b) {
            auto& blk = kv_blocks[snap.block_ids[b]];
            blk.lru_tick = snap.lru_tick;
            copy_kv_range(lane_index, blk.device_buf,
                          static_cast<std::uint32_t>(b) * kPrefixBlockToks, kPrefixBlockToks,
                          /*to_state=*/true);
        }
        if (snap.tail_len > 0) {
            copy_kv_range(lane_index, snap.tail_kv_buf,
                          static_cast<std::uint32_t>(snap.block_ids.size()) * kPrefixBlockToks,
                          snap.tail_len, /*to_state=*/true);
        }
        st.position     = static_cast<std::int32_t>(len);
        st.mtp_position = len > 0 ? static_cast<std::int32_t>(len - 1) : 0;
        st.invalidate_indexer_cache();
        lanes[lane_index].saved_prefix_hidden = snap.last_hidden_buf;
        prefix_stats_.snapshot_hits += 1;
        prefix_stats_.reused_tokens += len;
    }

    struct Lane {
        bool bound = false;
        std::uint64_t epoch = 0;
        std::vector<TokenId> prompt;
        std::vector<TokenId> history_tokens;
        std::vector<PreparedVisionImage> images;
        std::vector<ImageTag> image_tags;
        std::uint8_t* vision_emb_buf = nullptr;
        std::size_t vision_emb_cap   = 0;
        std::vector<std::uint32_t> vision_emb_offsets;
        bool vision_encoded = false;
        std::uint32_t reused_tokens = 0;
        PrefixReusePath reuse_path  = PrefixReusePath::Root;
        const std::uint8_t* saved_prefix_hidden = nullptr;
        std::uint32_t prefill_cursor = 0;
        bool prefill_have_carry = false;
        bool decode_ready = false;
        bool replaying = false;
        bool replay_have_carry = false;
        bool resume_was_decode_ready = false;
        std::uint32_t replay_cursor = 0;
        std::uint32_t replay_target = 0;
        std::uint32_t processed = 0;  // prompt suffix tokens consumed so far
        std::int32_t pos = 0;         // the next position the state will consume
        TokenId last = -1;            // the token the next decode consumes (the last accepted output)
        TokenId pending = -1;         // the sampled token of the open pending batch
        std::uint64_t seed = 0;
        std::uint32_t generated = 0;
        std::optional<runtime::ResolvedExecutionOptions> options;
        std::int32_t round_start = 0;  // the position the open pending round consumed from
        std::uint32_t round_count = 0; // the tokens the open pending round produced
        std::uint64_t speculative_rounds = 0;
        std::uint64_t speculative_drafted = 0;
        std::uint64_t speculative_accepted = 0;
        std::uint64_t speculative_fallbacks = 0;
        std::uint64_t ngram_rounds = 0;
        std::uint64_t ngram_drafted = 0;
        std::uint64_t ngram_accepted = 0;
        std::unique_ptr<models::qwen3_5::detail::NgramProposer> ngram;
        bool ngram_ingested = false;
        std::array<std::uint64_t, 7> speculative_accepted_at{};
        std::array<std::uint64_t, 7> speculative_full_rounds_by_length{};
        struct MtpCondAccept {
            static constexpr double kDecay = 0.90;
            static constexpr double kPrior = 0.65;
            static constexpr double kPriorWeight = 2.0;
            static constexpr double kShrink = 3.0;
            std::array<double, 8> tested{};
            std::array<double, 8> accepted{};
            std::uint32_t current_k = 0;
            std::uint32_t rounds    = 0;

            void observe(std::uint32_t k, std::uint32_t acc) noexcept {
                for (std::size_t i = 0; i < 8; ++i) {
                    tested[i] *= kDecay;
                    accepted[i] *= kDecay;
                }
                const std::uint32_t lim = std::min<std::uint32_t>(k, 8U);
                for (std::uint32_t i = 0; i < lim; ++i) {
                    tested[i] += 1.0;
                    if (i < acc) {
                        accepted[i] += 1.0;
                    } else {
                        break;
                    }
                }
                ++rounds;
            }
            [[nodiscard]] double pooled() const noexcept {
                double t = kPriorWeight, a = kPriorWeight * kPrior;
                for (std::size_t i = 0; i < 8; ++i) {
                    t += tested[i];
                    a += accepted[i];
                }
                return a / t;
            }
            [[nodiscard]] double expected_tokens(std::uint32_t k) const noexcept {
                const double pool = pooled();
                double total = 1.0, prefix = 1.0;
                const std::uint32_t lim = std::min<std::uint32_t>(k, 8U);
                for (std::uint32_t i = 0; i < lim; ++i) {
                    const double p = (accepted[i] + kShrink * pool) / (tested[i] + kShrink);
                    prefix *= p;
                    total += prefix;
                }
                return total;
            }
        };
        MtpCondAccept mtp_accept;
        std::uint64_t prefill_ns = 0;  // the prompt calls' wall time
        std::uint64_t decode_ns = 0;   // the decode rounds' wall time
        bool terminal = false;
        std::uint64_t transaction = 0;
    };

    const execution::Parameters& params;
    const Config& config;
    const TextConfig& text;
    ProgramOptions options;
    ProgramDevicePlan plan;
    std::int32_t vocab = 0, H = 0, S = 0, W = 0;
    std::uint32_t head_bytes = 2;
    std::uint32_t max_context = 0, concurrency = 1, prefill_chunk = 256, mtp_draft_tokens = 0;
    std::uint32_t ngram_draft_tokens = 0, ngram_min_match = 12;
    std::vector<execution::GdpReplayRecord> gdp_replay_records;
    std::vector<void*> gdp_replay_allocs;
    std::vector<PrefixKvBlock> kv_blocks;
    std::vector<PrefixSnapshot> prefix_cache;
    HybridPrefixCacheStats prefix_stats_;
    std::uint64_t prefix_cache_epoch_ = 0;
    std::uint64_t prefix_lru_clock = 0;
    std::uint8_t* last_hiddens = nullptr;
    std::uint8_t* mtp_hiddens = nullptr;
    TokenId* d_argmax_out = nullptr;
    TokenId* d_batch_ids = nullptr;
    TokenId* d_batch_argmax = nullptr;
    TokenId* d_draft_grid = nullptr;
    std::uint8_t* d_batch_hidden = nullptr;
    std::uint8_t* d_mtp_h_a = nullptr;
    std::uint8_t* d_mtp_h_b = nullptr;
    std::uint8_t* d_prefill_carry = nullptr;
    std::uint8_t* d_verify_logits = nullptr;
    void* d_batch_configs = nullptr;
    std::int32_t* d_top_rows = nullptr;
    float* d_top_lps = nullptr;
    std::int32_t* d_draft_pos = nullptr;
    std::int32_t* d_cand_step = nullptr;
    std::int32_t* d_cand_kb = nullptr;
    float* d_q_step = nullptr;
    float* d_q_kb = nullptr;
    float* d_conf_step = nullptr;
    std::int32_t* d_drafts_kb = nullptr;
    std::int32_t* d_spec_extents = nullptr;
    std::int32_t* d_spec_lengths = nullptr;
    std::int32_t* d_spec_anchors = nullptr;
    std::int32_t* d_spec_counts = nullptr;
    std::int32_t* d_spec_accepted = nullptr;
    std::int32_t* d_spec_licensed = nullptr;
    std::int32_t* d_target_dummy = nullptr;
    execution::MoeSideStream moe_side;
    std::array<execution::BatchDecodeGraph, 12> batch_graphs;
    std::array<execution::MtpStepGraph, 12> mtp_graphs;
    std::uint64_t graph_lru_clock = 0;
    std::size_t state_bytes = 0;
    std::uint8_t* state_base = nullptr;
    std::vector<execution::SequenceState> states;
    std::vector<std::unique_ptr<execution::DecodeGraph>> decode_graphs;
    std::unique_ptr<DeviceArena> arena;
    void* io = nullptr;
    TokenId* ids = nullptr;
    std::int32_t* positions = nullptr;
    TokenId* sampled = nullptr;
    std::size_t mask_words = 0;
    std::size_t mask_slots = 0;
    std::uint32_t* d_masks = nullptr;
    std::uint32_t* h_masks = nullptr;
    std::vector<ops::SamplingConfig> h_configs;
    void* d_configs = nullptr;
    std::int32_t* counts = nullptr;
    std::uint8_t* hidden = nullptr;
    std::uint8_t* logits = nullptr;
    std::vector<Lane> lanes;
    bool binding = false;
    std::uint32_t binding_lane = 0;
    bool pausing = false;
    std::uint32_t pausing_lane = 0;
    std::uint64_t next_transaction = 1;
    std::uint64_t pending_transaction = 0;
    // the pending batch's host storage
    std::array<TokenId, kMaximumConcurrency * 8> batch_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> batch_counts{};
    std::array<SequenceHandle, kMaximumConcurrency> batch_rows{};
    std::array<runtime::PendingRowFailure, kMaximumConcurrency> batch_failures{};
    std::size_t batch_row_count = 0;
    std::uint32_t batch_stride = 1;
    std::uint64_t reserved_bytes = 0;
    std::function<void()> waker;
    cudaStream_t stream = nullptr;
    DeviceExecutionView execution;

    // ---- helpers ----
    Lane& lane_for(SequenceHandle h) {
        if (ContractAccess::owner(h) != this || ContractAccess::lane(h) >= lanes.size()) {
            throw std::invalid_argument("nemochonk program: the sequence handle does not belong to this Program");
        }
        Lane& lane = lanes[ContractAccess::lane(h)];
        if (!lane.bound || lane.epoch != ContractAccess::epoch(h)) {
            throw std::invalid_argument("nemochonk program: stale sequence handle");
        }
        return lane;
    }
    SequenceHandle handle_for(std::uint32_t idx) const {
        return ContractAccess::handle(this, idx, lanes[idx].epoch);
    }
    const execution::SequenceState& state_for(std::uint32_t idx) const { return states[idx]; }
    execution::SequenceState& state_for(std::uint32_t idx) { return states[idx]; }
    std::uint32_t lane_index_of(const Lane& lane) const {
        return static_cast<std::uint32_t>(&lane - lanes.data());
    }
    DType logit_dtype() const noexcept { return text.head_fp32 ? DType::FP32 : DType::BF16; }
    Tensor logits_tensor(std::uint32_t lane) {
        return Tensor(logits + static_cast<std::size_t>(lane) * vocab * head_bytes, logit_dtype(),
                      {vocab, 1});
    }

    // The prefill's last hidden column through the output head (the whole [V, T] logits are not
    // materialized; only the sampled column is projected).
    void project_head(const std::uint8_t* hidden_row, std::uint32_t lane) {
        Tensor x(const_cast<std::uint8_t*>(hidden_row), DType::BF16, {H, 1});
        Tensor out = logits_tensor(lane);
        ops::linear(x, params.output_head.weight, out, params.output_head.policy, *arena, stream);
    }

    bool is_lane_greedy_screened(const Lane& lane) const {
        return options.fast_paths.screened_lm_head && params.output_head_screen.has_value() &&
               lane.options && lane.options->sampling.temperature == 0.0F &&
               lane.options->sampling.presence_penalty == 0.0F &&
               lane.options->sampling.frequency_penalty == 0.0F;
    }

    execution::BatchDecodeGraph* select_batch_graph(
        std::int32_t rows, std::int32_t tokens_per_lane, bool recording, bool allow_draft_prune,
        std::uint32_t base_mask, void* ids_ptr, void* hid_ptr, void* logits_ptr,
        void* screened_ptr, const std::array<execution::SequenceState*, kMaximumConcurrency>& st_ptrs,
        const std::array<execution::GdpReplayRecord*, kMaximumConcurrency>& rep_ptrs) {
        const auto state_key = [](const execution::SequenceState& st) -> void* {
            if (!st.layers.empty()) {
                if (st.layers[0].ssm.data != nullptr) return st.layers[0].ssm.data;
                if (st.layers[0].k_cache.data != nullptr) return st.layers[0].k_cache.data;
            }
            return st.mtp.k_cache.data;
        };
        const bool use_side = moe_side.enabled && moe_side.stream != nullptr;
        execution::BatchDecodeGraph* lru = &batch_graphs[0];
        for (auto& g : batch_graphs) {
            if (g.lru_tick < lru->lru_tick) lru = &g;
            if (!g.segments.empty() && g.params == &params && g.lanes == rows &&
                g.tokens_per_lane == tokens_per_lane && g.recording == recording &&
                g.allow_draft_prune == allow_draft_prune && g.base_token_mask == base_mask &&
                g.use_moe_side == use_side && g.ids_ptr == ids_ptr && g.hidden_ptr == hid_ptr &&
                g.logits_ptr == logits_ptr && g.screened_ptr == screened_ptr) {
                bool ok = true;
                for (std::int32_t b = 0; b < rows; ++b) {
                    if (g.state_keys[b] != state_key(*st_ptrs[b]) ||
                        g.replay_keys[b] != (recording ? static_cast<void*>(rep_ptrs[b]) : nullptr)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    g.lru_tick = ++graph_lru_clock;
                    return &g;
                }
            }
        }
        lru->lru_tick = ++graph_lru_clock;
        return lru;
    }

    execution::MtpStepGraph* select_mtp_graph(
        std::int32_t rows, void* tokens_ptr, void* prev_h_ptr, void* out_h_ptr, void* logits_ptr,
        void* screened_ptr, const std::array<execution::SequenceState*, kMaximumConcurrency>& st_ptrs,
        void* screened_top_rows_ptr = nullptr, void* screened_top_lps_ptr = nullptr) {
        const bool use_side = moe_side.enabled && moe_side.stream != nullptr;
        execution::MtpStepGraph* lru = &mtp_graphs[0];
        for (auto& g : mtp_graphs) {
            if (g.lru_tick < lru->lru_tick) lru = &g;
            if (g.seg_pre != nullptr && g.seg_post != nullptr && g.params == &params &&
                g.lanes == rows && g.use_moe_side == use_side && g.tokens_ptr == tokens_ptr &&
                g.prev_h_ptr == prev_h_ptr && g.out_h_ptr == out_h_ptr &&
                g.logits_ptr == logits_ptr && g.screened_ptr == screened_ptr &&
                g.screened_top_rows == screened_top_rows_ptr &&
                g.screened_top_lps == screened_top_lps_ptr) {
                bool ok = true;
                for (std::int32_t b = 0; b < rows; ++b) {
                    if (g.state_keys[b] != st_ptrs[b]->mtp.k_cache.data) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    g.lru_tick = ++graph_lru_clock;
                    return &g;
                }
            }
        }
        lru->lru_tick = ++graph_lru_clock;
        return lru;
    }

    ops::SamplingMask fill_row_mask(runtime::TokenMaskProvider* masks, std::size_t provider_row,
                                    std::uint32_t slot, bool& dead) {
        dead = false;
        if (masks == nullptr || !masks->constrained(provider_row)) { return {}; }
        std::uint32_t* h_slot = h_masks + static_cast<std::size_t>(slot) * mask_words;
        std::uint32_t* d_slot = d_masks + static_cast<std::size_t>(slot) * mask_words;
        const std::uint64_t dead_bits =
            masks->fill(provider_row, {}, std::span<std::uint32_t>(h_slot, mask_words));
        dead = (dead_bits & 1U) != 0;
        const std::size_t bytes = mask_words * sizeof(std::uint32_t);
        check_cuda(cudaMemcpyAsync(d_slot, h_slot, bytes, cudaMemcpyHostToDevice, stream),
                   "the grammar mask upload");
        masks->uploaded(provider_row, bytes);
        return ops::SamplingMask{d_slot, static_cast<std::int32_t>(mask_words)};
    }

    runtime::PendingRowFailure sample_lane_from(std::uint32_t lane_index, const Tensor& lg,
                                                runtime::TokenMaskProvider* masks = nullptr,
                                                std::size_t provider_row = 0,
                                                const ops::SamplingMask* prefilled_mask = nullptr,
                                                bool prefilled_dead = false) {
        Lane& lane = lanes[lane_index];
        const auto& ro = *lane.options;
        ops::SamplingConfig& cfg = h_configs[lane_index];
        cfg = ops::SamplingConfig{};
        cfg.temperature = ro.sampling.temperature;
        cfg.top_k = ro.sampling.top_k;
        cfg.top_p = ro.sampling.top_p;
        cfg.min_p = ro.sampling.min_p;
        cfg.presence_penalty = ro.sampling.presence_penalty;
        cfg.frequency_penalty = ro.sampling.frequency_penalty;
        cfg.seed = ro.sampling.seed;
        cfg.token_counts = counts + static_cast<std::size_t>(lane_index) * vocab;
        cfg.nonfinite = nullptr;
        bool dead = false;
        if (masks != nullptr) {
            const runtime::ReasoningBan ban = masks->reasoning_ban(provider_row);
            cfg.reasoning_close             = ban.close;
            cfg.reasoning_ends[0]           = ban.ends[0];
            cfg.reasoning_ends[1]           = ban.ends[1];
            cfg.reasoning_withheld          = ban.withheld;
            if (prefilled_mask != nullptr) {
                cfg.mask = *prefilled_mask;
                dead     = prefilled_dead;
            } else if (masks->constrained(provider_row)) {
                cfg.mask = fill_row_mask(masks, provider_row, lane_index, dead);
            }
        }
        check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(d_configs) +
                                       static_cast<std::size_t>(lane_index) * sizeof(ops::SamplingConfig),
                                   &cfg, sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice, stream),
                   "the sampling config copy");
        const std::int32_t logical = lane.pos;
        check_cuda(cudaMemcpyAsync(positions + lane_index, &logical, 4, cudaMemcpyHostToDevice, stream),
                   "the sampling position copy");
        Tensor out(sampled + lane_index, DType::I32, {1});
        Tensor pos(positions + lane_index, DType::I32, {1});
        ops::sample(lg, out, vocab, reinterpret_cast<const ops::SamplingConfig*>(d_configs) + lane_index, pos,
                    ops::kSamplePurposeDecode, *arena, stream);
        TokenId value = 0;
        check_cuda(cudaMemcpyAsync(&value, sampled + lane_index, sizeof(TokenId), cudaMemcpyDeviceToHost, stream),
                   "the sampled token copy");
        check_cuda(cudaStreamSynchronize(stream), "the sampled token read");
        lane.pending = value;
        return dead ? runtime::PendingRowFailure::ConstraintDeadEnd : runtime::PendingRowFailure::None;
    }

    runtime::PendingRowFailure sample_lane(std::uint32_t lane_index,
                                           runtime::TokenMaskProvider* masks = nullptr,
                                           std::size_t provider_row = 0,
                                           const ops::SamplingMask* prefilled_mask = nullptr,
                                           bool prefilled_dead = false) {
        return sample_lane_from(lane_index, logits_tensor(lane_index), masks, provider_row,
                                prefilled_mask, prefilled_dead);
    }

    // ---- prefill/decode ----
    void run_decode_step(std::uint32_t lane_index) {
        Lane& lane = lanes[lane_index];
        Tensor hidden_tensor(hidden + static_cast<std::size_t>(lane_index) * H * 2, DType::BF16, {H, 1});
        Tensor logits_out = logits_tensor(lane_index);
        execution::decode_forward(params, config, static_cast<std::int32_t>(lane.last), hidden_tensor,
                                  &logits_out, *arena, execution, state_for(lane_index),
                                  decode_graphs[lane_index].get());
        lane.pos = state_for(lane_index).position;
        if (last_hiddens != nullptr) {
            check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(lane_index) * H * 2,
                                       hidden_tensor.data, static_cast<std::size_t>(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "the last_hidden copy");
        }
    }

    // One speculative MTP round for greedy decoding (temperature == 0): drafts K tokens with
    // mtp_step, verifies [last, d_0, ..., d_{K-1}] in a single target verify_forward pass, and
    // returns the verified accepted tokens (1 .. K+1). Exact greedy equivalence is preserved.
    std::uint32_t run_mtp_greedy_round(std::uint32_t lane_index, TokenId* out_tokens) {
        Lane& lane = lanes[lane_index];
        auto& st   = state_for(lane_index);
        const std::int32_t start_pos = st.position;
        const std::uint32_t max_fit =
            (start_pos + 1 < static_cast<std::int32_t>(max_context))
                ? static_cast<std::uint32_t>(max_context - start_pos - 1)
                : 0U;
        // A speculative round publishes K + 1 verified tokens. Keep the final round inside the
        // request's remaining output budget; otherwise OutputSession correctly rejects an
        // overlong batch (and the benchmark cannot complete fixed-length decode workloads).
        const std::uint32_t output_left =
            lane.options && lane.options->requested_output_tokens > lane.generated
                ? lane.options->requested_output_tokens - lane.generated
                : 0U;
        const std::uint32_t budget_fit = output_left > 0 ? output_left - 1 : 0;
        const std::uint32_t K = std::min({mtp_draft_tokens, max_fit, budget_fit});
        if (K == 0) {
            prepare_logits(lane_index);
            out_tokens[0] = lane.pending;
            return 1;
        }
        nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp, K);
        std::array<TokenId, 8> drafts{};
        std::uint8_t* lh_ptr = last_hiddens + static_cast<std::size_t>(lane_index) * H * 2;
        std::uint8_t* mh_ptr = mtp_hiddens + static_cast<std::size_t>(lane_index) * H * 2;
        Tensor cur_h(lh_ptr, DType::BF16, {H, 1});
        Tensor nxt_h(mh_ptr, DType::BF16, {H, 1});
        Tensor lg = logits_tensor(lane_index);
        TokenId* argmax_base = d_argmax_out + static_cast<std::size_t>(lane_index) * 16;
        TokenId* verify_base = argmax_base + 8;
        const std::int32_t initial_token = lane.last;
        check_cuda(cudaMemcpyAsync(argmax_base, &initial_token, sizeof(initial_token),
                                   cudaMemcpyHostToDevice, stream),
                   "the initial MTP token copy");
        // Sync MTP position to start_pos - 1: advance_prefill populated mtp[0 .. start_pos - 2],
        // so draft d=0 (lane.last, hidden[start_pos - 1]) must write mtp[start_pos - 1] with no gap.
        st.mtp_position = start_pos > 0 ? start_pos - 1 : 0;
        const bool use_screened_draft = params.output_head_screen.has_value();
        for (std::uint32_t d = 0; d < K; ++d) {
            nvtx::ScopedRange draft_range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Mtp, d);
            Tensor token(argmax_base + d, DType::I32, {1});
            Tensor next_token(argmax_base + d + 1, DType::I32, {1});
            if (use_screened_draft) {
                execution::mtp_step(params, config, token,
                                    d == 0 ? cur_h : nxt_h, nxt_h, nullptr, *arena, execution, st);
                ops::screened_head_argmax_fp8(nxt_h, params.output_head.weight,
                                              *params.output_head_screen, vocab,
                                              ops::ScreenedHeadPolicy{}, next_token, *arena,
                                              stream);
            } else {
                execution::mtp_step(params, config, token,
                                    d == 0 ? cur_h : nxt_h, nxt_h, &lg, *arena, execution, st);
                ops::argmax(lg, next_token, vocab, stream);
            }
        }

        const std::int32_t T = static_cast<std::int32_t>(K + 1);
        execution::GdpReplayRecord* replay =
            lane_index < gdp_replay_records.size() && gdp_replay_records[lane_index].gdp_layers > 0
                ? &gdp_replay_records[lane_index]
                : nullptr;

        std::array<TokenId, 8> target_toks{};
        std::uint32_t accepted = 1;
        {
            nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp, T);
            auto scope = arena->scope();
            // Zero mid-round sync: argmax_base[0] holds lane.last and [1..K] hold the K drafts.
            Tensor ids_t(argmax_base, DType::I32, {T});
            Tensor hid_t = arena->alloc(DType::BF16, {H, T});
            Tensor lg_t  = arena->alloc(logit_dtype(), {vocab, T});
            execution::verify_forward(params, config, ids_t, hid_t, &lg_t, *arena, execution, st,
                                      replay);
            Tensor target_ids(verify_base, DType::I32, {T});
            ops::argmax(lg_t, target_ids, vocab, stream);
            std::array<TokenId, 16> both{};
            check_cuda(cudaMemcpyAsync(both.data(), argmax_base, sizeof(both),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP draft+target argmax copy");
            check_cuda(cudaStreamSynchronize(stream), "the MTP draft+target argmax wait");
            for (std::uint32_t d = 0; d < K; ++d) drafts[d] = both[1 + d];
            for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(T); ++j) target_toks[j] = both[8 + j];
            for (std::uint32_t d = 0; d < K; ++d) {
                if (target_toks[d] == drafts[d]) {
                    accepted += 1;
                } else {
                    break;
                }
            }
            for (std::uint32_t j = 0; j < accepted; ++j) {
                out_tokens[j] = target_toks[j];
            }
            // Copy the last accepted target hidden state for the next MTP round.
            const std::uint32_t h_col = accepted - 1;
            if (accepted >= 2) {
                // Position start_pos - 1 was already populated by draft d=0 with true (lane.last,
                // prev_last_hidden). Positions start_pos .. start_pos + accepted - 2 were written
                // with draft hiddens and must be refreshed with verified tokens + true target hiddens.
                const std::int32_t refresh_count = static_cast<std::int32_t>(accepted - 1);
                Tensor refresh_ids = arena->alloc(DType::I32, {refresh_count});
                check_cuda(cudaMemcpyAsync(refresh_ids.data, out_tokens,
                                           static_cast<std::size_t>(refresh_count) * sizeof(TokenId),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP refresh ids copy");
                Tensor refresh_h = hid_t.slice(1, 0, refresh_count);
                execution::mtp_append_history(params, config, refresh_ids, refresh_h, *arena,
                                              execution, st, start_pos);
            }
            check_cuda(cudaMemcpyAsync(lh_ptr,
                                       static_cast<const std::uint8_t*>(hid_t.data) +
                                           static_cast<std::size_t>(h_col) * H * 2,
                                       static_cast<std::size_t>(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "the accepted hidden copy");
        }

        if (replay != nullptr) {
            // Single-launch multi-layer replay of the `accepted` verified tokens directly onto
            // all 32 live GDP conv + SSM states (replaces the entire 40-layer rollback!).
            nvtx::ScopedRange replay_range(nvtx::Name::DecodeEager, nvtx::Category::Decode, accepted);
            execution::commit_gdp_replay(*replay, static_cast<std::int32_t>(accepted), stream);
            st.position = start_pos + static_cast<std::int32_t>(accepted);
        }
        const std::uint32_t accepted_drafts = accepted - 1;
        lane.speculative_rounds += 1;
        lane.speculative_drafted += K;
        lane.speculative_accepted += accepted_drafts;
        lane.speculative_fallbacks += accepted < K + 1 ? 1U : 0U;
        for (std::uint32_t d = 0; d < accepted_drafts; ++d) {
            lane.speculative_accepted_at[d] += 1;
        }
        if (accepted == K + 1) {
            lane.speculative_full_rounds_by_length[K - 1] += 1;
        }
        lane.pos = st.position;
        lane.pending = out_tokens[accepted - 1];
        return accepted;
    }

    // The lane's output logits for the next sample: decode the last token, then sample.
    void prepare_logits(std::uint32_t lane_index) {
        run_decode_step(lane_index);
        sample_lane(lane_index);
    }

    void increment_counts(std::uint32_t lane_index, TokenId token) {
        if (token < 0 || token >= vocab) return;
        const auto& lane = lanes[lane_index];
        if (lane.options && lane.options->sampling.presence_penalty == 0.0F &&
            lane.options->sampling.frequency_penalty == 0.0F) {
            return;
        }
        std::int32_t c = 0;
        check_cuda(cudaMemcpyAsync(&c, counts + static_cast<std::size_t>(lane_index) * vocab + token, 4,
                                   cudaMemcpyDeviceToHost, stream),
                   "the count read");
        check_cuda(cudaStreamSynchronize(stream), "the count read wait");
        c += 1;
        check_cuda(cudaMemcpyAsync(counts + static_cast<std::size_t>(lane_index) * vocab + token, &c, 4,
                                   cudaMemcpyHostToDevice, stream),
                   "the count write");
    }

    // ---- the contract methods ----
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& ro) {
        if (!prompt) throw std::invalid_argument("nemochonk: an empty prepared prompt");
        std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
        const auto n = static_cast<std::uint32_t>(data->token_ids.size());
        if (n == 0 || n > max_context) {
            throw std::invalid_argument("nemochonk: the prompt is empty or exceeds max_context");
        }
        auto base = std::make_unique<BasePlanImpl>();
        base->tokens = std::move(data->token_ids);
        base->images = std::move(data->images);
        base->image_tags = build_image_tags(base->images);
        base->options = ro;
        base->summary.prompt_tokens = n;
        base->summary.requested_output_tokens = ro.requested_output_tokens;
        const std::uint32_t capacity_output = max_context - n + 1U;
        base->summary.effective_output_tokens = std::min(ro.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason =
            ro.requested_output_tokens <= capacity_output ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
        base->summary.publish_continuation = false;
        return RequestBasePlan(std::move(base));
    }

    std::vector<SourceCandidate> sources(const RequestBasePlan* base = nullptr,
                                         const ResumeState* resume = nullptr) {
        SourceCandidate root;
        root.reused_tokens = 0;
        root.reuse_path = PrefixReusePath::Root;
        if (!options.context_cache_enabled || (base == nullptr && resume == nullptr)) return {root};
        const ResumeStateImpl* rs = ContractAccess::resume(resume);
        const std::vector<TokenId>& req = rs != nullptr ? rs->tokens : base->impl_->tokens;
        const std::vector<ImageTag>& req_tags = rs != nullptr ? rs->image_tags : base->impl_->image_tags;
        const bool allow_exact = (rs != nullptr);
        std::uint32_t best_len = 0;
        bool best_endpoint     = false;
        for (const auto& s : prefix_cache) {
            const std::uint32_t slen = static_cast<std::uint32_t>(s.tokens.size());
            if (slen == 0 || slen <= best_len) continue;
            if (allow_exact ? (slen > req.size()) : (slen >= req.size())) continue;
            if (!options.fast_paths.free_cache_resume && (slen % kTapStep) != 0 && !s.is_endpoint) {
                continue;
            }
            if (tags_cut_mid_image(req_tags, slen)) continue;
            if (std::equal(s.tokens.begin(), s.tokens.end(), req.begin()) &&
                tags_match_prefix(s.image_tags, req_tags, slen)) {
                best_len      = slen;
                best_endpoint = s.is_endpoint;
            }
        }
        if (best_len > 0) {
            SourceCandidate hit;
            hit.reused_tokens       = best_len;
            hit.cached_block_tokens = (best_len / kPrefixBlockToks) * kPrefixBlockToks;
            hit.reuse_path = best_endpoint ? PrefixReusePath::HybridEndpoint
                                           : PrefixReusePath::HybridSnapshot;
            return {hit, root};
        }
        return {root};
    }

    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane_id,
                                     const SourceCandidate& source, ResumeState* resume = nullptr) {
        if (has_context_transaction()) {
            throw std::logic_error("nemochonk: a context transaction is already open");
        }
        if (lane_id.value >= lanes.size() || lanes[lane_id.value].bound) {
            throw std::logic_error("nemochonk: the binding's lane is not free");
        }
        const BasePlanImpl& b = *base.impl_;
        const ResumeStateImpl* rs = ContractAccess::resume(resume);
        Lane& lane = lanes[lane_id.value];
        free_lane_vision(lane);
        const std::uint64_t next_epoch = lane.epoch + 1;
        lane = Lane{};
        lane.bound = true;
        lane.epoch = next_epoch;
        lane.prompt = b.tokens;
        lane.history_tokens = rs != nullptr ? rs->tokens : b.tokens;
        lane.images = rs != nullptr ? rs->images : b.images;
        lane.image_tags = rs != nullptr ? rs->image_tags : b.image_tags;
        lane.options = b.options;
        lane.seed = b.options.sampling.seed;
        lane.reused_tokens = source.reused_tokens;
        lane.reuse_path    = source.reuse_path;
        bool restored = false;
        if (source.reused_tokens > 0 && !tags_cut_mid_image(lane.image_tags, source.reused_tokens)) {
            for (auto& s : prefix_cache) {
                if (s.tokens.size() == source.reused_tokens &&
                    s.tokens.size() <= lane.history_tokens.size() &&
                    std::equal(s.tokens.begin(), s.tokens.end(), lane.history_tokens.begin()) &&
                    tags_match_prefix(s.image_tags, lane.image_tags, source.reused_tokens)) {
                    restore_prefix_snapshot(lane_id.value, s);
                    restored = true;
                    break;
                }
            }
        }
        if (!restored) {
            lane.reused_tokens = 0;
            lane.reuse_path    = PrefixReusePath::Root;
            zero_gdp_state(lane_id.value);
        }
        check_cuda(cudaMemsetAsync(counts + static_cast<std::size_t>(lane_id.value) * vocab, 0,
                                   static_cast<std::size_t>(vocab) * 4, stream),
                   "the counts zero");
        if (rs != nullptr) {
            const std::uint32_t frontier      = resume->frontier();
            lane.generated                    = rs->generated;
            lane.last                         = rs->last;
            lane.prefill_ns                   = rs->prefill_ns;
            lane.decode_ns                    = rs->decode_ns;
            lane.speculative_rounds           = rs->speculative_rounds;
            lane.speculative_drafted          = rs->speculative_drafted;
            lane.speculative_accepted         = rs->speculative_accepted;
            lane.speculative_fallbacks        = rs->speculative_fallbacks;
            lane.ngram_rounds                 = rs->ngram_rounds;
            lane.ngram_drafted                = rs->ngram_drafted;
            lane.ngram_accepted               = rs->ngram_accepted;
            lane.speculative_accepted_at      = rs->speculative_accepted_at;
            lane.speculative_full_rounds_by_length = rs->speculative_full_rounds_by_length;
            lane.resume_was_decode_ready      = rs->was_decode_ready;
            lane.pos                          = static_cast<std::int32_t>(lane.reused_tokens);
            if (lane.reused_tokens < frontier) {
                lane.replaying         = true;
                lane.replay_cursor     = lane.reused_tokens;
                lane.replay_target     = frontier;
                lane.replay_have_carry = false;
                lane.decode_ready      = false;
            } else {
                lane.replaying     = false;
                lane.replay_cursor = frontier;
                lane.replay_target = frontier;
                lane.decode_ready  = rs->was_decode_ready;
                lane.prefill_cursor = std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(lane.prompt.size()));
                lane.processed      = lane.prefill_cursor;
                if (lane.saved_prefix_hidden != nullptr) {
                    if (last_hiddens != nullptr) {
                        check_cuda(cudaMemcpyAsync(
                                       last_hiddens + static_cast<std::size_t>(lane_id.value) * H * 2,
                                       lane.saved_prefix_hidden, static_cast<std::size_t>(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                                   "the resume last_hidden copy");
                    }
                    if (!rs->was_decode_ready && d_prefill_carry != nullptr) {
                        check_cuda(cudaMemcpyAsync(
                                       d_prefill_carry + static_cast<std::size_t>(lane_id.value) * H * 2,
                                       lane.saved_prefix_hidden, static_cast<std::size_t>(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                                   "the resume prefill carry copy");
                        lane.prefill_have_carry = true;
                    }
                }
            }
            if (rs->was_decode_ready) {
                for (std::uint32_t k = rs->prompt_len; k < lane.history_tokens.size(); ++k) {
                    increment_counts(lane_id.value, lane.history_tokens[k]);
                }
                if (ngram_draft_tokens > 0) {
                    lane.ngram = std::make_unique<models::qwen3_5::detail::NgramProposer>(
                        1U << 18, 1U << 17);
                    lane.ngram->ingest(lane.history_tokens);
                    lane.ngram_ingested = true;
                }
            }
        } else {
            lane.prefill_cursor = lane.reused_tokens;
            lane.prefill_have_carry = false;
            lane.decode_ready = false;
        }
        binding = true;
        binding_lane = lane_id.value;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

    ContextProgress poll_context() {
        ContextProgress p;
        if (pausing) {
            p.kind         = ContextOperationKind::Pause;
            pausing        = false;
            Lane& lane     = lanes[pausing_lane];
            const std::uint32_t frontier = lane.decode_ready
                                               ? static_cast<std::uint32_t>(std::max<std::int32_t>(0, lane.pos))
                                               : lane.prefill_cursor;
            auto rs = std::make_unique<ResumeStateImpl>();
            const std::uint32_t take_len =
                std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(lane.history_tokens.size()));
            rs->tokens.assign(lane.history_tokens.begin(), lane.history_tokens.begin() + take_len);
            rs->images     = lane.images;
            rs->image_tags = lane.image_tags;
            rs->prompt_len                    = static_cast<std::uint32_t>(lane.prompt.size());
            rs->generated                     = lane.generated;
            rs->last                          = lane.last;
            rs->was_decode_ready              = lane.decode_ready;
            rs->prefill_ns                    = lane.prefill_ns;
            rs->decode_ns                     = lane.decode_ns;
            rs->speculative_rounds            = lane.speculative_rounds;
            rs->speculative_drafted           = lane.speculative_drafted;
            rs->speculative_accepted          = lane.speculative_accepted;
            rs->speculative_fallbacks         = lane.speculative_fallbacks;
            rs->ngram_rounds                  = lane.ngram_rounds;
            rs->ngram_drafted                 = lane.ngram_drafted;
            rs->ngram_accepted                = lane.ngram_accepted;
            rs->speculative_accepted_at       = lane.speculative_accepted_at;
            rs->speculative_full_rounds_by_length = lane.speculative_full_rounds_by_length;
            const std::uint8_t* h_ptr =
                lane.decode_ready
                    ? (last_hiddens != nullptr ? last_hiddens + static_cast<std::size_t>(pausing_lane) * H * 2 : nullptr)
                    : (lane.prefill_have_carry && d_prefill_carry != nullptr
                           ? d_prefill_carry + static_cast<std::size_t>(pausing_lane) * H * 2
                           : nullptr);
            if (!rs->tokens.empty() && h_ptr != nullptr && rs->tokens.size() <= max_cached_tokens) {
                save_prefix_snapshot(pausing_lane, rs->tokens, h_ptr, false);
            }
            free_lane_vision(lane);
            lane.bound        = false;
            lane.decode_ready = false;
            lane.replaying    = false;
            p.advanced        = true;
            p.complete        = true;
            p.published       = true;
            p.paused.emplace(ContractAccess::make_resume(std::move(rs), take_len));
            return p;
        }
        p.kind = ContextOperationKind::Bind;
        if (!binding) {
            p.complete = true;
            return p;
        }
        binding     = false;
        p.advanced  = true;
        p.complete  = true;
        p.published = true;
        p.replaying = lanes[binding_lane].replaying;
        p.sequence  = handle_for(binding_lane);
        return p;
    }

    bool has_context_transaction() const noexcept { return binding || pausing; }
    bool context_blocks(SequenceHandle) const noexcept { return false; }

    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        for (const ExecutionUnit& u : units) {
            const std::uint32_t ln = ContractAccess::lane(u.sequence);
            if (ContractAccess::owner(u.sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
                lanes[ln].epoch != ContractAccess::epoch(u.sequence)) {
                runtime::ResourceReservation out;
                out.reserved = false;
                out.shortage = runtime::ContextResourceUsage{};
                return out;
            }
        }
        runtime::ResourceReservation out;
        out.reserved = true;
        return out;
    }

    void free_lane_vision(Lane& lane) noexcept {
        if (lane.vision_emb_buf != nullptr) {
            cudaFree(lane.vision_emb_buf);
            lane.vision_emb_buf = nullptr;
            lane.vision_emb_cap = 0;
        }
        lane.vision_emb_offsets.clear();
        lane.vision_encoded = false;
    }

    void ensure_lane_vision_encoded(Lane& lane, std::uint32_t from_pos) {
        if (lane.images.empty() || lane.vision_encoded) { return; }
        lane.vision_emb_offsets.assign(lane.images.size(), UINT32_MAX);
        std::uint64_t total_nm = 0;
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            const auto& img = lane.images[i];
            if (img.first_token + img.token_count <= from_pos) { continue; }
            lane.vision_emb_offsets[i] = static_cast<std::uint32_t>(total_nm);
            total_nm += static_cast<std::uint64_t>(img.merged_tokens());
        }
        if (total_nm == 0) {
            lane.vision_encoded = true;
            return;
        }
        const std::size_t need = static_cast<std::size_t>(total_nm) * static_cast<std::size_t>(H) * 2U;
        if (need > lane.vision_emb_cap) {
            if (lane.vision_emb_buf != nullptr) {
                cudaFree(lane.vision_emb_buf);
                lane.vision_emb_buf = nullptr;
                lane.vision_emb_cap = 0;
            }
            check_cuda(cudaMalloc(&lane.vision_emb_buf, need), "the vision embeddings alloc");
            lane.vision_emb_cap = need;
        }
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            const std::uint32_t off = lane.vision_emb_offsets[i];
            if (off == UINT32_MAX) { continue; }
            const auto& img = lane.images[i];
            const std::int32_t nm = img.merged_tokens();
            Tensor img_out(lane.vision_emb_buf + static_cast<std::size_t>(off) * H * 2U,
                           DType::BF16, {H, nm});
            execution::VisionImageInput input{
                .patch_height = img.patch_height,
                .patch_width  = img.patch_width,
                .patches      = *img.patches,
            };
            execution::encode_vision_image(params, config, input, img_out, *arena, stream);
        }
        lane.vision_encoded = true;
    }

    std::optional<execution::VisionOverlay>
    build_chunk_vision_overlay(const Lane& lane, std::uint32_t begin, std::uint32_t count,
                               WorkspaceArena& a) {
        if (lane.images.empty() || lane.vision_emb_buf == nullptr || count == 0) {
            return std::nullopt;
        }
        const std::uint32_t end = begin + count;
        std::vector<std::int32_t> h_idx;
        std::vector<std::uint32_t> h_src;
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            const auto& img         = lane.images[i];
            const std::uint32_t off = i < lane.vision_emb_offsets.size() ? lane.vision_emb_offsets[i] : UINT32_MAX;
            if (off == UINT32_MAX) { continue; }
            if (img.first_token + img.token_count <= begin || img.first_token >= end) { continue; }
            const std::int32_t hm = img.merged_height();
            const std::int32_t wm = img.merged_width();
            for (std::int32_t r = 0; r < hm; ++r) {
                const std::uint32_t row_tok0 = img.first_token + static_cast<std::uint32_t>(r * (wm + 1));
                const std::uint32_t row_emb0 = off + static_cast<std::uint32_t>(r * wm);
                for (std::int32_t c = 0; c < wm; ++c) {
                    const std::uint32_t tok_pos = row_tok0 + static_cast<std::uint32_t>(c);
                    if (tok_pos >= begin && tok_pos < end) {
                        h_idx.push_back(static_cast<std::int32_t>(tok_pos - begin));
                        h_src.push_back(row_emb0 + static_cast<std::uint32_t>(c));
                    }
                }
            }
        }
        if (h_idx.empty()) { return std::nullopt; }
        const std::int32_t v = static_cast<std::int32_t>(h_idx.size());
        Tensor d_idx         = a.alloc(DType::I32, {v});
        check_cuda(cudaMemcpyAsync(d_idx.data, h_idx.data(), static_cast<std::size_t>(v) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "the vision overlay indices copy");
        bool contiguous = true;
        for (std::int32_t j = 1; j < v; ++j) {
            if (h_src[j] != h_src[j - 1] + 1U) {
                contiguous = false;
                break;
            }
        }
        Tensor emb;
        if (contiguous) {
            emb = Tensor(lane.vision_emb_buf + static_cast<std::size_t>(h_src[0]) * H * 2U,
                         DType::BF16, {H, v});
        } else {
            emb = a.alloc(DType::BF16, {H, v});
            std::int32_t j = 0;
            while (j < v) {
                std::int32_t run = 1;
                while (j + run < v && h_src[j + run] == h_src[j + run - 1] + 1U) { ++run; }
                check_cuda(cudaMemcpyAsync(
                               static_cast<std::uint8_t*>(emb.data) + static_cast<std::size_t>(j) * H * 2U,
                               lane.vision_emb_buf + static_cast<std::size_t>(h_src[j]) * H * 2U,
                               static_cast<std::size_t>(run) * H * 2U, cudaMemcpyDeviceToDevice, stream),
                           "the vision overlay gather copy");
                j += run;
            }
        }
        return execution::VisionOverlay{.embeddings = emb, .indices = d_idx};
    }

    bool other_lane_decoding(std::uint32_t self_idx) const noexcept {
        for (std::uint32_t i = 0; i < lanes.size(); ++i) {
            if (i != self_idx && lanes[i].bound && lanes[i].decode_ready && !lanes[i].terminal) {
                return true;
            }
        }
        return false;
    }

    PrefillProgress advance_prefill(SequenceHandle sequence,
                                    runtime::TokenMaskProvider* masks = nullptr) {
        PrefillProgress progress;
        Lane& lane = lane_for(sequence);
        const auto prefill_start = std::chrono::steady_clock::now();
        const auto n = static_cast<std::uint32_t>(lane.prompt.size());
        const std::uint32_t reused = lane.reused_tokens;
        progress.summary.prompt_tokens = n;
        progress.summary.reused_prompt_tokens = reused;
        progress.summary.prefix_reuse_path = lane.reuse_path;
        if (lane.prefill_cursor >= n) {
            throw std::logic_error("nemochonk prefill: the prompt was already prefilled");
        }
        if (n == 0 || n > max_context) {
            throw std::invalid_argument("nemochonk prefill: the prompt is empty or exceeds max_context");
        }
        const std::uint32_t idx = lane_index_of(lane);
        // IdleWidePrefill: run full prefill_chunk (4096) when idle or on short prompts (<= chunk)
        // so concurrent short batches enter batched decode immediately at peak prefill speed;
        // on long prompts (> prefill_chunk) while another lane is decode-ready, step in 2048-token
        // chunks (~370 ms) so --decode-share interleaves decode rounds without multi-second stalls.
        const std::uint32_t begin     = lane.prefill_cursor;
        const std::uint32_t remaining = n - begin;
        const std::uint32_t step_chunk =
            (options.fast_paths.idle_wide_prefill && other_lane_decoding(idx) &&
             remaining > prefill_chunk)
                ? std::min<std::uint32_t>(prefill_chunk, 2048U)
                : prefill_chunk;
        const std::uint32_t count = std::min(step_chunk, remaining);
        const bool is_final       = (begin + count >= n);
        ensure_lane_vision_encoded(lane, begin);
        {
            auto scope = arena->scope();
            Tensor ids_part = arena->alloc(DType::I32, {static_cast<std::int32_t>(count)});
            Tensor hidden_part = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(count)});
            Tensor carry_h(d_prefill_carry + static_cast<std::size_t>(idx) * H * 2, DType::BF16,
                           {H, 1});
            if (begin == reused && reused > 0 && lane.saved_prefix_hidden != nullptr &&
                mtp_draft_tokens > 0 && params.mtp.has_value()) {
                check_cuda(cudaMemcpyAsync(carry_h.data, lane.saved_prefix_hidden,
                                           static_cast<std::size_t>(H) * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the prefix carry hidden copy");
                lane.prefill_have_carry = true;
            }
            auto& st = state_for(idx);
            check_cuda(cudaMemcpyAsync(ids_part.data, lane.prompt.data() + begin,
                                       static_cast<std::size_t>(count) * sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream),
                       "the prompt ids chunk copy");
            const auto vision_ov = build_chunk_vision_overlay(lane, begin, count, *arena);
            execution::prefill_forward(params, config, ids_part, hidden_part, nullptr, *arena,
                                       execution, &st, &moe_side, options.fast_paths,
                                       vision_ov ? &(*vision_ov) : nullptr);
            if (mtp_draft_tokens > 0 && params.mtp.has_value()) {
                if (lane.prefill_have_carry) {
                    Tensor first_id = ids_part.slice(0, 0, 1);
                    const auto first_ov = build_chunk_vision_overlay(lane, begin, 1, *arena);
                    execution::mtp_append_history(params, config, first_id, carry_h, *arena,
                                                  execution, st,
                                                  static_cast<std::int32_t>(begin - 1),
                                                  options.fast_paths,
                                                  first_ov ? &(*first_ov) : nullptr);
                }
                if (count > 1) {
                    Tensor next_ids = ids_part.slice(0, 1, static_cast<std::int32_t>(count - 1));
                    Tensor prev_h = hidden_part.slice(1, 0, static_cast<std::int32_t>(count - 1));
                    const auto next_ov = build_chunk_vision_overlay(lane, begin + 1, count - 1, *arena);
                    execution::mtp_append_history(params, config, next_ids, prev_h, *arena,
                                                  execution, st,
                                                  static_cast<std::int32_t>(begin),
                                                  options.fast_paths,
                                                  next_ov ? &(*next_ov) : nullptr);
                }
                if (!is_final) {
                    check_cuda(cudaMemcpyAsync(carry_h.data,
                                               static_cast<const std::uint8_t*>(hidden_part.data) +
                                                   static_cast<std::size_t>(count - 1) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the MTP carry hidden copy");
                    lane.prefill_have_carry = true;
                }
            }
            const std::uint32_t next_pos = begin + count;
            lane.prefill_cursor = next_pos;
            lane.processed += count;
            lane.pos = st.position;
            progress.processed_prompt_tokens = count;
            const std::uint8_t* last_col = static_cast<const std::uint8_t*>(hidden_part.data) +
                                           static_cast<std::size_t>(count - 1) * H * 2;
            // Save prefix tap snapshot at prompt end (<= max_cached_tokens) or tap boundary.
            if (next_pos <= max_cached_tokens &&
                (is_final || (next_pos % kTapStep) == 0)) {
                std::vector<TokenId> prefix_toks(lane.prompt.begin(),
                                                 lane.prompt.begin() + next_pos);
                save_prefix_snapshot(idx, prefix_toks, last_col, false);
            }
            if (!is_final) {
                progress.complete = false;
                lane.prefill_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - prefill_start)
                        .count());
                return progress;
            }
            free_lane_vision(lane);
            st.mtp_position = st.position > 0 ? st.position - 1 : 0;
            if (last_hiddens != nullptr) {
                check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                           last_col, static_cast<std::size_t>(H) * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the prefill last_hidden copy");
            }
            runtime::PendingRowFailure prefill_failure = runtime::PendingRowFailure::None;
            const bool row_masked =
                masks != nullptr && (masks->constrained(0) || masks->reasoning_ban(0).active());
            if (!row_masked && is_lane_greedy_screened(lane)) {
                Tensor x(const_cast<std::uint8_t*>(last_col), DType::BF16, {H, 1});
                Tensor out_tok(d_batch_argmax, DType::I32, {1});
                ops::screened_head_argmax_fp8(x, params.output_head.weight, *params.output_head_screen,
                                              vocab, ops::ScreenedHeadPolicy{}, out_tok, *arena,
                                              stream);
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    lane.ngram = std::make_unique<models::qwen3_5::detail::NgramProposer>(
                        1U << 18, 1U << 17);
                    lane.ngram->ingest(lane.prompt);
                    lane.ngram_ingested = true;
                }
                TokenId value = 0;
                check_cuda(cudaMemcpyAsync(&value, d_batch_argmax, sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the prefill screened argmax copy");
                check_cuda(cudaStreamSynchronize(stream), "the prefill screened argmax wait");
                lane.pending = value;
            } else {
                project_head(last_col, idx);
                // Overlap CPU grammar mask compilation/generation with GPU prefill + head projection.
                bool dead = false;
                const ops::SamplingMask mask = fill_row_mask(masks, 0, idx, dead);
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    lane.ngram = std::make_unique<models::qwen3_5::detail::NgramProposer>(
                        1U << 18, 1U << 17);
                    lane.ngram->ingest(lane.prompt);
                    lane.ngram_ingested = true;
                }
                prefill_failure = sample_lane(idx, masks, 0, &mask, dead);
            }
            lane.decode_ready = true;
            progress.complete = true;
            progress.pending.emplace(make_pending(sequence, lane, prefill_failure));
        }
        lane.prefill_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - prefill_start).count());
        return progress;
    }

    PendingBatch make_pending(SequenceHandle sequence, Lane& lane,
                              runtime::PendingRowFailure failure = runtime::PendingRowFailure::None) {
        batch_tokens[0] = lane.pending;
        batch_counts[0] = 1;
        batch_rows[0] = sequence;
        batch_failures[0] = failure;
        lane.round_start = lane.pos - 1;
        lane.round_count = 1;
        batch_stride = 1;
        batch_row_count = 1;
        pending_transaction = next_transaction++;
        lane.transaction = pending_transaction;
        PendingBatch batch;
        ContractAccess::set_pending(batch, this, pending_transaction,
                                    std::span<const SequenceHandle>(batch_rows.data(), 1),
                                    std::span<const TokenId>(batch_tokens.data(), 1),
                                    std::span<const std::int32_t>(batch_counts.data(), 1), 1,
                                    runtime::ExecutionTiming{},
                                    std::span<const runtime::PendingRowFailure>(batch_failures.data(), 1));
        return batch;
    }

    // Batched multi-lane MTP round for rows in [1, 8] (`B * (K + 1) <= 16`):
    // Supports greedy-unpenalized (fast screened argmax), sampled/penalized/mixed rows, AND
    // xgrammar-constrained / reasoning-banned rows via lossless speculative rejection sampling
    // (`SampledMtpDrafts` + `BlockVerification`), live EMA draft-length adaptation (`AdaptiveMtp`),
    // and high-c batched MTP (`MtpRows`, c=5..8 at K=1).
    bool run_mtp_batch(std::span<const SequenceHandle> sequences,
                       runtime::TokenMaskProvider* masks = nullptr) {
        const std::size_t rows = sequences.size();
        if (rows == 0 || rows > kMaximumConcurrency || mtp_draft_tokens == 0 ||
            !params.mtp.has_value()) {
            return false;
        }
        if (rows > 1 && !options.fast_paths.batched_decode) { return false; }
        if (rows > 4 && !options.fast_paths.mtp_rows) { return false; }

        std::array<std::uint32_t, kMaximumConcurrency> lane_ids{};
        std::array<execution::SequenceState*, kMaximumConcurrency> st_ptrs{};
        std::array<execution::GdpReplayRecord*, kMaximumConcurrency> rep_ptrs{};
        std::array<std::int32_t, kMaximumConcurrency> start_pos{};

        // Total verify width budget: B * (K + 1) <= 16.
        // Measured GB10 512-expert MoE optima: B=1 -> K<=3 (or explicit K<=7), B=2 -> K<=2,
        // B=3..4 -> K<=1 (K=2 regressed -14% due to unique-expert bandwidth scaling),
        // B=5..8 -> K<=1 opt-in via --fast-path mtp-rows.
        const std::uint32_t max_k_budget =
            static_cast<std::uint32_t>(std::max<std::size_t>(1, 16 / rows) - 1);
        std::uint32_t K_cap = std::min<std::uint32_t>(mtp_draft_tokens, max_k_budget);
        if (rows == 1) {
            if (options.mtp_draft_tokens_auto) { K_cap = std::min<std::uint32_t>(K_cap, 3U); }
        } else if (rows == 2) {
            K_cap = std::min<std::uint32_t>(K_cap, 2U);
        } else {
            K_cap = std::min<std::uint32_t>(K_cap, 1U);
        }

        bool all_greedy_unpenalized = true;
        bool any_constrained        = false;
        std::uint32_t K             = K_cap;
        std::uint32_t min_rounds    = UINT32_MAX;
        for (std::size_t b = 0; b < rows; ++b) {
            Lane& lane = lane_for(sequences[b]);
            if (!lane.options) { return false; }
            const bool row_constrained = masks != nullptr && masks->constrained(b);
            const bool row_banned      = masks != nullptr && masks->reasoning_ban(b).active();
            any_constrained            = any_constrained || row_constrained;
            const bool greedy_plain =
                !row_constrained && !row_banned &&
                lane.options->sampling.temperature == 0.0F &&
                lane.options->sampling.presence_penalty == 0.0F &&
                lane.options->sampling.frequency_penalty == 0.0F;
            if (!greedy_plain) {
                if (!options.fast_paths.sampled_mtp_drafts) { return false; }
                all_greedy_unpenalized = false;
            }
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[b]));
            if (idx >= gdp_replay_records.size() || gdp_replay_records[idx].gdp_layers <= 0) {
                return false;
            }
            lane_ids[b]  = idx;
            st_ptrs[b]   = &state_for(idx);
            rep_ptrs[b]  = &gdp_replay_records[idx];
            start_pos[b] = st_ptrs[b]->position;
            min_rounds   = std::min(min_rounds, lane.mtp_accept.rounds);
            const std::uint32_t max_fit =
                (start_pos[b] + 1 < static_cast<std::int32_t>(max_context))
                    ? static_cast<std::uint32_t>(max_context - start_pos[b] - 1)
                    : 0U;
            const std::uint32_t output_left =
                lane.options->requested_output_tokens > lane.generated
                    ? lane.options->requested_output_tokens - lane.generated
                    : 0U;
            const std::uint32_t budget_fit = output_left > 0 ? output_left - 1 : 0U;
            K = std::min({K, max_fit, budget_fit});
        }

        if (options.mtp_draft_tokens_auto && options.fast_paths.adaptive_mtp && K > 0 &&
            min_rounds >= 8U) {
            // Measured GB10 marginal draft cost c_draft per extra draft step (normalized to K=0):
            // B=1: 17.2 ms -> 22.6 ms at K=3 (c=0.105); B=2: c=0.20; B=3..4: c=0.35; B=5..8: c=0.58.
            const double c_draft =
                (rows == 1) ? 0.105 : ((rows == 2) ? 0.20 : ((rows <= 4) ? 0.35 : 0.58));
            auto rate_for = [&](std::uint32_t cand_k) -> double {
                double exp_toks = 0.0;
                for (std::size_t b = 0; b < rows; ++b) {
                    exp_toks += lanes[lane_ids[b]].mtp_accept.expected_tokens(cand_k);
                }
                return (exp_toks / static_cast<double>(rows)) /
                       (1.0 + c_draft * static_cast<double>(cand_k));
            };
            std::uint32_t cur_k = lanes[lane_ids[0]].mtp_accept.current_k;
            if (cur_k == 0 || cur_k > K) cur_k = K;
            double best_rate     = rate_for(cur_k);
            std::uint32_t best_k = cur_k;
            const double margin  = 1.05; // hysteresis to avoid spurious CUDA Graph recaps
            for (std::uint32_t cand = 0; cand <= K; ++cand) {
                if (cand == cur_k) continue;
                const double r = rate_for(cand);
                if (r > best_rate * margin) {
                    best_rate = r;
                    best_k    = cand;
                }
            }
            if (rows == 1) { lanes[lane_ids[0]].mtp_accept.current_k = best_k; }
            K = best_k;
        }
        if (K == 0) return false;

        const std::int32_t B     = static_cast<std::int32_t>(rows);
        const std::int32_t T_per = static_cast<std::int32_t>(K + 1);
        const std::int32_t T_tot = B * T_per;
        nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp, K);

        // Stage initial tokens (row 0 of d_draft_grid) and initial hidden states (d_mtp_h_a).
        std::array<TokenId, kMaximumConcurrency> h_init{};
        for (std::int32_t b = 0; b < B; ++b) {
            h_init[b]                = lanes[lane_ids[b]].last;
            st_ptrs[b]->mtp_position = start_pos[b] > 0 ? start_pos[b] - 1 : 0;
            check_cuda(cudaMemcpyAsync(d_mtp_h_a + static_cast<std::size_t>(b) * H * 2,
                                       last_hiddens + static_cast<std::size_t>(lane_ids[b]) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the MTP initial hidden gather");
        }
        check_cuda(cudaMemcpyAsync(d_draft_grid, h_init.data(),
                                   static_cast<std::size_t>(B) * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream),
                   "the MTP initial tokens upload");

        const bool use_screened =
            options.fast_paths.screened_lm_head && params.output_head_screen.has_value();

        if (!all_greedy_unpenalized) {
            std::array<ops::SamplingConfig, kMaximumConcurrency> batch_cfgs{};
            for (std::int32_t b = 0; b < B; ++b) {
                const std::uint32_t idx  = lane_ids[b];
                const auto& ro           = *lanes[idx].options;
                ops::SamplingConfig cfg{};
                cfg.temperature          = ro.sampling.temperature;
                cfg.top_k                = ro.sampling.top_k;
                cfg.top_p                = ro.sampling.top_p;
                cfg.min_p                = ro.sampling.min_p;
                cfg.presence_penalty     = ro.sampling.presence_penalty;
                cfg.frequency_penalty    = ro.sampling.frequency_penalty;
                cfg.seed                 = ro.sampling.seed;
                cfg.token_counts         = counts + static_cast<std::size_t>(idx) * vocab;
                cfg.nonfinite            = nullptr;
                if (masks != nullptr) {
                    const std::size_t mrow          = static_cast<std::size_t>(b);
                    const runtime::ReasoningBan ban = masks->reasoning_ban(mrow);
                    cfg.reasoning_close             = ban.close;
                    cfg.reasoning_ends[0]           = ban.ends[0];
                    cfg.reasoning_ends[1]           = ban.ends[1];
                    cfg.reasoning_withheld          = ban.withheld;
                    if (masks->constrained(mrow)) {
                        const std::size_t slot_base = mrow * static_cast<std::size_t>(T_per);
                        cfg.mask = ops::SamplingMask{d_masks + slot_base * mask_words,
                                                     static_cast<std::int32_t>(mask_words)};
                    }
                }
                h_configs[idx]           = cfg;
                batch_cfgs[b]            = cfg;
            }
            check_cuda(cudaMemcpyAsync(d_batch_configs, batch_cfgs.data(),
                                       static_cast<std::size_t>(B) * sizeof(ops::SamplingConfig),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP batch sampling configs upload");
        }

        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates; // 16
        for (std::uint32_t d = 0; d < K; ++d) {
            nvtx::ScopedRange draft_range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Mtp, d);
            std::uint8_t* in_h  = (d & 1U) == 0U ? d_mtp_h_a : d_mtp_h_b;
            std::uint8_t* out_h = (d & 1U) == 0U ? d_mtp_h_b : d_mtp_h_a;
            Tensor tok_in(d_draft_grid + static_cast<std::size_t>(d) * B, DType::I32, {B});
            Tensor tok_out(d_draft_grid + static_cast<std::size_t>(d + 1) * B, DType::I32, {B});
            Tensor prev_t(in_h, DType::BF16, {H, B});
            Tensor next_t(out_h, DType::BF16, {H, B});
            if (all_greedy_unpenalized) {
                if (use_screened) {
                    execution::MtpStepGraph* mg =
                        options.use_cuda_graph
                            ? select_mtp_graph(B, tok_in.data, in_h, out_h, nullptr, tok_out.data,
                                               st_ptrs)
                            : nullptr;
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, nullptr,
                                              &tok_out, *arena, execution, st_ptrs.data(),
                                              &moe_side, mg, options.fast_paths);
                } else {
                    Tensor lg_b(logits, logit_dtype(), {vocab, B});
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, &lg_b,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              nullptr, options.fast_paths);
                    ops::argmax(lg_b, tok_out, vocab, stream);
                }
            } else {
                Tensor top_rows_t(d_top_rows, DType::I32, {C, B});
                Tensor top_lps_t(d_top_lps, DType::FP32, {C, B});
                if (use_screened) {
                    execution::MtpStepGraph* mg =
                        options.use_cuda_graph
                            ? select_mtp_graph(B, tok_in.data, in_h, out_h, nullptr, nullptr,
                                               st_ptrs, top_rows_t.data, top_lps_t.data)
                            : nullptr;
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, nullptr,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              mg, options.fast_paths, &top_rows_t, &top_lps_t);
                } else {
                    Tensor lg_b(logits, logit_dtype(), {vocab, B});
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, &lg_b,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              nullptr, options.fast_paths);
                    ops::top_logprobs(lg_b, vocab, top_rows_t, top_lps_t, stream);
                }
                std::array<std::int32_t, kMaximumConcurrency> h_pos{};
                for (std::int32_t b = 0; b < B; ++b) {
                    h_pos[b] = start_pos[b] + 1 + static_cast<std::int32_t>(d);
                }
                check_cuda(cudaMemcpyAsync(d_draft_pos, h_pos.data(),
                                           static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP draft positions upload");
                Tensor pos_t(d_draft_pos, DType::I32, {B});
                Tensor cand_d(d_cand_step + static_cast<std::size_t>(d) * B * C, DType::I32, {C, B});
                Tensor q_d(d_q_step + static_cast<std::size_t>(d) * B * C, DType::FP32, {C, B});
                Tensor conf_d(d_conf_step, DType::FP32, {B});
                Tensor prior_d;
                if (d > 0) {
                    prior_d = Tensor(d_draft_grid + B, DType::I32, {B, static_cast<std::int32_t>(d)});
                }
                ops::speculative_sample_sparse_drafts(
                    top_rows_t, top_lps_t, nullptr,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), pos_t, d,
                    tok_out, cand_d, q_d, conf_d, stream, prior_d);
            }
        }

        // Transpose [B, K+1] d_draft_grid -> lane-major [K+1, B] d_batch_ids with zero sync.
        if (B == 1) {
            check_cuda(cudaMemcpyAsync(d_batch_ids, d_draft_grid,
                                       static_cast<std::size_t>(T_per) * sizeof(TokenId),
                                       cudaMemcpyDeviceToDevice, stream),
                       "the MTP B=1 verify ids copy");
        } else {
            for (std::int32_t b = 0; b < B; ++b) {
                check_cuda(cudaMemcpy2DAsync(d_batch_ids + static_cast<std::size_t>(b) * T_per,
                                             sizeof(TokenId), d_draft_grid + b,
                                             static_cast<std::size_t>(B) * sizeof(TokenId),
                                             sizeof(TokenId), static_cast<std::size_t>(T_per),
                                             cudaMemcpyDeviceToDevice, stream),
                           "the MTP verify ids transpose");
            }
        }

        std::uint32_t base_mask = 0U;
        for (std::int32_t b = 0; b < B; ++b) {
            base_mask |= (1U << static_cast<std::uint32_t>(b * T_per));
        }

        Tensor ids_t(d_batch_ids, DType::I32, {T_tot});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_tot});
        batch_stride = static_cast<std::uint32_t>(T_per);

        std::array<std::uint32_t, kMaximumConcurrency> accepted_per_lane{};
        std::array<TokenId, 16> h_licensed{};

        if (all_greedy_unpenalized) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {T_tot});
            {
                nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp, T_tot);
                if (use_screened) {
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, true, base_mask, ids_t.data,
                                                 hid_t.data, nullptr, argmax_t.data, st_ptrs,
                                                 rep_ptrs)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, nullptr,
                                                   &argmax_t, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), /*allow_draft_prune=*/true,
                                                   base_mask, &moe_side, bg, options.fast_paths);
                } else {
                    Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_tot});
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, true, base_mask, ids_t.data,
                                                 hid_t.data, lg_t.data, nullptr, st_ptrs, rep_ptrs)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                                   nullptr, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), /*allow_draft_prune=*/true,
                                                   base_mask, &moe_side, bg, options.fast_paths);
                    ops::argmax(lg_t, argmax_t, vocab, stream);
                }
            }
            std::array<TokenId, 16> h_inputs{};
            std::array<TokenId, 16> h_targets{};
            check_cuda(cudaMemcpyAsync(h_inputs.data(), d_batch_ids,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP verify inputs D2H");
            check_cuda(cudaMemcpyAsync(h_targets.data(), d_batch_argmax,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP verify targets D2H");
            check_cuda(cudaStreamSynchronize(stream), "the MTP verify sync");
            for (std::int32_t b = 0; b < B; ++b) {
                const std::int32_t base = b * T_per;
                std::uint32_t accepted  = 1U;
                for (std::uint32_t d = 0; d < K; ++d) {
                    if (h_targets[base + d] == h_inputs[base + 1 + d]) {
                        accepted += 1U;
                    } else {
                        break;
                    }
                }
                accepted_per_lane[b] = accepted;
                for (std::uint32_t j = 0; j < accepted; ++j) {
                    h_licensed[base + j] = h_targets[base + j];
                }
            }
        } else {
            // Read drafted token ids before target verify when any row needs grammar masks, so
            // XGrammar CPU mask generation overlaps completely with the 40-layer GPU verify forward.
            std::array<TokenId, 16> h_verify_ids{};
            std::array<std::uint64_t, kMaximumConcurrency> dead_bits{};
            if (any_constrained) {
                check_cuda(cudaMemcpyAsync(h_verify_ids.data(), d_batch_ids,
                                           static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP constrained draft ids D2H");
                check_cuda(cudaStreamSynchronize(stream), "the MTP constrained draft ids sync");
            }
            Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_tot});
            {
                nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp, T_tot);
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, T_per, true, true, base_mask, ids_t.data,
                                             hid_t.data, lg_t.data, nullptr, st_ptrs, rep_ptrs)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/true,
                                               base_mask, &moe_side, bg, options.fast_paths);
            }
            if (any_constrained) {
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::size_t mrow = static_cast<std::size_t>(b);
                    if (!masks->constrained(mrow)) { continue; }
                    const std::size_t slot_base = mrow * static_cast<std::size_t>(T_per);
                    const std::size_t words_n   = static_cast<std::size_t>(T_per) * mask_words;
                    std::uint32_t* h_slot       = h_masks + slot_base * mask_words;
                    std::uint32_t* d_slot       = d_masks + slot_base * mask_words;
                    const std::span<const TokenId> drafts_b(
                        h_verify_ids.data() + static_cast<std::size_t>(b) * T_per + 1U, K);
                    dead_bits[b] =
                        masks->fill(mrow, drafts_b, std::span<std::uint32_t>(h_slot, words_n));
                    const std::size_t bytes = words_n * sizeof(std::uint32_t);
                    check_cuda(cudaMemcpyAsync(d_slot, h_slot, bytes, cudaMemcpyHostToDevice, stream),
                               "the MTP grammar masks upload");
                    masks->uploaded(mrow, bytes);
                }
            }
            // Prepare [K, B] drafts and [16, K, B] candidate_ids / proposal_q for sparse accept.
            Tensor drafts_kb(d_drafts_kb, DType::I32, {static_cast<std::int32_t>(K), B});
            Tensor cand_kb;
            Tensor q_kb;
            if (B == 1) {
                check_cuda(cudaMemcpyAsync(d_drafts_kb, d_batch_ids + 1,
                                           static_cast<std::size_t>(K) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream),
                           "the MTP B=1 drafts copy");
                cand_kb = Tensor(d_cand_step, DType::I32, {C, static_cast<std::int32_t>(K), 1});
                q_kb    = Tensor(d_q_step, DType::FP32, {C, static_cast<std::int32_t>(K), 1});
            } else {
                check_cuda(cudaMemcpy2DAsync(d_drafts_kb, static_cast<std::size_t>(K) * 4,
                                             d_batch_ids + 1, static_cast<std::size_t>(T_per) * 4,
                                             static_cast<std::size_t>(K) * 4,
                                             static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                             stream),
                           "the MTP drafts_kb copy");
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::size_t dst_off = static_cast<std::size_t>(b) * K * C;
                    const std::size_t src_off = static_cast<std::size_t>(b) * C;
                    check_cuda(cudaMemcpy2DAsync(d_cand_kb + dst_off, 4ULL * C,
                                                 d_cand_step + src_off, 4ULL * C * B, 4ULL * C,
                                                 static_cast<std::size_t>(K),
                                                 cudaMemcpyDeviceToDevice, stream),
                               "the MTP cand transpose");
                    check_cuda(cudaMemcpy2DAsync(d_q_kb + dst_off, 4ULL * C, d_q_step + src_off,
                                                 4ULL * C * B, 4ULL * C,
                                                 static_cast<std::size_t>(K),
                                                 cudaMemcpyDeviceToDevice, stream),
                               "the MTP q transpose");
                }
                cand_kb = Tensor(d_cand_kb, DType::I32, {C, static_cast<std::int32_t>(K), B});
                q_kb    = Tensor(d_q_kb, DType::FP32, {C, static_cast<std::int32_t>(K), B});
            }
            std::array<std::int32_t, kMaximumConcurrency> h_extents{}, h_lengths{}, h_anchors{};
            for (std::int32_t b = 0; b < B; ++b) {
                h_extents[b] = static_cast<std::int32_t>(K);
                h_lengths[b] = start_pos[b] + 1;
                h_anchors[b] = h_init[b];
            }
            check_cuda(cudaMemcpyAsync(d_spec_extents, h_extents.data(),
                                       static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice,
                                       stream),
                       "the MTP extents upload");
            check_cuda(cudaMemcpyAsync(d_spec_lengths, h_lengths.data(),
                                       static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice,
                                       stream),
                       "the MTP lengths upload");
            check_cuda(cudaMemcpyAsync(d_spec_anchors, h_anchors.data(),
                                       static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice,
                                       stream),
                       "the MTP anchors upload");
            Tensor target_dummy(d_target_dummy, DType::I32, {T_per, B});
            // Greedy rows without penalties or a mask take their tokens from target_tokens, not
            // from the logits (speculative_accept_sparse_drafts' contract), so a mixed batch needs
            // the argmax.
            const bool any_greedy_row =
                std::any_of(lane_ids.begin(), lane_ids.begin() + B, [&](std::uint32_t lane_id) {
                    return !(lanes[lane_id].options->sampling.temperature > 0.0F);
                });
            if (any_greedy_row) {
                Tensor targets(d_target_dummy, DType::I32, {T_tot});
                ops::argmax(lg_t, targets, vocab, stream);
            }
            Tensor extents_t(d_spec_extents, DType::I32, {B});
            Tensor lengths_t(d_spec_lengths, DType::I32, {B});
            Tensor anchors_t(d_spec_anchors, DType::I32, {B});
            Tensor licensed_t(d_spec_licensed, DType::I32, {T_per, B});
            Tensor counts_t(d_spec_counts, DType::I32, {B});
            Tensor accepted_t(d_spec_accepted, DType::I32, {B});
            ops::speculative_accept_sparse_drafts(
                target_dummy, lg_t.view({vocab, T_per, B}), drafts_kb, cand_kb, q_kb, extents_t,
                lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs),
                ops::SpeculativeAcceptExecutionEnvelope{
                    .all_rows_greedy_without_penalties = false,
                    .block_verification                = options.fast_paths.block_verification},
                *arena, stream);
            std::array<std::int32_t, kMaximumConcurrency> h_counts{};
            check_cuda(cudaMemcpyAsync(h_licensed.data(), d_spec_licensed,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP sparse licensed D2H");
            check_cuda(cudaMemcpyAsync(h_counts.data(), d_spec_counts,
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP sparse counts D2H");
            check_cuda(cudaStreamSynchronize(stream), "the MTP sparse accept sync");
            for (std::int32_t b = 0; b < B; ++b) {
                accepted_per_lane[b] = static_cast<std::uint32_t>(
                    std::clamp<std::int32_t>(h_counts[b], 1, T_per));
                const std::uint64_t reached =
                    accepted_per_lane[b] >= 64U ? ~0ULL : ((1ULL << accepted_per_lane[b]) - 1ULL);
                if ((dead_bits[b] & reached) != 0ULL) {
                    batch_failures[b] = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
            }
        }

        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t idx = lane_ids[b];
            Lane& lane              = lanes[idx];
            auto& st                = *st_ptrs[b];
            const std::int32_t base = b * T_per;
            const std::uint32_t accepted = accepted_per_lane[b];
            for (std::uint32_t j = 0; j < accepted; ++j) {
                batch_tokens[static_cast<std::size_t>(b) * batch_stride + j] = h_licensed[base + j];
            }
            batch_counts[b] = static_cast<std::int32_t>(accepted);
            batch_rows[b]   = sequences[b];

            if (accepted >= 2U) {
                auto scope = arena->scope();
                const std::int32_t refresh_count = static_cast<std::int32_t>(accepted - 1U);
                Tensor refresh_ids = arena->alloc(DType::I32, {refresh_count});
                check_cuda(cudaMemcpyAsync(refresh_ids.data,
                                           &batch_tokens[static_cast<std::size_t>(b) * batch_stride],
                                           static_cast<std::size_t>(refresh_count) * sizeof(TokenId),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP refresh ids copy");
                Tensor refresh_h = hid_t.slice(1, base, refresh_count);
                execution::mtp_append_history(params, config, refresh_ids, refresh_h, *arena,
                                              execution, st, start_pos[b], options.fast_paths);
            }
            check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                       d_batch_hidden +
                                           static_cast<std::size_t>(base + accepted - 1U) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the MTP accepted hidden copy");
            execution::commit_gdp_replay(*rep_ptrs[b], static_cast<std::int32_t>(accepted), stream);
            st.position = start_pos[b] + static_cast<std::int32_t>(accepted);

            const std::uint32_t accepted_drafts = accepted - 1U;
            lane.mtp_accept.observe(K, accepted_drafts);
            lane.speculative_rounds += 1;
            lane.speculative_drafted += K;
            lane.speculative_accepted += accepted_drafts;
            lane.speculative_fallbacks += accepted < K + 1 ? 1U : 0U;
            for (std::uint32_t d = 0; d < accepted_drafts; ++d) {
                lane.speculative_accepted_at[d] += 1;
            }
            if (accepted == K + 1) {
                lane.speculative_full_rounds_by_length[K - 1] += 1;
            }
            lane.round_start = start_pos[b];
            lane.round_count = accepted;
            lane.pos         = st.position;
            lane.pending     = batch_tokens[static_cast<std::size_t>(b) * batch_stride + accepted - 1U];
        }
        return true;
    }

    // Single-lane SuffixAutomaton copy-drafting round (K up to 15 -> T_grid in {4, 8, 16}):
    // Zero MTP draft steps, unpruned exact verification, supports greedy (screened head),
    // lossless sampled, and xgrammar-constrained / reasoning-banned verification via
    // `speculative_accept_sparse_drafts`, keeping MTP KV history synchronized.
    bool run_ngram_round(std::span<const SequenceHandle> sequences,
                         runtime::TokenMaskProvider* masks = nullptr) {
        if (sequences.size() != 1U || ngram_draft_tokens == 0U) { return false; }
        Lane& lane = lane_for(sequences[0]);
        if (!lane.options || !lane.ngram) { return false; }
        const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[0]));
        if (idx >= gdp_replay_records.size() || gdp_replay_records[idx].gdp_layers <= 0) {
            return false;
        }
        auto& st                     = state_for(idx);
        const std::int32_t start_pos = st.position;
        const std::uint32_t max_fit =
            (start_pos + 1 < static_cast<std::int32_t>(max_context))
                ? static_cast<std::uint32_t>(max_context - start_pos - 1)
                : 0U;
        const std::uint32_t output_left =
            lane.options->requested_output_tokens > lane.generated
                ? lane.options->requested_output_tokens - lane.generated
                : 0U;
        const std::uint32_t budget_fit = output_left > 0 ? output_left - 1 : 0U;
        const std::uint32_t K_cap      = std::min({ngram_draft_tokens, max_fit, budget_fit});
        if (K_cap == 0U || lane.history_tokens.empty()) { return false; }

        const std::size_t h_len = std::min<std::size_t>(lane.history_tokens.size(), 64U);
        const auto history_tail = std::span<const TokenId>(
            lane.history_tokens.data() + lane.history_tokens.size() - h_len, h_len);
        const std::uint32_t neural_drafts =
            mtp_draft_tokens > 0U ? std::min<std::uint32_t>(mtp_draft_tokens, 3U) : 0U;
        auto match =
            lane.ngram->propose_for_round(history_tail, K_cap, neural_drafts, ngram_min_match);
        if (match.tokens.empty()) { return false; }

        const std::uint32_t K_eff =
            static_cast<std::uint32_t>(std::min<std::size_t>(match.tokens.size(), K_cap));
        std::int32_t T_grid = (K_eff <= 3U) ? 4 : ((K_eff <= 7U) ? 8 : 16);
        if (start_pos + T_grid > static_cast<std::int32_t>(max_context)) {
            T_grid = static_cast<std::int32_t>(K_eff + 1U);
        }

        const bool row_constrained = masks != nullptr && masks->constrained(0);
        const bool row_banned      = masks != nullptr && masks->reasoning_ban(0).active();
        const bool greedy_plain = !row_constrained && !row_banned &&
                                  lane.options->sampling.temperature == 0.0F &&
                                  lane.options->sampling.presence_penalty == 0.0F &&
                                  lane.options->sampling.frequency_penalty == 0.0F;
        const bool use_screened =
            options.fast_paths.screened_lm_head && params.output_head_screen.has_value();

        std::array<TokenId, 16> h_ids{};
        h_ids[0] = lane.last;
        for (std::uint32_t d = 0; d < K_eff; ++d) { h_ids[1 + d] = match.tokens[d]; }
        for (std::int32_t j = static_cast<std::int32_t>(1 + K_eff); j < T_grid; ++j) {
            h_ids[j] = lane.last;
        }
        check_cuda(cudaMemcpyAsync(d_batch_ids, h_ids.data(),
                                   static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream),
                   "the ngram verify ids upload");

        std::array<execution::SequenceState*, kMaximumConcurrency> st_ptrs{};
        std::array<execution::GdpReplayRecord*, kMaximumConcurrency> rep_ptrs{};
        st_ptrs[0]  = &st;
        rep_ptrs[0] = &gdp_replay_records[idx];

        Tensor ids_t(d_batch_ids, DType::I32, {T_grid});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_grid});
        std::array<TokenId, 16> h_licensed{};
        std::uint32_t accepted = 1U;

        if (greedy_plain) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {T_grid});
            if (use_screened) {
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, 0xFFFFU, ids_t.data,
                                             hid_t.data, nullptr, argmax_t.data, st_ptrs, rep_ptrs)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, nullptr,
                                               &argmax_t, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               0xFFFFU, &moe_side, bg, options.fast_paths);
            } else {
                Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_grid});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, 0xFFFFU, ids_t.data,
                                             hid_t.data, lg_t.data, nullptr, st_ptrs, rep_ptrs)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               0xFFFFU, &moe_side, bg, options.fast_paths);
                ops::argmax(lg_t, argmax_t, vocab, stream);
            }
            std::array<TokenId, 16> h_targets{};
            check_cuda(cudaMemcpyAsync(h_targets.data(), d_batch_argmax,
                                       static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram verify targets D2H");
            check_cuda(cudaStreamSynchronize(stream), "the ngram verify sync");
            for (std::uint32_t d = 0; d < K_eff; ++d) {
                if (h_targets[d] == h_ids[1 + d]) {
                    accepted += 1U;
                } else {
                    break;
                }
            }
            for (std::uint32_t j = 0; j < accepted; ++j) { h_licensed[j] = h_targets[j]; }
        } else {
            const auto& ro = *lane.options;
            ops::SamplingConfig cfg{};
            cfg.temperature       = ro.sampling.temperature;
            cfg.top_k             = ro.sampling.top_k;
            cfg.top_p             = ro.sampling.top_p;
            cfg.min_p             = ro.sampling.min_p;
            cfg.presence_penalty  = ro.sampling.presence_penalty;
            cfg.frequency_penalty = ro.sampling.frequency_penalty;
            cfg.seed              = ro.sampling.seed;
            cfg.token_counts      = counts + static_cast<std::size_t>(idx) * vocab;
            cfg.nonfinite         = nullptr;
            if (masks != nullptr) {
                const runtime::ReasoningBan ban = masks->reasoning_ban(0);
                cfg.reasoning_close             = ban.close;
                cfg.reasoning_ends[0]           = ban.ends[0];
                cfg.reasoning_ends[1]           = ban.ends[1];
                cfg.reasoning_withheld          = ban.withheld;
                if (row_constrained) {
                    cfg.mask = ops::SamplingMask{d_masks, static_cast<std::int32_t>(mask_words)};
                }
            }
            h_configs[idx]        = cfg;
            check_cuda(cudaMemcpyAsync(d_batch_configs, &cfg, sizeof(ops::SamplingConfig),
                                       cudaMemcpyHostToDevice, stream),
                       "the ngram sampling config upload");

            Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_grid});
            execution::BatchDecodeGraph* bg =
                options.use_cuda_graph
                    ? select_batch_graph(1, T_grid, true, false, 0xFFFFU, ids_t.data, hid_t.data,
                                         lg_t.data, nullptr, st_ptrs, rep_ptrs)
                    : nullptr;
            execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, &lg_t, nullptr,
                                           *arena, execution, st_ptrs.data(), rep_ptrs.data(),
                                           /*allow_draft_prune=*/false, 0xFFFFU, &moe_side, bg,
                                           options.fast_paths);
            std::uint64_t dead_bits = 0ULL;
            if (row_constrained) {
                const std::size_t words_n = static_cast<std::size_t>(K_eff + 1U) * mask_words;
                dead_bits = masks->fill(0, std::span<const TokenId>(h_ids.data() + 1U, K_eff),
                                        std::span<std::uint32_t>(h_masks, words_n));
                const std::size_t bytes = words_n * sizeof(std::uint32_t);
                check_cuda(cudaMemcpyAsync(d_masks, h_masks, bytes, cudaMemcpyHostToDevice, stream),
                           "the ngram grammar masks upload");
                masks->uploaded(0, bytes);
            }

            constexpr std::int32_t C = ops::kSparseSpeculativeCandidates; // 16
            const std::int32_t K_grid = T_grid - 1;
            std::array<std::int32_t, 16 * 15> h_cand{};
            std::array<float, 16 * 15> h_q{};
            h_cand.fill(-1);
            for (std::int32_t d = 0; d < K_grid; ++d) {
                h_cand[d * C] = h_ids[1 + d];
                h_q[d * C]    = 1.0F;
            }
            check_cuda(cudaMemcpyAsync(d_drafts_kb, h_ids.data() + 1,
                                       static_cast<std::size_t>(K_grid) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the ngram drafts upload");
            check_cuda(cudaMemcpyAsync(d_cand_step, h_cand.data(),
                                       static_cast<std::size_t>(K_grid * C) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the ngram cand upload");
            check_cuda(cudaMemcpyAsync(d_q_step, h_q.data(),
                                       static_cast<std::size_t>(K_grid * C) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream),
                       "the ngram q upload");
            const std::int32_t h_ext = static_cast<std::int32_t>(K_eff);
            const std::int32_t h_len_pos = start_pos + 1;
            const std::int32_t h_anc = lane.last;
            check_cuda(cudaMemcpyAsync(d_spec_extents, &h_ext, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram extent upload");
            check_cuda(cudaMemcpyAsync(d_spec_lengths, &h_len_pos, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram length upload");
            check_cuda(cudaMemcpyAsync(d_spec_anchors, &h_anc, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram anchor upload");

            Tensor target_dummy(d_target_dummy, DType::I32, {T_grid, 1});
            // As in run_mtp_batch: a greedy row may read target_tokens instead of the logits.
            if (!(ro.sampling.temperature > 0.0F)) {
                Tensor targets(d_target_dummy, DType::I32, {T_grid});
                ops::argmax(lg_t, targets, vocab, stream);
            }
            Tensor drafts_kb(d_drafts_kb, DType::I32, {K_grid, 1});
            Tensor cand_kb(d_cand_step, DType::I32, {C, K_grid, 1});
            Tensor q_kb(d_q_step, DType::FP32, {C, K_grid, 1});
            Tensor extents_t(d_spec_extents, DType::I32, {1});
            Tensor lengths_t(d_spec_lengths, DType::I32, {1});
            Tensor anchors_t(d_spec_anchors, DType::I32, {1});
            Tensor licensed_t(d_spec_licensed, DType::I32, {T_grid, 1});
            Tensor counts_t(d_spec_counts, DType::I32, {1});
            Tensor accepted_t(d_spec_accepted, DType::I32, {1});
            ops::speculative_accept_sparse_drafts(
                target_dummy, lg_t.view({vocab, T_grid, 1}), drafts_kb, cand_kb, q_kb, extents_t,
                lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs),
                ops::SpeculativeAcceptExecutionEnvelope{
                    .all_rows_greedy_without_penalties = false,
                    .block_verification                = options.fast_paths.block_verification},
                *arena, stream);
            std::int32_t h_cnt = 1;
            check_cuda(cudaMemcpyAsync(h_licensed.data(), d_spec_licensed,
                                       static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram licensed D2H");
            check_cuda(cudaMemcpyAsync(&h_cnt, d_spec_counts, sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram count D2H");
            check_cuda(cudaStreamSynchronize(stream), "the ngram sampled accept sync");
            accepted = static_cast<std::uint32_t>(
                std::clamp<std::int32_t>(h_cnt, 1, static_cast<std::int32_t>(K_eff + 1U)));
            const std::uint64_t reached = accepted >= 64U ? ~0ULL : ((1ULL << accepted) - 1ULL);
            if ((dead_bits & reached) != 0ULL) {
                batch_failures[0] = runtime::PendingRowFailure::ConstraintDeadEnd;
            }
        }

        batch_stride = accepted;
        for (std::uint32_t j = 0; j < accepted; ++j) { batch_tokens[j] = h_licensed[j]; }
        batch_counts[0] = static_cast<std::int32_t>(accepted);
        batch_rows[0]   = sequences[0];

        if (mtp_draft_tokens > 0U && params.mtp.has_value() && last_hiddens != nullptr &&
            start_pos >= 1) {
            auto scope                   = arena->scope();
            const std::int32_t refresh_n = static_cast<std::int32_t>(accepted);
            Tensor refresh_ids           = arena->alloc(DType::I32, {refresh_n});
            Tensor refresh_h             = arena->alloc(DType::BF16, {H, refresh_n});
            std::array<TokenId, 16> h_ref_ids{};
            h_ref_ids[0] = lane.last;
            for (std::uint32_t j = 0; j + 1U < accepted; ++j) { h_ref_ids[1 + j] = h_licensed[j]; }
            check_cuda(cudaMemcpyAsync(refresh_ids.data, h_ref_ids.data(),
                                       static_cast<std::size_t>(refresh_n) * sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream),
                       "the ngram MTP refresh ids copy");
            check_cuda(cudaMemcpyAsync(refresh_h.data,
                                       last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the ngram MTP refresh prev_h copy");
            if (accepted >= 2U) {
                check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(refresh_h.data) +
                                               static_cast<std::size_t>(H) * 2,
                                           d_batch_hidden,
                                           static_cast<std::size_t>(accepted - 1U) * H * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the ngram MTP refresh verified_h copy");
            }
            execution::mtp_append_history(params, config, refresh_ids, refresh_h, *arena,
                                          execution, st, start_pos - 1, options.fast_paths);
            st.mtp_position = start_pos + static_cast<std::int32_t>(accepted) - 1;
        }
        if (last_hiddens != nullptr) {
            check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                       d_batch_hidden +
                                           static_cast<std::size_t>(accepted - 1U) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the ngram accepted hidden copy");
        }
        execution::commit_gdp_replay(*rep_ptrs[0], static_cast<std::int32_t>(accepted), stream);
        st.position = start_pos + static_cast<std::int32_t>(accepted);

        const std::uint32_t accepted_drafts = accepted - 1U;
        lane.ngram_rounds += 1;
        lane.ngram_drafted += K_eff;
        lane.ngram_accepted += accepted_drafts;
        lane.speculative_rounds += 1;
        lane.speculative_drafted += K_eff;
        lane.speculative_accepted += accepted_drafts;
        lane.speculative_fallbacks += accepted < K_eff + 1U ? 1U : 0U;
        lane.round_start = start_pos;
        lane.round_count = accepted;
        lane.pos         = st.position;
        lane.pending     = h_licensed[accepted - 1U];
        return true;
    }

    // Batched plain decode for rows in [1, 8]: shares all 40 layers' weights across all active
    // lanes in ONE batched forward (with screened head when all lanes are greedy and unmasked,
    // and CUDA Graphs).
    void run_plain_decode_batch(std::span<const SequenceHandle> sequences, std::size_t out_offset = 0,
                                runtime::TokenMaskProvider* masks = nullptr,
                                std::size_t mask_offset = 0) {
        const std::int32_t B = static_cast<std::int32_t>(sequences.size());
        std::array<std::uint32_t, kMaximumConcurrency> lane_ids{};
        std::array<execution::SequenceState*, kMaximumConcurrency> st_ptrs{};
        std::array<execution::GdpReplayRecord*, kMaximumConcurrency> null_reps{};
        std::array<std::int32_t, kMaximumConcurrency> start_pos{};
        std::array<TokenId, kMaximumConcurrency> h_ids{};
        bool all_greedy_screened =
            options.fast_paths.screened_lm_head && params.output_head_screen.has_value();

        for (std::int32_t b = 0; b < B; ++b) {
            Lane& lane              = lane_for(sequences[b]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[b]));
            lane_ids[b]             = idx;
            st_ptrs[b]              = &state_for(idx);
            start_pos[b]            = lane.pos;
            h_ids[b]                = lane.last;
            const std::size_t mrow  = mask_offset + static_cast<std::size_t>(b);
            const bool row_masked =
                masks != nullptr && (masks->constrained(mrow) || masks->reasoning_ban(mrow).active());
            all_greedy_screened = all_greedy_screened && !row_masked && is_lane_greedy_screened(lane);
        }

        check_cuda(cudaMemcpyAsync(d_batch_ids, h_ids.data(),
                                   static_cast<std::size_t>(B) * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream),
                   "the plain batch ids upload");

        Tensor ids_t(d_batch_ids, DType::I32, {B});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, B});
        batch_stride = 1;

        const auto sync_mtp_for_plain_row = [&](std::int32_t b) {
            const std::uint32_t idx = lane_ids[b];
            if (mtp_draft_tokens > 0U && params.mtp.has_value() && last_hiddens != nullptr &&
                start_pos[b] >= 1) {
                auto scope = arena->scope();
                Tensor tok_id(d_batch_ids + b, DType::I32, {1});
                Tensor prev_h(last_hiddens + static_cast<std::size_t>(idx) * H * 2, DType::BF16,
                              {H, 1});
                execution::mtp_append_history(params, config, tok_id, prev_h, *arena, execution,
                                              *st_ptrs[b], start_pos[b] - 1, options.fast_paths);
                st_ptrs[b]->mtp_position = start_pos[b];
            }
        };

        if (all_greedy_screened) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {B});
            execution::BatchDecodeGraph* bg =
                options.use_cuda_graph
                    ? select_batch_graph(B, 1, false, false, 0xFFU, ids_t.data, hid_t.data,
                                         nullptr, argmax_t.data, st_ptrs, null_reps)
                    : nullptr;
            execution::batch_trunk_forward(params, config, B, 1, ids_t, hid_t, nullptr, &argmax_t,
                                           *arena, execution, st_ptrs.data(), nullptr, false,
                                           0xFFU, &moe_side, bg, options.fast_paths);
            std::array<TokenId, kMaximumConcurrency> h_out{};
            check_cuda(cudaMemcpyAsync(h_out.data(), d_batch_argmax,
                                       static_cast<std::size_t>(B) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the plain batch argmax D2H");
            check_cuda(cudaStreamSynchronize(stream), "the plain batch argmax sync");
            for (std::int32_t b = 0; b < B; ++b) {
                const std::uint32_t idx = lane_ids[b];
                Lane& lane              = lanes[idx];
                sync_mtp_for_plain_row(b);
                if (last_hiddens != nullptr) {
                    check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                               d_batch_hidden + static_cast<std::size_t>(b) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the plain batch last_hidden copy");
                }
                lane.pos                        = st_ptrs[b]->position;
                lane.round_start                = start_pos[b];
                lane.round_count                = 1;
                lane.pending                    = h_out[b];
                batch_tokens[out_offset + b]    = h_out[b];
                batch_counts[out_offset + b]    = 1;
                batch_rows[out_offset + b]      = sequences[b];
                batch_failures[out_offset + b]  = runtime::PendingRowFailure::None;
            }
        } else {
            Tensor batch_logits(logits, logit_dtype(), {vocab, B});
            execution::BatchDecodeGraph* bg =
                options.use_cuda_graph
                    ? select_batch_graph(B, 1, false, false, 0xFFU, ids_t.data, hid_t.data,
                                         batch_logits.data, nullptr, st_ptrs, null_reps)
                    : nullptr;
            execution::batch_trunk_forward(params, config, B, 1, ids_t, hid_t, &batch_logits,
                                           nullptr, *arena, execution, st_ptrs.data(), nullptr,
                                           false, 0xFFU, &moe_side, bg, options.fast_paths);
            // Overlap CPU grammar mask generation with the GPU batched decode forward.
            std::array<ops::SamplingMask, kMaximumConcurrency> prefilled_masks{};
            std::array<bool, kMaximumConcurrency> prefilled_dead{};
            for (std::int32_t b = 0; b < B; ++b) {
                const std::size_t mrow = mask_offset + static_cast<std::size_t>(b);
                prefilled_masks[b] = fill_row_mask(masks, mrow, lane_ids[b], prefilled_dead[b]);
            }
            for (std::int32_t b = 0; b < B; ++b) {
                const std::uint32_t idx = lane_ids[b];
                Lane& lane              = lanes[idx];
                sync_mtp_for_plain_row(b);
                if (last_hiddens != nullptr) {
                    check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                               d_batch_hidden + static_cast<std::size_t>(b) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the plain batch last_hidden copy");
                }
                lane.pos = st_ptrs[b]->position;
                Tensor lg_col(logits + static_cast<std::size_t>(b) * vocab * head_bytes,
                              logit_dtype(), {vocab, 1});
                const std::size_t mrow = mask_offset + static_cast<std::size_t>(b);
                batch_failures[out_offset + b] =
                    sample_lane_from(idx, lg_col, masks, mrow, &prefilled_masks[b], prefilled_dead[b]);
                lane.round_start             = start_pos[b];
                lane.round_count             = 1;
                batch_tokens[out_offset + b] = lane.pending;
                batch_counts[out_offset + b] = 1;
                batch_rows[out_offset + b]   = sequences[b];
            }
        }
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences,
                        runtime::TokenMaskProvider* masks = nullptr) {
        const std::size_t rows = std::min(sequences.size(), kMaximumConcurrency);
        const auto decode_start = std::chrono::steady_clock::now();
        batch_row_count = rows;
        batch_stride = 1;
        batch_failures.fill(runtime::PendingRowFailure::None);
        const auto active_seq = sequences.first(rows);
        if (!run_ngram_round(active_seq, masks) && !run_mtp_batch(active_seq, masks)) {
            if (rows > 1 && !options.fast_paths.batched_decode) {
                for (std::size_t i = 0; i < rows; ++i) {
                    run_plain_decode_batch(active_seq.subspan(i, 1), i, masks, i);
                }
            } else {
                run_plain_decode_batch(active_seq, 0, masks, 0);
            }
        }
        const std::uint64_t decode_elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - decode_start).count());
        for (std::size_t i = 0; i < rows; ++i) {
            Lane& lane       = lane_for(sequences[i]);
            lane.decode_ns  += decode_elapsed;
            lane.transaction = next_transaction;
        }
        pending_transaction = next_transaction++;
        PendingBatch batch;
        ContractAccess::set_pending(batch, this, pending_transaction,
                                    std::span<const SequenceHandle>(batch_rows.data(), rows),
                                    std::span<const TokenId>(batch_tokens.data(), rows * batch_stride),
                                    std::span<const std::int32_t>(batch_counts.data(), rows),
                                    batch_stride, runtime::ExecutionTiming{},
                                    std::span<const runtime::PendingRowFailure>(batch_failures.data(), rows));
        return batch;
    }

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences,
                                           std::span<const TokenId> row_major, std::uint32_t row_stride) {
        for (std::size_t i = 0; i < sequences.size() && i < kMaximumConcurrency; ++i) {
            Lane& lane = lane_for(sequences[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[i]));
            for (std::uint32_t j = 0; j < row_stride; ++j) {
                const TokenId id = row_major[i * row_stride + j];
                Tensor hidden_tensor(hidden + static_cast<std::size_t>(idx) * H * 2, DType::BF16, {H, 1});
                Tensor logits_out = logits_tensor(idx);
                execution::decode_forward(params, config, static_cast<std::int32_t>(id), hidden_tensor,
                                          &logits_out, *arena, execution, state_for(idx));
                lane.pos = state_for(idx).position;
                lane.generated += 1;
            }
            lane.last = row_major[i * row_stride + row_stride - 1];
        }
        return runtime::ExecutionTiming{};
    }

    CommitResult commit(std::span<const runtime::CommitDecision> decisions) {
        CommitResult result;
        result.row_count = batch_row_count;
        for (std::size_t i = 0; i < batch_row_count; ++i) {
            CommitRowResult& row = result.rows[i];
            const runtime::CommitDecision& d = decisions[i];
            Lane& lane = lane_for(batch_rows[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(batch_rows[i]));
            if (d.cancelled) {
                row.disposition = runtime::CommitDisposition::CancelledReleased;
                lane.bound = false;
                continue;
            }
            if (d.failed) {
                row.disposition = runtime::CommitDisposition::FailedReleased;
                lane.bound = false;
                continue;
            }
            if (d.accepted_tokens > 0) {
                const std::uint32_t take =
                    std::min<std::uint32_t>(d.accepted_tokens, lane.round_count ? lane.round_count : 1);
                for (std::uint32_t j = 0; j < take; ++j) {
                    const TokenId tok = batch_tokens[i * batch_stride + j];
                    increment_counts(idx, tok);
                    lane.history_tokens.push_back(tok);
                    if (lane.ngram) { lane.ngram->append(tok); }
                }
                lane.generated += take;
                lane.last = batch_tokens[i * batch_stride + take - 1];
                lane.pos = lane.round_start + static_cast<std::int32_t>(take);
            }
            if (d.terminal && lane.history_tokens.size() <= max_cached_tokens &&
                last_hiddens != nullptr && lane.pos == static_cast<std::int32_t>(lane.history_tokens.size())) {
                save_prefix_snapshot(idx, lane.history_tokens,
                                     last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                     true);
            }
            row.timings.prefill_seconds = static_cast<double>(lane.prefill_ns) * 1e-9;
            row.timings.decode_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            row.timings.decode_share_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            if ((mtp_draft_tokens > 0 || ngram_draft_tokens > 0) && lane.speculative_rounds > 0) {
                row.speculative.backend =
                    mtp_draft_tokens > 0 ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
                row.speculative.enabled = true;
                row.speculative.draft_window =
                    mtp_draft_tokens > 0 ? mtp_draft_tokens : ngram_draft_tokens;
                row.speculative.rounds = lane.speculative_rounds;
                row.speculative.drafted_tokens = lane.speculative_drafted;
                row.speculative.accepted_tokens = lane.speculative_accepted;
                row.speculative.fallback_steps = lane.speculative_fallbacks;
                row.speculative.ngram_rounds = lane.ngram_rounds;
                row.speculative.ngram_drafted_tokens = lane.ngram_drafted;
                row.speculative.ngram_accepted_tokens = lane.ngram_accepted;
                if (mtp_draft_tokens > 0) {
                    row.speculative.accepted_per_position.assign(
                        lane.speculative_accepted_at.begin(),
                        lane.speculative_accepted_at.begin() + mtp_draft_tokens);
                    row.speculative.rounds_by_draft_length.assign(
                        lane.speculative_full_rounds_by_length.begin(),
                        lane.speculative_full_rounds_by_length.begin() + mtp_draft_tokens);
                }
                row.speculative_counters = {lane.speculative_rounds, lane.speculative_drafted,
                                            lane.speculative_accepted, lane.speculative_fallbacks};
            }
            if (d.terminal) {
                row.disposition = runtime::CommitDisposition::Finishable;
            } else {
                row.disposition = runtime::CommitDisposition::Active;
            }
            lane.transaction = 0;
        }
        pending_transaction = 0;
        batch_row_count = 0;
        return result;
    }

    DiscardResult discard(PendingBatch&&) noexcept {
        DiscardResult out;
        out.status = runtime::ConsumeStatus::Consumed;
        out.row_count = batch_row_count;
        for (std::size_t i = 0; i < batch_row_count; ++i) {
            const std::uint32_t ln = ContractAccess::lane(batch_rows[i]);
            if (ContractAccess::owner(batch_rows[i]) == this && ln < lanes.size()) {
                lanes[ln].transaction = 0;
            }
        }
        batch_row_count = 0;
        pending_transaction = 0;
        return out;
    }

    void lane_timings(const Lane& lane, GenerationTimings& timings) const {
        timings.prefill_seconds = static_cast<double>(lane.prefill_ns) * 1e-9;
        timings.decode_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
        timings.decode_share_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
    }
    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult out;
        try {
            Lane& lane = lane_for(sequence);
            lane_timings(lane, out.timings);
            if ((mtp_draft_tokens > 0 || ngram_draft_tokens > 0) && lane.speculative_rounds > 0) {
                out.speculative.backend =
                    mtp_draft_tokens > 0 ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
                out.speculative.enabled = true;
                out.speculative.draft_window =
                    mtp_draft_tokens > 0 ? mtp_draft_tokens : ngram_draft_tokens;
                out.speculative.rounds = lane.speculative_rounds;
                out.speculative.drafted_tokens = lane.speculative_drafted;
                out.speculative.accepted_tokens = lane.speculative_accepted;
                out.speculative.fallback_steps = lane.speculative_fallbacks;
                out.speculative.ngram_rounds = lane.ngram_rounds;
                out.speculative.ngram_drafted_tokens = lane.ngram_drafted;
                out.speculative.ngram_accepted_tokens = lane.ngram_accepted;
                if (mtp_draft_tokens > 0) {
                    out.speculative.accepted_per_position.assign(
                        lane.speculative_accepted_at.begin(),
                        lane.speculative_accepted_at.begin() + mtp_draft_tokens);
                    out.speculative.rounds_by_draft_length.assign(
                        lane.speculative_full_rounds_by_length.begin(),
                        lane.speculative_full_rounds_by_length.begin() + mtp_draft_tokens);
                }
            }
            free_lane_vision(lane);
            lane.bound = false;
            lane.terminal = true;
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            out.status = runtime::ConsumeStatus::InvariantMismatch;
        }
        return out;
    }
    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        try {
            Lane& lane = lane_for(sequence);
            lane_timings(lane, out.timings);
            free_lane_vision(lane);
            lane.bound = false;
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            out.status = runtime::ConsumeStatus::InvariantMismatch;
        }
        return out;
    }
    void release_all() noexcept {
        for (Lane& lane : lanes) {
            free_lane_vision(lane);
            lane.bound = false;
            lane.decode_ready = false;
            lane.replaying = false;
        }
        binding = false;
        pausing = false;
        batch_row_count = 0;
    }
    bool recover() noexcept { return false; }

    MemoryUsage memory_usage() const noexcept {
        MemoryUsage out;
        out.device.state = plan.state;
        out.device.workspace = plan.workspace + plan.io;
        out.device.reserved = reserved_bytes;
        return out;
    }
    void set_reserved_bytes(std::uint64_t bytes) noexcept { reserved_bytes = bytes; }
    MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.max_context = max_context;
        out.kv_capacity = max_context * concurrency;
        out.kv_cache    = options.fast_paths.fp8_kv_cache ? KvCacheStorage::Fp8E4M3Row256
                                                          : KvCacheStorage::BFloat16;
        out.sequence.capacity_bytes = plan.state;
        out.sequence.used_bytes = plan.state;
        out.workspace.capacity_bytes = plan.workspace + plan.io;
        out.workspace.used_bytes = plan.workspace + plan.io;
        out.workspace_logical_peak_bytes = plan.workspace + plan.io;
        return out;
    }
    HybridPrefixCacheStats prefix_stats() const noexcept {
        HybridPrefixCacheStats out = prefix_stats_;
        std::uint32_t live_snaps   = 0;
        for (const auto& s : prefix_cache) {
            if (!s.tokens.empty()) ++live_snaps;
        }
        std::uint32_t res_blks = 0, evict_blks = 0;
        for (const auto& b : kv_blocks) {
            if (!b.valid) continue;
            ++res_blks;
            if (b.ref_count == 0) ++evict_blks;
        }
        out.nodes                   = live_snaps;
        out.snapshots               = live_snaps;
        out.device_resident_blocks  = res_blks;
        out.device_evictable_blocks = evict_blks;
        return out;
    }
    std::uint64_t cache_epoch() const noexcept { return prefix_cache_epoch_; }
    PhysicalUsageSnapshot physical_usage() const noexcept {
        PhysicalUsageSnapshot out;
        std::uint32_t bound = 0;
        for (const Lane& lane : lanes) bound += lane.bound ? 1 : 0;
        out.occupied.state_slots = bound;
        out.capacity.state_slots = concurrency;
        return out;
    }
    bool reclaim(runtime::ContextResourceUsage) {
        std::size_t oldest_idx    = prefix_cache.size();
        std::uint64_t oldest_tick = UINT64_MAX;
        for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
            if (!prefix_cache[i].tokens.empty() && prefix_cache[i].lru_tick < oldest_tick) {
                oldest_tick = prefix_cache[i].lru_tick;
                oldest_idx  = i;
            }
        }
        if (oldest_idx >= prefix_cache.size()) return false;
        evict_snapshot_index(oldest_idx);
        return true;
    }
    void hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) {}
    std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept {
        const std::uint32_t ln = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
            lanes[ln].epoch != ContractAccess::epoch(sequence)) {
            return 0;
        }
        const Lane& lane = lanes[ln];
        const std::uint32_t frontier =
            lane.decode_ready ? static_cast<std::uint32_t>(std::max<std::int32_t>(0, lane.pos))
                              : lane.prefill_cursor;
        if (options.context_cache_enabled && options.fast_paths.preemption &&
            frontier <= max_cached_tokens) {
            return 0;
        }
        std::uint32_t best = 0;
        for (const auto& s : prefix_cache) {
            const std::uint32_t slen = static_cast<std::uint32_t>(s.tokens.size());
            if (slen > best && slen <= frontier && slen <= lane.history_tokens.size() &&
                std::equal(s.tokens.begin(), s.tokens.end(), lane.history_tokens.begin())) {
                best = slen;
            }
        }
        return frontier > best ? frontier - best : 0U;
    }
    bool start_pause(SequenceHandle sequence) {
        if (!options.fast_paths.preemption || has_context_transaction()) return false;
        const std::uint32_t ln = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
            lanes[ln].epoch != ContractAccess::epoch(sequence) || lanes[ln].transaction != 0) {
            return false;
        }
        pausing      = true;
        pausing_lane = ln;
        return true;
    }
    ReplayProgress advance_replay(SequenceHandle sequence) {
        ReplayProgress progress;
        Lane& lane = lane_for(sequence);
        if (!lane.replaying || lane.replay_cursor >= lane.replay_target) {
            lane.replaying = false;
            progress.complete = true;
            return progress;
        }
        const std::uint32_t idx       = lane_index_of(lane);
        const std::uint32_t begin     = lane.replay_cursor;
        const std::uint32_t remaining = lane.replay_target - begin;
        const std::uint32_t step_chunk =
            (options.fast_paths.idle_wide_prefill && other_lane_decoding(idx) &&
             remaining > prefill_chunk)
                ? std::min<std::uint32_t>(prefill_chunk, 2048U)
                : prefill_chunk;
        const std::uint32_t count = std::min(step_chunk, remaining);
        const bool is_final       = (begin + count >= lane.replay_target);
        ensure_lane_vision_encoded(lane, begin);
        {
            auto scope = arena->scope();
            Tensor ids_part    = arena->alloc(DType::I32, {static_cast<std::int32_t>(count)});
            Tensor hidden_part = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(count)});
            Tensor carry_h(d_prefill_carry + static_cast<std::size_t>(idx) * H * 2, DType::BF16,
                           {H, 1});
            if (begin == lane.reused_tokens && begin > 0 && lane.saved_prefix_hidden != nullptr &&
                mtp_draft_tokens > 0 && params.mtp.has_value()) {
                check_cuda(cudaMemcpyAsync(carry_h.data, lane.saved_prefix_hidden,
                                           static_cast<std::size_t>(H) * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the replay carry hidden copy");
                lane.replay_have_carry = true;
            }
            auto& st = state_for(idx);
            check_cuda(cudaMemcpyAsync(ids_part.data, lane.history_tokens.data() + begin,
                                       static_cast<std::size_t>(count) * sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream),
                       "the replay ids chunk copy");
            const auto vision_ov = build_chunk_vision_overlay(lane, begin, count, *arena);
            execution::prefill_forward(params, config, ids_part, hidden_part, nullptr, *arena,
                                       execution, &st, &moe_side, options.fast_paths,
                                       vision_ov ? &(*vision_ov) : nullptr);
            if (mtp_draft_tokens > 0 && params.mtp.has_value()) {
                if (lane.replay_have_carry) {
                    Tensor first_id = ids_part.slice(0, 0, 1);
                    const auto first_ov = build_chunk_vision_overlay(lane, begin, 1, *arena);
                    execution::mtp_append_history(params, config, first_id, carry_h, *arena,
                                                  execution, st,
                                                  static_cast<std::int32_t>(begin - 1),
                                                  options.fast_paths,
                                                  first_ov ? &(*first_ov) : nullptr);
                }
                if (count > 1) {
                    Tensor next_ids = ids_part.slice(0, 1, static_cast<std::int32_t>(count - 1));
                    Tensor prev_h = hidden_part.slice(1, 0, static_cast<std::int32_t>(count - 1));
                    const auto next_ov = build_chunk_vision_overlay(lane, begin + 1, count - 1, *arena);
                    execution::mtp_append_history(params, config, next_ids, prev_h, *arena,
                                                  execution, st,
                                                  static_cast<std::int32_t>(begin),
                                                  options.fast_paths,
                                                  next_ov ? &(*next_ov) : nullptr);
                }
                if (!is_final) {
                    check_cuda(cudaMemcpyAsync(carry_h.data,
                                               static_cast<const std::uint8_t*>(hidden_part.data) +
                                                   static_cast<std::size_t>(count - 1) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the replay MTP carry copy");
                    lane.replay_have_carry = true;
                }
            }
            lane.replay_cursor = begin + count;
            lane.pos           = st.position;
            progress.processed_tokens = count;
            if (is_final) {
                const std::uint8_t* last_col =
                    static_cast<const std::uint8_t*>(hidden_part.data) +
                    static_cast<std::size_t>(count - 1) * H * 2;
                if (last_hiddens != nullptr) {
                    check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                               last_col, static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the replay last_hidden copy");
                }
                if (!lane.resume_was_decode_ready && d_prefill_carry != nullptr) {
                    check_cuda(cudaMemcpyAsync(d_prefill_carry + static_cast<std::size_t>(idx) * H * 2,
                                               last_col, static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the replay prefill carry copy");
                    lane.prefill_have_carry = true;
                    lane.prefill_cursor     = lane.replay_target;
                    lane.processed          = lane.replay_target;
                }
                st.mtp_position   = st.position > 0 ? st.position - 1 : 0;
                lane.replaying    = false;
                lane.decode_ready = lane.resume_was_decode_ready;
                progress.complete = true;
            }
        }
        return progress;
    }
    void set_waker(std::function<void()> w) { waker = std::move(w); }
};

} // namespace detail

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config) {
    const TextConfig& text = config.text;
    ProgramDevicePlan plan;
    const std::uint32_t concurrency =
        std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency, kMaximumConcurrency));
    const DType ssm_dtype = options.fast_paths.fp16_gdn_state
                                ? DType::FP16
                                : (options.fast_paths.bf16_gdn_state ? DType::BF16 : DType::FP32);
    plan.state = execution::sequence_state_bytes(text, static_cast<std::int32_t>(options.max_context),
                                                 ssm_dtype, options.fast_paths.fp8_kv_cache,
                                                 options.fast_paths.fp8_indexer) *
                 concurrency;
    const std::uint32_t workspace_columns = std::min(options.max_context,
                                                     std::max<std::uint32_t>(1, options.prefill_chunk));
    const std::uint32_t spec_max_k = std::min<std::uint32_t>(
        15U, std::max<std::uint32_t>(7U, std::max(options.mtp_draft_tokens,
                                                  options.ngram_draft_tokens)));
    const std::uint64_t sample_bytes = std::max<std::uint64_t>(
        ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(text.vocab_size), 1,
                                               static_cast<std::int32_t>(concurrency)),
        ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
            static_cast<std::int32_t>(text.vocab_size),
            ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
            static_cast<std::int32_t>(spec_max_k), 1, static_cast<std::int32_t>(concurrency)));
    std::uint64_t forward_bytes =
        forward_workspace_bytes(config, workspace_columns, options.max_context);
    if (options.enable_vision && config.vision.has_value()) {
        const std::uint32_t max_p = options.vision_max_patches > 0
                                        ? options.vision_max_patches
                                        : (config.vision->max_image_size / config.vision->patch_size) *
                                              (config.vision->max_image_size / config.vision->patch_size);
        forward_bytes = std::max(
            forward_bytes,
            execution::vision_workspace_bytes(config, static_cast<std::int32_t>(max_p)));
    }
    plan.workspace = forward_bytes + sample_bytes;
    plan.io = io_bytes(concurrency, static_cast<std::uint32_t>(text.vocab_size),
                       static_cast<std::uint32_t>(text.hidden_size), text.head_fp32 ? 4U : 2U);
    return plan;
}

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->plan; }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}
std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    return impl_->sources(&base, resume);
}
BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState* resume,
                                          ExecutionUnitKind, std::uint32_t) {
    return impl_->start_binding(base, lane, source, resume);
}
ContextProgress Program::poll_context(runtime::CancellationFlagView) { return impl_->poll_context(); }
bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }
bool Program::context_blocks(SequenceHandle sequence) const noexcept {
    (void)sequence;
    return impl_->context_blocks(sequence);
}
runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}
PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                         runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, masks);
}
PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                    runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    class SingleRowMask final : public runtime::TokenMaskProvider {
    public:
        SingleRowMask(runtime::TokenMaskProvider& base, std::size_t row) noexcept
            : base_(base), row_(row) {}
        [[nodiscard]] bool constrained(std::size_t) const noexcept override {
            return base_.constrained(row_);
        }
        [[nodiscard]] runtime::ReasoningBan reasoning_ban(std::size_t) const noexcept override {
            return base_.reasoning_ban(row_);
        }
        std::uint64_t fill(std::size_t, std::span<const TokenId> drafts,
                           std::span<std::uint32_t> words) override {
            return base_.fill(row_, drafts, words);
        }
        void uploaded(std::size_t, std::size_t bytes) noexcept override {
            base_.uploaded(row_, bytes);
        }

    private:
        runtime::TokenMaskProvider& base_;
        std::size_t row_;
    };

    PrefillGroupProgress out;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        std::optional<SingleRowMask> row_mask;
        if (masks != nullptr) { row_mask.emplace(*masks, i); }
        PrefillProgress step = impl_->advance_prefill(sequences[i], row_mask ? &*row_mask : nullptr);
        if (step.complete) {
            out.completed.push_back(static_cast<std::uint32_t>(i));
            if (step.pending.has_value() && !out.pending.has_value()) {
                out.pending.emplace(std::move(*step.pending));
            }
        }
        step.pending.reset();
        out.lanes.push_back(std::move(step));
    }
    return out;
}
PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget>,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, masks);
}
runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming*) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride);
}
CommitResult Program::commit(PendingBatch&&, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(decisions);
}
DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->release_all(); }
bool Program::recover_after_failure() noexcept { return impl_->recover(); }
void Program::shutdown_cleanup() noexcept { impl_->release_all(); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_waker(std::move(waker)); }
HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }
PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }
bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) { return impl_->reclaim(shortage); }
std::uint64_t Program::hybrid_cache_epoch() const noexcept { return impl_->cache_epoch(); }
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> q, std::span<const ResumeState* const> r) {
    impl_->hold_queue(q, r);
}
std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    return impl_->pause_replay_tokens(sequence);
}
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->start_pause(sequence);
}
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->advance_replay(sequence);
}
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

} // namespace infernix::models::nemochonk
