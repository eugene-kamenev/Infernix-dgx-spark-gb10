// infernix::models::nemochonk - the Program: lanes, their decode states, the prefill and decode
// calls, sampling and the commit of each round.

#include "models/nemochonk/program/program.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/nvtx.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/column_gather.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/sigmoid_router.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/speculative_tree.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/tiered_lm_head.h"
#include "infernix/ops/top_logprobs.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/dflash2.h"
#include "models/nemochonk/execution/expert_cache.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/lossless.h"
#include "models/nemochonk/execution/vision_tower.h"
#include "models/nemochonk/program/dry_prefix.h"
#include "models/nemochonk/program/vmm_kv_pool.h"
#include "models/qwen3_5/program/ngram_proposer.h"
#include "runtime/contract/sampling.h"
#include "runtime/speculative/draft_length.h"
#include "runtime/speculative/ngram_listings.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <bit>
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

struct NgramAdaptiveState {
    std::uint32_t current_k          = 15U;
    std::uint32_t low_accept_streak  = 0U;
    std::uint32_t rounds_since_ngram = 0U;

    void reset(std::uint32_t max_k) noexcept {
        current_k          = std::min<std::uint32_t>(max_k, 15U);
        low_accept_streak  = 0U;
        rounds_since_ngram = 0U;
    }
    void on_section_boundary(std::uint32_t max_k) noexcept {
        current_k          = std::min<std::uint32_t>(max_k, 15U);
        low_accept_streak  = 0U;
        rounds_since_ngram = 0U;
    }
    void on_non_ngram_round(std::uint32_t max_k) noexcept {
        ++rounds_since_ngram;
        if (rounds_since_ngram >= 4U) {
            current_k = std::min<std::uint32_t>(current_k, std::min<std::uint32_t>(max_k, 15U));
        }
        if (rounds_since_ngram >= 256U && (rounds_since_ngram % 256U) == 0U &&
            low_accept_streak > 0U) {
            --low_accept_streak;
        }
    }
    [[nodiscard]] std::uint32_t effective_min_match(std::uint32_t base_min) const noexcept {
        if (low_accept_streak < 2U) { return base_min; }
        return std::min<std::uint32_t>(64U, base_min + 8U * (low_accept_streak - 1U));
    }
    [[nodiscard]] std::uint32_t round_k_limit(std::uint32_t max_k,
                                              std::uint32_t matched) const noexcept {
        std::uint32_t lim = std::min(max_k, current_k);
        if (low_accept_streak == 0U && matched >= 32U) {
            lim = std::min(max_k, std::max<std::uint32_t>(lim, 31U));
        }
        return std::max<std::uint32_t>(1U, lim);
    }
    void observe(std::uint32_t drafted, std::uint32_t accepted_drafts,
                 std::uint32_t neural_drafts, std::uint32_t max_k) noexcept {
        rounds_since_ngram = 0U;
        if (accepted_drafts <= neural_drafts) {
            low_accept_streak = std::min<std::uint32_t>(low_accept_streak + 1U, 6U);
            current_k         = std::min<std::uint32_t>(max_k, 15U);
            return;
        }
        low_accept_streak = 0U;
        const bool high_accept =
            (drafted > 0U) &&
            (accepted_drafts + 1U >= drafted || accepted_drafts * 4U >= drafted * 3U);
        if (high_accept) {
            if (current_k < 15U) {
                current_k = std::min<std::uint32_t>(max_k, 15U);
            } else if (current_k < 31U) {
                current_k = std::min<std::uint32_t>(max_k, 31U);
            } else {
                current_k = std::min<std::uint32_t>(max_k, 63U);
            }
        } else {
            current_k = std::min<std::uint32_t>(
                max_k, std::max<std::uint32_t>(15U, std::min(current_k, 31U)));
        }
    }
};

struct MtpCondAccept {
    static constexpr double kDecay = 0.90;
    static constexpr double kPrior = 0.65;
    static constexpr double kPriorWeight = 2.0;
    static constexpr double kShrink = 3.0;
    static constexpr std::size_t kMaxPos = 15;
    std::array<double, kMaxPos> tested{};
    std::array<double, kMaxPos> accepted{};
    std::uint32_t current_k = 0;
    std::uint32_t rounds    = 0;

    void observe(std::uint32_t k, std::uint32_t acc) noexcept {
        for (std::size_t i = 0; i < kMaxPos; ++i) {
            tested[i] *= kDecay;
            accepted[i] *= kDecay;
        }
        const std::uint32_t lim = std::min<std::uint32_t>(k, static_cast<std::uint32_t>(kMaxPos));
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
        for (std::size_t i = 0; i < kMaxPos; ++i) {
            t += tested[i];
            a += accepted[i];
        }
        return a / t;
    }
    [[nodiscard]] double expected_tokens(std::uint32_t k) const noexcept {
        const double pool = pooled();
        double total = 1.0, prefix = 1.0;
        const std::uint32_t lim = std::min<std::uint32_t>(k, static_cast<std::uint32_t>(kMaxPos));
        for (std::uint32_t i = 0; i < lim; ++i) {
            const double p = (accepted[i] + kShrink * pool) / (tested[i] + kShrink);
            prefix *= p;
            total += prefix;
        }
        return total;
    }
};

struct QuoteImpl {};
struct ResumeStateImpl {
    runtime::BeginSummary begin; // the Begin the request was admitted with
    std::vector<TokenId> tokens;  // the prefix through the paused frontier: what a resume restores or replays
    std::vector<TokenId> history; // the whole ledger: also the unread prompt or the last accepted token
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
    std::uint64_t tree_rounds             = 0;
    std::uint64_t tree_side_rounds        = 0;
    std::uint64_t tree_side_accepted_tokens = 0;
    std::uint64_t ngram_rounds            = 0;
    std::uint64_t ngram_drafted           = 0;
    std::uint64_t ngram_accepted          = 0;
    std::array<std::uint64_t, 15> speculative_accepted_at{};
    std::array<std::uint64_t, 15> speculative_full_rounds_by_length{};
    NgramAdaptiveState ngram_adaptive;
    MtpCondAccept mtp_accept;
    runtime::speculative::DraftCalibration dflash_cal;
    bool dflash_cal_inited           = false;
    std::uint32_t dflash_auto_rounds = 0;
};

struct BasePlanImpl {
    std::vector<TokenId> tokens;
    std::vector<std::vector<TokenId>> listings;
    std::vector<PreparedVisionImage> images;
    std::vector<ImageTag> image_tags;
    std::vector<std::uint32_t> tap_frontiers;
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
    const std::uint64_t mslots = std::max<std::uint64_t>(concurrency, 64ULL);
    off += align(mslots * mwords * 4ULL);                                    // d_masks
    const std::uint64_t dry_stride = 1ULL + 2ULL * static_cast<std::uint64_t>(vocab);
    off += align(std::uint64_t{concurrency} * dry_stride * 4ULL);            // d_dry_list
    return off + 16;
}

std::uint32_t dflash2_feature_cols(std::uint32_t workspace_columns) noexcept {
    return std::max<std::uint32_t>(workspace_columns, 128U);
}

struct DFlash2IoLayout {
    std::uint32_t ctx_pos_cap    = 0;
    std::uint32_t ctx_counts_cap = 0;
    std::size_t off_anchors      = 0;
    std::size_t off_frontiers    = 0;
    std::size_t off_valid        = 0;
    std::size_t off_slots        = 0;
    std::size_t off_configs      = 0;
    std::size_t off_tree_extents = 0;
    std::size_t off_ngram_hints  = 0;
    std::size_t off_ngram_mlens  = 0;
    std::size_t off_ctx_counts   = 0;
    std::size_t off_ctx_slots    = 0;
    std::size_t off_ctx_pos      = 0;
    std::size_t off_ids          = 0;
    std::size_t off_positions    = 0;
    std::size_t off_drafts       = 0;
    std::size_t off_confidence   = 0;
    std::size_t off_candidates   = 0;
    std::size_t off_proposal_q   = 0;
    std::size_t off_tree_rows    = 0;
    std::size_t off_tree_masks   = 0;
    std::size_t off_tree_valid   = 0;
    std::size_t off_acc_path     = 0;
    std::size_t off_acc_branch   = 0;
    std::size_t total_bytes      = 0;
};

DFlash2IoLayout compute_dflash2_io_layout(std::uint32_t workspace_columns) noexcept {
    DFlash2IoLayout l{};
    l.ctx_pos_cap = std::max<std::uint32_t>(workspace_columns, 2048U);
    constexpr std::uint32_t kChunk = static_cast<std::uint32_t>(execution::DFlash2::kMaxContextChunk);
    l.ctx_counts_cap = std::max<std::uint32_t>(
        static_cast<std::uint32_t>(kMaximumConcurrency), (l.ctx_pos_cap + kChunk - 1U) / kChunk);
    const auto up256    = [](std::size_t n) { return (n + 255U) & ~std::size_t{255U}; };
    const std::size_t L = kMaximumConcurrency;
    const std::size_t C = ops::kSparseSpeculativeCandidates;
    std::size_t off     = 0;
    const auto take     = [&](std::size_t bytes) {
        const std::size_t cur = off;
        off += up256(bytes);
        return cur;
    };
    l.off_anchors      = take(L * 4U);
    l.off_frontiers    = take(L * 4U);
    l.off_valid        = take(L * 4U);
    l.off_slots        = take(L * 4U);
    l.off_configs      = take(L * sizeof(ops::SamplingConfig));
    l.off_tree_extents = take(L * 4U);
    l.off_ngram_hints  = take(16U * L * 4U);
    l.off_ngram_mlens  = take(L * 4U);
    l.off_ctx_counts   = take(static_cast<std::size_t>(l.ctx_counts_cap) * 4U);
    l.off_ctx_slots    = take(L * 4U);
    l.off_ctx_pos      = take(static_cast<std::size_t>(l.ctx_pos_cap) * 4U);
    l.off_ids          = take(16U * L * 4U);
    l.off_positions    = take(16U * L * 4U);
    l.off_drafts       = take(15U * L * 4U);
    l.off_confidence   = take(15U * L * 4U);
    l.off_candidates   = take(C * 15U * L * 4U);
    l.off_proposal_q   = take(C * 15U * L * 4U);
    l.off_tree_rows    = take(static_cast<std::size_t>(ops::kSpeculativeTreeRowWords) * L * 4U);
    l.off_tree_masks   = take(16U * L * 4U);
    l.off_tree_valid   = take(L * 4U);
    l.off_acc_path     = take(16U * L * 4U);
    l.off_acc_branch   = take(L * 4U);
    l.total_bytes      = off;
    return l;
}

float parse_env_float_nonneg(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') { return 0.0F; }
    char* end     = nullptr;
    const float v = std::strtof(s, &end);
    return (end != s && std::isfinite(v) && v > 0.0F) ? v : 0.0F;
}

std::size_t parse_prefix_cache_budget_bytes(bool enabled, std::size_t default_mib = 8192U) {
    if (!enabled) { return 0U; }
    const char* s = std::getenv("INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB");
    if (s == nullptr || s[0] < '0' || s[0] > '9') { return default_mib << 20; }
    errno                        = 0;
    char* end                    = nullptr;
    const unsigned long long mib = std::strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' ||
        mib > (static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max()) >> 20)) {
        return default_mib << 20;
    }
    return static_cast<std::size_t>(mib) << 20;
}

bool mask_nearly_open(const std::uint32_t* words, std::size_t n_words, std::int32_t vocab,
                      std::uint32_t max_banned = 8U) noexcept {
    if (words == nullptr || vocab <= 0) { return true; }
    const std::size_t full_words = static_cast<std::size_t>(vocab) / 32U;
    const std::uint32_t tail_bits = static_cast<std::uint32_t>(vocab) % 32U;
    std::uint32_t banned = 0U;
    const std::size_t limit = std::min(full_words, n_words);
    for (std::size_t w = 0; w < limit; ++w) {
        const std::uint32_t inv = ~words[w];
        if (inv != 0U) {
            banned += static_cast<std::uint32_t>(std::popcount(inv));
            if (banned > max_banned) { return false; }
        }
    }
    if (tail_bits != 0U && full_words < n_words) {
        const std::uint32_t tail_mask = (1U << tail_bits) - 1U;
        const std::uint32_t inv       = (~words[full_words]) & tail_mask;
        banned += static_cast<std::uint32_t>(std::popcount(inv));
    }
    return banned <= max_banned;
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
        if (params.has_offloaded_experts) {
            options.use_cuda_graph = false;
            if (options.expert_cache_frames < text.moe.experts) {
                throw std::invalid_argument("nemochonk program: insufficient VRAM expert cache frames");
            }
        }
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
        const std::size_t default_prefix_mib =
            (device.props.integrated && device.props.totalGlobalMem >= (64ULL << 30)) ? 16384U : 8192U;
        prefix_cache_budget_bytes_ =
            options.context_cache_enabled
                ? (options.prefix_cache_budget_bytes > 0U
                       ? options.prefix_cache_budget_bytes
                       : parse_prefix_cache_budget_bytes(true, default_prefix_mib))
                : 0U;
        mtp_draft_tokens = params.mtp.has_value() ? std::min<std::uint32_t>(options.mtp_draft_tokens, 7U) : 0U;
        dflash2_draft_tokens =
            (params.dflash2.has_value() && config.dflash2.has_value() && options.dflash2_draft_tokens > 0U)
                ? std::min<std::uint32_t>(options.dflash2_draft_tokens,
                                          std::min<std::uint32_t>(15U, config.dflash2->block_size - 1U))
                : 0U;
        ngram_draft_tokens = std::min<std::uint32_t>(options.ngram_draft_tokens, 63U);
        ngram_min_match    = std::clamp<std::uint32_t>(options.ngram_min_match, 4U, 64U);
        const bool allocate_mtp = (mtp_draft_tokens > 0U && params.mtp.has_value());
        const bool use_dflash2_kv = (dflash2_draft_tokens > 0U && config.dflash2.has_value());
        const std::uint32_t requested_kv_tokens =
            options.kv_capacity_tokens > 0U ? options.kv_capacity_tokens : (max_context * concurrency);

        // Fixed per-lane state (GDP conv/SSM, FP8 scales, indexer cached_idx) stays resident;
        // all bulk KV planes (DSA + optional MTP + DFlash2 full-attention layers) live in one
        // dynamic shared CUDA VMM physical pool so idle/short lanes share capacity freely.
        state_bytes = execution::sequence_state_bytes(text, static_cast<std::int32_t>(max_context),
                                                      ssm_dtype, fp8_kv, fp8_ik,
                                                      /*allocate_kv=*/false, allocate_mtp);
        lanes.resize(concurrency);
        h_configs.resize(concurrency);

        check_cuda(cudaMalloc(&state_base, state_bytes * concurrency), "the fixed state allocation");
        states.reserve(concurrency);
        for (std::uint32_t i = 0; i < concurrency; ++i) {
            states.push_back(execution::sequence_state_view(
                text, static_cast<std::int32_t>(max_context), state_base + state_bytes * i,
                ssm_dtype, fp8_kv, fp8_ik, /*allocate_kv=*/false, allocate_mtp));
        }
        vmm_kv_pool = std::make_unique<VmmKvPool>(
            device.device, text, config.dflash2, concurrency, max_context, requested_kv_tokens,
            fp8_kv, fp8_ik, allocate_mtp, use_dflash2_kv);
        vmm_kv_pool->attach_sequence_states(states);
        const std::uint32_t workspace_columns =
            std::min(max_context, std::max<std::uint32_t>(prefill_chunk, ngram_draft_tokens > 15U ? 64U : 1U));
        std::uint64_t forward_bytes =
            forward_workspace_bytes(config, workspace_columns, max_context);
        if (options.lossless) {
            forward_bytes = std::max(
                forward_bytes,
                execution::lossless_workspace_bytes(config, workspace_columns, max_context));
        }
        if (options.causal_scoring) {
            const std::uint64_t score_tile_bytes =
                512ULL * static_cast<std::uint64_t>(vocab) * 4ULL +
                static_cast<std::uint64_t>(max_context) * static_cast<std::uint64_t>(H) * 2ULL +
                (std::uint64_t{16} << 20);
            forward_bytes += score_tile_bytes;
        }
        if (options.enable_vision && config.vision.has_value()) {
            const std::uint32_t max_p = options.vision_max_patches > 0
                                            ? options.vision_max_patches
                                            : (config.vision->max_image_size / config.vision->patch_size) *
                                                  (config.vision->max_image_size / config.vision->patch_size);
            forward_bytes = std::max(
                forward_bytes,
                execution::vision_workspace_bytes(config, static_cast<std::int32_t>(max_p)));
        }
        const std::uint32_t batch_spec_max_k = std::min<std::uint32_t>(
            15U, std::max<std::uint32_t>(7U, std::max(options.mtp_draft_tokens,
                                                      options.dflash2_draft_tokens)));
        const std::uint32_t ngram_spec_max_k = std::min<std::uint32_t>(63U, options.ngram_draft_tokens);
        const std::uint64_t spec_batch_bytes =
            ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                vocab, ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
                static_cast<std::int32_t>(batch_spec_max_k), 1, static_cast<std::int32_t>(concurrency));
        const std::uint64_t spec_ngram_bytes =
            ngram_spec_max_k > 0U
                ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                      vocab, ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
                      static_cast<std::int32_t>(ngram_spec_max_k), 1, 1)
                : 0ULL;
        const std::uint64_t sample_bytes = std::max({
            ops::sampling_workspace_capacity_bytes(vocab, 1, static_cast<std::int32_t>(concurrency)),
            spec_batch_bytes, spec_ngram_bytes});
        plan.state = state_bytes * concurrency;
        plan.kv_pool = vmm_kv_pool->pool_bytes();
        plan.kv_tokens = vmm_kv_pool->pool_tokens();
        plan.kv_bytes_per_token = vmm_kv_pool->paged_bytes_per_token();
        plan.workspace = forward_bytes + sample_bytes;
        plan.io = io_bytes(concurrency, static_cast<std::uint32_t>(vocab), static_cast<std::uint32_t>(H),
                           head_bytes);
        const std::size_t base_io_bytes = static_cast<std::size_t>(plan.io);
        arena = std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.workspace));
        check_cuda(cudaMalloc(&io, base_io_bytes), "the io allocation");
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
        mask_slots = std::max<std::size_t>(concurrency, 64U);
        d_masks = reinterpret_cast<std::uint32_t*>(cursor);
        cursor += mask_slots * mask_words * sizeof(std::uint32_t);
        check_cuda(cudaMallocHost(&h_masks, mask_slots * mask_words * sizeof(std::uint32_t)),
                   "the host mask buffer allocation");
        align(0);
        dry_stride = 1U + 2U * static_cast<std::size_t>(vocab);
        d_dry_list = reinterpret_cast<std::int32_t*>(cursor);
        cursor += static_cast<std::size_t>(concurrency) * dry_stride * sizeof(std::int32_t);
        check_cuda(cudaMallocHost(&h_dry_list,
                                  static_cast<std::size_t>(concurrency) * dry_stride *
                                      sizeof(std::int32_t)),
                   "the host DRY list buffer allocation");
        dry_breakers_.assign(static_cast<std::size_t>(vocab), 0);
        if (options.tokenizer) {
            static constexpr std::string_view kBreakers[] = {
                "\n", ":", "\"", "*", "+", "-", "/", "(", ")",
                "[",  "]", "{",  "}", "=", ",", ".", ";"};
            for (std::int32_t id = 0; id < vocab; ++id) {
                if (!options.tokenizer->is_valid_token(id)) { continue; }
                if (options.tokenizer->is_special_token(id)) {
                    dry_breakers_[static_cast<std::size_t>(id)] = 1;
                    continue;
                }
                const std::string_view tok_text = options.tokenizer->decode_token_bytes(id);
                for (const auto breaker : kBreakers) {
                    if (tok_text.find(breaker) != std::string_view::npos) {
                        dry_breakers_[static_cast<std::size_t>(id)] = 1;
                        break;
                    }
                }
            }
        }
        decode_graphs.resize(concurrency);
        if (options.use_cuda_graph) {
            for (std::uint32_t i = 0; i < concurrency; ++i) {
                decode_graphs[i] = std::make_unique<execution::DecodeGraph>();
            }
        }
        moe_side.init(256ULL << 20);
        constexpr std::size_t kMaxVerifyToks = 64;
        constexpr std::size_t kCompactCap    = 64;
        check_cuda(cudaMalloc(&d_batch_ids, kMaxVerifyToks * sizeof(TokenId)),
                   "the batch ids allocation");
        check_cuda(cudaMalloc(&d_batch_argmax, kMaxVerifyToks * sizeof(TokenId)),
                   "the batch argmax allocation");
        check_cuda(cudaMalloc(&d_compact_ids, kCompactCap * kMaxVerifyToks * sizeof(std::int32_t)),
                   "the compact head ids allocation");
        check_cuda(cudaMalloc(&d_compact_logits, kCompactCap * kMaxVerifyToks * sizeof(float)),
                   "the compact head logits allocation");
        check_cuda(cudaMalloc(&d_compact_counts, kMaxVerifyToks * sizeof(std::int32_t)),
                   "the compact head counts allocation");
        check_cuda(cudaMalloc(&d_compact_nonfinite, kMaximumConcurrency * sizeof(std::int32_t)),
                   "the compact head nonfinite flag allocation");
        check_cuda(cudaMalloc(&d_compact_masked_top, kMaximumConcurrency * sizeof(std::int32_t)),
                   "the compact head masked-top flag allocation");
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
        if (options.context_cache_enabled) {
            const std::size_t saved_hidden_bytes =
                kMaximumConcurrency * static_cast<std::size_t>(H) * 2U;
            check_cuda(cudaMalloc(&d_lane_saved_hidden, saved_hidden_bytes),
                       "the lane_saved_hidden allocation");
            check_cuda(cudaMemsetAsync(d_lane_saved_hidden, 0, saved_hidden_bytes, stream),
                       "the lane_saved_hidden zero");
            plan.io += saved_hidden_bytes;
        }
        for (auto& g : batch_graphs) { g.shared = &batch_graph_scratch; }
        check_cuda(cudaHostAlloc(&mtp_io_host, sizeof(MtpHostIo), cudaHostAllocDefault),
                   "the pinned host I/O slab allocation");
        prefill_ids_cap = std::max<std::uint32_t>(prefill_chunk, workspace_columns);
        check_cuda(cudaMallocHost(&h_prefill_ids,
                                  2U * static_cast<std::size_t>(prefill_ids_cap) * sizeof(TokenId)),
                   "the pinned prefill ids staging allocation");
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaEventCreateWithFlags(&prefill_ids_upload_done[i], cudaEventDisableTiming),
                       "the prefill ids upload event create");
        }
        if (options.context_cache_enabled || mtp_draft_tokens > 0 || ngram_draft_tokens > 0 ||
            dflash2_draft_tokens > 0) {
            const std::size_t last_hidden_bytes =
                static_cast<std::size_t>(concurrency) * H * 2U;
            check_cuda(cudaMalloc(&last_hiddens, last_hidden_bytes),
                       "the last_hidden allocation");
            check_cuda(cudaMemsetAsync(last_hiddens, 0, last_hidden_bytes, stream),
                       "the last_hidden zero");
            plan.io += last_hidden_bytes;
        }
        if (mtp_draft_tokens > 0 || ngram_draft_tokens > 0 || dflash2_draft_tokens > 0) {
            gdp_replay_records.resize(concurrency);
            init_gdp_replay_records();
            if (ngram_draft_tokens > 15U) {
                plan.state += gdp_replay_record_bytes(text, 64);
            }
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
            check_cuda(cudaMalloc(&d_draft_pos, 8 * kMaximumConcurrency * sizeof(std::int32_t)),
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
            check_cuda(cudaMalloc(&d_spec_extents, 3 * kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec meta allocation");
            d_spec_lengths = d_spec_extents + kMaximumConcurrency;
            d_spec_anchors = d_spec_extents + 2 * kMaximumConcurrency;
            check_cuda(cudaMalloc(&d_spec_counts, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec counts allocation");
            check_cuda(cudaMalloc(&d_spec_accepted, kMaximumConcurrency * sizeof(std::int32_t)),
                       "the spec accepted allocation");
            check_cuda(cudaMalloc(&d_spec_licensed, kMaxVerifyToks * sizeof(std::int32_t)),
                       "the spec licensed allocation");
            check_cuda(cudaMalloc(&d_mtp_tree_rows,
                                  static_cast<std::size_t>(ops::kSpeculativeTreeRowWords) * 4U),
                       "the MTP tree rows allocation");
            check_cuda(cudaMalloc(&d_mtp_tree_masks, 16U * 4U), "the MTP tree masks allocation");
            check_cuda(cudaMalloc(&d_mtp_acc_path, 16U * 4U), "the MTP acc path allocation");
            check_cuda(cudaMalloc(&d_mtp_acc_branch, 4U), "the MTP acc branch allocation");
            check_cuda(cudaMalloc(&d_target_dummy, kMaxVerifyToks * sizeof(std::int32_t)),
                       "the spec target dummy allocation");
            check_cuda(cudaMemsetAsync(d_target_dummy, 0, kMaxVerifyToks * sizeof(std::int32_t), stream),
                       "the spec target dummy zero");
        }
        if (dflash2_draft_tokens > 0U) {
            const auto& dc         = *config.dflash2;
            const std::size_t kv_b = execution::dflash2_sliding_kv_cache_bytes(
                dc, static_cast<std::int32_t>(concurrency));
            if (kv_b > 0U) {
                check_cuda(cudaMalloc(&dflash_kv_base, kv_b), "the DFlash2 sliding KV allocation");
                check_cuda(cudaMemsetAsync(dflash_kv_base, 0, kv_b, stream),
                           "the DFlash2 sliding KV zero");
            }
            dflash_kv_views = execution::dflash2_sliding_kv_cache_views(
                dc, static_cast<std::int32_t>(concurrency), dflash_kv_base);
            for (std::size_t l = 0; l < dc.layers; ++l) {
                if (!dc.layer_is_sliding[l]) {
                    dflash_kv_views[l] = vmm_kv_pool->dflash2_full_layer_view(l);
                }
            }

            const std::int32_t max_w = static_cast<std::int32_t>(dflash2_draft_tokens + 1U);
            const std::size_t ws_b   = execution::DFlash2::workspace_bytes(
                text, dc, static_cast<std::int32_t>(concurrency), max_w,
                static_cast<std::int32_t>(workspace_columns), max_context,
                params.output_head_tiered.has_value() && params.output_head_tiered->valid());
            dflash_work = std::make_unique<DeviceArena>(ws_b);

            dflash_feat_rows = static_cast<std::int32_t>(dc.feature_width(text.hidden_size));
            dflash_feat_cols = dflash2_feature_cols(workspace_columns);
            const std::size_t feat_b =
                static_cast<std::size_t>(dflash_feat_rows) * dflash_feat_cols * sizeof(std::uint16_t);
            check_cuda(cudaMalloc(&dflash_features, feat_b), "the DFlash2 features allocation");
            dflash_sink.layers      = dc.target_layer_ids;
            dflash_sink.destination = dflash_features;

            const DFlash2IoLayout dl = compute_dflash2_io_layout(workspace_columns);
            dflash_ctx_pos_cap      = dl.ctx_pos_cap;
            dflash_ctx_counts_cap   = dl.ctx_counts_cap;
            dflash_off_anchors      = dl.off_anchors;
            dflash_off_frontiers    = dl.off_frontiers;
            dflash_off_valid        = dl.off_valid;
            dflash_off_slots        = dl.off_slots;
            dflash_off_configs      = dl.off_configs;
            dflash_off_tree_extents = dl.off_tree_extents;
            dflash_off_ngram_hints  = dl.off_ngram_hints;
            dflash_off_ngram_mlens  = dl.off_ngram_mlens;
            dflash_off_ctx_counts   = dl.off_ctx_counts;
            dflash_off_ctx_slots    = dl.off_ctx_slots;
            dflash_off_ctx_pos      = dl.off_ctx_pos;
            dflash_off_ids          = dl.off_ids;
            dflash_off_positions    = dl.off_positions;
            dflash_off_drafts       = dl.off_drafts;
            dflash_off_confidence   = dl.off_confidence;
            dflash_off_candidates   = dl.off_candidates;
            dflash_off_proposal_q   = dl.off_proposal_q;
            dflash_off_tree_rows    = dl.off_tree_rows;
            dflash_off_tree_masks   = dl.off_tree_masks;
            dflash_off_tree_valid   = dl.off_tree_valid;
            dflash_off_acc_path     = dl.off_acc_path;
            dflash_off_acc_branch   = dl.off_acc_branch;
            dflash_io_bytes         = dl.total_bytes;
            check_cuda(cudaMalloc(&dflash_io_dev, dflash_io_bytes), "the DFlash2 io allocation");
            check_cuda(cudaMemsetAsync(dflash_io_dev, 0, dflash_io_bytes, stream), "the DFlash2 io zero");
            check_cuda(cudaMallocHost(&dflash_io_host, 2U * dflash_io_bytes), "the DFlash2 pinned io allocation");
            std::memset(dflash_io_host, 0, 2U * dflash_io_bytes);
            for (int i = 0; i < 2; ++i) {
                check_cuda(cudaEventCreateWithFlags(&dflash_ctx_upload_done[i], cudaEventDisableTiming),
                           "the DFlash2 context upload event create");
            }

            dflash2_drafter = std::make_unique<execution::DFlash2>(
                params, dc, device, *dflash_work, dflash_kv_views, max_context);
            plan.state += kv_b;
            plan.workspace += ws_b + feat_b;
            plan.io += dflash_io_bytes;
        }
        check_cuda(cudaMemsetAsync(io, 0, base_io_bytes, stream), "the io zero");
        if (params.has_offloaded_experts) {
            expert_cache = std::make_unique<execution::NemoChonkExpertCache>(
                params, config, options.expert_cache_frames);
        }
        if (prefix_cache_budget_bytes_ > 0U) {
            std::size_t free_now  = 0;
            std::size_t total_now = 0;
            if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
                // Unified memory (DGX Spark GB10): cudaMemGetInfo reports only uncached free pages
                // while model loading fills reclaimable OS file cache; include reclaimable bytes so
                // UMA keeps its full 8 GiB prefix-cache budget (matching vram_budget.cpp).
                const std::uint64_t reclaimable =
                    device.props.integrated ? reclaimable_pool_bytes() : 0ULL;
                const std::uint64_t avail_now =
                    (device.props.integrated && total_now != 0U)
                        ? std::min<std::uint64_t>(static_cast<std::uint64_t>(free_now) + reclaimable,
                                                  static_cast<std::uint64_t>(total_now))
                        : (static_cast<std::uint64_t>(free_now) + reclaimable);
                constexpr std::uint64_t kMinVramSlack = 512ULL << 20;
                const std::uint64_t safe_cap =
                    avail_now > kMinVramSlack ? (avail_now - kMinVramSlack) : 0ULL;
                prefix_cache_budget_bytes_ = static_cast<std::size_t>(
                    std::min<std::uint64_t>(prefix_cache_budget_bytes_, safe_cap));
            } else {
                (void)cudaGetLastError();
            }
            if (prefix_cache_budget_bytes_ > 0U) {
                int mempool_ok = 0;
                if (cudaDeviceGetAttribute(&mempool_ok, cudaDevAttrMemoryPoolsSupported,
                                           device.device) == cudaSuccess &&
                    mempool_ok != 0) {
                    cudaMemPoolProps props{};
                    props.allocType     = cudaMemAllocationTypePinned;
                    props.handleTypes   = cudaMemHandleTypeNone;
                    props.location.type = cudaMemLocationTypeDevice;
                    props.location.id   = device.device;
                    if (cudaMemPoolCreate(&prefix_mem_pool_, &props) == cudaSuccess) {
                        std::uint64_t threshold = static_cast<std::uint64_t>(prefix_cache_budget_bytes_);
                        (void)cudaMemPoolSetAttribute(prefix_mem_pool_,
                                                      cudaMemPoolAttrReleaseThreshold, &threshold);
                    } else {
                        (void)cudaGetLastError();
                        prefix_mem_pool_ = nullptr;
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        check_cuda(cudaEventCreateWithFlags(&prefill_tok0_done, cudaEventDisableTiming),
                   "the prefill tok0 event create");
    }

    ~ProgramImpl() {
        if (stream != nullptr) { (void)cudaStreamSynchronize(stream); }
        for (auto& g : dflash_propose_graphs) {
            if (g.exec != nullptr) {
                (void)cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
        }
        for (auto& g : dflash_context_graphs) {
            if (g.exec != nullptr) {
                (void)cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
        }
        dflash2_drafter.reset();
        expert_cache.reset();
        dflash_work.reset();
        for (int i = 0; i < 2; ++i) {
            if (dflash_ctx_upload_done[i] != nullptr) cudaEventDestroy(dflash_ctx_upload_done[i]);
        }
        if (dflash_io_host != nullptr) cudaFreeHost(dflash_io_host);
        if (dflash_io_dev != nullptr) cudaFree(dflash_io_dev);
        if (dflash_features != nullptr) cudaFree(dflash_features);
        if (dflash_kv_base != nullptr) cudaFree(dflash_kv_base);
        for (auto& lane : lanes) {
            if (lane.vision_emb_buf != nullptr) {
                cudaFree(lane.vision_emb_buf);
                lane.vision_emb_buf = nullptr;
            }
        }
        for (auto& snap : prefix_cache) {
            prefix_raw_free(snap.gdp_buf);
            prefix_raw_free(snap.tail_kv_buf);
            prefix_raw_free(snap.dflash_sliding_buf);
            prefix_raw_free(snap.last_hidden_buf);
        }
        prefix_cache.clear();
        for (auto& blk : kv_blocks) {
            prefix_raw_free(blk.device_buf);
        }
        kv_blocks.clear();
        prefix_cache_bytes_ = 0U;
        if (prefix_mem_pool_ != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaMemPoolTrimTo(prefix_mem_pool_, 0U);
            (void)cudaMemPoolDestroy(prefix_mem_pool_);
            prefix_mem_pool_ = nullptr;
        }
        if (prefill_tok0_done != nullptr) {
            (void)cudaEventDestroy(prefill_tok0_done);
            prefill_tok0_done = nullptr;
        }
        if (d_target_dummy != nullptr) cudaFree(d_target_dummy);
        if (d_spec_licensed != nullptr) cudaFree(d_spec_licensed);
        if (d_mtp_tree_rows != nullptr) cudaFree(d_mtp_tree_rows);
        if (d_mtp_tree_masks != nullptr) cudaFree(d_mtp_tree_masks);
        if (d_mtp_acc_path != nullptr) cudaFree(d_mtp_acc_path);
        if (d_mtp_acc_branch != nullptr) cudaFree(d_mtp_acc_branch);
        if (d_spec_accepted != nullptr) cudaFree(d_spec_accepted);
        if (d_spec_counts != nullptr) cudaFree(d_spec_counts);
        for (int i = 0; i < 2; ++i) {
            if (prefill_ids_upload_done[i] != nullptr) cudaEventDestroy(prefill_ids_upload_done[i]);
        }
        if (h_prefill_ids != nullptr) cudaFreeHost(h_prefill_ids);
        if (mtp_io_host != nullptr) cudaFreeHost(mtp_io_host);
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
        if (d_lane_saved_hidden != nullptr) cudaFree(d_lane_saved_hidden);
        if (d_prefill_carry != nullptr) cudaFree(d_prefill_carry);
        if (d_mtp_h_b != nullptr) cudaFree(d_mtp_h_b);
        if (d_mtp_h_a != nullptr) cudaFree(d_mtp_h_a);
        if (d_batch_hidden != nullptr) cudaFree(d_batch_hidden);
        if (d_draft_grid != nullptr) cudaFree(d_draft_grid);
        if (d_compact_masked_top != nullptr) cudaFree(d_compact_masked_top);
        if (d_compact_nonfinite != nullptr) cudaFree(d_compact_nonfinite);
        if (d_compact_counts != nullptr) cudaFree(d_compact_counts);
        if (d_compact_logits != nullptr) cudaFree(d_compact_logits);
        if (d_compact_ids != nullptr) cudaFree(d_compact_ids);
        if (d_batch_argmax != nullptr) cudaFree(d_batch_argmax);
        if (d_batch_ids != nullptr) cudaFree(d_batch_ids);
        if (d_argmax_out != nullptr) cudaFree(d_argmax_out);
        if (mtp_hiddens != nullptr) cudaFree(mtp_hiddens);
        if (last_hiddens != nullptr) cudaFree(last_hiddens);
        for (void* p : gdp_replay_allocs) {
            if (p != nullptr) cudaFree(p);
        }
        if (h_dry_list != nullptr) cudaFreeHost(h_dry_list);
        if (io != nullptr) cudaFree(io);
        if (h_masks != nullptr) cudaFreeHost(h_masks);
        if (state_base != nullptr) cudaFree(state_base);
        if (vmm_kv_pool) {
            vmm_kv_pool->release_all(stream);
            vmm_kv_pool.reset();
        }
        arena.reset();
    }

    static std::uint64_t gdp_replay_record_bytes(const TextConfig& text,
                                                 std::int32_t window_stride) noexcept {
        std::uint64_t gl = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] == MixerKind::Gdp) { ++gl; }
        }
        if (gl == 0 || window_stride <= 0) { return 0; }
        const auto& gc         = text.gdp;
        const std::uint64_t lt = gl * static_cast<std::uint64_t>(window_stride);
        const std::uint64_t heads = gc.key_heads;
        const std::uint64_t kd    = gc.key_head_dim;
        const std::uint64_t vd    = gc.value_head_dim;
        const std::uint64_t hh    = gc.householder;
        const std::uint64_t qw    = heads * kd;
        const std::uint64_t kw    = heads * hh * kd;
        const std::uint64_t vw    = static_cast<std::uint64_t>(gc.value_heads) * hh * vd;
        return lt * (qw * 2U + kw * 2U + vw * 2U + heads * hh * kd * 4U + vw * 2U +
                     heads * 4U + heads * hh * 4U);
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

        gdp_lane_ptrs.resize(concurrency);
        for (std::uint32_t i = 0; i < concurrency; ++i) {
            auto& rec         = gdp_replay_records[i];
            auto& lp          = gdp_lane_ptrs[i];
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
            lp.d_ssm      = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp ssm_ptrs"));
            lp.d_qc       = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp qc_ptrs"));
            lp.d_kc       = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp kc_ptrs"));
            lp.d_vc       = static_cast<std::uint64_t*>(alloc_dev(gl * 8, "gdp vc_ptrs"));
            rec.d_ssm_ptrs = lp.d_ssm;
            rec.d_qc_ptrs  = lp.d_qc;
            rec.d_kc_ptrs  = lp.d_kc;
            rec.d_vc_ptrs  = lp.d_vc;

            std::vector<std::uint64_t> h_ssm(gl), h_qc(gl), h_kc(gl), h_vc(gl);
            for (std::int32_t g = 0; g < gl; ++g) {
                const auto& ls = states[i].layers[gdp_layer_ids[g]];
                h_ssm[g] = reinterpret_cast<std::uint64_t>(ls.ssm.data);
                h_qc[g]  = reinterpret_cast<std::uint64_t>(ls.q_conv.data);
                h_kc[g]  = reinterpret_cast<std::uint64_t>(ls.k_conv.data);
                h_vc[g]  = reinterpret_cast<std::uint64_t>(ls.v_conv.data);
            }
            check_cuda(cudaMemcpy(lp.d_ssm, h_ssm.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp ssm_ptrs upload");
            check_cuda(cudaMemcpy(lp.d_qc, h_qc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp qc_ptrs upload");
            check_cuda(cudaMemcpy(lp.d_kc, h_kc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp kc_ptrs upload");
            check_cuda(cudaMemcpy(lp.d_vc, h_vc.data(), gl * 8, cudaMemcpyHostToDevice),
                       "gdp vc_ptrs upload");
        }
        if (ngram_draft_tokens > 15U) {
            const std::int32_t ngram_ws = 64;
            auto& rec                   = ngram_gdp_replay;
            rec.gdp_layers              = gl;
            rec.window_stride           = ngram_ws;
            rec.q_width                 = qw;
            rec.k_width                 = kw;
            rec.v_width                 = vw;
            rec.heads                   = heads;
            rec.householder             = hh;
            rec.key_dim                 = kd;
            rec.value_dim               = vd;
            rec.ssm_dtype               = options.fast_paths.fp16_gdn_state
                                              ? DType::FP16
                                              : (options.fast_paths.bf16_gdn_state ? DType::BF16 : DType::FP32);
            const std::size_t lt = static_cast<std::size_t>(gl) * ngram_ws;
            rec.q_in_rec         = static_cast<std::uint16_t*>(alloc_dev(lt * qw * 2, "ngram gdp q_in_rec"));
            rec.k_in_rec         = static_cast<std::uint16_t*>(alloc_dev(lt * kw * 2, "ngram gdp k_in_rec"));
            rec.v_in_rec         = static_cast<std::uint16_t*>(alloc_dev(lt * vw * 2, "ngram gdp v_in_rec"));
            rec.k_norm_rec       = static_cast<float*>(alloc_dev(lt * heads * hh * kd * 4, "ngram gdp k_norm_rec"));
            rec.v_out_rec        = static_cast<std::uint16_t*>(alloc_dev(lt * vw * 2, "ngram gdp v_out_rec"));
            rec.decay_rec        = static_cast<float*>(alloc_dev(lt * heads * 4, "ngram gdp decay_rec"));
            rec.beta_rec         = static_cast<float*>(alloc_dev(lt * heads * hh * 4, "ngram gdp beta_rec"));
            rec.d_ssm_ptrs       = gdp_lane_ptrs[0].d_ssm;
            rec.d_qc_ptrs        = gdp_lane_ptrs[0].d_qc;
            rec.d_kc_ptrs        = gdp_lane_ptrs[0].d_kc;
            rec.d_vc_ptrs        = gdp_lane_ptrs[0].d_vc;
        }
    }

    execution::GdpReplayRecord* bind_gdp_replay_row(std::size_t row, std::uint32_t lane_idx) {
        auto& rec      = gdp_replay_records[row];
        const auto& lp = gdp_lane_ptrs[lane_idx];
        rec.d_ssm_ptrs = lp.d_ssm;
        rec.d_qc_ptrs  = lp.d_qc;
        rec.d_kc_ptrs  = lp.d_kc;
        rec.d_vc_ptrs  = lp.d_vc;
        return &rec;
    }

    execution::GdpReplayRecord* bind_ngram_gdp_replay(std::uint32_t lane_idx) {
        const auto& lp             = gdp_lane_ptrs[lane_idx];
        ngram_gdp_replay.d_ssm_ptrs = lp.d_ssm;
        ngram_gdp_replay.d_qc_ptrs  = lp.d_qc;
        ngram_gdp_replay.d_kc_ptrs  = lp.d_kc;
        ngram_gdp_replay.d_vc_ptrs  = lp.d_vc;
        return &ngram_gdp_replay;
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

    static constexpr std::uint32_t kPrefixBlockToks = 2048;
    static constexpr std::uint32_t kKvSafetyMargin  = 64;
    std::uint32_t max_cached_tokens                 = 32768;
    std::size_t prefix_cache_budget_bytes_          = 0;
    std::size_t prefix_cache_bytes_                 = 0;
    cudaMemPool_t prefix_mem_pool_                  = nullptr;
    cudaEvent_t prefill_tok0_done                   = nullptr;

    cudaError_t prefix_raw_alloc(void** ptr, std::size_t bytes) noexcept {
        if (prefix_mem_pool_ != nullptr) {
            return cudaMallocFromPoolAsync(ptr, bytes, prefix_mem_pool_, stream);
        }
        return cudaMalloc(ptr, bytes);
    }

    void prefix_raw_free(void* ptr) noexcept {
        if (ptr == nullptr) { return; }
        if (prefix_mem_pool_ != nullptr) {
            (void)cudaFreeAsync(ptr, stream);
        } else {
            (void)cudaFree(ptr);
        }
    }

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
        bool is_endpoint                 = false;
        std::uint64_t lru_tick           = 0;
        std::vector<std::uint32_t> block_ids;
        std::uint32_t tail_len           = 0;
        std::uint8_t* gdp_buf            = nullptr;
        std::size_t gdp_cap              = 0;
        std::uint8_t* tail_kv_buf        = nullptr;
        std::size_t tail_kv_cap          = 0;
        std::uint8_t* dflash_sliding_buf = nullptr;
        std::size_t dflash_sliding_cap   = 0;
        std::uint32_t dflash_sliding_len = 0;
        std::uint8_t* last_hidden_buf    = nullptr;
        std::size_t last_hidden_cap      = 0;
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

    std::size_t gdp_snapshot_bytes() const noexcept {
        std::size_t bytes = 0;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            const auto& ls = states[0].layers[l];
            bytes += ls.q_conv.bytes() + ls.k_conv.bytes() + ls.v_conv.bytes() + ls.ssm.bytes();
        }
        return bytes;
    }

    std::size_t kv_range_bytes(std::uint32_t start_col, std::uint32_t count) const noexcept {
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
            (mtp_draft_tokens > 0U && params.mtp.has_value() && states[0].mtp.k_cache.data != nullptr)
                ? static_cast<std::size_t>(m_count) * (2 * kd * 2 + id * ik_e + (fp8_ik ? 4U : 0U))
                : 0;
        std::size_t dflash_bytes = 0;
        if (dflash2_draft_tokens > 0U && config.dflash2.has_value() && !dflash_kv_views.empty()) {
            const auto& dc = *config.dflash2;
            // Only linear full-attention DFlash2 layers live in shared deduplicated prefix blocks;
            // cyclic sliding-window layers are snapshotted per entry via copy_dflash_sliding().
            std::size_t full_layers = 0;
            for (std::size_t l = 0; l < dc.layers && l < dflash_kv_views.size(); ++l) {
                if (!dc.layer_is_sliding[l]) { ++full_layers; }
            }
            dflash_bytes = full_layers * static_cast<std::size_t>(count) *
                           static_cast<std::size_t>(dc.attention.kv_heads) *
                           static_cast<std::size_t>(dc.attention.head_dim) * 4U;
        }
        return dsa_layers * per_layer + mtp_bytes + dflash_bytes;
    }

    std::size_t dflash_sliding_snapshot_bytes(std::uint32_t total_len) const noexcept {
        if (total_len == 0U || dflash2_draft_tokens == 0U || !config.dflash2.has_value() ||
            dflash_kv_views.empty()) {
            return 0U;
        }
        const auto& dc    = *config.dflash2;
        std::size_t bytes = 0U;
        for (std::size_t l = 0; l < dc.layers && l < dflash_kv_views.size(); ++l) {
            if (!dc.layer_is_sliding[l]) { continue; }
            const auto& v          = dflash_kv_views[l];
            const std::uint32_t cn = std::min<std::uint32_t>(total_len, v.capacity);
            bytes += static_cast<std::size_t>(cn) * static_cast<std::size_t>(dc.attention.kv_heads) *
                     static_cast<std::size_t>(dc.attention.head_dim) * 4U;
        }
        return bytes;
    }

    void copy_dflash_sliding(std::uint32_t lane_index, std::uint8_t* buf, std::uint32_t total_len,
                             bool to_state) {
        if (total_len == 0U || buf == nullptr || dflash2_draft_tokens == 0U ||
            !config.dflash2.has_value() || dflash_kv_views.empty()) {
            return;
        }
        const auto& dc       = *config.dflash2;
        const std::size_t d  = dc.attention.head_dim;
        const std::size_t hk = dc.attention.kv_heads;
        std::size_t off      = 0U;
        for (std::size_t l = 0; l < dc.layers && l < dflash_kv_views.size(); ++l) {
            if (!dc.layer_is_sliding[l]) { continue; }
            const auto& v                = dflash_kv_views[l];
            const std::uint32_t cn       = std::min<std::uint32_t>(total_len, v.capacity);
            const std::size_t head_pitch = static_cast<std::size_t>(v.padded_capacity) * d * 2U;
            const std::size_t lane_base  = static_cast<std::size_t>(lane_index) * hk * head_pitch;
            const std::size_t row_b      = static_cast<std::size_t>(cn) * d * 2U;
            for (void* plane : {v.k.data, v.v.data}) {
                auto* lane_p = static_cast<std::uint8_t*>(plane) + lane_base;
                if (to_state) {
                    check_cuda(cudaMemcpy2DAsync(lane_p, head_pitch, buf + off, row_b, row_b, hk,
                                                 cudaMemcpyDeviceToDevice, stream),
                               "prefix dflash2 sliding restore");
                } else {
                    check_cuda(cudaMemcpy2DAsync(buf + off, row_b, lane_p, head_pitch, row_b, hk,
                                                 cudaMemcpyDeviceToDevice, stream),
                               "prefix dflash2 sliding save");
                }
                off += row_b * hk;
            }
        }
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
        if (mtp_draft_tokens > 0U && params.mtp.has_value() && st.mtp.k_cache.data != nullptr &&
            m_count > 0) {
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
        if (dflash2_draft_tokens > 0U && config.dflash2.has_value() && !dflash_kv_views.empty()) {
            const auto& dc       = *config.dflash2;
            const std::size_t d  = dc.attention.head_dim;
            const std::size_t hk = dc.attention.kv_heads;
            for (std::size_t l = 0; l < dflash_kv_views.size(); ++l) {
                if (dc.layer_is_sliding[l]) { continue; }
                const auto& v                = dflash_kv_views[l];
                const std::size_t head_pitch = static_cast<std::size_t>(v.padded_capacity) * d * 2U;
                const std::size_t lane_base  = static_cast<std::size_t>(lane_index) * hk * head_pitch;
                const std::size_t row_b      = static_cast<std::size_t>(count) * d * 2U;
                for (void* plane : {v.k.data, v.v.data}) {
                    auto* lane_p = static_cast<std::uint8_t*>(plane) + lane_base;
                    // Use per-head 1D copies instead of cudaMemcpy2DAsync: full-attention DFlash2
                    // planes are VMM-backed with unmapped VA holes between heads beyond the
                    // mapped frontier, and pitches reach 256 MiB at 1M context.
                    for (std::size_t h = 0; h < hk; ++h) {
                        auto* head_p = lane_p + h * head_pitch + static_cast<std::size_t>(start_col) * d * 2U;
                        auto* buf_p  = buf + koff + h * row_b;
                        if (to_state) {
                            check_cuda(cudaMemcpyAsync(head_p, buf_p, row_b, cudaMemcpyDeviceToDevice, stream),
                                       "prefix dflash2 full kv restore");
                        } else {
                            check_cuda(cudaMemcpyAsync(buf_p, head_p, row_b, cudaMemcpyDeviceToDevice, stream),
                                       "prefix dflash2 full kv save");
                        }
                    }
                    koff += row_b * hk;
                }
            }
        }
    }

    void free_snapshot_buffers(PrefixSnapshot& s) noexcept {
        if (s.gdp_buf != nullptr) {
            prefix_raw_free(s.gdp_buf);
            s.gdp_buf = nullptr;
            prefix_cache_bytes_ = prefix_cache_bytes_ >= s.gdp_cap ? prefix_cache_bytes_ - s.gdp_cap : 0U;
            s.gdp_cap = 0U;
        }
        if (s.tail_kv_buf != nullptr) {
            prefix_raw_free(s.tail_kv_buf);
            s.tail_kv_buf = nullptr;
            prefix_cache_bytes_ = prefix_cache_bytes_ >= s.tail_kv_cap ? prefix_cache_bytes_ - s.tail_kv_cap : 0U;
            s.tail_kv_cap = 0U;
        }
        if (s.dflash_sliding_buf != nullptr) {
            prefix_raw_free(s.dflash_sliding_buf);
            s.dflash_sliding_buf = nullptr;
            prefix_cache_bytes_ =
                prefix_cache_bytes_ >= s.dflash_sliding_cap ? prefix_cache_bytes_ - s.dflash_sliding_cap : 0U;
            s.dflash_sliding_cap = 0U;
        }
        s.dflash_sliding_len = 0U;
        if (s.last_hidden_buf != nullptr) {
            prefix_raw_free(s.last_hidden_buf);
            s.last_hidden_buf = nullptr;
            prefix_cache_bytes_ =
                prefix_cache_bytes_ >= s.last_hidden_cap ? prefix_cache_bytes_ - s.last_hidden_cap : 0U;
            s.last_hidden_cap = 0U;
        }
    }

    void release_snapshot_blocks(PrefixSnapshot& s) noexcept {
        for (std::uint32_t bid : s.block_ids) {
            if (bid < kv_blocks.size() && kv_blocks[bid].ref_count > 0) {
                kv_blocks[bid].ref_count -= 1;
            }
        }
        s.block_ids.clear();
        s.tail_len = 0;
    }

    void free_block_buffer(PrefixKvBlock& b) noexcept {
        if (b.device_buf != nullptr) {
            prefix_raw_free(b.device_buf);
            b.device_buf = nullptr;
            prefix_cache_bytes_ =
                prefix_cache_bytes_ >= b.device_cap ? prefix_cache_bytes_ - b.device_cap : 0U;
            b.device_cap = 0U;
        }
        b.valid = false;
        b.tokens.clear();
        b.key_hash    = 0;
        b.prev_hash   = 0;
        b.block_index = 0;
        b.lru_tick    = 0;
    }

    void free_unused_kv_blocks_until(std::size_t extra_bytes, bool& synced) noexcept {
        while (prefix_cache_bytes_ + extra_bytes > prefix_cache_budget_bytes_) {
            std::size_t oldest_blk    = kv_blocks.size();
            std::uint64_t oldest_tick = UINT64_MAX;
            for (std::size_t i = 0; i < kv_blocks.size(); ++i) {
                if (kv_blocks[i].valid && kv_blocks[i].ref_count == 0U &&
                    kv_blocks[i].device_buf != nullptr && kv_blocks[i].lru_tick < oldest_tick) {
                    oldest_tick = kv_blocks[i].lru_tick;
                    oldest_blk  = i;
                }
            }
            if (oldest_blk >= kv_blocks.size()) { break; }
            if (!synced && prefix_mem_pool_ == nullptr) {
                sync_stream_noexcept(/*resume_submit_after=*/true);
                synced = true;
            }
            free_block_buffer(kv_blocks[oldest_blk]);
            prefix_stats_.evicted_blocks += 1;
        }
    }

    void evict_snapshot_index(std::size_t snap_idx, bool free_buffers = false) noexcept {
        if (snap_idx >= prefix_cache.size()) return;
        release_snapshot_blocks(prefix_cache[snap_idx]);
        if (free_buffers) {
            if (prefix_mem_pool_ == nullptr) { sync_stream_noexcept(); }
            free_snapshot_buffers(prefix_cache[snap_idx]);
            for (auto& b : kv_blocks) {
                if (b.valid && b.ref_count == 0U && b.device_buf != nullptr) {
                    free_block_buffer(b);
                    prefix_stats_.evicted_blocks += 1;
                }
            }
            if (prefix_mem_pool_ != nullptr) {
                // `cudaFreeAsync` keeps freed memory cached inside `prefix_mem_pool_` up to its
                // release threshold; explicitly synchronize and trim so `reclaim()` returns
                // physical memory back to CUDA/OS.
                sync_stream_noexcept();
                (void)cudaMemPoolTrimTo(prefix_mem_pool_, 0U);
            }
        }
        prefix_cache[snap_idx].tokens.clear();
        prefix_cache[snap_idx].image_tags.clear();
        prefix_cache[snap_idx].is_endpoint = false;
        prefix_cache[snap_idx].lru_tick    = 0;
        ++prefix_cache_epoch_;
    }

    bool ensure_prefix_budget_for(std::size_t extra_bytes, std::size_t skip_snap_idx) noexcept {
        if (extra_bytes > prefix_cache_budget_bytes_) { return false; }
        bool synced = false;
        free_unused_kv_blocks_until(extra_bytes, synced);
        while (prefix_cache_bytes_ + extra_bytes > prefix_cache_budget_bytes_) {
            std::size_t oldest_idx    = prefix_cache.size();
            std::uint64_t oldest_tick = UINT64_MAX;
            for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
                if (i == skip_snap_idx || prefix_cache[i].tokens.empty()) { continue; }
                if (prefix_cache[i].lru_tick < oldest_tick) {
                    oldest_tick = prefix_cache[i].lru_tick;
                    oldest_idx  = i;
                }
            }
            if (oldest_idx >= prefix_cache.size()) { break; }
            if (!synced && prefix_mem_pool_ == nullptr) {
                sync_stream_noexcept(/*resume_submit_after=*/true);
                synced = true;
            }
            release_snapshot_blocks(prefix_cache[oldest_idx]);
            free_snapshot_buffers(prefix_cache[oldest_idx]);
            prefix_cache[oldest_idx].tokens.clear();
            prefix_cache[oldest_idx].image_tags.clear();
            prefix_cache[oldest_idx].is_endpoint = false;
            prefix_cache[oldest_idx].lru_tick    = 0;
            ++prefix_cache_epoch_;
            free_unused_kv_blocks_until(extra_bytes, synced);
        }
        return prefix_cache_bytes_ + extra_bytes <= prefix_cache_budget_bytes_;
    }

    std::uint32_t find_kv_block(std::uint32_t block_index, std::uint64_t key_hash,
                                std::uint64_t prev_hash, const TokenId* block_toks) const noexcept {
        for (std::uint32_t i = 0; i < kv_blocks.size(); ++i) {
            const auto& b = kv_blocks[i];
            if (b.valid && b.block_index == block_index && b.key_hash == key_hash &&
                b.prev_hash == prev_hash && b.tokens.size() == kPrefixBlockToks &&
                std::equal(b.tokens.begin(), b.tokens.end(), block_toks)) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    std::uint32_t allocate_kv_block_slot(std::uint32_t lane_index, std::uint32_t block_index,
                                         std::uint64_t key_hash, std::uint64_t prev_hash,
                                         const TokenId* block_toks,
                                         const PrefixSnapshot* keep = nullptr) {
        std::uint32_t slot = UINT32_MAX;
        for (std::uint32_t i = 0; i < kv_blocks.size(); ++i) {
            if (!kv_blocks[i].valid && kv_blocks[i].ref_count == 0U &&
                kv_blocks[i].device_buf == nullptr) {
                slot = i;
                break;
            }
        }
        if (slot == UINT32_MAX) {
            slot = static_cast<std::uint32_t>(kv_blocks.size());
            kv_blocks.emplace_back();
        }
        auto& b                       = kv_blocks[slot];
        const std::uint32_t start_col = block_index * kPrefixBlockToks;
        const std::size_t need        = kv_range_bytes(start_col, kPrefixBlockToks);
        void* raw_buf                 = nullptr;
        if (!try_prefix_cuda_malloc(&raw_buf, need, keep)) { return UINT32_MAX; }
        b.device_buf = static_cast<std::uint8_t*>(raw_buf);
        b.device_cap = need;
        prefix_cache_bytes_ += need;
        copy_kv_range(lane_index, b.device_buf, start_col, kPrefixBlockToks, /*to_state=*/false);
        b.valid       = true;
        b.key_hash    = key_hash;
        b.prev_hash   = prev_hash;
        b.block_index = block_index;
        b.ref_count   = 1U;
        b.lru_tick    = ++prefix_lru_clock;
        b.tokens.assign(block_toks, block_toks + kPrefixBlockToks);
        prefix_stats_.blocks_inserted += 1;
        return slot;
    }

    bool try_prefix_cuda_malloc(void** ptr, std::size_t bytes, const PrefixSnapshot* keep = nullptr) {
        if (bytes == 0) {
            *ptr = nullptr;
            return true;
        }
        if (prefix_raw_alloc(ptr, bytes) == cudaSuccess) { return true; }
        (void)cudaGetLastError();
        bool synced = false;
        const auto sync_once = [&]() {
            if (!synced && prefix_mem_pool_ == nullptr) {
                sync_stream_noexcept(/*resume_submit_after=*/true);
                synced = true;
            }
        };
        const auto try_alloc_or_trim = [&]() -> bool {
            if (prefix_raw_alloc(ptr, bytes) == cudaSuccess) { return true; }
            (void)cudaGetLastError();
            if (prefix_mem_pool_ != nullptr) {
                sync_stream_noexcept(/*resume_submit_after=*/true);
                (void)cudaMemPoolTrimTo(prefix_mem_pool_, 0U);
                if (prefix_raw_alloc(ptr, bytes) == cudaSuccess) { return true; }
                (void)cudaGetLastError();
            }
            return false;
        };
        const auto free_unreferenced_blocks = [&]() {
            for (auto& blk : kv_blocks) {
                if (blk.ref_count == 0U && blk.device_buf != nullptr) {
                    sync_once();
                    const bool was_valid = blk.valid;
                    free_block_buffer(blk);
                    if (was_valid) { prefix_stats_.evicted_blocks += 1; }
                }
            }
        };
        free_unreferenced_blocks();
        if (try_alloc_or_trim()) { return true; }
        while (true) {
            std::size_t oldest_idx    = prefix_cache.size();
            std::uint64_t oldest_tick = UINT64_MAX;
            for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
                if (&prefix_cache[i] == keep) continue;
                const bool has_mem = !prefix_cache[i].tokens.empty() ||
                                     prefix_cache[i].gdp_buf != nullptr ||
                                     prefix_cache[i].tail_kv_buf != nullptr ||
                                     prefix_cache[i].dflash_sliding_buf != nullptr ||
                                     prefix_cache[i].last_hidden_buf != nullptr;
                if (has_mem && prefix_cache[i].lru_tick < oldest_tick) {
                    oldest_tick = prefix_cache[i].lru_tick;
                    oldest_idx  = i;
                }
            }
            if (oldest_idx == prefix_cache.size()) { break; }
            sync_once();
            auto& victim = prefix_cache[oldest_idx];
            release_snapshot_blocks(victim);
            free_snapshot_buffers(victim);
            victim.tokens.clear();
            victim.image_tags.clear();
            victim.is_endpoint = false;
            victim.lru_tick    = 0;
            ++prefix_cache_epoch_;
            free_unreferenced_blocks();
            if (try_alloc_or_trim()) { return true; }
        }
        return false;
    }

    void save_prefix_snapshot(std::uint32_t lane_index, const std::vector<TokenId>& toks,
                              const std::uint8_t* last_h_ptr, bool is_endpoint) {
        if (!options.context_cache_enabled || prefix_cache_budget_bytes_ == 0U) return;
        if (lanes[lane_index].options && !lanes[lane_index].options->allow_prefix_reuse) return;
        const std::uint32_t len = static_cast<std::uint32_t>(toks.size());
        if (len == 0 || len > max_cached_tokens || last_h_ptr == nullptr) return;
        const auto& lane_tags = lanes[lane_index].image_tags;
        if (tags_cut_mid_image(lane_tags, len)) return;
        const std::vector<ImageTag> prefix_tags = tags_for_prefix(lane_tags, len);
        // Reuse existing exact-match slot if present (zero KV copy!).
        for (auto& s : prefix_cache) {
            if (s.tokens == toks && s.image_tags == prefix_tags) {
                s.lru_tick    = ++prefix_lru_clock;
                s.is_endpoint = s.is_endpoint || is_endpoint;
                for (std::uint32_t bid : s.block_ids) {
                    if (bid < kv_blocks.size()) kv_blocks[bid].lru_tick = s.lru_tick;
                }
                return;
            }
        }
        if (!is_endpoint && !options.fast_paths.free_cache_resume &&
            (len % kPrefixBlockToks) != 0U) {
            return;
        }

        // Compute block hashes and pin any already-cached blocks before checking budget / evicting.
        const std::uint32_t num_blocks = len / kPrefixBlockToks;
        const std::uint32_t tail_len   = len % kPrefixBlockToks;
        struct BlockPlan {
            std::uint32_t existing = UINT32_MAX;
            std::uint64_t key_hash = 0;
            std::uint64_t prev_h   = 0;
            std::size_t bytes      = 0;
        };
        std::vector<BlockPlan> block_plans(num_blocks);
        std::vector<std::uint32_t> pinned_hits;
        std::size_t hit_block_bytes = 0U;
        std::size_t new_block_bytes = 0U;
        std::uint64_t rolling_hash  = 0xCBF29CE484222325ULL;
        for (std::uint32_t b = 0; b < num_blocks; ++b) {
            const std::uint64_t prev_h = rolling_hash;
            rolling_hash = hash_block_step(prev_h, b, toks.data() + b * kPrefixBlockToks,
                                           kPrefixBlockToks, prefix_tags);
            const std::uint32_t hit =
                find_kv_block(b, rolling_hash, prev_h, toks.data() + b * kPrefixBlockToks);
            block_plans[b] = BlockPlan{hit, rolling_hash, prev_h,
                                       kv_range_bytes(b * kPrefixBlockToks, kPrefixBlockToks)};
            if (hit != UINT32_MAX) {
                kv_blocks[hit].ref_count += 1U;
                pinned_hits.push_back(hit);
                hit_block_bytes += block_plans[b].bytes;
            } else {
                new_block_bytes += block_plans[b].bytes;
            }
        }
        const auto unpin_hits = [&]() {
            for (std::uint32_t bid : pinned_hits) {
                if (bid < kv_blocks.size() && kv_blocks[bid].ref_count > 0U) {
                    kv_blocks[bid].ref_count -= 1U;
                }
            }
            pinned_hits.clear();
        };

        const std::size_t gb = gdp_snapshot_bytes();
        const std::size_t tb = kv_range_bytes(num_blocks * kPrefixBlockToks, tail_len);
        const std::size_t sb = dflash_sliding_snapshot_bytes(len);
        const std::size_t hb = static_cast<std::size_t>(H) * 2U;
        const std::size_t snap_bytes = new_block_bytes + gb + tb + sb + hb;
        // Pinned hit blocks remain resident during ensure_prefix_budget_for(); reject before
        // evicting any live snapshot if the total resident footprint cannot fit in budget.
        if (hit_block_bytes + snap_bytes > prefix_cache_budget_bytes_) {
            unpin_hits();
            return;
        }

        // Find a free slot or recycle the oldest slot if at kMaxPrefixEntries.
        std::size_t target_idx = prefix_cache.size();
        for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
            if (prefix_cache[i].tokens.empty()) {
                target_idx = i;
                break;
            }
        }
        if (target_idx == prefix_cache.size()) {
            if (prefix_cache.size() >= kMaxPrefixEntries) {
                std::size_t oldest_idx    = 0U;
                std::uint64_t oldest_tick = UINT64_MAX;
                for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
                    if (prefix_cache[i].lru_tick < oldest_tick) {
                        oldest_tick = prefix_cache[i].lru_tick;
                        oldest_idx  = i;
                    }
                }
                target_idx = oldest_idx;
            } else {
                prefix_cache.emplace_back();
                target_idx = prefix_cache.size() - 1U;
            }
        }

        PrefixSnapshot& target = prefix_cache[target_idx];
        if (!target.tokens.empty() || target.gdp_buf != nullptr || target.tail_kv_buf != nullptr ||
            target.dflash_sliding_buf != nullptr || target.last_hidden_buf != nullptr) {
            const bool evicted_live = !target.tokens.empty();
            if (prefix_mem_pool_ == nullptr) { sync_stream_noexcept(/*resume_submit_after=*/true); }
            release_snapshot_blocks(target);
            free_snapshot_buffers(target);
            target.tokens.clear();
            target.image_tags.clear();
            target.is_endpoint = false;
            target.lru_tick    = 0;
            if (evicted_live) { ++prefix_cache_epoch_; }
        }

        if (!ensure_prefix_budget_for(snap_bytes, target_idx)) {
            unpin_hits();
            return;
        }

        std::vector<std::uint32_t> new_blocks;
        std::vector<std::uint32_t> newly_allocated_blocks;
        new_blocks.reserve(num_blocks);
        newly_allocated_blocks.reserve(num_blocks);
        const auto rollback_failed_snapshot = [&]() {
            if (!newly_allocated_blocks.empty() && prefix_mem_pool_ == nullptr) {
                sync_stream_noexcept(/*resume_submit_after=*/true);
            }
            unpin_hits();
            for (std::uint32_t bid : newly_allocated_blocks) {
                if (bid < kv_blocks.size()) {
                    kv_blocks[bid].ref_count = 0U;
                    free_block_buffer(kv_blocks[bid]);
                }
            }
            free_snapshot_buffers(target);
            target.tokens.clear();
            target.image_tags.clear();
            target.is_endpoint = false;
            target.lru_tick    = 0;
            if (!is_endpoint) { prefix_stats_.taps_skipped += 1; }
        };

        for (std::uint32_t b = 0; b < num_blocks; ++b) {
            const auto& bp = block_plans[b];
            if (bp.existing != UINT32_MAX) {
                kv_blocks[bp.existing].lru_tick = ++prefix_lru_clock;
                prefix_stats_.blocks_reattached += 1;
                new_blocks.push_back(bp.existing);
            } else {
                const std::uint32_t bid = allocate_kv_block_slot(
                    lane_index, b, bp.key_hash, bp.prev_h, toks.data() + b * kPrefixBlockToks,
                    &target);
                if (bid == UINT32_MAX) {
                    rollback_failed_snapshot();
                    return;
                }
                new_blocks.push_back(bid);
                newly_allocated_blocks.push_back(bid);
            }
        }

        const auto alloc_snap_buf = [&](std::uint8_t*& dst, std::size_t& cap,
                                        std::size_t bytes) -> bool {
            if (bytes == 0U) { return true; }
            void* raw = nullptr;
            if (!try_prefix_cuda_malloc(&raw, bytes, &target)) { return false; }
            dst = static_cast<std::uint8_t*>(raw);
            cap = bytes;
            prefix_cache_bytes_ += bytes;
            return true;
        };

        if (!alloc_snap_buf(target.gdp_buf, target.gdp_cap, gb) ||
            !alloc_snap_buf(target.tail_kv_buf, target.tail_kv_cap, tb) ||
            !alloc_snap_buf(target.dflash_sliding_buf, target.dflash_sliding_cap, sb) ||
            !alloc_snap_buf(target.last_hidden_buf, target.last_hidden_cap, hb)) {
            rollback_failed_snapshot();
            return;
        }
        // Ownership of pinned hits transferred to target.block_ids.
        pinned_hits.clear();

        target.tokens             = toks;
        target.image_tags         = prefix_tags;
        target.is_endpoint        = is_endpoint;
        target.lru_tick           = ++prefix_lru_clock;
        target.block_ids          = std::move(new_blocks);
        target.tail_len           = tail_len;
        target.dflash_sliding_len = sb > 0U ? len : 0U;

        auto& st         = states[lane_index];
        std::size_t goff = 0U;
        for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
            if (text.layer_types[l] != MixerKind::Gdp) continue;
            auto& ls = st.layers[l];
            for (const Tensor* t : {&ls.q_conv, &ls.k_conv, &ls.v_conv, &ls.ssm}) {
                const std::size_t b = t->bytes();
                check_cuda(cudaMemcpyAsync(target.gdp_buf + goff, t->data, b,
                                           cudaMemcpyDeviceToDevice, stream),
                           "prefix gdp save");
                goff += b;
            }
        }
        if (tail_len > 0U) {
            copy_kv_range(lane_index, target.tail_kv_buf, num_blocks * kPrefixBlockToks, tail_len,
                          /*to_state=*/false);
        }
        if (sb > 0U) {
            copy_dflash_sliding(lane_index, target.dflash_sliding_buf, len, /*to_state=*/false);
        }
        check_cuda(cudaMemcpyAsync(target.last_hidden_buf, last_h_ptr, hb,
                                   cudaMemcpyDeviceToDevice, stream),
                   "prefix hidden save");
        if (is_endpoint) {
            prefix_stats_.endpoints_created += 1;
        } else {
            prefix_stats_.taps_created += 1;
        }
        ++prefix_cache_epoch_;
    }

    bool restore_prefix_snapshot(std::uint32_t lane_index, PrefixSnapshot& snap) {
        const std::uint32_t len = static_cast<std::uint32_t>(snap.tokens.size());
        if (vmm_kv_pool && !vmm_kv_pool->ensure_lane_mapped(lane_index, kv_target_for_span(len), stream)) {
            return false;
        }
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
        if (snap.dflash_sliding_buf != nullptr && snap.dflash_sliding_len > 0U) {
            copy_dflash_sliding(lane_index, snap.dflash_sliding_buf, snap.dflash_sliding_len,
                                /*to_state=*/true);
        }
        st.position            = static_cast<std::int32_t>(len);
        st.mtp_position        = len > 0 ? static_cast<std::int32_t>(len - 1) : 0;
        lanes[lane_index].pos  = st.position;
        st.invalidate_indexer_cache();
        if (snap.last_hidden_buf != nullptr && d_lane_saved_hidden != nullptr) {
            std::uint8_t* dst = d_lane_saved_hidden + static_cast<std::size_t>(lane_index) * H * 2;
            check_cuda(cudaMemcpyAsync(dst, snap.last_hidden_buf, static_cast<std::size_t>(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "the lane saved_prefix_hidden copy");
            lanes[lane_index].saved_prefix_hidden = dst;
        } else {
            lanes[lane_index].saved_prefix_hidden = nullptr;
        }
        prefix_stats_.snapshot_hits += 1;
        prefix_stats_.reused_tokens += len;
        return true;
    }

    struct Lane {
        bool bound = false;
        std::uint64_t epoch = 0;
        std::vector<TokenId> prompt;
        std::vector<std::vector<TokenId>> listings;
        std::vector<TokenId> history_tokens;
        std::vector<TokenId> dry_prompt_prefix;
        std::vector<PreparedVisionImage> images;
        std::vector<ImageTag> image_tags;
        std::vector<std::uint32_t> tap_frontiers;
        std::uint8_t* vision_emb_buf = nullptr;
        std::size_t vision_emb_cap   = 0;
        std::vector<std::uint32_t> vision_emb_offsets;
        std::vector<std::uint8_t> vision_img_encoded;
        bool vision_layout_ready = false;
        bool vision_encoded      = false;
        // What this binding restored; `begin` is what the request's first binding reported.
        std::uint32_t reused_tokens = 0;
        PrefixReusePath reuse_path  = PrefixReusePath::Root;
        runtime::BeginSummary begin;
        const std::uint8_t* saved_prefix_hidden = nullptr;
        std::uint32_t prefill_cursor = 0;
        bool prefill_have_carry = false;
        bool decode_ready = false;
        bool replaying = false;
        bool last_mask_tight = false;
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
        std::uint32_t step_budget = 0;
        std::optional<runtime::ResolvedExecutionOptions> options;
        std::int32_t round_start = 0;  // the position the open pending round consumed from
        std::uint32_t round_count = 0; // the tokens the open pending round produced
        std::uint64_t speculative_rounds = 0;
        std::uint64_t speculative_drafted = 0;
        std::uint64_t speculative_accepted = 0;
        std::uint64_t speculative_fallbacks = 0;
        std::uint64_t tree_rounds = 0;
        std::uint64_t tree_side_rounds = 0;
        std::uint64_t tree_side_accepted_tokens = 0;
        std::uint64_t ngram_rounds = 0;
        std::uint64_t ngram_drafted = 0;
        std::uint64_t ngram_accepted = 0;
        std::unique_ptr<models::qwen3_5::detail::NgramProposer> ngram;
        bool ngram_ingested = false;
        bool in_thinking    = false;
        std::size_t think_start_index = 0;
        NgramAdaptiveState ngram_adaptive;
        std::array<std::uint64_t, 15> speculative_accepted_at{};
        std::array<std::uint64_t, 15> speculative_full_rounds_by_length{};
        MtpCondAccept mtp_accept;
        // Sampled MTP draft-confidence lookup calibrated for GB10 stochastic rejection sampling:
        // maps per-step top-1 draft log-probability to expected stochastic acceptance so a single
        // mid-round sync after d=1 decides cleanly between K=2 and K=3 without aborting d=0.
        struct MtpCumGate {
            static constexpr std::array<float, 7> kEdges = {
                -1.20397280F, -0.693147181F, -0.356674944F, -0.223143551F,
                -0.105360516F, -0.0512932944F, -0.0100503359F};
            static constexpr std::array<float, 8> kSampledRates = {
                0.38F, 0.52F, 0.64F, 0.72F, 0.78F, 0.84F, 0.90F, 0.97F};
            static constexpr float kSampledPairThreshold = 0.26F;

            [[nodiscard]] static float sampled_rate_for(float lp) noexcept {
                for (std::size_t i = 0; i < kEdges.size(); ++i) {
                    if (lp < kEdges[i]) { return kSampledRates[i]; }
                }
                return kSampledRates.back();
            }
        };
        runtime::speculative::DraftCalibration dflash_cal;
        bool dflash_cal_inited = false;
        std::uint32_t dflash_auto_rounds = 0;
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
    std::uint32_t dflash2_draft_tokens = 0;
    std::uint32_t ngram_draft_tokens = 0, ngram_min_match = 12;
    std::uint8_t* dflash_kv_base = nullptr;
    std::vector<CyclicKVCacheLayerView> dflash_kv_views;
    std::unique_ptr<DeviceArena> dflash_work;
    std::unique_ptr<execution::DFlash2> dflash2_drafter;
    std::unique_ptr<execution::NemoChonkExpertCache> expert_cache;
    std::uint16_t* dflash_features = nullptr;
    std::int32_t dflash_feat_rows  = 0;
    std::uint32_t dflash_feat_cols = 0;
    execution::DFlashFeatureSink dflash_sink{};
    std::uint32_t dflash_ctx_pos_cap    = 0;
    std::uint32_t dflash_ctx_counts_cap = 0;
    cudaEvent_t dflash_ctx_upload_done[2]{nullptr, nullptr};
    bool dflash_ctx_upload_pending[2]{false, false};
    int dflash_ctx_buf                  = 0;
    std::uint8_t* dflash_io_dev         = nullptr;
    std::uint8_t* dflash_io_host = nullptr;
    std::size_t dflash_io_bytes  = 0;
    std::size_t dflash_off_anchors = 0, dflash_off_frontiers = 0, dflash_off_valid = 0,
                dflash_off_slots = 0, dflash_off_configs = 0, dflash_off_tree_extents = 0,
                dflash_off_ngram_hints = 0, dflash_off_ngram_mlens = 0,
                dflash_off_ctx_counts = 0, dflash_off_ctx_slots = 0, dflash_off_ctx_pos = 0,
                dflash_off_ids = 0, dflash_off_positions = 0, dflash_off_drafts = 0,
                dflash_off_confidence = 0, dflash_off_candidates = 0, dflash_off_proposal_q = 0,
                dflash_off_tree_rows = 0, dflash_off_tree_masks = 0, dflash_off_tree_valid = 0,
                dflash_off_acc_path = 0, dflash_off_acc_branch = 0;
    struct DFlashProposeGraph {
        cudaGraphExec_t exec     = nullptr;
        std::int32_t batch       = 0;
        std::int32_t width       = 0;
        std::int32_t tree_nodes  = 0;
        std::int32_t tree_paths  = 0;
        bool tree_transport      = false;
        std::uint32_t ctx_bucket = 0;
        bool warmed              = false;
        std::uint64_t lru_tick   = 0;
    };
    struct DFlashContextGraph {
        cudaGraphExec_t exec   = nullptr;
        std::int32_t batch     = 0;
        std::int32_t width     = 0;
        std::uint32_t min_c    = 0;
        std::uint32_t max_c    = 0;
        const void* feat_ptr   = nullptr;
        bool warmed            = false;
        std::uint64_t lru_tick = 0;
    };
    std::array<DFlashProposeGraph, 24> dflash_propose_graphs;
    std::array<DFlashContextGraph, 24> dflash_context_graphs;
    struct GdpLanePtrs {
        std::uint64_t* d_ssm = nullptr;
        std::uint64_t* d_qc  = nullptr;
        std::uint64_t* d_kc  = nullptr;
        std::uint64_t* d_vc  = nullptr;
    };
    std::vector<execution::GdpReplayRecord> gdp_replay_records;
    execution::GdpReplayRecord ngram_gdp_replay;
    std::vector<GdpLanePtrs> gdp_lane_ptrs;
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
    std::int32_t* d_compact_ids = nullptr;
    float* d_compact_logits = nullptr;
    std::int32_t* d_compact_counts = nullptr;
    std::int32_t* d_compact_nonfinite = nullptr;
    std::int32_t* d_compact_masked_top = nullptr;
    TokenId* d_draft_grid = nullptr;
    std::uint8_t* d_batch_hidden = nullptr;
    std::uint8_t* d_mtp_h_a = nullptr;
    std::uint8_t* d_mtp_h_b = nullptr;
    std::uint8_t* d_prefill_carry = nullptr;
    std::uint8_t* d_lane_saved_hidden = nullptr;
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
    struct alignas(64) MtpHostIo {
        TokenId h_init[kMaximumConcurrency]{};
        ops::SamplingConfig batch_cfgs[kMaximumConcurrency]{};
        std::int32_t h_pos[8 * kMaximumConcurrency]{};
        std::int32_t h_spec_meta[3 * kMaximumConcurrency]{};
        float step_lp = 0.0F;
        float step_lps_io[8]{};
        std::int32_t compact_nonfinite[kMaximumConcurrency]{};
        std::int32_t compact_masked_top[kMaximumConcurrency]{};
        TokenId scalar_tok = 0;
        std::int32_t count_tmp = 0;
        TokenId h_inputs[64]{};
        TokenId h_targets[64]{};
        TokenId h_verify_ids[64]{};
        TokenId h_licensed[64]{};
        std::int32_t h_counts[kMaximumConcurrency]{};
        TokenId h_refresh_ids[64]{};
        std::int32_t h_refresh_cols[64]{};
    };
    MtpHostIo* mtp_io_host = nullptr;
    TokenId* h_prefill_ids = nullptr;
    std::uint32_t prefill_ids_cap = 0;
    int prefill_ids_buf = 0;
    cudaEvent_t prefill_ids_upload_done[2]{nullptr, nullptr};
    bool prefill_ids_upload_pending[2]{false, false};
    runtime::ExecutionTimingRecorder* active_timing = nullptr;

    struct TimingScope {
        ProgramImpl& self;
        runtime::ExecutionTimingRecorder* prev = nullptr;
        TimingScope(ProgramImpl& s, runtime::ExecutionTimingRecorder* cur) noexcept
            : self(s), prev(s.active_timing) {
            self.active_timing = cur;
        }
        ~TimingScope() noexcept { self.active_timing = prev; }
    };

    void clear_upload_pending() noexcept {
        prefill_ids_upload_pending[0] = false;
        prefill_ids_upload_pending[1] = false;
        dflash_ctx_upload_pending[0]  = false;
        dflash_ctx_upload_pending[1]  = false;
    }

    void sync_stream(const char* what, bool constraint_wait = false) {
        if (active_timing != nullptr) {
            if (constraint_wait) {
                active_timing->begin_constraint_wait();
            } else {
                active_timing->begin_wait();
            }
        }
        const cudaError_t status = cudaStreamSynchronize(stream);
        if (status == cudaSuccess) { clear_upload_pending(); }
        if (active_timing != nullptr) {
            if (constraint_wait) {
                active_timing->end_constraint_wait();
            } else {
                active_timing->end_wait();
            }
        }
        check_cuda(status, what);
    }

    void sync_stream_noexcept(bool resume_submit_after = false) noexcept {
        if (active_timing != nullptr) { active_timing->begin_wait(); }
        const cudaError_t status = cudaStreamSynchronize(stream);
        if (status == cudaSuccess) { clear_upload_pending(); }
        if (active_timing != nullptr) {
            active_timing->end_wait();
            if (resume_submit_after) { active_timing->resume_submit(); }
        }
    }

    void sync_event(cudaEvent_t ev, const char* what, bool resume_submit_after = false) {
        const cudaError_t query = cudaEventQuery(ev);
        if (query == cudaSuccess) {
            if (!resume_submit_after && active_timing != nullptr) { active_timing->resume_post(); }
            return;
        }
        if (query != cudaErrorNotReady) { check_cuda(query, what); }
        if (active_timing != nullptr) { active_timing->begin_wait(); }
        const cudaError_t status = cudaEventSynchronize(ev);
        if (active_timing != nullptr) {
            active_timing->end_wait();
            if (resume_submit_after) { active_timing->resume_submit(); }
        }
        check_cuda(status, what);
    }

    void upload_prefill_ids(void* dst_dev, const TokenId* src_host, std::uint32_t count,
                            const char* what) {
        if (count == 0U) { return; }
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(TokenId);
        // CUDA inline-stages H2D copies <= 64 KiB into the pushbuffer asynchronously without
        // draining the stream; only stage larger chunks (e.g. 20,480 * 4 B = 80 KiB) via pinned.
        constexpr std::size_t kInlineH2DMaxBytes = 65536U;
        if (bytes > kInlineH2DMaxBytes && h_prefill_ids != nullptr && count <= prefill_ids_cap) {
            const int slot = prefill_ids_buf;
            prefill_ids_buf ^= 1;
            if (prefill_ids_upload_pending[slot] && prefill_ids_upload_done[slot] != nullptr) {
                sync_event(prefill_ids_upload_done[slot], "the prefill ids upload sync",
                           /*resume_submit_after=*/true);
                prefill_ids_upload_pending[slot] = false;
            }
            TokenId* h_dst = h_prefill_ids + static_cast<std::size_t>(slot) * prefill_ids_cap;
            std::memcpy(h_dst, src_host, bytes);
            check_cuda(cudaMemcpyAsync(dst_dev, h_dst, bytes, cudaMemcpyHostToDevice, stream), what);
            if (prefill_ids_upload_done[slot] != nullptr) {
                check_cuda(cudaEventRecord(prefill_ids_upload_done[slot], stream),
                           "the prefill ids upload event record");
                prefill_ids_upload_pending[slot] = true;
            }
            return;
        }
        check_cuda(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream), what);
    }
    std::int32_t* d_spec_extents = nullptr;
    std::int32_t* d_spec_lengths = nullptr;
    std::int32_t* d_spec_anchors = nullptr;
    std::int32_t* d_spec_counts = nullptr;
    std::int32_t* d_spec_accepted = nullptr;
    std::int32_t* d_spec_licensed = nullptr;
    std::int32_t* d_mtp_tree_rows = nullptr;
    std::int32_t* d_mtp_tree_masks = nullptr;
    std::int32_t* d_mtp_acc_path = nullptr;
    std::int32_t* d_mtp_acc_branch = nullptr;
    std::int32_t* d_target_dummy = nullptr;
    execution::MoeSideStream moe_side;
    execution::BatchGraphSharedScratch batch_graph_scratch;
    std::array<execution::BatchDecodeGraph, 32> batch_graphs;
    std::array<execution::MtpStepGraph, 24> mtp_graphs;
    std::uint64_t graph_lru_clock = 0;
    std::size_t state_bytes = 0;
    std::uint8_t* state_base = nullptr;
    std::unique_ptr<VmmKvPool> vmm_kv_pool;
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
    std::size_t dry_stride = 0;
    std::int32_t* d_dry_list = nullptr;
    std::int32_t* h_dry_list = nullptr;
    std::vector<std::uint8_t> dry_breakers_;
    runtime::DryScratch dry_scratch_;
    std::vector<runtime::DryPenalty> dry_out_;
    std::vector<TokenId> dry_seq_;
    std::array<std::uint64_t, kMaximumConcurrency> dry_memo_epoch_{};
    std::array<std::size_t, kMaximumConcurrency> dry_memo_size_{};
    std::array<std::uint8_t, kMaximumConcurrency> dry_memo_valid_{};
    std::array<std::uint8_t, kMaximumConcurrency> dry_memo_nonempty_{};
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
    std::array<TokenId, kMaximumConcurrency * 16> batch_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> batch_counts{};
    std::array<SequenceHandle, kMaximumConcurrency> batch_rows{};
    std::array<runtime::PendingRowFailure, kMaximumConcurrency> batch_failures{};
    std::size_t batch_row_count = 0;
    std::uint32_t batch_stride = 1;
    std::uint64_t reserved_bytes = 0;
    std::function<void()> waker;
    cudaStream_t stream = nullptr;
    DeviceExecutionView execution;

    void release_lane_ngram(Lane& lane) noexcept {
        lane.ngram.reset();
        lane.ngram_ingested    = false;
        lane.in_thinking       = false;
        lane.think_start_index = 0;
    }

    std::unique_ptr<models::qwen3_5::detail::NgramProposer> make_ngram_proposer() const {
        // Pure deterministic function of max_context (never regresses below 256K or depends on
        // concurrent lane count); SuffixAutomaton grows lazily and release_lane_ngram() frees
        // each lane's automaton immediately on finish/abort/cancel/fail/pause.
        const std::size_t cap = std::clamp<std::size_t>(
            std::bit_ceil(std::max<std::size_t>(std::size_t{max_context}, std::size_t{1U})),
            std::size_t{1U << 18}, std::size_t{1U << 20});
        return std::make_unique<models::qwen3_5::detail::NgramProposer>(cap, cap >> 1);
    }

    void ingest_reasoning_span_sources(Lane& lane, std::span<const TokenId> span) const {
        if (!lane.ngram || !options.tokenizer || span.empty()) { return; }
        // Sampled tokens can form invalid UTF-8, and decode() throws on it. These sources only speed up
        // drafting, so a span that cannot be read is skipped instead of failing the engine.
        try {
            const std::string text = options.tokenizer->decode(span, {.skip_special_tokens = true});
            if (text.empty()) { return; }
            const std::vector<std::string> sources =
                runtime::speculative::ngram_reasoning_list_sources(text);
            std::size_t remaining = max_context;
            for (const std::string& src : sources) {
                if (remaining == 0U) { break; }
                std::vector<TokenId> tokens = options.tokenizer->encode(
                    src, {.parse_added_tokens = false, .max_tokens = remaining});
                if (tokens.empty()) { continue; }
                remaining -= std::min(remaining, tokens.size());
                lane.ngram->ingest(tokens);
            }
        } catch (const std::exception&) { return; }
    }

    void on_committed_token_for_ngram(Lane& lane, TokenId tok) const {
        if (!lane.ngram) { return; }
        lane.ngram->append(tok);
        const TokenId begin_think = options.controls.begin_think;
        const TokenId end_think   = options.controls.end_think;
        if (begin_think >= 0 && tok == begin_think) {
            lane.in_thinking       = true;
            lane.think_start_index = lane.history_tokens.size();
            return;
        }
        if (end_think >= 0 && tok == end_think) {
            std::size_t start_idx = lane.think_start_index;
            bool found            = lane.in_thinking && start_idx < lane.history_tokens.size();
            if (!found && begin_think >= 0 && lane.history_tokens.size() >= 2U) {
                // Bound fallback backward scan to the model output plus only the template's
                // prompt-closing `[THINK]` token (never an unclosed literal `[THINK]` inside
                // earlier user text).
                const std::size_t prompt_len = lane.prompt.size();
                const std::size_t floor_k    = (prompt_len > 0U) ? (prompt_len - 1U) : 0U;
                for (std::size_t k = lane.history_tokens.size() - 1U; k > floor_k; --k) {
                    if (lane.history_tokens[k - 1U] == begin_think) {
                        start_idx = k;
                        found     = true;
                        break;
                    }
                    if (lane.history_tokens[k - 1U] == end_think) { break; }
                }
            }
            if (found && lane.history_tokens.size() > start_idx + 1U) {
                const std::span<const TokenId> span(
                    lane.history_tokens.data() + start_idx,
                    lane.history_tokens.size() - 1U - start_idx);
                ingest_reasoning_span_sources(lane, span);
            }
            lane.in_thinking = false;
            lane.ngram_adaptive.on_section_boundary(ngram_draft_tokens);
        }
    }

    void init_lane_ngram(Lane& lane, std::span<const TokenId> initial_tokens,
                         std::size_t prompt_len = SIZE_MAX) const {
        if (ngram_draft_tokens == 0U) { return; }
        lane.ngram = make_ngram_proposer();
        lane.ngram->ingest(initial_tokens);
        for (const auto& source : lane.listings) { lane.ngram->ingest(source); }
        lane.ngram_adaptive.reset(ngram_draft_tokens);
        lane.in_thinking       = false;
        lane.think_start_index = 0;
        const TokenId begin_think = options.controls.begin_think;
        const TokenId end_think   = options.controls.end_think;
        if (begin_think >= 0 && end_think >= 0) {
            const std::size_t scan_from = std::min(prompt_len, initial_tokens.size());
            // Chat templates with thinking enabled end the prompt with `begin_think`; seed
            // `open` from that boundary token for both fresh and resumed lanes.
            bool open         = (scan_from > 0U && initial_tokens[scan_from - 1U] == begin_think);
            std::size_t start = open ? scan_from : 0U;
            for (std::size_t k = scan_from; k < initial_tokens.size(); ++k) {
                if (initial_tokens[k] == begin_think) {
                    open  = true;
                    start = k + 1U;
                } else if (initial_tokens[k] == end_think && open) {
                    if (k > start) {
                        ingest_reasoning_span_sources(
                            lane, initial_tokens.subspan(start, k - start));
                    }
                    open = false;
                }
            }
            lane.in_thinking       = open;
            lane.think_start_index = start;
        }
        lane.ngram_ingested = true;
    }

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
    std::uint32_t kv_target_for_span(std::uint32_t end_pos) const noexcept {
        const std::uint64_t want = static_cast<std::uint64_t>(end_pos) + kKvSafetyMargin;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(want, max_context));
    }
    bool ensure_lane_kv(std::uint32_t lane_idx, std::uint32_t target_tokens) {
        if (!vmm_kv_pool) { return true; }
        return vmm_kv_pool->ensure_lane_mapped(lane_idx, target_tokens, stream);
    }
    void release_lane_kv(std::uint32_t lane_idx) noexcept {
        if (vmm_kv_pool && vmm_kv_pool->lane_mapped_chunks(lane_idx) > 0U) {
            sync_stream_noexcept();
            vmm_kv_pool->release_lane_synced(lane_idx);
        }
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
        if (options.lossless) {
            execution::lossless_lm_head(params, x, out, *arena, stream);
        } else {
            ops::linear(x, params.output_head.weight, out, params.output_head.policy, *arena, stream);
        }
    }

    bool has_tiered_target_head() const noexcept {
        return params.target_head_screen_support().uses_tiered_target();
    }

    bool has_target_screen_head() const noexcept {
        return params.target_head_screen_support().has_target_screen();
    }

    bool is_lane_greedy_screened(const Lane& lane) const {
        return options.fast_paths.screened_lm_head && has_target_screen_head() &&
               lane.options && lane.options->sampling.temperature == 0.0F &&
               lane.options->sampling.presence_penalty == 0.0F &&
               lane.options->sampling.frequency_penalty == 0.0F &&
               !runtime::dry_active(lane.options->sampling);
    }

    static bool needs_greedy_target_argmax(const ops::SamplingConfig& c) noexcept {
        return !(c.temperature > 0.0F) && c.presence_penalty == 0.0F &&
               c.frequency_penalty == 0.0F && c.dry == nullptr &&
               c.mask.words == nullptr && c.forbidden_token < 0 &&
               c.reasoning_close < 0;
    }

    struct DrySpec {
        const std::int32_t* ptr   = nullptr;
        std::int32_t multi_column = 0;
        bool nonempty             = false;
    };

    void build_dry_seq(const Lane& lane, std::size_t hist_size) {
        const std::size_t begin   = std::min(lane.prompt.size(), hist_size);
        const std::size_t out_len = hist_size - begin;
        const std::int32_t last_n = lane.options->sampling.dry_penalty_last_n;
        dry_seq_.clear();
        if (!lane.dry_prompt_prefix.empty()) {
            std::size_t keep = lane.dry_prompt_prefix.size();
            if (last_n > 0) {
                const std::size_t cap = static_cast<std::size_t>(last_n);
                keep                  = out_len < cap ? std::min(keep, cap - out_len) : 0U;
            }
            if (keep > 0U) {
                const std::size_t off = lane.dry_prompt_prefix.size() - keep;
                dry_seq_.insert(dry_seq_.end(),
                                lane.dry_prompt_prefix.begin() + static_cast<std::ptrdiff_t>(off),
                                lane.dry_prompt_prefix.end());
            }
        }
        dry_seq_.insert(dry_seq_.end(), lane.history_tokens.data() + begin,
                        lane.history_tokens.data() + hist_size);
    }

    // Single-column DRY list for the lane's recent assistant history + committed output, or empty
    // when DRY is inactive or finds no repeated n-gram continuation (avoiding H2D transfer and
    // compact guards).
    DrySpec lane_dry_list(std::uint32_t lane_index) {
        const Lane& lane = lanes[lane_index];
        if (!lane.options || !runtime::dry_active(lane.options->sampling)) { return {}; }
        const std::size_t hist_size = lane.history_tokens.size();
        if (!dry_memo_valid_[lane_index] || dry_memo_epoch_[lane_index] != lane.epoch ||
            dry_memo_size_[lane_index] != hist_size) {
            build_dry_seq(lane, hist_size);
            const auto& s = lane.options->sampling;
            runtime::dry_penalties(dry_seq_, s.dry_penalty_last_n, s.dry_allowed_length, s.dry_base,
                                   s.dry_multiplier, dry_breakers_, dry_scratch_, dry_out_);
            const std::size_t count = dry_out_.size();
            if (1U + 2U * count > dry_stride) {
                throw std::logic_error("nemochonk DRY list exceeds token domain");
            }
            if (count > 0U) {
                auto* host    = h_dry_list + static_cast<std::size_t>(lane_index) * dry_stride;
                host[0]       = static_cast<std::int32_t>(count);
                auto* amounts = reinterpret_cast<float*>(host + 1U + count);
                for (std::size_t i = 0; i < count; ++i) {
                    host[1U + i] = dry_out_[i].token;
                    amounts[i]   = dry_out_[i].penalty;
                }
                auto* dev = d_dry_list + static_cast<std::size_t>(lane_index) * dry_stride;
                check_cuda(cudaMemcpyAsync(dev, host, (1U + 2U * count) * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream),
                           "the DRY list upload");
                dry_memo_nonempty_[lane_index] = 1;
            } else {
                dry_memo_nonempty_[lane_index] = 0;
            }
            dry_memo_epoch_[lane_index] = lane.epoch;
            dry_memo_size_[lane_index]  = hist_size;
            dry_memo_valid_[lane_index] = 1;
        }
        if (dry_memo_nonempty_[lane_index] == 0) { return {}; }
        return {d_dry_list + static_cast<std::size_t>(lane_index) * dry_stride, 0, true};
    }

    // Per-column DRY lists for linear speculative verification (columns 0..drafts.size()).
    // Returns `{nullptr, 0, false}` with zero H2D transfer when every column has zero penalties,
    // keeping the fast compact LM head unguarded on clean rounds.
    DrySpec pack_lane_dry_list(std::uint32_t lane_index, std::span<const TokenId> drafts,
                               std::int32_t* extent_out = nullptr) {
        const Lane& lane = lanes[lane_index];
        if (!lane.options || !runtime::dry_active(lane.options->sampling)) { return {}; }
        if (drafts.empty()) { return lane_dry_list(lane_index); }
        const std::size_t hist_size = lane.history_tokens.size();
        build_dry_seq(lane, hist_size);

        const auto& s          = lane.options->sampling;
        const std::size_t cols = 1U + drafts.size();
        auto* host             = h_dry_list + static_cast<std::size_t>(lane_index) * dry_stride;
        std::size_t offset     = cols;
        bool any_nonempty      = false;
        for (std::size_t c = 0; c < cols; ++c) {
            if (c > 0U) { dry_seq_.push_back(drafts[c - 1U]); }
            runtime::dry_penalties(dry_seq_, s.dry_penalty_last_n, s.dry_allowed_length, s.dry_base,
                                   s.dry_multiplier, dry_breakers_, dry_scratch_, dry_out_);
            const std::size_t count     = dry_out_.size();
            const std::size_t col_words = 1U + 2U * count;
            if (offset + col_words > dry_stride) {
                if (c <= 1U) {
                    if (extent_out != nullptr) { *extent_out = 0; }
                    return lane_dry_list(lane_index);
                }
                if (extent_out != nullptr) { *extent_out = static_cast<std::int32_t>(c - 1U); }
                break;
            }
            if (count > 0U) { any_nonempty = true; }
            host[c]       = static_cast<std::int32_t>(offset);
            host[offset]  = static_cast<std::int32_t>(count);
            auto* tokens  = host + offset + 1U;
            auto* amounts = reinterpret_cast<float*>(host + offset + 1U + count);
            for (std::size_t i = 0; i < count; ++i) {
                tokens[i]  = dry_out_[i].token;
                amounts[i] = dry_out_[i].penalty;
            }
            offset += col_words;
        }
        if (!any_nonempty) { return {}; }
        // Device buffer now holds the multi-column layout rather than the single-column memo.
        dry_memo_valid_[lane_index] = 0;
        auto* dev = d_dry_list + static_cast<std::size_t>(lane_index) * dry_stride;
        check_cuda(cudaMemcpyAsync(dev, host, offset * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "the multi-column DRY list upload");
        return {dev, 1, true};
    }

    bool has_prefix_snapshot_at(const std::vector<TokenId>& toks, std::uint32_t len,
                                const std::vector<ImageTag>& tags) const {
        for (const auto& s : prefix_cache) {
            if (s.tokens.size() == len &&
                std::equal(s.tokens.begin(), s.tokens.end(), toks.begin()) &&
                tags_match_prefix(s.image_tags, tags, len)) {
                return true;
            }
        }
        return false;
    }

    bool mask_word_allows(const std::uint32_t* words, TokenId tok) const noexcept {
        if (words == nullptr || tok < 0 || tok >= vocab) { return false; }
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        return ((words[u >> 5] >> (u & 31U)) & 1U) != 0U;
    }

    runtime::PendingRowFailure sample_masked_column_fallback(
        std::uint32_t lane_index, const std::uint8_t* hid_col,
        const std::uint32_t* host_mask_words, bool mask_dead,
        runtime::TokenMaskProvider* masks, std::size_t provider_row, TokenId& out_tok) {
        std::uint32_t* d_slot   = d_masks + static_cast<std::size_t>(lane_index) * mask_words;
        const std::size_t bytes = mask_words * sizeof(std::uint32_t);
        check_cuda(cudaMemcpyAsync(d_slot, host_mask_words, bytes, cudaMemcpyHostToDevice, stream),
                   "the screened greedy fallback mask upload");
        if (masks != nullptr) { masks->uploaded(provider_row, bytes); }
        const ops::SamplingMask uploaded{d_slot, static_cast<std::int32_t>(mask_words)};
        project_head(hid_col, lane_index);
        const TokenId saved_pending = lanes[lane_index].pending;
        const auto failure =
            sample_lane(lane_index, masks, provider_row, &uploaded, mask_dead);
        out_tok                   = lanes[lane_index].pending;
        lanes[lane_index].pending = saved_pending;
        return failure;
    }

    const execution::DFlashFeatureSink* dflash_sink_ptr() const noexcept {
        return dflash2_draft_tokens > 0U && dflash_features != nullptr ? &dflash_sink : nullptr;
    }

    void materialize_dflash2_single(std::uint32_t lane_idx, std::int32_t first_pos,
                                    std::int32_t count) {
        if (dflash2_draft_tokens == 0U || dflash2_drafter == nullptr || count <= 0) { return; }
        const int slot_buf = dflash_ctx_buf;
        dflash_ctx_buf ^= 1;
        if (dflash_ctx_upload_pending[slot_buf] && dflash_ctx_upload_done[slot_buf] != nullptr) {
            sync_event(dflash_ctx_upload_done[slot_buf], "the DFlash2 context upload sync",
                       /*resume_submit_after=*/true);
            dflash_ctx_upload_pending[slot_buf] = false;
        }
        std::uint8_t* h_bank = dflash_io_host + static_cast<std::size_t>(slot_buf) * dflash_io_bytes;
        auto* h_pos = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_pos);
        auto* d_pos = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_pos);
        auto* h_cnt = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_counts);
        auto* d_cnt = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_counts);
        auto* h_slt = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_slots);
        auto* d_slt = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_slots);
        constexpr std::int32_t kChunk = execution::DFlash2::kMaxContextChunk;
        const std::int32_t n_chunks   = (count + kChunk - 1) / kChunk;
        for (std::int32_t i = 0; i < count; ++i) { h_pos[i] = first_pos + i; }
        for (std::int32_t c = 0; c < n_chunks; ++c) {
            h_cnt[c] = std::min(kChunk, count - c * kChunk);
        }
        h_slt[0] = static_cast<std::int32_t>(lane_idx);
        check_cuda(cudaMemcpyAsync(d_pos, h_pos, static_cast<std::size_t>(count) * 4U,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 context positions upload");
        check_cuda(cudaMemcpyAsync(d_cnt, h_cnt, static_cast<std::size_t>(n_chunks) * 4U,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 context counts upload");
        check_cuda(cudaMemcpyAsync(d_slt, h_slt, 4U, cudaMemcpyHostToDevice, stream),
                   "the DFlash2 context slot upload");
        if (dflash_ctx_upload_done[slot_buf] != nullptr) {
            check_cuda(cudaEventRecord(dflash_ctx_upload_done[slot_buf], stream),
                       "the DFlash2 context upload event record");
            dflash_ctx_upload_pending[slot_buf] = true;
        }
        for (std::int32_t c = 0; c < n_chunks; ++c) {
            const std::int32_t off = c * kChunk;
            const std::int32_t len = h_cnt[c];
            const execution::DFlash2ContextCall call{
                .features  = Tensor(dflash_features + static_cast<std::size_t>(off) * dflash_feat_rows,
                                    DType::BF16, {dflash_feat_rows, len, 1}),
                .positions = Tensor(d_pos + off, DType::I32, {len, 1}),
                .counts    = Tensor(d_cnt + c, DType::I32, {1}),
                .slots     = Tensor(d_slt, DType::I32, {1}),
                .min_count = static_cast<std::uint32_t>(len),
                .max_count = static_cast<std::uint32_t>(len),
            };
            dflash2_drafter->materialize(call);
        }
    }

    std::uint32_t bucket_dflash_context(std::int32_t max_pos_plus_w) const noexcept {
        if (max_pos_plus_w <= 96) { return 96U; }
        if (max_pos_plus_w <= 512) { return 512U; }
        if (max_pos_plus_w <= 2048) { return 2048U; }
        if (max_pos_plus_w <= 8192) { return std::min<std::uint32_t>(8192U, max_context); }
        if (max_pos_plus_w <= 32768) { return std::min<std::uint32_t>(32768U, max_context); }
        return max_context;
    }

    void materialize_dflash2_batch(std::int32_t B, std::int32_t W, const std::int32_t* start_pos,
                                   const std::int32_t* accepted_counts,
                                   const std::uint32_t* lane_ids) {
        if (dflash2_draft_tokens == 0U || dflash2_drafter == nullptr || B <= 0 || W <= 0) { return; }
        const int slot_buf = dflash_ctx_buf;
        dflash_ctx_buf ^= 1;
        std::uint8_t* h_bank = dflash_io_host + static_cast<std::size_t>(slot_buf) * dflash_io_bytes;
        auto* h_pos = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_pos);
        auto* d_pos = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_pos);
        auto* h_cnt = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_counts);
        auto* d_cnt = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_counts);
        auto* h_slt = reinterpret_cast<std::int32_t*>(h_bank + dflash_off_ctx_slots);
        auto* d_slt = reinterpret_cast<std::int32_t*>(dflash_io_dev + dflash_off_ctx_slots);
        std::uint32_t max_c = 0U;
        for (std::int32_t b = 0; b < B; ++b) {
            max_c = std::max(max_c, static_cast<std::uint32_t>(
                                        std::clamp<std::int32_t>(accepted_counts[b], 0, W)));
        }
        if (max_c == 0U) { return; }
        std::uint16_t* feat_src = dflash_features;
        std::int32_t W_call     = (B == 1) ? static_cast<std::int32_t>(max_c) : W;
        if (B >= 2 && static_cast<std::int32_t>(max_c) < W &&
            64U + static_cast<std::uint32_t>(B) * max_c <= dflash_feat_cols) {
            const std::size_t row_bytes =
                static_cast<std::size_t>(dflash_feat_rows) * sizeof(std::uint16_t);
            std::uint16_t* compact_dst =
                dflash_features + 64ULL * static_cast<std::size_t>(dflash_feat_rows);
            check_cuda(cudaMemcpy2DAsync(compact_dst,
                                         static_cast<std::size_t>(max_c) * row_bytes,
                                         dflash_features,
                                         static_cast<std::size_t>(W) * row_bytes,
                                         static_cast<std::size_t>(max_c) * row_bytes,
                                         static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                         stream),
                       "the DFlash2 batch context feature compact");
            feat_src = compact_dst;
            W_call   = static_cast<std::int32_t>(max_c);
        }
        if (dflash_ctx_upload_pending[slot_buf] && dflash_ctx_upload_done[slot_buf] != nullptr) {
            sync_event(dflash_ctx_upload_done[slot_buf], "the DFlash2 batch context upload sync",
                       /*resume_submit_after=*/false);
            dflash_ctx_upload_pending[slot_buf] = false;
        }
        for (std::int32_t b = 0; b < B; ++b) {
            for (std::int32_t j = 0; j < W_call; ++j) { h_pos[b * W_call + j] = start_pos[b] + j; }
            h_cnt[b] = accepted_counts[b];
            h_slt[b] = static_cast<std::int32_t>(lane_ids[b]);
        }
        check_cuda(cudaMemcpyAsync(d_pos, h_pos, static_cast<std::size_t>(W_call * B) * 4U,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 batch context positions upload");
        check_cuda(cudaMemcpyAsync(d_cnt, h_cnt, static_cast<std::size_t>(B) * 4U,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 batch context counts upload");
        check_cuda(cudaMemcpyAsync(d_slt, h_slt, static_cast<std::size_t>(B) * 4U,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 batch context slots upload");
        if (dflash_ctx_upload_done[slot_buf] != nullptr) {
            check_cuda(cudaEventRecord(dflash_ctx_upload_done[slot_buf], stream),
                       "the DFlash2 batch context upload event record");
            dflash_ctx_upload_pending[slot_buf] = true;
        }
        const std::uint32_t env_min = (B == 1) ? static_cast<std::uint32_t>(W_call) : 1U;
        const std::uint32_t env_max = static_cast<std::uint32_t>(W_call);
        const execution::DFlash2ContextCall call{
            .features  = Tensor(feat_src, DType::BF16, {dflash_feat_rows, W_call, B}),
            .positions = Tensor(d_pos, DType::I32, {W_call, B}),
            .counts    = Tensor(d_cnt, DType::I32, {B}),
            .slots     = Tensor(d_slt, DType::I32, {B}),
            .min_count = env_min,
            .max_count = env_max,
        };
        if (options.use_cuda_graph) {
            DFlashContextGraph* slot = nullptr;
            DFlashContextGraph* lru  = &dflash_context_graphs[0];
            for (auto& g : dflash_context_graphs) {
                if (g.lru_tick < lru->lru_tick) { lru = &g; }
                if (g.batch == B && g.width == W_call && g.min_c == env_min &&
                    g.max_c == env_max && g.feat_ptr == feat_src) {
                    slot = &g;
                    break;
                }
            }
            if (slot == nullptr) {
                slot = lru;
                if (slot->exec != nullptr) {
                    (void)cudaGraphExecDestroy(slot->exec);
                    slot->exec = nullptr;
                }
                slot->batch    = B;
                slot->width    = W_call;
                slot->min_c    = env_min;
                slot->max_c    = env_max;
                slot->feat_ptr = feat_src;
                slot->warmed   = false;
            }
            slot->lru_tick = ++graph_lru_clock;
            if (slot->exec != nullptr) {
                check_cuda(cudaGraphLaunch(slot->exec, stream), "the DFlash2 context graph launch");
                return;
            }
            if (!slot->warmed) {
                dflash2_drafter->materialize(call);
                slot->warmed = true;
                return;
            }
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                       "the DFlash2 context graph begin capture");
            bool capturing = true;
            try {
                dflash2_drafter->materialize(call);
                cudaGraph_t raw = nullptr;
                check_cuda(cudaStreamEndCapture(stream, &raw),
                           "the DFlash2 context graph end capture");
                capturing = false;
                check_cuda(cudaGraphInstantiate(&slot->exec, raw, nullptr, nullptr, 0),
                           "the DFlash2 context graph instantiate");
                (void)cudaGraphDestroy(raw);
            } catch (...) {
                if (capturing) {
                    cudaGraph_t discarded = nullptr;
                    (void)cudaStreamEndCapture(stream, &discarded);
                    if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
                }
                throw;
            }
            check_cuda(cudaGraphLaunch(slot->exec, stream),
                       "the DFlash2 context initial graph launch");
            return;
        }
        dflash2_drafter->materialize(call);
    }

    execution::BatchDecodeGraph* select_batch_graph(
        std::int32_t rows, std::int32_t tokens_per_lane, bool recording, bool allow_draft_prune,
        std::uint64_t base_mask, void* ids_ptr, void* hid_ptr, void* logits_ptr,
        void* screened_ptr, const std::array<execution::SequenceState*, kMaximumConcurrency>& st_ptrs,
        const std::array<execution::GdpReplayRecord*, kMaximumConcurrency>& rep_ptrs,
        void* feature_sink_ptr = nullptr, void* compact_ids_ptr = nullptr,
        void* compact_logits_ptr = nullptr, void* compact_counts_ptr = nullptr,
        const void* tree_rows_ptr = nullptr, const void* tree_masks_ptr = nullptr,
        std::uint64_t lead_mask = 0ULL, bool allow_subblock_pool = false) {
        (void)st_ptrs;
        const bool use_side = moe_side.enabled && moe_side.stream != nullptr;
        const auto dsa_plan = execution::plan_batch_dsa_graph_mode(
            config, rows, tokens_per_lane, st_ptrs.data(), options.fast_paths,
            tree_masks_ptr != nullptr, allow_subblock_pool);
        const std::uint64_t cur_epoch = batch_graph_scratch.scratch_epoch;
        execution::BatchDecodeGraph* lru = &batch_graphs[0];
        for (auto& g : batch_graphs) {
            if (g.lru_tick < lru->lru_tick) lru = &g;
            if (!g.segments.empty() && g.params == &params && g.lanes == rows &&
                g.tokens_per_lane == tokens_per_lane && g.recording == recording &&
                g.allow_draft_prune == allow_draft_prune && g.base_token_mask == base_mask &&
                g.lead_token_mask == lead_mask &&
                g.use_moe_side == use_side && g.ids_ptr == ids_ptr && g.hidden_ptr == hid_ptr &&
                g.logits_ptr == logits_ptr && g.screened_ptr == screened_ptr &&
                g.compact_ids_ptr == compact_ids_ptr &&
                g.compact_logits_ptr == compact_logits_ptr &&
                g.compact_counts_ptr == compact_counts_ptr &&
                g.feature_sink_ptr == feature_sink_ptr &&
                g.tree_rows_ptr == tree_rows_ptr && g.tree_masks_ptr == tree_masks_ptr &&
                g.dsa_graph_mode == dsa_plan.mode && g.dsa_graph_param == dsa_plan.param &&
                g.captured_scratch_epoch == cur_epoch) {
                (void)rep_ptrs;
                g.lru_tick = ++graph_lru_clock;
                return &g;
            }
        }
        lru->lru_tick = ++graph_lru_clock;
        return lru;
    }

    execution::MtpStepGraph* select_mtp_graph(
        std::int32_t rows, void* tokens_ptr, void* prev_h_ptr, void* out_h_ptr, void* logits_ptr,
        void* screened_ptr, const std::array<execution::SequenceState*, kMaximumConcurrency>& st_ptrs,
        void* screened_top_rows_ptr = nullptr, void* screened_top_lps_ptr = nullptr,
        void* screened_conf_ptr = nullptr, const execution::MtpSampledDraftArgs* sampled = nullptr) {
        (void)st_ptrs;
        const bool use_side       = moe_side.enabled && moe_side.stream != nullptr;
        const void* s_cfgs_ptr    = sampled != nullptr ? sampled->configs : nullptr;
        void* s_pos_ptr           = sampled != nullptr ? sampled->pos.data : nullptr;
        void* s_tok_ptr           = sampled != nullptr ? sampled->tok_out.data : nullptr;
        void* s_cand_ptr          = sampled != nullptr ? sampled->cand_out.data : nullptr;
        void* s_q_ptr             = sampled != nullptr ? sampled->q_out.data : nullptr;
        void* s_conf_ptr          = sampled != nullptr ? sampled->conf_out.data : nullptr;
        void* s_prior_ptr         = sampled != nullptr ? sampled->prior_drafts.data : nullptr;
        const std::uint32_t s_drw = sampled != nullptr ? sampled->draw : 0U;
        execution::MtpStepGraph* lru = &mtp_graphs[0];
        for (auto& g : mtp_graphs) {
            if (g.lru_tick < lru->lru_tick) lru = &g;
            if (g.seg_pre != nullptr && g.seg_post != nullptr && g.params == &params &&
                g.lanes == rows && g.use_moe_side == use_side && g.tokens_ptr == tokens_ptr &&
                g.prev_h_ptr == prev_h_ptr && g.out_h_ptr == out_h_ptr &&
                g.logits_ptr == logits_ptr && g.screened_ptr == screened_ptr &&
                g.screened_conf_ptr == screened_conf_ptr &&
                g.screened_top_rows == screened_top_rows_ptr &&
                g.screened_top_lps == screened_top_lps_ptr &&
                g.sampled_cfgs == s_cfgs_ptr && g.sampled_pos == s_pos_ptr &&
                g.sampled_tok_out == s_tok_ptr && g.sampled_cand == s_cand_ptr &&
                g.sampled_q == s_q_ptr && g.sampled_conf == s_conf_ptr &&
                g.sampled_prior == s_prior_ptr && g.sampled_draw == s_drw) {
                g.lru_tick = ++graph_lru_clock;
                return &g;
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

    bool enqueue_sample_lane_from(std::uint32_t lane_index, const Tensor& lg,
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
        const DrySpec dry = lane_dry_list(lane_index);
        cfg.dry = dry.ptr;
        cfg.dry_multi_column = dry.multi_column;
        cfg.nonfinite = d_compact_nonfinite + lane_index;
        check_cuda(cudaMemsetAsync(d_compact_nonfinite + lane_index, 0, sizeof(std::int32_t), stream),
                   "the sample_lane_from nonfinite clear");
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
        mtp_io_host->scalar_tok                    = 0;
        mtp_io_host->compact_nonfinite[lane_index] = 0;
        check_cuda(cudaMemcpyAsync(&mtp_io_host->scalar_tok, sampled + lane_index, sizeof(TokenId),
                                   cudaMemcpyDeviceToHost, stream),
                   "the sampled token copy");
        check_cuda(cudaMemcpyAsync(&mtp_io_host->compact_nonfinite[lane_index],
                                   d_compact_nonfinite + lane_index, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "the sampled nonfinite copy");
        return dead;
    }

    runtime::PendingRowFailure finish_sample_lane(std::uint32_t lane_index, bool dead) {
        lanes[lane_index].pending = mtp_io_host->scalar_tok;
        if (mtp_io_host->compact_nonfinite[lane_index] != 0) {
            return runtime::PendingRowFailure::NonFiniteLogits;
        }
        return dead ? runtime::PendingRowFailure::ConstraintDeadEnd : runtime::PendingRowFailure::None;
    }

    runtime::PendingRowFailure sample_lane_from(std::uint32_t lane_index, const Tensor& lg,
                                                runtime::TokenMaskProvider* masks = nullptr,
                                                std::size_t provider_row = 0,
                                                const ops::SamplingMask* prefilled_mask = nullptr,
                                                bool prefilled_dead = false) {
        const bool dead = enqueue_sample_lane_from(lane_index, lg, masks, provider_row,
                                                   prefilled_mask, prefilled_dead);
        sync_stream("the sampled token read");
        return finish_sample_lane(lane_index, dead);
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
        if (options.lossless) {
            auto scope = arena->scope();
            Tensor ids_dev = arena->alloc(DType::I32, {1});
            const std::int32_t tok = static_cast<std::int32_t>(lane.last);
            check_cuda(cudaMemcpyAsync(ids_dev.data, &tok, sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the lossless decode token copy");
            execution::lossless_trunk_forward(params, ids_dev, &state_for(lane_index),
                                              hidden_tensor, *arena, stream,
                                              options.design_reference, nullptr, -1,
                                              expert_cache.get());
            execution::lossless_lm_head(params, hidden_tensor, logits_out, *arena, stream);
        } else {
            execution::decode_forward(params, config, static_cast<std::int32_t>(lane.last), hidden_tensor,
                                      &logits_out, *arena, execution, state_for(lane_index),
                                      decode_graphs[lane_index].get(), expert_cache.get());
        }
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
        const bool use_tiered_greedy =
            params.output_head_tiered.has_value() && params.output_head_tiered->valid();
        const bool use_screened_draft =
            params.output_head_screen.has_value() || use_tiered_greedy;
        for (std::uint32_t d = 0; d < K; ++d) {
            nvtx::ScopedRange draft_range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Mtp, d);
            Tensor token(argmax_base + d, DType::I32, {1});
            Tensor next_token(argmax_base + d + 1, DType::I32, {1});
            if (use_screened_draft) {
                execution::mtp_step(params, config, token,
                                    d == 0 ? cur_h : nxt_h, nxt_h, nullptr, *arena, execution, st,
                                    options.fast_paths, expert_cache.get());
                if (use_tiered_greedy) {
                    ops::tiered_lm_head_argmax(nxt_h, Tensor{}, params.output_head.weight,
                                               *params.output_head_tiered, next_token, *arena,
                                               stream);
                } else {
                    ops::screened_head_argmax_fp8(nxt_h, params.output_head.weight,
                                                  *params.output_head_screen, vocab,
                                                  ops::ScreenedHeadPolicy{}, next_token, *arena,
                                                  stream);
                }
            } else {
                execution::mtp_step(params, config, token,
                                    d == 0 ? cur_h : nxt_h, nxt_h, &lg, *arena, execution, st,
                                    options.fast_paths, expert_cache.get());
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
                                      replay, options.fast_paths, nullptr, expert_cache.get());
            Tensor target_ids(verify_base, DType::I32, {T});
            ops::argmax(lg_t, target_ids, vocab, stream);
            TokenId* both = mtp_io_host->h_targets;
            check_cuda(cudaMemcpyAsync(both, argmax_base, 16U * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP draft+target argmax copy");
            sync_stream("the MTP draft+target argmax wait");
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
        mtp_io_host->count_tmp = 0;
        check_cuda(cudaMemcpyAsync(&mtp_io_host->count_tmp,
                                   counts + static_cast<std::size_t>(lane_index) * vocab + token, 4,
                                   cudaMemcpyDeviceToHost, stream),
                   "the count read");
        sync_stream("the count read wait");
        // Copy to a stack local for the 4-byte H2D write so CUDA inline-stages it synchronously
        // into the pushbuffer instead of issuing an async pinned host read that races with the
        // next iteration's `mtp_io_host->count_tmp = 0`.
        const std::int32_t next_c = mtp_io_host->count_tmp + 1;
        check_cuda(cudaMemcpyAsync(counts + static_cast<std::size_t>(lane_index) * vocab + token,
                                   &next_c, 4, cudaMemcpyHostToDevice, stream),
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
        base->tokens        = std::move(data->token_ids);
        base->listings      = std::move(data->listings);
        base->images        = std::move(data->images);
        base->image_tags    = build_image_tags(base->images);
        base->tap_frontiers = std::move(data->tap_frontiers);
        base->options       = ro;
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
        if (base != nullptr && !base->impl_->options.allow_prefix_reuse) return {root};
        const std::vector<TokenId>& req = rs != nullptr ? rs->tokens : base->impl_->tokens;
        const std::vector<ImageTag>& req_tags = rs != nullptr ? rs->image_tags : base->impl_->image_tags;
        const bool allow_exact = (rs != nullptr);
        std::uint32_t best_len = 0;
        bool best_endpoint     = false;
        for (const auto& s : prefix_cache) {
            const std::uint32_t slen = static_cast<std::uint32_t>(s.tokens.size());
            if (slen == 0 || slen <= best_len) continue;
            if (slen > req.size()) continue;
            if (!allow_exact && slen == req.size() && s.last_hidden_buf == nullptr) continue;
            if (!options.fast_paths.free_cache_resume && (slen % kPrefixBlockToks) != 0 && !s.is_endpoint) {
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
        const BasePlanImpl& b     = *base.impl_;
        const ResumeStateImpl* rs = ContractAccess::resume(resume);
        const std::vector<TokenId>& lookup_tokens = rs != nullptr ? rs->history : b.tokens;
        const std::vector<ImageTag>& lookup_tags  = rs != nullptr ? rs->image_tags : b.image_tags;
        PrefixSnapshot* matched_snapshot          = nullptr;
        if (source.reused_tokens > 0U) {
            if (!tags_cut_mid_image(lookup_tags, source.reused_tokens)) {
                for (auto& s : prefix_cache) {
                    if (s.tokens.size() == source.reused_tokens &&
                        s.tokens.size() <= lookup_tokens.size() &&
                        std::equal(s.tokens.begin(), s.tokens.end(), lookup_tokens.begin()) &&
                        tags_match_prefix(s.image_tags, lookup_tags, source.reused_tokens)) {
                        matched_snapshot = &s;
                        break;
                    }
                }
            }
            if (matched_snapshot == nullptr) {
                // The requested prefix snapshot disappeared between sources() and start_binding();
                // refuse immediately with source_valid=false before reserving VMM chunks or
                // mutating the lane so EngineCore falls back to Root without preempting a peer.
                BindingReservation out;
                out.reserved          = false;
                out.source_valid      = false;
                out.capacity_possible = true;
                return out;
            }
        }
        // Defensive sweep: ensure an unbound lane holds no leaked VMM chunks.
        release_lane_kv(lane_id.value);
        const std::uint32_t first_chunk =
            std::min<std::uint32_t>(prefill_chunk, static_cast<std::uint32_t>(b.tokens.size()));
        const std::uint32_t initial_target =
            kv_target_for_span(source.reused_tokens > 0U ? source.reused_tokens : first_chunk);
        if (vmm_kv_pool) {
            const std::uint32_t need =
                vmm_kv_pool->additional_chunks_needed(lane_id.value, initial_target);
            const std::uint32_t avail = vmm_kv_pool->free_chunks();
            if (need > avail) {
                BindingReservation out;
                out.reserved               = false;
                out.source_valid           = true;
                out.capacity_possible      = true;
                out.shortage.main_kv_pages = need - avail;
                return out;
            }
            if (!ensure_lane_kv(lane_id.value, initial_target)) {
                BindingReservation out;
                out.reserved               = false;
                out.source_valid           = true;
                out.capacity_possible      = true;
                out.shortage.main_kv_pages = std::max<std::uint32_t>(1U, need - avail);
                return out;
            }
        }
        Lane& lane = lanes[lane_id.value];
        free_lane_vision(lane);
        const std::uint64_t next_epoch = lane.epoch + 1;
        lane = Lane{};
        lane.bound = true;
        lane.epoch = next_epoch;
        lane.prompt = b.tokens;
        lane.listings = b.listings;
        lane.history_tokens = rs != nullptr ? rs->history : b.tokens;
        lane.images = rs != nullptr ? rs->images : b.images;
        lane.image_tags = rs != nullptr ? rs->image_tags : b.image_tags;
        lane.tap_frontiers = b.tap_frontiers;
        lane.options = b.options;
        lane.seed = b.options.sampling.seed;
        if (runtime::dry_active(b.options.sampling)) {
            const std::int32_t last_n = b.options.sampling.dry_penalty_last_n;
            const std::size_t cap =
                last_n > 0 ? static_cast<std::size_t>(last_n) : static_cast<std::size_t>(2048U);
            lane.dry_prompt_prefix = extract_assistant_dry_prefix(lane.prompt, options.controls, cap);
        }
        lane.reused_tokens = source.reused_tokens;
        lane.reuse_path    = source.reuse_path;
        bool restored = false;
        if (matched_snapshot != nullptr) {
            restored = restore_prefix_snapshot(lane_id.value, *matched_snapshot);
            if (!restored) {
                release_lane_kv(lane_id.value);
                lane.bound = false;
                BindingReservation out;
                out.reserved               = false;
                out.source_valid           = true;
                out.capacity_possible      = true;
                out.shortage.main_kv_pages = 1U;
                return out;
            }
        }
        if (!restored) {
            lane.reused_tokens = 0;
            lane.reuse_path    = PrefixReusePath::Root;
            if (!ensure_lane_kv(lane_id.value, kv_target_for_span(first_chunk))) {
                release_lane_kv(lane_id.value);
                lane.bound = false;
                BindingReservation out;
                out.reserved               = false;
                out.source_valid           = true;
                out.capacity_possible      = true;
                out.shortage.main_kv_pages = 1U;
                return out;
            }
            zero_gdp_state(lane_id.value);
        }
        // A request paused inside its prompt keeps the Begin it was admitted with: its resume
        // source is usually the snapshot taken at the pause, not the one admission reported.
        lane.begin = rs != nullptr
                         ? rs->begin
                         : runtime::BeginSummary{
                               .prompt_tokens        = static_cast<std::uint32_t>(lane.prompt.size()),
                               .reused_prompt_tokens = lane.reused_tokens,
                               .prefix_reuse_path    = lane.reuse_path};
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
            lane.tree_rounds                  = rs->tree_rounds;
            lane.tree_side_rounds             = rs->tree_side_rounds;
            lane.tree_side_accepted_tokens    = rs->tree_side_accepted_tokens;
            lane.ngram_rounds                 = rs->ngram_rounds;
            lane.ngram_drafted                = rs->ngram_drafted;
            lane.ngram_accepted               = rs->ngram_accepted;
            lane.speculative_accepted_at      = rs->speculative_accepted_at;
            lane.speculative_full_rounds_by_length = rs->speculative_full_rounds_by_length;
            lane.mtp_accept                   = rs->mtp_accept;
            lane.dflash_cal                   = rs->dflash_cal;
            lane.dflash_cal_inited            = rs->dflash_cal_inited;
            lane.dflash_auto_rounds           = rs->dflash_auto_rounds;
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
                // `rs->history` already holds the whole token ledger `[0 .. frontier)` plus the
                // pending decode-input token `rs->last`; rebuild the sampling counts and n-gram
                // state over the committed generated tokens without duplicating `rs->last`.
                for (std::uint32_t k = rs->prompt_len; k < lane.history_tokens.size(); ++k) {
                    increment_counts(lane_id.value, lane.history_tokens[k]);
                }
                if (ngram_draft_tokens > 0) {
                    init_lane_ngram(lane, lane.history_tokens, rs->prompt_len);
                }
            }
            // Restore after init_lane_ngram(), which resets ngram_adaptive to cold defaults.
            lane.ngram_adaptive = rs->ngram_adaptive;
        } else {
            lane.pos            = static_cast<std::int32_t>(lane.reused_tokens);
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

    const std::uint8_t* pause_snapshot_hidden_ptr(std::uint32_t lane_idx) const noexcept {
        const Lane& lane = lanes[lane_idx];
        // The state of an unfinished replay is short of the frontier: it is not a snapshot of it.
        if (lane.replaying) { return nullptr; }
        if (lane.decode_ready) {
            if (last_hiddens == nullptr || lane.pos <= 0 || lane.pos != states[lane_idx].position) {
                return nullptr;
            }
            return last_hiddens + static_cast<std::size_t>(lane_idx) * H * 2;
        }
        const std::uint32_t st_pos =
            static_cast<std::uint32_t>(std::max<std::int32_t>(0, states[lane_idx].position));
        if (lane.prefill_cursor == 0U || lane.prefill_cursor != st_pos) { return nullptr; }
        if (lane.prefill_have_carry && d_prefill_carry != nullptr) {
            return d_prefill_carry + static_cast<std::size_t>(lane_idx) * H * 2;
        }
        if (lane.prefill_cursor == lane.reused_tokens && lane.saved_prefix_hidden != nullptr) {
            return lane.saved_prefix_hidden;
        }
        return nullptr;
    }

    ContextProgress poll_context() {
        ContextProgress p;
        if (pausing) {
            p.kind         = ContextOperationKind::Pause;
            pausing        = false;
            Lane& lane     = lanes[pausing_lane];
            // A lane paused inside its replay still owes the frontier and phase of its first pause.
            const bool was_decode_ready = lane.replaying ? lane.resume_was_decode_ready : lane.decode_ready;
            const std::uint32_t frontier =
                lane.replaying      ? lane.replay_target
                : lane.decode_ready ? static_cast<std::uint32_t>(std::max<std::int32_t>(0, lane.pos))
                                    : lane.prefill_cursor;
            auto rs = std::make_unique<ResumeStateImpl>();
            rs->history = lane.history_tokens;
            rs->begin = lane.begin;
            const std::uint32_t take_len =
                std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(lane.history_tokens.size()));
            rs->tokens.assign(lane.history_tokens.begin(), lane.history_tokens.begin() + take_len);
            rs->images     = lane.images;
            rs->image_tags = lane.image_tags;
            rs->prompt_len                    = static_cast<std::uint32_t>(lane.prompt.size());
            rs->generated                     = lane.generated;
            rs->last                          = lane.last;
            rs->was_decode_ready              = was_decode_ready;
            rs->prefill_ns                    = lane.prefill_ns;
            rs->decode_ns                     = lane.decode_ns;
            rs->speculative_rounds            = lane.speculative_rounds;
            rs->speculative_drafted           = lane.speculative_drafted;
            rs->speculative_accepted          = lane.speculative_accepted;
            rs->speculative_fallbacks         = lane.speculative_fallbacks;
            rs->tree_rounds                   = lane.tree_rounds;
            rs->tree_side_rounds              = lane.tree_side_rounds;
            rs->tree_side_accepted_tokens     = lane.tree_side_accepted_tokens;
            rs->ngram_rounds                  = lane.ngram_rounds;
            rs->ngram_drafted                 = lane.ngram_drafted;
            rs->ngram_accepted                = lane.ngram_accepted;
            rs->speculative_accepted_at       = lane.speculative_accepted_at;
            rs->speculative_full_rounds_by_length = lane.speculative_full_rounds_by_length;
            rs->ngram_adaptive                = lane.ngram_adaptive;
            rs->mtp_accept                    = lane.mtp_accept;
            rs->dflash_cal                    = lane.dflash_cal;
            rs->dflash_cal_inited             = lane.dflash_cal_inited;
            rs->dflash_auto_rounds            = lane.dflash_auto_rounds;
            const std::uint8_t* h_ptr = pause_snapshot_hidden_ptr(pausing_lane);
            save_prefix_snapshot(pausing_lane, rs->tokens, h_ptr, false);
            free_lane_vision(lane);
            release_lane_ngram(lane);
            release_lane_kv(pausing_lane);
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
        std::array<std::uint32_t, kMaximumConcurrency> lane_targets{};
        for (const ExecutionUnit& u : units) {
            const std::uint32_t ln = ContractAccess::lane(u.sequence);
            if (ContractAccess::owner(u.sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
                lanes[ln].epoch != ContractAccess::epoch(u.sequence)) {
                runtime::ResourceReservation out;
                out.reserved = false;
                out.shortage = runtime::ContextResourceUsage{};
                return out;
            }
            const Lane& lane = lanes[ln];
            const auto& st   = states[ln];
            std::uint32_t end_pos = 0U;
            if (u.kind == ExecutionUnitKind::Prefill) {
                const auto n = static_cast<std::uint32_t>(lane.prompt.size());
                const std::uint32_t rem = n > lane.prefill_cursor ? n - lane.prefill_cursor : 0U;
                end_pos = lane.prefill_cursor + std::min<std::uint32_t>(prefill_chunk, rem);
            } else if (u.kind == ExecutionUnitKind::Replay) {
                const std::uint32_t rem =
                    lane.replay_target > lane.replay_cursor ? lane.replay_target - lane.replay_cursor : 0U;
                end_pos = lane.replay_cursor + std::min<std::uint32_t>(prefill_chunk, rem);
            } else if (u.kind == ExecutionUnitKind::Control) {
                const std::uint32_t cur =
                    static_cast<std::uint32_t>(std::max<std::int32_t>(0, std::max(lane.pos, st.position)));
                end_pos = cur + u.tokens;
            } else if (u.kind == ExecutionUnitKind::Decode) {
                // UnitKind::Decode carries the full remaining output budget in `u.tokens`; one
                // verify round consumes at most 32 positions (plus safety margin).
                const std::uint32_t cur =
                    static_cast<std::uint32_t>(std::max<std::int32_t>(0, std::max(lane.pos, st.position)));
                end_pos = cur + 32U;
            }
            const std::uint32_t target = kv_target_for_span(end_pos);
            lane_targets[ln]           = std::max(lane_targets[ln], target);
        }
        if (vmm_kv_pool) {
            std::uint32_t total_need = 0U;
            for (std::uint32_t ln = 0; ln < lanes.size(); ++ln) {
                if (lane_targets[ln] > 0U) {
                    total_need += vmm_kv_pool->additional_chunks_needed(ln, lane_targets[ln]);
                }
            }
            const std::uint32_t avail = vmm_kv_pool->free_chunks();
            if (total_need > avail) {
                runtime::ResourceReservation out;
                out.reserved               = false;
                out.shortage.main_kv_pages = total_need - avail;
                return out;
            }
            for (std::uint32_t ln = 0; ln < lanes.size(); ++ln) {
                if (lane_targets[ln] > 0U && !ensure_lane_kv(ln, lane_targets[ln])) {
                    runtime::ResourceReservation out;
                    out.reserved               = false;
                    out.shortage.main_kv_pages = std::max<std::uint32_t>(1U, total_need - avail);
                    return out;
                }
            }
        }
        for (const ExecutionUnit& u : units) {
            if (u.kind == ExecutionUnitKind::Decode) {
                lanes[ContractAccess::lane(u.sequence)].step_budget = u.tokens;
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
        lane.vision_img_encoded.clear();
        lane.vision_layout_ready = false;
        lane.vision_encoded      = false;
    }

    void ensure_lane_vision_layout(Lane& lane, std::uint32_t from_pos) {
        if (lane.images.empty() || lane.vision_layout_ready) { return; }
        lane.vision_emb_offsets.assign(lane.images.size(), UINT32_MAX);
        lane.vision_img_encoded.assign(lane.images.size(), 0U);
        std::uint64_t total_nm = 0;
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            const auto& img = lane.images[i];
            if (img.first_token + img.token_count <= from_pos) { continue; }
            lane.vision_emb_offsets[i] = static_cast<std::uint32_t>(total_nm);
            total_nm += static_cast<std::uint64_t>(img.merged_tokens());
        }
        lane.vision_layout_ready = true;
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
            void* ptr = nullptr;
            if (!try_prefix_cuda_malloc(&ptr, need)) {
                throw std::runtime_error("nemochonk program: the vision embeddings alloc: out of memory");
            }
            lane.vision_emb_buf = static_cast<std::uint8_t*>(ptr);
            lane.vision_emb_cap = need;
        }
    }

    std::uint32_t cap_chunk_for_vision_share(Lane& lane, std::uint32_t begin, std::uint32_t count,
                                             std::uint32_t max_new_images = 2U) {
        ensure_lane_vision_layout(lane, begin);
        if (lane.vision_encoded || count <= 1U) { return count; }
        const std::uint32_t end = begin + count;
        std::uint32_t seen_new  = 0U;
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            if (lane.vision_emb_offsets[i] == UINT32_MAX || lane.vision_img_encoded[i] != 0U) {
                continue;
            }
            const auto& img              = lane.images[i];
            const std::uint32_t img_end  = img.first_token + img.token_count;
            if (img_end <= begin) { continue; }
            if (img.first_token >= end) { break; }
            ++seen_new;
            if (seen_new > max_new_images && img.first_token > begin) {
                return std::min(count, img.first_token - begin);
            }
        }
        return count;
    }

    void encode_chunk_vision_images(Lane& lane, std::uint32_t begin, std::uint32_t count) {
        if (lane.images.empty() || lane.vision_encoded || count == 0U) { return; }
        ensure_lane_vision_layout(lane, begin);
        if (lane.vision_encoded) { return; }
        const std::uint32_t end = begin + count;
        bool all_done           = true;
        for (std::size_t i = 0; i < lane.images.size(); ++i) {
            const std::uint32_t off = lane.vision_emb_offsets[i];
            if (off == UINT32_MAX || lane.vision_img_encoded[i] != 0U) { continue; }
            const auto& img = lane.images[i];
            if (img.first_token + img.token_count <= begin || img.first_token >= end) {
                all_done = false;
                continue;
            }
            const std::int32_t nm = img.merged_tokens();
            Tensor img_out(lane.vision_emb_buf + static_cast<std::size_t>(off) * H * 2U,
                           DType::BF16, {H, nm});
            execution::VisionImageInput input{
                .patch_height = img.patch_height,
                .patch_width  = img.patch_width,
                .patches      = *img.patches,
            };
            execution::encode_vision_image(params, config, input, img_out, *arena, stream);
            lane.vision_img_encoded[i] = 1U;
        }
        if (all_done) { lane.vision_encoded = true; }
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
                                    runtime::TokenMaskProvider* masks = nullptr,
                                    runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit,
                                                failed_timing);
        TimingScope timing_scope(*this, &timing);
        PrefillProgress progress;
        Lane& lane = lane_for(sequence);
        const auto prefill_start = std::chrono::steady_clock::now();
        const auto n = static_cast<std::uint32_t>(lane.prompt.size());
        const std::uint32_t reused = lane.reused_tokens;
        progress.summary = lane.begin;
        if (lane.decode_ready || lane.prefill_cursor > n) {
            throw std::logic_error("nemochonk prefill: the prompt was already prefilled");
        }
        if (n == 0 || n > max_context) {
            throw std::invalid_argument("nemochonk prefill: the prompt is empty or exceeds max_context");
        }
        const std::uint32_t idx = lane_index_of(lane);
        if (lane.prefill_cursor == n) {
            // Exact-length prefix cache hit (or replay reaching the full prompt frontier):
            // KV, GDP state, and last-token hidden state are already populated; sample token 0.
            const std::uint8_t* last_col =
                lane.saved_prefix_hidden != nullptr
                    ? lane.saved_prefix_hidden
                    : (lane.prefill_have_carry && d_prefill_carry != nullptr
                           ? d_prefill_carry + static_cast<std::size_t>(idx) * H * 2
                           : nullptr);
            if (last_col == nullptr) {
                throw std::logic_error("nemochonk prefill: exact-length reuse lacks saved hidden");
            }
            auto& st = state_for(idx);
            lane.pos       = st.position;
            lane.processed = n;
            progress.processed_prompt_tokens = 0U;
            free_lane_vision(lane);
            st.mtp_position = st.position > 0 ? st.position - 1 : 0;
            if (last_hiddens != nullptr) {
                check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                           last_col, static_cast<std::size_t>(H) * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the exact-reuse last_hidden copy");
            }
            auto scope = arena->scope();
            runtime::PendingRowFailure prefill_failure = runtime::PendingRowFailure::None;
            const bool row_constrained = masks != nullptr && masks->constrained(0);
            const bool row_banned      = masks != nullptr && masks->reasoning_ban(0).active();
            if (!row_banned && is_lane_greedy_screened(lane)) {
                Tensor x(const_cast<std::uint8_t*>(last_col), DType::BF16, {H, 1});
                Tensor out_tok(d_batch_argmax, DType::I32, {1});
                if (has_tiered_target_head()) {
                    ops::tiered_lm_head_argmax(x, Tensor{}, params.output_head.weight,
                                               *params.output_head_tiered, out_tok, *arena, stream);
                } else {
                    ops::screened_head_argmax_fp8(x, params.output_head.weight,
                                                  *params.output_head_screen, vocab,
                                                  ops::ScreenedHeadPolicy{}, out_tok, *arena,
                                                  stream);
                }
                bool dead             = false;
                std::uint32_t* h_slot = h_masks + static_cast<std::size_t>(idx) * mask_words;
                if (row_constrained) {
                    const std::uint64_t dead_bits =
                        masks->fill(0, {}, std::span<std::uint32_t>(h_slot, mask_words));
                    dead = (dead_bits & 1ULL) != 0ULL;
                }
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    init_lane_ngram(lane, lane.prompt);
                }
                mtp_io_host->scalar_tok = 0;
                check_cuda(cudaMemcpyAsync(&mtp_io_host->scalar_tok, d_batch_argmax, sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the exact-reuse screened argmax copy");
                sync_stream("the exact-reuse screened argmax wait");
                const TokenId value = mtp_io_host->scalar_tok;
                if (!row_constrained || mask_word_allows(h_slot, value)) {
                    lane.pending    = value;
                    prefill_failure = dead ? runtime::PendingRowFailure::ConstraintDeadEnd
                                           : runtime::PendingRowFailure::None;
                } else {
                    prefill_failure = sample_masked_column_fallback(
                        idx, last_col, h_slot, dead, masks, 0, lane.pending);
                }
            } else {
                project_head(last_col, idx);
                bool dead = false;
                const ops::SamplingMask mask = fill_row_mask(masks, 0, idx, dead);
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    init_lane_ngram(lane, lane.prompt);
                }
                prefill_failure = sample_lane(idx, masks, 0, &mask, dead);
            }
            lane.decode_ready = true;
            progress.complete = true;
            progress.pending.emplace(make_pending(sequence, lane, prefill_failure));
            lane.prefill_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - prefill_start)
                    .count());
            progress.timing = timing.finish();
            return progress;
        }
        // IdleWidePrefill: run full prefill_chunk when decode_share == 0 (no prefill/decode
        // sharing) or no other lane is decode-ready. When decode_share > 0 and another lane is
        // decode-ready on a multi-chunk prompt, step in 8192-token chunks (~1.25 s at ~6.4k tok/s
        // on 512-expert MoE vs ~4.0k at 2048 and 3.0 s stalls at 20480) to interleave decode
        // cleanly without starving MoE batching.
        const std::uint32_t begin     = lane.prefill_cursor;
        const std::uint32_t remaining = n - begin;
        const bool share_with_decode  = (options.decode_share > 0.0) && other_lane_decoding(idx);
        const std::uint32_t step_chunk =
            (options.fast_paths.idle_wide_prefill && share_with_decode &&
             remaining > prefill_chunk)
                ? std::min<std::uint32_t>(prefill_chunk, 8192U)
                : prefill_chunk;
        std::uint32_t count    = std::min(step_chunk, remaining);
        if (share_with_decode && !lane.images.empty() && !lane.vision_encoded) {
            count = cap_chunk_for_vision_share(lane, begin, count, 2U);
        }
        bool is_structural_tap = false;
        if (options.context_cache_enabled && lane.options && lane.options->allow_prefix_reuse) {
            for (const std::uint32_t tap : lane.tap_frontiers) {
                if (tap <= begin || tap >= n || tap > max_cached_tokens) { continue; }
                if ((tap - begin) < 128U || (tap - begin) >= count) { continue; }
                if (tags_cut_mid_image(lane.image_tags, tap)) { continue; }
                if (has_prefix_snapshot_at(lane.prompt, tap, lane.image_tags)) { continue; }
                count             = tap - begin;
                is_structural_tap = true;
                break;
            }
        }
        const bool is_final = (begin + count >= n);
        if (!ensure_lane_kv(idx, kv_target_for_span(begin + count))) {
            throw std::runtime_error("nemochonk prefill: VMM KV pool exhausted");
        }
        encode_chunk_vision_images(lane, begin, count);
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
            upload_prefill_ids(ids_part.data, lane.prompt.data() + begin, count,
                               "the prompt ids chunk copy");
            const auto vision_ov = build_chunk_vision_overlay(lane, begin, count, *arena);
            if (options.lossless) {
                execution::lossless_trunk_forward(params, ids_part, &st, hidden_part, *arena,
                                                  stream, options.design_reference, nullptr, -1,
                                                  expert_cache.get());
            } else {
                execution::prefill_forward(params, config, ids_part, hidden_part, nullptr, *arena,
                                           execution, &st, &moe_side, options.fast_paths,
                                           vision_ov ? &(*vision_ov) : nullptr, dflash_sink_ptr(),
                                           expert_cache.get());
            }
            if (dflash2_draft_tokens > 0U) {
                materialize_dflash2_single(idx, static_cast<std::int32_t>(begin),
                                           static_cast<std::int32_t>(count));
            }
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
            }
            if (!is_final && d_prefill_carry != nullptr &&
                ((mtp_draft_tokens > 0 && params.mtp.has_value()) ||
                 (options.context_cache_enabled && options.fast_paths.preemption))) {
                check_cuda(cudaMemcpyAsync(carry_h.data,
                                           static_cast<const std::uint8_t*>(hidden_part.data) +
                                               static_cast<std::size_t>(count - 1) * H * 2,
                                           static_cast<std::size_t>(H) * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "the prefill carry hidden copy");
                lane.prefill_have_carry = true;
            }
            const std::uint32_t next_pos = begin + count;
            lane.prefill_cursor = next_pos;
            lane.processed += count;
            lane.pos = st.position;
            progress.processed_prompt_tokens = count;
            const std::uint8_t* last_col = static_cast<const std::uint8_t*>(hidden_part.data) +
                                           static_cast<std::size_t>(count - 1) * H * 2;
            const bool want_prefix_snapshot =
                lane.options && lane.options->allow_prefix_reuse &&
                next_pos <= max_cached_tokens && (is_final || is_structural_tap);
            if (!is_final) {
                // Save structural tap snapshots on intermediate chunks (avoid mid-prefill periodic
                // taps that churn kMaxPrefixEntries and evict live conversations).
                if (want_prefix_snapshot) {
                    std::vector<TokenId> prefix_toks(lane.prompt.begin(),
                                                     lane.prompt.begin() + next_pos);
                    save_prefix_snapshot(idx, prefix_toks, last_col, is_structural_tap);
                }
                progress.complete = false;
                lane.prefill_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - prefill_start)
                        .count());
                progress.timing = timing.finish();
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
            const bool row_constrained = masks != nullptr && masks->constrained(0);
            const bool row_banned      = masks != nullptr && masks->reasoning_ban(0).active();
            const std::uint8_t* snap_h =
                last_hiddens != nullptr ? (last_hiddens + static_cast<std::size_t>(idx) * H * 2)
                                        : last_col;
            if (!row_banned && is_lane_greedy_screened(lane)) {
                Tensor x(const_cast<std::uint8_t*>(last_col), DType::BF16, {H, 1});
                Tensor out_tok(d_batch_argmax, DType::I32, {1});
                if (has_tiered_target_head()) {
                    ops::tiered_lm_head_argmax(x, Tensor{}, params.output_head.weight,
                                               *params.output_head_tiered, out_tok, *arena, stream);
                } else {
                    ops::screened_head_argmax_fp8(x, params.output_head.weight,
                                                  *params.output_head_screen, vocab,
                                                  ops::ScreenedHeadPolicy{}, out_tok, *arena,
                                                  stream);
                }
                mtp_io_host->scalar_tok = 0;
                check_cuda(cudaMemcpyAsync(&mtp_io_host->scalar_tok, d_batch_argmax, sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the prefill screened argmax copy");
                check_cuda(cudaEventRecord(prefill_tok0_done, stream),
                           "the prefill screened tok0 event record");
                // Overlap CPU grammar mask fill, n-gram SuffixAutomaton ingest, and stream-ordered
                // prefix snapshot allocation with GPU prefill + screened argmax; snapshot D2D
                // copies queue behind `prefill_tok0_done` so token-0 returns before they complete.
                bool dead             = false;
                std::uint32_t* h_slot = h_masks + static_cast<std::size_t>(idx) * mask_words;
                if (row_constrained) {
                    const std::uint64_t dead_bits =
                        masks->fill(0, {}, std::span<std::uint32_t>(h_slot, mask_words));
                    dead = (dead_bits & 1ULL) != 0ULL;
                }
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    init_lane_ngram(lane, lane.prompt);
                }
                if (want_prefix_snapshot) {
                    save_prefix_snapshot(idx, lane.prompt, snap_h, /*is_endpoint=*/false);
                }
                sync_event(prefill_tok0_done, "the prefill screened argmax wait");
                const TokenId value = mtp_io_host->scalar_tok;
                if (!row_constrained || mask_word_allows(h_slot, value)) {
                    lane.pending    = value;
                    prefill_failure = dead ? runtime::PendingRowFailure::ConstraintDeadEnd
                                           : runtime::PendingRowFailure::None;
                } else {
                    prefill_failure = sample_masked_column_fallback(
                        idx, last_col, h_slot, dead, masks, 0, lane.pending);
                }
            } else {
                project_head(last_col, idx);
                // Overlap CPU grammar mask compilation/generation with GPU prefill + head projection.
                bool dead = false;
                const ops::SamplingMask mask = fill_row_mask(masks, 0, idx, dead);
                const bool sample_dead =
                    enqueue_sample_lane_from(idx, logits_tensor(idx), masks, 0, &mask, dead);
                check_cuda(cudaEventRecord(prefill_tok0_done, stream),
                           "the prefill sampled tok0 event record");
                if (ngram_draft_tokens > 0 && !lane.ngram_ingested) {
                    init_lane_ngram(lane, lane.prompt);
                }
                if (want_prefix_snapshot) {
                    save_prefix_snapshot(idx, lane.prompt, snap_h, /*is_endpoint=*/false);
                }
                sync_event(prefill_tok0_done, "the prefill sampled token wait");
                prefill_failure = finish_sample_lane(idx, sample_dead);
            }
            lane.decode_ready = true;
            progress.complete = true;
            progress.pending.emplace(make_pending(sequence, lane, prefill_failure));
        }
        lane.prefill_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - prefill_start).count());
        progress.timing = timing.finish();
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

    // Batched multi-lane DFlash2 block-diffusion speculative round (`B * (K + 1) <= 64`):
    // One parallel 5-layer block proposal (captured CUDA Graph per (B, W_prop)) followed by
    // target verification (screened greedy argmax, compact screened-head sparse block verification,
    // or full-vocab lossless sparse block verification with grammar/reasoning-ban support),
    // optional opt-in draft expert pruning (`INFERNIX_DRAFT_EXPERT_PRUNE > 0` when fast paths are
    // enabled), GDP replay commit, and DFlash2 hybrid KV context materialization.
    bool run_dflash2_batch(std::span<const SequenceHandle> sequences,
                           runtime::TokenMaskProvider* masks = nullptr) {
        const std::size_t rows = sequences.size();
        if (rows == 0 || rows > kMaximumConcurrency || dflash2_draft_tokens == 0U ||
            dflash2_drafter == nullptr) {
            return false;
        }
        if (rows > 1 && !options.fast_paths.batched_decode) { return false; }

        static const float s_draft_prune         = parse_env_float_nonneg("INFERNIX_DRAFT_EXPERT_PRUNE");
        static const std::int32_t s_draft_budget = []() -> std::int32_t {
            const char* raw = std::getenv("INFERNIX_DRAFT_EXPERT_BUDGET");
            if (raw == nullptr || raw[0] == '\0') { return -1; }
            char* end         = nullptr;
            const long parsed = std::strtol(raw, &end, 10);
            return (end != raw && parsed >= 0 && parsed <= 1024) ? static_cast<std::int32_t>(parsed) : -1;
        }();
        auto parse_env_mass_cap = [](const char* name) -> float {
            const float v = parse_env_float_nonneg(name);
            return (v > 0.0F && v < ops::kSigmoidRouterMaxMassCap) ? v : 0.0F;
        };
        static const float s_decode_cap  = parse_env_mass_cap("INFERNIX_DECODE_MOE_MASS_CAP");
        static const float s_prefill_cap = parse_env_mass_cap("INFERNIX_PREFILL_MOE_MASS_CAP");
        const bool allow_draft_prune     = !options.reproducible;
        const bool draft_prune_active    = allow_draft_prune && (s_draft_prune > 0.0F || s_draft_budget >= 0);

        std::array<std::uint32_t, kMaximumConcurrency> lane_ids{};
        std::array<execution::SequenceState*, kMaximumConcurrency> st_ptrs{};
        std::array<execution::GdpReplayRecord*, kMaximumConcurrency> rep_ptrs{};
        std::array<std::int32_t, kMaximumConcurrency> start_pos{};
        std::array<TokenId, kMaximumConcurrency> h_anchors{};

        const std::size_t max_total_cols = draft_prune_active ? 32U : 16U;
        const std::uint32_t max_k_budget =
            static_cast<std::uint32_t>(std::max<std::size_t>(1U, max_total_cols / rows) - 1U);
        std::uint32_t K_prop = std::min<std::uint32_t>(dflash2_draft_tokens, max_k_budget);
        if (options.dflash2_draft_tokens_auto) {
            // Keep `B * K_prop <= 8` across all concurrencies so DFlash2's proposal head always
            // stays inside the double-buffered `tiered_tc_top32_m8` kernel (459 us on GB10).
            if (rows == 1U) {
                K_prop = std::min<std::uint32_t>(K_prop, 7U);
            } else if (rows == 2U) {
                double min_p = 1.0;
                for (std::size_t b = 0; b < 2U; ++b) {
                    const auto& lt = lane_for(sequences[b]).mtp_accept;
                    const double lp = (lt.rounds >= 2U) ? lt.pooled() : 0.56;
                    min_p = std::min(min_p, lp);
                }
                K_prop = std::min<std::uint32_t>(K_prop, (min_p >= 0.62) ? 4U : 3U);
            } else if (rows <= 4U) {
                K_prop = std::min<std::uint32_t>(K_prop, 2U);
            } else {
                K_prop = std::min<std::uint32_t>(K_prop, 1U);
            }
        }

        bool all_greedy_unpenalized = true;
        bool any_greedy_unpenalized = false;
        bool any_constrained        = false;
        bool any_banned             = false;
        bool any_dry                = false;
        std::uint32_t min_rounds    = UINT32_MAX;
        for (std::size_t b = 0; b < rows; ++b) {
            Lane& lane = lane_for(sequences[b]);
            if (!lane.options) { return false; }
            const bool row_constrained = masks != nullptr && masks->constrained(b);
            const bool row_banned      = masks != nullptr && masks->reasoning_ban(b).active();
            const bool row_dry         = runtime::dry_active(lane.options->sampling);
            any_constrained            = any_constrained || row_constrained;
            any_banned                 = any_banned || row_banned;
            any_dry                    = any_dry || row_dry;
            const bool greedy_plain =
                !row_constrained && !row_banned && !row_dry &&
                !(lane.options->sampling.temperature > 0.0F) &&
                lane.options->sampling.presence_penalty == 0.0F &&
                lane.options->sampling.frequency_penalty == 0.0F;
            if (greedy_plain) {
                any_greedy_unpenalized = true;
            } else {
                all_greedy_unpenalized = false;
            }
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[b]));
            if (idx >= gdp_replay_records.size() || gdp_replay_records[idx].gdp_layers <= 0) {
                return false;
            }
            lane_ids[b]  = idx;
            st_ptrs[b]   = &state_for(idx);
            rep_ptrs[b]  = bind_gdp_replay_row(b, idx);
            start_pos[b] = st_ptrs[b]->position;
            h_anchors[b] = lane.last;
            min_rounds   = std::min(min_rounds, lane.mtp_accept.rounds);
            const std::uint32_t max_fit =
                (start_pos[b] + 1 < static_cast<std::int32_t>(max_context))
                    ? static_cast<std::uint32_t>(max_context - start_pos[b] - 1)
                    : 0U;
            const std::uint32_t output_left =
                lane.options->requested_output_tokens > lane.generated
                    ? lane.options->requested_output_tokens - lane.generated
                    : 0U;
            const std::uint32_t licensed_left =
                lane.step_budget > 0U ? std::min(output_left, lane.step_budget) : output_left;
            const std::uint32_t budget_fit = licensed_left > 0U ? licensed_left - 1U : 0U;
            K_prop = std::min({K_prop, max_fit, budget_fit});
        }
        if (K_prop == 0U) { return false; }

        const std::int32_t B = static_cast<std::int32_t>(rows);
        const bool use_screened_head =
            options.fast_paths.screened_lm_head && has_target_screen_head();

        // Zero-extra-pass Tree-DFlash2 verification (candidate_selector_tree + GDP SMEM tree scan
        // + DSA tree masking + UniVer/recursive-rejection tree accept). Disabled under
        // --reproducible, constrained grammar, DRY, or explicit INFERNIX_NEMOCHONK_TREE=0.
        if (use_screened_head && !any_constrained && !any_dry && !options.reproducible) {
            struct TreeOverride {
                bool parsed  = false;
                bool disable = false;
                std::int32_t nodes = 0, depth = 0, paths = 0;
            };
            static const TreeOverride s_tree_env = []() {
                TreeOverride ov{};
                const char* s = std::getenv("INFERNIX_NEMOCHONK_TREE");
                if (s == nullptr || s[0] == '\0') { return ov; }
                ov.parsed = true;
                if (s[0] == '0' && s[1] == '\0') {
                    ov.disable = true;
                    return ov;
                }
                int n = 0, d = 0, p = 0;
                if (std::sscanf(s, "%d,%d,%d", &n, &d, &p) == 3 && n >= 4 && n <= 16 && d >= 1 &&
                    d <= 15 && n >= d + 2 && p >= 2 && p <= 8) {
                    ov.nodes = n;
                    ov.depth = d;
                    ov.paths = p;
                }
                return ov;
            }();
            static const int s_univer_env = []() {
                const char* s = std::getenv("INFERNIX_NEMOCHONK_UNIVER");
                if (s == nullptr || s[0] == '\0') return -1;
                return (s[0] == '0') ? 0 : 1;
            }();

            ops::SpeculativeTreeShape tree_shape{};
            const std::uint32_t req_nodes = options.draft_tree_nodes[static_cast<std::size_t>(B - 1)];
            if (req_nodes >= 4U && req_nodes <= 16U &&
                static_cast<std::size_t>(B) * req_nodes <= 64U) {
                const std::uint32_t md =
                    std::min<std::uint32_t>({dflash2_draft_tokens, req_nodes - 2U, 7U});
                tree_shape.nodes      = static_cast<std::int32_t>(req_nodes);
                tree_shape.main_depth = static_cast<std::int32_t>(md);
                tree_shape.paths      = static_cast<std::int32_t>(
                    std::clamp<std::uint32_t>(options.draft_tree_paths, 2U, 8U));
            } else if (!s_tree_env.disable) {
                if (s_tree_env.nodes > 0 && B == 1) {
                    tree_shape.nodes      = s_tree_env.nodes;
                    tree_shape.main_depth = std::min<std::int32_t>(
                        s_tree_env.depth, static_cast<std::int32_t>(dflash2_draft_tokens));
                    tree_shape.paths      = s_tree_env.paths;
                } else if (options.draft_tree_auto) {
                    static const bool s_batch_trees = []() {
                        const char* s = std::getenv("INFERNIX_DFLASH_BATCH_TREES");
                        return (s != nullptr && s[0] == '1');
                    }();
                    if (B == 1) {
                        const auto& lt = lanes[lane_ids[0]].mtp_accept;
                        const double p = (lt.rounds >= 2U) ? lt.pooled() : 0.56;
                        if (p < 0.48) {
                            tree_shape.nodes      = 5;
                            tree_shape.main_depth = 3;
                            tree_shape.paths      = 2;
                        } else if (p < 0.64) {
                            tree_shape.nodes      = 7;
                            tree_shape.main_depth = 3;
                            tree_shape.paths      = 4;
                        } else {
                            tree_shape.nodes      = 8;
                            tree_shape.main_depth = 5;
                            tree_shape.paths      = 3;
                        }
                    } else if (s_batch_trees && B == 2) {
                        tree_shape.nodes      = 5;
                        tree_shape.main_depth = 3;
                        tree_shape.paths      = 2;
                    } else if (s_batch_trees && B <= 4) {
                        tree_shape.nodes      = 4;
                        tree_shape.main_depth = 2;
                        tree_shape.paths      = 2;
                    }
                }
            }
            if (tree_shape.nodes >= 4 && tree_shape.nodes <= 16 &&
                tree_shape.main_depth >= 1 && tree_shape.nodes >= tree_shape.main_depth + 2 &&
                static_cast<std::size_t>(B) * static_cast<std::size_t>(tree_shape.nodes) <= 64U) {
                bool fits_all = true;
                for (std::int32_t b = 0; b < B; ++b) {
                    const Lane& lane = lanes[lane_ids[b]];
                    const std::uint32_t output_left =
                        lane.options->requested_output_tokens > lane.generated
                            ? lane.options->requested_output_tokens - lane.generated
                            : 0U;
                    const std::uint32_t licensed_left =
                        lane.step_budget > 0U ? std::min(output_left, lane.step_budget) : output_left;
                    if (start_pos[b] + tree_shape.nodes > static_cast<std::int32_t>(max_context) ||
                        licensed_left < static_cast<std::uint32_t>(tree_shape.main_depth + 1)) {
                        fits_all = false;
                        break;
                    }
                }
                if (fits_all) {
                    tree_shape.transport = (s_univer_env >= 0) ? (s_univer_env != 0)
                                                               : options.fast_paths.univer_trees;
                    const std::int32_t W_tree = tree_shape.nodes;
                    const std::int32_t K_tree = W_tree - 1;
                    const std::int32_t D_main = tree_shape.main_depth;
                    const std::int32_t W_prop_t = D_main + 1;
                    const std::int32_t T_tot  = B * W_tree;
                    constexpr std::int32_t C  = ops::kSparseSpeculativeCandidates;

                    auto* h_anc   = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_anchors);
                    auto* h_front = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_frontiers);
                    auto* h_valid = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_valid);
                    auto* h_slots = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_slots);
                    auto* h_dcfg =
                        reinterpret_cast<ops::SamplingConfig*>(dflash_io_host + dflash_off_configs);
                    auto* h_text =
                        reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_tree_extents);
                    auto* h_hints =
                        reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_ngram_hints);
                    auto* h_mlens =
                        reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_ngram_mlens);
                    static const bool s_dflash_ngram_hints = []() {
                        const char* s = std::getenv("INFERNIX_DFLASH_NGRAM_HINTS");
                        if (s == nullptr || s[0] == '\0') return true;
                        return s[0] != '0';
                    }();
                    const bool fill_hints =
                        s_dflash_ngram_hints && !options.reproducible && ngram_draft_tokens > 0U;
                    std::array<ops::SamplingConfig, kMaximumConcurrency> target_cfgs{};
                    std::array<std::int32_t, kMaximumConcurrency> h_lengths{}, h_anc_i32{};
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::uint32_t idx = lane_ids[b];
                        const auto& ro          = *lanes[idx].options;
                        for (std::int32_t k = 0; k < 16; ++k) { h_hints[b * 16 + k] = -1; }
                        h_mlens[b] = 0;
                        if (fill_hints && lanes[idx].ngram && !lanes[idx].history_tokens.empty()) {
                            const auto& hist = lanes[idx].history_tokens;
                            const std::size_t h_len = std::min<std::size_t>(hist.size(), 64U);
                            const auto tail = std::span<const TokenId>(
                                hist.data() + hist.size() - h_len, h_len);
                            const std::uint32_t min_hint_match =
                                lanes[idx].ngram_adaptive.effective_min_match(5U);
                            const auto m = lanes[idx].ngram->propose(
                                tail, static_cast<std::uint32_t>(D_main), min_hint_match);
                            if (m.matched >= min_hint_match && !m.tokens.empty()) {
                                h_mlens[b] = static_cast<std::int32_t>(m.matched);
                                const std::size_t n_tok =
                                    std::min<std::size_t>(m.tokens.size(), static_cast<std::size_t>(D_main));
                                for (std::size_t k = 0; k < n_tok; ++k) {
                                    h_hints[b * 16 + static_cast<std::int32_t>(k)] = m.tokens[k];
                                }
                            }
                        }
                        h_anc[b]                = h_anchors[b];
                        h_front[b]              = start_pos[b];
                        h_valid[b]              = W_prop_t;
                        h_slots[b]              = static_cast<std::int32_t>(idx);
                        h_text[b]               = K_tree;
                        h_lengths[b]            = start_pos[b] + 1;
                        h_anc_i32[b]            = h_anchors[b];
                        ops::SamplingConfig cfg{};
                        cfg.temperature       = all_greedy_unpenalized ? 0.0F : ro.sampling.temperature;
                        cfg.top_k             = ro.sampling.top_k;
                        cfg.top_p             = ro.sampling.top_p;
                        cfg.min_p             = ro.sampling.min_p;
                        cfg.presence_penalty  = ro.sampling.presence_penalty;
                        cfg.frequency_penalty = ro.sampling.frequency_penalty;
                        cfg.seed              = ro.sampling.seed;
                        cfg.token_counts      = counts + static_cast<std::size_t>(idx) * vocab;
                        cfg.mask              = {};
                        cfg.nonfinite         = nullptr;
                        h_dcfg[b]             = cfg;
                        if (masks != nullptr) {
                            const runtime::ReasoningBan ban =
                                masks->reasoning_ban(static_cast<std::size_t>(b));
                            cfg.reasoning_close    = ban.close;
                            cfg.reasoning_ends[0]  = ban.ends[0];
                            cfg.reasoning_ends[1]  = ban.ends[1];
                            cfg.reasoning_withheld = ban.withheld;
                        }
                        h_configs[idx] = cfg;
                        target_cfgs[b] = cfg;
                    }
                    check_cuda(cudaMemcpyAsync(dflash_io_dev + dflash_off_anchors, h_anc,
                                               dflash_off_ctx_counts - dflash_off_anchors,
                                               cudaMemcpyHostToDevice, stream),
                               "the DFlash2 tree proposal inputs upload");
                    check_cuda(cudaMemcpyAsync(d_batch_configs, target_cfgs.data(),
                                               static_cast<std::size_t>(B) *
                                                   sizeof(ops::SamplingConfig),
                                               cudaMemcpyHostToDevice, stream),
                               "the DFlash2 tree target configs upload");
                    check_cuda(cudaMemcpyAsync(d_spec_lengths, h_lengths.data(),
                                               static_cast<std::size_t>(B) * 4U,
                                               cudaMemcpyHostToDevice, stream),
                               "the DFlash2 tree lengths upload");
                    check_cuda(cudaMemcpyAsync(d_spec_anchors, h_anc_i32.data(),
                                               static_cast<std::size_t>(B) * 4U,
                                               cudaMemcpyHostToDevice, stream),
                               "the DFlash2 tree anchors upload");

                    Tensor tree_rows_t(dflash_io_dev + dflash_off_tree_rows, DType::I32,
                                       {ops::kSpeculativeTreeRowWords, B});
                    Tensor tree_masks_t(dflash_io_dev + dflash_off_tree_masks, DType::I32,
                                        {W_tree, B});
                    Tensor tree_valid_t(dflash_io_dev + dflash_off_tree_valid, DType::I32, {B});
                    Tensor tree_extents_t(dflash_io_dev + dflash_off_tree_extents, DType::I32, {B});
                    Tensor drafts_t(dflash_io_dev + dflash_off_drafts, DType::I32, {K_tree, B});
                    Tensor cand_t(dflash_io_dev + dflash_off_candidates, DType::I32,
                                  {C, K_tree, B});
                    Tensor q_t(dflash_io_dev + dflash_off_proposal_q, DType::FP32, {C, K_tree, B});

                    std::int32_t max_front_t = 0;
                    for (std::int32_t b = 0; b < B; ++b) {
                        max_front_t = std::max(max_front_t, start_pos[b] + W_prop_t);
                    }
                    const std::uint32_t ctx_bucket_t = bucket_dflash_context(max_front_t);
                    const execution::DFlash2ProposalCall prop_call{
                        .anchors            = Tensor(dflash_io_dev + dflash_off_anchors, DType::I32, {B}),
                        .frontiers          = Tensor(dflash_io_dev + dflash_off_frontiers, DType::I32, {B}),
                        .valid_columns      = Tensor(dflash_io_dev + dflash_off_valid, DType::I32, {B}),
                        .slots              = Tensor(dflash_io_dev + dflash_off_slots, DType::I32, {B}),
                        .configs            = reinterpret_cast<const ops::SamplingConfig*>(
                                                  dflash_io_dev + dflash_off_configs),
                        .batch              = B,
                        .width              = W_prop_t,
                        .ids                = Tensor(dflash_io_dev + dflash_off_ids, DType::I32,
                                                     {W_prop_t, B}),
                        .positions          = Tensor(dflash_io_dev + dflash_off_positions, DType::I32,
                                                     {W_prop_t, B}),
                        .drafts             = drafts_t,
                        .candidates         = cand_t,
                        .proposal_q         = q_t,
                        .confidence         = Tensor{},
                        .tree_shape         = tree_shape,
                        .current_extents    = tree_extents_t,
                        .tree_rows          = tree_rows_t,
                        .tree_masks         = tree_masks_t,
                        .tree_valid_columns = tree_valid_t,
                        .max_context_hint   = ctx_bucket_t,
                        .ngram_hints        = Tensor(dflash_io_dev + dflash_off_ngram_hints, DType::I32, {16, B}),
                        .ngram_match_lens   = Tensor(dflash_io_dev + dflash_off_ngram_mlens, DType::I32, {B}),
                    };

                    if (options.use_cuda_graph) {
                        DFlashProposeGraph* slot = nullptr;
                        DFlashProposeGraph* lru  = &dflash_propose_graphs[0];
                        for (auto& g : dflash_propose_graphs) {
                            if (g.lru_tick < lru->lru_tick) { lru = &g; }
                            if (g.batch == B && g.width == W_prop_t && g.tree_nodes == W_tree &&
                                g.tree_paths == tree_shape.paths &&
                                g.tree_transport == tree_shape.transport &&
                                g.ctx_bucket == ctx_bucket_t) {
                                slot = &g;
                                break;
                            }
                        }
                        if (slot == nullptr) {
                            slot = lru;
                            if (slot->exec != nullptr) {
                                (void)cudaGraphExecDestroy(slot->exec);
                                slot->exec = nullptr;
                            }
                            slot->batch          = B;
                            slot->width          = W_prop_t;
                            slot->tree_nodes     = W_tree;
                            slot->tree_paths     = tree_shape.paths;
                            slot->tree_transport = tree_shape.transport;
                            slot->ctx_bucket     = ctx_bucket_t;
                            slot->warmed         = false;
                        }
                        slot->lru_tick = ++graph_lru_clock;
                        if (slot->exec != nullptr) {
                            check_cuda(cudaGraphLaunch(slot->exec, stream),
                                       "the DFlash2 tree propose graph launch");
                        } else if (!slot->warmed) {
                            dflash2_drafter->propose(prop_call);
                            slot->warmed = true;
                        } else {
                            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                                       "the DFlash2 tree propose graph begin capture");
                            bool capturing = true;
                            try {
                                dflash2_drafter->propose(prop_call);
                                cudaGraph_t raw = nullptr;
                                check_cuda(cudaStreamEndCapture(stream, &raw),
                                           "the DFlash2 tree propose graph end capture");
                                capturing = false;
                                check_cuda(cudaGraphInstantiate(&slot->exec, raw, nullptr, nullptr, 0),
                                           "the DFlash2 tree propose graph instantiate");
                                (void)cudaGraphDestroy(raw);
                            } catch (...) {
                                if (capturing) {
                                    cudaGraph_t discarded = nullptr;
                                    (void)cudaStreamEndCapture(stream, &discarded);
                                    if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
                                }
                                throw;
                            }
                            check_cuda(cudaGraphLaunch(slot->exec, stream),
                                       "the DFlash2 tree propose initial graph launch");
                        }
                    } else {
                        dflash2_drafter->propose(prop_call);
                    }

                    // Assemble verify ids [W_tree, B] directly on GPU using per-row live node counts
                    // (`tree_rows[b].nodes`) so columns >= nodes fall back to `anchors[b]`.
                    Tensor verify_ids_mat(d_batch_ids, DType::I32, {W_tree, B});
                    {
                        auto pscope    = arena->scope();
                        Tensor tmp_pos = arena->alloc(DType::I32, {W_tree, B});
                        Tensor tmp_rp  = arena->alloc(DType::I32, {W_tree, B});
                        ops::speculative_prepare_tree_verify_inputs(
                            prop_call.anchors, drafts_t, prop_call.frontiers, tree_rows_t,
                            verify_ids_mat, tmp_pos, tmp_rp, stream);
                    }

                    std::uint64_t base_mask = 0ULL;
                    std::uint64_t lead_mask = 0ULL;
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::uint32_t r0 = static_cast<std::uint32_t>(b * W_tree);
                        base_mask |= (1ULL << r0);
                        // Protect every tree draft column with `lead_experts` so accepted
                        // tok 2..W_tree-1 columns never collapse to k_floor=1 single expert.
                        for (std::int32_t t = 1;
                             t < W_tree && (r0 + static_cast<std::uint32_t>(t)) < 64U; ++t) {
                            lead_mask |= (1ULL << (r0 + static_cast<std::uint32_t>(t)));
                        }
                    }

                    constexpr std::int32_t kCompactCap = 64;
                    Tensor ids_t(d_batch_ids, DType::I32, {T_tot});
                    Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_tot});
                    execution::CompactHeadOutput compact_out{
                        .ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, T_tot}),
                        .logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, T_tot}),
                        .counts = Tensor(d_compact_counts, DType::I32, {T_tot}),
                    };
                    batch_stride = static_cast<std::uint32_t>(W_tree);

                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, W_tree, true, allow_draft_prune, base_mask,
                                                 ids_t.data, hid_t.data, nullptr, nullptr, st_ptrs,
                                                 rep_ptrs, dflash_features, compact_out.ids.data,
                                                 compact_out.logits.data, compact_out.counts.data,
                                                 tree_rows_t.data, tree_masks_t.data, lead_mask)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, W_tree, ids_t, hid_t, nullptr,
                                                   nullptr, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), allow_draft_prune, base_mask,
                                                   &moe_side, bg, options.fast_paths,
                                                   dflash_sink_ptr(), &compact_out, &tree_rows_t,
                                                   &tree_masks_t, lead_mask, expert_cache.get());

                    Tensor lengths_t(d_spec_lengths, DType::I32, {B});
                    Tensor anchors_t(d_spec_anchors, DType::I32, {B});
                    Tensor licensed_t(d_spec_licensed, DType::I32, {W_tree, B});
                    Tensor counts_t(d_spec_counts, DType::I32, {B});
                    Tensor accepted_t(d_spec_accepted, DType::I32, {B});
                    Tensor acc_path_t(dflash_io_dev + dflash_off_acc_path, DType::I32, {W_tree, B});
                    Tensor acc_branch_t(dflash_io_dev + dflash_off_acc_branch, DType::I32, {B});
                    const ops::SpeculativeAcceptExecutionEnvelope accept_env{
                        .all_rows_greedy_without_penalties = all_greedy_unpenalized,
                        .block_verification                = false,
                        .update_token_counts               = false};
                    ops::speculative_accept_compact_sparse_tree(
                        compact_out.ids.view({kCompactCap, W_tree, B}),
                        compact_out.logits.view({kCompactCap, W_tree, B}),
                        compact_out.counts.view({W_tree, B}), drafts_t, cand_t, q_t, tree_extents_t,
                        tree_rows_t, lengths_t, anchors_t, licensed_t, counts_t, accepted_t,
                        acc_path_t, acc_branch_t, vocab,
                        reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), stream,
                        accept_env);

                    // Compact captured DFlash2 target features in-place along winning paths before D2H sync.
                    Tensor df_feat(dflash_features, DType::BF16, {dflash_feat_rows, W_tree, B});
                    ops::speculative_tree_compact_columns(df_feat, B, Tensor{}, acc_path_t,
                                                          accepted_t, stream);

                    TokenId* h_licensed        = mtp_io_host->h_licensed;
                    std::int32_t* h_counts     = mtp_io_host->h_counts;
                    std::int32_t* h_acc_path   = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_acc_path);
                    std::int32_t* h_acc_branch = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_acc_branch);
                    check_cuda(cudaMemcpyAsync(h_licensed, d_spec_licensed,
                                               static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                               cudaMemcpyDeviceToHost, stream),
                               "the DFlash2 tree licensed D2H");
                    check_cuda(cudaMemcpyAsync(h_counts, d_spec_counts,
                                               static_cast<std::size_t>(B) * 4U,
                                               cudaMemcpyDeviceToHost, stream),
                               "the DFlash2 tree counts D2H");
                    check_cuda(cudaMemcpyAsync(h_acc_path, dflash_io_dev + dflash_off_acc_path,
                                               static_cast<std::size_t>(T_tot) * 4U,
                                               cudaMemcpyDeviceToHost, stream),
                               "the DFlash2 tree accepted path D2H");
                    check_cuda(cudaMemcpyAsync(h_acc_branch,
                                               dflash_io_dev + dflash_off_acc_branch,
                                               static_cast<std::size_t>(B) * 4U,
                                               cudaMemcpyDeviceToHost, stream),
                               "the DFlash2 tree accepted branch D2H");
                    sync_stream("the DFlash2 tree accept sync");

                    std::array<std::int32_t, kMaximumConcurrency> accepted_per_lane{};
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::uint32_t idx = lane_ids[b];
                        Lane& lane              = lanes[idx];
                        auto& st                = *st_ptrs[b];
                        const std::int32_t base = b * W_tree;
                        const std::int32_t kept = std::clamp<std::int32_t>(h_counts[b], 1, W_tree);
                        accepted_per_lane[b]    = kept;
                        for (std::int32_t j = 0; j < kept; ++j) {
                            batch_tokens[static_cast<std::size_t>(b) * batch_stride + j] =
                                h_licensed[base + j];
                        }
                        batch_counts[b] = kept;
                        batch_rows[b]   = sequences[b];

                        const std::int32_t last_col =
                            std::clamp<std::int32_t>(h_acc_path[base + kept - 1], 0, W_tree - 1);
                        if (last_hiddens != nullptr) {
                            check_cuda(
                                cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                                d_batch_hidden +
                                                    static_cast<std::size_t>(base + last_col) * H * 2,
                                                static_cast<std::size_t>(H) * 2,
                                                cudaMemcpyDeviceToDevice, stream),
                                "the DFlash2 tree accepted hidden copy");
                        }
                        const auto* d_lane_path =
                            reinterpret_cast<const std::int32_t*>(dflash_io_dev + dflash_off_acc_path) +
                            base;
                        execution::commit_gdp_replay_path(*rep_ptrs[b], d_lane_path, kept, stream);
                        execution::compact_dsa_tree_kv(config, st, start_pos[b], d_lane_path, kept,
                                                       stream);
                        st.position = start_pos[b] + kept;

                        const std::uint32_t accepted_drafts = static_cast<std::uint32_t>(kept - 1);
                        lane.mtp_accept.observe(static_cast<std::uint32_t>(D_main), accepted_drafts);
                        lane.speculative_rounds += 1;
                        lane.speculative_drafted += static_cast<std::uint64_t>(D_main);
                        lane.speculative_accepted += accepted_drafts;
                        lane.tree_rounds += 1;
                        if (h_acc_branch[b] > 0) {
                            lane.tree_side_rounds += 1;
                            if (accepted_drafts >= static_cast<std::uint32_t>(h_acc_branch[b])) {
                                lane.tree_side_accepted_tokens +=
                                    (accepted_drafts - static_cast<std::uint32_t>(h_acc_branch[b]) + 1U);
                            }
                        }
                        for (std::uint32_t d = 0;
                             d < accepted_drafts && d < lane.speculative_accepted_at.size(); ++d) {
                            lane.speculative_accepted_at[d] += 1;
                        }
                        if (accepted_drafts == static_cast<std::uint32_t>(D_main) &&
                            static_cast<std::size_t>(D_main - 1) <
                                lane.speculative_full_rounds_by_length.size()) {
                            lane.speculative_full_rounds_by_length[static_cast<std::size_t>(D_main - 1)] += 1;
                        }
                        lane.round_start = start_pos[b];
                        lane.round_count = static_cast<std::uint32_t>(kept);
                        lane.pos         = st.position;
                        lane.pending =
                            batch_tokens[static_cast<std::size_t>(b) * batch_stride + kept - 1];
                    }
                    // Note: `dflash_features` was already compacted in-place along `acc_path_t`
                    // on GPU via `ops::speculative_tree_compact_columns` before the D2H sync above.
                    materialize_dflash2_batch(B, W_tree, start_pos.data(), accepted_per_lane.data(),
                                              lane_ids.data());
                    return true;
                }
            }
        }

        // Calibrated GB10 (sm_121a) Wave 8 round latency model (NVFP4 DFlash2 + 64K draft shortlist
        // + 8-token MoE dedup + causally-discounted budgeted draft expert pruning).
        auto cost_ms = [&](std::uint32_t cand_k) -> double {
            const std::uint32_t total_cols = static_cast<std::uint32_t>(B) * (cand_k + 1U);
            const float cap = options.fast_paths.allow_moe_mass_cap
                                  ? ((total_cols > 64U) ? s_prefill_cap : s_decode_cap)
                                  : 0.0F;
            const double m_fac = std::max(0.45, 1.0 - 1.5 * static_cast<double>(std::min(cap, 0.30F)));
            const double base_moe = 3.0 * m_fac * std::pow(static_cast<double>(B), 0.88);
            if (cand_k == 0U) {
                const double dense_plain = 8.4 + 0.48 * static_cast<double>(B);
                return dense_plain + base_moe;
            }
            const double propose_ms = 0.50 + 0.25 * static_cast<double>(B);
            const double dense_ver  = 8.6 + 0.16 * static_cast<double>(total_cols) +
                                      (total_cols > 8U ? 0.30 : 0.0) +
                                      (total_cols > 16U ? 1.8 : 0.0);
            const double draft_moe =
                (allow_draft_prune && s_draft_budget >= 0)
                    ? (0.10 * static_cast<double>(s_draft_budget) +
                       0.04 * static_cast<double>(static_cast<std::uint32_t>(B) * cand_k))
                    : ((draft_prune_active ? ((B >= 5 ? 1.25 : (B >= 3 ? 1.10 : (B == 2 ? 0.55 : 0.35))) * m_fac)
                                           : ((B >= 5 ? 2.00 : (B >= 3 ? 1.50 : (B == 2 ? 0.45 : 0.55))) * m_fac)) *
                       static_cast<double>(static_cast<std::uint32_t>(B) * cand_k));
            return propose_ms + dense_ver + base_moe + draft_moe;
        };

        // Pre-proposal plain-decode gate for high concurrency (B >= 5): lockstep batch wall time
        // is governed by the straggler lane's acceptance (min_b exp_k1), so fall back to plain
        // decode (280+ tok/s) unless the worst lane beats plain decode.
        if (options.dflash2_draft_tokens_auto && B >= 5 && min_rounds >= 2U) {
            double min_exp_k1 = 1e9;
            for (std::int32_t b = 0; b < B; ++b) {
                min_exp_k1 = std::min(min_exp_k1, lanes[lane_ids[b]].mtp_accept.expected_tokens(1U));
            }
            const double rate_plain = 1.0 / cost_ms(0U);
            const double rate_k1    = min_exp_k1 / cost_ms(1U);
            std::uint32_t& skip_ctr = lanes[lane_ids[0]].dflash_auto_rounds;
            ++skip_ctr;
            if (rate_plain > rate_k1 && (skip_ctr % 32U) != 0U) {
                return false;
            }
        }

        const std::int32_t W_prop = static_cast<std::int32_t>(K_prop + 1U);
        constexpr std::int32_t C  = ops::kSparseSpeculativeCandidates; // 16

        // 1. Stage proposal inputs and run DFlash2 block proposal (captured CUDA Graph when warm).
        auto* h_anc   = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_anchors);
        auto* h_front = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_frontiers);
        auto* h_valid = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_valid);
        auto* h_slots = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_slots);
        auto* h_dcfg  = reinterpret_cast<ops::SamplingConfig*>(dflash_io_host + dflash_off_configs);
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t idx = lane_ids[b];
            const auto& ro          = *lanes[idx].options;
            h_anc[b]                = h_anchors[b];
            h_front[b]              = start_pos[b];
            h_valid[b]              = W_prop;
            h_slots[b]              = static_cast<std::int32_t>(idx);
            ops::SamplingConfig cfg{};
            cfg.temperature       = all_greedy_unpenalized ? 0.0F : ro.sampling.temperature;
            cfg.top_k             = ro.sampling.top_k;
            cfg.top_p             = ro.sampling.top_p;
            cfg.min_p             = ro.sampling.min_p;
            cfg.presence_penalty  = ro.sampling.presence_penalty;
            cfg.frequency_penalty = ro.sampling.frequency_penalty;
            cfg.seed              = ro.sampling.seed;
            cfg.token_counts      = counts + static_cast<std::size_t>(idx) * vocab;
            cfg.mask              = {};
            cfg.nonfinite         = nullptr;
            h_dcfg[b]             = cfg;
        }
        {
            auto* h_hints =
                reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_ngram_hints);
            auto* h_mlens =
                reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_ngram_mlens);
            static const bool s_dflash_ngram_hints_c = []() {
                const char* s = std::getenv("INFERNIX_DFLASH_NGRAM_HINTS");
                if (s == nullptr || s[0] == '\0') return true;
                return s[0] != '0';
            }();
            const bool fill_hints =
                s_dflash_ngram_hints_c && !options.reproducible && ngram_draft_tokens > 0U;
            for (std::int32_t b = 0; b < B; ++b) {
                const std::uint32_t idx = lane_ids[b];
                for (std::int32_t k = 0; k < 16; ++k) { h_hints[b * 16 + k] = -1; }
                h_mlens[b] = 0;
                if (fill_hints && lanes[idx].ngram && !lanes[idx].history_tokens.empty()) {
                    const auto& hist = lanes[idx].history_tokens;
                    const std::size_t h_len = std::min<std::size_t>(hist.size(), 64U);
                    const auto tail =
                        std::span<const TokenId>(hist.data() + hist.size() - h_len, h_len);
                    const std::uint32_t min_hint_match =
                        lanes[idx].ngram_adaptive.effective_min_match(5U);
                    const auto m = lanes[idx].ngram->propose(
                        tail, K_prop, min_hint_match);
                    if (m.matched >= min_hint_match && !m.tokens.empty()) {
                        h_mlens[b] = static_cast<std::int32_t>(m.matched);
                        const std::size_t n_tok =
                            std::min<std::size_t>(m.tokens.size(), static_cast<std::size_t>(K_prop));
                        for (std::size_t k = 0; k < n_tok; ++k) {
                            h_hints[b * 16 + static_cast<std::int32_t>(k)] = m.tokens[k];
                        }
                    }
                }
            }
        }
        check_cuda(cudaMemcpyAsync(dflash_io_dev + dflash_off_anchors, h_anc,
                                   dflash_off_ctx_counts - dflash_off_anchors,
                                   cudaMemcpyHostToDevice, stream),
                   "the DFlash2 proposal inputs upload");

        std::int32_t max_front_c = 0;
        for (std::int32_t b = 0; b < B; ++b) {
            max_front_c = std::max(max_front_c, start_pos[b] + W_prop);
        }
        const std::uint32_t ctx_bucket_c = bucket_dflash_context(max_front_c);
        const execution::DFlash2ProposalCall prop_call{
            .anchors          = Tensor(dflash_io_dev + dflash_off_anchors, DType::I32, {B}),
            .frontiers        = Tensor(dflash_io_dev + dflash_off_frontiers, DType::I32, {B}),
            .valid_columns    = Tensor(dflash_io_dev + dflash_off_valid, DType::I32, {B}),
            .slots            = Tensor(dflash_io_dev + dflash_off_slots, DType::I32, {B}),
            .configs          = reinterpret_cast<const ops::SamplingConfig*>(dflash_io_dev + dflash_off_configs),
            .batch            = B,
            .width            = W_prop,
            .ids              = Tensor(dflash_io_dev + dflash_off_ids, DType::I32, {W_prop, B}),
            .positions        = Tensor(dflash_io_dev + dflash_off_positions, DType::I32, {W_prop, B}),
            .drafts           = Tensor(dflash_io_dev + dflash_off_drafts, DType::I32,
                                       {static_cast<std::int32_t>(K_prop), B}),
            .candidates       = Tensor(dflash_io_dev + dflash_off_candidates, DType::I32,
                                       {C, static_cast<std::int32_t>(K_prop), B}),
            .proposal_q       = Tensor(dflash_io_dev + dflash_off_proposal_q, DType::FP32,
                                       {C, static_cast<std::int32_t>(K_prop), B}),
            .confidence       = Tensor(dflash_io_dev + dflash_off_confidence, DType::FP32,
                                       {static_cast<std::int32_t>(K_prop), B}),
            .max_context_hint = ctx_bucket_c,
            .ngram_hints      = Tensor(dflash_io_dev + dflash_off_ngram_hints, DType::I32, {16, B}),
            .ngram_match_lens = Tensor(dflash_io_dev + dflash_off_ngram_mlens, DType::I32, {B}),
        };

        if (options.use_cuda_graph) {
            DFlashProposeGraph* slot = nullptr;
            DFlashProposeGraph* lru  = &dflash_propose_graphs[0];
            for (auto& g : dflash_propose_graphs) {
                if (g.lru_tick < lru->lru_tick) { lru = &g; }
                if (g.batch == B && g.width == W_prop && g.tree_nodes == 0 &&
                    g.ctx_bucket == ctx_bucket_c) {
                    slot = &g;
                    break;
                }
            }
            if (slot == nullptr) {
                slot = lru;
                if (slot->exec != nullptr) {
                    (void)cudaGraphExecDestroy(slot->exec);
                    slot->exec = nullptr;
                }
                slot->batch          = B;
                slot->width          = W_prop;
                slot->tree_nodes     = 0;
                slot->tree_paths     = 0;
                slot->tree_transport = false;
                slot->ctx_bucket     = ctx_bucket_c;
                slot->warmed         = false;
            }
            slot->lru_tick = ++graph_lru_clock;
            if (slot->exec != nullptr) {
                check_cuda(cudaGraphLaunch(slot->exec, stream), "the DFlash2 propose graph launch");
            } else if (!slot->warmed) {
                // First call per (B, W) runs eagerly so one-time cudaFuncSetAttribute calls finish
                // outside CUDA Graph capture.
                dflash2_drafter->propose(prop_call);
                slot->warmed = true;
            } else {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                           "the DFlash2 propose graph begin capture");
                bool capturing = true;
                try {
                    dflash2_drafter->propose(prop_call);
                    cudaGraph_t raw = nullptr;
                    check_cuda(cudaStreamEndCapture(stream, &raw),
                               "the DFlash2 propose graph end capture");
                    capturing = false;
                    check_cuda(cudaGraphInstantiate(&slot->exec, raw, nullptr, nullptr, 0),
                               "the DFlash2 propose graph instantiate");
                    (void)cudaGraphDestroy(raw);
                } catch (...) {
                    if (capturing) {
                        cudaGraph_t discarded = nullptr;
                        (void)cudaStreamEndCapture(stream, &discarded);
                        if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
                    }
                    throw;
                }
                check_cuda(cudaGraphLaunch(slot->exec, stream),
                           "the DFlash2 propose initial graph launch");
            }
        } else {
            dflash2_drafter->propose(prop_call);
        }

        // 2. Choose verify width K <= K_prop (confidence cut when draft_min_p > 0; otherwise
        // verify all K_prop proposed tokens inside the 8-column tile with zero mid-round sync).
        const bool use_screened =
            options.fast_paths.screened_lm_head && has_target_screen_head();
        const bool greedy_masked_screened =
            (B == 1) && any_constrained && use_screened && !any_banned &&
            is_lane_greedy_screened(lanes[lane_ids[0]]);
        std::uint32_t K = K_prop;
        const bool need_host_conf =
            (options.draft_min_p > 0.0) || (options.dflash2_draft_tokens_auto && K_prop > 1U && B == 1);
        const bool need_host_drafts =
            (any_constrained && (!greedy_masked_screened || need_host_conf)) || any_dry;
        auto* h_prop_drafts = reinterpret_cast<std::int32_t*>(dflash_io_host + dflash_off_drafts);
        auto* h_prop_conf   = reinterpret_cast<float*>(dflash_io_host + dflash_off_confidence);
        if (need_host_drafts) {
            check_cuda(cudaMemcpyAsync(h_prop_drafts, dflash_io_dev + dflash_off_drafts,
                                       static_cast<std::size_t>(K_prop * B) * 4U,
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 drafts D2H");
        }
        if (need_host_conf) {
            check_cuda(cudaMemcpyAsync(h_prop_conf, dflash_io_dev + dflash_off_confidence,
                                       static_cast<std::size_t>(K_prop * B) * 4U,
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 confidence D2H");
        }
        if (need_host_drafts || need_host_conf) {
            sync_stream("the DFlash2 proposal D2H sync", need_host_drafts);
            if (active_timing != nullptr) { active_timing->resume_submit(); }
        }
        constexpr std::array<std::uint32_t, 8> kGridSingle{1U, 2U, 3U, 4U, 5U, 7U, 11U, 15U};
        constexpr std::array<std::uint32_t, 6> kGridBatch{1U, 2U, 3U, 4U, 5U, 7U};
        if (options.draft_min_p > 0.0) {
            std::uint32_t max_conf_k = 0U;
            for (std::int32_t b = 0; b < B; ++b) {
                std::uint32_t ck = K_prop;
                for (std::uint32_t j = 0; j < K_prop; ++j) {
                    if (static_cast<double>(h_prop_conf[b * K_prop + j]) < options.draft_min_p) {
                        ck = j;
                        break;
                    }
                }
                max_conf_k = std::max(max_conf_k, ck);
            }
            if (max_conf_k == 0U) { return false; }
            std::uint32_t snapped = K_prop;
            const auto grid = (B == 1) ? std::span<const std::uint32_t>(kGridSingle)
                                       : std::span<const std::uint32_t>(kGridBatch);
            for (const std::uint32_t g : grid) {
                if (g >= max_conf_k && g <= K_prop) {
                    snapped = g;
                    break;
                }
            }
            K = std::min(K, snapped);
        }

        if (options.dflash2_draft_tokens_auto && K > 1U && B == 1) {
            for (std::int32_t b = 0; b < B; ++b) {
                Lane& lane = lanes[lane_ids[b]];
                if (!lane.dflash_cal_inited) {
                    if (lane.options->sampling.temperature == 0.0F) {
                        lane.dflash_cal.reset();
                    } else {
                        lane.dflash_cal.reset_sampled();
                    }
                    lane.dflash_cal_inited = true;
                }
            }
            std::array<std::uint32_t, 9> cands{};
            std::size_t n_cands = 0;
            const auto grid = (B == 1) ? std::span<const std::uint32_t>(kGridSingle)
                                       : std::span<const std::uint32_t>(kGridBatch);
            for (const std::uint32_t g : grid) {
                if (g <= K) { cands[n_cands++] = g; }
            }
            if (n_cands == 0 || cands[n_cands - 1] < K) { cands[n_cands++] = K; }

            auto rate_for = [&](std::uint32_t cand_k) -> double {
                double exp_toks = 0.0;
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::span<const float> probs(h_prop_conf + b * K_prop, K_prop);
                    exp_toks += runtime::speculative::expected_draft_tokens(
                        lanes[lane_ids[b]].dflash_cal, probs, static_cast<std::int32_t>(cand_k));
                }
                return exp_toks / cost_ms(cand_k);
            };
            std::size_t best_idx = 0;
            double best_rate     = rate_for(cands[0]);
            for (std::size_t i = 1; i < n_cands; ++i) {
                const double r = rate_for(cands[i]);
                if (r > best_rate) {
                    best_rate = r;
                    best_idx  = i;
                }
            }
            std::uint32_t& probe_ctr = lanes[lane_ids[0]].dflash_auto_rounds;
            ++probe_ctr;
            if ((probe_ctr % 8U) == 0U && best_idx + 1U < n_cands) { ++best_idx; }
            K = cands[best_idx];
        }

        const std::int32_t T_per = static_cast<std::int32_t>(K + 1U);
        const std::int32_t T_tot = B * T_per;
        std::uint64_t base_mask  = 0ULL;
        std::uint64_t lead_mask  = 0ULL;
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t r0 = static_cast<std::uint32_t>(b * T_per);
            base_mask |= (1ULL << r0);
            // Protect every linear DFlash2 draft column with `lead_experts` (matching MTP).
            for (std::int32_t t = 1; t < T_per && (r0 + static_cast<std::uint32_t>(t)) < 64U; ++t) {
                lead_mask |= (1ULL << (r0 + static_cast<std::uint32_t>(t)));
            }
        }

        // 3. Assemble target verify input ids [T_per, B] into d_batch_ids.
        std::array<TokenId, 64> h_verify_ids{};
        if (need_host_drafts) {
            for (std::int32_t b = 0; b < B; ++b) {
                h_verify_ids[b * T_per] = h_anchors[b];
                for (std::uint32_t j = 0; j < K; ++j) {
                    h_verify_ids[b * T_per + 1 + j] = h_prop_drafts[b * K_prop + j];
                }
            }
            check_cuda(cudaMemcpyAsync(d_batch_ids, h_verify_ids.data(),
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream),
                       "the DFlash2 verify ids upload");
        } else if (B == 1) {
            // B == 1 fast path: copy anchor + K drafts on GPU (no host drafts copy).
            check_cuda(cudaMemcpyAsync(d_batch_ids, dflash_io_dev + dflash_off_anchors,
                                       sizeof(TokenId), cudaMemcpyDeviceToDevice, stream),
                       "the DFlash2 B=1 anchor copy");
            check_cuda(cudaMemcpyAsync(d_batch_ids + 1, dflash_io_dev + dflash_off_drafts,
                                       static_cast<std::size_t>(K) * sizeof(TokenId),
                                       cudaMemcpyDeviceToDevice, stream),
                       "the DFlash2 B=1 drafts copy");
        } else if (K == K_prop) {
            // B > 1 full-width fast path: assemble [T_per, B] verify ids on GPU with zero sync.
            std::array<std::int32_t, kMaximumConcurrency> h_extents_prep{};
            for (std::int32_t b = 0; b < B; ++b) { h_extents_prep[b] = T_per; }
            check_cuda(cudaMemcpyAsync(d_spec_extents, h_extents_prep.data(),
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the DFlash2 verify extents upload");
            Tensor extents_prep(d_spec_extents, DType::I32, {B});
            Tensor verify_ids_mat(d_batch_ids, DType::I32, {T_per, B});
            ops::speculative_prepare_verify_ids(prop_call.anchors, prop_call.drafts, extents_prep,
                                                verify_ids_mat, stream);
        } else {
            // B > 1 truncated-width fast path (e.g., B=2 dflash_cal K < K_prop): 2D D2D copy on GPU.
            check_cuda(cudaMemcpy2DAsync(d_batch_ids,
                                         static_cast<std::size_t>(T_per) * sizeof(TokenId),
                                         dflash_io_dev + dflash_off_anchors, sizeof(TokenId),
                                         sizeof(TokenId), static_cast<std::size_t>(B),
                                         cudaMemcpyDeviceToDevice, stream),
                       "the DFlash2 batch anchors 2D copy");
            check_cuda(cudaMemcpy2DAsync(d_batch_ids + 1,
                                         static_cast<std::size_t>(T_per) * sizeof(TokenId),
                                         dflash_io_dev + dflash_off_drafts,
                                         static_cast<std::size_t>(K_prop) * sizeof(TokenId),
                                         static_cast<std::size_t>(K) * sizeof(TokenId),
                                         static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                         stream),
                       "the DFlash2 batch drafts 2D copy");
        }

        // 4. Target verification (capturing all 5 target layers' block readouts).
        Tensor ids_t(d_batch_ids, DType::I32, {T_tot});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_tot});
        batch_stride = static_cast<std::uint32_t>(T_per);

        std::array<std::int32_t, kMaximumConcurrency> accepted_per_lane{};
        std::array<std::int32_t, kMaximumConcurrency> dry_extents{};
        for (std::int32_t b = 0; b < B; ++b) { dry_extents[b] = static_cast<std::int32_t>(K); }
        TokenId* h_licensed = mtp_io_host->h_licensed;

        if (all_greedy_unpenalized || greedy_masked_screened) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {T_tot});
            if (use_screened) {
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, nullptr, argmax_t.data,
                                             st_ptrs, rep_ptrs, dflash_features, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, nullptr,
                                               &argmax_t, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr,
                                               lead_mask, expert_cache.get());
            } else {
                Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_tot});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, lg_t.data, nullptr, st_ptrs,
                                             rep_ptrs, dflash_features, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr,
                                               lead_mask, expert_cache.get());
                ops::argmax(lg_t, argmax_t, vocab, stream);
            }
            // Overlap CPU grammar mask generation with GPU target verification when drafts are on host.
            std::uint64_t masked_dead_bits = 0ULL;
            bool masks_filled              = false;
            std::uint32_t* h_slot          = h_masks;
            if (greedy_masked_screened && need_host_drafts) {
                const std::size_t words_n = static_cast<std::size_t>(T_per) * mask_words;
                const std::span<const TokenId> drafts_b(h_verify_ids.data() + 1U, K);
                masked_dead_bits = masks->fill(0, drafts_b, std::span<std::uint32_t>(h_slot, words_n));
                masks_filled     = true;
            }
            TokenId* h_inputs  = mtp_io_host->h_inputs;
            TokenId* h_targets = mtp_io_host->h_targets;
            check_cuda(cudaMemcpyAsync(h_inputs, d_batch_ids,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 verify inputs D2H");
            check_cuda(cudaMemcpyAsync(h_targets, d_batch_argmax,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 verify targets D2H");
            sync_stream("the DFlash2 verify sync");
            if (greedy_masked_screened) {
                std::int32_t accepted = 1;
                for (std::uint32_t d = 0; d < K; ++d) {
                    if (h_targets[d] == h_inputs[1 + d]) {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                if (!masks_filled) {
                    const std::size_t words_n = static_cast<std::size_t>(accepted) * mask_words;
                    const std::span<const TokenId> drafts_b(
                        h_inputs + 1U, static_cast<std::size_t>(accepted - 1));
                    masked_dead_bits =
                        masks->fill(0, drafts_b, std::span<std::uint32_t>(h_slot, words_n));
                }
                runtime::PendingRowFailure fallback_failure = runtime::PendingRowFailure::None;
                for (std::int32_t j = 0; j < accepted; ++j) {
                    const std::uint32_t* col_mask = h_slot + static_cast<std::size_t>(j) * mask_words;
                    if (!mask_word_allows(col_mask, h_targets[j])) {
                        const bool col_dead = (masked_dead_bits & (1ULL << static_cast<std::uint32_t>(j))) != 0ULL;
                        TokenId fixed       = h_targets[j];
                        fallback_failure    = sample_masked_column_fallback(
                            lane_ids[0], d_batch_hidden + static_cast<std::size_t>(j) * H * 2,
                            col_mask, col_dead, masks, 0, fixed);
                        h_targets[j] = fixed;
                        accepted     = j + 1;
                        break;
                    }
                }
                const std::uint64_t reached =
                    accepted >= 64 ? ~0ULL : ((1ULL << static_cast<std::uint32_t>(accepted)) - 1ULL);
                if (fallback_failure != runtime::PendingRowFailure::None) {
                    batch_failures[0] = fallback_failure;
                } else if ((masked_dead_bits & reached) != 0ULL) {
                    batch_failures[0] = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
                accepted_per_lane[0] = accepted;
                for (std::int32_t j = 0; j < accepted; ++j) { h_licensed[j] = h_targets[j]; }
            } else {
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::int32_t base = b * T_per;
                    std::int32_t accepted   = 1;
                    for (std::uint32_t d = 0; d < K; ++d) {
                        if (h_targets[base + d] == h_inputs[base + 1 + d]) {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                    accepted_per_lane[b] = accepted;
                    for (std::int32_t j = 0; j < accepted; ++j) {
                        h_licensed[base + j] = h_targets[base + j];
                    }
                }
            }
        } else {
            // Upload target sampling configs (including grammar masks, reasoning bans, and DRY).
            std::array<ops::SamplingConfig, kMaximumConcurrency> batch_cfgs{};
            bool any_dry_nonempty = false;
            for (std::int32_t b = 0; b < B; ++b) {
                const std::uint32_t idx = lane_ids[b];
                const auto& ro          = *lanes[idx].options;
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
                if (any_dry) {
                    const std::span<const TokenId> drafts_b(
                        h_verify_ids.data() + static_cast<std::size_t>(b) * T_per + 1U, K);
                    const DrySpec dry    = pack_lane_dry_list(idx, drafts_b, &dry_extents[b]);
                    cfg.dry              = dry.ptr;
                    cfg.dry_multi_column = dry.multi_column;
                    any_dry_nonempty     = any_dry_nonempty || dry.nonempty;
                }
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
                h_configs[idx] = cfg;
                batch_cfgs[b]  = cfg;
            }
            check_cuda(cudaMemcpyAsync(d_batch_configs, batch_cfgs.data(),
                                       static_cast<std::size_t>(B) * sizeof(ops::SamplingConfig),
                                       cudaMemcpyHostToDevice, stream),
                       "the DFlash2 target sampling configs upload");

            constexpr std::int32_t kCompactCap = 64;
            const bool use_compact =
                use_screened && !any_constrained && !any_banned && !any_dry_nonempty;
            execution::CompactHeadOutput compact_out{};
            Tensor lg_t;
            if (use_compact) {
                compact_out.ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, T_tot});
                compact_out.logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, T_tot});
                compact_out.counts = Tensor(d_compact_counts, DType::I32, {T_tot});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, nullptr, nullptr, st_ptrs,
                                             rep_ptrs, dflash_features, compact_out.ids.data,
                                             compact_out.logits.data, compact_out.counts.data,
                                             nullptr, nullptr, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, nullptr,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), &compact_out, nullptr, nullptr,
                                               lead_mask, expert_cache.get());
            } else {
                lg_t = Tensor(d_verify_logits, logit_dtype(), {vocab, T_tot});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, lg_t.data, nullptr, st_ptrs,
                                             rep_ptrs, dflash_features, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr,
                                               lead_mask, expert_cache.get());
            }

            std::array<std::uint64_t, kMaximumConcurrency> dead_bits{};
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
                               "the DFlash2 grammar masks upload");
                    masks->uploaded(mrow, bytes);
                }
            }

            Tensor drafts_kb;
            Tensor cand_kb;
            Tensor q_kb;
            if (B == 1 || K == K_prop) {
                drafts_kb = Tensor(dflash_io_dev + dflash_off_drafts, DType::I32,
                                   {static_cast<std::int32_t>(K), B});
                cand_kb   = Tensor(dflash_io_dev + dflash_off_candidates, DType::I32,
                                   {C, static_cast<std::int32_t>(K), B});
                q_kb      = Tensor(dflash_io_dev + dflash_off_proposal_q, DType::FP32,
                                   {C, static_cast<std::int32_t>(K), B});
            } else {
                check_cuda(cudaMemcpy2DAsync(d_drafts_kb, static_cast<std::size_t>(K) * 4U,
                                             dflash_io_dev + dflash_off_drafts,
                                             static_cast<std::size_t>(K_prop) * 4U,
                                             static_cast<std::size_t>(K) * 4U,
                                             static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                             stream),
                           "the DFlash2 drafts slice");
                check_cuda(cudaMemcpy2DAsync(d_cand_kb, static_cast<std::size_t>(C * K) * 4U,
                                             dflash_io_dev + dflash_off_candidates,
                                             static_cast<std::size_t>(C * K_prop) * 4U,
                                             static_cast<std::size_t>(C * K) * 4U,
                                             static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                             stream),
                           "the DFlash2 candidates slice");
                check_cuda(cudaMemcpy2DAsync(d_q_kb, static_cast<std::size_t>(C * K) * 4U,
                                             dflash_io_dev + dflash_off_proposal_q,
                                             static_cast<std::size_t>(C * K_prop) * 4U,
                                             static_cast<std::size_t>(C * K) * 4U,
                                             static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice,
                                             stream),
                           "the DFlash2 proposal_q slice");
                drafts_kb = Tensor(d_drafts_kb, DType::I32, {static_cast<std::int32_t>(K), B});
                cand_kb   = Tensor(d_cand_kb, DType::I32, {C, static_cast<std::int32_t>(K), B});
                q_kb      = Tensor(d_q_kb, DType::FP32, {C, static_cast<std::int32_t>(K), B});
            }

            std::array<std::int32_t, kMaximumConcurrency> h_extents{}, h_lengths{}, h_anc_i32{};
            for (std::int32_t b = 0; b < B; ++b) {
                h_extents[b] = dry_extents[b];
                h_lengths[b] = start_pos[b] + 1;
                h_anc_i32[b] = h_anchors[b];
            }
            check_cuda(cudaMemcpyAsync(d_spec_extents, h_extents.data(),
                                       static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice,
                                       stream),
                       "the DFlash2 extents upload");
            check_cuda(cudaMemcpyAsync(d_spec_lengths, h_lengths.data(),
                                       static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice,
                                       stream),
                       "the DFlash2 lengths upload");
            check_cuda(cudaMemcpyAsync(d_spec_anchors, h_anc_i32.data(),
                                       static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice,
                                       stream),
                       "the DFlash2 anchors upload");
            Tensor extents_t(d_spec_extents, DType::I32, {B});
            Tensor lengths_t(d_spec_lengths, DType::I32, {B});
            Tensor anchors_t(d_spec_anchors, DType::I32, {B});
            Tensor licensed_t(d_spec_licensed, DType::I32, {T_per, B});
            Tensor counts_t(d_spec_counts, DType::I32, {B});
            Tensor accepted_t(d_spec_accepted, DType::I32, {B});
            const ops::SpeculativeAcceptExecutionEnvelope accept_env{
                .all_rows_greedy_without_penalties = false,
                .block_verification                = options.fast_paths.block_verification,
                .update_token_counts               = false};
            if (use_compact) {
                ops::speculative_accept_compact_drafts(
                    compact_out.ids.view({kCompactCap, T_per, B}),
                    compact_out.logits.view({kCompactCap, T_per, B}),
                    compact_out.counts.view({T_per, B}), drafts_kb, extents_t, lengths_t, anchors_t,
                    licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), stream,
                    accept_env, cand_kb, q_kb);
            } else {
                Tensor target_dummy(d_target_dummy, DType::I32, {T_per, B});
                bool need_target_argmax = false;
                for (std::int32_t b = 0; b < B; ++b) {
                    if (needs_greedy_target_argmax(batch_cfgs[b])) {
                        need_target_argmax = true;
                        break;
                    }
                }
                if (need_target_argmax) {
                    Tensor target_flat(d_target_dummy, DType::I32, {T_tot});
                    ops::argmax(lg_t, target_flat, vocab, stream);
                }
                ops::speculative_accept_sparse_drafts(
                    target_dummy, lg_t.view({vocab, T_per, B}), drafts_kb, cand_kb, q_kb, extents_t,
                    lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), accept_env,
                    *arena, stream);
            }
            std::int32_t* h_counts = mtp_io_host->h_counts;
            check_cuda(cudaMemcpyAsync(h_licensed, d_spec_licensed,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 sparse licensed D2H");
            check_cuda(cudaMemcpyAsync(h_counts, d_spec_counts,
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the DFlash2 sparse counts D2H");
            sync_stream("the DFlash2 sparse accept sync");
            for (std::int32_t b = 0; b < B; ++b) {
                accepted_per_lane[b] = std::clamp<std::int32_t>(h_counts[b], 1, dry_extents[b] + 1);
                const std::uint64_t reached =
                    accepted_per_lane[b] >= 64 ? ~0ULL
                                               : ((1ULL << static_cast<std::uint32_t>(accepted_per_lane[b])) - 1ULL);
                if ((dead_bits[b] & reached) != 0ULL) {
                    batch_failures[b] = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
            }
        }

        // 5. Commit GDP state, update last_hiddens, materialize committed DFlash2 context columns.
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t idx  = lane_ids[b];
            Lane& lane               = lanes[idx];
            auto& st                 = *st_ptrs[b];
            const std::int32_t base  = b * T_per;
            std::uint32_t accepted   = static_cast<std::uint32_t>(accepted_per_lane[b]);
            if (text.eos_token_id >= 0) {
                for (std::uint32_t j = 0; j < accepted; ++j) {
                    if (h_licensed[base + j] == text.eos_token_id) {
                        accepted             = j + 1U;
                        accepted_per_lane[b] = static_cast<std::int32_t>(accepted);
                        break;
                    }
                }
            }
            for (std::uint32_t j = 0; j < accepted; ++j) {
                batch_tokens[static_cast<std::size_t>(b) * batch_stride + j] = h_licensed[base + j];
            }
            batch_counts[b] = static_cast<std::int32_t>(accepted);
            batch_rows[b]   = sequences[b];

            if (last_hiddens != nullptr) {
                check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                           d_batch_hidden +
                                               static_cast<std::size_t>(base + accepted - 1U) * H * 2,
                                           static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                           stream),
                           "the DFlash2 accepted hidden copy");
            }
            st.position = start_pos[b] + static_cast<std::int32_t>(accepted);

            const std::uint32_t eff_k           = static_cast<std::uint32_t>(dry_extents[b]);
            const std::uint32_t accepted_drafts = accepted - 1U;
            if (eff_k > 0U) {
                lane.mtp_accept.observe(eff_k, accepted_drafts);
                if (need_host_conf) {
                    const std::span<const float> probs(h_prop_conf + b * K_prop, K_prop);
                    lane.dflash_cal.observe(probs, eff_k, accepted_drafts, 0.1);
                }
            }
            lane.speculative_rounds += 1;
            lane.speculative_drafted += eff_k;
            lane.speculative_accepted += accepted_drafts;
            for (std::uint32_t d = 0; d < accepted_drafts && d < lane.speculative_accepted_at.size();
                 ++d) {
                lane.speculative_accepted_at[d] += 1;
            }
            if (eff_k > 0U && accepted == eff_k + 1U &&
                eff_k - 1U < lane.speculative_full_rounds_by_length.size()) {
                lane.speculative_full_rounds_by_length[eff_k - 1U] += 1;
            }
            lane.round_start = start_pos[b];
            lane.round_count = accepted;
            lane.pos         = st.position;
            lane.pending     = batch_tokens[static_cast<std::size_t>(b) * batch_stride + accepted - 1U];
        }
        execution::commit_gdp_replay_batch(B, rep_ptrs.data(), accepted_per_lane.data(), stream);
        materialize_dflash2_batch(B, T_per, start_pos.data(), accepted_per_lane.data(),
                                  lane_ids.data());
        return true;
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
            if (options.mtp_draft_tokens_auto) {
                static const int s_auto_kcap_env = []() -> int {
                    const char* s = std::getenv("INFERNIX_MTP_AUTO_KCAP");
                    if (s == nullptr || s[0] == '\0') { return 0; }
                    const int v = std::atoi(s);
                    return (v >= 1 && v <= 7) ? v : 0;
                }();
                if (s_auto_kcap_env > 0) {
                    K_cap = std::min<std::uint32_t>(K_cap, static_cast<std::uint32_t>(s_auto_kcap_env));
                } else {
                    K_cap = std::min<std::uint32_t>(K_cap, 4U);
                }
            }
        } else if (rows == 2) {
            K_cap = std::min<std::uint32_t>(K_cap, 2U);
        } else {
            static const std::uint32_t s_c4_kcap = []() -> std::uint32_t {
                const char* s = std::getenv("INFERNIX_MTP_C4_KCAP");
                if (s == nullptr || s[0] == '\0') { return 1U; }
                const int v = std::atoi(s);
                return (v >= 1 && v <= 3) ? static_cast<std::uint32_t>(v) : 1U;
            }();
            K_cap = std::min<std::uint32_t>(K_cap, s_c4_kcap);
        }

        bool all_greedy_unpenalized = true;
        bool any_greedy_unpenalized = false;
        bool any_constrained        = false;
        bool any_banned             = false;
        bool any_penalties          = false;
        bool any_dry                = false;
        bool any_last_tight         = false;
        std::uint32_t K             = K_cap;
        std::uint32_t min_rounds    = UINT32_MAX;
        for (std::size_t b = 0; b < rows; ++b) {
            Lane& lane = lane_for(sequences[b]);
            if (!lane.options) { return false; }
            const bool row_constrained = masks != nullptr && masks->constrained(b);
            const bool row_banned      = masks != nullptr && masks->reasoning_ban(b).active();
            const bool row_dry         = runtime::dry_active(lane.options->sampling);
            any_constrained            = any_constrained || row_constrained;
            any_banned                 = any_banned || row_banned;
            any_dry                    = any_dry || row_dry;
            if (row_constrained && lane.last_mask_tight) { any_last_tight = true; }
            if (lane.options->sampling.presence_penalty != 0.0F ||
                lane.options->sampling.frequency_penalty != 0.0F) {
                any_penalties = true;
            }
            const bool greedy_plain =
                !row_constrained && !row_banned && !row_dry &&
                !(lane.options->sampling.temperature > 0.0F) &&
                lane.options->sampling.presence_penalty == 0.0F &&
                lane.options->sampling.frequency_penalty == 0.0F;
            if (greedy_plain) {
                any_greedy_unpenalized = true;
            } else {
                if (!options.fast_paths.sampled_mtp_drafts) { return false; }
                all_greedy_unpenalized = false;
            }
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[b]));
            if (idx >= gdp_replay_records.size() || gdp_replay_records[idx].gdp_layers <= 0) {
                return false;
            }
            lane_ids[b]  = idx;
            st_ptrs[b]   = &state_for(idx);
            rep_ptrs[b]  = bind_gdp_replay_row(b, idx);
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
            const std::uint32_t licensed_left =
                lane.step_budget > 0U ? std::min(output_left, lane.step_budget) : output_left;
            const std::uint32_t budget_fit = licensed_left > 0U ? licensed_left - 1U : 0U;
            K = std::min({K, max_fit, budget_fit});
        }

        const bool use_tiered_mtp =
            params.output_head_tiered.has_value() && params.output_head_tiered->valid();
        const bool use_tiered_target = has_tiered_target_head();
        const bool use_screened_draft =
            options.fast_paths.screened_lm_head &&
            (params.output_head_screen.has_value() || use_tiered_mtp);
        const bool use_screened_target =
            options.fast_paths.screened_lm_head &&
            (params.output_head_screen.has_value() || use_tiered_target);
        const bool greedy_masked_screened =
            (rows == 1) && any_constrained && use_screened_target &&
            !(masks != nullptr && masks->reasoning_ban(0).active()) &&
            is_lane_greedy_screened(lanes[lane_ids[0]]);
        const bool greedy_path   = all_greedy_unpenalized || greedy_masked_screened;
        const bool use_min_p_cut = (options.draft_min_p > 0.0);
        // GB10 optimal MTP gating (2026-12-26 A/B across 6 domains, greedy, c=2/4, tool-eval-bench,
        // and infernix_bench):
        //  - B=1 auto stays at K<=3 (inside the fast tokens<=4 MoE dedup kernel).
        //  - B=1 sampled uses a single mid-round 8-byte sync after d=1 (deciding K=2 vs K=3 via
        //    calibrated stochastic acceptance rates, zero d=0 aborts, zero d=2 sync) plus a
        //    pre-draft K=0 guard when observed acceptance cannot beat plain decode.
        //  - B=1 greedy and B>=2 use zero-sync AdaptiveMtp with GB10-measured marginal draft costs.
        const bool use_sampled_pair_gate =
            (rows == 1) && !use_min_p_cut && !greedy_path && options.mtp_draft_tokens_auto &&
            options.fast_paths.adaptive_mtp;
        const bool enable_conf_gate =
            (rows == 1) && (use_min_p_cut || use_sampled_pair_gate) &&
            (!greedy_path || (use_screened_draft && use_tiered_mtp));

        if (rows == 1 && options.mtp_draft_tokens_auto && !use_min_p_cut) {
            K = std::min<std::uint32_t>(K, 3U);
        }
        if (use_sampled_pair_gate && K > 0 && min_rounds >= 8U) {
            const double rate1 = lanes[lane_ids[0]].mtp_accept.expected_tokens(1U) / 1.08;
            if (rate1 < 1.0) {
                if ((lanes[lane_ids[0]].speculative_fallbacks % 16U) != 15U) {
                    return false;
                }
                K = 1U;
            }
        }
        if (options.mtp_draft_tokens_auto && options.fast_paths.adaptive_mtp && K > 0 &&
            min_rounds >= 8U && !enable_conf_gate) {
            const double c_draft =
                (rows == 1) ? 0.08 : ((rows == 2) ? 0.14 : ((rows <= 4) ? 0.35 : 0.58));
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
            if (rows == 1 && best_k == 0U &&
                (lanes[lane_ids[0]].speculative_fallbacks % 16U) == 15U) {
                best_k = 1U;
            }
            if (rows == 1) { lanes[lane_ids[0]].mtp_accept.current_k = best_k; }
            K = best_k;
        }
        if (K == 0) return false;

        const std::int32_t B = static_cast<std::int32_t>(rows);
        std::int32_t T_per   = static_cast<std::int32_t>(K + 1);
        std::int32_t T_tot   = B * T_per;
        nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp, K);

        // Stage initial tokens (row 0 of d_draft_grid) and initial hidden states (d_mtp_h_a).
        MtpHostIo& hio = *mtp_io_host;
        for (std::int32_t b = 0; b < B; ++b) {
            hio.h_init[b]                = lanes[lane_ids[b]].last;
            st_ptrs[b]->mtp_position     = start_pos[b] > 0 ? start_pos[b] - 1 : 0;
            // Reset MTP indexer cache at round start so intra-round reuse (MTP-T06) has zero
            // cross-round staleness while sharing d=0's exact top-k across d=1..K-1.
            st_ptrs[b]->mtp.cached_idx_pos = -1;
            st_ptrs[b]->mtp.cached_idx_k   = 0;
            check_cuda(cudaMemcpyAsync(d_mtp_h_a + static_cast<std::size_t>(b) * H * 2,
                                       last_hiddens + static_cast<std::size_t>(lane_ids[b]) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the MTP initial hidden gather");
        }
        check_cuda(cudaMemcpyAsync(d_draft_grid, hio.h_init,
                                   static_cast<std::size_t>(B) * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream),
                   "the MTP initial tokens upload");

        if (!all_greedy_unpenalized && !greedy_masked_screened) {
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
                const DrySpec dry_step0  = lane_dry_list(idx);
                cfg.dry                  = dry_step0.ptr;
                cfg.dry_multi_column     = dry_step0.multi_column;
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
                h_configs[idx]    = cfg;
                hio.batch_cfgs[b] = cfg;
            }
            check_cuda(cudaMemcpyAsync(d_batch_configs, hio.batch_cfgs,
                                       static_cast<std::size_t>(B) * sizeof(ops::SamplingConfig),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP batch sampling configs upload");
            for (std::uint32_t d = 0; d < K; ++d) {
                for (std::int32_t b = 0; b < B; ++b) {
                    hio.h_pos[static_cast<std::size_t>(d) * B + b] =
                        start_pos[b] + 1 + static_cast<std::int32_t>(d);
                }
            }
            check_cuda(cudaMemcpyAsync(d_draft_pos, hio.h_pos,
                                       static_cast<std::size_t>(K) * B * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP coalesced draft positions upload");
        }

        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates; // 16
        static const int s_mtp_root_fork = []() -> int {
            const char* s = std::getenv("INFERNIX_MTP_ROOT_FORK");
            if (s == nullptr || s[0] == '\0') { return 0; }
            return std::clamp(std::atoi(s), 0, 2);
        }();
        const bool can_root_fork =
            (s_mtp_root_fork > 0) && (B == 1) && (K >= 2U) && (K + 2U <= 16U) &&
            (start_pos[0] + static_cast<std::int32_t>(K + 2U) <= static_cast<std::int32_t>(max_context)) &&
            !any_constrained && !any_banned && !any_dry && !options.reproducible && use_screened_target &&
            (all_greedy_unpenalized || !greedy_path) &&
            (d_mtp_tree_rows != nullptr) &&
            (s_mtp_root_fork == 2 ||
             start_pos[0] + static_cast<std::int32_t>(K + 2U) <=
                 static_cast<std::int32_t>(text.indexer.top_k));
        const float min_logprob =
            use_min_p_cut ? static_cast<float>(std::log(options.draft_min_p))
                          : -std::numeric_limits<float>::infinity();
        std::uint32_t K_kept = K;
        const std::int32_t intra_reuse_win =
            (!options.reproducible && K >= 2U) ? static_cast<std::int32_t>(K + 1U) : 0;
        for (std::uint32_t d = 0; d < K; ++d) {
            nvtx::ScopedRange draft_range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Mtp, d);
            std::uint8_t* in_h  = (d & 1U) == 0U ? d_mtp_h_a : d_mtp_h_b;
            std::uint8_t* out_h = (d & 1U) == 0U ? d_mtp_h_b : d_mtp_h_a;
            Tensor tok_in(d_draft_grid + static_cast<std::size_t>(d) * B, DType::I32, {B});
            Tensor tok_out(d_draft_grid + static_cast<std::size_t>(d + 1) * B, DType::I32, {B});
            Tensor prev_t(in_h, DType::BF16, {H, B});
            Tensor next_t(out_h, DType::BF16, {H, B});
            Tensor conf_d(d_conf_step + ((B == 1 && use_sampled_pair_gate && d < 8U) ? d : 0U),
                          DType::FP32, {B});
            if (greedy_path) {
                if (use_screened_draft) {
                    Tensor* conf_arg = enable_conf_gate ? &conf_d : nullptr;
                    Tensor top_rows_t(d_top_rows, DType::I32, {C, B});
                    Tensor top_lps_t(d_top_lps, DType::FP32, {C, B});
                    const bool want_top0 = (can_root_fork && d == 0U);
                    execution::MtpStepGraph* mg =
                        options.use_cuda_graph
                            ? select_mtp_graph(B, tok_in.data, in_h, out_h, nullptr,
                                               want_top0 ? nullptr : tok_out.data, st_ptrs,
                                               want_top0 ? top_rows_t.data : nullptr,
                                               want_top0 ? top_lps_t.data : nullptr,
                                               conf_arg != nullptr ? conf_arg->data : nullptr)
                            : nullptr;
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, nullptr,
                                              want_top0 ? nullptr : &tok_out, *arena, execution,
                                              st_ptrs.data(), &moe_side, mg, options.fast_paths,
                                              want_top0 ? &top_rows_t : nullptr,
                                              want_top0 ? &top_lps_t : nullptr, conf_arg,
                                              intra_reuse_win, nullptr, expert_cache.get());
                    if (want_top0) {
                        check_cuda(cudaMemcpyAsync(tok_out.data, d_top_rows, sizeof(std::int32_t),
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "the MTP root-fork d0 copy");
                    }
                } else {
                    Tensor lg_b(logits, logit_dtype(), {vocab, B});
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, &lg_b,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              nullptr, options.fast_paths, nullptr, nullptr,
                                              nullptr, intra_reuse_win, nullptr,
                                              expert_cache.get());
                    ops::argmax(lg_b, tok_out, vocab, stream);
                }
            } else {
                Tensor top_rows_t(d_top_rows, DType::I32, {C, B});
                Tensor top_lps_t(d_top_lps, DType::FP32, {C, B});
                Tensor pos_t(d_draft_pos + static_cast<std::size_t>(d) * B, DType::I32, {B});
                Tensor cand_d(d_cand_step + static_cast<std::size_t>(d) * B * C, DType::I32, {C, B});
                Tensor q_d(d_q_step + static_cast<std::size_t>(d) * B * C, DType::FP32, {C, B});
                Tensor prior_d;
                if (d > 0) {
                    prior_d = Tensor(d_draft_grid + B, DType::I32, {B, static_cast<std::int32_t>(d)});
                }
                if (use_screened_draft) {
                    execution::MtpSampledDraftArgs s_args{
                        .configs      = reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs),
                        .pos          = pos_t,
                        .draw         = d,
                        .tok_out      = tok_out,
                        .cand_out     = cand_d,
                        .q_out        = q_d,
                        .conf_out     = conf_d,
                        .prior_drafts = prior_d,
                    };
                    execution::MtpStepGraph* mg =
                        options.use_cuda_graph
                            ? select_mtp_graph(B, tok_in.data, in_h, out_h, nullptr, nullptr,
                                               st_ptrs, top_rows_t.data, top_lps_t.data, nullptr,
                                               &s_args)
                            : nullptr;
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, nullptr,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              mg, options.fast_paths, &top_rows_t, &top_lps_t,
                                              nullptr, intra_reuse_win, &s_args,
                                              expert_cache.get());
                } else {
                    Tensor lg_b(logits, logit_dtype(), {vocab, B});
                    execution::mtp_step_batch(params, config, B, tok_in, prev_t, next_t, &lg_b,
                                              nullptr, *arena, execution, st_ptrs.data(), &moe_side,
                                              nullptr, options.fast_paths, nullptr, nullptr, nullptr,
                                              intra_reuse_win, nullptr, expert_cache.get());
                    ops::top_logprobs(lg_b, vocab, top_rows_t, top_lps_t, stream);
                    ops::speculative_sample_sparse_drafts(
                        top_rows_t, top_lps_t, nullptr,
                        reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), pos_t, d,
                        tok_out, cand_d, q_d, conf_d, stream, prior_d);
                }
            }
            if (enable_conf_gate) {
                if (use_sampled_pair_gate) {
                    // Single mid-round 8-byte D2H sync after d=1 (deciding K=2 vs K=3); zero sync
                    // at d=0 or d=2 and never throws away an already-drafted token.
                    if (d == 1U && d + 1U < K) {
                        check_cuda(cudaMemcpyAsync(hio.step_lps_io, d_conf_step,
                                                   2U * sizeof(float), cudaMemcpyDeviceToHost,
                                                   stream),
                                   "the MTP d1 pair confidence D2H");
                        sync_stream("the MTP d1 pair confidence sync");
                        const float p0 = Lane::MtpCumGate::sampled_rate_for(hio.step_lps_io[0]);
                        const float p1 = Lane::MtpCumGate::sampled_rate_for(hio.step_lps_io[1]);
                        if (p0 * p1 < Lane::MtpCumGate::kSampledPairThreshold) {
                            K_kept = 2U;
                            break;
                        }
                    }
                } else {
                    check_cuda(cudaMemcpyAsync(&hio.step_lp, d_conf_step, sizeof(float),
                                               cudaMemcpyDeviceToHost, stream),
                               "the MTP step confidence D2H");
                    sync_stream("the MTP step confidence sync");
                    if (hio.step_lp < min_logprob) {
                        K_kept = d;
                        break;
                    }
                }
            }
        }
        if (K_kept == 0U) {
            // When start_pos[0] >= 1, draft step d=0 already appended (k, v, ik) at start_pos[0] - 1.
            // When start_pos[0] == 0, there is no prior token pair to commit yet, so keep mtp_position = 0.
            st_ptrs[0]->mtp_position = start_pos[0];
            return false;
        }
        if (K_kept < K) {
            K     = K_kept;
            T_per = static_cast<std::int32_t>(K + 1U);
            T_tot = B * T_per;
        }

        // Single-kernel pack/transpose of d_draft_grid -> d_batch_ids (and drafts_kb / cand_kb /
        // q_kb for sampled multi-lane rounds) replacing up to 3*B + 1 D2D cudaMemcpy2DAsync calls.
        const bool use_root_fork = can_root_fork && (K >= 2U);
        const bool pack_sparse   = (!all_greedy_unpenalized && !greedy_masked_screened);
        std::array<std::int32_t, 16> h_mtp_acc_path{};
        for (std::int32_t i = 0; i < 16; ++i) { h_mtp_acc_path[i] = i; }
        bool used_tree_commit = false;

        if (use_root_fork) {
            const std::int32_t W_tree = static_cast<std::int32_t>(K + 2U);
            const std::int32_t K_tree = W_tree - 1;
            T_per                     = W_tree;
            T_tot                     = W_tree;
            batch_stride              = static_cast<std::uint32_t>(W_tree);

            ops::SpeculativeTreeRow trow{};
            trow.nodes      = W_tree;
            trow.main_depth = static_cast<std::int32_t>(K);
            trow.paths      = 2;
            trow.tree       = 1;
            trow.transport  = 0;
            trow.sampled    = 0;
            for (int i = 0; i < ops::kSpeculativeTreeMaxNodes; ++i) {
                trow.parent[i]        = -1;
                trow.depth[i]         = 0;
                trow.first_child[i]   = -1;
                trow.next_sibling[i]  = -1;
                trow.sibling_index[i] = 0;
            }
            for (std::int32_t c = 1; c <= static_cast<std::int32_t>(K); ++c) {
                trow.parent[c] = static_cast<std::int8_t>(c - 1);
                trow.depth[c]  = static_cast<std::int8_t>(c);
                if (c < static_cast<std::int32_t>(K)) {
                    trow.first_child[c] = static_cast<std::int8_t>(c + 1);
                }
            }
            trow.first_child[0]        = 1;
            trow.next_sibling[1]       = static_cast<std::int8_t>(K + 1U);
            trow.parent[K + 1U]        = 0;
            trow.depth[K + 1U]         = 1;
            trow.sibling_index[K + 1U] = 1;
            trow.path_length[0]        = static_cast<std::int8_t>(K + 1U);
            trow.owned_from[0]         = 0;
            for (std::int32_t c = 0; c <= static_cast<std::int32_t>(K); ++c) {
                trow.path_columns[0][c] = static_cast<std::int8_t>(c);
            }
            trow.path_length[1]     = 2;
            trow.owned_from[1]      = 1;
            trow.path_columns[1][0] = 0;
            trow.path_columns[1][1] = static_cast<std::int8_t>(K + 1U);

            std::array<std::int32_t, 16> h_tmasks{};
            for (std::int32_t c = 0; c <= static_cast<std::int32_t>(K); ++c) {
                h_tmasks[c] = (1 << (c + 1)) - 1;
            }
            h_tmasks[K + 1U] = 1 | (1 << static_cast<std::int32_t>(K + 1U));
            check_cuda(cudaMemcpyAsync(d_mtp_tree_rows, &trow, sizeof(trow),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP root-fork tree row upload");
            check_cuda(cudaMemcpyAsync(d_mtp_tree_masks, h_tmasks.data(),
                                       static_cast<std::size_t>(W_tree) * 4U,
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP root-fork tree masks upload");

            const std::uint64_t seed0 = lanes[lane_ids[0]].options->sampling.seed;
            ops::mtp_pack_root_fork_verify_inputs(
                d_draft_grid, all_greedy_unpenalized ? d_top_rows : nullptr, d_batch_ids,
                d_drafts_kb, pack_sparse ? d_cand_step : nullptr, pack_sparse ? d_cand_kb : nullptr,
                pack_sparse ? d_q_step : nullptr, pack_sparse ? d_q_kb : nullptr,
                static_cast<std::int32_t>(K), C, seed0, start_pos[0] + 1, stream);

            const std::uint64_t base_mask = 1ULL;
            std::uint64_t lead_mask       = 0ULL;
            for (std::int32_t t = 1; t < W_tree && t < 64; ++t) {
                lead_mask |= (1ULL << static_cast<std::uint32_t>(t));
            }
            const bool allow_draft_prune  = !options.reproducible;
            Tensor ids_t(d_batch_ids, DType::I32, {W_tree});
            Tensor hid_t(d_batch_hidden, DType::BF16, {H, W_tree});
            Tensor tree_rows_t(d_mtp_tree_rows, DType::I32, {ops::kSpeculativeTreeRowWords, 1});
            Tensor tree_masks_t(d_mtp_tree_masks, DType::I32, {W_tree, 1});

            std::array<std::uint32_t, kMaximumConcurrency> accepted_per_lane{};
            std::array<TokenId, 16> h_licensed{};

            if (all_greedy_unpenalized) {
                Tensor argmax_t(d_batch_argmax, DType::I32, {W_tree});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, W_tree, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, nullptr, argmax_t.data,
                                             st_ptrs, rep_ptrs, nullptr, nullptr, nullptr, nullptr,
                                             tree_rows_t.data, tree_masks_t.data, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, W_tree, ids_t, hid_t, nullptr,
                                               &argmax_t, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths, nullptr, nullptr,
                                               &tree_rows_t, &tree_masks_t, lead_mask,
                                               expert_cache.get());
                check_cuda(cudaMemcpyAsync(hio.h_inputs, d_batch_ids,
                                           static_cast<std::size_t>(W_tree) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP root-fork inputs D2H");
                check_cuda(cudaMemcpyAsync(hio.h_targets, d_batch_argmax,
                                           static_cast<std::size_t>(W_tree) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP root-fork targets D2H");
                sync_stream("the MTP root-fork greedy sync");
                std::uint32_t accepted = 1U;
                if (hio.h_targets[0] == hio.h_inputs[1]) {
                    for (std::uint32_t d = 0; d < K; ++d) {
                        if (hio.h_targets[d] == hio.h_inputs[1 + d]) {
                            accepted += 1U;
                        } else {
                            break;
                        }
                    }
                    for (std::uint32_t j = 0; j < accepted; ++j) {
                        h_licensed[j]     = hio.h_targets[j];
                        h_mtp_acc_path[j] = static_cast<std::int32_t>(j);
                    }
                } else if (hio.h_targets[0] == hio.h_inputs[K + 1U]) {
                    accepted          = 2U;
                    h_licensed[0]     = hio.h_targets[0];
                    h_licensed[1]     = hio.h_targets[K + 1U];
                    h_mtp_acc_path[0] = 0;
                    h_mtp_acc_path[1] = static_cast<std::int32_t>(K + 1U);
                    used_tree_commit  = true;
                } else {
                    h_licensed[0]     = hio.h_targets[0];
                    h_mtp_acc_path[0] = 0;
                }
                accepted_per_lane[0] = accepted;
                if (used_tree_commit) {
                    check_cuda(cudaMemcpyAsync(d_mtp_acc_path, h_mtp_acc_path.data(),
                                               static_cast<std::size_t>(accepted) * 4U,
                                               cudaMemcpyHostToDevice, stream),
                               "the MTP root-fork acc path upload");
                }
            } else {
                constexpr std::int32_t kCompactCap = 64;
                execution::CompactHeadOutput compact_out{
                    .ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, W_tree}),
                    .logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, W_tree}),
                    .counts = Tensor(d_compact_counts, DType::I32, {W_tree}),
                };
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, W_tree, true, allow_draft_prune, base_mask,
                                             ids_t.data, hid_t.data, nullptr, nullptr, st_ptrs,
                                             rep_ptrs, nullptr, compact_out.ids.data,
                                             compact_out.logits.data, compact_out.counts.data,
                                             tree_rows_t.data, tree_masks_t.data, lead_mask)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, W_tree, ids_t, hid_t, nullptr,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), allow_draft_prune, base_mask,
                                               &moe_side, bg, options.fast_paths, nullptr,
                                               &compact_out, &tree_rows_t, &tree_masks_t,
                                               lead_mask, expert_cache.get());
                const std::int32_t h_ext = K_tree;
                const std::int32_t h_len = start_pos[0] + 1;
                const std::int32_t h_anc = lanes[lane_ids[0]].last;
                check_cuda(cudaMemcpyAsync(d_spec_extents, &h_ext, 4U,
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP root-fork extent upload");
                check_cuda(cudaMemcpyAsync(d_spec_lengths, &h_len, 4U,
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP root-fork length upload");
                check_cuda(cudaMemcpyAsync(d_spec_anchors, &h_anc, 4U,
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP root-fork anchor upload");
                Tensor drafts_kb(d_drafts_kb, DType::I32, {K_tree, 1});
                Tensor cand_kb(d_cand_kb, DType::I32, {C, K_tree, 1});
                Tensor q_kb(d_q_kb, DType::FP32, {C, K_tree, 1});
                Tensor extents_t(d_spec_extents, DType::I32, {1});
                Tensor lengths_t(d_spec_lengths, DType::I32, {1});
                Tensor anchors_t(d_spec_anchors, DType::I32, {1});
                Tensor licensed_t(d_spec_licensed, DType::I32, {W_tree, 1});
                Tensor counts_t(d_spec_counts, DType::I32, {1});
                Tensor accepted_t(d_spec_accepted, DType::I32, {1});
                Tensor acc_path_t(d_mtp_acc_path, DType::I32, {W_tree, 1});
                Tensor acc_branch_t(d_mtp_acc_branch, DType::I32, {1});
                const ops::SpeculativeAcceptExecutionEnvelope accept_env{
                    .all_rows_greedy_without_penalties = false,
                    .block_verification                = false,
                    .update_token_counts               = false};
                ops::speculative_accept_compact_sparse_tree(
                    compact_out.ids.view({kCompactCap, W_tree, 1}),
                    compact_out.logits.view({kCompactCap, W_tree, 1}),
                    compact_out.counts.view({W_tree, 1}), drafts_kb, cand_kb, q_kb, extents_t,
                    tree_rows_t, lengths_t, anchors_t, licensed_t, counts_t, accepted_t,
                    acc_path_t, acc_branch_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), stream,
                    accept_env);
                check_cuda(cudaMemcpyAsync(hio.h_licensed, d_spec_licensed,
                                           static_cast<std::size_t>(W_tree) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP root-fork licensed D2H");
                check_cuda(cudaMemcpyAsync(hio.h_counts, d_spec_counts, 4U,
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP root-fork counts D2H");
                check_cuda(cudaMemcpyAsync(h_mtp_acc_path.data(), d_mtp_acc_path,
                                           static_cast<std::size_t>(W_tree) * 4U,
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP root-fork acc path D2H");
                sync_stream("the MTP root-fork sampled sync");
                const std::uint32_t accepted =
                    static_cast<std::uint32_t>(std::clamp<std::int32_t>(hio.h_counts[0], 1, W_tree));
                accepted_per_lane[0] = accepted;
                for (std::uint32_t i = 0; i < accepted; ++i) { h_licensed[i] = hio.h_licensed[i]; }
                used_tree_commit = (accepted >= 2U && h_mtp_acc_path[1] != 1);
            }

            const std::uint32_t idx = lane_ids[0];
            Lane& lane              = lanes[idx];
            auto& st                = *st_ptrs[0];
            std::uint32_t accepted  = accepted_per_lane[0];
            if (text.eos_token_id >= 0) {
                for (std::uint32_t j = 0; j < accepted; ++j) {
                    if (h_licensed[j] == text.eos_token_id) {
                        accepted = j + 1U;
                        break;
                    }
                }
            }
            for (std::uint32_t j = 0; j < accepted; ++j) { batch_tokens[j] = h_licensed[j]; }
            batch_counts[0] = static_cast<std::int32_t>(accepted);
            batch_rows[0]   = sequences[0];
            const std::int32_t last_col =
                std::clamp<std::int32_t>(h_mtp_acc_path[accepted - 1U], 0, W_tree - 1);
            check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                       d_batch_hidden + static_cast<std::size_t>(last_col) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the MTP root-fork accepted hidden copy");
            if (used_tree_commit) {
                execution::commit_gdp_replay_path(*rep_ptrs[0], d_mtp_acc_path,
                                                  static_cast<std::int32_t>(accepted), stream);
                execution::compact_dsa_tree_kv(config, st, start_pos[0], d_mtp_acc_path,
                                               static_cast<std::int32_t>(accepted), stream);
            } else {
                execution::commit_gdp_replay_batch(1, rep_ptrs.data(), batch_counts.data(), stream);
            }
            st.position = start_pos[0] + static_cast<std::int32_t>(accepted);
            if (accepted >= 2U) {
                const std::int32_t rc = static_cast<std::int32_t>(accepted - 1U);
                for (std::int32_t j = 0; j < rc; ++j) {
                    hio.h_refresh_ids[j]  = h_licensed[j];
                    hio.h_refresh_cols[j] = h_mtp_acc_path[j];
                }
                auto rscope = arena->scope();
                Tensor refresh_ids = arena->alloc(DType::I32, {rc});
                Tensor col_idx     = arena->alloc(DType::I32, {rc});
                check_cuda(cudaMemcpyAsync(refresh_ids.data, hio.h_refresh_ids,
                                           static_cast<std::size_t>(rc) * sizeof(TokenId),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP root-fork refresh ids upload");
                check_cuda(cudaMemcpyAsync(col_idx.data, hio.h_refresh_cols,
                                           static_cast<std::size_t>(rc) * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP root-fork refresh cols upload");
                Tensor refresh_h = arena->alloc(DType::BF16, {H, rc});
                ops::column_gather(hid_t, col_idx, refresh_h, stream);
                execution::SequenceState* r_st[1] = {&st};
                std::int32_t r_start[1]           = {start_pos[0]};
                std::int32_t r_cnt[1]             = {rc};
                execution::mtp_append_history_batch(params, config, 1, refresh_ids, refresh_h,
                                                    *arena, execution, r_st, r_start, r_cnt,
                                                    options.fast_paths);
            }
            st.mtp_position = start_pos[0] + static_cast<std::int32_t>(accepted) - 1;
            const std::uint32_t accepted_drafts = accepted - 1U;
            lane.mtp_accept.observe(K, accepted_drafts);
            lane.speculative_rounds += 1;
            lane.speculative_drafted += K;
            lane.speculative_accepted += accepted_drafts;
            lane.round_start = start_pos[0];
            lane.round_count = accepted;
            lane.pos         = st.position;
            lane.pending     = h_licensed[accepted - 1U];
            return true;
        }

        ops::mtp_pack_verify_inputs(
            d_draft_grid, d_batch_ids, pack_sparse ? d_drafts_kb : nullptr,
            (pack_sparse && B > 1) ? d_cand_step : nullptr,
            (pack_sparse && B > 1) ? d_cand_kb : nullptr,
            (pack_sparse && B > 1) ? d_q_step : nullptr,
            (pack_sparse && B > 1) ? d_q_kb : nullptr, B, static_cast<std::int32_t>(K), C, stream);

        std::uint64_t base_mask = 0ULL;
        std::uint64_t lead_mask = 0ULL;
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t r0 = static_cast<std::uint32_t>(b * T_per);
            base_mask |= (1ULL << r0);
            // Protect every linear MTP draft column with `lead_experts` (preventing k_floor=1
            // single-expert collapse on tok 2..K at B=1, K=2..3; unchanged at B>=2, K=1).
            for (std::int32_t t = 1; t < T_per && (r0 + static_cast<std::uint32_t>(t)) < 64U; ++t) {
                lead_mask |= (1ULL << (r0 + static_cast<std::uint32_t>(t)));
            }
        }
        const bool allow_draft_prune = !options.reproducible;

        Tensor ids_t(d_batch_ids, DType::I32, {T_tot});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_tot});
        batch_stride = static_cast<std::uint32_t>(T_per);

        std::array<std::uint32_t, kMaximumConcurrency> accepted_per_lane{};
        std::array<TokenId, 16> h_licensed{};

        std::array<std::int32_t, kMaximumConcurrency> dry_extents{};
        for (std::int32_t b = 0; b < B; ++b) { dry_extents[b] = static_cast<std::int32_t>(K); }
        if (all_greedy_unpenalized || greedy_masked_screened) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {T_tot});
            {
                nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp, T_tot);
                if (use_screened_target) {
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                                 ids_t.data, hid_t.data, nullptr, argmax_t.data,
                                                 st_ptrs, rep_ptrs, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, lead_mask)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, nullptr,
                                                   &argmax_t, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), allow_draft_prune, base_mask,
                                                   &moe_side, bg, options.fast_paths, nullptr,
                                                   nullptr, nullptr, nullptr, lead_mask,
                                                   expert_cache.get());
                } else {
                    Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_tot});
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                                 ids_t.data, hid_t.data, lg_t.data, nullptr,
                                                 st_ptrs, rep_ptrs, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, lead_mask)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                                   nullptr, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), allow_draft_prune, base_mask,
                                                   &moe_side, bg, options.fast_paths, nullptr,
                                                   nullptr, nullptr, nullptr, lead_mask,
                                                   expert_cache.get());
                    ops::argmax(lg_t, argmax_t, vocab, stream);
                }
            }
            check_cuda(cudaMemcpyAsync(hio.h_inputs, d_batch_ids,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP verify inputs D2H");
            check_cuda(cudaMemcpyAsync(hio.h_targets, d_batch_argmax,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP verify targets D2H");
            sync_stream("the MTP verify sync");
            TokenId* h_inputs  = hio.h_inputs;
            TokenId* h_targets = hio.h_targets;
            if (greedy_masked_screened) {
                std::uint32_t accepted = 1U;
                for (std::uint32_t d = 0; d < K; ++d) {
                    if (h_targets[d] == h_inputs[1 + d]) {
                        accepted += 1U;
                    } else {
                        break;
                    }
                }
                std::uint32_t* h_slot     = h_masks;
                const std::size_t words_n = static_cast<std::size_t>(accepted) * mask_words;
                const std::span<const TokenId> drafts_b(
                    h_inputs + 1U, static_cast<std::size_t>(accepted - 1U));
                const std::uint64_t masked_dead_bits =
                    masks->fill(0, drafts_b, std::span<std::uint32_t>(h_slot, words_n));
                runtime::PendingRowFailure fallback_failure = runtime::PendingRowFailure::None;
                for (std::uint32_t j = 0; j < accepted; ++j) {
                    const std::uint32_t* col_mask = h_slot + static_cast<std::size_t>(j) * mask_words;
                    if (!mask_word_allows(col_mask, h_targets[j])) {
                        const bool col_dead = (masked_dead_bits & (1ULL << j)) != 0ULL;
                        TokenId fixed       = h_targets[j];
                        fallback_failure    = sample_masked_column_fallback(
                            lane_ids[0], d_batch_hidden + static_cast<std::size_t>(j) * H * 2,
                            col_mask, col_dead, masks, 0, fixed);
                        h_targets[j] = fixed;
                        accepted     = j + 1U;
                        break;
                    }
                }
                const std::uint64_t reached =
                    accepted >= 64U ? ~0ULL : ((1ULL << accepted) - 1ULL);
                if (fallback_failure != runtime::PendingRowFailure::None) {
                    batch_failures[0] = fallback_failure;
                } else if ((masked_dead_bits & reached) != 0ULL) {
                    batch_failures[0] = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
                accepted_per_lane[0] = accepted;
                for (std::uint32_t j = 0; j < accepted; ++j) { h_licensed[j] = h_targets[j]; }
            } else {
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
            }
        } else {
            // Read drafted token ids before target verify when any row needs grammar masks or
            // multi-column DRY, launch the 40-layer trunk forward async, and overlap CPU mask/DRY
            // generation with GPU trunk execution. Use the fast compact screened head
            // optimistically whenever no lane has presence/frequency penalties or was previously
            // in a tight mask; if a mask turns tight or a banned/DRY-penalized token beats the
            // best compact candidate (`compact_masked_top != 0`), re-project already-computed
            // `hid_t` through the exact full-vocab head while keeping `nonfinite` strictly
            // reserved for NaN/Inf.
            std::array<std::uint64_t, kMaximumConcurrency> dead_bits{};
            if (any_constrained || any_dry) {
                check_cuda(cudaMemcpyAsync(hio.h_verify_ids, d_batch_ids,
                                           static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP draft ids D2H");
                sync_stream("the MTP draft ids sync", /*constraint_wait=*/any_constrained);
            }
            constexpr std::int32_t kCompactCap = 64;
            const bool can_try_compact =
                use_screened_target &&
                (!(any_constrained || any_banned || any_dry) || !any_penalties);
            const bool use_compact =
                can_try_compact && (!any_constrained || !any_last_tight);
            execution::CompactHeadOutput compact_out{};
            Tensor lg_t;
            {
                nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp, T_tot);
                if (use_compact) {
                    compact_out.ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, T_tot});
                    compact_out.logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, T_tot});
                    compact_out.counts = Tensor(d_compact_counts, DType::I32, {T_tot});
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                                 ids_t.data, hid_t.data, nullptr, nullptr, st_ptrs,
                                                 rep_ptrs, nullptr, compact_out.ids.data,
                                                 compact_out.logits.data, compact_out.counts.data,
                                                 nullptr, nullptr, lead_mask)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, nullptr,
                                                   nullptr, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), allow_draft_prune, base_mask,
                                                   &moe_side, bg, options.fast_paths, nullptr,
                                                   &compact_out, nullptr, nullptr, lead_mask,
                                                   expert_cache.get());
                } else {
                    lg_t = Tensor(d_verify_logits, logit_dtype(), {vocab, T_tot});
                    execution::BatchDecodeGraph* bg =
                        options.use_cuda_graph
                            ? select_batch_graph(B, T_per, true, allow_draft_prune, base_mask,
                                                 ids_t.data, hid_t.data, lg_t.data, nullptr,
                                                 st_ptrs, rep_ptrs, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, lead_mask)
                            : nullptr;
                    execution::batch_trunk_forward(params, config, B, T_per, ids_t, hid_t, &lg_t,
                                                   nullptr, *arena, execution, st_ptrs.data(),
                                                   rep_ptrs.data(), allow_draft_prune, base_mask,
                                                   &moe_side, bg, options.fast_paths, nullptr,
                                                   nullptr, nullptr, nullptr, lead_mask,
                                                   expert_cache.get());
                }
            }
            bool all_masks_nearly_open = true;
            if (any_constrained) {
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::size_t mrow = static_cast<std::size_t>(b);
                    if (!masks->constrained(mrow)) {
                        lanes[lane_ids[b]].last_mask_tight = false;
                        continue;
                    }
                    const std::size_t slot_base = mrow * static_cast<std::size_t>(T_per);
                    const std::size_t words_n   = static_cast<std::size_t>(T_per) * mask_words;
                    std::uint32_t* h_slot       = h_masks + slot_base * mask_words;
                    std::uint32_t* d_slot       = d_masks + slot_base * mask_words;
                    const std::span<const TokenId> drafts_b(
                        hio.h_verify_ids + static_cast<std::size_t>(b) * T_per + 1U, K);
                    dead_bits[b] =
                        masks->fill(mrow, drafts_b, std::span<std::uint32_t>(h_slot, words_n));
                    bool row_nearly_open = (dead_bits[b] == 0ULL);
                    if (row_nearly_open) {
                        for (std::int32_t col = 0; col < T_per; ++col) {
                            if (!mask_nearly_open(h_slot + static_cast<std::size_t>(col) * mask_words,
                                                  mask_words, vocab, 8U)) {
                                row_nearly_open = false;
                                break;
                            }
                        }
                    }
                    lanes[lane_ids[b]].last_mask_tight = !row_nearly_open;
                    if (!row_nearly_open) { all_masks_nearly_open = false; }
                    const std::size_t bytes = words_n * sizeof(std::uint32_t);
                    check_cuda(cudaMemcpyAsync(d_slot, h_slot, bytes, cudaMemcpyHostToDevice, stream),
                               "the MTP grammar masks upload");
                    masks->uploaded(mrow, bytes);
                }
            }
            bool any_dry_nonempty = false;
            if (any_dry) {
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::uint32_t idx = lane_ids[b];
                    const std::span<const TokenId> drafts_b(
                        hio.h_verify_ids + static_cast<std::size_t>(b) * T_per + 1U, K);
                    const DrySpec dry = pack_lane_dry_list(idx, drafts_b, &dry_extents[b]);
                    hio.batch_cfgs[b].dry              = dry.ptr;
                    hio.batch_cfgs[b].dry_multi_column = dry.multi_column;
                    h_configs[idx].dry                 = dry.ptr;
                    h_configs[idx].dry_multi_column    = dry.multi_column;
                    any_dry_nonempty                   = any_dry_nonempty || dry.nonempty;
                }
            }
            const bool guard_compact = any_constrained || any_banned || any_dry_nonempty;
            // [K, B] drafts_kb and [16, K, B] cand_kb / q_kb were already packed by
            // ops::mtp_pack_verify_inputs before trunk verify.
            Tensor drafts_kb(d_drafts_kb, DType::I32, {static_cast<std::int32_t>(K), B});
            Tensor cand_kb = (B == 1)
                                 ? Tensor(d_cand_step, DType::I32, {C, static_cast<std::int32_t>(K), 1})
                                 : Tensor(d_cand_kb, DType::I32, {C, static_cast<std::int32_t>(K), B});
            Tensor q_kb    = (B == 1)
                                 ? Tensor(d_q_step, DType::FP32, {C, static_cast<std::int32_t>(K), 1})
                                 : Tensor(d_q_kb, DType::FP32, {C, static_cast<std::int32_t>(K), B});
            for (std::int32_t b = 0; b < B; ++b) {
                hio.h_spec_meta[b]                           = dry_extents[b];
                hio.h_spec_meta[kMaximumConcurrency + b]     = start_pos[b] + 1;
                hio.h_spec_meta[2 * kMaximumConcurrency + b] = hio.h_init[b];
            }
            check_cuda(cudaMemcpyAsync(d_spec_extents, hio.h_spec_meta,
                                       3 * kMaximumConcurrency * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP coalesced spec meta upload");
            Tensor extents_t(d_spec_extents, DType::I32, {B});
            Tensor lengths_t(d_spec_lengths, DType::I32, {B});
            Tensor anchors_t(d_spec_anchors, DType::I32, {B});
            Tensor licensed_t(d_spec_licensed, DType::I32, {T_per, B});
            Tensor counts_t(d_spec_counts, DType::I32, {B});
            Tensor accepted_t(d_spec_accepted, DType::I32, {B});
            const ops::SpeculativeAcceptExecutionEnvelope accept_env{
                .all_rows_greedy_without_penalties = false,
                .block_verification                = options.fast_paths.block_verification,
                .update_token_counts               = false};
            check_cuda(cudaMemsetAsync(d_compact_nonfinite, 0,
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t), stream),
                       "the MTP nonfinite clear");
            const bool run_compact_accept = use_compact && (!any_constrained || all_masks_nearly_open);
            if (run_compact_accept) {
                if (guard_compact) {
                    check_cuda(cudaMemsetAsync(d_compact_masked_top, 0,
                                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                               stream),
                               "the MTP compact masked-top clear");
                }
                for (std::int32_t b = 0; b < B; ++b) {
                    hio.batch_cfgs[b].nonfinite = d_compact_nonfinite + b;
                    hio.batch_cfgs[b].compact_masked_top =
                        guard_compact ? (d_compact_masked_top + b) : nullptr;
                }
                check_cuda(cudaMemcpyAsync(d_batch_configs, hio.batch_cfgs,
                                           static_cast<std::size_t>(B) *
                                               sizeof(ops::SamplingConfig),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP compact guarded configs upload");
                ops::speculative_accept_compact_drafts(
                    compact_out.ids.view({kCompactCap, T_per, B}),
                    compact_out.logits.view({kCompactCap, T_per, B}),
                    compact_out.counts.view({T_per, B}), drafts_kb, extents_t, lengths_t, anchors_t,
                    licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), stream,
                    accept_env, cand_kb, q_kb);
            } else {
                for (std::int32_t b = 0; b < B; ++b) {
                    hio.batch_cfgs[b].nonfinite          = d_compact_nonfinite + b;
                    hio.batch_cfgs[b].compact_masked_top = nullptr;
                }
                check_cuda(cudaMemcpyAsync(d_batch_configs, hio.batch_cfgs,
                                           static_cast<std::size_t>(B) *
                                               sizeof(ops::SamplingConfig),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP full-vocab configs upload");
                if (use_compact) {
                    // Single transition round where a row just entered a tight grammar mask:
                    // project already-computed `hid_t` through the exact full-vocab head.
                    lg_t = Tensor(d_verify_logits, logit_dtype(), {vocab, T_tot});
                    ops::linear(hid_t, params.output_head.weight, lg_t, params.output_head.policy,
                                *arena, stream);
                }
                Tensor target_dummy(d_target_dummy, DType::I32, {T_per, B});
                bool need_target_argmax = false;
                for (std::int32_t b = 0; b < B; ++b) {
                    if (needs_greedy_target_argmax(hio.batch_cfgs[b])) {
                        need_target_argmax = true;
                        break;
                    }
                }
                if (need_target_argmax) {
                    Tensor target_flat(d_target_dummy, DType::I32, {T_tot});
                    ops::argmax(lg_t, target_flat, vocab, stream);
                }
                ops::speculative_accept_sparse_drafts(
                    target_dummy, lg_t.view({vocab, T_per, B}), drafts_kb, cand_kb, q_kb, extents_t,
                    lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), accept_env,
                    *arena, stream);
            }
            check_cuda(cudaMemcpyAsync(hio.h_licensed, d_spec_licensed,
                                       static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP sparse licensed D2H");
            check_cuda(cudaMemcpyAsync(hio.h_counts, d_spec_counts,
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP sparse counts D2H");
            for (std::int32_t b = 0; b < B; ++b) {
                hio.compact_nonfinite[b]  = 0;
                hio.compact_masked_top[b] = 0;
            }
            check_cuda(cudaMemcpyAsync(hio.compact_nonfinite, d_compact_nonfinite,
                                       static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the MTP nonfinite D2H");
            if (run_compact_accept && guard_compact) {
                check_cuda(cudaMemcpyAsync(hio.compact_masked_top, d_compact_masked_top,
                                           static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP compact masked-top D2H");
            }
            sync_stream("the MTP sparse accept sync");
            bool any_row_masked_fallback = false;
            if (run_compact_accept && guard_compact) {
                for (std::int32_t b = 0; b < B; ++b) {
                    if (hio.compact_masked_top[b] != 0 && hio.compact_nonfinite[b] == 0) {
                        any_row_masked_fallback = true;
                        break;
                    }
                }
            }
            if (any_row_masked_fallback) {
                // Masked/banned candidate beat or matched the best legal compact candidate:
                // re-project already-computed `hid_t` through the exact full-vocab head and rerun
                // exact sparse acceptance without repeating the 40-layer trunk forward, keeping
                // per-row `nonfinite` wired so genuine NaN/Inf logits remain isolated per row.
                check_cuda(cudaMemsetAsync(d_compact_nonfinite, 0,
                                           static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                           stream),
                           "the MTP compact fallback nonfinite clear");
                for (std::int32_t b = 0; b < B; ++b) {
                    hio.batch_cfgs[b].nonfinite          = d_compact_nonfinite + b;
                    hio.batch_cfgs[b].compact_masked_top = nullptr;
                }
                check_cuda(cudaMemcpyAsync(d_batch_configs, hio.batch_cfgs,
                                           static_cast<std::size_t>(B) *
                                               sizeof(ops::SamplingConfig),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP compact fallback configs upload");
                check_cuda(cudaMemcpyAsync(d_spec_extents, hio.h_spec_meta,
                                           3 * kMaximumConcurrency * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP compact fallback spec meta restore");
                Tensor lg_fb(d_verify_logits, logit_dtype(), {vocab, T_tot});
                ops::linear(hid_t, params.output_head.weight, lg_fb, params.output_head.policy,
                            *arena, stream);
                Tensor target_dummy(d_target_dummy, DType::I32, {T_per, B});
                bool need_target_argmax = false;
                for (std::int32_t b = 0; b < B; ++b) {
                    if (needs_greedy_target_argmax(hio.batch_cfgs[b])) {
                        need_target_argmax = true;
                        break;
                    }
                }
                if (need_target_argmax) {
                    Tensor target_flat(d_target_dummy, DType::I32, {T_tot});
                    ops::argmax(lg_fb, target_flat, vocab, stream);
                }
                ops::speculative_accept_sparse_drafts(
                    target_dummy, lg_fb.view({vocab, T_per, B}), drafts_kb, cand_kb, q_kb,
                    extents_t, lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), accept_env,
                    *arena, stream);
                check_cuda(cudaMemcpyAsync(hio.h_licensed, d_spec_licensed,
                                           static_cast<std::size_t>(T_tot) * sizeof(TokenId),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP compact fallback licensed D2H");
                check_cuda(cudaMemcpyAsync(hio.h_counts, d_spec_counts,
                                           static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP compact fallback counts D2H");
                check_cuda(cudaMemcpyAsync(hio.compact_nonfinite, d_compact_nonfinite,
                                           static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, stream),
                           "the MTP compact fallback nonfinite D2H");
                sync_stream("the MTP compact fallback sync");
            }
            for (std::int32_t b = 0; b < B; ++b) {
                accepted_per_lane[b] = static_cast<std::uint32_t>(
                    std::clamp<std::int32_t>(hio.h_counts[b], 1, dry_extents[b] + 1));
                const std::uint64_t reached =
                    accepted_per_lane[b] >= 64U ? ~0ULL : ((1ULL << accepted_per_lane[b]) - 1ULL);
                if (hio.compact_nonfinite[b] != 0) {
                    batch_failures[b] = runtime::PendingRowFailure::NonFiniteLogits;
                } else if ((dead_bits[b] & reached) != 0ULL) {
                    batch_failures[b] = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
            }
            for (std::int32_t i = 0; i < T_tot; ++i) { h_licensed[i] = hio.h_licensed[i]; }
        }

        std::int32_t refresh_lanes = 0;
        std::int32_t refresh_tot   = 0;
        std::array<execution::SequenceState*, kMaximumConcurrency> refresh_states{};
        std::array<std::int32_t, kMaximumConcurrency> refresh_starts{};
        std::array<std::int32_t, kMaximumConcurrency> refresh_counts{};
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t idx = lane_ids[b];
            Lane& lane              = lanes[idx];
            auto& st                = *st_ptrs[b];
            const std::int32_t base = b * T_per;
            std::uint32_t accepted  = accepted_per_lane[b];
            if (text.eos_token_id >= 0) {
                for (std::uint32_t j = 0; j < accepted; ++j) {
                    if (h_licensed[base + j] == text.eos_token_id) {
                        accepted             = j + 1U;
                        accepted_per_lane[b] = accepted;
                        break;
                    }
                }
            }
            for (std::uint32_t j = 0; j < accepted; ++j) {
                batch_tokens[static_cast<std::size_t>(b) * batch_stride + j] = h_licensed[base + j];
            }
            batch_counts[b] = static_cast<std::int32_t>(accepted);
            batch_rows[b]   = sequences[b];

            if (accepted >= 2U) {
                const std::int32_t rc = static_cast<std::int32_t>(accepted - 1U);
                for (std::int32_t j = 0; j < rc; ++j) {
                    hio.h_refresh_ids[refresh_tot]  = h_licensed[base + j];
                    hio.h_refresh_cols[refresh_tot] = base + j;
                    ++refresh_tot;
                }
                refresh_states[refresh_lanes] = &st;
                refresh_starts[refresh_lanes] = start_pos[b];
                refresh_counts[refresh_lanes] = rc;
                ++refresh_lanes;
            }
            check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                       d_batch_hidden +
                                           static_cast<std::size_t>(base + accepted - 1U) * H * 2,
                                       static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                       stream),
                       "the MTP accepted hidden copy");
            st.position = start_pos[b] + static_cast<std::int32_t>(accepted);

            const std::uint32_t eff_k           = static_cast<std::uint32_t>(dry_extents[b]);
            const std::uint32_t accepted_drafts = accepted - 1U;
            if (eff_k > 0U) {
                lane.mtp_accept.observe(eff_k, accepted_drafts);
            }
            lane.speculative_rounds += 1;
            lane.speculative_drafted += eff_k;
            lane.speculative_accepted += accepted_drafts;
            for (std::uint32_t d = 0; d < accepted_drafts && d < lane.speculative_accepted_at.size();
                 ++d) {
                lane.speculative_accepted_at[d] += 1;
            }
            if (eff_k > 0U && accepted == eff_k + 1U &&
                eff_k - 1U < lane.speculative_full_rounds_by_length.size()) {
                lane.speculative_full_rounds_by_length[eff_k - 1U] += 1;
            }
            lane.round_start = start_pos[b];
            lane.round_count = accepted;
            lane.pos         = st.position;
            lane.pending     = batch_tokens[static_cast<std::size_t>(b) * batch_stride + accepted - 1U];
        }
        if (refresh_tot > 0) {
            auto scope         = arena->scope();
            Tensor refresh_ids = arena->alloc(DType::I32, {refresh_tot});
            check_cuda(cudaMemcpyAsync(refresh_ids.data, hio.h_refresh_ids,
                                       static_cast<std::size_t>(refresh_tot) * sizeof(TokenId),
                                       cudaMemcpyHostToDevice, stream),
                       "the MTP batched refresh ids upload");
            Tensor refresh_h;
            if (refresh_lanes == 1) {
                refresh_h = hid_t.slice(1, hio.h_refresh_cols[0], refresh_tot);
            } else {
                Tensor col_idx = arena->alloc(DType::I32, {refresh_tot});
                check_cuda(cudaMemcpyAsync(col_idx.data, hio.h_refresh_cols,
                                           static_cast<std::size_t>(refresh_tot) * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream),
                           "the MTP batched refresh cols upload");
                refresh_h = arena->alloc(DType::BF16, {H, refresh_tot});
                ops::column_gather(hid_t, col_idx, refresh_h, stream);
            }
            execution::mtp_append_history_batch(params, config, refresh_lanes, refresh_ids,
                                                refresh_h, *arena, execution, refresh_states.data(),
                                                refresh_starts.data(), refresh_counts.data(),
                                                options.fast_paths);
        }
        execution::commit_gdp_replay_batch(B, rep_ptrs.data(), batch_counts.data(), stream);
        return true;
    }

    // Single-lane SuffixAutomaton copy-drafting round (K up to 63 -> T_grid in {4, 8, 16, 32, 64}):
    // Zero neural draft steps, unpruned exact verification, adaptive K ramp-up / misfire backoff,
    // supports greedy (screened head), lossless sampled, and xgrammar-constrained / reasoning-banned
    // verification via `speculative_accept_sparse_drafts`, keeping MTP / DFlash2 KV synchronized.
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
        const std::uint32_t licensed_left =
            lane.step_budget > 0U ? std::min(output_left, lane.step_budget) : output_left;
        const std::uint32_t budget_fit = licensed_left > 0U ? licensed_left - 1U : 0U;
        const std::uint32_t K_cap      = std::min({ngram_draft_tokens, max_fit, budget_fit});
        if (K_cap == 0U || lane.history_tokens.empty()) { return false; }

        // If DRY is actively penalizing a repeated continuation at step 0, do not let
        // SuffixAutomaton copy-drafting attempt to accelerate the exact loop DRY is breaking.
        // Prompt-only copies from system/user/tool outputs leave assistant/output DRY empty and stay fast.
        const bool row_dry = runtime::dry_active(lane.options->sampling);
        if (row_dry && lane_dry_list(idx).nonempty) { return false; }

        const std::size_t h_len = std::min<std::size_t>(lane.history_tokens.size(), 64U);
        const auto history_tail = std::span<const TokenId>(
            lane.history_tokens.data() + lane.history_tokens.size() - h_len, h_len);
        const std::uint32_t neural_drafts =
            dflash2_draft_tokens > 0U
                ? std::min<std::uint32_t>(dflash2_draft_tokens, 5U)
                : (mtp_draft_tokens > 0U ? std::min<std::uint32_t>(mtp_draft_tokens, 3U) : 0U);
        const std::uint32_t min_match_eff =
            lane.ngram_adaptive.effective_min_match(ngram_min_match);
        auto match =
            lane.ngram->propose_for_round(history_tail, K_cap, neural_drafts, min_match_eff);
        if (match.tokens.empty()) { return false; }

        const std::uint32_t K_lim = lane.ngram_adaptive.round_k_limit(K_cap, match.matched);
        const std::uint32_t K_eff =
            static_cast<std::uint32_t>(std::min<std::size_t>(match.tokens.size(), K_lim));
        if (K_eff == 0U || (K_eff < K_cap && K_eff <= neural_drafts)) { return false; }

        std::int32_t T_grid = (K_eff <= 3U) ? 4
                            : ((K_eff <= 7U) ? 8
                               : ((K_eff <= 15U) ? 16
                                  : ((K_eff <= 31U) ? 32 : 64)));
        if (start_pos + T_grid > static_cast<std::int32_t>(max_context)) {
            T_grid = static_cast<std::int32_t>(K_eff + 1U);
        }
        if (T_grid > 16 && ngram_gdp_replay.window_stride < T_grid) {
            T_grid = 16;
        }
        const std::uint32_t K_run =
            std::min<std::uint32_t>(K_eff, static_cast<std::uint32_t>(T_grid - 1));
        const std::uint64_t base_mask =
            (T_grid >= 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(T_grid)) - 1ULL);

        const bool row_constrained = masks != nullptr && masks->constrained(0);
        const bool row_banned      = masks != nullptr && masks->reasoning_ban(0).active();
        const bool greedy_plain = !row_constrained && !row_banned && !row_dry &&
                                  !(lane.options->sampling.temperature > 0.0F) &&
                                  lane.options->sampling.presence_penalty == 0.0F &&
                                  lane.options->sampling.frequency_penalty == 0.0F;
        const bool use_screened =
            options.fast_paths.screened_lm_head && has_target_screen_head();

        std::array<TokenId, 64> h_ids{};
        h_ids[0] = lane.last;
        for (std::uint32_t d = 0; d < K_run; ++d) { h_ids[1 + d] = match.tokens[d]; }
        for (std::int32_t j = static_cast<std::int32_t>(1 + K_run); j < T_grid; ++j) {
            h_ids[j] = lane.last;
        }
        check_cuda(cudaMemcpyAsync(d_batch_ids, h_ids.data(),
                                   static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                   cudaMemcpyHostToDevice, stream),
                   "the ngram verify ids upload");

        std::array<execution::SequenceState*, kMaximumConcurrency> st_ptrs{};
        std::array<execution::GdpReplayRecord*, kMaximumConcurrency> rep_ptrs{};
        st_ptrs[0]  = &st;
        rep_ptrs[0] = (T_grid > 16) ? bind_ngram_gdp_replay(idx) : bind_gdp_replay_row(0, idx);

        Tensor ids_t(d_batch_ids, DType::I32, {T_grid});
        Tensor hid_t(d_batch_hidden, DType::BF16, {H, T_grid});
        std::array<TokenId, 64> h_licensed{};
        std::uint32_t accepted  = 1U;
        std::int32_t dry_extent = static_cast<std::int32_t>(K_run);

        const std::int32_t valid_ngram_tokens = static_cast<std::int32_t>(K_run + 1U);
        const bool ngram_subblock_pool        = (T_grid > 8);
        if (greedy_plain) {
            Tensor argmax_t(d_batch_argmax, DType::I32, {T_grid});
            if (use_screened) {
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, base_mask, ids_t.data,
                                             hid_t.data, nullptr, argmax_t.data, st_ptrs, rep_ptrs,
                                             dflash_features, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 0ULL, ngram_subblock_pool)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, nullptr,
                                               &argmax_t, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               base_mask, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr, 0ULL,
                                               expert_cache.get(), valid_ngram_tokens,
                                               ngram_subblock_pool);
            } else {
                Tensor lg_t(d_verify_logits, logit_dtype(), {vocab, T_grid});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, base_mask, ids_t.data,
                                             hid_t.data, lg_t.data, nullptr, st_ptrs, rep_ptrs,
                                             dflash_features, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 0ULL, ngram_subblock_pool)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               base_mask, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr, 0ULL,
                                               expert_cache.get(), valid_ngram_tokens,
                                               ngram_subblock_pool);
                ops::argmax(lg_t, argmax_t, vocab, stream);
            }
            TokenId* h_targets = mtp_io_host->h_targets;
            check_cuda(cudaMemcpyAsync(h_targets, d_batch_argmax,
                                       static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram verify targets D2H");
            sync_stream("the ngram verify sync");
            for (std::uint32_t d = 0; d < K_run; ++d) {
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
            const DrySpec dry     = pack_lane_dry_list(
                idx, std::span<const TokenId>(h_ids.data() + 1U, K_run), &dry_extent);
            cfg.dry               = dry.ptr;
            cfg.dry_multi_column  = dry.multi_column;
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

            constexpr std::int32_t kCompactCap = 64;
            const bool use_compact =
                use_screened && !row_constrained && !row_banned && !dry.nonempty;
            execution::CompactHeadOutput compact_out{};
            Tensor lg_t;
            if (use_compact) {
                compact_out.ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, T_grid});
                compact_out.logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, T_grid});
                compact_out.counts = Tensor(d_compact_counts, DType::I32, {T_grid});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, base_mask, ids_t.data,
                                             hid_t.data, nullptr, nullptr, st_ptrs, rep_ptrs,
                                             dflash_features, compact_out.ids.data,
                                             compact_out.logits.data, compact_out.counts.data,
                                             nullptr, nullptr, 0ULL, ngram_subblock_pool)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, nullptr,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               base_mask, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), &compact_out, nullptr, nullptr,
                                               0ULL, expert_cache.get(), valid_ngram_tokens,
                                               ngram_subblock_pool);
            } else {
                lg_t = Tensor(d_verify_logits, logit_dtype(), {vocab, T_grid});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(1, T_grid, true, false, base_mask, ids_t.data,
                                             hid_t.data, lg_t.data, nullptr, st_ptrs, rep_ptrs,
                                             dflash_features, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 0ULL, ngram_subblock_pool)
                        : nullptr;
                execution::batch_trunk_forward(params, config, 1, T_grid, ids_t, hid_t, &lg_t,
                                               nullptr, *arena, execution, st_ptrs.data(),
                                               rep_ptrs.data(), /*allow_draft_prune=*/false,
                                               base_mask, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr, 0ULL,
                                               expert_cache.get(), valid_ngram_tokens,
                                               ngram_subblock_pool);
            }
            std::uint64_t dead_bits = 0ULL;
            if (row_constrained) {
                const std::size_t words_n = static_cast<std::size_t>(K_run + 1U) * mask_words;
                dead_bits = masks->fill(0, std::span<const TokenId>(h_ids.data() + 1U, K_run),
                                        std::span<std::uint32_t>(h_masks, words_n));
                const std::size_t bytes = words_n * sizeof(std::uint32_t);
                check_cuda(cudaMemcpyAsync(d_masks, h_masks, bytes, cudaMemcpyHostToDevice, stream),
                           "the ngram grammar masks upload");
                masks->uploaded(0, bytes);
            }

            constexpr std::int32_t C = ops::kSparseSpeculativeCandidates; // 16
            static_assert(kMaximumConcurrency * 16U >= 64U,
                          "d_drafts_kb/d_cand_step/d_q_step must hold single-lane K<=63");
            const std::int32_t K_grid = T_grid - 1;
            std::array<std::int32_t, 16 * 63> h_cand{};
            std::array<float, 16 * 63> h_q{};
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
            const std::int32_t h_ext = dry_extent;
            const std::int32_t h_len_pos = start_pos + 1;
            const std::int32_t h_anc = lane.last;
            check_cuda(cudaMemcpyAsync(d_spec_extents, &h_ext, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram extent upload");
            check_cuda(cudaMemcpyAsync(d_spec_lengths, &h_len_pos, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram length upload");
            check_cuda(cudaMemcpyAsync(d_spec_anchors, &h_anc, 4, cudaMemcpyHostToDevice, stream),
                       "the ngram anchor upload");

            Tensor drafts_kb(d_drafts_kb, DType::I32, {K_grid, 1});
            Tensor cand_kb(d_cand_step, DType::I32, {C, K_grid, 1});
            Tensor q_kb(d_q_step, DType::FP32, {C, K_grid, 1});
            Tensor extents_t(d_spec_extents, DType::I32, {1});
            Tensor lengths_t(d_spec_lengths, DType::I32, {1});
            Tensor anchors_t(d_spec_anchors, DType::I32, {1});
            Tensor licensed_t(d_spec_licensed, DType::I32, {T_grid, 1});
            Tensor counts_t(d_spec_counts, DType::I32, {1});
            Tensor accepted_t(d_spec_accepted, DType::I32, {1});
            const ops::SpeculativeAcceptExecutionEnvelope accept_env{
                .all_rows_greedy_without_penalties = false,
                .block_verification                = options.fast_paths.block_verification,
                .update_token_counts               = false};
            if (use_compact) {
                ops::speculative_accept_compact_drafts(
                    compact_out.ids.view({kCompactCap, T_grid, 1}),
                    compact_out.logits.view({kCompactCap, T_grid, 1}),
                    compact_out.counts.view({T_grid, 1}), drafts_kb, extents_t, lengths_t,
                    anchors_t, licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), stream,
                    accept_env, cand_kb, q_kb);
            } else {
                Tensor target_dummy(d_target_dummy, DType::I32, {T_grid, 1});
                if (needs_greedy_target_argmax(cfg)) {
                    Tensor target_flat(d_target_dummy, DType::I32, {T_grid});
                    ops::argmax(lg_t, target_flat, vocab, stream);
                }
                ops::speculative_accept_sparse_drafts(
                    target_dummy, lg_t.view({vocab, T_grid, 1}), drafts_kb, cand_kb, q_kb,
                    extents_t, lengths_t, anchors_t, licensed_t, counts_t, accepted_t, vocab,
                    reinterpret_cast<const ops::SamplingConfig*>(d_batch_configs), accept_env,
                    *arena, stream);
            }
            mtp_io_host->h_counts[0] = 1;
            check_cuda(cudaMemcpyAsync(mtp_io_host->h_licensed, d_spec_licensed,
                                       static_cast<std::size_t>(T_grid) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram licensed D2H");
            check_cuda(cudaMemcpyAsync(&mtp_io_host->h_counts[0], d_spec_counts, sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "the ngram count D2H");
            sync_stream("the ngram sampled accept sync");
            for (std::int32_t j = 0; j < T_grid; ++j) { h_licensed[j] = mtp_io_host->h_licensed[j]; }
            accepted = static_cast<std::uint32_t>(
                std::clamp<std::int32_t>(mtp_io_host->h_counts[0], 1, dry_extent + 1));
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
            std::array<TokenId, 64> h_ref_ids{};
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
        if (dflash2_draft_tokens > 0U) {
            const std::int32_t acc_i32 = static_cast<std::int32_t>(accepted);
            materialize_dflash2_batch(1, T_grid, &start_pos, &acc_i32, &idx);
        }

        const std::uint32_t eff_k           = static_cast<std::uint32_t>(dry_extent);
        const std::uint32_t accepted_drafts = accepted - 1U;
        lane.ngram_adaptive.observe(eff_k, accepted_drafts, neural_drafts, ngram_draft_tokens);
        lane.ngram_rounds += 1;
        lane.ngram_drafted += eff_k;
        lane.ngram_accepted += accepted_drafts;
        lane.speculative_rounds += 1;
        lane.speculative_drafted += eff_k;
        lane.speculative_accepted += accepted_drafts;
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
            options.fast_paths.screened_lm_head && has_target_screen_head();

        const bool speculative_enabled =
            (dflash2_draft_tokens > 0U || mtp_draft_tokens > 0U || ngram_draft_tokens > 0U);
        for (std::int32_t b = 0; b < B; ++b) {
            Lane& lane              = lane_for(sequences[b]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[b]));
            lane_ids[b]             = idx;
            st_ptrs[b]              = &state_for(idx);
            start_pos[b]            = lane.pos;
            h_ids[b]                = lane.last;
            if (speculative_enabled) { lane.speculative_fallbacks += 1U; }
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
                start_pos[b] >= 1 && st_ptrs[b]->mtp_position < start_pos[b]) {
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
                                         nullptr, argmax_t.data, st_ptrs, null_reps,
                                         dflash_features)
                    : nullptr;
            execution::batch_trunk_forward(params, config, B, 1, ids_t, hid_t, nullptr, &argmax_t,
                                           *arena, execution, st_ptrs.data(), nullptr, false,
                                           0xFFU, &moe_side, bg, options.fast_paths,
                                           dflash_sink_ptr(), nullptr, nullptr, nullptr, 0ULL,
                                           expert_cache.get());
            if (dflash2_draft_tokens > 0U) {
                std::array<std::int32_t, kMaximumConcurrency> ones{};
                ones.fill(1);
                materialize_dflash2_batch(B, 1, start_pos.data(), ones.data(), lane_ids.data());
            }
            TokenId* h_out = mtp_io_host->h_init;
            check_cuda(cudaMemcpyAsync(h_out, d_batch_argmax,
                                       static_cast<std::size_t>(B) * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, stream),
                       "the plain batch argmax D2H");
            sync_stream("the plain batch argmax sync");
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
            bool any_constrained_plain = false;
            bool any_banned_plain      = false;
            bool any_penalties_plain   = false;
            bool any_dry_plain         = false;
            for (std::int32_t b = 0; b < B; ++b) {
                const std::size_t mrow = mask_offset + static_cast<std::size_t>(b);
                if (masks != nullptr && masks->constrained(mrow)) { any_constrained_plain = true; }
                if (masks != nullptr && masks->reasoning_ban(mrow).active()) { any_banned_plain = true; }
                const auto& ro = *lanes[lane_ids[b]].options;
                if (ro.sampling.presence_penalty != 0.0F || ro.sampling.frequency_penalty != 0.0F) {
                    any_penalties_plain = true;
                }
                if (runtime::dry_active(ro.sampling)) { any_dry_plain = true; }
            }
            bool any_last_tight_plain = false;
            for (std::int32_t b = 0; b < B; ++b) {
                const std::size_t mrow = mask_offset + static_cast<std::size_t>(b);
                if (masks != nullptr && masks->constrained(mrow) &&
                    lanes[lane_ids[b]].last_mask_tight) {
                    any_last_tight_plain = true;
                }
            }
            std::array<ops::SamplingMask, kMaximumConcurrency> prefilled_masks{};
            std::array<bool, kMaximumConcurrency> prefilled_dead{};
            const bool can_try_compact =
                options.fast_paths.screened_lm_head && has_target_screen_head() &&
                (!(any_constrained_plain || any_banned_plain || any_dry_plain) ||
                 !any_penalties_plain);
            const bool use_compact_plain =
                can_try_compact && (!any_constrained_plain || !any_last_tight_plain);
            if (use_compact_plain) {
                constexpr std::int32_t kCompactCap = 64;
                execution::CompactHeadOutput compact_out{
                    .ids    = Tensor(d_compact_ids, DType::I32, {kCompactCap, B}),
                    .logits = Tensor(d_compact_logits, DType::FP32, {kCompactCap, B}),
                    .counts = Tensor(d_compact_counts, DType::I32, {B}),
                };
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, 1, false, false, 0xFFULL, ids_t.data, hid_t.data,
                                             nullptr, nullptr, st_ptrs, null_reps, dflash_features,
                                             compact_out.ids.data, compact_out.logits.data,
                                             compact_out.counts.data)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, 1, ids_t, hid_t, nullptr,
                                               nullptr, *arena, execution, st_ptrs.data(), nullptr,
                                               false, 0xFFULL, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), &compact_out, nullptr, nullptr,
                                               0ULL, expert_cache.get());
                if (dflash2_draft_tokens > 0U) {
                    std::array<std::int32_t, kMaximumConcurrency> ones{};
                    ones.fill(1);
                    materialize_dflash2_batch(B, 1, start_pos.data(), ones.data(), lane_ids.data());
                }
                // Overlap CPU grammar mask fill and DRY penalty discovery with the 40-layer GPU forward.
                bool all_masks_nearly_open = true;
                if (any_constrained_plain) {
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::size_t mrow  = mask_offset + static_cast<std::size_t>(b);
                        const std::uint32_t idx = lane_ids[b];
                        prefilled_masks[b]      = fill_row_mask(masks, mrow, idx, prefilled_dead[b]);
                        if (masks->constrained(mrow)) {
                            const bool row_open =
                                !prefilled_dead[b] &&
                                mask_nearly_open(h_masks + static_cast<std::size_t>(idx) * mask_words,
                                                 mask_words, vocab, 8U);
                            lanes[idx].last_mask_tight = !row_open;
                            if (!row_open) { all_masks_nearly_open = false; }
                        } else {
                            lanes[idx].last_mask_tight = false;
                        }
                    }
                }
                std::array<DrySpec, kMaximumConcurrency> plain_dry{};
                bool any_dry_nonempty_plain = false;
                if (any_dry_plain) {
                    for (std::int32_t b = 0; b < B; ++b) {
                        plain_dry[b]           = lane_dry_list(lane_ids[b]);
                        any_dry_nonempty_plain = any_dry_nonempty_plain || plain_dry[b].nonempty;
                    }
                }
                const bool guard_compact_plain =
                    any_constrained_plain || any_banned_plain || any_dry_nonempty_plain;
                TokenId* h_out = mtp_io_host->h_init;
                std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures{};
                row_failures.fill(runtime::PendingRowFailure::None);
                bool run_full_fallback = any_constrained_plain && !all_masks_nearly_open;
                if (!run_full_fallback) {
                    check_cuda(cudaMemsetAsync(d_compact_nonfinite, 0,
                                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                               stream),
                               "the plain compact nonfinite clear");
                    if (guard_compact_plain) {
                        check_cuda(cudaMemsetAsync(d_compact_masked_top, 0,
                                                   static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                                   stream),
                                   "the plain compact masked-top clear");
                    }
                    ops::SamplingConfig* batch_cfgs = mtp_io_host->batch_cfgs;
                    std::int32_t* h_pos             = mtp_io_host->h_pos;
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::uint32_t idx = lane_ids[b];
                        Lane& lane              = lanes[idx];
                        const auto& ro          = *lane.options;
                        ops::SamplingConfig cfg{};
                        cfg.temperature        = ro.sampling.temperature;
                        cfg.top_k              = ro.sampling.top_k;
                        cfg.top_p              = ro.sampling.top_p;
                        cfg.min_p              = ro.sampling.min_p;
                        cfg.presence_penalty   = ro.sampling.presence_penalty;
                        cfg.frequency_penalty  = ro.sampling.frequency_penalty;
                        cfg.seed               = ro.sampling.seed;
                        // Guarded compact path runs only with zero presence/frequency penalties so
                        // fallback never mutates counts.
                        cfg.token_counts       = guard_compact_plain
                                                     ? nullptr
                                                     : (counts + static_cast<std::size_t>(idx) * vocab);
                        cfg.dry                = plain_dry[b].ptr;
                        cfg.dry_multi_column   = plain_dry[b].multi_column;
                        cfg.nonfinite          = d_compact_nonfinite + b;
                        cfg.compact_masked_top =
                            guard_compact_plain ? (d_compact_masked_top + b) : nullptr;
                        if (masks != nullptr) {
                            const std::size_t mrow          = mask_offset + static_cast<std::size_t>(b);
                            const runtime::ReasoningBan ban = masks->reasoning_ban(mrow);
                            cfg.reasoning_close             = ban.close;
                            cfg.reasoning_ends[0]           = ban.ends[0];
                            cfg.reasoning_ends[1]           = ban.ends[1];
                            cfg.reasoning_withheld          = ban.withheld;
                            if (any_constrained_plain && masks->constrained(mrow)) {
                                cfg.mask = prefilled_masks[b];
                            }
                        }
                        h_configs[idx] = cfg;
                        batch_cfgs[b]  = cfg;
                        h_pos[b]       = st_ptrs[b]->position;
                    }
                    check_cuda(cudaMemcpyAsync(d_configs, batch_cfgs,
                                               static_cast<std::size_t>(B) * sizeof(ops::SamplingConfig),
                                               cudaMemcpyHostToDevice, stream),
                               "the plain compact sampling configs upload");
                    check_cuda(cudaMemcpyAsync(positions, h_pos,
                                               static_cast<std::size_t>(B) * 4U,
                                               cudaMemcpyHostToDevice, stream),
                               "the plain compact sampling positions upload");
                    Tensor out_t(sampled, DType::I32, {B});
                    Tensor pos_t(positions, DType::I32, {B});
                    ops::sample_compact(compact_out.ids, compact_out.logits, compact_out.counts, out_t,
                                        vocab,
                                        reinterpret_cast<const ops::SamplingConfig*>(d_configs),
                                        pos_t, ops::kSamplePurposeDecode, stream);
                    check_cuda(cudaMemcpyAsync(h_out, sampled,
                                               static_cast<std::size_t>(B) * sizeof(TokenId),
                                               cudaMemcpyDeviceToHost, stream),
                               "the plain compact sampled D2H");
                    for (std::int32_t b = 0; b < B; ++b) {
                        mtp_io_host->compact_nonfinite[b]  = 0;
                        mtp_io_host->compact_masked_top[b] = 0;
                    }
                    check_cuda(cudaMemcpyAsync(mtp_io_host->compact_nonfinite, d_compact_nonfinite,
                                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                               cudaMemcpyDeviceToHost, stream),
                               "the plain compact nonfinite D2H");
                    if (guard_compact_plain) {
                        check_cuda(cudaMemcpyAsync(mtp_io_host->compact_masked_top,
                                                   d_compact_masked_top,
                                                   static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                                   cudaMemcpyDeviceToHost, stream),
                                   "the plain compact masked-top D2H");
                    }
                    sync_stream("the plain compact sampled sync");
                    if (guard_compact_plain) {
                        for (std::int32_t b = 0; b < B; ++b) {
                            if (mtp_io_host->compact_masked_top[b] != 0 &&
                                mtp_io_host->compact_nonfinite[b] == 0) {
                                run_full_fallback = true;
                                break;
                            }
                        }
                    }
                }
                if (run_full_fallback) {
                    Tensor batch_logits(logits, logit_dtype(), {vocab, B});
                    ops::linear(hid_t, params.output_head.weight, batch_logits,
                                params.output_head.policy, *arena, stream);
                    for (std::int32_t b = 0; b < B; ++b) {
                        const std::uint32_t idx = lane_ids[b];
                        lanes[idx].pos          = st_ptrs[b]->position;
                        Tensor lg_col(logits + static_cast<std::size_t>(b) * vocab * head_bytes,
                                      logit_dtype(), {vocab, 1});
                        const std::size_t mrow = mask_offset + static_cast<std::size_t>(b);
                        row_failures[b] =
                            sample_lane_from(idx, lg_col, masks, mrow,
                                             any_constrained_plain ? &prefilled_masks[b] : nullptr,
                                             prefilled_dead[b]);
                        h_out[b] = lanes[idx].pending;
                    }
                } else {
                    for (std::int32_t b = 0; b < B; ++b) {
                        if (mtp_io_host->compact_nonfinite[b] != 0) {
                            row_failures[b] = runtime::PendingRowFailure::NonFiniteLogits;
                        } else if (prefilled_dead[b]) {
                            row_failures[b] = runtime::PendingRowFailure::ConstraintDeadEnd;
                        }
                    }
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
                    lane.pos                       = st_ptrs[b]->position;
                    lane.round_start               = start_pos[b];
                    lane.round_count               = 1;
                    lane.pending                   = h_out[b];
                    batch_tokens[out_offset + b]   = h_out[b];
                    batch_counts[out_offset + b]   = 1;
                    batch_rows[out_offset + b]     = sequences[b];
                    batch_failures[out_offset + b] = row_failures[b];
                }
            } else {
                Tensor batch_logits(logits, logit_dtype(), {vocab, B});
                execution::BatchDecodeGraph* bg =
                    options.use_cuda_graph
                        ? select_batch_graph(B, 1, false, false, 0xFFULL, ids_t.data, hid_t.data,
                                             batch_logits.data, nullptr, st_ptrs, null_reps,
                                             dflash_features)
                        : nullptr;
                execution::batch_trunk_forward(params, config, B, 1, ids_t, hid_t, &batch_logits,
                                               nullptr, *arena, execution, st_ptrs.data(), nullptr,
                                               false, 0xFFULL, &moe_side, bg, options.fast_paths,
                                               dflash_sink_ptr(), nullptr, nullptr, nullptr, 0ULL,
                                               expert_cache.get());
                if (dflash2_draft_tokens > 0U) {
                    std::array<std::int32_t, kMaximumConcurrency> ones{};
                    ones.fill(1);
                    materialize_dflash2_batch(B, 1, start_pos.data(), ones.data(), lane_ids.data());
                }
                // Overlap CPU grammar mask generation with the GPU batched decode forward and
                // update `last_mask_tight` so returning to open prose re-enables compact head.
                for (std::int32_t b = 0; b < B; ++b) {
                    const std::size_t mrow  = mask_offset + static_cast<std::size_t>(b);
                    const std::uint32_t idx = lane_ids[b];
                    prefilled_masks[b]      = fill_row_mask(masks, mrow, idx, prefilled_dead[b]);
                    if (masks != nullptr && masks->constrained(mrow)) {
                        const bool row_open =
                            !prefilled_dead[b] &&
                            mask_nearly_open(h_masks + static_cast<std::size_t>(idx) * mask_words,
                                             mask_words, vocab, 8U);
                        lanes[idx].last_mask_tight = !row_open;
                    } else {
                        lanes[idx].last_mask_tight = false;
                    }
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
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences,
                        runtime::TokenMaskProvider* masks = nullptr,
                        runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
        TimingScope tscope(*this, &timing);
        const std::size_t rows = std::min(sequences.size(), kMaximumConcurrency);
        const auto decode_start = std::chrono::steady_clock::now();
        batch_row_count = rows;
        batch_stride = 1;
        batch_failures.fill(runtime::PendingRowFailure::None);
        const auto active_seq = sequences.first(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            Lane& lane              = lane_for(active_seq[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(active_seq[i]));
            const std::int32_t cur  = std::max<std::int32_t>(0, std::max(lane.pos, states[idx].position));
            // Derive demand strictly from live position (never ratchet off mapped_tokens).
            if (!ensure_lane_kv(idx, kv_target_for_span(static_cast<std::uint32_t>(cur)))) {
                throw std::runtime_error("nemochonk decode: VMM KV pool exhausted");
            }
        }
        const bool ran_ngram = run_ngram_round(active_seq, masks);
        if (!ran_ngram) {
            // Only advance adaptive decay when n-gram verification was actually eligible
            // (single active lane); concurrent multi-lane rounds must not perturb per-lane state.
            if (rows == 1U) {
                lane_for(active_seq[0]).ngram_adaptive.on_non_ngram_round(ngram_draft_tokens);
            }
            if (!run_dflash2_batch(active_seq, masks) && !run_mtp_batch(active_seq, masks)) {
                if (rows > 1 && !options.fast_paths.batched_decode) {
                    for (std::size_t i = 0; i < rows; ++i) {
                        run_plain_decode_batch(active_seq.subspan(i, 1), i, masks, i);
                    }
                } else {
                    run_plain_decode_batch(active_seq, 0, masks, 0);
                }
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
                                    batch_stride, timing.finish(),
                                    std::span<const runtime::PendingRowFailure>(batch_failures.data(), rows));
        return batch;
    }

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences,
                                           std::span<const TokenId> row_major, std::uint32_t row_stride,
                                           runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
        TimingScope tscope(*this, &timing);
        if (row_stride == 0U) { return timing.finish(); }
        for (std::size_t i = 0; i < sequences.size() && i < kMaximumConcurrency; ++i) {
            Lane& lane              = lane_for(sequences[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[i]));
            const std::span<const TokenId> forced = row_major.subspan(i * row_stride, row_stride);
            // The model reads the pending input token (`lane.last`) followed by every forced token
            // except the last (`forced[0 .. row_stride - 2]`); `forced.back()` becomes the next
            // decode round's pending input token.
            std::vector<TokenId> feed(row_stride);
            feed[0] = lane.last;
            for (std::uint32_t j = 1U; j < row_stride; ++j) { feed[j] = forced[j - 1U]; }
            auto& st               = state_for(idx);
            if (st.position < 0 ||
                static_cast<std::int64_t>(st.position) + static_cast<std::int64_t>(row_stride) >
                    static_cast<std::int64_t>(st.capacity)) {
                throw std::invalid_argument(
                    "nemochonk append_forced: forced span exceeds state capacity");
            }
            if (!ensure_lane_kv(idx, kv_target_for_span(static_cast<std::uint32_t>(st.position) +
                                                        row_stride))) {
                throw std::runtime_error("nemochonk append_forced: VMM KV pool exhausted");
            }
            std::int32_t max_chunk = static_cast<std::int32_t>(options.prefill_chunk);
            if (dflash2_draft_tokens > 0U) {
                max_chunk = std::min<std::int32_t>(
                    {max_chunk, static_cast<std::int32_t>(dflash_feat_cols),
                     static_cast<std::int32_t>(dflash_ctx_pos_cap),
                     execution::DFlash2::kMaxContextChunk});
            }
            if (max_chunk <= 0) { max_chunk = 1; }
            for (std::uint32_t off = 0U; off < row_stride; off += static_cast<std::uint32_t>(max_chunk)) {
                const std::int32_t p0  = st.position;
                const std::int32_t cnt = static_cast<std::int32_t>(
                    std::min<std::uint32_t>(static_cast<std::uint32_t>(max_chunk), row_stride - off));
                if (!ensure_lane_kv(idx, kv_target_for_span(static_cast<std::uint32_t>(p0 + cnt)))) {
                    throw std::runtime_error("nemochonk append_forced: VMM KV pool exhausted");
                }
                auto scope   = arena->scope();
                Tensor ids_t = arena->alloc(DType::I32, {cnt});
                Tensor hid_t = arena->alloc(DType::BF16, {H, cnt});
                upload_prefill_ids(ids_t.data, feed.data() + off, static_cast<std::uint32_t>(cnt),
                                   "the forced feed ids copy");
                execution::prefill_forward(params, config, ids_t, hid_t, nullptr, *arena, execution,
                                           &st, &moe_side, options.fast_paths, nullptr,
                                           dflash_sink_ptr(), expert_cache.get());
                if (dflash2_draft_tokens > 0U) {
                    materialize_dflash2_single(idx, p0, cnt);
                }
                if (mtp_draft_tokens > 0U && params.mtp.has_value() && last_hiddens != nullptr &&
                    p0 >= 1) {
                    Tensor mtp_h = arena->alloc(DType::BF16, {H, cnt});
                    check_cuda(cudaMemcpyAsync(mtp_h.data,
                                               last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the forced MTP prev_h copy");
                    if (cnt >= 2) {
                        check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(mtp_h.data) +
                                                       static_cast<std::size_t>(H) * 2,
                                                   hid_t.data,
                                                   static_cast<std::size_t>(cnt - 1) * H * 2,
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "the forced MTP hid copy");
                    }
                    execution::mtp_append_history(params, config, ids_t, mtp_h, *arena, execution,
                                                  st, p0 - 1, options.fast_paths);
                    st.mtp_position = p0 + cnt - 1;
                }
                if (last_hiddens != nullptr) {
                    check_cuda(cudaMemcpyAsync(last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                               static_cast<const std::uint8_t*>(hid_t.data) +
                                                   static_cast<std::size_t>(cnt - 1) * H * 2,
                                               static_cast<std::size_t>(H) * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "the forced last_hidden copy");
                }
            }
            for (const TokenId tok : forced) {
                increment_counts(idx, tok);
                lane.history_tokens.push_back(tok);
                on_committed_token_for_ngram(lane, tok);
            }
            lane.pos        = st.position;
            lane.generated += row_stride;
            lane.last       = forced.back();
        }
        return timing.finish();
    }

    CommitResult commit(std::span<const runtime::CommitDecision> decisions,
                        runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
        TimingScope tscope(*this, &timing);
        CommitResult result;
        result.row_count = batch_row_count;
        for (std::size_t i = 0; i < batch_row_count; ++i) {
            CommitRowResult& row = result.rows[i];
            const runtime::CommitDecision& d = decisions[i];
            Lane& lane = lane_for(batch_rows[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(batch_rows[i]));
            if (d.cancelled) {
                row.disposition = runtime::CommitDisposition::CancelledReleased;
                free_lane_vision(lane);
                release_lane_ngram(lane);
                release_lane_kv(idx);
                lane.bound = false;
                continue;
            }
            if (d.failed) {
                row.disposition = runtime::CommitDisposition::FailedReleased;
                free_lane_vision(lane);
                release_lane_ngram(lane);
                release_lane_kv(idx);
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
                    on_committed_token_for_ngram(lane, tok);
                }
                lane.generated += take;
                lane.last = batch_tokens[i * batch_stride + take - 1];
                lane.pos = lane.round_start + static_cast<std::int32_t>(take);
            }
            const std::int32_t st_pos = states[idx].position;
            if (d.terminal && lane.options && lane.options->allow_prefix_reuse &&
                last_hiddens != nullptr && st_pos > 0 && lane.pos == st_pos &&
                static_cast<std::size_t>(st_pos) <= lane.history_tokens.size() &&
                static_cast<std::uint32_t>(st_pos) <= max_cached_tokens) {
                std::vector<TokenId> snap_toks(lane.history_tokens.begin(),
                                               lane.history_tokens.begin() + st_pos);
                save_prefix_snapshot(idx, snap_toks,
                                     last_hiddens + static_cast<std::size_t>(idx) * H * 2,
                                     true);
            }
            row.timings.prefill_seconds = static_cast<double>(lane.prefill_ns) * 1e-9;
            row.timings.decode_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            row.timings.decode_share_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            if ((dflash2_draft_tokens > 0 || mtp_draft_tokens > 0 || ngram_draft_tokens > 0) &&
                (lane.speculative_rounds > 0 || lane.speculative_fallbacks > 0)) {
                row.speculative.backend =
                    dflash2_draft_tokens > 0
                        ? SpeculativeBackend::DFlash2
                        : (mtp_draft_tokens > 0 ? SpeculativeBackend::Mtp
                                                : SpeculativeBackend::None);
                row.speculative.enabled = true;
                const std::uint32_t draft_win =
                    dflash2_draft_tokens > 0
                        ? dflash2_draft_tokens
                        : (mtp_draft_tokens > 0 ? mtp_draft_tokens : ngram_draft_tokens);
                row.speculative.draft_window = draft_win;
                row.speculative.rounds = lane.speculative_rounds;
                row.speculative.drafted_tokens = lane.speculative_drafted;
                row.speculative.accepted_tokens = lane.speculative_accepted;
                row.speculative.fallback_steps = lane.speculative_fallbacks;
                row.speculative.tree_rounds = lane.tree_rounds;
                row.speculative.tree_side_rounds = lane.tree_side_rounds;
                row.speculative.tree_side_accepted_tokens = lane.tree_side_accepted_tokens;
                row.speculative.ngram_rounds = lane.ngram_rounds;
                row.speculative.ngram_drafted_tokens = lane.ngram_drafted;
                row.speculative.ngram_accepted_tokens = lane.ngram_accepted;
                if (dflash2_draft_tokens > 0 || mtp_draft_tokens > 0) {
                    const std::size_t n_pos = std::min<std::size_t>(
                        draft_win, lane.speculative_accepted_at.size());
                    row.speculative.accepted_per_position.assign(
                        lane.speculative_accepted_at.begin(),
                        lane.speculative_accepted_at.begin() + n_pos);
                    row.speculative.rounds_by_draft_length.assign(
                        lane.speculative_full_rounds_by_length.begin(),
                        lane.speculative_full_rounds_by_length.begin() + n_pos);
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
        result.timing   = timing.finish();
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
            if ((dflash2_draft_tokens > 0 || mtp_draft_tokens > 0 || ngram_draft_tokens > 0) &&
                (lane.speculative_rounds > 0 || lane.speculative_fallbacks > 0)) {
                out.speculative.backend =
                    dflash2_draft_tokens > 0
                        ? SpeculativeBackend::DFlash2
                        : (mtp_draft_tokens > 0 ? SpeculativeBackend::Mtp
                                                : SpeculativeBackend::None);
                out.speculative.enabled = true;
                const std::uint32_t draft_win =
                    dflash2_draft_tokens > 0
                        ? dflash2_draft_tokens
                        : (mtp_draft_tokens > 0 ? mtp_draft_tokens : ngram_draft_tokens);
                out.speculative.draft_window = draft_win;
                out.speculative.rounds = lane.speculative_rounds;
                out.speculative.drafted_tokens = lane.speculative_drafted;
                out.speculative.accepted_tokens = lane.speculative_accepted;
                out.speculative.fallback_steps = lane.speculative_fallbacks;
                out.speculative.tree_rounds = lane.tree_rounds;
                out.speculative.tree_side_rounds = lane.tree_side_rounds;
                out.speculative.tree_side_accepted_tokens = lane.tree_side_accepted_tokens;
                out.speculative.ngram_rounds = lane.ngram_rounds;
                out.speculative.ngram_drafted_tokens = lane.ngram_drafted;
                out.speculative.ngram_accepted_tokens = lane.ngram_accepted;
                if (dflash2_draft_tokens > 0 || mtp_draft_tokens > 0) {
                    const std::size_t n_pos = std::min<std::size_t>(
                        draft_win, lane.speculative_accepted_at.size());
                    out.speculative.accepted_per_position.assign(
                        lane.speculative_accepted_at.begin(),
                        lane.speculative_accepted_at.begin() + n_pos);
                    out.speculative.rounds_by_draft_length.assign(
                        lane.speculative_full_rounds_by_length.begin(),
                        lane.speculative_full_rounds_by_length.begin() + n_pos);
                }
            }
            free_lane_vision(lane);
            release_lane_ngram(lane);
            release_lane_kv(lane_index_of(lane));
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
            release_lane_ngram(lane);
            release_lane_kv(lane_index_of(lane));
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
            release_lane_ngram(lane);
            lane.bound = false;
            lane.decode_ready = false;
            lane.replaying = false;
        }
        if (vmm_kv_pool && vmm_kv_pool->mapped_chunks() > 0U) {
            sync_stream_noexcept();
            vmm_kv_pool->release_all_synced();
        }
        binding = false;
        pausing = false;
        batch_row_count = 0;
    }
    bool recover() noexcept { return false; }

    MemoryUsage memory_usage() const noexcept {
        MemoryUsage out;
        out.device.state = plan.state + plan.kv_pool;
        out.device.workspace = plan.workspace + plan.io;
        out.device.reserved = reserved_bytes;
        return out;
    }
    void set_reserved_bytes(std::uint64_t bytes) noexcept { reserved_bytes = bytes; }
    MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.max_context = max_context;
        out.kv_capacity = vmm_kv_pool ? vmm_kv_pool->pool_tokens() : plan.kv_tokens;
        out.kv_cache    = options.fast_paths.fp8_kv_cache ? KvCacheStorage::Fp8E4M3Row256
                                                          : KvCacheStorage::BFloat16;
        out.sequence.capacity_bytes = plan.state + plan.kv_pool;
        out.sequence.used_bytes =
            plan.state + (vmm_kv_pool ? static_cast<std::uint64_t>(vmm_kv_pool->mapped_chunks()) *
                                            vmm_kv_pool->chunk_bytes()
                                      : 0ULL);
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
        out.nodes                   = res_blks;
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
        if (vmm_kv_pool) {
            out.occupied.main_kv_pages = vmm_kv_pool->mapped_chunks();
            out.capacity.main_kv_pages = vmm_kv_pool->total_chunks();
        }
        return out;
    }
    bool reclaim(runtime::ContextResourceUsage shortage) {
        // Prefix snapshots occupy separate cudaMalloc buffers, not VMM KV pool chunks.
        // Returning false on a VMM chunk shortage lets EngineCore pause a younger lane directly
        // instead of draining useful cached prefixes.
        if (shortage.main_kv_pages > 0U) { return false; }
        std::size_t oldest_idx    = prefix_cache.size();
        std::uint64_t oldest_tick = UINT64_MAX;
        for (std::size_t i = 0; i < prefix_cache.size(); ++i) {
            if (!prefix_cache[i].tokens.empty() && prefix_cache[i].lru_tick < oldest_tick) {
                oldest_tick = prefix_cache[i].lru_tick;
                oldest_idx  = i;
            }
        }
        if (oldest_idx >= prefix_cache.size()) return false;
        evict_snapshot_index(oldest_idx, /*free_buffers=*/true);
        return true;
    }
    void hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) {}
    std::size_t estimate_snapshot_bytes(std::uint32_t len) const noexcept {
        return kv_range_bytes(0U, len) + gdp_snapshot_bytes() +
               dflash_sliding_snapshot_bytes(len) + static_cast<std::size_t>(H) * 2U;
    }

    std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept {
        const std::uint32_t ln = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
            lanes[ln].epoch != ContractAccess::epoch(sequence)) {
            return 0;
        }
        const Lane& lane = lanes[ln];
        const std::uint32_t frontier =
            lane.replaying      ? lane.replay_target
            : lane.decode_ready ? static_cast<std::uint32_t>(std::max<std::int32_t>(0, lane.pos))
                                : lane.prefill_cursor;
        if (frontier == 0U) { return 0U; }
        if (!options.context_cache_enabled || !lane.options || !lane.options->allow_prefix_reuse) {
            return frontier;
        }
        std::uint32_t best = 0;
        for (const auto& s : prefix_cache) {
            const std::uint32_t slen = static_cast<std::uint32_t>(s.tokens.size());
            if (slen == 0U || slen <= best || slen > frontier || slen > lane.history_tokens.size()) {
                continue;
            }
            if (!options.fast_paths.free_cache_resume && (slen % kPrefixBlockToks) != 0U &&
                !s.is_endpoint) {
                continue;
            }
            if (tags_cut_mid_image(lane.image_tags, slen)) { continue; }
            if (std::equal(s.tokens.begin(), s.tokens.end(), lane.history_tokens.begin()) &&
                tags_match_prefix(s.image_tags, lane.image_tags, slen)) {
                best = slen;
            }
        }
        if (best >= frontier) { return 0U; }
        if (options.fast_paths.preemption && prefix_cache_budget_bytes_ > 0U &&
            frontier <= max_cached_tokens && frontier <= lane.history_tokens.size() &&
            (options.fast_paths.free_cache_resume || (frontier % kPrefixBlockToks) == 0U) &&
            pause_snapshot_hidden_ptr(ln) != nullptr &&
            !tags_cut_mid_image(lane.image_tags, frontier) &&
            estimate_snapshot_bytes(frontier) <= prefix_cache_budget_bytes_) {
            return 0U;
        }
        return frontier - best;
    }
    bool start_pause(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
        TimingScope tscope(*this, &timing);
        if (!options.fast_paths.preemption || has_context_transaction()) {
            (void)timing.finish();
            return false;
        }
        const std::uint32_t ln = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
            lanes[ln].epoch != ContractAccess::epoch(sequence) || lanes[ln].transaction != 0) {
            (void)timing.finish();
            return false;
        }
        pausing      = true;
        pausing_lane = ln;
        (void)timing.finish();
        return true;
    }
    ReplayProgress advance_replay(SequenceHandle sequence,
                                  runtime::ExecutionTiming* failed_timing = nullptr) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
        TimingScope tscope(*this, &timing);
        ReplayProgress progress;
        Lane& lane = lane_for(sequence);
        if (!lane.replaying || lane.replay_cursor >= lane.replay_target) {
            lane.replaying = false;
            progress.complete = true;
            progress.timing   = timing.finish();
            return progress;
        }
        const std::uint32_t idx       = lane_index_of(lane);
        const std::uint32_t begin     = lane.replay_cursor;
        const std::uint32_t remaining = lane.replay_target - begin;
        const std::uint32_t step_chunk =
            (options.fast_paths.idle_wide_prefill && other_lane_decoding(idx) &&
             remaining > prefill_chunk)
                ? std::min<std::uint32_t>(prefill_chunk, 8192U)
                : prefill_chunk;
        const std::uint32_t count = std::min(step_chunk, remaining);
        const bool is_final       = (begin + count >= lane.replay_target);
        if (!ensure_lane_kv(idx, kv_target_for_span(begin + count))) {
            throw std::runtime_error("nemochonk replay: VMM KV pool exhausted");
        }
        encode_chunk_vision_images(lane, begin, count);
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
            upload_prefill_ids(ids_part.data, lane.history_tokens.data() + begin, count,
                               "the replay ids chunk copy");
            const auto vision_ov = build_chunk_vision_overlay(lane, begin, count, *arena);
            if (options.lossless) {
                execution::lossless_trunk_forward(params, ids_part, &st, hidden_part, *arena,
                                                  stream, options.design_reference, nullptr, -1,
                                                  expert_cache.get());
            } else {
                execution::prefill_forward(params, config, ids_part, hidden_part, nullptr, *arena,
                                           execution, &st, &moe_side, options.fast_paths,
                                           vision_ov ? &(*vision_ov) : nullptr, dflash_sink_ptr(),
                                           expert_cache.get());
            }
            if (dflash2_draft_tokens > 0U) {
                materialize_dflash2_single(idx, static_cast<std::int32_t>(begin),
                                           static_cast<std::int32_t>(count));
            }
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
        progress.timing = timing.finish();
        return progress;
    }
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                             const ScoreOptions& score_opts) {
        auto data = std::move(prompt).take();
        if (data == nullptr) { throw std::invalid_argument("nemochonk causal_score: empty PreparedPrompt"); }
        if (!data->images.empty()) {
            throw std::invalid_argument("nemochonk causal_score: multimodal prompts are not supported");
        }
        const std::uint32_t n = static_cast<std::uint32_t>(data->token_ids.size());
        if (n < 2U) { throw std::invalid_argument("nemochonk causal_score: prompt must have at least 2 tokens"); }
        if (first_target < 1U || first_target >= n) {
            throw std::invalid_argument("nemochonk causal_score: first_target out of range");
        }
        if (n > max_context) {
            throw std::invalid_argument("nemochonk causal_score: prompt exceeds max_context");
        }
        const std::uint32_t top_k = score_opts.top_k;
        const std::uint32_t cand_k = score_opts.candidates_per_position;

        const std::uint32_t m = n - 1U;
        const std::uint32_t scored_begin = first_target - 1U;
        const std::uint32_t scored_count = n - first_target;
        const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;

        auto scope = arena->scope();
        Tensor scored_hidden = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(scored_count)});

        ScoreResult result;
        result.logprobs.resize(scored_count);
        if (top_k > 0U) {
            result.top_ids.resize(static_cast<std::size_t>(scored_count) * top_k);
            result.top_logprobs.resize(static_cast<std::size_t>(scored_count) * top_k);
        }
        if (cand_k > 0U) {
            if (score_opts.candidates.size() != static_cast<std::size_t>(scored_count) * cand_k) {
                throw std::invalid_argument("nemochonk causal_score: candidates size mismatch");
            }
            result.candidate_logprobs.resize(static_cast<std::size_t>(scored_count) * cand_k);
        }

        if (options.lossless) {
            auto tscope = arena->scope();
            Tensor ids_dev = arena->alloc(DType::I32, {static_cast<std::int32_t>(m)});
            CUDA_CHECK(cudaMemcpyAsync(ids_dev.data, data->token_ids.data(),
                                       static_cast<std::size_t>(m) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            Tensor all_hidden = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(m)});
            execution::PromptHiddenStatesSink sink;
            execution::PromptHiddenStatesSink* sink_ptr = score_opts.prompt_hidden_states ? &sink : nullptr;
            execution::lossless_trunk_forward(params, ids_dev, nullptr, all_hidden, *arena, stream,
                                              options.design_reference, sink_ptr,
                                              static_cast<std::int32_t>(scored_begin),
                                              expert_cache.get());
            CUDA_CHECK(cudaMemcpyAsync(
                scored_hidden.data,
                static_cast<const std::uint8_t*>(all_hidden.data) + static_cast<std::size_t>(scored_begin) * col_bytes,
                static_cast<std::size_t>(scored_count) * col_bytes, cudaMemcpyDeviceToDevice, stream));
            if (score_opts.prompt_hidden_states) {
                result.hidden_state_layers = static_cast<std::uint32_t>(sink.layers.size());
                result.hidden_states.reserve(sink.layers.size() * static_cast<std::size_t>(H));
                for (const auto& lv : sink.layers) {
                    result.hidden_states.insert(result.hidden_states.end(), lv.begin(), lv.end());
                }
            }
        } else {
            if (score_opts.prompt_hidden_states) {
                throw std::invalid_argument("nemochonk causal_score: prompt_hidden_states requires --lossless");
            }
            vmm_kv_pool->release_lane(0U, stream);
            if (!vmm_kv_pool->ensure_lane_mapped(0U, m, stream)) {
                throw std::runtime_error("nemochonk causal_score: insufficient KV capacity");
            }
            vmm_kv_pool->attach_sequence_states(states);
            states[0].position = 0;
            states[0].invalidate_indexer_cache();
            for (auto& ls : states[0].layers) {
                if (ls.q_conv.data != nullptr) {
                    CUDA_CHECK(cudaMemsetAsync(ls.q_conv.data, 0, ls.q_conv.bytes(), stream));
                    CUDA_CHECK(cudaMemsetAsync(ls.k_conv.data, 0, ls.k_conv.bytes(), stream));
                    CUDA_CHECK(cudaMemsetAsync(ls.v_conv.data, 0, ls.v_conv.bytes(), stream));
                }
                if (ls.ssm.data != nullptr) {
                    CUDA_CHECK(cudaMemsetAsync(ls.ssm.data, 0, ls.ssm.bytes(), stream));
                }
            }
            for (std::uint32_t off = 0U; off < m; off += prefill_chunk) {
                const std::uint32_t chunk = std::min(prefill_chunk, m - off);
                auto cscope = arena->scope();
                Tensor ids_dev = arena->alloc(DType::I32, {static_cast<std::int32_t>(chunk)});
                CUDA_CHECK(cudaMemcpyAsync(ids_dev.data, data->token_ids.data() + off,
                                           static_cast<std::size_t>(chunk) * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream));
                Tensor chunk_hidden = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(chunk)});
                execution::prefill_forward(params, config, ids_dev, chunk_hidden, nullptr, *arena,
                                           execution, &states[0], nullptr, options.fast_paths,
                                           nullptr, nullptr, expert_cache.get());
                const std::uint32_t ov_begin = std::max(off, scored_begin);
                const std::uint32_t ov_end = std::min(off + chunk, m);
                if (ov_begin < ov_end) {
                    const std::uint32_t cnt = ov_end - ov_begin;
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint8_t*>(scored_hidden.data) +
                            static_cast<std::size_t>(ov_begin - scored_begin) * col_bytes,
                        static_cast<const std::uint8_t*>(chunk_hidden.data) +
                            static_cast<std::size_t>(ov_begin - off) * col_bytes,
                        static_cast<std::size_t>(cnt) * col_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            }
            vmm_kv_pool->release_lane(0U, stream);
        }

        // Tile over scored columns in blocks of 512 to amortize output_head reads on GPU.
        constexpr std::uint32_t kTile = 512U;
        const DType head_dtype = options.bf16_logits
                                     ? DType::BF16
                                     : (options.lossless ? DType::FP32 : (text.head_fp32 ? DType::FP32 : DType::BF16));
        Tensor logits_tile = arena->alloc(head_dtype, {vocab, static_cast<std::int32_t>(kTile)});
        Tensor tgt_dev = arena->alloc(DType::I32, {1, static_cast<std::int32_t>(kTile)});
        Tensor lp_dev = arena->alloc(DType::FP32, {1, static_cast<std::int32_t>(kTile)});
        Tensor top_ids_dev;
        Tensor top_lps_dev;
        if (top_k > 0U) {
            top_ids_dev = arena->alloc(DType::I32, {static_cast<std::int32_t>(top_k), static_cast<std::int32_t>(kTile)});
            top_lps_dev = arena->alloc(DType::FP32, {static_cast<std::int32_t>(top_k), static_cast<std::int32_t>(kTile)});
        }
        Tensor cand_ids_dev;
        Tensor cand_lps_dev;
        if (cand_k > 0U) {
            cand_ids_dev = arena->alloc(DType::I32, {static_cast<std::int32_t>(cand_k), static_cast<std::int32_t>(kTile)});
            cand_lps_dev = arena->alloc(DType::FP32, {static_cast<std::int32_t>(cand_k), static_cast<std::int32_t>(kTile)});
        }

        for (std::uint32_t off = 0U; off < scored_count; off += kTile) {
            const std::uint32_t cnt = std::min(kTile, scored_count - off);
            Tensor h_slice(static_cast<std::uint8_t*>(scored_hidden.data) + static_cast<std::size_t>(off) * col_bytes,
                           DType::BF16, {H, static_cast<std::int32_t>(cnt)});
            Tensor l_slice(logits_tile.data, head_dtype, {vocab, static_cast<std::int32_t>(cnt)});
            if (options.lossless) {
                execution::lossless_lm_head(params, h_slice, l_slice, *arena, stream);
            } else {
                ops::linear(h_slice, params.output_head.weight, l_slice, params.output_head.policy, *arena, stream);
            }
            Tensor t_slice(tgt_dev.data, DType::I32, {1, static_cast<std::int32_t>(cnt)});
            Tensor o_slice(lp_dev.data, DType::FP32, {1, static_cast<std::int32_t>(cnt)});
            CUDA_CHECK(cudaMemcpyAsync(t_slice.data, data->token_ids.data() + first_target + off,
                                       static_cast<std::size_t>(cnt) * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            ops::target_logprobs(l_slice, t_slice, vocab, o_slice, stream);
            CUDA_CHECK(cudaMemcpyAsync(result.logprobs.data() + off, o_slice.data,
                                       static_cast<std::size_t>(cnt) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            if (top_k > 0U) {
                Tensor ti_slice(top_ids_dev.data, DType::I32,
                                {static_cast<std::int32_t>(top_k), static_cast<std::int32_t>(cnt)});
                Tensor tl_slice(top_lps_dev.data, DType::FP32,
                                {static_cast<std::int32_t>(top_k), static_cast<std::int32_t>(cnt)});
                ops::top_logprobs(l_slice, vocab, ti_slice, tl_slice, stream);
                CUDA_CHECK(cudaMemcpyAsync(result.top_ids.data() + static_cast<std::size_t>(off) * top_k,
                                           ti_slice.data,
                                           static_cast<std::size_t>(cnt) * top_k * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(result.top_logprobs.data() + static_cast<std::size_t>(off) * top_k,
                                           tl_slice.data,
                                           static_cast<std::size_t>(cnt) * top_k * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            if (cand_k > 0U) {
                Tensor ci_slice(cand_ids_dev.data, DType::I32,
                                {static_cast<std::int32_t>(cand_k), static_cast<std::int32_t>(cnt)});
                Tensor cl_slice(cand_lps_dev.data, DType::FP32,
                                {static_cast<std::int32_t>(cand_k), static_cast<std::int32_t>(cnt)});
                CUDA_CHECK(cudaMemcpyAsync(ci_slice.data,
                                           score_opts.candidates.data() + static_cast<std::size_t>(off) * cand_k,
                                           static_cast<std::size_t>(cnt) * cand_k * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream));
                ops::target_logprobs(l_slice, ci_slice, vocab, cl_slice, stream);
                CUDA_CHECK(cudaMemcpyAsync(result.candidate_logprobs.data() + static_cast<std::size_t>(off) * cand_k,
                                           cl_slice.data,
                                           static_cast<std::size_t>(cnt) * cand_k * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        return result;
    }

    void set_waker(std::function<void()> w) { waker = std::move(w); }
};

} // namespace detail

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config,
                                       std::size_t vmm_chunk_bytes) {
    const TextConfig& text = config.text;
    ProgramDevicePlan plan;
    const std::uint32_t concurrency =
        std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency, kMaximumConcurrency));
    const DType ssm_dtype = options.fast_paths.fp16_gdn_state
                                ? DType::FP16
                                : (options.fast_paths.bf16_gdn_state ? DType::BF16 : DType::FP32);
    const bool allocate_mtp   = options.mtp_draft_tokens > 0U && config.mtp.has_value();
    const bool use_dflash2_kv = options.dflash2_draft_tokens > 0U && config.dflash2.has_value();
    plan.state = execution::sequence_state_bytes(text, static_cast<std::int32_t>(options.max_context),
                                                 ssm_dtype, options.fast_paths.fp8_kv_cache,
                                                 options.fast_paths.fp8_indexer,
                                                 /*allocate_kv=*/false, allocate_mtp) *
                 concurrency;
    if (options.ngram_draft_tokens > 15U) {
        plan.state += detail::ProgramImpl::gdp_replay_record_bytes(text, 64);
    }
    const std::uint32_t requested_kv_tokens =
        options.kv_capacity_tokens > 0U ? options.kv_capacity_tokens
                                        : (options.max_context * concurrency);
    if (vmm_chunk_bytes == 0U) {
        throw std::invalid_argument("nemochonk plan_device: vmm_chunk_bytes must be positive");
    }
    const VmmKvGeometry kv_geo = plan_nemochonk_vmm_kv(
        text, config.dflash2, options.max_context, requested_kv_tokens, vmm_chunk_bytes,
        options.fast_paths.fp8_kv_cache, options.fast_paths.fp8_indexer, allocate_mtp,
        use_dflash2_kv);
    plan.kv_pool            = kv_geo.pool_bytes;
    plan.kv_tokens          = kv_geo.pool_tokens;
    plan.kv_bytes_per_token = kv_geo.paged_bytes_per_token;
    const std::uint32_t workspace_columns = std::min(
        options.max_context,
        std::max<std::uint32_t>(std::max<std::uint32_t>(1, options.prefill_chunk),
                                options.ngram_draft_tokens > 15U ? 64U : 1U));
    const std::uint32_t batch_spec_max_k = std::min<std::uint32_t>(
        15U, std::max<std::uint32_t>(7U, std::max(options.mtp_draft_tokens,
                                                  options.dflash2_draft_tokens)));
    const std::uint32_t ngram_spec_max_k = std::min<std::uint32_t>(63U, options.ngram_draft_tokens);
    const std::uint64_t spec_batch_bytes =
        ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
            static_cast<std::int32_t>(text.vocab_size),
            ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
            static_cast<std::int32_t>(batch_spec_max_k), 1, static_cast<std::int32_t>(concurrency));
    const std::uint64_t spec_ngram_bytes =
        ngram_spec_max_k > 0U
            ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                  static_cast<std::int32_t>(text.vocab_size),
                  ops::SpeculativeAcceptExecutionEnvelope{.block_verification = true}, 1,
                  static_cast<std::int32_t>(ngram_spec_max_k), 1, 1)
            : 0ULL;
    const std::uint64_t sample_bytes = std::max({
        ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(text.vocab_size), 1,
                                               static_cast<std::int32_t>(concurrency)),
        spec_batch_bytes, spec_ngram_bytes});
    std::uint64_t forward_bytes =
        forward_workspace_bytes(config, workspace_columns, options.max_context);
    if (options.lossless) {
        forward_bytes = std::max(
            forward_bytes,
            execution::lossless_workspace_bytes(config, workspace_columns, options.max_context));
    }
    if (options.causal_scoring) {
        const std::uint64_t score_tile_bytes =
            512ULL * static_cast<std::uint64_t>(text.vocab_size) * 4ULL +
            static_cast<std::uint64_t>(options.max_context) * static_cast<std::uint64_t>(text.hidden_size) * 2ULL +
            (std::uint64_t{16} << 20);
        forward_bytes += score_tile_bytes;
    }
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
    if (options.context_cache_enabled) {
        plan.io += kMaximumConcurrency * static_cast<std::uint64_t>(text.hidden_size) * 2U;
    }
    if (options.context_cache_enabled || allocate_mtp || options.ngram_draft_tokens > 0U ||
        use_dflash2_kv) {
        plan.io += static_cast<std::uint64_t>(concurrency) *
                   static_cast<std::uint64_t>(text.hidden_size) * 2U;
    }
    if (options.dflash2_draft_tokens > 0U && config.dflash2.has_value()) {
        const auto& dc        = *config.dflash2;
        const std::uint32_t k = std::min<std::uint32_t>(
            options.dflash2_draft_tokens, std::min<std::uint32_t>(15U, dc.block_size - 1U));
        plan.state += execution::dflash2_sliding_kv_cache_bytes(
            dc, static_cast<std::int32_t>(concurrency));
        const std::uint64_t ws_b = std::max(
            execution::DFlash2::workspace_bytes(
                text, dc, static_cast<std::int32_t>(concurrency), static_cast<std::int32_t>(k + 1U),
                static_cast<std::int32_t>(workspace_columns), options.max_context, false),
            execution::DFlash2::workspace_bytes(
                text, dc, static_cast<std::int32_t>(concurrency), static_cast<std::int32_t>(k + 1U),
                static_cast<std::int32_t>(workspace_columns), options.max_context, true));
        const std::uint64_t feat_b = dc.feature_width(text.hidden_size) *
                                     dflash2_feature_cols(workspace_columns) * 2U;
        plan.workspace += ws_b + feat_b;
        plan.io += compute_dflash2_io_layout(workspace_columns).total_bytes;
    }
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
PrefillProgress Program::advance_prefill(SequenceHandle sequence,
                                         runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, masks, failed_timing);
}
PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                    runtime::ExecutionTiming* failed_timing,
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
        PrefillProgress step =
            impl_->advance_prefill(sequences[i], row_mask ? &*row_mask : nullptr, failed_timing);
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
                             runtime::ExecutionTiming* failed_timing,
                             runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, masks, failed_timing);
}
runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming* failed_timing) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride, failed_timing);
}
CommitResult Program::commit(PendingBatch&&, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming* failed_timing) {
    return impl_->commit(decisions, failed_timing);
}
DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->release_all(); }
bool Program::recover_after_failure() noexcept { return impl_->recover(); }
void Program::shutdown_cleanup() noexcept { impl_->release_all(); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_waker(std::move(waker)); }
std::optional<ExpertCacheTotals> Program::expert_cache_totals() const noexcept {
    if (impl_->expert_cache != nullptr) { return impl_->expert_cache->totals(); }
    return std::nullopt;
}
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
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing) {
    return impl_->start_pause(sequence, failed_timing);
}
ReplayProgress Program::advance_replay(SequenceHandle sequence,
                                       runtime::ExecutionTiming* failed_timing) {
    return impl_->advance_replay(sequence, failed_timing);
}
ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                  const ScoreOptions& options) {
    return impl_->causal_score(std::move(prompt), first_target, options);
}
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

} // namespace infernix::models::nemochonk
