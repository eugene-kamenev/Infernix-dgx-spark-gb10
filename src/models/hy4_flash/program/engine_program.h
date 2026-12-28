#pragma once

// Hy4.1 Flash behind the common EngineCore: one lane over Program, with the Engine's sampling, grammar masks
// and commit protocol. Prompts start from what Program kept of earlier ones. No pause, so that part of the contract
// answers "none".
//
// With a drafter a round runs the newest token and up to seven drafts of what follows it, and hands the Engine every token
// up to the first draft the target did not draw itself. Each draw has its position's noise, configuration and mask, as
// in a round of one, and a pass of up to 8 rows gives each row the same bits: so the text is the undrafted one. The rows
// stay provisional until the Engine has decided how many tokens it takes.

#include "core/arena.h"
#include "infernix/ops/sampling.h"
#include "infernix/types.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/dfly/drafter.h"
#include "models/hy4_flash/dfly/length.h"
#include "models/hy4_flash/dfly/round.h"
#include "models/hy4_flash/frontend/frontend.h"
#include "models/hy4_flash/program/program.h"
#include "models/hy4_flash/program/scoring.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::hy4_flash {

/// The type the Engine's contract names; asking for an archive fails the start.
class NgramArchive {
public:
    struct Limits {
        std::size_t session_bytes = 0;
        std::size_t total_bytes   = 0;
    };
    struct Request {};
    explicit NgramArchive(Limits) { throw std::logic_error("Hy4.1 Flash has no n-gram archive"); }
    [[nodiscard]] bool publish(std::unique_ptr<Request>&&, const std::vector<TokenId>&, std::uint32_t) { return false; }
    [[nodiscard]] NgramArchiveStats stats(const std::string&) const { return {}; }
    [[nodiscard]] std::size_t bytes() const noexcept { return 0; }
};

/// The prompt type the Engine moves: the frontend's, with the archive hook its core asks for.
class EnginePrompt : public PreparedPrompt {
public:
    EnginePrompt() noexcept = default;
    EnginePrompt(PreparedPrompt&& prompt) noexcept : PreparedPrompt(std::move(prompt)) {} // implicit: the same value
    [[nodiscard]] std::unique_ptr<NgramArchive::Request> bind_ngram(NgramArchive&, const NgramSessionHints&) const {
        return nullptr;
    }
};

struct SequenceHandle {
    std::uint64_t epoch = 0; // 0 names no sequence
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;
};

enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    std::uint32_t tokens   = 0;
};

struct SourceCandidate {
    std::uint32_t reused_tokens       = 0;
    PrefixReusePath reuse_path        = PrefixReusePath::Root;
    std::uint32_t cached_block_tokens = 0;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    std::exception_ptr refusal; // set: this request alone fails, with this
    explicit operator bool() const noexcept { return reserved; }
};

/// Never made: the Program does not pause.
struct ResumeState {
    [[nodiscard]] std::uint32_t frontier() const noexcept { return 0; }
};

struct RequestBasePlan {
    std::vector<TokenId> tokens;
    std::int32_t boundary = 0; ///< tokens of the system block
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary plan;
    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept { return plan; }
};

/// What the target drew after the rows of one pass, up to the first draft it did not draw.
struct DrawnTokens {
    std::array<TokenId, execution::kMaxVerifyRows> tokens{};
    std::int32_t count                 = 0; ///< at least 1 unless failed
    dfly::RoundReading round;               ///< what they say about the drafts
    runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
};

/// The drawn tokens of the bound sequence, waiting for the Engine's decision.
class PendingBatch {
public:
    PendingBatch() noexcept = default;
    PendingBatch(SequenceHandle sequence, const DrawnTokens& drawn, bool provisional, runtime::ExecutionTiming timing) noexcept
        : sequence_(sequence), tokens_(drawn.tokens), count_{std::max(drawn.count, 1)}, failure_(drawn.failure),
          provisional_(provisional), timing_(timing) {}

    [[nodiscard]] std::size_t row_count() const noexcept { return sequence_.epoch != 0 ? 1 : 0; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return count_; }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return execution::kMaxVerifyRows; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t) const noexcept { return failure_; }
    [[nodiscard]] SequenceHandle sequence() const noexcept { return sequence_; }
    /// The rows that drew the tokens are not committed yet; a prompt's are.
    [[nodiscard]] bool provisional() const noexcept { return provisional_; }

private:
    SequenceHandle sequence_;
    std::array<TokenId, execution::kMaxVerifyRows> tokens_{};
    std::array<std::int32_t, 1> count_{1};
    runtime::PendingRowFailure failure_ = runtime::PendingRowFailure::None;
    bool provisional_                   = false;
    runtime::ExecutionTiming timing_;
};

/// How the program drafts. Without weights it does not.
struct Drafting {
    std::unique_ptr<dfly::Companion> weights;
    dfly::RoundCosts costs; ///< of the two files' formats: dfly::round_costs()
    std::int32_t fixed = 0; ///< drafts verified every round; 0: the length policy chooses
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool capacity_released                = false;
    bool snapshot_published               = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};

struct PrefillGroupProgress {
    std::vector<PrefillProgress> lanes;
    std::optional<PendingBatch> pending;
    std::vector<std::uint32_t> completed;
    runtime::ExecutionTiming timing;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;
    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, 1> rows{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
    std::exception_ptr device_error;
};
using AbortResult = FinishResult;

struct ReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

enum class ContextOperationKind : std::uint8_t { Bind, Pause };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
};

struct HybridPrefixCacheStats { // the Engine's names; this Program fills the snapshot and token counts
    std::uint32_t nodes = 0, snapshots = 0, device_resident_blocks = 0, device_evictable_blocks = 0, host_slabs = 0,
                  host_free_slabs = 0, held_snapshots = 0;
    std::uint64_t host_slab_bytes = 0, snapshot_hits = 0, reused_tokens = 0, blocks_inserted = 0, blocks_reattached = 0,
                  blocks_duplicate = 0, taps_created = 0, taps_skipped = 0, endpoints_created = 0, host_image_writes = 0,
                  host_block_writes = 0, host_image_restores = 0, host_block_restores = 0, prefetched_blocks = 0,
                  host_write_bytes = 0, host_restore_bytes = 0, evicted_blocks = 0, host_snapshot_evictions = 0,
                  host_dead_reclaims = 0, unbacked_node_losses = 0, held_device_evictions = 0, held_snapshot_losses = 0,
                  held_host_refusals = 0, tool_call_holds = 0;
};

class EngineProgram {
public:
    /// `scoring`: for causal_score() instead of replies.
    EngineProgram(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options, MemoryPlan plan,
                  Drafting drafting = {}, bool scoring = false);
    EngineProgram(const EngineProgram&)            = delete;
    EngineProgram& operator=(const EngineProgram&) = delete;

    /// Device-visible bytes beside the MemoryPlan's: sampling configuration, counts, mask and scratch; `scoring`: the Scorer's too.
    [[nodiscard]] static std::uint64_t own_bytes(const Config& config, bool scoring);

    [[nodiscard]] RequestBasePlan plan_request(EnginePrompt&& prompt, const runtime::ResolvedExecutionOptions& options);

    // Admission: one lane, bound at once.
    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base, const ResumeState*);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                                   const SourceCandidate& source, ResumeState* resume = nullptr,
                                                   ExecutionUnitKind = ExecutionUnitKind::Decode, std::uint32_t = 1);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept { return binding_; }
    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept { return false; }

    // Execution.
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle>, SequenceHandle) const { return false; }
    [[nodiscard]] PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle>,
                                                             runtime::ExecutionTiming* = nullptr,
                                                             runtime::TokenMaskProvider* = nullptr) {
        throw std::logic_error("hy4_flash: prompts do not run in groups");
    }
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed = nullptr,
                                      runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                         std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> splits,
                         runtime::ExecutionTiming* failed = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation = runtime::CommitObservation::AllRows,
                                      runtime::ExecutionTiming* failed = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept { return finish(sequence); }
    void fail_all_cleanup() noexcept { release(); }
    /// After a RecoverableExecutionError (an Engram read that kept failing): the sequence is dropped and nothing of the
    /// failed pass is kept; see Program::recover. False when the device itself fails.
    [[nodiscard]] bool recover_after_failure() noexcept;
    /// After any other error: as above, and nothing of any earlier request is trusted either. The Engine then
    /// fails the running request and keeps serving.
    [[nodiscard]] bool recover_after_any_error() noexcept;
    /// Tells the Engine that commit() may keep the tokens before forced control text and drop those of the round behind it.
    void control_cuts_round() const noexcept {}
    void shutdown_cleanup() noexcept { release(); }

    /// Scores one window of known tokens: read from an empty state as a prompt is, its head run over each pass's rows.
    /// Nothing of it is kept. Throws std::invalid_argument for a window or an option it does not take.
    [[nodiscard]] ScoreResult causal_score(EnginePrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options);

    /// Runs one prompt pass of full width and empties the state again, so the first request does not pay for the
    /// first touch of every expert.
    void warm();

    /// Told when a prompt takes the place of another conversation.
    void set_notice(std::function<void(const std::string&)> notice) { notice_ = std::move(notice); }

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    void set_reserved_bytes(std::uint64_t bytes) noexcept { reserved_ = bytes; }
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept {}
    void maintain() {}
    void maintain_busy() {}
    void set_maintenance_waker(std::function<void()>) {}
    void start_ram_resize(std::uint64_t, bool) {}
    [[nodiscard]] std::uint64_t engine_thread_cpus() const noexcept { return 0; }

    // Kept conversations live in Program; none is stored elsewhere, and nothing pauses.
    [[nodiscard]] bool hybrid_poll_storage() { return false; }
    [[nodiscard]] bool hybrid_source_pending() const noexcept { return false; }
    [[nodiscard]] bool hybrid_storage_due() const noexcept { return false; }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const noexcept {
        return {};
    }
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept { return 1; }
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept { return {}; }
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&, bool = false) { return {}; }
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept { return 0; }
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage) { return false; }
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept { return 0; }
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return false; }
    void hybrid_hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) {}
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point) {}
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle) const noexcept { return 0; }
    [[nodiscard]] bool start_pause(SequenceHandle, runtime::ExecutionTiming* = nullptr) { return false; }
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr) {
        throw std::logic_error("hy4_flash: nothing was paused");
    }

private:
    struct Sequence {
        runtime::ResolvedExecutionOptions options;
        runtime::BeginSummary begin; // as admitted: the prompt and what of it was already held
        TokenId last           = -1; // accepted, not yet run
        double prefill_seconds = 0.0, decode_seconds = 0.0;
        bool penalized         = false; // a draw depends on every token before it, so nothing is drafted
        std::optional<dfly::DraftSource> source; // after a committed pass of 1..8 rows, until the next pass
        std::optional<dfly::LengthPolicy> policy; // with a drafter and no fixed length
        bool drafting = false; // this round drew on the drafter, whatever it verifies
        SpeculativeStats drafted;
    };
    struct Round; // the words one round shares with the device
    Sequence& bound(SequenceHandle sequence);
    [[nodiscard]] ops::SamplingConfig sampling_config() const;
    /// Drafts of the coming round, at most `most`: 0 where a plain step is due.
    std::vector<TokenId> propose(std::int32_t most);
    /// Fills the masks after each of `drafts` and drops the first draft its mask forbids, with those behind it.
    std::uint64_t fill_masks(std::vector<TokenId>& drafts, runtime::TokenMaskProvider* masks);
    /// Draws after rows first .. first + drafts.size() of the pass; `position`: of the first of them. `dead`: fill_masks's.
    DrawnTokens draw(const Tensor& hidden, std::int32_t first, std::int32_t position, std::span<const TokenId> drafts,
                     runtime::TokenMaskProvider* masks, std::uint64_t dead, runtime::ExecutionTimingRecorder& timing);
    /// Takes back what the last pass left provisional.
    void drop_rows() noexcept;
    void count(TokenId token);
    [[nodiscard]] GenerationTimings timings() const noexcept;
    void release() noexcept;
    void announce_eviction(std::span<const TokenId> prompt, bool reuse) const;

    MemoryPlan plan_;
    Program program_;
    cudaStream_t stream_;
    std::int32_t vocab_;
    std::int32_t mask_words_;
    DeviceBuffer counts_;     // the sequence's accepted output tokens, I32 [V]
    PinnedHostBuffer staged_; // a Round, then a mask for each of its rows
    WorkspaceArena sampling_;
    std::unique_ptr<dfly::Companion> companion_;
    std::unique_ptr<dfly::Drafter> drafter_;
    std::int32_t fixed_drafts_ = 0;
    dfly::RoundCosts costs_; // with a drafter
    execution::ForwardResult pass_; // the last round's, while its rows are provisional
    std::optional<Sequence> sequence_;
    std::optional<Scorer> scorer_; // of a scoring Engine
    std::uint64_t epoch_    = 0;
    bool binding_           = false;
    std::uint64_t reserved_ = 0;
    std::uint64_t hits_ = 0, reused_ = 0;
    std::function<void(const std::string&)> notice_;
};

struct RuntimeTypes {
    using Frontend           = hy4_flash::Frontend;
    using PreparedPrompt     = hy4_flash::EnginePrompt;
    using NgramArchive       = hy4_flash::NgramArchive;
    using OutputSession      = hy4_flash::OutputSession;
    using PublishedOutput    = hy4_flash::PublishedOutput;
    using RequestBasePlan    = hy4_flash::RequestBasePlan;
    using SequenceHandle     = hy4_flash::SequenceHandle;
    using SourceCandidate    = hy4_flash::SourceCandidate;
    using ResumeState        = hy4_flash::ResumeState;
    using ExecutionUnit      = hy4_flash::ExecutionUnit;
    using ExecutionUnitKind  = hy4_flash::ExecutionUnitKind;
    using ContextProgress    = hy4_flash::ContextProgress;
    using PendingBatch       = hy4_flash::PendingBatch;
    using PrefillProgress    = hy4_flash::PrefillProgress;
    using ReplayProgress     = hy4_flash::ReplayProgress;
    using CommitResult       = hy4_flash::CommitResult;
    using DiscardResult      = hy4_flash::DiscardResult;
    using FinishResult       = hy4_flash::FinishResult;
    using AbortResult        = hy4_flash::AbortResult;
    using BindingReservation = hy4_flash::BindingReservation;
    using Program            = hy4_flash::EngineProgram;
};

} // namespace infernix::models::hy4_flash
