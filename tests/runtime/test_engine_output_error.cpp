// EngineCore fault-containment tests for RequestOutputError across concurrent batches:
// 1. Terminal commit_preview() throwing RequestOutputError fails only the offending row while a
//    concurrent sibling in the same decode batch completes normally and the Engine keeps serving.
// 2. Non-terminal commit_preview() throwing RequestOutputError fails only the offending row while a
//    concurrent sibling continues to completion and the Engine keeps serving.
// 3. Deferred first output flushing (flush_deferred_first_output) throwing RequestOutputError fails
//    only the deferred row while the queued tail-prefill sibling finishes cleanly.
// 4. A request whose plan throws fails alone, once, on a Program that recovers after any error.

#include "core/device.h"
#include "infernix/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/engine_core.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

struct MockNgramArchive {
    struct Request {};
    struct Limits {
        std::size_t session_bytes = 0;
        std::size_t total_bytes   = 0;
    };
    explicit MockNgramArchive(Limits) {}
    [[nodiscard]] bool publish(std::unique_ptr<Request>, std::span<const TokenId>,
                               std::uint32_t) noexcept {
        return false;
    }
    [[nodiscard]] NgramArchiveStats stats(std::string_view = {}) const noexcept { return {}; }
};

struct MockPreparedPrompt {
    std::vector<TokenId> tokens{1, 2, 3, 4};
    std::string mode_tag;

    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept { return tokens; }
    [[nodiscard]] PromptSummary summary() const noexcept {
        return PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(tokens.size())};
    }
    [[nodiscard]] std::unique_ptr<MockNgramArchive::Request>
    bind_ngram(MockNgramArchive&, const NgramSessionHints&) {
        return {};
    }
};

struct MockPublishedOutput {
    std::vector<OutputDelta> values;
    std::vector<ToolCallDelta> calls;

    [[nodiscard]] bool empty() const noexcept { return values.empty(); }
    [[nodiscard]] auto begin() noexcept { return values.begin(); }
    [[nodiscard]] auto end() noexcept { return values.end(); }
    [[nodiscard]] auto begin() const noexcept { return values.begin(); }
    [[nodiscard]] auto end() const noexcept { return values.end(); }
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return calls; }
    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return calls; }
};

class MockOutputSession {
public:
    explicit MockOutputSession(std::string tag = {}) : tag_(std::move(tag)) {}

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t, FinishReason limit_reason) {
        pending_.assign(tokens.begin(), tokens.end());
        if (pending_.empty()) { return {}; }
        const TokenId tok     = pending_.back();
        const bool is_stop    = (tok == kStopGood || tok == kTermError);
        const auto reason     = is_stop ? FinishReason::StopToken : FinishReason::None;
        (void)limit_reason;
        pending_reason_ = reason;
        return runtime::OutputDecision{
            .accepted_tokens = static_cast<std::uint32_t>(pending_.size()),
            .finish_reason   = reason,
        };
    }

    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t rem) const noexcept {
        return rem;
    }
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept { return {}; }
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId>, std::uint32_t) {
        return {};
    }
    void validate_generation_capacity(std::uint32_t) const {}
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason) {
        pending_.clear();
        pending_reason_ = reason;
        return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
    }
    void discard_preview() { pending_.clear(); }

    [[nodiscard]] MockPublishedOutput commit_preview() {
        MockPublishedOutput out;
        for (const TokenId tok : pending_) {
            if (tok == kTermError) {
                pending_.clear();
                throw runtime::RequestOutputError(
                    "committed tool grammar and parameter decoder disagree");
            }
            if (tok == kNonTermError) {
                pending_.clear();
                throw runtime::RequestOutputError("non-terminal decoder disagreement");
            }
            if (tok == kDeferredError) {
                pending_.clear();
                throw runtime::RequestOutputError("deferred output disagreement");
            }
            if (tok == kTokenA) {
                out.values.push_back(OutputDelta{.channel = OutputChannel::Content, .text = "a"});
            } else if (tok == kTokenB || tok == kStopGood) {
                const std::string text = (tok == kTokenB) ? "b" : "ok";
                out.values.push_back(OutputDelta{.channel = OutputChannel::Content, .text = text});
            }
        }
        pending_.clear();
        return out;
    }

    [[nodiscard]] bool constrained() const noexcept { return false; }
    [[nodiscard]] runtime::ForbiddenToken forbidden_token() const noexcept { return {}; }
    [[nodiscard]] TokenId branch_tool_token() const noexcept { return -1; }
    [[nodiscard]] runtime::ReasoningBan reasoning_ban() const noexcept { return {}; }
    [[nodiscard]] bool constraint_pending() const noexcept { return false; }
    void observe_constraint(bool, double) noexcept {}
    void constraint_uploaded(std::size_t) noexcept {}
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const {
        return std::nullopt;
    }
    [[nodiscard]] std::uint64_t grammar_masks(std::span<const TokenId>, std::span<std::uint32_t>) {
        return 0;
    }
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept { return {}; }
    [[nodiscard]] bool has_tool_calls() const noexcept { return false; }
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept { return {}; }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return 0; }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept { return {}; }
    [[nodiscard]] std::optional<std::string> matched_stop_string() const { return std::nullopt; }

    static constexpr TokenId kTokenA        = 10;
    static constexpr TokenId kTokenB        = 11;
    static constexpr TokenId kStopGood      = 12;
    static constexpr TokenId kNonTermError  = 97;
    static constexpr TokenId kDeferredError = 98;
    static constexpr TokenId kTermError     = 99;

private:
    std::string tag_;
    std::vector<TokenId> pending_;
    FinishReason pending_reason_ = FinishReason::None;
};

struct MockFrontend {
    void warm_constraints() const {}

    [[nodiscard]] MockPreparedPrompt prepare(PromptInput&&, const PreparationControl&) const {
        return {};
    }

    [[nodiscard]] MockOutputSession
    make_output_session(const MockPreparedPrompt& prompt, const StopPolicy&, const OutputOptions&,
                        const ThinkingControlOptions&, const std::optional<OutputConstraint>&,
                        const ToolChoice&) const {
        return MockOutputSession(prompt.mode_tag);
    }
};

struct MockSequenceHandle {
    std::uint32_t lane  = 0;
    std::uint64_t epoch = 0;

    friend bool operator==(MockSequenceHandle, MockSequenceHandle) noexcept = default;
};

struct MockSourceCandidate {
    std::uint32_t reused_tokens = 0;
    PrefixReusePath reuse_path  = PrefixReusePath::Root;
};

struct MockRequestBasePlan {
    std::string mode_tag;
    runtime::RequestPlanSummary plan_summary;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept {
        return plan_summary;
    }
};

struct MockResumeState {
    [[nodiscard]] std::uint32_t frontier() const noexcept { return 0; }
};

enum class MockExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control };

struct MockExecutionUnit {
    MockSequenceHandle sequence;
    MockExecutionUnitKind kind = MockExecutionUnitKind::Decode;
    std::uint32_t tokens       = 0;
};

struct MockPendingBatch {
    std::array<MockSequenceHandle, kMaximumConcurrency> rows{};
    std::size_t count = 0;
    std::vector<TokenId> token_storage;
    std::vector<std::int32_t> row_counts_storage;
    std::uint32_t stride = 1;

    [[nodiscard]] std::size_t row_count() const noexcept { return count; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return token_storage; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept {
        return row_counts_storage;
    }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return stride; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return {}; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t) const {
        return runtime::PendingRowFailure::None;
    }
};

struct MockPrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool capacity_released                = false;
    runtime::ExecutionTiming timing;
    std::optional<MockPendingBatch> pending;
    std::optional<PromptReadout> readout;
};

struct MockReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

struct MockContextProgress {
    enum class Kind : std::uint8_t { Bind, Pause };
    Kind kind     = Kind::Bind;
    bool advanced = false;
    bool complete = true;
    bool published = true;
    std::optional<MockSequenceHandle> sequence;
    std::optional<MockResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct MockHybridStats {
    std::uint32_t device_resident_blocks   = 0;
    std::uint32_t device_evictable_blocks  = 0;
    std::uint32_t nodes                    = 0;
    std::uint32_t snapshots                = 0;
    std::uint64_t host_slab_bytes          = 0;
    std::uint32_t host_slabs               = 0;
    std::uint32_t host_free_slabs          = 0;
    std::uint64_t snapshot_hits            = 0;
    std::uint64_t reused_tokens            = 0;
    std::uint64_t blocks_inserted          = 0;
    std::uint64_t blocks_reattached        = 0;
    std::uint64_t blocks_duplicate         = 0;
    std::uint64_t taps_created             = 0;
    std::uint64_t taps_skipped             = 0;
    std::uint64_t endpoints_created        = 0;
    std::uint64_t host_image_writes        = 0;
    std::uint64_t host_block_writes        = 0;
    std::uint64_t host_image_restores      = 0;
    std::uint64_t host_block_restores      = 0;
    std::uint64_t prefetched_blocks        = 0;
    std::uint64_t host_write_bytes         = 0;
    std::uint64_t host_restore_bytes       = 0;
    std::uint64_t evicted_blocks           = 0;
    std::uint64_t host_snapshot_evictions  = 0;
    std::uint64_t host_dead_reclaims       = 0;
    std::uint64_t unbacked_node_losses     = 0;
    std::uint32_t held_snapshots           = 0;
    std::uint64_t held_device_evictions    = 0;
    std::uint64_t held_snapshot_losses     = 0;
    std::uint64_t held_host_refusals       = 0;
    std::uint64_t tool_call_holds          = 0;
};

struct MockCommitRowResult {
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

struct MockCommitResult {
    std::array<MockCommitRowResult, kMaximumConcurrency> rows{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct MockDiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::Consumed;
};

struct MockFinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::Consumed;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
};

struct MockAbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::Consumed;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ScenarioBehavior {
    // When nonzero, advance_prefill steps in chunks of this size instead of completing in 1 call.
    std::uint32_t prefill_chunk = 0;
    // Hook called on each prefill chunk of request tag (1-based chunk index).
    std::function<void(std::string_view tag, std::uint32_t chunk_index)> on_prefill_chunk;
    // Returns token for prefill completion of request tag.
    std::function<TokenId(std::string_view tag)> on_prefill_token;
    // Hook called right before prefill completes (e.g. to submit sibling request into pending_).
    std::function<void(std::string_view tag)> on_before_prefill_complete;
    // Returns token for decode round (1-based) of request tag.
    std::function<TokenId(std::string_view tag, std::uint32_t decode_round)> on_decode_token;
};

class MockProgram {
public:
    explicit MockProgram(ScenarioBehavior behavior) : behavior_(std::move(behavior)) {}

    [[nodiscard]] MockRequestBasePlan plan_request(MockPreparedPrompt&& prompt,
                                                   const runtime::ResolvedExecutionOptions& exec) {
        MockRequestBasePlan plan;
        plan.mode_tag                           = prompt.mode_tag;
        plan.plan_summary.prompt_tokens         = static_cast<std::uint32_t>(prompt.tokens.size());
        plan.plan_summary.requested_output_tokens = exec.requested_output_tokens;
        plan.plan_summary.effective_output_tokens = exec.requested_output_tokens;
        plan.plan_summary.effective_limit_reason  = FinishReason::OutputLimit;
        return plan;
    }

    [[nodiscard]] std::vector<MockSourceCandidate> hybrid_sources(const MockRequestBasePlan&,
                                                                  std::uint32_t) {
        return {MockSourceCandidate{}};
    }

    struct BindingReservation {
        bool reserved          = true;
        bool source_valid      = true;
        bool capacity_possible = true;
        runtime::ContextResourceUsage shortage;
        std::exception_ptr refusal;
        explicit operator bool() const noexcept { return reserved; }
    };

    [[nodiscard]] BindingReservation start_binding(const MockRequestBasePlan& base,
                                                   runtime::LaneId lane, const MockSourceCandidate&,
                                                   MockResumeState* = nullptr,
                                                   MockExecutionUnitKind = MockExecutionUnitKind::Decode,
                                                   std::uint32_t = 1) {
        LaneState& slot     = lanes_.at(lane.value);
        slot.active         = true;
        slot.tag            = base.mode_tag;
        slot.epoch          = next_epoch_++;
        slot.decode_round   = 0;
        slot.prompt_tokens  = base.plan_summary.prompt_tokens;
        slot.prefill_cursor = 0;
        slot.prefill_chunks = 0;
        pending_ctx_seq_    = MockSequenceHandle{.lane = lane.value, .epoch = slot.epoch};
        return BindingReservation{};
    }

    [[nodiscard]] MockContextProgress poll_context(runtime::CancellationFlagView) {
        MockContextProgress out;
        out.complete  = true;
        out.published = true;
        out.sequence  = pending_ctx_seq_;
        pending_ctx_seq_.reset();
        return out;
    }

    [[nodiscard]] bool has_context_transaction() const noexcept { return pending_ctx_seq_.has_value(); }
    [[nodiscard]] bool context_blocks(MockSequenceHandle) const noexcept { return false; }
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage) { return false; }
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const MockRequestBasePlan&) {
        return std::nullopt;
    }
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept { return 0; }
    void hybrid_hold_queue(std::span<const MockRequestBasePlan* const>) {}
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point) {}
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return false; }
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept { return 1; }
    [[nodiscard]] MockHybridStats hybrid_stats() const noexcept { return {}; }

    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const MockExecutionUnit>) {
        return runtime::ResourceReservation{.reserved = true, .shortage = {}};
    }
    void release_units(std::span<const MockSequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(MockSequenceHandle) const noexcept { return false; }
    [[nodiscard]] bool start_pause(MockSequenceHandle, runtime::ExecutionTiming* = nullptr) {
        return false;
    }
    [[nodiscard]] MockReplayProgress advance_replay(MockSequenceHandle,
                                                    runtime::ExecutionTiming* = nullptr) {
        return {};
    }

    [[nodiscard]] MockPrefillProgress advance_prefill(MockSequenceHandle sequence,
                                                      runtime::ExecutionTiming* = nullptr,
                                                      runtime::TokenMaskProvider* = nullptr) {
        LaneState& slot       = lanes_.at(sequence.lane);
        const std::string tag = slot.tag;
        ++slot.prefill_chunks;
        if (behavior_.on_prefill_chunk) { behavior_.on_prefill_chunk(tag, slot.prefill_chunks); }
        const std::uint32_t total = slot.prompt_tokens > 0 ? slot.prompt_tokens : 4U;
        if (behavior_.prefill_chunk > 0U && slot.prefill_cursor + behavior_.prefill_chunk < total) {
            slot.prefill_cursor += behavior_.prefill_chunk;
            MockPrefillProgress progress;
            progress.summary                 = runtime::BeginSummary{.prompt_tokens = total};
            progress.processed_prompt_tokens = behavior_.prefill_chunk;
            progress.complete                = false;
            return progress;
        }
        const std::uint32_t remaining = total > slot.prefill_cursor ? total - slot.prefill_cursor : 0U;
        slot.prefill_cursor           = total;
        if (behavior_.on_before_prefill_complete) { behavior_.on_before_prefill_complete(tag); }
        const TokenId first_tok =
            behavior_.on_prefill_token ? behavior_.on_prefill_token(tag) : MockOutputSession::kTokenA;
        MockPendingBatch pending;
        pending.rows[0]       = sequence;
        pending.count         = 1;
        pending.token_storage = {first_tok};
        MockPrefillProgress progress;
        progress.summary                 = runtime::BeginSummary{.prompt_tokens = total};
        progress.processed_prompt_tokens = remaining;
        progress.complete                = true;
        progress.pending                 = std::move(pending);
        return progress;
    }

    [[nodiscard]] MockPendingBatch decode(std::span<const MockSequenceHandle> sequences,
                                          std::span<const runtime::RoundBudget>,
                                          runtime::ExecutionTiming* = nullptr,
                                          runtime::TokenMaskProvider* = nullptr) {
        if (sequences.size() > max_decode_batch_seen_.load(std::memory_order_relaxed)) {
            max_decode_batch_seen_.store(sequences.size(), std::memory_order_release);
        }
        MockPendingBatch batch;
        batch.count = sequences.size();
        batch.token_storage.resize(sequences.size());
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            batch.rows[row] = sequences[row];
            LaneState& slot = lanes_.at(sequences[row].lane);
            ++slot.decode_round;
            batch.token_storage[row] =
                behavior_.on_decode_token
                    ? behavior_.on_decode_token(slot.tag, slot.decode_round)
                    : MockOutputSession::kStopGood;
        }
        return batch;
    }

    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const MockSequenceHandle>, std::span<const TokenId>, std::uint32_t,
                         std::span<const std::optional<std::uint32_t>>,
                         runtime::ExecutionTiming* = nullptr) {
        return {};
    }

    [[nodiscard]] MockCommitResult commit(MockPendingBatch&& pending,
                                          std::span<const runtime::CommitDecision> decisions,
                                          runtime::CommitObservation = runtime::CommitObservation::AllRows,
                                          runtime::ExecutionTiming*  = nullptr) {
        MockCommitResult res;
        res.row_count = pending.count;
        for (std::size_t row = 0; row < pending.count; ++row) {
            const auto& dec = decisions[row];
            res.rows[row].disposition =
                dec.failed      ? runtime::CommitDisposition::FailedReleased
                : dec.cancelled ? runtime::CommitDisposition::CancelledReleased
                : dec.terminal  ? runtime::CommitDisposition::Finishable
                                : runtime::CommitDisposition::Active;
            if (dec.cancelled || dec.failed) { lanes_.at(pending.rows[row].lane).active = false; }
        }
        return res;
    }

    [[nodiscard]] MockDiscardResult abort_pending(MockPendingBatch&&) noexcept { return {}; }

    [[nodiscard]] MockFinishResult finish(MockSequenceHandle sequence) noexcept {
        ++finish_calls_;
        lanes_.at(sequence.lane).active = false;
        return MockFinishResult{};
    }

    [[nodiscard]] MockAbortResult abort(MockSequenceHandle sequence) noexcept {
        ++abort_calls_;
        lanes_.at(sequence.lane).active = false;
        return MockAbortResult{};
    }

    void fail_all_cleanup() noexcept {}
    [[nodiscard]] bool recover_after_failure() noexcept { return false; }
    void shutdown_cleanup() noexcept {}

    struct PhysicalUsage {
        runtime::ContextResourceUsage occupied;
    };
    [[nodiscard]] PhysicalUsage physical_usage() const noexcept { return {}; }
    [[nodiscard]] MemorySummary memory_summary() const noexcept { return {}; }
    void reset_memory_peaks() noexcept {}

    [[nodiscard]] std::size_t max_decode_batch_seen() const noexcept {
        return max_decode_batch_seen_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::uint64_t finish_calls() const noexcept { return finish_calls_.load(); }
    [[nodiscard]] std::uint64_t abort_calls() const noexcept { return abort_calls_.load(); }

private:
    struct LaneState {
        bool active                  = false;
        std::string tag;
        std::uint64_t epoch          = 0;
        std::uint32_t decode_round   = 0;
        std::uint32_t prompt_tokens  = 4;
        std::uint32_t prefill_cursor = 0;
        std::uint32_t prefill_chunks = 0;
    };

    ScenarioBehavior behavior_;
    std::array<LaneState, kMaximumConcurrency> lanes_{};
    std::uint64_t next_epoch_ = 1;
    std::optional<MockSequenceHandle> pending_ctx_seq_;
    std::atomic<std::size_t> max_decode_batch_seen_{0};
    std::atomic<std::uint64_t> finish_calls_{0};
    std::atomic<std::uint64_t> abort_calls_{0};
};

struct MockModelContract {
    using Frontend           = MockFrontend;
    using PreparedPrompt     = MockPreparedPrompt;
    using NgramArchive       = MockNgramArchive;
    using OutputSession      = MockOutputSession;
    using PublishedOutput    = MockPublishedOutput;
    using RequestBasePlan    = MockRequestBasePlan;
    using SequenceHandle     = MockSequenceHandle;
    using SourceCandidate    = MockSourceCandidate;
    using ResumeState        = MockResumeState;
    using ExecutionUnit      = MockExecutionUnit;
    using ExecutionUnitKind  = MockExecutionUnitKind;
    using PendingBatch       = MockPendingBatch;
    using ContextProgress    = MockContextProgress;
    using PrefillProgress    = MockPrefillProgress;
    using ReplayProgress     = MockReplayProgress;
    using CommitResult       = MockCommitResult;
    using DiscardResult      = MockDiscardResult;
    using FinishResult       = MockFinishResult;
    using AbortResult        = MockAbortResult;
    using BindingReservation = MockProgram::BindingReservation;
    using Program            = MockProgram;
};

struct MockInstance {
    using ModelContract = MockModelContract;

    MockFrontend frontend;
    runtime::KvCapacityResolution kv_capacity_resolution;
    std::uint32_t capacity = 1024;
    std::unique_ptr<MockProgram> program;
};

using TestCore = runtime::EngineCore<MockInstance>;

// A Program that can empty its state after any error (Hy4.1 Flash), and fails to plan some prompts.
struct PlanFailure {
    static constexpr int kMostPlans = 3;
    int plans = 0;

    void plan(const std::string& tag) {
        if (tag != "bad") { return; }
        if (++plans > kMostPlans) {
            std::cerr << "FAIL: a request that cannot be planned is planned again and again\n";
            std::_Exit(1); // the worker would never answer it
        }
        throw std::invalid_argument("no plan for this prompt");
    }
};

struct RecoveringProgram : MockProgram, PlanFailure {
    using MockProgram::MockProgram;
    [[nodiscard]] MockRequestBasePlan plan_request(MockPreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& exec) {
        plan(prompt.mode_tag);
        return MockProgram::plan_request(std::move(prompt), exec);
    }
    [[nodiscard]] std::vector<MockSourceCandidate> hybrid_sources(const MockRequestBasePlan& base, std::uint32_t resume) {
        if (base.mode_tag == "bad-sources") { throw std::logic_error("no sources for this plan"); }
        return MockProgram::hybrid_sources(base, resume);
    }
    [[nodiscard]] bool recover_after_failure() noexcept { return true; }
    [[nodiscard]] bool recover_after_any_error() noexcept { return true; }
};

struct StoppingProgram : MockProgram, PlanFailure {
    using MockProgram::MockProgram;
    [[nodiscard]] MockRequestBasePlan plan_request(MockPreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& exec) {
        plan(prompt.mode_tag);
        return MockProgram::plan_request(std::move(prompt), exec);
    }
};

template <class TheProgram>
struct PlanningInstance {
    struct ModelContract : MockModelContract {
        using Program = TheProgram;
    };

    MockFrontend frontend;
    runtime::KvCapacityResolution kv_capacity_resolution;
    std::uint32_t capacity = 1024;
    std::unique_ptr<TheProgram> program;
};

int fail(std::string_view message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, std::string_view message) { return condition ? 0 : fail(message); }

runtime::ResolvedRequestOptions make_options() {
    runtime::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 16;
    return options;
}

PromptSummary make_summary() {
    return PromptSummary{.prompt_tokens = 4};
}

// Helper to submit a request; optionally returns RequestOutputError message instead of throwing.
struct RunOutcome {
    bool succeeded = false;
    std::string text;
    std::string error_message;
};

RunOutcome run_request(TestCore& core, std::string tag) {
    MockPreparedPrompt prompt;
    prompt.mode_tag = tag;
    auto sub = core.submit(std::move(prompt), make_summary(), 0.0, make_options(),
                           OutputConsumerMode::Aggregate, {}, {});
    try {
        GenerationResult res = sub.wait(nullptr, CancellationView{});
        return RunOutcome{.succeeded = true, .text = std::move(res.content), .error_message = {}};
    } catch (const runtime::RequestOutputError& err) {
        return RunOutcome{.succeeded = false, .text = {}, .error_message = err.what()};
    }
}

int test_terminal_commit_error_preserves_sibling(DeviceContext& device) {
    int failures = 0;
    std::atomic<bool> bad_in_prefill{false};
    std::atomic<bool> good_submitted{false};
    ScenarioBehavior behavior;
    behavior.on_before_prefill_complete = [&](std::string_view tag) {
        if (tag == "bad") {
            bad_in_prefill.store(true, std::memory_order_release);
            while (!good_submitted.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    };
    behavior.on_prefill_token = [](std::string_view) { return MockOutputSession::kTokenA; };
    behavior.on_decode_token  = [](std::string_view tag, std::uint32_t) {
        return tag == "bad" ? MockOutputSession::kTermError : MockOutputSession::kStopGood;
    };

    MockInstance instance;
    instance.program = std::make_unique<MockProgram>(std::move(behavior));
    EngineOptions opts;
    opts.max_context     = 256;
    opts.max_concurrency = 2;
    TestCore core(instance, device, opts);

    MockPreparedPrompt p_bad;
    p_bad.mode_tag = "bad";
    auto sub_bad   = core.submit(std::move(p_bad), make_summary(), 0.0, make_options(),
                                 OutputConsumerMode::Aggregate, {}, {});
    while (!bad_in_prefill.load(std::memory_order_acquire)) { std::this_thread::yield(); }
    MockPreparedPrompt p_good;
    p_good.mode_tag = "good";
    auto sub_good   = core.submit(std::move(p_good), make_summary(), 0.0, make_options(),
                                  OutputConsumerMode::Aggregate, {}, {});
    good_submitted.store(true, std::memory_order_release);

    RunOutcome bad_out, good_out;
    std::thread t_bad([&] {
        try {
            GenerationResult res = sub_bad.wait(nullptr, CancellationView{});
            bad_out.succeeded    = true;
            bad_out.text         = std::move(res.content);
        } catch (const runtime::RequestOutputError& e) {
            bad_out.error_message = e.what();
        }
    });
    std::thread t_good([&] {
        try {
            GenerationResult res = sub_good.wait(nullptr, CancellationView{});
            good_out.succeeded   = true;
            good_out.text        = std::move(res.content);
        } catch (const runtime::RequestOutputError& e) {
            good_out.error_message = e.what();
        }
    });
    t_bad.join();
    t_good.join();

    failures += check(!bad_out.succeeded &&
                          bad_out.error_message == "committed tool grammar and parameter decoder disagree",
                      "bad row did not fail with RequestOutputError");
    failures += check(good_out.succeeded && good_out.text == "aok",
                      "concurrent sibling did not complete cleanly in same decode batch");
    failures += check(instance.program->max_decode_batch_seen() >= 2,
                      "terminal test did not batch both requests in one decode round");
    failures += check(instance.program->abort_calls() == 1 && instance.program->finish_calls() == 1,
                      "errored terminal sequence should abort while healthy sibling finishes");
    failures += check(core.is_available() && !core.has_failed(),
                      "engine became unavailable after terminal RequestOutputError");

    const RunOutcome followup = run_request(core, "followup");
    failures += check(followup.succeeded && followup.text == "aok",
                      "engine stopped serving after terminal RequestOutputError");
    return failures;
}

int test_non_terminal_commit_error_preserves_sibling(DeviceContext& device) {
    int failures = 0;
    std::atomic<bool> bad_in_prefill{false};
    std::atomic<bool> good_submitted{false};
    ScenarioBehavior behavior;
    behavior.on_before_prefill_complete = [&](std::string_view tag) {
        if (tag == "bad") {
            bad_in_prefill.store(true, std::memory_order_release);
            while (!good_submitted.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    };
    behavior.on_prefill_token = [](std::string_view) { return MockOutputSession::kTokenA; };
    behavior.on_decode_token  = [](std::string_view tag, std::uint32_t round) {
        if (tag == "bad") { return MockOutputSession::kNonTermError; }
        if (tag == "good" && round == 1) { return MockOutputSession::kTokenB; }
        return MockOutputSession::kStopGood;
    };

    MockInstance instance;
    instance.program = std::make_unique<MockProgram>(std::move(behavior));
    EngineOptions opts;
    opts.max_context     = 256;
    opts.max_concurrency = 2;
    TestCore core(instance, device, opts);

    MockPreparedPrompt p_bad;
    p_bad.mode_tag = "bad";
    auto sub_bad   = core.submit(std::move(p_bad), make_summary(), 0.0, make_options(),
                                 OutputConsumerMode::Aggregate, {}, {});
    while (!bad_in_prefill.load(std::memory_order_acquire)) { std::this_thread::yield(); }
    MockPreparedPrompt p_good;
    p_good.mode_tag = "good";
    auto sub_good   = core.submit(std::move(p_good), make_summary(), 0.0, make_options(),
                                  OutputConsumerMode::Aggregate, {}, {});
    good_submitted.store(true, std::memory_order_release);

    RunOutcome bad_out, good_out;
    std::thread t_bad([&] {
        try {
            GenerationResult res = sub_bad.wait(nullptr, CancellationView{});
            bad_out.succeeded    = true;
            bad_out.text         = std::move(res.content);
        } catch (const runtime::RequestOutputError& e) {
            bad_out.error_message = e.what();
        }
    });
    std::thread t_good([&] {
        try {
            GenerationResult res = sub_good.wait(nullptr, CancellationView{});
            good_out.succeeded   = true;
            good_out.text        = std::move(res.content);
        } catch (const runtime::RequestOutputError& e) {
            good_out.error_message = e.what();
        }
    });
    t_bad.join();
    t_good.join();

    failures += check(!bad_out.succeeded && bad_out.error_message == "non-terminal decoder disagreement",
                      "non-terminal bad row did not fail with RequestOutputError");
    failures += check(good_out.succeeded && good_out.text == "abok",
                      "concurrent multi-round sibling did not finish cleanly after non-terminal error");
    failures += check(instance.program->max_decode_batch_seen() >= 2,
                      "non-terminal test did not batch both requests in one decode round");
    failures += check(instance.program->abort_calls() == 1 && instance.program->finish_calls() == 1,
                      "non-terminal errored sequence did not abort cleanly");
    failures += check(core.is_available() && !core.has_failed(),
                      "engine became unavailable after non-terminal RequestOutputError");

    const RunOutcome followup = run_request(core, "followup");
    failures += check(followup.succeeded && followup.text == "aok",
                      "engine stopped serving after non-terminal RequestOutputError");
    return failures;
}

int test_deferred_first_output_error_preserves_sibling(DeviceContext& device) {
    int failures = 0;
    TestCore* core_ptr = nullptr;
    std::optional<TestCore::Submission> tail_sub;
    std::atomic<bool> tail_submitted{false};

    ScenarioBehavior behavior;
    behavior.on_before_prefill_complete = [&](std::string_view tag) {
        // Submit the tail request while `bad_def` is inside advance_prefill so it is waiting in
        // `pending_` when commit_pending runs -> has_tail_prefill_ready() is true -> defers `bad_def`!
        if (tag == "bad_def" && !tail_submitted.exchange(true)) {
            MockPreparedPrompt p;
            p.mode_tag = "tail";
            tail_sub.emplace(core_ptr->submit(std::move(p), make_summary(), 0.0, make_options(),
                                              OutputConsumerMode::Aggregate, {}, {}));
        }
    };
    behavior.on_prefill_token = [](std::string_view tag) {
        return tag == "bad_def" ? MockOutputSession::kDeferredError : MockOutputSession::kTokenA;
    };
    behavior.on_decode_token = [](std::string_view, std::uint32_t) {
        return MockOutputSession::kStopGood;
    };

    MockInstance instance;
    instance.program = std::make_unique<MockProgram>(std::move(behavior));
    EngineOptions opts;
    opts.max_context     = 256;
    opts.max_concurrency = 2;
    TestCore core(instance, device, opts);
    core_ptr = &core;

    const RunOutcome bad_out = run_request(core, "bad_def");
    RunOutcome tail_out;
    if (tail_sub) {
        GenerationResult res = tail_sub->wait(nullptr, CancellationView{});
        tail_out.succeeded   = true;
        tail_out.text        = std::move(res.content);
    }

    failures += check(!bad_out.succeeded && bad_out.error_message == "deferred output disagreement",
                      "deferred first output did not fail with RequestOutputError");
    failures += check(tail_out.succeeded && tail_out.text == "aok",
                      "tail-prefill sibling did not finish after deferred RequestOutputError");
    failures += check(instance.program->abort_calls() == 1 && instance.program->finish_calls() == 1,
                      "deferred errored sequence did not abort cleanly");
    failures += check(core.is_available() && !core.has_failed(),
                      "engine became unavailable after deferred RequestOutputError");

    const RunOutcome followup = run_request(core, "followup");
    failures += check(followup.succeeded && followup.text == "aok",
                      "engine stopped serving after deferred RequestOutputError");
    return failures;
}

int test_decode_share_zero_defers_decode_across_multichunk_prefill(DeviceContext& device) {
    int failures = 0;
    TestCore* core_ptr = nullptr;
    std::optional<TestCore::Submission> sibling_sub;
    std::atomic<bool> sibling_submitted{false};
    std::atomic<std::uint32_t> sibling_chunks_done{0};
    std::atomic<std::uint32_t> sibling_chunks_at_first_decode{0};
    std::atomic<bool> saw_first_decode{false};

    ScenarioBehavior behavior;
    behavior.prefill_chunk = 64U;
    behavior.on_prefill_chunk = [&](std::string_view tag, std::uint32_t chunk_index) {
        if (tag == "long_a" && chunk_index == 1U && !sibling_submitted.exchange(true)) {
            MockPreparedPrompt p;
            p.mode_tag = "long_b";
            p.tokens.assign(192U, 7);
            PromptSummary sum{.prompt_tokens = 192U};
            sibling_sub.emplace(core_ptr->submit(std::move(p), sum, 0.0, make_options(),
                                                 OutputConsumerMode::Aggregate, {}, {}));
        }
        if (tag == "long_b") { sibling_chunks_done.store(chunk_index, std::memory_order_release); }
    };
    behavior.on_prefill_token = [](std::string_view) { return MockOutputSession::kTokenA; };
    behavior.on_decode_token  = [&](std::string_view, std::uint32_t round) {
        if (!saw_first_decode.exchange(true, std::memory_order_acq_rel)) {
            sibling_chunks_at_first_decode.store(sibling_chunks_done.load(std::memory_order_acquire),
                                                 std::memory_order_release);
        }
        return round == 1U ? MockOutputSession::kTokenB : MockOutputSession::kStopGood;
    };

    MockInstance instance;
    instance.program = std::make_unique<MockProgram>(std::move(behavior));
    EngineOptions opts;
    opts.max_context     = 512;
    opts.max_concurrency = 2;
    opts.prefill_chunk   = 64;
    opts.decode_share    = 0.0;
    TestCore core(instance, device, opts);
    core_ptr = &core;

    MockPreparedPrompt p_a;
    p_a.mode_tag = "long_a";
    p_a.tokens.assign(192U, 5);
    auto sub_a = core.submit(std::move(p_a), PromptSummary{.prompt_tokens = 192U}, 0.0,
                             make_options(), OutputConsumerMode::Aggregate, {}, {});
    GenerationResult res_a = sub_a.wait(nullptr, CancellationView{});
    RunOutcome sibling_out;
    if (sibling_sub) {
        GenerationResult res_b = sibling_sub->wait(nullptr, CancellationView{});
        sibling_out.succeeded  = true;
        sibling_out.text       = std::move(res_b.content);
    }

    failures += check(res_a.content == "abok", "first multi-chunk sibling did not complete cleanly");
    failures += check(sibling_out.succeeded && sibling_out.text == "abok",
                      "second multi-chunk sibling did not complete cleanly");
    failures += check(sibling_chunks_at_first_decode.load(std::memory_order_acquire) == 3U,
                      "decode_share=0 leaked a decode round before sibling multi-chunk prefill completed");
    failures += check(instance.program->max_decode_batch_seen() >= 2,
                      "decode_share=0 did not batch simultaneous multi-chunk siblings into decode together");
    return failures;
}

int test_decode_share_positive_interleaves_decode_during_multichunk_prefill(DeviceContext& device) {
    int failures = 0;
    TestCore* core_ptr = nullptr;
    std::optional<TestCore::Submission> long_sub;
    std::atomic<bool> long_submitted{false};
    std::atomic<std::uint32_t> long_chunks_done{0};
    std::atomic<std::uint32_t> long_chunks_at_short_decode1{999};

    ScenarioBehavior behavior;
    behavior.prefill_chunk = 64U;
    behavior.on_prefill_chunk = [&](std::string_view tag, std::uint32_t chunk_index) {
        if (tag == "long") { long_chunks_done.store(chunk_index, std::memory_order_release); }
    };
    behavior.on_before_prefill_complete = [&](std::string_view tag) {
        if (tag == "short" && !long_submitted.exchange(true)) {
            MockPreparedPrompt p;
            p.mode_tag = "long";
            p.tokens.assign(192U, 7);
            PromptSummary sum{.prompt_tokens = 192U};
            long_sub.emplace(core_ptr->submit(std::move(p), sum, 0.0, make_options(),
                                              OutputConsumerMode::Aggregate, {}, {}));
        }
    };
    behavior.on_prefill_token = [](std::string_view) { return MockOutputSession::kTokenA; };
    behavior.on_decode_token  = [&](std::string_view tag, std::uint32_t round) {
        if (tag == "short") {
            if (round == 1U) {
                long_chunks_at_short_decode1.store(long_chunks_done.load(std::memory_order_acquire),
                                                   std::memory_order_release);
                return MockOutputSession::kTokenB;
            }
            return MockOutputSession::kStopGood;
        }
        return MockOutputSession::kStopGood;
    };

    MockInstance instance;
    instance.program = std::make_unique<MockProgram>(std::move(behavior));
    EngineOptions opts;
    opts.max_context     = 512;
    opts.max_concurrency = 2;
    opts.prefill_chunk   = 64;
    opts.decode_share    = 0.5;
    TestCore core(instance, device, opts);
    core_ptr = &core;

    const RunOutcome short_out = run_request(core, "short");
    RunOutcome long_out;
    if (long_sub) {
        GenerationResult res = long_sub->wait(nullptr, CancellationView{});
        long_out.succeeded   = true;
        long_out.text        = std::move(res.content);
    }

    failures += check(short_out.succeeded && short_out.text == "abok",
                      "short sibling did not complete cleanly");
    failures += check(long_out.succeeded && long_out.text == "aok",
                      "multi-chunk long sibling did not complete cleanly");
    failures += check(long_chunks_at_short_decode1.load(std::memory_order_acquire) < 3U,
                      "decode_share>0 starved sibling decode until all prefill chunks finished");
    return failures;
}

} // namespace

template <class Core>
std::string run_any(Core& core, std::string tag) { // the reply, or the error
    MockPreparedPrompt prompt;
    prompt.mode_tag = std::move(tag);
    try {
        auto sub = core.submit(std::move(prompt), make_summary(), 0.0, make_options(), OutputConsumerMode::Aggregate, {}, {});
        return sub.wait(nullptr, CancellationView{}).content;
    } catch (const std::exception& error) { return error.what(); }
}

int test_plan_error_fails_only_its_request(DeviceContext& device) {
    int failures = 0;
    EngineOptions opts;
    opts.max_context     = 256;
    opts.max_concurrency = 1;
    {
        PlanningInstance<RecoveringProgram> instance;
        instance.program = std::make_unique<RecoveringProgram>(ScenarioBehavior{});
        runtime::EngineCore<PlanningInstance<RecoveringProgram>> core(instance, device, opts);
        failures += check(run_any(core, "bad") == "no plan for this prompt", "a failing plan's own error did not reach its request");
        failures += check(run_any(core, "good") == "aok", "a good request after a failing plan was not served");
        failures += check(run_any(core, "bad-sources") == "no sources for this plan", "a failing source search did not fail its request");
        failures += check(run_any(core, "good") == "aok", "a good request after a failing source search was not served");
        failures += check(instance.program->plans == 1, "a failing plan was tried again");
        failures += check(core.is_available() && !core.has_failed(), "a failing plan took the engine down");
    }
    { // Without recover_after_any_error() the error stops the Engine, as before.
        PlanningInstance<StoppingProgram> instance;
        instance.program = std::make_unique<StoppingProgram>(ScenarioBehavior{});
        runtime::EngineCore<PlanningInstance<StoppingProgram>> core(instance, device, opts);
        failures += check(run_any(core, "bad") == "no plan for this prompt", "the stopping engine's error did not reach the request");
        failures += check(core.has_failed(), "an engine without recovery went on after a failing plan");
    }
    return failures;
}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::cout << "SKIP: no CUDA device available\n";
        return 77;
    }
    DeviceContext device(0);
    int failures = 0;
    failures += test_terminal_commit_error_preserves_sibling(device);
    failures += test_non_terminal_commit_error_preserves_sibling(device);
    failures += test_deferred_first_output_error_preserves_sibling(device);
    failures += test_decode_share_zero_defers_decode_across_multichunk_prefill(device);
    failures += test_decode_share_positive_interleaves_decode_during_multichunk_prefill(device);
    failures += test_plan_error_fails_only_its_request(device);
    if (failures == 0) { std::cout << "engine output error containment tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
