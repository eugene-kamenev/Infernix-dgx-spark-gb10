#pragma once

// NemoChonk's Program: the lanes, their per-sequence decode state (execution/decode.h), the
// prefill and decode calls of the execution forwards, sampling and the commit of each round,
// behind the common EngineCore. The Program has no prefix cache (no saved state, no pause) or
// n-gram archive. Single-lane greedy generation can use MTP drafts, verified by the target trunk;
// other decode batches use the target model directly.

#include "core/startup.h"
#include "infernix/types.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/fast_path_flags.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/ngram.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::models::nemochonk {

namespace detail {
class ProgramImpl;
struct BasePlanImpl;
struct ContractAccess;
struct QuoteImpl;
struct ResumeStateImpl;
}  // namespace detail

inline constexpr std::size_t kMaximumConcurrency = 8;
inline constexpr std::size_t kMaxPrefixEntries   = 128;

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
};

// The prefix cache's statistics, as the Engine's hybrid resource manager reads them; all zero: the
// Program has no prefix cache.
struct HybridPrefixCacheStats {
    std::uint32_t nodes                   = 0;
    std::uint32_t snapshots               = 0;
    std::uint32_t device_resident_blocks  = 0;
    std::uint32_t device_evictable_blocks = 0;
    std::uint32_t host_slabs              = 0;
    std::uint32_t host_free_slabs         = 0;
    std::uint64_t host_slab_bytes         = 0;
    std::uint64_t snapshot_hits           = 0;
    std::uint64_t reused_tokens           = 0;
    std::uint64_t blocks_inserted         = 0;
    std::uint64_t blocks_reattached       = 0;
    std::uint64_t blocks_duplicate        = 0;
    std::uint64_t taps_created            = 0;
    std::uint64_t taps_skipped            = 0;
    std::uint64_t endpoints_created       = 0;
    std::uint64_t host_image_writes       = 0;
    std::uint64_t host_block_writes       = 0;
    std::uint64_t host_image_restores     = 0;
    std::uint64_t host_block_restores     = 0;
    std::uint64_t prefetched_blocks       = 0;
    std::uint64_t host_write_bytes        = 0;
    std::uint64_t host_restore_bytes      = 0;
    std::uint64_t evicted_blocks          = 0;
    std::uint64_t host_snapshot_evictions = 0;
    std::uint64_t host_dead_reclaims      = 0;
    std::uint64_t unbacked_node_losses    = 0;
    std::uint32_t held_snapshots          = 0;
    std::uint64_t held_device_evictions   = 0;
    std::uint64_t held_snapshot_losses    = 0;
    std::uint64_t held_host_refusals      = 0;
    std::uint64_t tool_call_holds         = 0;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_   = nullptr;
    std::uint32_t lane_  = 0;
    std::uint64_t epoch_ = 0;

    friend struct detail::ContractAccess;
};

struct SourceCandidate {
    std::uint32_t reused_tokens       = 0;
    std::shared_ptr<const detail::QuoteImpl> quote;
    PrefixReusePath reuse_path        = PrefixReusePath::Root;
    std::uint32_t cached_block_tokens = 0;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    bool reclaim_cache = true;
    std::exception_ptr refusal;

    explicit operator bool() const noexcept { return reserved; }
};

class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ResumeState(const ResumeState&)            = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    ~ResumeState();

    [[nodiscard]] std::uint32_t frontier() const noexcept { return frontier_; }

private:
    ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept;
    std::unique_ptr<detail::ResumeStateImpl> impl_;
    std::uint32_t frontier_ = 0;

    friend struct detail::ContractAccess;
};

enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    std::uint32_t tokens = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), transaction_(std::exchange(other.transaction_, 0)),
          rows_(other.rows_), row_count_(std::exchange(other.row_count_, 0)),
          tokens_(std::exchange(other.tokens_, {})), row_counts_(std::exchange(other.row_counts_, {})),
          row_stride_(std::exchange(other.row_stride_, 0)), timing_(std::exchange(other.timing_, {})),
          row_failures_(other.row_failures_) {}
    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const { return row_failures_.at(row); }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 0;
    runtime::ExecutionTiming timing_;
    std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures_{};

    friend struct detail::ContractAccess;
};

class RequestBasePlan {
public:
    explicit RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept;
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();
    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

    std::unique_ptr<detail::BasePlanImpl> impl_;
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
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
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
    std::optional<ExpertCacheStats> expert_cache;
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    std::exception_ptr device_error;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::exception_ptr device_error;
};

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

struct ProgramOptions {
    std::uint32_t max_context     = 0;
    std::uint32_t max_concurrency = 1;
    // Shared physical VMM KV pool capacity in tokens (0 defaults to max_context * max_concurrency).
    std::uint32_t kv_capacity_tokens = 0;
    bool causal_scoring           = false;
    bool lossless                 = false;
    bool design_reference         = false;
    bool bf16_logits              = false;
    // Retained for the Engine's option surface: the Mistral forward prefills the whole prompt in
    // one call (the workspace follows max_context, like DeepSeek-V4.1's).
    std::uint32_t prefill_chunk = 256;
    double decode_share         = 0.0;
    bool use_cuda_graph         = false;
    std::uint32_t mtp_draft_tokens     = 0;
    bool mtp_draft_tokens_auto         = false;
    std::uint32_t dflash2_draft_tokens = 0;
    bool dflash2_draft_tokens_auto     = false;
    std::array<std::uint32_t, kMaximumConcurrency> draft_tree_nodes{};
    bool draft_tree_auto               = false;
    std::uint32_t draft_tree_paths     = 8;
    double draft_min_p                 = 0.0;
    std::uint32_t ngram_draft_tokens   = 0;
    std::uint32_t ngram_min_match    = 12;
    bool context_cache_enabled       = true;
    // 0 selects the environment / hardware-aware default budget.
    std::size_t prefix_cache_budget_bytes = 0;
    bool enable_vision               = false;
    bool reproducible                = false;
    std::uint32_t vision_max_patches = 0;
    std::uint32_t expert_cache_frames = 0;
    execution::ForwardFastPaths fast_paths;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    ControlTokens controls;
    DiagnosticObserver diagnostics;
};

// Device memory the Program allocates, from the options and the configuration alone.
struct ProgramDevicePlan {
    std::uint64_t state      = 0;  // fixed per-lane GDP/scales/cached_idx + DFlash2 sliding ring KV
    std::uint64_t kv_pool    = 0;  // shared physical VMM KV pool (DSA + optional MTP + DFlash2 full)
    std::uint32_t kv_tokens  = 0;  // configured pool token budget (shared across all lanes)
    std::uint64_t kv_bytes_per_token = 0; // paged KV bytes per token
    std::uint64_t workspace  = 0;  // the forward workspace, the sampling workspace
    std::uint64_t io         = 0;  // the per-lane logits rows, token buffers, sampling configs and counts
    [[nodiscard]] std::uint64_t fixed_bytes() const noexcept { return state + workspace + io; }
};

class Program {
public:
    Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options);
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] static ProgramDevicePlan plan_device(const ProgramOptions& options,
                                                       const Config& config,
                                                       std::size_t vmm_chunk_bytes);
    [[nodiscard]] const ProgramDevicePlan& device_plan() const noexcept;

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options);

    // ---- admission ----
    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base, const ResumeState* resume);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                                   const SourceCandidate& source, ResumeState* resume = nullptr,
                                                   ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                                                   std::uint32_t resume_tokens   = 1);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;

    // ---- execution units ----
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
        (void)units;
        (void)companion;
        return false;
    }
    [[nodiscard]] PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                             runtime::ExecutionTiming* failed_timing = nullptr,
                                                             runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences, std::span<const TokenId> row_major_tokens,
                         std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
                                      runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;

    void fail_all_cleanup() noexcept;
    [[nodiscard]] bool recover_after_failure() noexcept;
    void shutdown_cleanup() noexcept;

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    void set_reserved_bytes(std::uint64_t bytes) noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept {}

    void maintain() {}
    void maintain_busy() {}
    void set_maintenance_waker(std::function<void()> waker);
    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
        (void)reserve_bytes;
        (void)trim_host_tier;
    }
    [[nodiscard]] std::uint64_t engine_thread_cpus() const noexcept { return 0; }

    // ---- prefix cache: none ----
    [[nodiscard]] bool hybrid_poll_storage() { return false; }
    [[nodiscard]] bool hybrid_source_pending() const noexcept { return false; }
    [[nodiscard]] bool hybrid_storage_due() const noexcept { return false; }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const noexcept {
        return std::nullopt;
    }
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept { return 1; }
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&, bool = false) {
        return std::nullopt;
    }
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept { return 0; }
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return false; }
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes);
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point) {}
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool start_pause(SequenceHandle sequence, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                           const ScoreOptions& options);

private:
    std::unique_ptr<detail::ProgramImpl> impl_;
};

struct RuntimeTypes {
    using Frontend          = nemochonk::Frontend;
    using PreparedPrompt    = nemochonk::PreparedPrompt;
    using NgramArchive      = nemochonk::NgramArchive;
    using OutputSession     = nemochonk::OutputSession;
    using PublishedOutput   = nemochonk::PublishedOutput;
    using RequestBasePlan   = nemochonk::RequestBasePlan;
    using SequenceHandle    = nemochonk::SequenceHandle;
    using SourceCandidate   = nemochonk::SourceCandidate;
    using ResumeState       = nemochonk::ResumeState;
    using ExecutionUnit     = nemochonk::ExecutionUnit;
    using ExecutionUnitKind = nemochonk::ExecutionUnitKind;
    using ContextProgress   = nemochonk::ContextProgress;
    using PendingBatch      = nemochonk::PendingBatch;
    using PrefillProgress   = nemochonk::PrefillProgress;
    using ReplayProgress    = nemochonk::ReplayProgress;
    using CommitResult      = nemochonk::CommitResult;
    using DiscardResult     = nemochonk::DiscardResult;
    using FinishResult      = nemochonk::FinishResult;
    using AbortResult       = nemochonk::AbortResult;
    using BindingReservation = nemochonk::BindingReservation;
    using Program           = nemochonk::Program;
};

}  // namespace infernix::models::nemochonk
