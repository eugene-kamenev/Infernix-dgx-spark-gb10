#include "models/hy4_flash/program/engine_program.h"

#include "core/device.h"

#include <algorithm>
#include <cstddef>

namespace infernix::models::hy4_flash {
namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

constexpr std::int32_t kRows = execution::kMaxVerifyRows;
static_assert(kRows == dfly::kMaxDrafts + 1);
// What a dropped block may overwrite. A pass reads the 511 sliding rows before it and, where a group is open, its up to 3
// token keys. Seven dropped rows leave 633 of the 640 rows and 57 of the 64 keys; State::commit() refuses what would not fit.
static_assert(kRows - 1 <= execution::kMaxProvisionalRows);
static_assert(ops::kGroupTokens - 1 + kRows - 1 <= ops::kGroupRecentTokens);

std::int32_t mask_words(const Config& c) { return static_cast<std::int32_t>((c.vocab_size + 31) / 32); }

std::size_t draw_scratch(const Config& c) {
    return ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(c.vocab_size), 1, kRows) + 256;
}

bool full_vocabulary(const runtime::ResolvedExecutionOptions& o) {
    const auto& s = o.sampling;
    return s.temperature > 0.0F && s.top_k == 0 && s.top_p >= 1.0F && s.min_p <= 0.0F;
}

} // namespace

// In mapped memory, which the device reads and writes in place. Every round waits for its draws, so the words are free
// when the next one begins.
struct EngineProgram::Round {
    ops::SamplingConfig configs[kRows], draft; // the target's for each row, and the drafter's
    std::int32_t positions[kRows], tokens[kRows], nonfinite[kRows];

    static constexpr std::size_t kMasks = 4096; // where they begin
    static std::size_t bytes(std::int32_t mask_words) { return kMasks + static_cast<std::size_t>(kRows) * static_cast<std::size_t>(mask_words) * 4; }
};

std::uint64_t EngineProgram::own_bytes(const Config& c, bool scoring) {
    const std::uint64_t sampling = std::uint64_t{c.vocab_size} * 4 + Round::bytes(mask_words(c)) + draw_scratch(c);
    return sampling + (scoring ? Scorer::device_bytes(static_cast<std::int32_t>(c.vocab_size)) : 0);
}

EngineProgram::EngineProgram(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options,
                             MemoryPlan plan, Drafting drafting, bool scoring)
    : plan_(plan), program_(parameters, std::move(options), device), stream_(device.stream),
      vocab_(static_cast<std::int32_t>(parameters.config().vocab_size)), mask_words_(mask_words(parameters.config())),
      counts_(static_cast<std::size_t>(vocab_) * 4), staged_(Round::bytes(mask_words_)),
      sampling_(draw_scratch(parameters.config())), companion_(std::move(drafting.weights)), fixed_drafts_(drafting.fixed), costs_(drafting.costs) {
    static_assert(sizeof(Round) <= Round::kMasks);
    if (fixed_drafts_ < 0 || fixed_drafts_ > dfly::kMaxDrafts) { throw std::invalid_argument("hy4_flash: a round drafts at most 7 tokens"); }
    if (scoring) { scorer_.emplace(parameters.output_head); }
    if (companion_) { drafter_ = std::make_unique<dfly::Drafter>(parameters, *companion_); }
}

RequestBasePlan EngineProgram::plan_request(EnginePrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    if (!prompt) { throw std::invalid_argument("hy4_flash: an empty prepared prompt"); }
    if (!options.readout_tokens.empty() || !options.constraint.empty()) {
        throw std::logic_error("hy4_flash: Engine::submit refuses readouts and token constraints");
    }
    auto data                       = std::move(prompt).take();
    const std::uint32_t max_context = program_.options().max_context;
    if (data->token_ids.empty() || data->token_ids.size() > max_context) {
        throw std::invalid_argument("hy4_flash: the prompt is empty or exceeds max_context");
    }
    const auto n        = static_cast<std::uint32_t>(data->token_ids.size());
    const auto capacity = max_context - n + 1U; // the last token is returned without being run
    const auto wanted   = options.requested_output_tokens;
    RequestBasePlan out;
    if (!data->tap_frontiers.empty()) { out.boundary = static_cast<std::int32_t>(data->tap_frontiers.front()); }
    out.tokens                       = std::move(data->token_ids);
    out.options                      = options;
    out.options.allow_prefix_reuse   = options.allow_prefix_reuse && data->reusable;
    out.plan.prompt_tokens           = n;
    out.plan.requested_output_tokens = wanted;
    out.plan.effective_output_tokens = std::min(wanted, capacity);
    out.plan.effective_limit_reason  = wanted <= capacity ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
    out.plan.publish_continuation    = false;
    out.plan.publish_endpoint        = false;
    return out;
}

std::vector<SourceCandidate> EngineProgram::hybrid_sources(const RequestBasePlan& base, const ResumeState*) {
    std::vector<SourceCandidate> out;
    const std::int32_t reused = base.options.allow_prefix_reuse ? program_.reusable(base.tokens) : 0;
    if (reused != 0) {
        out.push_back({static_cast<std::uint32_t>(reused), PrefixReusePath::HybridSnapshot, static_cast<std::uint32_t>(reused)});
    }
    out.emplace_back(); // the root
    return out;
}

// Which client pays for a prompt is not visible in any reply but the next one's reading time, so the log says it.
void EngineProgram::announce_eviction(std::span<const TokenId> prompt, bool reuse) const {
    const auto& held  = program_.conversations();
    const auto choice = held.choose(prompt, reuse);
    const auto lost   = held.held(choice.slot).size();
    if (!notice_ || lost == 0 || (choice.length != 0 && choice.source == choice.slot)) { return; }
    std::string why = "a prompt of " + std::to_string(prompt.size()) + " tokens ";
    why += choice.length == 0 ? std::string("continues no kept conversation")
                              : "shares only its first " + std::to_string(choice.length) + " with a kept conversation of " +
                                    std::to_string(held.held(choice.source).size());
    notice_("Hy4.1 Flash gave up a kept conversation of " + std::to_string(lost) + " tokens: " + why + ", and all " +
            std::to_string(held.size()) + " places are taken");
}

BindingReservation EngineProgram::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                                const SourceCandidate& source, ResumeState* resume, ExecutionUnitKind,
                                                std::uint32_t) {
    if (binding_ || sequence_ || lane.value != 0) { throw std::logic_error("hy4_flash: the lane is not free"); }
    if (resume != nullptr) { throw std::logic_error("hy4_flash: nothing pauses, so nothing resumes"); }
    BindingReservation out;
    const auto reused = static_cast<std::int32_t>(source.reused_tokens);
    if (reused != 0 && program_.reusable(base.tokens) != reused) { // another request ran since it was offered
        out.source_valid = false;
        return out;
    }
    announce_eviction(base.tokens, reused != 0);
    try {
        (void)program_.begin_prompt(base.tokens, base.boundary, reused != 0);
    } catch (...) { // the Engine has not taken the request yet, so it is refused rather than failed
        if (!recover_after_any_error()) { throw; }
        out.refusal = std::current_exception();
        return out;
    }
    hits_ += reused != 0 ? 1U : 0U;
    reused_ += source.reused_tokens;
    CUDA_CHECK(cudaMemsetAsync(counts_.p, 0, static_cast<std::size_t>(vocab_) * 4, stream_));
    sequence_.emplace();
    sequence_->begin   = {static_cast<std::uint32_t>(base.tokens.size()), source.reused_tokens, source.reuse_path};
    sequence_->options = base.options;
    const auto& drawn  = base.options.sampling;
    sequence_->penalized        = drawn.presence_penalty != 0.0F || drawn.frequency_penalty != 0.0F;
    sequence_->drafted.backend  = drafter_ ? SpeculativeBackend::DFlash2 : SpeculativeBackend::None;
    sequence_->drafted.enabled  = drafter_ != nullptr;
    sequence_->drafted.draft_window = drafter_ ? static_cast<std::uint32_t>(dfly::kMaxDrafts) : 0U;
    if (drafter_) { sequence_->drafted.accepted_per_position.resize(dfly::kMaxDrafts); }
    if (drafter_ && fixed_drafts_ == 0) { sequence_->policy.emplace(costs_); }
    if (drafter_ && sequence_->penalized && notice_) {
        notice_("Hy4.1 Flash drafts nothing for a request with a presence or frequency penalty");
    }
    ++epoch_;
    binding_ = true;
    out.reserved = true;
    return out;
}

ContextProgress EngineProgram::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress out;
    out.complete = true;
    if (!binding_) { return out; }
    binding_     = false;
    out.advanced = true;
    if (cancellation.requested()) {
        release();
        return out;
    }
    out.published = true;
    out.sequence  = SequenceHandle{epoch_};
    return out;
}

EngineProgram::Sequence& EngineProgram::bound(SequenceHandle sequence) {
    if (!sequence_ || sequence.epoch != epoch_) { throw std::logic_error("hy4_flash: a stale sequence handle"); }
    return *sequence_;
}

runtime::ResourceReservation EngineProgram::reserve_units(std::span<const ExecutionUnit> units) {
    // The state holds max_context from the start, so only a stale handle is refused.
    runtime::ResourceReservation out;
    out.reserved = sequence_ && std::all_of(units.begin(), units.end(), [&](const auto& u) { return u.sequence.epoch == epoch_; });
    return out;
}

ops::SamplingConfig EngineProgram::sampling_config() const {
    const auto& s = sequence_->options.sampling;
    ops::SamplingConfig config;
    config.temperature       = s.temperature;
    config.top_k             = s.top_k;
    config.top_p             = s.top_p;
    config.min_p             = s.min_p;
    config.presence_penalty  = s.presence_penalty;
    config.frequency_penalty = s.frequency_penalty;
    config.seed              = s.seed;
    // No truncation at all draws from the whole vocabulary; any other row keeps the sampler's 20 candidates and takes the
    // one its position's noise favours. Both noises are keyed by position and token, so a drafter can use the same.
    config.full_vocabulary = full_vocabulary(sequence_->options);
    config.gumbel_max      = s.temperature > 0.0F && !config.full_vocabulary;
    return config;
}

std::vector<TokenId> EngineProgram::propose(std::int32_t most) {
    Sequence& s = *sequence_;
    if (!drafter_ || s.penalized || !s.source) { return {}; } // no source: the first step after a prompt
    if (s.policy && !s.policy->drafting()) {
        s.policy->finished(-1, {});
        return {};
    }
    const std::int32_t width = std::min(fixed_drafts_ == 0 ? dfly::kMaxDrafts : fixed_drafts_, most);
    if (width < 1) { return {}; }
    auto* host  = static_cast<Round*>(staged_.data());
    host->draft = sampling_config();
    auto block  = drafter_->draft(s.last, *s.source, width, &static_cast<Round*>(staged_.device_data())->draft, host->draft.full_vocabulary, stream_);
    if (s.policy) { block.tokens.resize(static_cast<std::size_t>(s.policy->length(block.confidence))); }
    s.drafting = true;
    return std::move(block.tokens);
}

std::uint64_t EngineProgram::fill_masks(std::vector<TokenId>& drafts, runtime::TokenMaskProvider* masks) {
    if (masks == nullptr || !masks->constrained(0)) { return 0; }
    const auto width = static_cast<std::size_t>(mask_words_);
    const std::span<std::uint32_t> words(reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(staged_.data()) + Round::kMasks),
                                         width * (drafts.size() + 1));
    const std::uint64_t dead = masks->fill(0, drafts, words);
    masks->uploaded(0, words.size_bytes());
    for (std::size_t i = 0; i < drafts.size(); ++i) {
        const auto token = static_cast<std::size_t>(drafts[i]);
        if ((words[i * width + token / 32] >> (token % 32) & 1U) == 0) { drafts.resize(i); }
    }
    return dead;
}

DrawnTokens EngineProgram::draw(const Tensor& hidden, std::int32_t first, std::int32_t position, std::span<const TokenId> drafts,
                                runtime::TokenMaskProvider* masks, std::uint64_t dead, runtime::ExecutionTimingRecorder& timing) {
    const auto rows     = static_cast<std::int32_t>(drafts.size()) + 1;
    const Tensor logits = program_.logits(hidden, first, rows);
    auto* host          = static_cast<Round*>(staged_.data());
    auto* on_device     = static_cast<Round*>(staged_.device_data());
    auto* device_masks  = reinterpret_cast<std::uint32_t*>(static_cast<std::byte*>(staged_.device_data()) + Round::kMasks);
    ops::SamplingConfig config = sampling_config();
    // sample() counts the token it draws. A penalized round has one draw, which is the accepted token, except on a
    // terminal round, after which the counts are cleared.
    if (sequence_->penalized) { config.token_counts = static_cast<std::int32_t*>(counts_.p); }
    if (masks != nullptr) {
        const auto ban               = masks->reasoning_ban(0);
        config.reasoning_close       = ban.close;
        config.reasoning_ends[0]     = ban.ends[0];
        config.reasoning_ends[1]     = ban.ends[1];
        config.reasoning_withheld    = ban.withheld;
        const auto forbidden         = masks->forbidden_token(0);
        config.forbidden_token       = forbidden.token;
        config.forbidden_until_token = forbidden.until_token;
    }
    const bool constrained = masks != nullptr && masks->constrained(0);
    for (std::int32_t r = 0; r < rows; ++r) {
        config.nonfinite = &on_device->nonfinite[r];
        if (constrained) { config.mask = {device_masks + static_cast<std::ptrdiff_t>(r) * mask_words_, mask_words_}; }
        host->configs[r]   = config;
        host->positions[r] = position + r;
        host->nonfinite[r] = 0;
    }
    sampling_.reset();
    Tensor tokens(&on_device->tokens[0], DType::I32, {rows});
    const Tensor positions(&on_device->positions[0], DType::I32, {rows});
    ops::sample(logits, tokens, vocab_, &on_device->configs[0], positions, ops::kSamplePurposeDecode, sampling_, stream_,
                config.full_vocabulary);
    timing.begin_wait();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    timing.end_wait();
    if (runtime::testing::take_nonfinite_fault()) { host->nonfinite[0] = 1; }
    // A row counts only when every draft before it was drawn. One that fails is left to the next round, whose first row
    // it is: what was drawn before it is given out first, as without drafts.
    DrawnTokens out;
    std::int32_t whole = 0; // rows before the first that failed
    for (std::int32_t r = 0; r < rows; ++r, ++whole) {
        const auto failure = host->nonfinite[r] != 0     ? runtime::PendingRowFailure::NonFiniteLogits
                             : (dead >> r & 1U) != 0 ? runtime::PendingRowFailure::ConstraintDeadEnd
                                                     : runtime::PendingRowFailure::None;
        if (failure != runtime::PendingRowFailure::None) {
            if (r == 0) { out.failure = failure; }
            break;
        }
    }
    out.round = dfly::read_round({host->tokens, static_cast<std::size_t>(whole)}, drafts);
    out.count = out.round.drawn;
    std::copy_n(host->tokens, out.count, out.tokens.begin());
    return out;
}

void EngineProgram::drop_rows() noexcept {
    try {
        program_.commit(0);
    } catch (...) { program_.forget(); } // nothing after the prompt is ever kept; this drops the prompt too
}

PrefillProgress EngineProgram::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed,
                                               runtime::TokenMaskProvider* masks) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
    const auto start = Clock::now();
    Sequence& s      = bound(sequence);
    const auto result = program_.read_pass();
    const auto n      = result.hidden.ne[1];
    PrefillProgress out;
    out.summary                 = s.begin;
    out.processed_prompt_tokens = static_cast<std::uint32_t>(n);
    out.complete                = program_.unread() == 0;
    if (!out.complete) {
        timing.begin_wait();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        timing.end_wait();
        s.prefill_seconds += since(start);
        out.timing = timing.finish();
        return out;
    }
    std::vector<TokenId> none;
    const std::uint64_t dead = fill_masks(none, masks);
    const DrawnTokens drawn  = draw(result.hidden, n - 1, program_.length() - 1, none, masks, dead, timing);
    s.prefill_seconds += since(start);
    out.timing = timing.finish();
    out.pending.emplace(sequence, drawn, false, out.timing);
    return out;
}

PendingBatch EngineProgram::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                                   runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
    const auto start = Clock::now();
    if (sequences.size() != 1 || budgets.size() != 1) { throw std::logic_error("hy4_flash: a round decodes one sequence"); }
    Sequence& s       = bound(sequences.front());
    // A round never draws more tokens than are left, of the reply or of the thinking, nor drafts past the context's end.
    const auto left  = static_cast<std::int32_t>(std::min<std::uint32_t>(budgets.front().generated_tokens_remaining, kRows)) - 1;
    const bool room  = program_.length() + kRows <= static_cast<std::int32_t>(program_.options().max_context);
    s.drafting       = false;
    auto drafts      = propose(room ? left : 0);
    const auto dead  = fill_masks(drafts, masks);
    std::vector<TokenId> rows{s.last};
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    s.source.reset(); // the pass overwrites what it names
    pass_                   = program_.decode(rows);
    const DrawnTokens drawn = draw(pass_.hidden, 0, program_.length(), drafts, masks, dead, timing);
    if (s.drafting) {
        const auto verified = static_cast<std::int32_t>(drafts.size());
        if (s.policy) { s.policy->finished(verified, drawn.round); }
        // As upstream counts DFlash2: a round that verified nothing is a fallback step, and a draft the target drew itself is
        // accepted even when the reply ends before it.
        ++(verified != 0 ? s.drafted.rounds : s.drafted.fallback_steps);
        s.drafted.drafted_tokens += static_cast<std::uint64_t>(verified);
        s.drafted.accepted_tokens += static_cast<std::uint64_t>(drawn.round.matched);
        for (std::int32_t i = 0; i < drawn.round.matched; ++i) { ++s.drafted.accepted_per_position[static_cast<std::size_t>(i)]; }
    } else if (drafter_) {
        ++s.drafted.fallback_steps;
    }
    s.decode_seconds += since(start);
    return {sequences.front(), drawn, true, timing.finish()};
}

runtime::ExecutionTiming EngineProgram::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                             std::span<const TokenId> tokens, std::uint32_t row_stride,
                                                             std::span<const std::optional<std::uint32_t>>,
                                                             runtime::ExecutionTiming* failed) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
    if (sequences.size() != 1 || tokens.empty() || tokens.size() != row_stride) {
        throw std::logic_error("hy4_flash: forced tokens belong to one sequence");
    }
    Sequence& s = bound(sequences.front());
    // The last accepted token runs first; the final forced one waits for the next round, like a sampled one.
    std::vector<TokenId> run{s.last};
    run.insert(run.end(), tokens.begin(), tokens.end() - 1);
    for (std::size_t at = 0; at < run.size();) {
        const std::size_t n = std::min<std::size_t>(execution::kMaxVerifyRows, run.size() - at);
        s.source.reset();
        pass_ = program_.decode(std::span<const TokenId>(run).subspan(at, n));
        program_.commit(static_cast<std::int32_t>(n));
        if (drafter_) { s.source = dfly::draft_source(program_.state(), pass_, static_cast<std::int32_t>(n)); }
        at += n;
    }
    if (s.penalized) {
        for (const TokenId token : tokens) { count(token); }
    }
    s.last = tokens.back();
    return timing.finish();
}

// The penalties count forced output as they count drawn output.
void EngineProgram::count(TokenId token) {
    const std::size_t byte = static_cast<std::size_t>(token) * 4;
    std::int32_t value     = 0;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    counts_.copy_to_host(&value, 4, byte, nullptr);
    ++value;
    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(counts_.p) + byte, &value, 4, cudaMemcpyHostToDevice));
}

CommitResult EngineProgram::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                   runtime::CommitObservation, runtime::ExecutionTiming* failed) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
    Sequence& s = bound(pending.sequence());
    if (decisions.size() != 1 || decisions[0].accepted_tokens > static_cast<std::uint32_t>(pending.row_counts()[0])) {
        throw std::logic_error("hy4_flash: a round has one decision over its own tokens");
    }
    const auto& d = decisions[0];
    CommitResult out;
    out.row_count       = 1;
    out.rows[0].timings = timings();
    if (d.failed || d.cancelled) {
        // Logits that are not numbers may come from the state: nothing of this conversation is trusted again.
        if (pending.row_failure(0) == runtime::PendingRowFailure::NonFiniteLogits) { program_.forget(); }
        out.rows[0].disposition =
            d.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
        if (pending.provisional()) { drop_rows(); }
        out.rows[0].speculative = s.drafted;
        out.rows[0].speculative_counters = {s.drafted.rounds, s.drafted.drafted_tokens, s.drafted.accepted_tokens, s.drafted.fallback_steps};
        release();
    } else {
        const auto taken = static_cast<std::int32_t>(d.accepted_tokens);
        // Row 0 is the token before these, and each later row the one before its own draw: as many rows as tokens.
        if (pending.provisional()) {
            program_.commit(taken);
            if (drafter_ && taken != 0 && !d.terminal) { s.source = dfly::draft_source(program_.state(), pass_, taken); }
        }
        if (taken != 0) { s.last = pending.tokens()[d.accepted_tokens - 1]; }
        out.rows[0].speculative_counters = {s.drafted.rounds, s.drafted.drafted_tokens, s.drafted.accepted_tokens, s.drafted.fallback_steps};
        out.rows[0].disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
    }
    out.timing = timing.finish();
    return out;
}

DiscardResult EngineProgram::abort_pending(PendingBatch&& pending) noexcept {
    if (pending.provisional()) { drop_rows(); }
    return {runtime::ConsumeStatus::Consumed, pending.row_count()};
}

GenerationTimings EngineProgram::timings() const noexcept {
    GenerationTimings out;
    out.prefill_seconds      = sequence_->prefill_seconds;
    out.decode_seconds       = sequence_->decode_seconds;
    out.decode_share_seconds = sequence_->decode_seconds;
    return out;
}

FinishResult EngineProgram::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    if (!sequence_ || sequence.epoch != epoch_) { return out; }
    out.timings     = timings();
    out.speculative = std::move(sequence_->drafted);
    out.status      = runtime::ConsumeStatus::Consumed;
    release();
    return out;
}

void EngineProgram::release() noexcept {
    // A prompt that may not take over an earlier one is not kept for a later one either.
    if (sequence_ && sequence_->options.allow_prefix_reuse) { program_.end_sequence(); }
    if (sequence_ && !sequence_->options.allow_prefix_reuse) { program_.forget(); }
    sequence_.reset();
    binding_ = false;
}

ScoreResult EngineProgram::causal_score(EnginePrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    if (!scorer_) { throw std::logic_error("hy4_flash: this Program was not built for scoring"); }
    if (sequence_ || binding_) { throw std::logic_error("hy4_flash: scoring needs an idle Program"); }
    if (!prompt) { throw std::invalid_argument("hy4_flash: an empty prepared prompt"); }
    const auto data = std::move(prompt).take();
    const std::span<const TokenId> tokens(data->token_ids);
    if (tokens.size() > program_.options().max_context) { throw std::invalid_argument("hy4_flash: the window exceeds max_context"); }
    scorer_->begin(tokens, first_target, options);
    try {
        (void)program_.begin_prompt(tokens.first(tokens.size() - 1), 0, false); // nothing follows the last token
        while (program_.unread() > 0) {
            const std::int32_t start = program_.length();
            scorer_->add(program_.read_pass().hidden, start, stream_);
        }
        ScoreResult out = scorer_->finish();
        program_.end_sequence();
        program_.forget_all();
        return out;
    } catch (...) {
        (void)recover_after_any_error(); // a device that failed fails the next window too
        throw;
    }
}

void EngineProgram::warm() {
    std::vector<TokenId> tokens(std::min(program_.options().prefill_chunk, program_.options().max_context));
    const std::uint32_t ordinary = std::min<std::uint32_t>(static_cast<std::uint32_t>(vocab_), 100000U);
    for (std::size_t i = 0; i < tokens.size(); ++i) { tokens[i] = static_cast<TokenId>((i * 7919U + 11U) % ordinary); }
    (void)program_.begin_prompt(tokens, 0, false);
    while (program_.unread() > 0) { (void)program_.read_pass(); }
    if (drafter_ && program_.length() < static_cast<std::int32_t>(program_.options().max_context)) {
        const ops::SamplingConfig greedy;
        static_cast<Round*>(staged_.data())->draft = greedy;
        const auto pass = program_.decode(std::span<const TokenId>(tokens).first(1));
        program_.commit(1);
        (void)drafter_->draft(tokens[1], dfly::draft_source(program_.state(), pass, 1), dfly::kMaxDrafts,
                              &static_cast<Round*>(staged_.device_data())->draft, false, stream_);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    program_.end_sequence();
    program_.forget_all();
}

bool EngineProgram::recover_after_any_error() noexcept {
    if (!recover_after_failure()) { return false; }
    program_.forget_all();
    return true;
}

bool EngineProgram::recover_after_failure() noexcept {
    if (!program_.recover()) { return false; }
    release();
    return true;
}

HybridPrefixCacheStats EngineProgram::hybrid_stats() const noexcept {
    HybridPrefixCacheStats out;
    const auto& c = program_.conversations();
    for (std::uint32_t i = 0; i < c.size(); ++i) { out.snapshots += c.used_checkpoints(i); }
    out.snapshot_hits = hits_;
    out.reused_tokens = reused_;
    return out;
}

MemoryUsage EngineProgram::memory_usage() const noexcept {
    MemoryUsage out;
    out.device          = device_usage(plan_);
    out.device.reserved = reserved_;
    return out;
}

MemorySummary EngineProgram::memory_summary() const noexcept {
    MemorySummary out;
    out.max_context                  = program_.options().max_context;
    out.kv_capacity                  = program_.options().max_context * program_.options().conversations;
    report(plan_, out);
    out.workspace_logical_peak_bytes = program_.peak_workspace();
    return out;
}

PhysicalUsageSnapshot EngineProgram::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.occupied.state_slots = sequence_ ? 1 : 0;
    out.capacity.state_slots = 1;
    return out;
}

} // namespace infernix::models::hy4_flash
