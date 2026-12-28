#include "models/hy4_flash/frontend/output_session.h"

#include "models/output_text.h"
#include "models/qwen3_5/frontend/reasoning_loop.h"
#include "runtime/contract/execution.h"
#include "text/grammar.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {

// The repeated-text measures and their thresholds are model-independent.
namespace loops = models::qwen3_5;

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!values_.empty() && values_.back().channel == channel) {
        values_.back().text.append(text);
    } else {
        values_.push_back(OutputDelta{channel, std::string(text)});
    }
}

class OutputSession::Impl {
public:
    enum class Phase : std::uint8_t { Reasoning, Content };

    // One channel's text that is not published yet: an incomplete character, and the end that could
    // start a stop string.
    struct Channel {
        std::string bytes;
        std::string held;
    };

    struct State {
        Phase phase = Phase::Content;
        Channel reasoning;
        Channel content;
        ToolCallParser calls;
        bool opened_content             = false;
        bool terminal                   = false;
        bool control_pending            = false;
        bool applied                    = false; // the thinking budget's close was injected
        std::uint32_t reasoning_tokens  = 0;
        std::uint32_t thinking_tokens   = 0; // model-origin ones
        std::uint32_t injected_tokens   = 0;
        // Reasoning-loop guard: the round's words, a word cut by the last token, the recent text.
        std::string loop_partial;
        std::string loop_tail;
        std::vector<std::uint64_t> loop_round;
        std::uint32_t loop_next_check = loops::kLoopCheckTokens;
        std::uint32_t loop_tokens     = 0; // where it fired; 0: it has not
        float loop_coverage           = 0.0F;
        // Content guard.
        std::string content_tail;
        std::uint32_t content_tokens     = 0;
        std::uint32_t content_next_check = loops::kLoopCheckTokens;
        std::optional<std::string> matched_stop;
    };

    Settings s;
    State committed;
    State preview;
    std::vector<std::uint64_t> loop_words; // of the committed reasoning, outside the state copied per round
    bool preview_ready = false;
    PublishedOutput preview_output;

    explicit Impl(Settings settings) : s(std::move(settings)) {
        if (!s.tokenizer) { throw std::invalid_argument("hy4_flash output session: the tokenizer is required"); }
        if (s.thinking.budget && *s.thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        if (s.output.raw) {
            if (s.thinking.loop != ReasoningLoopAction::Off || s.thinking.content_guard != ReasoningLoopAction::Off) {
                throw std::invalid_argument("the reasoning-loop and content guards are not available with raw output");
            }
            s.tools = nullptr;
        }
        // A grammar may require long runs inside structured data.
        if (s.content_constrained) { s.thinking.content_guard = ReasoningLoopAction::Off; }
        committed.phase = s.opens_reasoning && !s.output.raw ? Phase::Reasoning : Phase::Content;
    }

    [[nodiscard]] bool stops(TokenId token) const {
        return std::find(s.policy.token_ids.begin(), s.policy.token_ids.end(), token) != s.policy.token_ids.end();
    }

    static Channel& channel_of(State& state, OutputChannel channel) {
        return channel == OutputChannel::Reasoning ? state.reasoning : state.content;
    }

    // Adds text to a channel and publishes what no stop string can still claim. False when a stop
    // string completed: the text before it is published and the rest dropped.
    bool feed_text(State& state, OutputChannel channel, std::string_view text) {
        std::string& held = channel_of(state, channel).held;
        held += text;
        const StopString* stop = nullptr;
        std::size_t start      = std::string::npos;
        for (const StopString& candidate : s.policy.strings) {
            if (candidate.channel != channel || candidate.text.empty()) { continue; }
            const std::size_t at = held.find(candidate.text);
            if (at < start) {
                start = at;
                stop  = &candidate;
            }
        }
        if (stop != nullptr) {
            preview_output.append(channel, std::string_view(held).substr(0, start));
            held.clear();
            state.matched_stop = stop->text;
            return false;
        }
        const std::size_t safe = held.size() - stop_hold_size(held, channel, s.policy);
        preview_output.append(channel, std::string_view(held).substr(0, safe));
        held.erase(0, safe);
        return true;
    }

    bool feed_bytes(State& state, OutputChannel channel, std::string_view bytes) {
        std::string& pending = channel_of(state, channel).bytes;
        pending += bytes;
        return feed_text(state, channel, consume_generated_utf8(pending));
    }

    // The channel ends here: nothing can complete its character or a stop string's start.
    bool close_channel(State& state, OutputChannel channel) {
        Channel& open = channel_of(state, channel);
        if (!open.bytes.empty()) {
            open.bytes.clear();
            if (!feed_text(state, channel, kUtf8Replacement)) { return false; }
        }
        preview_output.append(channel, open.held);
        open.held.clear();
        return true;
    }

    // Moves the parser's output on: markup it returned as text is content like any other.
    bool take_parsed(State& state, ToolCallParser::Output parsed) {
        for (ToolCallDelta& delta : parsed.deltas) { preview_output.tool_calls().push_back(std::move(delta)); }
        return parsed.content.empty() || feed_bytes(state, OutputChannel::Content, parsed.content);
    }

    [[nodiscard]] double loop_coverage(const State& state) const {
        if (loops::periodic_tail(state.loop_tail)) { return 1.0; }
        const std::size_t keep = loops::kLoopHistoryWords - std::min(loops::kLoopHistoryWords, state.loop_round.size());
        std::vector<std::uint64_t> words(loop_words.end() - static_cast<std::ptrdiff_t>(std::min(keep, loop_words.size())),
                                         loop_words.end());
        words.insert(words.end(), state.loop_round.begin(), state.loop_round.end());
        return loops::repeated_passage_coverage(words);
    }

    // Whether the open reasoning repeats itself, asked once per kLoopCheckTokens tokens at a round's end.
    [[nodiscard]] bool reasoning_loops(State& state) const {
        if (s.thinking.loop == ReasoningLoopAction::Off || state.phase != Phase::Reasoning || state.loop_tokens != 0 ||
            state.thinking_tokens < state.loop_next_check) {
            return false;
        }
        state.loop_next_check  = (state.thinking_tokens / loops::kLoopCheckTokens + 1) * loops::kLoopCheckTokens;
        const double coverage = loop_coverage(state);
        if (coverage < loops::kLoopCoverage) { return false; }
        state.loop_tokens   = state.thinking_tokens;
        state.loop_coverage = static_cast<float>(coverage);
        return true;
    }

    // The same for an answer that trails off in one character or a short period.
    [[nodiscard]] bool content_loops(State& state) const {
        if (s.thinking.content_guard == ReasoningLoopAction::Off || state.content_tokens < state.content_next_check) {
            return false;
        }
        state.content_next_check = (state.content_tokens / loops::kLoopCheckTokens + 1) * loops::kLoopCheckTokens;
        return loops::trailing_run(state.content_tail) >= loops::kContentRunChars ||
               loops::periodic_tail(state.content_tail);
    }

    // The committed round's words join the bounded history, which ends with the reasoning.
    void commit_loop_words() {
        if (s.thinking.loop == ReasoningLoopAction::Off) { return; }
        if (committed.phase != Phase::Reasoning || committed.loop_tokens != 0) {
            loop_words.clear();
            committed.loop_tail.clear();
        } else {
            loop_words.insert(loop_words.end(), committed.loop_round.begin(), committed.loop_round.end());
            if (loop_words.size() > 2 * loops::kLoopHistoryWords) {
                loop_words.erase(loop_words.begin(),
                                 loop_words.end() - static_cast<std::ptrdiff_t>(loops::kLoopHistoryWords));
            }
        }
        committed.loop_round.clear();
    }

    // One ordinary step of the turn; false when a stop string ended it.
    bool advance(State& state, TokenId token) {
        const ControlTokens& c             = s.controls;
        const text::DecodedTokenView piece = s.tokenizer->decoded_token(token);
        const std::string_view bytes       = piece.bytes;
        if (s.output.raw) { return feed_bytes(state, OutputChannel::Content, bytes); }
        const bool dropped = piece.special && !s.output.preserve_special_tokens;

        if (state.phase == Phase::Reasoning) {
            if (token == c.end_think) {
                state.phase = Phase::Content;
                return close_channel(state, OutputChannel::Reasoning);
            }
            ++state.reasoning_tokens;
            ++state.thinking_tokens;
            if (s.thinking.budget && !state.applied && state.thinking_tokens > *s.thinking.budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
            // Before what is not shown is left out: a reply can also run away in tokens nobody sees.
            if (s.thinking.loop != ReasoningLoopAction::Off && state.loop_tokens == 0) {
                loops::append_words(bytes, state.loop_partial, state.loop_round);
                loops::append_tail(bytes, state.loop_tail);
            }
            if (token == c.begin_think || dropped) { return true; }
            return feed_bytes(state, OutputChannel::Reasoning, bytes);
        }

        if (s.tools != nullptr && (state.calls.active() || ToolCallParser::opens(c, token))) {
            if (!state.calls.active() && !close_channel(state, OutputChannel::Content)) { return false; }
            if (!state.calls.in_call() && (dropped || token == c.end_think)) { return true; }
            ToolCallParser::Output parsed;
            const bool marker = token >= 0 && s.tokenizer->find_added_token(bytes) != nullptr &&
                                s.tokenizer->find_added_token(bytes)->id == token;
            state.calls.feed(c, *s.tools, token, marker, bytes, parsed);
            return take_parsed(state, std::move(parsed));
        }
        if (s.thinking.content_guard != ReasoningLoopAction::Off) {
            ++state.content_tokens;
            loops::append_tail(bytes, state.content_tail);
        }
        if (token == c.end_think || dropped) { return true; }
        state.opened_content = true;
        return feed_bytes(state, OutputChannel::Content, bytes);
    }

    // The turn's end: what the open call and the held text come to.
    void finish(State& state, bool truncated) {
        if (close_channel(state, OutputChannel::Reasoning) && s.tools != nullptr) {
            ToolCallParser::Output parsed;
            state.calls.finish(truncated, parsed);
            (void)take_parsed(state, std::move(parsed));
        }
        if (!state.matched_stop) { (void)close_channel(state, OutputChannel::Content); }
        state.terminal = true;
    }

    void begin() {
        if (committed.terminal) { throw std::logic_error("output session is already terminal"); }
        if (preview_ready) { throw std::logic_error("output session already has a preview"); }
        preview = committed;
        preview_output.clear();
    }

    void accept_grammar(std::span<const TokenId> tokens) const {
        if (!s.grammar) { return; }
        try {
            s.grammar->accept(tokens);
        } catch (const std::exception& error) {
            s.grammar->discard();
            throw runtime::RequestOutputError(std::string("constrained output: ") + error.what());
        }
    }
};

OutputSession::OutputSession() noexcept = default;
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>(std::move(settings))) {}
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) { throw std::invalid_argument("cannot preview an empty generated-token round"); }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit && limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    m.begin();
    Impl::State& state  = m.preview;
    const auto complete = [&](std::size_t count, FinishReason reason,
                              runtime::ContinuationAction continuation = runtime::ContinuationAction::Decode) {
        m.accept_grammar(tokens.first(count));
        m.preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(count),
                                       .finish_reason   = reason,
                                       .continuation    = continuation};
    };

    const std::optional<std::uint32_t> budget = m.s.thinking.budget;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token = tokens[index];
        if (m.s.tokenizer->is_valid_token(token) == false) {
            throw std::invalid_argument("generated token is outside the vocabulary");
        }
        if (m.stops(token)) {
            const bool reasoning = state.phase == Impl::Phase::Reasoning;
            m.finish(state, false);
            if (m.s.policy.publish_stop_token && !state.matched_stop) {
                m.preview_output.append(reasoning ? OutputChannel::Reasoning : OutputChannel::Content,
                                        m.s.tokenizer->decoded_token(token).bytes);
            }
            return complete(index + 1, state.matched_stop ? FinishReason::StopString : FinishReason::StopToken);
        }
        if (!m.advance(state, token)) {
            state.terminal = true;
            return complete(index + 1, FinishReason::StopString);
        }
        // After every token, not once a round: a reply ends, and its thinking closes, where they do without drafts.
        const std::size_t count = index + 1;
        if (count == total_budget_remaining) {
            m.finish(state, true);
            return complete(count, state.matched_stop ? FinishReason::StopString : limit_reason);
        }
        const bool spent = budget && !state.applied && state.phase == Impl::Phase::Reasoning && state.thinking_tokens == *budget;
        if (spent || m.reasoning_loops(state)) {
            const std::size_t control = m.s.thinking_control ? m.s.thinking_control->size() : 0;
            const bool conclude       = spent || m.s.thinking.loop == ReasoningLoopAction::Conclude;
            if (!conclude || control == 0 || total_budget_remaining - count < control + 1U) {
                m.finish(state, true);
                return complete(count, FinishReason::OutputLimit);
            }
            // The channel ends with this token, as before the model's own </think>: here a stop string can still end the reply.
            if (!m.close_channel(state, OutputChannel::Reasoning)) {
                state.terminal = true;
                return complete(count, FinishReason::StopString);
            }
            state.control_pending = true;
            return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
        }
        if (m.content_loops(state)) {
            m.finish(state, true);
            return complete(count, FinishReason::OutputLimit);
        }
    }
    return complete(tokens.size(), FinishReason::None);
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr) { return total_budget_remaining; }
    const Impl::State& state = impl_->committed;
    if (state.control_pending) { return 0; }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || state.applied || state.phase != Impl::Phase::Reasoning) { return total_budget_remaining; }
    return std::min(total_budget_remaining, *budget - std::min(*budget, state.thinking_tokens));
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->committed.control_pending || !impl_->s.thinking_control) { return {}; }
    return *impl_->s.thinking_control;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m                                 = *impl_;
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || !std::equal(tokens.begin(), tokens.end(), expected.begin(), expected.end())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    m.begin();
    m.accept_grammar(tokens);
    // The injected message steers the model and is not shown; preview_model() has closed the channel.
    m.preview.phase           = Impl::Phase::Content;
    m.preview.control_pending = false;
    m.preview.applied         = true;
    m.preview.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    m.preview_ready           = true;
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || impl_->committed.phase != Impl::Phase::Reasoning || effective_output_tokens <= *budget) { return; }
    const std::uint64_t control = impl_->s.thinking_control ? impl_->s.thinking_control->size() : 0;
    if (effective_output_tokens < std::uint64_t{*budget} + control + 1U) {
        throw std::invalid_argument("effective output capacity after the thinking budget must fit the complete "
                                    "control suffix and one post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString || reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->begin();
    impl_->finish(impl_->preview, true);
    impl_->preview.matched_stop.reset();
    impl_->preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) {
        throw std::logic_error("hy4_flash output session: commit_preview without a preview");
    }
    Impl& m = *impl_;
    std::swap(m.committed, m.preview);
    m.commit_loop_words();
    m.preview_ready = false;
    if (m.s.grammar) { m.s.grammar->confirm(); }
    return std::exchange(m.preview_output, {});
}

void OutputSession::discard_preview() {
    if (impl_ == nullptr) { return; }
    if (impl_->s.grammar) { impl_->s.grammar->discard(); }
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

bool OutputSession::constrained() const noexcept { return impl_ != nullptr && impl_->s.grammar != nullptr; }

// Once the budget or the loop guard has closed the reasoning, the model may not open it again: this vocabulary's <think> is
// an ordinary token, so it would be shown, and the thought behind it as the answer.
runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (impl_ == nullptr) { return {}; }
    const Impl::State& state = impl_->committed;
    if (state.terminal || !state.applied || state.phase == Impl::Phase::Reasoning) { return {}; }
    const TokenId open = impl_->s.controls.begin_think;
    return {.close = open, .ends = {open, -1}, .withheld = -1};
}

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (constrained()) { impl_->s.grammar->observe(timings, prepare_seconds); }
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (constrained()) { impl_->s.grammar->uploaded(bytes); }
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->s.grammar->observation();
    const Impl::State& state     = impl_->committed;
    result.branch = state.calls.diagnostics().marker_seen ? ConstraintOutputBranch::Tools
                    : state.opened_content                ? ConstraintOutputBranch::Content
                                                          : ConstraintOutputBranch::Undecided;
    return result;
}

std::uint64_t OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->s.grammar->masks(drafts, words);
}

bool OutputSession::constraint_pending() const noexcept { return constrained() && impl_->s.grammar->pending(); }

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return constrained() ? impl_->s.grammar->failure() : std::exception_ptr{};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ == nullptr ? std::vector<GeneratedToolCall>{} : impl_->committed.calls.take_calls();
}

bool OutputSession::has_tool_calls() const noexcept {
    return impl_ != nullptr && !impl_->committed.calls.calls().empty();
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ == nullptr ? ToolCallParseDiagnostics{} : impl_->committed.calls.diagnostics();
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ == nullptr ? 0 : impl_->committed.reasoning_tokens;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    ThinkingBudgetStats stats;
    if (impl_ == nullptr) { return stats; }
    stats.configured_budget     = impl_->s.thinking.budget;
    stats.model_thinking_tokens = impl_->committed.thinking_tokens;
    stats.injected_tokens       = impl_->committed.injected_tokens;
    stats.applied               = impl_->committed.applied;
    stats.loop_detected         = impl_->committed.loop_tokens != 0;
    stats.loop_thinking_tokens  = impl_->committed.loop_tokens;
    stats.loop_coverage         = impl_->committed.loop_coverage;
    return stats;
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ == nullptr ? std::nullopt : impl_->committed.matched_stop;
}

} // namespace infernix::models::hy4_flash
