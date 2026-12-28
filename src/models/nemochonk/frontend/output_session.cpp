// infernix::models::nemochonk - the output session of one turn: the reasoning / content channels
// ([THINK]...[/THINK]), the EOS / stop-string / limit finishes, the thinking budget's injected
// close, and the Mistral tool calls ([TOOL_CALLS]name[ARGS]{json}) parsed out of the content.

#include "models/nemochonk/frontend/output_session.h"

#include "models/output_text.h"
#include "models/qwen3_5/frontend/reasoning_loop.h"
#include "runtime/contract/execution.h"
#include "text/grammar.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace infernix::models::nemochonk {

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) return;
    if (!values_.empty() && values_.back().channel == channel) {
        values_.back().text.append(text);
    } else {
        values_.push_back(OutputDelta{channel, std::string(text)});
    }
}

namespace {

// The longest prefix of `text` that ends at a complete UTF-8 sequence.
std::size_t utf8_complete(std::string_view text) {
    if (text.empty()) return 0;
    std::size_t back = 0;
    while (back < 3 && back < text.size() &&
           (static_cast<unsigned char>(text[text.size() - 1 - back]) & 0xC0) == 0x80) {
        ++back;
    }
    if (back >= text.size()) return 0;
    const unsigned char lead = static_cast<unsigned char>(text[text.size() - 1 - back]);
    std::size_t need = 1;
    if ((lead & 0x80) == 0) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    const std::size_t have = back + 1;
    return have >= need ? text.size() : text.size() - have;
}

std::size_t utf8_floor(std::string_view text, std::size_t limit) {
    return utf8_complete(text.substr(0, std::min(limit, text.size())));
}

// The Mistral v13+ tool-call form inside the content: `[TOOL_CALLS]` + function name +
// `[ARGS]` + a JSON object, repeated for parallel calls. The parser keeps every complete call it
// can read and reports whether the accumulated text ended at a call boundary.
constexpr std::string_view kCallsOpen = "[TOOL_CALLS]";
constexpr std::string_view kArgsOpen  = "[ARGS]";

enum class ParseResult { Complete, Incomplete, Malformed };

bool is_json_whitespace(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// The end of the JSON object starting at `begin` ('{'), or npos when unterminated. Braces and
// brackets inside strings are not structural.
std::size_t json_object_end(std::string_view text, std::size_t begin) {
    int depth      = 0;
    bool in_string = false;
    bool escaped   = false;
    for (std::size_t i = begin; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth == 0) { return i + 1; }
        }
    }
    return std::string_view::npos;
}

ParseResult parse_calls(std::string_view text, std::vector<GeneratedToolCall>& calls,
                        ToolCallParseDiagnostics& diagnostics) {
    calls.clear();
    if (text.empty()) { return ParseResult::Complete; }
    diagnostics.marker_seen = true;
    const auto fail = [&](ToolCallParseFallbackReason reason) {
        diagnostics.fallback_reason       = reason;
        diagnostics.structured_call_count = 0;
        calls.clear();
        return ParseResult::Malformed;
    };
    std::size_t pos = 0;
    while (pos < text.size()) {
        if (text.substr(pos, kCallsOpen.size()) != kCallsOpen) {
            return fail(ToolCallParseFallbackReason::MalformedStructure);
        }
        pos += kCallsOpen.size();
        const auto args_at = text.find(kArgsOpen, pos);
        if (args_at == std::string_view::npos) {
            diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
            return ParseResult::Incomplete;
        }
        const std::string_view name = text.substr(pos, args_at - pos);
        if (name.empty()) { return fail(ToolCallParseFallbackReason::InvalidToolName); }
        pos = args_at + kArgsOpen.size();
        if (pos >= text.size()) {
            diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
            return ParseResult::Incomplete;
        }
        if (text[pos] != '{') { return fail(ToolCallParseFallbackReason::MalformedStructure); }
        const std::size_t end = json_object_end(text, pos);
        if (end == std::string_view::npos) {
            diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
            return ParseResult::Incomplete;
        }
        const std::string_view json = text.substr(pos, end - pos);
        try {
            const auto parsed = nlohmann::ordered_json::parse(json);
            if (!parsed.is_object()) { return fail(ToolCallParseFallbackReason::MalformedStructure); }
        } catch (const nlohmann::json::exception&) {
            return fail(ToolCallParseFallbackReason::MalformedStructure);
        }
        calls.push_back(GeneratedToolCall{std::string(name), std::string(json)});
        pos = end;
        while (pos < text.size() && is_json_whitespace(text[pos])) { ++pos; }
    }
    diagnostics.structured_call_count = static_cast<std::uint32_t>(calls.size());
    return ParseResult::Complete;
}

}  // namespace

class OutputSession::Impl {
public:
    enum class Phase { Reasoning, Content, Calls, AfterCalls, Between };
    struct State {
        Phase phase = Phase::Content;
        bool terminal = false;
        bool control_pending = false;
        bool applied = false;
        bool spent = false;
        bool opened_content = false;
        bool opened_call = false;
        std::uint32_t reasoning_tokens = 0;
        std::uint32_t model_thinking_tokens = 0;
        std::uint32_t injected_tokens = 0;
        std::string reasoning;
        std::string content;
        std::string pending_reasoning_utf8;
        std::string pending_content_utf8;
        std::string calls_text;
        std::size_t published_reasoning = 0;
        std::size_t published_content = 0;
        std::vector<GeneratedToolCall> calls;
        ToolCallParseDiagnostics diagnostics;
        // The reasoning-loop guard (models/qwen3_5/frontend/reasoning_loop.h), over the turn's thinking tokens.
        std::string loop_partial;
        std::string loop_tail;
        std::uint32_t loop_next_check = qwen3_5::kLoopCheckTokens;
        std::uint32_t loop_tokens     = 0;
        float loop_coverage           = 0.0F;
    };

    Settings s;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    TokenId eos = 1;
    TokenId thinking_start = -1;
    TokenId thinking_end = -1;
    TokenId tool_calls = -1;
    State committed;
    State preview;
    std::vector<std::uint64_t> committed_loop_words;
    std::vector<std::uint64_t> preview_loop_words;
    PublishedOutput preview_output;
    bool preview_ready = false;
    FinishReason preview_finish = FinishReason::None;
    std::optional<std::string> preview_stop_string;
    std::optional<std::string> last_matched_stop;

    bool guarded(const State& state) const noexcept {
        return !s.output.raw && s.thinking.loop != ReasoningLoopAction::Off &&
               state.loop_tokens == 0 && !state.applied && !state.spent;
    }

    bool looping(State& state) const {
        if (state.loop_tokens != 0) { return true; }
        if (!guarded(state) || state.model_thinking_tokens < state.loop_next_check) { return false; }
        state.loop_next_check =
            (state.model_thinking_tokens / qwen3_5::kLoopCheckTokens + 1U) *
            qwen3_5::kLoopCheckTokens;
        double coverage = 1.0;
        if (!qwen3_5::periodic_tail(state.loop_tail)) {
            const std::size_t keep =
                qwen3_5::kLoopHistoryWords -
                std::min(qwen3_5::kLoopHistoryWords, preview_loop_words.size());
            std::vector<std::uint64_t> words(
                committed_loop_words.end() -
                    static_cast<std::ptrdiff_t>(std::min(keep, committed_loop_words.size())),
                committed_loop_words.end());
            words.insert(words.end(), preview_loop_words.begin(), preview_loop_words.end());
            coverage = qwen3_5::repeated_passage_coverage(words);
        }
        if (coverage < qwen3_5::kLoopCoverage) { return false; }
        state.loop_tokens   = state.model_thinking_tokens;
        state.loop_coverage = static_cast<float>(coverage);
        return true;
    }

    std::string raw_bytes(TokenId token) const {
        return std::string(tokenizer->decode_token_bytes(static_cast<int>(token), false));
    }
    bool stop_token(TokenId token) const {
        return std::find(s.policy.token_ids.begin(), s.policy.token_ids.end(), token) !=
               s.policy.token_ids.end();
    }

    // The safe publishable end of a channel: complete UTF-8, holding back only the suffix that
    // could still complete a stop string.
    std::size_t safe_len(const State& state, OutputChannel channel) const {
        const std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
        const std::size_t hold = stop_hold_size(text, channel, s.policy);
        return utf8_floor(text, text.size() - hold);
    }

    static void feed_channel_utf8(State& state, OutputChannel channel, std::string_view bytes) {
        std::string& pending =
            channel == OutputChannel::Reasoning ? state.pending_reasoning_utf8 : state.pending_content_utf8;
        std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
        pending.append(bytes);
        text.append(consume_generated_utf8(pending));
    }

    static void flush_channel_utf8(State& state, OutputChannel channel) {
        std::string& pending =
            channel == OutputChannel::Reasoning ? state.pending_reasoning_utf8 : state.pending_content_utf8;
        if (pending.empty()) return;
        std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
        pending.clear();
        text.append(kUtf8Replacement);
    }

    static void flush_pending_utf8(State& state) {
        flush_channel_utf8(state, OutputChannel::Reasoning);
        flush_channel_utf8(state, OutputChannel::Content);
    }

    struct Match {
        bool found = false;
        std::size_t start = 0;
        std::size_t end = 0;
        std::size_t order = 0;
        const StopString* stop = nullptr;
    };
    Match find_stop(const State& state, OutputChannel channel, std::size_t published) const {
        Match out;
        const std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
        for (std::size_t order = 0; order < s.policy.strings.size(); ++order) {
            const StopString& stop = s.policy.strings[order];
            if (stop.channel != channel || stop.text.empty()) continue;
            const std::size_t pos = text.find(stop.text, published);
            if (pos == std::string::npos) continue;
            if (!out.found || pos < out.start || (pos == out.start && order < out.order)) {
                out.found = true;
                out.start = pos;
                out.end = pos + stop.text.size();
                out.order = order;
                out.stop = &stop;
            }
        }
        return out;
    }

    void publish(State& state, PublishedOutput& output, OutputChannel channel, std::size_t safe) {
        std::size_t& published = channel == OutputChannel::Reasoning ? state.published_reasoning : state.published_content;
        const std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
        if (safe > published) {
            output.append(channel, std::string_view(text).substr(published, safe - published));
            published = safe;
        }
    }

    void terminalize(State& state) {
        state.terminal = true;
        state.phase = Phase::Between;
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
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    m.s = std::move(settings);
    m.tokenizer = m.s.tokenizer;
    if (!m.tokenizer) throw std::invalid_argument("nemochonk output session: the tokenizer is required");
    m.eos            = m.s.controls.eos;
    m.thinking_start = m.s.controls.begin_think;
    m.thinking_end   = m.s.controls.end_think;
    m.tool_calls     = m.s.controls.tool_calls;
    if (m.eos < 0 || m.thinking_start < 0 || m.thinking_end < 0 || m.tool_calls < 0) {
        throw std::invalid_argument("nemochonk output session: the control token ids are incomplete");
    }
    m.committed.phase = m.s.opens_reasoning ? Impl::Phase::Reasoning : Impl::Phase::Content;
}
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) throw std::logic_error("output session is empty");
    Impl& m = *impl_;
    if (m.committed.terminal) throw std::logic_error("output session is already terminal");
    if (m.preview_ready) throw std::logic_error("output session already has a preview");
    if (m.committed.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) throw std::invalid_argument("cannot preview an empty generated-token round");
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit && limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    m.preview = m.committed;
    Impl::State& state = m.preview;
    m.preview_loop_words.clear();
    m.preview_output.clear();
    m.preview_stop_string.reset();
    m.last_matched_stop.reset();
    const std::optional<std::uint32_t> budget = m.s.thinking.budget;

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation = runtime::ContinuationAction::Decode) {
        m.accept_grammar(tokens.first(count));
        m.preview_finish = reason;
        m.preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason, .continuation = continuation};
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        // EOS belongs to the model's default stop set. Honor the caller's policy just as we do
        // for the other model defaults: the benchmark's raw exact-token route disables them, while
        // ordinary generation includes them in Frontend::make_output_session.
        if ((token == m.eos && m.s.policy.include_model_defaults) || m.stop_token(token)) {
            if (state.phase == Impl::Phase::Calls) {
                const ParseResult parsed = parse_calls(state.calls_text, state.calls, state.diagnostics);
                if (parsed != ParseResult::Complete) {
                    state.calls.clear();
                    state.diagnostics.fallback_reason =
                        ToolCallParseFallbackReason::MalformedStructure;
                }
            }
            m.flush_pending_utf8(state);
            m.publish(state, m.preview_output, OutputChannel::Reasoning, state.reasoning.size());
            m.publish(state, m.preview_output, OutputChannel::Content, state.content.size());
            if (m.s.policy.publish_stop_token && state.phase != Impl::Phase::Calls) {
                std::string raw = m.raw_bytes(token);
                std::string valid = consume_generated_utf8(raw);
                if (!raw.empty()) { valid.append(kUtf8Replacement); }
                m.preview_output.append(state.phase == Impl::Phase::Reasoning ? OutputChannel::Reasoning
                                                                              : OutputChannel::Content,
                                        valid);
            }
            m.terminalize(state);
            return complete(count, FinishReason::StopToken);
        }
        if (token == m.thinking_end) {
            if (state.phase == Impl::Phase::Reasoning) {
                if (!state.loop_partial.empty()) {
                    qwen3_5::append_words(" ", state.loop_partial, m.preview_loop_words);
                }
                m.flush_channel_utf8(state, OutputChannel::Reasoning);
                m.publish(state, m.preview_output, OutputChannel::Reasoning,
                          m.safe_len(state, OutputChannel::Reasoning));
                if (budget && state.model_thinking_tokens >= *budget) { state.spent = true; }
                state.phase = Impl::Phase::Content;
            } else if (state.phase == Impl::Phase::Calls) {
                state.calls_text += m.raw_bytes(token);
            }
            // A stray close in the content is absorbed, as the reference parser does.
            continue;
        }
        if (token == m.thinking_start) {
            if (state.phase == Impl::Phase::Content) {
                m.flush_channel_utf8(state, OutputChannel::Content);
                m.publish(state, m.preview_output, OutputChannel::Content,
                          m.safe_len(state, OutputChannel::Content));
                state.phase = Impl::Phase::Reasoning;
                ++state.reasoning_tokens;
            } else if (state.phase == Impl::Phase::Reasoning) {
                ++state.reasoning_tokens; // a duplicate opener inside reasoning is absorbed
            } else {
                state.calls_text += m.raw_bytes(token);
            }
            continue;
        }
        const bool drop_special = !m.s.output.raw && !m.s.output.preserve_special_tokens &&
                                  m.tokenizer->is_special_token(static_cast<int>(token));
        if (m.s.parse_tool_calls && token == m.tool_calls &&
            (state.phase == Impl::Phase::Reasoning || state.phase == Impl::Phase::Content)) {
            // A tool call ends the reasoning (and the content before it) implicitly.
            if (state.phase == Impl::Phase::Reasoning && !state.loop_partial.empty()) {
                qwen3_5::append_words(" ", state.loop_partial, m.preview_loop_words);
            }
            m.flush_pending_utf8(state);
            state.phase           = Impl::Phase::Calls;
            state.opened_call     = true;
            state.calls_text      = m.raw_bytes(token);
            state.diagnostics.marker_seen = true;
        } else if (state.phase == Impl::Phase::Reasoning) {
            ++state.reasoning_tokens;
            ++state.model_thinking_tokens;
            if (budget && !state.applied && !state.spent && state.model_thinking_tokens > *budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
            const std::string bytes = m.raw_bytes(token);
            if (m.guarded(state)) {
                qwen3_5::append_words(bytes, state.loop_partial, m.preview_loop_words);
                qwen3_5::append_tail(bytes, state.loop_tail);
            }
            // Drop unhandled Tekken control tokens (<SPECIAL_...>, [INST], <unk>, etc.) from
            // visible reasoning after accounting for token budgets and loop detection.
            if (!drop_special) { m.feed_channel_utf8(state, OutputChannel::Reasoning, bytes); }
        } else if (state.phase == Impl::Phase::Content) {
            if (!drop_special) {
                state.opened_content = true;
                m.feed_channel_utf8(state, OutputChannel::Content, m.raw_bytes(token));
            }
        } else if (state.phase == Impl::Phase::Calls) {
            state.calls_text += m.raw_bytes(token);
            const ParseResult parsed = parse_calls(state.calls_text, state.calls, state.diagnostics);
            if (parsed == ParseResult::Malformed) { state.calls.clear(); }
        } else {
            // After the calls: only the stop tokens matter.
        }
        // The stop strings (the held-back region can complete one now).
        for (const OutputChannel channel : {OutputChannel::Reasoning, OutputChannel::Content}) {
            const std::string& text = channel == OutputChannel::Reasoning ? state.reasoning : state.content;
            const std::size_t published =
                channel == OutputChannel::Reasoning ? state.published_reasoning : state.published_content;
            const Impl::Match match = m.find_stop(state, channel, published);
            if (match.found) {
                m.publish(state, m.preview_output, channel, match.start);
                m.preview_stop_string = match.stop->text;
                m.last_matched_stop = match.stop->text;
                m.terminalize(state);
                return complete(count, FinishReason::StopString);
            }
        }
        // The safe prefixes.
        m.publish(state, m.preview_output, OutputChannel::Reasoning,
                  m.safe_len(state, OutputChannel::Reasoning));
        m.publish(state, m.preview_output, OutputChannel::Content,
                  m.safe_len(state, OutputChannel::Content));
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        m.flush_pending_utf8(state);
        m.publish(state, m.preview_output, OutputChannel::Reasoning, state.reasoning.size());
        m.publish(state, m.preview_output, OutputChannel::Content, state.content.size());
        m.terminalize(state);
        return complete(count, limit_reason);
    }
    const bool budget_hit = budget && !state.applied && !state.spent &&
                            state.phase == Impl::Phase::Reasoning &&
                            state.model_thinking_tokens == *budget;
    const bool loop_hit = !budget_hit && !state.applied &&
                          state.phase == Impl::Phase::Reasoning && m.looping(state);
    if (budget_hit || loop_hit) {
        const std::uint64_t remaining = total_budget_remaining - count;
        const std::size_t control = m.s.thinking_control ? m.s.thinking_control->size() : 0;
        if (control == 0 || remaining < control + 1U ||
            (loop_hit && m.s.thinking.loop == ReasoningLoopAction::Stop)) {
            m.flush_pending_utf8(state);
            m.publish(state, m.preview_output, OutputChannel::Reasoning, state.reasoning.size());
            m.publish(state, m.preview_output, OutputChannel::Content, state.content.size());
            m.terminalize(state);
            return complete(count, FinishReason::OutputLimit);
        }
        state.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr) return total_budget_remaining;
    const Impl::State& state = impl_->committed;
    if (state.control_pending) return 0;
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || state.applied || state.spent || impl_->s.output.raw) return total_budget_remaining;
    const std::uint32_t left = *budget - std::min(*budget, state.model_thinking_tokens);
    const std::uint32_t cap = state.phase == Impl::Phase::Reasoning ? left : left + 1U;
    return std::min(total_budget_remaining, cap);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->committed.control_pending || !impl_->s.thinking_control) return {};
    return *impl_->s.thinking_control;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) throw std::logic_error("output session is empty");
    Impl& m = *impl_;
    if (m.committed.terminal) throw std::logic_error("output session is already terminal");
    if (m.preview_ready) throw std::logic_error("output session already has a preview");
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || !std::equal(tokens.begin(), tokens.end(), expected.begin(), expected.end())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    m.preview = m.committed;
    Impl::State& state = m.preview;
    m.preview_loop_words.clear();
    m.preview_output.clear();
    m.preview_stop_string.reset();
    m.accept_grammar(tokens);
    for (const TokenId token : tokens) {
        if (token == m.thinking_end) { break; }
        ++state.reasoning_tokens;
        const bool drop_special = !m.s.output.raw && !m.s.output.preserve_special_tokens &&
                                  m.tokenizer->is_special_token(static_cast<int>(token));
        if (!drop_special) { m.feed_channel_utf8(state, OutputChannel::Reasoning, m.raw_bytes(token)); }
    }
    m.flush_channel_utf8(state, OutputChannel::Reasoning);
    m.publish(state, m.preview_output, OutputChannel::Reasoning, state.reasoning.size());
    state.phase = Impl::Phase::Content;
    state.control_pending = false;
    state.applied = true;
    state.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    m.preview_finish = FinishReason::None;
    m.preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) throw std::logic_error("output session is empty");
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || impl_->s.output.raw || effective_output_tokens <= *budget) return;
    const std::uint64_t control = impl_->s.thinking_control ? impl_->s.thinking_control->size() : 0;
    const std::uint64_t required = static_cast<std::uint64_t>(*budget) + control + 1U;
    if (effective_output_tokens < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control suffix and one "
            "post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) throw std::logic_error("output session is empty");
    Impl& m = *impl_;
    if (m.committed.terminal) throw std::logic_error("output session is already terminal");
    if (m.preview_ready) throw std::logic_error("output session already has a preview");
    if (reason == FinishReason::None || reason == FinishReason::StopString || reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    m.preview = m.committed;
    m.preview_output.clear();
    m.preview_stop_string.reset();
    if (m.preview.phase == Impl::Phase::Calls) {
        const ParseResult parsed = parse_calls(m.preview.calls_text, m.preview.calls, m.preview.diagnostics);
        if (parsed != ParseResult::Complete) {
            m.preview.calls.clear();
            m.preview.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        }
    }
    // Flush any incomplete UTF-8 code point as U+FFFD and publish held-back text.
    m.flush_pending_utf8(m.preview);
    m.publish(m.preview, m.preview_output, OutputChannel::Reasoning, m.preview.reasoning.size());
    m.publish(m.preview, m.preview_output, OutputChannel::Content, m.preview.content.size());
    m.terminalize(m.preview);
    m.preview_finish = reason;
    m.preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) {
        throw std::logic_error("nemochonk output session: commit_preview without a preview to commit");
    }
    Impl& m = *impl_;
    std::swap(m.committed, m.preview);
    m.preview_ready = false;
    if (!m.guarded(m.committed) || m.committed.terminal) {
        m.committed_loop_words.clear();
        m.committed_loop_words.shrink_to_fit();
        m.committed.loop_tail.clear();
        m.committed.loop_tail.shrink_to_fit();
        m.committed.loop_partial.clear();
    } else if (!m.preview_loop_words.empty()) {
        m.committed_loop_words.insert(m.committed_loop_words.end(), m.preview_loop_words.begin(),
                                      m.preview_loop_words.end());
        if (m.committed_loop_words.size() > 2 * qwen3_5::kLoopHistoryWords) {
            m.committed_loop_words.erase(
                m.committed_loop_words.begin(),
                m.committed_loop_words.end() - static_cast<std::ptrdiff_t>(qwen3_5::kLoopHistoryWords));
        }
    }
    m.preview_loop_words.clear();
    PublishedOutput output = std::move(m.preview_output);
    m.preview_output.clear();
    if (m.s.grammar) { m.s.grammar->confirm(); }
    return output;
}

void OutputSession::discard_preview() {
    if (impl_ == nullptr) return;
    if (impl_->s.grammar) { impl_->s.grammar->discard(); }
    impl_->preview_ready = false;
    impl_->preview_loop_words.clear();
    impl_->preview_output.clear();
    impl_->preview_stop_string.reset();
}

bool OutputSession::constrained() const noexcept {
    return impl_ != nullptr && impl_->s.grammar != nullptr;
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
    result.branch = state.opened_call || !state.calls.empty() ? ConstraintOutputBranch::Tools
                    : state.opened_content                    ? ConstraintOutputBranch::Content
                                                              : ConstraintOutputBranch::Undecided;
    return result;
}

std::uint64_t OutputSession::grammar_masks(std::span<const TokenId> drafts,
                                           std::span<std::uint32_t> words) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->s.grammar->masks(drafts, words);
}

bool OutputSession::constraint_pending() const noexcept {
    return constrained() && impl_->s.grammar->pending();
}

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return constrained() ? impl_->s.grammar->failure() : std::exception_ptr{};
}

runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (impl_ == nullptr || impl_->committed.terminal) return {};
    const Impl::State& state = impl_->committed;
    if ((impl_->s.thinking.budget || impl_->s.thinking.loop != ReasoningLoopAction::Off) &&
        (state.applied || state.spent) && state.phase != Impl::Phase::Reasoning) {
        return {.close = impl_->thinking_start, .ends = {impl_->thinking_start, -1}, .withheld = -1};
    }
    return {};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    if (impl_ == nullptr) return {};
    auto calls = std::move(impl_->committed.calls);
    impl_->committed.calls.clear();
    return calls;
}

bool OutputSession::has_tool_calls() const noexcept {
    return impl_ != nullptr && !impl_->committed.calls.empty();
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ == nullptr ? ToolCallParseDiagnostics{} : impl_->committed.diagnostics;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ == nullptr ? 0 : impl_->committed.reasoning_tokens;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    ThinkingBudgetStats stats;
    if (impl_ == nullptr) return stats;
    stats.configured_budget     = impl_->s.thinking.budget;
    stats.model_thinking_tokens = impl_->committed.model_thinking_tokens;
    stats.injected_tokens       = impl_->committed.injected_tokens;
    stats.applied               = impl_->committed.applied;
    stats.loop_detected         = impl_->committed.loop_tokens != 0;
    stats.loop_thinking_tokens  = impl_->committed.loop_tokens;
    stats.loop_coverage         = impl_->committed.loop_coverage;
    return stats;
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ == nullptr ? std::nullopt : impl_->last_matched_stop;
}

} // namespace infernix::models::nemochonk
