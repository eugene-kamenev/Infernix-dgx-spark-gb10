#pragma once

// One turn's generated tokens split into reasoning (up to </think>), content and tool calls
// (tool_calls.h), ended by the model's stop tokens, a stop string or a limit. Everything is decided
// on token ids, one token at a time, so how the Engine groups tokens into rounds changes nothing.
// The preview/commit protocol is the Engine's: preview_* advances a copy of the turn,
// commit_preview publishes it, discard_preview drops it.
//
//   <think> inside the reasoning            absorbed (the prompt has already written it)
//   tool markers inside the reasoning       reasoning text; a call planned there is not executed
//   </think> inside the content             absorbed
//   <think> and stray tool markers there    content, as written
//   other control tokens                    dropped, unless preserve_special_tokens

#include "infernix/types.h"
#include "models/hy4_flash/frontend/resources.h"
#include "models/hy4_flash/frontend/tool_calls.h"
#include "runtime/contract/request.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::text {
class GrammarSession;
}

namespace infernix::models::hy4_flash {

class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept { return values_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }
    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }
    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return tool_calls_; }
    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return tool_calls_; }
    void clear() noexcept {
        values_.clear();
        tool_calls_.clear();
    }
    void append(OutputChannel channel, std::string_view text);

private:
    std::vector<OutputDelta> values_;
    std::vector<ToolCallDelta> tool_calls_;
};

class OutputSession {
public:
    struct Settings {
        std::shared_ptr<const text::Tokenizer> tokenizer;
        ControlTokens controls;
        StopPolicy policy;
        OutputOptions output;
        ThinkingControlOptions thinking;
        std::shared_ptr<const std::vector<TokenId>> thinking_control;
        // Null: no tools, or tool_choice none; tool markers are then content.
        std::shared_ptr<const DeclaredTools> tools;
        // The turn's grammar (constraints.h), or null. Reads every token the session previews.
        std::shared_ptr<text::GrammarSession> grammar;
        // The prompt ends inside <think>.
        bool opens_reasoning = false;
        // The grammar holds the answer to the caller's own constraint.
        bool content_constrained = false;
    };

    OutputSession() noexcept;
    explicit OutputSession(Settings settings);
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();

    [[nodiscard]] bool constrained() const noexcept;
    [[nodiscard]] runtime::ReasoningBan reasoning_ban() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds = 0.0) noexcept;
    void constraint_uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    [[nodiscard]] std::uint64_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    [[nodiscard]] bool constraint_pending() const noexcept;
    [[nodiscard]] std::exception_ptr constraint_failure() const noexcept;

    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] bool has_tool_calls() const noexcept;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::hy4_flash
