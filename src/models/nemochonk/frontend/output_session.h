#pragma once

// NemoChonk's output session: the generated tokens of one turn split into its reasoning and
// content channels (`[THINK]` ... `[/THINK]`; the reply may also answer without reasoning), stopped
// by the tokenizer's EOS, a caller stop string or the limits, with the Mistral tool calls
// (`[TOOL_CALLS]name[ARGS]{json}`, repeated) parsed out of the content and the thinking budget's
// injected close. The preview/commit protocol is the Engine's: preview_model advances the turn,
// commit_preview publishes the deltas, discard_preview rolls the preview back.

#include "infernix/types.h"
#include "models/nemochonk/frontend/resources.h"
#include "runtime/contract/request.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace infernix::text {
class GrammarSession;
}

namespace infernix::models::nemochonk {

// One declared tool: its name, its declaration's parameter schema (JSON text; `{}` when omitted),
// whether strict JSON Schema enforcement is requested, and its index among the request's tool
// declarations (deferred declarations after listed ones).
struct DeclaredTool {
    std::string name;
    std::string parameters        = "{}";
    bool strict                   = false;
    std::size_t declaration_index = 0;
};

// The declared tools of a prepared prompt (listed minus withdrawn, followed by deferred).
struct ToolNames {
    std::unordered_set<std::string> declared;
    bool open = false;
    std::vector<DeclaredTool> tools;
};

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
        std::shared_ptr<const ToolNames> tools;
        // Turn grammar matcher (constraints.h), or null when unconstrained. Reads every token
        // the session previews/commits, including injected thinking-control tokens.
        std::shared_ptr<text::GrammarSession> grammar;
        // False when tool_choice == None (suppresses tool-call extraction).
        bool parse_tool_calls = true;
        bool parallel_calls   = true;
        // The prompt ends with the template's thinking opener (never for the Mistral format): the
        // reply starts in the reasoning channel. Otherwise it starts in the content channel and
        // may open reasoning with [THINK].
        bool opens_reasoning = false;
        bool answer_opened   = false;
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

} // namespace infernix::models::nemochonk
