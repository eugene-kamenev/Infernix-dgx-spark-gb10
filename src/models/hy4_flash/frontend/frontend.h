#pragma once

// The Hy4.1 Flash frontend: the chat format (prompt.h), the output session (output_session.h) and
// its grammars (constraints.h), with the interface the Engine expects of a model's frontend. Text only.

#include "infernix/types.h"
#include "models/hy4_flash/frontend/output_session.h"
#include "models/hy4_flash/frontend/prompt.h"
#include "models/hy4_flash/frontend/resources.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::hy4_flash {

struct FrontendOptions {
    std::uint32_t max_context = 8192;
    // The message injected before </think> when a request's thinking budget is reached.
    std::string thinking_budget_message;
    // EngineOptions::grammar_cache_bytes.
    std::size_t grammar_cache_bytes = 0;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<std::uint32_t> tap_frontiers;
    std::shared_ptr<const DeclaredTools> tools;
    bool reusable                 = true;
    bool opens_reasoning          = false;
    bool continue_final_assistant = false;
    double tokenize_seconds       = 0.0;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept : data_(std::move(data)) {}

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept {
        return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
    }
    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }
    [[nodiscard]] const PreparedPromptData& data() const { return *data_; }
    [[nodiscard]] std::unique_ptr<PreparedPromptData> take() && noexcept { return std::move(data_); }

private:
    std::unique_ptr<PreparedPromptData> data_;
};

class Frontend {
public:
    Frontend(const FrontendResources& resources, FrontendOptions options);

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    // Plain text: a marker spelled in it stays text.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                                    const OutputOptions& output                       = {},
                                                    const ThinkingControlOptions& thinking            = {},
                                                    const std::optional<OutputConstraint>& constraint = {},
                                                    const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept { return stop_policy_; }
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept { return sampling_defaults_; }
    // The format renders an instruction turn anywhere.
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept { return {}; }
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept { return {}; }
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept { return {}; }
    void warm_constraints() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    StopPolicy stop_policy_;
    ModelSamplingDefaults sampling_defaults_;
};

} // namespace infernix::models::hy4_flash
