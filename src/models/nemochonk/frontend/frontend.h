#pragma once

// The NemoChonk frontend: the Mistral V15 chat encoding (frontend/prompt.h) over the Tekken
// tokenizer resources (frontend/resources.h), producing the prompt ids the Engine plans and
// prefills, and the output session of the turn (frontend/output_session.h).

#include "infernix/types.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/frontend/image.h"
#include "models/nemochonk/frontend/output_session.h"
#include "models/nemochonk/frontend/prompt.h"
#include "models/nemochonk/frontend/resources.h"
#include "models/nemochonk/ngram.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::nemochonk {

struct FrontendOptions {
    std::uint32_t max_context = 8192;
    // The message injected before [/THINK] when a request's thinking budget is reached.
    std::string thinking_budget_message;
    // Set when --vision is enabled and the artifact carries the vision component.
    std::optional<VisionConfig> vision;
    std::uint32_t vision_max_merged_tokens = 3025;
    // The constraint compiler's cache of compiled grammars (EngineOptions::grammar_cache_bytes).
    std::size_t grammar_cache_bytes = 0;
    // Retained decoded-media cache capacity (EngineOptions::media_cache_bytes; 0 disables cache).
    std::size_t media_cache_bytes = 0;
    std::uint32_t media_preprocess_threads = 0;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<PreparedVisionImage> images;
    std::vector<std::uint32_t> tap_frontiers;
    std::shared_ptr<const ToolNames> tools;
    bool reusable = true;
    // The Mistral format never leaves the template's thinking opener at the prompt's end.
    bool opens_reasoning = false;
    // Whether reasoning is permitted during generation (even though starts/opens_reasoning are false).
    bool allows_reasoning = false;
    bool continue_final_assistant = false;
    double tokenize_seconds = 0.0;
    double media_preprocess_seconds = 0.0;
    std::size_t media_cache_hits = 0;
    std::size_t media_cache_misses = 0;
    std::size_t built_patch_bytes = 0;
    std::size_t reused_patch_bytes = 0;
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
    // No n-gram archive: nothing to bind.
    [[nodiscard]] std::unique_ptr<NgramArchive::Request> bind_ngram(NgramArchive&, const NgramSessionHints&) const {
        return nullptr;
    }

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
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    // The chat's ids and which of them the model writes: assistant content (reasoning, text and
    // tool calls) through its EOS.
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    // The output session of the turn: the content phase (the reply may open [THINK] reasoning),
    // the caller's stop strings merged with the model's default (the EOS), the thinking budget's
    // injected close (the configured message, then [/THINK]), and the xgrammar constraint / tool
    // policy matcher when requested.
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                                    const OutputOptions& output                       = {},
                                                    const ThinkingControlOptions& thinking            = {},
                                                    const std::optional<OutputConstraint>& constraint = {},
                                                    const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept { return stop_policy_; }
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept { return sampling_defaults_; }
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept { return {}; }
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept;
    void warm_constraints() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    StopPolicy stop_policy_;
    ModelSamplingDefaults sampling_defaults_;
};

} // namespace infernix::models::nemochonk
