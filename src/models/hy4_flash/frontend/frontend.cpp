#include "models/hy4_flash/frontend/frontend.h"

#include "models/hy4_flash/frontend/constraints.h"
#include "models/hy4_flash/frontend/strict_tools.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash {
namespace {

std::function<void()> checkpoint(const PreparationControl& control) {
    return [cancellation = control.cancellation, deadline = control.deadline] {
        if (cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "hy4_flash frontend: request cancelled");
        }
        if (deadline != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() >= deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout, "hy4_flash frontend: preparation timed out");
        }
    };
}

// The checkpoint's generation_config.json (temperature 0.9, top_p 1, no top_k), for both modes. Top_k 0
// is no limit: the draw is over the whole vocabulary, as the checkpoint asks.
SamplingPreset sampling_preset(std::string_view generation_config) {
    const nlohmann::json config = nlohmann::json::parse(generation_config);
    return {.temperature = config.value("temperature", 0.9F),
            .top_k       = std::max(0, config.value("top_k", 0)),
            .top_p       = config.value("top_p", 1.0F)};
}

} // namespace

struct Frontend::Impl {
    FrontendResources resources;
    FrontendOptions options;
    std::vector<TokenId> stops;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    [[nodiscard]] text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler =
                make_grammar_compiler(*resources.tokenizer, resources.controls, stops, options.grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
};

PromptSummary PreparedPrompt::summary() const {
    PromptSummary out;
    if (data_) {
        out.prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size());
        out.starts_in_reasoning = data_->opens_reasoning;
        out.opens_reasoning     = data_->opens_reasoning;
        out.allows_reasoning    = data_->opens_reasoning;
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    PromptPreparationStats out;
    if (data_) {
        out.seconds          = data_->tokenize_seconds;
        out.tokenize_seconds = data_->tokenize_seconds;
    }
    return out;
}

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options) {
    if (!resources.tokenizer) { throw std::invalid_argument("hy4_flash frontend: the tokenizer resource is missing"); }
    auto impl       = std::make_shared<Impl>();
    impl->resources = resources;
    impl->options   = std::move(options);
    // generation_config.json's stop (<｜hy_end｜>) and the end of text, which never belongs to a reply.
    impl->stops = resources.tokenizer->default_stop_token_ids();
    for (const TokenId id : {resources.controls.end, resources.controls.end_of_text}) {
        if (std::find(impl->stops.begin(), impl->stops.end(), id) == impl->stops.end()) { impl->stops.push_back(id); }
    }
    std::vector<TokenId> control =
        resources.tokenizer->encode(impl->options.thinking_budget_message, {.parse_added_tokens = false});
    control.push_back(resources.controls.end_think);
    impl->thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));

    stop_policy_.include_model_defaults = true;
    stop_policy_.token_ids              = impl->stops;
    sampling_defaults_.thinking         = sampling_preset(resources.generation_config_json);
    sampling_defaults_.non_thinking     = sampling_defaults_.thinking;
    sampling_defaults_.full_vocabulary  = true;
    impl_                               = std::move(impl);
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto start = std::chrono::steady_clock::now();
    auto data        = std::make_unique<PreparedPromptData>();
    data->tools      = parse_declared_tools(input.options);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(
        input, impl_->resources, frontend::resolve_settings(input.options), false, checkpoint(control));
    if (encoded.ids.size() > impl_->options.max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = encoded.ids.size(), .max_context = impl_->options.max_context});
    }
    data->token_ids                = std::move(encoded.ids);
    data->tap_frontiers            = std::move(encoded.tap_frontiers);
    data->opens_reasoning          = encoded.opens_reasoning;
    data->continue_final_assistant = input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    data->tokenize_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    // A prompt past max_context is counted as well: the count is how a client finds out.
    (void)parse_declared_tools(input.options);
    return static_cast<std::uint32_t>(frontend::encode_prompt(input, impl_->resources, frontend::resolve_settings(input.options),
                                                              false, checkpoint(control)).ids.size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    if (token_ids.empty()) { throw std::invalid_argument("hy4_flash frontend: a prompt needs at least one token"); }
    if (token_ids.size() > impl_->options.max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(), .max_context = impl_->options.max_context});
    }
    for (const TokenId token : token_ids) {
        if (!impl_->resources.tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " + std::to_string(token));
        }
    }
    auto data             = std::make_unique<PreparedPromptData>();
    data->opens_reasoning = token_ids.back() == impl_->resources.controls.begin_think;
    data->token_ids       = std::move(token_ids);
    data->reusable        = allow_prefix_identity;
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->resources.tokenizer->encode(text, {.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {});
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode_bytes(token_ids, {});
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    frontend::EncodedPrompt encoded =
        frontend::encode_prompt(input, impl_->resources, frontend::resolve_settings(input.options));
    ChatTokens out;
    out.ids       = std::move(encoded.ids);
    out.generated = std::move(encoded.generated);
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output, const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("hy4_flash frontend: output session needs a prepared prompt"); }
    const PreparedPromptData& data = prompt.data();
    // One reading of the strict schemas for the grammar and the parser.
    const std::shared_ptr<const DeclaredTools> declared = prepare_strict_tools(data.tools, tool_choice);
    const std::optional<ToolPolicy> tools               = select_tool_policy(declared.get(), tool_choice);
    std::shared_ptr<text::GrammarSession> matcher;
    if (constraint || tools) {
        const RequestErrorKind kind =
            constraint ? text::constraint_error_kind(constraint->kind) : RequestErrorKind::InvalidToolConstraint;
        const RequestErrorSource source = constraint ? RequestErrorSource::OutputConstraint : RequestErrorSource::Tools;
        if (constraint && data.continue_final_assistant && !data.opens_reasoning) {
            throw RequestError(kind, "hy4_flash: an output constraint cannot continue a started answer", {}, source);
        }
        const bool plain = caller_stop.token_ids.empty() && caller_stop.strings.empty() &&
                           caller_stop.include_model_defaults && !caller_stop.publish_stop_token && !output.raw &&
                           !output.preserve_special_tokens;
        // Basic protection is a default nobody asked for: a request that cannot have it goes without.
        const bool asked = constraint || tool_choice.mode != ToolChoiceMode::Auto || tool_choice.allowed_names ||
                           !tool_choice.parallel ||
                           std::any_of(tools->tools.begin(), tools->tools.end(),
                                       [](const DeclaredTool* tool) { return tool->strict; });
        if (!plain && asked) {
            throw RequestError(kind, "constraints require default EOS, text output and no custom stops", {}, source);
        }
        if (plain) {
            try {
                matcher = compile_turn_grammar(impl_->grammars(), impl_->resources.controls, data.opens_reasoning,
                                               constraint, tools ? &*tools : nullptr,
                                               text::GrammarCompiler::Compile::Deferred);
            } catch (const RequestError&) {
                throw;
            } catch (const std::invalid_argument& error) {
                throw RequestError(kind, error.what(), {}, source);
            }
        }
    }
    OutputSession::Settings settings;
    settings.tokenizer        = impl_->resources.tokenizer;
    settings.controls         = impl_->resources.controls;
    settings.policy           = caller_stop;
    settings.output           = output;
    settings.thinking         = thinking;
    settings.thinking_control = impl_->thinking_control;
    settings.tools            = tool_choice.mode == ToolChoiceMode::None ? nullptr : declared;
    settings.grammar          = std::move(matcher);
    settings.opens_reasoning  = data.opens_reasoning;
    settings.content_constrained = constraint.has_value();
    if (caller_stop.include_model_defaults) {
        for (const TokenId id : impl_->stops) {
            if (std::find(settings.policy.token_ids.begin(), settings.policy.token_ids.end(), id) ==
                settings.policy.token_ids.end()) {
                settings.policy.token_ids.push_back(id);
            }
        }
    }
    return OutputSession(std::move(settings));
}

void Frontend::warm_constraints() const { (void)impl_->grammars(); }

} // namespace infernix::models::hy4_flash
