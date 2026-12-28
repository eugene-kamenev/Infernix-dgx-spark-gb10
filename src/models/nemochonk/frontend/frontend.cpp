// infernix::models::nemochonk - the frontend: PromptInput through the Mistral V15 chat encoding
// (frontend/prompt.cpp) and the Tekken tokenizer, producing the prompt's token ids.

#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/frontend/constraints.h"
#include "text/grammar.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <stdexcept>

namespace infernix::models::nemochonk {

struct Frontend::Impl {
    FrontendResources resources;
    FrontendOptions options;
    std::vector<TokenId> default_stop_ids;
    std::shared_ptr<frontend::PixtralMediaCache> media_cache;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    [[nodiscard]] text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler = make_grammar_compiler(*resources.tokenizer, resources.controls,
                                                     default_stop_ids, options.grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
};

PromptSummary PreparedPrompt::summary() const {
    PromptSummary out;
    if (data_) {
        out.prompt_tokens = static_cast<std::uint32_t>(data_->token_ids.size());
        out.opens_reasoning = data_->opens_reasoning;
        out.allows_reasoning = data_->allows_reasoning;
        out.starts_in_reasoning = false;
        out.has_media = !data_->images.empty();
        for (const PreparedVisionImage& img : data_->images) {
            out.media.push_back(MediaGeometry{img.source_width, img.source_height});
        }
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    PromptPreparationStats out;
    if (data_) {
        out.seconds = data_->tokenize_seconds;
        out.tokenize_seconds = std::max(0.0, data_->tokenize_seconds - data_->media_preprocess_seconds);
        out.media_preprocess_seconds = data_->media_preprocess_seconds;
        out.media_preprocess_work_seconds = data_->media_preprocess_seconds;
        out.media_items = data_->images.size();
        out.media_cache_hits = data_->media_cache_hits;
        out.media_cache_misses = data_->media_cache_misses;
        out.built_patch_bytes = data_->built_patch_bytes;
        out.reused_patch_bytes = data_->reused_patch_bytes;
        out.patch_bytes = data_->built_patch_bytes + data_->reused_patch_bytes;
    }
    return out;
}

namespace {

std::optional<ReasoningEffort> parse_reasoning_effort_string(std::string_view name) {
    if (name == "none") return ReasoningEffort::None;
    if (name == "minimal") return ReasoningEffort::Minimal;
    if (name == "low") return ReasoningEffort::Low;
    if (name == "medium") return ReasoningEffort::Medium;
    if (name == "high") return ReasoningEffort::High;
    if (name == "xhigh") return ReasoningEffort::XHigh;
    if (name == "max") return ReasoningEffort::Max;
    return std::nullopt;
}

// Resolve [MODEL_SETTINGS] reasoning_effort for NemoChonk. Thinking is always enabled on
// NemoChonk (no disable-thinking switch in V15); the checkpoint accepts {low, high, max} and
// defaults to "high". Unsupported standard efforts map to the nearest accepted value with ties
// rounding up (minimal->low, medium->high, xhigh->max). Requests that ask to disable thinking
// (reasoning_effort="none" or enable_thinking=false) map to the lowest effort ("low") instead of
// upgrading to "high".
std::string resolve_reasoning_effort(const PromptOptions& prompt_options) {
    std::optional<bool> enable_thinking       = prompt_options.enable_thinking;
    std::optional<ReasoningEffort> effort     = prompt_options.reasoning_effort;

    if (!prompt_options.chat_template_kwargs_json.empty()) {
        frontend::Json kwargs;
        try {
            kwargs = frontend::Json::parse(prompt_options.chat_template_kwargs_json);
        } catch (const nlohmann::json::exception& error) {
            throw std::invalid_argument(
                std::string("nemochonk frontend: malformed chat_template_kwargs: ") + error.what());
        }
        if (!kwargs.is_object()) {
            throw std::invalid_argument("nemochonk frontend: chat_template_kwargs must be a JSON object");
        }
        if (kwargs.contains("enable_thinking") && !kwargs["enable_thinking"].is_null()) {
            if (!kwargs["enable_thinking"].is_boolean()) {
                throw std::invalid_argument("nemochonk frontend: enable_thinking must be a boolean");
            }
            const bool nested = kwargs["enable_thinking"].get<bool>();
            if (enable_thinking.has_value() && *enable_thinking != nested) {
                throw std::invalid_argument("nemochonk frontend: conflicting enable_thinking values");
            }
            enable_thinking = nested;
        }
        if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
            if (!kwargs["reasoning_effort"].is_string()) {
                throw std::invalid_argument("nemochonk frontend: reasoning_effort must be a string");
            }
            const auto nested = parse_reasoning_effort_string(kwargs["reasoning_effort"].get<std::string>());
            if (!nested.has_value()) {
                throw std::invalid_argument("nemochonk frontend: invalid reasoning_effort value");
            }
            if (effort.has_value() && *effort != *nested) {
                throw std::invalid_argument("nemochonk frontend: conflicting reasoning_effort values");
            }
            effort = *nested;
        }
    }

    if (effort.has_value()) {
        const bool effort_enables = (*effort != ReasoningEffort::None);
        if (enable_thinking.has_value() && *enable_thinking != effort_enables) {
            throw std::invalid_argument(
                "nemochonk frontend: reasoning_effort conflicts with enable_thinking");
        }
        switch (*effort) {
        case ReasoningEffort::None:
        case ReasoningEffort::Minimal:
        case ReasoningEffort::Low: return "low";
        case ReasoningEffort::Medium:
        case ReasoningEffort::High: return "high";
        case ReasoningEffort::XHigh:
        case ReasoningEffort::Max: return "max";
        }
    }
    if (enable_thinking == false) { return "low"; }
    return "high";
}

std::optional<frontend::Json> resolve_json_schema(const PromptOptions& prompt_options) {
    if (prompt_options.output_constraint.has_value()) {
        const OutputConstraint& c = *prompt_options.output_constraint;
        if (c.kind == OutputConstraintKind::JsonSchema) {
            try {
                frontend::Json parsed = frontend::Json::parse(c.source);
                if (!parsed.is_object() && !parsed.is_boolean()) {
                    throw RequestError(RequestErrorKind::InvalidJsonSchema,
                                       "nemochonk frontend: json_schema must be a JSON object or boolean");
                }
                return parsed;
            } catch (const nlohmann::json::exception& error) {
                throw RequestError(RequestErrorKind::InvalidJsonSchema,
                                   std::string("nemochonk frontend: malformed json_schema: ") + error.what());
            }
        }
        if (c.kind == OutputConstraintKind::JsonObject) {
            return frontend::Json{{"type", "object"}};
        }
    }
    if (!prompt_options.chat_template_kwargs_json.empty()) {
        frontend::Json kwargs = frontend::Json::parse(prompt_options.chat_template_kwargs_json);
        if (kwargs.is_object() && kwargs.contains("json_schema") && !kwargs["json_schema"].is_null()) {
            const frontend::Json& schema = kwargs["json_schema"];
            if (!schema.is_object() && !schema.is_boolean()) {
                throw std::invalid_argument("nemochonk frontend: json_schema must be a JSON object or boolean");
            }
            return schema;
        }
    }
    return std::nullopt;
}

std::shared_ptr<const ToolNames> parse_tool_names(const PromptOptions& options) {
    auto names  = std::make_shared<ToolNames>();
    names->open = options.open_tool_names;
    const auto withdrawn = [&](const std::string& name) {
        return std::find(options.withdrawn_tool_names.begin(), options.withdrawn_tool_names.end(),
                         name) != options.withdrawn_tool_names.end();
    };
    std::size_t index = 0;
    for (const auto* list : {&options.tool_jsons, &options.deferred_tool_jsons}) {
        const bool listed = (list == &options.tool_jsons);
        for (const std::string& source : *list) {
            frontend::Json tool;
            try {
                tool = frontend::Json::parse(source);
            } catch (const nlohmann::json::exception& error) {
                throw std::invalid_argument(
                    std::string("nemochonk frontend: malformed tool JSON: ") + error.what());
            }
            if (!tool.is_object()) {
                throw std::invalid_argument(
                    "nemochonk frontend: a tool declaration must be a JSON object");
            }
            const frontend::Json& fn = tool.contains("function") ? tool["function"] : tool;
            if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) {
                throw std::invalid_argument(
                    "nemochonk frontend: a tool function needs a string name");
            }
            DeclaredTool declared;
            declared.name              = fn["name"].get<std::string>();
            declared.declaration_index = index++;
            if (fn.contains("parameters") && !fn["parameters"].is_null()) {
                declared.parameters = fn["parameters"].dump();
            }
            declared.strict =
                fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
            if (listed && withdrawn(declared.name)) { continue; }
            names->declared.insert(declared.name);
            names->tools.push_back(std::move(declared));
        }
    }
    if (names->declared.empty() && !names->open) { return nullptr; }
    return names;
}

frontend::PromptEncodingOptions encoding_options(const PromptInput& input,
                                                 const FrontendOptions& fopt,
                                                 const PreparationControl& control = {},
                                                 bool inspect_only = false) {
    frontend::PromptEncodingOptions options;
    options.reasoning_effort = resolve_reasoning_effort(input.options);
    options.json_schema      = resolve_json_schema(input.options);
    if (input.options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
        options.continue_final_assistant = true;
    } else if (input.options.continuation == PromptContinuationMode::NextTurnHistory) {
        const auto has_media = [](const ChatMessage& m) {
            return std::any_of(m.parts.begin(), m.parts.end(),
                               [](const MessagePart& p) { return p.kind == MessagePartKind::Media; });
        };
        if (input.messages.empty() || input.messages.back().role != ChatRole::Assistant ||
            std::any_of(input.messages.begin(), input.messages.end(), has_media)) {
            throw std::invalid_argument(
                "nemochonk frontend: next-turn history requires text messages ending with an assistant reply");
        }
    }
    options.vision                   = fopt.vision;
    options.vision_max_merged_tokens = fopt.vision_max_merged_tokens;
    options.inspect_media_only       = inspect_only;
    const auto cancellation = control.cancellation;
    const auto deadline     = control.deadline;
    options.checkpoint      = [cancellation, deadline]() {
        if (cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "nemochonk frontend: request cancelled");
        }
        if (deadline != std::chrono::steady_clock::time_point{} &&
            std::chrono::steady_clock::now() >= deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout, "nemochonk frontend: preparation timed out");
        }
    };
    return options;
}

} // namespace

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options) {
    if (!resources.tokenizer) {
        throw std::invalid_argument("nemochonk frontend: the tokenizer resource is missing");
    }
    auto impl = std::make_shared<Impl>();
    impl->resources        = resources;
    impl->options          = options;
    impl->default_stop_ids = resources.tokenizer->default_stop_token_ids();
    if (options.vision.has_value() && options.media_cache_bytes > 0U) {
        // Preprocessing runs synchronously on the caller thread; report 0 background workers.
        impl->media_cache = std::make_shared<frontend::PixtralMediaCache>(
            options.media_cache_bytes, /*preprocess_threads=*/0U);
    }
    stop_policy_.include_model_defaults = true;
    stop_policy_.token_ids = impl->default_stop_ids;
    impl_                  = std::move(impl);
    // The model card's recommended sampling (temperature 1.0, top_p 1.0, min_p 0.005) plus mild
    // long-cycle DRY (0.5 / 1.75 / allowed=8 / last_n=2048) to curb multi-paragraph reasoning
    // loops. Placed in `sampling_defaults_` so `resolve_sampling()` automatically clears DRY on
    // greedy (`temperature == 0`) and constrained (`json_schema` / grammar) requests while
    // allowing `--dry-multiplier 0` to override it off.
    sampling_defaults_.thinking = SamplingPreset{
        .temperature        = 1.0F,
        .top_k              = 0,
        .top_p              = 1.0F,
        .min_p              = 0.005F,
        .dry_multiplier     = 0.5F,
        .dry_base           = 1.75F,
        .dry_allowed_length = 8,
        .dry_penalty_last_n = 2048,
    };
    sampling_defaults_.non_thinking = sampling_defaults_.thinking;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto start = std::chrono::steady_clock::now();
    frontend::PromptEncodingOptions options = encoding_options(input, impl_->options, control, false);
    options.media_cache                     = impl_->media_cache.get();
    auto tools = parse_tool_names(input.options);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids     = std::move(encoded.ids);
    data->images        = std::move(encoded.images);
    data->tap_frontiers = std::move(encoded.tap_frontiers);
    data->tools         = std::move(tools);
    data->opens_reasoning = false;
    // NemoChonk (Mistral V15) has no non-reasoning mode: even enable_thinking=false / effort=none
    // maps to "low" effort and may still emit [THINK], so reasoning budgets always remain active.
    data->allows_reasoning = true;
    data->continue_final_assistant = options.continue_final_assistant;
    data->reusable = true;
    data->media_preprocess_seconds = encoded.media_preprocess_seconds;
    data->media_cache_hits         = encoded.media_cache_hits;
    data->media_cache_misses       = encoded.media_cache_misses;
    data->built_patch_bytes        = encoded.built_patch_bytes;
    data->reused_patch_bytes       = encoded.reused_patch_bytes;
    data->tokenize_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    frontend::PromptEncodingOptions options = encoding_options(input, impl_->options, control, true);
    options.media_cache                     = impl_->media_cache.get();
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    return static_cast<std::uint32_t>(encoded.ids.size());
}

MediaCacheSummary Frontend::media_cache_summary() const noexcept {
    if (!impl_ || !impl_->media_cache) { return {}; }
    return impl_->media_cache->summary();
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->options.vision.has_value()) { return {}; }
    const VisionConfig& vc    = *impl_->options.vision;
    const std::uint64_t cell  = static_cast<std::uint64_t>(vc.patch_size) * vc.spatial_merge_size;
    const std::uint64_t max_m = impl_->options.vision_max_merged_tokens;
    return {.prompt_tokens = impl_->options.max_context,
            .token_edge    = static_cast<std::uint32_t>(cell),
            .min_pixels    = cell * cell,
            .max_pixels    = max_m * cell * cell};
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids        = std::move(token_ids);
    data->reusable         = allow_prefix_identity;
    data->allows_reasoning = true;
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->resources.tokenizer->encode(text, {.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {});
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {.skip_special_tokens = false});
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    const frontend::PromptEncodingOptions options = encoding_options(input, impl_->options);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    ChatTokens out;
    out.ids = std::move(encoded.ids);
    out.generated = std::move(encoded.generated);
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("nemochonk frontend: output session needs a prepared prompt"); }
    const std::optional<ToolPolicy> tools = select_tool_policy(prompt.data().tools.get(), tool_choice);
    if (prompt.data().continue_final_assistant && (constraint || tools)) {
        const RequestErrorKind kind =
            tools ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const RequestErrorSource source = tools ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        throw RequestError(kind, "nemochonk: constraints with assistant continuation are not supported yet", {},
                           source);
    }
    std::shared_ptr<text::GrammarSession> matcher;
    if (constraint || tools) {
        const RequestErrorKind kind =
            tools ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const RequestErrorSource source = tools ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        if (!caller_stop.token_ids.empty() || !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(kind,
                               "constraints require default EOS, text output, no custom stops, and one output language",
                               {}, source);
        }
        try {
            matcher = compile_turn_grammar(impl_->grammars(), impl_->resources.controls, constraint,
                                           tools ? &*tools : nullptr, text::GrammarCompiler::Compile::Deferred);
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what(), {}, source);
        }
    }
    OutputSession::Settings settings;
    settings.tokenizer        = impl_->resources.tokenizer;
    settings.controls         = impl_->resources.controls;
    settings.output           = output;
    settings.thinking         = thinking;
    // NemoChonk never prefills [THINK] at the prompt's end: the output session always starts in
    // Content and transitions into Reasoning when the model emits [THINK].
    settings.opens_reasoning  = false;
    settings.answer_opened    = false;
    settings.tools            = tool_choice.mode == ToolChoiceMode::None ? nullptr : prompt.data().tools;
    settings.grammar          = std::move(matcher);
    settings.parse_tool_calls = tool_choice.mode != ToolChoiceMode::None;
    settings.parallel_calls   = tool_choice.parallel;
    settings.policy           = caller_stop;
    if (caller_stop.include_model_defaults) {
        for (const TokenId token : stop_policy_.token_ids) {
            if (std::find(settings.policy.token_ids.begin(), settings.policy.token_ids.end(), token) ==
                settings.policy.token_ids.end()) {
                settings.policy.token_ids.push_back(token);
            }
        }
    }
    auto control = std::make_shared<std::vector<TokenId>>();
    constexpr std::string_view kDefaultThinkingControl =
        "\n\nI must stop overthinking or repeating myself and directly take the next concrete "
        "action or answer the user.\n";
    constexpr std::string_view kCloseMarker = "[/THINK]";
    std::string_view control_text =
        impl_->options.thinking_budget_message.empty()
            ? kDefaultThinkingControl
            : std::string_view(impl_->options.thinking_budget_message);
    const std::size_t last_close = control_text.rfind(kCloseMarker);
    if (last_close != std::string_view::npos &&
        control_text.find_first_not_of(" \t\r\n", last_close + kCloseMarker.size()) ==
            std::string_view::npos) {
        std::size_t cut = last_close;
        if (cut > 0 && control_text[cut - 1] == '\n') {
            --cut;
            if (cut > 0 && control_text[cut - 1] == '\r') { --cut; }
        }
        control_text = control_text.substr(0, cut);
    }
    if (!control_text.empty()) {
        const auto message = tokenize_text(control_text);
        control->insert(control->end(), message.begin(), message.end());
    }
    control->push_back(impl_->resources.controls.end_think);
    settings.thinking_control = std::move(control);
    return OutputSession(std::move(settings));
}

void Frontend::warm_constraints() const { (void)impl_->grammars(); }

} // namespace infernix::models::nemochonk
