#include "serve/translate.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

infernix::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    infernix::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    if (request.top_k) { sampling.top_k = static_cast<std::int32_t>(*request.top_k); }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) {
        sampling.seed = *request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = *server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    if (sampling.top_k && (*sampling.top_k < 0 || *sampling.top_k > 20)) {
        invalid_sampling("top_k must be in [0,20]", "top_k");
    }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

std::string render_tool_definition(const ToolDefinition& tool) {
    if (!tool.cached_rendered_json.empty()) {
        return tool.cached_rendered_json;
    }
    using Json  = RequestJson;
    Json schema = Json::parse(tool.input_schema_json);
    Json function{{"name", tool.name}};
    if (!tool.description.empty()) { function["description"] = tool.description; }
    function["parameters"] = std::move(schema);
    if (tool.strict) { function["strict"] = true; }
    if (tool.input_examples_json) {
        function["input_examples"] = Json::parse(*tool.input_examples_json);
    }
    tool.cached_rendered_json = Json{{"type", "function"}, {"function", std::move(function)}}.dump();
    return tool.cached_rendered_json;
}

bool has_rendered_content(const infernix::ChatMessage& message) {
    return std::any_of(message.parts.begin(), message.parts.end(), [](const auto& part) {
        return part.kind != infernix::MessagePartKind::Text || !part.text.empty();
    });
}

bool is_tool_error_message(const ChatTurn& message) {
    if (message.tool_result_is_error) { return true; }
    for (const ContentPart& part : message.content) {
        if (part.kind != ContentKind::Text) { continue; }
        if (part.text.find("\"error_code\"") != std::string::npos ||
            part.text.find("\"error\":") != std::string::npos ||
            part.text.find("ERR_TOOL_") != std::string::npos) {
            return true;
        }
    }
    return false;
}

// Trailing tool errors on an otherwise non-thinking tool server often need brief recovery reasoning
// to try an alternative tool instead of apologizing directly. Skip if any parallel tool call succeeded.
bool has_trailing_tool_error(const GenerationRequest& request) {
    if (!request.uses_tools() || request.messages.empty() ||
        request.messages.back().role != ChatRole::Tool) {
        return false;
    }
    for (auto it = request.messages.rbegin();
         it != request.messages.rend() && it->role == ChatRole::Tool; ++it) {
        if (!is_tool_error_message(*it)) { return false; }
    }
    return true;
}

bool is_simple_math_query(const GenerationRequest& request) {
    for (const ChatTurn& turn : request.messages) {
        if (turn.role == ChatRole::Tool || !turn.tool_calls.empty()) { return false; }
    }
    std::string text;
    bool found_user = false;
    for (auto it = request.messages.rbegin(); it != request.messages.rend(); ++it) {
        if (it->role != ChatRole::User) { continue; }
        found_user = true;
        for (const ContentPart& part : it->content) {
            if (part.kind == ContentKind::Text) { text += part.text; }
        }
        break;
    }
    if (!found_user || text.empty() || text.size() > 120U) { return false; }

    std::string lower;
    lower.reserve(text.size());
    bool has_digit = false;
    for (unsigned char ch : text) {
        if (std::isdigit(ch) != 0) { has_digit = true; }
        lower.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (!has_digit) { return false; }

    for (const std::string_view word :
         {"calculator", "search", "email", "weather", "stock", "file", "schedule", "meeting",
          "reminder", "translate", "contact"}) {
        if (lower.find(word) != std::string::npos) { return false; }
    }

    for (const std::string_view op :
         {"%", "+", "*", "/", "×", "÷", "percent", "plus", "minus", "times", "divided"}) {
        if (lower.find(op) != std::string::npos) { return true; }
    }
    return false;
}

} // namespace

std::string render_loaded_tools(std::span<const ToolDefinition> tools) {
    // The Qwen tool section's own wording and framing, so a loaded definition reads like a listed
    // one; the definitions use the same function form the listed tools are rendered from.
    std::string text = "You now also have access to the following functions:\n\n<tools>";
    for (const ToolDefinition& tool : tools) {
        text += '\n';
        text += render_tool_definition(tool);
    }
    text += "\n</tools>";
    return text;
}

std::vector<std::string> tool_declaration_params(const GenerationRequest& request) {
    std::vector<std::string> params;
    params.reserve(request.tools.size());
    for (const bool deferred : {false, true}) {
        for (const ToolDefinition& tool : request.tools) {
            if (tool.deferred == deferred) { params.push_back(tool.schema_param); }
        }
    }
    return params;
}

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server,
                                                 std::string_view architecture) {
    // Hy4.1's chat template has names of its own for two of these settings.
    const bool hy4_names = architecture == kHy4FlashArchitecture;
    using Json  = RequestJson;
    Json kwargs = request.chat_template_kwargs_json.empty()
                      ? Json::object()
                      : Json::parse(request.chat_template_kwargs_json);
    if (!kwargs.is_object())
        invalid_prompt_option("chat_template_kwargs must be an object", "chat_template_kwargs",
                              "invalid_template_option");
    auto merge_boolean = [&](const char* key, std::optional<bool> typed) {
        if (!kwargs.contains(key) || kwargs[key].is_null()) {
            kwargs.erase(key);
            return typed;
        }
        if (!kwargs[key].is_boolean())
            invalid_prompt_option(std::string(key) + " must be a boolean", key,
                                  "invalid_template_option");
        const bool nested = kwargs[key].get<bool>();
        if (typed && *typed != nested)
            invalid_prompt_option(std::string("conflicting ") + key + " values", key,
                                  "conflicting_template_option");
        kwargs.erase(key);
        return std::optional<bool>(nested);
    };
    auto thinking = merge_boolean("enable_thinking", request.enable_thinking);
    auto preserve = merge_boolean("preserve_thinking", request.preserve_thinking);
    auto effort   = request.reasoning_effort;
    if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
        if (!kwargs["reasoning_effort"].is_string())
            invalid_prompt_option("reasoning_effort must be a string", "reasoning_effort",
                                  "invalid_template_option");
        const auto name   = kwargs["reasoning_effort"].get<std::string>();
        const auto nested = parse_requested_reasoning_effort(hy4_names && name == "no_think" ? "none" : name);
        if (!nested)
            invalid_prompt_option("invalid reasoning_effort", "reasoning_effort",
                                  "invalid_template_option");
        if (effort && effort != nested)
            invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                  "conflicting_template_option");
        effort = nested;
    }
    kwargs.erase("reasoning_effort");
    // Thinking resolves to enabled when neither the request nor the server says otherwise:
    // to_request_options already budgets thinking for any value that is not explicitly false,
    // and the family's chat template treats an absent enable_thinking as enabled. Keeping the
    // resolution concrete is what makes the assistant-continuation guard in the template layer
    // authoritative: a trailing-assistant request that would open a new thinking turn is
    // refused as invalid_prompt instead of being rendered as a mid-turn continuation.
    // Where a request says preserved_thinking, Hy4.1's name for it, the frontend reads it from the kwargs, and the
    // server's default, which only fills a gap, must not contradict it.
    const bool preserve_named = preserve || (hy4_names && kwargs.contains("preserved_thinking") &&
                                             !kwargs["preserved_thinking"].is_null());
    const bool default_thinking = server.enable_thinking.value_or(
        server.reasoning_effort != infernix::ReasoningEffort::None);
    ResolvedPromptSemantics result{
        .enable_thinking           = thinking ? thinking : default_thinking,
        .preserve_thinking         = preserve_named ? preserve : server.preserve_thinking,
        .chat_template_kwargs_json = kwargs.dump(),
    };
    if (effort) {
        const bool enables = *effort != RequestedReasoningEffort::None;
        if (thinking && *thinking != enables)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                                  "reasoning_effort", "conflicting_template_option");
        // A request effort overrides the server's thinking default.
        result.enable_thinking = enables;
        switch (*effort) {
        case RequestedReasoningEffort::None:
            result.reasoning_effort = infernix::ReasoningEffort::None;
            break;
        case RequestedReasoningEffort::Minimal:
            result.reasoning_effort = infernix::ReasoningEffort::Minimal;
            break;
        case RequestedReasoningEffort::Low:
            result.reasoning_effort = infernix::ReasoningEffort::Low;
            break;
        case RequestedReasoningEffort::Medium:
            result.reasoning_effort = infernix::ReasoningEffort::Medium;
            break;
        case RequestedReasoningEffort::High:
            result.reasoning_effort = infernix::ReasoningEffort::High;
            break;
        case RequestedReasoningEffort::XHigh:
            result.reasoning_effort = infernix::ReasoningEffort::XHigh;
            break;
        case RequestedReasoningEffort::Max:
            result.reasoning_effort = infernix::ReasoningEffort::Max;
            break;
        }
    }
    if (!thinking && !effort &&
        request.continuation == infernix::PromptContinuationMode::NewAssistantTurn &&
        request.uses_tools() && server.enable_thinking == false) {
        if (has_trailing_tool_error(request) || is_simple_math_query(request)) {
            result.enable_thinking = true;
        } else {
            result.enable_thinking = false;
        }
    }
    if (!effort && result.enable_thinking == true && server.reasoning_effort &&
        *server.reasoning_effort != infernix::ReasoningEffort::None) {
        result.reasoning_effort = server.reasoning_effort;
    }
    return result;
}

infernix::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media) {
    infernix::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (std::size_t turn_index = 0; turn_index < request.messages.size(); ++turn_index) {
        const ChatTurn& turn = request.messages[turn_index];
        infernix::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(infernix::ToolCall{call.id, call.name, call.arguments_json});
        }

        if (turn.role == ChatRole::Tool && turn.tool_result_is_error) {
            infernix::MessagePart error;
            error.text = "[tool_error]\n";
            message.parts.push_back(std::move(error));
        }

        std::uint64_t text_bytes = 0;
        for (std::size_t part_index = 0; part_index < turn.content.size(); ++part_index) {
            const ContentPart& part = turn.content[part_index];
            if (part.kind == ContentKind::Text) {
                infernix::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                if (part.text.size() > std::numeric_limits<std::uint32_t>::max() - text_bytes) {
                    throw std::invalid_argument("cacheable instruction text exceeds uint32");
                }
                text_bytes += part.text.size();
            } else if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                infernix::MessagePart media;
                media.kind  = infernix::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
            } else {
                ApiError error;
                error.message = "content type '" + part.type_raw + "' is not supported";
                error.param   = "messages";
                error.code    = "modality_not_supported";
                throw ApiException(std::move(error));
            }
            if (part.cache_boundary_after) {
                if (turn_index >= std::numeric_limits<std::uint32_t>::max() ||
                    part_index >= std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("conversation cache boundary exceeds uint32");
                }
                const bool leading_instruction =
                    turn_index == 0 &&
                    (turn.role == ChatRole::System || turn.role == ChatRole::Developer) &&
                    part.kind == ContentKind::Text;
                if (leading_instruction) {
                    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                        .kind     = part.cache_boundary_after->kind,
                        .evidence = part.cache_boundary_after->evidence,
                        .location = infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary,
                        .leading_instruction_bytes = static_cast<std::uint32_t>(text_bytes),
                    });
                } else {
                    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                        .after_message_count = static_cast<std::uint32_t>(turn_index + 1U),
                        .kind                = part.cache_boundary_after->kind,
                        .evidence            = part.cache_boundary_after->evidence,
                        .location = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
                        .after_message_part_count =
                            static_cast<std::uint32_t>(message.parts.size()),
                    });
                }
            }
        }
        if (!turn.loaded_tools.empty()) {
            infernix::MessagePart loaded;
            loaded.text = (has_rendered_content(message) ? "\n\n" : "") +
                          render_loaded_tools(turn.loaded_tools);
            message.parts.push_back(std::move(loaded));
        }
        input.messages.push_back(std::move(message));
        if (turn.cache_boundary_after) {
            if (input.messages.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::overflow_error("conversation cache boundary exceeds uint32");
            }
            input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                .after_message_count = static_cast<std::uint32_t>(input.messages.size()),
                .kind                = turn.cache_boundary_after->kind,
                .evidence            = turn.cache_boundary_after->evidence,
                .location            = infernix::PromptCacheMarkerLocation::MessageBoundary,
            });
        }
    }

    input.options.continuation              = request.continuation;
    input.options.enable_thinking           = semantics.enable_thinking;
    input.options.reasoning_effort          = semantics.reasoning_effort;
    input.options.preserve_thinking         = semantics.preserve_thinking;
    input.options.chat_template_kwargs_json = semantics.chat_template_kwargs_json;
    input.options.output_constraint         = request.constraint;
    input.options.add_vision_id             = false;
    // Listed tools render in the prompt's tool section in request order; deferred ones only join
    // the output contract, so declaring one never changes the prompt.
    for (const ToolDefinition& tool : request.tools) {
        if (tool.deferred) {
            input.options.deferred_tool_jsons.push_back(render_tool_definition(tool));
            continue;
        }
        input.options.tool_jsons.push_back(render_tool_definition(tool));
        if (tool.cache_boundary_after) {
            input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                .kind             = tool.cache_boundary_after->kind,
                .evidence         = tool.cache_boundary_after->evidence,
                .location         = infernix::PromptCacheMarkerLocation::ToolBoundary,
                .after_tool_count = static_cast<std::uint32_t>(input.options.tool_jsons.size()),
            });
        }
    }
    input.context_cache.allow_engine_automatic_shared_prefixes =
        request.allow_engine_automatic_shared_prefixes;
    return input;
}

infernix::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse, std::string_view architecture) {
    infernix::RequestOptions options;
    options.constraint                        = request.constraint;
    options.tool_choice                       = request.tool_choice;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = allow_prefix_reuse;
    options.execution.readout_tokens          = request.readout_tokens;
    options.execution.constraint              = request.token_constraint;
    const bool nemochonk_always_thinks = (architecture == "NemoChonkForCausalLM");
    if (semantics.enable_thinking != false || nemochonk_always_thinks) {
        options.execution.thinking.budget =
            request.thinking_budget ? request.thinking_budget : server.default_thinking_budget;
        if (!options.execution.thinking.budget && request.token_constraint.empty() &&
            server.enable_thinking == false &&
            !request.enable_thinking && !request.reasoning_effort &&
            has_trailing_tool_error(request)) {
            options.execution.thinking.budget = 20U;
        }
        // Without a budget, the answer room (thinking_answer_room_budget) is set once the prompt
        // length, and so the room the context leaves, is known.
        // A token constraint owns every output step, so the guard's injected close has no room.
        if (request.token_constraint.empty()) { options.execution.thinking.loop = server.reasoning_loop; }
    }
    // The content guard is not a thinking feature: an answer can run away with or without reasoning.
    if (request.token_constraint.empty()) { options.execution.thinking.content_guard = server.content_guard; }
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.output.raw                     = false;
    // Qwen's Automatic mode uses a lazy tool grammar even for loose parallel auto calls, and
    // NemoChonk parses [TOOL_CALLS]/[ARGS] directly by token ID while filtering unhandled Tekken
    // special tokens out of visible reasoning/content unless preserve_special_tokens is requested.
    // Hy4.1 Flash does the same with its own markers.
    // GenerationRequest classifies only request-driven constraints: Inkling's equivalent mode is
    // genuinely unconstrained and relies on preserve_special_tokens for tool markers. Use the loaded
    // architecture, never the public alias.
    const bool qwen_lazy_tools = !request.tools.empty() &&
        (architecture == "Qwen3_5ForCausalLM" ||
         architecture == "Qwen3_5MoeForCausalLM" || architecture == "Qwen4ExpForCausalLM");
    options.output.preserve_special_tokens = !request.constraint && !request.constrains_tools() &&
                                             !qwen_lazy_tools && !nemochonk_always_thinks &&
                                             architecture != kHy4FlashArchitecture &&
                                             (request.uses_tools() || request.has_tool_history());
    options.output.tool_name_max_length = static_cast<std::uint32_t>(request.tool_name_max_length);
    options.output.tolerant_tool_calls  = server.tolerant_tool_calls;
    options.stop.include_model_defaults = !request.ignore_eos;
    options.stop.token_ids              = request.stop_token_ids;
    // Client stop strings end the answer only: reasoning is the model's working, and a tool call's
    // arguments are the tool's data (the output session does not match inside a call).
    options.stop.strings.reserve(request.stop_strings.size());
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                infernix::StopString{.text              = stop,
                                   .channel           = infernix::OutputChannel::Content,
                                   .include_in_output = false});
        }
    }
    return options;
}

std::uint32_t effective_output_limit(std::uint32_t requested_output_tokens,
                                     std::uint32_t max_context, std::uint32_t prompt_tokens) {
    // The last output token needs no context position.
    if (prompt_tokens > max_context) { return 0; }
    const std::uint64_t room = static_cast<std::uint64_t>(max_context) - prompt_tokens + 1U;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(requested_output_tokens, room));
}

std::optional<std::uint32_t> thinking_answer_room_budget(const ServeOptions& server,
                                                         std::uint32_t output_limit) {
    // The limit counts the thinking: leave the answer a quarter (at least the minimum reserve, at
    // most half) of what the request can actually emit.
    if (!server.thinking_answer_room ||
        output_limit < static_cast<std::uint32_t>(kThinkingAnswerRoomMinTokens)) {
        return std::nullopt;
    }
    const std::uint32_t reserve =
        std::min(std::max(static_cast<std::uint32_t>(kThinkingAnswerRoomMinReserve), output_limit / 4U),
                 output_limit / 2U);
    return output_limit - reserve;
}

} // namespace infernix::serve
