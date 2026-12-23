#include "serve/openai_chat.h"
#include "product/constraint_observation.h"

#include "serve/completion_timings.h"
#include "serve/generation_service.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::serve {
namespace {

using Json = nlohmann::json;

struct CompletionUsage {
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int cached_tokens     = 0;
    int reasoning_tokens  = 0;
};

inline CompletionTimings observation_timings(std::uint32_t prompt_tokens, std::uint32_t cached_tokens,
                                      const infernix::GenerationTimingObservation& observation) {
    constexpr double kNanosecondsToMilliseconds = 1.0e-6;
    return make_completion_timings(
        prompt_tokens, cached_tokens, observation.generated_tokens,
        observation.generated_tokens > 0 ? observation.generated_tokens - 1 : 0,
        static_cast<double>(observation.prompt_elapsed_ns) * kNanosecondsToMilliseconds,
        static_cast<double>(observation.generation_elapsed_ns) * kNanosecondsToMilliseconds);
}

Json prompt_progress_json(std::uint32_t total, std::uint32_t cached, std::uint32_t processed,
                          std::uint64_t elapsed_ns) {
    return Json{{"total", total},
                {"cache", cached},
                {"processed", processed},
                {"time_ms", elapsed_ns / 1000000ULL}};
}

const char* finish_reason(infernix::FinishReason reason) {
    switch (reason) {
    case infernix::FinishReason::OutputLimit:
    case infernix::FinishReason::ContextCapacity:
        return "length";
    case infernix::FinishReason::None:
    case infernix::FinishReason::StopToken:
    case infernix::FinishReason::StopString:
    case infernix::FinishReason::Cancelled:
        return "stop";
    }
    return "stop";
}

const char* finish_reason(const GenerationOutcome& outcome) {
    const bool interrupted = outcome.finish_reason == infernix::FinishReason::OutputLimit ||
                             outcome.finish_reason == infernix::FinishReason::ContextCapacity ||
                             outcome.finish_reason == infernix::FinishReason::Cancelled;
    return !interrupted && !outcome.tool_calls.empty() ? "tool_calls"
                                                       : finish_reason(outcome.finish_reason);
}

std::vector<ToolCall>
materialize_tool_calls(const std::vector<infernix::GeneratedToolCall>& generated) {
    std::vector<ToolCall> calls;
    calls.reserve(generated.size());
    for (const infernix::GeneratedToolCall& call : generated) {
        calls.push_back(ToolCall{.id             = new_openai_chat_tool_call_id(),
                                 .name           = call.name,
                                 .arguments_json = call.arguments_json});
    }
    return calls;
}

Json tool_calls_json(const std::vector<ToolCall>& calls, bool include_index) {
    Json output = Json::array();
    for (std::size_t index = 0; index < calls.size(); ++index) {
        const ToolCall& call = calls[index];
        Json value           = {{"id", call.id},
                                {"type", "function"},
                                {"function", Json{{"name", call.name}, {"arguments", call.arguments_json}}}};
        if (include_index) { value["index"] = static_cast<int>(index); }
        output.push_back(std::move(value));
    }
    return output;
}

Json usage_json(const CompletionUsage& usage) {
    const int cached_tokens = std::clamp(usage.cached_tokens, 0, usage.prompt_tokens);
    return Json{{"prompt_tokens", usage.prompt_tokens},
                {"prompt_tokens_details", Json{{"cached_tokens", cached_tokens}}},
                {"completion_tokens", usage.completion_tokens},
                {"completion_tokens_details",
                 Json{{"reasoning_tokens", std::max(0, usage.reasoning_tokens)}}},
                {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};
}

CompletionUsage usage_from(const GenerationOutcome& outcome) {
    return CompletionUsage{
        .prompt_tokens     = outcome.prompt_tokens,
        .completion_tokens = outcome.completion_tokens,
        .cached_tokens     = static_cast<int>(outcome.reused_prompt_tokens),
        .reasoning_tokens  = outcome.reasoning_tokens,
    };
}

Json base_payload(const OpenAIChatResponseIdentity& identity, const char* object) {
    return Json{{"id", identity.id},
                {"object", object},
                {"created", identity.created},
                {"model", identity.model}};
}

Json stream_choice(Json delta, Json finish_reason = nullptr) {
    return Json{{"index", 0},
                {"delta", std::move(delta)},
                {"logprobs", nullptr},
                {"finish_reason", std::move(finish_reason)}};
}

std::string event(Json payload) { return "data: " + payload.dump() + "\n\n"; }

std::string chunk(const OpenAIChatResponseIdentity& identity, Json delta, Json finish_reason,
                  bool include_usage, Json timings = nullptr, Json constraint = nullptr) {
    Json payload       = base_payload(identity, "chat.completion.chunk");
    payload["choices"] = Json::array({stream_choice(std::move(delta), std::move(finish_reason))});
    if (include_usage) { payload["usage"] = nullptr; }
    if (!timings.is_null()) { payload["timings"] = std::move(timings); }
    if (!constraint.is_null()) payload["constraint"] = std::move(constraint);
    return event(std::move(payload));
}

std::string usage_chunk(const OpenAIChatResponseIdentity& identity, const CompletionUsage& usage,
                        Json timings, Json constraint, bool with_choice) {
    Json payload       = base_payload(identity, "chat.completion.chunk");
    payload["choices"] = with_choice ? Json::array({stream_choice(Json::object())}) : Json::array();
    payload["usage"]   = usage_json(usage);
    payload["timings"] = std::move(timings);
    if (!constraint.is_null()) payload["constraint"] = std::move(constraint);
    return event(std::move(payload));
}

void require_prefix(std::string_view complete, std::string_view streamed, const char* channel) {
    if (!complete.starts_with(streamed)) {
        throw std::logic_error(std::string("streamed ") + channel +
                               " does not match terminal output");
    }
}

inline bool is_simple_json_string(std::string_view s) noexcept {
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\' || c < 0x20) { return false; }
    }
    return true;
}

inline void append_escaped_json_string(std::string& out, std::string_view s) {
    if (is_simple_json_string(s)) {
        out.append(s);
        return;
    }
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"':  out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\b': out.append("\\b"); break;
        case '\f': out.append("\\f"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out.append(buf);
            } else {
                out.push_back(ch);
            }
            break;
        }
    }
}

} // namespace

OpenAIChatResponseIdentity make_openai_chat_response_identity(std::string model) {
    return OpenAIChatResponseIdentity{
        .id      = new_openai_chat_completion_id(),
        .model   = std::move(model),
        .created = unix_time_now(),
    };
}

std::string make_chat_completion_response(const OpenAIChatResponseIdentity& identity,
                                          const GenerationOutcome& outcome, std::vector<std::string>* call_ids) {
    Json message = {{"role", "assistant"}, {"content", outcome.text}, {"refusal", nullptr}};
    const bool has_tool_calls = !outcome.tool_calls.empty();
    // The Engine's Reasoning/Content split, under both names clients read: `reasoning_content`
    // (SGLang, earlier vLLM) and `reasoning` (current vLLM).
    if (!outcome.reasoning.empty()) {
        message["reasoning_content"] = outcome.reasoning;
        message["reasoning"]         = outcome.reasoning;
    }
    if (has_tool_calls) {
        const std::vector<ToolCall> calls = materialize_tool_calls(outcome.tool_calls);
        message["content"]    = outcome.text.empty() ? Json(nullptr) : Json(outcome.text);
        message["tool_calls"] = tool_calls_json(calls, false);
        if (call_ids != nullptr) {
            for (const ToolCall& call : calls) { call_ids->push_back(call.id); }
        }
    }

    Json payload       = base_payload(identity, "chat.completion");
    payload["choices"] = Json::array({Json{{"index", 0},
                                           {"message", std::move(message)},
                                           {"logprobs", nullptr},
                                           {"finish_reason", Json(finish_reason(outcome))}}});
    payload["usage"]   = usage_json(usage_from(outcome));
    payload["timings"] = timings_json(outcome_timings(outcome));
    if (outcome.constraint)
        payload["constraint"] = product::constraint_observation_json(outcome.constraint);
    return payload.dump();
}

OpenAIChatStream::OpenAIChatStream(OpenAIChatResponseIdentity identity, bool include_usage,
                                   bool timings_per_token, bool return_progress,
                                   bool usage_chunk_choice)
    : identity_(std::move(identity)), include_usage_(include_usage),
      timings_per_token_(timings_per_token), return_progress_(return_progress),
      usage_chunk_choice_(usage_chunk_choice) {
    if (!timings_per_token_) {
        const std::string template_chunk =
            chunk(identity_, Json{{"content", ""}}, nullptr, include_usage_);
        constexpr std::string_view kAnchor = "\"content\":\"\"";
        const auto pos = template_chunk.find(kAnchor);
        if (pos != std::string::npos) {
            content_prefix_ = template_chunk.substr(0, pos + 10);
            content_suffix_ = template_chunk.substr(pos + 12);
        }

        const std::string reasoning_template =
            chunk(identity_, Json{{"reasoning", ""}, {"reasoning_content", ""}}, nullptr, include_usage_);
        constexpr std::string_view kReasoningAnchor = "\"reasoning\":\"\"";
        constexpr std::string_view kReasoningContentAnchor = "\"reasoning_content\":\"\"";
        const auto rpos1 = reasoning_template.find(kReasoningAnchor);
        const auto rpos2 = reasoning_template.find(kReasoningContentAnchor);
        if (rpos1 != std::string::npos && rpos2 != std::string::npos && rpos1 < rpos2) {
            reasoning_prefix_ = reasoning_template.substr(0, rpos1 + 12);
            reasoning_mid_    = reasoning_template.substr(rpos1 + 14, (rpos2 + 20) - (rpos1 + 14));
            reasoning_suffix_ = reasoning_template.substr(rpos2 + 22);
        }

        const std::string tool_template =
            chunk(identity_, Json{{"tool_calls", Json::array({Json{{"index", 0}, {"function", Json{{"arguments", ""}}}}})}},
                  nullptr, include_usage_);
        constexpr std::string_view kArgAnchor = "\"arguments\":\"\"";
        const auto tpos = tool_template.find(kArgAnchor);
        if (tpos != std::string::npos) {
            tool_args_prefix_ = tool_template.substr(0, tpos + 12);
            tool_args_suffix_ = tool_template.substr(tpos + 14);
        }
    }
}

std::string OpenAIChatStream::start() {
    if (started_ || finished_) { throw std::logic_error("OpenAI Chat stream already started"); }
    started_ = true;
    // The role rides on the first delta instead of a chunk of its own: a client that measures
    // time-to-first-token on the first chunk otherwise reads the marker as the first token and
    // reports a prompt-processing rate no prefill produced. finish() writes the role alone when the
    // answer emits no token at all.
    role_pending_ = true;
    return {};
}

void OpenAIChatStream::note_start(const infernix::GenerationStart& start) {
    if (!started_ || admitted_ || finished_ ||
        start.reused_prompt_tokens > start.prompt.prompt_tokens) {
        throw std::logic_error("invalid OpenAI Chat generation-start state");
    }
    admitted_      = true;
    prompt_tokens_ = start.prompt.prompt_tokens;
    cached_tokens_ = start.reused_prompt_tokens;
}

std::string OpenAIChatStream::initial_prompt_progress() {
    if (!return_progress_ || !started_ || !admitted_ || progress_started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat initial prompt-progress state");
    }
    progress_started_         = true;
    last_progress_tokens_     = cached_tokens_;
    last_progress_elapsed_ns_ = 0;
    Json payload              = base_payload(identity_, "chat.completion.chunk");
    payload["choices"]        = Json::array({stream_choice(Json::object())});
    if (include_usage_) { payload["usage"] = nullptr; }
    payload["prompt_progress"] =
        prompt_progress_json(prompt_tokens_, cached_tokens_, cached_tokens_, 0);
    return event(std::move(payload));
}

std::string OpenAIChatStream::prompt_progress(const infernix::PromptProgress& progress) {
    if (!return_progress_ || !started_ || !admitted_ || !progress_started_ || finished_ ||
        progress.total_prompt_tokens != prompt_tokens_ ||
        progress.reused_prompt_tokens != cached_tokens_ ||
        progress.processed_prompt_tokens < last_progress_tokens_ ||
        progress.processed_prompt_tokens > prompt_tokens_ ||
        progress.elapsed_ns < last_progress_elapsed_ns_) {
        throw std::logic_error("invalid OpenAI Chat prompt-progress state");
    }
    last_progress_tokens_     = progress.processed_prompt_tokens;
    last_progress_elapsed_ns_ = progress.elapsed_ns;
    Json payload              = base_payload(identity_, "chat.completion.chunk");
    payload["choices"]        = Json::array({stream_choice(Json::object())});
    if (include_usage_) { payload["usage"] = nullptr; }
    payload["prompt_progress"] =
        prompt_progress_json(progress.total_prompt_tokens, progress.reused_prompt_tokens,
                             progress.processed_prompt_tokens, progress.elapsed_ns);
    return event(std::move(payload));
}

void OpenAIChatStream::note_timing(const infernix::GenerationTimingObservation& timing) {
    if (!timings_per_token_ || !started_ || !admitted_ || finished_ ||
        timing.generated_tokens == 0) {
        throw std::logic_error("invalid OpenAI Chat live-timing state");
    }
    if (live_timing_ && (timing.generated_tokens < live_timing_->generated_tokens ||
                         timing.prompt_elapsed_ns != live_timing_->prompt_elapsed_ns ||
                         timing.generation_elapsed_ns < live_timing_->generation_elapsed_ns)) {
        throw std::logic_error("OpenAI Chat live timings are not cumulative");
    }
    live_timing_ = timing;
}

Json OpenAIChatStream::live_timings_json() const {
    if (!timings_per_token_) { return nullptr; }
    if (!live_timing_ || !admitted_) {
        throw std::logic_error("OpenAI Chat output has no committed timing observation");
    }
    return timings_json(observation_timings(prompt_tokens_, cached_tokens_, *live_timing_));
}

std::string OpenAIChatStream::output_chunk(Json delta, const Json& timings) {
    if (role_pending_) {
        delta["role"] = "assistant";
        role_pending_ = false;
    }
    return chunk(identity_, std::move(delta), nullptr, include_usage_, timings);
}

std::string OpenAIChatStream::reasoning_delta(const std::string& text) {
    if (!started_ || finished_ || content_started_) {
        throw std::logic_error("invalid OpenAI Chat reasoning delta state");
    }
    reasoning_ += text;
    if (!role_pending_ && !timings_per_token_ && !reasoning_prefix_.empty()) {
        std::string result;
        result.reserve(reasoning_prefix_.size() + 4 + text.size() * 4 + reasoning_mid_.size() +
                       reasoning_suffix_.size());
        result.append(reasoning_prefix_);
        result.push_back('"');
        append_escaped_json_string(result, text);
        result.push_back('"');
        result.append(reasoning_mid_);
        result.push_back('"');
        append_escaped_json_string(result, text);
        result.push_back('"');
        result.append(reasoning_suffix_);
        return result;
    }
    return output_chunk(Json{{"reasoning_content", text}, {"reasoning", text}}, live_timings_json());
}

std::string OpenAIChatStream::content_delta(const std::string& text) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat content delta state");
    }
    content_started_ = true;
    content_ += text;
    if (!role_pending_ && !timings_per_token_ && !content_prefix_.empty()) {
        std::string result;
        result.reserve(content_prefix_.size() + 2 + text.size() * 2 + content_suffix_.size());
        result.append(content_prefix_);
        result.push_back('"');
        append_escaped_json_string(result, text);
        result.push_back('"');
        result.append(content_suffix_);
        return result;
    }
    return output_chunk(Json{{"content", text}}, live_timings_json());
}

std::string OpenAIChatStream::tool_call_delta(const infernix::ToolCallDelta& delta) {
    const bool opens = delta.index == calls_.size();
    if (!started_ || finished_ || (opens && delta.name.empty()) ||
        (!opens && (delta.index + 1U != calls_.size() || calls_.back().complete || !delta.name.empty()))) {
        throw std::logic_error("invalid OpenAI Chat tool-call delta state");
    }
    Json call{{"index", delta.index}};
    if (opens) {
        calls_.push_back(StreamedCall{.id = new_openai_chat_tool_call_id(), .name = delta.name});
        call["id"]       = calls_.back().id;
        call["type"]     = "function";
        call["function"] = Json{{"name", delta.name}, {"arguments", delta.arguments}};
    } else {
        call["function"] = Json{{"arguments", delta.arguments}};
    }
    calls_.back().arguments += delta.arguments;
    calls_.back().complete = delta.complete;
    if (!opens && delta.index == 0 && !timings_per_token_ && !tool_args_prefix_.empty()) {
        std::string result;
        result.reserve(tool_args_prefix_.size() + 2 + delta.arguments.size() * 2 + tool_args_suffix_.size());
        result.append(tool_args_prefix_);
        result.push_back('"');
        append_escaped_json_string(result, delta.arguments);
        result.push_back('"');
        result.append(tool_args_suffix_);
        return result;
    }
    return output_chunk(Json{{"tool_calls", Json::array({std::move(call)})}}, live_timings_json());
}

std::vector<std::string> OpenAIChatStream::finish(const GenerationOutcome& outcome) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat stream finish state");
    }
    finished_ = true;
    require_prefix(outcome.reasoning, reasoning_, "reasoning");
    require_prefix(outcome.text, content_, "content");
    // Streamed calls are the result's, and at most one more that the turn's end cut.
    if (!calls_.empty()) {
        bool matches = calls_.size() == outcome.tool_calls.size() ||
                       (calls_.size() == outcome.tool_calls.size() + 1U && !calls_.back().complete);
        for (std::size_t index = 0; matches && index < outcome.tool_calls.size(); ++index) {
            matches = calls_[index].complete && calls_[index].name == outcome.tool_calls[index].name &&
                      calls_[index].arguments == outcome.tool_calls[index].arguments_json;
        }
        if (!matches) { throw std::logic_error("streamed tool calls do not match terminal output"); }
    }

    const Json constraint     = product::constraint_observation_json(outcome.constraint);
    const Json final_timings  = timings_json(outcome_timings(outcome));
    const Json output_timings = timings_per_token_ ? final_timings : Json(nullptr);
    std::vector<std::string> events;
    if (role_pending_) {
        role_pending_ = false;
        events.push_back(chunk(identity_, Json{{"role", "assistant"}, {"content", ""}}, nullptr,
                               include_usage_));
    }
    const std::string reasoning_suffix = outcome.reasoning.substr(reasoning_.size());
    if (!reasoning_suffix.empty()) {
        if (content_started_) {
            throw std::logic_error("terminal reasoning appeared after streamed content");
        }
        events.push_back(output_chunk(Json{{"reasoning_content", reasoning_suffix}, {"reasoning", reasoning_suffix}},
                          output_timings));
    }
    const std::string content_suffix = outcome.text.substr(content_.size());
    if (!content_suffix.empty()) {
        events.push_back(output_chunk(Json{{"content", content_suffix}}, output_timings));
    }

    if (!outcome.tool_calls.empty()) {
        // Free tool output publishes its calls here; constrained calls have streamed.
        if (calls_.empty()) {
            const std::vector<ToolCall> calls = materialize_tool_calls(outcome.tool_calls);
            for (const ToolCall& call : calls) { call_ids_.push_back(call.id); }
            events.push_back(output_chunk(Json{{"tool_calls", tool_calls_json(calls, true)}}, output_timings));
        } else {
            for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) { call_ids_.push_back(calls_[index].id); }
        }
        events.push_back(chunk(identity_, Json::object(), finish_reason(outcome), include_usage_,
                               include_usage_ ? Json(nullptr) : final_timings,
                               include_usage_ ? Json(nullptr) : constraint));
    } else {
        if (role_pending_) { events.push_back(output_chunk(Json{{"content", ""}}, nullptr)); }
        events.push_back(chunk(identity_, Json::object(), finish_reason(outcome.finish_reason),
                               include_usage_, include_usage_ ? Json(nullptr) : final_timings,
                               include_usage_ ? Json(nullptr) : constraint));
    }
    if (include_usage_) {
        events.push_back(usage_chunk(identity_, usage_from(outcome), final_timings, constraint,
                                     usage_chunk_choice_));
    }
    events.emplace_back("data: [DONE]\n\n");
    return events;
}

} // namespace infernix::serve
