#include "models/hy4_flash/frontend/prompt.h"

#include "models/hy4_flash/frontend/python_json.h"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace infernix::models::hy4_flash::frontend {
namespace {

[[noreturn]] void refuse(const std::string& message) { throw std::invalid_argument("hy4_flash prompt: " + message); }

// tool['function'] if 'function' in tool else tool
const PythonJson& tool_function(const PythonJson& tool) {
    const PythonJson* function = tool.find("function");
    const PythonJson& value    = function != nullptr ? *function : tool;
    if (!value.is_object()) { refuse("a tool declaration must be a JSON object"); }
    return value;
}

// The template's tool_to_json macro.
std::string tool_to_json(const PythonJson& function) {
    std::string out = "{";
    for (const auto& [key, value] : function.members) {
        if (key == "defer_loading" || key == "strict") { continue; }
        if (out.size() > 1) { out += ", "; }
        out += '"';
        out += key; // the macro does not escape it
        out += "\": ";
        value.dump(out);
    }
    out += '}';
    return out;
}

PythonJson parse_tool(const std::string& source) {
    try {
        return parse_python_json(source);
    } catch (const std::invalid_argument& error) {
        refuse(std::string("malformed tool declaration: ") + error.what());
    }
}

bool has_tools(const PromptOptions& options) {
    return !options.tool_jsons.empty() || !options.deferred_tool_jsons.empty();
}

class Renderer {
public:
    Renderer(const PromptInput& input, const FrontendResources& resources, const PromptSettings& settings,
             bool keep_text, const std::function<void()>& checkpoint)
        : input_(input), resources_(resources), c_(resources.controls), settings_(settings), keep_text_(keep_text),
          checkpoint_(checkpoint) {}

    EncodedPrompt run() {
        const std::vector<ChatMessage>& messages = input_.messages;
        const PromptContinuationMode mode        = input_.options.continuation;
        const bool ends_with_assistant = !messages.empty() && messages.back().role == ChatRole::Assistant;
        if (mode != PromptContinuationMode::NewAssistantTurn && !ends_with_assistant) {
            refuse("the continuation needs a final assistant message");
        }
        if (mode == PromptContinuationMode::ContinueFinalAssistant && !messages.back().tool_calls.empty()) {
            refuse("an assistant message with tool calls cannot be continued");
        }
        // The next request's user message will be the last one, so this history renders as it will then;
        // a reply that calls tools is followed by tool results, which move nothing.
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == ChatRole::User) { last_user_ = static_cast<std::ptrdiff_t>(i); }
        }
        if (mode == PromptContinuationMode::NextTurnHistory && messages.back().tool_calls.empty()) {
            last_user_ = static_cast<std::ptrdiff_t>(messages.size());
        }

        const bool leading_system = !messages.empty() && is_system(messages.front());
        if (!leading_system) { leading_system_turn(nullptr); }
        std::vector<std::string_view> call_ids;
        for (std::size_t i = 0; i < messages.size();) {
            if (checkpoint_) { checkpoint_(); }
            const ChatMessage& message = messages[i];
            if (message.role == ChatRole::Tool) {
                std::size_t end = i;
                while (end < messages.size() && messages[end].role == ChatRole::Tool) { ++end; }
                tool_turn(std::span(messages).subspan(i, end - i), call_ids);
                call_ids.clear();
                i = end;
                continue;
            }
            call_ids.clear();
            if (message.role == ChatRole::Assistant) {
                const bool open =
                    mode == PromptContinuationMode::ContinueFinalAssistant && i + 1 == messages.size();
                assistant_turn(message, static_cast<std::ptrdiff_t>(i) > last_user_, open);
                call_ids = tool_call_ids(message);
            } else if (is_system(message)) {
                if (i == 0) {
                    leading_system_turn(&message);
                } else {
                    header("system");
                    content(message);
                    control(c_.end);
                }
            } else {
                header("user");
                content(message);
                control(c_.end);
            }
            ++i;
        }
        if (mode == PromptContinuationMode::NewAssistantTurn) {
            header("assistant");
            control(c_.begin_think);
            if (settings_.effort == Effort::NoThink) {
                control(c_.end_think);
            } else {
                out_.opens_reasoning = true;
            }
        } else if (mode == PromptContinuationMode::NextTurnHistory) {
            header(messages.back().tool_calls.empty() ? "user" : "tool");
        }
        flush();
        return std::move(out_);
    }

private:
    const PromptInput& input_;
    const FrontendResources& resources_;
    const ControlTokens& c_;
    const PromptSettings& settings_;
    bool keep_text_;
    const std::function<void()>& checkpoint_;
    EncodedPrompt out_;
    std::string literal_; // adjacent literal text, encoded in one piece as the template's string would be
    bool writing_             = false;
    std::ptrdiff_t last_user_ = -1;

    static bool is_system(const ChatMessage& message) {
        return message.role == ChatRole::System || message.role == ChatRole::Developer;
    }

    void flush() {
        if (literal_.empty()) { return; }
        const std::vector<int> ids = resources_.tokenizer->encode(literal_, {.parse_added_tokens = false});
        out_.ids.insert(out_.ids.end(), ids.begin(), ids.end());
        out_.generated.resize(out_.ids.size(), writing_ ? 1U : 0U);
        if (keep_text_) { out_.text += literal_; }
        literal_.clear();
    }
    void control(TokenId id) {
        flush();
        out_.ids.push_back(id);
        out_.generated.push_back(writing_ ? 1U : 0U);
        if (keep_text_) { out_.text += resources_.tokenizer->decode_token_bytes(id); }
    }
    void literal(std::string_view text) { literal_ += text; }
    void writing(bool value) {
        flush();
        writing_ = value;
    }

    void header(std::string_view role) {
        control(c_.start);
        literal(role);
        control(c_.middle);
    }

    // The declarations of one LoadedTools part, a line each.
    void loaded_tools(const MessagePart& part) {
        for (const std::string& source : part.tool_jsons) {
            literal(tool_to_json(tool_function(parse_tool(source))));
            literal("\n");
        }
    }

    void content(const ChatMessage& message) {
        bool tools_open = false;
        for (const MessagePart& part : message.parts) {
            const bool loads = part.kind == MessagePartKind::LoadedTools;
            if (loads != tools_open) {
                literal(loads ? "<tools>\n" : "</tools>");
                tools_open = loads;
            }
            switch (part.kind) {
            case MessagePartKind::Text: literal(part.text); break;
            case MessagePartKind::LoadedTools: loaded_tools(part); break;
            case MessagePartKind::Media:
                throw RequestError(RequestErrorKind::InvalidMedia,
                                   "this Hy4.1 Flash engine is text only: images and video are not supported");
            }
        }
        if (tools_open) { literal("</tools>"); }
    }

    static bool has_content(const ChatMessage& message) {
        return std::any_of(message.parts.begin(), message.parts.end(), [](const MessagePart& part) {
            return part.kind != MessagePartKind::Text || !part.text.empty();
        });
    }

    void tools_prompt() {
        literal("# Tools\n\nYou may call one or more functions to assist with the user query."
                "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        bool first = true;
        for (const std::string& source : input_.options.tool_jsons) {
            const PythonJson tool       = parse_tool(source);
            const PythonJson& function  = tool_function(tool);
            const PythonJson* deferred = function.find("defer_loading");
            if (deferred != nullptr && deferred->truthy()) { continue; }
            if (!first) { literal("\n"); }
            first = false;
            literal(tool_to_json(function));
        }
        literal("\n</tools>\n\nFor function call returns, you should first print ");
        control(c_.begin_calls);
        literal("\nFor each function call, you should return object like:\n");
        control(c_.begin_call);
        literal("{function-name}");
        for (const std::string_view number : {"1", "2"}) {
            control(c_.begin_key);
            literal("{arg-key-");
            literal(number);
            literal("}");
            control(c_.end_key);
            control(c_.begin_value);
            literal("{arg-value-");
            literal(number);
            literal("}");
            control(c_.end_value);
        }
        literal("...");
        control(c_.end_call);
        literal("\nAt the end of function call returns, you should print ");
        control(c_.end_calls);
    }

    void leading_system_turn(const ChatMessage* message) {
        header("system");
        // Tools that are all deferred still need the call format, as the template prints it for a
        // list whose every entry has defer_loading.
        const bool tools = has_tools(input_.options);
        if (tools) { tools_prompt(); }
        if (message != nullptr) {
            if (tools && has_content(*message)) { literal("\n\n"); }
            content(*message);
        }
        control(c_.reasoning_mode);
        literal("reasoning_effort:");
        literal(settings_.effort == Effort::NoThink ? "no_think" : "high");
        control(c_.end);
        out_.tap_frontiers.push_back(static_cast<std::uint32_t>(out_.ids.size()));
    }

    void assistant_turn(const ChatMessage& message, bool after_last_user, bool open) {
        header("assistant");
        const bool thinks = settings_.effort != Effort::NoThink;
        const bool reasons =
            thinks && (settings_.preserve_thinking || after_last_user) && !message.reasoning_content.empty();
        const bool has_text = has_content(message);
        control(c_.begin_think);
        if (reasons) {
            writing(true);
            literal(message.reasoning_content);
        }
        // An open turn without content continues where it stopped: inside the reasoning.
        if (open && !has_text && thinks) {
            writing(false);
            out_.opens_reasoning = true;
            return;
        }
        control(c_.end_think);
        writing(true);
        content(message);
        if (!message.tool_calls.empty()) { calls(message.tool_calls); }
        if (!open) { control(c_.end); }
        writing(false);
    }

    void calls(const std::vector<ToolCall>& calls) {
        control(c_.begin_calls);
        for (const ToolCall& call : calls) {
            control(c_.begin_call);
            literal(call.name);
            PythonJson arguments{.kind = PythonJson::Kind::Object};
            if (!call.arguments_json.empty()) {
                try {
                    arguments = parse_python_json(call.arguments_json);
                } catch (const std::invalid_argument& error) {
                    refuse("tool call '" + call.name + "': arguments: " + error.what());
                }
                if (!arguments.is_object()) {
                    refuse("tool call '" + call.name + "': arguments must be a JSON object");
                }
            }
            for (const auto& [key, value] : arguments.members) {
                control(c_.begin_key);
                literal(key);
                control(c_.end_key);
                control(c_.begin_value);
                if (value.is_string()) {
                    literal(value.text);
                } else {
                    std::string json;
                    value.dump(json);
                    literal(json);
                }
                control(c_.end_value);
            }
            control(c_.end_call);
        }
        control(c_.end_calls);
    }

    // Empty when an id is missing or used twice: the results then keep their own order.
    static std::vector<std::string_view> tool_call_ids(const ChatMessage& message) {
        std::vector<std::string_view> ids;
        for (const ToolCall& call : message.tool_calls) {
            if (call.id.empty() || std::find(ids.begin(), ids.end(), call.id) != ids.end()) { return {}; }
            ids.push_back(call.id);
        }
        return ids;
    }

    // One turn for a run of tool messages, in the order of the calls they answer when every id
    // matches exactly one result, else as given.
    void tool_turn(std::span<const ChatMessage> messages, std::span<const std::string_view> call_ids) {
        std::vector<const ChatMessage*> order;
        if (call_ids.size() == messages.size()) {
            for (const std::string_view id : call_ids) {
                const auto matches = [&](const ChatMessage& message) { return message.tool_call_id == id; };
                if (std::count_if(messages.begin(), messages.end(), matches) != 1) {
                    order.clear();
                    break;
                }
                order.push_back(&*std::find_if(messages.begin(), messages.end(), matches));
            }
        }
        if (order.empty()) {
            for (const ChatMessage& message : messages) { order.push_back(&message); }
        }
        header("tool");
        for (const ChatMessage* message : order) {
            control(c_.begin_tool_response);
            content(*message);
            control(c_.end_tool_response);
        }
        control(c_.end);
    }
};

} // namespace

PromptSettings resolve_settings(const PromptOptions& options) {
    PythonJson kwargs{.kind = PythonJson::Kind::Object};
    if (!options.chat_template_kwargs_json.empty()) {
        try {
            kwargs = parse_python_json(options.chat_template_kwargs_json);
        } catch (const std::invalid_argument& error) {
            refuse(std::string("chat_template_kwargs: ") + error.what());
        }
        if (!kwargs.is_object()) { refuse("chat_template_kwargs must be a JSON object"); }
    }
    const auto merge_bool = [&](std::string_view key, std::optional<bool> value) {
        const PythonJson* nested = kwargs.find(key);
        if (nested == nullptr || nested->kind == PythonJson::Kind::Null) { return value; }
        if (nested->kind != PythonJson::Kind::Boolean) { refuse(std::string(key) + " must be a boolean"); }
        if (value && *value != nested->boolean) { refuse("conflicting " + std::string(key) + " values"); }
        return std::optional<bool>(nested->boolean);
    };
    // Template switches whose job PromptContinuationMode does here.
    for (const std::string_view key : {"raw_last_assistant", "fallback_strategy"}) {
        const PythonJson* value = kwargs.find(key);
        if (value != nullptr && value->truthy()) {
            refuse("chat_template_kwargs." + std::string(key) + " is not supported; continue the final message instead");
        }
    }

    std::optional<Effort> effort;
    if (options.reasoning_effort) {
        effort = *options.reasoning_effort == ReasoningEffort::None ? Effort::NoThink : Effort::High;
    }
    if (const PythonJson* nested = kwargs.find("reasoning_effort");
        nested != nullptr && nested->kind != PythonJson::Kind::Null) {
        const auto known = [&](std::initializer_list<std::string_view> names) {
            return nested->is_string() && std::find(names.begin(), names.end(), nested->text) != names.end();
        };
        Effort value = Effort::High;
        if (known({"none", "no_think"})) {
            value = Effort::NoThink;
        } else if (!known({"minimal", "low", "medium", "high", "xhigh", "max"})) {
            refuse("reasoning_effort must be one of none, no_think, minimal, low, medium, high, xhigh, max");
        }
        if (effort && *effort != value) { refuse("conflicting reasoning_effort values"); }
        effort = value;
    }
    if (const auto thinking = merge_bool("enable_thinking", options.enable_thinking)) {
        const Effort value = *thinking ? Effort::High : Effort::NoThink;
        if (effort && *effort != value) { refuse("reasoning_effort conflicts with enable_thinking"); }
        effort = value;
    }
    std::optional<bool> preserve = merge_bool("preserve_thinking", options.preserve_thinking);
    preserve                     = merge_bool("preserved_thinking", preserve); // the template's own name
    return {.effort            = effort.value_or(Effort::High),
            .preserve_thinking = preserve.value_or(has_tools(options))};
}

EncodedPrompt encode_prompt(const PromptInput& input, const FrontendResources& resources,
                            const PromptSettings& settings, bool keep_text,
                            const std::function<void()>& checkpoint) {
    return Renderer(input, resources, settings, keep_text, checkpoint).run();
}

} // namespace infernix::models::hy4_flash::frontend
