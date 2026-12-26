// infernix::models::nemochonk - the Mistral V15 chat encoding (mistral-common's
// InstructTokenizerV15 + its normalizer): the message normalization, the control-token framing and
// the reference json.dumps form of the tools, model settings and tool arguments.

#include "models/nemochonk/frontend/prompt.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::nemochonk::frontend {
namespace {

struct Chunk {
    bool thinking = false;
    std::string text;
    std::optional<std::size_t> image_index;
};

struct Message {
    ChatRole role = ChatRole::User;
    std::vector<Chunk> chunks; // assistant: Think/Text in order; user/system/tool: Text/Image
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

ChatRole canonical_role(ChatRole role) {
    return role == ChatRole::Developer ? ChatRole::System : role;
}

std::vector<Message> build_messages(const PromptInput& input, const PromptEncodingOptions& options,
                                    std::vector<const OwnedMedia*>& media_parts) {
    std::vector<Message> out;
    out.reserve(input.messages.size());
    for (const ChatMessage& source : input.messages) {
        Message message;
        message.role = canonical_role(source.role);
        // NemoChonk (Mistral V15) always retains assistant reasoning across turns (never strips
        // [THINK] chunks from conversation history, matching mistral-common InstructTokenizerV15).
        if (message.role == ChatRole::Assistant && !source.reasoning_content.empty()) {
            message.chunks.push_back(Chunk{.thinking = true, .text = source.reasoning_content});
        }
        for (const MessagePart& part : source.parts) {
            if (part.kind == MessagePartKind::Text) {
                message.chunks.push_back(Chunk{.thinking = false, .text = part.text});
            } else if (part.kind == MessagePartKind::Media) {
                if (!options.vision.has_value()) {
                    throw RequestError(RequestErrorKind::InvalidMedia,
                                       "nemochonk: image inputs require --vision");
                }
                if (part.media.kind != MediaKind::Image) {
                    throw RequestError(RequestErrorKind::InvalidMedia,
                                       "nemochonk: only image inputs are supported");
                }
                const std::size_t idx = media_parts.size();
                media_parts.push_back(&part.media);
                message.chunks.push_back(Chunk{.thinking = false, .text = {}, .image_index = idx});
            } else {
                throw std::invalid_argument("nemochonk frontend: unsupported message part");
            }
        }
        if (message.role == ChatRole::Assistant) {
            message.tool_calls = source.tool_calls;
            if (message.chunks.empty() && message.tool_calls.empty()) {
                throw std::invalid_argument("nemochonk frontend: an assistant message needs content or tool calls");
            }
        } else if (message.role == ChatRole::Tool && source.tool_call_id.empty()) {
            throw std::invalid_argument("nemochonk frontend: a tool message needs its tool_call_id");
        }
        message.tool_call_id = source.tool_call_id;
        out.push_back(std::move(message));
    }
    return out;
}

// The reference's _aggregate_content_chunks_impl with V15's separators: adjacent text chunks
// inside one message join with "", text across consecutive messages with "\n\n" (only while a text
// run is open; a thinking chunk closes it). The result is a list of chunks with text runs merged.
std::vector<Chunk> coalesce(const std::vector<Message>& group) {
    std::vector<Chunk> out;
    std::string text;
    bool have_text = false;
    const auto flush = [&]() {
        if (!have_text) { return; }
        out.push_back(Chunk{.thinking = false, .text = std::move(text)});
        text.clear();
        have_text = false;
    };
    for (const Message& message : group) {
        bool new_message = have_text;
        for (const Chunk& chunk : message.chunks) {
            if (chunk.thinking || chunk.image_index.has_value()) {
                flush();
                out.push_back(chunk);
                continue;
            }
            if (chunk.text.empty()) { continue; }
            if (!have_text) {
                text = chunk.text;
                have_text = true;
            } else if (new_message) {
                text += "\n\n";
                text += chunk.text;
            } else {
                text += chunk.text;
            }
            new_message = false;
        }
    }
    flush();
    return out;
}

// The reference normalizer: consecutive same-role user/assistant messages merge; system messages
// stay in place, one block each; a tool block's results are stably ordered by the preceding
// assistant's tool-call ids. The latest call ids accumulate across assistant turns and clear when
// a tool block ends, as InstructRequestNormalizerV13._aggregate_messages does.
std::vector<Message> normalize_messages(std::vector<Message> messages) {
    std::vector<Message> out;
    std::vector<std::string> latest_call_ids;
    std::size_t begin = 0;
    while (begin < messages.size()) {
        const ChatRole role = messages[begin].role;
        if (role == ChatRole::System) {
            out.push_back(std::move(messages[begin]));
            ++begin;
            continue;
        }
        std::size_t end = begin;
        while (end < messages.size() && messages[end].role == role) { ++end; }
        std::vector<Message> group(messages.begin() + static_cast<std::ptrdiff_t>(begin),
                                   messages.begin() + static_cast<std::ptrdiff_t>(end));
        if (role == ChatRole::User) {
            Message merged;
            merged.role = role;
            merged.chunks = coalesce(group);
            out.push_back(std::move(merged));
        } else if (role == ChatRole::Assistant) {
            Message merged;
            merged.role = role;
            merged.chunks = coalesce(group);
            for (const Message& message : group) {
                merged.tool_calls.insert(merged.tool_calls.end(), message.tool_calls.begin(),
                                         message.tool_calls.end());
            }
            for (const ToolCall& call : merged.tool_calls) { latest_call_ids.push_back(call.id); }
            out.push_back(std::move(merged));
        } else { // Tool
            const auto position = [&](const std::string& id) {
                const auto found = std::find(latest_call_ids.begin(), latest_call_ids.end(), id);
                return static_cast<std::size_t>(found - latest_call_ids.begin());
            };
            std::vector<std::pair<std::size_t, Message>> ordered;
            ordered.reserve(group.size());
            for (Message& message : group) {
                Message result;
                result.role = role;
                result.tool_call_id = message.tool_call_id;
                result.chunks = coalesce({message});
                ordered.emplace_back(position(message.tool_call_id), std::move(result));
            }
            std::stable_sort(ordered.begin(), ordered.end(),
                             [](const auto& left, const auto& right) { return left.first < right.first; });
            for (auto& item : ordered) { out.push_back(std::move(item.second)); }
            latest_call_ids.clear();
        }
        begin = end;
    }
    return out;
}

} // namespace

static void dump_json_string(const std::string& value, std::string& out) {
    out.push_back('"');
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned int>(c));
                out += buffer;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
}

std::string python_json_dump(const Json& value) {
    std::string out;
    switch (value.type()) {
    case Json::value_t::null: out = "null"; break;
    case Json::value_t::boolean: out = value.get<bool>() ? "true" : "false"; break;
    case Json::value_t::number_integer:
    case Json::value_t::number_unsigned: out = value.dump(); break;
    case Json::value_t::number_float: out = value.dump(); break;
    case Json::value_t::string: dump_json_string(value.get<std::string>(), out); break;
    case Json::value_t::array: {
        out.push_back('[');
        bool first = true;
        for (const Json& item : value) {
            if (!first) { out += ", "; }
            first = false;
            out += python_json_dump(item);
        }
        out.push_back(']');
        break;
    }
    case Json::value_t::object: {
        out.push_back('{');
        bool first = true;
        for (const auto& [key, item] : value.items()) {
            if (!first) { out += ", "; }
            first = false;
            dump_json_string(key, out);
            out += ": ";
            out += python_json_dump(item);
        }
        out.push_back('}');
        break;
    }
    default: throw std::invalid_argument("nemochonk prompt: unsupported JSON value");
    }
    return out;
}

namespace {

// The reference's Tool.from_openai + Tool.model_dump(exclude={"function": {"strict": True}}):
// the tool keeps type and function; the function keeps name, description (default "") and
// parameters (default {}), in that order; unknown members and strict are dropped.
std::string tools_json(const std::vector<std::string>& tool_jsons) {
    Json tools = Json::array();
    for (const std::string& source : tool_jsons) {
        Json tool;
        try {
            tool = Json::parse(source);
        } catch (const nlohmann::json::exception& error) {
            throw std::invalid_argument(std::string("nemochonk frontend: malformed tool JSON: ") + error.what());
        }
        if (!tool.is_object()) {
            throw std::invalid_argument("nemochonk frontend: a tool declaration must be a JSON object");
        }
        if (!tool.contains("function")) {
            Json wrapped = Json::object();
            wrapped["type"]     = "function";
            wrapped["function"] = std::move(tool);
            tool                = std::move(wrapped);
        }
        if (!tool.contains("function") || !tool["function"].is_object()) {
            throw std::invalid_argument("nemochonk frontend: a tool declaration needs a function object");
        }
        const Json& function = tool["function"];
        if (!function.contains("name") || !function["name"].is_string()) {
            throw std::invalid_argument("nemochonk frontend: a tool function needs a string name");
        }
        Json out     = Json::object();
        out["type"]  = "function";
        Json normalized = Json::object();
        normalized["name"] = function["name"].get<std::string>();
        if (function.contains("description") && !function["description"].is_null()) {
            if (!function["description"].is_string()) {
                throw std::invalid_argument("nemochonk frontend: a tool description must be a string");
            }
            normalized["description"] = function["description"].get<std::string>();
        } else {
            normalized["description"] = std::string();
        }
        if (function.contains("parameters") && !function["parameters"].is_null()) {
            if (!function["parameters"].is_object()) {
                throw std::invalid_argument("nemochonk frontend: tool parameters must be a JSON object");
            }
            normalized["parameters"] = function["parameters"];
        } else {
            normalized["parameters"] = Json::object();
        }
        out["function"] = std::move(normalized);
        tools.push_back(std::move(out));
    }
    return python_json_dump(tools);
}

// The reference's _normalize_json_content + _prepare_function_call: an empty argument string is
// "{}", a valid JSON value is rendered with Python's json.dumps, and anything else is a string.
std::string normalized_arguments(const std::string& source) {
    if (source.empty()) { return "{}"; }
    try {
        return python_json_dump(Json::parse(source));
    } catch (const nlohmann::json::exception&) {
        return python_json_dump(Json(source));
    }
}

class Encoder {
public:
    Encoder(const FrontendResources& resources, PromptEncodingOptions options, EncodedPrompt& out)
        : resources_(resources), options_(std::move(options)), out_(out) {}

    void encode(const PromptInput& input) {
        media_parts_.clear();
        const std::vector<Message> messages =
            normalize_messages(build_messages(input, options_, media_parts_));
        if (options_.continue_final_assistant) {
            if (messages.empty() || messages.back().role != ChatRole::Assistant) {
                throw std::invalid_argument(
                    "nemochonk frontend: assistant continuation requires a final assistant message");
            }
            for (const Chunk& chunk : messages.back().chunks) {
                if (chunk.image_index.has_value()) {
                    throw std::invalid_argument(
                        "nemochonk frontend: assistant continuation cannot include media");
                }
            }
        }
        const auto first_user = std::find_if(messages.begin(), messages.end(), [](const Message& m) {
            return m.role == ChatRole::User;
        });
        control(resources_.controls.bos);
        const bool has_user = (first_user != messages.end());
        for (auto it = messages.begin(); it != messages.end(); ++it) {
            switch (it->role) {
            case ChatRole::System: encode_system(*it, !has_user); break;
            case ChatRole::User: encode_user(*it, it == first_user, input); break;
            case ChatRole::Assistant:
                encode_assistant(*it,
                                 options_.continue_final_assistant && std::next(it) == messages.end());
                break;
            case ChatRole::Tool: encode_tool(*it); break;
            case ChatRole::Developer: break; // canonicalized in build_messages
            }
        }
        std::sort(out_.tap_frontiers.begin(), out_.tap_frontiers.end());
        out_.tap_frontiers.erase(std::unique(out_.tap_frontiers.begin(), out_.tap_frontiers.end()),
                                 out_.tap_frontiers.end());
    }

private:
    const FrontendResources& resources_;
    PromptEncodingOptions options_;
    EncodedPrompt& out_;
    std::vector<const OwnedMedia*> media_parts_;
    bool writing_ = false;

    void record_tap() {
        if (!out_.ids.empty()) {
            out_.tap_frontiers.push_back(static_cast<std::uint32_t>(out_.ids.size()));
        }
    }

    void control(int id) {
        out_.ids.push_back(id);
        out_.generated.push_back(writing_ ? 1U : 0U);
    }

    void text(std::string_view source) {
        const std::vector<int> ids =
            resources_.tokenizer->encode(source, {.parse_added_tokens = false});
        for (const int id : ids) {
            out_.ids.push_back(id);
            out_.generated.push_back(writing_ ? 1U : 0U);
        }
    }

    void encode_chunks(const std::vector<Chunk>& chunks, bool allow_thinking) {
        for (const Chunk& chunk : chunks) {
            if (chunk.image_index.has_value()) {
                const auto m_start = std::chrono::steady_clock::now();
                const OwnedMedia& media = *media_parts_[*chunk.image_index];
                const std::uint32_t first = static_cast<std::uint32_t>(out_.ids.size());
                if (options_.inspect_media_only) {
                    const PixtralImageGrid grid =
                        options_.media_cache != nullptr
                            ? options_.media_cache->inspect_or_get_grid(
                                  media, *options_.vision, options_.vision_max_merged_tokens,
                                  options_.checkpoint)
                            : inspect_pixtral_image_grid(media, *options_.vision,
                                                         options_.vision_max_merged_tokens,
                                                         options_.checkpoint);
                    const int hm = grid.patch_height / grid.merge_size;
                    const int wm = grid.patch_width / grid.merge_size;
                    for (int r = 0; r < hm; ++r) {
                        for (int c = 0; c < wm; ++c) { control(resources_.controls.image); }
                        control(r + 1 < hm ? resources_.controls.image_break : resources_.controls.image_end);
                    }
                } else {
                    bool hit                = false;
                    PreparedVisionImage img = options_.media_cache != nullptr
                                                  ? options_.media_cache->process_or_get(
                                                        media, *options_.vision,
                                                        options_.vision_max_merged_tokens,
                                                        options_.checkpoint, &hit)
                                                  : process_pixtral_image(
                                                        media, *options_.vision,
                                                        options_.vision_max_merged_tokens,
                                                        options_.checkpoint);
                    const std::size_t patch_bytes =
                        img.patches ? img.patches->size() * sizeof(std::uint16_t) : 0U;
                    if (hit) {
                        ++out_.media_cache_hits;
                        out_.reused_patch_bytes += patch_bytes;
                    } else {
                        if (options_.media_cache != nullptr) { ++out_.media_cache_misses; }
                        out_.built_patch_bytes += patch_bytes;
                    }
                    img.first_token = first;
                    const int hm    = img.merged_height();
                    const int wm    = img.merged_width();
                    for (int r = 0; r < hm; ++r) {
                        for (int c = 0; c < wm; ++c) { control(resources_.controls.image); }
                        control(r + 1 < hm ? resources_.controls.image_break : resources_.controls.image_end);
                    }
                    img.token_count = static_cast<std::uint32_t>(out_.ids.size()) - first;
                    out_.images.push_back(std::move(img));
                }
                out_.media_preprocess_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - m_start).count();
                continue;
            }
            if (chunk.thinking) {
                if (!allow_thinking) {
                    throw std::invalid_argument("nemochonk frontend: unexpected reasoning chunk");
                }
                control(resources_.controls.begin_think);
                text(chunk.text);
                control(resources_.controls.end_think);
            } else {
                text(chunk.text);
            }
        }
    }

    void encode_system(const Message& message, bool tap_after) {
        control(resources_.controls.begin_system);
        encode_chunks(message.chunks, false);
        control(resources_.controls.end_system);
        if (tap_after) { record_tap(); }
    }

    void encode_user(const Message& message, bool first_user, const PromptInput& input) {
        if (first_user) {
            if (!input.options.tool_jsons.empty()) {
                control(resources_.controls.begin_tools);
                text(tools_json(input.options.tool_jsons));
                control(resources_.controls.end_tools);
            }
            Json settings = Json::object();
            if (options_.json_schema.has_value()) {
                settings["json_schema"] = *options_.json_schema;
            }
            settings["reasoning_effort"] = options_.reasoning_effort;
            control(resources_.controls.begin_model_settings);
            text(python_json_dump(settings));
            control(resources_.controls.end_model_settings);
            record_tap();
        }
        control(resources_.controls.begin_inst);
        // mistral_common V15 img_first: when a user turn has text followed by a single trailing
        // image, move that image to the front of the turn ([INST][IMG]...[IMG_END]<text>[/INST]).
        std::size_t n_img = 0;
        std::size_t n_text = 0;
        for (const Chunk& chunk : message.chunks) {
            if (chunk.image_index.has_value()) {
                ++n_img;
            } else if (!chunk.thinking && !chunk.text.empty()) {
                ++n_text;
            }
        }
        const bool img_first =
            n_img == 1U && n_text > 0U && !message.chunks.empty() &&
            message.chunks.back().image_index.has_value();
        if (img_first) {
            std::vector<Chunk> reordered;
            reordered.reserve(message.chunks.size());
            reordered.push_back(message.chunks.back());
            reordered.insert(reordered.end(), message.chunks.begin(),
                             std::prev(message.chunks.end()));
            encode_chunks(reordered, false);
        } else {
            encode_chunks(message.chunks, false);
        }
        control(resources_.controls.end_inst);
    }

    void encode_assistant(const Message& message, bool is_final_continuation) {
        writing_ = true;
        // mistral_common V15: pure-text assistant turns (without [THINK] chunks and not an open
        // continuation prefill) strip trailing ASCII spaces (' ') from the final text chunk.
        const bool has_thinking =
            std::any_of(message.chunks.begin(), message.chunks.end(),
                        [](const Chunk& chunk) { return chunk.thinking; });
        std::optional<std::size_t> strip_index;
        if (!is_final_continuation && !has_thinking) {
            for (std::size_t i = message.chunks.size(); i-- > 0;) {
                if (!message.chunks[i].thinking && !message.chunks[i].image_index.has_value()) {
                    if (!message.chunks[i].text.empty() && message.chunks[i].text.back() == ' ') {
                        strip_index = i;
                    }
                    break;
                }
            }
        }
        if (strip_index.has_value()) {
            std::vector<Chunk> trimmed = message.chunks;
            std::string& t             = trimmed[*strip_index].text;
            while (!t.empty() && t.back() == ' ') { t.pop_back(); }
            encode_chunks(trimmed, true);
        } else {
            encode_chunks(message.chunks, true);
        }
        for (const ToolCall& call : message.tool_calls) {
            control(resources_.controls.tool_calls);
            text(call.name);
            control(resources_.controls.args);
            text(normalized_arguments(call.arguments_json));
        }
        if (!is_final_continuation) { control(resources_.controls.eos); }
        writing_ = false;
    }

    void encode_tool(const Message& message) {
        control(resources_.controls.begin_tool_results);
        encode_chunks(message.chunks, false);
        control(resources_.controls.end_tool_results);
    }
};

} // namespace

EncodedPrompt encode_prompt(const PromptInput& input, const FrontendResources& resources,
                            const PromptEncodingOptions& options) {
    if (!resources.tokenizer) {
        throw std::invalid_argument("nemochonk frontend: the tokenizer resource is missing");
    }
    EncodedPrompt out;
    Encoder(resources, options, out).encode(input);
    return out;
}

} // namespace infernix::models::nemochonk::frontend
