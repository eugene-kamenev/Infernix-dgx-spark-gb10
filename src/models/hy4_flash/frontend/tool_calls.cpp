#include "models/hy4_flash/frontend/tool_calls.h"

#include "models/output_text.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kSpace = " \t\r\n";

bool blank(std::string_view text) { return text.find_first_not_of(kSpace) == std::string_view::npos; }

std::string_view trim(std::string_view text) {
    const std::size_t first = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos) { return {}; }
    return text.substr(first, text.find_last_not_of(kSpace) - first + 1);
}

std::uint8_t kind_bits(const Json& value) {
    switch (value.type()) {
    case Json::value_t::null: return ParameterType::Null;
    case Json::value_t::boolean: return ParameterType::Boolean;
    case Json::value_t::number_integer:
    case Json::value_t::number_unsigned: return ParameterType::Integer;
    case Json::value_t::number_float: return ParameterType::Number;
    case Json::value_t::string: return ParameterType::String;
    case Json::value_t::object: return ParameterType::Object;
    case Json::value_t::array: return ParameterType::Array;
    default: return 0;
    }
}

std::uint8_t named_bits(const Json& name) {
    if (!name.is_string()) { return 0; }
    const std::string& text = name.get_ref<const std::string&>();
    if (text == "null") { return ParameterType::Null; }
    if (text == "boolean") { return ParameterType::Boolean; }
    if (text == "integer") { return ParameterType::Integer; }
    if (text == "number") { return ParameterType::Integer | ParameterType::Number; }
    if (text == "string") { return ParameterType::String; }
    if (text == "object") { return ParameterType::Object; }
    if (text == "array") { return ParameterType::Array; }
    return 0;
}

// The types `schema` admits, or nullopt when it does not restrict them.
// Each reference is read once: a target still being read (a recursive schema) restricts nothing.
using ReadReferences = std::unordered_map<std::string, std::optional<std::uint8_t>>;
std::optional<std::uint8_t> schema_bits(const Json& schema, const Json& root, int depth, ReadReferences& read) {
    if (!schema.is_object() || depth > 32) { return std::nullopt; }
    std::optional<std::uint8_t> bits;
    const auto restrict = [&](std::optional<std::uint8_t> other) {
        if (other) { bits = static_cast<std::uint8_t>(bits.value_or(ParameterType::Any) & *other); }
    };
    if (const auto type = schema.find("type"); type != schema.end()) {
        std::uint8_t named = 0;
        if (type->is_array()) {
            for (const Json& name : *type) { named |= named_bits(name); }
        } else {
            named = named_bits(*type);
        }
        if (named != 0) { restrict(named); }
    }
    if (const auto ref = schema.find("$ref"); ref != schema.end() && ref->is_string()) {
        const std::string& target = ref->get_ref<const std::string&>();
        if (target.starts_with("#/")) {
            try {
                if (read.try_emplace(target).second) {
                    const auto bits_there =
                        schema_bits(root.at(Json::json_pointer(target.substr(1))), root, depth + 1, read);
                    read[target] = bits_there;
                }
                restrict(read[target]);
            } catch (const Json::exception&) {} // an unresolved reference says nothing
        }
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto branches = schema.find(key);
        if (branches == schema.end() || !branches->is_array() || branches->empty()) { continue; }
        std::uint8_t any = 0;
        for (const Json& branch : *branches) {
            any |= schema_bits(branch, root, depth + 1, read).value_or(ParameterType::Any);
        }
        restrict(any);
    }
    if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array()) {
        for (const Json& branch : *all) { restrict(schema_bits(branch, root, depth + 1, read)); }
    }
    if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
        std::uint8_t any = 0;
        for (const Json& value : *values) { any |= kind_bits(value); }
        restrict(any);
    }
    if (const auto value = schema.find("const"); value != schema.end()) { restrict(kind_bits(*value)); }
    if (!bits && schema.contains("properties")) { bits = ParameterType::Object; }
    if (!bits && schema.contains("items")) { bits = ParameterType::Array; }
    if (bits && schema.value("nullable", Json()) == Json(true)) { *bits |= ParameterType::Null; }
    return bits;
}

ParameterType schema_type(const Json& schema, const Json& root) {
    ReadReferences read;
    return {schema_bits(schema, root, 0, read).value_or(0)};
}

// The parameters of a list that may be behind references or an allOf, as in schema_bits(). Alternatives are not read.
void read_parameters(const Json& schema, const Json& root, std::set<const Json*>& seen, DeclaredTool& out) {
    if (!schema.is_object() || !seen.insert(&schema).second) { return; }
    if (const auto properties = schema.find("properties"); properties != schema.end() && properties->is_object()) {
        for (const auto& [name, property] : properties->items()) {
            const ParameterType type = schema_type(property, root);
            const auto [known, added] = out.types.emplace(name, type);
            if (added || type.bits == 0) { continue; }
            // Declared twice, in branches of an allOf: both hold. Types that exclude each other leave the first.
            std::uint8_t& bits = known->second.bits;
            if (bits == 0 || (bits & type.bits) != 0) { bits = bits == 0 ? type.bits : bits & type.bits; }
        }
    }
    for (std::string& name : required_properties(schema)) {
        if (std::find(out.required.begin(), out.required.end(), name) == out.required.end()) { out.required.push_back(std::move(name)); }
    }
    if (const auto other = schema.find("additionalProperties"); other != schema.end() && out.other.bits == 0) {
        out.other = schema_type(*other, root);
    }
    if (const auto ref = schema.find("$ref"); ref != schema.end() && ref->is_string()) {
        const std::string& target = ref->get_ref<const std::string&>();
        if (target.starts_with("#/")) {
            try {
                read_parameters(root.at(Json::json_pointer(target.substr(1))), root, seen, out);
            } catch (const Json::exception&) {} // an unresolved reference says nothing
        }
    }
    if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array()) {
        for (const Json& branch : *all) { read_parameters(branch, root, seen, out); }
    }
}

std::string json_string(std::string_view text) { return Json(text).dump(); }

// The inside of a JSON string.
std::string escaped(std::string_view text) {
    const std::string value = json_string(text);
    return value.substr(1, value.size() - 2);
}

// A bound or constant a double does not hold would be enforced as another number.
void refuse_inexact_numbers(const std::string& source, const std::string& name, std::size_t declaration) {
    const text::ParsedJsonNumbers parsed = text::parse_json_numbers(source);
    const std::string schema             = parsed.value.contains("function") ? "/function/parameters" : "/parameters";
    if (const auto pointer = text::inexact_schema_number(parsed, schema)) {
        throw RequestError(RequestErrorKind::UnsupportedJsonSchema,
                           "tool '" + name + "': a numeric schema value cannot be preserved by the JSON number representation",
                           "/" + std::to_string(declaration) + "/parameters" + pointer->substr(schema.size()),
                           RequestErrorSource::Tools);
    }
}

std::string valid_utf8(std::string pending) {
    std::string text = consume_generated_utf8(pending);
    if (!pending.empty()) { text += kUtf8Replacement; }
    return text;
}

} // namespace

const DeclaredTool* DeclaredTools::find(std::string_view name) const noexcept {
    for (const DeclaredTool& tool : tools) {
        if (tool.name == name) { return &tool; }
    }
    return nullptr;
}

std::shared_ptr<const DeclaredTools> parse_declared_tools(const PromptOptions& options) {
    auto out          = std::make_shared<DeclaredTools>();
    out->open         = options.open_tool_names;
    std::size_t index = 0;
    for (const auto* list : {&options.tool_jsons, &options.deferred_tool_jsons}) {
        const bool listed = list == &options.tool_jsons;
        for (const std::string& source : *list) {
            const std::size_t declaration = index++;
            Json tool;
            try {
                tool = Json::parse(source);
            } catch (const Json::exception& error) {
                throw std::invalid_argument(std::string("hy4_flash: malformed tool declaration: ") + error.what());
            }
            const Json& function = tool.is_object() && tool.contains("function") ? tool["function"] : tool;
            if (!function.is_object() || !function.contains("name") || !function["name"].is_string()) {
                throw std::invalid_argument("hy4_flash: a tool declaration needs a string name");
            }
            DeclaredTool declared;
            declared.name              = function["name"].get<std::string>();
            declared.declaration_index = declaration;
            declared.strict            = function.value("strict", Json()) == Json(true);
            const std::vector<std::string>& gone = options.withdrawn_tool_names;
            if (listed && std::find(gone.begin(), gone.end(), declared.name) != gone.end()) { continue; }
            if (declared.strict) { refuse_inexact_numbers(source, declared.name, declaration); }
            const auto schema = function.find("parameters");
            if (declared.strict && schema != function.end() && !schema->is_object()) {
                throw RequestError(RequestErrorKind::InvalidToolConstraint, "tool '" + declared.name + "': parameters must be a JSON object",
                                   "/" + std::to_string(declaration) + "/parameters", RequestErrorSource::Tools);
            }
            if (schema != function.end() && schema->is_object()) {
                declared.parameters = schema->dump();
                std::set<const Json*> seen;
                read_parameters(*schema, *schema, seen, declared);
            }
            out->tools.push_back(std::move(declared));
        }
    }
    if (out->tools.empty() && !out->open) { return nullptr; }
    return out;
}

std::string argument_json(std::string_view raw, ParameterType type, bool& mismatch) {
    if (type.text_only()) { return json_string(raw); }
    std::string value(trim(raw));
    if ((type.bits & ParameterType::Boolean) != 0) { // Python's spelling
        if (value == "True") { value = "true"; }
        if (value == "False") { value = "false"; }
    }
    std::uint8_t kind = 0;
    // accept() skips a byte order mark and stops at a NUL, neither of which JSON has.
    const bool json = !value.empty() && std::string_view("-0123456789tfn\"{[").find(value.front()) != std::string_view::npos &&
                      value.find('\0') == std::string::npos && Json::accept(value);
    if (json) {
        switch (value.front()) {
        case 'n': kind = ParameterType::Null; break;
        case 't':
        case 'f': kind = ParameterType::Boolean; break;
        case '"': kind = ParameterType::String; break;
        case '{': kind = ParameterType::Object; break;
        case '[': kind = ParameterType::Array; break;
        default:
            kind = value.find_first_of(".eE") == std::string::npos ? ParameterType::Integer : ParameterType::Number;
            // JSON Schema counts 5.0 as an integer.
            if (kind == ParameterType::Number && (type.bits & ParameterType::Number) == 0 &&
                (type.bits & ParameterType::Integer) != 0) {
                const std::size_t fraction = value.find('.');
                if (fraction != std::string::npos &&
                    value.find_first_not_of('0', fraction + 1) == std::string::npos) {
                    kind = ParameterType::Integer;
                }
            }
        }
    }
    const bool takes_string = (type.bits & ParameterType::String) != 0;
    // A string is raw text: quotes the model wrote are part of it.
    if (kind == ParameterType::String && takes_string) { return json_string(raw); }
    if ((kind & type.bits) != 0) { return value; }
    if (takes_string) { return json_string(raw); }
    mismatch = true;
    return kind != 0 ? value : json_string(raw);
}

void ToolCallParser::open_call(std::string_view bytes) {
    state_     = State::Name;
    held_      = Held::None;
    named_     = false;
    raw_       = bytes;
    tool_      = nullptr;
    markers_    = 0;
    mismatches_ = 0;
    space_.clear();
    held_text_.clear();
    text_.clear();
    pending_utf8_.clear();
    arguments_.clear();
    keys_.clear();
}

void ToolCallParser::arguments(std::string text, Output& out) {
    if (text.empty()) { return; }
    arguments_ += text;
    if (out.deltas.empty() || out.deltas.back().index != calls_.size() || out.deltas.back().complete) {
        out.deltas.push_back({.index = static_cast<std::uint32_t>(calls_.size())});
    }
    out.deltas.back().arguments += text;
}

bool ToolCallParser::take_name(const DeclaredTools& tools, Output& out) {
    const std::string name(trim(valid_utf8(text_)));
    text_.clear();
    tool_ = tools.find(name);
    if (tool_ == nullptr && !(tools.open && !name.empty() && name.find_first_of(kSpace) == std::string::npos)) {
        refuse(name.empty() ? ToolCallParseFallbackReason::InvalidToolName
                            : ToolCallParseFallbackReason::UndeclaredTool,
               out);
        return false;
    }
    out.deltas.push_back({.index = static_cast<std::uint32_t>(calls_.size()), .name = name});
    named_ = true;
    name_  = name;
    return true;
}

void ToolCallParser::begin_value(Output& out) {
    type_ = {};
    if (tool_ != nullptr) {
        const auto declared = tool_->types.find(key_);
        type_               = declared != tool_->types.end() ? declared->second : tool_->other;
    }
    arguments((arguments_.empty() ? "{" : ",") + json_string(key_) + (type_.text_only() ? ":\"" : ":"), out);
    text_.clear();
    pending_utf8_.clear();
    state_ = State::Value;
}

void ToolCallParser::value_text(std::string_view bytes, Output& out) {
    if (!type_.text_only()) {
        text_ += bytes;
        return;
    }
    pending_utf8_ += bytes;
    arguments(escaped(consume_generated_utf8(pending_utf8_)), out);
}

void ToolCallParser::end_value(Output& out) {
    if (type_.text_only()) {
        if (!pending_utf8_.empty()) { arguments(escaped(kUtf8Replacement), out); }
        pending_utf8_.clear();
        arguments("\"", out);
    } else {
        bool mismatch = false;
        arguments(argument_json(valid_utf8(std::move(text_)), type_, mismatch), out);
        if (mismatch) { ++mismatches_; }
        text_.clear();
    }
    state_ = State::Arguments;
}

void ToolCallParser::end_call(Output& out) {
    arguments(arguments_.empty() ? "{}" : "}", out);
    out.deltas.back().complete = true;
    if (tool_ != nullptr && omits_required(arguments_, tool_->required)) { ++diagnostics_.required_arguments_missing; }
    calls_.push_back({.name = std::move(name_), .arguments_json = std::move(arguments_)});
    ++diagnostics_.structured_call_count;
    diagnostics_.native_markers_in_arguments += markers_;
    diagnostics_.schema_mismatch_arguments += mismatches_;
    arguments_.clear();
    raw_.clear();
    state_ = State::Region;
}

// The open call becomes content. A call whose name is already out stays incomplete there, and must
// be the turn's last one, so the rest of the turn is content too.
void ToolCallParser::refuse(ToolCallParseFallbackReason reason, Output& out) {
    if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None ||
        diagnostics_.fallback_reason == ToolCallParseFallbackReason::TrailingContent) {
        diagnostics_.fallback_reason = reason;
    }
    out.content += raw_;
    raw_.clear();
    held_  = Held::None;
    state_ = named_ ? State::Broken : State::Refused;
}

void ToolCallParser::outside_text(std::string_view bytes, Output& out) {
    if (blank(bytes)) {
        space_ += bytes;
        return;
    }
    if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
        diagnostics_.fallback_reason = ToolCallParseFallbackReason::TrailingContent;
    }
    out.content += space_;
    out.content += bytes;
    space_.clear();
}

void ToolCallParser::feed(const ControlTokens& c, const DeclaredTools& tools, TokenId token, bool marker,
                          std::string_view bytes, Output& out) {
    switch (state_) {
    case State::Broken: out.content += bytes; return;
    case State::Refused:
        if (token == c.begin_call) {
            open_call(bytes);
        } else {
            out.content += bytes;
            if (token == c.end_call) { state_ = State::Region; }
            if (token == c.end_calls) {
                state_           = State::Content;
                explicit_region_ = false;
            }
        }
        return;
    case State::Content:
    case State::Region:
        if (token == c.begin_calls && !explicit_region_) {
            diagnostics_.marker_seen = true;
            explicit_region_         = true;
            state_                   = State::Region;
            space_.clear();
        } else if (token == c.begin_call) {
            diagnostics_.marker_seen = true;
            open_call(bytes);
        } else if (token == c.end_calls && explicit_region_) {
            explicit_region_ = false;
            space_.clear();
        } else {
            outside_text(bytes, out);
        }
        return;
    default: break;
    }

    raw_ += bytes;
    if (held_ != Held::None) {
        if (!marker && blank(bytes)) {
            held_text_ += bytes;
            return;
        }
        const Held held = std::exchange(held_, Held::None);
        if (held == Held::ValueEnd && (token == c.begin_key || token == c.end_call)) {
            held_text_.clear();
            end_value(out); // now in Arguments, which reads this token
        } else if (held == Held::CallEnd && (token == c.begin_call || token == c.end_calls)) {
            refuse(ToolCallParseFallbackReason::MalformedStructure, out);
            return;
        } else {
            ++markers_;
            value_text(std::exchange(held_text_, {}), out);
        }
    }
    const auto malformed = [&] { refuse(ToolCallParseFallbackReason::MalformedStructure, out); };
    switch (state_) {
    case State::Name:
        if (token == c.begin_key) {
            if (take_name(tools, out)) { state_ = State::Key; }
        } else if (token == c.end_call) {
            if (take_name(tools, out)) {
                end_call(out);
            } else {
                state_ = State::Region; // refused, and already at its end
            }
        } else if (marker) {
            malformed();
            if (token == c.end_calls) {
                state_           = State::Content;
                explicit_region_ = false;
            }
        } else {
            text_ += bytes;
        }
        return;
    case State::Arguments:
        if (token == c.begin_key) {
            text_.clear();
            state_ = State::Key;
        } else if (token == c.end_call) {
            end_call(out);
        } else if (marker || !blank(bytes)) {
            malformed();
        }
        return;
    case State::Key:
        if (token == c.end_key) {
            key_ = valid_utf8(std::move(text_));
            text_.clear();
            // As the name: white space around it is the model's, unless the schema has it.
            if (tool_ == nullptr || !tool_->types.contains(key_)) { key_ = std::string(trim(key_)); }
            if (key_.empty()) {
                malformed();
            } else if (!keys_.insert(key_).second) {
                refuse(ToolCallParseFallbackReason::DuplicateParameter, out);
            } else {
                state_ = State::AwaitValue;
            }
        } else if (marker) {
            malformed();
        } else {
            text_ += bytes;
        }
        return;
    case State::AwaitValue:
        if (token == c.begin_value) {
            begin_value(out);
        } else if (marker || !blank(bytes)) {
            malformed();
        }
        return;
    case State::Value:
        if (token == c.end_value || token == c.end_call) {
            held_      = token == c.end_value ? Held::ValueEnd : Held::CallEnd;
            held_text_ = bytes;
            return;
        }
        if (marker) { ++markers_; }
        value_text(bytes, out);
        return;
    default: return;
    }
}

void ToolCallParser::finish(bool truncated, Output& out) {
    switch (state_) {
    case State::Name:
    case State::Arguments:
    case State::Key:
    case State::AwaitValue:
    case State::Value:
        // Cut after complete calls: they stand and the rest is dropped, as in the other frontends.
        if (truncated && !calls_.empty()) {
            if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
                diagnostics_.fallback_reason = ToolCallParseFallbackReason::TruncatedTail;
            }
            raw_.clear();
            state_ = State::Broken;
        } else {
            refuse(truncated ? ToolCallParseFallbackReason::TruncatedTail
                             : ToolCallParseFallbackReason::MalformedStructure,
                   out);
        }
        return;
    default: return;
    }
}

} // namespace infernix::models::hy4_flash
