#include "models/hy4_flash/frontend/strict_tools.h"

#include "models/output_text.h"
#include "text/json_schema.h"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <limits>
#include <set>
#include <string_view>
#include <utility>

namespace infernix::models::hy4_flash {
namespace {

using Json = nlohmann::ordered_json;

// Definitions that a compiled schema may name, see Document::standalone.
constexpr char kDocument[] = "infernix-document", kInteger[] = "infernix-integer", kNumber[] = "infernix-number";

// Compiling takes about 0.1 s for this many, but seconds for twice as many.
constexpr std::size_t kMaxChoices = 4096;

[[noreturn]] void refuse(const std::string& message, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer), RequestErrorSource::Tools);
}

bool annotation(std::string_view key) {
    for (const std::string_view name : {"title", "description", "default", "examples", "$comment", "deprecated", "readOnly",
                                        "writeOnly", "$schema", "$id", "$defs", "definitions"}) {
        if (key == name) { return true; }
    }
    return false;
}

// Whether `schema` admits every value.
bool unrestricted(const Json& schema) {
    if (schema.is_boolean()) { return schema.get<bool>(); }
    return std::all_of(schema.items().begin(), schema.items().end(), [](const auto& item) { return annotation(item.key()); });
}

class Document {
public:
    explicit Document(Json root) : root_(std::move(root)), respelled_(root_) {
        respell(respelled_);
        one_of_ = has_one_of(respelled_);
        bounded_ = respelled_;
        bound(bounded_, in_defs(kDocument));
    }

    [[nodiscard]] const Json& root() const { return resolved(root_); }

    // Follows a schema that is only a reference or a single allOf; the normalized document keeps every restricted
    // object behind one.
    [[nodiscard]] const Json& resolved(const Json& schema) const {
        std::set<const Json*> seen;
        const Json* at = &schema;
        while (at->is_object()) {
            if (!seen.insert(at).second) { refuse("a schema that is only a reference to itself admits nothing definite"); }
            if (const auto ref = at->find("$ref"); ref != at->end()) {
                at = &root_.at(Json::json_pointer(ref->get_ref<const std::string&>().substr(1)));
            } else if (const auto all = at->find("allOf"); all != at->end() && all->size() == 1) {
                at = &(*all)[0];
            } else {
                break;
            }
        }
        return *at;
    }

    // A schema below the root is compiled alone, so what its references name must come along: the whole document
    // becomes the definition kDocument, and "#/x" is respelled "#/$defs/<kDocument>/x".
    [[nodiscard]] std::string standalone(Json schema) const {
        const bool refers = respell(schema);
        if (has_one_of(schema) || (refers && one_of_)) { // bound() leaves no oneOf to check
            Json whole = schema;
            if (refers) { whole["$defs"][kDocument] = respelled_; }
            try {
                (void)text::build_json_grammar({.kind = OutputConstraintKind::JsonSchema, .source = whole.dump()});
            } catch (const RequestError& error) {
                throw RequestError(error.kind(), error.what(), {}, RequestErrorSource::Tools);
            }
        }
        if (bound(schema, "#") || refers) {
            if (refers) { schema["$defs"][kDocument] = bounded_; }
            schema["$defs"][kInteger] = whole_range("integer");
            schema["$defs"][kNumber]  = whole_range("number");
        }
        return schema.dump();
    }

private:
    Json root_, respelled_, bounded_;
    bool one_of_ = false;

    static std::string in_defs(const char* name) { return std::string("#/$defs/") + name; }
    static Json reference(std::string target) { return Json{{"$ref", std::move(target)}}; }

    // Calls visit(child, its path below `schema`) for the schemas directly inside one. Every other keyword holds data.
    template <typename Visit>
    static void children(Json& schema, const Visit& visit) {
        if (!schema.is_object()) { return; }
        for (auto& [key, value] : schema.items()) {
            const std::string path = "/" + key;
            if (key == "properties" || key == "$defs" || key == "definitions") {
                for (auto& [name, child] : value.items()) { visit(child, (Json::json_pointer(path) / name).to_string()); }
            } else if (key == "items" || key == "prefixItems" || key == "additionalItems" || key == "additionalProperties" || key == "anyOf" ||
                       key == "oneOf" || key == "allOf") {
                if (!value.is_array()) {
                    visit(value, path);
                    continue;
                }
                for (std::size_t i = 0; i < value.size(); ++i) { visit(value[i], path + "/" + std::to_string(i)); }
            }
        }
    }

    // Whether `schema` has references.
    static bool respell(Json& schema) {
        bool found = false;
        if (schema.is_object() && schema.contains("$ref")) {
            schema["$ref"] = in_defs(kDocument) + schema["$ref"].get_ref<const std::string&>().substr(1);
            found          = true;
        }
        children(schema, [&](Json& child, const std::string&) { found |= respell(child); });
        return found;
    }

    static bool has_one_of(Json& schema) {
        bool found = schema.is_object() && schema.contains("oneOf");
        children(schema, [&](Json& child, const std::string&) { found = found || has_one_of(child); });
        return found;
    }

    // Keeps numbers to those a double holds and integers to 64 bits, as for the other models' strict tools: 1e999 is a
    // JSON number no reader of the call could take. Whole types become references, to be compiled once and not for each.
    // Not where the schema names no type: a hundred copies of a bounded "any value" take a minute to compile.
    // `path` is where `schema` is; what references name must stay in its place. Whether `schema` now names the ranges.
    static bool bound(Json& schema, const std::string& path) {
        bool found = false;
        children(schema, [&](Json& child, const std::string& below) { found |= bound(child, path + below); });
        if (!schema.is_object()) { return found; }
        if (schema.contains("oneOf")) { // the compiler cannot tell references apart; standalone() has checked the branches
            Json branches = Json::array();
            for (std::size_t i = 0; i < schema["oneOf"].size(); ++i) { branches.push_back(reference(path + "/oneOf/" + std::to_string(i))); }
            schema["anyOf"] = std::move(branches);
            return found;
        }
        if (!schema.contains("type") || schema.contains("enum") || schema.contains("const")) { return found; }

        const Json named = schema["type"].is_array() ? schema["type"] : Json::array({schema["type"]});
        const auto has   = [&](const char* type) { return std::ranges::find(named, Json(type)) != named.end(); };
        const bool number = has("number"), integer = has("integer") && !number;
        if (!number && !integer) { return found; }
        const bool plain = std::all_of(schema.items().begin(), schema.items().end(),
                                       [](const auto& item) { return item.key() == "type" || annotation(item.key()); });
        if (plain) {
            Json branches = Json::array();
            for (const Json& type : named) {
                Json branch = {{"type", type}};
                if (type == "integer" && number) { continue; }
                if (type == "integer" || type == "number") { branch = reference(in_defs(number ? kNumber : kInteger)); }
                branches.push_back(std::move(branch));
            }
            replace(schema, branches.size() == 1 ? Json(branches[0]) : Json{{"anyOf", std::move(branches)}});
            return true;
        }
        // These keywords leave the other types of a list alone.
        const Json whole = whole_range(number ? "number" : "integer");
        if (!schema.contains("minimum") && !schema.contains("exclusiveMinimum")) { schema["minimum"] = whole["minimum"]; }
        if (!schema.contains("maximum") && !schema.contains("exclusiveMaximum")) { schema["maximum"] = whole["maximum"]; }
        if (number && has("integer")) { // which cannot have a number's bounds, and is one
            schema["type"].erase(std::ranges::find(schema["type"], Json("integer")));
        }
        return found;
    }

    static void replace(Json& schema, Json by) {
        for (const char* key : {"$defs", "definitions"}) {
            if (schema.is_object() && schema.contains(key)) { by[key] = std::move(schema[key]); }
        }
        schema = std::move(by);
    }

    static Json whole_range(const std::string& type) {
        if (type == "integer") {
            using Int64 = std::numeric_limits<std::int64_t>;
            return {{"type", type}, {"minimum", Int64::min()}, {"maximum", Int64::max()}};
        }
        using Double = std::numeric_limits<double>;
        return {{"type", type}, {"minimum", Double::lowest()}, {"maximum", Double::max()}};
    }
};

// Everything one parameter's schema admits.
struct Values {
    std::vector<Json> members;          // of enum and const
    std::vector<StrictStrings> strings; // what type "string" admits
    std::uint8_t plain = 0;             // JSON types admitted whole
    std::vector<Json> restricted;       // schemas of other JSON
    bool overlapping = false;           // branches of a oneOf that may both hold
};

std::uint8_t type_bit(std::string_view name) {
    if (name == "null") { return ParameterType::Null; }
    if (name == "boolean") { return ParameterType::Boolean; }
    if (name == "integer") { return ParameterType::Integer; }
    if (name == "number") { return ParameterType::Integer | ParameterType::Number; }
    if (name == "string") { return ParameterType::String; }
    if (name == "object") { return ParameterType::Object; }
    if (name == "array") { return ParameterType::Array; }
    refuse("unknown JSON type: " + std::string(name));
}

std::uint8_t kind_bit(const Json& value) {
    if (value.is_number_float()) {
        const double number = value.get<double>(); // JSON Schema counts 1.0 as an integer
        return number == static_cast<double>(static_cast<std::int64_t>(number)) ? ParameterType::Integer : ParameterType::Number;
    }
    return value.is_number() ? ParameterType::Integer : type_bit(value.type_name());
}

void read_type(const Json& schema, Values& out) {
    const Json types = schema["type"].is_array() ? schema["type"] : Json::array({schema["type"]});
    Json others      = Json::array();
    std::uint8_t bits = 0;
    for (const Json& type : types) {
        if (type != "string") {
            others.push_back(type);
            bits |= type_bit(type.get_ref<const std::string&>());
            continue;
        }
        StrictStrings strings{.least = schema.value("minLength", 0), .most = schema.value("maxLength", -1)};
        if (schema.contains("pattern")) { strings.patterns.push_back(schema["pattern"].get<std::string>()); }
        if (strings.most < 0 || strings.least <= strings.most) { out.strings.push_back(std::move(strings)); }
    }
    if (others.empty()) { return; }
    const bool whole = std::all_of(schema.items().begin(), schema.items().end(), [](const auto& item) {
        const std::string& key = item.key();
        return annotation(key) || key == "type" || key == "minLength" || key == "maxLength" || key == "pattern";
    });
    if (whole) {
        out.plain |= bits;
        return;
    }
    Json rest    = schema;
    rest["type"] = std::move(others);
    for (const char* key : {"minLength", "maxLength", "pattern"}) { rest.erase(key); }
    out.restricted.push_back(std::move(rest));
}

std::uint8_t restricted_bits(const Json& schema) {
    std::uint8_t bits = 0;
    for (const Json& type : schema["type"].is_array() ? schema["type"] : Json::array({schema["type"]})) {
        bits |= type_bit(type.get_ref<const std::string&>());
    }
    return bits;
}

std::uint8_t bits_of(const Values& values) {
    std::uint8_t bits = values.plain | (values.strings.empty() ? 0 : ParameterType::String);
    for (const Json& member : values.members) { bits |= kind_bit(member); }
    for (const Json& other : values.restricted) { bits |= restricted_bits(other); }
    return bits;
}

bool finite(const Values& values) { return values.strings.empty() && values.plain == 0 && values.restricted.empty(); }

void add(const Values& part, Values& out) {
    out.members.insert(out.members.end(), part.members.begin(), part.members.end());
    out.strings.insert(out.strings.end(), part.strings.begin(), part.strings.end());
    out.restricted.insert(out.restricted.end(), part.restricted.begin(), part.restricted.end());
    out.plain |= part.plain;
    out.overlapping |= part.overlapping;
}

// `open`: the schemas being read. One met again inside itself adds nothing to a union of its own.
void read_values(const Json& source, const Document& document, std::set<const Json*>& open, Values& out) {
    const Json& schema = document.resolved(source);
    if (unrestricted(schema)) {
        out.strings.emplace_back();
        out.plain = ParameterType::Any & ~ParameterType::String;
        return;
    }
    if (schema.is_boolean() || !open.insert(&schema).second) { return; }
    if (schema.contains("const")) {
        out.members.push_back(schema["const"]);
    } else if (schema.contains("enum")) {
        for (const Json& value : schema["enum"]) { out.members.push_back(value); }
    } else if (schema.contains("anyOf") || schema.contains("oneOf")) {
        const bool one = schema.contains("oneOf");
        for (const Json& branch : schema[one ? "oneOf" : "anyOf"]) {
            Values part;
            read_values(branch, document, open, part);
            if (one && (bits_of(part) & bits_of(out)) != 0) {
                out.overlapping |= !finite(part) || !finite(out) || std::ranges::any_of(part.members, [&](const Json& member) {
                    return std::ranges::find(out.members, member) != out.members.end();
                });
            }
            add(part, out);
        }
    } else if (schema.contains("allOf")) { // strings with several patterns, as the normalizer leaves them
        StrictStrings all;
        for (const Json& branch : schema["allOf"]) {
            Values part;
            read_values(branch, document, open, part);
            if (!part.members.empty() || part.strings.size() != 1 || part.plain != 0 || !part.restricted.empty()) {
                refuse("allOf cannot be reduced to one string constraint");
            }
            const StrictStrings& one = part.strings.front();
            all.patterns.insert(all.patterns.end(), one.patterns.begin(), one.patterns.end());
            all.least = std::max(all.least, one.least);
            if (one.most >= 0) { all.most = all.most < 0 ? one.most : std::min(all.most, one.most); }
        }
        if (all.most < 0 || all.least <= all.most) { out.strings.push_back(std::move(all)); }
    } else if (schema.contains("type")) {
        read_type(schema, out);
    } else {
        refuse("the schema has no form this tool format can hold");
    }
    open.erase(&schema);
}

// False when no value satisfies `schema`.
bool read_parameter(const Json& schema, const Document& document, StrictParameter& out, ParameterType& type) {
    if (unrestricted(document.resolved(schema))) { // no type to tell a string from JSON: raw text, a string
        out.strings.emplace_back();
        type = {};
        return true;
    }
    Values values;
    std::set<const Json*> open;
    read_values(schema, document, open, values);
    const std::uint8_t bits = bits_of(values);
    type                    = {bits};
    if (bits == 0) { return false; }
    if ((bits & ParameterType::String) == 0) {
        out.schemas.push_back(document.standalone(schema));
        return true;
    }
    if (values.overlapping) { refuse("oneOf branches that admit strings must be provably disjoint; use anyOf"); }
    if (!values.strings.empty()) {
        const bool listed = std::ranges::any_of(values.members, [&](const Json& member) {
            return !member.is_string() && !member.is_null() && (kind_bit(member) & values.plain) == 0;
        });
        if (listed || !values.restricted.empty()) {
            refuse("free strings beside restricted JSON values: the value's text cannot tell them apart");
        }
    }
    for (const Json& member : values.members) {
        std::string text = member.is_string() ? member.get<std::string>() : member.dump();
        bool mismatch    = false;
        if (Json::parse(argument_json(text, type, mismatch)) != member || mismatch) {
            refuse("the value " + member.dump() + " cannot be told from another the schema admits: a string's text has no quotes");
        }
        out.literals.push_back(std::move(text));
    }
    out.strings = std::move(values.strings);
    if (std::ranges::any_of(out.strings, &StrictStrings::any)) { // any text at all, read as what it spells
        out.literals.clear();
        out.strings.assign(1, {});
        return true;
    }
    for (const Json& other : values.restricted) { out.schemas.push_back(document.standalone(other)); }
    for (const char* name : {"null", "boolean", "number", "integer", "object", "array"}) {
        const std::uint8_t bit = type_bit(name);
        const bool covered     = std::string_view(name) == "integer" && (values.plain & ParameterType::Number) != 0;
        if ((values.plain & bit) == bit && !covered) { out.schemas.push_back(document.standalone({{"type", name}})); }
    }
    return true;
}

// The enum values and alternatives written in `schema`.
std::size_t choices(const Json& schema) {
    std::size_t count = 0;
    if (schema.is_array()) {
        for (const Json& item : schema) { count += choices(item); }
    }
    if (!schema.is_object()) { return count; }
    for (const auto& [key, value] : schema.items()) {
        if (key == "enum" || key == "anyOf" || key == "oneOf") { count += value.is_array() ? value.size() : 0; }
        if (key == "properties" || key == "$defs" || key == "definitions") {
            for (const auto& item : value.items()) { count += choices(item.value()); } // names, not keywords
        } else if (key != "const" && key != "enum" && key != "default" && key != "examples") {
            count += choices(value);
        }
    }
    return count;
}

void prepare(DeclaredTool& tool) {
    const Json declared = Json::parse(tool.parameters);
    if (const std::size_t count = choices(declared); count > kMaxChoices) {
        refuse("its schema has " + std::to_string(count) + " enum values and alternatives; a strict tool may have " +
               std::to_string(kMaxChoices));
    }
    const Document document(Json::parse(text::prepare_json_schema(tool.parameters)));
    const Json& root = document.root();
    for (const char* assertion : {"const", "enum", "anyOf", "oneOf", "allOf"}) {
        if (root.is_object() && root.contains(assertion)) {
            refuse("a strict tool needs one declared parameter list, not alternatives", std::string("/") + assertion);
        }
    }
    if (!root.is_object() || root.value("type", Json("object")) != Json("object")) {
        refuse("a strict tool's parameters must be an object schema");
    }
    auto prepared = std::make_shared<StrictParameters>();
    tool.types.clear();
    tool.required      = required_properties(root);
    const Json none    = Json::object();
    for (const auto& [name, schema] : (root.contains("properties") ? root["properties"] : none).items()) {
        if (name.empty()) { refuse("a strict tool's parameter needs a name"); }
        StrictParameter parameter{.name = name, .required = std::ranges::find(tool.required, name) != tool.required.end()};
        ParameterType type;
        bool possible = false;
        try {
            possible = read_parameter(schema, document, parameter, type);
        } catch (const RequestError& error) {
            throw RequestError(error.kind(), "parameter '" + name + "': " + error.what(), error.pointer(), error.source());
        }
        if (!possible && parameter.required) {
            throw RequestError(RequestErrorKind::UnsatisfiableJsonSchema,
                               "no value satisfies the required parameter '" + name + "'", {}, RequestErrorSource::Tools);
        }
        tool.types.emplace(name, type);
        if (possible) { prepared->list.push_back(std::move(parameter)); }
    }
    tool.strict_parameters = std::move(prepared);
}

} // namespace

std::shared_ptr<const DeclaredTools> prepare_strict_tools(std::shared_ptr<const DeclaredTools> declared,
                                                          const ToolChoice& choice) {
    const auto wanted = [&](const DeclaredTool& tool) {
        return tool.strict && choice.mode != ToolChoiceMode::None &&
               (!choice.allowed_names || std::ranges::find(*choice.allowed_names, tool.name) != choice.allowed_names->end());
    };
    if (declared == nullptr || std::ranges::none_of(declared->tools, wanted)) { return declared; }
    auto out = std::make_shared<DeclaredTools>(*declared);
    for (DeclaredTool& tool : out->tools) {
        if (!wanted(tool)) { continue; }
        const std::string pointer = "/" + std::to_string(tool.declaration_index) + "/parameters";
        const std::string name    = "tool '" + tool.name + "': ";
        try {
            prepare(tool);
        } catch (const RequestError& error) {
            throw RequestError(error.kind(), name + error.what(), pointer + error.pointer(), RequestErrorSource::Tools);
        } catch (const Json::exception& error) { refuse(name + error.what(), pointer); }
    }
    return out;
}

} // namespace infernix::models::hy4_flash
