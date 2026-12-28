#include "models/hy4_flash/frontend/constraints.h"

#include "models/hy4_flash/frontend/strict_tools.h"
#include "text/json_schema.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_string_grammar.h"
#include "support/encoding.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {
namespace {

using Json = nlohmann::ordered_json;

constexpr char kMarkerSpelling[] = "\xff";

[[noreturn]] void refuse_tools(const std::string& message, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer),
                       RequestErrorSource::Tools);
}

// Runs `build`, naming the tool and its declaration in whatever it throws.
template <typename Build>
auto for_tool(const DeclaredTool& tool, const Build& build) {
    const std::string pointer = "/" + std::to_string(tool.declaration_index) + "/parameters";
    const std::string name    = "tool '" + tool.name + "': ";
    try {
        return build();
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), name + error.what(), pointer + error.pointer(), RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, name + error.what(), pointer + error.pointer, RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        refuse_tools(name + error.what(), pointer);
    } catch (const Json::exception& error) {
        refuse_tools(name + error.what(), pointer);
    }
}

class TurnBuilder {
public:
    TurnBuilder(const ControlTokens& controls, bool opens_reasoning)
        : c_(controls), opens_reasoning_(opens_reasoning), reserved_(grammar_markers(controls)) {}

    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        return finish({ref(xgrammar::SubGrammarAdder::Apply(&b_, content))});
    }

    xgrammar::Grammar tool_turn(const ToolPolicy& policy, const std::optional<xgrammar::Grammar>& content) {
        if (!policy.calls()) { return finish({free_text("text")}); }
        const std::int32_t calls = calls_rule(policy);
        if (policy.required) { return finish({ref(calls)}); }
        if (content) {
            const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, *content);
            return finish({ref(rule("answer_or_calls", b_.AddChoices({sequence({ref(body)}), sequence({ref(calls)})})))});
        }
        return finish({free_text("text"),
                       ref(rule("calls_tail", b_.AddChoices({sequence({ref(calls)}), b_.AddEmptyStr()})))});
    }

private:
    const ControlTokens& c_;
    bool opens_reasoning_;
    std::vector<TokenId> reserved_;
    xgrammar::GrammarBuilder b_;
    std::map<std::string, std::int32_t> strict_values_;

    std::int32_t token(TokenId id) { return b_.AddTokenSet({id}); }
    std::int32_t ref(std::int32_t rule_id) { return b_.AddRuleRef(rule_id); }
    std::int32_t rule(const std::string& name, std::int32_t body) { return b_.AddRuleWithHint(name, body); }
    std::int32_t sequence(const std::vector<std::int32_t>& elements) { return b_.AddSequence(elements); }
    std::int32_t repeat(const std::string& name, std::int32_t body, int least, int most) {
        return b_.AddRepeatFromExpr(name, body, least, most);
    }
    // Ordinary tokens only.
    std::int32_t free_text(const std::string& name, int least = 0) {
        return repeat(name, b_.AddExcludeTokenSet(reserved_), least, -1);
    }

    std::int32_t argument(std::int32_t key, std::int32_t value) {
        return sequence({token(c_.begin_key), key, token(c_.end_key), token(c_.begin_value), value, token(c_.end_value)});
    }

    std::int32_t loose_arguments() {
        const std::int32_t resumed =
            rule("resumed_value", sequence({token(c_.end_value), free_text("resumed_text", 1)}));
        const std::int32_t value =
            rule("loose_value", sequence({free_text("value_text"), repeat("resumed_values", ref(resumed), 0, -1)}));
        return repeat("loose_arguments", ref(rule("loose_argument", argument(free_text("key_text", 1), ref(value)))), 0,
                      -1);
    }

    // Text of whole characters; the closing marker, a token of its own, ends it.
    std::int32_t strict_string(const StrictStrings& strings) {
        if (strings.any()) { return free_text("string_value"); }
        if (strings.patterns.empty()) {
            return repeat("string_value", b_.AddCharacterClass({{0, 0xd7ff}, {0xe000, 0x10ffff}}), strings.least, strings.most);
        }
        const bool bounded = strings.least != 0 || strings.most >= 0 || strings.patterns.size() > 1;
        return ref(xgrammar::SubGrammarAdder::Apply(
            &b_, bounded ? xgrammar::StringConstraints(strings.patterns, strings.least, strings.most, {}, /*json_encoding=*/false)
                         : xgrammar::Grammar::FromRegex(xgrammar::SchemaStringPattern(strings.patterns.front()))));
    }

    // Parameters that admit the same values share one rule.
    std::int32_t strict_value(const StrictParameter& parameter) {
        Json key{parameter.literals, parameter.schemas};
        for (const StrictStrings& strings : parameter.strings) { key.push_back({strings.patterns, strings.least, strings.most}); }
        const auto [known, added] = strict_values_.try_emplace(key.dump());
        if (!added) { return ref(known->second); }
        std::vector<std::int32_t> values;
        for (const std::string& text : parameter.literals) {
            values.push_back(sequence({text.empty() ? b_.AddEmptyStr() : b_.AddByteString(text)}));
        }
        for (const StrictStrings& strings : parameter.strings) { values.push_back(sequence({strict_string(strings)})); }
        for (const std::string& schema : parameter.schemas) {
            // Insignificant whitespace in runs of at most 32, matching text/json_schema.cpp.
            const auto json = xgrammar::Grammar::FromJSONSchema(schema, /*any_whitespace=*/true, std::nullopt, std::nullopt,
                                                                /*strict_mode=*/false, /*max_whitespace_cnt=*/32, false, false);
            values.push_back(sequence({ref(xgrammar::SubGrammarAdder::Apply(&b_, json))}));
        }
        return ref(known->second = rule("strict_value", b_.AddChoices(values)));
    }

    std::int32_t strict_arguments(const DeclaredTool& tool) {
        return for_tool(tool, [&] {
            std::vector<std::int32_t> parts;
            for (const StrictParameter& parameter : tool.strict_parameters->list) {
                const std::int32_t one = argument(b_.AddByteString(parameter.name), strict_value(parameter));
                parts.push_back(ref(rule("strict_argument", parameter.required ? one : b_.AddChoices({one, b_.AddEmptyStr()}))));
            }
            return parts.empty() ? b_.AddEmptyStr() : ref(rule("strict_arguments", sequence(parts)));
        });
    }

    // The names no tool in `tools` has: visible characters, as the parser takes an undeclared name.
    std::int32_t other_name(const std::vector<const DeclaredTool*>& tools) {
        struct Node {
            bool name = false;
            std::map<std::int32_t, Node> next;
        } names;
        for (const DeclaredTool* tool : tools) {
            Node* node = &names;
            for (const std::int32_t character : xgrammar::ParseUTF8(tool->name.c_str())) { node = &node->next[character]; }
            node->name = true;
        }
        using Range = xgrammar::GrammarBuilder::CharacterClassElement;
        const std::vector<Range> blank{{'\t', '\n'}, {'\r', '\r'}, {' ', ' '}};
        const std::int32_t rest = repeat("name_rest", b_.AddCharacterClass(blank, true), 0, -1);
        const std::function<std::int32_t(const Node&, bool)> build = [&](const Node& node, bool first) {
            std::vector<Range> taken = blank;
            for (const auto& [character, next] : node.next) { taken.push_back({character, character}); }
            std::vector<std::int32_t> ways{sequence({b_.AddCharacterClass(taken, true), rest})};
            if (!first && !node.name) { ways.push_back(b_.AddEmptyStr()); }
            for (const auto& [character, next] : node.next) {
                ways.push_back(sequence({b_.AddCharacterClass({{character, character}}), ref(rule("name_part", build(next, false)))}));
            }
            return b_.AddChoices(ways);
        };
        return ref(rule("other_name", build(names, true)));
    }

    std::int32_t calls_rule(const ToolPolicy& policy) {
        std::vector<std::int32_t> alternatives;
        std::optional<std::int32_t> loose;
        if (policy.open || std::ranges::any_of(policy.tools, [](const DeclaredTool* tool) { return !tool->strict; })) {
            loose = ref(rule("loose", sequence({loose_arguments()})));
        }
        for (const DeclaredTool* tool : policy.tools) {
            if (tool->name.empty()) { refuse_tools("a tool needs a name"); }
            alternatives.push_back(
                sequence({b_.AddByteString(tool->name), tool->strict ? strict_arguments(*tool) : *loose}));
        }
        if (policy.open) { alternatives.push_back(sequence({other_name(policy.tools), *loose})); }
        const std::int32_t named = rule("named_call", b_.AddChoices(alternatives));
        const std::int32_t call  = rule("call", sequence({token(c_.begin_call), ref(named), token(c_.end_call)}));
        return rule("calls", sequence({token(c_.begin_calls), repeat("call_list", ref(call), 1, policy.parallel ? -1 : 1),
                                       token(c_.end_calls)}));
    }

    xgrammar::Grammar finish(std::vector<std::int32_t> reply) {
        std::vector<std::int32_t> turn;
        // A thought may quote the call format its prompt shows; nothing in it is read as a call. Withholding the
        // markers there makes the model misquote them and argue with itself.
        if (opens_reasoning_) {
            turn = {repeat("reasoning", b_.AddExcludeTokenSet({c_.end_think}), 0, -1), token(c_.end_think)};
        }
        turn.insert(turn.end(), reply.begin(), reply.end());
        return xgrammar::GrammarNormalizer::Apply(b_.Get(b_.AddRuleWithHint("root", sequence(turn))));
    }
};

} // namespace

std::vector<TokenId> grammar_markers(const ControlTokens& c) {
    return {c.begin_think, c.end_think,   c.begin_calls, c.end_calls, c.begin_call,          c.end_call,
            c.begin_key,   c.end_key,     c.begin_value, c.end_value, c.begin_tool_response, c.end_tool_response};
}

std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer,
                                                             const ControlTokens& controls, std::vector<TokenId> eos,
                                                             std::size_t cache_bytes) {
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<TokenId>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<TokenId>(id));
        if (!decoded.special) { vocabulary[id] = decoded.bytes; }
    }
    std::vector<TokenId> reserved = grammar_markers(controls);
    for (const TokenId id : reserved) { vocabulary.at(static_cast<std::size_t>(id)) = kMarkerSpelling; }
    return std::make_unique<text::GrammarCompiler>(std::move(vocabulary), std::move(eos), cache_bytes,
                                                   std::move(reserved));
}

std::optional<ToolPolicy> select_tool_policy(const DeclaredTools* declared, const ToolChoice& choice) {
    static const std::vector<DeclaredTool> none;
    const std::vector<DeclaredTool>& tools = declared != nullptr ? declared->tools : none;
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            if (declared == nullptr || declared->find(name) == nullptr) {
                refuse_tools("tool choice refers to undeclared tool: " + name);
            }
        }
    }
    const bool strict = std::any_of(tools.begin(), tools.end(), [](const DeclaredTool& tool) { return tool.strict; });
    if (choice.mode == ToolChoiceMode::Auto && choice.parallel && !choice.allowed_names &&
        choice.constraints == ToolConstraintMode::Automatic && !strict) {
        return std::nullopt;
    }
    ToolPolicy policy;
    policy.required = choice.mode == ToolChoiceMode::Required;
    policy.parallel = choice.parallel;
    if (choice.mode != ToolChoiceMode::None) {
        for (const DeclaredTool& tool : tools) {
            if (!choice.allowed_names || std::find(choice.allowed_names->begin(), choice.allowed_names->end(),
                                                   tool.name) != choice.allowed_names->end()) {
                policy.tools.push_back(&tool);
            }
        }
    }
    policy.open = declared != nullptr && declared->open && choice.mode != ToolChoiceMode::None && !choice.allowed_names;
    if (!policy.calls()) {
        if (policy.required) { refuse_tools("required tool choice has no callable tools"); }
        if (tools.empty()) { return std::nullopt; }
    }
    return policy;
}

std::unique_ptr<text::GrammarSession>
compile_turn_grammar(text::GrammarCompiler& compiler, const ControlTokens& controls, bool opens_reasoning,
                     const std::optional<OutputConstraint>& content, const ToolPolicy* tools,
                     text::GrammarCompiler::Compile mode) {
    const bool calls = tools != nullptr && tools->calls();
    if (!calls && content) {
        const text::ContentFraming framing{
            .key  = opens_reasoning ? "hy4_flash_reasoning" : "hy4_flash",
            .wrap = [&](const xgrammar::Grammar& grammar) {
                return TurnBuilder(controls, opens_reasoning).answer_turn(grammar);
            }};
        return compiler.compile_framed(*content, framing, mode);
    }
    if (tools == nullptr) { throw std::logic_error("hy4_flash grammar: nothing to constrain"); }
    if (calls && content && content->kind != OutputConstraintKind::JsonObject &&
        content->kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(content->kind),
                           "active tools can be combined with JSON output constraints");
    }
    Json identity{{"hy4_flash_tools", Json::array()},
                  {"required", tools->required},
                  {"parallel", tools->parallel},
                  {"open", tools->open},
                  {"reasoning", opens_reasoning},
                  {"markers", grammar_markers(controls)}};
    if (content) {
        identity["content"] = {{"kind", static_cast<int>(content->kind)}, {"source", content->source}};
    }
    for (const DeclaredTool* tool : tools->tools) {
        Json entry{{"name", tool->name}, {"strict", tool->strict}};
        if (tool->strict) {
            entry["parameters"]   = tool->parameters;
            entry["source_index"] = tool->declaration_index;
        }
        identity["hy4_flash_tools"].push_back(std::move(entry));
    }
    const auto build = [&] {
        std::optional<xgrammar::Grammar> answer;
        if (calls && content && !tools->required) { answer = text::build_json_grammar(*content); }
        try {
            return TurnBuilder(controls, opens_reasoning).tool_turn(*tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("hy4_flash tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, nullptr, mode);
}

} // namespace infernix::models::hy4_flash
