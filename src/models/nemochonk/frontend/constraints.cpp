#include "models/nemochonk/frontend/constraints.h"

#include "text/json_schema.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::nemochonk {
namespace {

using Json = nlohmann::ordered_json;

// Invalid UTF-8 sentinel spelling for output control tokens so byte-level rules never match them.
constexpr char kMarkerSpelling[] = "\xff";

[[noreturn]] void refuse_tools(const std::string& message, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer),
                       RequestErrorSource::Tools);
}

// Tool call arguments JSON grammar: prepared tool schema (must be an object schema) when `strict`
// is set, otherwise any JSON object.
xgrammar::Grammar args_json(const DeclaredTool& tool) {
    const std::string pointer = "/" + std::to_string(tool.declaration_index) + "/parameters";
    try {
        std::string source = R"({"type":"object"})";
        if (tool.strict) {
            const Json schema = Json::parse(text::prepare_json_schema(tool.parameters));
            if (!schema.is_object() || schema.value("type", Json()) != Json("object")) {
                refuse_tools("tool '" + tool.name +
                                 "': a strict tool's parameters must be an object schema",
                             pointer);
            }
            source = schema.dump();
        }
        // Insignificant whitespace in runs of at most 32, matching text/json_schema.cpp.
        return xgrammar::Grammar::FromJSONSchema(source, /*any_whitespace=*/true, std::nullopt,
                                                 std::nullopt, /*strict_mode=*/false,
                                                 /*max_whitespace_cnt=*/32, false, false);
    } catch (const RequestError& error) {
        if (error.source() == RequestErrorSource::Tools) { throw; }
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           pointer + error.pointer(), RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           pointer + error.pointer, RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        refuse_tools("tool '" + tool.name + "': " + error.what(), pointer);
    } catch (const nlohmann::json::exception& error) {
        refuse_tools("tool '" + tool.name + "': " + error.what(), pointer);
    }
}

// One Mistral V15 assistant turn grammar.
class TurnBuilder {
public:
    explicit TurnBuilder(const ControlTokens& controls)
        : c_(controls), reserved_(grammar_markers(controls)) {}

    // Zero or more thinking blocks, then the constrained answer content.
    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, content);
        return finish(b_.AddSequence({star("thinking_blocks", ref(thinking_block())), ref(body)}));
    }

    // Tool policy turn, with optional JSON content constraint allowed as an alternative under auto.
    xgrammar::Grammar tool_turn(const ToolPolicy& policy,
                                const std::optional<xgrammar::Grammar>& content) {
        const std::int32_t thinking = thinking_block();
        if (policy.tools.empty()) {
            // tool_choice == "none": balanced thinking blocks and free text only; no tool markers.
            return finish(free_stream("free_turn", thinking));
        }
        const std::int32_t calls = calls_rule(policy);
        if (policy.required) {
            return finish(b_.AddSequence({star("thinking_blocks", ref(thinking)), ref(calls)}));
        }
        if (content) {
            const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, *content);
            const std::int32_t either = rule(
                "answer_or_calls",
                b_.AddChoices({b_.AddSequence({ref(body)}), b_.AddSequence({ref(calls)})}));
            return finish(b_.AddSequence({star("thinking_blocks", ref(thinking)), ref(either)}));
        }
        const std::int32_t prefix = free_stream("free_prefix", thinking);
        const std::int32_t tail =
            rule("calls_tail", b_.AddChoices({b_.AddSequence({ref(calls)}), b_.AddEmptyStr()}));
        return finish(b_.AddSequence({prefix, ref(tail)}));
    }

private:
    std::int32_t token(TokenId id) { return b_.AddTokenSet({id}); }
    std::int32_t ref(std::int32_t rule_id) { return b_.AddRuleRef(rule_id); }
    std::int32_t rule(const std::string& name, std::int32_t body) {
        return b_.AddRuleWithHint(name, body);
    }
    std::int32_t star(const std::string& name, std::int32_t expr) {
        return b_.AddRepeatFromExpr(name, expr, 0, -1);
    }
    // Any ordinary non-marker token, repeated.
    std::int32_t free_text(const std::string& name) {
        return star(name, b_.AddExcludeTokenSet(reserved_));
    }

    // Balanced [THINK] ... [/THINK] block.
    std::int32_t thinking_block() {
        return rule("thinking", b_.AddSequence({token(c_.begin_think), free_text("thinking_text"),
                                                token(c_.end_think)}));
    }

    // Interleaved balanced thinking blocks and ordinary non-marker text tokens (LL(1) disjoint).
    std::int32_t free_stream(const std::string& name, std::int32_t thinking) {
        const std::int32_t unit =
            rule(name + "_unit",
                 b_.AddChoices({b_.AddSequence({ref(thinking)}),
                                b_.AddSequence({b_.AddExcludeTokenSet(reserved_)})}));
        return star(name, ref(unit));
    }

    // One or more Mistral V15 calls: `[TOOL_CALLS]name[ARGS]{...}` (one only when !parallel).
    std::int32_t calls_rule(const ToolPolicy& policy) {
        std::vector<std::int32_t> alternatives;
        alternatives.reserve(policy.tools.size());
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t json = xgrammar::SubGrammarAdder::Apply(&b_, args_json(tool));
            alternatives.push_back(
                b_.AddSequence({b_.AddByteString(tool.name), token(c_.args), ref(json)}));
        }
        const std::int32_t call =
            rule("call", b_.AddSequence({token(c_.tool_calls), b_.AddChoices(alternatives)}));
        const std::int32_t more = policy.parallel ? star("more_calls", ref(call)) : b_.AddEmptyStr();
        return rule("calls", b_.AddSequence({ref(call), more}));
    }

    xgrammar::Grammar finish(std::int32_t root) {
        return xgrammar::GrammarNormalizer::Apply(b_.Get(b_.AddRuleWithHint("root", root)));
    }

    const ControlTokens& c_;
    std::vector<TokenId> reserved_;
    xgrammar::GrammarBuilder b_;
};

} // namespace

std::vector<TokenId> grammar_markers(const ControlTokens& c) {
    return {c.begin_think, c.end_think, c.tool_calls, c.args};
}

std::unique_ptr<text::GrammarCompiler>
make_grammar_compiler(const text::Tokenizer& tokenizer, const ControlTokens& controls,
                      std::vector<TokenId> eos, std::size_t cache_bytes) {
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<TokenId>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<TokenId>(id));
        if (!decoded.special) { vocabulary[id] = decoded.bytes; }
    }
    std::vector<TokenId> reserved = grammar_markers(controls);
    for (const TokenId id : reserved) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocabulary.size()) {
            throw std::invalid_argument("nemochonk grammar: a control marker is outside the vocabulary");
        }
        vocabulary[static_cast<std::size_t>(id)] = kMarkerSpelling;
    }
    return std::make_unique<text::GrammarCompiler>(std::move(vocabulary), std::move(eos),
                                                   cache_bytes, std::move(reserved));
}

std::optional<ToolPolicy> select_tool_policy(const ToolNames* declared, const ToolChoice& choice) {
    const std::vector<DeclaredTool> none;
    const std::vector<DeclaredTool>& tools = declared != nullptr ? declared->tools : none;
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            if (std::none_of(tools.begin(), tools.end(),
                             [&](const DeclaredTool& t) { return t.name == name; })) {
                refuse_tools("tool choice refers to undeclared tool: " + name);
            }
        }
    }
    const bool strict = std::any_of(tools.begin(), tools.end(),
                                    [](const DeclaredTool& t) { return t.strict; });
    if (choice.mode == ToolChoiceMode::Auto && choice.parallel && !choice.allowed_names &&
        choice.constraints == ToolConstraintMode::Automatic && !strict) {
        return std::nullopt;
    }
    ToolPolicy policy;
    policy.required = choice.mode == ToolChoiceMode::Required;
    policy.parallel = choice.parallel;
    if (choice.mode != ToolChoiceMode::None) {
        for (const DeclaredTool& tool : tools) {
            if (!choice.allowed_names ||
                std::find(choice.allowed_names->begin(), choice.allowed_names->end(), tool.name) !=
                    choice.allowed_names->end()) {
                policy.tools.push_back(tool);
            }
        }
    }
    if (policy.tools.empty()) {
        if (policy.required) { refuse_tools("required tool choice has no callable tools"); }
        if (tools.empty()) { return std::nullopt; }
    }
    return policy;
}

std::unique_ptr<text::GrammarSession>
compile_turn_grammar(text::GrammarCompiler& compiler, const ControlTokens& controls,
                     const std::optional<OutputConstraint>& content, const ToolPolicy* tools,
                     text::GrammarCompiler::Compile mode) {
    const bool calls = tools != nullptr && !tools->tools.empty();
    if (!calls && content) {
        // No callable tools (either no tool policy or tool_choice="none"): content constraint alone.
        const text::ContentFraming framing{
            .key  = "nemochonk",
            .wrap = [&](const xgrammar::Grammar& grammar) {
                return TurnBuilder(controls).answer_turn(grammar);
            }};
        return compiler.compile_framed(*content, framing, mode);
    }
    if (tools == nullptr) { throw std::logic_error("nemochonk grammar: nothing to constrain"); }
    if (calls && content && content->kind != OutputConstraintKind::JsonObject &&
        content->kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(content->kind),
                           "active tools can be combined with JSON output constraints");
    }
    Json identity{{"nemochonk_tools", Json::array()},
                  {"required", tools->required},
                  {"parallel", tools->parallel},
                  {"markers", grammar_markers(controls)}};
    if (content) {
        identity["content"] = {{"kind", static_cast<int>(content->kind)},
                               {"source", content->source}};
    }
    for (const DeclaredTool& tool : tools->tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["parameters"]   = tool.parameters;
            entry["source_index"] = tool.declaration_index;
        }
        identity["nemochonk_tools"].push_back(std::move(entry));
    }
    const auto build = [&] {
        std::optional<xgrammar::Grammar> answer;
        if (calls && content && !tools->required) { answer = text::build_json_grammar(*content); }
        try {
            return TurnBuilder(controls).tool_turn(*tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("nemochonk tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, nullptr,
                                  mode);
}

} // namespace infernix::models::nemochonk
