#pragma once

// Hy4.1's constrained output: the grammar of one assistant turn, from the prompt's end.
//
//   [reasoning </think>]  answer                         content constraint
//   [reasoning </think>]  text [<tool_calls> call+ </tool_calls>]      tools, choice auto
//   [reasoning </think>]  <tool_calls> call+ </tool_calls>              tools, choice required
//
// Reasoning and text admit every ordinary token and no marker. That alone keeps the model from
// writing its arg_key/arg_value markers in the middle of a code argument, or a call into its
// reasoning.
//
// A non-strict tool's arguments keep the call's form, not its schema. After an </arg_value> the
// value may go on as text: a stray close inside code must not force the call shut there, which would
// cut the argument short without a trace. The parser (tool_calls.h) reads it the same way.
//
// A strict tool's parameters come in declaration order, the required ones always, with values as strict_tools.h
// reads them from the schema. Parameters the schema does not name are never written.

#include "infernix/types.h"
#include "models/hy4_flash/frontend/resources.h"
#include "models/hy4_flash/frontend/tool_calls.h"
#include "text/grammar.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace infernix::models::hy4_flash {

// The markers a grammar names or withholds. The compiler spells them \xff, which no byte rule matches.
[[nodiscard]] std::vector<TokenId> grammar_markers(const ControlTokens& controls);

[[nodiscard]] std::unique_ptr<text::GrammarCompiler>
make_grammar_compiler(const text::Tokenizer& tokenizer, const ControlTokens& controls, std::vector<TokenId> eos,
                      std::size_t cache_bytes);

struct ToolPolicy {
    std::vector<const DeclaredTool*> tools;
    bool open     = false; // a name none of `tools` has is a call too, with any arguments
    bool required = false;
    bool parallel = true;

    [[nodiscard]] bool calls() const noexcept { return open || !tools.empty(); } // false: the turn may call none
};

// The policy `choice` asks for over `declared` (null: none declared; it must outlive the policy), or
// nullopt when the turn is unconstrained. Its strict tools must be prepared (prepare_strict_tools)
// before a grammar is made of it. Throws RequestError (InvalidToolConstraint) for an
// undeclared name or a required call without callable tools.
[[nodiscard]] std::optional<ToolPolicy> select_tool_policy(const DeclaredTools* declared, const ToolChoice& choice);

// `opens_reasoning`: the prompt ends inside <think>. Throws RequestError on an invalid constraint.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_turn_grammar(text::GrammarCompiler& compiler, const ControlTokens& controls, bool opens_reasoning,
                     const std::optional<OutputConstraint>& content, const ToolPolicy* tools,
                     text::GrammarCompiler::Compile mode);

} // namespace infernix::models::hy4_flash
