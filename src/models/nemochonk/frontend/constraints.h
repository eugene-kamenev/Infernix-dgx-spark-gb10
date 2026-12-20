#pragma once

// NemoChonk's constrained output (docs/maintainer/constrained-decoding.md): the grammar compiler
// over the Tekken vocabulary and the grammar of one Mistral V15 assistant turn under a content
// constraint, a tool policy, or both.
//
// A Mistral V15 assistant turn consists of:
// - optional thinking blocks: `[THINK]` free text `[/THINK]`, where free text admits any ordinary
//   token except the four output control markers (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`);
// - answer content (under a content constraint) or free content (under an optional tool policy);
// - tool calls: `[TOOL_CALLS]NAME[ARGS]ARGS_JSON`, repeated when parallel calls are allowed.
//   ARGS_JSON is the tool's prepared JSON Schema when `tool.strict` is true, else any JSON object.
//
// The four output markers are spelled `\xff` (invalid UTF-8) in the compiler's vocabulary so no
// byte-level rule (JSON, regex, GBNF) can accidentally match a marker; every other special token
// has an empty spelling and is excluded, and `</s>` is supplied as EOS.

#include "infernix/types.h"
#include "models/nemochonk/frontend/output_session.h"
#include "models/nemochonk/frontend/resources.h"
#include "text/grammar.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace infernix::text {
class Tokenizer;
}

namespace infernix::models::nemochonk {

// The four output control tokens in reserved order: [THINK], [/THINK], [TOOL_CALLS], [ARGS].
[[nodiscard]] std::vector<TokenId> grammar_markers(const ControlTokens& controls);

// Builds the shared GrammarCompiler over the Tekken vocabulary: ordinary tokens keep their raw
// bytes, the four output markers get 0xFF (reserved), every other special token gets empty bytes,
// and `eos` holds the model's stop token(s) (</s>).
[[nodiscard]] std::unique_ptr<text::GrammarCompiler>
make_grammar_compiler(const text::Tokenizer& tokenizer, const ControlTokens& controls,
                      std::vector<TokenId> eos, std::size_t cache_bytes);

// The callable tools of one constrained tool turn.
struct ToolPolicy {
    std::vector<DeclaredTool> tools; // empty: the turn may call none
    bool required = false;
    bool parallel = true;
};

// Selects the constrained tool policy for `choice` over `declared` (null: no tools declared).
// Returns std::nullopt when the turn is unconstrained (loose parallel auto over non-strict tools
// under ToolConstraintMode::Automatic, or no tools declared). Throws RequestError
// (InvalidToolConstraint) if `choice` names an undeclared tool or requires a call with no
// callable tools.
[[nodiscard]] std::optional<ToolPolicy> select_tool_policy(const ToolNames* declared,
                                                           const ToolChoice& choice);

// Compiles one turn's grammar matcher for `content`, `tools`, or both (`content` must be JSON
// when combined with active callable tools). Throws RequestError on invalid constraints or schemas.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_turn_grammar(text::GrammarCompiler& compiler, const ControlTokens& controls,
                     const std::optional<OutputConstraint>& content, const ToolPolicy* tools,
                     text::GrammarCompiler::Compile mode);

} // namespace infernix::models::nemochonk
