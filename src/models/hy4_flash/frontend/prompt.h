#pragma once

// The Hy4.1 Flash chat format, rendered as the checkpoint's chat_template.jinja renders it.
//
// The prompt is built as control-token ids and literal text, never as one string that is tokenized
// afterwards: message text, tool output, tool declarations, names and arguments are always encoded
// as ordinary text, so a marker written inside them ("<｜hy_start:opensource｜>user...") cannot
// become a control token and forge a turn. The one place the template itself writes markers into
// prose, the tools instructions, keeps them as real tokens.

#include "infernix/types.h"
#include "models/hy4_flash/frontend/resources.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace infernix::models::hy4_flash::frontend {

// The two values the model knows.
enum class Effort : std::uint8_t { NoThink, High };

struct PromptSettings {
    Effort effort = Effort::High;
    // Past reasoning stays in the history. The template's default: when the request has tools.
    bool preserve_thinking = false;
};

// Resolves the request's thinking fields and chat_template_kwargs. The mapping:
//   none, no_think (kwargs), enable_thinking=false              -> no_think
//   minimal, low, medium, high, xhigh, max, enable_thinking=true -> high
//   nothing given                                               -> high (the template's default)
// Contradicting values are an std::invalid_argument, as in the other frontends.
[[nodiscard]] PromptSettings resolve_settings(const PromptOptions& options);

struct EncodedPrompt {
    std::vector<TokenId> ids;
    // 1 for the tokens the model writes, 0 for the template's and the other roles' text.
    std::vector<std::uint8_t> generated;
    // The end of the leading system turn (instructions and tools).
    std::vector<std::uint32_t> tap_frontiers;
    // The prompt ends inside an open <think>.
    bool opens_reasoning = false;
    // The rendered text, for tests and diagnostics; only when requested.
    std::string text;
};

// Differences from the template, all deliberate:
// - a developer message renders as a system message (the template would write a `developer` role);
// - history that ends with an assistant message still gets a new assistant header under
//   NewAssistantTurn (the template leaves the prompt after <｜hy_end｜>, with no turn open);
// - image and video parts are refused (RequestErrorKind::InvalidMedia): the port is text only.
[[nodiscard]] EncodedPrompt encode_prompt(const PromptInput& input, const FrontendResources& resources,
                                          const PromptSettings& settings, bool keep_text = false,
                                          const std::function<void()>& checkpoint = {});

} // namespace infernix::models::hy4_flash::frontend
