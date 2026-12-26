#pragma once

// The NemoChonk chat encoding: the Mistral V15 instruct format (mistral-common
// `InstructTokenizerV15.encode_instruct` and its normalizer): BOS, `[SYSTEM_PROMPT]` system
// turns, `[AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]` at the first user turn, `[INST]...[/INST]`
// user turns, assistant text and `[THINK]...[/THINK]` reasoning chunks with `[TOOL_CALLS]` /
// `[ARGS]` tool calls, `[TOOL_RESULTS]` tool turns, and the assistant `</s>`.

#include "infernix/types.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/frontend/image.h"
#include "models/nemochonk/frontend/resources.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::nemochonk::frontend {

using Json = nlohmann::ordered_json;

struct EncodedPrompt {
    std::vector<TokenId> ids;
    // 1 for the tokens the model writes (assistant content, tool calls and the EOS), 0 for the
    // template and the user/system/tool text.
    std::vector<std::uint8_t> generated;
    std::vector<PreparedVisionImage> images;
    std::vector<std::uint32_t> tap_frontiers;
    double media_preprocess_seconds = 0.0;
    std::size_t media_cache_hits    = 0;
    std::size_t media_cache_misses  = 0;
    std::size_t built_patch_bytes   = 0;
    std::size_t reused_patch_bytes  = 0;
};

struct PromptEncodingOptions {
    // The [MODEL_SETTINGS] reasoning_effort value: mapped to NemoChonk's accepted set
    // (low/high/max), defaulting to "high" when unset and "low" when thinking disable is requested.
    std::string reasoning_effort = "high";
    // Optional JSON schema emitted as "json_schema" ahead of "reasoning_effort" inside
    // [MODEL_SETTINGS] (Mistral V15 structured-output ModelSettings).
    std::optional<Json> json_schema;
    // When true (PromptContinuationMode::ContinueFinalAssistant), leave the final assistant turn
    // open without a trailing EOS (</s>) so the model continues the prefilled prefix in place.
    bool continue_final_assistant = false;
    // When set (--vision), image media parts are decoded, resized, normalized, and expanded into
    // Mistral V15 [IMG] / [IMG_BREAK] / [IMG_END] token grids.
    std::optional<VisionConfig> vision;
    std::uint32_t vision_max_merged_tokens = 3025;
    // When true (count_tokens), inspect image geometry without pixel decode/resize/patchify.
    bool inspect_media_only = false;
    // Optional shared content-addressed cache of preprocessed Pixtral BF16 patch payloads.
    PixtralMediaCache* media_cache = nullptr;
    std::function<void()> checkpoint;
};

// Render and tokenize the prompt. The message sequence is normalized as the reference does:
// consecutive same-role user/assistant messages are merged (text joined by a blank line across
// messages, adjacent text chunks inside a message kept contiguous), a block of tool results is
// ordered by the preceding assistant tool-call ids, and tool-call arguments are normalized as
// Python's json.dumps renders the parsed value.
EncodedPrompt encode_prompt(const PromptInput& input, const FrontendResources& resources,
                            const PromptEncodingOptions& options);

// The textual form Python's json.dumps(value, ensure_ascii=False) produces (", " and ": "
// separators, no ASCII escaping): the reference's tools, model-settings and tool-argument form.
[[nodiscard]] std::string python_json_dump(const Json& value);

} // namespace infernix::models::nemochonk::frontend
