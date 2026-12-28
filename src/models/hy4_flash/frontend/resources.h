#pragma once

// Hy4.1 Flash frontend resources: the tokenizer the converter carried over from the checkpoint
// (tools/convert/hy4_flash_tokenizer.py) and the ids of the control tokens the chat format uses.
// The byte views borrow the model's Host backing; text::Tokenizer owns its decoded tables.

#include "infernix/types.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace infernix::models::hy4_flash {

struct ControlTokens {
    TokenId start               = -1; // <｜hy_start｜>
    TokenId middle              = -1; // <｜hy_middle｜>
    TokenId end                 = -1; // <｜hy_end｜>, the turn's end and the model's EOS
    TokenId end_of_text         = -1; // <｜hy_EOT｜>, never part of a reply: a stop as well
    TokenId reasoning_mode      = -1; // <｜reasoning_mode｜>
    TokenId begin_think         = -1;
    TokenId end_think           = -1;
    TokenId begin_calls         = -1; // <tool_calls>
    TokenId end_calls           = -1;
    TokenId begin_call          = -1; // <tool_call>
    TokenId end_call            = -1;
    TokenId begin_key           = -1; // <arg_key>
    TokenId end_key             = -1;
    TokenId begin_value         = -1; // <arg_value>
    TokenId end_value           = -1;
    TokenId begin_tool_response = -1; // <tool_response>
    TokenId end_tool_response   = -1;
};

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
    // The release suffix inside every control token (":opensource" in the public checkpoint). It is
    // read from the vocabulary: other conversions were seen with another one.
    std::string control_suffix;
    ControlTokens controls;
};

// Builds the tokenizer, checks that every embedding row has exactly one token and resolves the
// control tokens. Throws std::invalid_argument for resources that are not Hy4.1's.
void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows);

} // namespace infernix::models::hy4_flash
