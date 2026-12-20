#pragma once

// The NemoChonk frontend resources: the text tokenizer the converter rendered from the
// checkpoint's tekken.json (tokenizer.json: the Tekken byte-level BPE vocabulary, merges and
// added special tokens; tokenizer_config.json: BOS/EOS; generation_config.json: the EOS stop id),
// and the Mistral V15 control-token ids the chat encoding writes. The byte views borrow the
// model's Host backing; the generic text::Tokenizer owns its decoded vocabulary and tables.

#include "models/nemochonk/config.h"
#include "text/tokenizer.h"

#include <memory>
#include <string_view>

namespace infernix::models::nemochonk {

// The Mistral V15 control token ids (all added tokens of the Tekken special-token domain).
struct ControlTokens {
    int bos                  = -1;
    int eos                  = -1;
    int begin_inst           = -1;
    int end_inst             = -1;
    int begin_system         = -1;
    int end_system           = -1;
    int begin_tools          = -1;
    int end_tools            = -1;
    int begin_tool_results   = -1;
    int end_tool_results     = -1;
    int tool_calls           = -1;
    int args                 = -1;
    int begin_think          = -1;
    int end_think            = -1;
    int begin_model_settings = -1;
    int end_model_settings   = -1;
    int image                = -1;
    int image_break          = -1;
    int image_end            = -1;
};

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
    ControlTokens controls;
};

// Build the tokenizer from the text resources, validate its public token domain against the
// embedding rows and resolve the control token ids.
void parse_resources(FrontendResources& resources, const Config& config);

} // namespace infernix::models::nemochonk
