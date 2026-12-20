// infernix::models::nemochonk - the frontend resources: build the Tekken tokenizer from the
// artifact's text resources, validate its public token domain and resolve the control tokens.

#include "models/nemochonk/frontend/resources.h"

#include "artifact/schema.h"

#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk {
namespace {

int control(const text::Tokenizer& tokenizer, std::string_view content, const char* name) {
    const text::AddedToken* token = tokenizer.find_added_token(content);
    if (token == nullptr || token->id < 0) {
        throw artifact::ArtifactError(std::string("tokenizer lacks the ") + name + " token " +
                                      std::string(content));
    }
    return token->id;
}

} // namespace

void parse_resources(FrontendResources& resources, const Config& config) {
    // The Mistral n4-v6 Tekken tokenizer: no normalizer, the tekken.json Split regex, byte-level
    // BPE that merges every word. The converter's tokenizer resources carry that exact pipeline.
    resources.tokenizer = std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{.tokenizer_json         = resources.tokenizer_json,
                                 .tokenizer_config_json  = resources.tokenizer_config_json,
                                 .generation_config_json = resources.generation_config_json,
                                 .pipeline               = text::TokenizerPipeline::Tekken});
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.text.vocab_size ||
        !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : resources.tokenizer->default_stop_token_ids()) {
        if (!resources.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
    ControlTokens& ids = resources.controls;
    ids.bos                  = control(*resources.tokenizer, "<s>", "BOS");
    ids.eos                  = control(*resources.tokenizer, "</s>", "EOS");
    ids.begin_inst           = control(*resources.tokenizer, "[INST]", "begin-instruction");
    ids.end_inst             = control(*resources.tokenizer, "[/INST]", "end-instruction");
    ids.begin_system         = control(*resources.tokenizer, "[SYSTEM_PROMPT]", "begin-system");
    ids.end_system           = control(*resources.tokenizer, "[/SYSTEM_PROMPT]", "end-system");
    ids.begin_tools          = control(*resources.tokenizer, "[AVAILABLE_TOOLS]", "begin-tools");
    ids.end_tools            = control(*resources.tokenizer, "[/AVAILABLE_TOOLS]", "end-tools");
    ids.begin_tool_results   = control(*resources.tokenizer, "[TOOL_RESULTS]", "begin-tool-results");
    ids.end_tool_results     = control(*resources.tokenizer, "[/TOOL_RESULTS]", "end-tool-results");
    ids.tool_calls           = control(*resources.tokenizer, "[TOOL_CALLS]", "tool-calls");
    ids.args                 = control(*resources.tokenizer, "[ARGS]", "args");
    ids.begin_think          = control(*resources.tokenizer, "[THINK]", "begin-think");
    ids.end_think            = control(*resources.tokenizer, "[/THINK]", "end-think");
    ids.begin_model_settings = control(*resources.tokenizer, "[MODEL_SETTINGS]", "begin-model-settings");
    ids.end_model_settings   = control(*resources.tokenizer, "[/MODEL_SETTINGS]", "end-model-settings");
    ids.image                = control(*resources.tokenizer, "[IMG]", "image");
    ids.image_break          = control(*resources.tokenizer, "[IMG_BREAK]", "image-break");
    ids.image_end            = control(*resources.tokenizer, "[IMG_END]", "image-end");
}

} // namespace infernix::models::nemochonk
