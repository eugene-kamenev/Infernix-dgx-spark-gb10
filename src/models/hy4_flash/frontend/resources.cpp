#include "models/hy4_flash/frontend/resources.h"

#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash {
namespace {

std::string find_control_suffix(const text::Tokenizer& tokenizer) {
    constexpr std::string_view head = "<think";
    std::optional<std::string> suffix;
    for (std::size_t id = 0; id < tokenizer.vocab_size(); ++id) {
        const auto token = tokenizer.decoded_token(static_cast<TokenId>(id)).bytes;
        if (!token.starts_with(head) || !token.ends_with('>')) { continue; }
        // An ordinary vocabulary entry could spell the same bytes; only an added token is a marker.
        const text::AddedToken* added = tokenizer.find_added_token(token);
        if (added == nullptr || added->id != static_cast<TokenId>(id)) { continue; }
        if (suffix) { throw std::invalid_argument("hy4_flash tokenizer: more than one thinking marker"); }
        suffix = std::string(token.substr(head.size(), token.size() - head.size() - 1));
    }
    if (!suffix) { throw std::invalid_argument("hy4_flash tokenizer: no thinking marker"); }
    return *suffix;
}

} // namespace

void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows) {
    resources.tokenizer = std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{.tokenizer_json         = resources.tokenizer_json,
                                 .tokenizer_config_json  = resources.tokenizer_config_json,
                                 .generation_config_json = resources.generation_config_json,
                                 .pipeline               = text::TokenizerPipeline::HyV4});
    const text::Tokenizer& tokenizer = *resources.tokenizer;
    const std::size_t count          = tokenizer.vocab_size();
    // Sampling draws from every row the model has logits for, so a row without a token could be drawn.
    if (count != embedding_rows || !tokenizer.has_exact_token_domain(count)) {
        throw std::invalid_argument("hy4_flash tokenizer: " + std::to_string(count) + " token ids for " +
                                    std::to_string(embedding_rows) + " embedding rows; each row needs one token");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    resources.control_suffix     = find_control_suffix(tokenizer);

    const auto control = [&](std::string_view head, std::string_view tail) {
        const std::string content = std::string(head) + resources.control_suffix + std::string(tail);
        const text::AddedToken* token = tokenizer.find_added_token(content);
        if (token == nullptr || token->id < 0) {
            throw std::invalid_argument("hy4_flash tokenizer: missing control token " + content);
        }
        return static_cast<TokenId>(token->id);
    };
    resources.controls = ControlTokens{
        .start               = control("<｜hy_start", "｜>"),
        .middle              = control("<｜hy_middle", "｜>"),
        .end                 = control("<｜hy_end", "｜>"),
        .end_of_text         = tokenizer.find_added_token("<｜hy_EOT｜>") != nullptr
                                   ? tokenizer.find_added_token("<｜hy_EOT｜>")->id
                                   : control("<｜hy_EOT", "｜>"),
        .reasoning_mode      = control("<｜reasoning_mode", "｜>"),
        .begin_think         = control("<think", ">"),
        .end_think           = control("</think", ">"),
        .begin_calls         = control("<tool_calls", ">"),
        .end_calls           = control("</tool_calls", ">"),
        .begin_call          = control("<tool_call", ">"),
        .end_call            = control("</tool_call", ">"),
        .begin_key           = control("<arg_key", ">"),
        .end_key             = control("</arg_key", ">"),
        .begin_value         = control("<arg_value", ">"),
        .end_value           = control("</arg_value", ">"),
        .begin_tool_response = control("<tool_response", ">"),
        .end_tool_response   = control("</tool_response", ">"),
    };
}

} // namespace infernix::models::hy4_flash
