#pragma once

// A made-up Hy4.1 tokenizer: one token per byte and the control tokens the frontend reads, marked special or not as in
// the released tokenizer.json. The frontend's own rules can be tested on it without the model's files.

#include "models/hy4_flash/frontend/resources.h"

#include <nlohmann/json.hpp>

#include <string>
#include <utility>
#include <vector>

namespace infernix::models::hy4_flash::testing {

inline std::string utf8(int codepoint) { // below U+0800
    if (codepoint < 0x80) { return {static_cast<char>(codepoint)}; }
    return {static_cast<char>(0xc0 | codepoint >> 6), static_cast<char>(0x80 | (codepoint & 0x3f))};
}

struct SyntheticTokenizer {
    static constexpr const char* kSuffix = ":test";
    static constexpr TokenId kFirstControl = 256;
    std::string tokenizer, config, generation;
    FrontendResources value;

    SyntheticTokenizer() {
        nlohmann::json vocab = nlohmann::json::object();
        for (int byte = 0, other = 256; byte < 256; ++byte) { // byte-level BPE's spelling of each byte
            const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            vocab[utf8(printable ? byte : other++)] = byte;
        }
        const std::vector<std::pair<std::string, bool>> controls{ // head, special
            {"<｜hy_start", true}, {"<｜hy_middle", true}, {"<｜hy_end", true}, {"<｜hy_EOT", true},
            {"<｜reasoning_mode", true}, {"<｜hy_unused", true}, {"<think", false}, {"</think", false},
            {"<tool_calls", false}, {"</tool_calls", false}, {"<tool_call", false}, {"</tool_call", false},
            {"<arg_key", false}, {"</arg_key", false}, {"<arg_value", false}, {"</arg_value", false},
            {"<tool_response", true}, {"</tool_response", true}};
        nlohmann::json added = nlohmann::json::array(), decoder = nlohmann::json::object();
        TokenId id           = kFirstControl;
        for (const auto& [head, special] : controls) {
            const std::string tail = head.starts_with("<｜") ? "｜>" : ">";
            nlohmann::json token{{"content", head + kSuffix + tail}, {"special", special}, {"single_word", false},
                                 {"lstrip", false}, {"rstrip", false}, {"normalized", false}};
            decoder[std::to_string(id)] = token;
            token["id"]                 = id++;
            added.push_back(token);
        }
        tokenizer = nlohmann::json{{"added_tokens", added},
                                   {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}}}
                        .dump();
        config     = nlohmann::json{{"added_tokens_decoder", decoder}}.dump();
        generation = R"({"eos_token_id": 258})";
        value.tokenizer_json         = tokenizer;
        value.tokenizer_config_json  = config;
        value.generation_config_json = generation;
        parse_resources(value, static_cast<std::uint32_t>(id));
    }
    SyntheticTokenizer(const SyntheticTokenizer&)            = delete;
    SyntheticTokenizer& operator=(const SyntheticTokenizer&) = delete;

    // Text in which the bare tags (<think>, </arg_key>, ...) are control tokens.
    [[nodiscard]] std::vector<TokenId> tokens(std::string text) const {
        for (const char* tag : {"think", "tool_calls", "tool_call", "arg_key", "arg_value", "tool_response"}) {
            for (const std::string open : {"<", "</"}) {
                const std::string from = open + tag + ">", to = open + tag + kSuffix + ">";
                for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size()) {
                    text.replace(at, from.size(), to);
                }
            }
        }
        return value.tokenizer->encode(text);
    }
    [[nodiscard]] TokenId unused() const { return kFirstControl + 5; } // a special token no rule names
};

} // namespace infernix::models::hy4_flash::testing
