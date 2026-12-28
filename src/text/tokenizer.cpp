#include "text/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernix::text {
namespace {

using Json    = nlohmann::json;
namespace uni = infernix::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kInklingSplitPattern =
    R"ink([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)ink";

// Mistral's n4-v6 Tekken pretokenizer (tekken.json config.pattern): the o200k-style case classes
// without Inkling's contracted suffix, and a digit run grouped in threes from its right end.
constexpr std::string_view kTekkenSplitPattern =
    R"tk([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tk";

// Hy4.1's three Split stages (tokenizer.json, tencent/Hy4.1-flash). The resource writes the CR, LF and CJK range
// ends as the characters themselves, not as regex escapes.
constexpr std::array<std::string_view, 3> kHyV4SplitPatterns{
    R"hy(\p{N}{1,3})hy",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
    "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

void validate_pipeline(const Json& root, const Json& model, TokenizerPipeline pipeline) {
    const char* name = pipeline == TokenizerPipeline::Qwen     ? "Qwen"
                       : pipeline == TokenizerPipeline::Inkling ? "Inkling"
                       : pipeline == TokenizerPipeline::HyV4    ? "HyV4"
                                                                : "Tekken";
    const auto require = [name](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field + " is not supported by the " +
                                        name + " tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    // Omitted pipeline descriptions use the architecture's fixed tokenizer semantics.
    // An explicit description must agree with the implemented transformations.
    if (root.contains("normalizer")) {
        const auto& normalizer = root["normalizer"];
        // Hy4.1 spells "no normalizer" as an empty Sequence.
        const bool empty_sequence = type(normalizer, "Sequence") && normalizer.contains("normalizers") &&
                                    normalizer["normalizers"].is_array() && normalizer["normalizers"].empty();
        require(pipeline == TokenizerPipeline::Qwen
                    ? type(normalizer, "NFC")
                    : normalizer.is_null() || (pipeline == TokenizerPipeline::HyV4 && empty_sequence),
                "normalizer");
    }
    std::span<const std::string_view> split_patterns;
    switch (pipeline) {
    case TokenizerPipeline::Qwen: split_patterns = {&kQwenSplitPattern, 1}; break;
    case TokenizerPipeline::Inkling: split_patterns = {&kInklingSplitPattern, 1}; break;
    case TokenizerPipeline::Tekken: split_patterns = {&kTekkenSplitPattern, 1}; break;
    case TokenizerPipeline::HyV4: split_patterns = kHyV4SplitPatterns; break;
    }
    if (root.contains("pre_tokenizer")) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == split_patterns.size() + 1,
                "pre_tokenizer");
        for (std::size_t index = 0; index < split_patterns.size(); ++index) {
            const auto& split = pre["pretokenizers"][index];
            require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                        split["pattern"].value("Regex", std::string{}) == split_patterns[index] &&
                        split.value("behavior", std::string{}) == "Isolated" &&
                        split.value("invert", Json(false)) == false,
                    "pre_tokenizer.Split");
        }
        const auto& bytes = pre["pretokenizers"].back();
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
    if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        require(type(root["post_processor"], "ByteLevel"), "post_processor");
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    // Each pipeline's own BPE: Qwen and Tekken merge every word, Inkling emits a word that is itself a token whole.
    const bool ignore_merges = pipeline == TokenizerPipeline::Inkling;
    require(model.value("ignore_merges", Json(ignore_merges)) == Json(ignore_merges), "model.ignore_merges");
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        if (occupied_vocab_ids.contains(token.id)) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (occupied_vocab_tokens.contains(token.content) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

uni::CodepointSpan codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

// The whitespace alternatives both patterns end with, \s*[\r\n]+ | \s+(?!\S) | \s+, from a whitespace `begin`:
// through the run's last newline if it has one; else the whole run at the end of the text; else the run without
// its last character when that leaves one (the lookahead's backtrack); else the single character.
// `text_ends` says where the regex's input ends.
template <typename TextEnds>
std::size_t whitespace_end(std::string_view text, std::size_t begin, const TextEnds& text_ends) {
    std::size_t end              = begin;
    std::size_t last_begin       = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count            = 0;
    while (end < text.size()) {
        const uni::CodepointSpan value = codepoint_at(text, end);
        if (!uni::is_whitespace(value.value)) { break; }
        last_begin = end;
        end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = end; }
    }
    if (last_newline_end != std::string_view::npos) { return last_newline_end; }
    if (text_ends(end)) { return end; }
    return count >= 2 ? last_begin : end;
}

std::size_t whitespace_end(std::string_view text, std::size_t begin) {
    return whitespace_end(text, begin, [&](std::size_t offset) { return offset == text.size(); });
}

// The start of the codepoint that ends at `end` (valid UTF-8 already walked forward).
std::size_t previous_codepoint(std::string_view text, std::size_t end) {
    std::size_t offset = end - 1U;
    while (offset > 0 && (static_cast<unsigned char>(text[offset]) & 0xc0U) == 0x80U) { --offset; }
    return offset;
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)? at `offset`: its end, or `offset`. Oniguruma folds case by Unicode: besides the
// ASCII capitals, U+017F LATIN SMALL LETTER LONG S folds to s (no other character folds to one of these letters).
std::size_t contraction_end(std::string_view text, std::size_t offset) {
    if (offset >= text.size() || text[offset] != '\'') { return offset; }
    const auto folded = [&](std::size_t at, std::size_t& next) -> std::int32_t {
        if (at >= text.size()) { return 0; }
        const uni::CodepointSpan value = codepoint_at(text, at);
        next = at + value.length;
        if (value.value >= 'A' && value.value <= 'Z') { return value.value - 'A' + 'a'; }
        return value.value == 0x017F ? 's' : value.value;
    };
    std::size_t second = 0;
    std::size_t third  = 0;
    switch (folded(offset + 1U, second)) {
    case 's':
    case 't':
    case 'm':
    case 'd':
        return second;
    case 'r':
    case 'v':
        return folded(second, third) == 'e' ? third : offset;
    case 'l':
        return folded(second, third) == 'l' ? third : offset;
    default:
        return offset;
    }
}

std::size_t qwen_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    // (?i:'s|'t|'re|'ve|'m|'ll|'d), folded as Oniguruma folds case (contraction_end).
    if (const std::size_t end = contraction_end(text, begin); end != begin) { return end; }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? codepoint_at(text, after_first).value : 0;
    if (is_letter_or_mark(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_letter_or_mark(next))) {
        std::size_t end = is_letter_or_mark(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_letter_or_mark(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) { return after_first; }

    if ((cp == ' ' && has_next && is_non_space_non_letter_mark_number(next)) ||
        is_non_space_non_letter_mark_number(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_non_space_non_letter_mark_number(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }

    return after_first;
}

// One alternative's letter runs from `start`, as Oniguruma backtracks greedy runs:
//   lower_required: [Lu Lt Lm Lo M]* [Ll Lm Lo M]+ (the upper run gives back characters until one of the lower class
//                   starts the lower run);
//   otherwise:      [Lu Lt Lm Lo M]+ [Ll Lm Lo M]*.
// Returns the end of the match, or npos.
std::size_t inkling_letters_end(std::string_view text, std::size_t start, bool lower_required) {
    std::size_t upper_end = start;
    while (upper_end < text.size()) {
        const uni::CodepointSpan value = codepoint_at(text, upper_end);
        if (!uni::is_cased_upper_or_other_letter_or_mark(value.value)) { break; }
        upper_end += value.length;
    }
    const auto lower_run = [&](std::size_t from) {
        while (from < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, from);
            if (!uni::is_cased_lower_or_other_letter_or_mark(value.value)) { break; }
            from += value.length;
        }
        return from;
    };
    if (!lower_required) { return upper_end == start ? std::string_view::npos : lower_run(upper_end); }
    // The longest upper prefix whose next character opens a lower run.
    for (std::size_t split = upper_end;;) {
        if (split < text.size() && uni::is_cased_lower_or_other_letter_or_mark(codepoint_at(text, split).value)) {
            return lower_run(split);
        }
        if (split == start) { return std::string_view::npos; }
        split = previous_codepoint(text, split);
    }
}

// The end of the piece starting at `begin` under Inkling's Split pattern (kInklingSplitPattern), alternative by
// alternative in order (leftmost-first), each with Oniguruma's greedy backtracking.
std::size_t inkling_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    // [^\r\n\p{L}\p{N}]? then the letter runs, then the optional contraction (alternatives 1 and 2).
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const bool lower_required : {true, false}) {
        for (const std::size_t start : {prefix ? after_first : std::string_view::npos, begin}) {
            if (start == std::string_view::npos) { continue; }
            const std::size_t end = inkling_letters_end(text, start, lower_required);
            if (end != std::string_view::npos) { return contraction_end(text, end); }
        }
    }
    // \p{N}{1,3}
    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const auto punctuation = [](std::int32_t value) {
        return !uni::is_whitespace(value) && !uni::is_letter(value) && !uni::is_number(value);
    };
    const bool spaced = cp == ' ' && after_first < text.size() && punctuation(codepoint_at(text, after_first).value);
    if (spaced || punctuation(cp)) {
        std::size_t end = spaced ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!punctuation(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size() && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) { ++end; }
        return end;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }
    return after_first; // unreachable: every codepoint starts one of the alternatives
}

// The end of the piece starting at `begin` under Tekken's Split pattern (kTekkenSplitPattern),
// alternative by alternative in order (leftmost-first), each with Oniguruma's greedy
// backtracking. The letter alternatives are Inkling's without the contracted suffix. The digit
// alternative \p{N}{1,3}(?=(\p{N}{3})*(?!\p{N})) takes the prefix of a digit run that leaves a
// multiple of three digits: the run's length modulo three, or three when it divides evenly.
std::size_t tekken_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const bool lower_required : {true, false}) {
        for (const std::size_t start : {prefix ? after_first : std::string_view::npos, begin}) {
            if (start == std::string_view::npos) { continue; }
            const std::size_t end = inkling_letters_end(text, start, lower_required);
            if (end != std::string_view::npos) { return end; }
        }
    }
    if (uni::is_number(cp)) {
        std::size_t count = 1;
        for (std::size_t at = after_first; at < text.size();) {
            const uni::CodepointSpan value = codepoint_at(text, at);
            if (!uni::is_number(value.value)) { break; }
            at += value.length;
            ++count;
        }
        const std::size_t take = (count - 1U) % 3U + 1U;
        std::size_t end = begin;
        for (std::size_t i = 0; i < take; ++i) { end += codepoint_at(text, end).length; }
        return end;
    }
    const auto punctuation = [](std::int32_t value) {
        return !uni::is_whitespace(value) && !uni::is_letter(value) && !uni::is_number(value);
    };
    const bool spaced = cp == ' ' && after_first < text.size() && punctuation(codepoint_at(text, after_first).value);
    if (spaced || punctuation(cp)) {
        std::size_t end = spaced ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!punctuation(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size() && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) { ++end; }
        return end;
    }
    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }
    return after_first; // unreachable: every codepoint starts one of the alternatives
}

// Hy4.1's CJK Split class: the ideographs U+4E00..U+9FA5 only (not the later additions), hiragana, katakana.
bool is_hy_cjk(std::int32_t cp) noexcept {
    return (cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x30ff);
}

// The letters, marks, digits, punctuation and symbols Unicode 17 added. Hy4.1's reference tokenizer classifies by
// Unicode 16, where these are unassigned and so in no class; utf8proc here is at 17. Another utf8proc may know more
// characters, which this table must then name too: regenerate it before changing the version below.
static_assert(UTF8PROC_VERSION_MAJOR == 2 && UTF8PROC_VERSION_MINOR == 11,
              "kUnicode17Additions belongs to utf8proc 2.11 (Unicode 17)");
constexpr std::pair<std::int32_t, std::int32_t> kUnicode17Additions[] = {
    {0x88f, 0x88f}, {0xc5c, 0xc5c}, {0xcdc, 0xcdc}, {0x1acf, 0x1add}, {0x1ae0, 0x1aeb}, {0x20c1, 0x20c1},
    {0x2b96, 0x2b96}, {0xa7ce, 0xa7cf}, {0xa7d2, 0xa7d2}, {0xa7d4, 0xa7d4}, {0xa7f1, 0xa7f1}, {0xfbc3,
    0xfbd2}, {0xfd90, 0xfd91}, {0xfdc8, 0xfdce}, {0x10940, 0x10959}, {0x10ec5, 0x10ec7}, {0x10ed0, 0x10ed8},
    {0x10efa, 0x10efb}, {0x11b60, 0x11b67}, {0x11db0, 0x11ddb}, {0x11de0, 0x11de9}, {0x16ea0, 0x16eb8},
    {0x16ebb, 0x16ed3}, {0x16ff2, 0x16ff6}, {0x187f8, 0x187ff}, {0x18d09, 0x18d1e}, {0x18d80, 0x18df2},
    {0x1ccfa, 0x1ccfc}, {0x1ceba, 0x1ced0}, {0x1cee0, 0x1cef0}, {0x1e6c0, 0x1e6de}, {0x1e6e0, 0x1e6f5},
    {0x1e6fe, 0x1e6ff}, {0x1f6d8, 0x1f6d8}, {0x1f777, 0x1f77a}, {0x1f8d0, 0x1f8d8}, {0x1fa54, 0x1fa57},
    {0x1fa8a, 0x1fa8a}, {0x1fa8e, 0x1fa8e}, {0x1fac8, 0x1fac8}, {0x1facd, 0x1facd}, {0x1faea, 0x1faea},
    {0x1faef, 0x1faef}, {0x1fbfa, 0x1fbfa}, {0x2b73a, 0x2b73f}, {0x2cea2, 0x2cead}, {0x323b0, 0x33479},
};

bool in_unicode16(std::int32_t cp) noexcept {
    if (cp < std::begin(kUnicode17Additions)->first) { return true; }
    const auto range = std::upper_bound(std::begin(kUnicode17Additions), std::end(kUnicode17Additions), cp,
                                        [](std::int32_t value, const auto& entry) { return value < entry.first; });
    return cp > std::prev(range)->second;
}

bool is_hy_number(std::int32_t cp) noexcept { return uni::is_number(cp) && in_unicode16(cp); }
bool is_hy_word(std::int32_t cp) noexcept { return is_letter_or_mark(cp) && in_unicode16(cp); }
bool is_hy_symbol(std::int32_t cp) noexcept { return uni::is_punctuation_or_symbol(cp) && in_unicode16(cp); }

// The end of the piece starting at `begin` under Hy4.1's three Splits (kHyV4SplitPatterns). The first two cut
// digit and CJK runs out; the third regex then sees each remaining stretch alone, so a digit or CJK character
// ends its input as the end of the text does (its (?!\S) lookahead holds there). A run no alternative matches
// (controls, format characters such as U+200D) stays one piece of its own.
std::size_t hy_word_end(std::string_view text, std::size_t begin) {
    const auto at = [&](std::size_t offset) { return codepoint_at(text, offset); };
    // The end of the third Split's input.
    const auto stops = [&](std::size_t offset) {
        if (offset >= text.size()) { return true; }
        const std::int32_t cp = at(offset).value;
        return is_hy_number(cp) || is_hy_cjk(cp);
    };
    const auto run = [&](std::size_t offset, const auto& member) {
        while (!stops(offset)) {
            const uni::CodepointSpan value = at(offset);
            if (!member(value.value)) { break; }
            offset += value.length;
        }
        return offset;
    };
    const uni::CodepointSpan first = at(begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (is_hy_number(cp)) { // \p{N}{1,3}
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = at(end);
            if (!is_hy_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    if (is_hy_cjk(cp)) {
        std::size_t end = after_first;
        while (end < text.size() && is_hy_cjk(at(end).value)) { end += at(end).length; }
        return end;
    }
    const auto ascii_letter = [](std::int32_t value) {
        return (value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z');
    };
    // [ASCII punctuation][A-Za-z]+ (every ASCII P or S character is in the class)
    if (cp < 0x80 && is_hy_symbol(cp) && after_first < text.size() &&
        ascii_letter(at(after_first).value)) {
        return run(after_first, ascii_letter);
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (is_hy_word(cp)) { return run(begin, is_hy_word); }
    const auto letters_after = [&](std::int32_t value, std::size_t next) {
        return !is_newline(value) && !is_hy_symbol(value) && !stops(next) &&
               is_hy_word(at(next).value);
    };
    if (letters_after(cp, after_first)) { return run(after_first, is_hy_word); }
    //  ?[\p{P}\p{S}]+[\r\n]*
    const bool spaced =
        cp == ' ' && !stops(after_first) && is_hy_symbol(at(after_first).value);
    if (spaced || is_hy_symbol(cp)) {
        const std::size_t end = run(spaced ? after_first : begin, is_hy_symbol);
        return run(end, is_newline);
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin, stops); }
    // No alternative starts here: the gap up to the next match.
    std::size_t end = after_first;
    while (!stops(end)) {
        const uni::CodepointSpan value = at(end);
        if (is_hy_word(value.value) || is_hy_symbol(value.value) ||
            uni::is_whitespace(value.value) || letters_after(value.value, end + value.length)) {
            break;
        }
        end += value.length;
    }
    return end;
}

std::size_t word_end(TokenizerPipeline pipeline, std::string_view text, std::size_t begin) {
    switch (pipeline) {
    case TokenizerPipeline::Qwen: return qwen_word_end(text, begin);
    case TokenizerPipeline::Inkling: return inkling_word_end(text, begin);
    case TokenizerPipeline::Tekken: return tekken_word_end(text, begin);
    case TokenizerPipeline::HyV4: return hy_word_end(text, begin);
    }
    throw std::invalid_argument("Tokenizer: unknown pipeline");
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

// One encode call owns this scratch; words and ordinary-text segments reuse its capacity.
struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

// The tables one encode call reads.
struct BpeModel {
    TokenizerPipeline pipeline;
    const BpeMergeTable& merge_rules;
    const std::array<int, 256>& byte_token_ids;
    const Tokenizer::WordTable& whole_words; // empty unless model.ignore_merges
};

bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized, const BpeModel& bpe,
                               std::size_t max_tokens, BpeScratch& scratch,
                               std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }
    const BpeMergeTable& merge_rules           = bpe.merge_rules;
    const std::array<int, 256>& byte_token_ids = bpe.byte_token_ids;

    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = word_end(bpe.pipeline, normalized, begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (!bpe.whole_words.empty()) {
            if (const auto whole = bpe.whole_words.find(word); whole != bpe.whole_words.end()) {
                ids.push_back(whole->second);
                if (token_ends != nullptr) { token_ends->push_back(end); }
                if (ids.size() == max_tokens) { return false; }
                if (word_ends != nullptr) {
                    word_ends->push_back(BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
                }
                begin = end;
                continue;
            }
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes.push_back(
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1});
        }

        auto& queue = scratch.candidates;
        queue.clear();
        const auto push_candidate = [&](int left, bool heap_ready) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push_back(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
            if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index), false);
        }
        std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
            const BpeCandidate candidate = queue.back();
            queue.pop_back();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous, true);
            push_candidate(candidate.left, true);
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
            if (ids.size() == max_tokens) { return false; }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpeModel& bpe, std::size_t max_tokens, BpeScratch& scratch) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    // Qwen normalizes to NFC; Inkling has no normalizer, so its text is its own normal form.
    const bool nfc = bpe.pipeline == TokenizerPipeline::Qwen;
    std::string nfc_text;
    if (nfc) { nfc_text = uni::normalize_nfc(text); }
    const std::string_view normalized = nfc ? std::string_view(nfc_text) : text;
    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (!append_normalized_bpe_ids(encoded.input_ids, normalized, bpe, max_tokens, scratch,
                                   has_internal_boundary ? &token_ends : nullptr,
                                   has_internal_boundary ? &word_ends : nullptr)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    const auto normalize = [nfc](std::string_view part) { return nfc ? uni::normalize_nfc(part) : std::string(part); };
    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            independently_normalized += normalize(text.substr(raw_begin, raw_end - raw_begin));
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += normalize(text.substr(raw_begin));
    }

    if (independently_normalized != normalized) {
        // A requested marker splits a canonical-composition sequence. The full token stream stays
        // authoritative; conservatively retain only the preceding added-token/ordinary boundary.
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] = TokenBoundaryResult{
                    .exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return true;
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    pipeline_         = resources.pipeline;
    validate_pipeline(root, model, pipeline_);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    vocab_token_to_id_           = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, vocab_token_to_id_);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                               vocab_metadata.occupied_ids, vocab_token_to_id_, added_tokens_);
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (valid_token_ids_[index] && !added_token_ids[index]) {
            decoded_token_bytes_[index] =
                decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
        }
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, tokenizer_label, vocab_token_to_id_);
    byte_token_ids_         = load_byte_token_ids(vocab_token_to_id_);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
    if (pipeline_ == TokenizerPipeline::Inkling) { // model.ignore_merges (validate_pipeline)
        whole_words_.reserve(vocab_token_to_id_.size());
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                whole_words_.emplace(decoded_token_bytes_[index], static_cast<int>(index));
            }
        }
    }
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans, std::span<const std::size_t> forced_splits) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    for (std::size_t index = 0; index < forced_splits.size(); ++index) {
        if (forced_splits[index] > text.size() || (index != 0 && forced_splits[index] < forced_splits[index - 1])) {
            throw std::invalid_argument("Tokenizer forced splits must be ascending input offsets");
        }
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    BpeScratch scratch;
    const BpeModel bpe{.pipeline       = pipeline_,
                       .merge_rules    = bpe_merge_rules_,
                       .byte_token_ids = byte_token_ids_,
                       .whole_words    = whole_words_};
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_piece = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 bpe, options.max_tokens, scratch);
        boundary_cursor = request_end;
        return complete;
    };
    // An ordinary run is encoded piece by piece between the forced splits inside it.
    std::size_t split_cursor     = 0;
    const auto append_ordinary   = [&](std::size_t begin, std::size_t end) {
        while (split_cursor < forced_splits.size() && forced_splits[split_cursor] <= begin) { ++split_cursor; }
        while (split_cursor < forced_splits.size() && forced_splits[split_cursor] < end) {
            const std::size_t split = forced_splits[split_cursor++];
            if (!append_piece(begin, split)) { return false; }
            begin = split;
        }
        return append_piece(begin, end);
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

std::string Tokenizer::decode_bytes(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    text.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    return text;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text = decode_bytes(ids, std::move(options));
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

const AddedToken* Tokenizer::find_added_token(std::string_view content) const noexcept {
    const auto found =
        std::find_if(added_tokens_.begin(), added_tokens_.end(),
                     [&](const AddedToken& token) { return token.content == content; });
    return found == added_tokens_.end() ? nullptr : &*found;
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

} // namespace infernix::text
