// The Hy4.1 Flash tokenizer against Hugging Face `tokenizers` (generate_tokenizer_golden.py):
// token-for-token over a broad corpus and over every Unicode scalar value in six contexts.
//
// Needs INFERNIX_HY4_FIXTURES (hy4_flash_fixtures.h): its tokenizer/ is the generator's --out directory.

#include "hy4_flash_fixtures.h"
#include "text/tokenizer.h"

#include "nlohmann/json.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xc0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xe0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    } else {
        out += static_cast<char>(0xf0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    }
}

} // namespace

int main() {
    if (test::hy4_flash::fixtures().empty()) { return test::hy4_flash::skip_without_fixtures(); }
    try {
        const std::filesystem::path root(test::hy4_flash::tokenizer());
        const std::string tokenizer_json = read_file(root / "tokenizer.json");
        const std::string config         = read_file(root / "tokenizer_config.json");
        const std::string generation     = read_file(root / "generation_config.json");
        const text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                         .tokenizer_config_json  = config,
                                         .generation_config_json = generation,
                                         .pipeline               = text::TokenizerPipeline::HyV4});
        std::size_t failures = 0, cases = 0;
        const auto fail = [&](const std::string& what) {
            if (++failures <= 20) std::cerr << "FAIL " << what << '\n';
        };

        std::ifstream file(root / "cases.jsonl");
        if (!file) throw std::runtime_error("cannot open cases.jsonl");
        for (std::string line; std::getline(file, line);) {
            const auto row         = nlohmann::json::parse(line);
            const auto text        = row.at("text").get<std::string>();
            const auto literal     = row.at("literal").get<std::vector<int>>();
            const auto parsed      = row.at("parsed").get<std::vector<int>>();
            const std::string name = nlohmann::json(text.substr(0, 80)).dump(-1, ' ', true, nlohmann::json::error_handler_t::replace);
            ++cases;
            if (tokenizer.encode(text, {.parse_added_tokens = false}) != literal) fail("literal " + name);
            if (tokenizer.encode(text) != parsed) fail("parsed " + name);
            if (tokenizer.decode(literal) != text) fail("round trip " + name);
        }

        // Unassigned-character differences between the two Unicode tables would show here.
        const std::string golden = read_file(root / "codepoints.bin");
        std::size_t offset       = 0;
        const auto next          = [&] {
            if (offset + 4 > golden.size()) throw std::runtime_error("codepoints.bin is short");
            std::uint32_t value = 0;
            for (int byte = 0; byte < 4; ++byte)
                value |= static_cast<std::uint32_t>(static_cast<unsigned char>(golden[offset + byte])) << (8 * byte);
            offset += 4;
            return value;
        };
        std::vector<int> want;
        std::size_t codepoints = 0;
        for (std::uint32_t cp = 0; cp < 0x110000; ++cp) {
            if (cp >= 0xd800 && cp < 0xe000) continue;
            std::string c;
            append_utf8(c, cp);
            const std::string texts[] = {c,           "a" + c + "b",  " " + c + c + " ",
                                         "." + c + ".", "  " + c + "1", "\n" + c + "\n中"};
            for (std::size_t context = 0; context < std::size(texts); ++context) {
                want.resize(next());
                for (int& id : want) id = static_cast<int>(next());
                ++codepoints;
                if (tokenizer.encode(texts[context], {.parse_added_tokens = false}) != want)
                    fail("code point " + std::to_string(cp) + " context " + std::to_string(context));
            }
        }
        if (offset != golden.size()) fail("codepoints.bin has trailing data");

        for (const std::string_view bad : {"\xff", "a\xc3", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xc0\xaf"}) {
            try {
                (void)tokenizer.encode(bad);
                fail("malformed UTF-8 was accepted");
            } catch (const std::invalid_argument&) {}
        }
        std::cout << cases << " texts, " << codepoints << " code point cases, " << failures << " failures\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
