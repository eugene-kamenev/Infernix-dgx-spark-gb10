// The Engram stage's hash against the converter's rows (generate_engram_rows.py, itself equal to the
// reference), for one call and for every cut of the text, and its refusal of ids outside the vocabulary.

#include "models/hy4_flash/execution/engram.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models::hy4_flash;

namespace {

// The checkpoint's table sizes, as its artifact records them.
constexpr std::array<std::array<std::uint64_t, 16>, 4> kSizes{{
    {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147, 10312177, 10312187, 10312207, 10312213,
     10312229, 10312241, 10312249, 10312259},
    {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453, 10312457, 10312483, 10312507, 10312513,
     10312531, 10312543, 10312567, 10312571},
    {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747, 10312759, 10312789, 10312811, 10312823,
     10312867, 10312873, 10312889, 10312903},
    {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057, 10313063, 10313117, 10313123, 10313129,
     10313161, 10313179, 10313189, 10313201},
}};

template <class T> std::vector<T> values(std::istringstream& line) {
    std::vector<T> out;
    for (T v; line >> v;) { out.push_back(v); }
    return out;
}

void check(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

} // namespace

int main() try {
    std::ifstream in(std::string(INFERNIX_SOURCE_DIR) + "/tests/fixtures/hy4_flash/engram_rows.txt");
    check(static_cast<bool>(in), "the fixture is missing");
    std::vector<std::int32_t> tokens, map(120832, 0);
    EngramConfig config;
    std::vector<std::vector<std::uint32_t>> want;
    for (std::string text; std::getline(in, text);) {
        std::istringstream line(text);
        std::string kind;
        line >> kind;
        if (kind == "T") {
            tokens = values<std::int32_t>(line);
        } else if (kind == "M") {
            const auto mapped = values<std::int32_t>(line);
            check(mapped.size() == tokens.size(), "one mapped id per token");
            for (std::size_t i = 0; i < tokens.size(); ++i) { map[static_cast<std::size_t>(tokens[i])] = mapped[i]; }
        } else if (kind == "P") {
            std::int32_t mapped = 0;
            line >> config.pad_token_id >> mapped;
            map[static_cast<std::size_t>(config.pad_token_id)] = mapped;
        } else if (kind == "L") {
            EngramLayerConfig layer;
            std::uint32_t one_based = 0;
            line >> layer.layer >> one_based >> layer.row_base;
            layer.head_sizes = kSizes.at(config.layers.size());
            for (std::size_t h = 1; h < 16; ++h) { layer.head_offsets[h] = layer.head_offsets[h - 1] + layer.head_sizes[h - 1]; }
            config.layers.push_back(layer);
            want.emplace_back();
        } else if (kind == "X") {
            for (auto& m : config.layers.back().multipliers) { line >> m; }
        } else if (kind == "R") {
            const auto row = values<std::uint32_t>(line);
            check(row.size() == 17, "a row line holds 17 numbers");
            want.back().insert(want.back().end(), row.begin() + 1, row.end());
        }
    }
    check(config.layers.size() == 4 && tokens.size() == 96, "the fixture's extents");
    const std::span<const std::int32_t> text(tokens);
    for (std::size_t l = 0; l < 4; ++l) {
        check(want[l].size() == tokens.size() * 16, "the fixture's rows");
        for (const std::size_t width : {std::size_t{96}, std::size_t{1}, std::size_t{2}, std::size_t{7}}) {
            std::vector<std::uint32_t> got;
            for (std::size_t at = 0; at < tokens.size(); at += width) {
                const auto part = text.subspan(at, std::min(width, tokens.size() - at));
                const auto back = std::min<std::size_t>(at, 2);
                std::vector<std::uint32_t> rows(part.size() * 16);
                execution::engram_rows(config, config.layers[l], map, text.subspan(at - back, back), part, rows);
                got.insert(got.end(), rows.begin(), rows.end());
            }
            check(got == want[l], "layer " + std::to_string(config.layers[l].layer) + " cut by " + std::to_string(width));
        }
    }
    const std::int32_t outside[] = {120832};
    std::vector<std::uint32_t> rows(16);
    bool refused = false;
    try {
        execution::engram_rows(config, config.layers[0], map, {}, outside, rows);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "an id outside the vocabulary must be refused");
    std::cout << "hy4_flash Engram rows match the reference\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
