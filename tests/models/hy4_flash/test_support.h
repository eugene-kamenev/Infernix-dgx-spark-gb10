#pragma once

#include "hy4_flash_fixtures.h"
#include "models/hy4_flash/frontend/resources.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash::testing {

inline std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// The converter's tokenizer resources in the fixture directory's tokenizer/.
struct Resources {
    std::filesystem::path root;
    std::string tokenizer, config, generation;
    FrontendResources value;

    // False (the test skips) when INFERNIX_HY4_FIXTURES is not set.
    bool load() {
        if (test::hy4_flash::fixtures().empty()) { return false; }
        root                         = test::hy4_flash::tokenizer();
        tokenizer                    = read_file(root / "tokenizer.json");
        config                       = read_file(root / "tokenizer_config.json");
        generation                   = read_file(root / "generation_config.json");
        value.tokenizer_json         = tokenizer;
        value.tokenizer_config_json  = config;
        value.generation_config_json = generation;
        parse_resources(value, 120832);
        return true;
    }
};

// INFERNIX_TEST_HY4_FLASH_STRIDE=n runs every n-th generated case, for slow (sanitizer) builds.
inline std::size_t stride() {
    const char* value = std::getenv("INFERNIX_TEST_HY4_FLASH_STRIDE");
    return value == nullptr ? 1 : std::max<std::size_t>(1, std::strtoull(value, nullptr, 10));
}

struct Checks {
    std::size_t count = 0, failures = 0;
    void operator()(bool ok, const std::string& what) {
        ++count;
        if (!ok && ++failures <= 30) { std::cerr << "FAIL " << what << '\n'; }
    }
    int report() const {
        std::cout << count << " checks, " << failures << " failures\n";
        return failures == 0 ? 0 : 1;
    }
};

} // namespace infernix::models::hy4_flash::testing
