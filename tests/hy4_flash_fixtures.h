#pragma once

// Data and skip rules shared by the Hy4.1 Flash tests. The data is licensed and large, so it is not in the
// repository. Three environment variables, the same for every test (tests/convert/test_hy4_flash.py reads the
// last one too):
//
//   INFERNIX_HY4_FIXTURES  directory holding
//                            *.safetensors  and weights/: output of models/hy4_flash/oracle/generate_golden.py
//                            tokenizer/     output of generate_tokenizer_golden.py and generate_prompt_golden.py
//   INFERNIX_HY4_ARTIFACT  the converted model, its Engram volume beside it as <file>.ngram
//   INFERNIX_HY4_STRICT    set and not "0": a test that would skip fails instead
//
// A test without its data or device returns skip(), which CTest shows as Skipped (SKIP_RETURN_CODE 77). Checks
// that need the data are tests of their own (*_golden, *_fixture), so a skip never hides behind passing synthetic
// checks. Once the variable is set, a missing file is an error and not a skip.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace infernix::test::hy4_flash {

inline int skip(std::string_view missing) {
    const char* value = std::getenv("INFERNIX_HY4_STRICT");
    const bool strict = value != nullptr && *value != '\0' && std::string_view(value) != "0";
    std::printf("%s: %.*s\n", strict ? "FAIL (INFERNIX_HY4_STRICT forbids skipping)" : "SKIP", static_cast<int>(missing.size()), missing.data());
    std::fflush(stdout);
    return strict ? 1 : 77;
}

inline int skip_without_device() { return skip("no usable CUDA device"); }
inline int skip_without_fixtures() { return skip("INFERNIX_HY4_FIXTURES is not set"); }

// The fixture directory; empty when the variable is not set.
inline std::string fixtures() {
    const char* value = std::getenv("INFERNIX_HY4_FIXTURES");
    return value == nullptr ? std::string{} : std::string(value);
}
inline std::string weights(const std::string& file) { return fixtures() + "/weights/" + file; }
inline std::string tokenizer() { return fixtures() + "/tokenizer"; }

} // namespace infernix::test::hy4_flash
