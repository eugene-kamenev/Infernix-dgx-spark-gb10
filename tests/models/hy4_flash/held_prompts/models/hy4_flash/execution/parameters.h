#pragma once

// Found before src/ in the include path of test_prefix_opt_out.cpp: a model that is only its configuration
// and a head without weights.

#define Parameters ModelParameters
#include "../../../../../../../src/models/hy4_flash/execution/parameters.h"
#undef Parameters

namespace infernix::models::hy4_flash::execution {

struct Parameters {
    Config configuration;
    Weight output_head{};
    [[nodiscard]] const Config& config() const noexcept { return configuration; }
};

} // namespace infernix::models::hy4_flash::execution
