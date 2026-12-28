#pragma once

// Found before src/ in the test servers' include path. The real loader, for the first decoder layers only:
// INFERNIX_HY4_LAYERS of them, one by default. A few gigabytes instead of the whole model.

#include "../../../../../../../src/models/hy4_flash/load.h"

#include <algorithm>
#include <cstdlib>

namespace infernix::models::hy4_flash {
inline LoadOptions first_layers() {
    const char* value = std::getenv("INFERNIX_HY4_LAYERS");
    return {.layers = value == nullptr ? 1U : static_cast<std::uint32_t>(std::max(1, std::atoi(value)))};
}
} // namespace infernix::models::hy4_flash

#define plan_load(reader) plan_load(reader, ::infernix::models::hy4_flash::first_layers())
