#pragma once

// Found before src/ in the scripted server's include path: the costs of the FP8 models, which the real policy weighs.

#include "core/weight.h"
#include "models/hy4_flash/dfly/length.h"
#include "models/hy4_flash/matrices.h"

#include <span>

namespace infernix::models::hy4_flash::dfly {

[[nodiscard]] RoundCosts measured_costs(QType target, QType drafter); // the real one

[[nodiscard]] static inline RoundCosts round_costs(std::span<const StoredMatrix>, std::span<const StoredMatrix>) {
    return measured_costs(QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_BF16);
}

} // namespace infernix::models::hy4_flash::dfly
