#pragma once

// The costs the length policy weighs, by the weight formats of the two models. The one place that holds them.

#include "core/weight.h"
#include "models/hy4_flash/dfly/length.h"
#include "models/hy4_flash/matrices.h"

#include <span>

namespace infernix::models::hy4_flash::dfly {

/// The one format of the target's large dense matrices. The latent reductions q_a and kv_a are small and may stay FP8 beside
/// another format. Throws std::invalid_argument for a mix, which has no measured costs.
[[nodiscard]] QType target_format(std::span<const StoredMatrix> target);
/// The one format of the drafter's block matrices; throws std::invalid_argument for a mix.
[[nodiscard]] QType drafter_format(std::span<const StoredMatrix> drafter);

/// Measured costs of a pass and a block. Throws std::invalid_argument for a format nobody has measured: a guess would
/// not change any text, but it would quietly draft too much or too little.
[[nodiscard]] RoundCosts measured_costs(QType target, QType drafter);

/// Of two files' matrices, from their directories: a pair without costs is refused before anything is loaded.
[[nodiscard]] inline RoundCosts round_costs(std::span<const StoredMatrix> target, std::span<const StoredMatrix> drafter) {
    return measured_costs(target_format(target), drafter_format(drafter));
}

} // namespace infernix::models::hy4_flash::dfly
