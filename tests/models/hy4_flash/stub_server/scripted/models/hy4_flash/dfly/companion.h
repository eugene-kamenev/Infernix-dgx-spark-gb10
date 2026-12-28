#pragma once

// Found before src/ in the scripted server's include path: a drafter's file without weights. Any artifact will do.

#include "core/device.h"
#include "models/hy4_flash/config.h"
#include "models/hy4_flash/matrices.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::hy4_flash::dfly {

inline constexpr std::int32_t kMaxDrafts = 7;

struct ScriptedCompanion {};
using Companion = ScriptedCompanion;

struct CompanionPlan {
    std::uint64_t device_bytes = 0;
    std::vector<StoredMatrix> matrices;
};
[[nodiscard]] static inline CompanionPlan plan_companion(const artifact::Reader&, const Config&) { return {}; }
[[nodiscard]] static inline std::unique_ptr<Companion> load_companion(const artifact::Reader&, const Config&, DeviceContext&) {
    return std::make_unique<Companion>();
}

} // namespace infernix::models::hy4_flash::dfly
