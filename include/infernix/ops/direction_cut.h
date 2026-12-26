#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// One lane's cut (--ablate, docs/ablate.md): a unit direction and its strength at one layer. Inactive (no direction,
// or alpha 0) means no cut.
struct DirectionCut {
    const float* direction      = nullptr; // FP32 [H] on the device, unit length
    float alpha                 = 0.0F;
    const std::uint8_t* lane_on = nullptr;
    const std::int32_t* slots   = nullptr;
    std::int32_t width          = 1;

    [[nodiscard]] bool active() const noexcept { return direction != nullptr && alpha != 0.0F; }
};

} // namespace infernix::ops
