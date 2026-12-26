#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops::detail {

struct Nvfp4WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t required_payload_bytes;
};

Nvfp4WeightGeometry validate_nvfp4_weight(const Weight& weight, const char* operation);

[[nodiscard]] inline bool valid_nvfp4_coefficient(const Weight& w) noexcept {
    return (w.weight_multiplier > 0.0F) != (w.weight_scale_divisor > 0.0F);
}

[[nodiscard]] inline float nvfp4_a16_alpha(const Weight& w) noexcept {
    return w.weight_multiplier > 0.0F ? w.weight_multiplier : 1.0F / w.weight_scale_divisor;
}

[[nodiscard]] inline float nvfp4_a4_alpha(const Weight& w) noexcept {
    return w.weight_multiplier > 0.0F ? w.input_scale * w.weight_multiplier
                                      : 1.0F / (w.input_scale_divisor * w.weight_scale_divisor);
}

[[nodiscard]] inline float nvfp4_a8_alpha(const Weight& w) noexcept { return 0.5F * nvfp4_a16_alpha(w); }

} // namespace infernix::ops::detail
