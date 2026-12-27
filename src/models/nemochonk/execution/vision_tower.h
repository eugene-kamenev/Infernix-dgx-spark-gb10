#pragma once

// NemoChonk Pixtral + Mistral3 patch_merge vision tower execution.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/host_rows.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace infernix::models::nemochonk::execution {

struct VisionImageInput {
    std::int32_t patch_height = 0; // H_p (positive multiple of spatial_merge_size)
    std::int32_t patch_width  = 0; // W_p (positive multiple of spatial_merge_size)
    // Contiguous host BF16 patches [C * patch_size * patch_size, H_p * W_p], CHW order per patch.
    std::span<const std::uint16_t> patches;
};

// Intermediate state of a Pixtral vision image encoded across multiple steps beside active decode
// rounds (models/host_rows.h uses zero-staging DeviceBuffer on GB10 UMA and pinned/pageable host
// memory on discrete GPUs).
struct VisionStepProgress {
    std::size_t layers_done = 0;
    std::optional<HostRows> saved_x;
};

// Number of Pixtral blocks per interleaved step for an image of `num_patches` raw patches.
[[nodiscard]] std::size_t vision_step_blocks(std::int32_t num_patches) noexcept;

// Peak WorkspaceArena bytes needed to encode a single image with up to `max_patches` raw patches.
[[nodiscard]] std::uint64_t vision_workspace_bytes(const Config& config, std::int32_t max_patches);

// Encode up to `max_layers` Pixtral transformer blocks of `image` starting from `progress.layers_done`.
// Returns true once the final layer and Mistral3 patch_merge projector have written `out` (and
// clears `progress`); returns false after saving the intermediate hidden state into `progress.saved_x`.
// Produces bit-identical output to `encode_vision_image`.
[[nodiscard]] bool encode_vision_image_step(const Parameters& params, const Config& config,
                                            const VisionImageInput& image, Tensor& out,
                                            WorkspaceArena& arena, VisionStepProgress& progress,
                                            std::size_t max_layers, cudaStream_t stream);

// Encode one image whole through Pixtral and Mistral3 patch_merge projector.
void encode_vision_image(const Parameters& params, const Config& config,
                         const VisionImageInput& image, Tensor& out, WorkspaceArena& arena,
                         cudaStream_t stream);

} // namespace infernix::models::nemochonk::execution
