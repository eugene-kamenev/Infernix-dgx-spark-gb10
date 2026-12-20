#pragma once

// NemoChonk Pixtral + Mistral3 patch_merge vision tower execution.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace infernix::models::nemochonk::execution {

struct VisionImageInput {
    std::int32_t patch_height = 0; // H_p (positive multiple of spatial_merge_size)
    std::int32_t patch_width  = 0; // W_p (positive multiple of spatial_merge_size)
    // Contiguous host BF16 patches [C * patch_size * patch_size, H_p * W_p], CHW order per patch.
    std::span<const std::uint16_t> patches;
};

// Peak WorkspaceArena bytes needed to encode a single image with up to `max_patches` raw patches.
[[nodiscard]] std::uint64_t vision_workspace_bytes(const Config& config, std::int32_t max_patches);

// Encode one image through Pixtral (patch_conv -> ln_pre -> 30x [RMSNorm + 2D RoPE + full
// bidirectional attention + RMSNorm + SwiGLU]) and Mistral3 patch_merge projector
// (pre_mm_projector_norm -> channel-outer 2x2 F.unfold -> patch_merger -> adapter_in -> GELU ->
// adapter_out), writing contiguous BF16 [out_hidden_size, (H_p/M)*(W_p/M)] into `out`.
void encode_vision_image(const Parameters& params, const Config& config,
                         const VisionImageInput& image, Tensor& out, WorkspaceArena& arena,
                         cudaStream_t stream);

} // namespace infernix::models::nemochonk::execution
