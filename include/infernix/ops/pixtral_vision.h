#pragma once

// infernix::ops - Pixtral / Mistral3 vision encoder Ops:
//   - pixtral_rope_2d: Mistral native complex-interleaved axial 2D RoPE on BF16 Q and K.
//   - pixtral_patch_merge_unfold: exact channel-outer 2D spatial unfold (matching F.unfold).

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * In-place Mistral native complex-interleaved axial 2D RoPE for Pixtral ViT.
 *
 * `q` and `k` are contiguous BF16 [head_dim, heads, height * width] with head_dim % 4 == 0 and
 * head_dim <= 128. Patch index t = r * width + c (0 <= r < height, 0 <= c < width).
 *
 * For each complex pair j in [0, head_dim / 2) at channels (2j, 2j + 1):
 *   let R = head_dim / 4:
 *   - j < R:  angle = r * theta^(-4 * j / head_dim)       (even base frequencies -> height)
 *   - j >= R: angle = c * theta^(-(4 * (j - R) + 2) / head_dim)  (odd base frequencies -> width)
 *   (x0, x1) -> (x0 * cos(angle) - x1 * sin(angle), x0 * sin(angle) + x1 * cos(angle)).
 *
 * Evaluated against naive FP64 complex rotation; private arithmetic is FP32, stored once in BF16.
 * No workspace or persistent state.
 */
void pixtral_rope_2d(Tensor& q, Tensor& k, std::int32_t height, std::int32_t width, float theta,
                     cudaStream_t stream);

/**
 * Exact channel-outer 2D spatial merge unfold matching torch.nn.functional.unfold on (1, D, H, W)
 * with kernel_size = stride = merge_size.
 *
 * `x` is contiguous BF16 [D, height * width] (height and width positive multiples of merge_size).
 * `out` is contiguous BF16 [D * merge_size^2, (height / merge_size) * (width / merge_size)].
 *
 * For merged token m = r_m * W_m + c_m, channel d in [0, D), sub-patch (ky, kx) in [0, M)^2:
 *   out[d * M^2 + ky * M + kx, m] = x[d, (r_m * M + ky) * width + (c_m * M + kx)].
 *
 * Exact BF16 element copies; inputs and output must not alias. No workspace.
 */
void pixtral_patch_merge_unfold(const Tensor& x, Tensor& out, std::int32_t height,
                                std::int32_t width, std::int32_t merge_size, cudaStream_t stream);

} // namespace infernix::ops
