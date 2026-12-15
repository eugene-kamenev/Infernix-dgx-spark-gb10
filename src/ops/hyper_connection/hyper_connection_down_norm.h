#pragma once

// Fused prefill down projection + on-the-fly per-stream RMSNorm + gates for Q8_G32_FP16 RowSplit
// W_down ([256..260, S*H]). Reads BF16 residual [S*H, T], FP32 inv_rms [S, T], and BF16/FP32
// norm_weight [S*H], applies bf16(residual * inv_rms * (1 + w)) while staging the activation tile
// into shared memory (never materializing [S*H, T] normalized in global memory), folds the <=4
// injection tail rows into tile_m=1 (gridX=2 instead of 3), and emits m = SiLU(bf16(z) / S) and
// inject = 2 * sigmoid(bf16(z) / S) directly in the epilogue (bit-identical to the composed route).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

[[nodiscard]] bool hc_down_norm_gates_supported(const Weight& down, const Tensor& norm_weight,
                                                std::int32_t hidden, std::int32_t streams,
                                                std::int32_t rank, std::int32_t columns) noexcept;

void hc_down_norm_gates(const Tensor& residual, const Tensor& norm_weight, const Tensor& inv_rms,
                        const Weight& down, std::int32_t streams, std::int32_t rank,
                        Tensor& mix, Tensor* inject, cudaStream_t stream);

// Pure pre-normalized FP8 path: reads L2-resident hn_fp8 [S*H, T] (already normed) and down.prepacked_fp8
// rows [0, rank), emitting FP8 E4M3 mix_fp8 [rank, T] using a 48-SM-saturating 32x64 tile (no tail rows).
void hc_down_hn_fp8_gates(const Tensor& hn_fp8, const Weight& down, std::int32_t streams,
                          std::int32_t rank, Tensor& mix_fp8, cudaStream_t stream);

} // namespace infernix::ops::detail
