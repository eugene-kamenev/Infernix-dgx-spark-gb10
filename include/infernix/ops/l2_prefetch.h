#pragma once

#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::ops {

/// Device memory a later kernel reads: `runs` runs of `bytes`, `stride` apart.
struct L2Span {
    const void* data   = nullptr;
    std::size_t bytes  = 0;
    std::size_t stride = 0;
    std::uint32_t runs = 1;
};

/// Inkling 2's first visit asks for 35 with 8-bit weights: codes and scales of its eight inputs,
/// its output and the next one's inputs, and a router.
inline constexpr std::size_t kL2PrefetchSpans = 48;
/// Maximum default blocks of a prefetch on wide-L2 discrete GPUs (RTX 5090: 96 MiB L2).
inline constexpr int kL2PrefetchBlocks = 8;

/// Hardware-sized default block count for the current CUDA device: 1 block on small-L2 unified
/// GPUs (GB10: 24 MiB L2, ~246 GB/s LPDDR5X where >1 block overflows the L2 MSHR fill queue and
/// drops fire-and-forget prefetches), kL2PrefetchBlocks (8) on wide-L2 GPUs (> 32 MiB L2).
[[nodiscard]] int default_l2_prefetch_blocks();

/// Brings the spans (at most kL2PrefetchSpans of them; empty ones are skipped) into L2, the first
/// span first and in a span the front of every run before their next bytes. Nothing is written and
/// no output depends on it. Passing `blocks < 0` selects `default_l2_prefetch_blocks()`; `blocks == 0`
/// throws `std::invalid_argument`.
void l2_prefetch(std::span<const L2Span> spans, cudaStream_t stream, int blocks = -1);

/// Appends `weight`, codes and scales, in the order its decode kernels take them: all rows along K
/// together where it lies by rows (nvfp4 in block_scale_k16_m128x4, row-scaled FP8, Q8_G32_FP16),
/// else its payload as it lies.
void append_weight(std::vector<L2Span>& spans, const Weight& weight);

} // namespace infernix::ops
