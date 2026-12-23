#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 indexer selection (design §4; ds41_ref.py `Layer.indexer`). For every query
 * position t the reachable compressed positions are d < lens[t]; when a candidate-block mask is
 * supplied, a position is reachable only inside a kept block (blocks[d / 8, t] != 0). The top
 * `topk` positions by (masked) score are selected, sorted ascending, and written as
 *
 *     out[j, t] = (position < lens[t]) ? position + offset : -1
 *
 * (offset is the number of window rows that precede the compressed rows in the attention KV, so
 * the selected indices point into the concatenated [window | compressed] rows; -1 means none).
 *
 * scores is FP32 [clen, T]; lens I32 [T] (0 <= lens[t] <= clen); blocks, when not null, is U8
 * [ceil(clen / 8), T] (0/1); out is I32 [topk, T], topk <= clen. Ties select the lower position
 * (deterministic; the reference's torch.topk leaves ties implementation-defined). The selected
 * positions are sorted ascending. The selection is exact: it depends only on the FP32 scores and
 * the integer masks. When `workspace` is non-null and `clen >= 32768`, uses a multi-CTA split-N
 * exact radix path across SMs.
 */
void indexer_topk(const Tensor& scores, const Tensor& lens, const Tensor* blocks, Tensor& out,
                  std::int32_t topk, std::int32_t offset, cudaStream_t stream = nullptr,
                  WorkspaceArena* workspace = nullptr);

}  // namespace infernix::ops
