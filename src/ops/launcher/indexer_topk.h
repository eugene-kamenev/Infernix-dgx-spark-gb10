#pragma once

// infernix::ops::detail - private launch prototype for the DeepSeek-V4.1 indexer top-k selection
// Op (ds41_ref.py Layer.indexer).

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void indexer_topk_launch(const Tensor& scores, const Tensor& lens, const Tensor* blocks,
                         Tensor& out, std::int32_t topk, std::int32_t offset,
                         std::int32_t multiprocessor_count, cudaStream_t stream,
                         WorkspaceArena* workspace = nullptr);

}  // namespace infernix::ops::detail
