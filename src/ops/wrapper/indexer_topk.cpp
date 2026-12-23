// infernix::ops - DeepSeek-V4.1 indexer top-k selection wrapper: validation and launcher
// dispatch (ds41_ref.py Layer.indexer).
#include "infernix/ops/indexer_topk.h"

#include "ops/launcher/indexer_topk.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {

void indexer_topk(const Tensor& scores, const Tensor& lens, const Tensor* blocks, Tensor& out,
                  std::int32_t topk, std::int32_t offset, cudaStream_t stream,
                  WorkspaceArena* workspace) {
    if (topk <= 0 || offset < 0) {
        throw std::invalid_argument("indexer_topk: topk must be positive and offset non-negative");
    }
    if (scores.data == nullptr || scores.dtype != DType::FP32 || scores.ne[0] <= 0 ||
        scores.ne[1] <= 0 || scores.ne[2] != 1 || scores.ne[3] != 1 || !scores.is_contiguous()) {
        throw std::invalid_argument("indexer_topk: scores must be contiguous FP32 [clen, T]");
    }
    const std::int32_t clen = scores.ne[0];
    const std::int32_t columns = scores.ne[1];
    if (topk > clen) {
        throw std::invalid_argument("indexer_topk: topk must not exceed clen");
    }
    if (lens.data == nullptr || lens.dtype != DType::I32 || lens.ne[0] != columns ||
        lens.ne[1] != 1 || lens.ne[2] != 1 || lens.ne[3] != 1 || !lens.is_contiguous()) {
        throw std::invalid_argument("indexer_topk: lens must be contiguous I32 [T]");
    }
    if (blocks != nullptr) {
        const std::int32_t nb = (clen + 7) / 8;
        if (blocks->data == nullptr || blocks->dtype != DType::U8 || blocks->ne[0] != nb ||
            blocks->ne[1] != columns || blocks->ne[2] != 1 || blocks->ne[3] != 1 ||
            !blocks->is_contiguous()) {
            throw std::invalid_argument("indexer_topk: blocks must be contiguous U8 [ceil(clen/8), T]");
        }
    }
    if (out.data == nullptr || out.dtype != DType::I32 || out.ne[0] != topk ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("indexer_topk: out must be contiguous I32 [topk, T]");
    }
    detail::indexer_topk_launch(scores, lens, blocks, out, topk, offset, 0, stream, workspace);
}

}  // namespace infernix::ops
