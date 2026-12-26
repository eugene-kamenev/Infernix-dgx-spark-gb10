// infernix::ops - DeepSeek-V4.1 indexer top-k selection launcher (ds41_ref.py Layer.indexer).
#include "ops/launcher/indexer_topk.h"

#include "ops/kernel/indexer_topk.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void indexer_topk_launch(const Tensor& scores, const Tensor& lens, const Tensor* blocks,
                         Tensor& out, std::int32_t topk, std::int32_t offset,
                         std::int32_t multiprocessor_count, cudaStream_t stream,
                         WorkspaceArena* workspace) {
    (void)multiprocessor_count;
    const std::int32_t clen = scores.ne[0];
    const std::int32_t columns = scores.ne[1];
    const std::int32_t nb = (clen + 7) / 8;
    const std::uint8_t* blk = blocks != nullptr ? static_cast<const std::uint8_t*>(blocks->data) : nullptr;
    if (clen <= 1024) {
        const pdl::LaunchConfig small_cfg{dim3(static_cast<std::uint32_t>(columns)), dim3(128), 0,
                                          stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, small_cfg,
                                    indexer_topk_small_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const std::int32_t*>(lens.data), blk,
                                    static_cast<std::int32_t*>(out.data), clen, columns,
                                    topk, offset, nb));
        return;
    }
    if (blk == nullptr && topk == clen) {
        const pdl::LaunchConfig full_cfg{dim3(static_cast<std::uint32_t>(columns)), dim3(128), 0,
                                         stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, full_cfg,
                                    indexer_topk_full_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const std::int32_t*>(lens.data),
                                    static_cast<std::int32_t*>(out.data), clen, columns,
                                    topk, offset));
        return;
    }
    // Multi-CTA split-N exact radix top-k for deep context (clen >= 32768, blocks == nullptr,
    // small column counts): fans out across 16 CTAs/column so 64K-256K decode saturates GB10 SMs.
    if (workspace != nullptr && blk == nullptr && clen >= 32768 && columns <= 4) {
        constexpr std::int32_t kSplits = 16;
        const std::size_t need_bytes =
            static_cast<std::size_t>(columns) *
            (static_cast<std::size_t>(kSplits) * 2048U * sizeof(std::uint32_t) +
             sizeof(indexer_topk_detail::SplitTopKMeta) +
             static_cast<std::size_t>(kSplits) * 4U * sizeof(std::int32_t) +
             sizeof(std::int32_t)) +
            2048U;
        if (workspace->capacity() >= workspace->used() + need_bytes) {
            auto scope = workspace->scope();
            auto* part_hist = static_cast<std::uint32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * kSplits * 2048U *
                                       sizeof(std::uint32_t))
                    .data);
            auto* meta = static_cast<indexer_topk_detail::SplitTopKMeta*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) *
                                       sizeof(indexer_topk_detail::SplitTopKMeta))
                    .data);
            auto* gt_cnt = static_cast<std::int32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * kSplits * sizeof(std::int32_t))
                    .data);
            auto* eq_cnt = static_cast<std::int32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * kSplits * sizeof(std::int32_t))
                    .data);
            auto* out_base = static_cast<std::int32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * kSplits * sizeof(std::int32_t))
                    .data);
            auto* tie_base = static_cast<std::int32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * kSplits * sizeof(std::int32_t))
                    .data);
            auto* total_out = static_cast<std::int32_t*>(
                workspace->alloc_bytes(static_cast<std::size_t>(columns) * sizeof(std::int32_t))
                    .data);

            const auto* s_ptr = static_cast<const float*>(scores.data);
            const auto* l_ptr = static_cast<const std::int32_t*>(lens.data);
            auto* o_ptr       = static_cast<std::int32_t*>(out.data);
            const dim3 grid_split(static_cast<std::uint32_t>(kSplits),
                                  static_cast<std::uint32_t>(columns));
            const dim3 grid_col(static_cast<std::uint32_t>(columns));

            indexer_topk_detail::indexer_topk_split_hist_kernel<0>
                <<<grid_split, indexer_topk_detail::kSplitNThreads, 0, stream>>>(
                    s_ptr, l_ptr, meta, part_hist, clen, kSplits);
            indexer_topk_detail::indexer_topk_split_reduce_kernel<0>
                <<<grid_col, indexer_topk_detail::kRadixThreads, 0, stream>>>(
                    part_hist, l_ptr, meta, clen, topk, kSplits);
            indexer_topk_detail::indexer_topk_split_hist_kernel<1>
                <<<grid_split, indexer_topk_detail::kSplitNThreads, 0, stream>>>(
                    s_ptr, l_ptr, meta, part_hist, clen, kSplits);
            indexer_topk_detail::indexer_topk_split_reduce_kernel<1>
                <<<grid_col, indexer_topk_detail::kRadixThreads, 0, stream>>>(
                    part_hist, l_ptr, meta, clen, topk, kSplits);
            indexer_topk_detail::indexer_topk_split_hist_kernel<2>
                <<<grid_split, indexer_topk_detail::kSplitNThreads, 0, stream>>>(
                    s_ptr, l_ptr, meta, part_hist, clen, kSplits);
            indexer_topk_detail::indexer_topk_split_reduce_kernel<2>
                <<<grid_col, indexer_topk_detail::kRadixThreads, 0, stream>>>(
                    part_hist, l_ptr, meta, clen, topk, kSplits);
            indexer_topk_detail::indexer_topk_split_count_kernel
                <<<grid_split, indexer_topk_detail::kSplitNThreads, 0, stream>>>(
                    s_ptr, l_ptr, meta, gt_cnt, eq_cnt, clen, kSplits);
            indexer_topk_detail::indexer_topk_split_prefix_kernel<<<grid_col, 32, 0, stream>>>(
                meta, gt_cnt, eq_cnt, out_base, tie_base, total_out, kSplits);
            indexer_topk_detail::indexer_topk_split_emit_kernel
                <<<grid_split, indexer_topk_detail::kSplitNThreads, 0, stream>>>(
                    s_ptr, l_ptr, meta, out_base, tie_base, total_out, o_ptr, clen, topk, offset,
                    kSplits);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    static const cudaError_t kCarveoutInit = cudaFuncSetAttribute(
        indexer_topk_detail::indexer_topk_radix_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    (void)kCarveoutInit;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns)),
                                dim3(indexer_topk_detail::kRadixThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                indexer_topk_detail::indexer_topk_radix_kernel,
                                static_cast<const float*>(scores.data),
                                static_cast<const std::int32_t*>(lens.data), blk,
                                static_cast<std::int32_t*>(out.data), clen, columns, topk,
                                offset, nb));
}

}  // namespace infernix::ops::detail
