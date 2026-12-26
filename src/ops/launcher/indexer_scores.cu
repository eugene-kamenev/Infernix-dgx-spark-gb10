// infernix::ops - DeepSeek-V4.1 indexer scores launcher (ds41_ref.py Layer.indexer).
#include "ops/launcher/indexer_scores.h"

#include "ops/kernel/indexer_scores.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void indexer_scores_launch(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                           std::int32_t heads, std::int32_t head_dim, float wts_scale,
                           std::int32_t multiprocessor_count, cudaStream_t stream,
                           const Tensor* k_scales) {
    (void)multiprocessor_count;
    const std::int32_t n       = k.ne[1];
    const std::int32_t columns = q.ne[2];
    const bool fp8_k           = (k.dtype == DType::FP8_E4M3FN);
    const float* ks_ptr        = fp8_k ? static_cast<const float*>(k_scales->data) : nullptr;
    const bool aligned_q       = (reinterpret_cast<std::uintptr_t>(q.data) & 15U) == 0;
    const bool aligned_k       = (reinterpret_cast<std::uintptr_t>(k.data) & (fp8_k ? 7U : 15U)) == 0;

    if (aligned_q && aligned_k && head_dim == 128 && heads > 0 && heads <= 4) {
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + 63) / 64),
                                         static_cast<std::uint32_t>((columns + 3) / 4)),
                                    dim3(256), 0, stream};
        auto kernel = fp8_k ? indexer_scores_tc_d128_kernel<true>
                            : indexer_scores_tc_d128_kernel<false>;
        CUDA_CHECK(pdl::launch_consumer(cfg, kernel,
                                        static_cast<const __nv_bfloat16*>(q.data), k.data, ks_ptr,
                                        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                        static_cast<float*>(out.data), heads, n, columns));
        return;
    }
    if (fp8_k) {
        constexpr std::int32_t kBlock = 64;
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + kBlock - 1) / kBlock),
                                         static_cast<std::uint32_t>(columns)),
                                    dim3(kBlock), 0, stream};
        CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_fp8_kernel,
                                        static_cast<const __nv_bfloat16*>(q.data),
                                        static_cast<const std::uint8_t*>(k.data), ks_ptr,
                                        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                        static_cast<float*>(out.data), head_dim, heads, n, columns));
        return;
    }
    if (aligned_q && aligned_k && (head_dim & 7) == 0 &&
        static_cast<std::int64_t>(heads) * head_dim <= 8192) {
        constexpr std::int32_t kBlock = 128;
        const std::size_t q_bytes =
            static_cast<std::size_t>(heads) * head_dim * sizeof(__nv_bfloat16);
        const std::size_t smem = q_bytes + static_cast<std::size_t>(heads) * sizeof(float);
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + kBlock - 1) / kBlock),
                                         static_cast<std::uint32_t>(columns)),
                                    dim3(kBlock), smem, stream};
        CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_tiled_kernel<kBlock>,
                                        static_cast<const __nv_bfloat16*>(q.data),
                                        static_cast<const __nv_bfloat16*>(k.data),
                                        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                        static_cast<float*>(out.data), head_dim, heads, n, columns));
        return;
    }
    constexpr std::int32_t kBlock = 64;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n + kBlock - 1) / kBlock),
                                     static_cast<std::uint32_t>(columns)),
                                dim3(kBlock), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, indexer_scores_kernel,
                                    static_cast<const __nv_bfloat16*>(q.data),
                                    static_cast<const __nv_bfloat16*>(k.data),
                                    static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                    static_cast<float*>(out.data), head_dim, heads, n, columns));
}

void indexer_pool_q_blk8_launch(const Tensor& q, const Tensor& wts, Tensor& q_blk, Tensor& wts_blk,
                                Tensor& len_blk, std::int32_t start_pos, cudaStream_t stream,
                                Tensor* coarse_len_blk, std::int32_t coarse_group,
                                Tensor* fine_len_blk, std::int32_t fine_cand) {
    const std::int32_t d = q.ne[0], h = q.ne[1], t = q.ne[2];
    const std::int32_t b = q_blk.ne[2];
    indexer_pool_q_blk8_kernel<<<static_cast<std::uint32_t>(b), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(wts.data),
        static_cast<__nv_bfloat16*>(q_blk.data), static_cast<__nv_bfloat16*>(wts_blk.data),
        static_cast<std::int32_t*>(len_blk.data),
        coarse_len_blk != nullptr ? static_cast<std::int32_t*>(coarse_len_blk->data) : nullptr,
        coarse_group,
        fine_len_blk != nullptr ? static_cast<std::int32_t*>(fine_len_blk->data) : nullptr,
        fine_cand, d, h, t, start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_k_coarse_launch(const Tensor& k, Tensor& k_coarse, std::int32_t group_size,
                                  cudaStream_t stream, const Tensor* k_scales) {
    const std::int32_t d        = k.ne[0];
    const std::int32_t n_coarse = k_coarse.ne[1];
    const bool fp8_k            = (k.dtype == DType::FP8_E4M3FN);
    const float* ks_ptr         = fp8_k ? static_cast<const float*>(k_scales->data) : nullptr;
    if (fp8_k) {
        indexer_pool_k_coarse_kernel<true><<<static_cast<std::uint32_t>(n_coarse), 128, 0, stream>>>(
            k.data, ks_ptr, static_cast<__nv_bfloat16*>(k_coarse.data), d, n_coarse, group_size);
    } else {
        indexer_pool_k_coarse_kernel<false><<<static_cast<std::uint32_t>(n_coarse), 128, 0, stream>>>(
            k.data, nullptr, static_cast<__nv_bfloat16*>(k_coarse.data), d, n_coarse, group_size);
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_scores_gathered_launch(const Tensor& q, const Tensor& k, const Tensor& wts,
                                    const Tensor& coarse_idx, std::int32_t start_pos,
                                    std::int32_t group_size, Tensor& out, std::int32_t heads,
                                    std::int32_t head_dim, float wts_scale, cudaStream_t stream,
                                    const Tensor* k_scales) {
    const std::int32_t n        = k.ne[1];
    const std::int32_t columns  = q.ne[2];
    const std::int32_t k_coarse = coarse_idx.ne[0];
    const std::int32_t n_cand   = out.ne[0];
    const bool fp8_k            = (k.dtype == DType::FP8_E4M3FN);
    const float* ks_ptr         = fp8_k ? static_cast<const float*>(k_scales->data) : nullptr;
    const bool aligned_q        = (reinterpret_cast<std::uintptr_t>(q.data) & 15U) == 0;
    const bool aligned_k        = (reinterpret_cast<std::uintptr_t>(k.data) & (fp8_k ? 7U : 15U)) == 0;

    if (aligned_q && aligned_k && head_dim == 128 && heads > 0 && heads <= 4) {
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n_cand + 63) / 64),
                                         static_cast<std::uint32_t>(columns)),
                                    dim3(256), 0, stream};
        auto kernel = fp8_k ? indexer_scores_gathered_tc_d128_kernel<true>
                            : indexer_scores_gathered_tc_d128_kernel<false>;
        CUDA_CHECK(pdl::launch_consumer(
            cfg, kernel, static_cast<const __nv_bfloat16*>(q.data), k.data, ks_ptr,
            static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
            static_cast<const std::int32_t*>(coarse_idx.data), k_coarse, start_pos, group_size,
            static_cast<float*>(out.data), heads, n, columns));
        return;
    }
    constexpr std::int32_t kBlock = 64;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n_cand + kBlock - 1) / kBlock),
                                     static_cast<std::uint32_t>(columns)),
                                dim3(kBlock), 0, stream};
    auto fallback = fp8_k ? indexer_scores_gathered_kernel<true>
                          : indexer_scores_gathered_kernel<false>;
    CUDA_CHECK(pdl::launch_consumer(
        cfg, fallback, static_cast<const __nv_bfloat16*>(q.data), k.data, ks_ptr,
        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
        static_cast<const std::int32_t*>(coarse_idx.data), k_coarse, start_pos, group_size,
        static_cast<float*>(out.data), head_dim, heads, n, columns));
}

void indexer_broadcast_blk8_idx_launch(const Tensor& idx_blk, Tensor& out_idx,
                                       std::int32_t start_pos, cudaStream_t stream,
                                       const Tensor* coarse_idx, std::int32_t coarse_group) {
    const std::int32_t k_pool = idx_blk.ne[0];
    const std::int32_t top_k  = out_idx.ne[0];
    const std::int32_t tokens = out_idx.ne[1];
    if (coarse_idx != nullptr) {
        indexer_broadcast_blk8_idx_kernel<true><<<static_cast<std::uint32_t>(tokens), 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data),
            static_cast<const std::int32_t*>(coarse_idx->data), coarse_idx->ne[0], coarse_group,
            static_cast<std::int32_t*>(out_idx.data), top_k, k_pool, start_pos, tokens);
    } else {
        indexer_broadcast_blk8_idx_kernel<false><<<static_cast<std::uint32_t>(tokens), 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data), nullptr, 0, 0,
            static_cast<std::int32_t*>(out_idx.data), top_k, k_pool, start_pos, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_expand_cached_idx_launch(const Tensor& cached_idx, Tensor& out_idx,
                                      std::int32_t k_hist, std::int32_t base_pos,
                                      std::int32_t pos, cudaStream_t stream) {
    const std::int32_t top_k  = out_idx.ne[0];
    const std::int32_t tokens = out_idx.ne[1];
    indexer_expand_cached_idx_kernel<<<static_cast<std::uint32_t>(tokens), 256, 0, stream>>>(
        static_cast<const std::int32_t*>(cached_idx.data),
        static_cast<std::int32_t*>(out_idx.data), top_k, k_hist, base_pos, pos, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_q_blk8_batch_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                      const Tensor& q, const Tensor& wts, Tensor& q_blk,
                                      Tensor& wts_blk, Tensor& len_blk,
                                      const DsaIndexerBatchDesc& desc, cudaStream_t stream,
                                      Tensor* coarse_len_blk, std::int32_t coarse_group,
                                      Tensor* fine_len_blk, std::int32_t fine_cand) {
    const std::int32_t d = q.ne[0], h = q.ne[1];
    indexer_pool_q_blk8_batch_kernel<<<static_cast<std::uint32_t>(lanes), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(wts.data),
        static_cast<__nv_bfloat16*>(q_blk.data), static_cast<__nv_bfloat16*>(wts_blk.data),
        static_cast<std::int32_t*>(len_blk.data),
        coarse_len_blk != nullptr ? static_cast<std::int32_t*>(coarse_len_blk->data) : nullptr,
        coarse_group,
        fine_len_blk != nullptr ? static_cast<std::int32_t*>(fine_len_blk->data) : nullptr,
        fine_cand, desc, d, h, tokens_per_lane, lanes);
    CUDA_CHECK(cudaGetLastError());
}

void indexer_scores_batch_launch(std::int32_t lanes, const Tensor& q,
                                 const DsaIndexerBatchDesc& desc, const Tensor& wts, Tensor& out,
                                 std::int32_t heads, std::int32_t head_dim, float wts_scale,
                                 bool fp8_k, std::int32_t max_n, cudaStream_t stream) {
    (void)head_dim;
    const std::int32_t out_stride = out.ne[0];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((max_n + 63) / 64), 1U,
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(256), 0, stream};
    auto kernel = fp8_k ? indexer_scores_tc_d128_batch_kernel<true>
                        : indexer_scores_tc_d128_batch_kernel<false>;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, kernel,
                                static_cast<const __nv_bfloat16*>(q.data), desc,
                                static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                static_cast<float*>(out.data), heads, out_stride, lanes));
}

void indexer_scores_gathered_batch_launch(std::int32_t lanes, const Tensor& q,
                                          const DsaIndexerBatchDesc& desc, const Tensor& wts,
                                          const Tensor& coarse_idx, std::int32_t group_size,
                                          Tensor& out, std::int32_t heads, std::int32_t head_dim,
                                          float wts_scale, bool fp8_k, cudaStream_t stream) {
    (void)head_dim;
    const std::int32_t k_coarse = coarse_idx.ne[0];
    const std::int32_t n_cand   = out.ne[0];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n_cand + 63) / 64), 1U,
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(256), 0, stream};
    auto kernel = fp8_k ? indexer_scores_gathered_tc_d128_batch_kernel<true>
                        : indexer_scores_gathered_tc_d128_batch_kernel<false>;
    CUDA_CHECK(pdl::launch_with(
        pdl::Dependency::Serialized, cfg, kernel, static_cast<const __nv_bfloat16*>(q.data), desc,
        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
        static_cast<const std::int32_t*>(coarse_idx.data), k_coarse, group_size,
        static_cast<float*>(out.data), heads, lanes));
}

void indexer_broadcast_blk8_idx_batch_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                             const Tensor& idx_blk, Tensor& out_idx,
                                             const DsaIndexerBatchDesc& desc, cudaStream_t stream,
                                             const Tensor* coarse_idx, std::int32_t coarse_group) {
    const std::int32_t k_pool = idx_blk.ne[0];
    const std::int32_t top_k  = out_idx.ne[0];
    const dim3 grid(static_cast<std::uint32_t>(tokens_per_lane),
                    static_cast<std::uint32_t>(lanes));
    if (coarse_idx != nullptr) {
        indexer_broadcast_blk8_idx_batch_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data),
            static_cast<const std::int32_t*>(coarse_idx->data), coarse_idx->ne[0], coarse_group,
            static_cast<std::int32_t*>(out_idx.data), desc, top_k, k_pool, tokens_per_lane, lanes);
    } else {
        indexer_broadcast_blk8_idx_batch_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data), nullptr, 0, 0,
            static_cast<std::int32_t*>(out_idx.data), desc, top_k, k_pool, tokens_per_lane, lanes);
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_q_blk8_batch_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                             const Tensor& q, const Tensor& wts, Tensor& q_blk,
                                             Tensor& wts_blk, Tensor& len_blk,
                                             const DsaGraphLayerDesc* d_desc, cudaStream_t stream,
                                             Tensor* coarse_len_blk, std::int32_t coarse_group,
                                             Tensor* fine_len_blk, std::int32_t fine_cand) {
    const std::int32_t d = q.ne[0], h = q.ne[1];
    indexer_pool_q_blk8_batch_device_kernel<<<static_cast<std::uint32_t>(lanes), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(wts.data),
        static_cast<__nv_bfloat16*>(q_blk.data), static_cast<__nv_bfloat16*>(wts_blk.data),
        static_cast<std::int32_t*>(len_blk.data),
        coarse_len_blk != nullptr ? static_cast<std::int32_t*>(coarse_len_blk->data) : nullptr,
        coarse_group,
        fine_len_blk != nullptr ? static_cast<std::int32_t*>(fine_len_blk->data) : nullptr,
        fine_cand, d_desc, d, h, tokens_per_lane, lanes);
    CUDA_CHECK(cudaGetLastError());
}

void indexer_scores_batch_device_launch(std::int32_t lanes, const Tensor& q,
                                        const DsaGraphLayerDesc* d_desc, bool use_coarse,
                                        const Tensor& wts, Tensor& out, std::int32_t heads,
                                        std::int32_t head_dim, float wts_scale, bool fp8_k,
                                        std::int32_t bucket_n, cudaStream_t stream) {
    (void)head_dim;
    const std::int32_t out_stride = out.ne[0];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((bucket_n + 63) / 64), 1U,
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(256), 0, stream};
    auto kernel = use_coarse ? indexer_scores_tc_d128_batch_device_kernel<false, true>
                             : (fp8_k ? indexer_scores_tc_d128_batch_device_kernel<true, false>
                                      : indexer_scores_tc_d128_batch_device_kernel<false, false>);
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, kernel,
                                static_cast<const __nv_bfloat16*>(q.data), d_desc,
                                static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                static_cast<float*>(out.data), heads, out_stride, lanes));
}

void indexer_scores_gathered_batch_device_launch(std::int32_t lanes, const Tensor& q,
                                                 const DsaGraphLayerDesc* d_desc, const Tensor& wts,
                                                 const Tensor& coarse_idx, std::int32_t group_size,
                                                 Tensor& out, std::int32_t heads,
                                                 std::int32_t head_dim, float wts_scale, bool fp8_k,
                                                 cudaStream_t stream) {
    (void)head_dim;
    const std::int32_t k_coarse = coarse_idx.ne[0];
    const std::int32_t n_cand   = out.ne[0];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((n_cand + 63) / 64), 1U,
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(256), 0, stream};
    auto kernel = fp8_k ? indexer_scores_gathered_tc_d128_batch_device_kernel<true>
                        : indexer_scores_gathered_tc_d128_batch_device_kernel<false>;
    CUDA_CHECK(pdl::launch_with(
        pdl::Dependency::Serialized, cfg, kernel, static_cast<const __nv_bfloat16*>(q.data), d_desc,
        static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
        static_cast<const std::int32_t*>(coarse_idx.data), k_coarse, group_size,
        static_cast<float*>(out.data), heads, lanes));
}

void indexer_broadcast_blk8_idx_batch_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                                    const Tensor& idx_blk, Tensor& out_idx,
                                                    const DsaGraphLayerDesc* d_desc,
                                                    cudaStream_t stream, const Tensor* coarse_idx,
                                                    std::int32_t coarse_group) {
    const std::int32_t k_pool = idx_blk.ne[0];
    const std::int32_t top_k  = out_idx.ne[0];
    const dim3 grid(static_cast<std::uint32_t>(tokens_per_lane),
                    static_cast<std::uint32_t>(lanes));
    if (coarse_idx != nullptr) {
        indexer_broadcast_blk8_idx_batch_device_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data),
            static_cast<const std::int32_t*>(coarse_idx->data), coarse_idx->ne[0], coarse_group,
            static_cast<std::int32_t*>(out_idx.data), d_desc, top_k, k_pool, tokens_per_lane,
            lanes);
    } else {
        indexer_broadcast_blk8_idx_batch_device_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const std::int32_t*>(idx_blk.data), nullptr, 0, 0,
            static_cast<std::int32_t*>(out_idx.data), d_desc, top_k, k_pool, tokens_per_lane,
            lanes);
    }
    CUDA_CHECK(cudaGetLastError());
}

void indexer_scores_unpooled_batch_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                                 const Tensor& q, const DsaGraphLayerDesc* d_desc,
                                                 const Tensor& wts, Tensor& out, Tensor& out_lens,
                                                 std::int32_t heads, std::int32_t head_dim,
                                                 float wts_scale, bool fp8_k, std::int32_t bucket_n,
                                                 const std::int32_t* tree_masks,
                                                 cudaStream_t stream) {
    (void)head_dim;
    const std::int32_t out_stride = out.ne[0];
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((bucket_n + 63) / 64),
                                     static_cast<std::uint32_t>((tokens_per_lane + 3) / 4),
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(256), 0, stream};
    auto kernel = fp8_k ? indexer_scores_tc_d128_unpooled_batch_device_kernel<true>
                        : indexer_scores_tc_d128_unpooled_batch_device_kernel<false>;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, kernel,
                                static_cast<const __nv_bfloat16*>(q.data), d_desc,
                                static_cast<const __nv_bfloat16*>(wts.data), wts_scale,
                                static_cast<float*>(out.data), heads, out_stride,
                                tokens_per_lane, lanes));
    const dim3 mgrid(static_cast<std::uint32_t>(tokens_per_lane),
                     static_cast<std::uint32_t>(lanes));
    dsa_unpooled_lens_and_tree_mask_device_kernel<<<mgrid, 32, 0, stream>>>(
        static_cast<float*>(out.data), static_cast<std::int32_t*>(out_lens.data), d_desc,
        tree_masks, out_stride, tokens_per_lane, lanes);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace infernix::ops::detail
