// infernix::ops - NemoChonk DSA sparse MQA attention launcher.
#include "ops/launcher/dsa_attention.h"

#include "ops/kernel/dsa_attention.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

__global__ void fill_causal_lens_kernel(std::int32_t* __restrict__ lens, std::int32_t start_value,
                                        std::int32_t count) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { lens[i] = start_value + i; }
}

} // namespace

void fill_causal_lens_launch(Tensor& lens, std::int32_t start_value, cudaStream_t stream) {
    const std::int32_t count = lens.ne[0];
    if (count <= 0) return;
    constexpr std::int32_t kThreads = 128;
    const std::uint32_t blocks = static_cast<std::uint32_t>((count + kThreads - 1) / kThreads);
    fill_causal_lens_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<std::int32_t*>(lens.data),
                                                             start_value, count);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_quantize_fp8_rows_launch(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                                  cudaStream_t stream) {
    const std::int32_t d    = src_bf16.ne[0];
    const std::int32_t rows = src_bf16.ne[1];
    if (rows <= 0) return;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src_bf16.data) & 15U) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(dst_fp8.data) & 7U) == 0);
    const std::uint32_t blocks = static_cast<std::uint32_t>((rows + 7) / 8);
    if (aligned) {
        dsa_quantize_fp8_rows_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src_bf16.data),
            static_cast<std::uint8_t*>(dst_fp8.data), static_cast<float*>(dst_scales.data), d,
            rows);
    } else {
        dsa_quantize_fp8_rows_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src_bf16.data),
            static_cast<std::uint8_t*>(dst_fp8.data), static_cast<float*>(dst_scales.data), d,
            rows);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_append_kvi_fused_launch(const Tensor& k_bf16, const Tensor& v_bf16,
                                 const Tensor& ik_in_bf16, const Tensor* ik_norm_w,
                                 const Tensor* ik_norm_b, float norm_eps, Tensor& k_dst,
                                 Tensor& v_dst, Tensor& ik_dst, Tensor* ks_dst, Tensor* vs_dst,
                                 Tensor* iks_dst, cudaStream_t stream) {
    const std::int32_t kd   = k_bf16.ne[0];
    const std::int32_t id   = ik_in_bf16.ne[0];
    const std::int32_t rows = k_bf16.ne[1];
    if (rows <= 0) return;
    const bool fp8_kv = (k_dst.dtype == DType::FP8_E4M3FN);
    const bool fp8_ik = (ik_dst.dtype == DType::FP8_E4M3FN);
    const dim3 grid(static_cast<unsigned>((rows + 7) / 8), 3U);
    auto launch = [&](auto fn) {
        fn<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16.data),
            static_cast<const __nv_bfloat16*>(v_bf16.data),
            static_cast<const __nv_bfloat16*>(ik_in_bf16.data),
            ik_norm_w != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_w->data) : nullptr,
            ik_norm_b != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_b->data) : nullptr,
            norm_eps, k_dst.data, v_dst.data, ik_dst.data,
            ks_dst != nullptr ? static_cast<float*>(ks_dst->data) : nullptr,
            vs_dst != nullptr ? static_cast<float*>(vs_dst->data) : nullptr,
            iks_dst != nullptr ? static_cast<float*>(iks_dst->data) : nullptr, kd, id, rows);
    };
    if (fp8_kv && fp8_ik) {
        launch(dsa_append_kvi_fused_kernel<true, true>);
    } else if (fp8_kv) {
        launch(dsa_append_kvi_fused_kernel<true, false>);
    } else if (fp8_ik) {
        launch(dsa_append_kvi_fused_kernel<false, true>);
    } else {
        launch(dsa_append_kvi_fused_kernel<false, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_batch_append_kvi_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                 const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_bf16,
                                 const DsaBatchCacheTargets& targets, bool fp8_kv, bool fp8_ik,
                                 cudaStream_t stream) {
    const std::int32_t kd    = k_bf16.ne[0];
    const std::int32_t id    = ik_bf16.ne[0];
    const std::int32_t total = lanes * tokens_per_lane;
    if (total <= 0) return;
    const dim3 grid(static_cast<unsigned>((total + 7) / 8), 3U);
    auto launch = [&](auto fn) {
        fn<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(k_bf16.data),
                                     static_cast<const __nv_bfloat16*>(v_bf16.data),
                                     static_cast<const __nv_bfloat16*>(ik_bf16.data), targets,
                                     lanes, tokens_per_lane, kd, id);
    };
    if (fp8_kv && fp8_ik) {
        launch(dsa_batch_append_kvi_kernel<true, true>);
    } else if (fp8_kv) {
        launch(dsa_batch_append_kvi_kernel<true, false>);
    } else if (fp8_ik) {
        launch(dsa_batch_append_kvi_kernel<false, true>);
    } else {
        launch(dsa_batch_append_kvi_kernel<false, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_mask_indexer_scores_tree_launch(Tensor& scores, const std::int32_t* tree_masks,
                                         std::int32_t start_position, cudaStream_t stream) {
    const std::int32_t n     = scores.ne[0];
    const std::int32_t width = scores.ne[1];
    if (width <= 0 || n <= 0) return;
    dsa_mask_indexer_scores_tree_kernel<<<static_cast<unsigned>(width), 32U, 0, stream>>>(
        static_cast<float*>(scores.data), tree_masks, n, start_position, width);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_compact_tree_kv_launch(std::int32_t layers, const DsaCompactTreeTargets& targets,
                                std::int32_t start_position, std::int32_t kd, std::int32_t id,
                                bool fp8_kv, bool fp8_ik, const std::int32_t* accepted_path,
                                std::int32_t kept, cudaStream_t stream) {
    if (layers <= 0 || kept <= 1) return;
    const dim3 grid(1U, static_cast<unsigned>(layers), 3U);
    dsa_compact_tree_kv_kernel<<<grid, 64U, 0, stream>>>(
        targets, start_position, kd, id, fp8_kv, fp8_ik, accepted_path, kept);
    CUDA_CHECK(cudaGetLastError());
}

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* idx,
                          std::int32_t start_position, Tensor& out, float scale,
                          cudaStream_t stream, WorkspaceArena* workspace,
                          const Tensor* k_scales, const Tensor* v_scales,
                          bool batch_split_attention, const std::int32_t* tree_masks) {
    const std::int32_t d = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const std::int32_t n    = k.ne[1];
    const std::int32_t topk = idx != nullptr ? idx->ne[0] : n;
    const bool fp8_kv       = (k.dtype == DType::FP8_E4M3FN);
    const float* ks_ptr     = fp8_kv ? static_cast<const float*>(k_scales->data) : nullptr;
    const float* vs_ptr     = fp8_kv ? static_cast<const float*>(v_scales->data) : nullptr;
    const bool aligned_kv =
        ((reinterpret_cast<std::uintptr_t>(q.data) & 15U) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(k.data) & (fp8_kv ? 7U : 15U)) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(v.data) & (fp8_kv ? 7U : 15U)) == 0);

    if (aligned_kv && d == dsa_flash_detail::kD && heads == dsa_flash_detail::kH) {
        const std::int32_t active_keys = idx != nullptr ? topk : n;
        const bool use_splitk =
            (workspace != nullptr) && (tokens <= 16) && (active_keys > 64);
        if (use_splitk) {
            const std::int32_t max_k_splits = (active_keys + 63) / 64;
            // GB10 48-SM wave-exact split-K: tokens*splits -> 48 CTAs (1 full wave) when keys allow.
            const std::int32_t wave_splits = std::max<std::int32_t>(2, (48 + tokens - 1) / tokens);
            const std::int32_t cap_splits  = batch_split_attention ? 32 : 24;
            const std::int32_t splits =
                std::min<std::int32_t>({cap_splits, max_k_splits, wave_splits});
            auto scope = workspace->scope();
            Tensor part_o = workspace->alloc(DType::FP32, {d, heads, tokens, splits});
            Tensor part_m = workspace->alloc(DType::FP32, {heads, tokens, splits});
            Tensor part_l = workspace->alloc(DType::FP32, {heads, tokens, splits});
            const pdl::LaunchConfig cfg{
                dim3(static_cast<std::uint32_t>(tokens), static_cast<std::uint32_t>(splits)),
                dim3(dsa_flash_detail::kThreads), 0, stream};
            auto kernel = fp8_kv ? dsa_flash_mqa_256x16_kernel<true, true>
                                 : dsa_flash_mqa_256x16_kernel<true, false>;
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg, kernel,
                static_cast<const __nv_bfloat16*>(q.data), k.data, v.data, ks_ptr, vs_ptr,
                idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
                start_position, static_cast<__nv_bfloat16*>(out.data),
                static_cast<float*>(part_o.data), static_cast<float*>(part_m.data),
                static_cast<float*>(part_l.data), tokens, n, topk, splits, scale, tree_masks));
            const pdl::LaunchConfig merge_cfg{
                dim3(static_cast<std::uint32_t>(tokens), static_cast<std::uint32_t>(heads)),
                dim3(dsa_flash_detail::kD), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, merge_cfg, dsa_flash_mqa_splitk_merge_kernel,
                static_cast<const float*>(part_o.data), static_cast<const float*>(part_m.data),
                static_cast<const float*>(part_l.data),
                static_cast<__nv_bfloat16*>(out.data), tokens, splits));
            return;
        }
        const pdl::LaunchConfig cfg{
            dim3(static_cast<std::uint32_t>(tokens)), dim3(dsa_flash_detail::kThreads), 0, stream};
        auto kernel = fp8_kv ? dsa_flash_mqa_256x16_kernel<false, true>
                             : dsa_flash_mqa_256x16_kernel<false, false>;
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, cfg, kernel,
            static_cast<const __nv_bfloat16*>(q.data), k.data, v.data, ks_ptr, vs_ptr,
            idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
            start_position, static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr, nullptr,
            tokens, n, topk, 1, scale, tree_masks));
        return;
    }

    constexpr std::int32_t kThreads = 256;
    const std::size_t smem = static_cast<std::size_t>(topk) * sizeof(float);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens), static_cast<std::uint32_t>(heads)),
                                dim3(kThreads), smem, stream};
    auto fallback = fp8_kv ? dsa_attention_kernel<kThreads, true>
                           : dsa_attention_kernel<kThreads, false>;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, fallback,
                                static_cast<const __nv_bfloat16*>(q.data), k.data, v.data,
                                ks_ptr, vs_ptr,
                                idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
                                start_position, static_cast<__nv_bfloat16*>(out.data), d, heads,
                                tokens, n, topk, scale, tree_masks));
}

} // namespace infernix::ops::detail
