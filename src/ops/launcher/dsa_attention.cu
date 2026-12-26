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

__global__ __launch_bounds__(256) void mtp_pack_verify_inputs_kernel(
    const std::int32_t* __restrict__ draft_grid, std::int32_t* __restrict__ batch_ids,
    std::int32_t* __restrict__ drafts_kb, const std::int32_t* __restrict__ cand_step,
    std::int32_t* __restrict__ cand_kb, const float* __restrict__ q_step, float* __restrict__ q_kb,
    std::int32_t B, std::int32_t K, std::int32_t C) {
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t T_per = K + 1;
    const std::int32_t total = B * T_per;
    for (std::int32_t i = tid; i < total; i += 256) {
        const std::int32_t b   = i / T_per;
        const std::int32_t j   = i - b * T_per;
        const std::int32_t tok = draft_grid[j * B + b];
        batch_ids[i]           = tok;
        if (drafts_kb != nullptr && j > 0) { drafts_kb[b * K + (j - 1)] = tok; }
    }
    if (cand_kb != nullptr && q_kb != nullptr) {
        const std::int32_t c_tot = B * K * C;
        for (std::int32_t i = tid; i < c_tot; i += 256) {
            const std::int32_t c   = i % C;
            const std::int32_t tmp = i / C;
            const std::int32_t d   = tmp % K;
            const std::int32_t b   = tmp / K;
            const std::int32_t src = (d * B + b) * C + c;
            cand_kb[i]             = cand_step[src];
            q_kb[i]                = q_step[src];
        }
    }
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

void mtp_pack_verify_inputs_launch(const std::int32_t* draft_grid, std::int32_t* batch_ids,
                                   std::int32_t* drafts_kb, const std::int32_t* cand_step,
                                   std::int32_t* cand_kb, const float* q_step, float* q_kb,
                                   std::int32_t B, std::int32_t K, std::int32_t C,
                                   cudaStream_t stream) {
    if (B <= 0 || K <= 0) { return; }
    mtp_pack_verify_inputs_kernel<<<1, 256, 0, stream>>>(draft_grid, batch_ids, drafts_kb,
                                                         cand_step, cand_kb, q_step, q_kb, B, K, C);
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
                                 cudaStream_t stream, const Tensor* ik_norm_w,
                                 const Tensor* ik_norm_b, float norm_eps) {
    const std::int32_t kd    = k_bf16.ne[0];
    const std::int32_t id    = ik_bf16.ne[0];
    const std::int32_t total = lanes * tokens_per_lane;
    if (total <= 0) return;
    const dim3 grid(static_cast<unsigned>((total + 7) / 8), 3U);
    auto launch = [&](auto fn) {
        fn<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16.data),
            static_cast<const __nv_bfloat16*>(v_bf16.data),
            static_cast<const __nv_bfloat16*>(ik_bf16.data),
            ik_norm_w != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_w->data) : nullptr,
            ik_norm_b != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_b->data) : nullptr,
            norm_eps, targets, lanes, tokens_per_lane, kd, id);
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
            auto kernel = batch_split_attention
                              ? (fp8_kv ? dsa_flash_mqa_256x16_kernel<true, true, true>
                                        : dsa_flash_mqa_256x16_kernel<true, false, true>)
                              : (fp8_kv ? dsa_flash_mqa_256x16_kernel<true, true, false>
                                        : dsa_flash_mqa_256x16_kernel<true, false, false>);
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
            auto merge_kernel = batch_split_attention ? dsa_flash_mqa_splitk_merge_kernel<true>
                                                      : dsa_flash_mqa_splitk_merge_kernel<false>;
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, merge_cfg, merge_kernel,
                static_cast<const float*>(part_o.data), static_cast<const float*>(part_m.data),
                static_cast<const float*>(part_l.data),
                static_cast<__nv_bfloat16*>(out.data), tokens, splits));
            return;
        }
        const pdl::LaunchConfig cfg{
            dim3(static_cast<std::uint32_t>(tokens)), dim3(dsa_flash_detail::kThreads), 0, stream};
        auto kernel = batch_split_attention
                          ? (fp8_kv ? dsa_flash_mqa_256x16_kernel<false, true, true>
                                    : dsa_flash_mqa_256x16_kernel<false, false, true>)
                          : (fp8_kv ? dsa_flash_mqa_256x16_kernel<false, true, false>
                                    : dsa_flash_mqa_256x16_kernel<false, false, false>);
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

void dsa_attention_batched_launch(std::int32_t lanes, std::int32_t tokens_per_lane, const Tensor& q,
                                  const DsaBatchAttendDesc& desc, const Tensor* idx, Tensor& out,
                                  float scale, bool fp8_kv, bool batch_split_attention,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t d            = q.ne[0];
    const std::int32_t heads        = q.ne[1];
    const std::int32_t total_tokens = lanes * tokens_per_lane;
    std::int32_t max_active_keys    = 0;
    const std::int32_t topk         = idx != nullptr ? idx->ne[0] : 0;
    if (idx != nullptr) {
        max_active_keys = topk;
    } else {
        for (std::int32_t b = 0; b < lanes; ++b) {
            max_active_keys =
                std::max(max_active_keys, std::min(desc.n[b], desc.start_pos[b] + tokens_per_lane));
        }
    }
    const std::int32_t max_k_splits = std::max<std::int32_t>(1, (max_active_keys + 63) / 64);
    const std::int32_t wave_splits  = std::max<std::int32_t>(2, (48 + total_tokens - 1) / total_tokens);
    const std::int32_t cap_splits   = batch_split_attention ? 32 : 24;
    const std::int32_t splits       = std::min<std::int32_t>({cap_splits, max_k_splits, wave_splits});

    auto scope    = workspace.scope();
    Tensor part_o = workspace.alloc(DType::FP32, {d, heads, total_tokens, splits});
    Tensor part_m = workspace.alloc(DType::FP32, {heads, total_tokens, splits});
    Tensor part_l = workspace.alloc(DType::FP32, {heads, total_tokens, splits});
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens_per_lane),
                                     static_cast<std::uint32_t>(splits),
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(dsa_flash_detail::kThreads), 0, stream};
    auto kernel = batch_split_attention
                      ? (fp8_kv ? dsa_flash_mqa_256x16_batched_kernel<true, true>
                                : dsa_flash_mqa_256x16_batched_kernel<false, true>)
                      : (fp8_kv ? dsa_flash_mqa_256x16_batched_kernel<true, false>
                                : dsa_flash_mqa_256x16_batched_kernel<false, false>);
    CUDA_CHECK(pdl::launch_with(
        pdl::Dependency::Serialized, cfg, kernel, static_cast<const __nv_bfloat16*>(q.data), desc,
        idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
        static_cast<float*>(part_o.data), static_cast<float*>(part_m.data),
        static_cast<float*>(part_l.data), lanes, tokens_per_lane, topk, splits, scale));

    const pdl::LaunchConfig merge_cfg{
        dim3(static_cast<std::uint32_t>(total_tokens), static_cast<std::uint32_t>(heads)),
        dim3(dsa_flash_detail::kD), 0, stream};
    auto merge_kernel = batch_split_attention ? dsa_flash_mqa_splitk_merge_kernel<true>
                                              : dsa_flash_mqa_splitk_merge_kernel<false>;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, merge_cfg, merge_kernel,
                                static_cast<const float*>(part_o.data),
                                static_cast<const float*>(part_m.data),
                                static_cast<const float*>(part_l.data),
                                static_cast<__nv_bfloat16*>(out.data), total_tokens, splits));
}

void dsa_batch_append_kvi_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                        const Tensor& k_bf16, const Tensor& v_bf16,
                                        const Tensor& ik_bf16, const DsaGraphLayerDesc* d_desc,
                                        bool fp8_kv, bool fp8_ik, cudaStream_t stream,
                                        const Tensor* ik_norm_w, const Tensor* ik_norm_b,
                                        float norm_eps) {
    const std::int32_t kd    = k_bf16.ne[0];
    const std::int32_t id    = ik_bf16.ne[0];
    const std::int32_t total = lanes * tokens_per_lane;
    if (total <= 0) return;
    const dim3 grid(static_cast<unsigned>((total + 7) / 8), 3U);
    auto launch = [&](auto fn) {
        fn<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16.data),
            static_cast<const __nv_bfloat16*>(v_bf16.data),
            static_cast<const __nv_bfloat16*>(ik_bf16.data),
            ik_norm_w != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_w->data) : nullptr,
            ik_norm_b != nullptr ? static_cast<const __nv_bfloat16*>(ik_norm_b->data) : nullptr,
            norm_eps, d_desc, lanes, tokens_per_lane, kd, id);
    };
    if (fp8_kv && fp8_ik) {
        launch(dsa_batch_append_kvi_device_kernel<true, true>);
    } else if (fp8_kv) {
        launch(dsa_batch_append_kvi_device_kernel<true, false>);
    } else if (fp8_ik) {
        launch(dsa_batch_append_kvi_device_kernel<false, true>);
    } else {
        launch(dsa_batch_append_kvi_device_kernel<false, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dsa_attention_batched_device_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                         const Tensor& q, const DsaGraphLayerDesc* d_desc,
                                         const Tensor* idx, Tensor& out, float scale, bool fp8_kv,
                                         bool batch_split_attention, std::int32_t splits,
                                         WorkspaceArena& workspace, cudaStream_t stream,
                                         const std::int32_t* tree_masks) {
    const std::int32_t d            = q.ne[0];
    const std::int32_t heads        = q.ne[1];
    const std::int32_t total_tokens = lanes * tokens_per_lane;
    const std::int32_t topk         = idx != nullptr ? idx->ne[0] : 0;
    const std::int32_t eff_splits   = std::clamp<std::int32_t>(splits, 1, 64);

    auto scope    = workspace.scope();
    Tensor part_o = workspace.alloc(DType::FP32, {d, heads, total_tokens, eff_splits});
    Tensor part_m = workspace.alloc(DType::FP32, {heads, total_tokens, eff_splits});
    Tensor part_l = workspace.alloc(DType::FP32, {heads, total_tokens, eff_splits});
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens_per_lane),
                                     static_cast<std::uint32_t>(eff_splits),
                                     static_cast<std::uint32_t>(lanes)),
                                dim3(dsa_flash_detail::kThreads), 0, stream};
    auto kernel = batch_split_attention
                      ? (fp8_kv ? dsa_flash_mqa_256x16_batched_device_kernel<true, true>
                                : dsa_flash_mqa_256x16_batched_device_kernel<false, true>)
                      : (fp8_kv ? dsa_flash_mqa_256x16_batched_device_kernel<true, false>
                                : dsa_flash_mqa_256x16_batched_device_kernel<false, false>);
    CUDA_CHECK(pdl::launch_with(
        pdl::Dependency::Serialized, cfg, kernel, static_cast<const __nv_bfloat16*>(q.data), d_desc,
        idx != nullptr ? static_cast<const std::int32_t*>(idx->data) : nullptr,
        static_cast<float*>(part_o.data), static_cast<float*>(part_m.data),
        static_cast<float*>(part_l.data), lanes, tokens_per_lane, topk, eff_splits, scale,
        tree_masks));

    const pdl::LaunchConfig merge_cfg{
        dim3(static_cast<std::uint32_t>(total_tokens), static_cast<std::uint32_t>(heads)),
        dim3(dsa_flash_detail::kD), 0, stream};
    auto merge_kernel = batch_split_attention ? dsa_flash_mqa_splitk_merge_kernel<true>
                                              : dsa_flash_mqa_splitk_merge_kernel<false>;
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, merge_cfg, merge_kernel,
                                static_cast<const float*>(part_o.data),
                                static_cast<const float*>(part_m.data),
                                static_cast<const float*>(part_l.data),
                                static_cast<__nv_bfloat16*>(out.data), total_tokens, eff_splits));
}

static __global__ void __launch_bounds__(32)
    dflash2_apply_ngram_hints_kernel(std::int32_t* __restrict__ candidate_ids,
                                     float* __restrict__ scores,
                                     const std::int32_t* __restrict__ ngram_hints,
                                     const std::int32_t* __restrict__ ngram_match_lens,
                                     std::int32_t K, std::int32_t B, bool is_tree) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= K * B || threadIdx.x != 0) return;
    const std::int32_t b    = col / K;
    const std::int32_t k    = col % K;
    const std::int32_t hint = ngram_hints[b * 16 + k];
    if (hint < 0) return;
    const std::int32_t mlen = ngram_match_lens[b];
    std::int32_t* ids       = candidate_ids + static_cast<std::int64_t>(col) * 16;
    float* sc               = scores + static_cast<std::int64_t>(col) * 16;

    std::int32_t found = -1;
    for (std::int32_t r = 0; r < 16; ++r) {
        if (ids[r] == hint) {
            found = r;
            break;
        }
    }
    if (found >= 0) {
        const float boosted = fmaxf(sc[found] + 2.5F, sc[0] + 1.0F);
        sc[found]           = boosted;
        while (found > 0 && sc[found] > sc[found - 1]) {
            const float ts        = sc[found - 1];
            const std::int32_t ti = ids[found - 1];
            sc[found - 1]         = sc[found];
            ids[found - 1]        = ids[found];
            sc[found]             = ts;
            ids[found]            = ti;
            --found;
        }
    } else if (is_tree && k == 0 && mlen >= 8) {
        // Insert at rank 1 so DFlash2's confident rank-0 main chain is never clobbered on prose,
        // while Tree-DFlash2 explores the medium n-gram continuation as a sibling branch.
        for (std::int32_t r = 15; r > 1; --r) {
            ids[r] = ids[r - 1];
            sc[r]  = sc[r - 1];
        }
        ids[1] = hint;
        sc[1]  = sc[0] - 0.25F;
    }
}

void dflash2_apply_ngram_hints_launch(Tensor& candidate_ids, Tensor& scores,
                                      const Tensor& ngram_hints, const Tensor& ngram_match_lens,
                                      std::int32_t K, std::int32_t B, bool is_tree,
                                      cudaStream_t stream) {
    dflash2_apply_ngram_hints_kernel<<<static_cast<std::uint32_t>(K * B), 32, 0, stream>>>(
        static_cast<std::int32_t*>(candidate_ids.data), static_cast<float*>(scores.data),
        static_cast<const std::int32_t*>(ngram_hints.data),
        static_cast<const std::int32_t*>(ngram_match_lens.data), K, B, is_tree);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void __launch_bounds__(32)
    mtp_pack_root_fork_verify_inputs_kernel(const std::int32_t* __restrict__ draft_grid,
                                            const std::int32_t* __restrict__ top_rows_0,
                                            std::int32_t* __restrict__ batch_ids,
                                            std::int32_t* __restrict__ drafts_kb,
                                            const std::int32_t* __restrict__ cand_step,
                                            std::int32_t* __restrict__ cand_kb,
                                            const float* __restrict__ q_step,
                                            float* __restrict__ q_kb, std::int32_t K,
                                            std::int32_t C, std::uint64_t seed,
                                            std::int32_t pos_0) {
    if (threadIdx.x != 0) return;
    const std::int32_t anchor = draft_grid[0];
    const std::int32_t d0     = draft_grid[1];
    for (std::int32_t i = 0; i <= K; ++i) { batch_ids[i] = draft_grid[i]; }
    if (drafts_kb != nullptr) {
        for (std::int32_t i = 0; i < K; ++i) { drafts_kb[i] = draft_grid[i + 1]; }
    }
    std::int32_t d_alt = -1;
    if (q_step == nullptr) {
        if (top_rows_0 != nullptr) {
            const std::int32_t t0 = top_rows_0[0];
            const std::int32_t t1 = top_rows_0[1];
            d_alt                 = (t0 != d0) ? t0 : t1;
        }
    } else {
        for (std::int32_t i = 0; i < K * C; ++i) {
            cand_kb[i] = cand_step[i];
            q_kb[i]    = q_step[i];
        }
        for (std::int32_t c = 0; c < C; ++c) {
            cand_kb[K * C + c] = cand_step[c];
            q_kb[K * C + c]    = q_step[c];
        }
        float rem_mass = 0.0F;
        for (std::int32_t c = 0; c < C; ++c) {
            if (cand_step[c] >= 0 && cand_step[c] != d0 && q_step[c] > 0.0F) {
                rem_mass += q_step[c];
            }
        }
        if (rem_mass > 1.0e-6F) {
            std::uint64_t z = seed ^ (static_cast<std::uint64_t>(pos_0) * 0x9E3779B97F4A7C15ULL) ^
                              0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            const float u   = static_cast<float>((z >> 40) & 0xFFFFFFULL) * (1.0F / 16777216.0F);
            const float tgt = u * rem_mass;
            float acc       = 0.0F;
            for (std::int32_t c = 0; c < C; ++c) {
                if (cand_step[c] >= 0 && cand_step[c] != d0 && q_step[c] > 0.0F) {
                    acc += q_step[c];
                    d_alt = cand_step[c];
                    if (tgt < acc) { break; }
                }
            }
        }
    }
    if (drafts_kb != nullptr) { drafts_kb[K] = d_alt; }
    batch_ids[K + 1] = (d_alt >= 0) ? d_alt : anchor;
}

void mtp_pack_root_fork_verify_inputs_launch(const std::int32_t* draft_grid,
                                             const std::int32_t* top_rows_0,
                                             std::int32_t* batch_ids, std::int32_t* drafts_kb,
                                             const std::int32_t* cand_step, std::int32_t* cand_kb,
                                             const float* q_step, float* q_kb, std::int32_t K,
                                             std::int32_t C, std::uint64_t seed, std::int32_t pos_0,
                                             cudaStream_t stream) {
    mtp_pack_root_fork_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        draft_grid, top_rows_0, batch_ids, drafts_kb, cand_step, cand_kb, q_step, q_kb, K, C, seed,
        pos_0);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
