#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * One-token (decode) latent shortcut MoE over the routed experts' packed MXFP4 weights in a single
 * call: the device `idx` [topk, 1] (I32) selects each slot's expert, `table` I64 [experts * 4]
 * holds {w1 codes, w1 scales, w2 codes, w2 scales} device pointers per expert, and `x` BF16
 * [latent, 1] is the routed input (memory [1][latent]).
 *
 *   act[r, j]   = bf16( relu2( bf16( sum_k decode(w1[idx[j]])[r, k] * fp32(x[k]) ) ) )
 *   part[r, j]  = bf16( sum_k decode(w2[idx[j]])[r, k] * fp32(act[k, j]) )      // BF16 [latent, topk]
 *   acc[r]      = sum_j fp32(part[r, j]) * wt[j]                                // FP32, j ascending
 *
 * `act` (BF16 [inter, topk]) and `part` (BF16 [latent, topk]) are caller workspace; `acc` is
 * FP32 [latent]. The decode is exact (e2m1 * 2^(scale-127)); the products and reductions are FP32
 * and the storage rounding is BF16. Every slot is computed independently (the reference's expert
 * grouping is per expert; here a single token has one token per slot, and the sum over slots is
 * taken in ascending slot order, so the result is deterministic).
 */
void mxfp4_moe_token(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                     std::int32_t experts, std::int32_t topk, std::int32_t latent,
                     std::int32_t inter, float clamp_scale, Tensor& act, Tensor& part, Tensor& acc,
                     cudaStream_t stream = nullptr);

/**
 * Batched device-dispatched latent shortcut MoE over packed MXFP4 weights (no router D2H copy or
 * host sync): `x` BF16 [latent, tokens], `idx` I32 [topk, tokens], `wt` FP32 [topk, tokens],
 * `act` BF16 [inter, topk * tokens], `part` BF16 [latent, topk * tokens], `acc` FP32 [latent, tokens].
 * When fusing RMSNorm, `rmsnorm_weight` and `normed_out` must both be non-null and `latent <= 1024`.
 */
void mxfp4_moe_batch(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                     std::int32_t experts, std::int32_t topk, std::int32_t latent,
                     std::int32_t inter, float clamp_scale, Tensor& act, Tensor& part, Tensor& acc,
                     cudaStream_t stream = nullptr, WorkspaceArena* workspace = nullptr,
                     bool allow_draft_prune = false, std::uint64_t base_token_mask = 1ULL,
                     float route_scale = 3.16F, const Tensor* rmsnorm_weight = nullptr,
                     float rmsnorm_eps = 0.0F, Tensor* normed_out = nullptr,
                     bool causal_decay = true, std::int32_t batch_lanes = 1,
                     std::uint64_t lead_token_mask = 0ULL, bool allow_a4 = false);

/**
 * GPU-grouped prefill latent shortcut MoE over packed MXFP4 weights using BF16 Tensor Core
 * mma.sync.m16n8k16 with on-the-fly exact MXFP4 dequantization and deterministic atomic-free
 * weighted reduction. Internally chunks tokens at <= 2048 so arena peak stays bounded.
 *
 * `x` BF16 [latent, tokens], `idx` I32 [topk, tokens], `wt` FP32 [topk, tokens],
 * `table` I64 [experts * 4], `acc` FP32 [latent, tokens].
 */
void mxfp4_moe_prefill(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                       std::int32_t experts, std::int32_t topk, std::int32_t latent,
                       std::int32_t inter, float clamp_scale, WorkspaceArena& arena, Tensor& acc,
                       cudaStream_t stream = nullptr, bool allow_a4 = false,
                       bool allow_draft_prune = false, std::uint64_t base_token_mask = 1ULL,
                       float route_scale = 3.16F, bool causal_decay = true,
                       std::uint64_t lead_token_mask = 0ULL);

} // namespace infernix::ops
