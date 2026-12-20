#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void mxfp4_moe_token_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream);

void mxfp4_moe_batch_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream,
                            WorkspaceArena* workspace, bool allow_draft_prune = false,
                            std::uint32_t base_token_mask = 1U, float route_scale = 3.16F);

void mxfp4_moe_prefill_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                              const Tensor& table, std::int32_t experts, std::int32_t topk,
                              std::int32_t latent, std::int32_t inter, float clamp_scale,
                              WorkspaceArena& arena, Tensor& acc, cudaStream_t stream,
                              bool allow_a4 = false);

} // namespace infernix::ops::detail
