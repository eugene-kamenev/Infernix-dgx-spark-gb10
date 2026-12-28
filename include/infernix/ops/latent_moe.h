#pragma once

// Hy4.1 Flash's latent mixture of experts (transformers modeling_hy_v4_flash.py HYV4FlashMoE,
// vLLM hy_v4_flash/nvidia/moe.py). The router and the shared expert read the full-width input; the
// routed experts read and write a narrower latent. For each column t of x [M, T]:
//
//   p_e     = sigmoid(R_e x_t);  ids = top-k of p_e + bias_e (lower id wins ties)
//   w_j     = scale * p[ids_j] / sum_j p[ids_j]                       -> latent_router
//   z_t     = A_down x_t                                              (H values)
//   g, u    = G_e z_t, U_e z_t                                        (I values each)
//   h       = silu(min(g, limit)) * clamp(u, -limit, limit)
//   r_t     = sum_j w_j D_e h                                         -> latent_experts
//   y_t     = rmsnorm(A_up r_t + S_down(silu(S_gate x_t) * S_up x_t)) (the shared expert is NOT clamped)
//
// The experts are NVFP4 records in the `nvfp4_expert_rg16_v1` layout, all resident in unified memory.

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/// scores[e, t] = sigmoid(gate_e x_t). x BF16 [K, T]; gate BF16 [K, E]; scores FP32 [E, T]. K a multiple of 128,
/// at most 4096; E a multiple of 16, at most 512.
/// Every score is one FP32 tensor-core chain over K in stored order, whatever T is, so a column's bits depend on
/// neither the call's width nor its other columns. (ops::sigmoid_router changes its summation order above 64
/// columns; use it where that is wanted, never mixed with this one in a model.)
void latent_router_scores(const Tensor& x, const Tensor& gate, Tensor& scores, cudaStream_t stream);

/// The scores above, then ids[:, t] = the k experts with the largest score + bias, descending, the lower id first
/// among equal FP32 sums, and weights = scale * score / (sum of the k scores + 1e-20), summed in that order. ids I32 and
/// weights FP32 [k, T], k <= 16. No expert is ever dropped. The scores come from `workspace` (4 E T bytes).
void latent_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& ids, Tensor& weights,
                   float route_scale, WorkspaceArena& workspace, cudaStream_t stream);

/// One layer's routed experts: expert e's record is at records + e * record_stride (16-byte aligned),
/// its FP32 weight_scale_2 multipliers (gate, up, down) at multipliers + 3 e.
struct LatentExpertBank {
    const std::uint8_t* records  = nullptr;
    std::uint64_t record_stride  = 0;
    const float* multipliers     = nullptr;
    std::int32_t experts         = 0;
    std::int32_t hidden          = 1536; // H: the latent width (registered: 1536)
    std::int32_t intermediate    = 1536; // I (registered: 1536)
};

[[nodiscard]] std::size_t latent_experts_workspace_bytes(std::int32_t experts, std::int32_t top_k,
                                                         std::int32_t columns);

/// r = sum_j weights[j, t] * expert ids[j, t] (z_t). z BF16 [H, T]; ids I32 [k, T], each in [0, E) and
/// distinct within a column; weights FP32 [k, T]; out BF16 [H, T]. 0 < limit <= 128; z finite.
///
/// Arithmetic (every route): weights exact, z as stored (BF16), FP32 tensor-core sums over K in stored
/// order, h rounded once to FP16 (|h| <= limit^2), each expert's output once to BF16, the weighted sum
/// in FP32 in slot order and once to BF16. A column's output bits depend on neither the call's width
/// nor its other columns, so decode, verification and prefill give the same bits. The oracle is the
/// formula in FP64 over the decoded weights without those roundings.
///
/// KNOWN DEVIATION: the reference keeps h in its working precision. The FP16 rounding of h adds a relative L2 error
/// of about 1.4e-4 to an expert's output, against 1.7e-3 from that output's BF16 rounding, and small elements exceed
/// the FP32 fixture tolerance 6 to 11 times (tests/ops/test_latent_moe_fixture.cpp prints the figures). On the
/// oracle's own layer inputs it made no visible difference to the layer's result. Carrying h in two FP16 parts
/// cost under 2% in decode and 23-35% in prefill.
void latent_experts(const Tensor& z, const Tensor& ids, const Tensor& weights, const LatentExpertBank& bank,
                    float limit, void* workspace, std::size_t workspace_bytes, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
