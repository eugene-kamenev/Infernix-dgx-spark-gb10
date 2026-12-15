#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Hyper-connection residual streams (docs/maintainer/qwen3_8-flash-next-design.md §2, §8.3).
 *
 * A residual R holds S streams of H features per column, stream-major: R[s*H + d, t] is feature
 * d of stream s. The mixer of one block computes
 *
 *   Rn      = per-stream RMSNorm of R with unit-offset weight w [S*H]
 *   z       = [W_down; W_inject] Rn
 *   m       = SiLU(z[0:rank] / S)
 *   inject  = 2 * sigmoid(z[rank:rank+S] / S)
 *   u       = W_up m
 *   x[d]    = (1/S) * sum_s sigmoid(u[s*H+d]) * Rn[s*H+d]  -> hyper_connection_mix (all of the above)
 *
 * and after the block computes y from x:
 *
 *   R[s*H+d] += inject[s] * y[d]                            -> hyper_connection_inject
 *
 * Every Op evaluates in FP32 from the represented BF16 inputs and rounds each output once. Its
 * oracle is the formula in FP64; storage rounding belongs to the Op's numerical criterion.
 */

/// The mixer of one block: x = BF16 [H, T] from the residual R (contiguous BF16 [S*H, T]), the norm
/// weight (BF16 [S*H], or FP32 [S*H] where the checkpoint trained it in FP32: NVIDIA FP4-Local; 1 + w
/// is formed in FP32 either way), W_down [rank (+ S), S*H] and W_up [S*H, rank]; when inject is not null,
/// down carries the S injection rows and inject receives FP32 [S, T]. eps > 0.
///
/// Routes (private, chosen from the weights and T only): Q8_G32_FP16 RowSplit weights of the
/// registered geometry (S = 4, H = 2560, rank a multiple of 8 up to 512) at T <= 16 run two fused
/// kernels with every intermediate (Rn, z, m, u) in FP32, so a column's result does not depend on
/// T within 1..16. Other weights and wider calls run the norm, linear (with `policy`), gates,
/// linear and collapse steps with BF16 intermediates; with a Q8_G32_FP16 RowSplit W_up and 4 streams,
/// calls of more than 96 columns
/// compute the up linear and the collapse in one kernel that keeps u on chip, with the same bits as the
/// separate steps. `workspace` is caller-owned transient
/// storage of hyper_connection_mix_workspace_capacity_bytes; it must not overlap any operand.
void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream,
                          LinearRoutes routes = LinearRoutes::Exact);

/// hyper_connection_inject(y, pending_inject, residual) then hyper_connection_mix(residual, ...), with
/// the same bits in x, inject and the residual (updated in place). Where the fused route serves the
/// mix (T <= 16), the inject folds into its reads of the residual, which its second kernel writes
/// back, so no separate inject runs; elsewhere the two Ops run in turn. `inject` (the mix's output)
/// must not be `pending_inject`. Workspace: hyper_connection_mix_workspace_capacity_bytes.
void hyper_connection_inject_mix(const Tensor& y, const Tensor& pending_inject, Tensor& residual,
                                 const Tensor& norm_weight, const Weight& down, const Weight& up,
                                 LinearPolicy policy, std::int32_t streams, std::int32_t rank, float eps,
                                 Tensor& x, Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream,
                                 LinearRoutes routes = LinearRoutes::Exact,
                                 Tensor* residual_fp8_scale = nullptr);
/// hyper_connection_mix where the injection rows are their own projection: down [rank, S*H] and inject_rows
/// [S, S*H] in different formats or parents (a GGUF import whose down is Q8_0 and whose inject rows are plain
/// values, stored as the GGUF holds them). It runs the composed route: z's two parts by their own linears (each
/// with its policy), the gates over both, then W_up and the collapse as hyper_connection_mix does. `inject`: FP32
/// [S, T]. `workspace`: hyper_connection_mix_split_workspace_capacity_bytes.
void hyper_connection_mix_split(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                const Weight& inject_rows, const Weight& up, LinearPolicy policy,
                                LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, float eps,
                                Tensor& x, Tensor& inject, WorkspaceArena& workspace, cudaStream_t stream);

/// The workspace hyper_connection_mix needs for every T in [1, max_tokens].
[[nodiscard]] std::size_t hyper_connection_mix_workspace_capacity_bytes(
    const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
    std::int32_t rank, std::int32_t max_tokens);

/// Per-stream RMSNorm of residual (contiguous BF16 [S*H, T]) with unit-offset weight (BF16 or FP32
/// [S*H]) into out (contiguous BF16 [S*H, T]). eps > 0.
void hyper_connection_norm(const Tensor& residual, const Tensor& weight, std::int32_t streams,
                           float eps, Tensor& out, cudaStream_t stream);

/// Whether hyper_connection_mix / hyper_connection_inject_mix use the fused decode route
/// (direct from residual without an external normalized [S*H, T] intermediate) at `columns`.
[[nodiscard]] bool hyper_connection_mix_is_fused(const Weight& down, const Weight& up,
                                                 std::int32_t hidden, std::int32_t streams,
                                                 std::int32_t rank, std::int32_t columns);

/// Second half of hyper_connection_mix starting from an already-computed per-stream RMSNorm
/// `normalized` (contiguous BF16 [S*H, T]). Workspace: hyper_connection_mix_workspace_capacity_bytes.
void hyper_connection_mix_normalized(const Tensor& normalized, const Weight& down, const Weight& up,
                                     LinearPolicy policy, std::int32_t streams, std::int32_t rank,
                                     Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                                     cudaStream_t stream,
                                     LinearRoutes routes = LinearRoutes::Exact);

/// Whether the prefill inv_rms-only route (no materialized [S*H, T] normalized buffer) serves this call.
[[nodiscard]] bool hyper_connection_mix_inv_rms_supported(const Weight& down, const Weight& up,
                                                          const Tensor& norm_weight,
                                                          std::int32_t hidden, std::int32_t streams,
                                                          std::int32_t rank, std::int32_t columns);

/// Second half of hyper_connection_mix starting from residual (BF16 [S*H, T]) and precomputed
/// per-stream inverse RMS `inv_rms` (FP32 [S, T]), normalizing on the fly in down+gates and up+collapse.
void hyper_connection_mix_with_inv_rms(const Tensor& residual, const Tensor& norm_weight,
                                       const Tensor& inv_rms, const Weight& down, const Weight& up,
                                       std::int32_t streams, std::int32_t rank, Tensor& x,
                                       Tensor* inject, WorkspaceArena& workspace,
                                       cudaStream_t stream);
/// The workspace hyper_connection_mix_split needs for every T in [1, max_tokens], and hyper_connection_mix over
/// down alone (a call without injects).
[[nodiscard]] std::size_t hyper_connection_mix_split_workspace_capacity_bytes(
    const Weight& down, const Weight& inject_rows, const Weight& up, LinearPolicy policy, LinearPolicy inject_policy,
    std::int32_t streams, std::int32_t rank, std::int32_t max_tokens);

/// residual[s*H+d,t] = bf16(residual[s*H+d,t] + inject[s,t] * y[d,t]). y: BF16 [H, T];
/// inject: FP32 [S, T]; residual: BF16 [S*H, T], updated in place.
void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& residual,
                             cudaStream_t stream);

/// residual[s*H+d,t] = x[d,t] for every stream: the first block's input from the embedding.
void hyper_connection_expand(const Tensor& x, std::int32_t streams, Tensor& residual,
                             cudaStream_t stream);

/// out[d,t] = bf16((sum_{s=0}^{S-1} residual[s*H+d,t]) / S), the sum in FP32 in stream order: a
/// residual's plain stream mean (a DFlash2 drafter's target feature, docs/maintainer/dflash.md).
/// residual: contiguous BF16 [S*H, T]; out: BF16 [H, T] with contiguous columns of any even
/// pitch of at least H elements (a row slice of a wider feature matrix).
void hyper_connection_stream_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                                  cudaStream_t stream);

/// Quantize BF16 residual [S*H, T] into FP8 E4M3 U8 h_fp8 [S*H, T] with per-(stream, token) scale
/// h_scale [S, T] and effective inv_rms (h_scale * inv_rms_true) [S, T].
void hyper_connection_quantize_fp8(const Tensor& residual_bf16, Tensor& h_fp8, Tensor& h_scale,
                                   Tensor& eff_inv_rms, std::int32_t streams, float eps,
                                   cudaStream_t stream);

/// Dequantize FP8 E4M3 U8 h_fp8 [S*H, T] with h_scale [S, T] back to BF16 residual [S*H, T].
void hyper_connection_dequantize_fp8(const Tensor& h_fp8, const Tensor& h_scale, Tensor& residual_bf16,
                                     std::int32_t streams, cudaStream_t stream);

struct HcPrepackedFp8Bytes {
    std::size_t down = 0;
    std::size_t up   = 0;
};

/// Returns pre-packed FP8 E4M3 buffer byte sizes for Q8_G32_FP16 RowSplit HC weights, or {0, 0} if unsupported.
[[nodiscard]] HcPrepackedFp8Bytes hyper_connection_prepack_fp8_bytes(const Weight& down, const Weight& up,
                                                                    std::int32_t hidden, std::int32_t streams,
                                                                    std::int32_t rank) noexcept;

/// Pre-packs Q8_G32_FP16 RowSplit HC down and up weights into FP8 E4M3 buffers for hc-i8-residual fast path.
void hyper_connection_prepack_fp8(const Weight& down, const Weight& up, std::int32_t hidden, std::int32_t streams,
                                  std::int32_t rank, std::uint8_t* down_fp8, std::uint8_t* up_fp8,
                                  cudaStream_t stream);

} // namespace infernix::ops
