#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

// Exact lossless linear projection for QType::MXFP4_E2M1_G32_E8M0 (QuantLayout::G32ScaleRows16).
// x: BF16 [K, M]; weight: MXFP4_E2M1_G32_E8M0 [N, K]; out: BF16 or FP32 [N, M].
// Accumulates exact fixed-point products in shared memory (0 stack / 0 local bytes) and rounds once.
void lossless_mxfp4_linear(const Tensor& x, const Weight& weight, const Tensor& out, cudaStream_t stream);

// Zero-stack expert-tiled GPU-dispatched exact lossless MXFP4 MoE routed pass (w1 -> clamped_relu2 -> w2).
// Groups all K_top * T slots by expert on GPU (M_TILE=16) so each expert's weights are loaded once per tile.
// routed_in: BF16 [latent, T], r_idx: I32 [top_k, T], expert_table: I64 [E * 4]
// part_out: BF16 [latent, top_k * T], h1_scratch: BF16 [inter, top_k * T]
// tile_scratch: U8 [>= lossless_mxfp4_moe_tile_scratch_bytes(experts, top_k * T)]
[[nodiscard]] std::size_t lossless_mxfp4_moe_tile_scratch_bytes(std::int32_t experts, std::int32_t total_slots,
                                                                std::int32_t max_n = 4096);
void lossless_mxfp4_moe_routed(const Tensor& routed_in, const Tensor& r_idx, const Tensor& expert_table,
                               const Tensor& h1_scratch, const Tensor& tile_scratch, const Tensor& part_out,
                               std::int32_t experts, float clamp_scale, cudaStream_t stream,
                               const Tensor* relu2_lut = nullptr);

// Replicate emb [H, T] (BF16) into S residual streams [H, S, T] (BF16).
void lossless_wide_residual_expand(const Tensor& emb, const Tensor& streams, cudaStream_t stream);

// Wide residual read + plain RMSNorm (weight[i], no +1 offset):
//   fac[s] = cr_sigmoid_bf16(read_logits[s])
//   x[i, t] = bf16(exact_sum_s(fac[s] * streams[i, s, t]))
//   normed[i, t] = bf16(fp32(fp32(x[i, t] * cr_rsqrt(mean(x^2) + eps)) * weight[i]))
// If x_out.data != nullptr, also writes pre-norm x [H, T] (BF16).
void lossless_wide_residual_read_rmsnorm(const Tensor& streams, const Tensor& read_logits,
                                         const Tensor& norm_weight, const Tensor& normed_out,
                                         const Tensor& x_out, float eps, cudaStream_t stream);

// Wide residual write:
//   w_fac[s] = bf16(2 * cr_sigmoid(write_logits[s]))
//   r_fac[s] = bf16(1 - max_forget * cr_sigmoid(-retention_logits[s]))
//   streams[i, s, t] = bf16(exact(update[i, t] * w_fac[s] + bf16(streams[i, s, t] * r_fac[s])))
void lossless_wide_residual_write(const Tensor& streams, const Tensor& update,
                                  const Tensor& write_logits, const Tensor& retention_logits,
                                  float max_forget, cudaStream_t stream);

// Plain RMSNorm (weight[i], no +1 offset) on BF16 [H, T] -> BF16 [H, T].
void lossless_plain_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& out, float eps,
                            cudaStream_t stream);

// LayerNorm on BF16 [D, T] -> BF16 [D, T] with BF16 weight [D] and optional BF16 bias [D].
void lossless_layernorm(const Tensor& x, const Tensor& weight, const Tensor* bias, const Tensor& out,
                        float eps, cudaStream_t stream);

// Precompute 64 KiB exact BF16 -> BF16 lookup table for lossless_clamped_relu2 (32768 positive BF16 entries).
void lossless_clamped_relu2_init_lut(Tensor& lut, float clamp_scale, cudaStream_t stream);

// Clamped ReLU^2 on BF16 [N] -> BF16 [N]:
//   r = max(clamp_scale * cr_tanh(x / clamp_scale), 0); out = bf16(r * r).
// When lut != nullptr and noise is inactive, uses the exact 64 KiB BF16 lookup table.
void lossless_clamped_relu2(const Tensor& x, const Tensor& out, float clamp_scale, cudaStream_t stream,
                            const Tensor* lut = nullptr);

// Exact GDP Householder-3 linear attention scan:
//   qc: BF16 [kd, heads, T]
//   kc: BF16 [kd, heads * householder, T]
//   vc: BF16 [vd, heads * householder, T]
//   a_in: BF16 [heads, T], dt_bias: BF16 [heads], a_log: FP32 [heads]
//   b_in: BF16 [heads * householder, T]
//   ssm_state: optional FP32 [kd, vd, heads] (if nullptr, starts from 0 and does not write back)
//   compact_out: BF16 [vd, heads, T]
void lossless_gdp_scan(const Tensor& qc, const Tensor& kc, const Tensor& vc,
                       const Tensor& a_in, const Tensor& dt_bias, const Tensor& a_log,
                       const Tensor& b_in, const Tensor* ssm_state, const Tensor& compact_out,
                       std::int32_t householder, bool has_decay_lower_bound,
                       float decay_lower_bound, cudaStream_t stream);

// Pre-SiLU grouped gated RMSNorm (NemoChonk GDP output norm):
//   y_i = fp32(x[i]) * cr_silu(fp32(gate[i]))
//   out[i] = bf16(fp32(fp32(y_i * cr_rsqrt(mean_group(y^2) + eps)) * weight[i]))
void lossless_gated_rmsnorm_groups(const Tensor& x, const Tensor& gate, const Tensor& weight,
                                   const Tensor& out, std::int32_t groups, float eps,
                                   cudaStream_t stream);

// Exact DSA indexer scores:
//   iq: BF16 [id, ih, T], ik: BF16 [id, n_keys], iw: BF16 [ih, T]
//   scores: FP32 [n_keys, T]
void lossless_dsa_indexer_scores(const Tensor& iq, const Tensor& ik, const Tensor& iw,
                                 const Tensor& scores, std::int32_t start_pos,
                                 cudaStream_t stream);

// Exact DSA MQA attention (Hq = q.ne[1], Hkv = 1, D = q.ne[0], scale = 1 / sqrt(D)):
//   q: BF16 [D, Hq, T], k: BF16 [D, n_keys], v: BF16 [D, n_keys]
//   idx: optional I32 [top_k, T] (when nullptr, attends causally over [0, start_pos + t])
//   out: BF16 [D, Hq, T]
void lossless_dsa_sparse_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor* idx, const Tensor& out, std::int32_t start_pos,
                                   cudaStream_t stream);

// Exact FP8 E4M3FN 128-element-group round-trip (quantize + dequantize to BF16) for --reference.
// x: BF16 [D, N], out: BF16 [D, N], D % 128 == 0.
void lossless_dsa_fp8_roundtrip(const Tensor& x, const Tensor& out, cudaStream_t stream);

// Exact sigmoid router on FP32 logits [E, T] + FP32 biases [E]:
//   idx: I32 [top_k, T], wt: FP32 [top_k, T]
void lossless_sigmoid_router(const Tensor& logits, const Tensor& bias, const Tensor& idx,
                             const Tensor& wt, std::int32_t top_k, float routed_scale,
                             cudaStream_t stream);

// Exact weighted MoE combine:
//   part: BF16 [H, top_k * T] (column t * top_k + j is slot j of token t, gathered via slot_order)
//   wt: FP32 [top_k, T]
//   out: BF16 [H, T]
void lossless_moe_combine_weighted(const Tensor& part, const Tensor& wt, const Tensor& out,
                                   std::int32_t top_k, cudaStream_t stream);

} // namespace infernix::ops
