#pragma once

// infernix::ops - Native V=64 Gated DeltaProduct (GDP) preparation, scan, and multi-layer
// speculative kept-prefix replay (NemoChonk).

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

struct GdpScanConfig {
    std::int32_t heads        = 24;
    std::int32_t key_dim      = 128;
    std::int32_t value_dim    = 64;
    std::int32_t householder  = 3;
    float decay_lower_bound   = 0.0F;
    bool has_decay_lower_bound = false;
    float q_scale             = 0.08838834764831845F; // 1 / sqrt(128)
};

// Prepare L2-normalized q/k (FP32) and decay = exp(g), beta = sigmoid(b) (FP32) in a single launch.
// Inputs: qc BF16 [K, heads, T], kc BF16 [K, heads*H, T], a BF16 [heads, T],
//         beta_logits BF16 [heads*H, T], a_log BF16 [heads], dt_bias BF16 [heads].
// Outputs: q_norm FP32 [K, heads, T], k_norm FP32 [K, heads*H, T],
//          decay FP32 [heads, T], beta FP32 [heads*H, T].
void gdp_prepare_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm, Tensor& decay,
                        Tensor& beta, cudaStream_t stream = nullptr);

// Run native V=64 Gated DeltaProduct recurrence over T tokens.
// `ssm_in` and `ssm_out` are FP32 [K=128, V=64, heads] (may alias for in-place update).
// `v` is BF16 [V=64, heads*H, T]. `out` is BF16 [V=64, heads, T] (may be null to update state only).
// When `workspace` is non-null and `T >= 128` (or `INFERNIX_GDP_WY48=1`), uses 2-stage WY-48
// Tensor Core chunked prefill on GB10.
void gdp_scan_native(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                     const Tensor& v, const Tensor& decay, const Tensor& beta,
                     const Tensor& ssm_in, Tensor& ssm_out, Tensor* out,
                     cudaStream_t stream = nullptr, WorkspaceArena* workspace = nullptr);

// Fused BF16-input WY-48 Tensor Core prefill: reads post-conv BF16 qc/kc/v and raw BF16
// a/beta_logits/a_log/dt_bias directly (skipping FP32 q_norm/k_norm materialization in DRAM).
// Falls back to prepare + scan if WY-48 is disabled or unsupported for the given config/length.
void gdp_prefill_fused_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                              const Tensor& v, const Tensor& a, const Tensor& beta_logits,
                              const Tensor& a_log, const Tensor& dt_bias, const Tensor& ssm_in,
                              Tensor& ssm_out, Tensor& out, WorkspaceArena& workspace,
                              cudaStream_t stream = nullptr);

// Fused Conv1D + SiLU + WY-48 Tensor Core prefill: reads raw pre-conv q/k/v and 4-tap conv
// weights/states directly inside WY-48 prep (eliminating qc/kc/vc DRAM materialization) and
// updates q_state/k_state/v_state in place with the final 3 tokens.
void gdp_prefill_fused_conv_native(const GdpScanConfig& cfg, const Tensor& q_raw,
                                   const Tensor& k_raw, const Tensor& v_raw,
                                   const Tensor& q_conv_w, const Tensor& k_conv_w,
                                   const Tensor& v_conv_w, Tensor& q_state, Tensor& k_state,
                                   Tensor& v_state, const Tensor& a, const Tensor& beta_logits,
                                   const Tensor& a_log, const Tensor& dt_bias, const Tensor& ssm_in,
                                   Tensor& ssm_out, Tensor& out, WorkspaceArena& workspace,
                                   cudaStream_t stream = nullptr);

// Fused batched multi-lane 4-tap depthwise conv1d + SiLU + GDP prepare (L2-norm q/k, decay, beta,
// and v conv output) in a single launch per GDP layer. Eliminates intermediate qc/kc DRAM traffic
// and replaces 4 launches with 1. When `tree_rows != nullptr` (`tokens_per_lane <= 16`), chases
// each node's parent chain through `SpeculativeTreeRow::parent` (exact tree-structured causal conv1d).
void gdp_conv_prepare_batched_lanes(const GdpScanConfig& cfg, std::int32_t lanes,
                                    std::int32_t tokens_per_lane, const Tensor& q_raw,
                                    const Tensor& k_raw, const Tensor& v_raw,
                                    const Tensor& q_conv_w, const Tensor& k_conv_w,
                                    const Tensor& v_conv_w, const std::uint64_t* qc_ptrs,
                                    const std::uint64_t* kc_ptrs, const std::uint64_t* vc_ptrs,
                                    const std::uint64_t* qrec_ptrs, const std::uint64_t* krec_ptrs,
                                    const std::uint64_t* vrec_ptrs, const Tensor& a,
                                    const Tensor& beta_logits, const Tensor& a_log,
                                    const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm,
                                    Tensor& vc, Tensor& decay, Tensor& beta,
                                    cudaStream_t stream = nullptr,
                                    const Tensor* tree_rows = nullptr,
                                    const std::uint64_t* vout_rec_ptrs = nullptr,
                                    const std::uint64_t* knorm_rec_ptrs = nullptr,
                                    const std::uint64_t* decay_rec_ptrs = nullptr,
                                    const std::uint64_t* beta_rec_ptrs = nullptr);

// Batched multi-lane GDP recurrence over `lanes` independent sequences, each of `tokens_per_lane`
// contiguous tokens packed along the token axis (`T_total = lanes * tokens_per_lane`).
// `ssm_in_ptrs` and `ssm_out_ptrs` are device U64[lanes] arrays of FP32 [K=128, V=64, heads]
// pointers (when `ssm_out_ptrs == nullptr`, live states are NOT overwritten — used during verify).
// When `tree_rows != nullptr` (`tokens_per_lane <= 16`), checkpoints per-node states in SMEM and
// restores each branch node's parent state via `SpeculativeTreeRow::parent`.
void gdp_scan_batched_lanes(const GdpScanConfig& cfg, std::int32_t lanes,
                            std::int32_t tokens_per_lane, const Tensor& q_norm,
                            const Tensor& k_norm, const Tensor& v, const Tensor& decay,
                            const Tensor& beta, const std::uint64_t* ssm_in_ptrs,
                            const std::uint64_t* ssm_out_ptrs, Tensor& out,
                            cudaStream_t stream = nullptr, DType ssm_dtype = DType::FP32,
                            const Tensor* tree_rows = nullptr);

// Batched multi-lane 4-tap depthwise causal conv1d + SiLU across `lanes` sequences (`T_total =
// lanes * tokens_per_lane`). When `rec_ptrs != nullptr`, copies pre-conv inputs to `rec_ptrs[b]`
// and leaves `state_ptrs[b]` untouched; otherwise updates `state_ptrs[b]` in-place.
void gdp_conv1d_silu_batched_lanes(std::int32_t lanes, std::int32_t tokens_per_lane,
                                   const Tensor& x, const Tensor& weight,
                                   const std::uint64_t* state_ptrs,
                                   const std::uint64_t* rec_ptrs, Tensor& out,
                                   cudaStream_t stream = nullptr);

// Replay the kept prefix (`kept` tokens out of a `window_stride`-token record) across `layers`
// independent GDP layers in ONE kernel launch, updating each layer's live FP32 [K=128, V=64, heads]
// state in place via `ssm_ptrs` (device U64[layers]).
void gdp_commit_multilayer(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                           std::int32_t window_stride, const void* k_norm_rec, const void* v_rec,
                           const void* decay_rec, const void* beta_rec,
                           const std::uint64_t* ssm_ptrs, cudaStream_t stream = nullptr,
                           DType ssm_dtype = DType::FP32);

// Commit the 3-tap causal conv states across `layers` GDP layers from the recorded pre-conv
// window inputs (`in_rec` BF16 [width, window_stride, layers]) in one launch.
void gdp_conv_commit_multilayer(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                std::int32_t kept, std::int32_t window_stride,
                                const void* in_rec, const std::uint64_t* state_ptrs,
                                cudaStream_t stream = nullptr);

// Tree-path form of gdp_commit_multilayer: replays `path[0 .. kept-1]` (device I32 [>= kept])
// across `layers` independent GDP layers in one launch.
void gdp_commit_multilayer_path(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                                std::int32_t window_stride, const std::int32_t* path,
                                const void* k_norm_rec, const void* v_rec, const void* decay_rec,
                                const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                cudaStream_t stream = nullptr, DType ssm_dtype = DType::FP32);

// Tree-path form of gdp_conv_commit_multilayer: shifts 3-tap conv states along `path[0 .. kept-1]`
// (device I32 [>= kept]) across `layers` GDP layers in one launch.
void gdp_conv_commit_multilayer_path(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                     std::int32_t kept, std::int32_t window_stride,
                                     const std::int32_t* path, const void* in_rec,
                                     const std::uint64_t* state_ptrs,
                                     cudaStream_t stream = nullptr);

struct GdpConvCommitBatchDesc {
    static constexpr std::int32_t kMaxLanes = 8;
    const void* in_rec[kMaxLanes]{};
    const std::uint64_t* state_ptrs[kMaxLanes]{};
    std::int32_t kept[kMaxLanes]{};
};

struct GdpSsmCommitBatchDesc {
    static constexpr std::int32_t kMaxLanes = 8;
    const void* k_norm_rec[kMaxLanes]{};
    const void* v_rec[kMaxLanes]{};
    const void* decay_rec[kMaxLanes]{};
    const void* beta_rec[kMaxLanes]{};
    const std::uint64_t* ssm_ptrs[kMaxLanes]{};
    std::int32_t kept[kMaxLanes]{};
};

// Batched multi-lane form of gdp_commit_multilayer: replays all `lanes` (1..8) across `layers`
// GDP layers in ONE kernel launch (`gridDim.z = lanes`).
void gdp_commit_multilayer_batch(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t lanes,
                                 std::int32_t window_stride, const GdpSsmCommitBatchDesc& desc,
                                 cudaStream_t stream = nullptr, DType ssm_dtype = DType::FP32);

// Batched multi-lane form of gdp_conv_commit_multilayer: shifts 3-tap conv states across all
// `lanes` (1..8) and `layers` GDP layers in ONE kernel launch (`gridDim.z = lanes`).
void gdp_conv_commit_multilayer_batch(std::int32_t layers, std::int32_t lanes, std::int32_t width,
                                      std::int32_t taps, std::int32_t window_stride,
                                      const GdpConvCommitBatchDesc& desc,
                                      cudaStream_t stream = nullptr);

} // namespace infernix::ops
