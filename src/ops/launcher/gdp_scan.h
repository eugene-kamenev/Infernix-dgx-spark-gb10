#pragma once

#include "infernix/ops/gdp_scan.h"

namespace infernix::ops::detail {

void gdp_prepare_native_launch(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                               const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                               const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm,
                               Tensor& decay, Tensor& beta, cudaStream_t stream);

void gdp_scan_native_launch(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                            const Tensor& v, const Tensor& decay, const Tensor& beta,
                            const Tensor& ssm_in, Tensor& ssm_out, Tensor* out,
                            cudaStream_t stream, WorkspaceArena* workspace);

void gdp_prefill_fused_native_launch(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                                     const Tensor& v, const Tensor& a, const Tensor& beta_logits,
                                     const Tensor& a_log, const Tensor& dt_bias,
                                     const Tensor& ssm_in, Tensor& ssm_out, Tensor& out,
                                     WorkspaceArena& workspace, cudaStream_t stream);

void gdp_prefill_fused_conv_native_launch(const GdpScanConfig& cfg, const Tensor& q_raw,
                                          const Tensor& k_raw, const Tensor& v_raw,
                                          const Tensor& q_conv_w, const Tensor& k_conv_w,
                                          const Tensor& v_conv_w, Tensor& q_state, Tensor& k_state,
                                          Tensor& v_state, const Tensor& a,
                                          const Tensor& beta_logits, const Tensor& a_log,
                                          const Tensor& dt_bias, const Tensor& ssm_in,
                                          Tensor& ssm_out, Tensor& out, WorkspaceArena& workspace,
                                          cudaStream_t stream);

void gdp_conv_prepare_batched_lanes_launch(const GdpScanConfig& cfg, std::int32_t lanes,
                                           std::int32_t tokens_per_lane, const Tensor& q_raw,
                                           const Tensor& k_raw, const Tensor& v_raw,
                                           const Tensor& q_conv_w, const Tensor& k_conv_w,
                                           const Tensor& v_conv_w, const std::uint64_t* qc_ptrs,
                                           const std::uint64_t* kc_ptrs,
                                           const std::uint64_t* vc_ptrs,
                                           const std::uint64_t* qrec_ptrs,
                                           const std::uint64_t* krec_ptrs,
                                           const std::uint64_t* vrec_ptrs, const Tensor& a,
                                           const Tensor& beta_logits, const Tensor& a_log,
                                           const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm,
                                           Tensor& vc, Tensor& decay, Tensor& beta,
                                           cudaStream_t stream,
                                           const Tensor* tree_rows = nullptr,
                                           const std::uint64_t* vout_rec_ptrs = nullptr,
                                           const std::uint64_t* knorm_rec_ptrs = nullptr,
                                           const std::uint64_t* decay_rec_ptrs = nullptr,
                                           const std::uint64_t* beta_rec_ptrs = nullptr);

void gdp_scan_batched_lanes_launch(const GdpScanConfig& cfg, std::int32_t lanes,
                                   std::int32_t tokens_per_lane, const Tensor& q_norm,
                                   const Tensor& k_norm, const Tensor& v, const Tensor& decay,
                                   const Tensor& beta, const std::uint64_t* ssm_in_ptrs,
                                   const std::uint64_t* ssm_out_ptrs, Tensor& out,
                                   cudaStream_t stream, DType ssm_dtype = DType::FP32,
                                   const Tensor* tree_rows = nullptr);

void gdp_conv1d_silu_batched_lanes_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                          const Tensor& x, const Tensor& weight,
                                          const std::uint64_t* state_ptrs,
                                          const std::uint64_t* rec_ptrs, Tensor& out,
                                          cudaStream_t stream);

void gdp_commit_multilayer_launch(const GdpScanConfig& cfg, std::int32_t layers,
                                  std::int32_t kept, std::int32_t window_stride,
                                  const void* k_norm_rec, const void* v_rec, const void* decay_rec,
                                  const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                  cudaStream_t stream, DType ssm_dtype = DType::FP32);

void gdp_conv_commit_multilayer_launch(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                       std::int32_t kept, std::int32_t window_stride,
                                       const void* in_rec, const std::uint64_t* state_ptrs,
                                       cudaStream_t stream);

void gdp_commit_multilayer_path_launch(const GdpScanConfig& cfg, std::int32_t layers,
                                       std::int32_t kept, std::int32_t window_stride,
                                       const std::int32_t* path, const void* k_norm_rec,
                                       const void* v_rec, const void* decay_rec,
                                       const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                       cudaStream_t stream, DType ssm_dtype = DType::FP32);

void gdp_conv_commit_multilayer_path_launch(std::int32_t layers, std::int32_t width,
                                            std::int32_t taps, std::int32_t kept,
                                            std::int32_t window_stride, const std::int32_t* path,
                                            const void* in_rec, const std::uint64_t* state_ptrs,
                                            cudaStream_t stream);

void gdp_commit_multilayer_batch_launch(const GdpScanConfig& cfg, std::int32_t layers,
                                        std::int32_t lanes, std::int32_t window_stride,
                                        const GdpSsmCommitBatchDesc& desc, cudaStream_t stream,
                                        DType ssm_dtype = DType::FP32);

void gdp_conv_commit_multilayer_batch_launch(std::int32_t layers, std::int32_t lanes,
                                             std::int32_t width, std::int32_t taps,
                                             std::int32_t window_stride,
                                             const GdpConvCommitBatchDesc& desc,
                                             cudaStream_t stream);

} // namespace infernix::ops::detail
