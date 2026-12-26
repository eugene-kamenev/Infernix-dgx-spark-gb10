#include "infernix/ops/gdp_scan.h"

#include "ops/launcher/gdp_scan.h"

#include <stdexcept>

namespace infernix::ops {

void gdp_prepare_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_norm, Tensor& k_norm, Tensor& decay,
                        Tensor& beta, cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.householder < 1 || cfg.householder > 4) {
        throw std::invalid_argument("gdp_prepare_native: invalid config");
    }
    detail::gdp_prepare_native_launch(cfg, qc, kc, a, beta_logits, a_log, dt_bias, q_norm, k_norm,
                                      decay, beta, stream);
}

void gdp_scan_native(const GdpScanConfig& cfg, const Tensor& q_norm, const Tensor& k_norm,
                     const Tensor& v, const Tensor& decay, const Tensor& beta,
                     const Tensor& ssm_in, Tensor& ssm_out, Tensor* out, cudaStream_t stream,
                     WorkspaceArena* workspace) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4) {
        throw std::invalid_argument("gdp_scan_native: invalid config");
    }
    if (ssm_in.dtype != ssm_out.dtype ||
        (ssm_in.dtype != DType::FP32 && ssm_in.dtype != DType::FP16 && ssm_in.dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_scan_native: ssm_in/ssm_out must have matching FP32/FP16/BF16 dtype");
    }
    detail::gdp_scan_native_launch(cfg, q_norm, k_norm, v, decay, beta, ssm_in, ssm_out, out,
                                   stream, workspace);
}

void gdp_prefill_fused_native(const GdpScanConfig& cfg, const Tensor& qc, const Tensor& kc,
                              const Tensor& v, const Tensor& a, const Tensor& beta_logits,
                              const Tensor& a_log, const Tensor& dt_bias, const Tensor& ssm_in,
                              Tensor& ssm_out, Tensor& out, WorkspaceArena& workspace,
                              cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4) {
        throw std::invalid_argument("gdp_prefill_fused_native: invalid config");
    }
    if (ssm_in.dtype != ssm_out.dtype ||
        (ssm_in.dtype != DType::FP32 && ssm_in.dtype != DType::FP16 && ssm_in.dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_prefill_fused_native: ssm_in/ssm_out must have matching FP32/FP16/BF16 dtype");
    }
    detail::gdp_prefill_fused_native_launch(cfg, qc, kc, v, a, beta_logits, a_log, dt_bias, ssm_in,
                                            ssm_out, out, workspace, stream);
}

void gdp_prefill_fused_conv_native(const GdpScanConfig& cfg, const Tensor& q_raw,
                                   const Tensor& k_raw, const Tensor& v_raw,
                                   const Tensor& q_conv_w, const Tensor& k_conv_w,
                                   const Tensor& v_conv_w, Tensor& q_state, Tensor& k_state,
                                   Tensor& v_state, const Tensor& a, const Tensor& beta_logits,
                                   const Tensor& a_log, const Tensor& dt_bias, const Tensor& ssm_in,
                                   Tensor& ssm_out, Tensor& out, WorkspaceArena& workspace,
                                   cudaStream_t stream) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4) {
        throw std::invalid_argument("gdp_prefill_fused_conv_native: invalid config");
    }
    if (ssm_in.dtype != ssm_out.dtype ||
        (ssm_in.dtype != DType::FP32 && ssm_in.dtype != DType::FP16 && ssm_in.dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_prefill_fused_conv_native: invalid ssm dtype");
    }
    detail::gdp_prefill_fused_conv_native_launch(cfg, q_raw, k_raw, v_raw, q_conv_w, k_conv_w,
                                                 v_conv_w, q_state, k_state, v_state, a,
                                                 beta_logits, a_log, dt_bias, ssm_in, ssm_out, out,
                                                 workspace, stream);
}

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
                                    Tensor& vc, Tensor& decay, Tensor& beta, cudaStream_t stream,
                                    const Tensor* tree_rows,
                                    const std::uint64_t* vout_rec_ptrs,
                                    const std::uint64_t* knorm_rec_ptrs,
                                    const std::uint64_t* decay_rec_ptrs,
                                    const std::uint64_t* beta_rec_ptrs) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4 || lanes <= 0 || tokens_per_lane <= 0) {
        throw std::invalid_argument("gdp_conv_prepare_batched_lanes: invalid arguments");
    }
    if (tree_rows != nullptr && tree_rows->data != nullptr) {
        validate_speculative_tree_rows(*tree_rows, lanes, "gdp_conv_prepare_batched_lanes");
        if (tokens_per_lane > 16) {
            throw std::invalid_argument("gdp_conv_prepare_batched_lanes: tree tokens > 16");
        }
    }
    detail::gdp_conv_prepare_batched_lanes_launch(cfg, lanes, tokens_per_lane, q_raw, k_raw, v_raw,
                                                  q_conv_w, k_conv_w, v_conv_w, qc_ptrs, kc_ptrs,
                                                  vc_ptrs, qrec_ptrs, krec_ptrs, vrec_ptrs, a,
                                                  beta_logits, a_log, dt_bias, q_norm, k_norm, vc,
                                                  decay, beta, stream, tree_rows, vout_rec_ptrs,
                                                  knorm_rec_ptrs, decay_rec_ptrs, beta_rec_ptrs);
}

void gdp_scan_batched_lanes(const GdpScanConfig& cfg, std::int32_t lanes,
                            std::int32_t tokens_per_lane, const Tensor& q_norm,
                            const Tensor& k_norm, const Tensor& v, const Tensor& decay,
                            const Tensor& beta, const std::uint64_t* ssm_in_ptrs,
                            const std::uint64_t* ssm_out_ptrs, Tensor& out, cudaStream_t stream,
                            DType ssm_dtype, const Tensor* tree_rows) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4 || lanes <= 0 || tokens_per_lane <= 0 ||
        (ssm_dtype != DType::FP32 && ssm_dtype != DType::FP16 && ssm_dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_scan_batched_lanes: invalid arguments");
    }
    if (tree_rows != nullptr && tree_rows->data != nullptr) {
        validate_speculative_tree_rows(*tree_rows, lanes, "gdp_scan_batched_lanes");
        if (tokens_per_lane > 16 || ssm_out_ptrs != nullptr) {
            throw std::invalid_argument(
                "gdp_scan_batched_lanes: tree scan requires tokens_per_lane <= 16 and ssm_out_ptrs == nullptr");
        }
    }
    detail::gdp_scan_batched_lanes_launch(cfg, lanes, tokens_per_lane, q_norm, k_norm, v, decay,
                                          beta, ssm_in_ptrs, ssm_out_ptrs, out, stream, ssm_dtype,
                                          tree_rows);
}

void gdp_conv1d_silu_batched_lanes(std::int32_t lanes, std::int32_t tokens_per_lane,
                                   const Tensor& x, const Tensor& weight,
                                   const std::uint64_t* state_ptrs,
                                   const std::uint64_t* rec_ptrs, Tensor& out,
                                   cudaStream_t stream) {
    if (lanes <= 0 || tokens_per_lane <= 0 || x.ne[0] <= 0 || x.ne[1] != lanes * tokens_per_lane) {
        throw std::invalid_argument("gdp_conv1d_silu_batched_lanes: invalid arguments");
    }
    detail::gdp_conv1d_silu_batched_lanes_launch(lanes, tokens_per_lane, x, weight, state_ptrs,
                                                 rec_ptrs, out, stream);
}

void gdp_commit_multilayer(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                           std::int32_t window_stride, const void* k_norm_rec, const void* v_rec,
                           const void* decay_rec, const void* beta_rec,
                           const std::uint64_t* ssm_ptrs, cudaStream_t stream, DType ssm_dtype) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4 ||
        (ssm_dtype != DType::FP32 && ssm_dtype != DType::FP16 && ssm_dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_commit_multilayer: invalid config");
    }
    detail::gdp_commit_multilayer_launch(cfg, layers, kept, window_stride, k_norm_rec, v_rec,
                                         decay_rec, beta_rec, ssm_ptrs, stream, ssm_dtype);
}

void gdp_conv_commit_multilayer(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                std::int32_t kept, std::int32_t window_stride,
                                const void* in_rec, const std::uint64_t* state_ptrs,
                                cudaStream_t stream) {
    detail::gdp_conv_commit_multilayer_launch(layers, width, taps, kept, window_stride, in_rec,
                                              state_ptrs, stream);
}

void gdp_commit_multilayer_path(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t kept,
                                std::int32_t window_stride, const std::int32_t* path,
                                const void* k_norm_rec, const void* v_rec, const void* decay_rec,
                                const void* beta_rec, const std::uint64_t* ssm_ptrs,
                                cudaStream_t stream, DType ssm_dtype) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4 || path == nullptr ||
        (ssm_dtype != DType::FP32 && ssm_dtype != DType::FP16 && ssm_dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_commit_multilayer_path: invalid config");
    }
    detail::gdp_commit_multilayer_path_launch(cfg, layers, kept, window_stride, path, k_norm_rec,
                                              v_rec, decay_rec, beta_rec, ssm_ptrs, stream,
                                              ssm_dtype);
}

void gdp_conv_commit_multilayer_path(std::int32_t layers, std::int32_t width, std::int32_t taps,
                                     std::int32_t kept, std::int32_t window_stride,
                                     const std::int32_t* path, const void* in_rec,
                                     const std::uint64_t* state_ptrs, cudaStream_t stream) {
    if (path == nullptr) {
        throw std::invalid_argument("gdp_conv_commit_multilayer_path: path must be non-null");
    }
    detail::gdp_conv_commit_multilayer_path_launch(layers, width, taps, kept, window_stride, path,
                                                   in_rec, state_ptrs, stream);
}

void gdp_commit_multilayer_batch(const GdpScanConfig& cfg, std::int32_t layers, std::int32_t lanes,
                                 std::int32_t window_stride, const GdpSsmCommitBatchDesc& desc,
                                 cudaStream_t stream, DType ssm_dtype) {
    if (cfg.key_dim != 128 || cfg.heads <= 0 || cfg.value_dim <= 0 || cfg.householder < 1 ||
        cfg.householder > 4 || lanes < 0 || lanes > GdpSsmCommitBatchDesc::kMaxLanes ||
        (ssm_dtype != DType::FP32 && ssm_dtype != DType::FP16 && ssm_dtype != DType::BF16)) {
        throw std::invalid_argument("gdp_commit_multilayer_batch: invalid config");
    }
    detail::gdp_commit_multilayer_batch_launch(cfg, layers, lanes, window_stride, desc, stream,
                                               ssm_dtype);
}

void gdp_conv_commit_multilayer_batch(std::int32_t layers, std::int32_t lanes, std::int32_t width,
                                      std::int32_t taps, std::int32_t window_stride,
                                      const GdpConvCommitBatchDesc& desc, cudaStream_t stream) {
    if (layers < 0 || lanes < 0 || lanes > GdpConvCommitBatchDesc::kMaxLanes || width <= 0 ||
        taps <= 1) {
        throw std::invalid_argument("gdp_conv_commit_multilayer_batch: invalid arguments");
    }
    detail::gdp_conv_commit_multilayer_batch_launch(layers, lanes, width, taps, window_stride, desc,
                                                    stream);
}

} // namespace infernix::ops
