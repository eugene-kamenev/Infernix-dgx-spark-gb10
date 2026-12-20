#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

/**
 * NemoChonk wide-residual read + RMSNorm (reference `wide_residual.py` `wide_reads`):
 *
 *   factor[s] = bf16( sigmoid( fp32(read_logit[s]) ) )
 *   mix[i,t]  = sum_s factor[s] * fp32(streams[s, i, t])           // FP32 accumulation, s ascending
 *   x[i,t]    = fp32( bf16(mix[i,t]) )
 *   var[t]    = sum_i x[i,t]^2 / H
 *   out[i,t]  = bf16( x[i,t] * rsqrt(var[t] + eps) * fp32(weight[i]) )
 *
 * `streams` is BF16 [H, S, T] (the residual streams, stream s at [s*H, (s+1)*H) of the [S*H, T]
 * feature-major view); `read_logit` BF16 [S]; `weight` BF16 [H]; `out` BF16 [H, T]. All
 * contiguous. S in [1, 8].
 */
void wide_residual_read(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                        float eps, std::int32_t streams_count, Tensor& out,
                        cudaStream_t stream = nullptr);

/**
 * NemoChonk wide-residual write (reference `WideResidualConnection.write` / the fused kernel):
 *
 *   write[s]     = 2 * sigmoid( fp32(write_logit[s]) )
 *   retention[s] = 1 - max_forget * sigmoid( -fp32(retention_logit[s]) )
 *   out[s, i, t] = bf16( fma( fp32(update[i,t]), write[s], fp32(streams[s, i, t]) * retention[s] ) )
 *
 * `streams`/`out` BF16 [H, S, T], `update` BF16 [H, T], `write_logit`/`retention_logit` BF16 [S].
 * The factors are FP32 (the reference's fused CUDA kernel does not round them); the sum uses
 * fma with the partial product rounded to FP32. `out` may alias `streams`.
 */
void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                         const Tensor& retention_logit, float max_forget,
                         std::int32_t streams_count, Tensor& out, cudaStream_t stream = nullptr);

/**
 * Fused wide-residual write followed immediately by read+RMSNorm on the updated streams:
 * eliminates one full [H, S, T] DRAM read per call. `streams_out` may alias `streams`.
 */
void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& write_logit, const Tensor& retention_logit,
                              float max_forget, const Tensor& read_logit, const Tensor& weight,
                              float eps, std::int32_t streams_count, Tensor& streams_out,
                              Tensor& read_out, cudaStream_t stream = nullptr);

/**
 * Broadcasts embedding `emb` [H, T] into `streams_out` [H, S, T] and computes one or two
 * wide-residual read+RMSNorm outputs (`read_out1` [H, T], optional `read_out2` [H, T]) in one
 * pass. `read_logit2`, `weight2`, and `read_out2` must all be null or all non-null.
 */
void wide_residual_expand_read2(const Tensor& emb, const Tensor& read_logit1,
                                const Tensor& weight1, const Tensor* read_logit2,
                                const Tensor* weight2, float eps, std::int32_t streams_count,
                                Tensor& streams_out, Tensor& read_out1, Tensor* read_out2,
                                cudaStream_t stream = nullptr);

/**
 * Fused wide-residual write followed by one or two read+RMSNorms on the updated streams.
 * - `streams_out` may alias `streams` (race-free in-place update) or be `nullptr` on the final
 *   layer to skip writing dead streams back to DRAM.
 * - `read_logit2`, `weight2`, and `read_out2` must all be null or all non-null.
 */
void wide_residual_write_read2(const Tensor& streams, const Tensor& update,
                               const Tensor& write_logit, const Tensor& retention_logit,
                               float max_forget, const Tensor& read_logit1, const Tensor& weight1,
                               const Tensor* read_logit2, const Tensor* weight2, float eps,
                               std::int32_t streams_count, Tensor* streams_out, Tensor& read_out1,
                               Tensor* read_out2, cudaStream_t stream = nullptr);

/**
 * Per-128-group symmetric INT8 compressed wide-residual expand + read2 (`HcI8Residual`, H=3072,
 * S in [1, 8]). `streams_i8_out` is I8 [H, S, T], `scales_out` is FP32 [H/128, S, T].
 * Layer-0 reads `read_out1` / `read_out2` are computed directly from BF16 `emb`.
 */
void wide_residual_expand_read2_i8(const Tensor& emb, const Tensor& read_logit1,
                                   const Tensor& weight1, const Tensor* read_logit2,
                                   const Tensor* weight2, float eps, std::int32_t streams_count,
                                   Tensor& streams_i8_out, Tensor& scales_out, Tensor& read_out1,
                                   Tensor* read_out2, cudaStream_t stream = nullptr);

/**
 * Per-128-group symmetric INT8 compressed wide-residual write + read2 (`HcI8Residual`, H=3072,
 * S in [1, 8]). `streams_i8` / `streams_i8_out` are I8 [H, S, T]; `scales` / `scales_out` are
 * FP32 [H/128, S, T]. `streams_i8_out` and `scales_out` may both alias inputs (race-free in-place
 * per warp) or both be `nullptr` on the final readout layer.
 */
void wide_residual_write_read2_i8(const Tensor& streams_i8, const Tensor& scales,
                                  const Tensor& update, const Tensor& write_logit,
                                  const Tensor& retention_logit, float max_forget,
                                  const Tensor& read_logit1, const Tensor& weight1,
                                  const Tensor* read_logit2, const Tensor* weight2, float eps,
                                  std::int32_t streams_count, Tensor* streams_i8_out,
                                  Tensor* scales_out, Tensor& read_out1, Tensor* read_out2,
                                  cudaStream_t stream = nullptr);

} // namespace infernix::ops
