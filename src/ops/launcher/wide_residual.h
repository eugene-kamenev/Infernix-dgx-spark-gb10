#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops::detail {

void wide_residual_read_launch(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                               float eps, std::int32_t streams_count, Tensor& out,
                               cudaStream_t stream);

void wide_residual_write_launch(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                                const Tensor& retention_logit, float max_forget,
                                std::int32_t streams_count, Tensor& out, cudaStream_t stream);

void wide_residual_write_read_launch(const Tensor& streams, const Tensor& update,
                                     const Tensor& write_logit, const Tensor& retention_logit,
                                     float max_forget, const Tensor& read_logit,
                                     const Tensor& weight, float eps, std::int32_t streams_count,
                                     Tensor& streams_out, Tensor& read_out, cudaStream_t stream);

void wide_residual_expand_read2_launch(const Tensor& emb, const Tensor& read_logit1,
                                       const Tensor& weight1, const Tensor* read_logit2,
                                       const Tensor* weight2, float eps,
                                       std::int32_t streams_count, Tensor& streams_out,
                                       Tensor& read_out1, Tensor* read_out2, cudaStream_t stream);

void wide_residual_write_read2_launch(const Tensor& streams, const Tensor& update,
                                      const Tensor& write_logit, const Tensor& retention_logit,
                                      float max_forget, const Tensor& read_logit1,
                                      const Tensor& weight1, const Tensor* read_logit2,
                                      const Tensor* weight2, float eps, std::int32_t streams_count,
                                      Tensor* streams_out, Tensor& read_out1, Tensor* read_out2,
                                      cudaStream_t stream);

void wide_residual_expand_read2_i8_launch(const Tensor& emb, const Tensor& read_logit1,
                                          const Tensor& weight1, const Tensor* read_logit2,
                                          const Tensor* weight2, float eps,
                                          std::int32_t streams_count, Tensor& streams_i8_out,
                                          Tensor& scales_out, Tensor& read_out1, Tensor* read_out2,
                                          cudaStream_t stream);

void wide_residual_write_read2_i8_launch(const Tensor& streams_i8, const Tensor& scales,
                                         const Tensor& update, const Tensor& write_logit,
                                         const Tensor& retention_logit, float max_forget,
                                         const Tensor& read_logit1, const Tensor& weight1,
                                         const Tensor* read_logit2, const Tensor* weight2,
                                         float eps, std::int32_t streams_count,
                                         Tensor* streams_i8_out, Tensor* scales_out,
                                         Tensor& read_out1, Tensor* read_out2,
                                         cudaStream_t stream);

} // namespace infernix::ops::detail
