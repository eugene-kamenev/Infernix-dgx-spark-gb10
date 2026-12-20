#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void dsa_attention_launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* idx,
                          std::int32_t start_position, Tensor& out, float scale,
                          cudaStream_t stream, WorkspaceArena* workspace,
                          const Tensor* k_scales = nullptr, const Tensor* v_scales = nullptr,
                          bool batch_split_attention = false);
void dsa_quantize_fp8_rows_launch(const Tensor& src_bf16, Tensor& dst_fp8, Tensor& dst_scales,
                                  cudaStream_t stream);
void dsa_append_kvi_fused_launch(const Tensor& k_bf16, const Tensor& v_bf16,
                                 const Tensor& ik_in_bf16, const Tensor* ik_norm_w,
                                 const Tensor* ik_norm_b, float norm_eps, Tensor& k_dst,
                                 Tensor& v_dst, Tensor& ik_dst, Tensor* ks_dst, Tensor* vs_dst,
                                 Tensor* iks_dst, cudaStream_t stream);
void dsa_batch_append_kvi_launch(std::int32_t lanes, std::int32_t tokens_per_lane,
                                 const Tensor& k_bf16, const Tensor& v_bf16, const Tensor& ik_bf16,
                                 const DsaBatchCacheTargets& targets, bool fp8_kv, bool fp8_ik,
                                 cudaStream_t stream);
void fill_causal_lens_launch(Tensor& lens, std::int32_t start_value, cudaStream_t stream);

} // namespace infernix::ops::detail
