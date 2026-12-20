#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace infernix::ops {

struct GdpPrepareConfig {
    std::int32_t key_heads      = 0;
    std::int32_t key_dim        = 0;     // must equal the gated_delta_net state dim (128)
    std::int32_t value_heads    = 0;
    std::int32_t value_dim      = 0;     // <= state_dim
    std::int32_t householder    = 0;
    std::int32_t state_dim      = 0;     // 128
    float decay_lower_bound     = 0;
    bool has_decay_lower_bound  = false;
};

/**
 * NemoChonk GDP input preparation for the shared gated_delta_net recurrence: lays each token's
 * `householder` Householder steps out as consecutive recurrence steps (reference
 * `gdp.py` `_expand_householder_updates`) and zero-pads the value rows to the kernel's state
 * dimension (the extra rows stay zero under the delta rule):
 *
 *   q_out [key_dim, key_heads, H*T]  = q at step H-1 of a token, zero otherwise
 *   k_out [key_dim, key_heads, H*T]  = k[head, householder, dim] (post-conv)
 *   v_out [state_dim, value_heads, H*T] = v[head, householder, dim], rows >= value_dim zero
 *   g_out [value_heads, H*T] FP32    = -exp(A_log) * softplus(a + dt_bias) at step 0, 0 otherwise
 *   beta_out [value_heads, H*T] FP32 = sigmoid(beta_logits)
 *
 * q [key_heads*key_dim, T], k [key_heads*H*key_dim, T], v [value_heads*H*value_dim, T] are
 * contiguous BF16 (the post-conv projections); a [value_heads, T] and beta_logits
 * [value_heads*H, T] are BF16 (the w_decay / w_beta projections); a_log/dt_bias are BF16
 * [value_heads]. softplus uses the x > 20 threshold (F.softplus).
 */
void gdp_prepare(const GdpPrepareConfig& config, const Tensor& q, const Tensor& k, const Tensor& v,
                 const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                 const Tensor& dt_bias, Tensor& q_out, Tensor& k_out, Tensor& v_out, Tensor& g_out,
                 Tensor& beta_out, cudaStream_t stream = nullptr);

/**
 * Keeps each token's last Householder step (the recurrence output at step H-1) and drops the
 * padding rows: src [state_dim, heads, H*T] BF16 -> dst [value_dim, heads, T] BF16.
 */
void gdp_compact(const Tensor& src, Tensor& dst, std::int32_t value_dim, std::int32_t householder,
                 cudaStream_t stream = nullptr);

} // namespace infernix::ops
