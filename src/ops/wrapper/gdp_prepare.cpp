// infernix::ops - NemoChonk GDP Householder expansion/compaction wrappers.
#include "infernix/ops/gdp_prepare.h"

#include "ops/launcher/gdp_prepare.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void gdp_prepare(const GdpPrepareConfig& config, const Tensor& q, const Tensor& k, const Tensor& v,
                 const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                 const Tensor& dt_bias, Tensor& q_out, Tensor& k_out, Tensor& v_out, Tensor& g_out,
                 Tensor& beta_out, cudaStream_t stream) {
    const Tensor* const bf16[9] = {&q, &k, &v, &a, &beta_logits, &a_log, &dt_bias, &q_out, &k_out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("gdp_prepare: operands must be contiguous BF16");
        }
    }
    const std::int32_t kh = config.key_heads, kd = config.key_dim, vh = config.value_heads;
    const std::int32_t vd = config.value_dim, sd = config.state_dim, h = config.householder;
    if (kh <= 0 || vh <= 0 || kd != 128 || sd != 128 || vd <= 0 || vd > sd || h <= 0) {
        throw std::invalid_argument("gdp_prepare: invalid GDP geometry");
    }
    const std::int32_t tokens = q.ne[1];
    if (q.ne[0] != kh * kd || k.ne[0] != kh * h * kd || k.ne[1] != tokens ||
        v.ne[0] != vh * h * vd || v.ne[1] != tokens || a.ne[0] != vh || a.ne[1] != tokens ||
        beta_logits.ne[0] != vh * h || beta_logits.ne[1] != tokens || a_log.ne[0] != vh ||
        a_log.ne[1] != 1 || dt_bias.ne[0] != vh || dt_bias.ne[1] != 1) {
        throw std::invalid_argument("gdp_prepare: input shapes differ from the config");
    }
    if (q_out.ne[0] != kd || q_out.ne[1] != kh || q_out.ne[2] != h * tokens || k_out.ne[0] != kd ||
        k_out.ne[1] != kh || k_out.ne[2] != h * tokens || v_out.ne[0] != sd || v_out.ne[1] != vh ||
        v_out.ne[2] != h * tokens || g_out.dtype != DType::FP32 || g_out.ne[0] != vh ||
        g_out.ne[1] != h * tokens || beta_out.dtype != DType::FP32 || beta_out.ne[0] != vh ||
        beta_out.ne[1] != h * tokens) {
        throw std::invalid_argument("gdp_prepare: output shapes differ from the config");
    }
    detail::gdp_prepare_launch(config, q, k, v, a, beta_logits, a_log, dt_bias, q_out, k_out, v_out,
                               g_out, beta_out, stream);
}

void gdp_compact(const Tensor& src, Tensor& dst, std::int32_t value_dim, std::int32_t householder,
                 cudaStream_t stream) {
    if (src.data == nullptr || src.dtype != DType::BF16 || !src.is_contiguous() || dst.data == nullptr ||
        dst.dtype != DType::BF16 || !dst.is_contiguous()) {
        throw std::invalid_argument("gdp_compact: operands must be contiguous BF16");
    }
    if (householder <= 0 || value_dim <= 0 || dst.ne[2] <= 0 || dst.ne[0] != value_dim ||
        src.ne[0] != 128 || src.ne[1] <= 0 || src.ne[1] != dst.ne[1] ||
        src.ne[2] != householder * dst.ne[2] || src.ne[3] != 1 || dst.ne[3] != 1) {
        throw std::invalid_argument("gdp_compact: expected src [128, heads, H*T] and dst [value_dim, heads, T]");
    }
    detail::gdp_compact_launch(src, dst, value_dim, householder, stream);
}

} // namespace infernix::ops
