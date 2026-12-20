// infernix::ops - NemoChonk GDP Householder expansion/compaction launchers.
#include "ops/launcher/gdp_prepare.h"

#include "ops/kernel/gdp_prepare.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {
namespace {

template <typename... Args>
void launch_linear(std::int64_t n, cudaStream_t stream, void (*kernel)(Args...), Args... args) {
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, kernel, args...));
}

} // namespace

void gdp_prepare_launch(const GdpPrepareConfig& config, const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor& a, const Tensor& beta_logits, const Tensor& a_log,
                        const Tensor& dt_bias, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                        Tensor& g_out, Tensor& beta_out, cudaStream_t stream) {
    const std::int32_t tokens = q.ne[1];
    const std::int32_t kh = config.key_heads, kd = config.key_dim, vh = config.value_heads;
    const std::int32_t vd = config.value_dim, sd = config.state_dim, h = config.householder;
    const std::int64_t q_n = static_cast<std::int64_t>(kd) * kh * h * tokens;
    const std::int64_t v_n = static_cast<std::int64_t>(sd) * vh * h * tokens;
    const std::int64_t g_n = static_cast<std::int64_t>(vh) * h * tokens;
    launch_linear(q_n, stream, gdp_q_kernel, static_cast<const __nv_bfloat16*>(q.data),
                  static_cast<__nv_bfloat16*>(q_out.data), kh, kd, tokens, h, q_n);
    launch_linear(q_n, stream, gdp_k_kernel, static_cast<const __nv_bfloat16*>(k.data),
                  static_cast<__nv_bfloat16*>(k_out.data), kh, kd, tokens, h, q_n);
    launch_linear(v_n, stream, gdp_v_kernel, static_cast<const __nv_bfloat16*>(v.data),
                  static_cast<__nv_bfloat16*>(v_out.data), vh, vd, sd, tokens, h, v_n);
    launch_linear(g_n, stream, gdp_g_kernel, static_cast<const __nv_bfloat16*>(a.data),
                  static_cast<const __nv_bfloat16*>(a_log.data),
                  static_cast<const __nv_bfloat16*>(dt_bias.data),
                  static_cast<float*>(g_out.data), vh, tokens, h, config.decay_lower_bound,
                  config.has_decay_lower_bound, g_n);
    launch_linear(g_n, stream, gdp_beta_kernel, static_cast<const __nv_bfloat16*>(beta_logits.data),
                  static_cast<float*>(beta_out.data), vh, tokens, h, g_n);
}

void gdp_compact_launch(const Tensor& src, Tensor& dst, std::int32_t value_dim,
                        std::int32_t householder, cudaStream_t stream) {
    const std::int32_t state_dim = src.ne[0], heads = src.ne[1];
    const std::int32_t tokens = dst.ne[1];
    const std::int64_t n = static_cast<std::int64_t>(value_dim) * heads * tokens;
    launch_linear(n, stream, gdp_compact_kernel, static_cast<const __nv_bfloat16*>(src.data),
                  static_cast<__nv_bfloat16*>(dst.data), state_dim, value_dim, heads, tokens,
                  householder, n);
}

} // namespace infernix::ops::detail
