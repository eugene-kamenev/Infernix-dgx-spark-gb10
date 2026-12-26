// infernix::ops - NemoChonk sigmoid router launcher.
#include "ops/launcher/sigmoid_router.h"

#include "ops/kernel/sigmoid_router.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>
#include <cstdlib>

namespace infernix::ops::detail {
namespace {

float parse_env_cap(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return 0.0F;
    const float v = std::strtof(s, nullptr);
    return (v > 0.0F && v < 0.85F) ? v : 0.0F;
}

template <int kToks>
void launch_vec_toks(const Tensor& x, const Tensor& gate, const Tensor& scores, std::int32_t k,
                     std::int32_t experts, std::int32_t tokens, cudaStream_t stream) {
    constexpr std::int32_t kWarps   = 2;
    constexpr std::int32_t kThreads = 32 * kWarps;
    const std::uint32_t expert_blocks = static_cast<std::uint32_t>((experts + kWarps - 1) / kWarps);
    const std::uint32_t tok_tiles     = static_cast<std::uint32_t>((tokens + kToks - 1) / kToks);
    const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, tok_tiles), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, scores_cfg,
                                sigmoid_router_scores_vec_kernel<kWarps, kToks>,
                                static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const __nv_bfloat16*>(gate.data),
                                static_cast<float*>(scores.data), k, experts, tokens));
}

} // namespace

void sigmoid_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, const Tensor& scores,
                           Tensor& idx, Tensor& wt, std::int32_t k, std::int32_t experts,
                           std::int32_t topk, float route_scale, cudaStream_t stream,
                           bool allow_mma, float mass_cap_override, std::int32_t out_topk) {
    const std::int32_t tokens = x.ne[1];
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(gate.data) % 16 == 0);
    // At T <= 64 on 48-SM GB10, the 64x128 MMA kernel only launches 4 CTAs (94.5 us/layer);
    // the 256-CTA streaming GEMV reads `gate` once for T <= 16 (~18 us) and 2x-4x for T <= 64.
    if (allow_mma && aligned16 && tokens > 64 && (k & 31) == 0) {
        const pdl::LaunchConfig scores_cfg{
            dim3(static_cast<std::uint32_t>((experts + 127) / 128),
                 static_cast<std::uint32_t>((tokens + 63) / 64)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_mma_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    } else if (aligned16 && (k & 7) == 0) {
        if (tokens == 1) {
            launch_vec_toks<1>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 2) {
            launch_vec_toks<2>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 3) {
            launch_vec_toks<3>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 4) {
            launch_vec_toks<4>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens <= 8) {
            launch_vec_toks<8>(x, gate, scores, k, experts, tokens, stream);
        } else {
            launch_vec_toks<16>(x, gate, scores, k, experts, tokens, stream);
        }
    } else {
        constexpr std::int32_t kWarps = 8;
        const std::uint32_t expert_blocks = static_cast<std::uint32_t>((experts + kWarps - 1) / kWarps);
        const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, static_cast<std::uint32_t>(tokens)),
                                           dim3(32 * kWarps), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_kernel<kWarps>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    }

    static const float s_prefill_cap = parse_env_cap("INFERNIX_PREFILL_MOE_MASS_CAP");
    static const float s_decode_cap  = parse_env_cap("INFERNIX_DECODE_MOE_MASS_CAP");
    const float mass_cap =
        (mass_cap_override >= 0.0F) ? mass_cap_override : ((tokens > 64) ? s_prefill_cap : s_decode_cap);
    const bool renorm_kept          = (tokens <= 64) || (mass_cap_override >= 0.0F);
    const std::int32_t eff_out_topk = (out_topk > 0 && out_topk <= topk) ? out_topk : topk;

    if (experts <= 512 && topk <= 10) {
        const pdl::LaunchConfig select_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(128), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, select_cfg,
                                    sigmoid_router_select_fast512_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, topk, route_scale,
                                    mass_cap, renorm_kept, eff_out_topk));
    } else {
        const pdl::LaunchConfig select_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256),
                                           static_cast<std::size_t>(experts) * sizeof(float), stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, select_cfg,
                                    sigmoid_router_select_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, topk, route_scale,
                                    mass_cap, renorm_kept, eff_out_topk));
    }
}

} // namespace infernix::ops::detail
