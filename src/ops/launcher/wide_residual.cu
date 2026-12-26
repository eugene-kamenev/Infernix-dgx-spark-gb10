// infernix::ops - NemoChonk wide-residual launchers.
#include "ops/launcher/wide_residual.h"

#include "ops/kernel/wide_residual.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void wide_residual_read_launch(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                               float eps, std::int32_t streams_count, Tensor& out,
                               cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>(streams.ne[2]);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    if (streams.ne[0] == 3072 && streams_count <= 8) {
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    wide_residual_read_3072_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(read_logit.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams_count, eps));
        return;
    }
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, wide_residual_read_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(read_logit.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams.ne[0],
                                    streams_count, eps));
}

void wide_residual_write_launch(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                                const Tensor& retention_logit, float max_forget,
                                std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const std::int32_t h            = streams.ne[0];
    const std::int32_t tokens       = streams.ne[2];
    if (h == 3072 && streams_count <= 8) {
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(kThreads), 0,
                                    stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    wide_residual_write_3072_kernel<kThreads>,
                                    static_cast<const __nv_bfloat16*>(streams.data),
                                    static_cast<const __nv_bfloat16*>(update.data),
                                    static_cast<const __nv_bfloat16*>(write_logit.data),
                                    static_cast<const __nv_bfloat16*>(retention_logit.data),
                                    static_cast<__nv_bfloat16*>(out.data), streams_count,
                                    max_forget));
        return;
    }
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>((h + kThreads - 1) / kThreads),
                                     static_cast<std::uint32_t>(tokens)),
                                dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                wide_residual_write_2d_kernel<kThreads>,
                                static_cast<const __nv_bfloat16*>(streams.data),
                                static_cast<const __nv_bfloat16*>(update.data),
                                static_cast<const __nv_bfloat16*>(write_logit.data),
                                static_cast<const __nv_bfloat16*>(retention_logit.data),
                                static_cast<__nv_bfloat16*>(out.data), h, streams_count,
                                max_forget));
}

void wide_residual_write_read_launch(const Tensor& streams, const Tensor& update,
                                     const Tensor& write_logit, const Tensor& retention_logit,
                                     float max_forget, const Tensor& read_logit,
                                     const Tensor& weight, float eps, std::int32_t streams_count,
                                     Tensor& streams_out, Tensor& read_out, cudaStream_t stream) {
    wide_residual_write_read2_launch(streams, update, write_logit, retention_logit, max_forget,
                                     read_logit, weight, nullptr, nullptr, eps, streams_count,
                                     &streams_out, read_out, nullptr, stream);
}

void wide_residual_expand_read2_launch(const Tensor& emb, const Tensor& read_logit1,
                                       const Tensor& weight1, const Tensor* read_logit2,
                                       const Tensor* weight2, float eps,
                                       std::int32_t streams_count, Tensor& streams_out,
                                       Tensor& read_out1, Tensor* read_out2, cudaStream_t stream) {
    const std::int32_t h      = emb.ne[0];
    const std::int32_t tokens = emb.ne[1];
    const bool has_second     = (read_out2 != nullptr);
    if (h == 3072 && streams_count <= 8) {
        constexpr std::int32_t kThreads = 256;
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(kThreads), 0,
                                    stream};
        if (has_second) {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_expand_read2_3072_kernel<kThreads, true>,
                static_cast<const __nv_bfloat16*>(emb.data),
                static_cast<const __nv_bfloat16*>(read_logit1.data),
                static_cast<const __nv_bfloat16*>(weight1.data),
                static_cast<const __nv_bfloat16*>(read_logit2->data),
                static_cast<const __nv_bfloat16*>(weight2->data),
                static_cast<__nv_bfloat16*>(streams_out.data),
                static_cast<__nv_bfloat16*>(read_out1.data),
                static_cast<__nv_bfloat16*>(read_out2->data), streams_count, eps));
        } else {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_expand_read2_3072_kernel<kThreads, false>,
                static_cast<const __nv_bfloat16*>(emb.data),
                static_cast<const __nv_bfloat16*>(read_logit1.data),
                static_cast<const __nv_bfloat16*>(weight1.data), nullptr, nullptr,
                static_cast<__nv_bfloat16*>(streams_out.data),
                static_cast<__nv_bfloat16*>(read_out1.data), nullptr, streams_count, eps));
        }
        return;
    }
    for (std::int32_t s = 0; s < streams_count; ++s) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            static_cast<std::uint8_t*>(streams_out.data) + static_cast<std::size_t>(s) * h * 2,
            static_cast<std::size_t>(h * streams_count) * 2, emb.data,
            static_cast<std::size_t>(h) * 2, static_cast<std::size_t>(h) * 2,
            static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice, stream));
    }
    wide_residual_read_launch(streams_out, read_logit1, weight1, eps, streams_count, read_out1,
                              stream);
    if (has_second) {
        wide_residual_read_launch(streams_out, *read_logit2, *weight2, eps, streams_count,
                                  *read_out2, stream);
    }
}

void wide_residual_write_read2_launch(const Tensor& streams, const Tensor& update,
                                      const Tensor& write_logit, const Tensor& retention_logit,
                                      float max_forget, const Tensor& read_logit1,
                                      const Tensor& weight1, const Tensor* read_logit2,
                                      const Tensor* weight2, float eps, std::int32_t streams_count,
                                      Tensor* streams_out, Tensor& read_out1, Tensor* read_out2,
                                      cudaStream_t stream) {
    const bool has_second = (read_out2 != nullptr);
    const bool write_out  = (streams_out != nullptr);
    if (streams.ne[0] == 3072 && streams_count <= 8) {
        constexpr std::int32_t kThreads = 256;
        const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(streams.ne[2])), dim3(kThreads),
                                    0, stream};
        const auto* s_in = static_cast<const __nv_bfloat16*>(streams.data);
        const auto* u_in = static_cast<const __nv_bfloat16*>(update.data);
        const auto* wl   = static_cast<const __nv_bfloat16*>(write_logit.data);
        const auto* rl   = static_cast<const __nv_bfloat16*>(retention_logit.data);
        const auto* rd1  = static_cast<const __nv_bfloat16*>(read_logit1.data);
        const auto* w1   = static_cast<const __nv_bfloat16*>(weight1.data);
        const auto* rd2  = has_second ? static_cast<const __nv_bfloat16*>(read_logit2->data) : nullptr;
        const auto* w2   = has_second ? static_cast<const __nv_bfloat16*>(weight2->data) : nullptr;
        auto* s_out      = write_out ? static_cast<__nv_bfloat16*>(streams_out->data) : nullptr;
        auto* o1         = static_cast<__nv_bfloat16*>(read_out1.data);
        auto* o2         = has_second ? static_cast<__nv_bfloat16*>(read_out2->data) : nullptr;
        if (write_out) {
            if (has_second) {
                CUDA_CHECK(pdl::launch_with(
                    pdl::Dependency::Programmatic, cfg,
                    wide_residual_write_read2_3072_kernel<kThreads, true, true>, s_in, u_in, wl, rl,
                    rd1, w1, rd2, w2, s_out, o1, o2, streams_count, max_forget, eps));
            } else {
                CUDA_CHECK(pdl::launch_with(
                    pdl::Dependency::Programmatic, cfg,
                    wide_residual_write_read2_3072_kernel<kThreads, false, true>, s_in, u_in, wl,
                    rl, rd1, w1, nullptr, nullptr, s_out, o1, nullptr, streams_count, max_forget,
                    eps));
            }
        } else {
            if (has_second) {
                CUDA_CHECK(pdl::launch_with(
                    pdl::Dependency::Programmatic, cfg,
                    wide_residual_write_read2_3072_kernel<kThreads, true, false>, s_in, u_in, wl,
                    rl, rd1, w1, rd2, w2, nullptr, o1, o2, streams_count, max_forget, eps));
            } else {
                CUDA_CHECK(pdl::launch_with(
                    pdl::Dependency::Programmatic, cfg,
                    wide_residual_write_read2_3072_kernel<kThreads, false, false>, s_in, u_in, wl,
                    rl, rd1, w1, nullptr, nullptr, nullptr, o1, nullptr, streams_count, max_forget,
                    eps));
            }
        }
        return;
    }
    // Generic non-3072 fallback: if streams_out is null, update streams in-place (caller discards).
    Tensor dst = write_out ? *streams_out : streams;
    wide_residual_write_launch(streams, update, write_logit, retention_logit, max_forget,
                               streams_count, dst, stream);
    wide_residual_read_launch(dst, read_logit1, weight1, eps, streams_count, read_out1, stream);
    if (has_second) {
        wide_residual_read_launch(dst, *read_logit2, *weight2, eps, streams_count, *read_out2,
                                  stream);
    }
}

void wide_residual_expand_read2_i8_launch(const Tensor& emb, const Tensor& read_logit1,
                                          const Tensor& weight1, const Tensor* read_logit2,
                                          const Tensor* weight2, float eps,
                                          std::int32_t streams_count, Tensor& streams_i8_out,
                                          Tensor& scales_out, Tensor& read_out1, Tensor* read_out2,
                                          cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const bool has_second           = (read_out2 != nullptr);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(emb.ne[1])), dim3(kThreads), 0,
                                stream};
    if (has_second) {
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, cfg,
            wide_residual_expand_read2_i8_3072_kernel<kThreads, true>,
            static_cast<const __nv_bfloat16*>(emb.data),
            static_cast<const __nv_bfloat16*>(read_logit1.data),
            static_cast<const __nv_bfloat16*>(weight1.data),
            static_cast<const __nv_bfloat16*>(read_logit2->data),
            static_cast<const __nv_bfloat16*>(weight2->data),
            static_cast<std::int8_t*>(streams_i8_out.data),
            static_cast<float*>(scales_out.data), static_cast<__nv_bfloat16*>(read_out1.data),
            static_cast<__nv_bfloat16*>(read_out2->data), streams_count, eps));
    } else {
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, cfg,
            wide_residual_expand_read2_i8_3072_kernel<kThreads, false>,
            static_cast<const __nv_bfloat16*>(emb.data),
            static_cast<const __nv_bfloat16*>(read_logit1.data),
            static_cast<const __nv_bfloat16*>(weight1.data), nullptr, nullptr,
            static_cast<std::int8_t*>(streams_i8_out.data),
            static_cast<float*>(scales_out.data), static_cast<__nv_bfloat16*>(read_out1.data),
            nullptr, streams_count, eps));
    }
}

void wide_residual_write_read2_i8_launch(const Tensor& streams_i8, const Tensor& scales,
                                         const Tensor& update, const Tensor& write_logit,
                                         const Tensor& retention_logit, float max_forget,
                                         const Tensor& read_logit1, const Tensor& weight1,
                                         const Tensor* read_logit2, const Tensor* weight2,
                                         float eps, std::int32_t streams_count,
                                         Tensor* streams_i8_out, Tensor* scales_out,
                                         Tensor& read_out1, Tensor* read_out2,
                                         cudaStream_t stream) {
    constexpr std::int32_t kThreads = 256;
    const bool has_second           = (read_out2 != nullptr);
    const bool write_out            = (streams_i8_out != nullptr);
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(streams_i8.ne[2])), dim3(kThreads),
                                0, stream};
    const auto* s_in  = static_cast<const std::int8_t*>(streams_i8.data);
    const auto* sc_in = static_cast<const float*>(scales.data);
    const auto* u_in  = static_cast<const __nv_bfloat16*>(update.data);
    const auto* wl    = static_cast<const __nv_bfloat16*>(write_logit.data);
    const auto* rl    = static_cast<const __nv_bfloat16*>(retention_logit.data);
    const auto* rd1   = static_cast<const __nv_bfloat16*>(read_logit1.data);
    const auto* w1    = static_cast<const __nv_bfloat16*>(weight1.data);
    const auto* rd2   = has_second ? static_cast<const __nv_bfloat16*>(read_logit2->data) : nullptr;
    const auto* w2    = has_second ? static_cast<const __nv_bfloat16*>(weight2->data) : nullptr;
    auto* s_out       = write_out ? static_cast<std::int8_t*>(streams_i8_out->data) : nullptr;
    auto* sc_out      = write_out ? static_cast<float*>(scales_out->data) : nullptr;
    auto* o1          = static_cast<__nv_bfloat16*>(read_out1.data);
    auto* o2          = has_second ? static_cast<__nv_bfloat16*>(read_out2->data) : nullptr;
    if (write_out) {
        if (has_second) {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_write_read2_i8_3072_kernel<kThreads, true, true>, s_in, sc_in, u_in,
                wl, rl, rd1, w1, rd2, w2, s_out, sc_out, o1, o2, streams_count, max_forget, eps));
        } else {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_write_read2_i8_3072_kernel<kThreads, false, true>, s_in, sc_in, u_in,
                wl, rl, rd1, w1, nullptr, nullptr, s_out, sc_out, o1, nullptr, streams_count,
                max_forget, eps));
        }
    } else {
        if (has_second) {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_write_read2_i8_3072_kernel<kThreads, true, false>, s_in, sc_in, u_in,
                wl, rl, rd1, w1, rd2, w2, nullptr, nullptr, o1, o2, streams_count, max_forget,
                eps));
        } else {
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, cfg,
                wide_residual_write_read2_i8_3072_kernel<kThreads, false, false>, s_in, sc_in, u_in,
                wl, rl, rd1, w1, nullptr, nullptr, nullptr, nullptr, o1, nullptr, streams_count,
                max_forget, eps));
        }
    }
}

} // namespace infernix::ops::detail
