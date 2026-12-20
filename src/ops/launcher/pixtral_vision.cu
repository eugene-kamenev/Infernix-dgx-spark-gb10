#include "ops/launcher/pixtral_vision.h"

#include "core/device.h"
#include "ops/kernel/pixtral_vision.cuh"

#include <cmath>
#include <cstdint>

namespace infernix::ops::detail {

void pixtral_rope_2d_launch(Tensor& q, Tensor& k, std::int32_t height, std::int32_t width,
                            float theta, cudaStream_t stream) {
    const std::int32_t head_dim = q.ne[0];
    const std::int32_t heads    = q.ne[1];
    const std::int32_t tokens   = height * width;
    const std::int32_t half_dim = head_dim >> 1;
    const std::int32_t axis_r   = head_dim >> 2;

    pixtral_vision_detail::PixtralInvFreqs freqs{};
    for (int i = 0; i < axis_r; ++i) {
        freqs.inv[i] = static_cast<float>(
            std::pow(static_cast<double>(theta), -static_cast<double>(4 * i) / head_dim));
        freqs.inv[axis_r + i] = static_cast<float>(
            std::pow(static_cast<double>(theta), -static_cast<double>(4 * i + 2) / head_dim));
    }
    const std::int32_t total_pairs = heads * half_dim;
    const dim3 grid(static_cast<unsigned>((total_pairs + pixtral_vision_detail::kThreads - 1) /
                                          pixtral_vision_detail::kThreads),
                    static_cast<unsigned>(tokens));
    pixtral_rope_2d_kernel<<<grid, pixtral_vision_detail::kThreads, 0, stream>>>(
        static_cast<std::uint16_t*>(q.data), static_cast<std::uint16_t*>(k.data), freqs, width,
        heads, head_dim, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_patch_merge_unfold_launch(const Tensor& x, Tensor& out, std::int32_t height,
                                       std::int32_t width, std::int32_t merge_size,
                                       cudaStream_t stream) {
    const std::int32_t d_dim        = x.ne[0];
    const std::int32_t h_merged     = height / merge_size;
    const std::int32_t w_merged     = width / merge_size;
    const std::int32_t total_merged = h_merged * w_merged;
    const dim3 grid(static_cast<unsigned>((d_dim + pixtral_vision_detail::kThreads - 1) /
                                          pixtral_vision_detail::kThreads),
                    static_cast<unsigned>(total_merged));
    pixtral_patch_merge_unfold_kernel<<<grid, pixtral_vision_detail::kThreads, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data), static_cast<std::uint16_t*>(out.data), d_dim,
        width, merge_size, w_merged, total_merged);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
