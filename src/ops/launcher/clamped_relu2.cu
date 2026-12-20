// infernix::ops - NemoChonk tanh-clamped squared ReLU launcher.
#include "ops/launcher/clamped_relu2.h"

#include "ops/kernel/clamped_relu2.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void clamped_relu2_launch(const Tensor& x, Tensor& out, float clamp_scale, cudaStream_t stream) {
    const std::int64_t n = x.numel();
    constexpr std::int32_t kThreads = 256;
    const std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
    const pdl::LaunchConfig cfg{dim3(blocks), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, clamped_relu2_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<__nv_bfloat16*>(out.data), n, clamp_scale));
}

} // namespace infernix::ops::detail
