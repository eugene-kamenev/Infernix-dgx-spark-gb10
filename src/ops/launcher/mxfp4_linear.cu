// infernix::ops - fused OCP MXFP4 weight projection launcher.
#include "ops/launcher/mxfp4_linear.h"

#include "ops/kernel/mxfp4_linear.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void mxfp4_linear_launch(const Weight& w, const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kWarps   = 8;
    constexpr std::int32_t kThreads = 32 * kWarps;
    const std::int32_t m            = x.ne[1];
    const std::uint32_t row_blocks  = static_cast<std::uint32_t>((w.n + kWarps - 1) / kWarps);
    const pdl::LaunchConfig cfg{dim3(row_blocks, static_cast<std::uint32_t>(m)), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, mxfp4_linear_kernel<kWarps>,
                                    static_cast<const std::uint8_t*>(w.qdata),
                                    static_cast<const std::uint8_t*>(w.scales),
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<__nv_bfloat16*>(out.data), w.n, w.k, m));
}

} // namespace infernix::ops::detail
