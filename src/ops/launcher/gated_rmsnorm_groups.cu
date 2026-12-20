// infernix::ops - NemoChonk grouped gated RMSNorm launcher.
#include "ops/launcher/gated_rmsnorm_groups.h"

#include "ops/kernel/gated_rmsnorm_groups.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void gated_rmsnorm_groups_launch(const Tensor& x, const Tensor& weight, const Tensor& gate, float eps,
                                 std::int32_t group_size, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    const std::int32_t t = x.ne[1];
    const std::int32_t threads = group_size < 256 ? group_size : 256;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(d / group_size),
                                     static_cast<std::uint32_t>(t)),
                                dim3(threads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg, gated_rmsnorm_groups_kernel,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(weight.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<__nv_bfloat16*>(out.data), d, group_size, eps));
}

} // namespace infernix::ops::detail
