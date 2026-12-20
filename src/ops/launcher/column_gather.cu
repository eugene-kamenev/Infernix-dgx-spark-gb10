// infernix::ops - packed-MoE column gather/accumulate launchers.
#include "ops/launcher/column_gather.h"

#include "ops/kernel/column_gather.cuh"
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
    CUDA_CHECK(pdl::launch_consumer(cfg, kernel, args...));
}

} // namespace

void column_gather_launch(const Tensor& src, const Tensor& ids, Tensor& dst, cudaStream_t stream) {
    const std::int32_t c = src.ne[0], n = ids.ne[0];
    const std::int64_t total = static_cast<std::int64_t>(c) * n;
    launch_linear(total, stream, column_gather_kernel, static_cast<const __nv_bfloat16*>(src.data),
                  static_cast<const std::int32_t*>(ids.data), static_cast<__nv_bfloat16*>(dst.data),
                  c, n);
}

void column_accumulate_launch(const Tensor& src, const Tensor& ids, const Tensor& weights, Tensor& dst,
                              cudaStream_t stream) {
    const std::int32_t c = src.ne[0], n = ids.ne[0];
    const std::int64_t total = static_cast<std::int64_t>(c) * n;
    launch_linear(total, stream, column_accumulate_kernel, static_cast<const __nv_bfloat16*>(src.data),
                  static_cast<const std::int32_t*>(ids.data), static_cast<const float*>(weights.data),
                  static_cast<float*>(dst.data), c, n);
}

} // namespace infernix::ops::detail
