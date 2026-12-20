// infernix::ops - NemoChonk tanh-clamped squared ReLU wrapper.
#include "infernix/ops/clamped_relu2.h"

#include "ops/launcher/clamped_relu2.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void clamped_relu2(const Tensor& x, Tensor& out, float clamp_scale, cudaStream_t stream) {
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || out.data == nullptr ||
        out.dtype != DType::BF16 || !out.is_contiguous()) {
        throw std::invalid_argument("clamped_relu2: x/out must be contiguous BF16 tensors");
    }
    if (x.numel() != out.numel()) {
        throw std::invalid_argument("clamped_relu2: x/out shapes must match");
    }
    if (!(clamp_scale > 0.0F) || !std::isfinite(clamp_scale)) {
        throw std::invalid_argument("clamped_relu2: clamp_scale must be positive and finite");
    }
    if (out.data == x.data) {
        throw std::invalid_argument("clamped_relu2: out must not alias x");
    }
    detail::clamped_relu2_launch(x, out, clamp_scale, stream);
}

} // namespace infernix::ops
