// infernix::ops - fused OCP MXFP4 weight projection wrapper: validation and launcher dispatch.
#include "infernix/ops/mxfp4_linear.h"

#include "ops/launcher/mxfp4_linear.h"

#include <stdexcept>

namespace infernix::ops {

void mxfp4_linear(const Weight& w, const Tensor& x, Tensor& out, cudaStream_t stream) {
    if (w.qtype != QType::MXFP4_E2M1_G32_E8M0 || w.layout != QuantLayout::G32ScaleRows16) {
        throw std::invalid_argument(
            "mxfp4_linear: expected an mxfp4_e2m1_g32_e8m0 weight in g32_scale_rows16_v1");
    }
    if (w.n <= 0 || w.k <= 0 || w.k % 32 != 0 || w.n % 16 != 0) {
        throw std::invalid_argument("mxfp4_linear: N must be a multiple of 16 and K of 32");
    }
    if (w.qdata == nullptr || w.scales == nullptr) {
        throw std::invalid_argument("mxfp4_linear: the weight has no device-visible planes");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != w.k ||
        x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("mxfp4_linear: x must be contiguous BF16 [K, M]");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || !out.is_contiguous() ||
        out.ne[0] != w.n || out.ne[1] != x.ne[1] || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("mxfp4_linear: out must be contiguous BF16 [N, M]");
    }
    detail::mxfp4_linear_launch(w, x, out, stream);
}

} // namespace infernix::ops
