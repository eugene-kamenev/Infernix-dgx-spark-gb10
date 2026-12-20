// infernix::ops - OCP MXFP4 stored-matrix decode wrapper: validation and launcher dispatch.
#include "infernix/ops/mxfp4_dequant.h"

#include "ops/launcher/mxfp4_dequant.h"

#include <stdexcept>

namespace infernix::ops {

void mxfp4_dequant(const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.qtype != QType::MXFP4_E2M1_G32_E8M0 || w.layout != QuantLayout::G32ScaleRows16) {
        throw std::invalid_argument(
            "mxfp4_dequant: expected an mxfp4_e2m1_g32_e8m0 weight in g32_scale_rows16_v1");
    }
    if (w.n <= 0 || w.k <= 0 || w.k % 32 != 0 || w.n % 16 != 0) {
        throw std::invalid_argument("mxfp4_dequant: N must be a multiple of 16 and K of 32");
    }
    if (w.qdata == nullptr || w.scales == nullptr) {
        throw std::invalid_argument("mxfp4_dequant: the weight has no device-visible planes");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || !out.is_contiguous() ||
        out.ne[0] != w.k || out.ne[1] != w.n || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("mxfp4_dequant: out must be contiguous BF16 [K, N]");
    }
    detail::mxfp4_dequant_launch(w, out, stream);
}

} // namespace infernix::ops
