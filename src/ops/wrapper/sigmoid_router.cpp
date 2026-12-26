// infernix::ops - NemoChonk sigmoid router wrapper: validation, workspace and launcher dispatch.
#include "infernix/ops/sigmoid_router.h"

#include "ops/launcher/sigmoid_router.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void sigmoid_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx,
                    Tensor& wt, std::int32_t experts, std::int32_t topk, float route_scale,
                    WorkspaceArena& workspace, cudaStream_t stream, bool allow_mma,
                    float mass_cap_override, std::int32_t out_topk) {
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] <= 0 ||
        x.ne[1] <= 0 || gate.data == nullptr || gate.dtype != DType::BF16 || !gate.is_contiguous()) {
        throw std::invalid_argument("sigmoid_router: x [K, T] and gate [K, E] must be contiguous BF16");
    }
    const std::int32_t k = x.ne[0];
    if (gate.ne[0] != k || gate.ne[1] != experts || gate.ne[2] != 1 || gate.ne[3] != 1) {
        throw std::invalid_argument("sigmoid_router: gate must be [K, experts]");
    }
    if (bias.data == nullptr || bias.dtype != DType::FP32 || !bias.is_contiguous() ||
        bias.ne[0] != experts || bias.ne[1] != 1) {
        throw std::invalid_argument("sigmoid_router: bias must be contiguous FP32 [experts]");
    }
    const std::int32_t eff_out_topk = (out_topk > 0) ? out_topk : topk;
    if (eff_out_topk <= 0 || eff_out_topk > topk) {
        throw std::invalid_argument("sigmoid_router: invalid out_topk");
    }
    if (idx.dtype != DType::I32 || !idx.is_contiguous() || idx.ne[0] != eff_out_topk ||
        idx.ne[1] != x.ne[1] || wt.dtype != DType::FP32 || !wt.is_contiguous() ||
        wt.ne[0] != eff_out_topk || wt.ne[1] != x.ne[1]) {
        throw std::invalid_argument("sigmoid_router: idx I32 and wt FP32 must be [out_topk, T]");
    }
    if (topk <= 0 || topk > experts || !std::isfinite(route_scale)) {
        throw std::invalid_argument("sigmoid_router: invalid topk or route_scale");
    }
    auto scope = workspace.scope();
    Tensor scores = workspace.alloc(DType::FP32, {experts, x.ne[1]});
    detail::sigmoid_router_launch(x, gate, bias, scores, idx, wt, k, experts, topk, route_scale,
                                  stream, allow_mma, mass_cap_override, eff_out_topk);
}

} // namespace infernix::ops
