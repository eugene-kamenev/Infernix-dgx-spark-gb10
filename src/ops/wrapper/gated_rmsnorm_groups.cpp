// infernix::ops - NemoChonk grouped gated RMSNorm wrapper.
#include "infernix/ops/gated_rmsnorm_groups.h"

#include "ops/launcher/gated_rmsnorm_groups.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void gated_rmsnorm_groups(const Tensor& x, const Tensor& weight, const Tensor& gate, float eps,
                          std::int32_t group_size, Tensor& out, cudaStream_t stream) {
    const Tensor* const bf16[4] = {&x, &weight, &gate, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("gated_rmsnorm_groups: operands must be contiguous BF16");
        }
    }
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[0] % group_size != 0 || group_size <= 0 ||
        weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || gate.ne[0] != x.ne[0] ||
        gate.ne[1] != x.ne[1] || out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("gated_rmsnorm_groups: expected x/gate/out [D,T], weight [D], D % group_size == 0");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("gated_rmsnorm_groups: eps must be positive and finite");
    }
    detail::gated_rmsnorm_groups_launch(x, weight, gate, eps, group_size, out, stream);
}

} // namespace infernix::ops
