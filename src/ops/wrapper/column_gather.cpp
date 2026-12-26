// infernix::ops - packed-MoE column gather wrapper.
#include "infernix/ops/column_gather.h"

#include "ops/launcher/column_gather.h"

#include <stdexcept>

namespace infernix::ops {

void column_gather(const Tensor& src, const Tensor& ids, Tensor& dst, cudaStream_t stream) {
    if (src.data == nullptr || src.dtype != DType::BF16 || !src.is_contiguous() || dst.data == nullptr ||
        dst.dtype != DType::BF16 || !dst.is_contiguous() || ids.data == nullptr ||
        ids.dtype != DType::I32 || !ids.is_contiguous()) {
        throw std::invalid_argument("column_gather: src/dst BF16, ids I32, all contiguous");
    }
    if (ids.ne[1] != 1 || dst.ne[0] != src.ne[0] || dst.ne[1] != ids.ne[0] || dst.ne[2] != 1) {
        throw std::invalid_argument("column_gather: expected src [C,T], ids [N], dst [C,N]");
    }
    detail::column_gather_launch(src, ids, dst, stream);
}

} // namespace infernix::ops
