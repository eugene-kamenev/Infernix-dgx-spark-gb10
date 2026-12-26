// infernix::ops - rmsnorm wrapper: public api validation and launcher dispatch.
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/gated_rmsnorm.h"

#include "ops/launcher/rmsnorm.h" // detail::rmsnorm_launch

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("rmsnorm: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("rmsnorm: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_same_shape(const Tensor& a, const Tensor& b, const char* b_label) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string("rmsnorm: x/") + b_label +
                                        " shapes must match");
        }
    }
}

} // namespace

namespace {

void rmsnorm_impl(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                  const Tensor* z, bool sigmoid_gate, Tensor& out, std::int32_t multiprocessor_count,
                  cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        (z != nullptr && z->dtype != DType::BF16)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(out, "out");
    (void)numel_allow_zero(weight, "weight");
    require_same_shape(x, out, "out");
    if (z != nullptr) {
        (void)numel_allow_zero(*z, "z");
        require_same_shape(x, *z, "z");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm: weight must be 1-D with ne[0] == x.ne[0]");
    }
    if (n == 0) { return; }
    const std::int64_t rows = n / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous() ||
        (z != nullptr && !z->is_contiguous())) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr ||
        (z != nullptr && z->data == nullptr)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out data must be non-null");
    }

    detail::rmsnorm_launch(x, weight, eps, unit_offset, z, sigmoid_gate, out, multiprocessor_count, stream);
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, unit_offset, nullptr, false, out, 0, stream);
}

void rmsnorm_dual(const Tensor& x, const Tensor& w1, const Tensor& w2, float eps, Tensor& out1,
                  Tensor& out2, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || w1.dtype != DType::BF16 || w2.dtype != DType::BF16 ||
        out1.dtype != DType::BF16 || out2.dtype != DType::BF16) {
        throw std::invalid_argument("rmsnorm_dual: all tensors must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm_dual: eps must be positive and finite");
    }
    const std::int32_t h = x.ne[0];
    const std::int32_t t = x.ne[1];
    if (t == 0) { return; }
    if (h <= 0 || (h & 7) != 0 || h > 4096 || !x.is_contiguous() || !w1.is_contiguous() ||
        !w2.is_contiguous() || !out1.is_contiguous() || !out2.is_contiguous() ||
        w1.ne[0] != h || w2.ne[0] != h || out1.ne[0] != h || out1.ne[1] != t ||
        out2.ne[0] != h || out2.ne[1] != t) {
        throw std::invalid_argument("rmsnorm_dual: invalid tensor shapes or contiguity");
    }
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(x.data) | reinterpret_cast<std::uintptr_t>(w1.data) |
        reinterpret_cast<std::uintptr_t>(w2.data) | reinterpret_cast<std::uintptr_t>(out1.data) |
        reinterpret_cast<std::uintptr_t>(out2.data);
    if ((align_mask & 15U) != 0U) {
        rmsnorm(x, w1, eps, false, out1, stream);
        rmsnorm(x, w2, eps, false, out2, stream);
        return;
    }
    detail::rmsnorm_dual_launch(x, w1, w2, eps, out1, out2, stream);
}

void mtp_embed_dual_rmsnorm_concat(const Tensor& tokens, const Tensor& embedding_table,
                                   const Tensor& prev_hiddens, const Tensor& emb_norm_weight,
                                   const Tensor& hid_norm_weight, float eps, Tensor& cat_out,
                                   cudaStream_t stream) {
    if (tokens.dtype != DType::I32 || embedding_table.dtype != DType::BF16 ||
        prev_hiddens.dtype != DType::BF16 || emb_norm_weight.dtype != DType::BF16 ||
        hid_norm_weight.dtype != DType::BF16 || cat_out.dtype != DType::BF16) {
        throw std::invalid_argument("mtp_embed_dual_rmsnorm_concat: invalid dtypes");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("mtp_embed_dual_rmsnorm_concat: eps must be positive and finite");
    }
    const std::int32_t h = prev_hiddens.ne[0];
    const std::int32_t t = prev_hiddens.ne[1];
    if (t == 0) { return; }
    if (h <= 0 || (h & 7) != 0 || h > 4096 || tokens.ne[0] != t || embedding_table.ne[0] != h ||
        embedding_table.ne[1] <= 0 || emb_norm_weight.ne[0] != h || hid_norm_weight.ne[0] != h ||
        cat_out.ne[0] != 2 * h || cat_out.ne[1] != t || !tokens.is_contiguous() ||
        !embedding_table.is_contiguous() || !prev_hiddens.is_contiguous() ||
        !emb_norm_weight.is_contiguous() || !hid_norm_weight.is_contiguous() ||
        !cat_out.is_contiguous()) {
        throw std::invalid_argument("mtp_embed_dual_rmsnorm_concat: invalid shapes or contiguity");
    }
    detail::mtp_embed_dual_rmsnorm_concat_launch(tokens, embedding_table, prev_hiddens,
                                                 emb_norm_weight, hid_norm_weight, eps, cat_out,
                                                 stream);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                   DeviceExecutionView execution) {
    gated_rmsnorm(x, weight, z, RmsGate::Silu, eps, out, execution);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, RmsGate gate, float eps,
                   Tensor& out, DeviceExecutionView execution) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_rmsnorm: positive multiprocessor count required");
    }
    rmsnorm_impl(x, weight, eps, false, &z, gate == RmsGate::Sigmoid, out, execution.multiprocessor_count,
                 execution.stream);
}

} // namespace infernix::ops
