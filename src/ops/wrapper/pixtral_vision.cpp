#include "infernix/ops/pixtral_vision.h"

#include "ops/launcher/pixtral_vision.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void pixtral_rope_2d(Tensor& q, Tensor& k, std::int32_t height, std::int32_t width, float theta,
                     cudaStream_t stream) {
    if (q.data == nullptr || k.data == nullptr || q.dtype != DType::BF16 ||
        k.dtype != DType::BF16 || !q.is_contiguous() || !k.is_contiguous()) {
        throw std::invalid_argument("pixtral_rope_2d: q and k must be contiguous BF16");
    }
    if (height <= 0 || width <= 0 || q.ne[0] <= 0 || q.ne[0] % 4 != 0 || q.ne[0] > 128 ||
        q.ne[1] <= 0 || q.ne[2] != height * width || q.ne[3] != 1) {
        throw std::invalid_argument("pixtral_rope_2d: invalid q shape");
    }
    if (k.ne[0] != q.ne[0] || k.ne[1] != q.ne[1] || k.ne[2] != q.ne[2] || k.ne[3] != 1) {
        throw std::invalid_argument("pixtral_rope_2d: k shape must match q");
    }
    if (!(theta > 0.0F) || !std::isfinite(theta)) {
        throw std::invalid_argument("pixtral_rope_2d: theta must be finite and positive");
    }
    detail::pixtral_rope_2d_launch(q, k, height, width, theta, stream);
}

void pixtral_patch_merge_unfold(const Tensor& x, Tensor& out, std::int32_t height,
                                std::int32_t width, std::int32_t merge_size, cudaStream_t stream) {
    if (x.data == nullptr || out.data == nullptr || x.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || !x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("pixtral_patch_merge_unfold: x and out must be contiguous BF16");
    }
    if (x.data == out.data) {
        throw std::invalid_argument("pixtral_patch_merge_unfold: x and out must not alias");
    }
    if (height <= 0 || width <= 0 || merge_size <= 0 || (height % merge_size) != 0 ||
        (width % merge_size) != 0 || x.ne[0] <= 0 || x.ne[1] != height * width || x.ne[2] != 1 ||
        x.ne[3] != 1) {
        throw std::invalid_argument("pixtral_patch_merge_unfold: invalid x shape or grid");
    }
    const std::int32_t m2       = merge_size * merge_size;
    const std::int32_t expected = (height / merge_size) * (width / merge_size);
    if (out.ne[0] != x.ne[0] * m2 || out.ne[1] != expected || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("pixtral_patch_merge_unfold: invalid out shape");
    }
    detail::pixtral_patch_merge_unfold_launch(x, out, height, width, merge_size, stream);
}

} // namespace infernix::ops
