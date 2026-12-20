// infernix::ops - NemoChonk wide-residual wrapper: validation and launcher dispatch.
#include "infernix/ops/wide_residual.h"

#include "ops/launcher/wide_residual.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void wide_residual_read(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                        float eps, std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_read: streams_count must be in [1, 8]");
    }
    const Tensor* const bf16[4] = {&streams, &read_logit, &weight, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_read: all operands must be contiguous BF16");
        }
    }
    if (streams.ne[1] != streams_count || streams.ne[2] <= 0 || streams.ne[0] <= 0 ||
        out.ne[0] != streams.ne[0] || out.ne[1] != streams.ne[2] || out.ne[2] != 1 ||
        weight.ne[0] != streams.ne[0] || weight.ne[1] != 1 || read_logit.ne[0] != streams_count ||
        read_logit.ne[1] != 1) {
        throw std::invalid_argument("wide_residual_read: expected streams [H,S,T], read_logit [S], weight [H], out [H,T]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_read: eps must be positive and finite");
    }
    detail::wide_residual_read_launch(streams, read_logit, weight, eps, streams_count, out, stream);
}

void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                         const Tensor& retention_logit, float max_forget,
                         std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_write: streams_count must be in [1, 8]");
    }
    const Tensor* const bf16[5] = {&streams, &update, &write_logit, &retention_logit, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_write: all operands must be contiguous BF16");
        }
    }
    if (streams.ne[1] != streams_count || streams.ne[2] <= 0 || streams.ne[0] <= 0 ||
        out.ne[0] != streams.ne[0] || out.ne[1] != streams_count || out.ne[2] != streams.ne[2] ||
        update.ne[0] != streams.ne[0] || update.ne[1] != streams.ne[2] || update.ne[2] != 1 ||
        write_logit.ne[0] != streams_count || write_logit.ne[1] != 1 ||
        retention_logit.ne[0] != streams_count || retention_logit.ne[1] != 1) {
        throw std::invalid_argument("wide_residual_write: expected streams/out [H,S,T], update [H,T], logits [S]");
    }
    if (!(max_forget > 0.0F) || !std::isfinite(max_forget)) {
        throw std::invalid_argument("wide_residual_write: max_forget must be positive and finite");
    }
    detail::wide_residual_write_launch(streams, update, write_logit, retention_logit, max_forget,
                                       streams_count, out, stream);
}

void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& write_logit, const Tensor& retention_logit,
                              float max_forget, const Tensor& read_logit, const Tensor& weight,
                              float eps, std::int32_t streams_count, Tensor& streams_out,
                              Tensor& read_out, cudaStream_t stream) {
    wide_residual_write_read2(streams, update, write_logit, retention_logit, max_forget, read_logit,
                              weight, nullptr, nullptr, eps, streams_count, &streams_out, read_out,
                              nullptr, stream);
}

void wide_residual_expand_read2(const Tensor& emb, const Tensor& read_logit1,
                                const Tensor& weight1, const Tensor* read_logit2,
                                const Tensor* weight2, float eps, std::int32_t streams_count,
                                Tensor& streams_out, Tensor& read_out1, Tensor* read_out2,
                                cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_expand_read2: streams_count must be in [1, 8]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_expand_read2: eps must be positive and finite");
    }
    const bool has2 = (read_out2 != nullptr);
    if (has2 != (read_logit2 != nullptr) || has2 != (weight2 != nullptr)) {
        throw std::invalid_argument("wide_residual_expand_read2: read2 operands must all be set or null");
    }
    const Tensor* const req[5] = {&emb, &read_logit1, &weight1, &streams_out, &read_out1};
    for (const Tensor* t : req) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_expand_read2: all operands must be contiguous BF16");
        }
    }
    const std::int32_t h      = emb.ne[0];
    const std::int32_t tokens = emb.ne[1];
    if (h <= 0 || tokens <= 0 || emb.ne[2] != 1 || streams_out.ne[0] != h ||
        streams_out.ne[1] != streams_count || streams_out.ne[2] != tokens ||
        read_out1.ne[0] != h || read_out1.ne[1] != tokens || read_out1.ne[2] != 1 ||
        weight1.ne[0] != h || weight1.ne[1] != 1 || read_logit1.ne[0] != streams_count ||
        read_logit1.ne[1] != 1) {
        throw std::invalid_argument("wide_residual_expand_read2: invalid shapes");
    }
    if (has2) {
        for (const Tensor* t : {read_logit2, weight2, static_cast<const Tensor*>(read_out2)}) {
            if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
                throw std::invalid_argument("wide_residual_expand_read2: read2 must be contiguous BF16");
            }
        }
        if (read_out2->ne[0] != h || read_out2->ne[1] != tokens || read_out2->ne[2] != 1 ||
            weight2->ne[0] != h || weight2->ne[1] != 1 || read_logit2->ne[0] != streams_count ||
            read_logit2->ne[1] != 1) {
            throw std::invalid_argument("wide_residual_expand_read2: invalid read2 shapes");
        }
    }
    detail::wide_residual_expand_read2_launch(emb, read_logit1, weight1, read_logit2, weight2, eps,
                                              streams_count, streams_out, read_out1, read_out2,
                                              stream);
}

void wide_residual_write_read2(const Tensor& streams, const Tensor& update,
                               const Tensor& write_logit, const Tensor& retention_logit,
                               float max_forget, const Tensor& read_logit1, const Tensor& weight1,
                               const Tensor* read_logit2, const Tensor* weight2, float eps,
                               std::int32_t streams_count, Tensor* streams_out, Tensor& read_out1,
                               Tensor* read_out2, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_write_read2: streams_count must be in [1, 8]");
    }
    if (!(max_forget > 0.0F) || !std::isfinite(max_forget) || !(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_write_read2: max_forget and eps must be positive and finite");
    }
    const bool has2 = (read_out2 != nullptr);
    if (has2 != (read_logit2 != nullptr) || has2 != (weight2 != nullptr)) {
        throw std::invalid_argument("wide_residual_write_read2: read2 operands must all be set or null");
    }
    const Tensor* const req[7] = {&streams, &update, &write_logit, &retention_logit,
                                  &read_logit1, &weight1, &read_out1};
    for (const Tensor* t : req) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_write_read2: operands must be contiguous BF16");
        }
    }
    const std::int32_t h      = streams.ne[0];
    const std::int32_t tokens = streams.ne[2];
    if (h <= 0 || tokens <= 0 || streams.ne[1] != streams_count || update.ne[0] != h ||
        update.ne[1] != tokens || update.ne[2] != 1 || read_out1.ne[0] != h ||
        read_out1.ne[1] != tokens || read_out1.ne[2] != 1 || weight1.ne[0] != h ||
        weight1.ne[1] != 1 || write_logit.ne[0] != streams_count ||
        retention_logit.ne[0] != streams_count || read_logit1.ne[0] != streams_count) {
        throw std::invalid_argument("wide_residual_write_read2: invalid shapes");
    }
    if (streams_out != nullptr) {
        if (streams_out->data == nullptr || streams_out->dtype != DType::BF16 ||
            !streams_out->is_contiguous() || streams_out->ne[0] != h ||
            streams_out->ne[1] != streams_count || streams_out->ne[2] != tokens) {
            throw std::invalid_argument("wide_residual_write_read2: invalid streams_out");
        }
    }
    if (has2) {
        for (const Tensor* t : {read_logit2, weight2, static_cast<const Tensor*>(read_out2)}) {
            if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
                throw std::invalid_argument("wide_residual_write_read2: read2 must be contiguous BF16");
            }
        }
        if (read_out2->ne[0] != h || read_out2->ne[1] != tokens || read_out2->ne[2] != 1 ||
            weight2->ne[0] != h || weight2->ne[1] != 1 || read_logit2->ne[0] != streams_count) {
            throw std::invalid_argument("wide_residual_write_read2: invalid read2 shapes");
        }
    }
    detail::wide_residual_write_read2_launch(streams, update, write_logit, retention_logit,
                                             max_forget, read_logit1, weight1, read_logit2, weight2,
                                             eps, streams_count, streams_out, read_out1, read_out2,
                                             stream);
}

void wide_residual_expand_read2_i8(const Tensor& emb, const Tensor& read_logit1,
                                   const Tensor& weight1, const Tensor* read_logit2,
                                   const Tensor* weight2, float eps, std::int32_t streams_count,
                                   Tensor& streams_i8_out, Tensor& scales_out, Tensor& read_out1,
                                   Tensor* read_out2, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8 || emb.ne[0] != 3072 || emb.ne[1] <= 0) {
        throw std::invalid_argument("wide_residual_expand_read2_i8: requires H=3072, S in [1, 8]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_expand_read2_i8: eps must be positive and finite");
    }
    const bool has2 = (read_out2 != nullptr);
    if (has2 != (read_logit2 != nullptr) || has2 != (weight2 != nullptr)) {
        throw std::invalid_argument("wide_residual_expand_read2_i8: read2 operands mismatch");
    }
    const std::int32_t tokens = emb.ne[1];
    if (streams_i8_out.data == nullptr || streams_i8_out.dtype != DType::I8 ||
        !streams_i8_out.is_contiguous() || streams_i8_out.ne[0] != 3072 ||
        streams_i8_out.ne[1] != streams_count || streams_i8_out.ne[2] != tokens ||
        scales_out.data == nullptr || scales_out.dtype != DType::FP32 ||
        !scales_out.is_contiguous() || scales_out.ne[0] != 24 ||
        scales_out.ne[1] != streams_count || scales_out.ne[2] != tokens) {
        throw std::invalid_argument("wide_residual_expand_read2_i8: invalid I8 output tensors");
    }
    detail::wide_residual_expand_read2_i8_launch(emb, read_logit1, weight1, read_logit2, weight2,
                                                 eps, streams_count, streams_i8_out, scales_out,
                                                 read_out1, read_out2, stream);
}

void wide_residual_write_read2_i8(const Tensor& streams_i8, const Tensor& scales,
                                  const Tensor& update, const Tensor& write_logit,
                                  const Tensor& retention_logit, float max_forget,
                                  const Tensor& read_logit1, const Tensor& weight1,
                                  const Tensor* read_logit2, const Tensor* weight2, float eps,
                                  std::int32_t streams_count, Tensor* streams_i8_out,
                                  Tensor* scales_out, Tensor& read_out1, Tensor* read_out2,
                                  cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8 || streams_i8.ne[0] != 3072 ||
        streams_i8.ne[1] != streams_count || streams_i8.ne[2] <= 0) {
        throw std::invalid_argument("wide_residual_write_read2_i8: requires H=3072, S in [1, 8]");
    }
    if (!(max_forget > 0.0F) || !std::isfinite(max_forget) || !(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_write_read2_i8: max_forget/eps invalid");
    }
    if ((streams_i8_out != nullptr) != (scales_out != nullptr)) {
        throw std::invalid_argument("wide_residual_write_read2_i8: streams_i8_out/scales_out mismatch");
    }
    const bool has2 = (read_out2 != nullptr);
    if (has2 != (read_logit2 != nullptr) || has2 != (weight2 != nullptr)) {
        throw std::invalid_argument("wide_residual_write_read2_i8: read2 operands mismatch");
    }
    const std::int32_t tokens = streams_i8.ne[2];
    if (streams_i8.data == nullptr || streams_i8.dtype != DType::I8 ||
        !streams_i8.is_contiguous() || scales.data == nullptr || scales.dtype != DType::FP32 ||
        !scales.is_contiguous() || scales.ne[0] != 24 || scales.ne[1] != streams_count ||
        scales.ne[2] != tokens) {
        throw std::invalid_argument("wide_residual_write_read2_i8: invalid I8 inputs");
    }
    if (streams_i8_out != nullptr) {
        if (streams_i8_out->data == nullptr || streams_i8_out->dtype != DType::I8 ||
            !streams_i8_out->is_contiguous() || streams_i8_out->ne[0] != 3072 ||
            streams_i8_out->ne[1] != streams_count || streams_i8_out->ne[2] != tokens ||
            scales_out->data == nullptr || scales_out->dtype != DType::FP32 ||
            !scales_out->is_contiguous() || scales_out->ne[0] != 24 ||
            scales_out->ne[1] != streams_count || scales_out->ne[2] != tokens) {
            throw std::invalid_argument("wide_residual_write_read2_i8: invalid I8 outputs");
        }
    }
    detail::wide_residual_write_read2_i8_launch(streams_i8, scales, update, write_logit,
                                                retention_logit, max_forget, read_logit1, weight1,
                                                read_logit2, weight2, eps, streams_count,
                                                streams_i8_out, scales_out, read_out1, read_out2,
                                                stream);
}

} // namespace infernix::ops
