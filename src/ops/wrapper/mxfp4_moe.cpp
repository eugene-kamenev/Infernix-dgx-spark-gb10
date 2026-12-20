// infernix::ops - one-token NemoChonk latent MoE wrapper: validation and launcher dispatch.
#include "infernix/ops/mxfp4_moe.h"

#include "ops/launcher/mxfp4_moe.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void mxfp4_moe_batch(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                     std::int32_t experts, std::int32_t topk, std::int32_t latent,
                     std::int32_t inter, float clamp_scale, Tensor& act, Tensor& part, Tensor& acc,
                     cudaStream_t stream, WorkspaceArena* workspace, bool allow_draft_prune,
                     std::uint32_t base_token_mask, float route_scale) {
    const std::int32_t tokens = x.ne[1];
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != latent ||
        tokens <= 0) {
        throw std::invalid_argument("mxfp4_moe_batch: x must be contiguous BF16 [latent, tokens]");
    }
    if (idx.data == nullptr || idx.dtype != DType::I32 || !idx.is_contiguous() ||
        idx.ne[0] != topk || idx.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_batch: idx must be contiguous I32 [topk, tokens]");
    }
    if (wt.data == nullptr || wt.dtype != DType::FP32 || !wt.is_contiguous() ||
        wt.ne[0] != topk || wt.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_batch: wt must be contiguous FP32 [topk, tokens]");
    }
    if (table.data == nullptr || table.dtype != DType::I64 || !table.is_contiguous() ||
        table.ne[0] != experts * 4) {
        throw std::invalid_argument("mxfp4_moe_batch: table must be I64 [experts * 4]");
    }
    if (experts <= 0 || topk <= 0 || topk > experts || latent <= 0 || inter <= 0 ||
        latent % 32 != 0 || inter % 32 != 0 || !(clamp_scale > 0.0F) || !std::isfinite(clamp_scale)) {
        throw std::invalid_argument("mxfp4_moe_batch: invalid dimensions or clamp_scale");
    }
    if (act.data == nullptr || act.dtype != DType::BF16 || !act.is_contiguous() ||
        act.ne[0] != inter || act.ne[1] != topk * tokens) {
        throw std::invalid_argument("mxfp4_moe_batch: act must be contiguous BF16 [inter, topk * tokens]");
    }
    if (part.data == nullptr || part.dtype != DType::BF16 || !part.is_contiguous() ||
        part.ne[0] != latent || part.ne[1] != topk * tokens) {
        throw std::invalid_argument("mxfp4_moe_batch: part must be contiguous BF16 [latent, topk * tokens]");
    }
    if (acc.data == nullptr || acc.dtype != DType::FP32 || !acc.is_contiguous() ||
        acc.ne[0] != latent || acc.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_batch: acc must be contiguous FP32 [latent, tokens]");
    }
    detail::mxfp4_moe_batch_launch(x, idx, wt, table, experts, topk, latent, inter, clamp_scale, act,
                                   part, acc, stream, workspace, allow_draft_prune, base_token_mask,
                                   route_scale);
}

void mxfp4_moe_prefill(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                       std::int32_t experts, std::int32_t topk, std::int32_t latent,
                       std::int32_t inter, float clamp_scale, WorkspaceArena& arena, Tensor& acc,
                       cudaStream_t stream, bool allow_a4) {
    const std::int32_t tokens = x.ne[1];
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != latent ||
        tokens <= 0) {
        throw std::invalid_argument("mxfp4_moe_prefill: x must be contiguous BF16 [latent, tokens]");
    }
    if (idx.data == nullptr || idx.dtype != DType::I32 || !idx.is_contiguous() ||
        idx.ne[0] != topk || idx.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_prefill: idx must be contiguous I32 [topk, tokens]");
    }
    if (wt.data == nullptr || wt.dtype != DType::FP32 || !wt.is_contiguous() ||
        wt.ne[0] != topk || wt.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_prefill: wt must be contiguous FP32 [topk, tokens]");
    }
    if (table.data == nullptr || table.dtype != DType::I64 || !table.is_contiguous() ||
        table.ne[0] != experts * 4) {
        throw std::invalid_argument("mxfp4_moe_prefill: table must be I64 [experts * 4]");
    }
    if (experts <= 0 || experts > 1024 || topk <= 0 || topk > experts || latent <= 0 || inter <= 0 ||
        latent % 32 != 0 || inter % 32 != 0 || !(clamp_scale > 0.0F) || !std::isfinite(clamp_scale)) {
        throw std::invalid_argument("mxfp4_moe_prefill: invalid dimensions or clamp_scale");
    }
    if (acc.data == nullptr || acc.dtype != DType::FP32 || !acc.is_contiguous() ||
        acc.ne[0] != latent || acc.ne[1] != tokens) {
        throw std::invalid_argument("mxfp4_moe_prefill: acc must be contiguous FP32 [latent, tokens]");
    }
    detail::mxfp4_moe_prefill_launch(x, idx, wt, table, experts, topk, latent, inter, clamp_scale,
                                     arena, acc, stream, allow_a4);
}

void mxfp4_moe_token(const Tensor& x, const Tensor& idx, const Tensor& wt, const Tensor& table,
                     std::int32_t experts, std::int32_t topk, std::int32_t latent,
                     std::int32_t inter, float clamp_scale, Tensor& act, Tensor& part, Tensor& acc,
                     cudaStream_t stream) {
    mxfp4_moe_batch(x, idx, wt, table, experts, topk, latent, inter, clamp_scale, act, part, acc,
                    stream);
}

} // namespace infernix::ops
