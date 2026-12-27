// NemoChonk Pixtral + Mistral3 patch_merge vision tower execution.

#include "models/nemochonk/execution/vision_tower.h"

#include "core/device.h"
#include "infernix/ops/gelu.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/pixtral_vision.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::nemochonk::execution {
namespace {

constexpr std::int32_t kFfnChunk = 2048;

void run_linear(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& arena,
                cudaStream_t stream) {
    ops::linear(x, p.weight, out, p.policy, arena, stream);
}

} // namespace

std::size_t vision_step_blocks(std::int32_t num_patches) noexcept {
    // Match upstream Mistral 5 Nano step scaling: 1 block at max 110x110 (12,100 patches),
    // proportionally more blocks for smaller images so each step bounds active decode latency.
    constexpr double kH    = 1024.0;
    const auto work        = [&](double p) { return p * (p + 6.5 * kH); };
    const double patches   = static_cast<double>(std::max<std::int32_t>(num_patches, 1));
    const double blocks    = std::max(1.0, work(4.0 * 55.0 * 55.0) / work(patches));
    return static_cast<std::size_t>(std::min(blocks, 30.0));
}

std::uint64_t vision_workspace_bytes(const Config& config, std::int32_t max_patches) {
    if (!config.vision.has_value() || max_patches <= 0) { return 0; }
    const VisionConfig& v    = *config.vision;
    const std::uint64_t np   = static_cast<std::uint64_t>(max_patches);
    const std::uint64_t m    = v.spatial_merge_size;
    const std::uint64_t m2   = m * m;
    const std::uint64_t nm   = (np + m2 - 1) / m2;
    const std::uint64_t hv   = v.hidden_size;
    const std::uint64_t iv   = v.intermediate_size;
    const std::uint64_t oh   = v.out_hidden_size;
    const std::uint64_t pf   = static_cast<std::uint64_t>(v.num_channels) * v.patch_size * v.patch_size;
    const std::uint64_t ffn_n = std::min<std::uint64_t>(np, kFfnChunk);

    const std::uint64_t base      = 2ULL * hv * np * 2ULL;                                    // x + h
    const std::uint64_t patch_pk  = pf * np * 2ULL;                                           // patches_dev
    const std::uint64_t attn_pk   = 3ULL * hv * np * 2ULL;                                    // q + k + v
    const std::uint64_t ffn_pk    = (3ULL * iv + hv) * ffn_n * 2ULL;                          // gate+up+mid+down
    const std::uint64_t proj_pk   = (hv * m2 + hv + oh) * nm * 2ULL;                          // merged+m_out+a_mid
    const std::uint64_t linear_ws = 32ULL << 20;                                              // linear scratch margin
    return base + std::max({patch_pk, attn_pk, ffn_pk, proj_pk}) + linear_ws;
}

bool encode_vision_image_step(const Parameters& params, const Config& config,
                              const VisionImageInput& image, Tensor& out, WorkspaceArena& arena,
                              VisionStepProgress& progress, std::size_t max_layers,
                              cudaStream_t stream) {
    if (!params.vision.has_value() || !config.vision.has_value()) {
        throw std::logic_error("nemochonk vision: vision parameters are not loaded");
    }
    if (max_layers == 0) {
        throw std::invalid_argument("nemochonk vision: max_layers must be positive");
    }
    const VisionConfig& vc     = *config.vision;
    const VisionParameters& vp = *params.vision;
    const std::int32_t hp      = image.patch_height;
    const std::int32_t wp      = image.patch_width;
    const std::int32_t m       = static_cast<std::int32_t>(vc.spatial_merge_size);
    const std::int32_t m2      = m * m;
    if (hp <= 0 || wp <= 0 || (hp % m) != 0 || (wp % m) != 0) {
        throw std::invalid_argument("nemochonk vision: invalid patch grid dimensions");
    }
    const std::int32_t np         = hp * wp;
    const std::int32_t hm         = hp / m;
    const std::int32_t wm         = wp / m;
    const std::int32_t nm         = hm * wm;
    const std::int32_t hv         = static_cast<std::int32_t>(vc.hidden_size);
    const std::int32_t iv         = static_cast<std::int32_t>(vc.intermediate_size);
    const std::int32_t heads      = static_cast<std::int32_t>(vc.num_attention_heads);
    const std::int32_t head_dim   = hv / heads;
    const std::int32_t out_h      = static_cast<std::int32_t>(vc.out_hidden_size);
    const std::int32_t patch_feat = static_cast<std::int32_t>(vc.num_channels * vc.patch_size * vc.patch_size);
    if (image.patches.size() != static_cast<std::size_t>(patch_feat) * static_cast<std::size_t>(np)) {
        throw std::invalid_argument("nemochonk vision: patch buffer size does not match grid");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || !out.is_contiguous() ||
        out.ne[0] != out_h || out.ne[1] != nm) {
        throw std::invalid_argument("nemochonk vision: invalid output embedding tensor");
    }

    const std::size_t total_layers = vp.layers.size();
    const std::size_t first        = progress.layers_done;
    const std::size_t end          = std::min(total_layers, first + max_layers);

    auto scope = arena.scope();
    Tensor x   = arena.alloc(DType::BF16, {hv, np});
    Tensor h   = arena.alloc(DType::BF16, {hv, np});

    // 1. Patch convolution + pre-norm on step 0, or restore saved hidden state on subsequent steps.
    if (first == 0) {
        {
            auto pscope        = arena.scope();
            Tensor patches_dev = arena.alloc(DType::BF16, {patch_feat, np});
            CUDA_CHECK(cudaMemcpyAsync(patches_dev.data, image.patches.data(), patches_dev.bytes(),
                                       cudaMemcpyHostToDevice, stream));
            run_linear(patches_dev, vp.patch_conv, h, arena, stream);
        }
        ops::rmsnorm(h, vp.ln_pre, 1.0e-5F, false, x, stream);
    } else {
        if (!progress.saved_x || progress.saved_x->size() != x.bytes()) {
            throw std::logic_error("nemochonk vision: missing saved hidden state for step");
        }
        CUDA_CHECK(cudaMemcpyAsync(x.data, progress.saved_x->data(), x.bytes(),
                                   cudaMemcpyHostToDevice, stream));
    }

    // 2. Pixtral Transformer layers [first, end).
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    const ops::AttentionHeadGeometry geom{head_dim, heads, heads};
    for (std::size_t li = first; li < end; ++li) {
        const VisionLayerParameters& l = vp.layers[li];
        // Self-attention branch
        {
            auto ascope = arena.scope();
            ops::rmsnorm(x, l.attention_norm, 1.0e-5F, false, h, stream);
            Tensor q = arena.alloc(DType::BF16, {hv, np});
            Tensor k = arena.alloc(DType::BF16, {hv, np});
            Tensor v = arena.alloc(DType::BF16, {hv, np});
            run_linear(h, l.attention_wq, q, arena, stream);
            run_linear(h, l.attention_wk, k, arena, stream);
            run_linear(h, l.attention_wv, v, arena, stream);
            Tensor q3 = q.view({head_dim, heads, np});
            Tensor k3 = k.view({head_dim, heads, np});
            Tensor v3 = v.view({head_dim, heads, np});
            ops::pixtral_rope_2d(q3, k3, hp, wp, vc.rope_theta, stream);
            Tensor att3 = h.view({head_dim, heads, np});
            ops::softmax_attention(q3, k3, v3, geom, attn_scale, arena, att3, stream);
            // Reuse q buffer for wo projection output [hv, np].
            run_linear(h, l.attention_wo, q, arena, stream);
            ops::residual_add(q, x, stream);
        }
        // SwiGLU FFN branch (chunked to keep peak scratch bounded at max 1540x1540 resolution)
        {
            ops::rmsnorm(x, l.ffn_norm, 1.0e-5F, false, h, stream);
            for (std::int32_t off = 0; off < np; off += kFfnChunk) {
                auto fscope            = arena.scope();
                const std::int32_t len = std::min(kFfnChunk, np - off);
                Tensor hc              = h.slice(1, off, len);
                Tensor xc              = x.slice(1, off, len);
                Tensor gate            = arena.alloc(DType::BF16, {iv, len});
                Tensor up              = arena.alloc(DType::BF16, {iv, len});
                Tensor mid             = arena.alloc(DType::BF16, {iv, len});
                Tensor down            = arena.alloc(DType::BF16, {hv, len});
                run_linear(hc, l.feed_forward_w1, gate, arena, stream);
                run_linear(hc, l.feed_forward_w3, up, arena, stream);
                ops::silu_mul(gate, up, mid, stream);
                run_linear(mid, l.feed_forward_w2, down, arena, stream);
                ops::residual_add(down, xc, stream);
            }
        }
    }

    progress.layers_done = end;
    if (end < total_layers) {
        if (!progress.saved_x || progress.saved_x->size() != x.bytes()) {
            progress.saved_x.emplace(x.bytes());
        }
        CUDA_CHECK(cudaMemcpyAsync(progress.saved_x->data(), x.data, x.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        return false;
    }

    // 3. Multimodal projector: pre_mm_projector_norm -> channel-outer 2x2 F.unfold ->
    //    patch_merger -> adapter_in -> GELU -> adapter_out.
    {
        auto pscope = arena.scope();
        if (vc.pre_mm_projector_norm) {
            ops::rmsnorm(x, vp.pre_mm_projector_norm, config.text.rms_norm_eps, false, h, stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h.data, x.data, x.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
        Tensor merged = arena.alloc(DType::BF16, {hv * m2, nm});
        ops::pixtral_patch_merge_unfold(h, merged, hp, wp, m, stream);
        Tensor m_out = arena.alloc(DType::BF16, {hv, nm});
        run_linear(merged, vp.patch_merger, m_out, arena, stream);
        Tensor a_mid = arena.alloc(DType::BF16, {out_h, nm});
        run_linear(m_out, vp.adapter_in, a_mid, arena, stream);
        ops::gelu(a_mid, vc.gelu_tanh_approximate ? ops::GeluMode::Tanh : ops::GeluMode::Exact,
                  stream);
        run_linear(a_mid, vp.adapter_out, out, arena, stream);
    }
    progress = {};
    return true;
}

void encode_vision_image(const Parameters& params, const Config& config,
                         const VisionImageInput& image, Tensor& out, WorkspaceArena& arena,
                         cudaStream_t stream) {
    if (!params.vision.has_value()) {
        throw std::logic_error("nemochonk vision: vision parameters are not loaded");
    }
    VisionStepProgress whole;
    (void)encode_vision_image_step(params, config, image, out, arena, whole,
                                   std::max<std::size_t>(1U, params.vision->layers.size()), stream);
}

} // namespace infernix::models::nemochonk::execution
