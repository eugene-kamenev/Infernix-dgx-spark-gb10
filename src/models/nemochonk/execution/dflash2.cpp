#include "models/nemochonk/execution/dflash2.h"

#include "core/nvtx.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rmsnorm_pack_tail.h"
#include "infernix/ops/rmsnorm_rope.h"
#include "infernix/ops/tiered_lm_head.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/sliding_window_attention.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/top_logprobs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::nemochonk::execution {
namespace {

constexpr std::int32_t kCandidates = ops::kSparseSpeculativeCandidates; // 16

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }
std::size_t align256(std::size_t v) { return (v + 255U) & ~std::size_t{255U}; }

std::uint32_t layer_capacity(const DFlash2Config& config, std::size_t l,
                             std::uint32_t max_context) {
    return config.layer_is_sliding[l] ? config.window : max_context;
}

std::uint32_t layer_padded_capacity(std::uint32_t cap) { return (cap + 31U) & ~std::uint32_t{31U}; }

// Optional 0-TV lossless proposal-temperature cap (T_draft = min(T_target, cap)): defaults to 0.0
// (exact matched T_draft = T_target minimizes TV(p, q) and adds +4.5 tok/s on llama-benchy at
// T=1.0, min_p=0.005); set INFERNIX_DRAFT_TEMP_CAP=0.5 to sharpen draft proposals.
float draft_temp_cap() {
    static const float cap = []() {
        const char* raw = std::getenv("INFERNIX_DRAFT_TEMP_CAP");
        if (raw == nullptr || *raw == '\0') { return 0.0F; }
        char* end       = nullptr;
        const float val = std::strtof(raw, &end);
        if (end == raw || !std::isfinite(val)) { return 0.0F; }
        return val > 0.0F ? val : 0.0F;
    }();
    return cap;
}

// On-policy codebook-norm-ordered draft shortlist: scans only the leading priority-ordered rows
// of `output_head_tiered` during draft proposals (default 65536 = 24 MiB L2-resident on GB10,
// covering 100% of special/byte tokens + all ~47K trained codebook tokens with 0 extra VRAM and
// 100% lossless full-vocab target verification). Set INFERNIX_DFLASH_DRAFT_SHORTLIST=0 for full.
std::int32_t dflash_draft_shortlist_rows(bool ordered) {
    static const std::int32_t env_override = []() -> std::int32_t {
        const char* raw = std::getenv("INFERNIX_DFLASH_DRAFT_SHORTLIST");
        if (raw == nullptr || *raw == '\0') { return -1; }
        char* end         = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (end == raw || parsed < 0 || parsed > 1048576) { return -1; }
        return static_cast<std::int32_t>(parsed);
    }();
    if (env_override >= 0) { return env_override; }
    return ordered ? 65536 : 0;
}

void require_q8(const Weight& weight, const char* name) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument(std::string("NemoChonk DFlash2: ") + name +
                                    " must be q8_g32_fp16 (recipe nemochonk_dflash2, "
                                    "nemochonk_dflash2_nvfp4_mlp, or nemochonk_dflash2_nvfp4)");
    }
}

void require_q8_or_nvfp4(const Weight& weight, const char* name) {
    const bool nvfp4 = weight.qtype == QType::NVFP4 &&
                       weight.layout == QuantLayout::BlockScaleK16M128x4;
    if (!nvfp4) { require_q8(weight, name); }
}

void require_mlp(const Weight& gate_up, const Weight& down) {
    const bool nvfp4 = gate_up.qtype == QType::NVFP4 && down.qtype == QType::NVFP4 &&
                       gate_up.layout == QuantLayout::BlockScaleK16M128x4 &&
                       down.layout == QuantLayout::BlockScaleK16M128x4;
    if (!nvfp4) {
        require_q8(gate_up, "MLP gate/up projections");
        require_q8(down, "MLP down projection");
    }
}

} // namespace

std::size_t dflash2_kv_cache_bytes(const DFlash2Config& config, std::int32_t lanes,
                                   std::uint32_t max_context) {
    const std::size_t d  = config.attention.head_dim;
    const std::size_t hk = config.attention.kv_heads;
    std::size_t total    = 0;
    for (std::size_t l = 0; l < config.layers; ++l) {
        const std::size_t cap    = layer_padded_capacity(layer_capacity(config, l, max_context));
        const std::size_t plane  = align256(d * cap * hk * static_cast<std::size_t>(lanes) * 2U);
        total                   += 2U * plane; // BF16 K + FP16 V
    }
    return total;
}

std::vector<CyclicKVCacheLayerView>
dflash2_kv_cache_views(const DFlash2Config& config, std::int32_t lanes, std::uint32_t max_context,
                       std::uint8_t* base) {
    const std::int32_t d  = dim(config.attention.head_dim);
    const std::int32_t hk = dim(config.attention.kv_heads);
    std::vector<CyclicKVCacheLayerView> out;
    out.reserve(config.layers);
    std::size_t offset = 0;
    for (std::size_t l = 0; l < config.layers; ++l) {
        const std::uint32_t cap    = layer_capacity(config, l, max_context);
        const std::uint32_t padded = layer_padded_capacity(cap);
        const std::size_t plane =
            align256(static_cast<std::size_t>(d) * padded * static_cast<std::size_t>(hk) *
                     static_cast<std::size_t>(lanes) * 2U);
        CyclicKVCacheLayerView view;
        view.k               = Tensor(base + offset, DType::BF16, {d, dim(padded), hk, lanes});
        offset              += plane;
        view.v               = Tensor(base + offset, DType::FP16, {d, dim(padded), hk, lanes});
        offset              += plane;
        view.capacity        = cap;
        view.padded_capacity = padded;
        view.num_kv_heads    = config.attention.kv_heads;
        view.head_dim        = config.attention.head_dim;
        view.lane_capacity   = lanes;
        out.push_back(view);
    }
    return out;
}

std::size_t dflash2_sliding_kv_cache_bytes(const DFlash2Config& config, std::int32_t lanes) {
    const std::size_t d  = config.attention.head_dim;
    const std::size_t hk = config.attention.kv_heads;
    std::size_t total    = 0;
    for (std::size_t l = 0; l < config.layers; ++l) {
        if (!config.layer_is_sliding[l]) { continue; }
        const std::size_t cap   = layer_padded_capacity(config.window);
        const std::size_t plane = align256(d * cap * hk * static_cast<std::size_t>(lanes) * 2U);
        total += 2U * plane;
    }
    return total;
}

std::vector<CyclicKVCacheLayerView>
dflash2_sliding_kv_cache_views(const DFlash2Config& config, std::int32_t lanes,
                               std::uint8_t* base) {
    const std::int32_t d  = dim(config.attention.head_dim);
    const std::int32_t hk = dim(config.attention.kv_heads);
    std::vector<CyclicKVCacheLayerView> out;
    out.reserve(config.layers);
    std::size_t offset = 0;
    for (std::size_t l = 0; l < config.layers; ++l) {
        CyclicKVCacheLayerView view{};
        if (config.layer_is_sliding[l]) {
            const std::uint32_t cap    = config.window;
            const std::uint32_t padded = layer_padded_capacity(cap);
            const std::size_t plane =
                align256(static_cast<std::size_t>(d) * padded * static_cast<std::size_t>(hk) *
                         static_cast<std::size_t>(lanes) * 2U);
            view.k               = Tensor(base + offset, DType::BF16, {d, dim(padded), hk, lanes});
            offset              += plane;
            view.v               = Tensor(base + offset, DType::FP16, {d, dim(padded), hk, lanes});
            offset              += plane;
            view.capacity        = cap;
            view.padded_capacity = padded;
            view.num_kv_heads    = config.attention.kv_heads;
            view.head_dim        = config.attention.head_dim;
            view.lane_capacity   = lanes;
        }
        out.push_back(view);
    }
    return out;
}

DFlash2::DFlash2(const Parameters& parameters, const DFlash2Config& config, DeviceContext& device,
                 WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> kv_layers,
                 std::uint32_t max_context)
    : parameters_(parameters), p_(parameters.dflash2.value()), config_(config),
      text_(parameters.config().text), device_(device), work_(work), kv_(std::move(kv_layers)),
      max_context_(max_context) {
    if (kv_.size() != config_.layers || p_.layers.size() != config_.layers) {
        throw std::invalid_argument("NemoChonk DFlash2: one KV layer per drafter layer");
    }
    if (!ops::context_kv_materialize_layer_count(config_.layers) ||
        config_.attention.head_dim != 128 || config_.conv_group != 16 ||
        (config_.conv_kernel != 2 && config_.conv_kernel != 4) ||
        (config_.conv_kernel == 4 && text_.hidden_size != 3072) ||
        config_.selector_rank != 256 ||
        config_.selector_top_k < static_cast<std::uint32_t>(kCandidates) ||
        std::abs(config_.rms_norm_eps - 1e-6F) > 1e-9F) {
        throw std::invalid_argument(
            "NemoChonk DFlash2: drafter geometry is outside the registered fused Ops");
    }
    require_q8_or_nvfp4(p_.feature_projection.weight, "feature projection");
    for (const auto& layer : p_.layers) {
        require_q8_or_nvfp4(layer.query_key_value, "query/key/value projections");
        require_q8(layer.context_key.weight, "context key projection");
        require_q8(layer.context_value.weight, "context value projection");
        require_q8_or_nvfp4(layer.output.weight, "attention output projection");
        require_mlp(layer.gate_up.weight, layer.down.weight);
    }
}

void DFlash2::materialize(const DFlash2ContextCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(text_.hidden_size);
    const std::int32_t F = dim(config_.feature_width(text_.hidden_size));
    const std::int32_t W = call.features.ne[1];
    const std::int32_t B = call.features.ne[2];
    if (call.features.dtype != DType::BF16 || call.features.ne[0] != F || W <= 0 || B <= 0 ||
        call.max_count > static_cast<std::uint32_t>(W) || call.min_count > call.max_count) {
        throw std::invalid_argument("NemoChonk DFlash2: context call geometry is invalid");
    }
    if (call.max_count == 0) { return; }
    if (W > kMaxContextChunk) {
        throw std::invalid_argument(
            "NemoChonk DFlash2: materialize width exceeds 2048 (chunk prefill calls at <= 2048)");
    }
    const std::int32_t W_eff =
        (B == 1 && call.max_count < static_cast<std::uint32_t>(W))
            ? static_cast<std::int32_t>(call.max_count)
            : W;
    const nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                                  static_cast<std::uint64_t>(W_eff * B));
    auto scope       = work_.scope();
    Tensor projected = work_.alloc(DType::BF16, {H, W_eff * B});
    Tensor context   = work_.alloc(DType::BF16, {H, W_eff, B});
    Tensor flat      = context.view({H, W_eff * B});
    Tensor feat_in   = (W_eff == W) ? call.features.view({F, W * B})
                                    : call.features.view({F, W}).slice(1, 0, W_eff);
    Tensor pos_in    = (W_eff == W) ? call.positions : call.positions.slice(0, 0, W_eff);
    ops::linear(feat_in, p_.feature_projection.weight, projected,
                ops::LinearPolicy::A16Only, work_, s);
    ops::rmsnorm(projected, p_.context_norm, config_.rms_norm_eps, false, flat, s);
    std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeMaxLayers> layers{};
    for (std::size_t l = 0; l < config_.layers; ++l) {
        const auto& layer = p_.layers[l];
        layers[l]         = ops::ContextKVMaterializeLayerView{
            .key_weight      = layer.context_key.weight,
            .value_weight    = layer.context_value.weight,
            .key_norm_weight = layer.key_norm,
            .cache           = kv_[l],
            .apply_rope      = config_.layer_has_rope[l],
            .cyclic          = config_.layer_is_sliding[l],
        };
    }
    ops::context_kv_materialize(context, pos_in, call.counts, call.slots,
                                std::span(layers.data(), config_.layers), config_.rope_theta,
                                {call.min_count, call.max_count}, work_, s);
}

void DFlash2::head_candidates(const Tensor& hidden, Tensor& ids, Tensor& scores) {
    const cudaStream_t s       = device_.stream;
    const std::int32_t columns = hidden.ne[1];
    const std::int32_t vocab   = dim(text_.vocab_size);
    if (parameters_.output_head_tiered.has_value() && parameters_.output_head_tiered->valid() &&
        parameters_.output_head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const std::int32_t scan_rows =
            dflash_draft_shortlist_rows(parameters_.output_head_tiered->custom_ordered);
        for (std::int32_t c0 = 0; c0 < columns; c0 += ops::kScreenedHeadMaxColumns) {
            const std::int32_t chunk = std::min(ops::kScreenedHeadMaxColumns, columns - c0);
            Tensor h_slice           = hidden.slice(1, c0, chunk);
            Tensor id_slice          = ids.slice(1, c0, chunk);
            Tensor sc_slice          = scores.slice(1, c0, chunk);
            ops::tiered_lm_head_topk(h_slice, Tensor{}, parameters_.output_head.weight,
                                     *parameters_.output_head_tiered, id_slice, sc_slice, work_, s,
                                     scan_rows);
        }
        return;
    }
    auto scope          = work_.scope();
    const DType l_dtype = text_.head_fp32 ? DType::FP32 : DType::BF16;
    Tensor logits       = work_.alloc(l_dtype, {vocab, columns});
    ops::linear(hidden, parameters_.output_head.weight, logits, parameters_.output_head.policy,
                work_, s);
    ops::top_logprobs(logits, vocab, ids, scores, s);
}

void DFlash2::propose(const DFlash2ProposalCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(text_.hidden_size);
    const std::int32_t W = call.width;
    const std::int32_t B = call.batch;
    const std::int32_t K = W - 1;
    const std::int32_t D = dim(config_.attention.head_dim);
    const std::int32_t Hq = dim(config_.attention.heads);
    const std::int32_t Hk = dim(config_.attention.kv_heads);
    const std::int32_t I  = dim(config_.intermediate);
    const std::int32_t G  = H / dim(config_.conv_group);
    const std::int32_t taps    = dim(config_.conv_kernel);
    const std::int32_t columns = W * B;
    if (W < 2 || W > 16 || B < 1 || B > 8 || call.configs == nullptr) {
        throw std::invalid_argument("NemoChonk DFlash2: proposal geometry is invalid");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                  static_cast<std::uint64_t>(columns));
    auto scope       = work_.scope();
    Tensor ids       = call.ids;
    Tensor positions = call.positions;
    ops::prepare_masked_block(call.anchors, call.frontiers, call.valid_columns,
                              dim(config_.mask_token_id), ids, positions, s);
    Tensor residual = work_.alloc(DType::BF16, {H, W, B});
    {
        Tensor flat = residual.view({H, columns});
        ops::embedding(ids.view({columns}), parameters_.token_embedding, flat, s);
    }
    const std::uint32_t env_max =
        (call.max_context_hint > 0U && call.max_context_hint < max_context_)
            ? call.max_context_hint
            : max_context_;
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{0, env_max};
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const auto mask =
        config_.causal ? ops::SlidingWindowMask::Causal : ops::SlidingWindowMask::Symmetric;

    for (std::size_t l = 0; l < p_.layers.size(); ++l) {
        const auto& layer = p_.layers[l];
        const nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash, l);
        {
            auto bscope      = work_.scope();
            Tensor prepared  = work_.alloc(DType::BF16, {H, W, B});
            Tensor delta     = work_.alloc(DType::BF16, {G, taps, W, B});
            Tensor q         = work_.alloc(DType::BF16, {D, Hq, W, B});
            Tensor k         = work_.alloc(DType::BF16, {D, Hk, W, B});
            Tensor v         = work_.alloc(DType::BF16, {D, Hk, W, B});
            Tensor attention = work_.alloc(DType::BF16, {D, Hq, W, B});
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                        H, W, W, B, B, layer.attention_projection.weight.qtype)));
                ops::rmsnorm_dynamic_grouped_conv_prepare(
                    residual, layer.input_norm, config_.rms_norm_eps, layer.attention_base,
                    layer.attention_projection.weight, prepared, delta, scratch, s);
            }
            {
                Tensor qf = q.view({D * Hq, columns});
                Tensor kf = k.view({D * Hk, columns});
                Tensor vf = v.view({D * Hk, columns});
                if (layer.query_key_value.qtype == QType::NVFP4) {
                    auto qkv_scope   = work_.scope();
                    const std::int32_t qw  = D * Hq;
                    const std::int32_t kvw = D * Hk;
                    const std::int32_t tot = qw + 2 * kvw;
                    Tensor qkv_flat = work_.alloc(DType::BF16, {tot, columns});
                    ops::linear(prepared.view({H, columns}), layer.query_key_value, qkv_flat,
                                ops::LinearPolicy::A16Only, work_, s);
                    const std::size_t pitch = static_cast<std::size_t>(tot) * 2U;
                    const auto* src         = static_cast<const std::uint8_t*>(qkv_flat.data);
                    CUDA_CHECK(cudaMemcpy2DAsync(qf.data, static_cast<std::size_t>(qw) * 2U, src,
                                                 pitch, static_cast<std::size_t>(qw) * 2U,
                                                 static_cast<std::size_t>(columns),
                                                 cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpy2DAsync(kf.data, static_cast<std::size_t>(kvw) * 2U,
                                                 src + static_cast<std::size_t>(qw) * 2U, pitch,
                                                 static_cast<std::size_t>(kvw) * 2U,
                                                 static_cast<std::size_t>(columns),
                                                 cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpy2DAsync(vf.data, static_cast<std::size_t>(kvw) * 2U,
                                                 src + static_cast<std::size_t>(qw + kvw) * 2U,
                                                 pitch, static_cast<std::size_t>(kvw) * 2U,
                                                 static_cast<std::size_t>(columns),
                                                 cudaMemcpyDeviceToDevice, s));
                } else {
                    ops::attn_input_proj(prepared.view({H, columns}), layer.query_key_value, qf, kf,
                                         vf, s);
                }
            }
            const std::uint32_t attn_window = config_.layer_is_sliding[l] ? config_.window : 0U;
            if (config_.layer_has_rope[l]) {
                ops::rmsnorm_rope(positions, layer.query_norm, layer.key_norm, p_.rope, q, k, s);
                ops::sliding_window_attention(q, k, v, positions, call.valid_columns, call.slots,
                                              {D, Hq, Hk}, attn_window, mask, scale, kv_[l],
                                              envelope, work_, attention, s);
            } else {
                // NoPE layer (layer 4): fused in-place per-head Q/K RMSNorm (zero extra allocs).
                ops::rmsnorm_qk_nope(layer.query_norm, layer.key_norm, q, k, s);
                ops::sliding_window_attention(q, k, v, positions, call.valid_columns, call.slots,
                                              {D, Hq, Hk}, attn_window, mask, scale, kv_[l],
                                              envelope, work_, attention, s);
            }
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                        H, D * Hq, W, W, B, B, layer.output.weight.qtype)));
                ops::linear_dynamic_grouped_conv_add(attention.view({D * Hq, W, B}),
                                                     layer.output.weight, layer.attention_base,
                                                     delta, residual, scratch, s);
            }
        }
        {
            auto bscope     = work_.scope();
            Tensor prepared = work_.alloc(DType::BF16, {H, W, B});
            Tensor delta    = work_.alloc(DType::BF16, {G, taps, W, B});
            Tensor product  = work_.alloc(DType::BF16, {I, W, B});
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                        H, W, W, B, B, layer.mlp_projection.weight.qtype)));
                ops::rmsnorm_dynamic_grouped_conv_prepare(
                    residual, layer.post_attention_norm, config_.rms_norm_eps, layer.mlp_base,
                    layer.mlp_projection.weight, prepared, delta, scratch, s);
            }
            {
                Tensor flat = product.view({I, columns});
                if (layer.gate_up.weight.qtype == QType::NVFP4) {
                    auto inner     = work_.scope();
                    Tensor gate_up = work_.alloc(DType::BF16, {2 * I, columns});
                    ops::linear(prepared.view({H, columns}), layer.gate_up.weight, gate_up,
                                ops::LinearPolicy::A16Only, work_, s);
                    ops::silu_mul(gate_up.slice(0, 0, I), gate_up.slice(0, I, I), flat, s);
                } else {
                    ops::linear_swiglu(prepared.view({H, columns}), layer.gate_up.weight, flat,
                                       ops::LinearPolicy::A16Only, work_, s);
                }
            }
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                        H, I, W, W, B, B, layer.down.weight.qtype)));
                ops::linear_dynamic_grouped_conv_add(product, layer.down.weight, layer.mlp_base,
                                                     delta, residual, scratch, s);
            }
        }
    }

    Tensor hidden = work_.alloc(DType::BF16, {H, K * B});
    ops::rmsnorm_pack_tail(residual, p_.final_norm, hidden, s);
    Tensor scores    = work_.alloc(DType::FP32, {kCandidates, K * B});
    Tensor projected = work_.alloc(DType::BF16, {dim(config_.selector_rank), K * B});
    Tensor drafts    = call.drafts;
    Tensor candidates = call.candidates;
    Tensor q          = call.proposal_q;

    if (call.tree_shape.nodes > 0) {
        ops::validate_speculative_tree_shape(call.tree_shape);
        Tensor lattice_ids = work_.alloc(DType::I32, {kCandidates, K * B});
        head_candidates(hidden, lattice_ids, scores);
        if (call.ngram_hints.data != nullptr && call.ngram_match_lens.data != nullptr) {
            ops::dflash2_apply_ngram_hints(lattice_ids, scores, call.ngram_hints,
                                           call.ngram_match_lens, K, B, /*is_tree=*/true, s);
        }
        ops::linear(hidden, p_.selector_hidden.weight, projected, ops::LinearPolicy::A16Only, work_,
                    s);
        Tensor tree_rows  = call.tree_rows;
        Tensor tree_masks = call.tree_masks;
        Tensor tree_valid = call.tree_valid_columns;
        ops::candidate_selector_tree(
            lattice_ids.view({kCandidates, K, B}), scores.view({kCandidates, K, B}),
            projected.view({dim(config_.selector_rank), K, B}), call.anchors,
            p_.predecessor_codebook, p_.successor_codebook, call.frontiers, call.current_extents,
            call.configs, call.tree_shape, drafts, candidates, q, tree_rows, tree_masks, tree_valid,
            work_, s, call.tree_shape.transport ? 0.0F : draft_temp_cap());
    } else {
        Tensor ids_flat = candidates.view({kCandidates, K * B});
        head_candidates(hidden, ids_flat, scores);
        if (call.ngram_hints.data != nullptr && call.ngram_match_lens.data != nullptr) {
            ops::dflash2_apply_ngram_hints(ids_flat, scores, call.ngram_hints,
                                           call.ngram_match_lens, K, B, /*is_tree=*/false, s);
        }
        ops::linear(hidden, p_.selector_hidden.weight, projected, ops::LinearPolicy::A16Only, work_,
                    s);
        Tensor confidence = call.confidence;
        ops::candidate_selector_path(
            candidates, scores.view({kCandidates, K, B}),
            projected.view({dim(config_.selector_rank), K, B}), call.anchors,
            p_.predecessor_codebook, p_.successor_codebook, call.frontiers, call.configs, drafts, q,
            confidence.data != nullptr ? &confidence : nullptr, work_, s, 0.0F, false,
            draft_temp_cap());
    }
}

std::size_t DFlash2::workspace_bytes(const TextConfig& text, const DFlash2Config& config,
                                     std::int32_t max_batch, std::int32_t max_width,
                                     std::int32_t context_columns, std::uint32_t max_context,
                                     bool screened_head) {
    constexpr auto kQ8           = QType::Q8_G32_FP16;
    constexpr auto kA16          = ops::LinearPolicy::A16Only;
    constexpr std::size_t kSlack = 256;
    const std::size_t H          = text.hidden_size;
    const std::size_t I          = config.intermediate;
    const std::size_t D          = config.attention.head_dim;
    const std::size_t q          = config.attention.query_width();
    const std::size_t kv         = config.attention.key_width();
    const std::size_t G          = H / config.conv_group;
    const std::size_t taps       = config.conv_kernel;
    const std::size_t F          = config.feature_width(text.hidden_size);
    const std::int32_t ctx_cap   = std::min(context_columns, kMaxContextChunk);

    const auto optional_nvfp4_ws = [](auto&& fn) -> std::size_t {
        try {
            return fn();
        } catch (const std::invalid_argument&) {
            return 0U;
        }
    };

    std::size_t context = 0;
    for (const std::int32_t columns : {std::min(ctx_cap, kBatchedContextColumns), ctx_cap}) {
        if (columns <= 0) { continue; }
        const std::int32_t rows = columns <= kBatchedContextColumns ? max_batch : 1;
        const std::size_t cells = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
        const std::size_t fc_ws = std::max(
            ops::linear_workspace_capacity_bytes(kQ8, dim(H), dim(F), kA16, 1, dim(cells)),
            optional_nvfp4_ws([&] {
                return ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(H), dim(F), kA16, 1,
                                                            dim(cells));
            }));
        context = std::max(
            context,
            2U * (H * cells * 2U + kSlack) + fc_ws +
                ops::context_kv_materialize_workspace_capacity_bytes(
                    static_cast<std::int32_t>(config.layers), rows, 1, columns));
    }

    const std::size_t W      = static_cast<std::size_t>(max_width);
    const std::size_t B      = static_cast<std::size_t>(max_batch);
    const std::size_t cells  = W * B;
    const std::size_t masks  = (W - 1U) * B;
    const std::size_t branch = (H * cells * 2U + kSlack) + (G * taps * cells * 2U + kSlack);
    const std::size_t prepare = std::max(
        ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
            dim(H), 2, max_width, 1, max_batch, QType::BF16),
        optional_nvfp4_ws([&] {
            return ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                dim(H), 2, max_width, 1, max_batch, QType::NVFP4);
        }));
    const std::size_t add_attention = std::max(
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(q), 2, max_width,
                                                                      1, max_batch, kQ8),
        optional_nvfp4_ws([&] {
            return ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                dim(H), dim(q), 2, max_width, 1, max_batch, QType::NVFP4);
        }));
    const std::size_t add_mlp = std::max(
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(I), 2, max_width,
                                                                      1, max_batch, kQ8),
        optional_nvfp4_ws([&] {
            return ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                dim(H), dim(I), 2, max_width, 1, max_batch, QType::NVFP4);
        }));
    std::size_t attn_ws = 0;
    for (std::size_t l = 0; l < config.layers; ++l) {
        const std::uint32_t w = config.layer_is_sliding[l] ? config.window : 0U;
        attn_ws = std::max(
            attn_ws, ops::sliding_window_attention_workspace_capacity_bytes(
                         {dim(D), dim(config.attention.heads), dim(config.attention.kv_heads)}, w,
                         {0, max_context}, 2, max_width, max_batch));
    }
    const std::size_t nope_norm = (q + kv) * cells * 2U + 2U * kSlack;
    const std::size_t swiglu = std::max(
        ops::linear_swiglu_workspace_capacity_bytes(kQ8, dim(2 * I), dim(H), kA16, 1, dim(cells)),
        optional_nvfp4_ws([&] {
            return (2U * I * cells * 2U + kSlack) +
                   ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(2 * I), dim(H), kA16, 1,
                                                        dim(cells));
        }));
    const std::size_t qkv_nvfp4 = optional_nvfp4_ws([&] {
        return (q + 2U * kv) * cells * 2U + kSlack +
               ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(q + 2U * kv), dim(H), kA16,
                                                    1, dim(cells));
    });
    const std::size_t attention = branch + (q + 2U * kv) * cells * 2U + 3U * kSlack +
                                  (q * cells * 2U + kSlack) + nope_norm +
                                  std::max({prepare, attn_ws, qkv_nvfp4}) + add_attention +
                                  2U * kSlack;
    const std::size_t mlp =
        branch + (I * cells * 2U + kSlack) + std::max(prepare, swiglu) + add_mlp + 2U * kSlack;
    const std::size_t head_bytes = text.head_fp32 ? 4U : 2U;
    std::size_t head             = 0;
    if (screened_head) {
        head = ops::tiered_lm_head_workspace_bytes(
            std::min<std::int32_t>(dim(masks), ops::kScreenedHeadMaxColumns));
    } else {
        head = static_cast<std::size_t>(text.vocab_size) * masks * head_bytes + kSlack;
    }
    const std::size_t selector = std::max({
        ops::candidate_selector_path_workspace_capacity_bytes(1, max_width - 1, 1, max_batch),
        ops::candidate_selector_tree_workspace_capacity_bytes(max_width - 1, 1, max_batch),
        ops::linear_workspace_capacity_bytes(QType::BF16, dim(config.selector_rank), dim(H), kA16,
                                             1, dim(masks)),
    });
    const std::size_t tail = (H * masks * 2U + kSlack) + 2U * (kCandidates * masks * 4U + kSlack) +
                             (config.selector_rank * masks * 2U + kSlack) +
                             std::max(head, selector);
    const std::size_t propose = (H * cells * 2U + kSlack) + std::max({attention, mlp, tail});
    return std::max(context, propose) + (1ULL << 20);
}

} // namespace infernix::models::nemochonk::execution
