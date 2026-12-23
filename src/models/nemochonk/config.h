#pragma once

// NemoChonk (Mistral 5 Nano, NemoChonk-Nano-95B-A7B-Preview) instance configuration as recorded by
// the converter (tools/convert/nemochonk.py). The mathematics is fixed by this implementation; the
// config only supplies dimensions and the geometry of the 40-block hybrid trunk (GDP linear
// attention or DSA sparse attention mixers, dense/MoE/no FFN), the wide-residual streams, the
// 512-expert latent shortcut MoE, the DSA indexer, the vision tower and the MTP layer.

#include "models/load_options.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::nemochonk {

enum class MixerKind : std::uint8_t { Gdp, Dsa };
enum class FfnKind : std::uint8_t { None, Dense, Moe };

struct AttentionConfig {
    std::uint32_t heads    = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;

    bool operator==(const AttentionConfig&) const = default;
    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t key_width() const noexcept { return kv_heads * head_dim; }
};

// GDP (Gated DeltaProduct) linear attention: q/k/v plus the output gate read the normed input; a
// causal conv (kernel `conv_kernel`, SiLU) over q/k/v; k and v carry `householder` vectors per head;
// the per-token decay and beta come from w_decay/w_beta and A_log/dt_bias.
struct GdpConfig {
    std::uint32_t key_heads    = 0;
    std::uint32_t key_head_dim = 0;
    std::uint32_t value_heads  = 0;
    std::uint32_t value_head_dim = 0;
    std::uint32_t conv_kernel   = 0;
    std::uint32_t householder   = 0;
    bool decay_lower_bound_set  = false;
    float decay_lower_bound     = 0;

    [[nodiscard]] std::uint32_t key_width() const noexcept { return key_heads * key_head_dim; }
    [[nodiscard]] std::uint32_t value_width() const noexcept { return value_heads * value_head_dim; }
    [[nodiscard]] std::uint32_t k_width() const noexcept { return key_width() * householder; }
    [[nodiscard]] std::uint32_t v_width() const noexcept { return value_width() * householder; }
    [[nodiscard]] std::uint32_t qkv_width() const noexcept { return key_width() + k_width() + v_width(); }
};

struct MoeConfig {
    std::uint32_t experts      = 0;
    std::uint32_t top_k        = 0;
    std::uint32_t intermediate = 0; // expert_hidden_dim
    std::uint32_t latent       = 0; // expert_latent_dim
    std::uint32_t shared       = 0;
    float routed_scale         = 0;
    bool norm_topk_prob        = false;
    bool load_balancing_bias   = false;
};

// DSA sparse attention: an FP8 indexer selects the top-k positions a query attends to.
struct IndexerConfig {
    std::uint32_t heads         = 0;
    std::uint32_t head_dim      = 0;
    std::uint32_t top_k         = 0;
    float norm_eps              = 0;
    bool fp8_indexer            = false;
    bool fp8_kv_cache           = false;
    // Per block: has its own indexer (true) or reuses the previous indexer (false). Only
    // full-attention blocks read it.
    std::vector<bool> has_indexer;
};

struct WideResidualConfig {
    std::uint32_t streams = 0;
    float write_init_scale = 0;
    float retention_init   = 0;
    float max_forget       = 0;
};

struct VisionConfig {
    std::uint32_t hidden_size        = 0;
    std::uint32_t num_hidden_layers  = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t intermediate_size  = 0;
    std::uint32_t patch_size         = 0;
    std::uint32_t image_size         = 0;
    std::uint32_t max_image_size     = 0;
    std::uint32_t spatial_merge_size = 0;
    std::uint32_t num_channels       = 0;
    std::uint32_t image_token_id     = 0;
    std::uint32_t image_break_token_id = 0;
    std::uint32_t image_end_token_id = 0;
    float rope_theta                 = 0;
    bool gelu_tanh_approximate       = false;
    bool pre_mm_projector_norm       = false;
    bool adapter_bias                = false;
    std::uint32_t out_hidden_size    = 0;
};

struct MtpConfig {
    std::uint32_t layers = 0;
    std::uint32_t depth  = 0;
    bool is_moe          = false;
    bool shortcut_moe    = false;
    std::optional<IndexerConfig> dsa; // the MTP layer's own indexer geometry
};

// Companion DFlash2 block-diffusion drafter (loaded beside any NemoChonk artifact via
// --draft-model). Supports hybrid sliding-window + full-attention layers, per-layer NoPE
// (no_rope_layers), 2- or 4-tap dynamic grouped convolutions, and block_readout target taps.
struct DFlash2Config {
    std::uint32_t layers         = 0;
    std::uint32_t intermediate   = 0;
    AttentionConfig attention;
    float rms_norm_eps           = 0;
    float rope_theta             = 0;
    std::uint32_t window         = 0;
    bool causal                  = false;
    std::vector<bool> layer_is_sliding;
    std::vector<bool> layer_has_rope;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id  = 0;
    std::uint32_t block_size     = 16;
    std::uint32_t conv_kernel    = 0;
    std::uint32_t conv_group     = 0;
    std::uint32_t selector_rank  = 0;
    std::uint32_t selector_top_k = 0;

    [[nodiscard]] std::uint64_t feature_width(std::uint32_t hidden) const noexcept {
        return static_cast<std::uint64_t>(target_layer_ids.size()) * hidden;
    }
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0; // decoder blocks (40)
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    float activation_tanh_clamp_scale     = 0;
    bool tie_word_embeddings              = false;
    bool head_fp32                        = false;
    std::vector<MixerKind> layer_types;
    std::vector<FfnKind> ffn_layer_types;
    AttentionConfig attention;
    GdpConfig gdp;
    MoeConfig moe;
    IndexerConfig indexer;
    WideResidualConfig residual;
    std::uint32_t first_k_dense_replace = 0;
    std::int32_t eos_token_id           = -1;
    bool lossless                       = false;
    bool design_reference               = false;

    [[nodiscard]] std::uint32_t residual_width() const noexcept {
        return residual.streams * hidden_size;
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    std::optional<MtpConfig> mtp;
    std::optional<DFlash2Config> dflash2;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);
[[nodiscard]] DFlash2Config parse_dflash2_config(const artifact::Directory& companion,
                                                 const TextConfig& target);
[[nodiscard]] bool dflash2_companion_of(const artifact::Directory& companion,
                                        const TextConfig& target) noexcept;

} // namespace infernix::models::nemochonk
