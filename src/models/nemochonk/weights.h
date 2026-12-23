#pragma once

// Logical parameter handles of a loaded NemoChonk model. Names follow the converter
// (tools/convert/nemochonk.py); handles index the frozen Model's bound weights.

#include "core/weight_view.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::nemochonk {

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view;
};

// GDP linear attention (one block): the q/k/v/gate projections, the decay/beta projections, the
// causal conv weights (per channel), the output gated-RMSNorm weight and the A_log/dt_bias.
struct GdpWeights {
    WeightId wq, wk, wv, wo, wo_gate;
    WeightId w_beta, w_decay, a_log, dt_bias;
    WeightId q_conv1d, k_conv1d, v_conv1d;
    WeightId o_norm;
};

// Wide-residual connection: per-stream read/write/retention logits, [streams].
struct ConnectionWeights {
    WeightId read, write, retention;
};

// DSA sparse MQA (no positional embedding): q [heads*head_dim, H], k/v [kv*head_dim, H],
// o [H, heads*head_dim].
struct DsaWeights {
    WeightId wq, wk, wv, wo;
};

// DSA indexer: LayerNorm(hidden) -> wq_b; wk / weights_proj; LayerNorm(head_dim) on k.
struct IndexerWeights {
    WeightId q_input_norm, q_input_norm_bias;
    WeightId wq_b;
    WeightId wk;
    WeightId weights_proj;
    WeightId k_norm, k_norm_bias;
};

struct ExpertWeights {
    WeightId w1; // [expert_hidden, latent] MXFP4 g32 E8M0
    WeightId w2; // [latent, expert_hidden] MXFP4 g32 E8M0
};

struct MoeWeights {
    WeightId gate;             // [experts, hidden] BF16
    WeightId router_biases;    // [experts] FP32
    WeightId routed_up_proj;   // [hidden, latent] BF16
    WeightId routed_down_proj; // [latent, hidden] BF16
    WeightId routed_norm;      // [latent] BF16
    WeightId shared_w1, shared_w2;
    WeightId shortcut_norm;    // [hidden]
    WeightId shortcut_reader;  // [streams] (invalid for the MTP layer)
    std::vector<ExpertWeights> experts;
};

struct DenseFfnWeights {
    WeightId w1, w2; // [hidden_dim, hidden], [hidden, hidden_dim] BF16
};

struct BlockWeights {
    WeightId attention_norm, ffn_norm;
    ConnectionWeights attention_connection, ffn_connection;
    bool is_gdp = false;
    GdpWeights gdp;
    bool has_indexer = false;
    DsaWeights dsa;
    IndexerWeights indexer;
    bool has_ffn = false;
    bool is_moe  = false;
    DenseFfnWeights dense;
    MoeWeights moe;
};

struct MtpLayerWeights {
    WeightId attention_norm, ffn_norm;
    bool has_indexer = false;
    DsaWeights attention;
    IndexerWeights indexer;
    MoeWeights moe;
};

struct MtpWeights {
    std::vector<MtpLayerWeights> layers;
    WeightId input_projection; // [hidden, 2*hidden]
    WeightId embedding_norm, hidden_norm, final_norm;
};

struct VisionTransformerLayerWeights {
    WeightId attention_wq, attention_wk, attention_wv, attention_wo;
    WeightId attention_norm, ffn_norm;
    WeightId feed_forward_w1, feed_forward_w2, feed_forward_w3;
};

struct VisionWeights {
    WeightId ln_pre;
    WeightId patch_conv; // [hidden, channels, patch, patch]
    std::vector<VisionTransformerLayerWeights> layers;
    WeightId patch_merger; // [hidden, hidden * spatial_merge^2]
    WeightId pre_mm_projector_norm;
    WeightId adapter_in;  // [hidden, vision_hidden]
    WeightId adapter_out; // [hidden, hidden]
};

struct DFlash2LayerWeights {
    WeightId input_norm, post_attention_norm;
    WeightId query, key, value;
    WeightId context_key, context_value;
    WeightId query_norm, key_norm;
    WeightId output;
    WeightId gate, up, down;
    WeightId attention_base, attention_projection;
    WeightId mlp_base, mlp_projection;
};

struct DFlash2Weights {
    WeightId feature_projection;
    WeightId context_norm, final_norm;
    std::vector<DFlash2LayerWeights> layers;
    WeightId selector_hidden;
    WeightId predecessor_codebook, successor_codebook;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm, wide_residual_readout;
    std::vector<BlockWeights> layers;
    std::optional<MtpWeights> mtp;
    std::optional<VisionWeights> vision;
    std::optional<DFlash2Weights> dflash2;
};

} // namespace infernix::models::nemochonk
