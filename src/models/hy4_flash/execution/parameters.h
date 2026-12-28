#pragma once

// Native operands of a resident Hy4.1 Flash model. Matrices keep the format their artifact object has.

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/engram_gate.h"
#include "infernix/ops/group_index.h"
#include "infernix/ops/hy4_latent_attention.h"
#include "infernix/ops/ihc.h"
#include "infernix/ops/latent_moe.h"
#include "models/hy4_flash/model.h"

#include <optional>
#include <vector>

namespace infernix::models::hy4_flash::execution {

struct AttentionParameters {
    std::int32_t heads = 0;
    Weight q_a, q_b, kv_a, output_gate, output;
    Tensor q_a_norm, kv_a_norm; // BF16 [1024], [512]
    ops::LatentMatrix key_b, value_b;
    Tensor sink; // FP32 [heads]
};

struct IndexerParameters {
    Tensor query, head_weights, token_key; // BF16 [K, N] row views for projection_fp32
    ops::GroupIndexWeights weights;
};

struct MoeParameters {
    Tensor router;      // BF16 [H, 512]
    Tensor router_bias; // FP32 [512]
    Weight latent_down, latent_up, shared_gate_up, shared_down;
    ops::LatentExpertBank experts;
};

struct DenseParameters {
    Weight gate_up, down;
};

struct EngramParameters {
    int index = -1; // of the layer's record in Config::engram.layers
    Weight projection; // [5 H, 1536]: the four key projections, then the value projection
    Tensor head_norm;  // BF16 [96, 16]
    ops::EngramGateWeights gate;
};

struct LayerParameters {
    ops::IhcMixer attention_mix, ffn_mix;
    Tensor attention_norm, attention_post_norm, ffn_norm, ffn_post_norm;
    AttentionParameters attention;
    std::optional<IndexerParameters> indexer; // sparse layers
    std::optional<MoeParameters> moe;         // else dense
    DenseParameters dense;
    std::optional<EngramParameters> engram;
};

struct Parameters {
    Weight token_embedding, output_head;
    Tensor final_norm;
    ops::IhcMixer final_mix;
    std::vector<LayerParameters> layers;
    ops::LatentRope sparse_rope, sliding_rope;
    ops::IhcParams ihc;

    explicit Parameters(const Model& model);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    [[nodiscard]] const Config& config() const noexcept { return *config_; }
    [[nodiscard]] const Model& model() const noexcept { return *model_; }

private:
    const Model* model_   = nullptr;
    const Config* config_ = nullptr;
};

} // namespace infernix::models::hy4_flash::execution
