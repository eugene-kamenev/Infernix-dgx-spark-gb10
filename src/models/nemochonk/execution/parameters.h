#pragma once

// Native execution parameters of a loaded NemoChonk model: one Weight per BF16 projection (the
// MXFP4 routed experts stay as stored: mxfp4_e2m1_g32_e8m0 in g32_scale_rows16_v1), Tensors for
// the norms, router biases, conv weights, gated-norm weights and the wide-residual logits.

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/tiered_lm_head.h"
#include "models/nemochonk/model.h"

#include <optional>
#include <vector>

namespace infernix::models::nemochonk::execution {

struct LinearParameters {
    Weight weight;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct GdpParameters {
    LinearParameters wq, wk, wv, wo, wo_gate, w_beta, w_decay;
    Tensor a_log, dt_bias;               // BF16 [value_heads]
    Tensor q_conv1d, k_conv1d, v_conv1d; // BF16 [width, conv_kernel]
    Tensor o_norm;                       // BF16 [value_width]
};

struct ConnectionParameters {
    Tensor read, write, retention; // BF16 [streams]
};

struct DsaParameters {
    LinearParameters wq, wk, wv, wo;
};

struct IndexerParameters {
    Tensor q_input_norm, q_input_norm_bias; // BF16 [hidden]
    LinearParameters wq_b;                  // [index_heads * index_head_dim, hidden]
    LinearParameters wk, weights_proj;      // [head_dim, hidden], [heads, hidden]
    Tensor k_norm, k_norm_bias;             // BF16 [head_dim]
};

struct ExpertParameters {
    Weight w1, w2; // MXFP4 g32: [intermediate, latent], [latent, intermediate]
};

struct HostExpertView {
    const void* w1_qdata        = nullptr;
    const void* w1_scales       = nullptr;
    const void* w2_qdata        = nullptr;
    const void* w2_scales       = nullptr;
    std::size_t w1_qdata_bytes  = 0;
    std::size_t w1_scales_bytes = 0;
    std::size_t w2_qdata_bytes  = 0;
    std::size_t w2_scales_bytes = 0;
};

struct MoeParameters {
    Tensor gate;             // BF16 [hidden, experts] (storage [experts, hidden])
    Tensor router_biases;    // FP32 [experts]
    LinearParameters routed_up_proj, routed_down_proj;
    Tensor routed_norm;      // BF16 [latent]
    LinearParameters shared_w1, shared_w2;
    Tensor shortcut_norm;    // BF16 [hidden]
    Tensor shortcut_reader;  // BF16 [streams], invalid for the MTP layer
    std::vector<ExpertParameters> experts;
    // True when routed experts are host-resident (HostPinned) and served via NemoChonkExpertCache.
    bool offloaded               = false;
    std::uint32_t moe_layer_idx  = 0;
    std::vector<HostExpertView> host_experts;
    // I64 [experts * 4]: {w1 codes, w1 scales, w2 codes, w2 scales} device pointers per expert,
    // the one-token slot-dispatch expert GEMV's table.
    Tensor expert_table;
};

struct LayerParameters {
    Tensor attention_norm, ffn_norm;
    ConnectionParameters attention_connection, ffn_connection;
    bool is_gdp = false;
    GdpParameters gdp;
    bool has_indexer = false;
    DsaParameters dsa;
    IndexerParameters indexer;
    bool has_ffn = false;
    bool is_moe  = false;
    LinearParameters dense_w1, dense_w2;
    MoeParameters moe;
};

struct MtpLayerParameters {
    Tensor attention_norm, ffn_norm;
    bool has_indexer = false;
    DsaParameters attention;
    IndexerParameters indexer;
    MoeParameters moe;
};

struct MtpParameters {
    std::vector<MtpLayerParameters> layers;
    LinearParameters input_projection;
    Tensor embedding_norm, hidden_norm, final_norm;
};

struct VisionLayerParameters {
    LinearParameters attention_wq, attention_wk, attention_wv, attention_wo;
    Tensor attention_norm, ffn_norm;
    LinearParameters feed_forward_w1, feed_forward_w2, feed_forward_w3;
};

struct VisionParameters {
    Tensor ln_pre;
    LinearParameters patch_conv; // BF16 [hidden, C*patch*patch] zero-copy 2D view of [hidden, C, p, p]
    std::vector<VisionLayerParameters> layers;
    LinearParameters patch_merger;
    Tensor pre_mm_projector_norm;
    LinearParameters adapter_in, adapter_out;
};

struct DFlash2LayerParameters {
    Tensor input_norm, post_attention_norm;
    Weight query_key_value; // packed Q8 parent [Q + 2*KV, H]
    LinearParameters context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    LinearParameters gate_up; // packed Q8 or NVFP4 parent [2*I, H]
    LinearParameters down;    // Q8 or NVFP4 [H, I]
    Tensor attention_base;    // BF16 [H, taps, 2]
    LinearParameters attention_projection;
    Tensor mlp_base;          // BF16 [H, taps, 2]
    LinearParameters mlp_projection;
};

struct DFlash2Parameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    ops::PreparedRope rope;
    std::vector<DFlash2LayerParameters> layers;
    LinearParameters selector_hidden;
    Tensor predecessor_codebook, successor_codebook;
};

struct Parameters {
    Weight token_embedding; // BF16 [hidden, vocab] feature-major view of the [vocab, hidden] table
    LinearParameters output_head;
    std::optional<Weight> output_head_screen; // 2-bit q2_g64_fp16 certified exact screen for target/MTP argmax
    // Had-32 tiered LM head (32K 3-bit hot + 1-bit cold): used for target/MTP/DFlash2 by
    // default, or DFlash2 draft proposals only when INFERNIX_TIERED_LM_HEAD=0.
    std::optional<ops::TieredLmHeadWeights> output_head_tiered;
    bool tiered_head_for_target = false;
    Tensor final_norm;
    Tensor wide_residual_readout; // BF16 [streams]
    std::vector<LayerParameters> layers;
    std::optional<MtpParameters> mtp;
    std::optional<VisionParameters> vision;
    std::optional<DFlash2Parameters> dflash2;
    std::uint32_t moe_layer_count = 0;
    bool has_offloaded_experts    = false;

    explicit Parameters(const Model& model);
    ~Parameters();
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;
    [[nodiscard]] const Config& config() const noexcept { return *config_; }

private:
    const Config* config_ = nullptr;
    // Device buffers the constructor allocated for the expert pointer tables (freed in ~Parameters).
    std::vector<void*> owned_buffers_;
};

} // namespace infernix::models::nemochonk::execution
