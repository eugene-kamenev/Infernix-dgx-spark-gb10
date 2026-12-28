#include "models/hy4_flash/execution/parameters.h"

#include <initializer_list>
#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash::execution {
namespace {

class Source {
public:
    explicit Source(const Model& model) : model_(model) {}

    Tensor tensor(const std::string& name, std::initializer_list<std::int32_t> shape) const {
        try {
            return weight_tensor(model_.weight(name), shape);
        } catch (const std::invalid_argument& error) { throw std::invalid_argument(name + ": " + error.what()); }
    }

    // One matrix from the rows of `names` in order: adjacent parts of one stored parent.
    Weight matrix(std::initializer_list<std::string> names) const {
        WeightView view;
        for (const auto& name : names) {
            const WeightView& part = model_.weight(name);
            if (view.shape.empty()) {
                view.shape = part.shape;
            } else {
                view.shape[0] += part.shape[0];
            }
            view.parts.insert(view.parts.end(), part.parts.begin(), part.parts.end());
        }
        try {
            return device_native_weight(view);
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(*names.begin() + ": " + error.what());
        }
    }

    ops::LatentMatrix latent(const std::string& name) const {
        const Weight w = matrix({name});
        if (w.qtype == QType::BF16) { return {w.qdata, nullptr}; }
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) { return {w.qdata, w.scales}; }
        throw std::invalid_argument(name + ": latent attention takes BF16 or row-scaled FP8 head matrices");
    }

    ops::IhcMixer mixer(const std::string& prefix, std::int32_t rows, std::int32_t scales) const {
        return {tensor(prefix + "weight", {kStreams * kHidden, rows}), tensor(prefix + "bias", {rows}),
                tensor(prefix + "scale", {scales})};
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& model) : model_(&model), config_(&model.config()) {
    const Config& c = model.config();
    const Source s(model);
    token_embedding = s.matrix({"text/token_embedding"});
    output_head     = s.matrix({"text/output_head"});
    final_norm      = s.tensor("text/final_norm", {kHidden});
    final_mix       = s.mixer("text/final_mix/", kStreams, 1);
    sparse_rope     = ops::make_latent_rope(c.sparse_rope_theta);
    sliding_rope    = ops::make_latent_rope(c.sliding_rope_theta);
    ihc             = {c.rms_norm_eps, c.rms_norm_eps, c.hc_eps, c.hc_magnitude};

    layers.resize(model.layers());
    for (std::uint32_t i = 0; i < model.layers(); ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        LayerParameters& l  = layers[i];
        l.attention_mix       = s.mixer(p + "attention_mix/", 2 * kStreams, 2);
        l.ffn_mix             = s.mixer(p + "ffn_mix/", 2 * kStreams, 2);
        l.attention_norm      = s.tensor(p + "attention_norm", {kHidden});
        l.attention_post_norm = s.tensor(p + "attention_post_norm", {kHidden});
        l.ffn_norm            = s.tensor(p + "ffn_norm", {kHidden});
        l.ffn_post_norm       = s.tensor(p + "ffn_post_norm", {kHidden});

        const std::string a = p + "attention/";
        auto& at            = l.attention;
        at.heads            = c.heads(i);
        at.q_a              = s.matrix({a + "q_a"});
        at.q_a_norm         = s.tensor(a + "q_a_norm", {kQueryLatent});
        at.q_b              = s.matrix({a + "q_b"});
        at.kv_a             = s.matrix({a + "kv_a"});
        at.kv_a_norm        = s.tensor(a + "kv_a_norm", {ops::kLatentValueWidth});
        at.key_b            = s.latent(a + "key_b");
        at.value_b          = s.latent(a + "value_b");
        at.output_gate      = s.matrix({a + "output_gate"});
        at.output           = s.matrix({a + "output"});
        at.sink             = s.tensor(a + "sink", {at.heads});
        if (c.sparse(i)) {
            const std::string x = p + "indexer/";
            IndexerParameters ix;
            ix.query                 = s.tensor(x + "query", {kQueryLatent, ops::kGroupQueryHeads * ops::kGroupKeyWidth});
            ix.head_weights          = s.tensor(x + "head_weights", {kHidden, ops::kGroupQueryHeads});
            ix.token_key             = s.tensor(x + "token_key", {kHidden, ops::kGroupKeyWidth});
            ix.weights.token_norm    = s.tensor(x + "token_key_norm", {ops::kGroupKeyWidth});
            ix.weights.value         = s.tensor(x + "pool_value", {ops::kGroupKeyWidth, ops::kGroupKeyWidth});
            ix.weights.gate          = s.tensor(x + "pool_gate", {ops::kGroupKeyWidth, ops::kGroupKeyWidth});
            ix.weights.position_bias = s.tensor(x + "pool_position_bias", {ops::kGroupKeyWidth, ops::kGroupTokens});
            ix.weights.group_norm    = s.tensor(x + "group_key_norm", {ops::kGroupKeyWidth});
            ix.weights.eps           = c.rms_norm_eps;
            ix.weights.rope_theta    = c.sparse_rope_theta;
            l.indexer                = ix;
        }
        if (c.dense_ffn[i]) {
            l.dense.gate_up = s.matrix({p + "mlp/gate", p + "mlp/up"});
            l.dense.down    = s.matrix({p + "mlp/down"});
        } else {
            const std::string m = p + "moe/";
            MoeParameters moe;
            moe.router         = s.tensor(m + "router", {kHidden, kExperts});
            moe.router_bias    = s.tensor(m + "router_bias", {kExperts});
            moe.latent_down    = s.matrix({m + "latent_down"});
            moe.latent_up      = s.matrix({m + "latent_up"});
            moe.shared_gate_up = s.matrix({m + "shared/gate", m + "shared/up"});
            moe.shared_down    = s.matrix({m + "shared/down"});
            const auto bank    = model.experts(m + "experts");
            moe.experts        = {reinterpret_cast<const std::uint8_t*>(bank.records), bank.record_stride, bank.multipliers,
                                  static_cast<std::int32_t>(bank.experts), static_cast<std::int32_t>(bank.hidden),
                                  static_cast<std::int32_t>(bank.intermediate)};
            l.moe              = moe;
        }
        if (const int index = c.engram_index(i); index >= 0) {
            const std::string g = p + "engram/";
            EngramParameters e;
            e.index      = index;
            e.projection = s.matrix({g + "key", g + "value"});
            e.head_norm  = s.tensor(g + "head_norm", {kEngramWidth, kEngramHeads});
            e.gate.bias       = s.tensor(g + "bias", {kHidden, kStreams + 1});
            e.gate.key_norm   = s.tensor(g + "key_norm", {kHidden, kStreams});
            e.gate.query_norm = s.tensor(g + "query_norm", {kHidden, kStreams});
            e.gate.pre_gamma  = s.tensor(g + "gamma", {kHidden});
            e.gate.scales     = s.tensor(g + "stream_scale", {kHidden, kStreams});
            l.engram          = e;
        }
    }
}

} // namespace infernix::models::hy4_flash::execution
