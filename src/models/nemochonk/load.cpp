#include "models/nemochonk/load.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/nemochonk/frontend/resources.h"
#include "models/nemochonk/weights.h"
#include "models/registry.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::nemochonk {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

bool is_nemochonk(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || !names[0].is_string() ||
        !config.at("model_type").is_string()) {
        return false;
    }
    try {
        return resolve_architecture(names[0].get<std::string>(),
                                    config.at("model_type").get<std::string>()) ==
               Architecture::NemoChonk;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

struct PendingWeight {
    artifact::ParameterReference reference;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder, std::size_t base_index = 0)
        : binder_(binder), base_index_(base_index) {}

    WeightId parameter(std::string name, Shape shape, std::optional<QType> exact_format = {},
                       Residency residency = Residency::Device) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, shape, residency, exact_format);
        const WeightId id{base_index_ + weights.size()};
        ids_.emplace(name, id);
        weights.push_back(std::move(pending));
        return id;
    }

    // A BF16/FP32 direct parameter.
    WeightId direct(std::string name, Shape shape, QType format) {
        return parameter(std::move(name), std::move(shape), format);
    }

    // A linear projection matrix: accepts BF16, FP8, Q8 or NVFP4 (format comes from the artifact).
    WeightId linear(std::string name, Shape shape) {
        return parameter(std::move(name), std::move(shape));
    }

    // Read the element count of a stored binding (for the dense FFN intermediate width, which the
    // artifact config does not carry).
    bool contains(const std::string& name) const { return binder_.contains(name); }

    std::uint64_t elements(const std::string& name) const {
        const auto& bindings = binder_.reader().directory().bindings;
        const auto found     = bindings.find(name);
        if (found == bindings.end()) { throw ArtifactError(name + ": missing parameter binding"); }
        return found->second.elements;
    }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::size_t base_index_ = 0;
    std::map<std::string, WeightId, std::less<>> ids_;
};

ConnectionWeights bind_connection(Bindings& b, const std::string& p, std::uint32_t streams) {
    ConnectionWeights out;
    out.read      = b.direct(p + "reader", {streams}, QType::BF16);
    out.write     = b.direct(p + "writer", {streams}, QType::BF16);
    out.retention = b.direct(p + "retention", {streams}, QType::BF16);
    return out;
}

MoeWeights bind_moe(Bindings& b, const Config& c, const std::string& p, bool wide_residual_reader,
                    Residency expert_residency = Residency::Device) {
    const auto& t             = c.text;
    const std::uint64_t h     = t.hidden_size;
    const std::uint64_t inter = t.moe.intermediate;
    const std::uint64_t latent = t.moe.latent;
    MoeWeights out;
    out.gate             = b.direct(p + "gate", {t.moe.experts, h}, QType::BF16);
    out.router_biases    = b.direct(p + "router_biases", {t.moe.experts}, QType::FP32);
    out.routed_up_proj   = b.linear(p + "routed_up_proj", {h, latent});
    out.routed_down_proj = b.linear(p + "routed_down_proj", {latent, h});
    out.routed_norm      = b.direct(p + "routed_norm", {latent}, QType::BF16);
    out.shared_w1        = b.linear(p + "shared/w1", {inter, h});
    out.shared_w2        = b.linear(p + "shared/w2", {h, inter});
    out.shortcut_norm    = b.direct(p + "shortcut_norm", {h}, QType::BF16);
    if (wide_residual_reader) {
        out.shortcut_reader = b.direct(p + "shortcut_reader", {t.residual.streams}, QType::BF16);
    }
    out.experts.resize(t.moe.experts);
    for (std::uint32_t e = 0; e < t.moe.experts; ++e) {
        const std::string ep = p + "experts/" + std::to_string(e) + "/";
        out.experts[e].w1   = b.parameter(ep + "w1", {inter, latent}, QType::MXFP4_E2M1_G32_E8M0, expert_residency);
        out.experts[e].w2   = b.parameter(ep + "w2", {latent, inter}, QType::MXFP4_E2M1_G32_E8M0, expert_residency);
    }
    return out;
}

IndexerWeights bind_indexer(Bindings& b, const Config& c, const std::string& p) {
    const auto& ix        = c.text.indexer;
    const std::uint64_t h = c.text.hidden_size;
    IndexerWeights out;
    out.q_input_norm      = b.direct(p + "q_input_norm", {h}, QType::BF16);
    out.q_input_norm_bias = b.direct(p + "q_input_norm/bias", {h}, QType::BF16);
    out.wq_b              = b.linear(p + "wq_b", {std::uint64_t(ix.heads) * ix.head_dim, h});
    out.wk                = b.linear(p + "wk", {ix.head_dim, h});
    out.weights_proj      = b.linear(p + "weights_proj", {ix.heads, h});
    out.k_norm            = b.direct(p + "k_norm", {ix.head_dim}, QType::BF16);
    out.k_norm_bias       = b.direct(p + "k_norm/bias", {ix.head_dim}, QType::BF16);
    return out;
}

BlockWeights bind_block(Bindings& b, const Config& c, std::uint32_t layer,
                        Residency expert_residency = Residency::Device) {
    const auto& t              = c.text;
    const std::uint64_t h      = t.hidden_size;
    const std::string p        = "text/layers/" + std::to_string(layer) + "/";
    BlockWeights out;
    out.attention_norm         = b.direct(p + "attention_norm", {h}, QType::BF16);
    out.attention_connection   = bind_connection(b, p + "attention_connection/", t.residual.streams);
    out.has_ffn                = t.ffn_layer_types[layer] != FfnKind::None;
    if (out.has_ffn) {
        out.ffn_norm           = b.direct(p + "ffn_norm", {h}, QType::BF16);
        out.ffn_connection     = bind_connection(b, p + "ffn_connection/", t.residual.streams);
    }
    out.is_gdp                 = t.layer_types[layer] == MixerKind::Gdp;

    if (out.is_gdp) {
        const auto& g = t.gdp;
        out.gdp.wq       = b.linear(p + "attention/wq", {g.key_width(), h});
        out.gdp.wk       = b.linear(p + "attention/wk", {g.k_width(), h});
        out.gdp.wv       = b.linear(p + "attention/wv", {g.v_width(), h});
        out.gdp.wo       = b.linear(p + "attention/wo", {h, g.value_width()});
        out.gdp.wo_gate  = b.linear(p + "attention/wo_gate", {g.value_width(), h});
        out.gdp.w_beta   = b.linear(p + "attention/w_beta", {std::uint64_t(g.value_heads) * g.householder, h});
        out.gdp.w_decay  = b.linear(p + "attention/w_decay", {g.value_heads, h});
        out.gdp.a_log    = b.direct(p + "attention/decay/A_log", {g.value_heads}, QType::BF16);
        out.gdp.dt_bias  = b.direct(p + "attention/decay/dt_bias", {g.value_heads}, QType::BF16);
        // The artifact stores the conv weights tap-major ([taps, channels]); the execution
        // Tensor {channels, taps} is tap-major in memory.
        out.gdp.q_conv1d = b.direct(p + "attention/q_conv1d", {g.conv_kernel, g.key_width()}, QType::BF16);
        out.gdp.k_conv1d = b.direct(p + "attention/k_conv1d", {g.conv_kernel, g.k_width()}, QType::BF16);
        out.gdp.v_conv1d = b.direct(p + "attention/v_conv1d", {g.conv_kernel, g.v_width()}, QType::BF16);
        out.gdp.o_norm   = b.direct(p + "attention/o_norm", {g.value_width()}, QType::BF16);
    } else {
        const auto& a = t.attention;
        out.dsa.wq    = b.linear(p + "attention/wq", {a.query_width(), h});
        out.dsa.wk    = b.linear(p + "attention/wk", {a.key_width(), h});
        out.dsa.wv    = b.linear(p + "attention/wv", {a.key_width(), h});
        out.dsa.wo    = b.linear(p + "attention/wo", {h, a.query_width()});
        out.has_indexer = layer < t.indexer.has_indexer.size() && t.indexer.has_indexer[layer];
        if (out.has_indexer) { out.indexer = bind_indexer(b, c, p + "attention/indexer/"); }
    }

    out.is_moe  = t.ffn_layer_types[layer] == FfnKind::Moe;
    if (out.has_ffn && !out.is_moe) {
        // The dense FFN intermediate width: the artifact's stored elements / hidden.
        const auto w1_name = p + "mlp/w1";
        const auto elements = b.elements(w1_name);
        if (elements % h != 0) { throw ArtifactError(w1_name + ": element count is not a multiple of the hidden size"); }
        const std::uint64_t intermediate = elements / h;
        out.dense.w1 = b.linear(w1_name, {intermediate, h});
        out.dense.w2 = b.linear(p + "mlp/w2", {h, intermediate});
    } else if (out.is_moe) {
        out.moe = bind_moe(b, c, p + "moe/", true, expert_residency);
    }
    return out;
}

MtpLayerWeights bind_mtp_layer(Bindings& b, const Config& c, std::uint32_t layer,
                               Residency expert_residency = Residency::Device) {
    const auto& t              = c.text;
    const std::uint64_t h      = t.hidden_size;
    const std::string p        = "mtp/layers/" + std::to_string(layer) + "/";
    MtpLayerWeights out;
    out.attention_norm = b.direct(p + "attention_norm", {h}, QType::BF16);
    out.ffn_norm       = b.direct(p + "ffn_norm", {h}, QType::BF16);
    const auto& a      = t.attention;
    out.attention.wq   = b.linear(p + "attention/wq", {a.query_width(), h});
    out.attention.wk   = b.linear(p + "attention/wk", {a.key_width(), h});
    out.attention.wv   = b.linear(p + "attention/wv", {a.key_width(), h});
    out.attention.wo   = b.linear(p + "attention/wo", {h, a.query_width()});
    out.has_indexer    = b.contains(p + "attention/indexer/wq_b");
    if (out.has_indexer) { out.indexer = bind_indexer(b, c, p + "attention/indexer/"); }
    if (c.mtp && c.mtp->is_moe) { out.moe = bind_moe(b, c, p + "moe/", false, expert_residency); }
    return out;
}

TextWeights bind_text(Bindings& b, const Config& c, bool load_vision, bool offload_experts) {
    const auto& t = c.text;
    const Residency expert_residency = offload_experts ? Residency::HostPinned : Residency::Device;
    TextWeights out;
    out.token_embedding        = b.direct("text/token_embedding", {t.vocab_size, t.hidden_size}, QType::BF16);
    out.output_head            = b.linear("text/output_head", {t.vocab_size, t.hidden_size});
    out.final_norm             = b.direct("text/final_norm", {t.hidden_size}, QType::BF16);
    out.wide_residual_readout  = b.direct("text/wide_residual_readout", {t.residual.streams}, QType::BF16);

    out.layers.resize(t.num_hidden_layers);
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        out.layers[layer] = bind_block(b, c, layer, expert_residency);
    }

    if (c.mtp) {
        MtpWeights mtp;
        mtp.layers.resize(c.mtp->layers);
        for (std::uint32_t layer = 0; layer < c.mtp->layers; ++layer) {
            mtp.layers[layer] = bind_mtp_layer(b, c, layer, expert_residency);
        }
        mtp.input_projection = b.linear("mtp/input_projection", {t.hidden_size, 2 * t.hidden_size});
        mtp.final_norm       = b.direct("mtp/final_norm", {t.hidden_size}, QType::BF16);
        mtp.embedding_norm   = b.direct("mtp/embedding_norm", {t.hidden_size}, QType::BF16);
        mtp.hidden_norm      = b.direct("mtp/hidden_norm", {t.hidden_size}, QType::BF16);
        out.mtp = std::move(mtp);
    }
    if (load_vision && c.vision) {
        const auto& v = *c.vision;
        const std::uint64_t vh = v.hidden_size;
        VisionWeights vision;
        vision.ln_pre       = b.direct("vision/ln_pre", {vh}, QType::BF16);
        vision.patch_conv   = b.direct("vision/patch_conv", {vh, v.num_channels, v.patch_size, v.patch_size},
                                       QType::BF16);
        vision.layers.resize(v.num_hidden_layers);
        for (std::uint32_t i = 0; i < v.num_hidden_layers; ++i) {
            const std::string p = "vision/transformer/layers/" + std::to_string(i) + "/";
            auto& l = vision.layers[i];
            l.attention_wq   = b.direct(p + "attention/wq", {vh, vh}, QType::BF16);
            l.attention_wk   = b.direct(p + "attention/wk", {vh, vh}, QType::BF16);
            l.attention_wv   = b.direct(p + "attention/wv", {vh, vh}, QType::BF16);
            l.attention_wo   = b.direct(p + "attention/wo", {vh, vh}, QType::BF16);
            l.attention_norm = b.direct(p + "attention_norm", {vh}, QType::BF16);
            l.ffn_norm       = b.direct(p + "ffn_norm", {vh}, QType::BF16);
            l.feed_forward_w1 = b.direct(p + "feed_forward/w1", {v.intermediate_size, vh}, QType::BF16);
            l.feed_forward_w2 = b.direct(p + "feed_forward/w2", {vh, v.intermediate_size}, QType::BF16);
            l.feed_forward_w3 = b.direct(p + "feed_forward/w3", {v.intermediate_size, vh}, QType::BF16);
        }
        vision.patch_merger          = b.direct("vision/patch_merger",
                                                {vh, vh * v.spatial_merge_size * v.spatial_merge_size}, QType::BF16);
        vision.pre_mm_projector_norm = b.direct("vision/pre_mm_projector_norm", {vh}, QType::BF16);
        vision.adapter_in            = b.direct("vision/adapter_in", {t.hidden_size, vh}, QType::BF16);
        vision.adapter_out           = b.direct("vision/adapter_out", {t.hidden_size, t.hidden_size}, QType::BF16);
        out.vision = std::move(vision);
    }
    return out;
}

DFlash2Weights bind_dflash2(Bindings& b, const DFlash2Config& d, const TextConfig& t) {
    const std::uint64_t h      = t.hidden_size;
    const std::uint64_t q      = d.attention.query_width();
    const std::uint64_t kv     = d.attention.key_width();
    const std::uint64_t head   = d.attention.head_dim;
    const std::uint64_t inter  = d.intermediate;
    const std::uint64_t taps   = d.conv_kernel;
    const std::uint64_t groups = h / d.conv_group;
    DFlash2Weights out;
    out.feature_projection = b.linear("dflash2/feature_projection", {h, d.feature_width(t.hidden_size)});
    out.context_norm       = b.direct("dflash2/context_norm", {h}, QType::BF16);
    out.final_norm         = b.direct("dflash2/final_norm", {h}, QType::BF16);
    out.layers.resize(d.layers);
    for (std::uint32_t i = 0; i < d.layers; ++i) {
        const std::string p = "dflash2/layers/" + std::to_string(i) + "/";
        auto& l             = out.layers[i];
        l.input_norm           = b.direct(p + "input_norm", {h}, QType::BF16);
        l.post_attention_norm  = b.direct(p + "post_attention_norm", {h}, QType::BF16);
        l.query                = b.linear(p + "attention/query", {q, h});
        l.key                  = b.linear(p + "attention/key", {kv, h});
        l.value                = b.linear(p + "attention/value", {kv, h});
        l.context_key          = b.linear(p + "attention/context_key", {kv, h});
        l.context_value        = b.linear(p + "attention/context_value", {kv, h});
        l.query_norm           = b.direct(p + "attention/query_norm", {head}, QType::BF16);
        l.key_norm             = b.direct(p + "attention/key_norm", {head}, QType::BF16);
        l.output               = b.linear(p + "attention/output", {h, q});
        l.gate                 = b.linear(p + "mlp/gate", {inter, h});
        l.up                   = b.linear(p + "mlp/up", {inter, h});
        l.down                 = b.linear(p + "mlp/down", {h, inter});
        l.attention_base       = b.direct(p + "attention_conv/base_kernel", {2, taps, h}, QType::BF16);
        l.attention_projection = b.linear(p + "attention_conv/kernel_projection", {2 * taps * groups, h});
        l.mlp_base             = b.direct(p + "mlp_conv/base_kernel", {2, taps, h}, QType::BF16);
        l.mlp_projection       = b.linear(p + "mlp_conv/kernel_projection", {2 * taps * groups, h});
    }
    out.selector_hidden      = b.direct("dflash2/candidate_selector/hidden_projection", {d.selector_rank, h}, QType::BF16);
    out.predecessor_codebook = b.direct("dflash2/candidate_selector/predecessor_codebook",
                                        {t.vocab_size, d.selector_rank}, QType::BF16);
    out.successor_codebook   = b.direct("dflash2/candidate_selector/successor_codebook",
                                        {t.vocab_size, d.selector_rank}, QType::BF16);
    return out;
}

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    TextWeights weights;
    FrontendResources resources;
    std::vector<PendingWeight> pending;
    std::size_t draft_first = 0;
    std::unique_ptr<artifact::Reader> draft_reader;
    std::optional<artifact::MaterializationPlan> draft_materialization;
    artifact::MaterializationPlan materialization;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }
const LoadOptions& LoadPlan::options() const { return impl_->options; }
std::size_t LoadPlan::parameter_count() const { return impl_->pending.size(); }
std::uint64_t LoadPlan::device_bytes() const {
    return impl_->materialization.device_capacity_bytes +
           (impl_->draft_materialization ? impl_->draft_materialization->device_capacity_bytes : 0U);
}
std::uint64_t LoadPlan::pinned_bytes() const {
    return impl_->materialization.pinned_capacity_bytes +
           (impl_->draft_materialization ? impl_->draft_materialization->pinned_capacity_bytes : 0U);
}

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

namespace {

// The text frontend resources bound from the artifact (the converter packed tokenizer.json,
// tokenizer_config.json and generation_config.json rendered from the checkpoint's tekken.json).
FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.generation_config_json = resource("generation_config.json");
    parse_resources(out, config);
    return out;
}

} // namespace

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    if (options.dflash2() && options.purpose == EnginePurpose::Generation) {
        if (options.draft_model.empty()) {
            throw ArtifactError("NemoChonk --spec dflash2 requires --draft-model FILE");
        }
        out->draft_reader   = std::make_unique<artifact::Reader>(options.draft_model);
        out->config.dflash2 = parse_dflash2_config(out->draft_reader->directory(), out->config.text);
    }
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    out->weights   = bind_text(bindings, out->config, out->options.vision, out->options.offload_experts);
    out->pending   = std::move(bindings.weights);
    out->resources = bind_resources(binder, out->config);
    if (out->config.dflash2) {
        artifact::Binder draft_binder(*out->draft_reader);
        (void)draft_binder.use("text/output_head", "dflash2/final_hidden");
        Bindings draft(draft_binder, out->pending.size());
        out->draft_first     = out->pending.size();
        out->weights.dflash2 = bind_dflash2(draft, *out->config.dflash2, out->config.text);
        for (auto& weight : draft.weights) { out->pending.push_back(std::move(weight)); }
        out->draft_materialization = std::move(draft_binder).finish();
    }
    out->materialization = std::move(binder).finish();
    out->info.name = reader.directory().metadata.value(
        "name", std::string(architecture_name(Architecture::NemoChonk)));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    if (out->draft_reader) { out->info.draft_artifact_id = out->draft_reader->artifact_id(); }
    return LoadPlan(std::move(out));
}

Model::Model(Config config, LoadOptions options, TextWeights weights, FrontendResources resources,
             std::vector<BoundWeight> bound, InstanceInfo info,
             artifact::MaterializedArtifact backing,
             std::optional<artifact::MaterializedArtifact> draft_backing)
    : backing_(std::move(backing)), draft_backing_(std::move(draft_backing)),
      config_(std::move(config)), options_(options), weights_(std::move(weights)),
      resources_(std::move(resources)), bound_(std::move(bound)), info_(std::move(info)) {}
Model::~Model() = default;

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data                      = std::move(plan.impl_);
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer);
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (data->draft_materialization) {
        StartupObserver draft_observer;
        if (observer != nullptr && observer->callback) {
            draft_observer.callback = [observer](const StartupEvent& event) {
                StartupEvent renamed = event;
                if (renamed.phase == StartupPhase::WeightsMaterialize) {
                    renamed.phase = StartupPhase::DraftWeightsMaterialize;
                }
                observer->callback(renamed);
            };
        }
        draft_backing = artifact::materialize(
            *data->draft_reader, std::move(*data->draft_materialization), device, &draft_observer);
    }
    std::vector<BoundWeight> bound;
    bound.reserve(data->pending.size());
    for (std::size_t i = 0; i < data->pending.size(); ++i) {
        auto& item = data->pending[i];
        BoundWeight weight;
        weight.name = item.reference.name;
        weight.view = artifact::bind_view(
            item.reference, (draft_backing && i >= data->draft_first) ? *draft_backing : backing);
        bound.push_back(std::move(weight));
    }
    return std::unique_ptr<Model>(new Model(std::move(data->config), std::move(data->options),
                                            std::move(data->weights), std::move(data->resources),
                                            std::move(bound), std::move(data->info),
                                            std::move(backing), std::move(draft_backing)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace infernix::models::nemochonk
