#include "models/hy4_flash/dfly/companion.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/hy4_flash/execution/forward.h"

#include <optional>
#include <set>
#include <string_view>
#include <utility>

namespace infernix::models::hy4_flash::dfly {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::Residency;
using artifact::Shape;

struct Bound {
    artifact::Binder binder;
    std::vector<artifact::ParameterReference> tensors;
    explicit Bound(const artifact::Reader& reader) : binder(reader) {}
    void add(const std::string& name, Shape shape, std::optional<QType> format) {
        tensors.push_back(binder.parameter(name, std::move(shape), Residency::Device, format));
    }
    void bf16(const std::string& name, Shape shape) { add(name, std::move(shape), QType::BF16); }
};

const Json& checked_config(const artifact::Reader& reader, const Config& target) {
    if (reader.directory().bindings.contains("dfly/correction/gate")) {
        throw ArtifactError("dfly: an earlier version of the converter wrote this drafter, with matrices the program would have to rearrange; "
                            "convert it again (python3 -m tools.convert --recipe hy4_1_flash_dfly --components dfly)");
    }
    const auto& component = reader.directory().component("dfly");
    const Json& c         = component.config;
    // Every field changes the computation, so each must hold the one value implemented here.
    const Json want = {{"attn_causal", true}, {"attn_post_proj_norm", true}, {"block_size", kMaxDrafts + 1},
                       {"confidence_head_with_lc", true}, {"context_local_window", nullptr}, {"enable_confidence_head", true},
                       {"enable_hidden_correction", false}, {"enable_ihc", false}, {"enable_logit_correction", true},
                       {"has_own_lm_head", false}, {"intermediate_size", kMlpWidth}, {"logit_correction_intermediate_size", kHidden},
                       {"logit_correction_num_slots", kMaxDrafts}, {"logit_correction_rank", kRank}, {"mlp_type", "dense"},
                       {"mtp_fusion", "fuse012"}, {"num_hidden_layers", kLayers}, {"sample_from_anchor", true},
                       {"target_index_layer", execution::kDraftedRowLayers}, {"target_kv_layers", execution::kDraftedRowLayers},
                       {"target_index_topk", 4 * ops::kGroupListEntries}};
    if (!component.target || *component.target != "text") { throw ArtifactError("dfly: the companion must target \"text\""); }
    for (const auto& [key, value] : want.items()) {
        if (!c.contains(key) || c.at(key) != value) { throw ArtifactError("dfly: unsupported " + key); }
    }
    const Json& t = c.at("target_config");
    if (t.at("hidden_size") != kHidden || t.at("vocab_size") != target.vocab_size || t.at("num_hidden_layers") != target.num_hidden_layers) {
        throw ArtifactError("dfly: the companion belongs to another target");
    }
    const auto mask = c.at("mask_token_id").get<std::int64_t>();
    if (mask < 0 || mask >= target.vocab_size) { throw ArtifactError("dfly: mask_token_id is outside the vocabulary"); }
    return c;
}

void bind(Bound& b, const Config& target) {
    constexpr std::uint64_t h = kHidden, heads = kSparseHeads;
    for (const auto& matrix : companion_matrices()) {
        for (const auto& part : matrix.parts) { b.add(part.name, {part.rows, matrix.columns}, {}); }
    }
    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "dfly/layers/" + std::to_string(i) + "/", a = p + "attention/";
        for (const char* norm : {"attention_norm", "attention_post_norm", "ffn_norm"}) { b.bf16(p + norm, {h}); }
        b.bf16(a + "q_a_norm", {kQueryLatent});
        b.bf16(a + "kv_a_norm", {ops::kLatentValueWidth});
        b.add(a + "sink", {heads}, QType::FP32);
    }
    b.bf16("dfly/final_norm", {h});
    b.bf16("dfly/fusion/projection", {h, 2 * h});
    for (const char* role : {"embedding_norm", "hidden_norm", "gate", "gate1", "gate2"}) { b.bf16(std::string("dfly/fusion/") + role, {h}); }
    b.bf16("dfly/correction/hidden_gate_up", {2 * h, h});
    b.bf16("dfly/correction/embedding_gate_up", {2 * h, h});
    b.bf16("dfly/correction/down", {kRank, h});
    b.bf16("dfly/correction/output", {target.vocab_size, kRank});
    b.bf16("dfly/correction/embedding_norm", {h});
    b.bf16("dfly/correction/hidden_norm", {h});
    b.bf16("dfly/correction/slot_scale", {kMaxDrafts});
    b.bf16("dfly/confidence/weight", {1, h + kRank});
    b.bf16("dfly/confidence/bias", {1});
}

} // namespace

std::vector<MatrixDemand> companion_matrices() {
    constexpr std::uint64_t h = kHidden, heads = kSparseHeads, values = heads * kHeadWidth, latent = ops::kLatentValueWidth;
    std::vector<MatrixDemand> out;
    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "dfly/layers/" + std::to_string(i) + "/", a = p + "attention/";
        out.push_back({{{a + "q_a", kQueryLatent}}, h});
        out.push_back({{{a + "q_b", values}}, kQueryLatent});
        out.push_back({{{a + "kv_a", kKeyValueWidth}}, h});
        out.push_back({{{a + "key_b", heads * 192}}, latent, MatrixUse::Latent});
        out.push_back({{{a + "value_b", values}}, latent, MatrixUse::Latent});
        out.push_back({{{a + "output_gate", values}}, h});
        out.push_back({{{a + "output", h}}, values});
        out.push_back({{{p + "mlp/gate", kMlpWidth}, {p + "mlp/up", kMlpWidth}}, h});
        out.push_back({{{p + "mlp/down", h}}, kMlpWidth});
    }
    return out;
}

CompanionPlan plan_companion(const artifact::Reader& reader, const Config& target) {
    (void)checked_config(reader, target);
    CompanionPlan out;
    out.matrices = stored_matrices(reader, companion_matrices());
    Bound b(reader);
    bind(b, target);
    out.device_bytes = std::move(b.binder).finish().device_capacity_bytes;
    return out;
}

std::unique_ptr<Companion> load_companion(const artifact::Reader& reader, const Config& target, DeviceContext& device) {
    const Json& c = checked_config(reader, target);
    (void)stored_matrices(reader, companion_matrices());
    Bound b(reader);
    bind(b, target);
    std::set<std::string_view> read;
    for (const auto& tensor : b.tensors) { read.insert(tensor.name); }
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!read.contains(name)) { throw ArtifactError(name + ": the drafter does not read this tensor"); }
    }
    auto out        = std::make_unique<Companion>();
    out->references_ = std::move(b.tensors);
    out->backing_   = artifact::materialize(reader, std::move(b.binder).finish(), device, nullptr);
    for (const auto& tensor : out->references_) { out->views_.emplace(tensor.name, artifact::bind_view(tensor, out->backing_)); }
    out->mask_token = c.at("mask_token_id").get<std::int32_t>();
    out->eps        = c.at("rms_norm_eps").get<float>();

    const auto tensor = [&](const std::string& name, std::initializer_list<std::int32_t> shape) {
        return weight_tensor(out->views_.at(name), shape);
    };
    const auto matrix = [&](std::initializer_list<std::string> names) {
        WeightView view;
        for (const auto& name : names) {
            const WeightView& part = out->views_.at(name);
            if (view.shape.empty()) {
                view.shape = part.shape;
            } else {
                view.shape[0] += part.shape[0];
            }
            view.parts.insert(view.parts.end(), part.parts.begin(), part.parts.end());
        }
        return device_native_weight(view);
    };
    const auto latent = [&](const std::string& name) -> ops::LatentMatrix {
        const Weight w = matrix({name});
        if (w.qtype == QType::BF16) { return {w.qdata, nullptr}; }
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) { return {w.qdata, w.scales}; }
        throw ArtifactError(name + ": latent attention takes BF16 or row-scaled FP8 head matrices");
    };
    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "dfly/layers/" + std::to_string(i) + "/", a = p + "attention/";
        DraftLayer& l         = out->layers[static_cast<std::size_t>(i)];
        l.attention_norm      = tensor(p + "attention_norm", {kHidden});
        l.attention_post_norm = tensor(p + "attention_post_norm", {kHidden});
        l.ffn_norm            = tensor(p + "ffn_norm", {kHidden});
        l.gate_up             = matrix({p + "mlp/gate", p + "mlp/up"});
        l.down                = matrix({p + "mlp/down"});
        auto& at              = l.attention;
        at.heads              = kSparseHeads;
        at.q_a                = matrix({a + "q_a"});
        at.q_a_norm           = tensor(a + "q_a_norm", {kQueryLatent});
        at.q_b                = matrix({a + "q_b"});
        at.kv_a               = matrix({a + "kv_a"});
        at.kv_a_norm          = tensor(a + "kv_a_norm", {ops::kLatentValueWidth});
        at.key_b              = latent(a + "key_b");
        at.value_b            = latent(a + "value_b");
        at.output_gate        = matrix({a + "output_gate"});
        at.output             = matrix({a + "output"});
        at.sink               = tensor(a + "sink", {kSparseHeads});
    }
    out->final_norm            = tensor("dfly/final_norm", {kHidden});
    out->fusion                = matrix({"dfly/fusion/projection"});
    out->fusion_embedding_norm = tensor("dfly/fusion/embedding_norm", {kHidden});
    out->fusion_hidden_norm    = tensor("dfly/fusion/hidden_norm", {kHidden});
    out->fusion_gates[0]       = tensor("dfly/fusion/gate", {kHidden});
    out->fusion_gates[1]       = tensor("dfly/fusion/gate1", {kHidden});
    out->fusion_gates[2]       = tensor("dfly/fusion/gate2", {kHidden});
    out->correction_hidden         = matrix({"dfly/correction/hidden_gate_up"});
    out->correction_embedding      = matrix({"dfly/correction/embedding_gate_up"});
    out->correction_down           = matrix({"dfly/correction/down"});
    out->correction_output         = matrix({"dfly/correction/output"});
    out->correction_hidden_norm    = tensor("dfly/correction/hidden_norm", {kHidden});
    out->correction_embedding_norm = tensor("dfly/correction/embedding_norm", {kHidden});
    out->slot_scale                = tensor("dfly/correction/slot_scale", {kMaxDrafts});
    out->confidence_weight         = tensor("dfly/confidence/weight", {kHidden + kRank});
    out->confidence_bias           = tensor("dfly/confidence/bias", {1});
    return out;
}

} // namespace infernix::models::hy4_flash::dfly
