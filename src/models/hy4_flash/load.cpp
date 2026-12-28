#include "models/hy4_flash/load.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/views.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

bool is_hy4_flash(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    return config.is_object() && config.value("model_type", artifact::Json()) == "hy4_flash" &&
           config.value("architectures", artifact::Json()) == artifact::Json::array({"HYV4FlashForCausalLM"});
}

struct LoadPlan::Impl {
    const artifact::Reader* reader = nullptr;
    Config config;
    std::uint32_t layers = 0;
    std::string name;
    std::vector<artifact::ParameterReference> tensors;
    std::vector<StoredMatrix> matrices;
    std::map<std::string, std::string_view> resources;
    std::vector<std::int32_t> token_map;
    std::uint64_t expert_bytes = 0;
    artifact::MaterializationPlan materialization;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
const Config& LoadPlan::config() const { return impl_->config; }
std::uint32_t LoadPlan::layers() const { return impl_->layers; }
std::uint64_t LoadPlan::device_bytes() const { return impl_->materialization.device_capacity_bytes; }
std::uint64_t LoadPlan::expert_bytes() const { return impl_->expert_bytes; }
const std::vector<StoredMatrix>& LoadPlan::matrices() const { return impl_->matrices; }
std::size_t LoadPlan::tensor_count() const { return impl_->tensors.size(); }

namespace {

class Bindings {
public:
    Bindings(artifact::Binder& binder, std::vector<artifact::ParameterReference>& out) : binder_(binder), out_(out) {}

    // stored_matrices() has checked the formats.
    void matrix(const MatrixDemand& matrix) {
        for (const auto& part : matrix.parts) { add(part.name, {part.rows, matrix.columns}, {}); }
    }
    void bf16(const std::string& name, Shape shape) { add(name, std::move(shape), QType::BF16); }
    void fp32(const std::string& name, Shape shape) { add(name, std::move(shape), QType::FP32); }
    void experts(const std::string& name, Shape shape) { add(name, std::move(shape), QType::NVFP4_MUL); }

private:
    void add(const std::string& name, Shape shape, std::optional<QType> format) {
        out_.push_back(binder_.parameter(name, std::move(shape), Residency::Device, format));
    }
    artifact::Binder& binder_;
    std::vector<artifact::ParameterReference>& out_;
};

// What a layer holds beside its matrices.
void bind_layer(Bindings& b, const Config& c, std::uint32_t layer) {
    constexpr std::uint64_t h = kHidden, s = kStreams, w = kExpertWidth, e = kExperts;
    const std::string p       = "text/layers/" + std::to_string(layer) + "/";
    const std::uint64_t heads = static_cast<std::uint64_t>(c.heads(layer));
    for (const char* mix : {"attention_mix/", "ffn_mix/"}) {
        b.fp32(p + mix + "weight", {2 * s, s * h});
        b.fp32(p + mix + "bias", {2 * s});
        b.fp32(p + mix + "scale", {2});
    }
    for (const char* norm : {"attention_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"}) { b.bf16(p + norm, {h}); }

    const std::string a = p + "attention/";
    b.bf16(a + "q_a_norm", {kQueryLatent});
    b.bf16(a + "kv_a_norm", {512});
    b.fp32(a + "sink", {heads});
    if (c.sparse(layer)) {
        const std::string i = p + "indexer/";
        b.bf16(i + "token_key_norm", {128});
        b.fp32(i + "pool_value", {128, 128});
        b.fp32(i + "pool_gate", {128, 128});
        b.fp32(i + "pool_position_bias", {4, 128});
        b.fp32(i + "group_key_norm", {128});
    }
    if (!c.dense_ffn[layer]) {
        const std::string m = p + "moe/";
        b.fp32(m + "router_bias", {e});
        b.experts(m + "experts", {e, w, w});
    }
    if (c.engram_index(layer) >= 0) {
        const std::string g = p + "engram/";
        for (const char* role : {"key_norm", "query_norm", "stream_scale"}) { b.bf16(g + role, {s, h}); }
        b.bf16(g + "bias", {s + 1, h});
        b.bf16(g + "gamma", {h});
        b.bf16(g + "head_norm", {kEngramHeads, kEngramWidth});
    }
}

} // namespace

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (name.ends_with("/engram/key_bias")) {
            throw ArtifactError("Hy4.1 Flash: an earlier version of the converter wrote this model, with tensors the program would have to join. "
                                "Convert it again (python3 -m tools.convert --recipe hy4_1_flash_nvfp4)");
        }
    }
    auto out    = std::make_unique<LoadPlan::Impl>();
    out->reader = &reader;
    out->config = parse_config(reader.directory());
    const Config& c = out->config;
    if (options.layers > c.num_hidden_layers) { throw std::invalid_argument("hy4_flash: more layers than the model has"); }
    out->layers = options.layers == 0 ? c.num_hidden_layers : options.layers;
    out->name   = reader.directory().metadata.value("name", std::string("Hy4.1-Flash"));

    artifact::Binder binder(reader);
    Bindings b(binder, out->tensors);
    const auto matrices = text_matrices(c, out->layers);
    out->matrices       = stored_matrices(reader, matrices);
    for (const auto& matrix : matrices) { b.matrix(matrix); }
    b.bf16("text/final_norm", {kHidden});
    b.fp32("text/final_mix/weight", {kStreams, kStreams * kHidden});
    b.fp32("text/final_mix/bias", {kStreams});
    b.fp32("text/final_mix/scale", {1});
    for (std::uint32_t layer = 0; layer < out->layers; ++layer) { bind_layer(b, c, layer); }

    if (out->layers == c.num_hidden_layers) {
        std::set<std::string_view> read;
        for (const auto& tensor : out->tensors) { read.insert(tensor.name); }
        for (const auto& [name, binding] : reader.directory().bindings) {
            if (name.starts_with("text/") && !read.contains(name) && !name.ends_with("/moe/expert_input_scales")) {
                throw ArtifactError(name + ": the program does not read this tensor");
            }
        }
    }
    for (const char* role : {"tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"}) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        out->resources.emplace(role, std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    }
    const auto map = binder.host_object(binder.resource("text", "engram_token_map.i32"));
    if (map.size() != std::size_t{c.vocab_size} * 4) { throw ArtifactError("engram_token_map.i32 must map every token"); }
    out->token_map.resize(c.vocab_size);
    std::memcpy(out->token_map.data(), map.data(), map.size());
    for (const auto id : out->token_map) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= c.vocab_size) { throw ArtifactError("engram_token_map.i32 is out of range"); }
    }
    // The hash is defined in signed 64-bit integers; mapped ids must keep every product below 2^63.
    const auto greatest = static_cast<std::uint64_t>(std::max<std::int32_t>(1, std::ranges::max(out->token_map)));
    for (const auto& layer : c.engram.layers) {
        for (const auto m : layer.multipliers) {
            if (m > ((std::uint64_t{1} << 63) - 1) / greatest) { throw ArtifactError("an Engram hash multiplier would overflow"); }
        }
    }
    for (const auto& tensor : out->tensors) {
        if (tensor.name.ends_with("/moe/experts")) {
            const std::uint64_t shape[3] = {kExperts, kExpertWidth, kExpertWidth};
            out->expert_bytes += weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16, shape).bytes;
        }
    }
    out->materialization = std::move(binder).finish();
    return LoadPlan(std::move(out));
}

Model::~Model() = default;

const WeightView& Model::weight(const std::string& name) const {
    const auto found = weights_.find(name);
    if (found == weights_.end()) { throw std::out_of_range("hy4_flash: no resident tensor " + name); }
    return found->second;
}

ExpertBankPlanes Model::experts(const std::string& name) const {
    const WeightView& view = weight(name);
    if (view.parts.size() != 1 || !is_complete_weight(view)) { throw std::invalid_argument(name + ": not one whole bank"); }
    return expert_bank_planes(*view.parts.front().parent);
}

std::string_view Model::resource(const std::string& role) const {
    const auto found = resources_.find(role);
    if (found == resources_.end()) { throw std::out_of_range("hy4_flash: no text resource " + role); }
    return found->second;
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device, const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data      = std::move(plan.impl_);
    auto out       = std::unique_ptr<Model>(new Model());
    out->config_    = std::move(data->config);
    out->layers_    = data->layers;
    out->name_      = std::move(data->name);
    out->resources_ = std::move(data->resources); // the views keep: host objects move into the backing
    out->token_map_ = std::move(data->token_map);
    out->backing_   = artifact::materialize(*data->reader, std::move(data->materialization), device, observer);
    for (const auto& tensor : data->tensors) {
        out->weights_.emplace(tensor.name, artifact::bind_view(tensor, out->backing_));
    }
    return out;
}

} // namespace infernix::models::hy4_flash
