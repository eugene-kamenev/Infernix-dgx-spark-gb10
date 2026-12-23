#pragma once

// NemoChonk (Mistral 5 Nano) immutable model data: the parsed configuration, the loaded weights
// and the instance info.

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/frontend/resources.h"
#include "models/nemochonk/weights.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix {
struct DeviceContext;      // core/device.h
struct StartupObserver;    // infernix/types.h
namespace artifact { class Reader; }
}

namespace infernix::models::nemochonk {

struct InstanceInfo {
    std::string name;
    std::string metadata_json;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
    std::optional<artifact::ArtifactId> draft_artifact_id;
};

class LoadPlan;

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    Model(Config config, LoadOptions options, TextWeights weights, FrontendResources resources,
          std::vector<BoundWeight> bound, InstanceInfo info, artifact::MaterializedArtifact backing,
          std::optional<artifact::MaterializedArtifact> draft_backing);

    // The backing is declared before the views into it, so the views are destroyed first.
    artifact::MaterializedArtifact backing_;
    std::optional<artifact::MaterializedArtifact> draft_backing_;
    Config config_;
    LoadOptions options_;
    TextWeights weights_;
    FrontendResources resources_;
    std::vector<BoundWeight> bound_;
    InstanceInfo info_;
};

} // namespace infernix::models::nemochonk
