#pragma once

// Hy4.1 Flash immutable model data: the checked configuration and the resident weights, by artifact name.

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "core/weight_view.h"
#include "models/hy4_flash/config.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix {
struct DeviceContext;
struct StartupObserver;
} // namespace infernix

namespace infernix::models::hy4_flash {

class LoadPlan;

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    /// Layers [0, layers()) are resident: all of them, or the prefix a debug load asked for.
    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }
    /// The logical tensor's view; throws std::out_of_range with the name.
    [[nodiscard]] const WeightView& weight(const std::string& name) const;
    /// The expert bank object's planes.
    [[nodiscard]] ExpertBankPlanes experts(const std::string& name) const;
    /// A text resource's bytes ("tokenizer.json"); throws std::out_of_range.
    [[nodiscard]] std::string_view resource(const std::string& role) const;
    /// The Engram's token compression map, one id per vocabulary row.
    [[nodiscard]] std::span<const std::int32_t> token_map() const noexcept { return token_map_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept { return backing_.stats(); }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
    Model() = default;

    artifact::MaterializedArtifact backing_; // before the views into it
    Config config_;
    std::uint32_t layers_ = 0;
    std::string name_;
    std::map<std::string, WeightView> weights_;
    std::map<std::string, std::string_view> resources_;
    std::vector<std::int32_t> token_map_;
};

} // namespace infernix::models::hy4_flash
