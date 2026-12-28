#pragma once

#include "models/hy4_flash/config.h"
#include "models/hy4_flash/matrices.h"
#include "models/hy4_flash/model.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::hy4_flash {

/// True when the artifact's text component is Hy4.1 Flash.
[[nodiscard]] bool is_hy4_flash(const artifact::Reader& reader);

struct LoadOptions {
    std::uint32_t layers = 0; ///< bring-up: only the first `layers` decoder layers; 0 loads every one
};

/// The cold plan: configuration and every tensor's demand. Nothing is read to the device yet, so
/// device_bytes() is what a caller budgets before it commits to the load.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] std::uint32_t layers() const;
    [[nodiscard]] std::uint64_t device_bytes() const;
    /// Bytes of the routed expert banks among device_bytes().
    [[nodiscard]] std::uint64_t expert_bytes() const;
    [[nodiscard]] std::size_t tensor_count() const;
    /// The matrices and the formats they are stored in.
    [[nodiscard]] const std::vector<StoredMatrix>& matrices() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
};

/// Binds every tensor of the text component with its exact shape and in a format the program computes with, and refuses an artifact that holds a text
/// tensor this program does not read (a full plan only: expert_input_scales is a known extra).
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

} // namespace infernix::models::hy4_flash
