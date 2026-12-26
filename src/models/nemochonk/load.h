#pragma once

#include "models/nemochonk/config.h"
#include "models/nemochonk/model.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace infernix {
struct DeviceContext;
struct StartupObserver;
namespace artifact { class Reader; }
}

namespace infernix::models::nemochonk {

// True when the artifact's text component is NemoChonk (NemoChonkForCausalLM / nemochonk_text).
[[nodiscard]] bool is_nemochonk(const artifact::Reader& reader);

// The cold load plan for a NemoChonk artifact: the parsed configuration, the bound weight
// declarations and the materialization plan.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    [[nodiscard]] std::size_t parameter_count() const;
    [[nodiscard]] std::uint64_t device_bytes() const;
    [[nodiscard]] std::uint64_t pinned_bytes() const;
    // The text frontend resources bound at plan time (the Tekken tokenizer built from the
    // artifact's tokenizer.json / tokenizer_config.json / generation_config.json).
    [[nodiscard]] const FrontendResources& resources() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});

[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                                DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::nemochonk
