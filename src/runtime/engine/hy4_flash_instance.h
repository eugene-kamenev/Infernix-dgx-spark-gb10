#pragma once

// The Hy4.1 Flash model instance behind the public Engine: resident weights, its own frontend and its
// Program, driven by the common EngineCore for text, one conversation at a time, or by CausalScoreCore for scores.

#include "artifact/reader.h"
#include "infernix/types.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/frontend/frontend.h"
#include "models/hy4_flash/model.h"
#include "models/hy4_flash/program/engine_program.h"
#include "runtime/engine/kv_capacity.h"

#include <memory>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct Hy4FlashInstance {
    using ModelContract = models::hy4_flash::RuntimeTypes;

    std::unique_ptr<models::hy4_flash::Model> model;
    const models::hy4_flash::execution::Parameters parameters;
    models::hy4_flash::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::hy4_flash::EngineProgram> program;

    Hy4FlashInstance(std::unique_ptr<models::hy4_flash::Model> model, models::hy4_flash::Frontend frontend,
                     const EngineOptions& options);
};

struct ConstructedHy4Flash {
    std::unique_ptr<Hy4FlashInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

/// Fills the defaults and refuses what this model's route does not have.
[[nodiscard]] EngineOptions normalize_hy4_flash_options(EngineOptions options);

/// Loads the model, or with `planned` only prices it.
[[nodiscard]] ConstructedHy4Flash construct_hy4_flash(const EngineOptions& options, DeviceContext& device,
                                                      EnginePlan* planned = nullptr);

} // namespace infernix::runtime
