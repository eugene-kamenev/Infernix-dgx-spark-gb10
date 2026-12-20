#pragma once

// The NemoChonk (Mistral 5 Nano) model instance behind the public Engine: its resident model,
// native parameters, its own frontend (the Mistral V15 chat encoding and the Tekken tokenizer)
// and its Program. The Engine drives it with the common EngineCore.

#include "artifact/reader.h"
#include "infernix/types.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/model.h"
#include "models/nemochonk/program/program.h"
#include "runtime/engine/kv_capacity.h"

#include <filesystem>
#include <memory>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct NemoChonkInstance {
    using ModelContract = models::nemochonk::RuntimeTypes;

    std::unique_ptr<models::nemochonk::Model> model;
    const models::nemochonk::execution::Parameters parameters;
    models::nemochonk::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::nemochonk::Program> program;

    NemoChonkInstance(std::unique_ptr<models::nemochonk::Model> model, const EngineOptions& options);
    ~NemoChonkInstance();
    NemoChonkInstance(const NemoChonkInstance&)            = delete;
    NemoChonkInstance& operator=(const NemoChonkInstance&) = delete;
};

struct ConstructedNemoChonk {
    std::unique_ptr<NemoChonkInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// True when the artifact's text component is NemoChonkForCausalLM.
[[nodiscard]] bool artifact_is_nemochonk(const artifact::Reader& reader);

// The options this slice runs: no speculative drafting, no lossless route, no vision yet; the
// defaults of max_context (the Engine's), prefill_chunk (256 columns) and max_concurrency.
[[nodiscard]] EngineOptions normalize_nemochonk_options(EngineOptions options);

[[nodiscard]] ConstructedNemoChonk construct_nemochonk(const EngineOptions& options, DeviceContext& device,
                                                       EnginePlan* plan = nullptr);

} // namespace infernix::runtime
