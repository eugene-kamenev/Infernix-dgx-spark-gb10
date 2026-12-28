#pragma once

// The DFly2.1 drafter's weights: a companion artifact (component "dfly", target "text"). It has no embedding, no
// output head and no history of its own.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "models/hy4_flash/config.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/matrices.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::hy4_flash::dfly {

inline constexpr std::int32_t kLayers    = 5;
inline constexpr std::int32_t kMaxDrafts = 7; // rows of a block, and drafted tokens a round
inline constexpr std::int32_t kMlpWidth  = 9216;
inline constexpr std::int32_t kRank      = 128;

struct DraftLayer {
    Tensor attention_norm, attention_post_norm, ffn_norm;
    execution::AttentionParameters attention;
    Weight gate_up, down;
};

struct Companion {
    std::int32_t mask_token = 0;
    float eps               = 0;
    std::array<DraftLayer, kLayers> layers;
    Tensor final_norm;
    Weight fusion; // [H, 2 H], input [embedding; hidden]
    Tensor fusion_embedding_norm, fusion_hidden_norm, fusion_gates[3];
    // The correction's gate rows, then its up rows, by input half: the hidden half runs once for the whole block.
    Weight correction_hidden, correction_embedding; // [2 H, H] each
    Weight correction_down, correction_output;      // [128, H], [V, 128]
    Tensor correction_hidden_norm, correction_embedding_norm, slot_scale;
    Tensor confidence_weight, confidence_bias;

    Companion()                            = default;
    Companion(const Companion&)            = delete;
    Companion& operator=(const Companion&) = delete;

private:
    friend std::unique_ptr<Companion> load_companion(const artifact::Reader&, const Config&, DeviceContext&);
    artifact::MaterializedArtifact backing_;
    std::vector<artifact::ParameterReference> references_;
    std::map<std::string, WeightView> views_;
};

/// The matrices of the drafter's blocks. All others are BF16 whatever the preset.
[[nodiscard]] std::vector<MatrixDemand> companion_matrices();

struct CompanionPlan {
    std::uint64_t device_bytes = 0;     ///< what load_companion takes
    std::vector<StoredMatrix> matrices; ///< companion_matrices() as stored
};
/// From the directory alone. Throws artifact::ArtifactError unless the companion is exactly the form this drafter computes, for
/// `target`; so does load_companion.
[[nodiscard]] CompanionPlan plan_companion(const artifact::Reader& reader, const Config& target);
[[nodiscard]] std::unique_ptr<Companion> load_companion(const artifact::Reader& reader, const Config& target, DeviceContext& device);

} // namespace infernix::models::hy4_flash::dfly
