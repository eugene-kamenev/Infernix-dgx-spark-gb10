#pragma once

// Start-up steps the three model families' constructions share (construct_model, construct_qwen4,
// construct_inkling2): plain functions over the values each passes, so each family keeps its own
// sequence and only the step's logic and its observable texts live here once. Sizing formulas
// shared by Engine::plan live in engine_plan.h; the Host-memory ledger's in expert_memory.h.

#include "artifact/formats.h"
#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "infernix/types.h"
#include "models/ablate/binding.h"
#include "runtime/prefix_cache/persist_result.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::runtime {

// The extra VRAM headroom an automatic KV capacity retries with, once, when the startup CUDA Graphs needed more device
// memory than their allowance left (the driver's per-executable cost varies): fewer KV pages. The allowance is measured
// at 2.2-4.1 MiB an executable, and 1 GiB covers the largest graph set (~274 MiB) several times (NInfer 193675826's
// calibration retry, adapted).
inline constexpr std::size_t kGraphRetryHeadroomBytes = std::size_t{1} << 30;

// Refusals the families' starts share, word for word.
inline constexpr const char* kMaxConcurrencyRange = "Engine max_concurrency must be in [1,8]";
inline constexpr const char* kMaxContextAutoOffloaded =
    "--max-context auto sizes one request to the whole KV cache, which offloaded experts share the VRAM "
    "with (their expert cache would shrink to nothing): give --max-context N (infernix-serve --plan "
    "reports the largest that fits)";
inline constexpr const char* kMaxContextAutoScoring = "--max-context auto sizes a generation server: causal scoring takes N";
inline constexpr const char* kMaxContextNoFit = "--max-context auto: no context fits beside the weights in the free VRAM";

// Appends each byte as two lower-case hex digits.
void append_hex(std::string& out, std::span<const std::byte> bytes);
void append_hex(std::string& out, std::span<const std::uint8_t> bytes);

// The LoadSummary record of a prefix cache file's restore at startup.
[[nodiscard]] LoadSummary::PrefixCacheRestore restore_summary(const prefix_cache::PersistResult& loaded);

// The LoadSummary's read and upload figures: a start that took a kept Model (`reused`) read and uploaded nothing.
// `draft`: a DFlash2 companion's own materialization, loaded serially after the main one: its bytes, counts and upload
// time add, the staging peak is the larger of the two (the staging is reused one after the other).
void fill_load_stats(LoadSummary& summary, const artifact::MaterializationStats& stats, bool reused,
                     std::chrono::steady_clock::time_point start,
                     const artifact::MaterializationStats* draft = nullptr);

// The model facts every family's ModelMetadata starts from (/v1/models).
[[nodiscard]] ModelMetadata base_metadata(std::string model_id, std::uint64_t vocab_size, std::uint64_t embedding_size,
                                          std::uint64_t native_context);

// --ablate (docs/ablate.md): the startup log names the cut applied, and warns when the sidecar names another artifact
// than `loaded` as the one its direction was fitted on (the geometry matches, so it loads, but it was not measured
// there). Nothing without a sidecar.
void report_ablate_sidecar(const EngineOptions& options, const models::AblateSidecarBinding* ablate,
                           const artifact::ArtifactId& loaded);

// --dynamic-ablation on (docs/ablate.md#dynamic-ablation): the startup log states the rule the gate applies.
void report_ablation_gate(const EngineOptions& options, const artifact::AblateSidecar::Gate& gate);

// --chat-template's file, whole; std::invalid_argument where it cannot be read.
[[nodiscard]] inline std::string read_chat_template(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("cannot read the chat template " + path.string()); }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace infernix::runtime
