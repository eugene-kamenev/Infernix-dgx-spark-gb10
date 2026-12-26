#include "runtime/engine/instance_common.h"

#include "runtime/engine/diagnostics.h"

#include <algorithm>
#include <utility>

namespace infernix::runtime {

namespace {
constexpr char kHex[] = "0123456789abcdef";
} // namespace

void append_hex(std::string& out, std::span<const std::byte> bytes) {
    for (const std::byte byte : bytes) {
        out += kHex[std::to_integer<unsigned>(byte) >> 4U];
        out += kHex[std::to_integer<unsigned>(byte) & 15U];
    }
}

void append_hex(std::string& out, std::span<const std::uint8_t> bytes) {
    for (const std::uint8_t byte : bytes) {
        out += kHex[byte >> 4U];
        out += kHex[byte & 15U];
    }
}

LoadSummary::PrefixCacheRestore restore_summary(const prefix_cache::PersistResult& loaded) {
    return LoadSummary::PrefixCacheRestore{
        .attempted           = true,
        .restored            = loaded.ok,
        .message             = loaded.message,
        .blocks              = loaded.blocks,
        .snapshots           = loaded.snapshots,
        .bytes               = loaded.bytes,
        .seconds             = loaded.seconds,
        .saved_blocks        = loaded.saved_blocks,
        .saved_snapshots     = loaded.saved_snapshots,
        .required_host_bytes = loaded.required_host_bytes,
        .host_bytes          = loaded.host_bytes,
        .ssd_blocks          = loaded.ssd_blocks,
        .ssd_snapshots       = loaded.ssd_snapshots,
        .ssd_message         = loaded.ssd_message,
    };
}

void fill_load_stats(LoadSummary& summary, const artifact::MaterializationStats& stats, bool reused,
                     std::chrono::steady_clock::time_point start, const artifact::MaterializationStats* draft) {
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = reused ? 0.0 : stats.upload_seconds + (draft ? draft->upload_seconds : 0.0);
    summary.artifact_bytes_read  = reused ? 0U : stats.read_bytes + (draft ? draft->read_bytes : 0U);
    summary.host_to_device_bytes = reused ? 0U : stats.h2d_bytes + (draft ? draft->h2d_bytes : 0U);
    summary.peak_staging_bytes =
        reused ? 0U : std::max(stats.peak_staging_bytes, draft ? draft->peak_staging_bytes : std::uint64_t{0});
    summary.device_object_count = stats.device_object_count + (draft ? draft->device_object_count : 0U);
    summary.host_object_count   = stats.host_object_count + (draft ? draft->host_object_count : 0U);
}

ModelMetadata base_metadata(std::string model_id, std::uint64_t vocab_size, std::uint64_t embedding_size,
                            std::uint64_t native_context) {
    ModelMetadata metadata;
    metadata.model_id       = std::move(model_id);
    metadata.vocab_size     = vocab_size;
    metadata.embedding_size = embedding_size;
    metadata.native_context = native_context;
    return metadata;
}

void report_ablate_sidecar(const EngineOptions& options, const models::AblateSidecarBinding* ablate,
                           const artifact::ArtifactId& loaded) {
    if (ablate == nullptr) { return; }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "ablation sidecar %s: %s",
                       ablate->path.string().c_str(), ablate->describe().c_str());
    if (const std::string warning = ablate->artifact_mismatch(loaded); !warning.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning, "%s", warning.c_str());
    }
}

void report_ablation_gate(const EngineOptions& options, const artifact::AblateSidecar::Gate& gate) {
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "%s: each request runs on the stock model unless its gate score (%zu "
                       "layer(s), at the end of one of its user messages) reaches %.6g with thinking off or %.6g on, "
                       "and then with %s (its conversation's later requests too)",
                       options.dynamic_lora ? "--dynamic-lora" : "--dynamic-ablation on",
                       gate.layers.size(), gate.threshold_off, gate.threshold_on,
                       options.dynamic_lora ? "the LoRA adapter" : "the sidecar's cut");
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "--dynamic-ablation gate calibration: %s",
                       gate.calibration.c_str());
}

} // namespace infernix::runtime
