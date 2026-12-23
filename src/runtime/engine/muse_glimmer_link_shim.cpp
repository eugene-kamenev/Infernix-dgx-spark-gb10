#include "runtime/engine/instance_common.h"
#include "runtime/expert_offload/prefix_pressure.h"

namespace infernix::runtime {

void append_hex(std::string& out, std::span<const std::byte> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.reserve(out.size() + bytes.size() * 2);
    for (const std::byte b : bytes) {
        const auto v = static_cast<unsigned char>(b);
        out.push_back(kHex[v >> 4]);
        out.push_back(kHex[v & 0xFU]);
    }
}

ModelMetadata base_metadata(std::string, std::uint64_t vocab, std::uint64_t, std::uint64_t) {
    ModelMetadata m{};
    m.vocab_size = vocab;
    return m;
}

void fill_load_stats(LoadSummary&, const artifact::MaterializationStats&, bool,
                     std::chrono::steady_clock::time_point, const artifact::MaterializationStats*) {}

void report_ablate_sidecar(const EngineOptions&, const models::AblateSidecarBinding*,
                           const std::array<std::byte, 16>&) {}
void report_ablation_gate(const EngineOptions&, const artifact::AblateSidecar::Gate&) {}
LoadSummary::PrefixCacheRestore restore_summary(const prefix_cache::PersistResult&) { return {}; }

namespace paged_prefix {
HostPressure::HostPressure(PrefixCache*, int device, std::uint64_t reserve, bool, DiagnosticObserver, ExpertPressure)
    : monitor_(reserve, device) {}
void HostPressure::maintain(bool) {}
} // namespace paged_prefix

} // namespace infernix::runtime
