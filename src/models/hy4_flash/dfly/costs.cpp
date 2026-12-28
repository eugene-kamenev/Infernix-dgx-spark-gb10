#include "models/hy4_flash/dfly/costs.h"

#include "artifact/formats.h"

#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash::dfly {
namespace {

std::string quoted(QType format) {
    const auto name = artifact::format_name(format);
    return name.empty() ? "QType " + std::to_string(static_cast<int>(format)) : std::string(name);
}

constexpr const char* kWayOut = "; draft with another pair of files, or serve without drafts (--spec off)";

QType one_format(const std::string& whose, std::span<const StoredMatrix> matrices, bool (*free)(const StoredMatrix&)) {
    const StoredMatrix* first = nullptr;
    for (const auto& m : matrices) {
        if (free(m)) { continue; }
        if (first == nullptr) { first = &m; }
        if (m.format != first->format) {
            throw std::invalid_argument("dfly: " + whose + " mixes weight formats (" + m.name + " is " + quoted(m.format) + ", " + first->name + " is " +
                                        quoted(first->format) + "), and no round costs are measured for a mix" + kWayOut);
        }
    }
    if (first == nullptr) { throw std::invalid_argument("dfly: " + whose + " has no matrices"); }
    return first->format;
}

} // namespace

QType target_format(std::span<const StoredMatrix> target) {
    return one_format("the target", target, [](const StoredMatrix& m) {
        const bool reduction = m.name.ends_with("/attention/q_a") || m.name.ends_with("/attention/kv_a");
        return m.use == MatrixUse::Rows || m.use == MatrixUse::Selective || (reduction && m.format == QType::FP8_E4M3FN_ROW_BF16);
    });
}

QType drafter_format(std::span<const StoredMatrix> drafter) {
    return one_format("the drafter", drafter, [](const StoredMatrix&) { return false; });
}

RoundCosts measured_costs(QType target, QType drafter) {
    RoundCosts out;
    // Passes: GB10, 1, 3, 4, 6 and 8 rows at under 1,000 tokens of context; the others lie between them. A new target format
    // gets its line here once its passes are measured.
    switch (target) {
    case QType::FP8_E4M3FN_ROW_BF16: out.pass = {47.2, 57.8, 65.2, 70.9, 76.5, 82.0, 87.5, 93.5}; break;
    default: throw std::invalid_argument("dfly: no pass costs are measured for a target in " + quoted(target) + kWayOut);
    }
    // Blocks of seven rows, on the same machine.
    switch (drafter) {
    case QType::BF16: out.draft = 12.2; break;
    case QType::FP8_E4M3FN_ROW_BF16: out.draft = 9.3; break;
    default: throw std::invalid_argument("dfly: no block cost is measured for a drafter in " + quoted(drafter) + kWayOut);
    }
    return out;
}

} // namespace infernix::models::hy4_flash::dfly
