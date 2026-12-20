#pragma once

#include "infernix/types.h"
#include "models/nemochonk/execution/fast_path_flags.h"

#include <string>
#include <vector>

namespace infernix::models::nemochonk {

struct TextConfig;

namespace execution {
struct Parameters;
}

struct FastPathConfiguration {
    bool nvfp4_dense        = false;
    bool has_screened_head  = false;
    bool fp8_kv_config      = false;
    bool fp8_indexer_config = false;

    bool operator==(const FastPathConfiguration&) const = default;
};

[[nodiscard]] std::string describe(const FastPathConfiguration& configuration);

[[nodiscard]] FastPathConfiguration fast_path_configuration(const execution::Parameters& parameters,
                                                            const TextConfig& text);

[[nodiscard]] bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                                     const EngineOptions& options);

[[nodiscard]] bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration);

struct FastPathSelection {
    FastPathConfiguration configuration;
    std::vector<FastPath> paths;

    [[nodiscard]] bool selected(FastPath path) const noexcept;
    [[nodiscard]] execution::ForwardFastPaths forward() const noexcept;
    [[nodiscard]] bool request_invariant() const noexcept;
};

[[nodiscard]] FastPathSelection select_fast_paths(const FastPathConfiguration& configuration,
                                                  const EngineOptions& options);

[[nodiscard]] FastPathSelection select_fast_paths(const execution::Parameters& parameters,
                                                  const TextConfig& text,
                                                  const EngineOptions& options);

} // namespace infernix::models::nemochonk
