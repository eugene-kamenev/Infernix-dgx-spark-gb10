#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace infernix::text {

// Lightweight POD configuration and telemetry types kept separate from segment_cache.h so
// tokenizer headers do not pull synchronization or container headers into downstream TUs.
struct SegmentCacheConfig {
    std::size_t min_segment_bytes = 256;
    std::size_t max_entry_bytes   = 4U * 1024U * 1024U;
    std::size_t max_entries       = 256;
    std::size_t max_total_bytes   = 16U * 1024U * 1024U;
    // Optional explicit upper bound on raw text length; when unset, derived from
    // min(max_entry_bytes, max_total_bytes).
    std::optional<std::size_t> max_segment_bytes = std::nullopt;
};

struct SegmentCacheStats {
    std::uint64_t hits      = 0;
    std::uint64_t misses    = 0;
    std::size_t entries     = 0;
    std::size_t total_bytes = 0;
};

} // namespace infernix::text
