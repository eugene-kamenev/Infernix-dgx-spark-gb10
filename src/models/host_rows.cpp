#include "models/host_rows.h"

#include <atomic>
#include <stdexcept>

namespace infernix::models {
namespace {

std::atomic<bool> g_force_pageable{false};

} // namespace

HostRows::HostRows(std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) { throw std::invalid_argument("HostRows size must be nonzero"); }
    if (!g_force_pageable.load(std::memory_order_relaxed)) {
        try {
            locked_.emplace(bytes);
            return;
        } catch (const std::runtime_error&) {
            // Page-locking refused by CUDA / OS limit: fall back to ordinary memory (IC-D342).
        }
    }
    pageable_ = std::make_unique_for_overwrite<std::byte[]>(bytes);
}

namespace testing {
void set_host_rows_force_pageable(bool force) noexcept {
    g_force_pageable.store(force, std::memory_order_relaxed);
}
} // namespace testing

} // namespace infernix::models
