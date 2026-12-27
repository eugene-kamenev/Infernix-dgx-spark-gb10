#pragma once

#include "core/arena.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace infernix::models {

// Host memory for a picture's rows while they wait outside its vision tower (overlay window results).
// Page-locked where the process may still lock it, else ordinary pageable memory so the driver copies
// through staging instead of failing the request when page-locking is refused (IC-D342).
class HostRows {
public:
    explicit HostRows(std::size_t bytes);

    HostRows(const HostRows&)            = delete;
    HostRows& operator=(const HostRows&) = delete;

    HostRows(HostRows&& other) noexcept
        : bytes_(std::exchange(other.bytes_, 0)),
          locked_(std::move(other.locked_)),
          pageable_(std::move(other.pageable_)) {
        other.locked_.reset();
    }
    HostRows& operator=(HostRows&& other) noexcept {
        if (this == &other) { return *this; }
        bytes_    = std::exchange(other.bytes_, 0);
        locked_   = std::move(other.locked_);
        pageable_ = std::move(other.pageable_);
        other.locked_.reset();
        return *this;
    }

    [[nodiscard]] void* data() const noexcept { return locked_ ? locked_->data() : pageable_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] bool page_locked() const noexcept { return locked_.has_value() && locked_->data() != nullptr; }

private:
    std::size_t bytes_ = 0;
    std::optional<PinnedHostBuffer> locked_;
    std::unique_ptr<std::byte[]> pageable_;
};

namespace testing {
// Test hook: forces HostRows to skip page-locking and exercise the pageable-memory fallback path.
void set_host_rows_force_pageable(bool force) noexcept;
} // namespace testing

} // namespace infernix::models
