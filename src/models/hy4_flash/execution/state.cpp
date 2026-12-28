#include "models/hy4_flash/execution/state.h"

#include "core/device.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::hy4_flash::execution {
namespace {

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t padded(std::uint64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

std::int32_t pages_for(std::uint32_t max_context) {
    return static_cast<std::int32_t>((std::uint64_t{max_context} + kReservedTokens + 63U) / 64U);
}

} // namespace

std::uint64_t State::device_bytes(const Config& config, std::uint32_t layers, std::uint32_t max_context) {
    const auto tokens = static_cast<std::uint64_t>(pages_for(max_context)) * 64;
    std::uint64_t out = padded(4) + padded(tokens / 64 * 4);
    for (std::uint32_t i = 0; i < layers; ++i) {
        if (config.sparse(i)) {
            out += padded(tokens * ops::kLatentRowWidth * 2) + padded(tokens * 32 * 2) +
                   padded(ops::kGroupKeyWidth * ops::kGroupRecentTokens * 4) + padded(3 * ops::kGroupRecentTokens * 4);
        } else {
            out += padded(std::uint64_t{ops::kLatentRowWidth} * ops::kLatentRing * 2);
        }
    }
    return out;
}

std::uint64_t State::ring_bytes(const Config& config, std::uint32_t layers) {
    std::uint64_t out = 0;
    for (std::uint32_t i = 0; i < layers; ++i) { out += config.sparse(i) ? 0 : padded(std::uint64_t{ops::kLatentRowWidth} * ops::kLatentRing * 2); }
    return out;
}

State::State(const Config& config, std::uint32_t layers, std::uint32_t max_context)
    : max_context_(static_cast<std::int32_t>(max_context)), pages_(pages_for(max_context)),
      ring_bytes_(ring_bytes(config, layers)), arena_(device_bytes(config, layers, max_context)) {
    layers_.resize(layers);
    for (std::uint32_t i = 0; i < layers; ++i) { // first, and nothing between them: a checkpoint is one copy
        if (config.sparse(i)) { continue; }
        layers_[i].latents.rows = arena_.alloc(DType::BF16, {ops::kLatentRowWidth, ops::kLatentRing, 1});
        layers_[i].latents.ring = ops::kLatentRing;
    }
    table_rows_   = arena_.alloc(DType::I32, {1});
    block_tables_ = arena_.alloc(DType::I32, {pages_, 1});
    for (std::uint32_t i = 0; i < layers; ++i) {
        auto& l = layers_[i];
        if (config.sparse(i)) {
            l.latents.rows      = arena_.alloc(DType::BF16, {ops::kLatentRowWidth, 64, 1, pages_});
            l.index.group_pages = arena_.alloc(DType::BF16, {32, 64, 1, pages_});
            l.index.recent_keys = arena_.alloc(DType::FP32, {ops::kGroupKeyWidth, ops::kGroupRecentTokens, 1});
            l.index.recent_rope = arena_.alloc(DType::I32, {3, ops::kGroupRecentTokens, 1});
        }
    }
    // One sequence: its page table is the identity. Slots are zeroed so a wrong read is reproducible.
    CUDA_CHECK(cudaMemset(arena_.base(), 0, arena_.capacity()));
    std::vector<std::int32_t> table(static_cast<std::size_t>(pages_));
    std::iota(table.begin(), table.end(), 0);
    CUDA_CHECK(cudaMemcpy(block_tables_.data, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
}

void State::append(std::int32_t rows) {
    if (rows <= 0 || rows > max_context_ + kReservedTokens - committed_) {
        throw std::invalid_argument("hy4_flash state: " + std::to_string(rows) + " rows do not fit after " +
                                    std::to_string(committed_));
    }
    if (provisional_ != 0 && !can_return_to(committed_)) {
        throw std::logic_error("hy4_flash state: the last pass was never committed and is too wide to drop; resume or reset first");
    }
    provisional_ = rows;
    high_        = std::max(high_, committed_ + rows);
}

void State::commit(std::int32_t rows) {
    if (rows < 0 || rows > provisional_ || committed_ + rows > max_context_) {
        throw std::invalid_argument("hy4_flash state: cannot commit " + std::to_string(rows) + " rows");
    }
    if (rows < provisional_ && !can_return_to(committed_ + rows)) {
        throw std::invalid_argument("hy4_flash state: too many provisional rows to take back");
    }
    committed_ += rows;
    provisional_ = 0;
}

bool State::can_return_to(std::int32_t length) const noexcept {
    const std::int32_t open = length / ops::kGroupTokens * ops::kGroupTokens;
    return length >= floor_ && length <= committed_ + provisional_ && high_ - length <= kMaxProvisionalRows &&
           (open == length || open >= high_ - ops::kGroupRecentTokens);
}

void State::reset() noexcept { committed_ = provisional_ = high_ = floor_ = 0; }

void State::save(RingCheckpoint& to, cudaStream_t stream) const {
    if (provisional_ != 0 || committed_ == 0 || to.storage_.bytes < ring_bytes_) {
        throw std::logic_error("hy4_flash state: a checkpoint takes " + std::to_string(ring_bytes_) + " bytes and only committed rows");
    }
    if (ring_bytes_ != 0) { CUDA_CHECK(cudaMemcpyAsync(to.storage_.data, arena_.base(), ring_bytes_, cudaMemcpyDeviceToDevice, stream)); }
    to.length_ = committed_;
    to.high_   = high_;
}

void State::resume(const RingCheckpoint& from, std::int32_t length, cudaStream_t stream) {
    if (!from.reaches(length) || length > committed_ || from.storage_.bytes < ring_bytes_) {
        throw std::invalid_argument("hy4_flash state: a checkpoint at " + std::to_string(from.length_) + " does not lead back from " +
                                    std::to_string(committed_) + " to " + std::to_string(length) + " tokens");
    }
    if (ring_bytes_ != 0) { CUDA_CHECK(cudaMemcpyAsync(arena_.base(), from.storage_.data, ring_bytes_, cudaMemcpyDeviceToDevice, stream)); }
    committed_ = floor_ = length;
    provisional_        = 0;
    high_               = from.high_; // the limits of can_return_to count from what the rings now hold
}

void State::copy_prefix(const State& other, const RingCheckpoint& from, std::int32_t length, cudaStream_t stream) {
    if (&other == this || other.layers_.size() != layers_.size() || other.ring_bytes_ != ring_bytes_ || length > max_context_ ||
        length > other.committed_ || !from.reaches(length)) {
        throw std::invalid_argument("hy4_flash state: the other state does not hold these " + std::to_string(length) + " tokens");
    }
    // Whole pages: a group's key sits at its first token's slot, so pages carry latents and group keys alike.
    const auto pages = static_cast<std::size_t>((length + 63) / 64);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const auto &to = layers_[i], &have = other.layers_[i];
        if (to.latents.ring != 0) { continue; }
        for (const auto& [a, b] : {std::pair{&to.latents.rows, &have.latents.rows}, std::pair{&to.index.group_pages, &have.index.group_pages}}) {
            const std::size_t page = static_cast<std::size_t>(a->ne[0] * a->ne[1] * a->ne[2]) * 2;
            CUDA_CHECK(cudaMemcpyAsync(a->data, b->data, page * pages, cudaMemcpyDeviceToDevice, stream));
        }
    }
    committed_ = length;
    resume(from, length, stream);
}

} // namespace infernix::models::hy4_flash::execution
