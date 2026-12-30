#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::text {

// Bounded, thread-safe LRU cache mapping exact ordinary-text segments (slices between added-token
// barriers, with no interior byte boundaries) to their BPE token IDs.
//
// Invariants:
// - Lookup verifies exact byte equality (zero hash-collision risk) without allocating on lookup.
// - The mutex is only held for O(1) lookup/insert; callers perform BPE encoding on a miss and copy
//   cached tokens out of the returned shared_ptr outside the lock.
// - Keys stored in index_ are string_views pointing into the stable std::string inside each
//   std::list<Entry> node, constructed only after the node is emplaced and never mutated.
class SegmentTokenCache {
public:
    struct Config {
        std::size_t min_segment_bytes = 256;
        std::size_t max_entry_bytes   = 4U * 1024U * 1024U;
        std::size_t max_entries       = 256;
        std::size_t max_total_bytes   = 16U * 1024U * 1024U;
    };

    SegmentTokenCache() : SegmentTokenCache(Config{}) {}
    explicit SegmentTokenCache(Config config) : config_(config) {}

    [[nodiscard]] bool eligible(std::size_t text_bytes) const noexcept {
        return config_.max_entries > 0 && config_.max_total_bytes > 0 &&
               text_bytes >= config_.min_segment_bytes && text_bytes <= config_.max_entry_bytes;
    }

    [[nodiscard]] std::shared_ptr<const std::vector<int>> find(std::string_view text) {
        if (!eligible(text.size())) { return nullptr; }
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(text);
        if (it == index_.end()) {
            misses_.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        hits_.fetch_add(1, std::memory_order_relaxed);
        return it->second->tokens;
    }

    void insert(std::string_view text, std::span<const int> tokens) {
        if (!eligible(text.size())) { return; }
        const std::size_t bytes = entry_bytes(text.size(), tokens.size());
        if (bytes > config_.max_entry_bytes || bytes > config_.max_total_bytes) { return; }

        auto shared_tokens = std::make_shared<std::vector<int>>(tokens.begin(), tokens.end());
        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto existing = index_.find(text); existing != index_.end()) {
            lru_.splice(lru_.begin(), lru_, existing->second);
            return;
        }
        while (!lru_.empty() && (lru_.size() >= config_.max_entries ||
                                 total_bytes_ + bytes > config_.max_total_bytes)) {
            const auto& victim = lru_.back();
            index_.erase(std::string_view(victim.key));
            total_bytes_ -= victim.bytes;
            lru_.pop_back();
        }
        lru_.push_front(Entry{
            .key    = std::string(text),
            .tokens = std::move(shared_tokens),
            .bytes  = bytes,
        });
        const auto node = lru_.begin();
        index_.emplace(std::string_view(node->key), node);
        total_bytes_ += bytes;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        index_.clear();
        lru_.clear();
        total_bytes_ = 0;
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t hits() const noexcept {
        return hits_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t misses() const noexcept {
        return misses_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return lru_.size();
    }
    [[nodiscard]] std::size_t total_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_bytes_;
    }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const std::vector<int>> tokens;
        std::size_t bytes = 0;
    };

    struct ViewHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view view) const noexcept {
            return std::hash<std::string_view>{}(view);
        }
    };

    [[nodiscard]] static std::size_t entry_bytes(std::size_t key_bytes,
                                                 std::size_t token_count) noexcept {
        return key_bytes + token_count * sizeof(int);
    }

    Config config_;
    mutable std::mutex mutex_;
    std::list<Entry> lru_;
    std::unordered_map<std::string_view, std::list<Entry>::iterator, ViewHash, std::equal_to<>>
        index_;
    std::size_t total_bytes_ = 0;
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
};

} // namespace infernix::text
