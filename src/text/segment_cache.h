#pragma once

#include "text/segment_cache_config.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::text {

// Cached BPE output for one exact ordinary-text segment (a slice between added-token / forced-split
// barriers). `word_end_bits` packs 1 bit per token marking pre-tokenizer word boundaries so calls
// with interior byte boundaries can still reuse cached tokens bit-for-bit without re-running BPE.
struct CachedSegment {
    std::vector<int> tokens;
    std::vector<std::uint64_t> word_end_bits;
    bool nfc_changed = false;

    [[nodiscard]] bool is_word_end(std::size_t token_index) const noexcept {
        const std::size_t word = token_index >> 6U;
        return word < word_end_bits.size() &&
               ((word_end_bits[word] >> (token_index & 63U)) & 1ULL) != 0ULL;
    }
};

// Bounded, thread-safe LRU cache mapping exact ordinary-text segments to their CachedSegment.
//
// Invariants:
// - Lookup verifies exact byte equality (zero hash-collision risk) without allocating on lookup.
// - Key hashing, payload allocation/copies, and evicted-entry deallocation all run outside mutex_;
//   index_ uses precomputed hashes so lookups, erasures, and any rehash never re-hash key bytes.
// - Callers may pass `out_hash` to find() and reuse it in insert_with_hash() to avoid hashing a
//   missed segment twice.
// - Duplicate inserts are first-writer-wins (promoting the existing entry to MRU) because a given
//   Tokenizer's ordinary-text BPE mapping is a pure function of the segment bytes.
// - Keys stored in index_ are string_views pointing into the stable std::string inside each
//   std::list<Entry> node, spliced in via noexcept list::splice only after index_ insertion.
class SegmentTokenCache {
public:
    using Config = SegmentCacheConfig;
    using Stats  = SegmentCacheStats;

    SegmentTokenCache() : SegmentTokenCache(Config{}) {}
    explicit SegmentTokenCache(Config config) : config_(config) {
        if (max_key_bytes() > 0 && config_.max_entries > 0) {
            index_.reserve(std::min<std::size_t>(config_.max_entries, 1024U));
        }
    }

    SegmentTokenCache(const SegmentTokenCache&)            = delete;
    SegmentTokenCache& operator=(const SegmentTokenCache&) = delete;
    SegmentTokenCache(SegmentTokenCache&&)                 = delete;
    SegmentTokenCache& operator=(SegmentTokenCache&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] bool eligible(std::size_t text_bytes) const noexcept {
        const std::size_t max_key = max_key_bytes();
        return config_.max_entries > 0 && max_key > 0 &&
               text_bytes >= config_.min_segment_bytes && text_bytes <= max_key;
    }

    [[nodiscard]] std::shared_ptr<const CachedSegment>
    find(std::string_view text, std::size_t* out_hash = nullptr) {
        if (!eligible(text.size())) { return nullptr; }
        const std::size_t hash = std::hash<std::string_view>{}(text);
        if (out_hash != nullptr) { *out_hash = hash; }
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(HashedKey{text, hash});
        if (it == index_.end()) {
            misses_.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        hits_.fetch_add(1, std::memory_order_relaxed);
        return it->second->value;
    }

    void insert(std::string_view text, std::span<const int> tokens,
                std::span<const std::uint64_t> word_end_bits = {}, bool nfc_changed = false) {
        if (!eligible(text.size())) { return; }
        insert_with_hash(text, std::hash<std::string_view>{}(text), tokens, word_end_bits,
                         nfc_changed);
    }

    void insert_with_hash(std::string_view text, std::size_t hash, std::span<const int> tokens,
                          std::span<const std::uint64_t> word_end_bits = {},
                          bool nfc_changed                             = false) {
        if (!eligible(text.size())) { return; }
        const std::optional<std::size_t> bytes =
            entry_bytes(text.size(), tokens.size(), word_end_bits.size());
        if (!bytes || *bytes > config_.max_entry_bytes || *bytes > config_.max_total_bytes) {
            return;
        }

        auto value = std::make_shared<CachedSegment>(CachedSegment{
            .tokens        = std::vector<int>(tokens.begin(), tokens.end()),
            .word_end_bits = std::vector<std::uint64_t>(word_end_bits.begin(), word_end_bits.end()),
            .nfc_changed   = nfc_changed,
        });
        std::list<Entry> incoming;
        incoming.push_front(Entry{
            .key   = std::string(text),
            .hash  = hash,
            .value = std::move(value),
            .bytes = *bytes,
        });

        // Declared outside the lock so evicted entries (and `incoming` on a duplicate or throw)
        // are deallocated after mutex_ is released.
        std::list<Entry> evicted;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const HashedKey lookup_key{incoming.front().key, hash};
            if (const auto existing = index_.find(lookup_key); existing != index_.end()) {
                lru_.splice(lru_.begin(), lru_, existing->second);
                return;
            }
            while (!lru_.empty() && (lru_.size() >= config_.max_entries ||
                                     *bytes > config_.max_total_bytes - total_bytes_)) {
                const auto victim_it = std::prev(lru_.end());
                index_.erase(HashedKey{victim_it->key, victim_it->hash});
                total_bytes_ -= victim_it->bytes;
                evicted.splice(evicted.end(), lru_, victim_it);
            }
            // Insert into index_ before splicing into lru_: if emplace throws std::bad_alloc,
            // lru_, index_, and total_bytes_ remain strictly consistent.
            index_.emplace(lookup_key, incoming.begin());
            lru_.splice(lru_.begin(), incoming);
            total_bytes_ += *bytes;
        }
    }

    // Evicts all cached entries while preserving cumulative hit/miss counters.
    void clear() {
        std::list<Entry> evicted;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            index_.clear();
            evicted.splice(evicted.end(), lru_);
            total_bytes_ = 0;
        }
    }

    [[nodiscard]] Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return Stats{
            .hits        = hits_.load(std::memory_order_relaxed),
            .misses      = misses_.load(std::memory_order_relaxed),
            .entries     = lru_.size(),
            .total_bytes = total_bytes_,
        };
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
        std::size_t hash = 0;
        std::shared_ptr<const CachedSegment> value;
        std::size_t bytes = 0;
    };

    struct HashedKey {
        std::string_view view;
        std::size_t hash = 0;

        [[nodiscard]] bool operator==(const HashedKey& other) const noexcept {
            return hash == other.hash && view == other.view;
        }
    };

    struct PrecomputedHash {
        std::size_t operator()(const HashedKey& key) const noexcept { return key.hash; }
    };

    [[nodiscard]] std::size_t max_key_bytes() const noexcept {
        const std::size_t budget = std::min(config_.max_entry_bytes, config_.max_total_bytes);
        return config_.max_segment_bytes ? std::min(*config_.max_segment_bytes, budget) : budget;
    }

    [[nodiscard]] static std::optional<std::size_t>
    entry_bytes(std::size_t key_bytes, std::size_t token_count,
                std::size_t word_bit_words) noexcept {
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (token_count > kMax / sizeof(int) ||
            word_bit_words > kMax / sizeof(std::uint64_t)) {
            return std::nullopt;
        }
        const std::size_t token_bytes = token_count * sizeof(int);
        const std::size_t bit_bytes   = word_bit_words * sizeof(std::uint64_t);
        if (key_bytes > kMax - token_bytes) { return std::nullopt; }
        const std::size_t sum = key_bytes + token_bytes;
        if (sum > kMax - bit_bytes) { return std::nullopt; }
        return sum + bit_bytes;
    }

    Config config_;
    mutable std::mutex mutex_;
    // Declaration order matters: index_ holds string_views into lru_ nodes and must be destroyed
    // before lru_.
    std::list<Entry> lru_;
    std::unordered_map<HashedKey, std::list<Entry>::iterator, PrecomputedHash> index_;
    std::size_t total_bytes_ = 0;
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
};

} // namespace infernix::text
