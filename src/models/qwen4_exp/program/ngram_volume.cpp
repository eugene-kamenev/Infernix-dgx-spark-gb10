#include "models/qwen4_exp/program/ngram_volume.h"

#include "core/temporary_switches.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

namespace infernix::models::qwen4_exp {
namespace {

constexpr char kMagic[8]          = {'N', 'I', 'N', 'F', 'E', 'R', 'N', 'G'};
constexpr std::uint32_t kVersion  = 1;
constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 8 + 4 + 4 + 4 + 8 + 16;
// An FP8 table's per-tensor scale (BF16 bits) after the fixed fields; 0 when not recorded.
constexpr std::size_t kScaleOffset = kHeaderSize;
// The row format (1 FP8, 2 IQ4_NL, 3 BF16, 4 NVFP4; 0 in volumes written before 2026-10-19, whose
// row size tells their format) and an NVFP4 table's FP32 multiplier (bits).
constexpr std::size_t kFormatOffset      = kScaleOffset + 2;
constexpr std::size_t kNvfp4ScaleOffset  = kFormatOffset + 2;
constexpr std::size_t kHeaderFieldsBytes = kNvfp4ScaleOffset + 4;
static_assert(kHeaderFieldsBytes <= 4096);

template <class T>
T read_le(const std::byte* p) {
    T value{};
    std::memcpy(&value, p, sizeof(T));
    return value;
}

// A recorded scale is a positive, finite, normal BF16 value.
bool valid_fp8_scale(std::uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 7U) & 0xFFU;
    return (bits & 0x8000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// A recorded NVFP4 multiplier is a positive, finite, normal FP32 value.
bool valid_nvfp4_scale(std::uint32_t bits) noexcept {
    const unsigned exponent = (bits >> 23U) & 0xFFU;
    return (bits & 0x80000000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// FP8 volumes published before volumes recorded their scale, by volume id (16 random bytes the
// converter drew, so an id names one file): their scale is the artifacts' ngram_scale. Published
// files stay unchanged.
struct KnownFp8Volume {
    std::array<std::uint8_t, 16> id;
    std::uint16_t scale;
};
constexpr KnownFp8Volume kKnownFp8Volumes[] = {
    // NVIDIA's table (Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram, 52,429,058,048 bytes, in the
    // NVIDIA NVFP4 and Dense8 repositories): 0x3951 = 1.9931793e-4.
    {{0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D, 0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01}, 0x3951},
};

struct KnownNvfp4Volume {
    std::array<std::uint8_t, 16> id;
    std::uint32_t scale;
};
constexpr KnownNvfp4Volume kKnownNvfp4Volumes[] = {
    // Local NVFP4 table (Qwen3.8-Flash-Next-Local-NVFP4.ngram, 29,127,258,112 bytes): 0x380B6DB7 = 3.3242362e-5.
    {{0x22, 0xDF, 0x29, 0x67, 0x43, 0x6F, 0xB7, 0x72, 0xBD, 0xB5, 0xB7, 0xE8, 0x67, 0xBE, 0xAD, 0xB6}, 0x380B6DB7U},
};

} // namespace

struct NgramVolume::ReaderPool {
    std::mutex mutex;
    std::vector<std::unique_ptr<std::condition_variable>> worker_cv;
    std::condition_variable done_cv;
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors;
    const std::function<void(std::size_t, std::size_t)>* task = nullptr;
    std::size_t active  = 0;
    std::size_t pending = 0;
    std::uint64_t epoch = 0;
    bool stop           = false;

    explicit ReaderPool(std::size_t total_threads) : errors(total_threads) {
        if (total_threads <= 1) { return; }
        workers.reserve(total_threads - 1);
        worker_cv.reserve(total_threads - 1);
        for (std::size_t t = 1; t < total_threads; ++t) {
            worker_cv.push_back(std::make_unique<std::condition_variable>());
        }
        for (std::size_t t = 1; t < total_threads; ++t) {
            workers.emplace_back([this, t] {
                std::uint64_t seen = 0;
                for (;;) {
                    const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
                    std::size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        worker_cv[t - 1]->wait(lock, [&] { return stop || epoch != seen; });
                        if (stop) { return; }
                        seen = epoch;
                        if (t < active) {
                            fn = task;
                            n  = active;
                        }
                    }
                    if (fn != nullptr) {
                        try {
                            (*fn)(t, n);
                        } catch (...) { errors[t] = std::current_exception(); }
                        std::lock_guard<std::mutex> lock(mutex);
                        if (--pending == 0) { done_cv.notify_one(); }
                    }
                }
            });
        }
    }

    ~ReaderPool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            for (auto& cv : worker_cv) { cv->notify_one(); }
        }
        for (auto& w : workers) {
            if (w.joinable()) { w.join(); }
        }
    }

    void run(std::size_t threads, const std::function<void(std::size_t, std::size_t)>& fn) {
        if (threads <= 1 || workers.empty()) {
            fn(0, 1);
            return;
        }
        for (std::size_t t = 0; t < threads; ++t) { errors[t] = nullptr; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            task    = &fn;
            active  = threads;
            pending = threads - 1;
            ++epoch;
            for (std::size_t t = 1; t < threads; ++t) {
                worker_cv[t - 1]->notify_one();
            }
        }
        try {
            fn(0, threads);
        } catch (...) { errors[0] = std::current_exception(); }
        {
            std::unique_lock<std::mutex> lock(mutex);
            done_cv.wait(lock, [&] { return pending == 0; });
            task = nullptr;
        }
        for (std::size_t t = 0; t < threads; ++t) {
            if (errors[t]) { std::rethrow_exception(errors[t]); }
        }
    }
};

NgramVolume::~NgramVolume()                                = default;
NgramVolume::NgramVolume(NgramVolume&&) noexcept            = default;
NgramVolume& NgramVolume::operator=(NgramVolume&&) noexcept = default;

NgramVolume::NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table, bool resident,
                         std::uint64_t requested_cache_bytes)
    : file_(path, FileMapping::None), table_(table) {
    parallel_gather_ = !temporary_switches::value("INFERNIX_TMP_NGRAM_PARALLEL_GATHER").has_value() ||
                       temporary_switches::flag("INFERNIX_TMP_NGRAM_PARALLEL_GATHER");
    scatter_ = !temporary_switches::value("INFERNIX_TMP_NGRAM_SCATTER").has_value() ||
               temporary_switches::flag("INFERNIX_TMP_NGRAM_SCATTER");
    if (!resident) {
        cache_bits_                  = cache_bits(table, requested_cache_bytes);
        const unsigned set_bits      = cache_bits_ - kCacheWayBits;
        cache_set_shift_             = 32U - set_bits;
        tags_.assign(std::size_t{1} << cache_bits_, 0xFFFFFFFFU);
        ref_bits_.assign(std::size_t{1} << cache_bits_, 0);
        hand_.assign(std::size_t{1} << set_bits, 0);
        cache_ = std::make_unique<RegisteredHostBuffer>((std::size_t{1} << cache_bits_) * table.row_bytes);
    }
    if (table.block_bytes < 4096 || table.block_bytes % 4096 != 0 || table.header_bytes % 4096 != 0) {
        throw std::runtime_error(path.string() + ": n-gram blocks and header must be whole 4 KiB pages");
    }
    ring_storage_.assign(kInFlight * table.block_bytes + 4096, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(ring_storage_.data());
    ring_           = ring_storage_.data() + ((4096 - base % 4096) % 4096);
    pool_           = std::make_unique<ReaderPool>(kReadThreads);
    if (!resident) {
        const std::size_t total_bytes = cache_->size();
        const std::size_t pages       = (total_bytes + 4095) / 4096;
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = std::min(total_bytes, (pages * t / n_threads) * 4096);
            const std::size_t hi = std::min(total_bytes, (pages * (t + 1) / n_threads) * 4096);
            if (lo < hi) { cache_->prefault(lo, hi); }
        });
        (void)cache_->try_pin_if_integrated_uma();
        const std::size_t ring_bytes = kParallelInFlight * table.block_bytes;
        parallel_storage_.assign(kReadThreads * ring_bytes + 4096, std::byte{0});
        const auto pbase = reinterpret_cast<std::uintptr_t>(parallel_storage_.data());
        parallel_ring_   = parallel_storage_.data() + ((4096 - pbase % 4096) % 4096);
    }
    if (file_.current_bytes() != table.file_bytes) {
        throw std::runtime_error(path.string() + ": n-gram volume size differs from the artifact's table");
    }
    std::span<std::byte> header(ring_, 4096);
    if (file_.read_direct(0, header) != 4096) {
        throw std::runtime_error(path.string() + ": short n-gram volume header");
    }
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion ||
        read_le<std::uint32_t>(p + 12) != table.header_bytes || read_le<std::uint64_t>(p + 16) != table.rows ||
        read_le<std::uint32_t>(p + 24) != table.row_bytes ||
        read_le<std::uint32_t>(p + 28) != table.rows_per_block ||
        read_le<std::uint32_t>(p + 32) != table.block_bytes || read_le<std::uint64_t>(p + 36) != table.blocks ||
        std::memcmp(p + 44, table.volume_id.data(), 16) != 0) {
        throw std::runtime_error(path.string() + ": n-gram volume does not belong to this artifact");
    }
    static_assert(kHeaderSize == 60);
    if (resident) {
        // The whole table in RAM: unbuffered reads across kReadThreads threads straight into the
        // block, which is then page-locked and mapped in one call.
        const auto start = std::chrono::steady_clock::now();
        resident_        = std::make_unique<ResidentHostBuffer>(resident_bytes(table));
        constexpr std::size_t kPiece = std::size_t{1} << 30;
        const std::size_t total_blocks = static_cast<std::size_t>(table.blocks);
        if (total_blocks >= kReadThreads) {
            std::vector<std::exception_ptr> errors(kReadThreads);
            std::vector<std::thread> threads;
            threads.reserve(kReadThreads);
            for (std::size_t t = 0; t < kReadThreads; ++t) {
                const std::size_t b_lo = total_blocks * t / kReadThreads;
                const std::size_t b_hi = total_blocks * (t + 1) / kReadThreads;
                threads.emplace_back([&, t, b_lo, b_hi] {
                    try {
                        const std::size_t start_off = b_lo * table.block_bytes;
                        const std::size_t end_off   = b_hi * table.block_bytes;
                        for (std::size_t at = start_off; at < end_off; at += kPiece) {
                            const std::size_t bytes = std::min(kPiece, end_off - at);
                            if (file_.read_direct(table.header_bytes + at,
                                                  std::span<std::byte>(resident_->data() + at, bytes)) != bytes) {
                                throw std::runtime_error(path.string() + ": short n-gram volume read");
                            }
                        }
                    } catch (...) { errors[t] = std::current_exception(); }
                });
            }
            for (auto& thread : threads) { thread.join(); }
            for (const auto& error : errors) {
                if (error) { std::rethrow_exception(error); }
            }
        } else {
            for (std::size_t at = 0; at < resident_->size(); at += kPiece) {
                const std::size_t bytes = std::min(kPiece, resident_->size() - at);
                if (file_.read_direct(table.header_bytes + at, std::span<std::byte>(resident_->data() + at, bytes)) != bytes) {
                    throw std::runtime_error(path.string() + ": short n-gram volume read");
                }
            }
        }
        counters_.reads   = table.blocks;
        counters_.read_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        if (table.format == NgramRowFormat::Nvfp4) { (void)resident_->map_for_device(); }
    }
}

std::size_t NgramVolume::find_slot(std::uint32_t row, std::uint8_t set_bits) noexcept {
    const std::size_t base = set_of(row) * kCacheWays;
    for (std::size_t w = 0; w < kCacheWays; ++w) {
        if (tags_[base + w] == row) {
            if ((__atomic_load_n(&ref_bits_[base + w], __ATOMIC_RELAXED) & set_bits) != set_bits) {
                __atomic_fetch_or(&ref_bits_[base + w], set_bits, __ATOMIC_RELAXED);
            }
            return base + w;
        }
    }
    return std::numeric_limits<std::size_t>::max();
}

std::uint32_t NgramVolume::insert_cache_slot(std::uint32_t row, const std::byte* data, std::size_t row_bytes,
                                             bool pin) noexcept {
    constexpr std::uint8_t kRefBit = 0x01U;
    constexpr std::uint8_t kPinBit = 0x02U;
    const std::size_t set          = set_of(row);
    const std::size_t base         = set * kCacheWays;
    const std::uint8_t mark        = pin ? static_cast<std::uint8_t>(kRefBit | kPinBit) : kRefBit;
    for (std::size_t w = 0; w < kCacheWays; ++w) {
        if (tags_[base + w] == row) {
            ref_bits_[base + w] |= mark;
            return static_cast<std::uint32_t>(base + w);
        }
    }
    std::size_t victim = std::numeric_limits<std::size_t>::max();
    std::size_t way    = hand_[set] & (kCacheWays - 1);
    for (std::size_t step = 0; step < kCacheWays; ++step) {
        if ((ref_bits_[base + way] & kPinBit) == 0U) {
            if (tags_[base + way] == 0xFFFFFFFFU || (ref_bits_[base + way] & kRefBit) == 0U) {
                victim = way;
                break;
            }
            ref_bits_[base + way] &= static_cast<std::uint8_t>(~kRefBit);
        }
        way = (way + 1) & (kCacheWays - 1);
    }
    if (victim == std::numeric_limits<std::size_t>::max()) {
        for (std::size_t step = 0; step < kCacheWays; ++step) {
            if ((ref_bits_[base + way] & kPinBit) == 0U) {
                victim = way;
                break;
            }
            way = (way + 1) & (kCacheWays - 1);
        }
    }
    if (victim == std::numeric_limits<std::size_t>::max()) { return kStagingSlotBit; }
    hand_[set]               = static_cast<std::uint8_t>((victim + 1) & (kCacheWays - 1));
    tags_[base + victim]     = row;
    ref_bits_[base + victim] = mark;
    std::memcpy(cache_->data() + (base + victim) * row_bytes, data, row_bytes);
    return static_cast<std::uint32_t>(base + victim);
}

void NgramVolume::insert_cache(std::uint32_t row, const std::byte* data, std::size_t row_bytes) noexcept {
    (void)insert_cache_slot(row, data, row_bytes, /*pin=*/false);
}

void NgramVolume::unpin_slots() noexcept {
    constexpr std::uint8_t kUnpinMask = static_cast<std::uint8_t>(~0x02U);
    for (const std::uint32_t slot : pinned_slots_) {
        if (slot < ref_bits_.size()) { ref_bits_[slot] &= kUnpinMask; }
    }
    pinned_slots_.clear();
}

void NgramVolume::read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out) {
    if (out.size() != rows.size() * table_.row_bytes) {
        throw std::invalid_argument("n-gram rows: output size differs from the row count");
    }
    const std::size_t row_bytes = table_.row_bytes;
    constexpr std::size_t kPrefetchDist = 8;
    if (resident_) {
        const std::byte* blocks = resident_->data();
        const auto row_offset   = [&](std::uint32_t row) noexcept -> std::uint64_t {
            return static_cast<std::uint64_t>(row / table_.rows_per_block) * table_.block_bytes +
                   static_cast<std::uint64_t>(row % table_.rows_per_block) * row_bytes;
        };
        const auto copy_range = [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    const std::uint64_t next_at = row_offset(rows[i + kPrefetchDist]);
                    __builtin_prefetch(blocks + next_at, 0, 0);
                    if (row_bytes > 64) { __builtin_prefetch(blocks + next_at + 64, 0, 0); }
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::uint64_t at = row_offset(rows[i]);
                std::memcpy(out.data() + i * row_bytes, blocks + at, row_bytes);
            }
        };
        if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                const std::size_t lo = rows.size() * t / n_threads;
                const std::size_t hi = rows.size() * (t + 1) / n_threads;
                copy_range(lo, hi);
            });
        } else {
            copy_range(0, rows.size());
        }
        counters_.rows += rows.size();
        counters_.hits += rows.size();
        return;
    }
    misses_.clear();
    if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
        std::array<std::vector<std::uint64_t>, kReadThreads> local_misses;
        std::array<std::uint64_t, kReadThreads> local_hits{};
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = rows.size() * t / n_threads;
            const std::size_t hi = rows.size() * (t + 1) / n_threads;
            auto& my_misses      = local_misses[t];
            std::uint64_t hits   = 0;
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::size_t slot = find_slot(rows[i]);
                if (slot != std::numeric_limits<std::size_t>::max()) {
                    std::memcpy(out.data() + i * row_bytes, cache_->data() + slot * row_bytes, row_bytes);
                    ++hits;
                } else {
                    my_misses.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
                }
            }
            local_hits[t] = hits;
        });
        std::size_t total_misses = 0;
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            counters_.hits += local_hits[t];
            total_misses += local_misses[t].size();
        }
        misses_.reserve(total_misses);
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            misses_.insert(misses_.end(), local_misses[t].begin(), local_misses[t].end());
        }
    } else {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (i + kPrefetchDist < rows.size() && rows[i + kPrefetchDist] < table_.rows) {
                __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
            }
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
            const std::size_t slot = find_slot(rows[i]);
            if (slot != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(out.data() + i * row_bytes, cache_->data() + slot * row_bytes, row_bytes);
                ++counters_.hits;
            } else {
                misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
            }
        }
    }
    counters_.rows += rows.size();
    if (misses_.empty()) { return; }
    const auto start = std::chrono::steady_clock::now();
    // One read per distinct block: a block serves every missing row it holds, however often each
    // appears in the call.
    std::sort(misses_.begin(), misses_.end());
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    if (blocks >= kParallelBlocks) {
        // Each thread reads a slice of the blocks into its own ring and copies their rows to `out`
        // (distinct indices); the cache is filled afterwards on this thread, from `out`.
        const std::size_t ring_bytes = kParallelInFlight * table_.block_bytes;
        const std::uint64_t* read_offsets = offsets_.data();
        if (scatter_) {
            std::size_t stride = 97;
            while (std::gcd(stride, blocks) != 1) { stride += 2; }
            scattered_offsets_.resize(blocks);
            scattered_blocks_.resize(blocks);
            for (std::size_t k = 0; k < blocks; ++k) {
                const std::size_t b   = (k * stride) % blocks;
                scattered_offsets_[k] = offsets_[b];
                scattered_blocks_[k]  = b;
            }
            read_offsets = scattered_offsets_.data();
        }
        const std::size_t active_threads = std::min<std::size_t>(kReadThreads, std::max<std::size_t>(2, blocks / 2));
        pool_->run(active_threads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = blocks * t / n_threads, hi = blocks * (t + 1) / n_threads;
            file_.read_direct_blocks(
                std::span<const std::uint64_t>(read_offsets + lo, hi - lo), table_.block_bytes,
                std::span<std::byte>(parallel_ring_ + t * ring_bytes, ring_bytes),
                [&](std::size_t b, std::span<const std::byte> block) {
                    const std::size_t idx = scatter_ ? scattered_blocks_[lo + b] : lo + b;
                    for (std::size_t m = first_miss_[idx]; m < first_miss_[idx + 1]; ++m) {
                        const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                        std::memcpy(out.data() + i * row_bytes,
                                    block.data() + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
                    }
                });
        });
        if (parallel_gather_ && misses_.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                for (const std::uint64_t miss : misses_) {
                    const auto i          = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                    const std::uint32_t r = rows[i];
                    if (((set_of(r) >> 6U) % n_threads) == t) {
                        insert_cache(r, out.data() + i * row_bytes, row_bytes);
                    }
                }
            });
        } else {
            for (const std::uint64_t miss : misses_) {
                const auto i = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                insert_cache(rows[i], out.data() + i * row_bytes, row_bytes);
            }
        }
        counters_.reads += blocks;
        counters_.read_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        return;
    }
    file_.read_direct_blocks(
        offsets_, table_.block_bytes, std::span<std::byte>(ring_, kInFlight * table_.block_bytes),
        [&](std::size_t b, std::span<const std::byte> block) {
            for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                const auto i         = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                const std::byte* row = block.data() + (rows[i] % table_.rows_per_block) * row_bytes;
                std::memcpy(out.data() + i * row_bytes, row, row_bytes);
                insert_cache(rows[i], row, row_bytes);
            }
        });
    counters_.reads += offsets_.size();
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

void NgramVolume::resolve_slots(std::span<const std::uint32_t> rows, std::span<std::uint32_t> out_slots,
                                std::span<std::byte> fallback_out, bool keep_pinned) {
    if (resident_) {
        throw std::logic_error("n-gram slots: resident volume uses direct table hashing");
    }
    if (out_slots.size() != rows.size()) {
        throw std::invalid_argument("n-gram slots: slot span differs from the row count");
    }
    const std::size_t row_bytes = table_.row_bytes;
    if (fallback_out.size() != rows.size() * row_bytes) {
        throw std::invalid_argument("n-gram slots: fallback buffer size differs from the row count");
    }
    if (rows.empty()) {
        if (!keep_pinned && !pinned_slots_.empty()) { unpin_slots(); }
        return;
    }

    constexpr std::uint8_t kRefBit      = 0x01U;
    constexpr std::uint8_t kPinBit      = 0x02U;
    constexpr std::size_t kPrefetchDist = 8;

    misses_.clear();
    if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
        std::array<std::vector<std::uint64_t>, kReadThreads> local_misses;
        std::array<std::uint64_t, kReadThreads> local_hits{};
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = rows.size() * t / n_threads;
            const std::size_t hi = rows.size() * (t + 1) / n_threads;
            auto& my_misses      = local_misses[t];
            std::uint64_t hits   = 0;
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::size_t slot = find_slot(rows[i], kRefBit);
                if (slot != std::numeric_limits<std::size_t>::max()) {
                    out_slots[i] = static_cast<std::uint32_t>(slot);
                    ++hits;
                } else {
                    out_slots[i] = kStagingSlotBit;
                    my_misses.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
                }
            }
            local_hits[t] = hits;
        });
        std::size_t total_misses = 0;
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            counters_.hits += local_hits[t];
            total_misses += local_misses[t].size();
        }
        misses_.reserve(total_misses);
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            misses_.insert(misses_.end(), local_misses[t].begin(), local_misses[t].end());
        }
    } else {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (i + kPrefetchDist < rows.size() && rows[i + kPrefetchDist] < table_.rows) {
                __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
            }
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
            const std::size_t slot = find_slot(rows[i], kRefBit);
            if (slot != std::numeric_limits<std::size_t>::max()) {
                out_slots[i] = static_cast<std::uint32_t>(slot);
                ++counters_.hits;
            } else {
                out_slots[i] = kStagingSlotBit;
                misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
            }
        }
    }
    counters_.rows += rows.size();

    if (misses_.empty()) {
        if (keep_pinned) {
            for (const std::uint32_t s : out_slots) {
                if (s < kStagingSlotBit) {
                    ref_bits_[s] |= kPinBit;
                    pinned_slots_.push_back(s);
                }
            }
        } else if (!pinned_slots_.empty()) {
            unpin_slots();
        }
        return;
    }

    const auto pin_hit_range = [&](std::size_t lo, std::size_t hi, bool atomic) {
        for (std::size_t i = lo; i < hi; ++i) {
            if (i + kPrefetchDist < hi && out_slots[i + kPrefetchDist] < kStagingSlotBit) {
                __builtin_prefetch(ref_bits_.data() + out_slots[i + kPrefetchDist], 1, 1);
            }
            const std::uint32_t s = out_slots[i];
            if (s < kStagingSlotBit) {
                if (atomic) {
                    if ((__atomic_load_n(&ref_bits_[s], __ATOMIC_RELAXED) & kPinBit) == 0U) {
                        __atomic_fetch_or(&ref_bits_[s], kPinBit, __ATOMIC_RELAXED);
                    }
                } else {
                    ref_bits_[s] |= kPinBit;
                }
            }
        }
    };
    if (parallel_gather_ && out_slots.size() >= kParallelGatherRows) {
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            pin_hit_range(out_slots.size() * t / n_threads, out_slots.size() * (t + 1) / n_threads, /*atomic=*/true);
        });
    } else {
        pin_hit_range(0, out_slots.size(), /*atomic=*/false);
    }

    const auto start = std::chrono::steady_clock::now();
    std::sort(misses_.begin(), misses_.end());
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    if (blocks >= kParallelBlocks) {
        const std::size_t ring_bytes      = kParallelInFlight * table_.block_bytes;
        const std::uint64_t* read_offsets = offsets_.data();
        if (scatter_) {
            std::size_t stride = 97;
            while (std::gcd(stride, blocks) != 1) { stride += 2; }
            scattered_offsets_.resize(blocks);
            scattered_blocks_.resize(blocks);
            for (std::size_t k = 0; k < blocks; ++k) {
                const std::size_t b   = (k * stride) % blocks;
                scattered_offsets_[k] = offsets_[b];
                scattered_blocks_[k]  = b;
            }
            read_offsets = scattered_offsets_.data();
        }
        const std::size_t active_threads = std::min<std::size_t>(kReadThreads, std::max<std::size_t>(2, blocks / 2));
        pool_->run(active_threads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = blocks * t / n_threads, hi = blocks * (t + 1) / n_threads;
            file_.read_direct_blocks(
                std::span<const std::uint64_t>(read_offsets + lo, hi - lo), table_.block_bytes,
                std::span<std::byte>(parallel_ring_ + t * ring_bytes, ring_bytes),
                [&](std::size_t b, std::span<const std::byte> block) {
                    const std::size_t idx = scatter_ ? scattered_blocks_[lo + b] : lo + b;
                    for (std::size_t m = first_miss_[idx]; m < first_miss_[idx + 1]; ++m) {
                        const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                        std::memcpy(fallback_out.data() + i * row_bytes,
                                    block.data() + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
                    }
                });
        });
        if (parallel_gather_ && misses_.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                for (const std::uint64_t miss : misses_) {
                    const auto i          = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                    const std::uint32_t r = rows[i];
                    if (((set_of(r) >> 6U) % n_threads) == t) {
                        out_slots[i] =
                            insert_cache_slot(r, fallback_out.data() + i * row_bytes, row_bytes, /*pin=*/true);
                    }
                }
            });
        } else {
            for (const std::uint64_t miss : misses_) {
                const auto i = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                out_slots[i] =
                    insert_cache_slot(rows[i], fallback_out.data() + i * row_bytes, row_bytes, /*pin=*/true);
            }
        }
        counters_.reads += blocks;
    } else {
        file_.read_direct_blocks(
            offsets_, table_.block_bytes, std::span<std::byte>(ring_, kInFlight * table_.block_bytes),
            [&](std::size_t b, std::span<const std::byte> block) {
                for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                    const auto i             = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                    const std::byte* row     = block.data() + (rows[i] % table_.rows_per_block) * row_bytes;
                    const std::uint32_t slot = insert_cache_slot(rows[i], row, row_bytes, /*pin=*/true);
                    out_slots[i]             = slot;
                    if (slot == kStagingSlotBit) { std::memcpy(fallback_out.data() + i * row_bytes, row, row_bytes); }
                }
            });
        counters_.reads += offsets_.size();
    }
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());

    if (keep_pinned) {
        for (const std::uint32_t s : out_slots) {
            if (s < kStagingSlotBit) { pinned_slots_.push_back(s); }
        }
    } else {
        constexpr std::uint8_t kUnpinMask = static_cast<std::uint8_t>(~kPinBit);
        const auto unpin_out_range        = [&](std::size_t lo, std::size_t hi, bool atomic) {
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && out_slots[i + kPrefetchDist] < kStagingSlotBit) {
                    __builtin_prefetch(ref_bits_.data() + out_slots[i + kPrefetchDist], 1, 1);
                }
                const std::uint32_t s = out_slots[i];
                if (s < kStagingSlotBit) {
                    if (atomic) {
                        if ((__atomic_load_n(&ref_bits_[s], __ATOMIC_RELAXED) & kPinBit) != 0U) {
                            __atomic_fetch_and(&ref_bits_[s], kUnpinMask, __ATOMIC_RELAXED);
                        }
                    } else {
                        ref_bits_[s] &= kUnpinMask;
                    }
                }
            }
        };
        if (parallel_gather_ && out_slots.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                unpin_out_range(out_slots.size() * t / n_threads, out_slots.size() * (t + 1) / n_threads,
                                /*atomic=*/true);
            });
        } else {
            unpin_out_range(0, out_slots.size(), /*atomic=*/false);
        }
        if (!pinned_slots_.empty()) { unpin_slots(); }
    }
}

bool NgramVolume::cached(std::span<const std::uint32_t> rows) noexcept {
    if (resident_) {
        for (const std::uint32_t row : rows) {
            if (row >= table_.rows) { return false; }
        }
        return true;
    }
    for (const std::uint32_t row : rows) {
        if (row >= table_.rows || find_slot(row) == std::numeric_limits<std::size_t>::max()) { return false; }
    }
    return true;
}

NgramVolume::ReadProbe NgramVolume::probe_reads(std::size_t reads, double max_seconds) {
    ReadProbe probe;
    if (resident_ || table_.blocks == 0 || reads == 0) { return probe; }
    // A different set of blocks each start, so the drive's own cache cannot answer the same ones.
    // Reads are issued through read_direct_blocks in waves of up to kInFlight blocks, matching how
    // read_rows drives the volume on NVMe.
    std::uint64_t state = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U;
    std::array<std::uint64_t, kInFlight> batch_offsets{};
    const auto start = std::chrono::steady_clock::now();
    while (probe.reads < reads) {
        const std::size_t batch = std::min<std::size_t>(kInFlight, reads - probe.reads);
        for (std::size_t i = 0; i < batch; ++i) {
            state            = state * 6364136223846793005ULL + 1442695040888963407ULL;
            batch_offsets[i] = table_.header_bytes + (state >> 33U) % table_.blocks * table_.block_bytes;
        }
        std::size_t completed = 0;
        file_.read_direct_blocks(
            std::span<const std::uint64_t>(batch_offsets.data(), batch), table_.block_bytes,
            std::span<std::byte>(ring_, batch * table_.block_bytes),
            [&](std::size_t, std::span<const std::byte> block) {
                if (block.size() == table_.block_bytes) { ++completed; }
            });
        if (completed != batch) {
            throw std::runtime_error("short n-gram volume read in the read-rate probe");
        }
        probe.reads += batch;
        probe.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (probe.seconds >= max_seconds) { break; }
    }
    return probe;
}

std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact) {
    return std::filesystem::path(artifact.string() + ".ngram");
}

NgramTableConfig resolve_ngram_volume(const std::filesystem::path& path, const PleConfig& ple) {
    const auto fail = [&](const std::string& why) { throw std::runtime_error(path.string() + ": " + why); };
    // The header's first page, read unbuffered like every later read of the volume: once a process has
    // read a file through the cache, Windows completes its unbuffered reads about one at a time (~12K
    // reads/s; F9, Basalt #57).
    std::array<std::byte, kHeaderFieldsBytes> header{};
    {
        std::unique_ptr<ReadOnlyFile> file;
        try {
            file = std::make_unique<ReadOnlyFile>(path, FileMapping::None);
        } catch (const std::exception&) { fail("cannot open the n-gram volume"); }
        std::vector<std::byte> page(2 * 4096);
        const auto base = reinterpret_cast<std::uintptr_t>(page.data());
        const std::span<std::byte> aligned(page.data() + (4096 - base % 4096) % 4096, 4096);
        if (file->read_direct(0, aligned) < header.size()) { fail("short n-gram volume header"); }
        std::memcpy(header.data(), aligned.data(), header.size());
    }
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion) {
        fail("not an n-gram volume (v1)");
    }
    NgramTableConfig out;
    out.header_bytes   = read_le<std::uint32_t>(p + 12);
    out.rows           = read_le<std::uint64_t>(p + 16);
    out.row_bytes      = read_le<std::uint32_t>(p + 24);
    out.rows_per_block = read_le<std::uint32_t>(p + 28);
    out.block_bytes    = read_le<std::uint32_t>(p + 32);
    out.blocks         = read_le<std::uint64_t>(p + 36);
    std::memcpy(out.volume_id.data(), p + 44, 16);
    // A corrupt header's empty rows would match a format this head width cannot hold (row_bytes_of's 0).
    if (out.row_bytes == 0) { fail("the n-gram volume header records rows of 0 bytes"); }
    // The row format: the header's tag, or for a volume written before the tag, the row size: head_width
    // FP8 codes, IQ4_NL blocks of 32 (18 bytes each) or head_width BF16 values. NVFP4 rows (head_width / 2
    // code bytes and head_width / 16 scales) have IQ4_NL's size, so they carry the tag or match a known
    // pre-tag NVFP4 volume id.
    const std::uint32_t width = ple.head_width();
    const auto row_bytes_of = [&](NgramRowFormat format) -> std::uint32_t {
        switch (format) {
        case NgramRowFormat::Fp8E4m3: return width;
        case NgramRowFormat::Iq4Nl: return width % 32 == 0 ? width / 32 * 18 : 0;
        case NgramRowFormat::Bf16: return 2 * width;
        case NgramRowFormat::Nvfp4: return width % 16 == 0 ? width / 2 + width / 16 : 0;
        }
        return 0;
    };
    bool known_untagged_nvfp4 = false;
    for (const KnownNvfp4Volume& known : kKnownNvfp4Volumes) {
        if (known.id == out.volume_id) { known_untagged_nvfp4 = true; }
    }
    const std::uint16_t tag = read_le<std::uint16_t>(p + kFormatOffset);
    if (tag != 0) {
        if (tag > 4) { fail("unknown n-gram row format tag " + std::to_string(tag)); }
        constexpr NgramRowFormat kTagged[] = {NgramRowFormat::Fp8E4m3, NgramRowFormat::Iq4Nl, NgramRowFormat::Bf16,
                                              NgramRowFormat::Nvfp4};
        out.format = kTagged[tag - 1];
        if (out.row_bytes != row_bytes_of(out.format)) {
            fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes differ from its format's");
        }
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Bf16)) {
        out.format = NgramRowFormat::Bf16;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Fp8E4m3)) {
        out.format = NgramRowFormat::Fp8E4m3;
    } else if ((ple.table.format == NgramRowFormat::Nvfp4 && out.volume_id == ple.table.volume_id &&
                out.row_bytes == row_bytes_of(NgramRowFormat::Nvfp4)) ||
               (known_untagged_nvfp4 && out.row_bytes == row_bytes_of(NgramRowFormat::Nvfp4))) {
        out.format = NgramRowFormat::Nvfp4;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Iq4Nl)) {
        out.format = NgramRowFormat::Iq4Nl;
    } else {
        fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes fit no table of this model");
    }
    // Its own volume (the artifact's format and volume id): the artifact's table and, for FP8 and
    // NVFP4, its scale.
    if (out.format == ple.table.format && out.volume_id == ple.table.volume_id) { return ple.table; }
    // Another table of this model, in any of the four formats: its own geometry and id, and an FP8
    // table's scale or an NVFP4 table's multiplier from its header (a quantization's scale is a
    // property of the volume, not of the artifact).
    out.file_bytes = static_cast<std::uint64_t>(out.header_bytes) + out.blocks * out.block_bytes;
    if (out.rows != ple.table.rows || out.block_bytes != 4096 || out.header_bytes != 4096 ||
        out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block) {
        fail("the n-gram volume's geometry differs from this model's table");
    }
    if (out.format == NgramRowFormat::Fp8E4m3) {
        // Its header's scale, or a published volume's known one.
        std::uint16_t scale = read_le<std::uint16_t>(p + kScaleOffset);
        for (const KnownFp8Volume& known : kKnownFp8Volumes) {
            if (scale == 0 && known.id == out.volume_id) { scale = known.scale; }
        }
        if (!valid_fp8_scale(scale)) {
            fail("this FP8 n-gram volume records no scale, so it can only serve the artifact it was written for; "
                 "use the BF16 or IQ4_NL volume, or NVIDIA's published FP8 volume");
        }
        out.fp8_scale = scale;
    }
    if (out.format == NgramRowFormat::Nvfp4) {
        std::uint32_t scale = read_le<std::uint32_t>(p + kNvfp4ScaleOffset);
        for (const KnownNvfp4Volume& known : kKnownNvfp4Volumes) {
            if (scale == 0 && known.id == out.volume_id) { scale = known.scale; }
        }
        if (!valid_nvfp4_scale(scale)) { fail("this NVFP4 n-gram volume records no valid multiplier"); }
        out.nvfp4_scale = scale;
    }
    return out;
}

} // namespace infernix::models::qwen4_exp
