#pragma once

// The Engram stage: n-gram row ids from token ids alone, and their rows read from the NVMe volume by a
// worker, ahead of the pass that needs them.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/hy4_flash/config.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::hy4_flash::execution {

/// Volume rows of one Engram layer: rows[16 t + j] for token t of `tokens`. `history` holds the (at most 2)
/// token ids before tokens[0], oldest first; positions before the sequence count as the pad token.
void engram_rows(const EngramConfig& config, const EngramLayerConfig& layer, std::span<const std::int32_t> token_map,
                 std::span<const std::int32_t> history, std::span<const std::int32_t> tokens,
                 std::span<std::uint32_t> rows);

class EngramStage {
public:
    struct Request;
    /// One pass's rows. The buffer behind it is reused once the last copy is gone, so a holder keeps it until
    /// the device has finished reading. Dropping it before the read has begun cancels the read; a read under way is
    /// waited for, but not tried again.
    using Ticket = std::shared_ptr<Request>;

    /// `path` must be the artifact's own BF16 volume. max_tokens bounds one request; layers past `layers` are
    /// not read.
    EngramStage(const Config& config, std::span<const std::int32_t> token_map, const std::filesystem::path& path,
                std::uint32_t layers, std::int32_t max_tokens);
    ~EngramStage();
    EngramStage(const EngramStage&)            = delete;
    EngramStage& operator=(const EngramStage&) = delete;

    /// Opens and closes the volume: throws when it is missing, cut short or another artifact's. For a caller
    /// that wants to know before it loads the model.
    static void check_volume(const Config& config, const std::filesystem::path& path);
    [[nodiscard]] static std::uint64_t host_bytes(const Config& config, std::uint32_t layers, std::int32_t max_tokens);

    /// Starts reading. Returns at once unless kBuffers requests are still held.
    [[nodiscard]] Ticket request(std::span<const std::int32_t> history, std::span<const std::int32_t> tokens);
    /// Waits for the read and gives layer record `index`'s rows, BF16 [96, 16, T], readable by the device.
    /// A read that failed, and failed again after two short pauses, throws runtime::RecoverableExecutionError.
    /// No row of such a request is ever given out.
    [[nodiscard]] Tensor rows(const Ticket& ticket, int index) const;

    struct Counters {
        std::uint64_t rows = 0, hits = 0, reads = 0, retries = 0;
        double read_seconds = 0.0, wait_seconds = 0.0;
    };
    [[nodiscard]] Counters counters() const;

    static constexpr int kBuffers = 3; // the running pass, the next one and the one being read

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::hy4_flash::execution
