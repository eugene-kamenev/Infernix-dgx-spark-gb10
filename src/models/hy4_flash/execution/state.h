#pragma once

// The attention state of one sequence: latent rows (64-token pages on sparse layers, a 640-slot ring on
// sliding ones), finished group keys, and the raw token keys of the last 64 positions.
//
// A pass writes its rows in place past the committed end; nothing is staged. commit(n) keeps the first n of
// them, and later passes overwrite the rest.
//
// Latent and group pages keep every committed position. Only the rings forget, so a copy of the sliding rings (a
// RingCheckpoint) is all it takes to return to an earlier length: resume() puts it back and reads on from there.

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/group_index.h"
#include "infernix/ops/hy4_latent_attention.h"
#include "models/hy4_flash/config.h"

#include <cstdint>
#include <vector>

namespace infernix::models::hy4_flash::execution {

/// The most rows a pass may leave uncommitted: what the sliding ring can take back.
inline constexpr std::int32_t kMaxProvisionalRows = ops::latent_ring_max_rollback(ops::kLatentRing);
/// Slots kept past max_context for a drafted block (DFly2.1's seven rows and their anchor), one page.
inline constexpr std::int32_t kReservedTokens = 64;

/// What a resumed length must be a multiple of: no group is then open, so no token key of the ring is read.
inline constexpr std::int32_t kResumeGrid = ops::kGroupTokens;

struct LayerState {
    ops::LatentCache latents;
    ops::GroupIndexState index; // sparse layers
};

/// The sliding rings of a State as they stood at length(), in memory of the caller's.
class RingCheckpoint {
public:
    RingCheckpoint() noexcept = default;
    /// `storage` holds State::ring_bytes().
    explicit RingCheckpoint(DeviceSpan storage) noexcept : storage_(storage) {}
    [[nodiscard]] std::int32_t length() const noexcept { return length_; } ///< 0: holds nothing
    void clear() noexcept { length_ = 0; }
    /// Whether the rings still hold what a pass at `length` reads. A shorter text needs the same tokens below `length`.
    [[nodiscard]] bool reaches(std::int32_t length) const noexcept {
        return length > 0 && length % kResumeGrid == 0 && length <= length_ && high_ - length <= kMaxProvisionalRows;
    }

private:
    friend class State;
    DeviceSpan storage_;
    std::int32_t length_ = 0;
    std::int32_t high_   = 0; // one past the highest position the copy holds; above length_ after rows were taken back
};

class State {
public:
    State(const Config& config, std::uint32_t layers, std::uint32_t max_context);
    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] static std::uint64_t device_bytes(const Config& config, std::uint32_t layers, std::uint32_t max_context);

    /// Bytes of one RingCheckpoint, a multiple of 256.
    [[nodiscard]] static std::uint64_t ring_bytes(const Config& config, std::uint32_t layers);

    [[nodiscard]] std::int32_t length() const noexcept { return committed_; }
    [[nodiscard]] std::int32_t provisional() const noexcept { return provisional_; }
    /// One past the highest position the rings hold; above length() after rows were taken back.
    [[nodiscard]] std::int32_t high() const noexcept { return high_; }
    [[nodiscard]] std::int32_t capacity() const noexcept { return pages_ * 64; }
    [[nodiscard]] std::int32_t max_context() const noexcept { return max_context_; }

    /// Declares that the next pass writes `rows` rows at length(). Uncommitted rows are dropped first.
    void append(std::int32_t rows);
    /// Keeps the first `rows` provisional rows.
    void commit(std::int32_t rows);
    /// The rings still hold what the next pass at `length` reads.
    [[nodiscard]] bool can_return_to(std::int32_t length) const noexcept;
    void reset() noexcept;

    /// Copies the rings, on `stream`. Refused while rows are provisional.
    void save(RingCheckpoint& to, cudaStream_t stream) const;
    /// Goes back to `length` <= length(), a length `from` reaches; `from` must be of the tokens this State holds there.
    /// Whatever ran since the checkpoint, the State then equals one that has read exactly `length` tokens.
    void resume(const RingCheckpoint& from, std::int32_t length, cudaStream_t stream);
    /// Takes the first `length` tokens of another State of the same shape: its pages up to there, and `from` of its rings.
    void copy_prefix(const State& other, const RingCheckpoint& from, std::int32_t length, cudaStream_t stream);

    [[nodiscard]] std::uint32_t layers() const noexcept { return static_cast<std::uint32_t>(layers_.size()); }
    [[nodiscard]] const LayerState& layer(std::uint32_t index) const { return layers_.at(index); }
    [[nodiscard]] const Tensor& table_rows() const noexcept { return table_rows_; }
    [[nodiscard]] const Tensor& block_tables() const noexcept { return block_tables_; }

private:
    std::int32_t max_context_ = 0;
    std::int32_t pages_       = 0;
    std::int32_t committed_   = 0;
    std::int32_t provisional_ = 0;
    std::int32_t high_        = 0; // one past the highest position the rings hold
    std::int32_t floor_       = 0; // where resume() went back to: the token keys below it are another text's
    std::uint64_t ring_bytes_ = 0; // the sliding rings, contiguous at the arena's start
    DeviceArena arena_;
    std::vector<LayerState> layers_;
    Tensor table_rows_, block_tables_;
};

} // namespace infernix::models::hy4_flash::execution
