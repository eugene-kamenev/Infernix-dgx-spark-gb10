#pragma once

// Which prompts the Program's states still hold, and where each can be taken up again. Bookkeeping only: Program
// moves the bytes this decides on.
//
// A slot is one execution::State. Only rows read by prompt passes count as held: a generated row comes from a
// narrow pass, whose bits differ from a wide one's, so a reply is read again with the next prompt. For the same
// reason a prompt is never left with fewer than kLeastPass tokens to read.

#include "models/hy4_flash/execution/state.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::hy4_flash {

/// The fewest tokens of a prompt pass. Wide passes give every row the same bits whatever their width.
inline constexpr std::int32_t kLeastPass = 64;
/// Reading fewer than this again is cheaper than a pass of its own at the system block's end.
inline constexpr std::int32_t kLeastBoundary = 512;
/// Tokens between the checkpoints of a long read.
inline constexpr std::int32_t kCheckpointGap = 4096;

/// Tokens of the next prompt pass at `at` of `end`: at most `chunk`, ending on `boundary` (0: none) where it lies
/// ahead, and never leaving a rest below kLeastPass.
[[nodiscard]] std::int32_t next_pass(std::int32_t at, std::int32_t end, std::int32_t chunk, std::int32_t boundary = 0) noexcept;

class Conversations {
public:
    Conversations(std::uint32_t slots, std::uint32_t checkpoints);

    struct Choice {
        std::uint32_t slot   = 0; ///< where the prompt is read
        std::int32_t length  = 0; ///< tokens taken over; 0: the slot starts empty
        std::uint32_t source = 0; ///< the slot they are in: `slot` itself, or one that keeps its own
        std::uint32_t index  = 0; ///< the source's checkpoint to restore
    };
    /// The most tokens of `prompt` any slot can give, and the slot to use. Changes nothing. `reuse` false: only the slot.
    [[nodiscard]] Choice choose(std::span<const std::int32_t> prompt, bool reuse = true) const;
    /// Makes choice.slot hold the first choice.length tokens of `prompt`. After a copy the slot's checkpoint 0 is the
    /// source's, up to there.
    void begin(const Choice& choice, std::span<const std::int32_t> prompt);

    /// `tokens` were read by a prompt pass and committed.
    void extend(std::uint32_t slot, std::span<const std::int32_t> tokens);
    /// Whether a checkpoint at the held end is due on a long read.
    [[nodiscard]] bool due(std::uint32_t slot) const;
    /// The index a new checkpoint at the held end goes to, another one giving way when all are used; -1: there are none.
    /// `high`: one past the highest position its rings hold.
    [[nodiscard]] std::int32_t add(std::uint32_t slot, std::int32_t high, bool boundary);
    void forget(std::uint32_t slot);

    [[nodiscard]] std::span<const std::int32_t> held(std::uint32_t slot) const { return slots_.at(slot).tokens; }
    [[nodiscard]] std::uint32_t size() const noexcept { return static_cast<std::uint32_t>(slots_.size()); }
    [[nodiscard]] std::uint32_t used_checkpoints(std::uint32_t slot) const;

private:
    // A checkpoint keeps the text it was taken after. While the slot holds another text it serves up to where the two
    // part, and all of it again if the slot returns to its text.
    struct Checkpoint {
        std::vector<std::int32_t> text; ///< empty: free
        std::int32_t high = 0;
        bool boundary     = false;
    };
    struct Slot {
        std::vector<std::int32_t> tokens;
        std::vector<Checkpoint> checkpoints;
        std::uint64_t used    = 0;
        std::int32_t prompt   = 0; ///< tokens of the prompt it is reading or has read
        std::int32_t answered = 0; ///< of the held tokens, those of prompts read to their end
    };
    [[nodiscard]] static std::int32_t serves(const Slot& slot, const Checkpoint& checkpoint);
    std::vector<Slot> slots_;
    std::uint64_t clock_ = 0;
};

} // namespace infernix::models::hy4_flash
