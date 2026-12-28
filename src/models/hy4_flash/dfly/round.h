#pragma once

// What one verified round says about its drafts. Counted here, before the Engine decides how much of the round it takes: a
// reply that ends or is cut inside a round does not make its drafts worse guesses.

#include <cstdint>
#include <span>

namespace infernix::models::hy4_flash::dfly {

struct RoundReading {
    std::int32_t drawn   = 0; ///< tokens the round gives: the target's draws up to its first other token or first failed row
    std::int32_t matched = 0; ///< drafts equal to the target's own draw at their place, all drafts before them being so too
    std::int32_t judged  = 0; ///< drafts that were compared with such a draw: `matched`, and the first wrong one
};

/// `draws`: the target's draw after each row that did not fail, from the first on; one row more than drafts when none failed.
/// A failed row judges nothing: the draft it would have been compared with is neither right nor wrong.
[[nodiscard]] constexpr RoundReading read_round(std::span<const std::int32_t> draws, std::span<const std::int32_t> drafts) noexcept {
    RoundReading out;
    for (const std::int32_t token : draws) {
        const auto row = static_cast<std::size_t>(out.drawn++);
        if (row == drafts.size()) { break; }
        ++out.judged;
        if (token != drafts[row]) { break; }
        ++out.matched;
    }
    return out;
}

} // namespace infernix::models::hy4_flash::dfly
