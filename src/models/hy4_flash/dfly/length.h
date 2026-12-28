#pragma once

// How many drafts of a block the target verifies, and whether to draft at all.
//
// The rejection rule keeps the target's distribution only if the decision to verify draft j uses nothing that depends on
// draft j's own value or on a later one. "Known before the target runs" is not enough: slot j + 1's confidence is known by
// then, but it reads draft j, so using it would keep or drop a token for being that token. The decision may use slot j's
// confidence (it reads the drafts before j) and everything of earlier rounds. more() is therefore asked once a slot, in
// order, with that slot's confidence and nothing else. Greedy and same-draw rounds give the undrafted text under any
// length, but choosing with all seven confidences gained nothing there (0.2% slower on 27 replayed texts).

#include "models/hy4_flash/dfly/round.h"

#include <array>
#include <cstdint>
#include <span>

namespace infernix::models::hy4_flash::dfly {

struct RoundCosts {
    std::array<double, 8> pass{}; ///< ms of a target pass and its logits, 1..8 rows
    double draft = 0;             ///< ms of a block of seven
};

/// Fixed costs, no clocks: the same text gives the same lengths. They follow the loaded formats: round_costs() in costs.h.
///
/// The drafter's confidence ranks drafts well but is too high, by an amount that differs between texts. It is corrected as
/// sigmoid(a logit(c) + b), with a and b following the drafts each round judges.
class LengthPolicy {
public:
    explicit LengthPolicy(const RoundCosts& costs) noexcept;

    /// Whether the next round drafts. Off for a while after drafted rounds have been slower than plain steps.
    [[nodiscard]] bool drafting() const noexcept { return pause_ == 0; }

    /// The drafts to verify, 0..confidence.size() (at most 7): calls more() slot by slot and stops at its first refusal.
    [[nodiscard]] std::int32_t length(std::span<const float> confidence) noexcept;

    /// After a round: `verified` drafts of the block last given to length() (-1: the round did not draft), and what the round
    /// said of them. Only drafts that were judged teach the correction.
    void finished(std::int32_t verified, const RoundReading& round) noexcept;

private:
    [[nodiscard]] bool more(std::size_t slot, double chance, double& reach) const noexcept;
    [[nodiscard]] double worth() const noexcept; // tokens a millisecond must bring
    void learn(std::size_t judged, std::size_t matched) noexcept;

    RoundCosts costs_;
    double tokens_, ms_;                    // decayed sums over drafted rounds
    double matched_, judged_;               // decayed sums of the rounds' readings
    double a_, b_;                          // the correction
    std::array<double, 3> curvature_{};     // of its log loss: aa, ab, bb
    std::array<double, 7> logit_{}, chance_{}; // the last block's
    std::size_t slots_ = 0;
    std::int32_t pause_ = 0, wait_;
};

} // namespace infernix::models::hy4_flash::dfly
