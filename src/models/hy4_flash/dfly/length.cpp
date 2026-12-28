#include "models/hy4_flash/dfly/length.h"

#include <algorithm>
#include <cmath>

namespace infernix::models::hy4_flash::dfly {
namespace {
// Chosen on 27 recorded texts (nine prompts), each judged with settings chosen on the other prompts.
constexpr double kSlope = 0.5, kOffset = -1.0; // the correction a text starts from
constexpr double kStrength = 4.0;              // how firmly it is held there
constexpr double kMemory   = 0.995;            // decay of what the correction has seen, per round
constexpr std::int32_t kFirstPause = 8, kLongestPause = 64;
constexpr double kPace  = 0.95; // decay of the pace, per drafted round
constexpr double kStart = 6.0;  // tokens at plain pace that a text starts with
constexpr double kPrior = 12.0; // drafts the starting acceptance of 0.7 counts for
} // namespace

LengthPolicy::LengthPolicy(const RoundCosts& costs) noexcept
    : costs_(costs), tokens_(kStart), ms_(kStart * costs.pass[0]), matched_(kPrior * 0.7), judged_(kPrior), a_(kSlope), b_(kOffset), wait_(kFirstPause) {}

double LengthPolicy::worth() const noexcept { return std::max(1.0 / costs_.pass[0], tokens_ / ms_); }

// Verify this draft when some run of drafts starting with it earns its time. `reach` is the chance that every draft before
// this slot is kept; later slots are assumed to do as recent ones did.
bool LengthPolicy::more(std::size_t slot, double chance, double& reach) const noexcept {
    const double price = worth(), rate = matched_ / judged_;
    reach *= chance;
    double gain = 0, later = reach;
    for (std::size_t w = slot + 1; w < costs_.pass.size(); ++w) {
        gain += later - price * (costs_.pass[w] - costs_.pass[w - 1]);
        if (gain >= 0) { return true; }
        later *= rate;
    }
    return false;
}

std::int32_t LengthPolicy::length(std::span<const float> confidence) noexcept {
    slots_ = std::min(confidence.size(), logit_.size());
    for (std::size_t i = 0; i < slots_; ++i) {
        const double c = std::clamp(static_cast<double>(confidence[i]), 1e-4, 1 - 1e-4);
        logit_[i]      = std::log(c / (1 - c));
        chance_[i]     = 1 / (1 + std::exp(-(a_ * logit_[i] + b_)));
    }
    double reach  = 1;
    std::size_t k = 0;
    while (k < slots_ && more(k, chance_[k], reach)) { ++k; }
    return static_cast<std::int32_t>(k);
}

// One Newton step on the log loss of the drafts the round judged, held to the starting correction.
void LengthPolicy::learn(std::size_t judged, std::size_t matched) noexcept {
    double da = -(1 - kMemory) * kStrength * (a_ - kSlope), db = -(1 - kMemory) * kStrength * (b_ - kOffset);
    for (auto& c : curvature_) { c *= kMemory; }
    for (std::size_t i = 0; i < judged; ++i) {
        const double x = logit_[i], p = chance_[i], w = p * (1 - p), miss = (i < matched ? 1.0 : 0.0) - p;
        curvature_[0] += w * x * x, curvature_[1] += w * x, curvature_[2] += w;
        da += miss * x, db += miss;
    }
    const double aa = curvature_[0] + kStrength, ab = curvature_[1], bb = curvature_[2] + kStrength, det = aa * bb - ab * ab;
    a_ = std::clamp(a_ + (bb * da - ab * db) / det, 0.1, 2.0);
    b_ = std::clamp(b_ + (aa * db - ab * da) / det, -4.0, 2.0);
}

void LengthPolicy::finished(std::int32_t verified, const RoundReading& round) noexcept {
    if (verified < 0) {
        if (pause_ > 0) { --pause_; }
        return;
    }
    tokens_ = kPace * tokens_ + round.drawn;
    ms_     = kPace * ms_ + costs_.pass[static_cast<std::size_t>(verified)] + costs_.draft;
    matched_ = 0.98 * matched_ + round.matched;
    judged_  = 0.98 * judged_ + round.judged;
    if (tokens_ / ms_ < 1 / costs_.pass[0]) {
        pause_ = wait_, wait_ = std::min(2 * wait_, kLongestPause);
        tokens_ = kStart / 2, ms_ = tokens_ * costs_.pass[0]; // the next try starts level with plain steps
    } else if (round.matched == verified && verified >= 3) {
        wait_ = kFirstPause;
    }
    const auto judged = std::min(static_cast<std::size_t>(round.judged), slots_);
    if (judged > 0) { learn(judged, static_cast<std::size_t>(round.matched)); }
    slots_ = 0;
}

} // namespace infernix::models::hy4_flash::dfly
