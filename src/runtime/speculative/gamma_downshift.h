#pragma once

// Hysteresis-guarded adaptive verify-width downshift for the DFlash2 block drafter.
//
// A wide draft block (e.g. gamma=7 for DFlash2) amortizes target decode
// bandwidth on structured code/math where 4-15 drafts are accepted per round, but wastes target
// MoE/projection work on high-entropy prose where 0-1 drafts are accepted. This controller narrows
// only the verified prefix width for single-sequence flat rounds while keeping the drafter's full
// proposal pass unchanged, preserving the target sampling law. "0-TV" here is the proposal-law
// sense; different verify widths are numerical fast-path choices and are not claimed to share
// hidden-state or output bits.

#include <algorithm>
#include <cstdint>

namespace infernix::runtime::speculative {

enum class GammaTier : std::uint8_t { Full = 0, Mid = 1, Deep = 2 };

struct GammaDownshiftConfig {
    std::uint32_t warmup_rounds     = 4;
    std::uint32_t low_streak_rounds = 4;
    float ema_alpha                 = 0.30F;
    float downshift_below           = 2.15F;
    float deep_below                = 1.75F;
    float snap_back_at              = 2.60F;
    std::int32_t mid_width          = 7;
    std::int32_t deep_width         = 5;

    [[nodiscard]] static constexpr GammaDownshiftConfig for_block16() noexcept { return {}; }

    [[nodiscard]] static constexpr GammaDownshiftConfig for_block8() noexcept {
        return GammaDownshiftConfig{
            .warmup_rounds     = 4,
            .low_streak_rounds = 4,
            .ema_alpha         = 0.30F,
            .downshift_below   = 1.85F,
            .deep_below        = 1.25F,
            .snap_back_at      = 2.40F,
            .mid_width         = 5,
            .deep_width        = 3,
        };
    }
};

struct GammaDownshift {
    GammaDownshiftConfig config = GammaDownshiftConfig::for_block16();
    GammaTier tier              = GammaTier::Full;
    std::uint32_t rounds        = 0;
    std::uint32_t low_streak    = 0;
    float ema_accept            = 0.0F;

    void reset(GammaDownshiftConfig cfg) noexcept {
        config     = cfg;
        tier       = GammaTier::Full;
        rounds     = 0;
        low_streak = 0;
        ema_accept = 0.0F;
    }

    [[nodiscard]] std::int32_t effective_width(std::int32_t proposed) const noexcept {
        if (proposed <= 0) { return 0; }
        switch (tier) {
            case GammaTier::Full: return proposed;
            case GammaTier::Mid: return std::min(proposed, config.mid_width);
            case GammaTier::Deep: return std::min(proposed, config.deep_width);
        }
        return proposed;
    }

    void observe(std::uint32_t verified, std::uint32_t accepted) noexcept {
        if (verified == 0U) { return; }
        const float acc = static_cast<float>(accepted);
        ema_accept      = (rounds == 0U) ? acc : (1.0F - config.ema_alpha) * ema_accept + config.ema_alpha * acc;
        ++rounds;

        // Instant recovery on full-block hit or strong EMA recovery.
        if (accepted >= verified || ema_accept >= config.snap_back_at) {
            tier       = GammaTier::Full;
            low_streak = 0;
            return;
        }
        if (rounds < config.warmup_rounds) { return; }

        if (ema_accept < config.downshift_below) {
            ++low_streak;
            if (low_streak >= config.low_streak_rounds) {
                tier = (ema_accept < config.deep_below) ? GammaTier::Deep : GammaTier::Mid;
            }
        } else {
            low_streak = 0;
        }
    }

    bool operator==(const GammaDownshift&) const = default;
};

} // namespace infernix::runtime::speculative
