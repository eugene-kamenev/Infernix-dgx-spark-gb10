#include "runtime/contract/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

void validate(const ResolvedSamplingParameters& sampling, bool full_vocabulary, std::int32_t top_k_limit) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F) {
        throw std::invalid_argument("temperature must be in [0,2]");
    }
    if (sampling.top_k < (full_vocabulary ? 0 : 1) || sampling.top_k > top_k_limit) {
        throw std::invalid_argument(full_vocabulary
                                        ? "resolved top_k must be in [0," + std::to_string(top_k_limit) + "]"
                                        : "resolved top_k must be in [1," + std::to_string(top_k_limit) + "]");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F) {
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    }
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F) {
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
    }
    if (!std::isfinite(sampling.dry_multiplier) || sampling.dry_multiplier < 0.0F) {
        throw std::invalid_argument("dry_multiplier must be finite and >= 0");
    }
    if (!std::isfinite(sampling.dry_base) || sampling.dry_base <= 1.0F) {
        throw std::invalid_argument("dry_base must be finite and > 1");
    }
    if (sampling.dry_allowed_length < 1 || sampling.dry_allowed_length > 64) {
        throw std::invalid_argument("dry_allowed_length must be in [1,64]");
    }
    if (sampling.dry_penalty_last_n < -1) {
        throw std::invalid_argument("dry_penalty_last_n must be >= -1");
    }
}

} // namespace

void dry_penalties(std::span<const TokenId> history, std::int32_t last_n, std::int32_t allowed_length,
                   float base, float multiplier, std::span<const std::uint8_t> breakers,
                   DryScratch& scratch, std::vector<DryPenalty>& out) {
    out.clear();
    const std::size_t n = history.size();
    if (multiplier <= 0.0F || n < 2) { return; }
    const std::size_t window = last_n < 0 ? n : std::min(n, static_cast<std::size_t>(last_n));
    const std::size_t allowed = static_cast<std::size_t>(std::max(allowed_length, 1));
    if (window <= allowed) { return; }
    const auto is_breaker = [&](TokenId token) {
        return !breakers.empty() && static_cast<std::size_t>(token) < breakers.size() && breakers[token];
    };
    // Z matches on the reversed window: z[i] is the suffix length before continuation
    // history[n-i]. Reusing the rightmost match keeps even a constant history linear.
    const auto token = [&](std::size_t i) { return history[n - 1 - i]; };
    if (is_breaker(token(0))) { return; }
    if (scratch.z.size() < window) { scratch.z.resize(window); }
    std::fill_n(scratch.z.data(), window, std::size_t{0});
    std::size_t left = 0, right = 0, best = 0;
    for (std::size_t i = 1; i <= window - allowed; ++i) {
        auto& m = scratch.z[i];
        if (i < right) { m = std::min(right - i, scratch.z[i - left]); }
        while (m < window - i && token(m) == token(i + m) && !is_breaker(token(m))) { ++m; }
        if (i + m > right) {
            left  = i;
            right = i + m;
        }
        best = std::max(best, m);
    }
    if (best < allowed) { return; }
    const float penalty = std::min(std::numeric_limits<float>::max(),
                                   multiplier * std::pow(base, static_cast<float>(best - allowed)));
    if (++scratch.generation == 0) {
        std::fill(scratch.seen_stamp.begin(), scratch.seen_stamp.end(), 0U);
        scratch.generation = 1;
    }
    const std::uint32_t gen = scratch.generation;
    for (std::size_t i = window - best; i > 0; --i) {
        if (scratch.z[i] != best) { continue; }
        const TokenId tok = history[n - i];
        if (tok >= 0) {
            const auto uid = static_cast<std::size_t>(tok);
            if (uid >= scratch.seen_stamp.size()) { scratch.seen_stamp.resize(uid + 1, 0U); }
            if (scratch.seen_stamp[uid] == gen) { continue; }
            scratch.seen_stamp[uid] = gen;
        } else {
            bool dup = false;
            for (const auto& entry : out) {
                if (entry.token == tok) {
                    dup = true;
                    break;
                }
            }
            if (dup) { continue; }
        }
        out.push_back({tok, penalty});
    }
}

std::vector<DryPenalty> dry_penalties(std::span<const TokenId> history, std::int32_t last_n,
                                      std::int32_t allowed_length, float base, float multiplier,
                                      std::span<const std::uint8_t> breakers) {
    DryScratch scratch;
    std::vector<DryPenalty> out;
    dry_penalties(history, last_n, allowed_length, base, multiplier, breakers, scratch, out);
    return out;
}

ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                            SamplingMode mode, const SamplingOverrides& overrides,
                                            bool constrained_output, std::int32_t top_k_limit) {
    SamplingPreset preset = defaults.for_mode(mode);
    if (constrained_output || overrides.temperature.value_or(preset.temperature) <= 0.0F) {
        preset.presence_penalty  = 0.0F;
        preset.frequency_penalty = 0.0F;
        preset.dry_multiplier    = 0.0F;
    }
    ResolvedSamplingParameters resolved{
        .temperature       = overrides.temperature.value_or(preset.temperature),
        .top_k             = overrides.top_k.value_or(preset.top_k),
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(preset.frequency_penalty),
        .dry_multiplier    = overrides.dry_multiplier.value_or(preset.dry_multiplier),
        .dry_base          = overrides.dry_base.value_or(preset.dry_base),
        .dry_allowed_length = overrides.dry_allowed_length.value_or(preset.dry_allowed_length),
        .dry_penalty_last_n = overrides.dry_penalty_last_n.value_or(preset.dry_penalty_last_n),
        .seed              = overrides.seed.value_or(0),
    };
    // The registered sampling pipeline has an exact top-20 candidate domain. Preserve the
    // existing public meaning of zero (use the target cap), then expose only concrete values to
    // runtimes.
    if (resolved.top_k == 0 && !defaults.full_vocabulary) { resolved.top_k = top_k_limit; }
    validate(resolved, defaults.full_vocabulary, top_k_limit);
    return resolved;
}

} // namespace infernix::runtime
