#pragma once

#include "infernix/types.h"

#include <span>
#include <vector>

namespace infernix::runtime {

// The largest --top-k: Muse Glimmer 1.5's published sampling uses 64.
inline constexpr std::int32_t kTopKLimit = 20, kMuseGlimmerTopKLimit = 64;

// A match needs room for both the suffix and an earlier continuation.
[[nodiscard]] inline bool dry_active(const auto& sampling) noexcept {
    return sampling.dry_multiplier > 0.0F &&
           (sampling.dry_penalty_last_n < 0 || sampling.dry_penalty_last_n > sampling.dry_allowed_length);
}

// One token a DRY step penalizes, and its subtracted logit (llama.cpp's DRY: a token that would
// continue an n-gram repeated earlier is penalized by multiplier * base^(match - allowed_length)).
struct DryPenalty {
    TokenId token;
    float penalty;
};

// Reusable host-side buffers for `dry_penalties` to avoid per-step heap allocations on decode.
struct DryScratch {
    std::vector<std::size_t> z;
    std::vector<std::uint32_t> seen_stamp;
    std::uint32_t generation = 0;
};

// The DRY penalties for the next token, from the output history (the tokens already emitted).
// `last_n` bounds the look-back window (-1: the whole history), `allowed_length` the match length
// below which a repetition is ignored, and `base`/`multiplier` shape the exponential penalty. The
// longest repeated suffix wins; every earlier occurrence's continuation token is returned once with
// the strongest penalty. `breakers` marks the tokens whose text carries a sequence breaker (newline,
// quote, punctuation, …), as llama.cpp's DRY does: a match never crosses one, so repeated short or
// structured patterns (JSON, code, "of the") are not penalized. An empty mask applies no breakers.
void dry_penalties(std::span<const TokenId> history, std::int32_t last_n, std::int32_t allowed_length,
                   float base, float multiplier, std::span<const std::uint8_t> breakers,
                   DryScratch& scratch, std::vector<DryPenalty>& out);

[[nodiscard]] std::vector<DryPenalty> dry_penalties(std::span<const TokenId> history,
                                                    std::int32_t last_n, std::int32_t allowed_length,
                                                    float base, float multiplier,
                                                    std::span<const std::uint8_t> breakers = {});

// Resolves one request at the Engine boundary. The registered preset supplies every omitted
// model-owned field; an omitted seed remains deterministic for direct Engine callers.
// `constrained_output` (a content constraint is active) drops the preset's presence and frequency
// penalties: the constrained language repeats its structure by construction (quotes, separators,
// keys), and a penalty on those tokens makes the sampler pick a legal neighbour that changes the
// content instead (a JSON string opened by the `",` token). Penalties the caller sets still apply.
[[nodiscard]] ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                                          SamplingMode mode,
                                                          const SamplingOverrides& overrides,
                                                          bool constrained_output,
                                                          std::int32_t top_k_limit = kTopKLimit);

} // namespace infernix::runtime
