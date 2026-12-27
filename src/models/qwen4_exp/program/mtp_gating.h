#pragma once

// The host side of a Qwen4Exp MTP draft round: which of a drafted chain the round verifies, how many
// draft steps the device actually ran, and whether an n-gram copy proposal is worth more per round
// time than the neural chain. Pure policy over the drafter's stored log-probabilities and the lane's
// learned per-position acceptances, so it is testable without a model.
//
// The continuation gate and the verify cut are two different decisions, and the token the gate stops
// on is not verified. The device chain (core/decode_graph.h's launch_graph_gate_product) stops after
// step j when the cumulative product of steps 0..j's binned rates falls below the round's threshold,
// so step j ran and its token is sunk; verifying it looked free, since one more column of a verify
// round costs a fraction of a plain round on GB10 (the [16384, 2560] NVFP4 GEMV is 104.3 us at T = 1
// against 106.3 us at T = 4). Measured on the W4Dense NVFP4 artifact it is not (2026-11-01, T6): the
// cut-position draft is accepted ~1-2% of the time, not the 12-26% its bin claims — the gate cuts
// exactly where the drafter's probability is overconfident — while every cut round pays that column's
// share of the verify path and every kept-0 round stops decaying to a plain one. Four interleaved
// ABBA passes with retention on: cold decode -2.1% (tg128) to -3.6% (tg256), warm -1.7%/-2.8%; before
// the cut-position outcome was excluded from the draft-length learner, -9.1%. The cut therefore drops
// the step it lands on, as before; the executed count below still reports what the round paid for.

#include "core/decode_graph.h"
#include "infernix/ops/speculative_tree.h"
#include "models/qwen3_5/ngram.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

namespace infernix::models::qwen4_exp {

// The cumulative cut of an argmax MTP chain (candidates §7 D8; Basalt draft_cum.hpp): the chain keeps
// draft j while the product over i <= j of the observed acceptance rate of draft i's probability bin
// stays at or above the request's threshold. The bins are Basalt's, as log-probability edges (the
// drafter's stored values, compared without exp, so host and device classify alike:
// core/decode_graph.h). The threshold starts at kMtpCumulativeBase and falls toward
// kMtpCumulativeFloor as the request's drafts are accepted more often than the table predicts
// (observed / expected accepted, decayed 0.97 per round, mapped linearly over 0.9..1.1). Draft-only:
// verification and outputs are unchanged. It is the cut of `--draft-tokens auto` (Dense8 MTP auto,
// ABBA x5: conv 1.0529x, 5/5, worst 1.0296; struct 1.0009x); a fixed draft length keeps the
// --spec-min-p cut (MTP-3 under this cut: conv 1.0423x, struct 0.9919x, worse in every pair;
// 2026-10-28).
inline constexpr GraphGateBins kMtpCumulativeBins{
    {-1.20397280F, -0.693147181F, -0.356674944F, -0.223143551F, -0.105360516F, -0.0512932944F, -0.0100503359F},
    {0.12F, 0.26F, 0.43F, 0.51F, 0.59F, 0.66F, 0.79F, 0.96F}};
inline constexpr float kMtpCumulativeBase  = 0.40F;
inline constexpr float kMtpCumulativeFloor = 0.32F;

// The cumulative table for sampled 16-rank MTP chains (temperature > 0): because the drafter draws
// across up to 16 ranks and verification preserves target mass over that candidate set (block
// verification), empirical single-step acceptance exceeds the argmax top-1 bin probability in lower
// top-1 log-probability bands.
inline constexpr GraphGateBins kMtpSampledCumulativeBins{
    {-2.59026717F, -2.12026354F, -1.60943791F, -1.20397280F, -0.693147181F, -0.356674944F, -0.105360516F},
    {0.22F, 0.44F, 0.58F, 0.68F, 0.76F, 0.84F, 0.91F, 0.97F}};
inline constexpr float kMtpSampledCumulativeBase  = 0.28F;
inline constexpr float kMtpSampledCumulativeFloor = 0.20F;

struct MtpCumulative {
    float threshold = kMtpCumulativeBase;
    double observed = 0.0, expected = 0.0;

    void reset(float base = kMtpCumulativeBase) {
        *this     = MtpCumulative{};
        threshold = base;
    }
    // One verified chain: `offered` drafts with these log-probabilities, `accepted` of them taken.
    void observe(const float* logprobs, std::int32_t offered, std::int32_t accepted,
                 const GraphGateBins& bins = kMtpCumulativeBins,
                 float base = kMtpCumulativeBase, float floor = kMtpCumulativeFloor) {
        if (offered <= 0) { return; }
        constexpr double kDecay = 0.97, kLowRatio = 0.9, kHighRatio = 1.1;
        double chance = 1.0, sum = 0.0;
        for (std::int32_t j = 0; j < offered; ++j) {
            chance *= static_cast<double>(graph_gate_rate(logprobs[j], bins));
            sum += chance;
        }
        observed = observed * kDecay + static_cast<double>(accepted);
        expected = expected * kDecay + sum;
        if (expected < 0.5) { return; }
        const double t = std::clamp((observed / expected - kLowRatio) / (kHighRatio - kLowRatio), 0.0, 1.0);
        threshold      = base + static_cast<float>(t) * (floor - base);
    }
};

// A draft round's readout: the drafts the round verifies and the draft steps the device ran. They
// differ whenever a gated chain stopped early — the cut step ran but is not verified (header note),
// and the drafts beyond `executed` were never written and must not be read.
struct MtpDraftCut {
    std::int32_t kept     = 0;
    std::int32_t executed = 0;
};

// The cumulative cut of one row's chain: `steps` drafts at logprobs[j * stride], cut at the first j
// whose product over i <= j falls below `threshold` — the device gate's comparison and its binary32
// multiplications in the same order, so host and device agree on every chain. `gated` says whether the
// device ran the chain under that gate (mtp_draft_gated): there step j ran exactly when every earlier
// gate passed, so the chain's last executed step is the one it was cut on; an ungated chain ran every
// step and only the host cuts. The cut step itself is not verified even though its cost is sunk: see
// the header note for the GB10 measurement.
[[nodiscard]] inline MtpDraftCut mtp_cumulative_cut(const float* logprobs, std::int32_t stride, std::int32_t steps,
                                                    float threshold, const GraphGateBins& bins, bool gated) noexcept {
    MtpDraftCut cut{steps, steps};
    for (std::int32_t j = 0; j < steps; ++j) {
        const float product = graph_gate_product(logprobs, stride, j, bins);
        if (product >= threshold) { continue; }
        cut.executed = gated ? j + 1 : steps;
        cut.kept     = j;
        break;
    }
    return cut;
}

// The fixed-length cut of one row's chain (--spec-min-p): cut at the first draft below
// `min_logprob`, which is also the device gate's comparison. There the threshold is an explicit floor
// on what a round may verify, not only on what it may keep drafting; the executed count is still
// reported, as the round paid for the cut step either way.
[[nodiscard]] inline MtpDraftCut mtp_min_logprob_cut(const float* logprobs, std::int32_t stride, std::int32_t steps,
                                                     float min_logprob, bool gated) noexcept {
    MtpDraftCut cut{steps, steps};
    for (std::int32_t j = 0; j < steps; ++j) {
        if (logprobs[j * stride] >= min_logprob) { continue; }
        cut.executed = gated ? j + 1 : steps;
        cut.kept     = j;
        break;
    }
    return cut;
}

// Expected tokens a round commits by verifying `count` drafts whose per-position acceptance is
// `accept`: the target's own token, then each draft whose whole prefix was accepted.
[[nodiscard]] inline double expected_copy_tokens(std::int32_t count, double accept) noexcept {
    double reach = 1.0, tokens = 1.0;
    for (std::int32_t j = 0; j < count; ++j) {
        reach *= accept;
        tokens += reach;
    }
    return tokens;
}

// The prefix length in [0, copies] that maximizes expected tokens per round time under `copy_accept`
// and `copy_cost`, while enforcing an optional minimum expected per-draft acceptance rate
// `min_accept` (sum_{j=1..k} copy_accept^j / k >= min_accept). Prevents a long --ngram-draft-tokens
// limit from diluting a match's score or drafting low-probability tails that drag mixed acceptance
// below target.
[[nodiscard]] inline std::int32_t best_copy_length(std::int32_t copies, double copy_accept,
                                                   double copy_cost,
                                                   double min_accept = 0.0) noexcept {
    std::int32_t best = 0;
    double best_score = 1.0;
    double reach = 1.0, accepted = 0.0;
    for (std::int32_t k = 1; k <= copies; ++k) {
        reach *= copy_accept;
        accepted += reach;
        if (min_accept > 0.0 && accepted < min_accept * static_cast<double>(k)) { break; }
        const double score = (1.0 + accepted) / (1.0 + copy_cost * static_cast<double>(k));
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// The same for a neural chain: `drafts` drafts with the lane's learned per-position acceptances
// accept[0..drafts).
[[nodiscard]] inline double expected_chain_tokens(std::span<const double> accept, std::int32_t drafts) noexcept {
    double reach = 1.0, tokens = 1.0;
    const auto limit = std::min(drafts, static_cast<std::int32_t>(accept.size()));
    for (std::int32_t j = 0; j < limit; ++j) {
        reach *= accept[static_cast<std::size_t>(j)];
        tokens += reach;
    }
    return tokens;
}

// Whether a round verifies an n-gram copy rather than a neural chain: expected tokens per round time,
// the copy's columns costing `copy_cost` and the chain's drafts `chain_cost` plain rounds each (a copy
// needs no draft step). The chain may be shorter than the drafts the lane drafted — after the round's
// cut, only its kept prefix still counts.
[[nodiscard]] inline bool copy_beats_chain(std::int32_t copies, double copy_accept, double copy_cost,
                                           std::span<const double> chain_accept, std::int32_t chain_drafts,
                                           double chain_cost) noexcept {
    const double copy_score =
        expected_copy_tokens(copies, copy_accept) / (1.0 + copy_cost * static_cast<double>(copies));
    const double chain_score =
        expected_chain_tokens(chain_accept, chain_drafts) / (1.0 + chain_cost * static_cast<double>(chain_drafts));
    return copy_score > chain_score;
}

// Expected distinct routed experts across `columns` tokens when each token routes uniformly to
// `top_k` of `experts` (coupon-collector model): E * (1 - (1 - K / E)^columns).
[[nodiscard]] inline double moe_expected_unique_experts(std::int32_t experts, std::int32_t top_k,
                                                        std::int32_t columns) noexcept {
    if (columns <= 0 || experts <= 0 || top_k <= 0) { return 0.0; }
    if (top_k >= experts) { return static_cast<double>(experts); }
    const double e = static_cast<double>(experts);
    const double k = static_cast<double>(top_k);
    return e * (1.0 - std::pow(1.0 - k / e, static_cast<double>(columns)));
}

// Relative round time of a speculative round verifying `drafts` per sequence across `batch`
// sequences compared to a plain round (drafts = 0) of the same `batch`, modeling dense layers as
// `dense_equiv_experts` expert-equivalents plus the expected distinct routed experts plus `drafts`
// serial draft steps normalized from B=1 plain rounds by (dense + U(1)) / (dense + U(batch)).
[[nodiscard]] inline double moe_round_cost(std::int32_t batch, std::int32_t drafts, std::int32_t experts,
                                           std::int32_t top_k, double dense_equiv_experts,
                                           double draft_step_cost = 0.0) noexcept {
    if (drafts <= 0) { return 1.0; }
    const double u_b1         = moe_expected_unique_experts(experts, top_k, 1);
    const double u0           = moe_expected_unique_experts(experts, top_k, std::max(batch, 1));
    const double u1           = moe_expected_unique_experts(experts, top_k, std::max(batch, 1) * (1 + drafts));
    const double denom        = std::max(dense_equiv_experts + u0, 1e-6);
    const double verify_ratio = (dense_equiv_experts + u1) / denom;
    const double step_scale   = (dense_equiv_experts + u_b1) / denom;
    return verify_ratio + draft_step_cost * step_scale * static_cast<double>(drafts);
}

// Online Ridge-regularized EWM linear regression of single-row decode round duration:
//   t = a + b_v * x_v + b_d * x_d
// where x_v = (U(1 + verified_drafts) - U(1)) / U(1) is normalized extra unique routed experts
// verified across all B=1 round kinds (plain, complete MTP, gated MTP, N-gram), and x_d is the
// executed draft step count (0 for plain / pure N-gram, executed steps for MTP).
struct RoundCostModel {
    static constexpr double kDecay       = 0.98;
    static constexpr double kGapRatio    = 3.0;
    static constexpr double kMinRounds   = 16.0;
    static constexpr double kRidgeLambda = 4.0;

    double n     = 0.0;
    double t_sum = 0.0;
    double m[3][3]{};
    double rhs[3]{};

    [[nodiscard]] static double extra_expert_feature(std::int32_t verified_drafts, std::int32_t experts,
                                                     std::int32_t top_k) noexcept {
        if (verified_drafts <= 0) { return 0.0; }
        const double u1 = moe_expected_unique_experts(experts, top_k, 1);
        const double uk = moe_expected_unique_experts(experts, top_k, 1 + verified_drafts);
        return (uk - u1) / std::max(u1, 1e-6);
    }

    [[nodiscard]] bool solve_ridge(std::int32_t experts, std::int32_t top_k, double prior_dense_equiv,
                                   double prior_step_cost, double& a, double& bv, double& bd) const noexcept {
        if (n < 1.0 || t_sum <= 0.0) { return false; }
        const double u1       = std::max(moe_expected_unique_experts(experts, top_k, 1), 1.0);
        const double ratio_v0 = u1 / std::max(prior_dense_equiv + u1, 1.0);
        // Scale-invariant penalty kRidgeLambda * ((bv - ratio_v0 * a)^2 + (bd - prior_step_cost * a)^2)
        // keeps the intercept `a` unbiased while shrinking normalized cost ratios toward priors.
        const std::array<double, 3> v1{-ratio_v0, 1.0, 0.0};
        const std::array<double, 3> v2{-prior_step_cost, 0.0, 1.0};

        double aug[3][4]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                aug[r][c] = m[r][c] +
                            kRidgeLambda * (v1[static_cast<std::size_t>(r)] * v1[static_cast<std::size_t>(c)] +
                                            v2[static_cast<std::size_t>(r)] * v2[static_cast<std::size_t>(c)]);
            }
            aug[r][3] = rhs[r];
        }
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            double best = std::abs(aug[col][col]);
            for (int r = col + 1; r < 3; ++r) {
                if (std::abs(aug[r][col]) > best) {
                    best = std::abs(aug[r][col]);
                    piv  = r;
                }
            }
            if (best < 1e-18) { return false; }
            if (piv != col) {
                for (int c = col; c < 4; ++c) { std::swap(aug[col][c], aug[piv][c]); }
            }
            const double inv = 1.0 / aug[col][col];
            for (int r = col + 1; r < 3; ++r) {
                const double factor = aug[r][col] * inv;
                for (int c = col; c < 4; ++c) { aug[r][c] -= factor * aug[col][c]; }
            }
        }
        double x[3]{};
        for (int r = 2; r >= 0; --r) {
            double s = aug[r][3];
            for (int c = r + 1; c < 3; ++c) { s -= aug[r][c] * x[c]; }
            x[r] = s / aug[r][r];
        }
        a  = x[0];
        bv = x[1];
        bd = x[2];
        return std::isfinite(a) && std::isfinite(bv) && std::isfinite(bd) && a > 0.0;
    }

    bool observe(std::int32_t verified_drafts, std::int32_t executed_draft_steps, double seconds,
                 std::int32_t experts, std::int32_t top_k, double prior_dense_equiv,
                 double prior_step_cost) noexcept {
        if (!(seconds > 0.0) || !std::isfinite(seconds) || verified_drafts < 0 || executed_draft_steps < 0) {
            return false;
        }
        const double xv = extra_expert_feature(verified_drafts, experts, top_k);
        const double xd = static_cast<double>(executed_draft_steps);
        double a = 0.0, bv = 0.0, bd = 0.0;
        if (n >= 4.0) {
            const double u1 = std::max(moe_expected_unique_experts(experts, top_k, 1), 1.0);
            const double predict = solve_ridge(experts, top_k, prior_dense_equiv, prior_step_cost, a, bv, bd)
                                       ? (a + std::max(0.0, bv) * xv + std::max(0.0, bd) * xd)
                                       : (t_sum / n) * moe_round_cost(1, verified_drafts, experts, top_k,
                                                                      prior_dense_equiv, prior_step_cost) /
                                             std::max(moe_round_cost(1, 0, experts, top_k, prior_dense_equiv, 0.0), 1.0);
            if (predict > 0.0 && seconds > kGapRatio * predict) { return false; }
        }
        const double f[3] = {1.0, xv, xd};
        n                 = kDecay * n + 1.0;
        t_sum             = kDecay * t_sum + seconds;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) { m[r][c] = kDecay * m[r][c] + f[r] * f[c]; }
            rhs[r] = kDecay * rhs[r] + f[r] * seconds;
        }
        return true;
    }

    [[nodiscard]] bool fit(std::int32_t experts, std::int32_t top_k, double prior_dense_equiv,
                           double prior_step_cost, double& out_dense_equiv,
                           double& out_step_cost) const noexcept {
        if (n < kMinRounds) { return false; }
        double a = 0.0, bv = 0.0, bd = 0.0;
        if (!solve_ridge(experts, top_k, prior_dense_equiv, prior_step_cost, a, bv, bd)) { return false; }
        const double u1 = std::max(moe_expected_unique_experts(experts, top_k, 1), 1.0);
        out_dense_equiv =
            bv > 0.0 ? std::clamp(u1 * std::max(a / bv - 1.0, 0.25), 35.0, 300.0) : prior_dense_equiv;
        out_step_cost = std::clamp(bd / a, 0.02, 0.12);
        return true;
    }
};

// Conjugate Beta-Geometric posterior mean for per-step copy continuation probability given `prior`
// and a verified copy proposal of length `drafted` with `accepted` tokens taken:
// - Uncensored divergence (`accepted < drafted`): `accepted` continuations and 1 termination
//   with pseudocount strength 8.0 (censoring-invariant: depends on `accepted`, not tail length).
// - Right-censored full hit (`accepted == drafted`): `accepted` continuations and mild post-horizon
//   boundary prior 0.25 with pseudocount strength 18.0 so a single mid-length hit (e.g. 12/12)
//   expands gradually (16 -> 25 -> 31) instead of jumping straight to 31 tokens.
[[nodiscard]] inline double observe_copy_survival(double prior, std::uint64_t drafted,
                                                  std::uint64_t accepted) noexcept {
    if (drafted == 0) { return prior; }
    const double a = std::clamp(prior, 0.05, 0.995);
    const double s = static_cast<double>(std::min(accepted, drafted));
    if (accepted < drafted) {
        constexpr double kUncensoredStrength = 8.0;
        return std::clamp((kUncensoredStrength * a + s) / (kUncensoredStrength + s + 1.0), 0.05, 0.995);
    }
    constexpr double kCensoredStrength = 18.0;
    constexpr double kHorizonHazard    = 0.25;
    return std::clamp((kCensoredStrength * a + s) / (kCensoredStrength + s + kHorizonHazard), 0.05, 0.995);
}

// Prefix length in [0, copies] maximizing expected tokens / moe_round_cost while preserving the
// minimum expected per-draft acceptance rate `min_accept`.
[[nodiscard]] inline std::int32_t best_copy_length_moe(std::int32_t copies, double copy_accept, std::int32_t batch,
                                                       std::int32_t experts, std::int32_t top_k, double dense_equiv,
                                                       double min_accept = 0.0) noexcept {
    std::int32_t best = 0;
    double best_score = 1.0;
    double reach = 1.0, accepted = 0.0;
    for (std::int32_t k = 1; k <= copies; ++k) {
        reach *= copy_accept;
        accepted += reach;
        if (min_accept > 0.0 && accepted < min_accept * static_cast<double>(k)) { break; }
        const double cost  = moe_round_cost(batch, k, experts, top_k, dense_equiv, 0.0);
        const double score = (1.0 + accepted) / cost;
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

[[nodiscard]] inline bool copy_beats_chain_moe(std::int32_t copies, double copy_accept,
                                               std::span<const double> chain_accept, std::int32_t chain_drafts,
                                               std::int32_t batch, std::int32_t experts, std::int32_t top_k,
                                               double dense_equiv, double draft_step_cost) noexcept {
    const double copy_score =
        expected_copy_tokens(copies, copy_accept) / moe_round_cost(batch, copies, experts, top_k, dense_equiv, 0.0);
    const double chain_score =
        expected_chain_tokens(chain_accept, chain_drafts) /
        moe_round_cost(batch, chain_drafts, experts, top_k, dense_equiv, draft_step_cost);
    return copy_score > chain_score;
}

[[nodiscard]] inline constexpr std::int32_t bucket_verify_width(std::int32_t width,
                                                                std::int32_t max_width) noexcept {
    if (width <= 8 || width >= max_width) { return std::min(width, max_width); }
    constexpr std::int32_t kBuckets[] = {10, 12, 16, 20, 24, 28, 32, 40, 48, 64};
    for (const std::int32_t b : kBuckets) {
        if (b >= width) { return std::min(b, max_width); }
    }
    return max_width;
}

// Columns already staged at stride `width` remain valid for row 0 when `bucketed_width != width`,
// but rows b > 0 were written at `b * width + j` instead of `b * bucketed_width + j` and must be
// re-staged from column 0 to prevent cross-row / stale PLE n-gram leaks.
[[nodiscard]] inline constexpr std::int32_t effective_staged_columns(
    std::int32_t staged, std::int32_t row, std::int32_t width, std::int32_t bucketed_width,
    bool tree_row) noexcept {
    const std::int32_t s = (bucketed_width != width && row > 0) ? 0 : staged;
    return tree_row ? std::min(s, 1) : std::min(s, bucketed_width);
}

[[nodiscard]] inline constexpr std::int32_t floor_verify_width(std::int32_t width,
                                                               std::int32_t max_width) noexcept {
    if (width <= 8) { return width; }
    const std::int32_t clamped = std::min(width, max_width);
    if (clamped == max_width) { return max_width; }
    constexpr std::int32_t kBuckets[] = {64, 48, 40, 32, 28, 24, 20, 16, 12, 10, 8};
    for (const std::int32_t b : kBuckets) {
        if (b <= clamped) { return b; }
    }
    return 8;
}

[[nodiscard]] inline std::uint32_t count_bucketed_verify_widths(std::int32_t max_width) noexcept {
    std::uint32_t n = 0;
    for (std::int32_t w = 2; w <= max_width; ++w) {
        if (w == bucket_verify_width(w, max_width)) { ++n; }
    }
    return n;
}

// Eight-bucket confidence classifier combining SAM match length, occurrence multiplicity, recency,
// and neural confirmation / post-neural stitching:
//   0: short (<4, or 4..7 with occurrences < 3)
//   1: 8..11 single stale (or 4..7 with occurrences >= 3)
//   2: 8..11 repeated (>=2 occ) or recent (<=2048 tok) (or 6..7 with occurrences >= 6)
//   3: 12..15 single stale      4: 12..15 repeated or recent
//   5: 16+ single stale         6: 16+ repeated or recent
//   7: neural-confirmed or post-neural stitched SAM suffix
[[nodiscard]] inline int ngram_confidence_bucket(std::uint32_t matched, std::uint32_t occurrences,
                                                 std::uint32_t distance, bool mtp_confirmed = false) noexcept {
    if (mtp_confirmed) { return 7; }
    if (matched < 8U) {
        if (matched >= 4U && occurrences >= 3U) {
            return (matched >= 6U && occurrences >= 6U) ? 2 : 1;
        }
        return 0;
    }
    const bool strong = (occurrences >= 2U) || (distance <= 2048U);
    if (matched < 12U) { return strong ? 2 : 1; }
    if (matched < 16U) { return strong ? 4 : 3; }
    return strong ? 6 : 5;
}

// Optimal stitched SAM suffix length in [0, copies] appended after an already-drafted neural prefix
// of length `prefix_len` with expected round tokens `prefix_expected_tokens` and survival
// probability `prefix_reach` at its tip (draft step cost already sunk).
[[nodiscard]] inline std::int32_t best_stitch_length(std::int32_t prefix_len, double prefix_expected_tokens,
                                                     double prefix_reach, std::int32_t copies, double copy_accept,
                                                     std::int32_t batch, std::int32_t current_batch_drafts,
                                                     std::int32_t experts, std::int32_t top_k, double dense_equiv,
                                                     double min_accept = 0.0) noexcept {
    if (copies <= 0 || prefix_reach <= 0.0) { return 0; }
    std::int32_t best = 0;
    double best_score =
        prefix_expected_tokens / moe_round_cost(batch, current_batch_drafts, experts, top_k, dense_equiv, 0.0);
    double reach = 1.0, accepted = 0.0;
    for (std::int32_t s = 1; s <= copies; ++s) {
        reach *= copy_accept;
        accepted += reach;
        if (min_accept > 0.0 && accepted < min_accept * static_cast<double>(s)) { break; }
        const std::int32_t width_drafts = std::max(current_batch_drafts, prefix_len + s);
        const double total_tokens       = prefix_expected_tokens + prefix_reach * accepted;
        const double score =
            total_tokens / moe_round_cost(batch, width_drafts, experts, top_k, dense_equiv, 0.0);
        if (score > best_score) {
            best_score = score;
            best       = s;
        }
    }
    return best;
}

struct RootForkDecision {
    bool fork                = false;
    std::int32_t side_token  = 0;
};

// Decides independently of the realized draw `main_token` whether step-0 proposal uncertainty
// warrants a depth-1 root-fork branch, then samples an alternative token without replacement from
// q restricted to candidates != main_token using a deterministic hash of (seed, position).
// Gates out `(position % ratio) == (ratio - 2)` where QSA pooled-block completion would see both
// the main token and side token at physical position `position + 1`.
[[nodiscard]] inline RootForkDecision choose_root_fork_side(std::int32_t main_token,
                                                            std::span<const std::int32_t> candidates,
                                                            std::span<const float> q, std::int32_t position,
                                                            std::int32_t ratio, std::uint64_t seed,
                                                            float max_p_threshold = 0.90F) noexcept {
    if (ratio > 1 && (position % ratio) == (ratio - 2)) { return {}; }
    if (candidates.empty() || candidates.size() != q.size()) { return {}; }
    float max_p = 0.0F;
    for (const float p : q) {
        if (std::isfinite(p) && p > max_p) { max_p = p; }
    }
    if (max_p >= max_p_threshold) { return {}; }
    double residual = 0.0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i] != main_token && std::isfinite(q[i]) && q[i] > 0.0F) { residual += q[i]; }
    }
    if (residual <= 1e-6) { return {}; }
    std::uint64_t x = seed ^ (static_cast<std::uint64_t>(position) * 0x9E3779B97F4A7C15ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    const double u       = static_cast<double>(x >> 11) * (1.0 / static_cast<double>(std::uint64_t{1} << 53));
    const double target  = u * residual;
    double accum         = 0.0;
    std::int32_t picked  = -1;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i] == main_token || !std::isfinite(q[i]) || q[i] <= 0.0F) { continue; }
        picked = candidates[i];
        accum += q[i];
        if (accum >= target) { return {.fork = true, .side_token = picked}; }
    }
    return picked >= 0 ? RootForkDecision{.fork = true, .side_token = picked} : RootForkDecision{};
}

inline constexpr std::int32_t kMaxRootForkSides = 3;

struct RootForkSidesDecision {
    std::int32_t count = 0;
    std::array<std::int32_t, kMaxRootForkSides> side_tokens{};
};

// Selects 0..kMaxRootForkSides distinct alternative step-0 tokens without replacement based on
// step-0 top-1 confidence tier (`max_p >= 0.90 -> 0`, `[0.65, 0.90) -> 1`, `[0.40, 0.65) -> 2`,
// `< 0.40 -> 3`), independently of realized `main_token`.
[[nodiscard]] inline RootForkSidesDecision choose_root_fork_sides(
    std::int32_t main_token, std::span<const std::int32_t> candidates, std::span<const float> q,
    std::int32_t position, std::int32_t ratio, std::uint64_t seed,
    std::int32_t max_sides = kMaxRootForkSides) noexcept {
    if (ratio > 1 && (position % ratio) == (ratio - 2)) { return {}; }
    if (candidates.size() < 2 || candidates.size() != q.size() || max_sides <= 0) { return {}; }
    float max_p = 0.0F;
    for (const float p : q) {
        if (std::isfinite(p) && p > max_p) { max_p = p; }
    }
    if (max_p >= 0.90F) { return {}; }
    const std::int32_t tier = max_p >= 0.65F ? 1 : (max_p >= 0.40F ? 2 : 3);
    const std::int32_t want = std::min({tier, max_sides, kMaxRootForkSides});
    RootForkSidesDecision out{};
    for (std::int32_t k = 0; k < want; ++k) {
        const auto already = [&](std::int32_t tok) noexcept {
            if (tok == main_token) { return true; }
            for (std::int32_t j = 0; j < out.count; ++j) {
                if (out.side_tokens[static_cast<std::size_t>(j)] == tok) { return true; }
            }
            return false;
        };
        double residual = 0.0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (!already(candidates[i]) && std::isfinite(q[i]) && q[i] > 0.0F) { residual += q[i]; }
        }
        if (residual <= 1e-6) { break; }
        std::uint64_t x = seed ^ (static_cast<std::uint64_t>(position) * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<std::uint64_t>(k) * 0xBF58476D1CE4E5B9ULL);
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= (x >> 31);
        const double u      = static_cast<double>(x >> 11) * (1.0 / static_cast<double>(std::uint64_t{1} << 53));
        const double target = u * residual;
        double accum        = 0.0;
        std::int32_t picked = -1;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (already(candidates[i]) || !std::isfinite(q[i]) || q[i] <= 0.0F) { continue; }
            picked = candidates[i];
            accum += q[i];
            if (accum >= target) { break; }
        }
        if (picked < 0) { break; }
        out.side_tokens[static_cast<std::size_t>(out.count++)] = picked;
    }
    return out;
}

// Selects 0..kMaxRootForkSides distinct alternative step-0 tokens in descending candidate order
// for a greedy DFlash2 row based on step-0 temperature-1 softmax confidence `p0`
// (`p0 >= 0.85 -> 0`, `[0.65, 0.85) -> 1`, `[0.40, 0.65) -> 2`, `< 0.40 -> 3`), preserving
// the QSA block-boundary guard `(position % ratio) == (ratio - 2)`.
[[nodiscard]] inline RootForkSidesDecision choose_greedy_root_fork_sides(
    std::int32_t main_token, std::span<const std::int32_t> candidates, float p0,
    std::int32_t position, std::int32_t ratio,
    std::int32_t max_sides = kMaxRootForkSides) noexcept {
    if (ratio > 1 && (position % ratio) == (ratio - 2)) { return {}; }
    if (candidates.size() < 2 || max_sides <= 0 || !std::isfinite(p0) || p0 >= 0.85F) { return {}; }
    const std::int32_t tier = p0 >= 0.65F ? 1 : (p0 >= 0.40F ? 2 : 3);
    const std::int32_t want = std::min({tier, max_sides, kMaxRootForkSides});
    RootForkSidesDecision out{};
    for (const std::int32_t tok : candidates) {
        if (tok < 0 || tok == main_token) { continue; }
        bool dup = false;
        for (std::int32_t j = 0; j < out.count; ++j) {
            if (out.side_tokens[static_cast<std::size_t>(j)] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) { continue; }
        out.side_tokens[static_cast<std::size_t>(out.count++)] = tok;
        if (out.count >= want) { break; }
    }
    return out;
}

inline constexpr std::int32_t kMaxLiteTreeSides = ops::kSpeculativeTreeMaxPaths - 1;

struct LiteTreeDecision {
    std::int32_t count = 0;
    std::array<std::int32_t, kMaxLiteTreeSides> side_tokens{};
    std::array<std::int32_t, kMaxLiteTreeSides> side_parents{};
};

// LiteTree-style multi-level greedy tree builder for DFlash2: inspects per-step confidence and
// candidates across levels j = 0 .. n-1 while cumulative reach >= 0.35, attaching 1..3 alternative
// tokens at low-confidence levels (p_j < 0.85) to their parent column j (0 = root, 1..n-1 = main
// chain), within `max_sides` and `kSpeculativeTreeMaxPaths - 1` leaf paths.
[[nodiscard]] inline LiteTreeDecision choose_greedy_lite_tree(
    std::span<const std::int32_t> drafts, std::span<const std::int32_t> candidates,
    std::int32_t cand_stride, std::span<const float> confidence, std::int32_t position,
    std::int32_t ratio, std::int32_t max_sides = kMaxLiteTreeSides) noexcept {
    LiteTreeDecision out{};
    const auto n = static_cast<std::int32_t>(drafts.size());
    const std::int32_t limit = std::min({max_sides, kMaxLiteTreeSides});
    if (n < 1 || limit <= 0 || cand_stride < 2 ||
        static_cast<std::int32_t>(confidence.size()) < n ||
        static_cast<std::int32_t>(candidates.size()) < n * cand_stride) {
        return out;
    }
    double reach = 1.0;
    for (std::int32_t j = 0; j < n && j <= 2 && out.count < limit; ++j) {
        const float pj = confidence[static_cast<std::size_t>(j)];
        if (!std::isfinite(pj)) { break; }
        const bool qsa_safe = ratio <= 1 || (((position + j) % ratio) != (ratio - 2));
        const double min_reach = j == 0 ? 0.0 : 0.55;
        const float max_p      = j == 0 ? 0.85F : 0.70F;
        if (qsa_safe && reach >= min_reach && pj < max_p) {
            const std::int32_t tier =
                j == 0 ? (pj >= 0.65F ? 1 : (pj >= 0.40F ? 2 : 3)) : 1;
            const std::int32_t want = std::min(tier, limit - out.count);
            const std::int32_t main_tok = drafts[static_cast<std::size_t>(j)];
            const std::int32_t base     = j * cand_stride;
            std::int32_t added          = 0;
            for (std::int32_t ci = 0; ci < cand_stride && added < want; ++ci) {
                const std::int32_t tok = candidates[static_cast<std::size_t>(base + ci)];
                if (tok < 0 || tok == main_tok) { continue; }
                bool dup = false;
                for (std::int32_t prev = 0; prev < out.count; ++prev) {
                    if (out.side_parents[static_cast<std::size_t>(prev)] == j &&
                        out.side_tokens[static_cast<std::size_t>(prev)] == tok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) { continue; }
                out.side_tokens[static_cast<std::size_t>(out.count)]  = tok;
                out.side_parents[static_cast<std::size_t>(out.count)] = j;
                ++out.count;
                ++added;
            }
        }
        reach *= std::clamp(static_cast<double>(pj), 0.0, 1.0);
    }
    return out;
}

// Prunes `proposed_sides` (`0..kMaxRootForkSides` from choose_root_fork_sides) to the count `s`
// maximizing expected committed tokens per unit round time `(base_tokens + gain(s)) / cost(s)`
// under the lane's empirical step-0 rejection rate `1 - main_first_accept` and MoE coupon-collector
// verification cost plus `tree_overhead` for switching from linear-chain to tree verification.
[[nodiscard]] inline std::int32_t profitable_root_fork_sides(
    std::int32_t main_token, std::span<const std::int32_t> candidates, std::span<const float> q,
    std::span<const std::int32_t> side_tokens, std::int32_t proposed_sides,
    std::span<const double> chain_accept, std::int32_t main_depth,
    std::int32_t experts, std::int32_t top_k, double dense_equiv,
    double tree_overhead = 0.015) noexcept {
    const std::int32_t limit = std::min<std::int32_t>(
        std::clamp(proposed_sides, 0, kMaxRootForkSides),
        static_cast<std::int32_t>(side_tokens.size()));
    if (limit <= 0 || main_depth < 1 || candidates.size() != q.size()) { return 0; }
    const auto lookup_q = [&](std::int32_t tok) noexcept -> double {
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i] == tok && std::isfinite(q[i]) && q[i] > 0.0F) {
                return static_cast<double>(q[i]);
            }
        }
        return 0.0;
    };
    const double q_main    = std::clamp(lookup_q(main_token), 0.0, 0.999);
    const double rem_mass  = std::max(1.0 - q_main, 1e-6);
    const double avg_p0    = chain_accept.empty() ? 0.75 : std::clamp(chain_accept[0], 0.05, 0.98);
    const double p0        = std::min(avg_p0, std::clamp(q_main + 0.10, 0.15, 0.98));
    const double miss_prob = 1.0 - p0;
    double tail_mult       = 1.0;
    double tail_reach      = 1.0;
    const std::int32_t tail_lim = std::min(main_depth, static_cast<std::int32_t>(chain_accept.size()));
    for (std::int32_t j = 1; j < tail_lim; ++j) {
        tail_reach *= std::clamp(chain_accept[static_cast<std::size_t>(j)], 0.0, 1.0);
        tail_mult += tail_reach;
    }
    const double base_tok  = 1.0 + p0 * tail_mult;
    const double base_cost = moe_round_cost(1, main_depth, experts, top_k, dense_equiv, 0.0);
    std::int32_t best_s    = 0;
    double best_score      = base_tok / std::max(base_cost, 1e-6);
    double side_gain       = 0.0;
    for (std::int32_t s = 1; s <= limit; ++s) {
        const double q_s = lookup_q(side_tokens[static_cast<std::size_t>(s - 1)]);
        side_gain += miss_prob * std::clamp(q_s / rem_mass, 0.0, 1.0);
        const double cost  = moe_round_cost(1, main_depth + s, experts, top_k, dense_equiv, 0.0) + tree_overhead;
        const double score = (base_tok + side_gain) / std::max(cost, 1e-6);
        if (score > best_score) {
            best_score = score;
            best_s     = s;
        }
    }
    return best_s;
}

// LiteTree-style multi-level sampled tree builder for DFlash2 (transport = 0, without-replacement):
// level 0 uses choose_root_fork_sides + profitable_root_fork_sides; levels j = 1..2 with
// reach >= 0.55 and top-1 prob < 0.70 attach 1 without-replacement alternative to parent j.
[[nodiscard]] inline LiteTreeDecision choose_sampled_lite_tree(
    std::span<const std::int32_t> drafts, std::span<const std::int32_t> candidates,
    std::span<const float> q, std::int32_t cand_stride, std::span<const double> chain_accept,
    std::int32_t position, std::int32_t ratio, std::uint64_t seed, std::int32_t experts,
    std::int32_t top_k, double dense_equiv, std::int32_t max_sides = kMaxLiteTreeSides) noexcept {
    LiteTreeDecision out{};
    const auto n             = static_cast<std::int32_t>(drafts.size());
    const std::int32_t limit = std::min({max_sides, kMaxLiteTreeSides});
    if (n < 1 || limit <= 0 || cand_stride < 2 ||
        static_cast<std::int32_t>(candidates.size()) < n * cand_stride ||
        static_cast<std::int32_t>(q.size()) < n * cand_stride) {
        return out;
    }
    const auto dec0 = choose_root_fork_sides(
        drafts[0], candidates.subspan(0, cand_stride), q.subspan(0, cand_stride), position, ratio,
        seed, std::min(limit, kMaxRootForkSides));
    const std::int32_t keep0 = profitable_root_fork_sides(
        drafts[0], candidates.subspan(0, cand_stride), q.subspan(0, cand_stride),
        std::span<const std::int32_t>(dec0.side_tokens.data(), dec0.count), dec0.count,
        chain_accept, n, experts, top_k, dense_equiv);
    for (std::int32_t k = 0; k < keep0; ++k) {
        out.side_tokens[static_cast<std::size_t>(out.count)]  = dec0.side_tokens[static_cast<std::size_t>(k)];
        out.side_parents[static_cast<std::size_t>(out.count)] = 0;
        ++out.count;
    }
    const auto max_prob = [&](std::int32_t j) noexcept {
        float mp = 0.0F;
        const std::size_t base = static_cast<std::size_t>(j) * cand_stride;
        for (std::int32_t ci = 0; ci < cand_stride; ++ci) {
            const float p = q[base + ci];
            if (std::isfinite(p) && p > mp) { mp = p; }
        }
        return mp;
    };
    double reach = std::clamp(static_cast<double>(max_prob(0)), 0.0, 1.0);
    for (std::int32_t j = 1; j < n && j <= 2 && out.count < limit; ++j) {
        const float mp = max_prob(j);
        if (reach >= 0.55 && mp > 0.0F && mp < 0.70F) {
            const std::size_t base = static_cast<std::size_t>(j) * cand_stride;
            const auto decj = choose_root_fork_sides(
                drafts[static_cast<std::size_t>(j)], candidates.subspan(base, cand_stride),
                q.subspan(base, cand_stride), position + j, ratio, seed, 1);
            if (decj.count > 0) {
                out.side_tokens[static_cast<std::size_t>(out.count)]  = decj.side_tokens[0];
                out.side_parents[static_cast<std::size_t>(out.count)] = j;
                ++out.count;
            }
        }
        reach *= std::clamp(static_cast<double>(mp), 0.0, 1.0);
    }
    return out;
}

// Optimal max draft length K in [0, most] for a B=1 device-gated MTP chain: step 1 runs
// unconditionally (`step_cost`), while step k >= 2 executes behind the prefix continuation gate
// (`sqrt(prev_reach) * step_cost`, using sqrt(prev_reach) to guard against drafter overconfidence
// at the cut step) and column k pays its marginal MoE verification expansion weighted by `reach`.
[[nodiscard]] inline std::int32_t gated_chain_draft_length(
    std::span<const double> accept, std::int32_t most, std::int32_t experts, std::int32_t top_k,
    double dense_equiv, double step_cost) noexcept {
    const std::int32_t limit = std::min(most, static_cast<std::int32_t>(accept.size()));
    if (limit <= 0) { return 0; }
    std::int32_t best   = 0;
    double best_score   = 1.0;
    double reach        = 1.0;
    double tokens       = 1.0;
    double cost         = 1.0;
    double prev_v_cost  = 1.0;
    const double s_cost = std::clamp(step_cost, 0.03, 0.10);
    for (std::int32_t k = 1; k <= limit; ++k) {
        const double prev_reach = reach;
        reach *= std::clamp(accept[static_cast<std::size_t>(k - 1)], 0.0, 1.0);
        tokens += reach;
        const double v_cost    = moe_round_cost(1, k, experts, top_k, dense_equiv, 0.0);
        const double dv_cost   = std::max(0.0, v_cost - prev_v_cost);
        prev_v_cost            = v_cost;
        const double gate_prob = k == 1 ? 1.0 : std::sqrt(prev_reach);
        cost += gate_prob * s_cost + reach * dv_cost;
        const double score = tokens / cost;
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// Builds a depth-1 multi-branch root-fork SpeculativeTreeRow (transport = 0, without-replacement):
// path 0 is the main chain `0..main_depth`; columns `main_depth + 1 .. main_depth + side_count`
// fork off root column 0 at depth 1 and paths `1..side_count` are `{0, main_depth + k}`.
inline void build_root_fork_tree_row(ops::SpeculativeTreeRow& row, std::int32_t main_depth,
                                     std::int32_t side_count) noexcept {
    std::memset(&row, 0, sizeof(row));
    std::fill(std::begin(row.parent), std::end(row.parent), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.first_child), std::end(row.first_child), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.next_sibling), std::end(row.next_sibling), static_cast<std::int8_t>(-1));
    const std::int32_t sides = std::clamp<std::int32_t>(side_count, 0, kMaxRootForkSides);
    row.main_depth           = main_depth;
    row.tree                 = sides > 0 ? 1 : 0;
    row.transport            = 0;
    row.sampled              = 0;
    for (std::int32_t c = 1; c <= main_depth; ++c) {
        row.parent[c]          = static_cast<std::int8_t>(c - 1);
        row.depth[c]           = static_cast<std::int8_t>(c);
        row.first_child[c - 1] = static_cast<std::int8_t>(c);
        row.sibling_index[c]   = 0;
        row.path_columns[0][c] = static_cast<std::int8_t>(c);
    }
    row.path_length[0] = static_cast<std::int8_t>(main_depth + 1);
    row.owned_from[0]  = 0;
    row.nodes          = main_depth + 1 + sides;
    row.paths          = 1 + sides;
    std::int32_t prev  = main_depth >= 1 ? 1 : -1;
    for (std::int32_t k = 0; k < sides; ++k) {
        const std::int32_t s = main_depth + 1 + k;
        row.parent[s]        = 0;
        row.depth[s]         = 1;
        if (k == 0 && prev < 0) {
            row.first_child[0] = static_cast<std::int8_t>(s);
        } else if (prev >= 0) {
            row.next_sibling[prev] = static_cast<std::int8_t>(s);
        }
        prev                               = s;
        row.sibling_index[s]               = static_cast<std::int8_t>(1 + k);
        row.path_length[1 + k]             = 2;
        row.owned_from[1 + k]              = 1;
        row.path_columns[1 + k][0]         = 0;
        row.path_columns[1 + k][1]         = static_cast<std::int8_t>(s);
    }
}

inline void build_root_fork_tree_row(ops::SpeculativeTreeRow& row, std::int32_t main_depth, bool has_side) noexcept {
    build_root_fork_tree_row(row, main_depth, has_side ? 1 : 0);
}

// Builds a multi-level LiteTree SpeculativeTreeRow (transport = 0): path 0 is the main chain
// `0..main_depth`; each side column `s = main_depth + 1 + k` attaches to `side_parents[k]`
// (`0 <= parent < main_depth`) at depth `parent + 1`, forming leaf path `1 + k`.
inline void build_lite_tree_row(ops::SpeculativeTreeRow& row, std::int32_t main_depth,
                                std::span<const std::int32_t> side_parents) noexcept {
    std::memset(&row, 0, sizeof(row));
    std::fill(std::begin(row.parent), std::end(row.parent), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.first_child), std::end(row.first_child), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.next_sibling), std::end(row.next_sibling), static_cast<std::int8_t>(-1));
    const std::int32_t sides =
        std::min<std::int32_t>(static_cast<std::int32_t>(side_parents.size()), kMaxLiteTreeSides);
    row.main_depth = main_depth;
    row.tree       = sides > 0 ? 1 : 0;
    row.transport  = 0;
    row.sampled    = 0;
    for (std::int32_t c = 1; c <= main_depth; ++c) {
        row.parent[c]          = static_cast<std::int8_t>(c - 1);
        row.depth[c]           = static_cast<std::int8_t>(c);
        row.first_child[c - 1] = static_cast<std::int8_t>(c);
        row.sibling_index[c]   = 0;
        row.path_columns[0][c] = static_cast<std::int8_t>(c);
    }
    row.path_length[0] = static_cast<std::int8_t>(main_depth + 1);
    row.owned_from[0]  = 0;
    row.nodes          = main_depth + 1 + sides;
    row.paths          = 1 + sides;

    std::array<std::int32_t, ops::kSpeculativeTreeMaxNodes> last_child{};
    std::array<std::int32_t, ops::kSpeculativeTreeMaxNodes> child_count{};
    last_child.fill(-1);
    for (std::int32_t p = 0; p < main_depth; ++p) {
        last_child[p]  = p + 1;
        child_count[p] = 1;
    }
    for (std::int32_t k = 0; k < sides; ++k) {
        const std::int32_t s = main_depth + 1 + k;
        const std::int32_t p = std::clamp<std::int32_t>(side_parents[static_cast<std::size_t>(k)], 0,
                                                      std::max<std::int32_t>(0, main_depth - 1));
        row.parent[s]        = static_cast<std::int8_t>(p);
        row.depth[s]         = static_cast<std::int8_t>(p + 1);
        if (last_child[p] < 0) {
            row.first_child[p] = static_cast<std::int8_t>(s);
        } else {
            row.next_sibling[last_child[p]] = static_cast<std::int8_t>(s);
        }
        last_child[p]                      = s;
        row.sibling_index[s]               = static_cast<std::int8_t>(child_count[p]++);
        row.path_length[1 + k]             = static_cast<std::int8_t>(p + 2);
        row.owned_from[1 + k]              = static_cast<std::int8_t>(p + 1);
        for (std::int32_t c = 0; c <= p; ++c) {
            row.path_columns[1 + k][c] = static_cast<std::int8_t>(c);
        }
        row.path_columns[1 + k][p + 1] = static_cast<std::int8_t>(s);
    }
}

// Calibrates a binned per-step acceptance rate for D-Cut. Greedy chains use the bin table
// directly; sampled chains (T > 0) scale the bin prior by the lane's online observed/expected
// ratio from MtpCumulative and blend with the lane's per-position EMA acceptance so D-Cut
// prunes low-survival sampled tails instead of trusting optimistic static bin priors.
[[nodiscard]] inline double calibrate_dcut_rate(
    float bin_rate, double observed, double expected, double lane_pos_accept, bool sampled) noexcept {
    const double base = std::clamp(static_cast<double>(bin_rate), 0.0, 1.0);
    if (!sampled) { return base; }
    const double ratio  = expected >= 0.5 ? std::clamp(observed / expected, 0.25, 1.25) : 1.0;
    const double scaled = std::clamp(base * ratio, 0.0, 1.0);
    const double ema    = std::clamp(lane_pos_accept, 0.0, 1.0);
    return 0.5 * scaled + 0.5 * ema;
}

// D-Cut cross-request verification budget pruning: given per-row surviving neural extents
// (`row_extents[b]`, 0 for copy or inactive rows), per-step calibrated acceptance rates
// (`row_rates[b][j]`), and round verification cost `cost_fn(w)` at shared width `w`, return
// the shared cap `best_k` in `[0, max_ext]` maximizing batch-wide expected committed tokens
// per unit round time. Ties keep the smaller `w` to save verification compute.
template <class CostFn>
[[nodiscard]] inline std::int32_t choose_dcut_batch_cap(
    std::int32_t batch, std::span<const std::int32_t> row_extents,
    std::span<const std::array<double, 8>> row_rates, CostFn&& cost_fn) noexcept {
    if (batch <= 0 || row_extents.size() < static_cast<std::size_t>(batch) ||
        row_rates.size() < static_cast<std::size_t>(batch)) {
        return 0;
    }
    std::int32_t max_ext = 0;
    for (std::int32_t b = 0; b < batch; ++b) {
        max_ext = std::max(max_ext, std::clamp(row_extents[b], 0, 8));
    }
    if (batch <= 1 || max_ext <= 1) { return max_ext; }
    std::int32_t best = 0;
    double best_score = static_cast<double>(batch) / std::max(static_cast<double>(cost_fn(0)), 1e-6);
    for (std::int32_t w = 1; w <= max_ext; ++w) {
        double expected_tokens = 0.0;
        for (std::int32_t b = 0; b < batch; ++b) {
            expected_tokens += 1.0;
            const std::int32_t lim = std::min(std::clamp(row_extents[b], 0, 8), w);
            double reach           = 1.0;
            for (std::int32_t j = 0; j < lim; ++j) {
                reach *= std::clamp(row_rates[b][static_cast<std::size_t>(j)], 0.0, 1.0);
                expected_tokens += reach;
            }
        }
        const double score = expected_tokens / std::max(static_cast<double>(cost_fn(w)), 1e-6);
        if (score > best_score) {
            best_score = score;
            best       = w;
        }
    }
    return best;
}

// Maximum DFlash2 drafts per row for a round: batch == 1 uses neural_k, batch == 2 uses
// pair_max_drafts, while batch >= 3 caps at multirow_max_drafts (bounded by pair_max_drafts so
// lowering the pair cap never widens larger batches).
[[nodiscard]] inline std::int32_t dflash2_batch_max_drafts(std::int32_t batch,
                                                           std::int32_t pair_max_drafts,
                                                           std::int32_t multirow_max_drafts,
                                                           std::int32_t neural_k) noexcept {
    if (batch <= 0) { return 0; }
    if (batch == 1) { return std::max(0, neural_k); }
    const std::int32_t cap =
        batch == 2 ? pair_max_drafts : std::min(pair_max_drafts, multirow_max_drafts);
    return std::max(0, std::min(cap, neural_k));
}

// Whether startup capture should record a DFlash2 proposal graph for `batch` rows: batch == 1
// whenever the drafter proposes at least one draft, and multi-row batches only within
// `dflash2_rows` when `dflash2_batch_max_drafts` admits at least one neural draft.
[[nodiscard]] inline bool dflash2_should_capture_proposal(std::int32_t batch,
                                                          std::int32_t dflash2_rows,
                                                          std::int32_t pair_max_drafts,
                                                          std::int32_t multirow_max_drafts,
                                                          std::int32_t neural_k) noexcept {
    if (batch <= 0 || neural_k <= 0) { return false; }
    if (batch == 1) { return true; }
    return batch <= dflash2_rows &&
           dflash2_batch_max_drafts(batch, pair_max_drafts, multirow_max_drafts, neural_k) > 0;
}

// Unified DFlash2 verification and n-gram copy cost policy across batch sizes so
// `dflash2_pair_width`, pre-proposal `copy_beats_neural`, and post-proposal
// `best_dflash2_copy_length` all honor the exact same environment overrides and cost model.
struct DFlash2CostPolicy {
    bool verify_fixed_cost   = false; // fixed slope in dflash2_pair_width (ignores ngram override)
    bool pre_copy_fixed_cost = false; // fixed slope in pre-proposal copy vs DFlash2 competition
    bool copy_fixed_cost     = false; // fixed slope in post-proposal copy vs DFlash2 competition
    double pre_dflash_slope  = 0.0;
    double dflash_slope      = 0.0;
    double copy_slope        = 0.0;
    double proposal_cost     = 0.0;
};

[[nodiscard]] inline DFlash2CostPolicy resolve_dflash2_cost_policy(
    std::int32_t batch, bool frozen_cost, bool has_dflash_draft_override,
    bool has_dflash_pair_override, bool has_multirow_override, bool has_ngram_override,
    double default_width_cost, double dflash_draft_cost, double dflash_pair_cost,
    double multirow_cost, double ngram_cost, double single_proposal_cost,
    double pair_proposal_cost) noexcept {
    if (batch <= 1) {
        return {
            .verify_fixed_cost   = true,
            .pre_copy_fixed_cost = frozen_cost || has_dflash_draft_override || has_ngram_override,
            .copy_fixed_cost     = true,
            .pre_dflash_slope    = has_dflash_draft_override ? dflash_draft_cost : default_width_cost,
            .dflash_slope        = dflash_draft_cost,
            .copy_slope          = ngram_cost,
            .proposal_cost       = single_proposal_cost,
        };
    }
    const bool pair            = (batch == 2);
    const bool dflash_override = pair ? has_dflash_pair_override : has_multirow_override;
    const double df_slope      = pair ? dflash_pair_cost : multirow_cost;
    const double cp_slope      = has_ngram_override ? ngram_cost : df_slope;
    const bool copy_fixed      = frozen_cost || dflash_override || has_ngram_override;
    return {
        .verify_fixed_cost   = frozen_cost || dflash_override,
        .pre_copy_fixed_cost = copy_fixed,
        .copy_fixed_cost     = copy_fixed,
        .pre_dflash_slope    = df_slope,
        .dflash_slope        = df_slope,
        .copy_slope          = cp_slope,
        .proposal_cost       = pair_proposal_cost,
    };
}

// Relative verification round cost for a multi-row DFlash2 round of `batch >= 2` rows at shared
// draft width `verify_drafts` (including any n-gram copy floor), plus `proposal_cost`. Uses the
// MoE coupon-collector model unless `fixed_override` is set (frozen cost or explicit env override).
[[nodiscard]] inline double dflash2_round_verify_cost(std::int32_t batch,
                                                      std::int32_t verify_drafts,
                                                      std::int32_t experts, std::int32_t top_k,
                                                      double dense_equiv, double proposal_cost,
                                                      bool fixed_override, double slope) noexcept {
    const double safe_prop  = std::max(0.0, proposal_cost);
    const double safe_slope = std::max(0.0, slope);
    if (verify_drafts <= 0) { return std::max(1.0 + safe_prop, 1e-6); }
    const double tile_cost = std::min(safe_slope, 0.10);
    double verify_cost     = 0.0;
    if (fixed_override) {
        const double extra = verify_drafts <= 3
                                 ? tile_cost * static_cast<double>(verify_drafts)
                                 : tile_cost * 3.0 + safe_slope * static_cast<double>(verify_drafts - 3);
        verify_cost        = 1.0 + extra;
    } else {
        verify_cost = moe_round_cost(batch, verify_drafts, experts, top_k, dense_equiv, 0.0);
    }
    return std::max(verify_cost + safe_prop, 1e-6);
}

// Relative round cost for post-proposal copy vs DFlash2 comparison at shared draft width
// `verify_drafts`, always including the already-sunk `proposal_cost` (positive sunk costs do not
// cancel in ratio comparisons when the candidate widens the round).
[[nodiscard]] inline double dflash2_copy_round_cost(std::int32_t batch,
                                                    std::int32_t verify_drafts,
                                                    std::int32_t experts, std::int32_t top_k,
                                                    double dense_equiv, double proposal_cost,
                                                    bool use_moe_cost,
                                                    double width_cost) noexcept {
    const std::int32_t w    = std::max(0, verify_drafts);
    const double safe_prop  = std::max(0.0, proposal_cost);
    const double safe_slope = std::max(0.0, width_cost);
    const double verify_cost =
        use_moe_cost ? moe_round_cost(batch, w, experts, top_k, dense_equiv, 0.0)
                     : (1.0 + safe_slope * static_cast<double>(w));
    return std::max(verify_cost + safe_prop, 1e-6);
}

// Post-proposal selection of the optimal n-gram copy prefix length in `(dflash_ext, max_copies]`
// for one row against its already-proposed DFlash2 chain, maximizing the full `batch` round's
// expected committed tokens per unit round time.
//   - Current round width is `cur_w = max(other_max_drafts, dflash_ext)` with expected tokens
//     `other_tokens_before + dflash_expected_tokens`.
//   - Candidate prefix `k` sets round width `new_w = max(other_max_drafts, k)` with expected
//     tokens `other_tokens_at(new_w) + expected_copy_tokens(k, copy_accept)` (accounting for any
//     other neural rows' already-proposed drafts restored for free when `new_w > cur_w`).
//   - Returns 0 if no copy prefix strictly beats the current DFlash2 round.
template <class OtherTokensFn>
[[nodiscard]] inline std::int32_t best_dflash2_copy_length(
    std::int32_t batch, std::int32_t max_copies, double copy_accept, std::int32_t dflash_ext,
    double dflash_expected_tokens, std::int32_t other_max_drafts, double other_tokens_before,
    OtherTokensFn&& other_tokens_at, std::int32_t experts, std::int32_t top_k, double dense_equiv,
    double proposal_cost, bool use_moe_cost, double copy_width_cost,
    double dflash_width_cost) noexcept {
    const std::int32_t safe_ext = std::max(0, dflash_ext);
    if (batch <= 0 || max_copies <= safe_ext) { return 0; }
    const std::int32_t other_w = std::max(0, other_max_drafts);
    const std::int32_t cur_w   = std::max(other_w, safe_ext);
    const double cur_cost      = dflash2_copy_round_cost(
        batch, cur_w, experts, top_k, dense_equiv, proposal_cost, use_moe_cost, dflash_width_cost);
    double best_score   = (other_tokens_before + dflash_expected_tokens) / cur_cost;
    std::int32_t best_k = 0;
    double reach        = 1.0;
    double copy_tokens  = 1.0;
    for (std::int32_t k = 1; k <= max_copies; ++k) {
        reach *= copy_accept;
        copy_tokens += reach;
        if (k <= safe_ext) { continue; }
        const std::int32_t new_w = std::max(other_w, k);
        const double new_cost    = dflash2_copy_round_cost(
            batch, new_w, experts, top_k, dense_equiv, proposal_cost, use_moe_cost,
            copy_width_cost);
        const double score =
            (static_cast<double>(other_tokens_at(new_w)) + copy_tokens) / new_cost;
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }
    return best_k;
}

// Selects between an in-request suffix match and a cross-request suffix match: in-request takes
// precedence unless empty or strictly outmatched in matched prefix length (or continuation
// length on ties).
[[nodiscard]] inline qwen3_5::NgramMatch select_ngram_proposal(
    qwen3_5::NgramMatch local, qwen3_5::NgramMatch cross) noexcept {
    if (local.tokens.empty()) { return cross; }
    if (!cross.tokens.empty() &&
        (cross.matched > local.matched ||
         (cross.matched == local.matched && cross.tokens.size() > local.tokens.size()))) {
        return cross;
    }
    return local;
}

inline constexpr std::int32_t kMaxDualChainSideLen = 8;

// Maximum side-branch chain length starting at position (pos + 1) that does not cross a QSA
// pooled-block boundary: qsa_prepare pools carried/completed blocks only on the main chain, so no
// side-branch column may hit (p + 1) % ratio == 0.
[[nodiscard]] inline std::int32_t max_qsa_safe_side_len(std::int32_t pos, std::int32_t ratio,
                                                        std::int32_t max_side) noexcept {
    if (max_side <= 0) { return 0; }
    if (ratio <= 1) { return max_side; }
    const std::int32_t rem = ((pos + 1) % ratio + ratio) % ratio;
    return std::clamp<std::int32_t>((ratio - 1) - rem, 0, max_side);
}

// Builds a two-chain speculative verification tree rooted at column 0:
// - path 0 (main): 0 -> 1 -> ... -> main_len
// - path 1 (side): 0 -> (main_len + 1) -> ... -> (main_len + side_len)
inline void build_dual_chain_tree_row(ops::SpeculativeTreeRow& row, std::int32_t main_len,
                                      std::int32_t side_len) noexcept {
    std::memset(&row, 0, sizeof(row));
    std::fill(std::begin(row.parent), std::end(row.parent), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.first_child), std::end(row.first_child), static_cast<std::int8_t>(-1));
    std::fill(std::begin(row.next_sibling), std::end(row.next_sibling), static_cast<std::int8_t>(-1));
    const std::int32_t main_depth =
        std::clamp<std::int32_t>(main_len, 0, ops::kSpeculativeTreeMaxPathLength - 1);
    const std::int32_t sides = std::clamp<std::int32_t>(
        side_len, 0,
        std::min<std::int32_t>({kMaxDualChainSideLen, main_depth, ops::kSpeculativeTreeMaxPathLength - 1,
                                ops::kSpeculativeTreeMaxNodes - 1 - main_depth}));
    row.main_depth = main_depth;
    row.tree       = sides > 0 ? 1 : 0;
    row.transport  = 0;
    row.sampled    = 0;
    for (std::int32_t c = 1; c <= main_depth; ++c) {
        row.parent[c]          = static_cast<std::int8_t>(c - 1);
        row.depth[c]           = static_cast<std::int8_t>(c);
        row.first_child[c - 1] = static_cast<std::int8_t>(c);
        row.sibling_index[c]   = 0;
        row.path_columns[0][c] = static_cast<std::int8_t>(c);
    }
    row.path_length[0] = static_cast<std::int8_t>(main_depth + 1);
    row.owned_from[0]  = 0;
    row.nodes          = main_depth + 1 + sides;
    row.paths          = sides > 0 ? 2 : 1;
    if (sides > 0) {
        const std::int32_t side_root = main_depth + 1;
        row.parent[side_root]        = 0;
        row.depth[side_root]         = 1;
        if (main_depth >= 1) {
            row.next_sibling[1]          = static_cast<std::int8_t>(side_root);
            row.sibling_index[side_root] = 1;
        } else {
            row.first_child[0]           = static_cast<std::int8_t>(side_root);
            row.sibling_index[side_root] = 0;
        }
        row.path_columns[1][0] = 0;
        row.path_columns[1][1] = static_cast<std::int8_t>(side_root);
        for (std::int32_t k = 1; k < sides; ++k) {
            const std::int32_t col   = side_root + k;
            row.parent[col]          = static_cast<std::int8_t>(col - 1);
            row.depth[col]           = static_cast<std::int8_t>(1 + k);
            row.first_child[col - 1] = static_cast<std::int8_t>(col);
            row.sibling_index[col]   = 0;
            row.path_columns[1][1 + k] = static_cast<std::int8_t>(col);
        }
        row.path_length[1] = static_cast<std::int8_t>(1 + sides);
        row.owned_from[1]  = 1;
    }
}

// R1 MoE unique-expert-union cost gate: admits grafting a structural/SAM side branch only when its
// expected committed tokens improve net expected tokens per unit verification time T(W) under
// GB10's memory-bandwidth-bound MoE decode scaling.
[[nodiscard]] inline bool should_graft_side_branch(std::int32_t main_len, std::int32_t side_len,
                                                   double side_accept_prob,
                                                   double main_first_accept_prob,
                                                   std::int32_t extra_experts_budget) noexcept {
    if (main_len <= 0 || side_len <= 0 || side_accept_prob <= 0.0) { return false; }
    const double p_main = std::clamp(main_first_accept_prob, 0.0, 0.99);
    const double p_side = std::clamp(side_accept_prob, 0.0, 0.99);
    double expected_main = 1.0;
    {
        double reach = p_main;
        for (std::int32_t j = 0; j < main_len; ++j) {
            expected_main += reach;
            reach *= 0.65;
        }
    }
    const double miss_prob = std::clamp(1.0 - p_main, 0.05, 1.0);
    double expected_side   = 0.0;
    {
        double reach = miss_prob;
        for (std::int32_t k = 0; k < side_len; ++k) {
            reach *= p_side;
            expected_side += reach;
        }
    }
    const double cost_main = 1.0 + 0.035 * static_cast<double>(main_len);
    const double cost_tree = cost_main + 0.015 * static_cast<double>(side_len) +
                             0.008 * static_cast<double>(std::max<std::int32_t>(0, extra_experts_budget));
    return (expected_main + expected_side) / cost_tree > expected_main / cost_main;
}

} // namespace infernix::models::qwen4_exp
