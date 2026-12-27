#pragma once

// The prefill call planner of Qwen4Exp's prefix cache (docs/maintainer/qwen3_8-flash-next-design.md
// §19.3.1, "Prefill integration"): the calls that prefill a prompt's suffix [F, n), and which exact
// taps split them. Pure: plans depend only on their arguments (not on concurrency or speculation).

#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::qwen4_exp::prefix {

// What a call costs beyond its tokens (their per-token and attention terms are equal with and
// without a split, so admission compares fixed costs only).
struct CallCost {
    runtime::prefix_cache::CacheCostModel model; // call_seconds(width) for GPU-staged calls
    std::uint32_t served_columns = 8;            // calls this narrow are CPU-served (no staging)
    double served_call_seconds   = 0.035;        // their fixed cost (estimated, 25-40 ms)
    double split_budget          = 0.1;          // the most an automatic exact tap may add
    // The layer walk streams the experts once per span: a run of consecutive calls at least
    // walk_min_columns wide, cut where it would pass walk_max_tokens (prefill_walk.cpp). A cut costs
    // a span only where it leaves a narrower call between two such calls (taps inside a span are
    // captured in place).
    double span_seconds                 = 0.0;
    std::uint32_t walk_min_columns      = 256;
    // Narrowest prompt's last call that joins a preceding streamed call into a walk span (0: no narrow join).
    std::uint32_t walk_join_min_columns = 2;
    std::uint32_t walk_max_tokens       = 65536;

    [[nodiscard]] double call_seconds(std::uint32_t width) const noexcept;
};

struct CallPlan {
    // Exclusive end of every call, ascending; the last is the prompt length.
    std::vector<std::uint32_t> ends;
    // The taps with their realized placement: an admitted exact tap is the end of a call; a demoted
    // one is flexible.
    std::vector<runtime::prefix_cache::PlannedTap> taps;
    // Fixed cost of the calls (CallCost::call_seconds summed) and of the walk's spans.
    double seconds = 0.0;
};

// Calls covering [frontier, prompt_tokens): boundaries {frontier} ∪ kept exact taps ∪ {prompt_tokens},
// each segment running `chunk`-token calls and one remainder call. Boundary exact taps (Explicit,
// Structural) are always kept; every other exact tap (the generation opener, Automatic) is kept, in
// position order, when the call it starts is CPU-served (at most `served_columns`) and it adds at most
// `split_budget` to the plan, and otherwise becomes flexible.
// Without exact taps the calls are frontier, frontier + chunk, ...; for frontier 0 the cold grid.
// `taps` must be sorted, inside (frontier, prompt_tokens), as plan_taps returns them.
[[nodiscard]] CallPlan plan_calls(std::uint32_t frontier, std::uint32_t prompt_tokens, std::uint32_t chunk,
                                  std::span<const runtime::prefix_cache::PlannedTap> taps, const CallCost& cost);

// Minimum shared cached tokens past the resume frontier to justify placing a branch boundary snapshot.
inline constexpr std::uint32_t kMinimumBranchTokens = 1024;

// Exclusive end of the layer-walk span starting at `calls[first]` (whose first call begins at token
// `from`), or `first` when no walk span starts there (fewer than two calls). Shared by
// `ProgramImpl::walk_span_end` (prefill_walk.cpp) and `plan_calls_with_branch` so executor and
// planner cannot drift.
[[nodiscard]] std::size_t walk_span_end(std::span<const std::uint32_t> calls, std::size_t first,
                                        std::uint32_t from, std::uint32_t walk_min_columns,
                                        std::uint32_t walk_join_min_columns,
                                        std::uint32_t walk_max_tokens) noexcept;

// Snaps sorted `taps` down to multiples of `grid` (resume_grid on the reproducible route), drops any
// that land at or behind `frontier` or strictly inside `exclusions`, and merges duplicate positions
// (preserving Exact placement and OR-ing boundary/forward flags).
[[nodiscard]] std::vector<runtime::prefix_cache::PlannedTap>
snap_taps_to_grid(std::uint32_t frontier, std::uint32_t grid,
                  std::span<const runtime::prefix_cache::PlannedTap> taps,
                  std::span<const runtime::prefix_cache::TapExclusion> exclusions);

// Plans the prompt's calls as `plan_calls`, and when `cached_tokens < prompt_tokens` leaves the
// cached path so the placed branch position (`cached_tokens`, or `cached_tokens / grid * grid` when
// `grid > 1`) is at least `kMinimumBranchTokens` past `frontier`, not already covered by an existing
// snapshot in `existing` (`other <= branch_pos && branch_pos - other < kMinimumTapSeparation`,
// matching `plan_taps`), and outside `exclusions`, adds an exact boundary tap there so later prompts
// diverging at the same point resume at the branch.
// `taps` must be strictly increasing inside `(frontier, prompt_tokens)` for every `grid >= 1`.
// When `grid > 1` (the reproducible route's `resume_grid`), snaps all taps via `snap_taps_to_grid`
// before planning; zero-cut behavior on the reproducible route relies on `frontier % grid == 0` and
// `chunk` matching or dividing `grid` (guaranteed by `ProgramImpl::resume_grid()`).
// `cpu_split_columns`: widest non-walking streamed call served by the prefill CPU split (0: no split).
// The branch tap is omitted when:
// - an earlier tap realized at a call boundary leaves `branch_pos < deepest + kBlockTokens`, so the
//   executor (`prefix_after_prefill_call` / `walk_plan_taps`) would skip capturing it after paying
//   for the split; or
// - splitting the unbranched call strictly containing the branch point would harm that non-walking
//   CPU-split call (`walk_min_columns <= width <= cpu_split_columns`) by turning any overlapping part
//   into a layer-walk span (`walk_span_end`) or splitting it into more than one non-CPU-served call
//   (`width > served_columns`). Calls already wider than `cpu_split_columns` or already walking run
//   the blind stream either way, so splitting them is permitted.
[[nodiscard]] CallPlan plan_calls_with_branch(std::uint32_t frontier, std::uint32_t prompt_tokens,
                                              std::uint32_t chunk,
                                              std::span<const runtime::prefix_cache::PlannedTap> taps,
                                              std::span<const std::uint32_t> existing,
                                              std::span<const runtime::prefix_cache::TapExclusion> exclusions,
                                              std::uint32_t cached_tokens, std::uint32_t grid,
                                              std::uint32_t cpu_split_columns, const CallCost& cost);

// Whether a frontier lies strictly inside one of the spans (a Vision item's tokens).
[[nodiscard]] bool inside_exclusion(std::uint32_t frontier,
                                    std::span<const runtime::prefix_cache::TapExclusion> exclusions) noexcept;

} // namespace infernix::models::qwen4_exp::prefix
