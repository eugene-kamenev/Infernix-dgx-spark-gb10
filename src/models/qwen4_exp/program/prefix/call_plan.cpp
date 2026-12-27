#include "models/qwen4_exp/program/prefix/call_plan.h"

#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::qwen4_exp::prefix {

namespace pc = runtime::prefix_cache;

double CallCost::call_seconds(std::uint32_t width) const noexcept {
    if (width == 0) { return 0.0; }
    return width <= served_columns ? served_call_seconds : model.call_seconds(width);
}

namespace {

// Call ends of [frontier, n) cut at `cuts` (sorted, inside the range).
std::vector<std::uint32_t> segment_ends(std::uint32_t frontier, std::uint32_t n, std::uint32_t chunk,
                                        std::span<const std::uint32_t> cuts) {
    std::vector<std::uint32_t> ends;
    std::uint32_t begin = frontier;
    const auto segment  = [&](std::uint32_t end) {
        while (begin < end) {
            begin = end - begin > chunk ? begin + chunk : end;
            ends.push_back(begin);
        }
    };
    for (const std::uint32_t cut : cuts) { segment(cut); }
    segment(n);
    return ends;
}

// Every call's fixed cost, plus one full-expert stream pass (`span_seconds`) per standalone
// streamed call or consecutive run of streamed calls (cut at `walk_max_tokens`).
double seconds_of(std::uint32_t frontier, std::span<const std::uint32_t> ends, const CallCost& cost) {
    double total        = 0.0;
    std::uint32_t begin = frontier;
    std::uint32_t run   = 0; // tokens of the current streamed run; 0: none open
    for (const std::uint32_t end : ends) {
        const std::uint32_t width = end - begin;
        total += cost.call_seconds(width);
        if (width < cost.walk_min_columns) {
            run = 0;
        } else {
            if (run == 0 || width > cost.walk_max_tokens || run > cost.walk_max_tokens - width) {
                total += cost.span_seconds;
                run = 0;
            }
            run += width;
        }
        begin = end;
    }
    return total;
}

void validate_suffix_and_taps(std::uint32_t frontier, std::uint32_t prompt_tokens, std::uint32_t chunk,
                              std::span<const pc::PlannedTap> taps) {
    if (chunk == 0 || frontier >= prompt_tokens) {
        throw std::invalid_argument("Qwen4Exp call plan: an empty suffix or a zero chunk");
    }
    for (std::size_t i = 0; i < taps.size(); ++i) {
        const std::uint32_t p = taps[i].position;
        if (p <= frontier || p >= prompt_tokens || (i > 0 && p <= taps[i - 1].position)) {
            throw std::invalid_argument("Qwen4Exp call plan: taps must be sorted inside the suffix");
        }
    }
}

// Marks every call in `ends` (covering [frontier, n)) that `walk_span_end` runs inside a layer walk.
std::vector<bool> walked_calls(std::uint32_t frontier, std::span<const std::uint32_t> ends, const CallCost& cost) {
    const std::size_t m = ends.size();
    std::vector<bool> walked(m, false);
    for (std::size_t first = 0; first < m;) {
        const std::uint32_t from = first == 0 ? frontier : ends[first - 1];
        const std::size_t end    = walk_span_end(ends, first, from, cost.walk_min_columns, cost.walk_join_min_columns,
                                                 cost.walk_max_tokens);
        if (end > first) {
            for (std::size_t i = first; i < end; ++i) { walked[i] = true; }
            first = end;
        } else {
            ++first;
        }
    }
    return walked;
}

// Whether splitting the base call strictly containing `branch_pos` harms that non-walking
// CPU-split call (`!walked && walk_min_columns <= width <= cpu_split_columns`): either turning any
// overlapping part into a layer-walk span, or splitting it into more than one non-CPU-served call
// (`width > served_columns`, e.g., an unstreamed GPU-staged call plus a streamed call, or two
// streamed calls separated by a promoted automatic tap). Gating on the split call itself avoids
// rejecting an earlier branch tap merely because shifting the chunk grid moves a faraway
// `walk_max_tokens` rollover on a prompt that already walks.
bool branch_breaks_cpu_split(std::uint32_t frontier, std::uint32_t branch_pos,
                             std::span<const std::uint32_t> base_ends, std::span<const std::uint32_t> with_ends,
                             std::uint32_t cpu_split_columns, const CallCost& cost) {
    if (cpu_split_columns < cost.walk_min_columns) { return false; }
    std::size_t split_index  = base_ends.size();
    std::uint32_t base_begin = frontier;
    std::uint32_t base_end   = frontier;
    for (std::size_t i = 0; i < base_ends.size(); ++i) {
        if (base_ends[i] > branch_pos) {
            if (base_begin < branch_pos) {
                split_index = i;
                base_end    = base_ends[i];
            }
            break;
        }
        base_begin = base_ends[i];
    }
    if (split_index == base_ends.size()) { return false; }
    const std::uint32_t base_w = base_end - base_begin;
    if (base_w < cost.walk_min_columns || base_w > cpu_split_columns) { return false; }
    const std::vector<bool> base_walked = walked_calls(frontier, base_ends, cost);
    if (base_walked[split_index]) { return false; }
    const std::vector<bool> with_walked = walked_calls(frontier, with_ends, cost);
    std::uint32_t wb                    = frontier;
    std::size_t gpu_calls               = 0;
    for (std::size_t k = 0; k < with_ends.size() && wb < base_end; ++k) {
        if (with_ends[k] > base_begin) {
            if (with_walked[k]) { return true; }
            if (with_ends[k] - wb > cost.served_columns && ++gpu_calls > 1) { return true; }
        }
        wb = with_ends[k];
    }
    return false;
}

// Simulates tap realization along `ends` up to `branch_pos` (matching `prefix_after_prefill_call`
// and `walk_plan_taps`): returns false when an earlier tap captured at a call boundary leaves
// `branch_pos < deepest + kBlockTokens`, so the executor would skip capturing the branch tap after
// paying for its prefill split.
bool branch_captured_in_plan(std::uint32_t frontier, std::uint32_t branch_pos,
                             std::span<const std::uint32_t> ends, std::span<const pc::PlannedTap> taps,
                             std::span<const pc::TapExclusion> exclusions) noexcept {
    std::uint32_t deepest = frontier;
    std::size_t tap_idx   = 0;
    for (std::size_t i = 0; i + 1 < ends.size(); ++i) {
        const std::uint32_t B = ends[i];
        if (B == branch_pos) { return B > deepest && B - deepest >= pc::kBlockTokens; }
        if (B > branch_pos) { return false; }
        if (inside_exclusion(B, exclusions)) { continue; }
        bool due = false;
        while (tap_idx < taps.size() && taps[tap_idx].position <= B) {
            due = true;
            ++tap_idx;
        }
        if (due && B > deepest && B - deepest >= pc::kBlockTokens) { deepest = B; }
    }
    return false;
}

void insert_exact_boundary(std::vector<pc::PlannedTap>& taps, std::uint32_t position) {
    const auto at = std::lower_bound(taps.begin(), taps.end(), position,
                                     [](const pc::PlannedTap& tap, std::uint32_t p) { return tap.position < p; });
    if (at != taps.end() && at->position == position) {
        at->placement = pc::TapPlacement::Exact;
        at->boundary  = true;
    } else {
        taps.insert(at, pc::PlannedTap{.position = position, .placement = pc::TapPlacement::Exact, .boundary = true});
    }
}

} // namespace

std::size_t walk_span_end(std::span<const std::uint32_t> calls, std::size_t first, std::uint32_t from,
                          std::uint32_t walk_min_columns, std::uint32_t walk_join_min_columns,
                          std::uint32_t walk_max_tokens) noexcept {
    const std::size_t m = calls.size();
    std::size_t end     = first;
    std::uint32_t total = 0;
    while (end < m) {
        if (calls[end] <= from) { break; }
        const std::uint32_t width = calls[end] - from;
        if (width < walk_min_columns || width > walk_max_tokens - total) { break; }
        total += width;
        from = calls[end];
        ++end;
    }
    if (end > first && end + 1 == m && walk_join_min_columns > 0 && calls[end] > from) {
        const std::uint32_t last_width = calls[end] - from;
        if (last_width >= walk_join_min_columns && last_width <= walk_max_tokens - total) {
            total += last_width;
            ++end;
        }
    }
    return end - first >= 2 ? end : first;
}

std::vector<pc::PlannedTap> snap_taps_to_grid(std::uint32_t frontier, std::uint32_t grid,
                                              std::span<const pc::PlannedTap> taps,
                                              std::span<const pc::TapExclusion> exclusions) {
    if (grid == 0) { throw std::invalid_argument("Qwen4Exp call plan: a zero resume grid"); }
    std::vector<pc::PlannedTap> snapped;
    snapped.reserve(taps.size());
    for (std::size_t i = 0; i < taps.size(); ++i) {
        if (i > 0 && taps[i].position < taps[i - 1].position) {
            throw std::invalid_argument("Qwen4Exp call plan: taps must be sorted before grid snapping");
        }
        pc::PlannedTap tap = taps[i];
        tap.position       = tap.position / grid * grid;
        if (tap.position <= frontier || inside_exclusion(tap.position, exclusions)) { continue; }
        if (!snapped.empty() && snapped.back().position == tap.position) {
            snapped.back().boundary = snapped.back().boundary || tap.boundary;
            if (tap.placement == pc::TapPlacement::Exact) { snapped.back().placement = pc::TapPlacement::Exact; }
            snapped.back().forward = snapped.back().forward || tap.forward;
        } else {
            snapped.push_back(tap);
        }
    }
    return snapped;
}

CallPlan plan_calls(std::uint32_t frontier, std::uint32_t prompt_tokens, std::uint32_t chunk,
                    std::span<const pc::PlannedTap> taps, const CallCost& cost) {
    validate_suffix_and_taps(frontier, prompt_tokens, chunk, taps);
    CallPlan out;
    out.taps.assign(taps.begin(), taps.end());
    std::vector<std::uint32_t> cuts;
    for (const pc::PlannedTap& tap : out.taps) {
        if (tap.placement == pc::TapPlacement::Exact && tap.boundary) { cuts.push_back(tap.position); }
    }
    double current = seconds_of(frontier, segment_ends(frontier, prompt_tokens, chunk, cuts), cost);
    for (pc::PlannedTap& tap : out.taps) {
        if (tap.placement != pc::TapPlacement::Exact || tap.boundary) { continue; }
        std::vector<std::uint32_t> with = cuts;
        with.insert(std::upper_bound(with.begin(), with.end(), tap.position), tap.position);
        const std::vector<std::uint32_t> ends = segment_ends(frontier, prompt_tokens, chunk, with);
        const double seconds                 = seconds_of(frontier, ends, cost);
        // Only before a CPU-served call (the generation opener's tail): a split before a GPU-staged call
        // adds that call, and its snapshot (an automatic marker's: the conversation's latest turn) is one
        // the turn's endpoint makes redundant, which costs a snapshot slot under pressure. Keeping such
        // splits took the Flash-Next agentic replay from 84.6 % to 82.9 % of prompt tokens served from
        // cache and +14 % average TTFT (2026-10-11, 3 seeds).
        const std::uint32_t next = *std::upper_bound(ends.begin(), ends.end(), tap.position);
        if (next - tap.position <= cost.served_columns && seconds - current <= cost.split_budget) {
            cuts    = std::move(with);
            current = seconds;
        } else {
            tap.placement = pc::TapPlacement::Flexible;
        }
    }
    out.ends    = segment_ends(frontier, prompt_tokens, chunk, cuts);
    out.seconds = current;
    return out;
}

CallPlan plan_calls_with_branch(std::uint32_t frontier, std::uint32_t prompt_tokens, std::uint32_t chunk,
                                std::span<const pc::PlannedTap> taps, std::span<const std::uint32_t> existing,
                                std::span<const pc::TapExclusion> exclusions, std::uint32_t cached_tokens,
                                std::uint32_t grid, std::uint32_t cpu_split_columns, const CallCost& cost) {
    if (grid == 0) { throw std::invalid_argument("Qwen4Exp call plan: a zero resume grid"); }
    validate_suffix_and_taps(frontier, prompt_tokens, chunk, taps);
    std::vector<pc::PlannedTap> base_taps =
        grid > 1 ? snap_taps_to_grid(frontier, grid, taps, exclusions)
                 : std::vector<pc::PlannedTap>(taps.begin(), taps.end());
    CallPlan base_plan = plan_calls(frontier, prompt_tokens, chunk, base_taps, cost);
    const std::uint32_t branch_pos = grid > 1 ? cached_tokens / grid * grid : cached_tokens;
    const bool already_cached      = std::any_of(existing.begin(), existing.end(), [&](std::uint32_t other) {
        return other <= branch_pos && branch_pos - other < pc::kMinimumTapSeparation;
    });
    const bool has_branch = cached_tokens < prompt_tokens && branch_pos > frontier &&
                            branch_pos - frontier >= kMinimumBranchTokens && !already_cached &&
                            !inside_exclusion(branch_pos, exclusions);
    if (!has_branch) { return base_plan; }
    std::vector<pc::PlannedTap> with_taps = base_taps;
    insert_exact_boundary(with_taps, branch_pos);
    if (with_taps == base_taps) { return base_plan; }
    CallPlan with_plan = plan_calls(frontier, prompt_tokens, chunk, with_taps, cost);
    if (!branch_captured_in_plan(frontier, branch_pos, with_plan.ends, with_plan.taps, exclusions) ||
        branch_breaks_cpu_split(frontier, branch_pos, base_plan.ends, with_plan.ends, cpu_split_columns, cost)) {
        return base_plan;
    }
    return with_plan;
}

bool inside_exclusion(std::uint32_t frontier, std::span<const pc::TapExclusion> exclusions) noexcept {
    return std::any_of(exclusions.begin(), exclusions.end(), [&](const pc::TapExclusion& span) {
        return frontier > span.begin && frontier < span.end;
    });
}

} // namespace infernix::models::qwen4_exp::prefix
