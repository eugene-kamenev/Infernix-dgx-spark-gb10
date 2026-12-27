// The prefill call planner of Qwen4Exp's prefix cache (program/prefix/call_plan.h; design §19.3.1,
// test U2), host only. Checks: the cold grid for F = 0 and the shifted grid after a resume; calls
// cover [F, n) in order without overlap or gaps and never exceed the chunk; kept exact taps end a
// call; boundary taps are kept at any cost; an automatic tap is kept when the call it starts is
// CPU-served and it adds at most the split budget (the generation opener's tail) and demoted to
// flexible otherwise (a split before a GPU-staged call, even one that only shifts the grid); the layer
// walk's spans (`walk_span_end`, shared with `prefill_walk.cpp`) and full-expert stream pass pricing
// (`seconds_of`); branch boundary tap admission (`plan_calls_with_branch`), reproducible grid snapping
// (`snap_taps_to_grid`) with post-snap Vision exclusion and threshold enforcement, and CPU-split call
// protection; Δ accounting against an independent enumeration of call widths; determinism; refused
// inputs (uniformly across `grid == 1` and `grid > 1`); Vision span membership. The oracles for random
// plans re-derive the calls, walk spans, and branch admission independently.

#include "models/qwen4_exp/program/prefix/call_plan.h"

#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace pc = infernix::runtime::prefix_cache;
namespace q4 = infernix::models::qwen4_exp::prefix;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

q4::CallCost production_cost(std::uint32_t chunk) {
    q4::CallCost cost;
    cost.model.chunk_seconds       = 1.28;
    cost.model.chunk_tokens        = chunk;
    cost.model.token_seconds       = 1.17e-3;
    cost.model.call_route_fraction = 10.0 / 512.0;
    return cost;
}

pc::PlannedTap exact(std::uint32_t p, bool boundary = false) {
    return {.position = p, .placement = pc::TapPlacement::Exact, .boundary = boundary};
}
pc::PlannedTap flexible(std::uint32_t p) { return {.position = p, .placement = pc::TapPlacement::Flexible}; }

// Oracle: calls of [F, n) cut at `cuts`, by stepping each segment.
std::vector<std::uint32_t> oracle_ends(std::uint32_t F, std::uint32_t n, std::uint32_t c, std::vector<std::uint32_t> cuts) {
    cuts.push_back(n);
    std::vector<std::uint32_t> out;
    std::uint32_t at = F;
    for (const std::uint32_t cut : cuts) {
        while (at < cut) {
            at = std::min(at + c, cut);
            out.push_back(at);
        }
    }
    return out;
}

double oracle_seconds(std::uint32_t F, const std::vector<std::uint32_t>& ends, const q4::CallCost& cost) {
    double total = 0;
    for (std::size_t i = 0; i < ends.size(); ++i) {
        const std::uint32_t w = ends[i] - (i == 0 ? F : ends[i - 1]);
        total += w <= cost.served_columns ? cost.served_call_seconds : cost.model.call_seconds(w);
    }
    return total;
}

bool contains(const std::vector<std::uint32_t>& v, std::uint32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

} // namespace

int main() {
    try {
        const q4::CallCost cost = production_cost(4096);
        // Cold grid and a resume's shifted grid, no taps.
        check(q4::plan_calls(0, 10000, 4096, {}, cost).ends == std::vector<std::uint32_t>{4096, 8192, 10000},
              "F = 0 without taps is today's grid");
        check(q4::plan_calls(300, 10000, 4096, {}, cost).ends == std::vector<std::uint32_t>{4396, 8492, 10000},
              "a resume steps by the chunk from its frontier");
        check(q4::plan_calls(9999, 10000, 4096, {}, cost).ends == std::vector<std::uint32_t>{10000}, "a one-token suffix");

        // The generation opener 5 tokens before the end: one CPU-served call more, kept.
        {
            const pc::PlannedTap taps[] = {exact(9995)};
            const q4::CallPlan plan = q4::plan_calls(0, 10000, 4096, taps, cost);
            check(plan.ends == std::vector<std::uint32_t>{4096, 8192, 9995, 10000} &&
                      plan.taps[0].placement == pc::TapPlacement::Exact,
                  "the opener splits off a 5-token call");
            const double delta = plan.seconds - q4::plan_calls(0, 10000, 4096, {}, cost).seconds;
            check(delta > 0 && delta <= cost.split_budget, "the opener's Δ is within the split budget (" +
                                                                std::to_string(delta) + " s)");
        }
        // An automatic tap before a GPU-staged call is demoted even where it only shifts the grid (same
        // call count); a boundary tap there is kept and the next segment's grid starts at it.
        {
            const pc::PlannedTap taps[] = {exact(2000)};
            const q4::CallPlan plan = q4::plan_calls(0, 10000, 4096, taps, cost);
            check(plan.ends == std::vector<std::uint32_t>{4096, 8192, 10000} &&
                      plan.taps[0].placement == pc::TapPlacement::Flexible,
                  "an automatic split before a GPU-staged call is demoted");
            const pc::PlannedTap boundary[] = {exact(2000, true)};
            check(q4::plan_calls(0, 10000, 4096, boundary, cost).ends == std::vector<std::uint32_t>{2000, 6096, 10000},
                  "a boundary split starts the next segment's grid");
        }
        // A mid-chunk automatic tap of a one-call suffix costs a whole call: demoted to flexible.
        {
            const pc::PlannedTap taps[] = {exact(2000)};
            const q4::CallPlan plan = q4::plan_calls(0, 4096, 4096, taps, cost);
            check(plan.ends == std::vector<std::uint32_t>{4096} && plan.taps[0].placement == pc::TapPlacement::Flexible,
                  "an expensive automatic split is demoted");
        }
        // Explicit and structural taps (boundary) are kept at any cost.
        {
            const pc::PlannedTap taps[] = {exact(2000, true)};
            const q4::CallPlan plan = q4::plan_calls(0, 4096, 4096, taps, cost);
            check(plan.ends == std::vector<std::uint32_t>{2000, 4096} && plan.taps[0].placement == pc::TapPlacement::Exact,
                  "a boundary tap splits regardless of cost");
        }
        // With the layer walk's spans priced (one per run of calls of at least 256 columns, cut at
        // 65,536 tokens): a cut between walk-eligible calls is captured inside the span and costs no
        // span, a cut that leaves a narrower call inside the walk costs one, and the opener's cut
        // before a CPU-served tail costs none.
        {
            q4::CallCost spans = cost;
            spans.span_seconds = 1.67;
            const auto extra   = [&](std::uint32_t n, std::span<const pc::PlannedTap> taps) {
                return q4::plan_calls(0, n, 4096, taps, spans).seconds - q4::plan_calls(0, n, 4096, taps, cost).seconds;
            };
            const pc::PlannedTap shift[] = {exact(2000, true)};
            check(std::fabs(extra(10000, shift) - 1.67) < 1e-9, "a boundary split between walk-eligible calls keeps the span");
            const pc::PlannedTap opener[] = {exact(9995)};
            check(q4::plan_calls(0, 10000, 4096, opener, spans).taps[0].placement == pc::TapPlacement::Exact &&
                      std::fabs(extra(10000, opener) - 1.67) < 1e-9,
                  "a cut before a CPU-served call costs no span");
            const pc::PlannedTap narrow[] = {exact(4196)};
            check(q4::plan_calls(0, 10000, 4096, narrow, spans).taps[0].placement == pc::TapPlacement::Flexible,
                  "a cut that leaves a 100-column call inside the walk is demoted");
            const pc::PlannedTap narrow_boundary[] = {exact(4196, true)};
            check(std::fabs(extra(10000, narrow_boundary) - 2 * 1.67) < 1e-9,
                  "a boundary cut that leaves a 100-column call inside the walk is charged a second span");
            check(std::fabs(extra(140000, {}) - 3 * 1.67) < 1e-9, "a 140,000-token prompt walks three spans");
            q4::CallCost max_span    = spans;
            max_span.walk_max_tokens = UINT32_MAX;
            const q4::CallPlan near_u32 = q4::plan_calls(UINT32_MAX - 1000U, UINT32_MAX, 512U, {}, max_span);
            check(near_u32.ends == std::vector<std::uint32_t>{UINT32_MAX - 488U, UINT32_MAX} &&
                      std::fabs(near_u32.seconds - (oracle_seconds(UINT32_MAX - 1000U, near_u32.ends, cost) + 1.67)) <
                          1e-9,
                  "seconds_of avoids unsigned overflow near UINT32_MAX");
        }
        // Flexible taps never cut.
        {
            const pc::PlannedTap taps[] = {flexible(1000), flexible(9000)};
            check(q4::plan_calls(0, 10000, 4096, taps, cost).ends == std::vector<std::uint32_t>{4096, 8192, 10000},
                  "flexible taps leave the calls unchanged");
        }

        // Random plans against the oracle.
        std::mt19937 rng(20261005);
        int bad = 0;
        for (int trial = 0; trial < 4000 && bad < 5; ++trial) {
            const std::uint32_t c = std::uniform_int_distribution<std::uint32_t>(1, 4)(rng) == 1 ? 7U : 4096U;
            const std::uint32_t n = std::uniform_int_distribution<std::uint32_t>(2, 30000)(rng);
            const std::uint32_t F = std::uniform_int_distribution<std::uint32_t>(0, n - 1)(rng);
            const q4::CallCost cc = production_cost(c);
            std::vector<pc::PlannedTap> taps;
            for (std::uint32_t p = F + 1; p < n; p += std::uniform_int_distribution<std::uint32_t>(1, 6000)(rng)) {
                const int kind = std::uniform_int_distribution<int>(0, 2)(rng);
                taps.push_back(kind == 0 ? flexible(p) : exact(p, kind == 2));
            }
            const q4::CallPlan plan = q4::plan_calls(F, n, c, taps, cc);
            // Admission re-run with the oracle's costs.
            std::vector<std::uint32_t> cuts;
            for (const auto& t : taps) {
                if (t.placement == pc::TapPlacement::Exact && t.boundary) { cuts.push_back(t.position); }
            }
            std::vector<pc::TapPlacement> placements;
            for (const auto& t : taps) {
                if (t.placement != pc::TapPlacement::Exact || t.boundary) {
                    placements.push_back(t.placement);
                    continue;
                }
                std::vector<std::uint32_t> with = cuts;
                with.insert(std::upper_bound(with.begin(), with.end(), t.position), t.position);
                const std::vector<std::uint32_t> with_ends = oracle_ends(F, n, c, with);
                const double delta = oracle_seconds(F, with_ends, cc) - oracle_seconds(F, oracle_ends(F, n, c, cuts), cc);
                // The call the tap starts: the first end past it.
                std::uint32_t next = n;
                for (const std::uint32_t e : with_ends) {
                    if (e > t.position) {
                        next = e;
                        break;
                    }
                }
                if (next - t.position <= cc.served_columns && delta <= cc.split_budget) {
                    cuts = with;
                    placements.push_back(pc::TapPlacement::Exact);
                } else {
                    placements.push_back(pc::TapPlacement::Flexible);
                }
            }
            bool ok = plan.ends == oracle_ends(F, n, c, cuts) && plan.taps.size() == taps.size();
            for (std::size_t i = 0; ok && i < taps.size(); ++i) {
                ok = plan.taps[i].position == taps[i].position && plan.taps[i].placement == placements[i] &&
                     (placements[i] != pc::TapPlacement::Exact || contains(plan.ends, taps[i].position));
            }
            // Coverage: strictly increasing ends from past F to n, each call at most a chunk.
            std::uint32_t at = F;
            for (const std::uint32_t end : plan.ends) {
                ok = ok && end > at && end - at <= c;
                at = end;
            }
            ok = ok && at == n && plan.seconds == q4::plan_calls(F, n, c, taps, cc).seconds &&
                 plan.ends == q4::plan_calls(F, n, c, taps, cc).ends;
            if (!ok) {
                ++bad;
                check(false, "random plan F=" + std::to_string(F) + " n=" + std::to_string(n) + " c=" +
                                 std::to_string(c) + " taps=" + std::to_string(taps.size()));
            }
        }

        // Refused inputs.
        const auto refuses = [&](auto&& call) {
            try {
                call();
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const pc::PlannedTap unsorted[] = {exact(50), exact(40)};
        const pc::PlannedTap duplicate[] = {exact(50), exact(50)};
        const pc::PlannedTap at_frontier[] = {exact(10)};
        const pc::PlannedTap at_end[] = {exact(100)};
        const pc::PlannedTap past_end_grid[] = {exact(1020)};
        check(refuses([&] { (void)q4::plan_calls(0, 100, 64, unsorted, cost); }), "unsorted taps are refused");
        check(refuses([&] { (void)q4::plan_calls(0, 100, 64, duplicate, cost); }), "duplicate taps are refused");
        check(refuses([&] { (void)q4::plan_calls(10, 100, 64, at_frontier, cost); }), "a tap at the frontier is refused");
        check(refuses([&] { (void)q4::plan_calls(0, 100, 64, at_end, cost); }), "a tap at the prompt end is refused");
        check(refuses([&] { (void)q4::plan_calls(100, 100, 64, {}, cost); }), "an empty suffix is refused");
        check(refuses([&] { (void)q4::plan_calls(0, 100, 0, {}, cost); }), "a zero chunk is refused");
        // `plan_calls_with_branch` enforces the same tap/suffix preconditions for both `grid == 1` and `grid > 1`.
        check(refuses([&] { (void)q4::plan_calls_with_branch(0, 1000, 512, {}, {}, {}, 0, 0U, 0, cost); }),
              "plan_calls_with_branch refuses zero grid");
        check(refuses([&] { (void)q4::plan_calls_with_branch(0, 1000, 0, {}, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses zero chunk with grid > 1");
        check(refuses([&] { (void)q4::plan_calls_with_branch(1000, 1000, 512, {}, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses empty suffix with grid > 1");
        check(refuses([&] { (void)q4::plan_calls_with_branch(0, 1000, 512, unsorted, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses unsorted taps with grid > 1");
        check(refuses([&] { (void)q4::plan_calls_with_branch(0, 1000, 512, duplicate, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses duplicate taps with grid > 1");
        check(refuses([&] { (void)q4::plan_calls_with_branch(10, 1000, 512, at_frontier, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses tap <= frontier with grid > 1");
        check(refuses([&] { (void)q4::plan_calls_with_branch(0, 1000, 512, past_end_grid, {}, {}, 0, 512U, 0, cost); }),
              "plan_calls_with_branch refuses tap >= prompt_tokens even when it would snap inside the prompt");

        // Shared `walk_span_end` contract (also called by `ProgramImpl::walk_span_end` in prefill_walk.cpp).
        {
            const std::uint32_t one_and_one[] = {4096U, 4097U};
            const std::uint32_t one_and_two[] = {4096U, 4098U};
            const std::uint32_t capped[]      = {40000U, 70000U};
            const std::uint32_t near_max[]    = {UINT32_MAX - 100U, UINT32_MAX};
            check(q4::walk_span_end(one_and_one, 2U, 4097U, 256U, 2U, 65536U) == 2U,
                  "walk_span_end handles first >= calls.size()");
            check(q4::walk_span_end(one_and_one, 0U, 0U, 256U, 2U, 65536U) == 0U,
                  "walk_span_end does not walk a streamed call + 1-token tail");
            check(q4::walk_span_end(one_and_two, 0U, 0U, 256U, 2U, 65536U) == 2U,
                  "walk_span_end joins a final tail >= walk_join_min_columns");
            check(q4::walk_span_end(one_and_two, 0U, 0U, 256U, 0U, 65536U) == 0U,
                  "walk_span_end disables narrow join when walk_join_min_columns == 0");
            check(q4::walk_span_end(capped, 0U, 0U, 256U, 2U, 65536U) == 0U,
                  "walk_span_end stops at walk_max_tokens");
            check(q4::walk_span_end(near_max, 0U, UINT32_MAX - 500U, 256U, 2U, UINT32_MAX) == 2U,
                  "walk_span_end avoids unsigned overflow near UINT32_MAX");
        }

        // Branch boundary tap admission on the actual planned calls (`plan_calls_with_branch`):
        // at least kMinimumBranchTokens (1,024) past the frontier, strictly before the prompt end,
        // not already present in `existing`, outside Vision exclusions, and omitted whenever inserting
        // it would harm a non-walking CPU-split call (`walk_min_columns <= width <= cpu_split_columns`)
        // of the unbranched plan by turning any overlapping part into a layer-walk span
        // (prefill_walk.cpp `walk_span_end`) or splitting it into more than one non-CPU-served call.
        const auto has_exact_boundary = [](const q4::CallPlan& plan, std::uint32_t pos) {
            return std::any_of(plan.taps.begin(), plan.taps.end(), [&](const pc::PlannedTap& t) {
                return t.position == pos && t.placement == pc::TapPlacement::Exact && t.boundary;
            });
        };
        const auto branch_kept = [&](std::uint32_t frontier, std::uint32_t cached, std::uint32_t n,
                                     std::uint32_t chunk, std::uint32_t split_cols, const q4::CallCost& c,
                                     std::span<const pc::PlannedTap> taps = {},
                                     std::span<const std::uint32_t> existing = {},
                                     std::span<const pc::TapExclusion> exclusions = {},
                                     std::uint32_t grid = 1U) {
            const q4::CallPlan plan =
                q4::plan_calls_with_branch(frontier, n, chunk, taps, existing, exclusions, cached, grid, split_cols, c);
            const std::uint32_t pos = grid > 1U ? cached / grid * grid : cached;
            return has_exact_boundary(plan, pos);
        };
        check(branch_kept(0, 1024, 9000, 4096, 0, cost) && !branch_kept(0, 1023, 9000, 4096, 0, cost) &&
                  !branch_kept(500, 1523, 9000, 4096, 0, cost) && !branch_kept(0, 9000, 9000, 4096, 0, cost) &&
                  !branch_kept(0, 9500, 9000, 4096, 0, cost) && !branch_kept(2000, 1500, 9000, 4096, 0, cost),
              "a branch lies 1,024 tokens past the start and before the prompt's end");
        check(!branch_kept(UINT32_MAX - 10U, 100U, UINT32_MAX, 4096, 0, cost) &&
                  !branch_kept(UINT32_MAX - 100U, UINT32_MAX - 50U, UINT32_MAX, 4096, 0, cost),
              "plan_calls_with_branch guards against unsigned wrap-around near UINT32_MAX");
        check(branch_kept(0, 2304, 3600, 4096, 0, cost),
              "without a CPU split every branch gets its snapshot");
        check(!branch_kept(0, 2304, 3600, 4096, 4096, cost) && !branch_kept(8192, 10496, 11792, 4096, 4096, cost) &&
                  !branch_kept(0, 2304, 4096, 4096, 4096, cost) && !branch_kept(0, 3400, 3600, 4096, 4096, cost) &&
                  !branch_kept(0, 3598, 3600, 4096, 4096, cost),
              "a non-walking CPU-split call stays whole when the branch would turn it into a walk");
        check(branch_kept(0, 3599, 3600, 4096, 4096, cost),
              "...unless what follows the branch is narrower than walk_join_min_columns");
        {
            q4::CallCost no_narrow_join          = cost;
            no_narrow_join.walk_join_min_columns = 0;
            check(branch_kept(0, 3592, 3600, 4096, 4096, no_narrow_join) &&
                      !branch_kept(0, 3591, 3600, 4096, 4096, no_narrow_join) &&
                      !branch_kept(0, 3400, 3600, 4096, 4096, no_narrow_join) &&
                      !branch_kept(0, 3344, 3600, 4096, 4096, no_narrow_join),
                  "with narrow walk join disabled, a CPU-split call allows only a CPU-served tail");
        }
        // `n = 4097` with `chunk = cpu_split_columns = 4096`: uncut `[4096, 4097]` has a 1-token final
        // tail that cannot join a walk, so `[0, 4096)` runs CPU-split and must not be turned into the
        // `[2304, 4097]` walk; `n = 4098` (`[4096, 4098]`) already walks and accepts the branch.
        {
            const q4::CallPlan p4097 = q4::plan_calls_with_branch(0, 4097, 4096, {}, {}, {}, 2304, 1U, 4096, cost);
            check(p4097.ends == std::vector<std::uint32_t>{4096, 4097} && !has_exact_boundary(p4097, 2304),
                  "n=4097 keeps its non-walking CPU-split call [4096, 4097] uncut");
            const pc::PlannedTap flex_tail[] = {flexible(4096)};
            const q4::CallPlan p4097_flex =
                q4::plan_calls_with_branch(0, 4097, 4096, flex_tail, {}, {}, 1024, 1U, 4096, cost);
            check(p4097_flex.ends == std::vector<std::uint32_t>{4096, 4097} && !has_exact_boundary(p4097_flex, 1024),
                  "n=4097 with a flexible tail tap also keeps [4096, 4097] uncut");
            const q4::CallPlan p4098 = q4::plan_calls_with_branch(0, 4098, 4096, {}, {}, {}, 2304, 1U, 4096, cost);
            check(p4098.ends == std::vector<std::uint32_t>{2304, 4098} && has_exact_boundary(p4098, 2304),
                  "n=4098 already walks [4096, 4098] and accepts the branch");
            check(branch_kept(0, 4608, 5900, 4096, 4096, cost),
                  "a multi-call suffix that already walks accepts the branch");
        }
        // Mixed-tap case: an earlier boundary tap at 215 leaves `[215, 1205)` as a single 990-column
        // CPU-split call (no walk) even though `n > chunk = 1024`; inserting 1152 would turn it into a
        // 937+53 walk, so the planner omits 1152.
        {
            const pc::PlannedTap taps[] = {exact(215, true)};
            const q4::CallPlan plan     = q4::plan_calls_with_branch(0, 1205, 1024, taps, {}, {}, 1152, 1U, 4096, cost);
            check(plan.ends == std::vector<std::uint32_t>{215, 1205} && !has_exact_boundary(plan, 1152),
                  "mixed-tap [215, 1205] keeps its CPU-split call instead of walking [215, 1152, 1205]");
        }
        // Inverse mixed-tap cases: later boundary taps prevent a walk, so a CPU-served tail (4 tokens)
        // keeps the branch tap while a GPU-staged tail (104 tokens) or GPU-staged prefix (100 tokens)
        // or a promoted automatic tap splitting into two streamed calls is rejected.
        {
            const pc::PlannedTap served_tail[] = {exact(100, true), exact(1028, true), exact(1029, true)};
            const q4::CallPlan ok_plan =
                q4::plan_calls_with_branch(0, 1030, 4096, served_tail, {}, {}, 1024, 1U, 4096, cost);
            check(ok_plan.ends == std::vector<std::uint32_t>{100, 1024, 1028, 1029, 1030} &&
                      has_exact_boundary(ok_plan, 1024),
                  "later taps leaving only a CPU-served tail allow the 1,024 branch tap inside cpu_split_columns");
            const pc::PlannedTap staged_tail[] = {exact(100, true), exact(1128, true), exact(1129, true)};
            const q4::CallPlan bad_tail =
                q4::plan_calls_with_branch(0, 1130, 4096, staged_tail, {}, {}, 1024, 1U, 4096, cost);
            check(bad_tail.ends == std::vector<std::uint32_t>{100, 1128, 1129, 1130} &&
                      !has_exact_boundary(bad_tail, 1024),
                  "non-final GPU-staged tail (104 tokens) inside a CPU-split call is rejected");
            const pc::PlannedTap prior_taps[] = {exact(1000, true), exact(1200, true)};
            const q4::CallPlan bad_prefix =
                q4::plan_calls_with_branch(0, 4000, 4096, prior_taps, {}, {}, 1300, 1U, 4096, cost);
            check(bad_prefix.ends == std::vector<std::uint32_t>{1000, 1200, 4000} &&
                      !has_exact_boundary(bad_prefix, 1300),
                  "GPU-staged prefix (100 tokens) splitting a CPU-split call is rejected");
            // 1208 is only 8 tokens after the captured boundary tap at 1200 (< kBlockTokens = 64), so
            // the executor would skip capturing 1208; the planner refuses to pay for a wasted split.
            const q4::CallPlan uncaptured_prefix =
                q4::plan_calls_with_branch(0, 4000, 4096, prior_taps, {}, {}, 1208, 1U, 4096, cost);
            check(uncaptured_prefix.ends == std::vector<std::uint32_t>{1000, 1200, 4000} &&
                      !has_exact_boundary(uncaptured_prefix, 1208),
                  "branch tap < kBlockTokens after an earlier captured boundary tap is rejected");
            // A real capturable CPU-served prefix (8 tokens) before a non-walking CPU-split call: past a
            // walk_max_tokens (65,536) rollover where no earlier tap captured at 65,536.
            const q4::CallPlan served_prefix =
                q4::plan_calls_with_branch(0, 68500, 4096, {}, {}, {}, 65544, 1U, 4096, cost);
            check(served_prefix.ends.size() >= 2 &&
                      served_prefix.ends[served_prefix.ends.size() - 3] == 65536 &&
                      served_prefix.ends[served_prefix.ends.size() - 2] == 65544 &&
                      served_prefix.ends.back() == 68500 && has_exact_boundary(served_prefix, 65544),
                  "capturable CPU-served prefix (8 tokens) before a CPU-split call is allowed");
            const pc::PlannedTap auto_before[] = {exact(2040, false)};
            const q4::CallPlan bad_auto =
                q4::plan_calls_with_branch(0, 3600, 4096, auto_before, {}, {}, 2048, 1U, 4096, cost);
            check(bad_auto.ends == std::vector<std::uint32_t>{3600} && !has_exact_boundary(bad_auto, 2048),
                  "an automatic tap promoted before branch_pos cannot split a CPU-split call into two streamed calls");
        }
        // Executor capture-separation guard: never pay for a branch split when an earlier realized tap
        // leaves `branch_pos < deepest + kBlockTokens` (prefix_after_prefill_call / walk_plan_taps).
        {
            const pc::PlannedTap near_exact[] = {exact(1960, true)};
            const q4::CallPlan skip_near =
                q4::plan_calls_with_branch(0, 3600, 4096, near_exact, {}, {}, 1984, 1U, 0, cost);
            check(skip_near.ends == std::vector<std::uint32_t>{1960, 3600} && !has_exact_boundary(skip_near, 1984),
                  "branch tap 24 tokens after an exact tap is omitted even without CPU split");
            const pc::PlannedTap at_block[] = {exact(1920, true)};
            const q4::CallPlan keep_block =
                q4::plan_calls_with_branch(0, 3600, 4096, at_block, {}, {}, 1984, 1U, 0, cost);
            check(keep_block.ends == std::vector<std::uint32_t>{1920, 1984, 3600} &&
                      has_exact_boundary(keep_block, 1984),
                  "branch tap exactly kBlockTokens (64) after an exact tap is kept");
            // Resumed from an off-64 frontier (500): flexible ladder tap at 1808 realizes at call 0 end
            // 4596, leaving branch_pos 4608 only 12 tokens later (< 64) — omit the wasted split unless
            // a Vision exclusion defers the 4596 capture.
            const pc::PlannedTap ladder[] = {flexible(1808)};
            const q4::CallPlan skip_ladder =
                q4::plan_calls_with_branch(500, 10000, 4096, ladder, {}, {}, 4608, 1U, 0, cost);
            check(skip_ladder.ends == std::vector<std::uint32_t>{4596, 8692, 10000} &&
                      !has_exact_boundary(skip_ladder, 4608),
                  "branch tap 12 tokens after a realized flexible tap is omitted");
            const pc::TapExclusion vis_at_4596[] = {{4550, 4600}};
            const q4::CallPlan keep_deferred =
                q4::plan_calls_with_branch(500, 10000, 4096, ladder, {}, vis_at_4596, 4608, 1U, 0, cost);
            check(keep_deferred.ends == std::vector<std::uint32_t>{4596, 4608, 8704, 10000} &&
                      has_exact_boundary(keep_deferred, 4608),
                  "branch tap is kept when a Vision exclusion defers the earlier chunk-end tap capture");
        }
        // Existing snapshots already covering `branch_pos` (at or within < kMinimumTapSeparation before
        // it, matching plan_taps) skip redundant branch splits (both routes).
        {
            const std::uint32_t existing_free[]  = {2048U};
            const pc::PlannedTap flex_at_2048[]  = {flexible(2048)};
            const q4::CallPlan skipped_free =
                q4::plan_calls_with_branch(0, 9000, 4096, flex_at_2048, existing_free, {}, 2048, 1U, 0, cost);
            check(skipped_free.ends == std::vector<std::uint32_t>{4096, 8192, 9000} &&
                      skipped_free.taps.size() == 1 && skipped_free.taps[0].position == 2048 &&
                      skipped_free.taps[0].placement == pc::TapPlacement::Flexible && !skipped_free.taps[0].boundary,
                  "an existing snapshot at branch_pos skips a redundant branch split and preserves existing taps");
            const std::uint32_t existing_near[]   = {2032U};
            const std::uint32_t existing_at_sep[] = {1984U};
            const std::uint32_t existing_after[]  = {2064U};
            check(!branch_kept(0, 2048, 9000, 4096, 0, cost, {}, existing_near),
                  "an existing snapshot 16 tokens before branch_pos (< kMinimumTapSeparation) suppresses the split");
            check(branch_kept(0, 2048, 9000, 4096, 0, cost, {}, existing_at_sep),
                  "an existing snapshot exactly kMinimumTapSeparation (64) before branch_pos allows the split");
            check(branch_kept(0, 2048, 9000, 4096, 0, cost, {}, existing_after),
                  "an existing snapshot after branch_pos does not cover an earlier divergence");
            const std::uint32_t existing_repro[] = {1536U};
            const q4::CallPlan skipped_repro =
                q4::plan_calls_with_branch(0, 3300, 512, {}, existing_repro, {}, 1984, 512U, 4096, cost);
            check(skipped_repro.taps.empty(),
                  "reproducible branch tap is skipped when an existing snapshot already sits at the snapped position");
        }
        // A single call already wider than `cpu_split_columns` (`5000 > 4096` with `chunk = 16384`) runs
        // the blind stream either way (not CPU-split), so splitting into a 1-span walk `[1024, 5000]` is
        // explicitly permitted; a call inside `cpu_split_columns` (`3600 <= 4096`) is still protected.
        {
            const pc::PlannedTap flex[] = {flexible(4999)};
            const q4::CallPlan wide =
                q4::plan_calls_with_branch(0, 5000, 16384, flex, {}, {}, 1024, 1U, 4096, cost);
            check(wide.ends == std::vector<std::uint32_t>{1024, 5000} && has_exact_boundary(wide, 1024),
                  "a blind single call wider than cpu_split_columns permits a 1-span walk branch tap");
            const q4::CallPlan split =
                q4::plan_calls_with_branch(0, 3600, 16384, {}, {}, {}, 2304, 1U, 4096, cost);
            check(split.ends == std::vector<std::uint32_t>{3600} && !has_exact_boundary(split, 2304),
                  "a single call <= cpu_split_columns inside a wider chunk stays whole");
        }
        // Reproducible grid snapping (`snap_taps_to_grid` + `plan_calls_with_branch(..., grid > 1)`):
        // colliding taps at the same grid point merge Exact/boundary/forward flags, taps behind the
        // frontier or landing inside Vision exclusions are dropped, and grid-aligned branch taps add no cut.
        {
            const pc::TapExclusion vis[] = {{500, 564}, {1400, 1600}};
            const pc::PlannedTap raw[]   = {
                {.position = 400, .placement = pc::TapPlacement::Flexible, .boundary = false, .forward = false},
                {.position = 530, .placement = pc::TapPlacement::Exact, .boundary = true, .forward = false},
                {.position = 1100, .placement = pc::TapPlacement::Flexible, .boundary = false, .forward = true},
                {.position = 1200, .placement = pc::TapPlacement::Exact, .boundary = true, .forward = false},
                {.position = 1580, .placement = pc::TapPlacement::Exact, .boundary = true, .forward = false},
            };
            const std::vector<pc::PlannedTap> snapped = q4::snap_taps_to_grid(0, 512, raw, vis);
            check(snapped.size() == 1 && snapped[0].position == 1024 &&
                      snapped[0].placement == pc::TapPlacement::Exact && snapped[0].boundary && snapped[0].forward,
                  "snap_taps_to_grid merges Exact, boundary, and forward flags and drops frontier/exclusion hits");
            // Reproducible branch tap colliding with an earlier Flexible tap on the same 512 grid point.
            const pc::PlannedTap earlier[] = {
                {.position = 1700, .placement = pc::TapPlacement::Flexible, .boundary = false, .forward = true},
            };
            const q4::CallPlan repro =
                q4::plan_calls_with_branch(0, 3300, 512, earlier, {}, {}, 1984, 512U, 4096, cost);
            check(repro.ends == std::vector<std::uint32_t>{512, 1024, 1536, 2048, 2560, 3072, 3300} &&
                      repro.taps.size() == 1 && repro.taps[0].position == 1536 &&
                      repro.taps[0].placement == pc::TapPlacement::Exact && repro.taps[0].boundary &&
                      repro.taps[0].forward,
                  "reproducible branch tap preserves boundary/Exact/forward when colliding with an earlier Flexible tap");
            // Branch tap whose raw position is outside a Vision exclusion but snaps into one is dropped.
            const q4::CallPlan dropped =
                q4::plan_calls_with_branch(0, 3300, 512, {}, {}, vis, 1984, 512U, 4096, cost);
            check(dropped.taps.empty(), "reproducible branch tap landing inside a Vision exclusion is dropped");
            // Branch tap whose raw position is inside a Vision exclusion (e.g., diverging right after an
            // image whose end isn't 64-aligned) but snaps cleanly outside it on the reproducible grid is kept;
            // on the free-cache-resume route (grid == 1) the unsnapped inside-exclusion position is dropped.
            const pc::TapExclusion after_img[] = {{2060, 2120}};
            const q4::CallPlan snapped_out =
                q4::plan_calls_with_branch(0, 3000, 512, {}, {}, after_img, 2112, 512U, 4096, cost);
            check(snapped_out.ends == std::vector<std::uint32_t>{512, 1024, 1536, 2048, 2560, 3000} &&
                      has_exact_boundary(snapped_out, 2048),
                  "reproducible branch tap snapping cleanly out of a Vision exclusion is kept at the grid point");
            const q4::CallPlan unsnapped_in =
                q4::plan_calls_with_branch(0, 3000, 512, {}, {}, after_img, 2112, 1U, 4096, cost);
            check(unsnapped_in.taps.empty(), "unsnapped branch tap inside a Vision exclusion is dropped");
            // Non-power-of-two grid (legal because plan_device aligns chunk to kGdnGrid = 16): the
            // kMinimumBranchTokens (1,024) threshold applies to the snapped position actually placed.
            const q4::CallPlan sub_thresh =
                q4::plan_calls_with_branch(0, 3000, 768, {}, {}, {}, 1024, 768U, 4096, cost);
            check(sub_thresh.taps.empty(),
                  "non-power-of-two grid drops a branch whose snapped position falls below kMinimumBranchTokens");
            const q4::CallPlan above_thresh =
                q4::plan_calls_with_branch(0, 3000, 768, {}, {}, {}, 1600, 768U, 4096, cost);
            check(has_exact_boundary(above_thresh, 1536),
                  "non-power-of-two grid keeps a branch whose snapped position meets kMinimumBranchTokens");
            // Chunk strictly dividing grid (256 divides 512): branch snaps to grid and adds zero cuts.
            const q4::CallPlan div_grid =
                q4::plan_calls_with_branch(0, 3000, 256, {}, {}, {}, 1984, 512U, 4096, cost);
            const q4::CallPlan div_base = q4::plan_calls_with_branch(0, 3000, 256, {}, {}, {}, 0U, 512U, 4096, cost);
            check(div_grid.ends == div_base.ends && has_exact_boundary(div_grid, 1536),
                  "chunk properly dividing grid keeps zero-cut reproducible behavior");
            check(refuses([&] { (void)q4::snap_taps_to_grid(0, 0, {}, {}); }), "zero grid is refused");
            check(refuses([&] { (void)q4::snap_taps_to_grid(0, 512, unsorted, {}); }),
                  "unsorted taps are refused by snap_taps_to_grid");
        }
        // Long prompts exceeding `walk_max_tokens` (65,536): a branch inside an already-walking span is
        // kept even if shifting the chunk grid moves the faraway 65,536 rollover; a branch that directly
        // splits a trailing non-walking CPU-split call past 65,536 is still omitted.
        {
            check(branch_kept(0, 40000, 68500, 4096, 4096, cost) &&
                      branch_kept(0, 39000, 68500, 4096, 4096, cost),
                  ">64K prompt keeps earlier branch inside already-walking span regardless of rollover shift");
            check(branch_kept(0, 40000, 68000, 16384, 4096, cost) &&
                      branch_kept(0, 35000, 68000, 16384, 4096, cost),
                  ">64K chunk=16384 prompt keeps earlier branch inside already-walking span");
            check(!branch_kept(0, 66560, 69632, 4096, 4096, cost),
                  ">64K prompt still protects a trailing non-walking CPU-split call directly split by the branch");
        }
        // Automatic generation opener making the unbranched plan walk (`[3995, 4000]`) allows the branch
        // tap; a rejected branch colliding with an existing Flexible tap preserves that Flexible tap.
        {
            const pc::PlannedTap opener[] = {exact(3995)};
            const q4::CallPlan with_opener =
                q4::plan_calls_with_branch(0, 4000, 4096, opener, {}, {}, 2000, 1U, 4096, cost);
            check(with_opener.ends == std::vector<std::uint32_t>{2000, 3995, 4000} &&
                      has_exact_boundary(with_opener, 2000),
                  "an opener that already triggers a walk permits the branch tap");
            const pc::PlannedTap flex_at_branch[] = {flexible(2304)};
            const q4::CallPlan preserved =
                q4::plan_calls_with_branch(0, 3600, 4096, flex_at_branch, {}, {}, 2304, 1U, 4096, cost);
            check(preserved.ends == std::vector<std::uint32_t>{3600} && preserved.taps.size() == 1 &&
                      preserved.taps[0].position == 2304 &&
                      preserved.taps[0].placement == pc::TapPlacement::Flexible && !preserved.taps[0].boundary,
                  "rejecting a branch preserves an existing Flexible tap at the same position");
        }
        // Randomized oracle for `plan_calls_with_branch`: verifies the exact `walk_span_end` + CPU-split
        // invariant, existing-snapshot skipping, nonzero `span_seconds`, and reproducible zero-cut
        // guarantee across random tap configurations.
        {
            const auto oracle_walked = [](std::uint32_t F, const std::vector<std::uint32_t>& ends,
                                          const q4::CallCost& c) {
                std::vector<bool> w(ends.size(), false);
                for (std::size_t first = 0; first < ends.size();) {
                    std::size_t end   = first;
                    std::uint32_t tot = 0;
                    std::uint32_t at  = first == 0 ? F : ends[first - 1];
                    while (end < ends.size()) {
                        const std::uint32_t cw = ends[end] - at;
                        if (cw < c.walk_min_columns || cw > c.walk_max_tokens - tot) { break; }
                        tot += cw;
                        at = ends[end++];
                    }
                    const bool one_then_last =
                        c.walk_join_min_columns > 0 && end - first == 1U && end + 1 == ends.size() &&
                        ends[end] - at >= c.walk_join_min_columns;
                    if (end - first < 2U && !one_then_last) {
                        ++first;
                        continue;
                    }
                    if (c.walk_join_min_columns > 0 && end + 1 == ends.size() &&
                        ends[end] - at >= c.walk_join_min_columns && ends[end] - at <= c.walk_max_tokens - tot) {
                        ++end;
                    }
                    if (end - first >= 2U) {
                        for (std::size_t i = first; i < end; ++i) { w[i] = true; }
                        first = end;
                    } else {
                        ++first;
                    }
                }
                return w;
            };
            const auto oracle_breaks_split = [&](std::uint32_t F, std::uint32_t target,
                                                 const std::vector<std::uint32_t>& base_ends,
                                                 const std::vector<std::uint32_t>& with_ends,
                                                 std::uint32_t split_cols, const q4::CallCost& c) {
                if (split_cols < c.walk_min_columns) { return false; }
                const std::vector<bool> bw = oracle_walked(F, base_ends, c);
                const std::vector<bool> ww = oracle_walked(F, with_ends, c);
                for (std::size_t i = 0; i < base_ends.size(); ++i) {
                    const std::uint32_t b0 = i == 0 ? F : base_ends[i - 1];
                    const std::uint32_t b1 = base_ends[i];
                    if (!(b0 < target && target < b1)) { continue; }
                    if (bw[i] || b1 - b0 < c.walk_min_columns || b1 - b0 > split_cols) { return false; }
                    std::size_t gpu_calls = 0;
                    for (std::size_t k = 0; k < with_ends.size(); ++k) {
                        const std::uint32_t w0 = k == 0 ? F : with_ends[k - 1];
                        const std::uint32_t w1 = with_ends[k];
                        if (std::max(b0, w0) < std::min(b1, w1)) {
                            if (ww[k]) { return true; }
                            if (w1 - w0 > c.served_columns && ++gpu_calls > 1) { return true; }
                        }
                    }
                    return false;
                }
                return false;
            };
            const auto oracle_captured = [](std::uint32_t F, std::uint32_t target,
                                            const std::vector<std::uint32_t>& ends,
                                            const std::vector<pc::PlannedTap>& plan_taps,
                                            const std::vector<pc::TapExclusion>& ex) {
                std::uint32_t deepest = F;
                std::size_t idx       = 0;
                for (std::size_t i = 0; i + 1 < ends.size(); ++i) {
                    const std::uint32_t B = ends[i];
                    if (B == target) { return B > deepest && B - deepest >= pc::kBlockTokens; }
                    if (B > target) { return false; }
                    if (q4::inside_exclusion(B, ex)) { continue; }
                    bool due = false;
                    while (idx < plan_taps.size() && plan_taps[idx].position <= B) {
                        due = true;
                        ++idx;
                    }
                    if (due && B > deepest && B - deepest >= pc::kBlockTokens) { deepest = B; }
                }
                return false;
            };
            const std::uint32_t chunks[] = {512U, 768U, 1024U, 4096U, 16384U};
            const std::uint32_t splits[] = {0U, 1024U, 4096U};
            int branch_bad               = 0;
            for (int trial = 0; trial < 2000 && branch_bad < 5; ++trial) {
                const std::uint32_t chunk = chunks[std::uniform_int_distribution<int>(0, 4)(rng)];
                const std::uint32_t split = splits[std::uniform_int_distribution<int>(0, 2)(rng)];
                const int grid_mode       = std::uniform_int_distribution<int>(0, 4)(rng);
                const std::uint32_t grid  = grid_mode == 0 ? chunk : (grid_mode == 1 ? chunk * 2U : 1U);
                const bool long_prompt    = std::uniform_int_distribution<int>(0, 3)(rng) == 0;
                const std::uint32_t n     = long_prompt
                                                ? std::uniform_int_distribution<std::uint32_t>(66000, 76000)(rng)
                                                : std::uniform_int_distribution<std::uint32_t>(1200, 18000)(rng);
                std::uint32_t F           = std::uniform_int_distribution<std::uint32_t>(0, n - 1)(rng);
                if (grid > 1U) { F = F / grid * grid; }
                q4::CallCost cc          = production_cost(chunk);
                cc.span_seconds          = std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? 0.0 : 1.67;
                cc.walk_join_min_columns = std::uniform_int_distribution<int>(0, 3)(rng) == 0 ? 0U : 2U;
                std::vector<pc::PlannedTap> taps;
                for (std::uint32_t p = F + 1; p < n;
                     p += std::uniform_int_distribution<std::uint32_t>(1, long_prompt ? 8000 : 3000)(rng)) {
                    const int kind = std::uniform_int_distribution<int>(0, 2)(rng);
                    taps.push_back(kind == 0 ? flexible(p) : exact(p, kind == 2));
                }
                std::vector<pc::TapExclusion> exclusions;
                const int num_ex = std::uniform_int_distribution<int>(0, 3)(rng);
                for (int e = 0; e < num_ex; ++e) {
                    const std::uint32_t a = std::uniform_int_distribution<std::uint32_t>(0, n - 2)(rng);
                    const std::uint32_t len = std::uniform_int_distribution<std::uint32_t>(2, 400)(rng);
                    exclusions.push_back({a, std::min(n, a + len)});
                }
                const std::uint32_t cached =
                    F + std::uniform_int_distribution<std::uint32_t>(0, n - F + 256)(rng);
                const std::uint32_t target = grid > 1U ? cached / grid * grid : cached;
                std::vector<std::uint32_t> existing;
                const int num_existing = std::uniform_int_distribution<int>(0, 3)(rng);
                for (int e = 0; e < num_existing; ++e) {
                    existing.push_back(std::uniform_int_distribution<std::uint32_t>(0, n)(rng));
                }
                const int inject = std::uniform_int_distribution<int>(0, 7)(rng);
                if (inject == 0) {
                    existing.push_back(target);
                } else if (inject == 1 && target >= 16U) {
                    existing.push_back(target - 16U);
                }
                const q4::CallPlan plan =
                    q4::plan_calls_with_branch(F, n, chunk, taps, existing, exclusions, cached, grid, split, cc);
                const q4::CallPlan base =
                    q4::plan_calls_with_branch(F, n, chunk, taps, existing, exclusions, 0U, grid, split, cc);
                bool ok = !oracle_breaks_split(F, target, base.ends, plan.ends, split, cc);
                if (grid > 1U) { ok = ok && plan.ends == base.ends; }
                const bool already_cached = std::any_of(existing.begin(), existing.end(), [&](std::uint32_t other) {
                    return other <= target && target - other < pc::kMinimumTapSeparation;
                });
                const bool eligible = cached < n && target > F && target - F >= q4::kMinimumBranchTokens &&
                                      !already_cached && !q4::inside_exclusion(target, exclusions);
                if (eligible) {
                    const std::vector<pc::PlannedTap> base_snapped =
                        grid > 1U ? q4::snap_taps_to_grid(F, grid, taps, exclusions) : taps;
                    std::vector<pc::PlannedTap> with_snapped = base_snapped;
                    const auto at = std::lower_bound(
                        with_snapped.begin(), with_snapped.end(), target,
                        [](const pc::PlannedTap& t, std::uint32_t p) { return t.position < p; });
                    if (at != with_snapped.end() && at->position == target) {
                        at->placement = pc::TapPlacement::Exact;
                        at->boundary  = true;
                    } else {
                        with_snapped.insert(at, exact(target, true));
                    }
                    if (with_snapped == base_snapped) {
                        ok = ok && plan.ends == base.ends && plan.taps == base.taps;
                    } else {
                        const q4::CallPlan candidate = q4::plan_calls(F, n, chunk, with_snapped, cc);
                        const bool should_keep =
                            oracle_captured(F, target, candidate.ends, candidate.taps, exclusions) &&
                            !oracle_breaks_split(F, target, base.ends, candidate.ends, split, cc);
                        ok = ok && (plan.ends == (should_keep ? candidate.ends : base.ends)) &&
                             (has_exact_boundary(plan, target) == should_keep);
                    }
                } else {
                    ok = ok && plan.ends == base.ends && plan.taps == base.taps;
                }
                if (!ok) {
                    ++branch_bad;
                    check(false, "random branch plan F=" + std::to_string(F) + " n=" + std::to_string(n) +
                                     " chunk=" + std::to_string(chunk) + " cached=" + std::to_string(cached) +
                                     " split=" + std::to_string(split) + " grid=" + std::to_string(grid));
                }
            }
        }

        // Vision spans: only frontiers strictly inside are excluded.
        const pc::TapExclusion spans[] = {{10, 74}, {100, 164}};
        check(!q4::inside_exclusion(10, spans) && q4::inside_exclusion(11, spans) && q4::inside_exclusion(73, spans) &&
                  !q4::inside_exclusion(74, spans) && !q4::inside_exclusion(99, spans) && q4::inside_exclusion(163, spans),
              "a frontier at an item's first or end token is outside it");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::printf(failures == 0 ? "qwen4_exp call plan checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
