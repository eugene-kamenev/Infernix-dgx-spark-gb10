#include "evaluation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int require(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

int check_partition(std::size_t tokens, std::uint32_t context, std::uint32_t stride) {
    const auto windows   = infernix::perplexity::plan_windows(tokens, context, stride);
    int failures         = 0;
    std::size_t frontier = 1;
    for (const auto& window : windows) {
        failures += require(window.input_begin < window.input_end, "window input is nonempty");
        failures +=
            require(window.input_end - window.input_begin <= context, "window respects context");
        failures += require(window.target_begin == frontier, "target ranges are contiguous");
        failures +=
            require(window.target_end <= window.input_end, "targets are inside input window");
        failures += require(window.first_target == window.target_begin - window.input_begin,
                            "local target matches global range");
        frontier = window.target_end;
    }
    failures += require(frontier == tokens, "targets cover every token after the first");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += check_partition(2, 4096, 2048);
    failures += check_partition(4096, 4096, 2048);
    failures += check_partition(4097, 4096, 2048);
    failures += check_partition(12001, 4096, 2048);

    const std::array<infernix::perplexity::WindowPlan, 3> expected{{
        {.input_begin = 0, .input_end = 6, .target_begin = 1, .target_end = 6, .first_target = 1},
        {.input_begin = 2, .input_end = 8, .target_begin = 6, .target_end = 8, .first_target = 4},
        {.input_begin = 4, .input_end = 10, .target_begin = 8, .target_end = 10, .first_target = 4},
    }};
    const auto planned = infernix::perplexity::plan_windows(10, 6, 2);
    failures += require(planned.size() == expected.size(), "window count matches the protocol");
    for (std::size_t index = 0; index < std::min(planned.size(), expected.size()); ++index) {
        const auto& actual = planned[index];
        const auto& wanted = expected[index];
        failures += require(actual.input_begin == wanted.input_begin &&
                                actual.input_end == wanted.input_end &&
                                actual.target_begin == wanted.target_begin &&
                                actual.target_end == wanted.target_end &&
                                actual.first_target == wanted.first_target,
                            "window boundaries match the protocol");
    }

    const std::vector<float> first{-1.0F, -2.0F};
    const std::vector<float> second{-3.0F};
    infernix::perplexity::ScoreAggregate a;
    infernix::perplexity::ScoreAggregate b;
    a.add(first);
    b.add(second);
    a.add(b);
    failures += require(a.scored_tokens == 3, "aggregate counts target tokens");
    failures += require(std::abs(a.total_nll - 6.0) < 1e-12, "aggregate accumulates FP64 NLL");
    failures += require(std::abs(a.mean_nll() - 2.0) < 1e-12, "aggregate computes mean NLL");
    failures += require(std::abs(a.ppl() - std::exp(2.0)) < 1e-12, "aggregate computes perplexity");

    // A log-probability above zero by FP32 rounding is tolerated; an impossible one is refused
    // before the aggregate changes.
    const std::vector<float> rounded{-1.0F, 5.0e-4F};
    infernix::perplexity::ScoreAggregate tolerant;
    tolerant.add(rounded);
    failures += require(tolerant.scored_tokens == 2, "a rounded unit log-probability is accepted");
    const auto before = tolerant;
    bool refused       = false;
    try {
        const std::vector<float> impossible{-1.0F, 0.25F};
        tolerant.add(impossible);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    failures += require(refused, "an impossible target log-probability is refused");
    failures += require(tolerant.scored_tokens == before.scored_tokens &&
                            tolerant.total_nll == before.total_nll,
                        "a refused add leaves the aggregate unchanged");
    failures += require(!infernix::perplexity::is_valid_logprob(std::nanf("")) &&
                            !infernix::perplexity::is_valid_logprob(INFINITY) &&
                            infernix::perplexity::is_valid_logprob(0.0),
                        "log-probability validity covers NaN, infinity and zero");
    infernix::perplexity::ScoreAggregate huge;
    const std::vector<float> overflow{-720.0F};
    huge.add(overflow);
    failures += require(huge.ppl_overflows() && !std::isfinite(huge.ppl()), "perplexity overflow is explicit");

    std::cout << (failures == 0 ? "OK" : "FAIL") << " perplexity_evaluation\n";
    return failures == 0 ? 0 : 1;
}
