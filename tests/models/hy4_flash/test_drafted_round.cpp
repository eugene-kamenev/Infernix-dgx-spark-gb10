// What a verified round says about its drafts, and what the length policy learns from it. Host only.

#include "models/hy4_flash/dfly/costs.h"
#include "models/hy4_flash/dfly/length.h"
#include "models/hy4_flash/dfly/round.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::hy4_flash;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

using Tokens = std::vector<std::int32_t>;

void test_readings() {
    const auto expect = [](const char* what, const Tokens& draws, const Tokens& drafts, dfly::RoundReading want) {
        const auto got = dfly::read_round(draws, drafts);
        check(got.drawn == want.drawn && got.matched == want.matched && got.judged == want.judged,
              std::string(what) + ": " + std::to_string(got.drawn) + " drawn, " + std::to_string(got.matched) + " matched, " + std::to_string(got.judged) + " judged");
    };
    expect("no drafts", {5}, {}, {1, 0, 0});
    expect("every draft right", {5, 6, 7}, {5, 6}, {3, 2, 2});
    expect("the first wrong", {9, 6, 7}, {5, 6}, {1, 0, 1});
    expect("the second wrong", {5, 9, 7}, {5, 6}, {2, 1, 2});
    // Rows after `draws` failed. The last draw equalled its draft, and the next draft met no draw: it is not a wrong one.
    expect("the second row failed", {5}, {5, 6}, {1, 1, 1});
    expect("the last row failed", {5, 6}, {5, 6}, {2, 2, 2});
    expect("a wrong draft before the failed row", {9, 6}, {5, 6}, {1, 0, 1});
    expect("the first row failed", {}, {5, 6}, {0, 0, 0});
}

// A row that fails after right drafts must teach what right drafts teach, not a rejection.
void test_policy_after_failed_rows() {
    const auto costs = dfly::measured_costs(QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_BF16);
    const Tokens drafts{1, 2, 3, 4}, before_failure{1, 2, 3};
    const std::vector<float> confidence(7, 0.8F);
    const auto length_after = [&](const Tokens& draws) {
        dfly::LengthPolicy policy(costs);
        for (int i = 0; i < 40 && policy.drafting(); ++i) {
            (void)policy.length(confidence);
            policy.finished(4, dfly::read_round(draws, drafts));
        }
        return policy.drafting() ? policy.length(confidence) : -1;
    };
    const auto failed = length_after(before_failure), rejected = length_after({1, 2, 9});
    std::printf("policy: %d drafts after 40 rounds whose fourth row failed, %d after 40 whose third draft was wrong\n", failed, rejected);
    check(failed == 7, "right drafts before a failed row taught the policy to draft less");
    check(rejected < failed, "the test could not see a lesson");
}

} // namespace

int main() {
    test_readings();
    test_policy_after_failed_rows();
    std::printf("drafted round: %s, %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
