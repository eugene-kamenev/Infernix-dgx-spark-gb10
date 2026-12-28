#include "runtime/contract/sampling.h"

#include "models/qwen3_5/frontend/frontend.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool same_preset(const infernix::SamplingPreset& actual, const infernix::SamplingPreset& expected) {
    return actual.temperature == expected.temperature && actual.top_k == expected.top_k &&
           actual.top_p == expected.top_p && actual.min_p == expected.min_p &&
           actual.presence_penalty == expected.presence_penalty &&
           actual.frequency_penalty == expected.frequency_penalty;
}

bool throws_invalid(const auto& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}


} // namespace

int main() {
    using infernix::models::Architecture;
    using infernix::models::qwen3_5::default_sampling;
    int failures     = 0;
    {
        using infernix::runtime::dry_penalties;
        const std::vector<infernix::TokenId> history{1, 2, 9, 1, 2};
        failures += check(dry_penalties(history, 4, 2, 2, 1).empty(), "DRY read before the window");
        const auto exact = dry_penalties(history, 5, 2, 2, 1);
        failures += check(exact.size() == 1 && exact[0].token == 9 && exact[0].penalty == 1,
                          "DRY skipped a match at the window boundary");
        auto distant = history;
        distant.insert(distant.begin() + 3, 1024, 7);
        const auto whole = dry_penalties(distant, -1, 2, 2, 1);
        failures += check(whole.size() == 1 && whole[0].token == 9, "DRY truncated whole output history");
        failures += check(dry_penalties(std::span(history).first(4), -1, 2, 2, 1).empty(),
                          "DRY used a continuation before the draft prefix was committed");
        std::vector<infernix::TokenId> ties;
        for (int i = 1; i <= 80; ++i) { ties.insert(ties.end(), {0, i}); }
        ties.push_back(0);
        failures += check(dry_penalties(ties, -1, 1, 2, 1).size() == 80, "DRY lost tied continuations");
        const std::vector<infernix::TokenId> run(4096, 1);
        const auto saturated = dry_penalties(run, -1, 1, 2, 1);
        failures += check(saturated.size() == 1 && saturated.front().penalty == std::numeric_limits<float>::max(),
                          "DRY overflowed on a long run");

        // Compare every binary history of length eight to a direct backward scan of each window.
        for (unsigned bits = 0; bits < 256; ++bits) {
            std::vector<infernix::TokenId> h;
            for (unsigned i = 0; i < 8; ++i) { h.push_back((bits >> i) & 1U); }
            for (int window = 0; window <= 8; ++window) {
                for (const std::uint8_t breaker : {0, 1}) {
                    const std::uint8_t mask[] = {0, breaker};
                    int best = 1;
                    std::vector<infernix::TokenId> expected;
                    for (int end = 8 - window; end < 8; ++end) {
                        int length = 0;
                        while (end - length > 8 - window && h[end - length - 1] == h[7 - length] &&
                               !mask[h[7 - length]]) { ++length; }
                        if (length > best) { best = length; expected.clear(); }
                        if (length == best && std::find(expected.begin(), expected.end(), h[end]) == expected.end()) {
                            expected.push_back(h[end]);
                        }
                    }
                    const auto actual = dry_penalties(h, window, 1, 2, 1, mask);
                    bool same = actual.size() == expected.size();
                    for (std::size_t i = 0; same && i < actual.size(); ++i) {
                        same = actual[i].token == expected[i] && actual[i].penalty == std::ldexp(1.0F, best - 1);
                    }
                    if (!same) { return check(false, "DRY disagreed with direct suffix scan"); }
                }
            }
        }
        // Also verify reusable DryScratch across many calls including generation wrap-around.
        infernix::runtime::DryScratch scratch;
        scratch.generation = std::numeric_limits<std::uint32_t>::max() - 2U;
        std::vector<infernix::runtime::DryPenalty> reused;
        for (int iter = 0; iter < 6; ++iter) {
            dry_penalties(ties, -1, 1, 2, 1, {}, scratch, reused);
            const auto expected_ties = dry_penalties(ties, -1, 1, 2, 1);
            bool same = reused.size() == expected_ties.size();
            for (std::size_t i = 0; same && i < reused.size(); ++i) {
                same = reused[i].token == expected_ties[i].token &&
                       reused[i].penalty == expected_ties[i].penalty;
            }
            failures += check(same, "DRY scratch overload mismatched across generation wrap");
        }
    }
    const auto dense = default_sampling(Architecture::Qwen3_5);
    const auto moe   = default_sampling(Architecture::Qwen3_5Moe);

    const infernix::SamplingPreset dense_thinking{
        .temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .min_p = 0.0F};
    const infernix::SamplingPreset dense_non_thinking{
        .temperature      = 0.7F,
        .top_k            = 20,
        .top_p            = 0.8F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };
    const infernix::SamplingPreset moe_thinking{
        .temperature      = 1.0F,
        .top_k            = 20,
        .top_p            = 0.95F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };

    // DRY: the last four tokens repeat the first four, so the token after the earlier occurrence (5)
    // is penalized by multiplier * base^(4 - allowed_length).
    const std::vector<infernix::TokenId> history{1, 2, 3, 4, 5, 1, 2, 3, 4};
    const auto dry = infernix::runtime::dry_penalties(history, -1, 2, 1.75F, 0.8F);
    failures += check(dry.size() == 1 && dry.front().token == 5 &&
                          std::fabs(dry.front().penalty - 0.8F * 1.75F * 1.75F) < 1e-4F,
                      "DRY did not penalize the repeated suffix's continuation");
    const std::vector<infernix::TokenId> unique{1, 2, 3, 4, 5, 6, 7, 8};
    failures += check(infernix::runtime::dry_penalties(unique, -1, 2, 1.75F, 0.8F).empty(),
                      "DRY penalized a non-repeated history");
    // A sequence breaker inside the repeated suffix caps the match below the allowed length.
    std::vector<std::uint8_t> breakers(8, 0);
    breakers[3] = 1;
    failures += check(infernix::runtime::dry_penalties(history, -1, 2, 1.75F, 0.8F, breakers).empty(),
                      "a sequence breaker did not cap the DRY match");
    // A constrained output (or temperature 0) drops the preset's DRY; a caller's override still applies.
    infernix::ModelSamplingDefaults dry_defaults;
    dry_defaults.thinking = infernix::SamplingPreset{
        .temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F,
        .dry_multiplier = 0.5F, .dry_base = 1.75F, .dry_allowed_length = 8, .dry_penalty_last_n = 2048};
    dry_defaults.non_thinking = dry_defaults.thinking;
    dry_defaults.full_vocabulary = true;
    failures += check(infernix::runtime::resolve_sampling(dry_defaults, infernix::SamplingMode::Thinking, {}, true)
                              .dry_multiplier == 0.0F,
                      "a constrained output kept the preset's DRY");
    infernix::SamplingOverrides greedy_override;
    greedy_override.temperature = 0.0F;
    failures += check(infernix::runtime::resolve_sampling(dry_defaults, infernix::SamplingMode::Thinking,
                                                          greedy_override, false)
                              .dry_multiplier == 0.0F,
                      "temperature 0 kept the preset's DRY");
    const auto dry_preset = infernix::runtime::resolve_sampling(
        dry_defaults, infernix::SamplingMode::Thinking, {}, false);
    failures += check(dry_preset.dry_multiplier == 0.5F && dry_preset.dry_allowed_length == 8 &&
                          dry_preset.dry_penalty_last_n == 2048,
                      "unconstrained sampled request dropped the preset's DRY");
    infernix::SamplingOverrides dry_off;
    dry_off.dry_multiplier = 0.0F;
    failures += check(infernix::runtime::resolve_sampling(dry_defaults, infernix::SamplingMode::Thinking,
                                                          dry_off, false)
                              .dry_multiplier == 0.0F,
                      "explicit dry_multiplier=0 did not disable preset DRY");
    infernix::SamplingOverrides dry_override;
    dry_override.dry_multiplier     = 0.8F;
    dry_override.dry_allowed_length = 3;
    const auto dry_resolved = infernix::runtime::resolve_sampling(
        dry_defaults, infernix::SamplingMode::Thinking, dry_override, false);
    failures += check(dry_resolved.dry_multiplier == 0.8F && dry_resolved.dry_allowed_length == 3,
                      "the DRY override did not reach the resolved parameters");

    failures +=
        check(same_preset(dense.thinking, dense_thinking), "Dense thinking defaults mismatch");
    failures += check(same_preset(dense.non_thinking, dense_non_thinking),
                      "Dense non-thinking defaults mismatch");
    failures += check(same_preset(moe.thinking, moe_thinking) &&
                          same_preset(moe.non_thinking, dense_non_thinking),
                      "MoE mode defaults mismatch");

    const infernix::ResolvedSamplingParameters thinking = infernix::runtime::resolve_sampling(
        dense, infernix::SamplingMode::Thinking, infernix::SamplingOverrides{}, false);
    const infernix::ResolvedSamplingParameters non_thinking = infernix::runtime::resolve_sampling(
        dense, infernix::SamplingMode::NonThinking, infernix::SamplingOverrides{}, false);
    failures += check(thinking.temperature == 1.0F && thinking.top_p == 0.95F &&
                          thinking.presence_penalty == 0.0F && thinking.seed == 0,
                      "omitted overrides did not select Dense thinking defaults");
    failures += check(non_thinking.temperature == 0.7F && non_thinking.top_p == 0.8F &&
                          non_thinking.presence_penalty == 1.5F,
                      "omitted overrides did not select Dense non-thinking defaults");

    // A content constraint drops the preset penalties (they would steer sampling to legal tokens
    // that alter the content); every other preset field and an explicit penalty still apply.
    const infernix::ResolvedSamplingParameters constrained = infernix::runtime::resolve_sampling(
        moe, infernix::SamplingMode::Thinking, infernix::SamplingOverrides{}, true);
    failures += check(constrained.temperature == 1.0F && constrained.top_p == 0.95F &&
                          constrained.presence_penalty == 0.0F && constrained.frequency_penalty == 0.0F,
                      "a content constraint kept the preset penalties");
    infernix::SamplingOverrides penalized;
    penalized.presence_penalty = 1.25F;
    failures += check(infernix::runtime::resolve_sampling(dense, infernix::SamplingMode::NonThinking, penalized,
                                                          true)
                              .presence_penalty == 1.25F,
                      "a content constraint dropped an explicit presence penalty");

    // Greedy decoding (effective temperature <= 0) also clears preset penalties so defaults such
    // as NonThinking's presence_penalty = 1.5 do not distort argmax selection, while explicit
    // caller penalties still apply and positive temperatures continue to inherit preset defaults.
    {
        infernix::ModelSamplingDefaults penalized_presets = moe;
        penalized_presets.non_thinking.frequency_penalty = 0.5F;

        infernix::SamplingOverrides greedy_override;
        greedy_override.temperature = 0.0F;
        const infernix::ResolvedSamplingParameters greedy = infernix::runtime::resolve_sampling(
            penalized_presets, infernix::SamplingMode::NonThinking, greedy_override, false);
        failures += check(greedy.temperature == 0.0F && greedy.top_k == 20 && greedy.top_p == 0.8F &&
                              greedy.presence_penalty == 0.0F && greedy.frequency_penalty == 0.0F,
                          "greedy override kept preset penalties");

        infernix::ModelSamplingDefaults zero_temp_preset = penalized_presets;
        zero_temp_preset.non_thinking.temperature        = 0.0F;
        const infernix::ResolvedSamplingParameters zero_preset = infernix::runtime::resolve_sampling(
            zero_temp_preset, infernix::SamplingMode::NonThinking, infernix::SamplingOverrides{}, false);
        failures += check(zero_preset.temperature == 0.0F && zero_preset.presence_penalty == 0.0F &&
                              zero_preset.frequency_penalty == 0.0F,
                          "greedy preset temperature kept preset penalties");

        infernix::SamplingOverrides greedy_penalized;
        greedy_penalized.temperature       = 0.0F;
        greedy_penalized.presence_penalty  = 1.25F;
        greedy_penalized.frequency_penalty = 0.25F;
        const infernix::ResolvedSamplingParameters explicit_greedy = infernix::runtime::resolve_sampling(
            penalized_presets, infernix::SamplingMode::NonThinking, greedy_penalized, false);
        failures += check(explicit_greedy.temperature == 0.0F &&
                              explicit_greedy.presence_penalty == 1.25F &&
                              explicit_greedy.frequency_penalty == 0.25F,
                          "greedy override dropped explicit caller penalties");

        infernix::SamplingOverrides positive_temp;
        positive_temp.temperature = 0.7F;
        const infernix::ResolvedSamplingParameters positive = infernix::runtime::resolve_sampling(
            penalized_presets, infernix::SamplingMode::NonThinking, positive_temp, false);
        failures += check(positive.temperature == 0.7F && positive.presence_penalty == 1.5F &&
                              positive.frequency_penalty == 0.5F,
                          "positive temperature failed to inherit preset penalties");
    }

    infernix::SamplingOverrides overrides;
    overrides.temperature       = 0.0F;
    overrides.top_k             = 0;
    overrides.top_p             = 0.0F;
    overrides.min_p             = 0.0F;
    overrides.presence_penalty  = 0.0F;
    overrides.frequency_penalty = -1.0F;
    overrides.seed              = 123;
    const infernix::ResolvedSamplingParameters overridden =
        infernix::runtime::resolve_sampling(dense, infernix::SamplingMode::NonThinking, overrides, false);
    failures += check(overridden.temperature == 0.0F && overridden.top_k == 20 &&
                          overridden.top_p == 0.0F && overridden.presence_penalty == 0.0F &&
                          overridden.frequency_penalty == -1.0F && overridden.seed == 123,
                      "explicit zero sampling overrides were not normalized to the target cap");

    overrides.top_k = 21;
    failures += check(throws_invalid([&] {
                          (void)infernix::runtime::resolve_sampling(
                              dense, infernix::SamplingMode::Thinking, overrides, false);
                      }),
                      "top_k beyond the executable candidate domain was accepted");
    overrides.top_k = 0;

    overrides.temperature = std::numeric_limits<float>::quiet_NaN();
    failures += check(throws_invalid([&] {
                          (void)infernix::runtime::resolve_sampling(
                              dense, infernix::SamplingMode::Thinking, overrides, false);
                      }),
                      "non-finite sampling override was accepted");

    // An artifact's sampling.json (the converter's --resource sampling.json=PATH, e.g. Ornith-1.5-122B's
    // card set for both modes) replaces the architecture's presets; a malformed one is refused.
    {
        using infernix::models::qwen3_5::sampling_presets;
        const char* card = R"({"source": "card",
            "thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                         "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
            "non_thinking": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                             "presence_penalty": 0.0, "frequency_penalty": 0.0}})";
        const auto presets = sampling_presets(card);
        failures += check(same_preset(presets.thinking, moe_thinking), "sampling.json thinking preset mismatch");
        failures += check(same_preset(presets.non_thinking, {.temperature = 0.6F, .top_k = 20, .top_p = 0.95F}),
                          "sampling.json non-thinking preset mismatch");
        const auto resolved = infernix::runtime::resolve_sampling(presets, infernix::SamplingMode::NonThinking,
                                                                  infernix::SamplingOverrides{}, false);
        failures += check(resolved.temperature == 0.6F && resolved.presence_penalty == 0.0F,
                          "sampling.json presets did not resolve as request defaults");
        const char* missing    = R"({"thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* wide_k     = R"({"thinking": {"temperature": 1.0, "top_k": 21, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* repetition = R"({"thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.1},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* unknown    = R"({"thinking": {}, "non_thinking": {}, "greedy": true})";
        for (const char* bad : {missing, wide_k, repetition, unknown}) {
            failures += check(throws_invalid([&] { (void)sampling_presets(bad); }),
                              "a malformed sampling.json was accepted");
        }
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
