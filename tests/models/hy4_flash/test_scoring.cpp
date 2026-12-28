// Scorer on a synthetic output head of the model's shape and random hidden rows; no model file. What must hold:
//   - its logits are, bit for bit, those of the 1..8-column calls a reply is drawn from;
//   - every result is the same bits however the rows are cut into passes, and wherever the first target lies;
//   - the log-probabilities are those of its logits, computed in FP64, within target_logprobs' own criterion
//     (tests/ops/test_target_logprobs.cpp: 2e-4 gross, 2e-5 relative L2), and the top tokens are exact;
//   - what it does not take is refused.

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "infernix/ops/linear.h"
#include "models/hy4_flash/program/scoring.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using models::hy4_flash::Scorer;
namespace t = infernix::test;

constexpr std::int32_t kVocabulary = 120832, kWidth = 3072;
constexpr std::int32_t kRows = 75; // four whole tiles of 16 and one of 11

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "FAIL " << what << '\n', ++failures; }
}

bool same(const ScoreResult& a, const ScoreResult& b) {
    return a.logprobs == b.logprobs && a.top_ids == b.top_ids && a.top_logprobs == b.top_logprobs &&
           a.candidate_logprobs == b.candidate_logprobs && a.logits == b.logits;
}

class Head {
public:
    Head(const char* name, t::linear::WeightGenerator make, std::uint32_t seed) : name_(name) {
        const auto host = make(kVocabulary, kWidth, seed);
        payload_        = t::to_device(host.payload);
        weight_         = host.device_weight(payload_.p);
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kWidth) * kRows);
        for (auto& v : x) { v = t::f32_to_bf16(normal(rng)); }
        hidden_ = t::to_device(x);
        rescale(x);
        std::uniform_int_distribution<TokenId> any(0, kVocabulary - 1);
        for (std::int32_t i = 0; i <= kRows; ++i) { tokens_.push_back(any(rng)); }
        tokens_[3] = 0, tokens_[4] = kVocabulary - 1;
        scorer_ = std::make_unique<Scorer>(weight_);
    }

    [[nodiscard]] std::vector<float> logits(std::int32_t first, std::int32_t columns) const {
        DeviceBuffer out(static_cast<std::size_t>(kVocabulary) * columns * 4);
        Tensor z(out.p, DType::FP32, {kVocabulary, columns});
        ops::linear(rows(first, columns), weight_, z, nullptr);
        t::cuda_synchronize();
        return t::from_device<float>(out, static_cast<std::size_t>(kVocabulary) * columns);
    }

    ScoreResult score(std::uint32_t first_target, const ScoreOptions& options, const std::vector<std::int32_t>& passes) {
        scorer_->begin(tokens_, first_target, options);
        std::int32_t at = 0;
        for (std::size_t i = 0; at < kRows; ++i) {
            const std::int32_t n = std::min(passes[i % passes.size()], kRows - at);
            scorer_->add(rows(at, n), at, nullptr);
            at += n;
        }
        return scorer_->finish();
    }

    void run() {
        ScoreOptions options;
        options.top_k                   = kMaximumScoreTopTokens;
        options.candidates_per_position = 7;
        for (std::int32_t i = 0; i < kRows * 7; ++i) { options.candidates.push_back((i * 7919 + 13) % kVocabulary); }
        options.logits_positions.resize(kRows);
        std::iota(options.logits_positions.begin(), options.logits_positions.end(), 0U);
        const auto whole = score(1, options, {kRows});
        generation_bits(whole.logits);
        against_fp64(whole, options);
        cuts(whole, options);
        targets(whole);
        const auto named = score(1, {.candidates_per_position = options.top_k, .candidates = whole.top_ids}, {kRows});
        check(named.candidate_logprobs == whole.top_logprobs, name_ + ": the top tokens named as candidates score differently");
        std::cout << name_ << ": done\n";
    }

    void refusals() {
        const auto refused = [&](const std::string& what, std::uint32_t first, const ScoreOptions& options) {
            try {
                scorer_->begin(tokens_, first, options);
                check(false, "not refused: " + what);
            } catch (const std::invalid_argument&) {}
        };
        refused("first target 0", 0, {});
        refused("a first target behind the window", kRows + 1, {});
        refused("hidden states", 1, {.prompt_hidden_states = true});
        refused("257 top tokens", 1, {.top_k = kMaximumScoreTopTokens + 1});
        refused("too few candidates", 1, {.candidates_per_position = 1, .candidates = {0}});
        refused("a negative candidate", kRows, {.candidates_per_position = 1, .candidates = {-1}});
        refused("a candidate behind the vocabulary", kRows, {.candidates_per_position = 1, .candidates = {kVocabulary}});
        refused("a logits position behind the last", kRows, {.logits_positions = {1}});
        auto foreign = tokens_;
        std::swap(foreign, tokens_);
        tokens_[5] = kVocabulary;
        refused("a token behind the vocabulary", 1, {});
        tokens_ = foreign;
        const auto misuse = [&](const std::string& what, auto&& act) {
            try {
                act();
                check(false, "not refused: " + what);
            } catch (const std::logic_error&) {}
        };
        scorer_->begin(tokens_, 1, {});
        misuse("a window without its rows", [&] { (void)scorer_->finish(); });
        misuse("rows out of order", [&] { scorer_->add(rows(8, 8), 8, nullptr); });
        // Not a number in one row of the second tile: an error, not a score.
        auto broken = t::from_device<std::uint16_t>(hidden_, static_cast<std::size_t>(kWidth) * kRows);
        broken[static_cast<std::size_t>(20) * kWidth + 5] = 0x7FC0;
        const DeviceBuffer x = t::to_device(broken);
        scorer_->begin(tokens_, 1, {});
        try {
            scorer_->add(Tensor(x.p, DType::BF16, {kWidth, kRows}), 0, nullptr);
            check(false, "logits that are not numbers were scored");
        } catch (const std::runtime_error&) {}
        check(score(1, {}, {kRows}).logprobs == score(1, {}, {9}).logprobs, "the scorer does not recover from an error");
    }

private:
    [[nodiscard]] Tensor rows(std::int32_t first, std::int32_t columns) const {
        return {static_cast<std::uint16_t*>(hidden_.p) + static_cast<std::size_t>(first) * kWidth, DType::BF16, {kWidth, columns}};
    }

    // Logits with a standard deviation of about 3, as a model's: neither a flat distribution nor a single token.
    void rescale(std::vector<std::uint16_t>& x) {
        const auto z = logits(0, 1);
        double square = 0;
        for (const float v : z) { square += static_cast<double>(v) * v; }
        const double scale = 3 / std::sqrt(square / kVocabulary);
        for (auto& v : x) { v = t::f32_to_bf16(static_cast<float>(t::bf16_to_f32(v) * scale)); }
        hidden_ = t::to_device(x);
    }

    void generation_bits(const std::vector<float>& scored) const {
        for (std::int32_t width = 1; width <= 8; ++width) {
            std::size_t differing = 0;
            for (std::int32_t at = 0; at < kRows; at += width) {
                const auto z    = logits(at, std::min(width, kRows - at));
                const auto from = scored.begin() + static_cast<std::ptrdiff_t>(at) * kVocabulary;
                differing += std::inner_product(z.begin(), z.end(), from, std::size_t{0}, std::plus<>(),
                                                [](float a, float b) { return std::size_t{std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b)}; });
            }
            std::cout << name_ << ": " << differing << " of " << scored.size() << " logits differ from the calls of " << width << " columns\n";
            check(differing == 0, name_ + ": the scored logits are not those of a reply");
        }
    }

    void against_fp64(const ScoreResult& got, const ScoreOptions& options) const {
        double gross = 0, square = 0, norm = 0;
        const auto compare = [&](float value, double want) {
            const double error = std::abs(value - want);
            if (!(error <= gross) && !std::isnan(gross)) { gross = error; } // a NaN stays
            square += (value - want) * (value - want);
            norm += want * want;
        };
        std::vector<std::int32_t> order(kVocabulary);
        for (std::int32_t row = 0; row < kRows; ++row) {
            const float* z    = got.logits.data() + static_cast<std::ptrdiff_t>(row) * kVocabulary;
            const double most = *std::max_element(z, z + kVocabulary);
            double sum        = 0;
            for (std::int32_t v = 0; v < kVocabulary; ++v) { sum += std::exp(z[v] - most); }
            const double lse = most + std::log(sum);
            const auto at    = static_cast<std::size_t>(row);
            compare(got.logprobs[at], z[tokens_[at + 1]] - lse);
            for (std::size_t c = 0; c < 7; ++c) { compare(got.candidate_logprobs[at * 7 + c], z[options.candidates[at * 7 + c]] - lse); }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + options.top_k, order.end(),
                              [&](std::int32_t a, std::int32_t b) { return z[a] != z[b] ? z[a] > z[b] : a < b; });
            check(std::equal(order.begin(), order.begin() + options.top_k, got.top_ids.begin() + static_cast<std::ptrdiff_t>(at * options.top_k)),
                  name_ + ": the top tokens of row " + std::to_string(row));
            for (std::size_t k = 0; k < options.top_k; ++k) { compare(got.top_logprobs[at * options.top_k + k], z[order[k]] - lse); }
        }
        std::cout << name_ << ": log-probabilities against FP64: largest error " << gross << ", relative L2 " << std::sqrt(square / norm) << '\n';
        check(gross <= 2e-4 && std::sqrt(square / norm) <= 2e-5, name_ + ": the log-probabilities miss the criterion");
    }

    void cuts(const ScoreResult& whole, const ScoreOptions& options) {
        for (const auto& passes : std::vector<std::vector<std::int32_t>>{{1}, {8}, {15}, {16}, {17}, {64}, {5, 31, 2}}) {
            check(same(score(1, options, passes), whole), name_ + ": passes of " + std::to_string(passes[0]) + " change the scores");
        }
    }

    void targets(const ScoreResult& whole) {
        // At one K: ops::top_logprobs adds up its normalizer in another order for K <= 16, so its last bits depend on K.
        constexpr std::size_t kTop = 3;
        const auto all = score(1, {.top_k = kTop}, {kRows});
        check(all.logprobs == whole.logprobs, name_ + ": asking for other top tokens changes the scores");
        for (std::size_t i = 0; i < all.top_ids.size(); ++i) {
            const std::size_t at = i / kTop * kMaximumScoreTopTokens + i % kTop;
            check(all.top_ids[i] == whole.top_ids[at] && std::abs(all.top_logprobs[i] - whole.top_logprobs[at]) <= 2e-4F, name_ + ": 3 top tokens against 256");
        }
        for (const std::int32_t first : {2, 15, 16, 17, 18, 33, kRows - 1, kRows}) {
            for (const std::int32_t pass : {kRows, 16, 7}) {
                const auto part = score(static_cast<std::uint32_t>(first), {.top_k = kTop}, {pass});
                const auto tail = [&](const auto& got, const auto& want, std::size_t each) {
                    return got.size() == static_cast<std::size_t>(kRows + 1 - first) * each && std::ranges::equal(got, std::span(want).last(got.size()));
                };
                check(tail(part.logprobs, all.logprobs, 1) && tail(part.top_ids, all.top_ids, kTop) && tail(part.top_logprobs, all.top_logprobs, kTop), name_ + ": first target " + std::to_string(first) + " in passes of " + std::to_string(pass));
            }
        }
    }

    std::string name_;
    DeviceBuffer payload_, hidden_;
    Weight weight_;
    std::vector<TokenId> tokens_;
    std::unique_ptr<Scorer> scorer_;
};

} // namespace

int main() {
    if (t::cuda_unavailable()) { return t::hy4_flash::skip_without_device(); }
    try {
        {
            Head fp8("FP8 head", t::linear::make_fp8_weight, 41U);
            fp8.run();
            fp8.refusals();
        }
        Head bf16("BF16 head", t::linear::make_bf16_weight, 43U); // no column-invariant route: calls of 8
        bf16.run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Hy4.1 Flash scoring\n";
    return failures == 0 ? 0 : 1;
}
