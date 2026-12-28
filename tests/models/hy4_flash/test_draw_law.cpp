// The draw of a request that narrows its sampling (top_k, top_p, min_p). The server used to draw it from the kept
// candidates' cumulative weights; since drafting it takes the candidate that the noise of its position favours. Both must
// follow the law the parameters describe, computed here in FP64 from ops::sample's own definition, and neighbouring
// positions of one seed must be independent. Decided beforehand: 2^20 draws a setting, and a setting passes when the
// chi-square tail is above 1e-4; a law with the temperature 1.5% off must fail it, or the test sees nothing.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;

constexpr std::int32_t kVocab = 2048, kRows = 4096, kCalls = 256;
constexpr double kTail        = 1e-4;

struct Setting {
    const char* name;
    float temperature;
    std::int32_t top_k;
    float top_p, min_p;
    bool masked;
};
constexpr Setting kSettings[] = {{"top_k 20", 0.9F, 20, 1.0F, 0.0F, false},
                                 {"top_k 20, top_p 0.9, min_p 0.05", 0.9F, 20, 0.9F, 0.05F, false},
                                 {"top_k 5, top_p 0.8", 0.7F, 5, 0.8F, 0.0F, false},
                                 {"top_p 0.95", 1.2F, 0, 0.95F, 0.0F, false},
                                 {"min_p 0.1, every third token illegal", 0.9F, 0, 1.0F, 0.1F, true}};

bool legal(const Setting& s, std::int32_t token) { return !s.masked || token % 3 != 0; }

std::map<std::int32_t, double> law(const std::vector<float>& logits, const Setting& s, double temperature) {
    std::vector<std::int32_t> order;
    for (std::int32_t v = 0; v < kVocab; ++v) {
        if (legal(s, v)) { order.push_back(v); }
    }
    const auto at = [&](std::int32_t v) { return logits[static_cast<std::size_t>(v)]; };
    std::ranges::sort(order, [&](std::int32_t a, std::int32_t b) { return at(a) != at(b) ? at(a) > at(b) : a < b; });
    order.resize(static_cast<std::size_t>(s.top_k <= 0 || s.top_k >= 20 ? 20 : s.top_k));
    std::vector<double> weight;
    for (const auto v : order) { weight.push_back(std::exp((static_cast<double>(at(v)) - at(order[0])) / temperature)); }
    const double all = std::accumulate(weight.begin(), weight.end(), 0.0);
    std::size_t keep = 1;
    while (keep < weight.size() && weight[keep] >= static_cast<double>(s.min_p)) { ++keep; }
    if (s.top_p < 1.0F) {
        double sum = 0;
        for (std::size_t i = 0; i < keep; ++i) {
            sum += weight[i];
            if (sum >= static_cast<double>(s.top_p) * all) { keep = i + 1; }
        }
    }
    const double kept = std::accumulate(weight.begin(), weight.begin() + static_cast<std::ptrdiff_t>(keep), 0.0);
    std::map<std::int32_t, double> out;
    for (std::size_t i = 0; i < keep; ++i) { out[order[i]] = weight[i] / kept; }
    return out;
}

// P(chi-square with `freedom` degrees >= x): the continued fraction, or the series, of the incomplete gamma function.
double tail(double x, double freedom) {
    const double a = freedom / 2, z = x / 2;
    if (z <= 0) { return 1; }
    const double front = std::exp(a * std::log(z) - z - std::lgamma(a));
    if (z < a + 1) {
        double term = 1 / a, sum = term;
        for (int n = 1; n < 10000 && term > sum * 1e-16; ++n) { sum += term *= z / (a + n); }
        return 1 - front * sum;
    }
    double b = z + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (int n = 1; n < 10000; ++n) {
        const double an = -n * (n - a);
        b += 2;
        d                  = 1 / (an * d + b);
        c                  = b + an / c;
        const double delta = c * d;
        h *= delta;
        if (std::fabs(delta - 1) < 1e-15) { break; }
    }
    return front * h;
}

// Cells expected fewer than 10 times are taken together.
double fit(const std::vector<std::pair<double, double>>& seen_expected) {
    double x = 0, few_seen = 0, few_expected = 0;
    int cells = 0;
    for (const auto& [seen, expected] : seen_expected) {
        if (expected < 10) {
            few_seen += seen, few_expected += expected;
            continue;
        }
        x += (seen - expected) * (seen - expected) / expected, ++cells;
    }
    if (few_expected >= 10) { x += (few_seen - few_expected) * (few_seen - few_expected) / few_expected, ++cells; }
    return cells < 2 ? 1 : tail(x, cells - 1);
}

int run() {
    DeviceContext device;
    std::vector<float> logits(kVocab);
    for (std::int32_t v = 0; v < kVocab; ++v) { // a head of candidates within a few units, then a long tail, in no order
        const std::int32_t rank                = static_cast<std::int32_t>((static_cast<std::int64_t>(v) * 1237 + 311) % kVocab);
        logits[static_cast<std::size_t>(v)] = 12.0F - 0.31F * static_cast<float>(std::min(rank, 60)) - 0.002F * static_cast<float>(rank);
    }
    DeviceBuffer columns(std::size_t{kVocab} * kRows * 4), mask(kVocab / 8), configs(sizeof(ops::SamplingConfig) * kRows), positions(kRows * 4),
        out(kRows * 4);
    for (std::int32_t r = 0; r < kRows; ++r) { columns.copy_from_host(logits.data(), kVocab * 4, static_cast<std::size_t>(r) * kVocab * 4); }
    std::vector<std::uint32_t> words(kVocab / 32);
    for (std::int32_t v = 0; v < kVocab; ++v) { words[static_cast<std::size_t>(v / 32)] |= (v % 3 != 0 ? 1U : 0U) << (v % 32); }
    mask.copy_from_host(words.data(), kVocab / 8);
    WorkspaceArena scratch(ops::sampling_workspace_capacity_bytes(kVocab, 1, kRows) + 256);
    const Tensor values(columns.p, DType::FP32, {kVocab, kRows}), at(positions.p, DType::I32, {kRows});
    Tensor tokens(out.p, DType::I32, {kRows});

    int failed = 0;
    const auto expect = [&](bool good, const std::string& what, double p) {
        std::printf("%s %s: tail %.3g\n", good ? "ok  " : "FAIL", what.c_str(), p);
        failed += good ? 0 : 1;
    };
    for (const Setting& s : kSettings) {
        for (const bool by_noise : {false, true}) {
            ops::SamplingConfig config;
            config.temperature = s.temperature, config.top_k = s.top_k, config.top_p = s.top_p, config.min_p = s.min_p;
            config.seed        = 20261227;
            config.gumbel_max  = by_noise;
            if (s.masked) { config.mask = {static_cast<const std::uint32_t*>(mask.p), kVocab / 32}; }
            const std::vector<ops::SamplingConfig> all(static_cast<std::size_t>(kRows), config);
            configs.copy_from_host(all.data(), all.size() * sizeof(ops::SamplingConfig));
            std::vector<std::int32_t> text, where(static_cast<std::size_t>(kRows)), got(static_cast<std::size_t>(kRows));
            for (std::int32_t call = 0; call < kCalls; ++call) {
                std::iota(where.begin(), where.end(), call * kRows);
                positions.copy_from_host(where.data(), where.size() * 4);
                scratch.reset();
                ops::sample(values, tokens, kVocab, static_cast<const ops::SamplingConfig*>(configs.p), at, ops::kSamplePurposeDecode, scratch, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                out.copy_to_host(got.data(), got.size() * 4);
                text.insert(text.end(), got.begin(), got.end());
            }
            const auto n   = static_cast<double>(text.size());
            const auto fits = [&](const std::map<std::int32_t, double>& p) {
                std::map<std::int32_t, double> seen;
                for (const auto t : text) { ++seen[t]; }
                std::vector<std::pair<double, double>> cells;
                for (const auto& [t, chance] : p) { cells.emplace_back(seen[t], chance * n), seen.erase(t); }
                return seen.empty() ? fit(cells) : 0.0; // a token outside the support
            };
            const std::string name = std::string(s.name) + (by_noise ? ", by its position's noise" : ", from the cumulative weights");
            const auto exact       = law(logits, s, s.temperature);
            const double p = fits(exact), off = fits(law(logits, s, s.temperature * 1.015));
            expect(p > kTail, name + ": " + std::to_string(exact.size()) + " candidates", p);
            expect(off < kTail, name + ": a temperature 1.5% off is seen", off);
            for (const std::size_t apart : {1U, 7U}) { // of one round
                std::map<std::pair<std::int32_t, std::int32_t>, double> pairs;
                for (std::size_t i = 0; i + apart < text.size(); ++i) { ++pairs[{text[i], text[i + apart]}]; }
                std::vector<std::pair<double, double>> cells;
                for (const auto& [a, x] : exact) {
                    for (const auto& [b, y] : exact) { cells.emplace_back(pairs[{a, b}], x * y * (n - static_cast<double>(apart))); }
                }
                const double q = fit(cells);
                expect(q > kTail, name + ": pairs " + std::to_string(apart) + " apart", q);
            }
        }
    }
    return failed == 0 ? 0 : 1;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 2;
    }
}
