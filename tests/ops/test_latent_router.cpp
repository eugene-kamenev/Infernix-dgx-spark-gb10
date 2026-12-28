// latent_router: the same bits at every call width, and the FP64 choice.
//
// Criteria, fixed before the first run:
//  1. Scores, ids and weights of every row are bit-identical whether the rows go in one call or in calls of
//     1, 3, 4, 8, 9, 64, 65, 512 or 1000 rows (shorter last call included).
//  2. Among equal FP32 sums the lower id wins; no id is out of range or repeated, NaN rows included.
//  3. Against FP64, a row may choose another set only if the FP64 selector margin between the 16th and 17th expert
//     is below 2 * (score error bound), where a score is a chain of K / 16 tensor-core steps: 224 * 2^-24 *
//     sum |g x| / 4 (the sigmoid's slope is at most 1/4) + 2^-22 for the sigmoid and the bias sum. Every row
//     that differs is printed with its margin.
//  latent_router runs synthetic rows; latent_router_golden (needs INFERNIX_HY4_FIXTURES, hy4_flash_fixtures.h) runs
//  600 real rows each of layers 3 and 5. ops::sigmoid_router's behaviour on the same rows is printed for comparison, not judged.

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "infernix/ops/latent_moe.h"
#include "infernix/ops/sigmoid_router.h"
#include "ops/latent_safetensors.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace infernix;

namespace {

constexpr int kM = 3072, kE = 512, kTopK = 16;
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}
double from_bf16(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
template <class T> DeviceBuffer upload(const std::vector<T>& v) {
    DeviceBuffer d(v.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(d.p, v.data(), d.bytes, cudaMemcpyHostToDevice));
    return d;
}

struct Data {
    std::vector<std::uint16_t> x, gate;
    std::vector<float> bias;
    [[nodiscard]] int rows() const { return static_cast<int>(x.size() / kM); }
};
struct Result {
    std::vector<float> scores, weights;
    std::vector<std::int32_t> ids;
};

// All rows in calls of `width`.
Result run(const Data& d, int width, bool upstream) {
    const int T = d.rows();
    const DeviceBuffer x = upload(d.x), gate = upload(d.gate), bias = upload(d.bias);
    DeviceBuffer scores(static_cast<std::size_t>(T) * kE * 4), ids(static_cast<std::size_t>(T) * kTopK * 4), weights(ids.bytes);
    CUDA_CHECK(cudaMemset(scores.p, 0xFF, scores.bytes));
    WorkspaceArena arena(static_cast<std::size_t>(kE) * width * 4 + 65536);
    const Tensor g(gate.p, DType::BF16, {kM, kE}), b(bias.p, DType::FP32, {kE, 1});
    for (int t = 0; t < T; t += width) {
        const int n = std::min(width, T - t);
        const Tensor xt(static_cast<std::uint16_t*>(x.p) + static_cast<std::ptrdiff_t>(t) * kM, DType::BF16, {kM, n});
        Tensor i(static_cast<std::int32_t*>(ids.p) + static_cast<std::ptrdiff_t>(t) * kTopK, DType::I32, {kTopK, n});
        Tensor w(static_cast<float*>(weights.p) + static_cast<std::ptrdiff_t>(t) * kTopK, DType::FP32, {kTopK, n});
        if (upstream) {
            ops::sigmoid_router(xt, g, b, i, w, kE, kTopK, 3.998F, arena, nullptr, true, 0.0F);
        } else {
            Tensor s(static_cast<float*>(scores.p) + static_cast<std::ptrdiff_t>(t) * kE, DType::FP32, {kE, n});
            ops::latent_router_scores(xt, g, s, nullptr);
            ops::latent_router(xt, g, b, i, w, 3.998F, arena, nullptr);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    Result r{std::vector<float>(static_cast<std::size_t>(T) * kE), std::vector<float>(static_cast<std::size_t>(T) * kTopK),
             std::vector<std::int32_t>(static_cast<std::size_t>(T) * kTopK)};
    CUDA_CHECK(cudaMemcpy(r.scores.data(), scores.p, scores.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.weights.data(), weights.p, weights.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.ids.data(), ids.p, ids.bytes, cudaMemcpyDeviceToHost));
    return r;
}

struct Difference {
    int scores = 0, weights = 0, order = 0, sets = 0; // rows
    double largest = 0;                               // relative weight difference at equal ids
};
Difference compare(const Result& a, const Result& b, int rows) {
    Difference d;
    for (int t = 0; t < rows; ++t) {
        const std::size_t s = static_cast<std::size_t>(t) * kE, k = static_cast<std::size_t>(t) * kTopK;
        d.scores += std::memcmp(&a.scores[s], &b.scores[s], kE * 4) != 0;
        d.weights += std::memcmp(&a.weights[k], &b.weights[k], kTopK * 4) != 0;
        const bool order = std::memcmp(&a.ids[k], &b.ids[k], kTopK * 4) != 0;
        d.order += order;
        d.sets += std::set<int>(&a.ids[k], &a.ids[k] + kTopK) != std::set<int>(&b.ids[k], &b.ids[k] + kTopK);
        for (int j = 0; !order && j < kTopK; ++j) {
            d.largest = std::max(d.largest, std::fabs(static_cast<double>(a.weights[k + j]) - b.weights[k + j]) / b.weights[k + j]);
        }
    }
    return d;
}

void widths_case(const Data& d, const std::string& tag) {
    const int T = d.rows();
    const Result whole = run(d, T, false), upstream = run(d, T, true);
    for (const int width : {1, 3, 4, 8, 9, 64, 65, 512, 1000}) {
        if (width > T) { continue; }
        const Difference n = compare(run(d, width, false), whole, T), u = compare(run(d, width, true), upstream, T);
        std::printf("%-10s calls of %4d against one of %d: latent_router rows differing in scores %d, weights %d, ids %d | "
                    "sigmoid_router: weights %d, id order %d, id sets %d, largest weight change %.2g\n",
                    tag.c_str(), width, T, n.scores, n.weights, n.order, u.weights, u.order, u.sets, u.largest);
        check(n.scores == 0 && n.weights == 0 && n.order == 0, tag + ": bits depend on the width " + std::to_string(width));
    }
}

void oracle_case(const Data& d, const std::string& tag) {
    const int T    = d.rows();
    const Result r = run(d, T, false);
    std::vector<double> gate(d.gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) { gate[i] = from_bf16(d.gate[i]); }
    int moved = 0, wrong = 0;
    double closest = 1e300, worst_weight = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(kM), score(kE), bound(kE);
        for (int k = 0; k < kM; ++k) { x[k] = from_bf16(d.x[static_cast<std::size_t>(t) * kM + k]); }
#pragma omp parallel for
        for (int e = 0; e < kE; ++e) {
            double s = 0, a = 0;
            for (int k = 0; k < kM; ++k) { const double p = gate[static_cast<std::size_t>(e) * kM + k] * x[k]; s += p, a += std::fabs(p); }
            score[e] = 1.0 / (1.0 + std::exp(-s)), bound[e] = 0.25 * 224 * 0x1p-24 * a + 0x1p-22;
        }
        std::vector<int> order(kE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] + d.bias[a] > score[b] + d.bias[b]; });
        const double margin = score[order[15]] + d.bias[order[15]] - score[order[16]] - d.bias[order[16]];
        const std::int32_t* mine = &r.ids[static_cast<std::size_t>(t) * kTopK];
        closest = std::min(closest, margin);
        if (std::set<int>(mine, mine + kTopK) != std::set<int>(order.begin(), order.begin() + kTopK)) {
            const double allowed = 2 * *std::max_element(bound.begin(), bound.end());
            std::printf("%s row %d chooses another set than FP64: margin %.3g, rounding allowance %.3g\n", tag.c_str(), t, margin, allowed);
            ++moved, wrong += margin > allowed;
            continue;
        }
        double sum = 0;
        for (int j = 0; j < kTopK; ++j) { sum += score[mine[j]]; }
        for (int j = 0; j < kTopK; ++j) {
            const double ref = score[mine[j]] / sum * 3.998;
            const double got = r.weights[static_cast<std::size_t>(t) * kTopK + j];
            worst_weight     = std::max(worst_weight, std::isfinite(got) ? std::fabs(got - ref) / ref : HUGE_VAL);
        }
    }
    std::printf("%-10s against FP64: %d of %d rows choose another set, %d beyond rounding; smallest margin %.3g; worst relative "
                "weight error %.3g\n", tag.c_str(), moved, T, wrong, closest, worst_weight);
    check(std::isfinite(worst_weight), tag + ": a weight is not finite");
    check(wrong == 0, tag + ": a choice differs from FP64 beyond rounding");
}

void ties_case(Data d) {
    // Experts 2 i and 2 i + 1 are identical; row 0 is zero (all scores tie), row 1 holds a NaN.
    for (int e = 0; e < kE; e += 2) {
        std::copy_n(d.gate.begin() + static_cast<std::ptrdiff_t>(e) * kM, kM, d.gate.begin() + static_cast<std::ptrdiff_t>(e + 1) * kM);
        d.bias[e + 1] = d.bias[e];
    }
    std::fill(d.x.begin(), d.x.begin() + kM, std::uint16_t{0});
    d.x[kM + 5] = to_bf16(std::numeric_limits<float>::quiet_NaN());
    const Result r = run(d, d.rows(), false), one = run(d, 1, false);
    int bad = 0;
    for (int t = 0; t < d.rows(); ++t) {
        const std::set<int> mine(&r.ids[static_cast<std::size_t>(t) * kTopK], &r.ids[static_cast<std::size_t>(t) * kTopK] + kTopK);
        bad += mine.size() != kTopK || *mine.begin() < 0 || *mine.rbegin() >= kE;
        if (t != 1) { for (const int e : mine) { bad += (e & 1) == 1 && !mine.contains(e - 1); } }
        bad += std::memcmp(&r.ids[static_cast<std::size_t>(t) * kTopK], &one.ids[static_cast<std::size_t>(t) * kTopK], kTopK * 4) != 0;
    }
    std::printf("ties and NaN: %d violations in %d rows\n", bad, d.rows());
    check(bad == 0, "ties");
}

// Scores so low that all of them round to zero leave nothing to share out: weights of 0, as in the reference, not 0 / 0.
void no_score_case() {
    Data d;
    d.x.assign(kM, to_bf16(1.0F));
    d.gate.assign(static_cast<std::size_t>(kE) * kM, to_bf16(-1.0F));
    d.bias.assign(kE, 0.0F);
    const Result r = run(d, 1, false);
    check(std::ranges::all_of(r.scores, [](float v) { return v == 0.0F; }), "the scores are zero");
    check(std::ranges::all_of(r.weights, [](float v) { return v == 0.0F; }), "no score, no weight");
}

} // namespace

INFERNIX_OP_TEST(latent_router) {
    if (infernix::test::cuda_unavailable()) {
        return infernix::test::hy4_flash::skip_without_device();
    }
    try {
        std::mt19937_64 rng(7);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::uniform_real_distribution<float> bias(-0.1F, 0.1F);
        Data d;
        for (int i = 0; i < 1000 * kM; ++i) { d.x.push_back(to_bf16(normal(rng))); }
        for (int i = 0; i < kE * kM; ++i) { d.gate.push_back(to_bf16(0.02F * normal(rng))); }
        for (int i = 0; i < kE; ++i) { d.bias.push_back(bias(rng)); }
        widths_case(d, "synthetic");
        oracle_case(d, "synthetic");
        ties_case(d);
        no_score_case();
    } catch (const std::exception& e) { check(false, e.what()); }
    std::printf("latent_router: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

INFERNIX_OP_TEST(latent_router_golden) {
    if (infernix::test::hy4_flash::fixtures().empty()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    try {
        infernix::test::latent::SafeTensors layers(infernix::test::hy4_flash::weights("layers.safetensors"));
        for (const std::string l : {"3", "5"}) {
            infernix::test::latent::SafeTensors fixture(infernix::test::hy4_flash::fixtures() + "/moe_l" + l + ".safetensors");
            Data real;
            for (const float v : fixture.get<float>("x")) { real.x.push_back(to_bf16(v)); }
            real.gate = layers.get<std::uint16_t>("model.layers." + l + ".mlp.gate.weight");
            real.bias = layers.get<float>("model.layers." + l + ".mlp.gate.e_score_correction_bias");
            oracle_case(real, "layer " + l);
            // One call of 1,000 rows, as in the width report: the first 400 rows appear twice.
            real.x.insert(real.x.end(), real.x.begin(), real.x.begin() + 400 * kM);
            widths_case(real, "layer " + l);
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    std::printf("latent_router_golden: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
