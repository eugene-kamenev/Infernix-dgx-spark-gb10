// latent_experts (Hy4.1 Flash's routed experts) against an independent FP64 oracle:
//
//   g = G_e z, u = U_e z, h = silu(min(g, 10)) * clamp(u, -10, 10), r = sum_j w_j D_e h
//
// over records decoded here from their bytes, with no intermediate rounding.
//
// Criteria, fixed before the first run:
//  1. Elementwise bound, from the op's stated roundings (BF16 unit roundoff 2^-8, FP16 2^-11, FP32 2^-24):
//       2^-8 |r| + 2^-8 sum_j |w_j y_j| + sum_j w_j sum_k |D_k| (2^-11 |h_k| + 2^-25 + dh_k)
//     with dh = 1.1 |u| dg + |silu(g)| du and FP32 dot errors dg, du, dy <= 224 * 2^-24 * sum |a b|
//     (224 = twice the 96 tensor-core steps and 16 products of a chain). First-order terms, times 1.01.
//  2. Relative L2 error per column <= 2^-8: the two BF16 roundings alone give about 0.6 * 2^-8 (each
//     is uniform, rms 0.41 * 2^-8 of its operand, and random-sign expert outputs add in quadrature).
//  3. Bit identity: a column's output is the same at every call width and with every other column set.
//  4. Sensitivity: in the clamp cases, the oracle WITHOUT the clamp must violate criterion 2.

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "infernix/ops/latent_moe.h"
#include "ops/latent_experts_fixtures.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace infernix;
namespace lat = infernix::test::latent;

namespace {

constexpr int kW = lat::kWidth, kTopK = 16;
constexpr float kLimit = 10.0F;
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

struct Bank {
    std::vector<std::uint8_t> records;
    std::vector<float> multipliers;
    std::vector<lat::Decoded> decoded;
    DeviceBuffer d_records, d_multipliers;
    ops::LatentExpertBank view;

    Bank(int experts, std::mt19937_64& rng) : records(experts * lat::kRecordBytes), multipliers(3 * experts) {
        std::uniform_real_distribution<float> m(0.7F, 1.4F);
        for (int e = 0; e < experts; ++e) {
            lat::random_record(records.data() + e * lat::kRecordBytes, rng);
            // Weights of rms near 1 / sqrt(1536) so g, u and y have the input's magnitude.
            for (int j = 0; j < 3; ++j) { multipliers[3 * e + j] = m(rng) * 1.2e-4F; }
            decoded.push_back(lat::decode(records.data() + e * lat::kRecordBytes, multipliers.data() + 3 * e));
        }
        d_records     = upload(records);
        d_multipliers = upload(multipliers);
        view = {static_cast<const std::uint8_t*>(d_records.p), lat::kRecordBytes,
                static_cast<const float*>(d_multipliers.p), experts, kW, kW};
    }
};

struct Batch {
    int columns = 0;
    std::vector<std::uint16_t> z;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

enum class Routing { Random, AllSame, Skewed };

Batch make_batch(int columns, int experts, float scale, Routing routing, std::mt19937_64& rng) {
    Batch b;
    b.columns = columns;
    std::normal_distribution<float> normal(0.0F, scale);
    std::uniform_real_distribution<float> uniform(0.05F, 1.0F);
    for (int i = 0; i < columns * kW; ++i) { b.z.push_back(to_bf16(normal(rng))); }
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < columns; ++t) {
        if (routing != Routing::AllSame || t == 0) { std::shuffle(order.begin(), order.end(), rng); }
        if (routing == Routing::Skewed) { // expert 3 in every column, at a random slot
            std::iter_swap(std::find(order.begin(), order.end(), 3), order.begin() + static_cast<int>(rng() % kTopK));
        }
        float w[kTopK], sum = 0.0F;
        for (float& v : w) { sum += v = uniform(rng); }
        for (int j = 0; j < kTopK; ++j) {
            b.ids.push_back(order[j]);
            b.weights.push_back(w[j] / sum * 3.998F);
        }
    }
    return b;
}

std::vector<std::uint16_t> run(const Bank& bank, const Batch& b, float limit = kLimit) {
    const DeviceBuffer z = upload(b.z), ids = upload(b.ids), w = upload(b.weights);
    std::vector<std::uint16_t> out(b.z.size());
    DeviceBuffer d_out(out.size() * 2);
    const std::size_t bytes = ops::latent_experts_workspace_bytes(bank.view.experts, kTopK, b.columns);
    DeviceBuffer ws(bytes + 4096);
    CUDA_CHECK(cudaMemset(ws.p, 0xFF, ws.bytes)); // NaN: nothing may be read before it is written
    Tensor t_out(d_out.p, DType::BF16, {kW, b.columns});
    ops::latent_experts(Tensor(z.p, DType::BF16, {kW, b.columns}), Tensor(ids.p, DType::I32, {kTopK, b.columns}),
                        Tensor(w.p, DType::FP32, {kTopK, b.columns}), bank.view, limit, ws.p, bytes, t_out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> guard(4096);
    CUDA_CHECK(cudaMemcpy(guard.data(), static_cast<std::uint8_t*>(ws.p) + bytes, 4096, cudaMemcpyDeviceToHost));
    check(std::all_of(guard.begin(), guard.end(), [](auto v) { return v == 0xFF; }), "workspace overrun");
    return out;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

struct Oracle {
    std::vector<double> r, bound, unclamped;
    long clamped_gate = 0, clamped_up_high = 0, clamped_up_low = 0;
};

Oracle oracle(const Bank& bank, const Batch& b, int t) {
    constexpr double kBf = 0x1p-8, kHf = 0x1p-11, kDot = 224 * 0x1p-24;
    Oracle o;
    o.r.assign(kW, 0.0), o.bound.assign(kW, 0.0), o.unclamped.assign(kW, 0.0);
    std::vector<double> z(kW), h(kW), dh(kW), raw(kW);
    for (int k = 0; k < kW; ++k) { z[k] = from_bf16(b.z[static_cast<std::size_t>(t) * kW + k]); }
    for (int j = 0; j < kTopK; ++j) {
        const auto& d  = bank.decoded[b.ids[t * kTopK + j]];
        const double w = b.weights[t * kTopK + j];
        long cg = 0, ch = 0, cl = 0;
#pragma omp parallel for reduction(+ : cg, ch, cl)
        for (int i = 0; i < kW; ++i) {
            double g = 0, u = 0, ag = 0, au = 0;
            const double *G = &d.gate[static_cast<std::size_t>(i) * kW], *U = &d.up[static_cast<std::size_t>(i) * kW];
            for (int k = 0; k < kW; ++k) {
                g += G[k] * z[k], u += U[k] * z[k];
                ag += std::fabs(G[k] * z[k]), au += std::fabs(U[k] * z[k]);
            }
            raw[i] = silu(g) * u;
            cg += g > kLimit, ch += u > kLimit, cl += u < -kLimit;
            g = std::min(g, static_cast<double>(kLimit)), u = std::clamp(u, -static_cast<double>(kLimit), static_cast<double>(kLimit));
            h[i]  = silu(g) * u;
            dh[i] = 1.1 * std::fabs(u) * kDot * ag + std::fabs(silu(g)) * kDot * au;
        }
        o.clamped_gate += cg, o.clamped_up_high += ch, o.clamped_up_low += cl;
#pragma omp parallel for
        for (int i = 0; i < kW; ++i) {
            const double* D = &d.down[static_cast<std::size_t>(i) * kW];
            double y = 0, e = 0, a = 0, n = 0;
            for (int k = 0; k < kW; ++k) {
                y += D[k] * h[k], n += D[k] * raw[k], a += std::fabs(D[k] * h[k]);
                e += std::fabs(D[k]) * (kHf * std::fabs(h[k]) + 0x1p-25 + dh[k]);
            }
            o.r[i] += w * y, o.unclamped[i] += w * n;
            o.bound[i] += w * (e + kDot * a + kBf * std::fabs(y));
        }
    }
    for (int i = 0; i < kW; ++i) { o.bound[i] = 1.01 * (o.bound[i] + kBf * std::fabs(o.r[i])) + 1e-30; }
    return o;
}

void oracle_case(const Bank& bank, const Batch& b, const std::vector<int>& columns, bool clamps, const std::string& tag) {
    const auto out = run(bank, b);
    double worst = 0, worst_l2 = 0, least_unclamped = 1e300;
    long gate = 0, high = 0, low = 0;
    for (const int t : columns) {
        const Oracle o = oracle(bank, b, t);
        double e2 = 0, r2 = 0, n2 = 0;
        for (int i = 0; i < kW; ++i) {
            const double v = from_bf16(out[static_cast<std::size_t>(t) * kW + i]), e = std::fabs(v - o.r[i]);
            worst = std::isfinite(v) ? std::max(worst, e / o.bound[i]) : INFINITY;
            e2 += e * e, r2 += o.r[i] * o.r[i], n2 += (v - o.unclamped[i]) * (v - o.unclamped[i]);
        }
        worst_l2        = std::isfinite(e2) ? std::max(worst_l2, std::sqrt(e2 / r2)) : INFINITY;
        least_unclamped = std::min(least_unclamped, std::sqrt(n2 / r2));
        gate += o.clamped_gate, high += o.clamped_up_high, low += o.clamped_up_low;
    }
    std::printf("latent_experts %-28s columns checked %3zu | worst err/bound %.3f | worst rel L2 %.3g (limit %.3g) | "
                "clamped g %ld, u+ %ld, u- %ld | rel L2 if clamp omitted >= %.3g\n",
                tag.c_str(), columns.size(), worst, worst_l2, 0x1p-8, gate, high, low, least_unclamped);
    check(worst <= 1.0, tag + ": elementwise bound");
    check(worst_l2 <= 0x1p-8, tag + ": relative L2");
    if (clamps) {
        check(gate > 0 && high > 0 && low > 0, tag + ": every clamp side is exercised");
        check(least_unclamped > 0x1p-8, tag + ": the oracle distinguishes a missing clamp");
    } else {
        check(gate + high + low == 0, tag + ": no clamp is active");
    }
}

Batch take(const Batch& b, const std::vector<int>& columns) {
    Batch s;
    s.columns = static_cast<int>(columns.size());
    for (const int t : columns) {
        s.z.insert(s.z.end(), b.z.begin() + static_cast<std::ptrdiff_t>(t) * kW, b.z.begin() + static_cast<std::ptrdiff_t>(t + 1) * kW);
        s.ids.insert(s.ids.end(), b.ids.begin() + t * kTopK, b.ids.begin() + (t + 1) * kTopK);
        s.weights.insert(s.weights.end(), b.weights.begin() + t * kTopK, b.weights.begin() + (t + 1) * kTopK);
    }
    return s;
}

void bits_case(const Bank& bank, const Batch& b, int step, const std::string& tag) {
    const auto all = run(bank, b);
    long checked = 0, bad = 0;
    for (int t = 0; t < b.columns; t += step) {
        const auto one = run(bank, take(b, {t}));
        bad += std::memcmp(one.data(), all.data() + static_cast<std::size_t>(t) * kW, kW * 2) != 0;
        ++checked;
    }
    std::printf("latent_experts %-28s one-column calls give the call's bits in %ld of %ld columns\n", tag.c_str(),
                checked - bad, checked);
    check(bad == 0, tag + ": column bits depend on the call");
}

// Router and experts as a captured graph gives them, replayed beside another stream: the only way their programmatic
// dependent launches are taken. Every replay must give the eager call's ids, weights and output.
void captured_with_router(const Bank& bank, int columns, std::mt19937_64& rng) {
    constexpr int kHidden = 256, kRouted = 32; // the first 32 experts of the bank
    std::normal_distribution<float> normal;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(columns) * kHidden), gate(kRouted * kHidden), z(static_cast<std::size_t>(columns) * kW);
    for (auto& v : x) { v = to_bf16(normal(rng)); }
    for (auto& v : gate) { v = to_bf16(0.12F * normal(rng)); }
    for (auto& v : z) { v = to_bf16(normal(rng)); }
    const DeviceBuffer dx = upload(x), dg = upload(gate), db = upload(std::vector<float>(kRouted, 0.0F)), dz = upload(z);
    DeviceBuffer ids(static_cast<std::size_t>(columns) * kTopK * 4), weights(ids.bytes), out(z.size() * 2);
    const std::size_t bytes = ops::latent_experts_workspace_bytes(bank.view.experts, kTopK, columns);
    DeviceBuffer scratch(bytes);
    WorkspaceArena arena(static_cast<std::size_t>(kRouted) * columns * 4 + 65536);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const auto body = [&] {
        Tensor t_ids(ids.p, DType::I32, {kTopK, columns}), t_weights(weights.p, DType::FP32, {kTopK, columns}), t_out(out.p, DType::BF16, {kW, columns});
        ops::latent_router(Tensor(dx.p, DType::BF16, {kHidden, columns}), Tensor(dg.p, DType::BF16, {kHidden, kRouted}),
                           Tensor(db.p, DType::FP32, {kRouted, 1}), t_ids, t_weights, 3.998F, arena, stream);
        ops::latent_experts(Tensor(dz.p, DType::BF16, {kW, columns}), t_ids, t_weights, bank.view, kLimit, scratch.p, bytes, t_out, stream);
    };
    const auto results = [&] {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint8_t> all;
        for (const DeviceBuffer* b : {&ids, &weights, &out}) {
            const auto part = infernix::test::from_device<std::uint8_t>(b->p, b->bytes);
            all.insert(all.end(), part.begin(), part.end());
        }
        return all;
    };
    body();
    const auto eager     = results();
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    body();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    const auto differing = infernix::test::verify_repeatable("router and experts, captured", 20, stream, [&] {
        CUDA_CHECK(cudaMemsetAsync(ids.p, 0, ids.bytes, stream)); // read too early, an id must stay inside the bank
        CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, scratch.bytes, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }, {{ids.p, ids.bytes}, {weights.p, weights.bytes}, {out.p, out.bytes}});
    check(differing == 0 && results() == eager, "captured router and experts at T=" + std::to_string(columns));
    std::printf("latent_experts behind the router, captured, T=%-4d 20 replays: %d differ\n", columns, static_cast<int>(differing));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

INFERNIX_OP_TEST(latent_experts) {
    if (infernix::test::cuda_unavailable()) {
        return infernix::test::hy4_flash::skip_without_device();
    }
    std::mt19937_64 rng(20261226);
    const Bank bank(40, rng);
    const auto all = [](int n, int step = 1) {
        std::vector<int> v;
        for (int t = 0; t < n; t += step) { v.push_back(t); }
        return v;
    };
    try {
        for (const int t : {1, 2, 3, 5, 8}) {
            oracle_case(bank, make_batch(t, 40, 1.0F, Routing::Random, rng), all(t), false, "decode T=" + std::to_string(t));
        }
        for (const int t : {1, 4, 8}) {
            oracle_case(bank, make_batch(t, 40, 12.0F, Routing::Random, rng), all(t), true, "decode clamped T=" + std::to_string(t));
        }
        oracle_case(bank, make_batch(8, 40, 1.0F, Routing::AllSame, rng), all(8), false, "decode same experts T=8");
        // 9: the first wide call; 24 columns spread both narrow and wide jobs; 300: tiles split, one pass
        // boundary; Skewed: one expert in all columns (5 tiles) beside sparse ones.
        for (const int t : {9, 24, 65, 300}) {
            oracle_case(bank, make_batch(t, 40, 1.0F, Routing::Random, rng), all(t, t / 8), false, "wide T=" + std::to_string(t));
        }
        oracle_case(bank, make_batch(300, 40, 12.0F, Routing::Skewed, rng), all(300, 40), true, "wide clamped skewed T=300");
        oracle_case(bank, make_batch(129, 40, 1.0F, Routing::AllSame, rng), all(129, 16), false, "wide same experts T=129");
        for (const int t : {2, 8, 9, 65, 300, 2048}) {
            bits_case(bank, make_batch(t, 40, t % 2 == 0 ? 1.0F : 12.0F, Routing::Skewed, rng), std::max(1, t / 12), "bits T=" + std::to_string(t));
        }
        // Two runs of one wide call: the dispatch's entry order is unspecified, the output is not.
        const Batch again = make_batch(700, 40, 1.0F, Routing::Random, rng);
        check(run(bank, again) == run(bank, again), "wide call is not reproducible");
        for (const int t : {1, 8, 70}) { captured_with_router(bank, t, rng); }
        for (const float bad : {0.0F, -1.0F, 129.0F}) {
            bool threw = false;
            try {
                (void)run(bank, make_batch(1, 40, 1.0F, Routing::Random, rng), bad);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "an unsupported clamp must be refused");
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    std::printf("latent_experts: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
