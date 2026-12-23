// DeepSeek-V4.1 indexer scores against an FP64 oracle (ds41_ref.py Layer.indexer; design §4):
//
//   score[d, t] = sum_h relu( sum_i q[i, h, t] * k[i, d] ) * wts[h, t]
//
// Cases: the DeepSeek indexer geometry head_dim 128, heads 32 with n (compressed positions) =
// 33, 200, 1024 and T = 1, 4, 8; a negative-dot case (all relu zeros: a small negative k);
// column invariance bit for bit (each query column of a multi-column call equals the same column
// called alone); wrapper validation (a wrong head_dim, a wrong wts shape, a wrong out dtype).
//
// Criteria: scores are FP32 from the represented BF16 inputs (the FP32 dot over 128, the relu,
// the FP32 product with wts and the FP32 sum over 32 heads), so |got - ref| <= 2^-12 |ref| +
// 2^-12 rms(ref) + 1e-6.

#include "infernix/ops/indexer_scores.h"
#include "indexer_scores_oracle.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

bool within_bound(const std::vector<double>& got, const std::vector<double>& ref, double& worst) {
    double ss = 0.0;
    for (double v : ref) ss += v * v;
    const double rms = std::sqrt(ss / static_cast<double>(ref.size()));
    bool ok = true;
    worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double tol = std::ldexp(1.0, -12) * std::fabs(ref[i]) + std::ldexp(1.0, -12) * rms + 1e-6;
        const double err = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(err)) return false;
        const double ratio = tol > 0.0 ? err / tol : 0.0;
        if (ratio > worst) worst = ratio;
        if (err > tol) ok = false;
    }
    return ok;
}

std::vector<float> run_device(const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& k,
                              const std::vector<std::uint16_t>& wts, int heads, int head_dim, int n,
                              int cols, const std::string& tag, float wts_scale = 1.0F) {
    const std::size_t qn = static_cast<std::size_t>(head_dim) * heads * cols;
    try {
        Device d_q(qn * 2), d_k(static_cast<std::size_t>(head_dim) * n * 2),
            d_w(static_cast<std::size_t>(heads) * cols * 2), d_o(static_cast<std::size_t>(n) * cols * 4);
        if (cudaMemcpy(d_q.p, q.data(), qn * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_k.p, k.data(), static_cast<std::size_t>(head_dim) * n * 2,
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w.p, wts.data(), static_cast<std::size_t>(heads) * cols * 2,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return {};
        }
        const infernix::Tensor Q(d_q.p, infernix::DType::BF16, {head_dim, heads, cols});
        const infernix::Tensor K(d_k.p, infernix::DType::BF16, {head_dim, n});
        const infernix::Tensor W(d_w.p, infernix::DType::BF16, {heads, cols});
        infernix::Tensor O(d_o.p, infernix::DType::FP32, {n, cols});
        infernix::ops::indexer_scores(Q, K, W, O, heads, head_dim, wts_scale);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return {};
        }
        std::vector<float> got(static_cast<std::size_t>(n) * cols);
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return {};
        }
        return got;
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
        return {};
    }
}

void run_case(std::uint32_t& state, int n, int cols, bool negative, const std::string& tag, float wts_scale = 1.0F) {
    const int heads = 32, head_dim = 128;
    const std::size_t qn = static_cast<std::size_t>(head_dim) * heads * cols;
    std::vector<std::uint16_t> q(qn), k(static_cast<std::size_t>(head_dim) * n),
        wts(static_cast<std::size_t>(heads) * cols);
    for (auto& v : q) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : k) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : wts) v = to_bf16(uniform(state) * 0.5F);
    if (negative) {
        // positive queries and negative keys: every dot product is negative, so every relu is 0.
        for (auto& v : q) v = to_bf16(std::fabs(uniform(state)) * 0.5F);
        for (auto& v : k) v = to_bf16(-std::fabs(uniform(state)) * 0.5F);
    }
    const auto got = run_device(q, k, wts, heads, head_dim, n, cols, tag, wts_scale);
    if (got.empty()) return;
    const auto ref = infernix::ops::test::indexer_scores_oracle(q, k, wts, heads, head_dim, n, cols, wts_scale);
    std::vector<double> got_d(got.begin(), got.end());
    double worst = 0.0;
    check(within_bound(got_d, ref, worst),
          tag + ": within FP32 bound (worst " + std::to_string(worst) + ")");
    if (negative) {
        bool all_zero = true;
        for (float v : got) all_zero = all_zero && v == 0.0F;
        check(all_zero, tag + ": all-negative dots give exactly zero scores");
    }
}

void column_invariance(std::uint32_t& state) {
    const int heads = 32, head_dim = 128, n = 33, T = 4;
    const std::size_t qn = static_cast<std::size_t>(head_dim) * heads * T;
    std::vector<std::uint16_t> q(qn), k(static_cast<std::size_t>(head_dim) * n),
        wts(static_cast<std::size_t>(heads) * T);
    for (auto& v : q) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : k) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : wts) v = to_bf16(uniform(state) * 0.5F);
    const auto multi = run_device(q, k, wts, heads, head_dim, n, T, "invariance multi");
    if (multi.empty()) return;
    for (int t = 0; t < T; ++t) {
        std::vector<std::uint16_t> q1(static_cast<std::size_t>(head_dim) * heads);
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < head_dim; ++i)
                q1[i + head_dim * h] = q[i + head_dim * (h + heads * t)];
        std::vector<std::uint16_t> w1(heads);
        for (int h = 0; h < heads; ++h) w1[h] = wts[h + heads * t];
        const auto one = run_device(q1, k, w1, heads, head_dim, n, 1, "invariance single");
        for (int d = 0; d < n && d < static_cast<int>(one.size()); ++d) {
            if (one[d] != multi[d + n * t]) {
                check(false, "T=4 query " + std::to_string(t) + ": differs from the multi-column call");
                break;
            }
        }
    }
}

void wrapper_validation() {
    Device d(1024 * 1024 * 2);
    const infernix::Tensor Q(d.p, infernix::DType::BF16, {128, 32, 1});
    const infernix::Tensor Qbad(d.p, infernix::DType::BF16, {127, 32, 1});
    const infernix::Tensor K(d.p, infernix::DType::BF16, {128, 8});
    const infernix::Tensor W(d.p, infernix::DType::BF16, {32, 1});
    const infernix::Tensor Wbad(d.p, infernix::DType::BF16, {31, 1});
    infernix::Tensor O(d.p, infernix::DType::FP32, {8, 1});
    infernix::Tensor Obad(d.p, infernix::DType::BF16, {8, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::indexer_scores(Qbad, K, W, O, 32, 128, 1.0F); }, "wrong q head_dim");
    rejects([&] { infernix::ops::indexer_scores(Q, K, Wbad, O, 32, 128, 1.0F); }, "wrong wts shape");
    rejects([&] { infernix::ops::indexer_scores(Q, K, W, Obad, 32, 128, 1.0F); }, "wrong out dtype");
}

}  // namespace

INFERNIX_OP_TEST(indexer_scores) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int n : {33, 200, 1024}) {
        run_case(state, n, 1, false, "n=" + std::to_string(n) + " T=1");
        run_case(state, n, 4, false, "n=" + std::to_string(n) + " T=4");
    }
    run_case(state, 33, 8, false, "n=33 T=8");
    // The weights projection scale (the reference's BF16 `F.linear(x, proj) * c` product).
    run_case(state, 33, 4, false, "n=33 T=4 scaled", 0.0495F);
    run_case(state, 200, 4, true, "n=200 T=4 scaled negative", 0.0495F);
    run_case(state, 33, 4, true, "n=33 negative dots");
    column_invariance(state);
    wrapper_validation();
    if (failures == 0) {
        std::printf("indexer_scores: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "indexer_scores: %d failure(s)\n", failures);
    return 1;
}
