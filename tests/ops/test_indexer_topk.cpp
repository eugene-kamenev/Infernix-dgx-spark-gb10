// DeepSeek-V4.1 indexer top-k selection against an exact oracle (ds41_ref.py Layer.indexer;
// design §4):
//
//   masked[d] = scores[d] if d < lens[t] and (no block mask or blocks[d/8, t] != 0), else -inf
//   select the topk positions by (masked score desc, position asc)   // ties: lower position
//   sort them ascending; out[j, t] = (position < lens[t]) ? position + offset : -1
//
// Cases: clen 33 (topk 33), 200 (topk 200), 1024 (topk 512) with lens = (t+1)/2 patterns
// (including lens 0); a candidate-block mask (half the blocks kept); all-equal scores (the tie
// rule selects the lowest positions); a lens smaller than topk (the remainder is -1); wrapper
// validation (topk > clen, a wrong blocks shape, a wrong out dtype, a negative offset).
//
// Criteria: the selection is exact (it depends only on the FP32 scores and the integer masks), so
// the output indices are compared exactly.

#include "infernix/ops/indexer_topk.h"
#include "indexer_topk_oracle.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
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

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

// NaN-aware reference: reachable NaN scores are non-candidates (the repeated-max contract),
// while positions masked by lens or blocks behave as score -inf and remain candidates.
std::vector<std::int32_t> nan_aware_oracle(const std::vector<float>& scores,
                                           const std::vector<std::int32_t>& lens,
                                           const std::vector<std::uint8_t>* blocks, int clen,
                                           int T, int topk, int offset, int nb) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(topk) * T, -1);
    for (int t = 0; t < T; ++t) {
        struct Cand {
            double v;
            int d;
        };
        std::vector<Cand> cand;
        for (int d = 0; d < clen; ++d) {
            const float raw = scores[static_cast<std::size_t>(d) +
                                     static_cast<std::size_t>(clen) * t];
            const bool blocked =
                blocks != nullptr &&
                (*blocks)[static_cast<std::size_t>(d >> 3) + static_cast<std::size_t>(nb) * t] == 0;
            const bool reachable = d < lens[static_cast<std::size_t>(t)] && !blocked;
            if (reachable && std::isnan(raw)) continue;
            cand.push_back({reachable ? static_cast<double>(raw) : -INFINITY, d});
        }
        std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
            if (a.v != b.v) return a.v > b.v;
            return a.d < b.d;
        });
        const int take = std::min<int>(topk, static_cast<int>(cand.size()));
        std::vector<int> positions;
        for (int i = 0; i < take; ++i) positions.push_back(cand[static_cast<std::size_t>(i)].d);
        std::sort(positions.begin(), positions.end());
        for (int j = 0; j < take; ++j) {
            const int pos = positions[static_cast<std::size_t>(j)];
            out[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t] =
                pos < lens[static_cast<std::size_t>(t)] ? pos + offset : -1;
        }
    }
    return out;
}

void run_case(std::uint32_t& state, int clen, int T, int topk, int offset, int ratio,
              bool use_blocks, bool equal_scores, const std::string& tag,
              bool full_lens = false, bool insert_nan = false) {
    std::vector<float> scores(static_cast<std::size_t>(clen) * T);
    for (auto& v : scores) v = equal_scores ? 1.0F : uniform(state) * 2.0F;
    if (insert_nan) {
        for (int t = 0; t < T; ++t) scores[static_cast<std::size_t>(clen) * t + t] = NAN;
    }
    std::vector<std::int32_t> lens(T);
    for (int t = 0; t < T; ++t) lens[t] = full_lens ? clen : (t + 1) / ratio;
    const int nb = (clen + 7) / 8;
    std::vector<std::uint8_t> blocks;
    if (use_blocks) {
        blocks.resize(static_cast<std::size_t>(nb) * T);
        for (auto& b : blocks) b = static_cast<std::uint8_t>((next(state) >> 4) & 1);
    }
    try {
        Device d_s(static_cast<std::size_t>(clen) * T * 4), d_l(static_cast<std::size_t>(T) * 4),
            d_b(blocks.size() ? blocks.size() : 1), d_o(static_cast<std::size_t>(topk) * T * 4);
        if (cudaMemcpy(d_s.p, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_l.p, lens.data(), lens.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            (blocks.size() && cudaMemcpy(d_b.p, blocks.data(), blocks.size(), cudaMemcpyHostToDevice) !=
                                   cudaSuccess)) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor S(d_s.p, infernix::DType::FP32, {clen, T});
        const infernix::Tensor L(d_l.p, infernix::DType::I32, {T, 1});
        const infernix::Tensor B(d_b.p, infernix::DType::U8, {nb, T});
        infernix::Tensor O(d_o.p, infernix::DType::I32, {topk, T});
        infernix::ops::indexer_topk(S, L, use_blocks ? &B : nullptr, O, topk, offset);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::int32_t> got(static_cast<std::size_t>(topk) * T);
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        auto ref = insert_nan
                       ? nan_aware_oracle(scores, lens, use_blocks ? &blocks : nullptr, clen, T,
                                          topk, offset, nb)
                       : infernix::ops::test::indexer_topk_oracle(
                             scores, lens, use_blocks ? &blocks : nullptr, clen, T, topk, offset,
                             nb);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (got[i] != ref[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: element %zu got %d ref %d\n", tag.c_str(), i, got[i], ref[i]);
                ++bad;
            }
        check(bad == 0, tag + ": exact selection (" + std::to_string(bad) + " differing)");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(1024 * 1024);
    const infernix::Tensor S(d.p, infernix::DType::FP32, {16, 1});
    const infernix::Tensor L(d.p, infernix::DType::I32, {1, 1});
    const infernix::Tensor B(d.p, infernix::DType::U8, {2, 1});
    const infernix::Tensor Bbad(d.p, infernix::DType::U8, {3, 1});
    infernix::Tensor O(d.p, infernix::DType::I32, {8, 1});
    infernix::Tensor Obad(d.p, infernix::DType::FP32, {8, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::indexer_topk(S, L, nullptr, O, 17, 0); }, "topk > clen");
    rejects([&] { infernix::ops::indexer_topk(S, L, &Bbad, O, 8, 0); }, "wrong blocks shape");
    rejects([&] { infernix::ops::indexer_topk(S, L, nullptr, Obad, 8, 0); }, "wrong out dtype");
    rejects([&] { infernix::ops::indexer_topk(S, L, nullptr, O, 8, -1); }, "negative offset");
}

}  // namespace

INFERNIX_OP_TEST(indexer_topk) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    run_case(state, 33, 4, 33, 4, 2, false, false, "clen=33 topk=33");
    run_case(state, 200, 8, 200, 8, 2, false, false, "clen=200 topk=200");
    run_case(state, 1024, 4, 512, 16, 2, false, false, "clen=1024 topk=512");
    run_case(state, 200, 4, 200, 8, 2, true, false, "clen=200 blocks");
    run_case(state, 1024, 4, 512, 16, 2, true, false, "clen=1024 blocks");
    run_case(state, 1152, 4, 1152, 16, 1, false, false, "clen=1152 full topk", true, true);
    run_case(state, 2049, 4, 2048, 16, 1, false, false, "clen=2049 near-full topk", true);
    run_case(state, 2064, 2, 2048, 16, 1, false, true, "clen=2064 near-full ties", true);
    run_case(state, 2050, 4, 2048, 16, 2, false, false, "clen=2050 near-full short lens");
    run_case(state, 33, 4, 33, 4, 2, false, true, "clen=33 equal scores");
    run_case(state, 200, 8, 100, 8, 2, false, false, "clen=200 topk=100");
    run_case(state, 2049, 4, 2048, 16, 2, true, false, "clen=2049 radix blocks");
    run_case(state, 2050, 4, 100, 16, 2, false, false, "clen=2050 radix short lens");
    run_case(state, 2049, 4, 2048, 16, 2, true, true, "clen=2049 radix blocks ties");
    run_case(state, 2050, 4, 2048, 16, 1, false, true, "clen=2050 radix NaN ties", true, true);
    run_case(state, 2049, 4, 2047, 0, 2, true, false, "clen=2049 radix blocks offset 0");
    wrapper_validation();
    if (failures == 0) {
        std::printf("indexer_topk: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "indexer_topk: %d failure(s)\n", failures);
    return 1;
}
