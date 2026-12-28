// The dense problems of Hy4.1 Flash, FP8 row-scaled, with BF16 activations: each against the FP64 oracle of the represented weights at the decode widths and at the
// prefill tile boundaries, with the criterion of the other FP8 A16 tests (linear_test_common),
// and a column computed alone against the same column inside a wide batch.
//
// The wide-batch check allows what the oracle criterion allows both results: FP32 accumulation in two
// orders, |difference| <= 2 * 4 sqrt(K) 2^-24 sum|w x| plus one BF16 rounding of each. The routes to T = 8
// must agree bit for bit (speculative verification relies on it), and so must those from T = 33 on (a prompt row has
// the same bits in a pass of any width).

#include "hy4_flash_fixtures.h"
#include "core/weight.h"
#include "ops/linear/fp8/fp8_generic.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test::linear;
namespace t = infernix::test;

using Shape = std::pair<int, int>;

const std::vector<Shape>& fp8_shapes() {
    static const std::vector<Shape> shapes{
        {16384, 3072}, {8192, 3072},   // attention output gate: sliding, sparse layers
        {3072, 16384}, {3072, 8192},   // attention output projection
        {16384, 1024}, {8192, 1024},   // latent query expansion
        {1024, 3072},  {576, 3072},    // latent query and key/value reductions
        {1536, 3072},  {3072, 1536},   // expert latent pair; shared expert's down
        {3072, 3072},                  // shared expert's fused gate and up
        {27648, 3072}, {3072, 13824},  // layer 0's MLP: fused gate and up, down
        {18432, 3072}, {3072, 9216},   // the drafter's MLP: fused gate and up, down
        {15360, 1536},                 // Engram's fused key and value projections
        {120832, 3072},                // output head
    };
    return shapes;
}

std::vector<Invocation> calls(bool head, bool invariant = false) {
    std::vector<Invocation> out;
    for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 25, 32, 33, 48, 64, 65, 96, 97, 128, 129, 192, 193, 256, 257, 512, 513, 1024})
        out.push_back({width, CallForm::Policy, ops::LinearPolicy::A16Only});
    if (!head) {
        for (int width : {1536, 1537, 2048, 2049, 4096, 4097}) out.push_back({width, CallForm::Policy, ops::LinearPolicy::A16Only});
    }
    for (int width : {3, 9, 33}) out.push_back({width, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    if (invariant) {
        for (int width : {1, 8, 9, 40}) out.push_back({width, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant});
    }
    return out;
}

// Random codes and activations over many binades, so that a different reduction order changes bits.
int alone_and_together(Shape shape) {
    const auto [n, k]   = shape;
    constexpr int kWide = 2048, kAlone = 8;
    auto host           = make_fp8_weight(n, k, 77U + static_cast<std::uint32_t>(n + k));
    std::uint32_t state = static_cast<std::uint32_t>(n * 7 + k);
    const auto next     = [&state] { return state = state * 1664525U + 1013904223U; };
    for (std::uint64_t i = 0; i < host.code_plane_bytes; ++i) {
        auto code = static_cast<std::uint8_t>(next() >> 24);
        if ((code & 0x7FU) == 0x7FU) { code ^= 1U; }
        host.payload[i] = code;
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * kWide);
    for (auto& bits : x) {
        const std::uint32_t r = next();
        bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((119U + (r >> 8) % 12U) << 7) | (r & 0x7FU));
    }
    const DeviceBuffer payload = t::to_device(host.payload), xd = t::to_device(x);
    const Weight w             = host.device_weight(payload.p);
    const auto product = [&](int first, int columns) {
        DeviceBuffer y(static_cast<std::size_t>(n) * columns * 2);
        y.fill(0x7F);
        const Tensor input(static_cast<std::uint16_t*>(xd.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, columns});
        Tensor output(y.p, DType::BF16, {n, columns});
        ops::linear(input, w, output, nullptr);
        t::cuda_synchronize();
        return t::from_device<std::uint16_t>(y, static_cast<std::size_t>(n) * columns);
    };
    std::vector<std::uint16_t> alone;
    for (int c = 0; c < kAlone; ++c) {
        const auto one = product(c, 1);
        alone.insert(alone.end(), one.begin(), one.end());
    }
    int failures = 0;
    std::string label = std::string("FP8_A16 [") + std::to_string(n) + ',' + std::to_string(k) + ']';
    std::size_t inexact = 0;
    for (int width = 2; width <= kAlone; ++width) {
        const auto together = product(0, width);
        for (std::size_t i = 0; i < together.size(); ++i) { inexact += together[i] != alone[i]; }
    }
    if (inexact != 0) {
        std::cerr << label << ": " << inexact << " outputs at T = 2..8 differ from the columns computed alone\n";
        ++failures;
    }
    const auto wide = product(0, kWide);
    for (const int width : {33, 64, 65, 128, 129, 200, 256, 257, 512, 513, 1024, 1025, 1536, 1537}) { // the bands' edges
        const auto part = product(0, width);
        if (!std::equal(part.begin(), part.end(), wide.begin())) {
            std::cerr << label << ": T = " << width << " and T = " << kWide << " give a column other bits\n";
            ++failures;
        }
    }
    std::size_t differing = 0;
    double worst          = 0;
    // sum|w x| from the represented weights, on a sample of rows.
    for (int r = 0; r < n; r += std::max(1, n / 97)) {
        std::vector<double> row(static_cast<std::size_t>(k));
        for (int j = 0; j < k; ++j) { row[j] = t::quantized_weight::logical_weight_fp64(host, r, j); }
        for (int c = 0; c < kAlone; ++c) {
            double mass = 0;
            for (int j = 0; j < k; ++j) {
                mass += std::fabs(row[j] * t::bf16_to_f32(x[static_cast<std::size_t>(c) * k + j]));
            }
            const std::size_t at = static_cast<std::size_t>(c) * n + r;
            const double a = t::bf16_to_f32(alone[at]), b = t::bf16_to_f32(wide[at]);
            const double limit = 8 * std::sqrt(static_cast<double>(k)) * 0x1p-24 * mass + 0x1p-8 * (std::fabs(a) + std::fabs(b));
            worst = std::max(worst, std::isfinite(b) ? std::fabs(a - b) / (limit + 1e-38) : HUGE_VAL);
        }
    }
    for (std::size_t i = 0; i < alone.size(); ++i) { differing += alone[i] != wide[i]; }
    std::cout << label << ": T=1 against T=2048, " << differing << " of " << alone.size() << " bits patterns differ, worst "
              << worst << " of the criterion; T=2..8 " << (inexact ? "within rounding" : "bit-identical") << '\n';
    if (!(worst <= 1.0)) {
        std::cerr << label << ": a wide batch and a single column disagree\n";
        ++failures;
    }
    return failures;
}

// The latent query reduction under A16ColumnInvariant: group selection needs a token's query bits to be the
// same however the tokens are divided into calls.
int query_invariance() {
    constexpr int n = 1024, k = 3072, kMax = 600;
    const auto host = make_fp8_weight(n, k, 99U);
    std::vector<float> x(static_cast<std::size_t>(k) * kMax);
    t::fill_uniform(x, 9, -1.0F, 1.0F);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = std::ldexp(x[i], static_cast<int>(i * 7 % 13)); }
    t::round_to_bf16(x);
    const DeviceBuffer payload = t::to_device(host.payload), xd = t::to_device_bf16(x);
    const Weight w             = host.device_weight(payload.p);
    DeviceArena workspace(256); // the policy needs none
    const auto product = [&](int first, int width) {
        DeviceBuffer y(static_cast<std::size_t>(n) * width * 2);
        Tensor out(y.p, DType::BF16, {n, width});
        ops::linear(Tensor(static_cast<std::uint16_t*>(xd.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, width}), w, out,
                    ops::LinearPolicy::A16ColumnInvariant, workspace, nullptr);
        t::cuda_synchronize();
        return t::from_device<std::uint16_t>(y, static_cast<std::size_t>(n) * width);
    };
    const auto whole = product(0, kMax);
    int failures     = 0;
    for (const int width : {1, 3, 4, 8, 9, 16, 17, 64}) {
        for (int first = 0; first + width <= std::min(kMax, 4 * width + 64); first += width) {
            const auto part = product(first, width);
            if (!std::equal(part.begin(), part.end(), whole.begin() + static_cast<std::ptrdiff_t>(first) * n)) {
                std::cerr << "query reduction: columns from " << first << " at T=" << width << " differ from the wide call\n";
                ++failures;
            }
        }
    }
    std::cout << "query reduction, column-invariant policy: " << (failures ? "FAIL" : "bit-identical at every width") << '\n';
    return failures;
}

// These problems have no A8 schedule. A caller that permits A8, as NemoChonk does for every FP8 projection whose sides are
// multiples of 128 ([3072, 3072] and [3072, 1536] are among these), must keep the generic route: its workspace, and its bits.
int a8_callers_keep_the_generic_route() {
    int failures = 0;
    for (const auto& [n, k] : fp8_shapes()) {
        if (n == 120832) { continue; } // a head, which the kernels of every head serve
        constexpr auto kPolicy = ops::LinearPolicy::AllowA8;
        constexpr auto kFormat = QType::FP8_E4M3FN_ROW_BF16;
        const std::string label = "A8 permitted at [" + std::to_string(n) + ',' + std::to_string(k) + ']';
        const auto bytes = ops::linear_workspace_capacity_bytes(kFormat, n, k, kPolicy, 1, 64);
        if (bytes != ops::detail::fp8_generic_workspace_capacity_bytes(kFormat, n, k, kPolicy, 1, 64)) {
            std::cerr << label << ": not the generic route's workspace\n";
            ++failures;
        }
        const auto host = make_fp8_weight(n, k, 5U + static_cast<std::uint32_t>(n + k));
        std::vector<float> x(static_cast<std::size_t>(k) * 64);
        t::fill_uniform(x, 11, -1.0F, 1.0F);
        t::round_to_bf16(x);
        const DeviceBuffer payload = t::to_device(host.payload), xd = t::to_device_bf16(x);
        const Weight w             = host.device_weight(payload.p);
        DeviceArena workspace(bytes + 256);
        for (const int width : {1, 8, 17, 64}) {
            const Tensor input(xd.p, DType::BF16, {k, width});
            const auto product = [&](auto&& launch) {
                DeviceBuffer y(static_cast<std::size_t>(n) * width * 2);
                Tensor out(y.p, DType::BF16, {n, width});
                workspace.reset();
                launch(out);
                t::cuda_synchronize();
                return t::from_device<std::uint16_t>(y, static_cast<std::size_t>(n) * width);
            };
            const auto got = product([&](Tensor& out) { ops::linear(input, w, out, kPolicy, workspace, nullptr); });
            if (got != product([&](Tensor& out) { ops::detail::fp8_generic_launch(input, w, out, kPolicy, &workspace, nullptr); })) {
                std::cerr << label << ": not the generic route's bits at T = " << width << '\n';
                ++failures;
            }
        }
    }
    std::cout << "callers that permit A8: " << (failures ? "FAIL" : "the generic route at every shape") << '\n';
    return failures;
}

// The shapes store BF16 only. FP32 output, which the generic route gave these problems before they were registered, stays its.
int fp32_output_keeps_the_generic_route() {
    int failures     = 0;
    constexpr int kN = 3072, kK = 3072, kWidth = 17;
    const auto host = make_fp8_weight(kN, kK, 77);
    std::vector<float> x(static_cast<std::size_t>(kK) * kWidth);
    t::fill_uniform(x, 12, -1.0F, 1.0F);
    t::round_to_bf16(x);
    const DeviceBuffer payload = t::to_device(host.payload), xd = t::to_device_bf16(x);
    const Weight w             = host.device_weight(payload.p);
    constexpr auto kPolicy     = ops::LinearPolicy::A16Only;
    DeviceArena workspace(256); // the policy needs none
    for (const int width : {1, 8, kWidth}) {
        const Tensor input(xd.p, DType::BF16, {kK, width});
        const auto product = [&](auto&& launch) {
            DeviceBuffer y(static_cast<std::size_t>(kN) * width * 4);
            Tensor out(y.p, DType::FP32, {kN, width});
            launch(out);
            t::cuda_synchronize();
            return t::from_device<std::uint32_t>(y, static_cast<std::size_t>(kN) * width);
        };
        try {
            const auto got = product([&](Tensor& out) { ops::linear(input, w, out, kPolicy, workspace, nullptr); });
            if (got == product([&](Tensor& out) { ops::detail::fp8_generic_launch(input, w, out, kPolicy, &workspace, nullptr); })) { continue; }
            std::cerr << "FP32 output: not the generic route's bits at T = " << width << '\n';
        } catch (const std::exception& e) { std::cerr << "FP32 output at T = " << width << ": " << e.what() << '\n'; }
        ++failures;
    }
    std::cout << "FP32 output: " << (failures ? "FAIL" : "the generic route") << '\n';
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_hy4_flash) {
    if (!cuda_available()) {
        return infernix::test::hy4_flash::skip_without_device();
    }
    try {
        int failures       = 0;
        std::uint32_t seed = 1101U;
        for (const auto& shape : fp8_shapes()) {
            failures += run_shape("FP8_A16 Hy4.1", ActivationCompute::A16, make_fp8_weight,
                                  {shape.first, shape.second, seed++, Comparison::Sampled, true, calls(shape.first > 100000, shape.first == 1024)});
            failures += alone_and_together(shape);
            failures += verify_workspace_envelopes(QType::FP8_E4M3FN_ROW_BF16, shape.first, shape.second);
        }
        failures += query_invariance();
        failures += a8_callers_keep_the_generic_route();
        failures += fp32_output_keeps_the_generic_route();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Hy4.1 Flash dense problems\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Hy4.1 Flash dense problems: " << error.what() << '\n';
        return 1;
    }
}
