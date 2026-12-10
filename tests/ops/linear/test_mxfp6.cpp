// MXFP6 (mxfp6_e3m2_g32_e8m0 and mxfp6_e2m3_g32_e8m0 in g32_scale_rows16_v1) Linear & fused op tests:
// - Pipelined exact A16 MMA (T >= 1) and native sm_121a mxf8f6f4 A8 MMA (T > 32, K % 128 == 0)
//   verified against an independent FP64 oracle across Qwen4 dense shapes and K-tail boundary shapes.
// - K % 128 != 0 fallback under AllowA8 / LinearRoutes::Mxfp6A8.
// - Extreme UE8M0 scale words (MIN_SCALE_WORD = 5 -> 2^-126 normal BF16, MAX_SCALE_WORD = 250 -> 1.75*2^127).
// - Bit-for-bit column invariance under BOTH A16Only and A16ColumnInvariant across all schedule seams.
// - Fused ops::linear_swiglu (MXFP6 + Qwen4-35B Q8) and ops::gdn_input_proj (bit-exact to linear).
// - FP32 output support, workspace capacity envelopes (0 bytes under A16Only), and weight validation.

#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear_swiglu.h"
#include "ops/dirty_shared_memory.h"
#include "ops/linear/linear_test_common.h"
#include "ops/linear/mxfp6/mxfp6_format.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test::linear;

constexpr std::pair<int, int> kQwen4Shapes[] = {
    {12288, 2048},
    {2048, 4096},
    {1024, 2048},
    {2048, 512},
};

constexpr std::pair<int, int> kTailShapes[] = {
    {16, 32},
    {64, 96},
    {80, 160},
    {80, 640},
};

int test_a16_oracle(std::string_view label, WeightGenerator generator, std::uint32_t base_seed) {
    int failures       = 0;
    std::uint32_t seed = base_seed;
    for (const auto& [n, k] : kQwen4Shapes) {
        std::vector<Invocation> calls;
        for (int t : {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 63, 64, 65, 128, 257}) {
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
        }
        for (int t : {1, 4, 17, 65}) { calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true}); }
        for (int t : {1, 17, 65}) { calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant}); }
        calls.push_back({1, CallForm::A16Convenience});
        failures += run_shape(label, ActivationCompute::A16, generator,
                              {n, k, seed++, Comparison::Sampled, true, calls});
    }
    for (const auto& [n, k] : kTailShapes) {
        std::vector<Invocation> calls;
        for (int t : {1, 2, 4, 8, 16, 17, 33, 64, 65}) {
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
        }
        // K % 128 != 0 with AllowA8 or LinearRoutes::Mxfp6A8 falls back cleanly to exact A16 MMA.
        if (k % 128 != 0) {
            calls.push_back({33, CallForm::Policy, ops::LinearPolicy::AllowA8});
            calls.push_back({65, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Mxfp6A8});
        }
        failures += run_shape(label, ActivationCompute::A16, generator,
                              {n, k, seed++, Comparison::Full, true, calls});
    }
    return failures;
}

int test_a8_native_mma_oracle(std::string_view label, WeightGenerator generator, std::uint32_t base_seed) {
    int failures       = 0;
    std::uint32_t seed = base_seed;
    for (const auto& [n, k] : kQwen4Shapes) {
        std::vector<Invocation> calls;
        for (int t : {33, 63, 64, 65, 128, 257, 512}) {
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Mxfp6A8});
        }
        calls.push_back({65, CallForm::Policy, ops::LinearPolicy::A16Only, true, ops::LinearRoutes::Mxfp6A8});
        calls.push_back({128, CallForm::Policy, ops::LinearPolicy::A8Only});
        failures += run_shape(label, ActivationCompute::A8, generator,
                              {n, k, seed++, Comparison::Sampled, true, calls});
    }
    return failures;
}

int test_column_invariance_and_fp32_output() {
    int failures = 0;
    for (const auto& [label, generator] : {
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E3M2", make_mxfp6_e3m2_weight},
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E2M3", make_mxfp6_e2m3_weight},
         }) {
        const int n = 128, k = 256, columns = 73;
        auto host           = generator(n, k, 7101U);
        std::uint32_t state = 0x12345678U;
        const auto next     = [&state] { return state = state * 1664525U + 1013904223U; };
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * columns);
        for (auto& bits : activation) {
            const std::uint32_t r = next();
            bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((107U + (r >> 8) % 25U) << 7) | (r & 0x7FU));
        }
        DeviceBuffer d_w(host.payload.size()), d_x(activation.size() * 2);
        d_w.copy_from_host(host.payload.data(), d_w.bytes);
        d_x.copy_from_host(activation.data(), d_x.bytes);
        const Weight w = host.device_weight(d_w.p);

        // Single-column baseline under A16Only
        std::vector<std::uint16_t> alone(static_cast<std::size_t>(n) * columns);
        DeviceBuffer d_y16(static_cast<std::size_t>(n) * columns * 2);
        DeviceArena arena(4ULL << 20);
        for (int col = 0; col < columns; ++col) {
            Tensor in(static_cast<std::uint16_t*>(d_x.p) + static_cast<std::size_t>(col) * k, DType::BF16, {k, 1});
            Tensor out(d_y16.p, DType::BF16, {n, 1});
            ops::linear(in, w, out, ops::LinearPolicy::A16Only, arena, nullptr);
            infernix::test::cuda_check(
                cudaMemcpy(alone.data() + static_cast<std::size_t>(col) * n, d_y16.p, n * 2, cudaMemcpyDeviceToHost),
                "copy single col");
        }
        // Verify bit-for-bit column invariance across all schedule seams (T <= 16, 17..64, > 64) under
        // BOTH A16Only and A16ColumnInvariant (and A16ColumnInvariant when Mxfp6A8 flag is set).
        for (const auto& [pol, route] : {
                 std::pair{ops::LinearPolicy::A16Only, ops::LinearRoutes::Exact},
                 std::pair{ops::LinearPolicy::A16ColumnInvariant, ops::LinearRoutes::Exact},
                 std::pair{ops::LinearPolicy::A16ColumnInvariant, ops::LinearRoutes::Mxfp6A8},
             }) {
            for (int t : {1, 2, 4, 8, 16, 17, 32, 33, 64, 65, 73}) {
                Tensor in(d_x.p, DType::BF16, {k, t});
                Tensor out(d_y16.p, DType::BF16, {n, t});
                ops::linear(in, w, out, pol, arena, nullptr, route);
                std::vector<std::uint16_t> batched(static_cast<std::size_t>(n) * t);
                d_y16.copy_to_host(batched.data(), batched.size() * 2);
                for (std::size_t i = 0; i < batched.size(); ++i) {
                    if (batched[i] != alone[i]) {
                        std::cerr << label << " column invariance mismatch at T=" << t << " elem=" << i << '\n';
                        ++failures;
                        break;
                    }
                }
            }
        }

        // FP32 output check across narrow A16 (T=1), medium A16 (T=33), wide A16 (T=65), and A8 MMA (T=65)
        const std::vector<float> ref_w = infernix::test::quantized_weight::materialize_rows_fp32(host, [&] {
            std::vector<std::int32_t> idx(n);
            for (int i = 0; i < n; ++i) idx[i] = i;
            return idx;
        }());
        std::vector<float> ref_x(static_cast<std::size_t>(k) * 65);
        for (std::size_t i = 0; i < ref_x.size(); ++i) ref_x[i] = test::bf16_to_f32(activation[i]);
        std::vector<double> ref_out(static_cast<std::size_t>(n) * 65);
        cpu_linear_gemm_fp64(ref_w.data(), ref_x.data(), ref_out.data(), n, k, 65);

        DeviceBuffer d_y32(static_cast<std::size_t>(n) * 65 * 4);
        for (const auto& [t, pol, route, ac] : {
                 std::tuple{1, ops::LinearPolicy::A16Only, ops::LinearRoutes::Exact, ActivationCompute::A16},
                 std::tuple{33, ops::LinearPolicy::A16Only, ops::LinearRoutes::Exact, ActivationCompute::A16},
                 std::tuple{65, ops::LinearPolicy::A16Only, ops::LinearRoutes::Exact, ActivationCompute::A16},
                 std::tuple{65, ops::LinearPolicy::AllowA8, ops::LinearRoutes::Exact, ActivationCompute::A16},
                 std::tuple{65, ops::LinearPolicy::A16Only, ops::LinearRoutes::Mxfp6A8, ActivationCompute::A8},
             }) {
            Tensor in(d_x.p, DType::BF16, {k, t});
            Tensor out(d_y32.p, DType::FP32, {n, t});
            ops::linear(in, w, out, pol, arena, nullptr, route);
            std::vector<float> got(static_cast<std::size_t>(n) * t);
            d_y32.copy_to_host(got.data(), got.size() * 4);
            std::vector<double> got_d(got.begin(), got.end());
            std::span<const double> ref_slice(ref_out.data(), got.size());
            const test::ReductionCriterion crit = ac == ActivationCompute::A16
                                                    ? test::ReductionCriterion{1e-4, 1e-4, 1e-3}
                                                    : test::ReductionCriterion{0.04, 1.0 / 256.0, 0.06};
            failures += verify_reduction(std::string(label) + " FP32 T=" + std::to_string(t), got_d, ref_slice, crit);
        }
    }
    return failures;
}

int test_extreme_scales_and_fused_ops() {
    int failures = 0;
    DeviceArena arena(16ULL << 20);

    // 1. Extreme UE8M0 scale words: word = 5 (2^-122) and word = 250 (2^123) across T = 1, 17, 65.
    for (const auto& [label, generator] : {
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E3M2", make_mxfp6_e3m2_weight},
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E2M3", make_mxfp6_e2m3_weight},
         }) {
        for (const auto& [scale_word, x_bf16] : {
                 std::pair<std::uint8_t, std::uint16_t>{5U, 0x7B80U},   // scale 2^-122, x = 2^120 -> w*x ~ O(1)
                 std::pair<std::uint8_t, std::uint16_t>{250U, 0x0100U}, // scale 2^123,  x = 2^-125 -> w*x ~ O(1)
             }) {
            const int n = 32, k = 128, max_t = 65;
            auto host = generator(n, k, 8801U + scale_word);
            std::fill(host.payload.begin() + static_cast<std::ptrdiff_t>(host.scale_plane_offset), host.payload.end(),
                      scale_word);
            std::vector<std::uint16_t> act(static_cast<std::size_t>(k) * max_t, x_bf16);
            DeviceBuffer d_w(host.payload.size()), d_x(act.size() * 2), d_y(static_cast<std::size_t>(n) * max_t * 2);
            d_w.copy_from_host(host.payload.data(), d_w.bytes);
            d_x.copy_from_host(act.data(), d_x.bytes);
            const Weight w = host.device_weight(d_w.p);

            const std::vector<float> ref_w = infernix::test::quantized_weight::materialize_rows_fp32(host, [&] {
                std::vector<std::int32_t> idx(n);
                for (int i = 0; i < n; ++i) idx[i] = i;
                return idx;
            }());
            std::vector<float> ref_x(act.size(), test::bf16_to_f32(x_bf16));
            std::vector<double> ref_out(static_cast<std::size_t>(n) * max_t);
            cpu_linear_gemm_fp64(ref_w.data(), ref_x.data(), ref_out.data(), n, k, max_t);

            for (int t : {1, 17, 65}) {
                Tensor in(d_x.p, DType::BF16, {k, t});
                Tensor out(d_y.p, DType::BF16, {n, t});
                ops::linear(in, w, out, ops::LinearPolicy::A16Only, arena, nullptr);
                std::vector<std::uint16_t> got_bf16(static_cast<std::size_t>(n) * t);
                d_y.copy_to_host(got_bf16.data(), got_bf16.size() * 2);
                std::vector<double> got_d(got_bf16.size());
                for (std::size_t i = 0; i < got_bf16.size(); ++i) got_d[i] = test::bf16_to_f32(got_bf16[i]);
                failures += verify_reduction(
                    std::string(label) + " extreme scale=" + std::to_string(scale_word) + " T=" + std::to_string(t),
                    got_d, std::span<const double>(ref_out.data(), got_d.size()),
                    test::ReductionCriterion{5e-3, 1e-4, 1e-2});
            }
        }
    }

    // 2. Fused ops::linear_swiglu ([1024, 2048] -> [512]) for MXFP6_E2M3 + Q8_G32_FP16, including column invariance.
    for (const auto& [label, generator, check_inv] : {
             std::tuple<std::string_view, WeightGenerator, bool>{"MXFP6_E2M3 SwiGLU", make_mxfp6_e2m3_weight, true},
             std::tuple<std::string_view, WeightGenerator, bool>{"Q8_35B SwiGLU", make_q8_g32_fp16_weight, true},
         }) {
        const int n = 1024, half_n = 512, k = 2048, max_t = 65;
        auto host           = generator(n, k, 9101U);
        std::uint32_t state = 0x55AA1234U;
        const auto next     = [&state] { return state = state * 1664525U + 1013904223U; };
        std::vector<std::uint16_t> act(static_cast<std::size_t>(k) * max_t);
        for (auto& bits : act) {
            const std::uint32_t r = next();
            bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((120U + (r >> 8) % 8U) << 7) | (r & 0x7FU));
        }
        DeviceBuffer d_w(host.payload.size()), d_x(act.size() * 2), d_out(static_cast<std::size_t>(half_n) * max_t * 2);
        d_w.copy_from_host(host.payload.data(), d_w.bytes);
        d_x.copy_from_host(act.data(), d_x.bytes);
        const Weight w = host.device_weight(d_w.p);

        const std::vector<float> ref_w = infernix::test::quantized_weight::materialize_rows_fp32(host, [&] {
            std::vector<std::int32_t> idx(n);
            for (int i = 0; i < n; ++i) idx[i] = i;
            return idx;
        }());
        std::vector<float> ref_x(act.size());
        for (std::size_t i = 0; i < act.size(); ++i) ref_x[i] = test::bf16_to_f32(act[i]);
        std::vector<double> lin_out(static_cast<std::size_t>(n) * max_t);
        cpu_linear_gemm_fp64(ref_w.data(), ref_x.data(), lin_out.data(), n, k, max_t);
        std::vector<double> ref_swiglu(static_cast<std::size_t>(half_n) * max_t);
        for (int t = 0; t < max_t; ++t) {
            for (int r = 0; r < half_n; ++r) {
                const double g = lin_out[static_cast<std::size_t>(t) * n + r];
                const double u = lin_out[static_cast<std::size_t>(t) * n + half_n + r];
                ref_swiglu[static_cast<std::size_t>(t) * half_n + r] = (g / (1.0 + std::exp(-g))) * u;
            }
        }

        std::vector<std::uint16_t> col0_t1(half_n);
        for (int t : {1, 16, 17, 65}) {
            Tensor in(d_x.p, DType::BF16, {k, t});
            Tensor out(d_out.p, DType::BF16, {half_n, t});
            ops::linear_swiglu(in, w, out, ops::LinearPolicy::A16Only, arena, nullptr);
            std::vector<std::uint16_t> got_bf16(static_cast<std::size_t>(half_n) * t);
            d_out.copy_to_host(got_bf16.data(), got_bf16.size() * 2);
            if (t == 1) { std::copy_n(got_bf16.begin(), half_n, col0_t1.begin()); }
            if (check_inv && !std::equal(col0_t1.begin(), col0_t1.end(), got_bf16.begin())) {
                std::cerr << label << " column 0 changed between T=1 and T=" << t << '\n';
                ++failures;
            }
            std::vector<double> got_d(got_bf16.size());
            for (std::size_t i = 0; i < got_bf16.size(); ++i) got_d[i] = test::bf16_to_f32(got_bf16[i]);
            failures += verify_reduction(std::string(label) + " T=" + std::to_string(t), got_d,
                                         std::span<const double>(ref_swiglu.data(), got_d.size()),
                                         test::ReductionCriterion{6e-3, 1e-4, 2e-2});
        }
    }

    // 3. Fused ops::gdn_input_proj ([12288, 2048] -> [8192] + [4096]) bit-identity to ops::linear.
    {
        const int n = 12288, qkv_n = 8192, z_n = 4096, k = 2048, max_t = 65;
        auto host           = make_mxfp6_e2m3_weight(n, k, 9501U);
        std::uint32_t state = 0x778899AAU;
        const auto next     = [&state] { return state = state * 1664525U + 1013904223U; };
        std::vector<std::uint16_t> act(static_cast<std::size_t>(k) * max_t);
        for (auto& bits : act) {
            const std::uint32_t r = next();
            bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((120U + (r >> 8) % 8U) << 7) | (r & 0x7FU));
        }
        DeviceBuffer d_w(host.payload.size()), d_x(act.size() * 2);
        DeviceBuffer d_full(static_cast<std::size_t>(n) * max_t * 2);
        DeviceBuffer d_qkv(static_cast<std::size_t>(qkv_n) * max_t * 2);
        DeviceBuffer d_z(static_cast<std::size_t>(z_n) * max_t * 2);
        d_w.copy_from_host(host.payload.data(), d_w.bytes);
        d_x.copy_from_host(act.data(), d_x.bytes);
        const Weight w = host.device_weight(d_w.p);

        for (int t : {1, 16, 17, 65}) {
            Tensor in(d_x.p, DType::BF16, {k, t});
            Tensor full_out(d_full.p, DType::BF16, {n, t});
            Tensor qkv_out(d_qkv.p, DType::BF16, {qkv_n, t});
            Tensor z_out(d_z.p, DType::BF16, {z_n, t});
            ops::linear(in, w, full_out, ops::LinearPolicy::A16Only, arena, nullptr);
            ops::gdn_input_proj(in, w, qkv_out, z_out, ops::LinearPolicy::A16Only, arena, nullptr);

            std::vector<std::uint16_t> h_full(static_cast<std::size_t>(n) * t);
            std::vector<std::uint16_t> h_qkv(static_cast<std::size_t>(qkv_n) * t);
            std::vector<std::uint16_t> h_z(static_cast<std::size_t>(z_n) * t);
            d_full.copy_to_host(h_full.data(), h_full.size() * 2);
            d_qkv.copy_to_host(h_qkv.data(), h_qkv.size() * 2);
            d_z.copy_to_host(h_z.data(), h_z.size() * 2);
            for (int col = 0; col < t; ++col) {
                if (!std::equal(h_qkv.begin() + static_cast<std::ptrdiff_t>(col) * qkv_n,
                                h_qkv.begin() + static_cast<std::ptrdiff_t>(col + 1) * qkv_n,
                                h_full.begin() + static_cast<std::ptrdiff_t>(col) * n) ||
                    !std::equal(h_z.begin() + static_cast<std::ptrdiff_t>(col) * z_n,
                                h_z.begin() + static_cast<std::ptrdiff_t>(col + 1) * z_n,
                                h_full.begin() + static_cast<std::ptrdiff_t>(col) * n + qkv_n)) {
                    std::cerr << "MXFP6 gdn_input_proj mismatch vs linear at T=" << t << " col=" << col << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }

    return failures;
}

int test_gdn_conv_snapshot_and_fast_decode() {
    int failures = 0;

    // 1. Hardware-F2FP SIMT GEMV decode fast path (LinearRoutes::Q8SlicedK, T=1..4) against FP64 oracle.
    for (const auto& [label, generator] : {
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E3M2 GEMV", make_mxfp6_e3m2_weight},
             std::pair<std::string_view, WeightGenerator>{"MXFP6_E2M3 GEMV", make_mxfp6_e2m3_weight},
         }) {
        for (const auto& [n, k] : {std::pair{2048, 4096}, std::pair{2048, 512}}) {
            auto host           = generator(n, k, 9601U + static_cast<unsigned>(n + k));
            std::uint32_t state = 0x13579BDFU;
            const auto next     = [&state] { return state = state * 1664525U + 1013904223U; };
            constexpr int kMaxT = 4;
            std::vector<std::uint16_t> act(static_cast<std::size_t>(k) * kMaxT);
            for (auto& bits : act) {
                const std::uint32_t r = next();
                bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((120U + (r >> 8) % 8U) << 7) | (r & 0x7FU));
            }
            DeviceBuffer d_w(host.payload.size()), d_x(act.size() * 2),
                d_out(static_cast<std::size_t>(n) * kMaxT * 2);
            d_w.copy_from_host(host.payload.data(), d_w.bytes);
            d_x.copy_from_host(act.data(), d_x.bytes);
            const Weight w = host.device_weight(d_w.p);
            const std::vector<float> ref_w = infernix::test::quantized_weight::materialize_rows_fp32(host, [&] {
                std::vector<std::int32_t> idx(n);
                for (int i = 0; i < n; ++i) idx[i] = i;
                return idx;
            }());
            std::vector<float> ref_x(act.size());
            for (std::size_t i = 0; i < act.size(); ++i) ref_x[i] = test::bf16_to_f32(act[i]);
            std::vector<double> ref_out(static_cast<std::size_t>(n) * kMaxT);
            cpu_linear_gemm_fp64(ref_w.data(), ref_x.data(), ref_out.data(), n, k, kMaxT);
            WorkspaceArena arena(1 << 20);
            for (int t : {1, 2, 4}) {
                Tensor in(d_x.p, DType::BF16, {k, t});
                Tensor out(d_out.p, DType::BF16, {n, t});
                ops::linear(in, w, out, ops::LinearPolicy::A16Only, arena, nullptr, ops::LinearRoutes::Q8SlicedK);
                std::vector<std::uint16_t> got_bf16(static_cast<std::size_t>(n) * t);
                d_out.copy_to_host(got_bf16.data(), got_bf16.size() * 2);
                std::vector<double> got_d(got_bf16.size());
                for (std::size_t i = 0; i < got_bf16.size(); ++i) got_d[i] = test::bf16_to_f32(got_bf16[i]);
                failures += verify_reduction(
                    std::string(label) + " [" + std::to_string(n) + "," + std::to_string(k) + "] T=" +
                        std::to_string(t),
                    got_d, std::span<const double>(ref_out.data(), got_d.size()),
                    test::ReductionCriterion{5e-3, 1e-4, 1e-2});
            }
        }
    }

    // 2. ops::gdn_input_proj_conv_snapshot across MXFP6 [12288,2048], [16384,2560], and Qwen4-35B Q8 [12288,2048]
    //    for B = 1, 2, 4, 8, testing both distinct and in-place state slots and Exact vs Q8SlicedK routes.
    struct ConvCase {
        std::string_view label;
        WeightGenerator generator;
        int k;
        int val_rows;
        int z_rows;
    };
    for (const ConvCase& cfg : {
             ConvCase{"MXFP6_E2M3 conv [12288,2048]", make_mxfp6_e2m3_weight, 2048, 4096, 4096},
             ConvCase{"MXFP6_E3M2 conv [16384,2560]", make_mxfp6_e3m2_weight, 2560, 6144, 6144},
             ConvCase{"Q8_35B conv [12288,2048]", make_q8_g32_fp16_weight, 2048, 4096, 4096},
         }) {
        constexpr int kQRows = 2048, kKRows = 2048, kSlots = 16;
        const int c_rows     = kQRows + kKRows + cfg.val_rows;
        const int n          = c_rows + cfg.z_rows;
        auto host            = cfg.generator(n, cfg.k, 9701U + static_cast<unsigned>(cfg.k));
        std::uint32_t state  = 0x2468ACE0U;
        const auto next      = [&state] { return state = state * 1664525U + 1013904223U; };
        const auto rand_bf16 = [&](std::size_t count) {
            std::vector<std::uint16_t> out(count);
            for (auto& bits : out) {
                const std::uint32_t r = next();
                bits = static_cast<std::uint16_t>(((r >> 31) << 15) | ((120U + (r >> 8) % 8U) << 7) | (r & 0x7FU));
            }
            return out;
        };
        const std::vector<std::uint16_t> act = rand_bf16(static_cast<std::size_t>(cfg.k) * 8);
        const std::vector<std::uint16_t> cw  = rand_bf16(static_cast<std::size_t>(c_rows) * 4);
        const std::vector<std::uint16_t> st0 = rand_bf16(static_cast<std::size_t>(c_rows) * 3 * kSlots);

        const std::vector<float> ref_w = infernix::test::quantized_weight::materialize_rows_fp32(host, [&] {
            std::vector<std::int32_t> idx(n);
            for (int i = 0; i < n; ++i) idx[i] = i;
            return idx;
        }());
        std::vector<float> ref_x(act.size());
        for (std::size_t i = 0; i < act.size(); ++i) ref_x[i] = test::bf16_to_f32(act[i]);
        std::vector<double> lin_ref(static_cast<std::size_t>(n) * 8);
        cpu_linear_gemm_fp64(ref_w.data(), ref_x.data(), lin_ref.data(), n, cfg.k, 8);

        DeviceBuffer d_w(host.payload.size()), d_x(act.size() * 2), d_cw(cw.size() * 2), d_st(st0.size() * 2);
        DeviceBuffer d_q(static_cast<std::size_t>(kQRows) * 8 * 2), d_k(static_cast<std::size_t>(kKRows) * 8 * 2);
        DeviceBuffer d_v(static_cast<std::size_t>(cfg.val_rows) * 8 * 2),
            d_z(static_cast<std::size_t>(cfg.z_rows) * 8 * 2);
        DeviceBuffer d_init(8 * sizeof(std::int32_t)), d_snap(8 * sizeof(std::int32_t));
        d_w.copy_from_host(host.payload.data(), d_w.bytes);
        d_x.copy_from_host(act.data(), d_x.bytes);
        d_cw.copy_from_host(cw.data(), d_cw.bytes);
        const Weight w = host.device_weight(d_w.p);
        WorkspaceArena arena(1 << 20);

        for (const ops::LinearRoutes route : {ops::LinearRoutes::Exact, ops::LinearRoutes::Q8SlicedK}) {
            for (const bool inplace : {false, true}) {
                for (const int b : {1, 2, 4, 8}) {
                    d_st.copy_from_host(st0.data(), d_st.bytes);
                    std::vector<std::int32_t> init_slots(b), snap_slots(b);
                    for (int i = 0; i < b; ++i) {
                        init_slots[i] = i;
                        snap_slots[i] = inplace ? i : (i + 8);
                    }
                    d_init.copy_from_host(init_slots.data(), static_cast<std::size_t>(b) * sizeof(std::int32_t));
                    d_snap.copy_from_host(snap_slots.data(), static_cast<std::size_t>(b) * sizeof(std::int32_t));

                    Tensor tx(d_x.p, DType::BF16, {cfg.k, 1, b}), tcw(d_cw.p, DType::BF16, {c_rows, 4});
                    Tensor tst(d_st.p, DType::BF16, {c_rows, 3, kSlots});
                    Tensor ti(d_init.p, DType::I32, {b}), ts(d_snap.p, DType::I32, {b});
                    Tensor tq(d_q.p, DType::BF16, {kQRows, 1, b}), tk(d_k.p, DType::BF16, {kKRows, 1, b});
                    Tensor tv(d_v.p, DType::BF16, {cfg.val_rows, 1, b}), tz(d_z.p, DType::BF16, {cfg.z_rows, 1, b});
                    ops::gdn_input_proj_conv_snapshot(tx, w, tcw, tst, ti, ts, tq, tk, tv, tz, route, nullptr,
                                                      &arena);

                    std::vector<std::uint16_t> hq(static_cast<std::size_t>(kQRows) * b),
                        hk(static_cast<std::size_t>(kKRows) * b), hv(static_cast<std::size_t>(cfg.val_rows) * b),
                        hz(static_cast<std::size_t>(cfg.z_rows) * b), hst(st0.size());
                    d_q.copy_to_host(hq.data(), hq.size() * 2);
                    d_k.copy_to_host(hk.data(), hk.size() * 2);
                    d_v.copy_to_host(hv.data(), hv.size() * 2);
                    d_z.copy_to_host(hz.data(), hz.size() * 2);
                    d_st.copy_to_host(hst.data(), hst.size() * 2);

                    std::vector<double> ref_z(static_cast<std::size_t>(cfg.z_rows) * b),
                        got_z(static_cast<std::size_t>(cfg.z_rows) * b);
                    std::vector<double> ref_conv(static_cast<std::size_t>(c_rows) * b),
                        got_conv(static_cast<std::size_t>(c_rows) * b);
                    for (int seq = 0; seq < b; ++seq) {
                        for (int r = 0; r < cfg.z_rows; ++r) {
                            ref_z[static_cast<std::size_t>(seq) * cfg.z_rows + r] =
                                lin_ref[static_cast<std::size_t>(seq) * n + c_rows + r];
                            got_z[static_cast<std::size_t>(seq) * cfg.z_rows + r] =
                                test::bf16_to_f32(hz[static_cast<std::size_t>(seq) * cfg.z_rows + r]);
                        }
                        const std::size_t s0 = static_cast<std::size_t>(init_slots[seq]) * 3 * c_rows;
                        const std::size_t s1 = static_cast<std::size_t>(snap_slots[seq]) * 3 * c_rows;
                        for (int r = 0; r < c_rows; ++r) {
                            const double p_val = lin_ref[static_cast<std::size_t>(seq) * n + r];
                            double conv        = 0.0;
                            for (int tap = 0; tap < 3; ++tap) {
                                conv += static_cast<double>(test::bf16_to_f32(cw[static_cast<std::size_t>(tap) * c_rows + r])) *
                                        static_cast<double>(test::bf16_to_f32(st0[s0 + static_cast<std::size_t>(tap) * c_rows + r]));
                            }
                            conv += static_cast<double>(test::bf16_to_f32(cw[static_cast<std::size_t>(3) * c_rows + r])) * p_val;
                            ref_conv[static_cast<std::size_t>(seq) * c_rows + r] = conv / (1.0 + std::exp(-conv));
                            const std::uint16_t raw =
                                (r < kQRows)
                                    ? hq[static_cast<std::size_t>(seq) * kQRows + r]
                                    : (r < kQRows + kKRows
                                           ? hk[static_cast<std::size_t>(seq) * kKRows + (r - kQRows)]
                                           : hv[static_cast<std::size_t>(seq) * cfg.val_rows + (r - kQRows - kKRows)]);
                            got_conv[static_cast<std::size_t>(seq) * c_rows + r] = test::bf16_to_f32(raw);
                            if (hst[s1 + r] != st0[s0 + c_rows + r] || hst[s1 + c_rows + r] != st0[s0 + 2 * c_rows + r]) {
                                std::cerr << cfg.label << " conv snapshot history shift mismatch seq=" << seq
                                          << " r=" << r << '\n';
                                ++failures;
                                break;
                            }
                        }
                    }
                    const std::string tag = std::string(cfg.label) + " B=" + std::to_string(b) +
                                            (inplace ? " inplace" : " distinct") +
                                            (route == ops::LinearRoutes::Q8SlicedK ? " fast" : " exact");
                    failures += verify_reduction(tag + " z", got_z, ref_z, test::ReductionCriterion{5e-3, 1e-4, 1e-2});
                    failures += verify_reduction(tag + " conv", got_conv, ref_conv,
                                                 test::ReductionCriterion{6e-3, 1e-4, 2e-2});
                }
            }
        }
    }
    return failures;
}

int test_validation_and_workspace() {
    int failures = 0;
    for (const QType qtype : {QType::MXFP6_E3M2_G32_E8M0, QType::MXFP6_E2M3_G32_E8M0}) {
        for (const auto& [n, k] : kQwen4Shapes) {
            failures += verify_workspace_envelopes(qtype, n, k);
            // A16ColumnInvariant and narrow intervals <= 64 reserve 0 bytes; wide intervals cover Mxfp6A8.
            if (ops::linear_workspace_capacity_bytes(qtype, n, k, ops::LinearPolicy::A16ColumnInvariant, 1, 4096) != 0 ||
                ops::linear_workspace_capacity_bytes(qtype, n, k, ops::LinearPolicy::A16Only, 1, 64) != 0) {
                std::cerr << "expected 0 workspace bytes for MXFP6 A16ColumnInvariant or T<=64\n";
                ++failures;
            }
            if (ops::linear_workspace_capacity_bytes(qtype, n, k, ops::LinearPolicy::A16Only, 1, 4096) == 0) {
                std::cerr << "expected nonzero workspace bytes covering LinearRoutes::Mxfp6A8 at T=4096\n";
                ++failures;
            }
        }
        auto bad = make_mxfp6_e3m2_weight(64, 128, 99U);
        bad.weight.qtype = qtype;
        bad.weight.group = 64;
        bool threw       = false;
        try {
            (void)ops::detail::validate_mxfp6_weight(bad.weight, "test");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            std::cerr << "expected validate_mxfp6_weight to reject group != 32\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_mxfp6) {
    if (!cuda_available()) {
        std::cout << "SKIP: no CUDA device available\n";
        return 77;
    }
    try {
        test::dirty_shared_memory(0x5A5A5A5AU, nullptr);
        int failures = 0;
        failures += test_a16_oracle("MXFP6_E3M2 A16", make_mxfp6_e3m2_weight, 4101U);
        failures += test_a16_oracle("MXFP6_E2M3 A16", make_mxfp6_e2m3_weight, 4201U);
        failures += test_a8_native_mma_oracle("MXFP6_E3M2 A8", make_mxfp6_e3m2_weight, 4301U);
        failures += test_a8_native_mma_oracle("MXFP6_E2M3 A8", make_mxfp6_e2m3_weight, 4401U);
        failures += test_column_invariance_and_fp32_output();
        failures += test_extreme_scales_and_fused_ops();
        failures += test_gdn_conv_snapshot_and_fast_decode();
        failures += test_validation_and_workspace();
        if (failures != 0) {
            std::cerr << "FAILED: " << failures << " checks\n";
            return 1;
        }
        std::cout << "PASS: MXFP6 (e3m2 + e2m3) pipelined A16, native sm_121a mxf8f6f4 A8, fused SwiGLU/GDN, extreme scales, column invariance, and workspace envelopes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "UNEXPECTED ERROR: " << error.what() << '\n';
        return 1;
    }
}
