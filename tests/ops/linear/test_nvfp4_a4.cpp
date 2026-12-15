#include "ops/op_family.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/linear/linear_test_common.h"

#include <cmath>
#include <cstdlib>
#include <vector>
#include <exception>
#include <iostream>

namespace {

using namespace infernix;
using namespace infernix::test::linear;

int run_nvfp4_a4() {
    std::vector<Invocation> invocations;
    for (int t :
         {1,   2,   3,   4,   5,   7,   8,   16,  17,  63,  64,   65,   95,   96,   97,   127, 128,
          129, 191, 192, 193, 383, 384, 385, 511, 512, 513, 1023, 1024, 1025, 1280, 1500, 2048}) {
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4});
    }
    for (int t : {63, 97, 193, 385, 1023, 1024})
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    int failures = 0;
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {14336, 5120, 719U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {16384, 5120, 721U, Comparison::Sampled, true, invocations});
    // These calls regenerate A4 codes/scales on graph replay and cover complete and partial tiles.
    const std::vector<Invocation> n34816_full{
        {1, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {4, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {8, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {32, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {33, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {65, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {128, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
    };
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {34816, 5120, 722U, Comparison::Full, true, n34816_full});
    auto n34816_invocations = invocations;
    for (int t : {31, 32, 33, 34, 255, 256, 257, 511, 512, 513, 767, 768, 769})
        n34816_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {34816, 5120, 722U, Comparison::Sampled, false, n34816_invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {5120, 6144, 723U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {5120, 17408, 725U, Comparison::Sampled, true, invocations});
    // Two-term row-scaled A4 TMA route (Nvfp4A4Pair) on Qwen3.8-Flash-Next W4Dense shapes. The
    // widths below 65 are the bands the 2026-11-01 retune admitted the pair to (gates at 33, 48
    // and 56), so they are covered against the oracle at the widths the shape table now selects
    // it at, not only where it ran before.
    const std::vector<Invocation> pair_invocations{
        {33, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {34, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {48, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {56, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {64, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {65, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {96, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {127, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {128, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    for (auto [n, k, seed] : {std::tuple{16384, 2560, 731U}, std::tuple{13952, 2560, 733U},
                              std::tuple{12800, 2560, 739U}, std::tuple{10240, 2560, 743U},
                              std::tuple{6144, 2560, 751U}, std::tuple{2560, 6144, 757U},
                              std::tuple{2560, 2560, 761U}, std::tuple{2048, 2560, 769U},
                              std::tuple{5120, 6144, 787U}, std::tuple{5120, 17408, 797U},
                              std::tuple{14336, 5120, 809U}, std::tuple{16384, 5120, 811U},
                              std::tuple{34816, 5120, 821U}}) {
        failures += run_shape("NVFP4_A4_PAIR", ActivationCompute::A4, make_nvfp4_weight,
                              {n, k, seed, Comparison::Sampled, true, pair_invocations});
    }
    // Single-term A4 on the dense shapes that register it (GB10, 2026-10-31). Their uses_a4 admits
    // the ladder from T = 33 (K = 2560) / T = 17 ([2560, 6144]), so the widths on both sides of
    // every route boundary are covered: below it the public route runs the A16 table.
    std::vector<Invocation> dense_a4_invocations;
    for (int t : {1,   16,  17,  32,  33,  34,  64,  128, 129, 192, 256, 257, 384, 512, 513, 1024,
                  2048}) {
        dense_a4_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4});
    }
    for (int t : {33, 129, 257, 513, 1024}) {
        dense_a4_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    }
    for (auto [n, k, seed] :
         {std::tuple{16384, 2560, 823U}, std::tuple{13952, 2560, 827U},
          std::tuple{12800, 2560, 829U}, std::tuple{10240, 2560, 839U},
          std::tuple{6144, 2560, 853U}, std::tuple{2560, 6144, 857U},
          std::tuple{2560, 2560, 859U}, std::tuple{2048, 2560, 863U},
          std::tuple{512, 2560, 877U}, std::tuple{128, 2560, 881U}}) {
        failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                              {n, k, seed, Comparison::Sampled, true, dense_a4_invocations});
    }
    const std::vector<Invocation> rht16_pair_invocations{
        {33, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {52, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {65, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {128, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    const std::vector<Invocation> rht16_a4_invocations{
        {1, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {17, CallForm::Policy, ops::LinearPolicy::AllowA4},
        {33, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA4},
        {129, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {256, CallForm::Policy, ops::LinearPolicy::AllowA4},
        {512, CallForm::Policy, ops::LinearPolicy::AllowA4},
    };
    for (auto [n, k, seed] : {std::tuple{16384, 2560, 883U}, std::tuple{2560, 6144, 887U}}) {
        failures += run_shape("NVFP4_RHT16_A4_PAIR", ActivationCompute::A4, make_nvfp4_rht16_weight,
                              {n, k, seed, Comparison::Sampled, true, rht16_pair_invocations});
        failures += run_shape("NVFP4_RHT16_A4", ActivationCompute::A4, make_nvfp4_rht16_weight,
                              {n, k, seed + 100U, Comparison::Sampled, true, rht16_a4_invocations});
    }
    const std::vector<Invocation> qwen4_pair_invocations{
        {65, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {128, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    const std::vector<Invocation> qwen4_rht16_pair_invocations{
        {1, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Exact},
        {65, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {128, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    for (auto [n, k, seed] : {std::tuple{12288, 2048, 822U}, std::tuple{2048, 4096, 824U}}) {
        failures += run_shape("NVFP4_QWEN4_A4_PAIR", ActivationCompute::A4, make_nvfp4_weight,
                              {n, k, seed, Comparison::Sampled, true, qwen4_pair_invocations});
        failures +=
            run_shape("NVFP4_QWEN4_RHT16_PAIR", ActivationCompute::A4, make_nvfp4_rht16_weight,
                      {n, k, seed + 69U, Comparison::Sampled, true, qwen4_rht16_pair_invocations});
    }
    const std::vector<Invocation> n1024_pair{
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    const std::vector<Invocation> n1024_rht16_pair{
        {1, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Exact},
        {129, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {256, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
        {512, CallForm::Policy, ops::LinearPolicy::A16Only, false, ops::LinearRoutes::Nvfp4A4Pair},
    };
    failures += run_shape("NVFP4_QWEN4_A4_PAIR", ActivationCompute::A4, make_nvfp4_weight,
                          {1024, 2048, 826U, Comparison::Sampled, true, n1024_pair});
    failures += run_shape("NVFP4_QWEN4_RHT16_PAIR", ActivationCompute::A4, make_nvfp4_rht16_weight,
                          {1024, 2048, 895U, Comparison::Sampled, true, n1024_rht16_pair});
    {
        // Consumer-fused GDN gated_rmsnorm + 1-term row-scaled NVFP4 TMA parity check on [2048, 4096].
        DeviceContext ctx;
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        const std::int32_t N = 2048, K = 4096, D = 128, H = K / D;
        auto packed_plain = make_nvfp4_weight(N, K, 911U);
        auto packed_rht16 = make_nvfp4_rht16_weight(N, K, 912U);
        std::vector<float> nw(D);
        infernix::test::fill_uniform(nw, 913U, 0.25F, 1.5F);
        infernix::test::round_to_bf16(nw);
        DeviceBuffer nw_buf = infernix::test::to_device_bf16(nw);
        Tensor nw_t(nw_buf.p, DType::BF16, {D});

        if (ops::linear_gated_rmsnorm_supported(packed_plain.weight, nw_t, D,
                                                ops::LinearPolicy::A16Only,
                                                ops::LinearRoutes::Nvfp4A4Pair, 255)) {
            std::cerr << "linear_gated_rmsnorm_supported should reject columns < 256\n";
            ++failures;
        }
        for (const auto& [label, w_ptr] :
             {std::pair{"plain", &packed_plain.weight}, std::pair{"rht16", &packed_rht16.weight}}) {
            for (const std::int32_t T : {256, 513}) {
                for (const ops::RmsGate gate : {ops::RmsGate::Silu, ops::RmsGate::Sigmoid}) {
                    if (!ops::linear_gated_rmsnorm_supported(
                            *w_ptr, nw_t, D, ops::LinearPolicy::A16Only,
                            ops::LinearRoutes::Nvfp4A4Pair, T)) {
                        continue; // Active when INFERNIX_PREFILL_NVFP4_A4_TERMS=1.
                    }
                    std::vector<float> hx(static_cast<std::size_t>(K) * T);
                    std::vector<float> hz(static_cast<std::size_t>(K) * T);
                    infernix::test::fill_uniform(hx, 920U + T, -2.0F, 2.0F);
                    infernix::test::fill_uniform(hz, 930U + T, -2.0F, 2.0F);
                    infernix::test::round_to_bf16(hx);
                    infernix::test::round_to_bf16(hz);
                    DeviceBuffer dx = infernix::test::to_device_bf16(hx);
                    DeviceBuffer dz = infernix::test::to_device_bf16(hz);
                    DeviceBuffer dnormed(static_cast<std::size_t>(K) * T * 2ULL);
                    DeviceBuffer dref(static_cast<std::size_t>(N) * T * 2ULL);
                    DeviceBuffer dfused(static_cast<std::size_t>(N) * T * 2ULL);
                    DeviceBuffer dwork(ops::linear_workspace_capacity_bytes(
                        QType::NVFP4, N, K, ops::LinearPolicy::A16Only, T, T));
                    WorkspaceArena work(DeviceSpan{dwork.p, dwork.bytes});

                    Tensor tx(dx.p, DType::BF16, {K, T});
                    Tensor tz(dz.p, DType::BF16, {K, T});
                    Tensor tnorm_x(dx.p, DType::BF16, {D, H * T});
                    Tensor tnorm_z(dz.p, DType::BF16, {D, H * T});
                    Tensor tnorm_out(dnormed.p, DType::BF16, {D, H * T});
                    Tensor tnorm_flat(dnormed.p, DType::BF16, {K, T});
                    Tensor tref(dref.p, DType::BF16, {N, T});
                    Tensor tfused(dfused.p, DType::BF16, {N, T});

                    ops::gated_rmsnorm(tnorm_x, nw_t, tnorm_z, gate, 1.0e-6F, tnorm_out,
                                       DeviceExecutionView{ctx.stream, sm_count});
                    ops::linear(tnorm_flat, *w_ptr, tref, ops::LinearPolicy::A16Only, work,
                                ctx.stream, ops::LinearRoutes::Nvfp4A4Pair);
                    ops::linear_gated_rmsnorm(tx, tz, nw_t, D, gate, 1.0e-6F, *w_ptr, tfused,
                                              ops::LinearPolicy::A16Only, work, ctx.stream,
                                              ops::LinearRoutes::Nvfp4A4Pair);
                    ctx.synchronize();

                    const auto ref_f = infernix::test::from_device_bf16(
                        dref, static_cast<std::size_t>(N) * T);
                    const auto got_f = infernix::test::from_device_bf16(
                        dfused, static_cast<std::size_t>(N) * T);
                    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
                    for (std::size_t i = 0; i < ref_f.size(); ++i) {
                        if (!std::isfinite(got_f[i]) || !std::isfinite(ref_f[i])) {
                            std::cerr << "linear_gated_rmsnorm non-finite output\n";
                            ++failures;
                            break;
                        }
                        const double diff = static_cast<double>(got_f[i]) - ref_f[i];
                        err2 += diff * diff;
                        ref2 += static_cast<double>(ref_f[i]) * ref_f[i];
                        max_abs = std::max(max_abs, std::abs(diff));
                    }
                    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
                    if (rel_l2 > 0.02) {
                        std::cerr << "linear_gated_rmsnorm mismatch (" << label << ", T=" << T
                                  << "): rel_l2=" << rel_l2 << " max_abs=" << max_abs << '\n';
                        ++failures;
                    }
                }
            }
        }
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_nvfp4_a4) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = run_nvfp4_a4();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A4 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A4 Linear: " << error.what() << '\n';
        return 1;
    }
}
