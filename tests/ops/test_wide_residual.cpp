// Independent FP64 oracle test for NemoChonk wide-residual Ops
// (include/infernix/ops/wide_residual.h): wide_residual_read, wide_residual_write, and
// wide_residual_write_read (out-of-place and in-place aliasing) at H=3072, S=4.

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/wide_residual.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T>
T* dev_alloc(std::size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return p;
}

template <class T>
void dev_upload(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "H2D failed\n");
        std::exit(1);
    }
}

template <class T>
std::vector<T> dev_download(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "D2H failed\n");
        std::exit(1);
    }
    return out;
}

double sigmoid64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

int run_case(int H, int S, int T, std::uint32_t seed) {
    constexpr float kEps       = 1.0e-5F;
    constexpr float kMaxForget = 0.25F;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 0.5F);

    const std::size_t stream_elems = static_cast<std::size_t>(H) * S * T;
    const std::size_t tok_elems    = static_cast<std::size_t>(H) * T;

    std::vector<__nv_bfloat16> h_streams(stream_elems), h_update(tok_elems);
    std::vector<__nv_bfloat16> h_rlogit(S), h_wlogit(S), h_retlogit(S), h_weight(H);
    for (auto& v : h_streams) v = to_bf16(nd(rng));
    for (auto& v : h_update) v = to_bf16(nd(rng));
    for (auto& v : h_rlogit) v = to_bf16(nd(rng));
    for (auto& v : h_wlogit) v = to_bf16(nd(rng));
    for (auto& v : h_retlogit) v = to_bf16(nd(rng));
    for (auto& v : h_weight) v = to_bf16(0.8F + 0.3F * nd(rng));

    // 1. FP64 oracle for wide_residual_read.
    std::vector<double> rfac(S);
    for (int s = 0; s < S; ++s) {
        const float sig = static_cast<float>(sigmoid64(from_bf16(h_rlogit[s])));
        rfac[s]         = static_cast<double>(from_bf16(to_bf16(sig)));
    }
    auto oracle_read = [&](const std::vector<__nv_bfloat16>& st) {
        std::vector<double> out(tok_elems, 0.0);
        for (int t = 0; t < T; ++t) {
            std::vector<double> x(H);
            double var = 0.0;
            for (int i = 0; i < H; ++i) {
                double mix = 0.0;
                for (int s = 0; s < S; ++s) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * S + s) * H + i;
                    mix += rfac[s] * static_cast<double>(from_bf16(st[idx]));
                }
                const double xb = static_cast<double>(from_bf16(to_bf16(static_cast<float>(mix))));
                x[i]            = xb;
                var += xb * xb;
            }
            const double inv = 1.0 / std::sqrt(var / static_cast<double>(H) + static_cast<double>(kEps));
            for (int i = 0; i < H; ++i) {
                out[static_cast<std::size_t>(t) * H + i] =
                    x[i] * inv * static_cast<double>(from_bf16(h_weight[i]));
            }
        }
        return out;
    };

    const std::vector<double> ref_read = oracle_read(h_streams);

    // 2. FP64 oracle for wide_residual_write.
    std::vector<double> wfac(S), ret(S);
    for (int s = 0; s < S; ++s) {
        wfac[s] = 2.0 * sigmoid64(from_bf16(h_wlogit[s]));
        ret[s]  = 1.0 - static_cast<double>(kMaxForget) * sigmoid64(-static_cast<double>(from_bf16(h_retlogit[s])));
    }
    std::vector<double> ref_write(stream_elems, 0.0);
    std::vector<__nv_bfloat16> ref_write_bf16(stream_elems);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            for (int i = 0; i < H; ++i) {
                const std::size_t s_idx = (static_cast<std::size_t>(t) * S + s) * H + i;
                const std::size_t u_idx = static_cast<std::size_t>(t) * H + i;
                const double val = static_cast<double>(from_bf16(h_update[u_idx])) * wfac[s] +
                                   static_cast<double>(from_bf16(h_streams[s_idx])) * ret[s];
                ref_write[s_idx]      = val;
                ref_write_bf16[s_idx] = to_bf16(static_cast<float>(val));
            }
        }
    }
    const std::vector<double> ref_wr_read = oracle_read(ref_write_bf16);

    auto* d_streams   = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_update    = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_rlogit    = dev_alloc<__nv_bfloat16>(S);
    auto* d_wlogit    = dev_alloc<__nv_bfloat16>(S);
    auto* d_retlogit  = dev_alloc<__nv_bfloat16>(S);
    auto* d_weight    = dev_alloc<__nv_bfloat16>(H);
    auto* d_rout      = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_wout      = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_wout_inp  = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_wr_s      = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_wr_s_inp  = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_wr_r      = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_wr_r_inp  = dev_alloc<__nv_bfloat16>(tok_elems);

    dev_upload(d_streams, h_streams);
    dev_upload(d_update, h_update);
    dev_upload(d_rlogit, h_rlogit);
    dev_upload(d_wlogit, h_wlogit);
    dev_upload(d_retlogit, h_retlogit);
    dev_upload(d_weight, h_weight);
    dev_upload(d_wout_inp, h_streams);
    dev_upload(d_wr_s_inp, h_streams);

    Tensor ts(d_streams, DType::BF16, {H, S, T});
    Tensor tu(d_update, DType::BF16, {H, T});
    Tensor trl(d_rlogit, DType::BF16, {S});
    Tensor twl(d_wlogit, DType::BF16, {S});
    Tensor tretl(d_retlogit, DType::BF16, {S});
    Tensor tw(d_weight, DType::BF16, {H});
    Tensor trout(d_rout, DType::BF16, {H, T});
    Tensor twout(d_wout, DType::BF16, {H, S, T});
    Tensor twout_inp(d_wout_inp, DType::BF16, {H, S, T});
    Tensor twr_s(d_wr_s, DType::BF16, {H, S, T});
    Tensor twr_s_inp(d_wr_s_inp, DType::BF16, {H, S, T});
    Tensor twr_r(d_wr_r, DType::BF16, {H, T});
    Tensor twr_r_inp(d_wr_r_inp, DType::BF16, {H, T});

    infernix::ops::wide_residual_read(ts, trl, tw, kEps, S, trout, nullptr);
    infernix::ops::wide_residual_write(ts, tu, twl, tretl, kMaxForget, S, twout, nullptr);
    infernix::ops::wide_residual_write(twout_inp, tu, twl, tretl, kMaxForget, S, twout_inp, nullptr);
    infernix::ops::wide_residual_write_read(ts, tu, twl, tretl, kMaxForget, trl, tw, kEps, S, twr_s,
                                            twr_r, nullptr);
    infernix::ops::wide_residual_write_read(twr_s_inp, tu, twl, tretl, kMaxForget, trl, tw, kEps, S,
                                            twr_s_inp, twr_r_inp, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (wide_residual)\n");
        return 1;
    }

    auto rel_rms_of = [](const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
        double se = 0.0, sr = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = static_cast<double>(from_bf16(got[i])) - ref[i];
            se += d * d;
            sr += ref[i] * ref[i];
        }
        return std::sqrt(se / std::max(sr, 1e-30));
    };

    auto g_rout      = dev_download(d_rout, tok_elems);
    auto g_wout      = dev_download(d_wout, stream_elems);
    auto g_wout_inp  = dev_download(d_wout_inp, stream_elems);
    auto g_wr_s      = dev_download(d_wr_s, stream_elems);
    auto g_wr_s_inp  = dev_download(d_wr_s_inp, stream_elems);
    auto g_wr_r      = dev_download(d_wr_r, tok_elems);
    auto g_wr_r_inp  = dev_download(d_wr_r_inp, tok_elems);

    const double rms_r   = rel_rms_of(g_rout, ref_read);
    const double rms_w   = rel_rms_of(g_wout, ref_write);
    const double rms_wrs = rel_rms_of(g_wr_s, ref_write);
    const double rms_wrr = rel_rms_of(g_wr_r, ref_wr_read);
    const bool alias_ok =
        (std::memcmp(g_wout.data(), g_wout_inp.data(), stream_elems * 2) == 0) &&
        (std::memcmp(g_wr_s.data(), g_wr_s_inp.data(), stream_elems * 2) == 0) &&
        (std::memcmp(g_wr_r.data(), g_wr_r_inp.data(), tok_elems * 2) == 0);

    std::printf("wide_residual H=%d S=%d T=%d: read=%.3e write=%.3e wr_s=%.3e wr_r=%.3e alias=%d\n",
                H, S, T, rms_r, rms_w, rms_wrs, rms_wrr, alias_ok ? 1 : 0);

    cudaFree(d_streams); cudaFree(d_update); cudaFree(d_rlogit); cudaFree(d_wlogit);
    cudaFree(d_retlogit); cudaFree(d_weight); cudaFree(d_rout); cudaFree(d_wout);
    cudaFree(d_wout_inp); cudaFree(d_wr_s); cudaFree(d_wr_s_inp); cudaFree(d_wr_r);
    cudaFree(d_wr_r_inp);

    if (!alias_ok || rms_r > 5e-3 || rms_w > 5e-3 || rms_wrs > 5e-3 || rms_wrr > 5e-3) {
        std::fprintf(stderr, "FAIL: wide_residual H=%d S=%d T=%d\n", H, S, T);
        return 1;
    }
    return 0;
}

int run_fused_and_fp8_case(int S, int T, std::uint32_t seed) {
    constexpr int H            = 3072;
    constexpr float kEps       = 1.0e-5F;
    constexpr float kMaxForget = 0.25F;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 0.5F);

    const std::size_t stream_elems = static_cast<std::size_t>(H) * S * T;
    const std::size_t tok_elems    = static_cast<std::size_t>(H) * T;

    std::vector<__nv_bfloat16> h_emb(tok_elems), h_update1(tok_elems), h_update2(tok_elems);
    std::vector<__nv_bfloat16> h_rl1(S), h_rl2(S), h_wl(S), h_retl(S), h_w1(H), h_w2(H);
    for (auto& v : h_emb) v = to_bf16(nd(rng));
    for (auto& v : h_update1) v = to_bf16(nd(rng));
    for (auto& v : h_update2) v = to_bf16(nd(rng));
    for (auto& v : h_rl1) v = to_bf16(nd(rng));
    for (auto& v : h_rl2) v = to_bf16(nd(rng));
    for (auto& v : h_wl) v = to_bf16(nd(rng));
    for (auto& v : h_retl) v = to_bf16(nd(rng));
    for (auto& v : h_w1) v = to_bf16(0.8F + 0.3F * nd(rng));
    for (auto& v : h_w2) v = to_bf16(0.8F + 0.3F * nd(rng));

    auto* d_emb      = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_u1       = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_u2       = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_rl1      = dev_alloc<__nv_bfloat16>(S);
    auto* d_rl2      = dev_alloc<__nv_bfloat16>(S);
    auto* d_wl       = dev_alloc<__nv_bfloat16>(S);
    auto* d_retl     = dev_alloc<__nv_bfloat16>(S);
    auto* d_w1       = dev_alloc<__nv_bfloat16>(H);
    auto* d_w2       = dev_alloc<__nv_bfloat16>(H);
    auto* d_ref_s    = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_ref_r1   = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_ref_r2   = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_f_s      = dev_alloc<__nv_bfloat16>(stream_elems);
    auto* d_f_r1     = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_f_r2     = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_f_final  = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_i8_s     = dev_alloc<std::int8_t>(stream_elems);
    auto* d_i8_sc    = dev_alloc<float>(static_cast<std::size_t>(24) * S * T);
    auto* d_i8_r1    = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_i8_r2    = dev_alloc<__nv_bfloat16>(tok_elems);
    auto* d_i8_fin   = dev_alloc<__nv_bfloat16>(tok_elems);

    dev_upload(d_emb, h_emb);
    dev_upload(d_u1, h_update1);
    dev_upload(d_u2, h_update2);
    dev_upload(d_rl1, h_rl1);
    dev_upload(d_rl2, h_rl2);
    dev_upload(d_wl, h_wl);
    dev_upload(d_retl, h_retl);
    dev_upload(d_w1, h_w1);
    dev_upload(d_w2, h_w2);

    Tensor temb(d_emb, DType::BF16, {H, T});
    Tensor tu1(d_u1, DType::BF16, {H, T});
    Tensor tu2(d_u2, DType::BF16, {H, T});
    Tensor trl1(d_rl1, DType::BF16, {S});
    Tensor trl2(d_rl2, DType::BF16, {S});
    Tensor twl(d_wl, DType::BF16, {S});
    Tensor tretl(d_retl, DType::BF16, {S});
    Tensor tw1(d_w1, DType::BF16, {H});
    Tensor tw2(d_w2, DType::BF16, {H});
    Tensor tref_s(d_ref_s, DType::BF16, {H, S, T});
    Tensor tref_r1(d_ref_r1, DType::BF16, {H, T});
    Tensor tref_r2(d_ref_r2, DType::BF16, {H, T});
    Tensor tf_s(d_f_s, DType::BF16, {H, S, T});
    Tensor tf_r1(d_f_r1, DType::BF16, {H, T});
    Tensor tf_r2(d_f_r2, DType::BF16, {H, T});
    Tensor tf_fin(d_f_final, DType::BF16, {H, T});
    Tensor ti8_s(d_i8_s, DType::I8, {H, S, T});
    Tensor ti8_sc(d_i8_sc, DType::FP32, {24, S, T});
    Tensor ti8_r1(d_i8_r1, DType::BF16, {H, T});
    Tensor ti8_r2(d_i8_r2, DType::BF16, {H, T});
    Tensor ti8_fin(d_i8_fin, DType::BF16, {H, T});

    // 1. Reference unfused expand + read1 + read2.
    for (int s = 0; s < S; ++s) {
        cudaMemcpy2D(d_ref_s + static_cast<std::size_t>(s) * H,
                     static_cast<std::size_t>(H * S) * 2, d_emb, static_cast<std::size_t>(H) * 2,
                     static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(T),
                     cudaMemcpyDeviceToDevice);
    }
    infernix::ops::wide_residual_read(tref_s, trl1, tw1, kEps, S, tref_r1, nullptr);
    infernix::ops::wide_residual_read(tref_s, trl2, tw2, kEps, S, tref_r2, nullptr);

    // Fused BF16 expand_read2 and per-128-group INT8 expand_read2 (exact layer-0 reads!).
    infernix::ops::wide_residual_expand_read2(temb, trl1, tw1, &trl2, &tw2, kEps, S, tf_s, tf_r1,
                                              &tf_r2, nullptr);
    infernix::ops::wide_residual_expand_read2_i8(temb, trl1, tw1, &trl2, &tw2, kEps, S, ti8_s,
                                                 ti8_sc, ti8_r1, &ti8_r2, nullptr);
    cudaDeviceSynchronize();

    auto g_ref_s  = dev_download(d_ref_s, stream_elems);
    auto g_ref_r1 = dev_download(d_ref_r1, tok_elems);
    auto g_ref_r2 = dev_download(d_ref_r2, tok_elems);
    auto g_f_s    = dev_download(d_f_s, stream_elems);
    auto g_f_r1   = dev_download(d_f_r1, tok_elems);
    auto g_f_r2   = dev_download(d_f_r2, tok_elems);
    auto g_p_r1   = dev_download(d_i8_r1, tok_elems);
    auto g_p_r2   = dev_download(d_i8_r2, tok_elems);

    const bool exp_exact =
        (std::memcmp(g_ref_s.data(), g_f_s.data(), stream_elems * 2) == 0) &&
        (std::memcmp(g_ref_r1.data(), g_f_r1.data(), tok_elems * 2) == 0) &&
        (std::memcmp(g_ref_r2.data(), g_f_r2.data(), tok_elems * 2) == 0) &&
        (std::memcmp(g_ref_r1.data(), g_p_r1.data(), tok_elems * 2) == 0) &&
        (std::memcmp(g_ref_r2.data(), g_p_r2.data(), tok_elems * 2) == 0);

    // 2. Write1 + read1 + read2 (in-place) followed by final write2 + readout (no stream write).
    infernix::ops::wide_residual_write(tref_s, tu1, twl, tretl, kMaxForget, S, tref_s, nullptr);
    infernix::ops::wide_residual_read(tref_s, trl1, tw1, kEps, S, tref_r1, nullptr);
    infernix::ops::wide_residual_read(tref_s, trl2, tw2, kEps, S, tref_r2, nullptr);

    infernix::ops::wide_residual_write_read2(tf_s, tu1, twl, tretl, kMaxForget, trl1, tw1, &trl2,
                                             &tw2, kEps, S, &tf_s, tf_r1, &tf_r2, nullptr);
    infernix::ops::wide_residual_write_read2_i8(ti8_s, ti8_sc, tu1, twl, tretl, kMaxForget, trl1,
                                                tw1, &trl2, &tw2, kEps, S, &ti8_s, &ti8_sc, ti8_r1,
                                                &ti8_r2, nullptr);
    cudaDeviceSynchronize();

    g_ref_s  = dev_download(d_ref_s, stream_elems);
    g_ref_r1 = dev_download(d_ref_r1, tok_elems);
    g_ref_r2 = dev_download(d_ref_r2, tok_elems);
    g_f_s    = dev_download(d_f_s, stream_elems);
    g_f_r1   = dev_download(d_f_r1, tok_elems);
    g_f_r2   = dev_download(d_f_r2, tok_elems);
    g_p_r1   = dev_download(d_i8_r1, tok_elems);
    g_p_r2   = dev_download(d_i8_r2, tok_elems);

    const bool wr2_exact =
        (std::memcmp(g_ref_s.data(), g_f_s.data(), stream_elems * 2) == 0) &&
        (std::memcmp(g_ref_r1.data(), g_f_r1.data(), tok_elems * 2) == 0) &&
        (std::memcmp(g_ref_r2.data(), g_f_r2.data(), tok_elems * 2) == 0);

    // Final readout (streams_out == nullptr) must leave d_f_s untouched and match unfused readout!
    infernix::ops::wide_residual_write(tref_s, tu2, twl, tretl, kMaxForget, S, tref_s, nullptr);
    infernix::ops::wide_residual_read(tref_s, trl1, tw1, kEps, S, tref_r1, nullptr);
    infernix::ops::wide_residual_write_read2(tf_s, tu2, twl, tretl, kMaxForget, trl1, tw1, nullptr,
                                             nullptr, kEps, S, nullptr, tf_fin, nullptr, nullptr);
    infernix::ops::wide_residual_write_read2_i8(ti8_s, ti8_sc, tu2, twl, tretl, kMaxForget, trl1,
                                                tw1, nullptr, nullptr, kEps, S, nullptr, nullptr,
                                                ti8_fin, nullptr, nullptr);
    cudaDeviceSynchronize();

    auto g_ref_fin = dev_download(d_ref_r1, tok_elems);
    auto g_f_fin   = dev_download(d_f_final, tok_elems);
    auto g_p_fin   = dev_download(d_i8_fin, tok_elems);
    auto g_f_s_after = dev_download(d_f_s, stream_elems);

    const bool fin_exact =
        (std::memcmp(g_ref_fin.data(), g_f_fin.data(), tok_elems * 2) == 0) &&
        (std::memcmp(g_f_s.data(), g_f_s_after.data(), stream_elems * 2) == 0);

    auto rel_rms_bf16 = [](const std::vector<__nv_bfloat16>& got,
                           const std::vector<__nv_bfloat16>& ref) {
        double se = 0.0, sr = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double r = static_cast<double>(from_bf16(ref[i]));
            const double d = static_cast<double>(from_bf16(got[i])) - r;
            se += d * d;
            sr += r * r;
        }
        return std::sqrt(se / std::max(sr, 1e-30));
    };

    const double i8_rms_r1  = rel_rms_bf16(g_p_r1, g_ref_r1);
    const double i8_rms_r2  = rel_rms_bf16(g_p_r2, g_ref_r2);
    const double i8_rms_fin = rel_rms_bf16(g_p_fin, g_ref_fin);
    std::printf(
        "wide_residual_fused_i8 S=%d T=%d: exp_exact=%d wr2_exact=%d fin_exact=%d "
        "i8_r1=%.3e i8_r2=%.3e i8_fin=%.3e\n",
        S, T, exp_exact ? 1 : 0, wr2_exact ? 1 : 0, fin_exact ? 1 : 0, i8_rms_r1, i8_rms_r2,
        i8_rms_fin);

    cudaFree(d_emb); cudaFree(d_u1); cudaFree(d_u2); cudaFree(d_rl1); cudaFree(d_rl2);
    cudaFree(d_wl); cudaFree(d_retl); cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_ref_s);
    cudaFree(d_ref_r1); cudaFree(d_ref_r2); cudaFree(d_f_s); cudaFree(d_f_r1); cudaFree(d_f_r2);
    cudaFree(d_f_final); cudaFree(d_i8_s); cudaFree(d_i8_sc); cudaFree(d_i8_r1);
    cudaFree(d_i8_r2); cudaFree(d_i8_fin);

    if (!exp_exact || !wr2_exact || !fin_exact || i8_rms_r1 > 1e-2 || i8_rms_r2 > 1e-2 ||
        i8_rms_fin > 1.2e-2) {
        std::fprintf(stderr, "FAIL: wide_residual_fused_i8 S=%d T=%d\n", S, T);
        return 1;
    }
    return 0;
}

} // namespace

INFERNIX_OP_TEST(wide_residual) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    for (const int T : {1, 5, 64, 131}) {
        if (run_case(3072, 4, T, static_cast<std::uint32_t>(300 + T)) != 0) return 1;
    }
    for (const int T : {1, 8, 128, 1024}) {
        if (run_fused_and_fp8_case(3, T, static_cast<std::uint32_t>(700 + T)) != 0) return 1;
    }
    // Also exercise general (non-3072) fallback path.
    if (run_case(512, 4, 17, 999) != 0) return 1;
    std::printf("PASS: test_wide_residual\n");
    return 0;
}

