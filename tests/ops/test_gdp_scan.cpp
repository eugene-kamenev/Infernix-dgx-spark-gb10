// Independent FP64 oracle test for native V=64, K=128 Gated DeltaProduct (gdp_scan).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/gdp_scan.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
using infernix::ops::GdpScanConfig;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T>
T* dev_alloc(std::size_t count) {
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return ptr;
}

template <class T>
void dev_upload(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "H2D failed\n");
        std::exit(1);
    }
}

template <class T>
std::vector<T> dev_download(const T* src, std::size_t count) {
    std::vector<T> out(count);
    if (cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "D2H failed\n");
        std::exit(1);
    }
    return out;
}

double softplus64(double x) {
    if (x > 20.0) return x;
    return std::log1p(std::exp(x));
}

void run_case(int tokens, int kept, bool has_lb) {
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));
    const float lb       = -4.0F;

    GdpScanConfig cfg;
    cfg.heads                 = kHeads;
    cfg.key_dim               = kK;
    cfg.value_dim             = kV;
    cfg.householder           = kH;
    cfg.decay_lower_bound     = lb;
    cfg.has_decay_lower_bound = has_lb;
    cfg.q_scale               = q_scale;

    std::mt19937 rng(42 + tokens * 13 + kept);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kK) * kHeads * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kK) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kV) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_a(static_cast<std::size_t>(kHeads) * tokens);
    std::vector<__nv_bfloat16> h_b(static_cast<std::size_t>(kHeads) * kH * tokens);
    std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
    std::vector<float> h_s0(static_cast<std::size_t>(kK) * kV * kHeads);

    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_a) x = to_bf16(nd(rng));
    for (auto& x : h_b) x = to_bf16(nd(rng));
    for (auto& x : h_alog) x = to_bf16(-1.5F + 0.2F * nd(rng));
    for (auto& x : h_dt) x = to_bf16(0.5F * nd(rng));
    for (auto& x : h_s0) x = nd(rng) * 0.2F;

    // Independent FP64 oracle.
    std::vector<double> ref_s(h_s0.begin(), h_s0.end());
    std::vector<double> ref_s_kept;
    std::vector<double> ref_out(static_cast<std::size_t>(kV) * kHeads * tokens, 0.0);

    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            const double x = static_cast<double>(from_bf16(h_a[t * kHeads + h])) +
                             static_cast<double>(from_bf16(h_dt[h]));
            double g = -std::exp(static_cast<double>(from_bf16(h_alog[h]))) * softplus64(x);
            if (has_lb && g < static_cast<double>(lb)) g = static_cast<double>(lb);
            const double decay = std::exp(g);

            for (int v = 0; v < kV; ++v) {
                double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                for (int i = 0; i < kK; ++i) srow[i] *= decay;
            }
            for (int j = 0; j < kH; ++j) {
                const int hv = t * kHeads * kH + h * kH + j;
                double kvec[kK];
                double ss = 0.0;
                for (int i = 0; i < kK; ++i) {
                    const double val = static_cast<double>(from_bf16(h_k[hv * kK + i]));
                    kvec[i] = val;
                    ss += val * val;
                }
                const double inv = 1.0 / std::sqrt(ss + 1.0e-6);
                for (int i = 0; i < kK; ++i) kvec[i] *= inv;
                const double beta =
                    1.0 / (1.0 + std::exp(-static_cast<double>(from_bf16(h_b[hv]))));
                for (int v = 0; v < kV; ++v) {
                    double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                    double dot = 0.0;
                    for (int i = 0; i < kK; ++i) dot += srow[i] * kvec[i];
                    const double vt = static_cast<double>(from_bf16(h_v[hv * kV + v]));
                    const double delta = beta * (vt - dot);
                    for (int i = 0; i < kK; ++i) srow[i] += delta * kvec[i];
                }
            }
            double qvec[kK];
            double qss = 0.0;
            for (int i = 0; i < kK; ++i) {
                const double val = static_cast<double>(from_bf16(h_q[(t * kHeads + h) * kK + i]));
                qvec[i] = val;
                qss += val * val;
            }
            const double qinv = 1.0 / std::sqrt(qss + 1.0e-6);
            for (int i = 0; i < kK; ++i) qvec[i] *= qinv;
            for (int v = 0; v < kV; ++v) {
                const double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                double od = 0.0;
                for (int i = 0; i < kK; ++i) od += srow[i] * qvec[i];
                ref_out[(t * kHeads + h) * kV + v] = od * static_cast<double>(q_scale);
            }
        }
        if (t + 1 == kept) { ref_s_kept = ref_s; }
    }

    auto* d_q     = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k     = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v     = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_a     = dev_alloc<__nv_bfloat16>(h_a.size());
    auto* d_b     = dev_alloc<__nv_bfloat16>(h_b.size());
    auto* d_alog  = dev_alloc<__nv_bfloat16>(h_alog.size());
    auto* d_dt    = dev_alloc<__nv_bfloat16>(h_dt.size());
    auto* d_s0    = dev_alloc<float>(h_s0.size());
    auto* d_s1    = dev_alloc<float>(h_s0.size());
    auto* d_s_rep = dev_alloc<float>(h_s0.size());
    auto* d_qn    = dev_alloc<float>(h_q.size());
    auto* d_kn    = dev_alloc<float>(h_k.size());
    auto* d_decay = dev_alloc<float>(h_a.size());
    auto* d_beta  = dev_alloc<float>(h_b.size());
    auto* d_out   = dev_alloc<__nv_bfloat16>(ref_out.size());
    auto* d_ptrs  = dev_alloc<std::uint64_t>(1);

    dev_upload(d_q, h_q);
    dev_upload(d_k, h_k);
    dev_upload(d_v, h_v);
    dev_upload(d_a, h_a);
    dev_upload(d_b, h_b);
    dev_upload(d_alog, h_alog);
    dev_upload(d_dt, h_dt);
    dev_upload(d_s0, h_s0);
    dev_upload(d_s_rep, h_s0);
    std::vector<std::uint64_t> ptr_vec{reinterpret_cast<std::uint64_t>(d_s_rep)};
    dev_upload(d_ptrs, ptr_vec);

    Tensor qc(d_q, DType::BF16, {kK, kHeads, tokens});
    Tensor kc(d_k, DType::BF16, {kK, kHeads * kH, tokens});
    Tensor vc(d_v, DType::BF16, {kV, kHeads * kH, tokens});
    Tensor ta(d_a, DType::BF16, {kHeads, tokens});
    Tensor tb(d_b, DType::BF16, {kHeads * kH, tokens});
    Tensor talog(d_alog, DType::BF16, {kHeads});
    Tensor tdt(d_dt, DType::BF16, {kHeads});
    Tensor tqn(d_qn, DType::FP32, {kK, kHeads, tokens});
    Tensor tkn(d_kn, DType::FP32, {kK, kHeads * kH, tokens});
    Tensor tdecay(d_decay, DType::FP32, {kHeads, tokens});
    Tensor tbeta(d_beta, DType::FP32, {kHeads * kH, tokens});
    Tensor ts0(d_s0, DType::FP32, {kK, kV, kHeads});
    Tensor ts1(d_s1, DType::FP32, {kK, kV, kHeads});
    Tensor tout(d_out, DType::BF16, {kV, kHeads, tokens});

    infernix::ops::gdp_prepare_native(cfg, qc, kc, ta, tb, talog, tdt, tqn, tkn, tdecay, tbeta);
    infernix::ops::gdp_scan_native(cfg, tqn, tkn, vc, tdecay, tbeta, ts0, ts1, &tout);
    infernix::ops::gdp_commit_multilayer(cfg, 1, kept, tokens, d_kn, d_v, d_decay, d_beta, d_ptrs);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed\n");
        std::exit(1);
    }

    auto got_out = dev_download(d_out, ref_out.size());
    auto got_s1  = dev_download(d_s1, ref_s.size());
    auto got_rep = dev_download(d_s_rep, ref_s.size());

    double max_out_err = 0.0;
    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        const double e = std::abs(static_cast<double>(from_bf16(got_out[i])) - ref_out[i]);
        if (e > max_out_err) max_out_err = e;
    }
    double max_s_err = 0.0;
    for (std::size_t i = 0; i < ref_s.size(); ++i) {
        const double e = std::abs(static_cast<double>(got_s1[i]) - ref_s[i]);
        if (e > max_s_err) max_s_err = e;
    }
    double max_rep_err = 0.0;
    for (std::size_t i = 0; i < ref_s_kept.size(); ++i) {
        const double e = std::abs(static_cast<double>(got_rep[i]) - ref_s_kept[i]);
        if (e > max_rep_err) max_rep_err = e;
    }

    std::printf("T=%d kept=%d lb=%d  max_out_err=%.3e  max_s_err=%.3e  max_rep_err=%.3e\n", tokens,
                kept, has_lb ? 1 : 0, max_out_err, max_s_err, max_rep_err);
    if (max_out_err > 5.0e-3 || max_s_err > 1.0e-5 || max_rep_err > 1.0e-5) {
        std::fprintf(stderr, "FAIL\n");
        std::exit(1);
    }

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_alog);
    cudaFree(d_dt);
    cudaFree(d_s0);
    cudaFree(d_s1);
    cudaFree(d_s_rep);
    cudaFree(d_qn);
    cudaFree(d_kn);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_out);
    cudaFree(d_ptrs);
}

void run_wy48_fused_case(int tokens, bool has_lb) {
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));
    const float lb       = -4.0F;

    GdpScanConfig cfg;
    cfg.heads                 = kHeads;
    cfg.key_dim               = kK;
    cfg.value_dim             = kV;
    cfg.householder           = kH;
    cfg.decay_lower_bound     = lb;
    cfg.has_decay_lower_bound = has_lb;
    cfg.q_scale               = q_scale;

    std::mt19937 rng(1001 + tokens * 7 + (has_lb ? 1 : 0));
    std::normal_distribution<float> nd(0.0F, 0.30F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kK) * kHeads * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kK) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kV) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_a(static_cast<std::size_t>(kHeads) * tokens);
    std::vector<__nv_bfloat16> h_b(static_cast<std::size_t>(kHeads) * kH * tokens);
    std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
    std::vector<float> h_s0(static_cast<std::size_t>(kK) * kV * kHeads);

    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_a) x = to_bf16(nd(rng));
    for (auto& x : h_b) x = to_bf16(nd(rng));
    for (auto& x : h_alog) x = to_bf16(-1.5F + 0.2F * nd(rng));
    for (auto& x : h_dt) x = to_bf16(0.5F * nd(rng));
    for (auto& x : h_s0) x = nd(rng) * 0.2F;

    auto* d_q       = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k       = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v       = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_a       = dev_alloc<__nv_bfloat16>(h_a.size());
    auto* d_b       = dev_alloc<__nv_bfloat16>(h_b.size());
    auto* d_alog    = dev_alloc<__nv_bfloat16>(h_alog.size());
    auto* d_dt      = dev_alloc<__nv_bfloat16>(h_dt.size());
    auto* d_s0      = dev_alloc<float>(h_s0.size());
    auto* d_s_ref   = dev_alloc<float>(h_s0.size());
    auto* d_s_fused = dev_alloc<float>(h_s0.size());
    auto* d_qn      = dev_alloc<float>(h_q.size());
    auto* d_kn      = dev_alloc<float>(h_k.size());
    auto* d_decay   = dev_alloc<float>(h_a.size());
    auto* d_beta    = dev_alloc<float>(h_b.size());
    auto* d_o_ref   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tokens);
    auto* d_o_fused = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tokens);

    dev_upload(d_q, h_q);
    dev_upload(d_k, h_k);
    dev_upload(d_v, h_v);
    dev_upload(d_a, h_a);
    dev_upload(d_b, h_b);
    dev_upload(d_alog, h_alog);
    dev_upload(d_dt, h_dt);
    dev_upload(d_s0, h_s0);

    Tensor qc(d_q, DType::BF16, {kK, kHeads, tokens});
    Tensor kc(d_k, DType::BF16, {kK, kHeads * kH, tokens});
    Tensor vc(d_v, DType::BF16, {kV, kHeads * kH, tokens});
    Tensor ta(d_a, DType::BF16, {kHeads, tokens});
    Tensor tb(d_b, DType::BF16, {kHeads * kH, tokens});
    Tensor talog(d_alog, DType::BF16, {kHeads});
    Tensor tdt(d_dt, DType::BF16, {kHeads});
    Tensor tqn(d_qn, DType::FP32, {kK, kHeads, tokens});
    Tensor tkn(d_kn, DType::FP32, {kK, kHeads * kH, tokens});
    Tensor tdecay(d_decay, DType::FP32, {kHeads, tokens});
    Tensor tbeta(d_beta, DType::FP32, {kHeads * kH, tokens});
    Tensor ts0(d_s0, DType::FP32, {kK, kV, kHeads});
    Tensor ts_ref(d_s_ref, DType::FP32, {kK, kV, kHeads});
    Tensor ts_fused(d_s_fused, DType::FP32, {kK, kV, kHeads});
    Tensor to_ref(d_o_ref, DType::BF16, {kV, kHeads, tokens});
    Tensor to_fused(d_o_fused, DType::BF16, {kV, kHeads, tokens});

    infernix::DeviceArena arena(64ULL << 20);
    // Exact FP32 reference (workspace = nullptr) vs fused BF16 WY-48 Tensor Core prefill.
    infernix::ops::gdp_prepare_native(cfg, qc, kc, ta, tb, talog, tdt, tqn, tkn, tdecay, tbeta);
    infernix::ops::gdp_scan_native(cfg, tqn, tkn, vc, tdecay, tbeta, ts0, ts_ref, &to_ref, nullptr,
                                   nullptr);
    infernix::ops::gdp_prefill_fused_native(cfg, qc, kc, vc, ta, tb, talog, tdt, ts0, ts_fused,
                                            to_fused, arena, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (wy48_fused)\n");
        std::exit(1);
    }

    auto o_ref   = dev_download(d_o_ref, static_cast<std::size_t>(kV) * kHeads * tokens);
    auto o_fused = dev_download(d_o_fused, static_cast<std::size_t>(kV) * kHeads * tokens);
    auto s_ref   = dev_download(d_s_ref, h_s0.size());
    auto s_fused = dev_download(d_s_fused, h_s0.size());

    double max_o = 0.0, sq_err = 0.0, sq_ref = 0.0, max_s = 0.0;
    for (std::size_t i = 0; i < o_ref.size(); ++i) {
        const double r = static_cast<double>(from_bf16(o_ref[i]));
        const double g = static_cast<double>(from_bf16(o_fused[i]));
        const double d = g - r;
        max_o = std::max(max_o, std::abs(d));
        sq_err += d * d;
        sq_ref += r * r;
    }
    for (std::size_t i = 0; i < s_ref.size(); ++i) {
        max_s = std::max(max_s, std::abs(static_cast<double>(s_fused[i]) - static_cast<double>(s_ref[i])));
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("wy48_fused T=%d lb=%d  rel_rms=%.3e  max_out_err=%.3e  max_s_err=%.3e\n", tokens,
                has_lb ? 1 : 0, rel_rms, max_o, max_s);
    if (rel_rms > 1.5e-2 || max_o > 3.0e-2 || max_s > 3.0e-2 || !std::isfinite(rel_rms)) {
        std::fprintf(stderr, "FAIL: wy48_fused\n");
        std::exit(1);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_s0); cudaFree(d_s_ref); cudaFree(d_s_fused);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_decay); cudaFree(d_beta);
    cudaFree(d_o_ref); cudaFree(d_o_fused);
}

void run_batched_lanes_case(int lanes, int tokens_per_lane) {
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    constexpr int kWidth = 3072; // q_width
    constexpr int kTaps  = 4;
    const int total_toks = lanes * tokens_per_lane;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));

    // 1. Batched 4-tap depthwise causal conv1d + SiLU (both verify recording mode and live update).
    {
        std::mt19937 rng(707 + lanes * 19 + tokens_per_lane);
        std::normal_distribution<float> nd(0.0F, 0.4F);
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kWidth) * total_toks);
        std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(kWidth) * kTaps);
        for (auto& v : h_x) v = to_bf16(nd(rng));
        for (auto& v : h_w) v = to_bf16(nd(rng));

        std::vector<std::vector<__nv_bfloat16>> h_st0(lanes, std::vector<__nv_bfloat16>(kWidth * 3));
        std::vector<__nv_bfloat16*> d_st_live(lanes), d_st_ver(lanes), d_rec(lanes);
        std::vector<std::uint64_t> h_ptrs_live(lanes), h_ptrs_ver(lanes), h_ptrs_rec(lanes);
        for (int b = 0; b < lanes; ++b) {
            for (auto& v : h_st0[b]) v = to_bf16(nd(rng));
            d_st_live[b] = dev_alloc<__nv_bfloat16>(kWidth * 3);
            d_st_ver[b]  = dev_alloc<__nv_bfloat16>(kWidth * 3);
            d_rec[b]     = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kWidth) * tokens_per_lane);
            dev_upload(d_st_live[b], h_st0[b]);
            dev_upload(d_st_ver[b], h_st0[b]);
            h_ptrs_live[b] = reinterpret_cast<std::uint64_t>(d_st_live[b]);
            h_ptrs_ver[b]  = reinterpret_cast<std::uint64_t>(d_st_ver[b]);
            h_ptrs_rec[b]  = reinterpret_cast<std::uint64_t>(d_rec[b]);
        }
        auto* d_x         = dev_alloc<__nv_bfloat16>(h_x.size());
        auto* d_w         = dev_alloc<__nv_bfloat16>(h_w.size());
        auto* d_out_live  = dev_alloc<__nv_bfloat16>(h_x.size());
        auto* d_out_ver   = dev_alloc<__nv_bfloat16>(h_x.size());
        auto* d_plive     = dev_alloc<std::uint64_t>(lanes);
        auto* d_pver      = dev_alloc<std::uint64_t>(lanes);
        auto* d_prec      = dev_alloc<std::uint64_t>(lanes);
        dev_upload(d_x, h_x);
        dev_upload(d_w, h_w);
        dev_upload(d_plive, h_ptrs_live);
        dev_upload(d_pver, h_ptrs_ver);
        dev_upload(d_prec, h_ptrs_rec);

        Tensor tx(d_x, DType::BF16, {kWidth, total_toks});
        Tensor tw(d_w, DType::BF16, {kWidth, kTaps});
        Tensor to_live(d_out_live, DType::BF16, {kWidth, total_toks});
        Tensor to_ver(d_out_ver, DType::BF16, {kWidth, total_toks});

        infernix::ops::gdp_conv1d_silu_batched_lanes(lanes, tokens_per_lane, tx, tw, d_plive, nullptr,
                                                     to_live, nullptr);
        infernix::ops::gdp_conv1d_silu_batched_lanes(lanes, tokens_per_lane, tx, tw, d_pver, d_prec,
                                                     to_ver, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "CUDA sync failed (conv1d batched)\n");
            std::exit(1);
        }

        auto g_live = dev_download(d_out_live, h_x.size());
        auto g_ver  = dev_download(d_out_ver, h_x.size());
        double max_conv_err = 0.0;
        for (int b = 0; b < lanes; ++b) {
            auto st_ver_after  = dev_download(d_st_ver[b], kWidth * 3);
            auto st_live_after = dev_download(d_st_live[b], kWidth * 3);
            auto rec_got       = dev_download(d_rec[b], static_cast<std::size_t>(kWidth) * tokens_per_lane);
            if (std::memcmp(st_ver_after.data(), h_st0[b].data(), kWidth * 3 * 2) != 0) {
                std::fprintf(stderr, "FAIL: conv1d verify mutated live state (lane %d)\n", b);
                std::exit(1);
            }
            for (int c = 0; c < kWidth; ++c) {
                double s0 = from_bf16(h_st0[b][0 * kWidth + c]);
                double s1 = from_bf16(h_st0[b][1 * kWidth + c]);
                double s2 = from_bf16(h_st0[b][2 * kWidth + c]);
                double w0 = from_bf16(h_w[0 * kWidth + c]);
                double w1 = from_bf16(h_w[1 * kWidth + c]);
                double w2 = from_bf16(h_w[2 * kWidth + c]);
                double w3 = from_bf16(h_w[3 * kWidth + c]);
                for (int t = 0; t < tokens_per_lane; ++t) {
                    const std::size_t idx =
                        static_cast<std::size_t>(b * tokens_per_lane + t) * kWidth + c;
                    if (std::memcmp(&rec_got[static_cast<std::size_t>(t) * kWidth + c], &h_x[idx], 2) != 0 ||
                        std::memcmp(&g_live[idx], &g_ver[idx], 2) != 0) {
                        std::fprintf(stderr, "FAIL: conv1d record or live/verify mismatch\n");
                        std::exit(1);
                    }
                    const double xv = from_bf16(h_x[idx]);
                    const double acc = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
                    const double ref = acc / (1.0 + std::exp(-acc));
                    max_conv_err = std::max(max_conv_err, std::abs(static_cast<double>(from_bf16(g_live[idx])) - ref));
                    s0 = s1; s1 = s2; s2 = xv;
                }
                const double e0 = std::abs(static_cast<double>(from_bf16(st_live_after[0 * kWidth + c])) - s0);
                const double e1 = std::abs(static_cast<double>(from_bf16(st_live_after[1 * kWidth + c])) - s1);
                const double e2 = std::abs(static_cast<double>(from_bf16(st_live_after[2 * kWidth + c])) - s2);
                if (e0 > 0.0 || e1 > 0.0 || e2 > 0.0) {
                    std::fprintf(stderr, "FAIL: conv1d live state shift mismatch\n");
                    std::exit(1);
                }
            }
        }
        std::printf("conv1d_batched B=%d T=%d  max_err=%.3e\n", lanes, tokens_per_lane, max_conv_err);
        if (max_conv_err > 1.0e-2) {
            std::fprintf(stderr, "FAIL: conv1d_batched accuracy\n");
            std::exit(1);
        }
        for (int b = 0; b < lanes; ++b) {
            cudaFree(d_st_live[b]); cudaFree(d_st_ver[b]); cudaFree(d_rec[b]);
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_out_live); cudaFree(d_out_ver);
        cudaFree(d_plive); cudaFree(d_pver); cudaFree(d_prec);
    }

    // 2. Batched multi-lane GDP scan (live update vs verify ssm_out=nullptr).
    {
        GdpScanConfig cfg;
        cfg.heads = kHeads; cfg.key_dim = kK; cfg.value_dim = kV; cfg.householder = kH;
        cfg.q_scale = q_scale;

        std::mt19937 rng(808 + lanes * 13 + tokens_per_lane);
        std::normal_distribution<float> nd(0.0F, 0.3F);

        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kK) * kHeads * total_toks);
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kK) * kHeads * kH * total_toks);
        std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kV) * kHeads * kH * total_toks);
        std::vector<__nv_bfloat16> h_a(static_cast<std::size_t>(kHeads) * total_toks);
        std::vector<__nv_bfloat16> h_b(static_cast<std::size_t>(kHeads) * kH * total_toks);
        std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
        for (auto& x : h_q) x = to_bf16(nd(rng));
        for (auto& x : h_k) x = to_bf16(nd(rng));
        for (auto& x : h_v) x = to_bf16(nd(rng));
        for (auto& x : h_a) x = to_bf16(nd(rng));
        for (auto& x : h_b) x = to_bf16(nd(rng));
        for (auto& x : h_alog) x = to_bf16(-1.5F + 0.2F * nd(rng));
        for (auto& x : h_dt) x = to_bf16(0.5F * nd(rng));

        const std::size_t s_elems = static_cast<std::size_t>(kK) * kV * kHeads;
        std::vector<std::vector<float>> h_s0(lanes, std::vector<float>(s_elems));
        std::vector<float*> d_s_live(lanes), d_s_ver(lanes), d_s_ref(lanes);
        std::vector<std::uint64_t> h_plive(lanes), h_pver(lanes);
        for (int b = 0; b < lanes; ++b) {
            for (auto& x : h_s0[b]) x = nd(rng) * 0.2F;
            d_s_live[b] = dev_alloc<float>(s_elems);
            d_s_ver[b]  = dev_alloc<float>(s_elems);
            d_s_ref[b]  = dev_alloc<float>(s_elems);
            dev_upload(d_s_live[b], h_s0[b]);
            dev_upload(d_s_ver[b], h_s0[b]);
            dev_upload(d_s_ref[b], h_s0[b]);
            h_plive[b] = reinterpret_cast<std::uint64_t>(d_s_live[b]);
            h_pver[b]  = reinterpret_cast<std::uint64_t>(d_s_ver[b]);
        }

        auto* d_q       = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_k       = dev_alloc<__nv_bfloat16>(h_k.size());
        auto* d_v       = dev_alloc<__nv_bfloat16>(h_v.size());
        auto* d_a       = dev_alloc<__nv_bfloat16>(h_a.size());
        auto* d_b       = dev_alloc<__nv_bfloat16>(h_b.size());
        auto* d_alog    = dev_alloc<__nv_bfloat16>(h_alog.size());
        auto* d_dt      = dev_alloc<__nv_bfloat16>(h_dt.size());
        auto* d_qn      = dev_alloc<float>(h_q.size());
        auto* d_kn      = dev_alloc<float>(h_k.size());
        auto* d_decay   = dev_alloc<float>(h_a.size());
        auto* d_beta    = dev_alloc<float>(h_b.size());
        auto* d_o_live  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * total_toks);
        auto* d_o_ver   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * total_toks);
        auto* d_o_ref   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * total_toks);
        auto* d_plive_g = dev_alloc<std::uint64_t>(lanes);
        auto* d_pver_g  = dev_alloc<std::uint64_t>(lanes);
        dev_upload(d_q, h_q); dev_upload(d_k, h_k); dev_upload(d_v, h_v);
        dev_upload(d_a, h_a); dev_upload(d_b, h_b); dev_upload(d_alog, h_alog); dev_upload(d_dt, h_dt);
        dev_upload(d_plive_g, h_plive); dev_upload(d_pver_g, h_pver);

        Tensor qc(d_q, DType::BF16, {kK, kHeads, total_toks});
        Tensor kc(d_k, DType::BF16, {kK, kHeads * kH, total_toks});
        Tensor vc(d_v, DType::BF16, {kV, kHeads * kH, total_toks});
        Tensor ta(d_a, DType::BF16, {kHeads, total_toks});
        Tensor tb(d_b, DType::BF16, {kHeads * kH, total_toks});
        Tensor talog(d_alog, DType::BF16, {kHeads});
        Tensor tdt(d_dt, DType::BF16, {kHeads});
        Tensor tqn(d_qn, DType::FP32, {kK, kHeads, total_toks});
        Tensor tkn(d_kn, DType::FP32, {kK, kHeads * kH, total_toks});
        Tensor tdecay(d_decay, DType::FP32, {kHeads, total_toks});
        Tensor tbeta(d_beta, DType::FP32, {kHeads * kH, total_toks});
        Tensor to_live(d_o_live, DType::BF16, {kV, kHeads, total_toks});
        Tensor to_ver(d_o_ver, DType::BF16, {kV, kHeads, total_toks});

        infernix::ops::gdp_prepare_native(cfg, qc, kc, ta, tb, talog, tdt, tqn, tkn, tdecay, tbeta);
        infernix::ops::gdp_scan_batched_lanes(cfg, lanes, tokens_per_lane, tqn, tkn, vc, tdecay,
                                              tbeta, d_plive_g, d_plive_g, to_live);
        infernix::ops::gdp_scan_batched_lanes(cfg, lanes, tokens_per_lane, tqn, tkn, vc, tdecay,
                                              tbeta, d_pver_g, nullptr, to_ver);
        // Compare against per-lane gdp_scan_native (already verified against FP64 oracle).
        for (int b = 0; b < lanes; ++b) {
            const std::size_t t0 = static_cast<std::size_t>(b) * tokens_per_lane;
            Tensor q_b(d_qn + t0 * kHeads * kK, DType::FP32, {kK, kHeads, tokens_per_lane});
            Tensor k_b(d_kn + t0 * kHeads * kH * kK, DType::FP32, {kK, kHeads * kH, tokens_per_lane});
            Tensor v_b(d_v + t0 * kHeads * kH * kV, DType::BF16, {kV, kHeads * kH, tokens_per_lane});
            Tensor dec_b(d_decay + t0 * kHeads, DType::FP32, {kHeads, tokens_per_lane});
            Tensor bet_b(d_beta + t0 * kHeads * kH, DType::FP32, {kHeads * kH, tokens_per_lane});
            Tensor s_b(d_s_ref[b], DType::FP32, {kK, kV, kHeads});
            Tensor o_b(d_o_ref + t0 * kHeads * kV, DType::BF16, {kV, kHeads, tokens_per_lane});
            infernix::ops::gdp_scan_native(cfg, q_b, k_b, v_b, dec_b, bet_b, s_b, s_b, &o_b);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "CUDA sync failed (gdp_scan batched)\n");
            std::exit(1);
        }

        const std::size_t o_elems = static_cast<std::size_t>(kV) * kHeads * total_toks;
        auto go_live = dev_download(d_o_live, o_elems);
        auto go_ver  = dev_download(d_o_ver, o_elems);
        auto go_ref  = dev_download(d_o_ref, o_elems);
        if (std::memcmp(go_live.data(), go_ref.data(), o_elems * 2) != 0 ||
            std::memcmp(go_ver.data(), go_ref.data(), o_elems * 2) != 0) {
            std::fprintf(stderr, "FAIL: gdp_scan_batched_lanes output mismatch vs single-lane\n");
            std::exit(1);
        }
        for (int b = 0; b < lanes; ++b) {
            auto gs_live = dev_download(d_s_live[b], s_elems);
            auto gs_ver  = dev_download(d_s_ver[b], s_elems);
            auto gs_ref  = dev_download(d_s_ref[b], s_elems);
            if (std::memcmp(gs_live.data(), gs_ref.data(), s_elems * 4) != 0) {
                std::fprintf(stderr, "FAIL: gdp_scan_batched_lanes live state mismatch (lane %d)\n", b);
                std::exit(1);
            }
            if (std::memcmp(gs_ver.data(), h_s0[b].data(), s_elems * 4) != 0) {
                std::fprintf(stderr, "FAIL: gdp_scan_batched_lanes verify mutated state (lane %d)\n", b);
                std::exit(1);
            }
            cudaFree(d_s_live[b]); cudaFree(d_s_ver[b]); cudaFree(d_s_ref[b]);
        }
        std::printf("gdp_scan_batched_lanes B=%d T=%d: bit-exact match + verify state preserved\n",
                    lanes, tokens_per_lane);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_decay);
        cudaFree(d_beta); cudaFree(d_o_live); cudaFree(d_o_ver); cudaFree(d_o_ref);
        cudaFree(d_plive_g); cudaFree(d_pver_g);
    }
}

void run_fp16_state_case(int tokens, bool use_wy48) {
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));

    std::mt19937 rng(909 + tokens * 17 + (use_wy48 ? 1 : 0));
    std::normal_distribution<float> nd(0.0F, 0.4F);
    std::uniform_real_distribution<float> ud(-1.0F, 1.0F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kK) * kHeads * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kK) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kV) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_a(static_cast<std::size_t>(kHeads) * tokens);
    std::vector<__nv_bfloat16> h_b(static_cast<std::size_t>(kHeads) * kH * tokens);
    std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
    const std::size_t s_elems = static_cast<std::size_t>(kK) * kV * kHeads;
    std::vector<float> h_s0_f32(s_elems);
    std::vector<__half> h_s0_f16(s_elems);
    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_a) x = to_bf16(ud(rng));
    for (auto& x : h_b) x = to_bf16(ud(rng));
    for (auto& x : h_alog) x = to_bf16(-0.5F + 0.3F * ud(rng));
    for (auto& x : h_dt) x = to_bf16(-1.0F + 0.3F * ud(rng));
    for (std::size_t i = 0; i < s_elems; ++i) {
        const float v = nd(rng) * 0.25F;
        h_s0_f16[i]   = __float2half_rn(v);
        h_s0_f32[i]   = __half2float(h_s0_f16[i]); // exact widened FP16 initial state
    }

    infernix::ops::GdpScanConfig cfg;
    cfg.heads = kHeads; cfg.key_dim = kK; cfg.value_dim = kV; cfg.householder = kH;
    cfg.q_scale = q_scale;

    auto* d_q       = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k       = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v       = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_a       = dev_alloc<__nv_bfloat16>(h_a.size());
    auto* d_b       = dev_alloc<__nv_bfloat16>(h_b.size());
    auto* d_alog    = dev_alloc<__nv_bfloat16>(h_alog.size());
    auto* d_dt      = dev_alloc<__nv_bfloat16>(h_dt.size());
    auto* d_qn      = dev_alloc<float>(h_q.size());
    auto* d_kn      = dev_alloc<float>(h_k.size());
    auto* d_decay   = dev_alloc<float>(h_a.size());
    auto* d_beta    = dev_alloc<float>(h_b.size());
    auto* d_s0_f32  = dev_alloc<float>(s_elems);
    auto* d_s1_f32  = dev_alloc<float>(s_elems);
    auto* d_s0_f16  = dev_alloc<__half>(s_elems);
    auto* d_s1_f16  = dev_alloc<__half>(s_elems);
    auto* d_s_bat   = dev_alloc<__half>(s_elems);
    auto* d_s_com   = dev_alloc<__half>(s_elems);
    auto* d_o_f32   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tokens);
    auto* d_o_f16   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tokens);
    auto* d_o_bat   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tokens);
    auto* d_ptr_bat = dev_alloc<std::uint64_t>(1);
    auto* d_ptr_com = dev_alloc<std::uint64_t>(1);

    dev_upload(d_q, h_q); dev_upload(d_k, h_k); dev_upload(d_v, h_v);
    dev_upload(d_a, h_a); dev_upload(d_b, h_b); dev_upload(d_alog, h_alog); dev_upload(d_dt, h_dt);
    dev_upload(d_s0_f32, h_s0_f32);
    dev_upload(d_s0_f16, h_s0_f16);
    dev_upload(d_s_bat, h_s0_f16);
    dev_upload(d_s_com, h_s0_f16);
    const std::vector<std::uint64_t> h_pbat{reinterpret_cast<std::uint64_t>(d_s_bat)};
    const std::vector<std::uint64_t> h_pcom{reinterpret_cast<std::uint64_t>(d_s_com)};
    dev_upload(d_ptr_bat, h_pbat);
    dev_upload(d_ptr_com, h_pcom);

    Tensor qc(d_q, DType::BF16, {kK, kHeads, tokens});
    Tensor kc(d_k, DType::BF16, {kK, kHeads * kH, tokens});
    Tensor vc(d_v, DType::BF16, {kV, kHeads * kH, tokens});
    Tensor ta(d_a, DType::BF16, {kHeads, tokens});
    Tensor tb(d_b, DType::BF16, {kHeads * kH, tokens});
    Tensor talog(d_alog, DType::BF16, {kHeads});
    Tensor tdt(d_dt, DType::BF16, {kHeads});
    Tensor tqn(d_qn, DType::FP32, {kK, kHeads, tokens});
    Tensor tkn(d_kn, DType::FP32, {kK, kHeads * kH, tokens});
    Tensor tdecay(d_decay, DType::FP32, {kHeads, tokens});
    Tensor tbeta(d_beta, DType::FP32, {kHeads * kH, tokens});
    Tensor ts0_f32(d_s0_f32, DType::FP32, {kK, kV, kHeads});
    Tensor ts1_f32(d_s1_f32, DType::FP32, {kK, kV, kHeads});
    Tensor ts0_f16(d_s0_f16, DType::FP16, {kK, kV, kHeads});
    Tensor ts1_f16(d_s1_f16, DType::FP16, {kK, kV, kHeads});
    Tensor to_f32(d_o_f32, DType::BF16, {kV, kHeads, tokens});
    Tensor to_f16(d_o_f16, DType::BF16, {kV, kHeads, tokens});
    Tensor to_bat(d_o_bat, DType::BF16, {kV, kHeads, tokens});

    infernix::DeviceArena arena(64ULL << 20);
    infernix::ops::gdp_prepare_native(cfg, qc, kc, ta, tb, talog, tdt, tqn, tkn, tdecay, tbeta);
    if (use_wy48) {
        infernix::ops::gdp_prefill_fused_native(cfg, qc, kc, vc, ta, tb, talog, tdt, ts0_f32,
                                                ts1_f32, to_f32, arena, nullptr);
        infernix::ops::gdp_prefill_fused_native(cfg, qc, kc, vc, ta, tb, talog, tdt, ts0_f16,
                                                ts1_f16, to_f16, arena, nullptr);
    } else {
        infernix::ops::gdp_scan_native(cfg, tqn, tkn, vc, tdecay, tbeta, ts0_f32, ts1_f32, &to_f32);
        infernix::ops::gdp_scan_native(cfg, tqn, tkn, vc, tdecay, tbeta, ts0_f16, ts1_f16, &to_f16);
        infernix::ops::gdp_scan_batched_lanes(cfg, 1, tokens, tqn, tkn, vc, tdecay, tbeta,
                                              d_ptr_bat, d_ptr_bat, to_bat, nullptr, DType::FP16);
        infernix::ops::gdp_commit_multilayer(cfg, 1, tokens, tokens, d_kn, d_v, d_decay, d_beta,
                                             d_ptr_com, nullptr, DType::FP16);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (fp16_state)\n");
        std::exit(1);
    }

    const std::size_t o_elems = static_cast<std::size_t>(kV) * kHeads * tokens;
    auto go_f32 = dev_download(d_o_f32, o_elems);
    auto go_f16 = dev_download(d_o_f16, o_elems);
    auto gs_f32 = dev_download(d_s1_f32, s_elems);
    auto gs_f16 = dev_download(d_s1_f16, s_elems);

    // Since initial FP16 state was widened identically into FP32, outputs must be BIT-EXACT
    // and final FP16 state must match round-to-FP16(gs_f32) exactly!
    if (std::memcmp(go_f32.data(), go_f16.data(), o_elems * 2) != 0) {
        std::fprintf(stderr, "FAIL: fp16_state T=%d wy48=%d output mismatch vs widened FP32\n",
                     tokens, use_wy48 ? 1 : 0);
        std::exit(1);
    }
    double max_s_diff = 0.0;
    for (std::size_t i = 0; i < s_elems; ++i) {
        const float expected = __half2float(__float2half_rn(std::clamp(gs_f32[i], -65504.0F, 65504.0F)));
        const float got      = __half2float(gs_f16[i]);
        max_s_diff           = std::max(max_s_diff, std::abs(static_cast<double>(got - expected)));
    }
    if (max_s_diff != 0.0) {
        std::fprintf(stderr, "FAIL: fp16_state T=%d wy48=%d state rounding diff %.3e\n", tokens,
                     use_wy48 ? 1 : 0, max_s_diff);
        std::exit(1);
    }
    if (!use_wy48) {
        auto go_bat = dev_download(d_o_bat, o_elems);
        auto gs_bat = dev_download(d_s_bat, s_elems);
        auto gs_com = dev_download(d_s_com, s_elems);
        if (std::memcmp(go_bat.data(), go_f16.data(), o_elems * 2) != 0 ||
            std::memcmp(gs_bat.data(), gs_f16.data(), s_elems * 2) != 0 ||
            std::memcmp(gs_com.data(), gs_f16.data(), s_elems * 2) != 0) {
            std::fprintf(stderr, "FAIL: fp16_state batched/commit mismatch\n");
            std::exit(1);
        }
    }
    std::printf("fp16_state T=%d wy48=%d: bit-exact output & exact FP16-rounded state\n", tokens,
                use_wy48 ? 1 : 0);

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_decay);
    cudaFree(d_beta); cudaFree(d_s0_f32); cudaFree(d_s1_f32); cudaFree(d_s0_f16);
    cudaFree(d_s1_f16); cudaFree(d_s_bat); cudaFree(d_s_com); cudaFree(d_o_f32);
    cudaFree(d_o_f16); cudaFree(d_o_bat); cudaFree(d_ptr_bat); cudaFree(d_ptr_com);
}

void run_conv_fused_case() {
    constexpr int kHeads = 24, kK = 128, kV = 64, kH = 3;
    constexpr int kQW = kHeads * kK, kKW = kHeads * kH * kK, kVW = kHeads * kH * kV;
    infernix::ops::GdpScanConfig cfg;
    cfg.heads                 = kHeads;
    cfg.key_dim               = kK;
    cfg.value_dim             = kV;
    cfg.householder           = kH;
    cfg.decay_lower_bound     = -2.5F;
    cfg.has_decay_lower_bound = true;
    cfg.q_scale               = 1.0F / std::sqrt(static_cast<float>(kK));

    // 1. Batched conv + prepare fused vs unfused (lanes=3, T_per_lane=4, both live and record).
    {
        constexpr int kLanes = 3, kTpl = 4, kTot = kLanes * kTpl;
        std::mt19937 rng(901);
        std::normal_distribution<float> nd(0.0F, 0.35F);
        auto mk = [&](std::size_t n) {
            std::vector<__nv_bfloat16> v(n);
            for (auto& x : v) x = to_bf16(nd(rng));
            return v;
        };
        auto h_q = mk(static_cast<std::size_t>(kQW) * kTot);
        auto h_k = mk(static_cast<std::size_t>(kKW) * kTot);
        auto h_v = mk(static_cast<std::size_t>(kVW) * kTot);
        auto h_qw = mk(static_cast<std::size_t>(kQW) * 4);
        auto h_kw = mk(static_cast<std::size_t>(kKW) * 4);
        auto h_vw = mk(static_cast<std::size_t>(kVW) * 4);
        auto h_a = mk(static_cast<std::size_t>(kHeads) * kTot);
        auto h_b = mk(static_cast<std::size_t>(kHeads) * kH * kTot);
        auto h_alog = mk(kHeads);
        auto h_dt = mk(kHeads);

        auto* d_q = dev_alloc<__nv_bfloat16>(h_q.size()); dev_upload(d_q, h_q);
        auto* d_k = dev_alloc<__nv_bfloat16>(h_k.size()); dev_upload(d_k, h_k);
        auto* d_v = dev_alloc<__nv_bfloat16>(h_v.size()); dev_upload(d_v, h_v);
        auto* d_qw = dev_alloc<__nv_bfloat16>(h_qw.size()); dev_upload(d_qw, h_qw);
        auto* d_kw = dev_alloc<__nv_bfloat16>(h_kw.size()); dev_upload(d_kw, h_kw);
        auto* d_vw = dev_alloc<__nv_bfloat16>(h_vw.size()); dev_upload(d_vw, h_vw);
        auto* d_a = dev_alloc<__nv_bfloat16>(h_a.size()); dev_upload(d_a, h_a);
        auto* d_b = dev_alloc<__nv_bfloat16>(h_b.size()); dev_upload(d_b, h_b);
        auto* d_alog = dev_alloc<__nv_bfloat16>(h_alog.size()); dev_upload(d_alog, h_alog);
        auto* d_dt = dev_alloc<__nv_bfloat16>(h_dt.size()); dev_upload(d_dt, h_dt);

        std::vector<__nv_bfloat16*> d_qsu(kLanes), d_ksu(kLanes), d_vsu(kLanes);
        std::vector<__nv_bfloat16*> d_qsf(kLanes), d_ksf(kLanes), d_vsf(kLanes);
        std::vector<std::uint64_t> hp_qu(kLanes), hp_ku(kLanes), hp_vu(kLanes);
        std::vector<std::uint64_t> hp_qf(kLanes), hp_kf(kLanes), hp_vf(kLanes);
        for (int b = 0; b < kLanes; ++b) {
            auto qs = mk(kQW * 3), ks = mk(kKW * 3), vs = mk(kVW * 3);
            d_qsu[b] = dev_alloc<__nv_bfloat16>(kQW * 3); dev_upload(d_qsu[b], qs);
            d_qsf[b] = dev_alloc<__nv_bfloat16>(kQW * 3); dev_upload(d_qsf[b], qs);
            d_ksu[b] = dev_alloc<__nv_bfloat16>(kKW * 3); dev_upload(d_ksu[b], ks);
            d_ksf[b] = dev_alloc<__nv_bfloat16>(kKW * 3); dev_upload(d_ksf[b], ks);
            d_vsu[b] = dev_alloc<__nv_bfloat16>(kVW * 3); dev_upload(d_vsu[b], vs);
            d_vsf[b] = dev_alloc<__nv_bfloat16>(kVW * 3); dev_upload(d_vsf[b], vs);
            hp_qu[b] = reinterpret_cast<std::uint64_t>(d_qsu[b]);
            hp_ku[b] = reinterpret_cast<std::uint64_t>(d_ksu[b]);
            hp_vu[b] = reinterpret_cast<std::uint64_t>(d_vsu[b]);
            hp_qf[b] = reinterpret_cast<std::uint64_t>(d_qsf[b]);
            hp_kf[b] = reinterpret_cast<std::uint64_t>(d_ksf[b]);
            hp_vf[b] = reinterpret_cast<std::uint64_t>(d_vsf[b]);
        }
        auto* dp_qu = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_qu, hp_qu);
        auto* dp_ku = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_ku, hp_ku);
        auto* dp_vu = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_vu, hp_vu);
        auto* dp_qf = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_qf, hp_qf);
        auto* dp_kf = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_kf, hp_kf);
        auto* dp_vf = dev_alloc<std::uint64_t>(kLanes); dev_upload(dp_vf, hp_vf);

        auto* d_qc = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_kc = dev_alloc<__nv_bfloat16>(h_k.size());
        auto* d_vcu = dev_alloc<__nv_bfloat16>(h_v.size());
        auto* d_vcf = dev_alloc<__nv_bfloat16>(h_v.size());
        auto* d_qnu = dev_alloc<float>(h_q.size()); auto* d_qnf = dev_alloc<float>(h_q.size());
        auto* d_knu = dev_alloc<float>(h_k.size()); auto* d_knf = dev_alloc<float>(h_k.size());
        auto* d_du  = dev_alloc<float>(h_a.size()); auto* d_df  = dev_alloc<float>(h_a.size());
        auto* d_bu  = dev_alloc<float>(h_b.size()); auto* d_bf  = dev_alloc<float>(h_b.size());

        Tensor tq(d_q, DType::BF16, {kQW, kTot}), tk(d_k, DType::BF16, {kKW, kTot}), tv(d_v, DType::BF16, {kVW, kTot});
        Tensor tqw(d_qw, DType::BF16, {kQW, 4}), tkw(d_kw, DType::BF16, {kKW, 4}), tvw(d_vw, DType::BF16, {kVW, 4});
        Tensor ta(d_a, DType::BF16, {kHeads, kTot}), tb(d_b, DType::BF16, {kHeads * kH, kTot});
        Tensor talog(d_alog, DType::BF16, {kHeads}), tdt(d_dt, DType::BF16, {kHeads});
        Tensor tqc(d_qc, DType::BF16, {kQW, kTot}), tkc(d_kc, DType::BF16, {kKW, kTot});
        Tensor tvcu(d_vcu, DType::BF16, {kVW, kTot}), tvcf(d_vcf, DType::BF16, {kVW, kTot});
        Tensor tqnu(d_qnu, DType::FP32, {kK, kHeads, kTot}), tqnf(d_qnf, DType::FP32, {kK, kHeads, kTot});
        Tensor tknu(d_knu, DType::FP32, {kK, kHeads * kH, kTot}), tknf(d_knf, DType::FP32, {kK, kHeads * kH, kTot});
        Tensor tdu(d_du, DType::FP32, {kHeads, kTot}), tdf(d_df, DType::FP32, {kHeads, kTot});
        Tensor tbu(d_bu, DType::FP32, {kHeads * kH, kTot}), tbf(d_bf, DType::FP32, {kHeads * kH, kTot});

        infernix::ops::gdp_conv1d_silu_batched_lanes(kLanes, kTpl, tq, tqw, dp_qu, nullptr, tqc);
        infernix::ops::gdp_conv1d_silu_batched_lanes(kLanes, kTpl, tk, tkw, dp_ku, nullptr, tkc);
        infernix::ops::gdp_conv1d_silu_batched_lanes(kLanes, kTpl, tv, tvw, dp_vu, nullptr, tvcu);
        infernix::ops::gdp_prepare_native(cfg, tqc.view({kK, kHeads, kTot}),
                                          tkc.view({kK, kHeads * kH, kTot}), ta, tb, talog, tdt,
                                          tqnu, tknu, tdu, tbu);
        infernix::ops::gdp_conv_prepare_batched_lanes(cfg, kLanes, kTpl, tq, tk, tv, tqw, tkw, tvw,
                                                      dp_qf, dp_kf, dp_vf, nullptr, nullptr, nullptr,
                                                      ta, tb, talog, tdt, tqnf, tknf, tvcf, tdf, tbf);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "CUDA sync failed (conv_prepare_batched)\n");
            std::exit(1);
        }
        auto max_diff_f = [](const std::vector<float>& a, const std::vector<float>& b) {
            float m = 0.0F;
            for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
            return m;
        };
        const float dq = max_diff_f(dev_download(d_qnu, h_q.size()), dev_download(d_qnf, h_q.size()));
        const float dk = max_diff_f(dev_download(d_knu, h_k.size()), dev_download(d_knf, h_k.size()));
        const float dd = max_diff_f(dev_download(d_du, h_a.size()), dev_download(d_df, h_a.size()));
        const float db = max_diff_f(dev_download(d_bu, h_b.size()), dev_download(d_bf, h_b.size()));
        auto g_vcu = dev_download(d_vcu, h_v.size());
        auto g_vcf = dev_download(d_vcf, h_v.size());
        if (dq > 1e-6F || dk > 1e-6F || dd > 1e-6F || db > 1e-6F ||
            std::memcmp(g_vcu.data(), g_vcf.data(), h_v.size() * 2) != 0) {
            std::fprintf(stderr, "FAIL: conv_prepare_batched dq=%.3e dk=%.3e dd=%.3e db=%.3e\n",
                         dq, dk, dd, db);
            std::exit(1);
        }
        for (int b = 0; b < kLanes; ++b) {
            if (std::memcmp(dev_download(d_qsu[b], kQW * 3).data(),
                            dev_download(d_qsf[b], kQW * 3).data(), kQW * 3 * 2) != 0 ||
                std::memcmp(dev_download(d_ksu[b], kKW * 3).data(),
                            dev_download(d_ksf[b], kKW * 3).data(), kKW * 3 * 2) != 0 ||
                std::memcmp(dev_download(d_vsu[b], kVW * 3).data(),
                            dev_download(d_vsf[b], kVW * 3).data(), kVW * 3 * 2) != 0) {
                std::fprintf(stderr, "FAIL: conv_prepare_batched state mismatch lane %d\n", b);
                std::exit(1);
            }
            cudaFree(d_qsu[b]); cudaFree(d_qsf[b]); cudaFree(d_ksu[b]);
            cudaFree(d_ksf[b]); cudaFree(d_vsu[b]); cudaFree(d_vsf[b]);
        }
        std::printf("gdp_conv_prepare_batched: dq=%.3e dk=%.3e dd=%.3e db=%.3e (exact V & states)\n",
                    dq, dk, dd, db);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(dp_qu); cudaFree(dp_ku); cudaFree(dp_vu);
        cudaFree(dp_qf); cudaFree(dp_kf); cudaFree(dp_vf);
        cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vcu); cudaFree(d_vcf);
        cudaFree(d_qnu); cudaFree(d_qnf); cudaFree(d_knu); cudaFree(d_knf);
        cudaFree(d_du); cudaFree(d_df); cudaFree(d_bu); cudaFree(d_bf);
    }

    // 2. Prefill fused conv + WY-48 (T=300 crossing 256-token sub-chunk boundary) vs unfused.
    {
        constexpr int kT = 300;
        std::mt19937 rng(902);
        std::normal_distribution<float> nd(0.0F, 0.30F);
        auto mk = [&](std::size_t n) {
            std::vector<__nv_bfloat16> v(n);
            for (auto& x : v) x = to_bf16(nd(rng));
            return v;
        };
        auto h_q = mk(static_cast<std::size_t>(kQW) * kT);
        auto h_k = mk(static_cast<std::size_t>(kKW) * kT);
        auto h_v = mk(static_cast<std::size_t>(kVW) * kT);
        auto h_qw = mk(static_cast<std::size_t>(kQW) * 4);
        auto h_kw = mk(static_cast<std::size_t>(kKW) * 4);
        auto h_vw = mk(static_cast<std::size_t>(kVW) * 4);
        auto h_qs0 = mk(kQW * 3), h_ks0 = mk(kKW * 3), h_vs0 = mk(kVW * 3);
        auto h_a = mk(static_cast<std::size_t>(kHeads) * kT);
        auto h_b = mk(static_cast<std::size_t>(kHeads) * kH * kT);
        auto h_alog = mk(kHeads), h_dt = mk(kHeads);
        std::vector<__half> h_s0(static_cast<std::size_t>(kK) * kV * kHeads);
        for (auto& x : h_s0) x = __float2half_rn(nd(rng));

        auto* d_q = dev_alloc<__nv_bfloat16>(h_q.size()); dev_upload(d_q, h_q);
        auto* d_k = dev_alloc<__nv_bfloat16>(h_k.size()); dev_upload(d_k, h_k);
        auto* d_v = dev_alloc<__nv_bfloat16>(h_v.size()); dev_upload(d_v, h_v);
        auto* d_qw = dev_alloc<__nv_bfloat16>(h_qw.size()); dev_upload(d_qw, h_qw);
        auto* d_kw = dev_alloc<__nv_bfloat16>(h_kw.size()); dev_upload(d_kw, h_kw);
        auto* d_vw = dev_alloc<__nv_bfloat16>(h_vw.size()); dev_upload(d_vw, h_vw);
        auto* d_qsu = dev_alloc<__nv_bfloat16>(kQW * 3); dev_upload(d_qsu, h_qs0);
        auto* d_ksu = dev_alloc<__nv_bfloat16>(kKW * 3); dev_upload(d_ksu, h_ks0);
        auto* d_vsu = dev_alloc<__nv_bfloat16>(kVW * 3); dev_upload(d_vsu, h_vs0);
        auto* d_qsf = dev_alloc<__nv_bfloat16>(kQW * 3); dev_upload(d_qsf, h_qs0);
        auto* d_ksf = dev_alloc<__nv_bfloat16>(kKW * 3); dev_upload(d_ksf, h_ks0);
        auto* d_vsf = dev_alloc<__nv_bfloat16>(kVW * 3); dev_upload(d_vsf, h_vs0);
        auto* d_a = dev_alloc<__nv_bfloat16>(h_a.size()); dev_upload(d_a, h_a);
        auto* d_b = dev_alloc<__nv_bfloat16>(h_b.size()); dev_upload(d_b, h_b);
        auto* d_alog = dev_alloc<__nv_bfloat16>(kHeads); dev_upload(d_alog, h_alog);
        auto* d_dt = dev_alloc<__nv_bfloat16>(kHeads); dev_upload(d_dt, h_dt);
        auto* d_su = dev_alloc<__half>(h_s0.size()); dev_upload(d_su, h_s0);
        auto* d_sf = dev_alloc<__half>(h_s0.size()); dev_upload(d_sf, h_s0);
        auto* d_qc = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_kc = dev_alloc<__nv_bfloat16>(h_k.size());
        auto* d_vc = dev_alloc<__nv_bfloat16>(h_v.size());
        const std::size_t o_n = static_cast<std::size_t>(kV) * kHeads * kT;
        auto* d_ou = dev_alloc<__nv_bfloat16>(o_n);
        auto* d_of = dev_alloc<__nv_bfloat16>(o_n);

        Tensor tq(d_q, DType::BF16, {kQW, kT}), tk(d_k, DType::BF16, {kKW, kT}), tv(d_v, DType::BF16, {kVW, kT});
        Tensor tqw(d_qw, DType::BF16, {kQW, 4}), tkw(d_kw, DType::BF16, {kKW, 4}), tvw(d_vw, DType::BF16, {kVW, 4});
        Tensor tqsu(d_qsu, DType::BF16, {kQW, 3}), tksu(d_ksu, DType::BF16, {kKW, 3}), tvsu(d_vsu, DType::BF16, {kVW, 3});
        Tensor tqsf(d_qsf, DType::BF16, {kQW, 3}), tksf(d_ksf, DType::BF16, {kKW, 3}), tvsf(d_vsf, DType::BF16, {kVW, 3});
        Tensor tqc(d_qc, DType::BF16, {kQW, kT}), tkc(d_kc, DType::BF16, {kKW, kT}), tvc(d_vc, DType::BF16, {kVW, kT});
        Tensor ta(d_a, DType::BF16, {kHeads, kT}), tb(d_b, DType::BF16, {kHeads * kH, kT});
        Tensor talog(d_alog, DType::BF16, {kHeads}), tdt(d_dt, DType::BF16, {kHeads});
        Tensor tsu(d_su, DType::FP16, {kK, kV, kHeads}), tsf(d_sf, DType::FP16, {kK, kV, kHeads});
        Tensor tou(d_ou, DType::BF16, {kV, kHeads, kT}), tof(d_of, DType::BF16, {kV, kHeads, kT});

        infernix::DeviceArena arena(64ULL << 20);
        infernix::ops::causal_conv1d_silu(tq, tqw, tqsu, tqc, nullptr);
        infernix::ops::causal_conv1d_silu(tk, tkw, tksu, tkc, nullptr);
        infernix::ops::causal_conv1d_silu(tv, tvw, tvsu, tvc, nullptr);
        infernix::ops::gdp_prefill_fused_native(cfg, tqc.view({kK, kHeads, kT}),
                                                tkc.view({kK, kHeads * kH, kT}),
                                                tvc.view({kV, kHeads * kH, kT}), ta, tb, talog, tdt,
                                                tsu, tsu, tou, arena);
        infernix::ops::gdp_prefill_fused_conv_native(cfg, tq, tk, tv, tqw, tkw, tvw, tqsf, tksf,
                                                     tvsf, ta, tb, talog, tdt, tsf, tsf, tof, arena);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "CUDA sync failed (prefill_fused_conv)\n");
            std::exit(1);
        }
        auto gou = dev_download(d_ou, o_n);
        auto gof = dev_download(d_of, o_n);
        double se = 0.0, sr = 0.0;
        for (std::size_t i = 0; i < o_n; ++i) {
            const double a = from_bf16(gou[i]), b = from_bf16(gof[i]);
            se += (a - b) * (a - b);
            sr += a * a;
        }
        const double o_rms = std::sqrt(se / std::max(sr, 1e-30));
        auto gsu = dev_download(d_su, h_s0.size());
        auto gsf = dev_download(d_sf, h_s0.size());
        double sse = 0.0, ssr = 0.0;
        for (std::size_t i = 0; i < h_s0.size(); ++i) {
            const double a = __half2float(gsu[i]), b = __half2float(gsf[i]);
            sse += (a - b) * (a - b);
            ssr += a * a;
        }
        const double s_rms = std::sqrt(sse / std::max(ssr, 1e-30));
        if (o_rms > 1e-4 || s_rms > 1e-4 ||
            std::memcmp(dev_download(d_qsu, kQW * 3).data(), dev_download(d_qsf, kQW * 3).data(), kQW * 3 * 2) != 0 ||
            std::memcmp(dev_download(d_ksu, kKW * 3).data(), dev_download(d_ksf, kKW * 3).data(), kKW * 3 * 2) != 0 ||
            std::memcmp(dev_download(d_vsu, kVW * 3).data(), dev_download(d_vsf, kVW * 3).data(), kVW * 3 * 2) != 0) {
            std::fprintf(stderr, "FAIL: prefill_fused_conv o_rms=%.3e s_rms=%.3e\n", o_rms, s_rms);
            std::exit(1);
        }
        std::printf("gdp_prefill_fused_conv T=300: o_rms=%.3e s_rms=%.3e (exact conv states)\n",
                    o_rms, s_rms);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
        cudaFree(d_qsu); cudaFree(d_ksu); cudaFree(d_vsu);
        cudaFree(d_qsf); cudaFree(d_ksf); cudaFree(d_vsf);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(d_su); cudaFree(d_sf); cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc);
        cudaFree(d_ou); cudaFree(d_of);
    }
}

void run_tree_case() {
    // Branching W=10 tree on B=2 lanes (lane 0: branching tree with depth 0..5 + 4 side nodes;
    // lane 1: linear chain), verifying gdp_conv_prepare_batched_lanes(tree) +
    // gdp_scan_batched_lanes(tree) + gdp_conv_commit_multilayer_path + gdp_commit_multilayer_path
    // against an independent FP64 root-to-node path oracle.
    constexpr int kB     = 2;
    constexpr int kW     = 10;
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    constexpr int kQW    = kHeads * kK;
    constexpr int kKW    = kHeads * kH * kK;
    constexpr int kVW    = kHeads * kH * kV;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));

    GdpScanConfig cfg;
    cfg.heads                 = kHeads;
    cfg.key_dim               = kK;
    cfg.value_dim             = kV;
    cfg.householder           = kH;
    cfg.decay_lower_bound     = -4.0F;
    cfg.has_decay_lower_bound = true;
    cfg.q_scale               = q_scale;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0F, 0.30F);

    std::vector<infernix::ops::SpeculativeTreeRow> h_trees(kB);
    std::memset(h_trees.data(), 0, h_trees.size() * sizeof(infernix::ops::SpeculativeTreeRow));
    // Lane 0: main chain 0->1->2->3->4->5, side branches: 0->6->7, 1->8, 2->9.
    h_trees[0].nodes      = kW;
    h_trees[0].main_depth = 5;
    h_trees[0].tree       = 1;
    const std::int8_t p0[kW] = {-1, 0, 1, 2, 3, 4, 0, 6, 1, 2};
    for (int i = 0; i < kW; ++i) h_trees[0].parent[i] = p0[i];
    // Lane 1: linear chain 0..9.
    h_trees[1].nodes      = kW;
    h_trees[1].main_depth = kW - 1;
    h_trees[1].tree       = 0;
    for (int i = 0; i < kW; ++i) h_trees[1].parent[i] = static_cast<std::int8_t>(i - 1);

    const int tot = kB * kW;
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kQW) * tot),
        h_k(static_cast<std::size_t>(kKW) * tot), h_v(static_cast<std::size_t>(kVW) * tot);
    std::vector<__nv_bfloat16> h_qw(kQW * 4), h_kw(kKW * 4), h_vw(kVW * 4);
    std::vector<__nv_bfloat16> h_qs(kB * kQW * 3), h_ks(kB * kKW * 3), h_vs(kB * kVW * 3);
    std::vector<__nv_bfloat16> h_a(kHeads * tot), h_b(kHeads * kH * tot);
    std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
    std::vector<float> h_s0(static_cast<std::size_t>(kB) * kHeads * kV * kK);
    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_qw) x = to_bf16(nd(rng) * 0.5F);
    for (auto& x : h_kw) x = to_bf16(nd(rng) * 0.5F);
    for (auto& x : h_vw) x = to_bf16(nd(rng) * 0.5F);
    for (auto& x : h_qs) x = to_bf16(nd(rng));
    for (auto& x : h_ks) x = to_bf16(nd(rng));
    for (auto& x : h_vs) x = to_bf16(nd(rng));
    for (auto& x : h_a) x = to_bf16(nd(rng));
    for (auto& x : h_b) x = to_bf16(nd(rng));
    for (auto& x : h_alog) x = to_bf16(-1.5F + 0.2F * nd(rng));
    for (auto& x : h_dt) x = to_bf16(0.5F * nd(rng));
    for (auto& x : h_s0) x = nd(rng) * 0.2F;

    auto* d_q    = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k    = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v    = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_qw   = dev_alloc<__nv_bfloat16>(h_qw.size());
    auto* d_kw   = dev_alloc<__nv_bfloat16>(h_kw.size());
    auto* d_vw   = dev_alloc<__nv_bfloat16>(h_vw.size());
    auto* d_qs   = dev_alloc<__nv_bfloat16>(h_qs.size());
    auto* d_ks   = dev_alloc<__nv_bfloat16>(h_ks.size());
    auto* d_vs   = dev_alloc<__nv_bfloat16>(h_vs.size());
    auto* d_qrec = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_krec = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_vrec = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_a    = dev_alloc<__nv_bfloat16>(h_a.size());
    auto* d_b    = dev_alloc<__nv_bfloat16>(h_b.size());
    auto* d_alog = dev_alloc<__nv_bfloat16>(h_alog.size());
    auto* d_dt   = dev_alloc<__nv_bfloat16>(h_dt.size());
    auto* d_ssm  = dev_alloc<float>(h_s0.size());
    auto* d_qn   = dev_alloc<float>(static_cast<std::size_t>(kQW) * tot);
    auto* d_kn   = dev_alloc<float>(static_cast<std::size_t>(kKW) * tot);
    auto* d_vc   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kVW) * tot);
    auto* d_dec  = dev_alloc<float>(static_cast<std::size_t>(kHeads) * tot);
    auto* d_bet  = dev_alloc<float>(static_cast<std::size_t>(kHeads) * kH * tot);
    auto* d_out  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kV) * kHeads * tot);
    auto* d_tr   = dev_alloc<infernix::ops::SpeculativeTreeRow>(kB);

    dev_upload(d_q, h_q); dev_upload(d_k, h_k); dev_upload(d_v, h_v);
    dev_upload(d_qw, h_qw); dev_upload(d_kw, h_kw); dev_upload(d_vw, h_vw);
    dev_upload(d_qs, h_qs); dev_upload(d_ks, h_ks); dev_upload(d_vs, h_vs);
    dev_upload(d_a, h_a); dev_upload(d_b, h_b); dev_upload(d_alog, h_alog); dev_upload(d_dt, h_dt);
    dev_upload(d_ssm, h_s0); dev_upload(d_tr, h_trees);

    std::vector<std::uint64_t> h_qc_p(kB), h_kc_p(kB), h_vc_p(kB), h_qr_p(kB), h_kr_p(kB),
        h_vr_p(kB), h_s_p(kB);
    for (int b = 0; b < kB; ++b) {
        h_qc_p[b] = reinterpret_cast<std::uint64_t>(d_qs + static_cast<std::size_t>(b) * kQW * 3);
        h_kc_p[b] = reinterpret_cast<std::uint64_t>(d_ks + static_cast<std::size_t>(b) * kKW * 3);
        h_vc_p[b] = reinterpret_cast<std::uint64_t>(d_vs + static_cast<std::size_t>(b) * kVW * 3);
        h_qr_p[b] = reinterpret_cast<std::uint64_t>(d_qrec + static_cast<std::size_t>(b) * kQW * kW);
        h_kr_p[b] = reinterpret_cast<std::uint64_t>(d_krec + static_cast<std::size_t>(b) * kKW * kW);
        h_vr_p[b] = reinterpret_cast<std::uint64_t>(d_vrec + static_cast<std::size_t>(b) * kVW * kW);
        h_s_p[b]  = reinterpret_cast<std::uint64_t>(d_ssm + static_cast<std::size_t>(b) * kHeads * kV * kK);
    }
    auto* d_qc_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_qc_p, h_qc_p);
    auto* d_kc_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_kc_p, h_kc_p);
    auto* d_vc_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_vc_p, h_vc_p);
    auto* d_qr_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_qr_p, h_qr_p);
    auto* d_kr_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_kr_p, h_kr_p);
    auto* d_vr_p = dev_alloc<std::uint64_t>(kB); dev_upload(d_vr_p, h_vr_p);
    auto* d_s_p  = dev_alloc<std::uint64_t>(kB); dev_upload(d_s_p, h_s_p);

    Tensor tq(d_q, DType::BF16, {kQW, tot}), tk(d_k, DType::BF16, {kKW, tot}),
        tv(d_v, DType::BF16, {kVW, tot});
    Tensor tqw(d_qw, DType::BF16, {kQW, 4}), tkw(d_kw, DType::BF16, {kKW, 4}),
        tvw(d_vw, DType::BF16, {kVW, 4});
    Tensor ta(d_a, DType::BF16, {kHeads, tot}), tb(d_b, DType::BF16, {kHeads * kH, tot});
    Tensor talog(d_alog, DType::BF16, {kHeads}), tdt(d_dt, DType::BF16, {kHeads});
    Tensor tqn(d_qn, DType::FP32, {kK, kHeads, tot}),
        tkn(d_kn, DType::FP32, {kK, kHeads * kH, tot}),
        tvc(d_vc, DType::BF16, {kVW, tot}), tdec(d_dec, DType::FP32, {kHeads, tot}),
        tbet(d_bet, DType::FP32, {kHeads * kH, tot}),
        tout(d_out, DType::BF16, {kV, kHeads, tot});
    Tensor ttr(d_tr, DType::I32, {infernix::ops::kSpeculativeTreeRowWords, kB});

    infernix::ops::gdp_conv_prepare_batched_lanes(
        cfg, kB, kW, tq, tk, tv, tqw, tkw, tvw, d_qc_p, d_kc_p, d_vc_p, d_qr_p, d_kr_p, d_vr_p,
        ta, tb, talog, tdt, tqn, tkn, tvc, tdec, tbet, nullptr, &ttr);
    infernix::ops::gdp_scan_batched_lanes(
        cfg, kB, kW, tqn, tkn, tvc.view({kV, kHeads * kH, tot}), tdec, tbet, d_s_p, nullptr, tout,
        nullptr, DType::FP32, &ttr);

    // Commit winning side branch on lane 0: path = [0, 6, 7] (kept = 3) and [0, 1, 2, 9] (test 0,6,7).
    const std::vector<std::int32_t> path0 = {0, 6, 7};
    auto* d_path0 = dev_alloc<std::int32_t>(path0.size());
    dev_upload(d_path0, path0);
    infernix::ops::gdp_conv_commit_multilayer_path(1, kQW, 4, 3, kW, d_path0, d_qrec, d_qc_p);
    infernix::ops::gdp_conv_commit_multilayer_path(1, kKW, 4, 3, kW, d_path0, d_krec, d_kc_p);
    infernix::ops::gdp_conv_commit_multilayer_path(1, kVW, 4, 3, kW, d_path0, d_vrec, d_vc_p);
    infernix::ops::gdp_commit_multilayer_path(cfg, 1, 3, kW, d_path0, d_kn, d_vc, d_dec, d_bet,
                                              d_s_p, nullptr, DType::FP32);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (gdp_tree)\n");
        std::exit(1);
    }
    auto got_out = dev_download(d_out, static_cast<std::size_t>(kV) * kHeads * tot);
    auto got_s0  = dev_download(d_ssm, static_cast<std::size_t>(kHeads) * kV * kK);
    auto got_qs0 = dev_download(d_qs, static_cast<std::size_t>(kQW) * 3);

    // Independent FP64 oracle: evaluate every root-to-node path separately from scratch.
    auto eval_conv4 = [&](const std::vector<__nv_bfloat16>& raw,
                          const std::vector<__nv_bfloat16>& st,
                          const std::vector<__nv_bfloat16>& w, int W, int lane_b,
                          const std::vector<int>& chain, int pos_in_chain, int c) -> double {
        auto get_x = [&](int idx) -> double {
            if (idx >= 0) {
                const int tok = lane_b * kW + chain[idx];
                return static_cast<double>(from_bf16(raw[static_cast<std::size_t>(tok) * W + c]));
            }
            return static_cast<double>(
                from_bf16(st[(static_cast<std::size_t>(lane_b) * 3 + (3 + idx)) * W + c]));
        };
        double acc = 0.0;
        for (int k = 0; k < 4; ++k) {
            acc += static_cast<double>(from_bf16(w[static_cast<std::size_t>(k) * W + c])) *
                   get_x(pos_in_chain - 3 + k);
        }
        const double y = acc / (1.0 + std::exp(-acc));
        return static_cast<double>(from_bf16(to_bf16(static_cast<float>(y))));
    };

    double sq_err = 0.0, sq_ref = 0.0;
    std::vector<double> ref_path0_state;
    for (int b = 0; b < kB; ++b) {
        for (int node = 0; node < kW; ++node) {
            std::vector<int> chain;
            for (int cur = node; cur >= 0; cur = h_trees[b].parent[cur]) chain.push_back(cur);
            std::reverse(chain.begin(), chain.end());

            std::vector<double> s(
                h_s0.begin() + static_cast<std::size_t>(b) * kHeads * kV * kK,
                h_s0.begin() + static_cast<std::size_t>(b + 1) * kHeads * kV * kK);
            std::vector<double> node_out(static_cast<std::size_t>(kV) * kHeads, 0.0);
            for (int step = 0; step < static_cast<int>(chain.size()); ++step) {
                const int tok = b * kW + chain[step];
                for (int h = 0; h < kHeads; ++h) {
                    const double ax =
                        static_cast<double>(from_bf16(h_a[tok * kHeads + h])) +
                        static_cast<double>(from_bf16(h_dt[h]));
                    double g = -std::exp(static_cast<double>(from_bf16(h_alog[h]))) * softplus64(ax);
                    if (g < -4.0) g = -4.0;
                    const double dec = std::exp(g);
                    for (int v = 0; v < kV; ++v) {
                        double* sr = s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                        for (int i = 0; i < kK; ++i) sr[i] *= dec;
                    }
                    for (int j = 0; j < kH; ++j) {
                        double kn[kK], kss = 0.0;
                        for (int i = 0; i < kK; ++i) {
                            const int ch = (h * kH + j) * kK + i;
                            kn[i]        = eval_conv4(h_k, h_ks, h_kw, kKW, b, chain, step, ch);
                            kss += kn[i] * kn[i];
                        }
                        const double inv = 1.0 / std::sqrt(kss + 1e-6);
                        for (int i = 0; i < kK; ++i) kn[i] *= inv;
                        const double bt = 1.0 / (1.0 + std::exp(-static_cast<double>(
                                                           from_bf16(h_b[(tok * kHeads + h) * kH + j]))));
                        for (int v = 0; v < kV; ++v) {
                            const int vch = (h * kH + j) * kV + v;
                            const double vt = eval_conv4(h_v, h_vs, h_vw, kVW, b, chain, step, vch);
                            double* sr = s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                            double dot = 0.0;
                            for (int i = 0; i < kK; ++i) dot += sr[i] * kn[i];
                            const double delta = bt * (vt - dot);
                            for (int i = 0; i < kK; ++i) sr[i] += delta * kn[i];
                        }
                    }
                    if (step + 1 == static_cast<int>(chain.size())) {
                        double qn[kK], qss = 0.0;
                        for (int i = 0; i < kK; ++i) {
                            qn[i] = eval_conv4(h_q, h_qs, h_qw, kQW, b, chain, step, h * kK + i);
                            qss += qn[i] * qn[i];
                        }
                        const double inv = 1.0 / std::sqrt(qss + 1e-6);
                        for (int i = 0; i < kK; ++i) qn[i] *= inv;
                        for (int v = 0; v < kV; ++v) {
                            const double* sr = s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                            double od        = 0.0;
                            for (int i = 0; i < kK; ++i) od += sr[i] * qn[i];
                            node_out[h * kV + v] = od * static_cast<double>(q_scale);
                        }
                    }
                }
            }
            if (b == 0 && node == 7) { ref_path0_state = s; }
            for (int i = 0; i < kHeads * kV; ++i) {
                const double g = static_cast<double>(
                    from_bf16(got_out[static_cast<std::size_t>(b * kW + node) * kHeads * kV + i]));
                const double r = node_out[i];
                sq_err += (g - r) * (g - r);
                sq_ref += r * r;
            }
        }
    }
    const double out_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    double sse = 0.0, ssr = 0.0;
    for (std::size_t i = 0; i < ref_path0_state.size(); ++i) {
        const double d = static_cast<double>(got_s0[i]) - ref_path0_state[i];
        sse += d * d;
        ssr += ref_path0_state[i] * ref_path0_state[i];
    }
    const double state_rms = std::sqrt(sse / std::max(ssr, 1e-30));
    // Verify committed q_conv state on lane 0 holds raw tokens [0, 6, 7] bit-for-bit.
    int conv_mismatch = 0;
    for (int s_i = 0; s_i < 3; ++s_i) {
        const int col = path0[s_i];
        for (int c = 0; c < kQW; ++c) {
            if (got_qs0[static_cast<std::size_t>(s_i) * kQW + c] !=
                h_q[static_cast<std::size_t>(col) * kQW + c]) {
                ++conv_mismatch;
            }
        }
    }
    std::printf("gdp_tree B=2 W=10: out_rms=%.3e commit_state_rms=%.3e conv_mismatch=%d\n",
                out_rms, state_rms, conv_mismatch);
    if (out_rms > 6e-3 || state_rms > 1e-4 || conv_mismatch != 0) {
        std::fprintf(stderr, "FAIL: gdp_tree oracle check failed\n");
        std::exit(1);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
    cudaFree(d_qs); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_qrec); cudaFree(d_krec); cudaFree(d_vrec);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_ssm);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_vc); cudaFree(d_dec); cudaFree(d_bet);
    cudaFree(d_out); cudaFree(d_tr); cudaFree(d_path0);
    cudaFree(d_qc_p); cudaFree(d_kc_p); cudaFree(d_vc_p);
    cudaFree(d_qr_p); cudaFree(d_kr_p); cudaFree(d_vr_p); cudaFree(d_s_p);
}

void run_batch_commit_case() {
    using namespace infernix::ops;
    // Verify bit-exact parity and speedup of gdp_commit_multilayer_batch +
    // gdp_conv_commit_multilayer_batch vs serial per-lane commits across B=8 lanes, L=32 layers.
    constexpr int kB      = 8;
    constexpr int kLayers = 32;
    constexpr int kHeads  = 24;
    constexpr int kK      = 128;
    constexpr int kV      = 64;
    constexpr int kH      = 3;
    constexpr int kWin    = 8;
    constexpr int kQW     = kHeads * kK;
    const std::size_t ssm_elems = static_cast<std::size_t>(kK) * kV * kHeads;

    GdpScanConfig cfg;
    cfg.heads       = kHeads;
    cfg.key_dim     = kK;
    cfg.value_dim   = kV;
    cfg.householder = kH;
    cfg.q_scale     = 1.0F / std::sqrt(static_cast<float>(kK));

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0F, 0.25F);

    std::vector<float> h_kn(static_cast<std::size_t>(kLayers) * kWin * kHeads * kH * kK);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kLayers) * kWin * kHeads * kH * kV);
    std::vector<float> h_dec(static_cast<std::size_t>(kLayers) * kWin * kHeads);
    std::vector<float> h_bet(static_cast<std::size_t>(kLayers) * kWin * kHeads * kH);
    std::vector<__nv_bfloat16> h_qrec(static_cast<std::size_t>(kLayers) * kWin * kQW);
    for (auto& x : h_kn) x = nd(rng) * 0.1F;
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_dec) x = 0.85F;
    for (auto& x : h_bet) x = 0.15F;
    for (auto& x : h_qrec) x = to_bf16(nd(rng));

    auto* d_kn   = dev_alloc<float>(h_kn.size());
    auto* d_v    = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_dec  = dev_alloc<float>(h_dec.size());
    auto* d_bet  = dev_alloc<float>(h_bet.size());
    auto* d_qrec = dev_alloc<__nv_bfloat16>(h_qrec.size());
    dev_upload(d_kn, h_kn);
    dev_upload(d_v, h_v);
    dev_upload(d_dec, h_dec);
    dev_upload(d_bet, h_bet);
    dev_upload(d_qrec, h_qrec);

    // Separate state pools for serial vs batched commit.
    auto* d_ssm_ser = dev_alloc<__half>(static_cast<std::size_t>(kB) * kLayers * ssm_elems);
    auto* d_ssm_bat = dev_alloc<__half>(static_cast<std::size_t>(kB) * kLayers * ssm_elems);
    auto* d_qc_ser  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kB) * kLayers * 3 * kQW);
    auto* d_qc_bat  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kB) * kLayers * 3 * kQW);
    cudaMemset(d_ssm_ser, 0, static_cast<std::size_t>(kB) * kLayers * ssm_elems * 2);
    cudaMemset(d_ssm_bat, 0, static_cast<std::size_t>(kB) * kLayers * ssm_elems * 2);
    cudaMemset(d_qc_ser, 0, static_cast<std::size_t>(kB) * kLayers * 3 * kQW * 2);
    cudaMemset(d_qc_bat, 0, static_cast<std::size_t>(kB) * kLayers * 3 * kQW * 2);

    std::uint64_t* d_ssm_ptrs_ser[kB];
    std::uint64_t* d_ssm_ptrs_bat[kB];
    std::uint64_t* d_qc_ptrs_ser[kB];
    std::uint64_t* d_qc_ptrs_bat[kB];
    GdpSsmCommitBatchDesc ssm_desc{};
    GdpConvCommitBatchDesc conv_desc{};
    const int kepts[kB] = {1, 2, 3, 4, 5, 2, 6, 3};
    for (int b = 0; b < kB; ++b) {
        std::vector<std::uint64_t> hs_s(kLayers), hs_b(kLayers), hq_s(kLayers), hq_b(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const std::size_t idx = static_cast<std::size_t>(b) * kLayers + l;
            hs_s[l] = reinterpret_cast<std::uint64_t>(d_ssm_ser + idx * ssm_elems);
            hs_b[l] = reinterpret_cast<std::uint64_t>(d_ssm_bat + idx * ssm_elems);
            hq_s[l] = reinterpret_cast<std::uint64_t>(d_qc_ser + idx * 3 * kQW);
            hq_b[l] = reinterpret_cast<std::uint64_t>(d_qc_bat + idx * 3 * kQW);
        }
        d_ssm_ptrs_ser[b] = dev_alloc<std::uint64_t>(kLayers);
        d_ssm_ptrs_bat[b] = dev_alloc<std::uint64_t>(kLayers);
        d_qc_ptrs_ser[b]  = dev_alloc<std::uint64_t>(kLayers);
        d_qc_ptrs_bat[b]  = dev_alloc<std::uint64_t>(kLayers);
        dev_upload(d_ssm_ptrs_ser[b], hs_s);
        dev_upload(d_ssm_ptrs_bat[b], hs_b);
        dev_upload(d_qc_ptrs_ser[b], hq_s);
        dev_upload(d_qc_ptrs_bat[b], hq_b);

        ssm_desc.k_norm_rec[b] = d_kn;
        ssm_desc.v_rec[b]      = d_v;
        ssm_desc.decay_rec[b]  = d_dec;
        ssm_desc.beta_rec[b]   = d_bet;
        ssm_desc.ssm_ptrs[b]   = d_ssm_ptrs_bat[b];
        ssm_desc.kept[b]       = kepts[b];

        conv_desc.in_rec[b]     = d_qrec;
        conv_desc.state_ptrs[b] = d_qc_ptrs_bat[b];
        conv_desc.kept[b]       = kepts[b];
    }

    for (int b = 0; b < kB; ++b) {
        gdp_conv_commit_multilayer(kLayers, kQW, 4, kepts[b], kWin, d_qrec, d_qc_ptrs_ser[b]);
        gdp_commit_multilayer(cfg, kLayers, kepts[b], kWin, d_kn, d_v, d_dec, d_bet,
                              d_ssm_ptrs_ser[b], nullptr, DType::FP16);
    }
    gdp_conv_commit_multilayer_batch(kLayers, kB, kQW, 4, kWin, conv_desc);
    gdp_commit_multilayer_batch(cfg, kLayers, kB, kWin, ssm_desc, nullptr, DType::FP16);
    cudaDeviceSynchronize();

    auto gs = dev_download(d_ssm_ser, static_cast<std::size_t>(kB) * kLayers * ssm_elems);
    auto gb = dev_download(d_ssm_bat, static_cast<std::size_t>(kB) * kLayers * ssm_elems);
    auto qs = dev_download(d_qc_ser, static_cast<std::size_t>(kB) * kLayers * 3 * kQW);
    auto qb = dev_download(d_qc_bat, static_cast<std::size_t>(kB) * kLayers * 3 * kQW);
    if (std::memcmp(gs.data(), gb.data(), gs.size() * 2) != 0 ||
        std::memcmp(qs.data(), qb.data(), qs.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL: gdp_commit_multilayer_batch mismatch vs serial\n");
        std::exit(1);
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    constexpr int kIters = 10;
    cudaEventRecord(e0);
    for (int it = 0; it < kIters; ++it) {
        for (int b = 0; b < kB; ++b) {
            gdp_conv_commit_multilayer(kLayers, kQW, 4, kepts[b], kWin, d_qrec, d_qc_ptrs_ser[b]);
            gdp_commit_multilayer(cfg, kLayers, kepts[b], kWin, d_kn, d_v, d_dec, d_bet,
                                  d_ssm_ptrs_ser[b], nullptr, DType::FP16);
        }
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms_ser = 0.0F;
    cudaEventElapsedTime(&ms_ser, e0, e1);

    cudaEventRecord(e0);
    for (int it = 0; it < kIters; ++it) {
        gdp_conv_commit_multilayer_batch(kLayers, kB, kQW, 4, kWin, conv_desc);
        gdp_commit_multilayer_batch(cfg, kLayers, kB, kWin, ssm_desc, nullptr, DType::FP16);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms_bat = 0.0F;
    cudaEventElapsedTime(&ms_bat, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    std::printf("gdp_commit B=%d L=%d: serial=%.3fms batched=%.3fms (%.2fx)\n",
                kB, kLayers, ms_ser / kIters, ms_bat / kIters, ms_ser / std::max(ms_bat, 1e-6F));

    for (int b = 0; b < kB; ++b) {
        cudaFree(d_ssm_ptrs_ser[b]); cudaFree(d_ssm_ptrs_bat[b]);
        cudaFree(d_qc_ptrs_ser[b]);  cudaFree(d_qc_ptrs_bat[b]);
    }
    cudaFree(d_kn); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_bet); cudaFree(d_qrec);
    cudaFree(d_ssm_ser); cudaFree(d_ssm_bat); cudaFree(d_qc_ser); cudaFree(d_qc_bat);
}

} // namespace

INFERNIX_OP_TEST(gdp_scan) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    run_case(1, 1, false);
    run_case(5, 3, false);
    run_case(8, 5, true);
    run_case(16, 7, false);
    run_case(64, 7, false);
    run_wy48_fused_case(128, false);
    run_wy48_fused_case(300, true);
    run_batched_lanes_case(3, 4);
    run_fp16_state_case(4, false);
    run_fp16_state_case(300, true);
    run_conv_fused_case();
    run_tree_case();
    run_batch_commit_case();
    std::printf("PASS: test_gdp_scan\n");
    return 0;
}
