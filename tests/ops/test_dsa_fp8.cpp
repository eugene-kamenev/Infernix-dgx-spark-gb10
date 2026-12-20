// NemoChonk FP8 E4M3FN DSA KV cache + FP8 indexer scores oracle test.
// Verifies dsa_quantize_fp8_rows, FP8 indexer_scores (TC d=128 + scalar fallback), and FP8
// dsa_attention_maybe_sparse (Flash-MQA D=256 H=16 split-K / non-split-K + general fallback)
// directly against independent FP64 oracles over the stored FP8 codes and scales.

#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
float from_fp8(std::uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = code;
    return static_cast<float>(f);
}

template <typename T>
T* dev_alloc(std::size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return p;
}

template <typename T>
void dev_up(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D failed\n");
        std::exit(1);
    }
}

template <typename T>
std::vector<T> dev_down(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy D2H failed\n");
        std::exit(1);
    }
    return out;
}

void check_quantize(int d, int rows) {
    std::mt19937 rng(101 + d * 7 + rows);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    std::vector<__nv_bfloat16> h_in(static_cast<std::size_t>(d) * rows);
    for (auto& v : h_in) v = to_bf16(nd(rng));

    auto* d_in  = dev_alloc<__nv_bfloat16>(h_in.size());
    auto* d_fp8 = dev_alloc<std::uint8_t>(h_in.size());
    auto* d_sc  = dev_alloc<float>(rows);
    dev_up(d_in, h_in);

    Tensor tin(d_in, DType::BF16, {d, rows});
    Tensor tfp8(d_fp8, DType::FP8_E4M3FN, {d, rows});
    Tensor tsc(d_sc, DType::FP32, {rows});
    infernix::ops::dsa_quantize_fp8_rows(tin, tfp8, tsc);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (quantize)\n");
        std::exit(1);
    }

    auto got_fp8 = dev_down(d_fp8, h_in.size());
    auto got_sc  = dev_down(d_sc, rows);
    double se = 0.0, sr = 0.0;
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(got_sc[r]) || got_sc[r] <= 0.0F) {
            std::fprintf(stderr, "FAIL: non-positive/non-finite FP8 scale at row %d\n", r);
            std::exit(1);
        }
        for (int i = 0; i < d; ++i) {
            const std::size_t idx = static_cast<std::size_t>(r) * d + i;
            const double ref      = from_bf16(h_in[idx]);
            const double dec      = static_cast<double>(from_fp8(got_fp8[idx])) * got_sc[r];
            se += (dec - ref) * (dec - ref);
            sr += ref * ref;
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("dsa_quantize_fp8 [%d, %d]: rel_rms=%.3e\n", d, rows, rel_rms);
    if (!std::isfinite(rel_rms) || rel_rms > 3.5e-2) {
        std::fprintf(stderr, "FAIL: dsa_quantize_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }
    cudaFree(d_in); cudaFree(d_fp8); cudaFree(d_sc);
}

void check_indexer_fp8(int heads, int d, int n, int T) {
    std::mt19937 rng(303 + heads * 13 + d * 5 + n + T);
    std::normal_distribution<float> nd(0.0F, 0.7F);
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(d) * heads * T);
    std::vector<__nv_bfloat16> h_k_bf16(static_cast<std::size_t>(d) * n);
    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(heads) * T);
    for (auto& v : h_q) v = to_bf16(nd(rng));
    for (auto& v : h_k_bf16) v = to_bf16(nd(rng));
    for (auto& v : h_w) v = to_bf16(nd(rng));
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(d)) * std::sqrt(static_cast<float>(heads)));

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_kb  = dev_alloc<__nv_bfloat16>(h_k_bf16.size());
    auto* d_k8  = dev_alloc<std::uint8_t>(h_k_bf16.size());
    auto* d_ks  = dev_alloc<float>(n);
    auto* d_w   = dev_alloc<__nv_bfloat16>(h_w.size());
    auto* d_out = dev_alloc<float>(static_cast<std::size_t>(n) * T);
    dev_up(d_q, h_q);
    dev_up(d_kb, h_k_bf16);
    dev_up(d_w, h_w);

    Tensor tq(d_q, DType::BF16, {d, heads, T});
    Tensor tkb(d_kb, DType::BF16, {d, n});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {d, n});
    Tensor tks(d_ks, DType::FP32, {n});
    Tensor tw(d_w, DType::BF16, {heads, T});
    Tensor tout(d_out, DType::FP32, {n, T});

    infernix::ops::dsa_quantize_fp8_rows(tkb, tk8, tks);
    infernix::ops::indexer_scores(tq, tk8, tw, tout, heads, d, wts_scale, nullptr, &tks);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (indexer_fp8)\n");
        std::exit(1);
    }

    auto h_k8  = dev_down(d_k8, h_k_bf16.size());
    auto h_ks  = dev_down(d_ks, n);
    auto h_out = dev_down(d_out, static_cast<std::size_t>(n) * T);

    // Independent FP64 oracle from stored FP8 codes & scales.
    double se = 0.0, sr = 0.0, max_abs = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int ki = 0; ki < n; ++ki) {
            double acc = 0.0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double qv = from_bf16(h_q[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                    const double kv = static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(ki) * d + i])) *
                                      static_cast<double>(h_ks[ki]);
                    dot += qv * kv;
                }
                const double w = from_bf16(to_bf16(from_bf16(h_w[h + heads * t]) * wts_scale));
                acc += std::max(dot, 0.0) * w;
            }
            const double got = h_out[static_cast<std::size_t>(t) * n + ki];
            const double diff = got - acc;
            max_abs = std::max(max_abs, std::abs(diff));
            se += diff * diff;
            sr += acc * acc;
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("indexer_scores_fp8 H=%d D=%d n=%d T=%d: rel_rms=%.3e max_abs=%.3e\n", heads, d, n,
                T, rel_rms, max_abs);
    if (!std::isfinite(rel_rms) || rel_rms > 2.0e-3) {
        std::fprintf(stderr, "FAIL: indexer_scores_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }
    cudaFree(d_q); cudaFree(d_kb); cudaFree(d_k8); cudaFree(d_ks); cudaFree(d_w); cudaFree(d_out);
}

void check_dsa_attn_fp8(int d, int heads, int n, int T, int topk, bool sparse) {
    std::mt19937 rng(505 + d * 3 + heads * 7 + n + T * 11 + topk);
    std::normal_distribution<float> nd(0.0F, 0.6F);
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(d) * heads * T);
    std::vector<__nv_bfloat16> h_kb(static_cast<std::size_t>(d) * n);
    std::vector<__nv_bfloat16> h_vb(static_cast<std::size_t>(d) * n);
    for (auto& v : h_q) v = to_bf16(nd(rng));
    for (auto& v : h_kb) v = to_bf16(nd(rng));
    for (auto& v : h_vb) v = to_bf16(nd(rng));
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    const int start_pos = n - T;

    std::vector<std::int32_t> h_idx;
    if (sparse) {
        h_idx.resize(static_cast<std::size_t>(topk) * T, -1);
        for (int t = 0; t < T; ++t) {
            const int lim = start_pos + t + 1;
            const int take = std::min(topk, lim);
            for (int j = 0; j < take; ++j) {
                h_idx[static_cast<std::size_t>(t) * topk + j] = (j * 7 + t * 3) % lim;
            }
        }
    }

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_kb  = dev_alloc<__nv_bfloat16>(h_kb.size());
    auto* d_vb  = dev_alloc<__nv_bfloat16>(h_vb.size());
    auto* d_k8  = dev_alloc<std::uint8_t>(h_kb.size());
    auto* d_v8  = dev_alloc<std::uint8_t>(h_vb.size());
    auto* d_ks  = dev_alloc<float>(n);
    auto* d_vs  = dev_alloc<float>(n);
    auto* d_out = dev_alloc<__nv_bfloat16>(h_q.size());
    std::int32_t* d_idx = sparse ? dev_alloc<std::int32_t>(h_idx.size()) : nullptr;

    dev_up(d_q, h_q); dev_up(d_kb, h_kb); dev_up(d_vb, h_vb);
    if (sparse) dev_up(d_idx, h_idx);

    Tensor tq(d_q, DType::BF16, {d, heads, T});
    Tensor tkb(d_kb, DType::BF16, {d, n});
    Tensor tvb(d_vb, DType::BF16, {d, n});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {d, n});
    Tensor tv8(d_v8, DType::FP8_E4M3FN, {d, n});
    Tensor tks(d_ks, DType::FP32, {n});
    Tensor tvs(d_vs, DType::FP32, {n});
    Tensor tout(d_out, DType::BF16, {d, heads, T});
    Tensor tidx;
    if (sparse) tidx = Tensor(d_idx, DType::I32, {topk, T});

    infernix::DeviceArena arena(32ULL << 20);
    infernix::ops::dsa_quantize_fp8_rows(tkb, tk8, tks);
    infernix::ops::dsa_quantize_fp8_rows(tvb, tv8, tvs);
    infernix::ops::dsa_attention_maybe_sparse(tq, tk8, tv8, sparse ? &tidx : nullptr, start_pos,
                                              tout, scale, nullptr, &arena, &tks, &tvs);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (dsa_attn_fp8)\n");
        std::exit(1);
    }

    auto h_k8  = dev_down(d_k8, h_kb.size());
    auto h_v8  = dev_down(d_v8, h_vb.size());
    auto h_ks  = dev_down(d_ks, n);
    auto h_vs  = dev_down(d_vs, n);
    auto h_out = dev_down(d_out, h_q.size());

    // Independent FP64 oracle from stored FP8 K/V codes & scales.
    double se = 0.0, sr = 0.0, max_abs = 0.0;
    const int k_cnt = sparse ? topk : n;
    std::vector<double> sc(k_cnt);
    for (int t = 0; t < T; ++t) {
        const int causal_len = std::min(n, start_pos + t + 1);
        for (int h = 0; h < heads; ++h) {
            double m = -1e300;
            for (int j = 0; j < k_cnt; ++j) {
                const int id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j]
                                      : (j < causal_len ? j : -1);
                if (id < 0 || id >= n) { sc[j] = -1e300; continue; }
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double qv = from_bf16(h_q[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                    const double kv = static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(id) * d + i])) *
                                      static_cast<double>(h_ks[id]);
                    dot += qv * kv;
                }
                sc[j] = dot * scale;
                m = std::max(m, sc[j]);
            }
            double l = 0.0;
            for (int j = 0; j < k_cnt; ++j) {
                sc[j] = sc[j] > -1e200 ? std::exp(sc[j] - m) : 0.0;
                l += sc[j];
            }
            const double inv = l > 0.0 ? 1.0 / l : 0.0;
            for (int i = 0; i < d; ++i) {
                double acc = 0.0;
                for (int j = 0; j < k_cnt; ++j) {
                    if (sc[j] == 0.0) continue;
                    const int id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                    const double vv = static_cast<double>(from_fp8(h_v8[static_cast<std::size_t>(id) * d + i])) *
                                      static_cast<double>(h_vs[id]);
                    acc += sc[j] * vv;
                }
                const double ref  = acc * inv;
                const double got  = from_bf16(h_out[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                const double diff = got - ref;
                max_abs = std::max(max_abs, std::abs(diff));
                se += diff * diff;
                sr += ref * ref;
            }
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("dsa_attn_fp8 D=%d H=%d n=%d T=%d sparse=%d: rel_rms=%.3e max_abs=%.3e\n", d, heads,
                n, T, sparse ? 1 : 0, rel_rms, max_abs);
    if (!std::isfinite(rel_rms) || rel_rms > 5.0e-3) {
        std::fprintf(stderr, "FAIL: dsa_attn_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }

    cudaFree(d_q); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_k8); cudaFree(d_v8);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_out);
    if (d_idx != nullptr) cudaFree(d_idx);
}

void check_indexer_pool_and_hier(int heads, int d, int n, int T, int start_pos, int top_k) {
    std::mt19937 rng(707 + n + T * 5 + start_pos);
    std::normal_distribution<float> nd(0.0F, 0.7F);
    const int n_blk = (T + 7) / 8;
    const int k_pool = top_k - 8;
    constexpr int kG = 8;
    const int n_coarse = n / kG;
    const int k_coarse = std::min(16, n_coarse);
    const int n_cand = k_coarse * kG + kG;
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(d)) * std::sqrt(static_cast<float>(heads)));

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(d) * heads * T);
    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(heads) * T);
    std::vector<__nv_bfloat16> h_kb(static_cast<std::size_t>(d) * n);
    for (auto& v : h_q) v = to_bf16(nd(rng));
    for (auto& v : h_w) v = to_bf16(std::abs(nd(rng)) + 0.1F);
    for (auto& v : h_kb) v = to_bf16(nd(rng));

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_w   = dev_alloc<__nv_bfloat16>(h_w.size());
    auto* d_kb  = dev_alloc<__nv_bfloat16>(h_kb.size());
    auto* d_k8  = dev_alloc<std::uint8_t>(h_kb.size());
    auto* d_ks  = dev_alloc<float>(n);
    auto* d_qb  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(d) * heads * n_blk);
    auto* d_wb  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(heads) * n_blk);
    auto* d_lb  = dev_alloc<std::int32_t>(n_blk);
    auto* d_clb = dev_alloc<std::int32_t>(n_blk);
    auto* d_flb = dev_alloc<std::int32_t>(n_blk);
    auto* d_kc  = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(d) * n_coarse);
    auto* d_cidx = dev_alloc<std::int32_t>(static_cast<std::size_t>(k_coarse) * n_blk);
    auto* d_fsc  = dev_alloc<float>(static_cast<std::size_t>(n_cand) * n_blk);
    auto* d_ib   = dev_alloc<std::int32_t>(static_cast<std::size_t>(k_pool) * n_blk);
    auto* d_out  = dev_alloc<std::int32_t>(static_cast<std::size_t>(top_k) * T);

    dev_up(d_q, h_q); dev_up(d_w, h_w); dev_up(d_kb, h_kb);

    Tensor tq(d_q, DType::BF16, {d, heads, T});
    Tensor tw(d_w, DType::BF16, {heads, T});
    Tensor tkb(d_kb, DType::BF16, {d, n});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {d, n});
    Tensor tks(d_ks, DType::FP32, {n});
    Tensor tqb(d_qb, DType::BF16, {d, heads, n_blk});
    Tensor twb(d_wb, DType::BF16, {heads, n_blk});
    Tensor tlb(d_lb, DType::I32, {n_blk});
    Tensor tclb(d_clb, DType::I32, {n_blk});
    Tensor tflb(d_flb, DType::I32, {n_blk});
    Tensor tkc(d_kc, DType::BF16, {d, n_coarse});
    Tensor tcidx(d_cidx, DType::I32, {k_coarse, n_blk});
    Tensor tfsc(d_fsc, DType::FP32, {n_cand, n_blk});
    Tensor tib(d_ib, DType::I32, {k_pool, n_blk});
    Tensor tout(d_out, DType::I32, {top_k, T});

    infernix::ops::dsa_quantize_fp8_rows(tkb, tk8, tks);
    infernix::ops::indexer_pool_q_blk8(tq, tw, tqb, twb, tlb, start_pos, nullptr, &tclb, kG, &tflb, n_cand);
    infernix::ops::indexer_pool_k_coarse(tk8, tkc, kG, nullptr, &tks);

    // Deterministic strictly-increasing coarse indices < pos0/8 per block.
    std::vector<std::int32_t> h_cidx(static_cast<std::size_t>(k_coarse) * n_blk, -1);
    for (int b = 0; b < n_blk; ++b) {
        const int max_cb = (start_pos + b * 8) / kG;
        for (int j = 0; j < k_coarse && j < max_cb; ++j) {
            h_cidx[static_cast<std::size_t>(b) * k_coarse + j] = (j * max_cb) / std::max(k_coarse, 1);
        }
    }
    dev_up(d_cidx, h_cidx);
    infernix::ops::indexer_scores_gathered(tqb, tk8, twb, tcidx, start_pos, kG, tfsc, heads, d,
                                           wts_scale, nullptr, &tks);
    // Test broadcast + remap with synthetic ascending fine slots [0..k_pool-1].
    std::vector<std::int32_t> h_ib(static_cast<std::size_t>(k_pool) * n_blk);
    for (int b = 0; b < n_blk; ++b) {
        for (int j = 0; j < k_pool; ++j) h_ib[static_cast<std::size_t>(b) * k_pool + j] = j;
    }
    dev_up(d_ib, h_ib);
    infernix::ops::indexer_broadcast_blk8_idx(tib, tout, start_pos, nullptr, &tcidx, kG);

    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (indexer_pool_and_hier)\n");
        std::exit(1);
    }

    auto h_k8  = dev_down(d_k8, h_kb.size());
    auto h_ks  = dev_down(d_ks, n);
    auto h_qb  = dev_down(d_qb, static_cast<std::size_t>(d) * heads * n_blk);
    auto h_wb  = dev_down(d_wb, static_cast<std::size_t>(heads) * n_blk);
    auto h_kc  = dev_down(d_kc, static_cast<std::size_t>(d) * n_coarse);
    auto h_fsc = dev_down(d_fsc, static_cast<std::size_t>(n_cand) * n_blk);
    auto h_out = dev_down(d_out, static_cast<std::size_t>(top_k) * T);

    // 1. Oracle for indexer_pool_k_coarse.
    double k_se = 0.0, k_sr = 0.0;
    for (int cb = 0; cb < n_coarse; ++cb) {
        for (int i = 0; i < d; ++i) {
            double acc = 0.0;
            for (int g = 0; g < kG; ++g) {
                const int row = cb * kG + g;
                acc += static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(row) * d + i])) *
                       static_cast<double>(h_ks[row]);
            }
            const double ref = acc / kG;
            const double got = from_bf16(h_kc[static_cast<std::size_t>(cb) * d + i]);
            k_se += (got - ref) * (got - ref);
            k_sr += ref * ref;
        }
    }
    const double kc_rms = std::sqrt(k_se / std::max(k_sr, 1e-30));

    // 2. Oracle for indexer_scores_gathered (FP64 exact from stored pooled Q, W, FP8 K+scales).
    double f_se = 0.0, f_sr = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        const int pos0 = start_pos + b * 8;
        const int tbase = pos0 & ~(kG - 1);
        const int tcnt  = pos0 & (kG - 1);
        for (int c = 0; c < n_cand; ++c) {
            int kid = -1;
            if (c < k_coarse * kG) {
                const int cb = h_cidx[static_cast<std::size_t>(b) * k_coarse + (c / kG)];
                if (cb >= 0 && cb * kG + (c % kG) < pos0) kid = cb * kG + (c % kG);
            } else {
                const int toff = c - k_coarse * kG;
                if (toff < tcnt) kid = tbase + toff;
            }
            const float got = h_fsc[static_cast<std::size_t>(b) * n_cand + c];
            if (kid < 0) {
                if (!std::isnan(got)) {
                    std::fprintf(stderr, "FAIL: expected NaN for invalid gathered slot b=%d c=%d\n", b, c);
                    std::exit(1);
                }
                continue;
            }
            double acc = 0.0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double qv = from_bf16(h_qb[(static_cast<std::size_t>(b) * heads + h) * d + i]);
                    const double kv = static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(kid) * d + i])) *
                                      static_cast<double>(h_ks[kid]);
                    dot += qv * kv;
                }
                const double w = from_bf16(to_bf16(from_bf16(h_wb[static_cast<std::size_t>(b) * heads + h]) * wts_scale));
                acc += std::max(dot, 0.0) * w;
            }
            f_se += (got - acc) * (got - acc);
            f_sr += acc * acc;
        }
    }
    const double fs_rms = std::sqrt(f_se / std::max(f_sr, 1e-30));

    // 3. Strict causality & local-key preservation check on broadcast output.
    for (int t = 0; t < T; ++t) {
        const int causal_len = start_pos + t + 1;
        const int b = t / 8;
        const int r = t % 8;
        const int pos0 = start_pos + b * 8;
        int prev = -1;
        for (int j = 0; j < top_k; ++j) {
            const int id = h_out[static_cast<std::size_t>(t) * top_k + j];
            if (id >= 0) {
                if (id >= causal_len || id <= prev) {
                    std::fprintf(stderr, "FAIL: causality/order violated t=%d j=%d id=%d prev=%d clen=%d\n",
                                 t, j, id, prev, causal_len);
                    std::exit(1);
                }
                prev = id;
            }
        }
        if (causal_len > top_k) {
            for (int loc = 0; loc <= r; ++loc) {
                if (h_out[static_cast<std::size_t>(t) * top_k + k_pool + loc] != pos0 + loc) {
                    std::fprintf(stderr, "FAIL: missing local key t=%d loc=%d\n", t, loc);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("indexer_pool_hier H=%d D=%d n=%d T=%d pos=%d: kc_rms=%.3e fs_rms=%.3e\n", heads, d,
                n, T, start_pos, kc_rms, fs_rms);
    if (!std::isfinite(kc_rms) || kc_rms > 1.0e-2 || !std::isfinite(fs_rms) || fs_rms > 1.0e-5) {
        std::fprintf(stderr, "FAIL: indexer_pool_hier rms out of bounds\n");
        std::exit(1);
    }

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_kb); cudaFree(d_k8); cudaFree(d_ks);
    cudaFree(d_qb); cudaFree(d_wb); cudaFree(d_lb); cudaFree(d_clb); cudaFree(d_flb);
    cudaFree(d_kc); cudaFree(d_cidx); cudaFree(d_fsc); cudaFree(d_ib); cudaFree(d_out);
}

void check_qsa_prepare_fused() {
    constexpr int kKd = 256, kId = 128, kRows = 29;
    std::mt19937 rng(808);
    std::normal_distribution<float> nd(0.0F, 1.2F);
    auto mk = [&](std::size_t n) {
        std::vector<__nv_bfloat16> v(n);
        for (auto& x : v) x = to_bf16(nd(rng));
        return v;
    };
    auto h_k   = mk(static_cast<std::size_t>(kKd) * kRows);
    auto h_v   = mk(static_cast<std::size_t>(kKd) * kRows);
    auto h_ik  = mk(static_cast<std::size_t>(kId) * kRows);
    auto h_lnw = mk(kId);
    auto h_lnb = mk(kId);

    auto* d_k   = dev_alloc<__nv_bfloat16>(h_k.size()); dev_up(d_k, h_k);
    auto* d_v   = dev_alloc<__nv_bfloat16>(h_v.size()); dev_up(d_v, h_v);
    auto* d_ik  = dev_alloc<__nv_bfloat16>(h_ik.size()); dev_up(d_ik, h_ik);
    auto* d_lnw = dev_alloc<__nv_bfloat16>(kId); dev_up(d_lnw, h_lnw);
    auto* d_lnb = dev_alloc<__nv_bfloat16>(kId); dev_up(d_lnb, h_lnb);

    auto* d_k8   = dev_alloc<std::uint8_t>(h_k.size());
    auto* d_v8   = dev_alloc<std::uint8_t>(h_v.size());
    auto* d_ik8  = dev_alloc<std::uint8_t>(h_ik.size());
    auto* d_ks   = dev_alloc<float>(kRows);
    auto* d_vs   = dev_alloc<float>(kRows);
    auto* d_iks  = dev_alloc<float>(kRows);

    Tensor tk(d_k, DType::BF16, {kKd, kRows}), tv(d_v, DType::BF16, {kKd, kRows});
    Tensor tik(d_ik, DType::BF16, {kId, kRows});
    Tensor tlnw(d_lnw, DType::BF16, {kId}), tlnb(d_lnb, DType::BF16, {kId});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {kKd, kRows}), tv8(d_v8, DType::FP8_E4M3FN, {kKd, kRows});
    Tensor tik8(d_ik8, DType::FP8_E4M3FN, {kId, kRows});
    Tensor tks(d_ks, DType::FP32, {kRows}), tvs(d_vs, DType::FP32, {kRows});
    Tensor tiks(d_iks, DType::FP32, {kRows});

    infernix::ops::dsa_append_kvi_fused(tk, tv, tik, &tlnw, &tlnb, 1.0e-6F, tk8, tv8, tik8, &tks,
                                        &tvs, &tiks);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (dsa_append_kvi_fused)\n");
        std::exit(1);
    }
    // Check fused LayerNorm + FP8 quantize against FP64 LayerNorm oracle.
    auto g_ik8 = dev_down(d_ik8, h_ik.size());
    auto g_iks = dev_down(d_iks, kRows);
    double se = 0.0, sr = 0.0;
    for (int r = 0; r < kRows; ++r) {
        double mean = 0.0;
        for (int i = 0; i < kId; ++i) mean += from_bf16(h_ik[static_cast<std::size_t>(r) * kId + i]);
        mean /= kId;
        double var = 0.0;
        for (int i = 0; i < kId; ++i) {
            const double d = from_bf16(h_ik[static_cast<std::size_t>(r) * kId + i]) - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / kId + 1.0e-6);
        for (int i = 0; i < kId; ++i) {
            const double ref =
                (from_bf16(h_ik[static_cast<std::size_t>(r) * kId + i]) - mean) * inv *
                    from_bf16(h_lnw[i]) +
                from_bf16(h_lnb[i]);
            const double got = static_cast<double>(from_fp8(g_ik8[static_cast<std::size_t>(r) * kId + i])) *
                               static_cast<double>(g_iks[r]);
            se += (got - ref) * (got - ref);
            sr += ref * ref;
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));

    // Also test batched multi-lane dsa_batch_append_kvi (4 lanes x 3 tokens = 12 rows).
    constexpr int kLanes = 4, kTpl = 3, kTot = kLanes * kTpl;
    infernix::ops::DsaBatchCacheTargets tgts;
    std::vector<std::uint8_t*> bk(kLanes), bv(kLanes), bik(kLanes);
    std::vector<float*> bks(kLanes), bvs(kLanes), biks(kLanes);
    for (int b = 0; b < kLanes; ++b) {
        bk[b]   = dev_alloc<std::uint8_t>(kKd * kTpl);
        bv[b]   = dev_alloc<std::uint8_t>(kKd * kTpl);
        bik[b]  = dev_alloc<std::uint8_t>(kId * kTpl);
        bks[b]  = dev_alloc<float>(kTpl);
        bvs[b]  = dev_alloc<float>(kTpl);
        biks[b] = dev_alloc<float>(kTpl);
        tgts.k_dst[b]   = bk[b];
        tgts.v_dst[b]   = bv[b];
        tgts.ik_dst[b]  = bik[b];
        tgts.ks_dst[b]  = bks[b];
        tgts.vs_dst[b]  = bvs[b];
        tgts.iks_dst[b] = biks[b];
    }
    Tensor tk12(d_k, DType::BF16, {kKd, kTot}), tv12(d_v, DType::BF16, {kKd, kTot});
    Tensor tik12(d_ik, DType::BF16, {kId, kTot});
    infernix::ops::dsa_batch_append_kvi(kLanes, kTpl, tk12, tv12, tik12, tgts, true, true);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (dsa_batch_append_kvi)\n");
        std::exit(1);
    }
    auto ref_k8 = dev_down(d_k8, h_k.size());
    auto ref_ks = dev_down(d_ks, kRows);
    for (int b = 0; b < kLanes; ++b) {
        auto gk = dev_down(bk[b], kKd * kTpl);
        auto gs = dev_down(bks[b], kTpl);
        if (std::memcmp(gk.data(), ref_k8.data() + static_cast<std::size_t>(b * kTpl) * kKd,
                        kKd * kTpl) != 0 ||
            std::memcmp(gs.data(), ref_ks.data() + b * kTpl, kTpl * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: dsa_batch_append_kvi mismatch lane %d\n", b);
            std::exit(1);
        }
        cudaFree(bk[b]); cudaFree(bv[b]); cudaFree(bik[b]);
        cudaFree(bks[b]); cudaFree(bvs[b]); cudaFree(biks[b]);
    }
    std::printf("qsa_prepare_fused: ik_ln_fp8 rel_rms=%.3e (batch exact)\n", rel_rms);
    if (!std::isfinite(rel_rms) || rel_rms > 4.0e-2) {
        std::fprintf(stderr, "FAIL: qsa_prepare_fused rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ik); cudaFree(d_lnw); cudaFree(d_lnb);
    cudaFree(d_k8); cudaFree(d_v8); cudaFree(d_ik8);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_iks);
}

void check_indexer_topk_radix() {
    auto run_case = [](int clen, int T, int topk, int offset, bool equal_scores, bool insert_nan,
                       bool use_blocks, const char* tag) {
        std::mt19937 rng(0x5EED1234U + static_cast<std::uint32_t>(clen) * 17U +
                         static_cast<std::uint32_t>(equal_scores) * 3U);
        std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
        std::vector<float> scores(static_cast<std::size_t>(clen) * T);
        for (float& v : scores) v = equal_scores ? 1.25F : dist(rng);
        if (insert_nan) {
            for (int t = 0; t < T; ++t) {
                scores[static_cast<std::size_t>(clen) * t + t] = NAN;
                if (clen > 100 + t) scores[static_cast<std::size_t>(clen) * t + 100 + t] = NAN;
            }
        }
        std::vector<std::int32_t> lens(T);
        for (int t = 0; t < T; ++t) lens[t] = clen - (t % 3);
        const int nb = (clen + 7) / 8;
        std::vector<std::uint8_t> blocks;
        if (use_blocks) {
            blocks.resize(static_cast<std::size_t>(nb) * T);
            for (std::uint8_t& b : blocks) b = static_cast<std::uint8_t>(rng() & 1U);
        }

        auto* d_s = dev_alloc<float>(scores.size());
        auto* d_l = dev_alloc<std::int32_t>(lens.size());
        auto* d_b = dev_alloc<std::uint8_t>(blocks.empty() ? 1 : blocks.size());
        auto* d_o = dev_alloc<std::int32_t>(static_cast<std::size_t>(topk) * T);
        dev_up(d_s, scores);
        dev_up(d_l, lens);
        if (!blocks.empty()) dev_up(d_b, blocks);

        const Tensor tS(d_s, DType::FP32, {clen, T});
        const Tensor tL(d_l, DType::I32, {T, 1});
        const Tensor tB(d_b, DType::U8, {nb, T});
        Tensor tO(d_o, DType::I32, {topk, T});
        infernix::ops::indexer_topk(tS, tL, use_blocks ? &tB : nullptr, tO, topk, offset);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "CUDA sync failed (indexer_topk %s)\n", tag);
            std::exit(1);
        }
        const auto got = dev_down(d_o, static_cast<std::size_t>(topk) * T);

        // Independent exact oracle: (score desc, position asc), then ascending output order.
        for (int t = 0; t < T; ++t) {
            struct Cand {
                double v;
                int d;
            };
            std::vector<Cand> cand;
            cand.reserve(static_cast<std::size_t>(clen));
            for (int d = 0; d < clen; ++d) {
                const float raw = scores[static_cast<std::size_t>(clen) * t + d];
                const bool blocked =
                    use_blocks && blocks[static_cast<std::size_t>(nb) * t + (d >> 3)] == 0;
                const bool reachable = d < lens[t] && !blocked;
                if (reachable && std::isnan(raw)) continue;
                cand.push_back({reachable ? static_cast<double>(raw) : -INFINITY, d});
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.d < b.d;
            });
            const int take = std::min<int>(topk, static_cast<int>(cand.size()));
            std::vector<int> pos;
            pos.reserve(static_cast<std::size_t>(take));
            for (int i = 0; i < take; ++i) pos.push_back(cand[static_cast<std::size_t>(i)].d);
            std::sort(pos.begin(), pos.end());
            for (int j = 0; j < topk; ++j) {
                const std::int32_t want =
                    (j < take && pos[static_cast<std::size_t>(j)] < lens[t])
                        ? pos[static_cast<std::size_t>(j)] + offset
                        : -1;
                const std::int32_t g = got[static_cast<std::size_t>(topk) * t + j];
                if (g != want) {
                    std::fprintf(stderr, "FAIL: indexer_topk %s t=%d j=%d got=%d want=%d\n", tag, t,
                                 j, g, want);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_s);
        cudaFree(d_l);
        cudaFree(d_b);
        cudaFree(d_o);
    };

    run_case(2049, 4, 2048, 0, false, false, false, "clen=2049_normal");
    run_case(2064, 2, 2048, 16, true, true, false, "clen=2064_ties_nan");
    run_case(8192, 4, 2048, 0, false, true, false, "clen=8192_nan");
    run_case(16384, 4, 2048, 0, false, false, false, "clen=16384_normal");
    run_case(4096, 4, 2048, 8, true, false, true, "clen=4096_blocks_ties");
    std::printf("indexer_topk_radix: exact PASS\n");
}

void check_indexer_expand_cached_idx() {
    constexpr int kTopK = 2048;
    constexpr int kHist = 2032;
    constexpr int kBasePos = 8192;
    std::vector<std::int32_t> h_cached(kTopK, -1);
    for (int i = 0; i < kHist - 2; ++i) h_cached[i] = i * 4;
    // Leave trailing 2 historical entries as -1 to exercise -1 preservation.
    auto* d_cached = dev_alloc<std::int32_t>(kTopK);
    dev_up(d_cached, h_cached);

    for (const int T : {1, 4}) {
        for (const int pos : {kBasePos, kBasePos + 3, kBasePos + 12}) {
            auto* d_out = dev_alloc<std::int32_t>(static_cast<std::size_t>(kTopK) * T);
            const Tensor tC(d_cached, DType::I32, {kTopK});
            Tensor tO(d_out, DType::I32, {kTopK, T});
            infernix::ops::indexer_expand_cached_idx(tC, tO, kHist, kBasePos, pos);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "CUDA sync failed (indexer_expand_cached_idx)\n");
                std::exit(1);
            }
            const auto got = dev_down(d_out, static_cast<std::size_t>(kTopK) * T);
            for (int t = 0; t < T; ++t) {
                const int recent = (pos + t) - kBasePos + 1;
                for (int j = 0; j < kTopK; ++j) {
                    std::int32_t want = -1;
                    if (j < kHist) {
                        want = h_cached[j];
                    } else if (j < kHist + recent) {
                        want = kBasePos + (j - kHist);
                    }
                    const std::int32_t g = got[static_cast<std::size_t>(kTopK) * t + j];
                    if (g != want) {
                        std::fprintf(stderr,
                                     "FAIL: indexer_expand_cached_idx T=%d pos=%d t=%d j=%d "
                                     "got=%d want=%d\n",
                                     T, pos, t, j, g, want);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_out);
        }
    }
    cudaFree(d_cached);
    std::printf("indexer_expand_cached_idx: exact PASS\n");
}

} // namespace

INFERNIX_OP_TEST(dsa_fp8) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    check_quantize(128, 513);
    check_quantize(256, 513);
    check_indexer_fp8(4, 128, 513, 1);
    check_indexer_fp8(4, 128, 1029, 4);
    check_indexer_fp8(4, 128, 1029, 17);
    check_indexer_fp8(4, 64, 129, 5);
    check_indexer_pool_and_hier(4, 128, 512, 35, 259, 64);
    check_indexer_pool_and_hier(4, 128, 256, 20, 44, 64);
    check_qsa_prepare_fused();
    check_indexer_topk_radix();
    check_indexer_expand_cached_idx();
    check_dsa_attn_fp8(256, 16, 256, 4, 256, false);
    check_dsa_attn_fp8(256, 16, 513, 4, 128, true);
    check_dsa_attn_fp8(256, 16, 513, 16, 128, true);
    check_dsa_attn_fp8(64, 4, 65, 3, 32, true);
    std::printf("PASS: test_dsa_fp8\n");
    return 0;
}
