// Independent FP64 oracle test for NemoChonk DSA Flash-MQA attention (D=256, H=16).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"
#include "ops/op_family.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::WorkspaceArena;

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

int run_case(std::int32_t tokens, std::int32_t n, std::int32_t topk, bool sparse,
             bool use_arena, std::uint32_t seed) {
    constexpr std::int32_t kD = 256;
    constexpr std::int32_t kH = 16;
    const float scale         = 1.0F / std::sqrt(static_cast<float>(kD));
    const std::int32_t start_pos = std::max<std::int32_t>(0, n - tokens);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kD) * kH * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kD) * n);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kD) * n);
    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));

    std::vector<std::int32_t> h_idx;
    if (sparse) {
        h_idx.resize(static_cast<std::size_t>(topk) * tokens, -1);
        std::uniform_int_distribution<int> id_dist(0, n - 1);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::int32_t causal_len = std::min(n, start_pos + t + 1);
            const std::int32_t valid = std::min(topk, causal_len);
            for (std::int32_t j = 0; j < valid; ++j) {
                h_idx[t * topk + j] = (j % 7 == 0 && j + 1 < valid) ? -1 : (id_dist(rng) % causal_len);
            }
        }
    }

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k   = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v   = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_out = dev_alloc<__nv_bfloat16>(h_q.size());
    std::int32_t* d_idx = nullptr;
    dev_upload(d_q, h_q);
    dev_upload(d_k, h_k);
    dev_upload(d_v, h_v);
    if (sparse) {
        d_idx = dev_alloc<std::int32_t>(h_idx.size());
        dev_upload(d_idx, h_idx);
    }

    Tensor tq(d_q, DType::BF16, {kD, kH, tokens});
    Tensor tk(d_k, DType::BF16, {kD, n});
    Tensor tv(d_v, DType::BF16, {kD, n});
    Tensor tout(d_out, DType::BF16, {kD, kH, tokens});
    Tensor tidx;
    if (sparse) tidx = Tensor(d_idx, DType::I32, {topk, tokens});

    WorkspaceArena arena(16ULL << 20);
    infernix::ops::dsa_attention_maybe_sparse(
        tq, tk, tv, sparse ? &tidx : nullptr, start_pos, tout, scale, nullptr,
        use_arena ? &arena : nullptr);
    cudaDeviceSynchronize();
    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    auto got = dev_download(d_out, h_q.size());

    // Independent FP64 oracle (check all tokens for small n/T, sample up to 8 tokens for 4096).
    const std::int32_t step = tokens > 8 ? std::max<std::int32_t>(1, tokens / 8) : 1;
    double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
    for (std::int32_t t = 0; t < tokens; t += step) {
        const std::int32_t causal_len = std::min(n, start_pos + t + 1);
        const std::int32_t active_k   = sparse ? topk : causal_len;
        std::vector<double> scores(active_k, -INFINITY);
        for (std::int32_t h = 0; h < kH; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(t) * kH + h) * kD;
            double m = -INFINITY;
            for (std::int32_t j = 0; j < active_k; ++j) {
                const std::int32_t id = sparse ? h_idx[t * topk + j] : j;
                if (id < 0 || id >= n) {
                    scores[j] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                const std::size_t k_off = static_cast<std::size_t>(id) * kD;
                for (std::int32_t d = 0; d < kD; ++d) {
                    dot += static_cast<double>(from_bf16(h_q[q_off + d])) *
                           static_cast<double>(from_bf16(h_k[k_off + d]));
                }
                const double s = dot * static_cast<double>(scale);
                scores[j] = s;
                if (s > m) m = s;
            }
            double l = 0.0;
            for (std::int32_t j = 0; j < active_k; ++j) {
                if (std::isfinite(scores[j])) {
                    scores[j] = std::exp(scores[j] - m);
                    l += scores[j];
                } else {
                    scores[j] = 0.0;
                }
            }
            const double inv = l > 0.0 ? 1.0 / l : 0.0;
            for (std::int32_t d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    if (scores[j] == 0.0) continue;
                    const std::int32_t id = sparse ? h_idx[t * topk + j] : j;
                    acc += scores[j] * static_cast<double>(from_bf16(h_v[static_cast<std::size_t>(id) * kD + d]));
                }
                const double ref = acc * inv;
                const double g   = static_cast<double>(from_bf16(got[q_off + d]));
                const double err_v = g - ref;
                max_abs = std::max(max_abs, std::abs(err_v));
                sq_err += err_v * err_v;
                sq_ref += ref * ref;
            }
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("dsa_attention T=%3d n=%4d topk=%4d %s %s: rel_rms=%.3e max_abs=%.3e\n",
                tokens, n, topk, sparse ? "sparse" : "causal",
                use_arena ? "splitK" : "single", rel_rms, max_abs);

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    if (d_idx) cudaFree(d_idx);

    if (rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
        std::fprintf(stderr, "FAIL: rel_rms too high\n");
        return 1;
    }
    return 0;
}

} // namespace

INFERNIX_OP_TEST(dsa_attention) {
    if (run_case(1, 16, 16, false, false, 1) != 0) return 1;
    if (run_case(1, 100, 100, false, true, 2) != 0) return 1;
    if (run_case(5, 2048, 2048, false, true, 3) != 0) return 1;
    if (run_case(5, 4096, 256, true, true, 4) != 0) return 1;
    if (run_case(32, 100, 64, true, false, 5) != 0) return 1;
    if (run_case(128, 2048, 2048, false, false, 6) != 0) return 1;
    return 0;
}
