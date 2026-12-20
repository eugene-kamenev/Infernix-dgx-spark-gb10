// Pixtral / Mistral3 vision Ops oracle test:
//   1. pixtral_rope_2d: Mistral native complex-interleaved axial 2D RoPE vs naive FP64 oracle.
//   2. pixtral_patch_merge_unfold: channel-outer 2x2 spatial unfold (F.unfold) vs exact bit oracle.
//   3. softmax_attention (D=128, H=16, scale=1/sqrt(128)): BF16 TC flash attention vs FP64 oracle.

#include "infernix/ops/pixtral_vision.h"
#include "infernix/ops/softmax_attention.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ops/op_family.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

void require(bool ok, const char* msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

void test_pixtral_rope_2d(std::int32_t height, std::int32_t width, std::int32_t heads,
                          std::int32_t head_dim, float theta) {
    const std::int32_t tokens = height * width;
    const std::size_t elems   = static_cast<std::size_t>(head_dim) * heads * tokens;
    std::mt19937 rng(static_cast<std::uint32_t>(height * 1009 + width * 37 + head_dim));
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);

    std::vector<__nv_bfloat16> hq(elems), hk(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        hq[i] = to_bf16(dist(rng));
        hk[i] = to_bf16(dist(rng));
    }

    // Naive FP64 complex-interleaved axial 2D RoPE oracle.
    const int axis_r = head_dim / 4;
    std::vector<double> inv(head_dim / 2);
    for (int i = 0; i < axis_r; ++i) {
        inv[i]          = std::pow(static_cast<double>(theta), -static_cast<double>(4 * i) / head_dim);
        inv[axis_r + i] = std::pow(static_cast<double>(theta), -static_cast<double>(4 * i + 2) / head_dim);
    }
    auto eval_oracle = [&](const std::vector<__nv_bfloat16>& in) {
        std::vector<double> out(elems);
        for (int t = 0; t < tokens; ++t) {
            const int r = t / width;
            const int c = t % width;
            for (int h = 0; h < heads; ++h) {
                for (int j = 0; j < head_dim / 2; ++j) {
                    const double angle = static_cast<double>(j < axis_r ? r : c) * inv[j];
                    const double co    = std::cos(angle);
                    const double si    = std::sin(angle);
                    const std::size_t base =
                        (static_cast<std::size_t>(t) * heads + h) * head_dim + 2 * j;
                    const double x0 = static_cast<double>(from_bf16(in[base]));
                    const double x1 = static_cast<double>(from_bf16(in[base + 1]));
                    out[base]       = x0 * co - x1 * si;
                    out[base + 1]   = x0 * si + x1 * co;
                }
            }
        }
        return out;
    };
    const std::vector<double> ref_q = eval_oracle(hq);
    const std::vector<double> ref_k = eval_oracle(hk);

    __nv_bfloat16* dq = nullptr;
    __nv_bfloat16* dk = nullptr;
    CUDA_CHECK(cudaMalloc(&dq, elems * 2));
    CUDA_CHECK(cudaMalloc(&dk, elems * 2));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), elems * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), elems * 2, cudaMemcpyHostToDevice));

    Tensor tq(dq, DType::BF16, {head_dim, heads, tokens});
    Tensor tk(dk, DType::BF16, {head_dim, heads, tokens});
    infernix::ops::pixtral_rope_2d(tq, tk, height, width, theta, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_q(elems), got_k(elems);
    CUDA_CHECK(cudaMemcpy(got_q.data(), dq, elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k.data(), dk, elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dq));
    CUDA_CHECK(cudaFree(dk));

    double max_err = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < elems; ++i) {
        const double eq = std::abs(static_cast<double>(from_bf16(got_q[i])) - ref_q[i]);
        const double ek = std::abs(static_cast<double>(from_bf16(got_k[i])) - ref_k[i]);
        max_err = std::max({max_err, eq, ek});
        sum_sq += eq * eq + ek * ek;
        ref_sq += ref_q[i] * ref_q[i] + ref_k[i] * ref_k[i];
    }
    const double rel_rms = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
    std::printf("pixtral_rope_2d (%dx%d, H=%d, D=%d): max_err=%.4e rel_rms=%.4e\n", height, width,
                heads, head_dim, max_err, rel_rms);
    require(max_err < 2.5e-2 && rel_rms < 5.0e-3, "pixtral_rope_2d exceeded FP64 oracle bound");
}

void test_pixtral_patch_merge_unfold(std::int32_t height, std::int32_t width, std::int32_t d_dim,
                                     std::int32_t merge_size) {
    const std::int32_t tokens = height * width;
    const std::int32_t h_m    = height / merge_size;
    const std::int32_t w_m    = width / merge_size;
    const std::int32_t m2     = merge_size * merge_size;
    const std::size_t elems   = static_cast<std::size_t>(d_dim) * tokens;

    std::vector<std::uint16_t> hx(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        hx[i] = static_cast<std::uint16_t>((i * 2654435761U) >> 16);
    }

    // Exact F.unfold channel-outer oracle.
    std::vector<std::uint16_t> ref(elems);
    for (int rm = 0; rm < h_m; ++rm) {
        for (int cm = 0; cm < w_m; ++cm) {
            const std::size_t m_idx = static_cast<std::size_t>(rm) * w_m + cm;
            for (int d = 0; d < d_dim; ++d) {
                int k = 0;
                for (int ky = 0; ky < merge_size; ++ky) {
                    for (int kx = 0; kx < merge_size; ++kx) {
                        const std::size_t t =
                            static_cast<std::size_t>(rm * merge_size + ky) * width +
                            (cm * merge_size + kx);
                        ref[m_idx * d_dim * m2 + static_cast<std::size_t>(d) * m2 + k++] =
                            hx[t * d_dim + d];
                    }
                }
            }
        }
    }

    std::uint16_t* dx = nullptr;
    std::uint16_t* dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, elems * 2));
    CUDA_CHECK(cudaMalloc(&dy, elems * 2));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), elems * 2, cudaMemcpyHostToDevice));

    Tensor tx(dx, DType::BF16, {d_dim, tokens});
    Tensor ty(dy, DType::BF16, {d_dim * m2, h_m * w_m});
    infernix::ops::pixtral_patch_merge_unfold(tx, ty, height, width, merge_size, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> got(elems);
    CUDA_CHECK(cudaMemcpy(got.data(), dy, elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));

    require(got == ref, "pixtral_patch_merge_unfold: bit mismatch against exact unfold oracle");
    std::printf("pixtral_patch_merge_unfold (%dx%d, D=%d, M=%d): EXACT BIT MATCH\n", height, width,
                d_dim, merge_size);
}

void test_softmax_attention_d128(std::int32_t tokens) {
    constexpr std::int32_t D     = 128;
    constexpr std::int32_t H     = 16;
    const float scale            = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const std::size_t elems      = static_cast<std::size_t>(D) * H * tokens;

    std::mt19937 rng(static_cast<std::uint32_t>(7001 + tokens));
    std::uniform_real_distribution<float> dist(-0.75F, 0.75F);
    std::vector<__nv_bfloat16> hq(elems), hk(elems), hv(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        hq[i] = to_bf16(dist(rng));
        hk[i] = to_bf16(dist(rng));
        hv[i] = to_bf16(dist(rng));
    }

    __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    CUDA_CHECK(cudaMalloc(&dq, elems * 2));
    CUDA_CHECK(cudaMalloc(&dk, elems * 2));
    CUDA_CHECK(cudaMalloc(&dv, elems * 2));
    CUDA_CHECK(cudaMalloc(&dout, elems * 2));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), elems * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), elems * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, hv.data(), elems * 2, cudaMemcpyHostToDevice));

    infernix::DeviceArena arena(1ULL << 20);
    Tensor tq(dq, DType::BF16, {D, H, tokens});
    Tensor tk(dk, DType::BF16, {D, H, tokens});
    Tensor tv(dv, DType::BF16, {D, H, tokens});
    Tensor tout(dout, DType::BF16, {D, H, tokens});
    infernix::ops::softmax_attention(tq, tk, tv, {D, H, H}, scale, arena, tout, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got(elems);
    CUDA_CHECK(cudaMemcpy(got.data(), dout, elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dq));
    CUDA_CHECK(cudaFree(dk));
    CUDA_CHECK(cudaFree(dv));
    CUDA_CHECK(cudaFree(dout));

    // Naive FP64 bidirectional attention oracle (check all tokens on small T, sampled queries on large T).
    const std::int32_t step = tokens <= 128 ? 1 : std::max(1, tokens / 32);
    double max_err = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    std::vector<double> scores(tokens);
    for (int h = 0; h < H; ++h) {
        for (int qi = 0; qi < tokens; qi += step) {
            const std::size_t q_off = (static_cast<std::size_t>(qi) * H + h) * D;
            double m = -1e300;
            for (int ki = 0; ki < tokens; ++ki) {
                const std::size_t k_off = (static_cast<std::size_t>(ki) * H + h) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(from_bf16(hq[q_off + d])) *
                           static_cast<double>(from_bf16(hk[k_off + d]));
                }
                scores[ki] = dot * static_cast<double>(scale);
                m          = std::max(m, scores[ki]);
            }
            double sum = 0.0;
            for (int ki = 0; ki < tokens; ++ki) {
                scores[ki] = std::exp(scores[ki] - m);
                sum += scores[ki];
            }
            const double inv_sum = 1.0 / sum;
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < tokens; ++ki) {
                    const std::size_t v_off = (static_cast<std::size_t>(ki) * H + h) * D;
                    acc += scores[ki] * inv_sum * static_cast<double>(from_bf16(hv[v_off + d]));
                }
                const double g = static_cast<double>(from_bf16(got[q_off + d]));
                const double e = std::abs(g - acc);
                max_err        = std::max(max_err, e);
                sum_sq += e * e;
                ref_sq += acc * acc;
            }
        }
    }
    const double rel_rms = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
    std::printf("softmax_attention D=128 H=16 (T=%d): max_err=%.4e rel_rms=%.4e\n", tokens, max_err,
                rel_rms);
    require(max_err < 1.5e-2 && rel_rms < 5.0e-3, "softmax_attention D=128 exceeded FP64 oracle bound");
}

} // namespace

INFERNIX_OP_TEST(pixtral_vision) {
    test_pixtral_rope_2d(2, 2, 16, 128, 10000.0F);
    test_pixtral_rope_2d(16, 24, 16, 128, 10000.0F);
    test_pixtral_rope_2d(56, 42, 16, 128, 10000.0F);
    test_pixtral_patch_merge_unfold(2, 2, 2048, 2);
    test_pixtral_patch_merge_unfold(16, 24, 2048, 2);
    test_pixtral_patch_merge_unfold(56, 42, 2048, 2);
    test_softmax_attention_d128(4);
    test_softmax_attention_d128(24);
    test_softmax_attention_d128(48);
    test_softmax_attention_d128(65);
    test_softmax_attention_d128(256);
    test_softmax_attention_d128(1024);
    std::printf("pixtral_vision: PASS\n");
    return 0;
}
