// Independent FP64 oracle test for NemoChonk DSA Flash-MQA attention (D=256, H=16).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/indexer_topk.h"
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

int run_tree_case() {
    // Verify DSA tree attention (both dense causal n <= top_k and sparse indexed via
    // dsa_mask_indexer_scores_tree + indexer_topk + dsa_attention_maybe_sparse) plus
    // dsa_compact_tree_kv against an independent FP64 oracle.
    constexpr std::int32_t kD = 256;
    constexpr std::int32_t kH = 16;
    constexpr std::int32_t kW = 8;
    const float scale         = 1.0F / std::sqrt(static_cast<float>(kD));

    // Tree: 0->1->2->3->4, 0->5->6, 1->7.
    const std::vector<std::int32_t> h_masks = {
        0b00000001, // 0: {0}
        0b00000011, // 1: {0,1}
        0b00000111, // 2: {0,1,2}
        0b00001111, // 3: {0,1,2,3}
        0b00011111, // 4: {0,1,2,3,4}
        0b00100001, // 5: {0,5}
        0b01100001, // 6: {0,5,6}
        0b10000011, // 7: {0,1,7}
    };

    for (const bool sparse : {false, true}) {
        const std::int32_t start_pos = sparse ? 2050 : 96;
        const std::int32_t n         = start_pos + kW;
        const std::int32_t topk      = 256;

        std::mt19937 rng(sparse ? 902 : 901);
        std::normal_distribution<float> nd(0.0F, 0.35F);

        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kD) * kH * kW);
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kD) * n);
        std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kD) * n);
        for (auto& x : h_q) x = to_bf16(nd(rng));
        for (auto& x : h_k) x = to_bf16(nd(rng));
        for (auto& x : h_v) x = to_bf16(nd(rng));

        auto* d_q     = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_k     = dev_alloc<__nv_bfloat16>(h_k.size());
        auto* d_v     = dev_alloc<__nv_bfloat16>(h_v.size());
        auto* d_out   = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_masks = dev_alloc<std::int32_t>(kW);
        dev_upload(d_q, h_q);
        dev_upload(d_k, h_k);
        dev_upload(d_v, h_v);
        dev_upload(d_masks, h_masks);

        WorkspaceArena arena(16ULL << 20);
        Tensor tq(d_q, DType::BF16, {kD, kH, kW});
        Tensor tk(d_k, DType::BF16, {kD, n});
        Tensor tv(d_v, DType::BF16, {kD, n});
        Tensor tout(d_out, DType::BF16, {kD, kH, kW});

        std::vector<std::int32_t> h_idx;
        if (sparse) {
            // Make non-ancestor tree columns have HUGE indexer scores (+1000) to prove masking drops them.
            std::vector<float> h_scores(static_cast<std::size_t>(n) * kW);
            for (std::int32_t t = 0; t < kW; ++t) {
                for (std::int32_t j = 0; j < n; ++j) {
                    h_scores[static_cast<std::size_t>(t) * n + j] = nd(rng);
                }
                for (std::int32_t c = 0; c < kW; ++c) {
                    if (((h_masks[t] >> c) & 1) == 0) {
                        h_scores[static_cast<std::size_t>(t) * n + start_pos + c] = 1000.0F;
                    }
                }
            }
            auto* d_scores = dev_alloc<float>(h_scores.size());
            auto* d_lens   = dev_alloc<std::int32_t>(kW);
            auto* d_idx    = dev_alloc<std::int32_t>(static_cast<std::size_t>(topk) * kW);
            dev_upload(d_scores, h_scores);
            Tensor tscores(d_scores, DType::FP32, {n, kW});
            Tensor tlens(d_lens, DType::I32, {kW});
            Tensor tidx(d_idx, DType::I32, {topk, kW});
            infernix::ops::fill_causal_lens(tlens, start_pos + 1);
            infernix::ops::dsa_mask_indexer_scores_tree(tscores, d_masks, start_pos);
            infernix::ops::indexer_topk(tscores, tlens, nullptr, tidx, topk, 0);
            infernix::ops::dsa_attention_maybe_sparse(tq, tk, tv, &tidx, start_pos, tout, scale,
                                                      nullptr, &arena, nullptr, nullptr, true,
                                                      d_masks);
            cudaDeviceSynchronize();
            h_idx = dev_download(d_idx, static_cast<std::size_t>(topk) * kW);
            // Verify NO non-ancestor tree column was selected by indexer_topk.
            for (std::int32_t t = 0; t < kW; ++t) {
                for (std::int32_t j = 0; j < topk; ++j) {
                    const std::int32_t id = h_idx[static_cast<std::size_t>(t) * topk + j];
                    if (id >= start_pos) {
                        const std::int32_t rel = id - start_pos;
                        if (rel >= kW || (((h_masks[t] >> rel) & 1) == 0)) {
                            std::fprintf(stderr, "FAIL: non-ancestor id %d leaked into topk for t=%d\n",
                                         id, t);
                            return 1;
                        }
                    }
                }
            }
            cudaFree(d_scores);
            cudaFree(d_lens);
            cudaFree(d_idx);
        } else {
            infernix::ops::dsa_attention_maybe_sparse(tq, tk, tv, nullptr, start_pos, tout, scale,
                                                      nullptr, &arena, nullptr, nullptr, true,
                                                      d_masks);
            cudaDeviceSynchronize();
        }

        auto got      = dev_download(d_out, h_q.size());
        double sq_err = 0.0, sq_ref = 0.0;
        for (std::int32_t t = 0; t < kW; ++t) {
            const std::int32_t active_k = sparse ? topk : std::min(n, start_pos + t + 1);
            for (std::int32_t h = 0; h < kH; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(t) * kH + h) * kD;
                std::vector<double> scores(active_k, -INFINITY);
                double m = -INFINITY;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    std::int32_t id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                    if (id >= start_pos) {
                        const std::int32_t rel = id - start_pos;
                        if (rel >= kW || (((h_masks[t] >> rel) & 1) == 0)) id = -1;
                    }
                    if (id < 0 || id >= n) continue;
                    double dot = 0.0;
                    for (std::int32_t d = 0; d < kD; ++d) {
                        dot += static_cast<double>(from_bf16(h_q[q_off + d])) *
                               static_cast<double>(from_bf16(h_k[static_cast<std::size_t>(id) * kD + d]));
                    }
                    scores[j] = dot * static_cast<double>(scale);
                    if (scores[j] > m) m = scores[j];
                }
                double l = 0.0;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    scores[j] = std::isfinite(scores[j]) ? std::exp(scores[j] - m) : 0.0;
                    l += scores[j];
                }
                const double inv = l > 0.0 ? 1.0 / l : 0.0;
                for (std::int32_t d = 0; d < kD; ++d) {
                    double acc = 0.0;
                    for (std::int32_t j = 0; j < active_k; ++j) {
                        if (scores[j] == 0.0) continue;
                        const std::int32_t id =
                            sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                        acc += scores[j] *
                               static_cast<double>(from_bf16(h_v[static_cast<std::size_t>(id) * kD + d]));
                    }
                    const double ref = acc * inv;
                    const double g   = static_cast<double>(from_bf16(got[q_off + d]));
                    sq_err += (g - ref) * (g - ref);
                    sq_ref += ref * ref;
                }
            }
        }
        const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
        std::printf("dsa_tree %s W=%d n=%d: rel_rms=%.3e\n", sparse ? "sparse" : "causal", kW, n,
                    rel_rms);

        // Also verify dsa_compact_tree_kv compacts path [0, 5, 6] onto [0, 1, 2] bit-for-bit.
        if (!sparse) {
            const std::vector<std::int32_t> path = {0, 5, 6};
            auto* d_path = dev_alloc<std::int32_t>(path.size());
            dev_upload(d_path, path);
            infernix::ops::DsaCompactTreeTargets tgt{};
            tgt.k_base[0]  = d_k;
            tgt.v_base[0]  = d_v;
            tgt.ik_base[0] = d_k;
            infernix::ops::dsa_compact_tree_kv(1, tgt, start_pos, kD, kD, false, false, d_path, 3);
            cudaDeviceSynchronize();
            auto got_k = dev_download(d_k, h_k.size());
            auto got_v = dev_download(d_v, h_v.size());
            for (int step = 1; step < 3; ++step) {
                const int src = start_pos + path[step];
                const int dst = start_pos + step;
                for (int d = 0; d < kD; ++d) {
                    if (got_k[static_cast<std::size_t>(dst) * kD + d] !=
                            h_k[static_cast<std::size_t>(src) * kD + d] ||
                        got_v[static_cast<std::size_t>(dst) * kD + d] !=
                            h_v[static_cast<std::size_t>(src) * kD + d]) {
                        std::fprintf(stderr, "FAIL: dsa_compact_tree_kv mismatch step=%d d=%d\n",
                                     step, d);
                        return 1;
                    }
                }
            }
            cudaFree(d_path);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_masks);
        if (rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
            std::fprintf(stderr, "FAIL: dsa_tree rel_rms=%.3e\n", rel_rms);
            return 1;
        }
    }
    return 0;
}

int run_split_topk_case() {
    // Verify bit-exact parity and speedup of multi-CTA split-N indexer_topk (workspace != nullptr)
    // vs 1-CTA indexer_topk (workspace == nullptr) at deep contexts (64K and 256K), including
    // exact tie-breaking, NaNs, and len < clen.
    constexpr std::int32_t kTopK = 2048;
    for (const std::int32_t clen : {65536, 262144}) {
        for (const std::int32_t cols : {1, 4}) {
            std::mt19937 rng(clen + cols * 17);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::vector<float> h_scores(static_cast<std::size_t>(clen) * cols);
            std::vector<std::int32_t> h_lens(cols);
            for (std::int32_t c = 0; c < cols; ++c) {
                h_lens[c] = clen - c * 137;
                for (std::int32_t i = 0; i < clen; ++i) {
                    float v = nd(rng);
                    if ((i & 63) == 0) v = 0.0F; // ReLU-zero ties
                    if (i == 12345 + c) v = std::numeric_limits<float>::quiet_NaN();
                    h_scores[static_cast<std::size_t>(c) * clen + i] = v;
                }
            }
            auto* d_scores = dev_alloc<float>(h_scores.size());
            auto* d_lens   = dev_alloc<std::int32_t>(cols);
            auto* d_out1   = dev_alloc<std::int32_t>(static_cast<std::size_t>(kTopK) * cols);
            auto* d_out2   = dev_alloc<std::int32_t>(static_cast<std::size_t>(kTopK) * cols);
            dev_upload(d_scores, h_scores);
            dev_upload(d_lens, h_lens);

            WorkspaceArena arena(8ULL << 20);
            Tensor ts(d_scores, DType::FP32, {clen, cols});
            Tensor tl(d_lens, DType::I32, {cols});
            Tensor to1(d_out1, DType::I32, {kTopK, cols});
            Tensor to2(d_out2, DType::I32, {kTopK, cols});

            infernix::ops::indexer_topk(ts, tl, nullptr, to1, kTopK, 0, nullptr, nullptr);
            infernix::ops::indexer_topk(ts, tl, nullptr, to2, kTopK, 0, nullptr, &arena);
            cudaDeviceSynchronize();

            auto g1 = dev_download(d_out1, static_cast<std::size_t>(kTopK) * cols);
            auto g2 = dev_download(d_out2, static_cast<std::size_t>(kTopK) * cols);
            for (std::size_t i = 0; i < g1.size(); ++i) {
                if (g1[i] != g2[i]) {
                    std::fprintf(stderr,
                                 "FAIL: split-N indexer_topk mismatch clen=%d cols=%d idx=%zu "
                                 "(1-CTA=%d vs split-N=%d)\n",
                                 clen, cols, i, g1[i], g2[i]);
                    cudaFree(d_scores); cudaFree(d_lens); cudaFree(d_out1); cudaFree(d_out2);
                    return 1;
                }
            }
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            constexpr int kIters = 20;
            cudaEventRecord(e0);
            for (int it = 0; it < kIters; ++it) {
                infernix::ops::indexer_topk(ts, tl, nullptr, to1, kTopK, 0, nullptr, nullptr);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms_1cta = 0.0F;
            cudaEventElapsedTime(&ms_1cta, e0, e1);

            cudaEventRecord(e0);
            for (int it = 0; it < kIters; ++it) {
                infernix::ops::indexer_topk(ts, tl, nullptr, to2, kTopK, 0, nullptr, &arena);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms_split = 0.0F;
            cudaEventElapsedTime(&ms_split, e0, e1);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);

            std::printf("indexer_topk clen=%6d cols=%d: 1-CTA=%.3fms split-N=%.3fms (%.2fx)\n",
                        clen, cols, ms_1cta / kIters, ms_split / kIters,
                        ms_1cta / std::max(ms_split, 1e-6F));
            cudaFree(d_scores); cudaFree(d_lens); cudaFree(d_out1); cudaFree(d_out2);
        }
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
    if (run_tree_case() != 0) return 1;
    if (run_split_topk_case() != 0) return 1;
    return 0;
}
