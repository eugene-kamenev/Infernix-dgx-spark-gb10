// Independent FP64 oracle test for MXFP4 latent MoE (mxfp4_moe_batch + mxfp4_moe_prefill).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/mxfp4_moe.h"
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
using infernix::WorkspaceArena;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

double e2m1_decode(std::uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xFU];
}

double ue8m0_decode(std::uint8_t s) {
    if (s == 0U) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

double weight_at(const std::vector<std::uint8_t>& codes,
                 const std::vector<std::uint8_t>& scales,
                 std::int32_t row, std::int32_t col, std::int32_t k) {
    const std::int32_t groups = k / 32;
    const std::size_t c_idx = static_cast<std::size_t>(row) * (k / 2) + (col / 2);
    const std::uint8_t byte = codes[c_idx];
    const std::uint8_t nib = (col & 1) == 0 ? (byte & 0xFU) : ((byte >> 4) & 0xFU);
    const std::size_t s_idx = static_cast<std::size_t>(row >> 4) * groups * 16 +
                              static_cast<std::size_t>(col >> 5) * 16 + (row & 15);
    return e2m1_decode(nib) * ue8m0_decode(scales[s_idx]);
}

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

struct ExpertHost {
    std::vector<std::uint8_t> w1_codes;
    std::vector<std::uint8_t> w1_scales;
    std::vector<std::uint8_t> w2_codes;
    std::vector<std::uint8_t> w2_scales;
    std::uint8_t* d_w1_c = nullptr;
    std::uint8_t* d_w1_s = nullptr;
    std::uint8_t* d_w2_c = nullptr;
    std::uint8_t* d_w2_s = nullptr;
};

int run_case_geom(std::int32_t kExperts, std::int32_t kTopK, std::int32_t kLatent,
                  std::int32_t kInter, std::int32_t tokens, bool use_prefill, std::uint32_t seed) {
    constexpr float kClamp = 3.0F;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> x_dist(-0.5F, 0.5F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(122, 128);
    std::uniform_int_distribution<int> exp_dist(0, kExperts - 1);
    std::uniform_real_distribution<float> w_dist(0.05F, 0.5F);

    std::vector<ExpertHost> exps(kExperts);
    std::vector<std::uint64_t> h_table(kExperts * 4);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        auto& eh = exps[e];
        eh.w1_codes.resize(static_cast<std::size_t>(kInter) * (kLatent / 2));
        eh.w1_scales.resize(static_cast<std::size_t>(kInter / 16) * (kLatent / 32) * 16);
        eh.w2_codes.resize(static_cast<std::size_t>(kLatent) * (kInter / 2));
        eh.w2_scales.resize(static_cast<std::size_t>(kLatent / 16) * (kInter / 32) * 16);
        for (auto& b : eh.w1_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w1_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        for (auto& b : eh.w2_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w2_scales) b = static_cast<std::uint8_t>(scale_dist(rng));

        eh.d_w1_c = dev_alloc<std::uint8_t>(eh.w1_codes.size());
        eh.d_w1_s = dev_alloc<std::uint8_t>(eh.w1_scales.size());
        eh.d_w2_c = dev_alloc<std::uint8_t>(eh.w2_codes.size());
        eh.d_w2_s = dev_alloc<std::uint8_t>(eh.w2_scales.size());
        dev_upload(eh.d_w1_c, eh.w1_codes);
        dev_upload(eh.d_w1_s, eh.w1_scales);
        dev_upload(eh.d_w2_c, eh.w2_codes);
        dev_upload(eh.d_w2_s, eh.w2_scales);
        h_table[e * 4 + 0] = reinterpret_cast<std::uint64_t>(eh.d_w1_c);
        h_table[e * 4 + 1] = reinterpret_cast<std::uint64_t>(eh.d_w1_s);
        h_table[e * 4 + 2] = reinterpret_cast<std::uint64_t>(eh.d_w2_c);
        h_table[e * 4 + 3] = reinterpret_cast<std::uint64_t>(eh.d_w2_s);
    }

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kLatent) * tokens);
    for (auto& v : h_x) v = to_bf16(x_dist(rng));

    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(kTopK) * tokens);
    std::vector<float> h_wt(static_cast<std::size_t>(kTopK) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        std::vector<bool> used(kExperts, false);
        for (std::int32_t j = 0; j < kTopK; ++j) {
            int e = exp_dist(rng);
            while (used[e]) e = (e + 1) % kExperts;
            used[e] = true;
            h_idx[t * kTopK + j] = e;
            h_wt[t * kTopK + j] = w_dist(rng);
        }
    }

    // Independent FP64 oracle.
    std::vector<double> ref_acc(static_cast<std::size_t>(kLatent) * tokens, 0.0);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t j = 0; j < kTopK; ++j) {
            const std::int32_t e = h_idx[t * kTopK + j];
            const double wt = static_cast<double>(h_wt[t * kTopK + j]);
            const auto& eh = exps[e];
            std::vector<double> act(kInter, 0.0);
            for (std::int32_t r = 0; r < kInter; ++r) {
                double sum = 0.0;
                for (std::int32_t k = 0; k < kLatent; ++k) {
                    const double xv = static_cast<double>(from_bf16(h_x[t * kLatent + k]));
                    sum += weight_at(eh.w1_codes, eh.w1_scales, r, k, kLatent) * xv;
                }
                const double h = static_cast<double>(from_bf16(to_bf16(static_cast<float>(sum))));
                const double c = static_cast<double>(kClamp) * std::tanh(h / static_cast<double>(kClamp));
                const double rr = c > 0.0 ? c : 0.0;
                act[r] = static_cast<double>(from_bf16(to_bf16(static_cast<float>(rr * rr))));
            }
            for (std::int32_t r = 0; r < kLatent; ++r) {
                double sum = 0.0;
                for (std::int32_t k = 0; k < kInter; ++k) {
                    sum += weight_at(eh.w2_codes, eh.w2_scales, r, k, kInter) * act[k];
                }
                const double part = static_cast<double>(from_bf16(to_bf16(static_cast<float>(sum))));
                ref_acc[t * kLatent + r] += part * wt;
            }
        }
    }

    auto* d_x     = dev_alloc<__nv_bfloat16>(h_x.size());
    auto* d_idx   = dev_alloc<std::int32_t>(h_idx.size());
    auto* d_wt    = dev_alloc<float>(h_wt.size());
    auto* d_table = dev_alloc<std::uint64_t>(h_table.size());
    auto* d_acc   = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    dev_upload(d_x, h_x);
    dev_upload(d_idx, h_idx);
    dev_upload(d_wt, h_wt);
    dev_upload(d_table, h_table);

    Tensor tx(d_x, DType::BF16, {kLatent, tokens});
    Tensor tidx(d_idx, DType::I32, {kTopK, tokens});
    Tensor twt(d_wt, DType::FP32, {kTopK, tokens});
    Tensor ttable(d_table, DType::I64, {kExperts * 4});
    Tensor tacc(d_acc, DType::FP32, {kLatent, tokens});

    if (use_prefill) {
        std::size_t ws_bytes = 32ULL << 20;
        WorkspaceArena arena(ws_bytes);
        infernix::ops::mxfp4_moe_prefill(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                         kClamp, arena, tacc, nullptr);
        cudaDeviceSynchronize();
    } else {
        std::size_t ws_bytes = 4ULL << 20;
        WorkspaceArena arena(ws_bytes);
        auto* d_act = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kInter) * kTopK * tokens);
        auto* d_part = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kLatent) * kTopK * tokens);
        Tensor tact(d_act, DType::BF16, {kInter, kTopK * tokens});
        Tensor tpart(d_part, DType::BF16, {kLatent, kTopK * tokens});
        infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                       kClamp, tact, tpart, tacc, nullptr, &arena);
        cudaDeviceSynchronize();
        cudaFree(d_act);
        cudaFree(d_part);
    }

    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    auto got = dev_download(d_acc, static_cast<std::size_t>(kLatent) * tokens);
    double max_abs = 0.0;
    double sq_err  = 0.0;
    double sq_ref  = 0.0;
    double dot_rg  = 0.0;
    double sq_got  = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref_acc[i];
        const double d = g - r;
        max_abs = std::max(max_abs, std::abs(d));
        sq_err += d * d;
        sq_ref += r * r;
        sq_got += g * g;
        dot_rg += g * r;
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    const double cos_sim = dot_rg / std::sqrt(std::max(sq_got * sq_ref, 1e-30));
    const char* a4_env   = std::getenv("INFERNIX_PREFILL_MOE_A4");
    const bool a4_active = use_prefill && a4_env != nullptr && a4_env[0] == '1';
    std::printf("mxfp4_moe %s E=%d T=%d (A4=%d): rel_rms=%.3e cos_sim=%.6f max_abs=%.3e\n",
                use_prefill ? "prefill" : "batch  ", kExperts, tokens, a4_active ? 1 : 0, rel_rms,
                cos_sim, max_abs);

    cudaFree(d_x);
    cudaFree(d_idx);
    cudaFree(d_wt);
    cudaFree(d_table);
    cudaFree(d_acc);
    for (auto& eh : exps) {
        cudaFree(eh.d_w1_c);
        cudaFree(eh.d_w1_s);
        cudaFree(eh.d_w2_c);
        cudaFree(eh.d_w2_s);
    }

    if (!std::isfinite(rel_rms) || (!a4_active && rel_rms > 2e-2) || (a4_active && cos_sim < 0.96)) {
        std::fprintf(stderr, "FAIL: accuracy out of bounds\n");
        return 1;
    }
    return 0;
}

int run_case(std::int32_t tokens, bool use_prefill, std::uint32_t seed) {
    return run_case_geom(16, 4, 64, 128, tokens, use_prefill, seed);
}

// Verify SMEM expert deduplication + base-preserving draft pruning (allow_draft_prune=true).
// Base token (mask bit 0) must be bit-identical to unpruned; draft tokens (1..3) must match
// an independent FP64 oracle of the base-preserving prune + route_scale renormalization rule.
int run_draft_prune_case() {
    constexpr std::int32_t kExperts = 32;
    constexpr std::int32_t kTopK    = 6;
    constexpr std::int32_t kLatent  = 64;
    constexpr std::int32_t kInter   = 128;
    constexpr std::int32_t tokens   = 4;
    constexpr float kClamp          = 3.0F;
    constexpr float kRouteScale     = 3.16F;
    constexpr std::uint32_t kBaseMask = 0x1U;

    const char* pe   = std::getenv("INFERNIX_DRAFT_EXPERT_PRUNE");
    float prune_frac = 0.0F;
    if (pe != nullptr && pe[0] != '\0') {
        const float v = std::strtof(pe, nullptr);
        if (v > 0.0F && v < 1.0F) prune_frac = v;
    }
    const char* be            = std::getenv("INFERNIX_DRAFT_EXPERT_BUDGET");
    std::int32_t draft_budget = -1;
    if (be != nullptr && be[0] != '\0') {
        char* end    = nullptr;
        const long v = std::strtol(be, &end, 10);
        if (end != be && v >= 0 && v <= 1024) draft_budget = static_cast<std::int32_t>(v);
    }
    const float cutoff = prune_frac * kRouteScale;

    std::mt19937 rng(909);
    std::uniform_real_distribution<float> x_dist(-0.4F, 0.4F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(122, 127);

    std::vector<ExpertHost> exps(kExperts);
    std::vector<std::uint64_t> h_table(kExperts * 4);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        auto& eh = exps[e];
        eh.w1_codes.resize(static_cast<std::size_t>(kInter) * (kLatent / 2));
        eh.w1_scales.resize(static_cast<std::size_t>(kInter / 16) * (kLatent / 32) * 16);
        eh.w2_codes.resize(static_cast<std::size_t>(kLatent) * (kInter / 2));
        eh.w2_scales.resize(static_cast<std::size_t>(kLatent / 16) * (kInter / 32) * 16);
        for (auto& b : eh.w1_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w1_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        for (auto& b : eh.w2_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w2_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        eh.d_w1_c = dev_alloc<std::uint8_t>(eh.w1_codes.size());
        eh.d_w1_s = dev_alloc<std::uint8_t>(eh.w1_scales.size());
        eh.d_w2_c = dev_alloc<std::uint8_t>(eh.w2_codes.size());
        eh.d_w2_s = dev_alloc<std::uint8_t>(eh.w2_scales.size());
        dev_upload(eh.d_w1_c, eh.w1_codes);
        dev_upload(eh.d_w1_s, eh.w1_scales);
        dev_upload(eh.d_w2_c, eh.w2_codes);
        dev_upload(eh.d_w2_s, eh.w2_scales);
        h_table[e * 4 + 0] = reinterpret_cast<std::uint64_t>(eh.d_w1_c);
        h_table[e * 4 + 1] = reinterpret_cast<std::uint64_t>(eh.d_w1_s);
        h_table[e * 4 + 2] = reinterpret_cast<std::uint64_t>(eh.d_w2_c);
        h_table[e * 4 + 3] = reinterpret_cast<std::uint64_t>(eh.d_w2_s);
    }

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kLatent) * tokens);
    for (auto& v : h_x) v = to_bf16(x_dist(rng));

    // Construct routing with shared base experts (0..3), high-weight draft experts, and
    // low-weight draft-only experts (below 0.15 * 3.16 = 0.474) so pruning actively triggers.
    std::vector<std::int32_t> h_idx(kTopK * tokens);
    std::vector<float> h_wt(kTopK * tokens);
    const std::int32_t ids_init[tokens][kTopK] = {
        {0, 1, 2, 3, 4, 5},       // base token 0
        {0, 1, 10, 11, 12, 13},   // draft token 1: 12,13 low-weight draft-only
        {2, 3, 10, 14, 15, 16},   // draft token 2: 15,16 low-weight draft-only
        {17, 18, 19, 20, 21, 22}, // draft token 3: flat-routed draft-only (top-1=17 protected!)
    };
    const float wts_init[tokens][kTopK] = {
        {0.80F, 0.70F, 0.60F, 0.50F, 0.36F, 0.20F},
        {0.90F, 0.80F, 0.70F, 0.56F, 0.12F, 0.08F},
        {0.95F, 0.85F, 0.70F, 0.50F, 0.10F, 0.06F},
        {0.42F, 0.38F, 0.34F, 0.30F, 0.26F, 0.22F},
    };
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < kTopK; ++j) {
            h_idx[t * kTopK + j] = ids_init[t][j];
            h_wt[t * kTopK + j]  = wts_init[t][j];
        }
    }

    // Independent FP64 oracle for base-preserving draft pruning (causally-discounted budget or threshold).
    const auto w_quant_causal = [](float w, int tok, std::uint64_t bmask) -> std::uint32_t {
        const double c         = std::min(std::max(static_cast<double>(w), 0.0), 32.0);
        const std::uint32_t q  = static_cast<std::uint32_t>(std::llrint(c * 1048576.0));
        if (q == 0U || tok < 0 || tok >= 64) return q;
        const std::uint64_t up = (tok == 63) ? ~0ULL : ((1ULL << (tok + 1)) - 1ULL);
        const std::uint64_t pb = bmask & up;
        if (pb == 0ULL) return q;
        int base_tok = 0;
        for (int b = tok; b >= 0; --b) {
            if (((pb >> b) & 1ULL) != 0ULL) {
                base_tok = b;
                break;
            }
        }
        const int dist = tok - base_tok;
        if (dist <= 1) return q;
        const int sh = std::min(dist - 1, 4);
        return std::max<std::uint32_t>(1U, q >> sh);
    };
    const bool do_budget = (draft_budget >= 0);
    const bool do_prune  = do_budget || (cutoff > 0.0F);
    std::vector<bool> keep_anchor(kExperts, false);
    std::vector<int> exp_cnt(kExperts, 0);
    std::vector<double> wmax(kExperts, 0.0);
    std::vector<std::uint32_t> wsum(kExperts, 0U);
    for (int t = 0; t < tokens; ++t) {
        int best_e   = -1;
        float best_w = 0.0F;
        for (int j = 0; j < kTopK; ++j) {
            const int e   = h_idx[t * kTopK + j];
            const float w = h_wt[t * kTopK + j];
            ++exp_cnt[e];
            if (((kBaseMask >> t) & 1U) != 0U) keep_anchor[e] = true;
            if (w > best_w) {
                best_w = w;
                best_e = e;
            }
            wmax[e] = std::max(wmax[e], static_cast<double>(w));
            if (w > 0.0F) wsum[e] += w_quant_causal(w, t, static_cast<std::uint64_t>(kBaseMask));
        }
        if (!do_budget && best_e >= 0) keep_anchor[best_e] = true;
    }
    if (do_budget) {
        for (int b = 0; b < draft_budget; ++b) {
            int best_e          = -1;
            std::uint32_t bests = 0U;
            for (int e = 0; e < kExperts; ++e) {
                if (exp_cnt[e] == 0 || keep_anchor[e] || wsum[e] == 0U) continue;
                if (cutoff > 0.0F && wmax[e] < static_cast<double>(cutoff)) continue;
                if (wsum[e] > bests) {
                    bests  = wsum[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            keep_anchor[best_e] = true;
        }
    }
    std::vector<double> wt_eff(h_wt.begin(), h_wt.end());
    if (do_prune) {
        bool pruned_any = false;
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < kTopK; ++j) {
                const int e     = h_idx[t * kTopK + j];
                const bool drop = !keep_anchor[e] && (do_budget || wmax[e] < static_cast<double>(cutoff));
                if (drop) {
                    wt_eff[t * kTopK + j] = 0.0;
                    pruned_any            = true;
                }
            }
        }
        if (pruned_any) {
            for (int t = 0; t < tokens; ++t) {
                if (((kBaseMask >> t) & 1U) != 0U) continue;
                double s = 0.0;
                for (int j = 0; j < kTopK; ++j) s += wt_eff[t * kTopK + j];
                if (s > 0.0) {
                    const double renorm = static_cast<double>(kRouteScale) / s;
                    for (int j = 0; j < kTopK; ++j) wt_eff[t * kTopK + j] *= renorm;
                }
            }
        }
    }

    std::vector<double> ref_acc(static_cast<std::size_t>(kLatent) * tokens, 0.0);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < kTopK; ++j) {
            const double w = wt_eff[t * kTopK + j];
            if (w == 0.0) continue;
            const auto& eh = exps[h_idx[t * kTopK + j]];
            std::vector<double> act(kInter, 0.0);
            for (int r = 0; r < kInter; ++r) {
                double s = 0.0;
                for (int k = 0; k < kLatent; ++k)
                    s += weight_at(eh.w1_codes, eh.w1_scales, r, k, kLatent) *
                         static_cast<double>(from_bf16(h_x[t * kLatent + k]));
                const double h = static_cast<double>(from_bf16(to_bf16(static_cast<float>(s))));
                const double c = static_cast<double>(kClamp) * std::tanh(h / static_cast<double>(kClamp));
                const double rr = c > 0.0 ? c : 0.0;
                act[r] = static_cast<double>(from_bf16(to_bf16(static_cast<float>(rr * rr))));
            }
            for (int r = 0; r < kLatent; ++r) {
                double s = 0.0;
                for (int k = 0; k < kInter; ++k)
                    s += weight_at(eh.w2_codes, eh.w2_scales, r, k, kInter) * act[k];
                ref_acc[t * kLatent + r] +=
                    static_cast<double>(from_bf16(to_bf16(static_cast<float>(s)))) * w;
            }
        }
    }

    auto* d_x      = dev_alloc<__nv_bfloat16>(h_x.size());
    auto* d_idx    = dev_alloc<std::int32_t>(h_idx.size());
    auto* d_wt     = dev_alloc<float>(h_wt.size());
    auto* d_table  = dev_alloc<std::uint64_t>(h_table.size());
    auto* d_act    = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kInter) * kTopK * tokens);
    auto* d_part   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kLatent) * kTopK * tokens);
    auto* d_acc_p  = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    auto* d_acc_np = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    dev_upload(d_x, h_x);
    dev_upload(d_idx, h_idx);
    dev_upload(d_wt, h_wt);
    dev_upload(d_table, h_table);

    WorkspaceArena arena(4ULL << 20);
    Tensor tx(d_x, DType::BF16, {kLatent, tokens});
    Tensor tidx(d_idx, DType::I32, {kTopK, tokens});
    Tensor twt(d_wt, DType::FP32, {kTopK, tokens});
    Tensor ttable(d_table, DType::I64, {kExperts * 4});
    Tensor tact(d_act, DType::BF16, {kInter, kTopK * tokens});
    Tensor tpart(d_part, DType::BF16, {kLatent, kTopK * tokens});
    Tensor tacc_p(d_acc_p, DType::FP32, {kLatent, tokens});
    Tensor tacc_np(d_acc_np, DType::FP32, {kLatent, tokens});

    infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter, kClamp,
                                   tact, tpart, tacc_np, nullptr, &arena, false, kBaseMask,
                                   kRouteScale);
    infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter, kClamp,
                                   tact, tpart, tacc_p, nullptr, &arena, true, kBaseMask,
                                   kRouteScale);
    cudaDeviceSynchronize();

    auto got_p  = dev_download(d_acc_p, static_cast<std::size_t>(kLatent) * tokens);
    auto got_np = dev_download(d_acc_np, static_cast<std::size_t>(kLatent) * tokens);

    // Base token (t=0) must be bit-identical regardless of draft pruning!
    int base_mismatch = 0;
    for (int r = 0; r < kLatent; ++r) {
        if (std::memcmp(&got_p[r], &got_np[r], sizeof(float)) != 0) ++base_mismatch;
    }
    double sq_err = 0.0, sq_ref = 0.0;
    for (std::size_t i = 0; i < ref_acc.size(); ++i) {
        const double d = static_cast<double>(got_p[i]) - ref_acc[i];
        sq_err += d * d;
        sq_ref += ref_acc[i] * ref_acc[i];
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("mxfp4_moe draft_prune (frac=%.2f, budget=%d): base_mismatch=%d rel_rms=%.3e\n",
                prune_frac, draft_budget, base_mismatch, rel_rms);

    cudaFree(d_x); cudaFree(d_idx); cudaFree(d_wt); cudaFree(d_table);
    cudaFree(d_act); cudaFree(d_part); cudaFree(d_acc_p); cudaFree(d_acc_np);
    for (auto& eh : exps) {
        cudaFree(eh.d_w1_c); cudaFree(eh.d_w1_s); cudaFree(eh.d_w2_c); cudaFree(eh.d_w2_s);
    }
    if (base_mismatch != 0 || rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
        std::fprintf(stderr, "FAIL: draft_prune\n");
        return 1;
    }
    return 0;
}

// Verify wide-batch (17 <= T <= 64) base-preserving draft pruning on mxfp4_moe_prefill
// (e.g. batched DFlash2 verify B=3, W=8 -> T=24 with 64-bit base_token_mask).
int run_prefill_draft_prune_case() {
    constexpr std::int32_t kExperts = 64;
    constexpr std::int32_t kTopK    = 6;
    constexpr std::int32_t kLatent  = 64;
    constexpr std::int32_t kInter   = 128;
    constexpr std::int32_t tokens   = 24;
    constexpr float kClamp          = 3.0F;
    constexpr float kRouteScale     = 3.16F;
    constexpr std::uint64_t kBaseMask = (1ULL << 0) | (1ULL << 8) | (1ULL << 16);

    const char* pe   = std::getenv("INFERNIX_DRAFT_EXPERT_PRUNE");
    float prune_frac = 0.0F;
    if (pe != nullptr && pe[0] != '\0') {
        const float v = std::strtof(pe, nullptr);
        if (v > 0.0F && v < 1.0F) prune_frac = v;
    }
    const char* be            = std::getenv("INFERNIX_DRAFT_EXPERT_BUDGET");
    std::int32_t draft_budget = -1;
    if (be != nullptr && be[0] != '\0') {
        char* end    = nullptr;
        const long v = std::strtol(be, &end, 10);
        if (end != be && v >= 0 && v <= 1024) draft_budget = static_cast<std::int32_t>(v);
    }
    const float cutoff = prune_frac * kRouteScale;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> x_dist(-0.4F, 0.4F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(122, 127);

    std::vector<ExpertHost> exps(kExperts);
    std::vector<std::uint64_t> h_table(kExperts * 4);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        auto& eh = exps[e];
        eh.w1_codes.resize(static_cast<std::size_t>(kInter) * (kLatent / 2));
        eh.w1_scales.resize(static_cast<std::size_t>(kInter / 16) * (kLatent / 32) * 16);
        eh.w2_codes.resize(static_cast<std::size_t>(kLatent) * (kInter / 2));
        eh.w2_scales.resize(static_cast<std::size_t>(kLatent / 16) * (kInter / 32) * 16);
        for (auto& b : eh.w1_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w1_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        for (auto& b : eh.w2_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w2_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        eh.d_w1_c = dev_alloc<std::uint8_t>(eh.w1_codes.size());
        eh.d_w1_s = dev_alloc<std::uint8_t>(eh.w1_scales.size());
        eh.d_w2_c = dev_alloc<std::uint8_t>(eh.w2_codes.size());
        eh.d_w2_s = dev_alloc<std::uint8_t>(eh.w2_scales.size());
        dev_upload(eh.d_w1_c, eh.w1_codes);
        dev_upload(eh.d_w1_s, eh.w1_scales);
        dev_upload(eh.d_w2_c, eh.w2_codes);
        dev_upload(eh.d_w2_s, eh.w2_scales);
        h_table[e * 4 + 0] = reinterpret_cast<std::uint64_t>(eh.d_w1_c);
        h_table[e * 4 + 1] = reinterpret_cast<std::uint64_t>(eh.d_w1_s);
        h_table[e * 4 + 2] = reinterpret_cast<std::uint64_t>(eh.d_w2_c);
        h_table[e * 4 + 3] = reinterpret_cast<std::uint64_t>(eh.d_w2_s);
    }

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kLatent) * tokens);
    for (auto& v : h_x) v = to_bf16(x_dist(rng));

    std::vector<std::int32_t> h_idx(kTopK * tokens);
    std::vector<float> h_wt(kTopK * tokens);
    for (int t = 0; t < tokens; ++t) {
        const bool is_base = (((kBaseMask >> t) & 1ULL) != 0ULL);
        const int lane     = t / 8;
        if (is_base) {
            for (int j = 0; j < kTopK; ++j) {
                h_idx[t * kTopK + j] = lane * 6 + j;
                h_wt[t * kTopK + j]  = 0.80F - 0.10F * static_cast<float>(j);
            }
        } else {
            // Mix base-shared experts, high-weight draft experts, and low-weight draft-only singletons.
            h_idx[t * kTopK + 0] = lane * 6 + (t % 3);
            h_idx[t * kTopK + 1] = lane * 6 + 3 + (t % 3);
            h_idx[t * kTopK + 2] = 20 + (t % 4);
            h_idx[t * kTopK + 3] = 24 + (t % 4);
            h_idx[t * kTopK + 4] = 28 + (t % 18);
            h_idx[t * kTopK + 5] = 46 + (t % 18);
            h_wt[t * kTopK + 0]  = 0.90F;
            h_wt[t * kTopK + 1]  = 0.80F;
            h_wt[t * kTopK + 2]  = 0.70F;
            h_wt[t * kTopK + 3]  = 0.56F;
            h_wt[t * kTopK + 4]  = 0.12F;
            h_wt[t * kTopK + 5]  = 0.08F;
        }
    }

    const auto w_quant_causal = [](float w, int tok, std::uint64_t bmask) -> std::uint32_t {
        const double c        = std::min(std::max(static_cast<double>(w), 0.0), 32.0);
        const std::uint32_t q = static_cast<std::uint32_t>(std::llrint(c * 1048576.0));
        if (q == 0U || tok < 0 || tok >= 64) return q;
        const std::uint64_t up = (tok == 63) ? ~0ULL : ((1ULL << (tok + 1)) - 1ULL);
        const std::uint64_t pb = bmask & up;
        if (pb == 0ULL) return q;
        int base_tok = 0;
        for (int b = tok; b >= 0; --b) {
            if (((pb >> b) & 1ULL) != 0ULL) {
                base_tok = b;
                break;
            }
        }
        const int dist = tok - base_tok;
        if (dist <= 1) return q;
        const int sh = std::min(dist - 1, 4);
        return std::max<std::uint32_t>(1U, q >> sh);
    };
    const bool do_budget = (draft_budget >= 0);
    const bool do_prune  = do_budget || (cutoff > 0.0F);
    std::vector<bool> keep_anchor(kExperts, false);
    std::vector<int> exp_cnt(kExperts, 0);
    std::vector<double> wmax(kExperts, 0.0);
    std::vector<std::uint32_t> wsum(kExperts, 0U);
    for (int t = 0; t < tokens; ++t) {
        int best_e   = -1;
        float best_w = 0.0F;
        for (int j = 0; j < kTopK; ++j) {
            const int e   = h_idx[t * kTopK + j];
            const float w = h_wt[t * kTopK + j];
            ++exp_cnt[e];
            if (((kBaseMask >> t) & 1ULL) != 0ULL) keep_anchor[e] = true;
            if (w > best_w) {
                best_w = w;
                best_e = e;
            }
            wmax[e] = std::max(wmax[e], static_cast<double>(w));
            if (w > 0.0F) wsum[e] += w_quant_causal(w, t, kBaseMask);
        }
        if (!do_budget && best_e >= 0) keep_anchor[best_e] = true;
    }
    if (do_budget) {
        for (int b = 0; b < draft_budget; ++b) {
            int best_e          = -1;
            std::uint32_t bests = 0U;
            for (int e = 0; e < kExperts; ++e) {
                if (exp_cnt[e] == 0 || keep_anchor[e] || wsum[e] == 0U) continue;
                if (cutoff > 0.0F && wmax[e] < static_cast<double>(cutoff)) continue;
                if (wsum[e] > bests) {
                    bests  = wsum[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            keep_anchor[best_e] = true;
        }
    }
    std::vector<double> wt_eff(h_wt.begin(), h_wt.end());
    if (do_prune) {
        bool pruned_any = false;
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < kTopK; ++j) {
                const int e     = h_idx[t * kTopK + j];
                const bool drop = !keep_anchor[e] && (do_budget || wmax[e] < static_cast<double>(cutoff));
                if (drop) {
                    wt_eff[t * kTopK + j] = 0.0;
                    pruned_any            = true;
                }
            }
        }
        if (pruned_any) {
            for (int t = 0; t < tokens; ++t) {
                if (((kBaseMask >> t) & 1ULL) != 0ULL) continue;
                double s = 0.0;
                for (int j = 0; j < kTopK; ++j) s += wt_eff[t * kTopK + j];
                if (s > 0.0) {
                    const double renorm = static_cast<double>(kRouteScale) / s;
                    for (int j = 0; j < kTopK; ++j) wt_eff[t * kTopK + j] *= renorm;
                }
            }
        }
    }

    std::vector<double> ref_acc(static_cast<std::size_t>(kLatent) * tokens, 0.0);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < kTopK; ++j) {
            const double w = wt_eff[t * kTopK + j];
            if (w == 0.0) continue;
            const auto& eh = exps[h_idx[t * kTopK + j]];
            std::vector<double> act(kInter, 0.0);
            for (int r = 0; r < kInter; ++r) {
                double s = 0.0;
                for (int k = 0; k < kLatent; ++k)
                    s += weight_at(eh.w1_codes, eh.w1_scales, r, k, kLatent) *
                         static_cast<double>(from_bf16(h_x[t * kLatent + k]));
                const double h = static_cast<double>(from_bf16(to_bf16(static_cast<float>(s))));
                const double c = static_cast<double>(kClamp) * std::tanh(h / static_cast<double>(kClamp));
                const double rr = c > 0.0 ? c : 0.0;
                act[r] = static_cast<double>(from_bf16(to_bf16(static_cast<float>(rr * rr))));
            }
            for (int r = 0; r < kLatent; ++r) {
                double s = 0.0;
                for (int k = 0; k < kInter; ++k)
                    s += weight_at(eh.w2_codes, eh.w2_scales, r, k, kInter) * act[k];
                ref_acc[t * kLatent + r] +=
                    static_cast<double>(from_bf16(to_bf16(static_cast<float>(s)))) * w;
            }
        }
    }

    auto* d_x      = dev_alloc<__nv_bfloat16>(h_x.size());
    auto* d_idx    = dev_alloc<std::int32_t>(h_idx.size());
    auto* d_wt     = dev_alloc<float>(h_wt.size());
    auto* d_table  = dev_alloc<std::uint64_t>(h_table.size());
    auto* d_acc_p  = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    auto* d_acc_np = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    dev_upload(d_x, h_x);
    dev_upload(d_idx, h_idx);
    dev_upload(d_wt, h_wt);
    dev_upload(d_table, h_table);

    WorkspaceArena arena(32ULL << 20);
    Tensor tx(d_x, DType::BF16, {kLatent, tokens});
    Tensor tidx(d_idx, DType::I32, {kTopK, tokens});
    Tensor twt(d_wt, DType::FP32, {kTopK, tokens});
    Tensor ttable(d_table, DType::I64, {kExperts * 4});
    Tensor tacc_p(d_acc_p, DType::FP32, {kLatent, tokens});
    Tensor tacc_np(d_acc_np, DType::FP32, {kLatent, tokens});

    infernix::ops::mxfp4_moe_prefill(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                     kClamp, arena, tacc_np, nullptr, /*allow_a4=*/false,
                                     /*allow_draft_prune=*/false, kBaseMask, kRouteScale);
    infernix::ops::mxfp4_moe_prefill(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                     kClamp, arena, tacc_p, nullptr, /*allow_a4=*/false,
                                     /*allow_draft_prune=*/true, kBaseMask, kRouteScale);
    cudaDeviceSynchronize();

    auto got_p  = dev_download(d_acc_p, static_cast<std::size_t>(kLatent) * tokens);
    auto got_np = dev_download(d_acc_np, static_cast<std::size_t>(kLatent) * tokens);

    int base_mismatch = 0;
    for (int t : {0, 8, 16}) {
        for (int r = 0; r < kLatent; ++r) {
            const std::size_t off = static_cast<std::size_t>(t) * kLatent + r;
            if (std::memcmp(&got_p[off], &got_np[off], sizeof(float)) != 0) ++base_mismatch;
        }
    }
    double sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot_rg = 0.0;
    for (std::size_t i = 0; i < ref_acc.size(); ++i) {
        const double g = static_cast<double>(got_p[i]);
        const double r = ref_acc[i];
        const double d = g - r;
        sq_err += d * d;
        sq_ref += r * r;
        sq_got += g * g;
        dot_rg += g * r;
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    const double cos_sim = dot_rg / std::sqrt(std::max(sq_got * sq_ref, 1e-30));
    const char* a4_env   = std::getenv("INFERNIX_PREFILL_MOE_A4");
    const bool a4_active = a4_env != nullptr && a4_env[0] == '1';
    std::printf(
        "mxfp4_moe prefill_draft_prune (T=%d, frac=%.2f, budget=%d, A4=%d): base_mismatch=%d "
        "rel_rms=%.3e cos_sim=%.6f\n",
        tokens, prune_frac, draft_budget, a4_active ? 1 : 0, base_mismatch, rel_rms, cos_sim);

    cudaFree(d_x); cudaFree(d_idx); cudaFree(d_wt); cudaFree(d_table);
    cudaFree(d_acc_p); cudaFree(d_acc_np);
    for (auto& eh : exps) {
        cudaFree(eh.d_w1_c); cudaFree(eh.d_w1_s); cudaFree(eh.d_w2_c); cudaFree(eh.d_w2_s);
    }
    if (base_mismatch != 0 || !std::isfinite(rel_rms) || (!a4_active && rel_rms > 2e-2) ||
        (a4_active && cos_sim < 0.96)) {
        std::fprintf(stderr, "FAIL: prefill_draft_prune\n");
        return 1;
    }
    return 0;
}

// Verify fused mxfp4_moe_batch reduce + BF16 cast + RMSNorm epilogue at NemoChonk latent=768
// (both T=1 direct path and T=8 dedup path) against independent FP64 oracle.
int run_fused_rmsnorm_case() {
    constexpr std::int32_t kExperts = 16;
    constexpr std::int32_t kTopK    = 10;
    constexpr std::int32_t kLatent  = 768;
    constexpr std::int32_t kInter   = 256;
    constexpr float kClamp          = 16.0F;
    constexpr float kEps            = 1e-5F;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> x_dist(-0.4F, 0.4F);
    std::uniform_real_distribution<float> nw_dist(0.5F, 1.5F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(122, 127);

    std::vector<ExpertHost> exps(kExperts);
    std::vector<std::uint64_t> h_table(kExperts * 4);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        auto& eh = exps[e];
        eh.w1_codes.resize(static_cast<std::size_t>(kInter) * (kLatent / 2));
        eh.w1_scales.resize(static_cast<std::size_t>(kInter / 16) * (kLatent / 32) * 16);
        eh.w2_codes.resize(static_cast<std::size_t>(kLatent) * (kInter / 2));
        eh.w2_scales.resize(static_cast<std::size_t>(kLatent / 16) * (kInter / 32) * 16);
        for (auto& b : eh.w1_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w1_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        for (auto& b : eh.w2_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w2_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        eh.d_w1_c = dev_alloc<std::uint8_t>(eh.w1_codes.size());
        eh.d_w1_s = dev_alloc<std::uint8_t>(eh.w1_scales.size());
        eh.d_w2_c = dev_alloc<std::uint8_t>(eh.w2_codes.size());
        eh.d_w2_s = dev_alloc<std::uint8_t>(eh.w2_scales.size());
        dev_upload(eh.d_w1_c, eh.w1_codes);
        dev_upload(eh.d_w1_s, eh.w1_scales);
        dev_upload(eh.d_w2_c, eh.w2_codes);
        dev_upload(eh.d_w2_s, eh.w2_scales);
        h_table[e * 4 + 0] = reinterpret_cast<std::uint64_t>(eh.d_w1_c);
        h_table[e * 4 + 1] = reinterpret_cast<std::uint8_t*>(eh.d_w1_s) ? reinterpret_cast<std::uint64_t>(eh.d_w1_s) : 0ULL;
        h_table[e * 4 + 2] = reinterpret_cast<std::uint64_t>(eh.d_w2_c);
        h_table[e * 4 + 3] = reinterpret_cast<std::uint64_t>(eh.d_w2_s);
    }
    std::vector<__nv_bfloat16> h_nw(kLatent);
    for (auto& v : h_nw) v = __float2bfloat16_rn(nw_dist(rng));
    auto* d_table = dev_alloc<std::uint64_t>(h_table.size());
    auto* d_nw    = dev_alloc<__nv_bfloat16>(kLatent);
    dev_upload(d_table, h_table);
    dev_upload(d_nw, h_nw);

    int failures = 0;
    WorkspaceArena arena(32ULL << 20);
    for (const std::int32_t tokens : {1, 8}) {
        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kLatent) * tokens);
        for (auto& v : h_x) v = __float2bfloat16_rn(x_dist(rng));
        std::vector<std::int32_t> h_idx(static_cast<std::size_t>(kTopK) * tokens);
        std::vector<float> h_wt(static_cast<std::size_t>(kTopK) * tokens);
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (std::int32_t j = 0; j < kTopK; ++j) {
                h_idx[t * kTopK + j] = (t * 3 + j) % kExperts;
                h_wt[t * kTopK + j]  = 0.316F;
            }
        }
        auto* d_x      = dev_alloc<__nv_bfloat16>(h_x.size());
        auto* d_idx    = dev_alloc<std::int32_t>(h_idx.size());
        auto* d_wt     = dev_alloc<float>(h_wt.size());
        auto* d_act    = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kInter) * kTopK * tokens);
        auto* d_part   = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kLatent) * kTopK * tokens);
        auto* d_acc    = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
        auto* d_normed = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kLatent) * tokens);
        dev_upload(d_x, h_x);
        dev_upload(d_idx, h_idx);
        dev_upload(d_wt, h_wt);

        Tensor tx(d_x, DType::BF16, {kLatent, tokens});
        Tensor tidx(d_idx, DType::I32, {kTopK, tokens});
        Tensor twt(d_wt, DType::FP32, {kTopK, tokens});
        Tensor ttable(d_table, DType::I64, {kExperts * 4});
        Tensor tact(d_act, DType::BF16, {kInter, kTopK * tokens});
        Tensor tpart(d_part, DType::BF16, {kLatent, kTopK * tokens});
        Tensor tacc(d_acc, DType::FP32, {kLatent, tokens});
        Tensor tnw(d_nw, DType::BF16, {kLatent});
        Tensor tnormed(d_normed, DType::BF16, {kLatent, tokens});
        Tensor dummy;

        // Reference via unfused batch acc + FP64 BF16-rounded RMSNorm
        infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                       kClamp, tact, tpart, tacc, nullptr, &arena);
        infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                       kClamp, tact, tpart, dummy, nullptr, &arena, false, 1ULL,
                                       3.16F, &tnw, kEps, &tnormed);
        cudaDeviceSynchronize();

        auto got_acc = dev_download(d_acc, static_cast<std::size_t>(kLatent) * tokens);
        auto got_n   = dev_download(d_normed, static_cast<std::size_t>(kLatent) * tokens);
        double sq_err = 0.0, sq_ref = 0.0;
        for (std::int32_t t = 0; t < tokens; ++t) {
            double ss = 0.0;
            std::vector<double> xb(kLatent);
            for (std::int32_t r = 0; r < kLatent; ++r) {
                xb[r] = static_cast<double>(
                    __bfloat162float(__float2bfloat16_rn(got_acc[t * kLatent + r])));
                ss += xb[r] * xb[r];
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kLatent) + kEps);
            for (std::int32_t r = 0; r < kLatent; ++r) {
                const double ref = xb[r] * inv * static_cast<double>(__bfloat162float(h_nw[r]));
                const double got = static_cast<double>(__bfloat162float(got_n[t * kLatent + r]));
                const double d   = got - ref;
                sq_err += d * d;
                sq_ref += ref * ref;
            }
        }
        const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
        std::printf("mxfp4_moe fused_rmsnorm latent=%d T=%d: rel_rms=%.3e\n", kLatent, tokens,
                    rel_rms);
        if (!std::isfinite(rel_rms) || rel_rms > 3e-3) { ++failures; }
        cudaFree(d_x); cudaFree(d_idx); cudaFree(d_wt); cudaFree(d_act);
        cudaFree(d_part); cudaFree(d_acc); cudaFree(d_normed);
    }
    cudaFree(d_table);
    cudaFree(d_nw);
    for (auto& eh : exps) {
        cudaFree(eh.d_w1_c); cudaFree(eh.d_w1_s); cudaFree(eh.d_w2_c); cudaFree(eh.d_w2_s);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(mxfp4_moe) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (run_case(1, false, 11) != 0) return 1;
    if (run_case(5, false, 22) != 0) return 1;
    if (run_case(12, false, 24) != 0) return 1;
    if (run_case(16, false, 26) != 0) return 1;
    if (run_case(32, true, 33) != 0) return 1;
    if (run_case(128, true, 44) != 0) return 1;
    // Multi-tile prefill (~150 tokens/expert -> exercises all 4 M-warps of kTileM=128 + split tiles).
    if (run_case_geom(4, 2, 128, 256, 300, true, 55) != 0) return 1;
    // Wide decode dedup (total = 16 * 16 = 256, inter = 1280 > kInterTile=1024, count=5..12 shared experts).
    if (run_case_geom(32, 16, 256, 1280, 16, false, 66) != 0) return 1;
    if (run_draft_prune_case() != 0) return 1;
    if (run_prefill_draft_prune_case() != 0) return 1;
    if (run_fused_rmsnorm_case() != 0) return 1;
    return 0;
}
