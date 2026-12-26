#pragma once

// infernix::ops - NemoChonk sigmoid router kernels:
//   - Small-batch (T < 16): zero-SMEM 2-warp/CTA 2x-unrolled streaming ld.global.cs gate GEMV.
//   - Prefill (T >= 16, K % 32 == 0): BF16 Tensor Core m16n8k16 (64x128x32, ldmatrix.x4, pipelined).
//   - Selection: 1-warp (0-barrier) fast path for E <= 512, 8-warp path for E > 512,
//     with opt-in mass_cap tail-slot pruning and exact lower-id tie-breaking.

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

namespace sigmoid_router_detail {

__device__ __forceinline__ uint4 ld_global_cs_u4_sr(const void* ptr, std::uint64_t policy) {
    return ld_nc_na_evict_first_vec<uint4>(static_cast<const uint4*>(ptr), policy);
}

} // namespace sigmoid_router_detail

template <int kWarps>
__global__ void sigmoid_router_scores_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ gate,
                                             float* __restrict__ scores, std::int32_t k,
                                             std::int32_t experts, std::int32_t tokens) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t >= tokens || e >= experts) return;
    const __nv_bfloat16* row = gate + static_cast<std::int64_t>(e) * k;
    const __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * k;
    float acc = 0.0F;
    for (std::int32_t i = lane; i < k; i += 32) {
        acc = fmaf(__bfloat162float(row[i]), __bfloat162float(col[i]), acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) {
        scores[e + static_cast<std::int64_t>(t) * experts] = 1.0F / (1.0F + expf(-acc));
    }
}

// Zero-SMEM, 2-warp/CTA (64 threads -> 256 CTAs for E=512) streaming gate GEMV for small-to-medium
// decode/verify batches (`kToks` in {1, 2, 3, 4, 8, 16}). Activations `x` stay hot in L1/L2 via
// __ldg while `gate` streams 2x-unrolled ld.global.cs.v4.u32 with zero SMEM / barrier overhead.
template <int kWarps, int kToks>
__global__ void __launch_bounds__(kWarps * 32, (kToks > 8) ? 6 : ((kToks > 4) ? 10 : 16))
    sigmoid_router_scores_vec_kernel(const __nv_bfloat16* x_arg,
                                     const __nv_bfloat16* __restrict__ gate,
                                     float* __restrict__ scores, std::int32_t k,
                                     std::int32_t experts, std::int32_t tokens) {
    pdl::enter_streaming();
    const __nv_bfloat16* __restrict__ x = pdl::after_wait_restrict(x_arg);
    const std::int32_t t0   = static_cast<std::int32_t>(blockIdx.y) * kToks;
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t0 >= tokens || e >= experts) return;

    const std::int32_t k_u4 = k >> 3;
    const uint4* row        = reinterpret_cast<const uint4*>(gate + static_cast<std::int64_t>(e) * k);
    const uint4* x_u4       = reinterpret_cast<const uint4*>(x);

    float acc[kToks] = {};
    const std::uint64_t evict_policy = l2_evict_first_policy();
    std::int32_t i   = lane;
    for (; i + 32 < k_u4; i += 64) {
        const uint4 gv0 = sigmoid_router_detail::ld_global_cs_u4_sr(row + i, evict_policy);
        const uint4 gv1 = sigmoid_router_detail::ld_global_cs_u4_sr(row + i + 32, evict_policy);
        const __nv_bfloat162* g0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
        const __nv_bfloat162* g1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);
        float2 fg0[4], fg1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            fg0[j] = __bfloat1622float2(g0[j]);
            fg1[j] = __bfloat1622float2(g1[j]);
        }
#pragma unroll
        for (int s = 0; s < kToks; ++s) {
            const std::int32_t tok = (t0 + s < tokens) ? (t0 + s) : (tokens - 1);
            const uint4* xs        = x_u4 + static_cast<std::int64_t>(tok) * k_u4;
            const uint4 xv0        = __ldg(xs + i);
            const uint4 xv1        = __ldg(xs + i + 32);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                acc[s] = fmaf(fg0[j].x, fx0.x, fmaf(fg0[j].y, fx0.y, acc[s]));
                acc[s] = fmaf(fg1[j].x, fx1.x, fmaf(fg1[j].y, fx1.y, acc[s]));
            }
        }
    }
    for (; i < k_u4; i += 32) {
        const uint4 gv           = sigmoid_router_detail::ld_global_cs_u4_sr(row + i, evict_policy);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        float2 fg[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) fg[j] = __bfloat1622float2(g2[j]);
#pragma unroll
        for (int s = 0; s < kToks; ++s) {
            const std::int32_t tok   = (t0 + s < tokens) ? (t0 + s) : (tokens - 1);
            const uint4* xs          = x_u4 + static_cast<std::int64_t>(tok) * k_u4;
            const uint4 xv           = __ldg(xs + i);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx = __bfloat1622float2(x2[j]);
                acc[s]          = fmaf(fg[j].x, fx.x, fmaf(fg[j].y, fx.y, acc[s]));
            }
        }
    }
#pragma unroll
    for (int s = 0; s < kToks; ++s) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], offset);
        }
        if (lane == 0 && (t0 + s) < tokens) {
            scores[e + static_cast<std::int64_t>(t0 + s) * experts] = 1.0F / (1.0F + expf(-acc[s]));
        }
    }
}

// BF16 Tensor Core MMA router scores kernel (m16n8k16, 64x128x32 tile, software-pipelined,
// ldmatrix.x4). Used for prefill (tokens >= 16, k % 32 == 0).
__global__ void __launch_bounds__(256)
    sigmoid_router_scores_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ gate,
                                     float* __restrict__ scores, std::int32_t k,
                                     std::int32_t experts, std::int32_t tokens) {
    constexpr int kTileM  = 64;
    constexpr int kTileN  = 128;
    constexpr int kTileK  = 32;
    constexpr int kSmemLd = 40;
    constexpr int kWarpsN = 4;

    const std::int32_t m0 = static_cast<std::int32_t>(blockIdx.y) * kTileM;
    const std::int32_t n0 = static_cast<std::int32_t>(blockIdx.x) * kTileN;

    __shared__ __align__(16) __nv_bfloat16 smem_a[2][kTileM][kSmemLd];
    __shared__ __align__(16) __nv_bfloat16 smem_b[2][kTileN][kSmemLd];

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp / kWarpsN; // 0..1
    const std::int32_t wn   = warp % kWarpsN; // 0..3

    const std::int32_t a_m   = tid >> 2;      // 0..63
    const std::int32_t a_k   = (tid & 3) * 8; // 0, 8, 16, 24
    const bool a_valid       = (m0 + a_m) < tokens;

    const std::int32_t b_n0  = (tid >> 2);      // 0..63
    const std::int32_t b_n1  = b_n0 + 64;       // 64..127
    const std::int32_t b_k   = (tid & 3) * 8;   // 0, 8, 16, 24
    const bool b0_valid      = (n0 + b_n0) < experts;
    const bool b1_valid      = (n0 + b_n1) < experts;

    uint4 a_reg  = make_uint4(0U, 0U, 0U, 0U);
    uint4 b0_reg = make_uint4(0U, 0U, 0U, 0U);
    uint4 b1_reg = make_uint4(0U, 0U, 0U, 0U);

    const auto prefetch = [&](int k0) {
        a_reg  = a_valid ? *reinterpret_cast<const uint4*>(
                              x + static_cast<std::int64_t>(m0 + a_m) * k + k0 + a_k)
                         : make_uint4(0U, 0U, 0U, 0U);
        b0_reg = b0_valid ? *reinterpret_cast<const uint4*>(
                               gate + static_cast<std::int64_t>(n0 + b_n0) * k + k0 + b_k)
                          : make_uint4(0U, 0U, 0U, 0U);
        b1_reg = b1_valid ? *reinterpret_cast<const uint4*>(
                               gate + static_cast<std::int64_t>(n0 + b_n1) * k + k0 + b_k)
                          : make_uint4(0U, 0U, 0U, 0U);
    };

    const auto commit = [&](int st) {
        *reinterpret_cast<uint4*>(&smem_a[st][a_m][a_k])  = a_reg;
        *reinterpret_cast<uint4*>(&smem_b[st][b_n0][b_k]) = b0_reg;
        *reinterpret_cast<uint4*>(&smem_b[st][b_n1][b_k]) = b1_reg;
    };

    const auto ldmatrix_x4 = [](std::uint32_t (&dst)[4], const void* ptr) {
        const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                     : "r"(addr));
    };

    const auto mma = [](float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                        std::uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    };

    float acc[2][4][4] = {};
    const std::int32_t gid     = lane >> 2;
    const std::int32_t l4      = lane & 3;
    const std::int32_t ldm_a_m = lane & 15;
    const std::int32_t ldm_a_k = ((lane >> 4) & 1) * 8;
    const std::int32_t ldm_b_n = ((lane >> 4) * 8) + (lane & 7);
    const std::int32_t ldm_b_k = ((lane >> 3) & 1) * 8;

    const std::int32_t steps = k / kTileK;
    prefetch(0);
    commit(0);
    __syncthreads();

    for (std::int32_t s = 0; s < steps; ++s) {
        const int st = s & 1;
        if (s + 1 < steps) {
            prefetch((s + 1) * kTileK);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = ks * 16;
            std::uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm * 32 + mi * 16;
                ldmatrix_x4(a_frag[mi], &smem_a[st][m_base + ldm_a_m][k_base + ldm_a_k]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int n_base = wn * 32 + np * 16;
                std::uint32_t b_frag[4];
                ldmatrix_x4(b_frag, &smem_b[st][n_base + ldm_b_n][k_base + ldm_b_k]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma(acc[mi][np * 2], a_frag[mi], b_frag[0], b_frag[1]);
                    mma(acc[mi][np * 2 + 1], a_frag[mi], b_frag[2], b_frag[3]);
                }
            }
        }
        if (s + 1 < steps) {
            commit(st ^ 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const std::int32_t mr0 = m0 + wm * 32 + mi * 16 + gid;
        const std::int32_t mr1 = mr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::int32_t nc0 = n0 + wn * 32 + ni * 8 + l4 * 2;
            const std::int32_t nc1 = nc0 + 1;
            const float* c         = acc[mi][ni];
            if (mr0 < tokens) {
                if (nc0 < experts)
                    scores[nc0 + static_cast<std::int64_t>(mr0) * experts] =
                        1.0F / (1.0F + expf(-c[0]));
                if (nc1 < experts)
                    scores[nc1 + static_cast<std::int64_t>(mr0) * experts] =
                        1.0F / (1.0F + expf(-c[1]));
            }
            if (mr1 < tokens) {
                if (nc0 < experts)
                    scores[nc0 + static_cast<std::int64_t>(mr1) * experts] =
                        1.0F / (1.0F + expf(-c[2]));
                if (nc1 < experts)
                    scores[nc1 + static_cast<std::int64_t>(mr1) * experts] =
                        1.0F / (1.0F + expf(-c[3]));
            }
        }
    }
}

// 1-barrier 4-warp (128-thread) register-resident top-k selector for experts <= 512, topk <= 10.
// Each warp owns 128 experts (4/lane) and extracts its local top-k with pure warp shuffles
// (0 barriers); a single __syncthreads() hands the 4*topk <= 40 candidates to warp 0 for the
// final top-k merge and optional mass_cap tail pruning (20 barriers -> 1 barrier, 0 spills).
__global__ void __launch_bounds__(128)
    sigmoid_router_select_fast512_kernel(const float* __restrict__ scores,
                                         const float* __restrict__ bias,
                                         std::int32_t* __restrict__ idx,
                                         float* __restrict__ wt, std::int32_t experts,
                                         std::int32_t topk, float route_scale,
                                         float mass_cap, bool renorm_kept,
                                         std::int32_t out_topk = 0) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const float* sc_row     = scores + static_cast<std::int64_t>(t) * experts;

    const std::int32_t base_e = warp * 128 + lane;
    float sc[4];
    float sel[4];
    std::uint32_t alive = 0U;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const std::int32_t e = base_e + r * 32;
        if (e < experts) {
            const float s = sc_row[e];
            sc[r]         = s;
            sel[r]        = s + __ldg(bias + e);
            alive |= (1U << r);
        } else {
            sc[r]  = 0.0F;
            sel[r] = -3.402823466e38F;
        }
    }

    __shared__ float s_wv[4][10];
    __shared__ std::int32_t s_wi[4][10];
    __shared__ float s_ws[4][10];

    for (std::int32_t j = 0; j < topk; ++j) {
        float best_val       = -3.402823466e38F;
        std::int32_t best_id = -1;
        float best_sc        = 0.0F;
        int best_r           = -1;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((alive & (1U << r)) != 0U) {
                const float v = sel[r];
                if (best_id < 0 || v > best_val) {
                    best_val = v;
                    best_id  = base_e + r * 32;
                    best_sc  = sc[r];
                    best_r   = r;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xFFFFFFFFU, best_val, off);
            const std::int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, best_id, off);
            const float osc       = __shfl_xor_sync(0xFFFFFFFFU, best_sc, off);
            if (oi >= 0 && (best_id < 0 || ov > best_val || (ov == best_val && oi < best_id))) {
                best_val = ov;
                best_id  = oi;
                best_sc  = osc;
            }
        }
        if (best_id >= 0 && best_r >= 0 && best_id == base_e + best_r * 32) {
            alive &= ~(1U << best_r);
        }
        if (lane == 0) {
            s_wv[warp][j] = best_val;
            s_wi[warp][j] = best_id;
            s_ws[warp][j] = best_sc;
        }
    }
    __syncthreads();

    if (warp != 0) { return; }

    // Warp 0 merges the 4 * topk (<= 40) warp candidates with zero block barriers.
    const std::int32_t total_c = 4 * topk;
    auto load_cand             = [&](std::int32_t c, float& cv, std::int32_t& ci, float& cs) {
        if (c < total_c) {
            const int cw = c / topk;
            const int cj = c % topk;
            cv           = s_wv[cw][cj];
            ci           = s_wi[cw][cj];
            cs           = s_ws[cw][cj];
        } else {
            cv = -3.402823466e38F;
            ci = -1;
            cs = 0.0F;
        }
    };
    float cv0, cs0, cv1, cs1;
    std::int32_t ci0, ci1;
    load_cand(lane, cv0, ci0, cs0);
    load_cand(lane + 32, cv1, ci1, cs1);

    const std::int32_t eff_out = (out_topk > 0 && out_topk <= topk) ? out_topk : topk;
    std::int32_t* dst_idx      = idx + static_cast<std::int64_t>(t) * eff_out;
    float* dst_wt              = wt + static_cast<std::int64_t>(t) * eff_out;
    std::int32_t picked_id[10];
    float raw_sc[10];
    float sum = 0.0F;

    for (std::int32_t j = 0; j < topk; ++j) {
        float bv        = cv0;
        std::int32_t bi = ci0;
        float bsc       = cs0;
        if (ci1 >= 0 && (bi < 0 || cv1 > bv || (cv1 == bv && ci1 < bi))) {
            bv  = cv1;
            bi  = ci1;
            bsc = cs1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
            const std::int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
            const float osc       = __shfl_xor_sync(0xFFFFFFFFU, bsc, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv  = ov;
                bi  = oi;
                bsc = osc;
            }
        }
        if (bi >= 0) {
            if (ci0 == bi) { ci0 = -1; }
            if (ci1 == bi) { ci1 = -1; }
        }
        if (lane == 0) {
            picked_id[j] = bi;
            raw_sc[j]    = bsc;
            sum += bsc;
        }
    }

    if (lane == 0) {
        if (topk == 10 && (mass_cap > 0.0F || eff_out < 10) && sum > 0.0F) {
            const float cap    = mass_cap * sum;
            float dropped      = 0.0F;
            int live           = 10;
            const int min_live = (eff_out < 4) ? eff_out : 4;
            while (live > eff_out || (mass_cap > 0.0F && live > min_live)) {
                int min_j   = -1;
                float min_s = 3.402823466e38F;
#pragma unroll
                for (int j = 0; j < 10; ++j) {
                    if (picked_id[j] >= 0 && raw_sc[j] < min_s) {
                        min_s = raw_sc[j];
                        min_j = j;
                    }
                }
                if (min_j < 0) break;
                if (live <= eff_out && dropped + min_s > cap) break;
                dropped += min_s;
                picked_id[min_j] = -1;
                --live;
            }
            const float kept   = (renorm_kept && dropped > 0.0F) ? (sum - dropped) : sum;
            const float rscale = kept > 0.0F ? (route_scale / kept) : 0.0F;
            if (eff_out < 10) {
                int out_i = 0;
#pragma unroll
                for (int j = 0; j < 10; ++j) {
                    if (picked_id[j] >= 0 && out_i < eff_out) {
                        dst_idx[out_i] = picked_id[j];
                        dst_wt[out_i]  = raw_sc[j] * rscale;
                        ++out_i;
                    }
                }
                for (; out_i < eff_out; ++out_i) {
                    dst_idx[out_i] = -1;
                    dst_wt[out_i]  = 0.0F;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 10; ++j) {
                    dst_idx[j] = picked_id[j];
                    dst_wt[j]  = (picked_id[j] >= 0) ? (raw_sc[j] * rscale) : 0.0F;
                }
            }
        } else {
            const float inv = sum > 0.0F ? route_scale / sum : 0.0F;
            for (std::int32_t j = 0; j < eff_out; ++j) {
                dst_idx[j] = picked_id[j];
                dst_wt[j]  = raw_sc[j] * inv;
            }
        }
    }
}

// General 256-thread selector for experts > 512.
__global__ void __launch_bounds__(256)
    sigmoid_router_select_kernel(const float* __restrict__ scores,
                                 const float* __restrict__ bias,
                                 std::int32_t* __restrict__ idx,
                                 float* __restrict__ wt, std::int32_t experts,
                                 std::int32_t topk, float route_scale,
                                 float mass_cap, bool renorm_kept,
                                 std::int32_t out_topk = 0) {
    extern __shared__ float selector[];
    __shared__ float w_val[8];
    __shared__ std::int32_t w_idx[8];
    __shared__ float raw_sc[10];
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    for (std::int32_t e = tid; e < experts; e += 256) {
        selector[e] = scores[e + static_cast<std::int64_t>(t) * experts] + bias[e];
    }
    __syncthreads();
    const std::int32_t eff_out = (out_topk > 0 && out_topk <= topk) ? out_topk : topk;
    std::int32_t* dst_idx      = idx + static_cast<std::int64_t>(t) * eff_out;
    float* dst_wt              = wt + static_cast<std::int64_t>(t) * eff_out;
    float sum             = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        float best_val       = -3.402823e38F;
        std::int32_t best_id = -1;
        for (std::int32_t e = tid; e < experts; e += 256) {
            const float v = selector[e];
            if (v > best_val || (v == best_val && (best_id < 0 || e < best_id))) {
                best_val = v;
                best_id  = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_down_sync(0xFFFFFFFFU, best_val, off);
            const std::int32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_id, off);
            if (ov > best_val || (ov == best_val && oi >= 0 && (best_id < 0 || oi < best_id))) {
                best_val = ov;
                best_id  = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_val;
            w_idx[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv        = -3.402823e38F;
            std::int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                const float ov        = w_val[w];
                const std::int32_t oi = w_idx[w];
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi >= 0) {
                reinterpret_cast<std::int32_t*>(&selector[bi])[0] = -0x7F000000;
            }
            const float sc = bi >= 0 ? scores[bi + static_cast<std::int64_t>(t) * experts] : 0.0F;
            dst_idx[j]     = bi;
            dst_wt[j]      = sc;
            sum += sc;
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (mass_cap > 0.0F && topk == 10 && sum > 0.0F) {
            for (int j = 0; j < 10; ++j) raw_sc[j] = dst_wt[j];
            const float inv = route_scale / sum;
            for (int j = 0; j < 10; ++j) dst_wt[j] = raw_sc[j] * inv;
            const float cap = mass_cap * sum;
            float dropped   = 0.0F;
            int live        = 10;
            while (live > 4) {
                int min_j   = -1;
                float min_s = 3.402823e38F;
                for (int j = 0; j < 10; ++j) {
                    if (dst_idx[j] >= 0 && raw_sc[j] < min_s) {
                        min_s = raw_sc[j];
                        min_j = j;
                    }
                }
                if (min_j < 0 || dropped + min_s > cap) break;
                dropped += min_s;
                dst_idx[min_j] = -1;
                dst_wt[min_j]  = 0.0F;
                --live;
            }
            if (renorm_kept && dropped > 0.0F) {
                const float kept = sum - dropped;
                if (kept > 0.0F) {
                    const float rscale = route_scale / kept;
                    for (int j = 0; j < 10; ++j) {
                        if (dst_idx[j] >= 0) dst_wt[j] = raw_sc[j] * rscale;
                    }
                }
            }
        } else {
            const float inv = sum > 0.0F ? route_scale / sum : 0.0F;
            for (std::int32_t j = 0; j < topk; ++j) dst_wt[j] *= inv;
        }
    }
}

} // namespace infernix::ops
