#pragma once

// infernix::ops - GPU-side grouped MXFP4 latent MoE for prefill (T > 8) and small-batch
// expert-deduplicated grouping for decode/verify (T <= 8).
//
// Zero host synchronization, zero per-expert CPU loops, deterministic atomic-free reduction.
// Prefill uses Blackwell BF16 Tensor Core mma.sync.aligned.m16n8k16 with on-the-fly exact MXFP4
// (E2M1 + UE8M0 g32) dequantization into bank-conflict-free shared memory.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

namespace mxfp4_moe_prefill_detail {

constexpr int kTileM     = 64;  // tokens per grouped tile
constexpr int kTileN     = 128; // output rows per CTA (2x reuse of A per CTA)
constexpr int kTileK     = 32;  // one MXFP4 group per SMEM stage
constexpr int kSmemLd    = 40;  // BF16 stride (80 B) to avoid bank conflicts on ldmatrix/MMA
constexpr int kWarpsM    = 2;
constexpr int kWarpsN    = 4;
constexpr int kThreads   = kWarpsM * kWarpsN * 32; // 256

__device__ __forceinline__ uint4 ld_global_cs_u4_pf(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ue8m0_f32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); }
    if (s == 255U) { return __uint_as_float(0x7FC00000U); }
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ __nv_bfloat162 e2m1_pair_to_bf162(unsigned byte, float scale) {
    union {
        unsigned bits;
        __half2 h2;
    } tmp;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(tmp.bits)
        : "r"(byte & 0xFFU));
    const float2 f = __half22float2(tmp.h2);
    return __floats2bfloat162_rn(f.x * scale, f.y * scale);
}

__device__ __forceinline__ void ldmatrix_x4_bf16(std::uint32_t (&dst)[4], const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&c)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

} // namespace mxfp4_moe_prefill_detail

// Single-CTA GPU grouping over `idx [topk, tokens]` (experts <= 1024).
// Writes:
//   - expert_offsets[experts + 1]
//   - sorted_tok[total], tok_to_sorted[total]
//   - tile_expert[max_tiles], tile_start[max_tiles], tile_count[max_tiles], total_tiles[1]
__global__ void __launch_bounds__(512)
    mxfp4_moe_group_sort_kernel(const std::int32_t* __restrict__ idx,
                                const float* __restrict__ wt,
                                float* __restrict__ wt_eff,
                                std::int32_t* __restrict__ expert_offsets,
                                std::int32_t* __restrict__ sorted_tok,
                                std::int32_t* __restrict__ tok_to_sorted,
                                std::int32_t* __restrict__ tile_expert,
                                std::int32_t* __restrict__ tile_start,
                                std::int32_t* __restrict__ tile_count,
                                std::int32_t* __restrict__ total_tiles,
                                std::int32_t experts, std::int32_t topk, std::int32_t tokens,
                                std::int32_t max_tiles, std::int32_t tile_m,
                                float draft_prune_cutoff, std::int32_t draft_expert_budget,
                                std::uint64_t base_token_mask, float route_scale,
                                bool causal_decay, std::uint64_t lead_token_mask = 0ULL,
                                std::int32_t lead_experts = 1) {
    constexpr int kMaxExp = 1024;
    __shared__ std::int32_t counts[kMaxExp];
    __shared__ std::int32_t cursors[kMaxExp];
    __shared__ std::int32_t tiles[kMaxExp];
    __shared__ std::uint32_t wmax_u[kMaxExp];
    __shared__ std::uint32_t wsum_u[kMaxExp];
    __shared__ std::uint8_t has_base[kMaxExp];
    __shared__ std::uint64_t warp_best[16];
    __shared__ std::int32_t pruned_flag;
    __shared__ std::int32_t picked_flag;
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t total     = topk * tokens;
    const bool do_budget         = (draft_expert_budget >= 0) && (wt != nullptr) && (wt_eff != nullptr) &&
                                   (tokens <= 64);
    const bool do_prune          = (do_budget || (draft_prune_cutoff > 0.0F)) && (wt != nullptr) &&
                                   (wt_eff != nullptr) && (tokens <= 64);
    const std::uint32_t cutoff_u = (draft_prune_cutoff > 0.0F) ? __float_as_uint(draft_prune_cutoff) : 0U;

    for (std::int32_t e = tid; e < experts; e += 512) {
        counts[e] = 0;
        if (do_prune) {
            wmax_u[e]   = 0U;
            wsum_u[e]   = 0U;
            has_base[e] = 0U;
        }
    }
    if (tid == 0) { pruned_flag = 0; }
    __syncthreads();

    for (std::int32_t p = tid; p < total; p += 512) {
        const std::int32_t e = idx[p];
        if (e >= 0 && e < experts) {
            atomicAdd(&counts[e], 1);
            if (do_prune) {
                const std::int32_t tok = p / topk;
                if (((base_token_mask >> tok) & 1ULL) != 0ULL) { has_base[e] = 1U; }
                const float w = wt[p];
                if (w > 0.0F) {
                    if (draft_prune_cutoff > 0.0F) { atomicMax(&wmax_u[e], __float_as_uint(w)); }
                    if (do_budget) {
                        std::uint32_t wq =
                            __float2uint_rn(fminf(fmaxf(w, 0.0F), 32.0F) * 1048576.0F);
                        if (wq > 0U && causal_decay && tok >= 0 && tok < 64) {
                            const std::uint64_t up_to_tok =
                                (tok == 63) ? ~0ULL : ((1ULL << (tok + 1)) - 1ULL);
                            const std::uint64_t prev_bases = base_token_mask & up_to_tok;
                            if (prev_bases != 0ULL) {
                                const std::int32_t dist = tok - (63 - __clzll(prev_bases));
                                if (dist > 1) {
                                    const std::int32_t sh = (dist - 1 > 4) ? 4 : (dist - 1);
                                    wq                    = max(1U, wq >> sh);
                                }
                            }
                        }
                        atomicAdd(&wsum_u[e], wq);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (do_prune) {
        // Protect each draft token's top-`k_floor` strongest experts (`k_floor = lead_experts` for
        // priority draft columns in `lead_token_mask` when `topk <= 64`, else `1`) in both prune
        // and budget modes so neither lead drafts nor tail columns suffer zero-expert collapse.
        if (tid < tokens && (((base_token_mask >> tid) & 1ULL) == 0ULL)) {
            const std::int32_t k_floor =
                (topk <= 64 && (((lead_token_mask >> tid) & 1ULL) != 0ULL))
                    ? min(lead_experts, topk)
                    : 1;
            const std::int32_t base = tid * topk;
            std::uint64_t picked    = 0ULL;
            for (std::int32_t p = 0; p < k_floor; ++p) {
                std::int32_t best_j = -1;
                std::int32_t best_e = -1;
                float best_w        = 0.0F;
                for (std::int32_t j = 0; j < topk; ++j) {
                    if (j < 64 && ((picked >> j) & 1ULL) != 0ULL) continue;
                    const std::int32_t ej = idx[base + j];
                    const float wj        = wt[base + j];
                    if (ej >= 0 && ej < experts && wj > best_w) {
                        best_w = wj;
                        best_e = ej;
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                if (best_j < 64) picked |= (1ULL << best_j);
                has_base[best_e] = 1U;
            }
        }
        __syncthreads();
    }

    if (do_budget) {
        for (std::int32_t b = 0; b < draft_expert_budget; ++b) {
            std::uint64_t best_key = 0ULL;
            for (std::int32_t e = tid; e < experts; e += 512) {
                if (counts[e] > 0 && has_base[e] == 0U && wsum_u[e] > 0U &&
                    (draft_prune_cutoff <= 0.0F || wmax_u[e] >= cutoff_u)) {
                    const std::uint64_t key =
                        (static_cast<std::uint64_t>(wsum_u[e]) << 32) |
                        static_cast<std::uint32_t>(0x7FFFFFFFU - static_cast<std::uint32_t>(e));
                    if (key > best_key) { best_key = key; }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const std::uint64_t o = __shfl_xor_sync(0xFFFFFFFFU, best_key, off);
                if (o > best_key) { best_key = o; }
            }
            if (lane == 0) { warp_best[warp] = best_key; }
            __syncthreads();
            if (tid == 0) {
                std::uint64_t top = 0ULL;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if (warp_best[w] > top) { top = warp_best[w]; }
                }
                if (top != 0ULL) {
                    const std::int32_t best_e =
                        static_cast<std::int32_t>(0x7FFFFFFFU - static_cast<std::uint32_t>(top));
                    has_base[best_e] = 1U;
                    picked_flag      = 1;
                } else {
                    picked_flag = 0;
                }
            }
            __syncthreads();
            if (picked_flag == 0) { break; }
        }
    }

    // Exclusive prefix sums for offsets and tile counts (thread 0, experts <= 1024 is ~2 us).
    if (tid == 0) {
        std::int32_t off = 0;
        std::int32_t tl  = 0;
        for (std::int32_t e = 0; e < experts; ++e) {
            std::int32_t c = counts[e];
            if (do_prune && c > 0 && has_base[e] == 0U && (do_budget || wmax_u[e] < cutoff_u)) {
                c           = 0;
                counts[e]   = 0;
                pruned_flag = 1;
            }
            expert_offsets[e]    = off;
            cursors[e]           = off;
            tiles[e]             = tl;
            const std::int32_t nt = (c + tile_m - 1) / tile_m;
            off += c;
            tl += nt;
        }
        expert_offsets[experts] = off;
        *total_tiles            = tl;
    }
    __syncthreads();

    for (std::int32_t p = tid; p < total; p += 512) {
        const std::int32_t e = idx[p];
        if (e >= 0 && e < experts && counts[e] > 0) {
            const std::int32_t dst = atomicAdd(&cursors[e], 1);
            sorted_tok[dst]        = p / topk;
            tok_to_sorted[p]       = dst;
            if (do_prune) { wt_eff[p] = wt[p]; }
        } else {
            tok_to_sorted[p] = -1;
            if (do_prune) { wt_eff[p] = 0.0F; }
        }
    }
    if (do_prune) {
        __syncthreads();
        if (pruned_flag != 0 && tid < tokens && route_scale > 0.0F &&
            (((base_token_mask >> tid) & 1ULL) == 0ULL)) {
            float kept_sum          = 0.0F;
            const std::int32_t base = tid * topk;
            for (std::int32_t j = 0; j < topk; ++j) kept_sum += wt_eff[base + j];
            if (kept_sum > 0.0F) {
                const float renorm = route_scale / kept_sum;
                for (std::int32_t j = 0; j < topk; ++j) wt_eff[base + j] *= renorm;
            }
        }
    }

    for (std::int32_t e = tid; e < experts; e += 512) {
        const std::int32_t c = counts[e];
        if (c == 0) continue;
        const std::int32_t off0 = expert_offsets[e];
        const std::int32_t tl0  = tiles[e];
        const std::int32_t nt   = (c + tile_m - 1) / tile_m;
        for (std::int32_t t = 0; t < nt; ++t) {
            const std::int32_t dst_t = tl0 + t;
            if (dst_t < max_tiles) {
                const std::int32_t local_off = t * tile_m;
                tile_expert[dst_t]           = e;
                tile_start[dst_t]            = off0 + local_off;
                tile_count[dst_t]            = min(tile_m, c - local_off);
            }
        }
    }
}

// Grouped MXFP4 Tensor Core GEMM (m16n8k16 BF16 MMA) over sorted token tiles.
// `is_up == true`: reads w1 [N=inter, K=latent], applies bf16->clamped_relu2->bf16 epilogue.
// `is_up == false`: reads w2 [N=latent, K=inter], writes bf16 linear output.
template <bool kIsUp>
__global__ void __launch_bounds__(mxfp4_moe_prefill_detail::kThreads)
    mxfp4_grouped_mma_kernel(const __nv_bfloat16* __restrict__ x,
                             const std::uint64_t* __restrict__ table,
                             const std::int32_t* __restrict__ sorted_tok,
                             const std::int32_t* __restrict__ tile_expert,
                             const std::int32_t* __restrict__ tile_start,
                             const std::int32_t* __restrict__ tile_count,
                             const std::int32_t* __restrict__ total_tiles,
                             __nv_bfloat16* __restrict__ out, std::int32_t n_dim,
                             std::int32_t k_dim, float clamp_scale) {
    using namespace mxfp4_moe_prefill_detail;
    const std::int32_t t_idx = static_cast<std::int32_t>(blockIdx.y);
    if (t_idx >= *total_tiles) return;

    const std::int32_t e       = tile_expert[t_idx];
    const std::int32_t row0    = tile_start[t_idx];
    const std::int32_t m_valid = tile_count[t_idx];
    const std::int32_t n0      = static_cast<std::int32_t>(blockIdx.x) * kTileN;

    const std::uint8_t* codes = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 0 : 2)]);
    const std::uint8_t* scales = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 1 : 3)]);
    const std::int32_t groups = k_dim >> 5;

    __shared__ __align__(16) __nv_bfloat16 smem_a[2][kTileM][kSmemLd];
    __shared__ __align__(16) __nv_bfloat16 smem_b[2][kTileN][kSmemLd];
    __shared__ std::int32_t s_tok[kTileM];

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp / kWarpsN; // 0..1 (32 tok each)
    const std::int32_t wn   = warp % kWarpsN; // 0..3 (16 rows each)

    if (tid < kTileM) {
        s_tok[tid] = tid < m_valid ? (kIsUp ? sorted_tok[row0 + tid] : (row0 + tid)) : -1;
    }
    __syncthreads();

    // All 256 threads participate in both A and B loads & dequant:
    //   A: 1 uint4 per thread (m = tid >> 2, k4 = (tid & 3) * 8)
    //   B: paired uint4 per row (rn = tid >> 1, half = tid & 1 loads group g_pair + half = 16 B; 32 B sector-aligned)
    const std::int32_t a_m    = tid >> 2;
    const std::int32_t a_k4   = (tid & 3) * 8;
    const std::int32_t a_tok  = s_tok[a_m];
    const std::int32_t b_rn   = tid >> 1;
    const std::int32_t b_half = tid & 1;
    const std::int32_t b_nr   = n0 + b_rn;

    uint4 a_reg          = make_uint4(0U, 0U, 0U, 0U);
    uint4 b_w4_reg       = make_uint4(0U, 0U, 0U, 0U);
    std::uint8_t b_s_reg = 0U;

    const auto prefetch_a = [&](int g) {
        const std::int32_t k0 = g * kTileK;
        if (a_tok >= 0 && k0 + a_k4 < k_dim) {
            a_reg = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(a_tok) * k_dim + k0 + a_k4);
        } else {
            a_reg = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    // b_half == 0 loads group g_pair (16B), b_half == 1 loads group g_pair + 1 (16B)
    // Together they form a contiguous 32-byte DRAM sector for row b_nr.
    const auto prefetch_b_pair = [&](int g_pair) {
        const std::int32_t g_mine = g_pair + b_half;
        if (b_nr < n_dim && g_mine < groups) {
            b_s_reg = scales[static_cast<std::int64_t>(b_nr >> 4) * groups * 16 + g_mine * 16 +
                             (b_nr & 15)];
            b_w4_reg = ld_global_cs_u4_pf(codes + static_cast<std::int64_t>(b_nr) * (k_dim >> 1) +
                                          static_cast<std::int64_t>(g_mine) * 16);
        } else {
            b_s_reg  = 0U;
            b_w4_reg = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    const auto commit_a = [&](int st) {
        *reinterpret_cast<uint4*>(&smem_a[st][a_m][a_k4]) = a_reg;
    };

    const auto commit_b = [&](int st, int is_odd) {
        const std::uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.x, 1);
        const std::uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.y, 1);
        const std::uint32_t peer_z = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.z, 1);
        const std::uint32_t peer_w = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.w, 1);
        const std::uint32_t peer_s =
            __shfl_xor_sync(0xFFFFFFFFU, static_cast<std::uint32_t>(b_s_reg), 1);
        std::uint32_t w0, w1;
        std::uint8_t s_use;
        if (is_odd == 0) {
            w0    = (b_half == 0) ? b_w4_reg.x : peer_z;
            w1    = (b_half == 0) ? b_w4_reg.y : peer_w;
            s_use = (b_half == 0) ? b_s_reg : static_cast<std::uint8_t>(peer_s);
        } else {
            w0    = (b_half == 0) ? peer_x : b_w4_reg.z;
            w1    = (b_half == 0) ? peer_y : b_w4_reg.w;
            s_use = (b_half == 0) ? static_cast<std::uint8_t>(peer_s) : b_s_reg;
        }
        if (b_nr < n_dim) {
            const float sc               = ue8m0_f32(s_use);
            const std::uint32_t words[2] = {w0, w1};
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const std::uint32_t word = words[c];
                __nv_bfloat162 out2[4];
                out2[0] = e2m1_pair_to_bf162(word, sc);
                out2[1] = e2m1_pair_to_bf162(word >> 8, sc);
                out2[2] = e2m1_pair_to_bf162(word >> 16, sc);
                out2[3] = e2m1_pair_to_bf162(word >> 24, sc);
                *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16 + c * 8]) =
                    *reinterpret_cast<const uint4*>(out2);
            }
        } else {
            const uint4 z = make_uint4(0U, 0U, 0U, 0U);
            *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16])     = z;
            *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16 + 8]) = z;
        }
    };

    float acc[2][4][4] = {};
    const std::int32_t gid = lane >> 2; // 0..7
    const std::int32_t l4  = lane & 3;  // 0..3

    // Exact ldmatrix.x4 lane offsets for A (16x16) and B (pair of 8x16 tiles).
    const std::int32_t ldm_a_m = lane & 15;
    const std::int32_t ldm_a_k = ((lane >> 4) & 1) * 8;
    const std::int32_t ldm_b_n = ((lane >> 4) * 8) + (lane & 7);
    const std::int32_t ldm_b_k = ((lane >> 3) & 1) * 8;

    prefetch_a(0);
    prefetch_b_pair(0);
    commit_a(0);
    commit_b(0, 0);
    __syncthreads();

    for (std::int32_t g = 0; g < groups; ++g) {
        const int st = g & 1;
        if (g + 1 < groups) {
            prefetch_a(g + 1);
            if (st == 1) {
                prefetch_b_pair(g + 1);
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = ks * 16;
            std::uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm * 32 + mi * 16;
                ldmatrix_x4_bf16(a_frag[mi], &smem_a[st][m_base + ldm_a_m][k_base + ldm_a_k]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int n_base = wn * 32 + np * 16;
                std::uint32_t b_frag[4];
                ldmatrix_x4_bf16(b_frag, &smem_b[st][n_base + ldm_b_n][k_base + ldm_b_k]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(acc[mi][np * 2], a_frag[mi], b_frag[0], b_frag[1]);
                    mma_m16n8k16_bf16(acc[mi][np * 2 + 1], a_frag[mi], b_frag[2], b_frag[3]);
                }
            }
        }
        if (g + 1 < groups) {
            commit_a(st ^ 1);
            commit_b(st ^ 1, st ^ 1);
        }
        __syncthreads();
    }

    const float inv_clamp = kIsUp ? (1.0F / clamp_scale) : 0.0F;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int mr0 = wm * 32 + mi * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int nc0 = n0 + wn * 32 + ni * 8 + l4 * 2;
            if (nc0 >= n_dim) continue;
            const auto epilogue = [&](float v) -> __nv_bfloat16 {
                if constexpr (kIsUp) {
                    const float h = __bfloat162float(__float2bfloat16_rn(v));
                    const float c = clamp_scale * fast_tanhf(h * inv_clamp);
                    const float r = c > 0.0F ? c : 0.0F;
                    return __float2bfloat16_rn(r * r);
                } else {
                    return __float2bfloat16_rn(v);
                }
            };
            if (mr0 < m_valid) {
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(row0 + mr0) * n_dim + nc0;
                dst[0]             = epilogue(acc[mi][ni][0]);
                if (nc0 + 1 < n_dim) dst[1] = epilogue(acc[mi][ni][1]);
            }
            if (mr1 < m_valid) {
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(row0 + mr1) * n_dim + nc0;
                dst[0]             = epilogue(acc[mi][ni][2]);
                if (nc0 + 1 < n_dim) dst[1] = epilogue(acc[mi][ni][3]);
            }
        }
    }
}

// Atomic-free weighted scatter-reduce from sorted `part [latent, total]` into `acc [latent, tokens]`.
__global__ void __launch_bounds__(256)
    mxfp4_moe_sorted_reduce_kernel(const __nv_bfloat16* __restrict__ part,
                                   const float* __restrict__ wt,
                                   const std::int32_t* __restrict__ tok_to_sorted,
                                   float* __restrict__ acc, std::int32_t latent,
                                   std::int32_t topk) {
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * 256 + static_cast<std::int32_t>(threadIdx.x);
    if (row >= latent) return;
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    float sum                    = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        const std::int32_t sr = tok_to_sorted[base_slot + j];
        if (sr >= 0) {
            sum = fmaf(__bfloat162float(part[static_cast<std::int64_t>(sr) * latent + row]),
                       wt[base_slot + j], sum);
        }
    }
    acc[static_cast<std::int64_t>(tok) * latent + row] = sum;
}

// ============================================================================
// Native Blackwell OMMA.16864 W4A4 MXFP4 Grouped MoE Prefill (INFERNIX_PREFILL_MOE_A4=1).
// Uses mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0:
//   - Zero weight dequantization (loads MXFP4 E2M1 codes + UE8M0 scales verbatim).
//   - 100% coalesced 2-threads/row cp.async.cg.shared.global 3-stage ring pipeline.
//   - kTileM=64 (fits most experts in 1 M-tile -> 1x weight reads) with per-16-token early skip.
//   - Fused register-shuffle MXFP4 quantization in w1 epilogue (4x smaller act DRAM).
//   - Bank-conflict-free 48-byte row stride in SMEM (~28.4 KiB total -> 3 CTAs/SM on GB10).
// ============================================================================
namespace mxfp4_a4_detail {

constexpr int kTileM   = 128; // 1 M-tile covers ~99% of experts at T=2048 & ~92% at T=4096
constexpr int kTileN   = 64;  // 2 N-warps x 32 rows (1 MXFP4 group/warp), same 32 floats/thread
constexpr int kTileK   = 64;  // 2 MXFP4 groups per stage
constexpr int kStages  = 3;   // 2 stages in flight to DRAM while computing on 3rd
constexpr int kCodeLd  = 48;  // 32 B active + 16 B pad (16 B aligned for cp.async, 0 bank conflicts)
constexpr int kWarpsM  = 4;
constexpr int kWarpsN  = 2;
constexpr int kThreads = kWarpsM * kWarpsN * 32; // 256

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending) : "memory");
}

__device__ __forceinline__ std::uint8_t pack_e2m1x2_f32(float lo, float hi) {
    unsigned out;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "mov.b32 %0, {b0, 0, 0, 0};\n\t"
        "}"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(out & 0xFFU);
}

__device__ __forceinline__ void ue8m0_quant_scale(float amax, std::uint8_t& scale_byte,
                                                  float& inv_scale) {
    if (amax <= 0.0F) {
        scale_byte = 0U;
        inv_scale  = 0.0F;
        return;
    }
    const float s        = amax * (1.0F / 6.0F);
    const std::uint32_t b = __float_as_uint(s);
    int e                = static_cast<int>((b + 0x007FFFFFU) >> 23);
    e                    = e < 1 ? 1 : (e > 254 ? 254 : e);
    scale_byte           = static_cast<std::uint8_t>(e);
    inv_scale            = __uint_as_float(static_cast<std::uint32_t>(254 - e) << 23);
}

__device__ __forceinline__ void ldmatrix_x4_u8(unsigned& r0, unsigned& r1, unsigned& r2,
                                               unsigned& r3, const void* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_u8(unsigned& r0, unsigned& r1, const void* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_mxfp4_m16n8k64(float (&c)[4], const unsigned (&a)[4],
                                                   unsigned b0, unsigned b1, unsigned sfa,
                                                   unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kBid),
          "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

} // namespace mxfp4_a4_detail

// Quantize BF16 [k_dim, tokens] into MXFP4 E2M1 codes [k_dim/2, tokens] + UE8M0 scales [k_dim/32, tokens].
// Grid: (tokens), Block: 256 (8 warps; each warp quantizes 32-element groups).
__global__ void __launch_bounds__(256)
    mxfp4_quantize_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                               std::uint8_t* __restrict__ out_codes,
                               std::uint8_t* __restrict__ out_scales,
                               std::int32_t k_dim, std::int32_t tokens) {
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.x);
    if (tok >= tokens) return;
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t groups = k_dim >> 5;
    const __nv_bfloat16* x_row = x + static_cast<std::int64_t>(tok) * k_dim;
    std::uint8_t* c_row        = out_codes + static_cast<std::int64_t>(tok) * (k_dim >> 1);
    std::uint8_t* s_row        = out_scales + static_cast<std::int64_t>(tok) * groups;

    for (std::int32_t g = warp; g < groups; g += 8) {
        const float val = __bfloat162float(x_row[g * 32 + lane]);
        float amax      = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
        }
        std::uint8_t sc_byte = 0U;
        float inv_sc         = 0.0F;
        mxfp4_a4_detail::ue8m0_quant_scale(amax, sc_byte, inv_sc);
        const float q    = val * inv_sc;
        const float q_hi = __shfl_down_sync(0xFFFFFFFFU, q, 1);
        if ((lane & 1) == 0) {
            c_row[g * 16 + (lane >> 1)] = mxfp4_a4_detail::pack_e2m1x2_f32(q, q_hi);
        }
        if (lane == 0) {
            s_row[g] = sc_byte;
        }
    }
}

// Native Blackwell OMMA.16864 W4A4 grouped MXFP4 GEMM.
// kIsUp == true:  reads x_codes/x_scales [latent, tokens], applies clamped_relu2, and quantizes
//                 output directly into out_codes [inter/2, total] + out_scales [inter/32, total].
// kIsUp == false: reads act_codes/act_scales [inter, total], writes BF16 out_bf16 [latent, total].
template <bool kIsUp, int kWarpsM = 4, int kWarpsN = 2, int kMSubtiles = 2>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * 32, (kWarpsM * kWarpsN * 32 <= 128) ? 3 : 2)
    mxfp4_grouped_mma_a4_kernel(const std::uint8_t* __restrict__ a_codes,
                                const std::uint8_t* __restrict__ a_scales,
                                const std::uint64_t* __restrict__ table,
                                const std::int32_t* __restrict__ sorted_tok,
                                const std::int32_t* __restrict__ tile_expert,
                                const std::int32_t* __restrict__ tile_start,
                                const std::int32_t* __restrict__ tile_count,
                                const std::int32_t* __restrict__ total_tiles,
                                std::uint8_t* __restrict__ out_codes,
                                std::uint8_t* __restrict__ out_scales,
                                __nv_bfloat16* __restrict__ out_bf16,
                                std::int32_t n_dim, std::int32_t k_dim, float clamp_scale) {
    using namespace mxfp4_a4_detail;
    constexpr int kTileM_   = kWarpsM * kMSubtiles * 16;
    constexpr int kTileN_   = kWarpsN * 32;
    constexpr int kThreads_ = kWarpsM * kWarpsN * 32;
    constexpr int kWarpM_   = kMSubtiles * 16;

    const std::int32_t t_idx = static_cast<std::int32_t>(blockIdx.y);
    if (t_idx >= *total_tiles) return;

    const std::int32_t e       = tile_expert[t_idx];
    const std::int32_t row0    = tile_start[t_idx];
    const std::int32_t m_valid = tile_count[t_idx];
    const std::int32_t n0      = static_cast<std::int32_t>(blockIdx.x) * kTileN_;

    const std::uint8_t* w_codes = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 0 : 2)]);
    const std::uint8_t* w_scales = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 1 : 3)]);
    const std::int32_t groups  = k_dim >> 5;
    const std::int32_t k_tiles = k_dim >> 6;
    const std::int32_t k_bytes = k_dim >> 1;

    __shared__ __align__(16) std::uint8_t smem_a[kStages][kTileM_][kCodeLd];
    __shared__ __align__(16) std::uint8_t smem_b[kStages][kTileN_][kCodeLd];
    __shared__ std::uint16_t smem_sa[kStages][kTileM_];
    __shared__ std::uint16_t smem_sb[kStages][kTileN_];
    __shared__ std::int32_t s_tok[kTileM_];

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp / kWarpsN;
    const std::int32_t wn   = warp % kWarpsN;

    for (std::int32_t i = tid; i < kTileM_; i += kThreads_) {
        s_tok[i] = i < m_valid ? (kIsUp ? sorted_tok[row0 + i] : (row0 + i)) : -1;
    }
    __syncthreads();

    const auto issue_stage = [&](int st, std::int32_t k64) {
        const std::int64_t k_off = static_cast<std::int64_t>(k64) * 32;
#pragma unroll
        for (int i = tid; i < kTileM_ * 2; i += kThreads_) {
            const int a_m          = i >> 1;
            const int a_half       = i & 1;
            const std::int32_t tok = s_tok[a_m];
            const bool valid       = (tok >= 0);
            const std::uint8_t* p  = valid
                                         ? (a_codes + static_cast<std::int64_t>(tok) * k_bytes +
                                            a_half * 16 + k_off)
                                         : a_codes;
            cp_async_cg_16(&smem_a[st][a_m][a_half * 16], p, valid ? 16 : 0);
        }
#pragma unroll
        for (int i = tid; i < kTileN_ * 2; i += kThreads_) {
            const int b_rn         = i >> 1;
            const int b_half       = i & 1;
            const std::int32_t nr  = n0 + b_rn;
            const bool valid       = (nr < n_dim);
            const std::uint8_t* p  = valid
                                         ? (w_codes + static_cast<std::int64_t>(nr) * k_bytes +
                                            b_half * 16 + k_off)
                                         : w_codes;
            cp_async_cg_16(&smem_b[st][b_rn][b_half * 16], p, valid ? 16 : 0);
        }
        cp_async_commit();
    };

    const auto load_scales = [&](int st, std::int32_t k64) {
        const std::int32_t g0 = k64 << 1;
#pragma unroll
        for (int i = tid; i < kTileN_; i += kThreads_) {
            const std::int32_t nr = n0 + i;
            if (nr < n_dim) {
                const std::uint8_t* ws_p =
                    w_scales + static_cast<std::int64_t>(nr >> 4) * groups * 16 + (nr & 15);
                smem_sb[st][i] =
                    static_cast<std::uint16_t>(__ldg(ws_p + g0 * 16)) |
                    (static_cast<std::uint16_t>(__ldg(ws_p + (g0 + 1) * 16)) << 8);
            } else {
                smem_sb[st][i] = 0U;
            }
        }
#pragma unroll
        for (int i = tid; i < kTileM_; i += kThreads_) {
            const std::int32_t tok = s_tok[i];
            if (tok >= 0) {
                const std::uint8_t* as_p = a_scales + static_cast<std::int64_t>(tok) * groups;
                smem_sa[st][i] =
                    static_cast<std::uint16_t>(__ldg(as_p + g0)) |
                    (static_cast<std::uint16_t>(__ldg(as_p + g0 + 1)) << 8);
            } else {
                smem_sa[st][i] = 0U;
            }
        }
    };

    float acc[kMSubtiles][4][4] = {};
    const std::int32_t gid        = lane >> 2;
    const std::int32_t l4         = lane & 3;
    const std::int32_t a_matrix   = lane >> 3;
    const std::int32_t a_row_off  = (lane & 7) + ((a_matrix & 1) << 3);
    const std::int32_t a_col_byte = (a_matrix >> 1) * 16;
    const std::int32_t b_row_off  = lane & 7;
    const std::int32_t b_col_byte = ((lane >> 3) & 1) * 16;
    const std::int32_t sfa_row    = ((lane & 1) << 3) | (lane >> 2);
    const std::int32_t sfb_row    = lane >> 2;
    const bool active_m0          = (wm * kWarpM_) < m_valid;
    const bool active_m1          = (kMSubtiles > 1) && ((wm * kWarpM_ + 16) < m_valid);

    // 3-stage prologue: launch up to 2 async stages into SMEM before loop starts.
    if (k_tiles > 0) { issue_stage(0, 0); }
    if (k_tiles > 1) { issue_stage(1, 1); }
    if (k_tiles > 0) { load_scales(0, 0); }
    if (k_tiles > 1) { load_scales(1, 1); }
    if (k_tiles > 1) {
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    for (std::int32_t k64 = 0; k64 < k_tiles; ++k64) {
        const int st  = k64 % kStages;
        const int nxt = k64 + 2;
        if (nxt < k_tiles) { issue_stage(nxt % kStages, nxt); }

        if (active_m0) {
            const int mb0 = wm * kWarpM_;
            unsigned a0[4];
            ldmatrix_x4_u8(a0[0], a0[1], a0[2], a0[3], &smem_a[st][mb0 + a_row_off][a_col_byte]);
            const unsigned sa0 = static_cast<unsigned>(smem_sa[st][mb0 + sfa_row]);
            unsigned a1[4];
            unsigned sa1 = 0U;
            if constexpr (kMSubtiles > 1) {
                if (active_m1) {
                    const int mb1 = mb0 + 16;
                    ldmatrix_x4_u8(a1[0], a1[1], a1[2], a1[3],
                                   &smem_a[st][mb1 + a_row_off][a_col_byte]);
                    sa1 = static_cast<unsigned>(smem_sa[st][mb1 + sfa_row]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n_base = wn * 32 + ni * 8;
                unsigned b0, b1;
                ldmatrix_x2_u8(b0, b1, &smem_b[st][n_base + b_row_off][b_col_byte]);
                const unsigned b_sc = static_cast<unsigned>(smem_sb[st][n_base + sfb_row]);
                mma_mxfp4_m16n8k64(acc[0][ni], a0, b0, b1, sa0, b_sc);
                if constexpr (kMSubtiles > 1) {
                    if (active_m1) { mma_mxfp4_m16n8k64(acc[1][ni], a1, b0, b1, sa1, b_sc); }
                }
            }
        }

        if (nxt < k_tiles) {
            load_scales(nxt % kStages, nxt);
            cp_async_wait<1>();
        } else if (k64 + 1 < k_tiles) {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    if (!active_m0) return;

    if constexpr (kIsUp) {
        const float inv_clamp         = 1.0F / clamp_scale;
        const std::int32_t n_warp     = n0 + wn * 32;
        const std::int32_t g_out      = n_warp >> 5;
        const std::int32_t out_groups = n_dim >> 5;
        const std::int32_t out_bytes  = n_dim >> 1;
        const int base_lane           = gid * 4;
        const auto ep = [&](float v) -> float {
            const float h = __bfloat162float(__float2bfloat16_rn(v));
            const float c = clamp_scale * mxfp4_moe_prefill_detail::fast_tanhf(h * inv_clamp);
            const float r = c > 0.0F ? c : 0.0F;
            return r * r;
        };
#pragma unroll
        for (int mi = 0; mi < kMSubtiles; ++mi) {
            if (mi == 1 && !active_m1) break;
            const int m_base = wm * kWarpM_ + mi * 16;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int mr   = m_base + gid + half * 8;
                const float v0 = ep(acc[mi][0][2 * half]);
                const float v1 = ep(acc[mi][0][2 * half + 1]);
                const float v2 = ep(acc[mi][1][2 * half]);
                const float v3 = ep(acc[mi][1][2 * half + 1]);
                const float v4 = ep(acc[mi][2][2 * half]);
                const float v5 = ep(acc[mi][2][2 * half + 1]);
                const float v6 = ep(acc[mi][3][2 * half]);
                const float v7 = ep(acc[mi][3][2 * half + 1]);
                float amax = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                                   fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
                std::uint8_t sc_byte = 0U;
                float inv_sc         = 0.0F;
                ue8m0_quant_scale(amax, sc_byte, inv_sc);
                const unsigned b0 = pack_e2m1x2_f32(v0 * inv_sc, v1 * inv_sc);
                const unsigned b1 = pack_e2m1x2_f32(v2 * inv_sc, v3 * inv_sc);
                const unsigned b2 = pack_e2m1x2_f32(v4 * inv_sc, v5 * inv_sc);
                const unsigned b3 = pack_e2m1x2_f32(v6 * inv_sc, v7 * inv_sc);
                const unsigned u0 = __shfl_sync(0xFFFFFFFFU, b0, base_lane) |
                                    (__shfl_sync(0xFFFFFFFFU, b0, base_lane + 1) << 8) |
                                    (__shfl_sync(0xFFFFFFFFU, b0, base_lane + 2) << 16) |
                                    (__shfl_sync(0xFFFFFFFFU, b0, base_lane + 3) << 24);
                const unsigned u1 = __shfl_sync(0xFFFFFFFFU, b1, base_lane) |
                                    (__shfl_sync(0xFFFFFFFFU, b1, base_lane + 1) << 8) |
                                    (__shfl_sync(0xFFFFFFFFU, b1, base_lane + 2) << 16) |
                                    (__shfl_sync(0xFFFFFFFFU, b1, base_lane + 3) << 24);
                const unsigned u2 = __shfl_sync(0xFFFFFFFFU, b2, base_lane) |
                                    (__shfl_sync(0xFFFFFFFFU, b2, base_lane + 1) << 8) |
                                    (__shfl_sync(0xFFFFFFFFU, b2, base_lane + 2) << 16) |
                                    (__shfl_sync(0xFFFFFFFFU, b2, base_lane + 3) << 24);
                const unsigned u3 = __shfl_sync(0xFFFFFFFFU, b3, base_lane) |
                                    (__shfl_sync(0xFFFFFFFFU, b3, base_lane + 1) << 8) |
                                    (__shfl_sync(0xFFFFFFFFU, b3, base_lane + 2) << 16) |
                                    (__shfl_sync(0xFFFFFFFFU, b3, base_lane + 3) << 24);
                if (l4 == 0 && mr < m_valid && n_warp < n_dim) {
                    const std::int64_t r_idx = static_cast<std::int64_t>(row0 + mr);
                    *reinterpret_cast<uint4*>(out_codes + r_idx * out_bytes + g_out * 16) =
                        make_uint4(u0, u1, u2, u3);
                    out_scales[r_idx * out_groups + g_out] = sc_byte;
                }
            }
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < kMSubtiles; ++mi) {
            if (mi == 1 && !active_m1) break;
            const int mr0 = wm * kWarpM_ + mi * 16 + gid;
            const int mr1 = mr0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nc0 = n0 + wn * 32 + ni * 8 + l4 * 2;
                if (nc0 >= n_dim) continue;
                if (mr0 < m_valid) {
                    __nv_bfloat16* dst =
                        out_bf16 + static_cast<std::int64_t>(row0 + mr0) * n_dim + nc0;
                    dst[0] = __float2bfloat16_rn(acc[mi][ni][0]);
                    if (nc0 + 1 < n_dim) dst[1] = __float2bfloat16_rn(acc[mi][ni][1]);
                }
                if (mr1 < m_valid) {
                    __nv_bfloat16* dst =
                        out_bf16 + static_cast<std::int64_t>(row0 + mr1) * n_dim + nc0;
                    dst[0] = __float2bfloat16_rn(acc[mi][ni][2]);
                    if (nc0 + 1 < n_dim) dst[1] = __float2bfloat16_rn(acc[mi][ni][3]);
                }
            }
        }
    }
}

} // namespace infernix::ops
