#pragma once

// infernix::ops - NemoChonk latent MoE decode/verify kernels:
//   - 8-lane-per-row (4 rows/warp, 100% warp utilization on latent=768 & inter=4096)
//   - Native FP16-FMA (__hfma2) inner dot product with SMEM-staged FP16 activations
//   - SMEM-accelerated single-CTA expert deduplication + optional base-preserving draft pruning.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float ue8m0_to_fp32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); }
    if (s == 255U) { return __uint_as_float(0x7FC00000U); }
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ __half2 mxfp4_pair_to_half2(unsigned byte) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(byte & 0xFFU));
    return out.h2;
}

__device__ __forceinline__ uint4 bf16_u4_to_half_u4(uint4 raw) {
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __half2 dst[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = __float22half2_rn(__bfloat1622float2(src[i]));
    }
    return *reinterpret_cast<const uint4*>(dst);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float fast_tanhf_moe(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

struct ExpertPointers {
    const std::uint8_t* w1_codes;
    const std::uint8_t* w1_scales;
    const std::uint8_t* w2_codes;
    const std::uint8_t* w2_scales;
};

__device__ __forceinline__ ExpertPointers expert_pointers(const std::uint64_t* table,
                                                          std::int32_t e) {
    ExpertPointers out;
    out.w1_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 0]);
    out.w1_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 1]);
    out.w2_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 2]);
    out.w2_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 3]);
    return out;
}

// 8-lane sub-warp computes 1 output row across `kCnt` (1..4) tokens sharing the same MXFP4 weights.
// 8 lanes * 16 B/group = 128 B coalesced cache-line reads; latent=768 (24 groups) = 3 exact steps.
template <int kCnt>
__device__ __forceinline__ void mxfp4_row_dot_f16_multi(
    const __half* __restrict__ s_x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t row, std::int32_t k,
    float (&acc)[kCnt]) {
    const std::int32_t sub_lane  = static_cast<std::int32_t>(threadIdx.x & 7);
    const std::int32_t groups    = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const std::uint8_t* c_row    = codes + static_cast<std::int64_t>(row) * row_bytes;
    const std::uint8_t* st_row =
        scales + static_cast<std::int64_t>(row >> 4) * groups * 16 + (row & 15);
    const std::int32_t k_u4 = k >> 3;
    const uint4* sx_u4      = reinterpret_cast<const uint4*>(s_x);

#pragma unroll
    for (int s = 0; s < kCnt; ++s) acc[s] = 0.0F;

    for (std::int32_t g = sub_lane; g < groups; g += 8) {
        const float sc   = ue8m0_to_fp32(st_row[g * 16]);
        const uint4 w4   = ld_global_cs_u4(c_row + static_cast<std::int64_t>(g) * 16);
        const std::uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
        __half2 hacc[kCnt];
#pragma unroll
        for (int s = 0; s < kCnt; ++s) hacc[s] = __floats2half2_rn(0.0F, 0.0F);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t word = words[c];
            const __half2 q0 = mxfp4_pair_to_half2(word);
            const __half2 q1 = mxfp4_pair_to_half2(word >> 8);
            const __half2 q2 = mxfp4_pair_to_half2(word >> 16);
            const __half2 q3 = mxfp4_pair_to_half2(word >> 24);
            const std::int32_t x_off = g * 4 + c;
#pragma unroll
            for (int s = 0; s < kCnt; ++s) {
                const uint4 xv     = sx_u4[static_cast<std::int64_t>(s) * k_u4 + x_off];
                const __half2* x2  = reinterpret_cast<const __half2*>(&xv);
                hacc[s] = __hfma2(q0, x2[0], hacc[s]);
                hacc[s] = __hfma2(q1, x2[1], hacc[s]);
                hacc[s] = __hfma2(q2, x2[2], hacc[s]);
                hacc[s] = __hfma2(q3, x2[3], hacc[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < kCnt; ++s) {
            const float2 fg = __half22float2(hacc[s]);
            acc[s]          = fmaf(fg.x + fg.y, sc, acc[s]);
        }
    }
#pragma unroll
    for (int s = 0; s < kCnt; ++s) {
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 4, 8);
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 2, 8);
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 1, 8);
    }
}

// Single-token (T=1) up projection: 8 warps x 4 rows/warp = 32 rows/CTA.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_kernel(const __nv_bfloat16* __restrict__ x,
                        const std::int32_t* __restrict__ idx,
                        const std::uint64_t* __restrict__ table,
                        __nv_bfloat16* __restrict__ act, std::int32_t experts,
                        std::int32_t latent, std::int32_t inter, std::int32_t topk,
                        float clamp_scale) {
    extern __shared__ __half s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row       = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    const std::int32_t e         = idx[flat_slot];
    if (e < 0 || e >= experts) return;

    const std::int32_t latent_u4 = latent >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * latent);
    uint4* s_u4       = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
        s_u4[i] = bf16_u4_to_half_u4(x_u4[i]);
    }
    __syncthreads();

    if (row >= inter) return;
    const ExpertPointers p = expert_pointers(table, e);
    float acc[1];
    mxfp4_row_dot_f16_multi<1>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
    if (sub_lane == 0) {
        const float h       = __bfloat162float(__float2bfloat16_rn(acc[0]));
        const float clamped = clamp_scale * fast_tanhf_moe(h * (1.0F / clamp_scale));
        const float r       = clamped > 0.0F ? clamped : 0.0F;
        act[flat_slot * inter + row] = __float2bfloat16_rn(r * r);
    }
}

// Single-token (T=1) down projection: 8 warps x 4 rows/warp = 32 rows/CTA.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_kernel(const __nv_bfloat16* __restrict__ act,
                          const std::int32_t* __restrict__ idx,
                          const std::uint64_t* __restrict__ table,
                          __nv_bfloat16* __restrict__ part, std::int32_t experts,
                          std::int32_t latent, std::int32_t inter, std::int32_t topk) {
    extern __shared__ __half s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row       = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    const std::int32_t e         = idx[flat_slot];
    if (e < 0 || e >= experts) return;

    const std::int32_t inter_u4 = inter >> 3;
    const uint4* a_u4           = reinterpret_cast<const uint4*>(act + flat_slot * inter);
    uint4* s_u4                 = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < inter_u4; i += kWarps * 32) {
        s_u4[i] = bf16_u4_to_half_u4(a_u4[i]);
    }
    __syncthreads();

    if (row >= latent) return;
    const ExpertPointers p = expert_pointers(table, e);
    float acc[1];
    mxfp4_row_dot_f16_multi<1>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
    if (sub_lane == 0) {
        part[flat_slot * latent + row] = __float2bfloat16_rn(acc[0]);
    }
}

__global__ void mxfp4_moe_reduce_kernel(const __nv_bfloat16* __restrict__ part,
                                        const float* __restrict__ wt,
                                        float* __restrict__ acc, std::int32_t latent,
                                        std::int32_t topk) {
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
        static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.y);
    if (row >= latent) return;
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    float sum = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        const float w = wt[base_slot + j];
        if (w != 0.0F) {
            sum = fmaf(__bfloat162float(part[(base_slot + j) * latent + row]), w, sum);
        }
    }
    acc[static_cast<std::int64_t>(tok) * latent + row] = sum;
}

// SMEM-accelerated single-warp expert deduplication + optional base-preserving draft pruning
// (`total = topk * tokens <= 160`, `tokens <= 16`). Eliminates slow global-memory O(N^2) search.
__global__ void __launch_bounds__(32)
    mxfp4_moe_group_small_kernel(const std::int32_t* __restrict__ idx,
                                 const float* __restrict__ wt,
                                 float* __restrict__ wt_eff,
                                 std::int32_t* __restrict__ u_expert,
                                 std::int32_t* __restrict__ u_count,
                                 std::int32_t* __restrict__ u_slots,
                                 std::int32_t* __restrict__ u_toks,
                                 std::int32_t* __restrict__ num_unique,
                                 std::int32_t experts, std::int32_t topk,
                                 std::int32_t tokens, float draft_prune_cutoff,
                                 std::uint32_t base_token_mask, float route_scale) {
    constexpr std::int32_t kMaxSlots  = 160;
    constexpr std::int32_t kMaxPerExp = 16;
    __shared__ std::int32_t s_idx[kMaxSlots];
    __shared__ float s_wt[kMaxSlots];
    __shared__ std::int32_t s_expert[kMaxSlots];
    __shared__ std::int32_t s_count[kMaxSlots];
    __shared__ std::int32_t s_slots[kMaxSlots * kMaxPerExp];
    __shared__ std::int32_t s_toks[kMaxSlots * kMaxPerExp];
    __shared__ std::uint8_t s_has_base[kMaxSlots];
    __shared__ float s_wsum[kMaxSlots];

    const std::int32_t lane  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total = topk * tokens;
    for (std::int32_t i = lane; i < total; i += 32) {
        s_idx[i] = idx[i];
        s_wt[i]  = wt[i];
    }
    __syncwarp();

    std::int32_t nu = 0;
    for (std::int32_t flat = 0; flat < total; ++flat) {
        const std::int32_t e = s_idx[flat];
        if (e < 0 || e >= experts) {
            if (lane == 0) { s_wt[flat] = 0.0F; }
            continue;
        }
        std::int32_t found = -1;
        for (std::int32_t base = 0; base < nu; base += 32) {
            const std::int32_t u = base + lane;
            const unsigned mask  = __ballot_sync(0xFFFFFFFFU, (u < nu) && (s_expert[u] == e));
            if (mask != 0U) {
                found = base + (__ffs(mask) - 1);
                break;
            }
        }
        if (lane == 0) {
            if (found < 0) {
                found             = nu++;
                s_expert[found]   = e;
                s_count[found]    = 0;
                s_has_base[found] = 0U;
                s_wsum[found]     = 0.0F;
            }
            const std::int32_t c   = s_count[found];
            const std::int32_t tok = flat / topk;
            if (c < kMaxPerExp) {
                s_slots[found * kMaxPerExp + c] = flat;
                s_toks[found * kMaxPerExp + c]  = tok;
                s_count[found]                  = c + 1;
            }
            if (((base_token_mask >> tok) & 1U) != 0U) {
                s_has_base[found] = 1U;
            }
            s_wsum[found] += s_wt[flat];
        }
        __syncwarp();
        nu = __shfl_sync(0xFFFFFFFFU, nu, 0);
    }

    if (draft_prune_cutoff > 0.0F) {
        std::int32_t pruned_flag = 0;
        if (lane == 0) {
            std::int32_t out_u = 0;
            for (std::int32_t u = 0; u < nu; ++u) {
                const bool keep        = (s_has_base[u] != 0U) || (s_wsum[u] >= draft_prune_cutoff);
                const std::int32_t cnt = s_count[u];
                if (keep) {
                    if (out_u != u) {
                        s_expert[out_u] = s_expert[u];
                        s_count[out_u]  = cnt;
                        for (std::int32_t c = 0; c < cnt; ++c) {
                            s_slots[out_u * kMaxPerExp + c] = s_slots[u * kMaxPerExp + c];
                            s_toks[out_u * kMaxPerExp + c]  = s_toks[u * kMaxPerExp + c];
                        }
                    }
                    ++out_u;
                } else {
                    pruned_flag = 1;
                    for (std::int32_t c = 0; c < cnt; ++c) {
                        s_wt[s_slots[u * kMaxPerExp + c]] = 0.0F;
                    }
                }
            }
            nu = out_u;
        }
        nu          = __shfl_sync(0xFFFFFFFFU, nu, 0);
        pruned_flag = __shfl_sync(0xFFFFFFFFU, pruned_flag, 0);
        if (pruned_flag != 0 && route_scale > 0.0F && lane < tokens &&
            (((base_token_mask >> lane) & 1U) == 0U)) {
            float kept_sum          = 0.0F;
            const std::int32_t base = lane * topk;
            for (std::int32_t j = 0; j < topk; ++j) kept_sum += s_wt[base + j];
            if (kept_sum > 0.0F) {
                const float renorm = route_scale / kept_sum;
                for (std::int32_t j = 0; j < topk; ++j) s_wt[base + j] *= renorm;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        *num_unique = nu;
    }
    __syncwarp();

    for (std::int32_t i = lane; i < total; i += 32) { wt_eff[i] = s_wt[i]; }
    for (std::int32_t u = lane; u < nu; u += 32) {
        u_expert[u] = s_expert[u];
        u_count[u]  = s_count[u];
    }
    for (std::int32_t i = lane; i < nu * kMaxPerExp; i += 32) {
        u_slots[i] = s_slots[i];
        u_toks[i]  = s_toks[i];
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_dedup_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint64_t* __restrict__ table,
                              const std::int32_t* __restrict__ u_expert,
                              const std::int32_t* __restrict__ u_count,
                              const std::int32_t* __restrict__ u_slots,
                              const std::int32_t* __restrict__ u_toks,
                              const std::int32_t* __restrict__ num_unique,
                              __nv_bfloat16* __restrict__ act,
                              std::int32_t latent, std::int32_t inter,
                              float clamp_scale) {
    extern __shared__ __half s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row       = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t latent_u4 = latent >> 3;
    const float inv_clamp        = 1.0F / clamp_scale;

    const auto emit_up = [&](float d) -> __nv_bfloat16 {
        const float h = __bfloat162float(__float2bfloat16_rn(d));
        const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
        const float r = c > 0.0F ? c : 0.0F;
        return __float2bfloat16_rn(r * r);
    };

    for (std::int32_t c0 = 0; c0 < count; c0 += 4) {
        const std::int32_t c_cnt = min(4, count - c0);
        for (std::int32_t s = 0; s < c_cnt; ++s) {
            const std::int32_t tok = u_toks[u * 16 + c0 + s];
            const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * latent);
            uint4* dst       = reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * latent);
            for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
                dst[i] = bf16_u4_to_half_u4(src[i]);
            }
        }
        __syncthreads();
        if (row < inter) {
            if (c_cnt == 1) {
                float acc[1];
                mxfp4_row_dot_f16_multi<1>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
                if (sub_lane == 0) act[static_cast<std::int64_t>(u_slots[u * 16 + c0]) * inter + row] = emit_up(acc[0]);
            } else if (c_cnt == 2) {
                float acc[2];
                mxfp4_row_dot_f16_multi<2>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
                if (sub_lane == 0) {
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * inter + row] = emit_up(acc[0]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * inter + row] = emit_up(acc[1]);
                }
            } else if (c_cnt == 3) {
                float acc[3];
                mxfp4_row_dot_f16_multi<3>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
                if (sub_lane == 0) {
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * inter + row] = emit_up(acc[0]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * inter + row] = emit_up(acc[1]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 2]) * inter + row] = emit_up(acc[2]);
                }
            } else {
                float acc[4];
                mxfp4_row_dot_f16_multi<4>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
                if (sub_lane == 0) {
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * inter + row] = emit_up(acc[0]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * inter + row] = emit_up(acc[1]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 2]) * inter + row] = emit_up(acc[2]);
                    act[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 3]) * inter + row] = emit_up(acc[3]);
                }
            }
        }
        __syncthreads();
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_dedup_kernel(const __nv_bfloat16* __restrict__ act,
                                const std::uint64_t* __restrict__ table,
                                const std::int32_t* __restrict__ u_expert,
                                const std::int32_t* __restrict__ u_count,
                                const std::int32_t* __restrict__ u_slots,
                                const std::int32_t* __restrict__ num_unique,
                                __nv_bfloat16* __restrict__ part,
                                std::int32_t latent, std::int32_t inter) {
    extern __shared__ __half s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & 7;
    const std::int32_t sub_row  = lane >> 3;
    const std::int32_t row      = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t inter_u4 = inter >> 3;

    for (std::int32_t c0 = 0; c0 < count; c0 += 4) {
        const std::int32_t c_cnt = min(4, count - c0);
        for (std::int32_t s = 0; s < c_cnt; ++s) {
            const std::int64_t slot = u_slots[u * 16 + c0 + s];
            const uint4* src = reinterpret_cast<const uint4*>(act + slot * inter);
            uint4* dst       = reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * inter);
            for (std::int32_t i = tid; i < inter_u4; i += kWarps * 32) {
                dst[i] = bf16_u4_to_half_u4(src[i]);
            }
        }
        __syncthreads();
        if (row < latent) {
            if (c_cnt == 1) {
                float acc[1];
                mxfp4_row_dot_f16_multi<1>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
                if (sub_lane == 0) part[static_cast<std::int64_t>(u_slots[u * 16 + c0]) * latent + row] = __float2bfloat16_rn(acc[0]);
            } else if (c_cnt == 2) {
                float acc[2];
                mxfp4_row_dot_f16_multi<2>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
                if (sub_lane == 0) {
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * latent + row] = __float2bfloat16_rn(acc[0]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * latent + row] = __float2bfloat16_rn(acc[1]);
                }
            } else if (c_cnt == 3) {
                float acc[3];
                mxfp4_row_dot_f16_multi<3>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
                if (sub_lane == 0) {
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * latent + row] = __float2bfloat16_rn(acc[0]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * latent + row] = __float2bfloat16_rn(acc[1]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 2]) * latent + row] = __float2bfloat16_rn(acc[2]);
                }
            } else {
                float acc[4];
                mxfp4_row_dot_f16_multi<4>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
                if (sub_lane == 0) {
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 0]) * latent + row] = __float2bfloat16_rn(acc[0]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 1]) * latent + row] = __float2bfloat16_rn(acc[1]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 2]) * latent + row] = __float2bfloat16_rn(acc[2]);
                    part[static_cast<std::int64_t>(u_slots[u * 16 + c0 + 3]) * latent + row] = __float2bfloat16_rn(acc[3]);
                }
            }
        }
        __syncthreads();
    }
}

} // namespace infernix::ops
