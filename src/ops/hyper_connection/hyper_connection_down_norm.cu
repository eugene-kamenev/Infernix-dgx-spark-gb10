#include "ops/hyper_connection/hyper_connection_down_norm.h"

#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q8/q8_a16_mma.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams       = 4;
constexpr int kDownBM        = 128;
constexpr int kDownMaxTail   = 4;
constexpr int kDownAsRows    = kDownBM + 8;            // 136 rows (128 main + 8 tail for ldmatrix_x2)
constexpr int kDownCrRows    = kDownBM + kDownMaxTail; // 132 rows
constexpr int kDownCrRowsA8  = kDownBM + 8;            // 136 rows (128 main + 8 tail for W8A8 ldmatrix_x2)
constexpr int kW8A8Stride    = 80;                     // 64B payload + 16B pad (0 SMEM bank conflicts)
constexpr int kDownBN        = 64;
constexpr int kDownBK        = 64;
constexpr int kDownThreads   = 256; // 8 warps: 4 warp-M (WM=32) x 2 warp-N (WN=32)

__device__ __forceinline__ float hc_down_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

template <class NormWeight, bool FullN, bool HasTail, bool Fp8Residual = false>
__global__ __launch_bounds__(kDownThreads, 2) void hc_down_norm_gates_q8_kernel(
    Q8LinearOperands operands, const NormWeight* __restrict__ norm_weight,
    const float* __restrict__ inv_rms, int hidden, bf16* __restrict__ mix,
    float* __restrict__ inject) {
    const auto* __restrict__ residual     = operands.x;
    const auto* __restrict__ residual_u8  = reinterpret_cast<const std::uint8_t*>(operands.x);
    const auto* __restrict__ codes    = operands.codes;
    const auto* __restrict__ scales   = operands.scales;
    const int m                       = operands.rows;
    const int k                       = operands.k;
    const int tokens                  = operands.tokens;
    const int kg                      = operands.padded_k / 32;
    const int nkt                     = k / kDownBK;

    // 17,408 + 16,384 + 8,448 + 2,112 = 44,352 B (2 CTAs/SM on 100 KiB SMEM, 0 spills).
    __shared__ alignas(16) bf16 As[kDownAsRows * kDownBK];
    __shared__ alignas(16) bf16 Bs[2][kDownBN * kDownBK];
    __shared__ alignas(16) std::uint8_t Cr[kDownCrRows * kDownBK];
    __shared__ alignas(16) std::uint8_t Sr[kDownCrRows * 16];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..3 (32 rows each)
    const int wn     = warp & 1;  // 0..1 (32 tokens each)
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int tile_m = static_cast<int>(blockIdx.x); // 0 or 1
    const int tile_n = static_cast<int>(blockIdx.y);
    const int m0     = tile_m * kDownBM;
    const int n0     = tile_n * kDownBN;

    const bool do_tail    = HasTail && (tile_m == 1);
    const int tail_rows   = do_tail ? (m - 256) : 0;
    const int active_rows = kDownBM + tail_rows;

    if constexpr (HasTail) {
        if (do_tail) {
            for (int item = tid; item < 8 * (kDownBK / 8); item += kDownThreads) {
                const int r = item >> 3;
                const int c = (item & 7) << 3;
                if (r >= tail_rows) {
                    store_vec(&As[(kDownBM + r) * kDownBK + q8_g32_swz64(kDownBM + r, c)],
                              uint4{0u, 0u, 0u, 0u});
                }
            }
        }
    }

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
    float tail_acc[4][4];
    if constexpr (HasTail) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            tail_acc[ni][0] = 0.0f;
            tail_acc[ni][1] = 0.0f;
            tail_acc[ni][2] = 0.0f;
            tail_acc[ni][3] = 0.0f;
        }
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int k8       = tid & 7;

    // Async global -> SMEM staging of raw residual (overlapped with MMA).
    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * kDownBK;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kDownThreads; // 512 items = 64 tokens x 8 chunks
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            auto* dst      = &Bs[stage][nl * kDownBK + q8_g32_swz64(nl, k8 << 3)];
            if constexpr (Fp8Residual) {
                if constexpr (FullN) {
                    cp_async<8>(dst, &residual_u8[static_cast<std::int64_t>(nn) * k + k0 + (k8 << 3)]);
                } else {
                    const bool ok = nn < tokens;
                    cp_async_zfill<8>(
                        dst, &residual_u8[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (k8 << 3)], ok ? 8 : 0);
                }
            } else {
                if constexpr (FullN) {
                    cp_async<16, Cache::cg>(dst, &residual[static_cast<std::int64_t>(nn) * k + k0 + (k8 << 3)]);
                } else {
                    const bool ok = nn < tokens;
                    cp_async_zfill<16, Cache::cg>(
                        dst, &residual[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (k8 << 3)], ok ? 16 : 0);
                }
            }
        }
    };

    // In-place SMEM per-stream RMSNorm on Bs[stage] right beside dequant_w (0 extra barriers, 0 extra SMEM).
    auto norm_x = [&](int stage, int kt) {
        const int k0         = kt * kDownBK;
        const int kk         = k0 + (k8 << 3);
        const int stream_idx = k0 / hidden;
        float wf[8];
        if constexpr (sizeof(NormWeight) == 4) {
            const float4 w0 = *reinterpret_cast<const float4*>(&norm_weight[kk]);
            const float4 w1 = *reinterpret_cast<const float4*>(&norm_weight[kk + 4]);
            wf[0] = 1.0f + w0.x; wf[1] = 1.0f + w0.y; wf[2] = 1.0f + w0.z; wf[3] = 1.0f + w0.w;
            wf[4] = 1.0f + w1.x; wf[5] = 1.0f + w1.y; wf[6] = 1.0f + w1.z; wf[7] = 1.0f + w1.w;
        } else {
            const uint4 w_packed = *reinterpret_cast<const uint4*>(&norm_weight[kk]);
            const bf16* ws       = reinterpret_cast<const bf16*>(&w_packed);
#pragma unroll
            for (int j = 0; j < 8; ++j) { wf[j] = 1.0f + __bfloat162float(ws[j]); }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kDownThreads;
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            if constexpr (!FullN) {
                if (nn >= tokens) { continue; }
            }
            auto* slot           = &Bs[stage][nl * kDownBK + q8_g32_swz64(nl, k8 << 3)];
            const float inv      = inv_rms[static_cast<std::size_t>(nn) * kStreams + stream_idx];
            uint4 out_packed;
            bf16* os = reinterpret_cast<bf16*>(&out_packed);
            if constexpr (Fp8Residual) {
                const uint2 r_fp8     = load_vec<uint2>(slot);
                const auto* pairs_u16 = reinterpret_cast<const std::uint16_t*>(&r_fp8);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(pairs_u16[p], __NV_E4M3);
                    const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                    os[2 * p]              = __float2bfloat16_rn((f2.x * inv) * wf[2 * p]);
                    os[2 * p + 1]          = __float2bfloat16_rn((f2.y * inv) * wf[2 * p + 1]);
                }
            } else {
                const uint4 r_packed = load_vec<uint4>(slot);
                const bf16* rs       = reinterpret_cast<const bf16*>(&r_packed);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    os[j] = __float2bfloat16_rn((__bfloat162float(rs[j]) * inv) * wf[j]);
                }
            }
            store_vec(slot, out_packed);
        }
    };

    auto stage_w = [&](int kt) {
        const int g0      = kt * 2;
        const int n_items = active_rows * 4;
#pragma unroll 1
        for (int item = tid; item < n_items; item += kDownThreads) {
            const int row         = item >> 2;
            const int chunk       = item & 3;
            const int grow        = m0 + row;
            const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
            cp_async<16, Cache::ca>(&Cr[row * kDownBK + chunk * 16], &codes[gi * 32 + chunk * 16]);
        }
        if ((kt & 3) == 0) {
            for (int row = tid; row < active_rows; row += kDownThreads) {
                const int grow        = m0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
                cp_async<16, Cache::ca>(&Sr[row * 16], &scales[gi * 2]);
            }
        }
    };

    auto dequant_w = [&](int kt) {
        const int scale_tile_offset = (kt & 3) * 4;
        const int n_chunks          = active_rows * (kDownBK / 8);
#pragma unroll 1
        for (int item = tid; item < n_chunks; item += kDownThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            const int col   = chunk << 3;
            const int gg    = col >> 5;
            const float scale =
                __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                    &Sr[row * 16 + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * kDownBK + col]);
            Q8Bf16x8Bits decoded;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
                const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
                decoded.pair[pair]  = __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                                            static_cast<float>(q1) * scale);
            }
            store_vec(&As[row * kDownBK + q8_g32_swz64(row, col)], decoded.raw);
        }
    };

    stage_x(0, 0);
    stage_w(0);
    cp_commit();

#pragma unroll 2
    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        dequant_w(kt);
        norm_x(stage, kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_x(next & 1, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][4];
        unsigned bf[4][2];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_addr(&As[ar * kDownBK + q8_g32_swz64(ar, ac)]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn * 32 + ni * 8 + b_rin;
                const int bc = ks * 16 + b_koff;
                ldmatrix_x2(bf[ni][0], bf[ni][1],
                            smem_addr(&Bs[stage][br * kDownBK + q8_g32_swz64(br, bc)]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
            if constexpr (HasTail) {
                if (do_tail && wm == 0) {
                    unsigned ta0, ta2;
                    const int tr = kDownBM + b_rin;
                    const int tc = ks * 16 + b_koff;
                    ldmatrix_x2(ta0, ta2, smem_addr(&As[tr * kDownBK + q8_g32_swz64(tr, tc)]));
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_bf16(tail_acc[ni][0], tail_acc[ni][1], tail_acc[ni][2], tail_acc[ni][3],
                                 ta0, 0u, ta2, 0u, bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
    }

    constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
    auto store_mix = [&](int row, int col, float val) {
        if (FullN || col < tokens) {
            const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
            mix[static_cast<std::size_t>(col) * 256 + row] = __float2bfloat16_rn(v * hc_down_sigmoid(v));
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
            store_mix(r0, c0, acc[mi][ni][0]);
            store_mix(r0, c0 + 1, acc[mi][ni][1]);
            store_mix(r0 + 8, c0, acc[mi][ni][2]);
            store_mix(r0 + 8, c0 + 1, acc[mi][ni][3]);
        }
    }

    if constexpr (HasTail) {
        if (do_tail && wm == 0 && gid < tail_rows && inject != nullptr) {
            auto store_inj = [&](int col, float val) {
                if (FullN || col < tokens) {
                    const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
                    inject[static_cast<std::size_t>(col) * kStreams + gid] = 2.0F * hc_down_sigmoid(v);
                }
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
                store_inj(c0, tail_acc[ni][0]);
                store_inj(c0 + 1, tail_acc[ni][1]);
            }
        }
    }
}

template <class NormWeight, bool FullN, bool HasTail>
__global__ __launch_bounds__(kDownThreads, 2) void hc_down_norm_gates_q8_fp8_kernel(
    Q8LinearOperands operands, const NormWeight* __restrict__ norm_weight,
    const float* __restrict__ inv_rms, int hidden, bf16* __restrict__ mix,
    float* __restrict__ inject) {
    const auto* __restrict__ residual_u8 = reinterpret_cast<const std::uint8_t*>(operands.x);
    const auto* __restrict__ codes       = operands.codes;
    const auto* __restrict__ scales      = operands.scales;
    const int m                          = operands.rows;
    const int k                          = operands.k;
    const int tokens                     = operands.tokens;
    const int kg                         = operands.padded_k / 32;
    const int nkt                        = k / kDownBK;

    // FP8 MMA SMEM: 10,880 + 10,240 + 8,448 + 2,112 = 31,680 B (<= 32 KiB, 3 CTAs/SM eligible on SMEM, 0 spills).
    __shared__ alignas(16) std::uint8_t As_fp8[kDownCrRowsA8 * kW8A8Stride];
    __shared__ alignas(16) std::uint8_t Bs_fp8[2][kDownBN * kW8A8Stride];
    __shared__ alignas(16) std::uint8_t Cr[kDownCrRows * kDownBK];
    __shared__ alignas(16) std::uint8_t Sr[kDownCrRows * 16];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..3 (32 rows each)
    const int wn     = warp & 1;  // 0..1 (32 tokens each)
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int tile_m = static_cast<int>(blockIdx.x); // 0 or 1
    const int tile_n = static_cast<int>(blockIdx.y);
    const int m0     = tile_m * kDownBM;
    const int n0     = tile_n * kDownBN;

    const bool do_tail    = HasTail && (tile_m == 1);
    const int tail_rows   = do_tail ? (m - 256) : 0;
    const int active_rows = kDownBM + tail_rows;

    if constexpr (HasTail) {
        if (do_tail) {
            for (int item = tid; item < 8 * (kDownBK / 16); item += kDownThreads) {
                const int r = item >> 2;
                const int c = (item & 3) << 4;
                if (r >= tail_rows) {
                    store_vec(&As_fp8[(kDownBM + r) * kW8A8Stride + c], uint4{0u, 0u, 0u, 0u});
                }
            }
        }
    }

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
    float tail_acc[4][4];
    if constexpr (HasTail) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            tail_acc[ni][0] = 0.0f;
            tail_acc[ni][1] = 0.0f;
            tail_acc[ni][2] = 0.0f;
            tail_acc[ni][3] = 0.0f;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4; // 0 or 16 bytes
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4; // 0 or 16 bytes
    const int k8         = tid & 7;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * kDownBK;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kDownThreads; // 512 items = 64 tokens x 8 chunks
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            auto* dst      = &Bs_fp8[stage][nl * kW8A8Stride + (k8 << 3)];
            if constexpr (FullN) {
                cp_async<8>(dst, &residual_u8[static_cast<std::int64_t>(nn) * k + k0 + (k8 << 3)]);
            } else {
                const bool ok = nn < tokens;
                cp_async_zfill<8>(
                    dst, &residual_u8[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (k8 << 3)], ok ? 8 : 0);
            }
        }
    };

    auto norm_x_fp8 = [&](int stage, int kt) {
        const int k0         = kt * kDownBK;
        const int kk         = k0 + (k8 << 3);
        const int stream_idx = k0 / hidden;
        float wf[8];
        if constexpr (sizeof(NormWeight) == 4) {
            const float4 w0 = *reinterpret_cast<const float4*>(&norm_weight[kk]);
            const float4 w1 = *reinterpret_cast<const float4*>(&norm_weight[kk + 4]);
            wf[0] = 1.0f + w0.x; wf[1] = 1.0f + w0.y; wf[2] = 1.0f + w0.z; wf[3] = 1.0f + w0.w;
            wf[4] = 1.0f + w1.x; wf[5] = 1.0f + w1.y; wf[6] = 1.0f + w1.z; wf[7] = 1.0f + w1.w;
        } else {
            const uint4 w_packed = *reinterpret_cast<const uint4*>(&norm_weight[kk]);
            const bf16* ws       = reinterpret_cast<const bf16*>(&w_packed);
#pragma unroll
            for (int j = 0; j < 8; ++j) { wf[j] = 1.0f + __bfloat162float(ws[j]); }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kDownThreads;
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            if constexpr (!FullN) {
                if (nn >= tokens) { continue; }
            }
            auto* slot            = &Bs_fp8[stage][nl * kW8A8Stride + (k8 << 3)];
            const uint2 r_fp8     = load_vec<uint2>(slot);
            const auto* pairs_u16 = reinterpret_cast<const std::uint16_t*>(&r_fp8);
            const float inv       = inv_rms[static_cast<std::size_t>(nn) * kStreams + stream_idx];
            std::uint16_t out_p[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(pairs_u16[p], __NV_E4M3);
                const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                const float2 scaled    = make_float2((f2.x * inv) * wf[2 * p], (f2.y * inv) * wf[2 * p + 1]);
                out_p[p]               = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
            }
            store_vec(slot, *reinterpret_cast<const uint2*>(out_p));
        }
    };

    auto stage_w = [&](int kt) {
        const int g0      = kt * 2;
        const int n_items = active_rows * 4;
#pragma unroll 1
        for (int item = tid; item < n_items; item += kDownThreads) {
            const int row         = item >> 2;
            const int chunk       = item & 3;
            const int grow        = m0 + row;
            const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
            cp_async<16, Cache::ca>(&Cr[row * kDownBK + chunk * 16], &codes[gi * 32 + chunk * 16]);
        }
        if ((kt & 3) == 0) {
            for (int row = tid; row < active_rows; row += kDownThreads) {
                const int grow        = m0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
                cp_async<16, Cache::ca>(&Sr[row * 16], &scales[gi * 2]);
            }
        }
    };

    auto dequant_w_fp8 = [&](int kt) {
        const int scale_tile_offset = (kt & 3) * 4;
        const int n_chunks          = active_rows * (kDownBK / 8);
#pragma unroll 1
        for (int item = tid; item < n_chunks; item += kDownThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            const int col   = chunk << 3;
            const int gg    = col >> 5;
            const float scale =
                __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                    &Sr[row * 16 + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * kDownBK + col]);
            std::uint16_t out_p[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
                const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
                out_p[pair] = __nv_cvt_float2_to_fp8x2(
                    make_float2(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale),
                    __NV_SATFINITE, __NV_E4M3);
            }
            store_vec(&As_fp8[row * kW8A8Stride + col], *reinterpret_cast<const uint2*>(out_p));
        }
    };

    stage_x(0, 0);
    stage_w(0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        dequant_w_fp8(kt);
        norm_x_fp8(stage, kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_x(next & 1, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][4];
        unsigned bf[4][2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_rowoff;
                const int ac = ks * 32 + a_coloff_b;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_addr(&As_fp8[ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn * 32 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&Bs_fp8[stage][br * kW8A8Stride + bc]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_fp8_e4m3(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
            if constexpr (HasTail) {
                if (do_tail && wm == 0) {
                    unsigned ta0, ta2;
                    const int tr = kDownBM + b_rin;
                    const int tc = ks * 32 + b_koff_b;
                    ldmatrix_x2(ta0, ta2, smem_addr(&As_fp8[tr * kW8A8Stride + tc]));
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_fp8_e4m3(tail_acc[ni][0], tail_acc[ni][1], tail_acc[ni][2], tail_acc[ni][3],
                                     ta0, 0u, ta2, 0u, bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
    }

    constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
    auto store_mix = [&](int row, int col, float val) {
        if (FullN || col < tokens) {
            const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
            mix[static_cast<std::size_t>(col) * 256 + row] = __float2bfloat16_rn(v * hc_down_sigmoid(v));
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
            store_mix(r0, c0, acc[mi][ni][0]);
            store_mix(r0, c0 + 1, acc[mi][ni][1]);
            store_mix(r0 + 8, c0, acc[mi][ni][2]);
            store_mix(r0 + 8, c0 + 1, acc[mi][ni][3]);
        }
    }

    if constexpr (HasTail) {
        if (do_tail && wm == 0 && gid < tail_rows && inject != nullptr) {
            auto store_inj = [&](int col, float val) {
                if (FullN || col < tokens) {
                    const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
                    inject[static_cast<std::size_t>(col) * kStreams + gid] = 2.0F * hc_down_sigmoid(v);
                }
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
                store_inj(c0, tail_acc[ni][0]);
                store_inj(c0 + 1, tail_acc[ni][1]);
            }
        }
    }
}

template <class NormWeight, bool FullN, bool HasTail>
__global__ __launch_bounds__(kDownThreads, HasTail ? 1 : 2) void hc_down_norm_gates_prepacked_fp8_kernel(
    const std::uint8_t* __restrict__ residual_u8, const std::uint8_t* __restrict__ w_fp8,
    const NormWeight* __restrict__ norm_weight, const float* __restrict__ inv_rms, int m, int k,
    int tokens, int hidden, bf16* __restrict__ mix, float* __restrict__ inject) {
    constexpr int kPreBN = 128;
    const int nkt        = k / kDownBK;

    // 21,760 + 20,480 = 42,240 B SMEM (2 CTAs/SM fit in 100 KiB on sm_121a), 0 Cr/Sr dequant overhead.
    __shared__ alignas(16) std::uint8_t As_fp8[2][kDownCrRowsA8 * kW8A8Stride];
    __shared__ alignas(16) std::uint8_t Bs_fp8[2][kPreBN * kW8A8Stride];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..3 (32 rows each)
    const int wn     = warp & 1;  // 0..1 (64 tokens each)
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int tile_m = static_cast<int>(blockIdx.x); // 0 or 1
    const int tile_n = static_cast<int>(blockIdx.y);
    const int m0     = tile_m * kDownBM;
    const int n0     = tile_n * kPreBN;

    const bool do_tail    = HasTail && (tile_m == 1);
    const int tail_rows   = do_tail ? (m - 256) : 0;
    const int active_rows = do_tail ? kDownCrRowsA8 : kDownBM;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
    float tail_acc[8][4];
    if constexpr (HasTail) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            tail_acc[ni][0] = 0.0f;
            tail_acc[ni][1] = 0.0f;
            tail_acc[ni][2] = 0.0f;
            tail_acc[ni][3] = 0.0f;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4;
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4;
    const int k8         = tid & 7;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * kDownBK;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int item = tid + s * kDownThreads; // 1024 items = 128 tokens x 8 chunks
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            auto* dst      = &Bs_fp8[stage][nl * kW8A8Stride + (k8 << 3)];
            if constexpr (FullN) {
                cp_async<8>(dst, &residual_u8[static_cast<std::int64_t>(nn) * k + k0 + (k8 << 3)]);
            } else {
                const bool ok = nn < tokens;
                cp_async_zfill<8>(
                    dst, &residual_u8[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (k8 << 3)], ok ? 8 : 0);
            }
        }
    };

    auto stage_w = [&](int stage, int kt) {
        const int k0      = kt * kDownBK;
        const int n_items = active_rows * 4;
#pragma unroll 1
        for (int item = tid; item < n_items; item += kDownThreads) {
            const int row   = item >> 2;
            const int chunk = item & 3;
            const int grow  = m0 + row;
            cp_async<16, Cache::ca>(&As_fp8[stage][row * kW8A8Stride + chunk * 16],
                                    &w_fp8[static_cast<std::int64_t>(grow) * k + k0 + chunk * 16]);
        }
    };

    auto norm_x_fp8 = [&](int stage, int kt) {
        const int k0         = kt * kDownBK;
        const int kk         = k0 + (k8 << 3);
        const int stream_idx = k0 / hidden;
        float wf[8];
        if constexpr (sizeof(NormWeight) == 4) {
            const float4 w0 = *reinterpret_cast<const float4*>(&norm_weight[kk]);
            const float4 w1 = *reinterpret_cast<const float4*>(&norm_weight[kk + 4]);
            wf[0] = 1.0f + w0.x; wf[1] = 1.0f + w0.y; wf[2] = 1.0f + w0.z; wf[3] = 1.0f + w0.w;
            wf[4] = 1.0f + w1.x; wf[5] = 1.0f + w1.y; wf[6] = 1.0f + w1.z; wf[7] = 1.0f + w1.w;
        } else {
            const uint4 w_packed = *reinterpret_cast<const uint4*>(&norm_weight[kk]);
            const bf16* ws       = reinterpret_cast<const bf16*>(&w_packed);
#pragma unroll
            for (int j = 0; j < 8; ++j) { wf[j] = 1.0f + __bfloat162float(ws[j]); }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int item = tid + s * kDownThreads;
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            if constexpr (!FullN) {
                if (nn >= tokens) { continue; }
            }
            auto* slot            = &Bs_fp8[stage][nl * kW8A8Stride + (k8 << 3)];
            const uint2 r_fp8     = load_vec<uint2>(slot);
            const auto* pairs_u16 = reinterpret_cast<const std::uint16_t*>(&r_fp8);
            const float inv       = inv_rms[static_cast<std::size_t>(nn) * kStreams + stream_idx];
            std::uint16_t out_p[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(pairs_u16[p], __NV_E4M3);
                const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                const float2 scaled    = make_float2((f2.x * inv) * wf[2 * p], (f2.y * inv) * wf[2 * p + 1]);
                out_p[p]               = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
            }
            store_vec(slot, *reinterpret_cast<const uint2*>(out_p));
        }
    };

    stage_x(0, 0);
    stage_w(0, 0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        norm_x_fp8(stage, kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_x(next & 1, next);
            stage_w(next & 1, next);
            cp_commit();
        }

        unsigned af[2][4];
        unsigned bf[8][2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_rowoff;
                const int ac = ks * 32 + a_coloff_b;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_addr(&As_fp8[stage][ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int br = wn * 64 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&Bs_fp8[stage][br * kW8A8Stride + bc]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_fp8_e4m3(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
            if constexpr (HasTail) {
                if (do_tail && wm == 0) {
                    unsigned ta0, ta2;
                    const int tr = kDownBM + b_rin;
                    const int tc = ks * 32 + b_koff_b;
                    ldmatrix_x2(ta0, ta2, smem_addr(&As_fp8[stage][tr * kW8A8Stride + tc]));
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        mma_fp8_e4m3(tail_acc[ni][0], tail_acc[ni][1], tail_acc[ni][2], tail_acc[ni][3],
                                     ta0, 0u, ta2, 0u, bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
    }

    constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
    auto store_mix = [&](int row, int col, float val) {
        if (FullN || col < tokens) {
            const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
            mix[static_cast<std::size_t>(col) * 256 + row] = __float2bfloat16_rn(v * hc_down_sigmoid(v));
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = n0 + wn * 64 + ni * 8 + 2 * lid;
            store_mix(r0, c0, acc[mi][ni][0]);
            store_mix(r0, c0 + 1, acc[mi][ni][1]);
            store_mix(r0 + 8, c0, acc[mi][ni][2]);
            store_mix(r0 + 8, c0 + 1, acc[mi][ni][3]);
        }
    }

    if constexpr (HasTail) {
        if (do_tail && wm == 0 && gid < tail_rows && inject != nullptr) {
            auto store_inj = [&](int col, float val) {
                if (FullN || col < tokens) {
                    const float v = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
                    inject[static_cast<std::size_t>(col) * kStreams + gid] = 2.0F * hc_down_sigmoid(v);
                }
            };
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = n0 + wn * 64 + ni * 8 + 2 * lid;
                store_inj(c0, tail_acc[ni][0]);
                store_inj(c0 + 1, tail_acc[ni][1]);
            }
        }
    }
}

template <class NormWeight, bool Fp8Residual>
void launch_typed(const Q8LinearOperands& operands, const std::uint8_t* prepacked_fp8,
                  const NormWeight* norm_weight, const float* inv_rms, int hidden, bf16* mix,
                  float* inject, cudaStream_t stream) {
    if constexpr (Fp8Residual) {
        if (prepacked_fp8 != nullptr) {
            constexpr int kPreBN = 128;
            const dim3 grid(2, static_cast<unsigned>(div_up(operands.tokens, kPreBN)));
            const bool full_n = (operands.tokens % kPreBN) == 0;
            const bool tail   = operands.rows > 256;
            const auto* x_u8  = reinterpret_cast<const std::uint8_t*>(operands.x);
            const auto launch_pre = [&]<bool FullN, bool HasTail>() {
                hc_down_norm_gates_prepacked_fp8_kernel<NormWeight, FullN, HasTail><<<grid, kDownThreads, 0, stream>>>(
                    x_u8, prepacked_fp8, norm_weight, inv_rms, operands.rows, operands.k,
                    operands.tokens, hidden, mix, inject);
            };
            if (full_n && tail) {
                launch_pre.template operator()<true, true>();
            } else if (full_n) {
                launch_pre.template operator()<true, false>();
            } else if (tail) {
                launch_pre.template operator()<false, true>();
            } else {
                launch_pre.template operator()<false, false>();
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const dim3 grid(2, static_cast<unsigned>(div_up(operands.tokens, kDownBN)));
    const bool full_n = (operands.tokens % kDownBN) == 0;
    const bool tail   = operands.rows > 256;
    const auto launch = [&]<bool FullN, bool HasTail>() {
        if constexpr (Fp8Residual) {
            constexpr auto kernel = hc_down_norm_gates_q8_fp8_kernel<NormWeight, FullN, HasTail>;
            kernel<<<grid, kDownThreads, 0, stream>>>(operands, norm_weight, inv_rms, hidden, mix, inject);
        } else {
            constexpr auto kernel = hc_down_norm_gates_q8_kernel<NormWeight, FullN, HasTail, false>;
            static const cudaError_t configured =
                cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            CUDA_CHECK(configured);
            kernel<<<grid, kDownThreads, 0, stream>>>(operands, norm_weight, inv_rms, hidden, mix, inject);
        }
    };
    if (full_n && tail) {
        launch.template operator()<true, true>();
    } else if (full_n) {
        launch.template operator()<true, false>();
    } else if (tail) {
        launch.template operator()<false, true>();
    } else {
        launch.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool hc_down_norm_gates_supported(const Weight& down, const Tensor& norm_weight,
                                  std::int32_t hidden, std::int32_t streams,
                                  std::int32_t rank, std::int32_t columns) noexcept {
    if (streams != kStreams || rank != 256 || hidden <= 0 || (hidden % 64) != 0 || columns < 256) {
        return false;
    }
    if (down.qtype != QType::Q8_G32_FP16 || down.layout != QuantLayout::RowSplit ||
        down.qdata == nullptr || down.scales == nullptr) {
        return false;
    }
    if (down.n < 256 || down.n > 260 || down.k != streams * hidden || down.padded_shape[1] != down.k) {
        return false;
    }
    if (norm_weight.data == nullptr ||
        (norm_weight.dtype != DType::BF16 && norm_weight.dtype != DType::FP32)) {
        return false;
    }
    return ((reinterpret_cast<std::uintptr_t>(norm_weight.data) & 15U) == 0U);
}

void hc_down_norm_gates(const Tensor& residual, const Tensor& norm_weight, const Tensor& inv_rms,
                        const Weight& down, std::int32_t streams, std::int32_t rank,
                        Tensor& mix, Tensor* inject, cudaStream_t stream) {
    const int hidden = residual.ne[0] / streams;
    if (!hc_down_norm_gates_supported(down, norm_weight, hidden, streams, rank, residual.ne[1])) {
        throw std::invalid_argument("hyper_connection: hc_down_norm_gates unsupported geometry");
    }
    const Q8LinearOperands operands = q8_linear_operands(residual, down);
    auto* mix_ptr                   = static_cast<bf16*>(mix.data);
    auto* inj_ptr                   = inject != nullptr ? static_cast<float*>(inject->data) : nullptr;
    const auto* inv_ptr             = static_cast<const float*>(inv_rms.data);
    const bool fp8_res = residual.dtype == DType::U8;
    if (norm_weight.dtype == DType::FP32) {
        if (fp8_res) {
            launch_typed<float, true>(operands, down.prepacked_fp8,
                                      static_cast<const float*>(norm_weight.data), inv_ptr, hidden,
                                      mix_ptr, inj_ptr, stream);
        } else {
            launch_typed<float, false>(operands, nullptr, static_cast<const float*>(norm_weight.data),
                                       inv_ptr, hidden, mix_ptr, inj_ptr, stream);
        }
    } else {
        if (fp8_res) {
            launch_typed<bf16, true>(operands, down.prepacked_fp8,
                                     static_cast<const bf16*>(norm_weight.data), inv_ptr, hidden,
                                     mix_ptr, inj_ptr, stream);
        } else {
            launch_typed<bf16, false>(operands, nullptr, static_cast<const bf16*>(norm_weight.data),
                                      inv_ptr, hidden, mix_ptr, inj_ptr, stream);
        }
    }
}

namespace {

template <bool FullN>
__global__ __launch_bounds__(256, 3) void hc_down_hn_fp8_gates_kernel(
    const std::uint8_t* __restrict__ hn_fp8, const std::uint8_t* __restrict__ w_fp8,
    int k, int tokens, std::uint8_t* __restrict__ mix_fp8) {
    constexpr int kHnBM      = 64;
    constexpr int kHnBN      = 128;
    constexpr int kHnBK      = 64;
    constexpr int kHnThreads = 256; // 8 warps: wm=0..1 (32 rows each), wn=0..3 (32 tokens each)
    const int nkt            = k / kHnBK;

    // 8,192 + 16,384 = 24,576 B SMEM (fits 3-4 CTAs/SM -> 2x arithmetic intensity over 32x64).
    __shared__ alignas(16) std::uint8_t As_fp8[2][kHnBM * kW8A8Stride];
    __shared__ alignas(16) std::uint8_t Bs_fp8[2][kHnBN * kW8A8Stride];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2; // 0..1 (32 rows each)
    const int wn     = warp & 3;  // 0..3 (32 tokens each)
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int tile_m = static_cast<int>(blockIdx.x); // 0..3
    const int tile_n = static_cast<int>(blockIdx.y);
    const int m0     = tile_m * kHnBM;
    const int n0     = tile_n * kHnBN;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4;
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4;
    const int k16        = tid & 3;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * kHnBK;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kHnThreads; // 512 items = 128 tokens x 4 16B chunks
            const int nl   = item >> 2;
            const int nn   = n0 + nl;
            auto* dst      = &Bs_fp8[stage][nl * kW8A8Stride + (k16 << 4)];
            if constexpr (FullN) {
                cp_async<16>(dst, &hn_fp8[static_cast<std::int64_t>(nn) * k + k0 + (k16 << 4)]);
            } else {
                const bool ok = nn < tokens;
                cp_async_zfill<16>(
                    dst, &hn_fp8[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (k16 << 4)], ok ? 16 : 0);
            }
        }
    };

    auto stage_w = [&](int stage, int kt) {
        const int k0    = kt * kHnBK;
        const int row   = tid >> 2; // 64 rows x 4 16B chunks = 256 items
        const int chunk = tid & 3;
        const int grow  = m0 + row;
        cp_async<16, Cache::ca>(&As_fp8[stage][row * kW8A8Stride + (chunk << 4)],
                                &w_fp8[static_cast<std::int64_t>(grow) * k + k0 + (chunk << 4)]);
    };

    stage_x(0, 0);
    stage_w(0, 0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_x(next & 1, next);
            stage_w(next & 1, next);
            cp_commit();
        }

        unsigned af[2][4];
        unsigned bf[4][2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_rowoff;
                const int ac = ks * 32 + a_coloff_b;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_addr(&As_fp8[stage][ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn * 32 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&Bs_fp8[stage][br * kW8A8Stride + bc]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_fp8_e4m3(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
        if (next < nkt) { __syncthreads(); }
    }

    constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
    auto store_mix_fp8 = [&](int row, int col, float val) {
        if (FullN || col < tokens) {
            const float v     = __bfloat162float(__float2bfloat16_rn(val)) * kInvS;
            const float m_val = __bfloat162float(__float2bfloat16_rn(v * hc_down_sigmoid(v)));
            mix_fp8[static_cast<std::size_t>(col) * 256 + row] =
                static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(m_val, __NV_SATFINITE, __NV_E4M3));
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
            store_mix_fp8(r0, c0, acc[mi][ni][0]);
            store_mix_fp8(r0, c0 + 1, acc[mi][ni][1]);
            store_mix_fp8(r0 + 8, c0, acc[mi][ni][2]);
            store_mix_fp8(r0 + 8, c0 + 1, acc[mi][ni][3]);
        }
    }
}

} // namespace

void hc_down_hn_fp8_gates(const Tensor& hn_fp8, const Weight& down, std::int32_t streams,
                          std::int32_t rank, Tensor& mix_fp8, cudaStream_t stream) {
    if (streams != kStreams || rank != 256 || down.prepacked_fp8 == nullptr || hn_fp8.dtype != DType::U8 ||
        mix_fp8.dtype != DType::U8 || hn_fp8.ne[0] != down.k || (down.k % 64) != 0 ||
        mix_fp8.ne[0] != rank || mix_fp8.ne[1] != hn_fp8.ne[1] || hn_fp8.ne[1] <= 0) {
        throw std::invalid_argument("hyper_connection: hc_down_hn_fp8_gates invalid operands");
    }
    constexpr int kHnBM      = 64;
    constexpr int kHnBN      = 128;
    constexpr int kHnThreads = 256;
    const int tokens         = hn_fp8.ne[1];
    const dim3 grid(static_cast<unsigned>(rank / kHnBM), static_cast<unsigned>(div_up(tokens, kHnBN)));
    const auto* hn_ptr   = static_cast<const std::uint8_t*>(hn_fp8.data);
    auto* mix_ptr        = static_cast<std::uint8_t*>(mix_fp8.data);
    if ((tokens % kHnBN) == 0) {
        hc_down_hn_fp8_gates_kernel<true><<<grid, kHnThreads, 0, stream>>>(
            hn_ptr, down.prepacked_fp8, down.k, tokens, mix_ptr);
    } else {
        hc_down_hn_fp8_gates_kernel<false><<<grid, kHnThreads, 0, stream>>>(
            hn_ptr, down.prepacked_fp8, down.k, tokens, mix_ptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
