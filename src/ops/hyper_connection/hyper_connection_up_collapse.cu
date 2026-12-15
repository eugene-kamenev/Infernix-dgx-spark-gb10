#include "ops/hyper_connection/hyper_connection_up_collapse.h"

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q4/q4_instances.cuh"
#include "ops/linear/q4/q4_mma_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;

// The collapse's own expressions (hyper_connection.cu collapse_kernel), so the fused result is
// bit-identical to the composed route's.
__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// A CTA's BlockRows rows are the 4 streams of Features consecutive features: local row
// s * Features + j is W_up row s * hidden + d0 + j, d0 = blockIdx.x * Features.
template <int Features>
struct HcStreamRows {
    static constexpr int kOutputRowsPerCta = Features;
    int hidden;

    int output_rows(int) const { return hidden; }

    __device__ __forceinline__ int weight_row(int row0, int local_row, int) const {
        return (local_row / Features) * hidden + row0 + local_row % Features;
    }
};

// Never stored to: the epilogue writes x itself.
struct HcNoOutput {};

struct HcCollapseEpilogue {
    const bf16* normalized; // [S*H, T]
    bf16* x;                // [H, T]
    int hidden;

    // The tile of BF16-rounded u values, token-major with a padded pitch: [BlockTokens][BlockRows + 8].
    template <class Cfg>
    static constexpr int kSharedBytes = Cfg::kBlockTokens * (Cfg::kBlockRows + 8) * 2;

    template <class Cfg, bool Full, class Tile, class Acc>
    __device__ __forceinline__ void finish_tile(const Tile&, unsigned char* scratch, const Acc& acc, int m0, int n0,
                                                int, int n) const {
        constexpr int BM = Cfg::kBlockRows, BN = Cfg::kBlockTokens, Pitch = BM + 8;
        constexpr int Features = BM / kStreams;
        static_assert(Features % 4 == 0);
        constexpr int Quads = Features / 4;
        auto* u = reinterpret_cast<bf16*>(scratch);
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
        const int wm = warp / Cfg::kWarpGridTokens, wn = warp % Cfg::kWarpGridTokens;
        const int gid = lane >> 2, lid = lane & 3;
        __syncthreads(); // the operand tiles are no longer read
#pragma unroll
        for (int mi = 0; mi < Cfg::kMmaRows; ++mi) {
            const int r0 = wm * Cfg::kWarpRows + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < Cfg::kMmaTokens; ++ni) {
                const int c0 = wn * Cfg::kWarpTokens + ni * 8 + 2 * lid;
                // u as the composed route stores it: one BF16 rounding of the FP32 accumulator.
                u[c0 * Pitch + r0]           = __float2bfloat16_rn(acc[mi][ni][0]);
                u[(c0 + 1) * Pitch + r0]     = __float2bfloat16_rn(acc[mi][ni][1]);
                u[c0 * Pitch + r0 + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
                u[(c0 + 1) * Pitch + r0 + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
            }
        }
        __syncthreads();
        const bool full_tokens  = Full || (n0 + BN <= n);
        const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
        if constexpr (Features % 8 == 0) {
            constexpr int Octets = Features / 8;
            for (int item = tid; item < Octets * BN; item += Cfg::kThreads) {
                const int j = (item % Octets) * 8, c = item / Octets;
                const int t = n0 + c, d = m0 + j;
                if (!full_tokens && t >= n) { continue; }
                const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
                uint4 nv[kStreams];
                uint4 uv[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    nv[s] = *reinterpret_cast<const uint4*>(&normalized[base_t + static_cast<std::size_t>(s) * hidden]);
                    uv[s] = *reinterpret_cast<const uint4*>(&u[c * Pitch + s * Features + j]);
                }
                float sum[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uv[s]);
                    const auto* np = reinterpret_cast<const __nv_bfloat162*>(&nv[s]);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        sum[2 * p] += hc_sigmoid(__bfloat162float(up[p].x)) * __bfloat162float(np[p].x);
                        sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * __bfloat162float(np[p].y);
                    }
                }
                constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
                uint4 out_vec;
                auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    op[p] = __floats2bfloat162_rn(sum[2 * p] * kInvS, sum[2 * p + 1] * kInvS);
                }
                *reinterpret_cast<uint4*>(&x[static_cast<std::size_t>(t) * hidden + d]) = out_vec;
            }
        } else {
            for (int item = tid; item < Quads * BN; item += Cfg::kThreads) {
                const int j = (item % Quads) * 4, c = item / Quads;
                const int t = n0 + c, d = m0 + j;
                if (!full_tokens && t >= n) { continue; }
                const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
                uint2 nv[kStreams];
                uint2 uv[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    nv[s] = *reinterpret_cast<const uint2*>(&normalized[base_t + static_cast<std::size_t>(s) * hidden]);
                    uv[s] = *reinterpret_cast<const uint2*>(&u[c * Pitch + s * Features + j]);
                }
                float sum0 = 0.0F, sum1 = 0.0F, sum2 = 0.0F, sum3 = 0.0F;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const __nv_bfloat162 u01 = *reinterpret_cast<const __nv_bfloat162*>(&uv[s].x);
                    const __nv_bfloat162 u23 = *reinterpret_cast<const __nv_bfloat162*>(&uv[s].y);
                    const __nv_bfloat162 n01 = *reinterpret_cast<const __nv_bfloat162*>(&nv[s].x);
                    const __nv_bfloat162 n23 = *reinterpret_cast<const __nv_bfloat162*>(&nv[s].y);
                    sum0 += hc_sigmoid(__bfloat162float(u01.x)) * __bfloat162float(n01.x);
                    sum1 += hc_sigmoid(__bfloat162float(u01.y)) * __bfloat162float(n01.y);
                    sum2 += hc_sigmoid(__bfloat162float(u23.x)) * __bfloat162float(n23.x);
                    sum3 += hc_sigmoid(__bfloat162float(u23.y)) * __bfloat162float(n23.y);
                }
                const __nv_bfloat162 out01 =
                    __floats2bfloat162_rn(sum0 / static_cast<float>(kStreams), sum1 / static_cast<float>(kStreams));
                const __nv_bfloat162 out23 =
                    __floats2bfloat162_rn(sum2 / static_cast<float>(kStreams), sum3 / static_cast<float>(kStreams));
                *reinterpret_cast<uint2*>(&x[static_cast<std::size_t>(t) * hidden + d]) =
                    uint2{*reinterpret_cast<const unsigned*>(&out01), *reinterpret_cast<const unsigned*>(&out23)};
            }
        }
    }
};

template <class NormWeight, bool Fp8Residual = false>
struct HcCollapseNormEpilogue {
    const void* residual;      // BF16 or U8(FP8) [S*H, T]
    const NormWeight* weight;  // [S*H]
    const float* inv_rms;      // [S, T]
    bf16* x;                   // [H, T]
    int hidden;

    template <class Cfg>
    static constexpr int kSharedBytes = Cfg::kBlockTokens * (Cfg::kBlockRows + 8) * 2;

    template <class Cfg, bool Full, class Tile, class Acc>
    __device__ __forceinline__ void finish_tile(const Tile&, unsigned char* scratch, const Acc& acc, int m0, int n0,
                                                int, int n) const {
        constexpr int BM = Cfg::kBlockRows, BN = Cfg::kBlockTokens, Pitch = BM + 8;
        constexpr int Features = BM / kStreams;
        static_assert(Features % 8 == 0);
        constexpr int Octets = Features / 8;
        auto* u = reinterpret_cast<bf16*>(scratch);
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
        const int wm = warp / Cfg::kWarpGridTokens, wn = warp % Cfg::kWarpGridTokens;
        const int gid = lane >> 2, lid = lane & 3;
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < Cfg::kMmaRows; ++mi) {
            const int r0 = wm * Cfg::kWarpRows + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < Cfg::kMmaTokens; ++ni) {
                const int c0 = wn * Cfg::kWarpTokens + ni * 8 + 2 * lid;
                u[c0 * Pitch + r0]           = __float2bfloat16_rn(acc[mi][ni][0]);
                u[(c0 + 1) * Pitch + r0]     = __float2bfloat16_rn(acc[mi][ni][1]);
                u[c0 * Pitch + r0 + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
                u[(c0 + 1) * Pitch + r0 + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
            }
        }
        __syncthreads();
        const bool full_tokens  = Full || (n0 + BN <= n);
        const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
        for (int item = tid; item < Octets * BN; item += Cfg::kThreads) {
            const int j = (item % Octets) * 8, c = item / Octets;
            const int t = n0 + c, d = m0 + j;
            if (!full_tokens && t >= n) { continue; }
            const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
            float sum[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const std::size_t sd = static_cast<std::size_t>(s) * hidden + d;
                const uint4 uv       = *reinterpret_cast<const uint4*>(&u[c * Pitch + s * Features + j]);
                const float inv_s    = inv_rms[static_cast<std::size_t>(t) * kStreams + s];
                float wf[8];
                if constexpr (sizeof(NormWeight) == 4) {
                    const float4 w0 = *reinterpret_cast<const float4*>(&weight[sd]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&weight[sd + 4]);
                    wf[0] = 1.0F + w0.x; wf[1] = 1.0F + w0.y; wf[2] = 1.0F + w0.z; wf[3] = 1.0F + w0.w;
                    wf[4] = 1.0F + w1.x; wf[5] = 1.0F + w1.y; wf[6] = 1.0F + w1.z; wf[7] = 1.0F + w1.w;
                } else {
                    const uint4 wv   = *reinterpret_cast<const uint4*>(&weight[sd]);
                    const bf16* ws   = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
                    for (int k = 0; k < 8; ++k) { wf[k] = 1.0F + __bfloat162float(ws[k]); }
                }
                const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
                if constexpr (Fp8Residual) {
                    const uint2 rv = *reinterpret_cast<const uint2*>(
                        static_cast<const std::uint8_t*>(residual) + base_t + static_cast<std::size_t>(s) * hidden);
                    const auto* rp_u16 = reinterpret_cast<const std::uint16_t*>(&rv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(rp_u16[p], __NV_E4M3);
                        const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                        const bf16 n0          = __float2bfloat16_rn((f2.x * inv_s) * wf[2 * p]);
                        const bf16 n1          = __float2bfloat16_rn((f2.y * inv_s) * wf[2 * p + 1]);
                        sum[2 * p]     += hc_sigmoid(__bfloat162float(up[p].x)) * __bfloat162float(n0);
                        sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * __bfloat162float(n1);
                    }
                } else {
                    const uint4 rv = *reinterpret_cast<const uint4*>(
                        static_cast<const bf16*>(residual) + base_t + static_cast<std::size_t>(s) * hidden);
                    const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const bf16 n0 = __float2bfloat16_rn((__bfloat162float(rp[p].x) * inv_s) * wf[2 * p]);
                        const bf16 n1 = __float2bfloat16_rn((__bfloat162float(rp[p].y) * inv_s) * wf[2 * p + 1]);
                        sum[2 * p]     += hc_sigmoid(__bfloat162float(up[p].x)) * __bfloat162float(n0);
                        sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * __bfloat162float(n1);
                    }
                }
            }
            constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
            uint4 out_vec;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                op[p] = __floats2bfloat162_rn(sum[2 * p] * kInvS, sum[2 * p + 1] * kInvS);
            }
            *reinterpret_cast<uint4*>(&x[static_cast<std::size_t>(t) * hidden + d]) = out_vec;
        }
    }
};

template <class NormWeight, bool FullN>
__global__ void __launch_bounds__(256, 2)
    hc_up_collapse_norm_q8_fp8_kernel(Q8LinearOperands operands, const void* __restrict__ residual,
                                       const NormWeight* __restrict__ norm_weight, const float* __restrict__ inv_rms,
                                       bf16* __restrict__ x, int hidden) {
    constexpr int kUpBM       = 128;
    constexpr int kUpFeatures = kUpBM / kStreams; // 32
    constexpr int kUpBN       = 64;
    constexpr int kUpBK       = 64;
    constexpr int kUpThreads  = 256;
    constexpr int kW8A8Stride = 80;
    constexpr int kUpPitch    = kUpBM + 8; // 136

    const auto* __restrict__ m_bf16      = operands.x;
    const auto* __restrict__ codes       = operands.codes;
    const auto* __restrict__ scales      = operands.scales;
    const auto* __restrict__ residual_u8 = static_cast<const std::uint8_t*>(residual);
    const int k                          = operands.k;
    const int tokens                     = operands.tokens;
    const int kg                         = operands.padded_k / 32;
    const int nkt                        = k / kUpBK;

    union SharedMem {
        struct {
            alignas(16) std::uint8_t As_fp8[kUpBM * kW8A8Stride]; // 10,240 B
            alignas(16) std::uint8_t Bs_fp8[kUpBN * kW8A8Stride]; //  5,120 B
            alignas(16) std::uint8_t Cr[kUpBM * kUpBK];           //  8,192 B
            alignas(16) std::uint8_t Sr[kUpBM * 16];              //  2,048 B
        } mma;
        alignas(16) bf16 u[kUpBN * kUpPitch];                     // 17,408 B
    };
    __shared__ SharedMem smem;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (32 rows each)
    const int wn   = warp & 1;  // 0..1 (32 tokens each)
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int m0   = static_cast<int>(blockIdx.x) * kUpFeatures;
    const int n0   = static_cast<int>(blockIdx.y) * kUpBN;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0F;
            acc[mi][ni][1] = 0.0F;
            acc[mi][ni][2] = 0.0F;
            acc[mi][ni][3] = 0.0F;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4;
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4;
    const int k8         = tid & 7;

    auto stage_w = [&](int kt) {
        const int g0 = kt * 2;
#pragma unroll 1
        for (int item = tid; item < kUpBM * 4; item += kUpThreads) {
            const int row         = item >> 2;
            const int chunk       = item & 3;
            const int grow        = (row >> 5) * hidden + m0 + (row & 31);
            const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
            cp_async<16, Cache::ca>(&smem.mma.Cr[row * kUpBK + chunk * 16], &codes[gi * 32 + chunk * 16]);
        }
        if ((kt & 3) == 0 && tid < kUpBM) {
            const int grow        = (tid >> 5) * hidden + m0 + (tid & 31);
            const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
            cp_async<16, Cache::ca>(&smem.mma.Sr[tid * 16], &scales[gi * 2]);
        }
    };

    auto dequant_w_fp8 = [&](int kt) {
        const int scale_tile_offset = (kt & 3) * 4;
#pragma unroll 1
        for (int item = tid; item < kUpBM * (kUpBK / 8); item += kUpThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            const int col   = chunk << 3;
            const int gg    = col >> 5;
            const float sc  = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&smem.mma.Sr[row * 16 + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&smem.mma.Cr[row * kUpBK + col]);
            std::uint16_t out_p[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
                const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
                out_p[pair]         = __nv_cvt_float2_to_fp8x2(
                    make_float2(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc), __NV_SATFINITE, __NV_E4M3);
            }
            store_vec(&smem.mma.As_fp8[row * kW8A8Stride + col], *reinterpret_cast<const uint2*>(out_p));
        }
    };

    auto load_m_fp8 = [&](int kt) {
        const int k0 = kt * kUpBK + (k8 << 3);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kUpThreads; // 512 items = 64 tokens x 8 chunks
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            auto* dst      = &smem.mma.Bs_fp8[nl * kW8A8Stride + (k8 << 3)];
            if (FullN || nn < tokens) {
                const uint4 mv = *reinterpret_cast<const uint4*>(&m_bf16[static_cast<std::size_t>(nn) * k + k0]);
                const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&mv);
                std::uint16_t out_p[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    out_p[p] = __nv_cvt_float2_to_fp8x2(__bfloat1622float2(bp[p]), __NV_SATFINITE, __NV_E4M3);
                }
                store_vec(dst, *reinterpret_cast<const uint2*>(out_p));
            } else {
                store_vec(dst, uint2{0u, 0u});
            }
        }
    };

    stage_w(0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<0>();
        __syncthreads();

        dequant_w_fp8(kt);
        load_m_fp8(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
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
                            smem_addr(&smem.mma.As_fp8[ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn * 32 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&smem.mma.Bs_fp8[br * kW8A8Stride + bc]));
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
    }

    __syncthreads(); // Ensure MMA finished before aliasing smem.u
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = wn * 32 + ni * 8 + 2 * lid;
            smem.u[c0 * kUpPitch + r0]           = __float2bfloat16_rn(acc[mi][ni][0]);
            smem.u[(c0 + 1) * kUpPitch + r0]     = __float2bfloat16_rn(acc[mi][ni][1]);
            smem.u[c0 * kUpPitch + r0 + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
            smem.u[(c0 + 1) * kUpPitch + r0 + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
        }
    }
    __syncthreads();

    constexpr int Octets    = kUpFeatures / 8; // 4
    const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
    for (int item = tid; item < Octets * kUpBN; item += kUpThreads) {
        const int j = (item % Octets) * 8;
        const int c = item / Octets;
        const int t = n0 + c;
        const int d = m0 + j;
        if (!FullN && t >= tokens) { continue; }
        const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
        float sum[8]             = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::size_t sd = static_cast<std::size_t>(s) * hidden + d;
            const uint4 uv       = *reinterpret_cast<const uint4*>(&smem.u[c * kUpPitch + s * kUpFeatures + j]);
            const float inv_s    = inv_rms[static_cast<std::size_t>(t) * kStreams + s];
            float wf[8];
            if constexpr (sizeof(NormWeight) == 4) {
                const float4 w0 = *reinterpret_cast<const float4*>(&norm_weight[sd]);
                const float4 w1 = *reinterpret_cast<const float4*>(&norm_weight[sd + 4]);
                wf[0] = 1.0F + w0.x; wf[1] = 1.0F + w0.y; wf[2] = 1.0F + w0.z; wf[3] = 1.0F + w0.w;
                wf[4] = 1.0F + w1.x; wf[5] = 1.0F + w1.y; wf[6] = 1.0F + w1.z; wf[7] = 1.0F + w1.w;
            } else {
                const uint4 wv = *reinterpret_cast<const uint4*>(&norm_weight[sd]);
                const bf16* ws = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
                for (int i = 0; i < 8; ++i) { wf[i] = 1.0F + __bfloat162float(ws[i]); }
            }
            const auto* up     = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const uint2 rv     = *reinterpret_cast<const uint2*>(residual_u8 + base_t + static_cast<std::size_t>(s) * hidden);
            const auto* rp_u16 = reinterpret_cast<const std::uint16_t*>(&rv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(rp_u16[p], __NV_E4M3);
                const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                const bf16 n0_v        = __float2bfloat16_rn((f2.x * inv_s) * wf[2 * p]);
                const bf16 n1_v        = __float2bfloat16_rn((f2.y * inv_s) * wf[2 * p + 1]);
                sum[2 * p]     += hc_sigmoid(__bfloat162float(up[p].x)) * __bfloat162float(n0_v);
                sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * __bfloat162float(n1_v);
            }
        }
        constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
        uint4 out_vec;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            op[p] = __floats2bfloat162_rn(sum[2 * p] * kInvS, sum[2 * p + 1] * kInvS);
        }
        *reinterpret_cast<uint4*>(&x[static_cast<std::size_t>(t) * hidden + d]) = out_vec;
    }
}

template <class NormWeight, bool FullN>
__global__ void __launch_bounds__(256, 2)
    hc_up_collapse_norm_prepacked_fp8_kernel(const bf16* __restrict__ m_bf16,
                                             const std::uint8_t* __restrict__ w_fp8,
                                             const void* __restrict__ residual,
                                             const NormWeight* __restrict__ norm_weight,
                                             const float* __restrict__ inv_rms, bf16* __restrict__ x,
                                             int k, int tokens, int hidden) {
    constexpr int kUpBM       = 128;
    constexpr int kUpFeatures = kUpBM / kStreams; // 32
    constexpr int kUpBN       = 128;
    constexpr int kUpBK       = 64;
    constexpr int kUpThreads  = 256;
    constexpr int kW8A8Stride = 80;
    constexpr int kUpPitch    = kUpBM + 8; // 136

    const auto* __restrict__ residual_u8 = static_cast<const std::uint8_t*>(residual);
    const int nkt                        = k / kUpBK;

    union SharedMem {
        struct {
            alignas(16) std::uint8_t As_fp8[2][kUpBM * kW8A8Stride]; // 20,480 B
            alignas(16) std::uint8_t Bs_fp8[kUpBN * kW8A8Stride];    // 10,240 B
        } mma;
        alignas(16) bf16 u[kUpBN * kUpPitch];                        // 34,816 B
    };
    __shared__ SharedMem smem;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (32 rows each)
    const int wn   = warp & 1;  // 0..1 (64 tokens each)
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int m0   = static_cast<int>(blockIdx.x) * kUpFeatures;
    const int n0   = static_cast<int>(blockIdx.y) * kUpBN;
    const std::uint8_t* w_panel = w_fp8 + static_cast<std::int64_t>(blockIdx.x) * kUpBM * k;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0F;
            acc[mi][ni][1] = 0.0F;
            acc[mi][ni][2] = 0.0F;
            acc[mi][ni][3] = 0.0F;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4;
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4;
    const int k8         = tid & 7;

    auto stage_w = [&](int stage, int kt) {
        const int k0 = kt * kUpBK;
#pragma unroll 1
        for (int item = tid; item < kUpBM * 4; item += kUpThreads) {
            const int row   = item >> 2;
            const int chunk = item & 3;
            cp_async<16, Cache::ca>(&smem.mma.As_fp8[stage][row * kW8A8Stride + chunk * 16],
                                    &w_panel[static_cast<std::int64_t>(row) * k + k0 + chunk * 16]);
        }
    };

    auto load_m_fp8 = [&](int kt) {
        const int k0 = kt * kUpBK + (k8 << 3);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int item = tid + s * kUpThreads; // 1024 items = 128 tokens x 8 chunks
            const int nl   = item >> 3;
            const int nn   = n0 + nl;
            auto* dst      = &smem.mma.Bs_fp8[nl * kW8A8Stride + (k8 << 3)];
            if (FullN || nn < tokens) {
                const uint4 mv = *reinterpret_cast<const uint4*>(&m_bf16[static_cast<std::size_t>(nn) * k + k0]);
                const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&mv);
                std::uint16_t out_p[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    out_p[p] = __nv_cvt_float2_to_fp8x2(__bfloat1622float2(bp[p]), __NV_SATFINITE, __NV_E4M3);
                }
                store_vec(dst, *reinterpret_cast<const uint2*>(out_p));
            } else {
                store_vec(dst, uint2{0u, 0u});
            }
        }
    };

    stage_w(0, 0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        load_m_fp8(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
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
                            smem_addr(&smem.mma.As_fp8[stage][ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int br = wn * 64 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&smem.mma.Bs_fp8[br * kW8A8Stride + bc]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_fp8_e4m3(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = wn * 64 + ni * 8 + 2 * lid;
            smem.u[c0 * kUpPitch + r0]           = __float2bfloat16_rn(acc[mi][ni][0]);
            smem.u[(c0 + 1) * kUpPitch + r0]     = __float2bfloat16_rn(acc[mi][ni][1]);
            smem.u[c0 * kUpPitch + r0 + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
            smem.u[(c0 + 1) * kUpPitch + r0 + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
        }
    }
    __syncthreads();

    constexpr int Octets    = kUpFeatures / 8; // 4
    const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
    for (int item = tid; item < Octets * kUpBN; item += kUpThreads) {
        const int j = (item % Octets) * 8;
        const int c = item / Octets;
        const int t = n0 + c;
        const int d = m0 + j;
        if (!FullN && t >= tokens) { continue; }
        const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
        float sum[8]             = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::size_t sd = static_cast<std::size_t>(s) * hidden + d;
            const uint4 uv       = *reinterpret_cast<const uint4*>(&smem.u[c * kUpPitch + s * kUpFeatures + j]);
            const float inv_s    = inv_rms[static_cast<std::size_t>(t) * kStreams + s];
            float wf[8];
            if constexpr (sizeof(NormWeight) == 4) {
                const float4 w0 = *reinterpret_cast<const float4*>(&norm_weight[sd]);
                const float4 w1 = *reinterpret_cast<const float4*>(&norm_weight[sd + 4]);
                wf[0] = 1.0F + w0.x; wf[1] = 1.0F + w0.y; wf[2] = 1.0F + w0.z; wf[3] = 1.0F + w0.w;
                wf[4] = 1.0F + w1.x; wf[5] = 1.0F + w1.y; wf[6] = 1.0F + w1.z; wf[7] = 1.0F + w1.w;
            } else {
                const uint4 wv = *reinterpret_cast<const uint4*>(&norm_weight[sd]);
                const bf16* ws = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
                for (int i = 0; i < 8; ++i) { wf[i] = 1.0F + __bfloat162float(ws[i]); }
            }
            const auto* up     = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const uint2 rv     = *reinterpret_cast<const uint2*>(residual_u8 + base_t + static_cast<std::size_t>(s) * hidden);
            const auto* rp_u16 = reinterpret_cast<const std::uint16_t*>(&rv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(rp_u16[p], __NV_E4M3);
                const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                const bf16 n0_v        = __float2bfloat16_rn((f2.x * inv_s) * wf[2 * p]);
                const bf16 n1_v        = __float2bfloat16_rn((f2.y * inv_s) * wf[2 * p + 1]);
                sum[2 * p]     += hc_sigmoid(__bfloat162float(up[p].x)) * __bfloat162float(n0_v);
                sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * __bfloat162float(n1_v);
            }
        }
        constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
        uint4 out_vec;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            op[p] = __floats2bfloat162_rn(sum[2 * p] * kInvS, sum[2 * p + 1] * kInvS);
        }
        *reinterpret_cast<uint4*>(&x[static_cast<std::size_t>(t) * hidden + d]) = out_vec;
    }
}

template <class NormWeight>
void launch_norm_fp8(const Tensor& m, const Weight& up, const Tensor& residual, const Tensor& norm_weight,
                     const Tensor& inv_rms, Tensor& x, cudaStream_t stream) {
    const int hidden = x.ne[0];
    if (up.prepacked_fp8 != nullptr) {
        const dim3 grid(static_cast<unsigned>(hidden / 32), static_cast<unsigned>((m.ne[1] + 127) / 128));
        if ((m.ne[1] % 128) == 0) {
            hc_up_collapse_norm_prepacked_fp8_kernel<NormWeight, true><<<grid, 256, 0, stream>>>(
                static_cast<const bf16*>(m.data), up.prepacked_fp8, residual.data,
                static_cast<const NormWeight*>(norm_weight.data), static_cast<const float*>(inv_rms.data),
                static_cast<bf16*>(x.data), up.k, m.ne[1], hidden);
        } else {
            hc_up_collapse_norm_prepacked_fp8_kernel<NormWeight, false><<<grid, 256, 0, stream>>>(
                static_cast<const bf16*>(m.data), up.prepacked_fp8, residual.data,
                static_cast<const NormWeight*>(norm_weight.data), static_cast<const float*>(inv_rms.data),
                static_cast<bf16*>(x.data), up.k, m.ne[1], hidden);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const Q8LinearOperands operands = q8_linear_operands(m, up);
    const dim3 grid(static_cast<unsigned>(hidden / 32), static_cast<unsigned>((operands.tokens + 63) / 64));
    if ((operands.tokens % 64) == 0) {
        hc_up_collapse_norm_q8_fp8_kernel<NormWeight, true><<<grid, 256, 0, stream>>>(
            operands, residual.data, static_cast<const NormWeight*>(norm_weight.data),
            static_cast<const float*>(inv_rms.data), static_cast<bf16*>(x.data), hidden);
    } else {
        hc_up_collapse_norm_q8_fp8_kernel<NormWeight, false><<<grid, 256, 0, stream>>>(
            operands, residual.data, static_cast<const NormWeight*>(norm_weight.data),
            static_cast<const float*>(inv_rms.data), static_cast<bf16*>(x.data), hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class NormWeight, bool Fp8Residual = false>
void launch_norm(const Tensor& m, const Weight& up, const Tensor& residual, const Tensor& norm_weight,
                 const Tensor& inv_rms, Tensor& x, cudaStream_t stream) {
    constexpr int Features = Schedule::kBlockRows / kStreams;
    const int hidden       = x.ne[0];
    launch_q8_a16_mma<Schedule, HcStreamRows<Features>>(
        q8_linear_operands(m, up), HcNoOutput{},
        HcCollapseNormEpilogue<NormWeight, Fp8Residual>{residual.data,
                                                        static_cast<const NormWeight*>(norm_weight.data),
                                                        static_cast<const float*>(inv_rms.data),
                                                        static_cast<bf16*>(x.data), hidden},
        stream, HcStreamRows<Features>{hidden});
}

template <class Schedule>
void launch(const Tensor& m, const Weight& up, const Tensor& normalized, Tensor& x, cudaStream_t stream) {
    constexpr int Features = Schedule::kBlockRows / kStreams;
    const int hidden       = x.ne[0];
    launch_q8_a16_mma<Schedule, HcStreamRows<Features>>(
        q8_linear_operands(m, up), HcNoOutput{},
        HcCollapseEpilogue{static_cast<const bf16*>(normalized.data), static_cast<bf16*>(x.data), hidden}, stream,
        HcStreamRows<Features>{hidden});
}

template <class Schedule>
void launch_q4(const Tensor& m, const Weight& up, const Tensor& normalized, Tensor& x, cudaStream_t stream) {
    constexpr int Features = Schedule::kBlockRows / kStreams;
    const int hidden       = x.ne[0];
    launch_q4_a16_mma<Schedule>(
        q4_linear_operands(m, up), HcNoOutput{},
        HcCollapseEpilogue{static_cast<const bf16*>(normalized.data), static_cast<bf16*>(x.data), hidden}, stream,
        HcStreamRows<Features>{hidden});
}

} // namespace

bool hc_up_collapse_supported(const Weight& up, std::int32_t hidden, std::int32_t streams,
                              std::int32_t columns) noexcept {
    // From 5 columns, fuse up + collapse so u stays in shared memory instead of round-tripping
    // [streams * hidden, T] through global memory. The composed mix keeps 1..4 (its own fused route);
    // 5..16 take the 16-token tile, whose measured win over the separate linear and collapse is what
    // moved the boundary from 17 (where the 48-token tile lost 2..4 % at 5 and 9..16 in the
    // 2026-10-30 GB10 retune) down to the fused mix's edge (infernix_hyper_connection_bench, GB10).
    if (streams != kStreams || hidden <= 0 || hidden % 16 != 0 || columns <= 4 || up.qdata == nullptr ||
        up.n != streams * hidden || up.layout != QuantLayout::RowSplit || up.scales == nullptr ||
        up.padded_shape[1] % 128 != 0 || up.padded_shape[1] < up.k) {
        return false;
    }
    if (up.qtype == QType::Q8_G32_FP16) return up.k % 8 == 0;
    if (up.qtype == QType::Q4_G64_FP16) return up.k % 64 == 0;
    return false;
}

void hc_up_collapse(const Tensor& m, const Weight& up, const Tensor& normalized, std::int32_t streams, Tensor& x,
                    cudaStream_t stream) {
    const std::int32_t T = m.ne[1];
    if (!hc_up_collapse_supported(up, x.ne[0], streams, T) || m.ne[0] != up.k || normalized.ne[1] != T ||
        normalized.ne[0] != up.n || x.ne[1] != T) {
        throw std::invalid_argument("hyper_connection: fused up + collapse shapes disagree");
    }
    const int hidden = x.ne[0];
    if (up.qtype == QType::Q4_G64_FP16) {
        using MmaR32T16K64Wr16Wt8S3A3B2 =
            Q4A16MmaSchedule<32, 16, 64, 16, 8, 3, 2, Q4MmaFragmentPipeline::Serial,
                             Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 3>;
        if (T <= 16) return launch_q4<MmaR32T16K64Wr16Wt8S3A3B2>(m, up, normalized, x, stream);
        if (T <= 32) return launch_q4<q4_instances::MmaR32T32K64Wr16Wt16S3A3B2>(m, up, normalized, x, stream);
        if (T <= 64) return launch_q4<q4_instances::MmaR32T64K64Wr16Wt32S2A2B2>(m, up, normalized, x, stream);
        if (hidden % 32 == 0) {
            using MmaR128T64 = Q4A16MmaSchedule<128, 64, 64, 32, 32, 2, 2, Q4MmaFragmentPipeline::Serial,
                                                Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 2>;
            return launch_q4<MmaR128T64>(m, up, normalized, x, stream);
        }
        return launch_q4<q4_instances::MmaR64T64K64Wr32Wt16S2A2B2>(m, up, normalized, x, stream);
    }
    // The linear family's measured argmin for this shape at 9..32 columns rides the same tile: the
    // 32-row K64 one, whose unpredicated K and 4 CTAs/SM the fused route needs to keep its bandwidth.
    // The 64-row K128 tile of the 17..48 band runs ~180 GB/s here and loses even to the composed
    // pair it replaces (infernix_hyper_connection_bench, GB10, 2026-11-05).
    if (T <= 16) return launch<q8_instances::MmaR32T16>(m, up, normalized, x, stream);
    if (T <= 24) return launch<q8_instances::MmaR32T24>(m, up, normalized, x, stream);
    if (T <= 32) return launch<q8_instances::MmaR32T16>(m, up, normalized, x, stream);
    if (T <= 48) return launch<q8_instances::MmaR32T24>(m, up, normalized, x, stream);
    if (T <= 64) {
        if (hidden % 32 == 0) {
            return launch<q8_instances::MmaR64x32T64K64A2>(m, up, normalized, x, stream);
        }
        return launch<q8_instances::MmaR32T64>(m, up, normalized, x, stream);
    }
    if (T <= 128) {
        if (hidden % 32 == 0) {
            return launch<q8_instances::MmaR128x32T64K64A2>(m, up, normalized, x, stream);
        }
        return launch<q8_instances::MmaR32T64>(m, up, normalized, x, stream);
    }
    if (T <= 512) {
        if (hidden % 32 == 0) {
            return launch<q8_instances::MmaR64x32T128K64A2>(m, up, normalized, x, stream);
        }
        return launch<q8_instances::MmaR64T128>(m, up, normalized, x, stream);
    }
    if (hidden % 32 == 0) {
        return launch<q8_instances::MmaR128x64T128K64A1>(m, up, normalized, x, stream);
    }
    return launch<q8_instances::MmaR64T128>(m, up, normalized, x, stream);
}

bool hc_up_collapse_norm_supported(const Weight& up, const Tensor& norm_weight,
                                   std::int32_t hidden, std::int32_t streams,
                                   std::int32_t columns) noexcept {
    if (up.qtype != QType::Q8_G32_FP16 || hidden % 32 != 0 || columns < 256) {
        return false;
    }
    if (norm_weight.data == nullptr ||
        (norm_weight.dtype != DType::BF16 && norm_weight.dtype != DType::FP32) ||
        (reinterpret_cast<std::uintptr_t>(norm_weight.data) & 15U) != 0U) {
        return false;
    }
    return hc_up_collapse_supported(up, hidden, streams, columns);
}

void hc_up_collapse_norm(const Tensor& m, const Weight& up, const Tensor& residual,
                         const Tensor& norm_weight, const Tensor& inv_rms, std::int32_t streams,
                         Tensor& x, cudaStream_t stream) {
    const std::int32_t T = m.ne[1];
    if (!hc_up_collapse_norm_supported(up, norm_weight, x.ne[0], streams, T) || m.ne[0] != up.k ||
        residual.ne[1] != T || residual.ne[0] != up.n || x.ne[1] != T || inv_rms.ne[0] != streams ||
        inv_rms.ne[1] != T) {
        throw std::invalid_argument("hyper_connection: fused up + collapse_norm shapes disagree");
    }
    const bool fp8_res = residual.dtype == DType::U8;
    if (fp8_res && T >= 256 && (up.k % 64) == 0 && (up.padded_shape[1] % 64) == 0) {
        if (norm_weight.dtype == DType::FP32) {
            return launch_norm_fp8<float>(m, up, residual, norm_weight, inv_rms, x, stream);
        }
        return launch_norm_fp8<bf16>(m, up, residual, norm_weight, inv_rms, x, stream);
    }
    if (norm_weight.dtype == DType::FP32) {
        if (fp8_res) {
            if (T <= 512) {
                return launch_norm<q8_instances::MmaR64x32T128K64A2, float, true>(m, up, residual, norm_weight,
                                                                                   inv_rms, x, stream);
            }
            return launch_norm<q8_instances::MmaR128x64T128K64A1, float, true>(m, up, residual, norm_weight,
                                                                                inv_rms, x, stream);
        }
        if (T <= 512) {
            return launch_norm<q8_instances::MmaR64x32T128K64A2, float, false>(m, up, residual, norm_weight,
                                                                                inv_rms, x, stream);
        }
        return launch_norm<q8_instances::MmaR128x64T128K64A1, float, false>(m, up, residual, norm_weight,
                                                                             inv_rms, x, stream);
    }
    if (fp8_res) {
        if (T <= 512) {
            return launch_norm<q8_instances::MmaR64x32T128K64A2, bf16, true>(m, up, residual, norm_weight,
                                                                              inv_rms, x, stream);
        }
        return launch_norm<q8_instances::MmaR128x64T128K64A1, bf16, true>(m, up, residual, norm_weight,
                                                                           inv_rms, x, stream);
    }
    if (T <= 512) {
        return launch_norm<q8_instances::MmaR64x32T128K64A2, bf16, false>(m, up, residual, norm_weight,
                                                                           inv_rms, x, stream);
    }
    return launch_norm<q8_instances::MmaR128x64T128K64A1, bf16, false>(m, up, residual, norm_weight,
                                                                        inv_rms, x, stream);
}

namespace {

template <bool FullN>
__global__ void __launch_bounds__(256, 2)
    hc_up_collapse_hn_fp8_kernel(const std::uint8_t* __restrict__ m_fp8,
                                 const std::uint8_t* __restrict__ w_fp8,
                                 const std::uint8_t* __restrict__ hn_fp8, bf16* __restrict__ x,
                                 int k, int tokens, int hidden) {
    constexpr int kUpBM       = 128;
    constexpr int kUpFeatures = kUpBM / kStreams; // 32
    constexpr int kUpBN       = 128;
    constexpr int kUpBK       = 64;
    constexpr int kUpThreads  = 256;
    constexpr int kW8A8Stride = 80;
    constexpr int kUpPitch    = kUpBM + 8; // 136

    const int nkt = k / kUpBK;

    union SharedMem {
        struct {
            alignas(16) std::uint8_t As_fp8[2][kUpBM * kW8A8Stride]; // 20,480 B
            alignas(16) std::uint8_t Bs_fp8[2][kUpBN * kW8A8Stride]; // 20,480 B
        } mma;
        alignas(16) bf16 u[kUpBN * kUpPitch];                        // 34,816 B
    };
    __shared__ SharedMem smem;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (32 rows each)
    const int wn   = warp & 1;  // 0..1 (64 tokens each)
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int m0   = static_cast<int>(blockIdx.x) * kUpFeatures;
    const int n0   = static_cast<int>(blockIdx.y) * kUpBN;
    const std::uint8_t* w_panel = w_fp8 + static_cast<std::int64_t>(blockIdx.x) * kUpBM * k;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0F;
            acc[mi][ni][1] = 0.0F;
            acc[mi][ni][2] = 0.0F;
            acc[mi][ni][3] = 0.0F;
        }
    }

    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff_b = (a_mat >> 1) << 4;
    const int b_rin      = lane & 7;
    const int b_koff_b   = ((lane >> 3) & 1) << 4;

    auto stage_w = [&](int stage, int kt) {
        const int k0 = kt * kUpBK;
#pragma unroll 1
        for (int item = tid; item < kUpBM * 4; item += kUpThreads) {
            const int row   = item >> 2;
            const int chunk = item & 3;
            cp_async<16, Cache::ca>(&smem.mma.As_fp8[stage][row * kW8A8Stride + chunk * 16],
                                    &w_panel[static_cast<std::int64_t>(row) * k + k0 + chunk * 16]);
        }
    };

    auto stage_m_fp8 = [&](int stage, int kt) {
        const int k0 = kt * kUpBK;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item  = tid + s * kUpThreads; // 512 items = 128 tokens x 4 16B chunks
            const int nl    = item >> 2;
            const int chunk = item & 3;
            const int nn    = n0 + nl;
            auto* dst       = &smem.mma.Bs_fp8[stage][nl * kW8A8Stride + (chunk << 4)];
            if constexpr (FullN) {
                cp_async<16>(dst, &m_fp8[static_cast<std::int64_t>(nn) * k + k0 + (chunk << 4)]);
            } else {
                const bool ok = nn < tokens;
                cp_async_zfill<16>(
                    dst, &m_fp8[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + (chunk << 4)], ok ? 16 : 0);
            }
        }
    };

    stage_w(0, 0);
    stage_m_fp8(0, 0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_w(next & 1, next);
            stage_m_fp8(next & 1, next);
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
                            smem_addr(&smem.mma.As_fp8[stage][ar * kW8A8Stride + ac]));
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int br = wn * 64 + ni * 8 + b_rin;
                const int bc = ks * 32 + b_koff_b;
                ldmatrix_x2(bf[ni][0], bf[ni][1], smem_addr(&smem.mma.Bs_fp8[stage][br * kW8A8Stride + bc]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_fp8_e4m3(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
        if (next < nkt) { __syncthreads(); }
    }

    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = wn * 64 + ni * 8 + 2 * lid;
            smem.u[c0 * kUpPitch + r0]           = __float2bfloat16_rn(acc[mi][ni][0]);
            smem.u[(c0 + 1) * kUpPitch + r0]     = __float2bfloat16_rn(acc[mi][ni][1]);
            smem.u[c0 * kUpPitch + r0 + 8]       = __float2bfloat16_rn(acc[mi][ni][2]);
            smem.u[(c0 + 1) * kUpPitch + r0 + 8] = __float2bfloat16_rn(acc[mi][ni][3]);
        }
    }
    __syncthreads();

    constexpr int Octets    = kUpFeatures / 8; // 4
    const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
    for (int item = tid; item < Octets * kUpBN; item += kUpThreads) {
        const int j = (item % Octets) * 8;
        const int c = item / Octets;
        const int t = n0 + c;
        const int d = m0 + j;
        if (!FullN && t >= tokens) { continue; }
        const std::size_t base_t = static_cast<std::size_t>(t) * width + d;
        float sum[8]             = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const uint4 uv     = *reinterpret_cast<const uint4*>(&smem.u[c * kUpPitch + s * kUpFeatures + j]);
            const auto* up     = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const uint2 rv     = *reinterpret_cast<const uint2*>(hn_fp8 + base_t + static_cast<std::size_t>(s) * hidden);
            const auto* rp_u16 = reinterpret_cast<const std::uint16_t*>(&rv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(rp_u16[p], __NV_E4M3);
                const float2 f2        = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
                sum[2 * p]     += hc_sigmoid(__bfloat162float(up[p].x)) * f2.x;
                sum[2 * p + 1] += hc_sigmoid(__bfloat162float(up[p].y)) * f2.y;
            }
        }
        constexpr float kInvS = 1.0F / static_cast<float>(kStreams);
        uint4 out_vec;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            op[p] = __floats2bfloat162_rn(sum[2 * p] * kInvS, sum[2 * p + 1] * kInvS);
        }
        *reinterpret_cast<uint4*>(&x[static_cast<std::size_t>(t) * hidden + d]) = out_vec;
    }
}

} // namespace

void hc_up_collapse_hn_fp8(const Tensor& m_fp8, const Weight& up, const Tensor& hn_fp8,
                           std::int32_t streams, Tensor& x, cudaStream_t stream) {
    const std::int32_t T = m_fp8.ne[1], hidden = x.ne[0];
    if (streams != kStreams || up.prepacked_fp8 == nullptr || m_fp8.dtype != DType::U8 ||
        hn_fp8.dtype != DType::U8 || x.dtype != DType::BF16 || m_fp8.ne[0] != up.k ||
        hn_fp8.ne[0] != streams * hidden || hn_fp8.ne[1] != T || x.ne[1] != T ||
        (hidden % 32) != 0 || (up.k % 64) != 0 || T <= 0) {
        throw std::invalid_argument("hyper_connection: hc_up_collapse_hn_fp8 invalid operands");
    }
    const dim3 grid(static_cast<unsigned>(hidden / 32), static_cast<unsigned>((T + 127) / 128));
    const auto* m_ptr  = static_cast<const std::uint8_t*>(m_fp8.data);
    const auto* hn_ptr = static_cast<const std::uint8_t*>(hn_fp8.data);
    auto* x_ptr        = static_cast<bf16*>(x.data);
    if ((T % 128) == 0) {
        hc_up_collapse_hn_fp8_kernel<true><<<grid, 256, 0, stream>>>(
            m_ptr, up.prepacked_fp8, hn_ptr, x_ptr, up.k, T, hidden);
    } else {
        hc_up_collapse_hn_fp8_kernel<false><<<grid, 256, 0, stream>>>(
            m_ptr, up.prepacked_fp8, hn_ptr, x_ptr, up.k, T, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
