#pragma once

// The exact-profile kernels: every operand that is not BF16 already enters the tensor cores as a BF16
// pair. attention_split / attention_merge follow the split-KV scheme of a4501150/ninferpro @ 0245fa9d,
// src/ops/mla_attention/mla_attention.cu (Apache-2.0), with another row (separate 576-wide key and
// 512-wide value parts), another warp layout, and the sink.

#include "ops/latent_attention/common.cuh"

namespace infernix::ops::latent {

// ---------------------------------------------------------------- per-head products

enum class HeadProduct { Absorb, Output };

// One 64-row block of one head's product for up to N columns, 4 warps.
//   Absorb: qa[m] = sum_k W_k[k, m] scale[k] q[k], m < 512, k < 192 (block 8: the rotated 64 values)
//   Output: o[m]  = scale[m] sum_k W_v[m, k] l[k], m < 256, k < 512, then the gate and the rounding
template <HeadProduct Kind, bool Fp8, int N>
__global__ void __launch_bounds__(128, 4)
    head_product_kernel(const void* in, const void* __restrict__ values, const bf16* __restrict__ scales,
                        const bf16* gate, int heads, int columns, int column_begin, Address at,
                        __grid_constant__ const LatentRope rope, bool rotate_query, void* out) {
    static_assert(N == 8 || N == 64);
    constexpr bool kAbsorb = Kind == HeadProduct::Absorb;
    constexpr int kK       = kAbsorb ? kPlain : kValue;
    constexpr int kRows    = kAbsorb ? kPlain : kHead; // stored rows per head
    constexpr bool kPair   = !kAbsorb || Fp8;          // the input carries a remainder
    constexpr int MT = N == 8 ? 1 : 2, NT = N == 8 ? 1 : 4;
    pdl::enter();
    const int first = static_cast<int>(blockIdx.x) * N, h = static_cast<int>(blockIdx.y);
    const int block = static_cast<int>(blockIdx.z), tid = static_cast<int>(threadIdx.x);
    const int live = min(N, columns - first);

    if constexpr (kAbsorb) {
        if (block == kValue / 64) {
            for (int i = tid; i < live * (kRotary / 2); i += 128) {
                const int c = first + i / (kRotary / 2), pair = i % (kRotary / 2);
                const bf16* q = static_cast<const bf16*>(in) +
                                (static_cast<std::int64_t>(column_begin + c) * heads + h) * kHead + kPlain + 2 * pair;
                float even = __bfloat162float(q[0]), odd = __bfloat162float(q[1]);
                if (rotate_query) {
                    rotate(at.rope_position(column_begin + c, pair), rope.inv_freq[pair], even, odd);
                }
                *reinterpret_cast<float2*>(static_cast<float*>(out) +
                                           (static_cast<std::int64_t>(c) * heads + h) * kRow + kValue + 2 * pair) =
                    make_float2(even, odd);
            }
            return;
        }
    }

    __shared__ __align__(16) bf16 w_s[64 * 64];
    __shared__ __align__(16) bf16 hi_s[N * 64];
    __shared__ __align__(16) bf16 lo_s[kPair ? N * 64 : 1];
    __shared__ __align__(16) float out_s[N][72];
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = N == 8 ? warp : warp >> 1, wn = N == 8 ? 0 : warp & 1;
    const std::int64_t head_row = static_cast<std::int64_t>(h) * kRows;

    float acc[MT][NT][4] = {};
    for (int k0 = 0; k0 < kK; k0 += 64) {
        // Weights: stored rows are k (Absorb) or m (Output); either way a 64 x 64 tile, stored row major.
        const std::int64_t row0 = head_row + (kAbsorb ? k0 : 64 * block);
        const int col0          = kAbsorb ? 64 * block : k0;
        if constexpr (Fp8) {
            const auto* w = static_cast<const unsigned char*>(values) + row0 * kValue + col0;
#pragma unroll
            for (int i = tid; i < 64 * 4; i += 128) {
                const int r = i >> 2, q = i & 3;
                const uint4 raw = ld_nc_na<uint4>(w + static_cast<std::int64_t>(r) * kValue + 16 * q);
                *reinterpret_cast<uint4*>(w_s + swizzled<64>(r, 2 * q)) =
                    make_uint4(e4m3_pair_to_bf16(raw.x), e4m3_pair_to_bf16(raw.x >> 16), e4m3_pair_to_bf16(raw.y),
                               e4m3_pair_to_bf16(raw.y >> 16));
                *reinterpret_cast<uint4*>(w_s + swizzled<64>(r, 2 * q + 1)) =
                    make_uint4(e4m3_pair_to_bf16(raw.z), e4m3_pair_to_bf16(raw.z >> 16), e4m3_pair_to_bf16(raw.w),
                               e4m3_pair_to_bf16(raw.w >> 16));
            }
        } else {
            const auto* w = static_cast<const bf16*>(values) + row0 * kValue + col0;
#pragma unroll
            for (int i = tid; i < 64 * 8; i += 128) {
                const int r = i >> 3, q = i & 7;
                *reinterpret_cast<uint4*>(w_s + swizzled<64>(r, q)) =
                    ld_nc_na<uint4>(w + static_cast<std::int64_t>(r) * kValue + 8 * q);
            }
        }
        for (int i = tid; i < N * 8; i += 128) {
            const int n = i >> 3, q = i & 7;
            uint4 hi = make_uint4(0, 0, 0, 0), lo = make_uint4(0, 0, 0, 0);
            if (n < live) {
                if constexpr (kAbsorb) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        static_cast<const bf16*>(in) +
                        (static_cast<std::int64_t>(column_begin + first + n) * heads + h) * kHead + k0 + 8 * q);
                    if constexpr (Fp8) {
                        const uint4 sc = *reinterpret_cast<const uint4*>(scales + head_row + k0 + 8 * q);
                        const auto* v  = reinterpret_cast<const bf16*>(&raw);
                        const auto* s  = reinterpret_cast<const bf16*>(&sc);
                        unsigned* hp   = &hi.x;
                        unsigned* lp   = &lo.x;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            split_bf16(__bfloat162float(v[2 * e]) * __bfloat162float(s[2 * e]),
                                       __bfloat162float(v[2 * e + 1]) * __bfloat162float(s[2 * e + 1]), hp[e], lp[e]);
                        }
                    } else {
                        hi = raw;
                    }
                } else {
                    const float* v = static_cast<const float*>(in) +
                                     (static_cast<std::int64_t>(first + n) * heads + h) * kValue + k0 + 8 * q;
                    const float4 a = *reinterpret_cast<const float4*>(v);
                    const float4 b = *reinterpret_cast<const float4*>(v + 4);
                    split_bf16(a.x, a.y, hi.x, lo.x);
                    split_bf16(a.z, a.w, hi.y, lo.y);
                    split_bf16(b.x, b.y, hi.z, lo.z);
                    split_bf16(b.z, b.w, hi.w, lo.w);
                }
            }
            *reinterpret_cast<uint4*>(hi_s + swizzled<64>(n, q)) = hi;
            if constexpr (kPair) { *reinterpret_cast<uint4*>(lo_s + swizzled<64>(n, q)) = lo; }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m = 16 * (MT * wm + mt);
                if constexpr (kAbsorb) {
                    ldmatrix_x4_t(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                  smem_addr(w_s + swizzled<64>(16 * ks + 8 * (lane >> 4) + (lane & 7),
                                                               (m >> 3) + ((lane >> 3) & 1))));
                } else {
                    ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                smem_addr(w_s + swizzled<64>(m + (lane & 15), 2 * ks + (lane >> 4))));
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int row = 8 * (NT * wn + nt) + (lane & 7), chunk = 2 * ks + ((lane >> 3) & 1);
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(hi_s + swizzled<64>(row, chunk)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float* c = acc[mt][nt];
                    mma_bf16(c[0], c[1], c[2], c[3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                }
                if constexpr (kPair) {
                    ldmatrix_x2(b0, b1, smem_addr(lo_s + swizzled<64>(row, chunk)));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float* c = acc[mt][nt];
                        mma_bf16(c[0], c[1], c[2], c[3], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m = 16 * (MT * wm + mt) + (lane >> 2), n = 8 * (NT * wn + nt) + 2 * (lane & 3);
            out_s[n][m]         = acc[mt][nt][0];
            out_s[n + 1][m]     = acc[mt][nt][1];
            out_s[n][m + 8]     = acc[mt][nt][2];
            out_s[n + 1][m + 8] = acc[mt][nt][3];
        }
    }
    __syncthreads();
    for (int i = tid; i < live * 16; i += 128) {
        const int n = i >> 4, m = 4 * (i & 15);
        float4 v = *reinterpret_cast<const float4*>(&out_s[n][m]);
        if constexpr (kAbsorb) {
            *reinterpret_cast<float4*>(static_cast<float*>(out) +
                                       (static_cast<std::int64_t>(first + n) * heads + h) * kRow + 64 * block + m) = v;
        } else {
            float* e = &v.x;
            const std::int64_t o =
                (static_cast<std::int64_t>(column_begin + first + n) * heads + h) * kHead + 64 * block + m;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (Fp8) { e[j] *= __bfloat162float(scales[head_row + 64 * block + m + j]); }
                if (gate != nullptr) { e[j] /= 1.0F + expf(-__bfloat162float(gate[o + j])); }
            }
            *reinterpret_cast<uint2*>(static_cast<bf16*>(out) + o) =
                make_uint2(pack_bf16(e[0], e[1]), pack_bf16(e[2], e[3]));
        }
    }
}

// ---------------------------------------------------------------- attention

inline constexpr int kTile       = 32; // tokens per key tile
inline constexpr int kGroupHeads = 16; // query heads per CTA
inline constexpr int kPartial    = kValue + 2; // latent sum, running maximum, running mass

// Tokens per split and the number of nonempty splits of a column, for the split and merge kernels.
__device__ __forceinline__ int tokens_per_split(int total, int splits) {
    const int tiles = (total + kTile - 1) / kTile;
    return (tiles + splits - 1) / splits * kTile;
}

struct SplitShared {
    bf16 q_hi[kGroupHeads * kRow];
    bf16 q_lo[kGroupHeads * kRow];
    bf16 key[kTile * kRow];
    float score[2][kGroupHeads][kTile + 1];
    float prob[kGroupHeads][kTile + 1];
    float m[kGroupHeads], l[kGroupHeads], alpha[kGroupHeads];
    const bf16* source[kTile];
};

// One CTA per (split, 16 heads, column): partial = unnormalized latent sums, maximum and mass.
__global__ void __launch_bounds__(256, 2)
    attention_split_kernel(const float* qa, int heads, Address at, Attended attended, int splits, int column_begin,
                           float* __restrict__ partial) {
    pdl::enter();
    const int split = static_cast<int>(blockIdx.x), group = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z), column = column_begin + t;
    const int sequence = column / at.width, position = at.positions[column];
    const int first_position = at.positions[sequence * at.width];
    const int total          = attended.total(column, position);
    const int per_split      = tokens_per_split(total, splits);
    const int begin = split * per_split, end = min(total, begin + per_split);
    if (begin >= total) { return; }

    extern __shared__ __align__(16) unsigned char smem[];
    auto& s       = *reinterpret_cast<SplitShared*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    constexpr int kChunks = kRow / 8;

    const float* q = qa + (static_cast<std::int64_t>(t) * heads + group * kGroupHeads) * kRow;
    for (int i = tid; i < kGroupHeads * kChunks; i += 256) {
        const int h = i / kChunks, c = i % kChunks;
        const float* v = q + static_cast<std::int64_t>(h) * kRow + 8 * c;
        const float4 a = *reinterpret_cast<const float4*>(v), b = *reinterpret_cast<const float4*>(v + 4);
        uint4 hi, lo;
        split_bf16(a.x, a.y, hi.x, lo.x);
        split_bf16(a.z, a.w, hi.y, lo.y);
        split_bf16(b.x, b.y, hi.z, lo.z);
        split_bf16(b.z, b.w, hi.w, lo.w);
        *reinterpret_cast<uint4*>(s.q_hi + swizzled<kRow>(h, c)) = hi;
        *reinterpret_cast<uint4*>(s.q_lo + swizzled<kRow>(h, c)) = lo;
    }
    if (tid < kGroupHeads) {
        s.m[tid] = -INFINITY;
        s.l[tid] = 0.0F;
    }

    // Scores: warp = 8 tokens x one half (288) of the row. Values: warp = 64 of the 512 latent dimensions.
    const int tokens8 = 8 * (warp & 3), half = warp >> 2;
    float acc[8][4] = {};

    for (int first = begin; first < end; first += kTile) {
        const int live = min(kTile, end - first);
        if (tid < kTile) {
            s.source[tid] = tid < live ? at.row(sequence, first_position,
                                                attended.token(column, position, total, first + tid))
                                       : nullptr;
        }
        __syncthreads();
        for (int i = tid; i < kTile * kChunks; i += 256) {
            const int j = i / kChunks, c = i % kChunks;
            const bf16* src = s.source[j];
            *reinterpret_cast<uint4*>(s.key + swizzled<kRow>(j, c)) =
                src != nullptr ? *reinterpret_cast<const uint4*>(src + 8 * c) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        {
            float z[4] = {};
#pragma unroll
            for (int ks = 0; ks < kRow / 32; ++ks) {
                const int chunk = 2 * (half * (kRow / 32) + ks);
                unsigned a[4], b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(s.key + swizzled<kRow>(tokens8 + (lane & 7), chunk + ((lane >> 3) & 1))));
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(s.q_hi + swizzled<kRow>(lane & 15, chunk + (lane >> 4))));
                mma_bf16(z[0], z[1], z[2], z[3], a[0], a[1], a[2], a[3], b0, b1);
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(s.q_lo + swizzled<kRow>(lane & 15, chunk + (lane >> 4))));
                mma_bf16(z[0], z[1], z[2], z[3], a[0], a[1], a[2], a[3], b0, b1);
            }
            const int h = lane >> 2, j = tokens8 + 2 * (lane & 3);
            s.score[half][h][j]         = z[0];
            s.score[half][h][j + 1]     = z[1];
            s.score[half][h + 8][j]     = z[2];
            s.score[half][h + 8][j + 1] = z[3];
        }
        __syncthreads();
        {
            // 16 threads per head, two tokens each.
            const int h = tid >> 4, j = 2 * (tid & 15);
            float z[2], top = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                z[e] = j + e < live ? (s.score[0][h][j + e] + s.score[1][h][j + e]) * kScale : -INFINITY;
                top  = fmaxf(top, z[e]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFU, top, o)); }
            const float before = s.m[h], now = fmaxf(before, top);
            float sum = 0.0F;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float p    = z[e] == -INFINITY ? 0.0F : expf(z[e] - now);
                s.prob[h][j + e] = p;
                sum += p;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
            __syncthreads();
            if (j == 0) {
                const float alpha = before == -INFINITY ? 0.0F : expf(before - now);
                s.alpha[h]        = alpha;
                s.l[h]            = s.l[h] * alpha + sum;
                s.m[h]            = now;
            }
        }
        __syncthreads();
        {
            const int h        = lane >> 2, k = 2 * (lane & 3);
            const float alpha0 = s.alpha[h], alpha1 = s.alpha[h + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= alpha0;
                acc[nt][1] *= alpha0;
                acc[nt][2] *= alpha1;
                acc[nt][3] *= alpha1;
            }
#pragma unroll
            for (int ks = 0; ks < kTile / 16; ++ks) {
                const int j = 16 * ks + k;
                unsigned hi[4], lo[4];
                split_bf16(s.prob[h][j], s.prob[h][j + 1], hi[0], lo[0]);
                split_bf16(s.prob[h + 8][j], s.prob[h + 8][j + 1], hi[1], lo[1]);
                split_bf16(s.prob[h][j + 8], s.prob[h][j + 9], hi[2], lo[2]);
                split_bf16(s.prob[h + 8][j + 8], s.prob[h + 8][j + 9], hi[3], lo[3]);
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    unsigned b[4];
                    ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                                  smem_addr(s.key + swizzled<kRow>(16 * ks + (lane & 15), 8 * warp + 2 * np + (lane >> 4))));
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float* c = acc[2 * np + e];
                        mma_bf16(c[0], c[1], c[2], c[3], hi[0], hi[1], hi[2], hi[3], b[2 * e], b[2 * e + 1]);
                        mma_bf16(c[0], c[1], c[2], c[3], lo[0], lo[1], lo[2], lo[3], b[2 * e], b[2 * e + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float* const base = partial + (static_cast<std::int64_t>(t) * splits + split) * heads * kPartial +
                        static_cast<std::int64_t>(group * kGroupHeads) * kPartial;
    const int h = lane >> 2;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = 64 * warp + 8 * nt + 2 * (lane & 3);
        *reinterpret_cast<float2*>(base + static_cast<std::int64_t>(h) * kPartial + d) = make_float2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<float2*>(base + static_cast<std::int64_t>(h + 8) * kPartial + d) =
            make_float2(acc[nt][2], acc[nt][3]);
    }
    if (tid < kGroupHeads) {
        *reinterpret_cast<float2*>(base + static_cast<std::int64_t>(tid) * kPartial + kValue) =
            make_float2(s.m[tid], s.l[tid]);
    }
}

// The splits of a column joined with the sink (one more entry of value zero) and normalized:
// latent FP32 [512, heads, columns]. Grid (heads, columns), 256 threads.
__global__ void __launch_bounds__(256)
    attention_merge_kernel(const float* partial, const float* __restrict__ sink, int heads, Address at, Attended attended,
                           int splits, int column_begin, float* __restrict__ latent) {
    pdl::enter();
    const int h = static_cast<int>(blockIdx.x), t = static_cast<int>(blockIdx.y), d = 2 * static_cast<int>(threadIdx.x);
    const int column = column_begin + t, total = attended.total(column, at.positions[column]);
    const int live = (total + tokens_per_split(total, splits) - 1) / tokens_per_split(total, splits);
    const float* base = partial + (static_cast<std::int64_t>(t) * splits * heads + h) * kPartial;
    const std::int64_t stride = static_cast<std::int64_t>(heads) * kPartial;
    float m = sink[h];
    for (int s = 0; s < live; ++s) { m = fmaxf(m, base[s * stride + kValue]); }
    float mass = expf(sink[h] - m), a = 0.0F, b = 0.0F;
    for (int s = 0; s < live; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(base + s * stride + kValue);
        const float2 v  = *reinterpret_cast<const float2*>(base + s * stride + d);
        const float w   = expf(ml.x - m);
        mass += w * ml.y;
        a += w * v.x;
        b += w * v.y;
    }
    *reinterpret_cast<float2*>(latent + (static_cast<std::int64_t>(t) * heads + h) * kValue + d) =
        make_float2(a / mass, b / mass);
}

} // namespace infernix::ops::latent
