#pragma once

// Prompt kernels. A window call has no intermediate in global memory: one CTA takes one head and 32
// consecutive columns from q_b's output to the gated result. A grouped call keeps one CTA per column
// and 16 heads, because every column has its own rows.
// Block shapes follow the GB10's limit of 99 KiB of shared memory per block.
//
// Pair = true carries the absorbed query, the probabilities and the latent sums as BF16 pairs (the
// narrow kernels' arithmetic). Pair = false rounds each to one BF16, as a BF16 run of the reference
// rounds K, the attention weights and the head output.

#include "ops/latent_attention/common.cuh"

namespace infernix::ops::latent {

inline constexpr int kWideThreads = 256;
inline constexpr int kWideTile    = 16; // tokens per key tile

struct Softmax {
    float m, l, alpha;
};

// ---------------------------------------------------------------- one head, 32 columns, a window

inline constexpr int kBand        = 32;
inline constexpr int kRasterHeads = 8;

struct WindowShared {
    bf16 hi[kBand * kRow];
    bf16 lo[kBand * kRow];
    bf16 tile[kWideTile * kRow]; // key rows, or 16 x 512 / 256 x 32 of a head matrix
    float score[4][kBand][kWideTile];
    Softmax soft[kBand];
};

__device__ __forceinline__ void put_pair(WindowShared& s, bool pair, int row, int chunk, const float* v) {
    uint4 hi, lo;
    split_bf16(v[0], v[1], hi.x, lo.x);
    split_bf16(v[2], v[3], hi.y, lo.y);
    split_bf16(v[4], v[5], hi.z, lo.z);
    split_bf16(v[6], v[7], hi.w, lo.w);
    *reinterpret_cast<uint4*>(s.hi + swizzled<kRow>(row, chunk)) = hi;
    if (pair) { *reinterpret_cast<uint4*>(s.lo + swizzled<kRow>(row, chunk)) = lo; }
}

// Chunk `chunk` (0..3) of row `row` of a 256 x 32 tile: rows 8 apart share a 64-wide line, which keeps the
// eight rows of an ldmatrix on different banks.
__device__ __forceinline__ int half_line(int row, int chunk) {
    return swizzled<64>((row >> 4) * 8 + (row & 7), chunk + 4 * ((row >> 3) & 1));
}

// Stages 16 stored rows x 512 of a head matrix (Absorb), or 256 rows x 32 (Output) as BF16.
template <bool Fp8, class Place>
__device__ __forceinline__ void stage_matrix(bf16* tile, const void* values, std::int64_t row0, int col0, int rows, int cols, Place place) {
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (Fp8) {
        const auto* w = static_cast<const unsigned char*>(values) + row0 * kValue + col0;
        const int per = cols / 16;
        for (int i = tid; i < rows * per; i += kWideThreads) {
            const int r = i / per, q = i % per;
            const uint4 raw = *reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(r) * kValue + 16 * q);
            const int at0 = place(r, 2 * q), at1 = place(r, 2 * q + 1);
            *reinterpret_cast<uint4*>(tile + at0) = make_uint4(e4m3_pair_to_bf16(raw.x), e4m3_pair_to_bf16(raw.x >> 16),
                                                               e4m3_pair_to_bf16(raw.y), e4m3_pair_to_bf16(raw.y >> 16));
            *reinterpret_cast<uint4*>(tile + at1) = make_uint4(e4m3_pair_to_bf16(raw.z), e4m3_pair_to_bf16(raw.z >> 16),
                                                               e4m3_pair_to_bf16(raw.w), e4m3_pair_to_bf16(raw.w >> 16));
        }
    } else {
        const auto* w = static_cast<const bf16*>(values) + row0 * kValue + col0;
        const int per = cols / 8;
        for (int i = tid; i < rows * per; i += kWideThreads) {
            const int r = i / per, q = i % per;
            *reinterpret_cast<uint4*>(tile + place(r, q)) =
                *reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(r) * kValue + 8 * q);
        }
    }
}

// acc += [a pair, rows 16 x 16] x [tile rows k0.., 128 columns of the warp], tile stored [k][n].
template <int Width, int Tiles>
__device__ __forceinline__ void fold_rows(float (&acc)[Tiles][4], const unsigned (&hi)[4], const unsigned (&lo)[4], bool pair,
                                          const bf16* tile, int k0, int chunk0) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int np = 0; np < Tiles / 2; ++np) {
        unsigned b[4];
        ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                      smem_addr(tile + swizzled<Width>(k0 + (lane & 15), chunk0 + 2 * np + (lane >> 4))));
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float* c = acc[2 * np + e];
            mma_bf16(c[0], c[1], c[2], c[3], hi[0], hi[1], hi[2], hi[3], b[2 * e], b[2 * e + 1]);
            if (pair) { mma_bf16(c[0], c[1], c[2], c[3], lo[0], lo[1], lo[2], lo[3], b[2 * e], b[2 * e + 1]); }
        }
    }
}

template <bool Fp8, bool Pair>
__global__ void __launch_bounds__(kWideThreads, 1)
    window_wide_kernel(const bf16* query, const bf16* gate, const void* __restrict__ key_b,
                       const bf16* __restrict__ key_scales, const void* __restrict__ value_b,
                       const bf16* __restrict__ value_scales, const float* __restrict__ sink, int heads, Address at,
                       __grid_constant__ const LatentRope rope, bool rotate_query, int window, bf16* out) {
    pdl::enter();
    // Heads first, a few at a time: neighbours share their cache rows and the group's matrices stay in L2.
    const int bands = (at.width + kBand - 1) / kBand, turn = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z) * kRasterHeads + static_cast<int>(blockIdx.x);
    const int band = turn % bands * kBand, sequence = turn / bands, column = sequence * at.width + band;
    const int live = min(kBand, at.width - band);
    const int first_position = at.positions[sequence * at.width], position = first_position + band;

    extern __shared__ __align__(16) unsigned char smem[];
    auto& s       = *reinterpret_cast<WindowShared*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    // Folds and products: warp = 16 columns x a quarter of the other side.
    const int m16 = 16 * (warp & 1), quarter = warp >> 1;
    const std::int64_t key_row = static_cast<std::int64_t>(h) * kPlain, value_row = static_cast<std::int64_t>(h) * kHead;
    const auto at_query = [&](int n) { return (static_cast<std::int64_t>(column + n) * heads + h) * kHead; };

    // ---- the absorbed query: q scale (32 x 192) x W_k (192 x 512)
    float acc[16][4] = {};
    for (int i = tid; i < kBand * (kPlain / 8); i += kWideThreads) {
        const int n = i / (kPlain / 8), c = i % (kPlain / 8);
        float v[8] = {};
        if (n < live) {
            const uint4 raw = *reinterpret_cast<const uint4*>(query + at_query(n) + 8 * c);
            const auto* q   = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = __bfloat162float(q[e]);
                if constexpr (Fp8) { v[e] *= __bfloat162float(key_scales[key_row + 8 * c + e]); }
            }
        }
        put_pair(s, Fp8, n, c, v);
    }
    for (int k0 = 0; k0 < kPlain; k0 += kWideTile) {
        stage_matrix<Fp8>(s.tile, key_b, key_row + k0, 0, kWideTile, kValue, [](int r, int c) { return swizzled<kValue>(r, c); });
        __syncthreads();
        {
            const int chunk = (k0 >> 3) + (lane >> 4), row = m16 + (lane & 15);
            unsigned hi[4], lo[4] = {};
            ldmatrix_x4(hi[0], hi[1], hi[2], hi[3], smem_addr(s.hi + swizzled<kRow>(row, chunk)));
            if constexpr (Fp8) { ldmatrix_x4(lo[0], lo[1], lo[2], lo[3], smem_addr(s.lo + swizzled<kRow>(row, chunk))); }
            fold_rows<kValue>(acc, hi, lo, Fp8, s.tile, 0, 16 * quarter);
        }
        __syncthreads();
    }
    const auto keep = [&](const float* gain) { // the warp's accumulators into the pair planes
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = 128 * quarter + 8 * nt + 2 * t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = m16 + g + 8 * r;
                const float f = gain != nullptr ? gain[r] : 1.0F;
                unsigned hi, lo;
                split_bf16(acc[nt][2 * r] * f, acc[nt][2 * r + 1] * f, hi, lo);
                const int o = swizzled<kRow>(row, d >> 3) + (d & 7);
                *reinterpret_cast<unsigned*>(s.hi + o) = hi;
                if constexpr (Pair) { *reinterpret_cast<unsigned*>(s.lo + o) = lo; }
            }
        }
    };
    keep(nullptr);
    for (int i = tid; i < kBand * (kRotary / 2); i += kWideThreads) {
        const int n = i / (kRotary / 2), pair = i % (kRotary / 2);
        float even = 0.0F, odd = 0.0F;
        if (n < live) {
            const bf16* q = query + at_query(n) + kPlain + 2 * pair;
            even = __bfloat162float(q[0]), odd = __bfloat162float(q[1]);
            if (rotate_query) { rotate(at.rope_position(column + n, pair), rope.inv_freq[pair], even, odd); }
        }
        unsigned hi, lo;
        split_bf16(even, odd, hi, lo);
        const int d = kValue + 2 * pair, o = swizzled<kRow>(n, d >> 3) + (d & 7);
        *reinterpret_cast<unsigned*>(s.hi + o) = hi;
        if constexpr (Pair) { *reinterpret_cast<unsigned*>(s.lo + o) = lo; }
    }
    if (tid < kBand) { s.soft[tid] = {sink[h], 1.0F, 1.0F}; } // the sink opens the running softmax
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F; }

    // ---- key tiles over the union of the 32 windows; tiles sit at fixed token positions
    const std::int64_t table_row = at.table_rows[sequence];
    const int newest = position + live - 1;
    const int start  = max(0, position - window + 1) / kWideTile * kWideTile;
    for (int k0 = start; k0 <= newest; k0 += kWideTile) {
        {
            // 16 threads per token. A row outside every window may have left the ring: masked, never read.
            const int j = tid >> 4, p = k0 + j;
            const bool valid = p <= newest && p > position - window;
            const bf16* row  = valid ? at.row_of(table_row, sequence, first_position, p) : nullptr;
#pragma unroll
            for (int c = tid & 15; c < kRow / 8; c += 16) {
                *reinterpret_cast<uint4*>(s.tile + swizzled<kRow>(j, c)) =
                    valid ? *reinterpret_cast<const uint4*>(row + 8 * c) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        {
            float z[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kRow / 64; ++ks) {
                const int chunk = 2 * (quarter * (kRow / 64) + ks);
                unsigned a[4], b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(s.tile + swizzled<kRow>(8 * (lane >> 4) + (lane & 7), chunk + ((lane >> 3) & 1))));
                ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(s.hi + swizzled<kRow>(m16 + (lane & 15), chunk + (lane >> 4))));
                mma_bf16(z[0][0], z[0][1], z[0][2], z[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_bf16(z[1][0], z[1][1], z[1][2], z[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
                if constexpr (Pair) {
                    ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(s.lo + swizzled<kRow>(m16 + (lane & 15), chunk + (lane >> 4))));
                    mma_bf16(z[0][0], z[0][1], z[0][2], z[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                    mma_bf16(z[1][0], z[1][1], z[1][2], z[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
                }
            }
            const int m = m16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int j = 8 * nt + 2 * (lane & 3);
                *reinterpret_cast<float2*>(&s.score[quarter][m][j])     = make_float2(z[nt][0], z[nt][1]);
                *reinterpret_cast<float2*>(&s.score[quarter][m + 8][j]) = make_float2(z[nt][2], z[nt][3]);
            }
        }
        __syncthreads();
        {
            // 8 threads per column, two tokens each.
            const int m = tid >> 3, j = 2 * (tid & 7), p = position + m;
            float z[2] = {}, top = -INFINITY;
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                const float2 v = *reinterpret_cast<const float2*>(&s.score[part][m][j]);
                z[0] += v.x;
                z[1] += v.y;
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int k = k0 + j + e;
                z[e]        = m >= live || k > p || k <= p - window ? -INFINITY : z[e] * kScale;
                top         = fmaxf(top, z[e]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) { top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFU, top, o)); }
            const float before = s.soft[m].m, now = fmaxf(before, top);
            float sum = 0.0F;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                z[e] = z[e] == -INFINITY ? 0.0F : expf(z[e] - now);
                sum += z[e];
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
            __syncthreads();
            *reinterpret_cast<float2*>(&s.score[0][m][j]) = make_float2(z[0], z[1]);
            if (j == 0) {
                const float alpha = before == -INFINITY ? 0.0F : expf(before - now);
                s.soft[m]         = {now, s.soft[m].l * alpha + sum, alpha};
            }
        }
        __syncthreads();
        {
            const int m = m16 + (lane >> 2), k = 2 * (lane & 3);
            const float alpha0 = s.soft[m].alpha, alpha1 = s.soft[m + 8].alpha;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                acc[nt][0] *= alpha0;
                acc[nt][1] *= alpha0;
                acc[nt][2] *= alpha1;
                acc[nt][3] *= alpha1;
            }
            {
                const int j = k;
                const float2 p0 = *reinterpret_cast<const float2*>(&s.score[0][m][j]);
                const float2 p1 = *reinterpret_cast<const float2*>(&s.score[0][m + 8][j]);
                const float2 p2 = *reinterpret_cast<const float2*>(&s.score[0][m][j + 8]);
                const float2 p3 = *reinterpret_cast<const float2*>(&s.score[0][m + 8][j + 8]);
                unsigned hi[4], lo[4];
                split_bf16(p0.x, p0.y, hi[0], lo[0]);
                split_bf16(p1.x, p1.y, hi[1], lo[1]);
                split_bf16(p2.x, p2.y, hi[2], lo[2]);
                split_bf16(p3.x, p3.y, hi[3], lo[3]);
                fold_rows<kRow>(acc, hi, lo, Pair, s.tile, 0, 16 * quarter);
            }
        }
        __syncthreads();
    }

    // ---- the output: normalized latent sums (32 x 512) x W_v^T, gate, one rounding
    {
        const int m         = m16 + (lane >> 2);
        const float gain[2] = {1.0F / s.soft[m].l, 1.0F / s.soft[m + 8].l};
        __syncthreads();
        keep(gain);
    }
    float o[8][4] = {};
    for (int d0 = 0; d0 < kValue; d0 += 32) {
        __syncthreads();
        stage_matrix<Fp8>(s.tile, value_b, value_row, d0, kHead, 32, [](int r, int c) { return half_line(r, c); });
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned hi[4], lo[4] = {};
            const int chunk = (d0 >> 3) + 2 * ks + (lane >> 4), row = m16 + (lane & 15);
            ldmatrix_x4(hi[0], hi[1], hi[2], hi[3], smem_addr(s.hi + swizzled<kRow>(row, chunk)));
            if constexpr (Pair) { ldmatrix_x4(lo[0], lo[1], lo[2], lo[3], smem_addr(s.lo + swizzled<kRow>(row, chunk))); }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(s.tile + half_line(64 * quarter + 16 * np + 8 * (lane >> 4) + (lane & 7),
                                                         2 * ks + ((lane >> 3) & 1))));
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float* c = o[2 * np + e];
                    mma_bf16(c[0], c[1], c[2], c[3], hi[0], hi[1], hi[2], hi[3], b[2 * e], b[2 * e + 1]);
                    if constexpr (Pair) { mma_bf16(c[0], c[1], c[2], c[3], lo[0], lo[1], lo[2], lo[3], b[2 * e], b[2 * e + 1]); }
                }
            }
        }
    }
    __syncthreads();
    // Through shared memory, so the output leaves in 16-byte stores.
    auto* done = reinterpret_cast<bf16*>(smem);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int n = m16 + (lane >> 2) + 8 * r, e = 64 * quarter + 8 * nt + 2 * (lane & 3);
            if (n < live) {
                float v[2] = {o[nt][2 * r], o[nt][2 * r + 1]};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if constexpr (Fp8) { v[j] *= __bfloat162float(value_scales[value_row + e + j]); }
                    if (gate != nullptr) { v[j] /= 1.0F + expf(-__bfloat162float(gate[at_query(n) + e + j])); }
                }
                *reinterpret_cast<unsigned*>(done + swizzled<256>(n, e >> 3) + (e & 7)) = pack_bf16(v[0], v[1]);
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < live * (kHead / 8); i += kWideThreads) {
        const int n = i / (kHead / 8), c = i % (kHead / 8);
        *reinterpret_cast<uint4*>(out + at_query(n) + 8 * c) = *reinterpret_cast<const uint4*>(done + swizzled<256>(n, c));
    }
}

// ---------------------------------------------------------------- one column x 16 heads, its own rows

struct GroupedShared {
    bf16 hi[kGroupHeads * kRow];
    bf16 lo[kGroupHeads * kRow];
    bf16 tile[2][kWideTile * kRow];
    float score[8][kGroupHeads][kWideTile];
    const bf16* group[kLatentMaxAttended / 4]; // first row of each selected group
    Softmax soft[kGroupHeads];
};

// Grid (head groups, columns): latent = the normalized latent sums, FP32 [512, heads, columns].
__global__ void __launch_bounds__(kWideThreads, 1)
    grouped_wide_kernel(const float* qa, const float* __restrict__ sink, int heads, Address at, Attended attended, int column_begin,
                        float* __restrict__ latent) {
    pdl::enter();
    const int t = static_cast<int>(blockIdx.y), column = column_begin + t, sequence = column / at.width;
    const int h0 = static_cast<int>(blockIdx.x) * kGroupHeads;
    const int total = attended.total(column, at.positions[column]);

    extern __shared__ __align__(16) unsigned char smem[];
    auto& s       = *reinterpret_cast<GroupedShared*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float* q = qa + (static_cast<std::int64_t>(t) * heads + h0) * kRow;
    for (int i = tid; i < kGroupHeads * (kRow / 8); i += kWideThreads) {
        const int h = i / (kRow / 8), c = i % (kRow / 8);
        const float* v = q + static_cast<std::int64_t>(h) * kRow + 8 * c;
        const float4 a = *reinterpret_cast<const float4*>(v), b = *reinterpret_cast<const float4*>(v + 4);
        uint4 hi, lo;
        split_bf16(a.x, a.y, hi.x, lo.x);
        split_bf16(a.z, a.w, hi.y, lo.y);
        split_bf16(b.x, b.y, hi.z, lo.z);
        split_bf16(b.z, b.w, hi.w, lo.w);
        *reinterpret_cast<uint4*>(s.hi + swizzled<kRow>(h, c)) = hi;
        *reinterpret_cast<uint4*>(s.lo + swizzled<kRow>(h, c)) = lo;
    }
    if (tid < kGroupHeads) { s.soft[tid] = {sink[h0 + tid], 1.0F, 1.0F}; }

    // Addresses first: one read of the list and the page table each, not one per tile.
    const std::int32_t* list    = attended.groups + static_cast<std::int64_t>(column) * 512;
    const std::int64_t table_row = at.table_rows[sequence];
    for (int i = tid; 4 * i < total; i += kWideThreads) { s.group[i] = at.cache + at.slot_of(table_row, 4 * list[i]) * kRow; }
    __syncthreads();

    // 16 threads per token, 72 chunks per row; the next tile loads while this one is used.
    const auto fetch = [&](int first, int buffer) {
        const int j = tid >> 4, i = first + j;
        const bool valid = i < total;
        const bf16* row  = valid ? s.group[i >> 2] + (i & 3) * kRow : at.cache;
        for (int c = tid & 15; c < kRow / 8; c += 16) {
            cp_async_zfill<16, Cache::cg>(s.tile[buffer] + swizzled<kRow>(j, c), row + 8 * c, valid ? 16 : 0);
        }
        cp_commit();
    };
    fetch(0, 0);
    if (total > kWideTile) { fetch(kWideTile, 1); }

    // Scores: warp = a quarter of the row in the query's hi or lo plane. Values: warp = 64 dimensions.
    const int quarter = warp & 3;
    const bf16* plane = warp < 4 ? s.hi : s.lo;
    float acc[8][4] = {};
    int buffer = 0;
    for (int first = 0; first < total; first += kWideTile, buffer ^= 1) {
        if (first + kWideTile < total) { cp_wait<1>(); } else { cp_wait<0>(); }
        __syncthreads();
        const bf16* tile = s.tile[buffer];
        {
            float z[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kRow / 64; ++ks) {
                const int chunk = 2 * (quarter * (kRow / 64) + ks);
                unsigned a[4], b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(tile + swizzled<kRow>(8 * (lane >> 4) + (lane & 7), chunk + ((lane >> 3) & 1))));
                ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(plane + swizzled<kRow>(lane & 15, chunk + (lane >> 4))));
                mma_bf16(z[0][0], z[0][1], z[0][2], z[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_bf16(z[1][0], z[1][1], z[1][2], z[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
            const int m = lane >> 2;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int j = 8 * nt + 2 * (lane & 3);
                *reinterpret_cast<float2*>(&s.score[warp][m][j])     = make_float2(z[nt][0], z[nt][1]);
                *reinterpret_cast<float2*>(&s.score[warp][m + 8][j]) = make_float2(z[nt][2], z[nt][3]);
            }
        }
        __syncthreads();
        {
            const int m = tid >> 4, j = tid & 15;
            float z = 0.0F;
#pragma unroll
            for (int part = 0; part < 8; ++part) { z += s.score[part][m][j]; }
            z         = first + j < total ? z * kScale : -INFINITY;
            float top = z;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFU, top, o)); }
            const float before = s.soft[m].m, now = fmaxf(before, top);
            z                  = z == -INFINITY ? 0.0F : expf(z - now);
            float sum          = z;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
            __syncthreads();
            s.score[0][m][j] = z;
            if (j == 0) {
                const float alpha = before == -INFINITY ? 0.0F : expf(before - now);
                s.soft[m]         = {now, s.soft[m].l * alpha + sum, alpha};
            }
        }
        __syncthreads();
        {
            const int m = lane >> 2, k = 2 * (lane & 3);
            const float alpha0 = s.soft[m].alpha, alpha1 = s.soft[m + 8].alpha;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= alpha0;
                acc[nt][1] *= alpha0;
                acc[nt][2] *= alpha1;
                acc[nt][3] *= alpha1;
            }
            {
                const int j = k;
                const float2 p0 = *reinterpret_cast<const float2*>(&s.score[0][m][j]);
                const float2 p1 = *reinterpret_cast<const float2*>(&s.score[0][m + 8][j]);
                const float2 p2 = *reinterpret_cast<const float2*>(&s.score[0][m][j + 8]);
                const float2 p3 = *reinterpret_cast<const float2*>(&s.score[0][m + 8][j + 8]);
                unsigned hi[4], lo[4];
                split_bf16(p0.x, p0.y, hi[0], lo[0]);
                split_bf16(p1.x, p1.y, hi[1], lo[1]);
                split_bf16(p2.x, p2.y, hi[2], lo[2]);
                split_bf16(p3.x, p3.y, hi[3], lo[3]);
                fold_rows<kRow>(acc, hi, lo, true, tile, 0, 8 * warp);
            }
        }
        __syncthreads();
        if (first + 2 * kWideTile < total) { fetch(first + 2 * kWideTile, buffer); }
    }
    const int m         = lane >> 2;
    const float gain[2] = {1.0F / s.soft[m].l, 1.0F / s.soft[m + 8].l};
    float* const base   = latent + (static_cast<std::int64_t>(t) * heads + h0) * kValue;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = 64 * warp + 8 * nt + 2 * (lane & 3);
        *reinterpret_cast<float2*>(base + static_cast<std::int64_t>(m) * kValue + d) =
            make_float2(acc[nt][0] * gain[0], acc[nt][1] * gain[0]);
        *reinterpret_cast<float2*>(base + static_cast<std::int64_t>(m + 8) * kValue + d) =
            make_float2(acc[nt][2] * gain[1], acc[nt][3] * gain[1]);
    }
}

static_assert(sizeof(WindowShared) <= 101376 && sizeof(GroupedShared) <= 101376);

} // namespace infernix::ops::latent
