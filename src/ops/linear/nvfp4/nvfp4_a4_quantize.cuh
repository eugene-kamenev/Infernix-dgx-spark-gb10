#pragma once
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_layout.h"

namespace infernix::ops::detail {
// The tile-contiguous code layout of a Tiled128/Tiled256 activation plane: 8 groups (64 code
// bytes) of a token tile are contiguous, so a whole scale tile is one tensor-map tile.
template <Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_code_offset(int token, int group,
                                                               int code_bytes_per_row) {
    constexpr int kBlockTokens = kNvfp4ScaleTileTokens<Layout>;
    const int token_tile       = token / kBlockTokens;
    return (static_cast<std::int64_t>(token_tile) * (code_bytes_per_row / 64) + group / 8) *
               (kBlockTokens * 64) +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * 64 + (group % 8) * 8;
}

// The TMA route reads a whole [128 or 256 tokens, kNvfp4ScaleTileGroups groups] tile of
// activation scales per request. Row-major by token that tile is 16 bytes per row at the plane's
// row stride, so one stage would require a small request for each token. Writing the same bytes
// tile-contiguous makes the request wide. The byte order inside a tile is unchanged, so the shared
// image the MMA reads is identical.
//
// It addresses whole tiles, so a ragged token count is padded up to one and that padding is
// written with zeroes below. launch_nvfp4_a4_quantize checks that the plane was allocated
// for the padded count before this layout is selected.
template <class Geometry, Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_scale_offset(int token, int group) {
    constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
    constexpr int kTilesPerPlane = Geometry::kGroupsPerRow / kGroupsPerTile;
    constexpr int kBlockTokens   = kNvfp4ScaleTileTokens<Layout>;
    const int token_tile         = token / kBlockTokens;
    const int group_tile         = group / kGroupsPerTile;
    const int tile               = token_tile * kTilesPerPlane + group_tile;
    return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * kGroupsPerTile +
           (group - group_tile * kGroupsPerTile);
}

// Four consecutive logical K-groups share a 4-byte-aligned quad of scale bytes in both RowMajor
// and Tiled128/Tiled256 layouts. Under natural thread order (`EvenOddWarp == false`), lanes
// (lane & 3 = 0..3) hold groups 0..3; under warp-coalesced 512B BF16 loading (`EvenOddWarp ==
// true`), even lanes (0,2,4,6) hold groups 0..3 and odd lanes (1,3,5,7) hold groups 16..19.
template <bool EvenOddWarp = false>
__device__ __forceinline__ void store_nvfp4_scale_quad(std::uint8_t* scales,
                                                       std::int64_t scale_offset,
                                                       std::uint8_t scale, int tid) {
    constexpr int kWidth = EvenOddWarp ? 8 : 4;
    constexpr int kStep1 = EvenOddWarp ? 2 : 1;
    constexpr int kStep2 = EvenOddWarp ? 4 : 2;
    constexpr int kMask  = EvenOddWarp ? 6 : 3;
    std::uint32_t word   = static_cast<std::uint32_t>(scale);
    word |= __shfl_down_sync(0xFFFFFFFFU, word, kStep1, kWidth) << 8;
    word |= __shfl_down_sync(0xFFFFFFFFU, word, kStep2, kWidth) << 16;
    if ((tid & kMask) == 0) {
        store_vec(scales + scale_offset, word);
    }
}

__device__ __forceinline__ void load_nvfp4_warp_coalesced_k16(const __nv_bfloat16* warp_in,
                                                              int lane, uint4& p0, uint4& p1) {
    // Issue two coalesced 512B warp loads across 32 consecutive K16 groups, then exchange one
    // uint4 with lane ^ 1 so even lanes (2*j) hold group j and odd lanes (2*j + 1) hold 16 + j.
    const uint4 lo   = load_vec<uint4>(warp_in + lane * 8);
    const uint4 hi   = load_vec<uint4>(warp_in + 256 + lane * 8);
    const uint4 send = (lane & 1) ? lo : hi;
    const uint4 recv = make_uint4(__shfl_xor_sync(0xFFFFFFFFU, send.x, 1),
                                  __shfl_xor_sync(0xFFFFFFFFU, send.y, 1),
                                  __shfl_xor_sync(0xFFFFFFFFU, send.z, 1),
                                  __shfl_xor_sync(0xFFFFFFFFU, send.w, 1));
    p0               = (lane & 1) ? recv : lo;
    p1               = (lane & 1) ? hi : recv;
}

__device__ __forceinline__ __nv_bfloat162 nvfp4_bf16x2_abs(std::uint32_t bits) {
    union {
        std::uint32_t raw;
        __nv_bfloat162 pair;
    } u{bits & 0x7FFF7FFFU};
    return u.pair;
}

__device__ __forceinline__ void nvfp4_update_amax_bf16x2(const uint4 p0, const uint4 p1,
                                                          __nv_bfloat162& amax2) {
    const __nv_bfloat162 m0 =
        __hmax2_nan(nvfp4_bf16x2_abs(p0.x), nvfp4_bf16x2_abs(p0.y));
    const __nv_bfloat162 m1 =
        __hmax2_nan(nvfp4_bf16x2_abs(p0.z), nvfp4_bf16x2_abs(p0.w));
    const __nv_bfloat162 m2 =
        __hmax2_nan(nvfp4_bf16x2_abs(p1.x), nvfp4_bf16x2_abs(p1.y));
    const __nv_bfloat162 m3 =
        __hmax2_nan(nvfp4_bf16x2_abs(p1.z), nvfp4_bf16x2_abs(p1.w));
    amax2 = __hmax2_nan(amax2, __hmax2_nan(__hmax2_nan(m0, m1), __hmax2_nan(m2, m3)));
}

template <class Geometry, int Threads, Nvfp4ScaleLayout Layout, bool Reciprocal = false,
          bool Rht16 = false>
__global__ __launch_bounds__(Threads, 1024 / Threads) void nvfp4_a4_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor) {
    // A short kernel: it waits for the activation's producer (under CUDA Graph capture its launch
    // is a programmatic dependent) before reading it.
    pdl::enter();
    static_assert(Threads == 128 || Threads == 256 || Threads == 512);
    static_assert((Geometry::kInputRows / 16) % 4 == 0);
    static_assert(Layout == Nvfp4ScaleLayout::RowMajor ||
                  (Geometry::kInputRows / 16) % kNvfp4ScaleTileGroups == 0);
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16;
    constexpr bool kWarpRowAligned = (kGroupsPerRow % 32) == 0;
    const int tid                  = static_cast<int>(threadIdx.x);
    const int total_blocks         = static_cast<int>(gridDim.x);
    const int bid                  = total_blocks > 256 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                                        : static_cast<int>(blockIdx.x);
    const int task                 = bid * static_cast<int>(blockDim.x) + tid;
    const int tasks                = tokens * kGroupsPerRow;
    if (task >= tasks) {
        // The tiled plane is addressed in whole tiles, so the launch covers the padding of the last
        // one. A padded token owns no input and no code byte, only the scale the consumer's tile
        // will read; zero it so it is defined rather than whatever the arena last held.
        // written_tokens is the extent the plane was allocated for and bounds this store; it equals
        // tokens for the row-major layout, which stops at the real count.
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens && (tid & 3) == 0) {
                const int pad_group = task - pad_token * kGroupsPerRow;
                store_vec(scales + nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group),
                          std::uint32_t{0});
            }
        }
        return;
    }

    int token = 0;
    int group = 0;
    Nvfp4QuantizedK16 quantized;
    if constexpr (kWarpRowAligned) {
        const int lane       = tid & 31;
        const int warp_task  = bid * static_cast<int>(blockDim.x) + (tid & ~31);
        token                = warp_task / kGroupsPerRow;
        const int base_group = warp_task - token * kGroupsPerRow;
        uint4 p0{};
        uint4 p1{};
        load_nvfp4_warp_coalesced_k16(
            input + static_cast<std::int64_t>(token) * Geometry::kInputRows + base_group * 16, lane,
            p0, p1);
        group = base_group + (lane >> 1) + ((lane & 1) ? 16 : 0);
        quantized =
            quantize_nvfp4_k16_packed<Reciprocal, Rht16>(p0, p1, input_scale_divisor);
    } else {
        token     = task / kGroupsPerRow;
        group     = task - token * kGroupsPerRow;
        quantized = quantize_nvfp4_k16<Reciprocal, Rht16>(
            input + static_cast<std::int64_t>(token) * Geometry::kInputRows + group * 16,
            input_scale_divisor);
    }
    auto* code_destination =
        codes + static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    store_vec(code_destination, make_uint2(quantized.codes_lo, quantized.codes_hi));
    std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + group;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
    }
    store_nvfp4_scale_quad<kWarpRowAligned>(scales, scale_offset, quantized.scale, tid);
}

// Consumer-fused GDN gated_rmsnorm(head_dim=128) + 1-term row-scaled NVFP4 A4 quantizer for K=4096 (32 heads).
// Each thread tid (0..255) owns one contiguous 16-element K16 group inside head (tid >> 3),
// computing per-head RMSNorm via an 8-thread warp shuffle, rotating (if Rht16), reducing the per-token
// amax into `row_scales[token]`, and quantizing with full [2^-9, 448] E4M3 dynamic range.
template <Nvfp4ScaleLayout Layout, bool Rht16>
__global__ __launch_bounds__(256, 4) void nvfp4_a4_gated_rmsnorm_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, float* __restrict__ row_scales, std::int32_t tokens,
    std::int32_t written_tokens, float eps, bool sigmoid_gate) {
    pdl::enter();
    using Geometry              = Nvfp4Activation4096Geometry;
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16; // 256
    constexpr int kWarps        = 256 / 32;
    __shared__ float warp_maxima[kWarps];

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int total_blocks = static_cast<int>(gridDim.x);
    const int token        = total_blocks > 256 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                                : static_cast<int>(blockIdx.x);
    if (token >= tokens) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            if (token < written_tokens && (tid & 3) == 0) {
                store_vec(scales + nvfp4_tiled_scale_offset<Geometry, Layout>(token, tid),
                          std::uint32_t{0});
            }
        }
        return;
    }

    const std::int64_t row_base = static_cast<std::int64_t>(token) * Geometry::kInputRows + tid * 16;
    const uint4 o0 = load_vec<uint4>(input + row_base);
    const uint4 o1 = load_vec<uint4>(input + row_base + 8);
    const uint4 z0 = load_vec<uint4>(z + row_base);
    const uint4 z1 = load_vec<uint4>(z + row_base + 8);
    const uint4 w0 = load_vec<uint4>(norm_weight + (tid & 7) * 16);
    const uint4 w1 = load_vec<uint4>(norm_weight + (tid & 7) * 16 + 8);

    const std::uint32_t o_words[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
    const std::uint32_t z_words[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
    const std::uint32_t w_words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 ov = bf16x2_bits_to_float2(o_words[i]);
        sq += ov.x * ov.x + ov.y * ov.y;
    }
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4, 8);
    const float inv = rsqrtf(sq * (1.0F / 128.0F) + eps);

    std::uint32_t out_words[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 ov = bf16x2_bits_to_float2(o_words[i]);
        const float2 wv = bf16x2_bits_to_float2(w_words[i]);
        const float2 zv = bf16x2_bits_to_float2(z_words[i]);
        const float gx  = sigmoid_gate ? sigmoid(zv.x) : silu(zv.x);
        const float gy  = sigmoid_gate ? sigmoid(zv.y) : silu(zv.y);
        union {
            __nv_bfloat162 pair;
            std::uint32_t word;
        } u;
        u.pair       = __float22bfloat162_rn(make_float2((ov.x * inv * wv.x) * gx,
                                                         (ov.y * inv * wv.y) * gy));
        out_words[i] = u.word;
    }
    uint4 p0 = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    uint4 p1 = make_uint4(out_words[4], out_words[5], out_words[6], out_words[7]);
    if constexpr (Rht16) { rht16_bf16_packed(p0, p1); }

    __nv_bfloat162 amax2 = nvfp4_bf16x2_abs(0U);
    nvfp4_update_amax_bf16x2(p0, p1, amax2);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        union {
            std::uint32_t raw;
            __nv_bfloat162 pair;
        } u;
        u.pair = amax2;
        u.raw  = __shfl_xor_sync(0xFFFFFFFFU, u.raw, offset);
        amax2  = __hmax2_nan(amax2, u.pair);
    }
    if (lane == 0) {
        const float2 amax_f2  = __bfloat1622float2(amax2);
        warp_maxima[tid >> 5] = (amax_f2.x > amax_f2.y || amax_f2.x != amax_f2.x) ? amax_f2.x
                                                                                  : amax_f2.y;
    }
    __syncthreads();
    float all = 0.0F;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float m = warp_maxima[w];
        all           = (m > all || m != m) ? m : all;
    }
    const float rs = !isfinite(all) ? __int_as_float(0x7FC00000)
                                    : (all > 0.0F ? (all * (1.0F / (6.0F * 448.0F))) : 0.0F);
    if (tid == 0) { row_scales[token] = rs; }
    const float divisor = (rs > 0.0F && isfinite(rs)) ? (1.0F / rs) : 0.0F;

    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16_packed<true, false>(p0, p1, divisor);

    auto* code_destination =
        codes + static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + tid * 8;
    store_vec(code_destination, make_uint2(quantized.codes_lo, quantized.codes_hi));
    std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + tid;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, tid);
    }
    store_nvfp4_scale_quad<false>(scales, scale_offset, quantized.scale, tid);
}

// The A4 residual profile's planes (quantize_nvfp4_terms_k16), each laid out like the A4 plane: codes
// row-major, scales row-major or tiled (the TMA route, padding zeroed as for one plane).
template <class Geometry, int Threads, int Terms,
          Nvfp4ScaleLayout Layout = Nvfp4ScaleLayout::RowMajor, bool Rht16 = false>
__global__ __launch_bounds__(Threads, 1024 / Threads) void nvfp4_a4_residual_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor, std::int64_t code_plane, std::int64_t scale_plane) {
    pdl::enter();
    static_assert(Threads % 32 == 0);
    static_assert((Geometry::kInputRows / 16) % 4 == 0);
    constexpr int kGroupsPerRow    = Geometry::kInputRows / 16;
    constexpr bool kWarpRowAligned = (kGroupsPerRow % 32) == 0;
    const int tid                  = static_cast<int>(threadIdx.x);
    const int total_blocks         = static_cast<int>(gridDim.x);
    const int bid                  = total_blocks > 256 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                                        : static_cast<int>(blockIdx.x);
    const int task                 = bid * static_cast<int>(blockDim.x) + tid;
    if (task >= tokens * kGroupsPerRow) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens && (tid & 3) == 0) {
                const int pad_group = task - pad_token * kGroupsPerRow;
                const std::int64_t scale_offset =
                    nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group);
#pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    store_vec(scales + term * scale_plane + scale_offset, std::uint32_t{0});
                }
            }
        }
        return;
    }
    int token = 0;
    int group = 0;
    Nvfp4QuantizedK16 terms[Terms];
    if constexpr (kWarpRowAligned) {
        const int lane       = tid & 31;
        const int warp_task  = bid * static_cast<int>(blockDim.x) + (tid & ~31);
        token                = warp_task / kGroupsPerRow;
        const int base_group = warp_task - token * kGroupsPerRow;
        uint4 p0{};
        uint4 p1{};
        load_nvfp4_warp_coalesced_k16(
            input + static_cast<std::int64_t>(token) * Geometry::kInputRows + base_group * 16, lane,
            p0, p1);
        group = base_group + (lane >> 1) + ((lane & 1) ? 16 : 0);
        quantize_nvfp4_terms_k16_packed<Terms, false, Rht16>(p0, p1, input_scale_divisor, terms);
    } else {
        token = task / kGroupsPerRow;
        group = task - token * kGroupsPerRow;
        quantize_nvfp4_terms_k16<Terms, false, Rht16>(
            input + static_cast<std::int64_t>(token) * Geometry::kInputRows + group * 16,
            input_scale_divisor, terms);
    }
    const std::int64_t code_offset =
        static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + group;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
    }
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        store_vec(codes + term * code_plane + code_offset,
                  make_uint2(terms[term].codes_lo, terms[term].codes_hi));
        store_nvfp4_scale_quad<kWarpRowAligned>(scales + term * scale_plane, scale_offset,
                                                terms[term].scale, tid);
    }
}

// Maximum 16-element groups per thread cached in registers between the amax pass and the quantize
// pass of nvfp4_a4_row_scaled_residual_quantize_kernel. Five groups (10 uint4 = 40 registers) covers
// K = 17408 (1,088 groups across 256 threads) within the 2-CTA/SM (128-register) budget so x is read
// once from DRAM without spilling.
inline constexpr int kNvfp4A4RowScaledCachedGroups = 5;

// Per-token row-scaled A4 residual quantizer (1 CTA per token): reduces amax across the token's K
// elements, sets row_scales[token] = amax / (6 * 448) so every 16-element group's first-term E4M3
// scale uses the full [2^-9, 448] dynamic range without clipping, and writes the `Terms` planes.
template <class Geometry, int Threads, int Terms,
          Nvfp4ScaleLayout Layout = Nvfp4ScaleLayout::RowMajor, bool Rht16 = false>
__global__ __launch_bounds__(
    Threads, ((Geometry::kInputRows / 16 + Threads - 1) / Threads <= 2) ? (1024 / Threads) : 2) void
nvfp4_a4_row_scaled_residual_quantize_kernel(const __nv_bfloat16* __restrict__ input,
                                             std::uint8_t* __restrict__ codes,
                                             std::uint8_t* __restrict__ scales,
                                             float* __restrict__ row_scales,
                                             std::int32_t tokens, std::int64_t code_plane,
                                             std::int64_t scale_plane) {
    static_assert(Threads % 32 == 0 && Threads <= 512);
    static_assert((Geometry::kInputRows / 16) % 4 == 0);
    constexpr int kGroupsPerRow    = Geometry::kInputRows / 16;
    constexpr bool kWarpRowAligned = (kGroupsPerRow % 32) == 0;
    constexpr int kWarps           = Threads / 32;
    constexpr bool kExactGroups    = (kGroupsPerRow % Threads) == 0;
    constexpr int kMaxGroups       = (kGroupsPerRow + Threads - 1) / Threads;
    constexpr bool kCacheGroups    = kMaxGroups <= kNvfp4A4RowScaledCachedGroups;
    __shared__ float warp_maxima[kWarps];

    pdl::enter();
    const int total_blocks = static_cast<int>(gridDim.x);
    // GB10 (24 MiB L2, 1/4 of RTX 5090's 96 MiB L2): reverse CTA order past 256 tokens so the
    // last-executing CTAs leave token 0's quantized plane hot in L2 for the first TMA consumer band.
    const int token = total_blocks > 256 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                         : static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    if (token >= tokens) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            for (int group = tid * 4; group < kGroupsPerRow; group += Threads * 4) {
                const std::int64_t scale_offset =
                    nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
#pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    store_vec(scales + term * scale_plane + scale_offset, std::uint32_t{0});
                }
            }
        }
        return;
    }

    const __nv_bfloat16* row_in = input + static_cast<std::int64_t>(token) * Geometry::kInputRows;
    uint4 cached_p0[kCacheGroups ? kMaxGroups : 1];
    uint4 cached_p1[kCacheGroups ? kMaxGroups : 1];
    __nv_bfloat162 amax2 = nvfp4_bf16x2_abs(0U);
#pragma unroll
    for (int iter = 0; iter < kMaxGroups; ++iter) {
        if constexpr (kWarpRowAligned) {
            const int base_group = iter * Threads + (tid & ~31);
            if (kExactGroups || base_group < kGroupsPerRow) {
                uint4 p0{};
                uint4 p1{};
                load_nvfp4_warp_coalesced_k16(row_in + base_group * 16, lane, p0, p1);
                if constexpr (Rht16) { rht16_bf16_packed(p0, p1); }
                if constexpr (kCacheGroups) {
                    cached_p0[iter] = p0;
                    cached_p1[iter] = p1;
                }
                nvfp4_update_amax_bf16x2(p0, p1, amax2);
            }
        } else {
            const int group = tid + iter * Threads;
            if (kExactGroups || group < kGroupsPerRow) {
                uint4 p0 = load_vec<uint4>(row_in + group * 16);
                uint4 p1 = load_vec<uint4>(row_in + group * 16 + 8);
                if constexpr (Rht16) { rht16_bf16_packed(p0, p1); }
                if constexpr (kCacheGroups) {
                    cached_p0[iter] = p0;
                    cached_p1[iter] = p1;
                }
                nvfp4_update_amax_bf16x2(p0, p1, amax2);
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        union {
            std::uint32_t raw;
            __nv_bfloat162 pair;
        } u;
        u.pair = amax2;
        u.raw  = __shfl_xor_sync(0xFFFFFFFFU, u.raw, offset);
        amax2  = __hmax2_nan(amax2, u.pair);
    }
    if (lane == 0) {
        const float2 amax_f2  = __bfloat1622float2(amax2);
        warp_maxima[tid >> 5] = (amax_f2.x > amax_f2.y || amax_f2.x != amax_f2.x) ? amax_f2.x
                                                                                  : amax_f2.y;
    }
    __syncthreads();
    float all = 0.0F;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float m = warp_maxima[w];
        all           = (m > all || m != m) ? m : all;
    }
    const float rs = !isfinite(all) ? __int_as_float(0x7FC00000)
                                    : (all > 0.0F ? (all * (1.0F / (6.0F * 448.0F))) : 0.0F);
    if (tid == 0) { row_scales[token] = rs; }
    const float divisor = (rs > 0.0F && isfinite(rs)) ? (1.0F / rs) : 0.0F;
#pragma unroll
    for (int iter = 0; iter < kMaxGroups; ++iter) {
        const int base_group = iter * Threads + (tid & ~31);
        const bool active    = kWarpRowAligned ? (kExactGroups || base_group < kGroupsPerRow)
                                               : (kExactGroups || (tid + iter * Threads) < kGroupsPerRow);
        if (active) {
            const int group = kWarpRowAligned ? (base_group + (lane >> 1) + ((lane & 1) ? 16 : 0))
                                              : (tid + iter * Threads);
            Nvfp4QuantizedK16 terms[Terms];
            if constexpr (kCacheGroups) {
                quantize_nvfp4_terms_k16_packed<Terms, true, false>(cached_p0[iter], cached_p1[iter],
                                                                    divisor, terms);
            } else if constexpr (kWarpRowAligned) {
                uint4 p0{};
                uint4 p1{};
                load_nvfp4_warp_coalesced_k16(row_in + base_group * 16, lane, p0, p1);
                quantize_nvfp4_terms_k16_packed<Terms, true, Rht16>(p0, p1, divisor, terms);
            } else {
                quantize_nvfp4_terms_k16<Terms, true, Rht16>(row_in + group * 16, divisor, terms);
            }
            const std::int64_t code_offset =
                static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
            std::int64_t scale_offset = static_cast<std::int64_t>(token) * kGroupsPerRow + group;
            if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
                scale_offset = nvfp4_tiled_scale_offset<Geometry, Layout>(token, group);
            }
#pragma unroll
            for (int term = 0; term < Terms; ++term) {
                store_vec(codes + term * code_plane + code_offset,
                          make_uint2(terms[term].codes_lo, terms[term].codes_hi));
                store_nvfp4_scale_quad<kWarpRowAligned>(scales + term * scale_plane, scale_offset,
                                                        terms[term].scale, tid);
            }
        }
    }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1024 / Threads) void nvfp4_rht16_bf16_kernel(
    const __nv_bfloat16* __restrict__ input, __nv_bfloat16* __restrict__ output,
    std::int64_t groups) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= groups) { return; }
    const std::int64_t offset = idx * 16;
    uint4 p0                  = load_vec<uint4>(input + offset);
    uint4 p1                  = load_vec<uint4>(input + offset + 8);
    rht16_bf16_packed(p0, p1);
    store_vec(output + offset, p0);
    store_vec(output + offset + 8, p1);
}

} // namespace infernix::ops::detail
