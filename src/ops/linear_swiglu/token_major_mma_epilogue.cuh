#pragma once

#include "ops/common/math.cuh"
#include "ops/linear/common/vector_output.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_layout.h"

#include <cstdint>

namespace infernix::ops::detail {
// Matching gate/up fragments belong to the same warp. The persistent weight
// planes are unchanged; only the CTA's logical load rows are reordered.
template <class Schedule>
struct SwiGluTokenMajorMmaRows {
    static_assert(Schedule::kWarpRows % 16 == 0);
    static constexpr bool kPaired          = true;
    static constexpr bool kWarpPaired      = true;
    static constexpr bool kContiguous      = false;
    static constexpr bool kContiguousPairs = true;

    __device__ __forceinline__ int weight_row(int begin, int local_row, int rows) const {
        constexpr int half_warp = Schedule::kWarpRows / 2;
        const int warp          = local_row / Schedule::kWarpRows;
        const int within        = local_row % Schedule::kWarpRows;
        return begin + warp * half_warp + within % half_warp + (within >= half_warp ? rows / 2 : 0);
    }
};

// The TMA schedules' producer threads, which take no part in the epilogue.
template <class S>
struct SwiGluProducerThreads {
    static constexpr int value = 0;
};
template <class S>
    requires requires { S::kProducerThreads; }
struct SwiGluProducerThreads<S> {
    static constexpr int value = S::kProducerThreads;
};

// The staged product of a gate and an up value, before its rounding to BF16, and whether
// a plane's codes are encoded with the reciprocal quotient.
struct SwiGluProduct {
    static constexpr bool kReciprocalCodes = false;
    __device__ __forceinline__ static float value(float gate, float up) { return silu(gate) * up; }
};

struct SwiGluTokenMajorMmaEpilogue {
    __device__ __forceinline__ float apply_pair(int, int, float gate, float up) const {
        return silu(gate) * up;
    }

    template <class Schedule>
    static constexpr int kSharedBytes = Schedule::kBlockTokens * (Schedule::kBlockRows / 2 + 8) * 2;

    template <class S>
    static constexpr int kProducers = SwiGluProducerThreads<S>::value;

    template <class S>
    __device__ __forceinline__ static void synchronize() {
        constexpr int producers = kProducers<S>;
        if constexpr (producers)
            asm volatile("bar.sync 1, %0;" ::"r"(S::kThreads - producers) : "memory");
        else
            __syncthreads();
    }

    // Writes Product(gate, up) of the tile, rounded to BF16, to `scratch` as [token][row]
    // with a row stride of kBlockRows / 2 + 8 elements, and synchronizes the consumer threads.
    template <class S, class Product = SwiGluProduct>
    __device__ __forceinline__ static void stage(unsigned char* scratch,
                                                 float (&acc)[S::kMmaTokens][S::kMmaRows][4]) {
        static_assert(S::kMmaRows % 2 == 0);
        constexpr int stride         = S::kBlockRows / 2 + 8;
        constexpr int gate_fragments = S::kMmaRows / 2;
        const int tid = static_cast<int>(threadIdx.x) - kProducers<S>, warp = tid >> 5, lane = tid & 31;
        const int wt = warp / S::kWarpsRows, wr = warp % S::kWarpsRows;
        auto* final_tile = reinterpret_cast<__nv_bfloat16*>(scratch);
        synchronize<S>();
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
#pragma unroll
            for (int mr = 0; mr < gate_fragments; ++mr) {
                const int row    = wr * (S::kWarpRows / 2) + mr * 8 + 2 * (lane & 3);
                const auto& gate = acc[mt][mr];
                const auto& up   = acc[mt][mr + gate_fragments];
                *reinterpret_cast<__nv_bfloat162*>(final_tile + token * stride + row) =
                    __floats2bfloat162_rn(Product::value(gate[0], up[0]), Product::value(gate[1], up[1]));
                *reinterpret_cast<__nv_bfloat162*>(final_tile + (token + 8) * stride + row) =
                    __floats2bfloat162_rn(Product::value(gate[2], up[2]), Product::value(gate[3], up[3]));
            }
        }
        synchronize<S>();
    }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int, int token_end) const {
        constexpr int rows    = S::kBlockRows / 2;
        constexpr int stride  = rows + 8;
        constexpr int threads = S::kThreads - kProducers<S>;
        const int tid         = static_cast<int>(threadIdx.x) - kProducers<S>;
        stage<S>(scratch, acc);
        const auto* final_tile = reinterpret_cast<const __nv_bfloat16*>(scratch);
        for (int item = tid; item < S::kBlockTokens * (rows / 8); item += threads) {
            const int token = item / (rows / 8), row = (item % (rows / 8)) * 8;
            if (Full || token_begin + token < token_end)
                linear_store_bf16_vector(output, row_begin + row, token_begin + token,
                                         load_vec<uint4>(final_tile + token * stride + row));
        }
    }
};

// The fused dense MLP: the gate/up TMA epilogue stages the rounded BF16 product in shared
// memory and encodes each 16-row group directly as the down projection's A4 activation plane
// (row-major codes, tiled scales when the down route is TMA). No BF16 product reaches memory.
template <int Terms, Nvfp4ScaleLayout Layout = Nvfp4ScaleLayout::RowMajor,
          class Product = SwiGluProduct>
struct SwiGluA4PlanesEpilogue : SwiGluTokenMajorMmaEpilogue {
    std::uint8_t* codes;
    std::uint8_t* scales;
    std::int64_t code_plane;
    std::int64_t scale_plane;
    float input_scale_divisor;
    int down_input_rows; // the product's rows (the down projection's K)

    __device__ __forceinline__ std::int64_t code_offset(int column, int group) const {
        return static_cast<std::int64_t>(column) * (down_input_rows / 2) + group * 8;
    }

    __device__ __forceinline__ std::int64_t scale_offset(int column, int group, int groups_per_row) const {
        if constexpr (Layout == Nvfp4ScaleLayout::RowMajor) {
            return static_cast<std::int64_t>(column) * groups_per_row + group;
        } else {
            constexpr int kTileTokens = kNvfp4ScaleTileTokens<Layout>;
            const int token_tile = column / kTileTokens, group_tile = group / kNvfp4ScaleTileGroups;
            const std::int64_t tile = static_cast<std::int64_t>(token_tile) * (groups_per_row / kNvfp4ScaleTileGroups) + group_tile;
            return tile * kTileTokens * kNvfp4ScaleTileGroups +
                   static_cast<std::int64_t>(column - token_tile * kTileTokens) * kNvfp4ScaleTileGroups +
                   (group - group_tile * kNvfp4ScaleTileGroups);
        }
    }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                int token_begin, int, int token_end) const {
        constexpr int rows    = S::kBlockRows / 2;
        constexpr int stride  = rows + 8;
        constexpr int threads = S::kThreads - kProducers<S>;
        static_assert(rows % 16 == 0 && (stride * 2) % 16 == 0);
        static_assert(threads % 32 == 0);
        static_assert(Layout == Nvfp4ScaleLayout::RowMajor || S::kBlockTokens % kNvfp4ScaleTileTokens<Layout> == 0,
                      "a tiled plane's padding is written by the CTA whose token tile holds it");
        stage<S, Product>(scratch, acc);
        const auto* final_tile = reinterpret_cast<const __nv_bfloat16*>(scratch);
        const int tid           = static_cast<int>(threadIdx.x) - kProducers<S>;
        const int groups_per_row = down_input_rows / 16;
        for (int item = tid; item < S::kBlockTokens * (rows / 16); item += threads) {
            const int token = item / (rows / 16), local = (item % (rows / 16)) * 16;
            const int column = token_begin + token;
            const int group  = (row_begin + local) / 16;
            if (!Full && column >= token_end) {
                if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
                    const std::int64_t scale_at = scale_offset(column, group, groups_per_row);
#pragma unroll
                    for (int term = 0; term < Terms; ++term) { scales[term * scale_plane + scale_at] = 0; }
                }
                continue;
            }
            Nvfp4QuantizedK16 group_codes[Terms];
            quantize_nvfp4_terms_k16<Terms, Product::kReciprocalCodes>(
                final_tile + token * stride + local, input_scale_divisor, group_codes);
            const std::int64_t code_at  = code_offset(column, group);
            const std::int64_t scale_at = scale_offset(column, group, groups_per_row);
#pragma unroll
            for (int term = 0; term < Terms; ++term) {
                store_vec(codes + term * code_plane + code_at,
                          make_uint2(group_codes[term].codes_lo, group_codes[term].codes_hi));
                scales[term * scale_plane + scale_at] = group_codes[term].scale;
            }
        }
    }
};
} // namespace infernix::ops::detail
