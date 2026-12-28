// Routed experts of latent_moe (include/infernix/ops/latent_moe.h).
//
// One 144-byte unit of an `nvfp4_expert_rg16_v1` record is 16 rows x 16 K, exactly the A operand of
// one m16n8k16 MMA. Every kernel here gives a warp one row group and walks its units in K order in one
// FP32 chain, so a (row, column) result is the same hardware dot-product chain on every route.
//
// Narrow route: an expert with at most 8 columns; one B operand holds all of them, so the weights are
// read once. Wide route: tiles of up to 128 columns of one expert share each decoded A operand.
// Wide calls run in passes over windows of kPassRows routed entries, so the h rows a pass writes are
// still in the 24 MiB L2 when its down kernel reads them.
#include "infernix/ops/latent_moe.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16    = __nv_bfloat16;
using Experts = offloaded_moe::ExpertGeometry<1536, 1536>;
static_assert(Experts::kRecordBytes == 3981312);

constexpr int kUnitBytes = static_cast<int>(offloaded_moe::kUnitBytes); // 144
constexpr int kWidth     = Experts::kHidden;                            // H == I: both halves have K = 1536
static_assert(Experts::kIntermediate == kWidth);
constexpr int kUnits         = kWidth / 16; // units per row group
constexpr int kThreads       = 256;
constexpr int kWarps         = kThreads / 32;
constexpr int kNarrowColumns = 8;
constexpr int kTileOctets    = 16;
constexpr int kTileColumns   = 8 * kTileOctets;
constexpr int kPassRows      = 4096;                     // routed entries whose first position starts in one pass
constexpr int kPassCapacity  = kPassRows + kTileColumns; // h rows of a pass

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("latent_experts: ") + message); }
}

// Columns [first, first + n) of the dispatch's entry list, all routed to `expert`.
struct Tile {
    std::int32_t expert, first, n;
};

struct Plan {
    Tile* narrow;               // [max_narrow]
    Tile* wide;                 // [max_wide]
    std::int32_t* narrow_begin; // [passes + 1]
    std::int32_t* wide_begin;   // [passes + 1]
};

struct Call {
    const bf16* z;                // [T][H]
    const std::int32_t* ids;      // [T][k]
    const std::int32_t* entries;  // [k T] t * k + slot, grouped by expert; null for one column (identity)
    const std::int32_t* offsets;  // [E + 1]
    const std::int32_t* jobs;     // [E]
    const std::int32_t* job_count;
    Plan plan;                    // null lists: calls of at most kNarrowColumns columns
    const std::uint8_t* records;
    const float* multipliers;
    std::uint64_t stride;
    __half* h;                    // [pass rows][I]
    bf16* y;                      // [k T][H]
    float limit;
    int top_k;
};

struct GateUp {
    static constexpr bool kDown = false;
    static constexpr int kRowGroups = Experts::kGateUpRowGroups; // 192
    static constexpr std::size_t kOffset = 0;
};
struct Down {
    static constexpr bool kDown = true;
    static constexpr int kRowGroups = Experts::kDownRowGroups; // 96
    static constexpr std::size_t kOffset = Experts::kGateUpBytes;
};

__device__ __forceinline__ int entry_at(const Call& call, int position) {
    return call.entries != nullptr ? call.entries[position] : position;
}

// The K = 1536 input row of position p: its column of z, or its h row (16-bit elements either way).
template <class Half> __device__ __forceinline__ const uint4* input_row(const Call& call, int p, int h_base) {
    if constexpr (Half::kDown) {
        return reinterpret_cast<const uint4*>(call.h + static_cast<std::int64_t>(p - h_base) * kWidth);
    } else {
        return reinterpret_cast<const uint4*>(call.z + static_cast<std::int64_t>(entry_at(call, p) / call.top_k) * kWidth);
    }
}

__device__ __forceinline__ unsigned bf16_pair(__half2 v) {
    const float2 f = __half22float2(v);
    union {
        __nv_bfloat162 pair;
        unsigned bits;
    } out;
    out.pair = __floats2bfloat162_rn(f.x, f.y);
    return out.bits;
}

// The A operand of a unit in shared memory. E2M1 times a finite E4M3 scale has at most six significant
// bits and an exponent in [-10, 11], so the FP16 product and its BF16 form are exact.
template <class Half> __device__ __forceinline__ void load_a(const std::uint8_t* unit, int lane, unsigned (&a)[4]) {
    const int i = lane >> 2, q = lane & 3;
    const auto* codes = reinterpret_cast<const std::uint16_t*>(unit + 32 * (q >> 1) + 4 * i + 2 * (q & 1));
    const unsigned v  = static_cast<unsigned>(codes[0]) | (static_cast<unsigned>(codes[32]) << 16);
    const unsigned lo = v & 0x0F0F0F0FU, hi = (v >> 4) & 0x0F0F0F0FU;
    const unsigned packed = __byte_perm(lo | (lo >> 4), hi | (hi >> 4), 0x6240); // bytes: a0, a1, a2, a3
    const std::uint16_t scales =
        static_cast<std::uint16_t>(unit[128 + i] | (static_cast<unsigned>(unit[136 + i]) << 8));
    unsigned both, h[4];
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(scales));
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(packed));
    const unsigned s[2] = {__byte_perm(both, both, 0x1010), __byte_perm(both, both, 0x3232)};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 w = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), *reinterpret_cast<const __half2*>(&s[j & 1]));
        a[j] = Half::kDown ? *reinterpret_cast<const unsigned*>(&w) : bf16_pair(w);
    }
}

// Input rows are staged `Stride` bytes apart, 16 more than their length, so the eight 16-byte pieces
// one B operand reads fall in distinct banks.
template <class Half, int Stride>
__device__ __forceinline__ void multiply(const std::uint8_t* xs, int octet, int unit, int lane, const unsigned (&a)[4],
                                         float (&acc)[4]) {
    const auto* b = reinterpret_cast<const unsigned*>(xs + (8 * octet + (lane >> 2)) * Stride + unit * 32 + 4 * (lane & 3));
    if constexpr (Half::kDown) {
        mma_f16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b[0], b[4]);
    } else {
        mma_bf16(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b[0], b[4]);
    }
}

// torch.clamp semantics: a NaN stays NaN.
__device__ __forceinline__ float clamp_max(float v, float limit) { return v > limit ? limit : v; }

// Writes the 16 rows x 8 columns a warp accumulated for columns [8 octet, 8 octet + 8) of the tile.
template <class Half>
__device__ __forceinline__ void store(const Call& call, const Tile& tile, int h_base, int rg, int octet, int lane,
                                      const float (&acc)[4]) {
    const int i = lane >> 2, q = lane & 3;
    const float* mult = call.multipliers + 3 * tile.expert;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = i + 8 * (j >> 1), column = 8 * octet + 2 * q + (j & 1), p = tile.first + column;
        if constexpr (Half::kDown) {
            if (column < tile.n) {
                call.y[static_cast<std::int64_t>(entry_at(call, p)) * kWidth + 16 * rg + row] =
                    __float2bfloat16_rn(acc[j] * mult[2]);
            }
        } else {
            // Rows interleave gate (even) and up (odd) rows of one intermediate element.
            const float mine = acc[j] * mult[row & 1], other = __shfl_xor_sync(0xFFFFFFFFU, mine, 4);
            if ((row & 1) == 0 && column < tile.n) {
                const float g = clamp_max(mine, call.limit), u = -clamp_max(-clamp_max(other, call.limit), call.limit);
                call.h[static_cast<std::int64_t>(p - h_base) * kWidth + 8 * rg + (row >> 1)] =
                    __float2half_rn(g / (1.0F + __expf(-g)) * u);
            }
        }
    }
}

// ---------------------------------------------------------------------------------- narrow route

constexpr int kNarrowChunk    = 16; // units a warp stages at a time (2,304 bytes)
constexpr int kNarrowChunks   = kUnits / kNarrowChunk;
constexpr int kNarrowStages   = 3;
constexpr int kNarrowRowBytes = kWidth * 2 + 16;

// The job a CTA row serves, or n == 0.
__device__ __forceinline__ Tile narrow_tile(const Call& call, int index, int pass) {
    if (call.plan.narrow != nullptr) {
        const int at = call.plan.narrow_begin[pass] + index;
        return at < call.plan.narrow_begin[pass + 1] ? call.plan.narrow[at] : Tile{0, 0, 0};
    }
    if (call.entries == nullptr) { return {call.ids[index], index, 1}; }
    if (index >= *call.job_count) { return {0, 0, 0}; }
    const int e = call.jobs[index], first = call.offsets[e];
    return {e, first, call.offsets[e + 1] - first};
}

template <class Half>
__global__ void __launch_bounds__(kThreads, 2) narrow_kernel(Call call, int pass) {
    __shared__ __align__(16) std::uint8_t weights[kWarps][kNarrowStages][kNarrowChunk * kUnitBytes];
    __shared__ __align__(16) std::uint8_t inputs[kNarrowColumns * kNarrowRowBytes];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Once every gate/up CTA is resident the down CTAs of a captured call may take the SMs it frees:
    // the routing is complete then, so they stage their weights before waiting for h.
    if constexpr (!Half::kDown) {
        pdl::wait_for_dependencies();
        pdl::trigger_dependents();
    }
    const Tile tile = narrow_tile(call, blockIdx.y, pass);
    if (tile.n == 0) {
        pdl::wait_for_dependencies();
        return;
    }
    const int rg = blockIdx.x * kWarps + warp;
    const std::uint8_t* source =
        call.records + tile.expert * call.stride + Half::kOffset + static_cast<std::size_t>(rg) * kUnits * kUnitBytes;
    const auto stage = [&](int chunk) {
#pragma unroll
        for (int piece = lane; piece < kNarrowChunk * kUnitBytes / 16; piece += 32) {
            cp_async<16, Cache::cg>(weights[warp][chunk % kNarrowStages] + 16 * piece,
                                    source + chunk * kNarrowChunk * kUnitBytes + 16 * piece);
        }
        cp_commit();
    };
#pragma unroll
    for (int chunk = 0; chunk < kNarrowStages; ++chunk) { stage(chunk); }
    if constexpr (Half::kDown) { pdl::wait_for_dependencies(); }
    const int h_base = pass * kPassRows;
    for (int at = threadIdx.x; at < tile.n * (kWidth / 8); at += kThreads) {
        const int column = at / (kWidth / 8), piece = at % (kWidth / 8);
        *reinterpret_cast<uint4*>(inputs + column * kNarrowRowBytes + 16 * piece) =
            input_row<Half>(call, tile.first + column, h_base)[piece];
    }
    __syncthreads();
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int chunk = 0; chunk < kNarrowChunks; ++chunk) {
        constexpr int kLast = kNarrowChunks - 1;
        if (kLast - chunk >= kNarrowStages - 1) {
            cp_wait<kNarrowStages - 1>();
        } else if (kLast - chunk == 1) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        for (int u = 0; u < kNarrowChunk; ++u) {
            unsigned a[4];
            load_a<Half>(weights[warp][chunk % kNarrowStages] + u * kUnitBytes, lane, a);
            multiply<Half, kNarrowRowBytes>(inputs, 0, chunk * kNarrowChunk + u, lane, a, acc);
        }
        if (chunk + kNarrowStages < kNarrowChunks) {
            __syncwarp(); // every lane has read the stage that is written again
            stage(chunk + kNarrowStages);
        }
    }
    store<Half>(call, tile, h_base, rg, 0, lane, acc);
}

// ------------------------------------------------------------------------------------ wide route

constexpr int kWideChunk    = 4; // units (64 K) staged at a time; larger chunks are slower at every width
constexpr int kWideChunks   = kUnits / kWideChunk;
constexpr int kWideRowBytes = kWideChunk * 32 + 16;

template <class Half>
__global__ void __launch_bounds__(kThreads, 2) wide_kernel(Call call, int pass) {
    __shared__ __align__(16) std::uint8_t weights[2][kWarps][kWideChunk * kUnitBytes];
    __shared__ __align__(16) std::uint8_t inputs[2][kTileColumns * kWideRowBytes];
    pdl::wait_for_dependencies();
    const int at = call.plan.wide_begin[pass] + static_cast<int>(blockIdx.y);
    if (at >= call.plan.wide_begin[pass + 1]) { return; }
    const Tile tile = call.plan.wide[at];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h_base = pass * kPassRows;
    const int rg = blockIdx.x * kWarps + warp;
    const std::uint8_t* source =
        call.records + tile.expert * call.stride + Half::kOffset + static_cast<std::size_t>(rg) * kUnits * kUnitBytes;
    // Thread t stages 16-byte piece t % 16 of columns t / 16, t / 16 + 16, ... of a chunk.
    constexpr int kPieces = kWideChunk * 2, kOwn = kTileColumns * kPieces / kThreads;
    const int piece = threadIdx.x % kPieces, column0 = threadIdx.x / kPieces;
    const uint4* rows[kOwn];
#pragma unroll
    for (int c = 0; c < kOwn; ++c) {
        const int column = column0 + c * (kThreads / kPieces);
        rows[c] = column < tile.n ? input_row<Half>(call, tile.first + column, h_base) + piece : nullptr;
    }
    const auto stage = [&](int chunk) {
        const int slot = chunk & 1;
#pragma unroll
        for (int p = lane; p < kWideChunk * kUnitBytes / 16; p += 32) {
            cp_async<16, Cache::cg>(weights[slot][warp] + 16 * p, source + chunk * kWideChunk * kUnitBytes + 16 * p);
        }
#pragma unroll
        for (int c = 0; c < kOwn; ++c) {
            if (rows[c] != nullptr) {
                cp_async<16, Cache::cg>(inputs[slot] + (column0 + c * (kThreads / kPieces)) * kWideRowBytes + 16 * piece,
                                        rows[c] + chunk * kPieces);
            }
        }
        cp_commit();
    };
    float acc[kTileOctets][4];
#pragma unroll
    for (int o = 0; o < kTileOctets; ++o) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[o][j] = 0.0F; }
    }
    const auto run = [&]<int kOctets>() {
        stage(0);
        for (int chunk = 0; chunk < kWideChunks; ++chunk) {
            cp_wait<0>();
            __syncthreads(); // also: every warp is done with the other slot
            if (chunk + 1 < kWideChunks) { stage(chunk + 1); }
            const int slot = chunk & 1;
#pragma unroll
            for (int u = 0; u < kWideChunk; ++u) {
                unsigned a[4];
                load_a<Half>(weights[slot][warp] + u * kUnitBytes, lane, a);
#pragma unroll
                for (int o = 0; o < kOctets; ++o) { multiply<Half, kWideRowBytes>(inputs[slot], o, u, lane, a, acc[o]); }
            }
        }
#pragma unroll
        for (int o = 0; o < kOctets; ++o) { store<Half>(call, tile, h_base, rg, o, lane, acc[o]); }
    };
    // The octet count is fixed per tile: one loop per size keeps branches out of the multiply chain.
    if (tile.n <= kTileColumns / 4) { run.template operator()<kTileOctets / 4>(); }
    else if (tile.n <= kTileColumns / 2) { run.template operator()<kTileOctets / 2>(); }
    else if (tile.n <= kTileColumns * 3 / 4) { run.template operator()<kTileOctets * 3 / 4>(); }
    else { run.template operator()<kTileOctets>(); }
}

// ------------------------------------------------------------------------------------- planning

// Splits every expert's entries into tiles: one narrow tile for at most kNarrowColumns columns, else
// equal wide tiles of at most kTileColumns. Positions ascend, so a pass is a run of either list.
__global__ void plan_kernel(const std::int32_t* offsets, int experts, int passes, Plan plan) {
    __shared__ std::int32_t begin[1025];
    pdl::enter();
    for (int e = threadIdx.x; e <= experts; e += blockDim.x) { begin[e] = offsets[e]; }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    int narrow = 0, wide = 0, narrow_pass = 0, wide_pass = 0;
    for (int e = 0; e < experts; ++e) {
        const int first = begin[e], n = begin[e + 1] - first;
        if (n == 0) { continue; }
        if (n <= kNarrowColumns) {
            for (; narrow_pass <= first / kPassRows; ++narrow_pass) { plan.narrow_begin[narrow_pass] = narrow; }
            plan.narrow[narrow++] = {e, first, n};
            continue;
        }
        const int tiles = (n + kTileColumns - 1) / kTileColumns, size = n / tiles, extra = n % tiles;
        for (int i = 0, at = first; i < tiles; ++i) {
            const int columns = size + (i < extra ? 1 : 0);
            for (; wide_pass <= at / kPassRows; ++wide_pass) { plan.wide_begin[wide_pass] = wide; }
            plan.wide[wide++] = {e, at, columns};
            at += columns;
        }
    }
    for (; narrow_pass <= passes; ++narrow_pass) { plan.narrow_begin[narrow_pass] = narrow; }
    for (; wide_pass <= passes; ++wide_pass) { plan.wide_begin[wide_pass] = wide; }
}

// out[:, t] = bf16(sum_slot w * y), in slot order. A thread owns 8 rows of one column.
__global__ void __launch_bounds__(kThreads)
    combine_kernel(const bf16* y, const float* weights, int top_k, int columns, bf16* out) {
    pdl::enter();
    constexpr int kPieces = kWidth / 8;
    for (std::int64_t at = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         at < static_cast<std::int64_t>(columns) * kPieces; at += static_cast<std::int64_t>(gridDim.x) * kThreads) {
        const int t = static_cast<int>(at / kPieces), piece = static_cast<int>(at % kPieces);
        const std::int64_t entry = static_cast<std::int64_t>(t) * top_k;
        float sum[8]             = {};
        for (int j = 0; j < top_k; ++j) {
            const uint4 v  = reinterpret_cast<const uint4*>(y + (entry + j) * kWidth)[piece];
            const float w  = weights[entry + j];
            const auto* b  = reinterpret_cast<const bf16*>(&v);
#pragma unroll
            for (int i = 0; i < 8; ++i) { sum[i] = fmaf(w, __bfloat162float(b[i]), sum[i]); }
        }
        uint4 v;
        auto* b = reinterpret_cast<bf16*>(&v);
#pragma unroll
        for (int i = 0; i < 8; ++i) { b[i] = __float2bfloat16_rn(sum[i]); }
        reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kWidth)[piece] = v;
    }
}

// ----------------------------------------------------------------------------------- host side

struct Sizes {
    int entries, passes, narrow, wide, narrow_pass, wide_pass;
    std::size_t h_rows;
};

Sizes sizes_of(int experts, int top_k, int columns) {
    Sizes s{};
    s.entries = top_k * columns;
    if (columns <= kNarrowColumns) {
        s.passes = 1;
        s.narrow = s.narrow_pass = std::min(experts, s.entries);
        s.h_rows                 = static_cast<std::size_t>(s.entries);
        return s;
    }
    s.passes      = (s.entries + kPassRows - 1) / kPassRows;
    s.narrow      = std::min(experts, s.entries);
    s.wide        = std::min(s.entries / (kNarrowColumns + 1) + 1, experts + s.entries / kTileColumns + 1);
    s.narrow_pass = std::min(s.narrow, kPassRows);
    // The wide tiles whose first position lies in one window; a split expert's tiles hold over 32 columns.
    s.wide_pass = std::min({s.wide, kPassRows / (kNarrowColumns + 1) + 2, experts + kPassRows / (kTileColumns / 2) + 2});
    s.h_rows    = static_cast<std::size_t>(std::min(s.entries, kPassCapacity));
    return s;
}

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

struct Layout {
    std::size_t dispatch, narrow, wide, narrow_begin, wide_begin, h, y, total;
};

Layout layout_of(const Sizes& s, int experts) {
    Layout l{};
    std::size_t at  = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t offset = at;
        at += aligned(bytes);
        return offset;
    };
    l.dispatch     = take(moe_dispatch_bytes(experts, s.entries));
    l.narrow       = take(static_cast<std::size_t>(s.narrow) * sizeof(Tile));
    l.wide         = take(static_cast<std::size_t>(s.wide) * sizeof(Tile));
    l.narrow_begin = take(static_cast<std::size_t>(s.passes + 1) * sizeof(std::int32_t));
    l.wide_begin   = take(static_cast<std::size_t>(s.passes + 1) * sizeof(std::int32_t));
    l.h            = take(s.h_rows * kWidth * sizeof(__half));
    l.y            = take(static_cast<std::size_t>(s.entries) * kWidth * sizeof(bf16));
    l.total        = at;
    return l;
}

bool contiguous(const Tensor& t, DType dtype, int n0, int n1) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[0] == n0 && t.ne[1] == n1;
}

} // namespace

std::size_t latent_experts_workspace_bytes(std::int32_t experts, std::int32_t top_k, std::int32_t columns) {
    require(experts > 0 && experts <= 1024 && top_k > 0 && top_k <= experts && columns > 0, "sizes out of range");
    // A wider call can need less than a narrower one only through the pass window, which is monotone.
    return layout_of(sizes_of(experts, top_k, columns), experts).total;
}

void latent_experts(const Tensor& z, const Tensor& ids, const Tensor& weights, const LatentExpertBank& bank,
                    float limit, void* workspace, std::size_t workspace_bytes, Tensor& out, cudaStream_t stream) {
    const int columns = z.ne[1], top_k = ids.ne[0], experts = bank.experts;
    require(bank.hidden == kWidth && bank.intermediate == kWidth, "the registered geometry is 1536 x 1536");
    require(contiguous(z, DType::BF16, kWidth, columns) && contiguous(ids, DType::I32, top_k, columns) &&
                contiguous(weights, DType::FP32, top_k, columns) && contiguous(out, DType::BF16, kWidth, columns),
            "z and out must be contiguous BF16 [H, T], ids I32 and weights FP32 [k, T]");
    require(bank.records != nullptr && bank.multipliers != nullptr && bank.record_stride >= Experts::kRecordBytes &&
                bank.record_stride % 16 == 0,
            "invalid expert bank");
    const auto low_bits = reinterpret_cast<std::uintptr_t>(z.data) | reinterpret_cast<std::uintptr_t>(out.data) |
                          reinterpret_cast<std::uintptr_t>(bank.records) | reinterpret_cast<std::uintptr_t>(workspace);
    require(low_bits % 16 == 0, "z, out, records and workspace must be 16-byte aligned");
    // |h| <= limit^2 has to stay finite in FP16.
    require(limit > 0.0F && limit <= 128.0F, "the SwiGLU clamp must be in (0, 128]");
    require(workspace != nullptr && workspace_bytes >= latent_experts_workspace_bytes(experts, top_k, columns),
            "workspace is too small");

    const Sizes s     = sizes_of(experts, top_k, columns);
    const Layout l    = layout_of(s, experts);
    auto* base        = static_cast<std::uint8_t*>(workspace);
    const bool narrow = columns <= kNarrowColumns;

    Call call{};
    call.z           = static_cast<const bf16*>(z.data);
    call.ids         = static_cast<const std::int32_t*>(ids.data);
    call.records     = bank.records;
    call.multipliers = bank.multipliers;
    call.stride      = bank.record_stride;
    call.h           = reinterpret_cast<__half*>(base + l.h);
    call.y           = reinterpret_cast<bf16*>(base + l.y);
    call.limit       = limit;
    call.top_k       = top_k;
    if (columns > 1) {
        MoeDispatch dispatch = carve_moe_dispatch(base + l.dispatch, experts, s.entries);
        MoeRouting routing{};
        routing.ids = ids;
        moe_dispatch(routing, experts, dispatch, nullptr, stream);
        call.entries   = dispatch.entries;
        call.offsets   = dispatch.offsets;
        call.jobs      = dispatch.jobs;
        call.job_count = dispatch.job_count;
    }
    const auto grid = [](int rows, int per_cta, int tiles) { return dim3(rows / per_cta, tiles); };
    if (narrow) {
        CUDA_CHECK(pdl::launch_consumer({grid(GateUp::kRowGroups, kWarps, s.narrow), kThreads, 0, stream},
                                        narrow_kernel<GateUp>, call, 0));
        CUDA_CHECK(pdl::launch_consumer({grid(Down::kRowGroups, kWarps, s.narrow), kThreads, 0, stream},
                                        narrow_kernel<Down>, call, 0));
    } else {
        call.plan = {reinterpret_cast<Tile*>(base + l.narrow), reinterpret_cast<Tile*>(base + l.wide),
                     reinterpret_cast<std::int32_t*>(base + l.narrow_begin),
                     reinterpret_cast<std::int32_t*>(base + l.wide_begin)};
        CUDA_CHECK(pdl::launch_consumer({dim3(1), kThreads, 0, stream}, plan_kernel, call.offsets, experts, s.passes,
                                        call.plan));
        // Ordinary launches: the h rows are reused by the next pass.
        for (int pass = 0; pass < s.passes; ++pass) {
            wide_kernel<GateUp><<<grid(GateUp::kRowGroups, kWarps, s.wide_pass), kThreads, 0, stream>>>(call, pass);
            narrow_kernel<GateUp><<<grid(GateUp::kRowGroups, kWarps, s.narrow_pass), kThreads, 0, stream>>>(call, pass);
            wide_kernel<Down><<<grid(Down::kRowGroups, kWarps, s.wide_pass), kThreads, 0, stream>>>(call, pass);
            narrow_kernel<Down><<<grid(Down::kRowGroups, kWarps, s.narrow_pass), kThreads, 0, stream>>>(call, pass);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    const int combine_ctas = static_cast<int>(
        std::min<std::int64_t>((static_cast<std::int64_t>(columns) * (kWidth / 8) + kThreads - 1) / kThreads, 768));
    CUDA_CHECK(pdl::launch_consumer({dim3(combine_ctas), kThreads, 0, stream}, combine_kernel, call.y,
                                    static_cast<const float*>(weights.data), top_k, columns,
                                    static_cast<bf16*>(out.data)));
}

} // namespace infernix::ops
