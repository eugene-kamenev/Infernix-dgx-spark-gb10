// Width-independent expert router (include/infernix/ops/latent_moe.h).
//
// ops::sigmoid_router sums a score in 32 interleaved scalar chains up to 64 columns and in one tensor-core chain
// above, so the same column gets different low bits in a short and a long call. Here every score at every width is
// one m16n8k16 FP32 chain over K in stored order, with the gate as the A operand. The two routes differ only in
// how the chain is fed: the narrow one reads the gate once per 8 columns, the wide one shares it among 64.
#include "infernix/ops/latent_moe.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kMaxTopK       = 16;
constexpr int kMaxExperts    = 512;
constexpr int kChunkK        = 128; // K must be a multiple of this
constexpr int kNarrowLimit   = 64;  // columns; more take the wide route
constexpr int kNarrowColumns = 8;
constexpr int kNarrowWarps   = 2;
constexpr int kNarrowStages  = 3;
constexpr int kMaxK          = 4096;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("latent_router: ") + message); }
}

// One chain step: 16 gate rows x 8 columns x 16 K. Rows are `Stride` bytes apart in shared memory.
template <int GateStride, int XStride>
__device__ __forceinline__ void step(const std::uint8_t* gate, const std::uint8_t* x, int lane, float (&acc)[4]) {
    const int i = lane >> 2, q = lane & 3;
    const auto* a0 = reinterpret_cast<const unsigned*>(gate + i * GateStride + 4 * q);
    const auto* a1 = reinterpret_cast<const unsigned*>(gate + (i + 8) * GateStride + 4 * q);
    const auto* b  = reinterpret_cast<const unsigned*>(x + i * XStride + 4 * q);
    mma_bf16(acc[0], acc[1], acc[2], acc[3], a0[0], a1[0], a0[4], a1[4], b[0], b[4]);
}

__device__ __forceinline__ void store(float* scores, int experts, int columns, int row0, int column0, int lane,
                                      const float (&acc)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = row0 + (lane >> 2) + 8 * (j >> 1), t = column0 + 2 * (lane & 3) + (j & 1);
        if (t < columns) { scores[static_cast<std::int64_t>(t) * experts + e] = 1.0F / (1.0F + expf(-acc[j])); }
    }
}

// One warp per 16 experts; the block's x tile (8 columns) is staged whole.
__global__ void __launch_bounds__(32 * kNarrowWarps, 2)
    narrow_scores(const bf16* x, const bf16* gate, float* scores, int k, int experts, int columns) {
    constexpr int kRowBytes = 2 * kChunkK, kGateStride = kRowBytes + 16, kXStride = 2 * kMaxK + 16;
    __shared__ __align__(16) std::uint8_t gates[kNarrowWarps][kNarrowStages][16 * kGateStride];
    __shared__ __align__(16) std::uint8_t inputs[kNarrowColumns * kXStride];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, chunks = k / kChunkK;
    const int row0 = 16 * (static_cast<int>(blockIdx.x) * kNarrowWarps + warp), column0 = 8 * static_cast<int>(blockIdx.y);
    const bool active  = row0 < experts;
    const auto* source = reinterpret_cast<const std::uint8_t*>(gate + static_cast<std::int64_t>(row0) * k);
    const auto stage   = [&](int chunk) {
        if (active && chunk < chunks) {
#pragma unroll
            for (int p = lane; p < kRowBytes; p += 32) { // 16 rows x 16 pieces of 16 bytes
                const int row = p >> 4, piece = p & 15;
                cp_async<16, Cache::cg>(gates[warp][chunk % kNarrowStages] + row * kGateStride + 16 * piece,
                                        source + static_cast<std::int64_t>(row) * 2 * k + chunk * kRowBytes + 16 * piece);
            }
        }
        cp_commit(); // empty past the end: the wait distance stays constant
    };
#pragma unroll
    for (int chunk = 0; chunk < kNarrowStages - 1; ++chunk) { stage(chunk); }
    pdl::wait_for_dependencies(); // the gate is constant, x may still be in flight before this line
    const int pieces = k / 8, own = min(kNarrowColumns, columns - column0);
    for (int at = threadIdx.x; at < own * pieces; at += 32 * kNarrowWarps) {
        const int column = at / pieces, piece = at % pieces;
        *reinterpret_cast<uint4*>(inputs + column * kXStride + 16 * piece) =
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(column0 + column) * k)[piece];
    }
    __syncthreads();
    if (!active) { return; }
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int chunk = 0; chunk < chunks; ++chunk) {
        cp_wait<kNarrowStages - 2>();
        __syncwarp();
#pragma unroll
        for (int u = 0; u < kChunkK / 16; ++u) {
            step<kGateStride, kXStride>(gates[warp][chunk % kNarrowStages] + 32 * u, inputs + chunk * kRowBytes + 32 * u,
                                        lane, acc);
        }
        __syncwarp();
        stage(chunk + kNarrowStages - 1);
    }
    store(scores, experts, columns, row0, column0, lane, acc);
}

// 128 experts x 64 columns; a warp owns 16 experts and all the columns.
constexpr int kWideColumns = 64;
constexpr int kWideRows    = 128;
constexpr int kWideK       = 64;
__global__ void __launch_bounds__(256, 3)
    wide_scores(const bf16* x, const bf16* gate, float* scores, int k, int experts, int columns) {
    constexpr int kRowBytes = 2 * kWideK, kStride = kRowBytes + 16, kPieces = kRowBytes / 16;
    __shared__ __align__(16) std::uint8_t gates[2][kWideRows * kStride];
    __shared__ __align__(16) std::uint8_t inputs[2][kWideColumns * kStride];
    pdl::wait_for_dependencies();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, chunks = k / kWideK;
    const int row0 = static_cast<int>(blockIdx.x) * kWideRows, column0 = static_cast<int>(blockIdx.y) * kWideColumns;
    const int own  = min(kWideColumns, columns - column0);
    const auto copy = [&](std::uint8_t* to, const bf16* from, int rows, int chunk) {
        for (int p = threadIdx.x; p < rows * kPieces; p += 256) {
            const int row = p / kPieces, piece = p % kPieces;
            cp_async<16, Cache::cg>(to + row * kStride + 16 * piece,
                                    reinterpret_cast<const std::uint8_t*>(from + static_cast<std::int64_t>(row) * k) +
                                        chunk * kRowBytes + 16 * piece);
        }
    };
    const auto stage = [&](int chunk) {
        if (chunk < chunks) {
            copy(gates[chunk & 1], gate + static_cast<std::int64_t>(row0) * k, min(kWideRows, experts - row0), chunk);
            copy(inputs[chunk & 1], x + static_cast<std::int64_t>(column0) * k, own, chunk);
        }
        cp_commit();
    };
    float acc[kWideColumns / 8][4] = {};
    stage(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        cp_wait<0>();
        __syncthreads(); // also: every warp is done with the other slot
        stage(chunk + 1);
#pragma unroll
        for (int u = 0; u < kWideK / 16; ++u) {
#pragma unroll
            for (int o = 0; o < kWideColumns / 8; ++o) {
                step<kStride, kStride>(gates[chunk & 1] + 16 * warp * kStride + 32 * u,
                                       inputs[chunk & 1] + 8 * o * kStride + 32 * u, lane, acc[o]);
            }
        }
    }
    if (row0 + 16 * warp >= experts) { return; }
#pragma unroll
    for (int o = 0; o < kWideColumns / 8; ++o) { store(scores, experts, columns, row0 + 16 * warp, column0 + 8 * o, lane, acc[o]); }
}

// (value, id) order of the selection: larger selector first, then the lower id. id < 0 loses to anything.
__device__ __forceinline__ bool beats(float v, int id, float best, int best_id) {
    return id >= 0 && (best_id < 0 || v > best || (v == best && id < best_id));
}

// Each of 4 warps extracts the top k of 128 experts, then warp 0 merges the 4 k candidates.
__global__ void __launch_bounds__(128)
    select_kernel(const float* scores, const float* bias, std::int32_t* ids, float* weights, int experts, int top_k,
                  float scale) {
    __shared__ float values[4 * kMaxTopK];
    __shared__ std::int32_t candidates[4 * kMaxTopK];
    __shared__ std::int32_t picked[kMaxTopK];
    __shared__ float raw[kMaxTopK];
    pdl::wait_for_dependencies();
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* row = scores + static_cast<std::int64_t>(t) * experts;
    // Extracts the best of the block's live (value, id) pairs `count` times.
    const auto extract = [&](auto& value, auto& id, int pairs, int count, auto&& emit) {
        for (int j = 0; j < count; ++j) {
            float best  = 0.0F;
            int best_id = -1;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < pairs && beats(value[r], id[r], best, best_id)) { best = value[r], best_id = id[r]; }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float v = __shfl_xor_sync(0xFFFFFFFFU, best, offset);
                const int i   = __shfl_xor_sync(0xFFFFFFFFU, best_id, offset);
                if (beats(v, i, best, best_id)) { best = v, best_id = i; }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) { if (id[r] == best_id) { id[r] = -1; } }
            emit(j, best, best_id);
        }
    };
    float value[4];
    int id[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int e = 128 * warp + 32 * r + lane;
        id[r]       = e < experts ? e : -1;
        value[r]    = e < experts ? row[e] + bias[e] : 0.0F;
        // A NaN score still yields a valid id (and a NaN weight), never an out-of-range one.
        if (!(value[r] >= -3.402823466e38F)) { value[r] = -3.402823466e38F; }
    }
    extract(value, id, 4, top_k, [&](int j, float v, int e) {
        if (lane == 0) { values[warp * top_k + j] = v, candidates[warp * top_k + j] = e; }
    });
    __syncthreads();
    if (warp != 0) { return; }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c = lane + 32 * r;
        id[r]       = c < 4 * top_k ? candidates[c] : -1;
        value[r]    = c < 4 * top_k ? values[c] : 0.0F;
    }
    float sum = 0.0F;
    extract(value, id, 2, top_k, [&](int j, float, int e) {
        if (lane == 0) { const float score = row[e]; picked[j] = e, raw[j] = score, sum += score; }
    });
    if (lane == 0) {
        const float inverse = scale / (sum + 1e-20F); // as in the reference: scores that are all 0 weigh nothing
        for (int j = 0; j < top_k; ++j) {
            ids[static_cast<std::int64_t>(t) * top_k + j]     = picked[j];
            weights[static_cast<std::int64_t>(t) * top_k + j] = raw[j] * inverse;
        }
    }
}

bool contiguous(const Tensor& t, DType dtype, std::int64_t n0, std::int64_t n1) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[0] == n0 && t.ne[1] == n1;
}

} // namespace

void latent_router_scores(const Tensor& x, const Tensor& gate, Tensor& scores, cudaStream_t stream) {
    const std::int32_t k = x.ne[0], columns = x.ne[1], experts = gate.ne[1];
    require(columns > 0 && experts > 0 && experts <= kMaxExperts && experts % 16 == 0, "experts must be a multiple of 16, at most 512");
    require(k > 0 && k <= kMaxK && k % kChunkK == 0, "K must be a multiple of 128, at most 4096");
    require(contiguous(x, DType::BF16, k, columns) && contiguous(gate, DType::BF16, k, experts) &&
                contiguous(scores, DType::FP32, experts, columns),
            "x BF16 [K, T], gate BF16 [K, E] and scores FP32 [E, T] must be contiguous");
    require((reinterpret_cast<std::uintptr_t>(x.data) | reinterpret_cast<std::uintptr_t>(gate.data)) % 16 == 0,
            "x and gate must be 16-byte aligned");
    const bool narrow    = columns <= kNarrowLimit;
    const auto divide_up = [](int a, int b) { return static_cast<unsigned>((a + b - 1) / b); };
    const dim3 grid = narrow ? dim3(divide_up(experts, 16 * kNarrowWarps), divide_up(columns, kNarrowColumns))
                             : dim3(divide_up(experts, kWideRows), divide_up(columns, kWideColumns));
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(narrow ? 32 * kNarrowWarps : 256), 0, stream}, narrow ? narrow_scores : wide_scores,
                                    static_cast<const bf16*>(x.data), static_cast<const bf16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, columns));
}

void latent_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& ids, Tensor& weights,
                   float route_scale, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t columns = x.ne[1], experts = gate.ne[1], top_k = ids.ne[0];
    require(top_k > 0 && top_k <= kMaxTopK && top_k <= experts, "top_k must be in [1, 16]");
    require(contiguous(ids, DType::I32, top_k, columns) && contiguous(weights, DType::FP32, top_k, columns) &&
                bias.data != nullptr && bias.dtype == DType::FP32 && bias.ne[0] == experts,
            "bias FP32 [E], ids I32 and weights FP32 [k, T]");
    auto scope    = workspace.scope();
    Tensor scores = workspace.alloc(DType::FP32, {experts, columns});
    latent_router_scores(x, gate, scores, stream);
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(columns)), dim3(128), 0, stream}, select_kernel,
                                    static_cast<const float*>(scores.data), static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data), experts,
                                    top_k, route_scale));
}

} // namespace infernix::ops
