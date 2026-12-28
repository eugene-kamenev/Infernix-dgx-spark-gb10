#include "infernix/ops/ihc.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

// Two kernels per read. The accumulate kernel splits a column into kSlices slices of 256 features (one
// CTA each, all four streams), applies the pending update, and leaves the mixer's partial dot products
// and the partial Gram matrix of the streams. The collapse kernel sums them, forms the gates, and takes
// the input norm from the Gram matrix (|sum a_s R_s|^2 = a' G a), so the streams are read once from
// memory and once from cache. Every width uses the same slices, threads and orders, so a column has the
// same bits at every T.

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams  = 4;
constexpr int kHidden   = 3072;
constexpr int kWidth    = kStreams * kHidden;
constexpr int kThreads  = 64;
constexpr int kLanes    = 4;                          // features per thread
constexpr int kSlice    = kThreads * kLanes;          // features per CTA
constexpr int kSlices   = kHidden / kSlice;
constexpr int kPartials = kSlices * (kThreads / 32);  // one partial set per warp
constexpr int kDots     = 2 * kStreams;
constexpr int kGram     = kStreams * (kStreams + 1) / 2;
constexpr int kValues   = kDots + kGram;
constexpr int kTile     = 4;                          // columns per CTA at T > 1
// Columns above which the update's norm runs once per column in its own kernel instead of in every slice.
constexpr int kInlineNormMax = 16;
// Columns per slice of a wide batch, a multiple of kTile: 12.6 MB of residual, inside GB10's 24 MiB L2.
// Fastest of 64, 128, 256 and 512 at T = 2048 and 4096.
constexpr int kCacheTokens = 512;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("ihc: ") + message); }
}

__device__ __forceinline__ float2 unpack(std::uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000U));
}
__device__ __forceinline__ std::uint32_t pack(float lo, float hi) {
    const bf16 l = __float2bfloat16_rn(lo), h = __float2bfloat16_rn(hi);
    return static_cast<std::uint32_t>(__bfloat16_as_ushort(l)) | (static_cast<std::uint32_t>(__bfloat16_as_ushort(h)) << 16);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0F / (1.0F + __expf(-x)); }

// The update's inverse RMS for one column, by the block's 64 threads: the same reduction inline in every
// slice and in norm_kernel.
__device__ __forceinline__ float update_inv_rms(const bf16* y, const bf16* y2, float eps, float* scratch) {
    constexpr int kSteps = kHidden / (kThreads * 8);
    uint4 a[kSteps], b[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        const int at = i * kThreads + threadIdx.x;
        a[i]         = reinterpret_cast<const uint4*>(y)[at];
        if (y2) { b[i] = reinterpret_cast<const uint4*>(y2)[at]; }
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        const std::uint32_t wa[4]{a[i].x, a[i].y, a[i].z, a[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v = unpack(wa[j]);
            if (y2) {
                const std::uint32_t wb[4]{b[i].x, b[i].y, b[i].z, b[i].w};
                const float2 u = unpack(wb[j]);
                v.x += u.x;
                v.y += u.y;
            }
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
    if ((threadIdx.x & 31) == 0) { scratch[threadIdx.x >> 5] = sum; }
    __syncthreads();
    return rsqrtf((scratch[0] + scratch[1]) / static_cast<float>(kHidden) + eps);
}

__global__ __launch_bounds__(kThreads) void norm_kernel(const bf16* y, const bf16* y2, float eps, float* inv) {
    pdl::enter();
    __shared__ float scratch[2];
    const std::size_t t = blockIdx.x;
    const float k = update_inv_rms(y + t * kHidden, y2 ? y2 + t * kHidden : nullptr, eps, scratch);
    if (threadIdx.x == 0) { inv[t] = k; }
}

struct UpdateArgs {
    const bf16* y;
    const bf16* y2;                      // nullable
    const bf16* __restrict__ post_norm;
    const float* gains;
    const float* inv;                    // null: computed inline
    float eps;
};

// Sums 32 values over a warp by recursive halving: lane i returns the warp sum of value i. The addition
// tree is the one of a plain xor-shuffle reduction, whichever slot a value is in.
__device__ __forceinline__ float warp_sum32(float (&v)[32], int lane) {
#pragma unroll
    for (int half = 16; half > 0; half >>= 1) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float send = upper ? v[i] : v[i + half];
            const float keep = upper ? v[i + half] : v[i];
            v[i]             = keep + __shfl_xor_sync(0xFFFFFFFFU, send, half);
        }
    }
    return v[0];
}

// partial: [T][kPartials][kValues], the values being the dots (Dots of them) then the Gram entries.
template <int Tile, int Dots, bool Update>
__global__ __launch_bounds__(kThreads) void accumulate_kernel(bf16* residual, UpdateArgs update,
                                                              const float* __restrict__ fn, int tokens,
                                                              float* partial) {
    pdl::enter();
    __shared__ float scratch[Tile][2];
    const int slice = blockIdx.x % kSlices;
    const int t0    = blockIdx.x / kSlices * Tile;
    const int count = min(Tile, tokens - t0);
    const int d     = slice * kSlice + threadIdx.x * kLanes;

    uint2 r[Tile][kStreams];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            r[t][s] = make_uint2(0, 0);
            if (t < count) {
                r[t][s] = *reinterpret_cast<const uint2*>(residual + static_cast<std::size_t>(t0 + t) * kWidth + s * kHidden + d);
            }
        }
    }
    if constexpr (Update) {
        const uint2 wbits = *reinterpret_cast<const uint2*>(update.post_norm + d);
        const float2 w0 = unpack(wbits.x), w1 = unpack(wbits.y);
        for (int t = 0; t < count; ++t) {
            const std::size_t col = t0 + t;
            const bf16* y         = update.y + col * kHidden;
            const bf16* y2        = update.y2 ? update.y2 + col * kHidden : nullptr;
            const float inv       = update.inv ? update.inv[col] : update_inv_rms(y, y2, update.eps, scratch[t]);
            const uint2 a         = *reinterpret_cast<const uint2*>(y + d);
            float2 v0 = unpack(a.x), v1 = unpack(a.y);
            if (y2) {
                const uint2 b  = *reinterpret_cast<const uint2*>(y2 + d);
                const float2 u0 = unpack(b.x), u1 = unpack(b.y);
                v0.x += u0.x; v0.y += u0.y; v1.x += u1.x; v1.y += u1.y;
            }
            v0.x *= inv * w0.x; v0.y *= inv * w0.y; v1.x *= inv * w1.x; v1.y *= inv * w1.y;
            const float4 g = *reinterpret_cast<const float4*>(update.gains + col * kStreams);
            const float gs[kStreams]{g.x, g.y, g.z, g.w};
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const float2 h0 = unpack(r[t][s].x), h1 = unpack(r[t][s].y);
                r[t][s] = make_uint2(pack(fmaf(gs[s], v0.x, h0.x), fmaf(gs[s], v0.y, h0.y)),
                                     pack(fmaf(gs[s], v1.x, h1.x), fmaf(gs[s], v1.y, h1.y)));
                *reinterpret_cast<uint2*>(residual + col * kWidth + s * kHidden + d) = r[t][s];
            }
        }
    }
    if constexpr (Dots > 0) {
        constexpr int kSlots  = Tile * kValues;
        constexpr int kGroups = (kSlots + 31) / 32;
        float v[kGroups][32]  = {};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float4 f[Dots];
#pragma unroll
            for (int i = 0; i < Dots; ++i) {
                f[i] = *reinterpret_cast<const float4*>(fn + static_cast<std::size_t>(i) * kWidth + s * kHidden + d);
            }
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float2 h0 = unpack(r[t][s].x), h1 = unpack(r[t][s].y);
#pragma unroll
                for (int i = 0; i < Dots; ++i) {
                    float& acc = v[(t * kValues + i) / 32][(t * kValues + i) % 32];
                    acc = fmaf(f[i].x, h0.x, acc);
                    acc = fmaf(f[i].y, h0.y, acc);
                    acc = fmaf(f[i].z, h1.x, acc);
                    acc = fmaf(f[i].w, h1.y, acc);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            int slot = t * kValues + kDots;
#pragma unroll
            for (int a = 0; a < kStreams; ++a) {
                const float2 a0 = unpack(r[t][a].x), a1 = unpack(r[t][a].y);
#pragma unroll
                for (int b = a; b < kStreams; ++b, ++slot) {
                    const float2 b0 = unpack(r[t][b].x), b1 = unpack(r[t][b].y);
                    v[slot / 32][slot % 32] = fmaf(a1.y, b1.y, fmaf(a1.x, b1.x, fmaf(a0.y, b0.y, a0.x * b0.x)));
                }
            }
        }
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const float sum = warp_sum32(v[g], lane);
            const int slot = g * 32 + lane, t = slot / kValues;
            if (slot < kSlots && t < count) {
                partial[(static_cast<std::size_t>(t0 + t) * kPartials + slice * 2 + warp) * kValues + slot % kValues] = sum;
            }
        }
    }
}

struct GateArgs {
    const float* __restrict__ base;
    const float* __restrict__ scale;
    float mixer_eps, norm_eps, gate_eps, magnitude;
};

constexpr int kCollapseThreads = 128;
constexpr int kCollapseBlocks  = kHidden / (kCollapseThreads * 8);

template <bool Gains>
__global__ __launch_bounds__(kCollapseThreads) void collapse_kernel(const bf16* residual, const float* partial,
                                                                    GateArgs args, const bf16* __restrict__ norm,
                                                                    bf16* x, float* gains) {
    pdl::enter();
    __shared__ float total[kValues];
    __shared__ float gate[kStreams + 1]; // a[s], then the input norm's inverse RMS
    const int part      = blockIdx.x % kCollapseBlocks;
    const std::size_t t = blockIdx.x / kCollapseBlocks;
    if (threadIdx.x < kValues) {
        const float* p = partial + t * kPartials * kValues + threadIdx.x;
        float v[kPartials];
#pragma unroll
        for (int i = 0; i < kPartials; ++i) { v[i] = p[i * kValues]; }
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kPartials; ++i) { sum += v[i]; }
        total[threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float* gram = total + kDots;
        // Row a of the packed upper triangle starts at its diagonal entry.
        const float squares = gram[0] + gram[4] + gram[7] + gram[9];
        const float k       = rsqrtf(squares / static_cast<float>(kWidth) + args.mixer_eps);
        float a[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            a[s]    = sigmoid(fmaf(total[s] * k, args.scale[0], args.base[s])) + args.gate_eps;
            gate[s] = a[s];
            if (Gains && part == 0) {
                gains[t * kStreams + s] =
                    fmaf(args.magnitude,
                         sigmoid(fmaf(total[kStreams + s] * k, args.scale[1], args.base[kStreams + s])), args.gate_eps);
            }
        }
        float square = 0.0F;
        int at       = 0;
#pragma unroll
        for (int i = 0; i < kStreams; ++i) {
#pragma unroll
            for (int j = i; j < kStreams; ++j, ++at) { square += (i == j ? 1.0F : 2.0F) * a[i] * a[j] * gram[at]; }
        }
        gate[kStreams] = rsqrtf(fmaxf(square, 0.0F) / static_cast<float>(kHidden) + args.norm_eps);
    }
    __syncthreads();
    const int at = part * kCollapseThreads + threadIdx.x;
    const uint4 w = reinterpret_cast<const uint4*>(norm)[at];
    uint4 r[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        r[s] = reinterpret_cast<const uint4*>(residual + t * kWidth + s * kHidden)[at];
    }
    const std::uint32_t wv[4]{w.x, w.y, w.z, w.w};
    std::uint32_t out[4];
    const float inv = gate[kStreams];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 u = make_float2(0.0F, 0.0F);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float2 h = unpack(j == 0 ? r[s].x : j == 1 ? r[s].y : j == 2 ? r[s].z : r[s].w);
            u.x            = fmaf(gate[s], h.x, u.x);
            u.y            = fmaf(gate[s], h.y, u.y);
        }
        const float2 n = unpack(wv[j]);
        out[j]         = pack(u.x * inv * n.x, u.y * inv * n.y);
    }
    reinterpret_cast<uint4*>(x + t * kHidden)[at] = make_uint4(out[0], out[1], out[2], out[3]);
}

void check(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1, const char* name) {
    require(tensor.data != nullptr && tensor.dtype == dtype && tensor.is_contiguous() && tensor.ne[0] == n0 &&
                tensor.ne[1] == n1 && tensor.ne[2] == 1 && tensor.ne[3] == 1 &&
                reinterpret_cast<std::uintptr_t>(tensor.data) % 16 == 0,
            name);
}

int check_residual(const Tensor& residual) {
    const int tokens = residual.ne[1];
    require(tokens > 0, "T must be positive");
    check(residual, DType::BF16, kWidth, tokens, "residual must be contiguous BF16 [4*3072, T]");
    return tokens;
}

UpdateArgs prepare_update(const IhcUpdate& update, const IhcParams& params, int tokens, float* inv, cudaStream_t stream) {
    require(update.output && update.post_norm && update.gains, "an update needs its output, post_norm and gains");
    check(*update.output, DType::BF16, kHidden, tokens, "update output must be contiguous BF16 [3072, T]");
    if (update.addend) check(*update.addend, DType::BF16, kHidden, tokens, "update addend must be contiguous BF16 [3072, T]");
    check(*update.post_norm, DType::BF16, kHidden, 1, "post_norm must be BF16 [3072]");
    check(*update.gains, DType::FP32, kStreams, tokens, "update gains must be FP32 [4, T]");
    UpdateArgs args{static_cast<const bf16*>(update.output->data),
                    update.addend ? static_cast<const bf16*>(update.addend->data) : nullptr,
                    static_cast<const bf16*>(update.post_norm->data), static_cast<const float*>(update.gains->data),
                    nullptr, params.norm_eps};
    if (tokens > kInlineNormMax) {
        CUDA_CHECK(pdl::launch_consumer({dim3(tokens), dim3(kThreads), 0, stream}, norm_kernel, args.y, args.y2,
                                        params.norm_eps, inv));
        args.inv = inv;
    }
    return args;
}

template <int Dots, bool Update>
void launch_accumulate(bf16* residual, const UpdateArgs& update, const float* fn, int tokens, float* partial,
                       cudaStream_t stream) {
    if (tokens == 1) {
        CUDA_CHECK(pdl::launch_consumer({dim3(kSlices), dim3(kThreads), 0, stream}, accumulate_kernel<1, Dots, Update>,
                                        residual, update, fn, tokens, partial));
    } else {
        const int blocks = (tokens + kTile - 1) / kTile * kSlices;
        CUDA_CHECK(pdl::launch_consumer({dim3(blocks), dim3(kThreads), 0, stream}, accumulate_kernel<kTile, Dots, Update>,
                                        residual, update, fn, tokens, partial));
    }
}

template <int Dots>
void read(Tensor& residual, const IhcUpdate* update, const IhcMixer& mixer, const Tensor& norm, const IhcParams& params,
          Tensor& x, Tensor* gains, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr bool kGains = Dots == kDots;
    const int tokens      = check_residual(residual);
    check(mixer.fn, DType::FP32, kWidth, Dots, "mixer fn must be contiguous FP32 [4*3072, 8] (or [4*3072, 4] to collapse)");
    check(mixer.base, DType::FP32, Dots, 1, "mixer base must be FP32 [8] (or [4] to collapse)");
    check(mixer.scale, DType::FP32, kGains ? 2 : 1, 1, "mixer scale must be FP32 [2] (or [1] to collapse)");
    check(norm, DType::BF16, kHidden, 1, "norm must be BF16 [3072]");
    check(x, DType::BF16, kHidden, tokens, "x must be contiguous BF16 [3072, T]");
    require(params.mixer_eps > 0 && params.norm_eps > 0, "eps must be positive");
    if (gains) {
        check(*gains, DType::FP32, kStreams, tokens, "gains must be FP32 [4, T]");
    }
    auto scope     = workspace.scope();
    float* partial = static_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(tokens) * kPartials * kValues * sizeof(float)).data);
    float* inv    = static_cast<float*>(workspace.alloc_bytes(static_cast<std::size_t>(tokens) * sizeof(float)).data);
    const auto* f = static_cast<const float*>(mixer.fn.data);
    const UpdateArgs all = update ? prepare_update(*update, params, tokens, inv, stream) : UpdateArgs{};
    const GateArgs gate{static_cast<const float*>(mixer.base.data), static_cast<const float*>(mixer.scale.data),
                        params.mixer_eps, params.norm_eps, params.gate_eps, params.magnitude};
    // A wide batch runs in slices whose residual stays in the L2 between the two kernels.
    for (int first = 0; first < tokens; first += kCacheTokens) {
        const int count  = tokens - first < kCacheTokens ? tokens - first : kCacheTokens;
        const auto at    = static_cast<std::size_t>(first);
        bf16* r          = static_cast<bf16*>(residual.data) + at * kWidth;
        float* p         = partial + at * kPartials * kValues;
        if (update) {
            UpdateArgs part = all;
            part.y += at * kHidden;
            if (part.y2) { part.y2 += at * kHidden; }
            part.gains += at * kStreams;
            if (part.inv) { part.inv += at; }
            launch_accumulate<Dots, true>(r, part, f, count, p, stream);
        } else {
            launch_accumulate<Dots, false>(r, all, f, count, p, stream);
        }
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(count) * kCollapseBlocks), dim3(kCollapseThreads), 0, stream},
                                        collapse_kernel<kGains>, static_cast<const bf16*>(r), static_cast<const float*>(p),
                                        gate, static_cast<const bf16*>(norm.data), static_cast<bf16*>(x.data) + at * kHidden,
                                        gains ? static_cast<float*>(gains->data) + at * kStreams : nullptr));
    }
}

} // namespace

std::size_t ihc_workspace_capacity_bytes(std::int32_t max_tokens) {
    require(max_tokens > 0, "T must be positive");
    const auto aligned = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    return aligned(static_cast<std::size_t>(max_tokens) * kPartials * kValues * sizeof(float)) +
           aligned(static_cast<std::size_t>(max_tokens) * sizeof(float));
}

void ihc_read(Tensor& residual, const IhcUpdate* update, const IhcMixer& mixer, const Tensor& norm,
              const IhcParams& params, Tensor& x, Tensor& gains, WorkspaceArena& workspace, cudaStream_t stream) {
    read<kDots>(residual, update, mixer, norm, params, x, &gains, workspace, stream);
}

void ihc_write(Tensor& residual, const IhcUpdate& update, const IhcParams& params, WorkspaceArena& workspace,
               cudaStream_t stream) {
    const int tokens = check_residual(residual);
    require(params.norm_eps > 0, "eps must be positive");
    auto scope = workspace.scope();
    float* inv = static_cast<float*>(workspace.alloc_bytes(static_cast<std::size_t>(tokens) * sizeof(float)).data);
    launch_accumulate<0, true>(static_cast<bf16*>(residual.data), prepare_update(update, params, tokens, inv, stream),
                               nullptr, tokens, nullptr, stream);
}

void ihc_collapse(Tensor& residual, const IhcUpdate* update, const IhcMixer& head, const Tensor& norm,
                  const IhcParams& params, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    read<kStreams>(residual, update, head, norm, params, out, nullptr, workspace, stream);
}

} // namespace infernix::ops
