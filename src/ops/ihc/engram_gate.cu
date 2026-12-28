#include "infernix/ops/engram_gate.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams      = 4;
constexpr int kHidden       = 3072;
constexpr int kHeadDim      = 96;
constexpr int kLanes        = kHeadDim / 32; // values per thread; one warp per head
constexpr int kHeadsPerCta  = 8;
constexpr int kGateThreads  = kHidden / 8;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("engram_gate: ") + message); }
}

__global__ __launch_bounds__(kHeadsPerCta * 32) void lookup_norm_kernel(const bf16* rows, const bf16* __restrict__ weight,
                                                                        float eps, int heads, bf16* out) {
    pdl::enter();
    const int head = blockIdx.x * kHeadsPerCta + (threadIdx.x >> 5);
    if (head >= heads) { return; }
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * heads + head;
    const int first       = (threadIdx.x & 31) * kLanes;
    float e[kLanes];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
        e[i] = __bfloat162float(rows[row * kHeadDim + first + i]);
        sum  = fmaf(e[i], e[i], sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
    const float inv = rsqrtf(sum / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
        out[row * kHeadDim + first + i] =
            __float2bfloat16_rn(e[i] * inv * __bfloat162float(weight[head * kHeadDim + first + i]));
    }
}

__device__ __forceinline__ float2 pair(const uint4& v, int j) {
    const std::uint32_t bits = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000U));
}

struct GateArgs {
    const bf16* projected;
    const bf16* __restrict__ bias;
    const bf16* __restrict__ key_norm;
    const bf16* __restrict__ query_norm;
    const bf16* __restrict__ pre_gamma;
    const bf16* __restrict__ scales;
    const std::int32_t* live; // nullable
    float eps;
};

// One CTA per (stream, column). The four reductions (key, query and value squares and the unnormalized
// dot product) run in one pass because the norms are scalars: dot = k q sum K key_norm R query_norm.
__global__ __launch_bounds__(kGateThreads) void gate_kernel(GateArgs args, bf16* residual) {
    pdl::enter();
    __shared__ float4 scratch[kGateThreads / 32];
    const int s         = blockIdx.x % kStreams;
    const std::size_t t = blockIdx.x / kStreams;
    if (args.live && args.live[t] == 0) { return; }
    const auto at = [&](const bf16* p, std::size_t row) {
        return reinterpret_cast<const uint4*>(p + row * kHidden)[threadIdx.x];
    };
    const uint4 rb = at(residual, t * kStreams + s);
    const uint4 kb = at(args.projected, t * (kStreams + 1) + s), vb = at(args.projected, t * (kStreams + 1) + kStreams);
    const uint4 kbias = at(args.bias, s), vbias = at(args.bias, kStreams);
    const uint4 kn = at(args.key_norm, s), qn = at(args.query_norm, s);
    const uint4 gb = at(args.pre_gamma, 0), sb = at(args.scales, s);
    float v[8];
    float4 sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 r = pair(rb, j), k0 = pair(kb, j), kc = pair(kbias, j), v0 = pair(vb, j), vc = pair(vbias, j);
        const float2 a = pair(kn, j), b = pair(qn, j);
        const float kx = k0.x + kc.x, ky = k0.y + kc.y;
        v[2 * j]     = v0.x + vc.x;
        v[2 * j + 1] = v0.y + vc.y;
        sum.x        = fmaf(ky, ky, fmaf(kx, kx, sum.x));
        sum.y        = fmaf(r.y, r.y, fmaf(r.x, r.x, sum.y));
        sum.z        = fmaf(v[2 * j + 1], v[2 * j + 1], fmaf(v[2 * j], v[2 * j], sum.z));
        sum.w        = fmaf(ky * a.y, r.y * b.y, fmaf(kx * a.x, r.x * b.x, sum.w));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum.x += __shfl_xor_sync(0xFFFFFFFFU, sum.x, offset);
        sum.y += __shfl_xor_sync(0xFFFFFFFFU, sum.y, offset);
        sum.z += __shfl_xor_sync(0xFFFFFFFFU, sum.z, offset);
        sum.w += __shfl_xor_sync(0xFFFFFFFFU, sum.w, offset);
    }
    if ((threadIdx.x & 31) == 0) { scratch[threadIdx.x >> 5] = sum; }
    __syncthreads();
    sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int w = 0; w < kGateThreads / 32; ++w) {
        const float4 part = scratch[w];
        sum.x += part.x;
        sum.y += part.y;
        sum.z += part.z;
        sum.w += part.w;
    }
    constexpr float kInvHidden = 1.0F / static_cast<float>(kHidden);
    const float ik = rsqrtf(fmaf(sum.x, kInvHidden, args.eps)), iq = rsqrtf(fmaf(sum.y, kInvHidden, args.eps));
    const float iv  = rsqrtf(fmaf(sum.z, kInvHidden, args.eps));
    const float dot = sum.w * ik * iq * rsqrtf(static_cast<float>(kHidden));
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6F));
    const float arg = dot > 0.0F ? mag : dot < 0.0F ? -mag : 0.0F;
    const float gate = 1.0F / (1.0F + expf(-arg));
    std::uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 r = pair(rb, j), g = pair(gb, j), c = pair(sb, j);
        const bf16 lo = __float2bfloat16_rn(fmaf((gate + c.x) * g.x, v[2 * j] * iv, r.x));
        const bf16 hi = __float2bfloat16_rn(fmaf((gate + c.y) * g.y, v[2 * j + 1] * iv, r.y));
        out[j] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                 (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
    }
    reinterpret_cast<uint4*>(residual + (t * kStreams + s) * kHidden)[threadIdx.x] =
        make_uint4(out[0], out[1], out[2], out[3]);
}

void check(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2, std::uintptr_t align,
           const char* name) {
    require(tensor.data != nullptr && tensor.dtype == dtype && tensor.is_contiguous() && tensor.ne[0] == n0 &&
                tensor.ne[1] == n1 && tensor.ne[2] == n2 && tensor.ne[3] == 1 &&
                reinterpret_cast<std::uintptr_t>(tensor.data) % align == 0,
            name);
}

} // namespace

void engram_lookup_norm(const Tensor& rows, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream) {
    const int heads = rows.ne[1], tokens = rows.ne[2];
    require(heads > 0 && tokens > 0 && eps > 0, "heads, T and eps must be positive");
    check(rows, DType::BF16, kHeadDim, heads, tokens, 2, "rows must be contiguous BF16 [96, heads, T]");
    check(weight, DType::BF16, kHeadDim, heads, 1, 2, "lookup norm weight must be BF16 [96, heads]");
    check(out, DType::BF16, heads * kHeadDim, tokens, 1, 16, "lookup output must be contiguous BF16 [96 heads, T]");
    // gridDim.y is at most 65535.
    for (int first = 0; first < tokens; first += 65535) {
        const int count       = tokens - first < 65535 ? tokens - first : 65535;
        const std::size_t row = static_cast<std::size_t>(first) * heads;
        CUDA_CHECK(pdl::launch_consumer({dim3((heads + kHeadsPerCta - 1) / kHeadsPerCta, count), dim3(kHeadsPerCta * 32), 0, stream},
                                        lookup_norm_kernel, static_cast<const bf16*>(rows.data) + row * kHeadDim,
                                        static_cast<const bf16*>(weight.data), eps, heads,
                                        static_cast<bf16*>(out.data) + row * kHeadDim));
    }
}

void engram_gate(const Tensor& projected, const EngramGateWeights& w, const Tensor* live, float eps, Tensor& residual,
                 cudaStream_t stream) {
    const int tokens = residual.ne[1];
    require(tokens > 0 && eps > 0, "T and eps must be positive");
    check(residual, DType::BF16, kStreams * kHidden, tokens, 1, 16, "residual must be contiguous BF16 [4*3072, T]");
    check(projected, DType::BF16, (kStreams + 1) * kHidden, tokens, 1, 16, "projected must be contiguous BF16 [5*3072, T]");
    check(w.bias, DType::BF16, kHidden, kStreams + 1, 1, 16, "bias must be BF16 [3072, 5]");
    check(w.key_norm, DType::BF16, kHidden, kStreams, 1, 16, "key_norm must be BF16 [3072, 4]");
    check(w.query_norm, DType::BF16, kHidden, kStreams, 1, 16, "query_norm must be BF16 [3072, 4]");
    check(w.pre_gamma, DType::BF16, kHidden, 1, 1, 16, "pre_gamma must be BF16 [3072]");
    check(w.scales, DType::BF16, kHidden, kStreams, 1, 16, "scales must be BF16 [3072, 4]");
    if (live) { check(*live, DType::I32, tokens, 1, 1, 4, "live must be I32 [T]"); }
    const auto p = [](const Tensor& tensor) { return static_cast<const bf16*>(tensor.data); };
    const GateArgs args{p(projected), p(w.bias), p(w.key_norm), p(w.query_norm), p(w.pre_gamma), p(w.scales),
                        live ? static_cast<const std::int32_t*>(live->data) : nullptr, eps};
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(tokens) * kStreams), dim3(kGateThreads), 0, stream},
                                    gate_kernel, args, static_cast<bf16*>(residual.data)));
}

} // namespace infernix::ops
