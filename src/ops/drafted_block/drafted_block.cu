#include "infernix/ops/drafted_block.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256, kRank = 128;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("drafted block: ") + message); }
}
bool dense(const Tensor& t, DType type, std::int64_t values) {
    return t.data != nullptr && t.dtype == type && t.is_contiguous() && t.numel() == values;
}

__global__ void groups_kernel(const std::int32_t* list, const std::int32_t* count, int position, int stride,
                              std::int32_t* __restrict__ out, std::int32_t* __restrict__ out_count) {
    pdl::enter();
    const int j = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), n = *count;
    const int own = (position - 1) >> 2, extra = ((position + j) >> 2) - own;
    out += static_cast<std::int64_t>(j) * stride;
    for (int i = tid; i < n; i += kThreads) { out[i] = list[i]; }
    if (tid < extra) { out[n + tid] = own + 1 + tid; }
    if (tid == 0) { out_count[j] = n + extra; }
}

__global__ void fuse_kernel(const bf16* fused, const bf16* gate0, const bf16* gate1, const bf16* gate2, int hidden,
                            bf16* __restrict__ x) {
    pdl::enter();
    const int r      = static_cast<int>(blockIdx.x);
    const bf16* gate = r == 0 ? gate0 : r == 1 ? gate1 : gate2;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        bf16& at = x[r * hidden + d];
        at       = __float2bfloat16_rn(__bfloat162float(at) + __bfloat162float(gate[d]) * __bfloat162float(fused[d]));
    }
}

__global__ void gated_sum_kernel(const float* a, const float* b, int width, bf16* __restrict__ out) {
    pdl::enter();
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < width; i += gridDim.x * kThreads) {
        const float g = a[i] + b[i], u = a[width + i] + b[width + i];
        out[i]        = __float2bfloat16_rn(g / (1.0F + expf(-g)) * u);
    }
}

// Thread = one vocabulary row, 128 products. `logits` may be `base`.
__global__ void logits_kernel(const float* base, const bf16* output, const bf16* low, const bf16* scale, float* logits) {
    pdl::enter();
    const int row = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const auto* w = reinterpret_cast<const uint4*>(output + static_cast<std::int64_t>(row) * kRank);
    const auto* l = reinterpret_cast<const uint4*>(low);
    float sum     = 0.0F;
#pragma unroll 4
    for (int c = 0; c < kRank / 8; ++c) {
        const uint4 a = w[c], b = l[c];
        const std::uint32_t wa[4]{a.x, a.y, a.z, a.w}, wb[4]{b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum = fmaf(__uint_as_float(wa[i] << 16), __uint_as_float(wb[i] << 16), sum);
            sum = fmaf(__uint_as_float(wa[i] & 0xFFFF0000U), __uint_as_float(wb[i] & 0xFFFF0000U), sum);
        }
    }
    logits[row] = base[row] + __bfloat162float(*scale) * sum;
}

__global__ void confidence_kernel(const bf16* hidden, const bf16* low, const bf16* scale, const bf16* weight, const bf16* bias,
                                  int width, float* __restrict__ out) {
    pdl::enter();
    __shared__ float part[kThreads];
    const int tid = static_cast<int>(threadIdx.x);
    float sum     = 0.0F;
    for (int d = tid; d < width; d += kThreads) { sum += __bfloat162float(weight[d]) * __bfloat162float(hidden[d]); }
    if (tid < kRank) { sum += __bfloat162float(weight[width + tid]) * (__bfloat162float(*scale) * __bfloat162float(low[tid])); }
    part[tid] = sum;
    for (int n = kThreads / 2; n > 0; n >>= 1) {
        __syncthreads();
        if (tid < n) { part[tid] += part[tid + n]; }
    }
    if (tid == 0) { *out = 1.0F / (1.0F + expf(-(part[0] + __bfloat162float(*bias)))); }
}

template <class T> const T* read(const Tensor& t) { return static_cast<const T*>(t.data); }

} // namespace

void drafted_block_groups(const Tensor& list, const Tensor& count, std::int32_t row, std::int32_t position, Tensor& groups,
                          Tensor& counts, cudaStream_t stream) {
    const int entries = list.ne[0], rows = list.ne[1], stride = groups.ne[0], width = groups.ne[1];
    require(dense(list, DType::I32, static_cast<std::int64_t>(entries) * rows) && dense(count, DType::I32, rows), "the target's lists must be I32 [entries, rows]");
    require(row >= 0 && row < rows && position >= 1, "the target row or the position is outside its range");
    require(width >= 1 && width <= 8 && stride >= entries + 2 && dense(groups, DType::I32, static_cast<std::int64_t>(stride) * width) &&
                dense(counts, DType::I32, width),
            "groups must be I32 [entries + 2 or more, 1..8] with one count a row");
    CUDA_CHECK(pdl::launch_consumer({dim3(width), dim3(kThreads), 0, stream}, groups_kernel,
                                    read<std::int32_t>(list) + static_cast<std::int64_t>(row) * entries, read<std::int32_t>(count) + row,
                                    position, stride, static_cast<std::int32_t*>(groups.data), static_cast<std::int32_t*>(counts.data)));
}

void drafted_block_fuse(const Tensor& fused, const Tensor (&gates)[3], Tensor& x, cudaStream_t stream) {
    const int hidden = x.ne[0], width = x.ne[1];
    require(dense(x, DType::BF16, static_cast<std::int64_t>(hidden) * width) && dense(fused, DType::BF16, hidden), "x must be BF16 [D, width], fused [D]");
    for (const Tensor& g : gates) { require(dense(g, DType::BF16, hidden), "a gate must be BF16 [D]"); }
    CUDA_CHECK(pdl::launch_consumer({dim3(width < 3 ? width : 3), dim3(kThreads), 0, stream}, fuse_kernel, read<bf16>(fused),
                                    read<bf16>(gates[0]), read<bf16>(gates[1]), read<bf16>(gates[2]), hidden, static_cast<bf16*>(x.data)));
}

void gated_sum(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream) {
    const auto width = static_cast<int>(out.numel());
    require(dense(out, DType::BF16, width) && dense(a, DType::FP32, 2LL * width) && dense(b, DType::FP32, 2LL * width), "a and b must be FP32 [2 W], out BF16 [W]");
    CUDA_CHECK(pdl::launch_consumer({dim3((width + kThreads - 1) / kThreads), dim3(kThreads), 0, stream}, gated_sum_kernel, read<float>(a),
                                    read<float>(b), width, static_cast<bf16*>(out.data)));
}

void drafted_logits(const Tensor& base, const Weight& output, const Tensor& low, const Tensor& scales, std::int32_t slot,
                    const Tensor& hidden, const Tensor& weight, const Tensor& bias, Tensor& logits, Tensor& confidence,
                    cudaStream_t stream) {
    const auto rows  = static_cast<int>(logits.numel());
    const auto width = static_cast<int>(hidden.numel());
    require(rows % kThreads == 0 && dense(base, DType::FP32, rows) && dense(logits, DType::FP32, rows), "base and logits must be FP32 [V], V a multiple of 256");
    require(output.qtype == QType::BF16 && output.n == rows && output.k == kRank, "output must be BF16 [V, 128]");
    require(dense(low, DType::BF16, kRank) && dense(hidden, DType::BF16, width) && dense(weight, DType::BF16, width + kRank) &&
                dense(bias, DType::BF16, 1) && dense(confidence, DType::FP32, 1),
            "low, hidden, weight, bias or confidence has the wrong shape");
    require(slot >= 0 && slot < scales.numel() && dense(scales, DType::BF16, scales.numel()), "slot is outside the scales");
    const bf16* scale = read<bf16>(scales) + slot;
    CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kThreads), 0, stream}, confidence_kernel, read<bf16>(hidden), read<bf16>(low), scale,
                                    read<bf16>(weight), read<bf16>(bias), width, static_cast<float*>(confidence.data)));
    CUDA_CHECK(pdl::launch_consumer({dim3(rows / kThreads), dim3(kThreads), 0, stream}, logits_kernel, read<float>(base),
                                    static_cast<const bf16*>(output.qdata), read<bf16>(low), scale, static_cast<float*>(logits.data)));
}

} // namespace infernix::ops
