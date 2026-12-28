// Hy4.1 Flash's latent attention (include/infernix/ops/hy4_latent_attention.h).

#include "infernix/ops/hy4_latent_attention.h"

#include "core/device.h"
#include "ops/latent_attention/common.cuh"
#include "ops/latent_attention/narrow.cuh"
#include "ops/latent_attention/wide.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using namespace latent;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("latent_attention: ") + message); }
}
bool dense(const Tensor& t, DType type) { return t.data != nullptr && t.dtype == type && t.is_contiguous(); }
int ceil_div(int a, int b) { return (a + b - 1) / b; }
std::size_t padded(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// ---------------------------------------------------------------- cache rows

// One CTA per column: normalizes 512 values (4 per thread), rotates 32 pairs, writes the row twice.
__global__ void __launch_bounds__(128)
    rows_kernel(const bf16* kv, const bf16* __restrict__ norm, float eps, __grid_constant__ const LatentRope rope, Address at, int store_from,
                bf16* rows) {
    pdl::enter();
    const int c = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int sequence = c / at.width, w = c % at.width;
    __shared__ float warp_sum[4];
    const bf16* x = kv + static_cast<std::int64_t>(c) * kRow;
    const uint2 raw = *reinterpret_cast<const uint2*>(x + 4 * tid);
    const auto* v   = reinterpret_cast<const bf16*>(&raw);
    float value[4], sum = 0.0F;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        value[e] = __bfloat162float(v[e]);
        sum      = fmaf(value[e], value[e], sum);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
    if ((tid & 31) == 0) { warp_sum[tid >> 5] = sum; }
    __syncthreads();
    const float mean = (warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3]) / static_cast<float>(kValue);
    const float gain = 1.0F / sqrtf(mean + eps);
    const uint2 nraw = *reinterpret_cast<const uint2*>(norm + 4 * tid);
    const auto* n    = reinterpret_cast<const bf16*>(&nraw);
#pragma unroll
    for (int e = 0; e < 4; ++e) { value[e] = value[e] * gain * __bfloat162float(n[e]); }
    const uint2 done = make_uint2(pack_bf16(value[0], value[1]), pack_bf16(value[2], value[3]));
    unsigned turned  = 0;
    if (tid < kRotary / 2) {
        float even = __bfloat162float(x[kValue + 2 * tid]), odd = __bfloat162float(x[kValue + 2 * tid + 1]);
        rotate(at.rope_position(c, tid), rope.inv_freq[tid], even, odd);
        turned = pack_bf16(even, odd);
    }
    const auto write = [&](bf16* row) {
        *reinterpret_cast<uint2*>(row + 4 * tid) = done;
        if (tid < kRotary / 2) { *reinterpret_cast<unsigned*>(row + kValue + 2 * tid) = turned; }
    };
    if (rows != nullptr) { write(rows + static_cast<std::int64_t>(c) * kRow); }
    if (at.cache != nullptr && w >= store_from) { write(at.cache + at.slot(sequence, at.positions[c]) * kRow); }
}

__global__ void __launch_bounds__(kRow / 8)
    store_kernel(const bf16* rows, Address at, int store_from) {
    pdl::enter();
    const int sequence = static_cast<int>(blockIdx.y), c = sequence * at.width + store_from + static_cast<int>(blockIdx.x);
    const int chunk    = 8 * static_cast<int>(threadIdx.x);
    *reinterpret_cast<uint4*>(at.cache + at.slot(sequence, at.positions[c]) * kRow + chunk) =
        *reinterpret_cast<const uint4*>(rows + static_cast<std::int64_t>(c) * kRow + chunk);
}

Address address(const LatentBatch& b, const LatentCache* cache) {
    const int columns = b.batch * b.width;
    require(b.batch > 0 && b.width > 0, "batch and width must be positive");
    require(dense(b.positions, DType::I32) && b.positions.numel() == columns, "positions must be I32 [batch * width]");
    Address at{};
    at.positions = static_cast<const std::int32_t*>(b.positions.data);
    at.width     = b.width;
    if (b.rope_positions.data != nullptr) {
        require(dense(b.rope_positions, DType::I32) && b.rope_positions.ne[0] == 3 && b.rope_positions.ne[1] == columns,
                "rope_positions must be I32 [3, columns]");
        at.rope_positions = static_cast<const std::int32_t*>(b.rope_positions.data);
    }
    if (cache == nullptr) { return at; }
    require(dense(b.table_rows, DType::I32) && b.table_rows.numel() == b.batch, "table_rows must be I32 [batch]");
    require(dense(cache->rows, DType::BF16) && cache->rows.ne[0] == kRow, "cache rows must be BF16 with 576 values");
    at.table_rows = static_cast<const std::int32_t*>(b.table_rows.data);
    at.cache      = static_cast<bf16*>(cache->rows.data);
    at.ring       = cache->ring;
    if (cache->ring > 0) {
        require(cache->rows.ne[1] == cache->ring, "a ring is BF16 [576, ring, rows]");
    } else {
        require(cache->rows.ne[1] == kPagedKVPageSize, "a paged cache is BF16 [576, 64, 1, pages]");
        require(dense(b.block_tables, DType::I32), "a paged cache needs block_tables");
        at.tables       = static_cast<const std::int32_t*>(b.block_tables.data);
        at.table_stride = b.block_tables.ne[0];
    }
    return at;
}

int first_stored(const LatentBatch& b, const LatentCache* cache) {
    return cache != nullptr && cache->ring > 0 ? std::max(0, b.width - cache->ring) : 0;
}

// ---------------------------------------------------------------- the attention

constexpr int kNarrowSplits[2] = {4, 16}; // window, groups
constexpr int kGroupedChunk    = 192;     // wide grouped columns per pass: absorbed queries and sums stay in L2

struct Plan {
    int splits, chunk;
    std::size_t partial, latent, bytes; // the absorbed queries are at 0
};
Plan make_plan(int heads, bool grouped, int columns) {
    Plan p{};
    const bool narrow         = columns <= kLatentNarrowColumns;
    p.splits                  = narrow ? kNarrowSplits[grouped] : 0;
    p.chunk                   = narrow ? columns : std::min(columns, kGroupedChunk);
    if (!narrow && !grouped) { return p; } // one fused kernel, no intermediates
    const std::size_t per_row = static_cast<std::size_t>(heads) * sizeof(float) * p.chunk;
    p.partial = padded(per_row * kRow);
    p.latent  = p.partial + padded(per_row * p.splits * kPartial);
    p.bytes   = p.latent + padded(per_row * kValue);
    return p;
}

template <HeadProduct Kind>
void launch_product(const void* in, const LatentMatrix& w, const bf16* gate, int heads, int columns, int begin,
                    const Address& at, const LatentRope* rope, void* out, bool wide, cudaStream_t stream) {
    const int blocks = Kind == HeadProduct::Absorb ? kValue / 64 + 1 : kHead / 64;
    const auto run   = [&](auto kernel, int n) {
        const pdl::LaunchConfig launch{dim3(ceil_div(columns, n), heads, blocks), dim3(128), 0, stream};
        CUDA_CHECK(pdl::launch_consumer(launch, kernel, in, w.values, static_cast<const bf16*>(w.scales), gate, heads,
                                        columns, begin, at, rope != nullptr ? *rope : LatentRope{}, rope != nullptr, out));
    };
    if (w.scales != nullptr) {
        wide ? run(head_product_kernel<Kind, true, 64>, 64) : run(head_product_kernel<Kind, true, 8>, 8);
    } else {
        wide ? run(head_product_kernel<Kind, false, 64>, 64) : run(head_product_kernel<Kind, false, 8>, 8);
    }
}

// The kernels' shared memory exceeds the 48 KiB default.
template <class Kernel>
void prepare_shared(Kernel* kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

} // namespace

LatentRope make_latent_rope(float theta) {
    LatentRope rope{};
    for (int i = 0; i < kRotary / 2; ++i) {
        rope.inv_freq[i] = 1.0F / static_cast<float>(std::pow(static_cast<double>(theta), 2.0 * i / kRotary));
    }
    return rope;
}

void latent_rows(const Tensor& kv_a, const Tensor& norm, float eps, const LatentRope& rope, const LatentBatch& batch,
                 Tensor* rows, const LatentCache* cache, cudaStream_t stream) {
    const Address at  = address(batch, cache);
    const int columns = batch.batch * batch.width;
    require(dense(kv_a, DType::BF16) && kv_a.ne[0] == kRow && kv_a.numel() == static_cast<std::int64_t>(columns) * kRow,
            "kv_a must be BF16 [576, columns]");
    require(dense(norm, DType::BF16) && norm.numel() == kValue, "norm must be BF16 [512]");
    require(rows != nullptr || cache != nullptr, "latent_rows needs an output");
    if (rows != nullptr) {
        require(dense(*rows, DType::BF16) && rows->numel() == kv_a.numel(), "rows must be BF16 [576, columns]");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(columns), dim3(128), 0, stream}, rows_kernel,
                                    static_cast<const bf16*>(kv_a.data), static_cast<const bf16*>(norm.data), eps, rope,
                                    at, first_stored(batch, cache),
                                    rows != nullptr ? static_cast<bf16*>(rows->data) : nullptr));
}

void latent_rows_store(const Tensor& rows, const LatentBatch& batch, const LatentCache& cache, cudaStream_t stream) {
    const Address at = address(batch, &cache);
    require(dense(rows, DType::BF16) && rows.numel() == static_cast<std::int64_t>(batch.batch) * batch.width * kRow,
            "rows must be BF16 [576, columns]");
    const int from = first_stored(batch, &cache);
    CUDA_CHECK(pdl::launch_consumer({dim3(batch.width - from, batch.batch), dim3(kRow / 8), 0, stream}, store_kernel,
                                    static_cast<const bf16*>(rows.data), at, from));
}

std::size_t latent_attention_workspace_bytes(std::int32_t heads, std::int32_t max_columns) {
    require((heads == 32 || heads == 64) && max_columns > 0, "heads must be 32 or 64");
    std::size_t bytes = 256;
    for (const bool grouped : {false, true}) {
        for (const int columns : {std::min(max_columns, kLatentNarrowColumns), max_columns}) {
            bytes = std::max(bytes, make_plan(heads, grouped, columns).bytes);
        }
    }
    return bytes;
}

void latent_attention(const LatentAttentionInputs& in, const LatentBatch& batch, void* workspace,
                      std::size_t workspace_bytes, Tensor& out, cudaStream_t stream) {
    Address at        = address(batch, &in.cache);
    const int columns = batch.batch * batch.width, heads = in.query.ne[1];
    const auto cube   = [&](const Tensor& t) {
        return dense(t, DType::BF16) && t.ne[0] == kHead && t.ne[1] == heads && t.ne[2] == columns;
    };
    require((heads == 32 || heads == 64) && cube(in.query) && cube(out), "query and out must be BF16 [256, heads, columns]");
    require(in.gate == nullptr || cube(*in.gate), "gate must be BF16 [256, heads, columns]");
    require(in.key_b.values != nullptr && in.value_b.values != nullptr, "a head matrix is missing");
    require((in.key_b.scales == nullptr) == (in.value_b.scales == nullptr), "key_b and value_b must share a format");
    require(dense(in.sink, DType::FP32) && in.sink.numel() == heads, "sink must be FP32 [heads]");
    Attended attended{nullptr, nullptr, in.window, 0};
    if (in.groups != nullptr) {
        const bool narrow    = columns <= kLatentNarrowColumns;
        const auto& list     = in.groups->groups;
        const auto entries   = list.ne[0];
        require(in.cache.ring == 0, "groups read a paged cache");
        require(narrow || in.rows == nullptr, "more than 8 columns with groups read a cache that already holds the call's rows");
        require(dense(list, DType::I32) && list.ne[1] == columns && dense(in.groups->counts, DType::I32) &&
                    in.groups->counts.numel() == columns &&
                    (entries == kLatentGroupEntries || (narrow && entries > kLatentGroupEntries && entries <= kLatentMaxGroupEntries)),
                "groups must be I32 [512, columns], or up to [576, columns] for at most 8 columns, and counts I32 [columns]");
        attended.stride = static_cast<int>(entries);
        attended.groups = static_cast<const std::int32_t*>(in.groups->groups.data);
        attended.counts = static_cast<const std::int32_t*>(in.groups->counts.data);
    } else {
        require(in.window > 0 && in.window <= kLatentMaxAttended, "window must be 1..2048");
        const int kept = in.window - 1 + (in.rows != nullptr ? 0 : batch.width);
        require(in.cache.ring == 0 || in.cache.ring >= kept, "the ring is too small for this call's width");
    }
    if (in.rows != nullptr) {
        require(dense(*in.rows, DType::BF16) && in.rows->numel() == static_cast<std::int64_t>(columns) * kRow,
                "rows must be BF16 [576, columns]");
        at.rows = static_cast<const bf16*>(in.rows->data);
    }
    const bool wide = columns > kLatentNarrowColumns, grouped = in.groups != nullptr;
    const auto* sink = static_cast<const float*>(in.sink.data);
    const auto* gate = in.gate != nullptr ? static_cast<const bf16*>(in.gate->data) : nullptr;
    if (wide && !grouped) {
        const auto run = [&](auto kernel) {
            prepare_shared(kernel, sizeof(WindowShared));
            const pdl::LaunchConfig launch{dim3(kRasterHeads, ceil_div(batch.width, kBand) * batch.batch, heads / kRasterHeads), dim3(kWideThreads),
                                           sizeof(WindowShared), stream};
            CUDA_CHECK(pdl::launch_consumer(launch, kernel, static_cast<const bf16*>(in.query.data), gate, in.key_b.values,
                                            static_cast<const bf16*>(in.key_b.scales), in.value_b.values,
                                            static_cast<const bf16*>(in.value_b.scales), sink, heads, at,
                                            in.rope != nullptr ? *in.rope : LatentRope{}, in.rope != nullptr, in.window,
                                            static_cast<bf16*>(out.data)));
        };
        in.key_b.scales != nullptr ? run(window_wide_kernel<true, true>) : run(window_wide_kernel<false, true>);
        return;
    }
    const Plan plan = make_plan(heads, grouped, columns);
    require(workspace != nullptr && workspace_bytes >= plan.bytes, "workspace is too small");
    auto* base     = static_cast<unsigned char*>(workspace);
    auto* absorbed = reinterpret_cast<float*>(base);
    auto* partial  = reinterpret_cast<float*>(base + plan.partial);
    auto* sums     = reinterpret_cast<float*>(base + plan.latent);
    for (int begin = 0; begin < columns; begin += plan.chunk) {
        const int n = std::min(plan.chunk, columns - begin);
        launch_product<HeadProduct::Absorb>(in.query.data, in.key_b, nullptr, heads, n, begin, at, in.rope, absorbed, wide, stream);
        if (wide) {
            prepare_shared(grouped_wide_kernel, sizeof(GroupedShared));
            CUDA_CHECK(pdl::launch_consumer({dim3(heads / kGroupHeads, n), dim3(kWideThreads), sizeof(GroupedShared), stream},
                                            grouped_wide_kernel, absorbed, sink, heads, at, attended, begin, sums));
        } else {
            prepare_shared(attention_split_kernel, sizeof(SplitShared));
            CUDA_CHECK(pdl::launch_consumer({dim3(plan.splits, heads / kGroupHeads, n), dim3(256), sizeof(SplitShared), stream},
                                            attention_split_kernel, absorbed, heads, at, attended, plan.splits, begin, partial));
            CUDA_CHECK(pdl::launch_consumer({dim3(heads, n), dim3(256), 0, stream}, attention_merge_kernel, partial, sink, heads,
                                            at, attended, plan.splits, begin, sums));
        }
        launch_product<HeadProduct::Output>(sums, in.value_b, gate, heads, n, begin, at, nullptr, out.data, wide, stream);
    }
}

} // namespace infernix::ops
