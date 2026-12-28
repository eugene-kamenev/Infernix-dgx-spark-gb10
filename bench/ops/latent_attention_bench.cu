// Benchmark of Hy4.1 Flash's latent attention, one layer: latent_rows + latent_attention (gated), and for
// prompts on a ring latent_rows_store. The weights read are key_b and value_b only (FP8: 14.7 MB sliding,
// 7.3 MB sparse); the dense projections around the op are not included.
//
//   sliding: 64 heads, window 512, ring 640          sparse: 32 heads, 511 random earlier groups + own
// Random groups are the worst case for row reuse between neighbouring columns.
// Captured CUDA graph, L2 flushed before each sample. `context` is the length after the call.
//   weight GB/s = bytes of the two matrices / median time (narrow calls read them once)
//
//   infernix_latent_attention_bench [--columns 1,2,4,8,4096,8192] [--contexts 4096,32768,131072]
//                                   [--weights fp8|bf16] [--repeat 30] [--reach tokens]

#include "infernix/ops/hy4_latent_attention.h"

#include "core/device.h"
#include "infernix_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

namespace {

std::vector<int> list(const std::string& v) {
    std::vector<int> out;
    for (std::size_t at = 0; at <= v.size();) {
        const std::size_t end = std::min(v.find(',', at), v.size());
        out.push_back(std::stoi(v.substr(at, end - at)));
        at = end + 1;
    }
    return out;
}
DeviceBuffer ints(const std::vector<std::int32_t>& v) {
    DeviceBuffer d(v.size() * 4);
    CUDA_CHECK(cudaMemcpy(d.p, v.data(), d.bytes, cudaMemcpyHostToDevice));
    return d;
}
// Random E4M3 codes without NaN.
__global__ void fill_codes(unsigned* words, std::size_t n) {
    for (std::size_t i = blockIdx.x * 256ULL + threadIdx.x; i < n; i += gridDim.x * 256ULL) {
        unsigned s = static_cast<unsigned>(i * 2654435761ULL) ^ 0x9E3779B9U;
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        words[i] = s & 0xBFBFBFBFU;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<int> columns{1, 2, 4, 8, 4096, 8192}, contexts{4096, 32768, 131072};
        bool fp8 = true;
        int repeat = 30, reach = 0;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string arg = argv[i], value = argv[i + 1];
            if (arg == "--columns") { columns = list(value); }
            else if (arg == "--contexts") { contexts = list(value); }
            else if (arg == "--weights") { fp8 = value == "fp8"; }
            else if (arg == "--repeat") { repeat = std::stoi(value); }
            else if (arg == "--reach") { reach = std::stoi(value); } // tokens per query, to separate fixed and per-token cost
            else { throw std::invalid_argument("unknown option " + arg); }
        }
        DeviceContext context;
        bench::L2FlushBuffer flush(bench::default_cold_flush_bytes());
        std::printf("# gpu=%s weights=%s repeat=%d L2 flushed, captured graph\n", context.props.name, fp8 ? "fp8" : "bf16", repeat);
        std::printf("%-8s %8s %8s %12s %12s %12s %12s\n", "kind", "columns", "context", "median us", "p95 us", "us/column", "weight GB/s");
        for (const bool sparse : {false, true}) {
            const int heads = sparse ? 32 : 64;
            const auto matrix = [&](int rows) {
                if (!fp8) { return bench::make_bf16(static_cast<std::size_t>(rows) * 512, 3 + rows, -0.1F, 0.1F); }
                DeviceBuffer d(static_cast<std::size_t>(rows) * 512);
                fill_codes<<<1024, 256>>>(static_cast<unsigned*>(d.p), d.bytes / 4);
                CUDA_CHECK(cudaDeviceSynchronize());
                return d;
            };
            const DeviceBuffer key = matrix(heads * 192), value = matrix(heads * 256);
            const DeviceBuffer key_s = bench::make_bf16(heads * 192, 5, 0.01F, 0.02F), value_s = bench::make_bf16(heads * 256, 6, 0.01F, 0.02F);
            const DeviceBuffer sink = bench::make_f32(heads, 7, -1.0F, 1.0F), norm = bench::make_bf16(512, 8, 0.5F, 1.5F);
            const ops::LatentRope rope = ops::make_latent_rope(sparse ? 1e7F : 1e4F);
            const int longest = *std::max_element(contexts.begin(), contexts.end());
            const int pages   = (longest + 63) / 64;
            const DeviceBuffer cache = bench::make_bf16(static_cast<std::size_t>(sparse ? pages * 64 : ops::kLatentRing) * 576, 9, -1.0F, 1.0F);
            std::vector<std::int32_t> table(pages);
            std::iota(table.begin(), table.end(), 0);
            std::shuffle(table.begin(), table.end(), std::mt19937(1));
            const DeviceBuffer d_table = ints(table), d_row = ints({0});
            for (const int t : columns) {
                const auto n = static_cast<std::size_t>(t);
                const DeviceBuffer kv = bench::make_bf16(n * 576, 10, -1.0F, 1.0F);
                const DeviceBuffer q = bench::make_bf16(n * heads * 256, 11, -1.0F, 1.0F), g = bench::make_bf16(n * heads * 256, 12, -2.0F, 2.0F);
                DeviceBuffer rows(n * 1152), out(n * heads * 512), ws(ops::latent_attention_workspace_bytes(heads, t));
                for (const int length : contexts) {
                    if (t > length || (!sparse && length != contexts.back())) { continue; } // a window does not see the length
                    std::vector<std::int32_t> pos(t), groups(n * 512, -1), counts(t);
                    std::iota(pos.begin(), pos.end(), length - t);
                    std::mt19937 rng(17);
                    for (int c = 0; c < t; ++c) {
                        const int own = pos[c] / 4, take = std::min(own, reach > 0 ? (reach + 3) / 4 - 1 : 511);
                        int left = take;
                        for (int id = 0; id < own && left > 0; ++id) {
                            if (static_cast<int>(rng() % static_cast<unsigned>(own - id)) < left) { groups[c * 512ULL + take - left--] = id; }
                        }
                        groups[c * 512ULL + take] = own;
                        counts[c]                 = take + 1;
                    }
                    const DeviceBuffer d_pos = ints(pos), d_groups = ints(groups), d_counts = ints(counts);
                    ops::LatentBatch batch;
                    batch.positions    = Tensor(d_pos.p, DType::I32, {t});
                    batch.table_rows   = Tensor(d_row.p, DType::I32, {1});
                    batch.block_tables = Tensor(d_table.p, DType::I32, {pages, 1});
                    batch.width        = t;
                    const ops::LatentCache store = sparse ? ops::LatentCache{Tensor(cache.p, DType::BF16, {576, 64, 1, pages}), 0}
                                                          : ops::LatentCache{Tensor(cache.p, DType::BF16, {576, ops::kLatentRing, 1}), ops::kLatentRing};
                    ops::LatentGroups selected{Tensor(d_groups.p, DType::I32, {512, t}), Tensor(d_counts.p, DType::I32, {t})};
                    Tensor t_rows(rows.p, DType::BF16, {576, t}), t_out(out.p, DType::BF16, {256, heads, t});
                    const Tensor gate(g.p, DType::BF16, {256, heads, t});
                    ops::LatentAttentionInputs in;
                    in.query   = Tensor(q.p, DType::BF16, {256, heads, t});
                    in.rope    = &rope;
                    in.key_b   = {key.p, fp8 ? key_s.p : nullptr};
                    in.value_b = {value.p, fp8 ? value_s.p : nullptr};
                    in.sink    = Tensor(sink.p, DType::FP32, {heads});
                    in.cache   = store;
                    in.gate    = &gate;
                    if (reach > 0) { in.window = std::min(reach, ops::kLatentWindow); }
                    if (sparse) { in.groups = &selected; }
                    const bool direct = !sparse && t > 8;
                    if (direct) { in.rows = &t_rows; }
                    bench::TimedGraph graph;
                    graph.capture(context.stream, [&](cudaStream_t s) {
                        ops::latent_rows(Tensor(kv.p, DType::BF16, {576, t}), Tensor(norm.p, DType::BF16, {512}), 1e-5F, rope,
                                         batch, direct ? &t_rows : nullptr, direct ? nullptr : &store, s);
                        ops::latent_attention(in, batch, ws.p, ws.bytes, t_out, s);
                        if (direct) { ops::latent_rows_store(t_rows, batch, store, s); }
                    });
                    const auto r = bench::measure_cold_graph(graph, flush, context.stream, 5, t > 8 ? std::max(5, repeat / 3) : repeat);
                    const double bytes = static_cast<double>(key.bytes + value.bytes);
                    std::printf("%-8s %8d %8d %12.1f %12.1f %12.3f %12.1f\n", sparse ? "sparse" : "sliding", t, length, r.median_us,
                                r.p95_us, r.median_us / t, t <= 8 ? bytes / r.median_us * 1e-3 : 0.0);
                    std::fflush(stdout);
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "latent_attention_bench: %s\n", e.what());
        return 1;
    }
    return 0;
}
