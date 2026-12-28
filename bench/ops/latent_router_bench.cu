// latent_router against ops::sigmoid_router at Hy4.1 Flash's shape (512 experts, K 3072, top-16), captured graphs.
// x is left in the L2 when it fits, as after the layer's norm; the gate is evicted.
//   infernix_latent_router_bench [columns ...]

#include "infernix/ops/latent_moe.h"
#include "infernix/ops/sigmoid_router.h"

#include "core/device.h"
#include "infernix_bench_common.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

int main(int argc, char** argv) {
    try {
        std::vector<int> columns;
        for (int i = 1; i < argc; ++i) { columns.push_back(std::stoi(argv[i])); }
        if (columns.empty()) { columns = {1, 2, 4, 8, 16, 64, 65, 256, 1024, 4096, 8192}; }
        constexpr int kM = 3072, kE = 512, kTopK = 16;
        DeviceContext context;
        const DeviceBuffer gate = bench::make_bf16(static_cast<std::size_t>(kM) * kE, 1, -0.05F, 0.05F);
        const DeviceBuffer bias = bench::make_f32(kE, 2, -0.1F, 0.1F);
        const Tensor g(gate.p, DType::BF16, {kM, kE}), b(bias.p, DType::FP32, {kE, 1});
        bench::L2FlushBuffer flush(bench::default_cold_flush_bytes());
        for (const int t : columns) {
            const DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(kM) * t, 3 + t, -2.0F, 2.0F);
            DeviceBuffer ids(static_cast<std::size_t>(kTopK) * t * 4), weights(ids.bytes), scores(static_cast<std::size_t>(kE) * t * 4);
            Tensor i(ids.p, DType::I32, {kTopK, t}), w(weights.p, DType::FP32, {kTopK, t}), s(scores.p, DType::FP32, {kE, t});
            const Tensor xt(x.p, DType::BF16, {kM, t});
            const auto time = [&](auto&& body) {
                WorkspaceArena arena(static_cast<std::size_t>(kE) * t * 4 + 65536);
                bench::TimedGraph graph;
                graph.capture(context.stream, [&](cudaStream_t stream) { body(arena, stream); });
                return bench::measure_cold_graph(graph, flush, context.stream, 5, 30).median_us;
            };
            const double old_all = time([&](WorkspaceArena& a, cudaStream_t q) { ops::sigmoid_router(xt, g, b, i, w, kE, kTopK, 3.998F, a, q, true, 0.0F); });
            const double score   = time([&](WorkspaceArena&, cudaStream_t q) { ops::latent_router_scores(xt, g, s, q); });
            const double all     = time([&](WorkspaceArena& a, cudaStream_t q) { ops::latent_router(xt, g, b, i, w, 3.998F, a, q); });
            std::printf("T=%5d | sigmoid_router %8.1f us | latent_router %8.1f us (scores alone %8.1f us)\n", t, old_all, all, score);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_latent_router_bench: %s\n", error.what());
        return 1;
    }
}
