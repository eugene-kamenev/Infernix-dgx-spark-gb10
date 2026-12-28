// Benchmark of latent_experts, Hy4.1 Flash's routed experts, on a synthetic full layer: 512 NVFP4
// experts of 1536 x 1536 (3.98 MB each, 2.04 GB), top-16. Timed: one latent_experts call (routing given),
// as a captured CUDA graph (production's form) and eagerly, with the L2 flushed before each sample.
//   GB/s  = bytes of the DISTINCT experts of the call / median time (weights that must be read once)
// Uniform random routing is the worst case for sharing; --zipf skews it.
// The output hash identifies the result bits.
//
//   --routes FILE replays real choices instead: raw int32 [windows][8 consecutive tokens][16], the same number of
//   windows for each of --layers layers; every window is timed once per T <= 8.
//   infernix_latent_experts_bench [--routes FILE --layers 41] [--columns 1,2,4,8,...] [--experts 512] [--zipf s]
//                                 [--warmup 5] [--repeat 30]

#include "infernix/ops/latent_moe.h"

#include "core/device.h"
#include "infernix_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

namespace {

constexpr int kW = 1536, kTopK = 16;
constexpr std::size_t kRecord = 3981312;

// Random codes; scales in E4M3 16 .. 120.
__global__ void fill_records(std::uint32_t* words, std::size_t units) {
    for (std::size_t u = blockIdx.x * 256ULL + threadIdx.x; u < units; u += gridDim.x * 256ULL) {
        std::uint32_t s = static_cast<std::uint32_t>(u * 2654435761ULL) ^ 0x9E3779B9U;
        for (int i = 0; i < 36; ++i) {
            s ^= s << 13, s ^= s >> 17, s ^= s << 5;
            words[36 * u + i] = i < 32 ? s : 0x58585858U + (s & 0x0F0F0F0FU);
        }
    }
}

std::uint64_t fnv1a(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const std::uint8_t b : bytes) { h = (h ^ b) * 1099511628211ULL; }
    return h;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<int> columns{1, 2, 3, 4, 5, 6, 8, 16, 64, 256, 512, 1024, 2048, 4096};
        int experts = 512, warmup = 5, repeat = 30;
        double zipf = 0.0;
        std::string routes;
        int layers = 41;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string arg = argv[i], value = argv[i + 1];
            if (arg == "--columns") {
                columns.clear();
                for (std::size_t at = 0; at <= value.size();) {
                    const std::size_t end = std::min(value.find(',', at), value.size());
                    columns.push_back(std::stoi(value.substr(at, end - at)));
                    at = end + 1;
                }
            } else if (arg == "--experts") {
                experts = std::stoi(value);
            } else if (arg == "--zipf") {
                zipf = std::stod(value);
            } else if (arg == "--routes") {
                routes = value;
            } else if (arg == "--layers") {
                layers = std::stoi(value);
            } else if (arg == "--warmup") {
                warmup = std::stoi(value);
            } else if (arg == "--repeat") {
                repeat = std::stoi(value);
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        DeviceContext context;
        DeviceBuffer records(experts * kRecord);
        fill_records<<<4096, 256>>>(static_cast<std::uint32_t*>(records.p), records.bytes / 144);
        CUDA_CHECK(cudaDeviceSynchronize());
        const DeviceBuffer multipliers = bench::make_f32(3 * experts, 7, 1.0e-4F, 1.5e-4F);
        const ops::LatentExpertBank bank{static_cast<const std::uint8_t*>(records.p), kRecord,
                                         static_cast<const float*>(multipliers.p), experts, kW, kW};
        bench::L2FlushBuffer flush(bench::default_cold_flush_bytes());
        std::printf("# gpu=%s experts=%d top_k=%d H=I=%d expert=%.3f MB zipf=%.2f warmup=%d repeat=%d L2 flushed\n",
                    context.props.name, experts, kTopK, kW, kRecord / 1e6, zipf, warmup, repeat);
        std::mt19937 rng(20261226);
        for (const int t : columns) {
            const int entries = t * kTopK;
            std::vector<std::int32_t> ids;
            std::set<int> distinct;
            std::vector<double> mass(experts);
            for (int e = 0; e < experts; ++e) { mass[e] = std::pow(e + 1.0, -zipf); }
            std::discrete_distribution<int> pick(mass.begin(), mass.end());
            for (int c = 0; c < t; ++c) {
                std::set<int> own;
                while (static_cast<int>(own.size()) < kTopK) { own.insert(pick(rng)); }
                ids.insert(ids.end(), own.begin(), own.end());
                distinct.insert(own.begin(), own.end());
            }
            DeviceBuffer d_ids(ids.size() * 4);
            CUDA_CHECK(cudaMemcpy(d_ids.p, ids.data(), d_ids.bytes, cudaMemcpyHostToDevice));
            const DeviceBuffer z = bench::make_bf16(static_cast<std::size_t>(kW) * t, 11 + t, -2.0F, 2.0F);
            const DeviceBuffer w = bench::make_f32(entries, 13 + t, 0.1F, 0.4F);
            DeviceBuffer out(static_cast<std::size_t>(kW) * t * 2);
            const std::size_t bytes = ops::latent_experts_workspace_bytes(experts, kTopK, t);
            DeviceBuffer ws(bytes);
            Tensor t_out(out.p, DType::BF16, {kW, t});
            const auto call = [&](cudaStream_t s) {
                ops::latent_experts(Tensor(z.p, DType::BF16, {kW, t}), Tensor(d_ids.p, DType::I32, {kTopK, t}),
                                    Tensor(w.p, DType::FP32, {kTopK, t}), bank, 10.0F, ws.p, bytes, t_out, s);
            };
            bench::TimedGraph graph;
            graph.capture(context.stream, call);
            if (!routes.empty()) {
                if (t > 8) { throw std::invalid_argument("--routes holds windows of 8 tokens"); }
                std::ifstream file(routes, std::ios::binary);
                const std::vector<char> raw((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
                const auto* all   = reinterpret_cast<const std::int32_t*>(raw.data());
                const int windows = static_cast<int>(raw.size() / (8 * kTopK * 4));
                if (windows < layers || windows % layers != 0) { throw std::invalid_argument("bad --routes file"); }
                double total = 0, count = 0;
                for (int i = 0; i < 20; ++i) { bench::flush_l2(flush, context.stream), graph.launch(context.stream); }
                for (int w0 = 0; w0 < windows; ++w0) {
                    const std::int32_t* chosen = all + static_cast<std::ptrdiff_t>(w0) * 8 * kTopK;
                    if (*std::max_element(chosen, chosen + entries) >= experts) { throw std::invalid_argument("expert id out of range"); }
                    CUDA_CHECK(cudaMemcpy(d_ids.p, chosen, d_ids.bytes, cudaMemcpyHostToDevice));
                    bench::flush_l2(flush, context.stream);
                    total += graph.launch_timed(context.stream);
                    count += static_cast<double>(std::set<int>(chosen, chosen + entries).size());
                }
                std::printf("T=%d real routing: %d windows, distinct %.1f | mean %.1f us per layer, %.2f ms for %d layers, %.1f GB/s\n", t,
                            windows, count / windows, total / windows, total / windows * layers / 1e3, layers,
                            count * kRecord / total / 1e3);
                std::fflush(stdout);
                continue;
            }
            const int n      = t > 512 ? std::max(5, repeat / 3) : repeat;
            const auto g     = bench::measure_cold_graph(graph, flush, context.stream, warmup, n);
            std::vector<std::uint8_t> host(out.bytes);
            CUDA_CHECK(cudaMemcpy(host.data(), out.p, out.bytes, cudaMemcpyDeviceToHost));
            const auto eager = bench::measure_cold_launch(call, flush, context.stream, warmup, n);
            const double read = distinct.size() * static_cast<double>(kRecord);
            const double flop = 6.0 * kW * kW * entries;
            std::printf("T=%4d distinct=%3zu | graph median %8.1f us (min %8.1f, p95 %8.1f) %5.1f GB/s | eager %8.1f us "
                        "%5.1f GB/s | %5.2f TFLOP/s | workspace %6.1f MB | %016llx\n",
                        t, distinct.size(), g.median_us, g.min_us, g.p95_us, read / g.median_us / 1e3, eager.median_us,
                        read / eager.median_us / 1e3, flop / g.median_us / 1e6, bytes / 1e6,
                        static_cast<unsigned long long>(fnv1a(host)));
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_latent_experts_bench: %s\n", error.what());
        return 1;
    }
}
