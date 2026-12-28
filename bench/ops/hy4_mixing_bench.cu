// Benchmark of the Hy4.1 Flash residual ops: ihc_read (alone and fused with the previous sub-block's
// write), ihc_write, ihc_collapse, engram_lookup_norm and engram_gate, at H = 3072, S = 4, and of the
// sliding layers' output gate [16384, 3072] in FP8, fused with its product, as two ops and without the product. Each point is
// one CUDA graph of 84 back-to-back calls (42 layers of two sub-blocks), each with its own weights (the
// gate cycles through four, 201 MB, so every call reads its weight from memory), and reports the median time per call. Inputs are zero; the op tests check results, not this program.
//
//   infernix_hy4_mixing_bench [T ...]
//   infernix_hy4_mixing_bench dense [T ...]
//
// `dense` times every dense matrix of the model instead, in FP8 and (the large ones) NVFP4. Each graph cycles
// through enough copies of the matrix to read at least 400 MB between two uses of one copy, so weights come from
// memory; linear_bench's flushed single matrix keeps part of it in the system cache and reads above DRAM speed.

#include "infernix/ops/engram_gate.h"
#include "infernix/ops/ihc.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/sigmoid_mul.h"

#include "core/arena.h"
#include "core/device.h"
#include "infernix_bench_common.h"
#include "quantized_weight.cuh"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace infernix;

namespace {

double median_graph_us(cudaStream_t stream, int repeats, auto&& body) {
    bench::TimedGraph graph;
    graph.capture(stream, [&](cudaStream_t) { body(); });
    std::vector<double> us;
    for (int i = 0; i < repeats + 3; ++i) {
        const double v = graph.launch_timed(stream);
        if (i >= 3) { us.push_back(v); }
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void dense(const std::vector<int>& widths) {
    struct Shape { int n, k; bool four_bit; };
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::printf("format,N,K,T,copies,us_per_call,weight_gb_per_s\n");
    for (const Shape& s : {Shape{16384, 3072, true}, {8192, 3072, true}, {3072, 16384, true}, {3072, 8192, true},
                           {16384, 1024, true}, {8192, 1024, true}, {1024, 3072, false}, {576, 3072, false},
                           {1536, 3072, false}, {3072, 1536, false}, {3072, 3072, false}, {27648, 3072, false},
                           {3072, 13824, false}, {15360, 1536, false}, {120832, 3072, false}}) {
        for (const bool four : {false, true}) {
            if (four && !s.four_bit) { continue; }
            std::vector<bench::PackedQuantizedWeight> copies;
            std::uint64_t bytes = 0;
            do {
                copies.push_back(four ? bench::make_nvfp4_weight(s.n, s.k) : bench::make_fp8_weight(s.n, s.k));
                bytes += copies.back().model_weight_bytes();
            } while (bytes < 400'000'000);
            const int calls = std::max<int>(4, static_cast<int>(copies.size()));
            for (const int T : widths) {
                DeviceBuffer x(static_cast<std::size_t>(s.k) * T * 2), y(static_cast<std::size_t>(s.n) * T * 2);
                x.fill(0);
                const Tensor xt(x.p, DType::BF16, {s.k, T});
                Tensor yt(y.p, DType::BF16, {s.n, T});
                const double us = median_graph_us(stream, T > 64 ? 7 : 25, [&] {
                    for (int i = 0; i < calls; ++i) { ops::linear(xt, copies[i % copies.size()].weight, yt, stream); }
                }) / calls;
                std::printf("%s,%d,%d,%d,%zu,%.2f,%.1f\n", four ? "NVFP4" : "FP8", s.n, s.k, T, copies.size(), us,
                            static_cast<double>(bytes) / static_cast<double>(copies.size()) / us / 1000);
            }
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    constexpr int kS = 4, kH = 3072, kCalls = 84, kRepeats = 40;
    std::vector<int> widths;
    const bool matrices = argc > 1 && std::string(argv[1]) == "dense";
    for (int i = matrices ? 2 : 1; i < argc; ++i) { widths.push_back(std::stoi(argv[i])); }
    if (matrices) {
        dense(widths.empty() ? std::vector<int>{1, 2, 4, 8, 4096, 8192} : widths);
        return 0;
    }
    if (widths.empty()) { widths = {1, 2, 4, 8, 2048}; }
    const auto zeros = [](std::size_t bytes) {
        DeviceBuffer b(bytes);
        b.fill(0);
        return b;
    };
    const DeviceBuffer fn = zeros(std::size_t{kCalls} * 8 * kS * kH * 4), small = zeros(4096);
    const DeviceBuffer norms = zeros(std::size_t{kCalls} * 16 * kH * 2);
    std::vector<bench::PackedQuantizedWeight> gates;
    for (int i = 0; i < 4; ++i) { gates.push_back(bench::make_fp8_weight(16384, kH)); }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::printf("op,T,us_per_call,us_per_token\n");
    for (const int T : widths) {
        const std::size_t n   = T;
        DeviceBuffer residual = zeros(n * kS * kH * 2), x = zeros(n * kH * 2), y = zeros(n * kH * 2), y2 = zeros(n * kH * 2);
        DeviceBuffer gains = zeros(n * 16), next = zeros(n * 16), table = zeros(n * 1536 * 2);
        DeviceBuffer rows = zeros(n * 1536 * 2), projected = zeros(n * 5 * kH * 2);
        DeviceArena workspace(ops::ihc_workspace_capacity_bytes(T));
        Tensor r(residual.p, DType::BF16, {kS * kH, T}), xt(x.p, DType::BF16, {kH, T}), g(gains.p, DType::FP32, {kS, T});
        Tensor g2(next.p, DType::FP32, {kS, T}), rt(rows.p, DType::BF16, {1536, T});
        const Tensor yt(y.p, DType::BF16, {kH, T}), y2t(y2.p, DType::BF16, {kH, T});
        const ops::IhcParams params;
        const auto measure = [&](const char* name, auto&& call) {
            bench::TimedGraph graph;
            graph.capture(stream, [&](cudaStream_t) {
                for (int i = 0; i < kCalls; ++i) {
                    call(static_cast<float*>(fn.p) + static_cast<std::size_t>(i) * 8 * kS * kH,
                         static_cast<std::uint16_t*>(norms.p) + static_cast<std::size_t>(i) * 16 * kH);
                }
            });
            std::vector<double> us;
            for (int i = 0; i < kRepeats + 5; ++i) {
                const double v = graph.launch_timed(stream);
                if (i >= 5) { us.push_back(v); }
            }
            std::sort(us.begin(), us.end());
            const double per_call = us[us.size() / 2] / kCalls;
            std::printf("%s,%d,%.3f,%.4f\n", name, T, per_call, per_call / T);
        };
        const auto mixer = [&](float* f, int count) {
            return ops::IhcMixer{Tensor(f, DType::FP32, {kS * kH, count}), Tensor(small.p, DType::FP32, {count}),
                                 Tensor(small.p, DType::FP32, {count / kS})};
        };
        const auto block = [&](std::uint16_t* w, int at, int count) {
            return Tensor(w + static_cast<std::size_t>(at) * kH, DType::BF16, {kH, count});
        };
        measure("ihc_read", [&](float* f, std::uint16_t* w) {
            ops::ihc_read(r, nullptr, mixer(f, 8), block(w, 0, 1), params, xt, g, workspace, stream);
        });
        measure("ihc_write_read", [&](float* f, std::uint16_t* w) {
            const Tensor post = block(w, 1, 1);
            const ops::IhcUpdate update{&yt, &y2t, &post, &g};
            ops::ihc_read(r, &update, mixer(f, 8), block(w, 0, 1), params, xt, g2, workspace, stream);
        });
        measure("ihc_write", [&](float*, std::uint16_t* w) {
            const Tensor post = block(w, 1, 1);
            ops::ihc_write(r, ops::IhcUpdate{&yt, nullptr, &post, &g}, params, workspace, stream);
        });
        measure("ihc_collapse", [&](float* f, std::uint16_t* w) {
            ops::ihc_collapse(r, nullptr, mixer(f, 4), block(w, 0, 1), params, xt, workspace, stream);
        });
        measure("engram_lookup_norm", [&](float*, std::uint16_t* w) {
            ops::engram_lookup_norm(Tensor(table.p, DType::BF16, {96, 16, T}), nullptr,
                                    Tensor(w, DType::BF16, {96, 16}), 1.1920929e-7F, rt, stream);
        });
        measure("engram_gate", [&](float*, std::uint16_t* w) {
            ops::engram_gate(Tensor(projected.p, DType::BF16, {5 * kH, T}),
                             {block(w, 0, 5), block(w, 5, 4), block(w, 9, 4), block(w, 13, 1), block(w, 5, 4)}, nullptr,
                             1.1920929e-7F, r, stream);
        });
        DeviceBuffer values = zeros(n * 16384 * 2);
        Tensor v(values.p, DType::BF16, {16384, T});
        std::size_t next_gate = 0;
        DeviceBuffer logits = zeros(n * 16384 * 2);
        Tensor lt(logits.p, DType::BF16, {16384, T});
        measure("output_gate_two_ops", [&](float*, std::uint16_t*) {
            ops::linear(xt, gates[next_gate++ % gates.size()].weight, lt, stream);
            ops::sigmoid_mul(lt, v, stream);
        });
        measure("output_gate_linear_only", [&](float*, std::uint16_t*) {
            ops::linear(xt, gates[next_gate++ % gates.size()].weight, v, stream);
        });
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
