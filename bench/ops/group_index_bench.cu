// Device time of the compressed indexer: group_index_update and group_index_select (scoring and top-k), per
// layer. usage: infernix_group_index_bench [repeats]
// Each row: `columns` tokens ending at `context`, over a synthetic state of context / 4 groups. Times are
// "median/least". "top-k" is the last pass (at most 128 columns) of the select alone; TFLOP/s counts the scoring's
// 2 * 16 * 128 per column and earlier group over the whole select's least time.

#include "infernix/ops/group_index.h"
#include "ops/group_index/group_index_internal.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace infernix;
using infernix::test::cuda_check;

namespace {

DeviceBuffer noise(std::size_t values, std::uint32_t seed) {
    std::vector<std::uint16_t> v(values);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g;
    std::vector<std::uint16_t> pool(65536);
    for (auto& x : pool) { x = test::f32_to_bf16(g(rng)); }
    for (auto& x : v) { x = pool[rng() & 65535]; }
    DeviceBuffer b(values * 2);
    b.copy_from_host(v.data(), b.bytes);
    return b;
}
DeviceBuffer noise32(std::size_t values, std::uint32_t seed) {
    std::vector<float> v(values), pool(65536);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g;
    for (auto& x : pool) { x = g(rng); }
    for (auto& x : v) { x = pool[rng() & 65535]; }
    DeviceBuffer b(values * 4);
    b.copy_from_host(v.data(), b.bytes);
    return b;
}
template <class T>
DeviceBuffer filled(const std::vector<T>& v) {
    DeviceBuffer b(v.size() * sizeof(T));
    b.copy_from_host(v.data(), b.bytes);
    return b;
}

struct Time {
    double median, least;
};
// Microseconds per call over `repeats` runs, each a burst of `burst` calls between host synchronizations.
template <class F>
Time microseconds(int repeats, int burst, F&& f) {
    std::vector<double> t;
    for (int i = 0; i < repeats + 2; ++i) {
        cuda_check(cudaDeviceSynchronize(), "sync");
        const auto a = std::chrono::steady_clock::now();
        for (int k = 0; k < burst; ++k) { f(); }
        cuda_check(cudaDeviceSynchronize(), "sync");
        if (i >= 2) { t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / burst); }
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front()};
}

} // namespace

int main(int argc, char** argv) {
    const int repeats = argc > 1 ? std::atoi(argv[1]) : 15;
    constexpr int kMost = 131072, kWide = 8192, kPages = kMost / 64;
    DeviceBuffer keys = noise32(std::size_t{kWide} * 128, 1), queries = noise32(std::size_t{kWide} * 2048, 2), weights = noise32(kWide * 16, 3);
    DeviceBuffer pages = noise(std::size_t{kMost} * 32, 4), ring = noise32(64 * 128, 5), rope(64 * 12), norm = noise(128, 6);
    std::vector<float> matrix(128 * 128), row(512);
    std::mt19937 rng(7);
    std::normal_distribution<float> g;
    for (auto& x : matrix) { x = 0.1F * g(rng); }
    for (auto& x : row) { x = g(rng); }
    DeviceBuffer dm = filled(matrix), drow = filled(row);
    std::vector<std::int32_t> table(kPages);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    DeviceBuffer dtable = filled(table), drows = filled(std::vector<std::int32_t>{0});
    DeviceBuffer groups(std::size_t{kWide} * 2048), counts(kWide * 4);
    DeviceBuffer scratch(ops::group_index_select_workspace_bytes(kWide, kMost));
    const ops::GroupIndexWeights w{Tensor(norm.p, DType::BF16, {128}), Tensor(dm.p, DType::FP32, {128, 128}), Tensor(dm.p, DType::FP32, {128, 128}),
                                   Tensor(drow.p, DType::FP32, {128, 4}), Tensor(drow.p, DType::FP32, {128})};
    const ops::GroupIndexState state{Tensor(pages.p, DType::BF16, {32, 64, 1, kPages}), Tensor(ring.p, DType::FP32, {128, 64, 1}), Tensor(rope.p, DType::I32, {3, 64, 1})};
    std::printf("%8s %8s %17s %17s %17s %14s %8s\n", "context", "columns", "update us", "select us", "top-k pass us", "select us/col", "TFLOP/s");
    for (const int context : {4096, 32768, kMost}) {
        for (const int columns : {1, 2, 3, 4, 5, 6, 7, 8, 64, 4096, 8192}) {
            if (columns > context) { continue; }
            std::vector<std::int32_t> p(columns);
            std::iota(p.begin(), p.end(), context - columns);
            DeviceBuffer dp = filled(p);
            const ops::GroupIndexBatch batch{1, columns, Tensor(dp.p, DType::I32, {columns}), Tensor(drows.p, DType::I32, {1}), Tensor(dtable.p, DType::I32, {kPages, 1}), {}};
            Tensor out(groups.p, DType::I32, {512, columns}), n(counts.p, DType::I32, {columns});
            const int burst   = columns <= 64 ? 20 : 1, runs = columns <= 64 ? repeats : std::max(3, repeats / 3);
            const Time up   = microseconds(runs, burst, [&] { ops::group_index_update(Tensor(keys.p, DType::FP32, {128, columns}), w, state, batch); });
            const Time pick = microseconds(runs, burst, [&] {
                ops::group_index_select(Tensor(queries.p, DType::FP32, {2048, columns}), Tensor(weights.p, DType::FP32, {16, columns}), 1e7F, state, batch, context,
                                        {static_cast<std::byte*>(scratch.p), scratch.bytes}, out, n);
            });
            double pairs = 0;
            for (const int x : p) { pairs += x / 4 > 511 ? x / 4 : 0; }
            const int last   = (columns - 1) % 128 + 1;
            const auto place = ops::detail::group_index_score_place(columns, context);
            const std::size_t after = place.offset + ((static_cast<std::size_t>(std::min(columns, 128)) * place.stride * 4 + 255) / 256) * 256;
            const Time top   = microseconds(runs, burst, [&] {
                ops::detail::group_topk(static_cast<const std::int32_t*>(dp.p), columns, 0, 1, columns - last, last, reinterpret_cast<const float*>(static_cast<std::byte*>(scratch.p) + place.offset),
                                        place.stride, context / 4, static_cast<std::byte*>(scratch.p) + after, static_cast<std::int32_t*>(groups.p), static_cast<std::int32_t*>(counts.p), nullptr);
            });
            std::printf("%8d %8d %8.1f/%8.1f %8.1f/%8.1f %8.1f/%8.1f %14.3f %8.2f\n", context, columns, up.median, up.least, pick.median, pick.least, top.median, top.least,
                        pick.least / columns, pairs * 4096 / pick.least * 1e-6);
        }
    }
}
