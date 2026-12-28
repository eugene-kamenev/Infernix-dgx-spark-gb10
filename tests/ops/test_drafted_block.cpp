// The parts of a DFly2.1 drafted block that have ops of their own (infernix/ops/drafted_block.h), against FP64 of the formulas
// in that header at every width a block uses. Bounds: u = 2^-24 a rounding along the longest path to a result, and half a
// step where the output is BF16. The group lists are exact.

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "infernix/ops/drafted_block.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint16_t to_bf16(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}
float from_bf16(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16U;
    float out                = 0;
    std::memcpy(&out, &bits, 4);
    return out;
}

// A device tensor that owns its storage.
struct Held {
    DeviceBuffer buffer;
    Tensor t;
    Held(DType type, std::initializer_list<std::int32_t> shape) {
        t      = Tensor(nullptr, type, shape);
        buffer = DeviceBuffer(t.bytes());
        t.data = buffer.p;
    }
    template <class T> void set(const std::vector<T>& v) {
        if (v.size() * sizeof(T) != t.bytes()) { throw std::logic_error("test upload has the wrong size"); }
        buffer.copy_from_host(v.data(), t.bytes());
    }
};
Held bf16(const std::vector<double>& v, std::initializer_list<std::int32_t> shape) {
    Held out(DType::BF16, shape);
    std::vector<std::uint16_t> bits(v.size());
    std::transform(v.begin(), v.end(), bits.begin(), [](double x) { return to_bf16(static_cast<float>(x)); });
    out.set(bits);
    return out;
}
Held fp32(const std::vector<double>& v, std::initializer_list<std::int32_t> shape) {
    Held out(DType::FP32, shape);
    out.set(std::vector<float>(v.begin(), v.end()));
    return out;
}
Held i32(const std::vector<std::int32_t>& v, std::initializer_list<std::int32_t> shape) {
    Held out(DType::I32, shape);
    out.set(v);
    return out;
}
std::vector<double> values(const Tensor& t) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> out(static_cast<std::size_t>(t.numel()));
    std::vector<std::byte> raw(t.bytes());
    CUDA_CHECK(cudaMemcpy(raw.data(), t.data, raw.size(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (t.dtype == DType::BF16) {
            std::uint16_t x = 0;
            std::memcpy(&x, raw.data() + 2 * i, 2);
            out[i] = from_bf16(x);
        } else if (t.dtype == DType::FP32) {
            float x = 0;
            std::memcpy(&x, raw.data() + 4 * i, 4);
            out[i] = x;
        } else {
            std::int32_t x = 0;
            std::memcpy(&x, raw.data() + 4 * i, 4);
            out[i] = x;
        }
    }
    return out;
}
std::vector<double> normal(std::size_t n, double sigma, std::mt19937_64& rng) {
    std::normal_distribution<double> g(0.0, sigma);
    std::vector<double> out(n);
    for (auto& x : out) { x = from_bf16(to_bf16(static_cast<float>(g(rng)))); } // exact in BF16 and FP32
    return out;
}
// Largest error of rounding a value of magnitude |v| to BF16's 8 significant bits.
double half_step(double v) {
    const double a = std::abs(v);
    return a < 0x1p-126 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(a) - 8);
}
constexpr double kU = 0x1p-24;

void test_groups(cudaStream_t s) {
    std::mt19937_64 rng(5);
    for (const int position : {1, 2, 3, 4, 5, 63, 64, 65, 2047, 2048, 2049, 2050, 32765}) {
        for (int width = 1; width <= 8; ++width) {
            const int rows = 1 + static_cast<int>(rng() % 8), row = static_cast<int>(rng() % rows), own = (position - 1) / 4;
            std::vector<std::int32_t> list(512 * rows, -7), count(rows, 1);
            const int n = 1 + std::min(own, own < 600 ? 511 : 100); // full lists at the middle positions
            for (int i = 0; i < n; ++i) { list[512 * row + i] = own - (n - 1 - i); }
            count[row]     = n;
            const Held l   = i32(list, {512, rows}), c = i32(count, {rows});
            Held g         = i32(std::vector<std::int32_t>(516 * width, -9), {516, width}), k = i32(std::vector<std::int32_t>(width, -9), {width});
            ops::drafted_block_groups(l.t, c.t, row, position, g.t, k.t, s);
            const auto got = values(g.t), counts = values(k.t);
            bool same      = true;
            for (int j = 0; j < width; ++j) {
                std::vector<std::int32_t> want(list.begin() + 512 * row, list.begin() + 512 * row + n);
                for (int e = own + 1; e <= (position + j) / 4; ++e) { want.push_back(e); }
                same &= counts[j] == static_cast<double>(want.size());
                for (int i = 0; i < 516; ++i) { same &= got[516 * j + i] == (i < static_cast<int>(want.size()) ? want[i] : -9); }
            }
            check(same, "group lists at position " + std::to_string(position) + ", width " + std::to_string(width));
        }
    }
}

void test_small_ops(cudaStream_t s) {
    std::mt19937_64 rng(6);
    constexpr int h = 3072;
    for (int width = 1; width <= 7; ++width) {
        const auto x0 = normal(h * width, 1, rng), f = normal(h, 2, rng), g0 = normal(h, 0.5, rng), g1 = normal(h, 0.5, rng), g2 = normal(h, 0.5, rng);
        Held x = bf16(x0, {h, width});
        const Held fused = bf16(f, {h}), a = bf16(g0, {h}), b = bf16(g1, {h}), c = bf16(g2, {h});
        const Tensor gates[3]{a.t, b.t, c.t};
        ops::drafted_block_fuse(fused.t, gates, x.t, s);
        const auto got = values(x.t);
        double worst   = 0;
        for (int r = 0; r < width; ++r) {
            const auto& g = r == 0 ? g0 : r == 1 ? g1 : g2;
            for (int d = 0; d < h; ++d) {
                const double want = x0[r * h + d] + (r < 3 ? g[d] * f[d] : 0.0);
                const double tol  = r < 3 ? half_step(want) + 2 * kU * (std::abs(x0[r * h + d]) + std::abs(g[d] * f[d])) : 0.0;
                worst             = std::max(worst, std::isfinite(got[r * h + d]) ? std::abs(got[r * h + d] - want) - tol : HUGE_VAL);
            }
        }
        check(worst <= 0, "fusion at width " + std::to_string(width));
    }
    {
        const auto a0 = normal(2 * h, 2, rng), b0 = normal(2 * h, 2, rng);
        const Held a = fp32(a0, {2 * h}), b = fp32(b0, {2 * h});
        Held out(DType::BF16, {h});
        ops::gated_sum(a.t, b.t, out.t, s);
        const auto got = values(out.t);
        bool ok        = true;
        for (int i = 0; i < h; ++i) {
            const double g = a0[i] + b0[i], u = a0[h + i] + b0[h + i], want = g / (1 + std::exp(-g)) * u;
            ok &= std::abs(got[i] - want) <= half_step(want) + 8 * kU * std::abs(want);
        }
        check(ok, "gated sum");
    }
    constexpr int v = 1024, slots = 7;
    const auto base = normal(v, 3, rng), w = normal(v * 128, 0.05, rng), low = normal(128, 2, rng), scales = normal(slots, 1, rng),
               hidden = normal(h, 1, rng), cw = normal(h + 128, 0.02, rng), bias = normal(1, 1, rng);
    const Held dw = bf16(w, {128, v}), dl = bf16(low, {128}), ds = bf16(scales, {slots}), dh = bf16(hidden, {h}), dc = bf16(cw, {h + 128}), db = bf16(bias, {1});
    Weight output;
    output.qtype = QType::BF16;
    output.qdata = dw.t.data;
    output.n = v, output.k = 128;
    for (int slot = 0; slot < slots; ++slot) {
        Held logits = fp32(base, {v}); // in place, as the drafter uses it
        Held conf(DType::FP32, {1});
        ops::drafted_logits(logits.t, output, dl.t, ds.t, slot, dh.t, dc.t, db.t, logits.t, conf.t, s);
        const auto got = values(logits.t);
        bool ok        = true;
        for (int r = 0; r < v; ++r) {
            double sum = 0, size = 0;
            for (int i = 0; i < 128; ++i) { sum += w[r * 128 + i] * low[i], size += std::abs(w[r * 128 + i] * low[i]); }
            ok &= std::abs(got[r] - (base[r] + scales[slot] * sum)) <= 2 * kU * (std::abs(base[r]) + 2 * std::abs(scales[slot] * sum)) + 128 * kU * std::abs(scales[slot]) * size;
        }
        check(ok, "corrected logits of slot " + std::to_string(slot));
        double sum = bias[0], size = std::abs(bias[0]);
        for (int d = 0; d < h; ++d) { sum += cw[d] * hidden[d], size += std::abs(cw[d] * hidden[d]); }
        for (int i = 0; i < 128; ++i) { sum += cw[h + i] * scales[slot] * low[i], size += std::abs(cw[h + i] * scales[slot] * low[i]); }
        // 13 terms a thread, 8 levels of the tree, the bias; a sigmoid turns an error e of its argument into at most e / 4
        check(std::abs(values(conf.t)[0] - 1 / (1 + std::exp(-sum))) <= 24 * kU * size / 4 + 4 * kU, "confidence of slot " + std::to_string(slot));
    }
}

} // namespace

INFERNIX_OP_TEST(drafted_block) {
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    try {
        test_groups(nullptr);
        test_small_ops(nullptr);
    } catch (const std::exception& e) { check(false, e.what()); }
    std::printf("drafted_block: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
