// ops::engram_lookup_norm and ops::engram_gate against the FP64 formulas of
// include/infernix/ops/engram_gate.h.
//
// Criteria, fixed from the arithmetic before any run (u = 2^-24, L(n) = 4 sqrt(n) u). A BF16 result adds
// h(v) = 2^(floor(log2 v) - 8), half a BF16 step at v = |ref| + (the other terms):
//   lookup    h + (L(96) + 10u) |ref|: all terms of the mean square are positive
//   dot       ed = (L(3072) + 24u) sum|terms| / sqrt(H)
//   gate      half-width of ss(dot +- ed) over 4, plus 6u: ss(x) = sign(x) sqrt(max(|x|, 1e-6)) is steep
//             at zero, so the interval is evaluated and not a derivative
//   residual  h + tg |signal| + |gate + scale| (L(3072) + 16u) |signal| + 4u (|R| + |scale signal|)
// Also checked bit for bit: a column's independence of T and of the other columns, columns with live = 0,
// graph replay.
//
// engram_gate_golden (needs INFERNIX_HY4_FIXTURES, hy4_flash_fixtures.h; the checkpoint's layer-1 Engram
// tensors come from weights/layers.safetensors): the whole layer runs on real rows, residuals and weights and
// is compared with the fixture's expectations, as are its columns divided into narrower calls. A BF16 result
// adds h. The gate's input is W e + b with the fixture's own e, formed in FP64 and rounded to BF16:
// half a step per element, carried through the norms, the dot product (a sum of independent errors, 4 sigma)
// and the gate interval.

#include "hy4_flash_fixtures.h"
#include "infernix/ops/engram_gate.h"
#include "ops/hy4_flash/safetensors_fixture.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::Tensor;
namespace ops = infernix::ops;

constexpr int kS = 4, kH = 3072, kHeads = 16, kD = 96;
constexpr double kU = 0x1p-24, kBf16 = 0x1p-8, kEps = 0x1p-23;
double L(double n) { return 4.0 * std::sqrt(n) * kU; }

int failures = 0;

void verdict(const std::string& label, double ratio) {
    std::printf("%-44s error/criterion %.3f%s\n", label.c_str(), ratio, ratio <= 1.0 ? "" : "  FAIL");
    failures += !(ratio <= 1.0);
}
void expect(bool ok, const std::string& label) {
    if (!ok) {
        std::printf("%-44s FAIL\n", label.c_str());
        ++failures;
    }
}
double ratio_of(double got, double ref, double tol) { return std::isfinite(got) ? std::fabs(got - ref) / tol : HUGE_VAL; }

std::vector<float> normal(std::size_t n, float mean, float sigma, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(mean, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = d(rng); }
    t::round_to_bf16(v);
    return v;
}

// Every width against the widest call, and that one against the oracle.
void lookup_norm() {
    constexpr int kMax = 300, kRow = kHeads * kD;
    std::vector<float> value = normal(static_cast<std::size_t>(kMax) * kRow, 0.0F, 5e-3F, 9);
    // Absent rows; negative zeros; a tiny row, where eps dominates.
    std::fill_n(&value[3 * kRow], kRow, 0.0F);
    std::fill_n(&value[(5 * kHeads + 2) * kD], kD, -0.0F);
    for (int d = 0; d < kD; ++d) { value[(6 * kHeads + 1) * kD + d] = std::ldexp(static_cast<float>(d % 8), -22); }
    const std::vector<float> weight = normal(kRow, 1.0F, 0.3F, 11);
    const DeviceBuffer w            = t::to_device_bf16(weight);
    std::vector<double> whole;
    for (const int T : {kMax, 1, 2, 4, 8, 17}) {
        const std::size_t n  = static_cast<std::size_t>(T) * kRow;
        const DeviceBuffer r = t::to_device_bf16({value.begin(), value.begin() + static_cast<std::ptrdiff_t>(n)});
        DeviceBuffer out(n * 2);
        out.fill(0x7F);
        Tensor o(out.p, DType::BF16, {kRow, T});
        ops::engram_lookup_norm(Tensor(r.p, DType::BF16, {kD, kHeads, T}), Tensor(w.p, DType::BF16, {kD, kHeads}),
                                static_cast<float>(kEps), o, nullptr);
        t::cuda_synchronize();
        const auto got = t::from_device_bf16(out, n);
        if (!whole.empty()) {
            expect(std::equal(got.begin(), got.end(), whole.begin()), "lookup T=" + std::to_string(T) + " equals the T=300 columns");
            continue;
        }
        whole        = got;
        double worst = 0;
        for (std::size_t row = 0; row < static_cast<std::size_t>(T) * kHeads; ++row) {
            double square = 0;
            for (int d = 0; d < kD; ++d) { square += static_cast<double>(value[row * kD + d]) * value[row * kD + d]; }
            for (int d = 0; d < kD; ++d) {
                const double ref = value[row * kD + d] / std::sqrt(square / kD + kEps) * weight[row % kHeads * kD + d];
                const double bare = (L(kD) + 10 * kU) * std::fabs(ref);
                worst = std::max(worst, ratio_of(got[row * kD + d], ref, bare + t::bf16_half_step(std::fabs(ref) + bare)));
            }
        }
        verdict("lookup", worst);
    }
}

struct GateCase {
    std::vector<float> projected, residual, bias, key_norm, query_norm, pre_gamma, scales;
    std::vector<int> live;
};

std::vector<double> run_gate(const GateCase& c, int T, bool use_live, bool graph) {
    const auto head = [&](const std::vector<float>& v, int width) {
        return t::to_device_bf16({v.begin(), v.begin() + static_cast<std::ptrdiff_t>(T) * width});
    };
    const DeviceBuffer p = head(c.projected, (kS + 1) * kH), b = t::to_device_bf16(c.bias), k = t::to_device_bf16(c.key_norm);
    const DeviceBuffer q = t::to_device_bf16(c.query_norm), g = t::to_device_bf16(c.pre_gamma), s = t::to_device_bf16(c.scales);
    const DeviceBuffer l = t::to_device_i32(std::vector<int>(c.live.begin(), c.live.begin() + T));
    DeviceBuffer r       = head(c.residual, kS * kH);
    const ops::EngramGateWeights w{Tensor(b.p, DType::BF16, {kH, kS + 1}), Tensor(k.p, DType::BF16, {kH, kS}),
                                   Tensor(q.p, DType::BF16, {kH, kS}), Tensor(g.p, DType::BF16, {kH}),
                                   Tensor(s.p, DType::BF16, {kH, kS})};
    const Tensor pt(p.p, DType::BF16, {(kS + 1) * kH, T}), lt(l.p, DType::I32, {T});
    Tensor rt(r.p, DType::BF16, {kS * kH, T});
    cudaStream_t stream = nullptr;
    t::cuda_check(cudaStreamCreate(&stream), "stream");
    const auto body = [&] { ops::engram_gate(pt, w, use_live ? &lt : nullptr, static_cast<float>(kEps), rt, stream); };
    if (graph) {
        cudaGraph_t captured = nullptr;
        cudaGraphExec_t exec = nullptr;
        t::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        body();
        t::cuda_check(cudaStreamEndCapture(stream, &captured), "end capture");
        t::cuda_check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
        t::cuda_check(cudaGraphLaunch(exec, stream), "launch");
        t::cuda_synchronize(stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(captured);
    } else {
        body();
        t::cuda_synchronize(stream);
    }
    cudaStreamDestroy(stream);
    return t::from_device_bf16(r, static_cast<std::size_t>(T) * kS * kH);
}

double signed_root(double x) { return x == 0.0 ? 0.0 : std::copysign(std::sqrt(std::max(std::fabs(x), 1e-6)), x); }

void gate() {
    constexpr int kMax = 130;
    GateCase c;
    c.projected  = normal(static_cast<std::size_t>(kMax) * (kS + 1) * kH, 0.0F, 1.5F, 20);
    c.residual   = normal(static_cast<std::size_t>(kMax) * kS * kH, 0.0F, 4.0F, 21);
    c.bias       = normal((kS + 1) * kH, 0.0F, 0.1F, 22);
    c.key_norm   = normal(kS * kH, 1.0F, 0.2F, 23);
    c.query_norm = normal(kS * kH, 1.0F, 0.2F, 24);
    c.pre_gamma  = normal(kH, 0.3F, 0.1F, 25);
    c.scales     = normal(kS * kH, 0.1F, 0.3F, 26);
    // Keys correlated with the queries over both signs, so the gates cover their range.
    for (int col = 0; col < kMax; ++col) {
        for (int s = 0; s < kS; ++s) {
            const float mix = 0.4F * std::sin(static_cast<float>(col * kS + s));
            for (int d = 0; d < kH; ++d) {
                c.projected[(static_cast<std::size_t>(col) * (kS + 1) + s) * kH + d] +=
                    mix * c.residual[(static_cast<std::size_t>(col) * kS + s) * kH + d];
            }
        }
        c.live.push_back(col % 7 != 6);
    }
    std::fill_n(&c.residual[kS * kH], kH, 0.0F); // a zero query: dot = 0, gate = 1/2
    t::round_to_bf16(c.projected);

    const auto got = run_gate(c, kMax, false, false);
    double worst = 0, low = 1, high = 0;
    for (int col = 0; col < kMax; ++col) {
        const float* value = &c.projected[(static_cast<std::size_t>(col) * (kS + 1) + kS) * kH];
        double vv          = 0;
        for (int d = 0; d < kH; ++d) { vv += std::pow(static_cast<double>(value[d]) + c.bias[kS * kH + d], 2); }
        const double iv = 1.0 / std::sqrt(vv / kH + kEps);
        for (int s = 0; s < kS; ++s) {
            const float* key       = &c.projected[(static_cast<std::size_t>(col) * (kS + 1) + s) * kH];
            const std::size_t base = (static_cast<std::size_t>(col) * kS + s) * kH;
            double kk = 0, qq = 0, dot = 0, mag = 0;
            for (int d = 0; d < kH; ++d) {
                const double k    = static_cast<double>(key[d]) + c.bias[s * kH + d], q = c.residual[base + d];
                const double term = k * c.key_norm[s * kH + d] * q * c.query_norm[s * kH + d];
                kk += k * k;
                qq += q * q;
                dot += term;
                mag += std::fabs(term);
            }
            const double unit = 1.0 / std::sqrt((kk / kH + kEps) * (qq / kH + kEps) * kH);
            dot *= unit;
            const double ed = (L(kH) + 24 * kU) * mag * unit, root = signed_root(dot);
            const double open = 1.0 / (1.0 + std::exp(-root));
            const double tg = std::max(std::fabs(signed_root(dot + ed) - root), std::fabs(signed_root(dot - ed) - root)) / 4 + 6 * kU;
            low  = std::min(low, open);
            high = std::max(high, open);
            for (int d = 0; d < kH; ++d) {
                const double signal = c.pre_gamma[d] * iv * (static_cast<double>(value[d]) + c.bias[kS * kH + d]);
                const double scale = c.scales[s * kH + d], before = c.residual[base + d];
                const double ref = before + (open + scale) * signal;
                const double bare = tg * std::fabs(signal) +
                                   std::fabs(open + scale) * (L(kH) + 16 * kU) * std::fabs(signal) +
                                   4 * kU * (std::fabs(before) + std::fabs(scale * signal));
                const double tol = bare + t::bf16_half_step(std::fabs(ref) + bare);
                worst = std::max(worst, ratio_of(got[base + d], ref, tol));
            }
        }
    }
    verdict("gate residual", worst);
    std::printf("gates span %.3f to %.3f\n", low, high);
    expect(low < 0.4 && high > 0.6, "the fixture exercises both gate signs");

    for (const int T : {1, 2, 4, 8, 17, 129}) {
        const auto part = run_gate(c, T, false, T <= 2);
        expect(std::equal(part.begin(), part.end(), got.begin()), "gate T=" + std::to_string(T) + " equals the T=130 columns");
    }
    const auto masked = run_gate(c, kMax, true, false);
    for (int col = 0; col < kMax; ++col) {
        bool same = true;
        for (std::size_t i = static_cast<std::size_t>(col) * kS * kH; i < static_cast<std::size_t>(col + 1) * kS * kH; ++i) {
            same &= masked[i] == (c.live[col] ? got[i] : static_cast<double>(c.residual[i]));
        }
        expect(same, "live mask column " + std::to_string(col));
    }
}

void golden(const std::string& fixtures, const std::string& weights) {
    const std::string set = "layer1.bf16."; // the fixture's row format
    t::SafetensorsFixture f(fixtures + "/engram.safetensors"), w(weights);
    const std::string prefix = "model.layers.1.engram_layer.";
    const auto narrow        = [](const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); };
    const auto rows          = f.values(set + "table_rows");
    constexpr int kRow       = kHeads * kD;
    const int T              = static_cast<int>(rows.size() / kRow);

    std::vector<float> weight;
    const auto append = [&](std::vector<float>& to, const std::string& name) {
        const auto v = w.values(prefix + name);
        to.insert(to.end(), v.begin(), v.end());
    };
    for (int h = 0; h < kHeads; ++h) { append(weight, "lookup_per_head_norms." + std::to_string(h) + ".weight"); }
    const DeviceBuffer c = t::to_device_bf16(narrow(rows)), lw = t::to_device_bf16(weight);
    DeviceBuffer out(static_cast<std::size_t>(T) * kRow * 2);
    Tensor o(out.p, DType::BF16, {kRow, T});
    ops::engram_lookup_norm(Tensor(c.p, DType::BF16, {kD, kHeads, T}), Tensor(lw.p, DType::BF16, {kD, kHeads}),
                            static_cast<float>(kEps), o, nullptr);
    t::cuda_synchronize();
    const auto e = t::from_device_bf16(out, static_cast<std::size_t>(T) * kRow), want = f.values(set + "normed_rows");
    const auto slack = f.values(set + "tol_normed_rows");
    double worst = 0;
    for (std::size_t i = 0; i < e.size(); ++i) {
        double tol = slack[i];
        tol += t::bf16_half_step(std::fabs(want[i]) + tol);
        worst = std::max(worst, ratio_of(e[i], want[i], tol));
    }
    verdict("golden layer 1 lookup norm", worst);
    for (const int step : {1, 3, 4, 8}) {
        for (int first = 0; first < T; first += step) {
            const int n              = std::min(step, T - first);
            const std::size_t at     = static_cast<std::size_t>(first) * kRow;
            DeviceBuffer piece(static_cast<std::size_t>(n) * kRow * 2);
            Tensor po(piece.p, DType::BF16, {kRow, n});
            ops::engram_lookup_norm(Tensor(static_cast<std::uint16_t*>(c.p) + at, DType::BF16, {kD, kHeads, n}),
                                    Tensor(lw.p, DType::BF16, {kD, kHeads}), static_cast<float>(kEps), po, nullptr);
            t::cuda_synchronize();
            const auto part = t::from_device_bf16(piece, static_cast<std::size_t>(n) * kRow);
            expect(std::equal(part.begin(), part.end(), e.begin() + static_cast<std::ptrdiff_t>(at)),
                   "golden lookup in calls of " + std::to_string(step));
        }
    }

    GateCase g;
    std::vector<std::vector<double>> matrices;
    for (int s = 0; s <= kS; ++s) {
        const std::string name = s < kS ? "key_projs." + std::to_string(s) : "value_proj";
        matrices.push_back(w.values(prefix + name + ".weight"));
        append(g.bias, name + ".bias");
        if (s < kS) {
            append(g.key_norm, "norm_key." + std::to_string(s) + ".weight");
            append(g.query_norm, "norm_query." + std::to_string(s) + ".weight");
            append(g.scales, "unified_per_hc_scales." + std::to_string(s));
        }
    }
    append(g.pre_gamma, "unified_pre_gamma");
    g.residual = narrow(f.values("layer1.streams"));
    g.live.assign(static_cast<std::size_t>(T), 1);
    const std::size_t width = static_cast<std::size_t>(kS + 1) * kH;
    g.projected.resize(width * T);
    std::vector<double> error(width * T), full(width * T); // of p = W e + b, against the unrounded chain
    for (int col = 0; col < T; ++col) {
        const double* x = &want[static_cast<std::size_t>(col) * kRow];
        for (std::size_t i = 0; i < width; ++i) {
            const double* row = &matrices[i / kH][i % kH * kRow];
            double sum = 0;
            for (int d = 0; d < kRow; ++d) { sum += row[d] * x[d]; }
            const std::size_t at = static_cast<std::size_t>(col) * width + i;
            g.projected[at]      = static_cast<float>(sum);
            full[at]             = sum + g.bias[i];
            error[at]            = t::bf16_half_step(sum) * (1 + 0x1p-20); // through one FP32 step
        }
    }
    t::round_to_bf16(g.projected);
    const auto got = run_gate(g, T, false, false), update = f.values(set + "residual"), own = f.values(set + "tol_residual");
    const auto gates = f.values(set + "gate"), signal = f.values(set + "signal");
    // The fixture's "residual" is what the layer adds; the op returns the sum with the streams.
    std::vector<double> ref(update.size());
    for (std::size_t i = 0; i < ref.size(); ++i) { ref[i] = g.residual[i] + update[i]; }
    worst            = 0;
    double low = 1, high = 0;
    for (int col = 0; col < T; ++col) {
        const auto rms = [&](const double* v) {
            double sum = 0;
            for (int d = 0; d < kH; ++d) { sum += v[d] * v[d]; }
            return std::sqrt(sum / kH);
        };
        const std::size_t value = static_cast<std::size_t>(col) * width + kS * kH;
        const double rv = rms(&full[value]), slip = rms(&error[value]) / rv;
        for (int s = 0; s < kS; ++s) {
            const std::size_t key = static_cast<std::size_t>(col) * width + s * kH, r = (static_cast<std::size_t>(col) * kS + s) * kH;
            const std::vector<double> q(g.residual.begin() + static_cast<std::ptrdiff_t>(r), g.residual.begin() + static_cast<std::ptrdiff_t>(r) + kH);
            const double unit = 1.0 / (rms(&full[key]) * rms(q.data()) * std::sqrt(kH));
            double dot = 0, noise = 0;
            for (int d = 0; d < kH; ++d) {
                const double gain = g.key_norm[s * kH + d] * q[d] * g.query_norm[s * kH + d] * unit;
                dot += full[key + d] * gain;
                noise += std::pow(error[key + d] * gain, 2);
            }
            const double ed = 4 * std::sqrt(noise) + std::fabs(dot) * rms(&error[key]) / rms(&full[key]), root = signed_root(dot);
            const double tg = std::max(std::fabs(signed_root(dot + ed) - root), std::fabs(signed_root(dot - ed) - root)) / 4;
            const double open = gates[static_cast<std::size_t>(col) * kS + s];
            low               = std::min(low, open);
            high              = std::max(high, open);
            for (int d = 0; d < kH; ++d) {
                const double sig = signal[static_cast<std::size_t>(col) * kH + d];
                const double ts  = std::fabs(g.pre_gamma[d]) * error[value + d] / rv + std::fabs(sig) * slip;
                const double bare = own[r + d] + tg * std::fabs(sig) + (std::fabs(open + g.scales[s * kH + d]) + tg) * ts +
                                    4 * kU * std::fabs(g.residual[r + d]);
                const double tol  = bare + t::bf16_half_step(std::fabs(ref[r + d]) + bare);
                worst = std::max(worst, ratio_of(got[r + d], ref[r + d], tol));
            }
        }
    }
    verdict("golden layer 1 residual", worst);
    for (const int step : {1, 3, 4, 8}) {
        for (int first = 0; first < T; first += step) {
            const int n    = std::min(step, T - first);
            GateCase piece = g;
            const auto cut = [&](std::vector<float>& v, std::size_t row) {
                v = {v.begin() + static_cast<std::ptrdiff_t>(first * row), v.begin() + static_cast<std::ptrdiff_t>((first + n) * row)};
            };
            cut(piece.projected, width);
            cut(piece.residual, static_cast<std::size_t>(kS) * kH);
            const auto part = run_gate(piece, n, false, false);
            expect(std::equal(part.begin(), part.end(), got.begin() + static_cast<std::ptrdiff_t>(first) * kS * kH),
                   "golden gate in calls of " + std::to_string(step));
        }
    }
    std::printf("golden gates span %.3f to %.3f\n", low, high);
}

} // namespace

INFERNIX_OP_TEST(engram_gate) {
    if (t::cuda_unavailable()) { return t::hy4_flash::skip_without_device(); }
    lookup_norm();
    gate();
    std::printf("engram_gate: %d failures\n", failures);
    return failures ? 1 : 0;
}

INFERNIX_OP_TEST(engram_gate_golden) {
    if (t::hy4_flash::fixtures().empty()) { return t::hy4_flash::skip_without_fixtures(); }
    if (t::cuda_unavailable()) { return t::hy4_flash::skip_without_device(); }
    golden(t::hy4_flash::fixtures(), t::hy4_flash::weights("layers.safetensors"));
    std::printf("engram_gate_golden: %d failures\n", failures);
    return failures ? 1 : 0;
}
