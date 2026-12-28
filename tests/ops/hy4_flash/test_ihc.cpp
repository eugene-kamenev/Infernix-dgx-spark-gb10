// ops::ihc_* against the FP64 formula of include/infernix/ops/ihc.h.
//
// Criteria, fixed from the arithmetic before any run (u = 2^-24). A BF16 result adds
// h(v) = 2^(floor(log2 v) - 8), half a BF16 step at the largest magnitude v = |ref| + (the other terms) that may
// have been rounded:
//   an FP32 sum of n products errs by at most L(n) sum|a b|, L(n) = 4 sqrt(n) u (probabilistic bound);
//   logit    e_i  = 6u sqrt(4H) (|sum fn R| + sqrt(sum (fn R)^2)) k |scale| + 6u (|m scale| + |base|)
//            (six standard deviations of an FP32 running sum whose partial sums stay below the bracket; L would
//            also accept fn rounded to BF16, which the test checks is rejected)
//   a, g     ta   = e/4 + 6u a;  tg = magnitude e/4 + 6u g
//   x        h + |norm| inv (sum_s (ta + 4u a) |R_s|) + |x| rho
//            rho  = (L(H) + 8u) kappa + sum_s ta |R_s| / |u|, kappa = (sum_s a |R_s|)^2 / |u|^2 (the input
//            norm comes from the streams' Gram matrix, whose terms may cancel)
//   R'       h + (tg + (L(H) + 10u) g) |yn| + 4u (|R| + |g yn|)
// Also checked bit for bit: a column's independence of T, of the other columns and of whether write and
// read run as one call; graph replay against the eager call; an untouched residual on a read.
//
// ihc_golden (needs INFERNIX_HY4_FIXTURES, hy4_flash_fixtures.h): the same calls run on real mixer
// weights and residuals and are compared with the fixture's independently computed expectations.

#include "hy4_flash_fixtures.h"
#include "infernix/ops/ihc.h"
#include "ops/hy4_flash/safetensors_fixture.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::Tensor;
namespace ops = infernix::ops;

constexpr int kS = 4, kH = 3072, kW = kS * kH;
constexpr double kU = 0x1p-24;
double L(double n) { return 4.0 * std::sqrt(n) * kU; }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

int failures = 0;
double worst = 0.0; // largest error / criterion seen

struct Verdict {
    double ratio = 0.0;
    std::string first;
    void see(double got, double ref, double tol, const char* what, std::size_t i) {
        const double r = std::isfinite(got) ? std::fabs(got - ref) / tol : HUGE_VAL;
        if (r > 1.0 && first.empty()) {
            char text[200];
            std::snprintf(text, sizeof text, "%s[%zu] got %.9g want %.9g tolerance %.3g", what, i, got, ref, tol);
            first = text;
        }
        ratio = std::max(ratio, r);
    }
    void close(const std::string& label) {
        std::printf("%-46s error/criterion %.3f%s%s\n", label.c_str(), ratio, first.empty() ? "" : "  FAIL ", first.c_str());
        worst = std::max(worst, ratio);
        failures += !first.empty();
    }
};

void expect(bool ok, const std::string& label) {
    if (!ok) {
        std::printf("%-46s FAIL\n", label.c_str());
        ++failures;
    }
}

struct Weights {
    std::vector<float> fn, base, scale; // rows S or 2S
    std::vector<float> norm, post_norm; // BF16 values
};

struct ReadRef {
    std::vector<double> x, tx, g, tg; // [T][H], [T][S]
};

// One column from the represented residual.
void read_column(const Weights& w, const double* r, double* x, double* tx, double* g, double* tg) {
    const int rows = static_cast<int>(w.base.size());
    double square  = 0;
    for (int j = 0; j < kW; ++j) { square += r[j] * r[j]; }
    const double k = 1.0 / std::sqrt(square / kW + 1e-5);
    double a[kS], ta[kS];
    for (int i = 0; i < rows; ++i) {
        double dot = 0, terms = 0;
        const float* f = &w.fn[static_cast<std::size_t>(i) * kW];
        for (int j = 0; j < kW; ++j) {
            dot += f[j] * r[j];
            terms += f[j] * r[j] * (f[j] * r[j]);
        }
        const double scale = w.scale[i / kS], z = dot * k * scale;
        const double e = 6 * kU * std::sqrt(static_cast<double>(kW)) * (std::fabs(dot) + std::sqrt(terms)) * k * std::fabs(scale) + 6 * kU * (std::fabs(z) + std::fabs(w.base[i]));
        const double p = sigmoid(z + w.base[i]);
        if (i < kS) {
            a[i]  = p + 1e-6;
            ta[i] = e / 4 + 6 * kU * a[i];
        } else {
            g[i - kS]  = 2 * p + 1e-6;
            tg[i - kS] = e / 2 + 6 * kU * g[i - kS];
        }
    }
    std::vector<double> u(kH), du(kH);
    double uu = 0, reach = 0, drift = 0;
    for (int s = 0; s < kS; ++s) {
        double ss = 0;
        for (int d = 0; d < kH; ++d) {
            const double v = r[s * kH + d];
            u[d] += a[s] * v;
            du[d] += (ta[s] + 4 * kU * a[s]) * std::fabs(v);
            ss += v * v;
        }
        reach += a[s] * std::sqrt(ss);
        drift += ta[s] * std::sqrt(ss);
    }
    for (const double v : u) { uu += v * v; }
    const double inv = 1.0 / std::sqrt(uu / kH + 1e-5), length = std::sqrt(uu + kH * 1e-5);
    const double rho = (L(kH) + 8 * kU) * (reach * reach) / (length * length) + drift / length;
    for (int d = 0; d < kH; ++d) {
        x[d]  = u[d] * inv * w.norm[d];
        tx[d] = std::fabs(w.norm[d]) * inv * du[d] + std::fabs(x[d]) * rho;
        tx[d] += t::bf16_half_step(std::fabs(x[d]) + tx[d]);
    }
}

ReadRef read_reference(const Weights& w, const std::vector<double>& r, int T) {
    ReadRef ref;
    const bool gains = w.base.size() == 2 * kS;
    ref.x.resize(static_cast<std::size_t>(T) * kH);
    ref.tx.resize(ref.x.size());
    ref.g.resize(static_cast<std::size_t>(T) * kS);
    ref.tg.resize(ref.g.size());
    for (int c = 0; c < T; ++c) {
        read_column(w, &r[static_cast<std::size_t>(c) * kW], &ref.x[static_cast<std::size_t>(c) * kH],
                    &ref.tx[static_cast<std::size_t>(c) * kH], gains ? &ref.g[static_cast<std::size_t>(c) * kS] : nullptr,
                    gains ? &ref.tg[static_cast<std::size_t>(c) * kS] : nullptr);
    }
    return ref;
}

void check_read(const std::string& label, const Weights& w, const std::vector<double>& residual, const std::vector<double>& x,
                const std::vector<double>& g, int T) {
    const ReadRef ref = read_reference(w, residual, T);
    Verdict v;
    for (std::size_t i = 0; i < x.size(); ++i) { v.see(x[i], ref.x[i], ref.tx[i], "x", i); }
    for (std::size_t i = 0; i < g.size(); ++i) { v.see(g[i], ref.g[i], ref.tg[i], "gain", i); }
    v.close(label);
}

// `tg` is the tolerance the gains themselves carry (zero when they are represented inputs).
void check_write(const std::string& label, const Weights& w, const std::vector<double>& before, const std::vector<double>& y,
                 const std::vector<double>* y2, const std::vector<double>& g, const std::vector<double>& after, int T) {
    Verdict v;
    for (int c = 0; c < T; ++c) {
        std::vector<double> yn(kH);
        double square = 0;
        for (int d = 0; d < kH; ++d) {
            const std::size_t i = static_cast<std::size_t>(c) * kH + d;
            yn[d]               = y[i] + (y2 ? (*y2)[i] : 0.0);
            square += yn[d] * yn[d];
        }
        const double inv = 1.0 / std::sqrt(square / kH + 1e-5);
        for (int s = 0; s < kS; ++s) {
            const double gain = g[static_cast<std::size_t>(c) * kS + s];
            for (int d = 0; d < kH; ++d) {
                const std::size_t i = static_cast<std::size_t>(c) * kW + s * kH + d;
                const double step   = gain * yn[d] * inv * w.post_norm[d], ref = before[i] + step;
                // An addend's cancellation: y + y2 is one FP32 rounding of the exact sum, inside L's margin.
                const double bare = (L(kH) + 14 * kU) * std::fabs(step) + 4 * kU * std::fabs(before[i]);
                v.see(after[i], ref, bare + t::bf16_half_step(std::fabs(ref) + bare), "residual", i);
            }
        }
    }
    v.close(label);
}

struct Case {
    std::vector<float> residual, y, y2, gains;
};

// Residuals as the model has them: four streams sharing a component, per-feature scales over two decades,
// a few outlier features; `cancel` makes stream 1 nearly the negative of stream 0.
Case make_case(int T, bool cancel, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n;
    Case c;
    c.residual.resize(static_cast<std::size_t>(T) * kW);
    c.y.resize(static_cast<std::size_t>(T) * kH);
    c.y2.resize(c.y.size());
    c.gains.resize(static_cast<std::size_t>(T) * kS);
    std::vector<float> feature(kH);
    for (auto& f : feature) { f = std::pow(10.0F, 0.6F * n(rng)) * 0.3F; }
    feature[17] = 90.0F;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kH; ++d) {
            const float common = n(rng);
            for (int s = 0; s < kS; ++s) {
                c.residual[static_cast<std::size_t>(t) * kW + s * kH + d] =
                    feature[d] * (common * (cancel && s == 1 ? -1.0F : 1.0F) + (cancel && s < 2 ? 0.01F : 0.7F) * n(rng)) * (1 + s);
            }
            c.y[static_cast<std::size_t>(t) * kH + d]  = 3.0F * n(rng);
            c.y2[static_cast<std::size_t>(t) * kH + d] = 0.5F * n(rng);
        }
        for (int s = 0; s < kS; ++s) { c.gains[static_cast<std::size_t>(t) * kS + s] = 2.0F * static_cast<float>(sigmoid(n(rng))); }
    }
    t::round_to_bf16(c.residual);
    t::round_to_bf16(c.y);
    t::round_to_bf16(c.y2);
    return c;
}

Weights make_weights(int rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n;
    Weights w;
    w.fn.resize(static_cast<std::size_t>(rows) * kW);
    for (auto& f : w.fn) { f = 0.02F * n(rng); } // logits of order one
    for (int i = 0; i < rows; ++i) { w.base.push_back(n(rng)); }
    for (int i = 0; i < rows / kS; ++i) { w.scale.push_back(0.7F + 0.3F * n(rng)); }
    for (int d = 0; d < kH; ++d) {
        w.norm.push_back(0.4F + 0.1F * n(rng));
        w.post_norm.push_back(0.2F + 0.1F * n(rng));
    }
    t::round_to_bf16(w.norm);
    t::round_to_bf16(w.post_norm);
    return w;
}

struct DeviceWeights {
    DeviceBuffer fn, base, scale, norm, post;
    ops::IhcMixer mixer;
    Tensor norm_t, post_t;
    explicit DeviceWeights(const Weights& w)
        : fn(t::to_device_f32(w.fn)), base(t::to_device_f32(w.base)), scale(t::to_device_f32(w.scale)),
          norm(t::to_device_bf16(w.norm)), post(t::to_device_bf16(w.post_norm)) {
        const int rows = static_cast<int>(w.base.size());
        mixer          = {Tensor(fn.p, DType::FP32, {kW, rows}), Tensor(base.p, DType::FP32, {rows}),
                          Tensor(scale.p, DType::FP32, {rows / kS})};
        norm_t         = Tensor(norm.p, DType::BF16, {kH});
        post_t         = Tensor(post.p, DType::BF16, {kH});
    }
};

enum class Form { Read, WriteRead, Write, Collapse, WriteCollapse };
const char* name(Form f) {
    constexpr const char* names[]{"read", "write+read", "write", "collapse", "write+collapse"};
    return names[static_cast<int>(f)];
}

struct Output {
    std::vector<double> residual, x, gains;
    bool operator==(const Output&) const = default;
};

Output run(Form form, const Case& c, const DeviceWeights& w, int T, bool addend, bool graph) {
    const auto head = [&](const std::vector<float>& v, int width) {
        return std::vector<float>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(T) * width);
    };
    DeviceBuffer residual = t::to_device_bf16(head(c.residual, kW)), y = t::to_device_bf16(head(c.y, kH));
    DeviceBuffer y2 = t::to_device_bf16(head(c.y2, kH)), gains_in = t::to_device_f32(head(c.gains, kS));
    DeviceBuffer x(static_cast<std::size_t>(T) * kH * 2), gains(static_cast<std::size_t>(T) * kS * 4);
    x.fill(0x7F);
    gains.fill(0x7F);
    infernix::DeviceArena workspace(ops::ihc_workspace_capacity_bytes(T));
    Tensor rt(residual.p, DType::BF16, {kW, T}), xt(x.p, DType::BF16, {kH, T}), gt(gains.p, DType::FP32, {kS, T});
    const Tensor yt(y.p, DType::BF16, {kH, T}), y2t(y2.p, DType::BF16, {kH, T}), git(gains_in.p, DType::FP32, {kS, T});
    const ops::IhcUpdate update{&yt, addend ? &y2t : nullptr, &w.post_t, &git};
    const ops::IhcParams params;
    cudaStream_t stream = nullptr;
    t::cuda_check(cudaStreamCreate(&stream), "stream");
    const auto body = [&] {
        switch (form) {
        case Form::Read: ops::ihc_read(rt, nullptr, w.mixer, w.norm_t, params, xt, gt, workspace, stream); break;
        case Form::WriteRead: ops::ihc_read(rt, &update, w.mixer, w.norm_t, params, xt, gt, workspace, stream); break;
        case Form::Write: ops::ihc_write(rt, update, params, workspace, stream); break;
        case Form::Collapse: ops::ihc_collapse(rt, nullptr, w.mixer, w.norm_t, params, xt, workspace, stream); break;
        case Form::WriteCollapse: ops::ihc_collapse(rt, &update, w.mixer, w.norm_t, params, xt, workspace, stream); break;
        }
    };
    if (graph) {
        cudaGraph_t g        = nullptr;
        cudaGraphExec_t exec = nullptr;
        t::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        body();
        t::cuda_check(cudaStreamEndCapture(stream, &g), "end capture");
        t::cuda_check(cudaGraphInstantiate(&exec, g, 0), "instantiate");
        t::cuda_check(cudaGraphLaunch(exec, stream), "launch");
        t::cuda_synchronize(stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    } else {
        body();
        t::cuda_synchronize(stream);
    }
    cudaStreamDestroy(stream);
    Output out;
    out.residual = t::from_device_bf16(residual, static_cast<std::size_t>(T) * kW);
    if (form != Form::Write) { out.x = t::from_device_bf16(x, static_cast<std::size_t>(T) * kH); }
    if (form == Form::Read || form == Form::WriteRead) { out.gains = t::from_device_f32(gains, static_cast<std::size_t>(T) * kS); }
    return out;
}

bool prefix(const std::vector<double>& part, const std::vector<double>& whole) {
    return part.size() <= whole.size() && std::equal(part.begin(), part.end(), whole.begin());
}
std::vector<double> widen(const std::vector<float>& v, std::size_t n) {
    return {v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n)};
}

void synthetic(bool cancel) {
    constexpr int kMax = 513;
    const Case c       = make_case(kMax, cancel, cancel ? 71U : 70U);
    const Weights block = make_weights(2 * kS, 5U), last = make_weights(kS, 6U);
    const DeviceWeights block_d(block), last_d(last);
    const std::string kind = cancel ? "cancelling " : "";
    for (const Form form : {Form::Read, Form::WriteRead, Form::Write, Form::Collapse, Form::WriteCollapse}) {
        const bool writes = form == Form::WriteRead || form == Form::Write || form == Form::WriteCollapse;
        const bool ends   = form == Form::Collapse || form == Form::WriteCollapse;
        const Weights& w        = ends ? last : block;
        const DeviceWeights& dw = ends ? last_d : block_d;
        for (const bool addend : {false, true}) {
            if (addend && !writes) { continue; }
            const std::string base = kind + name(form) + (addend ? " two-part" : "");
            const Output whole     = run(form, c, dw, kMax, addend, false);
            const auto before      = widen(c.residual, whole.residual.size());
            if (writes) {
                const auto y2 = widen(c.y2, c.y2.size());
                check_write(base + " residual", w, before, widen(c.y, c.y.size()), addend ? &y2 : nullptr,
                            widen(c.gains, c.gains.size()), whole.residual, kMax);
            } else {
                expect(whole.residual == before, base + " leaves the residual");
            }
            if (form != Form::Write) { check_read(base, w, whole.residual, whole.x, whole.gains, kMax); }
            // Every width gives the prefix of the widest call: 1 and 4 are the tiles, 16/17 the update-norm route.
            for (const int T : {1, 2, 3, 4, 5, 8, 15, 16, 17, 64, 512}) {
                const Output part = run(form, c, dw, T, addend, T == 1 || T == 5 || T == 17);
                expect(prefix(part.residual, whole.residual) && prefix(part.x, whole.x) && prefix(part.gains, whole.gains),
                       base + " T=" + std::to_string(T) + " equals the T=513 columns");
            }
            if (form == Form::WriteRead || form == Form::WriteCollapse) {
                Case stored = c;
                stored.residual.assign(whole.residual.begin(), whole.residual.end());
                const Output separate = run(form == Form::WriteRead ? Form::Read : Form::Collapse, stored, dw, kMax, addend, false);
                expect(separate == whole, base + " equals write, then read");
            }
        }
    }
}

// The gains' criterion must be sharp enough to see the mixer matrix rounded to BF16.
void rounded_mixer_is_rejected() {
    constexpr int T = 16;
    const Case c    = make_case(T, false, 90U);
    const Weights w = make_weights(2 * kS, 7U);
    Weights rounded = w;
    t::round_to_bf16(rounded.fn);
    const auto ratio = [&](const Weights& used) {
        const Output out  = run(Form::Read, c, DeviceWeights(used), T, false, false);
        const ReadRef ref = read_reference(w, out.residual, T);
        double worst_gain = 0;
        for (std::size_t i = 0; i < out.gains.size(); ++i) {
            worst_gain = std::max(worst_gain, std::isfinite(out.gains[i]) ? std::fabs(out.gains[i] - ref.g[i]) / ref.tg[i] : HUGE_VAL);
        }
        return worst_gain;
    };
    const double exact = ratio(w), mutant = ratio(rounded);
    std::printf("gains: error/criterion %.3f with fn in FP32, %.1f with fn rounded to BF16\n", exact, mutant);
    expect(exact <= 1.0, "gains within their criterion");
    expect(mutant > 1.0, "a BF16 mixer matrix is rejected");
}

std::vector<float> narrow(const std::vector<double>& v) { return {v.begin(), v.end()}; }

void golden(const std::string& directory) {
    t::SafetensorsFixture f(directory + "/ihc.safetensors");
    // The fixture's tolerances cover FP32 results; its pre_out precedes the input norm, so a unit norm weight
    // is used and the fixture's value is normalised here in FP64.
    const std::vector<float> ones(kH, 1.0F);
    const auto normalise = [](std::vector<double> v, std::vector<double>& tolerance) {
        for (std::size_t c = 0; c < v.size() / kH; ++c) {
            double square = 0, drift = 0;
            for (int d = 0; d < kH; ++d) {
                square += v[c * kH + d] * v[c * kH + d];
                drift += tolerance[c * kH + d] * tolerance[c * kH + d];
            }
            const double inv = 1.0 / std::sqrt(square / kH + 1e-5), slip = std::sqrt(drift / kH) * inv + 8 * kU + L(kH) * 4;
            for (int d = 0; d < kH; ++d) {
                double& x                = v[c * kH + d];
                x *= inv;
                double& own = tolerance[c * kH + d];
                own         = own * inv + std::fabs(x) * slip;
                own += t::bf16_half_step(std::fabs(x) + own);
            }
        }
        return v;
    };
    const auto compare = [](const std::string& label, const std::vector<double>& got, const std::vector<double>& ref,
                            const std::vector<double>& tolerance) {
        Verdict v;
        expect(got.size() == ref.size(), label + " extent");
        for (std::size_t i = 0; i < ref.size(); ++i) { v.see(got[i], ref[i], tolerance[i], label.c_str(), i); }
        v.close("golden " + label);
    };
    // The columns of the fixture divided into calls of 1, 3, 4 and 8 have the bits of the one wide call.
    const auto split = [](const std::string& label, Form form, const Case& c, const DeviceWeights& dw, const Output& whole, int T) {
        const auto part = [](const auto& v, int first, int count, int width) {
            const auto from = v.begin() + static_cast<std::ptrdiff_t>(first) * width;
            return std::decay_t<decltype(v)>(from, from + static_cast<std::ptrdiff_t>(count) * width);
        };
        for (const int step : {1, 3, 4, 8}) {
            for (int first = 0; first < T; first += step) {
                const int n = std::min(step, T - first);
                const Case piece{part(c.residual, first, n, kW), part(c.y, first, n, kH), part(c.y2, first, n, kH),
                                 part(c.gains, first, n, kS)};
                Output want{part(whole.residual, first, n, kW), {}, {}};
                if (!whole.x.empty()) { want.x = part(whole.x, first, n, kH); }
                if (!whole.gains.empty()) { want.gains = part(whole.gains, first, n, kS); }
                expect(run(form, piece, dw, n, false, false) == want,
                       "golden " + label + " in calls of " + std::to_string(step) + " at " + std::to_string(first));
            }
        }
    };
    for (const std::string tag : {"l0_attn", "l5_attn", "l3_mlp"}) {
        Weights w{narrow(f.values(tag + ".fn")), narrow(f.values(tag + ".base")), narrow(f.values(tag + ".scale")), ones, ones};
        const DeviceWeights dw(w);
        Case c;
        c.residual  = narrow(f.values(tag + ".streams"));
        const int T = static_cast<int>(c.residual.size() / kW);
        c.y         = narrow(f.values(tag + ".update"));
        c.y2.assign(c.y.size(), 0.0F);
        c.gains.assign(static_cast<std::size_t>(T) * kS, 0.0F);
        const Output out = run(Form::Read, c, dw, T, false, false);
        compare(tag + " gains", out.gains, f.values(tag + ".post_gain"), f.values(tag + ".tol_post_gain"));
        auto tolerance      = f.values(tag + ".tol_pre_out");
        const auto expected = normalise(f.values(tag + ".pre_out"), tolerance);
        compare(tag + " x", out.x, expected, tolerance);
        check_read("golden " + tag + " (own oracle)", w, widen(c.residual, c.residual.size()), out.x, out.gains, T);
        split(tag + " read", Form::Read, c, dw, out, T);
        // The real fn rounded to BF16 must fail the fixture's gains.
        Weights rounded = w;
        t::round_to_bf16(rounded.fn);
        const Output mutant = run(Form::Read, c, DeviceWeights(rounded), T, false, false);
        const auto gain = f.values(tag + ".post_gain"), gain_slack = f.values(tag + ".tol_post_gain");
        double seen = 0;
        for (std::size_t i = 0; i < gain.size(); ++i) { seen = std::max(seen, std::fabs(mutant.gains[i] - gain[i]) / gain_slack[i]); }
        std::printf("golden %s gains with fn rounded to BF16: %.1f\n", tag.c_str(), seen);
        expect(seen > 1.0, "golden " + tag + " rejects a BF16 fn");
        // One norm per stream instead of the shared one, in FP64: layers 3 and 5 must reject it. Layer 0's four
        // streams are equal, where both norms agree.
        seen = 0;
        for (int col = 0; col < T; ++col) {
            const float* r = &c.residual[static_cast<std::size_t>(col) * kW];
            double k[kS];
            for (int s = 0; s < kS; ++s) {
                double square = 0;
                for (int d = 0; d < kH; ++d) { square += std::pow(static_cast<double>(r[s * kH + d]), 2); }
                k[s] = 1.0 / std::sqrt(square / kH + 1e-5);
            }
            for (int s = 0; s < kS; ++s) {
                double m = 0;
                for (int j = 0; j < kW; ++j) { m += static_cast<double>(w.fn[static_cast<std::size_t>(kS + s) * kW + j]) * r[j] * k[j / kH]; }
                const std::size_t at = static_cast<std::size_t>(col) * kS + s;
                const double g       = 2 * sigmoid(m * w.scale[1] + w.base[kS + s]) + 1e-6;
                seen                 = std::max(seen, std::fabs(g - gain[at]) / gain_slack[at]);
            }
        }
        std::printf("golden %s gains with a norm per stream: %.3g\n", tag.c_str(), seen);
        if (tag != "l0_attn") { expect(seen > 1.0, "golden " + tag + " rejects a norm per stream"); }

        // The fixture's update is already normalised. The op normalises, so the gains carry the update's RMS:
        // gain rms * y / rms is the fixture's step, with one more FP32 rounding.
        Case step = c;
        std::vector<double> after = f.values(tag + ".post_out"), after_slack = f.values(tag + ".tol_post_out");
        for (int col = 0; col < T; ++col) {
            double square = 0;
            for (int d = 0; d < kH; ++d) { square += std::pow(static_cast<double>(c.y[static_cast<std::size_t>(col) * kH + d]), 2); }
            const double rms = std::sqrt(square / kH + 1e-5);
            for (int s = 0; s < kS; ++s) {
                const std::size_t g = static_cast<std::size_t>(col) * kS + s;
                step.gains[g]       = static_cast<float>(gain[g] * rms);
                for (int d = 0; d < kH; ++d) {
                    const std::size_t i = g * kH + d;
                    const double delta  = std::fabs(gain[g] * c.y[static_cast<std::size_t>(col) * kH + d]);
                    after_slack[i] += (L(kH) + 14 * kU) * delta + 4 * kU * std::fabs(c.residual[i]);
                    after_slack[i] += t::bf16_half_step(std::fabs(after[i]) + after_slack[i]);
                }
            }
        }
        const Output written = run(Form::Write, step, dw, T, false, false);
        compare(tag + " residual after the update", written.residual, after, after_slack);
        split(tag + " write", Form::Write, step, dw, written, T);
    }
    Weights w{narrow(f.values("head.fn")), narrow(f.values("head.base")), narrow(f.values("head.scale")),
              narrow(f.values("head.norm")), ones};
    const DeviceWeights dw(w);
    Case c;
    c.residual  = narrow(f.values("head.streams"));
    const int T = static_cast<int>(c.residual.size() / kW);
    c.y.assign(static_cast<std::size_t>(T) * kH, 0.0F);
    c.y2 = c.y;
    c.gains.assign(static_cast<std::size_t>(T) * kS, 0.0F);
    const Output out    = run(Form::Collapse, c, dw, T, false, false);
    const auto expected = f.values("head.normed");
    auto tolerance      = f.values("head.tol_normed");
    for (std::size_t i = 0; i < tolerance.size(); ++i) { tolerance[i] += t::bf16_half_step(std::fabs(expected[i]) + tolerance[i]); }
    compare("head normed", out.x, expected, tolerance);
    split("head", Form::Collapse, c, dw, out, T);
}

} // namespace

INFERNIX_OP_TEST(ihc) {
    if (t::cuda_unavailable()) { return t::hy4_flash::skip_without_device(); }
    synthetic(false);
    synthetic(true);
    rounded_mixer_is_rejected();
    std::printf("ihc: %d failures, worst error/criterion %.3f\n", failures, worst);
    return failures ? 1 : 0;
}

INFERNIX_OP_TEST(ihc_golden) {
    if (t::hy4_flash::fixtures().empty()) { return t::hy4_flash::skip_without_fixtures(); }
    if (t::cuda_unavailable()) { return t::hy4_flash::skip_without_device(); }
    golden(t::hy4_flash::fixtures());
    std::printf("ihc_golden: %d failures, worst error/criterion %.3f\n", failures, worst);
    return failures ? 1 : 0;
}
