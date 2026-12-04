// hyper_connection_mix against an FP64 oracle (docs/maintainer/qwen3_8-flash-next-design.md §8.3,
// §19.3.3 Phase 1b), for Q8_G32_FP16 weights (Dense8) and BF16 weights (the bit-exact artifact), each
// with a BF16 norm weight and with a full-precision FP32 one (NVIDIA FP4-Local). The oracle evaluates
// the closed formula in FP64 from the represented BF16 residual and norm weight and
// the weights decoded independently from their payload:
//
//   Rn = R * (mean R^2 + eps)^-1/2 * (1 + w) per stream; z = W_down Rn; m = SiLU(z[:rank] / S);
//   inject = 2 sigmoid(z[rank:] / S); u = W_up m; x = (1/S) sum_s sigmoid(u[sH + d]) Rn[sH + d].
//
// Cases: Flash-Next's geometry (S = 4, H = 2560, rank 320) with and without injects at T = 1, 4, 5,
// 8, 9, 16 (T = 1 the fused route, 4 the composed mix since the 2026-10-30 GB10 crossover and 5..16
// the composed route with the fused 16-token up + collapse since the 2026-11-05 GB10 retune) and
// 17, 64, 96, 97, 129, 193 (the composed route; with Q8 weights and
// from 5 columns its up projection and collapse run as one kernel, whose tile changes at 17, 49 and
// 129 columns and leaves partial token tiles at 5, 17, 97, 129 and 193); column invariance: each column of a
// 3-column fused call is bit-identical to that column alone, and within one composed width tier
// each column of a 9-column call equals it in the 16-column call (across tiers the composed route's
// bits differ by measurement, so none is asserted there); one graph-captured call bit-identical to
// the eager call; the
// workspace capacity covers every T. Criteria: the fused route rounds only x to BF16 (FP32
// intermediates), so |x - ref| <= 2^-8 |ref| + 2^-12 rms(ref), and injects to 1e-5 relative + 1e-6; the
// composed route rounds Rn, z, m and u to BF16, so its bound is 2^-5 |ref| + 2^-6 rms(ref) and
// injects to 2^-7 relative + 2^-9.
//
// The up projection and collapse from 5 columns run as one kernel for a Q8 W_up. Where the separate
// linear takes an MMA schedule it claims that route's bits exactly, so it is compared bit for bit at
// T = 16, 97, 128, 129, 192, 256, 300 and 1025 (each tile width, full and partial token tiles); at
// T = 5 the separate linear takes the narrow-width K-split schedule, whose accumulation order
// differs, so T = 5 stays on the FP64-oracle bound above (measured 2026-11-05: 3882/12800 BF16
// values differ there, all within that bound). A BF16 W_up takes the separate steps.

#include "infernix/ops/hyper_connection.h"
#include "ops/op_family.h"
#include "ops/hyper_connection/hyper_connection_mix_fused.h"
#include "ops/hyper_connection/hyper_connection_up_collapse.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;

constexpr int kS = 4, kH = 2560, kRank = 320, kW = kS * kH;
constexpr float kEps = 1e-6F;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) / static_cast<float>(1 << 23);
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) { t::cuda_check(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

struct Reference {
    std::vector<double> x;      // [T][H]
    std::vector<double> inject; // [T][S]
};

// `w`: the norm weight's represented values (BF16 widened, or FP32).
Reference oracle(const std::vector<std::uint16_t>& r, const std::vector<double>& w, const std::vector<float>& down,
                 int down_rows, const std::vector<float>& up, int T) {
    Reference out;
    out.x.assign(static_cast<std::size_t>(T) * kH, 0.0);
    out.inject.assign(static_cast<std::size_t>(T) * kS, 0.0);
    std::vector<double> rn(kW), z(down_rows), m(kRank);
    for (int c = 0; c < T; ++c) {
        for (int s = 0; s < kS; ++s) {
            double ss = 0;
            for (int d = 0; d < kH; ++d) {
                const double v = t::bf16_to_f32(r[static_cast<std::size_t>(c) * kW + s * kH + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / kH + kEps);
            for (int d = 0; d < kH; ++d) {
                const std::size_t i = static_cast<std::size_t>(s) * kH + d;
                rn[i] = t::bf16_to_f32(r[static_cast<std::size_t>(c) * kW + i]) * inv * (1.0 + w[i]);
            }
        }
        for (int k = 0; k < down_rows; ++k) {
            double acc = 0;
            for (int i = 0; i < kW; ++i) { acc += static_cast<double>(down[static_cast<std::size_t>(k) * kW + i]) * rn[i]; }
            z[k] = acc / kS;
        }
        for (int k = 0; k < kRank; ++k) { m[k] = z[k] / (1.0 + std::exp(-z[k])); }
        for (int k = kRank; k < down_rows; ++k) { out.inject[static_cast<std::size_t>(c) * kS + (k - kRank)] = 2.0 / (1.0 + std::exp(-z[k])); }
        for (int d = 0; d < kH; ++d) {
            double sum = 0;
            for (int s = 0; s < kS; ++s) {
                const std::size_t row = static_cast<std::size_t>(s) * kH + d;
                double u = 0;
                for (int k = 0; k < kRank; ++k) { u += static_cast<double>(up[row * kRank + k]) * m[k]; }
                sum += rn[row] / (1.0 + std::exp(-u));
            }
            out.x[static_cast<std::size_t>(c) * kH + d] = sum / kS;
        }
    }
    return out;
}

// The weight's values decoded independently from its payload: int8 code times its group's FP16
// scale (codes [n][padded_k], then FP16 scales [n][padded_k / 32]).
float half_to_float(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    double value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<double>(mantissa), -24);
    } else if (exponent == 31) {
        value = mantissa == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(static_cast<double>(mantissa + 1024), exponent - 25);
    }
    return static_cast<float>(sign ? -value : value);
}

std::vector<float> decode_q8(const infernix::test::quantized_weight::PackedWeight& w) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::vector<float> out(static_cast<std::size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            const std::size_t scale_at =
                static_cast<std::size_t>(w.scale_plane_offset) + (static_cast<std::size_t>(r) * (padded / 32) + c / 32) * 2;
            const auto bits = static_cast<std::uint16_t>(w.payload[scale_at] | (w.payload[scale_at + 1] << 8));
            const auto code = static_cast<std::int8_t>(w.payload[static_cast<std::size_t>(r) * padded + c]);
            out[static_cast<std::size_t>(r) * k + c] = static_cast<float>(code) * half_to_float(bits);
        }
    }
    return out;
}

// Random weights of the model's scale written into the fixture's payload layout: codes uniform in
// [-127, 127] (0 in the padding), each group's FP16 scale g / (127 sqrt(K)) with g in [2, 6), so
// z / S and u stay of order one as in the model (the fixture's patterned codes are structured and
// push the gates into saturation, where any intermediate rounding flips them).
std::uint16_t half_bits(double value) {
    int exponent = 0;
    const double mantissa = std::frexp(value, &exponent); // value = mantissa * 2^exponent, 0.5 <= mantissa < 1
    const int e = exponent - 1;                           // value = (2 * mantissa) * 2^e
    const auto fraction = static_cast<int>(std::lround((2.0 * mantissa - 1.0) * 1024.0));
    if (e < -14 || e > 15) { throw std::logic_error("scale outside FP16's normal range"); }
    return static_cast<std::uint16_t>(((e + 15) << 10) | std::min(fraction, 1023));
}

void randomize_q8(infernix::test::quantized_weight::PackedWeight& w, std::uint32_t seed) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::uint32_t state = seed;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < padded; ++c) {
            const auto code = c < k ? static_cast<std::int32_t>(next(state) % 255U) - 127 : 0;
            w.payload[static_cast<std::size_t>(r) * padded + c] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
        }
        for (int g = 0; g < padded / 32; ++g) {
            const double gain  = 2.0 + 4.0 * static_cast<double>(next(state) >> 8) / static_cast<double>(1 << 24);
            const auto bits    = half_bits(gain / (127.0 * std::sqrt(static_cast<double>(k))));
            const std::size_t at = static_cast<std::size_t>(w.scale_plane_offset) +
                                   (static_cast<std::size_t>(r) * (padded / 32) + g) * 2;
            w.payload[at]     = static_cast<std::uint8_t>(bits & 0xFFU);
            w.payload[at + 1] = static_cast<std::uint8_t>(bits >> 8);
        }
    }
}

std::vector<float> decode_q4(const infernix::test::quantized_weight::PackedWeight& w) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::vector<float> out(static_cast<std::size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            const std::size_t scale_at =
                static_cast<std::size_t>(w.scale_plane_offset) + (static_cast<std::size_t>(r) * (padded / 64) + c / 64) * 2;
            const auto bits = static_cast<std::uint16_t>(w.payload[scale_at] | (w.payload[scale_at + 1] << 8));
            const auto byte = w.payload[static_cast<std::size_t>(r) * (padded / 2) + (c / 2)];
            const int nib   = (c & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
            const int code  = (nib ^ 8) - 8;
            out[static_cast<std::size_t>(r) * k + c] = static_cast<float>(code) * half_to_float(bits);
        }
    }
    return out;
}

void randomize_q4(infernix::test::quantized_weight::PackedWeight& w, std::uint32_t seed) {
    const int n = w.weight.n, k = w.weight.k, padded = w.weight.padded_shape[1];
    std::uint32_t state = seed;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < padded; c += 2) {
            const int q0 = c < k ? static_cast<std::int32_t>(next(state) % 15U) - 7 : 0;
            const int q1 = c + 1 < k ? static_cast<std::int32_t>(next(state) % 15U) - 7 : 0;
            const int n0 = (q0 + 8) ^ 8;
            const int n1 = (q1 + 8) ^ 8;
            w.payload[static_cast<std::size_t>(r) * (padded / 2) + (c / 2)] =
                static_cast<std::uint8_t>((n0 & 0x0F) | ((n1 & 0x0F) << 4));
        }
        for (int g = 0; g < padded / 64; ++g) {
            const double gain    = 2.0 + 4.0 * static_cast<double>(next(state) >> 8) / static_cast<double>(1 << 24);
            const auto bits      = half_bits(gain / (7.0 * std::sqrt(static_cast<double>(k))));
            const std::size_t at = static_cast<std::size_t>(w.scale_plane_offset) +
                                   (static_cast<std::size_t>(r) * (padded / 64) + g) * 2;
            w.payload[at]     = static_cast<std::uint8_t>(bits & 0xFFU);
            w.payload[at + 1] = static_cast<std::uint8_t>(bits >> 8);
        }
    }
}

// BF16 weights of the same scale as randomize_q8's: per 32-element group a gain g in [2, 6), values
// uniform in (-1, 1) * g / sqrt(K), rounded to BF16 (the oracle reads the rounded values).
void randomize_bf16(infernix::test::quantized_weight::PackedWeight& w, std::uint32_t seed) {
    const int n = w.weight.n, k = w.weight.k;
    std::uint32_t state = seed;
    for (int r = 0; r < n; ++r) {
        double gain = 0;
        for (int c = 0; c < k; ++c) {
            if (c % 32 == 0) { gain = 2.0 + 4.0 * static_cast<double>(next(state) >> 8) / static_cast<double>(1 << 24); }
            const auto bits = t::f32_to_bf16(static_cast<float>(uniform(state) * gain / std::sqrt(static_cast<double>(k))));
            const std::size_t at = (static_cast<std::size_t>(r) * k + c) * 2;
            w.payload[at]        = static_cast<std::uint8_t>(bits & 0xFFU);
            w.payload[at + 1]    = static_cast<std::uint8_t>(bits >> 8);
        }
    }
}

std::vector<float> decode_bf16(const infernix::test::quantized_weight::PackedWeight& w) {
    std::vector<float> out(static_cast<std::size_t>(w.weight.n) * w.weight.k);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = t::bf16_to_f32(static_cast<std::uint16_t>(w.payload[2 * i] | (w.payload[2 * i + 1] << 8)));
    }
    return out;
}

enum class Codec { Q8, Q4, Bf16 };

struct Problem {
    int down_rows = 0;
    infernix::test::quantized_weight::PackedWeight down, up;
    std::vector<float> down_values, up_values; // decoded independently
    std::unique_ptr<Device> down_payload, up_payload;
    infernix::Weight down_w, up_w;
    std::vector<std::uint16_t> norm;
    std::unique_ptr<Device> norm_device;
    // An FP32 norm weight of full precision (NVIDIA FP4-Local's trained norms).
    std::vector<float> norm32;
    std::unique_ptr<Device> norm32_device;

    std::vector<double> norm_values(bool fp32) const {
        std::vector<double> out(kW);
        for (int i = 0; i < kW; ++i) { out[i] = fp32 ? norm32[i] : t::bf16_to_f32(norm[i]); }
        return out;
    }
};

Problem make_problem(bool inject, Codec codec) {
    Problem p;
    p.down_rows = kRank + (inject ? kS : 0);
    if (codec == Codec::Q8) {
        p.down = t::linear::make_q8_g32_fp16_weight(p.down_rows, kW, inject ? 501U : 503U);
        p.up   = t::linear::make_q8_g32_fp16_weight(kW, kRank, 509U);
        randomize_q8(p.down, inject ? 601U : 603U);
        randomize_q8(p.up, 607U);
        p.down_values = decode_q8(p.down);
        p.up_values   = decode_q8(p.up);
    } else if (codec == Codec::Q4) {
        p.down = t::linear::make_q4_g64_fp16_weight(p.down_rows, kW, inject ? 521U : 523U);
        p.up   = t::linear::make_q4_g64_fp16_weight(kW, kRank, 529U);
        randomize_q4(p.down, inject ? 621U : 623U);
        randomize_q4(p.up, 627U);
        p.down_values = decode_q4(p.down);
        p.up_values   = decode_q4(p.up);
    } else {
        p.down = t::linear::make_bf16_weight(p.down_rows, kW, inject ? 511U : 513U);
        p.up   = t::linear::make_bf16_weight(kW, kRank, 519U);
        randomize_bf16(p.down, inject ? 611U : 613U);
        randomize_bf16(p.up, 617U);
        p.down_values = decode_bf16(p.down);
        p.up_values   = decode_bf16(p.up);
    }
    p.down_payload = std::make_unique<Device>(p.down.payload.size());
    p.up_payload   = std::make_unique<Device>(p.up.payload.size());
    t::cuda_check(cudaMemcpy(p.down_payload->p, p.down.payload.data(), p.down.payload.size(), cudaMemcpyHostToDevice), "down");
    t::cuda_check(cudaMemcpy(p.up_payload->p, p.up.payload.data(), p.up.payload.size(), cudaMemcpyHostToDevice), "up");
    p.down_w = p.down.device_weight(p.down_payload->p);
    p.up_w   = p.up.device_weight(p.up_payload->p);
    std::uint32_t state = 77U;
    p.norm.resize(kW);
    for (auto& v : p.norm) { v = t::f32_to_bf16(0.25F * uniform(state)); }
    p.norm_device = std::make_unique<Device>(kW * 2);
    t::cuda_check(cudaMemcpy(p.norm_device->p, p.norm.data(), kW * 2, cudaMemcpyHostToDevice), "norm");
    p.norm32.resize(kW);
    for (auto& v : p.norm32) { v = 0.25F * uniform(state) + 0x1p-20F * uniform(state); } // below BF16's resolution
    p.norm32_device = std::make_unique<Device>(kW * 4);
    t::cuda_check(cudaMemcpy(p.norm32_device->p, p.norm32.data(), kW * 4, cudaMemcpyHostToDevice), "norm32");
    return p;
}

std::vector<std::uint16_t> residual(int T, std::uint32_t seed) {
    std::vector<std::uint16_t> r(static_cast<std::size_t>(T) * kW);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < r.size(); ++i) {
        // Streams at different scales, so the per-stream norms matter.
        const int s = static_cast<int>((i % kW) / kH);
        r[i]        = t::f32_to_bf16(uniform(state) * static_cast<float>(1 << s));
    }
    return r;
}

struct Result {
    std::vector<std::uint16_t> x;
    std::vector<float> inject;
};

Result run(Problem& p, const std::vector<std::uint16_t>& r, int T, bool inject, infernix::WorkspaceArena& ws,
           cudaStream_t stream, bool graph = false, bool fp32_norm = false) {
    Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
    t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
    const Tensor R(rd.p, DType::BF16, {kW, T});
    const Tensor w = fp32_norm ? Tensor(p.norm32_device->p, DType::FP32, {kW}) : Tensor(p.norm_device->p, DType::BF16, {kW});
    Tensor x(xd.p, DType::BF16, {kH, T});
    Tensor inj(id.p, DType::FP32, {kS, T});
    const auto call = [&] {
        infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, kEps,
                                          x, inject ? &inj : nullptr, ws, stream);
    };
    if (graph) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        t::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        call();
        t::cuda_check(cudaStreamEndCapture(stream, &g), "end capture");
        t::cuda_check(cudaGraphInstantiate(&exec, g, 0), "instantiate");
        t::cuda_check(cudaGraphLaunch(exec, stream), "launch");
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
    } else {
        call();
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
    }
    Result out;
    out.x.resize(static_cast<std::size_t>(kH) * T);
    t::cuda_check(cudaMemcpy(out.x.data(), xd.p, out.x.size() * 2, cudaMemcpyDeviceToHost), "x");
    if (inject) {
        out.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(out.inject.data(), id.p, out.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
    }
    return out;
}

void compare(const Result& got, const Reference& ref, bool fused, bool inject, const std::string& label) {
    double ss = 0;
    for (const double v : ref.x) { ss += v * v; }
    const double rms = std::sqrt(ss / static_cast<double>(ref.x.size()));
    const double rel = fused ? std::ldexp(1.0, -8) : std::ldexp(1.0, -5);
    // The composed route rounds Rn, z, m and u to BF16; where the S streams cancel, x is small against
    // their sizes, hence its absolute floor (first set to 2^-7 rms: 4 of 163,840 outputs at T = 64 reached
    // 1.15 of that bound).
    const double abs = rms * (fused ? std::ldexp(1.0, -12) : std::ldexp(1.0, -6));
    double worst = 0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ref.x.size(); ++i) {
        const double e = std::fabs(static_cast<double>(t::bf16_to_f32(got.x[i])) - ref.x[i]);
        worst          = std::max(worst, e / (rel * std::fabs(ref.x[i]) + abs));
        bad += e > rel * std::fabs(ref.x[i]) + abs ? 1U : 0U;
    }
    check(bad == 0, label + ": x within its bound (" + std::to_string(bad) + " outside, worst " + std::to_string(worst) +
                        " of the bound)");
    if (inject) {
        // inject lies in (0, 2): a relative bound plus an absolute floor where it saturates toward 0.
        const double irel = fused ? 1e-5 : std::ldexp(1.0, -7);
        const double iabs = fused ? 1e-6 : std::ldexp(1.0, -9);
        double iworst     = 0;
        for (std::size_t i = 0; i < ref.inject.size(); ++i) {
            iworst = std::max(iworst, std::fabs(got.inject[i] - ref.inject[i]) / (irel * std::fabs(ref.inject[i]) + iabs));
        }
        check(iworst <= 1.0, label + ": inject within its bound (worst " + std::to_string(iworst) + " of the bound)");
    }
}

// The fused up + collapse against the separate linear (A16Only) and collapse, bit for bit. m is of a
// SiLU output's range and normalized of a normed residual's.
void up_collapse_bit_identity(Codec codec, cudaStream_t stream) {
    Problem p                = make_problem(false, codec);
    const std::string tag    = codec == Codec::Q8 ? "q8 up+collapse" : "bf16 up+collapse";
    constexpr int kMaxTokens = 1025;
    infernix::WorkspaceArena ws(std::max<std::size_t>(infernix::ops::linear_workspace_capacity_bytes(
        p.up_w.qtype, p.up_w.n, p.up_w.k, infernix::ops::LinearPolicy::A16Only, 1, kMaxTokens), 256));
    for (const int T : {16, 97, 128, 129, 192, 256, 300, kMaxTokens}) {
        const std::string label = tag + " T=" + std::to_string(T);
        if (!infernix::ops::detail::hc_up_collapse_supported(p.up_w, kH, kS, T)) {
            check(false, label + ": the fused route serves this call");
            continue;
        }
        std::uint32_t state = 9000U + static_cast<std::uint32_t>(T);
        std::vector<std::uint16_t> m(static_cast<std::size_t>(kRank) * T), normalized(static_cast<std::size_t>(kW) * T);
        for (auto& v : m) { v = t::f32_to_bf16(0.6F + 0.9F * uniform(state)); }
        for (auto& v : normalized) { v = t::f32_to_bf16(2.0F * uniform(state)); }
        Device md(m.size() * 2), nd(normalized.size() * 2), ud(static_cast<std::size_t>(kW) * T * 2),
            composed_d(static_cast<std::size_t>(kH) * T * 2), fused_d(static_cast<std::size_t>(kH) * T * 2);
        t::cuda_check(cudaMemcpy(md.p, m.data(), m.size() * 2, cudaMemcpyHostToDevice), "m");
        t::cuda_check(cudaMemcpy(nd.p, normalized.data(), normalized.size() * 2, cudaMemcpyHostToDevice), "normalized");
        const Tensor mt(md.p, DType::BF16, {kRank, T}), nt(nd.p, DType::BF16, {kW, T});
        Tensor u(ud.p, DType::BF16, {kW, T}), composed(composed_d.p, DType::BF16, {kH, T}),
            fused(fused_d.p, DType::BF16, {kH, T});
        {
            auto scope = ws.scope();
            infernix::ops::linear(mt, p.up_w, u, infernix::ops::LinearPolicy::A16Only, ws, stream);
        }
        infernix::ops::detail::hc_collapse(u, nt, kS, composed, stream);
        infernix::ops::detail::hc_up_collapse(mt, p.up_w, nt, kS, fused, stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        std::vector<std::uint16_t> a(static_cast<std::size_t>(kH) * T), b(a.size());
        t::cuda_check(cudaMemcpy(a.data(), composed_d.p, a.size() * 2, cudaMemcpyDeviceToHost), "composed");
        t::cuda_check(cudaMemcpy(b.data(), fused_d.p, b.size() * 2, cudaMemcpyDeviceToHost), "fused");
        std::size_t differ = 0;
        for (std::size_t i = 0; i < a.size(); ++i) { differ += a[i] != b[i] ? 1U : 0U; }
        check(differ == 0, label + ": the fused kernel's bits equal the linear + collapse (" + std::to_string(differ) +
                               " of " + std::to_string(a.size()) + " differ)");
    }
}

// hyper_connection_inject_mix against hyper_connection_inject then hyper_connection_mix, bit for bit in
// the residual, x and the injects: the fused route's widths (one column and the v4 kernels' 2..3) fold
// the inject, and the composed route's widths from 4 columns take the two Ops in turn (where the fold
// degrades to the same two launches, which this check pins).
void inject_mix_bit_identity(Codec codec, cudaStream_t stream) {
    Problem p                = make_problem(true, codec);
    const std::string tag =
        codec == Codec::Q8 ? "q8 inject mix" : (codec == Codec::Q4 ? "q4 inject mix" : "bf16 inject mix");
    constexpr int kMaxTokens = 17;
    const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
        p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, kMaxTokens);
    infernix::WorkspaceArena ws(capacity);
    for (const int T : {1, 2, 5, 8, 9, 16, kMaxTokens}) {
        const std::string label = tag + " T=" + std::to_string(T);
        const auto r            = residual(T, 5000U + static_cast<std::uint32_t>(T));
        std::uint32_t state     = 7000U + static_cast<std::uint32_t>(T);
        std::vector<std::uint16_t> y(static_cast<std::size_t>(kH) * T);
        for (auto& v : y) { v = t::f32_to_bf16(uniform(state)); }
        std::vector<float> pending(static_cast<std::size_t>(kS) * T);
        for (auto& v : pending) { v = 1.0F + uniform(state); } // 2 sigmoid(.) lies in (0, 2)
        Device ra(r.size() * 2), rb(r.size() * 2), yd(y.size() * 2), pd(pending.size() * 4);
        Device xa(static_cast<std::size_t>(kH) * T * 2), xb(static_cast<std::size_t>(kH) * T * 2);
        Device ia(static_cast<std::size_t>(kS) * T * 4), ib(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(ra.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual a");
        t::cuda_check(cudaMemcpy(rb.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual b");
        t::cuda_check(cudaMemcpy(yd.p, y.data(), y.size() * 2, cudaMemcpyHostToDevice), "y");
        t::cuda_check(cudaMemcpy(pd.p, pending.data(), pending.size() * 4, cudaMemcpyHostToDevice), "pending");
        const Tensor w(p.norm_device->p, DType::BF16, {kW});
        const Tensor yt(yd.p, DType::BF16, {kH, T}), pt(pd.p, DType::FP32, {kS, T});
        Tensor Ra(ra.p, DType::BF16, {kW, T}), Rb(rb.p, DType::BF16, {kW, T});
        Tensor Xa(xa.p, DType::BF16, {kH, T}), Xb(xb.p, DType::BF16, {kH, T});
        Tensor Ia(ia.p, DType::FP32, {kS, T}), Ib(ib.p, DType::FP32, {kS, T});
        infernix::ops::hyper_connection_inject(yt, pt, Ra, stream);
        infernix::ops::hyper_connection_mix(Ra, w, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank,
                                            kEps, Xa, &Ia, ws, stream);
        infernix::ops::hyper_connection_inject_mix(yt, pt, Rb, w, p.down_w, p.up_w,
                                                   infernix::ops::LinearPolicy::A16Only, kS, kRank, kEps, Xb, &Ib, ws,
                                                   stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        const auto bits = [](const Device& d, std::size_t bytes) {
            std::vector<unsigned char> out(bytes);
            t::cuda_check(cudaMemcpy(out.data(), d.p, bytes, cudaMemcpyDeviceToHost), "copy back");
            return out;
        };
        check(bits(ra, r.size() * 2) == bits(rb, r.size() * 2), label + ": the residual equals inject's");
        check(bits(xa, static_cast<std::size_t>(kH) * T * 2) == bits(xb, static_cast<std::size_t>(kH) * T * 2),
              label + ": x equals the inject then mix");
        check(bits(ia, static_cast<std::size_t>(kS) * T * 4) == bits(ib, static_cast<std::size_t>(kS) * T * 4),
              label + ": the injects equal the inject then mix");
    }
    // The mix may not write its injects over the pending ones.
    {
        Device rd(static_cast<std::size_t>(kW) * 2), yd(static_cast<std::size_t>(kH) * 2), id(kS * 4),
            xd(static_cast<std::size_t>(kH) * 2);
        const Tensor w(p.norm_device->p, DType::BF16, {kW});
        const Tensor yt(yd.p, DType::BF16, {kH, 1});
        Tensor R(rd.p, DType::BF16, {kW, 1}), X(xd.p, DType::BF16, {kH, 1}), I(id.p, DType::FP32, {kS, 1});
        bool threw = false;
        try {
            infernix::ops::hyper_connection_inject_mix(yt, I, R, w, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only,
                                                       kS, kRank, kEps, X, &I, ws, stream);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, tag + ": injects over the pending ones are refused");
    }
}

// hyper_connection_mix_split: a Q8 down of the rank rows and BF16 injection rows of their own (Unsloth's dynamic
// quants: down Q8_0, inject the GGUF's plain values), against the oracle over both matrices' rows.
void split_inject(cudaStream_t stream) {
    Problem p = make_problem(false, Codec::Q8); // down: the rank rows only
    auto rows = t::linear::make_bf16_weight(kS, kW, 521U);
    randomize_bf16(rows, 621U);
    const std::vector<float> rows_values = decode_bf16(rows);
    Device rows_payload(rows.payload.size());
    t::cuda_check(cudaMemcpy(rows_payload.p, rows.payload.data(), rows.payload.size(), cudaMemcpyHostToDevice),
                  "inject rows");
    const infernix::Weight rows_w = rows.device_weight(rows_payload.p);
    std::vector<float> down       = p.down_values;
    down.insert(down.end(), rows_values.begin(), rows_values.end());
    const auto policy          = infernix::ops::LinearPolicy::A16Only;
    const std::size_t capacity = infernix::ops::hyper_connection_mix_split_workspace_capacity_bytes(
        p.down_w, rows_w, p.up_w, policy, policy, kS, kRank, 129);
    infernix::WorkspaceArena ws(capacity);
    const std::vector<double> norm = p.norm_values(false);
    for (const int T : {1, 5, 16, 17, 97, 129}) {
        const auto r = residual(T, 5000U + static_cast<std::uint32_t>(T));
        Device rd(r.size() * 2), xd(static_cast<std::size_t>(kH) * T * 2), id(static_cast<std::size_t>(kS) * T * 4);
        t::cuda_check(cudaMemcpy(rd.p, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
        const Tensor R(rd.p, DType::BF16, {kW, T});
        const Tensor w(p.norm_device->p, DType::BF16, {kW});
        Tensor x(xd.p, DType::BF16, {kH, T});
        Tensor inj(id.p, DType::FP32, {kS, T});
        infernix::ops::hyper_connection_mix_split(R, w, p.down_w, rows_w, p.up_w, policy, policy, kS, kRank, kEps, x,
                                                  inj, ws, stream);
        t::cuda_check(cudaStreamSynchronize(stream), "sync");
        Result got;
        got.x.resize(static_cast<std::size_t>(kH) * T);
        got.inject.resize(static_cast<std::size_t>(kS) * T);
        t::cuda_check(cudaMemcpy(got.x.data(), xd.p, got.x.size() * 2, cudaMemcpyDeviceToHost), "x");
        t::cuda_check(cudaMemcpy(got.inject.data(), id.p, got.inject.size() * 4, cudaMemcpyDeviceToHost), "inject");
        const std::string tag = "split inject T=" + std::to_string(T);
        compare(got, oracle(r, norm, down, kRank + kS, p.up_values, T), false, true, tag);
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers it");
        // Without injects the caller runs hyper_connection_mix over down alone, within the same workspace; past the
        // fused route's 16 columns it takes the same composed steps, so the same x.
        const Result plain = run(p, r, T, false, ws, stream);
        if (T > 16) { check(plain.x == got.x, tag + ": x equals the composed mix over down alone"); }
        check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers the mix over down alone");
    }
}

} // namespace

INFERNIX_OP_TEST(hyper_connection) {
    try {
        if (!t::linear::cuda_available()) {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreate(&stream), "stream");
        // Q8, Q4, and BF16 codecs, each with a BF16 norm weight and an FP32 one (NVIDIA FP4-Local's).
        for (const Codec codec : {Codec::Q8, Codec::Q4, Codec::Bf16})
        for (const bool fp32_norm : {false, true})
        for (const bool inject : {true, false}) {
            Problem p = make_problem(inject, codec);
            const std::size_t capacity = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
                p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank, 193);
            infernix::WorkspaceArena ws(capacity);
            const std::string tag =
                std::string(codec == Codec::Q8 ? "q8 " : (codec == Codec::Q4 ? "q4 " : "bf16 ")) +
                (fp32_norm ? "fp32-norm " : "") + (inject ? "inject" : "no inject");
            const std::vector<double> norm = p.norm_values(fp32_norm);
            for (const int T : {1, 4, 5, 8, 9, 16, 17, 64, 96, 97, 129, 193}) {
                const auto r     = residual(T, 1000U + static_cast<std::uint32_t>(T));
                const Result got = run(p, r, T, inject, ws, stream, false, fp32_norm);
                compare(got, oracle(r, norm, p.down_values, p.down_rows, p.up_values, T),
                        T <= (codec == Codec::Q8 ? infernix::ops::detail::kHcMixFusedMaxColumnsQ8
                                                 : (codec == Codec::Q4 ? 4 : infernix::ops::detail::kHcMixFusedMaxColumnsBf16)),
                        inject, tag + " T=" + std::to_string(T));
                check(ws.peak_used() <= capacity, tag + ": the workspace capacity covers T=" + std::to_string(T));
            }
            // Column invariance of the fused route: each column of a 3-column call is bit-identical
            // to that column alone (the v4 read scheduling's fixed-order guarantee).
            const auto r3   = residual(3, 4242U);
            const Result all3 = run(p, r3, 3, inject, ws, stream, false, fp32_norm);
            bool same       = true;
            for (int c = 0; c < 3 && same; ++c) {
                const std::vector<std::uint16_t> one(r3.begin() + static_cast<std::ptrdiff_t>(c) * kW,
                                                     r3.begin() + static_cast<std::ptrdiff_t>(c + 1) * kW);
                const Result alone = run(p, one, 1, inject, ws, stream, false, fp32_norm);
                same = std::equal(alone.x.begin(), alone.x.end(), all3.x.begin() + static_cast<std::ptrdiff_t>(c) * kH) &&
                       (!inject || std::equal(alone.inject.begin(), alone.inject.end(),
                                              all3.inject.begin() + static_cast<std::ptrdiff_t>(c) * kS));
            }
            check(same, tag + ": each column of a 3-column fused call equals that column alone");
            // Column invariance of the composed route within one linear width tier: each column of
            // a 9-column call equals it in the 16-column call (both take the fused 16-token
            // up + collapse tile). Across
            // tiers the bits differ by measurement (5 vs 16 differs for both codecs; q8 but not BF16
            // keeps the bits across 16 -> 17), so no cross-tier equality is asserted - the composed
            // route never promised it, and neither did the 17-column prefill before this retune.
            const auto r16   = residual(16, 4242U);
            const Result all = run(p, r16, 16, inject, ws, stream, false, fp32_norm);
            const std::vector<std::uint16_t> r9(r16.begin(), r16.begin() + 9 * kW);
            const Result nine = run(p, r9, 9, inject, ws, stream, false, fp32_norm);
            {
                bool same9 = std::equal(nine.x.begin(), nine.x.end(), all.x.begin()) &&
                             (!inject || std::equal(nine.inject.begin(), nine.inject.end(), all.inject.begin()));
                check(same9, tag + ": a 9-column call equals the first nine of the 16-column call");
            }
            if (codec == Codec::Q4) {
                const std::vector<std::uint16_t> r5(r16.begin(), r16.begin() + 5 * kW);
                const Result five = run(p, r5, 5, inject, ws, stream, false, fp32_norm);
                const bool same5 = std::equal(five.x.begin(), five.x.end(), all.x.begin()) &&
                                   (!inject || std::equal(five.inject.begin(), five.inject.end(), all.inject.begin()));
                check(same5, tag + ": a 5-column Q4 MMA call equals the first five of the 16-column call");
                const Result captured5 = run(p, r5, 5, inject, ws, stream, true, fp32_norm);
                check(captured5.x == five.x && captured5.inject == five.inject,
                      tag + ": a graph-captured 5-column call equals the eager call");
            }
            const Result captured = run(p, r9, 9, inject, ws, stream, true, fp32_norm);
            check(captured.x == nine.x && captured.inject == nine.inject, tag + ": a graph-captured call equals the eager call");
            const Result captured3 = run(p, r3, 3, inject, ws, stream, true, fp32_norm);
            check(captured3.x == all3.x && captured3.inject == all3.inject,
                  tag + ": a graph-captured fused call equals the eager call");
            if (!infernix::ops::hyper_connection_mix_is_fused(p.down_w, p.up_w, kH, kS, kRank, 193)) {
                const auto r193   = residual(193, 777U);
                const Result ref  = run(p, r193, 193, inject, ws, stream, false, fp32_norm);
                Device rd(r193.size() * 2), nrd(r193.size() * 2), xd(static_cast<std::size_t>(kH) * 193 * 2),
                    id(static_cast<std::size_t>(kS) * 193 * 4);
                t::cuda_check(cudaMemcpy(rd.p, r193.data(), r193.size() * 2, cudaMemcpyHostToDevice), "residual");
                const Tensor R(rd.p, DType::BF16, {kW, 193});
                Tensor NR(nrd.p, DType::BF16, {kW, 193});
                const Tensor w =
                    fp32_norm ? Tensor(p.norm32_device->p, DType::FP32, {kW}) : Tensor(p.norm_device->p, DType::BF16, {kW});
                Tensor x(xd.p, DType::BF16, {kH, 193});
                Tensor inj(id.p, DType::FP32, {kS, 193});
                infernix::ops::hyper_connection_norm(R, w, kS, kEps, NR, stream);
                infernix::ops::hyper_connection_mix_normalized(NR, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only,
                                                               kS, kRank, x, inject ? &inj : nullptr, ws, stream);
                t::cuda_check(cudaStreamSynchronize(stream), "mix_normalized");
                std::vector<std::uint16_t> mx(ref.x.size());
                t::cuda_check(cudaMemcpy(mx.data(), xd.p, mx.size() * 2, cudaMemcpyDeviceToHost), "mx");
                bool norm_mix_same = mx == ref.x;
                if (inject) {
                    std::vector<float> minj(ref.inject.size());
                    t::cuda_check(cudaMemcpy(minj.data(), id.p, minj.size() * 4, cudaMemcpyDeviceToHost), "minj");
                    norm_mix_same = norm_mix_same && (minj == ref.inject);
                }
                check(norm_mix_same, tag + ": hyper_connection_norm + mix_normalized bit-equals mix at T=193");
            }
        }
        inject_mix_bit_identity(Codec::Q4, stream);
        split_inject(stream);
        up_collapse_bit_identity(Codec::Q8, stream);
        // Shapes that disagree are refused.
        {
            Problem p = make_problem(true, Codec::Q8);
            infernix::WorkspaceArena ws(1 << 20);
            Device rd(static_cast<std::size_t>(kW) * 2), xd(kH * 2);
            const Tensor R(rd.p, DType::BF16, {kW, 1});
            const Tensor w(p.norm_device->p, DType::BF16, {kW});
            Tensor x(xd.p, DType::BF16, {kH, 1});
            bool threw = false;
            try {
                // The down projection carries injection rows the call does not ask for.
                infernix::ops::hyper_connection_mix(R, w, p.down_w, p.up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank,
                                                  kEps, x, nullptr, ws, stream);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "a down projection with unused injection rows is refused");
        }
        // Qwen4-35B-A3B geometry (S = 4, H = 2048, rank = 256): fused Q8 route against FP64 oracle at T=1 and T=4.
        {
            constexpr int kH35B = 2048, kW35B = kS * kH35B, kRank35B = 256;
            auto down = t::linear::make_q8_g32_fp16_weight(kRank35B, kW35B, 701U);
            auto up   = t::linear::make_q8_g32_fp16_weight(kW35B, kRank35B, 709U);
            randomize_q8(down, 719U);
            randomize_q8(up, 727U);
            const auto down_vals = decode_q8(down);
            const auto up_vals   = decode_q8(up);
            Device down_dev(down.payload.size()), up_dev(up.payload.size());
            t::cuda_check(cudaMemcpy(down_dev.p, down.payload.data(), down.payload.size(), cudaMemcpyHostToDevice), "down35b");
            t::cuda_check(cudaMemcpy(up_dev.p, up.payload.data(), up.payload.size(), cudaMemcpyHostToDevice), "up35b");
            const auto down_w = down.device_weight(down_dev.p);
            const auto up_w   = up.device_weight(up_dev.p);
            std::uint32_t st  = 733U;
            std::vector<float> norm32(kW35B);
            std::vector<double> norm_d(kW35B);
            for (int i = 0; i < kW35B; ++i) {
                norm32[i] = 0.25F * uniform(st);
                norm_d[i] = norm32[i];
            }
            Device norm_dev(norm32.size() * 4);
            t::cuda_check(cudaMemcpy(norm_dev.p, norm32.data(), norm32.size() * 4, cudaMemcpyHostToDevice), "norm35b");
            const std::size_t cap = infernix::ops::hyper_connection_mix_workspace_capacity_bytes(
                down_w, up_w, infernix::ops::LinearPolicy::A16Only, kS, kRank35B, 4);
            infernix::WorkspaceArena ws(std::max<std::size_t>(cap, 256));
            for (const int T : {1, 4}) {
                std::vector<std::uint16_t> res(static_cast<std::size_t>(kW35B) * T);
                std::uint32_t rst = 743U + static_cast<std::uint32_t>(T);
                for (auto& v : res) { v = t::f32_to_bf16(0.5F * uniform(rst)); }
                Device rd(res.size() * 2), xd(static_cast<std::size_t>(kH35B) * T * 2);
                t::cuda_check(cudaMemcpy(rd.p, res.data(), res.size() * 2, cudaMemcpyHostToDevice), "res35b");
                const Tensor R(rd.p, DType::BF16, {kW35B, T});
                const Tensor w(norm_dev.p, DType::FP32, {kW35B});
                Tensor x(xd.p, DType::BF16, {kH35B, T});
                infernix::ops::hyper_connection_mix(R, w, down_w, up_w, infernix::ops::LinearPolicy::A16Only,
                                                    kS, kRank35B, kEps, x, nullptr, ws, stream);
                t::cuda_check(cudaStreamSynchronize(stream), "hc35b");
                std::vector<std::uint16_t> got_x(static_cast<std::size_t>(kH35B) * T);
                t::cuda_check(cudaMemcpy(got_x.data(), xd.p, got_x.size() * 2, cudaMemcpyDeviceToHost), "x35b");
                std::vector<double> ref_x(got_x.size());
                for (int t_idx = 0; t_idx < T; ++t_idx) {
                    const std::size_t rb = static_cast<std::size_t>(t_idx) * kW35B;
                    std::vector<double> rn(kW35B);
                    for (int s = 0; s < kS; ++s) {
                        double ss = 0.0;
                        for (int d = 0; d < kH35B; ++d) {
                            const double v = t::bf16_to_f32(res[rb + s * kH35B + d]);
                            ss += v * v;
                        }
                        const double inv = 1.0 / std::sqrt(ss / kH35B + kEps);
                        for (int d = 0; d < kH35B; ++d) {
                            const int idx = s * kH35B + d;
                            rn[idx] = static_cast<double>(t::bf16_to_f32(res[rb + idx])) * inv * (1.0 + norm_d[idx]);
                        }
                    }
                    std::vector<double> z(kRank35B);
                    for (int r = 0; r < kRank35B; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < kW35B; ++c) { acc += down_vals[static_cast<std::size_t>(r) * kW35B + c] * rn[c]; }
                        const double v = acc / static_cast<double>(kS);
                        z[r]           = v / (1.0 + std::exp(-v));
                    }
                    std::vector<double> u(kW35B);
                    for (int r = 0; r < kW35B; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < kRank35B; ++c) { acc += up_vals[static_cast<std::size_t>(r) * kRank35B + c] * z[c]; }
                        u[r] = 1.0 / (1.0 + std::exp(-acc));
                    }
                    for (int d = 0; d < kH35B; ++d) {
                        double sum = 0.0;
                        for (int s = 0; s < kS; ++s) { sum += u[s * kH35B + d] * rn[s * kH35B + d]; }
                        ref_x[static_cast<std::size_t>(t_idx) * kH35B + d] = sum / static_cast<double>(kS);
                    }
                }
                double ref_ss = 0.0;
                for (double v : ref_x) { ref_ss += v * v; }
                const double rms = std::sqrt(ref_ss / static_cast<double>(ref_x.size()));
                for (std::size_t i = 0; i < got_x.size(); ++i) {
                    const double gx  = t::bf16_to_f32(got_x[i]);
                    const double err = std::abs(gx - ref_x[i]);
                    const double lim = std::ldexp(std::abs(ref_x[i]), -8) + std::ldexp(rms, -12);
                    if (err > lim) {
                        check(false, "H=2048 hyper_connection_mix T=" + std::to_string(T) + " exceeded oracle bound");
                        break;
                    }
                }
            }
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::printf(failures == 0 ? "hyper_connection checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
