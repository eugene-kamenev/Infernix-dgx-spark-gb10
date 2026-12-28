// Router and routed experts on real Hy4.1 Flash weights, against the Stage 0 golden fixtures (FP64).
// Needs INFERNIX_HY4_FIXTURES (hy4_flash_fixtures.h), with weights/ holding layers.safetensors and
// experts_{3,5}.safetensors; skips without it.
//
// Criteria, fixed before the first run:
//  - Router, 600 tokens: every id is in the reference set or marked `ambiguous`; weights of tokens whose set
//    agrees are within the fixture's tol_weight, unwidened.
//  - Expert, op bound: |err| <= tol_out + half a BF16 step of the output + sum_k |D_k| (2^-11 |h_k| + 2^-25).
//    The last term is the op's documented FP16 rounding of h, which the fixture's FP32 tolerance excludes.
//  - The fixture's own verdict (tol_out plus half a BF16 step, no h term) is printed as a separate finding,
//    never as a pass. The numpy model of the op puts it at 6 to 13 times the tolerance.
//    This is a known difference, accepted for h in FP16 (latent_moe.h); the fixture tolerance is unchanged.
//  - Mixture of 16 experts, three tokens: rel L2 <= 2^-7. z is rounded to BF16 here (the fixture's is not) and
//    the output twice; each is about 0.41 * 2^-8, which leaves a factor near three for the experts' gain.
//  - Sensitivity: without the clamps the FP64 result must violate the op bound on the clamped tokens.

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "infernix/ops/latent_moe.h"
#include "ops/latent_experts_fixtures.h"
#include "ops/latent_safetensors.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
namespace lat = infernix::test::latent;

namespace {

constexpr int kM = 3072, kW = lat::kWidth, kE = 512, kTopK = 16;
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

using lat::SafeTensors;

std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}
double from_bf16(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
template <class T> DeviceBuffer upload(const std::vector<T>& v) {
    DeviceBuffer d(v.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(d.p, v.data(), d.bytes, cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> download(const DeviceBuffer& d) {
    std::vector<T> v(d.bytes / sizeof(T));
    CUDA_CHECK(cudaMemcpy(v.data(), d.p, d.bytes, cudaMemcpyDeviceToHost));
    return v;
}
std::uint8_t scale_byte(float v) {
    for (unsigned b = 0; b < 127; ++b) { if (lat::e4m3(b) == v) { return static_cast<std::uint8_t>(b); } }
    throw std::runtime_error("a weight scale is not E4M3");
}
double half_step(double x) { return x == 0 ? 0 : std::ldexp(1.0, std::ilogb(x) - 8); }
double silu(double v) { return v / (1.0 + std::exp(-v)); }

// Checkpoint form of one matrix: codes [row][k / 2], even k in the low nibble; scales [row][k / 16].
struct Matrix {
    std::vector<std::uint8_t> codes, scales;
    float multiplier;
    double at(int row, int k) const {
        const unsigned byte = codes[static_cast<std::size_t>(row) * (kW / 2) + k / 2];
        return lat::e2m1((k & 1) != 0 ? byte >> 4 : byte & 15U) * lat::e4m3(scales[static_cast<std::size_t>(row) * (kW / 16) + k / 16]) * multiplier;
    }
};
struct Expert { Matrix part[3]; }; // gate, up, down

void pack_row(std::uint8_t* matrix, int row, const Matrix& m, int source) {
    for (int k = 0; k < kW; ++k) {
        std::uint8_t* unit  = matrix + (static_cast<std::size_t>(row / 16) * (kW / 16) + k / 16) * 144;
        const int r = row % 16, kk = k % 16;
        const unsigned byte = m.codes[static_cast<std::size_t>(source) * (kW / 2) + k / 2];
        const unsigned code = (k & 1) != 0 ? byte >> 4 : byte & 15U;
        unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4] |= static_cast<std::uint8_t>(r < 8 ? code : code << 4);
        unit[128 + r] = m.scales[static_cast<std::size_t>(source) * (kW / 16) + k / 16];
    }
}
void pack(std::uint8_t* record, const Expert& e) {
    std::memset(record, 0, lat::kRecordBytes);
#pragma omp parallel for
    for (int group = 0; group < kW / 16; ++group) { // one thread per 16 record rows
        for (int row = 16 * group; row < 16 * (group + 1); ++row) { pack_row(record + 2 * lat::kMatrixBytes, row, e.part[2], row); }
        for (int row = 32 * group; row < 32 * (group + 1); ++row) { pack_row(record, row, e.part[row & 1], row / 2); }
    }
}

struct Bank {
    DeviceBuffer records, multipliers;
    ops::LatentExpertBank view;
    explicit Bank(const std::vector<Expert>& experts) {
        std::vector<std::uint8_t> r(experts.size() * lat::kRecordBytes);
        std::vector<float> m;
        for (std::size_t e = 0; e < experts.size(); ++e) {
            pack(r.data() + e * lat::kRecordBytes, experts[e]);
            for (const auto& p : experts[e].part) { m.push_back(p.multiplier); }
        }
        records = upload(r), multipliers = upload(m);
        view = {static_cast<const std::uint8_t*>(records.p), lat::kRecordBytes, static_cast<const float*>(multipliers.p),
                static_cast<int>(experts.size()), kW, kW};
    }
};

std::vector<std::uint16_t> run(const Bank& bank, const std::vector<std::uint16_t>& z, const std::vector<std::int32_t>& ids,
                               const std::vector<float>& weights, int columns) {
    const int k = static_cast<int>(ids.size()) / columns;
    const DeviceBuffer dz = upload(z), di = upload(ids), dw = upload(weights);
    DeviceBuffer out(z.size() * 2);
    const std::size_t bytes = ops::latent_experts_workspace_bytes(bank.view.experts, k, columns);
    DeviceBuffer ws(bytes);
    CUDA_CHECK(cudaMemset(ws.p, 0xFF, bytes));
    Tensor t(out.p, DType::BF16, {kW, columns});
    ops::latent_experts(Tensor(dz.p, DType::BF16, {kW, columns}), Tensor(di.p, DType::I32, {k, columns}),
                        Tensor(dw.p, DType::FP32, {k, columns}), bank.view, 10.0F, ws.p, bytes, t, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    return download<std::uint16_t>(out);
}

void router_case(SafeTensors& fixture, SafeTensors& layers, const std::string& mlp, const std::string& tag) {
    const auto xf = fixture.get<float>("x");
    const int T   = static_cast<int>(xf.size()) / kM;
    std::vector<std::uint16_t> x(xf.size());
    long inexact = 0;
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = to_bf16(xf[i]), inexact += from_bf16(x[i]) != xf[i]; }
    check(inexact == 0, tag + " router: the fixture's x is not exact in BF16");
    const DeviceBuffer dx = upload(x), dg = upload(layers.get<std::uint16_t>(mlp + "gate.weight")),
                       db = upload(layers.get<float>(mlp + "gate.e_score_correction_bias"));
    DeviceBuffer di(static_cast<std::size_t>(kTopK) * T * 4), dw(static_cast<std::size_t>(kTopK) * T * 4);
    Tensor ids(di.p, DType::I32, {kTopK, T}), weights(dw.p, DType::FP32, {kTopK, T});
    WorkspaceArena arena(static_cast<std::size_t>(kE) * T * 4 + 65536);
    ops::latent_router(Tensor(dx.p, DType::BF16, {kM, T}), Tensor(dg.p, DType::BF16, {kM, kE}),
                       Tensor(db.p, DType::FP32, {kE, 1}), ids, weights, 3.998F, arena, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto hi  = download<std::int32_t>(di);
    const auto hw  = download<float>(dw);
    const auto ri  = fixture.get<std::int32_t>("topk_index");
    const auto rw  = fixture.get<double>("topk_weight"), tol = fixture.get<double>("tol_weight");
    const auto amb = fixture.get<std::uint8_t>("ambiguous");
    int wrong = 0, moved = 0;
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        std::map<int, int> slot;
        for (int j = 0; j < kTopK; ++j) { slot[ri[t * kTopK + j]] = j; }
        std::set<int> mine;
        bool same = true;
        for (int j = 0; j < kTopK; ++j) {
            const int e = hi[t * kTopK + j];
            if (e < 0 || e >= kE || !mine.insert(e).second) { ++wrong, same = false; continue; }
            if (!slot.contains(e)) { same = false, ++moved, wrong += amb[static_cast<std::size_t>(t) * kE + e] == 0; }
        }
        for (const auto& [e, j] : slot) { wrong += !mine.contains(e) && amb[static_cast<std::size_t>(t) * kE + e] == 0; }
        if (!same) { continue; }
        for (int j = 0; j < kTopK; ++j) {
            const int r = t * kTopK + slot[hi[t * kTopK + j]];
            const double q = std::fabs(hw[t * kTopK + j] - rw[r]) / tol[r];
            worst = q <= worst ? worst : q;
        }
    }
    std::printf("%s router: %d tokens, wrong ids %d, ambiguous swaps %d, worst weight err/tol %.3f\n", tag.c_str(), T, wrong, moved, worst);
    check(wrong == 0, tag + " router ids");
    check(worst <= 1.0, tag + " router weights");
}

void expert_cases(SafeTensors& fixture, const std::string& tag) {
    const auto id  = fixture.get<std::int32_t>("expert_id");
    const auto in  = fixture.get<float>("expert_in");
    const int n    = static_cast<int>(in.size()) / kW;
    std::vector<std::uint16_t> z(in.size());
    long inexact = 0;
    for (std::size_t i = 0; i < z.size(); ++i) { z[i] = to_bf16(in[i]), inexact += from_bf16(z[i]) != in[i]; }
    check(inexact == 0, tag + " experts: expert_in is not exact in BF16");
    std::vector<Expert> experts(id.size());
    static const char* const parts[3] = {"gate", "up", "down"};
    for (std::size_t e = 0; e < id.size(); ++e) {
        for (int p = 0; p < 3; ++p) {
            const std::string name = "expert" + std::to_string(id[e]) + "." + parts[p] + ".weight";
            Matrix& m    = experts[e].part[p];
            m.codes      = fixture.get<std::uint8_t>(name);
            m.multiplier = fixture.get<float>(name + "_scale_2").at(0);
            for (const float s : fixture.get<float>(name + "_scale")) { m.scales.push_back(scale_byte(s)); }
        }
    }
    const Bank bank(experts);
    for (std::size_t e = 0; e < id.size(); ++e) {
        const std::string name = "expert" + std::to_string(id[e]);
        const auto ref = fixture.get<double>(name + ".out"), tol = fixture.get<double>(name + ".tol_out");
        std::vector<double> slack(ref.size()), unclamped(ref.size());
        for (int t = 0; t < n; ++t) {
            std::vector<double> h(kW), raw(kW);
#pragma omp parallel for
            for (int i = 0; i < kW; ++i) {
                double g = 0, u = 0;
                for (int k = 0; k < kW; ++k) { g += experts[e].part[0].at(i, k) * in[t * kW + k], u += experts[e].part[1].at(i, k) * in[t * kW + k]; }
                raw[i] = silu(g) * u, h[i] = silu(std::min(g, 10.0)) * std::clamp(u, -10.0, 10.0);
            }
#pragma omp parallel for
            for (int i = 0; i < kW; ++i) {
                double s = 0, y = 0;
                for (int k = 0; k < kW; ++k) {
                    const double d = experts[e].part[2].at(i, k);
                    s += std::fabs(d) * (0x1p-11 * std::fabs(h[k]) + 0x1p-25), y += d * raw[k];
                }
                slack[t * kW + i] = s, unclamped[t * kW + i] = y;
            }
        }
        const auto clamped = fixture.get<std::int32_t>(name + ".clamped"); // [gate, up][token]
        // The spec's widths; every column of a call repeats one of the fixture's tokens.
        for (const int width : {1, 3, 4, 8, 64, 512}) {
            std::vector<std::uint16_t> zz;
            for (int c = 0; c < width; ++c) { zz.insert(zz.end(), z.begin() + (n - 1 - c % n) * kW, z.begin() + (n - c % n) * kW); }
            const auto out = run(bank, zz, std::vector<std::int32_t>(width, static_cast<int>(e)), std::vector<float>(width, 1.0F), width);
            double op = 0, exact = 0, e2 = 0, r2 = 0, least_wrong = 1e300;
            for (int c = 0; c < width; ++c) {
                const int t = n - 1 - c % n;
                double wrong = 0;
                for (int i = 0; i < kW; ++i) {
                    const std::size_t a = static_cast<std::size_t>(t) * kW + i;
                    const double v = from_bf16(out[static_cast<std::size_t>(c) * kW + i]), d = std::isfinite(v) ? std::fabs(v - ref[a]) : INFINITY;
                    const double strict = tol[a] + half_step(ref[a]);
                    op    = std::max(op, d / (strict + slack[a]));
                    exact = std::max(exact, d / strict);
                    wrong = std::max(wrong, std::fabs(v - unclamped[a]) / (strict + slack[a]));
                    e2 += d * d, r2 += ref[a] * ref[a];
                }
                if (clamped[t] + clamped[n + t] > 0) { least_wrong = std::min(least_wrong, wrong); }
            }
            std::printf("%s %s T=%3d: err/op bound %.3f, rel L2 %.3g | fixture verdict: %.2f x tol%s | "
                        "clamps omitted: %.3g x op bound\n",
                        tag.c_str(), name.c_str(), width, op, std::sqrt(e2 / r2), exact, exact > 1 ? " (EXCEEDS)" : "", least_wrong);
            check(op <= 1.0, tag + " " + name + " T=" + std::to_string(width));
            check(least_wrong > 1.0, tag + " " + name + ": a missing clamp goes unnoticed");
        }
    }
}

void mixture_case(SafeTensors& fixture, SafeTensors& file, const std::string& mlp, const std::string& tag) {
    const auto tokens = fixture.get<std::int32_t>("moe_token");
    const auto ri     = fixture.get<std::int32_t>("topk_index");
    const auto rw = fixture.get<double>("topk_weight"), latent = fixture.get<double>("latent_in"), ref = fixture.get<double>("routed_latent");
    const int T = static_cast<int>(tokens.size());
    std::map<int, int> position;
    std::vector<Expert> experts;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    static const char* const parts[3] = {"gate_proj", "up_proj", "down_proj"};
    for (const int t : tokens) {
        for (int j = 0; j < kTopK; ++j) {
            const int e = ri[t * kTopK + j];
            if (position.emplace(e, static_cast<int>(experts.size())).second) {
                Expert x;
                for (int p = 0; p < 3; ++p) {
                    const std::string name = mlp + "experts." + std::to_string(e) + "." + parts[p] + ".weight";
                    x.part[p] = {file.get<std::uint8_t>(name), file.get<std::uint8_t>(name + "_scale"), file.get<float>(name + "_scale_2").at(0)};
                }
                experts.push_back(std::move(x));
            }
            ids.push_back(position[e]), weights.push_back(static_cast<float>(rw[t * kTopK + j]));
        }
    }
    std::vector<std::uint16_t> z;
    for (const double v : latent) { z.push_back(to_bf16(static_cast<float>(v))); }
    const auto out = run(Bank(experts), z, ids, weights, T);
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        double e2 = 0, r2 = 0;
        for (int i = t * kW; i < (t + 1) * kW; ++i) { const double d = from_bf16(out[i]) - ref[i]; e2 += d * d, r2 += ref[i] * ref[i]; }
        worst = std::isfinite(e2) ? std::max(worst, std::sqrt(e2 / r2)) : INFINITY;
    }
    std::printf("%s mixture: %d tokens, %zu experts, worst rel L2 %.3g (limit %.3g)\n", tag.c_str(), T, experts.size(), worst, 0x1p-7);
    check(worst <= 0x1p-7, tag + " mixture");
}

} // namespace

INFERNIX_OP_TEST(latent_moe_fixture) {
    if (infernix::test::hy4_flash::fixtures().empty()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    const std::string fixtures = infernix::test::hy4_flash::fixtures();
    try {
        SafeTensors layers(infernix::test::hy4_flash::weights("layers.safetensors"));
        for (const std::string l : {"3", "5"}) {
            const std::string mlp = "model.layers." + l + ".mlp.", tag = "moe_l" + l;
            SafeTensors fixture(fixtures + "/" + tag + ".safetensors"), experts(infernix::test::hy4_flash::weights("experts_" + l + ".safetensors"));
            router_case(fixture, layers, mlp, tag);
            expert_cases(fixture, tag);
            mixture_case(fixture, experts, mlp, tag);
        }
    } catch (const std::exception& e) { check(false, e.what()); }
    std::printf("latent_moe_fixture: %s\n", failures == 0 ? "PASS (op bounds; see the fixture verdicts above)" : "FAIL");
    return failures == 0 ? 0 : 1;
}
