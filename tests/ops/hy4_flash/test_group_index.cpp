// ops::group_index_update / group_index_select against the FP64 formula of infernix/ops/group_index.h, and
// the property that matters most: the same tokens give the same bits however a sequence is cut into calls.
//
// Criteria, fixed from the arithmetic before any run (u = 2^-24, L(n) = 4 sqrt(n) u for an FP32 sum of n
// products, half a BF16 ulp = 2^-8 |x| at most):
//   token key   40u |k| (norm of 128 squares, rsqrt, two products)
//   group key   from the represented token keys: matrix rows L(128) sum|w x|; the softmax passes a logit
//               error e on as 2e p |v|; the norm adds the relative error of its input's length; rotation
//               adds 8u(|a| + |b|). A stored BF16 value passes when its rounding cell (half its own ulp
//               each way) comes within that of the FP64 value
//   score       from the represented keys: sum_h |w_h| (L(128) sum|q k| + sum dq |k|) + 24u sum_h |w_h dot_h|,
//               dq one BF16 ulp where the FP64 rotated query lies within 8u(|a| + |b|) of a rounding tie and
//               0 elsewhere (its rounding is then known)
//   selection   no group left out scores above a kept one by more than both tolerances; and, exactly, the
//               list is the top 511 of the Op's own FP32 scores with ties to the lower id
// Everything else (cuts, rollback, widths, batches, tables) is compared bit for bit.
//
// group_index_golden (needs INFERNIX_HY4_FIXTURES, hy4_flash_fixtures.h): real weights and activations of layers 0
// and 5 are checked against its independently computed keys, scores and selections, within its tolerances.

#include "hy4_flash_fixtures.h"
#include "infernix/ops/group_index.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/group_index/group_index_internal.h"
#include "ops/hy4_flash/hy4_fixture.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ops = infernix::ops;
using infernix::DType;
using infernix::Tensor;
using infernix::test::bf16_to_f32;
using infernix::test::cuda_synchronize;
using infernix::DeviceBuffer;
using infernix::test::f32_to_bf16;
using bits16 = std::uint16_t;

constexpr int kD = 128, kH = 16, kList = 512, kPrior = 511, kRing = 64;
constexpr double kU = 0x1p-24, kEps = 1e-5;
double L(double n) { return 4.0 * std::sqrt(n) * kU; }

int failures = 0;
void expect(bool ok, const std::string& label) {
    if (!ok) {
        ++failures;
        if (failures < 40) { std::printf("FAIL %s\n", label.c_str()); }
    }
}

template <class T>
DeviceBuffer upload(const std::vector<T>& v) {
    DeviceBuffer b(std::max<std::size_t>(v.size() * sizeof(T), 16));
    if (!v.empty()) { b.copy_from_host(v.data(), v.size() * sizeof(T)); }
    return b;
}
template <class T>
std::vector<T> download(const DeviceBuffer& b, std::size_t n) {
    std::vector<T> v(n);
    b.copy_to_host(v.data(), n * sizeof(T));
    return v;
}

// How far the FP64 value lies outside the cell of values that round to the BF16 value `got`.
double outside_cell(double got, double want) {
    if (!std::isfinite(got)) { return HUGE_VAL; }
    const double half = got == 0.0 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(got) - 8);
    return std::max(0.0, std::fabs(got - want) - half);
}

struct Weights {
    std::vector<float> token_norm, value, gate, bias, group_norm; // token_norm holds BF16 values
    float theta = 1e7F;
};

Weights random_weights(std::uint32_t seed, float gate_scale = 1.0F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n;
    Weights w;
    w.token_norm.resize(kD);
    w.value.resize(kD * kD);
    w.gate.resize(kD * kD);
    w.bias.resize(4 * kD);
    w.group_norm.resize(kD);
    for (auto& x : w.token_norm) { x = bf16_to_f32(f32_to_bf16(1.0F + 0.3F * n(rng))); }
    for (int i = 0; i < kD * kD; ++i) {
        w.value[i] = 0.1F * n(rng) + (i % (kD + 1) == 0 ? 0.7F : 0.0F);
        w.gate[i]  = gate_scale * 0.12F * n(rng);
    }
    for (auto& x : w.bias) { x = 0.5F * n(rng); }
    for (auto& x : w.group_norm) { x = 0.6F + 0.2F * n(rng); }
    return w;
}

// Inputs of N tokens: keys and queries share a slowly drifting topic so that scores spread as real ones do.
struct Tokens {
    int n = 0;
    std::vector<float> keys, queries, weights;
};
Tokens random_tokens(int n, std::uint32_t seed, int query_columns = -1) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g;
    const int q = query_columns < 0 ? n : query_columns;
    Tokens t;
    t.n = n;
    t.keys.resize(static_cast<std::size_t>(n) * kD);
    t.queries.resize(static_cast<std::size_t>(q) * kH * kD);
    t.weights.resize(static_cast<std::size_t>(q) * kH);
    std::vector<float> topic(kD), pool(4096);
    for (auto& x : pool) { x = g(rng); }
    for (auto& x : topic) { x = g(rng); }
    const auto fast = [&] { return pool[rng() % pool.size()]; };
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < kD; ++d) {
            topic[d]             = 0.98F * topic[d] + 0.2F * fast();
            t.keys[i * std::size_t{kD} + d] = topic[d] + 1.5F * fast();
        }
    }
    for (int i = 0; i < q; ++i) {
        for (int h = 0; h < kH; ++h) {
            for (int d = 0; d < kD; ++d) { t.queries[(i * std::size_t{kH} + h) * kD + d] = 3.0F * fast() + 1e-3F * fast(); }
            t.weights[i * std::size_t{kH} + h] = fast() + 0.5F;
        }
    }
    return t;
}

struct Lists {
    std::vector<std::int32_t> groups, counts;
    std::vector<float> scores; // of a one-pass call: [columns][stride]
    int stride = 0;
};

// One device state of `rows` sequences with scattered page tables.
class Device {
public:
    Device(const Weights& w, int max_context, int rows = 1, std::uint32_t table_seed = 7)
        : theta_(w.theta), context_(max_context), rows_(rows), per_row_((max_context + 63) / 64),
          pages_(static_cast<std::size_t>(per_row_) * rows * 64 * 64), ring_(static_cast<std::size_t>(rows) * kRing * kD * 4),
          rope_(static_cast<std::size_t>(rows) * kRing * 12), value_(upload(w.value)), gate_(upload(w.gate)),
          bias_(upload(w.bias)), group_norm_(upload(w.group_norm)) {
        std::vector<bits16> norm(kD);
        for (int d = 0; d < kD; ++d) { norm[d] = f32_to_bf16(w.token_norm[d]); }
        token_norm_ = upload(norm);
        // Unwritten state is NaN: reading a slot that was never written cannot go unnoticed.
        std::vector<bits16> nan(pages_.bytes / 2, 0x7fc0);
        pages_.copy_from_host(nan.data(), pages_.bytes);
        std::vector<float> nan32(ring_.bytes / 4, NAN);
        ring_.copy_from_host(nan32.data(), ring_.bytes);
        table_host.resize(static_cast<std::size_t>(per_row_) * rows);
        std::iota(table_host.begin(), table_host.end(), 0);
        std::shuffle(table_host.begin(), table_host.end(), std::mt19937(table_seed));
        table_ = upload(table_host);
    }

    // Appends `width` tokens per listed row, at positions p0[i], from tokens[i] + the given offset.
    struct Part {
        const Tokens* tokens;
        int row, position, source;                  // source: first input column
        const std::vector<std::int32_t>* rope = nullptr; // [3, n] of the source columns
    };
    Lists step(const std::vector<Part>& parts, int width, bool update = true, bool select = true, bool scores = false, int repeats = 0) {
        const int batch = static_cast<int>(parts.size()), columns = batch * width;
        std::vector<std::int32_t> positions, rows, rope;
        std::vector<float> k, q, w;
        for (const Part& p : parts) {
            rows.push_back(p.row);
            for (int i = 0; i < width; ++i) { positions.push_back(p.position + i); }
            const auto cut = [&](std::vector<float>& to, const std::vector<float>& from, std::size_t per) {
                to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(p.source * per),
                          from.begin() + static_cast<std::ptrdiff_t>((p.source + width) * per));
            };
            if (update) { cut(k, p.tokens->keys, kD); }
            if (select) {
                cut(q, p.tokens->queries, kH * kD);
                cut(w, p.tokens->weights, kH);
            }
            if (p.rope) { rope.insert(rope.end(), p.rope->begin() + 3L * p.source, p.rope->begin() + 3L * (p.source + width)); }
        }
        DeviceBuffer dp = upload(positions), dr = upload(rows), drope = upload(rope);
        ops::GroupIndexBatch b{batch, width, Tensor(dp.p, DType::I32, {columns}), Tensor(dr.p, DType::I32, {batch}),
                               Tensor(table_.p, DType::I32, {per_row_, rows_}), {}};
        if (!rope.empty()) { b.rope_positions = Tensor(drope.p, DType::I32, {3, columns}); }
        const ops::GroupIndexState state = this->state();
        DeviceBuffer dk = upload(k), dq = upload(q), dw = upload(w);
        if (update) { ops::group_index_update(Tensor(dk.p, DType::FP32, {kD, columns}), weights(), state, b); }
        Lists out;
        if (select) {
            DeviceBuffer dg(static_cast<std::size_t>(columns) * kList * 4), dc(static_cast<std::size_t>(columns) * 4);
            const std::size_t bytes = ops::group_index_select_workspace_bytes(columns, context_);
            DeviceBuffer scratch(bytes);
            cudaMemset(scratch.p, 0xFF, bytes); // NaN: what the kernels leave unwritten must not matter
            Tensor groups(dg.p, DType::I32, {kList, columns}), counts(dc.p, DType::I32, {columns});
            ops::group_index_select(Tensor(dq.p, DType::FP32, {kD, kH, columns}), Tensor(dw.p, DType::FP32, {kH, columns}),
                                    theta_, state, b, context_, {static_cast<std::byte*>(scratch.p), bytes}, groups, counts);
            if (repeats > 0) {
                const auto differing = infernix::test::verify_repeatable("group_index_select", repeats, nullptr, [&] {
                    ops::group_index_select(Tensor(dq.p, DType::FP32, {kD, kH, columns}), Tensor(dw.p, DType::FP32, {kH, columns}), theta_, state, b,
                                            context_, {static_cast<std::byte*>(scratch.p), bytes}, groups, counts);
                }, {{dg.p, dg.bytes}, {dc.p, dc.bytes}});
                expect(differing == 0, "group_index_select repeats bit for bit at " + std::to_string(columns) + " columns");
            }
            ops::group_index_check_lists(b.positions, groups, counts); // throws on a malformed list
            cuda_synchronize();
            out.groups = download<std::int32_t>(dg, static_cast<std::size_t>(columns) * kList);
            out.counts = download<std::int32_t>(dc, columns);
            if (scores) {
                const auto place = ops::detail::group_index_score_place(columns, context_);
                std::vector<char> all = download<char>(scratch, bytes);
                out.stride = place.stride;
                out.scores.resize(static_cast<std::size_t>(columns) * place.stride);
                std::memcpy(out.scores.data(), all.data() + place.offset, out.scores.size() * 4);
            }
        }
        cuda_synchronize();
        return out;
    }

    void set_token_norm(const float* values) { // BF16-representable values
        std::vector<bits16> norm(kD);
        for (int d = 0; d < kD; ++d) { norm[d] = f32_to_bf16(values[d]); }
        token_norm_.copy_from_host(norm.data(), token_norm_.bytes);
    }
    void set_group_keys(int row, const std::vector<float>& keys) {
        std::vector<bits16> all = download<bits16>(pages_, pages_.bytes / 2);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const std::size_t g = i / kD, page = table_host[static_cast<std::size_t>(row) * per_row_ + g / 16];
            all[(page * 16 + g % 16) * kD + i % kD] = f32_to_bf16(keys[i]);
        }
        pages_.copy_from_host(all.data(), pages_.bytes);
    }

    // Keys of groups [0, n) of a row, in group order.
    std::vector<bits16> group_keys(int row, int n) const {
        const std::vector<bits16> all = download<bits16>(pages_, pages_.bytes / 2);
        std::vector<bits16> out(static_cast<std::size_t>(n) * kD);
        for (int g = 0; g < n; ++g) {
            const std::size_t page = table_host[static_cast<std::size_t>(row) * per_row_ + g / 16];
            std::memcpy(&out[static_cast<std::size_t>(g) * kD], &all[(page * 16 + g % 16) * kD], 2 * kD);
        }
        return out;
    }
    std::vector<float> ring(int row) const {
        const auto all = download<float>(ring_, ring_.bytes / 4);
        return {all.begin() + row * kRing * kD, all.begin() + (row + 1) * kRing * kD};
    }

private:
    ops::GroupIndexState state() {
        return {Tensor(pages_.p, DType::BF16, {32, 64, 1, per_row_ * rows_}), Tensor(ring_.p, DType::FP32, {kD, kRing, rows_}),
                Tensor(rope_.p, DType::I32, {3, kRing, rows_})};
    }
    ops::GroupIndexWeights weights() {
        return {Tensor(token_norm_.p, DType::BF16, {kD}), Tensor(value_.p, DType::FP32, {kD, kD}), Tensor(gate_.p, DType::FP32, {kD, kD}),
                Tensor(bias_.p, DType::FP32, {kD, 4}), Tensor(group_norm_.p, DType::FP32, {kD}), 1e-5F, theta_};
    }
    float theta_;
    int context_, rows_, per_row_;
    DeviceBuffer pages_, ring_, rope_, value_, gate_, bias_, group_norm_, token_norm_, table_;
    std::vector<std::int32_t> table_host;
};

// ---------------------------------------------------------------------------------------- FP64 oracle

struct Oracle {
    const Weights& w;
    std::vector<double> frequency;
    explicit Oracle(const Weights& weights) : w(weights) {
        for (int j = 0; j < 32; ++j) {
            const double exact = std::pow(static_cast<double>(w.theta), -2.0 * j / 64.0);
            // The model's constant is evaluated in FP32: 1 / powf(theta, 2j / 64).
            const float f = 1.0F / std::pow(w.theta, static_cast<float>(2 * j) / 64.0F);
            expect(std::fabs(f - exact) <= 4 * kU * exact, "inverse frequency " + std::to_string(j));
            frequency.push_back(f);
        }
    }
    // x[64..127] rotated; t gains the arithmetic error of the rotation and the rotated input error.
    void rotate(double* x, double* t, const std::int32_t* rope) const {
        for (int j = 0; j < 32; ++j) {
            const int axis = j < 30 ? j % 3 : 0;
            const double a = rope[axis] * frequency[j], c = std::cos(a), s = std::sin(a);
            double &e = x[64 + 2 * j], &o = x[65 + 2 * j], &te = t[64 + 2 * j], &to = t[65 + 2 * j];
            const double e1 = e * c - o * s, o1 = o * c + e * s, slack = 8 * kU * (std::fabs(e) + std::fabs(o));
            const double t1 = te * std::fabs(c) + to * std::fabs(s) + slack, t2 = to * std::fabs(c) + te * std::fabs(s) + slack;
            e = e1, o = o1, te = t1, to = t2;
        }
    }
    void token_key(const float* raw, double* k) const {
        double square = 0;
        for (int d = 0; d < kD; ++d) { k[d] = raw[d], square += k[d] * k[d]; }
        const double r = 1.0 / std::sqrt(square / kD + 1e-5F);
        for (int d = 0; d < kD; ++d) { k[d] *= r * w.token_norm[d]; }
    }
    void group_key(const double (*k)[kD], const std::int32_t* rope, double* out, double* tol) const {
        double square = 0, error = 0;
        for (int d = 0; d < kD; ++d) {
            double v[4], z[4], ev[4], ez = 0;
            for (int i = 0; i < 4; ++i) {
                double mv = 0, mz = 0;
                v[i] = z[i] = 0;
                for (int c = 0; c < kD; ++c) {
                    const double a = w.value[d * kD + c] * k[i][c], b = w.gate[d * kD + c] * k[i][c];
                    v[i] += a, z[i] += b, mv += std::fabs(a), mz += std::fabs(b);
                }
                z[i] += w.bias[i * kD + d];
                ev[i] = L(kD) * mv;
                ez    = std::max(ez, L(kD) * mz + 4 * kU * std::fabs(z[i]));
            }
            const double peak = *std::max_element(z, z + 4);
            double total = 0, sum = 0, reach = 0, drift = 0;
            for (int i = 0; i < 4; ++i) { total += std::exp(z[i] - peak); }
            for (int i = 0; i < 4; ++i) {
                const double p = std::exp(z[i] - peak) / total;
                sum += p * v[i], reach += p * std::fabs(v[i]), drift += p * ev[i];
            }
            out[d] = sum;
            tol[d] = drift + (4 * ez + 16 * kU) * reach;
            square += sum * sum, error += tol[d] * tol[d];
        }
        const double r = 1.0 / std::sqrt(square / kD + 1e-5F), rho = std::sqrt(error / (square + kD * 1e-5)) + 40 * kU;
        for (int d = 0; d < kD; ++d) {
            out[d] *= r * w.group_norm[d];
            tol[d] = tol[d] * r * std::fabs(w.group_norm[d]) + rho * std::fabs(out[d]);
        }
        rotate(out, tol, rope);
        for (int d = 0; d < kD; ++d) { tol[d] += 1e-38; }
    }
    // The BF16 rotated query and the error its rounding may have.
    void query(const float* raw, const std::int32_t* rope, double* q, double* dq) const {
        for (int d = 0; d < kD; ++d) { q[d] = raw[d], dq[d] = 0; }
        rotate(q, dq, rope);
        for (int d = 0; d < kD; ++d) {
            const float low = bf16_to_f32(f32_to_bf16(static_cast<float>(q[d] - dq[d])));
            const float high = bf16_to_f32(f32_to_bf16(static_cast<float>(q[d] + dq[d])));
            dq[d] = high - low;
            q[d]  = low == high ? low : bf16_to_f32(f32_to_bf16(static_cast<float>(q[d])));
        }
    }
    void scores(const float* raw_query, const float* weight, const std::int32_t* rope, const std::vector<bits16>& keys, int n,
                std::vector<double>& s, std::vector<double>& t) const {
        std::vector<double> q(kH * kD), dq(kH * kD);
        for (int h = 0; h < kH; ++h) { query(raw_query + h * kD, rope, &q[h * kD], &dq[h * kD]); }
        s.assign(n, 0.0), t.assign(n, 0.0);
        for (int g = 0; g < n; ++g) {
            double k[kD];
            for (int d = 0; d < kD; ++d) { k[d] = bf16_to_f32(keys[static_cast<std::size_t>(g) * kD + d]); }
            for (int h = 0; h < kH; ++h) {
                double dot = 0, reach = 0, slack = 0;
                for (int d = 0; d < kD; ++d) {
                    const double a = q[h * kD + d] * k[d];
                    dot += a, reach += std::fabs(a), slack += dq[h * kD + d] * std::fabs(k[d]);
                }
                const double weight_h = weight[h];
                s[g] += weight_h * std::max(dot, 0.0);
                t[g] += std::fabs(weight_h) * (L(kD) * reach + slack + 24 * kU * std::fabs(dot));
            }
        }
    }
};

struct Tally {
    double worst_token = 0, worst_group = 0, worst_score = 0;
    int columns = 0, same_set = 0;
};

// The list of a column at position p is well formed, is the exact top 511 of the Op's own scores, and agrees
// with the FP64 scores of the represented keys.
void check_column(const std::string& label, const Oracle& oracle, const Lists& lists, int column, int p, const float* q, const float* w,
                  const std::int32_t* rope, const std::vector<bits16>& keys, Tally& tally) {
    const std::int32_t* list = &lists.groups[static_cast<std::size_t>(column) * kList];
    const int own = p / 4, count = lists.counts[column];
    bool form = count == std::min(own, kPrior) + 1 && list[count - 1] == own;
    for (int i = 0; i + 1 < count; ++i) { form &= list[i] >= 0 && list[i] < list[i + 1]; }
    for (int i = count; i < kList; ++i) { form &= list[i] == -1; }
    expect(form, label + ": malformed list at position " + std::to_string(p));
    if (own <= kPrior || !form) { return; }
    const float* got = &lists.scores[static_cast<std::size_t>(column) * lists.stride];
    std::vector<int> order(own);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return got[a] != got[b] ? got[a] > got[b] : a < b; });
    std::sort(order.begin(), order.begin() + kPrior);
    expect(std::equal(list, list + kPrior, order.begin()), label + ": not the top 511 of its own scores at " + std::to_string(p));
    std::vector<double> s, t;
    oracle.scores(q, w, rope, keys, own, s, t);
    std::vector<char> kept(own, 0);
    for (int i = 0; i < kPrior; ++i) { kept[list[i]] = 1; }
    double low = HUGE_VAL, high = -HUGE_VAL; // kept + tolerance, dropped - tolerance
    for (int g = 0; g < own; ++g) {
        const double r    = std::isfinite(got[g]) ? std::fabs(got[g] - s[g]) / (t[g] + 1e-38) : HUGE_VAL;
        tally.worst_score = std::max(tally.worst_score, r);
        if (kept[g]) { low = std::min(low, s[g] + t[g]); } else { high = std::max(high, s[g] - t[g]); }
    }
    expect(high <= low, label + ": dropped a group that scores higher at " + std::to_string(p));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
    std::sort(order.begin(), order.begin() + kPrior);
    ++tally.columns;
    tally.same_set += std::equal(list, list + kPrior, order.begin());
}

std::vector<std::int32_t> text_rope(int n) {
    std::vector<std::int32_t> r(3 * static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < r.size(); ++i) { r[i] = static_cast<std::int32_t>(i / 3); }
    return r;
}

// Keys, scores and lists of a sequence against FP64; `rope` null for text.
void oracle_case(const std::string& label, int n, const std::vector<int>& probes, bool images, std::uint32_t seed, float theta) {
    Weights w = random_weights(seed);
    w.theta   = theta;
    const Oracle oracle(w);
    const Tokens x = random_tokens(n, seed + 1, static_cast<int>(probes.size())); // query i belongs to probes[i]
    std::vector<std::int32_t> rope = text_rope(n);
    if (images) {
        std::mt19937 rng(seed);
        for (int i = 0; i < n; ++i) { rope[3 * i] = i / 3, rope[3 * i + 1] = static_cast<int>(rng() % 90), rope[3 * i + 2] = static_cast<int>(rng() % 160); }
    }
    Device device(w, n);
    Tally tally;
    std::vector<double> keys(static_cast<std::size_t>(n) * kD);
    for (int p = 0; p < n; p += 61) { // 61: groups straddle every call
        const int width = std::min(61, n - p);
        device.step({{&x, 0, p, p, images ? &rope : nullptr}}, width, true, false);
        const std::vector<float> ring = device.ring(0);
        for (int t = p; t < p + width; ++t) {
            double k[kD];
            oracle.token_key(&x.keys[static_cast<std::size_t>(t) * kD], k);
            for (int d = 0; d < kD; ++d) {
                const double got = ring[(t % kRing) * kD + d];
                const double r   = std::isfinite(got) ? std::fabs(got - k[d]) / (40 * kU * std::fabs(k[d]) + 1e-38) : HUGE_VAL;
                tally.worst_token = std::max(tally.worst_token, r);
                keys[static_cast<std::size_t>(t) * kD + d] = got;
            }
        }
    }
    const std::vector<bits16> group_keys = device.group_keys(0, n / 4);
    for (int g = 0; g < n / 4; ++g) {
        double out[kD], tol[kD];
        oracle.group_key(reinterpret_cast<const double(*)[kD]>(&keys[static_cast<std::size_t>(g) * 4 * kD]), &rope[12L * g], out, tol);
        for (int d = 0; d < kD; ++d) {
            const double got  = bf16_to_f32(group_keys[static_cast<std::size_t>(g) * kD + d]);
            tally.worst_group = std::max(tally.worst_group, outside_cell(got, out[d]) / tol[d]);
        }
    }
    for (int i = 0; i < static_cast<int>(probes.size()); ++i) {
        const int p = probes[i];
        std::vector<std::int32_t> at(3 * probes.size());
        std::copy_n(&rope[3L * p], 3, &at[3L * i]);
        const Lists lists = device.step({{&x, 0, p, i, images ? &at : nullptr}}, 1, false, true, true);
        check_column(label, oracle, lists, 0, p, &x.queries[static_cast<std::size_t>(i) * kH * kD], &x.weights[static_cast<std::size_t>(i) * kH],
                     &rope[3L * p], group_keys, tally);
    }
    expect(tally.worst_token <= 1 && tally.worst_group <= 1 && tally.worst_score <= 1, label + ": error above its criterion");
    std::printf("%-28s error/criterion: token key %.3f, group key %.3f, score %.3f; lists equal to FP64's %d of %d\n", label.c_str(),
                tally.worst_token, tally.worst_group, tally.worst_score, tally.same_set, tally.columns);
}

// ---------------------------------------------------------------------------------------- bit equality

struct Truth {
    std::vector<std::int32_t> groups, counts;
    std::vector<bits16> keys;
};

void compare(const std::string& label, const Truth& truth, const Lists& got, int column, int position, int width) {
    const auto a = got.groups.begin() + static_cast<std::ptrdiff_t>(column) * kList;
    expect(std::equal(a, a + static_cast<std::ptrdiff_t>(width) * kList, truth.groups.begin() + static_cast<std::ptrdiff_t>(position) * kList) &&
               std::equal(got.counts.begin() + column, got.counts.begin() + column + width, truth.counts.begin() + position),
           label + ": different groups in the call at " + std::to_string(position));
}

void run_cuts(const std::string& label, const Weights& w, const Tokens& x, const Truth& truth, const std::vector<int>& widths) {
    Device device(w, x.n);
    int p = 0;
    for (const int width : widths) {
        compare(label, truth, device.step({{&x, 0, p, p}}, width), 0, p, width);
        p += width;
    }
    expect(p == x.n, label + ": bad schedule");
    expect(device.group_keys(0, x.n / 4) == truth.keys, label + ": different group keys");
}

std::vector<int> fill(std::vector<int> widths, int n, int rest = 1 << 30) {
    int p = 0;
    std::vector<int> out;
    for (const int v : widths) { if (p < n) { out.push_back(std::min(v, n - p)), p += out.back(); } }
    while (p < n) { out.push_back(std::min(rest, n - p)), p += out.back(); }
    return out;
}

void cuts_and_rollback() {
    constexpr int n = 2600;
    const Weights w = random_weights(11);
    const Tokens x  = random_tokens(n, 12);
    Truth truth;
    {
        Device device(w, n);
        const Lists all = device.step({{&x, 0, 0, 0}}, n);
        truth           = {all.groups, all.counts, device.group_keys(0, n / 4)};
        expect(truth.counts[2047] == 512 && truth.counts[2043] == 511 && truth.groups[2047 * kList] == 0, "2047 keeps every group");
        int dropped = 0;
        for (int g = 0; g < 512; ++g) { dropped += !std::binary_search(&truth.groups[2048 * kList], &truth.groups[2048 * kList] + 511, g); }
        expect(dropped == 1, "position 2048 drops exactly one group");
    }
    int schedules = 0;
    const auto cut = [&](const std::string& name, const std::vector<int>& widths) { run_cuts(name, w, x, truth, widths), ++schedules; };
    cut("one token at a time", fill({}, n, 1));
    for (const int step : {2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 509, 512, 1000}) { cut("calls of " + std::to_string(step), fill({}, n, step)); }
    cut("2030 then single tokens", fill({2030}, 2053, 1).empty() ? std::vector<int>{} : [&] {
        std::vector<int> v{2030};
        v.insert(v.end(), 23, 1);
        return fill(v, n);
    }());
    // Every cut near a group edge, and every second cut after it.
    for (const int edge : {4, 64, 512, 2044, 2048, 2052, 2112}) {
        for (int a = edge - 3; a <= edge + 3; ++a) {
            for (int b = 1; b <= 8; ++b) { cut("cut " + std::to_string(a) + "+" + std::to_string(b), fill({a, b}, n)); }
        }
    }
    std::mt19937 rng(5);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<int> v;
        for (int p = 0; p < n;) { v.push_back(rng() % 3 == 0 ? 1 + static_cast<int>(rng() % 400) : 1 + static_cast<int>(rng() % 9)), p += v.back(); }
        cut("random cuts " + std::to_string(trial), fill(v, n));
    }
    std::printf("cuts: %d schedules of %d tokens bit-identical so far, failures %d\n", schedules, n, failures);

    // Drafts of 1..8 tokens of which `kept` are right; the wrong ones come from an unrelated text. The state is
    // never repaired: every case runs on from the state the last one left.
    const Tokens wrong = random_tokens(4096, 99);
    int cases = 0;
    for (const int start : {0, 1, 2, 3, 4, 5, 61, 62, 63, 64, 65, 510, 511, 512, 2030, 2040, 2041, 2042, 2043, 2044, 2045, 2046, 2047, 2048,
                            2049, 2050, 2051, 2052, 2111, 2112}) {
        Device device(w, n);
        int held = 0;
        if (start > 0) { device.step({{&x, 0, 0, 0}}, start, true, false), held = start; }
        for (int length = 1; length <= 8; ++length) {
            for (int kept = 0; kept < length; ++kept) {
                const int p = held;
                if (p + 12 > n) { break; }
                Tokens draft = random_tokens(0, 0, 0);
                draft.n      = length;
                const auto mix = [&](std::vector<float>& to, const std::vector<float>& good, const std::vector<float>& bad, std::size_t per) {
                    to.assign(good.begin() + static_cast<std::ptrdiff_t>(p * per), good.begin() + static_cast<std::ptrdiff_t>((p + kept) * per));
                    const std::size_t from = rng() % 4000;
                    to.insert(to.end(), bad.begin() + static_cast<std::ptrdiff_t>(from * per), bad.begin() + static_cast<std::ptrdiff_t>((from + length - kept) * per));
                };
                mix(draft.keys, x.keys, wrong.keys, kD), mix(draft.queries, x.queries, wrong.queries, kH * kD), mix(draft.weights, x.weights, wrong.weights, kH);
                const Lists got = device.step({{&draft, 0, p, 0}}, length);
                if (kept > 0) { compare("draft's right tokens", truth, got, 0, p, kept); }
                held = p + kept;
                // Decode on for a few tokens every other case, so rollbacks also follow rollbacks directly.
                if (cases % 2 == 0) {
                    const int q = held, more = 1 + cases % 5;
                    compare("after rollback", truth, device.step({{&x, 0, q, q}}, more), 0, q, more), held += more;
                }
                ++cases;
            }
        }
        const int q = held;
        compare("after all rollbacks", truth, device.step({{&x, 0, q, q}}, n - q), 0, q, n - q);
        expect(device.group_keys(0, n / 4) == truth.keys, "group keys after rollbacks from " + std::to_string(start));
    }
    // The longest legal rollback: 61 tokens past a group with three committed members.
    {
        Device device(w, n);
        device.step({{&x, 0, 0, 0}}, 2051, true, false);
        device.step({{&wrong, 0, 2051, 0}}, 61, true, false);
        compare("61-token rollback", truth, device.step({{&x, 0, 2051, 2051}}, n - 2051), 0, 2051, n - 2051);
    }
    std::printf("rollback: %d drafts, failures %d\n", cases, failures);
}

// A column's scores, not only its list, have the same bits at every width and tile.
void widths_and_batches() {
    constexpr int n = 5000;
    const Weights w = random_weights(21);
    const Tokens x  = random_tokens(n, 22);
    Device device(w, n);
    device.step({{&x, 0, 0, 0}}, n, true, false);
    constexpr int first = 4900;
    std::vector<Lists> alone;
    for (int i = 0; i < 64; ++i) { alone.push_back(device.step({{&x, 0, first + i, first + i}}, 1, false, true, true)); }
    for (const int width : {2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33, 63, 64}) {
        for (const int offset : {0, 1, 3}) {
            if (offset + width > 64) { continue; }
            const Lists got = device.step({{&x, 0, first + offset, first + offset}}, width, false, true, true);
            for (int c = 0; c < width; ++c) {
                const Lists& one = alone[offset + c];
                const int own    = (first + offset + c) / 4;
                expect(std::memcmp(&got.scores[static_cast<std::size_t>(c) * got.stride], one.scores.data(), own * 4) == 0,
                       "score bits at width " + std::to_string(width) + " column " + std::to_string(c));
                expect(std::equal(one.groups.begin(), one.groups.end(), got.groups.begin() + c * kList), "list at width " + std::to_string(width));
            }
        }
    }
    // Eight sequences of different lengths, texts and table rows, in one call and alone.
    std::vector<Tokens> texts;
    for (int i = 0; i < 8; ++i) { texts.push_back(random_tokens(n, 100 + i)); }
    const int at[8] = {0, 3, 510, 2046, 2047, 2049, 3333, 4981};
    for (const int width : {1, 2, 5, 9, 19}) {
        Device together(w, n, 8);
        std::vector<Device::Part> parts;
        for (int i = 0; i < 8; ++i) {
            if (at[i] > 0) { together.step({{&texts[i], 7 - i, 0, 0}}, at[i], true, false); }
            parts.push_back({&texts[i], 7 - i, at[i], at[i]});
        }
        const Lists got = together.step(parts, width);
        for (int i = 0; i < 8; ++i) {
            Device single(w, n, 1, 1234);
            const Lists all = single.step({{&texts[i], 0, 0, 0}}, at[i] + width);
            expect(std::equal(all.groups.end() - width * kList, all.groups.end(), got.groups.begin() + i * width * kList), "batched sequence " + std::to_string(i));
            expect(together.group_keys(7 - i, (at[i] + width) / 4) == single.group_keys(0, (at[i] + width) / 4), "batched keys " + std::to_string(i));
        }
    }
    std::printf("widths and batches: failures %d\n", failures);
}

// 32K and 128K: the state after different cuts, and the lists of the last tokens in one call, in small calls
// and after a rejected draft.
void long_context(int n) {
    constexpr int tail = 200; // crosses the 128-column passes
    const Weights w = random_weights(51);
    const Tokens x = random_tokens(n, 52, tail), wrong = random_tokens(64, 53);
    const int start = n - tail;
    Device wide(w, n);
    for (int p = 0; p < start; p += 8192) { wide.step({{&x, 0, p, p}}, std::min(8192, start - p), true, false); }
    Tokens last; // the tail's inputs from column 0
    last.n = tail;
    last.keys.assign(x.keys.end() - tail * kD, x.keys.end()), last.queries = x.queries, last.weights = x.weights;
    const Lists all = wide.step({{&last, 0, start, 0}}, tail);
    const std::vector<bits16> keys = wide.group_keys(0, n / 4);

    Device cut(w, n);
    std::mt19937 rng(54);
    for (int p = 0; p < start;) {
        const int left = start - p, width = std::min(left, left > 3000 ? 1 + static_cast<int>(rng() % 7000) : 1 + static_cast<int>(rng() % 9));
        cut.step({{&x, 0, p, p}}, width, true, false), p += width;
    }
    for (int p = 0; p < tail;) {
        const int width = std::min(tail - p, 1 + static_cast<int>(rng() % 8));
        cut.step({{&wrong, 0, start + p, 8}}, std::min(8, tail - p)); // a draft that is wholly rejected
        const Lists got = cut.step({{&last, 0, start + p, p}}, width);
        expect(std::equal(got.groups.begin(), got.groups.end(), all.groups.begin() + static_cast<std::ptrdiff_t>(p) * kList), "long context lists at " + std::to_string(start + p));
        p += width;
    }
    expect(cut.group_keys(0, n / 4) == keys, "long context keys");
    std::printf("cuts and rollback at %d tokens: failures %d\n", n, failures);
}

// Equal scores: whole-sequence ties (more tied groups than the candidate buffer holds), ties across the cut,
// zero and negative scores.
void ties() {
    constexpr int n = 40000;
    Weights w = random_weights(31);
    for (int d = 64; d < kD; ++d) { w.group_norm[d] = 0.0F; } // no rotated channel: equal tokens, equal keys
    const Tokens base = random_tokens(16, 32);
    for (const int kinds : {1, 2, 3}) {
        Tokens x;
        x.n = n;
        for (int i = 0; i < n; ++i) {
            const int source = (i / 4) % kinds * 4 + i % 4;
            x.keys.insert(x.keys.end(), base.keys.begin() + source * kD, base.keys.begin() + (source + 1) * kD);
        }
        Device device(w, n);
        device.step({{&x, 0, 0, 0}}, n, true, false);
        for (const float sign : {1.0F, -1.0F, 0.0F}) {
            Tokens q = base;
            for (auto& v : q.weights) { v = sign * std::fabs(v); }
            for (const int p : {2048, 2051, 2052, 9001, 39999}) {
                for (const int width : {1, 8}) {
                    if (p + width > n) { continue; }
                    const Lists got = device.step({{&q, 0, p, 0}}, width, false, true, true);
                    for (int c = 0; c < width; ++c) {
                        const int own    = (p + c) / 4;
                        const float* s   = &got.scores[static_cast<std::size_t>(c) * got.stride];
                        for (int g = kinds; g < own; ++g) { if (s[g] != s[g % kinds]) { expect(false, "scores are not tied"); break; } }
                        std::vector<int> order(own);
                        std::iota(order.begin(), order.end(), 0);
                        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
                        std::sort(order.begin(), order.begin() + kPrior);
                        const auto* list = &got.groups[static_cast<std::size_t>(c) * kList];
                        expect(std::equal(list, list + kPrior, order.begin()) && list[kPrior] == own,
                               "ties: " + std::to_string(kinds) + " kinds at " + std::to_string(p + c));
                    }
                }
            }
        }
    }
    std::printf("ties: failures %d\n", failures);
}

// The debug check accepts a good list and refuses each way it can go wrong.
void list_check() {
    const auto refused = [](int p, const std::vector<std::int32_t>& head, int count) {
        std::vector<std::int32_t> list(kList, -1);
        std::copy(head.begin(), head.end(), list.begin());
        DeviceBuffer dp = upload(std::vector<std::int32_t>{p}), dg = upload(list), dc = upload(std::vector<std::int32_t>{count});
        try {
            ops::group_index_check_lists(Tensor(dp.p, DType::I32, {1}), Tensor(dg.p, DType::I32, {kList, 1}), Tensor(dc.p, DType::I32, {1}));
        } catch (const std::logic_error&) { return true; }
        return false;
    };
    expect(!refused(9, {0, 1, 2}, 3) && !refused(0, {0}, 1), "the check accepts good lists");
    expect(refused(9, {0, 1, 3}, 3), "own group differs from p / 4");
    expect(refused(9, {0, 1}, 2), "own group missing");
    expect(refused(9, {1, 0, 2}, 3), "not ascending");
    expect(refused(9, {0, 1, 2, 5}, 3), "an entry past the count");
}

// The selection's pipeline copies, atomics and last-block hand-over: the same call again and again, beside another stream.
void repeats() {
    constexpr int n = 40000;
    Device device(random_weights(3), n);
    const Tokens x = random_tokens(n, 61, 200); // the last 200 columns carry queries
    device.step({{&x, 0, 0, 0}}, n, true, false);
    for (const int width : {1, 8, 200}) { device.step({{&x, 0, n - width, 200 - width}}, width, false, true, false, 20); }
    std::printf("repeats: failures %d\n", failures);
}

// The three projections in front of the Op, as the model must run them: a column's bits at any width.
void projections() {
    constexpr int n = 200;
    std::mt19937 rng(41);
    std::normal_distribution<float> g;
    const auto noise = [&](std::size_t count) {
        std::vector<bits16> v(count);
        for (auto& x : v) { x = f32_to_bf16(g(rng)); }
        return upload(v);
    };
    for (const auto& [rows, k] : {std::pair{128, 3072}, std::pair{16, 3072}, std::pair{2048, 1024}}) {
        DeviceBuffer w = noise(static_cast<std::size_t>(rows) * k), x = noise(static_cast<std::size_t>(n) * k);
        const Tensor weight(w.p, DType::BF16, {k, rows});
        const Tensor* const list[] = {&weight};
        const auto run = [&](int first, int width) {
            DeviceBuffer y(static_cast<std::size_t>(rows) * width * 4);
            Tensor out(y.p, DType::FP32, {rows, width});
            ops::projection_fp32(Tensor(static_cast<bits16*>(x.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, width}), list, out, nullptr);
            cuda_synchronize();
            return download<std::uint32_t>(y, static_cast<std::size_t>(rows) * width);
        };
        const auto all = run(0, n);
        for (const int width : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 65, 128}) {
            for (const int first : {0, 1, n - width}) {
                const auto part = run(first, width);
                expect(std::equal(part.begin(), part.end(), all.begin() + static_cast<std::ptrdiff_t>(first) * rows),
                       "projection " + std::to_string(rows) + " x " + std::to_string(k) + " at width " + std::to_string(width));
            }
        }
    }
    std::printf("projections: failures %d\n", failures);
}

// Stage 0's golden data. Its token keys are already normalized, so each token goes in as a call of its own whose
// raw key is constant (norm 1) and whose token_norm is the key; its queries are already rotated, so they are
// selected with rotary position 0.
void golden(const std::string& directory, int layer) {
    const auto f = hy4_fixture::load(directory + "/indexer_l" + std::to_string(layer) + ".safetensors");
    const auto floats = [&](const char* name) { return std::vector<float>(f.at(name).as<float>(), f.at(name).as<float>() + f.at(name).size()); };
    const std::vector<float> token_key = floats("token_key"), group_key = floats("group_key"), query = floats("query"), head_weight = floats("head_weight");
    const int n = static_cast<int>(f.at("token_key").shape[0]), groups = n / 4, probes = static_cast<int>(f.at("query_position").size());
    Weights w;
    w.value = floats("value_proj"), w.gate = floats("gate_proj"), w.bias = floats("intra_group_ape"), w.group_norm = floats("pool_norm");
    w.token_norm.assign(kD, 1.0F);
    Device device(w, n);
    Tokens constant;
    constant.keys.assign(kD, 0x1p20F);
    for (int t = 0; t < n; ++t) {
        device.set_token_norm(&token_key[static_cast<std::size_t>(t) * kD]);
        device.step({{&constant, 0, t, 0}}, 1, true, false);
    }
    const std::vector<bits16> keys = device.group_keys(0, groups);
    double worst_score = 0;
    std::vector<float> key_values(keys.size());
    std::transform(keys.begin(), keys.end(), key_values.begin(), [](bits16 b) { return bf16_to_f32(b); });
    const double worst_key = hy4_fixture::worst_ratio(key_values.data(), f.at("pooled"), f.at("tol_pooled"), true);
    device.set_group_keys(0, group_key); // the scores' represented input
    const std::int32_t* selected = f.at("selected_prior_groups").as<std::int32_t>();
    const double *score = f.at("score").as<double>(), *score_tolerance = f.at("tol_score").as<double>();
    int differing = 0;
    for (int q = 0; q < probes; ++q) {
        const int p = f.at("query_position").as<std::int32_t>()[q], own = p / 4;
        Tokens one;
        one.queries.assign(&query[static_cast<std::size_t>(q) * kH * kD], &query[static_cast<std::size_t>(q) * kH * kD] + kH * kD);
        one.weights.assign(&head_weight[static_cast<std::size_t>(q) * kH], &head_weight[static_cast<std::size_t>(q) * kH] + kH);
        const std::vector<std::int32_t> still(3, 0);
        const Lists got = device.step({{&one, 0, p, 0, &still}}, 1, false, true, true);
        expect(got.counts[0] == std::min(own, kPrior) + 1 && got.groups[got.counts[0] - 1] == own, "golden: own group at " + std::to_string(p));
        std::vector<int> mine(got.groups.begin(), got.groups.begin() + got.counts[0] - 1), theirs, differ;
        for (int k = 0; k < kPrior; ++k) { if (selected[q * kPrior + k] >= 0) { theirs.push_back(selected[q * kPrior + k]); } }
        expect(mine.size() == theirs.size(), "golden: list length at " + std::to_string(p));
        std::set_symmetric_difference(mine.begin(), mine.end(), theirs.begin(), theirs.end(), std::back_inserter(differ));
        for (const int g : differ) { expect(f.at("ambiguous").bytes[static_cast<std::size_t>(q) * groups + g] != 0, "golden: group " + std::to_string(g) + " at " + std::to_string(p)); }
        differing += !differ.empty();
        if (own > kPrior) {
            for (int g = 0; g < own; ++g) {
                const double error = std::fabs(got.scores[g] / std::sqrt(2048.0) - score[q * groups + g]) / score_tolerance[q * groups + g];
                worst_score        = std::max(worst_score, std::isnan(error) ? HUGE_VAL : error);
            }
        }
    }
    expect(worst_key <= 1 && worst_score <= 1, "golden: above the fixture's tolerance");
    std::printf("golden layer %d: error/tolerance: group key %.3f, score %.3f; lists that differ (ambiguous only) %d of %d\n", layer, worst_key, worst_score, differing, probes);
}

} // namespace

INFERNIX_OP_TEST(group_index) {
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    list_check();
    oracle_case("text, 2.3K", 2300, {0, 5, 2043, 2047, 2048, 2049, 2051, 2052, 2299}, false, 1, 1e7F);
    oracle_case("image positions, 3K", 3000, {2048, 2601, 2998, 2999}, true, 2, 1e7F);
    oracle_case("theta 1e4, 6K", 6000, {4097, 5555, 5999}, false, 3, 1e4F);
    oracle_case("text, 32K", 32768, {8191, 16385, 30001, 32764, 32767}, false, 4, 1e7F);
    oracle_case("text, 128K", 131072, {65537, 131000, 131068, 131071}, false, 5, 1e7F);
    cuts_and_rollback();
    long_context(32768);
    long_context(131072);
    widths_and_batches();
    ties();
    repeats();
    projections();
    std::printf("group_index: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}

INFERNIX_OP_TEST(group_index_golden) {
    if (infernix::test::hy4_flash::fixtures().empty()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    for (const int layer : {0, 5}) { golden(infernix::test::hy4_flash::fixtures(), layer); }
    std::printf("group_index_golden: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
