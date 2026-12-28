// latent_rows / latent_rows_store / latent_attention (Hy4.1 Flash's gated latent attention with a sink)
// against FP64, and their state rules.
//
// Oracle: the reference formula with every key and value EXPANDED per head (the op never does that):
//   k = [W_k c ; r], z = <q, k> / 16, softmax over the attended tokens and the unscaled sink,
//   o = sum p W_v c, out = o sigmoid(gate).
// Latent sums are accumulated before W_v to keep 32K contexts affordable; expanded_head() checks that
// step against full value expansion on sample cells.
//
// Criterion: the golden fixtures' FP32 bound, u = 2^-24:
//   dt(a, b) = 6u sqrt(sum (a b)^2 (1 + n/2) + n (sum a b)^2 / 3), six times the expected error of an n-term sum;
//   independent errors pass through a second product as a root sum of squares. Plus half a BF16 step.
// The BF16 pairs inside the op (about 2^-16) must fit in that; nothing is added for them.
// Rows: normalization L(512) + 8u relative, rotation hypot(e, o) 6u (the angle is FP64), plus half a ulp.
// State: every schedule of the same tokens must give the same BITS as the one-call run (same route) and
// meet the criterion on every route.
//
// latent_attention_golden (needs INFERNIX_HY4_FIXTURES, hy4_flash_fixtures.h): the real-weight goldens.

#include "hy4_flash_fixtures.h"
#include "infernix/ops/hy4_latent_attention.h"

#include "core/device.h"
#include "ops/host_parallel.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace infernix;
using infernix::test::bf16_to_f32;
using infernix::test::f32_to_bf16;

namespace {

constexpr int kRow = 576, kValue = 512, kHead = 256, kPlain = 192;
constexpr double kU = 0x1p-24;
double lam(double n) { return 4.0 * std::sqrt(n) * kU; }
double half_ulp(double v) { return v == 0.0 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(std::abs(v)) - 8); }

int failures = 0;
double worst_seen = 0.0;
// The larger of the two; a NaN counts as infinite, for as a NaN it would give way to the next value.
void raise(double& worst, double r) {
    if (!(r <= worst)) { worst = std::isnan(r) ? HUGE_VAL : r; }
}
// FNV-1a over every output of the runs below: equal digests before and after a kernel change mean equal bits.
std::uint64_t digest = 0xcbf29ce484222325ULL;
void absorb(const std::vector<std::uint16_t>& v) {
    for (const std::uint16_t x : v) { digest = (digest ^ x) * 0x100000001b3ULL; }
}
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

template <class T> std::shared_ptr<DeviceBuffer> upload(const std::vector<T>& v) {
    auto d = std::make_shared<DeviceBuffer>(std::max<std::size_t>(v.size() * sizeof(T), 16));
    if (!v.empty()) { CUDA_CHECK(cudaMemcpy(d->p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    return d;
}
std::vector<std::uint16_t> download(const void* p, std::size_t n) {
    std::vector<std::uint16_t> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, 2 * n, cudaMemcpyDeviceToHost));
    return h;
}

// ---- weights

double e4m3(std::uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return c & 0x80 ? -v : v;
}

struct Matrix { // rows x 512
    int rows = 0;
    std::vector<double> w;
    std::shared_ptr<DeviceBuffer> d_values, d_scales;
    ops::LatentMatrix view;

    static Matrix bf16(int rows, const std::vector<std::uint16_t>& v) {
        Matrix m;
        m.rows = rows;
        m.w.resize(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) { m.w[i] = bf16_to_f32(v[i]); }
        m.d_values = upload(v);
        m.view     = {m.d_values->p, nullptr};
        return m;
    }
    static Matrix random(int rows, bool fp8, double sigma, std::mt19937_64& rng) {
        std::normal_distribution<float> g(0.0F, static_cast<float>(sigma));
        if (!fp8) {
            std::vector<std::uint16_t> v(static_cast<std::size_t>(rows) * kValue);
            for (auto& x : v) { x = f32_to_bf16(g(rng)); }
            return bf16(rows, v);
        }
        Matrix m;
        m.rows = rows;
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * kValue);
        std::vector<std::uint16_t> scales(rows);
        m.w.resize(codes.size());
        for (int r = 0; r < rows; ++r) {
            const double s = bf16_to_f32(scales[r] = f32_to_bf16(static_cast<float>(sigma / 60.0) * (1.0F + (r % 7) / 5.0F)));
            for (int k = 0; k < kValue; ++k) {
                std::uint8_t c;
                do { c = static_cast<std::uint8_t>(rng()); } while ((c & 0x7F) == 0x7F); // every finite code, subnormals too
                codes[static_cast<std::size_t>(r) * kValue + k] = c;
                m.w[static_cast<std::size_t>(r) * kValue + k]   = e4m3(c) * s;
            }
        }
        m.d_values = upload(codes);
        m.d_scales = upload(scales);
        m.view     = {m.d_values->p, m.d_scales->p};
        return m;
    }
};

// ---- oracle

struct Cell {
    std::vector<double> out, tol; // [256]
};

double dt(double squares, double sum, double n) { return 6 * kU * std::sqrt(squares * (1 + n / 2) + n * sum * sum / 3); }

// One head of one column. q: 256 values after rotation; rows: the attended cache rows.
Cell oracle(const Matrix& wk, const Matrix& wv, int h, const double* q, double sink, const std::vector<const double*>& rows) {
    std::vector<double> qa(kRow, 0.0), eq(kRow, 0.0);
    for (int k = 0; k < kPlain; ++k) {
        const double* w = &wk.w[(static_cast<std::size_t>(h) * kPlain + k) * kValue];
        for (int m = 0; m < kValue; ++m) {
            qa[m] += w[m] * q[k];
            eq[m] += w[m] * q[k] * w[m] * q[k];
        }
    }
    for (int m = 0; m < kValue; ++m) { eq[m] = dt(eq[m], qa[m], kPlain); }
    for (int m = 0; m < 64; ++m) {
        qa[kValue + m] = q[kPlain + m];
        eq[kValue + m] = 6 * kU * std::hypot(q[kPlain + m], q[kPlain + (m ^ 1)]);
    }
    const std::size_t n = rows.size();
    std::vector<double> z(n), ez(n);
    double top = sink, worst = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        double sum = 0.0, squares = 0.0, carried = 0.0;
        for (int m = 0; m < kRow; ++m) {
            const double t = qa[m] * rows[j][m], e = eq[m] * rows[j][m];
            sum += t;
            squares += t * t;
            carried += e * e;
        }
        z[j]  = sum / 16.0;
        ez[j] = (dt(squares, sum, kRow) + std::sqrt(carried)) / 16.0 + 4 * kU * std::abs(z[j]);
        top   = std::max(top, z[j]);
        worst = std::max(worst, ez[j]);
    }
    double mass = std::exp(sink - top), drift = 0.0;
    for (const double v : z) { mass += std::exp(v - top); }
    std::vector<double> c(kValue, 0.0), ac(kValue, 0.0), sq(kValue, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const double p = std::exp(z[j] - top) / mass;
        drift += p * ez[j];
        for (int m = 0; m < kValue; ++m) {
            const double t = p * rows[j][m];
            c[m] += t;
            ac[m] += std::abs(t);
            sq[m] += t * t;
        }
    }
    std::vector<double> ec(kValue);
    for (int m = 0; m < kValue; ++m) {
        ec[m] = std::sqrt(sq[m]) * 2 * worst + std::abs(c[m]) * 2 * drift + ac[m] * 20 * kU + dt(sq[m], c[m], static_cast<double>(n));
    }
    Cell cell{std::vector<double>(kHead), std::vector<double>(kHead)};
    for (int e = 0; e < kHead; ++e) {
        const double* w = &wv.w[(static_cast<std::size_t>(h) * kHead + e) * kValue];
        double o = 0.0, squares = 0.0, carried = 0.0;
        for (int m = 0; m < kValue; ++m) {
            const double t = w[m] * c[m], d = w[m] * ec[m];
            o += t;
            squares += t * t;
            carried += d * d;
        }
        cell.out[e] = o;
        cell.tol[e] = std::sqrt(carried) + dt(squares, o, kValue);
    }
    return cell;
}

// The same head with K and V fully expanded, as the reference writes it.
std::vector<double> expanded_head(const Matrix& wk, const Matrix& wv, int h, const double* q, double sink,
                                  const std::vector<const double*>& rows) {
    std::vector<double> z, out(kHead, 0.0);
    double mass = std::exp(sink);
    for (const double* r : rows) {
        double s = 0.0;
        for (int k = 0; k < kPlain; ++k) {
            double key = 0.0;
            for (int m = 0; m < kValue; ++m) { key += wk.w[(static_cast<std::size_t>(h) * kPlain + k) * kValue + m] * r[m]; }
            s += key * q[k];
        }
        for (int m = 0; m < 64; ++m) { s += q[kPlain + m] * r[kValue + m]; }
        z.push_back(s / 16.0);
        mass += std::exp(z.back());
    }
    for (std::size_t j = 0; j < rows.size(); ++j) {
        for (int e = 0; e < kHead; ++e) {
            double v = 0.0;
            for (int m = 0; m < kValue; ++m) { v += wv.w[(static_cast<std::size_t>(h) * kHead + e) * kValue + m] * rows[j][m]; }
            out[e] += std::exp(z[j]) / mass * v;
        }
    }
    return out;
}

// ---- a layer with its state, driven like the model program

struct Text { // the raw inputs of N tokens
    int n = 0, heads = 0;
    int first = 0; // queries, gates and groups exist from this token on
    std::vector<std::uint16_t> kv, query, gate; // [n, 576], [n, heads, 256], same
    std::vector<std::vector<std::int32_t>> groups; // sparse: per token, own group last
};

Text random_text(int n, int heads, bool sparse, std::mt19937_64& rng, int first = 0) {
    Text t;
    t.n     = n;
    t.first = first;
    t.heads = heads;
    std::normal_distribution<float> g(0.0F, 1.0F);
    t.kv.resize(static_cast<std::size_t>(n) * kRow);
    for (auto& v : t.kv) { v = f32_to_bf16(g(rng) * 1.5F); }
    // Queries come from a pool: 32K x 32 x 256 fresh normals would only cost time.
    std::vector<std::uint16_t> pool(1 << 20);
    for (auto& v : pool) { v = f32_to_bf16(g(rng)); }
    const std::size_t per = static_cast<std::size_t>(heads) * kHead;
    t.query.resize((n - first) * per);
    t.gate.resize((n - first) * per);
    for (int c = 0; c < n - first; ++c) {
        const std::size_t a = rng() % (pool.size() - per), b = rng() % (pool.size() - per);
        std::copy_n(&pool[a], per, &t.query[c * per]);
        std::copy_n(&pool[b], per, &t.gate[c * per]);
    }
    if (sparse) {
        t.groups.resize(n);
        for (int p = first; p < n; ++p) {
            const int own = p / 4;
            std::vector<std::int32_t>& s = t.groups[p];
            if (own <= 511) {
                s.resize(own);
                std::iota(s.begin(), s.end(), 0);
            } else { // 511 of the earlier complete groups, chosen by the position alone
                std::mt19937 pick(static_cast<unsigned>(p) * 7919U + 13U);
                std::vector<bool> in(own, false);
                for (int k = 0; k < 511;) {
                    const int id = static_cast<int>(pick() % static_cast<unsigned>(own));
                    if (!in[id]) { in[id] = true, ++k; }
                }
                for (int id = 0; id < own; ++id) { if (in[id]) { s.push_back(id); } }
            }
            s.push_back(own);
        }
    }
    return t;
}

struct Layer {
    bool sparse = false;
    int heads = 64, ring = ops::kLatentRing, capacity = 0;
    float theta = 1e4F;
    Matrix wk, wv;
    std::vector<float> sink;
    std::vector<std::uint16_t> norm;
    std::shared_ptr<DeviceBuffer> d_sink, d_norm, d_cache, d_table;
    std::vector<std::int32_t> table;
    ops::LatentRope rope{};

    void finish(int max_tokens) {
        capacity = (max_tokens + 63) / 64 * 64;
        d_sink   = upload(sink);
        d_norm   = upload(norm);
        rope     = ops::make_latent_rope(theta);
        // Row 1 of the tables, pages in reverse order: a wrong page or row lookup cannot go unnoticed.
        const int pages = capacity / 64;
        table.assign(2 * pages, 0);
        for (int p = 0; p < pages; ++p) { table[pages + p] = pages - 1 - p; }
        d_table = upload(table);
        reset();
    }
    void reset() { d_cache = upload(std::vector<std::uint16_t>(static_cast<std::size_t>(sparse ? capacity : 2 * ring) * kRow, 0x7FC0)); }
    ops::LatentCache cache() const {
        if (sparse) { return {Tensor(d_cache->p, DType::BF16, {kRow, 64, 1, capacity / 64}), 0}; }
        return {Tensor(d_cache->p, DType::BF16, {kRow, ring, 2}), ring};
    }
    static Layer random(bool sparse, bool fp8, int max_tokens, std::mt19937_64& rng) {
        Layer l;
        l.sparse = sparse;
        l.heads  = sparse ? 32 : 64;
        l.theta  = sparse ? 1e7F : 1e4F;
        l.wk     = Matrix::random(l.heads * kPlain, fp8, 0.12, rng); // logits of a few units
        l.wv     = Matrix::random(l.heads * kHead, fp8, 0.05, rng);
        std::uniform_real_distribution<float> s(2.0F, 12.0F); // sinks that take a real share
        for (int h = 0; h < l.heads; ++h) { l.sink.push_back(s(rng)); }
        for (int i = 0; i < kValue; ++i) { l.norm.push_back(f32_to_bf16(0.5F + 0.001F * static_cast<float>(i))); }
        l.finish(max_tokens);
        return l;
    }
};

struct Pass {
    std::shared_ptr<DeviceBuffer> positions, row, kv, query, gate, groups, counts;
    ops::LatentBatch batch;
};

// `pick[i]` is the token whose inputs stand at position start + i (drafts may be wrong tokens).
Pass make_pass(const Layer& l, const Text& t, int start, const std::vector<int>& pick, int entries = 512) {
    const int n = static_cast<int>(pick.size());
    std::vector<std::int32_t> pos(n), groups, counts;
    std::vector<std::uint16_t> kv, q, g;
    const std::size_t per = static_cast<std::size_t>(l.heads) * kHead;
    for (int i = 0; i < n; ++i) {
        pos[i] = start + i;
        kv.insert(kv.end(), &t.kv[static_cast<std::size_t>(pick[i]) * kRow], &t.kv[static_cast<std::size_t>(pick[i]) * kRow] + kRow);
        if (pick[i] >= t.first) {
            const std::size_t at = (pick[i] - t.first) * per;
            q.insert(q.end(), &t.query[at], &t.query[at] + per);
            g.insert(g.end(), &t.gate[at], &t.gate[at] + per);
        }
        if (l.sparse) {
            const auto& s = t.groups[start + i];
            counts.push_back(static_cast<std::int32_t>(s.size()));
            groups.insert(groups.end(), s.begin(), s.end());
            groups.resize(static_cast<std::size_t>(i + 1) * entries, -1);
        }
    }
    Pass p;
    p.positions = upload(pos);
    p.row       = upload(std::vector<std::int32_t>{1});
    p.kv = upload(kv), p.query = upload(q), p.gate = upload(g), p.groups = upload(groups), p.counts = upload(counts);
    p.batch.positions  = Tensor(p.positions->p, DType::I32, {n});
    p.batch.table_rows = Tensor(p.row->p, DType::I32, {1});
    if (l.sparse) { p.batch.block_tables = Tensor(l.d_table->p, DType::I32, {l.capacity / 64, 2}); }
    p.batch.width = n;
    return p;
}

// One forward pass as the model program runs it: narrow calls write the cache first and read only it;
// wide calls attend their own rows directly and store them afterwards. `unsaved`: as a drafted block runs, its
// rows are read from the call alone and never reach the cache.
std::vector<std::uint16_t> forward(const Layer& l, const Text& t, int start, const std::vector<int>& pick, bool gated,
                                   bool own_rows, int entries = 512, bool unsaved = false) {
    const int n       = static_cast<int>(pick.size());
    const bool direct = unsaved || (own_rows && !l.sparse); // pages keep every row, so sparse calls store first
    const Pass p    = make_pass(l, t, start, pick, entries);
    const auto cache = l.cache();
    DeviceBuffer rows(static_cast<std::size_t>(n) * kRow * 2), out(static_cast<std::size_t>(n) * l.heads * kHead * 2);
    Tensor t_rows(rows.p, DType::BF16, {kRow, n}), t_out(out.p, DType::BF16, {kHead, l.heads, n});
    const Tensor kv(p.kv->p, DType::BF16, {kRow, n}), norm(l.d_norm->p, DType::BF16, {kValue});
    const Tensor gate(p.gate->p, DType::BF16, {kHead, l.heads, n});
    ops::latent_rows(kv, norm, 1e-5F, l.rope, p.batch, direct ? &t_rows : nullptr, direct ? nullptr : &cache, nullptr);
    ops::LatentAttentionInputs in;
    in.query = Tensor(p.query->p, DType::BF16, {kHead, l.heads, n});
    in.rope  = &l.rope;
    in.key_b = l.wk.view, in.value_b = l.wv.view;
    in.sink  = Tensor(l.d_sink->p, DType::FP32, {l.heads});
    in.cache = cache;
    in.rows  = direct ? &t_rows : nullptr;
    in.gate  = gated ? &gate : nullptr;
    ops::LatentGroups groups{Tensor(p.groups->p, DType::I32, {entries, n}), Tensor(p.counts->p, DType::I32, {n})};
    if (l.sparse) { in.groups = &groups; }
    const std::size_t bytes = ops::latent_attention_workspace_bytes(l.heads, n);
    DeviceBuffer ws(bytes);
    CUDA_CHECK(cudaMemset(ws.p, 0x7F, bytes)); // stale scratch must not matter
    ops::latent_attention(in, p.batch, ws.p, bytes, t_out, nullptr);
    if (direct && !unsaved) { ops::latent_rows_store(t_rows, p.batch, cache, nullptr); }
    infernix::test::cuda_synchronize();
    auto result = download(out.p, static_cast<std::size_t>(n) * l.heads * kHead);
    absorb(result);
    return result;
}

std::vector<int> range(int a, int n) {
    std::vector<int> v(n);
    std::iota(v.begin(), v.end(), a);
    return v;
}

struct RowsOracle {
    std::vector<double> value, tol; // [n, 576], unrounded
};
RowsOracle rows_oracle(const Layer& l, const Text& t) {
    RowsOracle o;
    o.value.resize(t.kv.size());
    o.tol.resize(t.kv.size());
    for (int c = 0; c < t.n; ++c) {
        const std::uint16_t* x = &t.kv[static_cast<std::size_t>(c) * kRow];
        double* v = &o.value[static_cast<std::size_t>(c) * kRow];
        double* e = &o.tol[static_cast<std::size_t>(c) * kRow];
        double sq = 0.0;
        for (int i = 0; i < kValue; ++i) { sq += static_cast<double>(bf16_to_f32(x[i])) * bf16_to_f32(x[i]); }
        const double g = 1.0 / std::sqrt(sq / kValue + static_cast<double>(1e-5F));
        for (int i = 0; i < kValue; ++i) {
            v[i] = bf16_to_f32(x[i]) * g * bf16_to_f32(l.norm[i]);
            e[i] = (lam(512) + 8 * kU) * std::abs(v[i]);
        }
        for (int i = 0; i < 32; ++i) {
            const double a = static_cast<double>(l.rope.inv_freq[i]) * c, ev = bf16_to_f32(x[kValue + 2 * i]), od = bf16_to_f32(x[kValue + 2 * i + 1]);
            v[kValue + 2 * i]     = ev * std::cos(a) - od * std::sin(a);
            v[kValue + 2 * i + 1] = ev * std::sin(a) + od * std::cos(a);
            e[kValue + 2 * i] = e[kValue + 2 * i + 1] = std::hypot(ev, od) * 6 * kU;
        }
    }
    return o;
}

// The cache rows a correct layer holds, as the op stored them (they are represented inputs of the attention).
std::vector<double> stored_rows(const Layer& l, const Text& t) {
    const Pass p = make_pass(l, t, 0, range(0, t.n));
    DeviceBuffer rows(t.kv.size() * 2);
    Tensor t_rows(rows.p, DType::BF16, {kRow, t.n});
    ops::latent_rows(Tensor(p.kv->p, DType::BF16, {kRow, t.n}), Tensor(l.d_norm->p, DType::BF16, {kValue}), 1e-5F, l.rope,
                     p.batch, &t_rows, nullptr, nullptr);
    infernix::test::cuda_synchronize();
    const auto h = download(rows.p, t.kv.size());
    std::vector<double> v(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) { v[i] = bf16_to_f32(h[i]); }
    return v;
}

// Likely mistakes, applied to the oracle: the criterion must reject each of them.
struct Mistake {
    double sink_scale = 1.0;
    double rope_shift = 0.0;
    bool no_sink      = false;
    int window        = 512;
    bool whole_group  = false; // the own group's later tokens too
};

// Largest error / tolerance of `out` (columns `pick`, first at position start) over the sampled heads.
double worst_ratio(const Layer& l, const Text& t, const std::vector<double>& rows, const std::vector<std::uint16_t>& out,
                   int start, const std::vector<int>& columns, bool gated, int head_step, Mistake mistake = {}) {
    std::vector<double> worst(columns.size(), 0.0);
    test::parallel_ranges(static_cast<std::int64_t>(columns.size()), 16, [&](std::int64_t a, std::int64_t b) {
        for (std::int64_t i = a; i < b; ++i) {
            const int p = columns[i];
            std::vector<const double*> att;
            if (l.sparse) {
                for (const int g : t.groups[p]) {
                    for (int k = 4 * g; k < 4 * g + 4 && (k <= p || mistake.whole_group); ++k) { att.push_back(&rows[static_cast<std::size_t>(k) * kRow]); }
                }
            } else {
                for (int k = std::max(0, p + 1 - mistake.window); k <= p; ++k) { att.push_back(&rows[static_cast<std::size_t>(k) * kRow]); }
            }
            for (int h = p % head_step; h < l.heads; h += head_step) {
                const std::size_t at = (static_cast<std::size_t>(p - t.first) * l.heads + h) * kHead;
                const std::size_t o  = (static_cast<std::size_t>(p - start) * l.heads + h) * kHead;
                double q[kHead];
                for (int k = 0; k < kHead; ++k) { q[k] = bf16_to_f32(t.query[at + k]); }
                for (int k = 0; k < 32; ++k) {
                    const double angle = static_cast<double>(l.rope.inv_freq[k]) * (p + mistake.rope_shift), e = q[kPlain + 2 * k], d = q[kPlain + 2 * k + 1];
                    q[kPlain + 2 * k]     = e * std::cos(angle) - d * std::sin(angle);
                    q[kPlain + 2 * k + 1] = e * std::sin(angle) + d * std::cos(angle);
                }
                Cell cell = oracle(l.wk, l.wv, h, q, mistake.no_sink ? -1e30 : l.sink[h] * mistake.sink_scale, att);
                for (int e = 0; e < kHead; ++e) {
                    double want = cell.out[e], tol = cell.tol[e];
                    if (gated) {
                        const double s = 1.0 / (1.0 + std::exp(-static_cast<double>(bf16_to_f32(t.gate[at + e]))));
                        want *= s;
                        tol = tol * s + 6 * kU * std::abs(want);
                    }
                    const double r = std::abs(bf16_to_f32(out[o + e]) - want) / (tol + half_ulp(std::abs(want) + tol));
                    raise(worst[i], r);
                }
            }
        }
    });
    double w = 0.0;
    for (const double r : worst) { raise(w, r); }
    return w;
}

void expect_accurate(const std::string& name, double ratio) {
    std::printf("  %-58s worst error / tolerance %.3f\n", name.c_str(), ratio);
    raise(worst_seen, ratio);
    check(ratio <= 1.0, name + ": error above the criterion");
}

void test_rows(std::mt19937_64& rng) {
    for (const bool sparse : {false, true}) {
        const Layer l  = Layer::random(sparse, false, 132000, rng);
        const Text t   = [&] { Text x; x.n = 132000; std::normal_distribution<float> g(0, 2); x.kv.resize(std::size_t{132000} * kRow); for (auto& v : x.kv) { v = f32_to_bf16(g(rng)); } return x; }();
        const auto want = rows_oracle(l, t);
        std::vector<std::int32_t> pos = range(0, t.n);
        const auto d_pos = upload(pos), d_kv = upload(t.kv);
        ops::LatentBatch b;
        b.positions = Tensor(d_pos->p, DType::I32, {t.n});
        b.width     = t.n;
        DeviceBuffer rows(t.kv.size() * 2);
        Tensor t_rows(rows.p, DType::BF16, {kRow, t.n});
        ops::latent_rows(Tensor(d_kv->p, DType::BF16, {kRow, t.n}), Tensor(l.d_norm->p, DType::BF16, {kValue}), 1e-5F, l.rope, b, &t_rows, nullptr, nullptr);
        infernix::test::cuda_synchronize();
        const auto got = download(rows.p, t.kv.size());
        double w = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double r = std::abs(bf16_to_f32(got[i]) - want.value[i]) / (want.tol[i] + half_ulp(want.value[i]));
            raise(w, r);
        }
        expect_accurate(std::string("rows, base ") + (sparse ? "1e7" : "1e4") + ", positions 0..131999", w);
    }
}

std::vector<int> schedule(std::vector<int> head, int fill, int n) {
    std::vector<int> s;
    int done = 0;
    for (std::size_t i = 0; done < n; ++i) {
        const int w = std::min(i < head.size() ? head[i] : fill, n - done);
        s.push_back(w);
        done += w;
    }
    return s;
}

void test_schedules(bool sparse, bool fp8, int n, std::mt19937_64& rng) {
    Layer l      = Layer::random(sparse, fp8, n + 16, rng);
    const Text t = random_text(n, l.heads, sparse, rng);
    const auto rows = stored_rows(l, t);
    const std::string name = std::string(sparse ? "sparse" : "sliding") + (fp8 ? " FP8" : " BF16");
    const auto full = forward(l, t, 0, range(0, n), true, true);
    std::vector<int> all;
    for (int p = 0; p < n; p += p < 40 || (p > 500 && p < 530) || (p > 630 && p < 660) || (p > 2035 && p < 2065) ? 1 : 37) { all.push_back(p); }
    all.push_back(n - 1);
    expect_accurate(name + ", one call of " + std::to_string(n), worst_ratio(l, t, rows, full, 0, all, true, 5));
    {
        // The oracle's latent shortcut against full K / V expansion, and the ungated output.
        const auto plain = forward(l, t, 0, range(0, 9), false, true);
        expect_accurate(name + ", no gate", worst_ratio(l, t, rows, plain, 0, range(0, 9), false, 1));
        double q[kHead], far = 0.0;
        for (int k = 0; k < kHead; ++k) { q[k] = std::sin(k + 1.0); }
        std::vector<const double*> att;
        for (int j = 0; j < 70; ++j) { att.push_back(&rows[static_cast<std::size_t>(j) * kRow]); }
        const Cell a = oracle(l.wk, l.wv, 3, q, 0.5, att);
        const auto b = expanded_head(l.wk, l.wv, 3, q, 0.5, att);
        for (int e = 0; e < kHead; ++e) { far = std::max(far, std::abs(a.out[e] - b[e]) / a.tol[e]); }
        check(far < 1e-4, name + ": the oracle disagrees with full expansion");
    }
    {
        const auto reject = [&](const char* what, Mistake m, std::vector<int> at = {1021, 1202}) {
            const double r = worst_ratio(l, t, rows, full, 0, at, true, 3, m);
            std::printf("  %-58s rejected at %.0f times the tolerance\n", (name + ", oracle with " + what).c_str(), r);
            check(r > 1.0, name + ": the criterion accepts " + what);
        };
        reject("the sink divided by 16", {1.0 / 16.0});
        reject("no sink", {1.0, 0.0, true});
        reject("the query turned one position further", {1.0, 1.0});
        if (sparse) { reject("the own group's later tokens", {1.0, 0.0, false, 512, true}, {4, 5, 6}); }
    }
    struct Case { std::string name; std::vector<int> widths; };
    std::vector<Case> cases{{"width 1", schedule({}, 1, n)}, {"width 3", schedule({}, 3, n)}, {"width 4", schedule({}, 4, n)}, {"width 8", schedule({}, 8, n)},
                            {"width 64", schedule({}, 64, n)}, {"width 129", schedule({}, 129, n)},
                            {"width 512", schedule({}, 512, n)}, {"width 641", schedule({}, 641, n)},
                            {"mixed", schedule({1, 2, 3, 5, 7, 8, 9, 63, 64, 65, 100, 129, 130, 1, 4, 6, 200, 511, 513, 700, 1, 2}, 6, n)}};
    if (n > 2048) { cases.push_back({"2045 then width 1", schedule({2045}, 1, n)}); }
    const std::size_t per = static_cast<std::size_t>(l.heads) * kHead;
    std::vector<std::uint16_t> narrow; // the bits of the one-token run, the first case
    for (const Case& c : cases) {
        l.reset();
        std::vector<std::uint16_t> out;
        std::vector<bool> is_wide;
        int done = 0;
        for (const int w : c.widths) {
            const auto o = forward(l, t, done, range(done, w), true, w > 8);
            out.insert(out.end(), o.begin(), o.end());
            is_wide.insert(is_wide.end(), w, w > 8);
            done += w;
        }
        if (narrow.empty()) { narrow = out; }
        std::size_t differ = 0;
        for (int p = 0; p < n; ++p) { differ += std::memcmp(&out[p * per], &(is_wide[p] ? full : narrow)[p * per], 2 * per) != 0; }
        expect_accurate(name + ", " + c.name, worst_ratio(l, t, rows, out, 0, all, true, 11));
        check(differ == 0, name + ", " + c.name + ": " + std::to_string(differ) + " columns depend on the call's width");
    }
}

// Windows of 511 and 513 against the oracle, with inputs where the edge token matters: tokens p - 511 (the last
// one inside) and p - 512 (the first outside) carry a rotary key aligned with one head's query, about +16 logits.
void test_window_edge(std::mt19937_64& rng) {
    constexpr int n = 1100, p = 1021, h = p % 64;
    Layer l = Layer::random(false, false, n + 16, rng); // BF16: logits of a few units, below the boost
    Text t  = random_text(n, l.heads, false, rng);
    for (const int k : {p - 511, p - 512}) {
        for (int i = 0; i < 32; ++i) {
            const std::size_t q = (static_cast<std::size_t>(p) * l.heads + h) * kHead + kPlain + 2 * i;
            const double a = static_cast<double>(l.rope.inv_freq[i]) * (p - k), e = bf16_to_f32(t.query[q]), o = bf16_to_f32(t.query[q + 1]);
            t.kv[static_cast<std::size_t>(k) * kRow + kValue + 2 * i]     = f32_to_bf16(static_cast<float>(4 * (e * std::cos(a) - o * std::sin(a))));
            t.kv[static_cast<std::size_t>(k) * kRow + kValue + 2 * i + 1] = f32_to_bf16(static_cast<float>(4 * (e * std::sin(a) + o * std::cos(a))));
        }
    }
    const auto rows = stored_rows(l, t);
    const auto wide = forward(l, t, 0, range(0, n), true, true);
    l.reset();
    (void)forward(l, t, 0, range(0, p), true, true);
    const auto narrow = forward(l, t, p, {p}, true, false);
    const int step = l.heads; // head p % 64 only
    expect_accurate("window edge, wide", worst_ratio(l, t, rows, wide, 0, {p}, true, step));
    expect_accurate("window edge, narrow", worst_ratio(l, t, rows, narrow, p, {p}, true, step));
    for (const int w : {511, 513}) {
        const double r = std::min(worst_ratio(l, t, rows, wide, 0, {p}, true, step, {1.0, 0.0, false, w}),
                                  worst_ratio(l, t, rows, narrow, p, {p}, true, step, {1.0, 0.0, false, w}));
        std::printf("  window edge, oracle with window %d %26s rejected at %.0f times the tolerance\n", w, "", r);
        check(r > 1.0, "the criterion accepts window " + std::to_string(w));
    }
}

// A head whose sink is -inf has no sink. Past 512 tokens a wide pass also meets tiles that lie wholly outside a column's
// window, before any token of it.
void test_no_sink(std::mt19937_64& rng) {
    constexpr int n = 700;
    std::vector<int> columns;
    for (int p = 0; p < n; p += 9) { columns.push_back(p); }
    for (const bool sparse : {false, true}) {
        Layer l   = Layer::random(sparse, true, n + 16, rng);
        l.sink[5] = -INFINITY;
        l.d_sink  = upload(l.sink);
        const Text t = random_text(n, l.heads, sparse, rng);
        const auto rows = stored_rows(l, t);
        const auto wide = forward(l, t, 0, range(0, n), true, true);
        const auto narrow = forward(l, t, n - 1, {n - 1}, true, false);
        expect_accurate("sink of -inf, wide", worst_ratio(l, t, rows, wide, 0, columns, true, 1));
        expect_accurate("sink of -inf, narrow", worst_ratio(l, t, rows, narrow, n - 1, {n - 1}, true, 1));
    }
}

// Exactly which tokens a query reaches: changing one token's row changes the query's bits if and only if the
// token is attended. (One token of 512 can weigh less than a BF16 step, so an oracle cannot settle this.)
void test_reach(bool sparse, std::mt19937_64& rng) {
    const int n = sparse ? 2200 : 1400;
    Layer l     = Layer::random(sparse, true, n + 16, rng);
    Text t      = random_text(n, l.heads, sparse, rng);
    const std::size_t per = static_cast<std::size_t>(l.heads) * kHead;
    int cases = 0;
    for (const int p : sparse ? std::vector<int>{2, 1021, 2047, 2048, 2101} : std::vector<int>{3, 511, 512, 700, 1300}) {
        std::vector<std::pair<int, bool>> tokens{{p, true}, {p + 1, false}, {0, sparse ? t.groups[p][0] == 0 : p <= 511}};
        if (sparse) {
            const auto& g = t.groups[p];
            for (int k = p / 4 * 4; k < p / 4 * 4 + 4; ++k) { tokens.push_back({k, k <= p}); }
            for (int id = 0, shown = 0; id < p / 4 && shown < 2; ++id) {
                if (!std::binary_search(g.begin(), g.end(), id)) { tokens.push_back({4 * id + 3, false}), ++shown; }
            }
            tokens.push_back({4 * g[g.size() / 2] + 3, 4 * g[g.size() / 2] + 3 <= p});
        } else {
            for (const int k : {p - 513, p - 512, p - 511, p - 510}) { if (k >= 0) { tokens.push_back({k, k >= p - 511}); } }
        }
        for (const bool wide : {true, false}) {
            const int from = wide ? 0 : p, width = wide ? n : std::min(3, n - p); // the narrow call also holds p + 1, p + 2
            const auto run = [&] {
                l.reset();
                if (!wide) { (void)forward(l, t, 0, range(0, p), true, true); }
                const auto o = forward(l, t, from, range(from, width), true, wide);
                return std::vector<std::uint16_t>(o.begin() + static_cast<std::ptrdiff_t>((p - from) * per), o.begin() + static_cast<std::ptrdiff_t>((p - from + 1) * per));
            };
            const auto before = run();
            for (const auto& [token, reached] : tokens) {
                const auto at = t.kv.begin() + static_cast<std::ptrdiff_t>(token) * kRow;
                const std::vector<std::uint16_t> kept(at, at + kRow);
                for (int k = 0; k < kRow; ++k) { at[k] ^= 0x8000; }
                check((run() != before) == reached, std::string(sparse ? "sparse" : "sliding") + (wide ? " wide" : " narrow") + " query " +
                                                        std::to_string(p) + (reached ? " misses token " : " reaches token ") + std::to_string(token));
                std::copy(kept.begin(), kept.end(), at);
                ++cases;
            }
        }
    }
    std::printf("  %s reach: %d changed tokens\n", sparse ? "sparse" : "sliding", cases);
}

void test_rollback(bool sparse, std::mt19937_64& rng) {
    const int n     = sparse ? 2120 : 1330;
    Layer l         = Layer::random(sparse, true, n + 16, rng);
    const Text t    = random_text(n, l.heads, sparse, rng);
    std::vector<int> points{1, 5, 8, 504, 511, 512, 513, 632, 639, 640, 641, 1023, 1279, 1281};
    if (sparse) { points = {1, 6, 1027, 2039, 2041, 2044, 2046, 2047, 2048, 2049, 2051}; }
    const std::size_t per = static_cast<std::size_t>(l.heads) * kHead;
    int cases = 0, bad = 0;
    std::vector<std::uint16_t> truth;
    {
        l.reset();
        for (int p = 0; p < n;) {
            const int w  = p == 0 ? 512 : std::min(8, n - p);
            const auto o = forward(l, t, p, range(p, w), true, w > 8);
            truth.insert(truth.end(), o.begin(), o.end());
            p += w;
        }
        l.reset();
    }
    // Narrow reference bits for the first 512 columns too.
    { Layer m = l; m.reset(); std::vector<std::uint16_t> head; for (int p = 0; p < 512; p += 8) { const auto o = forward(m, t, p, range(p, 8), true, false); head.insert(head.end(), o.begin(), o.end()); } std::copy(head.begin(), head.end(), truth.begin()); }
    for (const int p : points) {
        for (const int drafted : {1, 2, 5, 8}) {
            for (int kept = 0; kept < drafted; kept += drafted > 4 ? 3 : 1) {
                l.reset();
                (void)forward(l, t, 0, range(0, p), true, p > 8);
                std::vector<int> draft = range(p, drafted);
                for (int i = kept; i < drafted; ++i) { draft[i] = static_cast<int>(rng() % n); }
                (void)forward(l, t, p, draft, true, false);
                int at = p + kept; // truncate: only the length moves
                for (const int w : {1, 1, 3, 8}) {
                    const auto o = forward(l, t, at, range(at, w), true, false);
                    bad += std::memcmp(o.data(), &truth[at * per], 2 * per * w) != 0;
                    at += w;
                }
                ++cases;
            }
        }
    }
    if (!sparse) { // the ring's documented limit, and that it is the limit
        const int most = ops::latent_ring_max_rollback(l.ring);
        for (const int back : {most, most + 1}) {
            l.reset();
            (void)forward(l, t, 0, range(0, 700), true, true);
            std::vector<int> junk(back);
            for (int& j : junk) { j = static_cast<int>(rng() % n); }
            for (int at = 0; at < back; at += 8) {
                (void)forward(l, t, 700 + at, {junk.begin() + at, junk.begin() + std::min(back, at + 8)}, true, false);
            }
            const auto o    = forward(l, t, 700, range(700, 1), true, false);
            const bool same = std::memcmp(o.data(), &truth[700 * per], 2 * per) == 0;
            check(same == (back == most), "ring rollback limit " + std::to_string(back));
        }
    }
    std::printf("  %s rollback: %d cases, %d calls with different bits\n", sparse ? "sparse" : "sliding", cases, bad);
    check(bad == 0, "rollback changed later results");
}

void test_long(bool sparse, int n, std::mt19937_64& rng) {
    Layer l      = Layer::random(sparse, true, n + 16, rng);
    const Text t = random_text(n, l.heads, sparse, rng);
    const auto rows = stored_rows(l, t);
    std::vector<int> prompt, tail;
    double w = 0.0;
    for (int p = 0; p < n - 24;) {
        const int width = std::min(4096, n - 24 - p);
        const auto o    = forward(l, t, p, range(p, width), true, true);
        std::vector<int> some{p, p + 1, p + std::min(511, width - 1), p + std::min(512, width - 1), p + width - 1};
        for (int k = 0; k < 6; ++k) { some.push_back(p + static_cast<int>(rng() % width)); }
        const double r = worst_ratio(l, t, rows, o, p, some, true, 7);
        raise(w, r);
        p += width;
    }
    expect_accurate(std::string(sparse ? "sparse" : "sliding") + ", 4096-token chunks to " + std::to_string(n), w);
    w = 0.0;
    int p = n - 24;
    for (const int width : {1, 1, 2, 4, 8, 8}) {
        const double r = worst_ratio(l, t, rows, forward(l, t, p, range(p, width), true, false), p, range(p, width), true, 7);
        raise(w, r);
        p += width;
    }
    expect_accurate(std::string(sparse ? "sparse" : "sliding") + ", narrow calls at " + std::to_string(n), w);
}

// The end of a context of n tokens whose earlier rows were stored without running their attention.
void test_far(bool sparse, int n, std::mt19937_64& rng) {
    constexpr int kTail = 424, kWide = 400;
    Layer l         = Layer::random(sparse, true, n + 16, rng);
    const int first = n - kTail;
    const Text t    = random_text(n, l.heads, sparse, rng, first);
    const auto rows = stored_rows(l, t);
    const auto cache = l.cache();
    for (int p = 0; p < first; p += 4096) {
        const int w  = std::min(4096, first - p);
        const Pass a = make_pass(l, t, p, range(p, w));
        ops::latent_rows(Tensor(a.kv->p, DType::BF16, {kRow, w}), Tensor(l.d_norm->p, DType::BF16, {kValue}), 1e-5F, l.rope, a.batch, nullptr, &cache, nullptr);
        infernix::test::cuda_synchronize();
    }
    const std::string name = std::string(sparse ? "sparse" : "sliding") + " at " + std::to_string(n);
    expect_accurate(name + ", 400 tokens", worst_ratio(l, t, rows, forward(l, t, first, range(first, kWide), true, true), first, range(first, kWide), true, 13));
    double w = 0.0;
    int p    = first + kWide;
    for (const int width : {1, 1, 2, 4, 8, 8}) {
        const double r = worst_ratio(l, t, rows, forward(l, t, p, range(p, width), true, false), p, range(p, width), true, 7);
        raise(w, r);
        p += width;
    }
    expect_accurate(name + ", narrow calls", w);
}

// A drafted block (DFly2.1): up to 8 rows after `start` committed tokens attend the last kept row's groups and
// the block's own, up to themselves. Their rows must be read from the call, the earlier ones from the cache, also
// within one group; the cache must stay untouched. Slots past the end hold NaN, so a wrong source shows.
void test_unsaved_rows(std::mt19937_64& rng) {
    constexpr int n = 2200;
    Layer l = Layer::random(true, true, n + 16, rng);
    const Text base = random_text(n, l.heads, true, rng);
    const auto rows = stored_rows(l, base);
    const std::size_t per = static_cast<std::size_t>(l.heads) * kHead;
    int cases = 0, bad = 0, touched = 0, longest = 0;
    double worst = 0.0;
    // Every value of start % 4, with blocks inside a group, across groups and across a 64-token page.
    for (const int start : {1, 2, 3, 4, 57, 58, 59, 60, 61, 62, 63, 64, 1021, 1022, 1023, 1024, 2041, 2042, 2043, 2044, 2045, 2046, 2047, 2048, 2101, 2102, 2103, 2104}) {
        Text t = base; // the block's lists: those of row start - 1, then the groups of the block up to each row
        for (int i = 0; i < 8; ++i) {
            auto& g = t.groups[start + i];
            g       = base.groups[start - 1];
            for (int id = g.back() + 1; id <= (start + i) / 4; ++id) { g.push_back(id); }
            longest = std::max(longest, static_cast<int>(g.size()));
        }
        l.reset();
        (void)forward(l, base, 0, range(0, start), true, start > 8);
        const std::size_t cache_values = static_cast<std::size_t>(l.capacity) * kRow;
        const auto before = download(l.d_cache->p, cache_values);
        for (int width = 1; width <= 8; ++width) {
            CUDA_CHECK(cudaMemcpy(l.d_cache->p, before.data(), 2 * cache_values, cudaMemcpyHostToDevice));
            const auto drafted = forward(l, t, start, range(start, width), true, false, 516, true);
            touched += std::memcmp(download(l.d_cache->p, cache_values).data(), before.data(), 2 * cache_values) != 0;
            const auto stored = forward(l, t, start, range(start, width), true, false, 516);
            bad += std::memcmp(drafted.data(), stored.data(), 2 * per * width) != 0;
            if (t.groups[start + width - 1].size() <= 512) { // the target's own list width gives the same bits
                bad += std::memcmp(drafted.data(), forward(l, t, start, range(start, width), true, false).data(), 2 * per * width) != 0;
            }
            if (width == 8 || width == 3) {
                const double r = worst_ratio(l, t, rows, drafted, start, range(start, width), true, 7);
                raise(worst, r);
            }
            ++cases;
        }
    }
    check(longest == 514, "the longest drafted list has 514 groups, not " + std::to_string(longest));
    check(bad == 0, std::to_string(bad) + " drafted blocks differ from the same rows stored first");
    check(touched == 0, "a drafted block wrote the cache");
    std::printf("  drafted blocks: %d, lists up to %d groups, %d with different bits\n", cases, longest, bad);
    expect_accurate("drafted blocks", worst);
    const auto refused = [&](const char* what, int width, int entries, bool unsaved) {
        bool threw = false;
        try { (void)forward(l, base, 64, range(64, width), true, false, entries, unsaved); } catch (const std::exception&) { threw = true; }
        check(threw, std::string("accepted ") + what);
    };
    refused("9 columns whose rows are not stored", 9, 512, true);
    refused("lists of 516 entries for 9 columns", 9, 516, false);
    refused("lists of 577 entries", 8, 577, false);
}

// ---- goldens

struct File {
    struct Item { std::string type; std::vector<std::int64_t> shape; std::vector<char> bytes; };
    std::map<std::string, Item> items;
    static File load(const std::string& path, const std::vector<std::string>& names = {}) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { throw std::runtime_error("cannot open " + path); }
        std::uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::string head(n, '\0');
        f.read(head.data(), static_cast<std::streamsize>(n));
        File out;
        const auto index = nlohmann::json::parse(head); // items() refers to it
        for (const auto& [k, v] : index.items()) {
            if (k == "__metadata__" || (!names.empty() && std::find(names.begin(), names.end(), k) == names.end())) { continue; }
            Item i{v["dtype"], v["shape"].get<std::vector<std::int64_t>>(), {}};
            const std::int64_t a = v["data_offsets"][0], b = v["data_offsets"][1];
            i.bytes.resize(static_cast<std::size_t>(b - a));
            f.seekg(static_cast<std::streamoff>(8 + n) + a);
            f.read(i.bytes.data(), b - a);
            if (!f) { throw std::runtime_error("short file " + path); }
            out.items.emplace(k, std::move(i));
        }
        return out;
    }
    template <class T> std::vector<T> get(const std::string& k) const {
        const Item& i = items.at(k);
        std::vector<T> v(i.bytes.size() / sizeof(T));
        std::memcpy(v.data(), i.bytes.data(), i.bytes.size());
        return v;
    }
    std::vector<std::uint16_t> bf16(const std::string& k) const { // FP32 items hold BF16-representable values
        std::vector<std::uint16_t> v;
        for (const float x : get<float>(k)) {
            v.push_back(f32_to_bf16(x));
            check(bf16_to_f32(v.back()) == x, k + " is not BF16");
        }
        return v;
    }
};

// Each golden query attends an explicit position list, so rows are laid out per query: the query sits at
// the last position of a private sequence, which exercises batch > 1, the window and the group paths alike.
void test_golden(int layer, const std::string& fixtures, const std::string& layers) {
    const File f = File::load(fixtures + "/attention_l" + std::to_string(layer) + ".safetensors");
    const std::string pre = "model.layers." + std::to_string(layer) + ".self_attn.";
    const File w = File::load(layers, {pre + "kv_b_proj.weight"});
    const bool sparse = layer != 3;
    const int heads   = sparse ? 32 : 64;
    const auto kvb = w.get<std::uint16_t>(pre + "kv_b_proj.weight");
    std::vector<std::uint16_t> kb, vb;
    for (int h = 0; h < heads; ++h) {
        const auto at = kvb.begin() + static_cast<std::ptrdiff_t>(h) * 448 * kValue;
        kb.insert(kb.end(), at, at + kPlain * kValue);
        vb.insert(vb.end(), at + kPlain * kValue, at + 448 * kValue);
    }
    const Matrix wk = Matrix::bf16(heads * kPlain, kb), wv = Matrix::bf16(heads * kHead, vb);
    const auto latent = f.bf16("latent"), query = f.bf16("query");
    const auto qpos = f.get<std::int32_t>("query_position"), attend = f.get<std::int32_t>("attend_position");
    const auto sink = f.get<float>("sink");
    const auto want = f.get<double>("head_out"), tol = f.get<double>("tol_head_out");
    const int tokens = static_cast<int>(latent.size() / kRow), pages = (tokens + 63) / 64;
    const int q = static_cast<int>(qpos.size()), list = static_cast<int>(attend.size() / q);
    std::vector<std::uint16_t> padded_latent = latent;
    padded_latent.resize(static_cast<std::size_t>(pages) * 64 * kRow, 0x7FC0);
    std::vector<std::int32_t> groups(static_cast<std::size_t>(q) * 512, -1), counts(q);
    for (int i = 0; i < q; ++i) {
        const std::int32_t* a = &attend[static_cast<std::size_t>(i) * list];
        int n = 0;
        while (n < list && a[n] >= 0) { ++n; }
        if (sparse) {
            for (int j = 0; j < n; j += 4) { groups[i * 512 + counts[i]++] = a[j] / 4; }
            check(4 * (counts[i] - 1) + (qpos[i] & 3) + 1 == n, "golden group list");
        } else {
            check(n == std::min(qpos[i] + 1, 512) && a[0] == qpos[i] + 1 - n, "golden window");
        }
    }
    const auto d_lat = upload(padded_latent), d_q = upload(query), d_sink = upload(sink), d_pos = upload(qpos);
    const auto d_groups = upload(groups), d_counts = upload(counts), d_table = upload(range(0, pages));
    const auto d_rows = upload(std::vector<std::int32_t>(q, 0));
    DeviceBuffer out(want.size() * 2), ws(ops::latent_attention_workspace_bytes(heads, q));
    const std::size_t per = static_cast<std::size_t>(heads) * kHead;
    for (const int at_once : {1, 8, q}) {
        for (int c = 0; c < q; c += at_once) {
            const int n = std::min(at_once, q - c);
            const auto ints = [&](const DeviceBuffer& d, std::int64_t offset) { return static_cast<std::int32_t*>(d.p) + offset; };
            ops::LatentAttentionInputs in;
            in.query   = Tensor(static_cast<std::uint16_t*>(d_q->p) + c * per, DType::BF16, {kHead, heads, n});
            in.key_b   = wk.view;
            in.value_b = wv.view;
            in.sink    = Tensor(d_sink->p, DType::FP32, {heads});
            in.cache   = {Tensor(d_lat->p, DType::BF16, {kRow, 64, 1, pages}), 0};
            ops::LatentGroups g{Tensor(ints(*d_groups, 512 * c), DType::I32, {512, n}), Tensor(ints(*d_counts, c), DType::I32, {n})};
            if (sparse) { in.groups = &g; }
            ops::LatentBatch b;
            b.positions    = Tensor(ints(*d_pos, c), DType::I32, {n});
            b.table_rows   = Tensor(d_rows->p, DType::I32, {n});
            b.block_tables = Tensor(d_table->p, DType::I32, {pages, 1});
            b.batch        = n;
            b.width        = 1;
            Tensor t_out(static_cast<std::uint16_t*>(out.p) + c * per, DType::BF16, {kHead, heads, n});
            ops::latent_attention(in, b, ws.p, ws.bytes, t_out, nullptr);
        }
        infernix::test::cuda_synchronize();
        const auto got = download(out.p, want.size());
        absorb(got);
        double worst = 0.0;
        for (std::size_t i = 0; i < want.size(); ++i) {
            const double r = std::abs(bf16_to_f32(got[i]) - want[i]) / (tol[i] + half_ulp(std::abs(want[i]) + tol[i]));
            raise(worst, r);
        }
        expect_accurate("golden, layer " + std::to_string(layer) + ", " + std::to_string(at_once) + " queries a call", worst);
    }
}

} // namespace

INFERNIX_OP_TEST(latent_attention) {
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        std::mt19937_64 rng(20261226);
        test_rows(rng);
        for (const bool fp8 : {false, true}) {
            test_schedules(false, fp8, 1400, rng);
            test_schedules(true, fp8, 2200, rng);
        }
        for (const bool sparse : {false, true}) { test_reach(sparse, rng); }
        test_window_edge(rng);
        test_no_sink(rng);
        test_rollback(false, rng);
        test_rollback(true, rng);
        test_long(false, 33000, rng);
        test_long(true, 33000, rng);
        for (const bool sparse : {false, true}) { test_far(sparse, 131072, rng); }
        std::printf("  digest of every output so far: %016llx\n", static_cast<unsigned long long>(digest));
        test_unsaved_rows(rng);
        std::printf("latent_attention: %s, worst error / tolerance %.3f\n", failures == 0 ? "PASS" : "FAIL", worst_seen);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "latent_attention: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}

INFERNIX_OP_TEST(latent_attention_golden) {
    if (infernix::test::hy4_flash::fixtures().empty()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
    if (infernix::test::cuda_unavailable()) { return infernix::test::hy4_flash::skip_without_device(); }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        for (const int l : {0, 3, 5}) { test_golden(l, infernix::test::hy4_flash::fixtures(), infernix::test::hy4_flash::weights("layers.safetensors")); }
        std::printf("latent_attention_golden: %s, worst error / tolerance %.3f\n", failures == 0 ? "PASS" : "FAIL", worst_seen);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "latent_attention_golden: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
