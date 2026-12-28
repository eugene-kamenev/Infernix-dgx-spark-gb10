// DFly2.1's drafter on made-up inputs: the rule that keeps a draft, against undrafted sampling; the length policy and its costs.

#include "core/device.h"
#include "infernix/ops/sampling.h"
#include "models/hy4_flash/dfly/costs.h"
#include "models/hy4_flash/dfly/drafter.h"
#include "models/hy4_flash/dfly/length.h"
#include "hy4_flash_fixtures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::hy4_flash;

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

// ---- drafted rounds on a made-up target: a Markov chain over a few ids spread over the vocabulary

constexpr int kVocab = 120832, kStates = 5;
constexpr std::int32_t kIds[kStates]{3, 511, 60000, 120700, 120831}; // the last id of the padded vocabulary included

struct Chain {
    std::vector<std::vector<double>> logits; // [state][next state]
    Held columns{DType::FP32, {kVocab, kStates}};
    explicit Chain(std::vector<std::vector<double>> l) : logits(std::move(l)) {
        std::vector<float> all(static_cast<std::size_t>(kVocab) * kStates, -200.0F);
        for (int a = 0; a < kStates; ++a) {
            for (int b = 0; b < kStates; ++b) { all[static_cast<std::size_t>(a) * kVocab + kIds[b]] = static_cast<float>(logits[a][b]); }
        }
        columns.set(all);
    }
    [[nodiscard]] double p(int a, int b, double temperature) const {
        double sum = 0;
        for (const double l : logits[a]) { sum += std::exp(l / temperature); }
        return std::exp(logits[a][b] / temperature) / sum;
    }
    void column(int state, const Tensor& to, cudaStream_t s) const {
        CUDA_CHECK(cudaMemcpyAsync(to.data, columns.t.slice(1, state, 1).data, static_cast<std::size_t>(kVocab) * 4, cudaMemcpyDeviceToDevice, s));
    }
};
int state_of(std::int32_t id) {
    const auto* at = std::find(kIds, kIds + kStates, id);
    return at == kIds + kStates ? -1 : static_cast<int>(at - kIds);
}
Chain random_chain(std::uint64_t seed, double sigma) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0, sigma);
    std::vector<std::vector<double>> l(kStates, std::vector<double>(kStates));
    for (auto& row : l) {
        for (auto& x : row) { x = static_cast<float>(g(rng)); }
    }
    return Chain(std::move(l));
}

const dfly::RoundCosts kCosts = dfly::measured_costs(QType::FP8_E4M3FN_ROW_BF16, QType::BF16);

enum class Length { Fixed, Stopping, Policy, LookAhead };

struct Bench {
    cudaStream_t s;
    Held logits{DType::FP32, {kVocab, 8}}, drawn{DType::I32, {8}};
    PinnedHostBuffer configs{8 * sizeof(ops::SamplingConfig)}, positions{8 * 4};
    WorkspaceArena scratch{ops::sampling_workspace_capacity_bytes(kVocab, 1, 8) + 65536};
    const Chain& target;
    const Chain& draft;
    dfly::LengthPolicy policy{kCosts};
    ops::SamplingConfig config; // of both sides' draws

    Bench(cudaStream_t stream, const Chain& t, const Chain& d) : s(stream), target(t), draft(d) {}

    // Draws after columns 0 .. columns - 1 of `from`, the first of which stands at position p.
    std::vector<std::int32_t> draws(const Tensor& from, int p) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        const std::int32_t columns = from.ne[1];
        for (std::int32_t c = 0; c < columns; ++c) {
            static_cast<ops::SamplingConfig*>(configs.data())[c] = config;
            static_cast<std::int32_t*>(positions.data())[c]      = p + c;
        }
        Tensor out = drawn.t.slice(0, 0, columns);
        scratch.reset();
        ops::sample(from, out, kVocab, static_cast<const ops::SamplingConfig*>(configs.device_data()), {positions.device_data(), DType::I32, {columns}},
                    ops::kSamplePurposeDecode, scratch, s, config.full_vocabulary);
        const auto ids = values(out);
        return {ids.begin(), ids.end()};
    }
    std::int32_t plain(int state, int p) { return draws(target.columns.t.slice(1, state, 1), p)[0]; }

    // One round after `last`, which stands at position p, by EngineProgram's rule: the target draws after every row, and a
    // draft is kept while the target drew it.
    std::vector<std::int32_t> run(std::int32_t last, int p, int width, Length rule) {
        if (rule == Length::Policy && !policy.drafting()) { width = 0; }
        int state = state_of(last);
        std::vector<int> states{state};
        std::vector<std::int32_t> drafts;
        std::vector<float> confidence;
        for (int c = 0; c < width; ++c) {
            // A confidence that reads the token before the slot, as the real head does.
            confidence.push_back(state % 2 == 0 ? 0.9F : 0.2F);
            drafts.push_back(draws(draft.columns.t.slice(1, state, 1), p + c)[0]);
            state = state_of(drafts.back());
            if (state < 0) { throw std::runtime_error("a draft left the chain"); }
            states.push_back(state);
        }
        int keep = width;
        if (rule == Length::Stopping) {
            float kept = 1;
            for (keep = 0; keep < width && (kept *= confidence[static_cast<std::size_t>(keep)]) >= 0.5F;) { ++keep; }
        } else if (rule == Length::Policy) {
            keep = policy.length(confidence);
        } else if (rule == Length::LookAhead) { // ends the block before a draft that made the NEXT slot look bad
            for (int c = 0; c + 1 < width; ++c) {
                if (confidence[static_cast<std::size_t>(c) + 1] < 0.5F) { keep = c; break; }
            }
        }
        for (int c = 0; c <= keep; ++c) { target.column(states[static_cast<std::size_t>(c)], logits.t.slice(1, c, 1), s); }
        auto out        = draws(logits.t.slice(1, 0, keep + 1), p);
        const auto kept = std::mismatch(out.begin(), out.begin() + keep, drafts.begin()).first - out.begin();
        out.resize(static_cast<std::size_t>(kept) + 1);
        if (rule == Length::Policy) { policy.finished(width == 0 ? -1 : keep, dfly::read_round(out, std::span(drafts).first(static_cast<std::size_t>(keep)))); }
        return out;
    }
};

// The first three tokens after a fixed state, over many seeds, against the chain's exact law. Returns the z score of
// the chi-square statistic (Wilson-Hilferty), which is standard normal when the law is right.
double three_token_z(Bench& b, int trials, int width, Length rule, double temperature) {
    std::vector<double> seen(kStates * kStates * kStates, 0.0);
    for (int t = 0; t < trials; ++t) {
        b.policy             = dfly::LengthPolicy(kCosts); // its history is part of the trial
        b.config.temperature = static_cast<float>(temperature);
        b.config.seed        = 1000003ULL * static_cast<unsigned long long>(t) + 17;
        std::vector<std::int32_t> text{kIds[0]};
        while (text.size() < 4) {
            for (const auto id : b.run(text.back(), 40 + static_cast<int>(text.size()) - 1, width, rule)) { text.push_back(id); }
        }
        int cell = 0;
        for (int i = 1; i <= 3; ++i) {
            const int state = state_of(text[static_cast<std::size_t>(i)]);
            if (state < 0) { throw std::runtime_error("a token left the chain"); }
            cell = cell * kStates + state;
        }
        ++seen[static_cast<std::size_t>(cell)];
    }
    double chi = 0, pool_e = 0, pool_n = 0;
    int cells = 0;
    for (int i = 0; i < static_cast<int>(seen.size()); ++i) {
        const int a = i / (kStates * kStates), c = i / kStates % kStates, e = i % kStates;
        const double want = trials * b.target.p(0, a, temperature) * b.target.p(a, c, temperature) * b.target.p(c, e, temperature);
        if (want < 8) {
            pool_e += want, pool_n += seen[static_cast<std::size_t>(i)];
        } else {
            chi += (seen[static_cast<std::size_t>(i)] - want) * (seen[static_cast<std::size_t>(i)] - want) / want, ++cells;
        }
    }
    if (pool_e > 0) { chi += (pool_n - pool_e) * (pool_n - pool_e) / pool_e, ++cells; }
    const double k = cells - 1;
    return (std::cbrt(chi / k) - (1 - 2 / (9 * k))) / std::sqrt(2 / (9 * k));
}

// What a server's round adds: every column has its own config, with its own mask and non-finite flag. A pass's eight columns
// must give what eight separate draws give, and the host's own argmax under each mask.
void test_columns(cudaStream_t s) {
    constexpr int cols = 8, words = (kVocab + 31) / 32;
    std::mt19937_64 rng(77);
    std::normal_distribution<float> g(0.0F, 2.0F);
    PinnedHostBuffer logit(static_cast<std::size_t>(kVocab) * cols * sizeof(float)), mask(static_cast<std::size_t>(words) * cols * 4), flags(cols * 4),
        config(cols * sizeof(ops::SamplingConfig)), position(cols * 4);
    Held logits{DType::FP32, {kVocab, cols}}, together{DType::I32, {cols}}, alone{DType::I32, {cols}};
    WorkspaceArena scratch{ops::sampling_workspace_capacity_bytes(kVocab, 1, cols) + 65536};
    auto* z = static_cast<float*>(logit.data());
    auto* m = static_cast<std::uint32_t*>(mask.data());
    auto* f = static_cast<std::int32_t*>(flags.data());
    auto* c = static_cast<ops::SamplingConfig*>(config.data());
    auto* at = static_cast<std::int32_t*>(position.data());
    const auto* device = static_cast<const ops::SamplingConfig*>(config.device_data());
    const Tensor where{position.device_data(), DType::I32, {cols}};
    int greedy_wrong = 0, apart = 0, first_mask = 0;
    enum { Greedy, Whole, Narrowed };
    for (int trial = 0; trial < 60; ++trial) {
        const int law = trial % 3;
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int i = 0; i < kVocab * cols; ++i) { z[i] = g(rng); }
        for (int i = 0; i < words * cols; ++i) { m[i] = static_cast<std::uint32_t>(rng()) & static_cast<std::uint32_t>(rng()); } // a quarter of the tokens
        for (int i = 0; i < cols; ++i) {
            m[i * words] |= 1U; // never empty
            f[i] = 0, at[i] = 500 + trial * cols + i;
            c[i] = {};
            c[i].temperature = law == Greedy ? 0.0F : 0.9F, c[i].seed = 11;
            c[i].full_vocabulary = law == Whole, c[i].gumbel_max = law == Narrowed, c[i].top_k = law == Whole ? 0 : 20;
            if (law == Narrowed) { c[i].top_p = 0.9F, c[i].min_p = 0.1F; }
            c[i].mask = {static_cast<const std::uint32_t*>(mask.device_data()) + i * words, words};
            c[i].nonfinite = static_cast<std::int32_t*>(flags.device_data()) + i;
        }
        CUDA_CHECK(cudaMemcpyAsync(logits.t.data, z, logit.size(), cudaMemcpyHostToDevice, s));
        scratch.reset();
        ops::sample(logits.t, together.t, kVocab, device, where, ops::kSamplePurposeDecode, scratch, s, law == Whole);
        for (int i = 0; i < cols; ++i) {
            Tensor one = alone.t.slice(0, i, 1);
            scratch.reset();
            ops::sample(logits.t.slice(1, i, 1), one, kVocab, device + i, where.slice(0, i, 1), ops::kSamplePurposeDecode, scratch, s, law == Whole);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto a = values(together.t), b = values(alone.t);
        for (int i = 0; i < cols; ++i) {
            const auto best = [&](int by) {
                int token = -1;
                for (int v = 0; v < kVocab; ++v) {
                    if ((m[by * words + v / 32] >> (v % 32) & 1U) != 0 && (token < 0 || z[i * kVocab + v] > z[i * kVocab + token])) { token = v; }
                }
                return token;
            };
            apart += a[static_cast<std::size_t>(i)] != b[static_cast<std::size_t>(i)];
            const auto id = static_cast<int>(a[static_cast<std::size_t>(i)]);
            check(id >= 0 && id < kVocab && (m[i * words + id / 32] >> (id % 32) & 1U) != 0, "a drawn token is not allowed by its column's mask");
            check(f[i] == 0, "a finite column was flagged");
            if (law == Greedy) { greedy_wrong += id != best(i), first_mask += best(0) != best(i); }
        }
    }
    check(apart == 0, "a column drawn with others differs from the same column alone");
    check(greedy_wrong == 0, "greedy columns do not take the best allowed token");
    check(first_mask > 40, "the test could not see column 0's mask used for every column");
    // A column that holds a NaN flags itself only.
    for (int bad = 0; bad < cols; ++bad) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int i = 0; i < cols; ++i) { f[i] = 0, c[i] = {}, c[i].nonfinite = static_cast<std::int32_t*>(flags.device_data()) + i; }
        for (int v = 0; v < kVocab; ++v) { z[bad * kVocab + v] = std::numeric_limits<float>::quiet_NaN(); }
        CUDA_CHECK(cudaMemcpyAsync(logits.t.data, z, logit.size(), cudaMemcpyHostToDevice, s));
        scratch.reset();
        ops::sample(logits.t, together.t, kVocab, device, where, ops::kSamplePurposeDecode, scratch, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int i = 0; i < cols; ++i) { check((f[i] != 0) == (i == bad), "the non-finite flag is not the column's own"); }
        for (int v = 0; v < kVocab; ++v) { z[bad * kVocab + v] = 0.0F; }
    }
    std::printf("columns: 60 passes of 8 with their own masks, greedy, whole and narrowed: as drawn alone; column 0's mask would be wrong in %d of 140 greedy columns\n", first_mask);
}

template <class F> bool refused(F&& f) {
    try { (void)f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

// Costs exist for the measured formats only; every other one is refused, on either side.
void test_costs() {
    constexpr QType fp8 = QType::FP8_E4M3FN_ROW_BF16;
    int known_targets = 0, known_drafters = 0;
    for (int i = 0; i < 256; ++i) {
        const auto format = static_cast<QType>(i);
        const bool target = !refused([&] { return dfly::measured_costs(format, fp8); }), drafter = !refused([&] { return dfly::measured_costs(fp8, format); });
        known_targets += target, known_drafters += drafter;
        check(target == (format == fp8), "target format " + std::to_string(i) + (target ? " was guessed" : " was refused"));
        check(drafter == (format == fp8 || format == QType::BF16), "drafter format " + std::to_string(i) + (drafter ? " was guessed" : " was refused"));
    }
    const auto small = dfly::measured_costs(fp8, fp8);
    check(kCosts.draft == 12.2 && small.draft == 9.3 && kCosts.pass == small.pass, "the block's cost follows the drafter's format, the pass's the target's");
    for (std::size_t i = 1; i < 8; ++i) { check(small.pass[i] > small.pass[i - 1], "pass costs must rise with the rows"); }
    std::printf("costs: %d target and %d drafter formats of 256 values accepted\n", known_targets, known_drafters);
}

// A round without failed rows.
dfly::RoundReading reading(std::int32_t verified, std::int32_t matched) { return {matched + 1, matched, std::min(matched + 1, verified)}; }

void test_policy() {
    dfly::LengthPolicy p(kCosts);
    const std::vector<float> sure(7, 0.99F), poor(7, 0.05F);
    check(p.drafting() && p.length(sure) == 7 && p.length(poor) == 0, "the policy's lengths at the start");
    // The answer for a slot ignores every later confidence.
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    for (int t = 0; t < 2000; ++t) {
        std::vector<float> a(7), b(7);
        const auto same = static_cast<std::size_t>(rng() % 8);
        for (std::size_t i = 0; i < 7; ++i) { a[i] = u(rng), b[i] = i < same ? a[i] : u(rng); }
        const auto ka = p.length(a), kb = p.length(b);
        check(std::min<std::int32_t>(ka, static_cast<std::int32_t>(same)) == std::min<std::int32_t>(kb, static_cast<std::int32_t>(same)), "a later confidence changed an earlier decision");
        if (t % 50 == 0 && ka > 0) { p.finished(ka, reading(ka, static_cast<std::int32_t>(rng() % (ka + 1)))); }
    }
    // Rejections stop drafting; it tries again later, and good blocks keep it on.
    p = dfly::LengthPolicy(kCosts);
    int drafted = 0;
    for (int r = 0; r < 1000; ++r) { p.drafting() ? (++drafted, p.finished(3, reading(3, 0))) : p.finished(-1, {}); }
    check(drafted >= 5 && drafted <= 30, "rounds drafted when nothing is kept: " + std::to_string(drafted));
    p = dfly::LengthPolicy(kCosts);
    for (int r = 0; r < 1000; ++r) { check(p.drafting(), "good blocks must keep drafting on"); p.finished(7, reading(7, 6)); }
}

void test_round(cudaStream_t s) {
    const Chain target = random_chain(11, 1.0), draft = random_chain(12, 1.0);
    Bench unrelated(s, target, draft), own(s, target, target);

    // From the whole vocabulary, from narrowed candidates and greedy: the text is the undrafted one whatever sets the
    // length, even with look-ahead, and a drafter with the target's own law has every draft kept (shared noise).
    struct Narrowing { bool whole; float top_p, min_p; const char* name; float temperature = 0.9F; };
    std::vector<std::int32_t> open_text;
    for (const Narrowing& n : {Narrowing{true, 1, 0, "whole vocabulary"}, Narrowing{false, 0.95F, 0.05F, "top_p 0.95, min_p 0.05"},
                               Narrowing{false, 0.9F, 0.1F, "top_p 0.9, min_p 0.1"}, Narrowing{false, 0.5F, 0, "top_p 0.5"}, Narrowing{false, 1, 0, "greedy", 0.0F}}) {
        for (const Length rule : {Length::Fixed, Length::Stopping, Length::Policy, Length::LookAhead}) {
            for (Bench* side : {&unrelated, &own}) {
                Bench& b = *side;
                b.policy = dfly::LengthPolicy(kCosts), b.config = {};
                b.config.temperature = n.temperature, b.config.seed = 4242;
                b.config.full_vocabulary = n.whole, b.config.gumbel_max = !n.whole && n.temperature > 0;
                b.config.top_k = n.whole ? 0 : 20, b.config.top_p = n.top_p, b.config.min_p = n.min_p;
                std::vector<std::int32_t> plain{kIds[0]}, out{kIds[0]};
                while (plain.size() < 400) { plain.push_back(b.plain(state_of(plain.back()), static_cast<int>(plain.size()) - 1)); }
                int rounds = 0, lost = 0;
                while (out.size() < 400) {
                    const auto got = b.run(out.back(), static_cast<int>(out.size()) - 1, 7, rule);
                    ++rounds, lost += got.size() < 8;
                    out.insert(out.end(), got.begin(), got.end());
                }
                out.resize(400);
                const std::string what = std::string(n.name) + ", " + (side == &own ? "the target's own law" : "unrelated drafter") + ", length rule " + std::to_string(static_cast<int>(rule));
                std::printf("round: %s: 399 tokens in %d rounds\n", what.c_str(), rounds);
                check(plain == out, "drafted text differs from undrafted text: " + what);
                check(side != &own || rule != Length::Fixed || lost == 0, "a draft with the target's own law and noise was not kept: " + what);
                if (n.whole) { open_text = plain; }
                check(n.top_p > 0.6F || plain != open_text, "the narrowing had no effect: " + what);
            }
        }
    }
    // The text also follows the target's law. |z| < 4 was set before the first run.
    unrelated.config                 = {};
    unrelated.config.full_vocabulary = true, unrelated.config.top_k = 0;
    const double z = three_token_z(unrelated, 20000, 7, Length::Stopping, 0.8);
    std::printf("round: law of three tokens: z = %.2f\n", z);
    check(z < 4, "the sampled law is wrong");
}

} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return infernix::test::hy4_flash::skip_without_device(); }
    DeviceContext device;
    test_costs();
    test_policy();
    test_columns(device.stream);
    test_round(device.stream);
    std::printf("drafter: %s, %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
