// screened_head (include/infernix/ops/screened_head.h) at Qwen3.8-Flash-Next's shapes: the MTP proposal
// head [131072, 2560] (q4_g64_fp16, the top form) and the LM head [248320, 2560] (BF16 and q8_g32_fp16,
// the logits form), each with a 2-bit screen (q2_g64_fp16) fitted as the converter fits it (MSE codes,
// each group's scale stretched to keep its norm).
//
// Checks, against an FP64 oracle of the screen (the copy's decoded codes and scales times the column's
// int8 copy as the contract defines it) and against projection_fp32 (the exact head the Op mirrors):
// - logits form: every row outside the selection holds its screen score within the FP32 accumulation
//   bound; every selected (row, column) holds projection_fp32's bits; every row clearly within the margin
//   of the column's best screen score is selected, none clearly outside it, at most `rescored`;
// - top form: the exact head's argmax and its token through the row ids; every exact top row (argmax and
//   top_logprobs over every row) the selection admits among the ranks, judged on the FP64 screen scores
//   (misses the policy explains are reported); rank differences equal to the exact BF16 logit differences;
//   the normalizer within 0.25 nats of the exact log-normalizer, structured and flat columns;
// - the same argmax as the full head on a structured fixture (row-scale spread, outlier dimensions,
//   peaked and near-tie columns);
// - a column's outputs do not depend on T, repeat calls and CUDA Graph replay give the same bits;
// - the selection's radix paths: a margin admitting more rows than `rescored`, and fewer than the ranks.
// Informational: each form's time against the exact head's.

#include "ops/op_family.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/tiered_lm_head.h"
#include "ops/linear/linear_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using infernix::DType;
using infernix::QType;
using infernix::QuantLayout;
using infernix::Tensor;
using infernix::Weight;
using infernix::WorkspaceArena;
namespace qw = infernix::test::quantized_weight::detail;

constexpr int K      = 2560;
constexpr int Groups = K / 64;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

// Runs body(begin, end) over [0, n) on every hardware thread.
void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& body) {
    const std::size_t workers = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t step    = (n + workers - 1) / workers;
    std::vector<std::thread> threads;
    for (std::size_t begin = 0; begin < n; begin += step) {
        threads.emplace_back(body, begin, std::min(n, begin + step));
    }
    for (auto& thread : threads) { thread.join(); }
}

std::uint16_t bf16_bits(float f) {
    const std::uint32_t u = qw::float_bits(f);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float bf16_round(float f) { return qw::bf16_to_f32(bf16_bits(f)); }

// About N(0, 1): Irwin-Hall of four uniforms, deterministic in `state`.
float normal(std::uint64_t& state) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        state = qw::mix64(state);
        s += static_cast<double>(state >> 11) * 0x1.0p-53;
    }
    return static_cast<float>((s - 2.0) * std::sqrt(3.0));
}

// A head's BF16 rows: row r's scale spreads over [0.6, 1.4] x 0.02, and four hidden dimensions carry four
// times the weight (the outlier dimensions of trained heads).
std::vector<std::uint16_t> make_head(std::int32_t rows, std::uint64_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(rows) * K);
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            std::uint64_t state = qw::mix64(seed ^ (r * 0x9E3779B97F4A7C15ULL));
            state               = qw::mix64(state);
            const float scale   = 0.02F * (0.6F + 0.8F * static_cast<float>((state >> 11) * 0x1.0p-53));
            for (int k = 0; k < K; ++k) {
                const float outlier = (k == 17 || k == 501 || k == 1023 || k == 1999) ? 4.0F : 1.0F;
                bits[r * K + k]     = bf16_bits(scale * outlier * normal(state));
            }
        }
    });
    return bits;
}

// ---- Row-split packings (docs/maintainer/storage-layouts.md section 3): each plane row-major, one
// group's bytes adjacent; scales one binary16 per group.

struct Packed {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
};

// The screen: per 64-group the binary16 scale (of +-max|w| x 0.30..1.00) with the least squared error of
// the codes {-2, -1, 0, 1}, then stretched by sqrt(|w|^2 / <w, w_hat>) (the converter's grouped_mse_norm).
Packed pack_q2(const std::vector<float>& values, std::int32_t rows) {
    Packed p{std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * K / 4),
             std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * Groups)};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            for (int g = 0; g < Groups; ++g) {
                const float* w = values.data() + r * K + g * 64;
                float amax     = 0.0F;
                for (int i = 0; i < 64; ++i) { amax = std::max(amax, std::fabs(w[i])); }
                std::uint16_t best_word = 0;
                double best_error       = INFINITY;
                int codes[64]           = {};
                for (int sign = -1; sign <= 1; sign += 2) {
                    for (int f = 0; f <= 14; ++f) {
                        const std::uint16_t word = qw::f32_to_f16(static_cast<float>(sign) * amax * (0.30F + 0.05F * f));
                        const float s            = qw::f16_to_f32(word);
                        if (s == 0.0F || !std::isfinite(s)) { continue; }
                        double error = 0.0;
                        for (int i = 0; i < 64; ++i) {
                            const double c = std::clamp(std::nearbyint(static_cast<double>(w[i]) / s), -2.0, 1.0);
                            error += (w[i] - c * s) * (w[i] - c * s);
                        }
                        if (error < best_error) {
                            best_error = error;
                            best_word  = word;
                        }
                    }
                }
                float s = qw::f16_to_f32(best_word);
                double ww = 0.0, wr = 0.0;
                for (int i = 0; i < 64; ++i) {
                    codes[i] = s == 0.0F ? 0 : static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(w[i]) / s), -2.0, 1.0));
                    ww += static_cast<double>(w[i]) * w[i];
                    wr += static_cast<double>(w[i]) * codes[i] * s;
                }
                if (wr > 0.0) { best_word = qw::f32_to_f16(static_cast<float>(s * std::sqrt(ww / wr))); }
                p.scales[r * Groups + g] = best_word;
                for (int i = 0; i < 64; ++i) {
                    std::uint8_t& byte = p.codes[r * (K / 4) + g * 16 + i / 4];
                    byte = static_cast<std::uint8_t>(byte | ((codes[i] & 3) << (2 * (i % 4))));
                }
            }
        }
    });
    return p;
}

// q4_g64_fp16 (max-abs scales) and q8_g32_fp16 (max-abs scales).
Packed pack_grouped(const std::vector<float>& values, std::int32_t rows, int bits) {
    const int group = bits == 4 ? 64 : 32, qmax = bits == 4 ? 7 : 127, groups = K / group;
    Packed p{std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * K * bits / 8),
             std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * groups)};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            for (int g = 0; g < groups; ++g) {
                const float* w = values.data() + r * K + g * group;
                float amax     = 0.0F;
                for (int i = 0; i < group; ++i) { amax = std::max(amax, std::fabs(w[i])); }
                const std::uint16_t word = qw::f32_to_f16(amax / static_cast<float>(qmax));
                const float s            = qw::f16_to_f32(word);
                const float reciprocal   = s > 0.0F ? 1.0F / s : 0.0F;
                p.scales[r * groups + g] = word;
                for (int i = 0; i < group; ++i) {
                    const int c = static_cast<int>(std::clamp(std::nearbyint(w[i] * reciprocal), -static_cast<float>(qmax) - (bits == 4 ? 1.0F : 0.0F),
                                                              static_cast<float>(qmax)));
                    const std::size_t at = r * K + g * group + i;
                    if (bits == 4) {
                        p.codes[at / 2] = static_cast<std::uint8_t>(p.codes[at / 2] | ((c & 0xF) << (4 * (at % 2))));
                    } else {
                        p.codes[at] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c));
                    }
                }
            }
        }
    });
    return p;
}

double q2_code(const Packed& p, std::size_t r, int k) {
    const int u = (p.codes[r * (K / 4) + k / 4] >> (2 * (k % 4))) & 3;
    return u >= 2 ? u - 4 : u;
}

// The represented value of an exact head's weight.
double exact_weight(const Packed& p, int bits, std::size_t r, int k) {
    if (bits == 4) {
        const std::size_t at = r * K + k;
        const int u          = (p.codes[at / 2] >> (4 * (at % 2))) & 0xF;
        return (u >= 8 ? u - 16 : u) * static_cast<double>(qw::f16_to_f32(p.scales[r * (K / 64) + k / 64]));
    }
    return static_cast<std::int8_t>(p.codes[r * K + k]) * static_cast<double>(qw::f16_to_f32(p.scales[r * (K / 32) + k / 32]));
}

struct DeviceMatrix {
    void* codes  = nullptr;
    void* scales = nullptr;
    DeviceMatrix(const Packed& p) {
        cuda(cudaMalloc(&codes, p.codes.size()), "cudaMalloc");
        cuda(cudaMalloc(&scales, p.scales.size() * 2), "cudaMalloc");
        cuda(cudaMemcpy(codes, p.codes.data(), p.codes.size(), cudaMemcpyHostToDevice), "copy");
        cuda(cudaMemcpy(scales, p.scales.data(), p.scales.size() * 2, cudaMemcpyHostToDevice), "copy");
    }
    ~DeviceMatrix() {
        cudaFree(codes);
        cudaFree(scales);
    }
    DeviceMatrix(const DeviceMatrix&)            = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;
};

Weight row_split(QType qtype, std::int32_t rows, const DeviceMatrix& m) {
    Weight w;
    w.qtype           = qtype;
    w.layout          = QuantLayout::RowSplit;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = K;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = K;
    w.n               = rows;
    w.k               = K;
    w.group_size      = qtype == QType::Q8_G32_FP16 ? 32 : 64;
    w.group           = static_cast<std::int32_t>(w.group_size);
    w.qdata           = m.codes;
    w.scales          = m.scales;
    return w;
}

template <class T> struct DeviceArray {
    T* p = nullptr;
    std::size_t n = 0;
    explicit DeviceArray(std::size_t count) : n(count) { cuda(cudaMalloc(&p, std::max<std::size_t>(1, count) * sizeof(T)), "cudaMalloc"); }
    DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    }
    ~DeviceArray() { cudaFree(p); }
    DeviceArray(const DeviceArray&)            = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    std::vector<T> host() const {
        std::vector<T> out(n);
        cuda(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
        return out;
    }
};

// ---- Columns: structured hidden states. Column t boosts five rows (the first by 6..18 logits, the others
// up to 4 below it: near ties) over a background whose logits spread about 1.5, with two outlier hidden
// dimensions (their int8 groups quantize the rest coarsely); flat columns (`flat`) boost the first by 1..4
// only.
std::vector<std::uint16_t> make_columns(const std::vector<float>& head, std::int32_t rows, std::int32_t columns,
                                        std::uint64_t seed, bool flat) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(K) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::uint64_t state = qw::mix64(seed + 7919ULL * t);
        std::vector<float> x(K);
        for (auto& v : x) { v = 1.5F * normal(state); }
        x[17] += 15.0F;
        x[1999] -= 12.0F;
        state            = qw::mix64(state);
        const float top  = flat ? 1.0F + 3.0F * static_cast<float>((state >> 11) * 0x1.0p-53)
                                : 6.0F + 12.0F * static_cast<float>((state >> 11) * 0x1.0p-53);
        for (int j = 0; j < 5; ++j) {
            state                = qw::mix64(state);
            const std::size_t r  = state % static_cast<std::uint64_t>(rows);
            state                = qw::mix64(state);
            const float boost    = j == 0 ? top : top - 4.0F * static_cast<float>((state >> 11) * 0x1.0p-53);
            double norm          = 0.0;
            for (int k = 0; k < K; ++k) { norm += static_cast<double>(head[r * K + k]) * head[r * K + k]; }
            for (int k = 0; k < K; ++k) { x[k] += static_cast<float>(boost * head[r * K + k] / norm); }
        }
        for (int k = 0; k < K; ++k) { bits[static_cast<std::size_t>(t) * K + k] = bf16_bits(x[k]); }
    }
    return bits;
}

// The column's int8 copy as the contract defines it: per 64-group m = max|x|, q = rint(x * fl32(127 / m))
// clamped to [-127, 127], scale fl32(m / 127).
struct ColumnCopy {
    std::vector<int> q;
    std::vector<double> scale;
};

ColumnCopy column_copy(const std::uint16_t* x) {
    ColumnCopy c{std::vector<int>(K), std::vector<double>(Groups)};
    for (int g = 0; g < Groups; ++g) {
        float amax = 0.0F;
        for (int i = 0; i < 64; ++i) { amax = std::max(amax, std::fabs(qw::bf16_to_f32(x[g * 64 + i]))); }
        const float inverse = amax > 0.0F ? 127.0F / amax : 0.0F;
        for (int i = 0; i < 64; ++i) {
            const float product = qw::bf16_to_f32(x[g * 64 + i]) * inverse;
            c.q[g * 64 + i]     = std::clamp(static_cast<int>(std::nearbyint(product)), -127, 127);
        }
        c.scale[g] = static_cast<double>(amax / 127.0F);
    }
    return c;
}

// The screen score's FP64 value and the magnitude its FP32 bound scales with.
std::pair<double, double> screen_score(const Packed& screen, std::size_t r, const ColumnCopy& c) {
    double sum = 0.0, magnitude = 0.0;
    for (int g = 0; g < Groups; ++g) {
        long dot = 0;
        for (int i = 0; i < 64; ++i) { dot += static_cast<long>(q2_code(screen, r, g * 64 + i)) * c.q[g * 64 + i]; }
        const double term = static_cast<double>(qw::f16_to_f32(screen.scales[r * Groups + g])) * c.scale[g] * static_cast<double>(dot);
        sum += term;
        magnitude += std::fabs(term);
    }
    return {sum, magnitude};
}

double screen_bound(double magnitude) { return magnitude * 64.0 * std::ldexp(1.0, -24) + 1e-30; }

// One column's FP64 screen scores over every row, each with its FP32 accumulation bound.
struct ColumnScreen {
    std::vector<double> score, bound;
};

ColumnScreen column_screen(const Packed& screen, std::int32_t rows, const std::uint16_t* x) {
    const ColumnCopy copy = column_copy(x);
    ColumnScreen c{std::vector<double>(static_cast<std::size_t>(rows)), std::vector<double>(static_cast<std::size_t>(rows))};
    parallel_for(static_cast<std::size_t>(rows), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto [score, magnitude] = screen_score(screen, r, copy);
            c.score[r]                    = score;
            c.bound[r]                    = screen_bound(magnitude);
        }
    });
    return c;
}

// The screen's persistent grid for calls of `columns` columns: the Op's own, so the CTA rows this
// oracle checks are the rows the kernel actually shares a candidate list with.
int screen_grid_for(std::int32_t rows, std::int32_t columns) {
    return infernix::ops::screened_head_screen_grid(rows, columns);
}

// Whether the selection policy (include/infernix/ops/screened_head.h) alone keeps `row` out of a column's
// P_t, judged on the FP64 screen scores with every comparison clear of both rows' FP32 bounds: at least 8
// rows of its CTA (the screen's grid takes 16-row items round-robin) clearly above it, a score clearly more
// than the margin below the column's best, or at least `rescored` rows clearly above it that are clearly
// candidates within the margin. An exact top row missing from the Op's ranks that none of these explains
// is a selection or rescore fault.
bool selection_excludes(const ColumnScreen& c, int row, int grid, const infernix::ops::ScreenedHeadPolicy& policy) {
    constexpr int kListLength = 8, kItemRows = 16;
    const int rows   = static_cast<int>(c.score.size());
    const auto above = [&](int o, int r) { return c.score[o] - c.bound[o] > c.score[r] + c.bound[r]; };
    const auto cta_rows_above = [&](int r, bool clearly) {
        int count = 0;
        for (int item = (r / kItemRows) % grid; item * kItemRows < rows; item += grid) {
            for (int o = item * kItemRows; o < std::min(rows, (item + 1) * kItemRows); ++o) {
                if (o != r && (clearly ? above(o, r) : !above(r, o))) { ++count; }
            }
        }
        return count;
    };
    if (cta_rows_above(row, true) >= kListLength) { return true; }
    double best_low = -INFINITY, best_high = -INFINITY;
    for (int o = 0; o < rows; ++o) {
        best_low  = std::max(best_low, c.score[o] - c.bound[o]);
        best_high = std::max(best_high, c.score[o] + c.bound[o]);
    }
    if (c.score[row] + c.bound[row] < best_low - policy.margin) { return true; }
    int capped = 0;
    for (int o = 0; o < rows && capped < policy.rescored; ++o) {
        if (o != row && above(o, row) && c.score[o] - c.bound[o] >= best_high - policy.margin &&
            cta_rows_above(o, false) < kListLength) {
            ++capped;
        }
    }
    return capped >= policy.rescored;
}

// Rows of column t ordered by (BF16 logit desc, row asc) among [0, valid): the first n.
std::vector<int> top_rows(const std::vector<float>& logits, std::size_t rows, std::int32_t t, int valid, int n) {
    std::vector<int> index(static_cast<std::size_t>(valid));
    std::iota(index.begin(), index.end(), 0);
    const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
    std::partial_sort(index.begin(), index.begin() + n, index.end(), [&](int a, int b) {
        const float va = bf16_round(column[a]), vb = bf16_round(column[b]);
        return va > vb || (va == vb && a < b);
    });
    index.resize(static_cast<std::size_t>(n));
    return index;
}

double log_normalizer(const std::vector<float>& logits, std::size_t rows, std::int32_t t, int valid) {
    const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
    double peak = -INFINITY;
    for (int r = 0; r < valid; ++r) { peak = std::max(peak, static_cast<double>(bf16_round(column[r]))); }
    double sum = 0.0;
    for (int r = 0; r < valid; ++r) { sum += std::exp(static_cast<double>(bf16_round(column[r])) - peak); }
    return peak + std::log(sum);
}

// The exact head's FP32 logits [rows, T] (projection_fp32).
std::vector<float> exact_logits(const Tensor& x, const Weight* quantized, const Tensor* bf16_head, std::int32_t rows) {
    DeviceArray<float> out(static_cast<std::size_t>(rows) * x.ne[1]);
    Tensor o(out.p, DType::FP32, {rows, x.ne[1]});
    if (quantized != nullptr) {
        infernix::ops::projection_fp32(x, *quantized, o, nullptr);
    } else {
        const Tensor* heads[] = {bf16_head};
        infernix::ops::projection_fp32(x, heads, o, nullptr);
    }
    cuda(cudaDeviceSynchronize(), "projection_fp32");
    return out.host();
}

template <class F> double time_us(F&& f, int repeats = 20) {
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    f();
    cudaEventRecord(begin);
    for (int i = 0; i < repeats; ++i) { f(); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0;
    cudaEventElapsedTime(&ms, begin, end);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return ms * 1000.0 / repeats;
}

// ---- The logits form

struct LogitsHead {
    std::string label;
    std::int32_t rows = 0, valid = 0;
    std::vector<float> values; // the head's represented values (BF16, or the dequantized q8 rows)
    Packed screen;
    std::unique_ptr<DeviceMatrix> screen_device;
    Weight screen_weight;
    // Exactly one of: BF16 rows, or a q8 matrix.
    std::unique_ptr<DeviceArray<std::uint16_t>> bf16_rows;
    Tensor bf16_tensor;
    Packed q8;
    std::unique_ptr<DeviceMatrix> q8_device;
    Weight q8_weight;
};

std::vector<float> run_logits(const LogitsHead& head, const Tensor& x, const infernix::ops::ScreenedHeadPolicy& policy,
                              WorkspaceArena& work, cudaStream_t stream = nullptr) {
    DeviceArray<float> out(static_cast<std::size_t>(head.rows) * x.ne[1]);
    Tensor logits(out.p, DType::FP32, {head.rows, x.ne[1]});
    infernix::ops::screened_head_logits(x, head.bf16_rows ? head.bf16_tensor : Tensor{}, head.bf16_rows ? Weight{} : head.q8_weight,
                                        head.screen_weight, head.valid, policy, logits, work, stream);
    cuda(cudaStreamSynchronize(stream), "screened_head_logits");
    return out.host();
}

// Checks one call of the logits form on columns `columns` (all columns' argmax; the selection and every
// row's screen bound on `full` columns, sampled rows elsewhere).
void check_logits_call(const LogitsHead& head, const std::vector<std::uint16_t>& xbits, std::int32_t T,
                       const infernix::ops::ScreenedHeadPolicy& policy, WorkspaceArena& work, const std::string& tag,
                       const std::vector<std::int32_t>& full, int& argmax_differs) {
    DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
    const Tensor x(dx.p, DType::BF16, {K, T});
    const auto got   = run_logits(head, x, policy, work);
    const auto exact = exact_logits(x, head.bf16_rows ? nullptr : &head.q8_weight, head.bf16_rows ? &head.bf16_tensor : nullptr,
                                    head.rows);
    const std::size_t R = static_cast<std::size_t>(head.rows);
    long outside = 0, missed = 0, extra = 0;
    double worst = 0.0;
    for (std::int32_t t = 0; t < T; ++t) {
        const ColumnCopy copy = column_copy(xbits.data() + static_cast<std::size_t>(t) * K);
        const float* g        = got.data() + t * R;
        const float* e        = exact.data() + t * R;
        // The argmax over the public rows of the BF16 logits, as the Program's acceptance reads them.
        const auto got_top   = top_rows(got, R, t, head.valid, 1);
        const auto exact_top = top_rows(exact, R, t, head.valid, 1);
        if (got_top[0] != exact_top[0]) { ++argmax_differs; }
        // Rescored rows carry the exact bits; count them. A screen score can equal the exact FP32 bits by
        // coincidence (about one row in a million at the screen's error, so a few per 16-column call
        // over 248K rows): an exact-bits row that is also its FP64 screen score within the FP32 bound
        // is not counted.
        long rescored = 0, coincident = 0;
        for (std::size_t r = 0; r < R; ++r) {
            if (std::memcmp(g + r, e + r, 4) != 0) { continue; }
            const auto [reference, magnitude] = screen_score(head.screen, r, copy);
            const bool screen = std::fabs(static_cast<double>(g[r]) - reference) <= screen_bound(magnitude);
            rescored += screen ? 0 : 1;
            coincident += screen ? 1 : 0;
        }
        if (coincident != 0) {
            std::cout << tag << " column " << t << ": " << coincident
                      << " screen score(s) equal to the exact bits by coincidence\n";
        }
        check(rescored <= policy.rescored, tag + ": more rows rescored than the policy allows (" + std::to_string(rescored) +
                                               " in column " + std::to_string(t) + ")");
        const bool whole = std::find(full.begin(), full.end(), t) != full.end();
        if (whole) {
            // Every row's FP64 screen score: the selection the policy defines, up to rows within the FP32
            // error of its boundaries (the margin below the best score, and the cap). The per-CTA candidate
            // lists (the policy's comment) drop a row only below 8 better rows of its own CTA; the fixture's
            // near-best rows are random rows, so that case does not arise here.
            std::vector<std::pair<double, double>> scores(R);
            parallel_for(R, [&](std::size_t begin, std::size_t end) {
                for (std::size_t r = begin; r < end; ++r) { scores[r] = screen_score(head.screen, r, copy); }
            });
            std::vector<int> ranked(static_cast<std::size_t>(head.valid));
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                return scores[a].first > scores[b].first || (scores[a].first == scores[b].first && a < b);
            });
            const double best      = scores[ranked[0]].first;
            const double tolerance = 1e-3 * std::max(1.0, std::fabs(best));
            const double floor     = best - policy.margin;
            const auto cap         = static_cast<std::size_t>(policy.rescored);
            const std::size_t within = static_cast<std::size_t>(
                std::count_if(ranked.begin(), ranked.end(), [&](int r) { return scores[r].first >= floor; }));
            // With more rows within the margin than the cap, the cap's best: its boundary score.
            const double cap_score = within > cap ? scores[ranked[cap - 1]].first : -INFINITY;
            const double next_score = within > cap ? scores[ranked[cap]].first : -INFINITY;
            for (std::size_t i = 0; i < ranked.size(); ++i) {
                const int r           = ranked[i];
                const double s        = scores[r].first;
                const bool exact_bits = std::memcmp(g + r, e + r, 4) == 0;
                const bool inside     = s >= floor + tolerance && (within <= cap || s >= next_score + tolerance);
                const bool out        = s < floor - tolerance || (within > cap && s <= cap_score - tolerance);
                if (inside && !exact_bits) { ++missed; }
                if (out && exact_bits) { ++extra; }
                if (!out) { continue; }
                const double error = std::fabs(static_cast<double>(g[r]) - s);
                worst              = std::max(worst, error / screen_bound(scores[r].second));
                outside += !(error <= screen_bound(scores[r].second));
            }
        } else {
            for (std::size_t r = 0; r < R; r += 977) {
                if (std::memcmp(g + r, e + r, 4) == 0) { continue; }
                const auto [reference, magnitude] = screen_score(head.screen, r, copy);
                const double error = std::fabs(static_cast<double>(g[r]) - reference);
                worst = std::max(worst, error / screen_bound(magnitude));
                outside += !(error <= screen_bound(magnitude));
            }
        }
    }
    std::cout << tag << ": screen scores worst " << worst << " of the bound, " << outside << " outside; " << missed
              << " rows within the margin not rescored, " << extra << " outside it rescored\n";
    check(outside == 0, tag + ": screen scores within the FP32 bound");
    check(missed == 0, tag + ": every row within the margin is rescored with the exact bits");
    check(extra == 0, tag + ": no row clearly outside the margin is rescored");
}

// The rows form (screened_head_rows) on `columns` with at least `ranks` rows a column: its counts and padding, every
// listed row's logit against the FP64 dot of the head's represented values, and the selection against every row's
// FP64 screen score (the rows the margin or the ranks keep, up to rows within the FP32 error of the cut).
void check_rows_call(const LogitsHead& head, const std::vector<std::uint16_t>& xbits, std::int32_t T, std::int32_t ranks,
                     const infernix::ops::ScreenedHeadPolicy& policy, WorkspaceArena& work, const std::string& tag) {
    const std::int32_t cap = policy.rescored;
    DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
    const Tensor x(dx.p, DType::BF16, {K, T});
    DeviceArray<std::int32_t> drows(static_cast<std::size_t>(cap) * T), dcounts(static_cast<std::size_t>(T));
    DeviceArray<float> dlogits(static_cast<std::size_t>(cap) * T);
    Tensor rows(drows.p, DType::I32, {cap, T}), logits(dlogits.p, DType::FP32, {cap, T}), counts(dcounts.p, DType::I32, {T});
    infernix::ops::screened_head_rows(x, head.bf16_rows ? head.bf16_tensor : Tensor{}, head.bf16_rows ? Weight{} : head.q8_weight,
                                      head.screen_weight, head.valid, ranks, policy, rows, logits, counts, work, nullptr);
    cuda(cudaStreamSynchronize(nullptr), "screened_head_rows");
    const auto got_rows = drows.host();
    const auto got      = dlogits.host();
    const auto got_n    = dcounts.host();
    // Without logits (and without a head) the call lists the same rows.
    DeviceArray<std::int32_t> lrows(static_cast<std::size_t>(cap) * T), lcounts(static_cast<std::size_t>(T));
    Tensor only_rows(lrows.p, DType::I32, {cap, T}), only_counts(lcounts.p, DType::I32, {T}), no_logits;
    infernix::ops::screened_head_rows(x, Tensor{}, Weight{}, head.screen_weight, head.valid, ranks, policy, only_rows,
                                      no_logits, only_counts, work, nullptr);
    cuda(cudaStreamSynchronize(nullptr), "screened_head_rows without logits");
    check(lrows.host() == got_rows && lcounts.host() == got_n, tag + ": the list without logits is the same rows");
    long bad_logits = 0, missed = 0, extra = 0, bad_shape = 0;
    for (std::int32_t t = 0; t < T; ++t) {
        const std::uint16_t* xt = xbits.data() + static_cast<std::size_t>(t) * K;
        const int n             = got_n[static_cast<std::size_t>(t)];
        const std::int32_t* r   = got_rows.data() + static_cast<std::size_t>(t) * cap;
        const float* l          = got.data() + static_cast<std::size_t>(t) * cap;
        if (n < ranks || n > cap) {
            ++bad_shape;
            continue;
        }
        std::vector<char> listed(static_cast<std::size_t>(head.rows), 0);
        for (int i = 0; i < cap; ++i) {
            const int row = r[i];
            if (row < 0 || row >= head.valid || (i < n && listed[static_cast<std::size_t>(row)] != 0) ||
                (i >= n && (row != r[0] || std::memcmp(l + i, l, 4) != 0))) {
                ++bad_shape;
                continue;
            }
            if (i < n) { listed[static_cast<std::size_t>(row)] = 1; }
            double dot = 0.0, magnitude = 0.0;
            for (int k = 0; k < K; ++k) {
                const double term = static_cast<double>(head.values[static_cast<std::size_t>(row) * K + k]) *
                                    static_cast<double>(qw::bf16_to_f32(xt[k]));
                dot += term;
                magnitude += std::fabs(term);
            }
            bad_logits += std::fabs(static_cast<double>(l[i]) - dot) <= magnitude * 64.0 * std::ldexp(1.0, -24) + 1e-30 ? 0 : 1;
        }
        const ColumnCopy copy = column_copy(xt);
        std::vector<double> scores(static_cast<std::size_t>(head.valid));
        parallel_for(scores.size(), [&](std::size_t begin, std::size_t end) {
            for (std::size_t q = begin; q < end; ++q) { scores[q] = screen_score(head.screen, q, copy).first; }
        });
        std::vector<int> ranked(scores.size());
        std::iota(ranked.begin(), ranked.end(), 0);
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); });
        const double best      = scores[ranked[0]];
        const double tolerance = 1e-3 * std::max(1.0, std::fabs(best));
        const auto within      = static_cast<std::int32_t>(
            std::count_if(ranked.begin(), ranked.end(), [&](int q) { return scores[q] >= best - policy.margin; }));
        const std::int32_t target = std::min(std::max(within, ranks), cap);
        // Kept: the target best rows (their cut score); dropped: rows below it.
        const double cut  = scores[ranked[static_cast<std::size_t>(target - 1)]];
        const double next = scores[ranked[static_cast<std::size_t>(target)]];
        for (const int q : ranked) {
            const bool keep = listed[static_cast<std::size_t>(q)] != 0;
            if (scores[q] >= next + tolerance && !keep) { ++missed; }
            if (scores[q] <= cut - tolerance && keep) { ++extra; }
        }
    }
    std::cout << tag << ": " << bad_shape << " bad entries, " << bad_logits << " logits off the FP64 bound, " << missed
              << " rows above the cut not listed, " << extra << " below it listed\n";
    check(bad_shape == 0, tag + ": counts in [ranks, cap], distinct valid rows, padding repeats the first entry");
    check(bad_logits == 0, tag + ": every listed row's logit within the FP32 bound of its FP64 dot");
    check(missed == 0 && extra == 0, tag + ": the listed rows are the margin's or the ranks' best screen scores");
}

void logits_case(LogitsHead& head, std::uint64_t seed) {
    const std::size_t bytes = std::max(
        infernix::ops::screened_head_workspace_bytes(head.rows, infernix::ops::kScreenedHeadMaxColumns),
        infernix::ops::screened_head_workspace_bytes(head.rows, infernix::ops::kScreenedHeadMaxColumns, {.margin = 5.0F, .rescored = 128}));
    WorkspaceArena work(bytes);
    const infernix::ops::ScreenedHeadPolicy policy{};
    const auto columns = make_columns(head.values, head.rows, 16, seed, false);
    const auto flat    = make_columns(head.values, head.rows, 16, seed + 1, true);
    int differs = 0, flat_differs = 0;
    for (const std::int32_t T : {1, 5, 8, 9, 16}) {
        check_logits_call(head, columns, T, policy, work, head.label + " T=" + std::to_string(T),
                          T >= 8 ? std::vector<std::int32_t>{0, T - 1} : std::vector<std::int32_t>{0}, differs);
    }
    check_logits_call(head, flat, 16, policy, work, head.label + " flat T=16", {0}, flat_differs);
    // The rows form at the DSpine2 drafter's pass-1 policy (64 ranks of at most 128 rows) and at one rank.
    const infernix::ops::ScreenedHeadPolicy pass_one{.margin = 5.0F, .rescored = 128};
    check_rows_call(head, columns, 7, 64, pass_one, work, head.label + " rows ranks=64 T=7");
    check_rows_call(head, flat, 16, 64, pass_one, work, head.label + " rows ranks=64 flat T=16");
    check_rows_call(head, columns, 5, 1, policy, work, head.label + " rows ranks=1 T=5");
    std::cout << head.label << ": argmax differs from the full head in " << differs << " of 39 structured columns, "
              << flat_differs << " of 16 flat ones\n";
    // A miss needs the exact best row's screen score more than the margin below another's, or below the
    // 64 best: on this fixture at most one column in 39 (the realistic rate comes from the real-artifact
    // check, infernix_qwen4_exp_forward_real_test --screened-heads).
    check(differs <= 1, head.label + ": the screened argmax equals the full head's on the structured columns");

    // Column invariance, repeat determinism and graph replay, on the 16-column call.
    DeviceArray<std::uint16_t> dx(columns);
    const Tensor x16(dx.p, DType::BF16, {K, 16});
    const Tensor x1(dx.p, DType::BF16, {K, 1});
    const auto wide   = run_logits(head, x16, policy, work);
    const auto single = run_logits(head, x1, policy, work);
    check(std::memcmp(wide.data(), single.data(), sizeof(float) * head.rows) == 0,
          head.label + ": a column's logits do not depend on the call's width");
    check(run_logits(head, x16, policy, work) == wide, head.label + ": a repeated call gives the same bits");
    {
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * 16);
        Tensor logits(out.p, DType::FP32, {head.rows, 16});
        cudaGraph_t graph       = nullptr;
        cudaGraphExec_t replay  = nullptr;
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        infernix::ops::screened_head_logits(x16, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                            head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid, policy,
                                            logits, work, stream);
        cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda(cudaGraphInstantiate(&replay, graph, 0), "instantiate");
        for (int i = 0; i < 2; ++i) {
            cuda(cudaMemsetAsync(out.p, 0, out.n * sizeof(float), stream), "clear");
            cuda(cudaGraphLaunch(replay, stream), "replay");
            cuda(cudaStreamSynchronize(stream), "replay sync");
            check(out.host() == wide, head.label + ": CUDA Graph replay gives the eager bits");
        }
        cudaGraphExecDestroy(replay);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    }
    // Wide calls (T in [17, 32]): exact screen/rescore across both 16-column halves, column-16
    // width invariance, repeat determinism and CUDA Graph replay at T = 32.
    {
        const auto wide_cols = make_columns(head.values, head.rows, 32, seed + 17, false);
        int wide_differs     = 0;
        for (const std::int32_t T : {20, 24, 28, 32}) {
            check_logits_call(head, wide_cols, T, policy, work, head.label + " wide T=" + std::to_string(T),
                              {0, 16, T - 1}, wide_differs);
        }
        std::cout << head.label << ": wide argmax differs in " << wide_differs << " of 112 columns\n";
        check(wide_differs <= 4, head.label + ": wide screened argmax matches the full head on structured columns");
        {
            const auto cols48 = make_columns(head.values, head.rows, 48, seed + 23, false);
            int differs48     = 0;
            check_logits_call(head, cols48, 48, policy, work, head.label + " wide T=48", {0, 16, 32, 47},
                              differs48);
            check(differs48 <= 2, head.label + ": T=48 screened argmax matches the full head on structured columns");
        }
        DeviceArray<std::uint16_t> dx32(wide_cols);
        const Tensor x32(dx32.p, DType::BF16, {K, 32});
        const Tensor x1_col16(dx32.p + static_cast<std::size_t>(16) * K, DType::BF16, {K, 1});
        const auto out32 = run_logits(head, x32, policy, work);
        const auto out16 = run_logits(head, x1_col16, policy, work);
        check(std::memcmp(out32.data() + static_cast<std::size_t>(16) * head.rows, out16.data(),
                          sizeof(float) * head.rows) == 0,
              head.label + ": wide column 16 logits do not depend on the call's width");
        for (const std::int32_t T : {16, 20, 24, 28, 32}) {
            const Tensor xw(dx32.p, DType::BF16, {K, T});
            DeviceArray<float> outw(static_cast<std::size_t>(head.rows) * T);
            Tensor lw(outw.p, DType::FP32, {head.rows, T});
            const double screened = time_us([&] {
                infernix::ops::screened_head_logits(xw, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                                    head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight,
                                                    head.valid, policy, lw, work, nullptr);
            });
            std::cout << head.label << " wide T=" << T << ": screened " << screened << " us\n";
        }
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "wide stream");
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * 32);
        Tensor logits(out.p, DType::FP32, {head.rows, 32});
        cudaGraph_t graph      = nullptr;
        cudaGraphExec_t replay = nullptr;
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "wide capture");
        infernix::ops::screened_head_logits(x32, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                            head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid,
                                            policy, logits, work, stream);
        cuda(cudaStreamEndCapture(stream, &graph), "wide end capture");
        cuda(cudaGraphInstantiate(&replay, graph, 0), "wide instantiate");
        cuda(cudaMemsetAsync(out.p, 0, out.n * sizeof(float), stream), "wide clear");
        cuda(cudaGraphLaunch(replay, stream), "wide replay");
        cuda(cudaStreamSynchronize(stream), "wide replay sync");
        check(out.host() == out32, head.label + ": wide CUDA Graph replay gives the eager bits");
        cudaGraphExecDestroy(replay);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    }
    // A margin admitting every row: the `rescored` best screen scores (the radix path), still exact.
    {
        const infernix::ops::ScreenedHeadPolicy wide_margin{.margin = 1000.0F, .rescored = 64};
        int unused = 0;
        check_logits_call(head, columns, 4, wide_margin, work, head.label + " margin 1000 T=4", {0, 3}, unused);
        const auto got   = run_logits(head, Tensor(dx.p, DType::BF16, {K, 1}), wide_margin, work);
        const auto exact = exact_logits(Tensor(dx.p, DType::BF16, {K, 1}), head.bf16_rows ? nullptr : &head.q8_weight,
                                        head.bf16_rows ? &head.bf16_tensor : nullptr, head.rows);
        long rescored = 0;
        for (std::int32_t r = 0; r < head.rows; ++r) { rescored += std::memcmp(&got[r], &exact[r], 4) == 0; }
        check(rescored == 64, head.label + ": a wide margin rescores exactly `rescored` rows");
    }
    // Informational: the full decode/MTP column range against the exact head.
    for (const std::int32_t T : {1, 2, 4, 5, 8}) {
        const Tensor x(dx.p, DType::BF16, {K, T});
        DeviceArray<float> out(static_cast<std::size_t>(head.rows) * T);
        Tensor logits(out.p, DType::FP32, {head.rows, T});
        const double screened = time_us([&] {
            infernix::ops::screened_head_logits(x, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                                head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight, head.valid,
                                                policy, logits, work, nullptr);
        });
        const double exact = time_us([&] {
            if (head.bf16_rows) {
                const Tensor* heads[] = {&head.bf16_tensor};
                infernix::ops::projection_fp32(x, heads, logits, nullptr);
            } else {
                infernix::ops::projection_fp32(x, head.q8_weight, logits, nullptr);
            }
        });
        std::cout << head.label << " T=" << T << ": screened " << screened << " us, exact head " << exact << " us\n";
    }
}

void compact_case(const LogitsHead& head, std::uint64_t seed) {
    const std::size_t bytes =
        infernix::ops::screened_head_workspace_bytes(head.rows, infernix::ops::kScreenedHeadMaxColumns);
    WorkspaceArena work(bytes);
    const infernix::ops::ScreenedHeadPolicy policy{};
    const auto columns = make_columns(head.values, head.rows, 40, seed, false);
    for (const std::int32_t T : {1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40}) {
        DeviceArray<std::uint16_t> dx(
            std::vector<std::uint16_t>(columns.begin(), columns.begin() + static_cast<std::ptrdiff_t>(K) * T));
        const Tensor x(dx.p, DType::BF16, {K, T});
        const auto exact = exact_logits(x, head.bf16_rows ? nullptr : &head.q8_weight,
                                        head.bf16_rows ? &head.bf16_tensor : nullptr, head.rows);

        DeviceArray<std::int32_t> d_ids(static_cast<std::size_t>(policy.rescored) * T);
        DeviceArray<float> d_logits(static_cast<std::size_t>(policy.rescored) * T);
        DeviceArray<std::int32_t> d_counts(static_cast<std::size_t>(T));
        Tensor t_ids(d_ids.p, DType::I32, {policy.rescored, T});
        Tensor t_logits(d_logits.p, DType::FP32, {policy.rescored, T});
        Tensor t_counts(d_counts.p, DType::I32, {T});
        infernix::ops::screened_head_compact(x, head.bf16_rows ? head.bf16_tensor : Tensor{},
                                             head.bf16_rows ? Weight{} : head.q8_weight, head.screen_weight,
                                             head.valid, policy, t_ids, t_logits, t_counts, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_compact");
        const auto ids    = d_ids.host();
        const auto logits = d_logits.host();
        const auto counts = d_counts.host();
        const std::size_t R = static_cast<std::size_t>(head.rows);
        const std::int32_t min_cnt = std::min<std::int32_t>(2, head.valid);
        for (std::int32_t c = 0; c < T; ++c) {
            const std::int32_t cnt = counts[static_cast<std::size_t>(c)];
            check(cnt >= min_cnt && cnt <= policy.rescored,
                  head.label + " compact T=" + std::to_string(T) + ": count within bounds");
            std::vector<std::int32_t> seen(ids.begin() + static_cast<std::ptrdiff_t>(c) * policy.rescored,
                                           ids.begin() + static_cast<std::ptrdiff_t>(c) * policy.rescored + cnt);
            std::sort(seen.begin(), seen.end());
            check(seen.front() >= 0 && seen.back() < head.valid &&
                      std::adjacent_find(seen.begin(), seen.end()) == seen.end(),
                  head.label + " compact T=" + std::to_string(T) + ": compact IDs unique and valid");
            for (std::int32_t i = 0; i < cnt; ++i) {
                const std::size_t off    = static_cast<std::size_t>(c) * policy.rescored + i;
                const std::int32_t row   = ids[off];
                const float got_logit    = logits[off];
                const float exact_logit  = exact[static_cast<std::size_t>(c) * R + row];
                check(std::memcmp(&got_logit, &exact_logit, sizeof(float)) == 0,
                      head.label + " compact T=" + std::to_string(T) +
                          ": rescored logit matches exact head bit-for-bit");
            }
        }
    }
}

// ---- The top form (the proposal head)

void top_case(std::uint64_t seed) {
    constexpr std::int32_t R = 131072;
    const auto bits   = make_head(R, seed);
    std::vector<float> values(bits.size());
    parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) { values[i] = qw::bf16_to_f32(bits[i]); }
    });
    const Packed q4     = pack_grouped(values, R, 4);
    // The converter fits the proposal head and its screen from the same BF16 rows; the columns' boosts
    // follow the proposal head's represented rows.
    std::vector<float> dequantized(values.size());
    parallel_for(static_cast<std::size_t>(R), [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r) {
            for (int k = 0; k < K; ++k) { dequantized[r * K + k] = static_cast<float>(exact_weight(q4, 4, r, k)); }
        }
    });
    const Packed screen = pack_q2(values, R);
    const DeviceMatrix q4_device(q4), screen_device(screen);
    const Weight head = row_split(QType::Q4_G64_FP16, R, q4_device);
    const Weight copy = row_split(QType::Q2_G64_FP16, R, screen_device);
    std::vector<std::int32_t> ids(R);
    for (std::int32_t r = 0; r < R; ++r) { ids[r] = (r * 7919 + 13) % 248077; } // distinct (7919 is prime)
    DeviceArray<std::int32_t> row_ids(ids);
    const Tensor row_ids_tensor(row_ids.p, DType::I32, {R});
    WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(R, infernix::ops::kScreenedHeadMaxColumns));
    const infernix::ops::ScreenedHeadPolicy policy{};

    const auto run = [&](const Tensor& x, std::int32_t ranks, bool mapped, const infernix::ops::ScreenedHeadPolicy& p,
                         std::vector<std::int32_t>& rows_out, std::vector<float>& logprobs_out, std::vector<std::int32_t>& tokens_out) {
        const std::int32_t T = x.ne[1];
        DeviceArray<std::int32_t> rows(static_cast<std::size_t>(ranks) * T), tokens(static_cast<std::size_t>(T));
        DeviceArray<float> logprobs(static_cast<std::size_t>(ranks) * T);
        Tensor r(rows.p, DType::I32, {ranks, T}), l(logprobs.p, DType::FP32, {ranks, T});
        Tensor tk = mapped ? Tensor(tokens.p, DType::I32, {T}) : Tensor{};
        infernix::ops::screened_head_top(x, head, copy, R, p, r, l, mapped ? row_ids_tensor : Tensor{}, tk, work, nullptr);
        cuda(cudaDeviceSynchronize(), "screened_head_top");
        rows_out     = rows.host();
        logprobs_out = logprobs.host();
        tokens_out   = mapped ? tokens.host() : std::vector<std::int32_t>{};
    };

    // Each fixture column's FP64 screen scores, once. The screen's grid is the Op's own
    // (screened_head_screen_grid): the 1..8-column ring fits two co-resident CTAs per SM.
    std::vector<std::unique_ptr<ColumnScreen>> oracles(64);
    const auto oracle = [&](const std::vector<std::uint16_t>& xbits, int slot, std::int32_t t) -> const ColumnScreen& {
        auto& c = oracles[static_cast<std::size_t>(slot + t)];
        if (!c) { c = std::make_unique<ColumnScreen>(column_screen(screen, R, xbits.data() + static_cast<std::size_t>(t) * K)); }
        return *c;
    };

    // One call pair (four ranks, and one rank with tokens) over the first T columns. A rank that is not the
    // exact head's is a miss; the contract allows only misses the selection policy explains (the exact row
    // outside P_t), so `unexplained` must stay 0, and the counts of the others are reported.
    struct TopStats {
        int columns = 0, differs = 0, rank_differs = 0, unexplained = 0;
        double worst_difference = 0.0, worst_normalizer = 0.0;
    };
    const auto check_columns = [&](const std::vector<std::uint16_t>& xbits, int slot, std::int32_t T,
                                   const infernix::ops::ScreenedHeadPolicy& p) {
        TopStats stats;
        DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(xbits.begin(), xbits.begin() + static_cast<std::ptrdiff_t>(K) * T));
        const Tensor x(dx.p, DType::BF16, {K, T});
        const auto exact = exact_logits(x, &head, nullptr, R);
        std::vector<std::int32_t> rows4, rows1, unused, tokens;
        std::vector<float> logprobs4, logprobs1;
        run(x, 4, false, p, rows4, logprobs4, unused);
        run(x, 1, true, p, rows1, logprobs1, tokens);
        for (std::int32_t t = 0; t < T; ++t) {
            const auto top = top_rows(exact, R, t, R, 4);
            ++stats.columns;
            stats.differs += rows1[t] != top[0] || tokens[t] != ids[top[0]];
            for (int j = 0; j < 4; ++j) { stats.rank_differs += rows4[t * 4 + j] != top[j]; }
            // Every exact top row the Op left out (of its four ranks, or its one) must be one P_t excludes.
            const auto returned = [&](int row, int ranks, const std::vector<std::int32_t>& out) {
                return std::find(out.begin() + t * ranks, out.begin() + (t + 1) * ranks, row) != out.begin() + (t + 1) * ranks;
            };
            for (int j = 0; j < 4; ++j) {
                const bool missing = !returned(top[j], 4, rows4) || (j == 0 && rows1[t] != top[0]);
                if (missing && !selection_excludes(oracle(xbits, slot, t), top[j], screen_grid_for(R, T), p)) { ++stats.unexplained; }
            }
            // Rows the screen returned carry exact logits: their rank differences are the exact BF16
            // differences, whichever rows they are; the normalizer is an approximation.
            const auto at = [&](int row) { return bf16_round(exact[static_cast<std::size_t>(t) * R + row]); };
            const double exact_normalizer = log_normalizer(exact, R, t, R);
            stats.worst_normalizer = std::max(stats.worst_normalizer, std::fabs((at(rows1[t]) - logprobs1[t]) - exact_normalizer));
            for (int j = 1; j < 4; ++j) {
                const double d = std::fabs(static_cast<double>(logprobs4[t * 4 + j] - logprobs4[t * 4]) -
                                           (static_cast<double>(at(rows4[t * 4 + j])) - at(rows4[t * 4])));
                stats.worst_difference = std::max(stats.worst_difference, d / std::max(1.0, std::fabs(exact_normalizer)));
            }
        }
        return stats;
    };
    const auto columns = make_columns(dequantized, R, 16, seed + 5, false);
    const auto flat    = make_columns(dequantized, R, 16, seed + 6, true);
    TopStats total;
    for (const std::int32_t T : {1, 3, 8, 16}) {
        const TopStats s = check_columns(columns, 0, T, policy);
        total.columns += s.columns;
        total.differs += s.differs;
        total.rank_differs += s.rank_differs;
        total.unexplained += s.unexplained;
        total.worst_difference = std::max(total.worst_difference, s.worst_difference);
        total.worst_normalizer = std::max(total.worst_normalizer, s.worst_normalizer);
    }
    // Ranks 2-4 of these columns are often background rows within a nat of dozens of others, which a 2-bit
    // screen (residual about 0.8 nats) cannot order: their misses are reported, and only an exact row the
    // selection admits must come back.
    std::cout << "top form: the draft differs from the exact argmax in " << total.differs << " of " << total.columns
              << " structured columns, " << total.rank_differs << " of " << 4 * total.columns
              << " ranks differ (" << total.unexplained << " not explained by the selection); rank differences worst "
              << total.worst_difference << " (relative); normalizer worst " << total.worst_normalizer << " nats\n";
    check(total.differs <= 1, "top form: the draft equals the exact head's argmax (and its token) on the structured columns");
    check(total.unexplained == 0, "top form: every exact top row the selection admits is among the ranks");
    check(total.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: rank differences are the exact BF16 differences");
    check(total.worst_normalizer <= 0.25, "top form: the normalizer approximates the exact log-normalizer");
    const TopStats flat_stats = check_columns(flat, 16, 16, policy);
    std::cout << "top form, flat columns: " << flat_stats.differs << " of 16 drafts and " << flat_stats.rank_differs
              << " of 64 ranks differ (" << flat_stats.unexplained << " not explained), normalizer worst "
              << flat_stats.worst_normalizer << " nats\n";
    check(flat_stats.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: flat columns' rank differences are exact");
    check(flat_stats.unexplained == 0, "top form: flat columns' admitted exact top rows are among the ranks");
    check(flat_stats.worst_normalizer <= 0.25, "top form: flat columns' normalizer approximates the exact log-normalizer");
    {
        const auto wide_top = make_columns(dequantized, R, 32, seed + 7, false);
        TopStats wide_total;
        for (const std::int32_t T : {24, 32}) {
            const TopStats s = check_columns(wide_top, 32, T, policy);
            wide_total.columns += s.columns;
            wide_total.differs += s.differs;
            wide_total.rank_differs += s.rank_differs;
            wide_total.unexplained += s.unexplained;
            wide_total.worst_difference = std::max(wide_total.worst_difference, s.worst_difference);
            wide_total.worst_normalizer = std::max(wide_total.worst_normalizer, s.worst_normalizer);
        }
        std::cout << "top form, wide T=24,32: " << wide_total.differs << " of " << wide_total.columns
                  << " drafts differ (" << wide_total.unexplained << " not explained), normalizer worst "
                  << wide_total.worst_normalizer << " nats\n";
        check(wide_total.differs <= 2, "top form: wide draft equals the exact head's argmax on structured columns");
        check(wide_total.unexplained == 0, "top form: wide admitted exact top rows are among the ranks");
        check(wide_total.worst_difference <= 4.0 * std::ldexp(1.0, -23),
              "top form: wide rank differences are exact");
        check(wide_total.worst_normalizer <= 0.25, "top form: wide normalizer approximates the exact log-normalizer");
    }
    // The radix paths: margin 0 with four ranks (one row within the margin, four required), and a margin
    // admitting every row (more than `rescored`: the 64 best screen scores). Margin 0 rescores only the
    // screen's four best, so the exact top row is required only where the screen ranks it there.
    const TopStats narrow = check_columns(columns, 0, 8, {.margin = 0.0F, .rescored = 64});
    const TopStats capped = check_columns(columns, 0, 8, {.margin = 1000.0F, .rescored = 64});
    std::cout << "top form, margin 0: " << narrow.differs << " of 8 drafts differ; margin 1000: " << capped.differs
              << " drafts and " << capped.rank_differs << " ranks differ (" << narrow.unexplained << " and "
              << capped.unexplained << " not explained)\n";
    check(narrow.worst_difference <= 4.0 * std::ldexp(1.0, -23), "top form: margin 0 returns exact rank differences");
    check(narrow.unexplained == 0 && capped.unexplained == 0,
          "top form: the radix selections keep every admitted exact top row among the ranks");
    // Column invariance, determinism and graph replay of the 8-column top form.
    {
        DeviceArray<std::uint16_t> dx(std::vector<std::uint16_t>(columns.begin(), columns.begin() + static_cast<std::ptrdiff_t>(K) * 8));
        std::vector<std::int32_t> rows8, rows1, tokens8, tokens1;
        std::vector<float> lp8, lp1;
        run(Tensor(dx.p, DType::BF16, {K, 8}), 4, true, policy, rows8, lp8, tokens8);
        run(Tensor(dx.p, DType::BF16, {K, 1}), 4, true, policy, rows1, lp1, tokens1);
        check(std::equal(rows1.begin(), rows1.end(), rows8.begin()) &&
                  std::memcmp(lp1.data(), lp8.data(), 4 * sizeof(float)) == 0 && tokens1[0] == tokens8[0],
              "top form: a column's ranks do not depend on the call's width");
        std::vector<std::int32_t> again_rows, again_tokens;
        std::vector<float> again_lp;
        run(Tensor(dx.p, DType::BF16, {K, 8}), 4, true, policy, again_rows, again_lp, again_tokens);
        check(again_rows == rows8 && again_lp == lp8 && again_tokens == tokens8, "top form: a repeated call gives the same bits");
        cudaStream_t stream = nullptr;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        DeviceArray<std::int32_t> rows(32), tokens(8);
        DeviceArray<float> logprobs(32);
        Tensor r(rows.p, DType::I32, {4, 8}), l(logprobs.p, DType::FP32, {4, 8}), tk(tokens.p, DType::I32, {8});
        cudaGraph_t graph      = nullptr;
        cudaGraphExec_t replay = nullptr;
        cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        infernix::ops::screened_head_top(Tensor(dx.p, DType::BF16, {K, 8}), head, copy, R, policy, r, l, row_ids_tensor, tk,
                                         work, stream);
        cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda(cudaGraphInstantiate(&replay, graph, 0), "instantiate");
        for (int i = 0; i < 2; ++i) {
            cuda(cudaGraphLaunch(replay, stream), "replay");
            cuda(cudaStreamSynchronize(stream), "replay sync");
            check(rows.host() == rows8 && logprobs.host() == lp8 && tokens.host() == tokens8,
                  "top form: CUDA Graph replay gives the eager bits");
        }
        cudaGraphExecDestroy(replay);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        {
            const Tensor x8(dx.p, DType::BF16, {K, 8});
            const auto exact8 = exact_logits(x8, &head, nullptr, R);
            // When margin admits >= 16 candidates (so P_t has fixed cap 64 for both ranks=4 and
            // ranks=16), kTailExcludedRanks=4 keeps the top-4 rows, variance v_t, and logprobs bit-identical.
            const infernix::ops::ScreenedHeadPolicy wide_policy{.margin = 1000.0F, .rescored = 64};
            std::vector<std::int32_t> rows4_w, rows16_w, tok4_w, tok16_w;
            std::vector<float> lp4_w, lp16_w;
            run(x8, 4, true, wide_policy, rows4_w, lp4_w, tok4_w);
            run(x8, 16, true, wide_policy, rows16_w, lp16_w, tok16_w);
            check(tok16_w == tok4_w, "top form: wide policy ranks=16 returns the same top tokens as ranks=4");
            for (std::int32_t t = 0; t < 8; ++t) {
                for (int j = 0; j < 4; ++j) {
                    check(rows16_w[t * 16 + j] == rows4_w[t * 4 + j] &&
                              std::memcmp(&lp16_w[t * 16 + j], &lp4_w[t * 4 + j], sizeof(float)) == 0,
                          "top form: wide policy ranks=16 top-4 rows and logprobs are bit-identical to ranks=4");
                }
            }
            // Under default policy, ranks=16 selects max(within, 16) candidates: verify unique valid
            // rows, exact BF16 logit descending order, exact rank differences, and admitted exact top-16.
            std::vector<std::int32_t> rows16, tokens16;
            std::vector<float> lp16;
            run(x8, 16, true, policy, rows16, lp16, tokens16);
            double worst_diff16 = 0.0;
            for (std::int32_t t = 0; t < 8; ++t) {
                const auto at = [&](int row) { return bf16_round(exact8[static_cast<std::size_t>(t) * R + row]); };
                const double exact_normalizer = log_normalizer(exact8, R, t, R);
                const auto top16              = top_rows(exact8, R, t, R, 16);
                std::vector<std::int32_t> seen(rows16.begin() + t * 16, rows16.begin() + (t + 1) * 16);
                std::sort(seen.begin(), seen.end());
                check(seen.front() >= 0 && seen.back() < R && std::adjacent_find(seen.begin(), seen.end()) == seen.end(),
                      "top form: ranks=16 rows are unique and in range");
                for (int j = 0; j < 16; ++j) {
                    const bool in_out = std::binary_search(seen.begin(), seen.end(), top16[j]);
                    if (!in_out) {
                        check(selection_excludes(oracle(columns, 0, t), top16[j], screen_grid_for(R, 8), policy),
                              "top form: every exact top-16 row admitted by policy appears in ranks=16");
                    }
                }
                for (int j = 1; j < 16; ++j) {
                    const std::int32_t prev_row = rows16[t * 16 + j - 1];
                    const std::int32_t cur_row  = rows16[t * 16 + j];
                    const float vp              = at(prev_row);
                    const float vc              = at(cur_row);
                    check(vp > vc || (vp == vc && prev_row < cur_row),
                          "top form: ranks=16 rows are ordered by exact BF16 logit descending");
                    const double d = std::fabs(static_cast<double>(lp16[t * 16 + j] - lp16[t * 16]) -
                                               (static_cast<double>(vc) - at(rows16[t * 16])));
                    worst_diff16   = std::max(worst_diff16, d / std::max(1.0, std::fabs(exact_normalizer)));
                }
            }
            check(worst_diff16 <= 4.0 * std::ldexp(1.0, -23),
                  "top form: ranks=16 rank differences match exact BF16 differences");
        }
        // Informational: one draft step's head (T = 1) against the exact proposal head's projection.
        DeviceArray<float> out(static_cast<std::size_t>(R));
        Tensor logits(out.p, DType::FP32, {R, 1});
        Tensor r1(rows.p, DType::I32, {1, 1}), l1(logprobs.p, DType::FP32, {1, 1}), t1(tokens.p, DType::I32, {1});
        const Tensor x1(dx.p, DType::BF16, {K, 1});
        const double screened = time_us([&] { infernix::ops::screened_head_top(x1, head, copy, R, policy, r1, l1, row_ids_tensor, t1, work, nullptr); });
        const double exact    = time_us([&] { infernix::ops::projection_fp32(x1, head, logits, nullptr); });
        std::cout << "top form T=1: screened " << screened << " us, exact head's projection alone " << exact << " us\n";
        // Prefix scan (`valid_rows < R`): scanning only the first 4096 rows must never touch or
        // return rows >= 4096 and must match exact BF16 ordering and token mapping over [0, 4096).
        {
            constexpr std::int32_t kPrefixRows = 4096;
            DeviceArray<std::uint16_t> pdx(
                std::vector<std::uint16_t>(columns.begin(), columns.begin() + static_cast<std::ptrdiff_t>(K) * 4));
            const Tensor x4(pdx.p, DType::BF16, {K, 4});
            const auto exact4 = exact_logits(x4, &head, nullptr, R);
            DeviceArray<std::int32_t> pr(16), pr1(4), pt(4);
            DeviceArray<float> plp(16), plp1(4);
            Tensor pr_t(pr.p, DType::I32, {4, 4}), plp_t(plp.p, DType::FP32, {4, 4});
            Tensor pr1_t(pr1.p, DType::I32, {1, 4}), plp1_t(plp1.p, DType::FP32, {1, 4}), pt_t(pt.p, DType::I32, {4});
            Tensor unmapped;
            infernix::ops::screened_head_top(x4, head, copy, kPrefixRows, policy, pr_t, plp_t, unmapped, unmapped,
                                             work, nullptr);
            infernix::ops::screened_head_top(x4, head, copy, kPrefixRows, policy, pr1_t, plp1_t, row_ids_tensor, pt_t,
                                             work, nullptr);
            cuda(cudaDeviceSynchronize(), "prefix sync");
            const std::vector<std::int32_t> p_rows   = pr.host();
            const std::vector<std::int32_t> p_rows1  = pr1.host();
            const std::vector<std::int32_t> p_tokens = pt.host();
            const ColumnScreen prefix_oracle0        = column_screen(screen, kPrefixRows, columns.data());
            for (std::int32_t idx = 0; idx < 16; ++idx) {
                check(p_rows[idx] >= 0 && p_rows[idx] < kPrefixRows,
                      "top form prefix: returned row stays strictly within [0, valid_rows)");
            }
            for (std::int32_t t = 0; t < 4; ++t) {
                check(p_rows1[t] == p_rows[t * 4] && p_tokens[t] == ids[p_rows1[t]],
                      "top form prefix: rank-1 row and token mapping match");
                for (int j = 1; j < 4; ++j) {
                    const float vp = bf16_round(exact4[static_cast<std::size_t>(t) * R + p_rows[t * 4 + j - 1]]);
                    const float vc = bf16_round(exact4[static_cast<std::size_t>(t) * R + p_rows[t * 4 + j]]);
                    check(vp > vc || (vp == vc && p_rows[t * 4 + j - 1] < p_rows[t * 4 + j]),
                          "top form prefix: returned rows are ordered by exact BF16 logit descending");
                }
            }
            const auto top4_0 = top_rows(exact4, R, 0, kPrefixRows, 4);
            for (int j = 0; j < 4; ++j) {
                const bool in4 = std::find(p_rows.begin(), p_rows.begin() + 4, top4_0[j]) != p_rows.begin() + 4;
                if (!in4) {
                    check(selection_excludes(prefix_oracle0, top4_0[j], screen_grid_for(kPrefixRows, 4), policy),
                          "top form prefix: admitted exact top-4 row within [0, 4096) appears");
                }
            }
        }
    }
}

} // namespace

INFERNIX_OP_TEST(screened_head) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        top_case(101);
        {
            // The FP4-Local / FP8 LM head: BF16 rows.
            LogitsHead head;
            head.label = "BF16 head";
            head.rows  = 248320;
            head.valid = 248077;
            const auto bits = make_head(head.rows, 202);
            head.values.resize(bits.size());
            parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) { head.values[i] = qw::bf16_to_f32(bits[i]); }
            });
            head.screen        = pack_q2(head.values, head.rows);
            head.screen_device = std::make_unique<DeviceMatrix>(head.screen);
            head.screen_weight = row_split(QType::Q2_G64_FP16, head.rows, *head.screen_device);
            head.bf16_rows     = std::make_unique<DeviceArray<std::uint16_t>>(bits);
            head.bf16_tensor   = Tensor(head.bf16_rows->p, DType::BF16, {K, head.rows});
            logits_case(head, 303);
            compact_case(head, 309);
        }
        {
            // Recipe B / C's 8-bit LM head; the screen fits its represented values.
            LogitsHead head;
            head.label = "Q8 head";
            head.rows  = 248320;
            head.valid = 248077;
            const auto bits = make_head(head.rows, 404);
            std::vector<float> values(bits.size());
            parallel_for(bits.size(), [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) { values[i] = qw::bf16_to_f32(bits[i]); }
            });
            head.q8 = pack_grouped(values, head.rows, 8);
            head.values.resize(values.size());
            parallel_for(static_cast<std::size_t>(head.rows), [&](std::size_t b, std::size_t e) {
                for (std::size_t r = b; r < e; ++r) {
                    for (int k = 0; k < K; ++k) { head.values[r * K + k] = static_cast<float>(exact_weight(head.q8, 8, r, k)); }
                }
            });
            head.screen        = pack_q2(head.values, head.rows);
            head.screen_device = std::make_unique<DeviceMatrix>(head.screen);
            head.screen_weight = row_split(QType::Q2_G64_FP16, head.rows, *head.screen_device);
            head.q8_device     = std::make_unique<DeviceMatrix>(head.q8);
            head.q8_weight     = row_split(QType::Q8_G32_FP16, head.rows, *head.q8_device);
            logits_case(head, 505);
            compact_case(head, 509);
        }
        {
            // Qwen4-35B-A3B H = 2048 logits + compact verification against projection_fp32.
            constexpr int kH2048 = 2048, kRows2048 = 4096, kValid2048 = 4000;
            const auto q8_p = infernix::test::quantized_weight::make_patterned_weight(
                QType::Q8_G32_FP16, kRows2048, kH2048, 601U);
            const auto q2_p = infernix::test::quantized_weight::make_patterned_weight(
                QType::Q2_G64_FP16, kRows2048, kH2048, 607U);
            DeviceArray<std::uint8_t> d_q8(q8_p.payload), d_q2(q2_p.payload);
            const Weight w_q8 = q8_p.device_weight(d_q8.p);
            const Weight w_q2 = q2_p.device_weight(d_q2.p);
            const infernix::ops::ScreenedHeadPolicy policy{.margin = 1000.0F, .rescored = 64};
            WorkspaceArena work(infernix::ops::screened_head_workspace_bytes(kRows2048, 4));
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(kH2048) * 4);
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = bf16_bits(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.1F);
            }
            DeviceArray<std::uint16_t> dx(hx);
            const Tensor x(dx.p, DType::BF16, {kH2048, 4});
            const auto exact = exact_logits(x, &w_q8, nullptr, kRows2048);

            DeviceArray<float> d_logits(static_cast<std::size_t>(kRows2048) * 4);
            Tensor logits(d_logits.p, DType::FP32, {kRows2048, 4});
            infernix::ops::screened_head_logits(x, Tensor{}, w_q8, w_q2, kValid2048, policy, logits, work, nullptr);

            DeviceArray<std::int32_t> d_ids(static_cast<std::size_t>(policy.rescored) * 4), d_cnt(4);
            DeviceArray<float> d_clog(static_cast<std::size_t>(policy.rescored) * 4);
            Tensor t_ids(d_ids.p, DType::I32, {policy.rescored, 4});
            Tensor t_clog(d_clog.p, DType::FP32, {policy.rescored, 4});
            Tensor t_cnt(d_cnt.p, DType::I32, {4});
            infernix::ops::screened_head_compact(x, Tensor{}, w_q8, w_q2, kValid2048, policy, t_ids, t_clog, t_cnt,
                                                 work, nullptr);
            cuda(cudaDeviceSynchronize(), "screened_head H=2048");
            const auto got_l = d_logits.host(), got_c = d_clog.host();
            const auto got_id = d_ids.host(), got_cnt = d_cnt.host();
            for (int c = 0; c < 4; ++c) {
                long rescored = 0;
                for (int r = 0; r < kRows2048; ++r) {
                    rescored += std::memcmp(&got_l[static_cast<std::size_t>(c) * kRows2048 + r],
                                            &exact[static_cast<std::size_t>(c) * kRows2048 + r], 4) == 0;
                }
                check(rescored == policy.rescored, "H=2048 logits rescored exactly 64 rows");
                check(got_cnt[c] == policy.rescored, "H=2048 compact count equals rescored");
                for (int i = 0; i < got_cnt[c]; ++i) {
                    const std::size_t off = static_cast<std::size_t>(c) * policy.rescored + i;
                    const float a = got_c[off];
                    const float b = exact[static_cast<std::size_t>(c) * kRows2048 + got_id[off]];
                    check(std::memcmp(&a, &b, 4) == 0, "H=2048 compact rescored logit equals exact head");
                }
            }
            // Verify screened_head_screen_grid supports hidden=2048 across column buckets and rejects unsupported hidden.
            for (const int col : {1, 8, 16, 24, 32}) {
                const int g = infernix::ops::screened_head_screen_grid(kRows2048, col, kH2048);
                check(g > 0 && g <= kRows2048 / 16, "screened_head_screen_grid(H=2048) positive and bounded");
            }
            bool bad_hidden_threw = false;
            try {
                (void)infernix::ops::screened_head_screen_grid(kRows2048, 1, 1024);
            } catch (const std::invalid_argument&) { bad_hidden_threw = true; }
            check(bad_hidden_threw, "screened_head_screen_grid rejects unsupported hidden");

            // Counters & exact-argmax audit: cap-dominated compact call, margin-dominated logits call, and top call.
            DeviceArray<float> d_exact(exact);
            DeviceArray<infernix::ops::ScreenedHeadCounters> d_stats(1);
            const auto zero_stats = [&] {
                cuda(cudaMemset(d_stats.p, 0, sizeof(infernix::ops::ScreenedHeadCounters)), "memset stats");
            };
            const auto exact_argmax = [&](const std::vector<float>& e_vals, int col, bool bf16_cmp) {
                int best_r   = 0;
                float best_v = -INFINITY;
                for (int r = 0; r < kValid2048; ++r) {
                    float v = e_vals[static_cast<std::size_t>(col) * kRows2048 + r];
                    if (bf16_cmp) { v = bf16_round(v); }
                    if (v > best_v) {
                        best_v = v;
                        best_r = r;
                    }
                }
                return best_r;
            };

            {
                zero_stats();
                infernix::ops::ScreenedHeadPolicy cap_policy{
                    .margin = 1000.0F, .rescored = 32, .counters = d_stats.p, .audit_exact_logits = d_exact.p};
                DeviceArray<std::int32_t> c_ids(static_cast<std::size_t>(cap_policy.rescored) * 4), c_cnt(4);
                DeviceArray<float> c_log(static_cast<std::size_t>(cap_policy.rescored) * 4);
                Tensor tc_ids(c_ids.p, DType::I32, {cap_policy.rescored, 4});
                Tensor tc_log(c_log.p, DType::FP32, {cap_policy.rescored, 4});
                Tensor tc_cnt(c_cnt.p, DType::I32, {4});
                infernix::ops::screened_head_compact(x, Tensor{}, w_q8, w_q2, kValid2048, cap_policy, tc_ids, tc_log,
                                                     tc_cnt, work, nullptr);
                cuda(cudaDeviceSynchronize(), "screened_head compact cap counters");
                const auto stats      = d_stats.host().front();
                const auto ids_h      = c_ids.host();
                const auto logs_h     = c_log.host();
                const auto cnts_h     = c_cnt.host();
                unsigned long long host_misses = 0, host_top1 = 0;
                for (int col = 0; col < 4; ++col) {
                    const int exp_r = exact_argmax(exact, col, false);
                    bool found      = false;
                    int srv_r       = 0;
                    float srv_v     = -INFINITY;
                    for (int i = 0; i < cnts_h[col]; ++i) {
                        const std::size_t off = static_cast<std::size_t>(col) * cap_policy.rescored + i;
                        const int r           = ids_h[off];
                        const float v         = logs_h[off];
                        if (r == exp_r) { found = true; }
                        if (v > srv_v || (v == srv_v && r < srv_r)) {
                            srv_v = v;
                            srv_r = r;
                        }
                    }
                    if (!found) { ++host_misses; }
                    if (srv_r != exp_r) { ++host_top1; }
                }
                check(stats.columns == 4 && stats.audited_columns == 4, "compact counters tracked 4 columns");
                check(stats.rescored == 4ULL * 32ULL && stats.margin_dropped == 0 && stats.cap_dropped > 0 &&
                          stats.list_candidates == stats.rescored + stats.margin_dropped + stats.cap_dropped,
                      "compact cap-dominated counters satisfy list_candidates == rescored + margin_dropped + cap_dropped");
                check(stats.candidate_misses == host_misses && stats.top1_mismatches == host_top1,
                      "compact audit matches exact FP32 candidate_misses and top1_mismatches");
            }
            {
                zero_stats();
                infernix::ops::ScreenedHeadPolicy margin_policy{
                    .margin = 0.0F, .rescored = 64, .counters = d_stats.p, .audit_exact_logits = d_exact.p};
                infernix::ops::screened_head_logits(x, Tensor{}, w_q8, w_q2, kValid2048, margin_policy, logits, work,
                                                    nullptr);
                cuda(cudaDeviceSynchronize(), "screened_head logits margin counters");
                const auto stats = d_stats.host().front();
                const auto l_h   = d_logits.host();
                unsigned long long host_top1 = 0;
                for (int col = 0; col < 4; ++col) {
                    const int exp_r = exact_argmax(exact, col, true);
                    const int srv_r = exact_argmax(l_h, col, true);
                    if (srv_r != exp_r) { ++host_top1; }
                }
                check(stats.columns == 4 && stats.audited_columns == 4, "logits margin counters tracked 4 columns");
                check(stats.cap_dropped == 0 && stats.margin_dropped > 0 && stats.rescored >= 4 &&
                          stats.list_candidates == stats.rescored + stats.margin_dropped + stats.cap_dropped,
                      "logits margin-dominated counters satisfy conservation identity");
                check(stats.top1_mismatches == host_top1, "logits audit matches BF16 top1_mismatches");
            }
            {
                zero_stats();
                const auto q4_p = infernix::test::quantized_weight::make_patterned_weight(
                    QType::Q4_G64_FP16, kRows2048, kH2048, 613U);
                DeviceArray<std::uint8_t> d_q4(q4_p.payload);
                const Weight w_q4    = q4_p.device_weight(d_q4.p);
                const auto exact_q4  = exact_logits(x, &w_q4, nullptr, kRows2048);
                DeviceArray<float> d_exact_q4(exact_q4);
                infernix::ops::ScreenedHeadPolicy top_policy{
                    .margin = 5.0F, .rescored = 32, .counters = d_stats.p, .audit_exact_logits = d_exact_q4.p};
                DeviceArray<std::int32_t> top_rows(4 * 4);
                DeviceArray<float> top_lps(4 * 4);
                Tensor t_rows(top_rows.p, DType::I32, {4, 4});
                Tensor t_lps(top_lps.p, DType::FP32, {4, 4});
                Tensor empty;
                infernix::ops::screened_head_top(x, w_q4, w_q2, kValid2048, top_policy, t_rows, t_lps, empty, empty,
                                                 work, nullptr);
                cuda(cudaDeviceSynchronize(), "screened_head top counters");
                const auto stats  = d_stats.host().front();
                const auto rows_h = top_rows.host();
                unsigned long long host_top1 = 0;
                for (int col = 0; col < 4; ++col) {
                    if (rows_h[static_cast<std::size_t>(col) * 4] != exact_argmax(exact_q4, col, true)) { ++host_top1; }
                }
                check(stats.columns == 4 && stats.audited_columns == 4 &&
                          stats.list_candidates == stats.rescored + stats.margin_dropped + stats.cap_dropped,
                      "top counters satisfy conservation identity");
                check(stats.candidate_misses == host_top1 && stats.top1_mismatches == host_top1,
                      "top audit matches exact Q4 BF16 top-1 mismatches");
            }
            // Tiered 3-bit hot + 1-bit cold Hadamard-32 + exact Top-128 rescore (both BF16 and Q8_G32_FP16 heads, H=2048).
            {
                constexpr std::int32_t kCap = 256;
                std::vector<float> sw_f32(static_cast<std::size_t>(kRows2048) * kH2048);
                std::vector<std::uint16_t> sw_bf16(sw_f32.size());
                std::uint32_t st = 12345U;
                for (std::size_t i = 0; i < sw_f32.size(); ++i) {
                    st            = st * 1664525U + 1013904223U;
                    const float f = (static_cast<float>(st >> 8) * (1.0F / 16777216.0F) - 0.5F) * 0.1F;
                    sw_f32[i]     = f;
                    sw_bf16[i]    = bf16_bits(f);
                }
                const int spikes[4] = {42, 3000, 999, 3999}; // 2 hot (<1024), 2 cold (>=1024)
                for (int col = 0; col < 4; ++col) {
                    for (int k = 0; k < kH2048; ++k) {
                        const std::uint16_t b = hx[static_cast<std::size_t>(col) * kH2048 + k];
                        sw_bf16[static_cast<std::size_t>(spikes[col]) * kH2048 + k] = b;
                        // Unpack BF16 to float for Q8 packing.
                        std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
                        float fv = 0.0F;
                        std::memcpy(&fv, &bits, sizeof(float));
                        sw_f32[static_cast<std::size_t>(spikes[col]) * kH2048 + k] = fv;
                    }
                }
                DeviceArray<std::int32_t> t_ids_buf(kCap * 4);
                DeviceArray<float> t_log_buf(kCap * 4);
                DeviceArray<std::int32_t> t_cnt_buf(4);
                Tensor t_ids(t_ids_buf.p, DType::I32, {kCap, 4});
                Tensor t_log(t_log_buf.p, DType::FP32, {kCap, 4});
                Tensor t_cnt(t_cnt_buf.p, DType::I32, {4});
                WorkspaceArena t_work(infernix::ops::tiered_lm_head_workspace_bytes(4));

                // 1. BF16 exact head:
                DeviceArray<std::uint16_t> d_sw_bf16(sw_bf16);
                Tensor s_bf16_head(d_sw_bf16.p, DType::BF16, {kH2048, kRows2048});
                const auto exact_sp_bf16 = exact_logits(x, nullptr, &s_bf16_head, kRows2048);
                const auto t_bf16 =
                    infernix::ops::build_tiered_lm_head(s_bf16_head, Weight{}, kValid2048, nullptr, 1024);
                check(t_bf16.valid() && t_bf16.hot_rows == 1024 && t_bf16.cold_rows > 0, "tiered BF16 head built");
                infernix::ops::ScreenedHeadPolicy tiered_all{
                    .margin = 1000.0F, .rescored = infernix::ops::kTieredLmHeadTopK};
                infernix::ops::tiered_lm_head_compact(x, s_bf16_head, Weight{}, t_bf16, tiered_all, t_ids, t_log,
                                                      t_cnt, t_work, nullptr);
                cuda(cudaDeviceSynchronize(), "tiered BF16 compact");
                {
                    const auto hi = t_ids_buf.host();
                    const auto hl = t_log_buf.host();
                    const auto hc = t_cnt_buf.host();
                    for (int col = 0; col < 4; ++col) {
                        check(hc[col] == infernix::ops::kTieredLmHeadTopK, "tiered BF16 outputs 128 candidates");
                        float max_err = 0.0F, bv = -1e30F;
                        int bid = -1;
                        for (int j = 0; j < hc[col]; ++j) {
                            const int id  = hi[static_cast<std::size_t>(col) * kCap + j];
                            const float v = hl[static_cast<std::size_t>(col) * kCap + j];
                            max_err       = std::max(max_err, std::abs(v - exact_sp_bf16[static_cast<std::size_t>(col) * kRows2048 + id]));
                            if (v > bv) { bv = v; bid = id; }
                        }
                        check(max_err <= 2e-2F, "tiered BF16 rescored logits match exact BF16 oracle");
                        check(bid == spikes[col], "tiered BF16 recovers exact hot/cold argmax");
                    }
                }
                const auto check_tiered_policy = [&](const char* label, const std::vector<float>& exact_v,
                                                     const DeviceArray<float>& d_exact_v,
                                                     const infernix::ops::TieredLmHeadWeights& tw,
                                                     const Tensor& bf16_t, const Weight& q8_w,
                                                     infernix::ops::ScreenedHeadPolicy p, bool expect_cap_dom) {
                    zero_stats();
                    p.counters           = d_stats.p;
                    p.audit_exact_logits = d_exact_v.p;
                    infernix::ops::tiered_lm_head_compact(x, bf16_t, q8_w, tw, p, t_ids, t_log, t_cnt, t_work, nullptr);
                    cuda(cudaDeviceSynchronize(), label);
                    const auto stats  = d_stats.host().front();
                    const auto hi     = t_ids_buf.host();
                    const auto hl     = t_log_buf.host();
                    const auto hc     = t_cnt_buf.host();
                    unsigned long long host_misses = 0, host_top1 = 0, host_kept = 0;
                    for (int col = 0; col < 4; ++col) {
                        host_kept += static_cast<unsigned long long>(hc[col]);
                        check(hc[col] >= 1 && hc[col] <= p.rescored,
                              std::string(label) + " column count within [1, rescored]");
                        const int exp_r = exact_argmax(exact_v, col, false);
                        bool found      = false;
                        int srv_r       = 0;
                        float srv_v     = -INFINITY;
                        for (int j = 0; j < hc[col]; ++j) {
                            const std::size_t off = static_cast<std::size_t>(col) * kCap + j;
                            const int r           = hi[off];
                            const float v         = hl[off];
                            if (r == exp_r) { found = true; }
                            if (v > srv_v || (v == srv_v && r < srv_r)) {
                                srv_v = v;
                                srv_r = r;
                            }
                        }
                        if (!found) { ++host_misses; }
                        if (srv_r != exp_r) { ++host_top1; }
                    }
                    check(stats.columns == 4 && stats.audited_columns == 4,
                          std::string(label) + " tracked and audited 4 columns");
                    check(stats.rescored == host_kept, std::string(label) + " stats.rescored matches host kept sum");
                    check(stats.list_candidates == stats.rescored + stats.margin_dropped + stats.cap_dropped,
                          std::string(label) + " satisfies conservation identity");
                    if (expect_cap_dom) {
                        check(stats.rescored == 4ULL * static_cast<unsigned long long>(p.rescored) &&
                                  stats.margin_dropped == 0 && stats.cap_dropped > 0,
                              std::string(label) + " cap-dominated counters");
                    } else {
                        check(stats.cap_dropped == 0 && stats.margin_dropped > 0 &&
                                  stats.rescored < 4ULL * static_cast<unsigned long long>(p.rescored),
                              std::string(label) + " margin-dominated counters");
                    }
                    check(stats.candidate_misses == host_misses && stats.top1_mismatches == host_top1,
                          std::string(label) + " audit matches exact candidate_misses and top1_mismatches");
                };
                DeviceArray<float> d_exact_sp_bf16(exact_sp_bf16);
                check_tiered_policy("tiered BF16 cap policy", exact_sp_bf16, d_exact_sp_bf16, t_bf16, s_bf16_head,
                                    Weight{}, {.margin = 1000.0F, .rescored = 64}, true);
                check_tiered_policy("tiered BF16 margin policy", exact_sp_bf16, d_exact_sp_bf16, t_bf16, s_bf16_head,
                                    Weight{}, {.margin = 0.0F, .rescored = 128}, false);

                const auto check_tiered_radius_certificate =
                    [&](const char* label, const infernix::ops::TieredLmHeadWeights& tw,
                        const std::function<double(int, int)>& exact_w) {
                        check(tw.row_radius.bytes == static_cast<std::size_t>(tw.valid_rows) * sizeof(float),
                              std::string(label) + " row_radius buffer size == valid_rows * sizeof(float)");
                        std::vector<float> radii(static_cast<std::size_t>(tw.valid_rows));
                        cuda(cudaMemcpy(radii.data(), tw.row_radius.p, radii.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost),
                             "copy row_radius");

                        const auto decode_fp8_e4m3_host = [](std::uint8_t b) -> double {
                            const int exp  = (b >> 3) & 0xF;
                            const int mant = b & 0x7;
                            if (exp == 0) { return (static_cast<double>(mant) / 8.0) * std::ldexp(1.0, -6); }
                            return (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7);
                        };
                        const auto decode_u3_lm_host = [](std::uint32_t q) -> double {
                            const double a = (q & 1U) ? 0.75601 : 0.24509;
                            const double b = (q & 1U) ? 2.15195 : 1.34391;
                            const double w = (q & 2U) ? b : a;
                            return (q & 4U) ? -w : w;
                        };
                        const auto had32_host = [](std::vector<double>& v) {
                            const double inv_sqrt32 = 0.17677669529663688;
                            for (int g = 0; g < kH2048 / 32; ++g) {
                                double* p = v.data() + g * 32;
                                for (int s = 1; s < 32; s <<= 1) {
                                    for (int i = 0; i < 32; ++i) {
                                        if ((i & s) == 0) {
                                            const double a = p[i];
                                            const double b = p[i + s];
                                            p[i]           = a + b;
                                            p[i + s]       = a - b;
                                        }
                                    }
                                }
                                for (int i = 0; i < 32; ++i) { p[i] *= inv_sqrt32; }
                            }
                        };

                        std::vector<std::uint32_t> h_q3(tw.w_q3_hot.bytes / sizeof(std::uint32_t));
                        std::vector<std::uint32_t> h_s3(tw.w_s3_hot.bytes / sizeof(std::uint32_t));
                        std::vector<std::uint32_t> h_q1(tw.w_q1_cold.bytes / sizeof(std::uint32_t));
                        std::vector<std::uint16_t> h_rs1(tw.w_rs1_cold.bytes / sizeof(std::uint16_t));
                        if (!h_q3.empty()) {
                            cuda(cudaMemcpy(h_q3.data(), tw.w_q3_hot.p, tw.w_q3_hot.bytes, cudaMemcpyDeviceToHost),
                                 "copy q3");
                            cuda(cudaMemcpy(h_s3.data(), tw.w_s3_hot.p, tw.w_s3_hot.bytes, cudaMemcpyDeviceToHost),
                                 "copy s3");
                        }
                        if (!h_q1.empty()) {
                            cuda(cudaMemcpy(h_q1.data(), tw.w_q1_cold.p, tw.w_q1_cold.bytes, cudaMemcpyDeviceToHost),
                                 "copy q1");
                            cuda(cudaMemcpy(h_rs1.data(), tw.w_rs1_cold.p, tw.w_rs1_cold.bytes, cudaMemcpyDeviceToHost),
                                 "copy rs1");
                        }

                        std::vector<std::vector<double>> x_raw(4, std::vector<double>(kH2048));
                        std::vector<std::vector<double>> x_had(4, std::vector<double>(kH2048));
                        double x_norm[4] = {};
                        for (int col = 0; col < 4; ++col) {
                            double n2 = 0.0;
                            for (int k = 0; k < kH2048; ++k) {
                                const double xv = qw::bf16_to_f32(hx[static_cast<std::size_t>(col) * kH2048 + k]);
                                x_raw[col][k]   = xv;
                                x_had[col][k]   = xv;
                                n2 += xv * xv;
                            }
                            had32_host(x_had[col]);
                            x_norm[col] = std::sqrt(n2);
                        }

                        int bad_radii = 0;
                        int violations = 0;
                        std::vector<double> w_hat(kH2048);
                        for (int v = 0; v < tw.valid_rows; ++v) {
                            if (!std::isfinite(radii[v]) || radii[v] < 0.0F) {
                                ++bad_radii;
                                continue;
                            }
                            std::fill(w_hat.begin(), w_hat.end(), 0.0);
                            if (v < tw.hot_rows) {
                                const int n_blk    = v >> 5;
                                const int row_lane = v & 31;
                                for (int sg = 0; sg < 16; ++sg) {
                                    const std::size_t qb =
                                        (static_cast<std::size_t>(n_blk) * 16 + sg) * 96ULL + row_lane;
                                    const std::uint32_t q[12] = {
                                        h_q3[(qb + 0 * 32) * 4 + 0], h_q3[(qb + 0 * 32) * 4 + 1],
                                        h_q3[(qb + 0 * 32) * 4 + 2], h_q3[(qb + 0 * 32) * 4 + 3],
                                        h_q3[(qb + 1 * 32) * 4 + 0], h_q3[(qb + 1 * 32) * 4 + 1],
                                        h_q3[(qb + 1 * 32) * 4 + 2], h_q3[(qb + 1 * 32) * 4 + 3],
                                        h_q3[(qb + 2 * 32) * 4 + 0], h_q3[(qb + 2 * 32) * 4 + 1],
                                        h_q3[(qb + 2 * 32) * 4 + 2], h_q3[(qb + 2 * 32) * 4 + 3],
                                    };
                                    const std::uint32_t sp =
                                        h_s3[(static_cast<std::size_t>(n_blk) * 16 + sg) * 32 + row_lane];
                                    for (int g4 = 0; g4 < 4; ++g4) {
                                        const std::uint32_t u0 = q[g4 * 3 + 0];
                                        const std::uint32_t u1 = q[g4 * 3 + 1];
                                        const std::uint32_t u2 = q[g4 * 3 + 2];
                                        const std::uint8_t sfp8 =
                                            static_cast<std::uint8_t>((sp >> (8 * g4)) & 0xFFU);
                                        const double eff_s =
                                            decode_fp8_e4m3_host(sfp8) * static_cast<double>(tw.ws2_3b);
                                        const int gbase = (sg * 4 + g4) * 32;
                                        for (int j = 0; j < 10; ++j) {
                                            w_hat[gbase + j] =
                                                eff_s > 0.0 ? decode_u3_lm_host((u0 >> (3 * j)) & 7U) * eff_s : 0.0;
                                            w_hat[gbase + 10 + j] =
                                                eff_s > 0.0 ? decode_u3_lm_host((u1 >> (3 * j)) & 7U) * eff_s : 0.0;
                                            w_hat[gbase + 20 + j] =
                                                eff_s > 0.0 ? decode_u3_lm_host((u2 >> (3 * j)) & 7U) * eff_s : 0.0;
                                        }
                                        const std::uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4U);
                                        const std::uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4U);
                                        w_hat[gbase + 30] = eff_s > 0.0 ? decode_u3_lm_host(q30) * eff_s : 0.0;
                                        w_hat[gbase + 31] = eff_s > 0.0 ? decode_u3_lm_host(q31) * eff_s : 0.0;
                                    }
                                }
                            } else {
                                const int r        = v - tw.hot_rows;
                                const int n_blk    = r >> 5;
                                const int row_lane = r & 31;
                                const double rs    = qw::f16_to_f32(h_rs1[r]);
                                for (int sg = 0; sg < 16; ++sg) {
                                    const std::size_t qb =
                                        (static_cast<std::size_t>(n_blk) * 16 + sg) * 32ULL + row_lane;
                                    for (int g4 = 0; g4 < 4; ++g4) {
                                        const std::uint32_t wbit = h_q1[qb * 4 + g4];
                                        const int gbase          = (sg * 4 + g4) * 32;
                                        for (int lane = 0; lane < 32; ++lane) {
                                            w_hat[gbase + lane] = ((wbit >> lane) & 1U) ? -rs : rs;
                                        }
                                    }
                                }
                            }

                            for (int col = 0; col < 4; ++col) {
                                double dot_ex = 0.0;
                                double dot_ht = 0.0;
                                for (int k = 0; k < kH2048; ++k) {
                                    dot_ex += exact_w(v, k) * x_raw[col][k];
                                    dot_ht += w_hat[k] * x_had[col][k];
                                }
                                if (std::abs(dot_ex - dot_ht) > static_cast<double>(radii[v]) * x_norm[col]) {
                                    ++violations;
                                }
                            }
                            if (v == 42 || v == tw.hot_rows + 17) {
                                // Adversarial x = w_v - w_hat_v in physical space saturates Cauchy-Schwarz.
                                std::vector<double> w_hat_phys = w_hat;
                                had32_host(w_hat_phys);
                                double diff_norm2 = 0.0;
                                for (int k = 0; k < kH2048; ++k) {
                                    const double d = exact_w(v, k) - w_hat_phys[k];
                                    diff_norm2 += d * d;
                                }
                                const double diff_norm = std::sqrt(diff_norm2);
                                if (diff_norm > static_cast<double>(radii[v])) { ++violations; }
                            }
                        }
                        check(bad_radii == 0, std::string(label) + " all row_radius values finite and non-negative");
                        check(violations == 0,
                              std::string(label) + " Cauchy-Schwarz certificate holds across all valid rows");
                    };

                check_tiered_radius_certificate("tiered BF16 radius certificate", t_bf16, [&](int r, int k) -> double {
                    return qw::bf16_to_f32(sw_bf16[static_cast<std::size_t>(r) * kH2048 + k]);
                });

                // 2. Q8_G32_FP16 exact head:
                std::vector<std::int8_t> sq8_codes(static_cast<std::size_t>(kRows2048) * kH2048);
                std::vector<std::uint16_t> sq8_scales(static_cast<std::size_t>(kRows2048) * (kH2048 / 32));
                for (int r = 0; r < kRows2048; ++r) {
                    for (int g = 0; g < kH2048 / 32; ++g) {
                        float am = 0.0F;
                        for (int j = 0; j < 32; ++j) {
                            am = std::max(am, std::abs(sw_f32[static_cast<std::size_t>(r) * kH2048 + g * 32 + j]));
                        }
                        const float sc = am > 0.0F ? (am / 127.0F) : 1.0F;
                        const _Float16 hsc = static_cast<_Float16>(sc);
                        std::uint16_t hbits = 0;
                        std::memcpy(&hbits, &hsc, 2);
                        sq8_scales[static_cast<std::size_t>(r) * (kH2048 / 32) + g] = hbits;
                        const float eff_sc = static_cast<float>(hsc);
                        for (int j = 0; j < 32; ++j) {
                            const float v = sw_f32[static_cast<std::size_t>(r) * kH2048 + g * 32 + j];
                            const int q   = eff_sc > 0.0F ? std::clamp(static_cast<int>(std::lround(v / eff_sc)), -127, 127) : 0;
                            sq8_codes[static_cast<std::size_t>(r) * kH2048 + g * 32 + j] = static_cast<std::int8_t>(q);
                        }
                    }
                }
                DeviceArray<std::int8_t> d_sq8_c(sq8_codes);
                DeviceArray<std::uint16_t> d_sq8_s(sq8_scales);
                Weight sw_q8{};
                sw_q8.qtype           = QType::Q8_G32_FP16;
                sw_q8.layout          = QuantLayout::RowSplit;
                sw_q8.n               = kRows2048;
                sw_q8.k               = kH2048;
                sw_q8.padded_shape[0] = kRows2048;
                sw_q8.padded_shape[1] = kH2048;
                sw_q8.qdata           = d_sq8_c.p;
                sw_q8.scales          = d_sq8_s.p;
                const auto exact_sp_q8 = exact_logits(x, &sw_q8, nullptr, kRows2048);
                const auto t_q8 = infernix::ops::build_tiered_lm_head(Tensor{}, sw_q8, kValid2048, nullptr, 1024);
                check(t_q8.valid(), "tiered Q8 head built");
                infernix::ops::tiered_lm_head_compact(x, Tensor{}, sw_q8, t_q8, tiered_all, t_ids, t_log, t_cnt, t_work,
                                                      nullptr);
                cuda(cudaDeviceSynchronize(), "tiered Q8 compact");
                {
                    const auto hi = t_ids_buf.host();
                    const auto hl = t_log_buf.host();
                    const auto hc = t_cnt_buf.host();
                    for (int col = 0; col < 4; ++col) {
                        check(hc[col] == infernix::ops::kTieredLmHeadTopK, "tiered Q8 outputs 128 candidates");
                        float max_err = 0.0F, bv = -1e30F;
                        int bid = -1;
                        for (int j = 0; j < hc[col]; ++j) {
                            const int id  = hi[static_cast<std::size_t>(col) * kCap + j];
                            const float v = hl[static_cast<std::size_t>(col) * kCap + j];
                            max_err       = std::max(max_err, std::abs(v - exact_sp_q8[static_cast<std::size_t>(col) * kRows2048 + id]));
                            if (v > bv) { bv = v; bid = id; }
                        }
                        check(max_err <= 1e-3F, "tiered Q8 rescored logits match exact Q8 oracle");
                        check(bid == spikes[col], "tiered Q8 recovers exact hot/cold argmax");
                    }
                }
                DeviceArray<float> d_exact_sp_q8(exact_sp_q8);
                check_tiered_policy("tiered Q8 cap policy", exact_sp_q8, d_exact_sp_q8, t_q8, Tensor{}, sw_q8,
                                    {.margin = 1000.0F, .rescored = 64}, true);
                check_tiered_policy("tiered Q8 margin policy", exact_sp_q8, d_exact_sp_q8, t_q8, Tensor{}, sw_q8,
                                    {.margin = 0.0F, .rescored = 128}, false);
                check_tiered_radius_certificate("tiered Q8 radius certificate", t_q8, [&](int r, int k) -> double {
                    return static_cast<double>(sq8_codes[static_cast<std::size_t>(r) * kH2048 + k]) *
                           static_cast<double>(
                               qw::f16_to_f32(sq8_scales[static_cast<std::size_t>(r) * (kH2048 / 32) + k / 32]));
                });
            }
            {
                // Dedicated Top-16 ordering and lower-ID tie-break test for tiered_lm_head_topk
                // (sort_top16_from_compact_kernel) on both BF16 and Q8_G32_FP16 tiered heads.
                // Dense Gram-Schmidt orthogonal columns keep Had-32 spectra dense and cross-talk near zero.
                std::vector<std::uint16_t> hx_tk(static_cast<std::size_t>(kH2048) * 4);
                std::vector<std::vector<double>> basis(4, std::vector<double>(kH2048));
                std::uint32_t tk_st = 24680U;
                for (int col = 0; col < 4; ++col) {
                    for (int k = 0; k < kH2048; ++k) {
                        tk_st         = tk_st * 1664525U + 1013904223U;
                        basis[col][k] = (static_cast<double>(tk_st >> 8) * (1.0 / 16777216.0) - 0.5) * 2.0;
                    }
                    for (int prev = 0; prev < col; ++prev) {
                        double dot = 0.0, norm2 = 0.0;
                        for (int k = 0; k < kH2048; ++k) {
                            dot += basis[col][k] * basis[prev][k];
                            norm2 += basis[prev][k] * basis[prev][k];
                        }
                        const double proj = dot / norm2;
                        for (int k = 0; k < kH2048; ++k) { basis[col][k] -= proj * basis[prev][k]; }
                    }
                    double norm2 = 0.0;
                    for (int k = 0; k < kH2048; ++k) { norm2 += basis[col][k] * basis[col][k]; }
                    const double scale = std::sqrt(static_cast<double>(kH2048) * 0.25 / norm2);
                    for (int k = 0; k < kH2048; ++k) {
                        basis[col][k] *= scale;
                        hx_tk[static_cast<std::size_t>(col) * kH2048 + k] =
                            bf16_bits(static_cast<float>(basis[col][k]));
                    }
                }
                DeviceArray<std::uint16_t> dx_tk(hx_tk);
                const Tensor x_tk(dx_tk.p, DType::BF16, {kH2048, 4});

                std::vector<float> tk_f32(static_cast<std::size_t>(kRows2048) * kH2048);
                for (float& v : tk_f32) {
                    tk_st = tk_st * 1664525U + 1013904223U;
                    v     = (static_cast<float>(tk_st >> 8) * (1.0F / 16777216.0F) - 0.5F) * 0.1F;
                }
                const auto row_id = [](int block, int slot) { return block * 128 + 1 + slot * 7; };
                std::vector<std::uint8_t> used(kRows2048, 0);
                const auto plant_row = [&](int r, int col, float alpha, bool must_be_valid = true) {
                    if (must_be_valid) {
                        check(r >= 0 && r < kValid2048 && used[r] == 0, "unique valid planted row id");
                    } else {
                        check(r >= kValid2048 && r < kRows2048 && used[r] == 0, "unique invalid sentinel row id");
                    }
                    used[r] = 1;
                    for (int k = 0; k < kH2048; ++k) {
                        const std::uint32_t bits = static_cast<std::uint32_t>(
                            hx_tk[static_cast<std::size_t>(col) * kH2048 + k]) << 16;
                        float xval = 0.0F;
                        std::memcpy(&xval, &bits, sizeof(float));
                        tk_f32[static_cast<std::size_t>(r) * kH2048 + k] = alpha * xval;
                    }
                };
                // Out-of-bounds sentinel row >= kValid2048 must never appear in Top-16.
                plant_row(4010, 0, 1.25F, false);

                // Col 0: 36-way exact tie (hot + cold, straddling i0 [0..31] and i1 [32..63]).
                std::vector<int> col0_ids;
                for (int b = 0; b < 32; ++b) { col0_ids.push_back(row_id(b, 0)); }
                for (int b : {1, 9, 17, 25}) { col0_ids.push_back(row_id(b, 1)); }
                for (int r : col0_ids) { plant_row(r, 0, 1.00F); }
                std::sort(col0_ids.begin(), col0_ids.end());
                const std::vector<int> exp0(col0_ids.begin(), col0_ids.begin() + 16);

                // Col 1: 10 two-way tied tiers (1 hot < 1024, 1 cold >= 1024 per tier).
                const int col1_hot[10]  = {row_id(7, 2), row_id(6, 2), row_id(5, 2), row_id(4, 2), row_id(3, 1),
                                           row_id(3, 2), row_id(2, 1), row_id(2, 2), row_id(1, 2), row_id(0, 2)};
                const int col1_cold[10] = {row_id(8, 2),  row_id(9, 2),  row_id(10, 2), row_id(11, 2), row_id(12, 2),
                                           row_id(13, 2), row_id(14, 2), row_id(15, 2), row_id(16, 2), row_id(17, 2)};
                std::vector<int> exp1;
                for (int t_idx = 0; t_idx < 10; ++t_idx) {
                    const float alpha = 1.00F - 0.04F * static_cast<float>(t_idx);
                    plant_row(col1_hot[t_idx], 1, alpha);
                    plant_row(col1_cold[t_idx], 1, alpha);
                    if (t_idx < 8) {
                        exp1.push_back(col1_hot[t_idx]);
                        exp1.push_back(col1_cold[t_idx]);
                    }
                }

                // Col 2: 14 strictly decreasing distinct rows + 5-way boundary tie across ranks 14..15.
                std::vector<int> exp2;
                for (int r = 0; r < 14; ++r) {
                    const int id = (r % 2 == 0) ? row_id(18 + r / 2, 3) : row_id(r / 2, 3);
                    plant_row(id, 2, 1.00F - 0.02F * static_cast<float>(r));
                    exp2.push_back(id);
                }
                std::vector<int> col2_tie = {row_id(27, 3), row_id(7, 3), row_id(26, 3), row_id(4, 1), row_id(25, 3)};
                for (int id : col2_tie) { plant_row(id, 2, 0.68F); }
                std::sort(col2_tie.begin(), col2_tie.end());
                exp2.push_back(col2_tie[0]);
                exp2.push_back(col2_tie[1]);

                // Col 3: 18 strictly distinct tiers ordered descending by row ID (verifies no tie-break inversion).
                std::vector<int> col3_ids;
                for (int b : {28, 29, 30, 31}) { col3_ids.push_back(row_id(b, 3)); }
                for (int b : {19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 6, 5}) {
                    col3_ids.push_back(row_id(b, 1));
                }
                std::sort(col3_ids.begin(), col3_ids.end(), std::greater<int>());
                for (int r = 0; r < 18; ++r) { plant_row(col3_ids[r], 3, 1.00F - 0.02F * static_cast<float>(r)); }
                const std::vector<int> exp3(col3_ids.begin(), col3_ids.begin() + 16);

                std::vector<std::uint16_t> tk_bf16(tk_f32.size());
                for (std::size_t i = 0; i < tk_f32.size(); ++i) { tk_bf16[i] = bf16_bits(tk_f32[i]); }
                DeviceArray<std::uint16_t> d_tk_bf16(tk_bf16);
                const Tensor tk_bf16_head(d_tk_bf16.p, DType::BF16, {kH2048, kRows2048});
                const auto tk_t_bf16 =
                    infernix::ops::build_tiered_lm_head(tk_bf16_head, Weight{}, kValid2048, nullptr, 1024);

                std::vector<std::int8_t> tk_q8_c(static_cast<std::size_t>(kRows2048) * kH2048);
                std::vector<std::uint16_t> tk_q8_s(static_cast<std::size_t>(kRows2048) * (kH2048 / 32));
                for (int r = 0; r < kRows2048; ++r) {
                    for (int g = 0; g < kH2048 / 32; ++g) {
                        float am = 0.0F;
                        for (int j = 0; j < 32; ++j) {
                            am = std::max(am, std::abs(tk_f32[static_cast<std::size_t>(r) * kH2048 + g * 32 + j]));
                        }
                        const float sc     = am > 0.0F ? (am / 127.0F) : 1.0F;
                        const _Float16 hsc = static_cast<_Float16>(sc);
                        std::uint16_t hb   = 0;
                        std::memcpy(&hb, &hsc, 2);
                        tk_q8_s[static_cast<std::size_t>(r) * (kH2048 / 32) + g] = hb;
                        const float eff_sc                                        = static_cast<float>(hsc);
                        for (int j = 0; j < 32; ++j) {
                            const float v = tk_f32[static_cast<std::size_t>(r) * kH2048 + g * 32 + j];
                            const int q   = eff_sc > 0.0F
                                                ? std::clamp(static_cast<int>(std::lround(v / eff_sc)), -127, 127)
                                                : 0;
                            tk_q8_c[static_cast<std::size_t>(r) * kH2048 + g * 32 + j] = static_cast<std::int8_t>(q);
                        }
                    }
                }
                DeviceArray<std::int8_t> d_tk_q8_c(tk_q8_c);
                DeviceArray<std::uint16_t> d_tk_q8_s(tk_q8_s);
                Weight tk_q8{};
                tk_q8.qtype           = QType::Q8_G32_FP16;
                tk_q8.layout          = QuantLayout::RowSplit;
                tk_q8.n               = kRows2048;
                tk_q8.k               = kH2048;
                tk_q8.padded_shape[0] = kRows2048;
                tk_q8.padded_shape[1] = kH2048;
                tk_q8.qdata           = d_tk_q8_c.p;
                tk_q8.scales          = d_tk_q8_s.p;
                const auto tk_t_q8    = infernix::ops::build_tiered_lm_head(Tensor{}, tk_q8, kValid2048, nullptr, 1024);

                DeviceArray<std::int32_t> top_ids_buf(16 * 4);
                DeviceArray<float> top_sc_buf(16 * 4);
                Tensor top_ids(top_ids_buf.p, DType::I32, {16, 4});
                Tensor top_sc(top_sc_buf.p, DType::FP32, {16, 4});

                DeviceArray<std::int32_t> ref_ids_buf(64 * 4);
                DeviceArray<float> ref_sc_buf(64 * 4);
                DeviceArray<std::int32_t> ref_cnt_buf(4);
                Tensor ref_ids(ref_ids_buf.p, DType::I32, {64, 4});
                Tensor ref_sc(ref_sc_buf.p, DType::FP32, {64, 4});
                Tensor ref_cnt(ref_cnt_buf.p, DType::I32, {4});

                WorkspaceArena tk_work(infernix::ops::tiered_lm_head_workspace_bytes(4) + 64ULL * 4ULL * 8ULL +
                                       4ULL * 4ULL + 4096ULL);

                const std::vector<int>* const expected[4] = {&exp0, &exp1, &exp2, &exp3};
                const auto check_topk = [&](const char* label, const Tensor& bf16_t, const Weight& q8_w,
                                            const infernix::ops::TieredLmHeadWeights& tw) {
                    infernix::ops::tiered_lm_head_topk(x_tk, bf16_t, q8_w, tw, top_ids, top_sc, tk_work, nullptr);
                    infernix::ops::tiered_lm_head_compact(
                        x_tk, bf16_t, q8_w, tw,
                        infernix::ops::ScreenedHeadPolicy{.margin = std::numeric_limits<float>::max(), .rescored = 64},
                        ref_ids, ref_sc, ref_cnt, tk_work, nullptr);
                    cuda(cudaDeviceSynchronize(), label);

                    const auto hi  = top_ids_buf.host();
                    const auto hs  = top_sc_buf.host();
                    const auto ri  = ref_ids_buf.host();
                    const auto rs  = ref_sc_buf.host();
                    const auto rc  = ref_cnt_buf.host();
                    for (int col = 0; col < 4; ++col) {
                        check(rc[col] == 64, std::string(label) + " compact ref count == 64");
                        struct Pair {
                            std::int32_t id;
                            float sc;
                        };
                        std::vector<Pair> cands(static_cast<std::size_t>(rc[col]));
                        for (int j = 0; j < rc[col]; ++j) {
                            const std::size_t off = static_cast<std::size_t>(col) * 64 + j;
                            cands[j]              = {ri[off], rs[off]};
                        }
                        std::sort(cands.begin(), cands.end(), [](const Pair& a, const Pair& b) {
                            return (a.sc > b.sc) || (a.sc == b.sc && a.id < b.id);
                        });
                        for (int r = 0; r < 16; ++r) {
                            const std::size_t off = static_cast<std::size_t>(col) * 16 + r;
                            check(hi[off] >= 0 && hi[off] < kValid2048,
                                  std::string(label) + " topk id within valid_rows");
                            check(hi[off] == cands[r].id &&
                                      std::memcmp(&hs[off], &cands[r].sc, sizeof(float)) == 0,
                                  std::string(label) + " topk matches host-sorted compact bits");
                            check(hi[off] == (*expected[col])[r],
                                  std::string(label) + " topk matches planted ordering and lower-ID tie-break");
                        }
                    }
                    const std::size_t c0 = 0;
                    for (int r = 1; r < 16; ++r) {
                        check(std::memcmp(&hs[c0 + r], &hs[c0], sizeof(float)) == 0,
                              std::string(label) + " col 0 tied scores bit-identical");
                    }
                    const std::size_t c1 = 16;
                    for (int t_idx = 0; t_idx < 8; ++t_idx) {
                        const float a = hs[c1 + t_idx * 2];
                        const float b = hs[c1 + t_idx * 2 + 1];
                        check(std::memcmp(&a, &b, sizeof(float)) == 0,
                              std::string(label) + " col 1 pair scores bit-identical");
                        if (t_idx > 0) {
                            check(hs[c1 + (t_idx - 1) * 2] > a,
                                  std::string(label) + " col 1 tier scores strictly descending");
                        }
                    }
                };
                check_topk("tiered BF16 top16 tie-break", tk_bf16_head, Weight{}, tk_t_bf16);
                check_topk("tiered Q8 top16 tie-break", Tensor{}, tk_q8, tk_t_q8);

                Tensor bad_ids(top_ids_buf.p, DType::I32, {15, 4});
                bool bad_topk_threw = false;
                try {
                    infernix::ops::tiered_lm_head_topk(x_tk, tk_bf16_head, Weight{}, tk_t_bf16, bad_ids, top_sc,
                                                       tk_work, nullptr);
                } catch (const std::invalid_argument&) { bad_topk_threw = true; }
                check(bad_topk_threw, "tiered_lm_head_topk rejects bad output shape");
            }

            // ---- FP8 E4M3FN row-scaled screened head (H=3072, NemoChonk LM head):
            // Independent FP64 oracle for build_fp8_screen_q2_g64 + screened_head_{argmax,top,compact}_fp8.
            {
                constexpr std::int32_t kH3072     = 3072;
                constexpr std::int32_t kRowsFp8   = 2048;
                constexpr std::int32_t kValidFp8  = 2033; // non-multiple of 16 -> tests tail clamp
                constexpr std::int32_t kCapFp8    = 64;
                constexpr std::int32_t kTopN      = 8;

                auto decode_e4m3fn = [](std::uint8_t b) -> double {
                    const int sign = (b >> 7) & 1;
                    const int exp  = (b >> 3) & 0xF;
                    const int mant = b & 0x7;
                    if (exp == 0xF && mant == 0x7) return std::numeric_limits<double>::quiet_NaN();
                    double v = 0.0;
                    if (exp == 0) {
                        v = std::ldexp(static_cast<double>(mant), -9);
                    } else {
                        v = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
                    }
                    return sign ? -v : v;
                };

                std::vector<std::uint8_t> h_fp8(static_cast<std::size_t>(kRowsFp8) * kH3072);
                std::vector<std::uint16_t> h_rscale(static_cast<std::size_t>(kRowsFp8));
                std::vector<double> w_f64(static_cast<std::size_t>(kRowsFp8) * kH3072);
                parallel_for(static_cast<std::size_t>(kRowsFp8), [&](std::size_t begin, std::size_t end) {
                    for (std::size_t r = begin; r < end; ++r) {
                        std::uint64_t st = qw::mix64(0xF83072ULL ^ (r * 0x9E3779B97F4A7C15ULL));
                        st               = qw::mix64(st);
                        const float rs   = 0.015F + 0.025F * static_cast<float>((st >> 11) * 0x1.0p-53);
                        h_rscale[r]      = bf16_bits(rs);
                        const double rsd = static_cast<double>(qw::bf16_to_f32(h_rscale[r]));
                        for (int k = 0; k < kH3072; ++k) {
                            st = qw::mix64(st);
                            // Valid finite E4M3FN byte: avoid 0x7F and 0xFF (NaN).
                            std::uint8_t b = static_cast<std::uint8_t>(st & 0xFFU);
                            if ((b & 0x7FU) == 0x7FU) b = static_cast<std::uint8_t>(b ^ 1U);
                            // Keep exponent moderate (<= 11) so rows have realistic scale.
                            const int e = (b >> 3) & 0xF;
                            if (e > 11) b = static_cast<std::uint8_t>((b & 0x87U) | (static_cast<std::uint8_t>(e - 5) << 3));
                            h_fp8[r * kH3072 + k] = b;
                            w_f64[r * kH3072 + k] = decode_e4m3fn(b) * rsd;
                        }
                    }
                });

                DeviceArray<std::uint8_t> d_fp8(h_fp8);
                DeviceArray<std::uint16_t> d_rscale(h_rscale);
                Weight fp8_w{};
                fp8_w.qtype           = QType::FP8_E4M3FN_ROW_BF16;
                fp8_w.layout          = QuantLayout::RowSplit;
                fp8_w.ndim            = 2;
                fp8_w.shape[0]        = kRowsFp8;
                fp8_w.shape[1]        = kH3072;
                fp8_w.padded_shape[0] = kRowsFp8;
                fp8_w.padded_shape[1] = kH3072;
                fp8_w.n               = kRowsFp8;
                fp8_w.k               = kH3072;
                fp8_w.qdata           = d_fp8.p;
                fp8_w.scales          = d_rscale.p;

                DeviceArray<std::uint8_t> d_sc_q(static_cast<std::size_t>(kRowsFp8) * (kH3072 / 4));
                DeviceArray<std::uint16_t> d_sc_s(static_cast<std::size_t>(kRowsFp8) * (kH3072 / 64));
                infernix::ops::build_fp8_screen_q2_g64(fp8_w, d_sc_q.p, d_sc_s.p, nullptr);
                cuda(cudaDeviceSynchronize(), "build_fp8_screen_q2_g64");

                Weight fp8_screen{};
                fp8_screen.qtype           = QType::Q2_G64_FP16;
                fp8_screen.layout          = QuantLayout::RowSplit;
                fp8_screen.ndim            = 2;
                fp8_screen.shape[0]        = kRowsFp8;
                fp8_screen.shape[1]        = kH3072;
                fp8_screen.padded_shape[0] = kRowsFp8;
                fp8_screen.padded_shape[1] = kH3072;
                fp8_screen.n               = kRowsFp8;
                fp8_screen.k               = kH3072;
                fp8_screen.group_size      = 64;
                fp8_screen.group           = 64;
                fp8_screen.qdata           = d_sc_q.p;
                fp8_screen.scales          = d_sc_s.p;

                // Build 16 columns, each strongly aligned with a distinct valid row (< kValidFp8)
                // and also boost an invalid tail row (>= kValidFp8) to verify valid_rows masking.
                constexpr int kTMax = 16;
                std::vector<std::uint16_t> h_x3072(static_cast<std::size_t>(kH3072) * kTMax);
                std::vector<int> expected_argmax(kTMax, -1);
                std::vector<std::vector<double>> exact_logits(kTMax, std::vector<double>(kValidFp8, 0.0));
                for (int t = 0; t < kTMax; ++t) {
                    std::uint64_t st = qw::mix64(0x30720000ULL + 131ULL * t);
                    std::vector<float> xv(kH3072);
                    for (int k = 0; k < kH3072; ++k) xv[k] = 0.25F * normal(st);
                    const int target_r = (t * 113 + 7) % kValidFp8;
                    const int invalid_r = kValidFp8 + (t % (kRowsFp8 - kValidFp8));
                    double norm_t = 0.0, norm_inv = 0.0;
                    for (int k = 0; k < kH3072; ++k) {
                        norm_t += w_f64[static_cast<std::size_t>(target_r) * kH3072 + k] *
                                  w_f64[static_cast<std::size_t>(target_r) * kH3072 + k];
                        norm_inv += w_f64[static_cast<std::size_t>(invalid_r) * kH3072 + k] *
                                    w_f64[static_cast<std::size_t>(invalid_r) * kH3072 + k];
                    }
                    for (int k = 0; k < kH3072; ++k) {
                        xv[k] += static_cast<float>(20.0 * w_f64[static_cast<std::size_t>(target_r) * kH3072 + k] / norm_t);
                        xv[k] += static_cast<float>(28.0 * w_f64[static_cast<std::size_t>(invalid_r) * kH3072 + k] / norm_inv);
                        h_x3072[static_cast<std::size_t>(t) * kH3072 + k] = bf16_bits(xv[k]);
                    }
                    double best_val = -1e300;
                    int best_r      = -1;
                    for (int r = 0; r < kValidFp8; ++r) {
                        double dot = 0.0;
                        for (int k = 0; k < kH3072; ++k) {
                            dot += w_f64[static_cast<std::size_t>(r) * kH3072 + k] *
                                   static_cast<double>(qw::bf16_to_f32(h_x3072[static_cast<std::size_t>(t) * kH3072 + k]));
                        }
                        exact_logits[t][r] = dot;
                        if (dot > best_val) {
                            best_val = dot;
                            best_r   = r;
                        }
                    }
                    expected_argmax[t] = best_r;
                }

                DeviceArray<std::uint16_t> d_x3072(h_x3072);
                const infernix::ops::ScreenedHeadPolicy fp8_pol{.margin = 5.0F, .rescored = kCapFp8};
                WorkspaceArena fp8_work(
                    infernix::ops::screened_head_workspace_bytes(kRowsFp8, kTMax, fp8_pol) + 4096ULL);

                std::vector<std::int32_t> col0_ids_t1;
                std::vector<float> col0_lg_t1;
                std::int32_t col0_cnt_t1 = 0;

                for (int T : {1, 4, 16}) {
                    Tensor x_t(d_x3072.p, DType::BF16, {kH3072, T});
                    DeviceArray<std::int32_t> d_arg(T);
                    DeviceArray<std::int32_t> d_top_r(static_cast<std::size_t>(kTopN) * T);
                    DeviceArray<float> d_top_lp(static_cast<std::size_t>(kTopN) * T);
                    DeviceArray<std::int32_t> d_cid(static_cast<std::size_t>(kCapFp8) * T);
                    DeviceArray<float> d_clg(static_cast<std::size_t>(kCapFp8) * T);
                    DeviceArray<std::int32_t> d_ccnt(T);
                    Tensor t_arg(d_arg.p, DType::I32, {T});
                    Tensor t_tr(d_top_r.p, DType::I32, {kTopN, T});
                    Tensor t_tlp(d_top_lp.p, DType::FP32, {kTopN, T});
                    Tensor t_cid(d_cid.p, DType::I32, {kCapFp8, T});
                    Tensor t_clg(d_clg.p, DType::FP32, {kCapFp8, T});
                    Tensor t_ccnt(d_ccnt.p, DType::I32, {T});

                    infernix::ops::screened_head_argmax_fp8(x_t, fp8_w, fp8_screen, kValidFp8,
                                                            fp8_pol, t_arg, fp8_work, nullptr);
                    infernix::ops::screened_head_top_fp8(x_t, fp8_w, fp8_screen, kValidFp8,
                                                         fp8_pol, t_tr, t_tlp, fp8_work, nullptr);
                    infernix::ops::screened_head_compact_fp8(x_t, fp8_w, fp8_screen, kValidFp8,
                                                             fp8_pol, t_cid, t_clg, t_ccnt,
                                                             fp8_work, nullptr);
                    cuda(cudaDeviceSynchronize(), "screened_head_fp8");

                    const auto h_arg  = d_arg.host();
                    const auto h_tr   = d_top_r.host();
                    const auto h_tlp  = d_top_lp.host();
                    const auto h_cid  = d_cid.host();
                    const auto h_clg  = d_clg.host();
                    const auto h_ccnt = d_ccnt.host();

                    for (int t = 0; t < T; ++t) {
                        check(h_arg[t] == expected_argmax[t],
                              "screened_head_argmax_fp8 matches FP64 exact argmax (and masks invalid rows)");
                        check(h_tr[static_cast<std::size_t>(t) * kTopN] == expected_argmax[t],
                              "screened_head_top_fp8 rank-0 matches FP64 exact argmax");
                        // Verify compact candidates match FP64 exact dot products and include exact argmax.
                        const int cnt = h_ccnt[t];
                        check(cnt >= 4 && cnt <= kCapFp8, "screened_head_compact_fp8 count in [4, cap]");
                        int best_c_id  = -1;
                        float best_c_l = -1e30F;
                        double max_err = 0.0;
                        for (int j = 0; j < cnt; ++j) {
                            const std::size_t off = static_cast<std::size_t>(t) * kCapFp8 + j;
                            const int rid         = h_cid[off];
                            const float lg        = h_clg[off];
                            check(rid >= 0 && rid < kValidFp8, "screened_head_compact_fp8 id < valid_rows");
                            if (rid >= 0 && rid < kValidFp8) {
                                max_err = std::max(max_err, std::abs(static_cast<double>(lg) - exact_logits[t][rid]));
                                if (best_c_id < 0 || lg > best_c_l || (lg == best_c_l && rid < best_c_id)) {
                                    best_c_l  = lg;
                                    best_c_id = rid;
                                }
                            }
                        }
                        check(max_err < 1e-3, "screened_head_compact_fp8 logits match FP64 exact FP8 dot");
                        check(best_c_id == expected_argmax[t],
                              "screened_head_compact_fp8 argmax matches FP64 exact argmax");
                        // Verify top_fp8 logprobs normalize over rescored candidates and are descending.
                        for (int j = 1; j < kTopN; ++j) {
                            const std::size_t o = static_cast<std::size_t>(t) * kTopN + j;
                            check(h_tlp[o] <= h_tlp[o - 1] + 1e-6F, "screened_head_top_fp8 logprobs descending");
                        }
                    }

                    if (T == 1) {
                        col0_cnt_t1 = h_ccnt[0];
                        col0_ids_t1.assign(h_cid.begin(), h_cid.begin() + col0_cnt_t1);
                        col0_lg_t1.assign(h_clg.begin(), h_clg.begin() + col0_cnt_t1);
                    } else {
                        check(h_ccnt[0] == col0_cnt_t1, "screened_head_compact_fp8 col 0 count independent of T");
                        if (h_ccnt[0] == col0_cnt_t1) {
                            for (int j = 0; j < col0_cnt_t1; ++j) {
                                check(h_cid[j] == col0_ids_t1[j] &&
                                          std::memcmp(&h_clg[j], &col0_lg_t1[j], sizeof(float)) == 0,
                                      "screened_head_compact_fp8 col 0 bits independent of T");
                            }
                        }
                    }

                    if (T == 4) {
                        // CUDA Graph capture + replay bit-exactness for screened_head_compact_fp8.
                        cudaStream_t gs = nullptr;
                        cuda(cudaStreamCreate(&gs), "stream create");
                        DeviceArray<std::int32_t> g_cid(static_cast<std::size_t>(kCapFp8) * T);
                        DeviceArray<float> g_clg(static_cast<std::size_t>(kCapFp8) * T);
                        DeviceArray<std::int32_t> g_ccnt(T);
                        Tensor tg_cid(g_cid.p, DType::I32, {kCapFp8, T});
                        Tensor tg_clg(g_clg.p, DType::FP32, {kCapFp8, T});
                        Tensor tg_ccnt(g_ccnt.p, DType::I32, {T});
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        cuda(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal), "begin capture");
                        infernix::ops::screened_head_compact_fp8(x_t, fp8_w, fp8_screen, kValidFp8,
                                                                 fp8_pol, tg_cid, tg_clg, tg_ccnt,
                                                                 fp8_work, gs);
                        cuda(cudaStreamEndCapture(gs, &graph), "end capture");
                        cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                        cuda(cudaGraphLaunch(exec, gs), "graph launch");
                        cuda(cudaStreamSynchronize(gs), "graph sync");
                        const auto gh_cid  = g_cid.host();
                        const auto gh_clg  = g_clg.host();
                        const auto gh_ccnt = g_ccnt.host();
                        for (int t = 0; t < T; ++t) {
                            check(gh_ccnt[t] == h_ccnt[t], "screened_head_compact_fp8 graph count exact");
                            for (int j = 0; j < std::min(gh_ccnt[t], h_ccnt[t]); ++j) {
                                const std::size_t off = static_cast<std::size_t>(t) * kCapFp8 + j;
                                check(gh_cid[off] == h_cid[off] &&
                                          std::memcmp(&gh_clg[off], &h_clg[off], sizeof(float)) == 0,
                                      "screened_head_compact_fp8 graph replay bit-exact");
                            }
                        }
                        cudaGraphExecDestroy(exec);
                        cudaGraphDestroy(graph);
                        cudaStreamDestroy(gs);
                    }
                }

                // ---- Tiered 3-bit hot + 1-bit cold Hadamard-32 FP8 LM Head (H=3072, NemoChonk):
                // Independent FP64 oracle for build_tiered_lm_head + compact/topk/argmax + CUDA Graph.
                {
                    const auto t_fp8 = infernix::ops::build_tiered_lm_head(
                        Tensor{}, fp8_w, kValidFp8, nullptr, 1024);
                    check(t_fp8.valid() && t_fp8.hidden == kH3072 && t_fp8.hot_rows == 1024 &&
                              t_fp8.cold_rows > 0,
                          "tiered FP8 H=3072 head built");
                    WorkspaceArena tfp8_work(
                        infernix::ops::tiered_lm_head_workspace_bytes(kTMax) + 4096ULL);
                    for (int T : {1, 4, 16}) {
                        Tensor x_t(d_x3072.p, DType::BF16, {kH3072, T});
                        DeviceArray<std::int32_t> d_cid(static_cast<std::size_t>(kCapFp8) * T);
                        DeviceArray<float> d_clg(static_cast<std::size_t>(kCapFp8) * T);
                        DeviceArray<std::int32_t> d_ccnt(T);
                        DeviceArray<std::int32_t> d_top_r(static_cast<std::size_t>(16) * T);
                        DeviceArray<float> d_top_sc(static_cast<std::size_t>(16) * T);
                        DeviceArray<std::int32_t> d_arg(T);
                        Tensor t_cid(d_cid.p, DType::I32, {kCapFp8, T});
                        Tensor t_clg(d_clg.p, DType::FP32, {kCapFp8, T});
                        Tensor t_ccnt(d_ccnt.p, DType::I32, {T});
                        Tensor t_tr(d_top_r.p, DType::I32, {16, T});
                        Tensor t_ts(d_top_sc.p, DType::FP32, {16, T});
                        Tensor t_arg(d_arg.p, DType::I32, {T});

                        infernix::ops::tiered_lm_head_compact(x_t, Tensor{}, fp8_w, t_fp8, fp8_pol,
                                                              t_cid, t_clg, t_ccnt, tfp8_work,
                                                              nullptr);
                        infernix::ops::tiered_lm_head_topk(x_t, Tensor{}, fp8_w, t_fp8, t_tr, t_ts,
                                                           tfp8_work, nullptr);
                        infernix::ops::tiered_lm_head_argmax(x_t, Tensor{}, fp8_w, t_fp8, t_arg,
                                                             tfp8_work, nullptr);
                        cuda(cudaDeviceSynchronize(), "tiered_lm_head_fp8_3072");

                        const auto h_cid  = d_cid.host();
                        const auto h_clg  = d_clg.host();
                        const auto h_ccnt = d_ccnt.host();
                        const auto h_tr   = d_top_r.host();
                        const auto h_ts   = d_top_sc.host();
                        const auto h_arg  = d_arg.host();

                        for (int t = 0; t < T; ++t) {
                            const int cnt = h_ccnt[t];
                            check(cnt >= 4 && cnt <= kCapFp8, "tiered FP8 H=3072 count in [4, cap]");
                            check(h_arg[t] == expected_argmax[t],
                                  "tiered FP8 H=3072 argmax matches FP64 exact argmax");
                            check(h_tr[static_cast<std::size_t>(t) * 16] == expected_argmax[t],
                                  "tiered FP8 H=3072 topk rank-0 matches FP64 exact argmax");
                            double max_err = 0.0;
                            int best_id    = -1;
                            float best_lg  = -1e30F;
                            for (int j = 0; j < cnt; ++j) {
                                const std::size_t off = static_cast<std::size_t>(t) * kCapFp8 + j;
                                const int rid         = h_cid[off];
                                const float lg        = h_clg[off];
                                check(rid >= 0 && rid < kValidFp8, "tiered FP8 H=3072 id < valid_rows");
                                if (rid >= 0 && rid < kValidFp8) {
                                    max_err = std::max(
                                        max_err, std::abs(static_cast<double>(lg) - exact_logits[t][rid]));
                                    if (best_id < 0 || lg > best_lg || (lg == best_lg && rid < best_id)) {
                                        best_lg = lg;
                                        best_id = rid;
                                    }
                                }
                            }
                            check(max_err < 1e-3, "tiered FP8 H=3072 rescored logits match FP64 oracle");
                            check(best_id == expected_argmax[t],
                                  "tiered FP8 H=3072 compact argmax matches FP64 exact argmax");
                            for (int r = 1; r < 16; ++r) {
                                const std::size_t o = static_cast<std::size_t>(t) * 16 + r;
                                check(h_ts[o] <= h_ts[o - 1] + 1e-6F,
                                      "tiered FP8 H=3072 topk scores descending");
                            }
                        }

                        if (T == 4) {
                            cudaStream_t gs = nullptr;
                            cuda(cudaStreamCreate(&gs), "stream create");
                            DeviceArray<std::int32_t> g_cid(static_cast<std::size_t>(kCapFp8) * T);
                            DeviceArray<float> g_clg(static_cast<std::size_t>(kCapFp8) * T);
                            DeviceArray<std::int32_t> g_ccnt(T);
                            Tensor tg_cid(g_cid.p, DType::I32, {kCapFp8, T});
                            Tensor tg_clg(g_clg.p, DType::FP32, {kCapFp8, T});
                            Tensor tg_ccnt(g_ccnt.p, DType::I32, {T});
                            cudaGraph_t graph    = nullptr;
                            cudaGraphExec_t exec = nullptr;
                            cuda(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal),
                                 "begin capture");
                            infernix::ops::tiered_lm_head_compact(x_t, Tensor{}, fp8_w, t_fp8,
                                                                  fp8_pol, tg_cid, tg_clg, tg_ccnt,
                                                                  tfp8_work, gs);
                            cuda(cudaStreamEndCapture(gs, &graph), "end capture");
                            cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                                 "instantiate");
                            cuda(cudaGraphLaunch(exec, gs), "graph launch");
                            cuda(cudaStreamSynchronize(gs), "graph sync");
                            const auto gh_cid  = g_cid.host();
                            const auto gh_clg  = g_clg.host();
                            const auto gh_ccnt = g_ccnt.host();
                            for (int t = 0; t < T; ++t) {
                                check(gh_ccnt[t] == h_ccnt[t],
                                      "tiered FP8 H=3072 graph count exact");
                                for (int j = 0; j < std::min(gh_ccnt[t], h_ccnt[t]); ++j) {
                                    const std::size_t off =
                                        static_cast<std::size_t>(t) * kCapFp8 + j;
                                    check(gh_cid[off] == h_cid[off] &&
                                              std::memcmp(&gh_clg[off], &h_clg[off], sizeof(float)) == 0,
                                          "tiered FP8 H=3072 graph replay bit-exact");
                                }
                            }
                            cudaGraphExecDestroy(exec);
                            cudaGraphDestroy(graph);
                            cudaStreamDestroy(gs);
                        }
                    }

                    // Custom priority row permutation (hot_rows=0) + max_scan_rows shortlist check:
                    // full scan (max_scan_rows=0) must recover exact full-vocab argmax, and
                    // shortlist scan (max_scan_rows=512) must return only tokens from the leading
                    // 512 permuted rows and match the exact argmax over that subset.
                    {
                        std::vector<std::int32_t> order(static_cast<std::size_t>(kValidFp8));
                        for (std::int32_t i = 0; i < kValidFp8; ++i) { order[i] = kValidFp8 - 1 - i; }
                        const auto t_ord = infernix::ops::build_tiered_lm_head(
                            Tensor{}, fp8_w, kValidFp8, nullptr, 0, order.data());
                        check(t_ord.valid() && t_ord.hot_rows == 0 && t_ord.custom_ordered,
                              "tiered FP8 H=3072 custom_order built");
                        constexpr std::int32_t kShortlist = 512;
                        const int T                       = 4;
                        Tensor x_t(d_x3072.p, DType::BF16, {kH3072, T});
                        DeviceArray<std::int32_t> d_full_ids(static_cast<std::size_t>(16) * T);
                        DeviceArray<float> d_full_sc(static_cast<std::size_t>(16) * T);
                        DeviceArray<std::int32_t> d_sub_ids(static_cast<std::size_t>(16) * T);
                        DeviceArray<float> d_sub_sc(static_cast<std::size_t>(16) * T);
                        Tensor t_fi(d_full_ids.p, DType::I32, {16, T});
                        Tensor t_fs(d_full_sc.p, DType::FP32, {16, T});
                        Tensor t_si(d_sub_ids.p, DType::I32, {16, T});
                        Tensor t_ss(d_sub_sc.p, DType::FP32, {16, T});
                        infernix::ops::tiered_lm_head_topk(x_t, Tensor{}, fp8_w, t_ord, t_fi, t_fs,
                                                           tfp8_work, nullptr, 0);
                        infernix::ops::tiered_lm_head_topk(x_t, Tensor{}, fp8_w, t_ord, t_si, t_ss,
                                                           tfp8_work, nullptr, kShortlist);
                        cuda(cudaDeviceSynchronize(), "tiered_lm_head_fp8_custom_order");
                        const auto h_fi = d_full_ids.host();
                        const auto h_si = d_sub_ids.host();
                        const auto h_ss = d_sub_sc.host();
                        for (int t = 0; t < T; ++t) {
                            check(h_fi[static_cast<std::size_t>(t) * 16] == expected_argmax[t],
                                  "tiered FP8 custom_order full-scan rank-0 matches exact argmax");
                            int sub_best_id  = -1;
                            double sub_best  = -1e30;
                            for (std::int32_t idx = 0; idx < kShortlist; ++idx) {
                                const int rid   = order[idx];
                                const double lg = exact_logits[t][rid];
                                if (sub_best_id < 0 || lg > sub_best ||
                                    (lg == sub_best && rid < sub_best_id)) {
                                    sub_best    = lg;
                                    sub_best_id = rid;
                                }
                            }
                            check(h_si[static_cast<std::size_t>(t) * 16] == sub_best_id,
                                  "tiered FP8 custom_order shortlist rank-0 matches exact subset argmax");
                            for (int r = 0; r < 16; ++r) {
                                const int rid = h_si[static_cast<std::size_t>(t) * 16 + r];
                                check(rid >= kValidFp8 - kShortlist && rid < kValidFp8,
                                      "tiered FP8 custom_order shortlist ids stay inside leading subset");
                                check(std::abs(static_cast<double>(
                                                   h_ss[static_cast<std::size_t>(t) * 16 + r]) -
                                               exact_logits[t][rid]) < 1e-3,
                                      "tiered FP8 custom_order shortlist score matches FP64 exact dot");
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "OK screened_head\n";
    return 0;
}
