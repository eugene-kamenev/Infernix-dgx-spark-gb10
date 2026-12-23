// DeepSeek-V4.1 sparse MLA attention against an FP64 oracle (ds41_ref.py `sparse_attn`):
//
//   score[j]   = scale * sum_d q[d, h, t] * kv[d, idx[j, t]]        (idx < 0 selects nothing)
//   m          = max_j score[j], clamped from below at -1e30
//   p[j]       = exp(score[j] - m)
//   l          = sum_j p[j] + exp(sink[h] - m)
//   out[d,h,t] = (sum_j p[j] * kv[d, idx[j, t]]) / l
//
// Layouts: q/out BF16 [D=512, H=64, T] (d + D*(h + H*t)); kv BF16 [D, n] (d + D*i); sink FP32 [H];
// idxs I32 [k, T] (j + k*t). The Op rounds the output once; the oracle is FP64.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline double sparse_attention_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline std::vector<double> sparse_attention_oracle(
    const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& kv,
    const std::vector<float>& sink, const std::vector<std::int32_t>& idxs, int d_dim, int heads,
    int columns, int n, int k, double scale) {
    std::vector<double> out(static_cast<std::size_t>(d_dim) * heads * columns, 0.0);
    std::vector<double> sc(k), pr(k);
    for (int t = 0; t < columns; ++t)
        for (int h = 0; h < heads; ++h) {
            const std::size_t base = static_cast<std::size_t>(h) * d_dim +
                                     static_cast<std::size_t>(t) * d_dim * heads;
            for (int j = 0; j < k; ++j) {
                const std::int32_t idx = idxs[static_cast<std::size_t>(j) +
                                              static_cast<std::size_t>(k) * t];
                if (idx < 0) {
                    sc[j] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                for (int d = 0; d < d_dim; ++d)
                    dot += sparse_attention_bf16_to_double(q[base + d]) *
                           sparse_attention_bf16_to_double(
                               kv[static_cast<std::size_t>(idx) * d_dim + d]);
                sc[j] = dot * scale;
            }
            double m = -INFINITY;
            for (int j = 0; j < k; ++j) m = std::fmax(m, sc[j]);
            m = std::fmax(m, -1e30);
            double l = 0.0;
            for (int j = 0; j < k; ++j) {
                pr[j] = std::exp(sc[j] - m);
                l += pr[j];
            }
            l += std::exp(static_cast<double>(sink[static_cast<std::size_t>(h)]) - m);
            for (int d = 0; d < d_dim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j) {
                    const std::int32_t idx = idxs[static_cast<std::size_t>(j) +
                                                  static_cast<std::size_t>(k) * t];
                    if (idx >= 0)
                        acc += pr[j] * sparse_attention_bf16_to_double(
                                           kv[static_cast<std::size_t>(idx) * d_dim + d]);
                }
                out[base + d] = acc / l;
            }
        }
    return out;
}

}  // namespace infernix::ops::test
