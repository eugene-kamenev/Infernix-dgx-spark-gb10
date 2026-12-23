// DeepSeek-V4.1 indexer scores against an FP64 oracle (ds41_ref.py Layer.indexer):
//
//   score[d, t] = sum_h relu( sum_i q[i, h, t] * k[i, d] ) * wts[h, t]
//
// Layouts: q BF16 [head_dim, heads, T] (i + head_dim*(h + heads*t)); k BF16 [head_dim, n]
// (i + head_dim*d); wts BF16 [heads, T] (h + heads*t); out FP32 [n, T] (d + n*t).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline double indexer_scores_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline std::vector<double> indexer_scores_oracle(const std::vector<std::uint16_t>& q,
                                                 const std::vector<std::uint16_t>& k,
                                                 const std::vector<std::uint16_t>& wts, int heads,
                                                 int head_dim, int n, int columns, double wts_scale) {
    std::vector<double> out(static_cast<std::size_t>(n) * columns, 0.0);
    for (int t = 0; t < columns; ++t)
        for (int d = 0; d < n; ++d) {
            double acc = 0.0;
            auto scaled_wts = [&](int h) {   // bf16(wts * scale), as the reference's BF16 product
                const float v = static_cast<float>(indexer_scores_bf16_to_double(wts[static_cast<std::size_t>(h + heads * t)]) * wts_scale);
                std::uint32_t bits;
                std::memcpy(&bits, &v, 4);
                const std::uint32_t rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000u;
                return indexer_scores_bf16_to_double(static_cast<std::uint16_t>(rounded >> 16));
            };
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int i = 0; i < head_dim; ++i)
                    dot += indexer_scores_bf16_to_double(
                               q[static_cast<std::size_t>(i) +
                                 static_cast<std::size_t>(head_dim) *
                                     (static_cast<std::size_t>(h) +
                                      static_cast<std::size_t>(heads) * t)]) *
                           indexer_scores_bf16_to_double(
                               k[static_cast<std::size_t>(i) +
                                 static_cast<std::size_t>(head_dim) * d]);
                if (dot > 0.0) acc += dot * scaled_wts(h);
            }
            out[static_cast<std::size_t>(d) + static_cast<std::size_t>(n) * t] = acc;
        }
    return out;
}

}  // namespace infernix::ops::test
