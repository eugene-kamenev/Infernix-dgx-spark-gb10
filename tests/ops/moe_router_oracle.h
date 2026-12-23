// DeepSeek-V4.1 MoE router against an FP64 oracle (ds41_ref.py Layer.moe):
//
//   logit[n, t]   = sum_k gate[k, n] * x[k, t]
//   sc[n, t]      = sqrt(softplus(logit[n, t]))             // softplus threshold 20
//   selector[n,t] = sc[n, t] + bias[n]
//   idx[j, t]     = the top topk experts by selector (descending, ties: lower expert id)
//   wt[j, t]      = sc[idx[j, t], t] / (sum_j sc[idx[j, t], t] + 1e-20) * route_scale
//
// Layouts: x BF16 [K, T] (k + K*t); gate BF16 [K, N] (k + K*n); bias FP32 [N];
// idx I32 [topk, T] (j + topk*t); wt FP32 [topk, T].

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace infernix::ops::test {

inline double moe_router_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline void moe_router_oracle(const std::vector<std::uint16_t>& x,
                              const std::vector<std::uint16_t>& gate,
                              const std::vector<float>& bias, int k, int experts, int columns,
                              int topk, double route_scale, std::vector<std::int32_t>& idx,
                              std::vector<double>& wt) {
    idx.assign(static_cast<std::size_t>(topk) * columns, 0);
    wt.assign(static_cast<std::size_t>(topk) * columns, 0.0);
    std::vector<double> sc(static_cast<std::size_t>(experts));
    std::vector<int> order(static_cast<std::size_t>(experts));
    for (int t = 0; t < columns; ++t) {
        for (int n = 0; n < experts; ++n) {
            double logit = 0.0;
            for (int i = 0; i < k; ++i)
                logit += moe_router_bf16_to_double(
                             gate[static_cast<std::size_t>(i) +
                                  static_cast<std::size_t>(k) * n]) *
                         moe_router_bf16_to_double(
                             x[static_cast<std::size_t>(i) +
                               static_cast<std::size_t>(k) * t]);
            const double sp = logit > 20.0 ? logit : std::log1p(std::exp(logit));
            sc[static_cast<std::size_t>(n)] = std::sqrt(sp);
        }
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const double sa = sc[static_cast<std::size_t>(a)] + bias[static_cast<std::size_t>(a)];
            const double sb = sc[static_cast<std::size_t>(b)] + bias[static_cast<std::size_t>(b)];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        double sum = 0.0;
        for (int j = 0; j < topk; ++j) {
            idx[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t] =
                order[static_cast<std::size_t>(j)];
            sum += sc[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])];
        }
        const double denom = sum + 1e-20;
        for (int j = 0; j < topk; ++j)
            wt[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t] =
                sc[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])] / denom *
                route_scale;
    }
}

}  // namespace infernix::ops::test
