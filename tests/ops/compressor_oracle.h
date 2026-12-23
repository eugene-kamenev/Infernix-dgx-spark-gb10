// DeepSeek-V4.1 compressed-KV compressor against an FP64 oracle (ds41_ref.py
// `Layer.compressor`):
//
//   ratio 1:  z[d, t]   = sum_k wkv[d, k] * x[k, t]
//             out[d, t] = norm[d] * z[d, t] * rsqrt(mean_d z[d, t]^2 + eps)
//   ratio 2:  z_kv[d, t] = sum_k wkv[d, k] * x[k, t];  z_sc[d, t] = sum_k wgate[d, k] * x[k, t]
//             sm[i, d]   = softmax_i(z_sc[d, g*2 + i])            // per feature d
//             z[d, g]    = sum_i sm[i, d] * z_kv[d, g*2 + i]
//             out[d, g]  = norm[d] * z[d, g] * rsqrt(mean_d z[d, g]^2 + eps)
//
// Layouts: x BF16 [K, s] (k + K*t); wkv/wgate BF16 [K, 512] (k + K*d); norm FP32 [512];
// out BF16 [512, s/ratio] (d + 512*g). The Op rounds the output once; the oracle is FP64.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline double compressor_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline std::vector<double> compressor_oracle(const std::vector<std::uint16_t>& x,
                                             const std::vector<std::uint16_t>& wkv,
                                             const std::vector<std::uint16_t>* wgate,
                                             const std::vector<float>& norm, int k, int s,
                                             int ratio, double eps) {
    const int t_out = s / ratio;
    std::vector<double> out(static_cast<std::size_t>(512) * t_out, 0.0);
    std::vector<double> z(512);
    for (int g = 0; g < t_out; ++g) {
        for (int d = 0; d < 512; ++d) {
            double acc = 0.0;
            if (ratio == 1) {
                const std::size_t xb = static_cast<std::size_t>(g) * k;
                const std::size_t wb = static_cast<std::size_t>(d) * k;
                for (int i = 0; i < k; ++i)
                    acc += compressor_bf16_to_double(wkv[wb + i]) *
                           compressor_bf16_to_double(x[xb + i]);
            } else {
                double kv[2], sc[2];
                for (int j = 0; j < ratio; ++j) {
                    const std::size_t xb = static_cast<std::size_t>(g * ratio + j) * k;
                    const std::size_t wb = static_cast<std::size_t>(d) * k;
                    double ak = 0.0, as = 0.0;
                    for (int i = 0; i < k; ++i) {
                        const double xv = compressor_bf16_to_double(x[xb + i]);
                        ak += compressor_bf16_to_double(wkv[wb + i]) * xv;
                        as += compressor_bf16_to_double((*wgate)[wb + i]) * xv;
                    }
                    kv[j] = ak;
                    sc[j] = as;
                }
                const double mx = std::fmax(sc[0], sc[1]);
                const double e0 = std::exp(sc[0] - mx), e1 = std::exp(sc[1] - mx);
                const double sum = e0 + e1;
                acc = (e0 / sum) * kv[0] + (e1 / sum) * kv[1];
            }
            z[static_cast<std::size_t>(d)] = acc;
        }
        double ss = 0.0;
        for (int d = 0; d < 512; ++d) ss += z[static_cast<std::size_t>(d)] * z[static_cast<std::size_t>(d)];
        const double inv = 1.0 / std::sqrt(ss / 512.0 + eps);
        for (int d = 0; d < 512; ++d)
            out[static_cast<std::size_t>(g) * 512 + static_cast<std::size_t>(d)] =
                static_cast<double>(norm[static_cast<std::size_t>(d)]) *
                z[static_cast<std::size_t>(d)] * inv;
    }
    return out;
}

}  // namespace infernix::ops::test
