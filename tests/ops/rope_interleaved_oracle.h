// DeepSeek-V4.1 interleaved RoPE against an FP64 oracle (ds41_ref.py freqs_cis + rope_):
//
//   freq[p]    = theta^(-2p / rotary_dim)
//   YaRN (orig>0): d(beta) = R ln(orig/(2 pi beta)) / (2 ln theta);
//                  low = max(floor(d(beta_fast)),0), high = min(ceil(d(beta_slow)), R-1);
//                  ramp = clamp((p-low)/max(high-low,1e-3),0,1);
//                  freq[p] = freq[p]/factor*ramp + freq[p]*(1-ramp)
//   angle      = positions[t] * freq[p]
//   x'[d0+2p,h,t]   = x0 cos - x1 sin
//   x'[d0+2p+1,h,t] = x0 sin + x1 cos     (inverse: sin -> -sin)
//
// Layouts: x [head_dim, heads, T] (d + head_dim*(h + heads*t)); positions I32 [T].
// Only the last rotary_dim dims change; the oracle is FP64 and the output is rounded once to BF16.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline double rope_interleaved_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline double rope_interleaved_freq(int p, int rotary_dim, double theta, double factor,
                                    int original_max_positions, double beta_fast, double beta_slow) {
    double freq = std::pow(theta, -2.0 * static_cast<double>(p) / static_cast<double>(rotary_dim));
    if (original_max_positions > 0) {
        const double orig = static_cast<double>(original_max_positions);
        const double pi = 3.14159265358979323846;
        const double d_fast =
            rotary_dim * std::log(orig / (2.0 * pi * beta_fast)) / (2.0 * std::log(theta));
        const double d_slow =
            rotary_dim * std::log(orig / (2.0 * pi * beta_slow)) / (2.0 * std::log(theta));
        double low = std::floor(d_fast);
        if (low < 0.0) low = 0.0;
        double high = std::ceil(d_slow);
        if (high > rotary_dim - 1) high = rotary_dim - 1;
        double denom = high - low;
        if (denom < 1e-3) denom = 1e-3;
        double ramp = (static_cast<double>(p) - low) / denom;
        ramp = ramp < 0.0 ? 0.0 : (ramp > 1.0 ? 1.0 : ramp);
        freq = freq / factor * ramp + freq * (1.0 - ramp);
    }
    return freq;
}

inline std::vector<double> rope_interleaved_oracle(const std::vector<std::uint16_t>& x,
                                                   const std::vector<int>& positions,
                                                   int head_dim, int heads, int columns,
                                                   int rotary_dim, double theta, double factor,
                                                   int original_max_positions, double beta_fast,
                                                   double beta_slow, bool inverse) {
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = rope_interleaved_bf16_to_double(x[i]);
    for (int t = 0; t < columns; ++t)
        for (int p = 0; p < rotary_dim / 2; ++p) {
            const double angle =
                static_cast<double>(positions[static_cast<std::size_t>(t)]) *
                rope_interleaved_freq(p, rotary_dim, theta, factor, original_max_positions,
                                      beta_fast, beta_slow);
            const double c = std::cos(angle);
            double s = std::sin(angle);
            if (inverse) s = -s;
            const int d0 = head_dim - rotary_dim + 2 * p;
            for (int h = 0; h < heads; ++h) {
                const std::size_t base =
                    static_cast<std::size_t>(d0) +
                    static_cast<std::size_t>(head_dim) *
                        (static_cast<std::size_t>(h) + static_cast<std::size_t>(heads) * t);
                const double a = rope_interleaved_bf16_to_double(x[base]);
                const double b = rope_interleaved_bf16_to_double(x[base + 1]);
                out[base] = a * c - b * s;
                out[base + 1] = a * s + b * c;
            }
        }
    return out;
}

}  // namespace infernix::ops::test
