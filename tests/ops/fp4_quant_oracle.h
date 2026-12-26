// DeepSeek-V4.1 FP4 activation quantize/dequantize against an exact oracle (ds41_ref.py
// `fp4_quant`):
//
//   amax      = max |x| over the block
//   s         = e8m0: pow2_ceil(max(amax, 6 * 2^-126) / 6)
//               e4m3: e4m3(max(amax, 6 * 2^-9) / 6)
//   out[k, t] = E2M1(clamp(x[k, t] / s, -6, 6), midpoints to the even-code neighbour) * s -> BF16
//
// Layout: x/out BF16 [K, T] (k + K*t), the block along the contiguous K features. The grid times
// the scale is BF16-representable, so the transform is exact and the test is bit-exact.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline float fp4q_bf16_to_float(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline std::uint16_t fp4q_float_to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline double fp4q_e4m3_value(int code) {
    const int exp = (code >> 3) & 0xF, mant = code & 7;
    if (exp == 0) return std::ldexp(static_cast<double>(mant), -9);
    return std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

inline double fp4q_round_e4m3(double v) {
    int best = 0;
    double best_d = std::fabs(v - fp4q_e4m3_value(0));
    for (int code = 1; code <= 0x7E; ++code) {
        const double d = std::fabs(v - fp4q_e4m3_value(code));
        if (d < best_d || (d == best_d && ((code & 1) == 0) && ((best & 1) != 0))) {
            best = code;
            best_d = d;
        }
    }
    return fp4q_e4m3_value(best);
}

inline float fp4q_pow2_ceil(float v) {
    int e;
    const float m = std::frexp(v, &e);
    if (m == 0.5f) --e;
    return std::ldexp(1.0f, e);
}

// Round to the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, midpoints to the even-code neighbour.
inline double fp4q_round(double y) {
    const double a = std::fabs(y);
    double r;
    if (a <= 0.25) r = 0.0;
    else if (a < 0.75) r = 0.5;
    else if (a <= 1.25) r = 1.0;
    else if (a < 1.75) r = 1.5;
    else if (a <= 2.5) r = 2.0;
    else if (a < 3.5) r = 3.0;
    else if (a <= 5.0) r = 4.0;
    else r = 6.0;
    return std::copysign(r, y);
}

inline std::vector<std::uint16_t> fp4_quant_oracle(const std::vector<std::uint16_t>& x,
                                                   int k, int columns, int block, bool e4m3) {
    std::vector<std::uint16_t> out(x.size());
    for (int t = 0; t < columns; ++t) {
        for (int g = 0; g < k / block; ++g) {
            const std::size_t base =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(block) +
                static_cast<std::size_t>(k) * static_cast<std::size_t>(t);
            float amax = 0.0f;
            for (int i = 0; i < block; ++i)
                amax = std::fmax(amax, std::fabs(fp4q_bf16_to_float(x[base + i])));
            float s;
            if (e4m3) {
                const float v = std::fmax(amax, 6.0f * 0.001953125f) / 6.0f;
                s = static_cast<float>(fp4q_round_e4m3(static_cast<double>(v)));
            } else {
                const float v = std::fmax(amax, 6.0f * 1.1754943508222875e-38f) / 6.0f;
                s = fp4q_pow2_ceil(v);
            }
            for (int i = 0; i < block; ++i) {
                float v = fp4q_bf16_to_float(x[base + i]) / s;
                v = std::fmin(std::fmax(v, -6.0f), 6.0f);
                const double q = fp4q_round(static_cast<double>(v));
                const float y = static_cast<float>(q * static_cast<double>(s));
                out[base + i] = fp4q_float_to_bf16(y);
            }
        }
    }
    return out;
}

}  // namespace infernix::ops::test
