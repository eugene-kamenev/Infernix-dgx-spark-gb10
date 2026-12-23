// DeepSeek-V4.1 MX8 activation quantization (ds41_ref.py `act_quant`) against an exact oracle.
//
//   amax = max(|x|) over the 32-feature block, clamped min 1e-4 (FP32)
//   s    = pow2_ceil(amax / 448)                     // smallest power of two >= amax / 448
//   y    = E4M3(clamp(x / s, -448, 448), nearest-even) * s, then BF16 (nearest-even)
//
// Layouts: x/out are BF16 [K, T] with k + K*t; the block is over the contiguous K features.
// The transform is exact: the oracle reproduces the E4M3 grid, the float32 scale boundary and the
// BF16 output rounding in exact arithmetic.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline float act_quant_bf16_to_float(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline std::uint16_t act_quant_float_to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

// The E4M3 (FN) non-negative grid: code -> value (codes 0..0x7E; 0x7F is NaN).
inline double act_quant_e4m3_value(int code) {
    const int exp = (code >> 3) & 0xF;
    const int mant = code & 7;
    if (exp == 0) return std::ldexp(static_cast<double>(mant), -9);  // mant/8 * 2^-6
    return std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

// Round to the nearest E4M3 (FN) value, ties to even mantissa (code LSB); the value is clamped to
// [-448, 448] by the caller.
inline double act_quant_round_e4m3(double v) {
    const double a = std::fabs(v);
    int best = 0;
    double best_dist = std::fabs(a - act_quant_e4m3_value(0));
    for (int code = 1; code <= 0x7E; ++code) {
        const double dist = std::fabs(a - act_quant_e4m3_value(code));
        if (dist < best_dist || (dist == best_dist && ((code & 1) == 0) && ((best & 1) != 0))) {
            best = code;
            best_dist = dist;
        }
    }
    const double r = act_quant_e4m3_value(best);
    return v < 0.0 ? -r : r;
}

inline std::vector<std::uint16_t> act_quant_oracle(const std::vector<std::uint16_t>& x,
                                                   std::int32_t k, std::int32_t columns,
                                                   std::int32_t block) {
    std::vector<std::uint16_t> out(x.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t g = 0; g < k / block; ++g) {
            const std::size_t base =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(block) +
                static_cast<std::size_t>(k) * static_cast<std::size_t>(t);
            float amax = 0.0f;
            for (std::int32_t i = 0; i < block; ++i)
                amax = std::fmax(amax, std::fabs(act_quant_bf16_to_float(x[base + i])));
            amax = std::fmax(amax, 1e-4f);
            float scaled_max = amax / 448.0f;
            int e;
            const float m = std::frexp(scaled_max, &e);
            if (m == 0.5f) --e;
            const float s = std::ldexp(1.0f, e);
            for (std::int32_t i = 0; i < block; ++i) {
                float v = act_quant_bf16_to_float(x[base + i]) / s;
                v = std::fmin(std::fmax(v, -448.0f), 448.0f);
                const double q = act_quant_round_e4m3(static_cast<double>(v));
                const float y = static_cast<float>(q) * s;
                out[base + i] = act_quant_float_to_bf16(y);
            }
        }
    }
    return out;
}

}  // namespace infernix::ops::test
