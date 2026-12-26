// DeepSeek-V4.1 Q4_K token-embedding against an exact host decoder (ops/ggml/ggml_exact.h
// chunk<GGML_Q4_K>; docs/maintainer/tensor-formats.md): for a ggml_rows_v1 table of n rows and
// k columns (k / 256 blocks of 144 bytes),
//
//   out[d, t] = bf16( d_f16 * sub * code - dmin_f16 * min_sub )
//
// at value d of row ids[t] (get_scale_min_k4; the nibble code of the part's 8-value chunk).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline std::uint16_t e4q_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

inline double e4q_f16(std::uint16_t bits) {
    const int sign = (bits & 0x8000) ? -1 : 1;
    const int exp = (bits >> 10) & 0x1F;
    const int mant = bits & 0x3FF;
    if (exp == 0) return sign * std::ldexp(static_cast<double>(mant), -24);
    return sign * (1.0 + mant / 1024.0) * std::ldexp(1.0, exp - 15);
}

inline void e4q_scale_min(int j, const std::uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline std::uint16_t e4q_bf16_rn(double v) {
    const float f = static_cast<float>(v);
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

// The values of block `b` (256 values): element index i -> (part = i / 8, j = i % 8).
inline std::vector<double> e4q_block_values(const std::uint8_t* b) {
    std::vector<double> out(256);
    const double d = e4q_f16(e4q_u16(b));
    const double dmin = e4q_f16(e4q_u16(b + 2));
    for (int part = 0; part < 32; ++part) {
        const int e = 8 * part, ch = e / 64, l = e % 64;
        const int sb = 2 * ch + (l >= 32 ? 1 : 0), li = l % 32;
        int sc = 0, m = 0;
        e4q_scale_min(sb, b + 4, sc, m);
        const std::uint8_t* qs = b + 16 + 32 * ch + li;
        const int shift = l >= 32 ? 4 : 0;
        for (int j = 0; j < 8; ++j) {
            const int code = (qs[j] >> shift) & 0xF;
            out[static_cast<std::size_t>(8 * part + j)] = d * sc * code - dmin * m;
        }
    }
    return out;
}

inline std::vector<std::uint16_t> embedding_q4k_oracle(const std::vector<std::uint8_t>& table,
                                                       const std::vector<std::int32_t>& ids,
                                                       int dim, int columns) {
    const int blocks = dim / 256;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * 144;
    std::vector<std::uint16_t> out(static_cast<std::size_t>(dim) * columns);
    std::vector<double> block;
    for (int t = 0; t < columns; ++t) {
        const std::size_t row = static_cast<std::size_t>(ids[static_cast<std::size_t>(t)]) * row_bytes;
        for (int b = 0; b < blocks; ++b) {
            block = e4q_block_values(table.data() + row + static_cast<std::size_t>(b) * 144);
            for (int i = 0; i < 256; ++i)
                out[static_cast<std::size_t>(256 * b + i) +
                    static_cast<std::size_t>(dim) * t] =
                    e4q_bf16_rn(block[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

}  // namespace infernix::ops::test
