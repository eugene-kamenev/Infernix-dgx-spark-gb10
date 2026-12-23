// DeepSeek-V4.1 DQVL v3 expert-matrix decode against an exact host decoder (tools/artifact/
// codecs/vq_ds41.py, ds41_vq_format.py):
//
//   W[r, 8k + d] = bf16( e4m3(codebook[idx[r, k]][d]) * f32(gain[r]) )
//
// Blob layout: header (magic, ver 3, layer, nexp; u64 slot[nexp][3]), the E4M3 codebook [K][8]
// at cb_off, then payloads (magic, dim 8, nc K, rows, cols, flags, main_nbit 12, cb_off; f16
// gain[rows]; 12-bit LSB-first index stream; optional 13th-bit plane; 8 trailing zero bytes).
// The engine layout of the decoded matrix is [cols, rows]: out[c + cols*r].

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

inline std::uint32_t vq_read_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline std::uint64_t vq_read_u64(const std::uint8_t* p) {
    return static_cast<std::uint64_t>(vq_read_u32(p)) |
           (static_cast<std::uint64_t>(vq_read_u32(p + 4)) << 32);
}

inline float vq_e4m3(unsigned char code) {
    const int magnitude = code & 0x7F;
    const float sign = (code & 0x80) ? -1.0f : 1.0f;
    if (magnitude == 0) return 0.0f;
    if (magnitude == 0x7F) return std::nanf("");
    const int exponent = (code >> 3) & 0xF;
    const int mantissa = code & 7;
    const float value = exponent == 0
                            ? static_cast<float>(mantissa) * 0.001953125f
                            : (1.0f + static_cast<float>(mantissa) / 8.0f) *
                                  std::ldexp(1.0f, exponent - 7);
    return sign * value;
}

inline float vq_f16_to_float(std::uint16_t bits) {
    const int sign = (bits & 0x8000) ? -1 : 1;
    const int exp = (bits >> 10) & 0x1F;
    const int mant = bits & 0x3FF;
    if (exp == 0) return sign * static_cast<float>(mant) * std::ldexp(1.0f, -24);
    if (exp == 0x1F) return mant ? std::nanf("") : sign * INFINITY;
    return sign * (1.0f + static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, exp - 15);
}

inline std::uint16_t vq_bf16_rn(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline std::vector<std::uint16_t> vq_ds41_dequant_oracle(const std::vector<std::uint8_t>& blob,
                                                         int expert, int matrix, int rows,
                                                         int cols) {
    const std::uint64_t payload = vq_read_u64(blob.data() + 16 + 24 * expert + 8 * matrix);
    const std::uint8_t* p = blob.data() + payload;
    const int flags = static_cast<int>(vq_read_u32(p + 16));
    const std::uint64_t cb_off = vq_read_u64(p + 24);
    const int nidx = cols / 8;
    const int mrow = (12 * nidx + 7) / 8;
    const bool has_plane = (flags & 2) != 0;
    const int prow = has_plane ? (nidx + 7) / 8 : 0;
    const std::uint8_t* gains = p + 32;
    const std::uint8_t* main = gains + 2 * rows;
    const std::uint8_t* plane = main + static_cast<std::size_t>(rows) * mrow;
    const std::uint8_t* cb = blob.data() + cb_off;
    std::vector<std::uint16_t> out(static_cast<std::size_t>(cols) * rows, 0);
    for (int r = 0; r < rows; ++r) {
        const float gain = vq_f16_to_float(static_cast<std::uint16_t>(
            gains[2 * r] | (gains[2 * r + 1] << 8)));
        const std::uint8_t* mrow_p = main + static_cast<std::size_t>(r) * mrow;
        const std::uint8_t* prow_p = plane + static_cast<std::size_t>(r) * prow;
        for (int k = 0; k < nidx; ++k) {
            const int bit = 12 * k;
            const std::uint32_t word =
                static_cast<std::uint32_t>(mrow_p[bit / 8]) |
                (static_cast<std::uint32_t>(mrow_p[bit / 8 + 1]) << 8);
            std::uint32_t idx = (word >> (bit % 8)) & 0xFFFU;
            if (has_plane)
                idx |= static_cast<std::uint32_t>((prow_p[k / 8] >> (k % 8)) & 1U) << 12;
            const std::uint8_t* codeword = cb + 8 * idx;
            for (int d = 0; d < 8; ++d) {
                const float v = vq_e4m3(codeword[d]) * gain;
                out[static_cast<std::size_t>(8 * k + d) +
                    static_cast<std::size_t>(cols) * r] = vq_bf16_rn(v);
            }
        }
    }
    return out;
}

}  // namespace infernix::ops::test
