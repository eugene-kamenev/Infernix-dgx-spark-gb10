// Shared DQVL v3 blob fixture for the DeepSeek-V4.1 VQ decode tests (tools/artifact/codecs/
// vq_ds41.py, ds41_vq_format.py): a synthetic layer blob with magic/version/nexp, the u64
// slot[nexp][3] payload offsets, one E4M3FN codebook [K][8], and per (expert, matrix) a payload
// header (DQV3, dim 8, nc, rows, cols, flags, main_nbit 12, cb_off), f16 gains, the 12-bit
// LSB-first index stream and the optional 13th-bit plane.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::ops::test {

inline std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }

inline std::uint64_t align16(std::uint64_t x) { return (x + 15) & ~15ULL; }

inline void put_u16(std::vector<std::uint8_t>& b, std::size_t off, std::uint16_t v) {
    b[off] = static_cast<std::uint8_t>(v);
    b[off + 1] = static_cast<std::uint8_t>(v >> 8);
}
inline void put_u32(std::vector<std::uint8_t>& b, std::size_t off, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline void put_u64(std::vector<std::uint8_t>& b, std::size_t off, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}

struct Shape {
    int rows, cols;
};

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

// Build one DQVL v3 blob: header, codebook [K][8], then one payload per (expert, matrix).
inline std::vector<std::uint8_t> build_blob(std::uint32_t& state, int nexp, const std::vector<Shape>& shapes,
                                     int K, bool has_plane) {
    int nidx[3], mrow[3], prow[3];
    for (int w = 0; w < 3; ++w) {
        nidx[w] = shapes[w].cols / 8;
        mrow[w] = (12 * nidx[w] + 7) / 8;
        prow[w] = has_plane ? (nidx[w] + 7) / 8 : 0;
    }
    const std::uint64_t cb_off = align16(16 + 24 * static_cast<std::uint64_t>(nexp));
    const std::uint64_t body = align16(cb_off + 8 * static_cast<std::uint64_t>(K));
    std::vector<std::uint64_t> slot(static_cast<std::size_t>(nexp) * 3);
    std::uint64_t cursor = body;
    for (int e = 0; e < nexp; ++e)
        for (int w = 0; w < 3; ++w) {
            slot[static_cast<std::size_t>(e) * 3 + w] = cursor;
            cursor += 32 + 2 * shapes[w].rows +
                      static_cast<std::uint64_t>(shapes[w].rows) * mrow[w] +
                      static_cast<std::uint64_t>(shapes[w].rows) * prow[w] + 8;
        }
    std::vector<std::uint8_t> blob(cursor, 0);
    put_u32(blob, 0, 0x4C565144U);  // 'DQVL'
    put_u32(blob, 4, 3);
    put_u32(blob, 8, 0);  // layer
    put_u32(blob, 12, static_cast<std::uint32_t>(nexp));
    for (int e = 0; e < nexp; ++e)
        for (int w = 0; w < 3; ++w)
            put_u64(blob, 16 + 24 * static_cast<std::size_t>(e) + 8 * static_cast<std::size_t>(w),
                    slot[static_cast<std::size_t>(e) * 3 + w]);
    // E4M3FN codebook, avoiding the NaN codewords.
    for (int i = 0; i < K * 8; ++i) {
        std::uint8_t code = static_cast<std::uint8_t>(next(state) >> 21);
        if ((code & 0x7F) == 0x7F) code = 0x3C;
        blob[static_cast<std::size_t>(cb_off) + i] = code;
    }
    for (int e = 0; e < nexp; ++e)
        for (int w = 0; w < 3; ++w) {
            const int rows = shapes[w].rows, cols = shapes[w].cols;
            const std::uint64_t p = slot[static_cast<std::size_t>(e) * 3 + w];
            put_u32(blob, p + 0, 0x33565144U);  // 'DQV3'
            put_u16(blob, p + 4, 8);
            put_u16(blob, p + 6, static_cast<std::uint16_t>(K));
            put_u32(blob, p + 8, static_cast<std::uint32_t>(rows));
            put_u32(blob, p + 12, static_cast<std::uint32_t>(cols));
            put_u32(blob, p + 16, static_cast<std::uint32_t>(1 | (has_plane ? 2 : 0)));
            put_u32(blob, p + 20, 12);
            put_u64(blob, p + 24, cb_off);
            const std::uint64_t gains = p + 32;
            for (int r = 0; r < rows; ++r) {
                // finite f16 gain: exponent 1..14, random mantissa and sign.
                const std::uint32_t rnd = next(state);
                const std::uint16_t bits = static_cast<std::uint16_t>(
                    ((rnd & 0x8000u) | ((((rnd >> 16) % 14u) + 1u) << 10) | (rnd & 0x3FFu)));
                put_u16(blob, gains + 2 * static_cast<std::size_t>(r), bits);
            }
            const std::uint64_t main = gains + 2 * static_cast<std::uint64_t>(rows);
            const std::uint64_t plane = main + static_cast<std::uint64_t>(rows) * mrow[w];
            for (int r = 0; r < rows; ++r) {
                const std::uint64_t main_row = main + static_cast<std::uint64_t>(r) * mrow[w];
                const std::uint64_t plane_row = plane + static_cast<std::uint64_t>(r) * prow[w];
                for (int k = 0; k < nidx[w]; ++k) {
                    const std::uint32_t code =
                        static_cast<std::uint32_t>(next(state) % static_cast<std::uint32_t>(K));
                    for (int t = 0; t < 12; ++t) {
                        if ((code >> t) & 1U) {
                            const int bit = 12 * k + t;
                            blob[main_row + bit / 8] |= static_cast<std::uint8_t>(1u << (bit % 8));
                        }
                    }
                    if (has_plane && ((code >> 12) & 1U))
                        blob[plane_row + k / 8] |= static_cast<std::uint8_t>(1u << (k % 8));
                }
            }
        }
    return blob;
}

}  // namespace infernix::ops::test
