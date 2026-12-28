#pragma once

// Synthetic Hy4.1 Flash expert records (nvfp4_expert_rg16_v1, 1536 x 1536) and their independent FP64
// decode: the layout is re-derived here from tools/artifact/codecs/nvfp4_expert.py's description, not
// shared with the kernels.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace infernix::test::latent {

inline constexpr int kWidth               = 1536;
inline constexpr std::size_t kMatrixBytes = static_cast<std::size_t>(kWidth) * kWidth / 256 * 144;
inline constexpr std::size_t kRecordBytes = 3 * kMatrixBytes;

inline double e2m1(unsigned code) {
    static constexpr double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8U) != 0 ? -v[code & 7U] : v[code & 7U];
}
inline double e4m3(unsigned byte) {
    const int e = static_cast<int>(byte >> 3) & 15, m = static_cast<int>(byte & 7U);
    return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}

// Element (row, k) of the matrix of row groups at `matrix`.
inline double element(const std::uint8_t* matrix, int row, int k) {
    const std::uint8_t* unit = matrix + (static_cast<std::size_t>(row / 16) * (kWidth / 16) + k / 16) * 144;
    const int r = row % 16, kk = k % 16;
    const unsigned byte = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
    return e2m1(r < 8 ? byte & 15U : byte >> 4) * e4m3(unit[128 + r]);
}

struct Decoded { // row major [I][H], [I][H], [H][I], multipliers applied
    std::vector<double> gate, up, down;
};
inline Decoded decode(const std::uint8_t* record, const float* multipliers) {
    Decoded d;
    const std::size_t n = static_cast<std::size_t>(kWidth) * kWidth;
    d.gate.resize(n), d.up.resize(n), d.down.resize(n);
#pragma omp parallel for
    for (int i = 0; i < kWidth; ++i) {
        for (int k = 0; k < kWidth; ++k) {
            const std::size_t at = static_cast<std::size_t>(i) * kWidth + k;
            const int gate_up    = 2 * i; // rows interleave gate_i, up_i over the whole gate/up matrix
            d.gate[at] = element(record, gate_up, k) * multipliers[0];
            d.up[at]   = element(record, gate_up + 1, k) * multipliers[1];
            d.down[at] = element(record + 2 * kMatrixBytes, i, k) * multipliers[2];
        }
    }
    return d;
}

// Random codes with random scales in E4M3's upper normal range plus some subnormal, zero and maximal ones.
inline void random_record(std::uint8_t* record, std::mt19937_64& rng) {
    for (std::size_t unit = 0; unit < kRecordBytes / 144; ++unit) {
        auto* words = reinterpret_cast<std::uint64_t*>(record + 144 * unit);
        for (int i = 0; i < 16; ++i) { words[i] = rng(); }
        for (int i = 0; i < 16; ++i) {
            const std::uint64_t r = rng();
            record[144 * unit + 128 + i] = (r & 255U) == 0 ? static_cast<std::uint8_t>((r >> 8) % 8)       // 0, subnormal
                                         : (r & 255U) == 1 ? std::uint8_t{0x7E}                             // 448
                                                           : static_cast<std::uint8_t>(0x58 + (r >> 8) % 24); // 16 .. 120
        }
    }
}

} // namespace infernix::test::latent
