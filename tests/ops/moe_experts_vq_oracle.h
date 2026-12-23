// DeepSeek-V4.1 routed experts with the DQVL v3 decode against an FP64 oracle (ds41_ref.py
// Layer.moe; design §4). For every token column t and router slot j (expert e = idx[j, t],
// weight we = wt[j, t]):
//
//   g[r]   = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain1[r]) )     // gate
//   u[r]   = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain3[r]) )     // up
//   g' = min(g, lim);  u' = clamp(u, -lim, lim);  act = silu(g') * u'
//   wact   = bf16(we * act)          // f32 multiply then the BF16 boundary
//   aq     = act_quant(wact)         // MX8 blocks of 32 over the 2304 features
//   y_j[d] = bf16( sum_r aq[r] * bf16(e4m3(cb[r]) * gain2[d]) )
//   out[d,t] = bf16( sum_j y_j[d] )
//
// Layouts: xq BF16 [hidden, T]; idx I32 [topk, T]; wt FP32 [topk, T]; out BF16 [hidden, T].
// The weight matrices come from the exact DQVL v3 decode (vq_ds41_dequant_oracle).

#include "act_quant_oracle.h"
#include "vq_ds41_dequant_oracle.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace infernix::ops::test {

inline double mev_bf16_round(double v) {
    const float f = static_cast<float>(v);
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    const std::uint32_t b = bits >> 16;
    const std::uint32_t fb = b << 16;
    float r;
    std::memcpy(&r, &fb, 4);
    return static_cast<double>(r);
}

// Decode row `row` of an expert matrix (rows x cols, engine layout [cols, rows]) and return the
// BF16-valued weights as doubles: w[c] = bf16(e4m3(cb[idx]) * gain).
inline std::vector<double> mev_decoded_row(const std::vector<std::uint8_t>& blob, int expert,
                                           int matrix, int row, int rows, int cols) {
    std::vector<double> row_vals(static_cast<std::size_t>(cols));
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
    const double gain = vq_f16_to_float(static_cast<std::uint16_t>(
        gains[2 * row] | (gains[2 * row + 1] << 8)));
    const std::uint8_t* mrow_p = main + static_cast<std::size_t>(row) * mrow;
    const std::uint8_t* prow_p = plane + static_cast<std::size_t>(row) * prow;
    for (int k = 0; k < nidx; ++k) {
        const int bit = 12 * k;
        const std::uint32_t word =
            static_cast<std::uint32_t>(mrow_p[bit / 8]) |
            (static_cast<std::uint32_t>(mrow_p[bit / 8 + 1]) << 8);
        std::uint32_t idx = (word >> (bit % 8)) & 0xFFFU;
        if (has_plane)
            idx |= static_cast<std::uint32_t>((prow_p[k / 8] >> (k % 8)) & 1U) << 12;
        const std::uint8_t* codeword = cb + 8 * idx;
        for (int d = 0; d < 8; ++d)
            row_vals[static_cast<std::size_t>(8 * k + d)] =
                mev_bf16_round(static_cast<double>(vq_e4m3(codeword[d])) * gain);
    }
    return row_vals;
}

inline double mev_dot(const std::vector<double>& w, const std::vector<double>& x) {
    double acc = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) acc += w[i] * x[i];
    return acc;
}

inline std::vector<std::uint16_t> moe_experts_vq_oracle(
    const std::vector<std::uint16_t>& xq, const std::vector<std::int32_t>& idx,
    const std::vector<float>& wt, const std::vector<std::uint8_t>& blob, int topk, int columns,
    double limit, int hidden, int inter) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(hidden) * columns, 0);
    std::vector<double> acc(static_cast<std::size_t>(hidden));
    for (int t = 0; t < columns; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0);
        std::vector<double> xcol(static_cast<std::size_t>(hidden));
        for (int k = 0; k < hidden; ++k)
            xcol[static_cast<std::size_t>(k)] =
                static_cast<double>(act_quant_bf16_to_float(
                    xq[static_cast<std::size_t>(k) + static_cast<std::size_t>(hidden) * t]));
        for (int j = 0; j < topk; ++j) {
            const int e = idx[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t];
            const double we = static_cast<double>(wt[static_cast<std::size_t>(j) +
                                                       static_cast<std::size_t>(topk) * t]);
            std::vector<std::uint16_t> wact(static_cast<std::size_t>(inter));
            for (int r = 0; r < inter; ++r) {
                const double g = mev_bf16_round(mev_dot(
                    mev_decoded_row(blob, e, 0, r, inter, hidden), xcol));
                const double u = mev_bf16_round(mev_dot(
                    mev_decoded_row(blob, e, 1, r, inter, hidden), xcol));
                const double gc = g < limit ? g : limit;
                double uc = u;
                if (uc > limit) uc = limit;
                if (uc < -limit) uc = -limit;
                const double act = (gc / (1.0 + std::exp(-gc))) * uc;
                float prod = static_cast<float>(we * act);
                std::uint32_t bits;
                std::memcpy(&bits, &prod, 4);
                const std::uint32_t lsb = (bits >> 16) & 1U;
                bits += 0x7FFFU + lsb;
                wact[static_cast<std::size_t>(r)] = static_cast<std::uint16_t>(bits >> 16);
            }
            // MX8 act_quant of the weighted activation (blocks of 32 over the 2304 features).
            const std::vector<std::uint16_t> aq_bits =
                act_quant_oracle(wact, inter, 1, 32);
            std::vector<double> aq(static_cast<std::size_t>(inter));
            for (int r = 0; r < inter; ++r)
                aq[static_cast<std::size_t>(r)] =
                    act_quant_bf16_to_float(aq_bits[static_cast<std::size_t>(r)]);
            for (int d = 0; d < hidden; ++d) {
                const double y = mev_bf16_round(mev_dot(
                    mev_decoded_row(blob, e, 2, d, hidden, inter), aq));
                acc[static_cast<std::size_t>(d)] += y;
            }
        }
        for (int d = 0; d < hidden; ++d) {
            const double v = acc[static_cast<std::size_t>(d)];
            const float f = static_cast<float>(v);
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            const std::uint32_t lsb = (bits >> 16) & 1U;
            bits += 0x7FFFU + lsb;
            out[static_cast<std::size_t>(d) + static_cast<std::size_t>(hidden) * t] =
                static_cast<std::uint16_t>(bits >> 16);
        }
    }
    return out;
}

}  // namespace infernix::ops::test
