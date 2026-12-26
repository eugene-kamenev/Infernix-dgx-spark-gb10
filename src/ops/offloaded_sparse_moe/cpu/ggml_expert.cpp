#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"

#include "core/ggml_format.h"
#include "ops/ggml/ggml_a8.h"
#include "ops/offloaded_sparse_moe/cpu/fp8_expert.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ops/offloaded_sparse_moe/cpu/neon_mad.h"

#if defined(INFERNIX_CPU_NEON)
#    define INFERNIX_GGML_NEON 1
#endif

namespace infernix::ops::offloaded_moe {
namespace {

// Slices per block (the period of the d words).
constexpr int block_slices(QType q) { return q == QType::GGML_IQ4_NL ? 1 : q == QType::GGML_Q2_0 ? 2 : 8; }

// The slice's X values from its limbs.
void limbs_to_x(const CpuLimbSlice& l, std::int32_t (&x)[32]) {
    for (int e = 0; e < 32; ++e) { x[e] = static_cast<std::int32_t>(l.hi[e]) * 2048 + l.lo[e]; }
}

// ------------------------------------------------------------------------------------- scalar

// The reference form: ggml_exact.h's chunks and terms, chunk by chunk.
template <QType F>
void row_sums_scalar(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int ncols, ggml::I128* r) {
    constexpr int kBlockSlices = block_slices(F);
    constexpr int kBlockBytes  = static_cast<int>(ggml_block_bytes(F));
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
        for (int c = 0; c < ncols; ++c) {
            ggml::I128 acc;
            for (int s = 0; s < slices; ++s) {
                std::int32_t x[32];
                limbs_to_x(columns[c][s], x);
                const std::uint8_t* block = w + static_cast<std::size_t>(s / kBlockSlices) * kBlockBytes;
                for (int p = 0; p < 4; ++p) {
                    ggml::accumulate(acc, ggml::chunk<F>(block, 4 * (s % kBlockSlices) + p), x + 8 * p);
                }
            }
            r[static_cast<std::size_t>(row - row_begin) * ncols + c] = acc;
        }
    }
}

#if defined(INFERNIX_GGML_NEON)

// ------------------------------------------------------------------------ NEON dot products
//
// A slice's 32 codes decode to two 16-byte vectors (elements 0-15 in q[0], 16-31 in q[1]). The
// sub-scales go into the codes (|code * sub| <= 127 * 32 = 4064, a signed 16-bit word), so a
// column's slice is a widening int16 multiply-add (smlal) against its two limb planes, folded into
// one int32x4 accumulator per plane.

struct Decoded {
    int8x16_t q[2]; // 32 signed byte codes, element e in byte e of q[e / 16]
    int sub0, sub1; // elements 0-15, 16-31
    std::uint16_t d;
};

inline std::uint16_t u16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline std::uint32_t u32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Byte e (0-7: bits 8h+0..8h+7 below, 8-15: bits 8h+8..8h+15) : 0xFF where that bit of `bits` is
// set. vtstq gives all-ones for a nonzero AND, so the per-byte test is one instruction.
inline void apply_signs(int8x16_t (&q)[2], std::uint32_t bits) {
    const uint8x16_t lane_bits = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    for (int h = 0; h < 2; ++h) {
        const std::uint8_t b0 = static_cast<std::uint8_t>(bits >> (16 * h));
        const std::uint8_t b1 = static_cast<std::uint8_t>(bits >> (16 * h + 8));
        const uint8x16_t src  = vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1));
        const int8x16_t mask  = vreinterpretq_s8_u8(vtstq_u8(src, lane_bits));
        // (g ^ mask) - mask negates the byte where mask is 0xFF, exactly as _mm256_sub_epi8.
        q[h] = vsubq_s8(veorq_s8(q[h], mask), mask);
    }
}

// kvalues_iq4nl of 16 bytes' low nibbles (q[0]) and high nibbles (q[1]).
inline void iq4nl_codes(int8x16_t (&q)[2], const std::uint8_t* qs) {
    const int8x16_t table = vld1q_s8(ggml::k_kvalues_iq4nl);
    const uint8x16_t v    = vld1q_u8(qs);
    q[0]                  = vqtbl1q_s8(table, vandq_u8(v, vdupq_n_u8(0x0F)));
    q[1]                  = vqtbl1q_s8(table, vshrq_n_u8(v, 4));
}

// Eight little-endian 32-bit grid entries (4 codes each) as the slice's 32 codes.
inline void codes_u32(int8x16_t (&q)[2], const std::uint32_t* g) {
    q[0] = vreinterpretq_s8_u32(vld1q_u32(g));
    q[1] = vreinterpretq_s8_u32(vld1q_u32(g + 4));
}

// Four little-endian 64-bit grid entries (8 codes each) as the slice's 32 codes.
inline void codes_u64(int8x16_t (&q)[2], const std::uint64_t* g) {
    q[0] = vreinterpretq_s8_u64(vld1q_u64(g));
    q[1] = vreinterpretq_s8_u64(vld1q_u64(g + 2));
}

// The IQ grid entries are read by scalar loads rather than gathers, which are microcoded and slow
// on hybrid CPUs' efficiency cores.
template <QType F>
inline Decoded decode(const std::uint8_t* row, int s) {
    Decoded o;
    if constexpr (F == QType::GGML_IQ4_NL) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s) * 18;
        o.d    = u16(b);
        o.sub0 = o.sub1 = 1;
        iq4nl_codes(o.q, b + 2);
    } else if constexpr (F == QType::GGML_IQ4_XS) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 136;
        const int ib          = s % 8;
        o.d                   = u16(b);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((u16(b + 2) >> (2 * ib)) & 3) << 4);
        o.sub0 = o.sub1 = ls - 32;
        iq4nl_codes(o.q, b + 8 + 16 * ib);
    } else if constexpr (F == QType::GGML_Q2_0) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 2) * 18;
        o.d    = u16(b);
        o.sub0 = o.sub1 = 1;
        std::uint64_t q;
        std::memcpy(&q, b + 2 + 8 * (s % 2), 8);
        // Element 4i + j is bits 2j of byte i, minus 1.
        std::int8_t c[32];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                c[4 * i + j] = static_cast<std::int8_t>(((q >> (8 * i + 2 * j)) & 3U) - 1U);
            }
        }
        o.q[0] = vld1q_s8(c);
        o.q[1] = vld1q_s8(c + 16);
    } else if constexpr (F == QType::GGML_IQ3_S) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 110;
        const int sb          = s % 8;
        o.d                   = u16(b);
        o.sub0 = o.sub1        = 2 * ((b[106 + sb / 2] >> (4 * (sb % 2))) & 0xF) + 1;
        // Entry k: qs[k] | bit k of qh << 8.
        const std::uint8_t* qs = b + 2 + 8 * sb;
        const unsigned qh      = b[66 + sb];
        std::uint32_t g[8];
        for (int k = 0; k < 8; ++k) { g[k] = ggml::k_iq3s_grid[qs[k] | (((qh >> k) & 1U) << 8)]; }
        codes_u32(o.q, g);
        apply_signs(o.q, u32(b + 74 + 4 * sb));
    } else if constexpr (F == QType::GGML_IQ3_XXS) {
        const std::uint8_t* b   = row + static_cast<std::size_t>(s / 8) * 98;
        const int ib            = s % 8;
        o.d                     = u16(b);
        const std::uint32_t aux = u32(b + 66 + 4 * ib);
        o.sub0 = o.sub1 = 2 * static_cast<int>(aux >> 28) + 1;
        const std::uint8_t* qs = b + 2 + 8 * ib;
        std::uint32_t g[8];
        for (int k = 0; k < 8; ++k) { g[k] = ggml::k_iq3xxs_grid[qs[k]]; }
        codes_u32(o.q, g);
        const std::uint32_t signs = static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[aux & 127]) |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 7) & 127]) << 8 |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 14) & 127]) << 16 |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 21) & 127]) << 24;
        apply_signs(o.q, signs);
    } else if constexpr (F == QType::GGML_IQ2_S) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 82;
        const int ib          = s % 8;
        o.d                   = u16(b);
        const int sc          = b[74 + ib];
        o.sub0                = 2 * (sc & 0xF) + 1;
        o.sub1                = 2 * (sc >> 4) + 1;
        const std::uint8_t* qs = b + 2 + 4 * ib;
        const unsigned qh      = b[66 + ib];
        const int i0 = qs[0] | ((qh << 8) & 0x300), i1 = qs[1] | ((qh << 6) & 0x300);
        const int i2 = qs[2] | ((qh << 4) & 0x300), i3 = qs[3] | ((qh << 2) & 0x300);
        const std::uint64_t g[4] = {ggml::k_iq2s_grid[i0], ggml::k_iq2s_grid[i1], ggml::k_iq2s_grid[i2],
                                    ggml::k_iq2s_grid[i3]};
        codes_u64(o.q, g);
        apply_signs(o.q, u32(b + 34 + 4 * ib));
    }
    return o;
}

// The slice's 32 weights (code * sub) as int16: elements 0-15 from sub0 (w[0], w[1]), 16-31 from
// sub1 (w[2], w[3]).
struct Weights {
    int16x8_t w[4];
};

inline Weights scaled(const Decoded& d) {
    const int16x8_t s0 = vdupq_n_s16(static_cast<short>(d.sub0));
    const int16x8_t s1 = vdupq_n_s16(static_cast<short>(d.sub1));
    return {{vmulq_s16(vmovl_s8(vget_low_s8(d.q[0])), s0), vmulq_s16(vmovl_s8(vget_high_s8(d.q[0])), s0),
             vmulq_s16(vmovl_s8(vget_low_s8(d.q[1])), s1), vmulq_s16(vmovl_s8(vget_high_s8(d.q[1])), s1)}};
}

// Slices per unit (one int32 accumulation), and units per block.
template <QType F>
inline constexpr int kUnitSlices = F == QType::GGML_IQ4_NL ? 1 : F == QType::GGML_Q2_0 ? 2 : 4;

// accumulate acc += sum(w * x) over the eight int16 lanes of one register. Folding both halves
// into the same four lanes keeps one accumulator per plane: its lanes hold disjoint products, so
// the eventual vaddvq total is the exact integer sum (|w * x| <= 4064 * 2047 per element).
inline void mad(int32x4_t& acc, int16x8_t w, const std::int16_t* x) {
    const int16x8_t xl = vld1q_s16(x);
    acc                = vmlal_s16(acc, vget_low_s16(w), vget_low_s16(xl));
    acc                = vmlal_high_s16(acc, w, xl);
}

// Rows [row_begin, row_end) against NC columns. Each unit's lane vectors reduce immediately (one
// vaddvq per plane), and each
// block's exact P = 2048 sum(w * hi) + sum(w * lo) (int64) enters R as mant(d) * P * 2^(e(d) - 1).
template <QType F, int NC>
void row_sums_neon_n(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int c0, int ncols, ggml::I128* r) {
    constexpr int kUnit          = kUnitSlices<F>;
    constexpr int kUnitsPerBlock = block_slices(F) / kUnit;
    const int units              = slices / kUnit;
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
        ggml::I128 out[NC];
        std::uint16_t block_d = 0;
        std::int64_t block_p[NC];
        for (int k = 0; k < NC; ++k) { block_p[k] = 0; }
        for (int u = 0; u < units; ++u) {
            int32x4_t acc_lo[NC], acc_hi[NC];
            for (int k = 0; k < NC; ++k) { acc_lo[k] = acc_hi[k] = vdupq_n_s32(0); }
            for (int j = 0; j < kUnit; ++j) {
                const int s      = u * kUnit + j;
                const Decoded dw = decode<F>(w, s);
                const Weights sw = scaled(dw);
                block_d          = dw.d;
                for (int k = 0; k < NC; ++k) {
                    const CpuLimbSlice& l = columns[c0 + k][s];
                    for (int i = 0; i < 4; ++i) {
                        mad(acc_lo[k], sw.w[i], l.lo + 8 * i);
                        mad(acc_hi[k], sw.w[i], l.hi + 8 * i);
                    }
                }
            }
            for (int k = 0; k < NC; ++k) {
                block_p[k] += static_cast<std::int64_t>(vaddvq_s32(acc_hi[k])) * 2048 + vaddvq_s32(acc_lo[k]);
            }
            if ((u + 1) % kUnitsPerBlock == 0 || u + 1 == units) {
                std::int64_t mant;
                int shift;
                bool negative;
                ggml::f16_parts(block_d, mant, shift, negative);
                for (int k = 0; k < NC; ++k) {
                    ggml::add_shifted(out[k], (negative ? -mant : mant) * block_p[k], shift);
                    block_p[k] = 0;
                }
            }
        }
        for (int k = 0; k < NC; ++k) { r[static_cast<std::size_t>(row - row_begin) * ncols + c0 + k] = out[k]; }
    }
}

template <QType F>
void row_sums_neon(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                   const CpuLimbSlice* const* columns, int ncols, ggml::I128* r) {
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        switch (std::min(4, ncols - c0)) {
        case 1: row_sums_neon_n<F, 1>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r); break;
        case 2: row_sums_neon_n<F, 2>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r); break;
        case 3: row_sums_neon_n<F, 3>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r); break;
        default: row_sums_neon_n<F, 4>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r); break;
        }
    }
}

#endif // INFERNIX_GGML_NEON


// The row-sum dispatch: the NEON route on aarch64, the scalar reference otherwise.
template <QType F>
void row_sums_format(CpuIsa isa, const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int ncols, ggml::I128* r) {
    switch (isa) {
#if defined(INFERNIX_GGML_NEON)
    case CpuIsa::kNeon: row_sums_neon<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r); return;
#endif
    default:
        row_sums_scalar<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r);
        return;
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_moe ggml: ") + message); }
}

// ======================================================================= the 8-bit activation route
//
// ggml_expert.h's a8 functions (design §19.3.31; ops/ggml/ggml_a8.h; the GPU's cuda/ggml_expert_a8.cuh). The
// weight decode is the exact route's (decode<F>; ggml_exact.h's chunks on the scalar route), so the codes,
// sub-scales and scale words are the GPU's (ggml_dp4a.cuh's fast::slice). A slice's isum is an exact int32 in
// any order and any ISA: 32 terms of |code * sub| <= 4064 times |q| <= 127, |isum| < 2^24, so fl32(isum) is
// exact too. The binary32 part is the canonical sequence per slice, m = fl32(isum * d_x) then
// fma(m, d_w, partial), slice s into partial s % P in ascending s from +0, then the butterfly: the vector
// routes keep partial p in lane p, so each lane runs exactly that sequence (IEEE mul and fma, never
// reassociated or contracted further).

namespace a8 = ggml::a8;

static_assert(a8::kGateUpPartials == 16 && kGgmlXSlices == 5 * a8::kGateUpPartials,
              "a gate/up row is five groups of 16 slices, slice j of a group in partial j");
static_assert(a8::kDownPartials == 4 && kGgmlHSlices == 5 * a8::kDownPartials,
              "a down row is five groups of 4 slices, slice j of a group in partial j");
constexpr int kHGroups = kGgmlHSlices / a8::kDownPartials; // 5

// The formats whose sub-scales are all 1: their weights are their codes.
template <QType F>
inline constexpr bool kUnitSub = F == QType::GGML_IQ4_NL || F == QType::GGML_Q2_0;

// A row's BF16 output from its sum p_0 (the kernels' f32_to_bf16_rn(output_f32(p_0, kappa))).
template <QType F>
inline std::uint16_t a8_output(float p0) {
    return canon::f32_to_bf16_rn(a8::output_f32(p0, ggml::kappa_log2(F)));
}

// ggml_a8.h's butterfly over P partials: p_i = p_i + p_(i + o), o = P / 2 .. 1 (i < o); the sum in p_0.
template <int P>
inline float a8_butterfly(float (&p)[P]) {
    for (int o = P / 2; o >= 1; o /= 2) {
        for (int i = 0; i < o; ++i) { p[i] = canon::add_rn(p[i], p[i + o]); }
    }
    return p[0];
}

// The 8-bit route's pairs: the exact route's GGUF pairs (block-FP8 banks keep their own route).
bool a8_supported(const GgmlExpertFormat& format) {
    return format.gate_up != QType::FP8_E4M3FN_B128 && ggml_cpu_supported(format);
}

// ---------------------------------------------------------------------------------- a8, scalar

// Slice s of a row: its 32 weights code * sub (ggml_exact.h's chunks) and its block's scale word.
template <QType F>
std::uint16_t a8_slice_weights(const std::uint8_t* row, int s, std::int32_t (&w)[32]) {
    constexpr int kBlockSlices = block_slices(F);
    constexpr int kBlockBytes  = static_cast<int>(ggml_block_bytes(F));
    const std::uint8_t* block  = row + static_cast<std::size_t>(s / kBlockSlices) * kBlockBytes;
    std::uint16_t d            = 0;
    for (int p = 0; p < 4; ++p) {
        const ggml::Chunk c = ggml::chunk<F>(block, 4 * (s % kBlockSlices) + p);
        for (int j = 0; j < 8; ++j) { w[8 * p + j] = c.code[j] * c.sub; }
        d = c.d;
    }
    return d;
}

// The reference form: rows [row_begin, row_end) of a matrix of F rows (`slices` slices each, P partials)
// against ncols columns, every slice decoded once; out[(row - row_begin) * ncols + c] is the row's p_0.
template <QType F, int P>
void a8_rows_scalar(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                    const CpuA8Slice* const* x, int ncols, float* out) {
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
        float part[kMaxColumns][P] = {};
        for (int s = 0; s < slices; ++s) {
            std::int32_t ws[32];
            const float wd = a8::f16_to_f32(a8_slice_weights<F>(w, s, ws));
            for (int c = 0; c < ncols; ++c) {
                const CpuA8Slice& xs = x[c][s];
                std::int32_t isum    = 0;
                for (int e = 0; e < 32; ++e) { isum += ws[e] * xs.q[e]; }
                part[c][s % P] = a8::add_term(part[c][s % P], isum, xs.d, wd);
            }
        }
        for (int c = 0; c < ncols; ++c) { out[static_cast<std::size_t>(row - row_begin) * ncols + c] = a8_butterfly(part[c]); }
    }
}

template <QType F>
void a8_gate_up_scalar(const std::uint8_t* record, int row_bytes, const CpuA8Slice* const* x, int ncols, int i_begin,
                       int i_end, std::uint16_t* const* h) {
    constexpr int kRows = 16;
    float g[kRows * kMaxColumns], u[kRows * kMaxColumns];
    const std::uint8_t* up = record + static_cast<std::size_t>(kIntermediate) * row_bytes;
    for (int i0 = i_begin; i0 < i_end; i0 += kRows) {
        const int i1 = std::min(i_end, i0 + kRows);
        a8_rows_scalar<F, a8::kGateUpPartials>(record, row_bytes, kGgmlXSlices, i0, i1, x, ncols, g);
        a8_rows_scalar<F, a8::kGateUpPartials>(up, row_bytes, kGgmlXSlices, i0, i1, x, ncols, u);
        for (int i = i0; i < i1; ++i) {
            for (int c = 0; c < ncols; ++c) {
                const std::size_t at = static_cast<std::size_t>(i - i0) * ncols + c;
                h[c][i]              = canon::swiglu_bf16(a8_output<F>(g[at]), a8_output<F>(u[at]));
            }
        }
    }
}

template <QType F>
void a8_down_scalar(const std::uint8_t* down, int row_bytes, const CpuA8Slice* const* h, int ncols, int row_begin,
                    int row_end, std::uint16_t* const* y) {
    constexpr int kRows = 32;
    float r[kRows * kMaxColumns];
    for (int r0 = row_begin; r0 < row_end; r0 += kRows) {
        const int r1 = std::min(row_end, r0 + kRows);
        a8_rows_scalar<F, a8::kDownPartials>(down, row_bytes, kGgmlHSlices, r0, r1, h, ncols, r);
        for (int row = r0; row < r1; ++row) {
            for (int c = 0; c < ncols; ++c) { y[c][row] = a8_output<F>(r[static_cast<std::size_t>(row - r0) * ncols + c]); }
        }
    }
}


// ------------------------------------------------------------------------------- a8, dispatch

template <QType F>
void a8_gate_up_format(CpuIsa isa, const std::uint8_t* record, int row_bytes, const CpuA8Slice* const* x, int ncols,
                       int i_begin, int i_end, std::uint16_t* const* h) {
    a8_gate_up_scalar<F>(record, row_bytes, x, ncols, i_begin, i_end, h);
}

template <QType F>
void a8_down_format(CpuIsa isa, const std::uint8_t* down, int row_bytes, const CpuA8Slice* const* h, int ncols,
                    int row_begin, int row_end, std::uint16_t* const* y) {
    a8_down_scalar<F>(down, row_bytes, h, ncols, row_begin, row_end, y);
}

} // namespace

bool ggml_cpu_supported(const GgmlExpertFormat& format) noexcept {
    if (format.gate_up == QType::FP8_E4M3FN_B128) { // fp8_expert.cpp
        return format.down == QType::FP8_E4M3FN_B128 && format.gate_row_bytes == kHidden &&
               format.down_row_bytes == kIntermediate;
    }
    const bool gate_up = format.gate_up == QType::GGML_IQ2_S || format.gate_up == QType::GGML_IQ3_XXS ||
                         format.gate_up == QType::GGML_IQ3_S || format.gate_up == QType::GGML_IQ4_XS;
    const bool down    = format.down == QType::GGML_IQ4_NL || format.down == QType::GGML_Q2_0;
    return gate_up && down &&
           format.gate_row_bytes == kHidden / ggml_block_elems(format.gate_up) * ggml_block_bytes(format.gate_up) &&
           format.down_row_bytes == kIntermediate / ggml_block_elems(format.down) * ggml_block_bytes(format.down);
}

int ggml_encode_column(const std::uint16_t* v, int n, CpuLimbSlice* out) {
    require(n % 32 == 0, "a column is whole 32-element slices");
    const int emax = canon::a16_column_exponent(v, n);
    for (int j = 0; j < n; ++j) {
        const std::int32_t x = emax == canon::kA16NonFinite ? 0 : canon::a16_value(v[j], emax);
        CpuLimbSlice& l      = out[j / 32];
        l.lo[j % 32] = static_cast<std::int16_t>(x & 2047);
        l.hi[j % 32] = static_cast<std::int16_t>(x >> 11);
    }
    return emax;
}

void ggml_row_sums(CpuIsa isa, QType format, const std::uint8_t* matrix, int row_bytes, int slices, int row_begin,
                   int row_end, const CpuLimbSlice* const* columns, int ncols, ggml::I128* r) {
    require(cpu_isa_supported(isa), "unsupported CPU ISA");
    require(ncols >= 1 && ncols <= kMaxColumns, "ncols must be in [1, 8]");
#define INFERNIX_GGML_FORMAT(Q)                                                                                        \
    case Q:                                                                                                            \
        require(slices % (block_slices(Q) > 4 ? 4 : block_slices(Q)) == 0, "K is not whole units");                  \
        row_sums_format<Q>(isa, matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r);                     \
        return;
    switch (format) {
        INFERNIX_GGML_FORMAT(QType::GGML_IQ2_S)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ3_XXS)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ3_S)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ4_XS)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ4_NL)
        INFERNIX_GGML_FORMAT(QType::GGML_Q2_0)
    default:
        throw std::invalid_argument("offloaded_moe ggml: not an expert format of the CPU route");
    }
#undef INFERNIX_GGML_FORMAT
}

void ggml_gate_up(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format,
                  const CpuLimbSlice* const* x, const int* x_emax, int ncols, int i_begin, int i_end,
                  std::uint16_t* const* h) {
    if (format.gate_up == QType::FP8_E4M3FN_B128) {
        fp8_gate_up(isa, record, x, x_emax, ncols, i_begin, i_end, h);
        return;
    }
    constexpr int kUnit = 16;
    ggml::I128 g[kUnit * kMaxColumns], u[kUnit * kMaxColumns];
    const int row_bytes = static_cast<int>(format.gate_row_bytes);
    const std::uint8_t* up = record + static_cast<std::size_t>(kIntermediate) * row_bytes;
    for (int i0 = i_begin; i0 < i_end; i0 += kUnit) {
        const int i1 = std::min(i_end, i0 + kUnit);
        ggml_row_sums(isa, format.gate_up, record, row_bytes, kGgmlXSlices, i0, i1, x, ncols, g);
        ggml_row_sums(isa, format.gate_up, up, row_bytes, kGgmlXSlices, i0, i1, x, ncols, u);
        for (int i = i0; i < i1; ++i) {
            for (int c = 0; c < ncols; ++c) {
                const std::size_t at = static_cast<std::size_t>(i - i0) * ncols + c;
                h[c][i] = canon::swiglu_bf16(ggml::output_bf16(g[at], x_emax[c], format.gate_up),
                                             ggml::output_bf16(u[at], x_emax[c], format.gate_up));
            }
        }
    }
}

void ggml_down(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, const CpuLimbSlice* const* h,
               const int* h_emax, int ncols, int row_begin, int row_end, std::uint16_t* const* y) {
    if (format.down == QType::FP8_E4M3FN_B128) {
        fp8_down(isa, record, h, h_emax, ncols, row_begin, row_end, y);
        return;
    }
    constexpr int kRows = 32;
    ggml::I128 r[kRows * kMaxColumns];
    const std::uint8_t* down = record + 2 * static_cast<std::size_t>(kIntermediate) * format.gate_row_bytes;
    for (int r0 = row_begin; r0 < row_end; r0 += kRows) {
        const int r1 = std::min(row_end, r0 + kRows);
        ggml_row_sums(isa, format.down, down, static_cast<int>(format.down_row_bytes), kGgmlHSlices, r0, r1, h, ncols, r);
        for (int row = r0; row < r1; ++row) {
            for (int c = 0; c < ncols; ++c) {
                y[c][row] = ggml::output_bf16(r[static_cast<std::size_t>(row - r0) * ncols + c], h_emax[c], format.down);
            }
        }
    }
}

void ggml_expert_forward(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, int ncols,
                         const std::uint16_t* const* x, std::uint16_t* const* y) {
    require(ncols >= 1 && ncols <= kMaxColumns && ggml_cpu_supported(format), "unsupported expert or width");
    static thread_local CpuLimbSlice xs[kMaxColumns][kGgmlXSlices], hs[kMaxColumns][kGgmlHSlices];
    static thread_local std::uint16_t hv[kMaxColumns][kIntermediate];
    int x_emax[kMaxColumns], h_emax[kMaxColumns];
    const CpuLimbSlice* xp[kMaxColumns];
    const CpuLimbSlice* hp[kMaxColumns];
    std::uint16_t* hvp[kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        x_emax[c] = ggml_encode_column(x[c], kHidden, xs[c]);
        xp[c]     = xs[c];
        hvp[c]    = hv[c];
    }
    ggml_gate_up(isa, record, format, xp, x_emax, ncols, 0, kIntermediate, hvp);
    for (int c = 0; c < ncols; ++c) {
        h_emax[c] = ggml_encode_column(hv[c], kIntermediate, hs[c]);
        hp[c]     = hs[c];
    }
    ggml_down(isa, record, format, hp, h_emax, ncols, 0, kHidden, y);
}

void ggml_a8_encode_column(const std::uint16_t* v, int n, CpuA8Slice* out) {
    require(n % 32 == 0, "a column is whole 32-element slices");
    for (int s = 0; s < n / 32; ++s) {
        const std::uint16_t* e = v + static_cast<std::size_t>(s) * 32;
        unsigned key           = 0;
        for (int j = 0; j < 32; ++j) { key = std::max(key, static_cast<unsigned>(e[j] & 0x7FFFU)); }
        const a8::SliceScale scale = a8::slice_scale(key);
        CpuA8Slice& o              = out[s];
        std::int32_t sum           = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = a8::code(e[j], scale.inv);
            o.q[j]      = static_cast<std::int16_t>(q);
            sum += q;
        }
        o.d   = scale.d;
        o.sum = sum;
    }
}

void ggml_a8_gate_up(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, const CpuA8Slice* const* x,
                     int ncols, int i_begin, int i_end, std::uint16_t* const* h) {
    require(cpu_isa_supported(isa), "unsupported CPU ISA");
    require(a8_supported(format), "not a GGUF expert pair of the 8-bit route");
    require(ncols >= 1 && ncols <= kMaxColumns && 0 <= i_begin && i_begin <= i_end && i_end <= kIntermediate,
            "8-bit gate/up: width or intermediates out of range");
    const int row_bytes = static_cast<int>(format.gate_row_bytes);
    switch (format.gate_up) {
    case QType::GGML_IQ2_S:
        a8_gate_up_format<QType::GGML_IQ2_S>(isa, record, row_bytes, x, ncols, i_begin, i_end, h);
        return;
    case QType::GGML_IQ3_XXS:
        a8_gate_up_format<QType::GGML_IQ3_XXS>(isa, record, row_bytes, x, ncols, i_begin, i_end, h);
        return;
    case QType::GGML_IQ3_S:
        a8_gate_up_format<QType::GGML_IQ3_S>(isa, record, row_bytes, x, ncols, i_begin, i_end, h);
        return;
    case QType::GGML_IQ4_XS:
        a8_gate_up_format<QType::GGML_IQ4_XS>(isa, record, row_bytes, x, ncols, i_begin, i_end, h);
        return;
    default: throw std::invalid_argument("offloaded_moe ggml: not a gate/up format of the 8-bit route");
    }
}

void ggml_a8_down(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, const CpuA8Slice* const* h,
                  int ncols, int row_begin, int row_end, std::uint16_t* const* y) {
    require(cpu_isa_supported(isa), "unsupported CPU ISA");
    require(a8_supported(format), "not a GGUF expert pair of the 8-bit route");
    require(ncols >= 1 && ncols <= kMaxColumns && 0 <= row_begin && row_begin <= row_end && row_end <= kHidden,
            "8-bit down: width or rows out of range");
    const std::uint8_t* down = record + 2 * static_cast<std::size_t>(kIntermediate) * format.gate_row_bytes;
    const int row_bytes      = static_cast<int>(format.down_row_bytes);
    switch (format.down) {
    case QType::GGML_IQ4_NL:
        a8_down_format<QType::GGML_IQ4_NL>(isa, down, row_bytes, h, ncols, row_begin, row_end, y);
        return;
    case QType::GGML_Q2_0: a8_down_format<QType::GGML_Q2_0>(isa, down, row_bytes, h, ncols, row_begin, row_end, y); return;
    default: throw std::invalid_argument("offloaded_moe ggml: not a down format of the 8-bit route");
    }
}

void ggml_a8_expert_forward(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, int ncols,
                            const std::uint16_t* const* x, std::uint16_t* const* y) {
    require(ncols >= 1 && ncols <= kMaxColumns && a8_supported(format), "unsupported expert or width");
    static thread_local CpuA8Slice xs[kMaxColumns][kGgmlXSlices], hs[kMaxColumns][kGgmlHSlices];
    static thread_local std::uint16_t hv[kMaxColumns][kIntermediate];
    const CpuA8Slice* xp[kMaxColumns];
    const CpuA8Slice* hp[kMaxColumns];
    std::uint16_t* hvp[kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        ggml_a8_encode_column(x[c], kHidden, xs[c]);
        xp[c]  = xs[c];
        hvp[c] = hv[c];
    }
    ggml_a8_gate_up(isa, record, format, xp, ncols, 0, kIntermediate, hvp);
    for (int c = 0; c < ncols; ++c) {
        ggml_a8_encode_column(hv[c], kIntermediate, hs[c]);
        hp[c] = hs[c];
    }
    ggml_a8_down(isa, record, format, hp, ncols, 0, kHidden, y);
}

} // namespace infernix::ops::offloaded_moe
