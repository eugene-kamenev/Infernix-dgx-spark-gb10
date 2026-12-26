#include "ops/offloaded_sparse_moe/cpu/w4a8_expert.h"

#include "ops/common/canonical_math.h"
#include "ops/ggml/ggml_a8.h"
#include "ops/offloaded_sparse_moe/cpu/neon_mad.h"
#include "ops/offloaded_sparse_moe/nvfp4_a8.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#    include <sys/auxv.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#    define INFERNIX_MOE_NEON 1
#endif

namespace infernix::ops::offloaded_moe {
namespace {

namespace a8 = ::infernix::ggml::a8;

// A row's partials at most (gate/up rows; down rows take nvfp4_a8::kDownPartials).
constexpr int kMaxPartials = nvfp4_a8::kGateUpPartials;
static_assert(nvfp4_a8::kDownPartials <= kMaxPartials);

// The vector variants' weights are c2 + kBias (unsigned bytes), so a block's dot with codes q is
// P_b + kBias * sum(q); CpuW4A8Slice::bias holds -kBias * sum(q).
constexpr int kBias = 12;

// Code nibble of row r (0..15) at k (0..15) inside one 144-byte unit (design §6.2).
inline unsigned unit_code(const std::uint8_t* unit, int r, int k) {
    const std::uint8_t byte = unit[32 * (k / 4) + 4 * (r % 8) + k % 4];
    return r < 8 ? (byte & 15U) : (byte >> 4);
}

// nvfp4_a8.h's butterfly over P partials: p_i = p_i + p_(i + o), o = P / 2 .. 1 (i < o); the sum in p_0.
inline float butterfly(float* p, int partials) {
    for (int o = partials / 2; o >= 1; o /= 2) {
        for (int i = 0; i < o; ++i) { p[i] = canon::add_rn(p[i], p[i + o]); }
    }
    return p[0];
}

// The reference form: each block's P_b from the codes themselves (no correction), its term
// (nvfp4_a8::add_block_term) into partial s % P in ascending s, block 2s then 2s + 1, from +0, then the butterfly.
void rows_scalar(const std::uint8_t* matrix, int blocks, int partials, int rg_begin, int rg_end,
                 const CpuW4A8Slice* const* acts, int ncols, float* out) {
    const int slices = blocks / 2;
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        for (int c = 0; c < ncols; ++c) {
            float part[16][kMaxPartials] = {}; // [row][partial]
            for (int s = 0; s < slices; ++s) {
                const CpuW4A8Slice& a = acts[c][s];
                for (int half = 0; half < 2; ++half) {
                    const std::uint8_t* unit =
                        matrix + (static_cast<std::size_t>(rg) * blocks + 2 * s + half) * kUnitBytes;
                    for (int r = 0; r < 16; ++r) {
                        std::int32_t p = 0; // |P_b| <= 12 * 16 * 127 < 2^15
                        for (int k = 0; k < 16; ++k) { p += canon::e2m1_x2(unit_code(unit, r, k)) * a.q[16 * half + k]; }
                        float& acc = part[r][s % partials];
                        acc        = nvfp4_a8::add_block_term(acc, p, a.d, unit[128 + r]);
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                out[(static_cast<std::size_t>(rg - rg_begin) * 16 + r) * ncols + c] = butterfly(part[r], partials);
            }
        }
    }
}


#if defined(INFERNIX_MOE_NEON)

inline void prefetch_unit(const std::uint8_t* unit, int distance) {
#if defined(_MSC_VER)
    (void)unit;
    (void)distance;
#else
    if (distance > 0) {
        const char* p = reinterpret_cast<const char*>(unit) + distance;
        __builtin_prefetch(p);
        __builtin_prefetch(p + 64);
        __builtin_prefetch(p + 128);
    }
#endif
}

constexpr std::array<std::int8_t, 16> kBiasedCodes = {12, 13, 14, 15, 16, 18, 20, 24,
                                                      12, 11, 10, 9,  8,  6,  4,  0};

inline std::int32_t code_word(const std::int8_t* codes, int q) {
    std::int32_t w;
    std::memcpy(&w, codes + 4 * q, 4);
    return w;
}

// The 16 per-row scales of a unit (16 e4m3 bytes at unit + 128) as four float32x4 for rows 0-3, 4-7,
// 8-11 and 12-15: m << (e - 1), or m when e == 0.
inline void unit_scales_f32(const std::uint8_t* s, float32x4_t (&out)[4]) {
    const uint16x8_t lo   = vmovl_u8(vld1_u8(s));
    const uint16x8_t hi   = vmovl_u8(vld1_u8(s + 8));
    const uint32x4_t g[4] = {vmovl_u16(vget_low_u16(lo)), vmovl_u16(vget_high_u16(lo)),
                             vmovl_u16(vget_low_u16(hi)), vmovl_u16(vget_high_u16(hi))};
    for (int i = 0; i < 4; ++i) {
        const uint32x4_t m    = vandq_u32(g[i], vdupq_n_u32(7));
        const uint32x4_t e    = vandq_u32(vshrq_n_u32(g[i], 3), vdupq_n_u32(15));
        const uint32x4_t norm =
            vshlq_u32(vorrq_u32(m, vdupq_n_u32(8)), vreinterpretq_s32_u32(vsubq_u32(e, vdupq_n_u32(1))));
        out[i] = vcvtq_f32_s32(vreinterpretq_s32_u32(vbslq_u32(vceqq_u32(e, vdupq_n_u32(0)), m, norm)));
    }
}

#define INFERNIX_NEON_ROWS_A8(NAME, MAD, TARGET)                                                      \
    template <int N>                                                                                  \
    TARGET void NAME(const std::uint8_t* matrix, int blocks, int partials, int rg_begin, int rg_end,  \
                     const CpuW4A8Slice* const* acts, float* out, int prefetch_bytes) {               \
        const int8x16_t lut   = vld1q_s8(kBiasedCodes.data());                                        \
        const uint8x16_t low4 = vdupq_n_u8(0x0F);                                                     \
        const int last        = partials - 1;                                                         \
        alignas(64) float acc[kMaxPartials][N][16];                                                   \
        for (int rg = rg_begin; rg < rg_end; ++rg) {                                                  \
            const std::uint8_t* units = matrix + static_cast<std::size_t>(rg) * blocks * kUnitBytes;  \
            for (int b = 0; b < blocks; ++b) {                                                        \
                const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kUnitBytes;          \
                prefetch_unit(unit, prefetch_bytes);                                                  \
                const int s      = b >> 1, half = b & 1;                                              \
                const bool fresh = half == 0 && s < partials;                                         \
                uint8x16_t w[4][4]; /* [2 * n + win][q]: rows 0-3, 4-7, 8-11, 12-15 */                \
                for (int q = 0; q < 4; ++q) {                                                         \
                    for (int win = 0; win < 2; ++win) {                                               \
                        const uint8x16_t raw = vld1q_u8(unit + 32 * q + 16 * win);                    \
                        w[win][q] = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(raw, low4)));        \
                        w[2 + win][q] = vreinterpretq_u8_s8(                                          \
                            vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(raw, 4), low4)));                     \
                    }                                                                                 \
                }                                                                                     \
                float32x4_t sw[4];                                                                    \
                unit_scales_f32(unit + 128, sw);                                                      \
                float(*part)[16] = acc[s & last];                                                     \
                for (int c = 0; c < N; ++c) {                                                         \
                    const CpuW4A8Slice& a    = acts[c][s];                                            \
                    const std::int8_t* codes = a.q + 16 * half;                                       \
                    int32x4_t p[4];                                                                   \
                    for (int g = 0; g < 4; ++g) { p[g] = vdupq_n_s32(a.bias[half]); }                 \
                    for (int q = 0; q < 4; ++q) {                                                     \
                        const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(code_word(codes, q)));   \
                        for (int g = 0; g < 4; ++g) { p[g] = MAD::mad(p[g], w[g][q], x); }            \
                    }                                                                                 \
                    const float32x4_t d = vdupq_n_f32(a.d);                                           \
                    for (int g = 0; g < 4; ++g) {                                                     \
                        float* at              = part[c] + 4 * g;                                     \
                        const float32x4_t base = fresh ? vdupq_n_f32(0.0F) : vld1q_f32(at);           \
                        const float32x4_t m    = vmulq_f32(vcvtq_f32_s32(p[g]), d);                   \
                        vst1q_f32(at, vfmaq_f32(base, m, sw[g]));                                     \
                    }                                                                                 \
                }                                                                                     \
            }                                                                                         \
            for (int o = partials / 2; o >= 1; o /= 2) {                                              \
                for (int i = 0; i < o; ++i) {                                                         \
                    for (int c = 0; c < N; ++c) {                                                     \
                        for (int g = 0; g < 4; ++g) {                                                 \
                            float* at = acc[i][c] + 4 * g;                                            \
                            vst1q_f32(at, vaddq_f32(vld1q_f32(at), vld1q_f32(acc[i + o][c] + 4 * g)));\
                        }                                                                             \
                    }                                                                                 \
                }                                                                                     \
            }                                                                                         \
            for (int r = 0; r < 16; ++r) {                                                            \
                for (int c = 0; c < N; ++c) {                                                         \
                    out[(static_cast<std::size_t>(rg - rg_begin) * 16 + r) * N + c] = acc[0][c][r];   \
                }                                                                                     \
            }                                                                                         \
        }                                                                                             \
    }

#if INFERNIX_CPU_I8MM
INFERNIX_NEON_ROWS_A8(rows_neon_i8mm, neon::I8mmMad, INFERNIX_I8MM_TARGET)
#endif
INFERNIX_NEON_ROWS_A8(rows_neon_asimd, neon::AsimdMad, /* baseline */)

#undef INFERNIX_NEON_ROWS_A8

#define INFERNIX_MOE_DISPATCH(CALL)                                                                   \
    switch (ncols) {                                                                                  \
    case 1: CALL(1); break;                                                                           \
    case 2: CALL(2); break;                                                                           \
    case 3: CALL(3); break;                                                                           \
    case 4: CALL(4); break;                                                                           \
    case 5: CALL(5); break;                                                                           \
    case 6: CALL(6); break;                                                                           \
    case 7: CALL(7); break;                                                                           \
    case 8: CALL(8); break;                                                                           \
    default: throw std::invalid_argument("offloaded_moe: ncols must be in [1, 8]");                   \
    }

bool has_i8mm() {
#if defined(__linux__) && INFERNIX_CPU_I8MM
    static const bool ok = [] {
        const unsigned long hwcap2 = getauxval(AT_HWCAP2);
#ifndef HWCAP2_I8MM
#    define HWCAP2_I8MM (1UL << 13)
#endif
        return (hwcap2 & HWCAP2_I8MM) != 0;
    }();
    return ok;
#else
    return false;
#endif
}

#endif // INFERNIX_MOE_NEON

} // namespace

void encode_a8_slices(const std::uint16_t* v, int slice_begin, int slice_end, CpuW4A8Slice* out) {
    for (int s = slice_begin; s < slice_end; ++s) {
        const std::uint16_t* e = v + static_cast<std::size_t>(s) * 32;
        unsigned key           = 0;
        for (int j = 0; j < 32; ++j) { key = std::max(key, static_cast<unsigned>(e[j] & 0x7FFFU)); }
        const a8::SliceScale scale = a8::slice_scale(key);
        CpuW4A8Slice& o            = out[s];
        std::int32_t sum[2]        = {};
        for (int j = 0; j < 32; ++j) {
            const int q = a8::code(e[j], scale.inv);
            o.q[j]      = static_cast<std::int8_t>(q);
            sum[j / 16] += q;
        }
        o.bias[0] = -kBias * sum[0];
        o.bias[1] = -kBias * sum[1];
        o.d       = scale.d;
    }
}

void rg16_rows_a8(CpuIsa isa, const std::uint8_t* matrix, int blocks, int partials, int rg_begin, int rg_end,
                  const CpuW4A8Slice* const* acts, int ncols, float* out, int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: ncols must be in [1, 8]"); }
    if (!cpu_isa_supported(isa)) { throw std::invalid_argument("offloaded_moe: unsupported CPU ISA"); }
    if (blocks < 2 || blocks % 2 != 0 || partials < 1 || partials > kMaxPartials || (partials & (partials - 1)) != 0 ||
        blocks / 2 < partials) {
        throw std::invalid_argument(
            "offloaded_moe: 8-bit rows take whole slices and 1-16 partials (a power of two) of at least one slice each");
    }
    switch (isa) {
    case CpuIsa::kScalar: rows_scalar(matrix, blocks, partials, rg_begin, rg_end, acts, ncols, out); return;
#if defined(INFERNIX_MOE_NEON)
    case CpuIsa::kNeon:
#if INFERNIX_CPU_I8MM
        if (has_i8mm()) {
#    define INFERNIX_CALL(n) rows_neon_i8mm<n>(matrix, blocks, partials, rg_begin, rg_end, acts, out, prefetch_bytes)
            INFERNIX_MOE_DISPATCH(INFERNIX_CALL)
#    undef INFERNIX_CALL
        } else {
#endif
#    define INFERNIX_CALL(n) rows_neon_asimd<n>(matrix, blocks, partials, rg_begin, rg_end, acts, out, prefetch_bytes)
            INFERNIX_MOE_DISPATCH(INFERNIX_CALL)
#    undef INFERNIX_CALL
#if INFERNIX_CPU_I8MM
        }
#endif
        return;
#endif
    default: break;
    }
    throw std::invalid_argument("offloaded_moe: unsupported CPU ISA");
}

void gate_up_units_a8(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const ExpertScales& scales,
                      const CpuW4A8Slice* const* x, int ncols, int unit_begin, int unit_end, std::uint16_t* const* h,
                      int prefetch_bytes) {
    float p0[32 * kMaxColumns]; // one unit's rows: no allocation on the miss path
    for (int u = unit_begin; u < unit_end; ++u) {
        // Unit u is row groups 2u, 2u+1: rows 32u..32u+31, gate_i at even rows, up_i at odd rows.
        rg16_rows_a8(isa, record, shape.gate_up_blocks(), nvfp4_a8::kGateUpPartials, 2 * u, 2 * u + 2, x, ncols, p0,
                     prefetch_bytes);
        for (int c = 0; c < ncols; ++c) {
            for (int i = 0; i < 16; ++i) {
                const std::uint16_t g = nvfp4_a8::row_output(p0[static_cast<std::size_t>(2 * i) * ncols + c], scales.alpha_gate);
                const std::uint16_t p = nvfp4_a8::row_output(p0[static_cast<std::size_t>(2 * i + 1) * ncols + c], scales.alpha_up);
                h[c][16 * u + i]      = canon::swiglu_bf16(g, p);
            }
        }
    }
}

void down_rows_a8(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const ExpertScales& scales,
                  const CpuW4A8Slice* const* h, int ncols, int rg_begin, int rg_end, std::uint16_t* const* y,
                  int prefetch_bytes) {
    float p0[16 * kMaxColumns]; // one row group at a time
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        rg16_rows_a8(isa, record + shape.gate_up_bytes(), shape.down_blocks(), nvfp4_a8::kDownPartials, rg, rg + 1, h,
                     ncols, p0, prefetch_bytes);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < ncols; ++c) {
                y[c][rg * 16 + r] = nvfp4_a8::row_output(p0[r * ncols + c], scales.alpha_down);
            }
        }
    }
}

void expert_forward_a8(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const ExpertScales& scales,
                       int ncols, const std::uint16_t* const* x, std::uint16_t* const* y, int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: ncols must be in [1, 8]"); }
    if (!registered_shape(shape)) { throw std::invalid_argument("offloaded_moe: unregistered expert geometry"); }
    const int x_slices = shape.hidden / 32, h_slices = shape.intermediate / 32;
    std::vector<CpuW4A8Slice> xs(static_cast<std::size_t>(ncols) * x_slices);
    std::vector<CpuW4A8Slice> hs(static_cast<std::size_t>(ncols) * h_slices);
    std::vector<std::uint16_t> hv(static_cast<std::size_t>(ncols) * shape.intermediate);
    const CpuW4A8Slice* x_ptr[kMaxColumns];
    const CpuW4A8Slice* h_ptr[kMaxColumns];
    std::uint16_t* hv_ptr[kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        encode_a8_slices(x[c], 0, x_slices, &xs[static_cast<std::size_t>(c) * x_slices]);
        x_ptr[c]  = &xs[static_cast<std::size_t>(c) * x_slices];
        h_ptr[c]  = &hs[static_cast<std::size_t>(c) * h_slices];
        hv_ptr[c] = &hv[static_cast<std::size_t>(c) * shape.intermediate];
    }
    gate_up_units_a8(isa, shape, record, scales, x_ptr, ncols, 0, shape.h_blocks(), hv_ptr, prefetch_bytes);
    for (int c = 0; c < ncols; ++c) { encode_a8_slices(hv_ptr[c], 0, h_slices, &hs[static_cast<std::size_t>(c) * h_slices]); }
    down_rows_a8(isa, shape, record, scales, h_ptr, ncols, 0, shape.down_row_groups(), y, prefetch_bytes);
}

} // namespace infernix::ops::offloaded_moe
