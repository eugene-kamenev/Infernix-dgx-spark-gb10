#pragma once

// OCP MXFP6 (e3m2 / e2m3, 4 codes packed per 3 bytes, UE8M0 group-32 scales in g32_scale_rows16_v1)
// device codecs and SM121a native mxf8f6f4 MMA wrapper.
// Admitted artifact UE8M0 scale words lie in [5, 250], where every nonzero 6-bit code * 2^(e - 127)
// is an exact normal finite BF16 and FP32 value.

#include "ops/linear/mxfp8/mxfp8_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>

namespace infernix::ops::detail {

// Convert one 6-bit code (in low 6 bits of `code`) to exact BF16 bits (uint16_t).
template <bool IsE3M2>
__device__ __forceinline__ unsigned mxfp6_code_to_bf16_bits(unsigned code) {
    const unsigned sign = (code & 0x20U) << 10;
    if constexpr (IsE3M2) {
        const unsigned exp  = (code >> 2) & 0x7U;
        const unsigned mant = code & 0x3U;
        unsigned mag;
        if (exp != 0U) {
            mag = ((exp + 124U) << 7) | (mant << 5);
        } else {
            mag = (mant == 0U) ? 0U : (mant == 1U ? 0x3D80U : (mant == 2U ? 0x3E00U : 0x3E40U));
        }
        return sign | mag;
    } else {
        const unsigned exp  = (code >> 3) & 0x3U;
        const unsigned mant = code & 0x7U;
        unsigned mag;
        if (exp != 0U) {
            mag = ((exp + 126U) << 7) | (mant << 4);
        } else if (mant != 0U) {
            const unsigned lead = 31U - static_cast<unsigned>(__clz(mant));
            mag                 = ((124U + lead) << 7) | ((mant << (7U - lead)) & 0x7FU);
        } else {
            mag = 0U;
        }
        return sign | mag;
    }
}

// Exact FP32 value of one 6-bit code (every e3m2 and e2m3 code fits exact in BF16, so << 16 is exact).
template <bool IsE3M2>
__device__ __forceinline__ float mxfp6_code_to_float(unsigned code) {
    return __uint_as_float(mxfp6_code_to_bf16_bits<IsE3M2>(code) << 16);
}

// OCP MX v1.0 UE8M0 exponent byte e -> 2^(e - 127) in FP32 (0x00 -> 2^-127, 0xFF -> quiet NaN).
__device__ __forceinline__ float mxfp6_ue8m0_to_float(unsigned word) {
    const unsigned e = word & 0xFFU;
    if (e == 0U) { return 5.8774717541114375e-39F; } // 2^-127 (0x00400000)
    if (e == 0xFFU) { return __uint_as_float(0x7FC00000U); }
    return __uint_as_float(e << 23);
}

// Unpack 4 consecutive 6-bit codes stored in the low 24 bits of `bits24` into 4 padded bytes
// `[c0, c1, c2, c3]` inside a uint32_t (low 6 bits of each byte, top 2 bits zero), matching
// Blackwell mxf8f6f4 register/SMEM container layout.
__device__ __forceinline__ unsigned mxfp6_unpack4_to_u32(unsigned bits24) {
    const unsigned c0 = bits24 & 0x3FU;
    const unsigned c1 = (bits24 >> 6) & 0x3FU;
    const unsigned c2 = (bits24 >> 12) & 0x3FU;
    const unsigned c3 = (bits24 >> 18) & 0x3FU;
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

// Hardware Blackwell (sm_120a / sm_121a) FP6x2 -> BF16x2 widening + exact UE8M0 BF16x2 scale multiply.
// `clean_byte_pair` must hold code 0 in bits [5:0] and code 1 in bits [13:8] with bits [7:6] and [15:14] zero.
// Every 6-bit e3m2 and e2m3 code is an exact normal FP16 and BF16 value, so `cvt.rn.f16x2.{e3m2x2,e2m3x2}`
// (`F2FP.F16.{E3M2,E2M3}.UNPACK_B`) followed by `F2F.BF16.F16` produces bit-identical BF16 results to
// `mxfp6_code_to_bf16_bits` in 4 straight-line instructions (zero branches, zero `__clz`).
template <bool IsE3M2>
__device__ __forceinline__ unsigned mxfp6_clean_byte_pair_to_scaled_bf16x2(unsigned clean_byte_pair,
                                                                           unsigned scale_bf16x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned f16x2;
    if constexpr (IsE3M2) {
        asm("cvt.rn.f16x2.e3m2x2 %0, %1;\n"
            : "=r"(f16x2)
            : "h"(static_cast<unsigned short>(clean_byte_pair)));
    } else {
        asm("cvt.rn.f16x2.e2m3x2 %0, %1;\n"
            : "=r"(f16x2)
            : "h"(static_cast<unsigned short>(clean_byte_pair)));
    }
    __half2 h;
    std::memcpy(&h, &f16x2, sizeof(h));
    const __nv_bfloat162 bf2 = __halves2bfloat162(__nv_bfloat16(__low2half(h)), __nv_bfloat16(__high2half(h)));
    unsigned packed;
    std::memcpy(&packed, &bf2, sizeof(packed));
    return mxfp8_scaled_pair(packed, scale_bf16x2);
#else
    const unsigned b0     = mxfp6_code_to_bf16_bits<IsE3M2>(clean_byte_pair & 0x3FU);
    const unsigned b1     = mxfp6_code_to_bf16_bits<IsE3M2>((clean_byte_pair >> 8) & 0x3FU);
    const unsigned packed = b0 | (b1 << 16);
    return mxfp8_scaled_pair(packed, scale_bf16x2);
#endif
}

// Convert two consecutive packed 6-bit codes (in bits [5:0] and [11:6] of `pair12`) into BF16x2 and
// multiply by exact UE8M0 BF16x2 scale (exact and normal in BF16 for all admitted words e in [5, 250]).
template <bool IsE3M2>
__device__ __forceinline__ unsigned mxfp6_pair12_to_scaled_bf16x2(unsigned pair12, unsigned scale_bf16x2) {
    const unsigned clean_byte_pair = (pair12 & 0x3FU) | ((pair12 & 0xFC0U) << 2);
    return mxfp6_clean_byte_pair_to_scaled_bf16x2<IsE3M2>(clean_byte_pair, scale_bf16x2);
}

// Convert a byte-unpacked pair of 6-bit codes (in bits [5:0] and [13:8] of `pair`) into BF16x2 and
// multiply by exact UE8M0 BF16x2 scale.
template <bool IsE3M2>
__device__ __forceinline__ unsigned mxfp6_pair_to_scaled_bf16x2(unsigned pair, unsigned scale_bf16x2) {
    return mxfp6_clean_byte_pair_to_scaled_bf16x2<IsE3M2>(pair & 0x3F3FU, scale_bf16x2);
}

// Native Blackwell (sm_120a / sm_121a) block-scaled MXFP6 MMA: A is E4M3 (BF16 activations quantized
// on-the-fly), B is E3M2 or E2M3 (low 6 bits per byte), hardware-scaled by UE8M0 per 32 K elements.
template <bool IsE3M2, unsigned short ByteA, unsigned short ByteB>
__device__ __forceinline__ void mma_mxfp6_e4m3_block_scaled(float& c0, float& c1, float& c2, float& c3,
                                                            unsigned a0, unsigned a1, unsigned a2,
                                                            unsigned a3, unsigned b0, unsigned b1,
                                                            unsigned sfa, unsigned sfb) {
    static_assert(ByteA < 4 && ByteB < 4);
    constexpr unsigned short kScaleByteA    = ByteA;
    constexpr unsigned short kScaleByteB    = ByteB;
    constexpr unsigned short kScaleThreadId = 0;
    if constexpr (IsE3M2) {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                     "m16n8k32.row.col.f32.e4m3.e3m2.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                     "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                       "h"(kScaleByteA), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleByteB),
                       "h"(kScaleThreadId));
    } else {
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                     "m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                     "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                       "h"(kScaleByteA), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleByteB),
                       "h"(kScaleThreadId));
    }
}

} // namespace infernix::ops::detail
