#include "ops/linear/bf16/bf16_general.cuh"
#include "core/device.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_skinny.cuh"
#include "ops/linear/bf16/bf16_template_launch.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kSkinnyMaxTokens = 8;

constexpr std::int32_t kSkinnySmallNRows    = 256;
constexpr std::int32_t kSkinnySmallNPreload = 16; // chunks per lane: K <= 4096

template <int Tokens>
void bf16_skinny_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    // <=96 rows with K<=2048 (e.g. Qwen4-35B GDN control [64, 2048]): 4 warps/CTA gives <=24 CTAs on GB10
    // so pdl::enter() triggers recurrent_batch_update_kernel immediately, with exact Preload=8 (no wasted regs).
    if (weight.n <= 96 && weight.k <= 8 * 32 * 8) {
        launch_bf16_skinny_gemv<Tokens, 4, 1, 8>(x, weight, out, stream);
    } else if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * 12) {
        launch_bf16_skinny_gemv<Tokens, 2, 1, 12>(x, weight, out, stream);
    } else if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * kSkinnySmallNPreload) {
        launch_bf16_skinny_gemv<Tokens, 2, 1, kSkinnySmallNPreload>(x, weight, out, stream);
    } else {
        launch_bf16_skinny_gemv<Tokens, 8, 2, 0>(x, weight, out, stream);
    }
}

void bf16_skinny_dispatch(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 1: return bf16_skinny_gemv<1>(x, weight, out, stream);
    case 2: return bf16_skinny_gemv<2>(x, weight, out, stream);
    case 3: return bf16_skinny_gemv<3>(x, weight, out, stream);
    case 4: return bf16_skinny_gemv<4>(x, weight, out, stream);
    case 5: return bf16_skinny_gemv<5>(x, weight, out, stream);
    case 6: return bf16_skinny_gemv<6>(x, weight, out, stream);
    case 7: return bf16_skinny_gemv<7>(x, weight, out, stream);
    default: return bf16_skinny_gemv<8>(x, weight, out, stream);
    }
}

// Runtime-shape bf16 GEMM used for every linear projection the specialised bf16 kernels do not
// tile. x is [tokens, k], weight is [n, k] row-major, and out is [tokens, n] token-major, matching
// the contiguous layout the specialised kernels produce.
void bf16_general_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    // Fast multi-chunk skinny GEMV for small-N unaligned projections (e.g., NemoChonk GDP control
    // [24, 3072], [72, 3072] and indexer [16, 3072] at T = 9..64) that cannot hit N%32==0 MMA and
    // would otherwise stall on 1-3 CTAs of bf16_general_tc_gemm_kernel.
    if (N > 0 && N <= kSkinnySmallNRows && T <= 64 && K > 0 && (K % 8) == 0 &&
        ((N % 32) != 0 || (K % 128) != 0) &&
        reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0) {
        if (N <= 96 && K <= 8 * 32 * 8) {
            launch_bf16_skinny_gemv_tiled<4, 1, 8>(x, weight, out, stream);
        } else if (K <= 8 * 32 * 12) {
            launch_bf16_skinny_gemv_tiled<2, 1, 12>(x, weight, out, stream);
        } else {
            launch_bf16_skinny_gemv_tiled<4, 1, 0>(x, weight, out, stream);
        }
        return;
    }
    // Route aligned BF16 and FP32 runtime shapes onto Tensor Core MMA instead of the SIMT fallback.
    // Sharing the same MMA kernel for BF16 and FP32 outputs guarantees bit-exact rounding parity
    // (f32_to_bf16(fp32_out) == bf16_out) for vocabulary heads at T > 8.
    if ((out.dtype == DType::BF16 || out.dtype == DType::FP32) && N > 0 && K > 0 && (N % 32) == 0 &&
        (K % 128) == 0 && reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0) {
        if (out.dtype == DType::BF16 && T >= 512 && N >= 64 && (N % 64) == 0 && K <= 256) {
            with_linear_output(out, N, [&](auto output) {
                launch_bf16_a16_tma_mma<Bf16A16TmaR64T128K64S2Rows>(
                    bf16_a16_operands(x, weight), output, LinearIdentityEpilogue{}, stream);
            });
            return;
        }
        with_linear_output(out, N, [&](auto output) {
            launch_bf16_a16_mma<Bf16A16MmaR32T32K128S3>(bf16_a16_operands(x, weight), output,
                                                       LinearIdentityEpilogue{}, stream);
        });
        return;
    }
    if ((out.dtype == DType::BF16 || out.dtype == DType::FP32) && N > 0 && K > 0 && (K % 16) == 0 &&
        reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0) {
        const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((T + 63) / 64));
        const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
        const auto* ws = static_cast<const __nv_bfloat16*>(weight.qdata);
        if (out.dtype == DType::FP32) {
            bf16_general_tc_gemm_kernel<<<grid, 256, 0, stream>>>(xs, ws, static_cast<float*>(out.data), N, K, T);
        } else {
            bf16_general_tc_gemm_kernel<<<grid, 256, 0, stream>>>(xs, ws, static_cast<__nv_bfloat16*>(out.data), N, K, T);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>((N + kTileN - 1) / kTileN),
                    static_cast<unsigned>((T + kTileT - 1) / kTileT));
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ws = static_cast<const __nv_bfloat16*>(weight.qdata);
    if (out.dtype == DType::FP32) {
        bf16_general_gemm_kernel<<<grid, kThreads, 0, stream>>>(xs, ws, static_cast<float*>(out.data), N, K, T);
    } else {
        bf16_general_gemm_kernel<<<grid, kThreads, 0, stream>>>(xs, ws, static_cast<__nv_bfloat16*>(out.data), N,
                                                                K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Decode-sized calls stream each weight row once when the rows can be read in 16-byte chunks.
void bf16_general_small(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const bool vector = weight.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    if (vector) {
        bf16_skinny_dispatch(x, weight, out, stream);
    } else {
        bf16_general_gemm(x, weight, out, stream);
    }
}

} // namespace

[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens) {
    return tokens <= kSkinnyMaxTokens ? &bf16_general_small : &bf16_general_gemm;
}

bool bf16_pair_skinny_launch(const Tensor& x, const Weight& w0, Tensor& out0, const Weight& w1,
                             Tensor& out1, cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    if (T < 1 || T > 8 || w0.qtype != QType::BF16 || w1.qtype != QType::BF16 ||
        out0.dtype != DType::BF16 || out1.dtype != DType::BF16 || w0.k != w1.k ||
        (w0.k % 8) != 0 || (w0.n + w1.n) > 256 ||
        (reinterpret_cast<std::uintptr_t>(x.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w0.qdata) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w1.qdata) & 15U) != 0) {
        return false;
    }
    switch (T) {
    case 1: launch_bf16_dual_skinny_t<1>(x, w0, out0, w1, out1, stream); return true;
    case 2: launch_bf16_dual_skinny_t<2>(x, w0, out0, w1, out1, stream); return true;
    case 3: launch_bf16_dual_skinny_t<3>(x, w0, out0, w1, out1, stream); return true;
    case 4: launch_bf16_dual_skinny_t<4>(x, w0, out0, w1, out1, stream); return true;
    case 5: launch_bf16_dual_skinny_t<5>(x, w0, out0, w1, out1, stream); return true;
    case 6: launch_bf16_dual_skinny_t<6>(x, w0, out0, w1, out1, stream); return true;
    case 7: launch_bf16_dual_skinny_t<7>(x, w0, out0, w1, out1, stream); return true;
    case 8: launch_bf16_dual_skinny_t<8>(x, w0, out0, w1, out1, stream); return true;
    default: return false;
    }
}

} // namespace infernix::ops::detail
