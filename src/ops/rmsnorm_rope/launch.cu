#include "ops/rmsnorm_rope/launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/rmsnorm_rope/kernel.cuh"

#include <cstdint>

namespace infernix::ops::detail {
namespace {

template <bool Pair, int QHeads = 32, int KHeads = 8, class Coefficients = NativeRopeCoefficients>
void launch_fixed(const Tensor& positions, const Tensor* q_norm_weight, const Tensor& k_norm_weight,
                  Tensor* q, Tensor& k, std::int32_t tokens, cudaStream_t stream,
                  const Coefficients& coefficients = {}) {
    constexpr int kQBlocks = QHeads / 8;
    const dim3 grid(tokens, Pair ? (kQBlocks + 1) : 1);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(grid), dim3(256), 0, stream}, rmsnorm_rope_d128_kernel<Pair, QHeads, KHeads, Coefficients>,
        static_cast<const std::int32_t*>(positions.data),
        q_norm_weight == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(q_norm_weight->data),
        static_cast<const __nv_bfloat16*>(k_norm_weight.data),
        q == nullptr ? nullptr : static_cast<__nv_bfloat16*>(q->data),
        static_cast<__nv_bfloat16*>(k.data), coefficients));
}

// One warp per head. At short widths (T <= 4) on 48-SM GB10, 1 head per block exposes 3x more CTAs
// (18..72 CTAs for <16,2>) so all 48 SMs participate; wider calls group 3 heads per block.
constexpr int kTextHeadsPerBlock = 3;

template <int QHeads, int KHeads>
void launch_text(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                 const Tensor& q_in, const Tensor& k_in, Tensor& q_out, Tensor& k_out,
                 std::int32_t tokens, cudaStream_t stream) {
    if (tokens <= 4) {
        constexpr int kSingleGroups = QHeads + KHeads;
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(tokens * kSingleGroups)), dim3(32), 0, stream},
            rmsnorm_rope_d256_text_kernel<QHeads, KHeads, 1>,
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const __nv_bfloat162*>(q_norm_weight.data),
            static_cast<const __nv_bfloat162*>(k_norm_weight.data),
            static_cast<const __nv_bfloat162*>(q_in.data),
            static_cast<const __nv_bfloat162*>(k_in.data),
            static_cast<__nv_bfloat162*>(q_out.data),
            static_cast<__nv_bfloat162*>(k_out.data), tokens));
        return;
    }
    constexpr int kGroups = (QHeads + KHeads + kTextHeadsPerBlock - 1) / kTextHeadsPerBlock;
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(static_cast<unsigned>(tokens * kGroups)), dim3(kTextHeadsPerBlock * 32), 0, stream},
        rmsnorm_rope_d256_text_kernel<QHeads, KHeads, kTextHeadsPerBlock>,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat162*>(q_norm_weight.data),
        static_cast<const __nv_bfloat162*>(k_norm_weight.data),
        static_cast<const __nv_bfloat162*>(q_in.data),
        static_cast<const __nv_bfloat162*>(k_in.data), static_cast<__nv_bfloat162*>(q_out.data),
        static_cast<__nv_bfloat162*>(k_out.data), tokens));
}

} // namespace

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k,
                              std::int32_t tokens, cudaStream_t stream) {
    // Independent head groups per token expose parallelism even at short block widths.
    if (q.ne[1] == 16) {
        launch_fixed<true, 16, 2>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream);
    } else if (q.ne[1] == 24) {
        launch_fixed<true, 24, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream);
    } else {
        launch_fixed<true, 32, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                std::int32_t tokens, cudaStream_t stream) {
    // One warp owns each K head while the CTA shares one coefficient table.
    launch_fixed<false>(positions, nullptr, norm_weight, nullptr, x, tokens, stream);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_prepared_launch(const Tensor& positions, const Tensor* q_norm_weight,
                              const Tensor& k_norm_weight, const PreparedRope& prepared,
                              Tensor* q, Tensor& k, std::int32_t tokens, cudaStream_t stream) {
    const PreparedRopeCoefficients coefficients{prepared};
    if (q != nullptr) {
        if (q->ne[1] == 16) {
            launch_fixed<true, 16, 2>(positions, q_norm_weight, k_norm_weight, q, k, tokens, stream, coefficients);
        } else if (q->ne[1] == 24) {
            launch_fixed<true, 24, 8>(positions, q_norm_weight, k_norm_weight, q, k, tokens, stream, coefficients);
        } else {
            launch_fixed<true, 32, 8>(positions, q_norm_weight, k_norm_weight, q, k, tokens, stream, coefficients);
        }
    } else {
        launch_fixed<false>(positions, nullptr, k_norm_weight, nullptr, k, tokens, stream, coefficients);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_text_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, const Tensor& q_in, const Tensor& k_in,
                              Tensor& q_out, Tensor& k_out, std::int32_t tokens,
                              cudaStream_t stream) {
    if (q_in.ne[1] == 16) {
        launch_text<16, 2>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out, k_out,
                           tokens, stream);
    } else if (q_in.ne[1] == 32) {
        launch_text<32, 2>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out, k_out,
                           tokens, stream);
    } else {
        launch_text<24, 4>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out, k_out,
                           tokens, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_qk_nope_launch(const Tensor& q_norm_weight, const Tensor& k_norm_weight, Tensor& q,
                            Tensor& k, std::int32_t tokens, cudaStream_t stream) {
    Tensor dummy_pos;
    if (q.ne[1] == 24) {
        launch_fixed<true, 24, 8, IdentityRopeCoefficients>(
            dummy_pos, &q_norm_weight, k_norm_weight, &q, k, tokens, stream,
            IdentityRopeCoefficients{});
    } else {
        launch_fixed<true, 32, 8, IdentityRopeCoefficients>(
            dummy_pos, &q_norm_weight, k_norm_weight, &q, k, tokens, stream,
            IdentityRopeCoefficients{});
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
