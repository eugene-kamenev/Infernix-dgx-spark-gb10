// Hy4.1 Flash's dense problems, FP8 row-scaled with BF16 activations. Bands: fp8_hy4_flash.cuh.
#include "ops/linear/fp8/fp8_hy4_flash.cuh"
#include "ops/linear/fp8/fp8_launch.cuh"
#include "ops/linear/fp8/fp8_shapes.h"

namespace infernix::ops::detail {
namespace {

template <int N, int K>
void launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    Fp8Hy4Flash::launch<N, K>(x, w, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), N}, LinearIdentityEpilogue{},
                              stream);
}
// The sparse layers' group selection needs a query whose bits do not depend on the call's width: one sliced-K
// schedule (8 K warps, one reduction order) at every T, as fast as the exact route through T = 16.
void launch_query_invariant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    fp8_linear_a16_sliced_k<Fp8Geometry<1024, 3072>, Fp8SlicedInstance<16, 8, 2>>(x, w, out, stream);
}
// The vocabulary head. BF16 and FP32 logits run the same kernels, so the BF16 logits are the rounded FP32 ones;
// the GEMV and SIMT tiles of the other shapes store BF16 only.
constexpr int kVocabulary = 120832;

template <int Tokens>
void launch_head_tile(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    with_linear_output(out, kVocabulary, [&](auto output) {
        launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<Tokens, 8, 2>, 3072>>(
            fp8_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    });
}
void launch_head(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 16) return launch_head_tile<16>(x, w, out, stream);
    if (x.ne[1] <= 32) return launch_head_tile<32>(x, w, out, stream);
    with_linear_output(out, kVocabulary, [&](auto output) {
        launch_fp8_a16_mma<Fp8ScheduleInstance<Fp8Hy4Flash::MmaR64T128, 3072>>(fp8_a16_operands(x, w), output,
                                                                               LinearIdentityEpilogue{}, stream);
    });
}
// A16ColumnInvariant: the 16-column tile at every T.
void launch_head_invariant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_head_tile<16>(x, w, out, stream);
}
bool uses_a8(std::int32_t, std::int32_t) { return false; }

} // namespace

const Fp8LinearShape kFp8Hy4Flash[kFp8Hy4FlashCount]{
    {16384, 3072, launch<16384, 3072>, nullptr, uses_a8}, // attention output gate, sliding layers
    {8192, 3072, launch<8192, 3072>, nullptr, uses_a8},   // the same, sparse layers
    {3072, 16384, launch<3072, 16384>, nullptr, uses_a8}, // attention output projection, sliding
    {3072, 8192, launch<3072, 8192>, nullptr, uses_a8},   // sparse
    {16384, 1024, launch<16384, 1024>, nullptr, uses_a8}, // latent query expansion, sliding
    {8192, 1024, launch<8192, 1024>, nullptr, uses_a8},   // sparse
    {1024, 3072, launch<1024, 3072>, nullptr, uses_a8, nullptr, launch_query_invariant}, // latent query reduction
    {576, 3072, launch<576, 3072>, nullptr, uses_a8},     // latent key/value reduction
    {1536, 3072, launch<1536, 3072>, nullptr, uses_a8},   // into the expert latent
    {3072, 1536, launch<3072, 1536>, nullptr, uses_a8},   // out of it; the shared expert's down
    {3072, 3072, launch<3072, 3072>, nullptr, uses_a8},   // the shared expert's fused gate and up
    {27648, 3072, launch<27648, 3072>, nullptr, uses_a8}, // layer 0's fused gate and up
    {3072, 13824, launch<3072, 13824>, nullptr, uses_a8}, // layer 0's down
    {18432, 3072, launch<18432, 3072>, nullptr, uses_a8}, // the drafter's fused gate and up
    {3072, 9216, launch<3072, 9216>, nullptr, uses_a8},   // the drafter's down
    {15360, 1536, launch<15360, 1536>, nullptr, uses_a8}, // Engram's fused key and value projections
};
const Fp8LinearShape kFp8N120832K3072{kVocabulary, 3072, launch_head, nullptr, uses_a8, nullptr, launch_head_invariant};

} // namespace infernix::ops::detail
