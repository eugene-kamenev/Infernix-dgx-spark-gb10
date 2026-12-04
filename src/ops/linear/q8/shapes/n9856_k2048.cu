#include "ops/linear/bf16/bf16_mma_epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_a16_tma_k32.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_stream_launch.cuh"
#include "ops/linear/qsa_group.h"

namespace infernix::ops::detail {
namespace {
// Qwen4-35B-A3B QSA input projection [9856, 2048]: register-streamed route up to 8 columns,
// MMA tiles beyond (modeled on Flash-Next's [13952, 2560] Q8 table).
template <int MaxCols, int ColsPerPass>
using Stream     = Q8A16StreamSchedule<2048, 2, 1, 8, MaxCols, ColsPerPass, Q8StreamX::Global, 1>;
using TmaHot96   = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 2048>;
using TmaBulk128 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 2048>;
using TmaK32     = Q8A16TmaK32Schedule<8, 2048>;

template <class Schedule, Q8Launch Fallback>
void tma_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (weight.padded_shape[1] != 2048 || out.dtype != DType::BF16 || weight.n % 64 != 0) {
        Fallback(x, weight, out, stream);
        return;
    }
    launch_q8_a16_tma_mma<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        Bf16MmaCtaWarpStoreEpilogue<>{}, stream);
}

void tma_k32(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (weight.padded_shape[1] != 2048 || out.dtype != DType::BF16 || weight.n % 128 != 0) {
        launch_q8_a16_mma_r128x64_t128_k64_a1(x, weight, out, stream);
        return;
    }
    launch_q8_a16_tma_k32<TmaK32>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        Bf16MmaCtaWarpStoreEpilogue<>{}, stream);
}

template <class Output>
void launch_routes(const Q8LinearOperands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    const Bf16MmaCtaWarpStoreEpilogue<> tma_epilogue{};
    const std::int32_t tokens = operands.tokens;
    if (tokens <= 4) return launch_q8_a16_stream<Stream<4, 4>>(operands, output, epilogue, stream);
    if (tokens <= 8) return launch_q8_a16_stream<Stream<8, 8>>(operands, output, epilogue, stream);
    if (tokens <= 32) return launch_q8_a16_mma<q8_instances::MmaR64x16T48K128A1>(operands, output, epilogue, stream);
    if (tokens <= 48) return launch_q8_a16_mma<q8_instances::MmaR32T48>(operands, output, epilogue, stream);
    if (tokens <= 64) return launch_q8_a16_mma<q8_instances::MmaR64x32T64K128A1>(operands, output, epilogue, stream);
    if (tokens <= 96) return launch_q8_a16_mma<q8_instances::MmaR64x16T48K128A1>(operands, output, epilogue, stream);
    if (tokens <= 128) return launch_q8_a16_mma<q8_instances::MmaR64x16T128K128A2>(operands, output, epilogue, stream);
    if (operands.k == 2048 && operands.padded_k == 2048 && operands.rows % 128 == 0) {
        if (tokens <= 192)
            return launch_q8_a16_tma_mma<TmaHot96>(operands, output, tma_epilogue, stream);
        if (tokens <= 512)
            return launch_q8_a16_tma_mma<TmaBulk128>(operands, output, tma_epilogue, stream);
        return launch_q8_a16_tma_k32<TmaK32>(operands, output, tma_epilogue, stream);
    }
    if (tokens <= 384) return launch_q8_a16_mma<q8_instances::MmaR64T128>(operands, output, epilogue, stream);
    if (tokens <= 512) return launch_q8_a16_mma<q8_instances::MmaR64x32T128K64A2>(operands, output, epilogue, stream);
    launch_q8_a16_mma<q8_instances::MmaR128x64T128K64A1>(operands, output, epilogue, stream);
}
} // namespace

Q8Launch select_q8_n9856_k2048(std::int32_t tokens) {
    if (tokens <= 1) return launch_q8_a16_stream_linear<Stream<4, 4>>;
    if (tokens <= 4) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 5) return launch_q8_a16_simt_r8_t5;
    if (tokens <= 6) return launch_q8_a16_simt_r8_t6;
    if (tokens <= 8) return launch_q8_a16_simt_r8_t8;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w8_s1_m2;
    if (tokens <= 48) return launch_q8_a16_mma_r64x16_t48_k128_a1;
    if (tokens <= 64) return launch_q8_a16_mma_r128x16_t64_k128_a2;
    if (tokens <= 96) return launch_q8_a16_mma_r64_t96;
    if (tokens <= 128) return launch_q8_a16_mma_r64_t128;
    if (tokens <= 192) return tma_mma<TmaHot96, launch_q8_a16_mma_r64_t128>;
    if (tokens <= 512) return tma_mma<TmaBulk128, launch_q8_a16_mma_r64x32_t128_k64_a2>;
    return tma_k32;
}

void q8_qsa_group_n9856_k2048(const Tensor& x, const Weight& w, const QsaGroupParts& parts,
                              LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream) {
    (void)routes;
    (void)workspace;
    const LinearBf16SegmentedOutput<4096, 4096, 512, 512, 512, 128> output{
        {parts.data[0], parts.data[1], parts.data[2], parts.data[3], parts.data[4], parts.data[5]}};
    launch_routes(q8_linear_operands(x, w), output, stream);
}

} // namespace infernix::ops::detail
