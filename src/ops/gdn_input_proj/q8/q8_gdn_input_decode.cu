#include "core/weight.h"
#include "ops/gdn_input_proj/q8/q8_gdn_input_kernels.h"

#include "core/device.h"
#include "ops/gdn_input_proj/gdn_conv.cuh"
#include "ops/gdn_input_proj/q8/q8_gdn_conv_columns.cuh"
#include "ops/linear/q8/q8_gemv_launch.cuh"
#include "ops/linear/q8/q8_stream_launch.cuh"

namespace infernix::ops::detail {
namespace {

using Output = LinearBf16SegmentedOutput<8192, 4096>;

struct Q8GdnDecodeConvEpilogue {
    GdnConvEpilogue<SnapshotHistoryPublish> conv;
    __nv_bfloat16* z;

    template <class Output>
    __device__ __forceinline__ void apply_row(const Output&, int row, int,
                                              const float (&projected)[1], int) const {
        if (row < 8192)
            conv.store(row, projected);
        else
            z[row - 8192] = __float2bfloat16_rn(projected[0]);
    }
};

GdnConvEpilogue<SnapshotHistoryPublish>
make_conv_epilogue(const Tensor& conv_weight, Tensor& conv_states, const Tensor& valid_columns,
                   const Tensor& initial_slot, const Tensor& snapshot_base_slot, Tensor& query,
                   Tensor& key, Tensor& value) {
    return {
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        static_cast<const std::int32_t*>(initial_slot.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data),
        8192,
        2048,
        2048,
        4096,
        0,
        1,
        0,
        SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                               static_cast<const std::int32_t*>(snapshot_base_slot.data), 8192},
    };
}

} // namespace

void q8_gdn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                cudaStream_t stream) {

    constexpr int kRowsPerCta = 8;
    static_assert((8192 % kRowsPerCta) == 0 && (4096 % kRowsPerCta) == 0);
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    // Four blocks per SM fit 64 registers per thread (from 80): the same instructions and order,
    // so the same bits; Qwen3.6-35B-A3B plain decode 397.4 -> 398.6 tok/s (giveen/ninfer-ext
    // 310d3bf18; RTX 5090, ABAB x2, every 4-block run ahead).
    launch_q8_a16_gemv<Q8A16GemvSchedule<kRowsPerCta, 1, 4, 2048>>(
        q8_linear_operands(x, weight), output, LinearIdentityEpilogue{}, stream);
    CUDA_CHECK(cudaGetLastError());
}

void q8_gdn_input_decode_conv_snapshot_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, Tensor& conv_states,
    const Tensor& valid_columns, const Tensor& initial_slot, const Tensor& snapshot_base_slot,
    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {

    constexpr int kRowsPerCta = 8;
    const Output ignored_output{static_cast<__nv_bfloat16*>(query.data),
                                static_cast<__nv_bfloat16*>(z.data)};
    const Q8GdnDecodeConvEpilogue epilogue{
        make_conv_epilogue(conv_weight, conv_states, valid_columns, initial_slot,
                           snapshot_base_slot, query, key, value),
        static_cast<__nv_bfloat16*>(z.data),
    };
    launch_q8_a16_gemv<Q8A16GemvSchedule<kRowsPerCta, 1, 4, 2048>>(
        q8_linear_operands(x, weight), ignored_output, epilogue, stream);
    CUDA_CHECK(cudaGetLastError());
}

void q8_gdn_input_decode_conv_snapshot_columns_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, Tensor& conv_states,
    const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    if (operands.tokens < 1 || operands.tokens > 8) {
        throw std::invalid_argument("Q8 [12288,2048] fused GDN convolution covers 1..8 sequences");
    }
    const GdnConvSnapshotColumnsOutputT<2048, 2048, 4096, 4096> output{
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data),
        static_cast<__nv_bfloat16*>(z.data),
    };
    const GdnConvSnapshotRowEpilogue epilogue{};
    using Stream4 = Q8A16StreamSchedule<2048, 2, 1, 8, 4, 4, Q8StreamX::Global, 1>;
    using Stream8 = Q8A16StreamSchedule<2048, 2, 1, 8, 8, 8, Q8StreamX::Global, 1>;
    if (operands.tokens <= 4) {
        launch_q8_a16_stream<Stream4>(operands, output, epilogue, stream);
    } else {
        launch_q8_a16_stream<Stream8>(operands, output, epilogue, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
