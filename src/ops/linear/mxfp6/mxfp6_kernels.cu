#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.h"
#include "ops/gdn_input_proj/q8/q8_gdn_conv_columns.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/mxfp6/mxfp6_dispatch.h"
#include "ops/linear/mxfp6/mxfp6_format.h"
#include "ops/linear/mxfp6/mxfp6_gemv.cuh"
#include "ops/linear/mxfp6/mxfp6_mma.cuh"

#include <stdexcept>

namespace infernix::ops::detail {

namespace {

template <int Bytes, auto Kernel>
void mxfp6_prepare_shared() {
    if constexpr (Bytes > 48 * 1024) {
        static const cudaError_t status =
            cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
        CUDA_CHECK(status);
    }
}

template <class Schedule, bool IsE3M2, bool SwiGlu, class Output>
void launch_a16_schedule(const Mxfp6Operands& ops, Output output, cudaStream_t stream) {
    constexpr int kOutRowsPerCta = SwiGlu ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    const int out_rows           = SwiGlu ? (ops.rows / 2) : ops.rows;
    const dim3 grid(static_cast<unsigned>(div_up(out_rows, kOutRowsPerCta) * div_up(ops.tokens, Schedule::kBlockTokens)));
    const dim3 block(Schedule::kThreads);
    const bool aligned16   = (ops.k % 64) == 0;
    const bool full_tokens = (ops.tokens % Schedule::kBlockTokens) == 0;

    auto run = [&](auto aligned_tag, auto full_tag) {
        constexpr bool kAligned = decltype(aligned_tag)::value;
        constexpr bool kFull    = decltype(full_tag)::value;
        constexpr auto kernel = mxfp6_a16_mma_kernel<Schedule, IsE3M2, kAligned, kFull, SwiGlu, Output>;
        mxfp6_prepare_shared<Schedule::kSmemBytes, kernel>();
        CUDA_CHECK(pdl::launch_consumer({grid, block, Schedule::kSmemBytes, stream}, kernel, ops, output));
    };

    if (aligned16) {
        if (full_tokens) {
            run(std::true_type{}, std::true_type{});
        } else {
            run(std::true_type{}, std::false_type{});
        }
    } else {
        if (full_tokens) {
            run(std::false_type{}, std::true_type{});
        } else {
            run(std::false_type{}, std::false_type{});
        }
    }
}

template <int WarpsPerCta, int MinBlocksPerSm, bool IsE3M2, bool SwiGlu, class Output>
void launch_a16_narrow(const Mxfp6Operands& ops, Output output, cudaStream_t stream) {
    const int out_rows       = SwiGlu ? (ops.rows / 2) : ops.rows;
    constexpr int kRowsPerCta = WarpsPerCta * 8;
    const dim3 grid(static_cast<unsigned>(div_up(out_rows, kRowsPerCta)));
    const dim3 block(WarpsPerCta * 32);
    const bool aligned16  = (ops.k % 64) == 0;
    const bool tokens_le8 = ops.tokens <= 8;

    auto run = [&](auto aligned_tag, auto le8_tag) {
        constexpr bool kAligned = decltype(aligned_tag)::value;
        constexpr bool kLe8     = decltype(le8_tag)::value;
        auto kernel =
            mxfp6_a16_narrow_mma_kernel<WarpsPerCta, MinBlocksPerSm, IsE3M2, kAligned, kLe8, SwiGlu, Output>;
        CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, kernel, ops, output));
    };

    if (aligned16) {
        if (tokens_le8) {
            run(std::true_type{}, std::true_type{});
        } else {
            run(std::true_type{}, std::false_type{});
        }
    } else {
        if (tokens_le8) {
            run(std::false_type{}, std::true_type{});
        } else {
            run(std::false_type{}, std::false_type{});
        }
    }
}

template <class Schedule, bool IsE3M2, bool SwiGlu, class Output>
void launch_a16_ring(const Mxfp6Operands& ops, Output output, cudaStream_t stream) {
    constexpr int kOutRowsPerCta = SwiGlu ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    const int out_rows           = SwiGlu ? (ops.rows / 2) : ops.rows;
    const dim3 grid(static_cast<unsigned>((out_rows / kOutRowsPerCta) * div_up(ops.tokens, Schedule::kBlockTokens)));
    const dim3 block(Schedule::kCtaThreads);
    const bool full_tokens           = (ops.tokens % Schedule::kBlockTokens) == 0;
    const pdl::Dependency dependency = ops.tokens <= 16 ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized;

    auto run = [&](auto full_tag) {
        constexpr bool kFull = decltype(full_tag)::value;
        constexpr auto kernel = mxfp6_a16_ring_mma_kernel<Schedule, IsE3M2, kFull, SwiGlu, Output>;
        mxfp6_prepare_shared<Schedule::kSmemBytes, kernel>();
        CUDA_CHECK(pdl::launch_with(dependency, {grid, block, Schedule::kSmemBytes, stream}, kernel, ops, output));
    };

    if (full_tokens) {
        run(std::true_type{});
    } else {
        run(std::false_type{});
    }
}

template <bool IsE3M2, bool SwiGlu, class Output>
void launch_a16_gemv(const Mxfp6Operands& ops, Output output, cudaStream_t stream) {
    constexpr int kWarpsPerCta    = 4;
    constexpr int kMinBlocksPerSm = 6;
    const int out_rows            = SwiGlu ? (ops.rows / 2) : ops.rows;
    const dim3 grid(static_cast<unsigned>(div_up(out_rows, kWarpsPerCta)));
    const dim3 block(kWarpsPerCta * 32);
    auto launch_cols = [&](auto cols_tag) {
        constexpr int kCols = decltype(cols_tag)::value;
        auto kernel = mxfp6_f2fp_gemv_kernel<kWarpsPerCta, kMinBlocksPerSm, IsE3M2, SwiGlu, kCols, Output>;
        CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, kernel, ops, output));
    };
    switch (ops.tokens) {
    case 1: launch_cols(std::integral_constant<int, 1>{}); return;
    case 2: launch_cols(std::integral_constant<int, 2>{}); return;
    case 3: launch_cols(std::integral_constant<int, 3>{}); return;
    case 4: launch_cols(std::integral_constant<int, 4>{}); return;
    default: throw std::logic_error("mxfp6 gemv: expects 1..4 tokens");
    }
}

template <bool IsE3M2, bool SwiGlu, class Output>
void select_a16(const Mxfp6Operands& ops, Output output, cudaStream_t stream, bool fast_decode = false) {
    const int out_rows = SwiGlu ? (ops.rows / 2) : ops.rows;
    const bool k128    = (ops.k % 128) == 0;

    if (fast_decode && (ops.tokens == 1 || (ops.tokens <= 4 && ops.k <= 2048)) && k128) {
        launch_a16_gemv<IsE3M2, SwiGlu, Output>(ops, output, stream);
        return;
    }

    if (ops.tokens <= 16) {
        if (k128) {
            if constexpr (SwiGlu) {
                if ((out_rows % 32) == 0 && out_rows >= 4096) {
                    launch_a16_ring<Mxfp6RingT16R64K128S3, IsE3M2, true>(ops, output, stream);
                    return;
                }
                if ((out_rows % 16) == 0 && out_rows >= 1024) {
                    launch_a16_ring<Mxfp6RingSwiGluT16R32K128S3, IsE3M2, true>(ops, output, stream);
                    return;
                }
            } else {
                if ((out_rows % 64) == 0 && out_rows >= 6144) {
                    launch_a16_ring<Mxfp6RingT16R64K128S3, IsE3M2, false>(ops, output, stream);
                    return;
                }
                if ((out_rows % 32) == 0 && out_rows >= 4096) {
                    launch_a16_ring<Mxfp6RingT16R32K128S3, IsE3M2, false>(ops, output, stream);
                    return;
                }
                if ((out_rows % 16) == 0 && out_rows >= 2048 && ops.k > 512) {
                    launch_a16_ring<Mxfp6RingT16R16K128S3, IsE3M2, false>(ops, output, stream);
                    return;
                }
            }
        }
        if constexpr (SwiGlu) {
            if (out_rows <= 2048) {
                launch_a16_narrow<1, 12, IsE3M2, true>(ops, output, stream);
            } else {
                launch_a16_narrow<2, 8, IsE3M2, true>(ops, output, stream);
            }
        } else {
            if (out_rows <= 2048) {
                launch_a16_narrow<1, 16, IsE3M2, false>(ops, output, stream);
            } else {
                launch_a16_narrow<2, 16, IsE3M2, false>(ops, output, stream);
            }
        }
        return;
    }
    if (ops.tokens <= 64) {
        if (k128 && (out_rows % (SwiGlu ? 32 : 64)) == 0) {
            launch_a16_ring<Mxfp6RingT32R64K128S3, IsE3M2, SwiGlu>(ops, output, stream);
            return;
        }
        launch_a16_schedule<Mxfp6A16T32R64S3, IsE3M2, SwiGlu>(ops, output, stream);
        return;
    }
    launch_a16_schedule<Mxfp6A16T64R128S2, IsE3M2, SwiGlu>(ops, output, stream);
}

template <bool IsE3M2, bool SwiGlu, class Output>
void launch_a8_impl(const Mxfp6A8Operands& ops, Output output, cudaStream_t stream) {
    constexpr int kSmemBytes     = 2 * (64 * 128 + 128 * 128); // 49152 B
    constexpr int kOutRowsPerCta = SwiGlu ? 64 : 128;
    const int out_rows           = SwiGlu ? (ops.rows / 2) : ops.rows;
    const dim3 grid(static_cast<unsigned>(div_up(out_rows, kOutRowsPerCta) * div_up(ops.tokens, 64)));
    auto run = [&](auto full_tag) {
        constexpr bool kFull = decltype(full_tag)::value;
        auto kernel          = mxfp6_a8_mma_kernel<IsE3M2, kFull, SwiGlu, Output>;
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(256), kSmemBytes, stream}, kernel, ops, output));
    };
    if (ops.tokens % 64 == 0) {
        run(std::true_type{});
    } else {
        run(std::false_type{});
    }
}

Mxfp6A8Operands prepare_a8_operands(const Tensor& x, const Weight& w, Fp8A8Block32Workspace scratch,
                                    cudaStream_t stream) {
    launch_fp8_a8_block32_quantize(x, w, scratch, stream);
    return Mxfp6A8Operands{scratch.codes,
                           scratch.block_scales,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.scales),
                           w.n,
                           w.k,
                           x.ne[1],
                           static_cast<int>(fp8_a8_pair_block32_scale_stride(x.ne[1]))};
}

} // namespace

void launch_mxfp6_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream, bool fast_decode) {
    const Mxfp6Operands ops = mxfp6_operands(x, w);
    const bool is_e3m2      = w.qtype == QType::MXFP6_E3M2_G32_E8M0;
    with_linear_output(out, w.n, [&](auto output) {
        if (is_e3m2) {
            select_a16<true, false>(ops, output, stream, fast_decode);
        } else {
            select_a16<false, false>(ops, output, stream, fast_decode);
        }
    });
}

void launch_mxfp6_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Block32Workspace scratch,
                     cudaStream_t stream) {
    const Mxfp6A8Operands ops = prepare_a8_operands(x, w, scratch, stream);
    const bool is_e3m2        = w.qtype == QType::MXFP6_E3M2_G32_E8M0;
    with_linear_output(out, w.n, [&](auto output) {
        if (is_e3m2) {
            launch_a8_impl<true, false>(ops, output, stream);
        } else {
            launch_a8_impl<false, false>(ops, output, stream);
        }
    });
}

void launch_mxfp6_swiglu_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                             bool fast_decode) {
    const Mxfp6Operands ops = mxfp6_operands(x, w);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    if (w.qtype == QType::MXFP6_E3M2_G32_E8M0) {
        select_a16<true, true>(ops, output, stream, fast_decode);
    } else {
        select_a16<false, true>(ops, output, stream, fast_decode);
    }
}

void launch_mxfp6_swiglu_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Block32Workspace scratch,
                            cudaStream_t stream) {
    const Mxfp6A8Operands ops = prepare_a8_operands(x, w, scratch, stream);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    if (w.qtype == QType::MXFP6_E3M2_G32_E8M0) {
        launch_a8_impl<true, true>(ops, output, stream);
    } else {
        launch_a8_impl<false, true>(ops, output, stream);
    }
}

void launch_mxfp6_gdn_a16(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z, cudaStream_t stream,
                          bool fast_decode) {
    const Mxfp6Operands ops = mxfp6_operands(x, w);
    const bool is_e3m2      = w.qtype == QType::MXFP6_E3M2_G32_E8M0;
    const auto dispatch     = [&](auto output) {
        if (is_e3m2) {
            select_a16<true, false>(ops, output, stream, fast_decode);
        } else {
            select_a16<false, false>(ops, output, stream, fast_decode);
        }
    };
    if (w.n == 12288 && qkv.ne[0] == 8192 && z.ne[0] == 4096) {
        dispatch(LinearBf16SegmentedOutput<8192, 4096>{
            {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}});
    } else if (w.n == 16384 && qkv.ne[0] == 10240 && z.ne[0] == 6144) {
        dispatch(LinearBf16SegmentedOutput<10240, 6144>{
            {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}});
    } else {
        throw std::invalid_argument("mxfp6 gdn_input_proj: unsupported [qkv, z] split geometry");
    }
}

void launch_mxfp6_gdn_a8(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z, Fp8A8Block32Workspace scratch,
                         cudaStream_t stream) {
    const Mxfp6A8Operands ops = prepare_a8_operands(x, w, scratch, stream);
    const bool is_e3m2        = w.qtype == QType::MXFP6_E3M2_G32_E8M0;
    const auto dispatch       = [&](auto output) {
        if (is_e3m2) {
            launch_a8_impl<true, false>(ops, output, stream);
        } else {
            launch_a8_impl<false, false>(ops, output, stream);
        }
    };
    if (w.n == 12288 && qkv.ne[0] == 8192 && z.ne[0] == 4096) {
        dispatch(LinearBf16SegmentedOutput<8192, 4096>{
            {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}});
    } else if (w.n == 16384 && qkv.ne[0] == 10240 && z.ne[0] == 6144) {
        dispatch(LinearBf16SegmentedOutput<10240, 6144>{
            {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}});
    } else {
        throw std::invalid_argument("mxfp6 gdn_input_proj: unsupported [qkv, z] split geometry");
    }
}

void launch_mxfp6_gdn_conv_snapshot(const Tensor& x, const Weight& w, const Tensor& conv_weight, Tensor& conv_states,
                                    const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                                    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,
                                    bool fast_decode) {
    const Mxfp6Operands ops = mxfp6_operands(x, w);
    const bool is_e3m2      = w.qtype == QType::MXFP6_E3M2_G32_E8M0;
    const auto dispatch     = [&](auto output) {
        if (fast_decode && ops.tokens <= 4) {
            if (is_e3m2) {
                launch_a16_gemv<true, false>(ops, output, stream);
            } else {
                launch_a16_gemv<false, false>(ops, output, stream);
            }
            return;
        }
        if (is_e3m2) {
            launch_a16_ring<Mxfp6RingT16R64K128S3, true, false>(ops, output, stream);
        } else {
            launch_a16_ring<Mxfp6RingT16R64K128S3, false, false>(ops, output, stream);
        }
    };
    if (w.n == 12288 && w.k == 2048) {
        dispatch(GdnConvSnapshotColumnsOutputT<2048, 2048, 4096, 4096>{
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data),
            static_cast<__nv_bfloat16*>(z.data),
        });
    } else if (w.n == 16384 && w.k == 2560) {
        dispatch(GdnConvSnapshotColumnsOutputT<2048, 2048, 6144, 6144>{
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data),
            static_cast<__nv_bfloat16*>(z.data),
        });
    } else {
        throw std::invalid_argument("mxfp6 gdn_input_proj_conv_snapshot: unsupported weight shape");
    }
}

} // namespace infernix::ops::detail
