#pragma once

// Width bands of Hy4.1 Flash's FP8 row-scaled dense problems with BF16 activations (W8A16).
// GB10, 48 SMs.
// The GEMV at T = 1 and the SIMT tile through T = 8 reduce a column as 16 values per lane in one accumulator
// chain, so a column has the same bits at T = 1..8. The tensor-core tiles above T = 32 accumulate over K in one
// order, so it has the same bits at every T from 33 on. The sliced-K tiles between (T = 9..16, and to 32 for
// N = 576) reduce in an order of their own. The families differ by FP32 rounding only.
// tests/ops/linear/test_hy4_flash_linear.cpp holds the bands to this: drafted rows rely on the first, prompt passes
// (kLeastPass) on the second.
// The bands are the smallest mean loss over all these shapes in a sweep of 74 schedules (the candidates of
// bench/ops/fp8_flash_next_sweep.cu at these shapes). For the matrices of 25 MB and more the best 20 are
// within 3 % at T = 1 and 6 % at T = 8: all are bound by reading the weight once.

#include "ops/linear/fp8/fp8_a16_tma_mma.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/linear/fp8/fp8_launch.h"
#include "ops/linear/fp8/fp8_template_launch.cuh"

namespace infernix::ops::detail {

struct Fp8Hy4Flash {
    using Gemv = Fp8A16GemvSchedule<8, 2, 16, 1, Fp8CodeCache::Default, 2, 2>;
    template <int WarpsPerCta, Fp8CodeCache Cache, int BlocksPerSm>
    using Simt = Fp8A16SimtSchedule<4, WarpsPerCta, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked, Cache, 1,
                                    Fp8SimtBlockOrder::RowsContiguous, BlocksPerSm>;
    using SimtLarge     = Simt<1, Fp8CodeCache::Default, 2>;
    using SimtSmall     = Simt<2, Fp8CodeCache::Streaming, 1>;
    using TmaT64R64     = Fp8A16TmaMmaSchedule<64, 64, 2, 2, 4, 1>;
    using TmaT64R128B2  = Fp8A16TmaMmaSchedule<64, 128, 2, 4, 3, 2, 64>;
    using TmaT128R128B2 = Fp8A16TmaMmaSchedule<128, 128, 2, 4, 2, 2, 64>;
    using TmaT64R256G8  = Fp8A16TmaMmaSchedule<64, 256, 2, 8, 2, 1, 128, Fp8MmaRaster::Grouped, 8>;
    using MmaR64T128    = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;

    template <class S>
    struct Tag {
        using Schedule = S;
    };

    // N rows, K columns; `epilogue` maps each reduced (row, token, value) before it is stored.
    template <int N, int K, class Output, class Epilogue>
    static void launch(const Tensor& x, const Weight& w, Output output, Epilogue epilogue, cudaStream_t stream) {
        const auto p     = fp8_a16_operands(x, w);
        const int tokens = p.tokens;
        const auto tma   = [&](auto tag) {
            using S = typename decltype(tag)::Schedule;
            launch_fp8_a16_tma_mma<Fp8ScheduleInstance<S, K>>(p, output, epilogue, stream);
        };
        if (tokens == 1) return launch_fp8_a16_gemv<Fp8ScheduleInstance<Gemv, K>>(p, output, epilogue, stream);
        if (tokens <= 8) {
            using S = std::conditional_t<(N >= 8192), SimtLarge, SimtSmall>;
            return launch_fp8_a16_simt<Fp8ScheduleInstance<S, K, 8, false>>(p, output, epilogue, stream);
        }
        constexpr bool kNarrow = N % 128 != 0; // the 576-row key/value reduction: 64-row tiles
        if (tokens <= (kNarrow ? 32 : 16)) {
            return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<16, 8, 2>, K>>(p, output, epilogue, stream);
        }
        if constexpr (kNarrow) {
            if (tokens <= 512) return tma(Tag<Fp8A16TmaT32R64S3>{});
            if (tokens <= 1536) return tma(Tag<TmaT64R64>{});
            return launch_fp8_a16_mma<Fp8ScheduleInstance<MmaR64T128, K>>(p, output, epilogue, stream);
        } else {
            if (tokens <= 128) return tma(Tag<Fp8A16TmaT32R64S3>{});
            if (tokens <= 256) return tma(Tag<Fp8A16TmaT64R128>{});
            if (tokens <= 512) return tma(Tag<TmaT64R128B2>{});
            // Past 1024 columns a wide K outgrows what 128-token tiles keep in cache.
            if (tokens <= (K >= 8192 ? 1024 : 2048)) return tma(Tag<TmaT128R128B2>{});
            return tma(Tag<TmaT64R256G8>{});
        }
    }
};

} // namespace infernix::ops::detail
