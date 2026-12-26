#pragma once

// The column-invariant NVFP4 A16 projection on the slice ring (nvfp4_a16_slice_ring_mma.cuh) from 17 columns: the bits of the
// sliced-K tiles of KSlices warps, which serve the narrower calls. The sliced tiles hold one or two K groups of 16 weight rows
// in flight and wait for them; the ring streams four stages ahead of its products.
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_launch.h"

namespace infernix::ops::detail {

inline constexpr int kNvfp4RingMinTokens = 17;

template <class Geometry, int KSlices, int BlockRows, int BlockTokens, int WarpsRows, int WarpsTokens, int Stages = 4, int PerSm = 2,
          int SlicesPerStage = 1, int ProducerWarps = 1, Cache CodeCache = Cache::cg, Cache ActivationCache = Cache::cg,
          bool GroupMajor = false>
void nvfp4_linear_a16_ring(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using Schedule = Nvfp4A16SliceRingSchedule<KSlices, BlockRows, BlockTokens, WarpsRows, WarpsTokens, Stages, PerSm,
                                                SlicesPerStage, ProducerWarps, CodeCache, ActivationCache, GroupMajor>;
    launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n}, LinearIdentityEpilogue{}, stream);
}

// Group-major quad-slice ring (GB10 sm_121a): streams all 8 K slices of each group linearly
// (128 B contiguous codes/row) into separate chains and reduces in exact sliced_k<8> order.
// For K=4096 at T<=64, 64x32 with 3 stages and evict-first codes wins; otherwise 128x32 with
// 2 stages wins across T=32..2048 (and full 512 B scale tiles coalesce cleanly).
template <class Geometry, int KSlices>
void nvfp4_linear_invariant_ring(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    if constexpr (KSlices == 8) {
        if constexpr (Geometry::kInputRows == 4096) {
            if (x.ne[1] <= 64) {
                return nvfp4_linear_a16_ring<Geometry, KSlices, 64, 32, 4, 2, 3, 1, 4, 2,
                                             Cache::cg_evict_first, Cache::ca, true>(x, w, y,
                                                                                     stream);
            }
        }
        return nvfp4_linear_a16_ring<Geometry, KSlices, 128, 32, 8, 1, 2, 1, 4, 2, Cache::cg,
                                     Cache::ca, true>(x, w, y, stream);
    }
    if (x.ne[1] <= 32) { return nvfp4_linear_a16_ring<Geometry, KSlices, 32, 32, 2, 2>(x, w, y, stream); }
    if (x.ne[1] <= 64) { return nvfp4_linear_a16_ring<Geometry, KSlices, 32, 64, 2, 4>(x, w, y, stream); }
    nvfp4_linear_a16_ring<Geometry, KSlices, 64, 64, 4, 2>(x, w, y, stream);
}

} // namespace infernix::ops::detail
