// Per-shape GB10 (sm_121a, 48 SMs, 24 MiB L2, 246 GB/s LPDDR5X) autotuned NVFP4 A16 dispatch
// tables for all 14 NemoChonk (Mistral 5 Nano) linear geometries.
// Measured via infernix_nvfp4_route_sweep (cold 32 MiB L2 flush, 0 STACK/LOCAL spills).
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_multi.cuh"

namespace infernix::ops::detail {
namespace {

// Reusable GB10 schedule aliases (all verified STACK=0, LOCAL=0).
using GemvR16Staged =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GemvR16Direct =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
using GemvR4Staged =
    Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GemvR4StagedM4 =
    Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 4>;
using GemvR4DirectM4 =
    Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 4>;
using GemvK768R4DirectM4 =
    Nvfp4A16GemvSchedule<4, 1, 8, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 4>;

using SimtR4T2 =
    Nvfp4A16SimtSchedule<4, 1, 1, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SimtR4TpT4 =
    Nvfp4A16SimtSchedule<4, 1, 1, 16, 4, 1, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SimtWpr2R4T2 =
    Nvfp4A16SimtSchedule<8, 2, 1, 16, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SimtK768R8T2 =
    Nvfp4A16SimtSchedule<4, 1, 2, 8, 2, 1, Nvfp4SimtActivationAccess::SharedPhase,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 2>;

using Mma32x16K128  = Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>;
using Mma32x32K128  = Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>;
using Mma32x64K128S1 = Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>;
using Mma32x64K128S2 = Nvfp4A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>;
using Mma64x32K64   = Nvfp4A16MmaSchedule<64, 32, 64, 32, 16, 2, 3>;
using Mma64x48K64   = Nvfp4A16MmaSchedule<64, 48, 64, 32, 16, 2, 3>;
using Mma64x64K64   = Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>;
using Mma64x64K128S1 = Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>;
using Mma64x64K128S2 = Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>;
using Mma64x96K64   = Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using Mma64x96K128  = Nvfp4A16MmaSchedule<64, 96, 128, 32, 16, 1, 2>;
using Mma64x96K128W64 = Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>;
using Mma64x128K64  = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
using Mma64x128K128 = Nvfp4A16MmaSchedule<64, 128, 128, 32, 16, 2, 1>;
using Mma128x64K64  = Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>;
using Mma128x128K64 = Nvfp4A16MmaSchedule<128, 128, 64, 64, 32, 2, 1>;

bool no_a4(std::int32_t, std::int32_t) { return false; }

// ---------------------------------------------------------------------------
// 1. [256, 3072] — 18x DSA wk/wv (8 trunk + 1 MTP): 64 CTAs at 4 rows/CTA, KWarps=16 sliced-K.
// ---------------------------------------------------------------------------
struct ShapeN256K3072 {
    using G    = Nvfp4Geometry<256, 3072>;
    using Gemv = GemvR4StagedM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 8, 2>>;
        if (t <= 64) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<48, 4, 2, 1>>;
        if (t <= 512) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        return nvfp4_linear_a16_mma<G, Mma64x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 2. [512, 3072] — 9x DSA indexer wq_b (8 trunk + 1 MTP): 128 CTAs at 4 rows/CTA.
// ---------------------------------------------------------------------------
struct ShapeN512K3072 {
    using G    = Nvfp4Geometry<512, 3072>;
    using Gemv = GemvR4StagedM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 4) return nvfp4_linear_a16_simt<G, 4, SimtR4TpT4, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 8, 2>>;
        if (t <= 48) return nvfp4_linear_a16_mma<G, Mma32x16K128>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 512) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 3. [768, 3072] — 29x MoE routed_down_proj: 192 CTAs at 4 rows/CTA.
// ---------------------------------------------------------------------------
struct ShapeN768K3072 {
    using G    = Nvfp4Geometry<768, 3072>;
    using Gemv = GemvR4StagedM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 4) return nvfp4_linear_a16_simt<G, 4, SimtR4TpT4, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 8, 2>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<24, 8, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 8, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x16K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 512) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 4. [3072, 768] — 29x MoE routed_up_proj (K=768 = 3*256): adds T=2 SIMT & T=3..16 KWarps=4 sliced-K.
// ---------------------------------------------------------------------------
struct ShapeN3072K768 {
    using G    = Nvfp4Geometry<3072, 768>;
    using Gemv = GemvK768R4DirectM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtK768R8T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 4, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 4, 2>>;
        if (t <= 32) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x32K64>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x128K64>;
        return nvfp4_linear_a16_mma<G, Mma64x128K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 5. [1536, 3072] — GDP wq/wk & shared_w1.
// ---------------------------------------------------------------------------
struct ShapeN1536K3072 {
    using G    = Nvfp4Geometry<1536, 3072>;
    using Gemv = GemvR4DirectM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtR4T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 8, 2>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 8, 1, 1>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 8, 2, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x16K128>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x48K64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 6. [3072, 1536] — shared_w2.
// ---------------------------------------------------------------------------
struct ShapeN3072K1536 {
    using G    = Nvfp4Geometry<3072, 1536>;
    using Gemv = GemvR4DirectM4;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 8, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 4, 2>>;
        if (t <= 24) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 4, 1>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        return nvfp4_linear_a16_mma<G, Mma64x128K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 7. [3072, 3072] — GDP wv/wo_gate & shared_w1 (2x).
// ---------------------------------------------------------------------------
struct ShapeN3072K3072 {
    using G    = Nvfp4Geometry<3072, 3072>;
    using Gemv = GemvR4Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 4, 2>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_mma<G, Mma32x16K128>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 8. [4096, 3072] — DSA wq (9x: 8 trunk + 1 MTP).
// ---------------------------------------------------------------------------
struct ShapeN4096K3072 {
    using G    = Nvfp4Geometry<4096, 3072>;
    using Gemv = GemvR4Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x32K64>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x64K64>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 9. [4608, 3072] — GDP wqkv fused projection.
// ---------------------------------------------------------------------------
struct ShapeN4608K3072 {
    using G    = Nvfp4Geometry<4608, 3072>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 4, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 4, 1, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x96K128>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x64K64>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 10. [9216, 3072] — GDP fused wqkvz / wide dense projections.
// ---------------------------------------------------------------------------
struct ShapeN9216K3072 {
    using G    = Nvfp4Geometry<9216, 3072>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 2) return nvfp4_linear_a16_simt<G, 2, SimtWpr2R4T2, false>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x96K128>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 11. [12288, 3072] — Dense clamped-ReLU2 FFN w1 (layers 0..2).
// ---------------------------------------------------------------------------
struct ShapeN12288K3072 {
    using G    = Nvfp4Geometry<12288, 3072>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 4, 1, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x96K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 11b. [24576, 3072] — NemoChonk DFlash2 packed MLP gate/up (recipe nemochonk_dflash2_nvfp4_mlp).
// ---------------------------------------------------------------------------
struct ShapeN24576K3072 {
    using G    = Nvfp4Geometry<24576, 3072>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 4, 1, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x96K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 11c. [5120, 3072] — NemoChonk DFlash2 fused QKV projection (recipe nemochonk_dflash2_nvfp4).
// ---------------------------------------------------------------------------
struct ShapeN5120K3072 {
    using G    = Nvfp4Geometry<5120, 3072>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 4, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 4, 1, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S1>;
        if (t <= 96) return nvfp4_linear_a16_mma<G, Mma64x96K128>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 12. [3072, 4096] — DSA wo (9x: 8 trunk + 1 MTP).
// ---------------------------------------------------------------------------
struct ShapeN3072K4096 {
    using G    = Nvfp4Geometry<3072, 4096>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<24, 4, 1>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 4, 1>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 13. [3072, 6144] — MTP input_projection.
// ---------------------------------------------------------------------------
struct ShapeN3072K6144 {
    using G    = Nvfp4Geometry<3072, 6144>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 8, 2, 2>>;
        if (t <= 24) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<24, 4, 1>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 4, 1>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x64K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 14. [3072, 12288] — Dense FFN w2 (layers 0..2).
// ---------------------------------------------------------------------------
struct ShapeN3072K12288 {
    using G    = Nvfp4Geometry<3072, 12288>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 8, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<32, 4, 2, 2>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K128W64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x128K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x128K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

// ---------------------------------------------------------------------------
// 15. [3072, 15360] — NemoChonk DFlash2 context feature projection fc (recipe nemochonk_dflash2_nvfp4).
// ---------------------------------------------------------------------------
struct ShapeN3072K15360 {
    using G    = Nvfp4Geometry<3072, 15360>;
    using Gemv = GemvR16Staged;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 16, 1>>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma32x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 192) return nvfp4_linear_a16_mma<G, Mma64x96K128W64>;
        if (t <= 256) return nvfp4_linear_a16_mma<G, Mma128x128K64>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x128K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

#define INFERNIX_NEMOCHONK_NVFP4_REG(SYM, SHAPE)                                                    \
    const Nvfp4LinearShape SYM{                                                                     \
        SHAPE::G::kOutputRows, SHAPE::G::kInputRows, SHAPE::launch, nullptr, no_a4,                 \
        launch_nvfp4_a4_pair_r64, 52,                                                               \
        nvfp4_linear_a16_gemv_rht16<SHAPE::G, SHAPE::Gemv>};

} // namespace

INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N256K3072, ShapeN256K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N512K3072, ShapeN512K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N768K3072, ShapeN768K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N1536K3072, ShapeN1536K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N3072K1536, ShapeN3072K1536)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N3072K3072, ShapeN3072K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N4096K3072, ShapeN4096K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N4608K3072, ShapeN4608K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N9216K3072, ShapeN9216K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N12288K3072, ShapeN12288K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N24576K3072, ShapeN24576K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N5120K3072, ShapeN5120K3072)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N3072K4096, ShapeN3072K4096)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N3072K6144, ShapeN3072K6144)
INFERNIX_NEMOCHONK_NVFP4_REG(kNvfp4N3072K12288, ShapeN3072K12288)
const Nvfp4LinearShape kNvfp4N3072K15360{
    ShapeN3072K15360::G::kOutputRows, ShapeN3072K15360::G::kInputRows, ShapeN3072K15360::launch,
    nullptr, no_a4, nullptr, 0,
    nvfp4_linear_a16_gemv_rht16<ShapeN3072K15360::G, ShapeN3072K15360::Gemv>};

const Nvfp4LinearShape kNvfp4N3072K768{
    ShapeN3072K768::G::kOutputRows, ShapeN3072K768::G::kInputRows, ShapeN3072K768::launch, nullptr,
    no_a4, launch_nvfp4_a4_pair, 65};

#undef INFERNIX_NEMOCHONK_NVFP4_REG

bool nvfp4_multi_k3072_launch(const Tensor& x, std::span<const Weight* const> weights,
                              std::span<Tensor* const> outs, cudaStream_t stream) {
    const std::int32_t parts = static_cast<std::int32_t>(weights.size());
    const std::int32_t T     = x.ne[1];
    if (parts < 2 || parts > Nvfp4MultiDesc::kMaxParts || static_cast<std::int32_t>(outs.size()) != parts ||
        T < 1 || T > 16 || x.dtype != DType::BF16 || x.ne[0] != 3072) {
        return false;
    }
    for (std::int32_t m = 0; m < parts; ++m) {
        const Weight* w = weights[m];
        const Tensor* o = outs[m];
        if (w == nullptr || o == nullptr || w->qtype != QType::NVFP4 ||
            w->layout != QuantLayout::BlockScaleK16M128x4 || w->k != 3072 || (w->n % 256) != 0 ||
            o->dtype != DType::BF16 || o->ne[0] != w->n || o->ne[1] != T) {
            return false;
        }
    }

    auto build_desc = [&](int block_rows) -> std::pair<Nvfp4MultiDesc, int> {
        Nvfp4MultiDesc d{};
        d.parts       = parts;
        int total_cta = 0;
        for (int m = 0; m < parts; ++m) {
            const Weight& w = *weights[m];
            d.codes[m]      = static_cast<const std::uint8_t*>(w.qdata);
            d.scales[m]     = static_cast<const std::uint8_t*>(w.scales);
            d.out[m]        = static_cast<__nv_bfloat16*>(outs[m]->data);
            d.alpha[m]      = 1.0F / w.weight_scale_divisor;
            d.rows[m]       = w.n;
            total_cta += w.n / block_rows;
            d.cta_end[m]    = total_cta;
        }
        return {d, total_cta};
    };

    if (T == 1) {
        // Use GemvR4Staged (4 rows/CTA) for smaller total N (DSA 4608 -> 1152 CTAs = 24 waves)
        // and GemvR16Staged (16 rows/CTA) for wide GDP (18432 -> 1152 CTAs = 24 waves).
        int total_n = 0;
        for (int m = 0; m < parts; ++m) total_n += weights[m]->n;
        if (total_n <= 8192) {
            using S = Nvfp4ScheduleInstance<GemvR4Staged, 3072>;
            auto [d, ctas] = build_desc(S::kBlockRows);
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), 0, stream},
                nvfp4_a16_gemv_multi_kernel<S>, static_cast<const __nv_bfloat16*>(x.data), d));
        } else {
            using S = Nvfp4ScheduleInstance<GemvR16Staged, 3072>;
            auto [d, ctas] = build_desc(S::kBlockRows);
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), 0, stream},
                nvfp4_a16_gemv_multi_kernel<S>, static_cast<const __nv_bfloat16*>(x.data), d));
        }
        return true;
    }
    if (T == 2) {
        using S = Nvfp4ScheduleInstance<SimtWpr2R4T2, 3072, 2, false>;
        auto [d, ctas] = build_desc(S::kBlockRows);
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), 0, stream},
            nvfp4_a16_simt_multi_kernel<S>, static_cast<const __nv_bfloat16*>(x.data), d, T));
        return true;
    }
    if (T <= 8) {
        using S = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<8, 16, 2>, 3072>;
        auto [d, ctas] = build_desc(S::kBlockRows);
        static constexpr auto kernel = nvfp4_a16_sliced_k_multi_kernel<S>;
        const int bytes              = nvfp4_prepare_shared<S::kSharedBytes, kernel>();
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), static_cast<std::size_t>(bytes),
             stream},
            kernel, static_cast<const __nv_bfloat16*>(x.data), d, 3072, T));
        return true;
    }
    // 9 <= T <= 16
    using S = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<16, 16, 1>, 3072>;
    auto [d, ctas] = build_desc(S::kBlockRows);
    static constexpr auto kernel = nvfp4_a16_sliced_k_multi_kernel<S>;
    const int bytes              = nvfp4_prepare_shared<S::kSharedBytes, kernel>();
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), static_cast<std::size_t>(bytes),
         stream},
        kernel, static_cast<const __nv_bfloat16*>(x.data), d, 3072, T));
    return true;
}

} // namespace infernix::ops::detail
