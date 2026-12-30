#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"
#include "ops/linear/nvfp4/nvfp4_invariant_ring.cuh"

namespace infernix::ops::detail {
namespace {

template <int N, int K, bool A4>
struct MuseGlimmerNvfp4Shape {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv = std::conditional_t<
        (K % 512) == 0,
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>,
        Nvfp4A16GemvSchedule<8, 2, 8, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
        if constexpr (N == 6656 && K == 4096) {
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 2, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
            if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
            if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
            return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
        } else if constexpr (N == 8704 && K == 6656) {
            using T32R32S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 32, 2, Cache::ca, Cache::cg_evict_first,
                                                          Nvfp4ActivationStage::ActiveOnly, 2, 2, 1>;
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 2, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, T32R32S2A1>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
            if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 128, 32, 16, 1, 2>>;
            if (tokens <= 128) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 128, 32, 16, 2, 1>>;
            if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
            if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
            return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
        } else if constexpr (N == 6656 && K == 33280) {
            using T64R64S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 64, 1, Cache::ca, Cache::cg_evict_first,
                                                          Nvfp4ActivationStage::ActiveOnly, 2, 4, 1>;
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 2, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 4, 1>>;
            if (tokens <= 64) return nvfp4_linear_a16_sliced_k_dyn<Geometry, T64R64S2A1>;
            if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 128) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 128, 32, 16, 2, 1>>;
            if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
            if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
            return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
        }
        if constexpr ((K % 512) == 0) {
            using T24R32S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 24, 2, Cache::ca, Cache::cg_evict_first,
                                                          Nvfp4ActivationStage::ActiveOnly, 2, 2, 1>;
            using T32R32S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 32, 2, Cache::ca, Cache::cg_evict_first,
                                                          Nvfp4ActivationStage::ActiveOnly, 2, 2, 1>;
            using T64R64S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 64, 1, Cache::ca, Cache::cg_evict_first,
                                                          Nvfp4ActivationStage::ActiveOnly, 2, 4, 1>;
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, T24R32S2A1>;
            if (tokens <= 32) {
                if constexpr (N == 6656 && K == 19968) {
                    return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 4, 1>>;
                }
                return nvfp4_linear_a16_sliced_k_dyn<Geometry, T32R32S2A1>;
            }
            if (tokens <= 48) return nvfp4_linear_a16_sliced_k_dyn<Geometry, T64R64S2A1>;
            if (tokens <= 64) {
                if constexpr (N == 39936 && K == 6656) {
                    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
                }
                if constexpr (N == 6656 && K == 19968) {
                    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
                }
                return nvfp4_linear_a16_sliced_k_dyn<Geometry, T64R64S2A1>;
            }
        } else {
            if (tokens <= 24) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        }
        if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
        if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        // A statically calibrated MLP matrix (Muse's W4A4 MLP) must never silently run as A16.
        // The attention and drafter shapes also carry ModelOpt's multiplier input_scale, so only
        // the calibrated MLP shapes refuse a policy that does not admit 4-bit activations.
        if constexpr ((N == 39936 && K == 6656) || (N == 6656 && K == 19968)) {
            refuse_nvfp4_static_a4_as_a16(w);
        }
        select_a16(x.ne[1])(x, w, y, stream);
    }

    // Muse's calibrated MLP matrices use a static 4-bit activation scale at every width. The
    // drafter's uncalibrated matrices of the same shapes stay A16 (A4=false) and never use this
    // route; the A16 launch refuses a calibrated matrix instead of skipping its quantizer.
    static Nvfp4A4Route select_a4(std::int32_t tokens) {
        if constexpr (N == 39936 && K == 6656) {
            using T16R64           = Nvfp4A4MmaSchedule<16, 64, 512, 1, 4, 2, 2, Cache::cg, Cache::ca>;
            using T32R128          = Nvfp4A4MmaSchedule<32, 128, 512, 2, 4, 2, 1, Cache::cg, Cache::ca>;
            using T64R64           = Nvfp4A4MmaSchedule<64, 64, 512, 4, 2, 2, 1, Cache::cg, Cache::ca>;
            using T128R64          = Nvfp4A4MmaSchedule<128, 64, 256, 4, 2, 2, 1>;
            using T128R128Resident = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;
            if (tokens >= 256) return nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled256>();
            if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
            if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, T32R128>();
            if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T64R64>();
            if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T128R64>();
            return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
        } else if constexpr (N == 6656 && K == 19968) {
            using T16R32           = Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 2, 3, Cache::cg, Cache::ca>;
            using T32R32           = Nvfp4A4MmaSchedule<32, 32, 512, 2, 2, 2, 3, Cache::cg, Cache::ca>;
            using T64R32           = Nvfp4A4MmaSchedule<64, 32, 512, 2, 2, 2, 2, Cache::cg, Cache::ca>;
            using T128R128Resident = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;
            if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R32>();
            if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, T32R32>();
            if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T64R32>();
            if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
            if (nvfp4_n6656_k19968_tma_layout(tokens) == Nvfp4ScaleLayout::Tiled128) {
                return tokens > 256 ? nvfp4_a4_tma_narrow_reciprocal_route()
                                    : nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled128>();
            }
            return nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled256>();
        } else {
            (void)tokens;
            return nvfp4_a4_tma_route<Nvfp4ScaleLayout::Tiled256>();
        }
    }

    static void launch_a4(const Tensor& x, const Weight& w, Tensor& y, Nvfp4A4Workspace scratch,
                          cudaStream_t stream) {
        launch_nvfp4_a4<select_a4>(x, w, y, scratch, stream);
    }

    static void launch_invariant(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        const int tokens = x.ne[1];
        if (tokens <= 8)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>(x, w, y,
                                                                                         stream);
        if (tokens <= 16) {
            if constexpr (N == 6656 && K == 4096) {
                return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 8, 2>>(x, w, y,
                                                                                          stream);
            }
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>(
                x, w, y, stream);
        }
        // Double-buffered 256B-coalesced weight staging with 1-stage L2-hot activation staging
        // keeps T=17..64 near DRAM bandwidth without slice-ring's 2x strided DRAM amplification;
        // T>64 runs the paired-slice 64x128 ring with Grouped CTA rasterization.
        using T24R32S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 24, 2, Cache::ca, Cache::cg_evict_first,
                                                      Nvfp4ActivationStage::ActiveOnly, 2, 2, 1>;
        using T32R32S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 32, 2, Cache::ca, Cache::cg_evict_first,
                                                      Nvfp4ActivationStage::ActiveOnly, 2, 2, 1>;
        using T64R64S2A1 = Nvfp4A16SlicedKMmaSchedule<8, 64, 1, Cache::ca, Cache::cg_evict_first,
                                                      Nvfp4ActivationStage::ActiveOnly, 2, 4, 1>;
        if (tokens <= 24)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, T24R32S2A1>(x, w, y, stream);
        if (tokens <= 32)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, T32R32S2A1>(x, w, y, stream);
        if constexpr (N == 6656 && K == 4096) {
            // GB10: group-major quad-slice ring beats T64R64S2A1 by 11.2-14.6% at T=33..64,
            // bit-exact with KSlices=8.
            return nvfp4_linear_invariant_ring<Geometry, 8>(x, w, y, stream);
        }
        if (tokens <= 64)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, T64R64S2A1>(x, w, y, stream);
        nvfp4_linear_invariant_ring<Geometry, 8>(x, w, y, stream);
    }

    // AllowA4Residual (nvfp4_column_terms.cuh): the DFlash2 drafter's blocks of several lanes and the
    // prompt calls of the weights-only quantization routes.
    static void launch_residual(const Tensor& x, const Weight& w, Tensor& y, WorkspaceArena& workspace,
                                cudaStream_t stream) {
        if constexpr ((N == 8704 && K == 6656) || (N == 6656 && K == 4096)) {
            constexpr int kK = K;
            const int tokens = x.ne[1];
            auto scope       = workspace.scope();
            const auto terms = allocate_nvfp4_column_terms(workspace, tokens, kK, kNvfp4ColumnTerms);
            if (tokens > 128) {
                launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
                return launch_nvfp4_column_terms_tma(w, terms, y, stream);
            }
            launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms>(x, terms, stream);
            using Tile16    = Nvfp4TermsTile<kNvfp4ColumnTerms, 16, 64, 256, 1, 4, 3, 2>;
            using Tile32    = Nvfp4TermsTile<kNvfp4ColumnTerms, 32, 64, 256, 2, 4, 2, 2>;
            using Tile64    = std::conditional_t<
                N == 6656,
                Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 32, 256, 4, 2, 2, 2>,
                Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 64, 256, 4, 2, 2, 1>>;
            if (tokens <= 16) return launch_nvfp4_column_terms_gemm<kK, Tile16>(w, terms, y, stream);
            if (tokens <= 32) return launch_nvfp4_column_terms_gemm<kK, Tile32>(w, terms, y, stream);
            launch_nvfp4_column_terms_gemm<kK, Tile64>(w, terms, y, stream);
        } else if constexpr ((N == 39936 && K == 6656) || (N == 6656 && K == 19968)) {
            refuse_nvfp4_static_a4_as_a16(w);
            constexpr int kK = K;
            const int tokens = x.ne[1];
            auto scope       = workspace.scope();
            const auto terms = allocate_nvfp4_column_terms(workspace, tokens, kK, kNvfp4ColumnTerms);
            if (tokens > 64) {
                launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
                return launch_nvfp4_column_terms_tma(w, terms, y, stream);
            }
            launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms>(x, terms, stream);
            using Tile16    = Nvfp4TermsTile<kNvfp4ColumnTerms, 16, 64, 256, 1, 4, 3, 2>;
            using Tile32    = Nvfp4TermsTile<kNvfp4ColumnTerms, 32, 64, 256, 2, 4, 2, 2>;
            using Tile64    = std::conditional_t<
                N == 6656,
                Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 32, 256, 4, 2, 2, 2>,
                Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 64, 256, 4, 2, 2, 1>>;
            if (tokens <= 16) return launch_nvfp4_column_terms_gemm<kK, Tile16>(w, terms, y, stream);
            if (tokens <= 32) return launch_nvfp4_column_terms_gemm<kK, Tile32>(w, terms, y, stream);
            launch_nvfp4_column_terms_gemm<kK, Tile64>(w, terms, y, stream);
        } else if constexpr (N == 6656 && K == 33280) {
            constexpr int kK = K;
            const int tokens = x.ne[1];
            auto scope       = workspace.scope();
            const auto terms = allocate_nvfp4_column_terms(workspace, tokens, kK, kNvfp4ColumnTerms);
            if (tokens > 64) {
                launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms, kNvfp4ColumnTermsTiled>(x, terms, stream);
                return launch_nvfp4_column_terms_tma(w, terms, y, stream);
            }
            launch_nvfp4_column_terms_encode<kK, kNvfp4ColumnTerms>(x, terms, stream);
            using Tile16 = Nvfp4TermsTile<kNvfp4ColumnTerms, 16, 64, 512, 1, 4, 2, 2>;
            using Tile32 = Nvfp4TermsTile<kNvfp4ColumnTerms, 32, 64, 512, 2, 4, 2, 1>;
            using Tile64 = Nvfp4TermsTile<kNvfp4ColumnTerms, 64, 32, 256, 4, 2, 2, 2>;
            if (tokens <= 16) return launch_nvfp4_column_terms_gemm<kK, Tile16>(w, terms, y, stream);
            if (tokens <= 32) return launch_nvfp4_column_terms_gemm<kK, Tile32>(w, terms, y, stream);
            launch_nvfp4_column_terms_gemm<kK, Tile64>(w, terms, y, stream);
        }
    }

    static std::size_t residual_bytes(std::int32_t tokens) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_nvfp4_column_terms(layout, tokens, K, kNvfp4ColumnTerms);
        return layout.peak_bytes(1);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return A4; }
};

#define INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(SYM, N, K, A4)                                           \
    const Nvfp4LinearShape SYM{N,                                                                  \
                               K,                                                                  \
                               MuseGlimmerNvfp4Shape<N, K, A4>::launch_a16,                        \
                               A4 ? MuseGlimmerNvfp4Shape<N, K, A4>::launch_a4 : nullptr,          \
                               MuseGlimmerNvfp4Shape<N, K, A4>::uses_a4,                           \
                               nullptr,                                                            \
                               0,                                                                  \
                               nullptr,                                                            \
                               ((N == 8704 && K == 6656) || (N == 6656 && K == 4096))               \
                                   ? MuseGlimmerNvfp4Shape<N, K, A4>::launch_invariant              \
                                   : nullptr,                                                       \
                               false,                                                              \
                               ((N == 8704 && K == 6656) || (N == 6656 && K == 4096) ||            \
                                (N == 39936 && K == 6656) || (N == 6656 && K == 19968) ||           \
                                (N == 6656 && K == 33280))                                          \
                                   ? MuseGlimmerNvfp4Shape<N, K, A4>::launch_residual               \
                                   : nullptr,                                                       \
                               ((N == 8704 && K == 6656) || (N == 6656 && K == 4096) ||            \
                                (N == 39936 && K == 6656) || (N == 6656 && K == 19968) ||           \
                                (N == 6656 && K == 33280))                                          \
                                   ? MuseGlimmerNvfp4Shape<N, K, A4>::residual_bytes                \
                                   : nullptr};

} // namespace

INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8704K6656, 8704, 6656, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K4096, 6656, 4096, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N39936K6656, 39936, 6656, true)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K19968, 6656, 19968, true)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K33280, 6656, 33280, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8960K1536, 8960, 1536, false)

#undef INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE

} // namespace infernix::ops::detail
