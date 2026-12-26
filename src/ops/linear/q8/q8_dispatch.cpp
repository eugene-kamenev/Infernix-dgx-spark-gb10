#include "ops/linear/q8/q8_a8.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/q8/q8_f16acc.h"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/q8/q8_shapes.h"

#include <array>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
using ShapeSelector = Q8Launch (*)(std::int32_t);

struct ShapeEntry {
    std::int32_t n;
    std::int32_t k;
    ShapeSelector select;
    // The shape's fast-path routes (LinearRoutes::Q8SlicedK), or null where it has none.
    ShapeSelector fast = nullptr;
    // The shape's column-invariant route, or null where it falls back to the SIMT pair.
    ShapeSelector invariant = nullptr;
};

template <class Geometry>
constexpr ShapeEntry shape(ShapeSelector select) {
    return {Geometry::kOutputRows, Geometry::kInputRows, select};
}

template <class Geometry>
constexpr ShapeEntry shape(ShapeSelector select, ShapeSelector invariant) {
    return {Geometry::kOutputRows, Geometry::kInputRows, select, nullptr, invariant};
}

// Qwen4-35B-A3B hyper-connection down projection ([260, 8192] fused down+inject, [256, 8192] down)
// is defined in shapes/n260_k8192.cu.

constexpr std::array kShapes{
    shape<Q8N1024K2048>(select_q8_n1024_k2048),     shape<Q8N1024K5120>(select_q8_n1024_k5120),
    shape<Q8N2048K4096>(select_q8_n2048_k4096),     shape<Q8N2048K4608>(select_q8_n2048_k4608),
    shape<Q8N2048K16384>(select_q8_n2048_k16384),   shape<Q8N4608K4608>(select_q8_n4608_k4608),
    shape<Q8N5120K4608>(select_q8_n5120_k4608),     shape<Q8N5120K6144>(select_q8_n5120_k6144),
    shape<Q8N5120K10240>(select_q8_n5120_k10240),   shape<Q8N5120K17408>(select_q8_n5120_k17408),
    shape<Q8N5120K25600>(select_q8_n5120_k25600),   shape<Q8N6144K5120>(select_q8_n6144_k5120),
    shape<Q8N9216K2048>(select_q8_n9216_k2048),     shape<Q8N12288K2048>(select_q8_n12288_k2048),
    ShapeEntry{9856, 2048, select_q8_n9856_k2048, select_q8_n9856_k2048_fast},
    shape<Q8N8192K2048>(select_q8_n8192_k2048),     shape<Q8N2048K8192>(select_q8_n2048_k8192),
    shape<Q8N14336K5120>(select_q8_n14336_k5120),   shape<Q8N17408K5120>(select_q8_n17408_k5120),
    shape<Q8N34816K5120>(select_q8_n34816_k5120),   shape<Q8N248320K5120>(select_q8_n248320_k5120, select_q8_n248320_k5120_invariant),
    // Qwen3.8-Flash-Next (N 324 and 320 are not 16-row multiples, so they bypass the geometry type).
    ShapeEntry{16384, 2560, select_q8_n16384_k2560, select_q8_n16384_k2560_fast, select_q8_n16384_k2560_invariant},
    ShapeEntry{12800, 2560, select_q8_n12800_k2560, nullptr, select_q8_n12800_k2560_invariant},
    ShapeEntry{13952, 2560, select_q8_n13952_k2560, nullptr, select_q8_n13952_k2560_invariant},
    ShapeEntry{1024, 2560, select_q8_n13952_k2560},
    ShapeEntry{128, 2560, select_q8_n13952_k2560},
    ShapeEntry{2560, 2560, select_q8_n2560_k2560, select_q8_n2560_k2560_fast,
               select_q8_n2560_k2560_invariant},
    ShapeEntry{1280, 2560, select_q8_n1280_k2560, select_q8_n1280_k2560_fast, select_q8_n1280_k2560_invariant},
    ShapeEntry{2560, 6144, select_q8_n2560_k6144, select_q8_n2560_k6144_fast},
    // DFlash2's feature_projection (the drafter companion's [2560, 12800] and [2304, 9216] context projections).
    ShapeEntry{2560, 12800, select_q8_n2560_k12800, select_q8_n2560_k12800_fast,
               select_q8_n2560_k12800_invariant},
    ShapeEntry{2304, 9216, select_q8_n2304_k9216},
    ShapeEntry{324, 10240, select_q8_n324_k10240},
    ShapeEntry{320, 10240, select_q8_n320_k10240, nullptr, select_q8_n320_k10240_invariant},
    ShapeEntry{10240, 320, select_q8_n10240_k320, nullptr, select_q8_n10240_k320_invariant},
    // Qwen4-35B-A3B hyper-connection down projections ([260, 8192] and [256, 8192]).
    ShapeEntry{260, 8192, select_q8_n260_k8192},
    ShapeEntry{256, 8192, select_q8_n260_k8192},
    ShapeEntry{2560, 640, select_q8_n2560_k640, nullptr, select_q8_n2560_k640_invariant},
    // NInfer's tunings for its own 2560-wide groupings.
    shape<Q8N6144K2560>(select_q8_n6144_k2560),   shape<Q8N10240K2560>(select_q8_n10240_k2560),
    shape<Q8N10240K5120>(select_q8_n10240_k5120), shape<Q8N12288K2560>(select_q8_n12288_k2560),
};

// Shapes without a tuned entry use the runtime-shape templates: predicated SIMT for decode and
// verification widths, MMA tiles beyond, each covering any row count and any K padded to 128.
// Both SIMT widths of a schedule pair reduce a column identically, so a column's output does not
// depend on how many columns (up to 8) share the call.
Q8Launch select_q8_generic(std::int32_t n, std::int32_t k, std::int32_t t) {
    (void)n;
    (void)k;
    if (t <= 4) return launch_q8_a16_simt_r8_t4;
    if (t <= 8) return launch_q8_a16_simt_r8_t8;
    if (t <= 64) return launch_q8_a16_mma_r32_t64;
    if (t <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

// The column-invariant route of a problem without its own: that SIMT pair at every width (the
// R8T8 launch takes wider calls eight columns at a time), so a column's bits are those of the
// call computing it alone.
Q8Launch select_q8_generic_invariant(std::int32_t t) {
    return t <= 4 ? launch_q8_a16_simt_r8_t4 : launch_q8_a16_simt_r8_t8;
}

const ShapeEntry* find_shape(std::int32_t n, std::int32_t k) {
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return &entry;
    }
    return nullptr;
}
} // namespace

// Every problem: the vocabulary head [248320, 5120] its own sliced family, the rest the runtime-shape
// SIMT pair.
bool q8_column_invariant_route(std::int32_t n, std::int32_t k) noexcept { return n > 0 && k > 0; }

Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearRoutes routes) {
    if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
    if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
    if (const auto* entry = find_shape(n, k)) {
        if (has_route(routes, LinearRoutes::Q8SlicedK) && entry->fast != nullptr) return entry->fast(t);
        return entry->select(t);
    }
    return select_q8_generic(n, k, t);
}

Q8Launch select_q8_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                          LinearRoutes routes) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q8 linear: unsupported policy");
    if (column_invariant(policy)) {
        if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
        if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
        if (const auto* entry = find_shape(n, k); entry != nullptr && entry->invariant != nullptr)
            return entry->invariant(t);
        return select_q8_generic_invariant(t);
    }
    return select_q8_a16_launch(n, k, t, routes);
}

namespace {
// FP32 output (a vocabulary head's logits): the [248320, 5120] head's own family, else the
// runtime-shape schedules; only those launches write FP32.
Q8Launch select_q8_fp32_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q8 linear: unsupported policy");
    if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
    if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
    const bool head = n == Q8N248320K5120::kOutputRows && k == Q8N248320K5120::kInputRows;
    if (column_invariant(policy)) {
        return head ? select_q8_n248320_k5120_invariant(t) : select_q8_generic_invariant(t);
    }
    return head ? select_q8_n248320_k5120(t) : select_q8_generic(n, k, t);
}
} // namespace

void q8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream) {
    if (out.dtype == DType::FP32) {
        select_q8_fp32_launch(w.n, w.k, x.ne[1], policy)(x, w, out, stream);
        return;
    }
    if (has_route(routes, LinearRoutes::F16Accumulate) && !column_invariant(policy) &&
        q8_f16acc_admits(w.n, w.k, x.ne[1]) && w.padded_shape[1] == w.k) {
        if (workspace == nullptr) {
            throw std::invalid_argument("q8 linear: the f16-accumulate route requires caller workspace");
        }
        q8_linear_f16acc(x, w, out, *workspace, stream);
        return;
    }
    // The W8A8 prefill route (q8_a8.h): admitted by A8/A4 activation policies on every registered
    // shape, or by the opt-in LinearRoutes::Q8A8 flag on high-N compute-bound shapes (N >= 4096,
    // where quantize_x overhead is amortized across >= 32 row tiles; smaller-N shapes like
    // [2048, 4096] measured slower than A16 on GB10). A16ColumnInvariant keeps exact tiles.
    if ((allows_a8(policy) || (has_route(routes, LinearRoutes::Q8A8) && w.n >= 4096)) &&
        !column_invariant(policy) && q8_a8_admits(w.n, w.k, x.ne[1])) {
        if (workspace == nullptr) {
            throw std::invalid_argument("q8 linear: the a8 prefill route requires caller workspace");
        }
        q8_linear_a8(x, w, out, *workspace, stream);
        return;
    }
    select_q8_launch(w.n, w.k, x.ne[1], policy, routes)(x, w, out, stream);
}

} // namespace infernix::ops::detail
