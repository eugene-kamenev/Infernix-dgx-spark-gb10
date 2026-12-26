#include "core/weight.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rg16_linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16_p12/bf16_p12_dispatch.h"
#include "ops/linear/f16acc/f16acc_plan.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/mxfp6/mxfp6_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_format.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_a8.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/q8/q8_dual_int8_ops.h"
#include "ops/linear/q8/q8_f16acc.h"
#include "ops/linear/qsa_group.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::A16ColumnInvariant:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
    case LinearPolicy::A8Only:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || (out.dtype != DType::BF16 && out.dtype != DType::FP32)) {
        throw std::invalid_argument("linear: x must be BF16 and out BF16 or FP32");
    }
    if (out.dtype == DType::FP32 && !linear_fp32_output(w.qtype)) {
        throw std::invalid_argument("linear: FP32 output needs a Q6, Q8, BF16, row FP8 or nvfp4_rg16 weight");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument(std::string("linear: expected [K,T] x [N,K] -> [N,T]: x=[") +
                                    std::to_string(x.ne[0]) + "," + std::to_string(x.ne[1]) + "] w=[n " +
                                    std::to_string(w.n) + ", k " + std::to_string(w.k) + "] out=[" +
                                    std::to_string(out.ne[0]) + "," + std::to_string(out.ne[1]) + "]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, LinearRoutes routes,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        // q8-dual-int8 / a8-activations: an admitted problem's activations encoded in the workspace, any width.
        if (const int limbs = detail::q8_dual_int8_limbs(routes);
            limbs != 0 && !has_route(routes, LinearRoutes::Q8A8) && workspace != nullptr &&
            !column_invariant(policy) &&
            detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1])) {
            detail::q8_dual_int8_linear(x, w, out, limbs, *workspace, stream);
            return;
        }
        detail::q8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16_P12:
        detail::bf16_p12_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream, routes);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
        detail::fp8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::FP8_E4M3FN_G32_E8M0:
        detail::mxfp8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::MXFP6_E3M2_G32_E8M0:
    case QType::MXFP6_E2M3_G32_E8M0:
        detail::mxfp6_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::NVFP4_MUL:
        // A dense nvfp4_rg16_v1 matrix (the 122B head, FP4-Local's vision MLP and merger): the
        // canonical W4A16 projection (exact sums), every policy.
        if (w.layout != QuantLayout::Rg16 || workspace == nullptr) { break; }
        rg16_linear(x, w, out, *workspace, stream);
        return;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

// The formats a vocabulary head is stored in.
bool linear_fp32_output(QType qtype) noexcept {
    return qtype == QType::Q6_G64_FP16 || qtype == QType::Q8_G32_FP16 || qtype == QType::BF16 ||
           qtype == QType::BF16_P12 || qtype == QType::FP8_E4M3FN_ROW_BF16 ||
           qtype == QType::FP8_E4M3FN_ROW_F32 || qtype == QType::NVFP4_MUL || is_mxfp6(qtype);
}

bool linear_column_invariant_route(QType qtype, std::int32_t output_rows,
                                   std::int32_t input_rows) noexcept {
    if (qtype == QType::Q4_G64_FP16) { return detail::q4_column_invariant_route(output_rows, input_rows); }
    if (qtype == QType::Q6_G64_FP16) { return detail::q6_column_invariant_route(output_rows, input_rows); }
    if (qtype == QType::Q8_G32_FP16) { return detail::q8_column_invariant_route(output_rows, input_rows); }
    if (is_fp8_row(qtype)) { return detail::fp8_linear_column_invariant_route(qtype, output_rows, input_rows); }
    if (qtype == QType::NVFP4) {
        return detail::nvfp4_linear_column_invariant_route(output_rows, input_rows);
    }
    // nvfp4_rg16_v1 sums exactly: every route is column-invariant.
    if (qtype == QType::NVFP4_MUL) { return true; }
    if (qtype == QType::BF16_P12) { return true; }
    if (is_mxfp6(qtype)) { return true; }
    return false;
}

std::size_t linear_f16_accumulate_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::f16_accumulate_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_fp8_a8_pair_block32_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::fp8_a8_pair_block32_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_mxfp8_a8_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::fp8_a8_block32_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_mxfp6_a8_workspace_bytes(std::int32_t input_rows, std::int32_t tokens) {
    return detail::fp8_a8_block32_workspace_capacity_bytes(tokens, input_rows);
}

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens, LinearRoutes routes) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }
    if (column_invariant(policy) && !linear_column_invariant_route(qtype, output_rows, input_rows)) {
        // One A16 call per column.
        return linear_workspace_capacity_bytes(qtype, output_rows, input_rows, LinearPolicy::A16Only,
                                               1, 1, routes);
    }

    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy, LinearRoutes::Exact);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy, LinearRoutes::Exact);
        // The query does not see the route flags: the f16-accumulate route's encoded activation and
        // the W8A8 prefill route's encoded batch wherever the interval reaches them (the larger of
        // the two; only one runs per call).
        if (column_invariant(policy)) { return 0; }
        {
            const std::size_t f16acc =
                detail::q8_f16acc_workspace_capacity_bytes(output_rows, input_rows, max_tokens);
            const std::size_t a8 =
                detail::q8_a8_workspace_capacity_bytes(output_rows, input_rows, max_tokens);
            const std::size_t dual =
                detail::q8_dual_int8_workspace_bytes(output_rows, input_rows, input_rows, max_tokens, routes);
            return std::max({f16acc, a8, dual});
        }
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::BF16_P12:
        return 0;
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
        return detail::fp8_linear_workspace_capacity_bytes(qtype, output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::FP8_E4M3FN_G32_E8M0:
        return detail::mxfp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy, min_tokens, max_tokens);
    case QType::MXFP6_E3M2_G32_E8M0:
    case QType::MXFP6_E2M3_G32_E8M0:
        return detail::mxfp6_linear_workspace_capacity_bytes(output_rows, input_rows, policy, min_tokens, max_tokens);
    case QType::NVFP4_MUL:
        // The encoded activations grow with the columns.
        return rg16_linear_workspace_bytes(output_rows, input_rows, max_tokens);
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    validate_linear_semantics(x, w, out, policy);
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("linear: unsupported route set");
    }
    if (column_invariant(policy) && !linear_column_invariant_route(w.qtype, w.n, w.k)) {
        // No dedicated column-invariant route: the exact one-column route, once per column.
        for (std::int32_t column = 0; column < x.ne[1]; ++column) {
            const Tensor x_column = x.slice(1, column, 1);
            Tensor out_column     = out.slice(1, column, 1);
            linear(x_column, w, out_column, LinearPolicy::A16Only, workspace, stream);
        }
        return;
    }
    dispatch_linear(x, w, out, policy, routes, &workspace, stream);
}

bool linear_qsa_group_supported(const Weight& w, const Tensor* const* parts, LinearPolicy policy) noexcept {
    const bool q8    = w.qtype == QType::Q8_G32_FP16;
    const bool mxfp8 = w.qtype == QType::FP8_E4M3FN_G32_E8M0;
    const bool flash_next = w.n == 13952 && w.k == 2560 && (q8 || mxfp8);
    const bool qwen4_35b  = w.n == 9856 && w.k == 2048 && q8;
    // Q8 under A16ColumnInvariant takes its own SIMT route in linear(), which has no segmented form.
    if ((!flash_next && !qwen4_35b) || (q8 && column_invariant(policy)) ||
        !valid_linear_policy(policy) || parts == nullptr) {
        return false;
    }
    const std::int32_t* expected_rows =
        qwen4_35b ? detail::kQsaGroupRows35B : detail::kQsaGroupRows;
    for (std::int32_t i = 0; i < kQsaGroupSegments; ++i) {
        const Tensor* part = parts[i];
        if (part == nullptr || part->dtype != DType::BF16 || part->data == nullptr || !part->is_contiguous() ||
            part->ne[0] != expected_rows[i] || part->ne[1] != parts[0]->ne[1] || part->ne[2] != 1 ||
            part->ne[3] != 1 ||
            reinterpret_cast<std::uintptr_t>(part->data) % 16 != 0) {
            return false;
        }
    }
    return true;
}

void linear_qsa_group(const Tensor& x, const Weight& w, Tensor* const* parts, LinearPolicy policy,
                      WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    if (!linear_qsa_group_supported(w, parts, policy) || !valid_linear_routes(routes) || x.dtype != DType::BF16 ||
        !x.is_contiguous() || x.ne[0] != w.k || x.ne[1] != parts[0]->ne[1] || x.ne[1] <= 0) {
        throw std::invalid_argument("linear_qsa_group: unsupported weight, segments or input");
    }
    detail::QsaGroupParts out{};
    for (std::int32_t i = 0; i < kQsaGroupSegments; ++i) { out.data[i] = static_cast<__nv_bfloat16*>(parts[i]->data); }
    if (w.qtype == QType::Q8_G32_FP16) {
        const LinearRoutes effective_routes =
            allows_a8(policy) ? (routes | LinearRoutes::Q8A8) : routes;
        if (w.n == 9856 && w.k == 2048) {
            detail::q8_qsa_group_n9856_k2048(x, w, out, effective_routes, &workspace, stream);
        } else {
            detail::q8_qsa_group(x, w, out, effective_routes, &workspace, stream);
        }
    } else {
        (void)detail::validate_mxfp8_weight(w, "linear_qsa_group");
        // MXFP8's routes give a column the same bits at every T; column invariance masks the others.
        detail::mxfp8_qsa_group(x, w, out, column_invariant(policy) ? LinearRoutes::Exact : routes, &workspace, stream);
    }
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, LinearRoutes::Exact, nullptr, stream);
}

bool linear_gated_rmsnorm_supported(const Weight& w, const Tensor& norm_weight,
                                    std::int32_t head_dim, LinearPolicy policy,
                                    LinearRoutes routes, std::int32_t columns) noexcept {
    return detail::nvfp4_gated_rmsnorm_supported(w, norm_weight, head_dim, policy, routes, columns);
}

void linear_gated_rmsnorm(const Tensor& x, const Tensor& z, const Tensor& norm_weight,
                          std::int32_t head_dim, RmsGate gate, float eps, const Weight& w,
                          Tensor& out, LinearPolicy policy, WorkspaceArena& workspace,
                          cudaStream_t stream, LinearRoutes routes) {
    detail::nvfp4_gated_rmsnorm_dispatch(x, z, norm_weight, head_dim, gate == RmsGate::Sigmoid, eps,
                                         w, out, policy, &workspace, stream, routes);
}

void linear_pair_bf16(const Tensor& x, const Weight& w0, Tensor& out0, const Weight& w1,
                      Tensor& out1, cudaStream_t stream) {
    if (detail::bf16_pair_skinny_launch(x, w0, out0, w1, out1, stream)) { return; }
    linear(x, w0, out0, stream);
    linear(x, w1, out1, stream);
}

void linear_multi_nvfp4(const Tensor& x, std::span<const Weight* const> weights,
                        std::span<Tensor* const> outs, LinearPolicy policy,
                        WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    if (!column_invariant(policy) && detail::nvfp4_multi_k3072_launch(x, weights, outs, stream)) {
        return;
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        linear(x, *weights[i], *outs[i], policy, workspace, stream, routes);
    }
}

} // namespace infernix::ops
