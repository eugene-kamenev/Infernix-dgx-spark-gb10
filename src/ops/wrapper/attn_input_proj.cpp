#include "core/weight.h"
#include "infernix/ops/attn_input_proj.h"

#include "ops/attn_input_proj/bf16/bf16_attn_input_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "ops/attn_input_proj/q8/q8_attn_input_plan.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_shapes.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_matrix(const Tensor& tensor, std::int32_t rows, std::int32_t cols, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != cols ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_rowsplit(const Weight& weight, QType qtype, std::int32_t rows, const char* label) {
    const bool q4_planes =
        qtype != QType::Q4_G64_FP16 || (weight.qhigh == nullptr && weight.high_plane_bytes == 0);
    const bool q5_planes =
        qtype != QType::Q5_G64_FP16 || (weight.qhigh != nullptr && weight.high_plane_bytes != 0);
    if (weight.qtype != qtype || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 64 || weight.group != 64 ||
        weight.ndim != 2 || weight.n != rows || weight.k != 5120 || weight.shape[0] != rows ||
        weight.shape[1] != 5120 || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != 5120 || !q4_planes || !q5_planes ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 4) ||
        (qtype == QType::Q5_G64_FP16 && !aligned_to(weight.qhigh, 16))) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_q8_rowsplit(const Weight& weight, std::int32_t rows, std::int32_t hidden,
                         const char* label) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.group != 32 ||
        weight.ndim != 2 || weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr ||
        weight.high_plane_bytes != 0 || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_bf16_contiguous(const Weight& weight, std::int32_t rows, std::int32_t hidden,
                             const char* label) {
    const std::uint64_t payload_bytes = static_cast<std::uint64_t>(rows) *
                                        static_cast<std::uint64_t>(hidden) * sizeof(std::uint16_t);
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.payload_bytes < payload_bytes || weight.high_plane_bytes != 0 || weight.ndim != 2 ||
        weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.group_size != 0 || weight.group != 0 || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

// Every registered parent (BF16, NVFP4, FP8, Q8 [9216,2048] and [17408,3072], the Q4/Q5 pair) has a dedicated
// column-invariant route.
void validate_policy(LinearPolicy policy, QType qtype) {
    (void)qtype;
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::A16ColumnInvariant:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
        return;
    }
    throw std::invalid_argument("attn_input_proj: invalid compute policy");
}

void dispatch_single_parent(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                            Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena* workspace,
                            cudaStream_t stream) {
    validate_policy(policy, weight.qtype);
    if (weight.qtype == QType::BF16) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        require_bf16_contiguous(weight, kRows, kHidden, "query/key/gate/value weight");
        detail::bf16_attn_input_dispatch(x, weight, q, gate, k, v, stream, column_invariant(policy));
        return;
    }

    if (weight.qtype == QType::NVFP4) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
        }
        detail::nvfp4_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream);
        return;
    }

    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_fp8_weight(weight, "fp8 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
        }
        detail::fp8_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream);
        return;
    }

    if (weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        // Qwen3.5-122B-A10B: 32 query and 2 key/value heads of 256 over H 3072.
        constexpr std::int32_t kHidden = 3072;
        constexpr std::int32_t kQRows  = 8192;
        constexpr std::int32_t kKvRows = 512;
        constexpr std::int32_t kRows   = 17408;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        detail::validate_fp8_weight(weight, "fp8 attn_input_proj");
        if (weight.n != kRows || weight.k != kHidden) {
            throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
        }
        detail::fp8_attn_input_n17408_dispatch(x, weight, q, gate, k, v, policy, workspace,
                                               stream);
        return;
    }

    // The Q8 MTP parents: the Qwen3.6-35B-A3B's [9216, 2048] (16 query and 2 key/value heads of 256)
    // and the Qwen3.5-122B-A10B's [17408, 3072] (32 and 2).
    const bool n17408           = weight.n == 17408;
    const std::int32_t hidden   = n17408 ? 3072 : 2048;
    const std::int32_t q_rows   = n17408 ? 8192 : 4096;
    constexpr std::int32_t kKvRows = 512;
    const std::int32_t rows     = n17408 ? 17408 : 9216;
    const std::int32_t cols     = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    require_matrix(x, hidden, cols, "x");
    require_matrix(q, q_rows, cols, "q");
    require_matrix(gate, q_rows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_q8_rowsplit(weight, rows, hidden, "query/key/gate/value weight");
    detail::q8_attn_input_dispatch(x, weight, q, gate, k, v, stream, column_invariant(policy));
}

} // namespace

std::size_t attn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                                     std::int32_t input_rows, LinearPolicy policy,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    validate_policy(policy, parent_qtype);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("attn_input_proj workspace: invalid token interval");
    }

    switch (parent_qtype) {
    case QType::BF16:
        if (parent_rows != 14336 || input_rows != 5120) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported BF16 profile");
        }
        return 0;
    case QType::NVFP4:
        if (parent_rows == 13952 && input_rows == 2560 && !column_invariant(policy)) {
            const std::size_t pair =
                max_tokens >= 52
                    ? detail::nvfp4_a4_workspace_capacity_bytes(
                          max_tokens, 2560, detail::kNvfp4A4ResidualTerms, true)
                    : 0;
            const std::size_t rht16_a16 =
                static_cast<std::size_t>(max_tokens) * 2560U * sizeof(std::uint16_t);
            return std::max(pair, rht16_a16);
        }
        if (parent_rows != detail::Nvfp4N14336K5120::kOutputRows ||
            input_rows != detail::Nvfp4N14336K5120::kInputRows) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_attn_input_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        if (parent_rows != detail::Fp8N14336K5120::kOutputRows ||
            input_rows != detail::Fp8N14336K5120::kInputRows) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported FP8 profile");
        }
        return detail::fp8_attn_input_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_F32:
        if (parent_rows != 17408 || input_rows != 3072) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported FP8 profile");
        }
        return detail::fp8_attn_input_n17408_workspace_capacity_bytes(policy, min_tokens,
                                                                      max_tokens);
    case QType::Q8_G32_FP16: {
        if (!(parent_rows == 9216 && input_rows == 2048) && !(parent_rows == 17408 && input_rows == 3072)) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported Q8 profile");
        }
        const std::int32_t q_rows = parent_rows == 17408 ? 8192 : 4096;
        (void)detail::q8_attn_input_resolve_plan(
            {input_rows, q_rows, 512, parent_rows, input_rows, min_tokens}, column_invariant(policy));
        (void)detail::q8_attn_input_resolve_plan(
            {input_rows, q_rows, 512, parent_rows, input_rows, max_tokens}, column_invariant(policy));
        return 0;
    }
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("attn_input_proj workspace: unsupported parent qtype");
}

void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     cudaStream_t stream) {
    attn_input_proj(x, query_key_weight, gate_value_weight, q, gate, k, v, LinearPolicy::A16Only,
                    stream);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_weight,
                     const Weight& gate_value_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     LinearPolicy policy, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("attn_input_proj: invalid compute policy");
    }
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kQRows  = 6144;
    constexpr std::int32_t kKvRows = 1024;
    const std::int32_t cols        = x.ne[1];
    require_matrix(x, kHidden, cols, "x");
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_rowsplit(query_key_weight, QType::Q4_G64_FP16, kQRows + kKvRows, "query/key weight");
    require_rowsplit(gate_value_weight, QType::Q5_G64_FP16, kQRows + kKvRows, "gate/value weight");

    detail::q4_q5_attn_input_dispatch(x, query_key_weight, gate_value_weight, q, gate, k, v,
                                      stream, column_invariant(policy));
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, policy, &workspace,
                           stream);
}

bool attn_input_proj_fused_rmsnorm_nvfp4_eligible(const Weight& weight, LinearPolicy policy,
                                                  std::int32_t tokens) {
    return policy == LinearPolicy::AllowA4 && detail::nvfp4_attn_input_tma_route(tokens) &&
           weight.qtype == QType::NVFP4 && weight.layout == QuantLayout::BlockScaleK16M128x4 &&
           weight.n == 14336 && weight.k == 5120;
}

void attn_input_proj_fused_rmsnorm_nvfp4(const Tensor& residual, const Tensor& norm_weight,
                                         float eps, const Weight& projection_weight, Tensor& q,
                                         Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                                         WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = residual.ne[1];
    if (!attn_input_proj_fused_rmsnorm_nvfp4_eligible(projection_weight, policy, tokens)) {
        throw std::invalid_argument("fused rmsnorm attn_input_proj: unsupported route");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "fused rmsnorm attn_input_proj: eps must be positive and finite");
    }
    require_matrix(residual, 5120, tokens, "residual");
    if (norm_weight.dtype != DType::BF16 || norm_weight.ne[0] != 5120 || norm_weight.ne[1] != 1 ||
        norm_weight.ne[2] != 1 || norm_weight.ne[3] != 1 || !norm_weight.is_contiguous() ||
        !aligned_to(norm_weight.data, 16)) {
        throw std::invalid_argument("fused rmsnorm attn_input_proj: invalid norm weight");
    }
    require_matrix(q, 6144, tokens, "q");
    require_matrix(gate, 6144, tokens, "gate");
    require_matrix(k, 1024, tokens, "k");
    require_matrix(v, 1024, tokens, "v");
    detail::validate_nvfp4_weight(projection_weight, "fused rmsnorm attn_input_proj");
    detail::nvfp4_attn_input_fused_rmsnorm_launch(residual, norm_weight, eps, projection_weight, q,
                                                  gate, k, v, workspace, stream);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, LinearPolicy::A16Only,
                           nullptr, stream);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_value_weight, Tensor& q, Tensor& k,
                     Tensor& v, cudaStream_t stream) {
    const std::int32_t hidden = x.ne[0];
    const std::int32_t cols   = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    if (query_key_value_weight.qtype == QType::NVFP4) {
        // Muse Glimmer 1.5's DFlash2 drafter: 32 query and 8 K/V heads over H 6656.
        detail::validate_nvfp4_weight(query_key_value_weight, "nvfp4 attn_input_proj");
        if (query_key_value_weight.n != 6144 || query_key_value_weight.k != 6656) {
            throw std::invalid_argument("nvfp4 attn_input_proj: unsupported Q/K/V parent");
        }
        require_matrix(x, 6656, cols, "x");
        require_matrix(q, 4096, cols, "q");
        require_matrix(k, 1024, cols, "k");
        require_matrix(v, 1024, cols, "v");
        detail::nvfp4_dflash2_attn_input_launch(x, query_key_value_weight, q, k, v, stream);
        return;
    }
    // The 35B-A3B DFlash drafter (2048; 32Q/8KV) and the DFlash2 drafters: Qwen4-35B-A3B's (2048;
    // 16Q/2KV), Qwen3.8-Flash-Next's (2560), Qwen3.5-122B-A10B's (3072), Qwen3.8-27B's (5120) and
    // Inkling 2 Mini's (2304).
    if (hidden != 2048 && hidden != 2560 && hidden != 3072 && hidden != 5120 && hidden != 2304) {
        throw std::invalid_argument("attn_input_proj: unsupported Q8 Q/K/V profile");
    }
    const bool qwen4_35b_dflash2 = hidden == 2048 && query_key_value_weight.n == 2560;
    const bool nemochonk_dflash2 = hidden == 3072 && query_key_value_weight.n == 5120;
    const std::int32_t q_rows =
        qwen4_35b_dflash2 ? 2048 : (nemochonk_dflash2 ? 3072 : 4096);
    const std::int32_t kv_rows   = qwen4_35b_dflash2 ? 256 : 1024;
    const std::int32_t rows      = q_rows + 2 * kv_rows;
    require_matrix(x, hidden, cols, "x");
    require_matrix(q, q_rows, cols, "q");
    require_matrix(k, kv_rows, cols, "k");
    require_matrix(v, kv_rows, cols, "v");
    require_q8_rowsplit(query_key_value_weight, rows, hidden, "query/key/value weight");

    detail::q8_attn_input_dispatch(x, query_key_value_weight, q, k, v, stream);
}

void attn_input_proj(const Tensor& x, const Weight& projection_weight, Tensor& q, Tensor& gate,
                     Tensor& k, Tensor& v, Tensor& iq, Tensor& ik, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    const bool is_2560           = x.ne[0] == 2560;
    const bool is_2048           = x.ne[0] == 2048;
    const std::int32_t kHidden   = is_2048 ? 2048 : 2560;
    const std::int32_t kQRows    = is_2048 ? 4096 : 6144;
    constexpr std::int32_t kKvRows = 512;
    constexpr std::int32_t kIqRows = 512;
    constexpr std::int32_t kIkRows = 128;
    const std::int32_t kRows     = 2 * kQRows + 2 * kKvRows + kIqRows + kIkRows;
    if (!is_2560 && !is_2048) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported hidden dimension");
    }
    require_matrix(x, kHidden, cols, "x");
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_matrix(iq, kIqRows, cols, "iq");
    require_matrix(ik, kIkRows, cols, "ik");
    detail::validate_nvfp4_weight(projection_weight, "nvfp4 attn_input_proj");
    if (projection_weight.n != kRows || projection_weight.k != kHidden) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
    }
    if (is_2048) {
        detail::launch_nvfp4_n9856_k2048_split(x, projection_weight, q, gate, k, v, iq, ik, stream);
    } else {
        detail::launch_nvfp4_n13952_k2560_split(x, projection_weight, q, gate, k, v, iq, ik, stream);
    }
}

void attn_input_proj(const Tensor& x, const Weight& projection_weight, Tensor& q, Tensor& gate,
                     Tensor& k, Tensor& v, Tensor& iq, Tensor& ik, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    validate_policy(policy, projection_weight.qtype);
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("attn_input_proj: unsupported route set");
    }
    const std::int32_t cols = x.ne[1];
    if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
    const bool is_2560           = x.ne[0] == 2560;
    const bool is_2048           = x.ne[0] == 2048;
    const std::int32_t kHidden   = is_2048 ? 2048 : 2560;
    const std::int32_t kQRows    = is_2048 ? 4096 : 6144;
    constexpr std::int32_t kKvRows = 512;
    constexpr std::int32_t kIqRows = 512;
    constexpr std::int32_t kIkRows = 128;
    const std::int32_t kRows     = 2 * kQRows + 2 * kKvRows + kIqRows + kIkRows;
    if (!is_2560 && !is_2048) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported hidden dimension");
    }
    require_matrix(x, kHidden, cols, "x");
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    require_matrix(iq, kIqRows, cols, "iq");
    require_matrix(ik, kIkRows, cols, "ik");
    detail::validate_nvfp4_weight(projection_weight, "nvfp4 attn_input_proj");
    if (projection_weight.n != kRows || projection_weight.k != kHidden) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
    }
    if (is_2048) {
        detail::launch_nvfp4_n9856_k2048_split(x, projection_weight, q, gate, k, v, iq, ik, stream,
                                                policy, routes, &workspace);
    } else {
        detail::launch_nvfp4_n13952_k2560_split(x, projection_weight, q, gate, k, v, iq, ik, stream,
                                                policy, routes, &workspace);
    }
}

} // namespace infernix::ops
