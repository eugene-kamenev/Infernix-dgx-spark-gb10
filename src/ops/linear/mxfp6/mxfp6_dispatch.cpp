#include "ops/linear/mxfp6/mxfp6_dispatch.h"

#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/mxfp6/mxfp6_format.h"

#include <stdexcept>

namespace infernix::ops::detail {

void launch_mxfp6_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                      bool fast_decode = false);
void launch_mxfp6_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Block32Workspace scratch,
                     cudaStream_t stream);
void launch_mxfp6_swiglu_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                             bool fast_decode = false);
void launch_mxfp6_swiglu_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Block32Workspace scratch,
                            cudaStream_t stream);
void launch_mxfp6_gdn_a16(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z, cudaStream_t stream,
                          bool fast_decode = false);
void launch_mxfp6_gdn_a8(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z, Fp8A8Block32Workspace scratch,
                         cudaStream_t stream);
void launch_mxfp6_gdn_conv_snapshot(const Tensor& x, const Weight& w, const Tensor& conv_weight, Tensor& conv_states,
                                    const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                                    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream,
                                    bool fast_decode = false);

namespace {

bool uses_mxfp6_a8(const Weight& weight, LinearPolicy policy, LinearRoutes routes, std::int32_t tokens) {
    return (a8_only(policy) || has_route(routes, LinearRoutes::Mxfp6A8)) && !column_invariant(policy) &&
           tokens > kMxfp6A8MinTokens && (weight.k % kFp8A8PairBlock32K) == 0;
}

bool uses_mxfp6_fast_decode(LinearPolicy policy, LinearRoutes routes) {
    return has_route(routes, LinearRoutes::Q8SlicedK) && !column_invariant(policy);
}

} // namespace

std::size_t mxfp6_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("mxfp6 linear workspace: unsupported policy");
    }
    if (output_rows <= 0 || input_rows <= 0 || output_rows % 16 || input_rows % 32) {
        throw std::invalid_argument("mxfp6 linear workspace: requires N % 16 == 0 and K % 32 == 0");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("mxfp6 linear workspace: invalid token interval");
    }
    // linear_workspace_capacity_bytes() does not receive LinearRoutes, so like mxfp8_dispatch.cpp it
    // covers the prefill route flag LinearRoutes::Mxfp6A8 wherever the interval and K alignment reach it
    // (while A16ColumnInvariant, narrow intervals <= 32, and K % 128 != 0 reserve 0 bytes). Note that
    // Qwen4Exp Program::workspace_bytes() reserves Mxfp6A8 scratch only when FastPath::Mxfp6A8 is active.
    if (column_invariant(policy) || max_tokens <= kMxfp6A8MinTokens ||
        (input_rows % kFp8A8PairBlock32K) != 0) {
        return 0;
    }
    return fp8_a8_block32_workspace_capacity_bytes(max_tokens, input_rows);
}

void mxfp6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy, LinearRoutes routes,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) { throw std::invalid_argument("mxfp6 linear: unsupported policy"); }
    (void)validate_mxfp6_weight(weight, "mxfp6 linear");
    if (x.ne[1] <= 0) { throw std::invalid_argument("mxfp6 linear: T must be positive"); }

    if (uses_mxfp6_a8(weight, policy, routes, x.ne[1])) {
        if (workspace == nullptr) {
            throw std::invalid_argument("mxfp6 A8 linear requires caller workspace");
        }
        auto scope         = workspace->scope();
        const auto scratch = allocate_fp8_a8_block32_workspace(*workspace, x.ne[1], weight.k);
        launch_mxfp6_a8(x, weight, out, scratch, stream);
        return;
    }
    launch_mxfp6_a16(x, weight, out, stream, uses_mxfp6_fast_decode(policy, routes));
}

void mxfp6_linear_swiglu_dispatch(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                                  LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) { throw std::invalid_argument("mxfp6 linear_swiglu: unsupported policy"); }
    (void)validate_mxfp6_weight(gate_up_weight, "mxfp6 linear_swiglu");
    if (x.ne[1] <= 0 || gate_up_weight.n != 2 * out.ne[0] || (out.ne[0] % 16) != 0) {
        throw std::invalid_argument("mxfp6 linear_swiglu: requires N == 2 * I with I % 16 == 0 and T > 0");
    }

    if (uses_mxfp6_a8(gate_up_weight, policy, routes, x.ne[1])) {
        if (workspace == nullptr) {
            throw std::invalid_argument("mxfp6 A8 linear_swiglu requires caller workspace");
        }
        auto scope         = workspace->scope();
        const auto scratch = allocate_fp8_a8_block32_workspace(*workspace, x.ne[1], gate_up_weight.k);
        launch_mxfp6_swiglu_a8(x, gate_up_weight, out, scratch, stream);
        return;
    }
    launch_mxfp6_swiglu_a16(x, gate_up_weight, out, stream, uses_mxfp6_fast_decode(policy, routes));
}

void mxfp6_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, LinearPolicy policy,
                              LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) { throw std::invalid_argument("mxfp6 gdn_input_proj: unsupported policy"); }
    (void)validate_mxfp6_weight(weight, "mxfp6 gdn_input_proj");
    if (x.ne[1] <= 0) { throw std::invalid_argument("mxfp6 gdn_input_proj: T must be positive"); }

    if (uses_mxfp6_a8(weight, policy, routes, x.ne[1])) {
        if (workspace == nullptr) {
            throw std::invalid_argument("mxfp6 A8 gdn_input_proj requires caller workspace");
        }
        auto scope         = workspace->scope();
        const auto scratch = allocate_fp8_a8_block32_workspace(*workspace, x.ne[1], weight.k);
        launch_mxfp6_gdn_a8(x, weight, qkv, z, scratch, stream);
        return;
    }
    launch_mxfp6_gdn_a16(x, weight, qkv, z, stream, uses_mxfp6_fast_decode(policy, routes));
}

void mxfp6_gdn_conv_snapshot_dispatch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                      Tensor& conv_states, const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, Tensor& query, Tensor& key, Tensor& value,
                                      Tensor& z, cudaStream_t stream, LinearRoutes routes) {
    (void)validate_mxfp6_weight(weight, "mxfp6 gdn_input_proj_conv_snapshot");
    if (x.ne[1] < 1 || x.ne[1] > 8) {
        throw std::invalid_argument("mxfp6 fused GDN convolution covers 1..8 sequences");
    }
    launch_mxfp6_gdn_conv_snapshot(x, weight, conv_weight, conv_states, initial_state_slots, snapshot_base_slots,
                                   query, key, value, z, stream, has_route(routes, LinearRoutes::Q8SlicedK));
}

} // namespace infernix::ops::detail
