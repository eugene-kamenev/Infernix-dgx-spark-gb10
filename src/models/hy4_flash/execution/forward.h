#pragma once

// One pass of Hy4.1 Flash over T consecutive tokens of one sequence, for every T from a one-token step and
// an uncommitted draft block to a prompt chunk. Rows are written past the state's committed end; the caller
// commits what it keeps.
//
//   residual = the embedding in four streams
//   per layer: [Engram]  attention sublayer  feed-forward sublayer
//   hidden   = the collapsed, normed streams;  logits = output_head · hidden
//
// The turn between two sublayers (stream update, next mix, norm) is one operator, ops::ihc_read with the
// earlier sublayer's pending update.

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"
#include "models/hy4_flash/execution/engram.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/execution/state.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace infernix::models::hy4_flash::execution {

/// The sparse layers whose attended groups DFly2.1 reads.
inline constexpr std::array<std::uint32_t, 5> kDraftedRowLayers{25, 29, 33, 37, 41};

struct ForwardResult {
    Tensor hidden; ///< BF16 [H, T], every row's final normed state; valid until the next pass
    /// Passes of at most kMaxVerifyRows rows: the groups each row attended at kDraftedRowLayers.
    std::array<ops::LatentGroups, kDraftedRowLayers.size()> groups;
};

inline constexpr std::int32_t kMaxVerifyRows = 8;

class Forward {
public:
    /// Passes hold 1..max_columns tokens below position max_context + kReservedTokens.
    Forward(const Parameters& parameters, std::int32_t max_columns, std::uint32_t max_context);
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    /// Device bytes this object allocates. Needs the weights' formats only through the configured shapes.
    [[nodiscard]] static std::uint64_t device_bytes(const Config& config, std::int32_t max_columns, std::uint32_t max_context);

    /// Runs `tokens` at state.length(): state.append(tokens.size()) is done here, the commit is the caller's.
    /// `rows` are the pass's Engram rows and must stay held until `stream` has run the pass.
    ForwardResult run(std::span<const std::int32_t> tokens, State& state, const EngramStage& engram,
                      const EngramStage::Ticket& rows, cudaStream_t stream);

    /// FP32 logits [V, columns] of `columns` rows of a hidden tensor from `first`; at most kMaxVerifyRows. Valid until
    /// the next call.
    Tensor logits(const Tensor& hidden, std::int32_t first, std::int32_t columns, cudaStream_t stream);

    [[nodiscard]] std::size_t peak_workspace() const noexcept { return workspace_.peak_used(); }

private:
    struct Pass;
    Tensor attention(Pass& pass, std::uint32_t layer, const Tensor& x);
    void moe(Pass& pass, std::uint32_t layer, const Tensor& x, Tensor& shared, Tensor& routed);
    void project(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream, bool selective = false);

    const Parameters& parameters_;
    std::int32_t max_columns_;
    std::int32_t max_positions_;
    DeviceArena outputs_;
    WorkspaceArena workspace_;
    Tensor hidden_, logits_;
    std::array<ops::LatentGroups, kDraftedRowLayers.size()> groups_;
    PinnedHostBuffer inputs_; // token ids, positions, live flags
};

} // namespace infernix::models::hy4_flash::execution
