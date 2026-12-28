#pragma once

// Causal scoring's half behind the last layer: the head and the log-probabilities of one window of known tokens, fed
// pass by pass with the rows Program reads. No hidden row outlives its pass.
//
// The logits are those a reply is drawn from, bit for bit: a call of up to kColumns columns runs the kernel of a
// generated row whatever its width. The wide kernels, which sum in another order, are never used.

#include "core/arena.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::hy4_flash {

class Scorer {
public:
    /// Columns of one head call; 8, the widest pass of a reply, for a head without a column-invariant route.
    static constexpr std::int32_t kColumns = 16;

    explicit Scorer(const Weight& output_head);

    /// Every byte this object allocates.
    [[nodiscard]] static std::uint64_t device_bytes(std::int32_t vocabulary);

    /// Starts a window: log p(tokens[i] | the tokens before it) for i >= first_target, and what `options` adds.
    /// Throws std::invalid_argument for what the window or the model does not have.
    void begin(std::span<const TokenId> tokens, std::uint32_t first_target, const ScoreOptions& options);
    /// The final hidden rows [H, T] of the window's tokens from `start`, each row once and in order. They are used up
    /// when it returns.
    void add(const Tensor& hidden, std::int32_t start, cudaStream_t stream);
    /// The scores, once the rows of all tokens but the last were added.
    [[nodiscard]] ScoreResult finish();

private:
    struct Words; // what one call shares with the device
    void score(const Tensor& hidden, std::int32_t target, cudaStream_t stream);

    const Weight& head_;
    std::int32_t vocabulary_;
    ops::LinearPolicy policy_;
    std::int32_t columns_;
    DeviceBuffer logits_;     // FP32 [V, kColumns]
    WorkspaceArena workspace_; // the head's routes need none
    PinnedHostBuffer words_;
    std::vector<TokenId> tokens_;
    std::uint32_t first_target_ = 0;
    std::int32_t read_          = 0; // rows added
    ScoreOptions options_;
    ScoreResult result_;
};

} // namespace infernix::models::hy4_flash
