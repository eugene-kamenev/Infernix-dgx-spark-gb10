#pragma once

// The DFly2.1 drafter: one causal block of up to seven rows after the target's committed tokens, five latent-
// attention layers over the target's own cache, and a low-rank correction that makes each slot depend on the
// token drafted before it. It keeps no history and writes nothing the target owns, so rejecting drafts needs
// nothing from it.

#include "core/arena.h"
#include "infernix/ops/sampling.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/execution/forward.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/execution/state.h"

#include <array>
#include <cstdint>
#include <vector>

namespace infernix::models::hy4_flash::dfly {

/// What a block reads of the target after `position` committed tokens.
struct DraftSource {
    std::array<ops::LatentCache, kLayers> latents; ///< of target layers 25, 29, 33, 37 and 41
    Tensor table_rows, block_tables;               ///< I32: the sequence's page table, as in ops::LatentBatch
    std::array<ops::LatentGroups, kLayers> groups; ///< of the pass that ran the last committed token
    std::int32_t row = 0;                          ///< that token's row in `groups`
    Tensor hidden;                                 ///< BF16 [H]: its final normed state
    std::int32_t position = 0;                     ///< committed tokens; the first block row stands here
};

/// The source after a decode pass of which `kept` rows were committed. The pass's result stays valid until the
/// target's next pass, so a block is drafted before it.
[[nodiscard]] DraftSource draft_source(const execution::State& state, const execution::ForwardResult& pass, std::int32_t kept);

struct DraftBlock {
    std::vector<std::int32_t> tokens;  ///< the drafted tokens
    std::vector<float> confidence;     ///< of each: its chance to be kept once those before it are
};

/// Drafter and target each make their own draw, with noise keyed by (seed, position, token), and a draft is kept when the
/// target drew the same token. So the text is the undrafted one, whatever sets the length.
class Drafter {
public:
    Drafter(const execution::Parameters& target, const Companion& weights);
    Drafter(const Drafter&)            = delete;
    Drafter& operator=(const Drafter&) = delete;

    [[nodiscard]] static std::uint64_t device_bytes(const Config& target);

    /// Drafts `count` (1..7) tokens after `last`, the newest token, which the target has not run, and waits for them. Each
    /// slot draws from the drafter's own law as ops::sample does with `config`, a device SamplingConfig that must be the
    /// target's: greedy, gumbel_max, or full_vocabulary, which `full_vocabulary` repeats for the host. It may not hold
    /// token_counts: a slot does not see the drafts before it as counted.
    DraftBlock draft(std::int32_t last, const DraftSource& source, std::int32_t count, const ops::SamplingConfig* config,
                     bool full_vocabulary, cudaStream_t stream);

private:
    Tensor trunk(std::int32_t count, const DraftSource& source, cudaStream_t stream);
    void project(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

    const execution::Parameters& target_;
    const Companion& weights_;
    DeviceArena outputs_;
    WorkspaceArena workspace_;
    Tensor drafts_, confidence_;
    PinnedHostBuffer inputs_, results_;
};

} // namespace infernix::models::hy4_flash::dfly
