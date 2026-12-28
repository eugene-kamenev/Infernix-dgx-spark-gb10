#pragma once

// The Hy4.1 Flash text program: one running sequence. It draws no tokens itself. For a drafter, decode() takes 1..8 rows whose end is provisional, returns every row's logits, final
// hidden state and attended groups, and commit(n) keeps the first n.
//
// The prompts of the last few conversations stay in states of their own, with checkpoints to return to. begin_prompt()
// takes over what one of them shares with a new prompt, bit for bit as if it had been read again.

#include "core/device.h"
#include "infernix/types.h"
#include "models/hy4_flash/execution/engram.h"
#include "models/hy4_flash/execution/forward.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/execution/state.h"
#include "models/hy4_flash/load.h"
#include "models/hy4_flash/program/conversations.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::hy4_flash {

struct ProgramOptions {
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 4096; ///< tokens of one prompt pass
    std::filesystem::path engram_volume;
    std::uint32_t conversations = 1; ///< states of max_context tokens each; one runs at a time
    std::uint32_t checkpoints   = 0; ///< of each conversation; 0: nothing is taken over from earlier prompts
};

/// `options`, or std::invalid_argument naming what a Program cannot run with.
[[nodiscard]] ProgramOptions checked(ProgramOptions options, const Config& config);

/// Every byte the model takes, known before anything is loaded.
struct MemoryPlan {
    std::uint64_t weights   = 0;
    std::uint64_t experts   = 0; ///< of weights
    std::uint64_t state     = 0; ///< every conversation's, with its checkpoints
    std::uint64_t execution = 0;
    std::uint64_t host      = 0; ///< the Engram's row cache and read buffers
    std::uint64_t driver    = 0; ///< an allowance, not a count: what CUDA and the kernel take beside our allocations
    std::uint64_t kernels   = 0; ///< the GPU code, which the first pass loads
    std::uint64_t drafter_weights   = 0; ///< as its own file says; the caller adds both
    std::uint64_t drafter_workspace = 0; ///< its outputs and scratch

    /// What the reports call weights and workspace: the model's and the drafter's.
    [[nodiscard]] std::uint64_t all_weights() const noexcept { return weights + drafter_weights; }
    [[nodiscard]] std::uint64_t all_workspace() const noexcept { return execution + drafter_workspace; }
    /// What a request finds reserved: all on the device but the weights.
    [[nodiscard]] std::uint64_t reservation() const noexcept { return state + all_workspace(); }
    [[nodiscard]] std::uint64_t total() const noexcept { return all_weights() + reservation() + host + driver + kernels; }
    [[nodiscard]] std::string describe() const;
    /// Throws std::runtime_error, naming each part, when total() does not leave `reserve` of `available` bytes.
    void require_fits(std::uint64_t available, std::uint64_t reserve) const;
};

// The three reports of one plan: --plan, the running server's memory, and the Engine's summary.
[[nodiscard]] EnginePlanVram planned_vram(const MemoryPlan& plan);
[[nodiscard]] MemoryUsage::Device device_usage(const MemoryPlan& plan);
void report(const MemoryPlan& plan, MemorySummary& to);

[[nodiscard]] MemoryPlan plan_memory(const LoadPlan& load, const ProgramOptions& options);

class Program {
public:
    Program(const execution::Parameters& parameters, ProgramOptions options, const DeviceContext& device);
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] std::int32_t length() const noexcept { return state().length(); }
    /// The running sequence's, for a drafter that reads committed rows; only passes write them. begin_prompt() may
    /// change which one it is.
    [[nodiscard]] const execution::State& state() const noexcept { return *states_[active_]; }
    [[nodiscard]] const ProgramOptions& options() const noexcept { return options_; }

    /// How many tokens of `prompt` begin_prompt() would take over.
    [[nodiscard]] std::int32_t reusable(std::span<const std::int32_t> prompt) const { return conversations_.choose(prompt).length; }
    /// Starts a new sequence: returns how many of its tokens are there already. The rest is read by read_pass().
    /// `boundary`: where the system block ends, a place worth a checkpoint; 0: unknown. `reuse` false: read it all.
    std::int32_t begin_prompt(std::span<const std::int32_t> prompt, std::int32_t boundary = 0, bool reuse = true);
    [[nodiscard]] std::int32_t unread() const noexcept { return prompt_end_ - length(); }
    /// Runs and commits the prompt's next pass, while the Engram rows of the one after it are read.
    execution::ForwardResult read_pass();
    /// The sequence is over, or given up part way through its prompt: what was read of the prompt is kept.
    void end_sequence() noexcept;
    /// After a pass that threw: waits for the device and drops the sequence. What its earlier prompt passes read is
    /// kept as far as a checkpoint leads back to it; other conversations are untouched. False when the device failed.
    [[nodiscard]] bool recover() noexcept;
    /// Drops the running sequence and everything kept of its conversation.
    void forget();
    /// Drops every conversation: for an error after which nothing held is trusted. A caller must do this when
    /// begin_prompt() or read_pass() throws anything but a RecoverableExecutionError: what is kept and what is noted
    /// of it may then disagree.
    void forget_all();

    /// Runs 1..8 tokens past the committed end and leaves them provisional.
    execution::ForwardResult decode(std::span<const std::int32_t> tokens);
    /// Keeps the first `rows` of the last decode; the rest never happened.
    void commit(std::int32_t rows);

    /// FP32 logits [V, columns] of rows of the last pass.
    Tensor logits(const Tensor& hidden, std::int32_t first, std::int32_t columns);

    [[nodiscard]] const Conversations& conversations() const noexcept { return conversations_; }
    [[nodiscard]] std::size_t peak_workspace() const noexcept { return forward_.peak_workspace(); }

private:
    [[nodiscard]] execution::State& active() noexcept { return *states_[active_]; }
    [[nodiscard]] execution::RingCheckpoint& checkpoint(std::uint32_t slot, std::uint32_t index) {
        return checkpoints_[static_cast<std::size_t>(slot) * options_.checkpoints + index];
    }
    void save_checkpoint(bool boundary);
    execution::ForwardResult next_prompt_pass();
    [[nodiscard]] execution::EngramStage::Ticket request_rows(std::int32_t at, std::int32_t tokens);
    /// Runs one pass on `rows`, which stay held also when it throws: what it queued still reads them.
    execution::ForwardResult run(std::span<const std::int32_t> tokens, execution::EngramStage::Ticket rows);
    /// Waits for a pass that threw and releases its rows. Before any new request for rows, which could reuse them.
    void drop_failed_pass();
    [[nodiscard]] std::span<const std::int32_t> history(std::size_t length) const;

    const execution::Parameters& parameters_;
    ProgramOptions options_;
    cudaStream_t stream_;
    std::vector<std::unique_ptr<execution::State>> states_; // one a conversation
    DeviceBuffer rings_;                                    // the checkpoints' bytes
    std::vector<execution::RingCheckpoint> checkpoints_;    // options_.checkpoints of each conversation
    Conversations conversations_;
    std::uint32_t active_ = 0;
    execution::Forward forward_;
    execution::EngramStage engram_;
    // After engram_, so released first. The device may still read either: the last finished pass's rows until the
    // next run() has waited for it, and the rows of a pass that threw until drop_failed_pass() has.
    execution::EngramStage::Ticket rows_, running_;
    execution::EngramStage::Ticket ahead_; // the next prompt pass's
    std::vector<std::int32_t> tokens_;    // committed ids, then the provisional ones or the unread prompt
    std::int32_t prompt_end_ = 0, boundary_ = 0;
};

} // namespace infernix::models::hy4_flash
