#pragma once

// Found before src/ in the scripted server's include path. Everything of the real header except the
// class Program: here it computes nothing and returns logits that all but force the next token of a
// written reply. The Engine, the sampler, the grammar masks and engine_program.cpp are the real ones.

#define Program ModelProgram
#include "../../../../../../../../src/models/hy4_flash/program/program.h"
#undef Program

#include "models/hy4_flash/frontend/resources.h"

#include <utility>

namespace infernix::models::hy4_flash {

class ScriptedProgram {
public:
    ScriptedProgram(const execution::Parameters& parameters, ProgramOptions options, const DeviceContext& device);

    [[nodiscard]] std::int32_t length() const noexcept { return static_cast<std::int32_t>(tokens_.size()); }
    [[nodiscard]] const ProgramOptions& options() const noexcept { return options_; }
    /// What the scripted drafter reads: the reply itself.
    [[nodiscard]] const ScriptedProgram& state() const noexcept { return *this; }
    [[nodiscard]] std::vector<TokenId> upcoming(TokenId last, std::int32_t count) const;

    [[nodiscard]] std::int32_t reusable(std::span<const std::int32_t> prompt) const { return conversations_.choose(prompt).length; }
    std::int32_t begin_prompt(std::span<const std::int32_t> prompt, std::int32_t boundary = 0, bool reuse = true);
    [[nodiscard]] std::int32_t unread() const noexcept { return prompt_end_ - length(); }
    execution::ForwardResult read_pass();
    void end_sequence() noexcept { prompt_end_ = length(); }
    [[nodiscard]] bool recover() noexcept { return true; }
    void forget() { conversations_.forget(active_); }
    void forget_all() {
        for (std::uint32_t i = 0; i < conversations_.size(); ++i) { conversations_.forget(i); }
    }
    [[nodiscard]] const Conversations& conversations() const noexcept { return conversations_; }
    execution::ForwardResult decode(std::span<const std::int32_t> tokens);
    void commit(std::int32_t rows);
    Tensor logits(const Tensor& hidden, std::int32_t first, std::int32_t columns);
    [[nodiscard]] std::size_t peak_workspace() const noexcept { return 0; }

private:
    struct Rule {
        std::string match, reasoning, reply;
        std::uint32_t repeat = 1, reasoning_repeat = 1;
    };
    void choose_reply();
    [[nodiscard]] std::size_t after(std::size_t next, TokenId token) const; // the place in the reply once `token` ran
    [[nodiscard]] std::vector<TokenId> tokens_of(std::string text) const;

    ProgramOptions options_;
    Conversations conversations_; // the real bookkeeping over no bytes
    std::uint32_t active_    = 0;
    std::int32_t prompt_end_ = 0, boundary_ = 0;
    std::vector<std::int32_t> prompt_;
    cudaStream_t stream_;
    std::int32_t vocab_;
    FrontendResources resources_;
    std::vector<Rule> rules_;
    std::vector<std::int32_t> tokens_; // committed
    std::vector<std::int32_t> provisional_;
    std::vector<TokenId> reply_;
    std::size_t next_ = 0;
    bool chosen_      = false;
    std::vector<float> values_;
    DeviceBuffer logits_, hidden_;
    void read_engram(std::span<const std::int32_t> tokens);
    void fault(const char* word, std::span<const std::int32_t> tokens) const;
    execution::EngramStage engram_; // the real one: every pass waits for its rows, as Forward does
};
using Program = ScriptedProgram;

} // namespace infernix::models::hy4_flash
