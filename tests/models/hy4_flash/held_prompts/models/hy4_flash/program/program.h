#pragma once

// Found before src/ in the include path of test_prefix_opt_out.cpp. Everything of the real header except the class
// Program: here it reads prompts into the real bookkeeping and computes nothing.

#define Program ModelProgram
#include "../../../../../../../src/models/hy4_flash/program/program.h"
#undef Program

namespace infernix::models::hy4_flash {

class HeldPrompts {
public:
    HeldPrompts(const execution::Parameters&, ProgramOptions options, const DeviceContext&)
        : options_(std::move(options)), conversations_(options_.conversations, options_.checkpoints) {}

    [[nodiscard]] std::int32_t length() const noexcept { return at_; }
    [[nodiscard]] const ProgramOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::int32_t unread() const noexcept { return static_cast<std::int32_t>(prompt_.size()) - at_; }
    [[nodiscard]] const Conversations& conversations() const noexcept { return conversations_; }
    [[nodiscard]] std::int32_t reusable(std::span<const std::int32_t> prompt) const { return conversations_.choose(prompt).length; }
    std::int32_t begin_prompt(std::span<const std::int32_t> prompt, std::int32_t = 0, bool reuse = true) {
        const auto choice = conversations_.choose(prompt, reuse);
        conversations_.begin(choice, prompt);
        active_ = choice.slot;
        prompt_.assign(prompt.begin(), prompt.end());
        return at_ = choice.length;
    }
    execution::ForwardResult read_pass() {
        const std::int32_t n = std::min(unread(), static_cast<std::int32_t>(options_.prefill_chunk));
        conversations_.extend(active_, std::span<const std::int32_t>(prompt_).subspan(static_cast<std::size_t>(at_), static_cast<std::size_t>(n)));
        at_ += n;
        (void)conversations_.add(active_, at_, false);
        execution::ForwardResult result;
        result.hidden = Tensor(this, DType::BF16, {kHidden, n}); // never read
        return result;
    }
    void end_sequence() noexcept { prompt_.resize(static_cast<std::size_t>(at_)); }
    void forget() {
        conversations_.forget(active_);
        prompt_.clear();
        at_ = 0;
    }
    void forget_all() {
        for (std::uint32_t i = 0; i < conversations_.size(); ++i) { conversations_.forget(i); }
    }
    [[nodiscard]] bool recover() noexcept { return true; }
    [[nodiscard]] std::size_t peak_workspace() const noexcept { return 0; }

    [[noreturn]] const execution::State& state() const { throw std::logic_error("held prompts: no state"); }
    [[noreturn]] execution::ForwardResult decode(std::span<const std::int32_t>) { throw std::logic_error("held prompts: no decode"); }
    [[noreturn]] void commit(std::int32_t) { throw std::logic_error("held prompts: no decode"); }
    [[noreturn]] Tensor logits(const Tensor&, std::int32_t, std::int32_t) { throw std::logic_error("held prompts: no logits"); }

private:
    ProgramOptions options_;
    Conversations conversations_; // the real bookkeeping over no bytes
    std::vector<std::int32_t> prompt_;
    std::uint32_t active_ = 0;
    std::int32_t at_      = 0;
};
using Program = HeldPrompts;

} // namespace infernix::models::hy4_flash
