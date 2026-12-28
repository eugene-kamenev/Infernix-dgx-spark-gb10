// The memory plan refuses at the byte where the reserve would be touched, and names what it needs. The options are
// refused when a prompt could end in a pass too short for its rows to be kept.
// The reports of one plan give the same numbers.

#include "models/hy4_flash/program/conversations.h"
#include "models/hy4_flash/program/engine_program.h"
#include "models/hy4_flash/program/program.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool accepted(std::uint32_t chunk, std::uint32_t checkpoints) {
    infernix::models::hy4_flash::Config config;
    config.max_position_embeddings = 262144;
    try {
        (void)infernix::models::hy4_flash::checked({.prefill_chunk = chunk, .engram_volume = "volume", .checkpoints = checkpoints}, config);
        return true;
    } catch (const std::invalid_argument&) { return false; }
}

bool context_accepted(std::uint32_t tokens) {
    infernix::models::hy4_flash::Config config;
    config.max_position_embeddings = 131072;
    try {
        (void)infernix::models::hy4_flash::checked({.max_context = tokens, .engram_volume = "volume"}, config);
        return true;
    } catch (const std::invalid_argument&) { return false; }
}

} // namespace

int main() {
    // 64 positions stay reserved; near 2^32 the sum with them must not wrap to a small one.
    if (!context_accepted(1) || !context_accepted(131008) || context_accepted(131009) || context_accepted(0) ||
        context_accepted(0xffffffffU) || context_accepted(0xffffffc0U)) {
        std::cerr << "a context outside 1..131008 was accepted, or one inside refused\n";
        return 1;
    }
    using infernix::models::hy4_flash::next_pass;
    // The case behind the limit: 205 tokens in passes of 100 end in one of 5.
    if (next_pass(200, 205, 100, 0) != 5 || accepted(100, 16) || accepted(127, 1) || accepted(8, 1)) {
        std::cerr << "passes below 128 tokens were accepted with checkpoints\n";
        return 1;
    }
    if (!accepted(128, 16) || !accepted(2048, 16) || !accepted(8, 0) || !accepted(100, 0) || accepted(7, 0)) {
        std::cerr << "a pass size that works was refused, or one below 8 accepted\n";
        return 1;
    }
    const infernix::models::hy4_flash::MemoryPlan plan{
        .weights = 85ULL << 30, .experts = 80ULL << 30, .state = 1ULL << 30, .execution = 2ULL << 30, .host = 1ULL << 30,
        .driver = 2ULL << 30, .kernels = 4ULL << 30};
    const std::uint64_t reserve = 8ULL << 30, need = (95ULL << 30) + reserve;
    if (plan.total() != 95ULL << 30) {
        std::cerr << "total() must not count the experts twice\n";
        return 1;
    }
    plan.require_fits(need, reserve);
    for (const std::uint64_t available : {need - 1, reserve - 1, std::uint64_t{0}}) {
        try {
            plan.require_fits(available, reserve);
            std::cerr << "a start that does not fit was accepted\n";
            return 1;
        } catch (const std::runtime_error& error) {
            const std::string what = error.what();
            for (const char* part : {"85.00 GiB", "GPU kernels 4.00 GiB", "95.00 GiB", "8.00 GiB"}) {
                if (what.find(part) == std::string::npos) {
                    std::cerr << "the refusal does not name " << part << ": " << what << "\n";
                    return 1;
                }
            }
        }
    }
    // With a drafter: three reports of one plan, and each counts the drafter's weights as weights, its scratch as workspace.
    auto drafting              = plan;
    drafting.drafter_weights   = 1ULL << 30;
    drafting.drafter_workspace = 3ULL << 30;
    const auto vram            = planned_vram(drafting);
    const auto usage           = device_usage(drafting);
    infernix::MemorySummary summary;
    report(drafting, summary);
    const std::uint64_t weights = 86ULL << 30, workspace = 5ULL << 30, state = 1ULL << 30;
    if (vram.weights_bytes != weights || usage.weights + usage.experts != weights || summary.weights.capacity_bytes != weights ||
        summary.weights.used_bytes != weights) {
        std::cerr << "the reports disagree about the weights\n";
        return 1;
    }
    if (vram.workspace_bytes != workspace || usage.workspace != workspace || summary.workspace.capacity_bytes != workspace ||
        summary.workspace.used_bytes != workspace) {
        std::cerr << "the reports disagree about the workspace\n";
        return 1;
    }
    if (vram.kv_bytes != state || usage.state != state || summary.sequence.capacity_bytes != state ||
        vram.minimum_reservation_bytes != state + workspace || drafting.reservation() != state + workspace ||
        vram.planned_bytes != weights + state + workspace || drafting.total() != plan.total() + (4ULL << 30)) {
        std::cerr << "the reports disagree about the state or a sum\n";
        return 1;
    }
    // A scoring Engine: its Program counts the Scorer, of which 16 columns of FP32 logits are the most.
    infernix::models::hy4_flash::Config config;
    config.vocab_size    = 120832;
    using Program        = infernix::models::hy4_flash::EngineProgram;
    const auto scorer    = infernix::models::hy4_flash::Scorer::device_bytes(120832);
    const auto scoring   = Program::own_bytes(config, true), replies = Program::own_bytes(config, false);
    if (scoring != replies + scorer || scorer < 120832ULL * 16 * 4) {
        std::cerr << "the plan of a scoring Engine does not count the Scorer\n";
        return 1;
    }
    std::cout << "the memory plan refuses what does not fit, and its reports agree\n";
    return 0;
}
