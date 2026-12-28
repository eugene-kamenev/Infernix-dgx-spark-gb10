#pragma once

// Found before src/ in the scripted server's include path: drafts from the written reply, with one of the block's tokens
// wrong in most rounds, a different one each time.

#include "infernix/ops/sampling.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/program/program.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::models::hy4_flash::dfly {

struct ScriptedSource {
    const ScriptedProgram* program = nullptr;
    std::int32_t position          = 0;
};
using DraftSource = ScriptedSource;

[[nodiscard]] static inline DraftSource draft_source(const ScriptedProgram& program, const execution::ForwardResult& pass, std::int32_t kept) {
    if (kept < 1 || pass.hidden.ne[1] > execution::kMaxVerifyRows) { throw std::logic_error("scripted drafter: no decode pass"); }
    return {&program, program.length()};
}

struct ScriptedBlock {
    std::vector<std::int32_t> tokens;
    std::vector<float> confidence;
};

class ScriptedDrafter {
public:
    ScriptedDrafter(const execution::Parameters&, const Companion&) {}
    [[nodiscard]] static std::uint64_t device_bytes(const Config&) { return 0; }
    ScriptedBlock draft(std::int32_t last, const DraftSource& source, std::int32_t count, const ops::SamplingConfig*, bool, cudaStream_t) {
        if (source.program->length() != source.position) { throw std::logic_error("scripted drafter: the lists are of an earlier pass"); }
        ScriptedBlock out;
        out.tokens = source.program->upcoming(last, count);
        out.confidence.assign(static_cast<std::size_t>(count), 0.9F);
        const std::uint32_t wrong = rounds_++ * 5 % 11; // 7..10: none
        if (wrong < static_cast<std::uint32_t>(count)) { out.tokens[wrong] = out.tokens[wrong] == 100 ? 101 : 100; }
        return out;
    }

private:
    std::uint32_t rounds_ = 0;
};
using Drafter = ScriptedDrafter;

} // namespace infernix::models::hy4_flash::dfly
