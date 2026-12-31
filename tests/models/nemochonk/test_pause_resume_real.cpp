// NemoChonk Program on the real artifact: a request paused while it prefills, replays or decodes, more
// than once, must keep its admission summary, its frontier and its greedy output.
// The test drives the context transitions directly and repeats the Engine's prefill accounting.
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//
// Skips (77) without the artifact.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/program/program.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

constexpr std::uint32_t kOutput  = 40;
constexpr std::uint32_t kContext = 512;

struct Scenario {
    const char* name;
    bool snapshots;      // false: every resume rebuilds its history from the root
    int prefill_pauses;  // after each of the first N prefill units
    bool replay_pauses;  // once inside every replay
    int decode_pauses;   // every 7 output tokens, N times
};

struct Outcome {
    bool accounting = true;
    std::vector<TokenId> tokens;
};

Outcome run(const execution::Parameters& parameters, DeviceContext& device, const PreparedPrompt& prompt,
            const Scenario& s) {
    ProgramOptions options;
    options.max_context                      = kContext;
    options.max_concurrency                  = 1;
    options.prefill_chunk                    = 8;
    options.context_cache_enabled            = s.snapshots;
    options.fast_paths.preemption            = true;
    options.fast_paths.free_cache_resume     = true;
    Program program(parameters, device, options);

    runtime::ResolvedExecutionOptions request;
    request.sampling.temperature    = 0.0F;
    request.sampling.top_p          = 1.0F;
    request.requested_output_tokens = kOutput;
    request.allow_prefix_reuse      = s.snapshots;
    const auto n = static_cast<std::uint32_t>(prompt.token_ids().size());
    RequestBasePlan base =
        program.plan_request(PreparedPrompt(std::make_unique<PreparedPromptData>(prompt.data())), request);

    Outcome out;
    std::uint32_t computed = 0;
    int prefill_pauses = 0, decode_pauses = 0;
    bool replaying = false;
    std::optional<SequenceHandle> sequence;

    auto bind = [&](ResumeState* resume) {
        const auto sources = program.hybrid_sources(base, resume);
        if (sources.empty() || !program.start_binding(base, runtime::LaneId{0}, sources.front(), resume).reserved) {
            throw std::runtime_error("binding refused");
        }
        auto bound = program.poll_context({});
        if (!bound.published || !bound.sequence) { throw std::runtime_error("binding not published"); }
        sequence  = bound.sequence;
        replaying = bound.replaying;
    };
    auto pause = [&](const char* where) {
        if (!program.start_pause(*sequence)) { throw std::runtime_error("pause refused"); }
        auto paused = program.poll_context({});
        if (!paused.complete || !paused.paused) { throw std::runtime_error("pause published no state"); }
        const std::uint32_t expected =
            out.tokens.empty() ? computed : n + static_cast<std::uint32_t>(out.tokens.size()) - 1U;
        const std::uint32_t frontier = paused.paused->frontier();
        if (frontier != expected) {
            std::printf("  %s: pause in %s saved %u tokens, expected %u\n", s.name, where, frontier, expected);
            out.accounting = false;
        }
        bind(&*paused.paused);
    };
    auto reserve = [&](ExecutionUnitKind kind) {
        const ExecutionUnit unit{*sequence, kind, kind == ExecutionUnitKind::Decode ? 1U : 0U};
        if (!program.reserve_units({&unit, 1}).reserved) { throw std::runtime_error("unit not reserved"); }
    };
    auto settle_replay = [&] {
        bool paused_inside = false;
        while (replaying) {
            reserve(ExecutionUnitKind::Replay);
            const auto step = program.advance_replay(*sequence);
            if (step.complete) { replaying = false; break; }
            if (step.processed_tokens == 0) { throw std::runtime_error("replay did not advance"); }
            if (s.replay_pauses && !paused_inside) { paused_inside = true; pause("replay"); }
        }
    };

    bind(nullptr);
    std::optional<PendingBatch> pending;
    while (!pending) {
        settle_replay();
        reserve(ExecutionUnitKind::Prefill);
        auto step = program.advance_prefill(*sequence);
        // The check of EngineCore::resolve_prefill_progress.
        if (computed > n || step.processed_prompt_tokens > n - computed) {
            throw std::runtime_error("prefill unit exceeded the admitted prompt suffix");
        }
        if (step.summary != runtime::BeginSummary{.prompt_tokens = n}) {
            throw std::runtime_error("runtime Begin summary differs from committed admission");
        }
        computed += step.processed_prompt_tokens;
        if (step.complete) {
            if (computed != n) { throw std::runtime_error("completed prefill did not reach the admitted prompt frontier"); }
            pending.emplace(std::move(*step.pending));
        } else if (prefill_pauses < s.prefill_pauses) {
            ++prefill_pauses;
            pause("prefill");
        }
    }
    for (;;) {
        const auto count = static_cast<std::uint32_t>(pending->row_counts()[0]);
        const auto toks  = pending->tokens().subspan(0, count);
        runtime::CommitDecision decision;
        decision.accepted_tokens = std::min<std::uint32_t>(count, kOutput - static_cast<std::uint32_t>(out.tokens.size()));
        out.tokens.insert(out.tokens.end(), toks.begin(), toks.begin() + decision.accepted_tokens);
        decision.terminal = out.tokens.size() >= kOutput;
        if (program.commit(std::move(*pending), {&decision, 1}).row_count != 1) { throw std::runtime_error("commit failed"); }
        pending.reset();
        if (decision.terminal) { break; }
        if (decode_pauses < s.decode_pauses && out.tokens.size() >= 7U * static_cast<unsigned>(decode_pauses + 1)) {
            ++decode_pauses;
            pause("decode");
            settle_replay();
        }
        reserve(ExecutionUnitKind::Decode);
        const runtime::RoundBudget budget{kOutput - static_cast<std::uint32_t>(out.tokens.size())};
        pending.emplace(program.decode({&*sequence, 1}, {&budget, 1}));
    }
    if (program.finish(*sequence).status != runtime::ConsumeStatus::Consumed) { throw std::runtime_error("finish failed"); }
    return out;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { return 77; }
    try {
        const models::LoadOptions load_options;
        artifact::Reader reader{std::filesystem::path(artifact)};
        const LoadPlan plan = plan_load(reader, load_options);
        Frontend frontend(plan.resources(), FrontendOptions{.max_context = kContext});
        DeviceContext device(0);
        const auto model = load_model(artifact, load_options, device);
        const execution::Parameters parameters(*model);

        MessagePart part;
        part.kind = MessagePartKind::Text;
        part.text = "Repeat this list of numbers exactly, from the first to the last, and write nothing else: "
                    "11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40";
        ChatMessage message;
        message.role = ChatRole::User;
        message.parts.push_back(std::move(part));
        PromptInput input;
        input.messages.push_back(std::move(message));
        const PreparedPrompt prompt = frontend.prepare(std::move(input));

        const Scenario scenarios[] = {
            {"reference", true, 0, false, 0},
            {"prefill x2, snapshot", true, 2, false, 0},
            {"prefill x2, replay", false, 2, false, 0},
            {"prefill x2, paused in replay", false, 2, true, 0},
            {"decode x3, snapshot", true, 0, false, 3},
            {"decode x3, replay", false, 0, false, 3},
            {"decode x3, paused in replay", false, 0, true, 3},
            {"prefill x2 + decode x3, snapshot", true, 2, false, 3},
            {"prefill x2 + decode x3, paused in replay", false, 2, true, 3},
        };
        std::vector<TokenId> reference;
        int failures = 0;
        for (const Scenario& s : scenarios) {
            try {
                const Outcome o = run(parameters, device, prompt, s);
                if (reference.empty()) { reference = o.tokens; }
                const auto diff = std::mismatch(o.tokens.begin(), o.tokens.end(), reference.begin(), reference.end());
                const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                const bool ok   = o.accounting && same == reference.size();
                std::printf("%s | %s | output equal to the reference for %zu/%zu tokens\n", ok ? "PASS" : "FAIL", s.name,
                            same, reference.size());
                failures += !ok;
            } catch (const std::exception& e) {
                std::printf("FAIL | %s | %s\n", s.name, e.what());
                ++failures;
            }
        }
        std::printf("prompt %zu tokens, %d scenario(s) failed\n", prompt.token_ids().size(), failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
