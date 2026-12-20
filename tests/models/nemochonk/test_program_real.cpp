// NemoChonk Program on the real artifact: plan_request, the binding, the prefill, the decode
// rounds with the sampled tokens fed back through the output session (preview/commit) and the
// commit/finish protocol, driven directly as the EngineCore would drive it.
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

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

PromptInput user_input(const std::string& text) {
    PromptInput input;
    ChatMessage m;
    m.role = ChatRole::User;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = text;
    m.parts.push_back(std::move(part));
    input.messages.push_back(std::move(m));
    return input;
}

runtime::ResolvedExecutionOptions resolved_options(std::uint32_t output_tokens) {
    runtime::ResolvedExecutionOptions ro;
    ro.sampling.temperature = 0.0F;
    ro.sampling.top_k = 20;
    ro.sampling.top_p = 1.0F;
    ro.sampling.min_p = 0.0F;
    ro.sampling.seed = 1;
    ro.requested_output_tokens = output_tokens;
    ro.allow_prefix_reuse = false;
    return ro;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_NEMOCHONK_ARTIFACT\n");
        return 77;
    }
    try {
        artifact::Reader reader{std::filesystem::path(artifact)};
        const LoadPlan plan = plan_load(reader, models::LoadOptions{});
        const FrontendResources& resources = plan.resources();
        Frontend frontend(resources, FrontendOptions{.max_context = 64});
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        execution::Parameters parameters(*model);
        ProgramOptions options;
        options.max_context = 64;
        options.max_concurrency = 2;
        options.prefill_chunk = 8;
        options.mtp_draft_tokens = 3;
        Program program(parameters, device, options);
        const ProgramDevicePlan device_plan = program.device_plan();
        std::printf("nemochonk program: device plan state %.1f MiB, workspace %.1f MiB, io %.1f MiB\n",
                    static_cast<double>(device_plan.state) / (1 << 20),
                    static_cast<double>(device_plan.workspace) / (1 << 20),
                    static_cast<double>(device_plan.io) / (1 << 20));
        if (device_plan.state == 0 || device_plan.workspace == 0) {
            std::fprintf(stderr, "FAIL: the device plan is empty\n");
            return 1;
        }
        // The prompt: a Mistral chat turn, tokenized by the frontend.
        const PreparedPrompt prepared = frontend.prepare(user_input("Hello"));
        std::printf("nemochonk program: prompt %zu tokens\n", prepared.token_ids().size());
        RequestBasePlan base =
            program.plan_request(PreparedPrompt(prepared ? std::make_unique<PreparedPromptData>(prepared.data()) : nullptr),
                                 resolved_options(12));
        const auto sources = program.hybrid_sources(base, nullptr);
        if (sources.size() != 1 || sources[0].reused_tokens != 0) {
            std::fprintf(stderr, "FAIL: expected one root source\n");
            return 1;
        }
        const BindingReservation binding = program.start_binding(base, runtime::LaneId{0}, sources[0]);
        if (!binding.reserved) {
            std::fprintf(stderr, "FAIL: the binding was not reserved\n");
            return 1;
        }
        const ContextProgress bound = program.poll_context({});
        if (!bound.complete || !bound.sequence.has_value()) {
            std::fprintf(stderr, "FAIL: the binding did not complete\n");
            return 1;
        }
        const SequenceHandle sequence = *bound.sequence;
        const std::vector<ExecutionUnit> units = {ExecutionUnit{sequence, ExecutionUnitKind::Prefill, 0}};
        // The output session: the turn's decoder.
        StopPolicy stop;
        stop.include_model_defaults = true;
        OutputSession session = frontend.make_output_session(prepared, stop);
        (void)session.validate_generation_capacity(12);
        std::string text;
        int rounds = 0;
        std::size_t prefill_chunks = 0;
        std::size_t prefilled_tokens = 0;
        std::optional<PendingBatch> current;
        for (;;) {
            if (!program.reserve_units(units).reserved) {
                std::fprintf(stderr, "FAIL: the unit reservation failed\n");
                return 1;
            }
            PrefillProgress progress = program.advance_prefill(sequence);
            ++prefill_chunks;
            prefilled_tokens += progress.processed_prompt_tokens;
            if (progress.complete) {
                if (progress.pending.has_value()) {
                    current.emplace(std::move(*progress.pending));
                }
                break;
            }
            if (progress.processed_prompt_tokens == 0 || prefill_chunks > prepared.token_ids().size()) {
                std::fprintf(stderr, "FAIL: chunked prefill made no progress\n");
                return 1;
            }
        }
        if (!current.has_value() || prefilled_tokens != prepared.token_ids().size()) {
            std::fprintf(stderr, "FAIL: the prefill did not complete with a pending batch\n");
            return 1;
        }
        for (;;) {
            PendingBatch batch = std::move(*current);
            current.reset();
            const auto tokens = batch.tokens();  // one row, one token
            if (tokens.empty()) {
                std::fprintf(stderr, "FAIL: an empty pending batch\n");
                return 1;
            }
            const auto decision = session.preview_model(tokens, 12 - rounds, FinishReason::OutputLimit);
            const PublishedOutput out = session.commit_preview();
            for (const auto& delta : out) text += delta.text;
            ++rounds;
            std::vector<runtime::CommitDecision> decisions(1);
            decisions[0].accepted_tokens = decision.accepted_tokens;
            decisions[0].terminal = decision.finished();
            const CommitResult committed = program.commit(std::move(batch), decisions);
            if (committed.row_count != 1) {
                std::fprintf(stderr, "FAIL: the commit row count\n");
                return 1;
            }
            if (decision.finished() || rounds >= 12) break;
            const runtime::RoundBudget budget{16};
            current.emplace(program.decode(std::span<const SequenceHandle>(&sequence, 1),
                                           std::span<const runtime::RoundBudget>(&budget, 1)));
        }
        const FinishResult finished = program.finish(sequence);
        if (finished.status != runtime::ConsumeStatus::Consumed) {
            std::fprintf(stderr, "FAIL: the finish status\n");
            return 1;
        }
        std::printf("nemochonk program: %d rounds, generated text: %s\n", rounds, text.c_str());
        if (text.empty()) {
            std::fprintf(stderr, "FAIL: the session published no text\n");
            return 1;
        }
        std::printf("nemochonk program: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
