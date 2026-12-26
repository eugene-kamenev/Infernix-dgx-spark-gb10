// NemoChonk Program on the real artifact:
//   1. Single-lane chunked prefill + greedy MTP decode through OutputSession (solo reference).
//   2. Mixed greedy + sampled MTP decode batch on the `!use_compact` path
//      (`ops::speculative_accept_sparse_drafts` + `d_target_dummy`), verifying zero `<unk>`
//      (token 0) corruption and exact parity with the solo greedy reference.
//   3. Mixed greedy + sampled MTP decode batch with `screened_lm_head = true` (both
//      `use_compact = true` and `ReasoningBan`-triggered `use_compact = false`).
//   4. Single-lane greedy `run_ngram_round` with an active `ReasoningBan` (`!use_compact`),
//      verifying zero `<unk>` and exact parity with plain non-speculative greedy under the ban.
//   5. Optional mixed greedy + sampled DFlash2 batch when `INFERNIX_NEMOCHONK_DFLASH2` is set.
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_NEMOCHONK_DFLASH2=draft.infernix  optional DFlash2 companion drafter
//
// Skips (77) without the artifact.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/program/program.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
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

PreparedPrompt clone_prompt(const PreparedPrompt& src) {
    return PreparedPrompt(src ? std::make_unique<PreparedPromptData>(src.data()) : nullptr);
}

runtime::ResolvedExecutionOptions resolved_options(std::uint32_t output_tokens,
                                                   float temperature = 0.0F,
                                                   std::uint64_t seed = 1) {
    runtime::ResolvedExecutionOptions ro;
    ro.sampling.temperature = temperature;
    ro.sampling.top_k = temperature > 0.0F ? 0 : 20;
    ro.sampling.top_p = 1.0F;
    ro.sampling.min_p = temperature > 0.0F ? 0.005F : 0.0F;
    ro.sampling.seed = seed;
    ro.requested_output_tokens = output_tokens;
    ro.allow_prefix_reuse = false;
    return ro;
}

// Lightweight TokenMaskProvider that attaches a ReasoningBan to a chosen batch row (no grammar).
class RowReasoningBanProvider final : public runtime::TokenMaskProvider {
public:
    RowReasoningBanProvider(std::size_t banned_row, TokenId close_tok)
        : banned_row_(banned_row), close_tok_(close_tok) {}

    [[nodiscard]] bool constrained(std::size_t) const noexcept override { return false; }
    [[nodiscard]] runtime::ReasoningBan reasoning_ban(std::size_t row) const noexcept override {
        if (row == banned_row_) {
            runtime::ReasoningBan ban;
            ban.close = close_tok_;
            return ban;
        }
        return {};
    }
    [[nodiscard]] std::uint64_t fill(std::size_t, std::span<const TokenId>,
                                     std::span<std::uint32_t>) override {
        return 0;
    }
    void uploaded(std::size_t, std::size_t) noexcept override {}

private:
    std::size_t banned_row_ = 0;
    TokenId close_tok_ = -1;
};

SequenceHandle bind_and_prefill_one(Program& program, const PreparedPrompt& prepared,
                                    const runtime::ResolvedExecutionOptions& ro,
                                    std::uint32_t lane_idx,
                                    std::vector<TokenId>& generated_out,
                                    runtime::TokenMaskProvider* masks = nullptr) {
    RequestBasePlan base = program.plan_request(clone_prompt(prepared), ro);
    const auto sources = program.hybrid_sources(base, nullptr);
    if (sources.size() != 1 || sources[0].reused_tokens != 0) {
        throw std::runtime_error("expected one root source");
    }
    const BindingReservation binding = program.start_binding(base, runtime::LaneId{lane_idx}, sources[0]);
    if (!binding.reserved) { throw std::runtime_error("binding was not reserved"); }
    const ContextProgress bound = program.poll_context({});
    if (!bound.complete || !bound.sequence.has_value()) {
        throw std::runtime_error("binding did not complete");
    }
    const SequenceHandle seq = *bound.sequence;
    const std::vector<ExecutionUnit> units = {ExecutionUnit{seq, ExecutionUnitKind::Prefill, 0}};
    std::size_t prefill_chunks = 0;
    std::size_t prefilled_tokens = 0;
    std::optional<PendingBatch> current;
    for (;;) {
        if (!program.reserve_units(units).reserved) {
            throw std::runtime_error("unit reservation failed");
        }
        PrefillProgress progress = program.advance_prefill(seq, nullptr, masks);
        ++prefill_chunks;
        prefilled_tokens += progress.processed_prompt_tokens;
        if (progress.complete) {
            if (progress.pending.has_value()) { current.emplace(std::move(*progress.pending)); }
            break;
        }
        if (progress.processed_prompt_tokens == 0 || prefill_chunks > prepared.token_ids().size()) {
            throw std::runtime_error("chunked prefill made no progress");
        }
    }
    if (!current.has_value() || prefilled_tokens != prepared.token_ids().size()) {
        throw std::runtime_error("prefill did not complete with a pending batch");
    }
    PendingBatch batch = std::move(*current);
    const auto toks = batch.tokens();
    if (toks.empty()) { throw std::runtime_error("empty pending batch after prefill"); }
    generated_out.push_back(toks[0]);
    std::vector<runtime::CommitDecision> decisions(1);
    decisions[0].accepted_tokens = 1;
    decisions[0].terminal = (generated_out.size() >= ro.requested_output_tokens);
    const CommitResult committed = program.commit(std::move(batch), decisions);
    if (committed.row_count != 1) { throw std::runtime_error("prefill commit row count mismatch"); }
    return seq;
}

void verify_tokens_match(const char* label, const std::vector<TokenId>& expected,
                         const std::vector<TokenId>& actual) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == 0) {
            throw std::runtime_error(std::string(label) + ": emitted <unk> (token 0) at index " +
                                     std::to_string(i));
        }
    }
    if (actual.size() < expected.size()) {
        throw std::runtime_error(std::string(label) + ": generated too few tokens (" +
                                 std::to_string(actual.size()) + " < " +
                                 std::to_string(expected.size()) + ")");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            throw std::runtime_error(std::string(label) + ": token mismatch at index " +
                                     std::to_string(i) + " (expected " +
                                     std::to_string(expected[i]) + ", got " +
                                     std::to_string(actual[i]) + ")");
        }
    }
}

void run_mixed_batch_check(const char* label, const execution::Parameters& parameters,
                           DeviceContext& device, const PreparedPrompt& prepared,
                           const std::vector<TokenId>& solo_greedy, ProgramOptions options,
                           runtime::TokenMaskProvider* decode_masks = nullptr) {
    options.max_context = 128;
    options.max_concurrency = 2;
    options.prefill_chunk = 32;
    options.reproducible = true;
    options.context_cache_enabled = false;
    Program program(parameters, device, options);

    const std::uint32_t target_tokens = static_cast<std::uint32_t>(solo_greedy.size());
    std::vector<TokenId> greedy_toks;
    std::vector<TokenId> sampled_toks;
    const SequenceHandle seq_greedy =
        bind_and_prefill_one(program, prepared, resolved_options(target_tokens, 0.0F, 1), 0, greedy_toks);
    const SequenceHandle seq_sampled =
        bind_and_prefill_one(program, prepared, resolved_options(64, 1.0F, 42), 1, sampled_toks);

    std::uint64_t spec_rounds = 0;
    std::uint64_t spec_drafted = 0;
    std::uint64_t spec_accepted = 0;
    while (greedy_toks.size() < target_tokens) {
        const std::array<SequenceHandle, 2> seqs{seq_greedy, seq_sampled};
        const std::uint32_t g_rem_b = target_tokens - static_cast<std::uint32_t>(greedy_toks.size());
        const std::uint32_t s_rem_b = 64U - static_cast<std::uint32_t>(sampled_toks.size());
        const std::array<runtime::RoundBudget, 2> budgets{
            runtime::RoundBudget{std::min<std::uint32_t>(16U, g_rem_b)},
            runtime::RoundBudget{std::min<std::uint32_t>(16U, s_rem_b)}};
        PendingBatch batch = program.decode(seqs, budgets, nullptr, decode_masks);
        if (batch.row_count() != 2) {
            throw std::runtime_error(std::string(label) + ": expected 2 rows in mixed decode batch");
        }
        const auto all_toks = batch.tokens();
        const auto counts = batch.row_counts();
        const std::uint32_t stride = batch.row_stride();

        std::array<runtime::CommitDecision, 2> decisions{};
        const std::uint32_t g_cnt = static_cast<std::uint32_t>(counts[0]);
        const std::uint32_t g_rem = target_tokens - static_cast<std::uint32_t>(greedy_toks.size());
        const std::uint32_t g_take = std::min(g_cnt, g_rem);
        for (std::uint32_t j = 0; j < g_take; ++j) {
            greedy_toks.push_back(all_toks[j]);
        }
        decisions[0].accepted_tokens = g_take;
        decisions[0].terminal = (greedy_toks.size() >= target_tokens);

        const std::uint32_t s_cnt = static_cast<std::uint32_t>(counts[1]);
        const std::uint32_t s_rem = 64U - static_cast<std::uint32_t>(sampled_toks.size());
        const std::uint32_t s_take = std::min(s_cnt, s_rem);
        for (std::uint32_t j = 0; j < s_take; ++j) {
            sampled_toks.push_back(all_toks[stride + j]);
        }
        decisions[1].accepted_tokens = s_take;
        decisions[1].terminal = (sampled_toks.size() >= 64U);

        const CommitResult committed =
            program.commit(std::move(batch), decisions, runtime::CommitObservation::AllRows);
        if (committed.row_count != 2) {
            throw std::runtime_error(std::string(label) + ": commit row count mismatch");
        }
        spec_rounds = committed.rows[0].speculative_counters.rounds;
        spec_drafted = committed.rows[0].speculative_counters.drafted_tokens;
        spec_accepted = committed.rows[0].speculative_counters.accepted_tokens;
    }

    (void)program.finish(seq_greedy);
    (void)program.abort(seq_sampled);

    std::printf("nemochonk program [%s]: greedy=%zu toks, spec_rounds=%llu, drafted=%llu, accepted=%llu\n",
                label, greedy_toks.size(), static_cast<unsigned long long>(spec_rounds),
                static_cast<unsigned long long>(spec_drafted),
                static_cast<unsigned long long>(spec_accepted));
    if (spec_rounds == 0 || spec_drafted == 0) {
        throw std::runtime_error(std::string(label) +
                                 ": mixed batch did not exercise speculative drafting");
    }
    verify_tokens_match(label, solo_greedy, greedy_toks);
}

std::vector<TokenId> run_single_lane_tokens(const execution::Parameters& parameters,
                                            DeviceContext& device, const PreparedPrompt& prepared,
                                            std::uint32_t target_tokens, ProgramOptions options,
                                            runtime::TokenMaskProvider* masks = nullptr) {
    options.max_context = 128;
    options.max_concurrency = 1;
    if (options.prefill_chunk == 0) { options.prefill_chunk = 32; }
    options.reproducible = true;
    options.context_cache_enabled = false;
    Program program(parameters, device, options);

    std::vector<TokenId> out;
    const SequenceHandle seq =
        bind_and_prefill_one(program, prepared, resolved_options(target_tokens, 0.0F, 1), 0, out, masks);
    while (out.size() < target_tokens) {
        const std::uint32_t rem_b = target_tokens - static_cast<std::uint32_t>(out.size());
        const runtime::RoundBudget budget{std::min<std::uint32_t>(16U, rem_b)};
        PendingBatch batch =
            program.decode(std::span<const SequenceHandle>(&seq, 1),
                           std::span<const runtime::RoundBudget>(&budget, 1), nullptr, masks);
        const auto toks = batch.tokens();
        const std::uint32_t cnt = static_cast<std::uint32_t>(batch.row_counts()[0]);
        const std::uint32_t rem = target_tokens - static_cast<std::uint32_t>(out.size());
        const std::uint32_t take = std::min(cnt, rem);
        for (std::uint32_t j = 0; j < take; ++j) { out.push_back(toks[j]); }
        runtime::CommitDecision dec;
        dec.accepted_tokens = take;
        dec.terminal = (out.size() >= target_tokens);
        (void)program.commit(std::move(batch), std::span<const runtime::CommitDecision>(&dec, 1));
    }
    (void)program.finish(seq);
    return out;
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
        const char* dflash2_env = std::getenv("INFERNIX_NEMOCHONK_DFLASH2");
        models::LoadOptions load_opts;
        if (dflash2_env != nullptr && *dflash2_env != '\0') {
            load_opts.speculative = SpeculativeBackend::DFlash2;
            load_opts.draft_model = std::filesystem::path(dflash2_env);
        }
        artifact::Reader reader{std::filesystem::path(artifact)};
        const LoadPlan plan = plan_load(reader, load_opts);
        const FrontendResources& resources = plan.resources();
        Frontend frontend(resources, FrontendOptions{.max_context = 128});
        DeviceContext device(0);
        auto model = load_model(artifact, load_opts, device);
        execution::Parameters parameters(*model);

        // 1. Existing single-lane chunked-prefill + MTP greedy decode + OutputSession test
        //    (also captures the exact 12-token solo greedy reference).
        const PreparedPrompt prepared = frontend.prepare(user_input("Hello"));
        std::printf("nemochonk program: prompt %zu tokens\n", prepared.token_ids().size());
        std::vector<TokenId> solo_greedy;
        {
            ProgramOptions options;
            options.max_context = 128;
            options.max_concurrency = 2;
            options.prefill_chunk = 8;
            options.mtp_draft_tokens = 3;
            options.reproducible = true;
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
            RequestBasePlan base = program.plan_request(clone_prompt(prepared), resolved_options(12));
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
                    if (progress.pending.has_value()) { current.emplace(std::move(*progress.pending)); }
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
                const std::uint32_t row_cnt = static_cast<std::uint32_t>(batch.row_counts()[0]);
                const auto tokens = batch.tokens().subspan(0, row_cnt);
                if (tokens.empty()) {
                    std::fprintf(stderr, "FAIL: an empty pending batch\n");
                    return 1;
                }
                const std::uint32_t remaining = 12U - static_cast<std::uint32_t>(solo_greedy.size());
                const auto decision = session.preview_model(tokens, remaining, FinishReason::OutputLimit);
                const PublishedOutput out = session.commit_preview();
                for (const auto& delta : out) text += delta.text;
                for (std::uint32_t j = 0; j < decision.accepted_tokens; ++j) {
                    solo_greedy.push_back(tokens[j]);
                }
                ++rounds;
                std::vector<runtime::CommitDecision> decisions(1);
                decisions[0].accepted_tokens = decision.accepted_tokens;
                decisions[0].terminal = decision.finished();
                const CommitResult committed = program.commit(std::move(batch), decisions);
                if (committed.row_count != 1) {
                    std::fprintf(stderr, "FAIL: the commit row count\n");
                    return 1;
                }
                if (decision.finished() || solo_greedy.size() >= 12U) break;
                const std::uint32_t next_rem = 12U - static_cast<std::uint32_t>(solo_greedy.size());
                const runtime::RoundBudget budget{std::min<std::uint32_t>(16U, next_rem)};
                current.emplace(program.decode(std::span<const SequenceHandle>(&sequence, 1),
                                               std::span<const runtime::RoundBudget>(&budget, 1)));
            }
            const FinishResult finished = program.finish(sequence);
            if (finished.status != runtime::ConsumeStatus::Consumed) {
                std::fprintf(stderr, "FAIL: the finish status\n");
                return 1;
            }
            std::printf("nemochonk program [solo greedy]: %d rounds, %zu tokens, text: %s\n",
                        rounds, solo_greedy.size(), text.c_str());
            if (text.empty() || solo_greedy.empty()) {
                std::fprintf(stderr, "FAIL: the session published no text\n");
                return 1;
            }
            for (TokenId tok : solo_greedy) {
                if (tok == 0) {
                    std::fprintf(stderr, "FAIL: solo greedy emitted <unk> (token 0)\n");
                    return 1;
                }
            }
        }

        // 2. Mixed greedy + sampled MTP batch on `!use_compact` (`speculative_accept_sparse_drafts`
        //    with `d_target_dummy`): regression test for the <unk> (token 0) bug.
        {
            ProgramOptions opts;
            opts.mtp_draft_tokens = 3;
            opts.fast_paths.batched_decode = true;
            opts.fast_paths.sampled_mtp_drafts = true;
            opts.fast_paths.block_verification = true;
            opts.fast_paths.screened_lm_head = false;
            run_mixed_batch_check("mtp mixed sparse (unscreened)", parameters, device, prepared,
                                  solo_greedy, opts);
        }

        // 3. Mixed greedy + sampled MTP batch with `screened_lm_head = true`:
        //    3a: `use_compact = true` (`speculative_accept_compact_drafts`),
        //    3b: `ReasoningBan` on sampled row 1 forcing `use_compact = false` (`d_target_dummy`).
        if (parameters.output_head_screen.has_value()) {
            ProgramOptions opts;
            opts.mtp_draft_tokens = 3;
            opts.fast_paths.batched_decode = true;
            opts.fast_paths.sampled_mtp_drafts = true;
            opts.fast_paths.block_verification = true;
            opts.fast_paths.screened_lm_head = true;
            run_mixed_batch_check("mtp mixed compact (screened)", parameters, device, prepared,
                                  solo_greedy, opts);
            RowReasoningBanProvider ban_row1(/*banned_row=*/1, /*close_tok=*/2);
            run_mixed_batch_check("mtp mixed sparse (screened + row1 ban)", parameters, device,
                                  prepared, solo_greedy, opts, &ban_row1);
        }

        // 4. Single-lane greedy `run_ngram_round` with an active `ReasoningBan` (`!use_compact`).
        {
            const PreparedPrompt rep_prompt =
                frontend.prepare(user_input("alpha beta gamma delta epsilon alpha beta gamma delta"));
            RowReasoningBanProvider ban_row0(/*banned_row=*/0, /*close_tok=*/2);
            ProgramOptions base_opts;
            base_opts.fast_paths.screened_lm_head = false;
            const std::vector<TokenId> ref_banned =
                run_single_lane_tokens(parameters, device, rep_prompt, 12, base_opts, &ban_row0);

            ProgramOptions ngram_opts = base_opts;
            ngram_opts.ngram_draft_tokens = 4;
            ngram_opts.ngram_min_match = 4;
            const std::vector<TokenId> ngram_banned =
                run_single_lane_tokens(parameters, device, rep_prompt, 12, ngram_opts, &ban_row0);
            verify_tokens_match("ngram greedy + reasoning ban", ref_banned, ngram_banned);
            std::printf("nemochonk program [ngram greedy + reasoning ban]: %zu tokens identical\n",
                        ngram_banned.size());
        }

        // 5. Optional DFlash2 mixed greedy + sampled batch on `!use_compact` when companion is set.
        if (parameters.dflash2.has_value()) {
            ProgramOptions opts;
            opts.dflash2_draft_tokens = 4;
            opts.fast_paths.batched_decode = true;
            opts.fast_paths.block_verification = true;
            opts.fast_paths.screened_lm_head = false;
            run_mixed_batch_check("dflash2 mixed sparse (unscreened)", parameters, device, prepared,
                                  solo_greedy, opts);
        }

        // 6. Lossless CausalScoring + lossless stateful generation chunk-invariance check.
        {
            ProgramOptions score_opts;
            score_opts.max_context = 128;
            score_opts.max_concurrency = 1;
            score_opts.prefill_chunk = 128;
            score_opts.causal_scoring = true;
            score_opts.lossless = true;
            score_opts.reproducible = true;
            score_opts.context_cache_enabled = false;
            Program score_prog(parameters, device, score_opts);
            const auto toks = prepared.token_ids();
            ScoreOptions so;
            const ScoreResult sr = score_prog.causal_score(clone_prompt(prepared), 1U, so);
            if (sr.logprobs.size() + 1 != toks.size()) {
                throw std::runtime_error("lossless causal_score: unexpected logprob count");
            }
            for (float lp : sr.logprobs) {
                if (!(lp <= 0.0F)) {
                    throw std::runtime_error("lossless causal_score: non-finite or positive logprob");
                }
            }
            std::printf("nemochonk program [lossless causal_score]: %zu scored tokens OK\n",
                        sr.logprobs.size());

            ProgramOptions gen1;
            gen1.max_context = 128;
            gen1.max_concurrency = 1;
            gen1.prefill_chunk = 32;
            gen1.lossless = true;
            gen1.reproducible = true;
            gen1.context_cache_enabled = false;
            const std::vector<TokenId> lossless_c32 =
                run_single_lane_tokens(parameters, device, prepared, 4, gen1);

            ProgramOptions gen2 = gen1;
            gen2.prefill_chunk = 4;
            const std::vector<TokenId> lossless_c4 =
                run_single_lane_tokens(parameters, device, prepared, 4, gen2);
            verify_tokens_match("lossless generation chunk-invariance (c32 vs c4)", lossless_c32,
                                lossless_c4);
            std::printf("nemochonk program [lossless generation]: %zu tokens chunk-invariant OK\n",
                        lossless_c32.size());
        }

        // 7. Exact-length prefix cache reuse: sampled reproducible bit-parity vs cold prefill
        //    across plain decode (verifying lane.pos, RNG position, and endpoint snapshot save).
        {
            ProgramOptions exact_opts;
            exact_opts.max_context                   = 128;
            exact_opts.max_concurrency               = 1;
            exact_opts.prefill_chunk                 = 128;
            exact_opts.mtp_draft_tokens              = 2;
            exact_opts.reproducible                  = true;
            exact_opts.context_cache_enabled         = true;
            exact_opts.fast_paths.free_cache_resume  = true;
            Program exact_prog(parameters, device, exact_opts);

            auto run_one = [&](bool expect_exact_hit, std::uint64_t seed) -> std::vector<TokenId> {
                auto ro               = resolved_options(8, 1.0F, seed);
                ro.allow_prefix_reuse = true;
                RequestBasePlan base  = exact_prog.plan_request(clone_prompt(prepared), ro);
                const auto srcs      = exact_prog.hybrid_sources(base, nullptr);
                const std::uint32_t reused = srcs.front().reused_tokens;
                if (expect_exact_hit && reused != prepared.token_ids().size()) {
                    throw std::runtime_error("exact-length reuse: expected 100% cache hit, got " +
                                             std::to_string(reused) + "/" +
                                             std::to_string(prepared.token_ids().size()));
                }
                const auto bres = exact_prog.start_binding(base, runtime::LaneId{0}, srcs.front());
                if (!bres.reserved) { throw std::runtime_error("exact-length reuse: bind failed"); }
                const auto bound = exact_prog.poll_context({});
                const SequenceHandle seq = *bound.sequence;
                const std::vector<ExecutionUnit> units = {{seq, ExecutionUnitKind::Prefill, 0}};
                std::optional<PendingBatch> cur;
                std::uint32_t computed = 0;
                for (;;) {
                    (void)exact_prog.reserve_units(units);
                    PrefillProgress step = exact_prog.advance_prefill(seq);
                    computed += step.processed_prompt_tokens;
                    if (step.complete) {
                        cur.emplace(std::move(*step.pending));
                        break;
                    }
                }
                if (expect_exact_hit && computed != 0U) {
                    throw std::runtime_error("exact-length reuse: expected 0 computed prompt tokens");
                }
                std::vector<TokenId> out;
                out.push_back(cur->tokens()[0]);
                runtime::CommitDecision dec0{.accepted_tokens = 1, .terminal = false};
                (void)exact_prog.commit(std::move(*cur), std::span<const runtime::CommitDecision>(&dec0, 1));
                while (out.size() < 8U) {
                    const runtime::RoundBudget bud{static_cast<std::uint32_t>(8U - out.size())};
                    PendingBatch batch = exact_prog.decode(
                        std::span<const SequenceHandle>(&seq, 1),
                        std::span<const runtime::RoundBudget>(&bud, 1));
                    const std::uint32_t take =
                        std::min<std::uint32_t>(static_cast<std::uint32_t>(batch.row_counts()[0]),
                                                static_cast<std::uint32_t>(8U - out.size()));
                    for (std::uint32_t j = 0; j < take; ++j) { out.push_back(batch.tokens()[j]); }
                    runtime::CommitDecision dec{.accepted_tokens = take, .terminal = (out.size() >= 8U)};
                    (void)exact_prog.commit(std::move(batch),
                                            std::span<const runtime::CommitDecision>(&dec, 1));
                }
                (void)exact_prog.finish(seq);
                return out;
            };

            const std::vector<TokenId> cold_toks  = run_one(/*expect_exact_hit=*/false, 12345ULL);
            const std::vector<TokenId> exact_toks = run_one(/*expect_exact_hit=*/true, 12345ULL);
            verify_tokens_match("exact-length prefix reuse reproducible sampled parity", cold_toks,
                                exact_toks);
            const std::uint64_t ep_before = exact_prog.hybrid_stats().endpoints_created;
            if (ep_before < 1U) {
                throw std::runtime_error("exact-length reuse: cold run did not create endpoint snapshot");
            }
            const std::vector<TokenId> diff_toks = run_one(/*expect_exact_hit=*/true, 99999ULL);
            const std::uint64_t ep_after  = exact_prog.hybrid_stats().endpoints_created;
            if (diff_toks != cold_toks && ep_after <= ep_before) {
                throw std::runtime_error(
                    "exact-length reuse: terminal commit did not save endpoint snapshot (lane.pos mismatch)");
            }
            std::printf("nemochonk program [exact-length reuse]: %zu sampled tokens identical, endpoints %llu->%llu (diff=%s) OK\n",
                        exact_toks.size(), static_cast<unsigned long long>(ep_before),
                        static_cast<unsigned long long>(ep_after),
                        (diff_toks != cold_toks) ? "yes" : "no");
        }

        std::printf("nemochonk program: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
