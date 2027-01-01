// NemoChonk Program on the real artifact: a request paused while it prefills, replays or decodes, more
// than once, must keep its admission summary, its frontier and its greedy output.
// The test drives the context transitions directly and repeats the Engine's prefill accounting.
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_NEMOCHONK_DFLASH2=draft.infernix  optional DFlash2 companion drafter (enables tree &
//                                              DFlash2 mid-prefill / decode pause scenarios)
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

constexpr std::uint32_t kOutput          = 40;
constexpr std::uint32_t kContext         = 512;
constexpr std::uint32_t kPrefixBlockToks = 2048;

std::size_t plain_gdp_snapshot_bytes(const TextConfig& text) noexcept {
    std::size_t bytes = 0U;
    const auto& g     = text.gdp;
    for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
        if (text.layer_types[l] != MixerKind::Gdp) { continue; }
        bytes += static_cast<std::size_t>(g.key_width()) * 3U * 2U;
        bytes += static_cast<std::size_t>(g.k_width()) * 3U * 2U;
        bytes += static_cast<std::size_t>(g.v_width()) * 3U * 2U;
        bytes += std::size_t{128} * g.value_head_dim * g.value_heads * 4U;
    }
    return bytes;
}

std::size_t plain_kv_snapshot_bytes(const TextConfig& text, std::uint32_t tokens) noexcept {
    if (tokens == 0U) { return 0U; }
    std::size_t dsa_layers = 0U;
    for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
        if (text.layer_types[l] != MixerKind::Gdp) { ++dsa_layers; }
    }
    const std::size_t per_tok =
        2U * static_cast<std::size_t>(text.attention.head_dim) * 2U +
        static_cast<std::size_t>(text.indexer.head_dim) * 2U;
    return dsa_layers * static_cast<std::size_t>(tokens) * per_tok;
}

std::size_t plain_snapshot_total_bytes(const TextConfig& text, std::uint32_t tokens) noexcept {
    return plain_gdp_snapshot_bytes(text) + plain_kv_snapshot_bytes(text, tokens) +
           static_cast<std::size_t>(text.hidden_size) * 2U;
}

struct Scenario {
    const char* name                        = "";
    bool snapshots                          = true;  // false: every resume rebuilds its history from root
    int prefill_pauses                      = 0;     // after each of the first N prefill units
    bool replay_pauses                      = false; // once inside every replay
    int decode_pauses                       = 0;     // every decode_pause_interval output tokens, N times
    std::uint32_t seed_prefix_tokens        = 0;     // pre-populate an endpoint snapshot of this prefix length
    float temperature                       = 0.0F;
    std::uint64_t seed                      = 0ULL;
    float presence_penalty                  = 0.0F;
    float frequency_penalty                 = 0.0F;
    bool free_cache_resume                  = true;
    bool pause_before_prefill               = false; // pause right after initial bind, before advance_prefill()
    bool evict_on_pause                     = false; // call hybrid_reclaim() after pausing, before resuming
    std::uint32_t pause_at_prefill_frontier = 0;     // if nonzero, pause once when prefill frontier == this value
    std::size_t prefix_cache_budget_bytes   = 0;     // 0 = default budget
    std::uint32_t dflash2_draft_tokens      = 0;
    bool draft_tree_auto                    = false;
    bool dflash2_draft_tokens_auto          = false;
    std::uint32_t mtp_draft_tokens          = 0;
    std::uint32_t ngram_draft_tokens        = 0;
    std::uint32_t output_tokens_override    = 0;
    std::uint32_t decode_pause_interval     = 7;
    std::uint32_t max_context_override      = 0;
    std::uint32_t prefill_chunk_override    = 0;
};

struct Outcome {
    bool accounting = true;
    std::vector<TokenId> tokens;
    SpeculativeStats speculative;
};

Outcome run(const execution::Parameters& parameters, const Config& config, DeviceContext& device,
            const PreparedPrompt& prompt, const Scenario& s) {
    const std::uint32_t target_output = s.output_tokens_override > 0U ? s.output_tokens_override : kOutput;
    ProgramOptions options;
    options.max_context               = s.max_context_override > 0U ? s.max_context_override : kContext;
    options.max_concurrency           = 1;
    options.prefill_chunk             = s.prefill_chunk_override > 0U ? s.prefill_chunk_override : 8U;
    options.context_cache_enabled     = s.snapshots;
    options.prefix_cache_budget_bytes = s.prefix_cache_budget_bytes;
    options.dflash2_draft_tokens      = s.dflash2_draft_tokens;
    options.dflash2_draft_tokens_auto = s.dflash2_draft_tokens_auto;
    options.mtp_draft_tokens          = s.mtp_draft_tokens;
    options.ngram_draft_tokens        = s.ngram_draft_tokens;
    if (s.dflash2_draft_tokens > 0U) {
        if (s.draft_tree_auto) {
            options.draft_tree_auto = true;
        } else if (!s.dflash2_draft_tokens_auto) {
            options.draft_tree_nodes[0] = 8U;
            options.draft_tree_paths    = 3U;
        }
        options.fast_paths.screened_lm_head   = true;
        options.fast_paths.univer_trees       = !s.dflash2_draft_tokens_auto;
        options.fast_paths.block_verification = true;
    }
    if (s.mtp_draft_tokens > 0U || s.ngram_draft_tokens > 0U) {
        options.fast_paths.screened_lm_head   = true;
        options.fast_paths.block_verification = true;
        options.fast_paths.adaptive_mtp       = true;
    }
    options.fast_paths.preemption        = true;
    options.fast_paths.free_cache_resume = s.free_cache_resume;
    Program program(parameters, device, options);

    const ProgramDevicePlan planned = Program::plan_device(options, config, 2ULL << 20);
    const ProgramDevicePlan actual  = program.device_plan();
    Outcome out;
    if (planned.io != actual.io || planned.state != actual.state) {
        std::printf("  %s: plan_device mismatch (io %zu vs %zu, state %zu vs %zu)\n", s.name,
                    static_cast<std::size_t>(planned.io), static_cast<std::size_t>(actual.io),
                    static_cast<std::size_t>(planned.state), static_cast<std::size_t>(actual.state));
        out.accounting = false;
    }

    const auto n = static_cast<std::uint32_t>(prompt.token_ids().size());
    if (s.seed_prefix_tokens > 0U) {
        if (!s.snapshots || s.seed_prefix_tokens > n) {
            throw std::logic_error("invalid seed_prefix_tokens scenario");
        }
        auto seed_data = std::make_unique<PreparedPromptData>();
        seed_data->token_ids.assign(prompt.token_ids().begin(),
                                    prompt.token_ids().begin() + s.seed_prefix_tokens);
        runtime::ResolvedExecutionOptions seed_req;
        seed_req.sampling.temperature    = 0.0F;
        seed_req.sampling.top_p          = 1.0F;
        seed_req.requested_output_tokens = 1;
        seed_req.allow_prefix_reuse      = true;
        RequestBasePlan seed_base =
            program.plan_request(PreparedPrompt(std::move(seed_data)), seed_req);
        const auto seed_sources = program.hybrid_sources(seed_base, nullptr);
        if (seed_sources.empty() ||
            !program.start_binding(seed_base, runtime::LaneId{0}, seed_sources.front(), nullptr).reserved) {
            throw std::runtime_error("seed binding refused");
        }
        auto seed_bound = program.poll_context({});
        if (!seed_bound.published || !seed_bound.sequence) {
            throw std::runtime_error("seed binding not published");
        }
        std::optional<PendingBatch> seed_pending;
        while (!seed_pending) {
            const ExecutionUnit unit{*seed_bound.sequence, ExecutionUnitKind::Prefill, 0U};
            if (!program.reserve_units({&unit, 1}).reserved) {
                throw std::runtime_error("seed prefill not reserved");
            }
            auto step = program.advance_prefill(*seed_bound.sequence);
            if (step.complete) { seed_pending.emplace(std::move(*step.pending)); }
        }
        runtime::CommitDecision seed_commit;
        seed_commit.accepted_tokens = 1;
        seed_commit.terminal        = true;
        if (program.commit(std::move(*seed_pending), {&seed_commit, 1}).row_count != 1) {
            throw std::runtime_error("seed commit failed");
        }
        if (program.finish(*seed_bound.sequence).status != runtime::ConsumeStatus::Consumed) {
            throw std::runtime_error("seed finish failed");
        }
    }

    runtime::ResolvedExecutionOptions request;
    request.sampling.temperature       = s.temperature;
    request.sampling.top_p             = 1.0F;
    request.sampling.seed              = s.seed;
    request.sampling.presence_penalty  = s.presence_penalty;
    request.sampling.frequency_penalty = s.frequency_penalty;
    request.requested_output_tokens    = target_output;
    request.allow_prefix_reuse         = s.snapshots;
    RequestBasePlan base =
        program.plan_request(PreparedPrompt(std::make_unique<PreparedPromptData>(prompt.data())), request);

    runtime::BeginSummary admitted_begin{.prompt_tokens = n};
    std::uint32_t computed = 0;
    int prefill_pauses = 0, decode_pauses = 0;
    bool replaying       = false;
    bool frontier_paused = false;
    std::optional<SequenceHandle> sequence;
    std::uint32_t last_resume_reused = 0;
    std::uint32_t cached_seed_tokens = s.seed_prefix_tokens;

    const auto snapshot_fits_budget = [&](std::uint32_t frontier) -> bool {
        if (s.prefix_cache_budget_bytes == 0U) { return true; }
        // plain_snapshot_total_bytes() models plain BF16 KV + FP32 SSM without speculator caches.
        if (s.dflash2_draft_tokens > 0U || s.mtp_draft_tokens > 0U) {
            throw std::logic_error(
                "prefix_cache_budget_bytes test helper does not model MTP/DFlash2 snapshot sizing");
        }
        return plain_snapshot_total_bytes(config.text, frontier) <= s.prefix_cache_budget_bytes;
    };

    auto bind = [&](ResumeState* resume) {
        const auto sources = program.hybrid_sources(base, resume);
        if (sources.empty() || !program.start_binding(base, runtime::LaneId{0}, sources.front(), resume).reserved) {
            throw std::runtime_error("binding refused");
        }
        last_resume_reused = sources.front().reused_tokens;
        if (resume == nullptr) {
            admitted_begin.reused_prompt_tokens = sources.front().reused_tokens;
            admitted_begin.prefix_reuse_path    = sources.front().reuse_path;
            if (s.seed_prefix_tokens > 0U &&
                (admitted_begin.reused_prompt_tokens != s.seed_prefix_tokens ||
                 admitted_begin.prefix_reuse_path != PrefixReusePath::HybridEndpoint)) {
                std::printf("  %s: expected endpoint reuse of %u tokens, got %u (path %u)\n", s.name,
                            s.seed_prefix_tokens, admitted_begin.reused_prompt_tokens,
                            static_cast<unsigned>(admitted_begin.prefix_reuse_path));
                out.accounting = false;
            }
        }
        auto bound = program.poll_context({});
        if (!bound.published || !bound.sequence) { throw std::runtime_error("binding not published"); }
        sequence  = bound.sequence;
        replaying = bound.replaying;
    };
    auto pause = [&](const char* where) {
        const std::uint32_t expected = out.tokens.empty()
                                           ? (admitted_begin.reused_prompt_tokens + computed)
                                           : (n + static_cast<std::uint32_t>(out.tokens.size()) - 1U);
        const bool snapshot_usable =
            s.snapshots && !replaying && snapshot_fits_budget(expected) &&
            (s.free_cache_resume || (expected % kPrefixBlockToks) == 0U);
        // `pause_replay_tokens()` is queried BEFORE any post-pause `evict_on_pause` reclaim.
        const std::uint32_t fallback_cached =
            (s.snapshots && cached_seed_tokens <= expected) ? cached_seed_tokens : 0U;
        const std::uint32_t want_replay =
            (snapshot_usable || fallback_cached >= expected)
                ? 0U
                : (expected - fallback_cached);
        const std::uint32_t est_replay = program.pause_replay_tokens(*sequence);
        if (est_replay != want_replay) {
            std::printf("  %s: pause_replay_tokens in %s reported %u, expected %u\n", s.name, where,
                        est_replay, want_replay);
            out.accounting = false;
        }
        const auto stats_before = program.hybrid_stats();
        if (!program.start_pause(*sequence)) { throw std::runtime_error("pause refused"); }
        auto paused = program.poll_context({});
        if (!paused.complete || !paused.paused) { throw std::runtime_error("pause published no state"); }
        const auto stats_after = program.hybrid_stats();
        if (s.snapshots && !s.free_cache_resume && (expected % kPrefixBlockToks) != 0U) {
            if (stats_after.taps_created != stats_before.taps_created ||
                stats_after.snapshots != stats_before.snapshots) {
                std::printf("  %s: non-aligned pause in %s churned prefix cache (taps %llu->%llu, snaps %u->%u)\n",
                            s.name, where,
                            static_cast<unsigned long long>(stats_before.taps_created),
                            static_cast<unsigned long long>(stats_after.taps_created),
                            stats_before.snapshots, stats_after.snapshots);
                out.accounting = false;
            }
        }
        if (s.snapshots && !s.free_cache_resume && expected > 0U &&
            (expected % kPrefixBlockToks) == 0U && !replaying && snapshot_fits_budget(expected)) {
            if (stats_after.taps_created <= stats_before.taps_created) {
                std::printf("  %s: block-aligned pause in %s did not save snapshot (taps %llu->%llu)\n",
                            s.name, where,
                            static_cast<unsigned long long>(stats_before.taps_created),
                            static_cast<unsigned long long>(stats_after.taps_created));
                out.accounting = false;
            }
        }
        const std::uint32_t frontier = paused.paused->frontier();
        if (frontier != expected) {
            std::printf("  %s: pause in %s saved %u tokens, expected %u\n", s.name, where, frontier, expected);
            out.accounting = false;
        }
        if (s.evict_on_pause) {
            std::size_t reclaimed = 0U;
            while (program.hybrid_reclaim(runtime::ContextResourceUsage{})) { ++reclaimed; }
            cached_seed_tokens = 0U;
            if (reclaimed == 0U) {
                std::printf("  %s: expected hybrid_reclaim() to evict >= 1 snapshot\n", s.name);
                out.accounting = false;
            }
        }
        bind(&*paused.paused);
        const bool expect_snapshot_hit = snapshot_usable && !s.evict_on_pause;
        if (expected > 0U && expect_snapshot_hit && replaying) {
            std::printf("  %s: snapshot resume in %s unexpectedly fell back to replay\n", s.name, where);
            out.accounting = false;
        }
        if (expected > 0U && !expect_snapshot_hit && !replaying) {
            std::printf("  %s: replay-expected resume in %s unexpectedly skipped replay\n", s.name, where);
            out.accounting = false;
        }
        if (s.snapshots && !s.evict_on_pause && cached_seed_tokens > 0U && !expect_snapshot_hit &&
            last_resume_reused != cached_seed_tokens) {
            std::printf("  %s: seeded endpoint lost on rejected pause in %s (reused %u, expected %u)\n",
                        s.name, where, last_resume_reused, cached_seed_tokens);
            out.accounting = false;
        }
    };
    auto reserve = [&](ExecutionUnitKind kind) {
        const std::uint32_t rem =
            target_output > out.tokens.size()
                ? target_output - static_cast<std::uint32_t>(out.tokens.size())
                : 1U;
        const ExecutionUnit unit{*sequence, kind, kind == ExecutionUnitKind::Decode ? rem : 0U};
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
    if (s.pause_before_prefill) {
        pause("pre-prefill");
    }
    const std::uint32_t suffix = n - admitted_begin.reused_prompt_tokens;
    std::optional<PendingBatch> pending;
    while (!pending) {
        settle_replay();
        reserve(ExecutionUnitKind::Prefill);
        auto step = program.advance_prefill(*sequence);
        // The check of EngineCore::resolve_prefill_progress.
        if (computed > suffix || step.processed_prompt_tokens > suffix - computed) {
            throw std::runtime_error("prefill unit exceeded the admitted prompt suffix");
        }
        if (step.summary != admitted_begin) {
            throw std::runtime_error("runtime Begin summary differs from committed admission");
        }
        computed += step.processed_prompt_tokens;
        const std::uint32_t cur_frontier = admitted_begin.reused_prompt_tokens + computed;
        if (step.complete) {
            if (computed != suffix) {
                throw std::runtime_error("completed prefill did not reach the admitted prompt frontier");
            }
            pending.emplace(std::move(*step.pending));
        } else if (s.pause_at_prefill_frontier > 0U && !frontier_paused &&
                   cur_frontier == s.pause_at_prefill_frontier) {
            frontier_paused = true;
            pause("prefill-aligned");
        } else if (prefill_pauses < s.prefill_pauses) {
            ++prefill_pauses;
            pause("prefill");
        }
    }
    for (;;) {
        const auto count = static_cast<std::uint32_t>(pending->row_counts()[0]);
        const auto toks  = pending->tokens().subspan(0, count);
        runtime::CommitDecision decision;
        decision.accepted_tokens =
            std::min<std::uint32_t>(count, target_output - static_cast<std::uint32_t>(out.tokens.size()));
        out.tokens.insert(out.tokens.end(), toks.begin(), toks.begin() + decision.accepted_tokens);
        decision.terminal = out.tokens.size() >= target_output;
        if (program.commit(std::move(*pending), {&decision, 1}).row_count != 1) { throw std::runtime_error("commit failed"); }
        pending.reset();
        if (decision.terminal) { break; }
        if (decode_pauses < s.decode_pauses &&
            out.tokens.size() >= s.decode_pause_interval * static_cast<unsigned>(decode_pauses + 1)) {
            ++decode_pauses;
            pause("decode");
            settle_replay();
        }
        reserve(ExecutionUnitKind::Decode);
        const runtime::RoundBudget budget{target_output - static_cast<std::uint32_t>(out.tokens.size())};
        pending.emplace(program.decode({&*sequence, 1}, {&budget, 1}));
    }
    const FinishResult fin = program.finish(*sequence);
    if (fin.status != runtime::ConsumeStatus::Consumed) { throw std::runtime_error("finish failed"); }
    out.speculative = fin.speculative;
    return out;
}

bool test_stale_nonroot_source_rejected(const execution::Parameters& parameters, DeviceContext& device,
                                        const PreparedPrompt& prompt,
                                        const std::vector<TokenId>& reference) {
    ProgramOptions options;
    options.max_context                  = kContext;
    options.max_concurrency              = 1;
    options.prefill_chunk                = 8;
    options.context_cache_enabled        = true;
    options.fast_paths.preemption        = true;
    options.fast_paths.free_cache_resume = true;
    Program program(parameters, device, options);

    // Seed a 16-token endpoint snapshot.
    {
        auto seed_data = std::make_unique<PreparedPromptData>();
        seed_data->token_ids.assign(prompt.token_ids().begin(), prompt.token_ids().begin() + 16U);
        runtime::ResolvedExecutionOptions seed_req;
        seed_req.sampling.temperature    = 0.0F;
        seed_req.sampling.top_p          = 1.0F;
        seed_req.requested_output_tokens = 1;
        seed_req.allow_prefix_reuse      = true;
        RequestBasePlan seed_base =
            program.plan_request(PreparedPrompt(std::move(seed_data)), seed_req);
        const auto seed_sources = program.hybrid_sources(seed_base, nullptr);
        if (seed_sources.empty() ||
            !program.start_binding(seed_base, runtime::LaneId{0}, seed_sources.front(), nullptr).reserved) {
            throw std::runtime_error("stale-source seed bind failed");
        }
        auto seq = *program.poll_context({}).sequence;
        std::optional<PendingBatch> pending;
        while (!pending) {
            const ExecutionUnit u{seq, ExecutionUnitKind::Prefill, 0U};
            if (!program.reserve_units({&u, 1}).reserved) { throw std::runtime_error("seed reserve failed"); }
            auto step = program.advance_prefill(seq);
            if (step.complete) { pending.emplace(std::move(*step.pending)); }
        }
        runtime::CommitDecision dec{.accepted_tokens = 1, .terminal = true};
        if (program.commit(std::move(*pending), {&dec, 1}).row_count != 1) {
            throw std::runtime_error("seed commit failed");
        }
        if (program.finish(seq).status != runtime::ConsumeStatus::Consumed) {
            throw std::runtime_error("seed finish failed");
        }
    }

    runtime::ResolvedExecutionOptions request;
    request.sampling.temperature    = 0.0F;
    request.sampling.top_p          = 1.0F;
    request.requested_output_tokens = kOutput;
    request.allow_prefix_reuse      = true;
    RequestBasePlan base =
        program.plan_request(PreparedPrompt(std::make_unique<PreparedPromptData>(prompt.data())), request);
    const auto sources = program.hybrid_sources(base, nullptr);
    if (sources.size() < 2U || sources.front().reused_tokens != 16U || sources.back().reused_tokens != 0U) {
        std::printf("  stale-source: expected [hit=16, root=0], got %zu sources\n", sources.size());
        return false;
    }

    // Evict the cached snapshot between hybrid_sources() and start_binding().
    std::size_t reclaimed = 0U;
    while (program.hybrid_reclaim(runtime::ContextResourceUsage{})) { ++reclaimed; }
    if (reclaimed == 0U) {
        std::printf("  stale-source: hybrid_reclaim() evicted 0 entries\n");
        return false;
    }

    const BindingReservation stale =
        program.start_binding(base, runtime::LaneId{0}, sources.front(), nullptr);
    if (stale.reserved || stale.source_valid) {
        std::printf("  stale-source: expected {reserved=false, source_valid=false}, got {reserved=%d, source_valid=%d}\n",
                    static_cast<int>(stale.reserved), static_cast<int>(stale.source_valid));
        return false;
    }

    // Fallback to root candidate must succeed cleanly with Root BeginSummary and exact output.
    const BindingReservation root =
        program.start_binding(base, runtime::LaneId{0}, sources.back(), nullptr);
    if (!root.reserved) {
        std::printf("  stale-source: root fallback binding refused\n");
        return false;
    }
    const auto seq = *program.poll_context({}).sequence;
    const auto n   = static_cast<std::uint32_t>(prompt.token_ids().size());
    std::optional<PendingBatch> pending;
    while (!pending) {
        const ExecutionUnit u{seq, ExecutionUnitKind::Prefill, 0U};
        if (!program.reserve_units({&u, 1}).reserved) { throw std::runtime_error("root reserve failed"); }
        auto step = program.advance_prefill(seq);
        if (step.summary != runtime::BeginSummary{.prompt_tokens = n}) {
            std::printf("  stale-source: root fallback BeginSummary mismatch\n");
            return false;
        }
        if (step.complete) { pending.emplace(std::move(*step.pending)); }
    }
    std::vector<TokenId> tokens;
    for (;;) {
        const auto count = static_cast<std::uint32_t>(pending->row_counts()[0]);
        const auto toks  = pending->tokens().subspan(0, count);
        runtime::CommitDecision dec;
        dec.accepted_tokens = std::min<std::uint32_t>(count, kOutput - static_cast<std::uint32_t>(tokens.size()));
        tokens.insert(tokens.end(), toks.begin(), toks.begin() + dec.accepted_tokens);
        dec.terminal = tokens.size() >= kOutput;
        if (program.commit(std::move(*pending), {&dec, 1}).row_count != 1) {
            throw std::runtime_error("root commit failed");
        }
        pending.reset();
        if (dec.terminal) { break; }
        const ExecutionUnit u{seq, ExecutionUnitKind::Decode,
                              kOutput - static_cast<std::uint32_t>(tokens.size())};
        if (!program.reserve_units({&u, 1}).reserved) { throw std::runtime_error("decode reserve failed"); }
        const runtime::RoundBudget budget{kOutput - static_cast<std::uint32_t>(tokens.size())};
        pending.emplace(program.decode({&seq, 1}, {&budget, 1}));
    }
    if (program.finish(seq).status != runtime::ConsumeStatus::Consumed) {
        throw std::runtime_error("root finish failed");
    }
    return tokens == reference;
}

bool test_stale_source_checked_before_vmm_shortage(const execution::Parameters& parameters,
                                                   DeviceContext& device,
                                                   const PreparedPrompt& long_prompt) {
    ProgramOptions options;
    options.max_context                  = 2560;
    options.max_concurrency              = 2;
    options.kv_capacity_tokens           = 2560; // enough for one 2048-token lane, not two
    options.prefill_chunk                = 512;
    options.context_cache_enabled        = true;
    options.fast_paths.preemption        = true;
    options.fast_paths.free_cache_resume = true;
    Program program(parameters, device, options);

    auto make_prefix = [&](std::uint32_t len) {
        auto d = std::make_unique<PreparedPromptData>();
        d->token_ids.assign(long_prompt.token_ids().begin(), long_prompt.token_ids().begin() + len);
        return PreparedPrompt(std::move(d));
    };

    runtime::ResolvedExecutionOptions req;
    req.sampling.temperature    = 0.0F;
    req.sampling.top_p          = 1.0F;
    req.requested_output_tokens = 1;
    req.allow_prefix_reuse      = true;

    // 1. Seed a 2048-token endpoint snapshot on lane 0, then free lane 0.
    {
        RequestBasePlan seed_base = program.plan_request(make_prefix(kPrefixBlockToks), req);
        const auto s0             = program.hybrid_sources(seed_base, nullptr);
        if (s0.empty() || !program.start_binding(seed_base, runtime::LaneId{0}, s0.front(), nullptr).reserved) {
            throw std::runtime_error("vmm-stale seed bind failed");
        }
        const auto seq = *program.poll_context({}).sequence;
        std::optional<PendingBatch> pending;
        while (!pending) {
            const ExecutionUnit u{seq, ExecutionUnitKind::Prefill, 0U};
            if (!program.reserve_units({&u, 1}).reserved) { throw std::runtime_error("vmm-stale seed reserve failed"); }
            auto step = program.advance_prefill(seq);
            if (step.complete) { pending.emplace(std::move(*step.pending)); }
        }
        runtime::CommitDecision dec{.accepted_tokens = 1, .terminal = true};
        if (program.commit(std::move(*pending), {&dec, 1}).row_count != 1) {
            throw std::runtime_error("vmm-stale seed commit failed");
        }
        if (program.finish(seq).status != runtime::ConsumeStatus::Consumed) {
            throw std::runtime_error("vmm-stale seed finish failed");
        }
    }

    // 2. Bind lane 0 to the 2048-token prompt so >50% of VMM KV chunks are occupied (not enough
    //    free VMM chunks remain for another 2048-token lane).
    RequestBasePlan base = program.plan_request(make_prefix(kPrefixBlockToks + 64U), req);
    const auto sources0  = program.hybrid_sources(base, nullptr);
    if (sources0.size() < 2U || sources0.front().reused_tokens != kPrefixBlockToks) {
        std::printf("  vmm-stale: expected 2048-token hit, got %zu sources\n", sources0.size());
        return false;
    }
    if (!program.start_binding(base, runtime::LaneId{0}, sources0.front(), nullptr).reserved) {
        throw std::runtime_error("vmm-stale lane0 bind failed");
    }
    const auto lane0_seq = *program.poll_context({}).sequence;
    const auto usage     = program.physical_usage();
    if (usage.occupied.main_kv_pages * 2U <= usage.capacity.main_kv_pages) {
        std::printf("  vmm-stale: expected lane0 to occupy >50%% of VMM pool (%u/%u)\n",
                    usage.occupied.main_kv_pages, usage.capacity.main_kv_pages);
        (void)program.abort(lane0_seq);
        return false;
    }

    // 3. Query sources for lane 1 (gets [hit=2048, root=0]), then evict the cached snapshot.
    const auto sources1 = program.hybrid_sources(base, nullptr);
    std::size_t reclaimed = 0U;
    while (program.hybrid_reclaim(runtime::ContextResourceUsage{})) { ++reclaimed; }
    if (reclaimed == 0U || sources1.front().reused_tokens != kPrefixBlockToks) {
        std::printf("  vmm-stale: reclaim failed (%zu)\n", reclaimed);
        (void)program.abort(lane0_seq);
        return false;
    }

    // 4. Attempting to bind the vanished 2048-token source on lane 1 MUST report
    //    {reserved=false, source_valid=false, shortage=0}, NOT a VMM capacity shortage that
    //    would ask EngineCore to preempt lane 0.
    const BindingReservation res =
        program.start_binding(base, runtime::LaneId{1}, sources1.front(), nullptr);
    (void)program.abort(lane0_seq);
    if (res.reserved || res.source_valid || res.shortage.main_kv_pages != 0U) {
        std::printf(
            "  vmm-stale: expected {reserved=0, source_valid=0, shortage=0}, got {reserved=%d, source_valid=%d, shortage=%u}\n",
            static_cast<int>(res.reserved), static_cast<int>(res.source_valid),
            res.shortage.main_kv_pages);
        return false;
    }
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { return 77; }
    try {
        const char* dflash2_env = std::getenv("INFERNIX_NEMOCHONK_DFLASH2");
        models::LoadOptions load_options;
        if (dflash2_env != nullptr && *dflash2_env != '\0') {
            load_options.speculative      = SpeculativeBackend::DFlash2;
            load_options.draft_model      = std::filesystem::path(dflash2_env);
            load_options.screened_lm_head = true;
        }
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
        const auto prompt_len       = static_cast<std::uint32_t>(prompt.token_ids().size());

        const std::size_t single_snap_budget =
            plain_snapshot_total_bytes(plan.config().text, 16U) +
            plain_gdp_snapshot_bytes(plan.config().text) / 2U;

        const Scenario scenarios[] = {
            {.name = "reference", .snapshots = true},
            {.name = "prefill x2, snapshot", .snapshots = true, .prefill_pauses = 2},
            {.name = "prefill x2 after prefix hit, snapshot", .snapshots = true, .prefill_pauses = 2,
             .seed_prefix_tokens = 16U},
            {.name = "prefill x2, replay", .snapshots = false, .prefill_pauses = 2},
            {.name = "prefill x2, paused in replay", .snapshots = false, .prefill_pauses = 2,
             .replay_pauses = true},
            {.name = "decode x3, snapshot", .snapshots = true, .decode_pauses = 3},
            {.name = "decode x3, replay", .snapshots = false, .decode_pauses = 3},
            {.name = "decode x3, paused in replay", .snapshots = false, .replay_pauses = true,
             .decode_pauses = 3},
            {.name = "prefill x2 + decode x3, snapshot", .snapshots = true, .prefill_pauses = 2,
             .decode_pauses = 3},
            {.name = "prefill x2 + decode x3, paused in replay", .snapshots = false, .prefill_pauses = 2,
             .replay_pauses = true, .decode_pauses = 3},
            {.name = "exact-hit pause -> evict -> replay", .snapshots = true,
             .seed_prefix_tokens = prompt_len, .pause_before_prefill = true, .evict_on_pause = true},
            {.name = "free_cache_resume=false, non-aligned tight budget", .snapshots = true,
             .prefill_pauses = 2, .seed_prefix_tokens = 16U, .free_cache_resume = false,
             .prefix_cache_budget_bytes = single_snap_budget},
            {.name = "free_cache_resume=false, non-aligned prefill+decode", .snapshots = true,
             .prefill_pauses = 1, .decode_pauses = 2, .seed_prefix_tokens = 16U,
             .free_cache_resume = false},
            {.name = "tiny prefix budget (1 KiB)", .snapshots = true, .prefill_pauses = 1,
             .decode_pauses = 1, .prefix_cache_budget_bytes = 1024U},
        };
        const Scenario penalized_scenarios[] = {
            {.name = "penalized reference", .snapshots = true, .presence_penalty = 0.8F,
             .frequency_penalty = 0.6F},
            {.name = "penalized decode x3, snapshot", .snapshots = true, .decode_pauses = 3,
             .presence_penalty = 0.8F, .frequency_penalty = 0.6F},
            {.name = "penalized decode x3, replay", .snapshots = false, .decode_pauses = 3,
             .presence_penalty = 0.8F, .frequency_penalty = 0.6F},
            {.name = "penalized decode x3, paused in replay", .snapshots = false, .replay_pauses = true,
             .decode_pauses = 3, .presence_penalty = 0.8F, .frequency_penalty = 0.6F},
        };
        int failures = 0;

        // Verify plan_device().io accounts for last_hiddens alongside d_lane_saved_hidden.
        {
            ProgramOptions no_cache;
            no_cache.max_context           = kContext;
            no_cache.max_concurrency       = 1;
            no_cache.context_cache_enabled = false;
            ProgramOptions with_cache      = no_cache;
            with_cache.context_cache_enabled = true;
            const std::uint64_t io_diff =
                Program::plan_device(with_cache, plan.config(), 2ULL << 20).io -
                Program::plan_device(no_cache, plan.config(), 2ULL << 20).io;
            const std::uint64_t expected_diff =
                (static_cast<std::uint64_t>(infernix::models::nemochonk::kMaximumConcurrency) + 1ULL) *
                static_cast<std::uint64_t>(plan.config().text.hidden_size) * 2ULL;
            if (io_diff != expected_diff) {
                std::printf("FAIL | plan_device io delta for context_cache_enabled: %llu, expected %llu\n",
                            static_cast<unsigned long long>(io_diff),
                            static_cast<unsigned long long>(expected_diff));
                ++failures;
            } else {
                std::printf("PASS | plan_device io delta for context_cache_enabled (%llu bytes)\n",
                            static_cast<unsigned long long>(io_diff));
            }
        }

        const auto run_group = [&](const auto& group, std::vector<TokenId>& ref_out) {
            for (const Scenario& s : group) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, prompt, s);
                    if (ref_out.empty()) { ref_out = o.tokens; }
                    const auto diff =
                        std::mismatch(o.tokens.begin(), o.tokens.end(), ref_out.begin(), ref_out.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool ok   = o.accounting && same == ref_out.size();
                    std::printf("%s | %s | output equal to the reference for %zu/%zu tokens\n",
                                ok ? "PASS" : "FAIL", s.name, same, ref_out.size());
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }
        };
        std::vector<TokenId> reference;
        std::vector<TokenId> penalized_reference;
        run_group(scenarios, reference);
        run_group(penalized_scenarios, penalized_reference);
        if (!reference.empty() && penalized_reference == reference) {
            std::printf("FAIL | penalized reference did not diverge from unpenalized reference\n");
            ++failures;
        }
        try {
            const bool stale_ok = test_stale_nonroot_source_rejected(parameters, device, prompt, reference);
            std::printf("%s | stale non-root source -> source_valid=false + root fallback\n",
                        stale_ok ? "PASS" : "FAIL");
            failures += !stale_ok;
        } catch (const std::exception& e) {
            std::printf("FAIL | stale non-root source -> source_valid=false + root fallback | %s\n", e.what());
            ++failures;
        }

        // Long-context (2432 tok) block-boundary and shared-block tight-budget tests:
        //  1) free_cache_resume=false at 2048-token boundary MUST save a snapshot and resume without replay.
        //  2) shared-block tight budget (fits 2048-token seed, cannot fit 2048+256 total with pinned block 0):
        //     pause_replay_tokens() MUST report 256 (not 0), and save_prefix_snapshot() MUST reject
        //     without evicting the live 2048-token endpoint.
        {
            constexpr std::uint32_t kLongPromptLen = kPrefixBlockToks + 384U;
            auto long_data = std::make_unique<PreparedPromptData>(prompt.data());
            while (long_data->token_ids.size() < kLongPromptLen) {
                long_data->token_ids.insert(long_data->token_ids.end(),
                                            prompt.token_ids().begin(),
                                            prompt.token_ids().end());
            }
            long_data->token_ids.resize(kLongPromptLen);
            const PreparedPrompt long_prompt(std::move(long_data));

            const std::size_t shared_block_tight_budget =
                plain_snapshot_total_bytes(plan.config().text, kPrefixBlockToks) +
                plain_kv_snapshot_bytes(plan.config().text, 128U);

            const Scenario long_scenarios[] = {
                {.name = "long reference (2432 tok)", .snapshots = true, .free_cache_resume = false,
                 .max_context_override = 2560U, .prefill_chunk_override = 512U},
                {.name = "free_cache_resume=false, 2048-aligned pause", .snapshots = true,
                 .free_cache_resume = false, .pause_at_prefill_frontier = kPrefixBlockToks,
                 .max_context_override = 2560U, .prefill_chunk_override = 512U},
                {.name = "shared-block tight budget (2048+256)", .snapshots = true,
                 .prefill_pauses = 1, .seed_prefix_tokens = kPrefixBlockToks,
                 .free_cache_resume = true,
                 .prefix_cache_budget_bytes = shared_block_tight_budget,
                 .max_context_override = 2560U, .prefill_chunk_override = 256U},
            };
            std::vector<TokenId> long_ref;
            for (const Scenario& s : long_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, long_prompt, s);
                    if (long_ref.empty()) { long_ref = o.tokens; }
                    const auto diff = std::mismatch(o.tokens.begin(), o.tokens.end(),
                                                    long_ref.begin(), long_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool ok   = o.accounting && same == long_ref.size();
                    std::printf("%s | %s | output equal to the reference for %zu/%zu tokens\n",
                                ok ? "PASS" : "FAIL", s.name, same, long_ref.size());
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }
            try {
                const bool vmm_stale_ok =
                    test_stale_source_checked_before_vmm_shortage(parameters, device, long_prompt);
                std::printf("%s | stale non-root source under VMM shortage -> source_valid=false\n",
                            vmm_stale_ok ? "PASS" : "FAIL");
                failures += !vmm_stale_ok;
            } catch (const std::exception& e) {
                std::printf("FAIL | stale non-root source under VMM shortage -> source_valid=false | %s\n",
                            e.what());
                ++failures;
            }
        }

        // Wide adaptive n-gram (K=63): verify lane.ngram_adaptive survives init_lane_ngram() on
        // decode resume so adaptive current_k (15 -> 31 -> 63) matches the unpaused reference.
        {
            MessagePart ng_part;
            ng_part.kind = MessagePartKind::Text;
            ng_part.text =
                "Repeat this list of numbers exactly, from the first to the last, and write nothing else: "
                "11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 "
                "31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 "
                "51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70";
            ChatMessage ng_msg;
            ng_msg.role = ChatRole::User;
            ng_msg.parts.push_back(std::move(ng_part));
            PromptInput ng_in;
            ng_in.messages.push_back(std::move(ng_msg));
            const PreparedPrompt ng_prompt = frontend.prepare(std::move(ng_in));

            const Scenario ngram_scenarios[] = {
                {.name = "ngram K=63 reference", .snapshots = true, .ngram_draft_tokens = 63U,
                 .output_tokens_override = 120U, .decode_pause_interval = 48U},
                {.name = "ngram K=63 decode x1, snapshot", .snapshots = true, .decode_pauses = 1,
                 .ngram_draft_tokens = 63U, .output_tokens_override = 120U,
                 .decode_pause_interval = 48U},
                {.name = "ngram K=63 decode x1, replay", .snapshots = false, .decode_pauses = 1,
                 .ngram_draft_tokens = 63U, .output_tokens_override = 120U,
                 .decode_pause_interval = 48U},
            };
            std::vector<TokenId> ng_ref;
            SpeculativeStats ng_ref_spec;
            for (const Scenario& s : ngram_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, ng_prompt, s);
                    if (ng_ref.empty()) {
                        ng_ref      = o.tokens;
                        ng_ref_spec = o.speculative;
                    }
                    const auto diff = std::mismatch(o.tokens.begin(), o.tokens.end(),
                                                    ng_ref.begin(), ng_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool ng_ok =
                        o.speculative.ngram_rounds >= 3U &&
                        o.speculative.ngram_drafted_tokens >= 60U &&
                        o.speculative.ngram_rounds == ng_ref_spec.ngram_rounds &&
                        o.speculative.ngram_drafted_tokens == ng_ref_spec.ngram_drafted_tokens &&
                        o.speculative.ngram_accepted_tokens == ng_ref_spec.ngram_accepted_tokens;
                    const bool ok = o.accounting && same == ng_ref.size() && ng_ok;
                    std::printf("%s | %s | %zu/%zu tokens, ngram_rounds=%llu drafted=%llu acc=%llu\n",
                                ok ? "PASS" : "FAIL", s.name, same, ng_ref.size(),
                                static_cast<unsigned long long>(o.speculative.ngram_rounds),
                                static_cast<unsigned long long>(o.speculative.ngram_drafted_tokens),
                                static_cast<unsigned long long>(o.speculative.ngram_accepted_tokens));
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }
        }

        // MTP pause/resume parity (prefill + decode snapshots and paused-in-replay).
        if (parameters.mtp.has_value()) {
            const Scenario mtp_scenarios[] = {
                {.name = "mtp reference", .snapshots = true, .mtp_draft_tokens = 3U},
                {.name = "mtp prefill x2, snapshot", .snapshots = true, .prefill_pauses = 2,
                 .mtp_draft_tokens = 3U},
                {.name = "mtp decode x2, snapshot", .snapshots = true, .decode_pauses = 2,
                 .mtp_draft_tokens = 3U},
                {.name = "mtp prefill x2 + decode x2, paused in replay", .snapshots = false,
                 .prefill_pauses = 2, .replay_pauses = true, .decode_pauses = 2,
                 .mtp_draft_tokens = 3U},
            };
            std::vector<TokenId> mtp_ref;
            SpeculativeStats mtp_ref_spec;
            for (const Scenario& s : mtp_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, prompt, s);
                    if (mtp_ref.empty()) {
                        mtp_ref      = o.tokens;
                        mtp_ref_spec = o.speculative;
                    }
                    const auto diff = std::mismatch(o.tokens.begin(), o.tokens.end(),
                                                    mtp_ref.begin(), mtp_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool mtp_ok =
                        s.snapshots
                            ? (o.speculative.rounds >= 2U &&
                               o.speculative.rounds == mtp_ref_spec.rounds &&
                               o.speculative.drafted_tokens == mtp_ref_spec.drafted_tokens &&
                               o.speculative.accepted_tokens == mtp_ref_spec.accepted_tokens)
                            : (o.speculative.rounds >= 2U && o.speculative.accepted_tokens >= 1U);
                    const bool ok = o.accounting && same == mtp_ref.size() && mtp_ok;
                    std::printf("%s | %s | %zu/%zu tokens, rounds=%llu drafted=%llu acc=%llu\n",
                                ok ? "PASS" : "FAIL", s.name, same, mtp_ref.size(),
                                static_cast<unsigned long long>(o.speculative.rounds),
                                static_cast<unsigned long long>(o.speculative.drafted_tokens),
                                static_cast<unsigned long long>(o.speculative.accepted_tokens));
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }
        }
        if (parameters.dflash2.has_value()) {
            const Scenario dflash2_scenarios[] = {
                {.name = "dflash2 reference", .snapshots = true, .dflash2_draft_tokens = 15U},
                {.name = "dflash2 prefill x2, snapshot", .snapshots = true, .prefill_pauses = 2,
                 .dflash2_draft_tokens = 15U},
                {.name = "dflash2 decode x2, snapshot", .snapshots = true, .decode_pauses = 2,
                 .dflash2_draft_tokens = 15U},
                {.name = "dflash2 decode x2, replay", .snapshots = false, .decode_pauses = 2,
                 .dflash2_draft_tokens = 15U},
                {.name = "dflash2 prefill x2 + decode x2, snapshot", .snapshots = true,
                 .prefill_pauses = 2, .decode_pauses = 2, .dflash2_draft_tokens = 15U},
                {.name = "dflash2 prefill x2 + decode x2, paused in replay", .snapshots = false,
                 .prefill_pauses = 2, .replay_pauses = true, .decode_pauses = 2,
                 .dflash2_draft_tokens = 15U},
            };
            std::vector<TokenId> df_ref;
            SpeculativeStats df_ref_spec;
            for (const Scenario& s : dflash2_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, prompt, s);
                    if (df_ref.empty()) {
                        df_ref      = o.tokens;
                        df_ref_spec = o.speculative;
                    }
                    const auto diff =
                        std::mismatch(o.tokens.begin(), o.tokens.end(), df_ref.begin(), df_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool tree_ok =
                        o.speculative.tree_rounds >= 2U &&
                        o.speculative.tree_rounds == df_ref_spec.tree_rounds &&
                        o.speculative.tree_side_rounds == df_ref_spec.tree_side_rounds &&
                        o.speculative.tree_side_accepted_tokens == df_ref_spec.tree_side_accepted_tokens &&
                        o.speculative.rounds == df_ref_spec.rounds;
                    const bool ok = o.accounting && same == df_ref.size() && tree_ok;
                    std::printf("%s | %s | %zu/%zu tokens, tree_rounds=%llu side_rounds=%llu side_acc=%llu\n",
                                ok ? "PASS" : "FAIL", s.name, same, df_ref.size(),
                                static_cast<unsigned long long>(o.speculative.tree_rounds),
                                static_cast<unsigned long long>(o.speculative.tree_side_rounds),
                                static_cast<unsigned long long>(o.speculative.tree_side_accepted_tokens));
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }

            // Adaptive auto-tree DFlash2: verify lane.mtp_accept survives decode pauses so tree
            // adaptation matches the unpaused reference identically.
            const Scenario auto_tree_scenarios[] = {
                {.name = "dflash2 auto-tree reference", .snapshots = true,
                 .dflash2_draft_tokens = 15U, .draft_tree_auto = true},
                {.name = "dflash2 auto-tree decode x2, snapshot", .snapshots = true,
                 .decode_pauses = 2, .dflash2_draft_tokens = 15U, .draft_tree_auto = true},
                {.name = "dflash2 auto-tree decode x2, replay", .snapshots = false,
                 .decode_pauses = 2, .dflash2_draft_tokens = 15U, .draft_tree_auto = true},
            };
            std::vector<TokenId> at_ref;
            SpeculativeStats at_ref_spec;
            for (const Scenario& s : auto_tree_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, prompt, s);
                    if (at_ref.empty()) {
                        at_ref      = o.tokens;
                        at_ref_spec = o.speculative;
                    }
                    const auto diff =
                        std::mismatch(o.tokens.begin(), o.tokens.end(), at_ref.begin(), at_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool tree_ok =
                        o.speculative.tree_rounds >= 2U &&
                        o.speculative.tree_rounds == at_ref_spec.tree_rounds &&
                        o.speculative.drafted_tokens == at_ref_spec.drafted_tokens &&
                        o.speculative.rounds == at_ref_spec.rounds;
                    const bool ok = o.accounting && same == at_ref.size() && tree_ok;
                    std::printf("%s | %s | %zu/%zu tokens, tree_rounds=%llu drafted=%llu\n",
                                ok ? "PASS" : "FAIL", s.name, same, at_ref.size(),
                                static_cast<unsigned long long>(o.speculative.tree_rounds),
                                static_cast<unsigned long long>(o.speculative.drafted_tokens));
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }

            // Sampled linear DFlash2 with dflash2_draft_tokens_auto (exercises lane.dflash_cal).
            const Scenario sampled_df_scenarios[] = {
                {.name = "dflash2 sampled auto-K reference", .snapshots = true,
                 .temperature = 0.7F, .seed = 42ULL, .dflash2_draft_tokens = 7U,
                 .dflash2_draft_tokens_auto = true},
                {.name = "dflash2 sampled auto-K decode x2, snapshot", .snapshots = true,
                 .decode_pauses = 2, .temperature = 0.7F, .seed = 42ULL,
                 .dflash2_draft_tokens = 7U, .dflash2_draft_tokens_auto = true},
                {.name = "dflash2 sampled auto-K decode x2, replay", .snapshots = false,
                 .decode_pauses = 2, .temperature = 0.7F, .seed = 42ULL,
                 .dflash2_draft_tokens = 7U, .dflash2_draft_tokens_auto = true},
            };
            std::vector<TokenId> sdf_ref;
            SpeculativeStats sdf_ref_spec;
            for (const Scenario& s : sampled_df_scenarios) {
                try {
                    const Outcome o = run(parameters, plan.config(), device, prompt, s);
                    if (sdf_ref.empty()) {
                        sdf_ref      = o.tokens;
                        sdf_ref_spec = o.speculative;
                    }
                    const auto diff = std::mismatch(o.tokens.begin(), o.tokens.end(),
                                                    sdf_ref.begin(), sdf_ref.end());
                    const auto same = static_cast<std::size_t>(diff.first - o.tokens.begin());
                    const bool df_ok =
                        o.speculative.rounds >= 2U &&
                        o.speculative.rounds == sdf_ref_spec.rounds &&
                        o.speculative.drafted_tokens == sdf_ref_spec.drafted_tokens &&
                        o.speculative.accepted_tokens == sdf_ref_spec.accepted_tokens;
                    const bool ok = o.accounting && same == sdf_ref.size() && df_ok;
                    std::printf("%s | %s | %zu/%zu tokens, rounds=%llu drafted=%llu acc=%llu\n",
                                ok ? "PASS" : "FAIL", s.name, same, sdf_ref.size(),
                                static_cast<unsigned long long>(o.speculative.rounds),
                                static_cast<unsigned long long>(o.speculative.drafted_tokens),
                                static_cast<unsigned long long>(o.speculative.accepted_tokens));
                    failures += !ok;
                } catch (const std::exception& e) {
                    std::printf("FAIL | %s | %s\n", s.name, e.what());
                    ++failures;
                }
            }
        }
        std::printf("prompt %zu tokens, %d scenario(s) failed\n", prompt.token_ids().size(), failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
