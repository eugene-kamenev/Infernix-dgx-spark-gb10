#include "infernix/engine.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/io_priority.h"
#include "core/nvtx.h"
#include "core/power_throttling.h"
#include "core/startup.h"
#include "core/temporary_switches.h"
#include "core/vram_budget.h"
#include "infernix/ops/lossless_ops.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/nemochonk_instance.h"
#include "runtime/engine/inkling2_instance.h"
#include "runtime/engine/muse_glimmer_instance.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/qwen4_exp_instance.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace infernix {
namespace {

// The per-thread stack an Engine reserves (design note candidates §22 VM-12). The driver keeps stack x resident
// threads of local memory for it (1 KiB by default, ~267 MiB on an RTX 5090), taken before the Programs size their
// frames and KV. Every kernel off the lossless route has a frame of at most 240 bytes (cuobjdump of the 2026-10-26
// build: the GGUF dense tiles), so 256 bytes serve them; the lossless route's attention and fallback GEMMs need up to
// 1,472 (twenty-two functions over 256), so a lossless Engine reserves 1.5 KiB up front instead of the driver growing
// the stack outside the plan at their first launch.
constexpr std::size_t kStackBytes         = 256;
constexpr std::size_t kLosslessStackBytes = 1536;

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device);
    const std::size_t stack = options.lossless ? kLosslessStackBytes : kStackBytes;
    device.bind_to_current_thread();
    if (const cudaError_t err = cudaDeviceSetLimit(cudaLimitStackSize, stack); err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaDeviceSetLimit(cudaLimitStackSize) failed: ") + cudaGetErrorString(err));
    }
    phase.complete();
    return device;
}

EngineOptions normalize_options(EngineOptions engine_options, models::Architecture& architecture) {
    bool offloaded_experts = false;
    std::optional<models::qwen3_5::BundledDrafters> drafters;
    bool dspine2_draft_model = false;
    bool inkling2 = false, inkling2_drafter = false;
    std::vector<std::filesystem::path> inkling2_companions;
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        if (runtime::artifact_is_nemochonk(reader)) {
            architecture = models::Architecture::NemoChonk;
            return runtime::normalize_nemochonk_options(std::move(engine_options));
        }
    } catch (const std::exception&) {}
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        inkling2         = runtime::artifact_is_inkling2(reader);
        inkling2_drafter = inkling2 && runtime::artifact_has_inkling2_drafter(reader);
        const SpeculativeOptions& speculative = engine_options.speculative;
        if (inkling2 && speculative.backend_auto && speculative.draft_model.empty() && !engine_options.lossless &&
            engine_options.purpose == EnginePurpose::Generation) {
            inkling2_companions =
                runtime::inkling2_dflash2_companions_beside(engine_options.artifact_path, reader.directory());
        }
    } catch (const std::exception&) {}
    if (inkling2) {
        architecture = models::Architecture::Inkling2Loop;
        return runtime::normalize_inkling2_options(std::move(engine_options), inkling2_drafter, inkling2_companions);
    }
    bool muse_glimmer = false, muse_drafter = false;
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        muse_glimmer = runtime::artifact_is_muse_glimmer(reader);
        muse_drafter = muse_glimmer && runtime::artifact_has_muse_glimmer_drafter(reader);
    } catch (const std::exception&) {}
    if (muse_glimmer) {
        architecture = models::Architecture::MuseGlimmer;
        return runtime::normalize_muse_glimmer_options(std::move(engine_options), muse_drafter);
    }
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        if (runtime::artifact_is_qwen4_exp(reader)) {
            architecture = models::Architecture::Qwen4Exp;
            const SpeculativeOptions& speculative = engine_options.speculative;
            if (speculative.backend_auto && !speculative.draft_model.empty()) {
                try {
                    dspine2_draft_model =
                        artifact::Reader(speculative.draft_model).directory().components.contains("dspine2");
                } catch (const std::exception&) {}
            }
        } else {
            offloaded_experts = runtime::artifact_offloads_experts(reader);
        }
        drafters = runtime::artifact_drafters(reader);
    } catch (const std::exception&) {}
    runtime::validate_engine_options(engine_options, architecture, offloaded_experts);
    if (drafters) {
        runtime::resolve_auto_speculative_backend(engine_options, architecture, offloaded_experts, *drafters,
                                                  dspine2_draft_model);
    }
    // On integrated GPUs (NVIDIA GB10, 24 MiB L2), Qwen4Exp's fused MoE down accumulator
    // ([2048, chunk] BF16) fits inside L2 at chunk = 4,096 (~7.5k tok/s) but spills at 16,384 (~5.3k).
    // Default to 4,096 when the caller left prefill_chunk unset; explicit values are always kept.
    if (architecture == models::Architecture::Qwen4Exp && engine_options.prefill_chunk == 0) {
        try {
            if (open_vram_budget_source(engine_options.device)->query().integrated) {
                engine_options.prefill_chunk = 4096U;
            }
        } catch (const std::exception&) {}
    }
    return runtime::normalize_engine_options(std::move(engine_options), architecture, offloaded_experts);
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options,
                                                        bool muse_sampling) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    const std::vector<TokenId>& readout = options.execution.readout_tokens;
    if (readout.size() > kMaximumReadoutTokens) {
        throw std::invalid_argument("readout names more than kMaximumReadoutTokens tokens");
    }
    if (!readout.empty() && options.execution.requested_output_tokens == 0) {
        // The readout is taken where the first output token is chosen.
        throw std::invalid_argument("readout requires at least one requested output token");
    }
    std::vector<TokenId> distinct = readout;
    std::ranges::sort(distinct);
    if (std::ranges::adjacent_find(distinct) != distinct.end()) {
        throw std::invalid_argument("readout tokens must be distinct");
    }
    const TokenConstraint& constraint = options.execution.constraint;
    if (!constraint.empty()) {
        if (constraint.steps.size() > kMaximumConstraintSteps) {
            throw std::invalid_argument("constraint has more than kMaximumConstraintSteps steps");
        }
        if (options.execution.thinking.budget) {
            // The budget's injected close would occupy steps the constraint owns.
            throw std::invalid_argument("constraint cannot be combined with a thinking budget");
        }
        if (options.execution.thinking.loop == ReasoningLoopAction::Conclude) {
            // So would the loop guard's.
            throw std::invalid_argument("constraint cannot be combined with reasoning-loop conclude");
        }
        if (options.execution.requested_output_tokens > constraint.steps.size()) {
            throw std::invalid_argument("constraint has fewer steps than requested output tokens");
        }
        std::vector<std::vector<TokenId>> sets;
        for (const std::vector<TokenId>& step : constraint.steps) {
            if (step.empty() || step.size() > kMaximumConstraintChoices) {
                throw std::invalid_argument(
                    "constraint step must permit 1 to kMaximumConstraintChoices tokens");
            }
            std::vector<TokenId> sorted = step;
            std::ranges::sort(sorted);
            if (std::ranges::adjacent_find(sorted) != sorted.end()) {
                throw std::invalid_argument("constraint step tokens must be distinct");
            }
            if (step.size() > 1 && std::ranges::find(sets, step) == sets.end()) {
                sets.push_back(step);
            }
        }
        if (sets.size() > kMaximumConstraintSets) {
            throw std::invalid_argument(
                "constraint uses more than kMaximumConstraintSets distinct multi-token steps");
        }
        if (!constraint.observe.empty() && constraint.observe.size() != constraint.steps.size()) {
            throw std::invalid_argument("constraint observe needs one list per step");
        }
        for (const std::vector<TokenId>& observed : constraint.observe) {
            if (observed.size() > kMaximumObservedTokens) {
                throw std::invalid_argument(
                    "constraint step observes more than kMaximumObservedTokens tokens");
            }
            std::vector<TokenId> sorted = observed;
            std::ranges::sort(sorted);
            if (std::ranges::adjacent_find(sorted) != sorted.end()) {
                throw std::invalid_argument("constraint observed tokens must be distinct");
            }
        }
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling, options.constraint.has_value(),
                                  muse_sampling ? runtime::kMuseGlimmerTopKLimit : runtime::kTopKLimit);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.readout_tokens          = std::move(options.execution.readout_tokens);
    resolved.execution.constraint              = std::move(options.execution.constraint);
    resolved.execution.publish_endpoint        = !options.execution.decision;
    resolved.decision                          = options.execution.decision;
    resolved.stop                            = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    resolved.ngram_session                     = std::move(options.ngram_session);
    return resolved;
}

} // namespace

class PreparedPrompt::Impl {
public:
    using Value = std::variant<models::qwen3_5::PreparedPrompt, models::inkling2::PreparedPrompt,
                              models::nemochonk::PreparedPrompt,
                              models::muse_glimmer::PreparedPrompt>;

    template <class Prepared>
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         Prepared prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    Value value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return std::visit([](const auto& value) { return value.token_ids(); }, impl_->value);
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
        virtual void await_admission(const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

        void await_admission(const CancellationView& cancellation) override {
            submission_.await_admission(cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    void await_admission(const CancellationView& cancellation) { state_->await_admission(cancellation); }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

void GenerationHandle::await_admission(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    impl_->await_admission(cancellation);
}

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using ScoringCore    = runtime::CausalScoreCore<runtime::ModelInstance>;
    // Qwen3.8-Flash-Next: the common cores over its own Program.
    using Qwen4ExpCore        = runtime::EngineCore<runtime::Qwen4ExpInstance>;
    using Qwen4ExpScoringCore = runtime::CausalScoreCore<runtime::Qwen4ExpInstance>;
    // Inkling 2: the common cores over its own frontend and Program.
    using Inkling2Core        = runtime::EngineCore<runtime::Inkling2Instance>;
    using Inkling2ScoringCore = runtime::CausalScoreCore<runtime::Inkling2Instance>;
    // NemoChonk (Mistral 5 Nano): the common cores over its own frontend and Program.
    using NemoChonkCore        = runtime::EngineCore<runtime::NemoChonkInstance>;
    using NemoChonkScoringCore = runtime::CausalScoreCore<runtime::NemoChonkInstance>;
    using MuseCore             = runtime::EngineCore<runtime::MuseGlimmerInstance>;
    using MuseScoringCore      = runtime::CausalScoreCore<runtime::MuseGlimmerInstance>;
    using Core = std::variant<std::monostate, std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>,
                              std::unique_ptr<Qwen4ExpCore>, std::unique_ptr<Qwen4ExpScoringCore>,
                              std::unique_ptr<Inkling2Core>, std::unique_ptr<Inkling2ScoringCore>,
                              std::unique_ptr<MuseCore>, std::unique_ptr<MuseScoringCore>,
                              std::unique_ptr<NemoChonkCore>, std::unique_ptr<NemoChonkScoringCore>>;
    template <class CoreState>
    static constexpr bool kScoring = std::is_same_v<CoreState, std::unique_ptr<ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<Qwen4ExpScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<Inkling2ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<MuseScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<NemoChonkScoringCore>>;

    template <class CoreState>
    static auto take_prompt(PreparedPrompt::Impl::Value& value) {
        using Prompt = typename CoreState::element_type::PreparedPrompt;
        if (!std::holds_alternative<Prompt>(value)) {
            throw std::invalid_argument("PreparedPrompt was prepared by another model family's Engine");
        }
        return std::move(std::get<Prompt>(value));
    }

    explicit Impl(EngineOptions engine_options)
        : options(normalize(std::move(engine_options))),
          device(initialize_device(options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        // The lossless ops' rounding mode is process-wide device state: every lossless Engine sets it, so
        // a noise twin never leaks into a later lossless run.
        if (options.lossless) {
            ops::lossless_set_noise(options.lossless_noise_seed, options.lossless_noise_units,
                                    options.lossless_noise_scale);
        }
        if (architecture == models::Architecture::NemoChonk) {
            auto constructed    = runtime::construct_nemochonk(options, device);
            options             = std::move(constructed.options);
            nemochonk           = std::move(constructed.instance);
            load                = std::move(constructed.load);
            model_metadata      = std::move(constructed.model_metadata);
            load.cuda_sync_mode = device.sync_mode();
            sampling_defaults   = nemochonk->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<NemoChonkScoringCore>(*nemochonk, device);
            } else {
                core = std::make_unique<NemoChonkCore>(*nemochonk, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::MuseGlimmer) {
            auto constructed        = runtime::construct_muse_glimmer(options, device);
            options                 = std::move(constructed.options);
            muse                    = std::move(constructed.instance);
            load                    = std::move(constructed.load);
            model_metadata          = std::move(constructed.model_metadata);
            load.cuda_sync_mode     = device.sync_mode();
            sampling_defaults       = muse->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<MuseScoringCore>(*muse, device);
            } else {
                core = std::make_unique<MuseCore>(*muse, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::Inkling2Loop) {
            auto constructed        = runtime::construct_inkling2(options, device);
            options                 = std::move(constructed.options);
            inkling                 = std::move(constructed.instance);
            load                    = std::move(constructed.load);
            model_metadata          = std::move(constructed.model_metadata);
            load.cuda_sync_mode     = device.sync_mode();
            load.temporary_switches = temporary_switches::describe(temporary_switches::Scope::Inkling2);
            sampling_defaults       = inkling->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<Inkling2ScoringCore>(*inkling, device);
            } else {
                core = std::make_unique<Inkling2Core>(*inkling, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::Qwen4Exp) {
            auto constructed  = runtime::construct_qwen4_exp(options, device);
            options           = std::move(constructed.options);
            qwen4             = std::move(constructed.instance);
            load              = std::move(constructed.load);
            model_metadata    = std::move(constructed.model_metadata);
            load.cuda_sync_mode = device.sync_mode();
            load.temporary_switches = temporary_switches::describe(temporary_switches::Scope::Qwen4Exp);
            sampling_defaults = qwen4->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<Qwen4ExpScoringCore>(*qwen4, device);
            } else {
                core = std::make_unique<Qwen4ExpCore>(*qwen4, device, options);
            }
            finalize_phase.complete();
            return;
        }
        const bool tree_auto_requested = options.speculative.draft_tree_auto;
        auto constructed               = runtime::construct_model(options, device);
        active                         = std::move(constructed.instance);
        load                           = std::move(constructed.load);
        model_metadata                 = std::move(constructed.model_metadata);
        load.cuda_sync_mode            = device.sync_mode();
        load.temporary_switches        = temporary_switches::describe(temporary_switches::Scope::Qwen3_5);
        if (tree_auto_requested && !options.speculative.draft_tree_auto) {
            runtime::publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Warning,
                "automatic tree verification does not run here (an artifact whose GDN input "
                "projections are not single FP8, NVFP4 or Q8 parents, fixed speculation, MTP without "
                "sampled-mtp-drafts or beside adaptive-mtp's draft lengths, or --draft-tokens "
                "auto's adaptive-dflash widths, which verify chains faster); rounds verify chains");
        }
        sampling_defaults = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            core = std::make_unique<GenerationCore>(*active, device, options);
        }
        finalize_phase.complete();
    }

    // Options are checked before the artifact is opened; defaults that depend on the model (the
    // hybrid prefix cache's, --spec auto's drafter) need the artifact's architecture and drafters, read
    // once here. An unreadable artifact is reported by the (Qwen3.5) model construction, after option
    // validation.
    EngineOptions normalize(EngineOptions engine_options) {
        return normalize_options(std::move(engine_options), architecture);
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        const bool persists = persists_prefix_cache();
        stop();
        // Joins the generation core's orderly stop, which saves the Host tier before dropping it.
        core.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
        if (persists) { report_prefix_cache_save(); }
    }

    void stop() noexcept {
        if (stop_requested.exchange(true)) { return; }
        if (persists_prefix_cache()) {
            runtime::publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info, "saving the prefix cache to %s",
                options.context_cache.hybrid.persistent_file.string().c_str());
        }
        std::visit(
            [](auto& state) {
                using CoreState = std::remove_cvref_t<decltype(state)>;
                if constexpr (!std::is_same_v<CoreState, std::monostate>) { state->stop(); }
            },
            core);
    }

    [[nodiscard]] bool persists_prefix_cache() const noexcept {
        return (std::holds_alternative<std::unique_ptr<GenerationCore>>(core) ||
                std::holds_alternative<std::unique_ptr<Qwen4ExpCore>>(core) ||
                std::holds_alternative<std::unique_ptr<Inkling2Core>>(core)) &&
               options.context_cache.enabled &&
               !options.context_cache.hybrid.persistent_file.empty();
    }

    void report_prefix_cache_save() const noexcept {
        try {
            if (inkling) {
                report_prefix_cache_save(inkling->program->prefix_shutdown_save());
            } else if (nemochonk) {
                // NemoChonk has no persisted prefix cache.
            } else if (qwen4) {
                report_prefix_cache_save(qwen4->program->prefix_shutdown_save());
            } else {
                report_prefix_cache_save(active->program->hybrid_shutdown_save());
            }
        } catch (const std::exception& error) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", error.what());
        } catch (...) {}
    }

    // Either model's shutdown-save result (the same fields).
    template <class Result>
    void report_prefix_cache_save(const std::optional<Result>& result) const {
        if (!result) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: the Engine did not stop cleanly");
            return;
        }
        const Result& saved = *result;
        if (saved.ok) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                        "prefix cache saved: %llu blocks, %llu snapshots, "
                                        "%.1f MiB in %.1f s",
                                        static_cast<unsigned long long>(saved.blocks),
                                        static_cast<unsigned long long>(saved.snapshots),
                                        static_cast<double>(saved.bytes) / 1048576.0, saved.seconds);
        } else {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", saved.message.c_str());
        }
    }

    template <class F>
    decltype(auto) with_frontend(F&& f) const {
        if (muse != nullptr) { return std::forward<F>(f)(muse->frontend); }
        if (inkling != nullptr) { return std::forward<F>(f)(inkling->frontend); }
        if (nemochonk != nullptr) { return std::forward<F>(f)(nemochonk->frontend); }
        return std::forward<F>(f)(qwen4 != nullptr ? qwen4->frontend : active->frontend);
    }

    [[nodiscard]] std::uint32_t capacity() const {
        if (muse != nullptr) { return muse->capacity; }
        if (inkling != nullptr) { return inkling->capacity; }
        if (nemochonk != nullptr) { return nemochonk->capacity; }
        return qwen4 != nullptr ? qwen4->capacity : active->capacity;
    }

    models::Architecture architecture = models::Architecture::Qwen3_5; // set by normalize
    EngineOptions options;
    DeviceContext device;
    std::unique_ptr<runtime::ModelInstance> active;
    std::unique_ptr<runtime::Qwen4ExpInstance> qwen4;
    std::unique_ptr<runtime::Inkling2Instance> inkling;
    std::unique_ptr<runtime::MuseGlimmerInstance> muse;
    std::unique_ptr<runtime::NemoChonkInstance> nemochonk;
    LoadSummary load;
    ModelMetadata model_metadata;
    ModelSamplingDefaults sampling_defaults;
    Core core;
    std::atomic<bool> stop_requested{false};
    std::mutex vram_mutex;
    std::unique_ptr<VramBudgetSource> vram_source;
};

class EngineHost::Impl {};

EngineHost::EngineHost() : impl_(std::make_shared<Impl>()) {}
EngineHost::~EngineHost()                                = default;
EngineHost::EngineHost(EngineHost&&) noexcept            = default;
EngineHost& EngineHost::operator=(EngineHost&&) noexcept = default;

void EngineHost::release() noexcept {}
std::uint64_t EngineHost::kept_bytes() const noexcept { return 0; }

namespace {
void prepare_process(const EngineOptions& options) {
    if (const auto refused = exempt_process_from_power_throttling()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                    "Windows refused the power-throttling exemption (error %lu)", *refused);
    }
    if (const auto io = raise_low_io_priority()) {
        if (io->after >= kIoPriorityNormal) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                        "raised I/O priority (%d -> %d)", io->before, io->after);
        }
    }
    if (host_is_wsl()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                    "running under WSL2: --ram-free-mib (%llu MiB) is inside the VM",
                                    static_cast<unsigned long long>(options.ram_free_bytes >> 20));
    }
}
} // namespace

Engine::Engine(EngineOptions options) {
    prepare_process(options);
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::Engine(EngineOptions options, EngineHost& host) {
    if (!host.impl_) { throw std::logic_error("EngineHost is moved from"); }
    prepare_process(options);
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

EnginePlan Engine::plan(EngineOptions engine_options) {
    models::Architecture architecture = models::Architecture::Qwen3_5;
    EngineOptions options             = normalize_options(std::move(engine_options), architecture);
    DeviceContext device              = initialize_device(options);
    EnginePlan plan;
    if (architecture == models::Architecture::MuseGlimmer) {
        (void)runtime::construct_muse_glimmer(options, device, &plan);
        return plan;
    }
    if (architecture == models::Architecture::NemoChonk) {
        (void)runtime::construct_nemochonk(options, device, &plan);
        return plan;
    }
    if (architecture == models::Architecture::Inkling2Loop) {
        (void)runtime::construct_inkling2(options, device, &plan);
        return plan;
    }
    if (architecture == models::Architecture::Qwen4Exp) {
        (void)runtime::construct_qwen4_exp(options, device, &plan);
        return plan;
    }
    (void)runtime::construct_model(options, device, &plan);
    return plan;
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) {
        auto prepared      = frontend.prepare(std::move(input), control);
        PromptSummary info = prepared.summary();
        const SamplingMode sampling_mode =
            info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
        if (info.prompt_tokens > impl_->capacity()) {
            throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
        }
        const PromptPreparationStats preparation = prepared.preparation_stats();
        return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode,
                                                                     std::move(prepared)));
    });
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->capacity()) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(),
                                                .max_context   = impl_->capacity()});
    }
    return impl_->with_frontend([&](const auto& frontend) {
        auto prepared      = frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
        PromptSummary info = prepared.summary();
        if (info.prompt_tokens > impl_->capacity()) {
            throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
        }
        const PromptPreparationStats preparation = prepared.preparation_stats();
        return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
            info, preparation, SamplingMode::Thinking, std::move(prepared)));
    });
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.tokenize_text(text); });
}

std::string Engine::detokenize(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.detokenize(token_ids); });
}

std::string Engine::detokenize_bytes(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) {
        if constexpr (requires { frontend.detokenize_bytes(token_ids); }) {
            return frontend.detokenize_bytes(token_ids);
        } else {
            return frontend.detokenize(token_ids);
        }
    });
}

ChatTokens Engine::tokenize_chat(PromptInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.tokenize_chat(std::move(input)); });
}

ScoreResult Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                 ScoreOptions options) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    const std::size_t positions = tokens.size() - first_target;
    if (options.top_k > kMaximumScoreTopTokens ||
        options.candidates_per_position > kMaximumScoreTopTokens) {
        throw std::invalid_argument("score_tokens top_k and candidates_per_position must be in "
                                    "[0,kMaximumScoreTopTokens]");
    }
    if (options.candidates.size() != positions * options.candidates_per_position) {
        throw std::invalid_argument(
            "score_tokens needs candidates_per_position candidates for every scored position");
    }
    if (options.logits_positions.size() > kMaximumScoreLogitPositions ||
        !std::ranges::is_sorted(options.logits_positions, std::ranges::less_equal{}) ||
        (!options.logits_positions.empty() && options.logits_positions.back() >= positions)) {
        throw std::invalid_argument("score_tokens logits_positions must be strictly ascending scored positions, at "
                                    "most kMaximumScoreLogitPositions");
    }
    if (options.prompt_hidden_states && impl_->options.lossless) {
        throw std::invalid_argument("score_tokens prompt_hidden_states is not offered on the lossless route");
    }
    const bool hidden_states = options.prompt_hidden_states;
    const bool argmax_only   = options.argmax_only;
    bool argmax_by_top_k     = false;
    if (argmax_only) {
        if (options.top_k != 0 || options.candidates_per_position != 0 || !options.logits_positions.empty() ||
            hidden_states) {
            throw std::invalid_argument("score_tokens argmax_only excludes top_k, candidates, logits_positions and "
                                        "prompt_hidden_states");
        }
        if (!std::holds_alternative<std::unique_ptr<Impl::Inkling2ScoringCore>>(impl_->core)) {
            options.argmax_only = false;
            options.top_k       = 1;
            argmax_by_top_k     = true;
        }
    }
    const std::size_t logit_rows       = options.logits_positions.size();
    const std::size_t top_values       = positions * options.top_k;
    const std::size_t candidate_values = options.candidates.size();
    PreparedPrompt prompt              = prepare_tokens(std::move(tokens), false);
    ScoreResult result                 = std::visit(
        [&](auto& core) -> ScoreResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (Impl::kScoring<CoreState>) {
                return core->score(Impl::take_prompt<CoreState>(prompt.impl_->value), first_target,
                                   std::move(options));
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.logprobs.size() != (argmax_only && !argmax_by_top_k ? 0 : positions) ||
        result.top_ids.size() != (argmax_only ? positions : top_values) || result.top_logprobs.size() != top_values ||
        result.candidate_logprobs.size() != candidate_values ||
        (logit_rows == 0 ? !result.logits.empty() : result.logits.empty() || result.logits.size() % logit_rows != 0) ||
        result.hidden_states.empty() == hidden_states ||
        (hidden_states && (result.hidden_state_layers == 0 || result.hidden_states.size() % result.hidden_state_layers != 0))) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    if (argmax_by_top_k) {
        result.logprobs.clear();
        result.top_logprobs.clear();
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend(
        [&](const auto& frontend) { return frontend.count_tokens(std::move(input), control); });
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options),
        impl_->architecture == models::Architecture::MuseGlimmer);
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;
    if (runtime::dry_active(resolved_sampling) && !impl_->qwen4) {
        throw std::invalid_argument("DRY sampling requires a Qwen4Exp model");
    }
    const auto in_domain = [&](TokenId id) {
        return id >= 0 && static_cast<std::uint64_t>(id) < impl_->model_metadata.vocab_size;
    };
    for (const TokenId id : resolved_options.execution.readout_tokens) {
        if (!in_domain(id)) {
            throw std::invalid_argument("readout token is outside the tokenizer domain");
        }
    }
    for (const auto& step : resolved_options.execution.constraint.steps) {
        if (!std::ranges::all_of(step, in_domain)) {
            throw std::invalid_argument("constraint token is outside the tokenizer domain");
        }
    }
    if (!resolved_options.execution.constraint.empty()) {
        resolved_options.execution.thinking.end_turn_in_thinking = true;
    }

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = prompt_summary.prompt_tokens,
                                                .max_context   = impl_->options.max_context});
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        // Answered here without the core, but only by an Engine that would accept the request: after stop() or a
        // failure a zero-token request is refused as Unavailable like any other.
        if (!is_available()) { throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable"); }
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }

            // Answered on submit: no queue, so no admission to wait for.
            void await_admission(const CancellationView&) const noexcept {}
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (Impl::kScoring<CoreState>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                auto submission =
                    core->submit(Impl::take_prompt<CoreState>(prompt.impl_->value), prompt_summary, prepare_seconds,
                                 std::move(resolved_options), consumer_mode, std::move(observation),
                                 pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

void Engine::prefill_next_turn(PromptInput conversation) noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [&](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate> && !Impl::kScoring<CoreState>) {
                if (core != nullptr) { core->prefill_next_turn(std::move(conversation)); }
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

ModelMetadata Engine::model_metadata() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->model_metadata;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

DeviceMemoryReading Engine::device_memory() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::lock_guard lock(impl_->vram_mutex);
    if (cudaSetDevice(impl_->options.device) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    if (impl_->vram_source == nullptr) {
        impl_->vram_source = open_vram_budget_source(impl_->options.device, impl_->options.vram_past_budget);
    }
    const VramSnapshot reading = impl_->vram_source->query();
    DeviceMemoryReading out;
    out.total_bytes = reading.device_total;
    out.free_bytes  = reading.device_free;
    if (reading.has_local_usage) { out.process_bytes = reading.local_usage; }
    if (reading.shared_system != 0) { out.process_pinned_bytes = reading.nonlocal_usage; }
    return out;
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) { return frontend.media_cache_summary(); });
}

ChatTemplateRoleSupport Engine::chat_template_role_support() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) { return frontend.chat_template_role_support(); });
}

VisionImageBudget Engine::vision_image_budget() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) {
        if constexpr (requires { frontend.vision_image_budget(); }) {
            return frontend.vision_image_budget();
        } else {
            return VisionImageBudget{};
        }
    });
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

RequestMonitor Engine::request_monitor() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RequestMonitor {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->request_monitor(); }) {
                return core->request_monitor();
            } else {
                return {};
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

bool Engine::has_failed() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else if constexpr (requires { core->has_failed(); }) {
                return core != nullptr && core->has_failed();
            } else {
                return false; // a causal scoring core fails its call instead
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

void Engine::reset_execution_maxima() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            if constexpr (requires { core->reset_execution_maxima(); }) {
                core->reset_execution_maxima();
            }
        },
        impl_->core);
}

void Engine::stop() noexcept {
    if (impl_ != nullptr) { impl_->stop(); }
}

} // namespace infernix
