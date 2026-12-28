#include "runtime/engine/hy4_flash_instance.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "models/hy4_flash/dfly/checkpoint.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/dfly/costs.h"
#include "models/hy4_flash/dfly/drafter.h"
#include "models/hy4_flash/execution/engram.h"
#include "models/hy4_flash/load.h"
#include "models/registry.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

namespace hy4 = models::hy4_flash;

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("Hy4.1 Flash: ") + what); }
}

constexpr const char* kUnifiedMemoryOnly  = "Hy4.1 Flash: the model runs on a unified-memory machine only";
constexpr std::uint32_t kPendingTimeoutMs = 600000;
constexpr std::uint32_t kConversations    = 3;  // two clients at work beside a long conversation that rests
constexpr std::uint32_t kCheckpoints      = 16; // of each

hy4::Frontend make_frontend(const hy4::Model& model, const EngineOptions& options) {
    hy4::FrontendResources resources;
    resources.tokenizer_json         = model.resource("tokenizer.json");
    resources.tokenizer_config_json  = model.resource("tokenizer_config.json");
    resources.generation_config_json = model.resource("generation_config.json");
    hy4::parse_resources(resources, static_cast<std::uint32_t>(model.config().vocab_size));
    return {resources, hy4::FrontendOptions{.max_context             = options.max_context,
                                            .thinking_budget_message = options.thinking_budget_message,
                                            .grammar_cache_bytes     = options.grammar_cache_bytes}};
}

std::filesystem::path drafter_beside(const std::filesystem::path& artifact) { return artifact.string() + ".dfly"; }

// On when the drafter lies beside the model (<artifact>.dfly) or --spec dflash2 --draft-model names it; --spec off turns
// it off. The shared option parser refuses --draft-model without --spec before this runs.
// --draft-tokens N fixes the drafts of a round; otherwise each request learns how many pay.
SpeculativeOptions drafting_options(const SpeculativeOptions& asked, const std::filesystem::path& artifact) {
    const bool named = asked.backend != SpeculativeBackend::None;
    refuse(named && asked.backend != SpeculativeBackend::DFlash2, "the drafter is DFly2.1 (--spec dflash2 or auto)");
    refuse(asked.backend_off && !asked.draft_model.empty(), "--draft-model has no use with --spec off");
    refuse(asked.ngram_draft_tokens != 0 || asked.ngram_draft_tokens_auto, "there are no n-gram drafts (--ngram-draft-tokens)");
    refuse(asked.ngram_archive_bytes != 0, "there is no n-gram archive (--ngram-archive-mib)");
    SpeculativeOptions off;
    off.backend_off = asked.backend_off;
    if (asked.backend_off) { return off; }
    std::filesystem::path file = asked.draft_model.empty() ? drafter_beside(artifact) : asked.draft_model;
    if (!std::filesystem::exists(file)) {
        refuse(named || !asked.draft_model.empty(),
               ("the drafter's file is missing (--draft-model, default <artifact>.dfly): " + file.string()).c_str());
        return off;
    }
    refuse(asked.draft_min_p.has_value(), "the drafter has no --spec-min-p");
    refuse(asked.draft_tree_auto || std::ranges::any_of(asked.draft_tree_nodes, [](std::uint32_t n) { return n != 0; }),
           "there are no draft trees (--draft-tree-nodes)");
    constexpr auto kMost = static_cast<std::uint32_t>(hy4::dfly::kMaxDrafts);
    refuse(asked.draft_tokens > kMost, "a round drafts at most 7 tokens (--draft-tokens)");
    SpeculativeOptions out;
    out.backend           = SpeculativeBackend::DFlash2;
    out.draft_model       = std::move(file);
    out.draft_tokens_auto = asked.draft_tokens_auto || asked.draft_tokens == 0;
    out.draft_tokens      = out.draft_tokens_auto ? kMost : asked.draft_tokens;
    return out;
}

// Every window is read once, from an empty state, without a drafter: one beside the model is left alone.
void score_only(EngineOptions& options) {
    const auto& spec  = options.speculative;
    const auto& cache = options.context_cache.hybrid;
    refuse(spec.backend != SpeculativeBackend::None || spec.backend_auto || !spec.draft_model.empty() || spec.draft_tokens != 0 ||
               spec.draft_tokens_auto || spec.draft_min_p || spec.draft_tree_auto ||
               std::ranges::any_of(spec.draft_tree_nodes, [](std::uint32_t n) { return n != 0; }) || spec.ngram_draft_tokens != 0 ||
               spec.ngram_draft_tokens_auto || spec.ngram_archive_bytes != 0,
           "scoring drafts nothing");
    refuse(options.kv_capacity.mode == KvCapacityMode::Explicit && options.kv_capacity.explicit_tokens > options.max_context,
           "scoring keeps no conversations, so its state holds one window (--kv-capacity)");
    refuse(cache.device_snapshot_slots.value_or(0) != 0 || !cache.persistent_file.empty(), "scoring has no prefix cache");
    options.speculative             = {};
    options.speculative.backend_off = true;
    options.context_cache.enabled   = false;
    options.kv_capacity             = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.max_pending_requests    = 1;
}

} // namespace

EngineOptions normalize_hy4_flash_options(EngineOptions options) {
    refuse(options.lossless || options.reference, "there is no lossless route");
    refuse(options.logits_dtype != LogitsDtype::FP32, "the logits are FP32 (--logits-dtype)");
    refuse(options.enable_vision, "the model reads text only");
    refuse(options.kv_cache != KvCacheStorage::BFloat16 || options.kv_window_cache.has_value(), "the latent cache is BF16");
    // What would change the replies is refused, not left out in silence. Settings of parts this model does not have, such as
    // the expert cache, have nothing to act on.
    refuse(!options.lora_path.empty() || !options.ablate_sidecar_path.empty(), "there are no adapters");
    refuse(!options.chat_template_path.empty(), "the chat format is built in (--chat-template)");
    refuse(options.rope_yarn_factor != 1.0F, "there is no YaRN scaling");
    refuse(options.ban_cjk, "there is no script ban (--ban-cjk)");
    refuse(options.original_int8_prefill_kernel || options.original_nvfp4_prefill_kernel,
           "there is one prompt kernel (--use-original-int8-prefill-kernel, --use-original-nvfp4-prefill-kernel)");
    refuse(options.expert_a4_activations || options.expert_a16_activations || options.a8_activations || options.q8_weights ||
               options.w4_weights,
           "the artifact fixes the weights' and activations' formats");
    const bool scoring = options.purpose == EnginePurpose::CausalScoring;
    if (scoring) { score_only(options); }
    options.speculative = drafting_options(options.speculative, options.artifact_path);
    // One lane whatever was asked for (the server's default is 4). A waiting request then waits for whole replies,
    // which take minutes, so the common 30 s limit would turn the queue into a refusal.
    options.max_concurrency = 1;
    options.decode_share    = 0.0;
    if (!options.pending_timeout_explicit && options.pending_timeout_ms == EngineOptions{}.pending_timeout_ms) {
        options.pending_timeout_ms = kPendingTimeoutMs;
    }
    options.use_cuda_graph  = false;
    if (options.prefill_chunk == 0) { options.prefill_chunk = hy4::ProgramOptions{}.prefill_chunk; }
    // The prefix cache: whole conversations, each a state of max_context tokens with its checkpoints, all in the
    // memory plan. --kv-capacity counts their tokens. What upstream's caches add to that does not exist here.
    auto& cache = options.context_cache;
    refuse(!cache.hybrid.persistent_file.empty(), "kept conversations are not saved to a file (--prefix-cache-file)");
    refuse(options.max_context == 0, "the context needs at least one token (--max-context)");
    const bool automatic = options.kv_capacity.mode == KvCapacityMode::Automatic;
    const std::uint32_t conversations =
        automatic ? (cache.enabled ? kConversations : 1U)
                  : std::max<std::uint32_t>(1, options.kv_capacity.explicit_tokens / options.max_context);
    refuse(conversations > 64, "at most 64 conversations are kept (--kv-capacity / --max-context)");
    refuse(std::uint64_t{conversations} * options.max_context > std::numeric_limits<std::uint32_t>::max(),
           "the kept conversations hold more tokens than can be counted (--max-context)");
    options.kv_capacity                = KvCapacityPolicy::explicit_capacity(conversations * options.max_context);
    cache.hybrid.device_snapshot_slots = cache.enabled ? cache.hybrid.device_snapshot_slots.value_or(kCheckpoints) : 0U;
    cache.host_capacity_bytes            = 0U;
    cache.hybrid.queue_holds             = false;
    cache.hybrid.tool_call_hold          = std::chrono::seconds(0);
    cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds(0);
    if (options.ngram_volume_path.empty()) {
        options.ngram_volume_path = options.artifact_path.string() + ".ngram";
    }
    return options;
}

Hy4FlashInstance::Hy4FlashInstance(std::unique_ptr<hy4::Model> source, hy4::Frontend front, const EngineOptions& options)
    : model(std::move(source)), parameters(*model), frontend(std::move(front)), capacity(options.max_context) {}

ConstructedHy4Flash construct_hy4_flash(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned) {
    const auto start            = std::chrono::steady_clock::now();
    const EngineOptions options = normalize_hy4_flash_options(requested);
    const artifact::Reader reader(options.artifact_path);
    auto plan = hy4::plan_load(reader);
    refuse(!std::filesystem::exists(options.ngram_volume_path),
           "the Engram volume is missing (--ngram-volume, default <artifact>.ngram)");
    const hy4::ProgramOptions program_options{.max_context   = options.max_context,
                                              .prefill_chunk = options.prefill_chunk,
                                              .engram_volume = options.ngram_volume_path,
                                              .conversations = options.kv_capacity.explicit_tokens / options.max_context,
                                              .checkpoints   = *options.context_cache.hybrid.device_snapshot_slots};
    auto memory = hy4::plan_memory(plan, program_options);
    const bool scoring = options.purpose == EnginePurpose::CausalScoring;
    memory.execution += hy4::EngineProgram::own_bytes(plan.config(), scoring);
    std::unique_ptr<artifact::Reader> companion;
    hy4::Drafting drafting;
    if (options.speculative.backend != SpeculativeBackend::None) {
        companion = std::make_unique<artifact::Reader>(options.speculative.draft_model);
        hy4::dfly::require_same_checkpoint(reader.directory(), companion->directory(), options.speculative.draft_model.string());
        const auto drafter       = hy4::dfly::plan_companion(*companion, plan.config());
        drafting.costs           = hy4::dfly::round_costs(plan.matrices(), drafter.matrices); // refuses formats nobody has timed
        memory.drafter_weights   = drafter.device_bytes;
        memory.drafter_workspace = hy4::dfly::Drafter::device_bytes(plan.config());
    }
    const HostMemorySnapshot host = host_memory_snapshot(); // the machine's or the container's, whichever is less
    const std::uint64_t before    = available_host_memory_bytes();
    const std::string name(models::architecture_name(models::Architecture::Hy4Flash));
    if (planned != nullptr) {
        plan_readings(*planned, device.props.name, open_vram_budget_source(device.device, options.vram_past_budget)->query(),
                      host, options);
        planned->architecture                   = name;
        planned->max_context                    = options.max_context;
        const EnginePlanVram parts              = hy4::planned_vram(memory);
        planned->vram.weights_bytes             = parts.weights_bytes;
        planned->vram.kv_bytes                  = parts.kv_bytes;
        planned->vram.kv_tokens                 = options.kv_capacity.explicit_tokens;
        planned->vram.workspace_bytes           = parts.workspace_bytes;
        planned->vram.minimum_reservation_bytes = parts.minimum_reservation_bytes;
        planned->vram.planned_bytes             = parts.planned_bytes;
        planned->ram.ngram_bytes                = memory.host;
        plan_ram_totals(*planned, memory.host);
        const auto needed        = memory.total() + options.ram_free_bytes;
        planned->vram.left_bytes = host.available_physical > needed ? host.available_physical - needed : 0;
        if (!device.props.integrated) { plan_refuse(*planned, kUnifiedMemoryOnly); }
        try {
            memory.require_fits(host.available_physical, options.ram_free_bytes);
        } catch (const std::runtime_error& error) { plan_refuse(*planned, error.what()); }
        return {nullptr, {}, {}, options};
    }
    if (!device.props.integrated) { throw std::invalid_argument(kUnifiedMemoryOnly); }
    // Before the weights: a wrong volume should not cost a whole load first.
    hy4::execution::EngramStage::check_volume(plan.config(), options.ngram_volume_path);
    if (scoring) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4.1 Flash scores windows of up to %u tokens, read in passes of %u", options.max_context, options.prefill_chunk);
    } else {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4.1 Flash answers one request at a time: up to %u more wait their turn for at most %u s, "
                           "and the last %u conversations of up to %u tokens are kept with %u checkpoints each (%.2f GiB)",
                           options.max_pending_requests, options.pending_timeout_ms / 1000, program_options.conversations,
                           options.max_context, program_options.checkpoints, static_cast<double>(memory.state) / 1073741824.0);
    }
    if (companion) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "Hy4.1 Flash drafting is on, with %s",
                           options.speculative.draft_model.string().c_str());
    } else if (!scoring) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "Hy4.1 Flash drafting is off: %s",
                           options.speculative.backend_off ? "--spec off"
                                                           : ("no drafter at " + drafter_beside(options.artifact_path).string()).c_str());
    }
    memory.require_fits(host.available_physical, options.ram_free_bytes);

    auto model    = hy4::materialize_model(std::move(plan), device, &options.startup_observer);
    auto frontend = make_frontend(*model, options);
    auto instance = std::make_unique<Hy4FlashInstance>(std::move(model), std::move(frontend), options);
    if (companion) {
        drafting.weights = hy4::dfly::load_companion(*companion, instance->model->config(), device);
        drafting.fixed   = options.speculative.draft_tokens_auto ? 0 : static_cast<std::int32_t>(options.speculative.draft_tokens);
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4.1 Flash drafts %s%u tokens a round with DFly2.1 (%.2f GiB); the replies are the undrafted ones",
                           drafting.fixed == 0 ? "up to " : "", options.speculative.draft_tokens,
                           static_cast<double>(memory.drafter_weights + memory.drafter_workspace) / 1073741824.0);
    }
    instance->program =
        std::make_unique<hy4::EngineProgram>(instance->parameters, device, program_options, memory, std::move(drafting), scoring);
    instance->program->warm();
    instance->program->set_notice([observer = options.diagnostic_observer](const std::string& text) {
        publish_diagnostic(observer, DiagnosticLevel::Info, "%s", text.c_str());
    });
    // The plan counts what is allocated; drivers and page tables take more, so what is really left decides.
    // Taken: the machine's memory before and after, never a container's limit, which counts only part of it.
    const std::uint64_t left  = host_memory_snapshot().available_physical;
    const std::uint64_t after = available_host_memory_bytes();
    const auto gib           = [](std::uint64_t bytes) { return static_cast<double>(bytes) / 1073741824.0; };
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "Hy4.1 Flash is warm: %.2f GiB of memory taken where %.2f were planned, %.2f GiB left",
                       gib(before > after ? before - after : 0), gib(memory.total()), gib(left));
    if (left < options.ram_free_bytes) {
        throw std::runtime_error("Hy4.1 Flash leaves too little memory: " + std::to_string(left >> 20) + " MiB are left of the " +
                                 std::to_string(options.ram_free_bytes >> 20) + " MiB that stay free (--ram-free-mib)");
    }
    KvCapacityResolution& capacity             = instance->kv_capacity_resolution;
    capacity.mode                              = KvCapacityMode::Explicit;
    capacity.main_page_groups                  = 1;
    capacity.maximum_main_page_groups          = 1;
    capacity.resolved_tokens                   = options.kv_capacity.explicit_tokens;
    capacity.minimum_runtime_reservation_bytes = memory.reservation();
    capacity.runtime_reservation_bytes         = memory.reservation();

    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture         = name;
    summary.model_name           = instance->model->name();
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.weight_formats       = {"nvfp4 experts", "fp8_e4m3fn_row_bf16", "bf16"};
    summary.fast_paths_disabled  = !options.fast_paths;
    ModelMetadata metadata;
    metadata.model_id       = instance->model->name();
    metadata.vocab_size     = instance->model->config().vocab_size;
    metadata.embedding_size = hy4::kHidden;
    metadata.native_context = instance->model->config().max_position_embeddings;
    metadata.weights_id     = "hy4_flash";
    metadata.weight_bytes   = stats.h2d_bytes;
    return {std::move(instance), std::move(summary), std::move(metadata), options};
}

} // namespace infernix::runtime
