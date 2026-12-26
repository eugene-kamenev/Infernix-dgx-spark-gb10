#include "runtime/engine/nemochonk_instance.h"

#include "core/cuda_vmm.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/nemochonk/execution/expert_cache.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/program/fast_paths.h"
#include "models/nemochonk/program/vmm_kv_pool.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::runtime {
namespace {

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("NemoChonk: ") + what); }
}

std::vector<std::filesystem::path> dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                             const artifact::Directory& target_dir) {
    std::vector<std::filesystem::path> out;
    const auto parent =
        artifact_path.parent_path().empty() ? std::filesystem::path(".") : artifact_path.parent_path();
    std::error_code ec;
    if (!std::filesystem::is_directory(parent, ec) || ec) { return out; }
    models::nemochonk::Config target_cfg;
    try {
        target_cfg = models::nemochonk::parse_config(target_dir, {});
    } catch (...) {
        return out;
    }
    std::filesystem::directory_iterator it(parent, ec);
    if (ec) { return out; }
    for (const std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) { return {}; }
        std::error_code file_ec;
        if (!it->is_regular_file(file_ec) || file_ec) { continue; }
        const auto ext = it->path().extension();
        if (ext != ".infernix" && ext != ".ninfer") { continue; }
        if (it->path() == artifact_path) { continue; }
        bool is_companion = false;
        try {
            const artifact::Reader candidate(it->path());
            is_companion = models::nemochonk::dflash2_companion_of(candidate.directory(), target_cfg.text);
        } catch (...) {}
        if (is_companion) { out.push_back(it->path()); }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::uint64_t parse_discrete_prefix_cache_reserve_bytes(bool enabled) noexcept {
    if (!enabled) { return 0ULL; }
    constexpr std::uint64_t kDefaultDiscreteMib = 1536ULL;
    const char* s = std::getenv("INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB");
    if (s == nullptr || s[0] < '0' || s[0] > '9') { return kDefaultDiscreteMib << 20; }
    errno                        = 0;
    char* end                    = nullptr;
    const unsigned long long mib = std::strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || mib > (1ULL << 20)) {
        return kDefaultDiscreteMib << 20;
    }
    return static_cast<std::uint64_t>(mib) << 20;
}

} // namespace

bool artifact_is_nemochonk(const artifact::Reader& reader) { return models::nemochonk::is_nemochonk(reader); }

EngineOptions normalize_nemochonk_options(EngineOptions options) {
    if (options.ban_cjk) {
        throw std::invalid_argument("--ban-cjk applies to Qwen4Exp artifacts only; NemoChonk's sampler has no such mask");
    }
    if (options.purpose == EnginePurpose::CausalScoring) {
        options.max_concurrency       = 1;
        options.max_pending_requests  = 1;
        options.kv_capacity           = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative           = {};
        options.enable_vision         = false;
        options.use_cuda_graph        = false;
        options.context_cache.enabled = false;
    }
    const bool ok_backend = options.speculative.backend == SpeculativeBackend::None ||
                            options.speculative.backend == SpeculativeBackend::Mtp ||
                            options.speculative.backend == SpeculativeBackend::DFlash2;
    refuse(!ok_backend, "only MTP (--spec mtp) and DFlash2 (--spec dflash2 --draft-model FILE) "
                        "speculative drafting are supported");
    if (!options.speculative.draft_model.empty() && options.speculative.backend_auto) {
        options.speculative.backend_auto = false;
        options.speculative.backend      = SpeculativeBackend::DFlash2;
    }
    refuse(!options.speculative.draft_model.empty() &&
               options.speculative.backend != SpeculativeBackend::DFlash2,
           "--draft-model requires --spec dflash2 or --spec auto");
    if (options.speculative.draft_min_p.has_value()) {
        const float mp = *options.speculative.draft_min_p;
        refuse(!std::isfinite(mp) || mp < 0.0F || mp > 1.0F,
               "--spec-min-p must be finite and in [0, 1]");
    }
    refuse(options.reference && (!options.lossless || options.purpose != EnginePurpose::CausalScoring),
           "the design reference (--reference) is the lossless route's causal scoring");
    refuse(options.lossless && (options.fast_paths || !options.fast_path_candidates.empty()),
           "the lossless route runs no fast path: disable fast paths");
    refuse(options.lossless && options.purpose == EnginePurpose::CausalScoring &&
               options.prefill_chunk != 0 && options.prefill_chunk < options.max_context,
           "the lossless route scores each window in one call: --prefill-chunk must cover --max-context");
    refuse(options.lossless && (options.enable_vision ||
                                options.speculative.backend != SpeculativeBackend::None ||
                                options.speculative.ngram_draft_tokens != 0 ||
                                !options.speculative.draft_model.empty()),
           "the lossless route takes text without speculation or the vision tower");
    refuse(options.lossless && options.purpose == EnginePurpose::Generation &&
               options.kv_cache != KvCacheStorage::BFloat16,
           "lossless generation takes bf16 KV");
    if (options.lossless) { options.use_cuda_graph = false; }
    if (options.prefill_chunk == 0) {
        options.prefill_chunk = options.lossless ? options.max_context : 4096U;
    }
    if (options.max_concurrency == 0) { options.max_concurrency = 1; }
    // Serving consumers (metrics.cpp, request_log.cpp, operational_log.cpp) read both fields
    // unconditionally. NemoChonk keeps its block-paged prefix snapshots in device memory (up to
    // kMaxPrefixEntries snapshots, 0 host RAM).
    options.context_cache.host_capacity_bytes = 0U;
    options.context_cache.hybrid.device_snapshot_slots =
        options.context_cache.enabled
            ? static_cast<std::uint32_t>(models::nemochonk::kMaxPrefixEntries)
            : 0U;
    return options;
}

NemoChonkInstance::NemoChonkInstance(std::unique_ptr<models::nemochonk::Model> source,
                                     const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      frontend(model->resources(),
               models::nemochonk::FrontendOptions{
                   .max_context              = options.max_context,
                   .thinking_budget_message  = options.thinking_budget_message,
                   .vision                   = options.enable_vision ? model->config().vision : std::nullopt,
                   .vision_max_merged_tokens = [&]() -> std::uint32_t {
                       if (!options.enable_vision || !model->config().vision.has_value()) { return 0; }
                       const auto& vc        = *model->config().vision;
                       const std::uint32_t m = vc.max_image_size / (vc.patch_size * vc.spatial_merge_size);
                       const std::uint32_t native_max = m * m;
                      return options.vision_max_merged_tokens > 0
                                 ? std::min(options.vision_max_merged_tokens, native_max)
                                 : native_max;
                   }(),
                   .grammar_cache_bytes      = options.grammar_cache_bytes,
                   .media_cache_bytes        = options.media_cache_bytes,
                   .media_preprocess_threads = options.media_preprocess_threads}),
      capacity(options.max_context) {}

NemoChonkInstance::~NemoChonkInstance() = default;

ConstructedNemoChonk construct_nemochonk(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned) {
    const auto start = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    if (!models::nemochonk::is_nemochonk(reader)) {
        throw std::invalid_argument("artifact is not NemoChonkForCausalLM");
    }
    EngineOptions options = normalize_nemochonk_options(requested);
    if ((options.speculative.backend == SpeculativeBackend::DFlash2 ||
         options.speculative.backend_auto) &&
        options.speculative.draft_model.empty()) {
        const auto companions = dflash2_companions_beside(options.artifact_path, reader.directory());
        if (companions.size() == 1) {
            options.speculative.draft_model  = companions.front();
            options.speculative.backend_auto = false;
            options.speculative.backend      = SpeculativeBackend::DFlash2;
        } else if (options.speculative.backend == SpeculativeBackend::DFlash2) {
            throw std::invalid_argument(
                companions.empty()
                    ? "NemoChonk: --spec dflash2 requires --draft-model FILE (no compatible "
                      "DFlash2 companion found beside the model artifact)"
                    : "NemoChonk: multiple DFlash2 companions found beside the model artifact; "
                      "select one with --draft-model FILE");
        }
    }
    models::LoadOptions load_options = models::load_options(options, models::Architecture::NemoChonk);
    auto plan = models::nemochonk::plan_load(reader, load_options);
    if (options.enable_vision && !plan.config().vision.has_value()) {
        throw std::invalid_argument("NemoChonk: --vision requires an artifact converted with the vision component");
    }
    if (options.speculative.backend_auto) {
        options.speculative.backend_auto = false;
        options.speculative.backend =
            plan.config().dflash2.has_value()
                ? SpeculativeBackend::DFlash2
                : (plan.config().mtp.has_value() ? SpeculativeBackend::Mtp
                                                 : SpeculativeBackend::None);
    }
    const std::uint32_t concurrency =
        std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency,
                                                            models::nemochonk::kMaximumConcurrency));
    models::nemochonk::ProgramOptions program_options;
    program_options.max_context      = options.max_context;
    program_options.max_concurrency  = concurrency;
    program_options.causal_scoring   = (options.purpose == EnginePurpose::CausalScoring);
    program_options.lossless         = options.lossless;
    program_options.design_reference = options.lossless && options.reference;
    program_options.bf16_logits      = (options.logits_dtype == LogitsDtype::BF16);
    program_options.prefill_chunk    = options.prefill_chunk;
    program_options.decode_share     = options.decode_share;
    program_options.use_cuda_graph   = options.use_cuda_graph;
    if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
        plan.config().dflash2.has_value()) {
        const std::uint32_t max_k = std::min<std::uint32_t>(15U, plan.config().dflash2->block_size - 1U);
        if (options.speculative.draft_tokens > max_k) {
            throw std::invalid_argument(
                "NemoChonk: DFlash2 --draft-tokens must be in [1, " + std::to_string(max_k) + "]");
        }
        program_options.dflash2_draft_tokens =
            options.speculative.draft_tokens > 0 ? options.speculative.draft_tokens : max_k;
        program_options.dflash2_draft_tokens_auto = options.speculative.draft_tokens_auto;
        program_options.draft_tree_nodes          = options.speculative.draft_tree_nodes;
        program_options.draft_tree_auto           = options.speculative.draft_tree_auto;
        program_options.draft_tree_paths =
            std::clamp<std::uint32_t>(options.speculative.draft_tree_paths, 2U, 8U);
        program_options.draft_min_p =
            static_cast<double>(options.speculative.draft_min_p.value_or(0.0F));
        options.speculative.draft_tokens = program_options.dflash2_draft_tokens;
    } else if (options.speculative.backend == SpeculativeBackend::Mtp) {
        const std::uint32_t default_mtp = options.speculative.draft_tokens_auto ? 4U : 3U;
        program_options.mtp_draft_tokens =
            options.speculative.draft_tokens > 0
                ? std::min<std::uint32_t>(options.speculative.draft_tokens, 7U)
                : default_mtp;
        program_options.mtp_draft_tokens_auto = options.speculative.draft_tokens_auto;
        program_options.draft_min_p =
            static_cast<double>(options.speculative.draft_min_p.value_or(0.0F));
        options.speculative.draft_tokens      = program_options.mtp_draft_tokens;
    }
    if (options.speculative.ngram_draft_tokens_auto) {
        options.speculative.ngram_draft_tokens_auto = false;
        options.speculative.ngram_draft_tokens      = 15U;
    } else if (options.speculative.ngram_draft_tokens > 15U) {
        throw std::invalid_argument(
            "NemoChonk: --ngram-draft-tokens takes 1-15 drafts (verify forward holds up to 16 columns)");
    }
    program_options.ngram_draft_tokens    = options.speculative.ngram_draft_tokens;
    program_options.ngram_min_match       = std::clamp<std::uint32_t>(options.speculative.ngram_min_match, 4U, 64U);
    program_options.context_cache_enabled = options.context_cache.enabled;
    program_options.enable_vision         = options.enable_vision && plan.config().vision.has_value();
    program_options.reproducible          = !options.fast_paths;
    if (program_options.enable_vision) {
        const auto& vc              = *plan.config().vision;
        const std::uint32_t max_e   = vc.max_image_size / vc.patch_size;
        const std::uint32_t native_p = max_e * max_e;
        const std::uint32_t cap_p   = options.vision_max_merged_tokens > 0
                                          ? options.vision_max_merged_tokens * vc.spatial_merge_size *
                                                vc.spatial_merge_size
                                          : native_p;
        program_options.vision_max_patches = std::min(native_p, cap_p);
    }
    const bool cand_fp16 = std::find(options.fast_path_candidates.begin(),
                                     options.fast_path_candidates.end(),
                                     FastPath::Fp16GdnState) != options.fast_path_candidates.end();
    const bool cand_bf16 = std::find(options.fast_path_candidates.begin(),
                                     options.fast_path_candidates.end(),
                                     FastPath::Bf16GdnState) != options.fast_path_candidates.end();
    const bool cand_pv8  = std::find(options.fast_path_candidates.begin(),
                                     options.fast_path_candidates.end(),
                                     FastPath::PromptPv8) != options.fast_path_candidates.end();
    program_options.fast_paths.fp16_gdn_state = options.fast_paths || cand_fp16;
    program_options.fast_paths.bf16_gdn_state = cand_bf16;
    program_options.fast_paths.fp8_kv_cache =
        (options.fast_paths || cand_pv8) && plan.config().text.indexer.fp8_kv_cache;
    program_options.fast_paths.fp8_indexer =
        (options.fast_paths || cand_pv8) && plan.config().text.indexer.fp8_indexer;

    const bool include_mtp = program_options.mtp_draft_tokens > 0U && plan.config().mtp.has_value();
    const bool include_df_full =
        program_options.dflash2_draft_tokens > 0U && plan.config().dflash2.has_value();
    const std::uint64_t paged_bpt = models::nemochonk::nemochonk_paged_kv_bytes_per_token(
        plan.config().text, plan.config().dflash2, program_options.fast_paths.fp8_kv_cache,
        program_options.fast_paths.fp8_indexer, include_mtp, include_df_full);
    const std::uint32_t max_pool_tokens = options.max_context * concurrency;
    const VramSnapshot vram = open_vram_budget_source(device.device, options.vram_past_budget)->query();
    const HostMemorySnapshot host = host_memory_snapshot();
    std::uint64_t weights_bytes = plan.device_bytes();
    const std::uint64_t avail_bytes = vram.integrated
                                          ? (vram.device_total != 0
                                                 ? std::min<std::uint64_t>(vram.device_free + vram.reclaimable,
                                                                            vram.device_total)
                                                 : vram.device_free + vram.reclaimable)
                                          : vram.device_free;
    const std::uint64_t os_reserve = vram.integrated ? options.ram_free_bytes : 0ULL;
    const std::uint64_t headroom   = 2ULL << 30;
    const std::size_t vmm_gran =
        vmm::supported(device.device) ? vmm::granularity(device.device) : (2ULL << 20);
    const models::nemochonk::ProgramDevicePlan fixed_plan =
        models::nemochonk::Program::plan_device(program_options, plan.config(), vmm_gran);

    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("NemoChonk: --kv-capacity must be at least --max-context");
        }
        program_options.kv_capacity_tokens = options.kv_capacity.explicit_tokens;
    } else {
        // Automatic: fit up to max_context * concurrency inside available memory minus OS reserve and headroom.
        const std::uint64_t overhead = weights_bytes + fixed_plan.fixed_bytes() + os_reserve + headroom;
        if (avail_bytes > overhead && paged_bpt > 0) {
            const std::uint64_t fit_tokens = (avail_bytes - overhead) / paged_bpt;
            const std::uint64_t aligned_fit =
                fit_tokens >= 16384ULL ? (fit_tokens / 16384ULL) * 16384ULL : fit_tokens;
            const std::uint64_t chosen =
                std::min<std::uint64_t>(max_pool_tokens, std::max<std::uint64_t>(options.max_context, aligned_fit));
            program_options.kv_capacity_tokens = static_cast<std::uint32_t>(chosen);
        } else {
            program_options.kv_capacity_tokens = options.max_context;
        }
    }
    const models::nemochonk::ProgramDevicePlan device_plan =
        models::nemochonk::Program::plan_device(program_options, plan.config(), vmm_gran);
    std::uint32_t moe_layers = 0;
    for (const auto kind : plan.config().text.ffn_layer_types) {
        if (kind == models::nemochonk::FfnKind::Moe) { ++moe_layers; }
    }
    if (plan.config().mtp && plan.config().mtp->is_moe) {
        moe_layers += plan.config().mtp->layers;
    }
    const std::uint64_t total_experts =
        static_cast<std::uint64_t>(moe_layers) * plan.config().text.moe.experts;
    const bool has_routed_experts = total_experts != 0;
    std::uint64_t expert_cache_bytes = 0;
    std::uint64_t vram_headroom_bytes = 0;
    if (!device.props.integrated && !load_options.offload_experts && has_routed_experts &&
        plan.device_bytes() + device_plan.fixed_bytes() + device_plan.kv_pool > vram.device_free) {
        load_options.offload_experts = true;
        plan = models::nemochonk::plan_load(reader, load_options);
        weights_bytes = plan.device_bytes();
    }
    const bool offload_experts = load_options.offload_experts && has_routed_experts;
    if (offload_experts) {
        program_options.use_cuda_graph = false;
        const std::uint64_t frame_bytes =
            models::nemochonk::execution::NemoChonkExpertCache::frame_bytes_for(plan.config());
        vram_headroom_bytes =
            options.vram_headroom_bytes.value_or(1024ULL << 20);
        const std::uint64_t base_fixed_vram =
            weights_bytes + device_plan.fixed_bytes() + device_plan.kv_pool + vram_headroom_bytes;
        const std::uint64_t min_expert_bytes =
            static_cast<std::uint64_t>(plan.config().text.moe.experts) * frame_bytes;
        std::uint64_t prefix_reserve =
            parse_discrete_prefix_cache_reserve_bytes(options.context_cache.enabled);
        if (vram.device_free > base_fixed_vram + min_expert_bytes) {
            prefix_reserve =
                std::min(prefix_reserve, vram.device_free - base_fixed_vram - min_expert_bytes);
        } else {
            prefix_reserve = 0ULL;
        }
        program_options.prefix_cache_budget_bytes = static_cast<std::size_t>(prefix_reserve);
        const std::uint64_t fixed_vram = base_fixed_vram + prefix_reserve;
        if (vram.device_free > fixed_vram && frame_bytes > 0) {
            const std::uint64_t cache_budget = vram.device_free - fixed_vram;
            program_options.expert_cache_frames = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(cache_budget / frame_bytes, total_experts));
            expert_cache_bytes =
                static_cast<std::uint64_t>(program_options.expert_cache_frames) * frame_bytes;
        }
    }
    if (planned != nullptr) {
        plan_readings(*planned, device.props.name, vram, host, options);
        planned->architecture = std::string(models::architecture_name(models::Architecture::NemoChonk));
        planned->max_context = options.max_context;
        planned->vram.weights_bytes = weights_bytes;
        planned->vram.state_bytes = device_plan.state;
        planned->vram.workspace_bytes = device_plan.workspace;
        planned->vram.io_bytes = device_plan.io;
        planned->vram.kv_bytes = device_plan.kv_pool;
        planned->vram.kv_tokens = device_plan.kv_tokens;
        planned->vram.bytes_per_page_group = device_plan.kv_bytes_per_token;
        planned->vram.page_group_tokens = 1U;
        const std::uint64_t required_headroom =
            offload_experts ? vram_headroom_bytes
                            : (options.kv_capacity.mode == KvCapacityMode::Automatic ? headroom : 0ULL);
        planned->vram.headroom_bytes = required_headroom;
        planned->vram.minimum_reservation_bytes = device_plan.fixed_bytes();
        if (offload_experts) {
            planned->vram.expert_cache_bytes = expert_cache_bytes;
            planned->vram.expert_frames      = program_options.expert_cache_frames;
            planned->ram.experts_bytes       = plan.pinned_bytes();
            planned->ram.pinned_bytes        = plan.pinned_bytes();
            planned->ram.tier                = EnginePlanExpertTier::Full;
            planned->ram.planned_bytes       = plan.pinned_bytes();
            planned->ram.left_bytes =
                planned->ram.planned_bytes + planned->ram.ram_free_bytes <= planned->ram.available_bytes
                    ? planned->ram.available_bytes - planned->ram.planned_bytes - planned->ram.ram_free_bytes
                    : 0;
        }
        planned->vram.planned_bytes =
            weights_bytes + device_plan.fixed_bytes() + device_plan.kv_pool + expert_cache_bytes;
        const std::uint64_t total_required =
            planned->vram.planned_bytes + os_reserve + required_headroom;
        planned->vram.left_bytes = total_required <= avail_bytes ? avail_bytes - total_required : 0;
        if (total_required > avail_bytes) {
            plan_refuse(*planned,
                        "NemoChonk: weights + fixed buffers + VMM KV pool (" +
                            std::to_string(planned->vram.planned_bytes >> 20) +
                            " MiB) + os_reserve (" + std::to_string(os_reserve >> 20) +
                            " MiB) + headroom (" + std::to_string(required_headroom >> 20) +
                            " MiB) exceed available memory (" +
                            std::to_string(avail_bytes >> 20) + " MiB)");
        } else if (offload_experts &&
                   program_options.expert_cache_frames < plan.config().text.moe.experts) {
            plan_refuse(*planned, "NemoChonk: free device memory is too small for the minimum VRAM expert cache");
        } else if (offload_experts &&
                   planned->ram.planned_bytes + planned->ram.ram_free_bytes > planned->ram.available_bytes) {
            plan_refuse(*planned, "NemoChonk: offloaded routed experts exceed available host RAM");
        }
        return {nullptr, LoadSummary{}, ModelMetadata{}, options};
    }
    if (offload_experts) {
        const std::uint64_t required_vram =
            weights_bytes + device_plan.fixed_bytes() + device_plan.kv_pool + expert_cache_bytes +
            vram_headroom_bytes;
        if (required_vram > vram.device_free) {
            throw std::invalid_argument(
                "NemoChonk: the model and the Program's fixed buffers exceed the free device memory");
        }
        if (program_options.expert_cache_frames < plan.config().text.moe.experts) {
            throw std::invalid_argument(
                "NemoChonk: free device memory is too small for the minimum VRAM expert cache");
        }
        if (plan.pinned_bytes() + options.ram_free_bytes > host.available_physical) {
            throw std::invalid_argument("NemoChonk: offloaded routed experts exceed available host RAM");
        }
    }
    auto model = models::nemochonk::materialize_model(std::move(plan), device, &options.startup_observer);
    auto instance = std::make_unique<NemoChonkInstance>(std::move(model), options);
    const models::nemochonk::FastPathSelection fast =
        models::nemochonk::select_fast_paths(instance->parameters, instance->model->config().text, options);
    program_options.fast_paths = fast.forward();
    instance->program = std::make_unique<models::nemochonk::Program>(instance->parameters, device, program_options);
    const auto& final_plan = instance->program->device_plan();
    const auto phys_cap    = instance->program->physical_usage().capacity;
    KvCapacityResolution& resolution = instance->kv_capacity_resolution;
    resolution.mode = options.kv_capacity.mode;
    resolution.main_page_groups = std::max<std::uint32_t>(1U, phys_cap.main_kv_pages);
    resolution.maximum_main_page_groups = resolution.main_page_groups;
    resolution.resolved_tokens = final_plan.kv_tokens;
    resolution.minimum_runtime_reservation_bytes = final_plan.fixed_bytes();
    resolution.runtime_reservation_bytes = final_plan.fixed_bytes() + final_plan.kv_pool;
    resolution.bytes_per_additional_main_page_group = 0;
    resolution.available_after_weights_bytes =
        avail_bytes > weights_bytes ? avail_bytes - weights_bytes : 0;
    resolution.available_after_startup_bytes = 0;
    resolution.automatic_headroom_bytes =
        options.kv_capacity.mode == KvCapacityMode::Automatic ? headroom : 0;
    resolution.planned_slack_bytes = 0;

    const auto& stats = instance->model->storage_stats();
    const auto& text = instance->model->config().text;
    LoadSummary summary;
    summary.architecture = std::string(models::architecture_name(models::Architecture::NemoChonk));
    summary.model_name = instance->model->info().name;
    summary.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds = stats.upload_seconds;
    summary.artifact_bytes_read = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes = stats.peak_staging_bytes;
    summary.device_object_count = stats.device_object_count;
    summary.host_object_count = stats.host_object_count;
    summary.weight_formats = {"mxfp4_e2m1_g32_e8m0", "bf16", "fp32"};
    for (const FastPath path : fast.paths) { summary.fast_paths.emplace_back(fast_path_name(path)); }
    summary.fast_paths_disabled = !options.fast_paths;
    summary.request_invariant   = fast.request_invariant();
    ModelMetadata metadata;
    metadata.model_id = instance->model->info().name;
    metadata.vocab_size = text.vocab_size;
    metadata.embedding_size = text.hidden_size;
    metadata.native_context = text.max_position_embeddings;
    metadata.weights_id = "mxfp4_e2m1_g32_e8m0";
    metadata.weight_bytes = stats.h2d_bytes;
    return {std::move(instance), std::move(summary), std::move(metadata), options};
}

} // namespace infernix::runtime
