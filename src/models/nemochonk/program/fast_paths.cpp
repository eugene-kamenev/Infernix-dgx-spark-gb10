// NemoChonk fast-path selection (EngineOptions::fast_paths & --fast-path candidates).
#include "models/nemochonk/program/fast_paths.h"

#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/parameters.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk {

std::string describe(const FastPathConfiguration& c) {
    std::string out = c.nvfp4_dense ? "NemoChonk NVFP4 dense, MXFP4 experts"
                                    : "NemoChonk BF16 dense, MXFP4 experts";
    if (c.has_screened_head) out += ", screened head";
    if (c.fp8_kv_config) out += ", fp8-kv";
    if (c.fp8_indexer_config) out += ", fp8-indexer";
    return out;
}

FastPathConfiguration fast_path_configuration(const execution::Parameters& parameters,
                                              const TextConfig& text) {
    FastPathConfiguration cfg;
    for (const auto& lp : parameters.layers) {
        if (lp.is_gdp && lp.gdp.wq.weight.qtype == QType::NVFP4) {
            cfg.nvfp4_dense = true;
            break;
        }
        if (!lp.is_gdp && lp.dsa.wq.weight.qtype == QType::NVFP4) {
            cfg.nvfp4_dense = true;
            break;
        }
    }
    cfg.has_screened_head =
        parameters.output_head_screen.has_value() ||
        (parameters.tiered_head_for_target && parameters.output_head_tiered.has_value() &&
         parameters.output_head_tiered->valid() &&
         parameters.output_head_tiered->hot_rows > 0);
    cfg.fp8_kv_config      = text.indexer.fp8_kv_cache;
    cfg.fp8_indexer_config = text.indexer.fp8_indexer;
    return cfg;
}

bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                       const EngineOptions& options) {
    switch (path) {
    case FastPath::Nvfp4A4Pair: return configuration.nvfp4_dense;
    case FastPath::RouterMma: return true;
    case FastPath::ScreenedLmHead:
        return options.purpose == EnginePurpose::Generation && configuration.has_screened_head;
    case FastPath::BatchedDecode: return options.purpose == EnginePurpose::Generation;
    case FastPath::ExpertA4Residual: return true;
    case FastPath::Fp16GdnState:
    case FastPath::Bf16GdnState: return true;
    case FastPath::PromptPv8: return configuration.fp8_kv_config || configuration.fp8_indexer_config;
    case FastPath::QsaBlk8Pool:
    case FastPath::QsaHier64_16:
    case FastPath::GdnConvFused:
    case FastPath::QsaPrepareFused:
    case FastPath::HcI8Residual: return true;
    case FastPath::SampledMtpDrafts:
        return options.purpose == EnginePurpose::Generation &&
               options.speculative.backend == SpeculativeBackend::Mtp;
    case FastPath::BlockVerification:
        return options.purpose == EnginePurpose::Generation &&
               (options.speculative.backend == SpeculativeBackend::Mtp ||
                options.speculative.backend == SpeculativeBackend::DFlash2);
    case FastPath::UniverTrees:
        return options.purpose == EnginePurpose::Generation &&
               options.speculative.backend == SpeculativeBackend::DFlash2 &&
               (options.speculative.draft_tree_auto ||
                std::any_of(options.speculative.draft_tree_nodes.begin(),
                            options.speculative.draft_tree_nodes.end(),
                            [](std::uint32_t n) { return n != 0; }) ||
                std::find(options.fast_path_candidates.begin(),
                          options.fast_path_candidates.end(),
                          FastPath::UniverTrees) != options.fast_path_candidates.end());
    case FastPath::AdaptiveMtp:
        return options.purpose == EnginePurpose::Generation &&
               options.speculative.backend == SpeculativeBackend::Mtp &&
               options.speculative.draft_tokens_auto;
    case FastPath::MtpRows:
        return options.purpose == EnginePurpose::Generation &&
               options.speculative.backend == SpeculativeBackend::Mtp &&
               options.max_concurrency > 1;
    case FastPath::BatchSplitAttention:
    case FastPath::IdleWidePrefill:
    case FastPath::Preemption:
        return options.purpose == EnginePurpose::Generation;
    case FastPath::FreeCacheResume:
        return options.purpose == EnginePurpose::Generation && options.context_cache.enabled;
    default: return false;
    }
}

bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration) {
    switch (path) {
    case FastPath::Nvfp4A4Pair: return configuration.nvfp4_dense;
    case FastPath::RouterMma: return true;
    case FastPath::ScreenedLmHead: return configuration.has_screened_head;
    case FastPath::BatchedDecode: return true;
    case FastPath::ExpertA4Residual: return true;
    case FastPath::Fp16GdnState: return true;
    case FastPath::PromptPv8: return configuration.fp8_kv_config || configuration.fp8_indexer_config;
    case FastPath::QsaBlk8Pool:
    case FastPath::QsaHier64_16: return true;
    case FastPath::GdnConvFused: return true;
    case FastPath::QsaPrepareFused: return true;
    case FastPath::HcI8Residual: return true;
    case FastPath::SampledMtpDrafts:
    case FastPath::BlockVerification:
    case FastPath::UniverTrees:
    case FastPath::AdaptiveMtp:
    case FastPath::MtpRows:
    case FastPath::BatchSplitAttention:
    case FastPath::IdleWidePrefill:
    case FastPath::FreeCacheResume:
    case FastPath::Preemption: return true;
    default: return false;
    }
}

bool FastPathSelection::selected(FastPath path) const noexcept {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

bool FastPathSelection::request_invariant() const noexcept {
    return std::none_of(paths.begin(), paths.end(), [](FastPath path) {
        return path == FastPath::BatchedDecode || path == FastPath::BatchedA4Decode ||
               path == FastPath::ScreenedLmHead || path == FastPath::RouterMma ||
               path == FastPath::ExpertA4Residual || path == FastPath::ExpertA4OmmaNarrow ||
               path == FastPath::Nvfp4A4Pair || path == FastPath::AdaptiveSpeculation ||
               path == FastPath::AdaptiveMtp || path == FastPath::MtpRows ||
               path == FastPath::FreeCacheResume || path == FastPath::Preemption ||
               path == FastPath::IdleWidePrefill || path == FastPath::BatchSplitAttention ||
               path == FastPath::HcI8Residual;
    });
}

execution::ForwardFastPaths FastPathSelection::forward() const noexcept {
    ops::LinearRoutes prefill = ops::LinearRoutes::Exact;
    if (selected(FastPath::Nvfp4A4Pair)) { prefill = prefill | ops::LinearRoutes::Nvfp4A4Pair; }
    return {
        .dense_routes          = ops::LinearRoutes::Exact,
        .prefill_routes        = prefill,
        .router_mma            = selected(FastPath::RouterMma),
        .screened_lm_head      = selected(FastPath::ScreenedLmHead),
        .expert_a4_prefill     = selected(FastPath::ExpertA4Residual),
        .expert_a4_narrow      = selected(FastPath::ExpertA4OmmaNarrow),
        .batched_decode        = selected(FastPath::BatchedDecode),
        .batched_a4_decode     = selected(FastPath::BatchedA4Decode),
        .fp16_gdn_state        = selected(FastPath::Fp16GdnState),
        .bf16_gdn_state        = selected(FastPath::Bf16GdnState),
        .fp8_kv_cache          = selected(FastPath::PromptPv8) && configuration.fp8_kv_config,
        .fp8_indexer           = selected(FastPath::PromptPv8) && configuration.fp8_indexer_config,
        .qsa_blk8_pool         = selected(FastPath::QsaBlk8Pool),
        .qsa_hier64_16         = selected(FastPath::QsaHier64_16),
        .gdn_conv_fused        = selected(FastPath::GdnConvFused),
        .qsa_prepare_fused     = selected(FastPath::QsaPrepareFused),
        .hc_i8_residual        = selected(FastPath::HcI8Residual),
        .gdn_f16_accumulate    = selected(FastPath::GdnF16Accumulate),
        .batch_split_attention = selected(FastPath::BatchSplitAttention),
        .idle_wide_prefill     = selected(FastPath::IdleWidePrefill),
        .free_cache_resume     = selected(FastPath::FreeCacheResume),
        .preemption            = selected(FastPath::Preemption),
        .sampled_mtp_drafts    = selected(FastPath::SampledMtpDrafts),
        .block_verification    = selected(FastPath::BlockVerification),
        .adaptive_mtp          = selected(FastPath::AdaptiveMtp),
        .mtp_rows              = selected(FastPath::MtpRows),
        .univer_trees          = selected(FastPath::UniverTrees),
    };
}

FastPathSelection select_fast_paths(const FastPathConfiguration& configuration,
                                    const EngineOptions& options) {
    FastPathSelection out{.configuration = configuration, .paths = {}};
    for (const FastPath path : options.fast_path_candidates) {
        if (!fast_path_applies(path, out.configuration, options)) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        " does not apply to " + describe(out.configuration));
        }
    }
    for (const FastPath path : kFastPaths) {
        const bool candidate = std::find(options.fast_path_candidates.begin(),
                                         options.fast_path_candidates.end(),
                                         path) != options.fast_path_candidates.end();
        const bool qualified = options.fast_paths &&
                               fast_path_applies(path, out.configuration, options) &&
                               fast_path_qualified(path, out.configuration);
        if (candidate || qualified) { out.paths.push_back(path); }
    }
    if (out.selected(FastPath::Bf16GdnState) && out.selected(FastPath::Fp16GdnState)) {
        throw std::invalid_argument("bf16-gdn-state and fp16-gdn-state cannot both be selected");
    }
    return out;
}

FastPathSelection select_fast_paths(const execution::Parameters& parameters,
                                    const TextConfig& text,
                                    const EngineOptions& options) {
    return select_fast_paths(fast_path_configuration(parameters, text), options);
}

} // namespace infernix::models::nemochonk
