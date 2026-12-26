#include "models/nemochonk/program/fast_paths.h"

#include <iostream>
#include <stdexcept>

namespace {

using namespace infernix;
using namespace infernix::models::nemochonk;

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
    }
}

void check_throws(auto&& fn, const char* msg) {
    try {
        fn();
        std::cerr << "FAIL: expected exception: " << msg << '\n';
        ++failures;
    } catch (const std::invalid_argument&) {}
}

} // namespace

int main() {
    const FastPathConfiguration nvfp4_screen{
        .nvfp4_dense = true, .has_screened_head = true, .fp8_kv_config = true, .fp8_indexer_config = true};
    const FastPathConfiguration bf16_no_screen{
        .nvfp4_dense = false, .has_screened_head = false, .fp8_kv_config = false, .fp8_indexer_config = false};

    // 1. --reproducible (fast_paths=false): empty selection, request-invariant, exact forward flags.
    {
        EngineOptions opts;
        opts.fast_paths = false;
        const auto sel = select_fast_paths(nvfp4_screen, opts);
        check(sel.paths.empty(), "reproducible selects no fast paths");
        check(sel.request_invariant(), "reproducible is request_invariant");
        const auto fwd = sel.forward();
        check(fwd.dense_routes == ops::LinearRoutes::Exact, "reproducible dense exact");
        check(fwd.prefill_routes == ops::LinearRoutes::Exact, "reproducible prefill exact");
        check(!fwd.router_mma && !fwd.screened_lm_head && !fwd.expert_a4_prefill && !fwd.batched_decode,
              "reproducible forward flags all false");
    }

    // 2. Default fast_paths=true on NVFP4 + screened head selects all qualified paths.
    {
        EngineOptions opts;
        opts.fast_paths = true;
        const auto sel = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::Nvfp4A4Pair), "default selects Nvfp4A4Pair");
        check(sel.selected(FastPath::RouterMma), "default selects RouterMma");
        check(sel.selected(FastPath::ScreenedLmHead), "default selects ScreenedLmHead");
        check(sel.selected(FastPath::BatchedDecode), "default selects BatchedDecode");
        check(sel.selected(FastPath::ExpertA4Residual), "default selects ExpertA4Residual");
        check(sel.selected(FastPath::Fp16GdnState), "default selects Fp16GdnState");
        check(!sel.selected(FastPath::Bf16GdnState), "default does not select Bf16GdnState");
        check(sel.selected(FastPath::PromptPv8), "default selects PromptPv8 on fp8-kv/indexer config");
        check(sel.selected(FastPath::QsaBlk8Pool), "default selects QsaBlk8Pool");
        check(sel.selected(FastPath::QsaHier64_16), "default selects QsaHier64_16");
        check(sel.selected(FastPath::GdnConvFused), "default selects GdnConvFused");
        check(sel.selected(FastPath::QsaPrepareFused), "default selects QsaPrepareFused");
        check(sel.selected(FastPath::HcI8Residual), "default selects HcI8Residual");
        check(sel.selected(FastPath::BatchSplitAttention), "default selects BatchSplitAttention");
        check(sel.selected(FastPath::IdleWidePrefill), "default selects IdleWidePrefill");
        check(sel.selected(FastPath::FreeCacheResume), "default selects FreeCacheResume");
        check(sel.selected(FastPath::Preemption), "default selects Preemption");
        check(!sel.request_invariant(), "default fast paths are not request_invariant");
        const auto fwd = sel.forward();
        check(ops::has_route(fwd.prefill_routes, ops::LinearRoutes::Nvfp4A4Pair), "prefill Nvfp4A4Pair");
        check(fwd.router_mma && fwd.screened_lm_head && fwd.expert_a4_prefill &&
                  fwd.batched_decode && fwd.fp16_gdn_state && !fwd.bf16_gdn_state &&
                  fwd.fp8_kv_cache && fwd.fp8_indexer && fwd.qsa_blk8_pool && fwd.qsa_hier64_16 &&
                  fwd.gdn_conv_fused && fwd.qsa_prepare_fused && fwd.hc_i8_residual &&
                  fwd.batch_split_attention && fwd.idle_wide_prefill &&
                  fwd.free_cache_resume && fwd.preemption,
              "default forward flags set");
    }

    // 2b. Fp16GdnState alone on reproducible keeps request_invariant() == true; Fp16+Bf16 throws;
    //     HcI8Residual candidate enables hc_i8_residual and clears request_invariant().
    {
        EngineOptions opts;
        opts.fast_paths           = false;
        opts.fast_path_candidates = {FastPath::HcI8Residual};
        const auto sel            = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::HcI8Residual), "candidate HcI8Residual selected");
        check(sel.forward().hc_i8_residual, "candidate HcI8Residual sets forward flag");
        check(!sel.request_invariant(), "HcI8Residual is not request_invariant");
    }
    {
        EngineOptions opts;
        opts.fast_paths           = false;
        opts.fast_path_candidates = {FastPath::Fp16GdnState};
        const auto sel = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::Fp16GdnState), "candidate Fp16GdnState selected");
        check(sel.request_invariant(), "Fp16GdnState alone stays request_invariant");
    }
    {
        EngineOptions opts;
        opts.fast_paths           = false;
        opts.fast_path_candidates = {FastPath::Fp16GdnState, FastPath::Bf16GdnState};
        check_throws([&] { (void)select_fast_paths(nvfp4_screen, opts); },
                     "Fp16GdnState + Bf16GdnState conflict");
    }

    // 2c. MTP generation selects SampledMtpDrafts, BlockVerification, AdaptiveMtp (on draft_tokens_auto),
    //     and MtpRows (when max_concurrency > 1).
    {
        EngineOptions opts;
        opts.fast_paths                    = true;
        opts.max_concurrency               = 4;
        opts.speculative.backend           = SpeculativeBackend::Mtp;
        opts.speculative.draft_tokens_auto = true;
        const auto sel                     = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::SampledMtpDrafts), "MTP selects SampledMtpDrafts");
        check(sel.selected(FastPath::BlockVerification), "MTP selects BlockVerification");
        check(!sel.selected(FastPath::UniverTrees), "MTP does not select UniverTrees");
        check(sel.selected(FastPath::AdaptiveMtp), "MTP auto selects AdaptiveMtp");
        check(sel.selected(FastPath::MtpRows), "MTP c>1 selects MtpRows");
        const auto fwd = sel.forward();
        check(fwd.sampled_mtp_drafts && fwd.block_verification && fwd.adaptive_mtp && fwd.mtp_rows,
              "MTP forward speculative flags set");
    }
    {
        EngineOptions opts;
        opts.fast_paths                    = true;
        opts.max_concurrency               = 1;
        opts.speculative.backend           = SpeculativeBackend::Mtp;
        opts.speculative.draft_tokens_auto = false;
        const auto sel                     = select_fast_paths(nvfp4_screen, opts);
        check(!sel.selected(FastPath::AdaptiveMtp), "fixed draft_tokens omits AdaptiveMtp");
        check(!sel.selected(FastPath::MtpRows), "c=1 omits MtpRows");
    }
    {
        EngineOptions opts;
        opts.fast_paths           = false;
        opts.max_concurrency      = 8;
        opts.speculative.backend  = SpeculativeBackend::Mtp;
        opts.fast_path_candidates = {FastPath::MtpRows};
        const auto sel            = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::MtpRows) && sel.forward().mtp_rows, "MtpRows opt-in candidate");
    }
    {
        EngineOptions opts;
        opts.fast_paths          = true;
        opts.speculative.backend = SpeculativeBackend::DFlash2;
        const auto sel           = select_fast_paths(nvfp4_screen, opts);
        check(sel.selected(FastPath::BlockVerification) && sel.forward().block_verification,
              "DFlash2 selects BlockVerification");
        check(!sel.selected(FastPath::UniverTrees) && !sel.forward().univer_trees,
              "DFlash2 keeps UniverTrees opt-in");
        check(!sel.selected(FastPath::SampledMtpDrafts), "DFlash2 omits SampledMtpDrafts");
        opts.fast_path_candidates = {FastPath::UniverTrees};
        const auto opt_in = select_fast_paths(nvfp4_screen, opts);
        check(opt_in.selected(FastPath::UniverTrees) && opt_in.forward().univer_trees,
              "DFlash2 UniverTrees opt-in candidate");
    }

    // 3. BF16 artifact without screen skips Nvfp4A4Pair and ScreenedLmHead.
    {
        EngineOptions opts;
        opts.fast_paths = true;
        const auto sel = select_fast_paths(bf16_no_screen, opts);
        check(!sel.selected(FastPath::Nvfp4A4Pair), "bf16 skips Nvfp4A4Pair");
        check(!sel.selected(FastPath::ScreenedLmHead), "no screen skips ScreenedLmHead");
        check(sel.selected(FastPath::RouterMma), "bf16 selects RouterMma");
        check(sel.selected(FastPath::BatchedDecode), "bf16 selects BatchedDecode");
        check(sel.selected(FastPath::ExpertA4Residual), "bf16 selects ExpertA4Residual");
    }

    // 4. Explicit candidate on --reproducible enables only that candidate; inapplicable throws.
    {
        EngineOptions opts;
        opts.fast_paths = false;
        opts.fast_path_candidates = {FastPath::RouterMma};
        const auto sel = select_fast_paths(nvfp4_screen, opts);
        check(sel.paths.size() == 1 && sel.selected(FastPath::RouterMma), "single candidate selected");
    }
    {
        EngineOptions opts;
        opts.fast_paths = false;
        opts.fast_path_candidates = {FastPath::Q8SlicedK};
        check_throws([&] { (void)select_fast_paths(nvfp4_screen, opts); }, "inapplicable Q8SlicedK");
    }
    {
        EngineOptions opts;
        opts.fast_paths = false;
        opts.fast_path_candidates = {FastPath::Nvfp4A4Pair};
        check_throws([&] { (void)select_fast_paths(bf16_no_screen, opts); }, "Nvfp4A4Pair on bf16");
    }

    if (failures == 0) {
        std::cout << "PASS: test_nemochonk_fast_paths\n";
        return 0;
    }
    std::cerr << "FAIL: test_nemochonk_fast_paths (" << failures << " failure(s))\n";
    return 1;
}
