#include "models/nemochonk/program/fast_paths.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/program/dry_prefix.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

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

    // 5. Decoupled 3-bit DFlash2 head vs target screen policy (INFERNIX_TIERED_LM_HEAD=0/1).
    {
        // Decoupled mode (INFERNIX_TIERED_LM_HEAD=0 + DFlash2): 3-bit tiered head is built for
        // draft proposals, while target verification must route to the 2-bit certified screen.
        const execution::TargetHeadScreenSupport decoupled_dflash{
            .has_2bit_screen        = true,
            .has_tiered_head        = true,
            .tiered_hot_rows        = 32768,
            .tiered_head_for_target = false,
            .output_head_qtype      = QType::FP8_E4M3FN_ROW_BF16,
        };
        check(!decoupled_dflash.uses_tiered_target(),
              "decoupled DFlash2 must not use tiered head for target verification");
        check(decoupled_dflash.has_target_screen(),
              "decoupled DFlash2 with 2-bit screen must still advertise target screen");

        // Tiered head present for DFlash2 only without 2-bit screen must NOT advertise a target
        // screen (prevents DFlash2 tree verify from calling batch_trunk_forward with do_compact=false).
        const execution::TargetHeadScreenSupport tiered_draft_only{
            .has_2bit_screen        = false,
            .has_tiered_head        = true,
            .tiered_hot_rows        = 32768,
            .tiered_head_for_target = false,
            .output_head_qtype      = QType::FP8_E4M3FN_ROW_BF16,
        };
        check(!tiered_draft_only.uses_tiered_target() && !tiered_draft_only.has_target_screen(),
              "draft-only tiered head without 2-bit screen must not advertise target screen");
        FastPathConfiguration draft_only_cfg = nvfp4_screen;
        draft_only_cfg.has_screened_head     = tiered_draft_only.has_target_screen();
        EngineOptions dflash_opts;
        dflash_opts.fast_paths          = true;
        dflash_opts.speculative.backend = SpeculativeBackend::DFlash2;
        check(!select_fast_paths(draft_only_cfg, dflash_opts).selected(FastPath::ScreenedLmHead),
              "draft-only tiered head without 2-bit screen selected ScreenedLmHead");

        // 2-bit screen alone (no tiered head) still supports screened target verification.
        const execution::TargetHeadScreenSupport screen_only{
            .has_2bit_screen        = true,
            .has_tiered_head        = false,
            .tiered_hot_rows        = 0,
            .tiered_head_for_target = false,
            .output_head_qtype      = QType::FP8_E4M3FN_ROW_BF16,
        };
        check(!screen_only.uses_tiered_target() && screen_only.has_target_screen(),
              "2-bit screen alone must advertise target screen");

        // Default tiered target (INFERNIX_TIERED_LM_HEAD=1) requires FP8 head and hot_rows > 0.
        const execution::TargetHeadScreenSupport tiered_target{
            .has_2bit_screen        = false,
            .has_tiered_head        = true,
            .tiered_hot_rows        = 32768,
            .tiered_head_for_target = true,
            .output_head_qtype      = QType::FP8_E4M3FN_ROW_BF16,
        };
        check(tiered_target.uses_tiered_target() && tiered_target.has_target_screen(),
              "default FP8 tiered target with 32K hot rows must enable tiered target");

        const execution::TargetHeadScreenSupport tiered_zero_hot{
            .has_2bit_screen        = false,
            .has_tiered_head        = true,
            .tiered_hot_rows        = 0,
            .tiered_head_for_target = true,
            .output_head_qtype      = QType::FP8_E4M3FN_ROW_BF16,
        };
        check(!tiered_zero_hot.uses_tiered_target() && !tiered_zero_hot.has_target_screen(),
              "tiered head with hot_rows=0 must not enable target screen");

        const execution::TargetHeadScreenSupport tiered_bf16_head{
            .has_2bit_screen        = false,
            .has_tiered_head        = true,
            .tiered_hot_rows        = 32768,
            .tiered_head_for_target = true,
            .output_head_qtype      = QType::BF16,
        };
        check(!tiered_bf16_head.uses_tiered_target() && !tiered_bf16_head.has_target_screen(),
              "tiered target must require FP8_E4M3FN_ROW_BF16 output head");
    }

    // 6. plan_batch_dsa_graph_mode scales bucket_n dynamically past 262,144 (e.g. 524,288 context).
    {
        Config cfg;
        cfg.text.num_hidden_layers  = 1;
        cfg.text.layer_types        = {MixerKind::Dsa};
        cfg.text.attention.heads    = 16;
        cfg.text.attention.head_dim = 256;
        cfg.text.indexer.heads      = 4;
        cfg.text.indexer.head_dim   = 128;
        cfg.text.indexer.top_k      = 2048;

        execution::ForwardFastPaths fast;
        fast.qsa_prepare_fused = true;
        fast.qsa_blk8_pool     = true;
        fast.qsa_hier64_16     = false;

        execution::SequenceState st0;
        st0.layers.resize(1);
        st0.capacity = 589824;
        execution::SequenceState st1;
        st1.layers.resize(1);
        st1.capacity = 589824;
        std::array<execution::SequenceState*, 2> ptrs{&st0, &st1};

        // At 262,144 exact boundary, bucket_n remains 262,144.
        st0.position = 262140;
        auto plan = execution::plan_batch_dsa_graph_mode(cfg, 1, 4, ptrs.data(), fast, false);
        check(plan.mode == 3 && plan.param == 262144, "262144 exact stays in 262144 bucket");

        // Crossing 262,144 scales to next 65,536 multiple (327,680) for both Mode 3 and Mode 4.
        st0.position = 262144;
        st1.position = 10000;
        plan = execution::plan_batch_dsa_graph_mode(cfg, 2, 1, ptrs.data(), fast, false);
        check(plan.mode == 3 && plan.param == 327680 && plan.param >= 262145 && (plan.param % 64) == 0,
              "Mode 3 scales bucket_n to 327680 past 262144");
        plan = execution::plan_batch_dsa_graph_mode(cfg, 1, 4, ptrs.data(), fast, true);
        check(plan.mode == 4 && plan.param == 327680 && plan.param >= 262148 && (plan.param % 64) == 0,
              "Mode 4 tree scales bucket_n to 327680 past 262144");

        // Full 524,288 context and beyond (524,289 -> 589,824).
        st0.position = 524280;
        plan = execution::plan_batch_dsa_graph_mode(cfg, 1, 8, ptrs.data(), fast, false);
        check(plan.mode == 3 && plan.param == 524288, "Mode 3 at 524280+8 hits 524288 bucket");
        st0.position = 524288;
        plan = execution::plan_batch_dsa_graph_mode(cfg, 1, 1, ptrs.data(), fast, true);
        check(plan.mode == 4 && plan.param == 589824, "Mode 4 at 524288+1 scales to 589824");
    }

    // 7. extract_assistant_dry_prefix isolates prior assistant reasoning/prose from non-assistant spans.
    {
        ControlTokens ctl;
        ctl.bos                  = 1;
        ctl.eos                  = 2;
        ctl.begin_inst           = 3;
        ctl.end_inst             = 4;
        ctl.begin_tools          = 5;
        ctl.end_tools            = 6;
        ctl.tool_calls           = 7;
        ctl.begin_tool_results   = 8;
        ctl.end_tool_results     = 9;
        ctl.begin_system         = 10;
        ctl.end_system           = 11;
        ctl.begin_think          = 12;
        ctl.end_think            = 13;
        ctl.begin_model_settings = 14;
        ctl.end_model_settings   = 15;

        // Unset controls or empty / zero cap return empty.
        check(extract_assistant_dry_prefix(std::vector<TokenId>{3, 100, 4, 200}, ControlTokens{}, 64).empty(),
              "unset ControlTokens returns empty DRY prefix");
        check(extract_assistant_dry_prefix(std::vector<TokenId>{3, 100, 4, 200}, ctl, 0).empty(),
              "max_tokens=0 returns empty DRY prefix");

        // Single user turn without prior assistant text returns empty.
        const std::vector<TokenId> single_user{1, 10, 50, 51, 11, 5, 60, 6, 14, 70, 15, 3, 80, 81, 4};
        check(extract_assistant_dry_prefix(single_user, ctl, 64).empty(),
              "single user turn with system/tools/settings produces empty assistant DRY prefix");

        // Multi-turn tool loop: keeps [THINK]+prose from assistant turns, drops system/tools/user/
        // [TOOL_CALLS]/[TOOL_RESULTS] and tool-call-only assistant turns, inserts eos separators.
        const std::vector<TokenId> multi_turn{
            1,
            10, 50, 51, 11,                 // [SYSTEM_PROMPT] 50 51 [/SYSTEM_PROMPT]
            5, 60, 61, 6,                   // [AVAILABLE_TOOLS] 60 61 [/AVAILABLE_TOOLS]
            3, 80, 81, 4,                   // [INST] 80 81 [/INST]
            12, 100, 101, 13, 102,          // [THINK] 100 101 [/THINK] 102
            7, 900, 901, 2,                 // [TOOL_CALLS] 900 901 </s>
            8, 950, 951, 9,                 // [TOOL_RESULTS] 950 951 [/TOOL_RESULTS]
            7, 902, 2,                      // tool-call-only assistant turn -> no tokens
            8, 952, 9,                      // [TOOL_RESULTS] 952 [/TOOL_RESULTS]
            12, 200, 201, 13, 202, 2,       // [THINK] 200 201 [/THINK] 202 </s>
            3, 82, 4                        // [INST] 82 [/INST]
        };
        const std::vector<TokenId> expected_multi{12, 100, 101, 13, 102, 2, 12, 200, 201, 13, 202, 2};
        check(extract_assistant_dry_prefix(multi_turn, ctl, 64) == expected_multi,
              "multi-turn DRY prefix did not isolate assistant reasoning/prose with eos breakers");

        // Tail truncation keeps the newest max_tokens tokens.
        const std::vector<TokenId> expected_trunc{200, 201, 13, 202, 2};
        check(extract_assistant_dry_prefix(multi_turn, ctl, 5) == expected_trunc,
              "DRY prefix truncation did not keep newest tokens");

        // Open ContinueFinalAssistant turn does NOT append a trailing eos breaker.
        const std::vector<TokenId> open_turn{1, 3, 80, 4, 12, 300, 301};
        const std::vector<TokenId> expected_open{12, 300, 301};
        check(extract_assistant_dry_prefix(open_turn, ctl, 64) == expected_open,
              "open assistant turn should not append a trailing eos breaker");
    }

    if (failures == 0) {
        std::cout << "PASS: test_nemochonk_fast_paths\n";
        return 0;
    }
    std::cerr << "FAIL: test_nemochonk_fast_paths (" << failures << " failure(s))\n";
    return 1;
}
