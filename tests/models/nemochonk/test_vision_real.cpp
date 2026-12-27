// NemoChonk real-artifact vision test:
//   1. Loads the real .infernix artifact with LoadOptions{.vision = true}.
//   2. Verifies VisionImageBudget, Mistral V15 [IMG]/[IMG_BREAK]/[IMG_END] expansion, and
//      exact prefix-cache isolation (same-size distinct images do not collide; identical image
//      reuses prefix cleanly).
//   3. Runs encode_vision_image on a deterministic 56x84 (H_p=4, W_p=6 -> 2x3 merged) image,
//      checks finiteness/magnitude, and optionally dumps raw FP32 [3072, 6] embeddings to
//      INFERNIX_VISION_DUMP_OUT for external PyTorch oracle comparison.
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   (required; skips 77 if unset)

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "media/decode/decode.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/execution/vision_tower.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/frontend/image.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/program/program.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

std::vector<std::uint8_t> make_test_raw_rgb(int w, int h, int pattern) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 3;
            if (pattern == 0) {
                rgb[idx + 0] = static_cast<std::uint8_t>((x * 255) / std::max(1, w - 1));
                rgb[idx + 1] = static_cast<std::uint8_t>((y * 255) / std::max(1, h - 1));
                rgb[idx + 2] = static_cast<std::uint8_t>(((x + y) * 127) / std::max(1, w + h - 2));
            } else {
                rgb[idx + 0] = static_cast<std::uint8_t>(255 - (y * 255) / std::max(1, h - 1));
                rgb[idx + 1] = static_cast<std::uint8_t>(40);
                rgb[idx + 2] = static_cast<std::uint8_t>((x * 255) / std::max(1, w - 1));
            }
        }
    }
    return media::decode::encode_raw_rgb(w, h, rgb);
}

PromptInput image_prompt(std::vector<std::uint8_t> bytes, const std::string& text) {
    PromptInput input;
    ChatMessage m;
    m.role = ChatRole::User;
    MessagePart mp;
    mp.kind        = MessagePartKind::Media;
    mp.media.kind  = MediaKind::Image;
    mp.media.bytes = std::move(bytes);
    m.parts.push_back(std::move(mp));
    MessagePart tp;
    tp.kind = MessagePartKind::Text;
    tp.text = text;
    m.parts.push_back(std::move(tp));
    input.messages.push_back(std::move(m));
    return input;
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
        DeviceContext device(0);
        models::LoadOptions load_opts;
        load_opts.vision = true;
        auto model       = load_model(artifact, load_opts, device);
        if (!model->config().vision.has_value()) {
            std::printf("SKIP: artifact has no vision component\n");
            return 77;
        }
        execution::Parameters parameters(*model);
        if (!parameters.vision.has_value()) {
            std::fprintf(stderr, "FAIL: vision parameters were not bound\n");
            return 1;
        }
        const VisionConfig& vc = *model->config().vision;
        FrontendOptions fopt;
        fopt.max_context              = 256;
        fopt.vision                   = vc;
        fopt.vision_max_merged_tokens = 3025;
        fopt.media_cache_bytes        = 64ULL << 20;
        Frontend frontend(model->resources(), fopt);

        const VisionImageBudget budget = frontend.vision_image_budget();
        if (budget.token_edge != vc.patch_size * vc.spatial_merge_size || budget.max_pixels == 0) {
            std::fprintf(stderr, "FAIL: invalid vision_image_budget\n");
            return 1;
        }

        // 84x56 image (W=84=3*28, H=56=2*28 -> H_p=4, W_p=6 -> H_m=2, W_m=3 -> 2*(3+1)=8 image tokens).
        auto raw0 = make_test_raw_rgb(84, 56, 0);
        auto raw1 = make_test_raw_rgb(84, 56, 1);
        const PreparedPrompt p0 = frontend.prepare(image_prompt(raw0, "Describe this."));
        const PreparedPrompt p1 = frontend.prepare(image_prompt(raw1, "Describe this."));
        if (p0.data().images.size() != 1 || p1.data().images.size() != 1) {
            std::fprintf(stderr, "FAIL: expected 1 prepared image\n");
            return 1;
        }
        const auto& img0 = p0.data().images[0];
        const auto& img1 = p1.data().images[0];
        if (img0.patch_height != 4 || img0.patch_width != 6 || img0.token_count != 8) {
            std::fprintf(stderr, "FAIL: unexpected grid (%dx%d, tokens=%u)\n", img0.patch_height,
                         img0.patch_width, img0.token_count);
            return 1;
        }
        if (p0.data().token_ids != p1.data().token_ids) {
            std::fprintf(stderr, "FAIL: same-size images should emit identical token grids\n");
            return 1;
        }
        if (img0.content_hash == img1.content_hash) {
            std::fprintf(stderr, "FAIL: distinct images produced identical content_hash\n");
            return 1;
        }
        // Verify PixtralMediaCache hit, zero-copy patch sharing, and MediaCacheSummary counters.
        const PreparedPrompt p0_hit = frontend.prepare(image_prompt(raw0, "Describe again."));
        if (p0_hit.preparation_stats().media_cache_hits != 1 ||
            p0_hit.preparation_stats().media_cache_misses != 0 ||
            p0_hit.data().images.size() != 1 ||
            p0_hit.data().images[0].patches.get() != img0.patches.get()) {
            std::fprintf(stderr, "FAIL: PixtralMediaCache did not hit or share patches\n");
            return 1;
        }
        const MediaCacheSummary mcs = frontend.media_cache_summary();
        if (mcs.hits != 1 || mcs.misses != 2 || mcs.entries != 2 || mcs.retained_bytes == 0 ||
            mcs.preprocess_threads != 0) {
            std::fprintf(stderr,
                         "FAIL: unexpected MediaCacheSummary (hits=%llu misses=%llu entries=%zu retained=%zu threads=%u)\n",
                         static_cast<unsigned long long>(mcs.hits),
                         static_cast<unsigned long long>(mcs.misses), mcs.entries,
                         mcs.retained_bytes, mcs.preprocess_threads);
            return 1;
        }
        // Verify count_tokens() uses inspect_or_get_grid() and matches prepared prompt length.
        const std::uint32_t counted0 = frontend.count_tokens(image_prompt(raw0, "Describe this."));
        if (counted0 != static_cast<std::uint32_t>(p0.token_ids().size())) {
            std::fprintf(stderr, "FAIL: count_tokens mismatch (%u vs %zu)\n", counted0,
                         p0.token_ids().size());
            return 1;
        }
        // Verify LRU eviction, oversize bypass, and disabled-cache zero-miss accounting.
        {
            const std::size_t one_img_bytes = img0.patches->size() * sizeof(std::uint16_t);
            FrontendOptions small_opt       = fopt;
            small_opt.media_cache_bytes     = one_img_bytes;
            small_opt.media_preprocess_threads = 4;
            Frontend small_fe(model->resources(), small_opt);
            (void)small_fe.prepare(image_prompt(raw0, "A."));
            (void)small_fe.prepare(image_prompt(raw1, "B."));
            const MediaCacheSummary sm = small_fe.media_cache_summary();
            if (sm.entries != 1 || sm.evictions != 1 || sm.preprocess_threads != 0) {
                std::fprintf(stderr,
                             "FAIL: LRU eviction check failed (entries=%zu evictions=%llu threads=%u)\n",
                             sm.entries, static_cast<unsigned long long>(sm.evictions),
                             sm.preprocess_threads);
                return 1;
            }
            FrontendOptions tiny_opt   = fopt;
            tiny_opt.media_cache_bytes = one_img_bytes > 1U ? (one_img_bytes - 1U) : 1U;
            Frontend tiny_fe(model->resources(), tiny_opt);
            (void)tiny_fe.prepare(image_prompt(raw0, "Oversize."));
            const MediaCacheSummary tm = tiny_fe.media_cache_summary();
            if (tm.entries != 0 || tm.oversize_bypasses != 1) {
                std::fprintf(stderr,
                             "FAIL: oversize bypass check failed (entries=%zu bypasses=%llu)\n",
                             tm.entries, static_cast<unsigned long long>(tm.oversize_bypasses));
                return 1;
            }
            FrontendOptions nocache_opt   = fopt;
            nocache_opt.media_cache_bytes = 0U;
            Frontend nocache_fe(model->resources(), nocache_opt);
            const PreparedPrompt nc = nocache_fe.prepare(image_prompt(raw0, "Disabled."));
            if (nc.preparation_stats().media_cache_hits != 0 ||
                nc.preparation_stats().media_cache_misses != 0) {
                std::fprintf(stderr, "FAIL: disabled cache reported hits=%llu misses=%llu\n",
                             static_cast<unsigned long long>(nc.preparation_stats().media_cache_hits),
                             static_cast<unsigned long long>(nc.preparation_stats().media_cache_misses));
                return 1;
            }
        }
        // Verify exact Mistral V15 control token pattern: [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END].
        const auto ids = p0.token_ids();
        const std::uint32_t f0 = img0.first_token;
        const int expected_grid[8] = {
            static_cast<int>(vc.image_token_id), static_cast<int>(vc.image_token_id),
            static_cast<int>(vc.image_token_id), static_cast<int>(vc.image_break_token_id),
            static_cast<int>(vc.image_token_id), static_cast<int>(vc.image_token_id),
            static_cast<int>(vc.image_token_id), static_cast<int>(vc.image_end_token_id),
        };
        for (int i = 0; i < 8; ++i) {
            if (ids[f0 + i] != expected_grid[i]) {
                std::fprintf(stderr, "FAIL: token grid mismatch at %d: got %d expected %d\n", i,
                             ids[f0 + i], expected_grid[i]);
                return 1;
            }
        }

        // Direct vision tower forward pass on img0.
        const std::int32_t out_h = static_cast<std::int32_t>(vc.out_hidden_size);
        const std::int32_t nm    = img0.merged_tokens();
        const std::uint64_t ws   = execution::vision_workspace_bytes(model->config(), 24);
        DeviceArena arena(static_cast<std::size_t>(ws + (32ULL << 20)));
        Tensor out_dev = arena.alloc(DType::BF16, {out_h, nm});
        execution::VisionImageInput v_in{
            .patch_height = img0.patch_height,
            .patch_width  = img0.patch_width,
            .patches      = *img0.patches,
        };
        execution::encode_vision_image(parameters, model->config(), v_in, out_dev, arena, device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));

        std::vector<__nv_bfloat16> h_out(static_cast<std::size_t>(out_h) * nm);
        CUDA_CHECK(cudaMemcpy(h_out.data(), out_dev.data, h_out.size() * 2, cudaMemcpyDeviceToHost));

        // Verify interleaved step-wise encoding produces bit-identical output to whole encoding.
        {
            Tensor step_dev = arena.alloc(DType::BF16, {out_h, nm});
            CUDA_CHECK(cudaMemsetAsync(step_dev.data, 0, step_dev.bytes(), device.stream));
            execution::VisionStepProgress prog;
            int steps = 0;
            while (!execution::encode_vision_image_step(parameters, model->config(), v_in, step_dev,
                                                        arena, prog, 4, device.stream)) {
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                ++steps;
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            ++steps;
            std::vector<__nv_bfloat16> h_step(h_out.size());
            CUDA_CHECK(cudaMemcpy(h_step.data(), step_dev.data, h_step.size() * 2,
                                  cudaMemcpyDeviceToHost));
            if (steps <= 1 || std::memcmp(h_out.data(), h_step.data(), h_out.size() * 2) != 0) {
                std::fprintf(stderr, "FAIL: stepped Pixtral vision encoding differed from whole (steps=%d)\n",
                             steps);
                return 1;
            }
            std::printf("stepped_vision_parity: PASS (%d steps, bit-identical)\n", steps);
        }
        double norm_sq = 0.0;
        std::vector<float> f_out(h_out.size());
        for (std::size_t i = 0; i < h_out.size(); ++i) {
            const float v = __bfloat162float(h_out[i]);
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL: non-finite vision embedding at %zu\n", i);
                return 1;
            }
            f_out[i] = v;
            norm_sq += static_cast<double>(v) * v;
        }
        const double rms = std::sqrt(norm_sq / static_cast<double>(h_out.size()));
        std::printf("nemochonk vision_tower (84x56 -> %d merged tokens x %d): rms=%.5f\n", nm, out_h, rms);
        if (rms < 1e-4 || rms > 1e3) {
            std::fprintf(stderr, "FAIL: implausible vision embedding rms %.5f\n", rms);
            return 1;
        }
        if (const char* dump_path = std::getenv("INFERNIX_VISION_DUMP_OUT");
            dump_path != nullptr && *dump_path != '\0') {
            std::ofstream ofs(dump_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(f_out.data()),
                      static_cast<std::streamsize>(f_out.size() * sizeof(float)));
            std::printf("dumped vision embeddings to %s\n", dump_path);
        }

        // Verify Program prefix-cache isolation across p0 (pattern 0) vs p1 (pattern 1) vs p0 2-turn follow-up.
        ProgramOptions popt;
        popt.max_context     = 256;
        popt.max_concurrency = 2;
        popt.prefill_chunk   = 64;
        popt.enable_vision   = true;
        popt.vision_max_patches = 256;
        popt.context_cache_enabled = true;
        popt.fast_paths.free_cache_resume = true;
        Program program(parameters, device, popt);

        runtime::ResolvedExecutionOptions ro;
        ro.sampling.temperature  = 0.0F;
        ro.sampling.seed         = 1;
        ro.requested_output_tokens = 4;
        ro.allow_prefix_reuse    = true;

        auto run_prefill = [&](PreparedPrompt prompt) -> std::uint32_t {
            RequestBasePlan base = program.plan_request(std::move(prompt), ro);
            const auto srcs      = program.hybrid_sources(base, nullptr);
            const std::uint32_t reused = srcs.front().reused_tokens;
            const auto bres = program.start_binding(base, runtime::LaneId{0}, srcs.front());
            if (!bres.reserved) { throw std::runtime_error("binding failed"); }
            const auto bound = program.poll_context({});
            const SequenceHandle seq = *bound.sequence;
            const std::vector<ExecutionUnit> units = {{seq, ExecutionUnitKind::Prefill, 0}};
            std::optional<PendingBatch> cur;
            for (;;) {
                (void)program.reserve_units(units);
                auto step = program.advance_prefill(seq);
                if (step.complete) {
                    cur.emplace(std::move(*step.pending));
                    break;
                }
            }
            std::vector<runtime::CommitDecision> dec(1);
            dec[0].accepted_tokens = 1;
            dec[0].terminal        = true;
            (void)program.commit(std::move(*cur), dec);
            (void)program.finish(seq);
            return reused;
        };

        PromptInput followup = image_prompt(raw0, "Question one.");
        {
            ChatMessage a;
            a.role = ChatRole::Assistant;
            MessagePart ap;
            ap.kind = MessagePartKind::Text;
            ap.text = "Short answer.";
            a.parts.push_back(std::move(ap));
            followup.messages.push_back(std::move(a));
            ChatMessage u2;
            u2.role = ChatRole::User;
            MessagePart up2;
            up2.kind = MessagePartKind::Text;
            up2.text = "Follow-up question.";
            u2.parts.push_back(std::move(up2));
            followup.messages.push_back(std::move(u2));
        }

        const std::uint32_t r0 = run_prefill(frontend.prepare(image_prompt(raw0, "Question one.")));
        const std::uint32_t r1 = run_prefill(frontend.prepare(image_prompt(raw1, "Question one.")));
        const std::uint32_t r2 = run_prefill(frontend.prepare(followup));
        std::printf("prefix_reuse: first=%u different_img_same_size=%u same_img_followup=%u\n", r0, r1, r2);
        if (r0 != 0) {
            std::fprintf(stderr, "FAIL: cold image prompt reported reused=%u\n", r0);
            return 1;
        }
        if (r1 != 0) {
            std::fprintf(stderr, "FAIL: different image of same resolution collided in prefix cache (reused=%u)\n", r1);
            return 1;
        }
        if (r2 == 0) {
            std::fprintf(stderr, "FAIL: identical image follow-up did not hit prefix cache\n");
            return 1;
        }

        std::printf("nemochonk vision real test: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
