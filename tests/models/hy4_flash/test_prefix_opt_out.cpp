// A prompt that opts out of prefix reuse (Engine::prepare_tokens(..., false), or a request's allow_prefix_reuse) takes
// nothing over from a kept prompt and is not kept for a later one, as for the other models; whatever way it ends.
// Neither is a window that fails while it is scored. The real engine_program.cpp over held_prompts/, which computes nothing. Exit 77 without a device (its buffers).

#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "models/hy4_flash/program/engine_program.h"
#include "synthetic_tokenizer.h"
#include "test_support.h"

#include <cuda_runtime.h>

using namespace infernix;
using namespace infernix::models::hy4_flash;
namespace fixture = infernix::models::hy4_flash::testing;

namespace {

enum class End { Finish, Failure };

class Suite {
public:
    fixture::Checks check;

    explicit Suite(DeviceContext& device)
        : parameters_{config(source_)},
          program_(parameters_, device, {.max_context = 4096, .prefill_chunk = 256, .conversations = 3, .checkpoints = 4}, {}) {}

    // How many tokens of the prompt (2000 of `letter`) were taken over; it is given up after its first pass.
    std::uint32_t read(char letter, bool identity, bool allowed = true, End end = End::Finish) {
        runtime::ResolvedExecutionOptions options;
        options.requested_output_tokens = 4;
        options.allow_prefix_reuse      = allowed;
        const auto base    = program_.plan_request(frontend_.prepare_tokens(std::vector<TokenId>(2000, letter), identity), options);
        const auto sources = program_.hybrid_sources(base, nullptr);
        if (!program_.start_binding(base, runtime::LaneId{0}, sources.front())) { throw std::runtime_error("the prompt was not bound"); }
        const auto progress = program_.poll_context({});
        (void)program_.advance_prefill(*progress.sequence);
        if (end == End::Finish) {
            (void)program_.finish(*progress.sequence);
        } else if (!program_.recover_after_failure()) {
            throw std::runtime_error("no recovery");
        }
        return sources.front().reused_tokens;
    }

    // A window whose head fails after its first pass was read. True when it was refused as such, and leaves nothing behind.
    bool failed_score(DeviceContext& device) {
        execution::Parameters parameters{config(source_)};
        parameters.output_head = {.qtype = QType::BF16, .n = static_cast<std::int32_t>(source_.value.public_token_count), .k = kHidden};
        EngineProgram scoring(parameters, device, {.max_context = 4096, .prefill_chunk = 256, .conversations = 3, .checkpoints = 4}, {}, {}, true);
        const std::vector<TokenId> window(2000, 'a');
        for (int again = 0; again < 2; ++again) { // the second finds an idle Program
            try {
                (void)scoring.causal_score(frontend_.prepare_tokens(window, false), 1, {});
                return false;
            } catch (const std::invalid_argument&) {}
        }
        runtime::ResolvedExecutionOptions options;
        options.requested_output_tokens = 4;
        return scoring.hybrid_sources(scoring.plan_request(frontend_.prepare_tokens(window, true), options), nullptr).front().reused_tokens == 0;
    }

private:
    fixture::SyntheticTokenizer source_;
    Frontend frontend_{source_.value, FrontendOptions{}};
    execution::Parameters parameters_;
    EngineProgram program_;

    static Config config(const fixture::SyntheticTokenizer& source) {
        Config out;
        out.vocab_size              = source.value.public_token_count;
        out.max_position_embeddings = 8192;
        return out;
    }
};

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return infernix::test::hy4_flash::skip_without_device(); }
    try {
        DeviceContext device(0);
        Suite s(device);
        s.check(s.read('a', true) == 0 && s.read('a', true) > 0, "an ordinary prompt is kept and taken over");
        s.check(s.read('a', false) == 0, "an opted-out prompt takes nothing over");
        s.check(s.read('a', true) > 0, "what was kept before it stays");
        for (const End end : {End::Finish, End::Failure}) {
            const std::string how = end == End::Finish ? " that finished" : " that failed";
            s.check(s.read('b', false, true, end) == 0 && s.read('b', true) == 0, "nothing of an opted-out prompt is kept" + how);
            s.check(s.read('c', true, false, end) == 0 && s.read('c', true) == 0, "nor of a request without prefix reuse" + how);
            s.check(s.read('b', true) > 0, "a later ordinary prompt is kept again" + how);
            for (const char other : {'d', 'e', 'f'}) { (void)s.read(other, true); } // pushes b and c out for the next round
        }
        s.check(s.failed_score(device), "a window that fails while it is scored leaves nothing behind");
        return s.check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
