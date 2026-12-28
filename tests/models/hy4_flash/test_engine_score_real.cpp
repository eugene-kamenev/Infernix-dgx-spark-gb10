// Causal scoring through the public Engine on the real model (INFERNIX_HY4_ARTIFACT; its Engram volume beside it): a window's
// scores do not depend on what was scored before, on the first target or on what else is asked for, and a window that is
// refused leaves the next one alone.

#include "hy4_flash_fixtures.h"
#include "infernix/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL " << what << '\n', ++failures; }
}

// The opening of the Gettysburg Address (public domain).
constexpr const char* kAddress =
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and "
    "dedicated to the proposition that all men are created equal.\n"
    "\n"
    "Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can"
    " long endure. We are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a "
    "final resting place for those who here gave their lives that that nation might live. It is altogether fitting and "
    "proper that we should do this.\n"
    "\n"
    "But, in a larger sense, we can not dedicate -- we can not consecrate -- we can not hallow -- this ground. The brave "
    "men, living and dead, who struggled here, have consecrated it, far above our poor power to add or detract. The world "
    "will little note, nor long remember what we say here, but it can never forget what they did here.\n";
constexpr std::size_t kAddressTokens = 196;
constexpr double kReferenceLoss = 0.1603, kReferenceRight = 0.9692;

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_HY4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        return infernix::test::hy4_flash::skip("INFERNIX_HY4_ARTIFACT is not set");
    }
    try {
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        options.purpose       = infernix::EnginePurpose::CausalScoring;
        options.max_context   = 2048;
        options.prefill_chunk = 1024;
        // What a start will take, priced without loading: the same Engine for replies has no Scorer.
        auto replies                   = options;
        replies.purpose                = infernix::EnginePurpose::Generation;
        replies.speculative.backend_off = true;
        const auto workspace = [](const infernix::EngineOptions& asked) { return infernix::Engine::plan(asked).vram.workspace_bytes.value(); };
        const std::uint64_t with = workspace(options), without = workspace(replies);

        infernix::Engine engine(options);
        const std::uint64_t logits = std::uint64_t{engine.model_metadata().vocab_size} * 16 * sizeof(float);
        check(with >= without + logits && with < without + logits + (1ULL << 20), "the plan does not count the Scorer's buffers");
        const auto& effective = engine.options();
        check(effective.max_concurrency == 1 && !effective.context_cache.enabled && effective.kv_capacity.explicit_tokens == 2048 &&
                  effective.speculative.backend == infernix::SpeculativeBackend::None,
              "the scoring options were not normalized");

        std::string text;
        std::vector<infernix::TokenId> tokens;
        for (int i = 0; tokens.size() < 2048; ++i) {
            text += "Window " + std::to_string(i * 37 % 101) + " scores each token from the rows before it, starting from an empty state.\n";
            tokens = engine.tokenize_text(text);
        }
        tokens.resize(2048);
        const auto longest = tokens;
        tokens.resize(1537); // passes of 1,024 and 512 rows

        constexpr std::uint32_t kFirst = 513, kTop = 32; // above 16 ops::top_logprobs has target_logprobs' normalizer to the last bit
        const auto all = engine.score_tokens(tokens, 1).logprobs;
        check(all.size() == 1536 && std::ranges::all_of(all, [](float x) { return std::isfinite(x) && x <= 0.0F; }), "the scores of the whole window");
        const std::vector<float> suffix(all.begin() + kFirst - 1, all.end());
        // A shorter window between: 699 rows are read, by the same wide kernels.
        const auto part = engine.score_tokens({tokens.begin(), tokens.begin() + 700}, 1).logprobs;
        check(part.size() == 699 && std::equal(part.begin(), part.end(), all.begin()), "a window's scores depend on the tokens after them");
        check(engine.score_tokens(tokens, kFirst).logprobs == suffix, "the scores depend on the first target or on the window before");

        // Against the FP32 reference (the transformers modules on this artifact's weights): its mean loss over kAddress, and how
        // often its first choice is the next token.
        const auto loss = [](std::span<const float> x) { return -std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size()); };
        const auto address = engine.tokenize_text(kAddress);
        const auto read    = engine.score_tokens(address, 1, {.top_k = 1});
        std::size_t right  = 0;
        for (std::size_t i = 0; i < read.logprobs.size(); ++i) { right += read.top_ids[i] == address[i + 1]; }
        const double share = static_cast<double>(right) / static_cast<double>(read.logprobs.size());
        std::cout << "mean loss " << loss(read.logprobs) << " (reference " << kReferenceLoss << "), first choices right " << share
                  << " (" << kReferenceRight << ") over " << address.size() << " tokens\n";
        check(address.size() == kAddressTokens && std::abs(loss(read.logprobs) - kReferenceLoss) <= 0.1 && std::abs(share - kReferenceRight) <= 0.05,
              "the scores are not the reference's");
        // The longest window, the shortest, one read by the narrow kernels, and one whose last pass would be 30 rows and is made
        // longer. Other passes round in another order.
        for (const std::size_t n : {2048, 1055, 40, 2}) {
            const auto x     = engine.score_tokens({longest.begin(), longest.begin() + static_cast<std::ptrdiff_t>(n)}, 1).logprobs;
            const auto known = std::min(x.size(), all.size());
            const double off = std::abs(loss(std::span(x).first(known)) - loss(std::span(all).first(known)));
            std::cout << "window of " << n << ": mean loss differs by " << off << '\n';
            check(x.size() == n - 1 && std::ranges::all_of(x, [](float v) { return std::isfinite(v) && v <= 0.0F; }), "the scores of another window length");
            check(off <= 0.05 || n == 2, "another window length changes the mean loss");
        }

        infernix::ScoreOptions asked;
        asked.top_k            = kTop;
        asked.logits_positions = {0, 500, 1023};
        const auto top         = engine.score_tokens(tokens, kFirst, asked);
        const std::size_t vocabulary = engine.model_metadata().vocab_size;
        check(top.logprobs == suffix, "asking for top tokens changes the scores");
        check(top.top_ids.size() == suffix.size() * kTop && top.logits.size() == 3 * vocabulary, "the shapes of the top tokens and logits");
        for (std::size_t i = 0; failures == 0 && i < suffix.size(); ++i) {
            const auto ids    = std::span(top.top_ids).subspan(i * kTop, kTop);
            const auto values = std::span(top.top_logprobs).subspan(i * kTop, kTop);
            const auto target = std::ranges::find(ids, tokens[kFirst + i]);
            check(std::ranges::is_sorted(values, std::greater<>()), "the top tokens are not in order");
            check(target == ids.end() ? suffix[i] <= values.back() : suffix[i] == values[static_cast<std::size_t>(target - ids.begin())],
                  "a target's score and the top tokens disagree");
        }
        for (std::size_t i = 0; failures == 0 && i < 3; ++i) {
            const auto row    = std::span(top.logits).subspan(i * vocabulary, vocabulary);
            const auto most   = std::ranges::max_element(row);
            double sum        = 0;
            for (const float z : row) { sum += std::exp(static_cast<double>(z) - *most); }
            const std::size_t at = asked.logits_positions[i];
            check(most - row.begin() == top.top_ids[at * kTop] && std::abs(-std::log(sum) - top.top_logprobs[at * kTop]) <= 2e-4,
                  "the logits and the top token disagree");
        }
        const auto named = engine.score_tokens(tokens, kFirst, {.candidates_per_position = kTop, .candidates = top.top_ids});
        check(named.logprobs == suffix && named.candidate_logprobs == top.top_logprobs, "the top tokens named as candidates score differently");

        const auto refused = [&](std::vector<infernix::TokenId> window, infernix::ScoreOptions invalid) {
            try {
                (void)engine.score_tokens(std::move(window), kFirst, std::move(invalid));
            } catch (const std::invalid_argument&) {
                return true;
            } catch (const std::out_of_range&) { return true; } // the frontend's, for a token
            return false;
        };
        check(refused(tokens, {.top_k = infernix::kMaximumScoreTopTokens + 1}), "257 top tokens were accepted");
        check(refused(tokens, {.candidates_per_position = 1, .candidates = std::vector<infernix::TokenId>(suffix.size(), -1)}),
              "a negative candidate was accepted");
        check(refused(tokens, {.prompt_hidden_states = true}), "hidden states were accepted");
        auto foreign = tokens;
        foreign[9]   = static_cast<infernix::TokenId>(vocabulary);
        check(refused(foreign, {}), "a token outside the vocabulary was accepted");
        check(engine.score_tokens(tokens, kFirst).logprobs == suffix, "a refused window changes the next one");
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Hy4.1 Flash scoring, real model\n";
    return failures == 0 ? 0 : 1;
}
