#include "models/hy4_flash/program/scoring.h"

#include "core/device.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "models/hy4_flash/execution/forward.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::hy4_flash {
namespace {

constexpr std::size_t kNoWorkspace = 256;

std::uint64_t logit_bytes(std::int32_t vocabulary) {
    return static_cast<std::uint64_t>(vocabulary) * Scorer::kColumns * sizeof(float);
}

} // namespace

// In mapped memory, which the device reads and writes in place; add() waits for each call.
struct Scorer::Words {
    static constexpr std::size_t kMost = std::size_t{kColumns} * kMaximumScoreTopTokens;
    std::int32_t targets[kColumns], top_ids[kMost], candidates[kMost];
    float logprobs[kColumns], top_logprobs[kMost], candidate_logprobs[kMost];
};

Scorer::Scorer(const Weight& output_head)
    : head_(output_head), vocabulary_(static_cast<std::int32_t>(output_head.n)),
      policy_(ops::linear_column_invariant_route(head_.qtype, head_.n, head_.k) ? ops::LinearPolicy::A16ColumnInvariant
                                                                                : ops::LinearPolicy::A16Only),
      columns_(ops::column_invariant(policy_) ? kColumns : execution::kMaxVerifyRows), logits_(logit_bytes(vocabulary_)),
      workspace_(kNoWorkspace), words_(sizeof(Words)) {}

std::uint64_t Scorer::device_bytes(std::int32_t vocabulary) { return logit_bytes(vocabulary) + kNoWorkspace + sizeof(Words); }

void Scorer::begin(std::span<const TokenId> tokens, std::uint32_t first_target, const ScoreOptions& options) {
    const auto refuse = [](bool condition, const char* what) {
        if (condition) { throw std::invalid_argument(std::string("hy4_flash: ") + what); }
    };
    refuse(tokens.size() < 2 || first_target == 0 || first_target >= tokens.size(), "a score needs a target with a token before it");
    refuse(options.prompt_hidden_states, "scoring returns no hidden states (prompt_hidden_states)");
    const std::size_t positions = tokens.size() - first_target;
    refuse(options.top_k > kMaximumScoreTopTokens || options.candidates_per_position > kMaximumScoreTopTokens ||
               options.candidates.size() != positions * options.candidates_per_position,
           "the score's top tokens or candidates have an invalid shape");
    refuse(!options.logits_positions.empty() && options.logits_positions.back() >= positions, "a logits position is not scored");
    const auto foreign = [&](TokenId token) { return token < 0 || token >= vocabulary_; };
    refuse(std::ranges::any_of(tokens, foreign) || std::ranges::any_of(options.candidates, foreign), "a token is outside the vocabulary");
    tokens_.assign(tokens.begin(), tokens.end());
    first_target_ = first_target;
    read_         = 0;
    options_      = options;
    result_       = {};
    result_.logprobs.reserve(positions);
    result_.top_ids.reserve(positions * options.top_k);
    result_.top_logprobs.reserve(positions * options.top_k);
    result_.candidate_logprobs.reserve(options.candidates.size());
    result_.logits.reserve(options.logits_positions.size() * static_cast<std::size_t>(vocabulary_));
}

void Scorer::add(const Tensor& hidden, std::int32_t start, cudaStream_t stream) {
    const std::int32_t rows = hidden.ne[1], end = start + rows;
    if (start != read_ || end >= static_cast<std::int32_t>(tokens_.size())) {
        throw std::logic_error("hy4_flash: the scored rows are not the window's next");
    }
    // Row p predicts token p + 1.
    for (std::int32_t row = std::max(start, static_cast<std::int32_t>(first_target_) - 1); row < end; row += columns_) {
        score(hidden.slice(1, row - start, std::min(columns_, end - row)), row + 1, stream);
    }
    read_ = end;
}

void Scorer::score(const Tensor& hidden, std::int32_t target, cudaStream_t stream) {
    const std::int32_t columns = hidden.ne[1];
    const auto top = static_cast<std::int32_t>(options_.top_k), named = static_cast<std::int32_t>(options_.candidates_per_position);
    const std::size_t done = result_.logprobs.size(), wide = static_cast<std::size_t>(columns), v = static_cast<std::size_t>(vocabulary_);
    auto* host   = static_cast<Words*>(words_.data());
    auto* device = static_cast<Words*>(words_.device_data());
    std::copy_n(tokens_.begin() + target, wide, host->targets);
    std::copy_n(options_.candidates.begin() + static_cast<std::ptrdiff_t>(done * options_.candidates_per_position),
                wide * options_.candidates_per_position, host->candidates);

    Tensor logits(logits_.p, DType::FP32, {vocabulary_, columns});
    ops::linear(hidden, head_, logits, policy_, workspace_, stream);
    Tensor logprobs(device->logprobs, DType::FP32, {1, columns});
    ops::target_logprobs(logits, Tensor(device->targets, DType::I32, {1, columns}), vocabulary_, logprobs, stream);
    if (top != 0) {
        Tensor ids(device->top_ids, DType::I32, {top, columns}), values(device->top_logprobs, DType::FP32, {top, columns});
        ops::top_logprobs(logits, vocabulary_, ids, values, stream);
    }
    if (named != 0) {
        Tensor values(device->candidate_logprobs, DType::FP32, {named, columns});
        ops::target_logprobs(logits, Tensor(device->candidates, DType::I32, {named, columns}), vocabulary_, values, stream);
    }
    for (const std::uint32_t position : options_.logits_positions) {
        if (position < done || position >= done + wide) { continue; }
        const std::size_t at = result_.logits.size();
        result_.logits.resize(at + v); // reserved: earlier copies stay where they are
        CUDA_CHECK(cudaMemcpyAsync(result_.logits.data() + at, static_cast<const float*>(logits_.p) + (position - done) * v,
                                   v * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // What is given out must be numbers. The two ops skip a NaN logit nobody asked for, so this finds a broken row or
    // target, not every broken logit.
    const auto finite = [](const float* from, std::size_t n) { return std::all_of(from, from + n, [](float x) { return std::isfinite(x); }); };
    if (!finite(host->logprobs, wide) || !finite(host->top_logprobs, wide * options_.top_k) ||
        !finite(host->candidate_logprobs, wide * options_.candidates_per_position)) {
        throw std::runtime_error("hy4_flash: the logits before token " + std::to_string(target) + " or one of the next " +
                                 std::to_string(columns - 1) + " are not finite");
    }
    const auto take = [](auto& to, const auto* from, std::size_t n) { to.insert(to.end(), from, from + n); };
    take(result_.logprobs, host->logprobs, wide);
    take(result_.top_ids, host->top_ids, wide * options_.top_k);
    take(result_.top_logprobs, host->top_logprobs, wide * options_.top_k);
    take(result_.candidate_logprobs, host->candidate_logprobs, wide * options_.candidates_per_position);
}

ScoreResult Scorer::finish() {
    if (tokens_.empty() || read_ + 1 != static_cast<std::int32_t>(tokens_.size())) {
        throw std::logic_error("hy4_flash: the scored window was not read to its end");
    }
    tokens_.clear();
    return std::move(result_);
}

} // namespace infernix::models::hy4_flash
