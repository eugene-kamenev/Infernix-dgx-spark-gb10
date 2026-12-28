// The scripted server's Program (models/hy4_flash/scripted/models/hy4_flash/program/program.h). Replies come
// from the JSON list in INFERNIX_HY4_FLASH_REPLIES: {"match", "reply", "reasoning", "repeat", "reasoning_repeat"}. The rule
// whose `match` occurs last in the decoded prompt wins. Tool tags in a reply (<tool_call>, ...) are
// control tokens; "{turns}" becomes the number of turns the prompt opens, so a forged one would show.

#include "models/hy4_flash/program/program.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace infernix::models::hy4_flash {
namespace {
constexpr float kFloor = -40.0F, kChosen = 10.0F; // e^-55 for any other token at temperature 0.9
constexpr auto kStep = std::chrono::milliseconds(3);
} // namespace

ScriptedProgram::ScriptedProgram(const execution::Parameters& parameters, ProgramOptions options,
                                 const DeviceContext& device)
    : options_(std::move(options)), conversations_(options_.conversations, options_.checkpoints), stream_(device.stream),
      vocab_(static_cast<std::int32_t>(parameters.config().vocab_size)),
      values_(static_cast<std::size_t>(vocab_), kFloor), logits_(static_cast<std::size_t>(vocab_) * 4 * execution::kMaxVerifyRows),
      hidden_(static_cast<std::size_t>(kHidden) * 2 * options_.prefill_chunk),
      engram_(parameters.config(), parameters.model().token_map(), options_.engram_volume,
              parameters.config().engram.layers.front().layer + 1, static_cast<std::int32_t>(options_.prefill_chunk)) {
    resources_.tokenizer_json         = parameters.model().resource("tokenizer.json");
    resources_.tokenizer_config_json  = parameters.model().resource("tokenizer_config.json");
    resources_.generation_config_json = parameters.model().resource("generation_config.json");
    parse_resources(resources_, parameters.config().vocab_size);
    const char* path = std::getenv("INFERNIX_HY4_FLASH_REPLIES");
    std::ifstream file(path == nullptr ? "" : path);
    if (!file) { throw std::runtime_error("INFERNIX_HY4_FLASH_REPLIES must name the reply list"); }
    for (const auto& rule : nlohmann::json::parse(file)) {
        rules_.push_back({rule.at("match"), rule.value("reasoning", std::string()), rule.at("reply"),
                          rule.value("repeat", 1U), rule.value("reasoning_repeat", 1U)});
    }
}

// As Program and Forward: the rows of `tokens` after the committed ones, or the read's error.
void ScriptedProgram::read_engram(std::span<const std::int32_t> tokens) {
    const std::size_t n = std::min<std::size_t>(tokens_.size(), kEngramHistory);
    const auto ticket   = engram_.request(std::span<const std::int32_t>(tokens_).last(n), tokens);
    (void)engram_.rows(ticket, 0);
}

// An engine fault on demand: a kind of error no caller foresees.
void ScriptedProgram::fault(const char* word, std::span<const std::int32_t> tokens) const {
    std::string text; // of the bare pieces: a pass may end inside a character, which decode() refuses
    for (const std::int32_t token : tokens) { text += resources_.tokenizer->decoded_token(token).bytes; }
    if (text.find(word) != std::string::npos) {
        throw std::logic_error(std::string("scripted ") + word);
    }
}

std::int32_t ScriptedProgram::begin_prompt(std::span<const std::int32_t> prompt, std::int32_t boundary, bool reuse) {
    if (prompt.empty() || prompt.size() > options_.max_context) {
        throw std::invalid_argument("scripted program: the prompt does not fit max_context");
    }
    fault("fault:begin", prompt);
    const auto choice = conversations_.choose(prompt, reuse);
    conversations_.begin(choice, prompt);
    active_ = choice.slot;
    prompt_.assign(prompt.begin(), prompt.end());
    tokens_.assign(prompt.begin(), prompt.begin() + choice.length);
    provisional_.clear();
    reply_.clear();
    next_       = 0;
    chosen_     = false;
    prompt_end_ = static_cast<std::int32_t>(prompt.size());
    boundary_   = boundary;
    return choice.length;
}

execution::ForwardResult ScriptedProgram::read_pass() {
    const std::int32_t at = length(), n = next_pass(at, prompt_end_, static_cast<std::int32_t>(options_.prefill_chunk), boundary_);
    const auto now = std::span<const std::int32_t>(prompt_).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(n));
    read_engram(now);
    fault("fault:prefill", now);
    tokens_.insert(tokens_.end(), now.begin(), now.end());
    conversations_.extend(active_, now);
    if (unread() == 0 || length() == boundary_ || conversations_.due(active_)) {
        (void)conversations_.add(active_, length(), length() == boundary_);
    }
    std::this_thread::sleep_for(kStep);
    execution::ForwardResult result;
    result.hidden = Tensor(hidden_.p, DType::BF16, {kHidden, n});
    return result;
}

execution::ForwardResult ScriptedProgram::decode(std::span<const std::int32_t> tokens) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(execution::kMaxVerifyRows)) {
        throw std::invalid_argument("scripted program: a decode pass holds 1..8 tokens");
    }
    read_engram(tokens);
    if (next_ >= 5) { fault("fault:decode", tokens_); }
    provisional_.assign(tokens.begin(), tokens.end());
    std::this_thread::sleep_for(kStep);
    execution::ForwardResult result;
    result.hidden = Tensor(hidden_.p, DType::BF16, {kHidden, static_cast<std::int32_t>(tokens.size())});
    return result;
}

void ScriptedProgram::commit(std::int32_t rows) {
    for (std::int32_t i = 0; i < rows; ++i) {
        const TokenId token = provisional_.at(static_cast<std::size_t>(i));
        tokens_.push_back(token);
        const std::size_t next = after(next_, token);
        if (next == next_ && (token == 100 || token == 101)) { // the scripted drafter's wrong tokens
            throw std::logic_error("scripted program: a draft that was not drawn became part of the text");
        }
        next_ = next;
    }
    provisional_.clear();
    prompt_end_ = length();
}

std::size_t ScriptedProgram::after(std::size_t next, TokenId token) const {
    if (next < reply_.size() && token == reply_[next]) { return next + 1; }
    if (token == resources_.controls.end_think) { // the Engine closed the reasoning itself
        while (next < reply_.size() && reply_[next++] != token) {}
    }
    return next;
}

std::vector<TokenId> ScriptedProgram::upcoming(TokenId last, std::int32_t count) const {
    std::vector<TokenId> out;
    for (std::size_t next = after(next_, last); out.size() < static_cast<std::size_t>(count); ++next) {
        out.push_back(next < reply_.size() ? reply_[next] : resources_.controls.end);
    }
    return out;
}

std::vector<TokenId> ScriptedProgram::tokens_of(std::string text) const {
    for (const char* tag : {"tool_calls", "tool_call", "arg_key", "arg_value"}) {
        for (const std::string open : {"<", "</"}) {
            const std::string from = open + tag + ">", to = open + tag + resources_.control_suffix + ">";
            for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size()) {
                text.replace(at, from.size(), to);
            }
        }
    }
    return resources_.tokenizer->encode(text);
}

void ScriptedProgram::choose_reply() {
    const std::string prompt = resources_.tokenizer->decode(tokens_, {});
    const Rule* best         = nullptr;
    std::size_t last         = 0;
    for (const Rule& rule : rules_) {
        const std::size_t at = prompt.rfind(rule.match);
        if (at != std::string::npos && (best == nullptr || at > last)) {
            best = &rule;
            last = at;
        }
    }
    std::string reasoning = best == nullptr ? "Thinking." : best->reasoning;
    std::string reply;
    if (best == nullptr) {
        reply = "OK.";
    } else {
        for (std::uint32_t i = 0; i < best->repeat; ++i) { reply += best->reply; }
        for (std::uint32_t i = 1; i < best->reasoning_repeat; ++i) { reasoning += best->reasoning; }
    }
    if (const std::size_t at = reply.find("{turns}"); at != std::string::npos) {
        reply.replace(at, 7, std::to_string(std::ranges::count(tokens_, resources_.controls.start)));
    }
    if (tokens_.back() == resources_.controls.begin_think) {
        reply_ = tokens_of(reasoning);
        reply_.push_back(resources_.controls.end_think);
    }
    const std::vector<TokenId> answer = tokens_of(reply);
    reply_.insert(reply_.end(), answer.begin(), answer.end());
    reply_.push_back(resources_.controls.end);
    chosen_ = true;
}

// After a prompt pass, one row: the reply's first token. After a decode pass, what follows each of its rows.
Tensor ScriptedProgram::logits(const Tensor&, std::int32_t first, std::int32_t columns) {
    const auto rows = static_cast<std::int32_t>(provisional_.size());
    if (rows == 0 ? columns != 1 : first < 0 || columns < 1 || first + columns > rows) {
        throw std::logic_error("scripted program: logits of rows the last pass does not have");
    }
    if (!chosen_) { choose_reply(); }
    std::size_t next = next_;
    for (std::int32_t r = 0; r < std::max(rows, 1); ++r) {
        if (rows != 0) { next = after(next, provisional_[static_cast<std::size_t>(r)]); }
        if (r < first && rows != 0) { continue; }
        if (rows != 0 && r >= first + columns) { break; }
        const TokenId token = next < reply_.size() ? reply_[next] : resources_.controls.end;
        values_[static_cast<std::size_t>(token)] = kChosen;
        logits_.copy_from_host(values_.data(), values_.size() * 4, (rows == 0 ? 0U : static_cast<std::size_t>(r - first)) * values_.size() * 4);
        values_[static_cast<std::size_t>(token)] = kFloor;
    }
    return Tensor(logits_.p, DType::FP32, {vocab_, columns});
}

} // namespace infernix::models::hy4_flash
