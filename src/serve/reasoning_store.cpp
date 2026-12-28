#include "serve/reasoning_store.h"

#include "models/qwen3_5/frontend/reasoning_loop.h"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace infernix::serve {
namespace {

bool lacks_reasoning(const ChatTurn& turn) {
    return turn.role == ChatRole::Assistant && !turn.tool_calls.empty() && turn.reasoning_content.empty();
}

bool periodic_tail_ignoring_control_suffix(std::string_view text) {
    if (models::qwen3_5::periodic_tail(text)) { return true; }
    // `reasoning-loop = conclude` appends a short thinking-control paragraph/line inside the
    // reasoning channel before closing thinking. Re-check `periodic_tail` with one trailing
    // control paragraph (<= 512 B) or line (<= 256 B) removed so replayed non-tool/Anthropic turns
    // remain detected even when not tombstoned by tool-call id.
    constexpr std::size_t kMaxControlParagraphBytes = 512U;
    constexpr std::size_t kMaxControlLineBytes      = 256U;
    std::string_view trimmed = text;
    while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r' ||
                                trimmed.back() == ' ' || trimmed.back() == '\t')) {
        trimmed.remove_suffix(1);
    }
    const auto check_prefix = [&](std::size_t cut) {
        std::string_view prefix = trimmed.substr(0, cut);
        if (models::qwen3_5::periodic_tail(prefix)) { return true; }
        while (!prefix.empty() && (prefix.back() == '\r' || prefix.back() == '\n')) {
            prefix.remove_suffix(1);
        }
        return !prefix.empty() && models::qwen3_5::periodic_tail(prefix);
    };
    const std::size_t para_pos = trimmed.rfind("\n\n");
    if (para_pos != std::string_view::npos &&
        trimmed.size() - (para_pos + 2U) <= kMaxControlParagraphBytes && check_prefix(para_pos)) {
        return true;
    }
    const std::size_t line_pos = trimmed.rfind('\n');
    if (line_pos != std::string_view::npos &&
        trimmed.size() - (line_pos + 1U) <= kMaxControlLineBytes && check_prefix(line_pos)) {
        return true;
    }
    return false;
}

bool reasoning_has_loop(std::string_view text) {
    if (text.size() < 64U) { return false; }
    if (periodic_tail_ignoring_control_suffix(text)) { return true; }
    std::string partial;
    std::vector<std::uint64_t> words;
    words.reserve(std::min<std::size_t>(text.size() / 4U + 16U, models::qwen3_5::kLoopHistoryWords));
    models::qwen3_5::append_words(text, partial, words);
    if (!partial.empty()) { models::qwen3_5::append_words(" ", partial, words); }
    if (words.size() > models::qwen3_5::kLoopHistoryWords) {
        words.erase(words.begin(),
                    words.end() - static_cast<std::ptrdiff_t>(models::qwen3_5::kLoopHistoryWords));
    }
    return models::qwen3_5::repeated_passage_coverage(words) >= models::qwen3_5::kLoopCoverage;
}

std::uint64_t fnv1a_64(std::string_view text) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const char c : text) {
        h ^= static_cast<unsigned char>(c);
        h *= 0x100000001b3ULL;
    }
    return h;
}

} // namespace

ReasoningStore::ReasoningStore(std::size_t max_responses, std::size_t max_bytes)
    : max_responses_(max_responses), max_bytes_(max_bytes) {}

void ReasoningStore::remember(std::span<const std::string> call_ids, const std::string& reasoning) {
    if (call_ids.empty() || reasoning.empty() || reasoning.size() > max_bytes_ || max_responses_ == 0) { return; }
    std::lock_guard lock(mutex_);
    for (const std::string& id : call_ids) { looped_ids_.erase(id); }
    while (!order_.empty() && (order_.size() >= max_responses_ || bytes_ + reasoning.size() > max_bytes_)) {
        const Entry& oldest = order_.front();
        for (const std::string& id : oldest.ids) {
            const auto it = by_id_.find(id);
            if (it != by_id_.end() && it->second == order_.begin()) { by_id_.erase(it); }
        }
        bytes_ -= oldest.reasoning.size();
        order_.pop_front();
    }
    order_.push_back(Entry{.ids = std::vector<std::string>(call_ids.begin(), call_ids.end()), .reasoning = reasoning});
    bytes_ += reasoning.size();
    const auto entry = std::prev(order_.end());
    for (const std::string& id : entry->ids) { by_id_[id] = entry; }
}

void ReasoningStore::mark_looped(std::span<const std::string> call_ids) {
    if (call_ids.empty() || max_responses_ == 0) { return; }
    std::lock_guard lock(mutex_);
    for (const std::string& id : call_ids) { by_id_.erase(id); }
    while (looped_order_.size() >= max_responses_) {
        for (const std::string& id : looped_order_.front()) {
            const auto it = looped_ids_.find(id);
            if (it != looped_ids_.end() && it->second == looped_order_.begin()) { looped_ids_.erase(it); }
        }
        looped_order_.pop_front();
    }
    looped_order_.emplace_back(call_ids.begin(), call_ids.end());
    const auto entry = std::prev(looped_order_.end());
    for (const std::string& id : *entry) { looped_ids_[id] = entry; }
}

ReasoningRestore ReasoningStore::restore(std::vector<ChatTurn>& turns,
                                         std::vector<std::size_t>* restored_indices) const {
    ReasoningRestore out;
    std::lock_guard lock(mutex_);
    for (std::size_t idx = 0; idx < turns.size(); ++idx) {
        ChatTurn& turn = turns[idx];
        if (!lacks_reasoning(turn)) { continue; }
        ++out.missing;
        const auto first = by_id_.find(turn.tool_calls.front().id);
        if (first == by_id_.end()) { continue; }
        bool same = true;
        for (const ToolCall& call : turn.tool_calls) {
            const auto it = by_id_.find(call.id);
            same          = same && it != by_id_.end() && it->second == first->second;
        }
        if (!same) { continue; }
        turn.reasoning_content = first->second->reasoning;
        ++out.restored;
        if (restored_indices != nullptr) { restored_indices->push_back(idx); }
    }
    return out;
}

std::size_t ReasoningStore::strip_looped(std::vector<ChatTurn>& turns) const {
    std::size_t stripped = 0;
    std::lock_guard lock(mutex_);
    if (looped_ids_.empty()) { return 0; }
    for (ChatTurn& turn : turns) {
        if (turn.role != ChatRole::Assistant || turn.tool_calls.empty() || turn.reasoning_content.empty()) {
            continue;
        }
        const bool is_looped = std::any_of(turn.tool_calls.begin(), turn.tool_calls.end(),
                                           [&](const ToolCall& call) { return looped_ids_.contains(call.id); });
        if (is_looped) {
            turn.reasoning_content.clear();
            ++stripped;
        }
    }
    return stripped;
}

std::size_t ReasoningStore::responses() const {
    std::lock_guard lock(mutex_);
    return order_.size();
}

std::size_t strip_looped_reasoning(std::vector<ChatTurn>& turns,
                                   std::span<const ChatTurn> prior_context) {
    constexpr std::size_t kMinCloneBytes  = 128U;
    constexpr std::size_t kPrefixCloneLen = 512U;
    std::unordered_set<std::uint64_t> seen_exact;
    std::unordered_set<std::uint64_t> seen_prefix;
    const auto record_seen = [&](std::string_view text) -> bool {
        if (text.size() < kMinCloneBytes) { return false; }
        bool duplicate = !seen_exact.insert(fnv1a_64(text)).second;
        if (text.size() >= kPrefixCloneLen) {
            if (!seen_prefix.insert(fnv1a_64(text.substr(0, kPrefixCloneLen))).second) {
                duplicate = true;
            }
        }
        return duplicate;
    };
    for (const ChatTurn& turn : prior_context) {
        if (turn.role != ChatRole::Assistant || turn.reasoning_content.empty()) { continue; }
        const std::string_view text = turn.reasoning_content;
        if (!reasoning_has_loop(text)) { (void)record_seen(text); }
    }
    std::size_t stripped = 0;
    for (ChatTurn& turn : turns) {
        if (turn.role != ChatRole::Assistant || turn.reasoning_content.empty()) { continue; }
        const std::string_view text = turn.reasoning_content;
        const bool drop             = reasoning_has_loop(text) || record_seen(text);
        if (drop) {
            turn.reasoning_content.clear();
            ++stripped;
        }
    }
    return stripped;
}

std::size_t count_missing_reasoning(const std::vector<ChatTurn>& turns) {
    std::size_t missing = 0;
    for (const ChatTurn& turn : turns) { missing += lacks_reasoning(turn) ? 1 : 0; }
    return missing;
}

} // namespace infernix::serve
