#include "models/hy4_flash/program/conversations.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::hy4_flash {
namespace {

constexpr std::int32_t kGrid  = execution::kResumeGrid;
constexpr std::int32_t kReach = execution::kMaxProvisionalRows;

std::int32_t common_length(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    return static_cast<std::int32_t>(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

constexpr std::int32_t on_grid(std::int32_t n) { return n / kGrid * kGrid; }

} // namespace

std::int32_t next_pass(std::int32_t at, std::int32_t end, std::int32_t chunk, std::int32_t boundary) noexcept {
    const bool stop         = boundary >= kLeastBoundary && boundary - at >= kLeastPass && end - boundary >= kLeastPass;
    const std::int32_t rest = (stop ? boundary : end) - at;
    if (rest <= chunk) { return rest; }
    return rest - chunk < kLeastPass && chunk >= 2 * kLeastPass ? rest - kLeastPass : chunk;
}

Conversations::Conversations(std::uint32_t slots, std::uint32_t checkpoints) : slots_(slots) {
    if (slots == 0) { throw std::invalid_argument("hy4_flash: at least one conversation is kept"); }
    for (auto& s : slots_) { s.checkpoints.resize(checkpoints); }
}

Conversations::Choice Conversations::choose(std::span<const std::int32_t> prompt, bool reuse) const {
    const auto n = static_cast<std::int32_t>(prompt.size());
    Choice best;
    for (std::uint32_t i = 0; reuse && i < slots_.size(); ++i) {
        const auto most = std::min(common_length(slots_[i].tokens, prompt), n - kLeastPass);
        for (std::uint32_t k = 0; k < slots_[i].checkpoints.size(); ++k) {
            const auto& c = slots_[i].checkpoints[k];
            // Rings of a text that ran past this prompt's end would leave less to take back than a draft may need.
            if (c.high > n || on_grid(most) <= best.length) { continue; }
            const auto length = on_grid(std::min(most, common_length(c.text, prompt)));
            if (length >= kLeastPass && c.high - length <= kReach && length > best.length) { best = {i, length, i, k}; }
        }
    }
    // A prompt that keeps most of a conversation goes on in its slot. One that shares only its beginning (another task
    // with the same tools, a side question) gets a slot of its own.
    if (best.length != 0 && (2 * best.length >= static_cast<std::int32_t>(slots_[best.source].tokens.size()) || slots_.size() == 1)) {
        return best;
    }
    // The slot whose loss costs least: few tokens, long unused.
    double least = -1;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (best.length != 0 && i == best.source) { continue; }
        const double cost = static_cast<double>(slots_[i].tokens.size()) / static_cast<double>(clock_ - slots_[i].used + 1);
        if (least < 0 || cost < least) { least = cost, best.slot = i; }
    }
    // What a prompt given up part way added is not a conversation to protect: when what the source had before goes on
    // here, that rest makes way before another conversation does, unless it is the longer one to read again.
    const Slot& from = slots_[best.source];
    const auto size = [](const Slot& s) { return static_cast<std::int32_t>(s.tokens.size()); };
    if (best.length != 0 && size(from) > from.answered && 2 * best.length >= from.answered &&
        size(from) - best.length < size(slots_[best.slot])) {
        best.slot = best.source;
    }
    return best;
}

void Conversations::begin(const Choice& choice, std::span<const std::int32_t> prompt) {
    auto& s = slots_.at(choice.slot);
    s.used  = ++clock_;
    if (choice.length != 0) { slots_.at(choice.source).used = clock_; }
    const auto taken = prompt.first(static_cast<std::size_t>(choice.length));
    if (choice.length == 0 || choice.source != choice.slot) {
        for (auto& c : s.checkpoints) { c = {}; }
        if (choice.length != 0) {
            const auto& from   = slots_[choice.source].checkpoints.at(choice.index);
            s.checkpoints.at(0) = {{taken.begin(), taken.end()}, from.high, from.boundary};
        }
    }
    s.answered = std::min(choice.source == choice.slot ? s.answered : choice.length, choice.length);
    s.prompt   = static_cast<std::int32_t>(prompt.size());
    s.tokens.assign(taken.begin(), taken.end());
}

void Conversations::extend(std::uint32_t slot, std::span<const std::int32_t> tokens) {
    auto& held = slots_.at(slot).tokens;
    held.insert(held.end(), tokens.begin(), tokens.end());
    if (auto& s = slots_[slot]; static_cast<std::int32_t>(held.size()) == s.prompt) { s.answered = s.prompt; }
}

// The held text a checkpoint leads back to: 0 where it is free or its rings do not reach what the two texts share.
std::int32_t Conversations::serves(const Slot& s, const Checkpoint& c) {
    const std::int32_t length = common_length(c.text, s.tokens);
    return length != 0 && c.high - on_grid(length) <= kReach ? length : 0;
}

bool Conversations::due(std::uint32_t slot) const {
    const auto& s     = slots_.at(slot);
    std::int32_t last = 0;
    for (const auto& c : s.checkpoints) { last = std::max(last, serves(s, c)); }
    return static_cast<std::int32_t>(s.tokens.size()) - last >= kCheckpointGap;
}

std::int32_t Conversations::add(std::uint32_t slot, std::int32_t high, bool boundary) {
    auto& s        = slots_.at(slot);
    auto& all      = s.checkpoints;
    const auto end = static_cast<std::int32_t>(s.tokens.size());
    if (all.empty() || end == 0) { return -1; }
    std::vector<std::int32_t> at;
    for (const auto& c : all) { at.push_back(serves(s, c)); }
    // One of this very text; else a free one; else one that serves only a text the slot no longer holds.
    std::size_t to = all.size();
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto rank = [&](std::size_t k) { return all[k].text == s.tokens ? 0 : all[k].text.empty() ? 1 : 2; };
        if ((at[i] == 0 || all[i].text == s.tokens) && (to == all.size() || rank(i) < rank(to))) { to = i; }
    }
    if (to == all.size()) {
        // Give up the one whose loss makes the least text be read again for its distance from the end, so that the
        // distances grow towards the beginning. The system block's stays while there is another.
        double least = -1;
        for (std::size_t i = 0; i < all.size(); ++i) {
            std::int32_t before = 0, after = end;
            for (std::size_t k = 0; k < all.size(); ++k) {
                if (at[k] < at[i] || (at[k] == at[i] && k < i)) { before = std::max(before, at[k]); }
                if (at[k] > at[i]) { after = std::min(after, at[k]); }
            }
            const double cost = static_cast<double>(after - before) / static_cast<double>(end - at[i] + 1) + (all[i].boundary ? 1e9 : 0);
            if (least < 0 || cost < least) { least = cost, to = i; }
        }
    }
    if (all[to].text == s.tokens) { boundary |= all[to].boundary; }
    all[to] = {s.tokens, high, boundary};
    return static_cast<std::int32_t>(to);
}

void Conversations::forget(std::uint32_t slot) {
    auto& s = slots_.at(slot);
    s.tokens.clear();
    s.answered = 0;
    for (auto& c : s.checkpoints) { c = {}; }
}

std::uint32_t Conversations::used_checkpoints(std::uint32_t slot) const {
    const auto& all = slots_.at(slot).checkpoints;
    return static_cast<std::uint32_t>(std::count_if(all.begin(), all.end(), [](const auto& c) { return !c.text.empty(); }));
}

} // namespace infernix::models::hy4_flash
