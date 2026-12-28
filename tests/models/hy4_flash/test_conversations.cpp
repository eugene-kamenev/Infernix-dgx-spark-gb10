// The prefix cache's bookkeeping against a brute-force model that keeps, for every checkpoint, the text its rings
// were copied after. Whatever is offered must be the prompt's own beginning and within the rings' reach, must leave a
// wide pass to read, and must be the longest there is. Host only.

#include "models/hy4_flash/program/conversations.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix::models::hy4_flash;
using Text = std::vector<std::int32_t>;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok && ++failures <= 20) { std::fprintf(stderr, "FAIL %s\n", what.c_str()); }
}

std::int32_t common(const Text& a, const Text& b) {
    std::size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) { ++n; }
    return static_cast<std::int32_t>(n);
}

// What the bytes would be: the text in a slot's pages, and for each checkpoint the texts its rings were filled from.
struct Rings {
    Text text;             // the rows up to the copy's length
    std::int32_t high = 0; // the rings hold high-640 .. high-1, of which those below text.size() are text's
};
struct Slot {
    Text pages;
    bool complete = false;     // pages are a whole prompt, so a checkpoint was taken at their end
    std::int32_t boundary = 0; // where the system block's checkpoint was taken, while the text up to there stands
    std::vector<Rings> rings;
    std::vector<bool> filled;
};

void passes() {
    for (const std::int32_t chunk : {128, 509, 2048}) {
        for (std::int32_t end = 1; end < 5000; end += end < 2300 ? 1 : 37) {
            for (const std::int32_t boundary : {0, 1, 511, 512, 513, 600, 2047, 2048, 2100, end - 64, end - 63, end, end + 5}) {
                std::int32_t at = 0;
                bool stopped    = false;
                while (at < end) {
                    const std::int32_t n = next_pass(at, end, chunk, boundary);
                    check(n >= std::min(end, kLeastPass) && n <= chunk && at + n <= end, "a pass of " + std::to_string(n) + " at " + std::to_string(at) + " of " + std::to_string(end));
                    if (n <= 0) { return; }
                    at += n;
                    stopped |= at == boundary;
                }
                if (boundary >= kLeastBoundary && end - boundary >= kLeastPass) { check(stopped, "no pass ends at the boundary " + std::to_string(boundary) + " of " + std::to_string(end)); }
            }
        }
    }
}

void random_histories(std::uint64_t seed, std::uint32_t slots, std::uint32_t checkpoints, std::int32_t chunk) {
    std::mt19937_64 random(seed);
    const auto pick = [&](std::int32_t from, std::int32_t to) { return std::uniform_int_distribution<std::int32_t>(from, to)(random); };
    Conversations c(slots, checkpoints);
    std::vector<Slot> bytes(slots);
    for (auto& s : bytes) { s.rings.resize(checkpoints), s.filled.resize(checkpoints); }
    std::vector<Text> talks(slots + 2);
    std::int64_t offered = 0, reads = 0, whole = 0, copies = 0, promised = 0;
    for (int round = 0; round < 400; ++round) {
        Text& talk = talks[static_cast<std::size_t>(pick(0, static_cast<std::int32_t>(talks.size()) - 1))];
        const auto grow = [&](std::int32_t n) { for (; n > 0; --n) { talk.push_back(pick(0, 1)); } }; // two ids: chance matches go on
        const int kind = pick(0, 9);
        if (talk.empty() || talk.size() > 12000) { talk.assign(static_cast<std::size_t>(pick(0, 1) * 700), 7); grow(pick(1, 5000)); }
        else if (kind < 5) { grow(pick(1, 900)); }
        else if (kind == 5) { const auto at = pick(0, static_cast<std::int32_t>(talk.size()) - 1); talk[static_cast<std::size_t>(at)] ^= 1; }
        else if (kind == 6) { const auto at = pick(0, static_cast<std::int32_t>(talk.size()) - 1); talk.erase(talk.begin() + at, talk.begin() + std::min<std::int32_t>(at + pick(1, 300), static_cast<std::int32_t>(talk.size()))); if (talk.empty()) { grow(5); } }
        else if (kind == 7) { talk.resize(static_cast<std::size_t>(pick(1, static_cast<std::int32_t>(talk.size())))); }
        else if (kind == 8) { talk = talks[0]; grow(pick(1, 70)); }
        const Text prompt = talk;
        const auto n      = static_cast<std::int32_t>(prompt.size());

        // The longest beginning any checkpoint could honestly give. Rings copied at `high` hold high-640..high-1; a
        // pass at L reads L-511..L-1 (so high - L <= 129), all of which must be the prompt's own tokens.
        std::int32_t best = 0;
        for (const auto& s : bytes) {
            for (std::size_t k = 0; k < checkpoints; ++k) {
                if (!s.filled[k]) { continue; }
                const auto most = std::min({common(s.pages, prompt), common(s.rings[k].text, prompt), n - 64});
                const auto L    = most / 4 * 4;
                if (L >= 64 && s.rings[k].high - L <= 129 && s.rings[k].high <= n) { best = std::max(best, L); }
            }
        }
        const auto choice = c.choose(prompt);
        check(choice.slot < slots, "a slot that is not there");
        // What conversations.h promises however many checkpoints there are: the end of
        // the last prompt with the 129 tokens before it, and the end of the system block.
        for (const auto& s : bytes) {
            const auto shared = common(s.pages, prompt), held = static_cast<std::int32_t>(s.pages.size());
            const auto L      = std::min(shared, n - 64) / 4 * 4;
            if (checkpoints >= 1 && s.complete && L >= 64 && held - L <= 129 && held <= n) {
                ++promised;
                check(choice.length >= L, "the last prompt's end: offers " + std::to_string(choice.length) + " of " + std::to_string(L));
            }
            if (checkpoints >= 2 && s.boundary != 0 && shared >= s.boundary && n - 64 >= s.boundary) {
                ++promised;
                check(choice.length >= s.boundary, "the system block's end: offers " + std::to_string(choice.length));
            }
        }
        // A checkpoint given up by the bookkeeping but still filled here may make `best` larger, never smaller.
        check(choice.length <= best, "offers " + std::to_string(choice.length) + " tokens where " + std::to_string(best) + " are honest");
        const bool plenty = checkpoints >= 256;
        if (plenty) { check(choice.length == best, "offers " + std::to_string(choice.length) + " of " + std::to_string(best) + " tokens"); }
        if (choice.length != 0) {
            const auto& from = bytes[choice.source];
            check(from.filled[choice.index], "an empty checkpoint");
            check(common(from.pages, prompt) >= choice.length && common(from.rings[choice.index].text, prompt) >= choice.length, "another text's rows");
            check(choice.length % 4 == 0 && n - choice.length >= 64 && from.rings[choice.index].high - choice.length <= 129, "out of reach");
            offered += choice.length;
        }
        whole += n, reads += n - choice.length;
        auto& slot        = bytes[choice.slot];
        std::int32_t high = choice.length == 0 ? 0 : bytes[choice.source].rings[choice.index].high;
        if (choice.length != 0 && choice.source != choice.slot) {
            ++copies;
            slot.rings[0]  = {Text(prompt.begin(), prompt.begin() + choice.length), high};
            slot.filled[0] = true;
            for (std::size_t k = 1; k < checkpoints; ++k) { slot.filled[k] = false; }
        } else if (choice.length == 0) {
            std::fill(slot.filled.begin(), slot.filled.end(), false);
        }
        if (choice.length == 0 || choice.source != choice.slot || common(slot.pages, prompt) < slot.boundary) { slot.boundary = 0; }
        slot.complete = false;
        c.begin(choice, prompt);
        slot.pages.assign(prompt.begin(), prompt.begin() + choice.length);
        const std::int32_t boundary = pick(0, 1) * 700;
        const bool cancelled        = pick(0, 9) == 0;
        for (std::int32_t at = choice.length; at < n;) {
            const auto w = next_pass(at, n, chunk, boundary);
            c.extend(choice.slot, std::span(prompt).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(w)));
            at += w;
            high = std::max(high, at);
            slot.pages.assign(prompt.begin(), prompt.begin() + at);
            const bool stop = cancelled && at < n && pick(0, 2) == 0;
            if (at == n || at == boundary || c.due(choice.slot) || stop) {
                const auto k = c.add(choice.slot, high, at == boundary);
                check((k >= 0) == (checkpoints != 0) && k < static_cast<std::int32_t>(checkpoints), "a checkpoint's place");
                if (k >= 0) { slot.rings[static_cast<std::size_t>(k)] = {slot.pages, high}, slot.filled[static_cast<std::size_t>(k)] = true; }
            }
            if (at == boundary && checkpoints != 0) { slot.boundary = at; }
            slot.complete = at == n;
            if (stop) { break; }
        }
        check(std::ranges::equal(c.held(choice.slot), slot.pages), "the held text");
        if (pick(0, 40) == 0) {
            const auto k = static_cast<std::uint32_t>(pick(0, static_cast<std::int32_t>(slots) - 1));
            c.forget(k);
            bytes[k].pages.clear();
            bytes[k].complete = false, bytes[k].boundary = 0;
            std::fill(bytes[k].filled.begin(), bytes[k].filled.end(), false);
        }
        // A new prompt whose own slot's older rings hold another text: the model above compares texts, so it notices.
    }
    std::printf("slots %u checkpoints %u chunk %d: %lld promises kept to; %lld of %lld tokens read, %lld taken over, %lld copies\n", slots,
                checkpoints, chunk, static_cast<long long>(promised), static_cast<long long>(reads), static_cast<long long>(whole), static_cast<long long>(offered), static_cast<long long>(copies));
    check(checkpoints == 0 ? offered == 0 : offered > whole / 5, "too little is taken over for the test to mean anything");
}

void one_conversation() { // an agent's turns: each adds a reply and a tool result
    Conversations c(2, 16);
    Text talk(3000, 1);
    std::int32_t last = 0;
    for (int turn = 0; turn < 60; ++turn) {
        const auto choice = c.choose(talk);
        check(turn == 0 ? choice.length == 0 : choice.length == last / 4 * 4 && choice.source == choice.slot, "turn " + std::to_string(turn) + " takes over the whole last prompt");
        c.begin(choice, talk);
        c.extend(choice.slot, std::span(talk).subspan(static_cast<std::size_t>(choice.length)));
        (void)c.add(choice.slot, static_cast<std::int32_t>(talk.size()), turn == 0);
        last = static_cast<std::int32_t>(talk.size());
        for (int i = 0; i < 500; ++i) { talk.push_back(turn % 7 + 2); }
    }
    // A change right after the first prompt: its checkpoint was the system block's, and is still there.
    talk[3000] = 99;
    const auto early = c.choose(talk);
    check(early.length == 3000 && early.source != early.slot, "the system block's checkpoint survives, and the long conversation too");
}

// A long conversation with side requests in between that share only its beginning, or nothing: its next turn takes over
// the whole last prompt, whatever came between.
void side_requests() {
    std::mt19937_64 random(5);
    const auto pick = [&](int from, int to) { return std::uniform_int_distribution<int>(from, to)(random); };
    Conversations c(2, 16);
    const auto read = [&](const Text& prompt, std::int32_t boundary) {
        const auto choice = c.choose(prompt);
        c.begin(choice, prompt);
        const auto n      = static_cast<std::int32_t>(prompt.size());
        std::int32_t high = choice.length; // a resumed ring's high is never past the prompt's end
        for (std::int32_t at = choice.length; at < n;) {
            const auto w = next_pass(at, n, 2048, boundary);
            c.extend(choice.slot, std::span(prompt).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(w)));
            at += w, high = at;
            if (at == n || at == boundary || c.due(choice.slot)) { (void)c.add(choice.slot, high, at == boundary); }
        }
        return choice;
    };
    Text talk(3000, 1);
    const auto grow = [&](Text& t, int n) { for (; n > 0; --n) { t.push_back(pick(2, 1000)); } };
    grow(talk, 20000);
    (void)read(talk, 3000);
    for (int turn = 0; turn < 40; ++turn) {
        for (int k = pick(1, 3); k > 0; --k) {
            Text side(talk.begin(), talk.begin() + (pick(0, 2) == 0 ? 0 : pick(3000, 9000)));
            const auto shared = static_cast<std::int32_t>(side.size());
            grow(side, pick(100, 3000));
            const auto choice = read(side, 0);
            check(shared == 0 || choice.length >= 3000, "a side request takes over the system block");
        }
        const auto last = static_cast<std::int32_t>(talk.size());
        grow(talk, pick(64, 1500));
        const auto choice = read(talk, 3000);
        check(choice.length == last / 4 * 4, "turn " + std::to_string(turn) + " after side requests takes over " + std::to_string(choice.length) + " of " + std::to_string(last));
    }
}

// Two clients take turns. One gives up a long prompt that parts from its conversation near the beginning (another
// effort, a pasted file) and goes on with the conversation: the other client's must not pay for that.
void given_up_prompts() {
    std::mt19937_64 random(6);
    const auto pick = [&](int from, int to) { return std::uniform_int_distribution<int>(from, to)(random); };
    const auto grow = [&](Text& t, int n) { for (; n > 0; --n) { t.push_back(pick(2, 1000)); } };
    Conversations c(2, 16);
    const auto read = [&](const Text& prompt, std::int32_t boundary, std::int32_t stop) {
        const auto choice = c.choose(prompt);
        c.begin(choice, prompt);
        for (std::int32_t at = choice.length; at < std::min(stop, static_cast<std::int32_t>(prompt.size()));) {
            const auto w = next_pass(at, static_cast<std::int32_t>(prompt.size()), 2048, boundary);
            c.extend(choice.slot, std::span(prompt).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(w)));
            at += w;
            (void)c.add(choice.slot, at, at == boundary);
        }
        return choice;
    };
    Text other(1000, 1), talk(1000, 2);
    grow(other, 9000), grow(talk, 200);
    (void)read(other, 1000, 1 << 30);
    (void)read(talk, 1000, 1 << 30);
    for (int turn = 0; turn < 20; ++turn) {
        Text left(talk.begin(), talk.begin() + 1000);
        grow(left, pick(4000, 7000));
        (void)read(left, 1000, 3000); // given up after a pass or two
        grow(talk, 40); // to 2000: a prompt that shares less than half of it is a side request, which takes the other slot
        check(read(talk, 1000, 1 << 30).length >= 1000, "the conversation goes on from its system block");
        const auto last = static_cast<std::int32_t>(other.size());
        grow(other, pick(64, 200));
        const auto took = read(other, 1000, 1 << 30).length;
        check(took == last / 4 * 4, "turn " + std::to_string(turn) + ": the other client keeps " + std::to_string(took) + " of " + std::to_string(last));
    }
    // With a free slot nothing at all is lost, and a longer rest is not given up for a shorter conversation.
    Conversations d(2, 4);
    Text lone(1000, 3), side(lone);
    grow(lone, 30000), grow(side, 300);
    const auto first = d.choose(lone);
    d.begin(first, lone);
    d.extend(first.slot, std::span(lone).first(1000));
    (void)d.add(first.slot, 1000, true);
    d.extend(first.slot, std::span(lone).subspan(1000, 20000)); // and then given up
    (void)d.add(first.slot, 21000, false);
    const auto next = d.choose(side);
    check(next.length == 1000 && next.slot != first.slot, "a side request takes the free slot");
}

// A long conversation rests while two short clients take turns. With three places each goes on in its own and the long
// one is still there afterwards. With two the short ones push each other out: why a server keeps three.
void one_rests() {
    for (const std::uint32_t slots : {2U, 3U}) {
        std::mt19937_64 random(7);
        const auto pick = [&](int from, int to) { return std::uniform_int_distribution<int>(from, to)(random); };
        const auto grow = [&](Text& t, int n) { for (; n > 0; --n) { t.push_back(pick(10, 1000)); } };
        Conversations c(slots, 16);
        const auto read = [&](const Text& prompt) {
            const auto choice = c.choose(prompt);
            c.begin(choice, prompt);
            for (std::int32_t at = choice.length; at < static_cast<std::int32_t>(prompt.size());) {
                const auto w = next_pass(at, static_cast<std::int32_t>(prompt.size()), 2048, 0);
                c.extend(choice.slot, std::span(prompt).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(w)));
                at += w;
                (void)c.add(choice.slot, at, false);
            }
            return choice.length;
        };
        for (int i = 0; i < 3; ++i) { (void)read(Text(22, i + 2)); } // a server's own first requests
        Text rests(1, 1), one(1, 5), two(1, 6);
        grow(rests, 30294), grow(one, 955), grow(two, 1445);
        (void)read(rests), (void)read(one), (void)read(two);
        for (int turn = 0; turn < 6; ++turn) { // with two places the long one would age out after about 12
            for (Text* t : {&one, &two}) {
                const auto last = static_cast<std::int32_t>(t->size());
                grow(*t, pick(64, 200));
                const auto kept = read(*t);
                check(kept == (slots == 3 ? last / 4 * 4 : 0), std::to_string(slots) + " places, turn " + std::to_string(turn) + ": a short client keeps " + std::to_string(kept) + " of " + std::to_string(last));
            }
        }
        grow(rests, 200);
        check(read(rests) == 30295 / 4 * 4, "the conversation that rested goes on");
    }
}

} // namespace

int main() {
    one_rests();
    given_up_prompts();
    passes();
    side_requests();
    one_conversation();
    for (std::uint64_t seed = 1; seed <= 12; ++seed) {
        random_histories(seed, 1 + static_cast<std::uint32_t>(seed % 3), seed % 2 == 0 ? 256 : 5, seed % 4 == 0 ? 509 : 2048);
    }
    random_histories(99, 2, 0, 2048);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
