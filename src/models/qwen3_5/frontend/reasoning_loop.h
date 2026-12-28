#pragma once

// Repeated-passage detection over a reasoning stream, for the opt-in reasoning-loop guard
// (ThinkingControlOptions::loop). A model stuck in its thinking rewrites the same passages: a
// verification pass, a recap, a list of cases, over and over. Token penalties do not see it (each
// pass varies a little), so the measure works on words and long passages: the share of the most
// recent words that sit inside a 12-word passage seen at least three times in the recent history.
// That is Strata's measure (its #728 recovery), tightened from 12 words / 25% / 512-token checks to
// 8 words / 15% / 256-token checks (2026-12-05): a Qwen4 reasoning stream that recaps shorter passages
// fires earlier, while varied prose stays well below the coverage. The literature's looping criterion
// (a 30-gram repeated 20 times) only fires far later.
// A loop can also be written as a single long word, which no word measure can see: Strata's #1753
// reads a periodic tail as full coverage, and periodic_tail below does the same.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5 {

inline constexpr std::uint32_t kLoopCheckTokens   = 256;   // reasoning tokens between two checks
inline constexpr std::size_t kLoopPassageWords    = 8;     // words in one passage
inline constexpr std::uint32_t kLoopRepeats       = 3;     // occurrences that make a passage repeated
inline constexpr std::size_t kLoopWindowWords     = 2000;  // the recent words whose coverage is measured
inline constexpr std::size_t kLoopHistoryWords    = 30000; // how far back passages are counted
inline constexpr double kLoopCoverage             = 0.15;  // coverage at which the guard fires
inline constexpr std::size_t kLoopTailChars       = 2048;  // reasoning characters read at the end
inline constexpr std::size_t kLoopTailPeriod      = 64;    // a period at most this long repeats
// The content guard's run: that many consecutive identical bytes at the end of the answer (a run of
// dashes/equals/whitespace, the way a degenerated answer trails off). Lower than the periodic
// window because a content run is short in practice (the observed one was 1,344 dashes).
inline constexpr std::size_t kContentRunChars = 256;

// Appends the words of UTF-8 `bytes` to `words` as 64-bit hashes. A word is a run of letters, digits
// and '_' (ASCII letters lower-cased); every other non-space character is a word of its own, so an
// unseparated run of emoji or punctuation contributes one word per character, as it does under
// Strata's `\w+|[^\w\s]`. A character is classified once all of its bytes have arrived, so `partial`
// holds the bytes of a word a token boundary cut, completed by the next call.
void append_words(std::string_view bytes, std::string& partial, std::vector<std::uint64_t>& words);

// The share of the last kLoopWindowWords of `words` covered by kLoopPassageWords-word passages that
// occur at least kLoopRepeats times in `words` (the caller passes the last kLoopHistoryWords at
// most). Divided by the constant kLoopWindowWords even when fewer words have arrived, so short
// texts still require the full kLoopCoverage * kLoopWindowWords repeated-word mass.
[[nodiscard]] double repeated_passage_coverage(std::span<const std::uint64_t> words);

// Appends `bytes` to the bounded tail of the reasoning that periodic_tail reads. It holds at least
// kLoopTailChars characters whenever that many have been emitted.
void append_tail(std::string_view bytes, std::string& tail);

// True when the last kLoopTailChars characters of `text` are one period of at most kLoopTailPeriod
// characters repeated (Strata's #1753). The comparison is byte-exact where Strata folds case, which no loop
// this catches depends on. False while fewer than kLoopTailChars characters have been emitted.
[[nodiscard]] bool periodic_tail(std::string_view text);

// The length of the trailing run of one byte (a UTF-8 character's last byte for a multi-byte one).
// The content guard stops a reply whose answer ends in a long run of one character.
[[nodiscard]] std::size_t trailing_run(std::string_view text) noexcept;

} // namespace infernix::models::qwen3_5
