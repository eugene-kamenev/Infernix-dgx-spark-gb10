#include "models/qwen3_5/frontend/tokenizer.h"
#include "text/ordinary_segment.h"
#include "text/segment_cache.h"
#include "text/tokenizer.h"

#include <array>
#include <atomic>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using infernix::text::ByteSpan;
using infernix::text::SegmentCacheConfig;
using infernix::text::SegmentTokenCache;
using infernix::text::TokenizerPipeline;

static_assert(!std::is_copy_constructible_v<infernix::text::Tokenizer>);
static_assert(!std::is_copy_assignable_v<infernix::text::Tokenizer>);
static_assert(!std::is_move_constructible_v<infernix::text::Tokenizer>);
static_assert(!std::is_move_assignable_v<infernix::text::Tokenizer>);

static_assert(!std::is_copy_constructible_v<infernix::models::qwen3_5::frontend::Tokenizer>);
static_assert(!std::is_copy_assignable_v<infernix::models::qwen3_5::frontend::Tokenizer>);
static_assert(!std::is_move_constructible_v<infernix::models::qwen3_5::frontend::Tokenizer>);
static_assert(!std::is_move_assignable_v<infernix::models::qwen3_5::frontend::Tokenizer>);

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

template <typename BoundaryEncoded>
bool boundaries_equal(const BoundaryEncoded& lhs, const BoundaryEncoded& rhs) {
    if (lhs.input_ids != rhs.input_ids || lhs.boundaries.size() != rhs.boundaries.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.boundaries.size(); ++i) {
        if (lhs.boundaries[i].exact_frontier != rhs.boundaries[i].exact_frontier ||
            lhs.boundaries[i].stable_frontier != rhs.boundaries[i].stable_frontier) {
            return false;
        }
    }
    return true;
}

// Minimal valid GPT-2 byte-level BPE tokenizer JSON:
// - All 256 byte tokens (0..255)
// - Merged tokens: "he"(256), "ll"(257), "lo"(258), "hell"(259), "hello"(260)
// - Unmerged whole-word token: "world"(263) — has NO merge path, so it is emitted as a single
//   token ONLY when model.ignore_merges=true (whole_words_ fast path), proving whole_words_
//   marks word_end_bits independently of BPE merges.
// - Added tokens: <|im_start|>(261), <|im_end|>(262)
std::string make_test_tokenizer_json(bool include_pipeline_fields = false, bool nfc = true,
                                     bool ignore_merges = false) {
    auto byte_to_unicode = []() {
        std::array<std::string, 256> out{};
        auto utf8_of = [](int cp) {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        auto direct = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        int next = 256;
        for (int b = 0; b < 256; ++b) {
            out[static_cast<std::size_t>(b)] = utf8_of(direct(b) ? b : next++);
        }
        return out;
    };
    auto json_escape = [](std::string_view s) {
        std::string out;
        out.reserve(s.size() + 4);
        for (const unsigned char c : s) {
            if (c == '\\') {
                out += "\\\\";
            } else if (c == '"') {
                out += "\\\"";
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    };

    const auto b2u   = byte_to_unicode();
    std::string json = R"({"version":"1.0",)";
    if (include_pipeline_fields) {
        json += nfc ? R"("normalizer":{"type":"NFC"},)" : R"("normalizer":null,)";
    }
    json += R"("added_tokens":[)"
            R"({"id":261,"content":"<|im_start|>","single_word":false,)"
            R"("lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
            R"({"id":262,"content":"<|im_end|>","single_word":false,)"
            R"("lstrip":false,"rstrip":false,"normalized":false,"special":true})"
            R"(],"model":{"type":"BPE",)";
    if (include_pipeline_fields) {
        json += ignore_merges ? R"("ignore_merges":true,)" : R"("ignore_merges":false,)";
    }
    json += R"("vocab":{)";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) { json.push_back(','); }
        json += '"' + json_escape(b2u[static_cast<std::size_t>(b)]) + "\":" + std::to_string(b);
    }
    json += R"(,"he":256,"ll":257,"lo":258,"hell":259,"hello":260,"world":263})";
    json += R"(,"merges":["h e","l l","l o","he ll","hell o"]}})";
    return json;
}

std::string make_test_tokenizer_config() {
    return R"({"added_tokens_decoder":{)"
           R"("261":{"content":"<|im_start|>","single_word":false,"lstrip":false,)"
           R"("rstrip":false,"normalized":false,"special":true},)"
           R"("262":{"content":"<|im_end|>","single_word":false,"lstrip":false,)"
           R"("rstrip":false,"normalized":false,"special":true}}})";
}

int test_cache_lru_and_bounds() {
    int failures = 0;
    SegmentTokenCache cache(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 64,
        .max_entries       = 2,
        .max_total_bytes   = 128,
    });

    const std::vector<int> t1{1, 2, 3};
    const std::vector<int> t2{4, 5, 6};
    const std::vector<int> t3{7, 8, 9};
    const std::vector<std::uint64_t> bits{0b101ULL};

    // Below min_segment_bytes is ignored without recording misses.
    cache.insert("abc", t1);
    failures += check(cache.size() == 0, "below min_segment_bytes must not be cached");
    failures += check(cache.find("abc") == nullptr, "below min_segment_bytes lookup returns null");
    failures += check(cache.misses() == 0, "ineligible lookup must not count as a miss");

    // Above max_entry_bytes is ignored without recording misses.
    const std::string huge(80, 'x');
    cache.insert(huge, t1);
    failures += check(cache.size() == 0, "above max_entry_bytes must not be cached");
    failures += check(cache.find(huge) == nullptr && cache.misses() == 0,
                      "above max_entry_bytes lookup does not count as miss");

    // Key <= max_entry_bytes whose key + tokens exceeds max_entry_bytes is skipped cleanly.
    const std::vector<int> many_tokens(20, 42); // 80 bytes > max_entry_bytes (64)
    cache.insert("oversize", many_tokens);
    failures += check(cache.size() == 0 && cache.total_bytes() == 0,
                      "oversize token payload skipped cleanly");

    // find(key, &hash) + insert_with_hash(key, hash, ...) avoids double hashing on miss.
    std::size_t saved_hash = 0;
    failures += check(cache.find("aaaa", &saved_hash) == nullptr && saved_hash != 0,
                      "find() outputs non-zero hash on miss");
    cache.insert_with_hash("aaaa", saved_hash, t1, bits, /*nfc_changed=*/false);
    cache.insert("bbbb", t2, bits, /*nfc_changed=*/true);
    failures += check(cache.size() == 2, "two entries cached");
    const auto hit_a = cache.find("aaaa"); // promotes "aaaa" ahead of "bbbb"
    failures += check(hit_a != nullptr && hit_a->tokens == t1 && hit_a->is_word_end(0) &&
                          !hit_a->is_word_end(1) && hit_a->is_word_end(2) && !hit_a->nfc_changed,
                      "hit returns exact CachedSegment fields");
    failures += check(cache.hits() == 1, "hit counter incremented");

    // Duplicate insert promotes MRU and preserves original entry without growing size/bytes.
    const std::size_t bytes_before_dup = cache.total_bytes();
    cache.insert("bbbb", t3);
    failures += check(cache.size() == 2 && cache.total_bytes() == bytes_before_dup,
                      "duplicate insert keeps size and total_bytes unchanged");
    const auto hit_b = cache.find("bbbb");
    failures += check(hit_b != nullptr && hit_b->tokens == t2 && hit_b->nfc_changed,
                      "duplicate insert is first-writer-wins");

    // Now "bbbb" is MRU and "aaaa" is LRU; inserting "cccc" must evict "aaaa".
    cache.insert("cccc", t3);
    failures += check(cache.size() == 2, "max_entries cap enforced");
    failures += check(cache.find("aaaa") == nullptr, "LRU entry evicted");
    failures += check(cache.find("bbbb") != nullptr, "promoted MRU entry retained");
    failures += check(cache.find("cccc") != nullptr, "newly inserted entry retained");

    // clear() evicts entries while preserving cumulative hit/miss stats.
    const auto before_clear = cache.stats();
    cache.clear();
    const auto after_clear = cache.stats();
    failures += check(after_clear.entries == 0 && after_clear.total_bytes == 0,
                      "clear() empties entries and total_bytes");
    failures += check(after_clear.hits == before_clear.hits &&
                          after_clear.misses == before_clear.misses,
                      "clear() preserves cumulative hit/miss counters");

    // Byte-budget eviction (accounting for key + tokens + word_end_bits).
    SegmentTokenCache byte_limited(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 32,
        .max_entries       = 16,
        .max_total_bytes   = 32,
    });
    const std::vector<int> four_ints{10, 11, 12, 13}; // 16 + 8 key + 8 bits = 32 bytes
    byte_limited.insert("12345678", four_ints, bits);
    failures += check(byte_limited.size() == 1 && byte_limited.total_bytes() == 32,
                      "entry_bytes counts key + tokens + word_end_bits");
    byte_limited.insert("abcdefgh", four_ints, bits); // 32 + 32 > 32 -> evicts first
    failures += check(byte_limited.size() == 1, "max_total_bytes cap enforced");
    failures += check(byte_limited.total_bytes() <= 32, "total_bytes stays within budget");
    failures += check(byte_limited.find("12345678") == nullptr, "oldest evicted on byte budget");
    failures += check(byte_limited.find("abcdefgh") != nullptr, "newest retained on byte budget");

    // max_segment_bytes unset must NOT silently clamp larger max_entry_bytes (e.g. 2 MiB in 8 MiB).
    SegmentTokenCache large_cap(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 8U * 1024U * 1024U,
        .max_entries       = 16,
        .max_total_bytes   = 32U * 1024U * 1024U,
    });
    failures += check(large_cap.eligible(2U * 1024U * 1024U),
                      "unset max_segment_bytes does not silently clamp larger max_entry_bytes");

    // Explicit max_segment_bytes DOES clamp eligible().
    SegmentTokenCache explicit_seg_cap(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 1024,
        .max_entries       = 16,
        .max_total_bytes   = 4096,
        .max_segment_bytes = 64,
    });
    failures += check(explicit_seg_cap.eligible(64) && !explicit_seg_cap.eligible(65),
                      "explicit max_segment_bytes clamps eligible()");

    // max_total_bytes < max_entry_bytes: eligible() must respect max_total_bytes.
    SegmentTokenCache tight_total(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 1024,
        .max_entries       = 16,
        .max_total_bytes   = 16,
    });
    failures += check(!tight_total.eligible(32),
                      "eligible() rejects keys exceeding max_total_bytes");
    failures += check(tight_total.find(std::string(32, 'z')) == nullptr &&
                          tight_total.misses() == 0,
                      "lookup above max_total_bytes does not increment misses");

    // SIZE_MAX budgets must not wrap/overflow on insert or eviction.
    SegmentTokenCache max_budget(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = std::numeric_limits<std::size_t>::max(),
        .max_entries       = 2,
        .max_total_bytes   = std::numeric_limits<std::size_t>::max(),
    });
    max_budget.insert("alpha", t1, bits);
    max_budget.insert("bravo", t2, bits);
    max_budget.insert("charl", t3, bits);
    failures += check(max_budget.size() == 2 && max_budget.find("alpha") == nullptr &&
                          max_budget.find("charl") != nullptr,
                      "SIZE_MAX byte budgets do not overflow on insert/eviction");

    // Zero-capacity config disables cache completely.
    SegmentTokenCache disabled(SegmentCacheConfig{.max_entries = 0});
    failures += check(!disabled.eligible(512), "max_entries=0 disables eligibility");
    disabled.insert(std::string(512, 'a'), t1);
    failures += check(disabled.size() == 0 && disabled.find(std::string(512, 'a')) == nullptr &&
                          disabled.misses() == 0,
                      "max_entries=0 cache stays empty with zero misses");

    // Safe NFC split helper checks.
    using infernix::text::detail::is_safe_nfc_split;
    const std::string sample = "assistant\n\xE4\xBD\xA0\xE5\xA5\xBD" "a\xCC\x81" " end";
    failures += check(is_safe_nfc_split(sample, 0), "offset 0 is safe NFC split");
    failures += check(is_safe_nfc_split(sample, sample.size()), "offset end is safe NFC split");
    failures += check(is_safe_nfc_split(sample, 10),
                      "UTF-8 lead byte after '\\n' (assistant\\n你好) is safe NFC split");
    failures += check(!is_safe_nfc_split(sample, 11),
                      "UTF-8 continuation byte is NOT safe NFC split");
    failures += check(is_safe_nfc_split(sample, 16),
                      "ASCII byte after CJK is safe NFC split");
    failures += check(!is_safe_nfc_split(sample, 17),
                      "combining mark after ASCII letter is NOT safe NFC split");
    failures += check(is_safe_nfc_split(sample, 19),
                      "ASCII space after combining mark is safe NFC split");

    return failures;
}

template <typename TokenizerT, typename ResourcesT>
int test_shared_tokenizer_concurrency(ResourcesT cached_res, ResourcesT oracle_res,
                                      const char* label) {
    int failures = 0;
    const TokenizerT oracle(oracle_res);
    const TokenizerT shared_tok(cached_res);

    std::string seg = "assistant\n\xE4\xBD\xA0\xE5\xA5\xBD hello world \xE2\x80\x94 ";
    while (seg.size() < 340) { seg += "hello world cafe\xCC\x81 parameter value; "; }
    const std::string prompt = "<|im_start|>" + seg + "<|im_end|>\n<|im_start|>user\nhi<|im_end|>";
    const std::array<std::size_t, 4> bounds{12 + 10, 12 + 60, 12 + 260, 12 + seg.size()};
    const auto expected = oracle.encode_with_boundaries(prompt, bounds);

    std::atomic<int> tok_mismatches{0};
    std::vector<std::thread> tok_threads;
    for (int tid = 0; tid < 4; ++tid) {
        tok_threads.emplace_back([&, tid] {
            for (int iter = 0; iter < 60; ++iter) {
                const auto got = shared_tok.encode_with_boundaries(
                    prompt, (iter + tid) % 2 == 0 ? std::span<const std::size_t>(bounds)
                                                  : std::span<const std::size_t>{});
                if ((iter + tid) % 2 == 0) {
                    if (!boundaries_equal(got, expected)) {
                        tok_mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (got.input_ids != expected.input_ids) {
                    tok_mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : tok_threads) { t.join(); }
    if (tok_mismatches.load() != 0) {
        std::cerr << "FAIL [" << label << "]: concurrent shared Tokenizer encoding mismatched\n";
        ++failures;
    }
    if (shared_tok.segment_cache_stats().hits == 0) {
        std::cerr << "FAIL [" << label << "]: concurrent shared Tokenizer got 0 cache hits\n";
        ++failures;
    }
    return failures;
}

int test_cache_concurrency() {
    int failures = 0;
    // Tight byte budget forces continuous LRU + byte-budget evictions alongside concurrent clears.
    SegmentTokenCache cache(SegmentCacheConfig{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 4096,
        .max_entries       = 16,
        .max_total_bytes   = 512,
    });

    std::atomic<int> mismatch_count{0};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid] {
            for (int iter = 0; iter < 500; ++iter) {
                if (tid == 0 && iter % 75 == 0) { cache.clear(); }
                const int key_id      = (iter + tid) % 24;
                const std::string key = "segment_key_" + std::to_string(key_id) + "_payload_data";
                const std::vector<int> expected{key_id, key_id + 1, key_id + 2, key_id + 3};
                const std::vector<std::uint64_t> bits{0b1010ULL};
                if (const auto hit = cache.find(key)) {
                    if (hit->tokens != expected || hit->word_end_bits != bits) {
                        mismatch_count.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    cache.insert(key, expected, bits);
                }
            }
        });
    }
    for (auto& t : threads) { t.join(); }
    failures += check(mismatch_count.load() == 0, "concurrent cache returned no mismatched entries");
    failures += check(cache.hits() > 0, "concurrent workload achieved cache hits");
    failures += check(cache.size() <= 16 && cache.total_bytes() <= 512,
                      "concurrent cache respected max_entries and max_total_bytes");

    const std::string tok_json = make_test_tokenizer_json();
    const std::string tok_cfg  = make_test_tokenizer_config();

    failures += test_shared_tokenizer_concurrency<infernix::text::Tokenizer>(
        infernix::text::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
            .pipeline               = TokenizerPipeline::Qwen,
        },
        infernix::text::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
            .pipeline               = TokenizerPipeline::Qwen,
            .segment_cache          = SegmentCacheConfig{.max_entries = 0},
        },
        "text::Tokenizer/concurrent");

    namespace qf = infernix::models::qwen3_5::frontend;
    failures += test_shared_tokenizer_concurrency<qf::Tokenizer>(
        qf::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
        },
        qf::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
            .segment_cache          = SegmentCacheConfig{.max_entries = 0},
        },
        "qwen3_5::frontend::Tokenizer/concurrent");

    return failures;
}

template <typename TokenizerT, typename EncodeOptionsT, typename MakeTokenizerFn>
int test_common_tokenizer_parity(const TokenizerT& cached_tok, const TokenizerT& oracle_tok,
                                 MakeTokenizerFn&& make_fresh_cached, bool nfc, bool ignore_merges,
                                 const char* label) {
    int failures        = 0;
    const auto fail_msg = [&](std::string_view detail) {
        std::cerr << "FAIL [" << label << "]: " << detail << '\n';
        ++failures;
    };

    // Confirm "world" genuinely takes the whole_words_ fast path iff ignore_merges=true.
    const auto world_ids = oracle_tok.encode("world", EncodeOptionsT{.parse_added_tokens = false});
    if (ignore_merges) {
        if (world_ids != std::vector<int>{263}) {
            fail_msg("expected whole_words_ single token 263 for 'world' when ignore_merges=true");
        }
    } else if (world_ids.size() != 5) {
        fail_msg("expected 5 byte tokens for 'world' when ignore_merges=false");
    }

    // 1. Pure ASCII segment > 400 bytes (> 200 tokens, spanning word_idx >= 3 in word_end_bits)
    // with embedded literal <|im_end|>, merged "hello", and whole-word "world".
    std::string ascii_body = "assistant\n";
    while (ascii_body.size() < 420) {
        ascii_body += "hello world tool_schema parameter value; ";
    }
    const std::size_t lit_rel = ascii_body.size();
    ascii_body += "<|im_end|> trailing hello world instructions.";

    const std::string prefix  = "<|im_start|>" + ascii_body + "<|im_end|>\n";
    const std::string prompt1 = prefix + "<|im_start|>user\nfirst turn hello<|im_end|>\n";
    const std::string prompt2 = prefix + "<|im_start|>user\nsecond turn world<|im_end|>\n";
    const std::size_t seg_off = std::string("<|im_start|>").size();
    const std::size_t lit_abs = seg_off + lit_rel;
    const std::array<ByteSpan, 1> lits{ByteSpan{lit_abs, lit_abs + 10}};
    const std::array<std::size_t, 2> outer_bounds{prefix.size(), prompt1.size()};

    // Cold encode populates cache and matches uncached oracle bit-for-bit.
    const auto cold1   = cached_tok.encode_with_boundaries(prompt1, outer_bounds, {}, lits);
    const auto oracle1 = oracle_tok.encode_with_boundaries(prompt1, outer_bounds, {}, lits);
    if (!boundaries_equal(cold1, oracle1)) { fail_msg("cold encode mismatches uncached oracle"); }
    if (cached_tok.segment_cache_stats().misses < 1 ||
        cached_tok.segment_cache_stats().entries < 1) {
        fail_msg("cold encode did not populate segment cache");
    }

    // Warm repeat hits cache and stays bit-exact.
    const std::uint64_t hits0 = cached_tok.segment_cache_stats().hits;
    const auto warm1          = cached_tok.encode_with_boundaries(prompt1, outer_bounds, {}, lits);
    if (cached_tok.segment_cache_stats().hits <= hits0) { fail_msg("warm repeat missed cache"); }
    if (!boundaries_equal(warm1, oracle1)) { fail_msg("warm repeat mismatches oracle"); }

    // Follow-up turn sharing the prefix hits cache and matches oracle.
    const std::array<std::size_t, 2> bounds2{prefix.size(), prompt2.size()};
    const std::uint64_t hits1 = cached_tok.segment_cache_stats().hits;
    const auto warm2          = cached_tok.encode_with_boundaries(prompt2, bounds2, {}, lits);
    const auto oracle2        = oracle_tok.encode_with_boundaries(prompt2, bounds2, {}, lits);
    if (cached_tok.segment_cache_stats().hits <= hits1) { fail_msg("follow-up turn missed cache"); }
    if (!boundaries_equal(warm2, oracle2)) { fail_msg("follow-up turn mismatches oracle"); }

    // Interior byte boundaries on cached ASCII segment spanning BOTH bitset word 0 (<64 tokens)
    // AND word_idx >= 1 (>100 tokens), covering merged "hello", whole-word "world", mid-token
    // non-exact offsets, duplicate offsets, unsorted order, start=0, and end=size.
    const std::size_t first_hello = seg_off + ascii_body.find("hello");
    const std::size_t late_hello  = seg_off + ascii_body.rfind("hello");
    const std::size_t late_world  = seg_off + ascii_body.rfind("world");
    const std::array<std::size_t, 12> ascii_interior_bounds{
        seg_off + ascii_body.size(),
        first_hello + 2, // token boundary inside "he" (word_idx == 0)
        seg_off + 10,    // right after "assistant\n"
        first_hello + 1, // mid-token inside "he" -> exact_frontier = nullopt
        first_hello + 5, // end of first "hello"
        late_hello + 2,  // mid-word token boundary well past token index 64 (word_idx >= 1)
        late_hello + 5,  // word end well past token index 64 (word_idx >= 1)
        late_world + 2,  // mid-word inside whole-word "world" (word_idx >= 1)
        late_world + 5,  // end of whole-word "world" (word_idx >= 1)
        seg_off,         // start of segment
        late_hello + 2,  // duplicate offset
        prompt1.size(),
    };
    const std::uint64_t hits_int = cached_tok.segment_cache_stats().hits;
    const auto warm_int =
        cached_tok.encode_with_boundaries(prompt1, ascii_interior_bounds, {}, lits);
    const auto oracle_int =
        oracle_tok.encode_with_boundaries(prompt1, ascii_interior_bounds, {}, lits);
    if (cached_tok.segment_cache_stats().hits <= hits_int) {
        fail_msg("ASCII interior boundaries failed to hit segment cache");
    }
    if (!boundaries_equal(warm_int, oracle_int)) {
        fail_msg("ASCII interior boundary cached encode mismatches oracle");
    }
    // Verify the late boundaries actually sit past token index 64 (exercising word_idx >= 1).
    if (!oracle_int.boundaries[6].exact_frontier || *oracle_int.boundaries[6].exact_frontier < 65) {
        fail_msg("late interior boundary did not reach token index >= 65");
    }

    // Warming a fresh tokenizer via an interior-boundary call first, then reusing for outer bounds.
    {
        auto fresh_tok      = make_fresh_cached();
        const auto cold_int = fresh_tok->encode_with_boundaries(prompt1, ascii_interior_bounds, {}, lits);
        if (!boundaries_equal(cold_int, oracle_int)) {
            fail_msg("cold interior-boundary encode mismatches oracle");
        }
        const std::uint64_t hits_after_int = fresh_tok->segment_cache_stats().hits;
        const auto warm_outer_after_int =
            fresh_tok->encode_with_boundaries(prompt1, outer_bounds, {}, lits);
        if (fresh_tok->segment_cache_stats().hits <= hits_after_int) {
            fail_msg("cache entry created during interior-boundary call was not reused");
        }
        if (!boundaries_equal(warm_outer_after_int, oracle1)) {
            fail_msg("outer-boundary reuse of interior-warmed entry mismatches oracle");
        }
    }

    // EXACT max_tokens BOUNDARY REGRESSION TEST:
    // Segment token count + 1 leading <|im_start|> token == max_tokens, followed by <|im_end|>.
    const std::size_t seg_tokens =
        oracle_tok.encode(ascii_body, EncodeOptionsT{.parse_added_tokens = false}).size();
    const std::size_t exact_limit = 1U + seg_tokens;
    const std::array<std::size_t, 2> seg_end_bounds{seg_off + ascii_body.size(), prefix.size()};

    const std::uint64_t hits_exact = cached_tok.segment_cache_stats().hits;
    const auto exact_warm          = cached_tok.encode_with_boundaries(
        prompt1, seg_end_bounds, EncodeOptionsT{.max_tokens = exact_limit}, lits);
    const auto exact_oracle = oracle_tok.encode_with_boundaries(
        prompt1, seg_end_bounds, EncodeOptionsT{.max_tokens = exact_limit}, lits);
    if (cached_tok.segment_cache_stats().hits <= hits_exact) {
        fail_msg("exact max_tokens boundary did not hit segment cache");
    }
    if (exact_warm.input_ids.size() != exact_limit) {
        fail_msg("exact max_tokens boundary blew past max_tokens");
    }
    if (!boundaries_equal(exact_warm, exact_oracle)) {
        fail_msg("exact max_tokens boundary mismatches uncached oracle");
    }

    // Mid-segment max_tokens truncation hits cache directly and matches oracle bit-for-bit.
    const std::uint64_t hits_trunc = cached_tok.segment_cache_stats().hits;
    const auto trunc_warm          = cached_tok.encode_with_boundaries(
        prompt1, ascii_interior_bounds, EncodeOptionsT{.max_tokens = 25}, lits);
    const auto trunc_oracle = oracle_tok.encode_with_boundaries(
        prompt1, ascii_interior_bounds, EncodeOptionsT{.max_tokens = 25}, lits);
    if (cached_tok.segment_cache_stats().hits <= hits_trunc) {
        fail_msg("truncated encode did not hit segment cache");
    }
    if (trunc_warm.input_ids.size() != 25 || !boundaries_equal(trunc_warm, trunc_oracle)) {
        fail_msg("truncated cached encode mismatches oracle");
    }

    // parse_added_tokens = false: warm encode() hits cache and matches exact_limit.
    const std::uint64_t hits_raw0 = cached_tok.segment_cache_stats().hits;
    const auto raw_cold =
        cached_tok.encode(ascii_body, EncodeOptionsT{.parse_added_tokens = false});
    const auto raw_warm =
        cached_tok.encode(ascii_body, EncodeOptionsT{.parse_added_tokens = false});
    const auto raw_oracle =
        oracle_tok.encode(ascii_body, EncodeOptionsT{.parse_added_tokens = false});
    if (cached_tok.segment_cache_stats().hits <= hits_raw0 || raw_cold != raw_oracle ||
        raw_warm != raw_oracle) {
        fail_msg("parse_added_tokens=false cache hit/parity failed");
    }
    const std::array<std::size_t, 2> raw_bounds{0, ascii_body.size()};
    const auto raw_exact_warm = cached_tok.encode_with_boundaries(
        ascii_body, raw_bounds,
        EncodeOptionsT{.parse_added_tokens = false, .max_tokens = seg_tokens});
    const auto raw_exact_oracle = oracle_tok.encode_with_boundaries(
        ascii_body, raw_bounds,
        EncodeOptionsT{.parse_added_tokens = false, .max_tokens = seg_tokens});
    if (!boundaries_equal(raw_exact_warm, raw_exact_oracle)) {
        fail_msg("parse_added_tokens=false exact max_tokens boundary mismatches oracle");
    }

    // 2. Non-ASCII already-NFC UTF-8 segment (em-dash + CJK right after "assistant\n") with
    // safe interior boundaries (exercises the zero-utf8proc safe-NFC-split fast path).
    std::string utf8_nfc = "assistant\n\xE4\xBD\xA0\xE5\xA5\xBD caf\xC3\xA9 \xE2\x80\x94 ";
    while (utf8_nfc.size() < 360) {
        utf8_nfc += "hello world caf\xC3\xA9 \xE2\x80\x94 \xE4\xBD\xA0\xE5\xA5\xBD; ";
    }
    const std::string utf8_prompt = "<|im_start|>" + utf8_nfc + "<|im_end|>";
    const std::size_t last_world_u8 = seg_off + utf8_nfc.rfind("world");
    const std::array<std::size_t, 5> utf8_bounds{
        seg_off + 10,        // right after "assistant\n" before CJK '你' (safe via prev=='\n')
        seg_off + 17,        // after "你好 " before 'c' (safe via at < 0x80)
        seg_off + 22,        // after "café" before ' ' (safe via at < 0x80)
        last_world_u8 + 5,   // late whole-word boundary past bit 64
        seg_off + utf8_nfc.size(),
    };
    (void)cached_tok.encode_with_boundaries(utf8_prompt, {}); // warm without boundaries
    const std::uint64_t hits_u8 = cached_tok.segment_cache_stats().hits;
    const auto u8_warm          = cached_tok.encode_with_boundaries(utf8_prompt, utf8_bounds);
    const auto u8_oracle        = oracle_tok.encode_with_boundaries(utf8_prompt, utf8_bounds);
    if (cached_tok.segment_cache_stats().hits <= hits_u8) {
        fail_msg("UTF-8 NFC interior boundary did not hit cache");
    }
    if (!boundaries_equal(u8_warm, u8_oracle)) {
        fail_msg("UTF-8 NFC interior boundary cached encode mismatches oracle");
    }

    // 3. Non-ASCII NFD segment (cafe + U+0301 -> nfc_changed=true under NFC pipelines):
    // test boundary after combining mark, boundary splitting e | U+0301, and split UTF-8 byte.
    std::string nfd_body = "system\ncafe\xCC\x81 ";
    while (nfd_body.size() < 320) { nfd_body += "hello world cafe\xCC\x81; "; }
    const std::string nfd_prompt = "<|im_start|>" + nfd_body + "<|im_end|>";
    (void)cached_tok.encode_with_boundaries(nfd_prompt, {}); // warm cache

    const std::array<std::size_t, 3> nfd_after_bounds{
        seg_off + 13, // after "system\ncafe\xCC\x81"
        seg_off + 200,
        seg_off + nfd_body.size(),
    };
    const std::uint64_t hits_nfd1 = cached_tok.segment_cache_stats().hits;
    const auto nfd_after_warm     = cached_tok.encode_with_boundaries(nfd_prompt, nfd_after_bounds);
    const auto nfd_after_oracle   = oracle_tok.encode_with_boundaries(nfd_prompt, nfd_after_bounds);
    if (cached_tok.segment_cache_stats().hits <= hits_nfd1) {
        fail_msg("NFD interior boundary (after mark) did not hit cache");
    }
    if (!boundaries_equal(nfd_after_warm, nfd_after_oracle)) {
        fail_msg("NFD interior boundary (after mark) mismatches oracle");
    }

    const std::array<std::size_t, 3> nfd_split_bounds{
        seg_off,
        seg_off + 11, // between 'e' and '\xCC\x81'
        seg_off + nfd_body.size(),
    };
    const std::uint64_t hits_nfd2 = cached_tok.segment_cache_stats().hits;
    const auto nfd_split_warm     = cached_tok.encode_with_boundaries(nfd_prompt, nfd_split_bounds);
    const auto nfd_split_oracle   = oracle_tok.encode_with_boundaries(nfd_prompt, nfd_split_bounds);
    if (cached_tok.segment_cache_stats().hits <= hits_nfd2) {
        fail_msg("NFD composition-split boundary did not hit cache");
    }
    if (!boundaries_equal(nfd_split_warm, nfd_split_oracle)) {
        fail_msg("NFD composition-split boundary mismatches oracle");
    }

    if (nfc) {
        const std::array<std::size_t, 1> bad_utf8_bound{seg_off + 12};
        bool oracle_threw = false;
        bool warm_threw   = false;
        try {
            (void)oracle_tok.encode_with_boundaries(nfd_prompt, bad_utf8_bound);
        } catch (const std::invalid_argument&) { oracle_threw = true; }
        try {
            (void)cached_tok.encode_with_boundaries(nfd_prompt, bad_utf8_bound);
        } catch (const std::invalid_argument&) { warm_threw = true; }
        if (!oracle_threw || !warm_threw) {
            fail_msg("split UTF-8 codepoint boundary exception parity failed");
        }
    }

    return failures;
}

int test_text_tokenizer_pipelines() {
    int failures               = 0;
    const std::string tok_json = make_test_tokenizer_json();
    const std::string tok_cfg  = make_test_tokenizer_config();

    struct Case {
        TokenizerPipeline pipeline;
        bool nfc;
        bool ignore_merges;
        const char* name;
    };
    constexpr std::array<Case, 3> cases{{
        {TokenizerPipeline::Qwen, true, false, "text::Tokenizer/Qwen"},
        {TokenizerPipeline::Inkling, false, true, "text::Tokenizer/Inkling"},
        {TokenizerPipeline::Tekken, false, false, "text::Tokenizer/Tekken"},
    }};

    for (const Case& tc : cases) {
        const auto make_cached = [&]() {
            return std::make_unique<infernix::text::Tokenizer>(infernix::text::TokenizerResources{
                .tokenizer_json         = tok_json,
                .tokenizer_config_json  = tok_cfg,
                .generation_config_json = R"({"eos_token_id":262})",
                .pipeline               = tc.pipeline,
            });
        };
        const auto cached_tok = make_cached();
        const infernix::text::Tokenizer oracle_tok(infernix::text::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
            .pipeline               = tc.pipeline,
            .segment_cache          = SegmentCacheConfig{.max_entries = 0},
        });
        failures += test_common_tokenizer_parity<infernix::text::Tokenizer,
                                                 infernix::text::EncodeOptions>(
            *cached_tok, oracle_tok, make_cached, tc.nfc, tc.ignore_merges, tc.name);

        // Forced splits: verify BOTH sub-pieces >= 256B hit cache and exact max_tokens at split.
        std::string left_part(270, 'a');
        std::string right_part(270, 'b');
        const std::string full = "<|im_start|>" + left_part + right_part + "<|im_end|>";
        const std::array<std::size_t, 1> splits{12 + left_part.size()};
        const std::array<std::size_t, 2> bounds{12 + left_part.size(), full.size()};

        (void)cached_tok->encode_with_boundaries(full, bounds, {}, {}, splits);
        const std::uint64_t hits_before = cached_tok->segment_cache_stats().hits;
        const auto split_warm = cached_tok->encode_with_boundaries(full, bounds, {}, {}, splits);
        const auto split_oracle =
            oracle_tok.encode_with_boundaries(full, bounds, {}, {}, splits);
        failures += check(cached_tok->segment_cache_stats().hits >= hits_before + 2,
                          "forced_splits hit cache for both >=256B sub-pieces");
        failures += check(boundaries_equal(split_warm, split_oracle),
                          "forced_splits cached encode matches oracle");

        const std::size_t left_tokens =
            oracle_tok.encode(left_part, {.parse_added_tokens = false}).size();
        const auto split_exact_warm = cached_tok->encode_with_boundaries(
            full, bounds, {.max_tokens = 1U + left_tokens}, {}, splits);
        const auto split_exact_oracle = oracle_tok.encode_with_boundaries(
            full, bounds, {.max_tokens = 1U + left_tokens}, {}, splits);
        failures += check(split_exact_warm.input_ids.size() == 1U + left_tokens &&
                              boundaries_equal(split_exact_warm, split_exact_oracle),
                          "forced_splits exact max_tokens at split matches oracle");
    }

    return failures;
}

int test_qwen3_5_frontend_tokenizer() {
    namespace qf              = infernix::models::qwen3_5::frontend;
    int failures              = 0;
    const std::string tok_cfg = make_test_tokenizer_config();

    struct Case {
        bool nfc;
        bool ignore_merges;
        const char* name;
    };
    constexpr std::array<Case, 2> cases{{
        {true, false, "qwen3_5::frontend::Tokenizer/NFC"},
        {false, true, "qwen3_5::frontend::Tokenizer/Qwen4-tiktoken"},
    }};

    for (const Case& tc : cases) {
        const std::string tok_json =
            make_test_tokenizer_json(/*include_pipeline_fields=*/true, tc.nfc, tc.ignore_merges);
        const auto make_cached = [&]() {
            return std::make_unique<qf::Tokenizer>(qf::TokenizerResources{
                .tokenizer_json         = tok_json,
                .tokenizer_config_json  = tok_cfg,
                .generation_config_json = R"({"eos_token_id":262})",
            });
        };
        const auto cached_tok = make_cached();
        const qf::Tokenizer oracle_tok(qf::TokenizerResources{
            .tokenizer_json         = tok_json,
            .tokenizer_config_json  = tok_cfg,
            .generation_config_json = R"({"eos_token_id":262})",
            .segment_cache          = SegmentCacheConfig{.max_entries = 0},
        });
        failures += test_common_tokenizer_parity<qf::Tokenizer, qf::EncodeOptions>(
            *cached_tok, oracle_tok, make_cached, tc.nfc, tc.ignore_merges, tc.name);
    }

    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_cache_lru_and_bounds();
    failures += test_cache_concurrency();
    failures += test_text_tokenizer_pipelines();
    failures += test_qwen3_5_frontend_tokenizer();
    if (failures == 0) { std::cout << "segment cache: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
