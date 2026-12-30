#include "text/segment_cache.h"
#include "text/tokenizer.h"

#include <array>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using infernix::text::BoundaryEncodedText;
using infernix::text::ByteSpan;
using infernix::text::EncodeOptions;
using infernix::text::SegmentTokenCache;
using infernix::text::Tokenizer;
using infernix::text::TokenizerPipeline;
using infernix::text::TokenizerResources;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

bool boundaries_equal(const BoundaryEncodedText& lhs, const BoundaryEncodedText& rhs) {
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

// Minimal valid GPT-2 byte-level BPE tokenizer JSON (all 256 byte tokens + a few merges +
// <|im_start|>/<|im_end|> added tokens) for deterministic, self-contained parity tests.
std::string make_test_tokenizer_json() {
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

    const auto b2u = byte_to_unicode();
    std::string json = R"({"version":"1.0","added_tokens":[)"
                       R"({"id":261,"content":"<|im_start|>","single_word":false,)"
                       R"("lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
                       R"({"id":262,"content":"<|im_end|>","single_word":false,)"
                       R"("lstrip":false,"rstrip":false,"normalized":false,"special":true})"
                       R"(],"model":{"type":"BPE","vocab":{)";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) { json.push_back(','); }
        json += '"' + json_escape(b2u[static_cast<std::size_t>(b)]) + "\":" + std::to_string(b);
    }
    json += R"(,"he":256,"ll":257,"lo":258,"hell":259,"hello":260})";
    json += R"(,"merges":["h e","l l","l o","he ll","hell o"]}})";
    return json;
}

int test_cache_lru_and_bounds() {
    int failures = 0;
    SegmentTokenCache cache(SegmentTokenCache::Config{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 64,
        .max_entries       = 2,
        .max_total_bytes   = 128,
    });

    const std::vector<int> t1{1, 2, 3};
    const std::vector<int> t2{4, 5, 6};
    const std::vector<int> t3{7, 8, 9};

    // Below min_segment_bytes is ignored.
    cache.insert("abc", t1);
    failures += check(cache.size() == 0, "below min_segment_bytes must not be cached");
    failures += check(cache.find("abc") == nullptr, "below min_segment_bytes lookup returns null");

    // Above max_entry_bytes is ignored.
    const std::string huge(80, 'x');
    cache.insert(huge, t1);
    failures += check(cache.size() == 0, "above max_entry_bytes must not be cached");

    // Basic insert, hit, LRU promotion, and eviction.
    cache.insert("aaaa", t1);
    cache.insert("bbbb", t2);
    failures += check(cache.size() == 2, "two entries cached");
    const auto hit_a = cache.find("aaaa"); // promotes "aaaa" ahead of "bbbb"
    failures += check(hit_a != nullptr && *hit_a == t1, "hit returns exact tokens");
    failures += check(cache.hits() == 1, "hit counter incremented");

    cache.insert("cccc", t3); // must evict LRU ("bbbb")
    failures += check(cache.size() == 2, "max_entries cap enforced");
    failures += check(cache.find("bbbb") == nullptr, "LRU entry evicted");
    failures += check(cache.find("aaaa") != nullptr, "promoted MRU entry retained");
    failures += check(cache.find("cccc") != nullptr, "newly inserted entry retained");

    // Byte-budget eviction.
    SegmentTokenCache byte_limited(SegmentTokenCache::Config{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 32,
        .max_entries       = 16,
        .max_total_bytes   = 32,
    });
    const std::vector<int> four_ints{10, 11, 12, 13}; // 16 bytes + 8 key = 24 bytes
    byte_limited.insert("12345678", four_ints);
    byte_limited.insert("abcdefgh", four_ints); // 24 + 24 > 32 -> evicts first
    failures += check(byte_limited.size() == 1, "max_total_bytes cap enforced");
    failures += check(byte_limited.total_bytes() <= 32, "total_bytes stays within budget");
    failures += check(byte_limited.find("12345678") == nullptr, "oldest evicted on byte budget");
    failures += check(byte_limited.find("abcdefgh") != nullptr, "newest retained on byte budget");

    return failures;
}

int test_cache_concurrency() {
    int failures = 0;
    SegmentTokenCache cache(SegmentTokenCache::Config{
        .min_segment_bytes = 4,
        .max_entry_bytes   = 4096,
        .max_entries       = 32,
        .max_total_bytes   = 65536,
    });

    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid] {
            for (int iter = 0; iter < 400; ++iter) {
                const int key_id = (iter + tid) % 48;
                const std::string key = "segment_key_" + std::to_string(key_id) + "_payload";
                const std::vector<int> expected{key_id, key_id + 1, key_id + 2};
                if (const auto hit = cache.find(key)) {
                    if (*hit != expected) {
                        std::cerr << "FAIL: concurrent cache returned mismatched tokens\n";
                        std::abort();
                    }
                } else {
                    cache.insert(key, expected);
                }
            }
        });
    }
    for (auto& t : threads) { t.join(); }
    failures += check(cache.hits() > 0, "concurrent workload achieved cache hits");
    failures += check(cache.size() <= 32, "concurrent cache respected max_entries");
    return failures;
}

int test_tokenizer_bit_exact_parity() {
    int failures = 0;
    const std::string tok_json = make_test_tokenizer_json();
    const std::string tok_cfg =
        R"({"added_tokens_decoder":{)"
        R"("261":{"content":"<|im_start|>","single_word":false,"lstrip":false,)"
        R"("rstrip":false,"normalized":false,"special":true},)"
        R"("262":{"content":"<|im_end|>","single_word":false,"lstrip":false,)"
        R"("rstrip":false,"normalized":false,"special":true}}})";
    Tokenizer tokenizer(TokenizerResources{
        .tokenizer_json           = tok_json,
        .tokenizer_config_json    = tok_cfg,
        .generation_config_json   = R"({"eos_token_id":262})",
        .pipeline                 = TokenizerPipeline::Qwen,
    });

    // Build a >256-byte system prompt with NFC combining sequence (e + U+0301) and embedded literal
    // <|im_end|> so caching exercises added-token barriers, literal_spans, and NFC normalization.
    std::string sys_body = "system\nAlways verify before executing. cafe\xCC\x81 ";
    while (sys_body.size() < 400) { sys_body += "hello world tool_schema parameter value; "; }
    const std::size_t lit_rel = sys_body.size();
    sys_body += "<|im_end|>";
    sys_body += " trailing instructions after literal tag.";

    const std::string prefix = "<|im_start|>" + sys_body + "<|im_end|>\n";
    const std::string prompt1 = prefix + "<|im_start|>user\nfirst turn<|im_end|>\n";
    const std::string prompt2 = prefix + "<|im_start|>user\nsecond turn hello<|im_end|>\n";
    const std::size_t lit_abs = std::string("<|im_start|>").size() + lit_rel;
    const std::array<ByteSpan, 1> lits{ByteSpan{lit_abs, lit_abs + 10}};
    const std::array<std::size_t, 2> outer_bounds{prefix.size(), prompt1.size()};

    // Cold encode populates the segment cache for sys_body.
    const auto cold1 = tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits);
    failures += check(tokenizer.segment_cache().misses() >= 1, "cold encode recorded cache miss");
    failures += check(tokenizer.segment_cache().size() >= 1, "cold encode populated segment cache");

    // Warm encode on same prefix + same tail must be 100% bit-exact and hit the cache.
    const std::uint64_t hits_before = tokenizer.segment_cache().hits();
    const auto warm1 = tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits);
    failures += check(tokenizer.segment_cache().hits() > hits_before,
                      "warm repeat hit segment cache");
    failures += check(boundaries_equal(cold1, warm1),
                      "warm repeat matches cold encode bit-for-bit");

    // Follow-up turn sharing the same system prefix hits cache and matches cleared-cache encode.
    const std::array<std::size_t, 2> bounds2{prefix.size(), prompt2.size()};
    const std::uint64_t hits_before2 = tokenizer.segment_cache().hits();
    const auto warm2 = tokenizer.encode_with_boundaries(prompt2, bounds2, {}, lits);
    failures += check(tokenizer.segment_cache().hits() > hits_before2,
                      "follow-up turn hit cached system segment");
    tokenizer.clear_segment_cache();
    const auto cold2 = tokenizer.encode_with_boundaries(prompt2, bounds2, {}, lits);
    failures += check(boundaries_equal(cold2, warm2),
                      "follow-up cached encode matches cold encode");

    // Interior byte boundary inside the cached segment must bypass cache and stay bit-exact.
    const std::array<std::size_t, 2> interior_bounds{50, prefix.size()};
    const std::uint64_t hits_interior = tokenizer.segment_cache().hits();
    const auto with_interior = tokenizer.encode_with_boundaries(prompt1, interior_bounds, {}, lits);
    failures += check(tokenizer.segment_cache().hits() == hits_interior,
                      "interior byte boundary bypasses segment cache");
    tokenizer.clear_segment_cache();
    const auto cold_interior = tokenizer.encode_with_boundaries(prompt1, interior_bounds, {}, lits);
    failures += check(boundaries_equal(cold_interior, with_interior),
                      "interior boundary result matches uncached encode");

    // max_tokens truncation must fall through and match uncached truncation bit-for-bit.
    (void)tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits); // warm cache
    const auto trunc_warm = tokenizer.encode_with_boundaries(
        prompt1, outer_bounds, EncodeOptions{.max_tokens = 25}, lits);
    tokenizer.clear_segment_cache();
    const auto trunc_cold = tokenizer.encode_with_boundaries(
        prompt1, outer_bounds, EncodeOptions{.max_tokens = 25}, lits);
    failures += check(trunc_warm.input_ids.size() == 25, "max_tokens truncation respected");
    failures += check(boundaries_equal(trunc_cold, trunc_warm),
                      "truncated cached encode matches cold encode");

    // Forced split inside an ordinary segment still matches uncached encode.
    const std::array<std::size_t, 1> splits{120};
    (void)tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits, splits);
    const auto split_warm =
        tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits, splits);
    tokenizer.clear_segment_cache();
    const auto split_cold =
        tokenizer.encode_with_boundaries(prompt1, outer_bounds, {}, lits, splits);
    failures += check(boundaries_equal(split_cold, split_warm),
                      "forced_splits cached encode matches cold encode");

    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_cache_lru_and_bounds();
    failures += test_cache_concurrency();
    failures += test_tokenizer_bit_exact_parity();
    if (failures == 0) { std::cout << "segment cache: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
