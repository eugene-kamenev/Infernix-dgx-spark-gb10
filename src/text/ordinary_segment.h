#pragma once

#include "text/segment_cache.h"
#include "text/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::text::detail {

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

[[nodiscard]] inline bool is_ascii(std::string_view text) noexcept {
    for (const char byte : text) {
        if (static_cast<unsigned char>(byte) >= 0x80U) { return false; }
    }
    return true;
}

inline void mark_word_end_bit(std::vector<std::uint64_t>* word_end_bits,
                              std::size_t local_token_index) {
    if (word_end_bits == nullptr) { return; }
    const std::size_t word_idx = local_token_index >> 6U;
    if (word_end_bits->size() <= word_idx) { word_end_bits->resize(word_idx + 1U, 0ULL); }
    (*word_end_bits)[word_idx] |= (1ULL << (local_token_index & 63U));
}

[[nodiscard]] inline bool bit_is_set(std::span<const std::uint64_t> word_end_bits,
                                     std::size_t token_index) noexcept {
    const std::size_t word = token_index >> 6U;
    return word < word_end_bits.size() &&
           ((word_end_bits[word] >> (token_index & 63U)) & 1ULL) != 0ULL;
}

// Given valid UTF-8 `text` that is already in NFC (NFC(text) == text), splitting at `offset` is
// guaranteed to preserve UTF-8 validity and NFC invariance (NFC(text[..offset)) == text[..offset)
// and NFC(text[offset..)) == text[offset..)) when `offset` is not inside a multi-byte UTF-8
// sequence and either:
// - text[offset] < 0x80 (every ASCII codepoint has ccc=0, no decomposition, and never composes
//   leftward in Unicode), or
// - text[offset - 1] is ASCII whitespace (\n, \r, ' ', '\t') and text[offset] is a UTF-8 lead
//   byte (ASCII whitespace has ccc=0 and never composes rightward in Unicode).
[[nodiscard]] inline bool is_safe_nfc_split(std::string_view text, std::size_t offset) noexcept {
    if (offset == 0 || offset == text.size()) { return true; }
    const unsigned char at = static_cast<unsigned char>(text[offset]);
    if ((at & 0xC0U) == 0x80U) { return false; }
    if (at < 0x80U) { return true; }
    const unsigned char prev = static_cast<unsigned char>(text[offset - 1U]);
    return prev == '\n' || prev == '\r' || prev == ' ' || prev == '\t';
}

[[nodiscard]] inline bool
all_safe_nfc_splits(std::string_view text, std::size_t text_offset,
                    std::span<const IndexedByteBoundary> boundaries) noexcept {
    return std::all_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
        return is_safe_nfc_split(text, boundary.offset - text_offset);
    });
}

template <typename BoundaryEncoded, typename BoundaryResult, typename NormalizedBoundaryAt>
void resolve_word_bit_boundaries(BoundaryEncoded& encoded,
                                 std::span<const IndexedByteBoundary> boundaries,
                                 NormalizedBoundaryAt&& normalized_boundary_at,
                                 std::size_t token_base, std::span<const int> segment_tokens,
                                 std::span<const std::uint64_t> word_end_bits,
                                 std::span<const std::string> decoded_token_bytes) {
    std::size_t token_cursor    = 0;
    std::size_t prev_token_end  = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundary_at(request);
        while (token_cursor < segment_tokens.size()) {
            const std::size_t next_end =
                prev_token_end +
                decoded_token_bytes[static_cast<std::size_t>(segment_tokens[token_cursor])].size();
            if (next_end > normalized_boundary) { break; }
            prev_token_end      = next_end;
            const bool word_end = bit_is_set(word_end_bits, token_cursor);
            ++token_cursor;
            if (word_end) { stable_frontier = token_base + token_cursor; }
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && prev_token_end == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = BoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
}

template <typename BoundaryEncoded, typename BoundaryResult>
void resolve_segment_boundaries(BoundaryEncoded& encoded, std::string_view text,
                                std::size_t text_offset,
                                std::span<const IndexedByteBoundary> boundaries,
                                std::size_t token_base, std::span<const int> segment_tokens,
                                std::span<const std::uint64_t> word_end_bits,
                                std::span<const std::string> decoded_token_bytes, bool nfc,
                                bool nfc_changed, std::string_view precomputed_normalized,
                                bool has_internal_boundary) {
    const std::size_t token_end = token_base + segment_tokens.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                BoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return;
    }

    if (!nfc || (!nfc_changed && all_safe_nfc_splits(text, text_offset, boundaries))) {
        resolve_word_bit_boundaries<BoundaryEncoded, BoundaryResult>(
            encoded, boundaries,
            [&](std::size_t request) { return boundaries[request].offset - text_offset; },
            token_base, segment_tokens, word_end_bits, decoded_token_bytes);
        return;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(text.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            independently_normalized +=
                unicode_internal::normalize_nfc(text.substr(raw_begin, raw_end - raw_begin));
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += unicode_internal::normalize_nfc(text.substr(raw_begin));
    }

    std::string reconstructed_normalized;
    std::string_view normalized_view = text;
    if (nfc_changed) {
        if (!precomputed_normalized.empty()) {
            normalized_view = precomputed_normalized;
        } else {
            std::size_t total_len = 0;
            for (const int id : segment_tokens) {
                total_len += decoded_token_bytes[static_cast<std::size_t>(id)].size();
            }
            reconstructed_normalized.reserve(total_len);
            for (const int id : segment_tokens) {
                reconstructed_normalized += decoded_token_bytes[static_cast<std::size_t>(id)];
            }
            normalized_view = reconstructed_normalized;
        }
    }

    if (independently_normalized != normalized_view) {
        // A requested marker splits a canonical-composition sequence. The full token stream stays
        // authoritative; conservatively retain only the preceding added-token/ordinary boundary.
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    BoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] =
                    BoundaryResult{.exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return;
    }

    resolve_word_bit_boundaries<BoundaryEncoded, BoundaryResult>(
        encoded, boundaries, [&](std::size_t request) { return normalized_boundaries[request]; },
        token_base, segment_tokens, word_end_bits, decoded_token_bytes);
}

// Unified cache-aware ordinary-text encoder shared by both infernix::text::Tokenizer and
// infernix::models::qwen3_5::frontend::Tokenizer.
template <typename BoundaryEncoded, typename BoundaryResult, typename EncodeNormalizedFn>
bool append_ordinary_segment(BoundaryEncoded& encoded, std::string_view text,
                             std::size_t text_offset,
                             std::span<const IndexedByteBoundary> boundaries,
                             std::span<const std::string> decoded_token_bytes, bool nfc,
                             std::size_t max_tokens, std::vector<std::uint64_t>& word_end_bits,
                             SegmentTokenCache* segment_cache,
                             EncodeNormalizedFn&& encode_normalized) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                BoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }
    if (encoded.input_ids.size() >= max_tokens) { return false; }

    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    const bool cacheable = segment_cache != nullptr && segment_cache->eligible(text.size());
    std::size_t key_hash = 0;
    if (cacheable) {
        if (const auto cached = segment_cache->find(text, &key_hash)) {
            const std::size_t remaining = max_tokens - encoded.input_ids.size();
            if (cached->tokens.size() >= remaining) {
                encoded.input_ids.insert(
                    encoded.input_ids.end(), cached->tokens.begin(),
                    cached->tokens.begin() + static_cast<std::ptrdiff_t>(remaining));
                return false;
            }
            encoded.input_ids.insert(encoded.input_ids.end(), cached->tokens.begin(),
                                     cached->tokens.end());
            resolve_segment_boundaries<BoundaryEncoded, BoundaryResult>(
                encoded, text, text_offset, boundaries, token_base, cached->tokens,
                cached->word_end_bits, decoded_token_bytes, nfc, cached->nfc_changed,
                /*precomputed_normalized=*/{}, has_internal_boundary);
            return true;
        }
    }

    const bool ascii_only = nfc ? is_ascii(text) : false;
    std::string nfc_text;
    if (nfc && !ascii_only) { nfc_text = unicode_internal::normalize_nfc(text); }
    const std::string_view normalized = (nfc && !ascii_only) ? std::string_view(nfc_text) : text;
    const bool nfc_changed            = nfc && !ascii_only && normalized != text;
    const bool need_word_bits         = cacheable || has_internal_boundary;
    if (need_word_bits) { word_end_bits.clear(); }
    if (!encode_normalized(normalized, token_base, need_word_bits ? &word_end_bits : nullptr)) {
        return false;
    }
    const std::span<const int> segment_tokens =
        std::span<const int>(encoded.input_ids).subspan(token_base);
    if (cacheable) {
        segment_cache->insert_with_hash(text, key_hash, segment_tokens, word_end_bits, nfc_changed);
    }
    resolve_segment_boundaries<BoundaryEncoded, BoundaryResult>(
        encoded, text, text_offset, boundaries, token_base, segment_tokens, word_end_bits,
        decoded_token_bytes, nfc, nfc_changed, normalized, has_internal_boundary);
    return true;
}

} // namespace infernix::text::detail
