#pragma once

#include <cstdint>
#include <string_view>

namespace infernix::text {

// True when a token's bytes can carry a CJK, kana, hangul or fullwidth character, so a server that
// bans them (--ban-cjk) never draws a token that starts one: a UTF-8 lead byte E3..ED (U+3000..U+DFFF:
// CJK symbols and punctuation, kana, bopomofo, CJK ideographs and extension A, Yi, hangul syllables) or EF
// followed by BC, BD or BE (U+FF00..U+FFBF: fullwidth forms, halfwidth katakana and hangul).
//
// Everything else stays drawable, in particular Latin with every Vietnamese or German accent (C3, E1),
// general punctuation, arrows and math (E2), box drawing, emoji (F0) and the variation selectors (EF B8).
// The rule reads raw token bytes, so a token that holds only a fragment of such a character is judged by
// the lead byte it carries, and a byte-level token that splits one character is covered by the token
// that starts it. Out of scope on purpose: CJK extension B and later (F0 A0..F0 AF), the rare CJK radicals
// (E2 BA..E2 BF) and U+FFC0..U+FFEF.
[[nodiscard]] constexpr bool is_cjk_token_bytes(std::string_view bytes) noexcept {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const auto b = static_cast<std::uint8_t>(bytes[i]);
        if (b >= 0xE3 && b <= 0xED) { return true; }
        if (b == 0xEF && i + 1 < bytes.size()) {
            const auto next = static_cast<std::uint8_t>(bytes[i + 1]);
            if (next >= 0xBC && next <= 0xBE) { return true; }
        }
    }
    return false;
}

} // namespace infernix::text
