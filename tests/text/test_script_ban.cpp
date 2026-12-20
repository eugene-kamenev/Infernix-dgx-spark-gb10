#include "text/script_ban.h"

#include <iostream>
#include <string_view>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

using infernix::text::is_cjk_token_bytes;

} // namespace

int main() {
    int failures = 0;
    // Banned: ideographs, kana, hangul, CJK punctuation, fullwidth forms, also behind a Latin prefix.
    failures += check(is_cjk_token_bytes("\xE5\x8E\x9F"), "U+539F (ideograph) must be banned");
    failures += check(is_cjk_token_bytes("\xE7\xBC\x9D"), "U+7F1D (ideograph) must be banned");
    failures += check(is_cjk_token_bytes("\xE3\x81\x82"), "U+3042 (hiragana) must be banned");
    failures += check(is_cjk_token_bytes("\xE3\x82\xAB"), "U+30AB (katakana) must be banned");
    failures += check(is_cjk_token_bytes("\xE3\x80\x82"), "U+3002 (ideographic full stop) must be banned");
    failures += check(is_cjk_token_bytes("\xEA\xB0\x80"), "U+AC00 (hangul syllable) must be banned");
    failures += check(is_cjk_token_bytes("\xED\x9E\xA3"), "U+D7A3 (last hangul syllable) must be banned");
    failures += check(is_cjk_token_bytes("\xEF\xBC\x88"), "U+FF08 (fullwidth parenthesis) must be banned");
    failures += check(is_cjk_token_bytes("\xEF\xBD\xB1"), "U+FF71 (halfwidth katakana) must be banned");
    failures += check(is_cjk_token_bytes(" gi\xE1\xBA\xA3i \xE5\x8E\x9F"), "a CJK lead byte after Latin text must be banned");
    failures += check(is_cjk_token_bytes("\xE5"), "a bare CJK lead byte must be banned");
    failures += check(is_cjk_token_bytes("\xEF\xBC"), "a fullwidth prefix without its last byte must be banned");

    // Allowed: ASCII, Vietnamese, German, punctuation, arrows, emoji, specials.
    failures += check(!is_cjk_token_bytes(""), "an empty token is allowed");
    failures += check(!is_cjk_token_bytes(" the"), "ASCII is allowed");
    failures += check(!is_cjk_token_bytes("<|im_end|>"), "a special token is allowed");
    failures += check(!is_cjk_token_bytes("gi\xE1\xBA\xA3i th\xC3\xAD" "ch"), "Vietnamese (E1 BA, C3) is allowed");
    failures += check(!is_cjk_token_bytes("\xE1\xBA\xBF"), "U+1EBF (e with circumflex and acute) is allowed");
    failures += check(!is_cjk_token_bytes("\xC3\xA4\xC3\xB6\xC3\xBC\xC3\x9F"), "German umlauts are allowed");
    failures += check(!is_cjk_token_bytes("\xE2\x80\x94"), "U+2014 (em dash) is allowed");
    failures += check(!is_cjk_token_bytes("\xE2\x80\xA6"), "U+2026 (ellipsis) is allowed");
    failures += check(!is_cjk_token_bytes("\xE2\x86\x92"), "U+2192 (arrow) is allowed");
    failures += check(!is_cjk_token_bytes("\xE2\x82\xAC"), "U+20AC (euro sign) is allowed");
    failures += check(!is_cjk_token_bytes("\xE2\x98\x80"), "U+2600 (sun symbol) is allowed");
    failures += check(!is_cjk_token_bytes("\xF0\x9F\x98\x80"), "U+1F600 (emoji) is allowed");
    failures += check(!is_cjk_token_bytes("\xEF\xB8\x8F"), "U+FE0F (variation selector) is allowed");
    failures += check(!is_cjk_token_bytes("\xEF\xBB\xBF"), "U+FEFF (byte order mark) is allowed");
    failures += check(!is_cjk_token_bytes("\xEF"), "a lone EF byte is allowed");
    failures += check(!is_cjk_token_bytes("\x80\xBC\xBF"), "continuation bytes alone are allowed");

    if (failures == 0) { std::cout << "script ban: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
