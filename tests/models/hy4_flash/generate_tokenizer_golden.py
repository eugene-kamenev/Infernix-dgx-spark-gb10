#!/usr/bin/env python3
"""Hy4.1 Flash tokenizer reference ids, from Hugging Face `tokenizers` on the official tokenizer.json.

usage: generate_tokenizer_golden.py --source CHECKPOINT_DIR --out DIR [--corpus FILE ...]

Writes DIR/{tokenizer,tokenizer_config,generation_config}.json (the converter's resources),
DIR/cases.jsonl ({"text", "literal", "parsed"}: ids with added tokens as text / recognised) and
DIR/codepoints.bin (for every scalar value, in 6 contexts, a u32 count and u32 ids).
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.convert.hy4_flash_tokenizer import tokenizer_resources  # noqa: E402

TEXTS = [
    "", "a", " ", "  ", "   ", "\n", "\n\n", " \n", "\n ", "\r\n\r\n", "\t\t", " a", "  a", "a  ", "a \n b",
    "Hello, World!", "don't can't it's we're I'll I'd he've DON'T", "The quick brown fox jumps over the lazy dog.",
    "1 12 123 1234 12345 1234567", "3.14159 1,000,000 0x1F a1b2c3", "x  1", "x \n 1", "x  中", "  中文", "   123",
    " \n中", "\t中\t1\t", "...\n\n\nfoo", " ...\r\n", ".a .A ._a _abc __init__", "foo_bar.baz(qux)->x::y",
    "def f(x: int) -> str:\n    return f\"{x!r}\"\n\n\nclass A:\n\tpass\n",
    "#include <vector>\nint main() { return a[0]<<2 && !b; } // done\n",
    "<div class=\"x\">&amp;</div>", "SELECT * FROM t WHERE a='b' AND c>=1.5;", "{\"a\": [1, 2.50, null, \"\\n\"]}",
    "https://example.com/a-b_c?d=e&f=%20#g", "你好，世界！今天是2024年12月31日。", "我有1234个苹果和56.78元", "漢字かなカナ混じり文ー々〆",
    "龦龧鿿㐀𠀀豈", "안녕하세요 세계! 한국어 토큰화 테스트 123", "ㄱㄴㄷ ᄀᄁ", "😀😃 👨‍👩‍👧‍👦 🇰🇷 ❤️ 👍🏽 1️⃣", "e\u0301 é ñ n\u0303 Å",
    "नमस्ते दुनिया", "สวัสดีชาวโลก", "مرحبا بالعالم ١٢٣٤", "שלום עולם", "Привет, мир!", "Ⅷ ½ ² ① ௧", "\u200b\u200d\ufeff", "a\u200bb \u200b1",
    "\u00a0\u00a0a\u3000\u3000b", "\u2028x\u2029y\u0085z", "\x00\x01\x02", "a\x00b\x7f \x1b[31mred\x1b[0m", "\u00ad\u202e\u2066",
    "\ufffd", "abc\ufffd\ufffddef", "\ufffd 1 \ufffd中", "\ue000\uf8ff", "€100 £20 ¥3 ₿4", "∑∫√∞≠≤ ← →", "`~!@#$%^&*()_+-=[]\\{}|;':\",./<>?",
    "“quotes” ‘single’ — dash… «g»", "\r", "a\rb\r\nc", "a" * 300, " " * 100 + "x", "\n" * 50, "1" * 100, "中" * 200, "=" * 120, "ab" * 100,
    "<think>", "<think:opensource", "< think:opensource>", "<|im_start|>user", "<｜hy_start｜>",
]


def marker_cases(contents: list[str]) -> list[str]:
    out = []
    for c in contents:
        out += [c, f"a{c}b", f" {c} ", f"中{c}1"]
    for c in contents[:60]:
        out += [c[:-1], c[1:], c[: len(c) // 2], c.replace("｜", "|"), c + c, c.replace("<", "＜")]
    return out


def random_cases(rng: random.Random, count: int, markers: list[str]) -> list[str]:
    pools = [
        list("abcXYZ"), list("0123456789"), list(" \t\n\r"), list(".,;:!?'\"()[]{}<>/\\|_-+=*&^%$#@~`"),
        list("中文字龥龦々"), list("ひらカナー"), list("한국어"), list("éñü\u0301\u0308"), list("٣½²Ⅷ"),
        ["😀", "👍🏽", "\u200d", "\ufe0f", "\u200b", "\x00", "\x1b", "\ufffd", "\u00a0", "\u3000", "\u2028", "\u0085", "𠀀", "ª", "˜", "€"],
    ]
    out = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 24)):
            if rng.random() < 0.03:
                parts.append(rng.choice(markers))
            else:
                parts.append(rng.choice(rng.choice(pools)) * (rng.randint(1, 5) if rng.random() < 0.2 else 1))
        out.append("".join(parts))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in tokenizer_resources(args.source).items():
        (args.out / name).write_bytes(data)

    source = json.loads((args.source / "tokenizer.json").read_text(encoding="utf-8"))
    markers = [token["content"] for token in source["added_tokens"]]
    parsed = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    # The same model without added tokens: what the reference makes of a marker written as plain text.
    source["added_tokens"] = []
    literal = Tokenizer.from_str(json.dumps(source))

    rng = random.Random(41)
    texts = TEXTS + marker_cases(markers) + random_cases(rng, 60000, markers)
    for path in args.corpus:
        body = path.read_bytes().decode("utf-8", errors="replace")
        texts += [body[i : i + 20000] for i in range(0, min(len(body), 200000), 20000)]
    # Malformed UTF-8 reaches the tokenizer as its U+FFFD replacement.
    for _ in range(2000):
        texts.append(rng.randbytes(rng.randint(1, 40)).decode("utf-8", errors="replace"))
    with (args.out / "cases.jsonl").open("w", encoding="utf-8") as out:
        for text in texts:
            row = {"text": text, "literal": literal.encode(text, add_special_tokens=False).ids,
                   "parsed": parsed.encode(text, add_special_tokens=False).ids}
            out.write(json.dumps(row) + "\n")

    with (args.out / "codepoints.bin").open("wb") as out:
        for start in range(0, 0x110000, 4096):
            batch = []
            for cp in range(start, start + 4096):
                if 0xD800 <= cp < 0xE000:
                    continue
                c = chr(cp)
                batch += [c, f"a{c}b", f" {c}{c} ", f".{c}.", f"  {c}1", f"\n{c}\n中"]
            for encoding in literal.encode_batch(batch, add_special_tokens=False):
                out.write(struct.pack(f"<{len(encoding.ids) + 1}I", len(encoding.ids), *encoding.ids))
    print(f"{len(texts)} texts, {(0x110000 - 0x800) * 6} code point cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
