#!/usr/bin/env python3
"""NemoChonk Tekken byte-level BPE golden (tests/fixtures/nemochonk/tokenizer_golden.json).

The reference ids come from `mistral_common.tokens.tokenizers.tekken.Tekkenizer.encode` (the
Mistral n4-v6 Tekkenizer the checkpoint ships) over the shared adversarial corpus. The converter's
tokenizer resources (tools/convert/nemochonk_tokenizer.py) must reproduce it: the generic runtime
tokenizer (src/text/tokenizer.cpp, the Tekken pipeline) validates the tokenizer.json the converter
writes against these ids.

usage: generate_tokenizer_golden.py --tekken PATH_TO_tekken.json --out GOLDEN.json [--resources DIR]
  --resources writes tokenizer.json, tokenizer_config.json and generation_config.json (the
              checkpoint's converter output) into DIR for the C++ test, which reads that directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.convert.nemochonk_tokenizer import tokenizer_resources  # noqa: E402

CASES = [
    "hello world",
    "Hello, World!",
    "The quick brown fox jumps over the lazy dog.",
    "don't can't it's we're I'll I'd he've",
    "DON'T",
    "a",
    " ",
    "  ",
    "   ",
    " a",
    "  a",
    " .",
    "  .",
    " .a",
    "..",
    "...",
    "a.b",
    "a . b",
    "a  .  b",
    "a\nb",
    "a\r\nb",
    "a\n\nb",
    "a\n b",
    "a \nb",
    "a\t b",
    "\t\t",
    "1 12 123 1234 12345 123456 1234567 12345678",
    "3.14159",
    "1,000,000",
    "0x1F",
    "a1b2c3",
    "-1 +2 = 1",
    "1+2=3",
    "foo/bar/baz",
    "a_b_c",
    "camelCaseWord snake_case ident123",
    "def f(x):\n    return x * 2\n",
    "if (a && b) { c = -d; }",
    "path\\to\\file.txt",
    "http://example.com/a?b=c&d=e",
    "user@example.net",
    "日本語のテキストです。",
    "中文测试，标点符号。",
    "한국어 텍스트",
    "Привет, мир!",
    "Γειά σου Κόσμε",
    "café naïve résumé",
    "ÅÄÖ åäö",
    "ñ ç ü",
    "e\u0301 combining acute",
    "a\u200bb zero width",
    "a\u00a0b nbsp",
    "🙂🙃🚀 emoji ﷽",
    "👨‍👩‍👧‍👦 family",
    "ｆｕｌｌｗｉｄｔｈ ３４５",
    "١٢٣ ٤٥٦",
    "½ ¾ × ÷ ±",
    "€ £ ¥ ₹ ₽",
    "© ® ™ § ¶ †",
    "a\u00adb soft hyphen",
    "\"\'\'\'quotes\"",
    "-_=+[]{}|;:,.<>/?~`!@#$%^&*()",
    "[INST] hello [/INST]",
    "[THINK]reasoning[/THINK]",
    "Hello\n\n\nworld\n",
    "  leading and trailing  ",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "Mistral5-NemoChonk-Preview",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tekken", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resources", default="")
    args = parser.parse_args()
    tekken = Path(args.tekken)
    resources = tokenizer_resources(tekken.parent)
    if args.resources:
        target = Path(args.resources)
        target.mkdir(parents=True, exist_ok=True)
        for name, contents in resources.items():
            (target / name).write_bytes(contents)

    # Import after writing the resources: mistral-common is only a generation-time dependency.
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tokenizer = Tekkenizer.from_file(str(tekken))
    golden = {
        "source": "mistral-common Tekkenizer.encode (bos=False, eos=False)",
        "tekken_sha256": hashlib.sha256(tekken.read_bytes()).hexdigest(),
        "tokenizer_json_bytes": len(resources["tokenizer.json"]),
        "tokenizer_json_sha256": hashlib.sha256(resources["tokenizer.json"]).hexdigest(),
        "cases": [],
    }
    for text in CASES:
        golden["cases"].append({"text": text, "ids": tokenizer.encode(text, bos=False, eos=False)})
    Path(args.out).write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {args.out}: {len(golden['cases'])} cases")


if __name__ == "__main__":
    main()
