from __future__ import annotations

import copy
import json

import pytest

from tools.convert.hy4_flash_tokenizer import CONTROL_TOKENS, END_OF_TEXT, SPLIT_PATTERNS, tokenizer_resources


def _source(suffix: str = ":opensource") -> tuple[dict, dict, dict]:
    contents = [*(c.format(s=suffix) for c in CONTROL_TOKENS), END_OF_TEXT.format(s="")]
    added = [{"id": 2 + i, "content": c, "special": "hy_" in c, "single_word": False, "lstrip": False,
              "rstrip": False, "normalized": False} for i, c in enumerate(contents)]
    stages = [{"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": False} for p in SPLIT_PATTERNS]
    tokenizer = {
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [*stages, {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
    }
    end = contents.index(f"<｜hy_end{suffix}｜>") + 2
    return tokenizer, {"eos_token": f"<｜hy_end{suffix}｜>"}, {"eos_token_id": end}


def _write(root, tokenizer: dict, config: dict, generation: dict):
    for name, value in (("tokenizer", tokenizer), ("tokenizer_config", config), ("generation_config", generation)):
        (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    return root


@pytest.mark.parametrize("suffix", [":opensource", ":6124c78e"])
def test_resources_keep_the_tokenizer_and_add_the_decoder(tmp_path, suffix) -> None:
    source = _source(suffix)
    resources = tokenizer_resources(_write(tmp_path, *source))
    assert json.loads(resources["tokenizer.json"]) == source[0]
    decoder = json.loads(resources["tokenizer_config.json"])["added_tokens_decoder"]
    assert {int(i): t["content"] for i, t in decoder.items()} == {t["id"]: t["content"] for t in source[0]["added_tokens"]}
    assert json.loads(resources["generation_config.json"]) == source[2]


def test_foreign_tokenizers_are_refused(tmp_path) -> None:
    good = _source()

    def refused(match: str, change) -> None:
        parts = copy.deepcopy(good)
        change(*parts)
        with pytest.raises(ValueError, match=match):
            tokenizer_resources(_write(tmp_path, *parts))

    refused("normalizer", lambda t, c, g: t.update(normalizer={"type": "NFC"}))
    refused("pre-tokenizer", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"].pop(0))
    refused("splits", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"][1].update(behavior="Removed"))
    refused("splits", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"][0].update(invert=True))
    refused("ByteLevel", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"][-1].update(use_regex=True))
    refused("ByteLevel", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"][-1].update(add_prefix_space=True))
    refused("ByteLevel", lambda t, c, g: t["pre_tokenizer"]["pretokenizers"][-1].update(type="Whitespace"))
    refused("BPE", lambda t, c, g: t["model"].update(type="WordPiece"))
    refused("contiguous", lambda t, c, g: t["model"]["vocab"].update(c=99))
    refused("missing control tokens", lambda t, c, g: t["added_tokens"][0].update(content="x"))
    refused("missing control tokens.*hy_EOT", lambda t, c, g: t["added_tokens"][-1].update(content="x"))
    refused("hy_end", lambda t, c, g: g.update(eos_token_id=0))
