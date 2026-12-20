from __future__ import annotations

import base64
import json

import pytest

from tools.convert.nemochonk_tokenizer import TEKKEN_SPLIT_PATTERN, tokenizer_resources


def _tekken(tmp_path):
    special = [{"rank": 0, "token_str": "<unk>", "is_control": True},
               {"rank": 1, "token_str": "<s>", "is_control": True},
               {"rank": 2, "token_str": "</s>", "is_control": True}]
    # regular tokens: a, ab, abc built from their bytes (byte-level unicode alphabet is identity
    # for these ASCII bytes)
    vocab = [{"rank": 0, "token_bytes": base64.b64encode(b"a").decode()},
             {"rank": 1, "token_bytes": base64.b64encode(b"b").decode()},
             {"rank": 2, "token_bytes": base64.b64encode(b"ab").decode()}]
    (tmp_path / "tekken.json").write_text(json.dumps({
        "config": {"pattern": TEKKEN_SPLIT_PATTERN, "num_vocab_tokens": 3,
                   "default_num_special_tokens": 3},
        "vocab": vocab, "special_tokens": special,
    }))
    return tmp_path


def test_tokenizer_resources_ids_merges_and_pattern(tmp_path) -> None:
    resources = tokenizer_resources(_tekken(tmp_path))
    tokenizer = json.loads(resources["tokenizer.json"])
    config = json.loads(resources["tokenizer_config.json"])
    generation = json.loads(resources["generation_config.json"])
    model = tokenizer["model"]
    assert model["vocab"] == {"a": 3, "b": 4, "ab": 5}
    assert model["merges"] == ["a b"]
    assert model["ignore_merges"] is False
    assert [t["id"] for t in tokenizer["added_tokens"]] == [0, 1, 2]
    # The generic runtime tokenizer validates the Sequence (Split + ByteLevel) pre-tokenizer and
    # the ByteLevel decoder; the Mistral pattern is kept verbatim in the Split entry.
    assert tokenizer["normalizer"] is None
    assert tokenizer["pre_tokenizer"]["type"] == "Sequence"
    split, bytes_level = tokenizer["pre_tokenizer"]["pretokenizers"]
    assert split["type"] == "Split" and split["pattern"]["Regex"] == TEKKEN_SPLIT_PATTERN
    assert split["behavior"] == "Isolated" and split["invert"] is False
    assert bytes_level["type"] == "ByteLevel"
    assert bytes_level["add_prefix_space"] is False and bytes_level["use_regex"] is False
    assert tokenizer["decoder"]["type"] == "ByteLevel"
    assert tokenizer["post_processor"]["type"] == "ByteLevel"
    assert config["bos_token_id"] == 1 and config["eos_token_id"] == 2
    assert generation["eos_token_id"] == [2]
    with pytest.raises(ValueError):
        tokenizer_resources(tmp_path / "missing")
