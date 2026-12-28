"""Tokenizer resources of the Hy4.1 Flash artifact (tencent/Hy4.1-flash's ``tokenizer.json``).

The checkpoint already ships a Hugging Face byte-level BPE. The vocabulary, merges, added tokens and
pre-tokenizer are carried over as they are; this module checks what the runtime relies on and writes
the pieces it needs in ``tokenizer_config.json`` (``added_tokens_decoder``, which the checkpoint keeps
only in ``tokenizer.json``).

Control tokens carry a release suffix (``:opensource``; a GGUF conversion was seen with another one),
so their names are resolved from the vocabulary, never assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

# Must stay equal to kHyV4SplitPatterns in src/text/tokenizer.cpp, which the runtime compares exactly.
SPLIT_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"""
    "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)

# Every control token the frontend writes or reads; {s} is the release suffix.
CONTROL_TOKENS = (
    "<｜hy_start{s}｜>",
    "<｜hy_middle{s}｜>",
    "<｜hy_end{s}｜>",
    "<｜reasoning_mode{s}｜>",
    "<think{s}>",
    "</think{s}>",
    "<tool_calls{s}>",
    "</tool_calls{s}>",
    "<tool_call{s}>",
    "</tool_call{s}>",
    "<arg_key{s}>",
    "</arg_key{s}>",
    "<arg_value{s}>",
    "</arg_value{s}>",
    "<tool_response{s}>",
    "</tool_response{s}>",
)

# The end of text; the public checkpoint writes it without the suffix.
END_OF_TEXT = "<｜hy_EOT{s}｜>"


def control_suffix(contents: set[str]) -> str:
    """The release suffix shared by the control tokens (``:opensource`` in the public checkpoint)."""
    head, tail = "<think", ">"
    found = [c[len(head) : -len(tail)] for c in contents if c.startswith(head) and c.endswith(tail)]
    if len(found) != 1:
        raise ValueError(f"tokenizer.json names {len(found)} thinking markers, expected one")
    return found[0]


def tokenizer_resources(root: Path | str) -> dict[str, bytes]:
    """The artifact's tokenizer resources from an official-format checkpoint directory."""
    root = Path(root)
    path = root / "tokenizer.json"
    if not path.is_file():
        raise ValueError(f"{root}: a Hy4.1 Flash source needs its tokenizer.json")
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
    generation = json.loads((root / "generation_config.json").read_text(encoding="utf-8"))

    normalizer = tokenizer.get("normalizer")
    if normalizer not in (None, {"type": "Sequence", "normalizers": []}):
        raise ValueError(f"{path}: Hy4.1 has no normalizer, found {normalizer!r}")
    stages = (tokenizer.get("pre_tokenizer") or {}).get("pretokenizers") or []
    splits = [{"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": False} for p in SPLIT_PATTERNS]
    if stages[:-1] != splits:
        raise ValueError(f"{path}: the pre-tokenizer's splits are not Hy4.1's")
    last = stages[-1]
    if (last.get("type"), last.get("add_prefix_space"), last.get("use_regex")) != ("ByteLevel", False, False):
        raise ValueError(f"{path}: the pre-tokenizer must end in a ByteLevel stage without prefix space or regex, found {last}")
    if tokenizer["model"].get("type") != "BPE":
        raise ValueError(f"{path}: expected a BPE model, found {tokenizer['model'].get('type')!r}")

    vocab = tokenizer["model"]["vocab"]
    added = tokenizer["added_tokens"]
    ids = sorted({*vocab.values(), *(token["id"] for token in added)})
    if ids != list(range(len(ids))):
        raise ValueError(f"{path}: token ids are not contiguous from 0")
    contents = {token["content"]: token["id"] for token in added}
    if len(contents) != len(added):
        raise ValueError(f"{path}: duplicate added tokens")
    suffix = control_suffix(set(contents))
    missing = [name for name in (c.format(s=suffix) for c in CONTROL_TOKENS) if name not in contents]
    if not contents.keys() & {END_OF_TEXT.format(s=s) for s in ("", suffix)}:
        missing.append(END_OF_TEXT.format(s=""))
    if missing:
        raise ValueError(f"{path}: missing control tokens {missing}")
    end = contents[f"<｜hy_end{suffix}｜>"]
    stops = generation.get("eos_token_id")
    if end not in (stops if isinstance(stops, list) else [stops]):
        raise ValueError(f"{root}: generation_config.json does not stop on hy_end ({end})")

    config["added_tokens_decoder"] = {
        str(token["id"]): {key: value for key, value in token.items() if key != "id"} for token in added
    }

    def dump(value: object) -> bytes:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return {
        "tokenizer.json": dump(tokenizer),
        "tokenizer_config.json": dump(config),
        "generation_config.json": dump(generation),
    }
