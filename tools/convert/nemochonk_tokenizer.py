"""Tekken v15 tokenizer resources for the NemoChonk artifact (mistralai's n4-v6 vocabulary).

The checkpoint ships ``tekken.json``: a tiktoken BPE — ``config.pattern`` is the pretokenizer
regex and ``vocab`` lists ``{rank, token_bytes}`` (base64 raw bytes) in merge-rank order; the
1000 ``special_tokens`` carry their own rank. Mistral's reference assigns the special tokens ids
0..num_special-1 (their rank) and the regular tokens id = rank + num_special (mistral-common
``Tekkenizer.encode``).

This module renders the artifact's frontend resources in the Hugging Face byte-level BPE form
``tokenizer.json`` (+ ``tokenizer_config.json``): the vocabulary is the GPT-2 byte-to-unicode
encoding of each token's bytes, the merges are the tiktoken rank order recovered by splitting
each token into two earlier-ranked vocabulary pieces, and the pretokenizer carries the Tekken
regex as a ``Regex`` pattern.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

_NUM_SPECIAL = 1000

# The Mistral n4-v6 Tekken pretokenizer pattern (the checkpoint's tekken.json config.pattern).
# Must stay byte-identical to kTekkenSplitPattern in src/text/tokenizer.cpp: the runtime tokenizer
# validates tokenizer.json's Split pattern for exact equality.
TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _byte_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-level BPE alphabet (the inverse of HF's byte decoder)."""

    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_resources(root: Path | str) -> dict[str, bytes]:
    """The artifact's tokenizer resources from the checkpoint's ``tekken.json``."""
    path = Path(root) / "tekken.json"
    if not path.is_file():
        raise ValueError(f"{root}: a NemoChonk source needs its tekken.json")
    tekken = json.loads(path.read_text())
    vocab_list = tekken.get("vocab")
    special = tekken.get("special_tokens")
    pattern = tekken.get("config", {}).get("pattern")
    if not isinstance(vocab_list, list) or not isinstance(special, list) or not isinstance(pattern, str):
        raise ValueError(f"{path}: tekken.json lacks the vocab/special_tokens/config.pattern")
    if pattern != TEKKEN_SPLIT_PATTERN:
        raise ValueError(f"{path}: the tekken.json pretokenizer pattern is not the n4-v6 pattern")
    num_special = tekken["config"].get("default_num_special_tokens", len(special))
    if num_special != len(special):
        raise ValueError(f"{path}: special token count differs from default_num_special_tokens")
    byte_to_unicode = _byte_to_unicode()

    def piece(raw: bytes) -> str:
        return "".join(byte_to_unicode[b] for b in raw)

    vocab: dict[str, int] = {}
    ranks_by_raw: dict[bytes, int] = {}
    regular: list[tuple[int, bytes]] = []
    for item in vocab_list:
        raw = base64.b64decode(item["token_bytes"])
        text = piece(raw)
        token_id = int(item["rank"]) + num_special
        if text in vocab:
            raise ValueError(f"{path}: duplicate regular token {text!r}")
        vocab[text] = token_id
        ranks_by_raw[raw] = int(item["rank"])
        regular.append((int(item["rank"]), raw))
    regular.sort()

    # tiktoken's byte_pair_encode merges the lowest-ranked adjacent pair repeatedly. The merge that
    # produces a token is therefore the last step of that greedy sequence over the token's bytes,
    # not an arbitrary split into two lower-ranked tokens: "hel" becomes he + l, while h + el (also
    # a lower-ranked split) never becomes adjacent because h + e merged first. Recovering the greedy
    # path reproduces the exact merge set the reference BPE uses; a per-token split search does not.
    def greedy_merge(raw: bytes) -> tuple[bytes, bytes] | None:
        parts = [raw[i:i + 1] for i in range(len(raw))]
        last = None
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                rank = ranks_by_raw.get(parts[i] + parts[i + 1])
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                raise ValueError(f"{path}: token {piece(raw)!r} is not reachable by its own merges")
            _, i = best
            last = (parts[i], parts[i + 1])
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return last

    merges: list[str] = []
    for rank, raw in regular:
        if len(raw) < 2:
            continue
        pair = greedy_merge(raw)
        if pair is None:
            continue
        a, b = pair
        merges.append(f"{piece(a)} {piece(b)}")
    added = [
        {
            "id": int(item["rank"]),
            "content": item["token_str"],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for item in special
    ]
    special_by_id = {int(item["rank"]): item["token_str"] for item in special}
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    # The runtime's generic tokenizer (src/text/tokenizer.cpp, the Tekken pipeline) validates this
    # shape: no normalizer, the Mistral Split regex with the byte-level wrapper, a byte-level
    # decoder, and a BPE that merges every word (ignore_merges false).
    tokenizer = {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
                byte_level,
            ],
        },
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": special_by_id.get(0),
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    bos = int(next(item["rank"] for item in special if item["token_str"] == "<s>"))
    eos = int(next(item["rank"] for item in special if item["token_str"] == "</s>"))
    config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": special_by_id.get(0),
        "bos_token_id": bos,
        "eos_token_id": eos,
        "tokenizer_class": "Tekkenizer",
        "add_bos_token": True,
        "add_eos_token": False,
        "chat_template": "",
        # The runtime tokenizer requires the object and cross-checks it against
        # tokenizer.json's added_tokens.
        "added_tokens_decoder": {
            str(token["id"]): {
                "content": token["content"],
                "single_word": token["single_word"],
                "lstrip": token["lstrip"],
                "rstrip": token["rstrip"],
                "normalized": token["normalized"],
                "special": token["special"],
            }
            for token in added
        },
    }
    # The runtime tokenizer takes its stop set from generation_config.json's eos_token_id.
    generation = {"bos_token_id": bos, "eos_token_id": [eos]}
    return {
        "tokenizer.json": json.dumps(tokenizer, ensure_ascii=False).encode(),
        "tokenizer_config.json": json.dumps(config).encode(),
        "generation_config.json": json.dumps(generation).encode(),
    }
