"""Hy4.1 Flash Engram: the exact n-gram row ids, and the table that write_ngram_volume (qwen4_exp) writes as a volume.

Four decoder layers add a hashed n-gram memory. The config names them by ONE-BASED layer id
(``engram_layer_ids`` 2/12/22/32) and draws each layer's hash multipliers from that one-based id;
the checkpoint's tensors sit at the zero-based layers 1/11/21/31. ``EngramLayer`` carries both.

For the token t[p] at position p of a sequence, with t[q < 0] = pad (there is no end-of-text reset):

    c[k]      = token_map[t[p - k]]          (a token id past the map reads token_map[pad])
    mixed_n   = XOR_{k < n} c[k] * multiplier[k]                 n = 2, 3; no 64-bit overflow
    row[h]    = mixed_n mod size[h] + offset[h]                  h = 0..7 for n = 2, 8..15 for n = 3
    multiplier = 2 * numpy.default_rng(seed + 10007 * layer_id).integers(0, bound, 3) + 1
    bound      = max(1, (2^63 - 1) // compressed_vocab // 2),    compressed_vocab = max(token_map) + 1

numpy's generator is not reproduced in the runtime: the multipliers are stored in the artifact.
A position whose own token is the pad (or a visual token) adds nothing.

The volume holds the checkpoint's BF16 words, as vLLM reads them. transformers rounds every looked-up row
to E4M3 with a scale of its own, which moves it by about 2.6% (relative RMS). A checkpoint whose
``engram_fp8_embedding`` asks for that rounding is refused: Tencent publishes ``false`` for
Hy4.1-flash and ``true`` for the base model, both with BF16 tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import torch

from .sources.safetensors import SafetensorsSource

LAYER_SEED_STRIDE = 10007


@dataclass(frozen=True)
class EngramLayer:
    layer_id: int                 # one-based, as in the config; seeds the multipliers
    layer: int                    # zero-based decoder layer and tensor index
    sizes: tuple[int, ...]        # per head, the prime modulus (order-major: 2-grams, then 3-grams)
    offsets: tuple[int, ...]      # per head, its first row inside this layer's table
    row_base: int                 # this layer's first row in the shared volume
    multipliers: tuple[int, ...]  # per token distance 0, 1, 2

    @property
    def rows(self) -> int:
        return sum(self.sizes)


@dataclass(frozen=True)
class EngramSpec:
    ngram_size: int
    heads_per_ngram: int
    head_width: int
    pad_token_id: int
    seed: int
    vocab_size: int
    compressed_vocab: int
    token_map: np.ndarray         # int32 [vocab_size]: ids past the checkpoint's map read as the pad
    layers: tuple[EngramLayer, ...]

    @property
    def heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def rows(self) -> int:
        return sum(layer.rows for layer in self.layers)



def is_prime(value: int) -> bool:
    if value < 4:
        return value > 1
    return value % 2 != 0 and all(value % d for d in range(3, int(value**0.5) + 2, 2))


def tensor_prefix(layer_id: int) -> str:
    """The checkpoint prefix of the Engram block the config calls ``layer_id`` (one-based)."""

    return f"model.layers.{layer_id - 1}.engram_layer."


def draw_multipliers(seed: int, layer_id: int, compressed_vocab: int, count: int) -> tuple[int, ...]:
    bound = max(1, (2**63 - 1) // compressed_vocab // 2)
    drawn = np.random.default_rng(seed + LAYER_SEED_STRIDE * layer_id).integers(0, bound, size=count, dtype=np.int64)
    return tuple(2 * int(value) + 1 for value in drawn)


def extend_token_map(table: np.ndarray, vocab_size: int, pad: int) -> np.ndarray:
    if table.ndim != 1 or table.dtype.kind != "i" or not pad < len(table) <= vocab_size or \
            not 0 <= int(table.min()) <= int(table.max()) < 2**31:
        raise ValueError("the Engram token map must hold nonnegative int32 ids and cover the pad id")
    return np.concatenate((table, np.full(vocab_size - len(table), table[pad], table.dtype))).astype(np.int32)


def engram_spec(config: Mapping, read_map: Callable[[int], np.ndarray]) -> EngramSpec:
    """The hash specification from the checkpoint's text config; ``read_map(layer_id)`` returns a
    layer's stored ``lookup_table``, which must be the same on every Engram layer."""

    if config.get("engram_fp8_embedding") is not False:
        raise ValueError("engram_fp8_embedding: the engine reads BF16 rows without rounding, so it must be false, "
                         f"got {config.get('engram_fp8_embedding')!r}")
    ids = config["engram_layer_ids"]
    layers, orders = config["num_hidden_layers"], config["engram_max_ngram_size"] - 1
    heads, pad = config["engram_n_head_per_ngram"], config["engram_pad_id"]
    if not ids or sorted(set(ids)) != list(ids) or not all(1 <= i <= layers for i in ids):
        raise ValueError(f"engram_layer_ids must be ascending one-based layers, got {ids}")
    if config["engram_n_embed_per_ngram"] % heads:
        raise ValueError("engram_n_embed_per_ngram must divide by the head count")
    tables = [read_map(i) for i in ids]
    if any(not np.array_equal(tables[0], other) for other in tables[1:]):
        raise ValueError("the Engram layers carry different token maps")
    token_map = extend_token_map(tables[0], config["vocab_size"], pad)
    compressed = int(token_map.max()) + 1
    records, base = [], 0
    for layer_id in ids:
        groups = config["engram_layer_head_vocab_sizes"][str(layer_id)]
        if len(groups) != orders or any(len(group) != heads for group in groups):
            raise ValueError(f"engram layer {layer_id}: expected {orders} groups of {heads} head sizes")
        sizes = tuple(int(size) for group in groups for size in group)
        if not all(is_prime(size) for size in sizes):
            raise ValueError(f"engram layer {layer_id}: a head size is not prime")
        offsets = tuple(int(x) for x in np.cumsum((0, *sizes[:-1])))
        records.append(EngramLayer(layer_id, layer_id - 1, sizes, offsets, base,
                                   draw_multipliers(config["engram_seed"], layer_id, compressed, orders + 1)))
        base += sum(sizes)
    if len({size for record in records for size in record.sizes}) != len(records) * orders * heads:
        raise ValueError("every Engram head needs its own prime")
    if base >= 2**32 - 1:
        raise ValueError("the volume's row ids must fit uint32")
    return EngramSpec(orders + 1, heads, config["engram_n_embed_per_ngram"] // heads, pad, config["engram_seed"],
                      config["vocab_size"], compressed, token_map, tuple(records))


def checkpoint_spec(store: SafetensorsSource) -> EngramSpec:
    return engram_spec(store.config["text_config"], lambda i: store.read_flat(tensor_prefix(i) + "lookup_table").numpy())


def row_ids(spec: EngramSpec, layer: EngramLayer, tokens, history=()) -> np.ndarray:
    """Volume rows ``int64 [len(tokens), heads]``. ``history`` holds the tokens before them (only the
    last ``ngram_size - 1`` matter); a missing one reads as the pad."""

    context = spec.ngram_size - 1
    ids = np.concatenate((np.full(context, spec.pad_token_id), np.asarray(history, np.int64)))[-context:]
    ids = np.concatenate((ids, np.asarray(tokens, np.int64))).astype(np.int64)
    compressed = spec.token_map[ids].astype(np.int64)
    count = len(ids) - context
    mixed = compressed[context:] * layer.multipliers[0]
    out = []
    for order in range(2, spec.ngram_size + 1):
        k = order - 1
        mixed = mixed ^ (compressed[context - k : context - k + count] * layer.multipliers[k])
        first = (order - 2) * spec.heads_per_ngram
        for head in range(first, first + spec.heads_per_ngram):
            out.append(mixed % layer.sizes[head] + layer.offsets[head] + layer.row_base)
    return np.stack(out, axis=1)


def engram_config(spec: EngramSpec) -> dict:
    """The ``engram`` member of the artifact's text config (without its volume)."""

    return {
        "ngram_size": spec.ngram_size,
        "heads_per_ngram": spec.heads_per_ngram,
        "head_width": spec.head_width,
        "pad_token_id": spec.pad_token_id,
        "seed": spec.seed,
        "compressed_vocab_size": spec.compressed_vocab,
        "layers": [
            {
                "layer": record.layer,
                "layer_id": record.layer_id,
                "row_base": record.row_base,
                "rows": record.rows,
                "head_sizes": list(record.sizes),
                "head_offsets": list(record.offsets),
                "multipliers": list(record.multipliers),
            }
            for record in spec.layers
        ],
    }


class EngramTable:
    """The Engram layers' BF16 tables as one row space, in ``row_base`` order: what the n-gram volume stores."""

    def __init__(self, store: SafetensorsSource, spec: EngramSpec):
        self.store, self.rows, self.width, self.row_bytes = store, spec.rows, spec.head_width, 2 * spec.head_width
        self.shards = [(tensor_prefix(layer.layer_id) + "multi_head_embedding.embedding.weight", layer.rows)
                       for layer in spec.layers]
        for name, rows in self.shards:
            info = store.describe(name)
            if info.dtype != "BF16" or tuple(info.shape) != (rows, self.width):
                raise ValueError(f"{name}: expected BF16 [{rows}, {self.width}], got {info.dtype} {info.shape}")

    def codes(self, name: str, begin: int, end: int) -> torch.Tensor:
        """The volume's bytes ``uint8 [end - begin, row_bytes]`` of rows [begin, end) of table ``name``."""

        values = self.store.read_flat(name, begin * self.width, end * self.width)
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"{name}: the Engram table holds a non-finite value")
        return values.contiguous().view(torch.uint8).reshape(end - begin, self.row_bytes)


def engram_table(base: SafetensorsSource) -> EngramTable:
    """The Engram table of a model built by :func:`hy4_flash.build_model`."""

    return EngramTable(base, checkpoint_spec(base))
