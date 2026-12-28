#!/usr/bin/env python3
"""Hy4.1 Flash Engram rows for test_engram_rows.cpp: one token history, hashed by the converter with the checkpoint's token map.

usage: generate_engram_rows.py --source CHECKPOINT_DIR --out tests/fixtures/hy4_flash/engram_rows.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.convert.hy4_flash_engram import checkpoint_spec, row_ids  # noqa: E402
from tools.convert.sources.safetensors import SafetensorsSource  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with SafetensorsSource(args.source) as store:
        spec = checkpoint_spec(store)
    rng = np.random.default_rng(41)
    tokens = [int(t) for t in rng.integers(0, spec.vocab_size, 96)]
    tokens[10:13] = [spec.pad_token_id] * 3                    # a pad inside the text is an ordinary token here
    tokens[20:24] = [120025, 120000, spec.vocab_size - 1, 120817]  # end-of-text does not reset; ids past the map
    lines = ["# Hy4.1 Flash Engram rows, by generate_engram_rows.py. T tokens; M mapped tokens;",
             "# L zero-based layer, one-based id, row base; X multipliers; R position then 16 volume rows.",
             "T " + " ".join(map(str, tokens)), "M " + " ".join(str(int(spec.token_map[t])) for t in tokens),
             f"P {spec.pad_token_id} {int(spec.token_map[spec.pad_token_id])}"]
    for layer in spec.layers:
        lines.append(f"L {layer.layer} {layer.layer_id} {layer.row_base}")
        lines.append("X " + " ".join(map(str, layer.multipliers)))
        lines += [f"R {p} " + " ".join(map(str, row)) for p, row in enumerate(row_ids(spec, layer, tokens).tolist())]
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
