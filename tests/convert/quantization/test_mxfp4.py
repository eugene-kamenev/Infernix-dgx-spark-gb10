from __future__ import annotations

import pytest
import torch

from tools.artifact.codecs.mxfp4_g32 import (
    FORMAT,
    MAX_SCALE_WORD,
    MIN_SCALE_WORD,
    dequantize_mxfp4_group_scaled,
    e2m1_lut,
    encode_mxfp4_group_scaled,
    unpack_mxfp4_codes,
)
from tools.artifact.layouts import group_scale_geometry
from tools.artifact.schema import TensorObject
from tools.artifact.tensor_output import TensorOutput
from tools.convert.methods import MethodInput, PrepareRequest, TensorSpec, import_encoded, mxfp4_absmax, mxfp4_mse
from tools.convert.quantization.mxfp4 import quantize_mxfp4
from tools.convert.sources.logical import EncodedRows, LogicalSource, array_source


class _MemoryWriter:
    def __init__(self, obj: TensorObject, total_bytes: int):
        self.by_id = {obj.id: obj}
        self.data = bytearray(total_bytes)

    def write_region(self, object_id: str, offset: int, data: bytes | memoryview) -> None:
        assert object_id in self.by_id
        self.data[offset : offset + len(data)] = data

    def write_zeros(self, object_id: str, offset: int, length: int) -> None:
        assert object_id in self.by_id
        self.data[offset : offset + length] = bytes(length)


def test_quantize_mxfp4_exact_codes_ties_to_even_zeros_and_mse() -> None:
    lut = e2m1_lut(dtype=torch.float32)
    pos_row = lut[:8].clone()
    neg_row = -lut[:8].clone()
    neg_row[0] = -0.0
    zero_row = torch.zeros(32, dtype=torch.float32)
    mids = 0.5 * (lut[:7] + lut[1:8])
    mid_row = torch.cat([mids, lut[7:8]]).repeat(4)

    x = torch.stack([pos_row.repeat(4), neg_row.repeat(4), zero_row, mid_row], dim=0)  # [4, 32]
    words = quantize_mxfp4(x, mse=False)
    unpacked = unpack_mxfp4_codes(words.codes)

    # Every 32-value row has four identical groups, each hitting all eight positive magnitudes.
    assert bool((words.scales[0] == 127).all())
    assert torch.equal(unpacked[0, :8], torch.arange(8, dtype=torch.uint8))
    # Negative zero must emit +0 (code 0x00), not -0 (code 0x8).
    expected_neg = torch.tensor([0] + [8 + i for i in range(1, 8)], dtype=torch.uint8)
    assert torch.equal(unpacked[1, :8], expected_neg)
    assert bool((words.scales[2] == 127).all())
    assert torch.equal(unpacked[2], torch.zeros(32, dtype=torch.uint8))
    # Ties-to-even on midpoints: midpoint k lies halfway between k and k+1 -> rounds to even index.
    for k in range(7):
        assert int(unpacked[3, k]) == (k if (k % 2 == 0) else (k + 1))

    # Random Gaussian matrix: MSE error must be <= absmax error, and scales within bounds.
    gen = torch.Generator().manual_seed(20261219)
    rand_x = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    rand_x[0, :32] *= 2.0**-125
    rand_x[1, :32] *= 2.0**120
    w_abs = quantize_mxfp4(rand_x, mse=False)
    w_mse = quantize_mxfp4(rand_x, mse=True)
    for w in (w_abs, w_mse):
        assert int(w.scales.min()) >= MIN_SCALE_WORD
        assert int(w.scales.max()) <= MAX_SCALE_WORD

    deq_abs = dequantize_mxfp4_group_scaled(
        encode_mxfp4_group_scaled(w_abs.codes, w_abs.scales, rand_x.shape),
        rand_x.shape,
    )
    deq_mse = dequantize_mxfp4_group_scaled(
        encode_mxfp4_group_scaled(w_mse.codes, w_mse.scales, rand_x.shape),
        rand_x.shape,
    )
    err_abs = (deq_abs[2:].double() - rand_x[2:].double()).square().sum()
    err_mse = (deq_mse[2:].double() - rand_x[2:].double()).square().sum()
    assert float(err_mse) <= float(err_abs) + 1e-12

    with pytest.raises(ValueError, match="NaN or infinity"):
        bad = torch.zeros((16, 32), dtype=torch.float32)
        bad[0, 0] = float("nan")
        quantize_mxfp4(bad)


def test_mxfp4_methods_and_import_encoded_round_trip() -> None:
    shape = (32, 64)
    gen = torch.Generator().manual_seed(42)
    src_tensor = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
    words_mse = quantize_mxfp4(src_tensor, mse=True)
    words_abs = quantize_mxfp4(src_tensor, mse=False)
    total_bytes = group_scale_geometry(FORMAT, shape).payload_bytes

    for label, method, expected_words, is_encoded in (
        ("mse", mxfp4_mse, words_mse, False),
        ("absmax", mxfp4_absmax, words_abs, False),
        ("import", import_encoded, words_mse, True),
    ):
        obj = TensorObject("weight/0", shape, FORMAT, "g32_scale_rows16_v1", 0, total_bytes)
        writer = _MemoryWriter(obj, total_bytes)
        tensor_out = TensorOutput(writer, "weight/0")
        if is_encoded:
            source = LogicalSource(
                shape=shape,
                label="encoded mxfp4",
                read_values=lambda b, e: src_tensor.reshape(-1)[b:e],
                read_encoded=lambda b, e, _w=expected_words: EncodedRows(FORMAT, _w.codes[b:e], _w.scales[b:e]),
            )
        else:
            source = array_source(src_tensor, "bf16 source")
        spec = TensorSpec("weight/0", shape, FORMAT, "g32_scale_rows16_v1")
        req = PrepareRequest(spec, (MethodInput("p", source, (("p", "x"),)),), {("p", "x"): "A16Only"}, {}, rows_per_chunk=16)
        method(req).produce(tensor_out)
        expected = encode_mxfp4_group_scaled(expected_words.codes, expected_words.scales, shape)
        assert bytes(writer.data) == expected, label
