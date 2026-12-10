from __future__ import annotations

import pytest
import torch

from tools.artifact.codecs.mxfp6_g32 import (
    MAX_SCALE_WORD,
    MIN_SCALE_WORD,
    dequantize_mxfp6_group_scaled,
    encode_mxfp6_group_scaled,
    fp6_lut,
    unpack_mxfp6_codes,
)
from tools.artifact.schema import TensorObject
from tools.artifact.tensor_output import TensorOutput
from tools.convert.methods import MethodInput, PrepareRequest, TensorSpec, import_encoded, mxfp6_absmax, mxfp6_mse
from tools.convert.quantization.mxfp6 import quantize_mxfp6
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


@pytest.mark.parametrize("format_name", ["mxfp6_e3m2_g32_e8m0", "mxfp6_e2m3_g32_e8m0"])
def test_quantize_mxfp6_exact_codes_ties_to_even_zeros_and_mse(format_name: str) -> None:
    lut = fp6_lut(format_name, dtype=torch.float32)
    pos_row = lut[:32].clone()
    neg_row = -lut[:32].clone()
    neg_row[0] = -0.0
    zero_row = torch.zeros(32, dtype=torch.float32)
    mids = 0.5 * (lut[:31] + lut[1:32])
    mid_row = torch.cat([mids, lut[31:32]])

    x = torch.stack([pos_row, neg_row, zero_row, mid_row] * 4, dim=0)  # [16, 32]
    words = quantize_mxfp6(x, format_name, mse=False)
    unpacked = unpack_mxfp6_codes(words.codes)

    assert int(words.scales[0, 0]) == 127
    assert torch.equal(unpacked[0], torch.arange(32, dtype=torch.uint8))
    # Negative zero must emit +0 (code 0x00), not -0 (0x20).
    expected_neg = torch.tensor([0] + [32 + i for i in range(1, 32)], dtype=torch.uint8)
    assert torch.equal(unpacked[1], expected_neg)
    assert int(words.scales[2, 0]) == 127
    assert torch.equal(unpacked[2], torch.zeros(32, dtype=torch.uint8))
    # Ties-to-even on midpoints: midpoint k lies halfway between k and k+1 -> rounds to even index!
    for k in range(31):
        want = k if (k % 2 == 0) else (k + 1)
        assert int(unpacked[3, k]) == want

    # Random Gaussian matrix: MSE error must be <= absmax error, and scales within [MIN_SCALE_WORD, MAX_SCALE_WORD].
    gen = torch.Generator().manual_seed(20261210)
    rand_x = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    rand_x[0, :32] *= 2.0**-125
    rand_x[1, :32] *= 2.0**120
    w_abs = quantize_mxfp6(rand_x, format_name, mse=False)
    w_mse = quantize_mxfp6(rand_x, format_name, mse=True)
    for w in (w_abs, w_mse):
        assert int(w.scales.min()) >= MIN_SCALE_WORD
        assert int(w.scales.max()) <= MAX_SCALE_WORD

    deq_abs = dequantize_mxfp6_group_scaled(
        encode_mxfp6_group_scaled(w_abs.codes, w_abs.scales, rand_x.shape, format_name),
        rand_x.shape,
        format_name,
    )
    deq_mse = dequantize_mxfp6_group_scaled(
        encode_mxfp6_group_scaled(w_mse.codes, w_mse.scales, rand_x.shape, format_name),
        rand_x.shape,
        format_name,
    )
    err_abs = (deq_abs[2:] - rand_x[2:].double()).square().sum()
    err_mse = (deq_mse[2:] - rand_x[2:].double()).square().sum()
    assert float(err_mse) <= float(err_abs) + 1e-12

    with pytest.raises(ValueError, match="NaN or infinity"):
        bad = torch.zeros((16, 32), dtype=torch.float32)
        bad[0, 0] = float("nan")
        quantize_mxfp6(bad, format_name)


@pytest.mark.parametrize("format_name", ["mxfp6_e3m2_g32_e8m0", "mxfp6_e2m3_g32_e8m0"])
def test_mxfp6_methods_and_import_encoded_round_trip(format_name: str) -> None:
    shape = (32, 64)
    gen = torch.Generator().manual_seed(42)
    src_tensor = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
    words_mse = quantize_mxfp6(src_tensor, format_name, mse=True)
    words_abs = quantize_mxfp6(src_tensor, format_name, mse=False)

    for label, method, expected_words, is_encoded in (
        ("mse", mxfp6_mse, words_mse, False),
        ("absmax", mxfp6_absmax, words_abs, False),
        ("import", import_encoded, words_mse, True),
    ):
        obj = TensorObject("weight/0", shape, format_name, "g32_scale_rows16_v1", 0, 1600)
        writer = _MemoryWriter(obj, 1600)
        tensor_out = TensorOutput(writer, "weight/0")
        if is_encoded:
            source = LogicalSource(
                shape=shape,
                label="encoded mxfp6",
                read_values=lambda b, e: src_tensor.reshape(-1)[b:e],
                read_encoded=lambda b, e, _w=expected_words: EncodedRows(format_name, _w.codes[b:e], _w.scales[b:e]),
            )
        else:
            source = array_source(src_tensor, "bf16 source")
        spec = TensorSpec("weight/0", shape, format_name, "g32_scale_rows16_v1")
        req = PrepareRequest(spec, (MethodInput("p", source, (("p", "x"),)),), {("p", "x"): "A16Only"}, {}, rows_per_chunk=16)
        method(req).produce(tensor_out)
        expected = encode_mxfp6_group_scaled(expected_words.codes, expected_words.scales, shape, format_name)
        assert bytes(writer.data) == expected, label
