from __future__ import annotations

import struct

import pytest
import torch

from tools.artifact.codecs.direct import decode_direct, encode_direct
from tools.artifact.codecs import mxfp4_g32 as mxfp4
from tools.artifact.codecs.mxfp6_g32 import (
    MAX_SCALE_WORD,
    MIN_SCALE_WORD,
    decode_mxfp6_group_scaled_words,
    dequantize_mxfp6_group_scaled,
    encode_mxfp6_group_scaled,
    fp6_lut,
    pack_mxfp6_codes,
    unpack_mxfp6_codes,
)
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words, encode_nvfp4
from tools.artifact.codecs.row_split import decode_row_split_codes, encode_row_split
from tools.artifact.layouts import (
    block_scale_geometry,
    group_scale_geometry,
)


def _signed_word(word: int, bits: int) -> int:
    return word if word < 1 << (bits - 1) else word - (1 << bits)


@pytest.mark.parametrize(
    ("format_name", "tensor", "words", "word_format", "word_view"),
    [
        (
            "bf16",
            torch.tensor(
                [_signed_word(word, 16) for word in (0x0000, 0x8000, 0x0001, 0x7FC1)],
                dtype=torch.int16,
            ).view(torch.bfloat16),
            (0x0000, 0x8000, 0x0001, 0x7FC1),
            "H",
            torch.int16,
        ),
        (
            "fp32",
            torch.tensor(
                [
                    _signed_word(word, 32)
                    for word in (0x00000000, 0x80000000, 0x00000001, 0x7FC01234)
                ],
                dtype=torch.int32,
            ).view(torch.float32),
            (0x00000000, 0x80000000, 0x00000001, 0x7FC01234),
            "I",
            torch.int32,
        ),
        (
            "int32",
            torch.tensor((0, -1, -(1 << 31), (1 << 31) - 1), dtype=torch.int32),
            (0, -1, -(1 << 31), (1 << 31) - 1),
            "i",
            torch.int32,
        ),
        (
            "int64",
            torch.tensor((0, -1, -(1 << 63), (1 << 63) - 1), dtype=torch.int64),
            (0, -1, -(1 << 63), (1 << 63) - 1),
            "q",
            torch.int64,
        ),
    ],
)
def test_direct_layout_preserves_exact_little_endian_words(
    format_name, tensor, words, word_format, word_view
):
    expected = struct.pack("<" + word_format * len(words), *words)
    payload = encode_direct(tensor, format_name)
    assert payload == expected
    decoded = decode_direct(payload, format_name, tensor.shape)
    assert torch.equal(decoded.view(word_view), tensor.view(word_view))

    if format_name == "bf16":
        with pytest.raises(TypeError):
            encode_direct(tensor.float(), format_name)


@pytest.mark.parametrize(
    (
        "format_name",
        "k",
        "group_size",
        "k_pad",
        "scale_offset",
        "prefix",
        "base_prefix",
        "high_prefix",
    ),
    [
        pytest.param(
            "q2_g64_fp16",
            65,
            64,
            128,
            256,
            (-2, -1, 0, 1, -1),
            b"\x4e\x03",
            b"",
            id="q2",
        ),
        pytest.param(
            "q4_g64_fp16",
            65,
            64,
            128,
            256,
            (-8, -7, -1, 0, 1, 7),
            b"\x98\x0f\x71",
            b"",
            id="q4",
        ),
        pytest.param(
            "q5_g64_fp16",
            130,
            64,
            256,
            512,
            (-16, -15, -1, 0, 1, 15),
            b"\x10\x0f\xf1",
            b"\x07",
            id="q5",
        ),
        pytest.param(
            "q6_g64_fp16",
            65,
            64,
            128,
            512,
            (-32, -31, -17, -16, -1, 0, 15, 31),
            b"\x10\x0f\x0f\xff",
            b"\xea\x43",
            id="q6",
        ),
        pytest.param(
            "q8_g32_fp16",
            33,
            32,
            128,
            256,
            (-127, -1, 0, 1, 127),
            b"\x81\xff\x00\x01\x7f",
            b"",
            id="q8",
        ),
    ],
)
def test_row_split_matches_known_packed_bytes(
    format_name, k, group_size, k_pad, scale_offset, prefix, base_prefix, high_prefix
):
    groups = k_pad // group_size
    codes = torch.zeros((1, groups, group_size), dtype=torch.int8)
    codes[0, 0, : len(prefix)] = torch.tensor(prefix, dtype=torch.int8)
    scales = torch.zeros((1, groups), dtype=torch.float16)
    scales[0, :2] = torch.tensor([1.5, 0.25], dtype=torch.float16)

    # Literal wire positions and words come from the format, independently of layout helpers.
    expected = bytearray(scale_offset + groups * 2)
    expected[: len(base_prefix)] = base_prefix
    expected[256 : 256 + len(high_prefix)] = high_prefix
    expected[scale_offset:] = struct.pack(
        "<" + "H" * groups, 0x3E00, 0x3400, *([0] * (groups - 2))
    )
    assert encode_row_split(codes, scales, format_name, (1, k)) == expected
    decoded_scales, decoded_codes = decode_row_split_codes(
        expected, format_name, (1, k)
    )
    assert torch.equal(decoded_scales, scales)
    assert torch.equal(decoded_codes, codes)


def test_nvfp4_known_vector_geometry_swizzle_tail_and_round_trip():
    shape = (128, 64)
    geometry = block_scale_geometry("nvfp4", shape)
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.weight_divisor_offset,
        geometry.payload_bytes,
    ) == (4096, 4096, 512, 4608, 4612)

    packed = (
        torch.arange(geometry.code_plane_bytes, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(128, 32)
    )
    packed[0, 0] = 0x10
    scales = (
        torch.arange(128 * 4, dtype=torch.int64)
        .remainder(0x7F)
        .to(torch.uint8)
        .reshape(128, 4)
    )
    divisor = struct.pack("<f", 2.5)
    payload = encode_nvfp4(packed, scales, divisor, shape)

    assert len(payload) == 4612
    assert payload[0] == 0x10  # low nibble is K=0; high nibble is K=1.
    for row, lane in ((0, 0), (31, 3), (32, 0), (127, 3)):
        offset = geometry.scale_plane_offset + (row % 32) * 16 + (row // 32) * 4 + lane
        assert payload[offset] == int(scales[row, lane])
    assert payload[geometry.weight_divisor_offset :] == divisor

    decoded_packed, decoded_scales, decoded_divisor = decode_nvfp4_words(payload, shape)
    assert torch.equal(decoded_packed, packed)
    assert torch.equal(decoded_scales, scales)
    assert bytes(decoded_divisor.reshape(1).view(torch.uint8).numpy()) == divisor


@pytest.mark.parametrize("format_name", ["mxfp6_e3m2_g32_e8m0", "mxfp6_e2m3_g32_e8m0"])
def test_mxfp6_pack_unpack_rows16_geometry_bounds_and_dequantize(format_name: str) -> None:
    # Known 4-code -> 3-byte little-endian bit layout: [0x2A, 0x15, 0x3C, 0x07]
    known = torch.tensor([[0x2A, 0x15, 0x3C, 0x07]], dtype=torch.uint8)
    packed_known = pack_mxfp6_codes(known)
    assert bytes(packed_known.numpy()) == bytes(
        [
            (0x2A & 0x3F) | ((0x15 & 0x03) << 6),
            ((0x15 >> 2) & 0x0F) | ((0x3C & 0x0F) << 4),
            ((0x3C >> 4) & 0x03) | ((0x07 & 0x3F) << 2),
        ]
    )
    assert torch.equal(unpack_mxfp6_codes(packed_known), known)

    with pytest.raises(ValueError, match="\\[0, 63\\]"):
        pack_mxfp6_codes(torch.tensor([[0, 1, 2, 64]], dtype=torch.uint8))

    shape = (32, 64)
    geometry = group_scale_geometry(format_name, shape)
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.payload_bytes,
    ) == (32 * 48, 1536, 64, 1600)

    all_codes = (torch.arange(32 * 64, dtype=torch.int64) % 64).to(torch.uint8).reshape(32, 64)
    packed = pack_mxfp6_codes(all_codes)
    scales = torch.full((32, 2), 127, dtype=torch.uint8)
    scales[0, 0] = MIN_SCALE_WORD
    scales[15, 1] = MAX_SCALE_WORD
    scales[16, 0] = 120
    scales[31, 1] = 134

    payload = encode_mxfp6_group_scaled(packed, scales, shape, format_name)
    assert len(payload) == 1600
    # Verify g32_scale_rows16_v1 scale tiling: [N/16][K/32][16]
    for r, g in ((0, 0), (15, 1), (16, 0), (31, 1)):
        off = geometry.scale_plane_offset + ((r // 16) * 2 + g) * 16 + (r % 16)
        assert payload[off] == int(scales[r, g])

    dec_packed, dec_scales = decode_mxfp6_group_scaled_words(payload, shape, format_name)
    assert torch.equal(dec_packed, packed)
    assert torch.equal(dec_scales, scales)

    lut = fp6_lut(format_name, dtype=torch.float64)
    expected = lut[all_codes.long()].reshape(32, 2, 32) * torch.ldexp(
        torch.ones((32, 2, 1), dtype=torch.float64), scales.to(torch.int32)[..., None] - 127
    )
    deq = dequantize_mxfp6_group_scaled(payload, shape, format_name)
    assert torch.equal(deq, expected.reshape(32, 64))
    # Every nonzero value at [MIN_SCALE_WORD, MAX_SCALE_WORD] must be normal finite in BF16.
    bf16_vals = deq.to(torch.bfloat16)
    assert bool(torch.isfinite(bf16_vals).all())
    nonzero_mask = deq != 0
    assert bool((bf16_vals[nonzero_mask].abs() >= 2.0**-126).all())

    for bad_scale in (0, MIN_SCALE_WORD - 1, MAX_SCALE_WORD + 1, 255):
        bad = scales.clone()
        bad[0, 0] = bad_scale
        with pytest.raises(ValueError, match="UE8M0"):
            encode_mxfp6_group_scaled(packed, bad, shape, format_name)


def test_mxfp4_pack_unpack_rows16_geometry_bounds_and_dequantize() -> None:
    # Low nibble is the even K coordinate: [0x0, 0x1, 0x2, 0x3] -> bytes [0x10, 0x32].
    known = torch.tensor([[0x0, 0x1, 0x2, 0x3]], dtype=torch.uint8)
    packed_known = mxfp4.pack_mxfp4_codes(known)
    assert bytes(packed_known.numpy()) == bytes([0x10, 0x32])
    assert torch.equal(mxfp4.unpack_mxfp4_codes(packed_known), known)

    with pytest.raises(ValueError, match="\\[0, 15\\]"):
        mxfp4.pack_mxfp4_codes(torch.tensor([[0, 16]], dtype=torch.uint8))

    shape = (32, 64)
    geometry = group_scale_geometry(mxfp4.FORMAT, shape)
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.payload_bytes,
    ) == (32 * 32, 1024, 64, 1088)

    all_codes = (torch.arange(32 * 64, dtype=torch.int64) % 16).to(torch.uint8).reshape(32, 64)
    packed = mxfp4.pack_mxfp4_codes(all_codes)
    scales = torch.full((32, 2), 127, dtype=torch.uint8)
    scales[0, 0] = mxfp4.MIN_SCALE_WORD
    scales[15, 1] = mxfp4.MAX_SCALE_WORD
    scales[16, 0] = 120
    scales[31, 1] = 134

    payload = mxfp4.encode_mxfp4_group_scaled(packed, scales, shape)
    assert len(payload) == 1088
    # Verify g32_scale_rows16_v1 scale tiling: [N/16][K/32][16].
    for r, g in ((0, 0), (15, 1), (16, 0), (31, 1)):
        off = geometry.scale_plane_offset + ((r // 16) * 2 + g) * 16 + (r % 16)
        assert payload[off] == int(scales[r, g])

    dec_packed, dec_scales = mxfp4.decode_mxfp4_group_scaled_words(payload, shape)
    assert torch.equal(dec_packed, packed)
    assert torch.equal(dec_scales, scales)

    # Independent reconstruction oracle from the E2M1 magnitude table and 2^(e - 127).
    magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor(
        [(-magnitudes[c & 7] if c & 8 else magnitudes[c & 7]) for c in range(16)],
        dtype=torch.float64,
    )
    expected = lut[all_codes.long()].reshape(32, 2, 32) * torch.ldexp(
        torch.ones((32, 2, 1), dtype=torch.float64), scales.to(torch.int32)[..., None] - 127
    )
    deq = mxfp4.dequantize_mxfp4_group_scaled(payload, shape, dtype=torch.float64)
    assert torch.equal(deq, expected.reshape(32, 64))
    # Signed zero code words remain distinct in the exact decoded weights.
    assert bool(torch.signbit(deq[0, 0]) == False)
    assert bool(torch.signbit(deq[0, 8]) == True)
    # Every nonzero value at [MIN_SCALE_WORD, MAX_SCALE_WORD] must be normal finite in BF16.
    bf16_vals = deq.to(torch.bfloat16)
    assert bool(torch.isfinite(bf16_vals).all())
    nonzero_mask = deq != 0
    assert bool((bf16_vals[nonzero_mask].abs() >= 2.0**-126).all())

    for bad_scale in (0, mxfp4.MIN_SCALE_WORD - 1, mxfp4.MAX_SCALE_WORD + 1, 255):
        bad = scales.clone()
        bad[0, 0] = bad_scale
        with pytest.raises(ValueError, match="UE8M0"):
            mxfp4.encode_mxfp4_group_scaled(packed, bad, shape)
