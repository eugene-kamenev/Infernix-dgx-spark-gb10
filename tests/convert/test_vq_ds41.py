"""The DeepSeek-V4.1 VQ (DQVL v3) decode oracle: the E4M3FN table, the 12-bit / 13th-bit unpacking
and the e4m3(codebook[idx]) * gain arithmetic, checked against independent computations. Host only.
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.artifact.codecs.vq_ds41 import (
    E4M3FN_TABLE,
    dequant,
    e4m3_decode,
    payload_geometry,
    unpack12,
    unpack_plane,
)


def test_e4m3fn_table_matches_the_format():
    # sign bit 7, exp bits 6..3 (bias 7), mant bits 2..0; exp 0 subnormal m * 2^-9; 0x7f/0xff NaN.
    assert E4M3FN_TABLE[0x00] == 0.0
    assert E4M3FN_TABLE[0x01] == pytest.approx(2.0**-9)          # subnormal, mant 1
    assert E4M3FN_TABLE[0x07] == pytest.approx(7 * 2.0**-9)      # subnormal, mant 7
    assert E4M3FN_TABLE[0x08] == pytest.approx(2.0**-6)          # exp 1, mant 0 -> (1+0)*2^(1-7)
    assert E4M3FN_TABLE[0x38] == pytest.approx(1.0)              # exp 7, mant 0 -> (1+0)*2^0
    assert E4M3FN_TABLE[0x3B] == pytest.approx(1.375)            # exp 7, mant 3 -> (1+3/8)
    assert E4M3FN_TABLE[0x7E] == pytest.approx(448.0)            # exp 15, mant 6 -> 1.75 * 2^8 (max)
    assert E4M3FN_TABLE[0xB8] == pytest.approx(-1.0)             # negative of 0x38
    assert np.isnan(E4M3FN_TABLE[0x7F]) and np.isnan(E4M3FN_TABLE[0xFF])
    assert np.asarray(e4m3_decode(np.array([0x38, 0x00, 0x7E], np.uint8))).tolist() == [1.0, 0.0, 448.0]


def _pack12(indices: np.ndarray) -> np.ndarray:
    """Independent re-implementation of the LSB-first 12-bit packing (the inverse of unpack12)."""
    nidx = indices.shape[-1]
    mrow = (nidx * 12 + 7) // 8
    padded = indices
    if nidx & 1:
        padded = np.concatenate([indices, np.zeros(indices.shape[:-1] + (1,), indices.dtype)], axis=-1)
    a = padded[..., 0::2].astype(np.int32) & 0xFFF
    b = padded[..., 1::2].astype(np.int32) & 0xFFF
    out = np.empty(a.shape[:-1] + (a.shape[-1], 3), np.uint8)
    out[..., 0] = a & 0xFF
    out[..., 1] = (a >> 8) | ((b & 0x0F) << 4)
    out[..., 2] = b >> 4
    return out.reshape(a.shape[:-1] + (-1,))[..., :mrow]


@pytest.mark.parametrize("nidx", [4, 6, 7, 8, 16])
def test_unpack12_round_trips_against_an_independent_packer(nidx):
    rng = np.random.default_rng(1200 + nidx)
    indices = rng.integers(0, 4096, size=(3, nidx)).astype(np.int32)
    stream = _pack12(indices)
    assert stream.shape == (3, (nidx * 12 + 7) // 8)
    recovered = unpack12(stream, nidx)
    assert recovered.shape == (3, nidx)
    assert np.array_equal(recovered, indices)


def test_unpack_plane_reads_the_thirteenth_bit_little_endian():
    # bit k of index k, LSB first within each byte.
    # bit k of index k lives at byte k>>3, bit k&7, LSB first: indices 0,2 in byte0; index 8 is
    # byte1's bit0 (the LSB), so byte1 = 0b00000001.
    plane = np.array([0b00000101, 0b00000001], np.uint8)
    bits = unpack_plane(plane, 9)
    assert bits.tolist() == [1, 0, 1, 0, 0, 0, 0, 0, 1]


def test_dequant_matches_the_engine_formula_exactly():
    rng = np.random.default_rng(7)
    k, rows, nidx = 64, 2, 5  # cols = 40
    codebook = rng.integers(0, 256, size=(k, 8), dtype=np.uint8)
    indices = rng.integers(0, k, size=(rows, nidx)).astype(np.int32)
    gains = (rng.random(rows).astype(np.float32) * 0.1 + 0.01).astype(np.float16)

    got = dequant(codebook, indices, gains)
    assert got.shape == (rows, nidx * 8)
    assert got.dtype == np.float32

    # Independent oracle: W[r, 8k+d] = e4m3(cb[idx[r,k]][d]) * f32(gain[r]), f32 multiply.
    expected = np.empty((rows, nidx * 8), np.float32)
    for r in range(rows):
        gain_f32 = np.float32(gains[r])
        for kk in range(nidx):
            for d in range(8):
                expected[r, 8 * kk + d] = np.float32(E4M3FN_TABLE[codebook[indices[r, kk], d]]) * gain_f32
    assert np.array_equal(got, expected)


def test_dequant_applies_the_thirteenth_bit_plane():
    codebook = np.arange(8192 * 8, dtype=np.uint8).reshape(8192, 8) % 251  # deterministic, in-range bytes
    indices = np.array([[5, 6]], np.int32)
    thirteenth = np.array([[1, 0]], np.int32)  # first index becomes 5 + 4096 = 4101
    got = dequant(codebook, indices, np.array([1.0], np.float16), thirteenth)
    # row 0, first codeword is 4101; second stays 6.
    assert np.array_equal(got[0, :8], (e4m3_decode(codebook[4101]) * np.float32(1.0)))
    assert np.array_equal(got[0, 8:16], (e4m3_decode(codebook[6]) * np.float32(1.0)))


def test_dequant_rejects_an_out_of_range_index():
    codebook = np.zeros((16, 8), np.uint8)
    with pytest.raises(ValueError):
        dequant(codebook, np.array([[99]], np.int32), np.array([1.0], np.float16))


def test_payload_geometry_matches_the_blob_sizes():
    # K=4096 (12-bit): w1/w3 [2304, 5120] -> nidx 640, mrow 960; the reference blob is 2,216,488 B.
    nidx, mrow, prow, payload = payload_geometry(2304, 5120, has_plane=False)
    assert (nidx, mrow, prow) == (640, 960, 0)
    assert payload == 32 + 2 * 2304 + 2304 * 960 + 8
    # K=8192 (13-bit plane): w2 [5120, 2304] -> nidx 288, mrow 432, prow 36.
    nidx, mrow, prow, _ = payload_geometry(5120, 2304, has_plane=True)
    assert (nidx, mrow, prow) == (288, 432, 36)