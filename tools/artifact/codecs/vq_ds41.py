"""DeepSeek-V4.1-Flash routed-expert VQ (DQVL v3) decode — the exact engine/quantizer arithmetic.

The 1214 release stores every routed expert (and the DSpark/MTP towers') weights as vector-
quantized blobs: one E4M3FN codebook per layer shared by all experts and gate/up/down, a per-output-row
F16 gain, and 12-bit code indices (a 13th-bit plane extends layers 0-13 to K=8192). The decode is

    W[r, 8k + d] = e4m3(codebook[idx[r, k]][d]) * f32(gain[r])        (f32 multiply)

with ``nidx = cols / 8`` indices per row, the main stream an LSB-first 12-bit packing and the plane a
little-endian bit-per-index stream. This module is the independent oracle the SM121 MoE GEMM's fused
VQ decode and the converter's bit-exactness check are qualified against (design
docs/maintainer/deepseek_v4_1-flash-design.md §4). It mirrors the reference quantizer's E4M3FN
table, 12-bit unpack and plane unpack exactly; it does not read the GGUF container (the converter
imports the blob bytes verbatim, so only the decode arithmetic lives here).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

MAIN_NBIT = 12  # the main stream packs 12-bit indices; the plane carries the 13th bit


def _e4m3fn_decode_table() -> np.ndarray:
    """byte -> f32 for E4M3FN: sign bit 7, exp bits 6..3 (bias 7), mant bits 2..0; exp 0 is
    subnormal m * 2^-9; 0x7f/0xff are NaN; zero is always 0x00."""
    table = np.zeros(256, np.float32)
    for x in range(256):
        magnitude = x & 0x7F
        sign = -1.0 if x & 0x80 else 1.0
        if magnitude == 0:
            value = 0.0
        elif magnitude == 0x7F:
            value = float("nan")
        else:
            exponent, mantissa = (x >> 3) & 0xF, x & 7
            value = mantissa * 2.0**-9 if exponent == 0 else (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
        table[x] = sign * value
    return table


E4M3FN_TABLE = _e4m3fn_decode_table()


def e4m3_decode(codes: np.ndarray) -> np.ndarray:
    """E4M3FN bytes -> f32, exactly the engine's codebook lookup."""
    return E4M3FN_TABLE[np.asarray(codes, np.uint8)]


def unpack12(main: np.ndarray, nidx: int, out: Optional[np.ndarray] = None, dtype=np.int32) -> np.ndarray:
    """[..., mrow] uint8 LSB-first 12-bit stream -> [..., nidx] code indices.

    A pair (a, b) = (idx[2j], idx[2j+1]) occupies three bytes: byte 3j = a & 0xff,
    byte 3j+1 = (a >> 8) | (b & 0x0f) << 4, byte 3j+2 = b >> 4. An odd index count leaves a
    final single index in the last two bytes."""
    main = np.asarray(main, np.uint8)
    lead = main.shape[:-1]
    if out is None:
        out = np.empty(lead + (nidx,), dtype)
    npair = nidx // 2
    trip = main[..., : 3 * npair].reshape(lead + (npair, 3)).astype(np.int32)
    b0, b1, b2 = trip[..., 0], trip[..., 1], trip[..., 2]
    out[..., 0 : 2 * npair : 2] = b0 | ((b1 & 0x0F) << 8)
    out[..., 1 : 2 * npair : 2] = (b1 >> 4) | (b2 << 4)
    if nidx & 1:
        out[..., -1] = (
            main[..., 3 * npair].astype(np.int32) | ((main[..., 3 * npair + 1].astype(np.int32) & 0x0F) << 8)
        )
    return out


def unpack_plane(plane: np.ndarray, nidx: int) -> np.ndarray:
    """[..., prow] uint8 little-endian bit-per-index stream -> [..., nidx] 13th bits."""
    return np.unpackbits(np.asarray(plane, np.uint8), axis=-1, bitorder="little")[..., :nidx]


def dequant(
    codebook: np.ndarray,
    indices: np.ndarray,
    gains: np.ndarray,
    thirteenth: Optional[np.ndarray] = None,
) -> np.ndarray:
    """W_hat [rows, cols] f32 = e4m3(codebook[idx]) * f32(gain), the engine's exact decode.

    ``codebook`` is [K, 8] uint8 (one E4M3FN codeword per row, shared by every expert and all
    three matrices); ``indices`` is [rows, nidx] (the 12-bit codes, ``nidx = cols / 8``); ``gains``
    is [rows] f16; ``thirteenth`` (optional) is [rows, nidx] the 13th-bit plane for the K=8192
    layers. The multiply is f32 throughout."""
    codebook = np.asarray(codebook, np.uint8)
    indices = np.asarray(indices, np.int64)
    gains = np.asarray(gains, np.float32)
    if thirteenth is not None:
        indices = indices | (np.asarray(thirteenth, np.int64) << 12)
    rows, nidx = indices.shape
    if indices.size:
        max_index = int(indices.max())
        if max_index >= codebook.shape[0]:
            raise ValueError(f"code index {max_index} exceeds the codebook ({codebook.shape[0]} codewords)")
    # Gather the 8 E4M3FN bytes of each selected codeword, decode, then scale by the row gain.
    codes = codebook[indices]  # [rows, nidx, 8] uint8
    values = e4m3_decode(codes).astype(np.float32)  # [rows, nidx, 8]
    values *= gains[:, None, None]  # f32 multiply, broadcast over the 8 columns
    return values.reshape(rows, nidx * 8)


def payload_geometry(rows: int, cols: int, has_plane: bool) -> tuple[int, int, int, int]:
    """(nidx, mrow, prow, payload_bytes) for a [rows, cols] expert matrix, as the blob stores it."""
    nidx = cols // 8
    mrow = (nidx * MAIN_NBIT + 7) // 8
    prow = (nidx + 7) // 8 if has_plane else 0
    # payload = 32-byte header + 2*rows (f16 gains) + rows*mrow + rows*prow + 8 trailing zero bytes
    payload = 32 + 2 * rows + rows * mrow + rows * prow + 8
    return nidx, mrow, prow, payload