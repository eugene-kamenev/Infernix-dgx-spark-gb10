"""Exact OCP MXFP4 code words (E2M1, 2 packed codes per byte) and UE8M0 group scales
(``mxfp4_e2m1_g32_e8m0``) in ``g32_scale_rows16_v1``.

Two consecutive 4-bit E2M1 codes along K pack into one byte, the even K coordinate in the low
nibble and the odd K coordinate in the high nibble. Codes 0..7 are the positive magnitudes
``0, 0.5, 1, 1.5, 2, 3, 4, 6``; bit 3 negates them, so 0x0 and 0x8 are distinct signed zero words.
Every 4-bit code is finite.

Admitted UE8M0 scale words lie in ``[2, 252]`` so every nonzero ``e2m1(c) * 2^(e - 127)`` is an
exact normal finite BF16/FP32 value (smallest nonzero code ``0.5 * 2^-125 = 2^-126``; largest code
``6 * 2^125 = 1.5 * 2^127``, below BF16's largest finite value).
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import MXFP4_E2M1_G32_E8M0, decode_e2m1_word
from ..layouts import group_scale_geometry
from ._tensor_bytes import Payload, _exact_uint8_matrix, _payload_length, _payload_tensor
from .fp8_g32 import rows16_scale_plane, rows16_scale_rows, ue8m0_values

FORMAT = MXFP4_E2M1_G32_E8M0.name
GROUP = 32
MIN_SCALE_WORD = 2    # 0.5 * 2^(2 - 127) = 2^-126, BF16's least normal value
MAX_SCALE_WORD = 252  # 6 * 2^(252 - 127) = 1.5 * 2^127, below BF16's largest finite value


def e2m1_lut(
    device: torch.device | str | None = None, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Return the 16-entry exact E2M1 code-to-value lookup table, including signed zero."""

    return torch.tensor(
        [decode_e2m1_word(code) for code in range(16)], dtype=dtype, device=device
    )


def pack_mxfp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack unpacked 4-bit codes ``uint8 [..., K]`` (K % 2 == 0, low 4 bits) into
    ``uint8 [..., K // 2]`` with the even K coordinate in the low nibble."""

    if codes.dtype != torch.uint8 or codes.shape[-1] % 2 != 0:
        raise ValueError("pack_mxfp4_codes requires uint8 tensor with last dimension divisible by 2")
    if bool((codes > 0x0F).any()):
        raise ValueError("MXFP4 codes must lie in [0, 15]")
    low = codes[..., 0::2]
    high = codes[..., 1::2]
    return (low | (high << 4)).contiguous()


def unpack_mxfp4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint8 [..., K // 2]`` into 4-bit codes ``uint8 [..., K]`` in ``[0, 15]``."""

    if packed.dtype != torch.uint8:
        raise ValueError("unpack_mxfp4_codes requires a uint8 tensor")
    low = packed & 0x0F
    high = packed >> 4
    return torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).contiguous()


def validate_mxfp4_group_words(packed_codes: torch.Tensor, scales: torch.Tensor) -> None:
    if packed_codes.dtype != torch.uint8 or packed_codes.shape[-1] % 16 != 0:
        raise ValueError(
            "group-scaled MXFP4 packed codes must be uint8 with row byte width divisible by 16 (K % 32 == 0)"
        )
    if scales.dtype != torch.uint8:
        raise ValueError("group-scaled MXFP4 scales must be uint8 UE8M0 words")
    if bool(((scales < MIN_SCALE_WORD) | (scales > MAX_SCALE_WORD)).any()):
        raise ValueError(
            f"group-scaled MXFP4 scales must be UE8M0 words in [{MIN_SCALE_WORD}, {MAX_SCALE_WORD}]"
        )


def encode_mxfp4_group_scaled(
    packed_codes: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]
) -> bytes:
    """Encode packed 4-bit codes ``[n, k // 2]`` and UE8M0 scale words ``[n, k // 32]``."""

    geometry = group_scale_geometry(FORMAT, shape)
    codes = _exact_uint8_matrix(packed_codes, (geometry.n, geometry.k // 2), "group-scaled MXFP4 codes")
    scales = _exact_uint8_matrix(scale_words, (geometry.n, geometry.groups), "group-scaled MXFP4 scales")
    validate_mxfp4_group_words(codes, scales)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    begin = geometry.scale_plane_offset
    payload[begin : begin + geometry.scale_plane_bytes] = rows16_scale_plane(scales).numpy().tobytes()
    return bytes(payload)


def decode_mxfp4_group_scaled_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed codes ``uint8 [n, k // 2]`` and UE8M0 scale words ``uint8 [n, k // 32]``."""

    geometry = group_scale_geometry(FORMAT, shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"group-scaled MXFP4 payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k // 2)
    begin = geometry.scale_plane_offset
    scales = rows16_scale_rows(raw[begin : begin + geometry.scale_plane_bytes].clone(), geometry.n, geometry.groups)
    validate_mxfp4_group_words(codes, scales)
    return codes, scales


def mxfp4_group_values(packed_codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact represented weights in binary64."""

    codes = unpack_mxfp4_codes(packed_codes)
    groups = scales.shape[-1]
    if codes.shape[-1] != groups * GROUP:
        raise ValueError("group-scaled MXFP4 codes and scales disagree on K")
    lut = e2m1_lut(device=codes.device, dtype=torch.float64)
    widened = ue8m0_values(scales).repeat_interleave(GROUP, dim=-1)
    return lut[codes.to(torch.long)] * widened


def dequantize_mxfp4_group_scaled(
    payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reconstruct a group-scaled MXFP4 matrix from its exact stored words."""

    codes, scales = decode_mxfp4_group_scaled_words(payload, shape)
    return mxfp4_group_values(codes, scales).to(dtype)


__all__ = [
    "FORMAT",
    "GROUP",
    "MAX_SCALE_WORD",
    "MIN_SCALE_WORD",
    "decode_mxfp4_group_scaled_words",
    "dequantize_mxfp4_group_scaled",
    "e2m1_lut",
    "encode_mxfp4_group_scaled",
    "mxfp4_group_values",
    "pack_mxfp4_codes",
    "rows16_scale_plane",
    "rows16_scale_rows",
    "unpack_mxfp4_codes",
    "validate_mxfp4_group_words",
]
