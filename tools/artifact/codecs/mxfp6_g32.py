"""Exact OCP MXFP6 code words (E3M2 / E2M3, 4 packed codes per 3 bytes) and UE8M0 group scales
(``mxfp6_e3m2_g32_e8m0``, ``mxfp6_e2m3_g32_e8m0``) in ``g32_scale_rows16_v1``.

Four consecutive 6-bit codes ``[c0, c1, c2, c3]`` along K pack little-endian into 3 bytes::

    byte0 = (c0 & 0x3F) | ((c1 & 0x03) << 6)
    byte1 = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)
    byte2 = ((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2)

Every 6-bit code is finite (no Inf/NaN), and admitted UE8M0 scale words lie in ``[5, 250]`` so every
nonzero ``fp6(c) * 2^(e - 127)`` is an exact normal finite BF16/FP32 value (smallest E3M2 subnormal
``2^-4 * 2^-122 = 2^-126``; largest E3M2 normal ``28 * 2^123 = 1.75 * 2^127``).
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import MXFP6_E2M3_G32_E8M0, MXFP6_E3M2_G32_E8M0
from ..layouts import group_scale_geometry
from ._tensor_bytes import Payload, _exact_uint8_matrix, _payload_length, _payload_tensor
from .fp8_g32 import rows16_scale_plane, rows16_scale_rows, ue8m0_values

GROUP = 32
MIN_SCALE_WORD = 5
MAX_SCALE_WORD = 250

_E3M2_VALUES = tuple(
    (-1.0 if (c & 0x20) else 1.0)
    * (
        (c & 0x3) * 0.0625
        if ((c >> 2) & 0x7) == 0
        else (1.0 + (c & 0x3) * 0.25) * (2.0 ** (((c >> 2) & 0x7) - 3))
    )
    for c in range(64)
)

_E2M3_VALUES = tuple(
    (-1.0 if (c & 0x20) else 1.0)
    * (
        (c & 0x7) * 0.125
        if ((c >> 3) & 0x3) == 0
        else (1.0 + (c & 0x7) * 0.125) * (2.0 ** (((c >> 3) & 0x3) - 1))
    )
    for c in range(64)
)


def fp6_lut(format_name: str, device: torch.device | str | None = None, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return the 64-entry exact code-to-value lookup table for ``e3m2`` or ``e2m3``."""

    if format_name == MXFP6_E3M2_G32_E8M0.name:
        values = _E3M2_VALUES
    elif format_name == MXFP6_E2M3_G32_E8M0.name:
        values = _E2M3_VALUES
    else:
        raise ValueError(f"unknown MXFP6 format: {format_name!r}")
    return torch.tensor(values, dtype=dtype, device=device)


def pack_mxfp6_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack unpacked 6-bit codes ``uint8 [..., K]`` (K % 4 == 0, low 6 bits) into ``uint8 [..., K * 3 // 4]``."""

    if codes.dtype != torch.uint8 or codes.shape[-1] % 4 != 0:
        raise ValueError("pack_mxfp6_codes requires uint8 tensor with last dimension divisible by 4")
    if bool((codes > 0x3F).any()):
        raise ValueError("MXFP6 codes must lie in [0, 63]")
    c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 4, 4).to(torch.uint8)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    b0 = c0 | ((c1 & 0x03) << 6)
    b1 = (c1 >> 2) | ((c2 & 0x0F) << 4)
    b2 = (c2 >> 4) | (c3 << 2)
    return torch.stack((b0, b1, b2), dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 3 // 4).contiguous()


def unpack_mxfp6_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint8 [..., K * 3 // 4]`` into 6-bit codes ``uint8 [..., K]`` in ``[0, 63]``."""

    if packed.dtype != torch.uint8 or packed.shape[-1] % 3 != 0:
        raise ValueError("unpack_mxfp6_codes requires uint8 tensor with last dimension divisible by 3")
    b = packed.reshape(*packed.shape[:-1], packed.shape[-1] // 3, 3)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    c0 = b0 & 0x3F
    c1 = (b0 >> 6) | ((b1 & 0x0F) << 2)
    c2 = (b1 >> 4) | ((b2 & 0x03) << 4)
    c3 = b2 >> 2
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 4 // 3).contiguous()


def validate_mxfp6_group_words(packed_codes: torch.Tensor, scales: torch.Tensor) -> None:
    if packed_codes.dtype != torch.uint8 or packed_codes.shape[-1] % 24 != 0:
        raise ValueError("group-scaled MXFP6 packed codes must have row byte width divisible by 24 (K % 32 == 0)")
    if bool(((scales < MIN_SCALE_WORD) | (scales > MAX_SCALE_WORD)).any()):
        raise ValueError(
            f"group-scaled MXFP6 scales must be UE8M0 words in [{MIN_SCALE_WORD}, {MAX_SCALE_WORD}]"
        )


def encode_mxfp6_group_scaled(
    packed_codes: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int], format_name: str
) -> bytes:
    """Encode packed 6-bit codes ``[n, k * 3 / 4]`` and UE8M0 scale words ``[n, k / 32]``."""

    geometry = group_scale_geometry(format_name, shape)
    codes = _exact_uint8_matrix(packed_codes, (geometry.n, geometry.k * 3 // 4), "group-scaled MXFP6 codes")
    scales = _exact_uint8_matrix(scale_words, (geometry.n, geometry.groups), "group-scaled MXFP6 scales")
    validate_mxfp6_group_words(codes, scales)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    begin = geometry.scale_plane_offset
    payload[begin : begin + geometry.scale_plane_bytes] = rows16_scale_plane(scales).numpy().tobytes()
    return bytes(payload)


def decode_mxfp6_group_scaled_words(
    payload: Payload, shape: Sequence[int], format_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed codes ``uint8 [n, k * 3 / 4]`` and UE8M0 scale words ``uint8 [n, k / 32]``."""

    geometry = group_scale_geometry(format_name, shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"group-scaled MXFP6 payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k * 3 // 4)
    begin = geometry.scale_plane_offset
    scales = rows16_scale_rows(raw[begin : begin + geometry.scale_plane_bytes].clone(), geometry.n, geometry.groups)
    validate_mxfp6_group_words(codes, scales)
    return codes, scales


def mxfp6_group_values(packed_codes: torch.Tensor, scales: torch.Tensor, format_name: str) -> torch.Tensor:
    """Exact represented weights in binary64."""

    codes = unpack_mxfp6_codes(packed_codes)
    groups = scales.shape[-1]
    if codes.shape[-1] != groups * GROUP:
        raise ValueError("group-scaled MXFP6 codes and scales disagree on K")
    lut = fp6_lut(format_name, device=codes.device, dtype=torch.float64)
    widened = ue8m0_values(scales).repeat_interleave(GROUP, dim=-1)
    return lut[codes.to(torch.long)] * widened


def dequantize_mxfp6_group_scaled(
    payload: Payload, shape: Sequence[int], format_name: str, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reconstruct a group-scaled MXFP6 matrix from its exact stored words."""

    codes, scales = decode_mxfp6_group_scaled_words(payload, shape, format_name)
    return mxfp6_group_values(codes, scales, format_name).to(dtype)


__all__ = [
    "GROUP",
    "MAX_SCALE_WORD",
    "MIN_SCALE_WORD",
    "decode_mxfp6_group_scaled_words",
    "dequantize_mxfp6_group_scaled",
    "encode_mxfp6_group_scaled",
    "fp6_lut",
    "mxfp6_group_values",
    "pack_mxfp6_codes",
    "rows16_scale_plane",
    "rows16_scale_rows",
    "unpack_mxfp6_codes",
    "validate_mxfp6_group_words",
]
