"""Floating-point to OCP MXFP4 weight quantization (E2M1, block-32 UE8M0 scales)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.artifact.codecs.mxfp4_g32 import (
    FORMAT,
    GROUP,
    MAX_SCALE_WORD,
    MIN_SCALE_WORD,
    e2m1_lut,
    pack_mxfp4_codes,
)

_CODE_MAX = 6.0

# Candidate UE8M0 exponent offsets relative to the tightest-cover exponent ceil(log2(amax / code_max)).
_MSE_EXP_OFFSETS = (-2, -1, 0, 1)

_LUT_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _cached_mags_and_midpoints(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _LUT_CACHE.get(device)
    if cached is None:
        pos_mags = e2m1_lut(device=device, dtype=torch.float32)[:8]
        midpoints = 0.5 * (pos_mags[:-1] + pos_mags[1:])
        cached = (pos_mags, midpoints)
        _LUT_CACHE[device] = cached
    return cached


@dataclass(frozen=True, slots=True)
class Mxfp4Words:
    codes: torch.Tensor   # uint8 [rows, K // 2] packed 4-bit codes (even K in low nibble)
    scales: torch.Tensor  # uint8 [rows, K // 32] UE8M0 scale words


def _round_to_positive_code(
    magnitude: torch.Tensor, pos_mags: torch.Tensor, midpoints: torch.Tensor
) -> torch.Tensor:
    """Round nonnegative finite values to a nearest 3-bit magnitude code (0..7), ties to even."""

    max_mag = pos_mags[-1]
    clamped = torch.clamp(magnitude, max=max_mag)
    idx = torch.bucketize(clamped, midpoints, right=False)
    on_tie = (idx < len(midpoints)) & (clamped == midpoints[torch.clamp(idx, max=len(midpoints) - 1)])
    idx = torch.where(on_tie & ((idx & 1) == 1), idx + 1, idx)
    return idx.to(torch.uint8)


def quantize_mxfp4(values: torch.Tensor, *, mse: bool = True) -> Mxfp4Words:
    """Quantize ``[rows, K]`` floating-point weights to packed MXFP4 codes and UE8M0 block-32 scales."""

    if values.dim() != 2 or values.shape[0] <= 0 or values.shape[1] % GROUP != 0:
        raise ValueError("MXFP4 quantization requires a rank-2 matrix with K divisible by 32")
    if not values.dtype.is_floating_point:
        raise TypeError("MXFP4 quantization source must be floating point")
    x = values.to(torch.float32)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("MXFP4 quantization source contains NaN or infinity")

    rows, k = x.shape
    blocks = k // GROUP
    groups = x.reshape(rows, blocks, GROUP)
    abs_g = groups.abs()
    amax = abs_g.amax(dim=-1)

    pos_mags, midpoints = _cached_mags_and_midpoints(x.device)

    # Tightest power-of-two scale exponent e such that amax <= code_max * 2^(e - 127).
    safe_amax = torch.clamp(amax, min=2.0**-126)
    base_e = torch.ceil(torch.log2(safe_amax / _CODE_MAX)).to(torch.int32) + 127
    base_e = torch.where(amax == 0, torch.full_like(base_e, 127), base_e)
    base_e = torch.clamp(base_e, MIN_SCALE_WORD, MAX_SCALE_WORD)
    ones = torch.ones(base_e.shape, dtype=torch.float32, device=x.device)

    if mse:
        best_err = None
        best_e = base_e
        for offset in _MSE_EXP_OFFSETS:
            cand_e = torch.clamp(base_e + offset, MIN_SCALE_WORD, MAX_SCALE_WORD)
            cand_scale = torch.ldexp(ones, cand_e - 127)
            normalized = abs_g / cand_scale[..., None]
            mag_idx = _round_to_positive_code(normalized, pos_mags, midpoints).to(torch.long)
            recon = pos_mags[mag_idx] * cand_scale[..., None]
            err = (recon - abs_g).square().sum(dim=-1)
            if best_err is None:
                best_err = err
                best_e = cand_e
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_e = torch.where(better, cand_e, best_e)
        best_e = torch.where(amax == 0, torch.full_like(best_e, 127), best_e)
    else:
        best_e = base_e

    final_scale = torch.ldexp(ones, best_e - 127)
    mag_code = _round_to_positive_code(abs_g / final_scale[..., None], pos_mags, midpoints)
    neg = ((groups < 0) & (mag_code > 0)).to(torch.uint8) << 3
    full_codes = (mag_code | neg).reshape(rows, k)
    packed = pack_mxfp4_codes(full_codes)
    return Mxfp4Words(
        codes=packed.cpu(),
        scales=best_e.to(torch.uint8).reshape(rows, blocks).cpu(),
    )
