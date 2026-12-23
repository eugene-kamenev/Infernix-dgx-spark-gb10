#!/usr/bin/env bash
# Fast GB10 serving preset for Qwen3.8-Flash-Next NVFP4 FastQ-RHT16 (recipes/qwen3.8-fastq-fastest.toml):
# 4 lanes, 524K FP8 KV pool, DFlash2 + 63-token n-gram drafts, 1-term A4 + FP8 HC + pooled QSA + Eq. 4 MoE prefill pruning.
set -euo pipefail

export INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-1}"
export INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-1}"
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.10}"

exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-fastest \
    --fast-path mxfp8-a8 \
    --fast-path hc-i8-residual \
    --fast-path qsa-blk8-pool \
    "$@"
