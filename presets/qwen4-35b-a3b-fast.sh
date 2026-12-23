#!/usr/bin/env bash
# Fast GB10 serving preset for Qwen4-35B-A3B NVFP4 FastQ-RHT16 (recipes/qwen4-35b-a3b-fastest.toml):
# 8 lanes, 524K FP8 KV pool, DFlash2-IncoAI, 63-token n-gram drafts, FP8 HC + pooled QSA + Eq. 4 MoE prefill pruning.
set -euo pipefail

export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.10}"
export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"

exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" qwen4-35b-a3b-fastest \
    --fast-path hc-i8-residual \
    --fast-path qsa-blk8-pool \
    "$@"
