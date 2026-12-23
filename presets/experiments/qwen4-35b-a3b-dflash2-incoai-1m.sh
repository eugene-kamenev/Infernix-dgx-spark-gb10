#!/usr/bin/env bash
# Experiment: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + DFlash2 IncoAI long-context drafter (1M, 1 lane).
# Inherits GB10 decode + prefill optimizations from presets/_qwen4_35b_common.sh (all env-overridable):
#   - INFERNIX_ADAPTIVE_GAMMA=1         (0-TV hysteresis verify-width downshift)
#   - INFERNIX_TIERED_LM_HEAD=1         (79 MiB 3-bit hot + 1-bit cold Hadamard-32 + exact Top-64 refine)
#   - INFERNIX_PREFILL_MOE_A4_TERMS=1   (1-term dynamic NVFP4 A4 MoE prefill; =2 for 2-term default)
#   - INFERNIX_PREFILL_NVFP4_A4_TERMS=1 (1-term dynamic NVFP4 A4 dense prefill; =2 for 2-term default)
# Recipe: recipes/experiments/qwen4-35b-a3b-dflash2-incoai-1m.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_qwen4_35b_common.sh" experiments/qwen4-35b-a3b-dflash2-incoai-1m "$@"
