#!/usr/bin/env bash
# Experiment: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + DFlash2 baseline (262K, 1 lane, ngram=31).
# Recipe: recipes/experiments/qwen4-35b-a3b-dflash2-262k-1lane.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_qwen4_35b_common.sh" experiments/qwen4-35b-a3b-dflash2-262k-1lane "$@"
