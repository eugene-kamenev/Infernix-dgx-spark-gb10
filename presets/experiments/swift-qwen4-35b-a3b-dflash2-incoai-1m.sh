#!/usr/bin/env bash
# Experiment: Swift-Qwen4-35B-A3B NVFP4A16 FastQ-RHT16 + DFlash2-IncoAI long-context drafter (1M, 1 lane).
# Inherits GB10 decode + prefill optimizations from presets/_qwen4_35b_common.sh (all env-overridable).
# Recipe: recipes/experiments/swift-qwen4-35b-a3b-dflash2-incoai-1m.toml
set -euo pipefail
_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_DIR="${MODEL_DIR:-${_repo_root}/models/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix}"
export MODEL="${MODEL:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix}"
export NGRAM="${NGRAM:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix.ngram}"
exec "${_repo_root}/presets/_qwen4_35b_common.sh" experiments/swift-qwen4-35b-a3b-dflash2-incoai-1m "$@"
