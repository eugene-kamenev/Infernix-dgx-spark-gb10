#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 FastQ-RHT16, qwen4-35b-a3b-exact (recipes/qwen4-35b-a3b-exact.toml): deterministic reference route, BF16 KV, no fast paths, no speculation.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" qwen4-35b-a3b-exact "$@"
