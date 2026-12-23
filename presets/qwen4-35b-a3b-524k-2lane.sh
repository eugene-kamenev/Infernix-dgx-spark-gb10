#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 FastQ-RHT16, qwen4-35b-a3b-524k-2lane (recipes/qwen4-35b-a3b-524k-2lane.toml): two sessions at 524,288 tokens each.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" qwen4-35b-a3b-524k-2lane "$@"
