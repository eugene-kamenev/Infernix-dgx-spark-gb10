#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 FastQ-RHT16, qwen4-35b-a3b-1m-1lane (recipes/qwen4-35b-a3b-1m-1lane.toml): one session at the full native 1,048,576-token window.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" qwen4-35b-a3b-1m-1lane "$@"
