#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 FastQ-RHT16, qwen4-35b-a3b-262k-8lane-524k-pool (recipes/qwen4-35b-a3b-262k-8lane-524k-pool.toml): eight sessions at 262,144 tokens sharing one 524,288-token KV pool (the artifact launcher's profile).
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" qwen4-35b-a3b-262k-8lane-524k-pool "$@"
