#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-262k-8lane-nvfp4 (recipes/qwen3.8-fastq-262k-8lane-nvfp4.toml): eight sessions at the full native window with NVFP4 KV.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-262k-8lane-nvfp4 "$@"
