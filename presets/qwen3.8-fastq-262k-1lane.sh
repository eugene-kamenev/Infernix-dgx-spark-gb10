#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-262k-1lane (recipes/qwen3.8-fastq-262k-1lane.toml): one session at the full native 262,144-token window (the fastest single stream).
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-262k-1lane "$@"
