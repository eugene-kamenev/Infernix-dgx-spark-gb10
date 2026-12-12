#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-262k-4lane-524k-pool (recipes/qwen3.8-fastq-262k-4lane-524k-pool.toml): four lanes at the full native 262,144-token window, sharing a 524,544-token KV pool.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-262k-4lane-524k-pool "$@"
