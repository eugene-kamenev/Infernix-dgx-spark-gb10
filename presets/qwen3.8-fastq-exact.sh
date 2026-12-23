#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-exact (recipes/qwen3.8-fastq-exact.toml): the deterministic reference route: BF16 KV, no fast paths, no speculation.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-exact "$@"
