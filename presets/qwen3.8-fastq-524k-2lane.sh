#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-524k-2lane (recipes/qwen3.8-fastq-524k-2lane.toml): two sessions at the YaRN-extended 524,288-token window (rope-yarn-factor 2).
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-524k-2lane "$@"
