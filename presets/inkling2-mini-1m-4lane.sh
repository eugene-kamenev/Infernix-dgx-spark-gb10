#!/usr/bin/env bash
# Inkling 2 Mini, 1m-4lane (recipes/inkling2-mini-1m-4lane.toml).
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_inkling2_common.sh" inkling2-mini-1m-4lane "$@"
