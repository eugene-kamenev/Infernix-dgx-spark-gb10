#!/usr/bin/env bash
# Inkling 2 Mini, 524k-8lane (recipes/inkling2-mini-524k-8lane.toml).
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_inkling2_common.sh" inkling2-mini-524k-8lane "$@"
