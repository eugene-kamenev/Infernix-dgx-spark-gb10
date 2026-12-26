#!/usr/bin/env bash
# GB10 MTP-only serving launcher for NemoChonk-Nano-95B-A7B-Preview NVFP4 (recipes/nemochonk-nano-mtp.toml):
# 8 lanes at 262,144 max context sharing one dynamic 2,097,152-token VMM KV pool, 20,480-token prefill chunks,
# adaptive native MTP + SuffixAutomaton n-gram.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${_presets_dir}/nemochonk-nano-fast.sh" "$@"
fi
export RECIPE="${RECIPE:-${_presets_dir}/../recipes/nemochonk-nano-mtp.toml}"
exec "${_presets_dir}/nemochonk-nano-fast.sh" --spec mtp "$@"
