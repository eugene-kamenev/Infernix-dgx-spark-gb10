#!/usr/bin/env bash
# Muse Glimmer 1.5 30B NVFP4 launcher — 4 lanes, native 1M-token context, INT8 KV, bundled DFlash2
# drafter and vision (images and video). Artifact card sampling: temperature 1.0, top-p 0.95, top-k 64.
# Usage: ./presets/muse-glimmer.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Muse-Glimmer-1.5-30B-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/muse-glimmer-1.5-30b.toml}"

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: build it first with: ninja -C \"${ROOT}/build-native\" infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ ! -f "${MODEL}" ]]; then
    echo "presets: missing model artifact ${MODEL}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --muse-glimmer (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${ROOT}"
args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

exec "${BINARY}" "${MODEL}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
