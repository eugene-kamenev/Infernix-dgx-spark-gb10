#!/usr/bin/env bash
# Inkling 2 Mini launcher — Eugene's single-window recipe: 1 lane, native 1,048,576-token context,
# INT8 KV, W4 weights, vision, DFlash2 drafter, n-gram drafts 7/4, reasoning loop off.
# Usage: ./presets/inkling2-mini.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Inkling-2-Mini-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Inkling-2-Mini-Infernix.infernix}"
DRAFT="${DRAFT:-${MODEL_DIR}/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/inkling2-mini.toml}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"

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
    echo "presets: ${ROOT}/tools/download_models.sh --inkling2 (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${DRAFT}" ]]; then
    echo "presets: missing DFlash2 drafter ${DRAFT}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --inkling2 (or set DRAFT=/path/to/drafter.infernix)" >&2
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
    --draft-model "${DRAFT}" \
    "${args[@]}" \
    "$@"
