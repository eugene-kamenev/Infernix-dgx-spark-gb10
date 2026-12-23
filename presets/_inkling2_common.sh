#!/usr/bin/env bash
# Shared launcher for the Inkling 2 Mini recipes. Not meant to be run on its own.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"
_recipe="${1:?usage: <inkling2 preset script> [infernix-serve options...]}"
shift

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Inkling-2-Mini-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Inkling-2-Mini-Infernix.infernix}"
DRAFT="${DRAFT:-${MODEL_DIR}/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${REPO_ROOT}/recipes/${_recipe}.toml"

# The repository's default draft-expert pruning on GB10 (the model's DFlash2 drafter is what it prunes).
INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
export INFERNIX_DRAFT_EXPERT_PRUNE

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: build it first with: ninja -C \"${REPO_ROOT}/build-native\" infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ ! -f "${MODEL}" ]]; then
    echo "presets: missing model artifact ${MODEL}" >&2
    echo "presets: hf download wallawalla47/Inkling-2-Mini-Infernix --local-dir \"${MODELS_DIR}/Inkling-2-Mini-Infernix\"" >&2
    exit 1
fi
if [[ ! -f "${DRAFT}" ]]; then
    echo "presets: missing DFlash2 drafter ${DRAFT}" >&2
    echo "presets: set DRAFT=/path/to/drafter.infernix" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${REPO_ROOT}"

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

exec "${BINARY}" "${MODEL}" \
    --config "${RECIPE}" \
    --draft-model "${DRAFT}" \
    "${args[@]}" \
    "$@"
