#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16 launcher — Eugene's 4-lane native 262K / 524K-pool profile.
# Usage: ./presets/qwen38fn.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/qwen38fn.toml}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
EXPERT_TAIL_SKIP="${EXPERT_TAIL_SKIP:-0}"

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
    echo "presets: ${ROOT}/tools/download_models.sh --qwen38fn (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing n-gram volume ${NGRAM}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --qwen38fn (or set NGRAM=/path/to/model.ngram)" >&2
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
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi

exec "${BINARY}" "${MODEL}" \
    --ngram-volume "${NGRAM}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
