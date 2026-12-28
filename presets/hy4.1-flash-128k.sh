#!/usr/bin/env bash
# Hy4.1 Flash on DGX Spark GB10 (recipes/hy4.1-flash-128k.toml): one request at a time, 131,072-token window, thinking off
# unless a request asks for it. There is no published artifact: docs/hy4_1-flash.md says how to convert one.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Hy4.1-Flash-NVFP4-FP8-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Hy4.1-Flash-NVFP4-FP8-Infernix.infernix}"
NGRAM="${NGRAM:-${MODEL}.ngram}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${REPO_ROOT}/recipes/hy4.1-flash-128k.toml"

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: build it first with: ninja -C \"${REPO_ROOT}/build-native\" infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
for _file in "${MODEL}" "${NGRAM}"; do
    if [[ ! -f "${_file}" ]]; then
        echo "presets: missing ${_file}" >&2
        echo "presets: convert it first (docs/hy4_1-flash.md#convert), or set MODEL= and NGRAM=" >&2
        exit 1
    fi
done
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

cd "${REPO_ROOT}"

exec "${BINARY}" "${MODEL}" \
    --ngram-volume "${NGRAM}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
