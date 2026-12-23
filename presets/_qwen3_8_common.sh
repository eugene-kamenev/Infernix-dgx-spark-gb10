#!/usr/bin/env bash
# Shared launcher for the Qwen3.8-Flash-Next FastQ-RHT16 recipes. Not meant to be run on its own.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"
_recipe="${1:?usage: <qwen3.8-fastq preset script> [infernix-serve options...]}"
shift

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${REPO_ROOT}/recipes/${_recipe}.toml"

# The repository's default draft-expert pruning on GB10. The exact recipe pins it to 0: the prune is a
# fast path and that route must not take it.
if [[ "${_recipe}" == "qwen3.8-fastq-exact" ]]; then
    INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.0}"
else
    INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
fi
export INFERNIX_DRAFT_EXPERT_PRUNE
EXPERT_TAIL_SKIP="${EXPERT_TAIL_SKIP:-0}"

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
    echo "presets: hf download eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ --local-dir \"${MODEL_DIR}\"" >&2
    echo "presets: or set MODEL=/path/to/model.infernix (and NGRAM=/path/to/model.ngram)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing n-gram volume ${NGRAM}" >&2
    echo "presets: set NGRAM=/path/to/model.ngram" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

# The recipes name repository-relative files (the chat template): resolve them from the repository root.
cd "${REPO_ROOT}"

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi

exec "${BINARY}" "${MODEL}" \
    --ngram-volume "${NGRAM}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
