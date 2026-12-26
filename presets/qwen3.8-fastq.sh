#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16 launcher — eight-lane GB10 profile:
# 8 lanes at the full native 262,144-token window (NVFP4 KV, 2,097,152-token pool), DFlash2 drafter,
# 31-token n-gram drafts, A4 routed experts and A8 activations with the fast-path bundle.
# Usage: ./presets/qwen3.8-fastq.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram}"
DRAFT="${DRAFT:-${MODELS_DIR}/Qwen3.8-Flash-Next-DFlash2-Infernix/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/qwen3.8-fastq.toml}"

export INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-1}"
export INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-1}"
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.10}"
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
    echo "presets: ${ROOT}/tools/download_models.sh --qwen (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing n-gram volume ${NGRAM}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --qwen (or set NGRAM=/path/to/model.ngram)" >&2
    exit 1
fi
if [[ ! -f "${DRAFT}" ]]; then
    echo "presets: missing DFlash2 drafter ${DRAFT}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --qwen (or set DRAFT=/path/to/drafter.infernix)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${ROOT}"
args=("${MODEL}" --ngram-volume "${NGRAM}" --config "${RECIPE}" --draft-model "${DRAFT}")
args+=(--fast-path mxfp8-a8 --fast-path hc-i8-residual --fast-path qsa-blk8-pool)
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi

exec "${BINARY}" "${args[@]}" "$@"
