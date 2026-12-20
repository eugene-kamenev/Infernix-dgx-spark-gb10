#!/usr/bin/env bash
# Fast GB10 serving launcher for NemoChonk-Nano-95B-A7B-Preview NVFP4 (recipes/nemochonk-nano-fastest.toml):
# 8 lanes at 262,144 max context (512K shared block-paged prefix KV pool), 16,384-token prefill chunks,
# Pixtral + Mistral3 patch_merge vision (--vision), 1-term NVFP4 TMA A4 + MoE A4 OMMA, FP8 KV + indexer,
# FP16 GDP, INT8 wide residual, adaptive MTP + n-gram.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${REPO_ROOT}/recipes/nemochonk-nano-fastest.toml}"

# Tuned GB10 fast-path env defaults (all env-overridable):
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.20}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0.20}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.15}"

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
    echo "presets: ./tools/download_models.sh --nemochonk-nano (or set MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix)" >&2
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
    "${args[@]}" \
    "$@"
