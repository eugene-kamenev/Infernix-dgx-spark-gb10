#!/usr/bin/env bash
# NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 launcher — 8 lanes, 262K max context, shared 524K
# FP8 KV pool, Pixtral vision, 16,384-token prefill chunks, adaptive MTP + SuffixAutomaton n-gram.
# Sampling follows PR #32's latest commit ("fix: align sampling parameters").
# Usage: ./presets/nemochonk-nano.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/nemochonk-nano.toml}"

# Tuned GB10 fast-path env defaults (all env-overridable), as in the original launcher.
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.20}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0.20}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.15}"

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
    echo "presets: ${ROOT}/tools/download_models.sh --nemochonk-nano (or set MODEL=/path/to/model.infernix)" >&2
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
