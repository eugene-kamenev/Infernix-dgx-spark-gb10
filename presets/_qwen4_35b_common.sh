#!/usr/bin/env bash
# Shared launcher for the Qwen4-35B-A3B NVFP4 FastQ-RHT16 recipes. Not meant to be run on its own.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"
_recipe="${1:?usage: <qwen4-35b-a3b preset script> [infernix-serve options...]}"
shift

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${REPO_ROOT}/recipes/${_recipe}.toml"

# On GB10 the routed experts stay in the unified LPDDR5X pool. Force the resident route so a stray
# INFERNIX_EXPERTS_ON_GPU=0 in the caller's environment cannot silently select host offload.
export INFERNIX_EXPERTS_ON_GPU=1

# The repository's default GB10 decode + prefill optimizations. The exact recipe pins them off:
# fast paths and 1-term A4 prefill must not alter the deterministic reference route.
if [[ "${_recipe}" == "qwen4-35b-a3b-exact" ]]; then
    INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.0}"
    INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-0}"
    INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-0}"
    INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-2}"
    INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-2}"
else
    INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
    INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-1}"
    INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"
    INFERNIX_TMP_SCREENED_VERIFY="${INFERNIX_TMP_SCREENED_VERIFY:-0}"
    INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-1}"
    INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
    export INFERNIX_TMP_SCREENED_VERIFY
fi
export INFERNIX_DRAFT_EXPERT_PRUNE
export INFERNIX_ADAPTIVE_GAMMA
export INFERNIX_TIERED_LM_HEAD
export INFERNIX_PREFILL_MOE_A4_TERMS
export INFERNIX_PREFILL_NVFP4_A4_TERMS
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
    echo "presets: ./tools/download_models.sh --qwen4 (or set MODEL=/path/to/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing n-gram volume ${NGRAM}" >&2
    echo "presets: ./tools/download_models.sh --qwen4 (or set NGRAM=/path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi
if [[ "${_recipe}" != "qwen4-35b-a3b-exact" ]]; then
    _draft_default="${MODELS_DIR}/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix"
    if grep -q 'DFlash2-IncoAI-Infernix.infernix' "${RECIPE}" && [[ ! -f "${_draft_default}" ]]; then
        echo "presets: missing DFlash2-IncoAI drafter ${_draft_default}" >&2
        echo "presets: hf download agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix --local-dir \"${MODELS_DIR}/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix\"" >&2
        exit 1
    fi
fi

# The recipes name repository-relative files (when a recipe sets a chat template): resolve them from the
# repository root. Qwen4's recipes use the template bundled in the artifact, so they set none.
cd "${REPO_ROOT}"

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi
if [[ "${_recipe}" != "qwen4-35b-a3b-exact" && "${INFERNIX_TIERED_LM_HEAD}" != "0" ]]; then
    args+=(--fast-path screened-lm-head)
fi

exec "${BINARY}" "${MODEL}" \
    --ngram-volume "${NGRAM}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
