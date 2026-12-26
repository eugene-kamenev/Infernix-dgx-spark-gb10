#!/usr/bin/env bash
# NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 launcher — native 1M window on a shared CUDA VMM KV pool:
# 4 lanes at the native 1,048,576 max context (`kv-capacity = "auto"`, prefix cache bounded separately
# by INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB, default 8192 MiB), 20,480-token prefill chunks, Pixtral +
# Mistral3 patch_merge vision, FP8 KV + indexer, FP16 GDP, INT8 wide residual, and the 5-layer
# NVFP4+Q8 DFlash2 companion drafter. `--spec mtp` and `--spec off` override the DFlash2 profile;
# a missing drafter falls back to MTP unless DFlash2 was explicitly requested.
# Usage: ./presets/nemochonk-nano.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix}"
DRAFT_MODEL="${DRAFT_MODEL:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-DFlash2-Infernix/NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
_recipe_explicit="${RECIPE:+1}"
RECIPE="${RECIPE:-${ROOT}/recipes/nemochonk-nano.toml}"

# Tuned GB10 env defaults (exact target routing/LM-head by default to avoid multilingual
# degradation, spurious characters, and speculative drift; all env-overridable):
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-2}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0}"
export INFERNIX_DRAFT_EXPERT_BUDGET="${INFERNIX_DRAFT_EXPERT_BUDGET:-}"
export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-0}"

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
_spec_arg=""
_has_draft_arg=0
_expect_spec_val=0
for _arg in "$@"; do
    if [[ "${_expect_spec_val}" -eq 1 ]]; then
        _spec_arg="${_arg}"
        _expect_spec_val=0
        continue
    fi
    case "${_arg}" in
        --spec)          _expect_spec_val=1 ;;
        --spec=*)        _spec_arg="${_arg#--spec=}" ;;
        --draft-model|--draft-model=*) _has_draft_arg=1 ;;
    esac
done

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

if [[ -z "${_recipe_explicit}" ]]; then
    if [[ "${_spec_arg}" == "off" ]]; then
        args+=(--spec off --draft-model "" --draft-tokens 0 --ngram-draft-tokens 0 --draft-tree-nodes 0)
    elif [[ "${_spec_arg}" == "mtp" ]]; then
        args+=(--spec mtp --draft-model "" --draft-tree-nodes 0)
    elif [[ "${_has_draft_arg}" -eq 1 || -f "${DRAFT_MODEL}" ]]; then
        if [[ "${_has_draft_arg}" -eq 0 ]]; then
            args+=(--spec dflash2 --draft-model "${DRAFT_MODEL}")
        fi
    elif [[ "${_spec_arg}" == "dflash2" ]]; then
        args+=(--draft-model "")
    else
        args+=(--spec mtp --draft-model "" --draft-tree-nodes 0)
        echo "presets: DFlash2 drafter not found at ${DRAFT_MODEL}; falling back to MTP" >&2
    fi
fi

exec "${BINARY}" "${MODEL}" --config "${RECIPE}" "${args[@]}" "$@"
