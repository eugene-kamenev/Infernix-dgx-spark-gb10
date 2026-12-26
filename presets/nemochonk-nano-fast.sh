#!/usr/bin/env bash
# Fast GB10 serving launcher for NemoChonk-Nano-95B-A7B-Preview NVFP4 (recipes/nemochonk-nano-fastest.toml):
# 8 lanes at 262,144 max context sharing one dynamic 2,097,152-token VMM KV pool, 20,480-token prefill chunks,
# Pixtral + Mistral3 patch_merge vision (--vision), 1-term NVFP4 TMA A4 + MoE A4 OMMA, FP8 KV + indexer,
# FP16 GDP, INT8 wide residual, DFlash2 companion drafter (with automatic MTP fallback when absent).
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix}"
DRAFT_MODEL="${DRAFT_MODEL:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-DFlash2-Infernix/NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
DFLASH2_RECIPE="${REPO_ROOT}/recipes/nemochonk-nano-fastest.toml"
MTP_RECIPE="${REPO_ROOT}/recipes/nemochonk-nano-mtp.toml"
_recipe_explicit="${RECIPE:+1}"

# Tuned GB10 fast-path env defaults (all env-overridable):
# INFERNIX_DRAFT_EXPERT_PRUNE=0.12 + INFERNIX_DRAFT_LEAD_EXPERTS=6 (with all linear MTP verify
# columns protected by lead_mask) matches unpruned verify quality on full 69-scenario
# tool-eval-bench (96/100, 133/138, 0 safety warnings), keeps DFlash2 max_total_cols=32, and
# reaches 114-120/186/260/359 t/s on MTP c=1/2/4/8 (177/247 t/s at 64k depth).
# Set INFERNIX_DRAFT_EXPERT_PRUNE=0 for strictly unpruned verify (96/100), or also set
# INFERNIX_DECODE_MOE_MASS_CAP=0 INFERNIX_PREFILL_MOE_MASS_CAP=0 for full 10/10 experts (98/100).
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.20}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0.20}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.12}"
export INFERNIX_DRAFT_LEAD_EXPERTS="${INFERNIX_DRAFT_LEAD_EXPERTS:-6}"
export INFERNIX_DRAFT_EXPERT_BUDGET="${INFERNIX_DRAFT_EXPERT_BUDGET:-}"
export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"
export INFERNIX_DFLASH_DRAFT_SHORTLIST="${INFERNIX_DFLASH_DRAFT_SHORTLIST:-65536}"
export INFERNIX_MTP_MOE_TOPK="${INFERNIX_MTP_MOE_TOPK:-6}"
export INFERNIX_MTP_MOE_MASS_CAP="${INFERNIX_MTP_MOE_MASS_CAP:-0.28}"
export INFERNIX_MTP_DRAFT_SHORTLIST="${INFERNIX_MTP_DRAFT_SHORTLIST:-65536}"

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
        RECIPE="${MTP_RECIPE}"
        args+=(--draft-tokens 0 --ngram-draft-tokens 0)
    elif [[ "${_spec_arg}" == "mtp" ]]; then
        RECIPE="${MTP_RECIPE}"
    elif [[ "${_has_draft_arg}" -eq 1 || -f "${DRAFT_MODEL}" ]]; then
        RECIPE="${DFLASH2_RECIPE}"
        if [[ "${_has_draft_arg}" -eq 0 ]]; then
            args+=(--spec dflash2 --draft-model "${DRAFT_MODEL}")
        fi
    elif [[ "${_spec_arg}" == "dflash2" ]]; then
        RECIPE="${DFLASH2_RECIPE}"
        args+=(--draft-model "")
    else
        RECIPE="${MTP_RECIPE}"
        echo "presets: DFlash2 drafter not found at ${DRAFT_MODEL}; falling back to MTP (${RECIPE})" >&2
    fi
fi

if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${REPO_ROOT}"

exec "${BINARY}" "${MODEL}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
