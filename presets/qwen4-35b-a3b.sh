#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 FastQ-RHT16 launcher — 4 lanes at the native 1,048,576-token window, INT8 KV
# auto pool, DFlash2-IncoAI drafter, --ban-cjk on. The Multilingual-Fix lm_head LoRA is
# optional and off by default:
#   QWEN4_LORA=1 ./presets/qwen4-35b-a3b.sh
#   QWEN4_LORA=/path/to/peft QWEN4_LORA_SCALE=0.8 ./presets/qwen4-35b-a3b.sh
# With a LoRA adapter on lm_head the screened-lm-head fast path is dropped (the runtime refuses
# the combination); --ban-cjk stays enabled. QWEN4_SPEC overrides the recipe's speculative backend
# (QWEN4_SPEC=dspine selects the DSpine2 artifact automatically; DRAFT can override either path).
# For Tencent's official full-block acceptance check (7 drafts, no n-gram copy):
#   QWEN4_DRAFT_TOKENS=7 QWEN4_NGRAM_DRAFT_TOKENS=0 ./presets/qwen4-35b-a3b.sh
# Optional pass-1 candidate override (64/128/256; 256 needs the screened proposal head):
#   QWEN4_DSPINE_CANDIDATES=256 ./presets/qwen4-35b-a3b.sh
# Usage: ./presets/qwen4-35b-a3b.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
if [[ -z "${DRAFT:-}" ]]; then
    case "${QWEN4_SPEC:-dflash2}" in
        dspine) DRAFT="${MODELS_DIR}/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix" ;;
        *)      DRAFT="${MODELS_DIR}/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix" ;;
    esac
fi
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${ROOT}/recipes/qwen4-35b-a3b.toml}"

# GB10 fast-path defaults (all env-overridable). With hc-i8-residual and qsa-blk8-pool below this
# bundle measured the best llama-benchy prefill on this host (about 6.9k pp/s vs 6.1k without it).
export INFERNIX_EXPERTS_ON_GPU="${INFERNIX_EXPERTS_ON_GPU:-1}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
export INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-1}"
export INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-1}"
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_TMP_SCREENED_VERIFY="${INFERNIX_TMP_SCREENED_VERIFY:-0}"
if [[ -n "${QWEN4_DSPINE_CANDIDATES:-}" ]]; then export INFERNIX_DSPINE_CANDIDATES="${QWEN4_DSPINE_CANDIDATES}"; fi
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
    echo "presets: ${ROOT}/tools/download_models.sh --qwen4 (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing n-gram volume ${NGRAM}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --qwen4 (or set NGRAM=/path/to/model.ngram)" >&2
    exit 1
fi
if [[ ! -f "${DRAFT}" ]]; then
    echo "presets: missing drafter ${DRAFT}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --qwen4 (or set DRAFT=/path/to/drafter.infernix)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

args=("${MODEL}" --ngram-volume "${NGRAM}" --config "${RECIPE}" --draft-model "${DRAFT}")
args+=(--fast-path hc-i8-residual --fast-path qsa-blk8-pool)
if [[ -n "${QWEN4_SPEC:-}" ]]; then args+=(--spec "${QWEN4_SPEC}"); fi
if [[ -n "${QWEN4_DRAFT_TOKENS:-}" ]]; then args+=(--draft-tokens "${QWEN4_DRAFT_TOKENS}"); fi
if [[ -n "${QWEN4_NGRAM_DRAFT_TOKENS:-}" ]]; then args+=(--ngram-draft-tokens "${QWEN4_NGRAM_DRAFT_TOKENS}"); fi
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi

LORA="${QWEN4_LORA:-}"
if [[ -n "${LORA}" && "${LORA}" != "0" ]]; then
    LORA_PATH="${LORA}"
    if [[ "${LORA_PATH}" == "1" ]]; then
        LORA_PATH="${MODELS_DIR}/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft"
    fi
    if [[ ! -f "${LORA_PATH}/adapter_config.json" || ! -f "${LORA_PATH}/adapter_model.safetensors" ]]; then
        echo "presets: Qwen4 LoRA files not found in ${LORA_PATH}" >&2
        echo "presets: ${ROOT}/tools/download_models.sh --qwen4 (or set QWEN4_LORA=/path/to/peft)" >&2
        exit 1
    fi
    args+=(--lora "${LORA_PATH}" --lora-scale "${QWEN4_LORA_SCALE:-0.8}")
    export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-0}"
else
    export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"
    if [[ "${INFERNIX_TIERED_LM_HEAD}" == "1" ]]; then
        args+=(--fast-path screened-lm-head)
    fi
fi

cd "${ROOT}"
exec "${BINARY}" "${args[@]}" "$@"
