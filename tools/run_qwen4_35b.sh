#!/usr/bin/env bash
#
# run_qwen4_35b.sh
#
# Builds infernix-serve and starts it for Qwen4-35B-A3B-NVFP4-Infernix on DGX Spark GB10.
# Automatically sets --model-id to the commit hash so benchmarks can target the exact build version.
#
# Usage:
#   ./tools/run_qwen4_35b.sh [options]
#
# Examples:
#   ./tools/run_qwen4_35b.sh
#   ./tools/run_qwen4_35b.sh --variant mxfp6-e2m3
#   ./tools/run_qwen4_35b.sh --variant rht16-all
#   ./tools/run_qwen4_35b.sh --port 8000 --max-concurrency 8
#   NGRAM_RESIDENCY=volume ./tools/run_qwen4_35b.sh
#
# Options:
#   --variant NAME        Artifact variant: fastq-rht16 (default), rht16-all, mxfp6-e2m3, dense8
#   --port PORT           Listen port (default: 8000)
#   --host HOST           Listen host (default: 0.0.0.0)
#   --model-id ID         Explicit model ID override (default: extracted commit hash)
#   --max-context N       Max context length (default: 262144)
#   --max-concurrency N   Max concurrency (default: 8)
#   --reasoning-effort E  Default template reasoning effort: xhigh, high, low, off (default: high)
#   --dry                 Enable DRY repetition penalty defaults
#                         (--dry-multiplier 0.8 --dry-allowed-length 3 --dry-penalty-last-n 64)
#   -h, --help            Show this help message and exit
#
# Environment overrides:
#   MODEL_VARIANT (default: fastq-rht16; values: fastq-rht16, rht16-all, mxfp6-e2m3, dense8)
#   MODEL_PATH / DRAFT_PATH / NGRAM_PATH / NGRAM_RESIDENCY (default: ram) / NGRAM_CACHE_MIB (default: 16384)
#   KV_DTYPE (default: bf16), KV_CAPACITY (default: 524288), PREFILL_CHUNK (default: 16384)
#   HOST_CONTEXT_MIB (default: 4096)
#   VISION (default: 1)
#   SPEC_BACKEND (default: mtp; set dflash2 to use DFlash2), DRAFT_TOKENS (default: auto), NGRAM_DRAFT_TOKENS (default: 31), NGRAM_MIN_MATCH (default: 8)
#   INFERNIX_NGRAM_WIDTH_COST (optional override)
#   THINKING_FLAG (default: empty), REASONING_EFFORT (default: high), REASONING_LOOP (default: off)
#   RESTORE_TOOL_REASONING (default: 1), CHAT_TEMPLATE_PATH (default: tools/chat_templates/qwen4_35b-a3b.jinja;
#     use tools/chat_templates/qwen4_35b-a3b-official.jinja to omit injected tool-calling operational rules)
#   EXPERT_TAIL_SKIP (default: 0)
#   INFERNIX_DRAFT_EXPERT_PRUNE (default: 0.10; set 0.0 for exact top-8 draft verify)
#   SKIP_BUILD=1 to skip rebuilding infernix-serve
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODELS_DIR="/opt/etc/models"
MODEL_VARIANT="${MODEL_VARIANT:-dense8}"
MODEL_PATH="${MODEL_PATH:-}"
EXPLICIT_MODEL_PATH="${MODEL_PATH}"
DRAFT_PATH="${DRAFT_PATH:-${MODELS_DIR}/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-DFlash2-Infernix.infernix}"
NGRAM_PATH="${NGRAM_PATH:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
NGRAM_RESIDENCY="${NGRAM_RESIDENCY:-ram}"
NGRAM_CACHE_MIB="${NGRAM_CACHE_MIB:-16384}"

KV_DTYPE="${KV_DTYPE:-bf16}"
NGRAM_DRAFT_TOKENS="${NGRAM_DRAFT_TOKENS:-31}"
NGRAM_MIN_MATCH="${NGRAM_MIN_MATCH:-8}"
PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
KV_CAPACITY="${KV_CAPACITY:-524288}"
HOST_CONTEXT_MIB="${HOST_CONTEXT_MIB:-4096}"
THINKING_FLAG="${THINKING_FLAG:-}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
REASONING_LOOP="${REASONING_LOOP:-off}"
RESTORE_TOOL_REASONING="${RESTORE_TOOL_REASONING:-1}"
CHAT_TEMPLATE_PATH="${CHAT_TEMPLATE_PATH:-${REPO_ROOT}/tools/chat_templates/qwen4_35b-a3b.jinja}"

HOST="0.0.0.0"
PORT="8000"
MAX_CONTEXT="262144"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
EXPLICIT_MODEL_ID=""
SPEC_BACKEND="${SPEC_BACKEND:-mtp}"
DRAFT_TOKENS="${DRAFT_TOKENS:-auto}"
VISION="${VISION:-1}"
EXPERT_TAIL_SKIP="${EXPERT_TAIL_SKIP:-0}"
EXPERT_A4_SET="${EXPERT_A4+1}"
EXPERT_A4="${EXPERT_A4:-}"
INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
INFERNIX_TMP_NGRAM_PARALLEL_GATHER=1
DRY="${DRY:-0}"

# Parse options
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry)
            DRY=1
            shift
            ;;
        --variant)
            MODEL_VARIANT="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --model-id)
            EXPLICIT_MODEL_ID="$2"
            shift 2
            ;;
        --max-context)
            MAX_CONTEXT="$2"
            shift 2
            ;;
        --max-concurrency)
            MAX_CONCURRENCY="$2"
            shift 2
            ;;
        --reasoning-effort)
            REASONING_EFFORT="$2"
            shift 2
            ;;
        -h|--help)
            sed -ne '/^#/!q;s/^# //;2,$p' "$0"
            exit 0
            ;;
        *)
            echo "Error: Unknown argument '$1'." >&2
            exit 1
            ;;
    esac
done

if [[ -z "${MODEL_PATH}" ]]; then
    case "${MODEL_VARIANT}" in
        fastq-rht16)
            MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
            MODEL_PATH="${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix"
            if [[ -z "${EXPERT_A4_SET}" ]]; then EXPERT_A4=0; fi
            ;;
        rht16-all)
            MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-RHT16-All-Infernix"
            MODEL_PATH="${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-RHT16-All-Infernix.infernix"
            if [[ -z "${EXPERT_A4_SET}" ]]; then EXPERT_A4=0; fi
            ;;
        mxfp6-e2m3)
            MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-MXFP6-E2M3-Infernix"
            MODEL_PATH="${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-MXFP6-E2M3-Infernix.infernix"
            if [[ -z "${EXPERT_A4_SET}" ]]; then EXPERT_A4=0; fi
            ;;
        dense8)
            MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-Dense8-Infernix"
            MODEL_PATH="${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix"
            if [[ -z "${EXPERT_A4_SET}" ]]; then EXPERT_A4=0; fi
            ;;
        *)
            echo "Error: Unknown MODEL_VARIANT '${MODEL_VARIANT}' (expected: fastq-rht16, rht16-all, mxfp6-e2m3, dense8)." >&2
            exit 1
            ;;
    esac
fi
EXPERT_A4="${EXPERT_A4:-0}"

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "Error: Model weights not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -e "${NGRAM_PATH}" ]]; then
    echo "Error: N-gram volume not found: ${NGRAM_PATH}" >&2
    exit 1
fi
if [[ "${SPEC_BACKEND}" == "dflash2" && ! -f "${DRAFT_PATH}" ]]; then
    echo "Error: DFlash2 draft model not found: ${DRAFT_PATH}" >&2
    exit 1
fi

# Build infernix-serve (incremental) and run only this binary
BINARY_PATH="${REPO_ROOT}/build-native/apps/infernix-serve"
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo "Building infernix-serve..."
    cmake --build "${REPO_ROOT}/build-native" --target infernix-serve --parallel "$(nproc)"
fi
if [[ ! -x "${BINARY_PATH}" ]]; then
    echo "Error: infernix-serve binary not found after build: ${BINARY_PATH}" >&2
    exit 1
fi

# Model ID defaults to the current commit hash
if [[ -n "${EXPLICIT_MODEL_ID}" ]]; then
    MODEL_ID="${EXPLICIT_MODEL_ID}"
elif git -C "${REPO_ROOT}" rev-parse --short=8 HEAD >/dev/null 2>&1; then
    MODEL_ID="$(git -C "${REPO_ROOT}" rev-parse --short=8 HEAD)"
else
    MODEL_ID="qwen4-35b-a3b-nvfp4"
fi

NGRAM_DETAIL="${NGRAM_RESIDENCY}"
if [[ "${NGRAM_RESIDENCY}" == "volume" ]]; then
    NGRAM_DETAIL="${NGRAM_RESIDENCY}, ${NGRAM_CACHE_MIB} MiB cache"
fi

echo "========================================================================================"
echo " INFERNIX SERVER LAUNCHER (Qwen4-35B-A3B-NVFP4, GB10 sm_121a)"
echo "========================================================================================"
echo " Binary          : ${BINARY_PATH}"
echo " Model Variant   : ${MODEL_VARIANT}"
echo " Model ID        : ${MODEL_ID}"
echo " Model Weights   : ${MODEL_PATH}"
if [[ "${SPEC_BACKEND}" == "dflash2" ]]; then
    echo " Draft Model     : ${DRAFT_PATH}"
fi
echo " N-gram Volume   : ${NGRAM_PATH} (${NGRAM_DETAIL})"
echo " KV Dtype        : ${KV_DTYPE}"
echo " Listen Endpoint : http://${HOST}:${PORT}/v1"
echo " Max Context     : ${MAX_CONTEXT} tokens"
echo " Max Concurrency : ${MAX_CONCURRENCY}"
echo " Speculative     : ${SPEC_BACKEND} (${DRAFT_TOKENS}) + N-gram (${NGRAM_DRAFT_TOKENS} drafts, min-match ${NGRAM_MIN_MATCH})"
echo " Reasoning Effort: ${REASONING_EFFORT}"
echo " Expert Tail-Skip: ${EXPERT_TAIL_SKIP}"
echo " Expert A4 Act   : ${EXPERT_A4}"
echo " Draft Prune Tau : ${INFERNIX_DRAFT_EXPERT_PRUNE}"
echo " DRY Penalty     : $([[ "${DRY}" == "1" ]] && echo 'on (0.8 / len 3 / last 64)' || echo off)"
echo "========================================================================================"
echo

export INFERNIX_EXPERTS_ON_GPU=1
export INFERNIX_DRAFT_EXPERT_PRUNE
export INFERNIX_TMP_NGRAM_PARALLEL_GATHER
if [[ -n "${INFERNIX_NGRAM_WIDTH_COST:-}" ]]; then
    export INFERNIX_NGRAM_WIDTH_COST
fi

EXPERT_TAIL_SKIP_ARGS=()
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then
    EXPERT_TAIL_SKIP_ARGS=(--expert-tail-skip "${EXPERT_TAIL_SKIP}")
fi

EXPERT_A4_ARGS=()
if [[ "${EXPERT_A4}" == "1" ]]; then
    EXPERT_A4_ARGS=(--expert-a4-activations)
fi

VISION_ARGS=()
if [[ "${VISION}" == "1" ]]; then
    VISION_ARGS=(--vision)
fi

# DRY is off unless --dry (or DRY=1) is set: the server default dry-multiplier is 0.
DRY_ARGS=()
if [[ "${DRY}" == "1" ]]; then
    DRY_ARGS=(--dry-multiplier 0.8 --dry-allowed-length 3 --dry-penalty-last-n 64)
fi

THINKING_ARGS=()
if [[ -n "${THINKING_FLAG}" ]]; then
    THINKING_ARGS=("${THINKING_FLAG}")
fi

REASONING_ARGS=()
if [[ -n "${REASONING_EFFORT}" ]]; then
    REASONING_ARGS=(--reasoning-effort "${REASONING_EFFORT}")
fi

RESTORE_ARGS=()
if [[ "${RESTORE_TOOL_REASONING}" == "1" ]]; then
    RESTORE_ARGS=(--restore-tool-reasoning)
fi

CHAT_TEMPLATE_ARGS=()
if [[ -n "${CHAT_TEMPLATE_PATH}" ]]; then
    CHAT_TEMPLATE_ARGS=(--chat-template "${CHAT_TEMPLATE_PATH}")
fi

SPEC_ARGS=(--spec "${SPEC_BACKEND}" --draft-tokens "${DRAFT_TOKENS}")
if [[ "${SPEC_BACKEND}" == "dflash2" ]]; then
    SPEC_ARGS+=(--draft-model "${DRAFT_PATH}")
fi

FAST_PATH_ARGS=()
if [[ "${MODEL_VARIANT}" == "dense8" && -z "${EXPLICIT_MODEL_PATH}" ]]; then
    FAST_PATH_ARGS+=(
        --fast-path "q8-sliced-k"
        --fast-path "gdn-conv-fused"
        --fast-path "router-mma"
        --fast-path "free-cache-resume"
        --fast-path "preemption"
    )
    if [[ "${SPEC_BACKEND}" == "mtp" ]]; then
        FAST_PATH_ARGS+=(--fast-path "adaptive-speculation" --fast-path "sampled-mtp-drafts" --fast-path "block-verification")
    elif [[ "${SPEC_BACKEND}" == "dflash2" ]]; then
        FAST_PATH_ARGS+=(--fast-path "dflash2-pairs" --fast-path "block-verification")
    fi
    if [[ "${KV_DTYPE}" != "vq2" && "${KV_DTYPE}" != "k4v2" ]]; then
        FAST_PATH_ARGS+=(--fast-path "qsa-prepare-fused")
        if [[ "${SPEC_BACKEND}" == "mtp" || "${SPEC_BACKEND}" == "dflash2" ]]; then
            FAST_PATH_ARGS+=(--fast-path "univer-trees")
        fi
    fi
    if [[ "${EXPERT_A4}" == "0" ]]; then
        FAST_PATH_ARGS+=(--fast-path "expert-a4-residual" --fast-path "expert-a4-residual-decode")
    fi
fi

exec "${BINARY_PATH}" "${MODEL_PATH}" \
    "${EXPERT_TAIL_SKIP_ARGS[@]}" \
    "${EXPERT_A4_ARGS[@]}" \
    "${VISION_ARGS[@]}" \
    "${SPEC_ARGS[@]}" \
    --ngram-volume "${NGRAM_PATH}" \
    --ngram-residency "${NGRAM_RESIDENCY}" \
    --ngram-cache-mib "${NGRAM_CACHE_MIB}" \
    --kv-dtype "${KV_DTYPE}" \
    --ngram-draft-tokens "${NGRAM_DRAFT_TOKENS}" \
    --ngram-min-match "${NGRAM_MIN_MATCH}" \
    --temperature 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --lm-head-draft \
    "${DRY_ARGS[@]}" \
    --decode-share 0.5 \
    --prefill-chunk "${PREFILL_CHUNK}" \
    --kv-capacity "${KV_CAPACITY}" \
    --default-max-tokens 65536 \
    --preserve-thinking \
    "${CHAT_TEMPLATE_ARGS[@]}" \
    "${RESTORE_ARGS[@]}" \
    "${THINKING_ARGS[@]}" \
    "${REASONING_ARGS[@]}" \
    --no-thinking-answer-room \
    --reasoning-loop "${REASONING_LOOP}" \
    --host-context-mib "${HOST_CONTEXT_MIB}" \
    --tolerant-tool-calls \
    --max-context "${MAX_CONTEXT}" \
    --max-concurrency "${MAX_CONCURRENCY}" \
    "${FAST_PATH_ARGS[@]}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-id "${MODEL_ID}" \
    --request-log-jsonl requests.jsonl
