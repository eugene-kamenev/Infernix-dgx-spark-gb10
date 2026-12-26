#!/usr/bin/env bash
# Infernix one-command install for the DGX Spark GB10 presets.
#
#   ./install.sh                       # build infernix-serve and download every served model
#   ./install.sh --model qwen4         # build + download one model selection (see below)
#   ./install.sh --models muse-glimmer,nemochonk-nano
#   ./install.sh --models-only         # download/verify only
#   ./install.sh --build-only          # build infernix-serve only
#   ./install.sh --check               # verify the binary and selected artifacts, then exit
#   ./install.sh --dest DIR            # download into DIR (default: <repo>/models)
#   ./install.sh --jobs N              # parallel build jobs (default: nproc)
#
# Model selections (repeatable --model, or comma-separated --models):
#   all                every model below (default)
#   qwen               Qwen3.8-Flash-Next FastQ-RHT16 + n-gram volume + DFlash2 drafter
#   qwen4              Qwen4-35B-A3B NVFP4 FastQ-RHT16 + n-gram volume, DFlash2-IncoAI,
#                      DSpine2 drafter and optional Multilingual-Fix LoRA (peft/)
#   inkling2           Inkling 2 Mini + DFlash2 drafter
#   nemochonk-nano     NemoChonk-Nano-95B-A7B-Preview NVFP4 + DFlash2 drafter
#   muse-glimmer       Muse Glimmer 1.5 30B NVFP4 (text, vision, DFlash2 in one file)
#
# The download is public; `hf` from huggingface_hub is required. HF_HUB_DISABLE_XET defaults to 1
# here for reliable HTTPS transfers; export HF_HUB_DISABLE_XET=0 to use xet when available.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-native}"
BINARY="${BINARY:-${BUILD_DIR}/apps/infernix-serve}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
JOBS="${JOBS:-$(nproc)}"
DO_BUILD=1
DO_MODELS=1
CHECK=0
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

usage() { awk 'NR>1 { if ($0 ~ /^#/) { sub(/^# ?/, ""); print } else exit }' "$0"; }

SELECTION_FLAGS=()
SELECTION_NAMES=()

add_selection() {
    local raw=$1 name flag preset
    local -a names
    IFS=',' read -r -a names <<< "${raw}"
    for name in "${names[@]}"; do
        case "${name}" in
            all)           flag=""; preset="all"; name="all" ;;
            qwen) flag="--qwen"; preset="qwen3.8-fastq"; name="qwen" ;;
            qwen4|qwen4-35b-a3b)
                           flag="--qwen4"; preset="qwen4-35b-a3b"; name="qwen4" ;;
            inkling2)      flag="--inkling2"; preset="inkling2-mini"; name="inkling2" ;;
            nemochonk-nano)
                           flag="--nemochonk-nano"; preset="nemochonk-nano"; name="nemochonk-nano" ;;
            muse-glimmer)
                           flag="--muse-glimmer"; preset="muse-glimmer"; name="muse-glimmer" ;;
            "")            continue ;;
            *) echo "install: unknown model '${name}' (try --help)" >&2; exit 2 ;;
        esac
        if [[ -z "${flag}" ]]; then
            SELECTION_FLAGS=("--all")
            SELECTION_NAMES=("all")
            return 0
        fi
        SELECTION_FLAGS+=("${flag}")
        SELECTION_NAMES+=("${name}:${preset}")
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-only) DO_BUILD=0; shift ;;
        --build-only)  DO_MODELS=0; shift ;;
        --check)       CHECK=1; shift ;;
        --dest)        MODELS_DIR="${2:?--dest needs a directory}"; shift 2 ;;
        --jobs)        JOBS="${2:?--jobs needs a number}"; shift 2 ;;
        --model)       add_selection "${2:?--model needs a name}"; shift 2 ;;
        --models)      add_selection "${2:?--models needs a list}"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "install: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

if [[ ${#SELECTION_FLAGS[@]} -eq 0 ]]; then
    SELECTION_FLAGS=("--all")
    SELECTION_NAMES=("all")
fi

if [[ "${MODELS_DIR}" != /* ]]; then
    MODELS_DIR="${PWD}/${MODELS_DIR}"
fi

build() {
    command -v cmake >/dev/null 2>&1 || {
        echo "install: cmake is required (see README.md prerequisites)" >&2
        return 1
    }
    command -v ninja >/dev/null 2>&1 || {
        echo "install: ninja is required (see README.md prerequisites)" >&2
        return 1
    }
    command -v nvcc >/dev/null 2>&1 || {
        echo "install: nvcc (CUDA 13) is required; see README.md prerequisites" >&2
        return 1
    }
    echo "== configure ${BUILD_DIR}"
    cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=121a
    echo "== build infernix-serve"
    cmake --build "${BUILD_DIR}" --target infernix-serve -j "${JOBS}"
}

download_models() {
    if bash "${REPO_ROOT}/tools/download_models.sh" "${SELECTION_FLAGS[@]}" --check --dest "${MODELS_DIR}" >/dev/null 2>&1; then
        echo "== selected models already present in ${MODELS_DIR}"
        return 0
    fi
    command -v hf >/dev/null 2>&1 || {
        echo "install: the 'hf' CLI is required (python3 -m pip install huggingface_hub)" >&2
        return 1
    }
    bash "${REPO_ROOT}/tools/download_models.sh" "${SELECTION_FLAGS[@]}" --dest "${MODELS_DIR}"
}

verify() {
    local ok=0
    if [[ ! -x "${BINARY}" ]]; then
        echo "MISSING  ${BINARY} (run ./install.sh)" >&2
        ok=1
    fi
    bash "${REPO_ROOT}/tools/download_models.sh" "${SELECTION_FLAGS[@]}" --check --dest "${MODELS_DIR}" || ok=1
    return "${ok}"
}

start_hints() {
    local entry name preset prefix
    for entry in "${SELECTION_NAMES[@]}"; do
        if [[ "${entry}" == "all" ]]; then
            for preset in qwen3.8-fastq qwen4-35b-a3b inkling2-mini nemochonk-nano muse-glimmer; do
                print_start "${preset}"
            done
            continue
        fi
        name="${entry%%:*}"
        preset="${entry#*:}"
        print_start "${preset}"
    done
}

print_start() {
    local preset=$1 prefix=""
    if [[ "${MODELS_DIR}" != "${REPO_ROOT}/models" ]]; then
        prefix="MODELS_DIR=${MODELS_DIR} "
    fi
    echo "Start (${preset}): ${prefix}${REPO_ROOT}/presets/${preset}.sh"
}

if [[ "${CHECK}" -eq 1 ]]; then
    verify
    exit $?
fi

if [[ "${DO_BUILD}" -eq 1 ]]; then
    build
fi
if [[ "${DO_MODELS}" -eq 1 ]]; then
    download_models
fi

echo
status=0
if [[ "${DO_BUILD}" -eq 1 && ! -x "${BINARY}" ]]; then
    echo "ERROR: ${BINARY} was not produced" >&2
    status=1
fi
if [[ "${DO_MODELS}" -eq 1 ]]; then
    bash "${REPO_ROOT}/tools/download_models.sh" "${SELECTION_FLAGS[@]}" --check --dest "${MODELS_DIR}" || status=1
fi
if [[ "${status}" -ne 0 ]]; then
    exit "${status}"
fi
if [[ "${DO_BUILD}" -eq 1 && "${DO_MODELS}" -eq 0 ]]; then
    echo "Build complete: ${BINARY}"
elif [[ "${DO_BUILD}" -eq 0 && "${DO_MODELS}" -eq 1 ]]; then
    echo "Models ready in ${MODELS_DIR}"
else
    echo "Install complete."
    start_hints
fi
