#!/usr/bin/env bash
# Download the Infernix model artifacts this fork serves into models/ (or --dest).
#
#   ./tools/download_models.sh                      # every model below
#   ./tools/download_models.sh --qwen38fn           # Qwen3.8-Flash-Next FastQ-RHT16 + n-gram volume
#   ./tools/download_models.sh --qwen4              # Qwen4-35B-A3B FastQ-RHT16 + n-gram, DFlash2-IncoAI, DSpine2 and the optional LoRA
#   ./tools/download_models.sh --inkling2           # Inkling 2 Mini + DFlash2 drafter
#   ./tools/download_models.sh --nemochonk-nano     # NemoChonk-Nano-95B-A7B-Preview NVFP4 (2 shards)
#   ./tools/download_models.sh --muse-glimmer       # Muse Glimmer 1.5 30B NVFP4 (text, vision, DFlash2 in one file)
#   ./tools/download_models.sh --all                # every model below
#   ./tools/download_models.sh --check              # verify names and sizes only; download nothing
#   ./tools/download_models.sh --qwen38fn --dest /data/models
#
# Environment:
#   DEST              destination directory (default: <repo>/models)
#   HF_HUB_DISABLE_XET=1   use plain HTTPS (set 0 for xet)
#   HF_TOKEN          forwarded to `hf` for a gated/private copy
#
# The repositories are public; `hf` resumes an interrupted file and skips complete ones.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DEST:-${REPO_ROOT}/models}"
WANT_QWEN38FN=0
WANT_QWEN4=0
WANT_INKLING2=0
WANT_NEMOCHONK_NANO=0
WANT_MUSE_GLIMMER=0
SELECTED=0
CHECK=0

usage() { awk 'NR>1 { if ($0 ~ /^#/) { sub(/^# ?/, ""); print } else exit }' "$0"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qwen38fn)               WANT_QWEN38FN=1; SELECTED=1; shift ;;
        --qwen4)                  WANT_QWEN4=1; SELECTED=1; shift ;;
        --inkling2)               WANT_INKLING2=1; SELECTED=1; shift ;;
        --nemochonk-nano)         WANT_NEMOCHONK_NANO=1; SELECTED=1; shift ;;
        --muse-glimmer)           WANT_MUSE_GLIMMER=1; SELECTED=1; shift ;;
        --all)                    WANT_QWEN38FN=1; WANT_QWEN4=1
                                  WANT_INKLING2=1; WANT_NEMOCHONK_NANO=1; WANT_MUSE_GLIMMER=1; SELECTED=1; shift ;;
        --check)                  CHECK=1; shift ;;
        --dest)                   DEST="${2:?--dest needs a directory}"; shift 2 ;;
        -h|--help)                usage; exit 0 ;;
        *) echo "download_models: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

if [[ "${SELECTED}" -eq 0 ]]; then
    WANT_QWEN38FN=1; WANT_QWEN4=1
    WANT_INKLING2=1; WANT_NEMOCHONK_NANO=1; WANT_MUSE_GLIMMER=1
fi

QWEN_REPO="eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ"
QWEN4_REPO="eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
INKLING_REPO="wallawalla47/Inkling-2-Mini-Infernix"
NEMOCHONK_NANO_REPO="agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix"
MUSE_GLIMMER_REPO="wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix"
QWEN4_DRAFT_REPO="agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix"
QWEN4_DSPINE2_REPO="wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix"
QWEN4_LORA_REPO="LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA"

QWEN_DIR="${DEST}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix"
QWEN4_DIR="${DEST}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
INKLING_DIR="${DEST}/Inkling-2-Mini-Infernix"
NEMOCHONK_NANO_DIR="${DEST}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix"
MUSE_GLIMMER_DIR="${DEST}/Muse-Glimmer-1.5-30B-NVFP4-Infernix"
QWEN4_DRAFT_DIR="${DEST}/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix"
QWEN4_DSPINE2_DIR="${DEST}/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix"
QWEN4_LORA_DIR="${DEST}/Qwen4-35B-A3B-Multilingual-Fix-LoRA"

check_file() { # path expected-bytes label
    local path=$1 expected=$2 label=$3
    if [[ ! -f "$path" ]]; then
        echo "MISSING  $label ($path)" >&2
        return 1
    fi
    local got
    got=$(stat -c%s "$path")
    if [[ -n "$expected" && "$got" -ne "$expected" ]]; then
        echo "SIZE     $label: $got bytes, expected $expected" >&2
        return 1
    fi
    printf 'OK       %-55s %s bytes\n' "$label" "$got"
}

check_qwen38fn() {
    local ok=0
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix" 32000000000 "Qwen3.8 FastQ-RHT16 shard 0" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.part-0001" 32000000000 "Qwen3.8 FastQ-RHT16 shard 1" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.part-0002" 11161672960 "Qwen3.8 FastQ-RHT16 shard 2" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.conversion.json" 856337 "Qwen3.8 FastQ-RHT16 conversion report" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" 29127258112 "Qwen3.8 n-gram volume (shared)" || ok=1
    return $ok
}

check_qwen4() {
    local ok=0
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix" 22827107584 "Qwen4-35B-A3B target artifact" || ok=1
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram" 20480462848 "Qwen4-35B-A3B n-gram volume" || ok=1
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix.conversion.json" 645576 "Qwen4-35B-A3B conversion report" || ok=1
    check_file "$QWEN4_DRAFT_DIR/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix" 549501440 "Qwen4 DFlash2-IncoAI drafter" || ok=1
    check_file "$QWEN4_DSPINE2_DIR/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix" 388878852 "Qwen4 DSpine2 drafter" || ok=1
    check_file "$QWEN4_LORA_DIR/peft/adapter_config.json" 364 "Qwen4 Multilingual-Fix LoRA config" || ok=1
    check_file "$QWEN4_LORA_DIR/peft/adapter_model.safetensors" 18527454 "Qwen4 Multilingual-Fix LoRA weights" || ok=1
    return $ok
}

check_inkling2() {
    local ok=0
    check_file "$INKLING_DIR/Inkling-2-Mini-Infernix.infernix" 20287047912 "Inkling 2 Mini" || ok=1
    check_file "$INKLING_DIR/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix" 515118080 "Inkling 2 Mini DFlash2 drafter" || ok=1
    return $ok
}

check_nemochonk_nano() {
    local ok=0
    check_file "$NEMOCHONK_NANO_DIR/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix" 32000000000 "NemoChonk-Nano shard 0" || ok=1
    check_file "$NEMOCHONK_NANO_DIR/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix.part-0001" 25439320320 "NemoChonk-Nano shard 1" || ok=1
    check_file "$NEMOCHONK_NANO_DIR/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix.conversion.json" 17218341 "NemoChonk-Nano conversion report" || ok=1
    return $ok
}

check_muse_glimmer() {
    local ok=0
    check_file "$MUSE_GLIMMER_DIR/Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix" 19300036868 "Muse Glimmer 1.5 30B artifact" || ok=1
    return $ok
}

run_checks() {
    local status=0
    if [[ $WANT_QWEN38FN -eq 1 ]]; then check_qwen38fn || status=1; fi
    if [[ $WANT_QWEN4 -eq 1 ]]; then check_qwen4 || status=1; fi
    if [[ $WANT_INKLING2 -eq 1 ]]; then check_inkling2 || status=1; fi
    if [[ $WANT_NEMOCHONK_NANO -eq 1 ]]; then check_nemochonk_nano || status=1; fi
    if [[ $WANT_MUSE_GLIMMER -eq 1 ]]; then check_muse_glimmer || status=1; fi
    return $status
}

if [[ $CHECK -eq 1 ]]; then
    run_checks
    exit $?
fi

command -v hf >/dev/null 2>&1 || {
    echo "download_models: the 'hf' CLI is required (python3 -m pip install huggingface_hub)" >&2
    exit 1
}
mkdir -p "$DEST"

ensure_ngram() {
    [[ -f "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" ]] && return 0
    mkdir -p "$QWEN_DIR"
    echo "== shared n-gram volume -> $QWEN_DIR"
    hf download "$QWEN_REPO" Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram --local-dir "$QWEN_DIR"
}

download() { # repo dir label
    local repo=$1 dir=$2 label=$3
    echo "== $label: $repo -> $dir"
    hf download "$repo" --local-dir "$dir"
}

if [[ $WANT_QWEN38FN -eq 1 ]]; then
    download "$QWEN_REPO" "$QWEN_DIR" "Qwen3.8-Flash-Next FastQ-RHT16"
    ensure_ngram
fi
if [[ $WANT_QWEN4 -eq 1 ]]; then
    download "$QWEN4_REPO" "$QWEN4_DIR" "Qwen4-35B-A3B FastQ-RHT16"
    download "$QWEN4_DRAFT_REPO" "$QWEN4_DRAFT_DIR" "Qwen4 DFlash2-IncoAI"
    download "$QWEN4_DSPINE2_REPO" "$QWEN4_DSPINE2_DIR" "Qwen4 DSpine2"
    mkdir -p "$QWEN4_LORA_DIR"
    echo "== Qwen4 Multilingual-Fix LoRA: $QWEN4_LORA_REPO -> $QWEN4_LORA_DIR"
    hf download "$QWEN4_LORA_REPO" peft/adapter_config.json peft/adapter_model.safetensors --local-dir "$QWEN4_LORA_DIR"
fi
if [[ $WANT_INKLING2 -eq 1 ]]; then
    download "$INKLING_REPO" "$INKLING_DIR" "Inkling 2 Mini"
fi
if [[ $WANT_NEMOCHONK_NANO -eq 1 ]]; then
    download "$NEMOCHONK_NANO_REPO" "$NEMOCHONK_NANO_DIR" "NemoChonk-Nano-95B-A7B-Preview"
fi
if [[ $WANT_MUSE_GLIMMER -eq 1 ]]; then
    download "$MUSE_GLIMMER_REPO" "$MUSE_GLIMMER_DIR" "Muse Glimmer 1.5 30B"
fi

echo
run_checks
