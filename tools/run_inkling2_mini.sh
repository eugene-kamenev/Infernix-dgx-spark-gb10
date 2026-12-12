#!/usr/bin/env bash
#
# run_inkling2_mini.sh
#
# Starts infernix-serve for Inkling 2 Mini on DGX Spark GB10.
#
# Options:
#   --dry   Enable DRY repetition penalty defaults
#           (--dry-multiplier 0.8 --dry-allowed-length 3 --dry-penalty-last-n 64)
#   -h, --help
#           Show this help message and exit
#

set -euo pipefail

DRY="${DRY:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry)
            DRY=1
            shift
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

# DRY is off unless --dry (or DRY=1) is set: the server default dry-multiplier is 0.
DRY_ARGS=()
if [[ "${DRY}" == "1" ]]; then
    DRY_ARGS=(--dry-multiplier 0.8 --dry-allowed-length 3 --dry-penalty-last-n 64)
fi

export INFERNIX_DRAFT_EXPERT_PRUNE=0.10
# Note ngram will work only 1 request, for this model does not support concurrency

./build-native/apps/infernix-serve \
    "${DRY_ARGS[@]}" \
    /opt/etc/models/Inkling-2-Mini-Infernix/Inkling-2-Mini-Infernix.infernix \
    --host 0.0.0.0 \
    --port 8000 \
    --vision \
    --prefill-chunk 4096 \
    --max-context 262144 \
    --kv-dtype int8 \
    --w4-weights \
    --spec dflash2 \
    --draft-model /opt/etc/models/Inkling-2-Mini-Infernix/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix \
    --draft-tokens auto \
    --default-max-tokens 32000 \
    --ngram-draft-tokens 7 \
    --ngram-min-match 4 \
    --reasoning-loop off \
    --model-id inkling2-mini \
    --preserve-thinking
