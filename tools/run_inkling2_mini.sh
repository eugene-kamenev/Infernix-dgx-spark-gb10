#!/usr/bin/env bash

set -euo pipefail

export INFERNIX_DRAFT_EXPERT_PRUNE=0.10
# Note ngram will work only 1 request, for this model does not support concurrency

./build-native/apps/infernix-serve \
    /opt/etc/models/Inkling-2-Mini-Infernix/Inkling-2-Mini-Infernix.infernix \
    --host 0.0.0.0 \
    --port 8000 \
    --prefill-chunk 4096 \
    --max-context 262144 \
    --kv-dtype int8 \
    --w4-weights \
    --spec dflash2 \
    --draft-model /opt/etc/models/Inkling-2-Mini-Infernix/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix \
    --draft-tokens auto \
    --spec-min-p 0.3 \
    --ngram-draft-tokens 7 \
    --ngram-min-match 4 \
    --reasoning-loop off \
    --preserve-thinking