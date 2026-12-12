#!/usr/bin/env bash
# Uncensored Qwen3.8-Flash-Next (Huihui abliterated FP4-Local): the 262k-4lane-524k-pool profile.
# Reuses the FastQ recipe of the same profile; MODEL defaults to the Huihui artifact (part 1 of 3) and
# NGRAM to the shared NVIDIA FP4-Local n-gram volume. Override MODEL/NGRAM to point elsewhere (the
# orcarouter uncensored conversion, another drive, ...).
set -euo pipefail
_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL="${MODEL:-${_presets_dir}/../models/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00001-of-00003.infernix}"
export NGRAM="${NGRAM:-${_presets_dir}/../models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram}"
exec "${_presets_dir}/_qwen3_8_common.sh" "qwen3.8-fastq-262k-4lane-524k-pool" "$@"
