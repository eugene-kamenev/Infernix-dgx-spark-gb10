# Launcher presets

Scripts that start `infernix-serve` directly, one per recipe in [`../recipes/`](../recipes/README.md),
with the Qwen3.8-Flash-Next **FastQ-RHT16** artifact (and Qwen4-35B-A3B and Inkling 2 Mini) on DGX
Spark GB10. They do not build and do not download anything: build `infernix-serve` first and place the
artifact where the defaults expect it (or set `MODEL`/`NGRAM`).

```bash
ninja -C build-native infernix-serve
./presets/qwen3.8-fastq-262k-1lane.sh
```

Every script accepts extra `infernix-serve` options after its name and passes them through:

```bash
PORT=8000 ./presets/qwen3.8-fastq-262k-4lane.sh --reasoning-effort medium
./presets/qwen3.8-fastq-exact.sh --greedy --host 0.0.0.0 --port 8000
```

| Script | Recipe | Use |
|---|---|---|
| `qwen3.8-fastq-262k-1lane.sh` | `qwen3.8-fastq-262k-1lane.toml` | one session at the full native 262,144-token window (fastest single stream) |
| `qwen3.8-fastq-1m-1lane.sh` | `qwen3.8-fastq-1m-1lane.toml` | one session at the YaRN-extended 1,048,576-token window |
| `qwen3.8-fastq-524k-2lane.sh` | `qwen3.8-fastq-524k-2lane.toml` | two sessions at the YaRN-extended 524,288-token window |
| `qwen3.8-fastq-262k-4lane-524k-pool.sh` | `qwen3.8-fastq-262k-4lane-524k-pool.toml` | four lanes at the native window sharing one 524K-token KV pool, general mixed serving |
| `qwen3.8-fastq-262k-4lane.sh` | `qwen3.8-fastq-262k-4lane.toml` | four sessions, each at the full native window |
| `qwen3.8-fastq-262k-8lane-nvfp4.sh` | `qwen3.8-fastq-262k-8lane-nvfp4.toml` | eight subagent sessions, NVFP4 KV |
| `qwen3.8-fastq-exact.sh` | `qwen3.8-fastq-exact.toml` | deterministic reference route: BF16 KV, no fast paths, no speculation |

The binary listens on `127.0.0.1:8080` by default. Set `HOST`/`PORT` (or pass `--host`/`--port`) to
change it. `_qwen3_8_common.sh` is the shared launcher and is not meant to be run on its own.

## Qwen3.8-Flash-Next abliterated (uncensored, Huihui)

The `qwen3.8-uncensored-*.sh` launchers run the Huihui-abliterated NVIDIA FP4-Local conversion
(`wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix`, three parts) with the same
recipes, serving profiles and shared n-gram volume as the FastQ launchers above:

| Script | Recipe | Use |
|---|---|---|
| `qwen3.8-uncensored-262k-1lane.sh` | `qwen3.8-fastq-262k-1lane.toml` | one session at the full native 262,144-token window |
| `qwen3.8-uncensored-1m-1lane.sh` | `qwen3.8-fastq-1m-1lane.toml` | one session at the YaRN-extended 1,048,576-token window |
| `qwen3.8-uncensored-524k-2lane.sh` | `qwen3.8-fastq-524k-2lane.toml` | two sessions at the YaRN-extended 524,288-token window |
| `qwen3.8-uncensored-262k-4lane-524k-pool.sh` | `qwen3.8-fastq-262k-4lane-524k-pool.toml` | four lanes at the native window sharing one 524K-token KV pool |
| `qwen3.8-uncensored-262k-4lane.sh` | `qwen3.8-fastq-262k-4lane.toml` | four sessions, each at the full native window |
| `qwen3.8-uncensored-262k-8lane-nvfp4.sh` | `qwen3.8-fastq-262k-8lane-nvfp4.toml` | eight subagent sessions, NVFP4 KV |
| `qwen3.8-uncensored-exact.sh` | `qwen3.8-fastq-exact.toml` | deterministic reference route: BF16 KV, no fast paths, no speculation |

Download it once with `./tools/download_models.sh --uncensored`. The artifact is the bit-exact NVIDIA
FP4-Local checkpoint with Huihui's abliteration (the card measures +0.21 % perplexity, KL 0.018 and
95.2 % top-1 agreement against the non-abliterated conversion). It has no guardrails: it answers
requests the aligned model declines, and its output is unfiltered. `MODEL`/`NGRAM` override the
defaults; the shared Qwen3.8 n-gram now lives in
`models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/`. The orcarouter uncensored
conversion or another drive can be selected with those overrides.

## Qwen4-35B-A3B (NVFP4 FastQ-RHT16)

The `qwen4-35b-a3b-*.sh` launchers run the NVFP4 FastQ-RHT16 artifact (one `.infernix` file plus its
own 20.5 GB n-gram volume) with the native 1,048,576-token context:

| Script | Recipe | Use |
|---|---|---|
| `qwen4-35b-a3b-262k-1lane.sh` | `qwen4-35b-a3b-262k-1lane.toml` | one session at 262,144 tokens, the artifact launcher's default window |
| `qwen4-35b-a3b-1m-1lane.sh` | `qwen4-35b-a3b-1m-1lane.toml` | one session at the full native 1,048,576-token window |
| `qwen4-35b-a3b-1m-2lane.sh` | `qwen4-35b-a3b-1m-2lane.toml` | two sessions at the full native 1,048,576-token window |
| `qwen4-35b-a3b-1m-4lane.sh` | `qwen4-35b-a3b-1m-4lane.toml` | four sessions at the full native 1,048,576-token window |
| `qwen4-35b-a3b-524k-2lane.sh` | `qwen4-35b-a3b-524k-2lane.toml` | two sessions at 524,288 tokens each |
| `qwen4-35b-a3b-262k-4lane-524k-pool.sh` | `qwen4-35b-a3b-262k-4lane-524k-pool.toml` | four lanes at 262,144 tokens sharing one 524K-token KV pool |
| `qwen4-35b-a3b-262k-8lane-524k-pool.sh` | `qwen4-35b-a3b-262k-8lane-524k-pool.toml` | eight lanes at 262,144 tokens sharing one 524K-token KV pool |
| `qwen4-35b-a3b-exact.sh` | `qwen4-35b-a3b-exact.toml` | deterministic reference route: BF16 KV, no fast paths, no speculation |

Download the target artifact with `./tools/download_models.sh --qwen4` and the default `DFlash2-IncoAI`
drafter with `hf download agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix --local-dir models/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix`.
All non-exact Qwen4 recipes enable `--vision`, `DFlash2-IncoAI` (`--lm-head-draft`), `expert-a4-activations`,
and `a8-activations`, keep the ~19 GiB n-gram table in RAM, use the chat template bundled in the artifact,
and default `reasoning-effort` to `high`. They share
[`_qwen4_35b_common.sh`](_qwen4_35b_common.sh), which resolves the artifact under
`models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/` and enables the GB10 decode + prefill optimizations by
default (all env-overridable; pinned off for `qwen4-35b-a3b-exact.sh`):
`INFERNIX_DRAFT_EXPERT_PRUNE=0.10`, `INFERNIX_ADAPTIVE_GAMMA=1`, `INFERNIX_TIERED_LM_HEAD=1`
(`--fast-path screened-lm-head`, `INFERNIX_TMP_SCREENED_VERIFY=0`), `INFERNIX_PREFILL_MOE_A4_TERMS=1`,
and `INFERNIX_PREFILL_NVFP4_A4_TERMS=1`. See [`../recipes/README.md`](../recipes/README.md) and
[`../docs/gb10/20261214-changelog.md`](../docs/gb10/20261214-changelog.md) for measured performance
comparisons and reproducible benchmark commands. Set `MODELS_DIR`, `MODEL_DIR`, `MODEL`, `NGRAM`, `BINARY`,
`HOST`, `PORT` to override.

## Inkling 2 Mini

| Script | Recipe | Use |
|---|---|---|
| `inkling2-mini-1m-4lane.sh` | `inkling2-mini-1m-4lane.toml` | four sessions at the full native 1,048,576-token window (~66 GiB KV) |
| `inkling2-mini-524k-8lane.sh` | `inkling2-mini-524k-8lane.toml` | eight sessions at 524,288 tokens (~66 GiB KV) |
| `inkling2-mini-1m-single.sh` | `inkling2-mini-1m-single.toml` | one session at 1,048,576 tokens (~16.5 GiB), leaving the rest of the memory free |

```bash
./tools/download_models.sh --inkling2
./presets/inkling2-mini-1m-single.sh
```

They share [`_inkling2_common.sh`](_inkling2_common.sh), which resolves the artifact and its DFlash2
drafter under `models/Inkling-2-Mini-Infernix/` and exports `INFERNIX_DRAFT_EXPERT_PRUNE=0.10`. Set
`MODEL_DIR`/`MODEL`/`DRAFT` to point elsewhere, or `BINARY`, `HOST`, `PORT`.

## NemoChonk-Nano-95B-A7B-Preview (NVFP4 / MXFP4)

| Script | Recipe | Use |
|---|---|---|
| `nemochonk-nano-fast.sh` | `nemochonk-nano-fastest.toml` (auto-falls back to `nemochonk-nano-mtp.toml`) | eight lanes at 262,144 max context sharing one dynamic 2,097,152-token VMM KV pool, `--vision` (Pixtral + Mistral3 `patch_merge`), 20,480-token prefill chunks, DFlash2 companion drafter when available (automatic MTP fallback when absent) |
| `nemochonk-nano-mtp.sh` | `nemochonk-nano-mtp.toml` | same 8-lane 262,144-token serving profile pinned to native adaptive MTP + SuffixAutomaton n-gram (no DFlash2 drafter; up to `260 t/s @ c=4`, `359 t/s @ c=8`, `96/100` with `0` safety warnings on full 69-scenario `tool-eval-bench`) |

```bash
./tools/download_models.sh --nemochonk-nano
hf download eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix --local-dir models/NemoChonk-Nano-95B-A7B-DFlash2-Infernix
HOST=0.0.0.0 PORT=8080 ./presets/nemochonk-nano-fast.sh
# Or native MTP only (no companion drafter required):
HOST=0.0.0.0 PORT=8080 ./presets/nemochonk-nano-mtp.sh
```

Resolves `models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix`
(and `models/NemoChonk-Nano-95B-A7B-DFlash2-Infernix/NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix`
when present) and exports the GB10 fast-path defaults (`INFERNIX_PREFILL_NVFP4_A4_TERMS=1`,
`INFERNIX_PREFILL_MOE_MASS_CAP=0.20`, `INFERNIX_DECODE_MOE_MASS_CAP=0.20`,
`INFERNIX_DRAFT_EXPERT_PRUNE=0.12`, `INFERNIX_DRAFT_LEAD_EXPERTS=6`, `INFERNIX_TIERED_LM_HEAD=1`,
`INFERNIX_DFLASH_DRAFT_SHORTLIST=65536`, `INFERNIX_MTP_MOE_TOPK=6`, `INFERNIX_MTP_MOE_MASS_CAP=0.28`,
`INFERNIX_MTP_DRAFT_SHORTLIST=65536`). Set `INFERNIX_DRAFT_EXPERT_PRUNE=0` for unpruned verify
(`96/100`), or also `INFERNIX_DECODE_MOE_MASS_CAP=0 INFERNIX_PREFILL_MOE_MASS_CAP=0` for full 10/10
routed experts (`98/100` on full `tool-eval-bench`), or set `MODELS_DIR`/`MODEL_DIR`/`MODEL`/`DRAFT_MODEL`/`RECIPE`/`BINARY`/`HOST`/`PORT` to override.

## Hy4.1 Flash

| Script | Recipe | Use |
|---|---|---|
| `hy4.1-flash-128k.sh` | `hy4.1-flash-128k.toml` | one request at a time at a 131,072-token window, three kept conversations, thinking off unless a request asks for it |

There is no artifact to download: [convert it](../docs/hy4_1-flash.md#convert) first. The script resolves
`models/Hy4.1-Flash-NVFP4-FP8-Infernix/Hy4.1-Flash-NVFP4-FP8-Infernix.infernix` and the Engram volume `<artifact>.ngram` beside it. A drafter at
`<artifact>.dfly` is used when it is there; `--spec off` leaves it out. Set
`MODELS_DIR`, `MODEL_DIR`, `MODEL`, `NGRAM`, `BINARY`, `HOST` or `PORT` to override.

## Environment

| Variable | Default |
|---|---|
| `MODELS_DIR` | `models/` (repository root) |
| `MODEL` | `${MODELS_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix` |
| `NGRAM` | `${MODELS_DIR}/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram` |
| `BINARY` | `build-native/apps/infernix-serve` |
| `HOST` | the binary's default (`127.0.0.1`) |
| `PORT` | the binary's default (`8080`) |
| `INFERNIX_DRAFT_EXPERT_PRUNE` | `0.10` (`0.0` for `qwen3.8-fastq-exact.sh`) |
| `EXPERT_TAIL_SKIP` | `0` (off; passed as `--expert-tail-skip` when non-zero) |

The `qwen3.8-uncensored-*.sh` launchers default `MODEL` to the Huihui artifact (part 1 of 3 under
`models/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix/`) and `NGRAM` to the shared volume;
the other variables and the `expert-a4-activations`/exact-route behavior of the recipes apply unchanged.

The launchers export `INFERNIX_DRAFT_EXPERT_PRUNE` (the repository's default draft-expert pruning on
GB10) and pin it to `0` for the qwen3.8-fastq-exact route, because the prune is a fast path that would
leave that route. The five fast recipes enable `expert-a4-activations` (the repository's FastQ-RHT16
default, which changes the output bits; validate with the quality gate for scored work);
`qwen3.8-fastq-exact` stays on 16-bit activations. `tools/run_server.sh fastq` resolves its paths from `/opt/etc/models` instead; if you use that
layout, set `MODEL=`/`NGRAM=` here.

The scripts change to the repository root before launching, so the recipes' repository-relative
`chat-template` path resolves regardless of where you run them from.
