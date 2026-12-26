# Installation and model downloads (DGX Spark GB10)

This guide covers the one-command build, the model downloader, verification, and the launch preset
for each locally served model. Infernix targets a native NVIDIA DGX Spark GB10 host (`sm_121a`,
aarch64, CUDA 13) with 128 GiB unified LPDDR5X.

## Prerequisites

- Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3, CMake, and Ninja.
- `hf` (the Hugging Face CLI) for downloads: `python3 -m pip install huggingface_hub`.
- The system libraries listed in the [project README](../README.md#prerequisites).

If you only build the server, the [README build steps](../README.md#build) are enough. `install.sh`
checks for `cmake`, `ninja`, and `nvcc` before configuring `build-native`.

## One-command install

```bash
./install.sh                         # build infernix-serve and download every model into models/
./install.sh --model qwen4           # build + download one selection
./install.sh --models nemochonk-nano,muse-glimmer
./install.sh --build-only            # build infernix-serve only
./install.sh --models-only           # download/verify only (no build)
./install.sh --check --model qwen4   # verify the binary and selected artifacts, then exit
./install.sh --dest /data/models --jobs 16
```

Model selections for `--model` / `--models` (comma-separated or repeated):

| Selection | Downloads | Launch preset |
|---|---|---|
| `all` | every model below (default; the full set is about 246 GB) | all presets below |
| `qwen` | Qwen3.8-Flash-Next FastQ-RHT16 (3 shards) + shared n-gram volume + DFlash2 drafter | `presets/qwen3.8-fastq.sh` |
| `qwen4` | Qwen4-35B-A3B FastQ-RHT16 + n-gram volume + DFlash2-IncoAI, DSpine2, Multilingual-Fix LoRA (`peft/`) | `presets/qwen4-35b-a3b.sh` |
| `inkling2` | Inkling 2 Mini + DFlash2 drafter | `presets/inkling2-mini.sh` |
| `nemochonk-nano` | NemoChonk-Nano-95B-A7B-Preview NVFP4 (2 shards) + DFlash2 drafter | `presets/nemochonk-nano.sh` |
| `muse-glimmer` | Muse Glimmer 1.5 30B NVFP4 (text + vision + DFlash2 in one file) | `presets/muse-glimmer.sh` |

`qwen` is the download selection for Qwen3.8-Flash-Next. The build configures `build-native` with
`-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a` and builds the `infernix-serve` target.
The model download is public; set `HF_TOKEN` only for a private mirror. `HF_HUB_DISABLE_XET` defaults to
`1` so transfers use plain HTTPS; export `HF_HUB_DISABLE_XET=0` to use xet when it is reliable on your
link.

`--dest DIR` sets the model root (it is also accepted as `MODELS_DIR=DIR ./install.sh`). If a file is
already present with the expected size, `--check` reports it as `OK`; `hf` resumes an interrupted
download and skips complete files.

## Downloading without building

Use [`tools/download_models.sh`](../tools/download_models.sh) directly when the server is already
built:

```bash
./tools/download_models.sh --qwen             # one model selection
./tools/download_models.sh --qwen4
./tools/download_models.sh --muse-glimmer --nemochonk-nano
./tools/download_models.sh --qwen4 --check    # verify names and sizes only
DEST=/data/models ./tools/download_models.sh  # all models into another root
```

The repositories and default destinations under `models/`:

| Model | Hugging Face repository | Local path | Size |
|---|---|---|---|
| Qwen3.8-Flash-Next FastQ-RHT16 | `eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ` | `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/` | 3 shards, 75.16 GB + 29.13 GB n-gram |
| Qwen3.8 DFlash2 drafter | `wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix` | `Qwen3.8-Flash-Next-DFlash2-Infernix/` | 776.1 MB |
| Qwen4-35B-A3B FastQ-RHT16 | `eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix` | `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/` | 22.83 GB + 20.48 GB n-gram |
| Qwen4 DFlash2-IncoAI (default drafter) | `agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix` | `Qwen4-35B-A3B-Dflash2-IncoAI-Infernix/` | 549.5 MB |
| Qwen4 DSpine2 (alternative drafter) | `wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix` | `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix/` | 388.9 MB |
| Qwen4 Multilingual-Fix LoRA | `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` | `Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft/` | 18.5 MB |
| Inkling 2 Mini | `wallawalla47/Inkling-2-Mini-Infernix` | `Inkling-2-Mini-Infernix/` | 20.29 GB + 515.1 MB drafter |
| NemoChonk-Nano-95B-A7B-Preview | `agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix` | `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix/` | 2 shards, 57.44 GB |
| NemoChonk-Nano DFlash2 | `eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix` | `NemoChonk-Nano-95B-A7B-DFlash2-Infernix/` | 752.3 MB |
| Muse Glimmer 1.5 30B | `wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix` | `Muse-Glimmer-1.5-30B-NVFP4-Infernix/` | 19.30 GB |

The Muse Glimmer download also contains its `config.json`, `README.md`, `LICENSE`, `NOTICE`, and
`USAGE_POLICY.md`. The Qwen4 selection downloads only the two adapter files from the LoRA repository
(`peft/adapter_config.json` and `peft/adapter_model.safetensors`).

## Launching the presets

Each locally served model has one launcher in [`presets/`](../presets/README.md), and each launcher
reads the matching TOML recipe in [`recipes/`](../recipes/README.md). Download everything once, then:

```bash
# Qwen3.8-Flash-Next: 8 lanes at native 262K, 2M NVFP4 KV pool, DFlash2 + 31-token n-gram, A8
./presets/qwen3.8-fastq.sh

# Qwen4-35B-A3B: 4 lanes, native 1M context, INT8 KV auto pool, DFlash2-IncoAI, --ban-cjk
./presets/qwen4-35b-a3b.sh

# Optional Multilingual-Fix lm_head LoRA, off by default:
QWEN4_LORA=1 ./presets/qwen4-35b-a3b.sh
QWEN4_LORA=/path/to/peft QWEN4_LORA_SCALE=0.8 ./presets/qwen4-35b-a3b.sh

# DSpine2 alternative to the default DFlash2-IncoAI drafter:
QWEN4_SPEC=dspine ./presets/qwen4-35b-a3b.sh

# Muse Glimmer 1.5 30B: 8 lanes, 1M context, INT8 KV, DFlash2, vision
./presets/muse-glimmer.sh

# NemoChonk-Nano-95B-A7B-Preview: 4 lanes, native 1M context, DFlash2 drafter, vision, MTP + n-gram
./presets/nemochonk-nano.sh

# Inkling 2 Mini: 4 lanes at the native 1M tokens (4,194,304-token INT8 pool), DFlash2, vision
./presets/inkling2-mini.sh
```

All presets listen on `127.0.0.1:8080` unless `HOST`/`PORT` or `--host`/`--port` are passed. Set
`MODELS_DIR=/data/models` (or per-preset `MODEL`, `NGRAM`, `DRAFT` overrides) to serve artifacts from
another root. Extra `infernix-serve` arguments after the preset name are passed through; for example
`./presets/muse-glimmer.sh --plan`. See [`presets/README.md`](../presets/README.md) for the measured
llama-benchy results and current limitations (the DSpine2 vs DFlash2-IncoAI Qwen4 tradeoff).
