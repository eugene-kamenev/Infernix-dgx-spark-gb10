# Infernix

A from-scratch C++20/CUDA single-GPU inference engine retuned for the **NVIDIA DGX Spark** (`NVIDIA GB10`, `sm_121a`, 128 GB unified LPDDR5X, 64-bit `aarch64`), based on [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer). The `sm_121a` build also admits Windows ARM64 hosts of the same GB10/N1X family (Linux `aarch64` is the validated reference).

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`), DFlash2 companion drafting (`--spec dflash2 --draft-model`), and n-gram copy drafting.
- **Muse Glimmer 1.5 30B**: Meta's NVFP4 vision-language model with its bundled DFlash2 drafter in one 19.3 GB artifact, served on DGX Spark at the native 1M-token window with INT8 KV, vision and 8 lanes (`./presets/muse-glimmer.sh`).
- **LoRA Adapters**: Runtime Hugging Face PEFT LoRA loading via `--lora <dir|adapter_model.safetensors>` with adjustable strength via `--lora-scale <float>` (supports `Qwen4ExpForCausalLM` `lm_head` adapters and Inkling 2).
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 6 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B (Dense8)** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) | `Dense8` (`21.8 GiB`), `--vision`, W4A16 two-term A4R experts, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B DFlash2** | `Qwen4ExpForCausalLM` (draft) | [eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix) | Companion DFlash2 draft artifact (`525 MiB`) for `Qwen4-35B-A3B` via `--spec dflash2 --draft-model`. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **NemoChonk-Nano-95B-A7B-Preview** | `NemoChonkForCausalLM` | [agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix](https://huggingface.co/agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix) | NVFP4 / MXFP4 MoE (`53.5 GiB`, 2 parts), `--vision` (Pixtral + Mistral3 `patch_merge`), FP8 KV & indexer (`PromptPv8`), FP16 GDP, MTP, DFlash2, SuffixAutomaton n-gram, native `1M` context (`./tools/download_models.sh --nemochonk-nano`). |
| **NemoChonk-Nano-95B-A7B DFlash2** | `NemoChonkForCausalLM` (draft) | [eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix](https://huggingface.co/eugene-kamenev/NemoChonk-Nano-95B-A7B-DFlash2-Infernix) | Companion 5-layer NVFP4+Q8 DFlash2 draft artifact (`752 MB`) for `NemoChonk-Nano-95B-A7B-Preview` via `--draft-model`; downloaded by `./tools/download_models.sh --nemochonk-nano`. |
| **Muse Glimmer 1.5 30B** | `MuseGlimmerForConditionalGeneration` | [wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix) | NVFP4 (`19.3 GiB`, one file with text, vision and DFlash2 drafter), `--vision`, `--kv-dtype int8`, `--spec dflash2 --draft-tokens auto`, native `1M` context (`./tools/download_models.sh --muse-glimmer`; preset `./presets/muse-glimmer.sh`). |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

## Quick Start

### Prerequisites

Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

### Build

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

Infernix is a DGX Spark / N1X (`sm_121a`) port: configure rejects other CUDA
architectures and non-aarch64 hosts. Linux `aarch64` is the validated platform;
Windows ARM64 is admitted as a build host for the same `sm_121a` GB10/N1X hardware.

#### Windows ARM64 (N1X-class)

Windows ARM64 uses the same `sm_121a` target and is not yet validated in the Linux reference
environment. It needs an ARM64 Visual Studio toolchain, CUDA 13, CMake/Ninja and a vcpkg
`arm64-windows` tree with FFmpeg, libjpeg-turbo, curl and zlib. `FindFFMPEG.cmake` reads
`VCPKG_ROOT` and `VCPKG_TARGET_TRIPLET`:

```powershell
$env:VCPKG_ROOT = 'C:\vcpkg'
$env:VCPKG_TARGET_TRIPLET = 'arm64-windows'
vcpkg install ffmpeg:arm64-windows libjpeg-turbo:arm64-windows curl:arm64-windows zlib:arm64-windows
cmake -B build-windows -G "Ninja Multi-Config" -DCMAKE_CUDA_ARCHITECTURES=121a -DBUILD_TESTING=OFF
cmake --build build-windows --config Release --parallel
```

The native PNG path, Win32 overlapped file I/O, DXGI memory budget and UTF-8 manifest are used
on that host. The ARM64 packaging helper is `packaging/windows/package_release.ps1`.

> [`Dockerfile`](Dockerfile) is untested; native host builds are recommended.

### Run

Start the server with any `.infernix` artifact:

```bash
./build-native/apps/infernix-serve /path/to/model.infernix \
  --chat-template tools/chat_templates/qwen3_8.jinja \
  --host 0.0.0.0 --port 8000
```

Or launch the `Qwen3.8-Flash-Next` (`FastQ-RHT16`) or `Qwen4-35B-A3B` (`FastQ-RHT16`, `Dense8`) preset via [`tools/run_qwen3.8_fn.sh`](tools/run_qwen3.8_fn.sh) or [`tools/run_qwen4_35b.sh`](tools/run_qwen4_35b.sh):

```bash
./tools/run_qwen3.8_fn.sh fastq
./tools/run_qwen4_35b.sh --variant dense8
SPEC_BACKEND=dflash2 ./tools/run_qwen4_35b.sh --variant dense8
```

See [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md) and [HTTP Serving](docs/serving.md) for concurrency queueing (`--pending-timeout-ms`, `--max-pending-requests`), PLE cache sizing (`--ngram-cache-mib`), and `INFERNIX_DRAFT_EXPERT_PRUNE`.

### Serving Recipes & Launch Presets

Ready-to-use server configurations live in [`recipes/`](recipes/README.md): one TOML file read by
`infernix-serve --config` for each supported model, paired with one launcher in
[`presets/`](presets/README.md). Each recipe fixes the KV dtype, expert activation policy, context
window, lane count, prefill chunk, n-gram cache, and speculation profile; the launchers select the
matching artifact and companion files:

```bash
ninja -C build-native infernix-serve

# Qwen4-35B-A3B (FastQ-RHT16): 4 lanes at the native 1M window, INT8 KV auto pool, DFlash2-IncoAI, --ban-cjk
./tools/download_models.sh --qwen4
./presets/qwen4-35b-a3b.sh

# Qwen3.8-Flash-Next (FastQ-RHT16): 8 lanes at native 262K, 2M NVFP4 KV pool, DFlash2
./tools/download_models.sh --qwen
./presets/qwen3.8-fastq.sh

# Inkling 2 Mini: 4 lanes at the native 1M window, 4M INT8 KV pool, DFlash2, vision
./tools/download_models.sh --inkling2
./presets/inkling2-mini.sh

# NemoChonk-Nano-95B-A7B-Preview (NVFP4/MXFP4) + DFlash2 drafter: 4 lanes at the native 1M context
./tools/download_models.sh --nemochonk-nano
HOST=0.0.0.0 PORT=8080 ./presets/nemochonk-nano.sh
# Upstream 8-lane 262K fast/MTP launchers are also preserved:
HOST=0.0.0.0 PORT=8080 ./presets/nemochonk-nano-fast.sh
HOST=0.0.0.0 PORT=8080 ./presets/nemochonk-nano-mtp.sh

# Muse Glimmer 1.5 30B (NVFP4): 8 lanes at the native 1M-token window, INT8 KV, DFlash2 and vision
./tools/download_models.sh --muse-glimmer
./presets/muse-glimmer.sh
```

The presets resolve artifacts from `<repo>/models` by default. To serve from a shared model
directory, set `MODELS_DIR`, or point `MODEL` and `NGRAM` at the artifact and n-gram volume
directly:

```bash
MODELS_DIR=/opt/etc/models ./presets/qwen4-35b-a3b.sh
```

Recipes can also be invoked without a preset. The artifact and n-gram volume always go on the
command line; the TOML keys are the long option names without the leading `--`:

```bash
INFERNIX_EXPERTS_ON_GPU=1 \
./build-native/apps/infernix-serve /path/to/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b.toml
```

Command-line options override the recipe file, but a flag set in the file cannot be turned off
from the command line. Add `--plan` to print the resolved startup memory plan (weights, KV pool,
workspace) before any weights load — useful for multi-lane plans near the unified-memory limit.

### LoRA Adapters (`Qwen4-35B-A3B` Multilingual Fix)

Infernix supports loading a single Hugging Face PEFT LoRA adapter at startup via `--lora` and scaling its strength with `--lora-scale` (default `1.0`).

For `Qwen4-35B-A3B`, the [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) adapter (`lm_head`, rank 29, 16 MiB VRAM) eliminates Simplified Chinese Hanzi leakage in non-Chinese languages (such as Thai, Korean, Japanese, and European languages) and works alongside DFlash2 speculative decoding without decode slowdown. Pass the `peft/` folder (containing `adapter_config.json` and `adapter_model.safetensors`, not the `.gguf` file):

```bash
./build-native/apps/infernix /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix \
  --spec dflash2 --draft-model /path/to/Qwen4-35B-A3B-DFlash2-Infernix.infernix \
  --draft-tokens auto \
  --lora /path/to/Qwen4-35B-A3B-Multilingual-LORA \
  --lora-scale 0.8 \
  --prompt "..."
```

> **Tip:** `--lora-scale 0.8` was measured as the lowest scale that eliminates Simplified Chinese Hanzi leakage on multilingual prompts while minimizing logit perturbation relative to the unadapted base model. Both `infernix` and `infernix-serve` accept `--lora` and `--lora-scale`.

## Performance Snapshot (`NVIDIA GB10`)

Measured on `Qwen3.8-Flash-Next` (`FastQ-RHT16`, `int8` KV cache, `68.8 GiB` GPU weights, `~14–16s` startup):

| Benchmark | Result |
|---|---|
| **`llama-benchy` (`pp2048 tg128 @ d0`, `c1 / c2 / c4`)** | `107.2` / `155.1` / `220.0 tok/s` |
| **Greedy decode (`c1`, real prompts, MTP)** | `101.6–122.5 tok/s` (`76.9–82.0%` acceptance) |
| **`262K` NIAH Gate (`2048` needles)** | **PASS (`2048/2048`)** at `163.4–365.6 tok/s` |
| **`tool-eval-bench` (`HC4-W4Dense`)** | **99 / 100** (`68` passed, `0` partial, `1` failed) |

## Documentation

> **Note:** Documentation for the DGX Spark build is in progress. Join the [Discord channel](https://discord.gg/4c5ZJ8rjtw) with any questions.

**User Guides**
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Serving Recipes](recipes/README.md)
- [Launch Presets](presets/README.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Muse Glimmer 1.5 30B Guide](docs/muse-glimmer.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [GB10 Optimization Roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
