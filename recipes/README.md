# Recipe configurations

Each supported model has one TOML recipe and one launcher in [`../presets/`](../presets/README.md).
The artifact path and n-gram volume stay on the command line; TOML keys are the long option names
without the leading `--`. Build `infernix-serve`, download the model, then use its launcher; the
launchers accept extra server options and `MODELS_DIR`/`MODEL`/`NGRAM`/`DRAFT`/`RECIPE`/`BINARY`
overrides.

| Recipe | Model | Download selection | Launcher |
|---|---|---|---|
| `qwen3.8-fastq.toml` | Qwen3.8-Flash-Next FastQ-RHT16 | `--qwen` | `presets/qwen3.8-fastq.sh` |
| `qwen4-35b-a3b.toml` | Qwen4-35B-A3B NVFP4 FastQ-RHT16 | `--qwen4` | `presets/qwen4-35b-a3b.sh` |
| `inkling2-mini.toml` | Inkling 2 Mini | `--inkling2` | `presets/inkling2-mini.sh` |
| `nemochonk-nano.toml` | NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 | `--nemochonk-nano` | `presets/nemochonk-nano.sh` |
| `muse-glimmer-1.5-30b.toml` | Muse Glimmer 1.5 30B NVFP4 | `--muse-glimmer` | `presets/muse-glimmer.sh` |
| `nemochonk-nano-fastest.toml` | NemoChonk-Nano-95B-A7B-Preview (upstream 8-lane 262K DFlash2) | `--nemochonk-nano` | `presets/nemochonk-nano-fast.sh` |
| `nemochonk-nano-mtp.toml` | NemoChonk-Nano-95B-A7B-Preview (upstream 8-lane 262K MTP) | `--nemochonk-nano` | `presets/nemochonk-nano-mtp.sh` |
| `nemochonk-nano-5090.toml` | NemoChonk-Nano-95B-A7B-Preview (RTX 5090 host expert offload) | `--nemochonk-nano` | manual `--config` |

## Selected profiles

- **Qwen3.8-Flash-Next (`qwen3.8-fastq.toml`)**: eight lanes at the full native 262,144-token
  window (2,097,152 tokens resident), with a 2M NVFP4 KV pool, DFlash2 drafting, 31-token n-gram
  proposals, A4 routed experts, A8 activations, 12,288-token prefill chunks and a 2 GiB n-gram
  cache. NVFP4 KV is required at this size and changes output bits; validate with the quality gate
  before scored work. The earlier four-lane FP8 measurements (3.48k tok/s pp2k, 4.06k pp16k,
  decode c1 93.0–111.1, c2 146.8, c4 204.3 tok/s) are for that smaller profile. The target
  artifact is `eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ`; `--qwen` also
  fetches the matching DFlash2 drafter.
- **Qwen4-35B-A3B (`qwen4-35b-a3b.toml`)**: four lanes at the model's native 1,048,576-token window
  (2^20, no YaRN) with an INT8 KV pool sized to max-context x max-concurrency, DFlash2-IncoAI drafting with `lm-head-draft`, 63-token n-gram proposals, A4 routed
  experts, A8 activations, 4,096-token prefill chunks, vision and `content-guard = "stop"`.
  `ban-cjk = true` keeps CJK, kana, hangul and fullwidth tokens out of the Qwen4 sampler. The
  measured best `llama-benchy` profile recorded 158.4/236.8/335.2 decode tok/s at c1/c2/c4
  (2026-12-15, T=0, pp2k/tg128 @ d0). `QWEN4_SPEC=dspine` selects the downloaded DSpine2 drafter
  for its accepted-length policy; the optional Multilingual-Fix `lm_head` LoRA is off unless
  `QWEN4_LORA=1` (or a PEFT path) is set, and the launcher drops `--fast-path screened-lm-head`
  when that adapter is active.
- **Inkling 2 Mini (`inkling2-mini.toml`)**: four lanes at the model's native 1,048,576-token window
  (4,194,304-token INT8 KV pool; six or eight full 1M lanes do not fit in UMA),
  W4 weights, vision, the DFlash2 drafter, n-gram copy drafts 7/4, reasoning loop off and thinking
  preserved. No current `llama-benchy` result exists for this artifact in this checkout; this is
  the validated configuration and is not claimed as a measured throughput winner.
- **NemoChonk-Nano-95B-A7B-Preview (`nemochonk-nano.toml`)**: four lanes at the model's native
  1,048,576 max context sharing one dynamic CUDA VMM physical KV pool (`kv-capacity = "auto"`:
  main FP8 DSA KV, optional MTP KV when DFlash2 is inactive, and DFlash2 full-attention layer 4 KV
  draw from one 2 MiB-granularity pool; fixed GDP state, FP8 scales, indexer `cached_idx`, and
  DFlash2 cyclic sliding-window rings remain statically resident for CUDA Graph pointer stability;
  the device prefix cache is bounded separately by `INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB`, default
  `8192` MiB), 20,480-token prefill chunks, Pixtral + Mistral3 `patch_merge` vision, FP16 GDP state,
  FP8 KV and indexer, DFlash2 companion drafter (32K 3-bit hot drafter index, exact target screen)
  + SuffixAutomaton n-gram, official Mistral 5 sampling (`temperature = 1.0`, `top-p = 1.0`,
  `min-p = 0.005`), `reasoning-loop = "conclude"`, and thinking answer room enabled.
  `--nemochonk-nano` downloads the target and the `NemoChonk-Nano-95B-A7B-DFlash2-Infernix`
  companion; the launcher uses the DFlash2 profile when the companion is present, falls back to MTP
  when it is absent, and accepts explicit `--spec off`/`--spec mtp`/`--spec dflash2` overrides.
- **Muse Glimmer 1.5 30B (`muse-glimmer-1.5-30b.toml`)**: eight lanes at the native 1,048,576-token
  context, INT8 KV, vision (images and video) and the bundled DFlash2 drafter with automatic draft
  length. CLI prefill on the 2,370-token prompt at `prefill-chunk = 512` measured about 2.02k tok/s
  with the A4 fast path versus 1.03k with the old A16 fallback; the artifact card's sampling stays
  the default.

The artifact and n-gram paths in the recipes are resolved by the launchers under `models/`; a direct
invocation passes them explicitly:

```bash
./build-native/apps/infernix-serve \
  models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume \
  models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b.toml
```
