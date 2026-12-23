# Model launchers

There is one launcher per downloadable model, and each launcher reads the matching TOML recipe in
[`../recipes/`](../recipes/README.md). The pattern follows
[Wallawalla47's Infernix repository](https://github.com/Wallawalla47/Infernix): the script selects the
artifact, its companion drafter and the published model settings, then runs `infernix-serve`.

| Download selection | Launcher | Recipe |
|---|---|---|
| `qwen38fn` | [`qwen38fn.sh`](qwen38fn.sh) | [`qwen38fn.toml`](../recipes/qwen38fn.toml) |
| `qwen4` | [`qwen4-35b-a3b.sh`](qwen4-35b-a3b.sh) | [`qwen4-35b-a3b.toml`](../recipes/qwen4-35b-a3b.toml) |
| `inkling2` | [`inkling2-mini.sh`](inkling2-mini.sh) | [`inkling2-mini.toml`](../recipes/inkling2-mini.toml) |
| `nemochonk-nano` | [`nemochonk-nano.sh`](nemochonk-nano.sh) | [`nemochonk-nano.toml`](../recipes/nemochonk-nano.toml) |
| `muse-glimmer` | [`muse-glimmer.sh`](muse-glimmer.sh) | [`muse-glimmer-1.5-30b.toml`](../recipes/muse-glimmer-1.5-30b.toml) |

`qwen38fn` is the download name for Qwen3.8-Flash-Next. Companion artifacts (the Qwen4 DSpine2 and
DFlash2-IncoAI drafters, its optional LoRA, the Inkling 2 Mini DFlash2 drafter and the shared Qwen3.8
n-gram volume) are selected by their target model's download and launcher.

Run `./install.sh --model NAME` to build and download one selection, then run its launcher. The
launchers expect `build-native/apps/infernix-serve` and the default `models/` tree. `MODELS_DIR=/data/models`
selects another root; `BINARY=/path/to/infernix-serve` selects another binary, and
`MODEL`, `NGRAM`, `DRAFT` and `RECIPE` override resolved files. Every launcher checks the binary,
artifact, companion files and recipe before starting, passes `--help` through to `infernix-serve`,
and forwards extra server options after its name.

```bash
./tools/download_models.sh --qwen38fn
./presets/qwen38fn.sh

# Qwen4-35B-A3B: 8 lanes, 262K context, 524K shared FP8 KV pool, DSpine2, --ban-cjk
./presets/qwen4-35b-a3b.sh

# Same, with the optional Multilingual-Fix lm_head LoRA (off by default)
QWEN4_LORA=1 ./presets/qwen4-35b-a3b.sh
QWEN4_LORA=/data/adapters/qwen4/peft QWEN4_LORA_SCALE=0.8 ./presets/qwen4-35b-a3b.sh

# DSpine2 alternative to the default DFlash2-IncoAI drafter (the artifact comes with --qwen4)
QWEN4_SPEC=dspine ./presets/qwen4-35b-a3b.sh

# NemoChonk-Nano-95B-A7B-Preview: 8 lanes, 262K context, 524K shared FP8 KV pool, vision, MTP + n-gram
./presets/nemochonk-nano.sh

# Muse Glimmer 1.5 30B: 4 lanes, 1M context, INT8 KV, DFlash2, vision
./presets/muse-glimmer.sh

# Inkling 2 Mini: Eugene's single window (1 lane, 1,048,576 tokens, INT8 KV, DFlash2)
./presets/inkling2-mini.sh
```

All presets listen on `127.0.0.1:8080` unless `HOST`/`PORT` or `--host`/`--port` are passed. The
Qwen4 preset's `QWEN4_LORA` is optional and off by default; `ban-cjk = true` stays in the recipe in
both modes (66,541 of 248,077 tokens excluded), so Chinese/Japanese/Korean output is impossible. With
a LoRA adapter on `lm_head` the preset drops `--fast-path screened-lm-head`; the runtime refuses that
combination. `QWEN4_SPEC` overrides the recipe's speculative backend.

## Benchmark evidence and limits

The numbers below were measured on this host with llama-benchy 0.4.0 against the
`v1.0.0-318-gb7a70514f-dirty` build on 2026-12-21: pp2048/tg128/depth 0, concurrency 1/2/4 (plus 8 for
Qwen4), two runs, server default temperature 1.0, `gpt2` tokenizer fallback. Decode throughput at
temperature 1.0 varies with the sampled drafts (run-to-run c1 means of 118.8–134.4 tok/s on the same
  Qwen4 config), so treat small differences as unresolved; see [`../recipes/README.md`](../recipes/README.md)
  for the full table and the earlier Qwen3.8 evidence.

- **Qwen3.8-Flash-Next (`qwen38fn`)**: keeps Eugene's 4-lane native-window profile with
  `decode-share = 0`; the recorded official-tokenizer llama-benchy A/B measured c1 89.7 / c2 101.7 /
  c4 146.8 generated tok/s. The artifact is not present in this checkout, so it was not re-run today.
- **Qwen4-35B-A3B**: DFlash2-IncoAI is the default drafter (direct auto T=1: c1 122.2, c2 163.3,
  c4 247.1, c8 **288.5 tg**; DSpine2 119.2/155.4/204.3/269.5), and it was faster in decode on all
  four practical test prompts. `QWEN4_SPEC=dspine` selects the DSpine2 artifact automatically for
  the accepted-length mode: Tencent's card reports mean accepted length 4.02 vs IncoAI 3.14; our
  full-block GB10 check measured 3.67 vs 3.05 at ~2K and 3.47 vs 3.38 at 32K. DSpine2's fixed
  multi-row width 4 + proposal cap measured c4 224.7 vs 209.5 tg and c8 **273.3 vs 250.0 tg**
  (+7.3% / +9.3% over the old D-Cut policy) when that drafter is selected; `QWEN4_DSPINE_CANDIDATES=256`
  is the opt-in accepted-length setting. The fast-path bundle plus
  `--fast-path hc-i8-residual --fast-path qsa-blk8-pool` raised prefill from about 6.1k to 6.9k tok/s.
- **NemoChonk-Nano**: the recipe now carries PR #32's latest sampling alignment; measured c1 3,421 pp /
  77.1 tg, c2 3,525 / 123.4, c4 3,542 / 168.2.
- **Muse Glimmer**: the calibrated MLP now runs its static A4 route at every width; CLI prefill on
  the 2,370-token prompt at `prefill-chunk = 512` measured **2.02k tok/s vs 1.03k** with the old
  A16 fallback (+~95%), and **2.23–2.25k** with the fused M2 MLP (+~11–12% over split-A4). The
  recipe keeps `prefill-chunk = 512` and decode was too noisy to claim. M2 fused-vs-split-A4 is
  not bit-signed (PPL 6.27646 vs 6.28103); the official A4 quality gate remains open.
- **Inkling 2 Mini**: no current llama-benchy result for the selected single-window configuration; the
  artifact is not present in this checkout. Its launch values are Eugene's validated recipe and are not
  claimed as a benchmark winner here.
