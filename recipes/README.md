# Model recipes and launchers

Each served model has one TOML recipe in this directory and one launcher in
[`presets/`](../presets/README.md). The launchers follow the direct-command pattern used by
[Wallawalla47's Infernix repository](https://github.com/Wallawalla47/Infernix): they select the matching
artifact, companion drafter and published model settings, then run `infernix-serve`. Server options can
still be appended on the command line. Model directories default to `models/`; set `MODELS_DIR` or
override `MODEL`, `NGRAM`, `DRAFT` and `RECIPE` for another location.

| File | Model | Download selection | Launcher |
|---|---|---|---|
| `qwen38fn.toml` | Qwen3.8-Flash-Next FastQ-RHT16 | `qwen38fn` | `presets/qwen38fn.sh` |
| `qwen4-35b-a3b.toml` | Qwen4-35B-A3B NVFP4 FastQ-RHT16 | `qwen4` | `presets/qwen4-35b-a3b.sh` |
| `inkling2-mini.toml` | Inkling 2 Mini | `inkling2` | `presets/inkling2-mini.sh` |
| `nemochonk-nano.toml` | NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 | `nemochonk-nano` | `presets/nemochonk-nano.sh` |
| `muse-glimmer-1.5-30b.toml` | Muse Glimmer 1.5 30B NVFP4 | `muse-glimmer` | `presets/muse-glimmer.sh` |

`qwen38fn` is the download name for Qwen3.8-Flash-Next. Fetch the artifacts with
[`../tools/download_models.sh`](../tools/download_models.sh); `./install.sh --model NAME` builds and
downloads a selection in one step.

## Qwen3.8-Flash-Next (`qwen38fn.toml`)

Eugene's FastQ-RHT16 4-lane native-window profile: four lanes at 262,144 tokens share one 524,288-token
INT8 KV pool; A4 routed experts, MTP + 31-token PLE n-gram proposals, 16 GiB n-gram row cache and
16,384-token prefill chunks. `decode-share = 0` is the llama-benchy aggregate setting.

The artifact is published as
[`eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ`](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ)
(3 shards, 75.16 GB) with a shared 29.13 GB PLE n-gram volume. The launcher requires both and exports
`INFERNIX_DRAFT_EXPERT_PRUNE=0.10`.

Recorded llama-benchy 0.4.0 evidence for the 4-lane native-window profile (pp2048/tg128 @ d0,
temperature 1.0, official Qwen3.8-Flash-Next prompt tokenizer): c1 **89.7**, c2 **101.7**, c4 **146.8**
generated tok/s. The same A/B measured `decode-share 0.5` at 84.6 / 76.4 / 85.9 and the pre-merge build
at 77.7 / 97.0 / 142.2; `decode-share = 0` is therefore kept in the recipe. A4 routed experts change the
output bits: validate with the fast-path quality gate for scored work. The Qwen3.8 artifact is not
present in this checkout, so the recipe was not re-run on the current build.

## Qwen4-35B-A3B (`qwen4-35b-a3b.toml`)

Eight lanes at 262,144 tokens sharing one 524,288-token FP8 KV pool; the **DSpine2** drafter with
`lm-head-draft`, 63-token n-gram proposals, A4 routed experts, A8 activations, 4,096-token prefill
chunks, `vision`, `content-guard = stop` and `reasoning-effort = high`. The launcher enables the GB10
fast-path bundle: `INFERNIX_ADAPTIVE_GAMMA=1`, `INFERNIX_TIERED_LM_HEAD=1` with
`--fast-path screened-lm-head`, one-term A4 prefill (`INFERNIX_PREFILL_MOE_A4_TERMS=1`,
`INFERNIX_PREFILL_NVFP4_A4_TERMS=1`), `INFERNIX_TMP_SCREENED_VERIFY=0`,
`INFERNIX_EXPERTS_ON_GPU=1`, `INFERNIX_DRAFT_EXPERT_PRUNE=0.10`, plus `--fast-path hc-i8-residual` and
`--fast-path qsa-blk8-pool`. The last two took prefill from about 6.1k to 6.9k tok/s on this host.

`ban-cjk = true` is always on: 66,541 of 248,077 vocabulary tokens start a CJK, kana, hangul or
fullwidth character and are never drawn, so a Latin-script answer cannot drift into Chinese
(Chinese/Japanese/Korean output is consequently impossible). The Multilingual-Fix `lm_head` LoRA is
optional and off by default: `QWEN4_LORA=1` loads the downloaded `peft/` adapter at scale 0.8, or set
`QWEN4_LORA=/path/to/peft` and `QWEN4_LORA_SCALE`. With a LoRA adapter on `lm_head` the launcher drops
`--fast-path screened-lm-head` (the runtime refuses that combination) and the tiered head backs off;
`--ban-cjk` stays enabled in both modes (the recipe sets `ban-cjk = true`); the lossless route
refuses it.

### Measured on GB10 (`llama-benchy` 0.4.0, 2026-12-21)

`presets/qwen4-35b-a3b.sh`, `--pp 2048 --tg 128 --depth 0 --concurrency 1 2 4 --runs 2 --no-cache`
(plus a c8 run), server default temperature 1.0, build `v1.0.0-318-gb7a70514f-dirty`, `gpt2` tokenizer
fallback (the local model id is not on Hugging Face). `pp` is prompt-processing tok/s, `tg` is
generated tok/s aggregated per llama-benchy.

| Configuration | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|
| DSpine2, fixed width 4 + proposal cap (opt-in via `QWEN4_SPEC=dspine`) | 7,223 pp / 122.4 tg | 7,231 / 159.3 | 7,019 / 224.7 | 6,989 / 273.3 |
| DSpine2, D-Cut multi-row width (`INFERNIX_DSPINE_MULTIROW_WIDTH=0`) | 7,152 / 114.1 | 7,297 / 163.5 | 7,043 / 209.5 | 6,999 / 250.0 |
| DSpine2, bundle without hc-i8/qsa-blk8 | 6,395 / 134.4 | 6,510 / 172.4 | 6,535 / 211.6 | — |
| DSpine2, no fast-path bundle | 6,120 / 123.8 | 6,145 / 147.7 | 6,269 / 201.0 | — |
| DFlash2-IncoAI, full bundle (current default) | 6,912 / 120.1 | 7,007 / 196.1 | 6,894 / 226.2 | 7,033 / 272.8 |

Sample-to-sample noise at temperature 1.0 is large because decoded content drives draft acceptance:
the same DFlash2 config measured 134.4 tg at c1 in the previous session and 120.1 here, and the
DSpine2 runs ranged 123.8–134.4 in the same configuration family. The c4/c8 columns of the two
DSpine2 rows above are 3-pair interleaved means from the final A/B (2026-12-21, T=1, runs 2); c1/c2
are from the preceding width-policy A/B. The DSpine2 fixed-width policy measured c4 **224.7 vs 209.5 tg
 (+7.3%)** and c8 **273.3 vs 250.0 tg (+9.3%)** over the old D-Cut, winning every pair; c2 was within
noise and c1 is unaffected by the multi-row policy. It is the DSpine2 policy when that drafter is selected
(`INFERNIX_DSPINE_MULTIROW_WIDTH=4` fixes the multi-row width, `INFERNIX_DSPINE_MULTIROW_PROPOSAL_CAP`
caps the proposal to it; `WIDTH=0` restores the D-Cut policy). DFlash2-IncoAI remains faster at c2;
at c4 the DSpine2 policy is within ~1% of DFlash2's earlier 226.2 tg, and at c8 it is level with
DFlash2's earlier 272.8 tg. The preset now defaults to DFlash2-IncoAI; `QWEN4_SPEC=dspine` selects
the DSpine2 artifact automatically (`DRAFT` can override either path). Set `INFERNIX_TIERED_LM_HEAD=0` to drop the screened lm-head; `INFERNIX_ADAPTIVE_GAMMA`,
`INFERNIX_PREFILL_*_A4_TERMS` and `INFERNIX_TMP_SCREENED_VERIFY` are env-overridable as well.

An earlier 2026-12-15 run of a different build/preset recorded 9,567 pp / 158.4 tg (greedy) at c1;
that was not reproduced on the current build.

An A/B of the upstream resident one-row draft-cost priors (0.09 per verified draft and a 0.13
DFlash2 proposal, against this branch's 0.15/0.10) did not show a gain on this host and was reverted:
interleaved c1 llama-benchy means were 123.7 tok/s (new) vs 137.1 (old) for DSpine2 and 124.1 vs
126.7 for DFlash2-IncoAI, with large run-to-run spread. The branch's existing one-row priors stay.
The full upstream multi-row cost model (`dspine2_rows_surcharge = 0.31`, measured rows cycles and
the rows proposal gate) is still not ported; the fixed-width-4 policy above is the measured interim
for this GB10 FastQ artifact.

**Official DSpine2-b8 claim (2026-12-21).** Tencent's
[model card](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) reports mean accepted length
4.02 overall and 5.12 at 64K–128K, against DFlash2-IncoAI 3.14 (temperature 0.6, top-p 0.95,
top-k 20); this artifact is converted from that checkpoint. On GB10 at the same sampling, DSpine2
with the full block (`QWEN4_DRAFT_TOKENS=7 QWEN4_NGRAM_DRAFT_TOKENS=0 ./presets/qwen4-35b-a3b.sh`)
measured **3.93 accepted tokens/step** including the bonus token (book prompts ~2K, c1, 4 requests),
close to the card's 4.02; the throughput-tuned `auto` width/gates measured ~2.84 because they verify
fewer drafts. DFlash2-IncoAI is the launcher default for decode throughput; use
`QWEN4_SPEC=dspine` for this accepted-length mode. Our route uses the NVFP4 drafter and 128 pass-1 candidates (the screened-head limit is
256), versus the official checkpoint's BF16 and 1,024 candidates; that comparison is still open.

**DSpine2 NVFP4 route retune (2026-12-21).** `infernix_nvfp4_route_sweep` found 20–57% faster
routes at the DSpine token bands for the drafter's NVFP4 shapes. The shape tables
`[2048,6144]`, `[8192,2048]`, `[10496,2048]`, `[4224,2048]`, `[2048,2048]` and the fused gate/up
`[12288,2048]` ladder now use those GB10 routes. End-to-end A/B against the old ladders (T=1,
runs 2): two-pair c2 148.9→162.6 tg (+9.2%, both pairs), c4 228.4→232.7 (+1.9%, mixed), c8
275.0→283.6 (+3.1%, mixed); a dedicated five-pair c1 run was 120.1→122.3 tg (mixed, no
regression). Shape oracle tests and the DSpine tests pass. These are shared NVFP4 shapes, so the
retune also affects the target's fast-path decode; default greedy bits can differ, while the
reproducible minimal-config two-concurrent output was unchanged. In the official full-block
quality mode (T=0.6, fixed 7 drafts, n-gram off) two-pair A/B accepted length was 3.54 vs 3.53
(baseline vs tuned) and tg 97.7→104.9 / 120.9→124.8.

The Q8 bridge shapes were retuned too (`dspine2_q8.cu`): `[8192,2048]` core head uses r64_t32 at
17–32 columns and r96_t96 at 33–48, `[2048,8192]` core embedding uses r16_t32_k128_a1 at 17–48
(production r32_t64 was 5–13% / 15–39% slower in the sweep); tokens 1–16 and >48 keep their routes.
NVFP4-only vs +Q8 A/B (2 pairs, runs 2): c1 116.2→124.0 tg, c2 153.8→156.6, c4 222.4→221.7, c8
275.9→273.1.

### DFlash2-IncoAI vs DSpine2 direct comparison (2026-12-21)

Auto mode, T=1, n-gram on, pp2048/tg128/d0, runs 2 (DSpine2 uses the fixed multi-row width 4 and
proposal cap; DFlash2-IncoAI uses its own auto width):

| concurrency | DSpine2 | DFlash2-IncoAI |
|---:|---:|---:|
| c1 | 7,121 pp / 119.2 tg | 6,953 / **122.2** |
| c2 | 6,911 / 155.4 | 6,913 / **163.3** |
| c4 | 7,005 / 204.3 | 6,905 / **247.1** |
| c8 | 7,072 / 269.5 | 6,832 / **288.5** |

Official full-block mode, T=0.6, top-p 0.95, top-k 20, fixed 7 drafts, n-gram off, runs 2:

| context | drafter | c1 tg | c2 tg | accepted length incl. bonus |
|---|---|---:|---:|---:|
| ~2K | DSpine2 | **124.0** | **150.0** | **3.67** (10 requests) |
| ~2K | DFlash2-IncoAI | 104.3 | 146.0 | 3.05 (10 requests) |
| 32K | DSpine2 | 105.9 | **143.3** | **3.47** (10 requests) |
| 32K | DFlash2-IncoAI | **115.1** | 139.9 | 3.38 (10 requests) |

The producer's relative accepted-length claim is reproduced (DSpine2 > DFlash2-IncoAI at short and
32K contexts), and DSpine2 wins the full-block short-context throughput. DFlash2-IncoAI remains
faster in the auto-throughput mode, especially at c4. Absolute accepted length is below Tencent's
4.02/5.12: these are llama-benchy book prompts, the Infernix path uses NVFP4 with 128 candidates,
and 32K is below the card's 64K–128K band.

**256 pass-1 candidates** are supported as an opt-in via
`QWEN4_SPEC=dspine QWEN4_DSPINE_CANDIDATES=256 ./presets/qwen4-35b-a3b.sh` (the screened head is required; default
stays 128). Official full-block A/B (3 pairs): accepted length 3.54 at 256 vs 3.26 at 128,
throughput 118.5 vs 106.5 tg (pair-level mixed); auto T=1 (2 pairs) was mixed (c1 116.7→131.3, c4
235.6→226.3). Use 256 for acceptance-oriented runs; 128 remains the default. `kSplit = 128` for the
QSA reader was tested and reverted (c8 slower in both pairs; no consistent win). Tail-gate
overrides (`INFERNIX_DSPINE_TAIL_GATES`, `..._TAIL_ONWARD`, `..._TAIL_STEP_COST`) exist for GB10
A/B; the default gates `{3,4}` measured 119.4 vs 117.9 tg against disabled (2 pairs) and stay.

**Practical prompt check (2026-12-21).** Four prompts (merge two sorted lists; train distance;
JSON extraction; 19 KB README retrieval), `--reasoning-effort none`, T=0.6, top-p 0.95, top-k 20,
one run per prompt. Auto-mode decode tok/s (DSpine2 128 vs DFlash2-IncoAI): code 180.8 vs 185.0,
math 189.8 vs 224.3, JSON 218.9 vs 251.9, long 161.5 vs 172.2 — DFlash2 faster on all four.
Full-block sampled mean accepted length: DSpine2 128 **5.70**, DSpine2 256 **5.70**, DFlash2
**6.10** (prompt-level wins split: DSpine2 math/long, DFlash2 code/JSON); greedy full-block mean
5.78 / 5.83 vs 6.28. Greedy outputs still differ across drafters because default fast-path bits
depend on verify width, so this four-prompt sample is illustrative, not a controlled quality test;
Tencent's 4.02/5.12 is a 3,000-prompt aggregate.

Companion artifacts fetched by `./tools/download_models.sh --qwen4`:

- `agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix` (549.5 MB) — the default drafter.
- `wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix` (388.9 MB) — the opt-in accepted-length alternative.
- `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (`peft/adapter_config.json` +
  `peft/adapter_model.safetensors`, 18.5 MB) — the optional `lm_head` adapter.

The target is
[`eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix)
(22.83 GB + 20.48 GB n-gram).

## Inkling 2 Mini (`inkling2-mini.toml`)

Eugene's single-window recipe: one lane at the native 1,048,576-token context (no YaRN), INT8 KV
(~16.5 GiB) with the pool pinned to that one window so the rest of unified memory stays free, W4
weights, vision, the bundled DFlash2 drafter (`--draft-model`), `draft-tokens = auto`, n-gram copy
drafts 7/4, reasoning loop off and thinking preserved. `kv-capacity` is explicit; `auto` would take
every free byte of unified memory. The launcher exports `INFERNIX_DRAFT_EXPERT_PRUNE=0.10`.

The artifact is [`wallawalla47/Inkling-2-Mini-Infernix`](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)
(20.29 GB + 515.1 MB `drafter/` artifact). No current llama-benchy result exists for this
configuration and the artifact is not present in this checkout; the recipe is Eugene's validated
single-window setup and is not claimed as a benchmark winner here.

## NemoChonk-Nano-95B-A7B-Preview (`nemochonk-nano.toml`)

Eight lanes at 262,144 max context (2,097,152 per-lane FP8 KV tokens + 524,288 shared block-paged
prefix KV cache pool), 16,384-token prefill chunks (MoE A4 OMMA + 1-term NVFP4 TMA A4), Pixtral +
Mistral3 `patch_merge` vision, FP16 GDP state, FP8 KV + indexer (`PromptPv8` + `QsaBlk8Pool`), INT8
wide residual (`HcI8Residual`), lossless adaptive MTP + SuffixAutomaton n-gram.

Sampling follows PR #32's latest commits (`fix: align sampling parameters` then
`2955531ae` — xgrammar constrained decoding, V15 prompt parity, Mistral defaults):
`reasoning-effort = "high"` (Mistral's official default), `reasoning-loop = "off"`,
`no-thinking-answer-room = true`, `tolerant-tool-calls = true`, `temperature = 1.0`,
`top-p = 1.0`, `top-k = 0`, `min-p = 0.005`. The launcher exports the GB10
fast-path defaults `INFERNIX_PREFILL_NVFP4_A4_TERMS=1`, `INFERNIX_PREFILL_MOE_MASS_CAP=0.20`,
`INFERNIX_DECODE_MOE_MASS_CAP=0.20` and `INFERNIX_DRAFT_EXPERT_PRUNE=0.15` (all env-overridable).

Measured on GB10 with llama-benchy 0.4.0 on 2026-12-21 (pp2048/tg128 @ d0, server default temperature
1.0, two runs): c1 **3,421 pp / 77.1 tg**, c2 **3,525 / 123.4**, c4 **3,542 / 168.2**. Earlier
2026-12-20 measurements (cold prefill ~6.8k tok/s, greedy decode ~93.5 tok/s, c8 aggregate ~257 tok/s)
were taken on a different build and sampling profile and were not reproduced here.

The artifact is
[`agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix`](https://huggingface.co/agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix)
(2 shards, 57.44 GB). `--plan` reports `fits` (required 77.5 GiB, 8.75 GiB remaining, 262,144 max
context tokens) on this build.

## Muse Glimmer 1.5 30B (`muse-glimmer-1.5-30b.toml`)

Follows the artifact card and [`../docs/muse-glimmer.md`](../docs/muse-glimmer.md): 4 lanes, native
1,048,576-token context, INT8 KV, the bundled DFlash2 drafter with `draft-tokens = auto`, vision
enabled, and the model's published sampling defaults (temperature 1.0, top-p 0.95, top-k 64). One
19.3 GB file holds the text model, vision tower and drafter; download selection `muse-glimmer`.

**MLP path.** The calibrated Muse MLP now runs its static A4 route at every width
(`nvfp4_static_a4.h`; `uses_a4 = true` for `[39936,6656]` and `[6656,19968]`; A16 refuses a
calibrated matrix). `rounded_mlp_fused_nvfp4` is now linked: at prompt widths the gate/up TMA
epilogue quantizes the rounded BF16 product directly into the down projection's A4 planes, using
the local row-major A4 layout; `trunk.cpp` takes the fused path from 256 rows. The recipe keeps
`prefill-chunk = 512` because the M4 chunk A/B was mixed at serving concurrency.

CLI prefill A/B on the 2,370-token prompt at chunk 512 (same config, `--max-new 2`, two runs):
**1.03–1.04k tok/s A16 fallback → 1.99–2.03k tok/s A4 (~+92–95%)**. NSYS now shows
`nvfp4_a4_tma_kernel`/`nvfp4_a4_mma_kernel` and the A4 quantizer in the prefill; the A4 shape
oracle tests pass. The A16 fallback is not the intended model arithmetic, but a WikiText
perplexity check (63,260 scored tokens, context 2048/stride 1024) measured 6.27973 for A4 vs
6.21386 for A16 (+1.06% higher PPL); the official A4 reference gate remains open, so M1 is
functionally implemented and measured for prefill but not quality-signed. M2 fused prefill
(2,370-token prompt) measured **2.23–2.25k tok/s** vs M1 split-A4 **1.99–2.03k** (~+11–12%);
the M2 fused-vs-split-A4 WikiText PPL is 6.27646 vs 6.28103 (0.07% difference), so bit identity is
not signed and the official A4 quality gate remains open. M3 tested a 128-row/4-stage down Tiled128
schedule (2.25k vs 2.24k, noise), a forced down Tiled256 layout (2.22/2.18k) and a 4-stage gate/up
(118,912 B shared > 99 KiB); no schedule change was adopted. A4 CLI chunk sweep at
c1: 256 1.44k, 512 2.02k, 1024 2.12k, 2048 2.19k tok/s; the serving 512-vs-2048 A/B was
mixed/noisy across c1/c2/c4, so the recipe stays at 512. NVTX `muse.layer`/`muse.mlp` ranges are
present for per-layer attribution.

Historical chunk sweep before M1, measured with the A16 split fallback (llama-benchy 0.4.0, 2026-12-21, pp2048/tg128 @ d0, temperature 1.0,
two runs, `gpt2` tokenizer fallback), prefill tok/s at c1 / c2 / c4:

| `prefill-chunk` | c1 | c2 | c4 |
|---:|---:|---:|---:|
| 128 (old cap) | 770 | 787 | 791 |
| 512 (default) | 1,043 | 951 | 958 |
| 1024 | 937 | 968 | 969 |
| 2048 | 889 | 915 | 927 |

Chunk 512 raised prefill by 21–35% over the old 128 cap before M1; 1024 was similar and 2048
slightly lower. The A4 chunk sweep has not been rerun. Muse decode throughput was very noisy
across these runs (sampled c1 values 94–149 tok/s over the same configs) and is not claimed as a
win. The artifact is
[`wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix`](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix);
its card, `config.json`, `LICENSE`, `NOTICE` and `USAGE_POLICY.md` are downloaded with it.

## Benchmark evidence and limits

All measurements above used llama-benchy 0.4.0 (`/home/pgx/.cache/uv/archive-v0/jmIfZEpMItof-J9r/bin/llama-benchy`)
against `presets/*.sh` on the `v1.0.0-318-gb7a70514f-dirty` build on 2026-12-21, pp2048/tg128 at depth
0, concurrency 1/2/4 (8 for Qwen4), two runs, server default temperature 1.0 unless stated, and the
`gpt2` tokenizer fallback (the local model ids are not Hugging Face repositories). Decode throughput
at temperature 1.0 moves with draft acceptance and sampled content; single comparisons should not be
over-read. The Qwen3.8-Flash-Next and Inkling 2 Mini artifacts were not present in this checkout, so
those two configurations were not re-run here; the Qwen3.8 numbers are the previously recorded A/B
values and Inkling 2 has no throughput measurement. A4 routed experts, A8 activations, draft-expert
pruning and the fast paths change output bits or routing: validate with the fast-path quality gate in
[`../docs/maintainer/model-quality.md`](../docs/maintainer/model-quality.md) for scored work.
