# 2026-12-16 — Qwen4 Main installer, single preset, HF-hosted DSpark24 companions

Base: `feat/dspark` `16bfc152c` (the DSpark-24 / pool / global-preset commit); `origin/main` `7257f5e5f`.
This follow-up commit: 41 files, +389 / -627 (excluding `cuda-kernel-toolkit/`).

## What changed

- **Single Main preset.** `presets/` now contains only the best Qwen4 configuration:
  `qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh` (Qwen4-35B-A3B FastQ-RHT16 + DSpark-24 v20 Deep +
  the resident Think/Go/WebPy pool, auto K, n-gram 31, `lm-head-draft`, 1M window, fp8 KV). The
  experiment wrappers, Qwen3.8 FastQ/uncensored launchers, Inkling 2 launchers, and the Qwen4
  DFlash2/MTP/lane profiles were removed from `presets/`. The preset is self-contained (the former
  `_qwen4_35b_common.sh` indirection is gone) and its recipe moved to
  `recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml`.
- **Uncensored workflow removed.** No `presets/qwen3.8-uncensored-*.sh` remain, and
  `tools/download_models.sh` no longer has an uncensored repository/directory/download mode.
- **One-command installer.** New `install.sh` builds `infernix-serve` (Manual CMake/Ninja path
  remains available) and downloads the Qwen4 target, its n-gram volume, and the four DSpark24-v20
  companions. It supports `--models-only`, `--build-only`, `--check`, `--dest DIR` and `--jobs N`;
  it verifies exact byte sizes. `tools/download_models.sh` now defaults to the Qwen4 set, skips a
  set that is already complete, downloads the DSpark repo with the target, and still offers
  `--qwen` / `--inkling2` / `--all` for the remaining manual recipes.
- **Hugging Face hosting.** The four DSpark24-v20 companions and their conversion reports are
  published at [agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix](https://huggingface.co/agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix)
  (2,654,461,952 bytes each). The Qwen4 target and n-gram volume stay at the upstream public
  [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix).
  The installer uses both. The DSpark repo is public on the user's HF account (`agostino-code`),
  with a model card plus the four companions and their reports.
- **Documentation.** README quick start now goes through `./install.sh` and the single preset;
  `presets/README.md` documents only that preset; `recipes/README.md` lists the resolved recipe and
  no longer points at removed preset wrappers; `bench/README.md` reproducible commands use the
  exact recipe directly. Historical GB10 changelogs and the uncensored model-card documentation
  remain as history; there is no uncensored preset or download mode on Main. Other recipes and the
  legacy `tools/run_*.sh` launchers remain for advanced/manual use, not as user-facing presets.
- **Approval/account.** Uploads used the authenticated HF account `agostino-code`
  (`hf auth whoami`); no credentials are stored in the repository.

## Verification (GB10)

- `./install.sh --check`: all seven model checks pass (target 22,827,107,584; n-gram
  20,480,462,848; conversion report 645,576; four DSpark files 2,654,461,952 each).
- `./install.sh --models-only`: skips the already-complete sets and reports all checks OK.
- `./install.sh --build-only`: CMake configure + `infernix-serve` build pass.
- `./install.sh`: full one-command path (build, skip already-present models, checks) passes and
  prints the preset command.
- Promoted preset smoke on GB10: starts the server and `/v1/models` returns HTTP 200 with
  `Qwen4ExpForCausalLM`, `max_model_len` 1,048,576, and the DSpark24 companions loaded; the server
  was then stopped.
- Remote repo verified with `huggingface_hub`: the four `.infernix` files, four `.conversion.json`
  reports, README and `.gitattributes` are present with the expected sizes.
- `bash -n` passes for `install.sh`, `tools/download_models.sh` and the preset.

## Boundaries

The downloader still reads the target from the upstream `eugene-kamenev` repo; only the DSpark24
companions are new on `agostino-code`. The installer targets the GB10 (`sm_121a`, CUDA 13, aarch64)
build. Full quality/KL and long-context performance of the current Main DSpark24 configuration
remain the previously recorded pre-refactor measurements; this follow-up changes installation and
presets, not the model arithmetic.

## Addendum — speed-first single-lane and best multilane presets (llama-benchy)

Base: `feat/dspark` `40567b857`; this follow-up commit: 13 files, +303 / -122 (excluding `cuda-kernel-toolkit/`).

- **Preset** `qwen4-35b-a3b-speed-single.sh` / `recipes/qwen4-35b-a3b-speed-single.toml`:
  the global DSpark24-v20 Deep + 4-specialist, 1M/fp8 configuration with **greedy decoding
  (`temperature=0`) and DRY disabled** (`dry-multiplier=0`). This changes the generation
  behavior; the global preset remains the agentic T=1.0/DRY-0.8 configuration.
- **Preset** `qwen4-35b-a3b-multilane.sh` / `recipes/qwen4-35b-a3b-multilane.toml`:
  DFlash2-IncoAI, **8 lanes**, 262,144-token window per lane, 524,288-token shared KV pool,
  **nvfp4 KV**, `decode-share=0`, T=1.0/DRY 0.8. A DSpark24 8-lane candidate with the same
  262,144/524,288 layout was slower at every concurrency.
- **Launchers**: `_qwen4_35b_common.sh` (generic Qwen4 helper), `_qwen4_35b_dspark_common.sh`
  (DSpark env + 4-specialist pool), and the global preset refactored onto the DSpark helper.
  `install.sh` / `tools/download_models.sh` now also download and verify the DFlash2-IncoAI
  companion (`agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix`, 549,501,440 bytes).

### llama-benchy results (GB10, 3 runs, `pp=2048 tg=128 depth=0`, `--no-cache --exact-tg`)

`llama-benchy` 0.4.0, server started from the named preset, Qwen4 tokenizer-compat tokenizer;
numbers are aggregate `tg_throughput` means in tok/s.

| Configuration | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| Global DSpark24, 1 lane, T=1.0, DRY 0.8 | **130.27** | — | — | — |
| Speed-first DSpark24, 1 lane, T=0, DRY off | **146.13** (+12.2%) | — | — | — |
| DFlash2-IncoAI, 8 lanes, 262K/524K, nvfp4 KV | 120.66 | **174.98** | **239.14** | **278.70** |
| DSpark24, 8 lanes, 262K/524K, fp8 KV | 112.46 | 104.87 | 156.21 | 234.91 |

A one-run DFlash2-IncoAI fp8 arm at the same 8-lane layout measured 137.46 / 176.21 / 233.46 /
267.56; nvfp4 was chosen for the multilane high-concurrency configuration, but fp8 was faster at
c1/c2 in that screen and is the quality-preserving alternative. Full quality/KL is not measured
for the nvfp4-KV multilane configuration or the greedy/no-DRY speed preset.

Rejected single-lane candidates on the current target (same harness, 3 runs): expert tail-skip 1
110.74 (the target's experts are resident; tail-skip cannot help and adds overhead), no pool
116.94, nvfp4 KV 124.24, DFlash2-IncoAI fp8 125.74, fixed K=23 108.27, DSpark draft tree 118.28,
ngram min-match 4 112.89. `--spec-min-p` is refused for Qwen4 DSpark; the offloaded-expert path
cannot run this NVFP4 geometry (`CpuExpertTeam`), so tail-skip is not a usable speed-first lever
on GB10. A preliminary speed-first screen showed a higher number; the final 3-run measurement
above is the reported result.

The global/speed presets keep DSpark24 and fp8 KV; the multilane preset intentionally changes the
drafter (DFlash2-IncoAI), KV precision (nvfp4) and lane/window/KV-pool plan. No model arithmetic
changed; the measured decode deltas come from the preset configuration. The DSpark and DFlash2
companions are downloaded from the user's `agostino-code` Hugging Face repos; the target remains
on `eugene-kamenev`; no new HF upload was needed for this follow-up.

## Addendum 2 — upstream merge, non-greedy presets, re-measured matrix, LoRA adapter

Base: `feat/dspark` `bc6fa910e` merged with `origin/main` `c6065921b` (8 commits) and local `main`
`0d2b3cb12` (16 commits). Merge commit `75b6a5b95`: 17 files, +695 / -9, no kernel or op changed
(excluding `cuda-kernel-toolkit/`, untouched). Preset/doc commit `bc6fa910e`: 7 files, +28 / -27.
This supersedes two decisions of Addendum 1: the speed preset is no longer greedy, and the multilane
preset no longer defaults to nvfp4 KV.

### What changed

- **Upstream merge.** `origin/main` was an ancestor of `feat/dspark` already; local `main`
  (`0d2b3cb12`: tool-loop guard, chat-stream role chunk, MtpRows selection and geometry gating,
  DRY 3+-token/64-window semantics, DRY 0.8, content guard, A4 recipe defaults) was merged on top.
  Conflicts resolved by keeping both mechanisms: 48-entry `kFastPaths` (our `QsaBlk8Pool`,
  `QsaHier64_16`, `HcI8Residual`), the MXFP6 qualification block plus upstream's `MtpRows`
  qualifications, our multi-column DRY (`pack_lane_dry_list`, `dry_multi_column`) plus upstream's
  plain-decode fallback, our `output_chunk` role fix (upstream's per-delta branch folded into it),
  and both download targets in `tools/download_models.sh` (DSpark24/DFlash2 and the Huihui
  abliterated Flash-Next).
- **Preset recipe names.** Upstream renamed the fast recipes but left two presets pointing at the old
  names; `presets/qwen4-35b-a3b-fast.sh` now runs `qwen4-35b-a3b-fastest`, and the orphaned
  `presets/qwen3.8-fastq-fast.sh` (its `_qwen3_8_common.sh` helper has never existed on this branch)
  is removed.
- **Sampling is never greedy.** `recipes/qwen4-35b-a3b-speed-single.toml` moved from
  `temperature = 0.0` to `0.6`, the low end of the supported 0.6–1.0 window; `presets/README.md` and
  `recipes/README.md` say so. Measured at c1 (llama-benchy 0.4.0, `pp2048 tg128 d0`): T=0.6 133.25
  (n=10), T=0.8 133.92 (n=4), T=1.0 132.18 (n=10); run sd 11.4–12.9, so the three are
  indistinguishable and 0.6 is chosen for being closest to greedy. The old greedy figure (146.13) is
  not reachable at any allowed temperature: non-zero sampling lowers DSpark/ngram draft acceptance.
- **Multilane KV dtype.** `recipes/qwen4-35b-a3b-multilane.toml` now defaults to `fp8` instead of
  `nvfp4`. Five interleaved repetitions per arm at c8: nvfp4 318.9 ± 13.4 tok/s, fp8 304.9 ± 12.4
  (a difference inside run variance), and fp8 is higher at c1 (155.2 vs 141.1). fp8 E4M3 keeps more
  KV precision at no measurable cost; `--kv-dtype nvfp4` remains available.
- **README.** The LoRA section now states the adapter's real geometry (`lm_head`, rank 37 padded to
  48, ~23 MiB at scale 0.8) and the incompatibility that blocks it on a default preset: an `lm_head`
  adapter cannot be combined with `--fast-path screened-lm-head`, which the presets enable from
  `INFERNIX_TIERED_LM_HEAD=1`. An adapted server runs with `INFERNIX_TIERED_LM_HEAD=0`.

### llama-benchy matrix on the merged build (GB10, 3 runs per point)

`llama-benchy` 0.4.0, Qwen4 tokenizer-compat tokenizer, `pp=2048 tg=128 --exact-tg --no-cache`,
`latency-mode api`, aggregate `tg_throughput` means in tok/s.

| Configuration | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| Global DSpark24, 1 lane, T=1.0, DRY 0.8 | 112.4 / 137.6 / 142.6 (mean 130.9) | — | — | — |
| Speed-first DSpark24, 1 lane, T=0.6, DRY off | 133.3 (10 runs) | — | — | — |
| Speed-first, T=0.8 / T=1.0 | 133.9 (4) / 132.2 (10) | — | — | — |
| Multilane DFlash2-IncoAI, fp8 KV, decode-share 0 | 155.2 | 183.4 | 237.6 | 304.9–333.6 |
| Multilane DFlash2-IncoAI, nvfp4 KV, decode-share 0 | 141.1 | 214.1 | 247.2 | 318.9 ± 13.4 |
| Fast preset (DFlash2-IncoAI, fp8, n-gram 63, HC/QSA fast paths) | 134.3 | 195.5 | 262.6 | 319.2 |

The single-stream scatter is large (global c1 spans 112–143 across three measurements of the same
build), so single-lane differences well under ~10 tok/s are not resolvable at this run count. The
multilane arms are ordered by concurrency only; per-request decode at c=8 is well below the aggregate.

Context-depth sweep on the multilane preset (fp8 KV, one point per cell, 3 inner runs): c1 142.9 /
167.9 / 143.2 and c2 203.0 / 186.2 / 197.7 and c4 253.2 / 259.9 / 258.2 tok/s at depth 0 / 8,192 /
16,354. Prefill stays 7.2–7.8k tok/s and no depth cliff appears; TTFT grows with the prefilled
depth as expected (273 / 1,310 / 2,552 ms at c1).

### LoRA adapter verification

- Existing binding/behaviour tests pass: `infernix_qwen4_exp_lora_binding_test`,
  `infernix_inkling2_lora_binding_test`, `infernix_inkling2_lora_test` (3/3).
- End-to-end on `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (`peft/`, rank 37 padded to 48): the
  server loads `lm_head [2048 -> 248320], scale 0.8, 23 MiB` and the Thai/Korean/Italian replies
  differ from the unadapted base model at the same seed, so the adapter is active.
- Not verified: the README's Hanzi-leakage reduction claim itself. Neither of the two prompts used
  produced Simplified-Chinese characters on the unadapted base either, so the adapter's quality
  benefit is not independently reproduced here; only that it binds, loads and shifts the output.
- Blocking combination: with a default preset the server refuses to start
  (`--fast-path screened-lm-head` cannot combine with a `--lora` adapter on `lm_head`), so the E2E
  run used `INFERNIX_TIERED_LM_HEAD=0`.

### Verification

- `ninja -C build-native infernix-serve`: links. The binary used for the matrix carries
  `v1.0.0-299-gbc6fa910e-dirty` (pre-merge sources; the merge resolutions reproduce the branch's own
  files byte for byte, so no source changed) and rebuilds as `v1.0.0-317-ge7a1b6e4e` after this
  documentation commit.
- `infernix_tool_loop_guard_test`, `infernix_qwen4_exp_fast_paths_test` pass.
- `infernix_openai_schema_test`, `infernix_openai_responses_test`,
  `infernix_openai_responses_store_test`, `infernix_anthropic_schema_test`,
  `infernix_serve_options_test`, `infernix_http_stream_refusals_test`: 6/6 pass.
- `bash -n tools/download_models.sh` passes; all four presets start and serve `/v1/models` in the
  benchmark matrix.
- Not run: `bench/run_kv_matrix_bench.sh`. No kernel, op or numerical path changed in this addendum —
  only merge resolutions, preset configuration and documentation — so the campaign harness measured
  the requested scope (llama-benchy matrix) directly.

## Addendum 3 — first Wallawalla47 upstream port batch

Working tree on `16ace1070` (no commit yet), based on the audit in
`docs/tasks/20261216-wallawalla47-upstream-audit.md`.

- `c34b357cc`: `gdn-conv-fused` is classified as request-coupling when rows verify beside other
  lanes (`FastPathSelection::verifying_lanes`); the fast-path unittest covers the flag and the
  `qsa-prepare-fused` counterexample.
- `f937845d3` + `a1aca44e0`: explicit Qwen4 KV pools must hold `max_context` for generation (not
  for causal scoring), KV page counts are computed in 64 bits and refused past 32 bits, and the
  startup RAM total subtracts the reserve first. The preemption real-case contexts now equal the
  pools.
- `2d8047db5` (RX-361/362/363) and the target-validity part of `8a8d22fea`: valid log-probability
  rule (finite, at most 1e-3 above zero), refusal of trailing reference bytes, explicit
  `perplexity_overflow`, and validation of both divergence targets. RX-413's reference-row
  winner check is not ported (the local reader lacks the earlier row-validation layer).
- `8ee4a38fd` partial: Qwen4-35B dedicated BF16 shapes (`shapes/qwen4_35b.cu`) and the GDN
  control projection beside the input projection on the shared-expert side stream. The expert
  in-place stage-kernel skip and four-CTA row-pair change are not ported.
- `494cb1486` partial: the three-stage Q8 sliced-K pipeline for `[2048, 4096]` decode and the
  K 2,048 tensor-core Q8 vocabulary head (`projection_fp32_q8_mma`). The head changes the head's
  arithmetic on every route of the K 2,048 Q8 head, stays column-invariant, and passes the
  FP64-bound oracle at `[248320, 2048]`; frameless expert records are not ported.
- `8ee4a38fd` / `494cb1486` in-place expert call part: narrow NVFP4 A16 calls with all records
  readable in place skip the stage kernel; the local direct resolver also handles frameless
  expert records. `infernix_ops_offloaded_moe_test` (`offloaded_moe_layer`,
  `offloaded_moe_cuda`) passes, including a new A16 in-place bit-identity case.
- `963e759a8` MTP refit: greedy cumulative table, base 0.35 and floor 0.25. The updated
  `infernix_qwen4_exp_speculative_test` passes.
- `1c69bdaad`: graphed DFlash2 commit side stream (device-resident experts); the startup-capture
  real test passes on the FastQ target with the DFlash2 drafter.
- `0fa507b35` two-limb part: `q8-dual-int8` for Qwen4-35B-A3B's wide Q8 dense prefill projections,
  with new `q8_dual_int8*` kernels, `LinearRoutes::Q8DualInt8` (local bit 16384), a Dense8-only
  fast path at hidden 2,048, and a `prompt_dense` prefix-cache signature component. The local
  Q8A8 route keeps precedence; the one-limb Q8Int8 route is not selected. Upstream kernel
  follow-ups `b5fe76332` and `b19b3981b` are ported and build in the non-RDC archive; the TMA
  follow-up `48f8a9215` is not. No Dense8 artifact is present, so no end-to-end measurement is
  claimed.
- `6381a6189` (masked attention key skip) was tried and reverted: the attention op test passed,
  but `infernix_cuda_stack_check` found 16-byte stack in
  `sliding_window_attention_split_partial_kernel` on `sm_121a`; after the revert the gate passed.

Verification so far: `infernix_qwen4_exp_fast_paths_test`, `infernix_ops_linear_test
linear_bf16_a16`, `infernix_ops_linear_test linear_q8_a16`,
`infernix_ops_linear_test projection_fp32` and
`infernix_perplexity_evaluation_test` pass.
`infernix_qwen4_exp_speculative_test` and `infernix_ops_offloaded_moe_test`
(`offloaded_moe_layer`, `offloaded_moe_cuda`), `infernix_ops_projection_test q8_dual_int8`,
`infernix_ops_recurrent_test gdn_input_proj`, the DFlash2 startup-capture real test, and
`infernix_cuda_stack_check` also pass (the stack gate is what reverted `6381a6189`).
`infernix_qwen4_exp_preemption_real_test` with the
FastQ artifact still reports `A equals its solo run` at the first difference in plain mode after
the context adjustment; that remains open and is not explained by this batch.

A fresh `global_agentic` workflow smoke on the rebuilt `build/` tools exits 0
(`pp1024+tg32`: prefill 5,759.8 tok/s, decode 80.0 tok/s, load 18.09 s; one run). This only
proves the rebuilt route runs; it is not an A/B measurement of the ported optimizations.

The Q8 head's prefill quality screen against the pre-port reproducible reference (261,161
positions) measured mean KL 0.078759 (before 0.078892), top-1 agreement 0.89475 (before
0.89512), mean delta NLL 0.020565 (before 0.020177) and mean NLL 1.585151 (before 1.584764).
This is a small, not quality-neutral, change; it is not the full IQS gate.
