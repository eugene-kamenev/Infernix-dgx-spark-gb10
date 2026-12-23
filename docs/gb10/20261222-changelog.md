# GB10 Changelog — 2026-12-22 (Upstream Muse tree drafting, wide-call and packed NVFP4 KV port)

## 1. Commit range & accounting

- **Branch**: `port/muse-tree` (base `12ebaed13`; this branch had already ported
  `6155c44f2`, `47f03175e`, `f68771ab4` and `d01979a7e`).
- **Upstream references**: `wallawalla47/infernix` commits `0bf675de5`
  (`perf(muse): a tree of drafts for every request, faster wide calls and shared snapshots`).
- **Diff**: `98` tracked files changed (`+5,591 / -2,086`) plus this changelog;
  `cuda-kernel-toolkit/` is intentionally excluded from file enumeration.
- **Follow-up commit**: `f27dca9d4` (`perf(kv-cache): decode packed nvfp4 KV rows for
  Inkling 2 and Muse Glimmer`) changes `3` files (`+90 / -8`) plus one reviewed stack
  allowlist entry (`tools/cuda_stack/cuda_stack_allowlist.json`).
- **Not ported from the same upstream day**: `cd1dcae2b` (four-tap DFlash2 blocks),
  `0978e8e71` (Nano ops), `f07b01cea` / `b2de3ae29` / `7032dba94` (Mistral 5 program and
  CPU kernels), `41315ffd6` (NVFP4 exact recent-key window), `8fd8f9f87` (window-aware host
  snapshots) and `986a0cd2d` (remove `vq2`).
  This port therefore adapts `0bf675de5` directly to the local interfaces instead of
  pulling in those prerequisites.

## 2. Architectural rationale ("Why")

1. **GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA)**:
   - The Muse Glimmer NVFP4 shape registrations stay in the local consolidated
     `src/ops/linear/nvfp4/shapes/muse_glimmer.cu` (the upstream tree uses six separate
     `n<N>_k<K>.cu` files) and retain the local GB10 schedule ladders.
   - The new `AllowA4Residual` routes use the local row-major activation-code /
     tile-contiguous-scale layout expected by `nvfp4_a4_tma.cuh`, not the upstream
     tile-contiguous code layout; the column-terms encoder was adapted accordingly.
   - `nvfp4_linear_invariant_ring` is used only for the two attention projections
     (`[8704,6656]`, `[6656,4096]`), matching their upstream registration; the calibrated
     MLP shapes have no invariant route.
2. **Preserved local contracts where upstream had moved on**:
   - The local `TokenMaskProvider` interface is the older three-argument `fill(...)`;
     `generation.cpp` keeps that call while taking the new tree-draw logic.
   - The local `models::dflash2::Geometry` has a single `projections` format and no
     `conv_taps`/`outputs` fields (the upstream commit assumes the four-tap DFlash2 API);
     Muse's geometry keeps `projections = NVFP4` and gains only `mlp_terms_from = 17`.
   - The local `linear_dynamic_grouped_conv_add` contract gained the upstream `LinearPolicy`
     parameter for the NVFP4 projection. The local width limit is 24 (matching the existing
     test and workspace query); the upstream `16` limit in `resolve_plan` had been lost in an
     earlier local merge and is restored.
3. **Static-A4 refusal scoped to the calibrated MLP shapes**: only `[39936,6656]` and
   `[6656,19968]` carry ModelOpt's static W4A4 input scale; the attention and drafter shapes
   also carry a multiplier-form `input_scale` and must remain callable under `A16Only` /
   residual routes.
4. **Stack gate**: the new `rg16_linear` head tiles and Muse tree-attention instantiations
   spill 8-96 bytes per thread; their measured GB10 values are recorded in
   `tools/cuda_stack/cuda_stack_allowlist.json`. The local `rows::join_kernel` was rewritten
   with an unrolled parameter-bank scan to eliminate its 104-byte local array before adding
   the new allowlist entries.
5. **Packed NVFP4 KV decode (`f27dca9d4`)**: `kv_decode16` now decodes an NVFP4 row's pairs
   through the exact packed conversions (`nvfp4_scaled_pair_bf16` for keys,
   `kv_cache_nvfp4_dequant_f16x16` for values) instead of one FP32 rounding per value. The
   products are exact, so no bit changes. On GB10 this adds one reviewed 24-byte-stack
   attention instantiation (`KvCodec::Nvfp4`, non-split tree attention) to the allowlist.

## 3. Subsystem breakdown

| Subsystem | Action | Key files & mechanisms |
|---|---|---|
| Muse model (`src/models/muse_glimmer/**`, `src/models/dflash2/**`) | `A`/`M` | `program/draft_tree.h`, `program/prompt_group.h` (new); `program/{draft_policy,generation,program,program.h,prefix,score,state,trees,transactions}.cpp/h`, `execution/{dflash2_drafter,target_attention_mma,text_kernels,trunk}.cpp` and headers, `frontend`, `vision`, `geometry.h`; DFlash2 `backbone.{cpp,h}` adds `mlp_policy`/`mlp_terms_from`. |
| Ops & quantization (`src/ops/**`, `include/infernix/ops/**`) | `A`/`M` | New `candidate_selector_lattice.cu`, `common/softcap.cuh`, `nvfp4_column_terms.cuh`, `nvfp4_column_terms_tma.cu`, `nvfp4_invariant_ring.cuh`, `inkling2/kv_nvfp4_piece.cuh`; extended `candidate_selector`, `rg16_linear` head tiles, `token_penalties`, `dynamic_grouped_conv` policy plumbing, NVFP4 dispatch residual routes, Muse shape residual/invariant registrations, `nvfp4_codec.cuh` / `nvfp4_a4_quantize.cuh` helpers, `rows/rows.cu` join fix, `kv_codec.cuh` packed NVFP4 decode. |
| Runtime & serving (`src/runtime/**`, `src/serve/**`, `apps/cli/**`) | `M` | Muse instance accepts the new tree semantics (`--draft-tree-nodes` bounds a request's columns; `--ngram-tree-nodes` refused), prefix index, operational log, CLI/serve help text; engine option validation caps tree nodes at `kSpeculativeTreeMaxNodes`. |
| Text & tools (`src/text/**`, `tools/**`) | `M` | Jinja region helpers, `tools/cuda_stack/cuda_stack_allowlist.json` (21 reviewed entries; plus 1 for the packed NVFP4 follow-up). |
| Tests (`tests/**`) | `A`/`M` | New `test_candidate_selector_lattice.cpp` and `test_nvfp4_muse.cpp`; fixture support for ModelOpt multiplier-form NVFP4 (`make_nvfp4_mul_weight`); updated dynamic-conv/penalty/rg16/prefix-index tests and `tests.cmake` registrations. |

## 4. Verification on GB10 (`sm_121a`)

- **Build**: `ninja -C build-native -j $(nproc) infernix infernix-serve infernix_ops_linear_test
  infernix_ops_sampling_test infernix_ops_recurrent_test infernix_ops_linear_fused_test
  infernix_cli_options_test infernix_engine_options_test infernix_prefix_cache_index_test`
  succeeds.
- **Oracle/behavior tests (all PASS, run outside the tool's GPU-restricting sandbox)**:
  - `infernix_linear_nvfp4_muse_test` (new; attention A16/invariant, static W4A4, A4
    residual terms and drafter routes against FP64 oracles, width invariance).
  - `infernix_linear_nvfp4_a16_test`, `infernix_linear_nvfp4_a4_test`,
    `infernix_nvfp4_a16_slice_ring_test`, `infernix_linear_add_nvfp4_test`,
    `infernix_linear_swiglu_nvfp4_test`.
  - `infernix_linear_dynamic_grouped_conv_add_test`, `infernix_dynamic_grouped_conv_prepare_test`.
  - `infernix_candidate_selector_lattice_test`, `infernix_candidate_selector_test`,
    `infernix_token_penalties_test`, `infernix_rg16_linear_test`.
  - `infernix_inkling2_kv_decode_test` (exhaustive packed NVFP4 key/value decode oracle;
    the new `kv_nvfp4_piece.cuh` path).
  - `infernix_prefix_cache_index_test`, `infernix_engine_options_test`,
    `infernix_cli_options_test`.
- **Stack gate**: `infernix_cuda_stack_check` PASS (`11,702` kernels checked, 0 over allowance).
- **End-to-end smoke**: `infernix` CLI on `Muse-Glimmer-1.5-30B-NVFP4-Infernix` with
  `spec = "dflash2"` and `draft-tokens = "auto"` at `max-context 4096`, `int8` KV,
  `prefill-chunk 512`: startup, prefill and decode completed; the trace reported
  `9`/`7` tree rounds and accepted tokens (`finish reason: output-limit`).
- **Not run / open**:
  - At port time `infernix_serve_options_test` did not compile because the local ServeOptions
    lacked `claude_code_usage_compat`; this was fixed in the post-merge cleanup (§6), and the
    test now passes.
  - No full CUDA quality gate (WikiText PPL/KL), no `--reproducible` / `--lossless`
    re-check and no throughput A/B were run for this port. The new residual routes change
    Muse fast-path arithmetic versus the previous A16 fallback; the oracle test qualifies
    the Op contract, not model-level quality.
  - The upstream Muse test suite is not registered in the local CMake test list; the
    product binary was exercised by the real-model CLI smoke instead.

## 5. Rebase conflict resolution policy

- `src/ops/linear/nvfp4/shapes/muse_glimmer.cu`: keep the local consolidated shape file,
  GB10 schedule ladders and static-A4 refusal rules; add upstream residual/invariant routes
  and map them to the local TMA layout.
- `src/ops/linear/nvfp4/nvfp4_dispatch.cpp` / `nvfp4_codec.cuh` / `nvfp4_a4_quantize.cuh`:
  retain the local pair/RHT16 routes and add the upstream residual-plane helpers.
- `src/models/dflash2/backbone.h` and `src/models/muse_glimmer/**`: preserve the local
  DFlash2 interface (no `conv_taps` / `outputs`) and the local `TokenMaskProvider` signature;
  take the upstream tree-drafting, prompt-group and sampling logic.
- `src/runtime/engine/{model_instance,muse_glimmer_instance}.cpp` and `serve_options.cpp`:
  keep the local option surface and validation, adding only the upstream tree semantics and
  diagnostics.
- `tools/cuda_stack/cuda_stack_allowlist.json`: update only the reviewed new symbols with
  the measured `sm_121a` stack/local usage; do not copy the upstream Windows/RTX 5090 list.
- `src/ops/inkling2/kv_codec.cuh` / `kv_nvfp4_piece.cuh`: preserve the local DR-501
  codec changes and add the packed NVFP4 decoder from upstream `f27dca9d4`.

## 6. Post-merge port cleanup, regression repairs and task closure (2026-12-22)

### Fixes

- **MXFP4 enum collision**: `QType::MXFP4_E2M1_G32_E8M0` was 27, the same as `QType::INT64`;
  `format_name` therefore returned `int64` and `parse_format` round-trips failed. MXFP4 is now
  value 29 (INT64 stays 27), restoring the artifact-reader round trip and preventing MXFP4
  weights from being confused with INT64 in `QType` switches.
- **RMSNorm width contract**: `rmsnorm_pack_tail` and `rmsnorm_rope` rejected `W > 16` although
  the tests cover `W` through 24 (the same merge residue previously fixed for
  `dynamic_grouped_conv`). Validation and headers now accept `W` in `[2,24]`.
- **CLI top-k test**: updated the stale expectation from `top_k > 20` to `top_k > 64`, matching
  the CLI contract (the Engine still applies the model's resolved limit: 20, or 64 for Muse).
- **OpenAI stream test**: the role chunk is deliberately deferred into the first delta; the test
  now checks the role chunk, the tool-call delta and the terminal chunk at their actual
  positions (including the `length` finish reason for an interrupted tool call).
- **Jinja test**: re-synced `tests/text/test_jinja.cpp` from upstream main to the current
  `llama-jinja` API; `infernix_jinja_test` and the dependent `infernix_chat_templates_test` now
  pass.
- **DSpine2 link**: `dspine2_table_bytes` is now inline in
  `src/models/qwen4_exp/execution/dspine2_operands.h` (adapted upstream `c9114de5b`) and removed
  from `parameters.cpp`, fixing the archive-order link failure of
  `infernix_qwen4_exp_fast_paths_test`.
- **Inert port residue removed**: `src/models/mistral5` (10 files),
  `src/models/qwen4` (4 files), `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5` (1 file) and `tests/models/qwen4` (2 files) were not referenced by
  CMake and were removed. Documentation links to `models/qwen4` were repointed to
  `models/qwen4_exp`.

### Verification

- Builds: `infernix`, `infernix-serve`, `infernix_artifact_reader_test`,
  `infernix_cli_options_test`, `infernix_openai_schema_test`, `infernix_ops_elementwise_test`,
  `infernix_jinja_test`, `infernix_qwen4_exp_fast_paths_test`, `infernix_serve_options_test`.
- Previously failing tests all pass (9/9): `infernix_jinja_test`,
  `infernix_chat_templates_test`, `infernix_artifact_reader_test`, `infernix_cli_options_test`,
  `infernix_openai_schema_test`, `infernix_serve_options_test`,
  `infernix_qwen4_exp_fast_paths_test`, `infernix_rmsnorm_pack_tail_test`,
  `infernix_rmsnorm_rope_test`.
- Broader GB10-regression selection excluding real-artifact tests and the `torch`-dependent
  interop test: 60/60 passed. `infernix_artifact_flash_next_interop_test` still fails because
  `torch` is not installed in the environment; real-artifact tests remain skipped without the
  artifact environment.
- `infernix_cuda_stack_check`: PASS (11,702 kernels, 0 over allowance).
- Task list closure is recorded in
  `docs/tasks/20261221-dspine-muse-nsys-optimization-tasks.md` (M1–M5, D1–D4).
- Still open for the next campaign: official Muse A4 quality gate, `--reproducible`/`--lossless`
  revalidation of the new Muse fast paths, D1/D2/D3 optimization work, and the upstream ports
  listed in §1/§2 (notably `0036b4cbb`, `c265dd58a`, `41315ffd6`, `8fd8f9f87`, `986a0cd2d`).

## 7. Port: exact-window Host prefix snapshots (upstream `8fd8f9f87`)

Merged on `main` at `b690fd607` (branch commit `6acf4f43c`). The port adds
`core/kv_window_image.{h,cpp}` and keeps only the window rows a resume can read in clustered Host
prefix images (sinks plus the resume positions), instead of all window planes. CopyBatch gained the
upstream `Destinations::Distinct` mode and call counter; `StateImage`/prefix-cache copies now thread
the capture's frontier, and Qwen3.5 + Qwen4Exp snapshot image code use the packed Host window rows.
The obsolete Mistral5/Qwen4 upstream copies from the patch were not reintroduced; the local
`qwen4_exp` model paths were updated instead.

Verification on GB10:
- `infernix_kv_window_image_test`, `infernix_copy_batch_test`, `infernix_kv_cache_test`,
  `infernix_prefix_cache_index_test`, `infernix_qwen3_5_state_image_test`,
  `infernix_qwen3_5_state_image_layout_test`, `infernix_qwen4_exp_prefix_state_test` and
  `infernix_cuda_stack_check` all PASS.
- Real Qwen4-35B-A3B model tests with the configured FastQ-RHT16 artifact, n-gram volume and
  DFlash2-IncoAI drafter: `infernix_qwen4_exp_prefix_cache_real_test` PASS (202.3 s) and
  `infernix_qwen4_exp_resume_cold_real_test` PASS (131.5 s).
- Not verified here: a Qwen3.5 real-artifact run (no Qwen3.5 artifact is configured in this
  workspace); the claimed 27B Host snapshot memory/restore gain was not measured on GB10.

## 8. D2 experiment: DSpine2 pass-1 candidates (2026-12-22)

Tested the first D2 candidate experiment (pass-1 candidates 128 → 64) on GB10 with the real
Qwen4-35B-A3B FastQ-RHT16 artifact and the DSpine2 drafter (`infernix_bench`, concurrency 4,
2048-token prompt + 64 generated tokens, interleaved ABBA through `tools/bench/abba.py`, 3 blocks;
`INFERNIX_DSPINE_CANDIDATES` 128 control vs 64). Decode `decode_output_tok_s` pooled-mean ratio
0.9991 (noise arm 0.9913), no resolved difference; prefill 1.0035 (noise 1.0066). The reduction was
rejected and the default stays 128; the real-model DSpine2 bench ran successfully.

## 9. Muse lossless route re-check (M2, 2026-12-22)

Ran the real Muse Glimmer 1.5 NVFP4 artifact through `infernix` with `--lossless`, text-only,
`kv-dtype = bf16`, no speculation, chunk 512, `max-new 4`: the route loaded and generated
successfully (README config errors with `--vision`, non-BF16 KV and speculation are refused as
designed). Two runs with the same seed/prompt produced the same generated text (`We`). This closes
the "`--lossless` not separately re-run" bookkeeping item; the official A4 quality reference remains
absent and the quality gate stays open.

## 10. D3 experiment: DSpine2 tail gates on GB10 (2026-12-22)

Screened one-row DSpine2 tail variants with the real Qwen4-35B-A3B FastQ-RHT16 + DSpine2
artifacts (`infernix_bench`, c1, 2048 prompt + 128 generated, `tools/bench/abba.py`, interleaved):
control (`{3,4}`, onward 0.7, step cost 0.0145), gates disabled, onward 0.8, step cost 0.008, and
gates `2,3,4`. All non-default gate lists tried (`2,3,4`, then valid `1,2,3`, `2,3`, `3`) failed at
startup graph capture with `dspine2_tail_input: the step's inputs and outputs do not match the
lanes`; only disabled (`0`) and default `{3,4}` produced reports. The other arms showed no resolved
gain in 3 blocks. The 0.008 step-cost arm had a
promising 3-block decode ratio 1.0352 but in a 6-block confirmation gave 1.0024 (noise 0.9949,
p=0.562; prefill 0.9969). No variant was adopted; defaults remain and the full D3 replay-corpus
refit is still open.

## 11. D1 experiment: adaptive DSpine2 multi-row width (2026-12-22)

Implemented a first D1-aligned policy (DSpine2 rows pay a 0.31 proposal surcharge, DFlash2 priors
disabled, row cycles measured, adaptive K from `rows_cost`) behind
`INFERNIX_DSPINE_ROWS_ADAPTIVE`. On the real Qwen4-35B-A3B FastQ-RHT16 + DSpine2 route at c4
(2048+64 tokens, interleaved ABBA, 3 blocks) decode pooled ratio was 1.0025 (noise 1.0061) and
prefill 0.9993: no gain, so the policy was reverted and fixed width 4 retained. The full upstream
D1 cost-model port remains open.

## 12. D3 gate-override blocker (2026-12-22)

A follow-up screen showed `INFERNIX_DSPINE_TAIL_GATES` is usable only as `0` (disabled) or the
default `{3,4}`. Every other list tried (`2,3,4`, `1,2,3`, `2,3`, `3`) fails at startup CUDA-graph
capture with `dspine2_tail_input: the step's inputs and outputs do not match the lanes`. The D3
gate calibration is blocked on fixing that override/graph-capture path; the default gates stay.

## 13. D3 gate-override fix and re-screen (2026-12-22)

Root cause of the non-default gate failure: `tail_gates` returned a `span` into a by-value copy of
the environment override vector, so the span dangled and the captured proposal step became garbage
(`dspine2_tail_input: the step's inputs and outputs do not match the lanes`). Fixed in `647a605bb`
by returning a const reference to the static optional override vector and binding it by reference.
Non-default gate lists now capture and generate on the real Qwen4-35B-A3B FastQ-RHT16 + DSpine2
model. A 3-block ABBA screen at c1 (2048+128) found no resolved gain: gates disabled 1.0209
(noise arm 1.0174), `1,2,3` 1.0011, `2,3` 1.0174, `3` 0.9908; defaults remain and the full D3
replay refit is still open.

## 14. D2 production-like candidate screen (2026-12-22)

Repeated the pass-1 candidate A/B (128 control vs 64) with production-like `--lm-head-draft` and
`--ngram-draft-tokens 63` flags on Qwen4-35B-A3B FastQ-RHT16 + DSpine2 (c4, 2048+64, 3-block
interleaved ABBA): decode pooled ratio 1.0059 (noise 1.0055), prefill 1.0043 (noise 1.0022), no
resolved gain. The 64-candidate reduction is rejected in both screens; the default stays 128.

## 15. Muse test suite, A/B and closure checks (2026-12-22)

### Test registration

`tests/models/muse_glimmer/tests.cmake` is now included by `tests/CMakeLists.txt`. 28 target
declarations were wired; the conditional MXFP8 device diagnostic is not part of this build and the
encoded-video reference test is excluded because `vision/video_codec.cpp` is intentionally unwired
here. 26 active Muse tests remain. Supporting local hooks added for the tests: test helper headers
and the BF16 config fixture, `GenerationResult::ablation_gate` propagation, the test ablation-sidecar
writer, `report_cuda_cleanup_failure`, and upstream partial-group `lora_shrink` support (Muse's
6656-wide sites). The GB10 windowed-attention route oracle check is retained without the route-cut
assertion that only the non-windowed route makes.

Results: without artifact environment 17 passed, 9 skipped, 0 failed. With
`INFERNIX_TEST_MUSE_TARGET_ARTIFACT` and `INFERNIX_TEST_MUSE_VISION_ARTIFACT` set to the real
Muse artifact, `text_forward_real`, `vision_tower_real` and `lossless_real` passed (84.99 s, 85.35 s
and 456.39 s). LoRA tests passed 5/5, including `muse_glimmer_lora_terms_test`. The remaining skips
require the separate pinned DFLASH2/release metadata or platform guards (`residual_rms_fused` skips
on non-sm120 devices, as expected on GB10 sm121).

### Tree-drafting end-to-end A/B

Real Muse Glimmer 1.5 NVFP4 artifact, INT8 KV, chunk 512, DFlash2 with `--draft-tokens auto`,
2048 prompt + 64 generated, 6-block interleaved ABBA (`tree-off` control vs `--draft-tree-nodes`).

| Concurrency | Decode pooled ratio (tree-auto / off) | Acceptance (off / auto) | Acceptance length (off / auto) | Rounds (off / auto) | Prefill ratio |
|---|---:|---:|---:|---:|---:|
| c1 | 1.0354 (6/6 better; p=0.0312, Holm 0.0625) | 11.84% / 12.09% | 3.32 / 3.45 | 19.0 / 18.33 | 0.9997 (p=1) |
| c4 | 1.0045 (6/6 better; p=0.0312, Holm 0.0625; noise 1.0073) | 25.20% / 23.92% | 3.58 / 3.61 | 71.0 / 70.5 | 0.9966 |

Prefill is unchanged by tree drafting. The c1 decode gain (+3.54% pooled) is positive in every
pair but does not survive Holm correction (noise arm showed no resolved difference); c4 is
essentially flat/noisy.

### Official A4 reference and quality gate

The official campaign (`tools/muse_glimmer/reference/muse_quality_campaign.py`) requires the pinned
official NVFP4 checkpoint (17,401,429,896 B) and BF16 checkpoint (59,553,432,752 B) with pinned vLLM
and Transformers checkouts. None are present locally; `torch`, `transformers` and `vllm` are not
installed, and the local reference fetch script cannot import the unported
`tools.convert.muse_glimmer` converter. The available `muse_reference_top16.json` is the BF16
Transformers reference and `infernix_muse_glimmer_text_forward_real_test` passes against it, but the
official NVFP4/vLLM A4 reference and its campaign proof are unavailable. **The official A4 quality
gate remains unsigned.**

### M4 NSYS/CUPTI serve limitation

Reproduced on the real Muse artifact: `infernix-serve` under NSYS captures NVTX event data (681
events in the preset run, 665 in a direct launch with graceful SIGINT) but no CUDA kernel activity;
`nsys stats --report cuda_gpu_kern_sum` reports that the SQLite export contains no CUDA kernel data,
and only `CUPTI_ACTIVITY_KIND_RUNTIME` is present. The same route via the CLI is used for kernel
attribution. This limitation is **formally accepted** for now; no serve-side fix was found.

### 0036b4cbb

Not ported: it is downstream of the unported `41315ffd6`/`986a0cd2d` chain, and the previous
cherry-pick attempt already produced 49 conflicts. No GB10 measurement exists for its 4-bit terms.
