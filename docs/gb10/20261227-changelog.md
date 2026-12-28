# GB10 (`sm_121a`) Changelog — 2026-12-27 (Hy4.1 Flash, `HYV4FlashForCausalLM`)

## 1. Commit Range & Accounting

- **Upstream Base (`origin/main`)**: `cdb0b6a2`
- **HEAD**: `a08be4aa`, the last code commit; the documentation follows it
- **Commit Delta**: 206 files changed, 29372 insertions(+), 93 deletions(-), documentation included
- **Excluded**: `cuda-kernel-toolkit/` is not touched.

---

## 2. Architectural Rationale ("Why")

Hy4.1 Flash is a new model family, `hy4_flash`, for one DGX Spark (128 GiB unified memory, 48 SMs, 20-core Grace CPU). Its layers share too
little with the existing families to reuse their forward passes: latent attention with learned sinks, a compressed index that picks groups
of four tokens, a mixture of experts in a narrower latent space, independent hyper-connection streams, and a hashed n-gram table (Engram).

1. **Everything on the device.** The experts take 77.8 GiB and the whole artifact 84.8 GiB, which fits unified memory. There is no expert
   cache and no host offload, so a GPU without unified memory is refused.
2. **Engram on NVMe.** The table has 660 million rows, 120 GiB in BF16. Rows are read with direct I/O, ahead of the prompt pass that needs
   them. A failed read costs its request, not the server.
3. **One lane.** The program runs one sequence. Other requests queue for up to 10 minutes, unless `--pending-timeout-ms` is given, because a
   long reply takes minutes.
4. **Own prefix cache.** Sliding layers keep a ring of latents, so a state cannot be cut at any length. Three whole conversations are kept, each
   with 16 checkpoints of its rings.
5. **The plan counts what the driver takes.** On unified memory the driver takes memory beside the allocations. The plan counts 4.5 GiB for its
   copy of the GPU kernels and 1.8 GiB for the rest, and refuses a start that does not fit.
6. **One result at every width.** The router sums in one order for any number of columns, so a prompt read in other passes picks
   the same experts.

---

## 3. Subsystem Breakdown

### Public API & runtime (`include/infernix/`, `src/runtime/`, `src/product/`)
- `M` `include/infernix/types.h`: `pending_timeout_explicit`, and `native_markers_in_arguments` in the tool-call diagnostics.
- `M` `src/runtime/engine/engine.cpp`: routes `HYV4FlashForCausalLM`; refuses readouts and token constraints before the queue.
- `M` `src/runtime/engine/engine_core.h`: a Program with `recover_after_any_error()` may go on after any error, and a request that
  cannot be planned fails alone. A round of a Program with `control_cuts_round()` may stop at the token after which control text is
  forced. Programs without these members compile the code they had.
- `A` `src/runtime/engine/hy4_flash_instance.{h,cpp}`: option checks, memory plan and construction.

### Model (`src/models/`)
- `A` `src/models/hy4_flash/{config,matrices,load,model}.*`: configuration and artifact loading.
- `A` `src/models/hy4_flash/execution/`: state with checkpoints, Engram reads, forward pass.
- `A` `src/models/hy4_flash/program/`: prompt passes, kept conversations, memory plan, sampling, causal scoring.
- `A` `src/models/hy4_flash/frontend/`: prompt, tool calls, tool grammars, reasoning-loop and content guards.
- `M` `src/models/registry.{h,cpp}`, `src/models/CMakeLists.txt`: registration.

### Ops (`include/infernix/ops/`, `src/ops/`)
- `A` `latent_attention`: sliding and group-indexed latent attention, narrow and wide kernels.
- `A` `group_index`: group keys, scoring and exact selection.
- `A` `latent_moe`: router and routed experts in the latent space.
- `A` `ihc`: hyper-connection streams and the Engram gate.
- `M` `linear/fp8`: shapes for the model's dense matrices and its output head.
- The split-KV scheme, the radix select and parts of the attention and index kernels are adapted from `a4501150/ninferpro` at `0245fa9d`
  (Apache-2.0). The source files say so.

### Serving & text (`src/serve/`, `src/text/`)
- `M` `src/serve/`: for this model only, `chat_template_kwargs` may say `no_think` for reasoning effort `none`, a request's
  `preserved_thinking` wins over the server's default, and a seed chosen by the server is logged; a warning when tool arguments
  contain the model's own markers.
- `M` `src/text/{tokenizer,unicode}.*`: the Hy4.1 pre-tokenizer.

### Converter & tools (`tools/`)
- `A` `tools/convert/hy4_flash.py`, `hy4_flash_engram.py`, `hy4_flash_tokenizer.py`: config and tensor names, Engram hash and table,
  tokenizer resources.
- `M` `tools/convert/__main__.py`, `official_recipes.py`: Hy4.1 Flash in the common converter, with the recipes `hy4_1_flash_nvfp4` and
  `hy4_1_flash_nvfp4_bitexact`. Its Engram rows use the n-gram volume writer and `--ngram-out`/`--ngram-reuse` of Qwen3.8-Flash-Next. What
  the converter writes for other models is unchanged.

### Tests & benchmarks (`tests/`, `bench/`)
- `A` `tests/models/hy4_flash/`, `tests/ops/hy4_flash/`, `tests/convert/test_hy4_flash*.py`: frontend, program and op tests. Tests against
  the real weights are skipped without fixtures; `INFERNIX_HY4_STRICT=1` turns the skip into a failure.
- `A` `tests/server/hy4_flash_live.py`: API scenarios for a running server, not in CTest.
- `A` `bench/ops/`: one benchmark for each new op.

### Documentation
- `A` `docs/hy4_1-flash.md`, `recipes/hy4.1-flash-128k.toml`, `presets/hy4.1-flash-128k.sh`, `model-cards/Hy4.1-Flash-NVFP4-FP8-Infernix/`.

### Drafting (second change, on top of the port)
- `A` `src/models/hy4_flash/dfly/`: the DFly2.1 drafter, its verification round, the length policy and the measured round costs.
- `A` `include/infernix/ops/drafted_block.h`, `src/ops/drafted_block/`: the drafter's two gating ops.
- `M` `include/infernix/types.h`, `src/product/speculative_options.h`: `--spec off` is kept apart from no `--spec`, because this model drafts by
  default when `<artifact>.dfly` exists.
- `M` `tools/convert/hy4_flash.py`, `tools/convert/methods.py`, `tools/convert/quantization/fp8_row.py`: `--components dfly` with
  the recipes `hy4_1_flash_dfly` and `hy4_1_flash_dfly_bitexact`, and FP8 rows with least-error scales (`fp8_row_mse`).
- Drafter and model draw with the same noise, keyed by position and token. A draft is kept only when it equals the model's own draw, so the
  text does not change. Rounds are at most 8 columns wide, where the kernels give the same bits as one-token decode.

---

## 4. Rebase Conflict Resolution Policy

- **`src/models/hy4_flash/`, the new ops and their tests**: keep this branch. Nothing upstream depends on them.
- **`src/runtime/engine/engine_core.h`**: accept upstream scheduling and fault-containment changes, then put `recover_after_any_error()` and
  the `ApplyTargetControl` condition back.
- **`src/runtime/engine/engine.cpp`, `src/models/registry.*`, `src/ops/CMakeLists.txt`, shape tables**: keep both sides; ours are added lines.
- **`src/serve/`**: accept upstream; put back the `preserved_thinking` rule and the longer admission wait.

---

## 5. Verification & Benchmark Summary (GB10 `sm_121a`)

- **Build & CTests**: complete build; 447 tests: 354 passed, 92 skipped for want of other models' files or a server, and
  `infernix_hy4_flash_engine_score_real_test`, which needs the whole model in memory, passes alone. `-L hy4_flash` with real weights: 33 of 33.
- **Speed**: 21.3 tok/s prose, 21.2 thinking, 21.3 code, 21.5 returning an edited file; 20.3 to 20.5 s to the first token of a
  31,995-token prompt.
- **Speed with the drafter**: 22.7 tok/s prose, 35.9 thinking, 42.5 code, 71.7 returning an edited file.
- **Drafted text**: 52 of 52 replies equal the plain ones token for token, 10 tool questions among them.
- **Other models**: Qwen4-35B with `--reproducible` gives the same scores and text as `cdb0b6a2`, bit for bit.
- **Quality**: same top token as an FP32 reference at 99.5%, 98.6%, 94.2% and 98.2% of positions on four texts. The third misses the limit of 95%.
- **Scoring**: `infernix-perplexity` twice over 6,126 tokens gives the same perplexity, 7.938, and a KL divergence of 0.
- **Not run**: `infernix-perplexity --kl-reference` against a lossless reference, which this model does not have; discrete GPUs, where the model is refused.

Conditions and limits are in the [guide](../hy4_1-flash.md#performance).
