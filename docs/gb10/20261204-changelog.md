# GB10 (`sm_121a`) branch changelog — 2026-12-04 — merge `origin/main` (eugene) and Qwen4 presets

## 1. Commit range and accounting

- Merge base: `abac119e1` (2026-12-01, `origin/main` at the fork's previous sync point).
- First parent (`main` before the merge): `a2ef9c8f6` (101 local commits after the base).
- Second parent (`origin/main`): `90a49a5a0` (23 commits after the base).
- Merge commit / current HEAD: `20a72bf5a`.
- Diff of the merge against its first parent: **97 files, 3,745 insertions, 701 deletions** (10 added,
  87 modified).
- `cuda-kernel-toolkit/` is an intentionally integrated toolkit and is excluded from the per-file
  enumeration below; the merge did not change it.

## 2. Why (GB10 invariants that govern the resolutions)

The merge brings eugene's Qwen4-35B-A3B support and retuned GB10 kernels. The fork keeps its hardware
invariants where the two histories overlap:

- **Unified LPDDR5X, no staging**: the routed experts stay in the one 128 GiB pool
  (`INFERNIX_EXPERTS_ON_GPU=1`, the integrated default). The merge takes upstream's UMA plan, which
  already counts the reclaimable pool in `kv_sizing_bytes`; the local branch would have counted it
  twice.
- **48-SM wave sizing and sliced-K launches** stay at the fork's GB10 constants and launch bounds over
  origin's reshaped kernels; no 170-SM / RTX 5090 constants are reintroduced.
- **1:1 FP32 accumulation** stays the default on the tuned routes; the new Qwen4 kernels come with
  their own FP32-accumulating schedules.
- **Grace 20-core big.LITTLE** CPU threading and the fork's `--decode-share` scheduling are preserved;
  origin's generation service now passes `to_engine_options(options_)`, which the fork adopts.
- Upstream math/config fixes and the Qwen4 artifact support are accepted as they are.

## 3. Subsystem breakdown

### `include/` and core runtime

| File | Action | What |
|---|---|---|
| `include/infernix/ops/screened_head.h` | M | Screened-head launch contract for the retuned head kernels |
| `include/infernix/types.h` | M | Public option/type additions used by the merged engine |
| `src/runtime/engine/engine.cpp`, `engine_plan.cpp` | M | Plan/option plumbing for the merged paths |
| `src/runtime/engine/model_instance.{h,cpp}` | M | Shared model-instance interface |
| `src/runtime/engine/qwen4_exp_instance.{h,cpp}` | M | Qwen4 UMA plan, `to_engine_options`, Qwen4 fast-path selection |
| `src/runtime/engine/inkling2_instance.cpp` | M | Conflict: took origin's UMA plan (reclaimable memory already in `kv_sizing_bytes`) |
| `src/runtime/expert_offload/expert_offload.h` | M | Offload plan fields used by the merged Qwen4 path |

### Ops and quantization

| Area | Action | What |
|---|---|---|
| `src/ops/linear/nvfp4/*` | M/A | Six GB10 shape tables (`n10240_k2048`, `n1024_k2048`, `n12288_k2048`, `n2048_k4096`, `n2048_k512`, `n9856_k2048`) and dispatch |
| `src/ops/linear/q8/*` | M/A | `n9856_k2048` Q8 shape and dispatch |
| `src/ops/linear_swiglu/nvfp4/*` | M/A | Fused shared-expert SwiGLU plan and kernel |
| `src/ops/gdn_input_proj/q8/q8_gdn_conv_columns.cuh` | M | Fused RHT-16 GDN input/conv snapshot geometry |
| `src/ops/hyper_connection/hyper_connection_mix_fused.cu` | M | Parameterized hyper-connection mix |
| `src/ops/kernel/gdn_gating.cuh`, `launcher/gdn_gating.cu`, `wrapper/gdn_gating.cpp` | M | Parameterized GDN gating |
| `src/ops/screened_head/*` | M | Hidden-grid sizing and the retuned screened head |
| `src/ops/offloaded_sparse_moe/*` | M | Narrow/wide W4A4 and A16 expert routes (OMMA narrow guard, tuned wide/narrow schedules) |
| `src/ops/linear/qsa_group.h`, `wrapper/gdn_input_proj.cpp`, `wrapper/linear_swiglu.cpp` | M | Group/launch plumbing for the changed routes |

### Model, MoE offload and frontend

| File | Action | What |
|---|---|---|
| `src/models/qwen4_exp/*` | M | Qwen4-35B-A3B forward, lossless forward, load, CPU rates, fast paths, Program |
| `src/models/qwen3_5/*` | M | Parameter binding, load, model, offload and Program updates from origin |
| `src/models/qwen3_5/frontend/tool_call_parser.cpp`, `tool_grammar.cpp` | M | Adjacent `</tool_call><tool_call>` calls and pushed tool-grammar fixes |
| `src/models/inkling2/program/program.cpp` | M | Conflict: took origin's `stage_draft` flag and valid-prefix truncation |

### Serving and tools

| File | Action | What |
|---|---|---|
| `src/serve/generation_service.cpp` | M | Conflict: `to_engine_options(options_)` |
| `src/serve/serve_options.{h,cpp}`, `apps/serve/main.cpp` | M | Merged option set and `to_engine_options` helper |
| `tools/convert/*` | M | Qwen4/Qwen3.5 converter updates (official recipes, GGUF, resources) |
| `tools/run_qwen4_35b.sh` | A | Origin's Qwen4 launcher (documented defaults for the new presets) |

### Tests, bench and docs

| File | Action | What |
|---|---|---|
| `tests/convert/test_ggml_import.py` | M | Conflict: took origin's new GDN order test |
| `tests/runtime/test_inkling2_kv_fit.cpp` | M | Conflict: took origin's `planned_free_after_weights` test |
| `tests/models/qwen3_5/*`, `tests/models/qwen4_exp/test_fast_paths.cpp` | M | Loading, runtime mechanisms, tool constraints and fast-path coverage |
| `tests/ops/*` | M | Linear, SwiGLU, GDN, hyper-connection, screened-head and offload coverage |
| `tests/test_serve_options.cpp`, `tests/test_tool_call_parser.cpp` | M | Option and parser coverage |
| `bench/ops/*` | M | Linear, NVFP4 and Q8 sweeps for the new shapes |
| `docs/README.md`, `docs/serving.md`, `docs/inkling2-mini.md` | M/A | Documentation from origin, merged with the fork's routing |
| `README.md` | M | Conflict: kept the fork layout and added the Qwen4-35B-A3B row |

## 4. Rebase/conflict-resolution policy for this merge

- **Unified memory and resident MoE**: keep the fork's integrated-GPU defaults (device-resident
  experts, reclaimable-pool accounting) over any host-offload default.
- **Accumulation and launch geometry**: keep the fork's 1:1 FP32 accumulation, sliced-K routes and
  GB10 launch bounds over RTX 5090/170-SM constants.
- **Math and config fixes**: accept origin's.
- **Conflicts**: take origin for the engine/plan and test files listed above; keep the fork's README
  structure and document the new model in it.
- **Upstream (`wallawalla47`) fixes**: selectively port, as recorded in
  [`docs/tasks/20261203-upstream-sync-tasks.md`](../tasks/20261203-upstream-sync-tasks.md). The
  first 2026-12-04 triage (§6) ported none; `4441d98c8` (§9) followed, then `fe475bb02` (§10, after
  a GB10 A/B).

## 5. New in this round: Qwen4-35B-A3B presets

- `recipes/qwen4-35b-a3b-{262k-1lane,1m-1lane,1m-2lane,524k-2lane,262k-4lane-524k-pool,262k-8lane-524k-pool,exact}.toml`
- `presets/qwen4-35b-a3b-*.sh` plus `presets/_qwen4_35b_common.sh`
- `tools/download_models.sh --qwen4` and the README/preset/recipe documentation.

The artifact is a single `.infernix` file plus its own n-gram volume under
`models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/`. Its native window is 1,048,576 tokens; only the 10
full-attention layers keep KV, so the 1M single-lane recipe needs no YaRN. The presets mirror
`tools/run_qwen4_35b.sh` (int8 KV, 16,384 prefill chunk, A4 experts, vision, MTP + n-gram drafts,
`reasoning-effort high`) and keep the n-gram table in RAM. They keep the fork's config-file convention,
so they omit the launcher's sampling flags (equal to the model's thinking preset) and its optional
tool/thinking-preservation flags (server defaults).

## 6. Verification

- `ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench` green after the merge (370
  edges, device link included).
- Focused CPU tests from the merged paths pass: `infernix_serve_options_test`,
  `infernix_tool_call_parser_test`, `infernix_qwen4_exp_call_plan_test`,
  `infernix_qwen4_exp_rope_positions_test`, `infernix_qwen4_exp_memory_plan_test` and
  `infernix_qwen4_exp_fast_paths_test` (6/6).
- The Qwen4 configuration/math CPU tests pass too (7/7):
  `infernix_qwen4_exp_prefix_state_test`, `infernix_qwen4_exp_speculative_test`,
  `infernix_qwen4_exp_ngram_hash_test`, `infernix_qwen4_exp_ngram_volume_test`,
  `infernix_qwen4_exp_expert_activations_test`, `infernix_qwen4_exp_vision_window_test` and
  `infernix_qwen4_exp_vision_rg16_test`.
- The merged dense routes pass their oracles: `infernix_ops_linear_test linear_nvfp4_a16` and
  `linear_q8_a16` both exit 0, covering the six new NVFP4 shapes and the new Q8 `n9856_k2048` shape.
- `python3 -m py_compile` passes on every converter module and test changed by the merge. The
  converter test modules themselves cannot run here: they import `torch`, which this host does not
  have installed (the configured converter virtualenv is absent). Unverified on this host, not failing.
- All seven Qwen4 recipes pass `infernix-serve --plan` on an idle GB10 (measured after the 22:14 reboot,
  no other CUDA workload resident). Plan requirement / remaining unified memory: 262K single
  62.7 / 51.2 GiB; 1M single 71.9 / 41.9; 1M two-lane 84.3 / 29.5; 524K two-lane 72.2 / 41.8;
  262K four-lane with 524K pool 66.9 / 47.2; 262K eight-lane with 524K pool 68.6 / 45.5; exact 262K
  single 63.6 / 50.4. All plans exit 0. The 1M two-lane plan was refused (84.3 GiB against 79.1
  available) while a ~35 GiB CUDA co-tenant held the pool, so its 84.3 GiB need an otherwise idle GB10.
- `tools/download_models.sh --check --qwen4` confirms the artifact (22,827,107,584 bytes),
  conversion report (645,576 bytes), and FP8 n-gram volume (20,480,462,848 bytes) at the paths the
  presets expect; the Hub's own `blobs=true` metadata lists those exact sizes, so the local files are
  the published ones.
- `qwen4-35b-a3b-262k-1lane.sh` smoke-started on port 8104: weights 21.2 GiB loaded, device model
  20.30 GiB, INT8 KV 3.01 GiB, ready in 17.2 s, capacity 262,208 tokens, listening. A live
  Chat Completions request with bundled-template `chat_template_kwargs.enable_thinking=false` returned
  `Hello!` (3 completion tokens) on port 8105. Two earlier probes with `reasoning_effort=none/off`
  returned HTTP 400 because those values are not accepted as effort strings by the bundled template;
  the successful request used the template's explicit thinking switch instead.
- Startup reporting for resident experts contradicted itself: a device-resident Qwen4 still logged
  `expert cache: no saved state yet` (no cache exists), and `RAM plan: experts 1.0 GiB` beside
  `every expert fits in RAM (0.0 GiB)`. The Program now skips the frames' warm start when the experts
  are on device, the Info plan line reports `0.0 GiB (on device)` as the Debug one already did, and the
  Host ledger reports `no expert bytes in RAM` when there are none. Rebuilt and re-started: the startup
  now logs `RAM: … free; no expert bytes in RAM`, `RAM plan: experts 0.0 GiB (on device)` and no
  expert-cache line; the focused 13-test selection still passes (12 passed, 1 skipped).
- Ported `4441d98c8` (upstream): a response that ran server-side tools reported one too few decode
  intervals per extra generation in its per-token rates (two generations of three tokens over 40 ms
  each read 16 ms/token instead of 20). `GenerationOutcome::merged_output_intervals` now carries the
  summed intervals, `output_token_intervals()` serves them to the metrics row, console sample,
  request-done record and `timings` object. Verified: `infernix_anthropic_schema_test`,
  `infernix_console_stats_test` and `infernix_metrics_contract_test` (a merged row of 6 tokens over
  80 ms reads 50 tok/s, not 62.5) pass, as do `infernix_openai_responses_test` and
  `infernix_openai_schema_test`; `docs/serving.md` describes the per-generation intervals.
- `bash -n` passes on all seven Qwen4 launchers, the shared launcher, and `tools/download_models.sh`;
  `git diff --check` passes. These local launcher/download/preset changes are not committed yet.

## 7. Ported after the merge: NVFP4 prompt-attention rescale skip (`fe475bb02`)

The remaining portable upstream change became testable after the Qwen4 work. The DFlash2 rows commit
(`d592f0fab`) cannot run on this Qwen4 artifact: its components are text, vision and MTP, with no
DFlash2 drafter, so `dflash2_` is false and the rows path is unreachable. The other candidates are
feature-scale or gated. `fe475bb02` is bit-exact: when no row moved its maximum the history factor is
exactly 1 and the rescale multiplies are skipped; this build sets no FTZ or fast-math.

- `src/ops/softmax_attention/common/causal_softmax.cuh`: `causal_warp_rescales`, the warp vote.
- `src/ops/softmax_attention/dense/causal_cache/nvfp4/tiled_mma.cuh`: the rescale loop runs under it.
- Measured with `infernix_causal_softmax_attention_bench` (d256-h24-kv4, NVFP4 KV, B=1, W=1024, cold
  L2, graph execution, 51 repetitions, six interleaved rounds, min-of-51): 8K visible keys 3,378 ± 5 µs
  before vs 3,320 ± 4 µs after (−1.7 %). 32K leaned −1.8 % but its minima scattered ±4 %, and 128K did
  not separate from the clock drift; a first round's medians for the same case moved 3.37–3.93 ms, so
  the minimum is the estimator. The claim is op-level, not end-to-end.
- `infernix_ops_attention_test softmax_attention --kv-dtype nvfp4` passes (quality mae 0.00482,
  rmse 0.00614, rel_rmse 0.0884, max_abs 0.0264), `infernix_cuda_stack_check` passes, and
  `infernix-serve` was rebuilt.

## 8. Screened-head turn boundary (2026-12-04)

A Qwen4-35B-A3B agent request degenerated into 128,000 newline tokens (4,094,654 `\n`) right after its
reasoning, at the first token of the answer/tool call; the n-gram drafter copied the newlines to the
client's 128,000-token limit. The screened LM head is approximate — a token whose row the 2-bit screen's
candidate rule drops is never rescored exactly — and it is on by the owner's speed decision ahead of its
gate (2026-10-25).

- `Qwen4ExpInstance` passes the chat template's reasoning-close token (`Frontend::output_markers()`;
  #248069 in the Qwen4-35B-A3B bundle) to the Program's options.
- `Program::screened_round` keeps the approximate head off the round that produces a request's first
  generated token and the token after the reasoning close (`screened_boundary_round`), where the answer
  or a tool call starts.
- `INFERNIX_TMP_SCREENED_TURN_BOUNDARY=0` restores the old behaviour for the A/B.
- Verified: `infernix_qwen4_exp_fast_paths_test` covers the boundary predicate; the startup debug line
  reports the bound close token (`screened head: … #248069`); a tool-call request (81 tools) and a
  reasoning request (130 reasoning tokens, then content) run normally on the patched server. The failing
  prompt itself was not reproduced (the reconstruction is 282,793 tokens against the original 299,615),
  so the rule's effect there still needs the `INFERNIX_TMP_SCREENED_TURN_BOUNDARY` A/B.

## 9. Screened verification rounds (2026-12-05)

The exact failing prompts were replayed and the boundary rule did not change the outcome: the screened
head's **verification** path is the leak. A verification round commits the drafts (n-gram copies, MTP,
trees), and it was served by the same approximate screened head as plain decode. The op's contract
guarantees the exact argmax only while its true row lies in the screen's candidate set; a draft inside
that set can therefore be accepted where the exact head would reject it, and the accepted token then
feeds the next round (the n-gram copy keeps proposing from it). Session `54bcb19f` shows the pattern:
`ngram 10,094/10,116 accepted` (99.8%) and ~630 tok/s as the answer degenerated into whitespace.

- `Program::screened_round` now uses the exact head on every verification round (`columns > 1`); the
  screened head stays on plain single-column decode and on the turn-boundary rule of §8.
- `INFERNIX_TMP_SCREENED_VERIFY=0` restores the screened verification rounds for the A/B.
- Evidence: the same 54bcb prompt (56,523 tokens) on a fresh server commits different tokens under the
  two arms (screened verification: a `mcp__comfy__set_workflow_slot` call; exact verification: a short
  text stop), which proves the screened verification changes committed tokens; the original session's
  sequence (seven prior requests) is still needed to replay the whitespace run itself.
- Cost: the screened head's MTP-3 verification gain (+3.7 % in the registry) is given up; plain decode
  keeps its +7.5 %. The registry row now scopes the fast path to plain decode.

## 10. Screened-lm-head off by default (2026-12-05)

The early-stop/whitespace degeneration was not the drafter's verification: the exact route on the same
prompt produced a coherent answer while the fast route (A4 + INT8 KV + speculation) stopped with a few
characters at the reasoning -> content boundary. The remaining approximate head on plain decode was the
`screened-lm-head` fast path, on ahead of its gate since 2026-10-25. It is now **off by default** (an
unregistered candidate, `--fast-path screened-lm-head`); the Program's boundary and verification
exclusions stay in place should it be re-enabled. The 05b436a4 prompt (42,741 tokens) on the 1M recipe
now answers coherently (`fast paths | on (12)` instead of 13); the cost is the +7.5 % plain-decode and
+3.7 % MTP-3 gains. `test_fast_paths` updated to assert the path is off by default.
