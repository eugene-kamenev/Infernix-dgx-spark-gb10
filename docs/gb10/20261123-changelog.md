# GB10 (`sm_121a`) Changelog — 2026-11-23 (Serving decode share: first-class policy, QW1)

## 1. Commit Range & Accounting

- **Base commit:** `ad1f9f94` (`origin/main`, `chore: README.md correct ngram cache size`). Changes are
  in the working tree; no commit was created.
- **Combined working-tree delta** (source, tests, docs; `cuda-kernel-toolkit/` untouched and excluded):
  `11` files, `+84 / -32` counting the changes against `ad1f9f94` before this changelog and the
  audit/roadmap document (untracked: `docs/tasks/20261123-gb10-competitive-audit-and-roadmap-tasks.md`
  and this file). The pre-existing unstaged `tools/run_server.sh` edit is not part of this change.
- **Ratchet gate:** no CUDA source or kernel changed; `infernix_cuda_stack_check` is not affected.

## 2. Architectural Rationale ("Why")

The GB10 target determines why this belongs in the engine rather than in a deployment wrapper:

1. **Decode starvation is a measured serving failure.** With one worker, one stream and one prefill
   call per round, any lane's prompt prefill suppresses the decode batch entirely
   (`engine_core.h` `has_tail_prefill_ready`). On GB10 (48 SMs, ~247.6 GB/s sustained LPDDR5X) a
   22,063-token prompt prefills in ~5.7–6.2 s at 3.6–3.9 k tok/s, so every resident stream froze for
   that whole window before this change.
2. **The fix must stay bit-invariant.** The scheduler's decode share interleaves whole execution units
   only, so the chunk grid, speculative acceptance and every output bit are unchanged; it moves wall
   time between a long prompt and the resident decoders, nothing else. That is why it can be a default
   rather than a fast path.
3. **The trade is explicit and small.** Measured on this host: serve default `0.5` cuts the resident
   stream's maximum gap from 5.73 s to 3.30 s (+50 % resident output during ingestion) at +2.0 s
   new-request TTFT, with identical output; `--decode-share 0` restores the old behaviour.
4. **Serving has 4 lanes by default**, so a decode share default of 0.5 matters for real deployments;
   the previous help/`docs/serving.md` text claiming a default of 1 was stale (the parse default was
   always 4).
5. **`--prefill-chunk 4096` remains documented, not defaulted:** it bounds the worst gap further
   (3.30 s → 1.28 s in the earlier sweep) but costs ~8 % prefill throughput; that is a per-deployment
   product choice, not an engine invariant.

## 3. Subsystem Breakdown

### Core / runtime (`include/`, `src/runtime/`, `src/core/`)

- `M include/infernix/types.h`: `EngineOptions::decode_share` and
  `decode_share_min_remaining_tokens` with the unit-whole bit-invariance contract in the comment.
- `M src/runtime/engine/engine_core.h`: `decode_share_from_environment()` replaced by
  `decode_share_from_options(const EngineOptions&)`; constructor installs the option; the environment
  is no longer read.
- `M src/runtime/engine/model_instance.cpp`: `validate_engine_options` rejects a share outside [0,1]
  with `Engine decode_share must be in [0,1]`.
- `M src/runtime/engine/scheduler.h`: comment now names the option and the serve flag instead of the
  temporary switches (behaviour unchanged).
- `M src/core/temporary_switches.cpp`: removed the `INFERNIX_TMP_DECODE_SHARE` and
  `INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS` registrations; the decision is made, so the switches are
  gone. `INFERNIX_TMP_DECODE_SHARE_WALK_TOKENS` (a different Qwen4Exp walk experiment) stays.

### Serving (`src/serve/`)

- `M src/serve/serve_options.h`: `std::optional<double> decode_share` (unset keeps the policy
  default).
- `M src/serve/serve_options.cpp`: `--decode-share S` arity, parsing with `[0,1]` validation, a
  `--config` key, the serve default (`0.5` when `max_concurrency > 1`, else `0`), help text, and the
  corrected `--max-concurrency` default (`4`).
- `M src/serve/generation_service.cpp`: maps the serve option into `EngineOptions::decode_share`.

### Tests

- `M tests/test_serve_options.cpp`: serve default 0.5 / single-lane 0 / explicit 0, 1, 0.25 /
  rejection of 1.5 / `--config` key. The existing "every help option is a `--config` key with the
  command line's arity" check covers the new flag automatically.

### Documentation

- `M docs/serving.md`: `--max-concurrency` default corrected to 4; new `--decode-share` row with the
  measured trade and the mixed-traffic preset.
- `M docs/maintainer/resource-scheduling-and-context-cache.md`: the decode-share paragraph now names
  `EngineOptions::decode_share` / `infernix-serve --decode-share` and records the GB10 measurement.
- `A docs/tasks/20261123-gb10-competitive-audit-and-roadmap-tasks.md`: the competitive audit, gap
  matrix, prioritized roadmap and measurement campaign this change implements (QW1).

## 4. Verification & Benchmark Summary

- **Unit:** `infernix_serve_options_test` ok (including the new decode-share cases),
  `infernix_scheduler_test` ok, `infernix_cli_options_test` exit 0; the help/`--config` arity check
  passes with the new option.
- **Serving A/B on GB10** (22,063-token prompt inserted beside a 68-token-prompt resident decoder;
  `max_concurrency 4`, chunk 12,288, INT8 KV, MTP+ngram, greedy seed fixed):

  | Arm | resident max gap | resident output during ingestion | new-request TTFT | output SHA |
  |---|---|---|---|---|
  | new default (`decode_share = 0.5`) | 3.30 s | 809 chars | 7.71 s | `d2bb7e45…` |
  | `--decode-share 0` | 5.73 s | 541 chars | 5.72 s | `d2bb7e45…` |

- **Engine benchmarks, unrelated workload unchanged** (`-pg 2048,128`, c1): plain 49.3 tok/s and
  20.29 ms/round (previous session 46.4 / 21.57); MTP auto+ngram 236.4 tok/s, 77.54 ms/round,
  acceptance 0.945 (previous session 217 tok/s, 84.5 ms, acceptance 0.945). The acceptance and round
  counts are identical; the small tok/s differences are run-to-run clock variance across sessions, and
  the engine default (`EngineOptions::decode_share = 0`) leaves the benchmark path unchanged.
- **Known gaps:** no `ncu`/GPU-metrics DRAM counters were available in this environment
  (`ERR_NVGPUCTRPERM`); the ITL figures are SSE-event gaps (MTP commits 1–3 tokens per event), so they
  are lower bounds on token-level gaps. The measurements are single-host, one artifact.

## 5. Rebase Conflict Resolution Policy

- **Preserve** `EngineOptions::decode_share` / `decode_share_min_remaining_tokens`, the
  `decode_share_from_options` wiring, and the serve default `0.5` when `max_concurrency > 1`;
  do not reintroduce `INFERNIX_TMP_DECODE_SHARE*`.
- **Preserve** the unit-whole invariant: any upstream change that would split a prefill unit to honour
  the share changes output bits and must not be merged as an equivalent.
- **Accept** upstream scheduler/HTTP refactors around the call sites, re-running
  `infernix_scheduler_test` and `infernix_serve_options_test`; keep the corrected
  `--max-concurrency` default (4) in help and docs over stale text.
- **Keep** `--prefill-chunk` at the model default; a deployment that wants the 1.28 s worst case uses
  the documented `--prefill-chunk 4096` preset.

---

## Addendum — CU1b layer-stepped prefill prototype (commits `ab826d68`..`6dff3d27`)

### 1. Commit Range & Accounting

- **Commit range:** `ab826d68` (`test(qwen4_exp): verify layer-stepped prefill matches the whole
  call`) through `6dff3d27` (`perf(qwen4_exp): skip head projection on intermediate layer-steps`), on
  top of the QW1 commits above.
- **Delta:** `4` files, `+512 / -61` (excluding `cuda-kernel-toolkit/`):
  `src/models/qwen4_exp/program/program_impl.h` (+378/-61 effective), `tests/models/qwen4_exp/
  test_forward_real.cpp` (+101), `src/core/temporary_switches.cpp` (+6), and the audit/roadmap doc
  (+88). No default, CLI, serving or artifact behaviour changes; the prototype is behind
  `INFERNIX_TMP_LAYER_STEP_PREFILL` (layer count) and `INFERNIX_TMP_LAYER_STEP_PARTIAL` (debug only).

### 2. Architectural Rationale ("Why")

Decode on GB10 is bandwidth-bound and the mixed-load gap is bounded by the prefill call width
(§4.2 of the roadmap). Layer-stepped prefill keeps the chunk's weight amortization but yields between
layer groups, so the existing `decode_share` can interleave decode rounds at ~83 ms per layer step
instead of a whole 12,288-token call (~3.45 s). The step decomposition must be bit-identical (whole
layer units, external residual), and `Forward::begin_call/embed/layer/finish` already composes
`run()` bit for bit (the streamed-expert harness uses the same composition).

### 3. Subsystem Breakdown

- `M tests/models/qwen4_exp/test_forward_real.cpp` — `TOKENS --layer-steps K`: same prefill as one
  `Forward::run` and as K-layer steps on separate state/KV harnesses, logits compared bit for bit;
  warm-up call so the printed times are not first-use cost.
- `M src/models/qwen4_exp/program/program_impl.h` — `forward_call` split into `prepare_forward`
  (batch assembly from any io image, consuming `next_waits_`) + launch; `PreparedCall`/`StepCall`
  state, private io copy + shared residual allocation (only when the switch is set), `step_chunk`
  rebasing of the MTP chunk, `step_start`/`step_advance`/`step_abandon`, shared
  `complete_prefill_call` tail, PLE rows staged without the mapped cache, `logits = nullptr` on
  intermediate calls, debug diagnostics; `B`+`T` free path unchanged.
- `M src/core/temporary_switches.cpp` — the two debug switches, registered.
- `M docs/tasks/20261123-gb10-competitive-audit-and-roadmap-tasks.md` — feasibility, stage results,
  isolation evidence, open defect, next steps.

### 4. Verification & Measurement Summary

- Forward-level: 64 tokens K=1/K=4, 256 tokens K=8, 512 tokens K=4 → **0 differing logits**, same
  top-1; warm 512-token prefill 422.9 ms whole vs 430.7 ms in 4-layer steps (**+1.8 %** at 12
  boundaries). The default prefill/decode checks still pass.
- Program-level, whole call through the step plumbing (`steps >= 48`): identical 96-token output and
  usage with and without MTP (acceptance 75/80, ngram 9/10 identical), TTFT within noise.
- Single-request reproducible route, 8-layer steps (`PARTIAL=1`): one-chunk and two-chunk prompts
  deliver the identical full message (reasoning 245/245 and 238/238); prefill −1.5…−6.4 %.
- Mixed load (22k prompt beside a resident decoder): resident max gap **3.45 s → 0.66–0.78 s**
  (−81 %), new-request TTFT unchanged.
- **Open defect, hence not enabled:** with the resident decoder, the reproducible-route A/B shows the
  baseline deterministic twice but the stepped arms differing from it and from each other
  (`5ed66a36…` vs `b871c1b8…`), i.e. a timing-dependent cross-lane shared-state race. The debug arm
  `INFERNIX_TMP_LAYER_STEP_PARTIAL=1` must not be used in serving.
- CPU: `infernix_serve_options_test`, `infernix_scheduler_test` pass; `infernix-serve` builds.

### 5. Rebase Conflict Resolution Policy (CU1b)

- **Preserve** the `prepare_forward`/`forward_call` split and the `PreparedCall` borrow contract (the
  batch points into the caller's io image; gather/compact structures live beside it).
- **Preserve** whole-call layer stepping (`steps >= layers`) and its bit-identity; keep the partial
  path gated until the cross-lane race is fixed and re-measured.
- **Accept** upstream Forward/scheduler refactors around these call sites, re-running the
  `--layer-steps` test and the single-request + mixed-load A/Bs.
- **Do not** re-enable the mapped-cache PLE gather inside a stepped call (its pins are unpinned by
  decode rounds between steps); **do not** drop the per-step device wait before a workspace reset.


---

## Addendum 2 — CU1b layer-stepped prefill promotion (commits after `3e5c1e68`)

### 1. Commit Range & Accounting

Promotion of the layer-stepped prefill measured in Addendum 1: `EngineOptions::prefill_layer_steps`,
its `ProgramOptions` field and instance mapping, `infernix-serve --prefill-layer-steps N` (opt-in,
default 0), the removal of the `INFERNIX_TMP_LAYER_STEP_*` temporary switches, serve-option tests and
docs. No default route changes.

### 2. Architectural Rationale ("Why")

The resident-gap win measured with the prototype (4.2 s → 0.75 s beside a 22k-token prompt, output
unchanged) is only reachable through real Engine units, so the seam belongs to `EngineOptions` like
`decode_share` and `prefill_chunk`, not an environment switch. The default stays 0 because the
reproducible route in this build is already schedule-dependent (its output changes with
`--decode-share` alone), so the option cannot yet be default-on without weakening that contract.

### 3. Subsystem Breakdown

- `M include/infernix/types.h` — `EngineOptions::prefill_layer_steps` with the measured rationale.
- `M src/models/qwen4_exp/program/program.h`, `src/runtime/engine/qwen4_exp_instance.cpp`,
  `src/models/qwen4_exp/program/program_impl.h` — option field, mapping, and the stepped path reading
  the option (no temporary switches; per-step device drain retained — removing it changed the
  resident output, so it is required).
- `M src/serve/serve_options.{h,cpp}`, `src/serve/generation_service.cpp`, `tests/test_serve_options.cpp`
  — `--prefill-layer-steps` (arity, 0..64, `--config` key, help), opt-in default 0, tests.
- `M docs/serving.md`, this roadmap — measured behaviour and the opt-in decision.

### 4. Verification & Measurement Summary

- 5-run reproducible mixed A/B: resident max gap 4,181–4,222 ms (whole call) vs **752–782 ms**
  (8 layers), same resident SHA `09d4bd79…`; new-request TTFT 9.0 s vs 9.7 s.
- Lone-request cost: prefill 2.74–2.82 → 2.32–2.38 k tok/s (−14…−16 %), TTFT 1.9 → 2.0 s.
- Serve-option tests pass; no default route changes (0 keeps the ordinary call).
- Open: a captured diverging run (debug logging) shows identical step traces to a good run and an
  identical text prefix up to char 504, i.e. a content divergence, not a scheduling pattern; skipping
  the prefix-cache publication was not a sufficient cause (one 8/8-clean set, then a divergence) and
  was reverted. Outliers seen: `66a92a9f…` (1,105 chars), `f9f2da3f…` (1,261). A dedicated invariance probe gives
  the same resident output alone, beside the neighbour, across `--decode-share 0/0.5/1`, and streamed
  with/without the steps, so the earlier "route is already schedule-dependent" suspicion did not
  reproduce; the rare divergence stays unexplained and the option stays opt-in.

### 5. Rebase Conflict Resolution Policy (addendum)

- Keep the option plumbing (`EngineOptions` → `ProgramOptions` → `ProgramImpl::step_layers_`); do not
  reintroduce environment switches for it.
- Keep the per-step device drain: it is correctness-critical (removing it changes another lane's
  output) even though it costs part of the prefill overhead.
- Keep the serve default 0 until the reproducible route is scheduling-invariant; re-measure the
  default decision then.


### 6. Final status (2026-11-23)

CU1b is delivered as an opt-in option (`--prefill-layer-steps`, default 0): the dominant cross-lane
defect is fixed and the measured mixed-load win is −82 % resident gap with bit-identical output in the
five-run set, at a 14–16 % lone-request prefill cost. A rare resident-output divergence (captured under
debug logging, identical step trace, outliers `66a92a9f…`/`f9f2da3f…`, ~1/5 at normal logging) remains
unexplained and keeps the default at 0; the next investigation is per-round hashing of the resident
lane's KV/GDN state in a captured outlier. KV-depth and draft-correlation campaigns are documented in
roadmap §4.4/§4.6 with their default decisions, and shared-prefix reuse (§4.5) needs no work.
