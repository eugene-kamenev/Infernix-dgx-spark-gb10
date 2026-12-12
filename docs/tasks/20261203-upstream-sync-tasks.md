# Upstream sync, 2026-12-03 (GB10 fork ↔ `wallawalla47/infernix`)

Status: continuing on branch `sync/upstream-20261203`, based on `main` at `205e3717c`; upstream
remote `https://github.com/wallawalla47/infernix.git`, `upstream/main` at `6abd9f41` (2026-12-03).
Common base `68c54356` (2026-10-05). `main` is untouched and nothing is pushed.

This round follows the 2026-11-24 campaign ([tasks](20261124-upstream-sync-campaign-tasks.md)): a
single merge is still a re-port campaign, and the fork stays on the selective fix port.

## 1. Why not a merge (re-measured)

`git merge-tree --write-tree HEAD upstream/main` (working tree untouched) reports **1,252 conflicted
files**: 624 add/add, 625 content, 6 rename. The 2026-11-24 campaign measured 1,168 at `f9c2e42c`
with a slightly different fork tip, so the window has not shrunk. Divergence from the base: 1,771
upstream commits against 995 local ones.

## 2. Ported

The first eight were already on the branch when this round started (started by the maintainer); the
last eight landed in this round.

| Local | Upstream | What landed |
|---|---|---|
| `c84a3ea9a` | `43ae5751f` | `verify_gguf_artifact` compares a padded Q8_0 matrix by its blocks |
| `fd75747e6` | `2a250d4b3` | a plain hyper-connection inject beside a Q8_0 down shares its parent |
| `daa855c84` | `27e6099c3` | a GGUF import's Q8_0 GDN output projection runs as a native projection |
| `5416a24ad` | `ec970cfcb` | the release build's three compiler warnings |
| `ece256c4f` | `90a12aad2` | every native GDN output projection of a GGUF import moves to Hugging Face order |
| `e3a0ab19c` | `97c216b9e` | grow the KV pool from the expert frames when the device refuses spare memory |
| `eddb89507` | `0d26ab816` | charge the FIFO allowance at admission, by arrival (fork's decision-lane-less variant) |
| `ade979126` | `62ea7fe31` | check the Inkling 2 KV pool against what it was sized in |
| `dde7673fa` | `963a42fcb` | prefix-cache: a supersession that does not happen passes no endpoint (clean, test included) |
| `71f78afe1` | `34b8e43c3` | qwen4_exp: a capture forgotten in flight keeps no result (adapted; upstream test needs the page-reuse path) |
| `4bcb03618` | `238117aa5` | Inkling 2: recovery forgets a drafted round and an open pause |
| `524544f93` | `5cd52267a` | Inkling 2: a pause's own endpoint creates no cached prompt tokens |
| `52cb5f372` | `8915317e7` | Inkling 2: a draft id outside the vocabulary never reaches the verify call |
| `4e2db71ad` | `d82b38114` | offloaded-moe: a silent fetch host past both bounds is reported silent (product only) |
| `4f48ffc0a` | `645b4762d` | artifact loader: safetensors member types, PEFT rank, sidecar sizes (the Windows sibling-name hunk is not ported) |
| `4725fd9ce` | `b41fde82d` | a plain hyper-connection inject beside a Q8_0 down is stored exactly (split mix; feature port through the fork's composed route) |

Two upstream fixes were already in the fork and needed no port: `029db6d0a` (Inkling 2 forgets a
cancelled pause's captures and a capture that lands after release) and `e08f327c6` (an undone
supersession restores every endpoint it displaced; `passed_by`/`passed_tick` are present).

## 3. Aborted or not applicable (this round)

- `905c9abd5` — the fork has no `--cpu-rates` option.
- `4aca6fa06` — needs the decision-lane scheduling feature and `AdmissionDecision::charges`; the
  fork's `0d26ab816` port is the id-based variant without decision lanes.
- `a2c496ced` — needs `ExpertResidency::shrink_bytes` and `program/elastic_kv.cpp`; this fork keeps
  `grow_kv` inline in `program_impl.h`.
- `0349b667e` — needs the HostExpertTier RAM-resize layer (`shrink_unpinned`, `shrink_pinned`,
  `begin_growth`), absent here.
- `1cf3fcd99` — needs `is_ggml_expert_only` and the IQ2_XXS/IQ2_XS/Q5_0 `QType`s, absent here.
- `220a55678` — per-message `output_config` is not a feature of this fork's Anthropic lowering (only the
  top-level form exists).
- `677876b8f` — needs the newer tolerant value-region reader (`find_unbalanced_parameter_close`,
  `lost_closer_before`); this fork's unclosed-value code is the older structure.
- `6bbd62ff4` — `src/serve/prefix_miss` here has no picture/content identification to extend.
- `3a043e77d` — needs the lossless noise-twin arithmetic (`bf16_noise`, `f32_noise`, `sqrt_noise`,
  `over_gap`); this fork's `noise.cuh` does not carry it.
- `d7249f3f5` — the fork's auto-context path has no such diagnostic line to reword.
- `bdad53517` — the fix guards a `std::length_error` this fork's constrained decoder never throws
  (the depth-bound predicate is upstream-only), and `test_argument_nesting_bound`, where its test
  lives, is absent.
- `9d9dd9710`, `d7b290c44`, `521eceaa1` — DSpine sources absent.
- `737949440` + `0b54f5acf` (the newest upstream) — need the RE-01 stage-1c `CallMarkers` refactor.
- `31fb96eef` — quality harness/configs absent.
- Launcher/ablate commits (`2caf06d9f`, `d5b89470a`, `0893fbac1`, `75458a81d`, `0cd2ad082`) — their
  files are absent.
- `645b4762d`'s A4 hunk (drive-qualified sibling part names) — Windows-only; this fork targets Linux
  aarch64, so only the loader's platform-neutral hunks were ported.

## 4. Verification (2026-12-03)

- `ninja -C build-native -j 20` green: server, tests and benches link.
- `infernix_cuda_stack_check` passes.
- Host tests pass: `infernix_scheduler_test`, `infernix_prefix_cache_index_test`,
  `infernix_serve_options_test`, `infernix_inkling2_chat_template_test`,
  `infernix_inkling2_dspark_config_test`, `infernix_tool_call_parser_test` (6/6).
- GPU tests, run outside the sandbox on the GB10 (`NVIDIA GB10` visible):
  `infernix_inkling2_kv_fit_test` and `infernix_qwen4_exp_prefix_state_test` pass.
- The KV-growth refusal test (`infernix_qwen4_exp_kv_growth_refusal_real_test`) was **removed as not
  suitable for GB10**: its scenario assumes a populated expert cache whose frames the growth can take (the
  WDDM 24 GiB case). On GB10 the expert cache holds 0 frames in both expert modes, so the fallback the test
  asserts is unreachable (experts on the GPU: the request completes but with 0 retries; offload: one retry,
  then the growth is refused for lack of frames). The product fix remains; it is compile-checked and has no
  real test on GB10.
- `infernix_inkling2_prefix_cache_real_test` (`INFERNIX_INKLING2_ARTIFACT`) fails at scenario 11 (SSD
  tier, 4096-token pool, 500 MiB Host tier) with the same admission message. Reproduced identically on
  `main` at `205e3717c` without any of these ports, so it is **pre-existing**, not a regression from
  this branch; scenarios 1-10 pass.
- `infernix_artifact_reader_test` passes with the new malformed-header refusals (`4f48ffc0a`).
- `infernix_hyper_connection_test` passes on the GB10, including the new split-mix oracle at
  T = 1, 5, 16, 17, 97 and 129 and the x equality with the composed mix over down alone.
- `infernix_cuda_stack_check` passes after the split-mix port.
- `tests/convert/test_ggml_import.py` could not run here (no converter Python environment with
  torch/gguf); the converter changes are `py_compile`-checked only.
- Not run: the qwen4 prefix-cache real test, the preemption real tests and the other real-artifact
  suites.

## 4b. GB10 fix found while verifying (not an upstream port)

The Inkling 2 `1m-single` preset refused its own 16.5 GiB KV pool on this GB10 with "4345 MiB of VRAM is
free" while ~90 GiB was allocatable: on unified memory `cudaMemGetInfo` reports only `MemFree`, and tens of
GiB of reclaimable file cache sit in the same LPDDR5X pool (an allocation there succeeds by evicting it).
`inkling2_kv_fit_bytes` now adds the snapshot's reclaimable pool on integrated GPUs, as the Qwen4Exp start
already does, and the refusals say "allocatable". Verified: the preset starts (KV pool 1,048,640 tokens,
engine ready, listening on 127.0.0.1:8099) and `infernix_inkling2_kv_fit_test` covers the integrated and
discrete cases.

## 5. Next (not done)

No GB10-relevant upstream fix from the triaged set remains unported: `b41fde82d` landed as
`4725fd9ce`, composed through the fork's GB10 hyper-connection route (no bf16_p12 decode, no a8-encoded
mix, both absent here) with its ops oracle and the exact-inject convert case.

Feature-scale, not a cherry-pick: `737949440`/`0b54f5acf` (RE-01 stage 1c `CallMarkers`, the newest
upstream).

Left out as not GB10-specific: `b04106804` (the exact NVIDIA 27B conversion recipe), the launcher and
ablation CLIs, and the Windows-only hunk above.

Gated by features/layers absent here: `130b112be` (thinking budget; serve features), `220a55678`,
`677876b8f`, `6bbd62ff4`, `3a043e77d`, `0349b667e`/`a2c496ced` (Host-tier resize, `shrink_bytes`),
`905c9abd5`, `4aca6fa06`, DSpine/ablate/launcher/quality.

The layer ports (prefix-cache Host/SSD, offload RAM resize, `CallShape`/`memoized`) remain the
prerequisites for the gated fixes, as recorded in the 2026-11-24 campaign (§6).

## 6. 2026-12-04 triage (`upstream/main` `b1e891cb4`)

This round fetched `origin` (eugene) and merged `origin/main` into `main` (`20a72bf5a`, six conflicts),
then triaged the 28 commits on `upstream/main` after `7ff7dee2e` (the docs follow-up of `737949440` and
`0b54f5acf`, aborted in §3). The upstream history still diverges
from the merge base `68c54356` (2026-10-05), so a merge remains a re-port campaign (the 2026-12-03
round measured 1,252 conflicted files); every candidate is evaluated by diff.

**Ported: none.** The round's product work is feature-scale or off the GB10 path:

- PR #96 loop adapters (`36a02f602`, `0497a32fe`, `b3148062d`, `60b300cd7`) — runtime loop depth for the
  Qwen3.8-27B loop checkpoints, a new capability and Op set; not a fix for this fork.
- PR #97 multiplicity miss planner (`dfd93b977`, `1c297bff2`, `faf6ee23b`, `6a3b83ccb`) — host/SSD
  expert-miss planning for `qwen4_exp`; GB10 keeps the routed experts device-resident (0 expert frames),
  so the planner changes no GB10 route.
- `861936e94` — SSD-tier fetch-stall diagnostic; the tier is not on the GB10 path and the commit states
  the cause is not established.
- `fe475bb02` — NVFP4 tiled prompt attention rescale skip; upstream measured −0.30..+0.11 % (flat), and
  the fork's NVFP4 prompt kernel is eugene's GB10 revision, so that evidence did not transfer. Tested on
  this GB10 afterwards (§10) and ported: bit-exact, 1.7 % faster at 8K visible keys.
- `eca094f44` — Qwen3.5 mask-slot reuse, a perf-only change in a grammar path the fork does not share.
- `629da4648` (per-request latency statistics) and `d7dfe1959` (vLLM `stop_token_ids`,
  `include_stop_str_in_output`) — serve features, not required by this fork's product contract.
- `c6315c3cc`, `019a65ad2`, `183692e73`, `cf69ef04b`, `f3224db91` — RE-01 tool-framing refactor and its
  stage-2 fixes; they need `CallMarkers`/`CallFramingTable` and `--tool-parameter-names`, which this fork
  does not carry (the gate recorded in §5).
- The remaining commits are tests, bench, launcher output or docs.

## 7. Sync workflow for the coming rounds (agreed 2026-12-03)

1. `wallawalla47/infernix` advances: fetch `upstream`, triage its commits (fix vs feature/layer), port
   the applicable fixes onto the fork's `main` (cherry-pick, adapt the tests, build and run the
   affected gates).
2. `eugene-kamenev/Infernix-dgx-spark-gb10` is the PR target: the PR branch is based on
   `origin/main` (eugene) and carries only the fixes eugene does not have yet — no presets,
   launchers, campaign docs or test scaffolding. It is pushed to `agostino-code` and opened as a PR.
3. `eugene-kamenev` advances (its own work or a merged PR): fetch `origin`, merge `origin/main` into
   the fork's `main` (bringing eugene's work in), then rebase the next PR branch on `origin/main`,
   dropping the fixes eugene already carries.
4. Keep the fork's refs minimal: `main` (integration) plus the current PR branch.

## 8. 2026-12-04 follow-up triage (`upstream/main` `ea63078fe`)

Fetched after the Qwen4-35B-A3B merge. The Qwen4 feature chain (`1106e5970` through `dd5eec17d`)
is already included in the eugene merge at `20a72bf5a` in GB10-adapted form (`2c52f07cc` plus the
artifact/preset work); do not cherry-pick its duplicate upstream commits. The new candidates are:

- **Not ported:** `d6da946f1` and its prerequisite `c542f7b09` repair/diagnose the SSD expert tier.
  Qwen4-35B-A3B keeps all routed experts resident on GB10, and the 35B preset forces that route;
  Flash-Next does too. No GB10 execution route reaches this race.
- **Not ported:** `5f3d78556` fixes a deferred grammar-compile queue in the newer upstream text
  compiler. This fork does not carry its `CallMarkers`/new compiler refactor, so it is not an
  isolated safe port.
- **Not ported:** `284788420` is a Qwen3.5 tool-call parser fix behind the same RE-01 framing
  refactor; `ea63078fe` is test-output-only.

No additional upstream commit applies directly to a GB10-resident Qwen4 path in this fetch. The
Qwen4 artifact itself is downloaded from eugene and its launchers/download checker are owned by this
fork, not upstream ports.

## 9. 2026-12-04 second triage (`upstream/main` `99bdee19b`)

`origin` (eugene) was fetched again: no commit after `90a49a5a0`, which the merge `20a72bf5a` already
carries. `upstream/main` advanced from `ea63078fe` to `99bdee19b` (13 commits, two of them merges).
Triage by diff:

**Ported: `4441d98c8`** — per-token rates of a response that ran server-side tools (#98). The bug was
present here: `combine_round_outcomes` summed the generations' `generation_wall_seconds`, while
`metrics_json.cpp` divided the response's summed `output_tokens - 1` by that wall; `completion_timings.h`,
`console_stats.cpp` and `operational_log.cpp` did the same. Two generations of three tokens over 40 ms
each read 16 ms/token instead of 20. The port adds `GenerationOutcome::merged_output_intervals` and
`output_token_intervals()`, accumulates them in `combine_round_outcomes`, passes the interval count to
`make_completion_timings`, and reads it in the metrics row, the console sample, the request-done record
and both protocol responses (Chat Completions and Messages share `outcome_timings`).

**Not worth porting: `bee54599c`** — resident experts report the graph reserve their plan kept. Here the
Qwen4Exp Program leaves `sizing_` default-constructed when the experts stay device-resident, so the
debug `VRAM ledger` line prints `reserve 0 (N graphs)` although the engine plan keeps
`internal_reserve(device_plan.graph_bound, ...)`. The upstream symptom, the "CUDA graphs used ... the KV
sizing allowed 0 B" warning, cannot fire on this fork: the Qwen4Exp `memory_summary()` never fills
`cuda_graph_allowance_bytes` or `cuda_graph_measured_bytes`, so both read 0, and the fix changes no
allocation. With the default log level it would change nothing observable.

**Feature-scale, deferred: `d592f0fab`** — dflash2-rows, DFlash2 rounds of two to four rows on resident
experts (and `82fa6c036` for its cards). 460 lines across the Qwen4Exp fast-path registry, Program
rounds, graph capture and plan ordering, with RTX 5090 measurements (two to eight lanes, −5 % to −17 %
wall). The candidate with the largest potential on this fork's multi-lane Qwen4 serving; like PR
#96/#97 it needs its own GB10 A/B, not a selective fix port.

Not applicable:

- `03b4940b9` — the fork already passes the host reciprocals to the target
  (`base_reciprocal.to(target)` in `tools/convert/quantization/groupwise.py`); only upstream's test
  parametrization differs.
- `042f92c33` — the fork's `tool_call_parser.cpp`/`tool_call_rules.cpp` have no `given()`.
- `d0d28c71a` — `engine_compare` (quality harness); the fork's `tools/quality` does not carry it and none
  of its routes need it.
- `5d067c68d`, `82fa6c036`, `a93ef62da` — the launcher, the Qwen4 model cards and the Flash-Next survey
  describe upstream artifacts this fork does not carry.
- `99bdee19b`, `e4be7d332`, `e5a764a88` — `launcher_check`/Usage fixes in the absent launcher.
- `eb3cfa365`, `27b43b933` — merges of `origin/main` only.

`4441d98c8` is the round's fix; §10 adds `fe475bb02` after its GB10 measurement. The Qwen4 artifact,
its presets and the downloader remain this fork's own work.

## 10. 2026-12-04 GB10 test of `fe475bb02` (NVFP4 prompt attention)

The DFlash2 rows commit (`d592f0fab`) is not testable on this fork's Qwen4 artifact: its components are
text, vision and MTP, with no DFlash2 drafter, so `dflash2_` is false and the rows path is unreachable.
That left `fe475bb02`, the bit-exact rescale skip, as the one portable kernel change.

Ported: `causal_warp_rescales` in `common/causal_softmax.cuh`, and the rescale loop guarded in
`dense/causal_cache/nvfp4/tiled_mma.cuh`. Bit-exact by construction: the factor is exactly 1 when no row
moved its maximum, and this build sets no FTZ or fast-math, so `x * 1` is `x`.

Measured on the GB10 with `infernix_causal_softmax_attention_bench` (d256-h24-kv4, NVFP4 KV, B=1,
W=1024, cold L2, CUDA-graph execution, 51 repetitions, six interleaved rounds): min-of-51 at 8K visible
keys 3,378 ± 5 µs before vs 3,320 ± 4 µs after (−1.7 %); 32K leaned −1.8 % but its minima scattered ±4 %;
128K did not separate from the clock drift. A first round's medians for the same case moved
3.37–3.93 ms, so the minimum is the estimator, not the median. The claim is op-level, not end-to-end.

`infernix_ops_attention_test softmax_attention --kv-dtype nvfp4` passes (quality mae 0.00482,
rmse 0.00614, rel_rmse 0.0884, max_abs 0.0264), `infernix_cuda_stack_check` passes, and `infernix-serve`
was rebuilt.
