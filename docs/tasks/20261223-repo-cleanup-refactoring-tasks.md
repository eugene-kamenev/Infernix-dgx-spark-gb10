# Repository cleanup and unused-kernel removal plan — 2026-12-23

## Goal

Remove all code that no supported architecture, Engine route, or public Op contract can reach, then
reorganize the remaining kernel surface so ownership, dispatch and tests are unambiguous. The end
state is a smaller repository that still builds every configured product/test/bench target and keeps
the numerical contracts of every live route intact.

Completion means:

- Every source file under `src/`, `include/` and `tests/` is either referenced by a configured target,
  deliberately retained as an external dependency/third-party file, or deleted.
- Every compiled CUDA kernel is reachable from a supported model + Engine route, or is explicitly
  retained as a tested public Op/benchmark-only kernel with a recorded reason.
- No orphan public header, no unregistered shape source, no duplicate CMake source entry and no
  unregistered test source remains.
- CMake configure/build and the affected CTest suites pass for the configured presets; the stack
  ratchet gate is unchanged or better.
- The removal/simplification reduces the number of compiled translation units/kernels and reports
  the measured build-time/source-size change. No runtime-speed claim is made without measurement.

## Baseline

- Branch: `main` at `26e944067` (fork `main`), which is Eugene's `82500f473` cherry-picked onto the
  fork's own NemoChonk/DFlash2 implementation.
- Eugene's `origin/main` has two commits absent as commits from this history:
  `f3759fd8a` (parallel DFlash2 implementation, effectively covered by fork PR #36) and
  `82500f473` (already cherry-picked). A mechanical merge of `f3759fd8a` is not part of this cleanup.
- Current supported model families are registered by `src/models/registry.cpp`: Qwen3.5 dense/MoE,
  Qwen4Exp/Qwen4Moe (`qwen4_exp`), Inkling2Loop, NemoChonk and MuseGlimmer.
- The plan covers cleanup only. No live model mathematics, protocol behavior, recipe format or
  external API is changed unless a separate task authorizes it.

## Preliminary findings (evidence from the current tree)

These are candidates confirmed by absence from configured build manifests or by having no product
caller. They are not yet deleted; each still needs the confirmation step listed below.

| Area | Finding | Evidence | Initial disposition |
|---|---|---|---|
| CUDA kernel header | `src/ops/linear/bf16_p12/bf16_p12_rd.cuh` is unreferenced | no file includes it; absent from build inputs | delete after confirming no generated/out-of-tree consumer |
| Op subsystem | `src/ops/linear_attention/kimi_delta_attention/*` is test/benchmark-only | only its own wrapper, `tests/ops/test_kimi_delta_attention.cpp` and `bench/ops/kimi_delta_attention_bench.cu` use it; no registered architecture calls it | remove op, manifest entries, test and bench entries; re-run CMake configure |
| Public header | `include/infernix/ops/dspine.h` is unreferenced | no implementation or caller; DSpine2 has its own `dspine2.h` | delete; verify no downstream include |
| NVFP4 shape sources | six shape TUs are on disk but absent from every build target: `n2048_k10240.cu`, `n2048_k2048.cu`, `n2048_k6144.cu`, `n2048_k8192.cu`, `n32768_k2048.cu`, `n98304_k2048.cu` | CMake manifest and Ninja build graph omit them | verify they are not required by a supported artifact recipe, then delete |
| CMake manifests | duplicate source entries in `src/ops/basic_sources.cmake` (26 files) and `src/models/muse_glimmer/sources.cmake`; duplicate Q8 shape entries in `src/ops/linear/q8/sources.cmake` | repeated paths in target source lists | deduplicate in a no-functional-change commit |
| Orphan implementation files | `src/models/inkling2/program/program_setup.cpp`, `src/models/qwen3_5/program/dynamic_ablation.cpp`, `src/runtime/engine/instance_common.cpp`, `src/runtime/contract/option_table.cpp`, `src/runtime/expert_offload/prefix_pressure.cpp`, `src/core/dxcore_adapter.cpp` are not in CMake targets | absent from configured target manifests; some are superseded by `program.cpp`/link shim implementations | audit ownership and either wire deliberately or delete; do not delete blind where a link shim/stub may hide an unfinished port |
| Unregistered test source | `tests/models/qwen3_5/test_engine_dynamic_ablation_real.cpp` is not registered in any test manifest | no CMake reference; corresponding feature source is also unbuilt | decide whether the feature is dead; if dead remove test, source and docs references together |
| Launcher tree | Removed in the follow-up cleanup: it was not wired into the top-level CMake, lacked 28 of its 32 sources, and was referenced only by its docs, tests, packaging and web assets | build graph + source audit + product decision | deleted with its docs, tests, web assets and packaging references |

## Deletion rules

1. A file is removed only when the build graph and a symbol/entry-point audit both show no live
   consumer. Grep alone is not sufficient: templates, dispatch tables, function pointers, `dlopen`
   names and generated CMake lists must be checked.
2. Live product routes are determined from `src/models/registry.cpp` and the actual execution/fast-path
   selection for those families, not from benchmark names or old docs.
3. Public Op contracts retained for one model are not deleted merely because only one caller exists.
   Deleting a public Op requires removing its header, implementation, manifest entry, tests,
   benchmark entry and documentation references in the same change.
4. GB10-specific kernels, the lossless route, and supported KV/quant formats are retained while they
   are registered for a supported route. Do not treat "not exercised by the current local artifact"
   as dead.
5. Tests that qualify a live Op remain. Tests and benchmarks for deleted Ops are deleted with the Op.
6. Each change is one reviewable logical removal/cleanup; no mixed numerical change and no mass
   rewrite. Conventional Commit subjects in lowercase.

## Execution phases

### Phase 0 — Freeze the inventory

- Record configured presets/targets and the current compiled-TU/kernel inventory.
- Add a small, read-only audit script (or documented command) that:
  - compares `src/**/*.{cu,cpp,cuh,h}` against sources referenced by all configured targets;
  - reports duplicate source paths in every `*.cmake`;
  - reports unregistered test sources and public Op headers with no non-test caller;
  - lists per-shape kernel registration entries versus registered dispatch tables.
- Run the current default build and affected CPU tests before deleting anything.

### Phase 1 — Safe structural cleanup

- Delete the unreferenced BF16_P12 route header if confirmed.
- Deduplicate `basic_sources.cmake`, `q8/sources.cmake` and other repeated manifest entries.
- Remove unregistered NVFP4 shape TUs after checking converter-supported shapes and runtime dispatch.
- Remove dead headers/tests only after their owning implementation decision.
- Gate: CMake reconfigure + full default build; `git diff --check`; no source list duplicate warnings.

### Phase 2 — Remove dead Op subsystems

- Remove `kimi_delta_attention` implementation, header, manifests, test and benchmark.
- Resolve the old DSpine header against DSpine2; keep only the live DSpine2 contract.
- Resolve orphan model/runtime implementation files (wire or delete with owner confirmation).
- Gate: build all configured targets; update docs/tests that mention removed Ops; verify no
  unresolved symbol or stale target remains.

### Phase 3 — Reachability audit of the compiled kernel surface

For each Op family under `src/ops/`:

- Map public entry points to wrappers/launchers and then to model call sites.
- Map shape-specialized kernel registration tables to the parameter shapes admitted by supported
  model configs and artifact recipes. Mark entries reachable only from deleted shapes.
- Check conditional routes: quant formats, KV formats, fast paths, lossless route, speculative/draft
  backends, vision paths, and offloaded/resident MoE variants.
- Produce a per-family table: live entry points, test-only entry points, dead entry points and
  retained reasons. Review that table before deleting compiled branches.

### Phase 4 — Remove or merge obsolete kernels and routes

- Delete completely unreachable kernels/headers and their dispatch branches.
- Collapse duplicate shape/kernel instantiations that serve the same live contract where the
  unsupported duplicate is not a measured route.
- Remove obsolete compatibility branches only when the corresponding unit/regression test and
  product contract are also retired.
- Keep tuned GB10 routes and public numerical semantics unchanged. If a remaining kernel is a
  different implementation of the same Op, retain it only if the dispatch policy and benchmark/tests
  show it is an enabled route; otherwise remove the dead variant.
- Gate: build + op oracle tests for every live Op touched, plus real-artifact smoke where available.

### Phase 5 — Reorganize the remaining ownership surface

- Make `sources.cmake` manifests the single source of truth; every source file belongs to exactly
  one target.
- Remove stale duplicate declarations/aliases and empty directories.
- Align docs (including this task list and any architecture/kernel references) with the final tree.
- Do not introduce generic kernel frameworks, runtime dispatch engines or family base classes; this
  cleanup reduces the explicit supported set rather than adding abstraction.

## Verification gates

Run the gates that match the change; report skipped gates and why.

| Change | Required checks |
|---|---|
| Manifest/header/test deletion | CMake configure, build affected/default targets, `ctest` for affected tests, `git diff --check` |
| CUDA kernel/Op deletion | compile affected targets, independent oracle tests for remaining live Ops, `infernix_cuda_stack_check` where applicable |
| Dispatch/shape-table change | target/unknown encoding regression and shape-dispatch tests; no change to live route bits |
| Full cleanup batch | default build, full configured CTest selection, real-artifact tests when artifacts/GPU exist, stack ratchet, stale-reference grep |
| Docs | affected links/references and `git diff --check` |

Environment limitation in this workspace: no working GPU/NVML and no PyTorch-enabled Python environment
were available during the preceding commit verification. GPU/real-artifact and converter-test gates
must run on the target GB10 host before claiming those parts verified.

## Open decisions

- Resolved: the launcher (`src/launcher`, `apps/launcher`) was confirmed unused/incomplete on this
  branch and removed with its docs, tests, web assets and packaging references.
- Are VQ2/K4V2 remnants and old fast-path comments still part of a supported format/runtime contract?
  Audit actual registry/dispatch use before removing code or comments.
- Are any public Ops intentionally supported for external/out-of-tree callers despite having only
  test/benchmark callers here? The local project contract treats this as a local product; resolve
  explicitly before deletion.

## Progress log

- 2026-12-23: plan created from a preliminary build-graph/reference inventory; no cleanup deletion
  applied.
- 2026-12-23: removed the dead `kimi_delta_attention`, `gdp_prepare`, `mxfp4_dequant`, and
  `direction_cut` Op implementations; removed unreferenced `dspine.h`, `bf16_p12_rd.cuh`,
  `cuda_diagnostics.h`, `dynamic_lora_options.h`, `ngram_tree.h`, orphan model/runtime sources and
  unregistered shape TUs; removed dead wrapper entry points (`column_accumulate`,
  `mxfp4_moe_token`, `increment_licensed_token_counts`, unused LoRA/BF16-P12 helpers and the
  never-implemented dense-MLP header declarations); deduplicated `basic_sources.cmake` and
  `q8/sources.cmake`. Registered the previously unregistered ablate-sidecar test; removed the
  disabled Muse video-codec reference test and its `#if 0` residue. Built every configured target
  (247 targets including all tests and benchmarks). CPU tests `infernix_artifact_ablate_sidecar_test`
  (95 checks) and `infernix_nemochonk_fast_paths_test` pass. GPU/real-artifact tests remain pending
  on the target GB10 host. The unwired, incomplete launcher tree was removed with its docs, tests,
  web assets and packaging references.
- 2026-12-23: DGX Spark/N1X-only refactor: the build now rejects every CUDA architecture except
  `sm_121a` (including `sm_120a`) and rejects non-aarch64 hosts (Linux aarch64 and Windows ARM64
  are admitted); the RTX 5090 context-cost
  preset, sm120 Muse path/macro, x86 libjpeg fallback and Windows packaging are removed; active
  README/AGENTS/build docs now state the DGX Spark-only contract. See
  `docs/gb10/20261223-changelog.md` §8.
- 2026-12-23: Windows ARM64 (N1X) support restored from the pre-removal tree and adapted for
  ARM64: Win32 file/direct-I/O/VRAM-budget paths, PNG/zlib media path, vcpkg FFmpeg/CURL,
  serve/perplexity Windows console paths, UTF-8 manifest/DLL staging and `arm64-windows` packaging;
  x86 CPU expert code removed. Still requires validation on a Windows ARM64 N1X host. See
  `docs/gb10/20261223-changelog.md` §9.
- 2026-12-23: x86 `CpuIsa` residue removed; Muse link shim replaced with real
  `instance_common`/`prefix_pressure` implementations (prefix-cache pressure path); route/shape
  audit removed dead `bf16` `n256_k6656` registration; active docs vq2/launcher/provenance cleaned;
  missing `tools/ablate` modules/prompt data restored; Muse MXFP8 device test promoted to the
  default build. See `docs/gb10/20261223-changelog.md` §10.
