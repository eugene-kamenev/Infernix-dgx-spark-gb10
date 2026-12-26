# 2026-12-18 changelog — retire the Qwen4 DSpark drafter

Base: `a94669d54` (`main`). Change scope: 74 files, +288 / -10579 (excluding
`cuda-kernel-toolkit/`).

## Why

The user decision after the preset re-check is to keep DFlash2 as the Qwen4 drafter and remove the
Qwen4 ALDRISE DSpark implementation from `main`. The removal is a product simplification: the
retained Qwen4 single-lane and multilane presets use DFlash2, and the DSpark code, Spancast/PoE,
W18/W8 and the associated experiments remain available on `tests/aldrise-ports` (including the
W18/ngram guard fix). Inkling 2's separate bundled DSpark drafter is intentionally untouched; it
is not the Qwen4 ALDRISE DSpark subsystem.

The DFlash2 single-lane presets measured on the current build (llama-benchy 0.4.1-dev,
`pp=2048`, `tg=128`, c1, two 3-run blocks) are 113.7–123.0 tok/s for the global preset and
115.5–136.6 tok/s for the speed preset. Single-stream scatter is high, so this removal is not
claimed as a measured single-lane speed win; the old DSpark presets were not re-benchmarked after
the decision.

## Subsystem breakdown

- **Qwen4 DSpark programme and drafter — removed.** `[D]` `include/infernix/ops/aldrise_*`,
  `src/ops/aldrise/*`, `src/models/qwen4_exp/execution/dspark.*`,
  `src/models/qwen4_exp/program/dspark_program.cpp`, `src/models/qwen4_exp/program/w8_adapt.h`;
  `[M]` config, weights, load, parameters, forward, program, graph set, prefix and prefill-walk
  hooks; `[D]` the DSpark tests and the ALDRISE conversion recipe.
- **Single-lane presets — DFlash2.** `[A]` `presets/qwen4-35b-a3b-global.sh` and
  `recipes/qwen4-35b-a3b-global.toml`; `[M]` `qwen4-35b-a3b-speed-single.sh` and its recipe now
  use DFlash2 at 1,048,576 context, fp8 KV and n-gram 31; `[D]` the DSpark pool helper and the old
  DSpark-named global preset/recipe.
- **Runtime and CLI — Qwen4 DSpark gone, Inkling 2 kept.** `[M]` Qwen4 validation accepts MTP and
  DFlash2 only; the per-round draft/tree options no longer configure a Qwen4 DSpark; the generic
  `--spec dspark` CLI remains for Inkling 2's separate drafter. `[M]` `apps/cli/options.cpp` drops
  the Qwen4 DSpark pool text.
- **Speculative-tree support — DSpark-only pieces removed.** `[D]`
  `src/ops/speculative_tree/greedy_tree.cu`; `[M]` the W19 target-walk marker/branches and the
  greedy-tree Op declaration removed; the DFlash2 tree/sparse acceptance route is unchanged.
- **Benchmarks and tools.** `[M]` `bench/qwen4/cases.json` and `workflow.py` now enumerate the
  DFlash2 global/speed/multilane/fast routes and drop the DSpark pool and candidate cases; the
  DSpark gate entry is gone. `[M]` the converter keeps only the DFlash2 companion path.
- **Install, docs and archive.** `[M]` `install.sh`, `tools/download_models.sh`, `README.md`,
  `presets/README.md`, `recipes/README.md`, `bench/qwen4/README.md` remove the DSpark companion
  download and usage text. `[D]` `docs/tasks/20261216-dspark-v81-prefill-decode-tasks.md` is
  archived on `tests/aldrise-ports`; dated historical changelogs remain on `main`.

## Preset measurements

Current DFlash2 preset rows, same harness and `pp=2048/tg=128`:

| Preset | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|
| global | 113.7–123.0 | — | — | — |
| speed-single | 115.5–136.6 | — | — | — |
| multilane | 116.3 | 165.7 | 200.0 | 259.7 |
| fast | 115.4 | 175.3 | 227.4 | 295.3 |

## Verification

- `infernix_qwen4_exp_speculative_test`, `infernix_qwen4_exp_fast_paths_test`,
  `infernix_speculative_tree_test` and `infernix_cuda_stack_check` pass.
- The DFlash2 `speed-single` preset served a real request after the removal (llama-benchy c1
  completed with no error).
- The removed DSpark sources and test registrations no longer compile or appear in the build.
- `docs/tasks/20261216-dspark-v81-prefill-decode-tasks.md` and the DSpark code are on
  `tests/aldrise-ports`; the old `test/aldrise-v8-experiments` branch is untouched.

## Conflict policy

There is no rebase in this change. If the archived DSpark work is ever reintroduced, it must return
from a branch with the preset, runtime and quality evidence re-qualified; the DSpark-only
speculative-tree extensions must not be merged into `main` ahead of their callers.
