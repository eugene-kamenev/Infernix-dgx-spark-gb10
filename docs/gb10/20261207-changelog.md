# GB10 (`sm_121a`) Changelog — 2026-12-07 (`screened_head`: Selective `--screen-heads` Emission, Cold-Gated `ScreenedLmHead` Binding, Header Scope & Serve-Time Pruning/Audit Telemetry)

## 1. Commit Range & Accounting

- **Branch & Base Commits:**
  - Branch: `main_gb10`, `HEAD`: `4fa8a5fca` (`fix(qwen3_5,xgrammar): forbid quoted_close overrun past </tool_call>`), upstream `origin/main` merge-base: `4232a1496940f97b57e1ee12e4aa67613f0577c5`.
  - Follows commit `963da19ad` (`screened-lm-head` disabled by default on `FastPath::ScreenedLmHead`).
- **Working Tree Delta (`screened_head` campaign, excluding `docs/` and intentionally excluded integrated toolkit `cuda-kernel-toolkit/`):**
  - `20` modified tracked files (`20 files changed, 1,628 insertions(+), 165 deletions(-)` across `include/`, `src/`, `tools/convert/`, `tests/ops/test_screened_head.cpp`, `tests/models/qwen4_exp/test_fast_paths.cpp`, and `tests/convert/test_screen_heads.py`).
- **Ratchet Gate & Qualification Status:**
  - `infernix_cuda_stack_check`: passed (`STACK=0`, `LOCAL=0`).
  - `ckt static build-native/tests/infernix_ops_sampling_test --kernel screen`: all `44` matched `screen*` / `screened_*` kernel instantiations report `STACK=0` and `LOCAL=0` (`screened_audit_kernel`: `REG = 18..40`, `SHARED = 1156`, `STACK = 0`, `LOCAL = 0`).
  - CTest suite: `7/7` passed (`infernix_cuda_stack_check`, `infernix_qwen3_5_fast_paths_test`, `infernix_qwen4_exp_lora_binding_test`, `infernix_qwen4_exp_expert_activations_test`, `infernix_qwen4_exp_memory_plan_test`, `infernix_qwen4_exp_fast_paths_test`, `infernix_screened_head_test`); Python converter tests: `15/15` in `tests/convert/test_screen_heads.py` passed + `py_compile` clean.

---

## 2. Architectural Rationale ("Why")

1. **Avoid Dead `screen/output_head` Storage & Upload (`143.0–178.8 MB` + `37.7 MB` CUDA Graphs):**
   - Previously, `tools/convert/__main__.py --screen-heads` always appended `screen/output_head` (`[248320, H]` `q2_g64_fp16`: `143,032,320 B` at `H = 2048`, `178.8 MB` at `H = 2560`) regardless of output-head format, writing unusable 2-bit bytes for `nvfp4_mul` / `fp8_e4m3fn_row_bf16` heads.
   - At runtime, after `963da19ad` cleared `kQualified` entries for `FastPath::ScreenedLmHead`, `LoadOptions::lm_head_screen` still uploaded `screen/output_head` to unified DRAM and `ProgramImpl` captured unused screened CUDA Graphs unless blocked explicitly.
   - Cold per-configuration gating (`fast_path_configuration(directory, load, kv)` checked in `qwen4_exp_instance.cpp` before `plan_load`/`load`) keeps `screen/output_head` unbound on disk by default (`-143,032,320 B` device weights and `-37,748,736 B` CUDA Graph reserve measured on `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix`), while `--fast-path screened-lm-head` remains selectable for BF16 or row-split `q8_g32_fp16` artifacts (failing fast with clear errors on unsupported heads, shapes, or `CausalScoring`).
2. **GB10 48-SM Narrow-Ring Geometry & Explicit Contract Scope (`include/infernix/ops/screened_head.h`):**
   - On GB10 (`sm_121a`, `48` SMs), `1..8`-column calls launch `screened_head_screen_grid` at `2` CTAs/SM (`96` CTAs × `8` candidates = `768` CTA-list candidates per column; `48` CTAs × `8` = `384` for `9..64` columns).
   - Updated the public Op header comments across `screened_head_top`, `screened_head_logits`, and `screened_head_compact` to document `K in {2048, 2560}`, `T in [1, 64]`, `R % 16 == 0`, which head each Op serves, and the asymmetric cost of a screen miss (acceptance only on `proposal/head` under main-model verification vs emitted greedy token on `text/output_head`).
3. **Zero-Overhead CUDA-Graph-Safe Serve-Time Telemetry & Opt-In Exact-Argmax Audit:**
   - Added atomic device counters (`ops::ScreenedHeadCounters`) updated once per column inside the selection/compaction kernels (preserving `list_candidates == rescored + margin_dropped + cap_dropped` with zero extra launches and full CUDA Graph replay safety), periodically copied asynchronously to pinned host buffers every `10 s` and on idle release (`DiagnosticLevel::Debug`).
   - Added `INFERNIX_TMP_SCREENED_HEAD_AUDIT=1` shadow exact-head evaluation into workspace off the graph capture path (`screened_audit_kernel`) to measure `exact_argmax` misses outside `P_t` and top-1 mismatches at `DiagnosticLevel::Info`.

---

## 3. Subsystem Breakdown

### `include/` & Core Runtime
- `M include/infernix/ops/screened_head.h`: Added `ScreenedHeadCounters`, `ScreenedHeadPolicy::{counters, audit_exact_logits}`, updated `kScreenedHeadMaxColumns = 64` / `H in {2048, 2560}` / `R % 16 == 0` docs, and spelled out exactness preconditions and miss consequences per head role for `screened_head_top`, `screened_head_logits`, and `screened_head_compact`.
- `M src/core/temporary_switches.cpp`: Registered `INFERNIX_TMP_SCREENED_HEAD_AUDIT` in the temporary switches table.
- `M src/models/load_options.h`: Documented `proposal_head_screen`, `lm_head_screen`, and `screened_lm_head` separation.
- `M src/runtime/engine/qwen4_exp_instance.cpp`: Added cold `fast_path_configuration` check to set `load.lm_head_screen` only when `FastPath::ScreenedLmHead` applies and is qualified; rejected `--fast-path screened-lm-head` on `CausalScoring`.

### Ops (`src/ops/`)
- `M src/ops/screened_head/screened_head.cu`: Accumulated per-column `ScreenedHeadCounters` in `select_rows` across all three Ops; added `screened_audit_kernel` and `launch_audit` helper for off-graph exact-head argmax miss & top-1 mismatch measurement while preserving `cudaLaunchKernelEx` `Streaming` access-policy windows (`0` `ptxas` inline `createpolicy`, `0` odd `desc[UR1]` descriptors).

### Model, Loader & Program (`src/models/qwen4_exp/`)
- `M src/models/qwen4_exp/load.cpp`: Gated `screen/output_head` binding on `lm_head_screen || screened_lm_head`, separated `proposal_head_screen` (`row_split q4_g64_fp16`) from `output_head_screen` (`bf16` or `row_split q8_g32_fp16`), validated `H in {2048, 2560}` and `rows % 16 == 0`, and threw explicit `ArtifactError` / `std::invalid_argument` on invalid `--fast-path screened-lm-head` usage.
- `M src/models/qwen4_exp/program/fast_paths.h`, `M src/models/qwen4_exp/program/fast_paths.cpp`: Exposed cold `fast_path_configuration(const artifact::Directory&, const LoadOptions&, KvCacheStorage)` overload and tightened `ScreenedLmHead` / dead `Nvfp4` handling.
- `M src/models/qwen4_exp/execution/forward.{h,cpp}`, `M src/models/qwen4_exp/execution/dflash2.{h,cpp}`: Passed `ScreenedHeadStats` (`counters` + `audit_logits`) into screened `output_head` and `proposal_head` dispatches and triggered shadow exact-head audit outside CUDA Graph capture.
- `M src/models/qwen4_exp/program/{program_impl.h,program.cpp,dflash2_program.cpp}`: Allocated `2 * sizeof(ops::ScreenedHeadCounters)` device/pinned host slots (`proposal_head` and `lm_head`) and optional audit workspace before expert frame sizing; moved the startup `screened head: the exact head serves...` diagnostic after `select_fast_paths()`; added non-blocking `10 s` + synchronous idle-release `report_screened_heads` logging (`Debug` counters, `Info` audit).

### Converter & Tools (`tools/convert/`)
- `M tools/convert/screen.py`, `M tools/convert/__main__.py`: Restricted `add_screen_heads` to screenable heads (`_output_head_screenable`: single-object `bf16` `contiguous_le_v1` or `q8_g32_fp16` `row_split_k128_v1`; `_proposal_head_screenable`: single-object `q4_g64_fp16` `row_split_k128_v1`; `hidden_size in {2048, 2560}`, `rows % 16 == 0`; error when neither is screenable); added `reconcile_screen_heads` after `--override` and `describe_screen_heads` for resolved `provenance["screen_heads"]`.

### Tests (`tests/`)
- `M tests/ops/test_screened_head.cpp`: Added counter accounting (`list_candidates == rescored + margin_dropped + cap_dropped`) and `audit_exact_logits` oracle miss/top-1 mismatch verification across `top`, `logits`, and `compact` forms (including `H = 2048` and CUDA Graph replay).
- `M tests/models/qwen4_exp/test_fast_paths.cpp`: Added cold `fast_path_configuration`, selective `lm_head_screen` / `screened_lm_head` load validation, BF16/Q8/NVFP4/GGML format checks, LoRA rejection, and `CausalScoring` rejection tests.
- `M tests/convert/test_screen_heads.py`: Extended converter test suite (`15` passing tests) covering selective emission, `--override` reconciliation, custom `screen/*` override preservation, source drift prevention, and `provenance["screen_heads"]`.

### Live GB10 Verification (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix`)
- `--plan` delta (default vs `--fast-path screened-lm-head`): `-143,032,320 B` device weights (`screen/output_head` unbound by default) and `-37,748,736 B` CUDA Graph reserve.
- Live `infernix-serve` MTP + `INFERNIX_TMP_SCREENED_HEAD_AUDIT=1`: `proposal_head` reported `240 cols` (`0/240` misses, `7581 + 170513 + 6226 == 184320 == 768 * 240`) and `207 cols` (`1/207 = 0.483%` miss, `6244 + 146770 + 5962 == 158976 == 768 * 207`).
- Live `infernix-serve` `--spec off --fast-path screened-lm-head`: `lm_head` reported `254 cols, 2009 rescored (7.9/col), dropped 193063 by margin and 0 by rescored cap (of 195072 CTA-list candidates)` (`2009 + 193063 + 0 == 195072 == 768 * 254`), `0/254 (0.000 %)` misses under `INFERNIX_TMP_SCREENED_HEAD_AUDIT=1`, and matched `Debug` telemetry without the audit env var.

---

## 4. Rebase Conflict Resolution Policy

- **Cold `ScreenedLmHead` gating & qualification default:** Keep `fast_path_qualified(FastPath::ScreenedLmHead, *) == false` on GB10 and preserve cold `fast_path_configuration` gating in `qwen4_exp_instance.cpp` + `load.cpp` so upstream changes do not re-enable `143–179 MB` dead `screen/output_head` uploads or unused screened CUDA Graph reserves by default.
- **Selective converter emission (`tools/convert/screen.py`):** Keep per-head eligibility (`_output_head_screenable`, `_proposal_head_screenable`), `reconcile_screen_heads` after `--override`, and `describe_screen_heads` provenance; accept upstream format support only if `load.cpp` and `screened_head.cu` gain corresponding rescore kernels.
- **GB10 `screen_kernel` & telemetry invariants (`screened_head.cu`, `program_impl.h`):** Preserve GB10 `48`-SM `2`-CTA/SM narrow-ring launch bounds, `cudaLaunchKernelEx` `Streaming` access-policy window (never merge inline `createpolicy` into `screen_kernel` on CUDA 13.0 `sm_121a` without SASS verification), and `ScreenedHeadCounters` / `INFERNIX_TMP_SCREENED_HEAD_AUDIT` telemetry.
