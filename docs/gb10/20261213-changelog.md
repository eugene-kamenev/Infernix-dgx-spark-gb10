# 2026-12-13 — ALDRISE DSpark Port, Qwen4-35B Prefill & Multi-Lane DFlash2 Optimizations on GB10

> **Terminology note (added 2026-12-16).** In this historical record, "0-TV" means the
> proposal-law or named-workload check stated in the entry (greedy replay, a Monte-Carlo TVD
> bound, or a same-hidden LM-head certificate), not universal equality across verification
> widths or tree shapes. ALDRISE V8.0 §4.4 shows that a width/tree change alters accumulation
> order; such changes are numerical fast paths and need the quality gate. "bit-identical" is
> scoped to the named kernel, hidden vector or Op output.

Base commit: `origin/main` (`67173a204`), with three surgical `wallawalla47/infernix` (`upstream/main`) correctness fixes cherry-picked first:
- `2d7f0cc63` (`RX-36`): pinned n-gram snapshot charged for lookup probes.
- `38ef88669` (`RX-37`): failed or dropped n-gram fork can be retried.
- `732a9892b` (`RX-10`): block verification accepts only while `eta < threshold` (prevents probability-0 masked drafts from standing on a zero 24-bit uniform draw).

## Architectural Rationale (GB10 `sm_121a`)

- **48 SMs & 24 MiB L2 wave sizing**: Qwen4-35B-A3B prefill benefits from `prefill_chunk = 4096` (default on integrated GPUs when unset), `PairSparse` (`Stages=1` + cooperative 128-thread SMEM list staging) in QSA, `DownAccumEpilogue` (`red.relaxed.bf16x2` + `L2::evict_first`) in wide MoE down-projection, a dedicated `q8_a16_mma_r132_t64_k64_a2` shape for `[260, 8192]` at `512 < T <= 2048`, and `Nvfp4A4Pair` threshold `52` (plus `K=512` shared-expert down support).
- **128 GiB unified LPDDR5X UMA (~235 GB/s DRAM BW)**: Decode is strictly bandwidth-bound. Raising `dflash2_rows_` default from `4` to `8` keeps `DFlash2` speculative batching active through `c = 8` lanes instead of falling back to plain `W = 1` decode past `c = 4`, lifting 8-lane throughput by `+18.1%` to `+20.1%` (`317.6–325.7 tok/s`, peak `347.0 tok/s`).
- **Exact `0-TV` speculative decoding**: Enabled `FastPath::BlockVerification` (Sun et al. 2024) for `SpeculativeBackend::DSpark` and added opt-in `0-TV` proposal-temperature decoupling (`INFERNIX_DRAFT_TEMP_CAP`, default `0.0F` so calibrated Q8 drafters do not regress high-entropy prose while coding workloads can opt in to `0.30–0.40`).

## Subsystem Breakdown

- **ALDRISE DSpark Drafter (`A`/`M`)**:
  - A `include/infernix/ops/aldrise_dspark.h`, `src/ops/aldrise/dspark.cu`, `src/models/qwen4_exp/execution/dspark.{h,cpp}`, `src/models/qwen4_exp/program/dspark_program.cpp`, `tools/convert/aldrise_dspark.py`, `tests/ops/test_aldrise_dspark.cu`.
  - M `src/models/qwen4_exp/{config.{h,cpp},load.cpp,weights.h,execution/{forward.{h,cpp},parameters.{h,cpp}},program/{fast_paths.{h,cpp},graph_set.cpp,program.h,program_impl.h},program_sources.cmake}`, `src/product/speculative_options.h`, `src/runtime/engine/{engine,model_instance,qwen4_exp_instance}.cpp`.
  - Ports the 5-layer ALDRISE DSpark block-diffusion drafter (tap5+hc4 conditioning, WideEngram-56 8-table hashed memory, INT8 DP4A sub-vocab Markov scoring, 2-pass causal trunk, 32K/96K sub-vocab). Also degrades `--draft-tree-nodes auto` cleanly with a warning on non-DSpark `Qwen4Exp` backends (`dflash2`/`mtp`).
- **Exact `0-TV` Speculation & Multi-Lane Scaling (`M`)**:
  - M `include/infernix/ops/candidate_selector.h`, `src/ops/wrapper/candidate_selector.cpp`, `src/ops/candidate_selector/bf16/candidate_selector_path{,_kernels,_plan}.{h,cpp,cu}`, `src/models/qwen4_exp/execution/dflash2.cpp`, `src/models/qwen4_exp/program/{fast_paths.cpp,program_impl.h}`, `tests/ops/test_candidate_selector.cpp`, `tests/models/qwen4_exp/test_fast_paths.cpp`.
  - Adds `draft_temp_cap` (`INFERNIX_DRAFT_TEMP_CAP`, default `0.0F`) to `DSpark` and `DFlash2` with FP64 oracle tests, enables `FastPath::BlockVerification` for `DSpark`, and raises `dflash2_rows_` default from `4` to `8`.
- **Qwen4-35B Prefill Kernels (`A`/`M`)**:
  - A `src/ops/linear/q8/shapes/n260_k8192.cu`.
  - M `src/ops/qsa/qsa_prompt.cu`, `src/ops/offloaded_sparse_moe/cuda/{moe_layer.cu,narrow_a4_omma.cuh,wide_expert.{h,cuh,cu}}`, `src/ops/hyper_connection/hyper_connection.cu`, `src/ops/linear/nvfp4/{nvfp4_a4.cu,nvfp4_a4_tma.cu,nvfp4_geometry.h,nvfp4_shapes.h,shapes/{n1024_k2048,n12288_k2048,n2048_k4096,n2048_k512}.cu}`, `src/ops/linear/q8/{q8_a8.{h,cu},q8_dispatch.cpp,q8_shapes.h,sources.cmake,shapes/{n9856_k2048,n13952_k2560}.cu}`, `src/ops/wrapper/gdn_input_proj.cpp`, `include/infernix/ops/{linear.h,hyper_connection.h,offloaded_sparse_moe.h}`, `tests/ops/{linear/test_q8_a16.cpp,test_offloaded_moe_wide.cu,test_qsa.cpp}`.
  - Restores `PairSparse` (`Stages=1`, `-2.11 ms`), keeps `DownAccumEpilogue` (`-12.49 ms/chunk`), adds `[260, 8192]` Q8 MMA (`-4.31 ms` at `512 < T <= 2048`), adds `K=512` NVFP4 A4 TMA residual support, and defaults `prefill_chunk = 4096` on integrated GPUs.
- **Converter, Recipes, Presets & Docs (`A`/`M`)**:
  - M `tools/convert/{__main__.py,official_recipes.py}`, `recipes/README.md`, `recipes/qwen4-35b-a3b-*.toml`.
  - A `recipes/qwen4-35b-a3b-dspark-experimental.toml`, `recipes/experiments/*.toml`, `presets/experiments/*.sh`, `docs/tasks/20261211-aldrise-dspark-port-tasks.md`, `docs/tasks/20261213-qwen4-35b-prefill-tasks.md`, `docs/gb10/20261213-changelog.md`.
  - Adds `aldrise_dspark` and `qwen4_35b_a3b_nvfp4a16_fastq_rht16` (for weight-only compressed-tensors NVFP4 checkpoints such as `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6`), aligns Qwen4-35B recipes to `prefill-chunk = 4096`, and adds experimental recipes/presets for `DFlash2`, `DFlash2-IncoAI`, `DSpark` (32K/96K), and `Swift-Qwen4-35B-A3B`.

## Verification & Benchmark Evidence (GB10 `sm_121a`, CUDA 13.0)

- **Unit, Oracle & Spill Gates**: `infernix_cuda_stack_check` (0 spills), `infernix_aldrise_dspark_test`, `infernix_candidate_selector_test`, `infernix_speculative_round_test` (including `RX-10` zero-draw block case), `infernix_speculative_tree_test`, `infernix_qwen4_exp_fast_paths_test`, `infernix_qsa_test`, `infernix_linear_q8_a16_test`, `infernix_offloaded_moe_wide_test`.
- **Single-Stream (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16`, `int8` KV)**:
  - Prefill: `7,517–7,760 tok/s` (`pp4096`/`pp8192`).
  - Short-context C++20 code (`T=0.0`, 256 tok): `DFlash2` `138.3 tok/s` (`149.1 tok/s` with `--fast-path screened-lm-head` + `INFERNIX_TMP_SCREENED_VERIFY=0`, `0/1,442` top-1 mismatches in extended audit).
  - Long-context `8K` code (`8,177` prompt tok, `T=0.0`): `DFlash2-IncoAI` `160.0 tok/s` (`AL 3.64`) vs `DFlash2-Base` `149.5 tok/s` (`AL 3.27`).
  - Math reasoning with `<think>` (`T=0.0`, `DFlash2-IncoAI` + `--lm-head-draft`, `0-TV`): **`255.9 tok/s`** (`AL 6.01`, `+30%` over `197.0 tok/s` without `--lm-head-draft`).
  - `T=0.60` 4-seed code mean: `DSpark` chain + `BlockVerification` `131.4 tok/s`; `DFlash2` + `INFERNIX_DRAFT_TEMP_CAP=0.35` `139.1 tok/s` (peak `156.9 tok/s`).
- **Multi-Lane `llama-benchy` (`DFlash2-IncoAI + --lm-head-draft`, `nvfp4` KV, `c = 1..8`, `128K/lane`, Coherence PASS)**:
  - `c=1`: `134.3 tok/s` (`int8` KV: `152.9 tok/s` @pp2048), `pp4096` `7,549 tok/s`.
  - `c=2`: `201.8 tok/s` (`int8` KV: `222.7 tok/s`, `113.8/req`).
  - `c=4`: `284.7–288.6 tok/s` (`75.2/req`, peak `303.5 tok/s`).
  - `c=6`: `298.7 tok/s` (`53.2/req`, peak `323.0 tok/s`).
  - `c=8`: **`317.6–325.7 tok/s`** (`42.6/req`, peak **`347.0 tok/s`**, `+18.1%..+20.1%` over `dflash2_rows_=4`).

## Rebase Conflict Resolution Policy

- Preserve `origin/main`'s MXFP6 and `nvfp4_linear_a16_gemv_rht16` 8th-field registrations while retaining GB10's `52`-column `Nvfp4A4Pair` thresholds, `K=512` shared-expert down support, `Q8A8 = 8192`, `dflash2_rows_ = 8`, and `prefill_chunk = 4096` integrated-GPU default.
- Preserve `0-TV` exactness: keep `INFERNIX_DRAFT_TEMP_CAP` default `0.0F` (opt-in) and `BlockVerification` enabled for `DFlash2`, `DSpark`, and `Mtp`.
