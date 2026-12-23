# 2026-12-15 — DSpark-24 v20 Main integration: 4-specialist pool, global preset, `dspark` name

> **Terminology note (added 2026-12-16).** In this historical record, "0-TV" means the
> proposal-law or named-workload check stated in the entry (greedy replay, a Monte-Carlo TVD
> bound, or a same-hidden LM-head certificate), not universal equality across verification
> widths or tree shapes. ALDRISE V8.0 §4.4 shows that a width/tree change alters accumulation
> order; such changes are numerical fast paths and need the quality gate. "bit-identical" is
> scoped to the named kernel, hidden vector or Op output.

Base: `origin/main` `7257f5e5f`; this branch is based on `ad28609d7` (the DSpark/24 restore).
Clean branch: `feat/dspark` (this commit, 86 files, +1747 / -1638, excluding `cuda-kernel-toolkit/`).
Experiment branch: `test/aldrise-v8-experiments` at `8a2d76003` (QSA page-summary, Top-12 Eq.4,
Slot-SAM, Spancast/PoE, PoE tree, PCA, DSpark-16/32K/96K recipes and the experimental task log).
Hardware / toolchain: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified), CUDA 13, aarch64.

## Architectural rationale (GB10)

On the GB10 the DSpark drafter and target share the unified LPDDR5X pool; the 24-position drafter
is kept resident and the optional Think/Go/WebPy drafters share the primary's context ring, so a
specialist swap costs no context rematerialization. The global agentic preset keeps the V8.0
DSpark-24 v20 Deep model as the materializer and enables the three resident specialists by default.
The backend is one `SpeculativeBackend::DSpark`: the Qwen4 ALDRISE drafter and Inkling 2's DSpark
are selected by the loaded model family, not by a separate `dspark16` CLI/artifact name.

## What ships on Main

- **DSpark-24 v20**: block clamp 24, draft tokens 1..23, adaptive K=10/full depth, NVFP4 weights,
  L2-resident Markov-vocab 32K, and the `--spec dspark --draft-model` route for Qwen4.
- **4-specialist resident pool**: Deep (primary) + Think/Go/WebPy, tokenizer-derived 5-label
  router, per-step think/prose-to-code specialist swap (INFERNIX_DSPARK_POOL / LOG).
- **Global agentic preset**: top-level `presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`
  wraps the DSpark24-v20 Deep recipe and enables the pool when all three specialists exist; an
  empty `INFERNIX_DSPARK_POOL` runs Deep only.
- **Naming unification**: `dspark16` is removed from the Infernix backend, CLI, env vars, CMake,
  tests, recipes, presets, and converter. The external ALDRISE source identifiers
  (`aldrise_q4_dspark16`, `AldriseQ4DSpark16Model`, `q4_dspark16_*` files) are source contracts
  and remain accepted by the converter.
- **Artifact migration**: the seven DSpark companions under
  `models/Qwen4-35B-A3B-DSpark-Infernix/` now carry the `dspark` component and `dspark/...`
  parameter bindings; the previous `...DSpark16-Infernix` directory has been retired. Weights and
  payloads are unchanged (a directory/binding re-key migration; the conversion venv and the old
  DSpark16 source checkpoints were not present for a full re-quantization). The renamed converter
  (`tools/convert/aldrise_dspark.py`, recipe `aldrise_dspark_nvfp4`) is the forward path.

## Subsystem breakdown

- `include/infernix/ops/aldrise_dspark.h`, `src/ops/aldrise/dspark.cu`,
  `include/infernix/ops/{dynamic_grouped_conv,prepare_masked_block,sliding_window_attention}.h`,
  `src/ops/{softmax_attention,dynamic_grouped_conv,rmsnorm_rope,wrapper}/**`: M — T/W domains,
  block-24 ops, adaptive depths, zero-spill kernels.
- `src/models/qwen4_exp/execution/dspark.{h,cpp}`, `program/dspark_program.cpp`,
  `program/program_impl.h`, `load.cpp`, `config.{h,cpp}`, `weights.h`, `model.h`,
  `execution/parameters.{h,cpp}`: M — DSpark-24, pool loader/router, shared ring, auto K,
  pool-only specialist materialization.
- `src/runtime/engine/qwen4_exp_instance.cpp`, `model_instance.cpp`, `apps/cli/options.cpp`,
  `src/product/speculative_options.h`, `src/models/load_options.h`, `include/infernix/types.h`:
  M — one DSpark backend, `--spec dspark`, pool help, Inkling 2 + Qwen4 unification.
- `tools/convert/{aldrise_dspark.py,__main__.py,official_recipes.py}`: R/M — component, parameter
  prefixes, recipes and converter entry point are `dspark`; ALDRISE source checks preserved.
- `presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`,
  `presets/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`,
  `recipes/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml`, preset/recipe READMEs:
  M/A — global agentic preset and pool paths.
- Tests: `tests/ops/test_aldrise_dspark.cu` (R), widened DSpark op-domain tests, DSpark/QSA base
  tests, and `infernix_cuda_stack_check`: M/R.
- `docs/gb10/20261215-changelog.md`: this record.

## Verification on GB10

- `ninja -C build-native infernix infernix-serve` and the renamed DSpark op test target build.
- `infernix_aldrise_dspark_test`, base `infernix_qsa_index_test`/`infernix_qsa_select_test`, and
  `infernix_cuda_stack_check` pass on `feat/dspark`.
- Artifact smoke on the migrated Deep companion: `--spec dspark` startup and greedy generation
  succeed (dspark draft window 23, accepted tokens reported by the runtime).
- Pre-refactor A/B evidence (same drafter weights/arithmetic; no full A/B re-run after the
  migration): pool on vs off, Go prompt 122.5 → 162.6 tok/s (+32.7 %, acceptance 58.8 → 73.8 %,
  AL 2.57 → 3.43); FNV C++ 163.95 → 162.2 tok/s (-1.1 %, acceptance 63.4 → 65.7 %, AL 3.63 →
  3.43). K=23 vs K=15: +13.4 % on FNV; auto is as fast as K=23 with higher acceptance.

## Excluded from Main / remaining

QSA page-summary NVFP4 (implemented and tested on the experiment branch), Top-12 Eq.4 + active
Top-8 (measured ~3.2 % slower and mixed quality; opt-in test branch), Slot-SAM, Spancast v28/PoE
Wave-32, PoE-tree side verification, PCA certified head, GDN Chunk-64, prefill-8192 graph and
QTIP/OSAQ remain outside Main. Full re-quantization of the DSpark companions and recovery of the
DSpark16-32K/96K source checkpoints are open; the migrated artifacts preserve the existing
weights. Rebase onto `origin/main` still needs the DSpark branch's existing LiteTree/DFlash2
prerequisites.

---

<!-- Merged from origin/main (d57ac1b4c..c6065921b). The upstream 2026-12-15 entry follows verbatim. -->

# 2026-12-15 (origin/main) — GB10 (`sm_121a`) FP8 HC prefill, QSA fast paths and fast presets

## Commit Range & Accounting

- **Upstream Base (`origin/main`)**: `ff1637fad3478d257fc1e66b42c81cc9af55b536`
- **Current HEAD**: `7257f5e5fc5f71e32345fa992ee7d039de5d135b` (+ uncommitted working tree changes)
- **Working Tree Delta (excluding `cuda-kernel-toolkit/`)**: `56` files changed, `+5,012` insertions, `-232` deletions (`cuda-kernel-toolkit/` intentionally excluded from file-by-file enumeration).

## Architectural Rationale ("Why")

NVIDIA DGX Spark GB10 (`sm_121a`) has 48 SMs, 24 MiB L2 cache, 128 GiB unified LPDDR5X UMA (~235 GB/s sustained bandwidth), 20-core Grace ARMv9.2 CPU, and 1:1 FP32 accumulation Tensor Core parity. Reaching high prefill and decode throughput on Qwen4-35B-A3B requires:

1. **Full 24 MiB LRU L2 preservation during prefill**: Carving 16 MiB out of 24 MiB via `cudaLimitPersistingL2CacheSize` starved TMA and MoE kernels (`nvfp4_a4_tma_kernel` +110 ms, `grouped_kernel` +108 ms at 16K). Keeping `hn_fp8` slabs (`kSlab = 1024`, 8 MiB) naturally LRU-resident avoids L2 starvation and keeps HC ops pure CUDA-graph-capturable launches.
2. **Pre-normalized FP8 hyper-connection (`hn_fp8`) + `BM=64, BN=128` `hc_down`**: Eliminates repeated RMSNorm and `W_inject` tail-row work inside GEMM tiles, halving HC kernel time from ~602 ms down to ~303 ms at 16K (and 174.7 ms for `hc_down` at 32K before the `BM=64, BN=128` upgrade).
3. **`Ultra-NVFP4` dense QSA quantization + fused `[9856, 2048]` split 1-term TMA A4**: Moves QSA input (`[9856, 2048]`) and output (`[2048, 4096]`) from Q8 to NVFP4 (`nvfp4_mse`, `A16Only`), shrinking artifact size to 20 GiB and eliminating `[9856, T]` intermediate + `split_rows` copy.
4. **Persistent `wide_fallback_` & Prefill CUDA Graph capture on `device_experts=true`**: Fixes `!wide_active_` in `can_graph_prefill` (which was always false inside `wide.emplace`) and keeps `wide_fallback_` resident across chunks/prompts, cutting 32K host gap to 107 ms across 17,219 kernels.
5. **0-TV `TieredLmHeadWeights` + longer n-gram/SAM (`63`) + `DFlash2` tree/Dual-Chain SAM**: Unlocks mathematically certified 0-TV Cauchy-Schwarz LM head screening across decode and verification rounds (`columns > 1`), extends `ngram-draft-tokens` to 63 with `{40, 48, 64}` verification buckets, and fixes greedy `DFlash2` tree buffer routing.

## Subsystem Breakdown

### Ops & Quantization
- `M` `src/ops/hyper_connection/hyper_connection.cu`: Added `hc_fp8_inject_norm_winj_kernel`, `hc_fp8_norm_winj_kernel`, and `kSlab = 1024` routing for `DType::U8` residuals (`T >= 256`, `streams == 4`), removing `ScopedL2PersistWindow` L2 carveout.
- `M` `src/ops/hyper_connection/hyper_connection_down_norm.{h,cu}`: Added `hc_down_hn_fp8_gates_kernel` upgraded to `BM=64, BN=128` (256 threads, 24 KiB SMEM).
- `M` `src/ops/hyper_connection/hyper_connection_up_collapse.{h,cu}`: Added `hc_up_collapse_hn_fp8_kernel` reading `m_fp8` and `hn_fp8` directly.
- `M` `src/ops/linear/bf16/bf16_general.cu`: Relaxed `N <= 256` to `(N % 64) == 0` so PLE BF16 `[8192, 256]` takes `Bf16A16TmaR64T128K64S2Rows` TMA.
- `M` `src/ops/linear/nvfp4/{nvfp4_shapes.h,shapes/n9856_k2048.cu}` & `src/ops/wrapper/attn_input_proj.cpp`: Added `launch_nvfp4_n9856_k2048_split` (`LinearBf16SegmentedOutput<4096, 4096, 512, 512, 512, 128>`, 1-term TMA A4 prefill support) and `2048`-hidden dispatch.
- `M` `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`: Added fast-path Eq. 4 prefill MoE tail-slot pruning (`INFERNIX_PREFILL_MOE_MASS_CAP`, `columns >= 256`, keeping original `S_8` denominator and `k_min = 4`) with `id < 0` guards in `count_kernel`/`scatter_kernel`.

### Model & Runtime (`qwen4_exp`)
- `M` `src/models/qwen4_exp/execution/forward.cpp`: Dispatched Qwen4-35B NVFP4 QSA `[9856, 2048]` to `ops::attn_input_proj`.
- `M` `src/models/qwen4_exp/program/program_impl.h`: Fixed `can_graph_prefill` (`fixed_wide_workspace && !walk_.active && host_lanes_[0] == 0`), kept `wide_fallback_` persistent when `device_experts` is true, raised `ngram_draft_tokens` limit to `63`, relaxed `stitch_neural_drafts` to `matched >= 4`, unlocked `TieredLmHeadWeights` 0-TV across verification rounds, and routed all `DFlash2` tree rounds via `dflash2_verify_planes` + Dual-Chain SAM.
- `M` `src/models/qwen4_exp/program/dflash2_program.cpp`: Extended `dflash2_verify_planes` to handle `row_is_dual_chain_` / `tree_side_tokens_` / `ngram_alt_q0_`.
- `M` `src/models/qwen4_exp/program/mtp_gating.h`: Extended `kBuckets` with `{40, 48, 64}`.
- `M` `src/models/qwen4_exp/{load.cpp,execution/parameters.cpp,program/fast_paths.cpp}`: Enabled GPU-built `TieredLmHeadWeights` by default on `hidden_size == 2048` (unless `INFERNIX_TIERED_LM_HEAD=0` or `lossless`) without requiring a 2-bit `screen/output_head`.

### Converter, Presets & Tests
- `M` `tools/convert/official_recipes.py` & `tests/convert/test_flash_next_recipes.py`: Added `qwen4_35b_a3b_ultra_nvfp4` recipe and unit test.
- `A` `presets/qwen4-35b-a3b-fast.sh` & `recipes/qwen4-35b-a3b-fast.toml`: Fast GB10 serving preset/recipe (prefers `Ultra-NVFP4`, `fp8` KV, `ngram-draft-tokens = 63`, `DFlash2`, `TieredLmHeadWeights`, fast paths).

## Verified Benchmarks & Checks (GB10 `sm_121a`)

- **Tests**: `infernix_cuda_stack_check` Passed (1.94s, 0 stack/local violations), `infernix_linear_nvfp4_a4_test` Passed (8.91s), `infernix_linear_bf16_a16_test` Passed (109.93s), `infernix_hyper_connection_test` Passed (57.68s), `pytest tests/convert/test_flash_next_recipes.py` (10 passed in 0.94s).
- **Cold Prefill (`Ultra-NVFP4`, warm `infernix-serve`, `--no-prefix-reuse`, `fp8` KV, `prefill-chunk=4096`)**:
  - `16K` (`15,460` tok): `1,460.5 ms` (**`10,585 tok/s`**), `100%` needle `739184` recall.
  - `32K` (`30,860` tok): `2,930.9 ms` (**`10,529 tok/s`**), `100%` needle `739184` recall.
  - `64K` (`69,381` tok): `6,564.0 ms` (**`10,570 tok/s`**).
  - `138K` (`138,717` tok): `13,214.7 ms` (**`10,497 tok/s`**).
- **C1 Code Decode (`presets/qwen4-35b-a3b-fast.sh`, `Ultra-NVFP4` + `DFlash2-IncoAI` + `TieredLmHeadWeights` 0-TV + `ngram=63`)**:
  - Greedy (`temperature=0`, 512 tok): **`154.42 tok/s`** (`DFLASH2 55.8%`, `acc/rnd 1.77`).
  - Sampled (`temperature=1.0`, 512 tok): **`145.20 tok/s`** (`DFLASH2 54.0%`, `acc/rnd 1.61`).

## Rebase Conflict Resolution Policy

- **Core/Ops**: Preserve GB10 `sm_121a` 48-SM wave sizing, `hn_fp8` `kSlab = 1024` (without `cudaLimitPersistingL2CacheSize` carveout), `BM=64, BN=128` `hc_down`, `[9856, 2048]` split 1-term TMA A4, and `INFERNIX_PREFILL_MOE_MASS_CAP` fast-path Eq. 4 pruning over upstream 170-SM constants.
- **Model/Runtime**: Preserve persistent `wide_fallback_`, `can_graph_prefill` fix, `TieredLmHeadWeights` 0-TV default, `ngram_draft_tokens <= 63`, and `DFlash2` tree/Dual-Chain SAM routing over upstream host-offload defaults.
- **Presets/Recipes**: Keep `presets/qwen4-35b-a3b-exact.sh` and `recipes/qwen4-35b-a3b-exact.toml` bit-deterministic and untouched.


## 5. Post-Merge Verification & Decode Regression Fix

### Decode Regression Root Cause & Fix
- **Symptom**: Multi-concurrency and `c=1` decode regressed after enabling GPU-built `TieredLmHeadWeights` by default (`INFERNIX_TIERED_LM_HEAD` opt-out) and unlocking `screened_round` on `columns > 1` speculative verification rounds.
- **Controlled A/B on `presets/qwen4-35b-a3b-262k-8lane-524k-pool.sh` (`FastQ-RHT16`, `pp2048 tg128`, `T=0.0`)**:
  - `INFERNIX_TIERED_LM_HEAD=1` (pre-fix default): `c=1: 106.41 tok/s`, `c=2: 177.95 tok/s`, `c=4: 318.75 tok/s`, `c=8: 336.87 tok/s`.
  - `INFERNIX_TIERED_LM_HEAD=0`: `c=1: 129.53 tok/s` (+21.7%), `c=2: 195.96 tok/s` (+10.1%), `c=4: 258.06 tok/s`, `c=8: 348.71 tok/s` (+3.5%).
- **Fix**: Reverted `INFERNIX_TIERED_LM_HEAD` to opt-in (`=1`) in `src/models/qwen4_exp/execution/parameters.cpp` and `src/models/qwen4_exp/load.cpp`, and restored the `screened_verify_exact_ && columns > 1` exact-head guard in `src/models/qwen4_exp/program/program_impl.h`.
- **Post-fix default env (`pp2048 tg128`, `T=0.0`)**:
  - `presets/qwen4-35b-a3b-262k-8lane-524k-pool.sh` (`FastQ-RHT16`, 8 lanes): `c=1: 143.75 tok/s`, `c=2: 191.01 tok/s`, `c=4: 266.30 tok/s`, `c=8: 368.11 tok/s` (matches/exceeds PR #28 `c=1: 142.16`, `c=8: 364.15`).
  - `presets/qwen4-35b-a3b-fast.sh` (`Ultra-NVFP4`, 1 lane): `c=1: 143.04 tok/s`, TTFT `247.8 ms` (vs `285.9 ms` on `FastQ-RHT16`).

### Remaining Verification Checks
- **CTest**: `infernix_cuda_stack_check` (Passed, 1.87s, 0 violations), `infernix_qwen4_exp_speculative_test` (Passed, 0.01s), `infernix_qwen4_exp_fast_paths_test` (Passed, 0.06s), `infernix_screened_head_test` (Passed, 23.31s).
- **`--reproducible` determinism (`FastQ-RHT16`, `--seed 42 --temperature 0 --max-tokens 64`)**: Two runs produced byte-identical output (`PASS`).
- **`infernix-perplexity` (`15,437` tokens, `fp8-e4m3-r256`, `4096/2048` context/stride)**:
  - `FastQ-RHT16` baseline: `mean_nll = 0.015778`, `ppl = 1.015903`.
  - `Ultra-NVFP4` (no mass cap): `mean_nll = 0.016201` (`ΔNLL = +0.000423`), `ppl = 1.016333`.
  - `Ultra-NVFP4` (`INFERNIX_PREFILL_MOE_MASS_CAP=0.10`): `mean_nll = 0.015843` (`ΔNLL = +0.000065`), `ppl = 1.015969`.

---

## Roadmap Progress (2026-12-14)

- **P1.1 (`[EXACT]` — Skip L39 post-KV/MoE tail on non-final prefill chunks)**: Implemented in `src/models/qwen4_exp/execution/forward.cpp` (`Forward::layer` early return after `mixer` when `layer + 1 == config_.num_hidden_layers`, `logit_columns == 0`, `mtp_chunk == nullptr`, `!stream`, no taps/scan/`residual_out`/L39 `draft_features`; plus `logit_columns == 0` guard in `Forward::finish`; final-row-only `final_hc` was already present). Verified: `infernix_cuda_stack_check` 0 spills, 15/15 non-real `infernix_qwen4_exp_*` CTests pass (18 real tests skipped), 16K prefill `7.95k–8.00k tok/s` (MTP) / `7.92k tok/s` (`DFlash2-IncoAI`, no regression).
- **P1.2 (`[EXACT]` — `y_buf`-slice-stationary MoE Stage-2 grid order)**: Implemented `kRowBlockOuter = (M == Matrix::Down) && kEvictWeights` in `src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh` using a zero-division packed `(row_block, tile)` loop so CTAs sweep all expert tiles per 512-column `y_buf` slice before advancing. Resolved an initial 8-byte register spill caused by runtime division + live `tile_end`. Verified: `infernix_cuda_stack_check` 0 spills (10,473 kernels), `infernix_offloaded_moe_{cuda,wide}_test` pass, 16K prefill **`7.95k–7.96k → 8.06k–8.08k tok/s`** (`+1.5%`, identical greedy output).
- **P1.3 (`[EXACT]` — `cudaAccessPolicyWindow` L2 persistence pinning — MoE `y_buf` tested & reverted)**: Added `src/core/l2_persist.h` (`ScopedL2PersistWindow`, capture-safe). Pinning `fused_combine_bf16` with `cudaLimitPersistingL2CacheSize` (up to 16 MiB) regressed 16K prefill **`8.08k → 6.79k–6.84k tok/s` (`-15.6%`)** because carving 16 MiB out of GB10's 24 MiB L2 starves all non-persisting kernels, whereas P1.2 + `L2::evict_first` already retains the active slice naturally. Reverted the MoE pinning call and kept `src/core/l2_persist.h` for small-window (`4–6 MiB`) HC ring experiments in P2.3.
- **P2.1a (`[FAST-PATH ONLY]` — `--fast-path qsa-blk16-pool`, Block-16 pooled QSA selection)**: Registered opt-in `FastPath::QsaBlk16Pool` (not in `kQualified`; disabled on `--reproducible`, `--lossless`, `exact`) across `types.h`, `fast_paths.*`, `fast_path_flags.h`, `forward.cpp`, `qsa.h`, `qsa.cu`, `qsa_select.{h,cu}`. For `batch == 1 && width >= 2048`, averages `index_q` over 16-token blocks (`qsa_pool_index_q_blk16_kernel`), runs `qsa_select` on `16×` fewer columns, and broadcasts (`qsa_broadcast_blk16_kernel`). Verified: `infernix_cuda_stack_check` 0 spills, `infernix_qsa_select_test`, `infernix_qsa_int8_test`, `infernix_qwen4_exp_fast_paths_test` pass; 16K (`15,461` tok) **`8.12k → 8.45k tok/s`** (`+4.1%`), 32K (`30,861` tok) **`8.09k → 8.50k tok/s`** (`+5.1%`), needle `739184` PASS.
- **P2.1b (`qsa_grouped_sparse_shared_kernel` 8-query/CTA — tested & reverted)**: Implemented 8-query/CTA shared-list sparse QSA kernel (`74.4 KiB` SMEM, 1 CTA/SM, synchronous `cp_wait`). Passed 0 spills and `infernix_qsa_{select,int8}_test` + needle `739184`, but regressed slightly vs 3-CTA/SM `PairSparse` (`8.34k` vs `8.45k` @16K; `8.44k` vs `8.50k` @32K) due to 1-CTA/SM occupancy and lack of stage overlap (while `PairSparse` already has zero union bloat under `qsa-blk16-pool`). Reverted `qsa_prompt.{h,cu}`.
- **P2.2 (`[FAST-PATH ONLY]` — `--fast-path hc-i8-residual`, 8-bit FP8 E4M3 HC residual stream `H`)**: Registered opt-in `FastPath::HcI8Residual` (excluded from `kQualified`, `--reproducible`, `--lossless`, `exact`). Maintains `[W, T]` HC residual in FP8 E4M3 (`DType::U8`) + `h_scale [S, T]` (`FP32`), folding `h_scale * inv_rms_true` into `eff_inv_rms` across `hc_down_norm_gates_q8_kernel`, `HcCollapseNormEpilogue`, `inject_inv_rms_fp8_vec8_kernel`, `combine_inject_fp8_vec8_kernel`, and `forward.cpp` (`T >= 1024`). Verified: `infernix_cuda_stack_check` 0 spills, `infernix_hyper_connection_test` and `infernix_qwen4_exp_fast_paths_test` pass; 16K (2-term) **`8.45k → 9.14k tok/s`** (`+8.2%`), 32K (2-term) **`8.50k → 9.29k tok/s`** (`+9.3%`), 32K (1-term) **`8.74k → 9.54k–9.60k tok/s`** (`3.2s` TTFT), needle `739184` PASS.
- **P1.4 / P1.5 / P1.7 (`[ALREADY IN INFERNIX / VERIFIED]`)**: Audited `forward.cpp`, `moe_layer.cu`, `hyper_connection.cu`, and `program_impl.h`: (a) `experts_.shared_stream` overlap (decode/verify; W18 flat on eager prefill chunks) + multi-CTA `route_kernel` are already in tree (**P1.4**); (b) fused `hc_down_norm_gates` / `hc_up_collapse_norm` already avoid BF16 `hn` materialization (**P1.5**, remaining `x_buf` round-trip tracked in **P3.2**); (c) `kv_vmm_` via `VmmRange` (`src/core/vmm_arena.cu`, `cuMemAddressReserve` + `cuMemCreate`/`cuMemMap`/`cuMemSetAccess`) is already in `src/models/qwen4_exp/program/program_impl.h:1278` (**P1.7**).
- **16K `nsys` Prefill Attribution & Standalone Probes (`chunk=8192`, `gdn-f16-accumulate`, HC L2 slicing)**:
  - `nsys` 16K 1-term prefill profile (`~9.54k` baseline): top kernel families are MoE (`grouped_kernel` Stage 2 `10.8%` + Stage 1 `7.4%` + `quantize_token_kernel` `2.5%` + `omma` `3.6%`), Hyper-Connections (`hc_down_norm_gates_q8_kernel` `9.4%` + `q8_a16_mma_kernel` `7.7%` + `combine_inject_fp8_vec8_kernel` `3.7%` + `inject_inv_rms_fp8_vec8_kernel` `2.8%`), GDN (`chunk_recurrence_kernel` `4.5%` + `q8_a8_mma_kernel` `4.0%` + `causal_conv1d_prefill_pairs_kernel` `3.8%` + `prepare_head_kernel` `2.7%`), QSA (`qsa_prompt_kernel` `10.6%` + `qsa_prepare_kernel` `0.9%` + `qsa_grouped_prefix_kernel` `0.7%`), and NVFP4 dense/quantize (`8.7%` + `2.0%`).
  - `--prefill-chunk 8192` on 32K 1-term ran at **`9.18k tok/s`** (vs `9.54k–9.60k` at `--prefill-chunk 4096`), needle `739184` PASS.
  - `--fast-path gdn-f16-accumulate` on 32K 1-term ran at **`9.65k tok/s`** (`+0.11k`), **FAILED** 32K needle `739184` recall (`"I can't find a secret passkey for \"vault seven\" in this text"`), confirming Ozaki FP32-carry precision is required for `gdn` at 32K+.
  - **HC column-slicing in `hyper_connection_mix_with_inv_rms` (tested & reverted)**: Slicing `[W, T]` (`tile_t = 1024` for FP8 `U8`, `768` for BF16, tail merged when remaining `< 256`) passed `infernix_cuda_stack_check` (0 spills) and `infernix_hyper_connection_test` (`57.22 s`), but regressed all prefill configs by **`-5.1%` to `-6.4%`** (16K 2-term `8.64k` vs `9.14k`, 32K 2-term `8.70k` vs `9.29k`, 32K 1-term `chunk=4096` `8.96k` vs `9.54k`, `chunk=8192` `8.71k` vs `9.18k`) because `4×` reloading `W_down`/`W_up` (`4.2 MiB` total/layer) + CTA grid wave tails outweighed L2 reuse of the 8–12 MiB residual slice across the two HC kernels. Reverted in `src/ops/hyper_connection/hyper_connection.cu`; verified restored (`9.60k tok/s`, needle `739184` PASS, 0 spills).
- **P1.8 (`[ALREADY IN INFERNIX / VERIFIED]`)**: Audited `src/ops/linear_attention/gated_delta_net/chunked/recurrence.cu:206,530` — `chunk_recurrence_kernel<DV=32>` already dispatches `HV * (kStateDim / 32) = 128` CTAs (2.67 waves on 48 SMs, 0 spills) with SMEM/L2-resident WY64 recurrence.
- **P3.4 (`[FAST-PATH ONLY]` — `--fast-path qsa-hier64-16`, Two-level coarse-64 → fine-16 QSA selection)**: Registered opt-in `FastPath::QsaHier64_16` (excluded from `kQualified`, `--reproducible`, `--lossless`, `exact`) across `types.h`, `fast_paths.*`, `fast_path_flags.h`, `forward.cpp`, `qsa.{h,cu}`, and `qsa_select.{h,cu}`. Below `max_context = 64K` (`max_blocks < 4096`), delegates directly to `qsa-blk16-pool`; at `max_context >= 64K`, `qsa_build_coarse64_keys_kernel` builds RoPE phase-aligned 64-token coarse keys, `qsa_score_coarse_kernel` + `qsa_select_global_kernel` pick top `top/2` coarse blocks, and `qsa_hier64_refine_kernel` refines exact fine-16 scores before `qsa_broadcast_blk16_kernel`. Verified: `infernix_cuda_stack_check` (0 spills, 1.95s), `infernix_qwen4_exp_fast_paths_test` (0.06s), `infernix_qsa_select_test` (5.58s); 32K `9.46k tok/s`, 68K (`69,382` tok) `9.38k–9.42k` vs `9.56k` (`qsa-blk16-pool`), 138K (`138,718` tok) `9.36k` vs `9.50k` (`qsa-blk16-pool`); needle `739184` PASS at 32K, 68K, and 138K (`The secret passkey for vault seven is **739184**.`). At `<= 138K`, `qsa-blk16-pool` stays slightly faster (`+1.5%`) because it uses Tensor-Core `qsa_score_mma_kernel` rather than SIMT coarse scoring.
- **HC-down `kDownBN = 32` single-read `M=256+tail` fusion & QSA probes (tested & reverted)**:
  - Fusing both M-halves inside `hc_down_norm_gates_q8_kernel` (`kDownBN = 32`, `38,272 B` SMEM) passed `infernix_cuda_stack_check` (0 spills, 1.92s) and `infernix_hyper_connection_test` (57.32s) + needle `739184`, but regressed prefill (`16K 2-term 8.86k` vs `9.14k`, `32K 2-term 8.96k` vs `9.29k`, `32K 1-term 9.28k` vs `9.60k`) because halving `BN` doubled `W_down` DRAM fetches (`128` vs `64` CTAs) and serialized an extra `cp_wait<0>()` barrier inside every `kt` step. Reverted `hyper_connection_down_norm.cu`; verified restored (`infernix_cuda_stack_check` 0 spills, 32K 1-term **`9.60k tok/s`**, needle `739184` PASS).
  - 32K 1-term `--kv-dtype fp8` measured **`9.56k tok/s`**, needle `739184` PASS (`int8` KV `9.60k tok/s`); `--fast-path prompt-pv8` is rejected at startup for `NVFP4 dense, 4-bit expert activations, int8/fp8 KV`.
- **HC-down Tensor Core experiments under `--fast-path hc-i8-residual` (`src/ops/hyper_connection/hyper_connection_down_norm.cu`)**:
  - *W8A8 INT8 `mma_s8s8_k32_zero` (tested & reverted)*: Implemented `hc_down_norm_gates_q8_w8a8_kernel` (quantizing normalized residual in-SMEM per-32 to INT8 and accumulating `int32` MMA results with `w_scale * x_scale`). Fixed an initial 8-byte stack spill by single-buffering `ks = 0..1` (`0` spills, `infernix_hyper_connection_test` passed), but regressed prefill (`-1.6%` to `-1.8%`: 16K 2-term `8.98k` vs `9.14k`, 32K 2-term `9.12k` vs `9.29k`, 32K 1-term `9.45k` vs `9.60k`) because 32 `int32->float` `I2F` conversions + scale FMAs per `ks` + per-32 `amax` quantize saturated GB10's scalar pipes relative to direct BF16 accumulation. Replaced with FP8 E4M3 MMA below.
  - *Native GB10 FP8 E4M3 `mma_fp8_e4m3` (`DONE`)*: Implemented `hc_down_norm_gates_q8_fp8_kernel` (`Fp8Residual == true` under `--fast-path hc-i8-residual`; exact BF16 `Fp8Residual == false` untouched) using `32,704 B` SMEM (`REG: 90–120`, **`STACK: 0`**, `LOCAL: 0`) and native `m16n8k32.f32.e4m3.e4m3.f32` (`245.9 TFLOP/s` direct FP32 accumulation, zero per-`k32` scales). Verified: `infernix_cuda_stack_check` (Passed, 1.93s, 0 spills across 10,531 kernels), `infernix_hyper_connection_test` (Passed, 57.08s); 16K 2-term **`9.17k tok/s`** (`1.7s`), 16K 1-term **`9.46k tok/s`** (`1.6s`), 32K 2-term **`9.20k tok/s`**, 32K 1-term **`9.65k tok/s`** (`3.2s` TTFT, new peak), needle `739184` exact 7-token PASS on all 4 runs.
- **P2.1b 4-query/CTA `2-CTA/SM` `qsa_grouped_sparse_shared_kernel` (`tested & reverted`)**: Converted `qsa_grouped_sparse_shared_kernel` to 4 queries/CTA (`128` threads/block, `~36.3 KiB` SMEM, `REG:168`, `STACK:0`, `LOCAL:0`, 2 CTA/SM) and wired `pool_blk16` into `detail::qsa_prompt_attention`. Verified `infernix_cuda_stack_check` (1.92s), `infernix_qsa_int8_test` (32.25s), `infernix_qsa_select_test` (5.32s), and 16K needle `739184` PASS, but 16K cold prefill regressed (`8.70k` vs `9.17k` 2-term, `-5.1%`; `9.03k` vs `9.46k` 1-term, `-4.5%`) because it used BF16 `m16n8k16` MMA with synchronous INT8-to-BF16 SMEM unpacking and only 4-query KV sharing vs 3-CTA/SM `PairSparse`. Reverted `src/ops/qsa/qsa_prompt.{h,cu}` and the `qsa_prompt_attention` call-site change in `src/ops/qsa/qsa.cu` in favor of a double-buffered FP8 E4M3 `m16n8k32` sparse QSA design for `Fp8E4M3Row256`.
- **P2.1b `qsa_grouped_sparse_fp8_tc_kernel` (`Fp8E4M3Row256`, `DONE`)**: Implemented a double-buffered native FP8 E4M3 `mma_fp8_e4m3` (`m16n8k32`) sparse QSA kernel (`src/ops/qsa/qsa_prompt.{h,cu}`, `src/ops/qsa/qsa.cu`) under `--fast-path qsa-blk16-pool` for `KvCacheStorage::Fp8E4M3Row256`. Initial 16-query/CTA version hit `9.84k tok/s` at 16K 1-term (needle PASS) but spilled `8–72 B` post-`nvlink` due to 128 register accumulators hitting the 255-reg ceiling; converted cleanly to **8 queries/CTA** (`o0[16]..o3[16]`, `64` accumulators, `47,104 B` static + `16,928 B` dynamic SMEM, `REG:224`, **`STACK:0`**, `LOCAL:0`, `loc_p0` anchored to the aligned `blk16` boundary) while retaining Hadamard-256 Q rotation, per-row `k_scales`/`v_scales`, FP16 `mma_f16` on sink/local tiles, and native FP8 `P x V` with `vsc_max` normalization on remote tiles. Verified: `infernix_cuda_stack_check` (Passed, 1.89s, 0 spills across 10,513 kernels), `infernix_qsa_fp8_test` (Passed, 34.18s), `infernix_qsa_select_test` (Passed, 5.29s); `--kv-dtype fp8` 16K 2-term **`9.38k tok/s`** / 1-term **`9.73k tok/s`** (`1.6s`), 32K 2-term **`9.47k tok/s`** (`3.3s`) / 1-term **`9.83k tok/s`** (`3.1s` prefill, vs `9.56k` `fp8` KV baseline & `9.65k` `int8` KV peak), needle `739184` exact 7-token PASS on all 4 runs.
- **HC-up collapse native GB10 FP8 E4M3 `mma_fp8_e4m3` (`DONE`)**: Implemented `hc_up_collapse_norm_q8_fp8_kernel` in `src/ops/hyper_connection/hyper_connection_up_collapse.cu` (`fp8_res && T >= 1024` under `--fast-path hc-i8-residual`; exact BF16 `fp8_res == false` untouched) using `25,600 B` shared memory (`REG:80`, **`STACK:0`**, `LOCAL:0`, 3 CTAs/SM eligible), `kW8A8Stride = 80` SMEM padding, L2-cached BF16->FP8 `m` conversion, async `cp_async` Q8 `W_up` dequant, native `mma_fp8_e4m3`, and fused `HcCollapseNormEpilogue` into `x [H, T]`. Verified: `infernix_cuda_stack_check` (Passed, 1.95s, 0 spills), `infernix_hyper_connection_test` (Passed, 57.19s); `--kv-dtype fp8` (`+ qsa-blk16-pool + hc-i8-residual`) 16K 2-term **`9.45k tok/s`** / 1-term **`9.84k tok/s`** (`1.6s`), 32K 2-term **`9.59k tok/s`** (`3.2s`) / 1-term **`10.0k tok/s`** (`3.1s` prefill — broke `10k tok/s` milestone), needle `739184` exact 7-token PASS on all 4 runs.
- **P3.3 (`[EXACT]` — Single-CTA SMEM-fused `fused_narrow_omma_persistent_kernel` — tested & reverted)**: Implemented `FusedNarrowOmmaShared<G>` and `fused_narrow_omma_persistent_kernel<G, FusedCombine>` in `src/ops/offloaded_sparse_moe/cuda/narrow_a4_omma.cuh` for `use_xplane && PassPart::Both`, keeping quantized intermediates `h_smem` in SMEM (`SHARED:23056`/`26000`, `REG:103`, **`STACK:0`**, `LOCAL:0`, 4 CTAs/SM). Passed `infernix_cuda_stack_check` (1.89s, 0 spills) and all 4 MoE tests (`infernix_offloaded_moe_{layer,plan,wide}_test` + `infernix_w4a4_sparse_moe_test`), with `DFlash2-IncoAI + --lm-head-draft` decode (`--kv-dtype fp8`) measured at **`150.8 tok/s`** (`AL = 2.90`, `56.8%` acc, `88` rounds, `0` fallbacks). Prefill was flat end-to-end (`16K`: 2-term `9.47k`, 1-term `9.84k`; `32K`: 2-term `9.58k`, 1-term `9.98k`; needle `739184` PASS), while `nsys` revealed a `+6.26 ms` (`+9.9%`) kernel-level slowdown (`69.39 ms` vs `43.16 + 19.97 = 63.13 ms`) because 1 CTA/expert underutilizes 48 SMs on narrow tail `n_count` vs 336 CTAs fanning out `n_count * 32` slices/tiles while `h_base` (`~10 KiB`) already hits in L2. Reverted `narrow_a4_omma.cuh`.
- **P3.5 & P3.6 (`[EXACT / 0-TV]` — Grace CPU `DraftPrefetchWorker` Audit & Per-Row Cauchy-Schwarz `row_radius` Certificate in `tiered_lm_head`)**: Audited `src/models/qwen4_exp/program/program_impl.h` (`DraftPrefetchWorker`, `NgramProposer`/`SuffixAutomaton`, `DualGenNgramProposer`, recent-tail drafter routing competing against `DFlash2`/`MTP`). Extended `TieredLmHeadWeights` (`include/infernix/ops/tiered_lm_head.h`, `src/ops/screened_head/tiered_lm_head.cu`) with exact per-row L2 residual norm `row_radius` (`||w_v - w_hat_v||_2 * 1.0001f` in both `quant_hot_3bit_kernel` and `quant_cold_1bit_kernel`) and added `check_tiered_radius_certificate` in `tests/ops/test_screened_head.cpp` verifying `|dot(w_v - w_hat_v, x)| <= row_radius[v] * ||x||_2` with `0` violations across all `4,000` valid rows (BF16 & Q8) plus adversarial `w_v - w_hat_v` vectors. Verified: `infernix_cuda_stack_check` (1.84s, 0 spills), `infernix_ops_sampling_test screened_head` (`OK screened_head`), and `DFlash2-IncoAI + --lm-head-draft` decode **`150.8 tok/s`** (`AL = 2.90`, `56.8%` acc, `88` rounds, `0` fallbacks).
- **P1.6 (`[EXACT]` — CUDA-graphed `M = 4096`/`8192` prefill chunks)**: Added `prefill_graphs_[3]` and `replay_prefill_graph` in `src/models/qwen4_exp/program/program_impl.h` (extending `prepare_graph` with `enable_decode_l2 = false` so captured prefill chunks keep `reset_l2_persist_for_prefill()`). Initially testing `gate != nullptr` (`run_rows_behind`) hit a CPU/GPU capture race (`prefill_reader_` mutating `gate_ready()`/`ngram_slots_host_`) that broke 16K needle `739184` recall (`9.89k` -> refusal text), whereas `--no-cuda-graph` (`9.84k`) and `gate == nullptr` (`--ngram-residency ram`, `9.81k`) passed needle `739184` cleanly; restored `gate == nullptr` in `can_graph_prefill`. Verified: `infernix_cuda_stack_check` (`1.86s`, 0 spills), `infernix_qwen4_exp_fast_paths_test` (`0.06s`); `--ngram-residency ram` 1-term `--kv-dtype fp8`: 16K `chunk=4096` **`9.81k tok/s`** (`1.6s`), 32K `chunk=4096` **`9.91k tok/s`** (`3.1s`), 32K `chunk=8192` **`9.52k tok/s`** (`3.2s`), all needle `739184` PASS; `DFlash2-IncoAI + --lm-head-draft` decode **`150.5 tok/s`** (`AL = 2.90`, `56.8%` acc, `88` rounds, `0` fallbacks).
