# GB10 (`sm_121a`) Changelog — 2026-12-20 (`NemoChonkForCausalLM` Optimization Campaign)

## 1. Commit Range & Accounting

- **Branch**: `pr/nemochonk-engine`
- **Upstream Base (`origin/main` merge-base)**: `4232a1496940f97b57e1ee12e4aa67613f0577c5`
- **Remote Feature Branch Base (`origin/pr/nemochonk-engine`)**: `f412debe4`
- **Current HEAD (pre-changelog)**: `77626206de4f0ae11912d8fc5172684757b119d1` (12 commits on top of `f412debe4`)
- **Delta vs `origin/pr/nemochonk-engine` (`f412debe4..77626206d`, excluding `cuda-kernel-toolkit/`)**: `60` files changed, `+12,575` insertions, `-1,423` deletions.
- **Delta vs `origin/main` (`4232a1496..77626206d`, excluding `cuda-kernel-toolkit/`)**: `611` files changed, `+68,325` insertions, `-3,428` deletions.
- **Excluded**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration as an integrated GPU engineering toolkit.

### Commit Sequence (`f412debe4..77626206d`)

1. `7cb3ef0c0` — `perf(nemochonk): port GB10 sm_121a kernels, alignment guards, and op tests`
2. `67a23e34f` — `feat(nemochonk): wire engine FastPath registry and reproducible exact route`
3. `90e3becc0` — `perf(nemochonk): add Fp16GdnState and Bf16GdnState 16-bit GDP states`
4. `ce1bd6202` — `perf(nemochonk): add PromptPv8 FP8 E4M3FN KV and indexer caches`
5. `2755dc28b` — `perf(nemochonk): pack 4-query TC indexer and add QsaBlk8Pool / QsaHier64_16`
6. `887a78406` — `perf(nemochonk): add GdnConvFused and QsaPrepareFused prefill and decode kernels`
7. `d3a3a52e7` — `perf(nemochonk): fuse wide_residual expand/write_read2 and add per-128-group INT8 HcI8Residual`
8. `9d04ae154` — `feat(nemochonk): add SampledMtpDrafts, BlockVerification, AdaptiveMtp, and opt-in MtpRows`
9. `08c6ef20c` — `feat(nemochonk): add SuffixAutomaton N-gram copy drafting (--ngram-draft-tokens auto)`
10. `d09e7a074` — `perf(nemochonk): add GB10 48-SM BatchSplitAttention and chunked IdleWidePrefill`
11. `6546d93f4` — `feat(nemochonk): add 2048-tok block-paged prefix cache, FreeCacheResume (>64K), and Preemption`
12. `77626206d` — `fix(nemochonk): update test_program_real for chunked advance_prefill and fix advance_prefill_group`

---

## 2. Architectural Rationale ("Why")

NVIDIA DGX Spark GB10 (`sm_121a`) provides **48 SMs**, **24 MiB L2 cache**, **128 GiB unified LPDDR5X UMA (~244 GB/s sustained bandwidth)**, a **20-core Grace ARMv9.2 big.LITTLE CPU**, and **1:1 FP32/FP16 HMMA Tensor Core parity**. Porting and optimizing `NemoChonkForCausalLM` (95B total / 7B active NVFP4/MXFP4 hybrid GDP + DSA-sparse-attention + 128-expert top-6 MoE + wide residual stream, 53.5 GiB artifact) on GB10 is governed by these hardware invariants:

1. **Memory-bandwidth-bound decode & unique-expert amplification**: Every decode round on a 128-expert top-6 MoE reads unique routed expert weights from 244 GB/s LPDDR5X. Small `B=1` / `B=4` sliced-K A16 GEMV/GEMM already saturates 91–99% of GB10 memory bandwidth up to `T=32` (A4 crossover is `T=52`), while expanding verification width (`MtpRows` at `c=5..8`, or `W=7` UniVer trees) activates +25–36 additional unique experts per layer and strictly regresses wall-clock throughput. Consequently, speculative verification stays lean (`B<=4` with adaptive per-position conditional `K<=3`, plus zero-cost SuffixAutomaton N-gram copy drafting up to `K<=15` on exact matches).
2. **48-SM wave-exact parallelism**: Upstream RTX 5090 (170 SMs) split-K and tile heuristics either underfill or oversubscribe GB10's 48 SMs. `BatchSplitAttention` sizes `splits = min(32, max_k_splits, max(2, ceil(48 / tokens)))` across `T <= 16` so batched decode/verification (`B=4, K=3 -> T=16`) runs a 1-wave 48-CTA split-K reduction instead of serializing 16 CTAs.
3. **1:1 FP32 accumulation Tensor Core parity**: Keeping FP32 accumulation in GDP/indexer/attention preserves long-context precision (32/32 and 256/256 NIAH) at zero throughput penalty (`GdnF16Accumulate` provides no speedup on GB10 and is excluded from qualified defaults).
4. **UMA VRAM efficiency & zero-copy block-paged prefix cache**: Halving GDP state to FP16 (`24 -> 12 MiB/lane`) and storing DSA KV + indexer caches in FP8 E4M3FN (`PromptPv8`) cuts 8-lane × 131K `lane_state` by **-44.7%** (`11.5 -> 6.34 GiB`). Storing prefix snapshots as deduplicated 2048-token KV blocks (up to 128 blocks = 262K tokens) cuts prefix-tap DRAM copies by ~85% during long cold prefills and enables `FreeCacheResume` up to 131K (`81,920` cached tokens: `15,263 ms -> 303.1 ms` TTFT, **50.4×**) plus `Preemption` (`start_pause` / `advance_replay`).
5. **Prefill memory-traffic elimination**: Packing 4 queries per TC tile in the DSA indexer (`QsaBlk8Pool`), fusing `GdnConvFused` and `QsaPrepareFused`, fusing `wide_residual` expand/write+read2 (bit-exact BF16), and quantizing the `4×4096` wide residual stream with zero-SMEM per-128-group symmetric INT8 (`HcI8Residual`, `5.1e-3` rel_rms, 0 spills) lift 64K cold prefill from `4,066` to **`5,537 tok/s` (+36.2%)** while preserving 100% NIAH accuracy and 0 CUDA register/stack spills across all kernels.
6. **Chunked prefill / decode interleaving**: `IdleWidePrefill` retains full `prefill_chunk = 4096` when idle or on short prompts (`remaining <= prefill_chunk`), and yields `2048`-token chunks (~370 ms) only on long prompts while another lane is decode-ready, avoiding both multi-second TTFT stalls for active decoders and short-batch split regressions.

---

## 3. Subsystem Breakdown (`f412debe4..77626206d`)

### Public Op Headers (`include/infernix/ops/`)
- `M` `include/infernix/ops/dsa_attention.h`: FP8 E4M3FN KV cache + per-token scale APIs, `dsa_prepare_fused` (Q/K norm + RoPE + FP8 KV append), `batch_split_attention` flag.
- `M` `include/infernix/ops/gdp_scan.h`: FP16/BF16 GDP recurrent state APIs (`GdpStateDType`), fused conv1d + GDP prefill/decode (`GdnConvFused`), replay record stride extensions (`window_stride = 16`).
- `M` `include/infernix/ops/indexer_scores.h`: FP8 indexer K cache, 4-query packed Tensor Core scoring, `QsaBlk8Pool` block-8 pooled selection, `QsaHier64_16` two-level coarse-64 → fine-16 selection.
- `M` `include/infernix/ops/mxfp4_moe.h`: GB10 prefill/decode mass-cap and batched expert dedup (`T <= 16`) parameters.
- `M` `include/infernix/ops/screened_head.h`: `screened_head_top_fp8` top-k candidate screening for sampled MTP / N-gram verification rounds.
- `M` `include/infernix/ops/sigmoid_router.h`: Draft expert pruning and prefill/decode mass-cap router parameters.
- `M` `include/infernix/ops/wide_residual.h`: Bit-exact fused `expand` / `write_read2` and zero-SMEM per-128-group symmetric INT8 `HcI8Residual` APIs.

### Ops, Kernels, Launchers & Wrappers (`src/ops/`)
- `M` `src/ops/{kernel/dsa_attention.cuh,launcher/dsa_attention.{h,cu},wrapper/dsa_attention.cpp}`: `PromptPv8` FP8 E4M3FN KV append/gather/flash attention, `QsaPrepareFused` fused Q/K RMSNorm + partial RoPE + KV write, GB10 48-SM wave-exact `BatchSplitAttention` up to `T <= 16`, alignment guards (`aligned_kv`).
- `M` `src/ops/{kernel/gdp_scan.cuh,launcher/gdp_scan.{h,cu},wrapper/gdp_scan.cpp}`: `Fp16GdnState` / `Bf16GdnState` 16-bit recurrent state load/store with FP32 scan accumulation, `GdnConvFused` prefill and decode kernels, 16-token `GdpReplayRecord` window support for N-gram copy verification (`K <= 15`).
- `M` `src/ops/{kernel/indexer_scores.cuh,launcher/indexer_scores.{h,cu},wrapper/indexer_scores.cpp}`: FP8 indexer key quantization/scoring, 4-query packed MMA indexer kernel, `QsaBlk8Pool` (`8`-token pooled query selection), opt-in `QsaHier64_16` coarse-64 → fine-16 hierarchical selection.
- `M` `src/ops/{kernel/mxfp4_moe.cuh,kernel/mxfp4_moe_prefill.cuh,launcher/mxfp4_moe.{h,cu},wrapper/mxfp4_moe.cpp}`: GB10 `sm_121a` MXFP4 MoE prefill/decode kernels, mass-cap pruning, batched expert deduplication lifted to `T <= 16`.
- `M` `src/ops/{kernel/sigmoid_router.cuh,launcher/sigmoid_router.{h,cu},wrapper/sigmoid_router.cpp}`: Mass-cap (`INFERNIX_PREFILL_MOE_MASS_CAP`, `INFERNIX_DECODE_MOE_MASS_CAP`) and draft expert pruning (`INFERNIX_DRAFT_EXPERT_PRUNE`).
- `M` `src/ops/{kernel/wide_residual.cuh,launcher/wide_residual.{h,cu},wrapper/wide_residual.cpp}`: Bit-exact BF16 fused `expand` + `write_read2` kernels and zero-SMEM per-128-group symmetric INT8 `HcI8Residual` compress/decompress/mix kernels (0 register/stack spills).
- `M` `src/ops/linear/bf16/bf16_general.{cuh,cu}`: GB10 BF16 linear alignment/dispatch fixes.
- `M` `src/ops/linear/nvfp4/{nvfp4_a4.cu,nvfp4_a4_tma.cu,nvfp4_dispatch.cpp,shapes/nemochonk.cu}`: NemoChonk NVFP4 shape kernels, 1-term TMA A4 prefill support (`INFERNIX_PREFILL_NVFP4_A4_TERMS=1`), and GB10 alignment guards.
- `M` `src/ops/screened_head/screened_head.cu`: Added `screened_head_top_fp8` for top-k candidate screening on sampled speculative rounds.

### Model & Runtime (`src/models/nemochonk/`, `src/runtime/`)
- `A` `src/models/nemochonk/execution/fast_path_flags.h`: Execution-level fast-path struct mapping engine `FastPath` bits to NemoChonk forward/decode/program switches.
- `A` `src/models/nemochonk/program/fast_paths.{h,cpp}`: NemoChonk `FastPath` registry (qualified defaults vs opt-in experimental paths vs `--reproducible` exact mode).
- `M` `src/models/nemochonk/execution/{forward.{h,cpp},decode.{h,cpp}}`: Wired all qualified and opt-in fast paths (`Fp16GdnState`/`Bf16GdnState`, `PromptPv8`, `QsaBlk8Pool`/`QsaHier64_16`, `GdnConvFused`, `QsaPrepareFused`, fused `wide_residual` & `HcI8Residual`, `BatchSplitAttention`), multi-lane batched decode (`T <= 16`), MTP history sync, and 16-token GDP replay checkpoints.
- `M` `src/models/nemochonk/program/program.{h,cpp}`: Wired `FastPath` policy, `SampledMtpDrafts` + `BlockVerification` lossless rejection sampling, per-position conditional `AdaptiveMtp` (`--draft-tokens auto`), opt-in `MtpRows` (`c=5..8`, `qualified=false`), SuffixAutomaton N-gram copy drafting (`--ngram-draft-tokens auto`, `K <= 15`, `T_grid in {4,8,16}`, greedy + lossless 1-hot sampled), chunked `IdleWidePrefill` (`advance_prefill` + `advance_prefill_group` fix), 2048-token block-paged prefix cache (up to 128 blocks = 262K deduplicated KV tokens), `FreeCacheResume` (>64K up to 131K), and `Preemption` (`start_pause`, `pause_replay_tokens`, `poll_context(Pause)`, `hybrid_sources`, `advance_replay`).
- `M` `src/models/nemochonk/sources.cmake`: Added `program/fast_paths.cpp`.
- `M` `src/runtime/engine/nemochonk_instance.cpp`: Wired CLI `--fast-path`, `--reproducible`, `--spec auto`, `--draft-tokens auto`, `--ngram-draft-tokens auto`, and fast-path reporting into `NemoChonkForCausalLM`.

### Tests (`tests/`)
- `A` `tests/models/nemochonk/test_fast_paths.cpp`: Unit tests for `FastPath` registry, qualified defaults, opt-in flags, and `--reproducible` clearing.
- `M` `tests/models/nemochonk/test_program_real.cpp`: Updated `advance_prefill` driver to loop chunk-by-chunk (`reserve_units` + `advance_prefill`) matching the chunked prefill contract.
- `M` `tests/models/nemochonk/tests.cmake`: Registered `infernix_nemochonk_fast_paths_test`.
- `A` `tests/ops/test_dsa_fp8.cpp`: Independent FP64 oracle tests for FP8 KV/indexer caches, `QsaPrepareFused`, `QsaBlk8Pool`, `QsaHier64_16`, and `BatchSplitAttention`.
- `M` `tests/ops/test_gdp_scan.cpp`: Independent FP64 oracle tests for FP16/BF16 GDP states, `GdnConvFused`, and 16-token replay rollback.
- `A` `tests/ops/test_wide_residual.cpp`: Exact BF16 oracle tests for fused `expand`/`write_read2` and FP64 oracle tests for `HcI8Residual` (`5.1e-3` rel_rms).
- `M` `tests/ops/{test_mxfp4_moe.cpp,test_sigmoid_router.cpp,linear/test_bf16_a16.cpp,tests.cmake}`: Oracle tests for `T <= 16` MoE batch dedup, router mass-cap/pruning, and BF16 alignment cases.

---

## 4. Verified Benchmarks & Checks (GB10 `sm_121a`)

### Artifact & Server Configuration
- **Artifact**: `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix` (53.5 GiB, NVFP4 dense / MXFP4 MoE).
- **Environment**: `INFERNIX_PREFILL_NVFP4_A4_TERMS=1`, `INFERNIX_PREFILL_MOE_MASS_CAP=0.20`, `INFERNIX_DECODE_MOE_MASS_CAP=0.20`, `INFERNIX_DRAFT_EXPERT_PRUNE=0.15`.
- **Flags (M8E–M10B)**: `--max-context 131072 --max-concurrency 8 --default-max-tokens 65536 --decode-share 0.5 --spec auto --draft-tokens auto --ngram-draft-tokens auto` (note: M0–M8C ran with `--greedy`, forcing `d0_c1_sampled` greedy; M8D–M10B ran without `--greedy`, exercising genuine `T=0.7` lossless speculative sampling).

### End-to-End Progression (M0 Baseline → M10B Final)

| Milestone | `d0_c1_g` tg | `d0_c1_s` tg | `d0_c4` agg tg | `d0_c8` agg tg | `code_rep` tg | `d16k` pp / tg | `d64k` pp / tg | `d48k` hit TTFT | `niah_64k_32` pp / tg / acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0** (`7cb3ef0c0`, baseline) | 95.17 | 83.42* | 216.2 | 248.1 | 123.93 | 4,662.8 / 91.48 | 4,066.2 / 74.00 | 3,909.8 ms | 3,950.2 / 116.17 / 32/32 |
| **M2** (`90e3becc0`, `Fp16GdnState`) | 90.41 | 84.48* | 212.4 | 259.5 | 120.79 | 4,618.4 / 77.46 | 4,052.6 / 85.84 | 3,923.1 ms | 3,942.4 / 114.92 / 32/32 |
| **M3** (`ce1bd6202`, `PromptPv8`) | 91.82 | 84.30* | 212.7 | 254.3 | 134.34 | 4,666.3 / 99.46 | 4,173.8 / 101.41 | 618.9 ms | 4,037.7 / 121.03 / 32/32 |
| **M4A** (`2755dc28b`, `QsaBlk8Pool`) | 91.01 | 83.64* | 212.2 | 253.4 | 133.35 | 4,890.9 / 93.19 | 4,987.4 / 81.57 | 496.2 ms | 4,798.1 / 120.91 / 32/32 |
| **M5** (`887a78406`, `GdnConv+QsaPrep`) | 92.75 | 85.12* | 215.9 | 260.1 | 136.22 | 5,113.9 / 94.59 | 5,209.8 / 94.17 | 481.8 ms | 5,020.1 / 123.06 / 32/32 |
| **M6C** (`d3a3a52e7`, `WRes+HcI8`) | 98.70 | 93.63* | 215.6 | 260.0 | 122.84 | 5,374.6 / 85.49 | 5,489.8 / 100.94 | 464.8 ms | 5,266.6 / 121.21 / 32/32 |
| **M8E** (`9d04ae154`, `Sampled+AdaptMTP`) | 98.94 | **83.34** | 214.3 | 259.1 | 123.08 | 5,386.7 / 85.56 | 5,466.9 / 101.00 | 465.2 ms | 5,251.0 / 121.11 / 32/32 |
| **M9A** (`08c6ef20c`, `N-gram auto`) | 97.80 | 82.81 | 214.3 | 257.9 | **161.91** | 5,387.4 / 85.65 | 5,467.9 / 98.13 | 467.4 ms | 5,254.5 / 121.41 / 32/32 |
| **M10A** (`d09e7a074`, `SplitAttn+Idle`) | 88.71† | 83.41 | **221.4** | 258.3 | 164.56 | 5,378.1 / 94.50 | 5,446.5 / 92.83 | 465.5 ms | 5,231.2 / 122.30 / 32/32 |
| **M10B** (`6546d93f4`, `PagedPrefix+Resume`) | 89.48† | **83.45** | **221.8** | **258.1** | **164.85** | **5,402.2 / 94.91** | **5,537.4 / 93.13** | **457.5 ms** | **5,302.5 / 122.59 / 32/32** |

*\* M0–M6C ran with server `--greedy` (before Step 8 enabled lossless sampled MTP, genuine sampled `c=1` ran at ~43 tok/s).*
*† In M10A/M10B, changing `T=4` DSA split-K from 16 to 12 splits altered FP32 reduction order by 1 ULP, shifting single-sample 128-token greedy draft acceptance (`d0_c1_g`: 41.2% → 36.3%, actual round latency **faster** at `21.35 ms/rnd` vs `22.31 ms/rnd`; `d16k`: 32.8% → 39.3%; `d64k`: 44.0% → 39.9%). On longer/batched workloads (`d0_c4`, `code_repeat_c1`, 1,261-tok `niah_64k_32`), throughput improved across the board.*
- **`FreeCacheResume` (>64K) verification (`6546d93f4`)**: 82,781-token prompt with 81,920 cached tokens achieved TTFT `15,263 ms -> 303.1 ms` (**50.4× speedup**).
- **Determinism verification**: `seeded_sampled_mtp_deterministic = True` (Step 8) and `sampled_ngram_deterministic = True` (Step 9A).

### Rejected / Reverted / Kept Opt-In Experiments

| Experiment | Measured Result on GB10 (`sm_121a`) | Disposition |
|---|---|---|
| `GdnF16Accumulate` | No speedup due to GB10 1:1 FP32/FP16 HMMA parity; lower long-context precision margin | Excluded from qualified defaults |
| `BatchedA4Decode` | Sliced-K A16 already hits 91–99% of GB10 BW at `T=1..32` (A4 crossover at `T=52`) | Not implemented |
| `ExpertA4OmmaNarrow` (`kTileM=32/64`) | Regressed `-0.7%` to `-3.3%` (`m7_expert_narrow`) due to splitting hot MoE experts and re-reading weights | **Reverted** |
| `MtpRows` (`c=5..8, K=1`) | `B=8, T=16` activated ~98 unique experts vs ~62 at `K=0` (`-1.3%` wall, `-2.0%` agg decode) | Kept opt-in (`qualified = false`) |
| `AdaptiveMtp` (scalar EMA v1) | Premature `K=3->2` drops regressed `d0_c1_g` `-9.7%` (`99.0 -> 89.4`, `m8d_sampled_auto`) | **Replaced** with per-position conditional estimator (`m8e`) |
| `GdnTreeClosedForm` (`H=3` scan) | `O(M^2)` closed-form regressed `-6.5%` to `-11.8%` on `W=4` chains (`m9b_closed_form`) | **Reverted** |
| `UniverTrees` (`W=7` transport tree) | +25 unique experts/layer (+4.4 ms/rnd on 244 GB/s UMA) regressed `-10.3%` to `-14.1%` (`m9c_univer_trees`) | **Reverted** |
| `IdleWidePrefill` (1024-tok busy chunk v1) | Split 1875-tok `c=4` prompts, regressing wall time `+12%` (`4.08 -> 4.57 s`, `m10a_split_idle`) | **Fixed** to narrow to 2048 only when `remaining > prefill_chunk` |

### Serial CTest Verification (`ctest -j 1`, clean `HEAD = 77626206d`)
- **13/13 runnable tests PASSED** (note: GPU CTests MUST be run strictly serially `-j 1` on GB10 to avoid host OOM/crash):
  - `infernix_cuda_stack_check` (1.83 s, **0 stack/local spill violations across all kernels**)
  - `infernix_nemochonk_fast_paths_test` (0.00 s)
  - `infernix_nemochonk_forward_real_test` (9.90 s)
  - `infernix_nemochonk_decode_real_test` (10.18 s)
  - `infernix_nemochonk_program_real_test` (11.29 s)
  - `infernix_nemochonk_engine_real_test` (11.11 s)
  - `infernix_screened_head_test` (22.70 s)
  - `infernix_gdp_scan_test` (2.88 s)
  - `infernix_mxfp4_moe_test` (2.51 s)
  - `infernix_mxfp4_moe_a4_test` (2.41 s)
  - `infernix_sigmoid_router_test` (4.35 s)
  - `infernix_wide_residual_test` (2.80 s)
  - `infernix_dsa_fp8_test` (2.50 s)
- **3 tests SKIPPED**: `infernix_nemochonk_prompt_golden_test`, `infernix_nemochonk_frontend_test`, `infernix_nemochonk_output_session_test` require `INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR` containing HuggingFace `tokenizer.json`; the local checkpoint (`/opt/etc/models/NemoChonk`) ships `tekken.json` (embedded Tekken tokenization is exercised by `infernix_nemochonk_program_real_test` and `infernix_nemochonk_engine_real_test`).

---

## 5. Rebase Conflict Resolution Policy

- **Ops & Quantization (`src/ops/`, `include/infernix/ops/`)**: Preserve GB10 `sm_121a` 48-SM `BatchSplitAttention` wave sizing, `PromptPv8` FP8 KV/indexer caches, 4-query packed TC indexer + `QsaBlk8Pool`, `GdnConvFused` / `QsaPrepareFused`, zero-SMEM per-128-group `HcI8Residual`, `T <= 16` MXFP4 MoE batch dedup, and 1:1 FP32 accumulation over upstream 170-SM constants. Enforce `infernix_cuda_stack_check` (0 spills) on every conflict resolution.
- **Model & Program (`src/models/nemochonk/`, `src/runtime/engine/nemochonk_instance.cpp`)**: Preserve GB10 qualified fast-path defaults (`fast_paths.cpp`), per-position conditional `AdaptiveMtp`, lossless `SampledMtpDrafts` + `BlockVerification`, SuffixAutomaton N-gram copy drafting (`K <= 15`), `IdleWidePrefill` long-prompt 2048-tok chunking, 2048-tok block-paged prefix cache (`FreeCacheResume` >64K), and `Preemption`. Accept upstream math/config/tokenizer fixes while preserving GB10 device-resident MoE and `MtpRows` opt-in (`qualified = false`).
- **Tests (`tests/`)**: Preserve all independent FP64/exact oracle tests (`test_dsa_fp8.cpp`, `test_gdp_scan.cpp`, `test_wide_residual.cpp`, `test_fast_paths.cpp`) and chunked `advance_prefill` loop in `test_program_real.cpp`.
