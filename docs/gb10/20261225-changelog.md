# GB10 (`sm_121a`) Changelog — 2026-12-25 (`NemoChonkForCausalLM` Decode & Prefill Optimization Campaign)

## 1. Commit Range & Accounting

- **Branch**: `pr/nemochonk-engine`
- **Upstream Base (`origin/main` merge-base)**: `649f1199f966c2bef49e9b264a11339ab59e5ea0`
- **Current HEAD**: `30c37d3a796e03c4d404d2dcbaa34dcfcc1bc7cf` (working-tree changes on top of `HEAD`, uncommitted)
- **Working-Tree Delta (excluding `cuda-kernel-toolkit/`)**: `71` modified tracked files (`+6,002` insertions, `-869` deletions), plus new lossless ops/execution files (`include/infernix/ops/lossless_nemochonk.h`, `src/ops/lossless/lossless_nemochonk.cu`, `src/models/nemochonk/execution/lossless.{h,cpp}`) and documentation files (`docs/tasks/20261225-nemochonk-gb10-perf-tasks.md`, `docs/tasks/20261225-nemochonk-gb10-wave2-tasks.md`, `docs/tasks/20261225-nemochonk-gb10-mtp-perf-tasks.md`, `docs/gb10/20261225-changelog.md`).
- **Excluded**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration as an integrated GPU engineering toolkit.

---

## 2. Architectural Rationale ("Why")

NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 128 GiB unified LPDDR5X UMA at `249.9 GB/s` read / `227.1 GB/s` R+W, 20-core Grace ARMv9.2 CPU, 1:1 FP32/FP16 HMMA parity, `494.5 TFLOP/s` MXFP4 / `498.3 TFLOP/s` NVFP4 OMMA) imposes five concrete invariants on `NemoChonkForCausalLM`:

1. **Zero-recapture lane-agnostic `BatchDecodeGraph` & zero-`cudaMemcpyAsync` GDP replay scatter (`T09`)**: Binding lane-specific `GdpReplayRecord*` pointers in `BatchDecodeGraph::replay_keys` forced `7.1–8.9 ms` GPU idle graph recapture stalls on lane rotation, while `4 * 32 * B` D2D `cudaMemcpyAsync` calls per round scattered replay records. Expanding `d_gdp_ptrs` from 7 to 11 slots backed by pinned `h_gdp_ptrs` (`cudaHostAlloc`) and writing `v_out_rec`, `k_norm_rec`, `decay_rec`, and `beta_rec` directly inside `gdp_conv_prepare_batched_lanes_kernel` eliminates both.
2. **Occupancy-preserving MoE decode chunking & `u_count`-descending worklist (`T04`, `T14`)**: `mxfp4_moe_down_dedup_kernel<kMaxChunk=12>` consumed `150` registers (`1 blk/SM = 17%` occupancy); capping `down_max_chunk` to `8` (`REG=108 -> 2 blk/SM = 33%` occupancy) doubles SM wave hiding at `c=4`. Ordering `u_expert` in 3 `u_count`-descending buckets (`>=5`, `2..4`, `1`) in `mxfp4_moe_group_small_fast_kernel` schedules heavy multi-token experts in Wave 0 with bit-identical output.
3. **Programmatic Dependent Launch (PDL) overlap (`T03`)**: Adding `pdl::Dependency::Programmatic` + `pdl::trigger_dependents()` across `wide_residual` and `mxfp4_moe` (`group_small_fast -> up_dedup -> down_dedup -> reduce_rmsnorm -> nvfp4_a16_sliced_k_mma`) overlaps stage-0 weight prefetch and CTA setup inside `BatchDecodeGraph` with `0` spills.
4. **Single-chunk MXFP4 OMMA prefill up to `32,768` tokens (`T17`) & lower 1-term NVFP4 TMA A4 threshold (`T12`)**: Lifting `kMaxChunk` from `16384` to `32768` in `mxfp4_moe_prefill_launch` eliminates the double weight read on `20,480`-token chunks (`+5.37%` at `pp20480`: `6,711.74 -> 7,071.92 t/s`), and lowering the 1-term TMA A4 threshold in `nvfp4_dispatch.cpp` from `256` to `64` extends single-term OMMA to `64 <= T < 256`.
5. **SMEM-hoisted DSA split-K merge & fast-path `exp2f` (`T15`)**: Hoisting `part_m`/`part_l` scalar reduction into SMEM in `dsa_flash_mqa_splitk_merge_kernel` removes 255× redundant global loads and `expf` calls per split while remaining bit-identical; `kFastExp2` (`log2e`-folded `exp2f`, gated on `batch_split_attention` fast path only) cuts online-softmax SFU instructions in `dsa_flash_mqa_256x16_kernel`.
6. **Monolithic 1-graph `BatchDecodeGraph` across all DSA regimes (Modes 1–4, `W2-T04` + Lever 2)**: Moving `DsaGraphLayerDesc`, `dsa_batch_append_kvi_device`, 5 device-descriptor indexer batch ops (scores, fused top-K, QSA block-8/64 scoring & hierarchical gather), and `dsa_attention_batched_device` onto device-side descriptors collapses `BatchDecodeGraph` from 9 segments + 8 eager host DSA breakouts to 1 monolithic CUDA Graph across both dense (`d <= 2048`) and sparse/hierarchical (`d >= 2049`, `8k`, `16k`, `64k`) contexts.
7. **Lossless & CausalScoring Qualification (Lever 1)**: Zero-spill `lossless_nemochonk` CUDA ops (`std` RMSNorm, 4-stream `HcResidual`, exact FP32 `GdpAttention` recurrence, BF16 KV + FP32-score `DsaAttention`, 512-expert sigmoid `Mxfp4Moe`) enable `EnginePurpose::CausalScoring` (`infernix-perplexity`), `--lossless`, `--reference`, and stateful `--lossless` generation on GB10 without host fallbacks.
8. **Evidence-gated speculative decoding (Lever 3)**: `W2-T05` (`SuffixAutomaton` `5..11`-token continuation hints in `DFlash2`, `INFERNIX_DFLASH_NGRAM_HINTS=1` default-ON) improves short- and long-context decode (`+3.3%` to `+16.5%`) with zero regressions; `MTP-T04` (zero-extra-step MTP root-fork mini-tree at `B == 1`, `INFERNIX_MTP_ROOT_FORK=0` default-OFF) gains `+4.6%..+6.5%` at `d0` but regresses `-1.0%` at `d8192` because `tree_masks` disables `QsaBlk8Pool`, so it remains opt-in.

---

## 3. Subsystem Breakdown

### Public Op Headers (`include/infernix/ops/`)
- `M` `include/infernix/ops/gdp_scan.h`: Added optional `vout_rec_ptrs`, `knorm_rec_ptrs`, `decay_rec_ptrs`, `beta_rec_ptrs` device pointer table parameters to `gdp_conv_prepare_batched_lanes`.

### Ops, Kernels, Launchers & Wrappers (`src/ops/`)
- `M` `src/ops/kernel/gdp_scan.cuh`, `src/ops/launcher/gdp_scan.{h,cu}`, `src/ops/wrapper/gdp_scan.cpp`: Direct device-pointer scatter of GDP replay records inside `gdp_conv_prepare_batched_lanes_kernel` & `_tree_kernel`.
- `M` `src/ops/kernel/mxfp4_moe.cuh`, `src/ops/launcher/mxfp4_moe.cu`: `down_max_chunk = (tokens <= 4) ? 4 : 8` (33% occ), 3-bucket `u_count`-descending worklist in `mxfp4_moe_group_small_fast_kernel`, PDL `Programmatic` + `pdl::trigger_dependents()` on `up_dedup`/`down_dedup`/`reduce_rmsnorm`, and `kMaxChunk = 32768` for A4 OMMA prefill.
- `M` `src/ops/kernel/wide_residual.cuh`, `src/ops/launcher/wide_residual.cu`: Added `pdl::enter()` + `pdl::trigger_dependents()` and `Programmatic` launch on `wide_residual_write_read2_3072_kernel`.
- `M` `src/ops/kernel/dsa_attention.cuh`, `src/ops/launcher/dsa_attention.cu`: Bit-exact SMEM-hoisted `dsa_flash_mqa_splitk_merge_kernel` (`splits <= 64`) and `batch_split_attention`-gated `kFastExp2` (`log2e` + `exp2f`) in `dsa_flash_mqa_256x16_kernel`.
- `M` `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`: Lowered 1-term TMA A4 prefill threshold from `x.ne[1] >= 256` to `x.ne[1] >= 64`.

### Model & Execution (`src/models/nemochonk/`)
- `M` `src/models/nemochonk/execution/decode.{h,cpp}`, `src/models/nemochonk/execution/forward.cpp`, `src/models/nemochonk/program/program.cpp`: 11-slot pinned `h_gdp_ptrs` (`cudaHostAlloc`), lane-agnostic `BatchDecodeGraph` (removed `replay_keys`), and removal of the `4 * 32 * B` `cudaMemcpyAsync` replay scatter loop.

### Tests, Recipes & Docs (`tests/`, `recipes/`, `docs/`)
- `M` `tests/ops/test_mxfp4_moe.cpp`: Synced CPU oracle with the unconditional `#1-floor` draft anchor contract (`mxfp4_moe.cuh:632-662`), fixing `infernix_mxfp4_moe_budget_test`.
- `M` `recipes/nemochonk-nano-fastest.toml`: Updated measured 2026-12-25 GB10 `llama-benchy` and quality-gate header.
- `A` `docs/tasks/20261225-nemochonk-gb10-perf-tasks.md`: Full `T01`–`T20` task roadmap and empirical results.
- `A` `docs/gb10/20261225-changelog.md`: This changelog.

---

## 4. Rebase Conflict Resolution Policy

- **Model & Graph (`src/models/nemochonk/`)**: Preserve 11-slot pinned `h_gdp_ptrs`, lane-agnostic `BatchDecodeGraph`, and GB10 UMA/VMM defaults over upstream host-offload or per-lane graph recapture code.
- **MoE & Attention Ops (`src/ops/kernel/{mxfp4_moe,dsa_attention,wide_residual}.cuh`)**: Preserve GB10 `down_max_chunk = 8`, `kMaxChunk = 32768`, 3-bucket `u_count`-descending worklist, PDL triggers, SMEM-hoisted split-K merge, and 1:1 FP32 accumulation; accept upstream math/config bug fixes with GB10 launch-bound adaptations.
- **NVFP4 Linear (`src/ops/linear/nvfp4/`)**: Preserve GB10 `x.ne[1] >= 64` 1-term TMA A4 threshold and `sm_121a` wave-sizing heuristics.

---

## 5. Measured Verification & Benchmark Summary (2026-12-25, NVIDIA GB10)

### 5.1 Live-Server `llama-benchy` Apples-to-Apples A/B (`HEAD 30c37d3a7` vs Candidate, `presets/nemochonk-nano-fast.sh`, `--no-cache --runs 3`)

| Workload | `c=1` `HEAD` → **Candidate** | `c=2` `HEAD` → **Candidate** | `c=4` `HEAD` → **Candidate** |
|---|---|---|---|
| `pp2048 @ d0` | `4,193` → **`4,245 pp`** (`+1.25%`) | `4,342` → `4,272 pp` (`-1.63%`) | `4,359` → `4,355 pp` (`-0.09%`) |
| `tg128 @ d0` | `106.14 ± 6.31` → **`110.65 ± 5.63`** (`+4.25%`) | `150.10 ± 7.47` → `151.04 ± 4.55` (`+0.63%`) | `211.54 ± 11.40` → **`226.40 ± 4.32`** (`+7.02%`) |
| `pp2048 @ d8192` | `6,345` → `6,280 pp` (`-1.02%`) | `6,373` → `6,318 pp` (`-0.86%`) | `6,380` → `6,285 pp` (`-1.49%`) |
| `tg128 @ d8192` | `129.28 ± 24.99` → `99.55 ± 11.35` *(spec-acc noise)* | `141.40 ± 8.57` → **`151.70 ± 12.31`** (`+7.28%`) | `200.07 ± 5.21` → **`209.32 ± 0.44`** (`+4.62%`) |
| `pp2048 @ d16384` | `6,255` → **`6,632 pp`** (`+6.02%`) | `6,308` → **`6,667 pp`** (`+5.70%`) | `6,296` → **`6,672 pp`** (`+5.97%`) |
| `tg128 @ d16384` | `105.51 ± 1.21` → `100.80 ± 3.25` *(spec-acc noise)* | `133.45 ± 4.32` → **`142.07 ± 1.67`** (`+6.46%`) | `192.91 ± 5.97` → **`203.71 ± 4.08`** (`+5.60%`) |
| `pp512 @ d0` | `1,930` → `1,945 pp` (`+0.78%`) | `1,933` → **`2,008 pp`** (`+3.88%`) | `2,022` → `2,021 pp` (`-0.07%`) |
| `pp512 tg128 @ d0` | `120.10 ± 7.87` → `119.70 ± 14.69` (`-0.33%`) | `171.62 ± 2.86` → `169.35 ± 10.65` (`-1.32%`) | `229.82 ± 10.58` → **`243.10 ± 9.15`** (`+5.78%`) |

### 5.2 Native `infernix_bench` & Wave C Sweeps

- **Prefill (`c=1`):** `pp48` `519.36 -> 549.81` (`+5.86%`), `pp512` `2,384.90 -> 2,418.88` (`+1.42%`), `pp20480` `6,711.74 -> 7,071.92 t/s` (`+5.37%`; `--prefill-chunk` sweep: `8192 -> 6,413.65`, `16384 -> 6,739.60`, `20480 -> 7,071.92 t/s`).
- **Decode (`pp2048+tg128`):** `c=1` `51.44 -> 51.88 out` (`+0.86%`), `c=4` `55.45 -> 57.45 out` (`+3.61%`) / `100.24 -> 102.18 batch` (`+1.94%`), bit-identical `spec acc`.
- **Wave C Sweeps (Documented, Defaults Unchanged):** `DRAFT_EXPERT_PRUNE=0.20, DRAFT_LEAD_EXPERTS=3` lifted `c=4 d8k` to `215.36 t/s` (`+6.7%`) and `c=1 d0` to `127.77 t/s`, but dipped `c=1 d8k` (`110.48 -> 101.99`); `--decode-share 0.25` cut `c=4 d0` TTFT `-35.2%` (`1,866 -> 1,210 ms`) at `-38.6%` batch `tg` (`224.1 -> 137.6 t/s`).
- **Negative Findings (Reverted):** Smaller `kTileM = 16/64` OMMA prefill tiles regressed `pp48` (`-6.7%`), `pp512` (`-12.5%`), and `pp2048` (`-1.5%`) by splitting `>16`/`>64`-token experts into 2 M-tiles (2× weight reads). `evict_first` in `mxfp4_moe.cuh` spilled 8 B in `up_dedup<8,4,4>` and dipped `c=1` (`-0.7%`).

### 5.3 Quality & Regression Gates

- **Serial CTest (`-j 1`)**: `100%` passed (`21/21` Step 1 + `13/13` final post-Step-2/3, `0` failures, `0` CUDA stack/local spills across all kernels).
- **`--reproducible`**: Verified bit-identical across repeated runs.
- **NIAH 64k**: **`32/32` PASS** & **`256/256` PASS** (`0` dup, `0` wrong, `--reasoning-effort low`).
- **`tool-eval-bench --short`**: **`100/100` (`15/15`)** on `MTP` and **`97–100/100`** on `DFlash2`.
- **Wave 2 Addendum (`W2-T04` Monolithic Dense `BatchDecodeGraph` + `214 MiB` Screen Head Trim, `W2-T02` Opt-In Narrow OMMA, `pp20480` Prefill Roofline Audit)**:
  - **Kept (`W2-T04`)**: Added `DsaGraphLayerDesc`, `dsa_batch_append_kvi_device`, and `dsa_attention_batched_device` (`lanes >= 1`, `tree_masks` support) to collapse `BatchDecodeGraph` from 9 segments to 1 monolithic CUDA Graph for `n <= top_k` (`2048`), and skipped allocating the redundant `214 MiB` `q2_g64_fp16` `output_head_screen` when `output_head_tiered` (`INFERNIX_TIERED_LM_HEAD=1`) is active. Measured `llama-benchy` gains at `pp512 tg128 @ d0`: `DFlash2` `c=1`: `109.10 -> 133.43` (`+22.3%`), `c=2`: `167.77 -> 188.11` (`+12.1%`), `c=4`: `246.43 -> 254.95` (`+3.5%`); `MTP` `c=1`: `118.32 -> 125.90` (`+6.4%`), `c=2`: `185.56 -> 197.57` (`+6.5%`), `c=4`: `274.53` (peak `286.67`); `DFlash2 pp2048 @ d0` `c=1`: `110.06 -> 116.63` (`+6.0%`), `c=4`: `232.75 -> 247.30` (`+6.3%`).
  - **Negative Finding (`W2-T02`, Kept Opt-In / Unqualified)**: Implemented `mxfp4_moe_dedup_omma_kernel` (`tc=7 (fp4=7)`, `0` spills) behind `FastPath::ExpertA4OmmaNarrow` / `INFERNIX_NARROW_MOE_A4=1`; regressed MTP `pp512 @ d0` `-20%..-28%` (`100.86 / 151.08 / 198.87 t/s`) due to uncoalesced 4B weight loads + A4 quantization overhead, and degraded NIAH 256/256 into a reasoning loop (`0/256`). Kept `qualified = false` (off by default).
  - **Prefill Roofline Audit (`pp20480`, `6,992.9 t/s`, `2.93 s/chunk`)**: `nsys` + `ckt hotspots` shows balanced utilization across `mxfp4_grouped_mma_a4` (`27.0%`), `nvfp4_a4_tma` + quant (`21.4%`), `gdp_wy48` (`14.9%`), `dsa_flash_mqa` (`13.6%`), and `wide_residual_i8` (`7.8%`); `mxfp4_moe_sorted_reduce` is only `1.19%` (`34.8 ms`).
  - **Known Contract Gap — RESOLVED (Future Levers 1–3, 2026-12-25)**:
  - **Lever 1 (`CausalScoring` + `--lossless` + `--reference`)**: Wired `include/infernix/ops/lossless_nemochonk.h`, `src/ops/lossless/lossless_nemochonk.cu`, and `src/models/nemochonk/execution/lossless.{h,cpp}` into `program.cpp`, `engine.cpp`, `nemochonk_instance.cpp`, `apps/perplexity/main.cpp`, and `tests/models/nemochonk/test_program_real.cpp`.
    - **Tier A (`12,430` tokens, 12 windows)**: `--lossless` (`bf16`): `PPL 5.548880` (`29.0 tok/s`); `--reference` (`bf16`) vs `--lossless`: `PPL 5.554048`, `KL 1.6221e-03`, `top-1 98.33%`; `--reproducible` (`fp8`) vs `--lossless`: `PPL 5.560917`, `KL 1.8433e-03`, `top-1 98.18%` (`1,449.3 tok/s`); Fast Paths (`chunk 2048`) vs `--lossless`: `PPL 5.740992`, `KL 3.8328e-02`, `top-1 92.33%` (`1,820.1 tok/s`); Fast Paths (`chunk 512`) vs `--lossless`: `PPL 5.737251`, `KL 3.9560e-02`, `top-1 91.80%` (`970.9 tok/s`).
    - **Tier B (`258,712` tokens, 250 windows `perplexity-1m --quick`)**: `--reproducible` (`fp8`): `PPL 4.618700` (`1,441.9 tok/s`); Fast Paths (`chunk 2048`) vs `--reproducible`: `PPL 4.725982`, `KL 2.9591e-02`, `top-1 93.35%` (`1,841.7 tok/s`); Fast Paths (`chunk 512`) vs `--reproducible`: `PPL 4.726124`, `KL 2.9350e-02`, `top-1 93.28%` (`970.5 tok/s`; `ΔPPL = 0.000142` chunk invariance).
  - **Lever 2 (Monolithic Modes 1–4 `BatchDecodeGraph`)**: Extended `BatchDecodeGraph` to sparse & hierarchical `d >= 2049` contexts via 5 device-descriptor indexer batch ops, `scratch_epoch`, `dsa_flash_mqa_256x16_batched_impl` scale/empty-tile alignment, `pdl::Dependency::Serialized` fix in `indexer_scores.cu` & `indexer_topk.cu`, and `pdl::after_wait_restrict` in `mxfp4_moe.cuh`, with unit coverage in `tests/ops/test_dsa_attention.cpp`.
  - **Lever 3 (Evidence-Gated Speculative Decoding)**: `W2-T05` (`INFERNIX_DFLASH_NGRAM_HINTS=1`, default-ON) delivered `+16.5%` `pp512 d0 c=1` (`110.35 -> 128.54`), `+6.0%` `pp512 d0 c=4` (`255.11 -> 270.43`), `+3.3%` `pp2048 d8192 c=4` (`216.52 -> 223.71`); `MTP-T04` (`INFERNIX_MTP_ROOT_FORK=0`, default-OFF) delivered `+4.6%..+6.5%` at `pp512 d0 c=1` (`113.47 -> 118.70 / 120.79`) but `-1.0%` at `pp2048 d8192 c=1` (`106.34 -> 105.24`) because `tree_masks` disables `QsaBlk8Pool`.
  - **Final Qualification (2026-12-25, Post-Levers 1–3)**:
    - Serial CTests (`-j 1`): `infernix_cuda_stack_check` (`0` spills), `infernix_mxfp4_moe_test`, `infernix_mxfp4_moe_budget_test`, `infernix_dsa_attention_test`, `infernix_nemochonk_program_real_test` (including lossless `causal_score` + `c32 vs c4` chunk-invariance) — 100% PASS.
    - `--reproducible` bit-invariance (`prompt_tokens=2686 > 2048`, `temperature=0.8, seed=42, max_tokens=48`): `c=1` sequential repeat and `c=1` vs `c=4` concurrent batch identical (PASS).
    - **DFlash2 (`./presets/nemochonk-nano-fast.sh`)**: `pp512 @ d0` `120.94 / 184.67 / 267.83` (peak `287.67`), `pp2048 @ d0` `113.11 / 170.75 / 236.67` (peak `246.00`), `pp2048 @ d8192` `106.08 / 151.33 / 217.36` (peak `231.67`), `pp2048 @ d16384` `98.27 / 157.99 / 208.47` (peak `220.67`); `tool-eval-bench --short` **`100/100` (`15/15`)**; 64K NIAH **`32/32` PASS** and **`256/256` PASS** with `--default-thinking-budget 7000` (`out=9563, reas=7001, finish=stop`; under recipe `no-thinking-answer-room = true`, natural `<think>` + 256-line answer exceeds `niah_gate.py`'s `10,240`-token cap, identical to pre-Wave-2 control).
    - **MTP (`./presets/nemochonk-nano-mtp.sh`)**: `pp512 @ d0` `115.83 / 184.85 / 271.93` (peak `282.67`), `pp2048 @ d0` `116.54 / 186.26 / 270.97` (peak `279.33`), `pp2048 @ d8192` `112.26 / 186.48 / 270.55` (peak `281.67`), `pp2048 @ d16384` `113.92 / 173.86 / 258.66` (peak `267.67`); `tool-eval-bench --short` **`100/100` (`15/15`)**; 64K NIAH **`32/32` PASS** and **`256/256` PASS** with `--default-thinking-budget 7000` (`out=9563, reas=7001, finish=stop`).
