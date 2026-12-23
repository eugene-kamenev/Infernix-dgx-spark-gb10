# 2026-12-14 — GB10 Decode Quick-Wins (`GammaDownshift`, Tiered 3+1-bit LM-Head) & Prefill Optimization (`5.91k → 8.02k tok/s`)

> **Terminology note (added 2026-12-16).** In this historical record, "0-TV" means the
> proposal-law or named-workload check stated in the entry (greedy replay, a Monte-Carlo TVD
> bound, or a same-hidden LM-head certificate), not universal equality across verification
> widths or tree shapes. ALDRISE V8.0 §4.4 shows that a width/tree change alters accumulation
> order; such changes are numerical fast paths and need the quality gate. "bit-identical" is
> scoped to the named kernel, hidden vector or Op output.

Base commit: `pr/dspark-prefill-dflash2-gb10` (`315e599f9`, branched off `origin/main` `67173a204`).
Hardware / Toolchain: NVIDIA DGX Spark **GB10 (`sm_121a`, 48 SMs, 24–32 MiB L2, 128 GiB LPDDR5X UMA @ ~235 GB/s sustained)**, CUDA 13.0, Linux aarch64.
Excluded directory: `cuda-kernel-toolkit/` (integrated profiling/math toolkit, unchanged).

## Architectural Rationale (GB10 `sm_121a`)

1. **Memory-bandwidth-bound decode (`~235 GB/s` LPDDR5X UMA)**:
   - **Adaptive `GammaDownshift` (`INFERNIX_ADAPTIVE_GAMMA=1`, exact `0-TV`)**: on high-entropy stretches where the drafter's EMA acceptance falls, stepping the speculative verify width down (`15 → 11 → 7 → 4` for `DSpark`, `7 → 5 → 3` for `DFlash2`) with hysteresis avoids wasting full-width verification bandwidth while preserving exact target sampling (`0-TV`).
   - **Tiered 3-bit Hot (32K) + 1.008-bit Cold Hadamard-32 + Exact BF16/Q8 Top-64 LM-Head (`INFERNIX_TIERED_LM_HEAD=1` + `--fast-path screened-lm-head`, Apache-2.0)**: shrinks the LM-head screen footprint to ~79 MiB (vs full BF16/Q8 vocab projection), achieving 100% character-for-character identical output at `T=0.0` while lifting decode speed by `+9.6%` to `+10.5%` over exact LM head (`+2.2%` over the 2-bit screen).
2. **Prefill memory & Tensor Core saturation on 48 SMs / 24 MiB L2**:
   - **Fused `mHC` `inv_rms`-only route (bit-identical)**: eliminates materializing the `[8192, T]` BF16 `normalized` buffer (`67.1 MiB × 160` sub-layers = **`10.74 GiB`** of DRAM writes saved per 8K prefill). Both `combine_inject_vec8_kernel` (`CombineNextNorm::kInvRms`) and `inject_inv_rms_vec8_kernel` write only `inv_rms [4, T]` (`64 KiB`); `hc_down_norm_gates_q8_kernel` (`BN=64`, `cp_async`, 2 CTA/SM, tail-folded `gridX=2`) normalizes in-place in SMEM and fuses `gates` (`SiLU` + `inject`) in the epilogue; `hc_up_collapse_norm` normalizes on the fly in the collapse epilogue.
   - **1-term dynamic NVFP4 A4 Dense + MoE prefill (`INFERNIX_PREFILL_NVFP4_A4_TERMS=1`, `INFERNIX_PREFILL_MOE_A4_TERMS=1`) + `fused_combine` for `A4Residual`**: cuts NVFP4 A4 quantization and Tensor Core MMA passes in half during prefill (`T >= 256`) and accumulates `DownAccumEpilogue` directly into `fused_combine_bf16` for `FastQ-RHT16` / `Swift-Qwen4`.

## Subsystem Breakdown

- **Decode Quick-Wins (`A`/`M`)**:
  - A `src/runtime/speculative/gamma_downshift.h` — clean-room C++20 hysteresis verify-width downshift (`for_block8()`).
  - A `include/infernix/ops/tiered_lm_head.h`, `src/ops/screened_head/tiered_lm_head.cu` — Apache-2.0 tiered 3-bit hot (32K) + 1-bit cold Hadamard-32 + exact BF16/Q8 Top-64 LM head (`tiered_lm_head_compact` for target verification and `tiered_lm_head_topk` with deterministic warp Top-16 sort for `DFlash2 --lm-head-draft`).
  - M `src/ops/screened_head/sources.cmake`, `src/core/temporary_switches.cpp`, `src/models/qwen4_exp/execution/{dflash2.cpp,parameters.h,parameters.cpp,forward.cpp}`, `src/models/qwen4_exp/program/program_impl.h`.
  - M `tests/runtime/test_draft_length.cpp`, `tests/ops/test_screened_head.cpp`.
- **Prefill Optimizations (`A`/`M`)**:
  - A `src/ops/hyper_connection/hyper_connection_down_norm.{h,cu}` — `hc_down_norm_gates_q8_kernel` (`BN=64`, `cp_async`, 2 CTA/SM, tail-folded `gridX=2`, fused `gates` epilogue, 0 spills).
  - M `include/infernix/ops/hyper_connection.h`, `src/ops/hyper_connection/{hyper_connection.cu,hyper_connection_up_collapse.{h,cu},sources.cmake}` — `inv_rms_vec8_kernel`, `inject_inv_rms_vec8_kernel`, `hc_up_collapse_norm`, `hyper_connection_mix_with_inv_rms`.
  - M `src/ops/offloaded_sparse_moe/cuda/{moe_layer.cu,narrow_a4_omma.cuh,wide_expert.{cuh,cu}}` — `CombineNextNorm::kInvRms`, `DownAccumEpilogue<G, true>` for `A4Residual`, 1-term MoE A4 residual opt-in.
  - M `src/ops/linear/nvfp4/{nvfp4_a4.cu,nvfp4_dispatch.cpp,shapes/n12288_k2048.cu}` — 1-term NVFP4 A4 dense prefill (`Tiled256` & 0-spill `Tiled128`).
  - M `src/models/qwen4_exp/program/fast_paths.cpp`, `src/models/qwen4_exp/execution/forward.cpp` — auto-qualified `FastPath::Nvfp4A4Pair` for `FastQ-RHT16`, `pre_norm_buf` `FP32 [S, T]` `inv_rms` wiring, `a4r_fused_ok` enablement.
- **Recipes, Presets & Docs (`M`/`A`)**:
  - M `presets/_qwen4_35b_common.sh` — enables GB10 decode + prefill optimizations by default for all non-exact `qwen4-35b-a3b-*` recipes (all env-overridable; `qwen4-35b-a3b-exact` pinned off).
  - M `recipes/qwen4-35b-a3b-*.toml` (all 7 non-exact base recipes + `dspark-experimental.toml`), `recipes/experiments/*.toml`, `presets/experiments/{qwen4-35b-a3b-dflash2-incoai-1m.sh,swift-qwen4-35b-a3b-dspark-32k-1m.sh}`.
  - M `recipes/README.md`, `presets/README.md`, A `docs/gb10/20261214-changelog.md`.

## Measured Performance Comparisons (GB10 `sm_121a`)

### 1. Cold Prefill Progression (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16`, `int8` KV, `chunk=4096`, `--greedy`)

| Configuration | 8K (`8,859` tok) | 16K (`16,823` tok) | Delta vs Baseline | Needle `739184` |
|---|---:|---:|---:|:---:|
| Baseline (`FastQ-RHT16`, pre-PR) | `5.91k tok/s` | — | — | PASS |
| + Auto-qualified `Nvfp4A4Pair` | `6.84k tok/s` | — | `+15.7%` | PASS |
| + `fused_combine` A4R (2-term default) | `7.06k tok/s` | — | `+19.5%` | PASS |
| + 1-term NVFP4 A4 Dense & MoE | `7.63k tok/s` | — | `+29.1%` | PASS |
| + **Fused `mHC` `inv_rms`-only (2-term default)** | **`7.67k tok/s`** | **`7.84k tok/s`** | **`+29.8%` / `+32.7%`** | PASS |
| + **Fused `mHC` `inv_rms`-only (1-term opt-in)** | **`7.97k tok/s`** | **`8.02k tok/s`** | **`+34.9%` / `+35.7%`** | PASS |

### 2. Single-Stream Decode Quick-Wins (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16`, `T=0.0`, 256 new tok)

| Drafter / Workload | Exact Baseline | + `GammaDownshift` | + Tiered 3+1-bit LM-Head | Combined | Delta |
|---|---:|---:|---:|---:|---:|
| `DSpark-32K` — Prose | `69.5 tok/s` | `77.8 tok/s` | — | `77.8 tok/s` | `+11.9%` |
| `DSpark-32K` — C++20 Code | `83.1 tok/s` | `105.2 tok/s` | — | `105.2 tok/s` | `+26.6%` |
| `DFlash2-IncoAI` — Prose | `98.3 tok/s` | `111.5 tok/s` | — | **`122.9 tok/s`** | **`+25.0%`** |
| `DFlash2-IncoAI + --lm-head-draft` — Code | `114.4 tok/s` | — | **`125.4 tok/s`** | **`125.4 tok/s`** | **`+9.6%`** |
| `DFlash2-IncoAI + --lm-head-draft` — Code (`tiered_lm_head_topk`) | `121.8 tok/s` | — | **`128.7 tok/s`** (`+5.7%`, identical `AL=2.32`) | **`167.7 tok/s`** (`EXPERT_TAIL_SKIP=1`, lossy) | `+5.7%` / `+37.7%` |
| `DFlash2-IncoAI + --lm-head-draft` — Prose (`tiered_lm_head_topk`) | `147.5 tok/s` | — | **`148.4 tok/s`** (`+0.6%`, identical `AL=2.82`) | **`186.7 tok/s`** (`EXPERT_TAIL_SKIP=1`, lossy) | `+0.6%` / `+26.6%` |
| `DFlash2-IncoAI + --lm-head-draft` — Math `<think>` | `260.8 tok/s` | — | **`292.6–294.6 tok/s`** (`AL=6.71`) | **`292.6 tok/s`** | **`+12.2%`** |

### 3. Multi-Lane Scaling (`llama-benchy`, `DFlash2-IncoAI + --lm-head-draft`, `nvfp4` KV, `128K/lane`)

| Concurrency | Aggregate Decode | Per-Request Decode | Peak | Notes |
|---:|---:|---:|---:|---|
| `c = 1` | `134.3 tok/s` (`int8`: `152.9 tok/s`) | `134.3 tok/s` | — | `pp4096` `7,549 tok/s` (pre-mHC) |
| `c = 2` | `201.8 tok/s` (`int8`: `222.7 tok/s`) | `100.9 tok/s` (`113.8`) | — | Linear scaling |
| `c = 4` | `284.7–288.6 tok/s` | `75.2 tok/s` | `303.5 tok/s` | — |
| `c = 6` | `298.7 tok/s` | `53.2 tok/s` | `323.0 tok/s` | — |
| `c = 8` | **`317.6–325.7 tok/s`** | **`42.6 tok/s`** | **`347.0 tok/s`** | `+18.1%..+20.1%` vs `dflash2_rows_=4` |

### 4. Evaluated & Reverted Experiments (Honest Disclosure)

- **`DFlash2-IncoAI` in `NVFP4` (`mlp/gate+up` 4-bit)**: measured `+3.9%` on Code (`126.5` vs `121.8 tok/s`) but regressed Prose by **`-10.8%`** (`131.5` vs `147.5 tok/s`, `AL 2.36` vs `2.82`); `nsys --cuda-graph-trace=node` confirmed `DFlash2` MLP is only `2.6%` of decode time (`30.3 ms` of `1,158 ms`) → reverted.
- **Fixed `draft-tokens = 7 + GammaDownshift` vs `draft-tokens = auto`**: Infernix's calibrated `auto` policy beat `7 + GammaDownshift` across all three workloads (`126.5` vs `117.1` Code, `131.5` vs `117.9` Prose, `295.2` vs `265.8` Math) → recipes keep `draft-tokens = "auto"`.
- **ALDRISE `DSpark` (moved to dedicated branch `feat/aldrise-dspark`)**: `DFlash2-IncoAI` (`525 MB`) outperformed `DSpark-32K` (`2.6 GB`) across every GB10 benchmark (prose `122.9` vs `77.8 tok/s` `+58%`, code `125.4` vs `105.2 tok/s` `+19%`, math `288.6 tok/s`, multi-lane `c=8` `325.7 tok/s`), so the `DSpark` implementation was isolated onto `feat/aldrise-dspark` to keep PR #27 focused and lean.
- **`qsa_grouped_sparse_kernel` (8 sparse queries/CTA, 8-way warp merge)**: passed all 4 QSA oracles (`bf16`, `int8`, `fp8`, `nvfp4`) and 0 spills, but regressed 8K prefill by **`-9.3%`** (`7.19k` vs `7.93k`) due to larger union block counts across 8 queries and lower occupancy (1 vs 3 CTA/SM) → reverted.
- **First iteration of `hc_down_norm_gates_q8_kernel` (`BN=128`, 1 CTA/SM, synchronous `LDG.128`)**: added `+47.6 ms` on `mHC down` (`673 us` vs `451 us`) → replaced by `BN=64`, `cp_async`, 2 CTA/SM v2 (`7.97k` @8K, `8.02k` @16K).
- **`n260_k8192` `r132_t64_k64_a2` for `T > 2048`**: measured `-0.9%` slower at `T=4096` (`6.81k` vs `6.87k`) → reverted.

## Reproducibility Guide

```bash
# 1. Build binaries and run verification gates (0 spills + unit/oracle tests)
ninja -C build-native -j "$(nproc)" infernix infernix-serve \
  infernix_ops_projection_test infernix_ops_sampling_test \
  infernix_draft_length_test infernix_qwen4_exp_fast_paths_test
ctest --test-dir build-native -R \
  "infernix_cuda_stack_check|infernix_hyper_connection_test|infernix_draft_length_test|infernix_qwen4_exp_fast_paths_test" \
  --output-on-failure
./build-native/tests/infernix_ops_sampling_test screened_head

# 2. Reproduce 8K cold prefill + needle recall (2-term exact-ish vs 1-term opt-in)
MODEL="models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix"
NGRAM="models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram"

# 2-term default (~7.67k tok/s @8K, ~7.84k tok/s @16K)
./build-native/apps/infernix "$MODEL" --ngram-volume "$NGRAM" --ngram-residency ram \
  --max-context 16384 --kv-dtype int8 --prefill-chunk 4096 \
  --expert-a4-activations --a8-activations --greedy --max-new 24 \
  --prompt "$(cat /tmp/needle_8k.txt)"

# 1-term opt-in (~7.97k tok/s @8K, ~8.02k tok/s @16K)
INFERNIX_PREFILL_MOE_A4_TERMS=1 INFERNIX_PREFILL_NVFP4_A4_TERMS=1 \
./build-native/apps/infernix "$MODEL" --ngram-volume "$NGRAM" --ngram-residency ram \
  --max-context 16384 --kv-dtype int8 --prefill-chunk 4096 \
  --expert-a4-activations --a8-activations --greedy --max-new 24 \
  --prompt "$(cat /tmp/needle_8k.txt)"

# 3. Serve with base presets (different contexts & lanes, all GB10 optimizations on by default)
./presets/qwen4-35b-a3b-1m-1lane.sh                    # 1M context, 1 lane (MTP + n-gram)
./presets/qwen4-35b-a3b-1m-4lane.sh                    # 1M context, 4 lanes
./presets/qwen4-35b-a3b-262k-8lane-524k-pool.sh        # 262K context, 8 lanes (524K shared pool)
./presets/experiments/qwen4-35b-a3b-dflash2-incoai-1m.sh # 1M, DFlash2-IncoAI + --lm-head-draft
./presets/qwen4-35b-a3b-exact.sh                       # Deterministic BF16/A16 reference (all fast paths off)

# 4. Multi-lane throughput reproduction via llama-benchy (e.g. c=1,2,4,8)
llama-benchy --base-url http://127.0.0.1:8080/v1 --model Qwen4ExpForCausalLM \
  --pp 2048 4096 --tg 256 --concurrency 1 2 4 8
```

## Rebase Conflict Resolution Policy

- Preserve GB10 `inv_rms`-only fused `mHC` (`hyper_connection_down_norm.{h,cu}`, `hc_up_collapse_norm`, `CombineNextNorm::kInvRms`), fused `Q8_G32_FP16` `mHC` MMA (`T=5..16`), 1-term NVFP4 A4 prefill opt-in switches, `GammaDownshift`, `tiered_lm_head`, and multi-level `LiteTree` (`choose_greedy_lite_tree` / `choose_sampled_lite_tree` / `build_lite_tree_row`) over upstream unfused defaults.
- Keep `qwen4-35b-a3b-exact` strictly free of approximate fast paths (`a8-activations`, `screened-lm-head`, `1-term A4`, `draft-expert-prune`).

---

## Follow-up PR #28 (`pr/gb10-mhc-q8-mma-litetree`, based on `origin/main` `7257f5e5f`)

### Subsystem Breakdown
- M `src/ops/hyper_connection/hyper_connection_mix_fused.{h,cu}`, `tests/ops/test_hyper_connection.cpp` — raised `kHcMixFusedMaxColumnsQ8` from `4` to `16` and added `hc_down_partials_q8_mma_kernel` (HMMA.16816 + cluster DSMEM, `REG:72..80`, `STACK:0`, `LOCAL:0`) and `hc_up_collapse_q8_mma_kernel` (`REG:61..67`, `STACK:0`, `LOCAL:0`) for `TCap = 8, 16` with per-32-group FP16 scales.
- M `src/models/qwen4_exp/program/{mtp_gating.h,dflash2_program.cpp,program_impl.h}`, `tests/models/qwen4_exp/test_speculative.cpp` — added `choose_greedy_lite_tree`, `choose_sampled_lite_tree`, and `build_lite_tree_row` (levels `j <= 2`, `reach >= 0.55`, `p_j < 0.70` for `j >= 1`, QSA guard preserved), fixed `dflash2_verify_planes` multi-side parent plane copy and `chain_A = accepted_branch - 1` accounting, plus unit tests and a 100k-trial Monte Carlo 0-TV check (`TVD < 0.008`).

### Isolated A/B: `mHC` Q8 MMA (`T = 5..16`) (`INFERNIX_TMP_NO_UNIVER_TREES=1`, `fp8` KV, `T=0.0`, 256 tok)

| Workload / Mode | `Q8_MMA=OFF` (`max_cols=4`) | `Q8_MMA=ON` (`max_cols=16`) | `ms/round` (`OFF → ON`) | Delta (`tok/s`) |
|---|---:|---:|---:|---:|
| `dt=auto` Code | `95.0 tok/s` (`128` rds) | **`123.5 tok/s`** (`110` rds) | `21.05 → 18.84 ms` (`-10.5%`) | **`+30.0%`** |
| `dt=auto` Prose | `114.2 tok/s` (`104` rds) | **`128.5 tok/s`** (`110` rds) | `21.55 → 18.11 ms` (`-16.0%`) | **`+12.5%`** |
| `dt=auto` Math `<think>` | `263.7 tok/s` (`40` rds) | **`301.8 tok/s`** (`42` rds) | `24.27 → 20.20 ms` (`-16.8%`) | **`+14.4%`** |
| `dt=7` (`W=8`) Code | `102.9 tok/s` (`104` rds) | **`117.4 tok/s`** (`108` rds) | `23.92 → 20.19 ms` (`-15.6%`) | **`+14.1%`** |
| `dt=7` (`W=8`) Prose | `94.8 tok/s` (`116` rds) | **`120.5 tok/s`** (`98` rds) | `23.28 → 21.68 ms` (`-6.9%`) | **`+27.1%`** |
| `dt=7` (`W=8`) Math `<think>` | `243.6 tok/s` (`41` rds) | **`305.6 tok/s`** (`40` rds) | `25.63 → 20.94 ms` (`-18.3%`) | **`+25.5%`** |

### Multi-Level `LiteTree` A/B (`fp8` KV, 256 tok, `Q8_MMA=ON`)

| Mode / Workload | `TREE=OFF` | `LiteTree=ON` | Delta | `AL` (`OFF → ON`) | Exactness |
|---|---:|---:|---:|---:|---|
| Greedy (`T=0.0`) Code | `127.9 tok/s` | **`131.3 tok/s`** | **`+2.7%`** | `2.27 → 2.40` | Bit-identical (`0-TV`) |
| Greedy (`T=0.0`) Prose | `132.4 tok/s` | **`140.1 tok/s`** | **`+5.8%`** | `2.32 → 2.66` | Bit-identical (`0-TV`) |
| Greedy (`T=0.0`) Math `<think>` | `308.4 tok/s` | **`310.8 tok/s`** | **`+0.8%`** | `6.07 → 6.07` | Bit-identical (`0-TV`) |
| Sampled (`T=0.6`, `seed=42`) Code | `116.6 tok/s` | **`127.6 tok/s`** | **`+9.4%`** | `2.07 → 2.34` | `0-TV` (100k MC `TVD < 0.008`) |
| Sampled (`T=0.6`, `seed=42`) Prose | `116.2 tok/s` | **`137.7 tok/s`** | **`+18.5%`** | `2.09 → 2.63` | `0-TV` (100k MC `TVD < 0.008`) |

### `llama-benchy` (`infernix-serve`, `presets/qwen4-35b-a3b-262k-8lane-524k-pool.sh`, `pp=2048`, `tg=128`)
*(Disclosure: `tiktoken` was unavailable in the `llama-benchy` venv so it fell back to `gpt2` for prompt sizing, making `pp2048` token counts approximate; `tg128` uses server-reported stream usage counts. Coherence test PASSED.)*

| Concurrency | `pp2048` (tok/s) | `tg128` total (tok/s) | `tg128` per-req (tok/s) | Peak (tok/s) | TTFT (ms) |
|---:|---:|---:|---:|---:|---:|
| `c=1` | `6,883.70 ± 101.71` | **`142.16 ± 0.37`** | `142.16` | `143.28` | `265.82` |
| `c=2` | `6,982.01 ± 95.31` | **`193.10 ± 14.27`** | `105.08` | `211.50` | `529.56` |
| `c=4` | `7,015.16 ± 33.26` | **`293.64 ± 3.55`** | `81.33` | `328.00` | `1,045.50` |
| `c=8` | `7,054.66 ± 8.57` | **`364.15 ± 2.49`** | `49.81` | **`404.00`** | `2,109.25` |

### Evaluated & Reverted Experiments (PR #28)
- **`Swift-Qwen4-35B-A3B` `W4Dense` (`nvfp4_mse` on GDN/QSA/PLE)**: passed 8K needle `739184` (`8.17k tok/s` prefill), but lowered `DFlash2-IncoAI` `AL` (`2.70 → 2.63` Code, `2.57 → 2.44` Prose, `6.22 → 5.93` Math), yielding `0.0%` Code / `-2.6%` Prose / `-0.5%` Math vs `Q8Dense` (`FastQ-RHT16`) → artifact removed.
- **Adaptive Router Tail-Skip (`INFERNIX_EXPERT_TAIL_SKIP_WEIGHT=0.04/0.06`)**: regressed at `0.04` (`121.8` Code / `129.9` Prose vs `131.5` / `140.1` off) because `routing_weights` + `resident_tail_skip` overhead outweighed the few skipped experts → reverted.
