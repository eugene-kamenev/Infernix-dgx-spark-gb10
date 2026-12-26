# GB10 Changelog — 2026-12-26

## Commit range & accounting

- **Upstream sync base (`origin/main`)**: `eec44a906` (incorporating `7c4178afd`, `29fddce4c`, `2aded7b93`, `81cb19f8b`, and `eec44a906` on top of `82500f473`).
- **PR #40 branch**: `feat/muse-dspine` (merged `origin/main` at `c0b84c22b`, preserving the one-preset/one-recipe-per-model structure).
- **Excluded toolkit**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration.
- **Discarded experiments (not merged)**: per-row MXFP4 W1 bit-plane repack (`88.9–94.8` vs `97.3 tok/s` raw W1 on NemoChonk DFlash2) and streaming top-2048 DSA indexer (`-2.3%` to `-4.5%` vs `QsaBlk8Pool` at 16K–64K).

## Architectural rationale ("Why")

- **Unified 128 GiB GB10 (`sm_121a`) UMA & quality-preserving defaults**: NemoChonk-Nano uses `max-context = 1048576` with `max-concurrency = 4` and `kv-capacity = "auto"` over `origin/main`'s dynamic shared CUDA VMM KV pool (`2 MiB` granularity), keeping GDP state, FP8 scales, indexer `cached_idx`, and DFlash2 cyclic rings statically resident for CUDA Graph pointer stability.
- **Exact target LM head vs 3-bit hot drafter**: Unlike `origin/main` `eec44a906` (which defaults `INFERNIX_TIERED_LM_HEAD=1` on the target), NemoChonk defaults `INFERNIX_TIERED_LM_HEAD=0` on target verification to prevent multilingual degradation while still building the 32K 3-bit hot + 1-bit cold Had-32 index strictly for DFlash2 draft proposals (`+2.58%` geometric-mean `tg128`, winning `7/9` cells in same-binary `llama-benchy runs=3` A/B).
- **Always-thinking Mistral V15 contract**: NemoChonk maps `enable_thinking=false` / `reasoning_effort="none"` to `"low"` effort and always opens `[THINK]` in its own output (`starts_in_reasoning == false`), so both `PromptSummary::allows_reasoning` (from `origin/main` `81cb19f8b`) and `translate.cpp` keep `thinking.budget`, `thinking_answer_room`, and `thinking.loop` active.
- **Official Mistral 5 sampling**: `temperature = 1.0`, `top-p = 1.0`, `top-k = 0`, `min-p = 0.005` avoids the loop risk and lower DFlash2 acceptance seen with `top-p = 0.95` (`28.5% / 1.93 tok/rnd / 65.3 tok/s` vs `25.4% / 1.77 / 61.4 tok/s` on Italian prose).

## Subsystem breakdown

| Subsystem | Action | Files & changes |
|---|---|---|
| Core runtime & serving | `M` | `src/serve/translate.cpp` (keep `thinking.budget` / `thinking.loop` active on `NemoChonkForCausalLM` even if `enable_thinking=false`); `origin/main` `81cb19f8b` provides `PromptSummary::allows_reasoning` in `include/infernix/types.h` and `src/serve/generation_service.cpp`. |
| NemoChonk model & frontend | `M` | `src/models/nemochonk/frontend/output_session.cpp` (reasoning-loop guard + drop unhandled Tekken control tokens such as `<SPECIAL_...>`, `[INST]`); `src/models/nemochonk/execution/{parameters.h,parameters.cpp,forward.cpp}` (decouple `tiered_head_for_target` default `false` from DFlash2 32K 3-bit hot drafter index; retain `origin/main` tiered MTP path). |
| Tests & quality tools | `M` | `tests/models/nemochonk/test_output_session.cpp` (loop-guard and special-token tests); `tests/ops/test_mxfp4_moe.cpp` (align `do_budget` oracle in both `run_draft_prune_case` and `run_prefill_draft_prune_case` with kernel top-1 non-base protection); `tools/quality/han_contamination_gate.py` (probe `reasoning_effort=none` and size always-thinking CJK controls to `max(max_tokens, 1024)`). |
| Presets, recipes & docs | `M` | `presets/nemochonk-nano.sh`, `recipes/nemochonk-nano.toml` (clean lossless env defaults, official `1.0 / 1.0 / 0.005` sampling, `reasoning-loop = "conclude"`, `thinking_answer_room` enabled, `max-context = 1048576`, `kv-capacity = "auto"` over shared VMM KV pool); `README.md`, `docs/{installation,inkling2-mini,muse-glimmer}.md`, `presets/README.md`, `recipes/README.md`, and updated lane/1M preset recipes. |

## Verification evidence (GB10 `sm_121a`, CUDA 13 aarch64)

- Pre-merge NemoChonk validation: `infernix_nemochonk_{decode,program,engine,vision}_real_test` PASS, `infernix_mxfp4_moe_{test,a4_test,budget_test}` PASS (after oracle fix), `italian_quality_probe` 8/8 PASS (0 loops, 0 leaks, 0 Han, 0 empty replies), `han_contamination_gate` 0/60 Han (60/60 visible `content`, 4/4 CJK positive controls PASS), NIAH 32K & 128K 32/32 PASS (`finish=stop`).
- Post-merge full build & 17-target CTest gate + `--plan` checks recorded in the PR #40 update.

## Rebase conflict resolution policy

- **One preset/recipe per model**: keep `presets/nemochonk-nano.sh` and `recipes/nemochonk-nano.toml` (delete upstream `presets/nemochonk-nano-fast.sh` and `recipes/nemochonk-nano-mtp.toml` on sync).
- **LM head policy**: preserve `tiered_head_for_target = false` default on NemoChonk target with 32K 3-bit hot rows on DFlash2 draft proposals, while accepting upstream `tiered_lm_head.cu` kernel fixes and VMM KV pool hardening.
- **Serving & reasoning**: prefer model-neutral `PromptSummary::allows_reasoning` from `origin/main` over hardcoded architecture checks where equivalent.

## Muse Glimmer 1.5 30B GB10 optimization campaign (M0 → M5)

### Changes kept (`10` files, `+200 / -92`, `0` new stack/local spills)

| Subsystem | Action | Files & changes |
|---|---|---|
| NVFP4 shapes & TMA cutoff | `M` | `src/ops/linear/nvfp4/shapes/muse_glimmer.cu` (`down [6656,19968]` A4: `T<=16 -> T16R64`, `T<=32 -> T32R64`, `T<=128 -> T128R128Resident`, `T>128 -> TMA`; `qkvg [8704,6656]` & `output [6656,4096]` `launch_invariant`: `w8` `sliced_k` through `T=32`, `nvfp4_linear_invariant_ring<Geometry, 8>` for all `T>32` removing the `T>128 -> sliced<64,8,1>` cliff); `src/ops/linear/nvfp4/nvfp4_static_a4.h` (`nvfp4_n6656_k19968_tma_layout` threshold `1152 -> 256`). |
| Fused decode/verify MLP | `M` | `include/infernix/ops/linear_swiglu.h` (`kRoundedMlpFusedMinTokens = 1`); `src/ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.cu` (extend `rounded_mlp_fused_nvfp4` to `T=1..255` via MMA + `SwiGluA4PlanesEpilogue<1, ..., RoundedSwiGluProduct>`, using `T128R128Pipelined` at `T=129..255` for `0` spills); `src/models/muse_glimmer/execution/trunk.cpp` (guard `apart` with `if constexpr (ops::kRoundedMlpFusedMinTokens > 1)`); `tests/ops/linear/test_nvfp4_muse.cpp` (expand fused MLP test widths to `1..1160`). |
| Prefill chunk & elementwise | `M` | `src/models/muse_glimmer/execution/text_kernels.cu` (vectorize `qkv_rows_kernel` to 4 heads/CTA, 1 warp/head, `uint2` loads/stores, warp-local RoPE and INT8-G64 reduction with zero `__syncthreads()`, preserving `block_sum` order; drop unused `qk_feature`); `src/models/muse_glimmer/execution/residual_rms_fused.cu` (reuse `hold[]` so `branch` is read once in `post_residual_next`, preserving exact BF16 order); `recipes/muse-glimmer-1.5-30b.toml` (`prefill-chunk = 2048`, max supported Muse chunk; drop stale unlinked comment); `docs/installation.md`. |

### Rejected / reverted experiments (not left in tree)

- **`Wide<6656>::kPassTiles = 4` (`src/ops/screened_head/screened_head_wide.cu`)**: spilled `REG:254 STACK:72` in `infernix_cuda_stack_check` (`xr[13][4]` takes 208 regs/thread); immediately reverted (`Tiles=3` stays `REG:244 STACK:0`).
- **`T128R128Resident` fused MLP epilogue at `T=129..255`**: spilled `STACK:16/24`; replaced with `T128R128Pipelined` (`0` spills).
- **`ngram-draft-tokens = "auto"` default**: `+0.5%` on `muse_2k.json` (`78.8` vs `78.4 tok/s`, same `36` rounds / `219` accepted); left opt-in.

### Measured results (GB10 `sm_121a`, CUDA 13 aarch64)

- **Cold-L2 microbenchmarks (`infernix_linear_bench --flush-mib 32`)**:
  - `down [6656,19968] A4`: `T=40..64` `544.6–562.0 -> 362.3–367.6 us` (`-33.5%` to `-34.6%`); `T=96` `695.7 -> 372.5 us` (`-46.5%`); `T=128` `809.8 -> 383.8 us` (`-52.6%`); `T=192` `1072.2 -> 473.9 us` (`-55.8%`); `T=512..1152` `-5.3%` to `-24.4%`.
  - `qkvg [8704,6656] A16-invariant`: `T=20..32` `273–274 -> 173.9–223.0 us` (`-18.4%` to `-36.6%`); `T=256..2048` `1691.6–13591.6 -> 554.8–5312.3 us` (`-60.9%` to `-68.0%`).
  - `output [6656,4096] A16-invariant`: `T=16` `77.7 -> 73.5 us` (`-5.4%`); `T=20..32` `138.1–147.3 -> 81.7–106.5 us` (`-27.7%` to `-40.8%`); `T=256..2048` `788.3–6393.6 -> 264.0–1971.3 us` (`-66.5%` to `-69.2%`).
- **Deterministic CLI (`muse_2k.json`, `max-new=256, seed=42, temp=0.0`)**: prefill `3.06k` (`chunk=512`) / `3.83k` (`chunk=2048`) → `4.11–4.15k tok/s` (`+35%` vs `chunk=512`); decode `74.7 -> 78.4–79.4 tok/s` (`+5.0%` to `+6.3%`, `37 -> 36` rounds, `217 -> 219` accepted). 8K prompt prefill: `3.50k` (`chunk=512`) → `4.14k tok/s` (`+18.3%`).
- **`llama-benchy` M0 → M5 (`--tokenizer gpt2 --pp 2048 --tg 128 --runs 2`, exact coherence match `EXACT_MATCH_M0=True`)**:
  - `pp2048`: `c1 d0` `2902 -> 3377` (`+16.4%`), `c1 d8192` `3050 -> 3889` (`+27.5%`), `c1 d16384` `2959 -> 3783` (`+27.9%`), `c2 d0` `2879 -> 3350` (`+16.4%`), `c4 d0` `2765 -> 3290` (`+19.0%`), `c2 d8192` `3052 -> 3847` (`+26.1%`), `c4 d8192` `3019 -> 3800` (`+25.9%`).
  - `tg128`: dominated by unseeded `temperature=1.0` acceptance variance across random text slices (`mean_acc` `49.3%` in M0 vs `39.4%` in M5); server-side `d0` mean `ms/round` `97.6 -> 95.6 ms` (`-2.0%`), `d8k` `97.5 -> 98.5 ms` (`+1.0%`), `req#4` coherence `55.5 -> 62.0 tok/s` (`+11.7%`), `req#1` `49.2 -> 48.9 tok/s` (M5 auto-widened trees from `1,444` to `2,441` drafted cols after faster wide `down`).
- **Verification**: `infernix_cuda_stack_check` PASS (`0` spills, `11,936` kernels), `infernix_muse_glimmer_text_kernels_test` PASS, `infernix_screened_head_test` PASS, `infernix_linear_nvfp4_muse_test` PASS (`T=1..1160`), `infernix_muse_glimmer_text_forward_real_test` PASS (`82.45s`), `infernix_muse_glimmer_lossless_real_test` PASS (`456.35s`), `./presets/muse-glimmer.sh --plan` PASS (`1,048,576` tokens/lane, `42.2 GiB` remaining). Skipped: `infernix_muse_glimmer_residual_rms_fused_test` (`cc == 120` guard) and `infernix_muse_glimmer_program_real_test` (separate DFlash2 artifact env var unset).

## Muse Glimmer 1.5 30B GB10 Round 2 (R1–R3)

### Changes kept (`10` files, `+425 / -147`, `0` new stack/local spills)

| Subsystem | Action | Files & changes |
|---|---|---|
| Group-major quad-slice invariant ring | `M` | `src/ops/linear/nvfp4/nvfp4_schedule.cuh`, `src/ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh`, `src/ops/linear/nvfp4/nvfp4_invariant_ring.cuh`, `src/ops/linear/nvfp4/shapes/muse_glimmer.cu`, `tests/ops/linear/test_nvfp4_muse.cpp`: add `SlicesPerStage=4, ProducerWarps=2, GroupMajor=true` (`KSlices=8`), streaming all 8 slices of each group linearly (`128 B` contiguous codes/row; full `512 B` scale tiles at `BR=128`) into 8 per-slice chains reduced in-place into `p0` in exact `sliced_k<8>` order (`(((p0+p1)+(p2+p3))+(p4+p5))+(p6+p7)`). Recompute tile indices via `int2 compute_tile()` outside the mainloop (`REG:168 STACK:0 LOCAL:0`). Dispatch `K==4096 && T<=64` to `64×32` (`Stages=3, cg_evict_first`), else `128×32` (`Stages=2, cg`); route `8704×6656` to ring from `T>24` (`6656×4096` keeps `sliced_k` at `T<=32`). Expanded `test_nvfp4_muse.cpp` invariance test to `kWidest=258` (`129, 256`). |
| Zero-spill `Wide<6656, 4>` screened head | `M` | `src/ops/screened_head/screened_head_select.cuh`, `src/ops/screened_head/screened_head_wide.cu`: set `Wide<K>::kPassTiles = 4` for `K=6656` (matching `K=5120`), add bank-conflict-free `list_insert_strided` in dynamic SMEM (`2,048 B`), and stage last K-group tiles `1..3` (`12,288 B`) with inline `shared` offsets (`101,376 B == kSharedBudget`). Eliminates `STACK:72` spill (`REG:255 STACK:0 LOCAL:0`), cutting drafter screen passes `2 -> 1` (`c=2` and `c=4 depth=7`), `3 -> 2` (`c=4 depth=15`), and `5 -> 4` (`c=8 depth=15`). |
| `DraftPolicy` calibration | `M` | `src/models/muse_glimmer/program/program.cpp` (`measure_rounds()` runs 1 warmup + min of 2 timed launches), `src/models/muse_glimmer/program/draft_policy.h` (`CallTime::seeded` + `lift_unmeasured_trees()` preserves same-bucket monotonicity of unmeasured wider trees relative to measured narrower `plain`/`tree` calls), `tests/models/muse_glimmer/test_draft_policy.cpp` (regression test). |

### Rejected / discarded experiments (not left in tree)

- **Slice-major `SP=2` and `SP=4` ring variants**: removed dead branches after sweeps showed `GroupMajor=true, SP=4` beats both across `T=40..2048` by avoiding the `2×` weight matrix re-read (tightened `static_assert` in `nvfp4_schedule.cuh` to the 2 production modes).
- **Drafter-only prefix vocab shortlist**: extracted `tokenizer.json` (`200,000` entries) from `.infernix`; whole-word hits `>=131k` are `2.0%` on `muse_8k` (`' indexer'`=187527), `4.8%` on Italian (`28.6% >= 65k`, `' copertura'`=194131), and `4.1%` on C++ code (`' DRAM'`=166982, `' spills'`=194272). Rejected to preserve multilingual/code acceptance (kept bit-exact `Wide<6656, 4>`).
- **Intermediate `tree_call_rows = {12, 24}` (`48, 96` cols)**: deterministic wall `34.96s` vs `34.87s` (`R3a`) and `34.84s` (`R12`), drafted more tokens (`c1_d8k: 968`, `c1_d16k: 895`, `c2_d0: 2623`), and added 2 extra CUDA graph captures; reverted to `{2, 4, 8, 16, 32}`.

### Measured results (GB10 `sm_121a`, CUDA 13 aarch64)

- **Cold-L2 microbenchmarks (`infernix_linear_bench --flush-mib 32`, `3abc1c450` → R2)**:
  - `qkvg [8704,6656] A16-invariant`: `T=32` `233.3 -> 213.9 us` (`-8.3%`), `T=40` `262.0 -> 212.8` (`-18.8%`), `T=48` `264.0 -> 214.8` (`-18.6%`), `T=56` `264.0 -> 211.8` (`-19.8%`), `T=64` `268.1 -> 216.9` (`-19.1%`), `T=96` `286.7 -> 239.4` (`-16.5%`), `T=128` `296.8 -> 257.9` (`-13.1%`), `T=256` `556.9 -> 487.2` (`-12.5%`), `T=512` `1052.5 -> 950.1` (`-9.7%`), `T=2048` `5653.3 -> 4821.8` (`-14.7%`). Faster than non-invariant `--policy a16` at `T=40..256`.
  - `output [6656,4096] A16-invariant`: `T=32` `110.4 -> 104.4 us` (`-5.4%`), `T=40` `133.0 -> 110.4` (`-17.0%`), `T=48` `135.0 -> 106.3` (`-21.3%`), `T=56` `139.1 -> 110.4` (`-20.6%`), `T=64` `137.0 -> 106.3` (`-22.4%`), `T=96` `149.5 -> 114.5` (`-23.4%`), `T=128` `155.5 -> 135.0` (`-13.2%`), `T=256` `264.0 -> 235.3` (`-10.9%`), `T=512` `511.8 -> 471.0` (`-8.0%`), `T=2048` `1972.1 -> 1779.5` (`-9.8%`). Faster than non-invariant `--policy a16` at `T=96..256`.
  - Note: `ncu` profiling returned `ERR_NVGPUCTRPERM` (GPU performance counters disabled for non-privileged user in this environment).
- **Deterministic server A/B (`temperature=0.0, seed=42, max_tokens=192`, `3abc1c450` → R2 Final, `ALL_HASH_MATCH=True`)**:
  - Total wall: `35.52 -> 34.85s` (`-1.88%`).
  - `c1_d0`: `78.7 -> 82.8 tok/s` (`+5.2%`), `c1_2k`: `87.2 -> 84.9` (`-2.6%`, `drafted 760 -> 983`), `c1_d8k`: `83.8 -> 86.7` (`+3.5%`), `c1_d16k`: `85.0 -> 87.2` (`+2.6%`), `c2_d0`: `59.7 -> 60.6` (`+1.5%`), `c2_d8k`: `120.4 -> 122.9` (`+2.1%`), `c4_d0`: `47.4 -> 49.6` (`+4.7%`), `c4_d8k`: `98.4 -> 97.9` (`-0.5%`, `drafted 1287 -> 1522`).
- **Deterministic CLI & coherence**: `muse_2k.json` `4.12k` prefill / `79.1 tok/s` decode (`220/1237 = 17.8%`, `32` tree rounds); `muse_8k.json` `4.13k` prefill / `74.5 tok/s` decode (`218/1243 = 17.5%`, `33` tree rounds); coherence `EXACT_MATCH_M0=True` (`48.5` vs `49.2 tok/s` in M0, `draft_n 1444 -> 2664`).
- **`llama-benchy` (`M5 -> R2`, `--tokenizer gpt2 --pp 2048 --tg 128 --runs 2`)**: `pp2048`: `c1 d0` `3377 -> 3386`, `c1 d8192` `3889 -> 3886`, `c1 d16384` `3783 -> 3799`, `c2 d0` `3350 -> 3286`, `c4 d0` `3290 -> 3336`, `c2 d8192` `3847 -> 3860`, `c4 d8192` `3800 -> 3835`. `tg128` remains dominated by unseeded `temperature=1.0` acceptance variance (`c1 d0` `204.9 -> 144.2`, `c1 d8192` `48.1 -> 118.4`, `c1 d16384` `45.2 -> 45.0`, `c2 d0` `144.8 -> 140.5`, `c4 d0` `147.7 -> 119.0`, `c2 d8192` `82.4 -> 68.1`, `c4 d8192` `88.8 -> 95.4`).
- **Verification**: `infernix_cuda_stack_check` PASS (`11,943` kernels, `0` spills), `infernix_nvfp4_a16_slice_ring_test` PASS (`5.21s`), `infernix_linear_nvfp4_muse_test` PASS (`6.06s`), `infernix_screened_head_test` PASS (`29.87s`), `infernix_muse_glimmer_draft_policy_test` PASS (`0.06s`), `infernix_muse_glimmer_text_kernels_test` PASS (`2.50s`), `infernix_muse_glimmer_text_forward_real_test` PASS (`77.67s`), `infernix_muse_glimmer_lossless_real_test` PASS (`455.56s`), `./presets/muse-glimmer.sh --plan` PASS (`1,048,576` tokens/lane, `41.2 GiB` remaining).
